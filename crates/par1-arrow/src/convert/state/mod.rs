use std::sync::Arc;

use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch};
use arrow_buffer::{BooleanBuffer, Buffer};
use arrow_schema::{DataType, SchemaRef};
use par1_format::errors::Result;
use par1_ir::buffer::{BufOwner, IrBuf};
use par1_ir::schema::IrSchema;
use par1_ir::{Bitmap, IrBatch, IrColumn};

use super::{
    ColumnPlan, SharedBufCache, batch_with_plans, buffer, convert, convert_planned, invalid,
    schema_to_arrow,
};

#[derive(Debug)]
struct DictionaryEntry {
    native: Arc<IrColumn>,
    arrow: ArrayRef,
    end: usize,
}

/// A fixed schema gives every dictionary node a stable preorder slot. A hit
/// skips the dictionaries inside its values; a miss visits them in order.
#[derive(Debug, Default)]
pub(super) struct DictionaryCache {
    entries: Vec<Option<DictionaryEntry>>,
    next: Option<usize>,
}

impl DictionaryCache {
    fn begin(&mut self) {
        self.next = Some(0);
    }

    pub(super) fn values<const TRUSTED: bool>(
        &mut self,
        values: Arc<IrColumn>,
        data_type: &DataType,
        remaining: usize,
    ) -> Result<ArrayRef> {
        let Some(slot) = self.next else {
            let values = Arc::try_unwrap(values).unwrap_or_else(|values| (*values).clone());
            return convert::<TRUSTED>(values, data_type, remaining, self, None);
        };
        if slot == self.entries.len() {
            self.entries.push(None);
        }
        if let Some(entry) = &self.entries[slot]
            && Arc::ptr_eq(&entry.native, &values)
        {
            self.next = Some(entry.end);
            return Ok(Arc::clone(&entry.arrow));
        }
        self.entries[slot] = None;
        self.next = Some(slot + 1);
        let arrow = convert::<TRUSTED>((*values).clone(), data_type, remaining, self, None)?;
        self.entries[slot] = Some(DictionaryEntry {
            native: values,
            arrow: Arc::clone(&arrow),
            end: self.next.expect("dictionary traversal stays enabled"),
        });
        Ok(arrow)
    }
}

/// Converts columns of one Arrow type, reusing unchanged dictionary values and
/// shared backing page buffers across consecutive batches.
#[derive(Debug)]
pub struct ArrowColumnConverter {
    data_type: DataType,
    plan: ColumnPlan,
    cache: DictionaryCache,
    buf_caches: Vec<SharedBufCache>,
}

impl ArrowColumnConverter {
    /// Sets the type that every column converted by this instance must match.
    pub fn new(data_type: DataType) -> Self {
        let mut n_caches = 0;
        let plan = ColumnPlan::for_type(&data_type, &mut n_caches);
        let buf_caches = (0..n_caches).map(|_| SharedBufCache::default()).collect();
        Self {
            data_type,
            plan,
            cache: DictionaryCache::default(),
            buf_caches,
        }
    }

    /// Converts a column using Arrow's checked constructors.
    pub fn convert(&mut self, column: IrColumn) -> Result<ArrayRef> {
        self.convert_inner::<false>(column)
    }

    /// Converts validated decoder output without rescanning its buffers in release builds.
    ///
    /// # Safety
    ///
    /// The decoder must guarantee the checked Arrow constructors' invariants,
    /// including accurate null counts, valid UTF-8 (checked or substituted),
    /// monotonic in-bounds offsets, valid view/list spans, and in-range valid
    /// dictionary keys. These requirements apply recursively.
    pub unsafe fn convert_trusted(&mut self, column: IrColumn) -> Result<ArrayRef> {
        self.convert_inner::<true>(column)
    }

    fn convert_inner<const TRUSTED: bool>(&mut self, column: IrColumn) -> Result<ArrayRef> {
        self.cache.begin();
        convert_planned::<TRUSTED>(
            &self.plan,
            column,
            &self.data_type,
            &mut self.cache,
            &mut self.buf_caches,
        )
    }
}

/// Converts successive batches of one projected schema.
///
/// The Arrow schema and per-column conversion plans are computed once. Each
/// dictionary slot retains its most recent values, and each top-level column
/// caches its most recent shared page buffer wrapper so consecutive batches
/// slicing the same page avoid repeated wrapper heap allocations.
#[derive(Debug)]
pub struct ArrowBatchConverter {
    native: Arc<IrSchema>,
    arrow: SchemaRef,
    plans: Vec<ColumnPlan>,
    cache: DictionaryCache,
    buf_caches: Vec<SharedBufCache>,
}

impl ArrowBatchConverter {
    /// Creates a converter for a read's native output schema.
    pub fn try_new(schema: Arc<IrSchema>) -> Result<Self> {
        let arrow = schema_to_arrow(&schema)?;
        Ok(Self::from_parts(schema, arrow))
    }

    /// Reuses an Arrow schema already translated from `native`.
    ///
    /// The caller must pass the matching schema, including field and schema
    /// metadata. A debug assertion checks that the two schemas agree.
    pub fn with_schemas(native: Arc<IrSchema>, arrow: SchemaRef) -> Self {
        debug_assert!(schema_to_arrow(&native).is_ok_and(|expected| expected == arrow));
        Self::from_parts(native, arrow)
    }

    fn from_parts(native: Arc<IrSchema>, arrow: SchemaRef) -> Self {
        let mut n_caches = 0;
        let plans: Vec<ColumnPlan> = arrow
            .fields()
            .iter()
            .map(|f| ColumnPlan::for_type(f.data_type(), &mut n_caches))
            .collect();
        let buf_caches = (0..n_caches).map(|_| SharedBufCache::default()).collect();
        Self {
            native,
            arrow,
            plans,
            cache: DictionaryCache::default(),
            buf_caches,
        }
    }

    /// Returns the cached Arrow schema used for every output batch.
    pub fn schema(&self) -> &SchemaRef {
        &self.arrow
    }

    /// Converts a batch of the configured schema using checked constructors.
    pub fn convert(&mut self, batch: IrBatch) -> Result<RecordBatch> {
        self.convert_inner::<false>(batch)
    }

    /// Converts validated decoder output using the cached schema.
    ///
    /// # Safety
    ///
    /// Each column must meet the requirements of
    /// [`ArrowColumnConverter::convert_trusted`]. The batch must also match
    /// its schema, row count and nullability, including required top-level fields.
    pub unsafe fn convert_trusted(&mut self, batch: IrBatch) -> Result<RecordBatch> {
        self.convert_inner::<true>(batch)
    }

    fn convert_inner<const TRUSTED: bool>(&mut self, batch: IrBatch) -> Result<RecordBatch> {
        if !Arc::ptr_eq(batch.schema_arc(), &self.native) && batch.schema() != self.native.as_ref()
        {
            return Err(invalid());
        }
        self.cache.begin();
        batch_with_plans::<TRUSTED>(
            batch,
            Arc::clone(&self.arrow),
            &self.plans,
            &mut self.cache,
            &mut self.buf_caches,
        )
    }
}

struct BitmapOwner(Buffer);

// SAFETY: `arrow_buffer::Buffer` stores a reference-counted immutable heap
// allocation whose pointer and length stay unchanged across moves and calls.
unsafe impl BufOwner for BitmapOwner {
    fn bytes(&self) -> &[u8] {
        self.0.as_slice()
    }

    fn allocation_offset(&self) -> usize {
        self.0.ptr_offset()
    }

    fn allocation_size(&self) -> usize {
        self.0
            .capacity()
            .max(self.0.ptr_offset().saturating_add(self.0.len()))
    }
}

/// Transfers a packed bitmap's backing buffer and bit window to Arrow.
pub fn bitmap_to_boolean_buffer(bitmap: Bitmap) -> BooleanBuffer {
    let (values, offset, len) = bitmap.into_parts();
    BooleanBuffer::new(buffer(values), offset, len)
}

/// Converts a packed bitmap to a non-null Arrow boolean array without copying.
pub fn bitmap_to_boolean_array(bitmap: Bitmap) -> BooleanArray {
    BooleanArray::new(bitmap_to_boolean_buffer(bitmap), None)
}

/// Shares an Arrow boolean buffer with a packed bitmap, retaining its bit offset.
pub fn boolean_buffer_to_bitmap(bits: &BooleanBuffer) -> Result<Bitmap> {
    let values = IrBuf::from_owner(Arc::new(BitmapOwner(bits.inner().clone())));
    Ok(Bitmap::new(values, bits.offset(), bits.len())?)
}

/// Converts an Arrow boolean array to a pass mask, treating NULL as false.
/// If there are no nulls, the result shares the values buffer and bit offset.
/// Otherwise, the two logical bit windows are intersected into a new packed buffer.
pub fn boolean_array_to_bitmap(array: &BooleanArray) -> Result<Bitmap> {
    let values = array.values();
    if let Some(validity) = array.nulls().filter(|nulls| nulls.null_count() != 0) {
        boolean_buffer_to_bitmap(&(values & validity.inner()))
    } else {
        boolean_buffer_to_bitmap(values)
    }
}

#[cfg(test)]
mod tests;
