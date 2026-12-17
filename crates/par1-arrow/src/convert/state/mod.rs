use std::sync::Arc;

use arrow_array::{Array, ArrayRef, BooleanArray, RecordBatch};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, SchemaRef};
use par1_format::errors::Result;
use par1_ir::buffer::RawBuf;
use par1_ir::column::{DictId, SharedDict};
use par1_ir::schema::IrSchema;
use par1_ir::{BitBuf, IrBatch, IrColumn};

use super::{
    ColumnPlan, SharedBufCache, batch_with_plans, convert_planned, invalid, raw_buffer_cached,
    schema_to_arrow,
};

#[derive(Debug)]
struct DictionaryEntry {
    id: DictId,
    arrow: ArrayRef,
    end: usize,
}

/// A fixed schema gives every dictionary node a stable preorder slot. A hit
/// skips the dictionaries inside its values; a miss visits them in order.
///
/// Keying by monotonic [`DictId`] avoids pinning the native dictionary storage
/// once its Arrow array has been materialized.
#[derive(Debug, Default)]
pub(super) struct DictionaryCache {
    entries: Vec<Option<DictionaryEntry>>,
    next: Option<usize>,
}

impl DictionaryCache {
    fn begin(&mut self) {
        self.next = Some(0);
    }

    pub(super) fn values(
        &mut self,
        values: &SharedDict,
        data_type: &DataType,
        plan: &ColumnPlan,
    ) -> Result<ArrayRef> {
        let Some(slot) = self.next else {
            return convert_planned(
                plan,
                values.values().clone(),
                data_type,
                None,
                self,
                &mut [],
            );
        };
        if slot == self.entries.len() {
            self.entries.push(None);
        }
        let id = values.id();
        if let Some(entry) = &self.entries[slot]
            && entry.id == id
        {
            self.next = Some(entry.end);
            return Ok(Arc::clone(&entry.arrow));
        }
        self.entries[slot] = None;
        self.next = Some(slot + 1);
        let arrow = convert_planned(
            plan,
            values.values().clone(),
            data_type,
            None,
            self,
            &mut [],
        )?;
        self.entries[slot] = Some(DictionaryEntry {
            id,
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

    /// Converts a validated IR column to an Arrow array without copying or
    /// rescanning its leaf payloads.
    pub fn convert(&mut self, column: IrColumn) -> Result<ArrayRef> {
        self.cache.begin();
        convert_planned(
            &self.plan,
            column,
            &self.data_type,
            None,
            &mut self.cache,
            &mut self.buf_caches,
        )
    }
}

/// Converts successive batches of one projected schema.
///
/// The Arrow schema and per-column conversion plans are computed once. Each
/// dictionary slot retains its most recent converted values keyed by
/// [`DictId`], and each leaf column caches its most recent shared page buffer
/// wrapper so consecutive batches slicing the same page avoid repeated wrapper
/// heap allocations.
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
    #[cfg(feature = "reader")]
    pub(crate) fn with_schemas(native: Arc<IrSchema>, arrow: SchemaRef) -> Self {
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

    /// Converts a validated IR batch of the configured schema into an Arrow
    /// [`RecordBatch`] without copying or rescanning leaf payloads.
    pub fn convert(&mut self, batch: IrBatch) -> Result<RecordBatch> {
        if !std::ptr::eq(batch.schema(), self.native.as_ref())
            && batch.schema() != self.native.as_ref()
        {
            return Err(invalid());
        }
        self.cache.begin();
        batch_with_plans(
            batch,
            Arc::clone(&self.arrow),
            &self.plans,
            &mut self.cache,
            &mut self.buf_caches,
        )
    }
}

/// Transfers a packed bitmap's backing buffer and bit window to Arrow.
pub fn bitmap_to_boolean_buffer(bitmap: BitBuf) -> BooleanBuffer {
    let (values, offset, len) = bitmap.into_parts();
    BooleanBuffer::new(raw_buffer_cached::<u8>(values, None), offset, len)
}

/// Converts a packed bitmap to a non-null Arrow boolean array without copying.
pub fn bitmap_to_boolean_array(bitmap: BitBuf) -> BooleanArray {
    BooleanArray::new(bitmap_to_boolean_buffer(bitmap), None)
}

/// Shares an Arrow boolean buffer with a packed bitmap, retaining its bit offset.
pub fn boolean_buffer_to_bitmap(bits: &BooleanBuffer) -> Result<BitBuf> {
    let values = RawBuf::from_typed_owner(crate::ArrowBufferOwner::new(bits.inner().clone()));
    Ok(BitBuf::try_new(values, bits.offset(), bits.len())?)
}

/// Converts an Arrow boolean array to a pass mask, treating NULL as false.
/// If there are no nulls, the result shares the values buffer and bit offset.
/// Otherwise, the two logical bit windows are intersected into a new packed buffer.
pub fn boolean_array_to_bitmap(array: &BooleanArray) -> Result<BitBuf> {
    let values = array.values();
    if let Some(validity) = array.nulls().filter(|nulls| nulls.null_count() != 0) {
        boolean_buffer_to_bitmap(&(values & validity.inner()))
    } else {
        boolean_buffer_to_bitmap(values)
    }
}

#[cfg(test)]
mod tests;
