//! Stateful per-column converters and caches shared across Arrow batches.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_buffer::Buffer;
use arrow_schema::{DataType, SchemaRef};
use par1_format::errors::Result;
use par1_ir::buffer::RawBuf;
use par1_ir::column::{DictId, SharedDict};
use par1_ir::schema::IrSchema;
use par1_ir::{IrBatch, IrColumn};

use super::buffers::{invalid, raw_shared_buf};
use super::{ColumnPlan, batch_with_plans, convert_planned, schema_to_arrow};

#[inline]
fn slice_subrange(
    buf: &Buffer,
    base: usize,
    full_len: usize,
    ptr: usize,
    len: usize,
) -> Option<Buffer> {
    let rel = ptr.checked_sub(base)?;
    rel.checked_add(len)
        .is_some_and(|end| end <= full_len)
        .then(|| {
            if rel == 0 && len == full_len {
                buf.clone()
            } else {
                buf.slice_with_length(rel, len)
            }
        })
}

/// One-entry per-column cache for `RawBuf -> arrow_buffer::Buffer` wrappers
/// across consecutive batches sharing a backing page allocation.
///
/// Retaining the cached `Buffer` keeps `[base_ptr .. base_ptr + base_len)`
/// alive at that exact address, preventing ABA reuse while cached, and
/// overwriting the single entry on page transition releases the previous page
/// immediately.
#[derive(Debug, Default)]
pub(super) struct SharedBufCache {
    entry: Option<(usize, usize, Buffer)>,
}

impl SharedBufCache {
    #[inline]
    fn get_or_insert(&mut self, values: RawBuf) -> Buffer {
        let slice = values.as_bytes();
        let len = slice.len();
        if len == 0 {
            return Buffer::from_vec(Vec::<u8>::new());
        }
        let ptr = slice.as_ptr() as usize;
        if let Some((base_ptr, base_len, cached)) = &self.entry
            && let Some(buf) = slice_subrange(cached, *base_ptr, *base_len, ptr, len)
        {
            return buf;
        }
        if let Some(owner_bytes) = values.owner_bytes_if_bytes() {
            let (owner_ptr, owner_len) = (owner_bytes.as_ptr() as usize, owner_bytes.len());
            let owner_buf = Buffer::from(owner_bytes);
            if let Some(out) = slice_subrange(&owner_buf, owner_ptr, owner_len, ptr, len) {
                self.entry = Some((owner_ptr, owner_len, owner_buf));
                return out;
            }
        }
        let buf = raw_shared_buf(values);
        self.entry = Some((buf.as_ptr() as usize, buf.len(), buf.clone()));
        buf
    }
}

#[inline]
pub(super) fn raw_shared_cached(values: RawBuf, buf_cache: Option<&mut SharedBufCache>) -> Buffer {
    match buf_cache {
        Some(cache) => cache.get_or_insert(values),
        None => raw_shared_buf(values),
    }
}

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

/// Converts successive [`IrBatch`]es of one projected schema into Arrow
/// [`RecordBatch`]es without copying or rescanning leaf payloads.
///
/// Translates the Arrow schema and builds per-column conversion plans once in
/// [`Self::try_new`]. Across calls to [`Self::convert`], each dictionary slot
/// caches its most recent converted values array keyed by [`DictId`], and each
/// leaf column caches its most recent shared page-buffer wrapper so
/// consecutive batches slicing the same decoded page reuse the same
/// [`Buffer`] allocation.
#[derive(Debug)]
pub struct ArrowBatchConverter {
    native: Arc<IrSchema>,
    arrow: SchemaRef,
    plans: Vec<ColumnPlan>,
    cache: DictionaryCache,
    buf_caches: Vec<SharedBufCache>,
}

impl ArrowBatchConverter {
    /// Creates a converter for a read's native output `schema`, translating
    /// the target Arrow schema and precomputing per-column plans once.
    pub fn try_new(schema: Arc<IrSchema>) -> Result<Self> {
        let arrow = schema_to_arrow(&schema)?;
        Ok(Self::from_parts(schema, arrow))
    }

    /// Creates a converter for a read's native output `schema`, resolving
    /// `"projjson:<key>"` geospatial CRS references against
    /// `key_value_metadata` when available.
    #[cfg(feature = "reader")]
    pub(crate) fn try_new_with_kv(
        schema: Arc<IrSchema>,
        key_value_metadata: Option<&[par1_format::metadata::KeyValue]>,
    ) -> Result<Self> {
        let arrow =
            crate::schema::ir_to_arrow::schema_to_arrow_with_kv(&schema, key_value_metadata)?;
        Ok(Self::from_parts(schema, arrow))
    }

    /// Reuses an Arrow schema already translated from `native` with
    /// `key_value_metadata`.
    ///
    /// The caller must pass the matching schema, including field and schema
    /// metadata. A debug assertion checks that the two schemas agree.
    #[cfg(feature = "reader")]
    pub(crate) fn with_schemas_with_kv(
        native: Arc<IrSchema>,
        arrow: SchemaRef,
        key_value_metadata: Option<&[par1_format::metadata::KeyValue]>,
    ) -> Self {
        debug_assert!(
            crate::schema::ir_to_arrow::schema_to_arrow_with_kv(&native, key_value_metadata)
                .is_ok_and(|expected| expected == arrow)
        );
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

    /// Returns the cached Arrow schema shared by every converted batch.
    pub fn schema(&self) -> &SchemaRef {
        &self.arrow
    }

    /// Converts a validated [`IrBatch`] whose schema matches this converter
    /// into an Arrow [`RecordBatch`] without copying or rescanning leaf
    /// payloads.
    ///
    /// Returns an error if `batch`'s schema differs from the configured native
    /// schema or if a column violates target Arrow layout or nullability rules.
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

#[cfg(test)]
mod tests;
