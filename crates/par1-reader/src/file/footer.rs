//! Shared Parquet footer metadata ([`ParquetFooter`]) and the per-row-group
//! column-chunk decoding cache ([`RowGroupChunkCache`]).

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    ColumnChunk, ColumnChunkMetadata, DecodedFooter, FileProperties, FooterView, ThriftFooter,
};
use par1_format::schema::SchemaDescriptor;

#[derive(Debug)]
enum FooterStorage {
    Materialized(Arc<DecodedFooter>),
    Thrift(Arc<ThriftFooter>),
}

#[derive(Debug)]
struct FooterInner {
    storage: FooterStorage,
    file_size: u64,
}

/// Shared Parquet footer metadata backed by either a materialized
/// [`DecodedFooter`] or a lazy [`ThriftFooter`], paired with the validated
/// file length in bytes.
///
/// Holds no I/O handle and clones cheaply via reference counting. Open one
/// directly with [`ParquetFooter::open`], [`ParquetFooter::open_async`], or
/// [`ParquetFooter::metadata_loader`] without mapping a native
/// [`IrSchema`](par1_ir::schema::IrSchema) or loading page indexes, or promote
/// it into a [`ParquetFile`](super::ParquetFile) with zero extra I/O via
/// [`ParquetFile::from_footer`](super::ParquetFile::from_footer).
#[derive(Debug, Clone)]
pub struct ParquetFooter {
    inner: Arc<FooterInner>,
}

impl ParquetFooter {
    /// Wraps an already materialized [`DecodedFooter`] for a file of
    /// `file_size` bytes.
    #[inline]
    pub fn from_decoded(footer: Arc<DecodedFooter>, file_size: u64) -> Self {
        Self {
            inner: Arc::new(FooterInner {
                storage: FooterStorage::Materialized(footer),
                file_size,
            }),
        }
    }

    /// Wraps a lazy [`ThriftFooter`] for a file of `file_size` bytes.
    #[inline]
    pub fn from_thrift(footer: Arc<ThriftFooter>, file_size: u64) -> Self {
        Self {
            inner: Arc::new(FooterInner {
                storage: FooterStorage::Thrift(footer),
                file_size,
            }),
        }
    }

    /// File length in bytes recorded when this footer was opened or built.
    #[inline]
    pub fn file_size(&self) -> u64 {
        self.inner.file_size
    }

    /// File-level footer properties (version, total rows, writer string,
    /// key-value metadata, and column sort orders).
    #[inline]
    pub fn properties(&self) -> &FileProperties {
        match &self.inner.storage {
            FooterStorage::Materialized(footer) => footer.properties(),
            FooterStorage::Thrift(footer) => footer.properties(),
        }
    }

    /// The Parquet schema descriptor.
    #[inline]
    pub fn schema(&self) -> &SchemaDescriptor {
        match &self.inner.storage {
            FooterStorage::Materialized(footer) => footer.schema(),
            FooterStorage::Thrift(footer) => footer.schema(),
        }
    }

    /// Shared handle to the Parquet schema descriptor.
    #[inline]
    pub fn schema_ptr(&self) -> &Arc<SchemaDescriptor> {
        match &self.inner.storage {
            FooterStorage::Materialized(footer) => footer.schema_ptr(),
            FooterStorage::Thrift(footer) => footer.schema_ptr(),
        }
    }

    /// Total row count recorded in the footer properties.
    #[inline]
    pub fn num_rows(&self) -> i64 {
        match &self.inner.storage {
            FooterStorage::Materialized(footer) => footer.num_rows(),
            FooterStorage::Thrift(footer) => footer.num_rows(),
        }
    }

    /// Number of row groups recorded in the footer.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        match &self.inner.storage {
            FooterStorage::Materialized(footer) => footer.num_row_groups(),
            FooterStorage::Thrift(footer) => footer.num_row_groups(),
        }
    }

    /// Number of leaf columns in the Parquet schema.
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.schema().num_columns()
    }

    /// Whether column chunks are decoded lazily on demand from raw Thrift bytes
    /// ([`FooterMode::Lazy`](crate::FooterMode::Lazy)).
    #[inline]
    pub fn is_lazy(&self) -> bool {
        matches!(self.inner.storage, FooterStorage::Thrift(_))
    }

    /// Number of individual column chunks decoded so far when backed by a lazy
    /// [`ThriftFooter`], or `None` when backed by an eager [`DecodedFooter`].
    #[inline]
    pub fn decoded_chunk_count(&self) -> Option<usize> {
        match &self.inner.storage {
            FooterStorage::Materialized(_) => None,
            FooterStorage::Thrift(footer) => Some(footer.decoded_chunk_count()),
        }
    }

    /// Approximate heap bytes retained by this footer, for cache accounting.
    pub fn memory_size(&self) -> usize {
        let storage_size = match &self.inner.storage {
            FooterStorage::Materialized(footer) => size_of::<DecodedFooter>() + footer.heap_size(),
            FooterStorage::Thrift(footer) => size_of::<ThriftFooter>() + footer.heap_size(),
        };
        size_of::<FooterInner>() + storage_size
    }

    /// Returns a shared handle to the complete [`DecodedFooter`], cloning the
    /// reference when already materialized or decoding every column chunk on
    /// demand in lazy mode without performing any storage I/O.
    #[inline]
    pub fn materialize(&self) -> Result<Arc<DecodedFooter>> {
        match &self.inner.storage {
            FooterStorage::Materialized(footer) => Ok(Arc::clone(footer)),
            FooterStorage::Thrift(footer) => footer.materialize().map(Arc::new),
        }
    }

    /// Returns the underlying [`DecodedFooter`] if this footer is already
    /// materialized, or `None` in lazy mode.
    #[inline]
    pub fn as_decoded(&self) -> Option<&DecodedFooter> {
        match &self.inner.storage {
            FooterStorage::Materialized(footer) => Some(footer),
            FooterStorage::Thrift(_) => None,
        }
    }

    /// Borrowed low-level [`FooterView`] for internal reader and pruning code.
    #[inline]
    pub(crate) fn view(&self) -> FooterView<'_> {
        match &self.inner.storage {
            FooterStorage::Materialized(footer) => FooterView::from_eager(footer),
            FooterStorage::Thrift(footer) => FooterView::from_lazy(footer),
        }
    }
}

/// Per-row-group cache of lazily decoded [`ColumnChunkMetadata`] entries owned
/// by one scan so shared filter/output leaves decode at most once per row group
/// and drop immediately once the row group finishes setup or is skipped.
///
/// In [`FooterMode::Eager`](crate::FooterMode::Eager), [`Self::get_or_decode`]
/// borrows directly from [`DecodedFooter`] without allocating or inserting.
#[derive(Debug, Default)]
pub(crate) struct RowGroupChunkCache {
    row_group: Option<usize>,
    chunks: HashMap<usize, ColumnChunkMetadata>,
}

impl RowGroupChunkCache {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Borrows column chunk `(row_group, leaf)` directly in eager mode, or
    /// decodes and caches it for the active row group in lazy mode.
    pub(crate) fn get_or_decode<'a>(
        &'a mut self,
        footer: FooterView<'a>,
        row_group: usize,
        leaf: usize,
    ) -> Result<ColumnChunk<'a>> {
        if let Some(eager) = footer.as_eager() {
            let rg = eager.row_groups().get(row_group).ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!(
                    "Row group {row_group} is out of bounds for {} row groups",
                    eager.num_row_groups()
                ))
            })?;
            return rg
                .get_column(leaf)
                .map(ColumnChunk::from_ref)
                .ok_or_else(|| {
                    ParquetError::general_fmt(format_args!(
                        "Row group {row_group} has {} column chunks, the schema {} leaves",
                        rg.num_columns(),
                        eager.schema().num_columns()
                    ))
                });
        }
        if self.row_group != Some(row_group) {
            self.clear();
            self.row_group = Some(row_group);
        }
        let chunk = match self.chunks.entry(leaf) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let lazy = footer.as_lazy().expect("non-eager footer view is lazy");
                entry.insert(lazy.decode_column(row_group, leaf)?)
            }
        };
        Ok(ColumnChunk::from_metadata_ref(chunk))
    }

    /// Returns a previously decoded cached chunk for `(row_group, leaf)`
    /// without mutating or evicting the active row group's cache.
    #[inline]
    pub(crate) fn get_cached(&self, row_group: usize, leaf: usize) -> Option<ColumnChunk<'_>> {
        if self.row_group == Some(row_group) {
            self.chunks.get(&leaf).map(ColumnChunk::from_metadata_ref)
        } else {
            None
        }
    }

    /// Releases all cached column chunks and their backing hash-table storage.
    pub(crate) fn clear(&mut self) {
        self.row_group = None;
        if !self.chunks.is_empty() || self.chunks.capacity() > 0 {
            self.chunks = HashMap::new();
        }
    }

    /// Approximate heap bytes retained by cached decoded column chunks.
    pub(crate) fn memory_size(&self) -> usize {
        if self.chunks.is_empty() && self.chunks.capacity() == 0 {
            return 0;
        }
        let table = self.chunks.capacity() * size_of::<(usize, ColumnChunkMetadata)>();
        let heap: usize = self
            .chunks
            .values()
            .map(ColumnChunkMetadata::heap_size)
            .sum();
        table + heap
    }
}
