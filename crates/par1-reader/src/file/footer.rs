//! Shared Parquet footer metadata ([`ParquetFooter`]) and the per-row-group
//! column-chunk cache ([`RowGroupChunkCache`]).

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    ColumnChunk, ColumnChunkMetadata, DecodedFooter, FileProperties, FooterView,
};
use par1_format::schema::SchemaDescriptor;

#[derive(Debug)]
struct FooterInner {
    footer: Arc<DecodedFooter>,
    file_size: u64,
}

/// Shared Parquet footer metadata backed by a materialized [`DecodedFooter`],
/// paired with the validated file length in bytes.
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
            inner: Arc::new(FooterInner { footer, file_size }),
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
        self.inner.footer.properties()
    }

    /// The Parquet schema descriptor.
    #[inline]
    pub fn schema(&self) -> &SchemaDescriptor {
        self.inner.footer.schema()
    }

    /// Shared handle to the Parquet schema descriptor.
    #[inline]
    pub fn schema_ptr(&self) -> &Arc<SchemaDescriptor> {
        self.inner.footer.schema_ptr()
    }

    /// Total row count recorded in the footer properties.
    #[inline]
    pub fn num_rows(&self) -> i64 {
        self.inner.footer.num_rows()
    }

    /// Number of row groups recorded in the footer.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.inner.footer.num_row_groups()
    }

    /// Number of leaf columns in the Parquet schema.
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.schema().num_columns()
    }

    /// Approximate heap bytes retained by this footer, for cache accounting.
    pub fn memory_size(&self) -> usize {
        size_of::<FooterInner>() + size_of::<DecodedFooter>() + self.inner.footer.heap_size()
    }

    /// Returns a shared handle to the complete [`DecodedFooter`].
    #[inline]
    pub fn materialize(&self) -> Result<Arc<DecodedFooter>> {
        Ok(Arc::clone(&self.inner.footer))
    }

    /// Returns the underlying [`DecodedFooter`] if this footer is materialized.
    #[inline]
    pub fn as_decoded(&self) -> Option<&DecodedFooter> {
        Some(&self.inner.footer)
    }

    /// Borrowed low-level [`FooterView`] for internal reader and pruning code.
    #[inline]
    pub(crate) fn view(&self) -> FooterView<'_> {
        FooterView::from_eager(&self.inner.footer)
    }
}

/// Per-row-group cache of decoded [`ColumnChunkMetadata`] entries owned by one
/// scan so shared filter/output leaves decode at most once per row group and
/// drop immediately once the row group finishes setup or is skipped.
///
/// For eager [`DecodedFooter`] views, [`Self::get_or_decode`] borrows directly
/// without allocating or inserting.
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
