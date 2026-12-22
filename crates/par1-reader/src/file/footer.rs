//! Shared Parquet footer metadata ([`ParquetFooter`]), column- and
//! row-group-oriented navigation views ([`Column`], [`RowGroup`]), lazy
//! chunk iterators, and the per-row-group column-chunk decoding cache.

use std::collections::HashMap;
use std::iter::FusedIterator;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    ColumnChunk, ColumnChunkMetadata, DecodedFooter, FileProperties, FooterView, RowGroupMetadata,
    SortingColumn, ThriftFooter,
};
use par1_format::schema::{ColumnDescriptor, GroupType, SchemaDescriptor, SchemaType};
use par1_ir::pred::{ColumnSelector, ColumnStep};

#[derive(Debug)]
enum FooterStorage {
    Materialized(Arc<DecodedFooter>),
    Thrift(Arc<ThriftFooter>),
}

#[derive(Debug)]
struct FooterInner {
    storage: FooterStorage,
    file_size: u64,
    row_offsets: OnceLock<Box<[i64]>>,
}

/// Shared Parquet footer metadata backed by either a materialized
/// [`DecodedFooter`] or a lazy [`ThriftFooter`], paired with the validated
/// file length in bytes.
///
/// Holds no I/O handle and clones cheaply via reference counting. Open one
/// directly with [`ParquetFooter::open`], [`ParquetFooter::open_async`], or
/// [`ParquetFooter::metadata_loader`] without mapping a native
/// [`IrSchema`](par1_ir::schema::IrSchema) or loading page indexes, inspect
/// columns and row groups bidirectionally through [`Self::column`],
/// [`Self::columns`], [`Self::row_group`], and [`Self::row_groups`], or
/// promote it into a [`ParquetFile`](super::ParquetFile) with zero extra I/O
/// via [`ParquetFile::from_footer`](super::ParquetFile::from_footer).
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
                row_offsets: OnceLock::new(),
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
                row_offsets: OnceLock::new(),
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
        let row_offsets_size = self
            .inner
            .row_offsets
            .get()
            .map_or(0, |offsets| size_of_val(offsets.as_ref()));
        size_of::<FooterInner>() + storage_size + row_offsets_size
    }

    /// Resolves `selector` unambiguously to a single Parquet leaf column and
    /// returns a [`Column`] view across all row groups.
    ///
    /// Fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `selector` matches no leaf, matches a group instead of a leaf, is
    /// ambiguous, or is out of bounds.
    pub fn column(&self, selector: impl Into<ColumnSelector>) -> Result<Column<'_>> {
        let selector = selector.into();
        let leaf_index = resolve_leaf(self.schema(), &selector)?;
        Ok(Column {
            footer: self,
            leaf_index,
        })
    }

    /// Iterates over every Parquet leaf column in schema order without decoding
    /// any column chunks.
    #[inline]
    pub fn columns(&self) -> ColumnsIter<'_> {
        ColumnsIter {
            footer: self,
            front: 0,
            back: self.num_columns(),
        }
    }

    /// Returns a [`RowGroup`] view of row group `index`.
    ///
    /// Fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `index >= self.num_row_groups()`.
    #[inline]
    pub fn row_group(&self, index: usize) -> Result<RowGroup<'_>> {
        let num_row_groups = self.num_row_groups();
        if index >= num_row_groups {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Row group {index} is out of bounds for {num_row_groups} row groups"
            )));
        }
        Ok(RowGroup {
            footer: self,
            index,
        })
    }

    /// Iterates over every row group in file order without decoding any column
    /// chunks.
    #[inline]
    pub fn row_groups(&self) -> RowGroupsIter<'_> {
        RowGroupsIter {
            footer: self,
            front: 0,
            back: self.num_row_groups(),
        }
    }

    /// Selects row groups whose compressed byte midpoint falls within the
    /// half-open byte range `[range.start, range.end)`.
    ///
    /// A row group's midpoint is `start + compressed_size / 2` (integer floor
    /// division), matching Parquet, Spark, and Iceberg split assignment so
    /// contiguous disjoint byte ranges partition a file's row groups without
    /// duplicates or gaps.
    ///
    /// - **Start offset**: In [`FooterMode::Eager`](crate::FooterMode::Eager)
    ///   mode, when the schema has at least one column, the start offset is
    ///   derived directly from column `0` (`dictionary_page_offset` when
    ///   positive and less than `data_page_offset`, otherwise
    ///   `data_page_offset`) at zero decode cost, ignoring broken
    ///   `RowGroup.file_offset` values written by older Parquet writers. In
    ///   [`FooterMode::Lazy`](crate::FooterMode::Lazy) mode (or for
    ///   zero-column schemas), `RowGroup.file_offset` is used without decoding
    ///   column chunks only when it is at least `4` (past the 4-byte `PAR1`
    ///   header) and monotonic with respect to prior row groups' end offsets;
    ///   otherwise the start offset falls back to column `0`.
    /// - **Compressed size**: `RowGroup.total_compressed_size` is used directly
    ///   when positive, or when zero for a zero-column or zero-row row group.
    ///   Otherwise, the compressed span is computed as the checked sum of the
    ///   row group's column-chunk `total_compressed_size` values. When the
    ///   resolved start offset is already at or beyond `range.end`, summing
    ///   column chunks is skipped because the midpoint cannot fall inside
    ///   `range`.
    pub fn row_groups_in_byte_range(&self, range: Range<u64>) -> Result<Vec<usize>> {
        const PARQUET_MAGIC_LEN: u64 = 4;

        if range.start >= range.end || self.num_row_groups() == 0 {
            return Ok(Vec::new());
        }
        let num_columns = self.num_columns();
        let is_eager = matches!(self.inner.storage, FooterStorage::Materialized(_));
        let mut selected = Vec::new();
        let mut prev_end = PARQUET_MAGIC_LEN;

        for rg_idx in 0..self.num_row_groups() {
            let (file_offset, total_compressed_size, num_rows) = match &self.inner.storage {
                FooterStorage::Materialized(footer) => {
                    let rg = footer.row_group(rg_idx);
                    (rg.file_offset(), rg.total_compressed_size(), rg.num_rows())
                }
                FooterStorage::Thrift(footer) => {
                    let summary = footer.row_group_summary(rg_idx);
                    (
                        summary.file_offset(),
                        summary.total_compressed_size(),
                        summary.num_rows(),
                    )
                }
            };

            let fast_start = if is_eager && num_columns > 0 {
                None
            } else {
                file_offset
                    .and_then(|v| u64::try_from(v).ok())
                    .filter(|&v| v >= PARQUET_MAGIC_LEN && v >= prev_end)
            };

            let fast_size = total_compressed_size
                .and_then(|v| u64::try_from(v).ok())
                .filter(|&v| v > 0 || num_columns == 0 || num_rows == 0);

            let (start, first_chunk) = match fast_start {
                Some(start) => (start, None),
                None => {
                    let first = self.first_chunk_for_midpoint(rg_idx, num_columns)?;
                    let start = chunk_start_offset(rg_idx, &first)?;
                    (start, Some(first))
                }
            };

            let compressed_size = match fast_size {
                Some(size) => size,
                None => {
                    if start >= range.end {
                        prev_end = prev_end.max(start);
                        continue;
                    }
                    self.sum_chunk_compressed_sizes(rg_idx, num_columns, first_chunk.as_ref())?
                }
            };

            prev_end = prev_end.max(start.saturating_add(compressed_size));

            let midpoint = start.checked_add(compressed_size / 2).ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "Row group {rg_idx} byte midpoint overflows u64 (start {start}, compressed size {compressed_size})"
                ))
            })?;
            if range.contains(&midpoint) {
                selected.push(rg_idx);
            }
        }
        Ok(selected)
    }

    /// Returns the cached 0-based file-global starting row index for every row
    /// group, computed lazily from row-group row counts without decoding column
    /// chunks.
    ///
    /// Errors do not poison the cache.
    pub(crate) fn row_index_offsets(&self) -> Result<&[i64]> {
        if let Some(offsets) = self.inner.row_offsets.get() {
            return Ok(offsets);
        }
        let computed = self.compute_row_index_offsets()?;
        Ok(self.inner.row_offsets.get_or_init(|| computed))
    }

    fn compute_row_index_offsets(&self) -> Result<Box<[i64]>> {
        let num_rgs = self.num_row_groups();
        let mut offsets = Vec::with_capacity(num_rgs);
        let mut acc = 0u64;
        for rg_idx in 0..num_rgs {
            let num_rows = match &self.inner.storage {
                FooterStorage::Materialized(footer) => footer.row_group(rg_idx).num_rows(),
                FooterStorage::Thrift(footer) => footer.row_group_summary(rg_idx).num_rows(),
            };
            let rows_u64 = u64::try_from(num_rows).map_err(|_| {
                ParquetError::general_fmt(format_args!(
                    "Row group {rg_idx} has negative row count {num_rows}"
                ))
            })?;
            let offset = i64::try_from(acc).map_err(|_| {
                ParquetError::general_fmt(format_args!(
                    "Row group {rg_idx} starting row offset {acc} exceeds i64::MAX"
                ))
            })?;
            offsets.push(offset);
            acc = acc.checked_add(rows_u64).ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "Row group {rg_idx} cumulative row count overflows u64"
                ))
            })?;
        }
        Ok(offsets.into_boxed_slice())
    }

    fn first_chunk_for_midpoint(
        &self,
        rg_idx: usize,
        num_columns: usize,
    ) -> Result<ColumnChunk<'_>> {
        if num_columns == 0 {
            return Err(ParquetError::general_fmt(format_args!(
                "Row group {rg_idx} has no valid file_offset and no column chunks to derive a byte midpoint"
            )));
        }
        self.try_chunk(rg_idx, 0)
    }

    fn sum_chunk_compressed_sizes(
        &self,
        rg_idx: usize,
        num_columns: usize,
        first_chunk: Option<&ColumnChunk<'_>>,
    ) -> Result<u64> {
        let mut total = 0u64;
        let start_col = if let Some(first) = first_chunk {
            total = checked_chunk_compressed_size(rg_idx, 0, first)?;
            1
        } else {
            0
        };
        for col in start_col..num_columns {
            let chunk = self.try_chunk(rg_idx, col)?;
            let size = checked_chunk_compressed_size(rg_idx, col, &chunk)?;
            total = total.checked_add(size).ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "Row group {rg_idx} column chunk compressed size sum overflows u64"
                ))
            })?;
        }
        Ok(total)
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

    /// Accesses column chunk `(row_group, leaf)`, borrowing directly when
    /// materialized or decoding only that chunk on demand in lazy mode.
    pub(crate) fn try_chunk(&self, row_group: usize, leaf: usize) -> Result<ColumnChunk<'_>> {
        let num_row_groups = self.num_row_groups();
        if row_group >= num_row_groups {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Row group {row_group} is out of bounds for {num_row_groups} row groups"
            )));
        }
        let num_columns = self.num_columns();
        if leaf >= num_columns {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Leaf column index {leaf} is out of bounds for schema with {num_columns} leaf columns"
            )));
        }
        match &self.inner.storage {
            FooterStorage::Materialized(footer) => {
                let rg = footer.row_group(row_group);
                rg.get_column(leaf)
                    .map(ColumnChunk::from_ref)
                    .ok_or_else(|| {
                        ParquetError::general_fmt(format_args!(
                            "Row group {row_group} has {} column chunks, the schema {num_columns} leaves",
                            rg.num_columns(),
                        ))
                    })
            }
            FooterStorage::Thrift(footer) => footer
                .decode_column(row_group, leaf)
                .map(ColumnChunk::from_owned),
        }
    }
}

/// Column-oriented view of one Parquet leaf column across every row group of a
/// [`ParquetFooter`].
#[derive(Debug, Clone, Copy)]
pub struct Column<'a> {
    footer: &'a ParquetFooter,
    leaf_index: usize,
}

impl<'a> Column<'a> {
    /// Zero-based Parquet leaf index of this column in the schema.
    #[inline]
    pub fn leaf_index(&self) -> usize {
        self.leaf_index
    }

    /// Schema descriptor of this Parquet leaf column.
    #[inline]
    pub fn descriptor(&self) -> &'a ColumnDescriptor {
        self.footer.schema().column(self.leaf_index).as_ref()
    }

    /// Number of row groups in the file.
    #[inline]
    pub fn num_row_groups(&self) -> usize {
        self.footer.num_row_groups()
    }

    /// Accesses this column's chunk in `row_group`.
    ///
    /// Fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `row_group >= self.num_row_groups()`. In
    /// [`FooterMode::Lazy`](crate::FooterMode::Lazy), decodes only
    /// `(row_group, self.leaf_index())`.
    #[inline]
    pub fn chunk(&self, row_group: usize) -> Result<ColumnChunk<'a>> {
        self.footer.try_chunk(row_group, self.leaf_index)
    }

    /// Lazily iterates over this column's chunks across all row groups in file
    /// order.
    ///
    /// In [`FooterMode::Lazy`](crate::FooterMode::Lazy), each chunk is decoded
    /// only when yielded by the iterator.
    #[inline]
    pub fn chunks(&self) -> ColumnChunksIter<'a> {
        ColumnChunksIter {
            footer: self.footer,
            leaf_index: self.leaf_index,
            front: 0,
            back: self.footer.num_row_groups(),
        }
    }
}

/// Row-group-oriented view of one row group inside a [`ParquetFooter`].
#[derive(Debug, Clone, Copy)]
pub struct RowGroup<'a> {
    footer: &'a ParquetFooter,
    index: usize,
}

impl<'a> RowGroup<'a> {
    /// Zero-based index of this row group in the file.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    /// Number of rows in this row group.
    #[inline]
    pub fn num_rows(&self) -> i64 {
        match &self.footer.inner.storage {
            FooterStorage::Materialized(footer) => footer.row_group(self.index).num_rows(),
            FooterStorage::Thrift(footer) => footer.row_group_summary(self.index).num_rows(),
        }
    }

    /// Zero-based file-global starting row index of this row group (the sum of
    /// preceding row groups' `num_rows`).
    ///
    /// Computed lazily from row-group metadata without decoding column chunks
    /// and cached on the [`ParquetFooter`] when every row group in the footer
    /// has a valid starting offset. If a later row group has a negative row
    /// count or overflows `i64`, falls back to computing only the prefix
    /// `0..=self.index()`.
    ///
    /// Fails with
    /// [`ParquetErrorKind::General`](par1_format::errors::ParquetErrorKind::General)
    /// if any row group in `0..=self.index()` has a negative row count or if
    /// the sum of preceding row counts exceeds `i64::MAX`.
    #[inline]
    pub fn row_index_offset(&self) -> Result<i64> {
        if let Ok(offsets) = self.footer.row_index_offsets() {
            return Ok(offsets[self.index]);
        }
        prefix_row_offset_i64(self.footer.view(), self.index, "RowGroup::row_index_offset")
    }

    /// Total uncompressed byte size of this row group.
    #[inline]
    pub fn total_byte_size(&self) -> i64 {
        match &self.footer.inner.storage {
            FooterStorage::Materialized(footer) => footer.row_group(self.index).total_byte_size(),
            FooterStorage::Thrift(footer) => footer.row_group_summary(self.index).total_byte_size(),
        }
    }

    /// Optional total compressed byte size recorded on this row group
    /// (`RowGroup.total_compressed_size`).
    ///
    /// Available in both eager and
    /// [`FooterMode::Lazy`](crate::FooterMode::Lazy) modes without decoding
    /// column chunks. Returns `None` when the file writer omitted
    /// `RowGroup.total_compressed_size`.
    #[inline]
    pub fn total_compressed_size(&self) -> Option<i64> {
        match &self.footer.inner.storage {
            FooterStorage::Materialized(footer) => {
                footer.row_group(self.index).total_compressed_size()
            }
            FooterStorage::Thrift(footer) => {
                footer.row_group_summary(self.index).total_compressed_size()
            }
        }
    }

    /// Optional file byte offset of this row group.
    #[inline]
    pub fn file_offset(&self) -> Option<i64> {
        match &self.footer.inner.storage {
            FooterStorage::Materialized(footer) => footer.row_group(self.index).file_offset(),
            FooterStorage::Thrift(footer) => footer.row_group_summary(self.index).file_offset(),
        }
    }

    /// Optional ordinal of this row group.
    #[inline]
    pub fn ordinal(&self) -> Option<i16> {
        match &self.footer.inner.storage {
            FooterStorage::Materialized(footer) => footer.row_group(self.index).ordinal(),
            FooterStorage::Thrift(footer) => footer.row_group_summary(self.index).ordinal(),
        }
    }

    /// Optional sorting columns recorded on this row group.
    #[inline]
    pub fn sorting_columns(&self) -> Option<&'a [SortingColumn]> {
        match &self.footer.inner.storage {
            FooterStorage::Materialized(footer) => footer.row_group(self.index).sorting_columns(),
            FooterStorage::Thrift(footer) => footer.row_group_summary(self.index).sorting_columns(),
        }
    }

    /// Number of column chunks in this row group.
    #[inline]
    pub fn num_columns(&self) -> usize {
        match &self.footer.inner.storage {
            FooterStorage::Materialized(footer) => footer.row_group(self.index).num_columns(),
            FooterStorage::Thrift(footer) => footer.schema().num_columns(),
        }
    }

    /// Resolves `selector` unambiguously to a single Parquet leaf column and
    /// returns its [`ColumnChunk`] in this row group.
    ///
    /// In [`FooterMode::Lazy`](crate::FooterMode::Lazy), decodes only the
    /// requested chunk.
    pub fn column(&self, selector: impl Into<ColumnSelector>) -> Result<ColumnChunk<'a>> {
        let selector = selector.into();
        let leaf = resolve_leaf(self.footer.schema(), &selector)?;
        self.footer.try_chunk(self.index, leaf)
    }

    /// Lazily iterates over every column chunk of this row group in schema
    /// order.
    ///
    /// In [`FooterMode::Lazy`](crate::FooterMode::Lazy), each chunk is decoded
    /// only when yielded by the iterator.
    #[inline]
    pub fn chunks(&self) -> RowGroupChunksIter<'a> {
        RowGroupChunksIter {
            footer: self.footer,
            row_group: self.index,
            front: 0,
            back: self.num_columns(),
        }
    }

    /// Materializes this row group into an owned [`RowGroupMetadata`], cloning
    /// when already decoded or decoding every column chunk of this row group
    /// in lazy mode.
    #[inline]
    pub fn materialize(&self) -> Result<RowGroupMetadata> {
        match &self.footer.inner.storage {
            FooterStorage::Materialized(footer) => Ok(footer.row_group(self.index).clone()),
            FooterStorage::Thrift(footer) => footer.decode_row_group(self.index),
        }
    }

    /// Returns the underlying [`RowGroupMetadata`] if the footer is already
    /// materialized, or `None` in lazy mode.
    #[inline]
    pub fn as_decoded(&self) -> Option<&'a RowGroupMetadata> {
        match &self.footer.inner.storage {
            FooterStorage::Materialized(footer) => Some(footer.row_group(self.index)),
            FooterStorage::Thrift(_) => None,
        }
    }
}

/// Iterator over every [`Column`] of a [`ParquetFooter`] in schema order.
#[derive(Debug, Clone)]
pub struct ColumnsIter<'a> {
    footer: &'a ParquetFooter,
    front: usize,
    back: usize,
}

impl<'a> Iterator for ColumnsIter<'a> {
    type Item = Column<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let leaf_index = self.front;
        self.front += 1;
        Some(Column {
            footer: self.footer,
            leaf_index,
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let leaf_index = self.front + n;
        self.front = leaf_index + 1;
        Some(Column {
            footer: self.footer,
            leaf_index,
        })
    }
}

impl DoubleEndedIterator for ColumnsIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        self.back -= 1;
        Some(Column {
            footer: self.footer,
            leaf_index: self.back,
        })
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let leaf_index = self.back - 1 - n;
        self.back = leaf_index;
        Some(Column {
            footer: self.footer,
            leaf_index,
        })
    }
}

impl ExactSizeIterator for ColumnsIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl FusedIterator for ColumnsIter<'_> {}

/// Iterator over every [`RowGroup`] of a [`ParquetFooter`] in file order.
#[derive(Debug, Clone)]
pub struct RowGroupsIter<'a> {
    footer: &'a ParquetFooter,
    front: usize,
    back: usize,
}

impl<'a> Iterator for RowGroupsIter<'a> {
    type Item = RowGroup<'a>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let index = self.front;
        self.front += 1;
        Some(RowGroup {
            footer: self.footer,
            index,
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let index = self.front + n;
        self.front = index + 1;
        Some(RowGroup {
            footer: self.footer,
            index,
        })
    }
}

impl DoubleEndedIterator for RowGroupsIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        self.back -= 1;
        Some(RowGroup {
            footer: self.footer,
            index: self.back,
        })
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let index = self.back - 1 - n;
        self.back = index;
        Some(RowGroup {
            footer: self.footer,
            index,
        })
    }
}

impl ExactSizeIterator for RowGroupsIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl FusedIterator for RowGroupsIter<'_> {}

/// Lazy iterator over a [`Column`]'s chunks across every row group in file
/// order.
#[derive(Debug, Clone)]
pub struct ColumnChunksIter<'a> {
    footer: &'a ParquetFooter,
    leaf_index: usize,
    front: usize,
    back: usize,
}

impl<'a> Iterator for ColumnChunksIter<'a> {
    type Item = Result<ColumnChunk<'a>>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let row_group = self.front;
        self.front += 1;
        Some(self.footer.try_chunk(row_group, self.leaf_index))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let row_group = self.front + n;
        self.front = row_group + 1;
        Some(self.footer.try_chunk(row_group, self.leaf_index))
    }
}

impl DoubleEndedIterator for ColumnChunksIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        self.back -= 1;
        Some(self.footer.try_chunk(self.back, self.leaf_index))
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let row_group = self.back - 1 - n;
        self.back = row_group;
        Some(self.footer.try_chunk(row_group, self.leaf_index))
    }
}

impl ExactSizeIterator for ColumnChunksIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl FusedIterator for ColumnChunksIter<'_> {}

/// Lazy iterator over a [`RowGroup`]'s column chunks in schema order.
#[derive(Debug, Clone)]
pub struct RowGroupChunksIter<'a> {
    footer: &'a ParquetFooter,
    row_group: usize,
    front: usize,
    back: usize,
}

impl<'a> Iterator for RowGroupChunksIter<'a> {
    type Item = Result<ColumnChunk<'a>>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        let leaf = self.front;
        self.front += 1;
        Some(self.footer.try_chunk(self.row_group, leaf))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.back - self.front;
        (len, Some(len))
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let leaf = self.front + n;
        self.front = leaf + 1;
        Some(self.footer.try_chunk(self.row_group, leaf))
    }
}

impl DoubleEndedIterator for RowGroupChunksIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.front == self.back {
            return None;
        }
        self.back -= 1;
        Some(self.footer.try_chunk(self.row_group, self.back))
    }

    #[inline]
    fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
        let rem = self.back - self.front;
        if n >= rem {
            self.front = self.back;
            return None;
        }
        let leaf = self.back - 1 - n;
        self.back = leaf;
        Some(self.footer.try_chunk(self.row_group, leaf))
    }
}

impl ExactSizeIterator for RowGroupChunksIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        self.back - self.front
    }
}

impl FusedIterator for RowGroupChunksIter<'_> {}

/// Returns the starting file offset of column chunk 0 (`dictionary_page_offset`
/// when positive and less than `data_page_offset`, else `data_page_offset`).
fn chunk_start_offset(rg_idx: usize, chunk: &ColumnChunk<'_>) -> Result<u64> {
    let data = chunk.data_page_offset();
    let start = match chunk.dictionary_page_offset() {
        Some(dict) if dict > 0 && dict < data => dict,
        _ => data,
    };
    u64::try_from(start).map_err(|_| {
        ParquetError::general_fmt(format_args!(
            "Row group {rg_idx} column 0 has negative page offset {start}"
        ))
    })
}

fn checked_chunk_compressed_size(
    rg_idx: usize,
    col_idx: usize,
    chunk: &ColumnChunk<'_>,
) -> Result<u64> {
    let size = chunk.total_compressed_size();
    u64::try_from(size).map_err(|_| {
        ParquetError::general_fmt(format_args!(
            "Row group {rg_idx} column {col_idx} has negative compressed size {size}"
        ))
    })
}

/// Resolves `selector` unambiguously to a single leaf column index in `schema`.
fn resolve_leaf(schema: &SchemaDescriptor, selector: &ColumnSelector) -> Result<usize> {
    match selector {
        ColumnSelector::Leaf(idx) => {
            if *idx < schema.num_columns() {
                Ok(*idx)
            } else {
                Err(ParquetError::invalid_input_fmt(format_args!(
                    "Leaf column index {idx} is out of bounds for schema with {} leaf columns",
                    schema.num_columns()
                )))
            }
        }
        ColumnSelector::Name(name) => {
            let mut primitive_matches = 0usize;
            let mut group_matches = 0usize;
            for field in schema.root().fields() {
                if field.name() == name {
                    match field {
                        SchemaType::Primitive(_) => primitive_matches += 1,
                        SchemaType::Group(_) => group_matches += 1,
                    }
                }
            }
            match (primitive_matches, group_matches) {
                (1, 0) => {
                    let leaf = schema
                        .columns()
                        .iter()
                        .position(|col| col.path().parts() == std::slice::from_ref(name))
                        .expect("validated top-level primitive exists in schema leaves");
                    Ok(leaf)
                }
                (0, 0) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "No top-level column named {name:?} exists in the schema"
                ))),
                (0, _) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Column {name:?} is a group, not a leaf column; use ColumnSelector::path to select a nested leaf"
                ))),
                (p, g) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Column name {name:?} is ambiguous: matches {} top-level fields ({p} primitive, {g} group)",
                    p + g
                ))),
            }
        }
        ColumnSelector::Path(path) => {
            if path.is_empty() {
                return Err(ParquetError::invalid_input("Column path cannot be empty"));
            }
            let mut matched = None;
            let mut leaf_matches = 0usize;
            for (idx, col) in schema.columns().iter().enumerate() {
                if col.path().parts() == path.as_slice() {
                    matched = Some(idx);
                    leaf_matches += 1;
                }
            }
            let group_matches = count_group_paths(schema.root(), path);
            match (leaf_matches, group_matches) {
                (1, 0) => Ok(matched.expect("leaf_matches is 1")),
                (0, 0) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "No column at path {path:?} exists in the schema"
                ))),
                (0, _) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Column path {path:?} refers to a group, not a leaf column"
                ))),
                (l, g) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Column path {path:?} is ambiguous: matches {} schema nodes ({l} leaf, {g} group)",
                    l + g
                ))),
            }
        }
        ColumnSelector::FieldId(id) => {
            let mut matched = None;
            let mut leaf_matches = 0usize;
            for (idx, col) in schema.columns().iter().enumerate() {
                if col.primitive().field_id() == Some(*id) {
                    matched = Some(idx);
                    leaf_matches += 1;
                }
            }
            let group_matches = count_group_field_ids(schema.root(), *id);
            match (leaf_matches, group_matches) {
                (1, 0) => Ok(matched.expect("leaf_matches is 1")),
                (0, 0) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "No column with field id {id} exists in the schema"
                ))),
                (0, _) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Field id {id} refers to a group, not a leaf column"
                ))),
                (l, g) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Field id {id} is ambiguous: matches {} schema nodes ({l} leaf, {g} group)",
                    l + g
                ))),
            }
        }
        ColumnSelector::Steps(steps) => {
            if steps.is_empty() {
                return Err(ParquetError::invalid_input("Column steps cannot be empty"));
            }
            let (leaf_matches, group_matches) = resolve_step_nodes(schema.root(), steps);
            match (leaf_matches.as_slice(), group_matches) {
                ([leaf], 0) => Ok(*leaf),
                ([], 0) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "No column at steps {steps:?} exists in the schema"
                ))),
                ([], _) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Column steps {steps:?} refers to a group, not a leaf column"
                ))),
                (ls, g) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Column steps {steps:?} is ambiguous: matches {} schema nodes ({} leaf, {g} group)",
                    ls.len() + g,
                    ls.len()
                ))),
            }
        }
        ColumnSelector::RowNumber | ColumnSelector::RowGroupIndex => {
            Err(ParquetError::invalid_input_fmt(format_args!(
                "Virtual column selector {selector:?} does not name a physical Parquet column chunk"
            )))
        }
        _ => crate::nyi(format_args!("ColumnSelector variant {selector:?}")),
    }
}

/// Counts primitive leaves beneath `node`.
fn count_schema_leaves(node: &SchemaType) -> usize {
    match node {
        SchemaType::Primitive(_) => 1,
        SchemaType::Group(group) => group.fields().iter().map(count_schema_leaves).sum(),
    }
}

/// Walks `root` step by step according to `steps`, returning matching leaf
/// column indices and matching group count at the final step.
fn resolve_step_nodes(root: &GroupType, steps: &[ColumnStep]) -> (Vec<usize>, usize) {
    let matches_step = |field: &SchemaType, step: &ColumnStep| -> bool {
        if let Some(id) = step.field_id {
            field.field_id() == Some(id)
        } else {
            field.name() == step.name
        }
    };
    let mut current = vec![(root, 0usize)];
    for (i, step) in steps.iter().enumerate() {
        let is_last = i + 1 == steps.len();
        let mut leaves = Vec::new();
        let mut groups = 0usize;
        let mut next = Vec::new();
        for (group, mut leaf_offset) in current {
            for field in group.fields() {
                let n = count_schema_leaves(field);
                if matches_step(field, step) {
                    if is_last {
                        match field {
                            SchemaType::Primitive(_) => leaves.push(leaf_offset),
                            SchemaType::Group(_) => groups += 1,
                        }
                    } else if let SchemaType::Group(child) = field {
                        next.push((child, leaf_offset));
                    }
                }
                leaf_offset += n;
            }
        }
        if is_last {
            return (leaves, groups);
        }
        if next.is_empty() {
            return (Vec::new(), 0);
        }
        current = next;
    }
    (Vec::new(), 0)
}

/// Counts group nodes (including empty groups) matching `path` under `root`.
fn count_group_paths(root: &GroupType, path: &[String]) -> usize {
    let mut current = vec![root];
    for (i, segment) in path.iter().enumerate() {
        let is_last = i + 1 == path.len();
        let mut next = Vec::new();
        for group in current {
            for field in group.fields() {
                if let SchemaType::Group(child) = field
                    && child.name() == segment
                {
                    next.push(child);
                }
            }
        }
        if is_last {
            return next.len();
        }
        if next.is_empty() {
            return 0;
        }
        current = next;
    }
    0
}

/// Counts group nodes under `root` (including empty groups) carrying `id`.
fn count_group_field_ids(root: &GroupType, id: i32) -> usize {
    let mut count = 0usize;
    let mut stack = vec![root];
    while let Some(group) = stack.pop() {
        for field in group.fields() {
            if let SchemaType::Group(child) = field {
                if child.field_id() == Some(id) {
                    count += 1;
                }
                stack.push(child);
            }
        }
    }
    count
}

/// Validated row-group coordinate span across a set of planned entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VirtualRowExtent {
    /// Highest active row-group index requiring a 0-based file row offset.
    pub(crate) max_rg: usize,
    /// Highest `(row_group, max_local_row)` with at least one selected row.
    pub(crate) max_selected: Option<(usize, usize)>,
}

/// Validates that `row_group` fits in `i64` for `context`.
#[inline]
pub(crate) fn checked_row_group_index_i64(row_group: usize, context: &str) -> Result<i64> {
    i64::try_from(row_group).map_err(|_| {
        ParquetError::general_fmt(format_args!(
            "Row group index {row_group} exceeds i64::MAX for {context}"
        ))
    })
}

/// Computes inclusive shifted row-number bounds `(start, end)` for
/// `offset + file_row_offset` through `offset + file_row_offset + max_local_row`,
/// returning `None` if `max_local_row < 0` or the shifted bounds overflow `i64`.
///
/// Adds `offset` to `file_row_offset` before adding `max_local_row` so
/// negative `offset` values near `file_row_offset == i64::MAX` succeed
/// whenever the shifted coordinates fit in `i64`.
#[inline]
pub(crate) fn checked_shifted_row_bounds_i64(
    file_row_offset: i64,
    offset: i64,
    max_local_row: i64,
) -> Option<(i64, i64)> {
    if max_local_row < 0 {
        return None;
    }
    let start = offset.checked_add(file_row_offset)?;
    let end = start.checked_add(max_local_row)?;
    Some((start, end))
}

/// Validates that shifted row-number coordinates for a window starting at
/// `rg_start` with highest selected window-relative index `max_rel` fit in
/// `i64`, returning `(base, max_value)` where
/// `base = offset + file_row_offset + rg_start` and
/// `max_value = base + max_rel`.
///
/// Adds `offset` to `file_row_offset` before adding `rg_start` and `max_rel`
/// so negative `offset` values near `file_row_offset == i64::MAX` succeed
/// whenever the shifted coordinates fit in `i64`.
#[inline]
pub(crate) fn checked_row_number_window_bounds(
    row_group: usize,
    file_row_offset: i64,
    offset: i64,
    rg_start: usize,
    max_rel: usize,
    context: &str,
) -> Result<(i64, i64)> {
    let err = || {
        ParquetError::general_fmt(format_args!(
            "Row group {row_group} row numbers exceed i64::MAX for {context}"
        ))
    };
    let win_start = i64::try_from(rg_start).map_err(|_| err())?;
    let max_rel = i64::try_from(max_rel).map_err(|_| err())?;
    let (_, base) =
        checked_shifted_row_bounds_i64(file_row_offset, offset, win_start).ok_or_else(err)?;
    let max_val = base.checked_add(max_rel).ok_or_else(err)?;
    Ok((base, max_val))
}

/// Validates that shifted row numbers for `row_group` up through 0-based local
/// row `max_local_row` fit in `i64`, returning `(start, end)` where
/// `start = offset + file_row_offset` and `end = start + max_local_row`.
#[inline]
pub(crate) fn checked_row_number_max_bound(
    row_group: usize,
    file_row_offset: i64,
    offset: i64,
    max_local_row: usize,
    context: &str,
) -> Result<(i64, i64)> {
    checked_row_number_window_bounds(
        row_group,
        file_row_offset,
        offset,
        0,
        max_local_row,
        context,
    )
}

/// Validates `RowGroupIndex` bounds (when `check_row_group_index` is true) and
/// summarizes the active `RowNumber` extent across `entries` of
/// `(row_group, max_selected_local_row)`, returning `Ok(None)` when
/// `track_row_numbers` is false or no active entry needs row offsets.
pub(crate) fn validate_virtual_row_extent(
    footer: FooterView<'_>,
    entries: impl IntoIterator<Item = (usize, Option<usize>)>,
    check_row_group_index: bool,
    track_row_numbers: bool,
    row_group_context: &str,
) -> Result<Option<VirtualRowExtent>> {
    let mut max_rg: Option<usize> = None;
    let mut max_selected: Option<(usize, usize)> = None;
    for (rg_idx, max_local_row) in entries {
        let negative_rows = footer
            .get_row_group(rg_idx)
            .is_some_and(|rg| rg.num_rows() < 0);
        if max_local_row.is_none() && !negative_rows {
            continue;
        }
        if check_row_group_index {
            checked_row_group_index_i64(rg_idx, row_group_context)?;
        }
        if track_row_numbers {
            max_rg = Some(max_rg.map_or(rg_idx, |cur| cur.max(rg_idx)));
            if let Some(local_row) = max_local_row {
                max_selected = Some(
                    max_selected.map_or((rg_idx, local_row), |cur| cur.max((rg_idx, local_row))),
                );
            }
        }
    }
    Ok(max_rg.map(|max_rg| VirtualRowExtent {
        max_rg,
        max_selected,
    }))
}

/// Computes only the 0-based file-global starting row index of `target_rg`
/// (`sum_{i < target_rg} rg[i].num_rows`), validating every row group in
/// `0..=target_rg` without heap allocation.
pub(crate) fn prefix_row_offset_i64(
    footer: FooterView<'_>,
    target_rg: usize,
    context: &str,
) -> Result<i64> {
    let mut acc: u64 = 0;
    let mut target_offset = 0i64;
    for rg_idx in 0..=target_rg {
        let Some(rg) = footer.get_row_group(rg_idx) else {
            return Err(ParquetError::general_fmt(format_args!(
                "The file has {} row groups, no row group {rg_idx}",
                footer.num_row_groups()
            )));
        };
        let rg_rows = rg.num_rows();
        let rows_u64 = u64::try_from(rg_rows).map_err(|_| {
            ParquetError::general_fmt(format_args!("Row group {rg_idx} has {rg_rows} rows"))
        })?;
        let file_offset = i64::try_from(acc).map_err(|_| {
            ParquetError::general_fmt(format_args!(
                "Row group {rg_idx} starting row offset {acc} exceeds i64::MAX for {context}"
            ))
        })?;
        target_offset = file_offset;
        acc = acc.saturating_add(rows_u64);
    }
    Ok(target_offset)
}

/// Computes 0-based file-global starting row offsets for row groups
/// `0..=max_rg` from row-group row counts without decoding column chunks.
///
/// Uses a `u64` accumulator so a final row group starting at `i64::MAX` still
/// produces a valid starting offset even if `start + rg_rows` exceeds
/// `i64::MAX` (callers validate the shifted last row index against `i64::MAX`).
pub(crate) fn prefix_row_offsets_i64(
    footer: FooterView<'_>,
    max_rg: usize,
    context: &str,
) -> Result<Box<[i64]>> {
    let mut offsets = Vec::with_capacity(max_rg + 1);
    let mut acc: u64 = 0;
    for rg_idx in 0..=max_rg {
        let Some(rg) = footer.get_row_group(rg_idx) else {
            return Err(ParquetError::general_fmt(format_args!(
                "The file has {} row groups, no row group {rg_idx}",
                footer.num_row_groups()
            )));
        };
        let rg_rows = rg.num_rows();
        let rows_u64 = u64::try_from(rg_rows).map_err(|_| {
            ParquetError::general_fmt(format_args!("Row group {rg_idx} has {rg_rows} rows"))
        })?;
        let file_offset = i64::try_from(acc).map_err(|_| {
            ParquetError::general_fmt(format_args!(
                "Row group {rg_idx} starting row offset {acc} exceeds i64::MAX for {context}"
            ))
        })?;
        offsets.push(file_offset);
        acc = acc.saturating_add(rows_u64);
    }
    Ok(offsets.into_boxed_slice())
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
