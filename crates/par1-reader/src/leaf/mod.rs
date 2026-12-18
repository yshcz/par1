//! Shared non-generic leaf page plumbing and the unified row-aligned
//! (`max_rep == 0`) column chunk reader ([`FlatLeafDecoder`] / [`FlatLeaf`] /
//! [`RowAlignedLeaf`]).
//!
//! Submodules:
//! - [`header`]: buffered data-page header stream, row cursor, and sparse-gap
//!   classification shared with [`crate::nested`].
//! - [`mask`]: run counting, byte compaction, and level-to-value mask
//!   projection shared across row-aligned and repeated selective reads.
//! - [`page_handles`]: owned page-decoder handles ([`DataPage`](page_handles::DataPage),
//!   [`DictKeysPage`](page_handles::DictKeysPage), [`LevelsPage`](page_handles::LevelsPage),
//!   [`OwnedLevels`](page_handles::OwnedLevels)) pairing page buffers with
//!   lifetime-free decoder states.
//! - [`slot`]: non-generic 5-stage monotonic [`PageSlot`](slot::PageSlot)
//!   state machine and level/value slot emission helpers.
//! - [`sparse_dict`]: deferred sparse dictionary eligibility, key staging, and
//!   flushing helpers over [`PendingSparseDict`](crate::value::PendingSparseDict).
//! - [`spent`]: single error/panic-poisoning guard shared by
//!   [`FlatLeafDecoder`] and [`NestedLeafDecoder`](crate::nested::leaf::NestedLeafDecoder).
//! - [`row_aligned`] / [`select`]: `max_rep == 0` cursor ([`RowAlignedLeaf`])
//!   parameterized on [`Required`] or [`Bitmask`], plus `RawLevelLeaf` for
//!   non-repeated nested columns.

pub(crate) mod header;
pub(crate) mod mask;
mod page_handles;
pub(crate) mod row_aligned;
mod select;
pub(crate) mod slot;
pub(crate) mod sparse_dict;
pub(crate) mod spent;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
use arrow_array::ArrayRef;
#[cfg(test)]
use par1_arrow::convert::ArrowColumnConverter;
use par1_format::errors::Result;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::PhysicalType;
use par1_ir::IrColumn;
use par1_ir::buffer::ColumnPool;
use par1_ir::schema::IrType;

use crate::page::{PageMetrics, Pages, SparsePage};
use crate::selection::WindowSelection;
use crate::value::{
    ChunkDecodeInfo, ChunkOptions, DynValueDecoder, NullValues, Utf8Mode, build_decoder,
    open_pages, open_sparse_pages,
};
use row_aligned::SkipMode;
pub(crate) use row_aligned::{Bitmask, LeafCore, Required, RowAlignedLeaf};
pub(crate) use spent::SpentGuard;

/// Non-repeated top-level flat leaf cursor dispatched once at construction
/// between zero-level [`Required`] (`max_def == 0`, including all-null flat
/// columns driven by header row counts) and validity-bitmask [`Bitmask`]
/// (`max_def >= 1`).
pub(crate) enum FlatLeaf {
    Required(RowAlignedLeaf<Required>),
    Bitmask(RowAlignedLeaf<Bitmask>),
}

impl FlatLeaf {
    pub(super) fn from_boxed(
        pages: Pages,
        rows: u64,
        max_def: u8,
        values: Box<dyn DynValueDecoder>,
    ) -> Self {
        let core = LeafCore::new(pages, rows, max_def, values, false);
        match max_def {
            0 => Self::Required(RowAlignedLeaf::new(core, Required)),
            _ => Self::Bitmask(RowAlignedLeaf::new(core, Bitmask)),
        }
    }

    pub(crate) fn new_null(pages: Pages, rows: u64) -> Self {
        Self::Required(RowAlignedLeaf::new(
            LeafCore::new(pages, rows, 0, Box::new(NullValues::default()), true),
            Required,
        ))
    }

    #[cfg(test)]
    pub(crate) fn new(pages: Pages, rows: u64, max_def: u8, values: impl DynValueDecoder) -> Self {
        Self::from_boxed(pages, rows, max_def, Box::new(values))
    }

    #[inline]
    pub(crate) fn core(&self) -> &LeafCore {
        match self {
            Self::Required(leaf) => &leaf.core,
            Self::Bitmask(leaf) => &leaf.core,
        }
    }

    #[inline]
    pub(crate) fn core_mut(&mut self) -> &mut LeafCore {
        match self {
            Self::Required(leaf) => &mut leaf.core,
            Self::Bitmask(leaf) => &mut leaf.core,
        }
    }

    pub(crate) fn read_rows(&mut self, n: usize) -> Result<IrColumn> {
        match self {
            Self::Required(leaf) => leaf.read_rows_with(n, false),
            Self::Bitmask(leaf) => leaf.read_rows_with(n, false),
        }
    }

    pub(crate) fn read_selected(
        &mut self,
        sel: &WindowSelection,
        data_type: &IrType,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        match self {
            Self::Required(leaf) => leaf.read_selected_rows(sel, data_type, compact_views),
            Self::Bitmask(leaf) => leaf.read_selected_rows(sel, data_type, compact_views),
        }
    }

    #[cfg(test)]
    pub(crate) fn skip_rows(&mut self, n: usize) -> Result<usize> {
        self.core_mut().skip_rows_with(n, SkipMode::FLAT_EAGER)
    }

    pub(crate) fn skip_deferred(&mut self, n: usize) -> Result<usize> {
        self.core_mut().skip_rows_with(n, SkipMode::FLAT_DEFERRED)
    }

    pub(crate) fn rows_left(&self) -> u64 {
        self.core().rows_left()
    }

    pub(crate) fn take_page_metrics(&mut self) -> PageMetrics {
        self.core_mut().take_page_metrics()
    }

    pub(crate) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.core_mut().push_sparse_pages(pages);
    }
}

fn flat_max_def(column: &ColumnDescriptor) -> Result<u8> {
    match (column.max_rep_level(), u8::try_from(column.max_def_level())) {
        (0, Ok(def)) => Ok(def),
        (rep, _) => crate::nyi(format_args!(
            "Reading column {} with maximum repetition level {rep} and definition level {}",
            column.path().parts().join("."),
            column.max_def_level()
        )),
    }
}

/// Guarded reader of one flat (`max_rep == 0`) column chunk, permanently marked
/// spent after returning an error or catching a panic.
///
/// Reads ([`Self::read_ir`]) and deferred skips ([`Self::skip_deferred`]) may
/// be interleaved across page boundaries. Raw-page predicate offload sits above
/// this module in [`crate::page_filter`].
pub(crate) struct FlatLeafDecoder {
    inner: SpentGuard<Box<FlatLeaf>>,
    data_type: IrType,
    physical_type: PhysicalType,
    utf8: Utf8Mode,
    #[cfg(test)]
    converter: ArrowColumnConverter,
}

impl std::fmt::Debug for FlatLeafDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FlatLeafDecoder")
            .field("data_type", &self.data_type)
            .field("rows_left", &self.inner.get().rows_left())
            .finish_non_exhaustive()
    }
}

impl FlatLeafDecoder {
    /// Creates a flat column chunk reader over contiguous bytes `data`.
    pub(crate) fn try_new(
        data: ::bytes::Bytes,
        column: &ColumnDescriptor,
        chunk: &ChunkDecodeInfo,
        data_type: &IrType,
        options: &ChunkOptions,
    ) -> Result<Self> {
        let max_def = flat_max_def(column)?;
        let pages = open_pages(data, chunk, options)?;
        Self::from_pages(pages, chunk.num_values, max_def, column, data_type, options)
    }

    /// Creates a flat column chunk reader backed by [`Pages::try_new_sparse`].
    pub(crate) fn try_new_sparse(
        dict_prefix: Option<(::bytes::Bytes, u64)>,
        sparse_pages: std::collections::VecDeque<SparsePage>,
        column: &ColumnDescriptor,
        chunk: &ChunkDecodeInfo,
        data_type: &IrType,
        options: &ChunkOptions,
    ) -> Result<Self> {
        let max_def = flat_max_def(column)?;
        let pages = open_sparse_pages(dict_prefix, sparse_pages, chunk, options)?;
        Self::from_pages(pages, chunk.num_rows, max_def, column, data_type, options)
    }

    fn from_pages(
        pages: Pages,
        rows: u64,
        max_def: u8,
        column: &ColumnDescriptor,
        data_type: &IrType,
        options: &ChunkOptions,
    ) -> Result<Self> {
        let pool = pages.pool().cloned();
        let leaf = match build_decoder(
            column,
            data_type,
            options.utf8,
            options.max_batch_bytes,
            true,
            pool,
        )? {
            Some(values) => FlatLeaf::from_boxed(pages, rows, max_def, values),
            None => FlatLeaf::new_null(pages, rows),
        };
        Ok(Self::from_leaf(
            leaf,
            data_type,
            column.physical_type(),
            options.utf8,
        ))
    }

    fn from_leaf(
        leaf: FlatLeaf,
        data_type: &IrType,
        physical_type: PhysicalType,
        utf8: Utf8Mode,
    ) -> Self {
        Self {
            inner: SpentGuard::new(Box::new(leaf), "column chunk reader used after an error"),
            data_type: data_type.clone(),
            physical_type,
            utf8,
            #[cfg(test)]
            converter: ArrowColumnConverter::new(
                par1_arrow::convert::type_to_arrow(data_type)
                    .expect("test target converts to Arrow"),
            ),
        }
    }

    /// Runs `f` on the wrapped [`FlatLeaf`] inside this decoder's [`SpentGuard`].
    #[inline]
    pub(crate) fn run_guarded<R>(
        &mut self,
        f: impl FnOnce(&mut FlatLeaf) -> Result<R>,
    ) -> Result<R> {
        self.inner.run(|leaf| f(leaf))
    }

    /// Reads the next rows, at most `n`, converting the decoded IR column to an
    /// Arrow array for tests.
    #[cfg(test)]
    pub(crate) fn read(&mut self, n: usize) -> Result<ArrayRef> {
        let column = self.read_ir(n)?;
        let converter = &mut self.converter;
        self.inner.run(|_| converter.convert(column))
    }

    pub(crate) fn read_ir(&mut self, n: usize) -> Result<IrColumn> {
        self.inner.run(|leaf| leaf.read_rows(n))
    }

    pub(crate) fn read_ir_pooled(
        &mut self,
        n: usize,
        pool: &mut ColumnPool<'_>,
    ) -> Result<IrColumn> {
        self.inner.run(|leaf| {
            leaf.core_mut().prepare_pool(pool);
            let res = leaf.read_rows(n);
            leaf.core_mut().release_pool(pool);
            res
        })
    }

    /// Selectively reads `sel`, returning selected values and consumed rows.
    pub(crate) fn read_selected_ir(
        &mut self,
        sel: &WindowSelection,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        let data_type = &self.data_type;
        self.inner
            .run(|leaf| leaf.read_selected(sel, data_type, compact_views))
    }

    pub(crate) fn read_selected_ir_pooled(
        &mut self,
        sel: &WindowSelection,
        compact_views: bool,
        pool: &mut ColumnPool<'_>,
    ) -> Result<(IrColumn, usize)> {
        let data_type = &self.data_type;
        self.inner.run(|leaf| {
            leaf.core_mut().prepare_pool(pool);
            let res = leaf.read_selected(sel, data_type, compact_views);
            leaf.core_mut().release_pool(pool);
            res
        })
    }

    /// Skips up to `n` rows, returning how many were skipped.
    #[cfg(test)]
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        self.inner.run(|leaf| leaf.skip_rows(n))
    }

    /// Skips up to `n` rows while keeping any partially skipped unopened page
    /// deferred in [`PageStage::Parsed`](slot::PageStage::Parsed).
    pub(crate) fn skip_deferred(&mut self, n: usize) -> Result<usize> {
        self.inner.run(|leaf| leaf.skip_deferred(n))
    }

    /// Address of the body of the data page currently open, if any.
    #[cfg(test)]
    pub(crate) fn page_address(&self) -> Option<usize> {
        self.inner.get().core().page_address()
    }

    /// Rows not read or skipped yet, per the footer.
    pub(crate) fn rows_left(&self) -> u64 {
        self.inner.get().rows_left()
    }

    /// Target IR type produced by this reader.
    pub(crate) fn data_type(&self) -> &IrType {
        &self.data_type
    }

    /// Underlying Parquet physical type of this column chunk.
    #[inline]
    pub(crate) fn physical_type(&self) -> PhysicalType {
        self.physical_type
    }

    /// UTF-8 handling mode configured when opening this column chunk.
    #[inline]
    pub(crate) fn utf8_mode(&self) -> Utf8Mode {
        self.utf8
    }

    /// Returns and resets page-level counters accumulated since the last call.
    pub(crate) fn take_page_metrics(&mut self) -> PageMetrics {
        self.inner.get_mut().take_page_metrics()
    }

    /// Appends additional sparse data pages to an open sparse reader.
    pub(crate) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.inner.get_mut().push_sparse_pages(pages);
    }
}
