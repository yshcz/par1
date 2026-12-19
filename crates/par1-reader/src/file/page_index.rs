//! Unified Parquet page-index lookup interfaces and shared handles.
//!
//! [`PageIndexProvider`] serves both whole-file [`PageIndexSet`] tables
//! (sharing `Arc<PageIndexTable<T>>` with zero map duplication) and sparse
//! in-memory or external caches ([`SparsePageIndex`], custom providers)
//! through [`SharedPageIndex<T>`]. Returned handles keep either the backing
//! table or the individual index alive even if evicted from a cache while a
//! read is still in flight.

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::Arc;

use par1_format::metadata::{ColumnIndex, OffsetIndex, PageIndexSet, PageIndexTable};

/// Which kind of Parquet page index structure is addressed for a column chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PageIndexKind {
    /// Per-page min/max/null statistics (`ColumnIndex`).
    Column,
    /// Per-page byte offsets and first-row indices (`OffsetIndex`).
    Offset,
}

#[derive(Debug, Clone)]
enum SharedPageIndexInner<T> {
    Single(Arc<T>),
    Table {
        table: Arc<PageIndexTable<T>>,
        row_group: usize,
        column: usize,
    },
}

/// Shared, cache-eviction-safe handle to a [`ColumnIndex`] or [`OffsetIndex`].
///
/// Constructed either from a standalone `Arc<T>` (sparse caches and
/// [`SparsePageIndex`]) or from a cell inside a shared
/// [`PageIndexTable<T>`](par1_format::metadata::PageIndexTable) table (such as the
/// [`PageIndexSet`] returned by a writer or `decode_page_indexes`), without
/// copying the index or duplicating the table into a map.
#[derive(Debug, Clone)]
pub struct SharedPageIndex<T>(SharedPageIndexInner<T>);

impl<T> SharedPageIndex<T> {
    /// Wraps a single shared index handle.
    #[inline]
    pub fn new(index: Arc<T>) -> Self {
        Self(SharedPageIndexInner::Single(index))
    }

    /// Borrows cell `(row_group, column)` from a shared [`PageIndexTable<T>`]
    /// table if present, cloning only the `Arc` handle to the table.
    #[inline]
    pub fn from_table(
        table: Arc<PageIndexTable<T>>,
        row_group: usize,
        column: usize,
    ) -> Option<Self> {
        table.get(row_group, column)?;
        Some(Self(SharedPageIndexInner::Table {
            table,
            row_group,
            column,
        }))
    }
}

impl<T> Deref for SharedPageIndex<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        match &self.0 {
            SharedPageIndexInner::Single(index) => index,
            SharedPageIndexInner::Table {
                table,
                row_group,
                column,
            } => table
                .get(*row_group, *column)
                .expect("SharedPageIndex::from_table validated cell presence"),
        }
    }
}

impl<T> AsRef<T> for SharedPageIndex<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T> From<Arc<T>> for SharedPageIndex<T> {
    #[inline]
    fn from(index: Arc<T>) -> Self {
        Self::new(index)
    }
}

impl<T: PartialEq> PartialEq for SharedPageIndex<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq> Eq for SharedPageIndex<T> {}

/// Lookup interface for Parquet page indexes ([`ColumnIndex`] and
/// [`OffsetIndex`]) keyed by `(row_group, leaf_column)`.
///
/// [`ParquetFile`](super::ParquetFile) keeps page indexes behind this trait so
/// whole-file [`PageIndexSet`] tables, sparse [`SparsePageIndex`] sets, and
/// external caches share one lookup path without copying tables. Lookups
/// return [`SharedPageIndex`] handles so implementations backed by a shared or
/// locked cache can release locks and evict entries while a read is in flight.
pub trait PageIndexProvider: std::fmt::Debug + Send + Sync {
    /// Whether any column index is present.
    fn has_column_indexes(&self) -> bool;

    /// Whether any offset index is present.
    fn has_offset_indexes(&self) -> bool;

    /// The column index of leaf `column` of `row_group`, if present.
    fn column_index(&self, row_group: usize, column: usize)
    -> Option<SharedPageIndex<ColumnIndex>>;

    /// The offset index of leaf `column` of `row_group`, if present.
    fn offset_index(&self, row_group: usize, column: usize)
    -> Option<SharedPageIndex<OffsetIndex>>;

    /// Approximate heap bytes retained by this provider, for cache accounting.
    fn memory_size(&self) -> usize;
}

impl PageIndexProvider for PageIndexSet {
    #[inline]
    fn has_column_indexes(&self) -> bool {
        self.column_indexes().is_some()
    }

    #[inline]
    fn has_offset_indexes(&self) -> bool {
        self.offset_indexes().is_some()
    }

    #[inline]
    fn column_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<ColumnIndex>> {
        let table = self.column_indexes_ptr()?;
        SharedPageIndex::from_table(Arc::clone(table), row_group, column)
    }

    #[inline]
    fn offset_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<OffsetIndex>> {
        let table = self.offset_indexes_ptr()?;
        SharedPageIndex::from_table(Arc::clone(table), row_group, column)
    }

    #[inline]
    fn memory_size(&self) -> usize {
        self.heap_size()
    }
}

/// Approximate overhead of one map entry in [`SparsePageIndex`] besides the
/// index itself (key, `Arc` control block, and table slack).
const PAGE_INDEX_ENTRY_SIZE: usize = 6 * size_of::<usize>();

/// Sparse in-memory [`PageIndexProvider`] holding any subset of the
/// `(row_group, leaf_column)` page indexes of a file.
#[derive(Debug, Clone, Default)]
pub struct SparsePageIndex {
    column_indexes: HashMap<(usize, usize), Arc<ColumnIndex>>,
    offset_indexes: HashMap<(usize, usize), Arc<OffsetIndex>>,
    memory_size: usize,
}

impl SparsePageIndex {
    /// Whether this collection holds no column or offset indexes.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.column_indexes.is_empty() && self.offset_indexes.is_empty()
    }

    pub(crate) fn insert_column_index(
        &mut self,
        row_group: usize,
        column: usize,
        index: ColumnIndex,
    ) {
        let added = size_of::<ColumnIndex>() + index.heap_size() + PAGE_INDEX_ENTRY_SIZE;
        if let Some(prev) = self
            .column_indexes
            .insert((row_group, column), Arc::new(index))
        {
            let removed = size_of::<ColumnIndex>() + prev.heap_size() + PAGE_INDEX_ENTRY_SIZE;
            self.memory_size = self.memory_size.saturating_sub(removed);
        }
        self.memory_size = self.memory_size.saturating_add(added);
    }

    pub(crate) fn insert_offset_index(
        &mut self,
        row_group: usize,
        column: usize,
        index: OffsetIndex,
    ) {
        let added = size_of::<OffsetIndex>() + index.heap_size() + PAGE_INDEX_ENTRY_SIZE;
        if let Some(prev) = self
            .offset_indexes
            .insert((row_group, column), Arc::new(index))
        {
            let removed = size_of::<OffsetIndex>() + prev.heap_size() + PAGE_INDEX_ENTRY_SIZE;
            self.memory_size = self.memory_size.saturating_sub(removed);
        }
        self.memory_size = self.memory_size.saturating_add(added);
    }

    /// Consumes this index set, yielding its column and offset index maps.
    #[expect(
        clippy::type_complexity,
        reason = "internal helper transferring ownership of both index maps"
    )]
    pub(crate) fn into_entries(
        self,
    ) -> (
        HashMap<(usize, usize), Arc<ColumnIndex>>,
        HashMap<(usize, usize), Arc<OffsetIndex>>,
    ) {
        (self.column_indexes, self.offset_indexes)
    }
}

impl PageIndexProvider for SparsePageIndex {
    #[inline]
    fn has_column_indexes(&self) -> bool {
        !self.column_indexes.is_empty()
    }

    #[inline]
    fn has_offset_indexes(&self) -> bool {
        !self.offset_indexes.is_empty()
    }

    #[inline]
    fn column_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<ColumnIndex>> {
        self.column_indexes
            .get(&(row_group, column))
            .map(|idx| SharedPageIndex::new(Arc::clone(idx)))
    }

    #[inline]
    fn offset_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<OffsetIndex>> {
        self.offset_indexes
            .get(&(row_group, column))
            .map(|idx| SharedPageIndex::new(Arc::clone(idx)))
    }

    #[inline]
    fn memory_size(&self) -> usize {
        self.memory_size
    }
}

/// Unified lookup view consulting a file's attached [`PageIndexProvider`]
/// first and falling back to a reader's lazily loaded [`SparsePageIndex`].
#[derive(Debug)]
pub(crate) struct MergedPageIndex<'a> {
    primary: Option<&'a dyn PageIndexProvider>,
    fallback: Option<&'a dyn PageIndexProvider>,
}

impl<'a> MergedPageIndex<'a> {
    #[inline]
    pub(crate) fn new(
        primary: Option<&'a dyn PageIndexProvider>,
        fallback: Option<&'a dyn PageIndexProvider>,
    ) -> Self {
        Self { primary, fallback }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.primary.is_none() && self.fallback.is_none()
    }
}

impl PageIndexProvider for MergedPageIndex<'_> {
    fn has_column_indexes(&self) -> bool {
        self.primary
            .is_some_and(PageIndexProvider::has_column_indexes)
            || self
                .fallback
                .is_some_and(PageIndexProvider::has_column_indexes)
    }

    fn has_offset_indexes(&self) -> bool {
        self.primary
            .is_some_and(PageIndexProvider::has_offset_indexes)
            || self
                .fallback
                .is_some_and(PageIndexProvider::has_offset_indexes)
    }

    fn column_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<ColumnIndex>> {
        self.primary
            .and_then(|p| p.column_index(row_group, column))
            .or_else(|| self.fallback?.column_index(row_group, column))
    }

    fn offset_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<OffsetIndex>> {
        self.primary
            .and_then(|p| p.offset_index(row_group, column))
            .or_else(|| self.fallback?.offset_index(row_group, column))
    }

    fn memory_size(&self) -> usize {
        self.primary
            .map_or(0, PageIndexProvider::memory_size)
            .saturating_add(self.fallback.map_or(0, PageIndexProvider::memory_size))
    }
}
