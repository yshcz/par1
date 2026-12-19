//! Per-scan lazy page-index cache ([`LazyPageIndexCache`]).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use par1_format::metadata::{ColumnIndex, OffsetIndex};

use crate::file::{PageIndexKind, PageIndexProvider, SharedPageIndex, SparsePageIndex};

/// Approximate overhead of one leaf map entry in [`LazyPageIndexCache`] besides
/// the index itself (key, `Arc` control block, and table slack).
const LAZY_PAGE_INDEX_ENTRY_SIZE: usize = 6 * size_of::<usize>();

/// Per-row-group lazily loaded page indexes and settled attempt markers owned
/// by [`ParquetScan`](super::ParquetScan).
#[derive(Debug, Default)]
struct RowGroupPageIndexes {
    column_indexes: HashMap<usize, Arc<ColumnIndex>>,
    offset_indexes: HashMap<usize, Arc<OffsetIndex>>,
    attempted: HashSet<(usize, PageIndexKind)>,
    index_bytes: usize,
}

impl RowGroupPageIndexes {
    #[inline]
    fn attempted_bytes(&self) -> usize {
        self.attempted.capacity() * size_of::<(usize, PageIndexKind)>()
    }

    #[inline]
    fn total_bytes(&self) -> usize {
        self.index_bytes.saturating_add(self.attempted_bytes())
    }
}

/// Per-reader lazy page-index cache grouped by physical row group so evicting a
/// finished row group runs in O(1) in the number of cached row groups.
#[derive(Debug, Default)]
pub(super) struct LazyPageIndexCache {
    by_rg: HashMap<usize, RowGroupPageIndexes>,
    column_index_count: usize,
    offset_index_count: usize,
    total_bytes: usize,
    #[cfg(test)]
    eviction_lookups: usize,
    #[cfg(test)]
    eviction_entries_dropped: usize,
}

impl LazyPageIndexCache {
    /// Whether at least one lazily loaded column or offset index is cached.
    #[inline]
    pub(super) fn has_any_index(&self) -> bool {
        self.column_index_count > 0 || self.offset_index_count > 0
    }

    /// Whether `(row_group, leaf, kind)` is cached as a decoded page index.
    #[inline]
    pub(super) fn has_entry(&self, row_group: usize, leaf: usize, kind: PageIndexKind) -> bool {
        let Some(rg) = self.by_rg.get(&row_group) else {
            return false;
        };
        match kind {
            PageIndexKind::Column => rg.column_indexes.contains_key(&leaf),
            PageIndexKind::Offset => rg.offset_indexes.contains_key(&leaf),
        }
    }

    /// Whether `(row_group, leaf, kind)` has already settled in a lazy page
    /// index load for this reader.
    #[inline]
    pub(super) fn has_attempted(&self, row_group: usize, leaf: usize, kind: PageIndexKind) -> bool {
        self.by_rg
            .get(&row_group)
            .is_some_and(|rg| rg.attempted.contains(&(leaf, kind)))
    }

    /// Records settled `(row_group, leaf, kind)` keys so repeated occurrences
    /// of the same row group do not re-request absent or skipped indexes.
    pub(super) fn record_attempted(
        &mut self,
        targets: impl IntoIterator<Item = (usize, usize, PageIndexKind)>,
    ) {
        for (row_group, leaf, kind) in targets {
            let entry = self.by_rg.entry(row_group).or_default();
            let before = entry.total_bytes();
            entry.attempted.insert((leaf, kind));
            let after = entry.total_bytes();
            self.total_bytes = self
                .total_bytes
                .saturating_sub(before)
                .saturating_add(after);
        }
    }

    /// Merges decoded page indexes from `loaded` without overwriting existing
    /// entries.
    pub(super) fn merge_from(&mut self, loaded: SparsePageIndex) {
        let (column_indexes, offset_indexes) = loaded.into_entries();
        for ((row_group, leaf), index) in column_indexes {
            let entry = self.by_rg.entry(row_group).or_default();
            entry.column_indexes.entry(leaf).or_insert_with(|| {
                let added =
                    size_of::<ColumnIndex>() + index.heap_size() + LAZY_PAGE_INDEX_ENTRY_SIZE;
                entry.index_bytes = entry.index_bytes.saturating_add(added);
                self.column_index_count += 1;
                self.total_bytes = self.total_bytes.saturating_add(added);
                index
            });
        }
        for ((row_group, leaf), index) in offset_indexes {
            let entry = self.by_rg.entry(row_group).or_default();
            entry.offset_indexes.entry(leaf).or_insert_with(|| {
                let added =
                    size_of::<OffsetIndex>() + index.heap_size() + LAZY_PAGE_INDEX_ENTRY_SIZE;
                entry.index_bytes = entry.index_bytes.saturating_add(added);
                self.offset_index_count += 1;
                self.total_bytes = self.total_bytes.saturating_add(added);
                index
            });
        }
    }

    /// Drops all cached page indexes and attempt markers for `row_group` in
    /// O(1) map lookups.
    pub(super) fn evict_row_group(&mut self, row_group: usize) {
        if self.by_rg.is_empty() {
            return;
        }
        #[cfg(test)]
        {
            self.eviction_lookups += 1;
        }
        if let Some(removed) = self.by_rg.remove(&row_group) {
            let dropped_cols = removed.column_indexes.len();
            let dropped_offs = removed.offset_indexes.len();
            #[cfg(test)]
            {
                self.eviction_entries_dropped += dropped_cols + dropped_offs;
            }
            self.column_index_count = self.column_index_count.saturating_sub(dropped_cols);
            self.offset_index_count = self.offset_index_count.saturating_sub(dropped_offs);
            self.total_bytes = self.total_bytes.saturating_sub(removed.total_bytes());
            if self.by_rg.is_empty() && self.by_rg.capacity() > 0 {
                self.by_rg = HashMap::new();
            }
        }
    }

    /// Drops every cached row group and releases hash-table backing storage.
    pub(super) fn clear(&mut self) {
        if !self.by_rg.is_empty() || self.by_rg.capacity() > 0 {
            self.by_rg = HashMap::new();
        }
        self.column_index_count = 0;
        self.offset_index_count = 0;
        self.total_bytes = 0;
    }

    #[cfg(test)]
    pub(super) fn contains_row_group(&self, row_group: usize) -> bool {
        self.by_rg
            .get(&row_group)
            .is_some_and(|rg| !rg.column_indexes.is_empty() || !rg.offset_indexes.is_empty())
    }

    #[cfg(test)]
    pub(super) fn has_attempted_row_group(&self, row_group: usize) -> bool {
        self.by_rg
            .get(&row_group)
            .is_some_and(|rg| !rg.attempted.is_empty())
    }

    #[cfg(test)]
    pub(super) fn has_attempted_any(&self) -> bool {
        self.by_rg.values().any(|rg| !rg.attempted.is_empty())
    }

    #[cfg(test)]
    pub(super) fn outer_capacity(&self) -> usize {
        self.by_rg.capacity()
    }

    #[cfg(test)]
    pub(super) fn eviction_work(&self) -> (usize, usize) {
        (self.eviction_lookups, self.eviction_entries_dropped)
    }
}

impl PageIndexProvider for LazyPageIndexCache {
    #[inline]
    fn has_column_indexes(&self) -> bool {
        self.column_index_count > 0
    }

    #[inline]
    fn has_offset_indexes(&self) -> bool {
        self.offset_index_count > 0
    }

    #[inline]
    fn column_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<ColumnIndex>> {
        self.by_rg
            .get(&row_group)?
            .column_indexes
            .get(&column)
            .map(|idx| SharedPageIndex::new(Arc::clone(idx)))
    }

    #[inline]
    fn offset_index(
        &self,
        row_group: usize,
        column: usize,
    ) -> Option<SharedPageIndex<OffsetIndex>> {
        self.by_rg
            .get(&row_group)?
            .offset_indexes
            .get(&column)
            .map(|idx| SharedPageIndex::new(Arc::clone(idx)))
    }

    #[inline]
    fn memory_size(&self) -> usize {
        self.total_bytes
            .saturating_add(self.by_rg.capacity() * size_of::<(usize, RowGroupPageIndexes)>())
    }
}
