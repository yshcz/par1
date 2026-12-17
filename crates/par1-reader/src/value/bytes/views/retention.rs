//! Per-column zero-copy retention accounting and buffer-mode policy helpers for
//! [`Views`].

use std::sync::Arc;

use super::{ViewRetentionBudget, Views};
use crate::page::PagePool;
use crate::value::BufMode;
use crate::value::extent::{
    PageExtent, choose_nested_buf_mode, decide_buf_mode, estimate_pinned_bytes,
};

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ViewRetention {
    pub(super) budget: ViewRetentionBudget,
    /// Most recently pinned/shared materialized page id, retained across
    /// `finish_ir` so later batches from the same page incur zero extra waste.
    shared_page: Option<u64>,
}

impl Views {
    #[inline]
    pub(crate) fn retention_budget(&self) -> ViewRetentionBudget {
        self.retention.budget
    }

    #[inline]
    pub(crate) fn mark_page_shared(&mut self, page_id: u64) {
        self.retention.shared_page = Some(page_id);
    }

    #[inline]
    pub(crate) fn page_buf_mode(
        &self,
        page_id: Option<u64>,
        compact_views: bool,
        selected: usize,
        consumed: usize,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        let shared = page_id.is_some_and(|id| self.retention.shared_page == Some(id));
        decide_buf_mode(
            compact_views,
            selected,
            consumed,
            total_rows,
            shared,
            page_bytes,
            self.retention.budget,
        )
    }

    #[inline]
    pub(crate) fn extent_buf_mode(
        &self,
        demand: &PageExtent<'_>,
        page_id: Option<u64>,
        compact_views: bool,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        let shared = page_id.is_some_and(|id| self.retention.shared_page == Some(id));
        demand.buf_mode(
            compact_views,
            total_rows,
            shared,
            page_bytes,
            self.retention.budget,
        )
    }

    #[inline]
    pub(crate) fn acquire_extent_buf_mode(
        &mut self,
        demand: &PageExtent<'_>,
        page_id: u64,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        let mode = self.extent_buf_mode(demand, Some(page_id), true, total_rows, page_bytes);
        if mode == BufMode::Pin {
            let selected = demand.selected_count().unwrap_or(demand.len);
            self.record_page_pin(page_id, page_bytes, selected, total_rows);
        }
        mode
    }

    #[inline]
    pub(crate) fn record_page_pin(
        &mut self,
        page_id: u64,
        page_bytes: usize,
        kept_rows: usize,
        total_rows: usize,
    ) {
        let was_shared = self.retention.shared_page.replace(page_id) == Some(page_id);
        let (live, waste) = estimate_pinned_bytes(page_bytes, kept_rows, total_rows, was_shared);
        let b = &mut self.retention.budget;
        b.pinned_live_bytes = b.pinned_live_bytes.saturating_add(live);
        b.pinned_waste_bytes = b.pinned_waste_bytes.saturating_add(waste);
    }

    #[inline]
    pub(crate) fn try_keep_not_empty_page(
        &mut self,
        page_id: u64,
        should_keep: impl FnOnce(bool) -> bool,
    ) {
        if should_keep(self.retention.shared_page == Some(page_id))
            && self.buf.mark_page_kept(page_id)
        {
            self.retention.shared_page = Some(page_id);
        }
    }

    #[inline]
    pub(crate) fn try_keep_filtered_page(
        &mut self,
        page_id: u64,
        passed: usize,
        consumed: usize,
        total_rows: usize,
        page_bytes: usize,
    ) {
        let mode = self.page_buf_mode(
            Some(page_id),
            true,
            passed,
            consumed,
            total_rows,
            page_bytes,
        );
        if mode == BufMode::Pin && self.buf.mark_page_kept(page_id) {
            self.record_page_pin(page_id, page_bytes, passed, total_rows);
        }
    }

    #[inline]
    pub(crate) fn choose_unbudgeted_buf_mode(
        shared_page: &mut Option<u64>,
        page_id: u64,
        compact_views: bool,
        want: usize,
        total_rows: usize,
        page_bytes: usize,
    ) -> BufMode {
        let was_shared = *shared_page == Some(page_id);
        let mode = decide_buf_mode(
            compact_views,
            want,
            want,
            total_rows,
            was_shared,
            page_bytes,
            ViewRetentionBudget::default(),
        );
        if !compact_views || mode == BufMode::Pin {
            *shared_page = Some(page_id);
        }
        mode
    }

    #[inline]
    pub(crate) fn nested_buf_mode(
        compact_views: bool,
        selected_rows: usize,
        window_rows: usize,
    ) -> BufMode {
        choose_nested_buf_mode(compact_views, selected_rows, window_rows)
    }

    /// The family whose compaction buffers come from, and return to, `pool`.
    pub(crate) fn with_page_pool(mut self, pool: Option<Arc<PagePool>>) -> Self {
        self.pool = pool;
        self
    }
}
