//! Read configuration settings ([`ScanSettings`], [`ExecSettings`]),
//! remaining row-group plan and global `OFFSET`/`LIMIT` budget ([`ScanPlan`]),
//! and byte-budget helpers.

use std::collections::VecDeque;

use super::metrics::SkipReason;
use super::plan::PlannedRowGroup;
use super::requests::{ReqKey, RequestTracker};
use super::row_group::RowGroupExecution;
use crate::adaptive::AdaptiveFeedback;
use crate::decode::RowBudget;
use crate::filter::{FilterOrder, ScanFilter};
use crate::io::IoHints;
use crate::selection::RowSelection;
use crate::settings::{
    Columns, FetchPolicy, PredicateSemantics, PruningOptions, Rows, VirtualColumn,
};

/// The declarative settings [`ScanOptions`](super::ScanOptions) gathers before
/// binding to a [`ParquetFile`](crate::ParquetFile).
#[derive(Debug, Clone)]
pub(super) struct ScanSettings {
    pub(super) columns: Columns,
    pub(super) virtual_columns: Vec<VirtualColumn>,
    pub(super) rows: Rows,
    pub(super) filters: Vec<ScanFilter>,
    pub(super) filter_order: FilterOrder,
    pub(super) semantics: PredicateSemantics,
    pub(super) pruning: PruningOptions,
    pub(super) limit: Option<usize>,
    pub(super) offset: usize,
    pub(super) batch_size: usize,
    pub(super) batch_bytes: usize,
    pub(super) window_bytes: usize,
    pub(super) fetch_policy: FetchPolicy,
    pub(super) prefetch_bytes: u64,
    pub(super) io_hints: Option<IoHints>,
    pub(super) verify_checksums: bool,
    pub(super) adaptive_feedback: AdaptiveFeedback,
    /// [`ChunkOptions::max_row_bytes`](crate::value::ChunkOptions::max_row_bytes);
    /// not on the builder yet.
    pub(super) max_row_bytes: usize,
}

impl Default for ScanSettings {
    fn default() -> Self {
        Self {
            columns: Columns::All,
            virtual_columns: Vec::new(),
            rows: Rows::all(),
            filters: Vec::new(),
            filter_order: FilterOrder::default(),
            semantics: PredicateSemantics::default(),
            pruning: PruningOptions::default(),
            limit: None,
            offset: 0,
            batch_size: 8192,
            batch_bytes: 16 * 1024 * 1024,
            window_bytes: 16 * 1024 * 1024,
            fetch_policy: FetchPolicy::default(),
            prefetch_bytes: 192 * 1024 * 1024,
            io_hints: None,
            verify_checksums: false,
            adaptive_feedback: AdaptiveFeedback::default(),
            max_row_bytes: crate::value::DEFAULT_MAX_ROW_BYTES,
        }
    }
}

/// Scalar execution settings retained by [`ParquetScan`](super::ParquetScan)
/// after `ScanOptions` has been compiled into bound columns, filter plans, and
/// [`ScanPlan`], dropping the original column, filter, and row requests.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExecSettings {
    pub(crate) pruning: PruningOptions,
    pub(crate) batch_size: usize,
    pub(crate) batch_bytes: usize,
    pub(crate) window_bytes: usize,
    pub(crate) fetch_policy: FetchPolicy,
    pub(crate) prefetch_bytes: u64,
    pub(crate) io_hints: Option<IoHints>,
    pub(crate) verify_checksums: bool,
    pub(crate) max_row_bytes: usize,
}

impl ExecSettings {
    pub(super) fn from_scan_settings(s: &ScanSettings) -> Self {
        Self {
            pruning: s.pruning,
            batch_size: s.batch_size,
            batch_bytes: s.batch_bytes,
            window_bytes: s.window_bytes,
            fetch_policy: s.fetch_policy,
            prefetch_bytes: s.prefetch_bytes,
            io_hints: s.io_hints,
            verify_checksums: s.verify_checksums,
            max_row_bytes: s.max_row_bytes,
        }
    }
}

/// Planned row-group queue, O(1) caller-skip tracking, and global `OFFSET` /
/// `LIMIT` budget owned by [`ParquetScan`](super::ParquetScan).
#[derive(Debug)]
pub(super) struct ScanPlan {
    /// The row groups not handed out or reported yet, in order.
    pub(super) entries: VecDeque<PlannedRowGroup>,
    /// Per row group of the file, the planned occurrences without a skip
    /// reason, so caller skips and lazy page-index eviction run in O(1).
    to_come: Vec<usize>,
    /// Whether the caller skipped each row group via `skip_row_group`.
    caller_skipped: Vec<bool>,
    /// Remaining global `OFFSET` and `LIMIT` beyond statically reserved row
    /// groups, threaded explicitly into filtered row-group operations.
    pub(super) budget: RowBudget,
}

impl ScanPlan {
    pub(super) fn new(
        num_row_groups: usize,
        plan: Vec<PlannedRowGroup>,
        budget: RowBudget,
    ) -> Self {
        let mut to_come = vec![0usize; num_row_groups];
        for entry in plan.iter().filter(|entry| entry.skip.is_none()) {
            if let Some(count) = to_come.get_mut(entry.row_group) {
                *count += 1;
            }
        }
        Self {
            entries: plan.into(),
            to_come,
            caller_skipped: vec![false; num_row_groups],
            budget,
        }
    }

    /// The next row group of the plan not yet handed out or reported, if any.
    #[inline]
    pub(super) fn peek_row_group_index(&self) -> Option<usize> {
        self.entries.front().map(|entry| entry.row_group)
    }

    /// Pops the front planned row group.
    pub(super) fn pop_front(&mut self) -> Option<PlannedRowGroup> {
        let planned = self.entries.pop_front()?;
        if planned.skip.is_none()
            && let Some(count) = self.to_come.get_mut(planned.row_group)
        {
            *count = count.saturating_sub(1);
        }
        Some(planned)
    }

    /// Why `planned` produces nothing, if that is known already.
    pub(super) fn skip_of(&self, planned: &PlannedRowGroup) -> Option<SkipReason> {
        planned.skip.or_else(|| {
            let skipped = self.caller_skipped.get(planned.row_group).copied();
            skipped
                .unwrap_or(false)
                .then_some(SkipReason::CallerSkipped)
        })
    }

    /// Whether no remaining planned occurrences reference `row_group`.
    #[inline]
    pub(super) fn has_no_remaining_occurrences(&self, row_group: usize) -> bool {
        self.to_come.get(row_group).copied() == Some(0)
    }

    /// Marks `row_group` caller-skipped in O(1), returning `(changed, front_plan_idx_to_cancel)`.
    pub(super) fn mark_caller_skipped(&mut self, row_group: usize) -> (bool, Option<usize>) {
        let (Some(skipped), Some(&to_come)) = (
            self.caller_skipped.get_mut(row_group),
            self.to_come.get(row_group),
        ) else {
            return (false, None);
        };
        if *skipped || to_come == 0 {
            return (false, None);
        }
        *skipped = true;
        let cancel_plan_idx = self
            .entries
            .front()
            .filter(|entry| entry.row_group == row_group && entry.skip.is_none())
            .map(|entry| entry.plan_idx);
        (true, cancel_plan_idx)
    }

    /// Updates `apply_filters` for upcoming unemitted occurrences of
    /// `row_group`, returning `(changed, front_plan_idx_to_cancel)`.
    pub(super) fn set_filter_enabled(
        &mut self,
        row_group: usize,
        enabled: bool,
    ) -> (bool, Option<usize>) {
        if self.caller_skipped.get(row_group).copied().unwrap_or(true) {
            return (false, None);
        }
        let cancel_plan_idx = self
            .entries
            .front()
            .filter(|entry| {
                entry.row_group == row_group
                    && entry.skip.is_none()
                    && entry.apply_filters != enabled
            })
            .map(|entry| entry.plan_idx);
        let mut changed = false;
        for entry in &mut self.entries {
            if entry.row_group == row_group
                && entry.skip.is_none()
                && entry.apply_filters != enabled
            {
                entry.apply_filters = enabled;
                changed = true;
            }
        }
        (changed, cancel_plan_idx)
    }

    /// Drops all remaining planned entries and tracking vectors, releasing
    /// backing allocations (including shared row-mask buffers) on terminal
    /// completion or failure.
    pub(super) fn clear(&mut self) {
        if !self.entries.is_empty() || self.entries.capacity() > 0 {
            self.entries = VecDeque::new();
        }
        if !self.to_come.is_empty() || self.to_come.capacity() > 0 {
            self.to_come = Vec::new();
        }
        if !self.caller_skipped.is_empty() || self.caller_skipped.capacity() > 0 {
            self.caller_skipped = Vec::new();
        }
    }

    /// Marks the front planned row group as [`SkipReason::LimitReached`].
    pub(super) fn mark_front_limit_reached(&mut self) {
        if let Some(entry) = self.entries.front_mut()
            && entry.skip.is_none()
        {
            entry.skip = Some(SkipReason::LimitReached);
            if let Some(count) = self.to_come.get_mut(entry.row_group) {
                *count = count.saturating_sub(1);
            }
        }
    }

    /// Applies static `offset` and `limit` to `selection`, returning
    /// `(sliced_selection, offset_taken, limit_taken)` or a [`SkipReason`].
    pub(super) fn reserve_static(
        &mut self,
        selection: RowSelection,
    ) -> std::result::Result<(RowSelection, usize, usize), SkipReason> {
        let available = selection.selected_rows();
        if available == 0 {
            return Err(SkipReason::Empty);
        }
        if self.budget.limit == Some(0) {
            return Err(SkipReason::LimitReached);
        }
        let taken = self.budget.offset.min(available);
        self.budget.offset -= taken;
        if taken == available {
            return Err(SkipReason::OffsetSkipped);
        }
        let len = match &mut self.budget.limit {
            Some(limit) => {
                let len = (available - taken).min(*limit);
                *limit -= len;
                len
            }
            None => available - taken,
        };
        let sliced = if taken == 0 && len == available {
            selection
        } else {
            selection.slice_selected(taken, len)
        };
        Ok((sliced, taken, len))
    }
}

/// Total compressed bytes currently committed to requests, buffered leaf slots,
/// and the active row-group decoder.
pub(super) fn committed_bytes(
    active: &RowGroupExecution,
    tracker: &RequestTracker<ReqKey>,
    budget: RowBudget,
) -> u64 {
    tracker
        .total_committed_bytes()
        .saturating_add(active.input.buffered_bytes())
        .saturating_add(
            active
                .decoder
                .buffered_bytes_with(active.effective_budget(budget)),
        )
}
