//! Core row-group decode state ([`DecodeState`], [`OpenDecodeState`],
//! [`DecodePhase`]).

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::IrSchema;

use super::binding::{BoundColumn, RowBudget};
use super::metrics::RowGroupMetrics;
use super::output::{OutputBuffer, OutputPlan};
use super::residency::{ChunkInput, ColumnCursor, ColumnDecoder};
use super::survival::PayloadPageTracker;
use super::window::{RowWindow, SuspendedWindow};
use crate::file::validate::ValidatedOffsetIndex;
use crate::leaf::FlatLeafDecoder;
use crate::nested::BatchBudget;
use crate::page::SharedPageCache;
use crate::selection::SelectionCursor;
use crate::value::ChunkOptions;

/// Window size used to evaluate `FilterOnly` columns when `Columns::None`
/// emits one coalesced 0-column batch per row group.
pub(crate) const PROJECTION_NONE_FILTER_WINDOW: usize = 8192;

/// Active column cursors, lazily-staged leaf chunks, live sparse page lengths,
/// nested batch budget, and queued short-read windows inside
/// [`DecodePhase::Open`].
#[derive(Debug)]
pub(super) struct OpenDecodeState {
    pub(super) columns: Vec<ColumnCursor>,
    pub(super) staged_chunks: HashMap<usize, ChunkInput>,
    /// Per active leaf ascending queue of `(end_row, compressed_byte_len)` for
    /// sparse pages currently counted in `chunk_bytes`.
    pub(super) live_sparse_pages: HashMap<usize, VecDeque<(usize, u64)>>,
    pub(super) budget: BatchBudget,
    pub(super) pending_windows: VecDeque<RowWindow>,
}

/// Lifecycle stage of a [`RowGroupDecoder`](super::RowGroupDecoder)'s column
/// cursors and lazily staged leaf chunks.
#[derive(Debug)]
pub(super) enum DecodePhase {
    /// Open row group holding lazily initialized column cursors
    /// (`0..active_columns`), deferred skip counts, staged chunks for unopened
    /// columns, and any short-read pending windows.
    Open(OpenDecodeState),
    /// Decoding finished or pre-resolved into buffered output.
    Drained,
    /// Decoding failed.
    Failed,
}

impl DecodePhase {
    #[inline]
    pub(super) fn as_open(&self) -> Option<&OpenDecodeState> {
        match self {
            Self::Open(open) => Some(open),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn as_open_mut(&mut self) -> Option<&mut OpenDecodeState> {
        match self {
            Self::Open(open) => Some(open),
            _ => None,
        }
    }

    /// Mutable access to an already-open flat column chunk decoder.
    pub(super) fn flat_decoder_mut(&mut self, c: usize) -> Result<&mut FlatLeafDecoder> {
        let Some(open) = self.as_open_mut() else {
            return Err(ParquetError::general(
                "The row group decoder has no open columns",
            ));
        };
        match open.columns[c].decoder.as_mut() {
            Some(ColumnDecoder::Flat(d)) => Ok(d),
            _ => Err(ParquetError::general("Expected open flat column decoder")),
        }
    }
}

/// Column, cursor, output-buffer, and counter state of a
/// [`RowGroupDecoder`](super::RowGroupDecoder), stored separately from
/// `FilterRuntime` so filter execution can borrow both disjointly.
#[derive(Debug)]
pub(crate) struct DecodeState {
    pub(super) row_group: usize,
    /// Total rows spanned by the initial selection (matching the row group's
    /// footer row count), checked lazily as each column decoder opens.
    pub(super) rg_total_rows: u64,
    /// Row count cap (`selection.selected_rows().min(batch_size)`) used when
    /// folding newly delivered leaves into decoded working-state estimates.
    pub(super) initial_batch_rows: usize,
    /// Row-group-local cursor of the next unfinalized window.
    pub(super) orig_rg_cursor: usize,
    /// Initial-selection rows finalized before `orig_rg_cursor`.
    pub(super) selected_ordinal: usize,
    /// Streaming cursor over the row group's initial [`RowSelection`](crate::selection::RowSelection).
    pub(super) cursor: SelectionCursor,
    pub(super) output_plan: OutputPlan,
    pub(super) estimated_decode_state_bytes: usize,
    /// Physical leaves already accounted in `estimated_decode_state_bytes`.
    pub(super) estimated_leaves: Vec<usize>,
    /// Whether decoding has entered its first batch step (ensuring
    /// `row_groups_read` is incremented at most once).
    pub(super) started: bool,
    pub(super) metrics: RowGroupMetrics,
    pub(super) batch_size: usize,
    pub(super) batch_bytes: usize,
    pub(super) window_rows: usize,
    pub(super) columns: Arc<[BoundColumn]>,
    /// Number of columns actually opened for this RG (`columns.len()` when
    /// residual filters are attached, else `output_plan.physical_columns()`).
    pub(super) active_columns: usize,
    /// Optional per-column active mask (`len == active_columns`) when one or
    /// more filter-only columns are dropped for this row group by per-RG
    /// pruning/specialization (`None` when all `0..active_columns` are active).
    pub(super) active_column_mask: Option<Vec<bool>>,
    /// Sorted indices of projected output columns (`0..output_columns`) that
    /// are referenced by at least one active (unskipped) filter on this RG.
    pub(super) active_filter_output_cols: Vec<usize>,
    pub(super) options: ChunkOptions,
    pub(super) stage: DecodePhase,
    /// Buffered ready batches (or coalesced `Columns::None` count) waiting
    /// to be emitted.
    pub(super) output: OutputBuffer,
    /// Compressed bytes currently held by this decoder, for memory accounting.
    pub(super) chunk_bytes: u64,
    /// Validated `OffsetIndex`es of active indexed leaves so window extraction
    /// stops before any skipped run that omits a sparse page.
    pub(super) leaf_page_indexes: Vec<ValidatedOffsetIndex>,
    /// Minimum row count of any page across `leaf_page_indexes` (`usize::MAX`
    /// when empty), so bitmap gap scanning skips sub-page zero runs in O(1).
    pub(super) min_page_rows: usize,
    /// Per-leaf payload page survival trackers used for adaptive fetch
    /// scheduling.
    pub(super) payload_page_trackers: Vec<PayloadPageTracker>,
    /// Validated `OffsetIndex` per payload leaf so contiguous chunks can skip
    /// whole unselected V1 data pages without decoding levels or bodies.
    pub(super) leaf_offset_indexes: HashMap<usize, ValidatedOffsetIndex>,
    /// Sorted unique row-group-local transition boundaries across per-interval
    /// residual expression plans so no [`RowWindow`] mixes two interval variants.
    pub(super) interval_boundaries: Vec<usize>,
    /// Whether dictionary-page filter pre-evaluation and whole-page skipping
    /// are enabled.
    pub(super) dictionary_pruning: bool,
    /// Memory budget (bytes) for dictionary-page filter pre-evaluation.
    pub(super) dict_filter_budget: usize,
    /// Reusable per-batch column-index scratch buffer for `ensure_*_decoded`.
    pub(super) scratch_to_decode: Vec<usize>,
    /// Whether any active column (`0..active_columns`) is nested.
    pub(super) has_nested_columns: bool,
    /// Row-group-scoped decompressed page cache shared ONLY by physical leaves
    /// present in both a `FilterOnly` flat column and an `OutputOnly` nested
    /// column (`None` for all other row groups).
    pub(super) shared_pages: Option<(Arc<SharedPageCache>, Vec<usize>)>,
}

impl DecodeState {
    #[inline]
    pub(super) fn output_columns(&self) -> usize {
        self.output_plan.physical_columns()
    }

    #[inline]
    pub(super) fn is_zero_column(&self) -> bool {
        self.output_plan.is_zero_column()
    }

    #[inline]
    pub(super) fn schema(&self) -> &Arc<IrSchema> {
        self.output_plan.schema()
    }

    /// Whether projected output column `col_idx` (`0..output_columns()`) is
    /// not referenced by any active filter on this row group.
    #[inline]
    pub(super) fn is_output_only_for_rg(&self, col_idx: usize) -> bool {
        col_idx < self.output_columns() && !self.active_filter_output_cols.contains(&col_idx)
    }

    #[inline]
    pub(super) fn clear_shared_pages(&self) {
        if let Some((cache, _)) = &self.shared_pages {
            cache.clear();
        }
    }

    /// Records pre-`OFFSET`/pre-`LIMIT` decoded-row and survivor counters once
    /// when active filter evaluation completes on `win`, so subsequent window
    /// splits (`LIMIT` truncation, batch sizing, or page-gap narrowing) neither
    /// shrink `rows_decoded` / `pages_survival_ratio` nor double-count tails.
    pub(super) fn record_filtered_window_metrics(&mut self, win: &mut RowWindow) {
        if win.filter_accounted {
            return;
        }
        win.filter_accounted = true;
        let cur_len = win.sel.len();
        let survivors = win.sel.selected_count();
        self.metrics.decode.rows_decoded += cur_len as u64;
        self.metrics.surviving_rows += survivors;
    }

    /// Records candidate (pre-filter) and surviving (post-filter) payload pages
    /// for `win` once filter evaluation finishes, before `OFFSET`/`LIMIT`.
    pub(super) fn record_payload_pages_for_window(&mut self, win: &mut RowWindow) {
        let Some(pre) = win.pre_filter_sel.take() else {
            return;
        };
        for tracker in &mut self.payload_page_trackers {
            tracker.record_candidates(win.rg_start, &pre);
            tracker.record_surviving(win.rg_start, &win.sel);
        }
    }

    /// Commits `budget` against `survivors` (adding survivor counts only when
    /// not already recorded on filter completion) and returns how many
    /// survivors to skip and emit.
    pub(super) fn commit_window_survivors(
        &mut self,
        survivors: usize,
        filter_accounted: bool,
        budget: &mut RowBudget,
    ) -> (usize, usize) {
        if !filter_accounted {
            self.metrics.surviving_rows += survivors;
        }
        let skip = budget.offset.min(survivors);
        budget.offset -= skip;
        self.metrics.offset_consumed += skip;
        let after_offset = survivors - skip;
        let take = if let Some(limit) = &mut budget.limit {
            let take = after_offset.min(*limit);
            *limit -= take;
            take
        } else {
            after_offset
        };
        (skip, take)
    }

    pub(super) fn rows_left_with(
        &self,
        active_window: Option<&SuspendedWindow>,
        budget: RowBudget,
    ) -> usize {
        if matches!(self.stage, DecodePhase::Failed) {
            return 0;
        }
        let ready = self.output.ready_rows();
        if matches!(self.stage, DecodePhase::Drained) {
            return ready;
        }
        let active_sel = active_window.map_or(0, |w| w.window().sel.selected_count());
        let pending_sel: usize = match &self.stage {
            DecodePhase::Open(open) => open
                .pending_windows
                .iter()
                .map(|w| w.sel.selected_count())
                .sum(),
            DecodePhase::Drained | DecodePhase::Failed => 0,
        };
        let remaining = active_sel + pending_sel + self.cursor.remaining_selected();
        let capped = match budget.limit {
            Some(lim) => remaining.min(lim),
            None => remaining,
        };
        ready + capped
    }

    pub(super) fn tighten(&mut self, rows: usize, budget: &mut RowBudget) {
        let ready = self.output.ready_rows();
        if rows <= ready {
            self.output.trim(rows);
            budget.limit = Some(0);
        } else {
            let extra = rows - ready;
            budget.limit = Some(budget.limit.map_or(extra, |existing| existing.min(extra)));
        }
    }
}

/// The error of a column chunk that ends before the rows its footer gives.
pub(super) fn chunk_ended(column: &BoundColumn, row_group: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "The column chunk of {} in row group {row_group} ends before its rows",
        column.name()
    ))
}
