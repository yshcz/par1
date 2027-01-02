//! [`RowGroupDecoder`]: demand-driven and resident stepping of one row group,
//! window queue management, `OFFSET`/`LIMIT` trimming, small-batch coalescing,
//! and batch emission.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::buffer::BufPool;
#[cfg(test)]
use par1_ir::schema::IrSchema;

use super::binding::{BoundColumn, ColumnUsage, RowBudget};
use super::budget::IrColumnBudget;
use super::demand::{DecodeStep, LeafDemand, ResidencySource, Resident};
use super::filters::{FilterRuntime, run_filters, run_virtual_prepass};
use super::join::join_following_windows;
use super::metrics::{RowGroupMetrics, ScanMetrics};
use super::output::{OutputBuffer, OutputPlan};
use super::residency::ColumnCursor;
#[cfg(test)]
use super::residency::ColumnDecoder;
use super::state::{DecodePhase, DecodeState, OpenDecodeState, PROJECTION_NONE_FILTER_WINDOW};
use super::survival::PayloadPageTracker;
use super::window::{RowWindow, SuspendedWindow, WindowColumn};
use crate::adaptive::FilterMetrics;
use crate::file::validate::ValidatedOffsetIndex;
#[cfg(test)]
use crate::leaf::FlatLeafDecoder;
use crate::nested::BatchBudget;
use crate::page::SharedPageCache;
use crate::selection::{RowSelection, SelectionCursor};
use crate::transform::{
    compact_column, concat_ir_batches, gather_u16_indices, retained_batch_bytes,
};
use crate::value::ChunkOptions;

/// Initialization arguments for [`RowGroupDecoder::new`].
pub(crate) struct RowGroupDecoderConfig {
    pub(crate) row_group: usize,
    pub(crate) selection: RowSelection,
    pub(crate) output_plan: OutputPlan,
    pub(crate) columns: Arc<[BoundColumn]>,
    pub(crate) batch_size: usize,
    pub(crate) batch_bytes: usize,
    pub(crate) window_rows: usize,
    pub(crate) options: ChunkOptions,
    pub(crate) filters: Option<FilterRuntime>,
    /// Validated `OffsetIndex`es of active indexed leaves so window extraction
    /// stops before any skipped run that omits a sparse page.
    pub(crate) leaf_page_indexes: Vec<ValidatedOffsetIndex>,
    /// Validated `OffsetIndex`es of payload (output-only, or output) leaves
    /// used to measure payload page survival ratio for adaptive scheduling.
    pub(crate) payload_page_indexes: Vec<(usize, ValidatedOffsetIndex)>,
    /// Sorted unique row-group-local transition boundaries across per-interval
    /// residual expression plans so no [`RowWindow`] mixes two interval variants.
    pub(crate) interval_boundaries: Vec<usize>,
    /// Whether dictionary-page filter pre-evaluation and whole-page skipping
    /// are enabled (`PruningOptions::dictionary_pages`).
    pub(crate) dictionary_pruning: bool,
    /// Memory budget (bytes) for dictionary-page filter pre-evaluation.
    pub(crate) dict_filter_budget: usize,
}

/// Zero-sized [`ResidencySource`] backed by a compile-time [`Resident`] token.
struct AllResident(Resident);

impl ResidencySource for AllResident {
    type Missing = Infallible;

    #[inline]
    fn ensure(
        &mut self,
        _state: &mut DecodeState,
        _usage: ColumnUsage,
        _rows: Range<usize>,
    ) -> std::result::Result<(), Infallible> {
        let _ = self.0;
        Ok(())
    }

    #[inline]
    fn is_on_demand(&self) -> bool {
        false
    }

    #[inline]
    fn gap_skips_payload_page(&self, _gap: Range<usize>) -> bool {
        false
    }
}

/// Internal step result returned prior to updating emission counters.
enum RawStep<M> {
    Batch(IrBatch),
    NeedLeaves(M),
    Done,
}

/// Result of committing the active [`RowBudget`] to a decoded window and
/// compacting its surviving rows.
enum WindowOutcome {
    Empty,
    Skipped,
    ProjectionNone(usize),
    Batch(IrBatch),
}

impl DecodeState {
    /// Commits `budget` against `win`, advances undecoded columns and row-group
    /// coordinates, and materializes surviving projected columns once.
    fn commit_and_emit_window(
        &mut self,
        win: RowWindow,
        budget: &mut RowBudget,
        pool: Option<&mut BufPool>,
    ) -> Result<WindowOutcome> {
        let cur_len = win.sel.len();
        let survivors = win.sel.selected_count();
        if survivors == 0 {
            self.skip_undecoded_and_advance(&win, cur_len, 0);
            return Ok(WindowOutcome::Empty);
        }
        let (skip_off, take_n) =
            self.commit_window_survivors(survivors, win.filter_accounted, budget);
        let accounted = self.skip_undecoded_and_advance(&win, cur_len, survivors);
        if take_n == 0 {
            return Ok(WindowOutcome::Skipped);
        }
        if self.is_zero_column() {
            return Ok(WindowOutcome::ProjectionNone(take_n));
        }
        if !accounted {
            self.metrics.decode.rows_decoded += take_n as u64;
        }
        let batch = self.emit_window(win, skip_off, take_n, survivors, pool)?;
        Ok(WindowOutcome::Batch(batch))
    }

    /// Takes decoded columns and compacts them once into a native batch,
    /// appending any configured virtual columns.
    fn emit_window(
        &self,
        win: RowWindow,
        skip: usize,
        take: usize,
        survivors: usize,
        pool: Option<&mut BufPool>,
    ) -> Result<IrBatch> {
        let RowWindow {
            rg_start,
            sel,
            columns: win_columns,
            ..
        } = win;
        let sliced_sel;
        let emit_sel = if skip == 0 && take == survivors {
            &sel
        } else {
            sliced_sel = sel.slice_selected(skip, take);
            &sliced_sel
        };
        debug_assert_eq!(emit_sel.selected_count(), take);

        let output_columns = self.output_columns();
        let mut columns = Vec::with_capacity(self.output_plan.total_columns());
        for (win_col, column) in win_columns
            .into_iter()
            .zip(&*self.columns)
            .take(output_columns)
        {
            let column = match win_col {
                WindowColumn::Dense(col) => compact_column(col, &column.ir_type, emit_sel)?,
                WindowColumn::Selected { col, rel_pos } => match rel_pos {
                    Some(pos) => {
                        debug_assert_eq!(pos.len(), survivors);
                        gather_u16_indices(&col, &column.ir_type, &pos[skip..skip + take])?
                    }
                    None => {
                        debug_assert_eq!(col.len(), survivors);
                        col.into_slice(skip, take)?
                    }
                },
                WindowColumn::Undecoded | WindowColumn::Consumed => {
                    unreachable!("output column decoded before emission")
                }
            };
            columns.push(column);
        }
        if let Some(vplan) = self.output_plan.virtual_columns() {
            vplan.materialize_into(
                self.row_group,
                rg_start,
                emit_sel,
                output_columns,
                pool,
                &mut columns,
            )?;
        }
        Ok(IrBatch::try_new(Arc::clone(self.schema()), columns, take)?)
    }
}

/// Demand-driven decoding state machine for one row group owned by
/// [`ParquetScan`](crate::ParquetScan) across both bulk 1-RTT row-group
/// fetches and late-materialization `FilterFirst` fetches.
#[derive(Debug)]
pub(crate) struct RowGroupDecoder {
    pub(super) state: DecodeState,
    pub(super) filters: Option<FilterRuntime>,
    pub(super) active_window: Option<SuspendedWindow>,
}

impl RowGroupDecoder {
    /// Creates a row-group decoder with all active column cursors initially
    /// unopened so filter and payload columns open lazily as their bytes arrive
    /// and stay open across windows.
    pub(crate) fn new(init: RowGroupDecoderConfig) -> Self {
        let has_residual_filters = init.filters.is_some();
        let output_columns = init.output_plan.physical_columns();
        let is_zero_column = init.output_plan.is_zero_column();
        let active_columns = if has_residual_filters {
            init.columns.len()
        } else {
            output_columns
        };
        let active_filter_mask = init
            .filters
            .as_ref()
            .map(|rt| rt.plan.active_filter_column_mask(active_columns));
        let active_column_mask = active_filter_mask.as_deref().and_then(|fm| {
            super::filters::RowGroupFilterPlan::active_column_mask_from_filter_mask(
                fm,
                output_columns,
            )
        });
        let active_filter_output_cols: Vec<usize> = match active_filter_mask.as_deref() {
            Some(fm) => (0..output_columns).filter(|&c| fm[c]).collect(),
            None => Vec::new(),
        };
        let is_active = |c: usize| active_column_mask.as_ref().is_none_or(|m| m[c]);
        let is_output_only_for_rg =
            |c: usize| c < output_columns && !active_filter_output_cols.contains(&c);
        let active_slice = &init.columns[..active_columns];
        let has_nested_columns = active_slice
            .iter()
            .enumerate()
            .any(|(c, col)| is_active(c) && col.nested.is_some());
        let shared_pages = if has_nested_columns && has_residual_filters {
            let mut shared_leaves = Vec::new();
            for (c, col) in active_slice.iter().enumerate() {
                if is_active(c)
                    && col.usage.is_filter_only()
                    && col.nested.is_none()
                    && let Some(leaf) = col.leaves.first()
                {
                    let leaf_idx = leaf.leaf;
                    let used_in_nested_output = init.columns[..output_columns]
                        .iter()
                        .enumerate()
                        .any(|(o_idx, o)| {
                            is_output_only_for_rg(o_idx)
                                && o.nested.is_some()
                                && o.leaves.iter().any(|l| l.leaf == leaf_idx)
                        });
                    if used_in_nested_output && !shared_leaves.contains(&leaf_idx) {
                        shared_leaves.push(leaf_idx);
                    }
                }
            }
            (!shared_leaves.is_empty())
                .then(|| (Arc::new(SharedPageCache::default()), shared_leaves))
        } else {
            None
        };
        let weight = active_slice
            .iter()
            .enumerate()
            .filter(|(c, _)| is_active(*c))
            .filter_map(|(_, c)| c.nested.as_ref())
            .map(|f| f.weight())
            .fold(0, u64::saturating_add);
        let batch_budget =
            BatchBudget::with_batch_bytes(weight, init.batch_bytes, init.options.max_row_bytes);
        let rg_total_rows = init.selection.total_rows() as u64;
        let cursor = SelectionCursor::new(init.selection);
        let initial_batch_rows = cursor.remaining_selected().min(init.batch_size);
        let min_page_rows = init
            .leaf_page_indexes
            .iter()
            .flat_map(|oi| oi.pages.iter())
            .map(|p| p.row_count)
            .min()
            .unwrap_or(usize::MAX)
            .max(1);
        let mut leaf_offset_indexes = HashMap::with_capacity(init.payload_page_indexes.len());
        let mut payload_page_trackers = Vec::with_capacity(init.payload_page_indexes.len());
        for (leaf, oi) in init.payload_page_indexes {
            leaf_offset_indexes.insert(leaf, oi.clone());
            payload_page_trackers.push(PayloadPageTracker::new(oi));
        }
        let batch_size = if is_zero_column {
            init.batch_size
        } else {
            init.batch_size.max(1)
        };
        let window_rows = init.window_rows.max(1);
        let estimated_decode_state_bytes = init
            .output_plan
            .virtual_columns()
            .map_or(0, |v| v.row_bytes().saturating_mul(initial_batch_rows));

        Self {
            state: DecodeState {
                row_group: init.row_group,
                rg_total_rows,
                initial_batch_rows,
                orig_rg_cursor: 0,
                selected_ordinal: 0,
                cursor,
                output_plan: init.output_plan,
                estimated_decode_state_bytes,
                estimated_leaves: Vec::new(),
                started: false,
                metrics: RowGroupMetrics::default(),
                batch_size,
                batch_bytes: init.batch_bytes,
                window_rows,
                columns: init.columns,
                active_columns,
                active_column_mask,
                active_filter_output_cols,
                options: ChunkOptions {
                    max_batch_bytes: Some(init.batch_bytes.max(1)),
                    ..init.options
                },
                stage: DecodePhase::Open(OpenDecodeState {
                    columns: (0..active_columns)
                        .map(|_| ColumnCursor::unopened())
                        .collect(),
                    staged_chunks: HashMap::new(),
                    live_sparse_pages: HashMap::new(),
                    budget: batch_budget,
                    pending_windows: VecDeque::new(),
                }),
                output: OutputBuffer::new(is_zero_column),
                chunk_bytes: 0,
                leaf_page_indexes: init.leaf_page_indexes,
                min_page_rows,
                payload_page_trackers,
                leaf_offset_indexes,
                interval_boundaries: init.interval_boundaries,
                dictionary_pruning: init.dictionary_pruning,
                dict_filter_budget: init.dict_filter_budget,
                scratch_to_decode: Vec::with_capacity(active_columns),
                has_nested_columns,
                shared_pages,
            },
            filters: init.filters,
            active_window: None,
        }
    }

    /// Test helper building a row-group decoder over already-open flat column
    /// decoders positioned at `row_range`.
    #[cfg(test)]
    pub(crate) fn from_open_decoders(
        row_range: Range<usize>,
        schema: Arc<IrSchema>,
        columns: Arc<[BoundColumn]>,
        decoders: Vec<FlatLeafDecoder>,
        batch_size: usize,
    ) -> Self {
        let len = row_range.len();
        let col_count = decoders.len();
        let mut decoder = Self::new(RowGroupDecoderConfig {
            row_group: 0,
            selection: RowSelection::all(len),
            output_plan: OutputPlan::new(schema, col_count, None),
            columns,
            batch_size,
            batch_bytes: 16 * 1024 * 1024,
            window_rows: batch_size.max(1),
            options: ChunkOptions::default(),
            filters: None,
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            interval_boundaries: Vec::new(),
            dictionary_pruning: true,
            dict_filter_budget: 16 * 1024 * 1024,
        });
        decoder.state.orig_rg_cursor = row_range.start;
        decoder.state.stage = DecodePhase::Open(OpenDecodeState {
            columns: decoders
                .into_iter()
                .map(|d| ColumnCursor::open(ColumnDecoder::Flat(d)))
                .collect(),
            staged_chunks: HashMap::new(),
            live_sparse_pages: HashMap::new(),
            budget: BatchBudget::with_batch_bytes(
                0,
                16 * 1024 * 1024,
                ChunkOptions::default().max_row_bytes,
            ),
            pending_windows: VecDeque::new(),
        });
        decoder
    }

    /// Whether the underlying selection cursor still retains heap-backed
    /// selection storage (for tests verifying storage release after `Drained`).
    #[cfg(test)]
    #[inline]
    pub(crate) fn cursor_retains_storage(&self) -> bool {
        self.state.cursor.retains_storage()
    }

    /// Mutable access to underlying column and staging state for leaf delivery.
    #[inline]
    pub(crate) fn state_mut(&mut self) -> &mut DecodeState {
        &mut self.state
    }

    /// Records omitted sparse pages directly in this row group's metrics.
    pub(crate) fn record_sparse_skipped_pages(&mut self, skipped: u64) {
        self.state.metrics.decode.pages_skipped = self
            .state
            .metrics
            .decode
            .pages_skipped
            .saturating_add(skipped);
    }

    /// Replaces the cursor of an unstarted static decoder after
    /// `ParquetScan::tighten_limit` trims its selection before initial chunk
    /// delivery.
    pub(crate) fn replace_unstarted_selection(&mut self, selection: &RowSelection) {
        debug_assert!(!self.state.started && self.active_window.is_none());
        let old_batch_rows = self.state.initial_batch_rows;
        let cursor = SelectionCursor::new(selection.clone());
        let new_batch_rows = cursor.remaining_selected().min(self.state.batch_size);
        if new_batch_rows != old_batch_rows
            && let Some(vplan) = self.state.output_plan.virtual_columns()
        {
            let old_vbytes = vplan.row_bytes().saturating_mul(old_batch_rows);
            let new_vbytes = vplan.row_bytes().saturating_mul(new_batch_rows);
            self.state.estimated_decode_state_bytes = self
                .state
                .estimated_decode_state_bytes
                .saturating_sub(old_vbytes)
                .saturating_add(new_vbytes);
        }
        self.state.initial_batch_rows = new_batch_rows;
        self.state.cursor = cursor;
    }

    #[inline]
    pub(crate) fn row_group_index(&self) -> usize {
        self.state.row_group
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn schema(&self) -> &Arc<IrSchema> {
        self.state.schema()
    }

    /// Estimated decoded batch working-state bytes accumulated from delivered
    /// leaf metadata, independent of live compressed `chunk_bytes` shrinkage.
    #[inline]
    pub(crate) fn estimated_decode_state_bytes(&self) -> usize {
        self.state.estimated_decode_state_bytes
    }

    /// Observed payload page survival ratio (or row survival ratio when no
    /// payload offset index is available) for this filtered row group.
    pub(crate) fn pages_survival_ratio(&self) -> Option<f64> {
        let rows_decoded = self.state.metrics.decode.rows_decoded;
        if !self.has_residual_filters() || rows_decoded == 0 {
            return None;
        }
        let total_candidates: usize = self
            .state
            .payload_page_trackers
            .iter()
            .map(|t| t.candidate_pages)
            .sum();
        if total_candidates > 0 {
            let touched: usize = self
                .state
                .payload_page_trackers
                .iter()
                .map(|t| t.touched_pages)
                .sum();
            return Some((touched as f64 / total_candidates as f64).clamp(0.0, 1.0));
        }
        Some((self.state.metrics.surviving_rows as f64 / rows_decoded as f64).clamp(0.0, 1.0))
    }

    /// Compressed-byte-weighted payload page survival ratio for indexed payload
    /// columns, or `None` when no indexed payload pages were candidates.
    pub(crate) fn payload_bytes_survival_ratio(&self) -> Option<f64> {
        let rows_decoded = self.state.metrics.decode.rows_decoded;
        if !self.has_residual_filters() || rows_decoded == 0 {
            return None;
        }
        let total_candidate_bytes: u64 = self
            .state
            .payload_page_trackers
            .iter()
            .fold(0, |acc, t| acc.saturating_add(t.candidate_bytes));
        if total_candidate_bytes > 0 {
            let touched_bytes: u64 = self
                .state
                .payload_page_trackers
                .iter()
                .fold(0, |acc, t| acc.saturating_add(t.touched_bytes));
            return Some((touched_bytes as f64 / total_candidate_bytes as f64).clamp(0.0, 1.0));
        }
        None
    }

    /// Whether a completely evaluated row group had any survivors, before
    /// offset and limit. Partial, failed and limit-ended scans are not samples.
    pub(crate) fn complete_predicate_hit_with(&self, budget: RowBudget) -> Option<bool> {
        if !self.has_residual_filters()
            || budget.limit == Some(0)
            || !self.state.cursor.is_finished()
            || self.active_window.is_some()
        {
            return None;
        }
        let complete = match &self.state.stage {
            DecodePhase::Open(open) => open
                .pending_windows
                .iter()
                .all(|w| w.filters_done() && w.sel.is_empty()),
            DecodePhase::Drained => true,
            DecodePhase::Failed => false,
        };
        complete.then_some(self.state.metrics.surviving_rows != 0)
    }

    /// Per-filter evaluation metrics accumulated for this row group.
    pub(crate) fn filter_metrics(&self) -> &[FilterMetrics] {
        self.filters.as_ref().map_or(&[], |f| &f.stats.metrics)
    }

    /// Per-filter scanned row counts aligned with [`Self::filter_metrics`].
    pub(crate) fn filter_input_rows(&self) -> &[u64] {
        self.filters.as_ref().map_or(&[], |f| &f.stats.input_rows)
    }

    /// Whether this row group still has residual row-level filters to evaluate.
    #[inline]
    pub(crate) fn has_residual_filters(&self) -> bool {
        self.filters.is_some()
    }

    /// Rows currently buffered in `output` (already deducted from the active
    /// row limit).
    #[inline]
    pub(crate) fn ready_rows(&self) -> usize {
        self.state.output.ready_rows()
    }

    /// Post-filter survivors consumed by global `offset` for this row group.
    #[inline]
    pub(crate) fn offset_consumed(&self) -> usize {
        self.state.metrics.offset_consumed
    }

    /// Remaining rows in buffered output plus active, pending, and unconsumed
    /// selection under `budget`.
    pub(crate) fn rows_left_with(&self, budget: RowBudget) -> usize {
        self.state
            .rows_left_with(self.active_window.as_ref(), budget)
    }

    /// Whether this decoder returns nothing more under `budget`.
    #[inline]
    pub(crate) fn is_done_with(&self, budget: RowBudget) -> bool {
        self.rows_left_with(budget) == 0
    }

    /// Total rows emitted across this row group.
    #[inline]
    pub(crate) fn rows_emitted(&self) -> usize {
        self.state.metrics.rows_emitted
    }

    /// Total post-filter surviving rows seen across this row group.
    #[inline]
    pub(crate) fn surviving_rows(&self) -> usize {
        self.state.metrics.surviving_rows
    }

    /// Caps `budget` and any buffered output to return at most `remaining_rows`
    /// more rows.
    pub(crate) fn tighten(&mut self, remaining_rows: usize, budget: &mut RowBudget) {
        self.state.tighten(remaining_rows, budget);
    }

    /// The counters accumulated for this row group.
    #[inline]
    pub(crate) fn metrics(&self) -> ScanMetrics {
        self.state.metrics.decode
    }

    /// The compressed bytes this decoder holds, until it is done under `budget`.
    pub(crate) fn buffered_bytes_with(&self, budget: RowBudget) -> u64 {
        match (&self.state.stage, self.is_done_with(budget)) {
            (DecodePhase::Failed | DecodePhase::Drained, _) | (_, true) => 0,
            _ => self.state.chunk_bytes,
        }
    }

    /// Peeks the row-group-local span of the next queued or cursor filter
    /// window without mutating decoder state, skipping Page Index /
    /// `RowSelection` gaps so prefetches never touch already-skipped filter
    /// pages.
    pub(crate) fn peek_next_filter_window_range(&self, budget: RowBudget) -> Option<Range<usize>> {
        if budget.limit == Some(0) {
            return None;
        }
        let open = self.state.stage.as_open()?;
        if let Some(pending) = open.pending_windows.front() {
            if pending.filters_done() {
                return None;
            }
            return pending
                .sel
                .selected_bounds()
                .map(|b| pending.rg_start + b.start..pending.rg_start + b.end);
        }
        let max_len = DecodeState::cap_window_len(
            self.has_residual_filters(),
            if self.state.is_zero_column() {
                self.state
                    .window_rows
                    .clamp(1, PROJECTION_NONE_FILTER_WINDOW)
            } else {
                self.state.window_rows.max(1)
            },
        );
        if self.state.leaf_page_indexes.is_empty() {
            self.state
                .cursor
                .peek_next_selected_range(max_len, usize::MAX, |_| false)
        } else {
            let indexes = &self.state.leaf_page_indexes;
            self.state
                .cursor
                .peek_next_selected_range(max_len, self.state.min_page_rows, |gap| {
                    indexes.iter().any(|oi| oi.has_page_within(&gap))
                })
        }
    }

    /// Visits surviving row runs in the already-evaluated tail following the
    /// currently suspended payload window, applying `OFFSET` and `LIMIT` on
    /// copies because delivery still owns the budget.
    pub(crate) fn visit_filtered_payload_tail(
        &self,
        budget: RowBudget,
        max_rows: usize,
        mut visit: impl FnMut(Range<usize>) -> bool,
    ) {
        let Some(SuspendedWindow::Payload(head)) = &self.active_window else {
            return;
        };
        let Some(open) = self.state.stage.as_open() else {
            return;
        };
        let head_selected = head.sel.selected_count();
        let mut offset = budget.offset.saturating_sub(head_selected);
        let mut limit = budget
            .limit
            .unwrap_or(usize::MAX)
            .saturating_sub(head_selected.saturating_sub(budget.offset));
        let mut next_start = head.rg_start + head.sel.len();
        let end = next_start.saturating_add(max_rows);
        for tail in &open.pending_windows {
            if limit == 0
                || next_start >= end
                || tail.rg_start != next_start
                || !tail.filters_done()
            {
                break;
            }
            let len = tail.sel.len();
            let survivors = tail.sel.selected_count();
            if offset >= survivors {
                offset -= survivors;
            } else {
                for run in tail.sel.iter_runs_in_prefix(end - next_start) {
                    let skip = offset.min(run.len());
                    offset -= skip;
                    let take = limit.min(run.len() - skip);
                    if take != 0 {
                        let start = tail.rg_start + run.start + skip;
                        limit -= take;
                        if !visit(start..start + take) || limit == 0 {
                            return;
                        }
                    }
                }
            }
            next_start += len;
        }
    }

    /// Advances a row group against a caller-supplied on-demand
    /// [`ResidencySource`], yielding [`DecodeStep::NeedLeaves`] whenever
    /// required filter or output leaves are not yet available.
    pub(crate) fn step_with_source<S>(
        &mut self,
        source: &mut S,
        budget: &mut RowBudget,
        pool: Option<&mut BufPool>,
    ) -> Result<DecodeStep>
    where
        S: ResidencySource<Missing = LeafDemand>,
    {
        match self.run_step(source, budget, pool)? {
            RawStep::Batch(batch) => {
                self.state.metrics.record_emitted(batch.num_rows());
                Ok(DecodeStep::Batch(batch))
            }
            RawStep::NeedLeaves(demand) => Ok(DecodeStep::NeedLeaves(demand)),
            RawStep::Done => Ok(DecodeStep::Done),
        }
    }

    /// Advances a proven-resident row group, recording emission counters and
    /// statically ruling out [`RawStep::NeedLeaves`] via `resident`.
    pub(crate) fn step_resident(
        &mut self,
        resident: Resident,
        budget: &mut RowBudget,
        pool: Option<&mut BufPool>,
    ) -> Option<Result<IrBatch>> {
        let mut source = AllResident(resident);
        match self.run_step(&mut source, budget, pool) {
            Ok(RawStep::Batch(batch)) => {
                self.state.metrics.record_emitted(batch.num_rows());
                Some(Ok(batch))
            }
            Ok(RawStep::NeedLeaves(never)) => match never {},
            Ok(RawStep::Done) => None,
            Err(err) => Some(Err(err)),
        }
    }

    /// Wraps [`Self::step_raw`] with page-metric draining, shared-page cache
    /// cleanup, cursor selector release, and terminal failure transition.
    fn run_step<S: ResidencySource>(
        &mut self,
        source: &mut S,
        budget: &mut RowBudget,
        pool: Option<&mut BufPool>,
    ) -> Result<RawStep<S::Missing>> {
        let result = self.step_raw(source, budget, pool);
        self.state.drain_page_metrics();
        match result {
            Ok(RawStep::Batch(batch)) => {
                if self.state.cursor.is_finished()
                    || matches!(self.state.stage, DecodePhase::Drained)
                    || budget.limit == Some(0)
                {
                    self.state.cursor.release_storage();
                }
                Ok(RawStep::Batch(batch))
            }
            Ok(RawStep::Done) => {
                if self.state.cursor.is_finished()
                    || matches!(self.state.stage, DecodePhase::Drained)
                    || budget.limit == Some(0)
                {
                    self.state.cursor.release_storage();
                }
                self.state.clear_shared_pages();
                Ok(RawStep::Done)
            }
            Err(err) => {
                self.state.stage = DecodePhase::Failed;
                self.state.cursor.release_storage();
                self.active_window = None;
                self.state.clear_shared_pages();
                Err(err)
            }
            Ok(RawStep::NeedLeaves(missing)) => Ok(RawStep::NeedLeaves(missing)),
        }
    }

    /// Single demand-driven window loop producing the next non-empty batch
    /// (joining and coalescing consecutive resident surviving windows up to
    /// `batch_size` / `batch_bytes`), suspending with `RawStep::NeedLeaves`
    /// only when required bytes are absent and no decoded batch is waiting to
    /// be returned, or returning `RawStep::Done`.
    fn step_raw<S: ResidencySource>(
        &mut self,
        source: &mut S,
        budget: &mut RowBudget,
        mut pool: Option<&mut BufPool>,
    ) -> Result<RawStep<S::Missing>> {
        if matches!(self.state.stage, DecodePhase::Failed)
            || (!self.state.started && !source.is_on_demand() && self.is_done_with(*budget))
        {
            return Ok(RawStep::Done);
        }
        if let Some(batch) = self.state.output.pop_batch() {
            return Ok(RawStep::Batch(batch));
        }
        if matches!(self.state.stage, DecodePhase::Drained) || budget.limit == Some(0) {
            return Ok(
                match self
                    .state
                    .output
                    .take_projection_none(self.state.output_plan.schema())?
                {
                    Some(batch) => RawStep::Batch(batch),
                    None => RawStep::Done,
                },
            );
        }

        if !self.state.started {
            self.state.started = true;
            self.state.metrics.decode.row_groups_read = 1;
        }

        if !self.has_residual_filters() {
            debug_assert_eq!(budget.offset, 0);
        }
        // Fast path: Columns::None without active residual filters emits one
        // 0-column batch for all selected rows in the row group (subject to limit).
        if self.state.is_zero_column() && !self.has_residual_filters() {
            let available = self.state.cursor.remaining_selected();
            let take = match budget.limit {
                Some(lim) => available.min(lim),
                None => available,
            };
            if let Some(lim) = &mut budget.limit {
                *lim -= take;
            }
            // Advance cursor to end in O(1) without allocating a bitmask.
            let rem = self.state.cursor.remaining_rows();
            self.state.cursor.finish();
            self.state.orig_rg_cursor += rem;
            self.state.selected_ordinal += available;
            self.state.metrics.surviving_rows += take;
            self.state.stage = DecodePhase::Drained;
            let carried = self.state.output.take_projection_none_raw();
            let total_rows = take + carried;
            if total_rows == 0 {
                return Ok(RawStep::Done);
            }
            self.state.metrics.decode.rows_decoded += take as u64;
            let batch = IrBatch::try_new(Arc::clone(self.state.schema()), Vec::new(), total_rows)?;
            return Ok(RawStep::Batch(batch));
        }

        let mut accum: Vec<IrBatch> = Vec::new();
        let mut coalesce_budget: Option<IrCoalesceBudget> = None;
        let mut accum_rows = 0usize;
        let mut accum_bytes = 0usize;

        let pending_missing = loop {
            if budget.limit == Some(0) {
                break None;
            }
            if !self.state.is_zero_column()
                && (accum_rows >= self.state.batch_size || accum_bytes >= self.state.batch_bytes)
            {
                break None;
            }

            let step_win = match self.active_window.take() {
                Some(existing) => existing,
                None => {
                    let Some(win) = self.pop_or_take_window(accum_rows, *budget) else {
                        break None;
                    };
                    SuspendedWindow::Filter(win)
                }
            };

            let mut win = match step_win {
                SuspendedWindow::Filter(mut win) => {
                    if !win.filters_done()
                        && source.is_on_demand()
                        && self
                            .filters
                            .as_ref()
                            .is_some_and(FilterRuntime::has_active_zero_io_virtual_filters)
                    {
                        run_virtual_prepass(&mut self.state, self.filters.as_mut(), &mut win)?;
                        if !win.filters_done()
                            && let Some(bounds) = win.sel.selected_bounds()
                            && (bounds.start > 0 || bounds.end < win.sel.len())
                        {
                            self.state.trim_payload_window(&mut win, bounds);
                        }
                    }
                    if !win.filters_done() {
                        if let Err(missing) =
                            source.ensure(&mut self.state, ColumnUsage::FILTER, win.row_range())
                        {
                            self.active_window = Some(SuspendedWindow::Filter(win));
                            break Some(missing);
                        }
                        run_filters(
                            &mut self.state,
                            self.filters.as_mut(),
                            &mut win,
                            pool.as_deref_mut(),
                        )?;
                    }

                    let cur_len = win.sel.len();
                    let survivors = win.sel.selected_count();
                    if survivors == 0 {
                        self.state.skip_undecoded_and_advance(&win, cur_len, 0);
                        continue;
                    }
                    if budget.offset >= survivors {
                        self.state
                            .commit_window_survivors(survivors, win.filter_accounted, budget);
                        self.state
                            .skip_undecoded_and_advance(&win, cur_len, survivors);
                        continue;
                    }
                    if self.state.is_zero_column() {
                        let (_, take_n) = self.state.commit_window_survivors(
                            survivors,
                            win.filter_accounted,
                            budget,
                        );
                        self.state
                            .skip_undecoded_and_advance(&win, cur_len, survivors);
                        self.state.output.carry_projection_none(take_n);
                        continue;
                    }

                    if !source.is_on_demand() {
                        let max_survivors = self.state.batch_size.saturating_sub(accum_rows);
                        join_following_windows(
                            &mut self.state,
                            self.filters.as_mut(),
                            &mut win,
                            *budget,
                            max_survivors,
                            pool.as_deref_mut(),
                        )?;
                    }
                    win
                }
                SuspendedWindow::Payload(win) => win,
            };

            let room = self.state.batch_size - accum_rows;
            self.state.truncate_payload_window(&mut win, *budget, room);
            if self.has_residual_filters()
                && source.is_on_demand()
                && self.state.output_columns() > 0
            {
                self.state.narrow_on_demand_payload_window(&mut win, source);
            }

            if self.state.output_columns() > 0 {
                if let Err(missing) =
                    source.ensure(&mut self.state, ColumnUsage::OUTPUT, win.row_range())
                {
                    self.active_window = Some(SuspendedWindow::Payload(win));
                    break Some(missing);
                }
                let has_residual_filters = self.has_residual_filters();
                self.state.ensure_output_columns_decoded(
                    &mut win,
                    has_residual_filters,
                    pool.as_deref_mut(),
                )?;
            }

            let batch = match self
                .state
                .commit_and_emit_window(win, budget, pool.as_deref_mut())?
            {
                WindowOutcome::Empty | WindowOutcome::Skipped => continue,
                WindowOutcome::ProjectionNone(rows) => {
                    self.state.output.carry_projection_none(rows);
                    continue;
                }
                WindowOutcome::Batch(batch) => batch,
            };

            debug_assert!(batch.num_rows() <= room);

            // Fast path: on-demand window, full-size, near-full (> half
            // batch_size), or single-shot unfiltered batch -> return
            // immediately without concat copying.
            if accum.is_empty()
                && (source.is_on_demand()
                    || batch.num_rows() > self.state.batch_size / 2
                    || !self.has_residual_filters())
            {
                return Ok(RawStep::Batch(batch));
            }

            // Coalesce small surviving windows up to `self.state.batch_size` /
            // `self.state.batch_bytes`.
            let batch_mem = retained_batch_bytes(&batch);
            if let Some(cb) = &coalesce_budget
                && (!cb.admits(&batch)
                    || accum_bytes.saturating_add(batch_mem) > self.state.batch_bytes)
            {
                self.state.output.push_batch(batch);
                break None;
            }
            accum_rows += batch.num_rows();
            accum_bytes = accum_bytes.saturating_add(batch_mem);
            match &mut coalesce_budget {
                Some(cb) => cb.add(&batch)?,
                None => coalesce_budget = Some(IrCoalesceBudget::new(&batch)?),
            }
            accum.push(batch);
        };

        if !accum.is_empty() {
            let combined = concat_ir_batches(self.state.schema(), accum)?;
            return Ok(RawStep::Batch(combined));
        }
        if let Some(missing) = pending_missing {
            return Ok(RawStep::NeedLeaves(missing));
        }
        Ok(
            match self
                .state
                .output
                .take_projection_none(self.state.output_plan.schema())?
            {
                Some(batch) => RawStep::Batch(batch),
                None => RawStep::Done,
            },
        )
    }

    /// Pops the next [`RowWindow`] or pulls a new window from `self.state.cursor`
    /// (skipping leading unselected runs in O(1)).
    fn pop_or_take_window(&mut self, accum_rows: usize, budget: RowBudget) -> Option<RowWindow> {
        let open = self.state.stage.as_open_mut()?;
        if let Some(win) = open.pending_windows.pop_front() {
            return Some(win);
        }
        // Skip leading unselected runs without allocating a bitmask.
        let lead_skip = self.state.cursor.take_leading_skip();
        if lead_skip > 0 {
            for cursor in &mut open.columns {
                cursor.pending_skips += lead_skip;
            }
            self.state.orig_rg_cursor += lead_skip;
        }
        if self.state.cursor.is_finished() {
            return None;
        }
        let has_residual_filters = self.has_residual_filters();
        let max_len = DecodeState::cap_window_len(
            has_residual_filters,
            if self.state.is_zero_column() {
                self.state
                    .window_rows
                    .clamp(1, PROJECTION_NONE_FILTER_WINDOW)
            } else if !has_residual_filters {
                let need = self.state.batch_size.saturating_sub(accum_rows).max(1);
                match budget.limit {
                    Some(lim) => need.min(lim.max(1)),
                    None => need,
                }
            } else {
                self.state.window_rows.max(1)
            },
        );
        let has_filters = self
            .filters
            .as_ref()
            .is_some_and(FilterRuntime::has_filters);
        let rg_start = self.state.orig_rg_cursor;
        Some(
            self.state
                .take_cursor_window(has_filters, rg_start, max_len),
        )
    }
}

/// Running representability bounds for native small-batch coalescing.
struct IrCoalesceBudget {
    columns: Vec<IrColumnBudget>,
}

impl IrCoalesceBudget {
    fn new(first: &IrBatch) -> Result<Self> {
        let columns = first
            .columns()
            .iter()
            .zip(first.schema().fields())
            .map(|(col, field)| IrColumnBudget::new(col, field.data_type()))
            .collect::<Result<_>>()?;
        Ok(Self { columns })
    }

    fn admits(&self, next: &IrBatch) -> bool {
        self.columns.len() == next.num_columns()
            && self
                .columns
                .iter()
                .zip(next.columns())
                .zip(next.schema().fields())
                .all(|((budget, col), field)| budget.admits(col, field.data_type()))
    }

    fn add(&mut self, next: &IrBatch) -> Result<()> {
        if self.columns.len() != next.num_columns() {
            return Err(ParquetError::invalid_input(
                "column layout or range does not match native concatenation",
            ));
        }
        for ((budget, col), field) in self
            .columns
            .iter_mut()
            .zip(next.columns())
            .zip(next.schema().fields())
        {
            budget.add(col, field.data_type())?;
        }
        Ok(())
    }
}
