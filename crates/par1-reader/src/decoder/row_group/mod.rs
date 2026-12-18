//! [`RowGroupStepper`]: demand-driven and resident decoding of one row group
//! from owned column-chunk or sparse-page bytes, including discontinuous
//! [`RowSelection`] cursors, conjunctive row filters, short-read tail
//! preservation, consecutive resident window joining, and small-batch
//! coalescing.

mod columns;
mod filter;
mod join;
mod types;
pub(super) mod window_state;

use std::collections::{HashMap, VecDeque};
#[cfg(test)]
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::ParquetError;
use par1_ir::schema::IrSchema;

use super::metrics::{DecodeMetrics, FilterMetrics};
#[cfg(test)]
use crate::leaf::FlatLeafDecoder;
use crate::metadata::validate::ValidatedOffsetIndex;
use crate::nested::BatchBudget;
use crate::page::SharedPageCache;
use crate::selection::{OwnedSelectionCursor, RowSelection};
use crate::value::ChunkOptions;

#[cfg(test)]
use types::ColumnDecoder;
pub(crate) use types::{
    BoundColumn, BoundLeaf, ChunkBytes, ColumnUsage, FilterBinding, LeafChunk, Resident,
    RowGroupInit, RowGroupStep,
};
use types::{
    ColumnCursor, OpenRowGroup, OutputBuffer, PayloadPageTracker, RowGroupMetrics, RowGroupStage,
    StepWindow,
};
pub(super) use types::{FilterRuntime, LeafDemand, RowBudget};

/// Window size used to evaluate `FilterOnly` columns when `Projection::None`
/// emits one coalesced 0-column batch per row group.
pub(super) const PROJECTION_NONE_FILTER_WINDOW: usize = 8192;

/// Column, cursor, output-buffer, and counter state of a [`RowGroupStepper`],
/// stored separately from [`FilterRuntime`] so filter execution can borrow both
/// disjointly.
#[derive(Debug)]
pub(crate) struct RowGroupState {
    row_group: usize,
    /// Total rows spanned by the initial selection (matching the row group's
    /// footer row count), checked lazily as each column decoder opens.
    rg_total_rows: u64,
    /// Row count cap (`selection.selected_rows().min(batch_size)`) used when
    /// folding newly delivered leaves into decoded working-state estimates.
    initial_batch_rows: usize,
    /// Row-group-local cursor of the next unfinalized window.
    orig_rg_cursor: usize,
    /// Initial-selection rows finalized before `orig_rg_cursor`.
    selected_ordinal: usize,
    /// Streaming cursor over the row group's initial [`RowSelection`].
    cursor: OwnedSelectionCursor,
    schema: Arc<IrSchema>,
    estimated_decode_state_bytes: usize,
    /// Physical leaves already accounted in `estimated_decode_state_bytes`.
    estimated_leaves: Vec<usize>,
    /// Whether decoding has entered its first batch step.
    started: bool,
    metrics: RowGroupMetrics,
    batch_size: usize,
    batch_bytes: usize,
    window_rows: usize,
    columns: Arc<[BoundColumn]>,
    /// Number of output columns (`0..output_columns`); columns at
    /// `output_columns..` are filter-only.
    output_columns: usize,
    /// Number of columns actually opened for this RG (`columns.len()` when
    /// filters are attached, else `output_columns`).
    active_columns: usize,
    options: ChunkOptions,
    stage: RowGroupStage,
    /// Buffered ready batches (or coalesced `Projection::None` count) waiting
    /// to be emitted.
    output: OutputBuffer,
    /// Compressed bytes currently held by this decoder, for memory accounting.
    chunk_bytes: u64,
    /// Validated `OffsetIndex`es of active indexed leaves so window extraction
    /// stops before any skipped run that omits a sparse page.
    leaf_page_indexes: Vec<ValidatedOffsetIndex>,
    /// Per-leaf payload page survival trackers for adaptive scheduling.
    payload_page_trackers: Vec<PayloadPageTracker>,
    /// Validated `OffsetIndex` per payload leaf so contiguous chunks can skip
    /// whole unselected V1 data pages without decoding levels or bodies.
    leaf_offset_indexes: HashMap<usize, ValidatedOffsetIndex>,
    /// Whether dictionary-page filter pre-evaluation and whole-page skipping
    /// are enabled.
    dictionary_pruning: bool,
    /// Memory budget (bytes) for dictionary-page filter pre-evaluation.
    dict_filter_budget: usize,
    /// Reusable per-batch column-index scratch buffer for `ensure_*_decoded`.
    scratch_to_decode: Vec<usize>,
    /// Whether any active column (`0..active_columns`) is nested.
    has_nested_columns: bool,
    /// Row-group-scoped decompressed page cache shared ONLY by physical leaves
    /// present in both a `FilterOnly` flat column and an `OutputOnly` nested
    /// column (`None` for all other row groups).
    shared_pages: Option<(Arc<SharedPageCache>, Vec<usize>)>,
}

impl RowGroupState {
    #[inline]
    fn clear_shared_pages(&self) {
        if let Some((cache, _)) = &self.shared_pages {
            cache.clear();
        }
    }

    fn rows_left_with(&self, active_window: Option<&StepWindow>, budget: RowBudget) -> usize {
        if matches!(self.stage, RowGroupStage::Failed) {
            return 0;
        }
        let ready = self.output.ready_rows();
        if matches!(self.stage, RowGroupStage::Drained) {
            return ready;
        }
        let active_sel = active_window.map_or(0, |w| w.window().sel.selected_count());
        let pending_sel: usize = match &self.stage {
            RowGroupStage::Open(open) => open
                .pending_windows
                .iter()
                .map(|w| w.sel.selected_count())
                .sum(),
            RowGroupStage::Drained | RowGroupStage::Failed => 0,
        };
        let remaining = active_sel + pending_sel + self.cursor.remaining_selected();
        let capped = match budget.limit {
            Some(lim) => remaining.min(lim),
            None => remaining,
        };
        ready + capped
    }

    fn tighten(&mut self, rows: usize, budget: &mut RowBudget) {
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

/// Demand-driven decoding state machine for one row group owned by
/// [`FileDecoder`](super::FileDecoder) across both bulk 1-RTT row-group
/// fetches and late-materialization `FilterFirst` fetches.
#[derive(Debug)]
pub(crate) struct RowGroupStepper {
    pub(super) state: RowGroupState,
    pub(super) filters: Option<FilterRuntime>,
    active_window: Option<StepWindow>,
}

impl RowGroupStepper {
    /// Creates a row-group stepper with all active column cursors initially
    /// unopened so filter and payload columns open lazily as their bytes arrive
    /// and stay open across windows.
    pub(crate) fn new(init: RowGroupInit) -> Self {
        let dynamic = init.filters.is_some();
        let active_columns = if dynamic {
            init.columns.len()
        } else {
            init.output_columns
        };
        let active_slice = &init.columns[..active_columns];
        let has_nested_columns = active_slice.iter().any(|c| c.nested.is_some());
        let shared_pages = if has_nested_columns && dynamic {
            let mut shared_leaves = Vec::new();
            for col in active_slice {
                if col.usage.is_filter_only()
                    && col.nested.is_none()
                    && let Some(leaf) = col.leaves.first()
                {
                    let leaf_idx = leaf.leaf;
                    let used_in_nested_output =
                        init.columns[..init.output_columns].iter().any(|o| {
                            o.usage.is_output_only()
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
            .filter_map(|c| c.nested.as_ref())
            .map(|f| f.weight())
            .fold(0, u64::saturating_add);
        let batch_budget =
            BatchBudget::with_batch_bytes(weight, init.batch_bytes, init.options.max_row_bytes);
        let rg_total_rows = init.selection.total_rows() as u64;
        let initial_batch_rows = init.selection.selected_rows().min(init.batch_size);
        let mut leaf_offset_indexes = HashMap::with_capacity(init.payload_page_indexes.len());
        let mut payload_page_trackers = Vec::with_capacity(init.payload_page_indexes.len());
        for (leaf, oi) in init.payload_page_indexes {
            leaf_offset_indexes.insert(leaf, oi.clone());
            payload_page_trackers.push(PayloadPageTracker::new(oi));
        }
        let batch_size = if init.output_columns == 0 {
            init.batch_size
        } else {
            init.batch_size.max(1)
        };
        let window_rows = init.window_rows.max(1);

        Self {
            state: RowGroupState {
                row_group: init.row_group,
                rg_total_rows,
                initial_batch_rows,
                orig_rg_cursor: 0,
                selected_ordinal: 0,
                cursor: OwnedSelectionCursor::new(init.selection),
                schema: init.schema,
                estimated_decode_state_bytes: 0,
                estimated_leaves: Vec::new(),
                started: false,
                metrics: RowGroupMetrics::default(),
                batch_size,
                batch_bytes: init.batch_bytes,
                window_rows,
                columns: init.columns,
                output_columns: init.output_columns,
                active_columns,
                options: ChunkOptions {
                    max_batch_bytes: Some(init.batch_bytes.max(1)),
                    ..init.options
                },
                stage: RowGroupStage::Open(OpenRowGroup {
                    columns: (0..active_columns)
                        .map(|_| ColumnCursor::unopened())
                        .collect(),
                    staged_chunks: HashMap::new(),
                    live_sparse_pages: HashMap::new(),
                    budget: batch_budget,
                    pending_windows: VecDeque::new(),
                }),
                output: OutputBuffer::new(init.output_columns),
                chunk_bytes: 0,
                leaf_page_indexes: init.leaf_page_indexes,
                payload_page_trackers,
                leaf_offset_indexes,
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

    /// Test helper building a row-group stepper over already-open flat column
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
        let mut stepper = Self::new(RowGroupInit {
            row_group: 0,
            selection: RowSelection::all(len),
            schema,
            columns,
            output_columns: col_count,
            batch_size,
            batch_bytes: 16 * 1024 * 1024,
            window_rows: batch_size.max(1),
            options: ChunkOptions::default(),
            filters: None,
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            dictionary_pruning: true,
            dict_filter_budget: 16 * 1024 * 1024,
        });
        stepper.state.orig_rg_cursor = row_range.start;
        stepper.state.stage = RowGroupStage::Open(OpenRowGroup {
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
        stepper
    }

    /// Mutable access to underlying column and staging state for
    /// [`LeafFetchStore`](super::plan::LeafFetchStore) delivery.
    #[inline]
    pub(crate) fn state_mut(&mut self) -> &mut RowGroupState {
        &mut self.state
    }

    /// Replaces the cursor of an unstarted static stepper after
    /// `FileDecoder::tighten_limit` trims its selection before initial chunk
    /// delivery.
    pub(crate) fn replace_unstarted_selection(&mut self, selection: &RowSelection) {
        debug_assert!(!self.state.started && self.active_window.is_none());
        self.state.cursor = OwnedSelectionCursor::new(selection.clone());
    }

    #[inline]
    pub(crate) fn row_group(&self) -> usize {
        self.state.row_group
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn schema(&self) -> &Arc<IrSchema> {
        &self.state.schema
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
        if !self.is_dynamic() || rows_decoded == 0 {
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
        Some((self.state.metrics.total_survivors as f64 / rows_decoded as f64).clamp(0.0, 1.0))
    }

    /// Compressed-byte-weighted payload page survival ratio for indexed payload
    /// columns, or `None` when no indexed payload pages were candidates.
    pub(crate) fn payload_bytes_survival_ratio(&self) -> Option<f64> {
        let rows_decoded = self.state.metrics.decode.rows_decoded;
        if !self.is_dynamic() || rows_decoded == 0 {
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
        if !self.is_dynamic()
            || budget.limit == Some(0)
            || !self.state.cursor.is_finished()
            || self.active_window.is_some()
        {
            return None;
        }
        let complete = match &self.state.stage {
            RowGroupStage::Open(open) => open
                .pending_windows
                .iter()
                .all(|w| w.filters_done() && w.sel.is_empty()),
            RowGroupStage::Drained => true,
            RowGroupStage::Failed => false,
        };
        complete.then_some(self.state.metrics.total_survivors != 0)
    }

    /// Per-filter evaluation metrics accumulated for this row group.
    pub(crate) fn filter_metrics(&self) -> &[FilterMetrics] {
        self.filters.as_ref().map_or(&[], |f| &f.stats.metrics)
    }

    /// Per-filter scanned row counts aligned with [`Self::filter_metrics`].
    pub(crate) fn filter_input_rows(&self) -> &[u64] {
        self.filters.as_ref().map_or(&[], |f| &f.stats.input_rows)
    }

    /// Whether this stepper runs dynamic row filters.
    #[inline]
    pub(crate) fn is_dynamic(&self) -> bool {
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

    /// Whether this stepper returns nothing more under `budget`.
    #[inline]
    pub(crate) fn is_done_with(&self, budget: RowBudget) -> bool {
        self.rows_left_with(budget) == 0
    }

    /// Total rows emitted across this row group.
    #[inline]
    pub(crate) fn total_emitted_ever(&self) -> usize {
        self.state.metrics.total_emitted_ever
    }

    /// Total post-filter surviving rows seen across this row group.
    #[inline]
    pub(crate) fn total_survivors(&self) -> usize {
        self.state.metrics.total_survivors
    }

    /// Caps `budget` and any buffered output to return at most `remaining_rows`
    /// more rows.
    pub(crate) fn tighten(&mut self, remaining_rows: usize, budget: &mut RowBudget) {
        self.state.tighten(remaining_rows, budget);
    }

    /// The counters accumulated for this row group.
    #[inline]
    pub(crate) fn metrics(&self) -> DecodeMetrics {
        self.state.metrics.decode
    }

    /// The compressed bytes this stepper holds, until it is done under `budget`.
    pub(crate) fn buffered_bytes_with(&self, budget: RowBudget) -> u64 {
        match (&self.state.stage, self.is_done_with(budget)) {
            (RowGroupStage::Failed | RowGroupStage::Drained, _) | (_, true) => 0,
            _ => self.state.chunk_bytes,
        }
    }
}

/// The error of a column chunk that ends before the rows its footer gives.
fn chunk_ended(column: &BoundColumn, row_group: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "The column chunk of {} in row group {row_group} ends before its rows",
        column.name()
    ))
}
