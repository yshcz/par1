//! [`RowGroupDecoder`]: the decoding of the rows of one row group from bytes it
//! owns, including discontinuous [`RowSelection`] cursors, conjunctive row
//! filters, short-read tail preservation, and small-batch coalescing.

mod columns;
mod filter;
mod join;
mod types;
mod window_state;

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrBatch;
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrSchema;

use super::{DecodeMetrics, FilterMetrics, RowGroupReport};
#[cfg(test)]
use crate::flat::FlatLeafDecoder;
use crate::metadata::validate::ValidatedOffsetIndex;
use crate::nested::BatchBudget;
use crate::page::SharedPageCache;
use crate::selection::OwnedSelectionCursor;
#[cfg(test)]
use crate::selection::RowSelection;
use crate::value::ChunkOptions;

#[cfg(test)]
use types::ColumnDecoder;
pub(crate) use types::{
    BoundColumn, BoundLeaf, ChunkBytes, ColumnUsage, FilterBinding, HandoffStats, LeafChunk,
    RowGroupInit, RowWindow, WindowFilterStep,
};
use types::{
    ColumnCursor, OpenRowGroup, OutputBuffer, PayloadPageTracker, RowGroupMetrics, RowGroupStage,
};
pub(super) use types::{FilterRuntime, RowBudget};

/// Window size used to evaluate `FilterOnly` columns when `Projection::None`
/// emits one coalesced 0-column batch per row group.
pub(super) const PROJECTION_NONE_FILTER_WINDOW: usize = 8192;

/// Column, cursor, output-buffer, and counter state of a [`RowGroupDecoder`],
/// stored separately from [`FilterRuntime`] so filter execution can borrow both
/// disjointly.
#[derive(Debug)]
struct RowGroupState {
    row_group: usize,
    /// Bounding RG-local row span reported by [`RowGroupDecoder::row_range`].
    row_range: Range<usize>,
    /// Row-group-local cursor of the next unfinalized window.
    orig_rg_cursor: usize,
    /// Initial-selection rows finalized before `orig_rg_cursor`.
    selected_ordinal: usize,
    /// Streaming cursor over the row group's initial [`RowSelection`].
    cursor: OwnedSelectionCursor,
    schema: Arc<IrSchema>,
    estimated_memory_bytes: usize,
    estimated_decode_state_bytes: usize,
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
    /// Per-leaf payload page survival trackers for
    /// [`RowGroupReport::pages_survival_ratio`].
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

    fn rows_left_with(&self, budget: RowBudget) -> usize {
        if matches!(self.stage, RowGroupStage::Failed) {
            return 0;
        }
        let ready = self.output.ready_rows();
        if matches!(self.stage, RowGroupStage::Drained) {
            return ready;
        }
        let pending_sel: usize = match &self.stage {
            RowGroupStage::Open(open) => open
                .pending_windows
                .iter()
                .map(|w| w.sel.selected_count())
                .sum(),
            _ => 0,
        };
        let remaining = pending_sel + self.cursor.remaining_selected();
        let capped = match budget.limit {
            Some(lim) => remaining.min(lim),
            None => remaining,
        };
        ready + capped
    }

    #[inline]
    fn is_done_with(&self, budget: RowBudget) -> bool {
        self.rows_left_with(budget) == 0
    }

    fn tighten(&mut self, rows: usize, budget: &mut RowBudget, dynamic: bool) {
        let ready = self.output.ready_rows();
        if rows <= ready {
            self.output.trim(rows);
            budget.limit = Some(0);
        } else {
            let extra = rows - ready;
            budget.limit = Some(budget.limit.map_or(extra, |existing| existing.min(extra)));
        }
        if !dynamic
            && self.output.is_empty()
            && self.cursor.is_remaining_contiguous()
            && self.metrics.emitted_rg_end == self.orig_rg_cursor
        {
            // Keep contiguous `row_range` tight for static contiguous ranges.
            let left = self.rows_left_with(*budget);
            let candidate_end = self.metrics.emitted_rg_end.saturating_add(left);
            if candidate_end < self.row_range.end {
                self.row_range.end = candidate_end;
            }
        }
    }
}

/// Decodes selected rows of one row group from owned column-chunk bytes into
/// [`IrBatch`]es.
///
/// A [`RowGroupDecoder`] is `Send + 'static` and self-contained: it owns every
/// compressed column chunk it needs and yields batches of up to the configured
/// batch size. Once finished (or dropped early), [`Self::into_report`]
/// produces a [`RowGroupReport`](super::RowGroupReport) for
/// [`FileDecoder::report_row_group`](crate::FileDecoder::report_row_group).
///
/// A batch is shorter than the batch size also when a column cannot hold more
/// of the rows in one array (a `Utf8` or `Binary` column past the 2 GiB of its
/// 32-bit offsets, a `FixedSizeBinary` column past 2 GiB of values), or when
/// the rows of the nested columns hold more than the estimated bytes of a batch
/// (see `crate::nested`): the batch is cut to the rows every column holds, and
/// the next one starts after them. A row of nested columns past the limit on
/// one row is an error.
#[derive(Debug)]
pub struct RowGroupDecoder {
    state: RowGroupState,
    filters: Option<FilterRuntime>,
    /// Owned offset/limit budget for standalone calls on this decoder.
    budget: RowBudget,
    /// Reusable batch payload and validity buffers for [`Self::next_batch_into`].
    pool: BufPool,
}

impl RowGroupDecoder {
    /// Creates a row group decoder from a [`RowGroupInit`].
    pub(crate) fn new(init: RowGroupInit) -> Self {
        let dynamic = init.filters.is_some();
        let active_columns = if dynamic {
            init.columns.len()
        } else {
            init.output_columns
        };
        let has_nested_columns = init.columns[..active_columns]
            .iter()
            .any(|c| c.nested.is_some());
        let shared_pages = if has_nested_columns && dynamic {
            let mut shared_leaves = Vec::new();
            for col in &init.columns[..active_columns] {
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
        let row_range = OwnedSelectionCursor::selected_bounds(&init.selection);
        let mut leaf_offset_indexes = HashMap::with_capacity(init.payload_page_indexes.len());
        let mut payload_page_trackers = Vec::with_capacity(init.payload_page_indexes.len());
        for (leaf, oi) in init.payload_page_indexes {
            leaf_offset_indexes.insert(leaf, oi.clone());
            payload_page_trackers.push(PayloadPageTracker::new(oi));
        }
        let chunk_bytes: u64 = init.chunks.values().map(|c| c.bytes.byte_len()).sum();
        let rows = init.selection.selected_rows().min(init.batch_size);
        let batches: usize = init
            .chunks
            .values()
            .map(|c| {
                let per_row = c.uncompressed_size / c.meta.num_rows.max(1);
                usize::try_from(per_row)
                    .unwrap_or(usize::MAX)
                    .saturating_mul(rows)
            })
            .fold(0, usize::saturating_add);
        let emitted_rg_end = row_range.start;
        let batch_size = if init.output_columns == 0 {
            init.batch_size
        } else {
            init.batch_size.max(1)
        };
        let window_rows = init.window_rows.max(1);

        Self {
            state: RowGroupState {
                row_group: init.row_group,
                row_range,
                orig_rg_cursor: 0,
                selected_ordinal: 0,
                cursor: OwnedSelectionCursor::new(init.selection),
                schema: init.schema,
                estimated_memory_bytes: usize::try_from(chunk_bytes)
                    .unwrap_or(usize::MAX)
                    .saturating_add(batches),
                estimated_decode_state_bytes: batches,
                metrics: RowGroupMetrics::new(emitted_rg_end),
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
                stage: RowGroupStage::Staged(init.chunks),
                output: OutputBuffer::new(init.output_columns),
                chunk_bytes,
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
            budget: init.budget,
            pool: BufPool::new(),
        }
    }

    /// Creates an incremental `RowGroupDecoder` for `FetchPolicy::FilterFirst`:
    /// starts in `RowGroupStage::Open` with all column cursors unopened so
    /// filter and payload columns open lazily as their pages arrive and stay
    /// open across windows (zero boundary page re-decompressions).
    pub(crate) fn new_incremental(init: RowGroupInit) -> Self {
        let mut decoder = Self::new(init);
        let active_slice = &decoder.state.columns[..decoder.state.active_columns];
        let weight = active_slice
            .iter()
            .filter_map(|c| c.nested.as_ref())
            .map(|f| f.weight())
            .fold(0, u64::saturating_add);
        let budget = BatchBudget::with_batch_bytes(
            weight,
            decoder.state.batch_bytes,
            decoder.state.options.max_row_bytes,
        );
        decoder.state.metrics.handoff.decode.row_groups_read = 1;
        decoder.state.stage = RowGroupStage::Open(OpenRowGroup {
            columns: (0..decoder.state.active_columns)
                .map(|_| ColumnCursor::unopened())
                .collect(),
            staged_chunks: HashMap::new(),
            live_sparse_pages: HashMap::new(),
            budget,
            pending_windows: VecDeque::new(),
        });
        decoder
    }

    /// A row group decoder over column decoders made already, at the start of
    /// `row_range` (used by decoder unit tests).
    #[cfg(test)]
    pub(crate) fn with_decoders(
        row_range: Range<usize>,
        schema: Arc<IrSchema>,
        columns: Arc<[BoundColumn]>,
        decoders: Vec<FlatLeafDecoder>,
        batch_size: usize,
    ) -> Self {
        let len = row_range.len();
        let col_count = decoders.len();
        let mut decoder = Self::new(RowGroupInit {
            row_group: 0,
            selection: RowSelection::all(len),
            schema,
            columns,
            output_columns: col_count,
            chunks: HashMap::new(),
            batch_size,
            batch_bytes: 16 * 1024 * 1024,
            window_rows: batch_size.max(1),
            options: ChunkOptions::default(),
            filters: None,
            budget: RowBudget::default(),
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            dictionary_pruning: true,
            dict_filter_budget: 16 * 1024 * 1024,
        });
        decoder.state.row_range = row_range.clone();
        decoder.state.orig_rg_cursor = row_range.start;
        decoder.state.metrics.emitted_rg_end = row_range.start;
        decoder.state.stage = RowGroupStage::Open(OpenRowGroup {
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

    /// The row group this decoder decodes.
    pub fn row_group(&self) -> usize {
        self.state.row_group
    }

    /// The rows of the row group this decoder yields, in row-group-local
    /// coordinates, from when it was handed out: for a decoder of the rest of
    /// a row group ([`FileDecoder::poll_row_group`](crate::FileDecoder::poll_row_group)
    /// after [`poll_batch`](crate::FileDecoder::poll_batch)), the rest only.
    pub fn row_range(&self) -> Range<usize> {
        self.state.row_range.clone()
    }

    /// The schema of the batches this decoder yields.
    pub fn schema(&self) -> &Arc<IrSchema> {
        &self.state.schema
    }

    /// An estimate of this decoder's peak working memory in bytes: its chunks,
    /// and a batch of every column at the chunk's average decoded row size.
    pub fn estimated_memory_bytes(&self) -> usize {
        self.state.estimated_memory_bytes
    }

    /// Estimated decoded batch working-state bytes computed at decoder
    /// construction, independent of live compressed `chunk_bytes` shrinkage.
    pub(crate) fn estimated_decode_state_bytes(&self) -> usize {
        self.state.estimated_decode_state_bytes
    }

    /// Consumes this decoder, finished or not, and returns its report: the
    /// rows, counters, per-filter evaluation metrics, and observed page
    /// survival ratio since it was handed out.
    pub fn into_report(self) -> RowGroupReport {
        let pages_survival_ratio = self.pages_survival_ratio();
        let predicate_hit = self.complete_predicate_hit_with(self.budget);
        let (filter_metrics, filter_input_rows) = match self.filters {
            Some(filters) => (filters.stats.metrics, filters.stats.input_rows),
            None => (Vec::new(), Vec::new()),
        };
        RowGroupReport {
            row_group: self.state.row_group,
            rows_emitted: self.state.metrics.handoff.rows_emitted,
            metrics: self.state.metrics.handoff.decode,
            filter_metrics,
            pages_survival_ratio,
            predicate_hit,
            filter_input_rows,
        }
    }

    /// Observed payload page survival ratio (or row survival ratio when no
    /// payload offset index is available) for this filtered row group since
    /// hand-off.
    pub(crate) fn pages_survival_ratio(&self) -> Option<f64> {
        let rows_decoded = self.state.metrics.handoff.decode.rows_decoded;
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
        Some((self.state.metrics.handoff.survivors as f64 / rows_decoded as f64).clamp(0.0, 1.0))
    }

    /// Whether a completely evaluated row group had any survivors, before
    /// offset and limit. Partial, failed and limit-ended scans are not samples.
    pub(crate) fn complete_predicate_hit_with(&self, budget: RowBudget) -> Option<bool> {
        if !self.is_dynamic() || budget.limit == Some(0) || !self.state.cursor.is_finished() {
            return None;
        }
        let complete = match &self.state.stage {
            RowGroupStage::Open(open) => open.pending_windows.is_empty(),
            RowGroupStage::Drained => true,
            RowGroupStage::Staged(_) | RowGroupStage::Failed => false,
        };
        complete.then_some(self.state.metrics.total_survivors != 0)
    }

    /// Per-filter evaluation metrics accumulated since hand-off.
    pub(crate) fn filter_metrics(&self) -> &[FilterMetrics] {
        self.filters.as_ref().map_or(&[], |f| &f.stats.metrics)
    }

    /// Per-filter scanned row counts aligned with [`Self::filter_metrics`].
    pub(crate) fn filter_input_rows(&self) -> &[u64] {
        self.filters.as_ref().map_or(&[], |f| &f.stats.input_rows)
    }

    /// Whether this decoder runs dynamic row filters.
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

    /// Post-filter survivors consumed by global `offset` since construction
    /// (or last `hand_off`).
    #[inline]
    pub(crate) fn offset_consumed(&self) -> usize {
        self.state.metrics.handoff.offset_consumed
    }

    /// Remaining rows in buffered output plus unconsumed selection under this
    /// decoder's owned budget (exact for static RGs; upper bound for dynamic
    /// RGs).
    pub(crate) fn rows_left(&self) -> usize {
        self.state.rows_left_with(self.budget)
    }

    /// Whether this decoder returns nothing more under `budget`.
    pub(crate) fn is_done_with(&self, budget: RowBudget) -> bool {
        self.state.is_done_with(budget)
    }

    /// Total rows emitted across the entire lifetime of this RG (even before
    /// `hand_off`).
    #[inline]
    pub(crate) fn total_emitted_ever(&self) -> usize {
        self.state.metrics.total_emitted_ever
    }

    /// Total post-filter surviving rows seen across this RG.
    #[inline]
    pub(crate) fn total_survivors(&self) -> usize {
        self.state.metrics.total_survivors
    }

    /// Makes the rows returned so far the file decoder's, for a row group
    /// decoder handed out mid row group: the range starts after them, and
    /// their counters are returned and no longer this decoder's.
    pub(crate) fn hand_off(&mut self) -> HandoffStats {
        let pages_survival_ratio = self.pages_survival_ratio();
        let start = self
            .state
            .row_range
            .start
            .max(self.state.metrics.emitted_rg_end);
        self.state.row_range.start = start.min(self.state.row_range.end);
        let handoff = std::mem::take(&mut self.state.metrics.handoff);
        for tracker in &mut self.state.payload_page_trackers {
            tracker.reset();
        }
        let (filter_metrics, filter_input_rows) = self
            .filters
            .as_mut()
            .map_or_else(|| (Vec::new(), Vec::new()), FilterRuntime::take_handoff);
        HandoffStats {
            metrics: handoff.decode,
            filter_metrics,
            filter_input_rows,
            pages_survival_ratio,
        }
    }

    /// Caps this decoder's owned budget to return at most `rows` more rows.
    pub(crate) fn tighten_static(&mut self, rows: usize) {
        let dynamic = self.is_dynamic();
        self.state.tighten(rows, &mut self.budget, dynamic);
    }

    /// Caps `budget` and any buffered output to return at most `remaining_rows`
    /// more rows.
    pub(crate) fn tighten_dynamic(&mut self, remaining_rows: usize, budget: &mut RowBudget) {
        let dynamic = self.is_dynamic();
        self.state.tighten(remaining_rows, budget, dynamic);
    }

    /// Resolves all remaining batches of a dynamic RG in place (used by
    /// `FileDecoder::poll_row_group()` when global `offset`/`limit` is active),
    /// buffering them in `output` without bumping emission counters so the
    /// handed-out `RowGroupDecoder` yields and counts them once while updating
    /// `budget` with the exact consumed offset and limit.
    pub(crate) fn resolve_remaining_for_handoff(&mut self, budget: &mut RowBudget) -> Result<()> {
        let mut resolved = OutputBuffer::new(self.state.output_columns);
        while let Some(batch_res) = self.step_window_batch(budget, None) {
            let (batch, rg_end) = batch_res?;
            resolved.push_batch(batch, rg_end);
        }
        self.state.output = resolved;
        self.state.stage = RowGroupStage::Drained;
        self.budget = *budget;
        self.state.clear_shared_pages();
        Ok(())
    }

    /// The counters so far.
    pub(crate) fn metrics(&self) -> DecodeMetrics {
        self.state.metrics.handoff.decode
    }

    /// The compressed bytes this decoder holds, until it is done under `budget`.
    pub(crate) fn buffered_bytes_with(&self, budget: RowBudget) -> u64 {
        match (&self.state.stage, self.state.is_done_with(budget)) {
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

impl RowGroupDecoder {
    /// Recycles any uniquely owned allocations held by `*slot` into this
    /// decoder's pool and decodes the next batch into `*slot`.
    ///
    /// Returns `Ok(true)` when `*slot` holds the next batch, `Ok(false)` at
    /// end-of-row-group (leaving `*slot` as `None`), or `Err(e)` on decode
    /// failure (leaving `*slot` as `None`).
    pub fn next_batch_into(&mut self, slot: &mut Option<IrBatch>) -> Result<bool> {
        if self.is_done_with(self.budget) {
            slot.take();
            self.pool.clear();
            return Ok(false);
        }
        let mut pool = std::mem::replace(&mut self.pool, BufPool::new());
        if let Some(prev) = slot.take() {
            super::recycle_batch_into(prev, &mut pool);
        }
        match self.next_batch_with(None, Some(&mut pool)) {
            Some(Ok(batch)) => {
                self.pool = pool;
                *slot = Some(batch);
                Ok(true)
            }
            Some(Err(err)) => Err(err),
            None => Ok(false),
        }
    }

    /// Yields the next batch in row order using `budget` (or this decoder's
    /// owned budget when `None`) and leasing flat output buffers from `pool`
    /// when supplied.
    pub(crate) fn next_batch_with(
        &mut self,
        budget: Option<&mut RowBudget>,
        pool: Option<&mut BufPool>,
    ) -> Option<Result<IrBatch>> {
        match budget {
            Some(budget) => self.next_batch_inner(budget, pool),
            None => {
                let mut budget = self.budget;
                let res = self.next_batch_inner(&mut budget, pool);
                self.budget = budget;
                res
            }
        }
    }

    /// Yields the next batch in row order.
    pub fn next_batch(&mut self) -> Option<Result<IrBatch>> {
        self.next_batch_with(None, None)
    }

    fn next_batch_inner(
        &mut self,
        budget: &mut RowBudget,
        pool: Option<&mut BufPool>,
    ) -> Option<Result<IrBatch>> {
        let (batch, rg_end) = match self.step_window_batch(budget, pool)? {
            Ok(pair) => pair,
            Err(err) => return Some(Err(err)),
        };
        self.state.metrics.record_emitted(batch.num_rows(), rg_end);
        Some(Ok(batch))
    }

    /// Advances decoding by one batch without recording emission counters, so
    /// [`Self::resolve_remaining_for_handoff`] can buffer batches for later
    /// iteration without double counting.
    fn step_window_batch(
        &mut self,
        budget: &mut RowBudget,
        pool: Option<&mut BufPool>,
    ) -> Option<Result<(IrBatch, usize)>> {
        if self.state.is_done_with(*budget) {
            self.state.clear_shared_pages();
            return None;
        }
        let stage = std::mem::replace(&mut self.state.stage, RowGroupStage::Failed);
        let opened = match stage {
            RowGroupStage::Staged(chunks) => self.state.open(chunks),
            RowGroupStage::Failed => return None,
            open @ (RowGroupStage::Open(_) | RowGroupStage::Drained) => {
                self.state.stage = open;
                Ok(())
            }
        };
        let result = opened.and_then(|()| self.next_window_batch(budget, pool));
        self.state.drain_page_metrics();
        match result {
            Ok(Some(pair)) => Some(Ok(pair)),
            Ok(None) => {
                self.state.clear_shared_pages();
                None
            }
            Err(e) => {
                self.state.stage = RowGroupStage::Failed;
                self.state.clear_shared_pages();
                Some(Err(e))
            }
        }
    }
}

/// Yields the row group's batches in row order.
impl Iterator for RowGroupDecoder {
    type Item = Result<IrBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch()
    }
}
