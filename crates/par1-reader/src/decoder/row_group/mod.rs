//! [`RowGroupDecoder`]: the decoding of the rows of one row group from bytes it
//! owns, including discontinuous [`RowSelection`] cursors, conjunctive row
//! filters, short-read tail preservation, and small-batch coalescing.

mod filter_exec;
mod io_decode;
mod types;
mod window_state;

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::Schema as IrSchema;
use par1_ir::{IrBatch, IrColumn};

use super::adaptive::FilterFeedback;
use super::{DecodeMetrics, FilterMetrics, RowGroupReport};
use crate::column::ChunkOptions;
#[cfg(test)]
use crate::column::FlatLeafDecoder;
use crate::metadata::validate::ValidatedOffsetIndex;
use crate::nested::BatchBudget;
use crate::selection::OwnedSelectionCursor;
#[cfg(test)]
use crate::selection::RowSelection;

pub(super) use types::ActiveFilters;
#[cfg(test)]
use types::ColumnDecoder;
pub(crate) use types::{
    ColumnRole, DecodeColumn, DecodeLeaf, FilterBinding, HandoffStats, PendingWindow,
    RowGroupChunk, RowGroupChunkData, RowGroupPlan, WindowFilterStep,
};
use types::{Columns, PayloadPageTracker};
use window_state::split_column;

/// Window size used to evaluate `FilterOnly` columns when `Projection::None`
/// emits one coalesced 0-column batch per row group.
pub(super) const PROJECTION_NONE_FILTER_WINDOW: usize = 8192;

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
    pub(super) row_group: usize,
    /// Bounding RG-local row span reported by [`Self::row_range`].
    pub(super) row_range: Range<usize>,
    /// Row-group-local cursor of the next unfinalized window (coordinate 1).
    pub(super) orig_rg_cursor: usize,
    /// Initial-selection rows finalized before `orig_rg_cursor` (coordinate 2).
    pub(super) selected_ordinal: usize,
    /// Post-filter survivors consumed by global `offset` since hand-off
    /// (coordinate 3).
    pub(super) offset_consumed: usize,
    /// Rows yielded by [`Iterator::next`] since hand-off (coordinate 4).
    pub(super) rows_emitted: usize,
    /// Total rows emitted across the lifetime of this row group (not reset by
    /// `hand_off`, used by `FileDecoder` to distinguish 0-row filtered RGs).
    pub(super) total_emitted_ever: usize,
    /// Total post-filter surviving rows seen across this row group (used to
    /// distinguish `FilteredOut` from `OffsetSkipped`).
    pub(super) total_survivors: usize,
    /// Post-filter surviving rows seen since hand-off (fallback numerator for
    /// `pages_survival_ratio` when no payload offset index is present).
    pub(super) handoff_survivors: usize,
    /// RG-local cursor just past the last batch yielded to the caller.
    pub(super) emitted_rg_end: usize,
    /// Streaming cursor over the row group's initial [`RowSelection`].
    pub(super) cursor: OwnedSelectionCursor,
    /// Remaining global offset to consume inside this RG (0 for static RGs).
    pub(super) offset_remaining: usize,
    /// Remaining row limit for this RG (`None` if unbounded).
    pub(super) limit_remaining: Option<usize>,
    /// Whether this decoder runs row filters dynamically.
    pub(super) dynamic: bool,
    pub(super) active_filters: Option<ActiveFilters>,
    /// Per-filter evaluation counters since hand-off, indexed by registration
    /// order (`0..num_filters`), reported in [`RowGroupReport::filter_metrics`].
    pub(super) filter_metrics: Vec<FilterMetrics>,
    /// Per-filter scanned row counts aligned with `filter_metrics`.
    pub(super) filter_eval_rows: Vec<u64>,
    /// Intra-RG cumulative adaptive stats per filter (not reset on hand-off;
    /// reset per filter when a `DynamicColumnFilter` generation changes).
    pub(super) rg_adaptive_stats: Vec<FilterFeedback>,
    /// Last observed `DynamicColumnFilter::generation()` per filter index.
    pub(super) dynamic_generations: Vec<Option<u64>>,
    /// Number of filtered windows evaluated in this row group (controls
    /// periodic reordering cadence under [`FilterOrder::Adaptive`]).
    pub(super) windows_evaluated: u64,
    pub(super) schema: Arc<IrSchema>,
    pub(super) estimated_memory_bytes: usize,
    pub(super) metrics: DecodeMetrics,
    pub(super) batch_size: usize,
    pub(super) batch_bytes: usize,
    pub(super) window_rows: usize,
    pub(super) columns: Arc<[DecodeColumn]>,
    /// Number of output columns (`0..output_columns`); columns at
    /// `output_columns..` are `FilterOnly`.
    pub(super) output_columns: usize,
    /// Number of columns actually opened for this RG (`columns.len()` when
    /// `active_filters.is_some()`, else `output_columns`).
    pub(super) active_columns: usize,
    pub(super) options: ChunkOptions,
    state: Columns,
    /// Ready batches buffered from coalescing overflow or pre-resolution for
    /// `poll_row_group()`, paired with the RG-local cursor after each batch.
    pub(super) ready_batches: VecDeque<(IrBatch, usize)>,

    /// Compressed bytes held by this decoder, for memory accounting.
    pub(super) chunk_bytes: u64,
    /// Validated `OffsetIndex`es of active indexed leaves so window extraction
    /// stops before any skipped run that omits a sparse page.
    pub(super) leaf_page_indexes: Vec<ValidatedOffsetIndex>,
    /// Per-leaf payload page survival trackers for
    /// [`RowGroupReport::pages_survival_ratio`].
    payload_page_trackers: Vec<PayloadPageTracker>,
    /// Accumulated `Projection::None` rows carried from earlier `FilterFirst`
    /// windows when handing off mid-RG to [`Iterator::next`].
    pub(super) carried_proj_none_rows: usize,
    /// RG-local cursor end corresponding to `carried_proj_none_rows`.
    pub(super) carried_proj_none_rg_end: usize,
    /// Whether dictionary-page filter pre-evaluation and whole-page skipping
    /// are enabled.
    pub(super) dictionary_pruning: bool,
    /// Memory budget (bytes) for dictionary-page filter pre-evaluation.
    pub(super) dict_filter_budget: usize,
}

impl RowGroupDecoder {
    /// Creates a row group decoder from a [`RowGroupPlan`].
    pub(crate) fn new_plan(plan: RowGroupPlan) -> Self {
        let dynamic = plan.active_filters.is_some();
        let num_filters = plan
            .active_filters
            .as_ref()
            .map_or(0, |af| af.compiled.filters().len());
        let dynamic_generations = plan
            .active_filters
            .as_ref()
            .map_or_else(Vec::new, |af| af.initial_dynamic_generations.clone());
        let active_columns = if dynamic {
            plan.columns.len()
        } else {
            plan.output_columns
        };
        let row_range = OwnedSelectionCursor::selected_bounds(&plan.selection);
        let payload_page_trackers: Vec<PayloadPageTracker> = plan
            .payload_page_indexes
            .into_iter()
            .map(|(leaf, oi)| {
                let nested_output = plan.columns[..plan.output_columns].iter().any(|column| {
                    column.role == ColumnRole::OutputOnly
                        && column.nested.is_some()
                        && column.leaves.iter().any(|l| l.leaf == leaf)
                });
                PayloadPageTracker::new(oi, nested_output)
            })
            .collect();
        let chunk_bytes: u64 = plan.chunks.values().map(|c| c.data.byte_len()).sum();
        let rows = plan.selection.selected_rows().min(plan.batch_size);
        let batches: usize = plan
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
        let effective_batch_size = compute_effective_batch_rows(
            plan.batch_size,
            plan.batch_bytes,
            plan.output_columns,
            &plan.columns,
            &plan.chunks,
        );
        let window_rows = plan.window_rows.max(1);

        Self {
            row_group: plan.row_group,
            row_range,
            orig_rg_cursor: 0,
            selected_ordinal: 0,
            offset_consumed: 0,
            rows_emitted: 0,
            total_emitted_ever: 0,
            total_survivors: 0,
            handoff_survivors: 0,
            emitted_rg_end,
            cursor: OwnedSelectionCursor::new(plan.selection),
            offset_remaining: plan.offset_remaining,
            limit_remaining: plan.limit_remaining,
            dynamic,
            active_filters: plan.active_filters,
            filter_metrics: vec![FilterMetrics::default(); num_filters],
            filter_eval_rows: vec![0; num_filters],
            rg_adaptive_stats: vec![FilterFeedback::default(); num_filters],
            dynamic_generations,
            windows_evaluated: 0,
            schema: plan.schema,
            estimated_memory_bytes: usize::try_from(chunk_bytes)
                .unwrap_or(usize::MAX)
                .saturating_add(batches),
            metrics: DecodeMetrics::default(),
            batch_size: effective_batch_size,
            batch_bytes: plan.batch_bytes,
            window_rows,
            columns: plan.columns,
            output_columns: plan.output_columns,
            active_columns,
            options: ChunkOptions {
                max_batch_bytes: Some(plan.batch_bytes.max(1)),
                ..plan.options
            },
            state: Columns::Chunks(plan.chunks),
            ready_batches: VecDeque::new(),

            chunk_bytes,
            leaf_page_indexes: plan.leaf_page_indexes,
            payload_page_trackers,
            carried_proj_none_rows: 0,
            carried_proj_none_rg_end: 0,
            dictionary_pruning: plan.dictionary_pruning,
            dict_filter_budget: plan.dict_filter_budget,
        }
    }

    /// Creates an incremental `RowGroupDecoder` for `FetchPolicy::FilterFirst`:
    /// starts in `Columns::Open` with all column decoders `None` so filter and
    /// payload columns open lazily as their pages arrive and stay open across
    /// windows (zero boundary page re-decompressions).
    pub(crate) fn new_incremental(plan: RowGroupPlan) -> Self {
        let mut decoder = Self::new_plan(plan);
        let active_slice = &decoder.columns[..decoder.active_columns];
        let weight = active_slice
            .iter()
            .filter_map(|c| c.nested.as_ref())
            .map(|f| f.weight())
            .fold(0, u64::saturating_add);
        let budget = BatchBudget::with_batch_bytes(
            weight,
            decoder.batch_bytes,
            decoder.options.max_row_bytes,
        );
        decoder.metrics.row_groups_read = 1;
        decoder.state = Columns::Open {
            readers: (0..decoder.active_columns).map(|_| None).collect(),
            staged_chunks: HashMap::new(),
            budget,
            pending_skips: vec![0; decoder.active_columns],
            pending_windows: VecDeque::new(),
        };
        decoder
    }

    /// A row group decoder over column decoders made already, at the start of
    /// `row_range` (used by decoder unit tests).
    #[cfg(test)]
    pub(crate) fn with_readers(
        row_range: Range<usize>,
        schema: Arc<IrSchema>,
        columns: Arc<[DecodeColumn]>,
        readers: Vec<FlatLeafDecoder>,
        batch_size: usize,
    ) -> Self {
        let len = row_range.len();
        let col_count = readers.len();
        let mut decoder = Self::new_plan(RowGroupPlan {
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
            active_filters: None,
            offset_remaining: 0,
            limit_remaining: None,
            leaf_page_indexes: Vec::new(),
            payload_page_indexes: Vec::new(),
            dictionary_pruning: true,
            dict_filter_budget: 16 * 1024 * 1024,
        });
        decoder.row_range = row_range.clone();
        decoder.orig_rg_cursor = row_range.start;
        decoder.emitted_rg_end = row_range.start;
        decoder.state = Columns::Open {
            readers: readers
                .into_iter()
                .map(|r| Some(ColumnDecoder::Flat(r)))
                .collect(),
            staged_chunks: HashMap::new(),
            budget: BatchBudget::with_batch_bytes(
                0,
                16 * 1024 * 1024,
                ChunkOptions::default().max_row_bytes,
            ),
            pending_skips: vec![0; col_count],
            pending_windows: VecDeque::new(),
        };
        decoder
    }

    /// The row group this decoder decodes.
    pub fn row_group(&self) -> usize {
        self.row_group
    }

    /// The rows of the row group this decoder yields, in row-group-local
    /// coordinates, from when it was handed out: for a decoder of the rest of
    /// a row group ([`FileDecoder::poll_row_group`](crate::FileDecoder::poll_row_group)
    /// after [`poll_batch`](crate::FileDecoder::poll_batch)), the rest only.
    pub fn row_range(&self) -> Range<usize> {
        self.row_range.clone()
    }

    /// The schema of the batches this decoder yields.
    pub fn schema(&self) -> &Arc<IrSchema> {
        &self.schema
    }

    /// An estimate of this decoder's peak working memory in bytes: its chunks,
    /// and a batch of every column at the chunk's average decoded row size.
    pub fn estimated_memory_bytes(&self) -> usize {
        self.estimated_memory_bytes
    }

    /// Consumes this decoder, finished or not, and returns its report: the
    /// rows, counters, per-filter evaluation metrics, and observed page
    /// survival ratio since it was handed out.
    pub fn into_report(self) -> RowGroupReport {
        let pages_survival_ratio = self.pages_survival_ratio();
        let predicate_hit = self.complete_predicate_hit();
        RowGroupReport {
            row_group: self.row_group,
            rows_emitted: self.rows_emitted,
            metrics: self.metrics,
            filter_metrics: self.filter_metrics,
            pages_survival_ratio,
            predicate_hit,
            filter_eval_rows: self.filter_eval_rows,
        }
    }

    /// Observed payload page survival ratio (or row survival ratio when no
    /// payload offset index is available) for this filtered row group since
    /// hand-off.
    pub(crate) fn pages_survival_ratio(&self) -> Option<f64> {
        if !self.dynamic || self.metrics.rows_decoded == 0 {
            return None;
        }
        let total_evaluated: usize = self
            .payload_page_trackers
            .iter()
            .map(|t| t.evaluated_pages)
            .sum();
        if total_evaluated > 0 {
            let touched: usize = self
                .payload_page_trackers
                .iter()
                .map(|t| t.touched_pages)
                .sum();
            return Some((touched as f64 / total_evaluated as f64).clamp(0.0, 1.0));
        }
        Some((self.handoff_survivors as f64 / self.metrics.rows_decoded as f64).clamp(0.0, 1.0))
    }

    /// Whether a completely evaluated row group had any survivors, before
    /// offset and limit. Partial, failed and limit-ended scans are not samples.
    pub(crate) fn complete_predicate_hit(&self) -> Option<bool> {
        if !self.dynamic || self.limit_remaining == Some(0) || !self.cursor.is_finished() {
            return None;
        }
        let complete = match &self.state {
            Columns::Open {
                pending_windows, ..
            } => pending_windows.is_empty(),
            Columns::Drained => true,
            Columns::Chunks(_) | Columns::Failed => false,
        };
        complete.then_some(self.total_survivors != 0)
    }

    /// Per-filter evaluation metrics accumulated since hand-off.
    pub(crate) fn filter_metrics(&self) -> &[FilterMetrics] {
        &self.filter_metrics
    }

    /// Per-filter scanned row counts aligned with [`Self::filter_metrics`].
    pub(crate) fn filter_eval_rows(&self) -> &[u64] {
        &self.filter_eval_rows
    }

    /// Whether this decoder runs dynamic row filters.
    #[inline]
    pub(crate) fn is_dynamic(&self) -> bool {
        self.dynamic
    }

    /// Rows currently buffered in `ready_batches` or carried from earlier
    /// `Projection::None` windows (already deducted from `limit_remaining`).
    #[inline]
    pub(crate) fn ready_rows(&self) -> usize {
        self.ready_batches
            .iter()
            .map(|(b, _)| b.row_count())
            .sum::<usize>()
            + self.carried_proj_none_rows
    }

    /// Post-filter survivors consumed by global `offset` since construction
    /// (or last `hand_off`).
    #[inline]
    pub(crate) fn offset_consumed(&self) -> usize {
        self.offset_consumed
    }

    /// Carries accumulated `Projection::None` rows from incremental
    /// `FilterFirst` windows into this decoder before hand-off so
    /// [`Iterator::next`] coalesces and emits them.
    pub(crate) fn carry_projection_none(&mut self, rows: usize, rg_end: usize) {
        self.carried_proj_none_rows += rows;
        self.carried_proj_none_rg_end = self.carried_proj_none_rg_end.max(rg_end);
    }

    /// Remaining rows in `ready_batches` + unconsumed selection (exact for
    /// static RGs; upper bound for dynamic RGs).
    pub(crate) fn rows_left(&self) -> usize {
        if matches!(self.state, Columns::Failed) {
            return 0;
        }
        let ready = self.ready_rows();
        if matches!(self.state, Columns::Drained) {
            return ready;
        }
        let pending_sel: usize = match &self.state {
            Columns::Open {
                pending_windows, ..
            } => pending_windows.iter().map(|w| w.sel.selected_count()).sum(),
            _ => 0,
        };
        let remaining = pending_sel + self.cursor.remaining_selected();
        let capped = match self.limit_remaining {
            Some(lim) => remaining.min(lim),
            None => remaining,
        };
        ready + capped
    }

    /// Whether this decoder returns nothing more.
    pub(crate) fn is_done(&self) -> bool {
        self.rows_left() == 0
    }

    /// Remaining global offset not yet consumed by this RG.
    #[inline]
    pub(crate) fn offset_remaining(&self) -> usize {
        self.offset_remaining
    }

    /// Remaining global limit not yet consumed by this RG.
    #[inline]
    pub(crate) fn limit_remaining(&self) -> Option<usize> {
        self.limit_remaining
    }

    /// Total rows emitted across the entire lifetime of this RG (even before
    /// `hand_off`).
    #[inline]
    pub(crate) fn total_emitted_ever(&self) -> usize {
        self.total_emitted_ever
    }

    /// Total post-filter surviving rows seen across this RG.
    #[inline]
    pub(crate) fn total_survivors(&self) -> usize {
        self.total_survivors
    }

    /// Updates this dynamic RG's remaining offset and limit budget from
    /// `FileDecoder`.
    pub(crate) fn sync_budget(&mut self, offset_remaining: usize, limit_remaining: Option<usize>) {
        self.offset_remaining = offset_remaining;
        self.limit_remaining = limit_remaining;
    }

    /// Makes the rows returned so far the file decoder's, for a row group
    /// decoder handed out mid row group: the range starts after them, and
    /// their counters are returned and no longer this decoder's.
    pub(crate) fn hand_off(&mut self) -> HandoffStats {
        let pages_survival_ratio = self.pages_survival_ratio();
        let start = self.row_range.start.max(self.emitted_rg_end);
        self.row_range.start = start.min(self.row_range.end);
        self.rows_emitted = 0;
        self.offset_consumed = 0;
        self.handoff_survivors = 0;
        for tracker in &mut self.payload_page_trackers {
            tracker.reset();
        }
        let num_filters = self.filter_metrics.len();
        let filter_metrics = std::mem::replace(
            &mut self.filter_metrics,
            vec![FilterMetrics::default(); num_filters],
        );
        let filter_eval_rows = std::mem::replace(&mut self.filter_eval_rows, vec![0; num_filters]);
        HandoffStats {
            metrics: std::mem::take(&mut self.metrics),
            filter_metrics,
            filter_eval_rows,
            pages_survival_ratio,
        }
    }

    /// Returns at most `rows` more rows (used by static `tighten_limit`).
    pub(crate) fn tighten(&mut self, rows: usize) {
        let ready = self.ready_rows();
        if rows <= ready {
            // Trim buffered ready batches and stop decoding any further rows.
            let mut keep = rows;
            let mut trimmed = VecDeque::new();
            while let Some((batch, end_pos)) = self.ready_batches.pop_front() {
                if keep == 0 {
                    break;
                }
                if batch.row_count() <= keep {
                    keep -= batch.row_count();
                    trimmed.push_back((batch, end_pos));
                } else {
                    trimmed.push_back((batch.slice(0, keep).expect("trim fits batch"), end_pos));
                    keep = 0;
                }
            }
            self.ready_batches = trimmed;
            self.carried_proj_none_rows = self.carried_proj_none_rows.min(keep);
            self.limit_remaining = Some(0);
        } else {
            let extra = rows - ready;
            self.limit_remaining = Some(
                self.limit_remaining
                    .map_or(extra, |existing| existing.min(extra)),
            );
        }
        if !self.dynamic
            && self.ready_batches.is_empty()
            && self.cursor.is_remaining_contiguous()
            && self.emitted_rg_end == self.orig_rg_cursor
        {
            // Keep contiguous `row_range` tight for static contiguous ranges.
            let left = self.rows_left();
            let candidate_end = self.emitted_rg_end.saturating_add(left);
            if candidate_end < self.row_range.end {
                self.row_range.end = candidate_end;
            }
        }
    }

    /// Resolves all remaining batches of a dynamic RG in place (used by
    /// `FileDecoder::poll_row_group()` when global `offset`/`limit` is active),
    /// buffering them in `ready_batches` so the handed-out `RowGroupDecoder`
    /// yields them without double-decoding while returning exact consumed
    /// offset/limit to `FileDecoder`.
    pub(crate) fn resolve_remaining_for_handoff(&mut self) -> Result<()> {
        let mut resolved = VecDeque::new();
        while let Some(batch_res) = self.next_batch() {
            let batch = batch_res?;
            resolved.push_back((batch, self.emitted_rg_end));
        }
        // Reset per-handoff emission counters so iterating the handed-out
        // `RowGroupDecoder` counts `rows_emitted` and `metrics.rows_emitted`
        // exactly once.
        self.rows_emitted = 0;
        self.metrics.rows_emitted = 0;
        self.ready_batches = resolved;
        self.state = Columns::Drained;
        Ok(())
    }

    /// The counters so far.
    pub(crate) fn metrics(&self) -> DecodeMetrics {
        self.metrics
    }

    /// The compressed bytes this decoder holds, until it is done.
    pub(crate) fn buffered_bytes(&self) -> u64 {
        match (&self.state, self.is_done()) {
            (Columns::Failed | Columns::Drained, _) | (_, true) => 0,
            _ => self.chunk_bytes,
        }
    }
}

/// Computes the effective row cap per output batch from `batch_size` and
/// `batch_bytes`, using footer uncompressed-size estimates across output leaves
/// when available (always returning at least 1 row).
pub(super) fn compute_effective_batch_rows(
    batch_size: usize,
    batch_bytes: usize,
    output_columns: usize,
    columns: &[DecodeColumn],
    chunks: &HashMap<usize, RowGroupChunk>,
) -> usize {
    if output_columns == 0 {
        return batch_size;
    }
    let mut est_row_bytes: u64 = 0;
    for col in columns.iter().take(output_columns) {
        for leaf in &col.leaves {
            if let Some(chunk) = chunks.get(&leaf.leaf)
                && chunk.meta.num_rows > 0
            {
                let per_row = chunk.uncompressed_size.div_ceil(chunk.meta.num_rows).max(1);
                est_row_bytes = est_row_bytes.saturating_add(per_row);
            }
        }
    }
    if est_row_bytes == 0 {
        return batch_size.max(1);
    }
    let by_bytes = usize::try_from((batch_bytes as u64) / est_row_bytes).unwrap_or(usize::MAX);
    batch_size.min(by_bytes.max(1)).max(1)
}

pub(super) fn checked_batch(
    schema: &Arc<IrSchema>,
    columns: Vec<IrColumn>,
    len: usize,
) -> Result<IrBatch> {
    for (field, column) in schema.fields().iter().zip(&columns) {
        if !field.is_nullable() && crate::gather::null_count(column) != 0 {
            return Err(ParquetError::General(format!(
                "Cannot assemble a batch: Column '{}' is declared as non-nullable but contains null values",
                field.name()
            )));
        }
    }
    Ok(IrBatch::new(Arc::clone(schema), columns, len)?)
}

pub(super) fn split_batch(batch: IrBatch, at: usize) -> Result<(IrBatch, IrBatch)> {
    let (schema, cols, rows) = batch.into_parts();
    let (heads, tails) = cols.into_iter().map(|col| split_column(col, at)).unzip();
    Ok((
        IrBatch::new(Arc::clone(&schema), heads, at)?,
        IrBatch::new(schema, tails, rows - at)?,
    ))
}

/// The error of a column chunk that ends before the rows its footer gives.
pub(super) fn chunk_ended(column: &DecodeColumn, row_group: usize) -> ParquetError {
    ParquetError::General(format!(
        "The column chunk of {} in row group {row_group} ends before its rows",
        column.name()
    ))
}

impl RowGroupDecoder {
    /// Yields the next batch in row order.
    pub fn next_batch(&mut self) -> Option<Result<IrBatch>> {
        if self.is_done() {
            return None;
        }
        let state = std::mem::replace(&mut self.state, Columns::Failed);
        let opened = match state {
            Columns::Chunks(chunks) => self.open(chunks),
            Columns::Failed => return None,
            open @ (Columns::Open { .. } | Columns::Drained) => {
                self.state = open;
                Ok(())
            }
        };
        let result = opened.and_then(|()| self.next_window_batch());
        self.drain_page_metrics();
        match result {
            Ok(Some((batch, rg_end))) => {
                let rows = batch.row_count();
                self.rows_emitted += rows;
                self.total_emitted_ever += rows;
                self.emitted_rg_end = self.emitted_rg_end.max(rg_end);
                self.metrics.rows_emitted += rows as u64;
                Some(Ok(batch))
            }
            Ok(None) => None,
            Err(e) => {
                self.state = Columns::Failed;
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
