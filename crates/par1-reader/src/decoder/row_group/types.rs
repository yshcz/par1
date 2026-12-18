//! Plan, column-binding, payload-tracking, and window-state types shared across
//! [`RowGroupDecoder`](super::RowGroupDecoder) submodules.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::RowGroupMetaData;
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_ir::schema::{IrSchema, IrType};
use par1_ir::{IrBatch, IrColumn};

use super::super::adaptive::{AdaptiveFeedback, ColdFilterKey, FilterFeedback, cold_filter_keys};
use super::super::metrics::{DecodeMetrics, FilterMetrics};
use super::super::ranges::pages_for_row_range;
use crate::filter::FilterOrder;
use crate::filter::compile::{FilterPlan, FilterProg};
use crate::leaf::FlatLeafDecoder;
use crate::metadata::validate::ValidatedOffsetIndex;
use crate::nested::{BatchBudget, NestedDecoder, NestedField};
use crate::page::{PageMetrics, SparsePage};
use crate::selection::{RowSelection, WindowSelection};
use crate::value::{ChunkMeta, ChunkOptions};

/// How a bound column or leaf chunk is used by this read (2-bit
/// `FILTER | OUTPUT` flags).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ColumnUsage(u8);

impl ColumnUsage {
    const FILTER_BIT: u8 = 1 << 0;
    const OUTPUT_BIT: u8 = 1 << 1;

    /// Decoded only for filter evaluation; omitted from output batches.
    pub(crate) const FILTER: Self = Self(Self::FILTER_BIT);
    /// Decoded only after filters leave surviving rows in a window; skipped in
    /// O(1) via `pending_skips` across eliminated windows.
    pub(crate) const OUTPUT: Self = Self(Self::OUTPUT_BIT);
    /// Matches both filter and output leaves.
    pub(crate) const ALL: Self = Self(Self::FILTER_BIT | Self::OUTPUT_BIT);

    #[inline]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub(crate) const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub(crate) const fn has_filter(self) -> bool {
        (self.0 & Self::FILTER_BIT) != 0
    }

    #[inline]
    pub(crate) const fn has_output(self) -> bool {
        (self.0 & Self::OUTPUT_BIT) != 0
    }

    #[inline]
    pub(crate) const fn is_filter_only(self) -> bool {
        self.0 == Self::FILTER_BIT
    }

    #[inline]
    pub(crate) const fn is_output_only(self) -> bool {
        self.0 == Self::OUTPUT_BIT
    }
}

impl std::fmt::Debug for ColumnUsage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Self::FILTER_BIT => f.write_str("ColumnUsage::FILTER"),
            Self::OUTPUT_BIT => f.write_str("ColumnUsage::OUTPUT"),
            x if x == (Self::FILTER_BIT | Self::OUTPUT_BIT) => {
                f.write_str("ColumnUsage::FILTER_AND_OUTPUT")
            }
            other => f.debug_tuple("ColumnUsage").field(&other).finish(),
        }
    }
}

/// A physical Parquet leaf column bound to a projected or filter column.
#[derive(Debug)]
pub(crate) struct BoundLeaf {
    /// The leaf column index in the Parquet schema.
    pub(crate) leaf: usize,
    pub(crate) descriptor: Arc<ColumnDescriptor>,
}

/// A logical column of a read (output or filter-only): the leaves it decodes,
/// the native column type, and for a nested field how its leaves are assembled.
/// Shared by [`FileDecoder`](crate::FileDecoder) and its
/// [`RowGroupDecoder`](super::RowGroupDecoder)s.
#[derive(Debug)]
pub(crate) struct BoundColumn {
    /// The leaves, in schema order: one for a flat column, those of `nested`
    /// for a nested field.
    pub(crate) leaves: Vec<BoundLeaf>,
    /// The type of the field in the projected/filter schema.
    pub(crate) ir_type: IrType,
    /// The tree of a nested field; `None` for a flat column.
    pub(crate) nested: Option<Arc<NestedField>>,
    /// Whether this column is used for filtering, output, or both.
    pub(crate) usage: ColumnUsage,
}

impl BoundColumn {
    /// The flat column of the leaf `leaf`, of the schema's column `descriptor`,
    /// read as `ir_type`, with usage [`ColumnUsage::OUTPUT`].
    pub(crate) fn flat(leaf: usize, descriptor: Arc<ColumnDescriptor>, ir_type: IrType) -> Self {
        Self {
            leaves: vec![BoundLeaf { leaf, descriptor }],
            ir_type,
            nested: None,
            usage: ColumnUsage::OUTPUT,
        }
    }

    /// The name of the column, for errors: its path in the Parquet schema for
    /// a flat column, the field's name for a nested one.
    pub(super) fn name(&self) -> String {
        match (&self.nested, self.leaves.first()) {
            (Some(field), _) => field.root.field.name().to_owned(),
            (None, Some(leaf)) => leaf.descriptor.path().parts().join("."),
            (None, None) => String::new(),
        }
    }
}

/// Pre-resolved column index binding for one [`FilterProg`].
#[derive(Debug, Clone)]
pub(crate) enum FilterBinding {
    /// Single-column filter (`Pred`, `Column`, `Dynamic`): reads
    /// `BoundColumn[col_idx]` and walks `struct_path` (empty for flat leaves).
    Single {
        col_idx: usize,
        struct_path: Vec<usize>,
    },
    /// Multi-column `Filter::Batch`: assembles a native batch in projection order.
    Batch {
        schema: Arc<IrSchema>,
        col_indices: Vec<usize>,
    },
}

/// Ordered chain of filters active on one [`RowGroupDecoder`](super::RowGroupDecoder).
#[derive(Debug, Clone)]
pub(crate) struct FilterChain {
    pub(crate) plan: Arc<FilterPlan>,
    /// Indexed by [`FilterProg::id`]: `true` when row-group statistics already
    /// proved this static filter `AllMatched` on this row group.
    pub(crate) skip_filter: Vec<bool>,
    /// Indexed by [`FilterProg::id`]: `BoundColumn` binding for each filter.
    pub(crate) bindings: Arc<[FilterBinding]>,
    /// Cold-start static ordering keys indexed by registration order (`0..n`);
    /// populated only under [`FilterOrder::Adaptive`].
    pub(super) cold_keys: Vec<ColdFilterKey>,
    /// Cross-row-group feedback prior indexed by registration order (`0..n`);
    /// populated only under [`FilterOrder::Adaptive`].
    pub(super) prior_feedback: Vec<FilterFeedback>,
    /// Filter indices (`0..plan.filters().len()`) in execution order
    /// (strictly `0..n` for [`FilterOrder::Fixed`]).
    pub(crate) run_order: Vec<usize>,
}

impl FilterChain {
    /// The column and struct path filter `id` reads, which must be a
    /// single-column filter.
    pub(super) fn single_binding(&self, id: usize) -> Result<(usize, &[usize])> {
        match &self.bindings[id] {
            FilterBinding::Single {
                col_idx,
                struct_path,
            } => Ok((*col_idx, struct_path)),
            FilterBinding::Batch { .. } => Err(ParquetError::general_fmt(format_args!(
                "Filter {id} reads one column but is bound to several"
            ))),
        }
    }
}

/// Mutable per-filter counters kept separate from [`FilterChain`] so filter
/// execution can borrow the plan immutably while recording samples.
#[derive(Debug)]
pub(super) struct FilterStats {
    /// Per-filter runtime counters since hand-off, indexed by registration
    /// order (`0..num_filters`), reported in
    /// [`RowGroupReport::filter_metrics`](super::super::RowGroupReport::filter_metrics).
    pub(super) metrics: Vec<FilterMetrics>,
    /// Per-filter scanned row counts aligned with `metrics`.
    pub(super) input_rows: Vec<u64>,
    /// Intra-RG cumulative adaptive stats per filter (not reset on hand-off;
    /// reset per filter when a `DynamicFilter` generation changes).
    pub(super) rg_adaptive: Vec<FilterFeedback>,
}

/// Active filter chain together with its per-row-group counters, adaptive
/// feedback, and dynamic-filter generation snapshots.
#[derive(Debug)]
pub(crate) struct FilterRuntime {
    pub(crate) chain: FilterChain,
    pub(super) stats: FilterStats,
    /// Last observed `DynamicFilter::generation()` per filter index, captured
    /// alongside `prior_feedback` before chunk I/O so later generation bumps
    /// invalidate stale priors before the first window runs.
    pub(super) dynamic_generations: Vec<Option<u64>>,
    /// Number of filtered windows processed in this row group (controls
    /// periodic reordering cadence under [`FilterOrder::Adaptive`]).
    pub(super) windows_filtered: u64,
}

impl FilterRuntime {
    pub(in super::super) fn new(
        plan: Arc<FilterPlan>,
        skip_filter: Vec<bool>,
        bindings: Arc<[FilterBinding]>,
        rg_meta: &RowGroupMetaData,
        schema_descr: &SchemaDescriptor,
        adaptive: &AdaptiveFeedback,
    ) -> Self {
        let n = plan.filters().len();
        let dynamic_generations: Vec<Option<u64>> = plan
            .filters()
            .iter()
            .map(|prog| match prog {
                FilterProg::Dynamic { source, .. } => Some(source.generation()),
                _ => None,
            })
            .collect();
        let (cold_keys, prior_feedback, run_order) = if plan.order() == FilterOrder::Adaptive {
            let cold_keys = cold_filter_keys(&plan, rg_meta, schema_descr);
            let run_order = adaptive.rank_filters(&cold_keys);
            let mut prior = adaptive.filters().to_vec();
            prior.resize(n, FilterFeedback::default());
            (cold_keys, prior, run_order)
        } else {
            (Vec::new(), Vec::new(), (0..n).collect())
        };
        Self {
            chain: FilterChain {
                plan,
                skip_filter,
                bindings,
                cold_keys,
                prior_feedback,
                run_order,
            },
            stats: FilterStats {
                metrics: vec![FilterMetrics::default(); n],
                input_rows: vec![0; n],
                rg_adaptive: vec![FilterFeedback::default(); n],
            },
            dynamic_generations,
            windows_filtered: 0,
        }
    }

    /// Resets and returns the per-handoff filter counters.
    pub(super) fn take_handoff(&mut self) -> (Vec<FilterMetrics>, Vec<u64>) {
        let n = self.stats.metrics.len();
        let metrics = std::mem::replace(&mut self.stats.metrics, vec![FilterMetrics::default(); n]);
        let input_rows = std::mem::replace(&mut self.stats.input_rows, vec![0; n]);
        (metrics, input_rows)
    }

    /// Whether the active execution order holds at least one filter.
    #[inline]
    pub(super) fn has_filters(&self) -> bool {
        !self.chain.run_order.is_empty()
    }
}

/// Remaining global offset and row limit threaded explicitly through row-group
/// decoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RowBudget {
    pub(crate) offset: usize,
    pub(crate) limit: Option<usize>,
}

/// Per-handoff counters reset via [`std::mem::take`] when handing a row group
/// decoder out mid-stream.
#[derive(Debug, Default)]
pub(super) struct HandoffCounters {
    /// Rows yielded to the caller since hand-off.
    pub(super) rows_emitted: usize,
    /// Post-filter survivors consumed by global `offset` since hand-off.
    pub(super) offset_consumed: usize,
    /// Post-filter surviving rows seen since hand-off (fallback numerator for
    /// `pages_survival_ratio` when no payload offset index is present).
    pub(super) survivors: usize,
    pub(super) decode: DecodeMetrics,
}

/// Lifetime and per-handoff counters owned by one
/// [`RowGroupDecoder`](super::RowGroupDecoder).
#[derive(Debug)]
pub(super) struct RowGroupMetrics {
    pub(super) handoff: HandoffCounters,
    /// Total rows emitted across the lifetime of this row group (not reset by
    /// `hand_off`, used by `FileDecoder` to distinguish 0-row filtered RGs).
    pub(super) total_emitted_ever: usize,
    /// Total post-filter surviving rows seen across this row group (used to
    /// distinguish `FilteredOut` from `OffsetSkipped`).
    pub(super) total_survivors: usize,
    /// RG-local cursor just past the last batch yielded to the caller.
    pub(super) emitted_rg_end: usize,
}

impl RowGroupMetrics {
    pub(super) fn new(emitted_rg_end: usize) -> Self {
        Self {
            handoff: HandoffCounters::default(),
            total_emitted_ever: 0,
            total_survivors: 0,
            emitted_rg_end,
        }
    }

    pub(super) fn record_emitted(&mut self, rows: usize, rg_end: usize) {
        self.handoff.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(rg_end);
        self.handoff.decode.rows_emitted += rows as u64;
    }
}

/// Buffered ready output for one [`RowGroupDecoder`](super::RowGroupDecoder):
/// queued batches paired with their ending RG-local cursor when columns are
/// projected, or a single coalesced row count and cursor end for
/// `Projection::None`.
#[derive(Debug)]
pub(super) enum OutputBuffer {
    Batches(VecDeque<(IrBatch, usize)>),
    ProjectionNone { rows: usize, rg_end: usize },
}

impl OutputBuffer {
    pub(super) fn new(output_columns: usize) -> Self {
        if output_columns == 0 {
            Self::ProjectionNone { rows: 0, rg_end: 0 }
        } else {
            Self::Batches(VecDeque::new())
        }
    }

    /// Pops the next queued batch when columns are projected. Always returns
    /// `None` for `Projection::None` so incremental filtering never emits a
    /// partial 0-column count mid-row-group.
    pub(super) fn pop_batch(&mut self) -> Option<(IrBatch, usize)> {
        match self {
            Self::Batches(batches) => batches.pop_front(),
            Self::ProjectionNone { .. } => None,
        }
    }

    pub(super) fn push_batch(&mut self, batch: IrBatch, end: usize) {
        match self {
            Self::Batches(batches) => batches.push_back((batch, end)),
            Self::ProjectionNone { rows, rg_end } => {
                *rows += batch.num_rows();
                *rg_end = (*rg_end).max(end);
            }
        }
    }

    pub(super) fn ready_rows(&self) -> usize {
        match self {
            Self::Batches(batches) => batches.iter().map(|(b, _)| b.num_rows()).sum(),
            Self::ProjectionNone { rows, .. } => *rows,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        match self {
            Self::Batches(batches) => batches.is_empty(),
            Self::ProjectionNone { rows, .. } => *rows == 0,
        }
    }

    pub(super) fn trim(&mut self, max_rows: usize) {
        match self {
            Self::Batches(batches) => {
                let mut keep = max_rows;
                let mut trimmed = VecDeque::new();
                while let Some((batch, end_pos)) = batches.pop_front() {
                    if keep == 0 {
                        break;
                    }
                    if batch.num_rows() <= keep {
                        keep -= batch.num_rows();
                        trimmed.push_back((batch, end_pos));
                    } else {
                        trimmed.push_back((
                            batch.into_slice(0, keep).expect("trim fits batch"),
                            end_pos,
                        ));
                        keep = 0;
                    }
                }
                *batches = trimmed;
            }
            Self::ProjectionNone { rows, .. } => {
                *rows = (*rows).min(max_rows);
            }
        }
    }

    pub(super) fn carry_projection_none(&mut self, add_rows: usize, end: usize) {
        match self {
            Self::ProjectionNone { rows, rg_end } => {
                *rows += add_rows;
                *rg_end = (*rg_end).max(end);
            }
            Self::Batches(_) => {
                debug_assert_eq!(
                    add_rows, 0,
                    "carry_projection_none called with output columns"
                );
            }
        }
    }

    pub(super) fn take_projection_none_raw(&mut self, min_rg_end: usize) -> (usize, usize) {
        match self {
            Self::ProjectionNone { rows, rg_end } => {
                let taken_rows = std::mem::take(rows);
                let taken_end = std::mem::take(rg_end).max(min_rg_end);
                (taken_rows, taken_end)
            }
            Self::Batches(_) => (0, min_rg_end),
        }
    }

    pub(super) fn take_projection_none(
        &mut self,
        schema: &Arc<IrSchema>,
        min_rg_end: usize,
    ) -> Result<Option<(IrBatch, usize)>> {
        let (rows, rg_end) = self.take_projection_none_raw(min_rg_end);
        if rows == 0 {
            return Ok(None);
        }
        let batch = IrBatch::try_new(Arc::clone(schema), Vec::new(), rows)?;
        Ok(Some((batch, rg_end)))
    }
}

/// Counters transferred from a partly-decoded
/// [`RowGroupDecoder`](super::RowGroupDecoder) back to
/// [`FileDecoder`](crate::FileDecoder) on mid-row-group hand-off.
pub(crate) struct HandoffStats {
    pub(crate) metrics: DecodeMetrics,
    pub(crate) filter_metrics: Vec<FilterMetrics>,
    pub(crate) filter_input_rows: Vec<u64>,
    pub(crate) pages_survival_ratio: Option<f64>,
    pub(crate) payload_bytes_survival_ratio: Option<f64>,
}

/// Tracks distinct candidate and surviving payload pages (both counts for
/// [`RowGroupReport::pages_survival_ratio`](crate::RowGroupReport::pages_survival_ratio)
/// and compressed bytes for adaptive
/// fetch policy decisions), recorded per window right after filter evaluation
/// (before `OFFSET`/`LIMIT`) and reset on mid-RG hand-off.
#[derive(Debug)]
pub(super) struct PayloadPageTracker {
    oi: ValidatedOffsetIndex,
    highest_candidate: Option<usize>,
    pub(super) candidate_pages: usize,
    pub(super) candidate_bytes: u64,
    highest_touched: Option<usize>,
    pub(super) touched_pages: usize,
    pub(super) touched_bytes: u64,
}

impl PayloadPageTracker {
    pub(super) fn new(oi: ValidatedOffsetIndex) -> Self {
        Self {
            oi,
            highest_candidate: None,
            candidate_pages: 0,
            candidate_bytes: 0,
            highest_touched: None,
            touched_pages: 0,
            touched_bytes: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.highest_candidate = None;
        self.candidate_pages = 0;
        self.candidate_bytes = 0;
        self.highest_touched = None;
        self.touched_pages = 0;
        self.touched_bytes = 0;
    }

    pub(super) fn record_candidates(&mut self, rg_start: usize, pre_filter_sel: &WindowSelection) {
        record_pages_in_window(
            &self.oi,
            rg_start,
            pre_filter_sel,
            &mut self.highest_candidate,
            &mut self.candidate_pages,
            &mut self.candidate_bytes,
        );
    }

    pub(super) fn record_surviving(&mut self, rg_start: usize, post_filter_sel: &WindowSelection) {
        record_pages_in_window(
            &self.oi,
            rg_start,
            post_filter_sel,
            &mut self.highest_touched,
            &mut self.touched_pages,
            &mut self.touched_bytes,
        );
    }
}

fn record_pages_in_window(
    oi: &ValidatedOffsetIndex,
    rg_start: usize,
    sel: &WindowSelection,
    highest: &mut Option<usize>,
    count: &mut usize,
    bytes: &mut u64,
) {
    let Some(bounds) = sel.selected_bounds() else {
        return;
    };
    let row_range = rg_start + bounds.start..rg_start + bounds.end;
    for ord in pages_for_row_range(oi, row_range) {
        if highest.is_some_and(|last| ord <= last) {
            continue;
        }
        let p = &oi.pages[ord];
        let page_start = p.first_row_index;
        let page_end = page_start.saturating_add(p.row_count);
        let rel_start = page_start.saturating_sub(rg_start);
        let rel_end = page_end.saturating_sub(rg_start).min(sel.len());
        if sel.any_selected_in(rel_start..rel_end) {
            *highest = Some(ord);
            *count += 1;
            *bytes = bytes.saturating_add(p.compressed_page_size);
        }
    }
}

/// The reader of a decoded column.
#[derive(Debug)]
pub(super) enum ColumnDecoder {
    Flat(FlatLeafDecoder),
    Nested(NestedDecoder),
}

impl ColumnDecoder {
    pub(super) fn read(&mut self, n: usize) -> Result<IrColumn> {
        match self {
            Self::Flat(r) => r.read_ir(n),
            Self::Nested(r) => r.read_ir(n),
        }
    }

    pub(super) fn skip(&mut self, n: usize) -> Result<usize> {
        match self {
            Self::Flat(r) => r.skip_deferred(n),
            Self::Nested(r) => r.skip(n),
        }
    }

    pub(super) fn rows_left(&self) -> u64 {
        match self {
            Self::Flat(r) => r.rows_left(),
            Self::Nested(r) => r.rows_left(),
        }
    }

    pub(super) fn take_page_metrics(&mut self) -> PageMetrics {
        match self {
            Self::Flat(r) => r.take_page_metrics(),
            Self::Nested(r) => r.take_page_metrics(),
        }
    }

    pub(super) fn push_sparse_pages(&mut self, leaf: usize, pages: Vec<SparsePage>) {
        match self {
            Self::Flat(r) => r.push_sparse_pages(pages),
            Self::Nested(r) => r.push_sparse_pages(leaf, pages),
        }
    }
}

/// Per-column decoder handle and deferred skip count inside [`OpenRowGroup`].
#[derive(Debug)]
pub(super) struct ColumnCursor {
    pub(super) decoder: Option<ColumnDecoder>,
    pub(super) pending_skips: usize,
}

impl ColumnCursor {
    #[inline]
    pub(super) fn unopened() -> Self {
        Self {
            decoder: None,
            pending_skips: 0,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn open(decoder: ColumnDecoder) -> Self {
        Self {
            decoder: Some(decoder),
            pending_skips: 0,
        }
    }
}

/// Owned bytes for one physical leaf column chunk: either a full contiguous
/// column chunk or a sparse dictionary prefix plus selected data pages.
#[derive(Debug, Clone)]
pub(crate) enum ChunkBytes {
    Contiguous(bytes::Bytes),
    Sparse {
        dict_prefix: Option<(bytes::Bytes, u64)>,
        pages: VecDeque<SparsePage>,
    },
}

impl ChunkBytes {
    pub(crate) fn byte_len(&self) -> u64 {
        match self {
            Self::Contiguous(b) => b.len() as u64,
            Self::Sparse {
                dict_prefix, pages, ..
            } => {
                let d = dict_prefix.as_ref().map_or(0u64, |(b, _)| b.len() as u64);
                let p: u64 = pages.iter().map(|sp| sp.bytes.len() as u64).sum();
                d.saturating_add(p)
            }
        }
    }
}

/// The bytes of one physical leaf column chunk and what the footer says about it.
#[derive(Debug, Clone)]
pub(crate) struct LeafChunk {
    pub(crate) bytes: ChunkBytes,
    pub(crate) meta: ChunkMeta,
    /// The footer's `total_uncompressed_size` of the chunk, for estimates.
    pub(crate) uncompressed_size: u64,
}

/// Compile-time witness that every remaining required byte range of a
/// [`RowGroupStepper`](super::RowGroupStepper) has been flushed into its state,
/// ensuring standalone [`RowGroupDecoder`](super::RowGroupDecoder) stepping
/// cannot request additional leaves.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Resident(());

impl Resident {
    /// Witnesses residency after
    /// [`LeafFetchStore::flush_all_resident`](super::super::plan::LeafFetchStore::flush_all_resident)
    /// delivers every required extent covering the remaining row group.
    #[inline]
    pub(in super::super) const fn from_flushed_store() -> Self {
        Self(())
    }

    /// Witnesses residency for a row group whose active columns reference zero
    /// physical Parquet leaf chunks.
    #[inline]
    pub(in super::super) const fn no_leaves() -> Self {
        Self(())
    }

    /// Witnesses residency for unit tests built over already-open leaf decoders.
    #[cfg(test)]
    #[inline]
    pub(super) const fn for_test() -> Self {
        Self(())
    }
}

/// Missing leaf range emitted internally by on-demand stepping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::decoder) struct LeafDemand {
    pub(in crate::decoder) usage: ColumnUsage,
    pub(in crate::decoder) rows: Range<usize>,
}

/// Outcome of one demand-driven step of [`RowGroupStepper`](super::RowGroupStepper).
#[derive(Debug)]
pub(crate) enum RowGroupStep {
    Batch(IrBatch),
    NeedLeaves {
        usage: ColumnUsage,
        rows: Range<usize>,
    },
    Done,
}

/// Window suspended while awaiting missing filter or output leaf bytes.
#[derive(Debug)]
pub(super) enum StepWindow {
    /// Awaiting [`ColumnUsage::FILTER`] leaves covering `win.row_range()`.
    Filter(RowWindow),
    /// Filters finished (and trimmed/split across skippable payload page gaps
    /// during on-demand reads); awaiting [`ColumnUsage::OUTPUT`] leaves
    /// covering `win.row_range()`.
    Payload(RowWindow),
}

impl StepWindow {
    #[inline]
    pub(super) fn window(&self) -> &RowWindow {
        match self {
            Self::Filter(win) | Self::Payload(win) => win,
        }
    }

    #[inline]
    pub(super) fn into_window(self) -> RowWindow {
        match self {
            Self::Filter(win) | Self::Payload(win) => win,
        }
    }
}

/// Maximum source window length when a filter chain is active so deferred
/// per-column survivor positions always fit in `u16`.
pub(super) const MAX_FILTER_WINDOW_ROWS: usize = u16::MAX as usize + 1;

/// Per-column decode state within a [`RowWindow`].
#[derive(Debug)]
pub(super) enum WindowColumn {
    /// `columns[c]` (`decoder` + `pending_skips`) is still positioned at `sel` start.
    Undecoded,
    /// `columns[c].decoder` has decoded past `sel` end and holds the dense
    /// column of length `sel.len()`.
    Dense(IrColumn),
    /// `columns[c].decoder` has selectively decoded past `sel` end. When
    /// `rel_pos` is `None`, `col` aligns 1:1 with `sel.selected_count()`. When
    /// `rel_pos` is `Some(pos)`, `pos` stores strictly ascending `u16` indices
    /// into `col` of length `sel.selected_count()`, deferring physical gather
    /// across chained filters.
    Selected {
        col: IrColumn,
        rel_pos: Option<Vec<u16>>,
    },
    /// `columns[c].decoder` has consumed `sel` via a non-materializing filter
    /// offload (`filter_nulls`, dictionary key matching, or `PLAIN` consume);
    /// no column was materialized and `pending_skips` must not be incremented
    /// for `sel`.
    Consumed,
}

impl WindowColumn {
    #[inline]
    pub(super) fn is_undecoded(&self) -> bool {
        matches!(self, Self::Undecoded)
    }

    pub(super) fn materialize_selected(
        col: IrColumn,
        ty: &IrType,
        rel_pos: Option<Vec<u16>>,
    ) -> Result<IrColumn> {
        match rel_pos {
            Some(pos) => crate::col_ops::gather_u16_indices(&col, ty, &pos),
            None => Ok(col),
        }
    }

    pub(super) fn materialize(&mut self, ty: &IrType) -> Result<()> {
        if matches!(
            self,
            Self::Selected {
                rel_pos: Some(_),
                ..
            }
        ) {
            let Self::Selected { col, rel_pos } = std::mem::replace(self, Self::Consumed) else {
                unreachable!();
            };
            let gathered = Self::materialize_selected(col, ty, rel_pos)?;
            *self = Self::Selected {
                col: gathered,
                rel_pos: None,
            };
        }
        Ok(())
    }
}

/// Filter execution cursor for one [`RowWindow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FilterProgress {
    /// Next position to run inside [`FilterChain::run_order`].
    At(usize),
    /// All active filters have completed (or no active filters apply).
    Done,
}

/// One row window being evaluated or queued after a short read or nested batch
/// budget split.
///
/// Invariant: for every column `c`, either `columns[c]` is
/// [`WindowColumn::Dense`] with `col.len() == sel.len()`,
/// [`WindowColumn::Selected`] whose active length (`rel_pos.len()`, or
/// `col.len()` when `rel_pos` is `None`) equals `sel.selected_count()`,
/// [`WindowColumn::Consumed`] (meaning `columns[c].decoder` has already
/// consumed past `sel` end), or [`WindowColumn::Undecoded`] (meaning
/// `columns[c]` is positioned at `sel` start).
#[derive(Debug)]
pub(crate) struct RowWindow {
    /// Row-group-local starting row coordinate of `sel[0]`.
    pub(crate) rg_start: usize,
    pub(crate) sel: WindowSelection,
    /// Pre-filter selection snapshot for `PayloadPageTracker` accounting
    /// (populated only when `payload_page_trackers` is non-empty and consumed
    /// once when filters finish on this window slice).
    pub(super) pre_filter_sel: Option<WindowSelection>,
    pub(super) columns: Vec<WindowColumn>,
    pub(super) filter_progress: FilterProgress,
    /// Whether any non-consuming dictionary peek evaluated this window.
    pub(super) peeked: bool,
    /// Columns whose own filter peeked their dictionary keys instead of
    /// decoding every row of the window. Their selective read keeps view
    /// buffers shared, as the dense read it replaces would have.
    pub(super) shared_view_columns: Vec<usize>,
}

impl RowWindow {
    /// Row-group-local row span covered by this window.
    #[inline]
    pub(crate) fn row_range(&self) -> Range<usize> {
        self.rg_start..self.rg_start + self.sel.len()
    }

    /// Whether all active filters have finished on this window.
    #[inline]
    pub(crate) fn filters_done(&self) -> bool {
        matches!(self.filter_progress, FilterProgress::Done)
    }

    /// Whether this window sits before the first filter or after all filters,
    /// so adaptive reordering cannot skip or duplicate a filter on it.
    #[inline]
    pub(super) fn is_filter_boundary(&self) -> bool {
        matches!(
            self.filter_progress,
            FilterProgress::At(0) | FilterProgress::Done
        )
    }

    /// Position in [`FilterChain::run_order`] to resume from, or `None` once
    /// all active filters have completed.
    #[inline]
    pub(super) fn next_filter_pos(&self) -> Option<usize> {
        match self.filter_progress {
            FilterProgress::At(pos) => Some(pos),
            FilterProgress::Done => None,
        }
    }

    /// Advances filter progress by one position within `num_filters`.
    #[inline]
    pub(super) fn advance_filter(&mut self, num_filters: usize) {
        if let FilterProgress::At(pos) = self.filter_progress {
            let next = pos + 1;
            self.filter_progress = if next < num_filters {
                FilterProgress::At(next)
            } else {
                FilterProgress::Done
            };
        }
    }

    /// Marks filter evaluation finished on this window.
    #[inline]
    pub(super) fn mark_filters_done(&mut self) {
        self.filter_progress = FilterProgress::Done;
    }
}

/// Active column cursors, lazily-staged leaf chunks, live sparse page lengths,
/// nested batch budget, and queued short-read windows inside
/// [`RowGroupStage::Open`].
#[derive(Debug)]
pub(super) struct OpenRowGroup {
    pub(super) columns: Vec<ColumnCursor>,
    pub(super) staged_chunks: HashMap<usize, LeafChunk>,
    /// Per active leaf ascending queue of `(end_row, compressed_byte_len)` for
    /// sparse pages currently counted in `chunk_bytes`.
    pub(super) live_sparse_pages: HashMap<usize, VecDeque<(usize, u64)>>,
    pub(super) budget: BatchBudget,
    pub(super) pending_windows: VecDeque<RowWindow>,
}

/// Lifecycle stage of a [`RowGroupStepper`](super::RowGroupStepper)'s column
/// cursors and lazily staged leaf chunks.
#[derive(Debug)]
pub(super) enum RowGroupStage {
    /// Open row group holding lazily initialized column cursors
    /// (`0..active_columns`), deferred skip counts, staged chunks for unopened
    /// columns, and any short-read pending windows.
    Open(OpenRowGroup),
    /// Decoding finished or pre-resolved into buffered output.
    Drained,
    /// Decoding failed.
    Failed,
}

impl RowGroupStage {
    #[inline]
    pub(super) fn as_open(&self) -> Option<&OpenRowGroup> {
        match self {
            Self::Open(open) => Some(open),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn as_open_mut(&mut self) -> Option<&mut OpenRowGroup> {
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

/// Initialization arguments for [`RowGroupStepper::new`](super::RowGroupStepper::new).
pub(crate) struct RowGroupInit {
    pub(crate) row_group: usize,
    pub(crate) selection: RowSelection,
    pub(crate) schema: Arc<IrSchema>,
    pub(crate) columns: Arc<[BoundColumn]>,
    pub(crate) output_columns: usize,
    pub(crate) batch_size: usize,
    pub(crate) batch_bytes: usize,
    pub(crate) window_rows: usize,
    pub(crate) options: ChunkOptions,
    pub(crate) filters: Option<FilterRuntime>,
    /// Validated `OffsetIndex`es of active indexed leaves so window extraction
    /// stops before any skipped run that omits a sparse page.
    pub(crate) leaf_page_indexes: Vec<ValidatedOffsetIndex>,
    /// Validated `OffsetIndex`es of payload (output-only, or output) leaves
    /// used to measure
    /// [`RowGroupReport::pages_survival_ratio`](crate::RowGroupReport::pages_survival_ratio).
    pub(crate) payload_page_indexes: Vec<(usize, ValidatedOffsetIndex)>,
    /// Whether dictionary-page filter pre-evaluation and whole-page skipping
    /// are enabled (`PruningOptions::dictionary_pages`).
    pub(crate) dictionary_pruning: bool,
    /// Memory budget (bytes) for dictionary-page filter pre-evaluation.
    pub(crate) dict_filter_budget: usize,
}

#[cfg(test)]
mod tests {
    use super::PayloadPageTracker;
    use crate::metadata::validate::{ValidatedOffsetIndex, ValidatedPage};
    use crate::selection::WindowSelection;

    #[test]
    fn payload_page_tracker_weights_bytes_separately_from_counts() {
        let oi = ValidatedOffsetIndex {
            pages: vec![
                ValidatedPage {
                    offset: 0,
                    compressed_page_size: 1_000,
                    first_row_index: 0,
                    row_count: 10,
                },
                ValidatedPage {
                    offset: 1_000,
                    compressed_page_size: 100,
                    first_row_index: 10,
                    row_count: 10,
                },
                ValidatedPage {
                    offset: 1_100,
                    compressed_page_size: 100,
                    first_row_index: 20,
                    row_count: 10,
                },
                ValidatedPage {
                    offset: 1_200,
                    compressed_page_size: 100,
                    first_row_index: 30,
                    row_count: 10,
                },
            ],
            rg_num_rows: 40,
        };
        let mut tracker = PayloadPageTracker::new(oi);
        tracker.record_candidates(0, &WindowSelection::All(40));
        // Two touches inside page 0 count its page and compressed bytes once.
        tracker.record_surviving(0, &WindowSelection::All(5));
        tracker.record_surviving(5, &WindowSelection::All(5));
        assert_eq!((tracker.candidate_pages, tracker.touched_pages), (4, 1));
        assert_eq!(
            (tracker.candidate_bytes, tracker.touched_bytes),
            (1_300, 1_000)
        );
        let page_ratio = tracker.touched_pages as f64 / tracker.candidate_pages as f64;
        let byte_ratio = tracker.touched_bytes as f64 / tracker.candidate_bytes as f64;
        assert!(page_ratio < 0.5 && byte_ratio > 0.5);

        tracker.reset();
        assert_eq!((tracker.candidate_pages, tracker.touched_pages), (0, 0));
        assert_eq!((tracker.candidate_bytes, tracker.touched_bytes), (0, 0));
        tracker.record_candidates(20, &WindowSelection::All(10));
        assert_eq!((tracker.candidate_pages, tracker.candidate_bytes), (1, 100));
    }
}
