//! [`RowGroupDecoder`]: the decoding of the rows of one row group from bytes it
//! owns, including discontinuous [`RowSelection`] cursors, conjunctive row
//! filters, short-read tail preservation, and small-batch coalescing.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, SchemaRef};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::RowGroupMetaData;
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};

use super::adaptive::{
    AdaptiveFeedback, ColdFilterKey, FilterFeedback, cold_filter_keys, rank_adaptive_filters,
};
use super::compact::{can_coalesce_batches, concat_record_batches};
use super::ranges::pages_for_row_range;
use super::{DecodeMetrics, FilterMetrics, RowGroupReport};
use crate::column::{
    ChunkMeta, ChunkOptions, DictEvalMode, DictFilterKey, DictFilterOutcome, FlatLeafDecoder,
    NestedLeafDecoder, PageMetrics, SparsePage,
};
use crate::compact::{compact_array, compact_null_buffer};
use crate::filter::FilterOrder;
use crate::filter::compile::{
    CompiledColumnPredicate, CompiledFilter, CompiledFilters, TypedPredicate,
};
use crate::filter::eval::{
    eval_array_evaluator, eval_batch_evaluator, eval_column_predicate,
    extract_struct_leaf_and_nulls,
};
use crate::metadata::validate::ValidatedOffsetIndex;
use crate::nested::{BatchBudget, NestedDecoder, NestedField, plan_rows};
use crate::selection::{OwnedSelectionCursor, RowSelection, WindowSelection};

/// Window size used to evaluate `FilterOnly` columns when `Projection::None`
/// emits one coalesced 0-column batch per row group.
const PROJECTION_NONE_FILTER_WINDOW: usize = 8192;

/// Role of a decoded column within a read's unified column table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColumnRole {
    /// Decoded only for filter evaluation; omitted from output batches.
    FilterOnly,
    /// Decoded once per window, shared across filters, and compacted once into
    /// output batches.
    FilterAndOutput,
    /// Decoded only after filters leave surviving rows in a window; skipped in
    /// O(1) via `pending_skips` across eliminated windows.
    OutputOnly,
}

/// A leaf column a projected or filter column is read from.
#[derive(Debug)]
pub(crate) struct DecodeLeaf {
    /// The leaf column in the Parquet schema.
    pub(crate) leaf: usize,
    pub(crate) descriptor: Arc<ColumnDescriptor>,
}

/// A column of a read (output or filter-only): the leaves it decodes, the
/// Arrow type of its arrays, and for a nested field how they are assembled.
/// Shared by [`FileDecoder`](crate::FileDecoder) and its [`RowGroupDecoder`]s.
#[derive(Debug)]
pub(crate) struct DecodeColumn {
    /// The leaves, in schema order: one for a flat column, those of `nested`
    /// for a nested field.
    pub(crate) leaves: Vec<DecodeLeaf>,
    /// The type of the field in the projected/filter schema.
    pub(crate) data_type: DataType,
    /// The tree of a nested field; `None` for a flat column.
    pub(crate) nested: Option<Arc<NestedField>>,
    /// Whether this column is filter-only, filter-and-output, or output-only.
    pub(crate) role: ColumnRole,
}

impl DecodeColumn {
    /// The flat column of the leaf `leaf`, of the schema's column `descriptor`,
    /// read as `data_type`, with role [`ColumnRole::OutputOnly`].
    pub(crate) fn flat(
        leaf: usize,
        descriptor: Arc<ColumnDescriptor>,
        data_type: DataType,
    ) -> Self {
        Self {
            leaves: vec![DecodeLeaf { leaf, descriptor }],
            data_type,
            nested: None,
            role: ColumnRole::OutputOnly,
        }
    }

    /// The name of the column, for errors: its path in the Parquet schema for
    /// a flat column, the field's name for a nested one.
    fn name(&self) -> String {
        match (&self.nested, self.leaves.first()) {
            (Some(field), _) => field.root.field.name().clone(),
            (None, Some(leaf)) => leaf.descriptor.path().parts().join("."),
            (None, None) => String::new(),
        }
    }
}

/// Pre-resolved column index binding for one [`CompiledFilter`].
#[derive(Debug, Clone)]
pub(crate) enum FilterBinding {
    /// Single-column filter (`Column`, `ColumnEval`, `DynamicColumn`): reads
    /// `DecodeColumn[col_idx]` and walks `struct_path` (empty for flat leaves).
    Single {
        col_idx: usize,
        struct_path: Vec<usize>,
    },
    /// Multi-column `Filter::Batch`: assembles a `RecordBatch` of `schema`
    /// from `DecodeColumn[c]` for each `c` in `col_indices`.
    Batch {
        schema: SchemaRef,
        col_indices: Vec<usize>,
    },
}

/// Active filter configuration for one [`RowGroupDecoder`].
#[derive(Debug, Clone)]
pub(crate) struct ActiveFilters {
    pub(crate) compiled: Arc<CompiledFilters>,
    /// Indexed by `CompiledFilter::id()`: `true` when RG statistics already
    /// proved this static filter `AllMatched` on this row group.
    pub(crate) skip_filter: Vec<bool>,
    /// Indexed by `CompiledFilter::id()`: `DecodeColumn` binding for each
    /// filter.
    pub(crate) bindings: Arc<[FilterBinding]>,
    /// Cold-start static ordering keys indexed by registration order (`0..n`);
    /// populated only under [`FilterOrder::Adaptive`].
    cold_keys: Vec<ColdFilterKey>,
    /// Cross-row-group feedback prior indexed by registration order (`0..n`);
    /// populated only under [`FilterOrder::Adaptive`].
    prior_feedback: Vec<FilterFeedback>,
    /// Snapshot of each [`CompiledFilter::DynamicColumn`]'s generation taken
    /// when `prior_feedback` was captured, so any later generation bump
    /// (including during chunk I/O or after hand-off) invalidates stale prior
    /// statistics before window 0 runs.
    pub(crate) initial_dynamic_generations: Vec<Option<u64>>,
    /// Filter indices (`0..compiled.filters().len()`) in execution order
    /// (strictly `0..n` for [`FilterOrder::Fixed`]).
    pub(crate) eval_order: Vec<usize>,
}

impl ActiveFilters {
    pub(super) fn new(
        compiled: Arc<CompiledFilters>,
        skip_filter: Vec<bool>,
        bindings: Arc<[FilterBinding]>,
        rg_meta: &RowGroupMetaData,
        schema_descr: &SchemaDescriptor,
        adaptive: &AdaptiveFeedback,
    ) -> Self {
        let n = compiled.filters().len();
        let initial_dynamic_generations: Vec<Option<u64>> = compiled
            .filters()
            .iter()
            .map(|cf| match cf {
                CompiledFilter::DynamicColumn { source, .. } => Some(source.generation()),
                _ => None,
            })
            .collect();
        let (cold_keys, prior_feedback, eval_order) = if compiled.order() == FilterOrder::Adaptive {
            let cold_keys = cold_filter_keys(&compiled, rg_meta, schema_descr);
            let eval_order = adaptive.rank_filters(&cold_keys);
            let mut prior = adaptive.filters().to_vec();
            prior.resize(n, FilterFeedback::default());
            (cold_keys, prior, eval_order)
        } else {
            (Vec::new(), Vec::new(), (0..n).collect())
        };
        Self {
            compiled,
            skip_filter,
            bindings,
            cold_keys,
            prior_feedback,
            initial_dynamic_generations,
            eval_order,
        }
    }
}

/// Counters transferred from a partly-decoded [`RowGroupDecoder`] back to
/// [`FileDecoder`](super::FileDecoder) on mid-row-group hand-off.
pub(crate) struct HandoffStats {
    pub(crate) metrics: DecodeMetrics,
    pub(crate) filter_metrics: Vec<FilterMetrics>,
    pub(crate) filter_eval_rows: Vec<u64>,
    pub(crate) pages_survival_ratio: Option<f64>,
}

/// Tracks distinct evaluated and surviving payload pages for
/// [`RowGroupReport::pages_survival_ratio`], recorded per window right after
/// filter evaluation (before `OFFSET`/`LIMIT`) and reset on mid-RG hand-off.
#[derive(Debug)]
struct PayloadPageTracker {
    oi: ValidatedOffsetIndex,
    nested_min_page_rows: Option<usize>,
    highest_evaluated: Option<usize>,
    evaluated_pages: usize,
    highest_touched: Option<usize>,
    touched_pages: usize,
}

impl PayloadPageTracker {
    fn new(oi: ValidatedOffsetIndex, nested_output: bool) -> Self {
        let nested_min_page_rows = if nested_output {
            oi.pages.iter().map(|page| page.row_count).min()
        } else {
            None
        };
        Self {
            oi,
            nested_min_page_rows,
            highest_evaluated: None,
            evaluated_pages: 0,
            highest_touched: None,
            touched_pages: 0,
        }
    }

    fn nested_page_fits(&self, gap: &Range<usize>) -> bool {
        if self.nested_min_page_rows.is_none_or(|min| gap.len() < min) {
            return false;
        }
        let pages = &self.oi.pages;
        let i = pages.partition_point(|p| p.first_row_index < gap.start);
        pages
            .get(i)
            .is_some_and(|p| p.first_row_index + p.row_count <= gap.end)
    }

    fn reset(&mut self) {
        self.highest_evaluated = None;
        self.evaluated_pages = 0;
        self.highest_touched = None;
        self.touched_pages = 0;
    }

    fn record_evaluated(&mut self, rg_start: usize, pre_filter_sel: &WindowSelection) {
        record_pages_in_window(
            &self.oi,
            rg_start,
            pre_filter_sel,
            &mut self.highest_evaluated,
            &mut self.evaluated_pages,
        );
    }

    fn record_surviving(&mut self, rg_start: usize, post_filter_sel: &WindowSelection) {
        record_pages_in_window(
            &self.oi,
            rg_start,
            post_filter_sel,
            &mut self.highest_touched,
            &mut self.touched_pages,
        );
    }
}

fn record_pages_in_window(
    oi: &ValidatedOffsetIndex,
    rg_start: usize,
    sel: &WindowSelection,
    highest: &mut Option<usize>,
    count: &mut usize,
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
        }
    }
}

/// The reader of a decoded column.
#[derive(Debug)]
enum ColumnDecoder {
    Flat(FlatLeafDecoder),
    Nested(NestedDecoder),
}

impl ColumnDecoder {
    fn read(&mut self, n: usize) -> Result<ArrayRef> {
        match self {
            Self::Flat(r) => r.read(n),
            Self::Nested(r) => r.read(n),
        }
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        match self {
            Self::Flat(r) => r.skip(n),
            Self::Nested(r) => r.skip(n),
        }
    }

    fn rows_left(&self) -> u64 {
        match self {
            Self::Flat(r) => r.rows_left(),
            Self::Nested(r) => r.rows_left(),
        }
    }

    fn take_page_metrics(&mut self) -> PageMetrics {
        match self {
            Self::Flat(r) => r.take_page_metrics(),
            Self::Nested(r) => r.take_page_metrics(),
        }
    }

    fn push_sparse_pages(&mut self, leaf: usize, pages: Vec<SparsePage>) {
        match self {
            Self::Flat(r) => r.push_sparse_pages(pages),
            Self::Nested(r) => r.push_sparse_pages(leaf, pages),
        }
    }
}

/// Backing bytes for one leaf column chunk: either a full contiguous column
/// chunk or a sparse dictionary prefix plus selected data pages.
#[derive(Debug, Clone)]
pub(crate) enum RowGroupChunkData {
    Contiguous(bytes::Bytes),
    Sparse {
        dict_prefix: Option<(bytes::Bytes, u64)>,
        pages: VecDeque<SparsePage>,
        /// Pages omitted by sparse planning before reaching this chunk.
        skipped_pages: u64,
    },
}

impl RowGroupChunkData {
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

/// The bytes of one column chunk and what the footer says about it.
#[derive(Debug, Clone)]
pub(crate) struct RowGroupChunk {
    pub(crate) data: RowGroupChunkData,
    pub(crate) meta: ChunkMeta,
    /// The footer's `total_uncompressed_size` of the chunk, for estimates.
    pub(crate) uncompressed_size: u64,
}

/// Outcome of running filters on one incremental `FilterFirst` window.
#[derive(Debug)]
pub(crate) enum WindowFilterStep {
    /// Zero surviving rows (or all survivors consumed by global `offset`);
    /// zero payload I/O needed.
    Eliminated,
    /// `Projection::None`: `rows` survivors accounted with zero payload I/O.
    ProjectionNone { rows: usize, rg_end: usize },
    /// Surviving rows require `OutputOnly` payload leaves covering `row_range`.
    NeedsPayload { row_range: Range<usize> },
}

/// Per-column decode state within a [`PendingWindow`].
#[derive(Debug, Clone)]
enum LiveColumn {
    /// `readers[c]` + `pending_skips[c]` is still positioned at `sel` start.
    Undecoded,
    /// `readers[c]` has decoded past `sel` end and holds the array of length `sel.len()`.
    Materialized(ArrayRef),
    /// `readers[c]` has selectively decoded past `sel` end and holds only the
    /// `sel.selected_count()` selected rows of `sel`.
    Selected(ArrayRef),
    /// `readers[c]` has consumed `sel` via a non-materializing filter fast path
    /// (`eval_nulls` or dictionary key evaluation / 0-match skip); no array was
    /// materialized and `pending_skips[c]` must not be incremented for `sel`.
    Consumed,
}

impl LiveColumn {
    #[inline]
    fn is_undecoded(&self) -> bool {
        matches!(self, Self::Undecoded)
    }

    #[inline]
    fn as_array(&self) -> Option<&ArrayRef> {
        match self {
            Self::Materialized(arr) => Some(arr),
            Self::Undecoded | Self::Selected(_) | Self::Consumed => None,
        }
    }
}

/// Tail of a window split by a column short read or nested batch budget.
///
/// Invariant: for every column `c`, either `live_columns[c]` is
/// [`LiveColumn::Materialized`] with `arr.len() == sel.len()` or
/// [`LiveColumn::Consumed`] (meaning `readers[c]` has already consumed past
/// `sel` end), or [`LiveColumn::Undecoded`] (meaning `readers[c]` +
/// `pending_skips[c]` is positioned at `sel` start).
#[derive(Debug)]
pub(crate) struct PendingWindow {
    /// Row-group-local starting row coordinate of `sel[0]`.
    pub(crate) rg_start: usize,
    pub(crate) sel: WindowSelection,
    /// Pre-filter selection snapshot for `PayloadPageTracker` accounting
    /// (populated only when `payload_page_trackers` is non-empty and consumed
    /// once when filters finish on this window slice).
    pre_filter_sel: Option<WindowSelection>,
    live_columns: Vec<LiveColumn>,
    /// Position in `ActiveFilters::eval_order` to resume from (`usize::MAX` or
    /// `eval_order.len()` when all filters have already run on `sel`).
    pub(crate) next_filter_pos: usize,
}

/// What a [`RowGroupDecoder`] holds of its columns.
#[derive(Debug)]
enum Columns {
    /// Compressed chunks keyed by Parquet leaf index, before the first batch:
    /// column decoders are initialized lazily on the first batch.
    Chunks(HashMap<usize, RowGroupChunk>),
    /// Open decoders for active columns (`0..active_col_count`) with deferred
    /// skip counts, staged chunks for lazily-opened columns, and any
    /// short-read pending windows.
    Open {
        readers: Vec<Option<ColumnDecoder>>,
        staged_chunks: HashMap<usize, RowGroupChunk>,
        budget: BatchBudget,
        pending_skips: Vec<usize>,
        pending_windows: VecDeque<PendingWindow>,
    },
    /// Decoding finished or pre-resolved into `ready_batches`.
    Drained,
    /// Decoding failed.
    Failed,
}

/// Construction arguments for [`RowGroupDecoder::new_plan`].
pub(crate) struct RowGroupPlan {
    pub(crate) row_group: usize,
    pub(crate) selection: RowSelection,
    pub(crate) schema: SchemaRef,
    pub(crate) columns: Arc<[DecodeColumn]>,
    pub(crate) output_columns: usize,
    pub(crate) chunks: HashMap<usize, RowGroupChunk>,
    pub(crate) batch_size: usize,
    pub(crate) batch_bytes: usize,
    pub(crate) window_rows: usize,
    pub(crate) options: ChunkOptions,
    pub(crate) active_filters: Option<ActiveFilters>,
    pub(crate) offset_remaining: usize,
    pub(crate) limit_remaining: Option<usize>,
    /// Validated `OffsetIndex`es of active indexed leaves so window extraction
    /// stops before any skipped run that omits a sparse page.
    pub(crate) leaf_page_indexes: Vec<ValidatedOffsetIndex>,
    /// Validated `OffsetIndex`es of payload (`OutputOnly`, or output) leaves
    /// used to measure [`RowGroupReport::pages_survival_ratio`].
    pub(crate) payload_page_indexes: Vec<(usize, ValidatedOffsetIndex)>,
    /// Whether dictionary-page filter pre-evaluation and whole-page skipping
    /// are enabled (`PruningOptions::dictionary_pages`).
    pub(crate) dictionary_pruning: bool,
    /// Memory budget (bytes) for dictionary-page filter pre-evaluation.
    pub(crate) dict_filter_budget: usize,
}

/// Decodes selected rows of one row group from owned column-chunk bytes into
/// Arrow [`RecordBatch`]es.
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
    row_group: usize,
    /// Bounding RG-local row span reported by [`Self::row_range`].
    row_range: Range<usize>,
    /// Row-group-local cursor of the next unfinalized window (coordinate 1).
    orig_rg_cursor: usize,
    /// Initial-selection rows finalized before `orig_rg_cursor` (coordinate 2).
    selected_ordinal: usize,
    /// Post-filter survivors consumed by global `offset` since hand-off
    /// (coordinate 3).
    offset_consumed: usize,
    /// Rows yielded by [`Iterator::next`] since hand-off (coordinate 4).
    rows_emitted: usize,
    /// Total rows emitted across the lifetime of this row group (not reset by
    /// `hand_off`, used by `FileDecoder` to distinguish 0-row filtered RGs).
    total_emitted_ever: usize,
    /// Total post-filter surviving rows seen across this row group (used to
    /// distinguish `FilteredOut` from `OffsetSkipped`).
    total_survivors: usize,
    /// Post-filter surviving rows seen since hand-off (fallback numerator for
    /// `pages_survival_ratio` when no payload offset index is present).
    handoff_survivors: usize,
    /// RG-local cursor just past the last batch yielded to the caller.
    emitted_rg_end: usize,
    /// Streaming cursor over the row group's initial [`RowSelection`].
    cursor: OwnedSelectionCursor,
    /// Remaining global offset to consume inside this RG (0 for static RGs).
    offset_remaining: usize,
    /// Remaining row limit for this RG (`None` if unbounded).
    limit_remaining: Option<usize>,
    /// Whether this decoder runs row filters dynamically.
    dynamic: bool,
    active_filters: Option<ActiveFilters>,
    /// Per-filter evaluation counters since hand-off, indexed by registration
    /// order (`0..num_filters`), reported in [`RowGroupReport::filter_metrics`].
    filter_metrics: Vec<FilterMetrics>,
    /// Per-filter scanned row counts aligned with `filter_metrics`.
    filter_eval_rows: Vec<u64>,
    /// Intra-RG cumulative adaptive stats per filter (not reset on hand-off;
    /// reset per filter when a `DynamicColumnFilter` generation changes).
    rg_adaptive_stats: Vec<FilterFeedback>,
    /// Last observed `DynamicColumnFilter::generation()` per filter index.
    dynamic_generations: Vec<Option<u64>>,
    /// Number of filtered windows evaluated in this row group (controls
    /// periodic reordering cadence under [`FilterOrder::Adaptive`]).
    windows_evaluated: u64,
    schema: SchemaRef,
    estimated_memory_bytes: usize,
    metrics: DecodeMetrics,
    batch_size: usize,
    batch_bytes: usize,
    window_rows: usize,
    columns: Arc<[DecodeColumn]>,
    /// Number of output columns (`0..output_columns`); columns at
    /// `output_columns..` are `FilterOnly`.
    output_columns: usize,
    /// Number of columns actually opened for this RG (`columns.len()` when
    /// `active_filters.is_some()`, else `output_columns`).
    active_columns: usize,
    options: ChunkOptions,
    state: Columns,
    /// Ready batches buffered from coalescing overflow or pre-resolution for
    /// `poll_row_group()`, paired with the RG-local cursor after each batch.
    ready_batches: VecDeque<(RecordBatch, usize)>,
    /// Compressed bytes held by this decoder, for memory accounting.
    chunk_bytes: u64,
    /// Validated `OffsetIndex`es of active indexed leaves so window extraction
    /// stops before any skipped run that omits a sparse page.
    leaf_page_indexes: Vec<ValidatedOffsetIndex>,
    /// Per-leaf payload page survival trackers for
    /// [`RowGroupReport::pages_survival_ratio`].
    payload_page_trackers: Vec<PayloadPageTracker>,
    /// Accumulated `Projection::None` rows carried from earlier `FilterFirst`
    /// windows when handing off mid-RG to [`Iterator::next`].
    carried_proj_none_rows: usize,
    /// RG-local cursor end corresponding to `carried_proj_none_rows`.
    carried_proj_none_rg_end: usize,
    /// Whether dictionary-page filter pre-evaluation and whole-page skipping
    /// are enabled.
    dictionary_pruning: bool,
    /// Memory budget (bytes) for dictionary-page filter pre-evaluation.
    dict_filter_budget: usize,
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
        schema: SchemaRef,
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
    pub fn schema(&self) -> &SchemaRef {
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
            .map(|(b, _)| b.num_rows())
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
                if batch.num_rows() <= keep {
                    keep -= batch.num_rows();
                    trimmed.push_back((batch, end_pos));
                } else {
                    trimmed.push_back((batch.slice(0, keep), end_pos));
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
        while let Some(batch_res) = self.next() {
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

    /// Makes the column decoder of `column` from `chunks`.
    fn make_reader(
        &self,
        column: &DecodeColumn,
        chunks: &HashMap<usize, RowGroupChunk>,
        budget: &BatchBudget,
    ) -> Result<ColumnDecoder> {
        let get_chunk = |leaf: usize| -> Result<&RowGroupChunk> {
            chunks.get(&leaf).ok_or_else(|| {
                ParquetError::General(format!(
                    "The row group decoder has no chunk of {} (leaf {leaf})",
                    column.name()
                ))
            })
        };
        let Some(field) = &column.nested else {
            let Some(leaf) = column.leaves.first() else {
                return Err(ParquetError::General(format!(
                    "{} has no leaf",
                    column.name()
                )));
            };
            let chunk = get_chunk(leaf.leaf)?;
            let mut reader = match &chunk.data {
                RowGroupChunkData::Contiguous(bytes) => FlatLeafDecoder::try_new(
                    bytes.clone(),
                    &leaf.descriptor,
                    &chunk.meta,
                    &column.data_type,
                    &self.options,
                )?,
                RowGroupChunkData::Sparse {
                    dict_prefix,
                    pages,
                    skipped_pages,
                } => {
                    let mut r = FlatLeafDecoder::try_new_sparse(
                        dict_prefix.clone(),
                        pages.clone(),
                        &leaf.descriptor,
                        &chunk.meta,
                        &column.data_type,
                        &self.options,
                    )?;
                    if *skipped_pages > 0 {
                        r.record_pages_skipped(*skipped_pages);
                    }
                    r
                }
            };
            let _ = &mut reader;
            debug_assert_eq!(reader.data_type(), &column.data_type);
            return Ok(ColumnDecoder::Flat(reader));
        };
        let mut leaves = Vec::with_capacity(column.leaves.len());
        for (leaf, plan) in column.leaves.iter().zip(&field.leaves) {
            let chunk = get_chunk(leaf.leaf)?;
            let shape = plan.shape_for_chunk(
                chunk.uncompressed_size,
                chunk.meta.num_values,
                self.options.max_page_size,
            );
            let leaf_decoder = match &chunk.data {
                RowGroupChunkData::Contiguous(bytes) => NestedLeafDecoder::try_new(
                    bytes.clone(),
                    &leaf.descriptor,
                    &chunk.meta,
                    &plan.data_type,
                    &self.options,
                    shape,
                )?,
                RowGroupChunkData::Sparse {
                    dict_prefix,
                    pages,
                    skipped_pages,
                } => {
                    let mut r = NestedLeafDecoder::try_new_sparse(
                        dict_prefix.clone(),
                        pages.clone(),
                        &leaf.descriptor,
                        &chunk.meta,
                        &plan.data_type,
                        &self.options,
                        shape,
                    )?;
                    if *skipped_pages > 0 {
                        r.record_pages_skipped(*skipped_pages);
                    }
                    r
                }
            };
            leaves.push(leaf_decoder);
        }
        Ok(ColumnDecoder::Nested(NestedDecoder::new(
            Arc::clone(field),
            leaves,
            budget,
        )))
    }

    /// Drains page-level counters from every open column decoder into
    /// `self.metrics` without double counting.
    fn drain_page_metrics(&mut self) {
        if let Columns::Open { readers, .. } = &mut self.state {
            for reader in readers.iter_mut().flatten() {
                let m = reader.take_page_metrics();
                self.metrics.pages_decompressed = self
                    .metrics
                    .pages_decompressed
                    .saturating_add(m.pages_decompressed);
                self.metrics.pages_skipped =
                    self.metrics.pages_skipped.saturating_add(m.pages_skipped);
            }
        }
    }

    /// Lazily initializes column decoders for `0..self.active_columns`.
    fn open(&mut self, chunks: HashMap<usize, RowGroupChunk>) -> Result<()> {
        let mut readers = Vec::with_capacity(self.active_columns);
        let columns = Arc::clone(&self.columns);
        let active_slice = &columns[..self.active_columns];
        let weight = active_slice
            .iter()
            .filter_map(|c| c.nested.as_ref())
            .map(|f| f.weight())
            .fold(0, u64::saturating_add);
        let budget =
            BatchBudget::with_batch_bytes(weight, self.batch_bytes, self.options.max_row_bytes);
        let remaining_rg_rows = self.cursor.remaining_rows() as u64;
        for column in active_slice {
            let reader = self.make_reader(column, &chunks, &budget)?;
            if reader.rows_left() < remaining_rg_rows {
                return Err(chunk_ended(column, self.row_group));
            }
            readers.push(Some(reader));
        }
        self.metrics.row_groups_read = 1;
        self.metrics.compressed_bytes_consumed = self.chunk_bytes;
        self.state = Columns::Open {
            pending_skips: vec![0; readers.len()],
            pending_windows: VecDeque::new(),
            staged_chunks: HashMap::new(),
            budget,
            readers,
        };
        Ok(())
    }

    /// Records omitted sparse pages directly in this row group's metrics.
    pub(crate) fn record_sparse_skipped_pages(&mut self, skipped: u64) {
        self.metrics.pages_skipped = self.metrics.pages_skipped.saturating_add(skipped);
    }

    /// Current RG-local cursor of the next unfinalized window.
    #[inline]
    pub(crate) fn orig_rg_cursor(&self) -> usize {
        self.orig_rg_cursor
    }

    /// Delivers a full contiguous chunk for an unindexed leaf in incremental
    /// `FilterFirst` mode.
    pub(crate) fn deliver_leaf_contiguous(&mut self, leaf: usize, chunk: RowGroupChunk) {
        let len = chunk.data.byte_len();
        self.chunk_bytes = self.chunk_bytes.saturating_add(len);
        self.metrics.compressed_bytes_consumed =
            self.metrics.compressed_bytes_consumed.saturating_add(len);
        if let Columns::Open { staged_chunks, .. } = &mut self.state {
            staged_chunks.insert(leaf, chunk);
        }
    }

    /// Delivers newly fetched sparse pages (and optional `dict_prefix` on first
    /// delivery) for `leaf` in incremental `FilterFirst` mode, pushing directly
    /// into already-open column decoders so boundary page decoders stay open
    /// across windows with zero re-decompressions.
    pub(crate) fn deliver_leaf_sparse(
        &mut self,
        leaf: usize,
        dict_prefix: Option<(bytes::Bytes, u64)>,
        pages: Vec<SparsePage>,
        meta: ChunkMeta,
        uncompressed_size: u64,
    ) {
        let bytes_added: u64 = dict_prefix.as_ref().map_or(0, |(b, _)| b.len() as u64)
            + pages.iter().map(|p| p.bytes.len() as u64).sum::<u64>();
        self.chunk_bytes = self.chunk_bytes.saturating_add(bytes_added);
        self.metrics.compressed_bytes_consumed = self
            .metrics
            .compressed_bytes_consumed
            .saturating_add(bytes_added);

        let Columns::Open {
            readers,
            staged_chunks,
            ..
        } = &mut self.state
        else {
            return;
        };

        let mut any_unopened = false;
        let mut open_targets = Vec::new();
        for (c, col) in self.columns.iter().take(self.active_columns).enumerate() {
            if col.leaves.iter().any(|l| l.leaf == leaf) {
                if readers[c].is_some() {
                    open_targets.push(c);
                } else {
                    any_unopened = true;
                }
            }
        }

        if any_unopened {
            let entry = staged_chunks.entry(leaf).or_insert_with(|| RowGroupChunk {
                data: RowGroupChunkData::Sparse {
                    dict_prefix: dict_prefix.clone(),
                    pages: VecDeque::new(),
                    skipped_pages: 0,
                },
                meta,
                uncompressed_size,
            });
            if let RowGroupChunkData::Sparse {
                dict_prefix: existing_dict,
                pages: staged_pages,
                ..
            } = &mut entry.data
            {
                if existing_dict.is_none() && dict_prefix.is_some() {
                    *existing_dict = dict_prefix;
                }
                staged_pages.extend(pages.iter().cloned());
            }
        }

        if open_targets.len() == 1 {
            if let Some(reader) = &mut readers[open_targets[0]] {
                reader.push_sparse_pages(leaf, pages);
            }
        } else {
            for c in open_targets {
                if let Some(reader) = &mut readers[c] {
                    reader.push_sparse_pages(leaf, pages.clone());
                }
            }
        }
    }

    /// Pops the next buffered ready batch, updating emission counters.
    pub(crate) fn pop_ready_batch(&mut self) -> Option<RecordBatch> {
        let (batch, rg_end) = self.ready_batches.pop_front()?;
        let rows = batch.num_rows();
        self.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(rg_end);
        self.metrics.rows_emitted += rows as u64;
        Some(batch)
    }

    /// Pulls the next window for incremental `FilterFirst` execution (skipping
    /// leading unselected runs in O(1)), returning `None` when the RG or
    /// `limit_remaining` is exhausted.
    pub(crate) fn take_next_filter_window(&mut self) -> Option<PendingWindow> {
        if self.limit_remaining == Some(0)
            || matches!(self.state, Columns::Drained | Columns::Failed)
        {
            return None;
        }
        self.pop_or_take_window(0)
    }

    /// Peeks the row-group-local span of the next filter window without
    /// mutating decoder state, skipping Page Index / `RowSelection` gaps so
    /// `FilterFirst` prefetches never touch already-skipped filter pages.
    pub(crate) fn peek_next_filter_window_range(&self) -> Option<Range<usize>> {
        if self.limit_remaining == Some(0) {
            return None;
        }
        let Columns::Open {
            pending_windows, ..
        } = &self.state
        else {
            return None;
        };
        if let Some(pending) = pending_windows.front() {
            let needs_filter = self
                .active_filters
                .as_ref()
                .is_some_and(|af| pending.next_filter_pos < af.eval_order.len());
            if !needs_filter {
                return None;
            }
            return pending
                .sel
                .selected_bounds()
                .map(|b| pending.rg_start + b.start..pending.rg_start + b.end);
        }
        let max_len = if self.output_columns == 0 {
            self.window_rows.clamp(1, PROJECTION_NONE_FILTER_WINDOW)
        } else {
            self.window_rows.max(1)
        };
        if self.leaf_page_indexes.is_empty() {
            self.cursor.peek_next_selected_range(max_len, |_| false)
        } else {
            let indexes = &self.leaf_page_indexes;
            self.cursor.peek_next_selected_range(max_len, |gap| {
                indexes.iter().any(|oi| {
                    let first = oi.pages.partition_point(|p| p.first_row_index < gap.start);
                    oi.pages
                        .get(first)
                        .is_some_and(|p| p.first_row_index.saturating_add(p.row_count) <= gap.end)
                })
            })
        }
    }

    /// Visits surviving row runs in the already evaluated tail of `head`.
    /// The incremental payload phase only queues fragments of this window via
    /// `split_window`; it has not pulled the next source window from the cursor.
    /// Apply OFFSET and LIMIT on copies, since delivery still owns the budget.
    pub(crate) fn visit_filtered_payload_tail(
        &self,
        head: &PendingWindow,
        max_rows: usize,
        mut visit: impl FnMut(Range<usize>) -> bool,
    ) {
        let Columns::Open {
            pending_windows, ..
        } = &self.state
        else {
            return;
        };
        let filters = self
            .active_filters
            .as_ref()
            .map_or(0, |af| af.eval_order.len());
        let head_selected = head.sel.selected_count();
        let mut offset = self.offset_remaining.saturating_sub(head_selected);
        let mut limit = self
            .limit_remaining
            .unwrap_or(usize::MAX)
            .saturating_sub(head_selected.saturating_sub(self.offset_remaining));
        let mut next_start = head.rg_start + head.sel.len();
        let end = next_start.saturating_add(max_rows);
        for tail in pending_windows {
            if limit == 0
                || next_start >= end
                || tail.rg_start != next_start
                || tail.next_filter_pos < filters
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

    /// Pushes an in-progress window back onto the front of `pending_windows`
    /// (used when transitioning a `FilterFirst` RG to `poll_row_group()`).
    pub(crate) fn push_front_pending_window(&mut self, win: PendingWindow) {
        if let Columns::Open {
            pending_windows, ..
        } = &mut self.state
        {
            pending_windows.push_front(win);
        }
    }

    /// Evaluates active filters on `win` in incremental `FilterFirst` mode,
    /// trimming leading/trailing unselected rows and splitting before any
    /// unselected gap that skips a full payload page.
    pub(crate) fn run_filter_step(
        &mut self,
        win: &mut PendingWindow,
        mut gap_skips_payload_page: impl FnMut(Range<usize>) -> bool,
    ) -> Result<WindowFilterStep> {
        self.run_active_filters_on_window(win)?;
        self.drain_page_metrics();

        let cur_len = win.sel.len();
        let survivors = win.sel.selected_count();
        if survivors == 0 {
            self.skip_undecoded_and_advance(win, cur_len, 0);
            return Ok(WindowFilterStep::Eliminated);
        }
        if self.offset_remaining >= survivors {
            self.commit_window_survivors(survivors);
            self.skip_undecoded_and_advance(win, cur_len, survivors);
            return Ok(WindowFilterStep::Eliminated);
        }

        // Projection::None: commit offset/limit without any payload I/O.
        if self.output_columns == 0 {
            let (_, take_n) = self.commit_window_survivors(survivors);
            self.skip_undecoded_and_advance(win, cur_len, survivors);
            return Ok(WindowFilterStep::ProjectionNone {
                rows: take_n,
                rg_end: self.orig_rg_cursor,
            });
        }

        self.truncate_terminal_payload_window(win);
        if let Some(bounds) = win.sel.selected_bounds() {
            self.trim_payload_window(win, bounds);
        }
        let win_rg_start = win.rg_start;
        if let Some(split_at) = win.sel.find_page_skipping_gap(|g| {
            gap_skips_payload_page(win_rg_start + g.start..win_rg_start + g.end)
        }) && let Columns::Open {
            pending_windows, ..
        } = &mut self.state
        {
            split_window(win, split_at, pending_windows);
        }

        Ok(WindowFilterStep::NeedsPayload {
            row_range: win.rg_start..win.rg_start + win.sel.len(),
        })
    }

    /// Commits the final survivor count after any window splitting and returns
    /// how many survivors to skip and emit.
    fn commit_window_survivors(&mut self, survivors: usize) -> (usize, usize) {
        self.total_survivors += survivors;
        self.handoff_survivors += survivors;
        let skip = self.offset_remaining.min(survivors);
        self.offset_remaining -= skip;
        self.offset_consumed += skip;
        let after_offset = survivors - skip;
        let take = if let Some(limit) = &mut self.limit_remaining {
            let take = after_offset.min(*limit);
            *limit -= take;
            take
        } else {
            after_offset
        };
        (skip, take)
    }

    /// Materializes `OutputOnly` columns for `win`, commits offset/limit,
    /// compacts output arrays once, and emits a [`RecordBatch`] (pushing any
    /// overflow slice to `ready_batches`).
    pub(crate) fn materialize_window_payload(
        &mut self,
        mut win: PendingWindow,
    ) -> Result<Option<RecordBatch>> {
        if self.output_columns > 0 {
            self.ensure_output_columns_decoded(&mut win)?;
        }
        self.drain_page_metrics();

        let cur_len = win.sel.len();
        let survivors = win.sel.selected_count();
        if survivors == 0 {
            self.skip_undecoded_and_advance(&win, cur_len, 0);
            return Ok(None);
        }

        let (skip_off, take_n) = self.commit_window_survivors(survivors);
        if take_n == 0 {
            self.skip_undecoded_and_advance(&win, cur_len, survivors);
            return Ok(None);
        }

        self.skip_undecoded_and_advance(&win, cur_len, survivors);
        let window_rg_end = self.orig_rg_cursor;

        let emit_sel = win.sel.slice_selected(skip_off, take_n);
        debug_assert_eq!(emit_sel.selected_count(), take_n);

        let mut arrays = Vec::with_capacity(self.output_columns);
        for slot in win.live_columns.iter().take(self.output_columns) {
            match slot {
                LiveColumn::Materialized(arr) => arrays.push(compact_array(arr, &emit_sel)?),
                LiveColumn::Selected(arr) => {
                    debug_assert_eq!(arr.len(), survivors);
                    arrays.push(if skip_off == 0 && take_n == survivors {
                        Arc::clone(arr)
                    } else {
                        arr.slice(skip_off, take_n)
                    });
                }
                LiveColumn::Undecoded | LiveColumn::Consumed => {
                    unreachable!("output column decoded before emission")
                }
            }
        }
        let batch = RecordBatch::try_new(Arc::clone(&self.schema), arrays).map_err(arrow_error)?;

        let out = if batch.num_rows() > self.batch_size {
            let head = batch.slice(0, self.batch_size);
            let tail = batch.slice(self.batch_size, batch.num_rows() - self.batch_size);
            self.ready_batches.push_back((tail, window_rg_end));
            head
        } else {
            batch
        };
        let rows = out.num_rows();
        self.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(window_rg_end);
        self.metrics.rows_emitted += rows as u64;
        Ok(Some(out))
    }

    /// Emits a single coalesced 0-column batch for `Projection::None` after
    /// incremental filtering finishes.
    pub(crate) fn finalize_projection_none(
        &mut self,
        rows: usize,
        rg_end: usize,
    ) -> Result<Option<RecordBatch>> {
        if rows == 0 {
            return Ok(None);
        }
        let options = RecordBatchOptions::new().with_row_count(Some(rows));
        let batch =
            RecordBatch::try_new_with_options(Arc::clone(&self.schema), Vec::new(), &options)
                .map_err(arrow_error)?;
        self.rows_emitted += rows;
        self.total_emitted_ever += rows;
        self.emitted_rg_end = self.emitted_rg_end.max(rg_end);
        self.metrics.rows_emitted += rows as u64;
        Ok(Some(batch))
    }

    /// Keeps the supplied bounds, preserving filter progress in any tail.
    fn trim_payload_window(&mut self, win: &mut PendingWindow, bounds: Range<usize>) {
        let end = bounds.end - bounds.start;
        if bounds.start > 0 {
            self.trim_window_leading(win, bounds.start);
        }
        if end < win.sel.len()
            && let Columns::Open {
                pending_windows, ..
            } = &mut self.state
        {
            split_window(win, end, pending_windows);
        }
    }

    /// Trims `lead` leading unselected rows off `win`, advancing readers
    /// through the same accounting as an eliminated window.
    fn trim_window_leading(&mut self, win: &mut PendingWindow, lead: usize) {
        debug_assert!(lead > 0 && lead < win.sel.len());
        if let Columns::Open { pending_skips, .. } = &mut self.state {
            for (c, slot) in win.live_columns.iter_mut().enumerate() {
                match slot {
                    LiveColumn::Materialized(arr) => *arr = arr.slice(lead, arr.len() - lead),
                    LiveColumn::Undecoded => pending_skips[c] += lead,
                    LiveColumn::Selected(_) | LiveColumn::Consumed => {}
                }
            }
        }
        win.sel = win.sel.slice(lead, win.sel.len() - lead);
        win.rg_start += lead;
        self.orig_rg_cursor += lead;
    }

    /// Avoids planning/assembling rejected rows in nested payloads. Flat
    /// payload readers already take the selection directly.
    fn trim_nested_payload_window(&mut self, win: &mut PendingWindow) {
        if win.sel.is_all()
            || self.active_filters.is_none()
            || !self.columns[..self.output_columns]
                .iter()
                .zip(&win.live_columns)
                .any(|(col, slot)| {
                    col.role == ColumnRole::OutputOnly
                        && col.nested.is_some()
                        && slot.is_undecoded()
                })
        {
            return;
        }
        let Some(bounds) = win.sel.selected_bounds() else {
            return;
        };
        // Require substantial savings per split. Index hints must not turn a
        // scattered mask into many tiny nested plans and Arrow batches.
        // Base this on the original window cap, not on each shrinking tail.
        let min_gap = self.window_rows.div_ceil(8);
        let trackers = &self.payload_page_trackers;
        let split_at = if trackers.iter().any(|t| t.nested_min_page_rows.is_some()) {
            win.sel.find_page_skipping_gap(|gap| {
                if gap.len() < min_gap {
                    return false;
                }
                let gap = win.rg_start + gap.start..win.rg_start + gap.end;
                trackers.iter().any(|t| t.nested_page_fits(&gap))
            })
        } else {
            None
        };
        // Offsets only identify a profitable split in a gap already proven
        // empty by the predicate. Readers advance using actual decoded rows.
        let start = if bounds.start >= min_gap {
            bounds.start
        } else {
            0
        };
        let end = split_at.unwrap_or_else(|| {
            if win.sel.len() - bounds.end >= min_gap {
                bounds.end
            } else {
                win.sel.len()
            }
        });
        if start > 0 && win.live_columns.iter().any(|c| !c.is_undecoded()) {
            self.metrics.rows_decoded += start as u64;
        }
        self.trim_payload_window(win, start..end);
    }

    /// Produces the next non-empty [`RecordBatch`] (coalescing small surviving
    /// windows up to `self.batch_size`), or `Ok(None)` when the row group or
    /// `limit_remaining` is exhausted.
    fn next_batch(&mut self) -> Result<Option<(RecordBatch, usize)>> {
        if let Some(ready) = self.ready_batches.pop_front() {
            return Ok(Some(ready));
        }
        if matches!(self.state, Columns::Drained) || self.limit_remaining == Some(0) {
            if self.carried_proj_none_rows > 0 {
                let rows = std::mem::take(&mut self.carried_proj_none_rows);
                let rg_end = self.carried_proj_none_rg_end.max(self.orig_rg_cursor);
                let options = RecordBatchOptions::new().with_row_count(Some(rows));
                let batch = RecordBatch::try_new_with_options(
                    Arc::clone(&self.schema),
                    Vec::new(),
                    &options,
                )
                .map_err(arrow_error)?;
                return Ok(Some((batch, rg_end)));
            }
            return Ok(None);
        }

        // Fast path: Projection::None without active filters emits one 0-column
        // batch for all selected rows in the row group (subject to limit).
        if self.output_columns == 0 && self.active_filters.is_none() {
            let available = self.cursor.remaining_selected();
            let take = match self.limit_remaining {
                Some(lim) => available.min(lim),
                None => available,
            };
            if let Some(lim) = &mut self.limit_remaining {
                *lim -= take;
            }
            // Advance cursor to end in O(1) without allocating a bitmask.
            let rem = self.cursor.remaining_rows();
            self.cursor.finish();
            self.orig_rg_cursor += rem;
            self.selected_ordinal += available;
            self.total_survivors += take;
            self.state = Columns::Drained;
            let total_rows = take + std::mem::take(&mut self.carried_proj_none_rows);
            if total_rows == 0 {
                return Ok(None);
            }
            self.metrics.rows_decoded += take as u64;
            let options = RecordBatchOptions::new().with_row_count(Some(total_rows));
            let batch =
                RecordBatch::try_new_with_options(Arc::clone(&self.schema), Vec::new(), &options)
                    .map_err(arrow_error)?;
            return Ok(Some((batch, self.row_range.end)));
        }

        let mut accum: Vec<RecordBatch> = Vec::new();
        let mut accum_rows = 0usize;
        let mut accum_bytes = 0usize;
        let mut accum_rg_end = self.orig_rg_cursor.max(self.carried_proj_none_rg_end);
        let mut proj_none_rows = std::mem::take(&mut self.carried_proj_none_rows);

        loop {
            if self.limit_remaining == Some(0) {
                break;
            }
            if self.output_columns > 0
                && (accum_rows >= self.batch_size || accum_bytes >= self.batch_bytes)
            {
                break;
            }

            // Pop a pending short-read window, or pull the next window from cursor.
            let Some(mut win) = self.pop_or_take_window(accum_rows) else {
                break;
            };

            // If filters are active and haven't all run yet on `win`, evaluate them.
            self.run_active_filters_on_window(&mut win)?;

            let cur_len = win.sel.len();
            let survivors = win.sel.selected_count();

            // Zero survivors (from initial RowSelection or filters): skip all
            // undecoded columns in O(1) and move to the next window.
            if survivors == 0 {
                self.skip_undecoded_and_advance(&win, cur_len, 0);
                continue;
            }

            // Check if all survivors are consumed by global `offset_remaining`
            // BEFORE decoding any OutputOnly columns (saves all payload decode!).
            if self.offset_remaining >= survivors {
                self.commit_window_survivors(survivors);
                self.skip_undecoded_and_advance(&win, cur_len, survivors);
                continue;
            }

            // Some rows survive past `offset_remaining`: decode any remaining
            // OutputOnly columns (`0..self.output_columns`) BEFORE mutating
            // `offset_remaining`/`limit_remaining` so a short read in an
            // OutputOnly column splits `win` without double-counting.
            if self.output_columns > 0 {
                if self.dynamic {
                    self.truncate_terminal_payload_window(&mut win);
                }
                self.trim_nested_payload_window(&mut win);
                self.ensure_output_columns_decoded(&mut win)?;
            }

            // Recompute lengths after any possible OutputOnly short-read split!
            let cur_len = win.sel.len();
            let survivors = win.sel.selected_count();
            if survivors == 0 {
                self.skip_undecoded_and_advance(&win, cur_len, 0);
                continue;
            }

            let (skip_off, take_n) = self.commit_window_survivors(survivors);
            if skip_off == survivors {
                self.skip_undecoded_and_advance(&win, cur_len, survivors);
                continue;
            }
            if take_n == 0 {
                self.skip_undecoded_and_advance(&win, cur_len, survivors);
                break;
            }

            // Advance `pending_skips` for any undecoded FilterOnly columns and
            // advance RG coordinates.
            self.skip_undecoded_and_advance(&win, cur_len, survivors);
            let window_rg_end = self.orig_rg_cursor;

            // Projection::None with active filters: just accumulate surviving row count.
            if self.output_columns == 0 {
                proj_none_rows += take_n;
                accum_rg_end = window_rg_end;
                continue;
            }

            let emit_sel = win.sel.slice_selected(skip_off, take_n);
            debug_assert_eq!(emit_sel.selected_count(), take_n);

            // Compact each output column ONCE from `live_columns`.
            let mut arrays = Vec::with_capacity(self.output_columns);
            for slot in win.live_columns.iter().take(self.output_columns) {
                match slot {
                    LiveColumn::Materialized(arr) => arrays.push(compact_array(arr, &emit_sel)?),
                    LiveColumn::Selected(arr) => {
                        debug_assert_eq!(arr.len(), survivors);
                        arrays.push(if skip_off == 0 && take_n == survivors {
                            Arc::clone(arr)
                        } else {
                            arr.slice(skip_off, take_n)
                        });
                    }
                    LiveColumn::Undecoded | LiveColumn::Consumed => {
                        unreachable!("output column decoded before emission")
                    }
                }
            }
            let batch =
                RecordBatch::try_new(Arc::clone(&self.schema), arrays).map_err(arrow_error)?;

            // Fast path: full-size or single-shot unfiltered batch -> return
            // immediately without copying.
            if accum.is_empty() && (batch.num_rows() >= self.batch_size || !self.dynamic) {
                if batch.num_rows() > self.batch_size {
                    let head = batch.slice(0, self.batch_size);
                    let tail = batch.slice(self.batch_size, batch.num_rows() - self.batch_size);
                    self.ready_batches.push_back((tail, window_rg_end));
                    return Ok(Some((head, window_rg_end)));
                }
                return Ok(Some((batch, window_rg_end)));
            }

            // Coalesce small surviving windows up to `self.batch_size` / `self.batch_bytes`.
            let batch_mem = batch.get_array_memory_size();
            if !accum.is_empty()
                && (!can_coalesce_batches(&accum, &batch)
                    || accum_bytes.saturating_add(batch_mem) > self.batch_bytes)
            {
                self.ready_batches.push_back((batch, window_rg_end));
                break;
            }
            if accum_rows + batch.num_rows() <= self.batch_size {
                accum_rows += batch.num_rows();
                accum_bytes = accum_bytes.saturating_add(batch_mem);
                accum_rg_end = window_rg_end;
                accum.push(batch);
            } else {
                let need = self.batch_size - accum_rows;
                let head = batch.slice(0, need);
                let tail = batch.slice(need, batch.num_rows() - need);
                accum_rg_end = window_rg_end;
                accum.push(head);
                self.ready_batches.push_back((tail, window_rg_end));
                break;
            }
        }

        if self.output_columns == 0 {
            if proj_none_rows == 0 {
                return Ok(None);
            }
            let options = RecordBatchOptions::new().with_row_count(Some(proj_none_rows));
            let batch =
                RecordBatch::try_new_with_options(Arc::clone(&self.schema), Vec::new(), &options)
                    .map_err(arrow_error)?;
            return Ok(Some((batch, accum_rg_end)));
        }

        if accum.is_empty() {
            return Ok(None);
        }
        let combined = concat_record_batches(&self.schema, &accum)?;
        Ok(Some((combined, accum_rg_end)))
    }

    /// Pops the next [`PendingWindow`] or pulls a new window from `self.cursor`
    /// (skipping leading unselected runs in O(1)).
    fn pop_or_take_window(&mut self, accum_rows: usize) -> Option<PendingWindow> {
        let Columns::Open {
            pending_skips,
            pending_windows,
            ..
        } = &mut self.state
        else {
            return None;
        };
        if let Some(win) = pending_windows.pop_front() {
            return Some(win);
        }
        // Skip leading unselected runs without allocating a bitmask.
        let lead_skip = self.cursor.take_leading_skip();
        if lead_skip > 0 {
            for s in pending_skips.iter_mut() {
                *s += lead_skip;
            }
            self.orig_rg_cursor += lead_skip;
        }
        if self.cursor.is_finished() {
            return None;
        }
        let max_len = if self.output_columns == 0 {
            self.window_rows.clamp(1, PROJECTION_NONE_FILTER_WINDOW)
        } else if !self.dynamic {
            let need = self.batch_size.saturating_sub(accum_rows).max(1);
            match self.limit_remaining {
                Some(lim) => need.min(lim.max(1)),
                None => need,
            }
        } else {
            self.window_rows.max(1)
        };
        let rg_start = self.orig_rg_cursor;
        let sel = if self.leaf_page_indexes.is_empty() {
            self.cursor.take_window(max_len)
        } else {
            let indexes = &self.leaf_page_indexes;
            self.cursor.take_window_stopping_at(max_len, |gap| {
                indexes.iter().any(|oi| {
                    let first = oi.pages.partition_point(|p| p.first_row_index < gap.start);
                    oi.pages
                        .get(first)
                        .is_some_and(|p| p.first_row_index.saturating_add(p.row_count) <= gap.end)
                })
            })
        };
        debug_assert_ne!(sel.len(), 0);
        let pre_filter_sel = (!self.payload_page_trackers.is_empty()).then(|| sel.clone());
        Some(PendingWindow {
            rg_start,
            sel,
            pre_filter_sel,
            live_columns: vec![LiveColumn::Undecoded; self.active_columns],
            next_filter_pos: 0,
        })
    }

    /// Records evaluated (pre-filter) and surviving (post-filter) payload pages
    /// for `win` once filter evaluation finishes, before `OFFSET`/`LIMIT`.
    fn record_payload_pages_for_window(&mut self, win: &mut PendingWindow) {
        let Some(pre) = win.pre_filter_sel.take() else {
            return;
        };
        for tracker in &mut self.payload_page_trackers {
            tracker.record_evaluated(win.rg_start, &pre);
            tracker.record_surviving(win.rg_start, &win.sel);
        }
    }

    /// Runs active filters on `win` if any remain, without cloning
    /// [`ActiveFilters`] per window, records pre/post-filter payload page
    /// survival before `OFFSET`/`LIMIT`, and updates [`FilterOrder::Adaptive`]
    /// order at clean window boundaries.
    fn run_active_filters_on_window(&mut self, win: &mut PendingWindow) -> Result<()> {
        let Some(mut af) = self.active_filters.take() else {
            return Ok(());
        };
        let res = if win.next_filter_pos < af.eval_order.len() {
            self.evaluate_window_filters(win, &mut af)
        } else {
            Ok(())
        };
        let filters_done = win.next_filter_pos >= af.eval_order.len();
        self.active_filters = Some(af);
        res?;
        if filters_done {
            self.record_payload_pages_for_window(win);
        }
        Ok(())
    }

    /// Records one filter evaluation measurement for both [`RowGroupReport`]
    /// and intra-RG [`FilterOrder::Adaptive`] ranking.
    fn record_filter_sample(
        &mut self,
        id: usize,
        rows_in: u64,
        rows_out: u64,
        rows_evaluated: u64,
        eval_nanos: u64,
    ) {
        if let Some(m) = self.filter_metrics.get_mut(id) {
            m.rows_in = m.rows_in.saturating_add(rows_in);
            m.rows_out = m.rows_out.saturating_add(rows_out);
            m.eval_nanos = m.eval_nanos.saturating_add(eval_nanos);
        }
        if let Some(ev) = self.filter_eval_rows.get_mut(id) {
            *ev = ev.saturating_add(rows_evaluated.max(rows_in));
        }
        if let Some(stat) = self.rg_adaptive_stats.get_mut(id) {
            stat.add_window(rows_in, rows_out, rows_evaluated, eval_nanos);
        }
    }

    /// Whether no queued short-read tail is mid-way through filter evaluation,
    /// so mutating `af.eval_order` cannot skip or duplicate a filter.
    fn can_reorder_filters(&self, num_filters: usize) -> bool {
        match &self.state {
            Columns::Open {
                pending_windows, ..
            } => pending_windows
                .iter()
                .all(|w| w.next_filter_pos == 0 || w.next_filter_pos >= num_filters),
            _ => true,
        }
    }

    /// Whether `col_idx` is a `FilterOnly` column not referenced by any later
    /// active filter in `af.eval_order[cur_pos + 1..]`, making non-materializing
    /// fast paths (`eval_nulls` and dictionary key evaluation) sound.
    fn is_exclusive_filter_only(&self, col_idx: usize, af: &ActiveFilters, cur_pos: usize) -> bool {
        if self.columns[col_idx].role != ColumnRole::FilterOnly {
            return false;
        }
        for &later_idx in &af.eval_order[cur_pos + 1..] {
            let later_cf = &af.compiled.filters()[later_idx];
            if af.skip_filter[later_cf.id()] {
                continue;
            }
            match &af.bindings[later_cf.id()] {
                FilterBinding::Single { col_idx: c, .. } if *c == col_idx => return false,
                FilterBinding::Batch { col_indices, .. } if col_indices.contains(&col_idx) => {
                    return false;
                }
                _ => {}
            }
        }
        true
    }

    /// Lazily opens `readers[c]` if it is not yet open, dropping staged chunk
    /// buffers once no remaining unopened column needs them.
    fn ensure_column_open(&mut self, c: usize) -> Result<()> {
        let needs_open = matches!(
            &self.state,
            Columns::Open { readers, .. } if readers[c].is_none()
        );
        if !needs_open {
            return Ok(());
        }
        let reader = match &self.state {
            Columns::Open {
                staged_chunks,
                budget,
                ..
            } => self.make_reader(&self.columns[c], staged_chunks, budget)?,
            _ => {
                return Err(ParquetError::General(
                    "The row group decoder has no open columns".to_string(),
                ));
            }
        };
        if let Columns::Open {
            readers,
            staged_chunks,
            ..
        } = &mut self.state
        {
            readers[c] = Some(reader);
            for leaf in &self.columns[c].leaves {
                let still_needed = self
                    .columns
                    .iter()
                    .take(self.active_columns)
                    .enumerate()
                    .any(|(other, col)| {
                        readers[other].is_none() && col.leaves.iter().any(|l| l.leaf == leaf.leaf)
                    });
                if !still_needed {
                    staged_chunks.remove(&leaf.leaf);
                }
            }
        }
        Ok(())
    }

    /// Ensures `readers[c]` is open and flushes any deferred `pending_skips[c]`.
    fn open_and_flush_column(&mut self, c: usize) -> Result<()> {
        self.ensure_column_open(c)?;
        let Columns::Open {
            readers,
            pending_skips,
            ..
        } = &mut self.state
        else {
            return Err(ParquetError::General(
                "The row group decoder has no open columns".to_string(),
            ));
        };
        let skip = pending_skips[c];
        if skip > 0 {
            let reader = readers[c].as_mut().expect("column opened above");
            let skipped = reader.skip(skip)?;
            if skipped != skip {
                return Err(chunk_ended(&self.columns[c], self.row_group));
            }
            pending_skips[c] = 0;
        }
        Ok(())
    }

    /// Mutable access to an already-open flat column chunk decoder.
    fn flat_reader_mut(&mut self, c: usize) -> Result<&mut FlatLeafDecoder> {
        let Columns::Open { readers, .. } = &mut self.state else {
            return Err(ParquetError::General(
                "The row group decoder has no open columns".to_string(),
            ));
        };
        match readers[c].as_mut() {
            Some(ColumnDecoder::Flat(r)) => Ok(r),
            _ => Err(ParquetError::General(
                "Expected open flat column decoder".to_string(),
            )),
        }
    }

    /// Splits `win` at `keep` (`0 < keep < win.sel.len()`), queuing the tail on
    /// `pending_windows`.
    fn split_open_window(&mut self, win: &mut PendingWindow, keep: usize) {
        if let Columns::Open {
            pending_windows, ..
        } = &mut self.state
        {
            split_window(win, keep, pending_windows);
        }
    }

    /// Bounds a filtered window to the last survivor needed for OFFSET and
    /// LIMIT, before any payload fetch or decode. Keep the tail queued so a
    /// payload short read can split the retained prefix in the normal order.
    fn truncate_terminal_payload_window(&mut self, win: &mut PendingWindow) {
        let Some(limit) = self.limit_remaining.filter(|&limit| limit != 0) else {
            return;
        };
        let needed = self.offset_remaining.saturating_add(limit);
        if needed >= win.sel.selected_count() {
            return;
        }
        let prefix = win
            .sel
            .as_mask_slice()
            .map_or(needed, |mask| mask.prefix_for_selected(needed));
        self.split_open_window(win, prefix);
    }

    /// Evaluates a compiled single-column predicate (static or dynamic snapshot)
    /// on `win`, using the nulls-only and dictionary pre-evaluation fast paths
    /// whenever eligible and falling back to row-level decoding otherwise.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing Column and DynamicColumn evaluation logic"
    )]
    fn eval_compiled_column_filter(
        &mut self,
        win: &mut PendingWindow,
        af: &ActiveFilters,
        filter_id: usize,
        allow_dictionary_cache: bool,
        col_idx: usize,
        struct_path: &[usize],
        compiled: &CompiledColumnPredicate,
    ) -> Result<()> {
        match &compiled.predicate {
            TypedPredicate::AlwaysTrue => {
                let rows_in = win.sel.selected_count() as u64;
                let rows_eval = win.sel.len() as u64;
                self.record_filter_sample(filter_id, rows_in, rows_in, rows_eval, 0);
                return Ok(());
            }
            TypedPredicate::IsNotNull if compiled.null_allowed => {
                let rows_in = win.sel.selected_count() as u64;
                let rows_eval = win.sel.len() as u64;
                self.record_filter_sample(filter_id, rows_in, rows_in, rows_eval, 0);
                return Ok(());
            }
            TypedPredicate::AlwaysFalse => {
                let rows_in = win.sel.selected_count() as u64;
                let rows_eval = win.sel.len() as u64;
                win.sel.and_mask(&BooleanBuffer::new_unset(win.sel.len()));
                self.record_filter_sample(filter_id, rows_in, 0, rows_eval, 0);
                return Ok(());
            }
            _ => {}
        }

        let flat_undecoded = struct_path.is_empty()
            && win.live_columns[col_idx].is_undecoded()
            && self.columns[col_idx].nested.is_none();

        if flat_undecoded {
            let is_null_only = matches!(
                compiled.predicate,
                TypedPredicate::IsNull | TypedPredicate::IsNotNull
            );
            let exclusive_filter_only =
                self.is_exclusive_filter_only(col_idx, af, win.next_filter_pos);

            // Nulls-only fast path for flat exclusive FilterOnly IsNull/IsNotNull.
            if is_null_only && exclusive_filter_only {
                let keep_nulls = matches!(compiled.predicate, TypedPredicate::IsNull);
                self.open_and_flush_column(col_idx)?;
                let want = win.sel.len();
                let start = Instant::now();
                let mask = self
                    .flat_reader_mut(col_idx)?
                    .eval_nulls(want, keep_nulls)?;
                if mask.is_empty() {
                    return Err(chunk_ended(&self.columns[col_idx], self.row_group));
                }
                if mask.len() < want {
                    self.split_open_window(win, mask.len());
                }
                let rows_in = win.sel.selected_count() as u64;
                let rows_eval = win.sel.len() as u64;
                win.live_columns[col_idx] = LiveColumn::Consumed;
                win.sel.and_mask(&mask);
                let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                let rows_out = win.sel.selected_count() as u64;
                self.record_filter_sample(filter_id, rows_in, rows_out, rows_eval, elapsed);
                return Ok(());
            }

            // Dictionary pre-evaluation & whole-page skip fast path.
            if allow_dictionary_cache && self.dictionary_pruning && !is_null_only {
                let mode = if exclusive_filter_only {
                    DictEvalMode::FilterOnly
                } else {
                    DictEvalMode::SkipOnly
                };
                self.open_and_flush_column(col_idx)?;
                let want = win.sel.len();
                let active_rows = win.sel.selected_count();
                let key = DictFilterKey {
                    filter_id,
                    target_type: self.columns[col_idx].data_type.clone(),
                };
                let dict_budget = self.dict_filter_budget;
                let start = Instant::now();
                let outcome = self.flat_reader_mut(col_idx)?.eval_dict_filter(
                    want,
                    mode,
                    &key,
                    compiled.null_allowed,
                    active_rows,
                    dict_budget,
                    &mut |dict_arr| eval_column_predicate(dict_arr.as_ref(), None, compiled),
                )?;
                match outcome {
                    DictFilterOutcome::Evaluated(mask) => {
                        if mask.len() < want {
                            self.split_open_window(win, mask.len());
                        }
                        let rows_in = win.sel.selected_count() as u64;
                        let rows_eval = win.sel.len() as u64;
                        win.live_columns[col_idx] = LiveColumn::Consumed;
                        win.sel.and_mask(&mask);
                        let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                        let rows_out = win.sel.selected_count() as u64;
                        self.record_filter_sample(filter_id, rows_in, rows_out, rows_eval, elapsed);
                        return Ok(());
                    }
                    DictFilterOutcome::EvaluatedWithArray { array, mask } => {
                        if mask.len() < want {
                            self.split_open_window(win, mask.len());
                        }
                        let rows_in = win.sel.selected_count() as u64;
                        let rows_eval = win.sel.len() as u64;
                        win.live_columns[col_idx] = LiveColumn::Materialized(array);
                        win.sel.and_mask(&mask);
                        let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                        let rows_out = win.sel.selected_count() as u64;
                        self.record_filter_sample(filter_id, rows_in, rows_out, rows_eval, elapsed);
                        return Ok(());
                    }
                    DictFilterOutcome::Fallback => {}
                }
            }
        }

        self.ensure_columns_decoded(win, &[col_idx])?;
        if win.sel.is_empty() {
            return Ok(());
        }
        let rows_in = win.sel.selected_count() as u64;
        let rows_eval = win.sel.len() as u64;
        let start = Instant::now();
        let arr = win.live_columns[col_idx]
            .as_array()
            .expect("filter column decoded");
        let (leaf_arr, ancestor_nulls) = if struct_path.is_empty() {
            (Arc::clone(arr), None)
        } else {
            extract_struct_leaf_and_nulls(arr, struct_path)?
        };
        let mask = eval_column_predicate(leaf_arr.as_ref(), ancestor_nulls.as_ref(), compiled)?;
        win.sel.and_mask(&mask);
        let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let rows_out = win.sel.selected_count() as u64;
        self.record_filter_sample(filter_id, rows_in, rows_out, rows_eval, elapsed);
        Ok(())
    }

    /// Evaluates active filters on `win` starting at `win.next_filter_pos`,
    /// preserving `FilterOrder::Fixed` registration order, snapshotting
    /// `DynamicColumnFilter` at window start, sharing decoded columns in
    /// `win.live_columns`, measuring evaluation time excluding column decode
    /// and initialization overhead, and periodically reordering under
    /// `FilterOrder::Adaptive`.
    fn evaluate_window_filters(
        &mut self,
        win: &mut PendingWindow,
        af: &mut ActiveFilters,
    ) -> Result<()> {
        let num_filters = af.eval_order.len();
        let mut dynamic_gen_changed = false;

        // Before running window filters from scratch, check if any
        // DynamicColumnFilter generation advanced since setup or the prior
        // window (e.g. during chunk I/O or after hand-off) so stale prior
        // stats are invalidated before selecting window 0's execution order.
        if win.next_filter_pos == 0 {
            let mut pre_bumped = false;
            for cf in af.compiled.filters() {
                if let CompiledFilter::DynamicColumn { id, source, .. } = cf {
                    let generation = source.generation();
                    if let Some(prev) = self.dynamic_generations[*id]
                        && prev != generation
                    {
                        pre_bumped = true;
                        dynamic_gen_changed = true;
                        self.rg_adaptive_stats[*id] = FilterFeedback::default();
                        if let Some(prior) = af.prior_feedback.get_mut(*id) {
                            *prior = FilterFeedback::default();
                        }
                    }
                    self.dynamic_generations[*id] = Some(generation);
                }
            }
            if pre_bumped
                && af.compiled.order() == FilterOrder::Adaptive
                && num_filters > 1
                && self.can_reorder_filters(num_filters)
            {
                let effective: Vec<FilterFeedback> = (0..num_filters)
                    .map(|i| {
                        if self.rg_adaptive_stats[i].has_min_samples() {
                            self.rg_adaptive_stats[i]
                        } else {
                            af.prior_feedback.get(i).copied().unwrap_or_default()
                        }
                    })
                    .collect();
                af.eval_order = rank_adaptive_filters(&af.cold_keys, &effective);
            }
        }

        while win.next_filter_pos < num_filters {
            if win.sel.is_empty() {
                win.next_filter_pos = num_filters;
                break;
            }
            let filter_idx = af.eval_order[win.next_filter_pos];
            let cf = &af.compiled.filters()[filter_idx];
            if af.skip_filter[cf.id()] {
                win.next_filter_pos += 1;
                continue;
            }
            match cf {
                CompiledFilter::Column { id, compiled } => {
                    let FilterBinding::Single {
                        col_idx,
                        struct_path,
                    } = &af.bindings[*id]
                    else {
                        return Err(ParquetError::General(
                            "Column filter binding mismatch".to_string(),
                        ));
                    };
                    self.eval_compiled_column_filter(
                        win,
                        af,
                        *id,
                        true,
                        *col_idx,
                        struct_path,
                        compiled,
                    )?;
                    if win.sel.is_empty() {
                        win.next_filter_pos = num_filters;
                        break;
                    }
                }
                CompiledFilter::DynamicColumn { id, source, .. } => {
                    let generation = source.generation();
                    if let Some(prev) = self.dynamic_generations[*id]
                        && prev != generation
                    {
                        dynamic_gen_changed = true;
                        self.rg_adaptive_stats[*id] = FilterFeedback::default();
                        if let Some(prior) = af.prior_feedback.get_mut(*id) {
                            *prior = FilterFeedback::default();
                        }
                    }
                    self.dynamic_generations[*id] = Some(generation);

                    // Snapshot at THIS window (never cache None across the RG).
                    let snap = source.current();
                    if let Some(pred) = snap {
                        let FilterBinding::Single {
                            col_idx,
                            struct_path,
                        } = &af.bindings[*id]
                        else {
                            return Err(ParquetError::General(
                                "DynamicColumn filter binding mismatch".to_string(),
                            ));
                        };
                        if let Some(compiled) = cf.compile_dynamic_snapshot(Some(&pred))? {
                            // Generation and predicate reads are not an atomic
                            // snapshot, so no dictionary mask can be reused.
                            self.eval_compiled_column_filter(
                                win,
                                af,
                                *id,
                                false,
                                *col_idx,
                                struct_path,
                                &compiled,
                            )?;
                            if win.sel.is_empty() {
                                win.next_filter_pos = num_filters;
                                break;
                            }
                        } else {
                            let rows_in = win.sel.selected_count() as u64;
                            self.record_filter_sample(*id, rows_in, rows_in, rows_in, 0);
                        }
                    } else {
                        let rows_in = win.sel.selected_count() as u64;
                        self.record_filter_sample(*id, rows_in, rows_in, rows_in, 0);
                    }
                }
                CompiledFilter::ColumnEval { id, evaluator, .. } => {
                    let FilterBinding::Single {
                        col_idx,
                        struct_path,
                    } = &af.bindings[*id]
                    else {
                        return Err(ParquetError::General(
                            "ColumnEval filter binding mismatch".to_string(),
                        ));
                    };
                    let mut dict_done = false;
                    // Dictionary pre-evaluation for ArrayEvaluator: runs once on
                    // the dictionary page instead of per row/window. Skip Arrow
                    // Dictionary(K, V) targets because an ArrayEvaluator may
                    // downcast directly to DictionaryArray<K>.
                    if self.dictionary_pruning
                        && struct_path.is_empty()
                        && win.live_columns[*col_idx].is_undecoded()
                        && self.columns[*col_idx].nested.is_none()
                        && !matches!(self.columns[*col_idx].data_type, DataType::Dictionary(_, _))
                    {
                        let mode =
                            if self.is_exclusive_filter_only(*col_idx, af, win.next_filter_pos) {
                                DictEvalMode::FilterOnly
                            } else {
                                DictEvalMode::MaterializeOutput
                            };
                        self.open_and_flush_column(*col_idx)?;
                        let want = win.sel.len();
                        let active_rows = win.sel.selected_count();
                        let key = DictFilterKey {
                            filter_id: *id,
                            target_type: self.columns[*col_idx].data_type.clone(),
                        };
                        let dict_budget = self.dict_filter_budget;
                        let null_matches = evaluator.null_matches();
                        let start = Instant::now();
                        let outcome = self.flat_reader_mut(*col_idx)?.eval_dict_filter(
                            want,
                            mode,
                            &key,
                            null_matches,
                            active_rows,
                            dict_budget,
                            &mut |dict_arr| {
                                eval_array_evaluator(dict_arr, None, evaluator.as_ref())
                            },
                        )?;
                        match outcome {
                            DictFilterOutcome::Evaluated(mask) => {
                                if mask.len() < want {
                                    self.split_open_window(win, mask.len());
                                }
                                let rows_in = win.sel.selected_count() as u64;
                                win.live_columns[*col_idx] = LiveColumn::Consumed;
                                win.sel.and_mask(&mask);
                                let elapsed =
                                    start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                                let rows_out = win.sel.selected_count() as u64;
                                self.record_filter_sample(*id, rows_in, rows_out, rows_in, elapsed);
                                dict_done = true;
                            }
                            DictFilterOutcome::EvaluatedWithArray { array, mask } => {
                                if mask.len() < want {
                                    self.split_open_window(win, mask.len());
                                }
                                let rows_in = win.sel.selected_count() as u64;
                                win.live_columns[*col_idx] = LiveColumn::Materialized(array);
                                win.sel.and_mask(&mask);
                                let elapsed =
                                    start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                                let rows_out = win.sel.selected_count() as u64;
                                self.record_filter_sample(*id, rows_in, rows_out, rows_in, elapsed);
                                dict_done = true;
                            }
                            DictFilterOutcome::Fallback => {}
                        }
                    }

                    if !dict_done {
                        self.ensure_columns_decoded(win, &[*col_idx])?;
                        if win.sel.is_empty() {
                            win.next_filter_pos = num_filters;
                            break;
                        }
                        let rows_in = win.sel.selected_count() as u64;
                        let start = Instant::now();
                        let arr = win.live_columns[*col_idx]
                            .as_array()
                            .expect("ColumnEval column decoded");
                        let (leaf_arr, ancestor_nulls) = if struct_path.is_empty() {
                            (Arc::clone(arr), None)
                        } else {
                            extract_struct_leaf_and_nulls(arr, struct_path)?
                        };
                        if win.sel.is_all() {
                            let mask = eval_array_evaluator(
                                &leaf_arr,
                                ancestor_nulls.as_ref(),
                                evaluator.as_ref(),
                            )?;
                            win.sel.and_mask(&mask);
                        } else {
                            let compact_leaf = compact_array(&leaf_arr, &win.sel)?;
                            let compact_ancestor = ancestor_nulls
                                .as_ref()
                                .and_then(|n| compact_null_buffer(n, &win.sel));
                            let rel_mask = eval_array_evaluator(
                                &compact_leaf,
                                compact_ancestor.as_ref(),
                                evaluator.as_ref(),
                            )?;
                            win.sel.and_relative(&rel_mask);
                        }
                        let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                        let rows_out = win.sel.selected_count() as u64;
                        self.record_filter_sample(*id, rows_in, rows_out, rows_in, elapsed);
                    }
                    if win.sel.is_empty() {
                        win.next_filter_pos = num_filters;
                        break;
                    }
                }
                CompiledFilter::Batch { id, evaluator, .. } => {
                    let FilterBinding::Batch {
                        schema,
                        col_indices,
                    } = &af.bindings[*id]
                    else {
                        return Err(ParquetError::General(
                            "Batch filter binding mismatch".to_string(),
                        ));
                    };
                    self.ensure_columns_decoded(win, col_indices)?;
                    if win.sel.is_empty() {
                        win.next_filter_pos = num_filters;
                        break;
                    }
                    let rows_in = win.sel.selected_count() as u64;
                    let start = Instant::now();
                    let batch = if col_indices.is_empty() {
                        let rows = win.sel.selected_count();
                        let opts = RecordBatchOptions::new().with_row_count(Some(rows));
                        RecordBatch::try_new_with_options(Arc::clone(schema), Vec::new(), &opts)
                            .map_err(arrow_error)?
                    } else if win.sel.is_all() {
                        let cols: Vec<ArrayRef> = col_indices
                            .iter()
                            .map(|&c| Arc::clone(win.live_columns[c].as_array().unwrap()))
                            .collect();
                        RecordBatch::try_new(Arc::clone(schema), cols).map_err(arrow_error)?
                    } else {
                        let mut cols = Vec::with_capacity(col_indices.len());
                        for &c in col_indices {
                            let arr = win.live_columns[c].as_array().unwrap();
                            cols.push(compact_array(arr, &win.sel)?);
                        }
                        RecordBatch::try_new(Arc::clone(schema), cols).map_err(arrow_error)?
                    };
                    let mask = eval_batch_evaluator(&batch, evaluator.as_ref())?;
                    if win.sel.is_all() {
                        win.sel.and_mask(&mask);
                    } else {
                        win.sel.and_relative(&mask);
                    }
                    let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                    let rows_out = win.sel.selected_count() as u64;
                    self.record_filter_sample(*id, rows_in, rows_out, rows_in, elapsed);
                }
            }
            win.next_filter_pos += 1;
        }

        self.windows_evaluated = self.windows_evaluated.saturating_add(1);
        if af.compiled.order() == FilterOrder::Adaptive
            && num_filters > 1
            && self.can_reorder_filters(num_filters)
            && (dynamic_gen_changed
                || self.windows_evaluated <= 2
                || self.windows_evaluated.is_multiple_of(4))
        {
            let effective: Vec<FilterFeedback> = (0..num_filters)
                .map(|i| {
                    if self.rg_adaptive_stats[i].has_min_samples() {
                        self.rg_adaptive_stats[i]
                    } else {
                        af.prior_feedback.get(i).copied().unwrap_or_default()
                    }
                })
                .collect();
            af.eval_order = rank_adaptive_filters(&af.cold_keys, &effective);
        }

        Ok(())
    }

    /// Ensures every column index in `needed` is decoded into
    /// `win.live_columns` aligned to `win.sel.len()`, flushing `pending_skips`,
    /// respecting nested `BatchBudget`, and splitting any short-read tails
    /// into `pending_windows`.
    fn ensure_columns_decoded(&mut self, win: &mut PendingWindow, needed: &[usize]) -> Result<()> {
        let mut to_decode = Vec::new();
        for &c in needed {
            debug_assert!(
                !matches!(win.live_columns[c], LiveColumn::Consumed),
                "ensure_columns_decoded called on consumed column {c}"
            );
            if win.live_columns[c].is_undecoded() && !to_decode.contains(&c) {
                to_decode.push(c);
            }
        }
        if to_decode.is_empty() {
            return Ok(());
        }

        // 0. Lazily open any column in `to_decode` whose decoder is not yet open.
        for &c in &to_decode {
            self.ensure_column_open(c)?;
        }

        let Columns::Open {
            readers,
            pending_skips,
            pending_windows,
            ..
        } = &mut self.state
        else {
            return Err(ParquetError::General(
                "The row group decoder has no open columns".to_string(),
            ));
        };

        // 1. Flush deferred skips for columns about to be read.
        for &c in &to_decode {
            let skip = pending_skips[c];
            if skip > 0 {
                let reader = readers[c].as_mut().expect("column opened above");
                let skipped = reader.skip(skip)?;
                if skipped != skip {
                    return Err(chunk_ended(&self.columns[c], self.row_group));
                }
                pending_skips[c] = 0;
            }
        }

        // 2. Plan nested batch budget across all nested columns in `to_decode`.
        {
            let mut nested: Vec<&mut NestedDecoder> = readers
                .iter_mut()
                .enumerate()
                .filter_map(|(idx, reader)| match reader.as_mut() {
                    Some(ColumnDecoder::Nested(r)) if to_decode.contains(&idx) => Some(r),
                    _ => None,
                })
                .collect();
            if !nested.is_empty() {
                let (row, group) = (self.orig_rg_cursor, self.row_group);
                let name = || format!("Row {row} of row group {group}");
                let planned = plan_rows(&mut nested, win.sel.len(), &name)?;
                if planned < win.sel.len() {
                    split_window(win, planned, pending_windows);
                }
            }
        }

        // 3. Read each column in `to_decode`, splitting on any short read.
        for &c in &to_decode {
            let want = win.sel.len();
            let reader = readers[c].as_mut().expect("column opened above");
            let array = reader.read(want)?;
            if array.is_empty() {
                return Err(chunk_ended(&self.columns[c], self.row_group));
            }
            if array.len() < want {
                split_window(win, array.len(), pending_windows);
            }
            win.live_columns[c] = LiveColumn::Materialized(array);
        }

        Ok(())
    }

    /// Decodes any still-undecoded output columns (`0..self.output_columns`)
    /// after all active filters have run on `win`, using selective decoding
    /// (`read_selected`) for flat columns when `win.sel` is a partial mask.
    fn ensure_output_columns_decoded(&mut self, win: &mut PendingWindow) -> Result<()> {
        if win.sel.is_all() && self.active_filters.is_none() {
            let output_cols: Vec<usize> = (0..self.output_columns).collect();
            return self.ensure_columns_decoded(win, &output_cols);
        }

        let mut to_decode = Vec::new();
        for (c, slot) in win
            .live_columns
            .iter()
            .enumerate()
            .take(self.output_columns)
        {
            debug_assert!(
                !matches!(slot, LiveColumn::Consumed),
                "ensure_output_columns_decoded called on consumed column {c}"
            );
            if slot.is_undecoded() {
                to_decode.push(c);
            }
        }
        if to_decode.is_empty() {
            return Ok(());
        }

        for &c in &to_decode {
            self.ensure_column_open(c)?;
        }

        let Columns::Open {
            readers,
            pending_skips,
            pending_windows,
            ..
        } = &mut self.state
        else {
            return Err(ParquetError::General(
                "The row group decoder has no open columns".to_string(),
            ));
        };

        for &c in &to_decode {
            let skip = pending_skips[c];
            if skip > 0 {
                let reader = readers[c].as_mut().expect("column opened above");
                let skipped = reader.skip(skip)?;
                if skipped != skip {
                    return Err(chunk_ended(&self.columns[c], self.row_group));
                }
                pending_skips[c] = 0;
            }
        }

        {
            let mut nested: Vec<&mut NestedDecoder> = readers
                .iter_mut()
                .enumerate()
                .filter_map(|(idx, reader)| match reader.as_mut() {
                    Some(ColumnDecoder::Nested(r)) if to_decode.contains(&idx) => Some(r),
                    _ => None,
                })
                .collect();
            if !nested.is_empty() {
                let (row, group) = (self.orig_rg_cursor, self.row_group);
                let name = || format!("Row {row} of row group {group}");
                let planned = plan_rows(&mut nested, win.sel.len(), &name)?;
                if planned < win.sel.len() {
                    split_window(win, planned, pending_windows);
                }
            }
        }

        for &c in &to_decode {
            if win.sel.is_empty() {
                break;
            }
            let want = win.sel.len();
            let reader = readers[c].as_mut().expect("column opened above");
            match reader {
                ColumnDecoder::Flat(r) => {
                    let (array, consumed) = r.read_selected(&win.sel)?;
                    if consumed == 0 {
                        return Err(chunk_ended(&self.columns[c], self.row_group));
                    }
                    if consumed < want {
                        split_window(win, consumed, pending_windows);
                    }
                    debug_assert_eq!(array.len(), win.sel.selected_count());
                    win.live_columns[c] = LiveColumn::Selected(array);
                }
                ColumnDecoder::Nested(r) => {
                    let array = r.read(want)?;
                    if array.is_empty() {
                        return Err(chunk_ended(&self.columns[c], self.row_group));
                    }
                    if array.len() < want {
                        split_window(win, array.len(), pending_windows);
                    }
                    win.live_columns[c] = LiveColumn::Materialized(array);
                }
            }
        }

        Ok(())
    }

    /// Accounts `pending_skips += cur_len` for every column NOT decoded in
    /// `win`, updates `orig_rg_cursor`, `selected_ordinal`, and `rows_decoded`.
    fn skip_undecoded_and_advance(
        &mut self,
        win: &PendingWindow,
        cur_len: usize,
        survivors: usize,
    ) {
        if let Columns::Open { pending_skips, .. } = &mut self.state {
            for (c, slot) in win.live_columns.iter().enumerate() {
                if slot.is_undecoded() {
                    pending_skips[c] += cur_len;
                }
            }
        }
        let any_decoded = win.live_columns.iter().any(|s| !s.is_undecoded());
        if any_decoded {
            self.metrics.rows_decoded += cur_len as u64;
        }
        self.orig_rg_cursor += cur_len;
        self.selected_ordinal += survivors;
    }
}

/// Splits `win` at `keep` (`0 < keep < win.sel.len()`), keeping `0..keep` in
/// `win` and pushing the `keep..` tail onto the front of `pending_windows`.
fn split_window(
    win: &mut PendingWindow,
    keep: usize,
    pending_windows: &mut VecDeque<PendingWindow>,
) {
    let total = win.sel.len();
    debug_assert!(keep > 0 && keep < total);
    let tail_sel = win.sel.slice(keep, total - keep);
    let head_sel = win.sel.slice(0, keep);
    let head_selected = head_sel.selected_count();
    win.sel = head_sel;
    let tail_pre_filter_sel = win.pre_filter_sel.as_mut().map(|pre| {
        let tail_pre = pre.slice(keep, total - keep);
        *pre = pre.slice(0, keep);
        tail_pre
    });
    let mut tail_live = Vec::with_capacity(win.live_columns.len());
    for slot in &mut win.live_columns {
        match slot {
            LiveColumn::Materialized(arr) => {
                tail_live.push(LiveColumn::Materialized(arr.slice(keep, arr.len() - keep)));
                *arr = arr.slice(0, keep);
            }
            LiveColumn::Selected(arr) => {
                debug_assert_eq!(arr.len(), head_selected + tail_sel.selected_count());
                tail_live.push(LiveColumn::Selected(
                    arr.slice(head_selected, arr.len() - head_selected),
                ));
                *arr = arr.slice(0, head_selected);
            }
            LiveColumn::Undecoded => tail_live.push(LiveColumn::Undecoded),
            LiveColumn::Consumed => tail_live.push(LiveColumn::Consumed),
        }
    }
    pending_windows.push_front(PendingWindow {
        rg_start: win.rg_start + keep,
        sel: tail_sel,
        pre_filter_sel: tail_pre_filter_sel,
        live_columns: tail_live,
        next_filter_pos: win.next_filter_pos,
    });
}

/// Computes the effective row cap per output batch from `batch_size` and
/// `batch_bytes`, using footer uncompressed-size estimates across output leaves
/// when available (always returning at least 1 row).
fn compute_effective_batch_rows(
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

/// An Arrow error assembling a batch: arrays that do not fit the schema
/// (nulls in a column whose field is not nullable).
fn arrow_error(e: arrow_schema::ArrowError) -> ParquetError {
    ParquetError::General(format!("Cannot assemble a record batch: {e}"))
}

/// The error of a column chunk that ends before the rows its footer gives.
fn chunk_ended(column: &DecodeColumn, row_group: usize) -> ParquetError {
    ParquetError::General(format!(
        "The column chunk of {} in row group {row_group} ends before its rows",
        column.name()
    ))
}

/// Yields the row group's batches, in row order. After an error it yields
/// nothing more.
impl Iterator for RowGroupDecoder {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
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
        let result = opened.and_then(|()| self.next_batch());
        self.drain_page_metrics();
        match result {
            Ok(Some((batch, rg_end))) => {
                let rows = batch.num_rows();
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
