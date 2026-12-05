//! Plan, column-binding, payload-tracking, and window-state types shared across
//! [`RowGroupDecoder`](super::RowGroupDecoder) submodules.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::RowGroupMetaData;
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_ir::IrColumn;
use par1_ir::schema::{DataType as IrType, Schema as IrSchema};

use super::super::adaptive::{AdaptiveFeedback, ColdFilterKey, FilterFeedback, cold_filter_keys};
use super::super::ranges::pages_for_row_range;
use super::super::{DecodeMetrics, FilterMetrics};
use crate::column::{ChunkMeta, ChunkOptions, FlatLeafDecoder, PageMetrics, SparsePage};
use crate::filter::FilterOrder;
use crate::filter::compile::{CompiledFilter, CompiledFilters};
use crate::metadata::validate::ValidatedOffsetIndex;
use crate::nested::{BatchBudget, NestedDecoder, NestedField};
use crate::selection::{RowSelection, WindowSelection};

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
/// native column type, and for a nested field how its leaves are assembled.
/// Shared by [`FileDecoder`](crate::FileDecoder) and its [`RowGroupDecoder`]s.
#[derive(Debug)]
pub(crate) struct DecodeColumn {
    /// The leaves, in schema order: one for a flat column, those of `nested`
    /// for a nested field.
    pub(crate) leaves: Vec<DecodeLeaf>,
    /// The type of the field in the projected/filter schema.
    pub(crate) ir_type: IrType,
    pub(crate) share_for_callbacks: bool,
    /// The tree of a nested field; `None` for a flat column.
    pub(crate) nested: Option<Arc<NestedField>>,
    /// Whether this column is filter-only, filter-and-output, or output-only.
    pub(crate) role: ColumnRole,
}

impl DecodeColumn {
    /// The flat column of the leaf `leaf`, of the schema's column `descriptor`,
    /// read as `data_type`, with role [`ColumnRole::OutputOnly`].
    pub(crate) fn flat(leaf: usize, descriptor: Arc<ColumnDescriptor>, ir_type: IrType) -> Self {
        Self {
            leaves: vec![DecodeLeaf { leaf, descriptor }],
            ir_type,
            share_for_callbacks: false,
            nested: None,
            role: ColumnRole::OutputOnly,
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

/// Pre-resolved column index binding for one [`CompiledFilter`].
#[derive(Debug, Clone)]
pub(crate) enum FilterBinding {
    /// Single-column filter (`Column`, `ColumnEval`, `DynamicColumn`): reads
    /// `DecodeColumn[col_idx]` and walks `struct_path` (empty for flat leaves).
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
    pub(super) cold_keys: Vec<ColdFilterKey>,
    /// Cross-row-group feedback prior indexed by registration order (`0..n`);
    /// populated only under [`FilterOrder::Adaptive`].
    pub(super) prior_feedback: Vec<FilterFeedback>,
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
    /// The column and struct path filter `id` reads, which must be a
    /// single-column filter.
    pub(super) fn single_binding(&self, id: usize) -> Result<(usize, &[usize])> {
        match &self.bindings[id] {
            FilterBinding::Single {
                col_idx,
                struct_path,
            } => Ok((*col_idx, struct_path)),
            FilterBinding::Batch { .. } => Err(ParquetError::General(format!(
                "Filter {id} reads one column but is bound to several"
            ))),
        }
    }

    pub(in super::super) fn new(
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
pub(super) struct PayloadPageTracker {
    oi: ValidatedOffsetIndex,
    pub(super) nested_min_page_rows: Option<usize>,
    highest_evaluated: Option<usize>,
    pub(super) evaluated_pages: usize,
    highest_touched: Option<usize>,
    pub(super) touched_pages: usize,
}

impl PayloadPageTracker {
    pub(super) fn new(oi: ValidatedOffsetIndex, nested_output: bool) -> Self {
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

    pub(super) fn nested_page_fits(&self, gap: &Range<usize>) -> bool {
        if self.nested_min_page_rows.is_none_or(|min| gap.len() < min) {
            return false;
        }
        self.oi.has_page_within(gap)
    }

    pub(super) fn reset(&mut self) {
        self.highest_evaluated = None;
        self.evaluated_pages = 0;
        self.highest_touched = None;
        self.touched_pages = 0;
    }

    pub(super) fn record_evaluated(&mut self, rg_start: usize, pre_filter_sel: &WindowSelection) {
        record_pages_in_window(
            &self.oi,
            rg_start,
            pre_filter_sel,
            &mut self.highest_evaluated,
            &mut self.evaluated_pages,
        );
    }

    pub(super) fn record_surviving(&mut self, rg_start: usize, post_filter_sel: &WindowSelection) {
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
            Self::Flat(r) => r.skip(n),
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
#[derive(Debug)]
pub(super) enum LiveColumn {
    /// `readers[c]` + `pending_skips[c]` is still positioned at `sel` start.
    Undecoded,
    /// `readers[c]` has decoded past `sel` end and holds the array of length `sel.len()`.
    Materialized(IrColumn),
    /// `readers[c]` has selectively decoded past `sel` end and holds only the
    /// `sel.selected_count()` selected rows of `sel`.
    Selected(IrColumn),
    /// `readers[c]` has consumed `sel` via a non-materializing filter fast path
    /// (`eval_nulls` or dictionary key evaluation / 0-match skip); no array was
    /// materialized and `pending_skips[c]` must not be incremented for `sel`.
    Consumed,
}

impl LiveColumn {
    #[inline]
    pub(super) fn is_undecoded(&self) -> bool {
        matches!(self, Self::Undecoded)
    }
}

/// Tail of a window split by a column short read or nested batch budget.
///
/// Invariant: for every column `c`, either `live_columns[c]` is
/// [`LiveColumn::Materialized`] with `arr.len() == sel.len()`,
/// [`LiveColumn::Selected`] with `arr.len() == sel.selected_count()`, or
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
    pub(super) pre_filter_sel: Option<WindowSelection>,
    pub(super) live_columns: Vec<LiveColumn>,
    /// Position in `ActiveFilters::eval_order` to resume from (`usize::MAX` or
    /// `eval_order.len()` when all filters have already run on `sel`).
    pub(crate) next_filter_pos: usize,
    /// Whether any non-consuming dictionary peek evaluated this window.
    pub(super) peeked: bool,
    /// Columns whose own filter peeked their dictionary keys instead of
    /// decoding every row of the window. Their selective read keeps view
    /// buffers shared, as the dense read it replaces would have.
    pub(super) shared_view_columns: Vec<usize>,
}

/// What a [`RowGroupDecoder`] holds of its columns.
#[derive(Debug)]
pub(super) enum Columns {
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
    pub(crate) schema: Arc<IrSchema>,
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
