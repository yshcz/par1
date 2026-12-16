//! Plan, column-binding, payload-tracking, and window-state types shared across
//! [`RowGroupDecoder`](super::RowGroupDecoder) submodules.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::RowGroupMetaData;
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};
use par1_ir::IrColumn;
use par1_ir::schema::{IrSchema, IrType};

use super::super::adaptive::{AdaptiveFeedback, ColdFilterKey, FilterFeedback, cold_filter_keys};
use super::super::ranges::pages_for_row_range;
use super::super::{DecodeMetrics, FilterMetrics};
use crate::filter::FilterOrder;
use crate::filter::compile::{FilterPlan, FilterProg};
use crate::flat::FlatLeafDecoder;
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

    #[inline]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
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
/// Shared by [`FileDecoder`](crate::FileDecoder) and its [`RowGroupDecoder`]s.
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

/// Ordered chain of filters active on one [`RowGroupDecoder`].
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
    /// Snapshot of each [`FilterProg::Dynamic`]'s generation taken when
    /// `prior_feedback` was captured, so any later generation bump (including
    /// during chunk I/O or after hand-off) invalidates stale prior statistics
    /// before window 0 runs.
    pub(crate) initial_dynamic_generations: Vec<Option<u64>>,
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

    pub(in super::super) fn new(
        plan: Arc<FilterPlan>,
        skip_filter: Vec<bool>,
        bindings: Arc<[FilterBinding]>,
        rg_meta: &RowGroupMetaData,
        schema_descr: &SchemaDescriptor,
        adaptive: &AdaptiveFeedback,
    ) -> Self {
        let n = plan.filters().len();
        let initial_dynamic_generations: Vec<Option<u64>> = plan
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
            plan,
            skip_filter,
            bindings,
            cold_keys,
            prior_feedback,
            initial_dynamic_generations,
            run_order,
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
    highest_evaluated: Option<usize>,
    pub(super) evaluated_pages: usize,
    highest_touched: Option<usize>,
    pub(super) touched_pages: usize,
}

impl PayloadPageTracker {
    pub(super) fn new(oi: ValidatedOffsetIndex) -> Self {
        Self {
            oi,
            highest_evaluated: None,
            evaluated_pages: 0,
            highest_touched: None,
            touched_pages: 0,
        }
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
        /// Pages omitted by sparse planning before reaching this chunk.
        skipped_pages: u64,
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

/// Outcome of running filters on one incremental `FilterFirst` window.
#[derive(Debug)]
pub(crate) enum WindowFilterStep {
    /// Zero surviving rows (or all survivors consumed by global `offset`);
    /// zero payload I/O needed.
    Eliminated,
    /// `Projection::None`: `rows` survivors accounted with zero payload I/O.
    ProjectionNone { rows: usize, rg_end: usize },
    /// Surviving rows require output-only payload leaves covering `row_range`.
    NeedsPayload { row_range: Range<usize> },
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
            Some(pos) => crate::gather::gather_u16_indices(&col, ty, &pos),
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
    /// Position in [`FilterChain::run_order`] to resume from (`usize::MAX` or
    /// `run_order.len()` when all filters have already run on `sel`).
    pub(crate) next_filter_pos: usize,
    /// Whether any non-consuming dictionary peek evaluated this window.
    pub(super) peeked: bool,
    /// Columns whose own filter peeked their dictionary keys instead of
    /// decoding every row of the window. Their selective read keeps view
    /// buffers shared, as the dense read it replaces would have.
    pub(super) shared_view_columns: Vec<usize>,
}

/// Active column cursors, lazily-staged leaf chunks, nested batch budget, and
/// queued short-read windows inside [`RowGroupStage::Open`].
#[derive(Debug)]
pub(super) struct OpenRowGroup {
    pub(super) columns: Vec<ColumnCursor>,
    pub(super) staged_chunks: HashMap<usize, LeafChunk>,
    pub(super) budget: BatchBudget,
    pub(super) pending_windows: VecDeque<RowWindow>,
}

/// Lifecycle stage of a [`RowGroupDecoder`]'s column chunks and decoders.
#[derive(Debug)]
pub(super) enum RowGroupStage {
    /// Compressed leaf chunks keyed by Parquet leaf index, before the first
    /// batch: column decoders are initialized lazily on the first batch.
    Staged(HashMap<usize, LeafChunk>),
    /// Open decoders for active columns (`0..active_columns`) with deferred
    /// skip counts, staged chunks for lazily-opened columns, and any
    /// short-read pending windows.
    Open(OpenRowGroup),
    /// Decoding finished or pre-resolved into `ready_batches`.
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
}

/// Initialization arguments for [`RowGroupDecoder::new`] and
/// [`RowGroupDecoder::new_incremental`].
pub(crate) struct RowGroupInit {
    pub(crate) row_group: usize,
    pub(crate) selection: RowSelection,
    pub(crate) schema: Arc<IrSchema>,
    pub(crate) columns: Arc<[BoundColumn]>,
    pub(crate) output_columns: usize,
    pub(crate) chunks: HashMap<usize, LeafChunk>,
    pub(crate) batch_size: usize,
    pub(crate) batch_bytes: usize,
    pub(crate) window_rows: usize,
    pub(crate) options: ChunkOptions,
    pub(crate) filter_chain: Option<FilterChain>,
    pub(crate) offset_remaining: usize,
    pub(crate) limit_remaining: Option<usize>,
    /// Validated `OffsetIndex`es of active indexed leaves so window extraction
    /// stops before any skipped run that omits a sparse page.
    pub(crate) leaf_page_indexes: Vec<ValidatedOffsetIndex>,
    /// Validated `OffsetIndex`es of payload (output-only, or output) leaves
    /// used to measure [`RowGroupReport::pages_survival_ratio`].
    pub(crate) payload_page_indexes: Vec<(usize, ValidatedOffsetIndex)>,
    /// Whether dictionary-page filter pre-evaluation and whole-page skipping
    /// are enabled (`PruningOptions::dictionary_pages`).
    pub(crate) dictionary_pruning: bool,
    /// Memory budget (bytes) for dictionary-page filter pre-evaluation.
    pub(crate) dict_filter_budget: usize,
}
