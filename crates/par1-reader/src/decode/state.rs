//! Core decode state ([`DecodeState`]), column bindings, metrics, payload page
//! trackers, residency proof ([`Resident`]), and demand protocol
//! ([`ResidencySource`], [`LeafDemand`], [`DecodeStep`]).

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_ir::schema::{IrSchema, IrType};
use par1_ir::{IrBatch, IrColumn};

use super::output::{OutputBuffer, OutputPlan};
use super::window::{RowWindow, SuspendedWindow};
use crate::file::validate::ValidatedOffsetIndex;
use crate::leaf::FlatLeafDecoder;
use crate::nested::{BatchBudget, NestedDecoder, NestedField};
use crate::page::{PageMetrics, SharedPageCache, SparsePage};
use crate::selection::{SelectionCursor, WindowSelection};
use crate::value::{ChunkDecodeInfo, ChunkOptions};

/// Window size used to evaluate `FilterOnly` columns when `Columns::None`
/// emits one coalesced 0-column batch per row group.
pub(crate) const PROJECTION_NONE_FILTER_WINDOW: usize = 8192;

/// Counters of a scan.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ScanMetrics {
    /// Row groups decoded.
    pub row_groups_read: u64,
    /// Row groups skipped without decoding any page.
    pub row_groups_pruned: u64,
    /// Pages decompressed.
    pub pages_decompressed: u64,
    /// Pages skipped without decompressing them.
    pub pages_skipped: u64,
    /// Pages eliminated by Parquet `ColumnIndex`/`OffsetIndex` page-index pruning.
    pub page_index_pages_pruned: u64,
    /// Pages retained after Parquet `ColumnIndex`/`OffsetIndex` page-index evaluation.
    pub page_index_pages_matched: u64,
    /// Rows decoded, before filters.
    pub rows_decoded: u64,
    /// Rows in the batches returned.
    pub rows_emitted: u64,
    /// Compressed bytes the reader consumed.
    pub compressed_bytes_consumed: u64,
}

impl ScanMetrics {
    /// Adds `other` to these counters.
    ///
    /// The counters saturate: row counts come from the footer, and an empty
    /// projection emits a row group's claimed rows without decoding them.
    pub(crate) fn add(&mut self, other: &Self) {
        let add = |a: &mut u64, b: u64| *a = a.saturating_add(b);
        add(&mut self.row_groups_read, other.row_groups_read);
        add(&mut self.row_groups_pruned, other.row_groups_pruned);
        add(&mut self.pages_decompressed, other.pages_decompressed);
        add(&mut self.pages_skipped, other.pages_skipped);
        add(
            &mut self.page_index_pages_pruned,
            other.page_index_pages_pruned,
        );
        add(
            &mut self.page_index_pages_matched,
            other.page_index_pages_matched,
        );
        add(&mut self.rows_decoded, other.rows_decoded);
        add(&mut self.rows_emitted, other.rows_emitted);
        add(
            &mut self.compressed_bytes_consumed,
            other.compressed_bytes_consumed,
        );
    }
}

/// Runtime counters for one filter over a row group.
///
/// Run time excludes one-time column initialization (opening the column
/// decoder, decoding its dictionary page, and reading column chunks or pages)
/// so [`FilterOrder::Adaptive`](crate::FilterOrder::Adaptive) compares
/// steady-state filter cost per row dropped.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FilterMetrics {
    /// Selected rows entering this filter before it runs.
    pub(crate) rows_in: u64,
    /// Selected rows still surviving after this filter ran.
    pub(crate) rows_out: u64,
    /// Accumulated filter execution time in nanoseconds, excluding one-time
    /// column initialization overhead.
    pub(crate) run_nanos: u64,
}

impl FilterMetrics {
    /// Rows eliminated by this filter (`rows_in.saturating_sub(rows_out)`).
    #[inline]
    pub(crate) fn rows_dropped(&self) -> u64 {
        self.rows_in.saturating_sub(self.rows_out)
    }
}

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

/// Pre-resolved column index binding for one compiled filter program.
#[derive(Debug, Clone)]
pub(crate) enum FilterBinding {
    /// Single-column physical filter (`Pred`, `Column`, `Dynamic`): reads
    /// `BoundColumn[col_idx]` and walks `struct_path` (empty for flat leaves).
    Single {
        col_idx: usize,
        struct_path: Vec<usize>,
    },
    /// Single-column virtual filter (`VirtualPred`, `VirtualDynamic`,
    /// `VirtualColumn`): references no physical [`BoundColumn`].
    Virtual,
    /// Multi-column `ScanFilter::Batch`: assembles a native batch with physical
    /// `col_indices` followed by any virtual columns stored on `CompiledFilter::Batch`.
    Batch {
        schema: Arc<IrSchema>,
        col_indices: Vec<usize>,
    },
}

/// Remaining global offset and row limit threaded explicitly through row-group
/// decoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RowBudget {
    pub(crate) offset: usize,
    pub(crate) limit: Option<usize>,
}

/// Counters owned by one [`RowGroupDecoder`](super::RowGroupDecoder).
#[derive(Debug, Default)]
pub(super) struct RowGroupMetrics {
    /// Total rows emitted across this row group (used to distinguish 0-row
    /// filtered row groups).
    pub(super) total_emitted_ever: usize,
    /// Total post-filter surviving rows seen across this row group (used to
    /// distinguish `FilteredOut` from `OffsetSkipped` and as fallback numerator
    /// for `pages_survival_ratio`).
    pub(super) total_survivors: usize,
    /// Post-filter survivors consumed by global `offset` (restored if an
    /// unemitted row group is cancelled before returning a batch).
    pub(super) offset_consumed: usize,
    pub(super) decode: ScanMetrics,
}

impl RowGroupMetrics {
    pub(super) fn record_emitted(&mut self, rows: usize) {
        self.total_emitted_ever += rows;
        self.decode.rows_emitted += rows as u64;
    }
}

/// Tracks distinct candidate and surviving payload pages (both counts and
/// compressed bytes for adaptive fetch-policy decisions), recorded per window
/// right after filter evaluation (before `OFFSET`/`LIMIT`).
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
    for ord in oi.pages_for_row_range(row_range) {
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
pub(crate) enum ColumnDecoder {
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

/// Per-column decoder handle and deferred skip count inside [`RowGroupDecodeState`].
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
pub(crate) struct ChunkInput {
    pub(crate) bytes: ChunkBytes,
    pub(crate) meta: ChunkDecodeInfo,
    /// The footer's `total_uncompressed_size` of the chunk, for estimates.
    pub(crate) uncompressed_size: u64,
}

/// Compile-time witness that every remaining required byte range of a
/// [`RowGroupDecoder`](super::RowGroupDecoder) has been flushed into its state,
/// ensuring resident stepping cannot request additional leaves.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Resident(());

impl Resident {
    /// Witnesses residency after all required extents covering the remaining
    /// row group have been flushed into [`DecodeState`].
    #[inline]
    pub(crate) const fn from_flushed_store() -> Self {
        Self(())
    }

    /// Witnesses residency for a row group whose active columns reference zero
    /// physical Parquet leaf chunks.
    #[inline]
    pub(crate) const fn no_leaves() -> Self {
        Self(())
    }

    /// Witnesses residency for unit tests built over already-open leaf decoders.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn for_test() -> Self {
        Self(())
    }
}

/// Missing leaf range emitted internally by on-demand stepping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LeafDemand {
    pub(crate) usage: ColumnUsage,
    pub(crate) rows: Range<usize>,
}

/// Outcome of one demand-driven step of [`RowGroupDecoder`](super::RowGroupDecoder).
#[derive(Debug)]
pub(crate) enum DecodeStep {
    Batch(IrBatch),
    NeedLeaves(LeafDemand),
    Done,
}

/// Residency adapter parameterizing demand-driven decoding between
/// proven-resident decoding (`Missing = Infallible`) and on-demand fetching
/// (`Missing = LeafDemand`).
pub(crate) trait ResidencySource {
    type Missing;

    /// Flushes all leaf bytes matching `usage` covering `rows` into `state`,
    /// returning `Err(Self::Missing)` without flushing partial leaves when any
    /// matching slot is not yet resident.
    fn ensure(
        &mut self,
        state: &mut DecodeState,
        usage: ColumnUsage,
        rows: Range<usize>,
    ) -> std::result::Result<(), Self::Missing>;

    /// Whether leaves are fetched lazily per window (`FilterFirst`): on-demand
    /// stepping skips speculative multi-window joining and cross-window output
    /// coalescing, and trims/splits filtered payload windows across page gaps.
    fn is_on_demand(&self) -> bool;

    /// Whether skipping `gap` omits at least one complete output-only page.
    fn gap_skips_payload_page(&self, gap: Range<usize>) -> bool;
}

/// Active column cursors, lazily-staged leaf chunks, live sparse page lengths,
/// nested batch budget, and queued short-read windows inside
/// [`DecodeStage::Open`].
#[derive(Debug)]
pub(super) struct RowGroupDecodeState {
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
pub(super) enum DecodeStage {
    /// Open row group holding lazily initialized column cursors
    /// (`0..active_columns`), deferred skip counts, staged chunks for unopened
    /// columns, and any short-read pending windows.
    Open(RowGroupDecodeState),
    /// Decoding finished or pre-resolved into buffered output.
    Drained,
    /// Decoding failed.
    Failed,
}

impl DecodeStage {
    #[inline]
    pub(super) fn as_open(&self) -> Option<&RowGroupDecodeState> {
        match self {
            Self::Open(open) => Some(open),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn as_open_mut(&mut self) -> Option<&mut RowGroupDecodeState> {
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
    pub(super) options: ChunkOptions,
    pub(super) stage: DecodeStage,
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
        self.metrics.total_survivors += survivors;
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
            self.metrics.total_survivors += survivors;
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
        if matches!(self.stage, DecodeStage::Failed) {
            return 0;
        }
        let ready = self.output.ready_rows();
        if matches!(self.stage, DecodeStage::Drained) {
            return ready;
        }
        let active_sel = active_window.map_or(0, |w| w.window().sel.selected_count());
        let pending_sel: usize = match &self.stage {
            DecodeStage::Open(open) => open
                .pending_windows
                .iter()
                .map(|w| w.sel.selected_count())
                .sum(),
            DecodeStage::Drained | DecodeStage::Failed => 0,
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

#[cfg(test)]
mod tests {
    use super::PayloadPageTracker;
    use crate::file::validate::{ValidatedOffsetIndex, ValidatedPage};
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
    }
}
