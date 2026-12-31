//! Core decode state ([`DecodeState`]), column bindings, metrics, payload page
//! trackers, residency proof ([`Resident`]), and demand protocol
//! ([`ResidencySource`], [`LeafDemand`], [`DecodeStep`]).

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::IrSchema;
use par1_ir::{IrBatch, IrColumn};

use super::binding::{BoundColumn, ColumnUsage, RowBudget};
use super::metrics::RowGroupMetrics;
use super::output::{OutputBuffer, OutputPlan};
use super::survival::PayloadPageTracker;
use super::window::{RowWindow, SuspendedWindow};
use crate::file::validate::ValidatedOffsetIndex;
use crate::leaf::FlatLeafDecoder;
use crate::nested::{BatchBudget, NestedDecoder};
use crate::page::{PageMetrics, SharedPageCache, SparsePage};
use crate::selection::SelectionCursor;
use crate::value::{ChunkDecodeInfo, ChunkOptions};

/// Window size used to evaluate `FilterOnly` columns when `Columns::None`
/// emits one coalesced 0-column batch per row group.
pub(crate) const PROJECTION_NONE_FILTER_WINDOW: usize = 8192;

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

/// Per-column decoder handle and deferred skip count inside [`OpenDecodeState`].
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
