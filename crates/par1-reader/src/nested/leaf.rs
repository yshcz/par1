//! The reader of a leaf column chunk of a nested field ([`NestedLeaf`]): its
//! repetition and definition levels, which the assembly of the field reads,
//! and the values of its slots, decoded straight into the batch's buffers by
//! the same [`DynValueDecoder`] family as a flat leaf.
//!
//! A leaf has a slot at a level whose definition level is at least its slot
//! level (the element level of the innermost list above it, 0 without one):
//! a lower level is a null or empty list above, which has no element here.
//! The slot is valid when the level is the maximum. Values are decoded for
//! those slots only, never for the levels of null or empty lists.
//!
//! # The levels ahead
//!
//! A leaf with lists above decodes its levels ahead of its reads into a
//! buffer kept from batch to batch: planning decodes levels a block at a time
//! to the end of the buffer, noting where each row ends and the running
//! estimate of its bytes (see `crate::nested`), until the buffer holds the
//! requested rows or the estimate passes a limit; a read takes rows from the
//! front of the buffer, hands their levels to assembly as they are, and
//! decodes slot values from the pages they came from; a skip passes buffered
//! rows first, then skips in the pages a run at a time. A leaf without lists
//! has one row per level and stores only its flat row cursor and scratch
//! definition-level buffer.
//!
//! The pages a plan reaches are loaded then and charged to the estimate of
//! the row being scanned (their decompressed bodies and
//! [`PAGE_BYTES`](super::page_queue::PAGE_BYTES)): a
//! limit is checked at every loaded page as at every level, and a page
//! without levels is never loaded. The page a read stops in stays loaded for
//! the next batch, carrying its charge with the rows ahead.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::Encoding;
use par1_ir::IrColumn;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::IrType;
use par1_kernel::levels::nested::{SlotLevels, check_nesting_bounded, count_ge, slot_bits};
use par1_kernel::levels::{count_eq, mask};

use crate::page::{DataHeader, DataKind, PageMetrics, Pages, SparsePage};
use crate::selection::{MaskSlice, SelectionView};
use crate::value::bytes::Views;
use crate::value::extent::{ExtentMask, PageExtent};
use crate::value::{
    Batch, BufMode, ChunkMeta, ChunkOptions, DecodeCtl, Dictionary, DynValueDecoder, MaskedStep,
    NullValues, PageCtl, PendingSparseDict, Slots, ValueMask, build_decoder, known, open_pages,
    open_sparse_pages,
};

use super::cost::{
    CostTables, Costs, Ends, MAX_LEVEL_BITS, RowEnd, SCAN_CHUNK, Scanned, too_many_rows,
};
pub(crate) use super::cost::{LevelCost, ROW_END_BITS};
use super::mask_proj::{
    LevelBlock, LevelWalk, LevelWalkSink, SCAN_BLOCK, copy_selected_bytes, count_mask_runs,
    or_bits_at, pack_levels, project_mask, rows_before_zero_word,
};
#[cfg(test)]
pub(crate) use super::page_queue::PAGE_BYTES;
use super::page_queue::{
    CursorProgress, FrontPage, LeafPage, LeafValues, PageLoadParams, PageQueue, PageStream,
    load_leaf_page, not_a_row_start,
};

/// Initial level decode block size when extending a sparse selective run so
/// single-row hits avoid unpacking 4096 trailing unselected levels.
const SPARSE_SCAN_BLOCK: usize = 64;

/// Running estimate ceiling, in bits, past which scanning reports overflow.
///
/// A level adds at most three terms of `MAX_LEVEL_BITS` (base, definition
/// slots, value bits) plus a row end; each scan starts below this bound and
/// inspects at most `SCAN_BLOCK` levels, so plain `u64` arithmetic cannot
/// overflow (checked below). Page charges added between scans saturate and
/// are checked on the next scan.
const MAX_BITS: u64 = 1 << 61;

const _: () = assert!(
    MAX_BITS as u128 + SCAN_BLOCK as u128 * (3 * MAX_LEVEL_BITS as u128 + ROW_END_BITS as u128)
        <= u64::MAX as u128
);

/// Level buffers retaining room above this threshold and above four times
/// their active length are shrunk.
const KEEP_BYTES: usize = 1 << 20;

#[inline]
fn shrink_level_buf(buf: &mut Vec<u8>, keep_len: usize) {
    if buf.capacity() > KEEP_BYTES.max(keep_len.saturating_mul(4)) {
        buf.shrink_to(keep_len.saturating_mul(2));
    }
}

#[inline]
fn left(rows_left: u64, n: usize) -> usize {
    n.min(usize::try_from(rows_left).unwrap_or(usize::MAX))
}

/// Levels of a leaf and of the lists above it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LeafShape {
    /// Maximum definition level (a present value).
    pub(crate) max_def: u8,
    /// Element definition level of each list above the leaf, outermost first:
    /// one per repetition level, so its length is `max_rep`. The last entry is
    /// the slot level of the leaf.
    pub(crate) list_defs: Vec<u8>,
    /// Whether the leaf array carries a validity bitmap (optional leaf). A
    /// required leaf still has slots made null by an ancestor struct, filled
    /// with default values and no validity buffer.
    pub(crate) nullable: bool,
    /// Estimated bits per level.
    pub(crate) cost: LevelCost,
    /// Precomputed cost tables shared across row groups for repeated leaves.
    pub(crate) tables: Option<Arc<CostTables>>,
}

impl LeafShape {
    /// Precomputes and attaches shared `CostTables` for a repeated leaf so
    /// row-group decoders reuse them without per-row-group heap allocations.
    pub(crate) fn with_tables(mut self) -> Self {
        self.tables = (!self.list_defs.is_empty())
            .then(|| Arc::new(CostTables::new(self.max_def, &self.list_defs, &self.cost)));
        self
    }

    /// Maximum repetition level.
    pub(crate) fn max_rep(&self) -> u8 {
        self.list_defs.len() as u8
    }

    /// Slot definition level.
    pub(crate) fn slot_def(&self) -> u8 {
        self.list_defs.last().copied().unwrap_or(0)
    }

    /// Whether `cost` supplies an entry for every level in this shape.
    pub(crate) fn costs_fit(&self) -> bool {
        self.cost.by_def.len() == usize::from(self.max_def) + 1
            && self.cost.by_rep.len() == self.list_defs.len() + 1
    }
}

/// Output of a leaf read besides its levels ([`NestedLeaf::levels`]): row count
/// and decoded slot column.
#[derive(Debug, Default)]
pub(crate) struct LeafBatch {
    /// Rows read.
    pub(crate) rows: usize,
    /// Array of decoded leaf slots until assembly takes ownership.
    pub(crate) values: Option<IrColumn>,
}

/// Levels of the last read of a leaf, borrowed from its reader.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LeafLevels<'a> {
    /// Definition levels; empty when `max_def == 0` or all levels equal `max_def`.
    pub(crate) def: &'a [u8],
    /// Repetition levels; empty when `max_rep == 0`.
    pub(crate) rep: &'a [u8],
    /// Number of levels.
    pub(crate) len: usize,
    /// Count of levels equal to `max_def`.
    pub(crate) at_max: usize,
}

impl<'a> LeafLevels<'a> {
    /// Definition levels, or `None` when all levels are at the maximum.
    pub(crate) fn def(&self) -> Option<&'a [u8]> {
        (self.at_max < self.def.len()).then_some(self.def)
    }

    /// Repetition levels, or `None` when the leaf is not repeated.
    pub(crate) fn rep(&self) -> Option<&'a [u8]> {
        (!self.rep.is_empty()).then_some(self.rep)
    }
}

/// Limit on estimated bytes a repeated leaf may buffer ahead while extending.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limit {
    pub(crate) bytes: u64,
    /// Whether estimated byte-array value bytes (`LevelCost::value`) count.
    pub(crate) values: bool,
}

impl Limit {
    /// Unbounded limit.
    pub(crate) const NONE: Self = Self {
        bytes: u64::MAX,
        values: false,
    };
}

/// Slice coordinates and summary counts of the most recent read's levels.
#[derive(Debug, Default)]
struct LastLevels {
    range: Range<usize>,
    len: usize,
    at_max: usize,
}

impl LastLevels {
    #[inline]
    fn clear_range(&mut self) {
        self.range = 0..0;
    }

    #[inline]
    fn set_counts(&mut self, len: usize, at_max: usize) {
        self.len = len;
        self.at_max = at_max;
    }
}

/// Decoded levels of a repeated leaf buffered ahead of consumption.
#[derive(Debug, Default)]
struct Ahead {
    rep: Vec<u8>,
    def: Vec<u8>,
    /// Chunk position of `rep[0]` / `def[0]`.
    offset: u64,
    /// Index of the first unconsumed level.
    head: usize,
    /// Index of the first level whose budget estimate has not been scanned yet.
    scanned: usize,
    /// Completed row ends starting from `ends_head`.
    ends: Ends,
    ends_head: usize,
    /// Running estimates in bits at `scanned` (hard and soft), since the chunk
    /// start or the first batch after a skip.
    bits: u64,
    soft: u64,
    /// Running estimates at `head`.
    base_bits: u64,
    base_soft: u64,
    /// Whether a row started before `scanned` without closing yet.
    open: bool,
    /// Whether the end of the chunk has been reached (all levels decoded).
    ended: bool,
}

impl Ahead {
    fn ready(&self) -> usize {
        self.ends.len() - self.ends_head
    }

    /// Chunk position of the first unconsumed level.
    fn head_at(&self) -> u64 {
        self.offset + self.head as u64
    }

    /// Drops consumed levels and row ends once at least half are spent, and
    /// shrinks oversized backing vectors.
    fn compact(&mut self, last: &mut LastLevels) {
        last.clear_range();
        if self.ends_head > 0 && self.ends_head >= self.ends.len() - self.ends_head {
            self.ends_head -= self.ends.drain_before(self.ends_head);
        }
        if self.head > 0 && self.head >= self.rep.len() - self.head {
            let keep = match self.ends.find(self.ends_head) {
                Some((b, _)) => {
                    usize::try_from(b.at.saturating_sub(self.offset)).unwrap_or(usize::MAX)
                }
                None => usize::MAX,
            };
            let drop = self.head.min(keep);
            if drop > 0 && drop >= self.rep.len() - drop {
                self.rep.drain(..drop);
                self.def.drain(..drop);
                self.offset += drop as u64;
                self.scanned -= drop;
                self.head -= drop;
            }
        }
        let len = self.rep.len().max(self.def.len());
        shrink_level_buf(&mut self.rep, len);
        shrink_level_buf(&mut self.def, len);
    }

    /// Closes an open row at a guaranteed indexed or v2 page boundary without
    /// marking the chunk ended.
    fn close_open_row(&mut self) {
        if self.open {
            let at = self.offset + self.rep.len() as u64;
            self.ends.push(at, 1, self.bits, self.soft);
            self.bits += ROW_END_BITS;
            self.soft += ROW_END_BITS;
            self.open = false;
        }
    }

    /// Closes any open row and marks the chunk ended.
    fn end_chunk(&mut self) {
        self.close_open_row();
        self.ended = true;
    }
}

/// Row-aligned cursor state for a non-repeated leaf (`max_rep == 0`).
struct FlatCursor {
    /// Maximum estimated bits of a level at repetition level 0, including
    /// estimated byte-array value bits.
    row_bits: u64,
    /// Current row-group-local row cursor (used for sparse jumps).
    cursor_row: u64,
    /// Definition levels of the last dense read, or scratch storage during
    /// masked flat decoding.
    def: Vec<u8>,
}

impl FlatCursor {
    fn prepare_def(&mut self, last: &mut LastLevels) {
        last.clear_range();
        let len = self.def.len();
        shrink_level_buf(&mut self.def, len);
        self.def.clear();
    }
}

/// Lookahead and budget-accounting cursor state for a repeated leaf (`max_rep > 0`).
struct RepeatedCursor {
    tables: Arc<CostTables>,
    /// Per-chunk estimated value bits for a level at `max_def` (0 otherwise).
    value_bits: u64,
    ahead: Ahead,
    /// Rows started so far by levels decoded or skipped.
    rows_begun: u64,
    /// Position in the chunk of the next level not yet decoded or skipped.
    stream: u64,
    /// Whether the next level decoded or skipped must start a row (`rep == 0`).
    fresh: bool,
    /// Previous decoded definition level for cross-block/page nesting checks.
    prev_def: u8,
}

impl RepeatedCursor {
    fn costs(&self) -> Costs<'_> {
        Costs {
            tables: self.tables.as_ref(),
            value: self.value_bits,
        }
    }

    fn compact(&mut self, last: &mut LastLevels) {
        self.ahead.compact(last);
    }

    fn charge_loaded_page(&mut self, page: &mut LeafPage) {
        // Charged to the row currently open, or else to the next row started.
        page.carried_from = page.first + u64::from(!self.ahead.open);
        let charge = page.held.saturating_mul(8);
        self.ahead.bits = self.ahead.bits.saturating_add(charge);
        self.ahead.soft = self.ahead.soft.saturating_add(charge);
    }

    /// Row end `i` in `self.ahead` (indexed from the start of `ends`).
    fn row_end(&self, i: usize) -> Option<RowEnd> {
        let a = &self.ahead;
        let (block, rank) = a.ends.find(i)?;
        let from = usize::try_from(block.at.checked_sub(a.offset)?).ok()?;
        let rep = a.rep.get(from..).unwrap_or_default();
        let def = a.def.get(from..).unwrap_or_default();
        Some(self.costs().row_end(block, rank, rep, def))
    }

    /// Bits of the leading loaded page if the lookahead estimate no longer
    /// includes it (only the front page can be in that state).
    fn carry(&self, pages: &PageQueue, selected: &SelectedWindow) -> u64 {
        let head = self.ahead.head_at();
        pages
            .front()
            .filter(|p| p.carried_from <= head && selected.is_page_uncharged(p.id))
            .map_or(0, |p| p.held.saturating_mul(8))
    }

    /// Running-estimate ceilings `(stop_hard, stop_soft)` corresponding to
    /// `limit`, or `None` if already exceeded.
    fn stops(
        &self,
        pages: &PageQueue,
        selected: &SelectedWindow,
        limit: Limit,
    ) -> Option<(u64, u64)> {
        let a = &self.ahead;
        let (base, now) = match limit.values {
            true => (a.base_soft, a.soft),
            false => (a.base_bits, a.bits),
        };
        let stop = limit
            .bytes
            .saturating_mul(8)
            .saturating_add(base)
            .checked_sub(self.carry(pages, selected))
            .filter(|&stop| now <= stop)?;
        Some(match limit.values {
            true => (u64::MAX, stop),
            false => (stop, u64::MAX),
        })
    }

    fn held(&self, pages: &PageQueue, selected: &SelectedWindow, values: bool) -> u64 {
        let a = &self.ahead;
        let ahead = match values {
            true => a.soft - a.base_soft,
            false => a.bits - a.base_bits,
        };
        ahead
            .saturating_add(self.carry(pages, selected))
            .div_ceil(8)
    }

    fn first_row(&self, pages: &PageQueue, selected: &SelectedWindow) -> u64 {
        let a = &self.ahead;
        let end = self.row_end(a.ends_head).map_or(a.bits, |e| e.bits);
        (end - a.base_bits)
            .saturating_add(self.carry(pages, selected))
            .div_ceil(8)
    }

    fn bytes(&self, pages: &PageQueue, selected: &SelectedWindow, rows: usize) -> u64 {
        let a = &self.ahead;
        let Some(end) = rows
            .min(a.ready())
            .checked_sub(1)
            .and_then(|r| self.row_end(a.ends_head + r))
        else {
            return 0;
        };
        (end.soft - a.base_soft)
            .saturating_add(self.carry(pages, selected))
            .div_ceil(8)
    }

    /// Scans up to `SCAN_BLOCK` decoded, unscanned levels until `want` rows
    /// are complete or either `(stop_hard, stop_soft)` ceiling is crossed.
    fn scan(
        &mut self,
        want: usize,
        stop_hard: u64,
        stop_soft: u64,
        num_rows: u64,
    ) -> Result<Scanned> {
        let Self {
            ahead: a,
            tables,
            value_bits,
            rows_begun,
            ..
        } = self;

        if a.soft >= MAX_BITS {
            return Err(estimate_overflow());
        }

        let (mut bits, mut soft) = (a.bits, a.soft);
        let start = a.scanned;
        let end = a.rep.len().min(start.saturating_add(SCAN_BLOCK));
        let rep = a.rep.get(start..end).unwrap_or_default();
        let def = a.def.get(start..end).unwrap_or_default();
        let mut i = start;

        let costs = Costs {
            tables: tables.as_ref(),
            value: *value_bits,
        };
        let (rep_chunks, _) = rep.as_chunks::<SCAN_CHUNK>();
        let (def_chunks, _) = def.as_chunks::<SCAN_CHUNK>();
        for (r, d) in rep_chunks.iter().zip(def_chunks) {
            let row_starts_all = mask::eq(r, 0);
            let starts = row_starts_all.count_ones() as usize;
            let ready = a.ends.len() - a.ends_head;
            if *rows_begun + starts as u64 > num_rows || ready + starts >= want {
                break;
            }
            let at = a.offset + i as u64;
            let len = a.ends.len();
            let (b, s) = costs.chunk(r, d, row_starts_all, (bits, soft), a.open, at, &mut a.ends);
            if b > stop_hard || s > stop_soft {
                a.ends.truncate(len);
                break;
            }
            (bits, soft) = (b, s);
            a.open = true;
            *rows_begun += starts as u64;
            i += SCAN_CHUNK;
        }
        let rep = a.rep.get(i..end).unwrap_or_default();
        let def = a.def.get(i..end).unwrap_or_default();
        let (n, (bits, soft), result) = costs.levels(
            rep,
            def,
            (bits, soft),
            &mut a.open,
            a.offset + i as u64,
            &mut a.ends,
            (a.ends_head, want),
            (stop_hard, stop_soft),
            (rows_begun, num_rows),
        )?;
        a.scanned = i + n;
        (a.bits, a.soft) = (bits, soft);
        if soft >= MAX_BITS {
            return Err(estimate_overflow());
        }
        Ok(result)
    }

    /// Checks that the estimated hard level cost of the surviving row spanning
    /// `ahead[start..end]` fits within `max_row_bytes`.
    #[cold]
    fn check_row_hard_limit(&self, start: usize, end: usize, max_row_bytes: u64) -> Result<()> {
        if max_row_bytes == u64::MAX {
            return Ok(());
        }
        let costs = self.costs();
        let rep = &self.ahead.rep[start..end];
        let def = &self.ahead.def[start..end];
        let mut bits = ROW_END_BITS;
        for (&r, &d) in rep.iter().zip(def) {
            bits = bits.saturating_add(costs.level(r, d));
        }
        let est = bits.div_ceil(8);
        if est > max_row_bytes {
            return Err(row_too_large_leaf(est, max_row_bytes));
        }
        Ok(())
    }
}

/// Cursor specialized by repetition depth so non-repeated leaves (`max_rep == 0`)
/// carry no lookahead buffer, repetition tracking, or `CostTables`.
enum LeafCursor {
    Flat(FlatCursor),
    Repeated(Box<RepeatedCursor>),
}

/// Surviving levels and configuration for an active selective read window, kept
/// separate from [`Ahead`] so uncommitted lookahead survives budget splits.
struct SelectedWindow {
    rep: Vec<u8>,
    def: Vec<u8>,
    len: usize,
    at_max: usize,
    rows: usize,
    /// For non-repeated leaves with `max_def > 0`, stays true while every
    /// selected row equals `max_def`, keeping `def` empty for the all-valid
    /// assembly fast path.
    all_max: bool,
    /// Estimated retained bytes accumulated across runs of the active window.
    retained_bytes: u64,
    /// Whether [`NestedLeaf::levels`] serves from this window instead of the
    /// cursor's last dense read buffer.
    active: bool,
    compact_views: bool,
    buf_mode: BufMode,
    rows_hint: usize,
    window_rows: usize,
    initial_rows_left: u64,
    /// Highest `LeafPage::id` already charged in the active selective batch so
    /// carry accounting never double-counts a loaded page across runs.
    charged_id: Option<u64>,
}

impl SelectedWindow {
    fn new(initial_rows_left: u64) -> Self {
        Self {
            rep: Vec::new(),
            def: Vec::new(),
            len: 0,
            at_max: 0,
            rows: 0,
            all_max: false,
            retained_bytes: 0,
            active: false,
            compact_views: false,
            buf_mode: BufMode::Auto,
            rows_hint: 0,
            window_rows: 0,
            initial_rows_left,
            charged_id: None,
        }
    }

    fn begin(
        &mut self,
        all_max: bool,
        compact_views: bool,
        selected_rows: usize,
        window_rows: usize,
        initial_rows_left: u64,
    ) {
        self.rep.clear();
        self.def.clear();
        for buf in [&mut self.rep, &mut self.def] {
            if buf.capacity() > KEEP_BYTES {
                buf.shrink_to(KEEP_BYTES);
            }
        }
        self.len = 0;
        self.at_max = 0;
        self.rows = 0;
        self.retained_bytes = 0;
        self.all_max = all_max;
        self.active = true;
        self.compact_views = compact_views;
        self.rows_hint = selected_rows;
        self.window_rows = window_rows;
        self.initial_rows_left = initial_rows_left;
        self.charged_id = None;
        self.buf_mode = Views::nested_buf_mode(compact_views, selected_rows, window_rows);
    }

    #[inline]
    fn deactivate(&mut self) {
        self.active = false;
        self.charged_id = None;
    }

    #[inline]
    fn prefer_cached(&self) -> bool {
        !self.active || !self.compact_views
    }

    #[inline]
    fn is_page_uncharged(&self, page_id: u64) -> bool {
        !self.active || self.charged_id.is_none_or(|id| page_id > id)
    }

    /// Whether `header` qualifies for deferred sparse dictionary resolution on
    /// the active selective read.
    fn sparse_dict_len(
        &self,
        header: &DataHeader,
        dictionary: &Dictionary,
        supports_sparse_dict: bool,
    ) -> Option<u32> {
        if !self.active
            || !self.compact_views
            || !supports_sparse_dict
            || !matches!(
                known(header.encoding).ok()?,
                Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
            )
        {
            return None;
        }
        let dict_len =
            dictionary.sparse_dict_len(self.rows_hint, self.window_rows, self.initial_rows_left)?;
        u32::try_from(dict_len).ok()
    }

    /// Charges loaded data pages reached by `end_at` at most once per active
    /// selective batch.
    fn charge_pages(&mut self, pages: &PageQueue, end_at: u64) -> u64 {
        let mut page_bytes = 0u64;
        for p in pages.iter() {
            if p.carried_from <= end_at && self.charged_id.is_none_or(|id| p.id > id) {
                page_bytes = page_bytes.saturating_add(p.held);
                self.charged_id = Some(p.id);
            }
        }
        page_bytes
    }

    fn record_repeated(
        &mut self,
        (levels, at_max, rows): (usize, usize, usize),
        page_bytes: u64,
        value_bits: u64,
        shape: &LeafShape,
    ) {
        self.len += levels;
        self.at_max += at_max;
        self.rows += rows;
        let per_val = value_bits
            .div_ceil(8)
            .saturating_add(shape.cost.weight.max(8));
        let val_bytes = (at_max as u64).saturating_mul(per_val);
        let level_bytes = (levels as u64)
            .saturating_mul(1 + u64::from(shape.max_def > 0))
            .saturating_add((rows as u64).saturating_mul(8));
        let retained_add = if self.compact_views {
            level_bytes.saturating_add(val_bytes)
        } else {
            level_bytes
                .saturating_add(val_bytes)
                .saturating_add(page_bytes)
        };
        self.retained_bytes = self.retained_bytes.saturating_add(retained_add);
    }

    #[inline]
    fn record_flat_rows(&mut self, rows: usize, valid: usize) {
        self.len += rows;
        self.at_max += valid;
        self.rows += rows;
    }

    #[inline]
    fn add_flat_retained(&mut self, rows: usize, row_bits: u64) {
        let add = (rows as u64).saturating_mul(row_bits).div_ceil(8);
        self.retained_bytes = self.retained_bytes.saturating_add(add);
    }
}

/// Reusable scratch buffers for masked page-slice value decoding.
struct MaskedScratch {
    /// Packed value-selection bitmap (`1` = decode, `0` = skip) projected from
    /// row or level selection masks.
    value_mask_words: Vec<u64>,
    /// Packed validity bitmap for surviving output slots when `max_def > slot_def`.
    slot_val_bits: BitBufferBuilder,
    /// Scratch buffer for dictionary index decoding during masked decoding.
    keys: Vec<u32>,
}

impl MaskedScratch {
    fn new() -> Self {
        Self {
            value_mask_words: Vec::new(),
            slot_val_bits: BitBufferBuilder::new(0),
            keys: Vec::new(),
        }
    }
}

/// Mutable output and dictionary state borrowed together as a [`ValuesSink`].
struct LeafSinkState {
    pages: Pages,
    family: Box<dyn DynValueDecoder>,
    dictionary: Dictionary,
    /// Surviving dictionary keys and validity accumulated across sparse
    /// `DictKeys` pages in the current batch.
    selected_dict: PendingSparseDict,
    /// Reused validity builder for the slots currently being decoded.
    scratch: BitBufferBuilder,
    batch: Batch,
}

impl LeafSinkState {
    #[inline]
    fn as_sink(
        &mut self,
        prefer_cached: bool,
        buf_mode: BufMode,
        retain_cursor: bool,
    ) -> ValuesSink<'_> {
        ValuesSink {
            family: self.family.as_mut(),
            pages: &mut self.pages,
            dictionary: &mut self.dictionary,
            batch: &mut self.batch,
            scratch: &mut self.scratch,
            selected_dict: &mut self.selected_dict,
            prefer_cached,
            buf_mode,
            retain_cursor,
        }
    }

    #[inline]
    fn flush_dict(&mut self, prefer_cached: bool, retain_cursor: bool) -> Result<()> {
        self.selected_dict.flush(
            self.family.as_mut(),
            &mut self.pages,
            &mut self.dictionary,
            &mut self.batch,
            prefer_cached,
            retain_cursor,
        )
    }
}

fn open_leaf_page(
    stream: &mut PageStream<'_>,
    family: &mut dyn DynValueDecoder,
    shape: &LeafShape,
    selected: &SelectedWindow,
    header: &DataHeader,
    (first, id): (u64, u64),
) -> Result<LeafPage> {
    let sparse_dict_len =
        selected.sparse_dict_len(header, stream.dictionary, family.supports_sparse_dict());
    load_leaf_page(
        stream,
        family,
        &PageLoadParams {
            header,
            max_def: shape.max_def,
            max_rep: shape.max_rep(),
            sparse_dict_len,
            first,
            id,
        },
    )
}

enum CursorCtx<'a> {
    Flat(FlatCtx<'a>),
    Repeated(RepeatedCtx<'a>),
}

struct FlatCtx<'a> {
    pages: &'a mut PageQueue,
    sink: &'a mut LeafSinkState,
    shape: &'a LeafShape,
    selected: &'a mut SelectedWindow,
    scratch: &'a mut MaskedScratch,
    last: &'a mut LastLevels,
    rows_left: &'a mut u64,
    decoded: &'a mut u64,
    flat: &'a mut FlatCursor,
}

impl FlatCtx<'_> {
    fn page_levels(&mut self) -> Result<Option<usize>> {
        let Self {
            pages,
            sink,
            shape,
            selected,
            flat,
            ..
        } = self;
        loop {
            match pages.front().map(|p| p.levels_left) {
                Some(0) => {
                    pages.pop_front();
                }
                Some(avail) => return Ok(Some(avail)),
                None => {
                    let family = sink.family.as_mut();
                    let mut stream = PageStream {
                        pages: &mut sink.pages,
                        dictionary: &mut sink.dictionary,
                    };
                    let Some(header) = pages.next_non_empty_header(&mut stream, flat.cursor_row)?
                    else {
                        return Ok(None);
                    };
                    let id = pages.peek_next_id();
                    let page =
                        open_leaf_page(&mut stream, family, shape, selected, &header, (0, id))?;
                    pages.push_loaded(page);
                }
            }
        }
    }

    fn take_selected_from_front(&mut self, take: usize) -> Result<()> {
        let Self {
            pages,
            selected,
            shape,
            sink,
            ..
        } = self;
        let page = pages.front_mut().expect("front page present");
        let mut values_sink = sink.as_sink(!selected.compact_views, selected.buf_mode, true);
        let valid = take_flat_from_front(
            page,
            take,
            shape,
            &mut selected.all_max,
            selected.len,
            &mut selected.def,
            &mut values_sink,
        )?;
        selected.record_flat_rows(take, valid);
        Ok(())
    }

    #[inline]
    fn skip_in_front(&mut self, count: usize) -> Result<()> {
        let page = self.pages.front_mut().expect("front page present");
        if count < page.levels_left {
            let decoders = page.pinned.get_mut();
            let values = match self.shape.max_def {
                0 => count,
                _ => decoders.def.count_max(count)?,
            };
            if values > 0 {
                skip_leaf_values(self.sink.family.as_mut(), &mut decoders.values, values)?;
            }
        }
        page.levels_left -= count;
        Ok(())
    }

    fn take_selected(&mut self, n: usize) -> Result<usize> {
        let n = left(*self.rows_left, n);
        let mut rows = 0usize;
        while rows < n {
            let Some(avail) = self.page_levels()? else {
                break;
            };
            let take = (n - rows).min(avail);
            self.take_selected_from_front(take)?;
            rows += take;
            self.flat.cursor_row += take as u64;
        }
        self.selected.add_flat_retained(rows, self.flat.row_bits);
        *self.rows_left -= rows as u64;
        *self.decoded += rows as u64;
        Ok(rows)
    }

    /// Processes `mask` one page at a time, skipping whole unselected pages
    /// without decompression and projecting mixed pages into a packed
    /// [`ValueMask`] for `DynValueDecoder::decode_masked`.
    fn take_selected_mask(&mut self, mask: MaskSlice<'_>) -> Result<usize> {
        let n = left(*self.rows_left, mask.len());
        if n == 0 {
            return Ok(0);
        }
        let max_def = self.shape.max_def;
        let buf_mode = self.selected.buf_mode;
        let prefer_cached = !self.selected.compact_views;
        let base_row = self.flat.cursor_row;
        let mut row = 0usize;
        let mut taken_rows = 0usize;
        while row < n {
            let front = {
                let Self {
                    pages,
                    sink,
                    shape,
                    selected,
                    flat,
                    ..
                } = self;
                let family = sink.family.as_mut();
                let mut stream = PageStream {
                    pages: &mut sink.pages,
                    dictionary: &mut sink.dictionary,
                };
                pages.ensure_front_page_or_gap(
                    &mut stream,
                    (base_row, n),
                    &mut row,
                    CursorProgress::Flat(&mut flat.cursor_row),
                    |header, at, rem| {
                        (header.rows <= rem && !mask.any_in(at, header.rows)).then_some(header.rows)
                    },
                    |stream, header, pos| {
                        open_leaf_page(stream, family, shape, selected, header, pos)
                    },
                )?
            };
            match front {
                FrontPage::Ready => {}
                FrontPage::Eof | FrontPage::ReachedTarget => break,
            }
            let span = self
                .pages
                .front()
                .expect("front page present")
                .levels_left
                .min(n - row);
            let sub = mask.subslice(row, span);
            let Some(bounds) = sub.selected_bounds() else {
                self.skip_in_front(span)?;
                row += span;
                self.flat.cursor_row += span as u64;
                continue;
            };
            if bounds.start > 0 {
                self.skip_in_front(bounds.start)?;
            }
            let active_len = bounds.len();
            let active_sub = sub.subslice(bounds.start, active_len);
            let sel_rows = active_sub.selected();
            if sel_rows == active_len {
                self.take_selected_from_front(active_len)?;
            } else if max_def == 0 {
                let Self {
                    pages,
                    selected,
                    shape,
                    sink,
                    scratch,
                    ..
                } = self;
                let page = pages.front_mut().expect("front page present");
                let mut values_sink = sink.as_sink(prefer_cached, buf_mode, true);
                decode_masked_page_slice(page, active_sub, None, shape, scratch, &mut values_sink)?;
                selected.record_flat_rows(sel_rows, sel_rows);
                page.levels_left -= active_len;
            } else if sel_rows >= count_mask_runs(&active_sub).saturating_mul(16) {
                // Clustered runs (>= 16 rows/run): skipping dead gaps with
                // `def.count_max` avoids unpacking `def` across unselected rows.
                let mut page_pos = 0usize;
                for run in active_sub.runs_in(0, active_len) {
                    if run.start > page_pos {
                        self.skip_in_front(run.start - page_pos)?;
                    }
                    self.take_selected_from_front(run.end - run.start)?;
                    page_pos = run.end;
                }
                if page_pos < active_len {
                    self.skip_in_front(active_len - page_pos)?;
                }
            } else {
                let Self {
                    pages,
                    flat,
                    selected,
                    shape,
                    sink,
                    scratch,
                    ..
                } = self;
                let page = pages.front_mut().expect("front page present");
                let k = if selected.all_max {
                    page.pinned.get_mut().def.skip_max_runs(active_len)?
                } else {
                    0
                };
                let mut values_sink = sink.as_sink(prefer_cached, buf_mode, true);
                let sel_vals = if k == active_len {
                    decode_masked_page_slice(
                        page,
                        active_sub,
                        None,
                        shape,
                        scratch,
                        &mut values_sink,
                    )?
                } else {
                    flat.def.clear();
                    if k > 0 {
                        flat.def.resize(k, max_def);
                    }
                    page.pinned
                        .get_mut()
                        .def
                        .decode(active_len - k, &mut flat.def)?;
                    let def_slice = &flat.def[..active_len];
                    let sel_vals = decode_masked_page_slice(
                        page,
                        active_sub,
                        Some(def_slice),
                        shape,
                        scratch,
                        &mut values_sink,
                    )?;
                    if selected.all_max && sel_vals < sel_rows {
                        selected.def.resize(selected.len, max_def);
                        selected.all_max = false;
                    }
                    if !selected.all_max {
                        copy_selected_bytes(def_slice, &active_sub, &mut selected.def);
                    }
                    sel_vals
                };
                selected.record_flat_rows(sel_rows, sel_vals);
                page.levels_left -= active_len;
            }
            if bounds.end < span {
                self.skip_in_front(span - bounds.end)?;
            }
            taken_rows += sel_rows;
            row += span;
            self.flat.cursor_row += span as u64;
        }
        self.selected
            .add_flat_retained(taken_rows, self.flat.row_bits);
        *self.rows_left -= row as u64;
        *self.decoded += taken_rows as u64;
        Ok(row)
    }

    fn read(&mut self, n: usize) -> Result<(usize, usize)> {
        let n = left(*self.rows_left, n);
        let max_def = self.shape.max_def;
        self.flat.prepare_def(self.last);
        let (mut rows, mut at_max) = (0, 0);
        let mut all_max = max_def > 0;
        while rows < n {
            let Some(avail) = self.page_levels()? else {
                break;
            };
            let take = (n - rows).min(avail);
            let Self {
                pages,
                flat,
                shape,
                sink,
                ..
            } = self;
            let Some(page) = pages.front_mut() else {
                break;
            };
            let mut values_sink = sink.as_sink(true, BufMode::Auto, false);
            at_max += take_flat_from_front(
                page,
                take,
                shape,
                &mut all_max,
                rows,
                &mut flat.def,
                &mut values_sink,
            )?;
            rows += take;
            flat.cursor_row += take as u64;
        }
        self.last.range = 0..self.flat.def.len();
        *self.rows_left -= rows as u64;
        *self.decoded += rows as u64;
        Ok((rows, at_max))
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        let n = left(*self.rows_left, n);
        let base_row = self.flat.cursor_row;
        let mut rows = 0;
        while rows < n {
            let front = {
                let Self {
                    pages,
                    sink,
                    shape,
                    selected,
                    flat,
                    ..
                } = self;
                let family = sink.family.as_mut();
                let mut stream = PageStream {
                    pages: &mut sink.pages,
                    dictionary: &mut sink.dictionary,
                };
                pages.ensure_front_page_or_gap(
                    &mut stream,
                    (base_row, n),
                    &mut rows,
                    CursorProgress::Flat(&mut flat.cursor_row),
                    |header, _, rem| (header.rows <= rem).then_some(header.rows),
                    |stream, header, pos| {
                        open_leaf_page(stream, family, shape, selected, header, pos)
                    },
                )?
            };
            match front {
                FrontPage::Ready => {}
                FrontPage::Eof | FrontPage::ReachedTarget => break,
            }
            let take = (n - rows).min(self.pages.front().expect("front page present").levels_left);
            self.skip_in_front(take)?;
            rows += take;
            self.flat.cursor_row += take as u64;
        }
        *self.rows_left -= rows as u64;
        Ok(rows)
    }
}

struct RepeatedCtx<'a> {
    pages: &'a mut PageQueue,
    sink: &'a mut LeafSinkState,
    shape: &'a LeafShape,
    selected: &'a mut SelectedWindow,
    scratch: &'a mut MaskedScratch,
    last: &'a mut LastLevels,
    num_rows: u64,
    rows_left: &'a mut u64,
    decoded: &'a mut u64,
    rep: &'a mut RepeatedCursor,
}

impl RepeatedCtx<'_> {
    /// Decodes the next block of at most `block_cap` levels from the back page,
    /// or loads the next non-empty page if none remain; returns `false` at EOF.
    fn decode_block(&mut self, block_cap: usize) -> Result<bool> {
        let Self {
            pages,
            sink,
            shape,
            selected,
            decoded,
            rep,
            ..
        } = self;
        let Some(page) = pages.back_mut().filter(|p| p.levels_left > 0) else {
            let family = sink.family.as_mut();
            let mut stream = PageStream {
                pages: &mut sink.pages,
                dictionary: &mut sink.dictionary,
            };
            let Some(header) = pages.next_non_empty_header(&mut stream, rep.rows_begun)? else {
                return Ok(false);
            };
            let id = pages.peek_next_id();
            let mut page = open_leaf_page(
                &mut stream,
                family,
                shape,
                selected,
                &header,
                (rep.stream, id),
            )?;
            rep.charge_loaded_page(&mut page);
            pages.push_loaded(page);
            return Ok(true);
        };
        let k = page.levels_left.min(block_cap);
        let at = rep.ahead.rep.len();
        let decoders = page.pinned.get_mut();
        decoders.rep.decode(k, &mut rep.ahead.rep)?;
        decoders.def.decode(k, &mut rep.ahead.def)?;
        let rep_slice = rep.ahead.rep.get(at..).unwrap_or_default();
        let def_slice = rep.ahead.def.get(at..).unwrap_or_default();
        if rep.fresh
            && let Some(&first) = rep_slice.first().filter(|&&r| r != 0)
        {
            return Err(not_a_row_start(first));
        }
        rep.fresh = false;
        check_nesting_bounded(def_slice, rep_slice, &shape.list_defs, rep.prev_def)?;
        rep.prev_def = def_slice.last().copied().unwrap_or(rep.prev_def);
        page.levels_left -= k;
        page.buffered += k;
        rep.stream += k as u64;
        **decoded += k as u64;
        Ok(true)
    }

    fn extend_ahead(&mut self, rows: usize, limit: Limit, compact: bool) -> Result<bool> {
        self.extend_ahead_with_block(rows, limit, compact, SCAN_BLOCK)
    }

    fn extend_ahead_with_block(
        &mut self,
        rows: usize,
        limit: Limit,
        compact: bool,
        initial_block: usize,
    ) -> Result<bool> {
        let rows = left(*self.rows_left, rows);
        if compact {
            self.rep.compact(self.last);
        }
        let mut block_cap = initial_block.clamp(1, SCAN_BLOCK);
        loop {
            if self.rep.ahead.ready() >= rows || self.rep.ahead.ended {
                return Ok(true);
            }
            let Some((stop_hard, stop_soft)) = self.rep.stops(self.pages, self.selected, limit)
            else {
                return Ok(false);
            };
            if self.rep.ahead.scanned < self.rep.ahead.rep.len() {
                match self.rep.scan(rows, stop_hard, stop_soft, self.num_rows)? {
                    Scanned::Rows => return Ok(true),
                    Scanned::Limit => return Ok(false),
                    Scanned::More => {
                        if self.rep.ahead.open && self.pages.back_row_bounded_complete() {
                            self.rep.ahead.close_open_row();
                        }
                        continue;
                    }
                }
            }
            if !self.decode_block(block_cap)? {
                if self.sink.pages.is_sparse() {
                    self.rep.ahead.close_open_row();
                    return Ok(true);
                }
                self.rep.ahead.end_chunk();
            }
            block_cap = block_cap.saturating_mul(2).min(SCAN_BLOCK);
        }
    }

    /// Consumes the next `levels` buffered levels, reading their slot values
    /// when `read` is true or skipping them otherwise. Returns the count at
    /// `max_def`.
    fn consume(&mut self, levels: usize, read: bool, buf_mode: BufMode) -> Result<usize> {
        let Self {
            pages,
            sink,
            shape,
            selected,
            rep,
            ..
        } = self;
        let start = rep.ahead.head;
        let end = start + levels;
        let prefer_cached = selected.prefer_cached();
        let mut at_max = 0;
        pages.for_each_buffered_slice(start, end, |page, at, take| {
            let def = rep.ahead.def.get(at..at + take).unwrap_or_default();
            at_max += match read {
                true => {
                    let mut values_sink = sink.as_sink(prefer_cached, buf_mode, true);
                    take_values(page, take, def, shape, &mut values_sink)?
                }
                false => {
                    if take < page.buffered || page.levels_left > 0 {
                        let values = count_eq(def, shape.max_def);
                        if values > 0 {
                            skip_leaf_values(
                                sink.family.as_mut(),
                                &mut page.pinned.get_mut().values,
                                values,
                            )?;
                        }
                        values
                    } else {
                        0
                    }
                }
            };
            Ok(())
        })?;
        Ok(at_max)
    }

    /// Takes the next `rows` complete buffered rows, reading values if `read`;
    /// returns `(levels, at_max)`.
    fn take_rows(&mut self, rows: usize, read: bool) -> Result<(usize, usize)> {
        let rows = rows.min(self.rep.ahead.ready());
        let Some(end) = rows
            .checked_sub(1)
            .and_then(|r| self.rep.row_end(self.rep.ahead.ends_head + r))
        else {
            return Ok((0, 0));
        };
        let levels = usize::try_from(end.at - self.rep.ahead.head_at()).unwrap_or(usize::MAX);
        let at_max = self.consume(levels, read, BufMode::Auto)?;
        let a = &mut self.rep.ahead;
        self.last.range = a.head..a.head + levels;
        a.head += levels;
        a.ends_head += rows;
        (a.base_bits, a.base_soft) = (end.bits, end.soft);
        *self.rows_left -= rows as u64;
        Ok((levels, at_max))
    }

    fn read(&mut self, n: usize) -> Result<(usize, usize, usize)> {
        let n = left(*self.rows_left, n);
        self.extend_ahead(n, Limit::NONE, true)?;
        let rows = n.min(self.rep.ahead.ready());
        let (levels, at_max) = self.take_rows(rows, true)?;
        Ok((levels, rows, at_max))
    }

    fn take_selected(&mut self, rows: usize) -> Result<usize> {
        let rows = rows.min(self.rep.ahead.ready());
        let Some(end) = rows
            .checked_sub(1)
            .and_then(|r| self.rep.row_end(self.rep.ahead.ends_head + r))
        else {
            return Ok(0);
        };
        let head = self.rep.ahead.head;
        let levels = usize::try_from(end.at - self.rep.ahead.head_at()).unwrap_or(usize::MAX);
        self.flush_span(head, head + levels, rows, true)?;
        let a = &mut self.rep.ahead;
        a.ends_head += rows;
        (a.base_bits, a.base_soft) = (end.bits, end.soft);
        *self.rows_left -= rows as u64;
        Ok(rows)
    }

    /// Processes `mask` in `SCAN_BLOCK`-level batches using `mask::eq(rep, 0)`
    /// row-boundary detection, projecting batched level bits to
    /// `DynValueDecoder::decode_masked` while skipping unselected gaps via
    /// [`Self::skip_stream`] and enforcing `max_row_bytes` on every surviving row.
    fn take_selected_mask(&mut self, mask: MaskSlice<'_>, max_row_bytes: u64) -> Result<usize> {
        let n = left(*self.rows_left, mask.len());
        if n == 0 {
            return Ok(0);
        }
        // Discard pre-scanned row ends and begin cleanly at `ahead.head` (a row boundary).
        let a = &mut self.rep.ahead;
        a.ends.clear();
        a.ends_head = 0;
        a.scanned = a.head;
        a.open = false;
        self.rep.rows_begun = self.num_rows - *self.rows_left;

        let safe_levels = if max_row_bytes == u64::MAX {
            usize::MAX
        } else {
            let max_bits = max_row_bytes.saturating_mul(8);
            let per_level = self.rep.tables.max_level_hard_bits().max(1);
            usize::try_from(max_bits.saturating_sub(ROW_END_BITS) / per_level).unwrap_or(usize::MAX)
        };
        let mut open_row_start_at = u64::MAX;
        let mut open_row_scanned_at = 0u64;
        let mut open_row_bits = ROW_END_BITS;

        let mut row = 0usize;
        let mut cur = self.rep.ahead.head;
        let mut walk = LevelWalk::new(cur);
        let mut est_lpr = 8usize;

        'outer: while row < n {
            if cur == self.rep.ahead.rep.len() {
                if walk.rows >= 4 {
                    est_lpr = ((cur - walk.start) / walk.rows).clamp(1, 64);
                }
                walk.flush(self, cur)?;
                let a = &mut self.rep.ahead;
                a.rep.clear();
                a.def.clear();
                a.head = 0;
                a.offset = self.rep.stream;
                cur = 0;
                walk.start = 0;

                // At a clean buffer boundary on an unselected run, skip sparse
                // omitted pages, whole OffsetIndex/V2 pages, or intra-page gaps
                // directly without unpacking levels into `ahead`.
                if !mask.bit(row) {
                    let gap = mask.leading_zeros_from(row).min(n - row);
                    if self.sink.pages.is_sparse() || gap >= 16 {
                        if self.rep.ahead.ended {
                            break 'outer;
                        }
                        let (starts, at_start) = self.skip_stream(gap)?;
                        self.rep.rows_begun += starts as u64;
                        if !self.sink.pages.is_sparse() {
                            self.rep.ahead.ended = !at_start;
                        }
                        self.rep.ahead.offset = self.rep.stream;
                        if at_start && self.rep.rows_begun >= self.num_rows {
                            return Err(too_many_rows(self.num_rows));
                        }
                        let skipped = starts.min(gap);
                        row += skipped;
                        if skipped < gap || row >= n {
                            break 'outer;
                        }
                        continue 'outer;
                    }
                }

                if self.rep.ahead.ended {
                    break 'outer;
                }
                let block_cap = match rows_before_zero_word(&mask, row, 512) {
                    Some(rows_to_gap) => rows_to_gap
                        .saturating_mul(est_lpr)
                        .saturating_add(est_lpr.saturating_mul(2))
                        .clamp(SPARSE_SCAN_BLOCK, SCAN_BLOCK),
                    None => SCAN_BLOCK,
                };
                while cur == self.rep.ahead.rep.len() {
                    if !self.decode_block(block_cap)? {
                        if !self.sink.pages.is_sparse() {
                            self.rep.ahead.ended = true;
                        }
                        break 'outer;
                    }
                }
            }

            if self.rep.ahead.rep[cur] != 0 {
                return Err(not_a_row_start(self.rep.ahead.rep[cur]));
            }
            self.rep.rows_begun += 1;
            if self.rep.rows_begun > self.num_rows {
                return Err(too_many_rows(self.num_rows));
            }

            let mut scan_pos = cur + 1;
            loop {
                let len = self.rep.ahead.rep.len();
                while scan_pos < len {
                    let rem = len - scan_pos;
                    let (mut zero_bits, chunk_len) = if rem >= SCAN_CHUNK {
                        let chunk: &[u8; SCAN_CHUNK] = self.rep.ahead.rep
                            [scan_pos..scan_pos + SCAN_CHUNK]
                            .try_into()
                            .expect("len >= SCAN_CHUNK");
                        (mask::eq(chunk, 0), SCAN_CHUNK)
                    } else {
                        let mut bits = 0u64;
                        for (j, &r) in self.rep.ahead.rep[scan_pos..len].iter().enumerate() {
                            if r == 0 {
                                bits |= 1u64 << j;
                            }
                        }
                        (bits, rem)
                    };
                    let base = scan_pos;
                    if chunk_len == SCAN_CHUNK
                        && zero_bits == u64::MAX
                        && row + SCAN_CHUNK < n
                        && self.rep.rows_begun + (SCAN_CHUNK as u64) <= self.num_rows
                        && safe_levels >= 1
                    {
                        let want0 = mask.bit(row);
                        if want0 && base - cur > safe_levels {
                            self.rep.check_row_hard_limit(cur, base, max_row_bytes)?;
                        }
                        walk.record_row(self, cur, base, want0)?;
                        row += 1;
                        const BULK: usize = SCAN_CHUNK - 1;
                        if base + BULK - walk.start > SCAN_BLOCK {
                            walk.flush(self, base)?;
                        }
                        let (raw_w, _) = mask.word_at(row);
                        let w63 = raw_w & ((1u64 << BULK) - 1);
                        if w63 != 0 {
                            or_bits_at(&mut walk.bits, base - walk.start, w63, BULK);
                            let ones = w63.count_ones() as usize;
                            walk.sel_rows += ones;
                            walk.sel_levels += ones;
                        }
                        walk.rows += BULK;
                        cur = base + BULK;
                        row += BULK;
                        self.rep.rows_begun += SCAN_CHUNK as u64;
                        scan_pos = base + SCAN_CHUNK;
                        continue;
                    }
                    while zero_bits != 0 {
                        let tz = zero_bits.trailing_zeros() as usize;
                        zero_bits &= zero_bits - 1;
                        let z = base + tz;
                        let want = mask.bit(row);
                        if want && z - cur > safe_levels {
                            self.rep.check_row_hard_limit(cur, z, max_row_bytes)?;
                        }
                        walk.record_row(self, cur, z, want)?;
                        cur = z;
                        row += 1;
                        if row == n {
                            break 'outer;
                        }
                        self.rep.rows_begun += 1;
                        if self.rep.rows_begun > self.num_rows {
                            return Err(too_many_rows(self.num_rows));
                        }
                    }
                    scan_pos = base + chunk_len;
                }

                if self.pages.back_row_bounded_complete() {
                    let want = mask.bit(row);
                    let row_end = self.rep.ahead.rep.len();
                    if want && row_end - cur > safe_levels {
                        self.rep.check_row_hard_limit(cur, row_end, max_row_bytes)?;
                    }
                    walk.record_row(self, cur, row_end, want)?;
                    cur = row_end;
                    row += 1;
                    continue 'outer;
                }

                walk.flush(self, cur)?;

                if self.rep.ahead.ended {
                    let want = mask.bit(row);
                    let row_end = self.rep.ahead.rep.len();
                    if want && row_end - cur > safe_levels {
                        self.rep.check_row_hard_limit(cur, row_end, max_row_bytes)?;
                    }
                    walk.record_row(self, cur, row_end, want)?;
                    cur = row_end;
                    row += 1;
                    break 'outer;
                }

                // Multi-block unselected row: discard its buffered prefix and
                // skip continuation levels via `skip_stream(0)` in O(1) memory.
                if !mask.bit(row) {
                    let open_levels = self.rep.ahead.rep.len() - cur;
                    if open_levels > 0 {
                        self.consume(open_levels, false, BufMode::Auto)?;
                    }
                    let a = &mut self.rep.ahead;
                    a.rep.clear();
                    a.def.clear();
                    a.head = 0;
                    a.offset = self.rep.stream;
                    cur = 0;
                    walk.start = 0;
                    let (starts, at_start) = self.skip_stream(0)?;
                    debug_assert_eq!(starts, 0);
                    self.rep.ahead.offset = self.rep.stream;
                    row += 1;
                    if !at_start {
                        if !self.sink.pages.is_sparse() {
                            self.rep.ahead.ended = true;
                        }
                        break 'outer;
                    }
                    if row >= n {
                        break 'outer;
                    }
                    continue 'outer;
                }

                // Multi-block selected row: drop consumed prefix and check
                // `max_row_bytes` incrementally before decoding more levels.
                if self.rep.ahead.head >= SCAN_BLOCK
                    && self.rep.ahead.head * 2 >= self.rep.ahead.rep.len()
                {
                    let a = &mut self.rep.ahead;
                    let drop = a.head;
                    a.rep.drain(..drop);
                    a.def.drain(..drop);
                    a.offset += drop as u64;
                    a.head = 0;
                    cur -= drop;
                    walk.start -= drop;
                }
                if max_row_bytes != u64::MAX {
                    let row_start_at = self.rep.ahead.offset + cur as u64;
                    if open_row_start_at != row_start_at {
                        open_row_start_at = row_start_at;
                        open_row_scanned_at = row_start_at;
                        open_row_bits = ROW_END_BITS;
                    }
                    let scan_from = usize::try_from(open_row_scanned_at - self.rep.ahead.offset)
                        .expect("open_row_scanned_at >= ahead.offset");
                    let row_end = self.rep.ahead.rep.len();
                    let costs = self.rep.costs();
                    for (&r, &d) in self.rep.ahead.rep[scan_from..row_end]
                        .iter()
                        .zip(&self.rep.ahead.def[scan_from..row_end])
                    {
                        open_row_bits = open_row_bits.saturating_add(costs.level(r, d));
                    }
                    open_row_scanned_at = self.rep.ahead.offset + row_end as u64;
                    let page_bits = self.pages.total_held_bits();
                    let est = open_row_bits.saturating_add(page_bits).div_ceil(8);
                    if est > max_row_bytes {
                        return Err(row_too_large_leaf(est, max_row_bytes));
                    }
                }

                let prev_len = self.rep.ahead.rep.len();
                let cont_cap = if prev_len - cur < SCAN_BLOCK / 2
                    && let Some(rows_to_gap) = rows_before_zero_word(&mask, row, 128)
                    && rows_to_gap <= 64
                {
                    rows_to_gap
                        .saturating_mul(est_lpr)
                        .saturating_add(est_lpr.saturating_mul(2))
                        .clamp(SPARSE_SCAN_BLOCK, SCAN_BLOCK)
                } else {
                    SCAN_BLOCK
                };
                let mut got_more = false;
                while self.rep.ahead.rep.len() == prev_len {
                    if !self.decode_block(cont_cap)? {
                        if !self.sink.pages.is_sparse() {
                            self.rep.ahead.ended = true;
                        }
                        break;
                    }
                    if self.rep.ahead.rep.len() > prev_len {
                        got_more = true;
                    }
                }
                if !got_more {
                    let want = mask.bit(row);
                    let row_end = self.rep.ahead.rep.len();
                    if want && row_end - cur > safe_levels {
                        self.rep.check_row_hard_limit(cur, row_end, max_row_bytes)?;
                    }
                    walk.record_row(self, cur, row_end, want)?;
                    cur = row_end;
                    row += 1;
                    break 'outer;
                }
                scan_pos = prev_len;
            }
        }

        walk.flush(self, cur)?;
        *self.rows_left -= row as u64;
        self.rep.rows_begun = self.num_rows - *self.rows_left;
        let new_head_at = self.rep.ahead.head_at();
        let future_pages = self.pages.future_held_bits(new_head_at);
        let a = &mut self.rep.ahead;
        a.scanned = a.head;
        a.open = false;
        a.ends.clear();
        a.ends_head = 0;
        a.base_bits = a.bits;
        a.base_soft = a.soft;
        a.bits = a.bits.saturating_add(future_pages);
        a.soft = a.soft.saturating_add(future_pages);
        Ok(row)
    }

    /// Skips levels directly in the page stream past the buffer up to the
    /// start of row `rows`, returning `(rows_started, stopped_at_row_start)`.
    fn skip_stream(&mut self, rows: usize) -> Result<(usize, bool)> {
        let base_row = self.rep.rows_begun;
        let mut starts = 0;
        loop {
            let front = {
                let Self {
                    pages,
                    sink,
                    shape,
                    selected,
                    num_rows,
                    rep,
                    ..
                } = self;
                let family = sink.family.as_mut();
                let mut stream = PageStream {
                    pages: &mut sink.pages,
                    dictionary: &mut sink.dictionary,
                };
                pages.ensure_front_page_or_gap(
                    &mut stream,
                    (base_row, rows),
                    &mut starts,
                    CursorProgress::Repeated {
                        stream: &mut rep.stream,
                        fresh: &mut rep.fresh,
                        num_rows: *num_rows,
                    },
                    |header, _, rem| {
                        // Prefer authoritative Data Page v2 `num_rows`; Data
                        // Page v1 falls back to validated `OffsetIndex` counts.
                        let page_rows = match header.kind {
                            DataKind::V2 { num_rows, .. } => Some(num_rows as usize),
                            DataKind::V1 { .. } => {
                                header.location.map(|loc| loc.row_count as usize)
                            }
                        };
                        page_rows.filter(|&pr| pr <= rem)
                    },
                    |stream, header, pos| {
                        open_leaf_page(stream, family, shape, selected, header, pos)
                    },
                )?
            };
            match front {
                FrontPage::Ready => {}
                FrontPage::Eof => {
                    let at_start =
                        self.sink.pages.is_sparse() && base_row + (starts as u64) < self.num_rows;
                    return Ok((starts, at_start));
                }
                FrontPage::ReachedTarget => {
                    let at_start = base_row + (starts as u64) < self.num_rows;
                    return Ok((starts, at_start));
                }
            }

            let fresh = std::mem::replace(&mut self.rep.fresh, false);
            let Some(page) = self.pages.front_mut() else {
                return Ok((starts, false));
            };
            let decoders = page.pinned.get_mut();
            if fresh {
                let mut first = Vec::new();
                decoders.rep.clone().decode(1, &mut first)?;
                if let Some(&r) = first.first().filter(|&&r| r != 0) {
                    return Err(not_a_row_start(r));
                }
            }
            debug_assert_eq!(page.buffered, 0);
            let skip = decoders.rep.skip_rows(rows - starts, page.levels_left)?;
            starts += skip.rows;
            page.levels_left -= skip.levels;
            self.rep.stream += skip.levels as u64;
            if page.levels_left > 0 {
                let values = decoders.def.count_max(skip.levels)?;
                if values > 0 {
                    skip_leaf_values(self.sink.family.as_mut(), &mut decoders.values, values)?;
                }
            }
            if skip.at_row_start
                || (page.row_bounded
                    && page.levels_left == 0
                    && starts == rows
                    && self.rep.rows_begun + (starts as u64) < self.num_rows)
            {
                if !skip.at_row_start {
                    self.rep.fresh = true;
                }
                return Ok((starts, true));
            }
        }
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        let n = left(*self.rows_left, n);
        if n == 0 {
            return Ok(0);
        }
        if (self.rep.ahead.head >= self.rep.ahead.rep.len() / 2
            && self.rep.ahead.rep.len() >= SCAN_BLOCK)
            || (self.rep.ahead.ends_head >= self.rep.ahead.ends.len() / 2
                && self.rep.ahead.ends.len() >= 256)
        {
            self.rep.compact(self.last);
        }
        let mut fast_passed = None;
        if self.rep.ahead.scanned < self.rep.ahead.rep.len() && self.rep.ahead.ready() < n {
            let unscanned = &self.rep.ahead.rep[self.rep.ahead.scanned..];
            if self.rep.ahead.open || unscanned[0] == 0 {
                let starts = count_eq(unscanned, 0);
                let total_in_ahead =
                    self.rep.ahead.ready() + usize::from(self.rep.ahead.open) + starts;
                if total_in_ahead < n && self.rep.rows_begun + (starts as u64) <= self.num_rows {
                    self.rep.rows_begun += starts as u64;
                    fast_passed = Some(total_in_ahead);
                }
            }
        }
        let passed = if let Some(passed) = fast_passed {
            passed
        } else {
            while self.rep.ahead.scanned < self.rep.ahead.rep.len() && self.rep.ahead.ready() < n {
                self.rep.scan(n, u64::MAX, u64::MAX, self.num_rows)?;
            }
            if self.rep.ahead.open
                && self.rep.ahead.scanned == self.rep.ahead.rep.len()
                && self.pages.back_row_bounded_complete()
            {
                self.rep.ahead.close_open_row();
            }
            let ready = self.rep.ahead.ready();
            if n <= ready {
                self.take_rows(n, false)?;
                return Ok(n);
            }
            ready + usize::from(self.rep.ahead.open)
        };

        let ended = self.rep.ahead.ended;
        let remaining = self.rep.ahead.rep.len() - self.rep.ahead.head;
        self.consume(remaining, false, BufMode::Auto)?;
        let a = &mut self.rep.ahead;
        a.rep.clear();
        a.def.clear();
        a.ends.clear();
        (a.head, a.scanned, a.ends_head, a.open) = (0, 0, 0, false);
        let (passed, cut) = if ended {
            (passed, false)
        } else {
            let (starts, at_start) = self.skip_stream(n - passed)?;
            self.rep.rows_begun += starts as u64;
            self.rep.ahead.ended = !at_start;
            (passed + starts, at_start)
        };
        let a = &mut self.rep.ahead;
        a.offset = self.rep.stream;
        (a.base_bits, a.base_soft) = (a.bits, a.soft);
        if cut && self.rep.rows_begun >= self.num_rows {
            return Err(too_many_rows(self.num_rows));
        }
        let passed = passed.min(n);
        *self.rows_left -= passed as u64;
        Ok(passed)
    }
}

impl LevelWalkSink for RepeatedCtx<'_> {
    fn flush_block(&mut self, block: LevelBlock, bits: &mut [u64; SCAN_BLOCK / 64]) -> Result<()> {
        if block.end <= block.start {
            return Ok(());
        }
        let levels = block.end - block.start;
        debug_assert_eq!(self.rep.ahead.head, block.start);
        debug_assert!(levels <= SCAN_BLOCK);
        let used_words = levels.div_ceil(64);

        if block.sel_rows == 0 {
            self.consume(levels, false, BufMode::Auto)?;
            self.rep.ahead.head = block.end;
            return Ok(());
        }
        if block.sel_rows == block.rows {
            bits[..used_words].fill(0);
            return self.flush_span(block.start, block.end, block.rows, true);
        }

        let end_at = self.rep.ahead.offset + block.end as u64;
        let page_bytes = self.selected.charge_pages(self.pages, end_at);
        let max_def = self.shape.max_def;
        let buf_mode = self.selected.buf_mode;
        let prefer_cached = !self.selected.compact_views;
        let level_mask = MaskSlice::from_words(&bits[..used_words], levels);

        pack_levels(
            &self.rep.ahead.rep[block.start..block.end],
            (max_def > 0).then(|| &self.rep.ahead.def[block.start..block.end]),
            &bits[..used_words],
            block.sel_levels,
            &mut self.selected.rep,
            &mut self.selected.def,
        );

        let mut at_max = 0usize;
        let Self {
            pages,
            rep,
            shape,
            sink,
            scratch,
            ..
        } = self;
        pages.for_each_buffered_slice(block.start, block.end, |page, at, take| {
            let is_page_tail = take == page.buffered && page.levels_left == 0;
            let rel_start = at - block.start;
            let extent = PageExtent::classify(
                SelectionView::from_mask_slice(level_mask),
                rel_start,
                take,
                is_page_tail,
                false,
                true,
            );
            let def_slice = rep.ahead.def.get(at..at + take).unwrap_or_default();

            match extent.mask {
                ExtentMask::Hole => {
                    if !extent.is_page_tail {
                        let values = if max_def == 0 {
                            take
                        } else {
                            count_eq(def_slice, max_def)
                        };
                        if values > 0 {
                            skip_leaf_values(
                                sink.family.as_mut(),
                                &mut page.pinned.get_mut().values,
                                values,
                            )?;
                        }
                    }
                }
                ExtentMask::Full => {
                    let mut values_sink = sink.as_sink(prefer_cached, buf_mode, true);
                    at_max += take_values(page, take, def_slice, shape, &mut values_sink)?;
                }
                ExtentMask::Masked {
                    active: active_lmask,
                    ..
                } => {
                    let active_t = active_lmask.len();
                    let active_def = if def_slice.is_empty() || active_t == take {
                        def_slice
                    } else {
                        &def_slice[..active_t]
                    };
                    let def = (max_def > 0).then_some(active_def);
                    let mut values_sink = sink.as_sink(prefer_cached, buf_mode, true);
                    at_max += decode_masked_page_slice(
                        page,
                        active_lmask,
                        def,
                        shape,
                        scratch,
                        &mut values_sink,
                    )?;
                }
                ExtentMask::Runs { .. } => {
                    unreachable!("PageExtent::classify with clustered=false never yields Runs")
                }
            }
            Ok(())
        })?;

        bits[..used_words].fill(0);
        self.selected.record_repeated(
            (block.sel_levels, at_max, block.sel_rows),
            page_bytes,
            self.rep.value_bits,
            self.shape,
        );
        self.rep.ahead.head = block.end;
        Ok(())
    }

    fn flush_span(&mut self, start: usize, end: usize, rows: usize, selected: bool) -> Result<()> {
        if end <= start {
            return Ok(());
        }
        let levels = end - start;
        debug_assert_eq!(self.rep.ahead.head, start);
        if selected {
            let end_at = self.rep.ahead.offset + end as u64;
            let page_bytes = self.selected.charge_pages(self.pages, end_at);
            let at_max = self.consume(levels, true, self.selected.buf_mode)?;
            self.selected
                .rep
                .extend_from_slice(&self.rep.ahead.rep[start..end]);
            if self.shape.max_def > 0 {
                self.selected
                    .def
                    .extend_from_slice(&self.rep.ahead.def[start..end]);
            }
            self.selected.record_repeated(
                (levels, at_max, rows),
                page_bytes,
                self.rep.value_bits,
                self.shape,
            );
        } else {
            self.consume(levels, false, BufMode::Auto)?;
        }
        self.rep.ahead.head = end;
        Ok(())
    }
}

/// Reader of a leaf column chunk of a nested field driven by a
/// [`DynValueDecoder`].
pub(crate) struct NestedLeaf {
    sink: LeafSinkState,
    shape: LeafShape,
    pages: PageQueue,
    cursor: LeafCursor,
    selected: SelectedWindow,
    scratch: MaskedScratch,
    last: LastLevels,
    num_rows: u64,
    rows_left: u64,
    decoded: u64,
}

impl NestedLeaf {
    pub(crate) fn new(
        pages: Pages,
        rows: u64,
        shape: LeafShape,
        family: Box<dyn DynValueDecoder>,
    ) -> Self {
        let value_bits = shape.cost.value.min(MAX_LEVEL_BITS);
        let cursor = if shape.list_defs.is_empty() {
            let base = shape.cost.base.min(MAX_LEVEL_BITS);
            let by_rep0 = shape
                .cost
                .by_rep
                .first()
                .copied()
                .unwrap_or(0)
                .min(MAX_LEVEL_BITS);
            let max_def = usize::from(shape.max_def);
            let row_bits = (0..=max_def)
                .map(|d| {
                    let bd = shape
                        .cost
                        .by_def
                        .get(d)
                        .copied()
                        .unwrap_or(0)
                        .min(MAX_LEVEL_BITS);
                    let vb = if d == max_def { value_bits } else { 0 };
                    base + bd.saturating_sub(by_rep0) + vb
                })
                .max()
                .unwrap_or(base);
            LeafCursor::Flat(FlatCursor {
                row_bits,
                cursor_row: 0,
                def: Vec::new(),
            })
        } else {
            let tables = shape.tables.clone().unwrap_or_else(|| {
                Arc::new(CostTables::new(
                    shape.max_def,
                    &shape.list_defs,
                    &shape.cost,
                ))
            });
            LeafCursor::Repeated(Box::new(RepeatedCursor {
                tables,
                value_bits,
                ahead: Ahead::default(),
                rows_begun: 0,
                stream: 0,
                fresh: true,
                prev_def: 0,
            }))
        };
        Self {
            sink: LeafSinkState {
                pages,
                family,
                dictionary: Dictionary::new(),
                selected_dict: PendingSparseDict::default(),
                scratch: BitBufferBuilder::new(0),
                batch: Batch::default(),
            },
            shape,
            pages: PageQueue::new(),
            cursor,
            selected: SelectedWindow::new(rows),
            scratch: MaskedScratch::new(),
            last: LastLevels::default(),
            num_rows: rows,
            rows_left: rows,
            decoded: 0,
        }
    }

    #[inline(always)]
    fn cursor_mut(&mut self) -> CursorCtx<'_> {
        let Self {
            sink,
            shape,
            pages,
            cursor,
            selected,
            scratch,
            last,
            num_rows,
            rows_left,
            decoded,
        } = self;
        match cursor {
            LeafCursor::Flat(flat) => CursorCtx::Flat(FlatCtx {
                pages,
                sink,
                shape,
                selected,
                scratch,
                last,
                rows_left,
                decoded,
                flat,
            }),
            LeafCursor::Repeated(rep) => CursorCtx::Repeated(RepeatedCtx {
                pages,
                sink,
                shape,
                selected,
                scratch,
                last,
                num_rows: *num_rows,
                rows_left,
                decoded,
                rep,
            }),
        }
    }

    /// Decodes levels ahead until the next `rows` rows (at most those left)
    /// are whole in the buffer or the chunk ends (`true`), or until the bytes
    /// held ([`Self::held`]) exceed `limit` (`false`). A non-repeated leaf
    /// holds every row immediately.
    #[cfg(test)]
    pub(crate) fn extend(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        match self.cursor_mut() {
            CursorCtx::Repeated(mut ctx) => ctx.extend_ahead(rows, limit, true),
            CursorCtx::Flat(_) => Ok(true),
        }
    }

    /// Prepares the leaf for a selective read spanning `window_rows` rows with
    /// `selected_rows` active rows.
    pub(crate) fn begin_selected(
        &mut self,
        compact_views: bool,
        selected_rows: usize,
        window_rows: usize,
    ) {
        let all_max = matches!(self.cursor, LeafCursor::Flat(_)) && self.shape.max_def > 0;
        self.selected.begin(
            all_max,
            compact_views,
            selected_rows,
            window_rows,
            self.rows_left,
        );
        self.sink.selected_dict.clear();
        if let LeafCursor::Repeated(rep) = &mut self.cursor {
            rep.compact(&mut self.last);
        }
    }

    /// Extends lookahead levels during a selective read, starting with smaller
    /// level blocks when `sparse` is set.
    pub(crate) fn extend_selected(
        &mut self,
        rows: usize,
        limit: Limit,
        sparse: bool,
    ) -> Result<bool> {
        match self.cursor_mut() {
            CursorCtx::Repeated(mut ctx) => ctx.extend_ahead_with_block(
                rows,
                limit,
                false,
                if sparse {
                    SPARSE_SCAN_BLOCK
                } else {
                    SCAN_BLOCK
                },
            ),
            CursorCtx::Flat(_) => Ok(true),
        }
    }

    /// Commits the next `rows` surviving rows into the current selective batch
    /// and returns how many rows were taken.
    pub(crate) fn take_selected(&mut self, rows: usize) -> Result<usize> {
        match self.cursor_mut() {
            CursorCtx::Repeated(mut ctx) => ctx.take_selected(rows),
            CursorCtx::Flat(mut ctx) => ctx.take_selected(rows),
        }
    }

    /// Processes `mask` in a batched leaf-local pass, skipping unselected rows
    /// and appending surviving rows into the current selective batch while
    /// enforcing `max_row_bytes` on every surviving row; returns total input
    /// rows consumed (`<= mask.len()`).
    pub(crate) fn take_selected_mask(
        &mut self,
        mask: MaskSlice<'_>,
        max_row_bytes: u64,
    ) -> Result<usize> {
        match self.cursor_mut() {
            CursorCtx::Repeated(mut ctx) => ctx.take_selected_mask(mask, max_row_bytes),
            CursorCtx::Flat(mut ctx) => ctx.take_selected_mask(mask),
        }
    }

    /// Estimated retained bytes accumulated in the current selective batch.
    pub(crate) fn selected_bytes(&self) -> u64 {
        self.selected.retained_bytes
    }

    /// Finalizes the current selective batch into `out` and exposes its
    /// accumulated levels through [`Self::levels`].
    pub(crate) fn finish_selected(&mut self, out: &mut LeafBatch) -> Result<()> {
        let retain_cursor = self.rows_left > 0;
        self.sink
            .flush_dict(!self.selected.compact_views, retain_cursor)?;
        self.last
            .set_counts(self.selected.len, self.selected.at_max);
        let (len, nulls) = self.sink.batch.take_ir();
        let nulls = nulls.filter(|_| self.shape.nullable);
        let values = if self.selected.compact_views {
            self.sink.family.finish_selected_ir(nulls)?
        } else {
            self.sink.family.finish_ir(nulls)?
        };
        debug_assert_eq!(values.len(), len);
        *out = LeafBatch {
            rows: self.selected.rows,
            values: Some(values),
        };
        Ok(())
    }

    /// Compacts consumed levels and row ends out of the lookahead buffer.
    pub(crate) fn compact_ahead(&mut self) {
        if let LeafCursor::Repeated(rep) = &mut self.cursor {
            rep.compact(&mut self.last);
        }
    }

    /// Whether this leaf has lists above it (`max_rep > 0`).
    pub(crate) fn is_repeated(&self) -> bool {
        matches!(self.cursor, LeafCursor::Repeated(_))
    }

    /// Whether this leaf is backed by sparse `OffsetIndex`-selected pages.
    pub(crate) fn is_sparse(&self) -> bool {
        self.sink.pages.is_sparse()
    }

    /// Rows currently whole and ready to read without decoding further levels.
    pub(crate) fn ready(&self) -> usize {
        match &self.cursor {
            LeafCursor::Repeated(rep) => rep.ahead.ready(),
            LeafCursor::Flat(_) => usize::try_from(self.rows_left).unwrap_or(usize::MAX),
        }
    }

    /// Estimated bytes held ahead across buffered levels and loaded pages,
    /// including estimated byte-array value bytes when `values` is true.
    pub(crate) fn held(&self, values: bool) -> u64 {
        match &self.cursor {
            LeafCursor::Repeated(rep) => rep.held(&self.pages, &self.selected, values),
            LeafCursor::Flat(_) => 0,
        }
    }

    /// Estimated hard bytes (excluding value bytes) of the next row, including
    /// pages charged to it and any carried front page.
    pub(crate) fn first_row(&self) -> u64 {
        match &self.cursor {
            LeafCursor::Repeated(rep) => rep.first_row(&self.pages, &self.selected),
            LeafCursor::Flat(_) => 0,
        }
    }

    /// Estimated bytes of the next `rows` rows (at most [`Self::ready`]),
    /// value bytes included, plus the carried page charge if any.
    pub(crate) fn bytes(&self, rows: usize) -> u64 {
        match &self.cursor {
            LeafCursor::Repeated(rep) => rep.bytes(&self.pages, &self.selected, rows),
            LeafCursor::Flat(flat) => (rows as u64).saturating_mul(flat.row_bits).div_ceil(8),
        }
    }

    /// Reads up to `n` whole rows into `out`.
    pub(crate) fn read(&mut self, n: usize, out: &mut LeafBatch) -> Result<()> {
        self.selected.deactivate();
        let (levels, rows, at_max) = match self.cursor_mut() {
            CursorCtx::Repeated(mut ctx) => ctx.read(n)?,
            CursorCtx::Flat(mut ctx) => {
                let (rows, at_max) = ctx.read(n)?;
                (rows, rows, at_max)
            }
        };
        self.sink.flush_dict(true, false)?;
        self.last.set_counts(levels, at_max);
        let (len, nulls) = self.sink.batch.take_ir();
        let nulls = nulls.filter(|_| self.shape.nullable);
        let values = self.sink.family.finish_ir(nulls)?;
        debug_assert_eq!(values.len(), len);
        *out = LeafBatch {
            rows,
            values: Some(values),
        };
        Ok(())
    }

    /// Levels of the last read.
    pub(crate) fn levels(&self) -> LeafLevels<'_> {
        let has_def = self.shape.max_def > 0;
        let (def, rep) = if self.selected.active {
            let def = if has_def && !self.selected.all_max {
                self.selected.def.as_slice()
            } else {
                &[]
            };
            let rep = match &self.cursor {
                LeafCursor::Repeated(_) => self.selected.rep.as_slice(),
                LeafCursor::Flat(_) => &[],
            };
            (def, rep)
        } else {
            let range = self.last.range.clone();
            match &self.cursor {
                LeafCursor::Repeated(cursor) => {
                    let def = if has_def {
                        cursor.ahead.def.get(range.clone()).unwrap_or_default()
                    } else {
                        &[]
                    };
                    let rep = cursor.ahead.rep.get(range).unwrap_or_default();
                    (def, rep)
                }
                LeafCursor::Flat(cursor) => {
                    let def = if has_def {
                        cursor.def.get(range).unwrap_or_default()
                    } else {
                        &[]
                    };
                    let rep: &[u8] = &[];
                    (def, rep)
                }
            }
        };
        LeafLevels {
            def,
            rep,
            len: self.last.len,
            at_max: self.last.at_max,
        }
    }

    /// Skips up to `n` rows without buffering skipped levels past those already
    /// ahead, returning the count skipped. Unloaded pages spanned wholly by the
    /// skip are not decompressed.
    ///
    /// # Known limit
    ///
    /// A Data Page v2 of a column with repetition is skipped whole based on its
    /// header `num_rows` (matching `arrow-rs`): an inaccurate header shifts
    /// this leaf relative to siblings until a shared nullable node, list, or
    /// chunk-end row count mismatch detects it.
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        match self.cursor_mut() {
            CursorCtx::Repeated(mut ctx) => ctx.skip(n),
            CursorCtx::Flat(mut ctx) => ctx.skip(n),
        }
    }

    /// Rows of the row group not read or skipped yet.
    pub(crate) fn rows_left(&self) -> u64 {
        self.rows_left
    }

    /// Returns and resets page-level counters accumulated since the last call.
    pub(crate) fn take_page_metrics(&mut self) -> PageMetrics {
        self.sink.pages.take_metrics()
    }

    /// Appends additional sparse data pages to an open [`Pages::try_new_sparse`] reader.
    pub(crate) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.sink.pages.extend_pages(pages);
    }

    /// Records pages omitted before reaching this reader.
    pub(crate) fn record_pages_skipped(&mut self, count: u64) {
        self.sink.pages.record_pages_skipped(count);
    }

    /// Levels decoded so far, used by unit tests to measure work.
    #[cfg(test)]
    pub(crate) fn decoded(&self) -> u64 {
        self.decoded
    }

    /// Active length and capacity of the level buffer, used by unit tests.
    #[cfg(test)]
    pub(crate) fn ahead_buffer(&self) -> (usize, usize) {
        match &self.cursor {
            LeafCursor::Repeated(rep) => (
                rep.ahead.rep.len().max(rep.ahead.def.len()),
                rep.ahead.rep.capacity().max(rep.ahead.def.capacity()),
            ),
            LeafCursor::Flat(flat) => (flat.def.len(), flat.def.capacity()),
        }
    }
}

/// Masked value decode shared by non-repeated and repeated nested leaves.
/// Returns [`MaskedStep::Done`] if handled or [`MaskedStep::Fallback`] without
/// modifying value-stream state so the caller can fall back to per-run decoding.
fn dispatch_masked_values(
    page: &mut LeafPage,
    mask: &ValueMask<'_>,
    scratch_keys: &mut Vec<u32>,
    sink: &mut ValuesSink<'_>,
) -> Result<MaskedStep> {
    let total_vals = mask.vals.len();
    let sel_vals = mask.vals.selected();
    let total_slots = mask.slots.as_ref().map_or(sel_vals, |s| s.len);
    if total_slots == 0 {
        debug_assert_eq!(sel_vals, 0);
        if total_vals > 0 {
            skip_leaf_values(sink.family, &mut page.pinned.get_mut().values, total_vals)?;
        }
        return Ok(MaskedStep::Done(0));
    }
    let total = sink
        .batch
        .len()
        .saturating_add(sink.selected_dict.len())
        .saturating_add(total_slots);
    if total > sink.family.max_rows() {
        return Err(too_large(total));
    }
    let (decoders, buffer) = page.pinned.split_mut();
    match &mut decoders.values {
        LeafValues::DictKeys { indices, dict_len } => {
            if sel_vals == 0 {
                if total_vals > 0 {
                    indices.skip(total_vals)?;
                }
                sink.selected_dict.push_nulls(total_slots);
            } else {
                let mut pos = 0usize;
                for run in mask.vals.runs_in(0, total_vals) {
                    if run.start > pos {
                        indices.skip(run.start - pos)?;
                    }
                    indices.decode_checked(
                        run.end - run.start,
                        *dict_len,
                        &mut sink.selected_dict.keys,
                    )?;
                    pos = run.end;
                }
                if pos < total_vals {
                    indices.skip(total_vals - pos)?;
                }
                match &mask.slots {
                    None => sink.selected_dict.push_valid(total_slots),
                    Some(slots) => sink.selected_dict.push_bits(slots.bits, slots.len),
                }
            }
            Ok(MaskedStep::Done(sel_vals))
        }
        LeafValues::Materialized(values) => {
            sink.selected_dict.flush(
                sink.family,
                sink.pages,
                sink.dictionary,
                sink.batch,
                sink.prefer_cached,
                sink.retain_cursor,
            )?;
            sink.family.reserve(total_slots)?;
            sink.batch.reserve(total_slots)?;
            if sel_vals == 0 {
                if total_vals > 0 {
                    sink.family.skip(values.as_mut(), total_vals)?;
                }
                sink.family.nulls(total_slots)?;
                sink.batch.null(total_slots);
                return Ok(MaskedStep::Done(0));
            }
            let page_ctl = PageCtl {
                buffer,
                values_start: page.values_start,
                id: page.id,
                rows_left: page.buffered + page.levels_left,
                buf_mode: sink.buf_mode,
            };
            if sel_vals == total_vals {
                match &mask.slots {
                    None => {
                        let t = sink.family.dense(values.as_mut(), &page_ctl, total_slots)?;
                        if t < total_slots {
                            return Err(too_large(total));
                        }
                        sink.batch.valid(total_slots);
                    }
                    Some(slots) => {
                        let t = sink.family.spaced(values.as_mut(), &page_ctl, slots)?;
                        if t < total_slots {
                            return Err(too_large(total));
                        }
                        sink.batch.bits(slots.bits, slots.len, slots.valid);
                    }
                }
                return Ok(MaskedStep::Done(sel_vals));
            }
            let mut ctl = DecodeCtl {
                page: &page_ctl,
                scratch_keys,
                batch: sink.batch,
            };
            match sink.family.decode_masked(values.as_mut(), mask, &mut ctl)? {
                MaskedStep::Done(taken) if taken < sel_vals => Err(too_large(total)),
                step => Ok(step),
            }
        }
    }
}

/// Projects `active_mask` (using `def` when levels are not guaranteed all-max)
/// into value coordinates, dispatches [`dispatch_masked_values`], and falls
/// back to per-run skipping and decoding when no masked fast path applies.
/// Returns the count of selected values at `max_def`.
fn decode_masked_page_slice(
    page: &mut LeafPage,
    active_mask: MaskSlice<'_>,
    def: Option<&[u8]>,
    shape: &LeafShape,
    scratch: &mut MaskedScratch,
    sink: &mut ValuesSink<'_>,
) -> Result<usize> {
    let active_len = active_mask.len();
    let (val_mask, sel_vals) = match def {
        None => (
            ValueMask {
                vals: active_mask,
                slots: None,
            },
            active_mask.selected(),
        ),
        Some(def_slice) => {
            let proj = project_mask(
                def_slice,
                &active_mask,
                shape.max_def,
                shape.slot_def(),
                &mut scratch.value_mask_words,
                &mut scratch.slot_val_bits,
            );
            (
                ValueMask {
                    vals: MaskSlice::from_words(&scratch.value_mask_words, proj.total_vals),
                    slots: (!proj.all_slots_valid).then(|| Slots {
                        bits: scratch.slot_val_bits.as_slice(),
                        len: proj.total_slots,
                        valid: proj.sel_vals,
                    }),
                },
                proj.sel_vals,
            )
        }
    };
    let step = dispatch_masked_values(page, &val_mask, &mut scratch.keys, sink)?;
    if matches!(step, MaskedStep::Fallback) {
        let max_def = shape.max_def;
        let mut pos = 0usize;
        for run in active_mask.runs_in(0, active_len) {
            if run.start > pos {
                let skip_vals = match def {
                    None => run.start - pos,
                    Some(def_slice) => count_eq(&def_slice[pos..run.start], max_def),
                };
                if skip_vals > 0 {
                    skip_leaf_values(sink.family, &mut page.pinned.get_mut().values, skip_vals)?;
                }
            }
            let run_end = run.end;
            let run_len = run_end - run.start;
            match def {
                // `def == None` also covers `shape.max_def > 0` after `skip_max_runs`
                // proved every level equals `max_def`, so emit slots directly.
                None => emit_page_slots(page, run_len, run_len, sink)?,
                Some(def_slice) => {
                    take_values(page, run_len, &def_slice[run], shape, sink)?;
                }
            }
            pos = run_end;
        }
        if pos < active_len {
            let skip_vals = match def {
                None => active_len - pos,
                Some(def_slice) => count_eq(&def_slice[pos..active_len], max_def),
            };
            if skip_vals > 0 {
                skip_leaf_values(sink.family, &mut page.pinned.get_mut().values, skip_vals)?;
            }
        }
    }
    Ok(sel_vals)
}

/// Decodes `take` contiguous rows from the front page of a non-repeated leaf
/// into `sink`, updating `all_max`, appending definition levels to `def_buf`
/// once a non-max level appears (backfilling `prefix_len` prior max levels),
/// decrementing `page.levels_left`, and returning the valid count.
fn take_flat_from_front(
    page: &mut LeafPage,
    take: usize,
    shape: &LeafShape,
    all_max: &mut bool,
    prefix_len: usize,
    def_buf: &mut Vec<u8>,
    sink: &mut ValuesSink<'_>,
) -> Result<usize> {
    let max_def = shape.max_def;
    let valid = if *all_max {
        let k = page.pinned.get_mut().def.skip_max_runs(take)?;
        if k == take {
            emit_page_slots(page, take, take, sink)?;
            take
        } else {
            def_buf.resize(prefix_len + k, max_def);
            page.pinned.get_mut().def.decode(take - k, def_buf)?;
            *all_max = false;
            take_values(page, take, &def_buf[prefix_len..], shape, sink)?
        }
    } else {
        let at = def_buf.len();
        if max_def > 0 {
            page.pinned.get_mut().def.decode(take, def_buf)?;
        }
        let def = def_buf.get(at..).unwrap_or_default();
        take_values(page, take, def, shape, sink)?
    };
    page.levels_left -= take;
    Ok(valid)
}

/// Emits `slots` slots (of which `valid` are non-null, with mixed slot
/// validity already populated in `sink.scratch`) from `page` into `sink`.
fn emit_page_slots(
    page: &mut LeafPage,
    slots: usize,
    valid: usize,
    sink: &mut ValuesSink<'_>,
) -> Result<()> {
    if slots == 0 {
        return Ok(());
    }
    let total = sink
        .batch
        .len()
        .saturating_add(sink.selected_dict.len())
        .saturating_add(slots);
    if total > sink.family.max_rows() {
        return Err(too_large(total));
    }
    let (decoders, buffer) = page.pinned.split_mut();
    match &mut decoders.values {
        LeafValues::DictKeys { indices, dict_len } => {
            if valid == slots {
                indices.decode_checked(slots, *dict_len, &mut sink.selected_dict.keys)?;
                sink.selected_dict.push_valid(slots);
            } else if valid == 0 {
                sink.selected_dict.push_nulls(slots);
            } else {
                indices.decode_checked(valid, *dict_len, &mut sink.selected_dict.keys)?;
                sink.selected_dict.push_bits(sink.scratch.as_slice(), slots);
            }
        }
        LeafValues::Materialized(values) => {
            sink.selected_dict.flush(
                sink.family,
                sink.pages,
                sink.dictionary,
                sink.batch,
                sink.prefer_cached,
                sink.retain_cursor,
            )?;
            sink.family.reserve(slots)?;
            sink.batch.reserve(slots)?;
            let page_ctl = PageCtl {
                buffer,
                values_start: page.values_start,
                id: page.id,
                rows_left: page.buffered + page.levels_left,
                buf_mode: sink.buf_mode,
            };
            if valid == slots {
                let t = sink.family.dense(values.as_mut(), &page_ctl, slots)?;
                if t < slots {
                    return Err(too_large(total));
                }
                sink.batch.valid(slots);
            } else if valid == 0 {
                sink.family.nulls(slots)?;
                sink.batch.null(slots);
            } else {
                let bits = Slots {
                    bits: sink.scratch.as_slice(),
                    len: slots,
                    valid,
                };
                let t = sink.family.spaced(values.as_mut(), &page_ctl, &bits)?;
                if t < slots {
                    return Err(too_large(total));
                }
                sink.batch.bits(sink.scratch.as_slice(), slots, valid);
            }
        }
    }
    Ok(())
}

/// Skips `count` non-null entries on either a materialized or deferred
/// dictionary-key value decoder.
#[inline]
fn skip_leaf_values(
    family: &mut dyn DynValueDecoder,
    values: &mut LeafValues<'_>,
    count: usize,
) -> Result<()> {
    match values {
        LeafValues::Materialized(v) => family.skip(v.as_mut(), count),
        LeafValues::DictKeys { indices, .. } => indices.skip(count),
    }
}

/// Output state passed to [`take_values`] and [`dispatch_masked_values`] so
/// materialized and deferred dictionary-key pages share one slot-validity
/// pipeline.
struct ValuesSink<'a> {
    family: &'a mut dyn DynValueDecoder,
    pages: &'a mut Pages,
    dictionary: &'a mut Dictionary,
    batch: &'a mut Batch,
    scratch: &'a mut BitBufferBuilder,
    selected_dict: &'a mut PendingSparseDict,
    prefer_cached: bool,
    buf_mode: BufMode,
    retain_cursor: bool,
}

/// Decodes the values of the slots of the next `take` levels of `page`, whose
/// definition levels are `def` (empty when `max_def == 0`), into `sink`;
/// returns the count of levels at `max_def`.
fn take_values(
    page: &mut LeafPage,
    take: usize,
    def: &[u8],
    shape: &LeafShape,
    sink: &mut ValuesSink<'_>,
) -> Result<usize> {
    let max_def = shape.max_def;
    let slot_def = shape.slot_def();
    let (slots, valid) = match max_def {
        0 => (take, take),
        m if m == slot_def => {
            let slots = count_ge(def, slot_def);
            (slots, slots)
        }
        _ => {
            sink.scratch.truncate(0);
            let levels = SlotLevels {
                len: take,
                def: Some(def),
                rep: None,
                slot_def,
                slot_rep: 0,
            };
            slot_bits(&levels, max_def, sink.scratch)?
        }
    };
    emit_page_slots(page, slots, valid, sink)?;
    Ok(valid)
}

#[cold]
fn estimate_overflow() -> ParquetError {
    ParquetError::general("the estimated bytes of the levels of a column chunk overflow")
}

#[cold]
fn row_too_large_leaf(bytes: u64, max_row: u64) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "A nested row holds an estimated {bytes} bytes or more of nested levels and values, past \
         the limit of {max_row} bytes on one row"
    ))
}

#[cold]
fn too_large(slots: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "the {slots} values of a read of a nested column overflow its array; read with a smaller \
         batch size"
    ))
}

/// Guarded reader of a leaf column chunk of a nested field, transitioning to a
/// spent state after returning an error.
///
/// Reads are batches of rows ([`Self::read`]), mixed freely with skips
/// ([`Self::skip`]); rows may span pages. Before reading, planning
/// ([`Self::extend_selected`]) buffers levels ahead and reports estimated bytes
/// ([`Self::bytes`]) without decoding values. Values are decoded for leaf slots
/// only (see [`LeafShape`]), excluding null or empty ancestor lists.
///
/// # Untrusted input
///
/// Rejects levels past the maximum, a first level that starts no row, levels
/// that violate ancestor list nesting (`check_nesting_bounded`), row counts
/// differing from [`ChunkMeta::num_rows`], and outputs overflowing array
/// capacity. After any error the reader reports spent on further calls.
pub(crate) struct NestedLeafDecoder {
    inner: NestedLeaf,
    spent: bool,
}

impl std::fmt::Debug for NestedLeafDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NestedLeafDecoder")
            .field("rows_left", &self.inner.rows_left())
            .finish_non_exhaustive()
    }
}

impl NestedLeafDecoder {
    fn from_pages(
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &IrType,
        options: &ChunkOptions,
        shape: LeafShape,
        open: impl FnOnce() -> Result<Pages>,
    ) -> Result<Self> {
        let levels = (column.max_def_level(), column.max_rep_level());
        let list_defs_ascend = shape.list_defs.windows(2).all(|w| w[0] < w[1]);
        if levels != (i16::from(shape.max_def), shape.list_defs.len() as i16)
            || !list_defs_ascend
            || shape.slot_def() > shape.max_def
            || !shape.costs_fit()
        {
            return Err(ParquetError::general_fmt(format_args!(
                "column {} has the levels {levels:?}, not those of its field",
                column.path().parts().join(".")
            )));
        }
        let pages = open()?;
        let values = build_decoder(column, data_type, options.utf8, None, false, None)?
            .unwrap_or_else(|| Box::new(NullValues::default()));
        Ok(Self {
            inner: NestedLeaf::new(pages, chunk.num_rows, shape, values),
            spent: false,
        })
    }

    /// Creates a nested leaf reader over contiguous chunk bytes `data`.
    pub(crate) fn try_new(
        data: ::bytes::Bytes,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &IrType,
        options: &ChunkOptions,
        shape: LeafShape,
    ) -> Result<Self> {
        Self::from_pages(column, chunk, data_type, options, shape, || {
            open_pages(data, chunk, options)
        })
    }

    /// Creates a nested leaf reader backed by [`Pages::try_new_sparse`].
    pub(crate) fn try_new_sparse(
        dict_prefix: Option<(::bytes::Bytes, u64)>,
        sparse_pages: VecDeque<SparsePage>,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &IrType,
        options: &ChunkOptions,
        shape: LeafShape,
    ) -> Result<Self> {
        Self::from_pages(column, chunk, data_type, options, shape, || {
            open_sparse_pages(dict_prefix, sparse_pages, chunk, options)
        })
    }

    /// Runs `f` on the inner reader unless an earlier call failed.
    fn guard<T>(&mut self, f: impl FnOnce(&mut NestedLeaf) -> Result<T>) -> Result<T> {
        if self.spent {
            return Err(ParquetError::general(
                "leaf column reader used after an error",
            ));
        }
        self.spent = true;
        let r = f(&mut self.inner)?;
        self.spent = false;
        Ok(r)
    }

    /// Decodes levels ahead up to `rows` complete rows within `limit`.
    #[cfg(test)]
    pub(crate) fn extend(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        self.guard(|inner| inner.extend(rows, limit))
    }

    /// Prepares the leaf for a selective read spanning `window_rows` rows with
    /// `selected_rows` active rows.
    pub(crate) fn begin_selected(
        &mut self,
        compact_views: bool,
        selected_rows: usize,
        window_rows: usize,
    ) {
        self.inner
            .begin_selected(compact_views, selected_rows, window_rows);
    }

    /// Extends lookahead levels during a selective read, starting with smaller
    /// level blocks when `sparse` is set.
    pub(crate) fn extend_selected(
        &mut self,
        rows: usize,
        limit: Limit,
        sparse: bool,
    ) -> Result<bool> {
        self.guard(|inner| inner.extend_selected(rows, limit, sparse))
    }

    /// Commits the next `rows` surviving rows into the current selective batch.
    pub(crate) fn take_selected(&mut self, rows: usize) -> Result<usize> {
        self.guard(|inner| inner.take_selected(rows))
    }

    /// Processes `mask` in a batched leaf-local pass, skipping unselected rows
    /// and appending surviving rows into the current selective batch while
    /// enforcing `max_row_bytes` on every surviving row.
    pub(crate) fn take_selected_mask(
        &mut self,
        mask: MaskSlice<'_>,
        max_row_bytes: u64,
    ) -> Result<usize> {
        self.guard(|inner| inner.take_selected_mask(mask, max_row_bytes))
    }

    /// Estimated retained bytes accumulated in the current selective batch.
    pub(crate) fn selected_bytes(&self) -> u64 {
        self.inner.selected_bytes()
    }

    /// Finalizes the current selective batch into `out`.
    pub(crate) fn finish_selected(&mut self, out: &mut LeafBatch) -> Result<()> {
        self.guard(|inner| inner.finish_selected(out))
    }

    /// Compacts consumed levels and row ends out of the lookahead buffer.
    pub(crate) fn compact_ahead(&mut self) {
        self.inner.compact_ahead();
    }

    /// Whether this leaf has repetition levels (`max_rep > 0`).
    pub(crate) fn is_repeated(&self) -> bool {
        self.inner.is_repeated()
    }

    /// Whether this leaf is backed by sparse `OffsetIndex`-selected pages.
    pub(crate) fn is_sparse(&self) -> bool {
        self.inner.is_sparse()
    }

    /// Rows whose levels are whole ahead.
    pub(crate) fn ready(&self) -> usize {
        self.inner.ready()
    }

    /// Estimated bytes held ahead, with estimated value bytes if `values`.
    pub(crate) fn held(&self, values: bool) -> u64 {
        self.inner.held(values)
    }

    /// Active length and capacity of the level buffer, for tests.
    #[cfg(test)]
    pub(crate) fn ahead_buffer(&self) -> (usize, usize) {
        self.inner.ahead_buffer()
    }

    /// Estimated hard bytes of the next row, whole or not, without value bytes.
    pub(crate) fn first_row(&self) -> u64 {
        self.inner.first_row()
    }

    /// Estimated bytes of the next `rows` rows, at most those ready.
    pub(crate) fn bytes(&self, rows: usize) -> u64 {
        self.inner.bytes(rows)
    }

    /// Levels of the last read.
    pub(crate) fn levels(&self) -> LeafLevels<'_> {
        self.inner.levels()
    }

    /// Levels decoded so far.
    #[cfg(test)]
    pub(crate) fn decoded(&self) -> u64 {
        self.inner.decoded()
    }

    /// Reads up to `n` rows into `out`, returning fewer only at chunk end.
    pub(crate) fn read(&mut self, n: usize, out: &mut LeafBatch) -> Result<()> {
        self.guard(|inner| inner.read(n, out))
    }

    /// Skips up to `n` rows and returns the count skipped.
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        self.guard(|inner| inner.skip(n))
    }

    /// Rows of the row group not read or skipped yet.
    pub(crate) fn rows_left(&self) -> u64 {
        self.inner.rows_left()
    }

    /// Returns and resets page-level counters accumulated since the last call.
    pub(crate) fn take_page_metrics(&mut self) -> PageMetrics {
        self.inner.take_page_metrics()
    }

    /// Appends additional sparse data pages to an open sparse reader.
    pub(crate) fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.inner.push_sparse_pages(pages);
    }

    /// Records pages omitted before reaching this reader.
    pub(crate) fn record_pages_skipped(&mut self, count: u64) {
        self.inner.record_pages_skipped(count);
    }
}
