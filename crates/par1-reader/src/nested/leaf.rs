//! The reader of a leaf column chunk of a nested field ([`NestedLeaf`]): its
//! repetition and definition levels, which the assembly of the field reads,
//! and the values of its slots, decoded straight into the batch's buffers by
//! the same [`ValueDecoder`] as a flat leaf.
//!
//! A leaf has a slot at a level whose definition level is at least its slot
//! level (the element level of the innermost list above it, 0 without one):
//! a lower level is a null or empty list above, which has no element here.
//! The slot is valid when the level is the maximum. The values are decoded
//! for those slots only, never for the levels of null or empty lists.
//!
//! # The levels ahead
//!
//! A leaf with lists above decodes its levels ahead of its reads, into a
//! buffer it keeps from batch to batch: a plan ([`NestedLeafDecode::extend`])
//! decodes levels a block at a time to the end of the buffer, noting where
//! each row ends and the running estimate of its bytes (see
//! `crate::nested`), until the buffer holds the rows asked for or the
//! estimate passes a limit; a read takes rows from the front of the buffer,
//! hands their levels to the assembly as they are, and decodes the values
//! of their slots from the pages they came from; a skip passes buffered
//! rows first, then skips in the pages a run at a time. Every level is so
//! decoded once, whatever the batches are cut to. A leaf without lists has
//! a row per level: it decodes its levels as it reads them.
//!
//! The pages a plan reaches are loaded then, and charged to the estimate of
//! the row being scanned (their decompressed bodies and [`PAGE_BYTES`]): a
//! limit is checked at every page loaded as at every level, and a page
//! without levels is never loaded. The page a read stops in stays loaded for
//! the next: its charge is carried with the rows ahead.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::Encoding;
use par1_ir::IrColumn;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::DataType;
use par1_kernel::levels::nested::{
    RepDecoder, SlotLevels, check_nesting_bounded, count_ge, slot_bits,
};
use par1_kernel::levels::{LevelDecoder, count_eq, mask};
use par1_kernel::rle::HybridDecoder;
#[cfg(target_endian = "little")]
use par1_kernel::validity::compact_copy_into;
use par1_kernel::validity::pext_u64_portable;

use crate::page::{DataHeader, DataKind, PageMetrics, Pages, PinnedPage, SparsePage, v2_levels};
use crate::selection::MaskSlice;
use crate::value::extent::{ExtentMask, PageExtent, choose_nested_buf_mode};
use crate::value::{
    Batch, BufMode, ChunkMeta, ChunkOptions, DecodeCtl, Dictionary, DynValueDecoder, ErasedValues,
    MaskedStep, NullValues, PageCtl, PendingSparseDict, SPARSE_DICT_MIN_ENTRIES, Slots, ValueMask,
    build_decoder, known, next_data_page, open_pages, open_sparse_pages, rest,
};

/// The levels decoded at a time.
const SCAN_BLOCK: usize = 4096;

/// Initial level decode block size when extending a sparse selective run so
/// single-row hits avoid unpacking 4096 trailing unselected levels.
const SPARSE_SCAN_BLOCK: usize = 64;

/// The bytes a loaded data page is charged besides its decompressed body:
/// at least its struct (checked at compile time).
pub(crate) const PAGE_BYTES: u64 = 1024;

/// The most estimated bits of one level (128 TiB): a level past every
/// limit a read can have.
pub(crate) const MAX_LEVEL_BITS: u64 = 1 << 50;

/// The running estimate of a chunk, in bits, past which it is an error.
///
/// A level adds at most three terms of [`MAX_LEVEL_BITS`] (its base, the
/// slots of its definition level, its value bits) and a row end; a scan
/// starts below this and counts at most [`SCAN_BLOCK`] levels, so its sums,
/// in plain arithmetic, cannot overflow (checked below). The charges of
/// pages, added between scans, saturate, and the next scan checks them.
const MAX_BITS: u64 = 1 << 61;

const _: () = assert!(
    MAX_BITS as u128 + SCAN_BLOCK as u128 * (3 * MAX_LEVEL_BITS as u128 + ROW_END_BITS as u128)
        <= u64::MAX as u128
);

/// The buffers of levels ahead that hold room for more than this and for
/// four times their levels are shrunk.
const KEEP_BYTES: usize = 1 << 20;

/// The estimated bits of a row whole ahead besides its levels: where it
/// ends, at most a block of row ends of its own.
pub(crate) const ROW_END_BITS: u64 = 8 * size_of::<EndBlock>() as u64;

/// Precomputed level-cost lookup tables shared across row groups via
/// `Arc<NestedField>`, allocated once per repeated leaf at schema compile time.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CostTables {
    base: u64,
    by_def: Box<[u64; 256]>,
    by_rep: Box<[u64; 256]>,
    /// Precomputed `base + by_def[d].saturating_sub(by_rep[r])` indexed by
    /// `(r << 4) | d` when both `max_def < 16` and `max_rep < 16`.
    pair: Option<Box<[u64; 256]>>,
    /// `by_def[0]`, starting point for the separable telescoping sum.
    def_base: u64,
    /// Non-zero step deltas `(d, by_def[d] - by_def[d - 1])` for `1..=max_def`.
    /// Signed deltas preserve exactness when `FixedSizeList` null padding makes
    /// `by_def` non-monotonic at element boundaries.
    def_steps: Vec<(u8, i64)>,
    /// `by_rep[0]` and non-zero step deltas `(r, by_rep[r] - by_rep[r - 1])`
    /// for `1..=max_rep`.
    rep_base: u64,
    rep_steps: Vec<(u8, i64)>,
    /// True iff `by_def[d] >= by_rep[r]` for every valid `(r, d)` permitted by
    /// `list_defs`, so `base + by_def[d] - by_rep[r]` is linearly separable and
    /// bit-exact without `saturating_sub`.
    separable: bool,
    max_def: u8,
    max_rep: u8,
}

impl CostTables {
    pub(crate) fn new(max_def: u8, list_defs: &[u8], cost: &LevelCost) -> Self {
        let table = |from: &[u64]| {
            let mut to = Box::new([0u64; 256]);
            for (to, &from) in to.iter_mut().zip(from) {
                *to = from.min(MAX_LEVEL_BITS);
            }
            to
        };
        let by_def = table(&cost.by_def);
        let by_rep = table(&cost.by_rep);
        let base = cost.base.min(MAX_LEVEL_BITS);
        let max_rep = list_defs.len() as u8;
        let pair = (max_def < 16 && max_rep < 16).then(|| {
            let mut pair = Box::new([0u64; 256]);
            for r in 0..=usize::from(max_rep) {
                for d in 0..=usize::from(max_def) {
                    pair[(r << 4) | d] = base + by_def[d].saturating_sub(by_rep[r]);
                }
            }
            pair
        });
        let def_base = by_def[0];
        let mut def_steps = Vec::new();
        for d in 1..=usize::from(max_def) {
            let delta = by_def[d] as i64 - by_def[d - 1] as i64;
            if delta != 0 {
                def_steps.push((d as u8, delta));
            }
        }
        let rep_base = by_rep[0];
        let mut rep_steps = Vec::new();
        for r in 1..=usize::from(max_rep) {
            let delta = by_rep[r] as i64 - by_rep[r - 1] as i64;
            if delta != 0 {
                rep_steps.push((r as u8, delta));
            }
        }
        let mut separable = def_steps.len() <= 16 && rep_steps.len() <= 16;
        if separable {
            'check: for r in 0..=usize::from(max_rep) {
                let min_d = if r == 0 {
                    0usize
                } else {
                    usize::from(list_defs[r - 1])
                };
                for d in min_d..=usize::from(max_def) {
                    if by_def[d] < by_rep[r] {
                        separable = false;
                        break 'check;
                    }
                }
            }
        }
        Self {
            base,
            by_def,
            by_rep,
            pair,
            def_base,
            def_steps,
            rep_base,
            rep_steps,
            separable,
            max_def,
            max_rep,
        }
    }
}

/// The levels of a leaf and of the lists above it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LeafShape {
    /// The maximum definition level: a value.
    pub(crate) max_def: u8,
    /// The element level of each list above the leaf, outermost first: one
    /// per repetition level, so their number is the maximum repetition
    /// level. The last is the slot level of the leaf.
    pub(crate) list_defs: Vec<u8>,
    /// Whether the array of the leaf has a validity: the leaf is optional.
    /// A required leaf has slots that are null only because a struct above
    /// is null: they hold the default value (zero, empty), without one.
    pub(crate) nullable: bool,
    /// The estimated bits of a level.
    pub(crate) cost: LevelCost,
    /// Precomputed cost tables shared across row groups for repeated leaves.
    pub(crate) tables: Option<Arc<CostTables>>,
}

/// The estimated bits of the levels of a leaf, in what the assembly of its
/// field makes of them (see `crate::nested`): a level of repetition level
/// `r` and definition level `d` costs `base + by_def[d] - by_rep[r]` (at
/// least `base`), and `value` more if `d` is the maximum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LevelCost {
    /// What every level costs: its two levels, and a validity bit of each
    /// node above that may have one.
    pub(crate) base: u64,
    /// By definition level (`max_def + 1` of them): the slots of the nodes
    /// from the top down to the last one with a slot at that level, and the
    /// padding of that node if it is a fixed-size list left null or empty.
    pub(crate) by_def: Vec<u64>,
    /// By repetition level (`max_rep + 1` of them): the part of `by_def` of
    /// the nodes that a level of that repetition level continues, rather
    /// than opens a slot of.
    pub(crate) by_rep: Vec<u64>,
    /// The bytes of a value, in bits, estimated from the chunk's metadata
    /// for a byte array (0 otherwise). It shortens batches, and does not
    /// count against the limit on one row.
    pub(crate) value: u64,
    /// The bits `value` counts a byte of value at: 8, or 16 below a
    /// fixed-size list.
    pub(crate) value_scale: u64,
    /// The estimated bytes of a row of one slot of the leaf, for the soft
    /// target of a batch: 2, and the width of a slot.
    pub(crate) weight: u64,
}

impl LeafShape {
    /// Precomputes and attaches shared [`CostTables`] for a repeated leaf so
    /// row-group decoders reuse them without per-row-group heap allocations.
    pub(crate) fn with_tables(mut self) -> Self {
        self.tables = (!self.list_defs.is_empty())
            .then(|| Arc::new(CostTables::new(self.max_def, &self.list_defs, &self.cost)));
        self
    }

    /// The maximum repetition level.
    pub(crate) fn max_rep(&self) -> u8 {
        // At most the 255 levels of a `u8`: checked where the shape is made
        self.list_defs.len() as u8
    }

    /// The slot level.
    pub(crate) fn slot_def(&self) -> u8 {
        self.list_defs.last().copied().unwrap_or(0)
    }

    /// Whether `cost` has a cost for every level of the shape.
    pub(crate) fn costs_fit(&self) -> bool {
        self.cost.by_def.len() == usize::from(self.max_def) + 1
            && self.cost.by_rep.len() == self.list_defs.len() + 1
    }
}

/// What a read gives the assembly besides its levels
/// ([`NestedLeafDecode::levels`]): the rows, and the array of the slots.
#[derive(Debug, Default)]
pub(crate) struct LeafBatch {
    /// The rows read.
    pub(crate) rows: usize,
    /// The array of the leaf's slots, until assembly takes it.
    pub(crate) values: Option<IrColumn>,
}

/// The levels of the last read of a leaf, borrowed from its reader.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LeafLevels<'a> {
    /// The definition levels; empty at a maximum definition level of 0.
    pub(crate) def: &'a [u8],
    /// The repetition levels; empty at a maximum repetition level of 0.
    pub(crate) rep: &'a [u8],
    /// The number of levels.
    pub(crate) len: usize,
    /// The levels at the maximum definition level.
    pub(crate) at_max: usize,
}

impl<'a> LeafLevels<'a> {
    /// The definition levels, `None` if they are all at the maximum.
    pub(crate) fn def(&self) -> Option<&'a [u8]> {
        (self.at_max < self.def.len()).then_some(self.def)
    }

    /// The repetition levels, `None` if the leaf has none.
    pub(crate) fn rep(&self) -> Option<&'a [u8]> {
        (!self.rep.is_empty()).then_some(self.rep)
    }
}

/// A limit on the estimated bytes a leaf holds ahead, for
/// [`NestedLeafDecode::extend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limit {
    pub(crate) bytes: u64,
    /// Whether the estimate of value bytes counts ([`LevelCost::value`]).
    pub(crate) values: bool,
}

impl Limit {
    /// No limit.
    pub(crate) const NONE: Self = Self {
        bytes: u64::MAX,
        values: false,
    };
}

/// The operations of a nested leaf reader, whatever its value decoder.
pub(crate) trait NestedLeafDecode: Send {
    /// Decodes levels ahead until the next `rows` rows (at most those left)
    /// are whole in the buffer, or the chunk ends: `true`; or until the
    /// bytes held ([`Self::held`]) pass `limit`: `false`. Decodes no value,
    /// and loads the pages it reaches. A leaf without lists holds every row
    /// already.
    #[cfg(test)]
    fn extend(&mut self, rows: usize, limit: Limit) -> Result<bool>;
    /// Same as [`Self::extend`] without running [`Ahead::compact`] first
    /// (for callers that already compacted once at the start of a planning step).
    fn extend_uncompacted(&mut self, rows: usize, limit: Limit) -> Result<bool>;
    /// Prepares the leaf for a selective read spanning `window_rows` rows with
    /// `selected_rows` active rows.
    fn begin_selected(&mut self, compact_views: bool, selected_rows: usize, window_rows: usize);
    /// Extends lookahead levels during a selective read, starting with smaller
    /// level blocks when `sparse` is set.
    fn extend_selected(&mut self, rows: usize, limit: Limit, sparse: bool) -> Result<bool>;
    /// Commits the next `rows` surviving rows into the current selective batch
    /// and returns how many rows were taken.
    fn take_selected(&mut self, rows: usize) -> Result<usize>;
    /// Processes `mask` in a batched leaf-local pass, skipping unselected rows
    /// and appending surviving rows into the current selective batch while
    /// enforcing `max_row_bytes` on every surviving row; returns total input
    /// rows consumed (`<= mask.len()`).
    fn take_selected_mask(&mut self, mask: MaskSlice<'_>, max_row_bytes: u64) -> Result<usize>;
    /// Estimated retained bytes accumulated in the current selective batch.
    fn selected_bytes(&self) -> u64;
    /// Finalizes the current selective batch into `out` and exposes its
    /// accumulated levels through [`Self::levels`].
    fn finish_selected(&mut self, out: &mut LeafBatch) -> Result<()>;
    /// Compacts consumed levels and row ends out of the lookahead buffer.
    fn compact_ahead(&mut self);
    /// Whether this leaf has lists above it (`max_rep > 0`).
    fn is_repeated(&self) -> bool;
    /// Whether this leaf is backed by sparse `OffsetIndex`-selected pages.
    fn is_sparse(&self) -> bool;
    /// The rows whole in the buffer.
    fn ready(&self) -> usize;
    /// The estimated bytes held ahead: of the levels decoded ahead, and the
    /// pages loaded; with the value bytes if `values`.
    fn held(&self, values: bool) -> u64;
    /// The estimated bytes, without the value bytes, of the next row: of
    /// its levels decoded ahead and the pages charged to it (whole or not),
    /// and the page being read; not of the rows after it.
    fn first_row(&self) -> u64;
    /// The estimated bytes of the next `rows` rows (at most
    /// [`Self::ready`]), value bytes included, and the pages they need.
    fn bytes(&self, rows: usize) -> u64;
    /// Reads the next `n` rows, at most those left, into `out`.
    fn read(&mut self, n: usize, out: &mut LeafBatch) -> Result<()>;
    /// The levels of the last read.
    fn levels(&self) -> LeafLevels<'_>;
    /// Skips the next `n` rows, at most those left, and returns how many.
    fn skip(&mut self, n: usize) -> Result<usize>;
    /// The rows of the row group not read or skipped yet.
    fn rows_left(&self) -> u64;
    /// Returns and resets page-level counters accumulated since the last call.
    fn take_page_metrics(&mut self) -> PageMetrics;
    /// Appends additional sparse data pages to an open [`Pages::try_new_sparse`] reader.
    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>);
    /// Records pages omitted before reaching this reader.
    fn record_pages_skipped(&mut self, count: u64);
    /// The levels decoded so far, to count the work.
    #[cfg(test)]
    fn decoded(&self) -> u64;
    /// The levels in the buffer of levels ahead, and the room it holds.
    #[cfg(test)]
    fn ahead_buffer(&self) -> (usize, usize);
}

/// Value-section decoder inside a loaded [`LeafPage`]: either a materialized
/// family decoder or deferred dictionary indices waiting for sparse resolution.
enum LeafValues<'a> {
    Materialized(ErasedValues),
    DictKeys {
        indices: HybridDecoder<'a>,
        dict_len: u32,
    },
}

/// Decoders pinned inside a [`LeafPage`] alongside its backing [`PageBuffer`].
struct LeafDecoders {
    rep: RepDecoder<'static>,
    def: LevelDecoder<'static>,
    values: LeafValues<'static>,
}

/// A data page loaded with its decoders pinned to its backing [`PageBuffer`]
/// via [`PinnedPage`] so decoders always drop before the buffer.
struct LeafPage {
    pinned: PinnedPage<LeafDecoders>,
    /// The levels of the page not decoded yet.
    levels_left: usize,
    /// The levels of the page decoded ahead whose values are not read yet.
    buffered: usize,
    /// The position of the first level of the page in the chunk.
    first: u64,
    /// Once the levels before this position are consumed, the charge of
    /// the page is no longer in the estimate of the levels ahead (it was
    /// counted with rows consumed, or never): the page is carried.
    carried_from: u64,
    values_start: usize,
    id: u64,
    /// The bytes the page is charged while it is loaded: [`PAGE_BYTES`],
    /// and its body if it was decompressed (else it is a slice of the
    /// chunk).
    held: u64,
    /// Whether this page carries validated `OffsetIndex` bounds, so its final
    /// row can close at the end of the page without reading the next page.
    row_bounded: bool,
}

/// Where a row whole in the buffer ends: the position of the level after
/// it in the chunk, and the running estimates there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RowEnd {
    at: u64,
    bits: u64,
    soft: u64,
}

/// The ends of the rows that start in a run of at most 64 levels from
/// position `at`: a row ends before level `at + j` for each bit `j` set in
/// `starts`. The estimates of each come from the running estimates before
/// level `at`, `bits` and `soft`, and the levels before it in the run
/// ([`Costs::row_end`]), which stay in the buffer as long as the block.
#[derive(Debug, Clone, Copy)]
struct EndBlock {
    at: u64,
    starts: u64,
    bits: u64,
    soft: u64,
    /// The row ends before the block's.
    first: usize,
}

impl EndBlock {
    fn ends(&self) -> usize {
        self.starts.count_ones() as usize
    }
}

/// The ends of the rows whole in the buffer, a block of at most 64 levels
/// at a time, rather than a record per row: scanning a level costs a few
/// operations and no write, and the estimates at a row end, which batches
/// look up a few times each, are counted again from its block.
#[derive(Debug, Default)]
struct Ends {
    blocks: Vec<EndBlock>,
    len: usize,
}

impl Ends {
    /// The number of row ends.
    fn len(&self) -> usize {
        self.len
    }

    /// Appends the block of the run from `at`, of row starts `starts` (at
    /// least one) after running estimates `bits` and `soft`.
    fn push(&mut self, at: u64, starts: u64, bits: u64, soft: u64) {
        debug_assert!(starts != 0);
        let first = self.len;
        self.blocks.push(EndBlock {
            at,
            starts,
            bits,
            soft,
            first,
        });
        self.len += starts.count_ones() as usize;
    }

    /// Drops the row ends from `len` on, which start a block.
    fn truncate(&mut self, len: usize) {
        while self.blocks.last().is_some_and(|b| b.first >= len) {
            self.blocks.pop();
        }
        debug_assert!(self.blocks.last().is_none_or(|b| b.first + b.ends() == len));
        self.len = self.len.min(len);
    }

    fn clear(&mut self) {
        self.blocks.clear();
        self.len = 0;
    }

    /// The block of row end `i`, and the row ends before it in the block.
    fn find(&self, i: usize) -> Option<(&EndBlock, usize)> {
        if i >= self.len {
            return None;
        }
        let b = self
            .blocks
            .partition_point(|b| b.first <= i)
            .checked_sub(1)?;
        let block = self.blocks.get(b)?;
        Some((block, i - block.first))
    }

    /// Drops the blocks whose row ends are all before row end `i`, and
    /// returns the row ends dropped.
    fn drain_before(&mut self, i: usize) -> usize {
        let n = self.blocks.partition_point(|b| b.first + b.ends() <= i);
        let removed = match self.blocks.get(n) {
            Some(b) => b.first,
            None => self.len,
        };
        self.blocks.drain(..n);
        for b in &mut self.blocks {
            b.first -= removed;
        }
        self.len -= removed;
        removed
    }
}

/// The levels of a leaf decoded and not consumed yet; for a leaf without
/// lists, the definition levels of the last read.
#[derive(Debug, Default)]
struct Ahead {
    rep: Vec<u8>,
    def: Vec<u8>,
    /// The position of the first level of the buffers in the chunk.
    offset: u64,
    /// The first level not consumed.
    head: usize,
    /// The first level whose estimate is not counted yet: those after it
    /// were decoded with a block, after the scan stopped.
    scanned: usize,
    /// The ends of the rows whole in the buffer, from `ends_head`.
    ends: Ends,
    ends_head: usize,
    /// The running estimates in bits at `scanned`, without and with the
    /// value bytes, since the start of the chunk (or of the first batch
    /// after a skip).
    bits: u64,
    soft: u64,
    /// The estimates at `head`.
    base_bits: u64,
    base_soft: u64,
    /// Whether a row starts before `scanned` and has not ended.
    open: bool,
    /// Whether the chunk ended: every level is decoded.
    ended: bool,
    /// The levels of the last read.
    last: Range<usize>,
}

impl Ahead {
    fn ready(&self) -> usize {
        self.ends.len() - self.ends_head
    }

    /// The position of the first level not consumed in the chunk.
    fn head_at(&self) -> u64 {
        self.offset + self.head as u64
    }

    /// Drops the levels and row ends consumed once they are as many as
    /// those left, and shrinks buffers that grew large for a row larger
    /// than those that follow.
    fn compact(&mut self) {
        self.last = 0..0;
        if self.ends_head > 0 && self.ends_head >= self.ends.len() - self.ends_head {
            self.ends_head -= self.ends.drain_before(self.ends_head);
        }
        // Only look up the next row end block when `head` is at least half of
        // the buffered levels, since `drop <= head`.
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
        for levels in [&mut self.rep, &mut self.def] {
            if levels.capacity() > KEEP_BYTES.max(len.saturating_mul(4)) {
                levels.shrink_to(len.saturating_mul(2));
            }
        }
    }

    /// Closes the row being scanned at a guaranteed indexed page boundary
    /// without marking the chunk ended.
    fn close_open_row(&mut self) {
        if self.open {
            let at = self.offset + self.rep.len() as u64;
            self.ends.push(at, 1, self.bits, self.soft);
            self.bits += ROW_END_BITS;
            self.soft += ROW_END_BITS;
            self.open = false;
        }
    }

    /// Ends the row being scanned, if any, at the end of the chunk.
    fn end_chunk(&mut self) {
        self.close_open_row();
        self.ended = true;
    }
}

/// The levels [`NestedLeaf::scan`] counts at a time without a branch.
const SCAN_CHUNK: usize = 64;

/// The tables of the estimate of a level (see [`LevelCost`]).
struct Costs<'a> {
    tables: &'a CostTables,
    /// The value bits of a level at the maximum definition level, the only
    /// one with value bits.
    value: u64,
}

impl Costs<'_> {
    /// The estimate of a level of repetition level `r` and definition
    /// level `d`, without its value bytes.
    #[inline(always)]
    fn level(&self, r: u8, d: u8) -> u64 {
        let t = self.tables;
        match &t.pair {
            Some(pair) => pair[usize::from((r << 4) | (d & 15))],
            None => t.base + t.by_def[usize::from(d)].saturating_sub(t.by_rep[usize::from(r)]),
        }
    }

    #[inline(always)]
    fn chunk_sum_scalar(&self, rep: &[u8; SCAN_CHUNK], def: &[u8; SCAN_CHUNK]) -> u64 {
        // Four sums, which do not wait on each other
        let mut sums = [0u64; 4];
        for (r, d) in rep.as_chunks::<4>().0.iter().zip(def.as_chunks::<4>().0) {
            for (s, (&r, &d)) in sums.iter_mut().zip(r.iter().zip(d)) {
                *s += self.level(r, d);
            }
        }
        sums.iter().sum()
    }

    #[inline(always)]
    fn chunk_sum_separable(
        &self,
        rep: &[u8; SCAN_CHUNK],
        def: &[u8; SCAN_CHUNK],
        row_starts_all: u64,
        c_max_def: u64,
    ) -> u64 {
        let t = self.tables;
        let sum_def = if c_max_def == SCAN_CHUNK as u64 {
            (SCAN_CHUNK as u64) * t.by_def[usize::from(t.max_def)]
        } else if mask::eq(def, def[0]) == u64::MAX {
            (SCAN_CHUNK as u64) * t.by_def[usize::from(def[0])]
        } else {
            let mut acc = (SCAN_CHUNK as i64) * (t.def_base as i64);
            for &(threshold, delta) in &t.def_steps {
                acc += delta * (mask::ge(def, threshold).count_ones() as i64);
            }
            acc as u64
        };

        let c0 = row_starts_all.count_ones() as u64;
        let sum_rep = match t.max_rep {
            0 => (SCAN_CHUNK as u64) * t.by_rep[0],
            1 => c0 * t.by_rep[0] + (SCAN_CHUNK as u64 - c0) * t.by_rep[1],
            2 => {
                let c2 = mask::eq(rep, 2).count_ones() as u64;
                let c1 = SCAN_CHUNK as u64 - c0 - c2;
                c0 * t.by_rep[0] + c1 * t.by_rep[1] + c2 * t.by_rep[2]
            }
            _ => {
                let mut acc = (SCAN_CHUNK as i64) * (t.rep_base as i64);
                for &(threshold, delta) in &t.rep_steps {
                    acc += delta * (mask::ge(rep, threshold).count_ones() as i64);
                }
                acc as u64
            }
        };

        let sum = (SCAN_CHUNK as u64) * t.base + sum_def - sum_rep;
        debug_assert_eq!(sum, self.chunk_sum_scalar(rep, def));
        sum
    }

    /// Counts the estimates of the levels `rep` and `def` of a chunk, the
    /// first at position `at`, from the running estimates `start` (without
    /// and with the value bytes), a row open before them if `open`: appends
    /// the block of the rows they end to `ends`, and returns the estimates
    /// after them. `row_starts_all` is `mask::eq(rep, 0)`. The same sums as
    /// the loop of [`NestedLeaf::scan`], which has no row end before a level
    /// of repetition level 0 that starts the chunk without a row open.
    #[expect(
        clippy::too_many_arguments,
        reason = "chunk levels, precomputed row starts, running offsets, and ends sink"
    )]
    #[inline]
    fn chunk(
        &self,
        rep: &[u8; SCAN_CHUNK],
        def: &[u8; SCAN_CHUNK],
        row_starts_all: u64,
        start: (u64, u64),
        open: bool,
        at: u64,
        ends: &mut Ends,
    ) -> (u64, u64) {
        let c_max_def = mask::eq(def, self.tables.max_def).count_ones() as u64;
        let sum = if self.tables.separable {
            self.chunk_sum_separable(rep, def, row_starts_all, c_max_def)
        } else {
            self.chunk_sum_scalar(rep, def)
        };
        let mut row_ends = row_starts_all;
        if !open {
            row_ends &= !1;
        }
        let (bits, soft) = start;
        if row_ends != 0 {
            ends.push(at, row_ends, bits, soft);
        }
        let own = sum + u64::from(row_ends.count_ones()) * ROW_END_BITS;
        let values = self.value * c_max_def;
        (bits + own, soft + own + values)
    }

    /// The end of row `rank` (from 0) of the block `block`, whose levels
    /// from its first on are `rep` and `def` (at least up to the row end).
    fn row_end(&self, block: &EndBlock, rank: usize, rep: &[u8], def: &[u8]) -> RowEnd {
        let mut starts = block.starts;
        for _ in 0..rank {
            starts &= starts.wrapping_sub(1);
        }
        let j = starts.trailing_zeros() as usize;
        let (mut sum, mut values) = (0u64, 0u64);
        let max_def = self.tables.max_def;
        for (&r, &d) in rep.iter().zip(def).take(j) {
            sum += self.level(r, d);
            values += u64::from(d == max_def);
        }
        let own = sum + (rank as u64 + 1) * ROW_END_BITS;
        RowEnd {
            at: block.at + j as u64,
            bits: block.bits + own,
            soft: block.soft + own + self.value * values,
        }
    }
}

impl Costs<'_> {
    /// The loop of [`NestedLeaf::scan`], a level at a time: counts the
    /// estimates of the levels `rep` and `def`, the first at position `at`,
    /// from the running estimates `start`, a row open before them if
    /// `*open`, and appends the end of every row they end to `ends`; until
    /// `want` rows are whole in `ends` after `ends_head` (the level that
    /// starts the next is not counted), or an estimate passes its stop.
    /// `rows.0` counts the rows started, of at most `rows.1`. Returns the
    /// levels counted, the estimates after them, and why it stopped.
    #[expect(clippy::too_many_arguments, reason = "the state of a scan")]
    fn levels(
        &self,
        rep: &[u8],
        def: &[u8],
        start: (u64, u64),
        open: &mut bool,
        at: u64,
        ends: &mut Ends,
        (ends_head, want): (usize, usize),
        (stop_hard, stop_soft): (u64, u64),
        rows: (&mut u64, u64),
    ) -> Result<(usize, (u64, u64), Scanned)> {
        let (mut bits, mut soft) = start;
        let max_def = self.tables.max_def;
        let mut i = 0;
        for (&r, &d) in rep.iter().zip(def) {
            if r == 0 {
                if *rows.0 >= rows.1 {
                    return Err(too_many_rows(rows.1));
                }
                if *open {
                    ends.push(at + i as u64, 1, bits, soft);
                    bits += ROW_END_BITS;
                    soft += ROW_END_BITS;
                    *open = false;
                    if ends.len() - ends_head >= want {
                        return Ok((i, (bits, soft), Scanned::Rows));
                    }
                }
                *rows.0 += 1;
            }
            let cost = self.level(r, d);
            bits += cost;
            soft += cost + self.value * u64::from(d == max_def);
            *open = true;
            i += 1;
            if bits > stop_hard || soft > stop_soft {
                return Ok((i, (bits, soft), Scanned::Limit));
            }
        }
        Ok((i, (bits, soft), Scanned::More))
    }
}

/// What a scan of decoded levels stopped at.
enum Scanned {
    /// The rows asked for are whole.
    Rows,
    /// The estimate passed the limit.
    Limit,
    /// The levels decoded were all scanned.
    More,
}

/// Accumulated levels of surviving rows across runs of a selective read,
/// kept separate from [`Ahead`] so uncommitted lookahead remains intact on
/// budget splits.
#[derive(Debug, Default)]
struct SelectedLevels {
    rep: Vec<u8>,
    def: Vec<u8>,
    len: usize,
    at_max: usize,
    rows: usize,
    /// For non-repeated leaves with `max_def > 0`, remains true while every
    /// selected row so far is at `max_def`, keeping `def` empty so assembly
    /// takes its all-valid fast path.
    all_max: bool,
    /// Estimated retained bytes accumulated across runs of the active
    /// selective batch (level/value output bytes, plus pinned pages when
    /// `compact_views` is disabled).
    retained_bytes: u64,
    /// Whether [`NestedLeafDecode::levels`] serves from this buffer rather
    /// than [`Ahead`].
    active: bool,
}

impl SelectedLevels {
    fn reset(&mut self, all_max: bool) {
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
    }
}

/// The reader of a leaf column chunk of a nested field whose values `family`
/// decodes.
pub(crate) struct NestedLeaf {
    pages: Pages,
    family: Box<dyn DynValueDecoder>,
    shape: LeafShape,
    /// Shared precomputed cost tables (`Some` for repeated leaves only).
    tables: Option<Arc<CostTables>>,
    /// Per-chunk estimated value bits for a level at `max_def` (0 otherwise).
    value_bits: u64,
    /// The most estimated bits of a level at repetition level 0, with the
    /// value bits: a row of a leaf without lists.
    row_bits: u64,
    dictionary: Dictionary,
    /// The data pages loaded, in order: those whose levels are buffered
    /// ahead, and the page being decoded last.
    loaded: VecDeque<LeafPage>,
    next_id: u64,
    ahead: Ahead,
    /// Surviving levels accumulated during a selective read.
    selected: SelectedLevels,
    /// Whether the active selective read should compact sparse view buffers.
    selected_compact_views: bool,
    /// Byte-view buffer ownership mode chosen for the active selective read.
    selected_buf_mode: BufMode,
    /// Surviving row count hint for the active selective window (used to decide
    /// whether dictionary-encoded data pages defer full dictionary decoding).
    selected_rows_hint: usize,
    /// Total window row count and remaining chunk rows at the start of the
    /// active selective window.
    selected_window_rows: usize,
    selected_initial_rows_left: u64,
    /// Highest `LeafPage::id` already accounted for in the active selective
    /// batch so `carry()` never double-counts the same loaded page across runs.
    selected_charged_id: Option<u64>,
    /// Surviving dictionary keys and validity accumulated across sparse
    /// `DictKeys` pages in the current batch.
    selected_dict: PendingSparseDict,
    /// The validity of the slots being decoded, reused.
    scratch: BitBufferBuilder,
    /// Reusable packed value-selection bitmap (`1` = decode this encoded value,
    /// `0` = skip it) projected from row/level selection masks.
    value_mask_words: Vec<u64>,
    /// Reusable packed validity bitmap for surviving output slots when
    /// `max_def > slot_def`.
    slot_val_bits: BitBufferBuilder,
    /// Scratch buffer for dictionary index decoding in `decode_masked`.
    scratch_keys: Vec<u32>,
    batch: Batch,
    /// The rows of the row group.
    num_rows: u64,
    /// The rows of the row group not read or skipped yet.
    rows_left: u64,
    /// Current RG-local row cursor for non-repeated leaves (used for sparse jumps).
    cursor_row: u64,
    /// Next data page peeked during a sparse gap skip whose `first_row_index`
    /// lies past the skip target.
    stashed: Option<DataHeader>,
    /// The rows started so far, by levels decoded or skipped.
    rows_begun: u64,
    /// The position in the chunk of the next level not decoded or skipped.
    stream: u64,
    /// Whether no level of the chunk was decoded or skipped yet: the first
    /// must start a row.
    fresh: bool,
    /// The definition level of the last level decoded, for
    /// [`check_nesting`] across blocks and pages.
    prev_def: u8,
    /// The levels of the last read, and those at the maximum.
    last_read: (usize, usize),
    decoded: u64,
}

impl NestedLeaf {
    pub(crate) fn new(
        pages: Pages,
        rows: u64,
        shape: LeafShape,
        family: Box<dyn DynValueDecoder>,
    ) -> Self {
        const { assert!(size_of::<LeafPage>() as u64 <= PAGE_BYTES) };
        let value_bits = shape.cost.value.min(MAX_LEVEL_BITS);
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
        let tables = if !shape.list_defs.is_empty() {
            Some(shape.tables.clone().unwrap_or_else(|| {
                Arc::new(CostTables::new(
                    shape.max_def,
                    &shape.list_defs,
                    &shape.cost,
                ))
            }))
        } else {
            None
        };
        Self {
            pages,
            family,
            shape,
            tables,
            value_bits,
            row_bits,
            dictionary: Dictionary::new(),
            loaded: VecDeque::new(),
            next_id: 0,
            ahead: Ahead::default(),
            selected: SelectedLevels::default(),
            selected_compact_views: false,
            selected_buf_mode: BufMode::Auto,
            selected_rows_hint: 0,
            selected_window_rows: 0,
            selected_initial_rows_left: rows,
            selected_charged_id: None,
            selected_dict: PendingSparseDict::default(),
            scratch: BitBufferBuilder::new(0),
            value_mask_words: Vec::new(),
            slot_val_bits: BitBufferBuilder::new(0),
            scratch_keys: Vec::new(),
            batch: Batch::default(),
            num_rows: rows,
            rows_left: rows,
            cursor_row: 0,
            stashed: None,
            rows_begun: 0,
            stream: 0,
            fresh: true,
            prev_def: 0,
            last_read: (0, 0),
            decoded: 0,
        }
    }

    fn pop_data_page(&mut self) -> Result<Option<DataHeader>> {
        if let Some(header) = self.stashed.take() {
            return Ok(Some(header));
        }
        next_data_page(&mut self.pages, &mut self.dictionary)
    }

    fn repeated(&self) -> bool {
        !self.shape.list_defs.is_empty()
    }

    /// The tables of the estimate of a level.
    fn costs(&self) -> Costs<'_> {
        Costs {
            tables: self
                .tables
                .as_deref()
                .expect("repeated leaf always initializes CostTables"),
            value: self.value_bits,
        }
    }

    /// Row end `i` of the buffer (from its first, consumed or not).
    fn row_end(&self, i: usize) -> Option<RowEnd> {
        let a = &self.ahead;
        let (block, rank) = a.ends.find(i)?;
        let from = usize::try_from(block.at.checked_sub(a.offset)?).ok()?;
        let rep = a.rep.get(from..).unwrap_or_default();
        let def = a.def.get(from..).unwrap_or_default();
        Some(self.costs().row_end(block, rank, rep, def))
    }

    fn left(&self, n: usize) -> usize {
        n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX))
    }

    /// Whether `header` qualifies for deferred sparse dictionary resolution on
    /// the active selective read.
    fn use_sparse_dict_for(&self, header: &DataHeader) -> Option<u32> {
        if !self.selected.active
            || !self.selected_compact_views
            || !self.family.supports_sparse_dict()
            || self.dictionary.decoded.is_some()
            || self.dictionary.filter.is_some()
            || !matches!(
                known(header.encoding).ok()?,
                Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
            )
        {
            return None;
        }
        let dict_hdr = self.dictionary.pending.as_ref()?;
        if !matches!(
            known(dict_hdr.encoding).ok()?,
            Encoding::PLAIN | Encoding::PLAIN_DICTIONARY
        ) {
            return None;
        }
        let dict_len = dict_hdr.num_values as usize;
        if dict_len < SPARSE_DICT_MIN_ENTRIES {
            return None;
        }
        if self.selected_rows_hint == 0 {
            return Some(dict_hdr.num_values);
        }
        if self.dictionary.sparse_resolved {
            return None;
        }
        let rows_left = usize::try_from(self.selected_initial_rows_left).unwrap_or(usize::MAX);
        let est_rg_selected =
            if self.selected_window_rows > 0 && rows_left > self.selected_window_rows {
                self.selected_rows_hint
                    .saturating_mul(rows_left.div_ceil(self.selected_window_rows))
            } else {
                self.selected_rows_hint
            };
        (est_rg_selected.saturating_mul(8) <= dict_len).then_some(dict_hdr.num_values)
    }

    /// The data page `header`, loaded.
    fn load(&mut self, header: &DataHeader) -> Result<LeafPage> {
        let sparse_dict_len = self.use_sparse_dict_for(header);
        let buffer = self.pages.body(&header.body)?;
        let body = match self.pages.decompresses(&header.body) {
            true => buffer.capacity().max(buffer.len()),
            false => 0,
        };
        let (max_def, max_rep) = (self.shape.max_def, self.shape.max_rep());
        let encoding = |max: u8, code| match max {
            0 => Ok(Encoding::RLE),
            _ => known(code),
        };
        let mut values_start = 0usize;
        // SAFETY: `RepDecoder`, `LevelDecoder`, and `values_of` only store
        // slices borrowed from `data` within `LeafDecoders`, never leaking the
        // `'static` reference.
        let pinned = unsafe {
            PinnedPage::try_new(buffer, |data| {
                let (rep, def, start) = match header.kind {
                    DataKind::V1 {
                        num_values,
                        def_level_encoding,
                        rep_level_encoding,
                    } => {
                        let n = num_values as usize;
                        let rep_encoding = encoding(max_rep, rep_level_encoding)?;
                        let (rep, after) = RepDecoder::v1(rep_encoding, data, max_rep, n)?;
                        let def_encoding = encoding(max_def, def_level_encoding)?;
                        let (def, after) = LevelDecoder::v1(def_encoding, after, max_def, n)?;
                        (rep, def, data.len() - after.len())
                    }
                    DataKind::V2 {
                        rep_levels_len,
                        def_levels_len,
                        ..
                    } => {
                        let (rep, def, end) = v2_levels(data, rep_levels_len, def_levels_len)?;
                        (
                            RepDecoder::rle(rep, max_rep)?,
                            LevelDecoder::rle(def, max_def)?,
                            end,
                        )
                    }
                };

                // Every indexed/sparse or Data Page v2 page of a repeated
                // column must begin at a row boundary (`rep[0] == 0`); reject
                // broken writers (e.g. mid-list continuation pages) before
                // corrupting list offsets.
                let row_bounded =
                    header.location.is_some() || matches!(header.kind, DataKind::V2 { .. });
                if max_rep > 0 && row_bounded && header.rows > 0 {
                    let mut first = Vec::with_capacity(1);
                    rep.clone().decode(1, &mut first)?;
                    if let Some(&r) = first.first().filter(|&&r| r != 0) {
                        return Err(not_a_row_start(r));
                    }
                }

                values_start = start;
                let values = if let Some(dict_len) = sparse_dict_len {
                    LeafValues::DictKeys {
                        indices: HybridDecoder::dictionary_indices(rest(data, start))?,
                        dict_len,
                    }
                } else {
                    LeafValues::Materialized(self.family.open_values(
                        header.encoding,
                        rest(data, start),
                        &mut self.dictionary,
                        &mut self.pages,
                    )?)
                };
                Ok::<_, ParquetError>(LeafDecoders { rep, def, values })
            })?
        };
        let id = self.next_id;
        self.next_id += 1;
        let row_bounded = header.location.is_some() || matches!(header.kind, DataKind::V2 { .. });
        Ok(LeafPage {
            pinned,
            levels_left: header.rows,
            buffered: 0,
            first: self.stream,
            carried_from: 0,
            values_start,
            id,
            held: PAGE_BYTES + body as u64,
            row_bounded,
        })
    }

    /// Loads the next data page that has levels after those loaded, and
    /// charges it to the estimate of the row being scanned; whether there
    /// was one.
    fn load_next(&mut self) -> Result<bool> {
        loop {
            let Some(header) = self.pop_data_page()? else {
                return Ok(false);
            };
            // A page without levels has nothing to read
            if header.rows == 0 {
                continue;
            }
            if self.pages.is_sparse()
                && let Some(loc) = header.location
            {
                let expected = if self.repeated() {
                    self.rows_begun
                } else {
                    self.cursor_row
                };
                if loc.first_row_index != expected {
                    return Err(ParquetError::General(format!(
                        "sparse page {} starts at row {}, expected row {expected}",
                        loc.page_ordinal, loc.first_row_index
                    )));
                }
            }
            let mut page = self.load(&header)?;
            // Charged to the row being scanned, or if none to the next
            page.carried_from = page.first + u64::from(!self.ahead.open);
            let charge = page.held.saturating_mul(8);
            self.ahead.bits = self.ahead.bits.saturating_add(charge);
            self.ahead.soft = self.ahead.soft.saturating_add(charge);
            self.loaded.push_back(page);
            return Ok(true);
        }
    }

    /// The bits of the page being read, if the estimate of the levels
    /// ahead does not count it: only the first page loaded can be such.
    fn carry(&self) -> u64 {
        let head = self.ahead.head_at();
        self.loaded
            .front()
            .filter(|p| {
                p.carried_from <= head
                    && (!self.selected.active
                        || self.selected_charged_id.is_none_or(|id| p.id > id))
            })
            .map_or(0, |p| p.held.saturating_mul(8))
    }

    /// The thresholds of the running estimates (without and with the value
    /// bytes) past which the bytes held pass `limit`; `None` if they do
    /// already.
    fn stops(&self, limit: Limit) -> Option<(u64, u64)> {
        let a = &self.ahead;
        let (base, now) = match limit.values {
            true => (a.base_soft, a.soft),
            false => (a.base_bits, a.bits),
        };
        let stop = limit
            .bytes
            .saturating_mul(8)
            .saturating_add(base)
            .checked_sub(self.carry())
            .filter(|&stop| now <= stop)?;
        Some(match limit.values {
            true => (u64::MAX, stop),
            false => (stop, u64::MAX),
        })
    }

    /// Decodes the next block of at most `block_cap` levels of the page being
    /// decoded to the buffer, or loads the next page if it has none left;
    /// whether either was done (`false` at the end of the chunk).
    fn decode_block(&mut self, block_cap: usize) -> Result<bool> {
        let Self {
            loaded,
            ahead,
            shape,
            fresh,
            prev_def,
            stream,
            decoded,
            ..
        } = self;
        let Some(page) = loaded.back_mut().filter(|p| p.levels_left > 0) else {
            return self.load_next();
        };
        let k = page.levels_left.min(block_cap);
        let at = ahead.rep.len();
        let decoders = page.pinned.get_mut();
        decoders.rep.decode(k, &mut ahead.rep)?;
        decoders.def.decode(k, &mut ahead.def)?;
        let rep = ahead.rep.get(at..).unwrap_or_default();
        let def = ahead.def.get(at..).unwrap_or_default();
        if *fresh && let Some(&first) = rep.first().filter(|&&r| r != 0) {
            return Err(not_a_row_start(first));
        }
        *fresh = false;
        check_nesting_bounded(def, rep, &shape.list_defs, *prev_def)?;
        *prev_def = def.last().copied().unwrap_or(*prev_def);
        page.levels_left -= k;
        page.buffered += k;
        *stream += k as u64;
        *decoded += k as u64;
        Ok(true)
    }

    /// Counts the estimates of the next levels decoded and not scanned, at
    /// most [`SCAN_BLOCK`] of them, ending the rows they end, until `want`
    /// rows are whole, or an estimate passes its stop (`stop_hard` without
    /// the value bytes, `stop_soft` with).
    fn scan(&mut self, want: usize, stop_hard: u64, stop_soft: u64) -> Result<Scanned> {
        let Self {
            ahead: a,
            tables,
            value_bits,
            rows_begun,
            num_rows,
            ..
        } = self;

        // Page charges since the last scan included
        if a.soft >= MAX_BITS {
            return Err(estimate_overflow());
        }

        let (mut bits, mut soft) = (a.bits, a.soft);
        let start = a.scanned;
        let end = a.rep.len().min(start.saturating_add(SCAN_BLOCK));
        let rep = a.rep.get(start..end).unwrap_or_default();
        let def = a.def.get(start..end).unwrap_or_default();
        let mut i = start;

        // Whole chunks that start no row past the row group's, end fewer
        // rows than those wanted and stay within both stops, without a
        // branch per level; the chunk where the scan stops goes through
        // the loop below, level by level
        let costs = Costs {
            tables: tables
                .as_deref()
                .expect("repeated leaf always initializes CostTables"),
            value: *value_bits,
        };
        let (rep_chunks, _) = rep.as_chunks::<SCAN_CHUNK>();
        let (def_chunks, _) = def.as_chunks::<SCAN_CHUNK>();
        for (r, d) in rep_chunks.iter().zip(def_chunks) {
            let row_starts_all = mask::eq(r, 0);
            let starts = row_starts_all.count_ones() as usize;
            let ready = a.ends.len() - a.ends_head;
            if *rows_begun + starts as u64 > *num_rows || ready + starts >= want {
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
            (rows_begun, *num_rows),
        )?;
        a.scanned = i + n;
        (a.bits, a.soft) = (bits, soft);
        if soft >= MAX_BITS {
            return Err(estimate_overflow());
        }
        Ok(result)
    }

    /// [`NestedLeafDecode::extend`] of a leaf with lists.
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
        let rows = self.left(rows);
        if compact {
            self.ahead.compact();
        }
        let mut block_cap = initial_block.clamp(1, SCAN_BLOCK);
        loop {
            if self.ahead.ready() >= rows || self.ahead.ended {
                return Ok(true);
            }
            let Some((stop_hard, stop_soft)) = self.stops(limit) else {
                return Ok(false);
            };
            if self.ahead.scanned < self.ahead.rep.len() {
                match self.scan(rows, stop_hard, stop_soft)? {
                    Scanned::Rows => return Ok(true),
                    Scanned::Limit => return Ok(false),
                    Scanned::More => {
                        if self.ahead.open
                            && self
                                .loaded
                                .back()
                                .is_some_and(|p| p.row_bounded && p.levels_left == 0)
                        {
                            self.ahead.close_open_row();
                        }
                        continue;
                    }
                }
            }
            if !self.decode_block(block_cap)? {
                if self.pages.is_sparse() {
                    self.ahead.close_open_row();
                    return Ok(true);
                }
                self.ahead.end_chunk();
            }
            block_cap = block_cap.saturating_mul(2).min(SCAN_BLOCK);
        }
    }

    /// Passes the next `levels` levels of the buffer: reads the values of
    /// their slots into the batch if `read`, else skips them. Returns the
    /// levels at the maximum.
    fn consume(&mut self, levels: usize, read: bool, buf_mode: BufMode) -> Result<usize> {
        let mut at = self.ahead.head;
        let end = at + levels;
        let mut at_max = 0;
        while at < end {
            while self
                .loaded
                .front()
                .is_some_and(|p| p.buffered == 0 && p.levels_left == 0)
            {
                self.loaded.pop_front();
            }
            let Some(page) = self.loaded.front_mut().filter(|p| p.buffered > 0) else {
                return Err(ParquetError::General(
                    "levels ahead of a leaf column without their page".to_string(),
                ));
            };
            let t = page.buffered.min(end - at);
            let def = self.ahead.def.get(at..at + t).unwrap_or_default();
            at_max += match read {
                true => {
                    let mut sink = ValuesSink {
                        family: self.family.as_mut(),
                        pages: &mut self.pages,
                        dictionary: &mut self.dictionary,
                        batch: &mut self.batch,
                        scratch: &mut self.scratch,
                        selected_dict: &mut self.selected_dict,
                        prefer_cached: !self.selected.active || !self.selected_compact_views,
                        buf_mode,
                    };
                    take_values(page, t, def, &self.shape, &mut sink)?
                }
                false => {
                    if t < page.buffered || page.levels_left > 0 {
                        let values = count_eq(def, self.shape.max_def);
                        if values > 0 {
                            skip_leaf_values(
                                self.family.as_mut(),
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
            page.buffered -= t;
            at += t;
        }
        while self
            .loaded
            .front()
            .is_some_and(|p| p.buffered == 0 && p.levels_left == 0)
        {
            self.loaded.pop_front();
        }
        Ok(at_max)
    }

    /// Takes the next `rows` whole rows (at most those buffered) off the
    /// front of the buffer, reading their values if `read`; returns their
    /// levels and those at the maximum.
    fn take_rows(&mut self, rows: usize, read: bool) -> Result<(usize, usize)> {
        let rows = rows.min(self.ahead.ready());
        let Some(end) = rows
            .checked_sub(1)
            .and_then(|r| self.row_end(self.ahead.ends_head + r))
        else {
            return Ok((0, 0));
        };
        let levels = usize::try_from(end.at - self.ahead.head_at()).unwrap_or(usize::MAX);
        let at_max = self.consume(levels, read, BufMode::Auto)?;
        let a = &mut self.ahead;
        a.last = a.head..a.head + levels;
        a.head += levels;
        a.ends_head += rows;
        (a.base_bits, a.base_soft) = (end.bits, end.soft);
        self.rows_left -= rows as u64;
        Ok((levels, at_max))
    }

    /// Commits `rows` buffered rows of a repeated leaf into `self.selected`
    /// and decodes their values with `self.selected_buf_mode`.
    fn take_selected_repeated(&mut self, rows: usize) -> Result<usize> {
        let rows = rows.min(self.ahead.ready());
        let Some(end) = rows
            .checked_sub(1)
            .and_then(|r| self.row_end(self.ahead.ends_head + r))
        else {
            return Ok(0);
        };
        let mut page_bytes = 0u64;
        for p in &self.loaded {
            if p.carried_from <= end.at && self.selected_charged_id.is_none_or(|id| p.id > id) {
                page_bytes = page_bytes.saturating_add(p.held);
                self.selected_charged_id = Some(p.id);
            }
        }
        let levels = usize::try_from(end.at - self.ahead.head_at()).unwrap_or(usize::MAX);
        let head = self.ahead.head;
        let at_max = self.consume(levels, true, self.selected_buf_mode)?;
        let a = &mut self.ahead;
        self.selected
            .rep
            .extend_from_slice(&a.rep[head..head + levels]);
        if self.shape.max_def > 0 {
            self.selected
                .def
                .extend_from_slice(&a.def[head..head + levels]);
        }
        self.selected.len += levels;
        self.selected.at_max += at_max;
        self.selected.rows += rows;
        let per_val = self
            .value_bits
            .div_ceil(8)
            .saturating_add(self.shape.cost.weight.max(8));
        let val_bytes = (at_max as u64).saturating_mul(per_val);
        let level_bytes = (levels as u64)
            .saturating_mul(1 + u64::from(self.shape.max_def > 0))
            .saturating_add((rows as u64).saturating_mul(8));
        let retained_add = if self.selected_compact_views {
            level_bytes.saturating_add(val_bytes)
        } else {
            level_bytes
                .saturating_add(val_bytes)
                .saturating_add(page_bytes)
        };
        self.selected.retained_bytes = self.selected.retained_bytes.saturating_add(retained_add);
        a.head += levels;
        a.ends_head += rows;
        (a.base_bits, a.base_soft) = (end.bits, end.soft);
        self.rows_left -= rows as u64;
        Ok(rows)
    }

    /// Commits `n` surviving rows of a non-repeated leaf into `self.selected`,
    /// preserving the all-max `def` fast path across runs and pages.
    fn take_selected_flat(&mut self, n: usize) -> Result<usize> {
        let n = self.left(n);
        let mut rows = 0usize;
        while rows < n {
            let Some(left) = self.page_levels()? else {
                break;
            };
            let take = (n - rows).min(left);
            self.take_selected_flat_from_front(take)?;
            rows += take;
            self.cursor_row += take as u64;
        }
        let add = (rows as u64).saturating_mul(self.row_bits).div_ceil(8);
        self.selected.retained_bytes = self.selected.retained_bytes.saturating_add(add);
        self.rows_left -= rows as u64;
        self.decoded += rows as u64;
        Ok(rows)
    }

    /// Takes `take` surviving rows from `self.loaded.front_mut()` of a
    /// non-repeated leaf, preserving the `selected.all_max` fast path.
    fn take_selected_flat_from_front(&mut self, take: usize) -> Result<()> {
        let max_def = self.shape.max_def;
        let buf_mode = self.selected_buf_mode;
        let prefer_cached = !self.selected_compact_views;
        let Self {
            loaded,
            selected,
            shape,
            family,
            pages,
            dictionary,
            batch,
            scratch,
            selected_dict,
            ..
        } = self;
        let page = loaded.front_mut().expect("front page present");
        if selected.all_max {
            let k = page.pinned.get_mut().def.skip_max_runs(take)?;
            if k == take {
                let total = batch
                    .len()
                    .saturating_add(selected_dict.slots)
                    .saturating_add(take);
                if total > family.max_rows() {
                    return Err(too_large(total));
                }
                let (decoders, buffer) = page.pinned.split_mut();
                match &mut decoders.values {
                    LeafValues::DictKeys { indices, dict_len } => {
                        indices.decode_checked(take, *dict_len, &mut selected_dict.keys)?;
                        selected_dict.push_valid(take);
                    }
                    LeafValues::Materialized(values) => {
                        selected_dict.flush(
                            family.as_mut(),
                            pages,
                            dictionary,
                            batch,
                            prefer_cached,
                            true,
                        )?;
                        family.reserve(take)?;
                        batch.reserve(take)?;
                        let page_ctl = PageCtl {
                            buffer,
                            values_start: page.values_start,
                            id: page.id,
                            rows_left: page.buffered + page.levels_left,
                            buf_mode,
                        };
                        let t = family.dense(values.as_mut(), &page_ctl, take)?;
                        if t < take {
                            return Err(too_large(total));
                        }
                        batch.valid(take);
                    }
                }
                selected.len += take;
                selected.at_max += take;
                selected.rows += take;
                page.levels_left -= take;
                return Ok(());
            }
            let at = selected.len;
            selected.def.resize(at + k, max_def);
            page.pinned
                .get_mut()
                .def
                .decode(take - k, &mut selected.def)?;
            selected.all_max = false;
            let def = &selected.def[at..];
            let mut sink = ValuesSink {
                family: family.as_mut(),
                pages,
                dictionary,
                batch,
                scratch,
                selected_dict,
                prefer_cached,
                buf_mode,
            };
            let valid = take_values(page, take, def, shape, &mut sink)?;
            selected.len += take;
            selected.at_max += valid;
            selected.rows += take;
            page.levels_left -= take;
            return Ok(());
        }
        let at = selected.def.len();
        if max_def > 0 {
            page.pinned.get_mut().def.decode(take, &mut selected.def)?;
        }
        let def = selected.def.get(at..).unwrap_or_default();
        let mut sink = ValuesSink {
            family: family.as_mut(),
            pages,
            dictionary,
            batch,
            scratch,
            selected_dict,
            prefer_cached,
            buf_mode,
        };
        let valid = take_values(page, take, def, shape, &mut sink)?;
        selected.len += take;
        selected.at_max += valid;
        selected.rows += take;
        page.levels_left -= take;
        Ok(())
    }

    /// Skips `count` rows directly within `self.loaded.front_mut()` of a
    /// non-repeated leaf.
    #[inline]
    fn skip_flat_in_front(&mut self, count: usize) -> Result<()> {
        let page = self.loaded.front_mut().expect("front page present");
        if count < page.levels_left {
            let decoders = page.pinned.get_mut();
            let values = match self.shape.max_def {
                0 => count,
                _ => decoders.def.count_max(count)?,
            };
            if values > 0 {
                skip_leaf_values(self.family.as_mut(), &mut decoders.values, values)?;
            }
        }
        page.levels_left -= count;
        Ok(())
    }

    /// Processes `mask` across a non-repeated leaf in one page-at-a-time loop,
    /// skipping whole unselected pages without decompression and projecting
    /// mixed pages from `row_mask` to a packed [`ValueMask`] for
    /// [`ValueDecoder::decode_masked`].
    fn take_selected_mask_flat(&mut self, mask: MaskSlice<'_>) -> Result<usize> {
        let n = self.left(mask.len());
        if n == 0 {
            return Ok(0);
        }
        let max_def = self.shape.max_def;
        let slot_def = self.shape.slot_def();
        let buf_mode = self.selected_buf_mode;
        let prefer_cached = !self.selected_compact_views;
        let mut row = 0usize;
        let mut taken_rows = 0usize;
        while row < n {
            match self.loaded.front().map(|p| p.levels_left) {
                Some(0) => {
                    self.loaded.pop_front();
                    continue;
                }
                Some(_) => {}
                None => {
                    let Some(header) = self.pop_data_page()? else {
                        if self.pages.is_sparse() {
                            let rem = n - row;
                            row += rem;
                            self.cursor_row += rem as u64;
                        }
                        break;
                    };
                    if header.rows == 0 {
                        continue;
                    }
                    if self.pages.is_sparse()
                        && let Some(loc) = header.location
                        && loc.first_row_index > self.cursor_row
                    {
                        let gap = usize::try_from(loc.first_row_index - self.cursor_row)
                            .unwrap_or(usize::MAX);
                        let rem = n - row;
                        if gap >= rem {
                            self.stashed = Some(header);
                            row += rem;
                            self.cursor_row += rem as u64;
                            break;
                        }
                        row += gap;
                        self.cursor_row = loc.first_row_index;
                    }
                    let span = header.rows.min(n - row);
                    if span == header.rows && !mask.any_in(row, span) {
                        row += header.rows;
                        self.cursor_row += header.rows as u64;
                        self.pages.record_page_skipped();
                        continue;
                    }
                    let page = self.load(&header)?;
                    self.loaded.push_back(page);
                    continue;
                }
            }
            let span = self
                .loaded
                .front()
                .expect("front page present")
                .levels_left
                .min(n - row);
            let sub = mask.subslice(row, span);
            let Some(bounds) = sub.selected_bounds() else {
                self.skip_flat_in_front(span)?;
                row += span;
                self.cursor_row += span as u64;
                continue;
            };
            if bounds.start > 0 {
                self.skip_flat_in_front(bounds.start)?;
            }
            let active_len = bounds.len();
            let active_sub = sub.subslice(bounds.start, active_len);
            let sel_rows = active_sub.selected();
            if sel_rows == active_len {
                self.take_selected_flat_from_front(active_len)?;
            } else if max_def == 0 {
                let step = {
                    let Self {
                        loaded,
                        family,
                        pages,
                        dictionary,
                        batch,
                        scratch,
                        scratch_keys,
                        selected_dict,
                        ..
                    } = self;
                    let page = loaded.front_mut().expect("front page present");
                    let mut sink = ValuesSink {
                        family: family.as_mut(),
                        pages,
                        dictionary,
                        batch,
                        scratch,
                        selected_dict,
                        prefer_cached,
                        buf_mode,
                    };
                    let val_mask = ValueMask {
                        vals: active_sub,
                        slots: None,
                    };
                    dispatch_masked_values(page, &val_mask, scratch_keys, &mut sink)?
                };
                if matches!(step, MaskedStep::Done(_)) {
                    self.selected.len += sel_rows;
                    self.selected.at_max += sel_rows;
                    self.selected.rows += sel_rows;
                    self.loaded
                        .front_mut()
                        .expect("front page present")
                        .levels_left -= active_len;
                } else {
                    let mut page_pos = 0usize;
                    for run in active_sub.runs_in(0, active_len) {
                        if run.start > page_pos {
                            self.skip_flat_in_front(run.start - page_pos)?;
                        }
                        self.take_selected_flat_from_front(run.end - run.start)?;
                        page_pos = run.end;
                    }
                    if page_pos < active_len {
                        self.skip_flat_in_front(active_len - page_pos)?;
                    }
                }
            } else if sel_rows >= count_mask_runs(&active_sub).saturating_mul(16) {
                // Clustered runs (>= 16 rows/run): per-run `def.count_max(gap)`
                // + bulk `take_selected_flat_from_front(run)` avoids unpacking
                // `def` across dead gaps.
                let mut page_pos = 0usize;
                for run in active_sub.runs_in(0, active_len) {
                    if run.start > page_pos {
                        self.skip_flat_in_front(run.start - page_pos)?;
                    }
                    self.take_selected_flat_from_front(run.end - run.start)?;
                    page_pos = run.end;
                }
                if page_pos < active_len {
                    self.skip_flat_in_front(active_len - page_pos)?;
                }
            } else {
                let k = if self.selected.all_max {
                    self.loaded
                        .front_mut()
                        .expect("front page present")
                        .pinned
                        .get_mut()
                        .def
                        .skip_max_runs(active_len)?
                } else {
                    0
                };
                if k == active_len {
                    let Self {
                        loaded,
                        selected,
                        family,
                        pages,
                        dictionary,
                        batch,
                        scratch,
                        scratch_keys,
                        selected_dict,
                        ..
                    } = self;
                    let page = loaded.front_mut().expect("front page present");
                    let mut sink = ValuesSink {
                        family: family.as_mut(),
                        pages,
                        dictionary,
                        batch,
                        scratch,
                        selected_dict,
                        prefer_cached,
                        buf_mode,
                    };
                    let val_mask = ValueMask {
                        vals: active_sub,
                        slots: None,
                    };
                    let step = dispatch_masked_values(page, &val_mask, scratch_keys, &mut sink)?;
                    if matches!(step, MaskedStep::Fallback) {
                        let mut page_pos = 0usize;
                        for run in active_sub.runs_in(0, active_len) {
                            if run.start > page_pos {
                                skip_leaf_values(
                                    sink.family,
                                    &mut page.pinned.get_mut().values,
                                    run.start - page_pos,
                                )?;
                            }
                            take_all_max_values(page, run.end - run.start, &mut sink)?;
                            page_pos = run.end;
                        }
                        if page_pos < active_len {
                            skip_leaf_values(
                                sink.family,
                                &mut page.pinned.get_mut().values,
                                active_len - page_pos,
                            )?;
                        }
                    }
                    selected.len += sel_rows;
                    selected.at_max += sel_rows;
                    selected.rows += sel_rows;
                    page.levels_left -= active_len;
                } else {
                    let Self {
                        loaded,
                        ahead,
                        selected,
                        shape,
                        family,
                        pages,
                        dictionary,
                        batch,
                        scratch,
                        scratch_keys,
                        selected_dict,
                        value_mask_words,
                        slot_val_bits,
                        ..
                    } = self;
                    let page = loaded.front_mut().expect("front page present");
                    ahead.def.clear();
                    if k > 0 {
                        ahead.def.resize(k, max_def);
                    }
                    page.pinned
                        .get_mut()
                        .def
                        .decode(active_len - k, &mut ahead.def)?;
                    let def_slice = &ahead.def[..active_len];
                    let proj = project_mask(
                        def_slice,
                        &active_sub,
                        max_def,
                        slot_def,
                        value_mask_words,
                        slot_val_bits,
                    );
                    if selected.all_max {
                        if proj.sel_vals < sel_rows {
                            selected.def.resize(selected.len, max_def);
                            selected.all_max = false;
                            copy_selected_bytes(def_slice, &active_sub, &mut selected.def);
                        }
                    } else {
                        copy_selected_bytes(def_slice, &active_sub, &mut selected.def);
                    }
                    let val_mask = ValueMask {
                        vals: MaskSlice::from_words(value_mask_words, proj.total_vals),
                        slots: (!proj.all_slots_valid).then(|| Slots {
                            bits: slot_val_bits.as_slice(),
                            len: proj.total_slots,
                            valid: proj.sel_vals,
                        }),
                    };
                    let mut sink = ValuesSink {
                        family: family.as_mut(),
                        pages,
                        dictionary,
                        batch,
                        scratch,
                        selected_dict,
                        prefer_cached,
                        buf_mode,
                    };
                    let step = dispatch_masked_values(page, &val_mask, scratch_keys, &mut sink)?;
                    if matches!(step, MaskedStep::Fallback) {
                        let mut page_pos = 0usize;
                        for run in active_sub.runs_in(0, active_len) {
                            if run.start > page_pos {
                                let skip_vals = count_eq(&def_slice[page_pos..run.start], max_def);
                                if skip_vals > 0 {
                                    skip_leaf_values(
                                        sink.family,
                                        &mut page.pinned.get_mut().values,
                                        skip_vals,
                                    )?;
                                }
                            }
                            let run_end = run.end;
                            let run_len = run_end - run.start;
                            take_values(page, run_len, &def_slice[run], shape, &mut sink)?;
                            page_pos = run_end;
                        }
                        if page_pos < active_len {
                            let skip_vals = count_eq(&def_slice[page_pos..active_len], max_def);
                            if skip_vals > 0 {
                                skip_leaf_values(
                                    sink.family,
                                    &mut page.pinned.get_mut().values,
                                    skip_vals,
                                )?;
                            }
                        }
                    }
                    selected.len += sel_rows;
                    selected.at_max += proj.sel_vals;
                    selected.rows += sel_rows;
                    page.levels_left -= active_len;
                }
            }
            if bounds.end < span {
                self.skip_flat_in_front(span - bounds.end)?;
            }
            taken_rows += sel_rows;
            row += span;
            self.cursor_row += span as u64;
        }
        let add = (taken_rows as u64)
            .saturating_mul(self.row_bits)
            .div_ceil(8);
        self.selected.retained_bytes = self.selected.retained_bytes.saturating_add(add);
        self.rows_left -= row as u64;
        self.decoded += taken_rows as u64;
        Ok(row)
    }

    /// Commits or skips a contiguous level span `[span_start..end_idx)` inside
    /// `self.ahead` during [`Self::take_selected_mask_repeated`], updating
    /// `self.selected.retained_bytes` and `self.ahead.head`.
    fn flush_masked_repeated_span(
        &mut self,
        span_start: usize,
        end_idx: usize,
        span_rows: usize,
        selected: bool,
    ) -> Result<()> {
        if end_idx <= span_start {
            return Ok(());
        }
        let levels = end_idx - span_start;
        debug_assert_eq!(self.ahead.head, span_start);
        if selected {
            let end_at = self.ahead.offset + end_idx as u64;
            let mut page_bytes = 0u64;
            for p in &self.loaded {
                if p.carried_from <= end_at && self.selected_charged_id.is_none_or(|id| p.id > id) {
                    page_bytes = page_bytes.saturating_add(p.held);
                    self.selected_charged_id = Some(p.id);
                }
            }
            let at_max = self.consume(levels, true, self.selected_buf_mode)?;
            let a = &mut self.ahead;
            self.selected
                .rep
                .extend_from_slice(&a.rep[span_start..end_idx]);
            if self.shape.max_def > 0 {
                self.selected
                    .def
                    .extend_from_slice(&a.def[span_start..end_idx]);
            }
            self.selected.len += levels;
            self.selected.at_max += at_max;
            self.selected.rows += span_rows;
            let per_val = self
                .value_bits
                .div_ceil(8)
                .saturating_add(self.shape.cost.weight.max(8));
            let val_bytes = (at_max as u64).saturating_mul(per_val);
            let level_bytes = (levels as u64)
                .saturating_mul(1 + u64::from(self.shape.max_def > 0))
                .saturating_add((span_rows as u64).saturating_mul(8));
            let retained_add = if self.selected_compact_views {
                level_bytes.saturating_add(val_bytes)
            } else {
                level_bytes
                    .saturating_add(val_bytes)
                    .saturating_add(page_bytes)
            };
            self.selected.retained_bytes =
                self.selected.retained_bytes.saturating_add(retained_add);
            a.head = end_idx;
        } else {
            self.consume(levels, false, BufMode::Auto)?;
            self.ahead.head = end_idx;
        }
        Ok(())
    }

    /// Flushes a batched block `[block_start..end_idx)` (at most `SCAN_BLOCK`
    /// levels) marked by `block_sel_bits` during
    /// [`Self::take_selected_mask_repeated`], classifying each page slice via
    /// [`PageExtent`], projecting `level_mask -> value_mask`, and decoding via
    /// [`ValueDecoder::decode_masked`].
    fn flush_masked_repeated_block(
        &mut self,
        block_start: usize,
        end_idx: usize,
        block_rows: usize,
        block_sel_rows: usize,
        block_sel_levels: usize,
        block_sel_bits: &mut [u64; SCAN_BLOCK / 64],
    ) -> Result<()> {
        if end_idx <= block_start {
            return Ok(());
        }
        let levels = end_idx - block_start;
        debug_assert_eq!(self.ahead.head, block_start);
        debug_assert!(levels <= SCAN_BLOCK);
        let used_words = levels.div_ceil(64);

        if block_sel_rows == 0 {
            self.consume(levels, false, BufMode::Auto)?;
            self.ahead.head = end_idx;
            return Ok(());
        }
        if block_sel_rows == block_rows {
            block_sel_bits[..used_words].fill(0);
            return self.flush_masked_repeated_span(block_start, end_idx, block_rows, true);
        }

        let end_at = self.ahead.offset + end_idx as u64;
        let mut page_bytes = 0u64;
        for p in &self.loaded {
            if p.carried_from <= end_at && self.selected_charged_id.is_none_or(|id| p.id > id) {
                page_bytes = page_bytes.saturating_add(p.held);
                self.selected_charged_id = Some(p.id);
            }
        }

        let max_def = self.shape.max_def;
        let slot_def = self.shape.slot_def();
        let buf_mode = self.selected_buf_mode;
        let prefer_cached = !self.selected_compact_views;
        let level_mask = MaskSlice::from_words(&block_sel_bits[..used_words], levels);

        pack_levels(
            &self.ahead.rep[block_start..end_idx],
            (max_def > 0).then(|| &self.ahead.def[block_start..end_idx]),
            &block_sel_bits[..used_words],
            block_sel_levels,
            &mut self.selected.rep,
            &mut self.selected.def,
        );

        let mut at = block_start;
        let mut at_max = 0usize;
        {
            let Self {
                loaded,
                ahead,
                shape,
                family,
                pages,
                dictionary,
                batch,
                scratch,
                scratch_keys,
                selected_dict,
                value_mask_words,
                slot_val_bits,
                ..
            } = self;

            while at < end_idx {
                while loaded
                    .front()
                    .is_some_and(|p| p.buffered == 0 && p.levels_left == 0)
                {
                    loaded.pop_front();
                }
                let Some(page) = loaded.front_mut().filter(|p| p.buffered > 0) else {
                    return Err(ParquetError::General(
                        "levels ahead of a leaf column without their page".to_string(),
                    ));
                };
                let t = page.buffered.min(end_idx - at);
                let is_page_tail = t == page.buffered && page.levels_left == 0;
                let rel_start = at - block_start;
                let extent =
                    PageExtent::classify(Some(level_mask), rel_start, t, is_page_tail, false, true);
                let def_slice = ahead.def.get(at..at + t).unwrap_or_default();

                match extent.mask {
                    ExtentMask::Hole => {
                        if !extent.is_page_tail {
                            let values = if max_def == 0 {
                                t
                            } else {
                                count_eq(def_slice, max_def)
                            };
                            if values > 0 {
                                skip_leaf_values(
                                    family.as_mut(),
                                    &mut page.pinned.get_mut().values,
                                    values,
                                )?;
                            }
                        }
                    }
                    ExtentMask::Full => {
                        let mut sink = ValuesSink {
                            family: family.as_mut(),
                            pages,
                            dictionary,
                            batch,
                            scratch,
                            selected_dict,
                            prefer_cached,
                            buf_mode,
                        };
                        at_max += take_values(page, t, def_slice, shape, &mut sink)?;
                    }
                    ExtentMask::Masked {
                        active: active_lmask,
                        ..
                    } => {
                        let active_t = active_lmask.len();
                        let sel_lv = active_lmask.selected();
                        let active_def = if def_slice.is_empty() || active_t == t {
                            def_slice
                        } else {
                            &def_slice[..active_t]
                        };
                        if max_def == 0 {
                            let mut sink = ValuesSink {
                                family: family.as_mut(),
                                pages,
                                dictionary,
                                batch,
                                scratch,
                                selected_dict,
                                prefer_cached,
                                buf_mode,
                            };
                            let val_mask = ValueMask {
                                vals: active_lmask,
                                slots: None,
                            };
                            let step =
                                dispatch_masked_values(page, &val_mask, scratch_keys, &mut sink)?;
                            if matches!(step, MaskedStep::Done(_)) {
                                at_max += sel_lv;
                            } else {
                                let mut p = 0usize;
                                for run in active_lmask.runs_in(0, active_t) {
                                    if run.start > p {
                                        skip_leaf_values(
                                            sink.family,
                                            &mut page.pinned.get_mut().values,
                                            run.start - p,
                                        )?;
                                    }
                                    at_max += take_values(
                                        page,
                                        run.end - run.start,
                                        &[],
                                        shape,
                                        &mut sink,
                                    )?;
                                    p = run.end;
                                }
                                if p < active_t {
                                    skip_leaf_values(
                                        sink.family,
                                        &mut page.pinned.get_mut().values,
                                        active_t - p,
                                    )?;
                                }
                            }
                        } else {
                            let proj = project_mask(
                                active_def,
                                &active_lmask,
                                max_def,
                                slot_def,
                                value_mask_words,
                                slot_val_bits,
                            );
                            let val_mask = ValueMask {
                                vals: MaskSlice::from_words(value_mask_words, proj.total_vals),
                                slots: (!proj.all_slots_valid).then(|| Slots {
                                    bits: slot_val_bits.as_slice(),
                                    len: proj.total_slots,
                                    valid: proj.sel_vals,
                                }),
                            };
                            let mut sink = ValuesSink {
                                family: family.as_mut(),
                                pages,
                                dictionary,
                                batch,
                                scratch,
                                selected_dict,
                                prefer_cached,
                                buf_mode,
                            };
                            let step =
                                dispatch_masked_values(page, &val_mask, scratch_keys, &mut sink)?;
                            if matches!(step, MaskedStep::Done(_)) {
                                at_max += proj.sel_vals;
                            } else {
                                let mut p = 0usize;
                                for run in active_lmask.runs_in(0, active_t) {
                                    if run.start > p {
                                        let skip_vals =
                                            count_eq(&active_def[p..run.start], max_def);
                                        if skip_vals > 0 {
                                            skip_leaf_values(
                                                sink.family,
                                                &mut page.pinned.get_mut().values,
                                                skip_vals,
                                            )?;
                                        }
                                    }
                                    let run_end = run.end;
                                    let run_len = run_end - run.start;
                                    at_max += take_values(
                                        page,
                                        run_len,
                                        &active_def[run],
                                        shape,
                                        &mut sink,
                                    )?;
                                    p = run_end;
                                }
                                if p < active_t {
                                    let skip_vals = count_eq(&active_def[p..active_t], max_def);
                                    if skip_vals > 0 {
                                        skip_leaf_values(
                                            sink.family,
                                            &mut page.pinned.get_mut().values,
                                            skip_vals,
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                    ExtentMask::Runs { .. } => {
                        unreachable!("PageExtent::classify with clustered=false never yields Runs")
                    }
                }

                page.buffered -= t;
                at += t;
            }
            while loaded
                .front()
                .is_some_and(|p| p.buffered == 0 && p.levels_left == 0)
            {
                loaded.pop_front();
            }
        }

        block_sel_bits[..used_words].fill(0);
        self.selected.len += block_sel_levels;
        self.selected.at_max += at_max;
        self.selected.rows += block_sel_rows;
        let per_val = self
            .value_bits
            .div_ceil(8)
            .saturating_add(self.shape.cost.weight.max(8));
        let val_bytes = (at_max as u64).saturating_mul(per_val);
        let level_bytes = (block_sel_levels as u64)
            .saturating_mul(1 + u64::from(max_def > 0))
            .saturating_add((block_sel_rows as u64).saturating_mul(8));
        let retained_add = if self.selected_compact_views {
            level_bytes.saturating_add(val_bytes)
        } else {
            level_bytes
                .saturating_add(val_bytes)
                .saturating_add(page_bytes)
        };
        self.selected.retained_bytes = self.selected.retained_bytes.saturating_add(retained_add);
        self.ahead.head = end_idx;
        Ok(())
    }

    /// Maximum hard bits (excluding value bytes) any single level of this
    /// repeated leaf can contribute.
    fn max_level_hard_bits(&self) -> u64 {
        let Some(t) = self.tables.as_deref() else {
            return self.row_bits;
        };
        let max_def = t.by_def.iter().copied().max().unwrap_or(0);
        t.base.saturating_add(max_def)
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

    /// Processes `mask` across a repeated leaf in 4096-level blocks using SIMD
    /// `mask::eq(rep, 0)` row boundary detection, batching per-level selection
    /// bits into a stack `[u64; SCAN_BLOCK / 64]` mask and projecting them to
    /// [`ValueDecoder::decode_masked`], while skipping unselected gaps via
    /// `skip_stream` and enforcing `max_row_bytes` on every surviving row.
    fn take_selected_mask_repeated(
        &mut self,
        mask: MaskSlice<'_>,
        max_row_bytes: u64,
    ) -> Result<usize> {
        let n = self.left(mask.len());
        if n == 0 {
            return Ok(0);
        }
        // Discard any pre-scanned `Ends` from prior rows and start cleanly from
        // `self.ahead.head` (always a row boundary).
        self.ahead.ends.clear();
        self.ahead.ends_head = 0;
        self.ahead.scanned = self.ahead.head;
        self.ahead.open = false;
        self.rows_begun = self.num_rows - self.rows_left;

        let safe_levels = if max_row_bytes == u64::MAX {
            usize::MAX
        } else {
            let max_bits = max_row_bytes.saturating_mul(8);
            let per_level = self.max_level_hard_bits().max(1);
            usize::try_from(max_bits.saturating_sub(ROW_END_BITS) / per_level).unwrap_or(usize::MAX)
        };
        let mut open_row_start_at = u64::MAX;
        let mut open_row_scanned_at = 0u64;
        let mut open_row_bits = ROW_END_BITS;

        let mut row = 0usize;
        let mut cur = self.ahead.head;
        let mut walk = LevelWalk::new(cur);
        let mut est_lpr = 8usize;

        'outer: while row < n {
            if cur == self.ahead.rep.len() {
                if walk.rows >= 4 {
                    est_lpr = ((cur - walk.start) / walk.rows).clamp(1, 64);
                }
                walk.flush(self, cur)?;
                self.ahead.rep.clear();
                self.ahead.def.clear();
                self.ahead.head = 0;
                self.ahead.offset = self.stream;
                cur = 0;
                walk.start = 0;

                // At a clean buffer boundary on an unselected run, skip
                // sparse omitted pages, whole OffsetIndex/V2 pages, or
                // intra-page gaps directly without unpacking levels into `ahead`.
                if !mask.bit(row) {
                    let gap = mask.leading_zeros_from(row).min(n - row);
                    if self.pages.is_sparse() || gap >= 16 {
                        if self.ahead.ended {
                            break 'outer;
                        }
                        let (starts, at_start) = self.skip_stream(gap)?;
                        self.rows_begun += starts as u64;
                        if !self.pages.is_sparse() {
                            self.ahead.ended = !at_start;
                        }
                        self.ahead.offset = self.stream;
                        if at_start && self.rows_begun >= self.num_rows {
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

                if self.ahead.ended {
                    break 'outer;
                }
                let block_cap = match rows_before_zero_word(&mask, row, 512) {
                    Some(rows_to_gap) => rows_to_gap
                        .saturating_mul(est_lpr)
                        .saturating_add(est_lpr.saturating_mul(2))
                        .clamp(SPARSE_SCAN_BLOCK, SCAN_BLOCK),
                    None => SCAN_BLOCK,
                };
                while cur == self.ahead.rep.len() {
                    if !self.decode_block(block_cap)? {
                        if !self.pages.is_sparse() {
                            self.ahead.ended = true;
                        }
                        break 'outer;
                    }
                }
            }

            // `cur` is the first level of `row`.
            if self.ahead.rep[cur] != 0 {
                return Err(not_a_row_start(self.ahead.rep[cur]));
            }
            self.rows_begun += 1;
            if self.rows_begun > self.num_rows {
                return Err(too_many_rows(self.num_rows));
            }

            let mut scan_pos = cur + 1;
            loop {
                let len = self.ahead.rep.len();
                let mut closed_row = false;
                while scan_pos < len {
                    let rem = len - scan_pos;
                    let (mut zero_bits, chunk_len) = if rem >= SCAN_CHUNK {
                        let chunk: &[u8; SCAN_CHUNK] = self.ahead.rep
                            [scan_pos..scan_pos + SCAN_CHUNK]
                            .try_into()
                            .expect("len >= SCAN_CHUNK");
                        (mask::eq(chunk, 0), SCAN_CHUNK)
                    } else {
                        let mut bits = 0u64;
                        for (j, &r) in self.ahead.rep[scan_pos..len].iter().enumerate() {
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
                        && self.rows_begun + (SCAN_CHUNK as u64) <= self.num_rows
                        && safe_levels >= 1
                    {
                        // First `0` at `base` closes the open row `cur..base`.
                        let want0 = mask.bit(row);
                        if want0 && base - cur > safe_levels {
                            self.check_row_hard_limit(cur, base, max_row_bytes)?;
                        }
                        walk.record_row(self, cur, base, want0)?;
                        row += 1;
                        // The remaining 63 `0`s (`base + 1..=base + 63`) each
                        // close a single-level row and leave row `row + 63`
                        // open at `base + 63`.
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
                        self.rows_begun += SCAN_CHUNK as u64;
                        scan_pos = base + SCAN_CHUNK;
                        continue;
                    }
                    while zero_bits != 0 {
                        let tz = zero_bits.trailing_zeros() as usize;
                        zero_bits &= zero_bits - 1;
                        let z = base + tz;
                        let want = mask.bit(row);
                        if want && z - cur > safe_levels {
                            self.check_row_hard_limit(cur, z, max_row_bytes)?;
                        }
                        walk.record_row(self, cur, z, want)?;
                        cur = z;
                        row += 1;
                        if row == n {
                            break 'outer;
                        }
                        self.rows_begun += 1;
                        if self.rows_begun > self.num_rows {
                            return Err(too_many_rows(self.num_rows));
                        }
                    }
                    scan_pos = base + chunk_len;
                }

                // Reached end of `self.ahead.rep` while inside `row`.
                if self
                    .loaded
                    .back()
                    .is_some_and(|p| p.row_bounded && p.levels_left == 0)
                {
                    let want = mask.bit(row);
                    let row_end = self.ahead.rep.len();
                    if want && row_end - cur > safe_levels {
                        self.check_row_hard_limit(cur, row_end, max_row_bytes)?;
                    }
                    walk.record_row(self, cur, row_end, want)?;
                    cur = row_end;
                    row += 1;
                    closed_row = true;
                }
                if closed_row {
                    continue 'outer;
                }

                // Flush completed block before `cur`.
                walk.flush(self, cur)?;

                if self.ahead.ended {
                    let want = mask.bit(row);
                    let row_end = self.ahead.rep.len();
                    if want && row_end - cur > safe_levels {
                        self.check_row_hard_limit(cur, row_end, max_row_bytes)?;
                    }
                    walk.record_row(self, cur, row_end, want)?;
                    cur = row_end;
                    row += 1;
                    break 'outer;
                }

                // Multi-block unselected row: discard its buffered prefix and
                // skip the remaining continuation levels in O(1) memory/time
                // via `skip_stream(0)` instead of decoding them into `ahead`.
                if !mask.bit(row) {
                    let open_levels = self.ahead.rep.len() - cur;
                    if open_levels > 0 {
                        self.consume(open_levels, false, BufMode::Auto)?;
                    }
                    self.ahead.rep.clear();
                    self.ahead.def.clear();
                    self.ahead.head = 0;
                    self.ahead.offset = self.stream;
                    cur = 0;
                    walk.start = 0;
                    let (starts, at_start) = self.skip_stream(0)?;
                    debug_assert_eq!(starts, 0);
                    self.ahead.offset = self.stream;
                    row += 1;
                    if !at_start {
                        if !self.pages.is_sparse() {
                            self.ahead.ended = true;
                        }
                        break 'outer;
                    }
                    if row >= n {
                        break 'outer;
                    }
                    continue 'outer;
                }

                // Multi-block selected row: compact consumed levels and enforce
                // `max_row_bytes` incrementally in O(N) before decoding more.
                if self.ahead.head >= SCAN_BLOCK && self.ahead.head * 2 >= self.ahead.rep.len() {
                    let drop = self.ahead.head;
                    self.ahead.rep.drain(..drop);
                    self.ahead.def.drain(..drop);
                    self.ahead.offset += drop as u64;
                    self.ahead.head = 0;
                    cur -= drop;
                    walk.start -= drop;
                }
                if max_row_bytes != u64::MAX {
                    let row_start_at = self.ahead.offset + cur as u64;
                    if open_row_start_at != row_start_at {
                        open_row_start_at = row_start_at;
                        open_row_scanned_at = row_start_at;
                        open_row_bits = ROW_END_BITS;
                    }
                    let scan_from = usize::try_from(open_row_scanned_at - self.ahead.offset)
                        .expect("open_row_scanned_at >= ahead.offset");
                    let row_end = self.ahead.rep.len();
                    let costs = self.costs();
                    for (&r, &d) in self.ahead.rep[scan_from..row_end]
                        .iter()
                        .zip(&self.ahead.def[scan_from..row_end])
                    {
                        open_row_bits = open_row_bits.saturating_add(costs.level(r, d));
                    }
                    open_row_scanned_at = self.ahead.offset + row_end as u64;
                    let page_bits: u64 = self
                        .loaded
                        .iter()
                        .map(|p| p.held.saturating_mul(8))
                        .fold(0, u64::saturating_add);
                    let est = open_row_bits.saturating_add(page_bits).div_ceil(8);
                    if est > max_row_bytes {
                        return Err(row_too_large_leaf(est, max_row_bytes));
                    }
                }

                let prev_len = self.ahead.rep.len();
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
                while self.ahead.rep.len() == prev_len {
                    if !self.decode_block(cont_cap)? {
                        if !self.pages.is_sparse() {
                            self.ahead.ended = true;
                        }
                        break;
                    }
                    if self.ahead.rep.len() > prev_len {
                        got_more = true;
                    }
                }
                if !got_more {
                    let want = mask.bit(row);
                    let row_end = self.ahead.rep.len();
                    if want && row_end - cur > safe_levels {
                        self.check_row_hard_limit(cur, row_end, max_row_bytes)?;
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
        self.ahead.scanned = self.ahead.head;
        self.ahead.open = false;
        self.ahead.ends.clear();
        self.ahead.ends_head = 0;
        self.rows_left -= row as u64;
        self.rows_begun = self.num_rows - self.rows_left;
        let new_head_at = self.ahead.head_at();
        let future_pages: u64 = self
            .loaded
            .iter()
            .filter(|p| p.carried_from > new_head_at)
            .map(|p| p.held.saturating_mul(8))
            .fold(0, u64::saturating_add);
        self.ahead.base_bits = self.ahead.bits;
        self.ahead.base_soft = self.ahead.soft;
        self.ahead.bits = self.ahead.bits.saturating_add(future_pages);
        self.ahead.soft = self.ahead.soft.saturating_add(future_pages);
        Ok(row)
    }

    /// Skips levels in the pages, after the buffer, up to the start of row
    /// `rows` (from 0, the next level of repetition level 0 starting row
    /// 0): returns the rows started, and whether it ended at such a start
    /// rather than at the end of the chunk.
    fn skip_stream(&mut self, rows: usize) -> Result<(usize, bool)> {
        let mut starts = 0;
        loop {
            match self.loaded.front().map(|p| p.levels_left) {
                Some(0) => {
                    self.loaded.pop_front();
                    continue;
                }
                Some(_) => {}
                None => {
                    let Some(header) = self.pop_data_page()? else {
                        if self.pages.is_sparse() {
                            let rem = rows - starts;
                            starts += rem;
                            let at_start = self.rows_begun + (starts as u64) < self.num_rows;
                            return Ok((starts, at_start));
                        }
                        return Ok((starts, false));
                    };
                    if header.rows == 0 {
                        continue;
                    }
                    if self.pages.is_sparse()
                        && let Some(loc) = header.location
                    {
                        let current_row = self.rows_begun + starts as u64;
                        if loc.first_row_index > current_row {
                            let gap = usize::try_from(loc.first_row_index - current_row)
                                .unwrap_or(usize::MAX);
                            let rem = rows - starts;
                            if gap >= rem {
                                self.stashed = Some(header);
                                starts += rem;
                                self.fresh = true;
                                let at_start = self.rows_begun + (starts as u64) < self.num_rows;
                                return Ok((starts, at_start));
                            }
                            starts += gap;
                            self.fresh = true;
                        }
                    }
                    // Prefer the authoritative `num_rows` inside a Data Page v2
                    // header over the footer `OffsetIndex`; Data Page v1 lacks
                    // `num_rows`, so fall back to the validated `OffsetIndex`.
                    let page_rows = match header.kind {
                        DataKind::V2 { num_rows, .. } => Some(num_rows as usize),
                        DataKind::V1 { .. } => header.location.map(|loc| loc.row_count as usize),
                    };
                    if let Some(page_rows) = page_rows
                        && page_rows <= rows - starts
                    {
                        starts += page_rows;
                        self.stream += header.rows as u64;
                        self.fresh = true;
                        self.pages.record_page_skipped();
                        if starts == rows && self.rows_begun + (starts as u64) < self.num_rows {
                            return Ok((starts, true));
                        }
                    } else {
                        let page = self.load(&header)?;
                        self.loaded.push_back(page);
                    }
                    continue;
                }
            }

            let fresh = std::mem::replace(&mut self.fresh, false);
            let Some(page) = self.loaded.front_mut() else {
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
            self.stream += skip.levels as u64;
            if page.levels_left > 0 {
                let values = decoders.def.count_max(skip.levels)?;
                if values > 0 {
                    skip_leaf_values(self.family.as_mut(), &mut decoders.values, values)?;
                }
            }
            if skip.at_row_start
                || (page.row_bounded
                    && page.levels_left == 0
                    && starts == rows
                    && self.rows_begun + (starts as u64) < self.num_rows)
            {
                if !skip.at_row_start {
                    self.fresh = true;
                }
                return Ok((starts, true));
            }
        }
    }

    /// [`NestedLeafDecode::skip`] of a leaf with lists.
    fn skip_ahead(&mut self, n: usize) -> Result<usize> {
        let n = self.left(n);
        if n == 0 {
            return Ok(0);
        }
        if (self.ahead.head >= self.ahead.rep.len() / 2 && self.ahead.rep.len() >= SCAN_BLOCK)
            || (self.ahead.ends_head >= self.ahead.ends.len() / 2 && self.ahead.ends.len() >= 256)
        {
            self.ahead.compact();
        }
        let mut fast_passed = None;
        if self.ahead.scanned < self.ahead.rep.len() && self.ahead.ready() < n {
            let unscanned = &self.ahead.rep[self.ahead.scanned..];
            if self.ahead.open || unscanned[0] == 0 {
                let starts = count_eq(unscanned, 0);
                let total_in_ahead = self.ahead.ready() + usize::from(self.ahead.open) + starts;
                if total_in_ahead < n && self.rows_begun + (starts as u64) <= self.num_rows {
                    self.rows_begun += starts as u64;
                    fast_passed = Some(total_in_ahead);
                }
            }
        }
        let passed = if let Some(passed) = fast_passed {
            passed
        } else {
            while self.ahead.scanned < self.ahead.rep.len() && self.ahead.ready() < n {
                self.scan(n, u64::MAX, u64::MAX)?;
            }
            if self.ahead.open
                && self.ahead.scanned == self.ahead.rep.len()
                && self
                    .loaded
                    .back()
                    .is_some_and(|p| p.row_bounded && p.levels_left == 0)
            {
                self.ahead.close_open_row();
            }
            let ready = self.ahead.ready();
            if n <= ready {
                self.take_rows(n, false)?;
                return Ok(n);
            }
            ready + usize::from(self.ahead.open)
        };

        // The whole buffer, the row it ends in, and rows after it
        let ended = self.ahead.ended;
        let rest = self.ahead.rep.len() - self.ahead.head;
        self.consume(rest, false, BufMode::Auto)?;
        let a = &mut self.ahead;
        a.rep.clear();
        a.def.clear();
        a.ends.clear();
        (a.head, a.scanned, a.ends_head, a.open) = (0, 0, 0, false);
        let (mut passed, mut cut) = (passed, false);
        if !ended {
            let (starts, at_start) = self.skip_stream(n - passed)?;
            self.rows_begun += starts as u64;
            passed += starts;
            cut = at_start;
            self.ahead.ended = !at_start;
        }
        let a = &mut self.ahead;
        a.offset = self.stream;
        (a.base_bits, a.base_soft) = (a.bits, a.soft);
        if cut && self.rows_begun >= self.num_rows {
            return Err(too_many_rows(self.num_rows));
        }
        let passed = passed.min(n);
        self.rows_left -= passed as u64;
        Ok(passed)
    }

    /// The levels left in the page being read of a leaf without lists,
    /// loading the next data page when it has none; `None` at the end of
    /// the chunk.
    fn page_levels(&mut self) -> Result<Option<usize>> {
        loop {
            match self.loaded.front().map(|p| p.levels_left) {
                Some(0) => {
                    self.loaded.pop_front();
                }
                Some(left) => return Ok(Some(left)),
                None => {
                    if !self.load_next()? {
                        return Ok(None);
                    }
                }
            }
        }
    }

    /// [`NestedLeafDecode::read`] of a leaf without lists: a row per level.
    fn read_flat(&mut self, n: usize) -> Result<(usize, usize)> {
        let n = self.left(n);
        let max_def = self.shape.max_def;
        self.ahead.compact();
        self.ahead.def.clear();
        let (mut rows, mut at_max) = (0, 0);
        let mut all_max = max_def > 0;
        while rows < n {
            let Some(left) = self.page_levels()? else {
                break;
            };
            let take = (n - rows).min(left);
            let Self {
                loaded,
                ahead,
                shape,
                family,
                pages,
                dictionary,
                batch,
                scratch,
                selected_dict,
                ..
            } = self;
            let Some(page) = loaded.front_mut() else {
                break;
            };
            if all_max {
                let k = page.pinned.get_mut().def.skip_max_runs(take)?;
                if k == take {
                    let total = batch
                        .len()
                        .saturating_add(selected_dict.slots)
                        .saturating_add(take);
                    if total > family.max_rows() {
                        return Err(too_large(total));
                    }
                    let (decoders, buffer) = page.pinned.split_mut();
                    match &mut decoders.values {
                        LeafValues::DictKeys { indices, dict_len } => {
                            indices.decode_checked(take, *dict_len, &mut selected_dict.keys)?;
                            selected_dict.push_valid(take);
                        }
                        LeafValues::Materialized(values) => {
                            selected_dict.flush(
                                family.as_mut(),
                                pages,
                                dictionary,
                                batch,
                                true,
                                false,
                            )?;
                            family.reserve(take)?;
                            batch.reserve(take)?;
                            let page_ctl = PageCtl {
                                buffer,
                                values_start: page.values_start,
                                id: page.id,
                                rows_left: page.buffered + page.levels_left,
                                buf_mode: BufMode::Auto,
                            };
                            let t = family.dense(values.as_mut(), &page_ctl, take)?;
                            if t < take {
                                return Err(too_large(total));
                            }
                            batch.valid(take);
                        }
                    }
                    at_max += take;
                    page.levels_left -= take;
                    rows += take;
                    self.cursor_row += take as u64;
                    continue;
                }
                let at = rows;
                ahead.def.resize(rows + k, max_def);
                page.pinned.get_mut().def.decode(take - k, &mut ahead.def)?;
                all_max = false;
                let def = &ahead.def[at..];
                let mut sink = ValuesSink {
                    family: family.as_mut(),
                    pages,
                    dictionary,
                    batch,
                    scratch,
                    selected_dict,
                    prefer_cached: true,
                    buf_mode: BufMode::Auto,
                };
                at_max += take_values(page, take, def, shape, &mut sink)?;
                page.levels_left -= take;
                rows += take;
                self.cursor_row += take as u64;
                continue;
            }
            let at = ahead.def.len();
            if max_def > 0 {
                page.pinned.get_mut().def.decode(take, &mut ahead.def)?;
            }
            let def = ahead.def.get(at..).unwrap_or_default();
            let mut sink = ValuesSink {
                family: family.as_mut(),
                pages,
                dictionary,
                batch,
                scratch,
                selected_dict,
                prefer_cached: true,
                buf_mode: BufMode::Auto,
            };
            at_max += take_values(page, take, def, shape, &mut sink)?;
            page.levels_left -= take;
            rows += take;
            self.cursor_row += take as u64;
        }
        self.ahead.last = 0..self.ahead.def.len();
        self.rows_left -= rows as u64;
        self.decoded += rows as u64;
        Ok((rows, at_max))
    }

    /// [`NestedLeafDecode::skip`] of a leaf without lists.
    fn skip_flat(&mut self, n: usize) -> Result<usize> {
        let n = self.left(n);
        let mut rows = 0;
        while rows < n {
            match self.loaded.front().map(|p| p.levels_left) {
                Some(0) => {
                    self.loaded.pop_front();
                    continue;
                }
                Some(_) => {}
                None => {
                    let Some(header) = self.pop_data_page()? else {
                        if self.pages.is_sparse() {
                            let rem = n - rows;
                            rows += rem;
                            self.cursor_row += rem as u64;
                        }
                        break;
                    };
                    if self.pages.is_sparse()
                        && let Some(loc) = header.location
                        && loc.first_row_index > self.cursor_row
                    {
                        let gap = usize::try_from(loc.first_row_index - self.cursor_row)
                            .unwrap_or(usize::MAX);
                        let rem = n - rows;
                        if gap >= rem {
                            self.stashed = Some(header);
                            rows += rem;
                            self.cursor_row += rem as u64;
                            break;
                        }
                        rows += gap;
                        self.cursor_row = loc.first_row_index;
                    }
                    if header.rows <= n - rows {
                        rows += header.rows;
                        self.cursor_row += header.rows as u64;
                        self.pages.record_page_skipped();
                    } else {
                        let page = self.load(&header)?;
                        self.loaded.push_back(page);
                    }
                    continue;
                }
            }
            let Some(page) = self.loaded.front_mut() else {
                break;
            };
            let take = (n - rows).min(page.levels_left);
            if take < page.levels_left {
                let decoders = page.pinned.get_mut();
                let values = match self.shape.max_def {
                    0 => take,
                    _ => decoders.def.count_max(take)?,
                };
                if values > 0 {
                    skip_leaf_values(self.family.as_mut(), &mut decoders.values, values)?;
                }
            }
            page.levels_left -= take;
            rows += take;
            self.cursor_row += take as u64;
        }
        self.rows_left -= rows as u64;
        Ok(rows)
    }
}

/// Stack walker for up to [`SCAN_BLOCK`] repeated levels during
/// [`NestedLeaf::take_selected_mask_repeated`].
struct LevelWalk {
    start: usize,
    rows: usize,
    sel_rows: usize,
    sel_levels: usize,
    bits: [u64; SCAN_BLOCK / 64],
}

impl LevelWalk {
    #[inline]
    fn new(start: usize) -> Self {
        Self {
            start,
            rows: 0,
            sel_rows: 0,
            sel_levels: 0,
            bits: [0u64; SCAN_BLOCK / 64],
        }
    }

    #[inline]
    fn flush(&mut self, leaf: &mut NestedLeaf, cur: usize) -> Result<()> {
        if cur > self.start {
            leaf.flush_masked_repeated_block(
                self.start,
                cur,
                self.rows,
                self.sel_rows,
                self.sel_levels,
                &mut self.bits,
            )?;
            self.start = cur;
            self.rows = 0;
            self.sel_rows = 0;
            self.sel_levels = 0;
        }
        Ok(())
    }

    #[inline(always)]
    fn record_row(
        &mut self,
        leaf: &mut NestedLeaf,
        cur: usize,
        row_end: usize,
        want: bool,
    ) -> Result<()> {
        let rlen = row_end - cur;
        if row_end - self.start > SCAN_BLOCK {
            self.flush(leaf, cur)?;
            if rlen > SCAN_BLOCK {
                leaf.flush_masked_repeated_span(cur, row_end, 1, want)?;
                self.start = row_end;
                return Ok(());
            }
        }
        if want {
            set_bit_range(&mut self.bits, cur - self.start, rlen);
            self.sel_rows += 1;
            self.sel_levels += rlen;
        }
        self.rows += 1;
        Ok(())
    }
}

/// ORs the low `count` (`<= 63`) bits of `bits` into `words` starting at bit
/// `start` (`start + count <= words.len() * 64`).
#[inline(always)]
fn or_bits_at(words: &mut [u64], start: usize, bits: u64, count: usize) {
    debug_assert!(count < 64 && start + count <= words.len() * 64);
    let wi = start >> 6;
    let bi = start & 63;
    words[wi] |= bits << bi;
    if bi + count > 64 {
        words[wi + 1] |= bits >> (64 - bi);
    }
}

/// Sets `count` consecutive bits starting at `start` in `words`.
#[inline(always)]
fn set_bit_range(words: &mut [u64], start: usize, count: usize) {
    if count == 0 {
        return;
    }
    let first_word = start >> 6;
    let first_bit = start & 63;
    if count <= 64 - first_bit {
        let mask = if count == 64 {
            u64::MAX
        } else {
            ((1u64 << count) - 1) << first_bit
        };
        words[first_word] |= mask;
        return;
    }
    set_bit_range_multi(words, start, count);
}

#[inline(never)]
fn set_bit_range_multi(words: &mut [u64], start: usize, count: usize) {
    let end = start + count;
    let first_word = start >> 6;
    let first_bit = start & 63;
    let last_word = (end - 1) >> 6;
    let last_bit = (end - 1) & 63;
    words[first_word] |= u64::MAX << first_bit;
    for w in &mut words[first_word + 1..last_word] {
        *w = u64::MAX;
    }
    let tail = if last_bit == 63 {
        u64::MAX
    } else {
        (1u64 << (last_bit + 1)) - 1
    };
    words[last_word] |= tail;
}

/// Scans forward from `row` up to `max_scan` rows looking for a clustered gap
/// of at least 128 consecutive unselected rows; returns the row distance to the
/// start of that gap so [`NestedLeaf::take_selected_mask_repeated`] avoids
/// eagerly decoding unselected trailing levels into the gap without triggering
/// false positives on 5% scattered masks.
#[inline]
fn rows_before_zero_word(mask: &MaskSlice<'_>, row: usize, max_scan: usize) -> Option<usize> {
    let total_rem = mask.len().saturating_sub(row);
    let limit = total_rem.min(max_scan);
    let mut off = 0usize;
    let mut zero_run = 0usize;
    let mut gap_start = 0usize;
    while off < limit || (zero_run > 0 && off < total_rem) {
        let (w, width) = mask.word_at(row + off);
        if w == 0 {
            if zero_run == 0 {
                gap_start = off;
            }
            zero_run += width;
            if zero_run >= 128 {
                return Some(gap_start);
            }
        } else {
            let lead = w.trailing_zeros() as usize;
            if zero_run > 0 && zero_run + lead >= 128 {
                return Some(gap_start);
            }
            let trail = if width == 64 {
                w.leading_zeros() as usize
            } else {
                0
            };
            if trail > 0 {
                gap_start = off + (64 - trail);
                zero_run = trail;
            } else {
                zero_run = 0;
            }
        }
        off += width;
    }
    None
}

/// Counts maximal contiguous runs of `1` bits in `mask` (one pass over packed
/// 64-bit words, ~50 ns per 8,192-row page).
#[inline]
fn count_mask_runs(mask: &MaskSlice<'_>) -> usize {
    let len = mask.len();
    let mut runs = 0usize;
    let mut prev_msb = 0u64;
    let mut pos = 0usize;
    while pos < len {
        let (w, width) = mask.word_at(pos);
        let shifted = (w << 1) | prev_msb;
        runs += (w & !shifted).count_ones() as usize;
        prev_msb = if width == 64 { w >> 63 } else { 0 };
        pos += width;
    }
    runs
}

/// Packed 64-bit word builder for projected value-selection bitmaps.
struct WordMaskBuilder<'a> {
    words: &'a mut Vec<u64>,
    cur: u64,
    used: u32,
    len: usize,
    selected: usize,
}

impl<'a> WordMaskBuilder<'a> {
    #[inline]
    fn new(words: &'a mut Vec<u64>) -> Self {
        words.clear();
        Self {
            words,
            cur: 0,
            used: 0,
            len: 0,
            selected: 0,
        }
    }

    #[inline]
    fn push_bits(&mut self, bits: u64, count: u32) {
        if count == 0 {
            return;
        }
        self.len += count as usize;
        self.selected += bits.count_ones() as usize;
        let avail = 64 - self.used;
        if count < avail {
            self.cur |= bits << self.used;
            self.used += count;
        } else {
            self.words.push(self.cur | (bits << self.used));
            let rem = count - avail;
            self.cur = if rem == 0 { 0 } else { bits >> avail };
            self.used = rem;
        }
    }

    #[inline]
    fn push_zeros(&mut self, mut count: usize) {
        if count == 0 {
            return;
        }
        self.len += count;
        let avail = (64 - self.used) as usize;
        if count < avail {
            self.used += count as u32;
            return;
        }
        self.words.push(self.cur);
        count -= avail;
        self.cur = 0;
        let full = count / 64;
        if full > 0 {
            self.words.resize(self.words.len() + full, 0);
        }
        self.used = (count % 64) as u32;
    }

    #[inline]
    fn push_ones(&mut self, mut count: usize) {
        if count == 0 {
            return;
        }
        self.len += count;
        self.selected += count;
        let avail = (64 - self.used) as usize;
        if count < avail {
            self.cur |= ((1u64 << count) - 1) << self.used;
            self.used += count as u32;
            return;
        }
        self.words.push(self.cur | (u64::MAX << self.used));
        count -= avail;
        let full = count / 64;
        if full > 0 {
            self.words.resize(self.words.len() + full, u64::MAX);
        }
        let rem = count % 64;
        self.cur = if rem == 0 { 0 } else { (1u64 << rem) - 1 };
        self.used = rem as u32;
    }

    #[inline]
    fn finish(self) -> (usize, usize) {
        if self.used > 0 {
            self.words.push(self.cur);
        }
        (self.len, self.selected)
    }
}

/// Result of projecting `(def, level_mask)` to value coordinates.
struct ProjectedMask {
    total_vals: usize,
    sel_vals: usize,
    total_slots: usize,
    all_slots_valid: bool,
}

/// Projects `level_mask` across `def` (`max_def > 0`) into packed value-selection
/// words (`value_mask_words`) and surviving slot validity (`slot_val_bits` when
/// `max_def > slot_def` and at least one surviving slot is null).
#[inline(never)]
fn project_mask(
    def: &[u8],
    level_mask: &MaskSlice<'_>,
    max_def: u8,
    slot_def: u8,
    value_mask_words: &mut Vec<u64>,
    slot_val_bits: &mut BitBufferBuilder,
) -> ProjectedMask {
    #[cfg(target_arch = "x86_64")]
    if par1_kernel::cpu::has_fast_bmi2() {
        // SAFETY: `has_fast_bmi2()` verified BMI2 support once for this call.
        return unsafe {
            project_mask_bmi2(
                def,
                level_mask,
                max_def,
                slot_def,
                value_mask_words,
                slot_val_bits,
            )
        };
    }
    project_mask_with(
        def,
        level_mask,
        max_def,
        slot_def,
        value_mask_words,
        slot_val_bits,
        pext_u64_portable,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn project_mask_bmi2(
    def: &[u8],
    level_mask: &MaskSlice<'_>,
    max_def: u8,
    slot_def: u8,
    value_mask_words: &mut Vec<u64>,
    slot_val_bits: &mut BitBufferBuilder,
) -> ProjectedMask {
    project_mask_with(
        def,
        level_mask,
        max_def,
        slot_def,
        value_mask_words,
        slot_val_bits,
        |src, mask| std::arch::x86_64::_pext_u64(src, mask),
    )
}

#[inline(always)]
fn project_mask_with(
    def: &[u8],
    level_mask: &MaskSlice<'_>,
    max_def: u8,
    slot_def: u8,
    value_mask_words: &mut Vec<u64>,
    slot_val_bits: &mut BitBufferBuilder,
    extract: impl Fn(u64, u64) -> u64,
) -> ProjectedMask {
    let len = def.len();
    debug_assert_eq!(len, level_mask.len());
    let mut vm = WordMaskBuilder::new(value_mask_words);
    let need_slots = max_def > slot_def;
    let mut total_slots = 0usize;
    let mut all_slots_valid = true;

    let mut i = 0usize;
    while i < len {
        let rem = len - i;
        let (sel_word, width) = level_mask.word_at(i);
        debug_assert_eq!(width, rem.min(64));
        let (val_word, slot_word) = if rem >= 64 {
            let chunk: &[u8; 64] = def[i..i + 64].try_into().expect("rem >= 64");
            let vw = mask::eq(chunk, max_def);
            let sw = if !need_slots {
                vw
            } else if slot_def == 0 {
                u64::MAX
            } else {
                mask::ge(chunk, slot_def)
            };
            (vw, sw)
        } else {
            let (chunk, valid_bits) = mask::pad(&def[i..len]);
            let vw = mask::eq(&chunk, max_def) & valid_bits;
            let sw = if !need_slots {
                vw
            } else if slot_def == 0 {
                valid_bits
            } else {
                mask::ge(&chunk, slot_def) & valid_bits
            };
            (vw, sw)
        };

        let width_mask = if width == 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };

        if val_word == width_mask {
            vm.push_bits(sel_word, width as u32);
        } else if val_word != 0 {
            let val_cnt = val_word.count_ones();
            if sel_word == 0 {
                vm.push_zeros(val_cnt as usize);
            } else if sel_word == width_mask {
                vm.push_ones(val_cnt as usize);
            } else {
                vm.push_bits(extract(sel_word, val_word), val_cnt);
            }
        }

        if need_slots {
            let sel_slot = sel_word & slot_word;
            if sel_slot != 0 {
                let slot_cnt = sel_slot.count_ones() as usize;
                let sel_valid = sel_slot & val_word;
                if sel_valid == sel_slot {
                    if !all_slots_valid {
                        slot_val_bits.append_n(slot_cnt, true);
                    }
                } else {
                    if all_slots_valid {
                        slot_val_bits.truncate(0);
                        slot_val_bits.append_n(total_slots, true);
                        all_slots_valid = false;
                    }
                    if sel_valid == 0 {
                        slot_val_bits.append_n(slot_cnt, false);
                    } else {
                        let sbits = extract(val_word, sel_slot);
                        slot_val_bits.append_word(sbits, slot_cnt);
                    }
                }
                total_slots += slot_cnt;
            }
        }

        i += width;
    }

    let (total_vals, sel_vals) = vm.finish();
    if !need_slots {
        total_slots = sel_vals;
    }
    debug_assert!(!all_slots_valid || total_slots == sel_vals);
    ProjectedMask {
        total_vals,
        sel_vals,
        total_slots,
        all_slots_valid,
    }
}

/// Packs selected `rep` (and optional `def`) bytes directly from aligned
/// 64-bit mask words into pre-reserved output buffers, handling full words in
/// one 64-byte copy and partial words via intra-word run copies.
#[inline(never)]
fn pack_levels(
    src_rep: &[u8],
    src_def: Option<&[u8]>,
    words: &[u64],
    expected: usize,
    dst_rep: &mut Vec<u8>,
    dst_def: &mut Vec<u8>,
) {
    debug_assert!(src_def.is_none_or(|d| d.len() == src_rep.len()));
    dst_rep.reserve(expected);
    let rep_old = dst_rep.len();
    let rep_dst = dst_rep.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    let rep_src = src_rep.as_ptr();

    let (def_old, def_dst, def_src) = match src_def {
        Some(def) => {
            dst_def.reserve(expected);
            (
                dst_def.len(),
                dst_def.spare_capacity_mut().as_mut_ptr().cast::<u8>(),
                Some(def.as_ptr()),
            )
        }
        None => (0, std::ptr::null_mut(), None),
    };

    let mut out = 0usize;
    for (wi, &word) in words.iter().enumerate() {
        if word == 0 {
            continue;
        }
        let base = wi * 64;
        if word == u64::MAX {
            debug_assert!(base + 64 <= src_rep.len());
            debug_assert!(out + 64 <= expected);
            // SAFETY: every set bit in `words` lies within `0..src_rep.len()`,
            // total set bits equal `expected`, and both destination vectors
            // reserved at least `expected` spare bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(rep_src.add(base), rep_dst.add(out), 64);
                if let Some(d_src) = def_src {
                    std::ptr::copy_nonoverlapping(d_src.add(base), def_dst.add(out), 64);
                }
            }
            out += 64;
            continue;
        }
        let mut w = word;
        while w != 0 {
            let tz = w.trailing_zeros() as usize;
            let shifted = w >> tz;
            let run = shifted.trailing_ones() as usize;
            debug_assert!(base + tz + run <= src_rep.len());
            debug_assert!(out + run <= expected);
            // SAFETY: as above; `base + tz..base + tz + run` lies within `src_rep`
            // (and `src_def` when present) and `out..out + run` within reserved spare capacity.
            unsafe {
                std::ptr::copy_nonoverlapping(rep_src.add(base + tz), rep_dst.add(out), run);
                if let Some(d_src) = def_src {
                    std::ptr::copy_nonoverlapping(d_src.add(base + tz), def_dst.add(out), run);
                }
            }
            out += run;
            if tz + run >= 64 {
                break;
            }
            w = (shifted >> run) << (tz + run);
        }
    }
    debug_assert_eq!(out, expected);
    // SAFETY: exactly `out` bytes were initialized at `dst_rep[rep_old..]`
    // (and `dst_def[def_old..]` when `src_def.is_some()`).
    unsafe {
        dst_rep.set_len(rep_old + out);
        if def_src.is_some() {
            dst_def.set_len(def_old + out);
        }
    }
}

/// Copies the bytes of `src` at bit positions selected by `mask` into `dst`.
#[inline]
fn copy_selected_bytes(src: &[u8], mask: &MaskSlice<'_>, dst: &mut Vec<u8>) {
    #[cfg(target_endian = "little")]
    {
        compact_copy_into(src, &mask.bit_chunks(), dst);
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.reserve(mask.selected());
        for run in mask.runs_in(0, src.len()) {
            dst.extend_from_slice(&src[run.start..run.end]);
        }
    }
}

/// Masked value decode shared by non-repeated and repeated nested
/// leaves. Returns [`MaskedStep::Done`] if handled or [`MaskedStep::Fallback`]
/// with zero value-stream state modified so the caller can fall back to per-run
/// decoding.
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
        .saturating_add(sink.selected_dict.slots)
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
                true,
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
                scratch: sink.scratch,
                scratch_keys,
                batch: sink.batch,
            };
            sink.family.decode_masked(values.as_mut(), mask, &mut ctl)
        }
    }
}

/// Decodes `count` non-null values directly into `sink` (used as fallback when
/// all rows in a non-repeated page slice had `def == max_def`).
fn take_all_max_values(page: &mut LeafPage, count: usize, sink: &mut ValuesSink<'_>) -> Result<()> {
    let total = sink
        .batch
        .len()
        .saturating_add(sink.selected_dict.slots)
        .saturating_add(count);
    if total > sink.family.max_rows() {
        return Err(too_large(total));
    }
    let (decoders, buffer) = page.pinned.split_mut();
    match &mut decoders.values {
        LeafValues::DictKeys { indices, dict_len } => {
            indices.decode_checked(count, *dict_len, &mut sink.selected_dict.keys)?;
            sink.selected_dict.push_valid(count);
        }
        LeafValues::Materialized(values) => {
            sink.selected_dict.flush(
                sink.family,
                sink.pages,
                sink.dictionary,
                sink.batch,
                sink.prefer_cached,
                true,
            )?;
            sink.family.reserve(count)?;
            sink.batch.reserve(count)?;
            let page_ctl = PageCtl {
                buffer,
                values_start: page.values_start,
                id: page.id,
                rows_left: page.buffered + page.levels_left,
                buf_mode: sink.buf_mode,
            };
            let t = sink.family.dense(values.as_mut(), &page_ctl, count)?;
            if t < count {
                return Err(too_large(total));
            }
            sink.batch.valid(count);
        }
    }
    Ok(())
}

/// Skips `values` non-null entries on either a materialized or deferred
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
}

/// Decodes the values of the slots of the next `take` levels of `page`,
/// whose definition levels are `def` (empty at a maximum of 0), into
/// `sink`; returns the levels at the maximum.
fn take_values(
    page: &mut LeafPage,
    take: usize,
    def: &[u8],
    shape: &LeafShape,
    sink: &mut ValuesSink<'_>,
) -> Result<usize> {
    let max_def = shape.max_def;
    let slot_def = shape.slot_def();
    // The validity of the slots, in `scratch`, comes with their counts but
    // when every slot is valid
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
    if slots == 0 {
        return Ok(valid);
    }
    let total = sink
        .batch
        .len()
        .saturating_add(sink.selected_dict.slots)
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
                true,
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
    Ok(valid)
}

/// The error of a column chunk whose first level continues a row.
#[cold]
fn not_a_row_start(rep: u8) -> ParquetError {
    ParquetError::General(format!(
        "the first level of a column chunk has repetition level {rep}, not 0: it starts no row"
    ))
}

#[cold]
fn estimate_overflow() -> ParquetError {
    ParquetError::General(
        "the estimated bytes of the levels of a column chunk overflow".to_string(),
    )
}

#[cold]
fn too_many_rows(rows: u64) -> ParquetError {
    ParquetError::General(format!(
        "a column chunk holds more rows than the {rows} of its row group"
    ))
}

#[cold]
fn row_too_large_leaf(bytes: u64, max_row: u64) -> ParquetError {
    ParquetError::General(format!(
        "A nested row holds an estimated {bytes} bytes or more of nested levels and values, past \
         the limit of {max_row} bytes on one row"
    ))
}

#[cold]
fn too_large(slots: usize) -> ParquetError {
    ParquetError::General(format!(
        "the {slots} values of a read of a nested column overflow its array; read with a smaller \
         batch size"
    ))
}

impl NestedLeafDecode for NestedLeaf {
    #[cfg(test)]
    fn extend(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        match self.repeated() {
            true => self.extend_ahead(rows, limit, true),
            false => Ok(true),
        }
    }

    fn extend_uncompacted(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        match self.repeated() {
            true => self.extend_ahead(rows, limit, false),
            false => Ok(true),
        }
    }

    fn begin_selected(&mut self, compact_views: bool, selected_rows: usize, window_rows: usize) {
        self.selected
            .reset(!self.repeated() && self.shape.max_def > 0);
        self.selected_compact_views = compact_views;
        self.selected_rows_hint = selected_rows;
        self.selected_window_rows = window_rows;
        self.selected_initial_rows_left = self.rows_left;
        self.selected_charged_id = None;
        self.selected_dict.clear();
        self.selected_buf_mode = choose_nested_buf_mode(compact_views, selected_rows, window_rows);
        if self.repeated() {
            self.ahead.compact();
        }
    }

    fn extend_selected(&mut self, rows: usize, limit: Limit, sparse: bool) -> Result<bool> {
        match self.repeated() {
            true => self.extend_ahead_with_block(
                rows,
                limit,
                false,
                if sparse {
                    SPARSE_SCAN_BLOCK
                } else {
                    SCAN_BLOCK
                },
            ),
            false => Ok(true),
        }
    }

    fn take_selected(&mut self, rows: usize) -> Result<usize> {
        match self.repeated() {
            true => self.take_selected_repeated(rows),
            false => self.take_selected_flat(rows),
        }
    }

    fn take_selected_mask(&mut self, mask: MaskSlice<'_>, max_row_bytes: u64) -> Result<usize> {
        match self.repeated() {
            true => self.take_selected_mask_repeated(mask, max_row_bytes),
            false => self.take_selected_mask_flat(mask),
        }
    }

    fn selected_bytes(&self) -> u64 {
        self.selected.retained_bytes
    }

    fn finish_selected(&mut self, out: &mut LeafBatch) -> Result<()> {
        let retain_cursor = self.rows_left > 0;
        self.selected_dict.flush(
            self.family.as_mut(),
            &mut self.pages,
            &mut self.dictionary,
            &mut self.batch,
            !self.selected_compact_views,
            retain_cursor,
        )?;
        self.last_read = (self.selected.len, self.selected.at_max);
        let (len, nulls) = self.batch.take_ir();
        let nulls = nulls.filter(|_| self.shape.nullable);
        let values = if self.selected_compact_views {
            self.family.finish_selected_ir(len, nulls)?
        } else {
            self.family.finish_ir(len, nulls)?
        };
        *out = LeafBatch {
            rows: self.selected.rows,
            values: Some(values),
        };
        Ok(())
    }

    fn compact_ahead(&mut self) {
        if self.repeated() {
            self.ahead.compact();
        }
    }

    fn is_repeated(&self) -> bool {
        self.repeated()
    }

    fn is_sparse(&self) -> bool {
        self.pages.is_sparse()
    }

    fn ready(&self) -> usize {
        match self.repeated() {
            true => self.ahead.ready(),
            false => usize::try_from(self.rows_left).unwrap_or(usize::MAX),
        }
    }

    fn held(&self, values: bool) -> u64 {
        if !self.repeated() {
            return 0;
        }
        let a = &self.ahead;
        let ahead = match values {
            true => a.soft - a.base_soft,
            false => a.bits - a.base_bits,
        };
        ahead.saturating_add(self.carry()).div_ceil(8)
    }

    fn first_row(&self) -> u64 {
        if !self.repeated() {
            return 0;
        }
        let a = &self.ahead;
        let end = self.row_end(a.ends_head).map_or(a.bits, |e| e.bits);
        (end - a.base_bits).saturating_add(self.carry()).div_ceil(8)
    }

    fn bytes(&self, rows: usize) -> u64 {
        if !self.repeated() {
            return (rows as u64).saturating_mul(self.row_bits).div_ceil(8);
        }
        let a = &self.ahead;
        let Some(end) = rows
            .min(a.ready())
            .checked_sub(1)
            .and_then(|r| self.row_end(a.ends_head + r))
        else {
            return 0;
        };
        (end.soft - a.base_soft)
            .saturating_add(self.carry())
            .div_ceil(8)
    }

    /// A leaf with lists reads whole rows off the buffer of levels ahead,
    /// decoding levels for the rows not in it first; one without decodes
    /// the levels of its rows from the pages.
    fn read(&mut self, n: usize, out: &mut LeafBatch) -> Result<()> {
        self.selected.active = false;
        self.selected_charged_id = None;
        let (levels, rows, at_max) = match self.repeated() {
            true => {
                let n = self.left(n);
                self.extend_ahead(n, Limit::NONE, true)?;
                let rows = n.min(self.ahead.ready());
                let (levels, at_max) = self.take_rows(rows, true)?;
                (levels, rows, at_max)
            }
            false => {
                let (rows, at_max) = self.read_flat(n)?;
                (rows, rows, at_max)
            }
        };
        self.selected_dict.flush(
            self.family.as_mut(),
            &mut self.pages,
            &mut self.dictionary,
            &mut self.batch,
            true,
            false,
        )?;
        self.last_read = (levels, at_max);
        let (len, nulls) = self.batch.take_ir();
        let nulls = nulls.filter(|_| self.shape.nullable);
        *out = LeafBatch {
            rows,
            values: Some(self.family.finish_ir(len, nulls)?),
        };
        Ok(())
    }

    fn levels(&self) -> LeafLevels<'_> {
        if self.selected.active {
            let def = match self.shape.max_def {
                0 => &[][..],
                _ if self.selected.all_max => &[][..],
                _ => &self.selected.def,
            };
            let rep = match self.repeated() {
                true => &self.selected.rep,
                false => &[][..],
            };
            return LeafLevels {
                def,
                rep,
                len: self.last_read.0,
                at_max: self.last_read.1,
            };
        }
        let a = &self.ahead;
        let range = a.last.clone();
        let def = match self.shape.max_def {
            0 => &[][..],
            _ => a.def.get(range.clone()).unwrap_or_default(),
        };
        let rep = match self.repeated() {
            true => a.rep.get(range).unwrap_or_default(),
            false => &[][..],
        };
        LeafLevels {
            def,
            rep,
            len: self.last_read.0,
            at_max: self.last_read.1,
        }
    }

    /// Buffered rows are passed first; then repetition levels are skipped
    /// a run at a time ([`RepDecoder::skip_rows`]), definition levels
    /// counted a run at a time, and only the values of the slots skipped:
    /// a row of any number of levels in a few bytes costs a few operations,
    /// and nothing is allocated for it. A page not loaded yet that the skip
    /// passes whole is not decompressed.
    ///
    /// # Known limit
    ///
    /// A Data Page v2 of a column with repetition is skipped whole on the
    /// word of its header's `num_rows` (as arrow-rs does): a header that
    /// lies about it puts this leaf at another row than the other leaves of
    /// the field. When the leaves share a nullable node, or a list, the
    /// assembly of the next read finds them disagreeing; when they share
    /// none (the fields of a struct that is not nullable, say), the rows
    /// read are misaligned, without an error, until the chunk ends with a
    /// number of rows that differs from its row group's.
    fn skip(&mut self, n: usize) -> Result<usize> {
        match self.repeated() {
            true => self.skip_ahead(n),
            false => self.skip_flat(n),
        }
    }

    fn rows_left(&self) -> u64 {
        self.rows_left
    }

    fn take_page_metrics(&mut self) -> PageMetrics {
        self.pages.take_metrics()
    }

    fn push_sparse_pages(&mut self, pages: Vec<SparsePage>) {
        self.pages.extend_pages(pages);
    }

    fn record_pages_skipped(&mut self, count: u64) {
        self.pages.record_pages_skipped(count);
    }

    #[cfg(test)]
    fn decoded(&self) -> u64 {
        self.decoded
    }

    #[cfg(test)]
    fn ahead_buffer(&self) -> (usize, usize) {
        let a = &self.ahead;
        (
            a.rep.len().max(a.def.len()),
            a.rep.capacity().max(a.def.capacity()),
        )
    }
}

/// The reader of a leaf column chunk of a nested field, held in memory: its
/// levels and the array of its slots, for the assembly of the field.
///
/// Reads are batches of rows ([`Self::read`]), mixed freely with skips
/// ([`Self::skip`]); a row may span pages. Before a read, a plan
/// ([`Self::extend_uncompacted`]) decodes the levels of the rows to come into a
/// buffer the reads then take them from, and tells their estimated bytes
/// ([`Self::bytes`]), without decoding a value. The values are decoded as by
/// [`FlatLeafDecoder`](crate::flat::FlatLeafDecoder), with its conversions, for
/// the slots of the leaf only (see [`LeafShape`]): the levels of null and empty
/// lists above it have none. Read as an Arrow dictionary, a batch holds its
/// rows across a change from dictionary-encoded pages to others: it then makes
/// a dictionary of the values of all its slots.
///
/// # Untrusted input
///
/// As [`FlatLeafDecoder`](crate::flat::FlatLeafDecoder), and: a level past the
/// maximum, a first level that starts no row, a level that does not fit the
/// lists above (`par1_kernel::levels::nested::check_nesting`), fewer or more
/// rows than [`ChunkMeta::num_rows`], and a read whose values overflow the
/// array of the leaf (2 GiB of `Utf8` values) are errors. A read holds the rows
/// it is asked for: the caller bounds them by a plan first. A skip allocates
/// nothing that grows with the rows or levels it passes. After an error the
/// reader is spent.
pub(crate) struct NestedLeafDecoder {
    inner: Box<dyn NestedLeafDecode>,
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
    /// The reader of the chunk whose bytes are `data` of the leaf `column`,
    /// of the levels `shape`, into arrays of `data_type`.
    ///
    /// # Errors
    ///
    /// As [`FlatLeafDecoder::try_new`](crate::flat::FlatLeafDecoder::try_new),
    /// but for a column with repetition or a definition level above 1;
    /// [`ParquetError::General`] for a `shape` whose levels are not those of
    /// `column`.
    pub(crate) fn try_new(
        data: ::bytes::Bytes,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &DataType,
        options: &ChunkOptions,
        shape: LeafShape,
    ) -> Result<Self> {
        let levels = (column.max_def_level(), column.max_rep_level());
        let list_defs_ascend = shape.list_defs.windows(2).all(|w| w[0] < w[1]);
        if levels != (i16::from(shape.max_def), shape.list_defs.len() as i16)
            || !list_defs_ascend
            || shape.slot_def() > shape.max_def
            || !shape.costs_fit()
        {
            return Err(ParquetError::General(format!(
                "column {} has the levels {levels:?}, not those of its field",
                column.path().parts().join(".")
            )));
        }
        let pages = open_pages(data, chunk, options)?;
        let values = build_decoder(column, data_type, options.utf8, None, false, None)?
            .unwrap_or_else(|| Box::new(NullValues));
        Ok(Self {
            inner: Box::new(NestedLeaf::new(pages, chunk.num_rows, shape, values)),
            spent: false,
        })
    }

    /// Creates a nested leaf reader backed by [`Pages::try_new_sparse`].
    pub(crate) fn try_new_sparse(
        dict_prefix: Option<(::bytes::Bytes, u64)>,
        sparse_pages: VecDeque<SparsePage>,
        column: &ColumnDescriptor,
        chunk: &ChunkMeta,
        data_type: &DataType,
        options: &ChunkOptions,
        shape: LeafShape,
    ) -> Result<Self> {
        let levels = (column.max_def_level(), column.max_rep_level());
        let list_defs_ascend = shape.list_defs.windows(2).all(|w| w[0] < w[1]);
        if levels != (i16::from(shape.max_def), shape.list_defs.len() as i16)
            || !list_defs_ascend
            || shape.slot_def() > shape.max_def
            || !shape.costs_fit()
        {
            return Err(ParquetError::General(format!(
                "column {} has the levels {levels:?}, not those of its field",
                column.path().parts().join(".")
            )));
        }
        let pages = open_sparse_pages(dict_prefix, sparse_pages, chunk, options)?;
        let values = build_decoder(column, data_type, options.utf8, None, false, None)?
            .unwrap_or_else(|| Box::new(NullValues));
        Ok(Self {
            inner: Box::new(NestedLeaf::new(pages, chunk.num_rows, shape, values)),
            spent: false,
        })
    }

    /// Runs `f` on the inner reader, unless the reader is spent.
    fn guard<T>(&mut self, f: impl FnOnce(&mut dyn NestedLeafDecode) -> Result<T>) -> Result<T> {
        if self.spent {
            return Err(ParquetError::General(
                "leaf column reader used after an error".to_string(),
            ));
        }
        self.spent = true;
        let r = f(self.inner.as_mut())?;
        self.spent = false;
        Ok(r)
    }

    /// Decodes the levels of the next rows, at most `rows`, ahead: `true`
    /// once they are whole (or the chunk ends), `false` once the bytes held
    /// ahead pass `limit`. Decodes levels only.
    #[cfg(test)]
    pub(crate) fn extend(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        self.guard(|inner| inner.extend(rows, limit))
    }

    /// Same as [`Self::extend_uncompacted`] without compacting the lookahead
    /// buffer first.
    pub(crate) fn extend_uncompacted(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        self.guard(|inner| inner.extend_uncompacted(rows, limit))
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

    /// The rows whose levels are whole ahead.
    pub(crate) fn ready(&self) -> usize {
        self.inner.ready()
    }

    /// The estimated bytes held ahead, with the value bytes if `values`.
    pub(crate) fn held(&self, values: bool) -> u64 {
        self.inner.held(values)
    }

    /// The levels in the buffer of levels ahead, and the room it holds,
    /// for tests.
    #[cfg(test)]
    pub(crate) fn ahead_buffer(&self) -> (usize, usize) {
        self.inner.ahead_buffer()
    }

    /// The estimated bytes of the next row, whole or not, without the
    /// value bytes and the rows after it.
    pub(crate) fn first_row(&self) -> u64 {
        self.inner.first_row()
    }

    /// The estimated bytes of the next `rows` rows, at most those ready.
    pub(crate) fn bytes(&self, rows: usize) -> u64 {
        self.inner.bytes(rows)
    }

    /// The levels of the last read.
    pub(crate) fn levels(&self) -> LeafLevels<'_> {
        self.inner.levels()
    }

    /// The levels decoded so far.
    #[cfg(test)]
    pub(crate) fn decoded(&self) -> u64 {
        self.inner.decoded()
    }

    /// Reads the next rows, at most `n`, into `out`: fewer at the end of
    /// the chunk.
    pub(crate) fn read(&mut self, n: usize, out: &mut LeafBatch) -> Result<()> {
        self.guard(|inner| inner.read(n, out))
    }

    /// Skips the next rows, at most `n`, and returns how many it skipped:
    /// fewer only at the end of the chunk.
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        self.guard(|inner| inner.skip(n))
    }

    /// The rows of the row group not read or skipped yet.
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

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    /// [`Costs::chunk`], with and without the table by both levels, gives
    /// the row ends and estimates of the scan's loop, a level at a time
    /// ([`Costs::levels`]).
    #[test]
    fn chunks_count_as_the_level_loop() {
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..2000 {
            let max_def = rng.random_range(0..20u8);
            let max_rep = rng.random_range(0..20u8);
            let base = rng.random_range(0..100);
            let mut by_def = Box::new([0u64; 256]);
            let mut by_rep = Box::new([0u64; 256]);
            for d in by_def.iter_mut().take(usize::from(max_def) + 1) {
                *d = rng.random_range(0..1000);
            }
            for r in by_rep.iter_mut().take(usize::from(max_rep) + 1) {
                *r = rng.random_range(0..1000);
            }
            let value = match rng.random_bool(0.5) {
                true => rng.random_range(1..500),
                false => 0,
            };
            let mut pair = Box::new([0u64; 256]);
            for r in 0..=usize::from(max_rep.min(15)) {
                for d in 0..=usize::from(max_def.min(15)) {
                    pair[(r << 4) | d] = base + by_def[d].saturating_sub(by_rep[r]);
                }
            }
            let starts = rng.random_range(0.0..1.0);
            let rep: [u8; SCAN_CHUNK] = std::array::from_fn(|_| match rng.random_bool(starts) {
                true => 0,
                false => rng.random_range(0..=max_rep),
            });
            let def: [u8; SCAN_CHUNK] = std::array::from_fn(|_| rng.random_range(0..=max_def));
            let open = rng.random_bool(0.5);
            let bits = rng.random_range(0..1u64 << 40);
            let start = (bits, bits + rng.random_range(0..1u64 << 30));
            let at = rng.random_range(0..1u64 << 40);

            let level_cost = LevelCost {
                base,
                by_def: by_def[..=usize::from(max_def)].to_vec(),
                by_rep: by_rep[..=usize::from(max_rep)].to_vec(),
                value,
                value_scale: 8,
                weight: 1,
            };
            let dummy_list_defs = vec![0u8; usize::from(max_rep)];
            let base_tables = CostTables::new(max_def, &dummy_list_defs, &level_cost);
            let mut no_pair_tables = CostTables::new(max_def, &dummy_list_defs, &level_cost);
            no_pair_tables.pair = None;
            let row_starts_all = mask::eq(&rep, 0);
            for tables in [&base_tables, &no_pair_tables] {
                let costs = Costs { tables, value };
                // The scan's own loop, which nothing stops
                let (mut want, mut o, mut begun) = (Ends::default(), open, 0);
                let (n, (b, s), _) = costs
                    .levels(
                        &rep,
                        &def,
                        start,
                        &mut o,
                        at,
                        &mut want,
                        (0, usize::MAX),
                        (u64::MAX, u64::MAX),
                        (&mut begun, u64::MAX),
                    )
                    .unwrap();
                assert_eq!(n, SCAN_CHUNK);
                let mut ends = Ends::default();
                let got = costs.chunk(&rep, &def, row_starts_all, start, open, at, &mut ends);
                assert_eq!(got, (b, s));
                // Every row end, counted again from its block
                let all = |ends: &Ends| -> Vec<RowEnd> {
                    (0..ends.len())
                        .map(|i| {
                            let (block, rank) = ends.find(i).unwrap();
                            let from = usize::try_from(block.at - at).unwrap();
                            costs.row_end(block, rank, &rep[from..], &def[from..])
                        })
                        .collect()
                };
                assert_eq!(all(&ends), all(&want));
                assert_eq!(
                    ends.len(),
                    usize::from(open) * usize::from(rep[0] == 0) + count_eq(&rep[1..], 0)
                );
            }
        }
    }

    /// Separable SIMD `Costs::chunk` matches scalar `Costs::levels` bit-for-bit
    /// across schemas with non-monotonic `FixedSizeList` null-padding spikes in
    /// `by_def`, `max_rep` from 1 to 5, all-max runs, all-null runs, and mixed
    /// valid nesting levels.
    #[test]
    fn separable_chunk_matches_scalar_including_fixed_size_list_padding() {
        let mut rng = StdRng::seed_from_u64(0x5E9A_BAB1);
        for _ in 0..1000 {
            let max_rep = rng.random_range(1..=5u8);
            let mut list_defs = Vec::with_capacity(usize::from(max_rep));
            let mut cur_d = 0u8;
            for _ in 0..max_rep {
                cur_d += rng.random_range(1..=3u8);
                list_defs.push(cur_d);
            }
            let max_def = cur_d + rng.random_range(0..=3u8);
            let base = rng.random_range(16..64u64);

            // Build `by_rep` monotonically from 0, and `by_def` where levels
            // below a list's element level can carry a large `FixedSizeList`
            // null-padding spike (making `by_def` non-monotonic!) while still
            // satisfying `by_def[d] >= by_rep[r]` for every valid `(r, d)`.
            let mut by_rep = vec![0u64; usize::from(max_rep) + 1];
            for r in 1..=usize::from(max_rep) {
                by_rep[r] = by_rep[r - 1] + rng.random_range(32..=128u64);
            }
            let mut by_def = vec![0u64; usize::from(max_def) + 1];
            let mut prefix = rng.random_range(32..=128u64);
            for (d, slot) in by_def.iter_mut().enumerate() {
                let d_u8 = d as u8;
                // Ensure `prefix >= by_rep[r]` whenever `d >= list_defs[r - 1]`.
                for (idx, &ld) in list_defs.iter().enumerate() {
                    if d_u8 >= ld {
                        prefix = prefix.max(by_rep[idx + 1] + 32);
                    }
                }
                // Inject non-monotonic FixedSizeList padding spikes at levels
                // just below a list's element level (null/empty list padding).
                let is_padding_level = list_defs.iter().any(|&ld| d_u8 + 1 == ld || d_u8 + 2 == ld);
                let pad = if is_padding_level && rng.random_bool(0.6) {
                    rng.random_range(512..=4096u64)
                } else {
                    0
                };
                *slot = prefix + pad;
                if rng.random_bool(0.5) {
                    prefix += rng.random_range(0..=64u64);
                }
            }

            let value = if rng.random_bool(0.5) {
                rng.random_range(8..=512u64)
            } else {
                0
            };
            let level_cost = LevelCost {
                base,
                by_def,
                by_rep,
                value,
                value_scale: 8,
                weight: 8,
            };
            let tables = CostTables::new(max_def, &list_defs, &level_cost);
            assert!(
                tables.separable,
                "schema with list_defs={list_defs:?} max_def={max_def} should be separable"
            );
            let costs = Costs {
                tables: &tables,
                value,
            };

            // Exercise all-max, uniform constant, and mixed valid nested levels.
            for mode in 0..3 {
                let mut rep = [0u8; SCAN_CHUNK];
                let mut def = [0u8; SCAN_CHUNK];
                match mode {
                    0 => {
                        def.fill(max_def);
                        for r in &mut rep {
                            *r = rng.random_range(0..=max_rep);
                        }
                    }
                    1 => {
                        let d_const = rng.random_range(0..=max_def);
                        def.fill(d_const);
                        let valid_max_r =
                            list_defs.iter().take_while(|&&ld| ld <= d_const).count() as u8;
                        for r in &mut rep {
                            *r = rng.random_range(0..=valid_max_r);
                        }
                    }
                    _ => {
                        for i in 0..SCAN_CHUNK {
                            let r = rng.random_range(0..=max_rep);
                            let min_d = if r == 0 {
                                0
                            } else {
                                list_defs[usize::from(r - 1)]
                            };
                            rep[i] = r;
                            def[i] = rng.random_range(min_d..=max_def);
                        }
                    }
                }
                let row_starts_all = mask::eq(&rep, 0);
                let open = rng.random_bool(0.5);
                let start = (1000, 2000);
                let mut want_ends = Ends::default();
                let (mut o, mut begun) = (open, 0u64);
                let (n, want, _) = costs
                    .levels(
                        &rep,
                        &def,
                        start,
                        &mut o,
                        4096,
                        &mut want_ends,
                        (0, usize::MAX),
                        (u64::MAX, u64::MAX),
                        (&mut begun, u64::MAX),
                    )
                    .unwrap();
                assert_eq!(n, SCAN_CHUNK);
                let mut got_ends = Ends::default();
                let got = costs.chunk(&rep, &def, row_starts_all, start, open, 4096, &mut got_ends);
                assert_eq!(got, want, "mode={mode} max_rep={max_rep} max_def={max_def}");
            }
        }
    }

    #[test]
    fn project_mask_matches_reference() {
        let mut rng = StdRng::seed_from_u64(1337);
        let lengths = [0usize, 1, 7, 63, 64, 65, 127, 128, 129, 195];
        for &len in &lengths {
            for trial in 0..24 {
                let bit_off = rng.random_range(0..64usize);
                let total_bits = bit_off + len;
                let mut raw_words = vec![0u64; total_bits.div_ceil(64).max(1)];
                let p_sel = [0.0, 0.05, 0.5, 0.95, 1.0][trial % 5];
                for i in 0..total_bits {
                    if rng.random_bool(p_sel) {
                        raw_words[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                let full = MaskSlice::from_words(&raw_words, total_bits);
                let lmask = full.subslice(bit_off, len);

                let max_def = rng.random_range(1..=4u8);
                let slot_def = match trial % 3 {
                    0 => 0,
                    1 => max_def,
                    _ => rng.random_range(0..max_def),
                };
                let def: Vec<u8> = (0..len)
                    .map(|_| match trial % 4 {
                        0 => max_def,
                        1 => 0,
                        _ => rng.random_range(0..=max_def),
                    })
                    .collect();

                // Scalar reference in value and slot coordinates.
                let mut ref_val_bits = Vec::new();
                let mut ref_slot_valid = Vec::new();
                for (i, &d) in def.iter().enumerate() {
                    let sel = lmask.bit(i);
                    if d == max_def {
                        ref_val_bits.push(sel);
                    }
                    if max_def > slot_def && sel && d >= slot_def {
                        ref_slot_valid.push(d == max_def);
                    }
                }
                let ref_sel_vals = ref_val_bits.iter().filter(|&&b| b).count();
                let ref_total_slots = if max_def > slot_def {
                    ref_slot_valid.len()
                } else {
                    ref_sel_vals
                };
                let ref_all_valid = if max_def > slot_def {
                    ref_slot_valid.iter().all(|&v| v)
                } else {
                    true
                };

                // Check both dispatched path (BMI2 on x86_64) and explicit portable path.
                for use_dispatched in [true, false] {
                    let mut vm_words = Vec::new();
                    let mut slot_bits = BitBufferBuilder::new(0);
                    let proj = if use_dispatched {
                        project_mask(
                            &def,
                            &lmask,
                            max_def,
                            slot_def,
                            &mut vm_words,
                            &mut slot_bits,
                        )
                    } else {
                        project_mask_with(
                            &def,
                            &lmask,
                            max_def,
                            slot_def,
                            &mut vm_words,
                            &mut slot_bits,
                            pext_u64_portable,
                        )
                    };
                    assert_eq!(proj.total_vals, ref_val_bits.len());
                    assert_eq!(proj.sel_vals, ref_sel_vals);
                    assert_eq!(proj.total_slots, ref_total_slots);
                    assert_eq!(proj.all_slots_valid, ref_all_valid);

                    let got_vm = MaskSlice::from_words(&vm_words, proj.total_vals);
                    assert_eq!(got_vm.selected(), ref_sel_vals);
                    for (vi, &want) in ref_val_bits.iter().enumerate() {
                        assert_eq!(got_vm.bit(vi), want, "len={len} trial={trial} vi={vi}");
                    }
                    if !proj.all_slots_valid {
                        let sslice = slot_bits.as_slice();
                        assert_eq!(slot_bits.len(), ref_slot_valid.len());
                        for (si, &want) in ref_slot_valid.iter().enumerate() {
                            let got = (sslice[si >> 3] >> (si & 7)) & 1 != 0;
                            assert_eq!(got, want, "len={len} trial={trial} si={si}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn pack_levels_and_bit_ops_match_reference() {
        let mut rng = StdRng::seed_from_u64(99);
        for len in [0usize, 1, 63, 64, 65, 192, 257] {
            let mut words = vec![0u64; len.div_ceil(64)];
            let mut ref_bits = vec![false; len];
            // Populate via `set_bit_range` and `or_bits_at`.
            let mut pos = 0usize;
            while pos < len {
                let step = rng.random_range(1..=70).min(len - pos);
                match rng.random_range(0..3) {
                    0 => {
                        set_bit_range(&mut words, pos, step);
                        ref_bits[pos..pos + step].fill(true);
                    }
                    1 => {
                        let cnt = step.min(63);
                        let raw: u64 = rng.random::<u64>() & ((1u64 << cnt) - 1);
                        or_bits_at(&mut words, pos, raw, cnt);
                        for k in 0..cnt {
                            if (raw >> k) & 1 != 0 {
                                ref_bits[pos + k] = true;
                            }
                        }
                    }
                    _ => {}
                }
                pos += step;
            }
            for (i, &want) in ref_bits.iter().enumerate() {
                let got = (words[i >> 6] >> (i & 63)) & 1 != 0;
                assert_eq!(got, want, "len={len} i={i}");
            }

            let src_rep: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(3)).collect();
            let src_def: Vec<u8> = (0..len).map(|i| (i as u8).wrapping_mul(5)).collect();
            let expected_rep: Vec<u8> = src_rep
                .iter()
                .zip(&ref_bits)
                .filter_map(|(&v, &b)| b.then_some(v))
                .collect();
            let expected_def: Vec<u8> = src_def
                .iter()
                .zip(&ref_bits)
                .filter_map(|(&v, &b)| b.then_some(v))
                .collect();

            let mut dst_rep = Vec::new();
            let mut dst_def = Vec::new();
            pack_levels(
                &src_rep,
                Some(&src_def),
                &words,
                expected_rep.len(),
                &mut dst_rep,
                &mut dst_def,
            );
            assert_eq!(dst_rep, expected_rep);
            assert_eq!(dst_def, expected_def);

            let mask = MaskSlice::from_words(&words, len);
            let want_runs = ref_bits
                .iter()
                .enumerate()
                .filter(|&(i, &b)| b && (i == 0 || !ref_bits[i - 1]))
                .count();
            assert_eq!(count_mask_runs(&mask), want_runs);
        }
    }
}
