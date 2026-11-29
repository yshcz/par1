//! The reader of a leaf column chunk of a nested field ([`LeafChunk`]): its
//! repetition and definition levels, which the assembly of the field reads,
//! and the values of its slots, decoded straight into the batch's buffers by
//! the same [`Family`] as a flat column.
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
//! buffer it keeps from batch to batch: a plan ([`LeafDecode::extend`])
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

use arrow_array::{ArrayRef, NullArray};
use arrow_buffer::{BooleanBufferBuilder, Buffer, NullBuffer};
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_kernel::levels::nested::{RepDecoder, SlotLevels, check_nesting, count_ge, slot_bits};
use par1_kernel::levels::{LevelDecoder, count_eq, mask};

use super::chunk::{
    Batch, Dictionary, DictionaryCtx, Family, PageCtx, Slots, Values, known, next_data_page, rest,
    v2_levels, values_of,
};
use super::page::{DataHeader, DataKind, PageMetrics, Pages, SparsePage};

/// The levels decoded at a time.
const SCAN_BLOCK: usize = 4096;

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
/// ([`LeafDecode::levels`]): the rows, and the array of the slots.
#[derive(Debug, Default)]
pub(crate) struct LeafBatch {
    /// The rows read.
    pub(crate) rows: usize,
    /// The array of the leaf's slots, until assembly takes it.
    pub(crate) values: Option<ArrayRef>,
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
/// [`LeafDecode::extend`].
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

/// The operations of a leaf reader, whatever its family.
pub(super) trait LeafDecode: Send {
    /// Decodes levels ahead until the next `rows` rows (at most those left)
    /// are whole in the buffer, or the chunk ends: `true`; or until the
    /// bytes held ([`Self::held`]) pass `limit`: `false`. Decodes no value,
    /// and loads the pages it reaches. A leaf without lists holds every row
    /// already.
    fn extend(&mut self, rows: usize, limit: Limit) -> Result<bool>;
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
    /// Appends additional sparse data pages to an open [`Pages::new_sparse`] reader.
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

/// A data page loaded; see `chunk::DataPage` for why the decoders may
/// borrow `buffer`, the last field, with the `'static` lifetime (the same
/// conditions hold here: the decoders are dropped first, are only replaced
/// by clones taken from this same page, and no slice leaves the struct).
struct LeafPage<F: Family> {
    rep: RepDecoder<'static>,
    def: LevelDecoder<'static>,
    values: Values<'static, F::Encoded<'static>, F::Other<'static>>,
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
    buffer: Buffer,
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
        // The levels of the block of the next row end stay: its estimates
        // are counted from them
        let keep = match self.ends.find(self.ends_head) {
            Some((b, _)) => usize::try_from(b.at.saturating_sub(self.offset)).unwrap_or(usize::MAX),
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

/// The levels [`LeafChunk::scan`] counts at a time without a branch.
const SCAN_CHUNK: usize = 64;

/// The tables of the estimate of a level (see [`LevelCost`]).
struct Costs<'a> {
    base: u64,
    by_def: &'a [u64; 256],
    by_rep: &'a [u64; 256],
    /// The estimate of a level (without its value bytes) by repetition
    /// level times 16 plus definition level, if both maxima are below 16.
    pair: Option<&'a [u64; 256]>,
    /// The value bits of a level at the maximum definition level, the only
    /// one with value bits.
    value: u64,
    max_def: u8,
}

impl Costs<'_> {
    /// The estimate of a level of repetition level `r` and definition
    /// level `d`, without its value bytes.
    #[inline(always)]
    fn level(&self, r: u8, d: u8) -> u64 {
        match self.pair {
            Some(pair) => pair[usize::from((r << 4) | (d & 15))],
            None => {
                self.base + self.by_def[usize::from(d)].saturating_sub(self.by_rep[usize::from(r)])
            }
        }
    }

    /// Counts the estimates of the levels `rep` and `def` of a chunk, the
    /// first at position `at`, from the running estimates `start` (without
    /// and with the value bytes), a row open before them if `open`: appends
    /// the block of the rows they end to `ends`, and returns the estimates
    /// after them. The same sums as the loop of [`LeafChunk::scan`], which
    /// has no row end before a level of repetition level 0 that starts the
    /// chunk without a row open.
    #[inline]
    fn chunk(
        &self,
        rep: &[u8; SCAN_CHUNK],
        def: &[u8; SCAN_CHUNK],
        start: (u64, u64),
        open: bool,
        at: u64,
        ends: &mut Ends,
    ) -> (u64, u64) {
        // Four sums, which do not wait on each other
        let mut sums = [0u64; 4];
        for (r, d) in rep.as_chunks::<4>().0.iter().zip(def.as_chunks::<4>().0) {
            for (s, (&r, &d)) in sums.iter_mut().zip(r.iter().zip(d)) {
                *s += self.level(r, d);
            }
        }
        let sum: u64 = sums.iter().sum();
        let mut row_ends = mask::eq(rep, 0);
        if !open {
            row_ends &= !1;
        }
        let (bits, soft) = start;
        if row_ends != 0 {
            ends.push(at, row_ends, bits, soft);
        }
        let own = sum + u64::from(row_ends.count_ones()) * ROW_END_BITS;
        let values = match self.value {
            0 => 0,
            v => v * u64::from(mask::eq(def, self.max_def).count_ones()),
        };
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
        for (&r, &d) in rep.iter().zip(def).take(j) {
            sum += self.level(r, d);
            values += u64::from(d == self.max_def);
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
    /// The loop of [`LeafChunk::scan`], a level at a time: counts the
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
            let cost =
                self.base + self.by_def[usize::from(d)].saturating_sub(self.by_rep[usize::from(r)]);
            bits += cost;
            soft += cost + self.value * u64::from(d == self.max_def);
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

/// The reader of a leaf column chunk of a nested field whose values `F`
/// decodes.
pub(super) struct LeafChunk<F: Family> {
    pages: Pages,
    family: F,
    shape: LeafShape,
    /// [`LevelCost::by_def`], [`LevelCost::by_rep`] and the value bits by
    /// any level, for a scan without bounds checks.
    by_def: Box<[u64; 256]>,
    by_rep: Box<[u64; 256]>,
    value_bits: Box<[u64; 256]>,
    /// The estimate of a level without its value bytes by repetition level
    /// times 16 plus definition level, if both maxima are below 16.
    pair: Option<Box<[u64; 256]>>,
    /// The most estimated bits of a level at repetition level 0, with the
    /// value bits: a row of a leaf without lists.
    row_bits: u64,
    dictionary: Dictionary<F::Dict>,
    /// The data pages loaded, in order: those whose levels are buffered
    /// ahead, and the page being decoded last.
    loaded: VecDeque<LeafPage<F>>,
    next_id: u64,
    ahead: Ahead,
    /// The validity of the slots being decoded, reused.
    scratch: BooleanBufferBuilder,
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

impl<F: Family> LeafChunk<F> {
    pub(super) fn new(pages: Pages, rows: u64, shape: LeafShape, family: F) -> Self {
        const { assert!(size_of::<LeafPage<F>>() as u64 <= PAGE_BYTES) };
        let table = |from: &[u64]| {
            let mut to = Box::new([0u64; 256]);
            for (to, &from) in to.iter_mut().zip(from) {
                *to = from.min(MAX_LEVEL_BITS);
            }
            to
        };
        let by_def = table(&shape.cost.by_def);
        let by_rep = table(&shape.cost.by_rep);
        let value = shape.cost.value.min(MAX_LEVEL_BITS);
        let mut value_bits = Box::new([0u64; 256]);
        value_bits[usize::from(shape.max_def)] = value;
        let base = shape.cost.base.min(MAX_LEVEL_BITS);
        let row_bits = (0..=usize::from(shape.max_def))
            .map(|d| base + by_def[d].saturating_sub(by_rep[0]) + value_bits[d])
            .max()
            .unwrap_or(base);
        let pair = (shape.max_def < 16 && shape.max_rep() < 16).then(|| {
            let mut pair = Box::new([0u64; 256]);
            for r in 0..=usize::from(shape.max_rep()) {
                for d in 0..=usize::from(shape.max_def) {
                    pair[(r << 4) | d] = base + by_def[d].saturating_sub(by_rep[r]);
                }
            }
            pair
        });
        Self {
            pages,
            family,
            shape,
            by_def,
            by_rep,
            value_bits,
            pair,
            row_bits,
            dictionary: Dictionary::new(),
            loaded: VecDeque::new(),
            next_id: 0,
            ahead: Ahead::default(),
            scratch: BooleanBufferBuilder::new(0),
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
            base: self.shape.cost.base.min(MAX_LEVEL_BITS),
            by_def: &self.by_def,
            by_rep: &self.by_rep,
            pair: self.pair.as_deref(),
            value: self.value_bits[usize::from(self.shape.max_def)],
            max_def: self.shape.max_def,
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

    /// The data page `header`, loaded.
    fn load(&mut self, header: &DataHeader) -> Result<LeafPage<F>> {
        let buffer = self.pages.body(&header.body)?;
        // SAFETY: see `LeafPage`: `buffer` moves into the `LeafPage` that
        // holds every decoder built from `data`
        let data: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
        let (max_def, max_rep) = (self.shape.max_def, self.shape.max_rep());
        let encoding = |max: u8, code| match max {
            0 => Ok(Encoding::RLE),
            _ => known(code),
        };

        let (rep, def, values_start) = match header.kind {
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

        // Every indexed/sparse page of a repeated column must begin at a row
        // boundary (`rep[0] == 0`); reject broken writers (e.g. mid-list
        // continuation pages) before corrupting list offsets.
        if max_rep > 0 && header.location.is_some() && header.rows > 0 {
            let mut first = Vec::with_capacity(1);
            rep.clone().decode(1, &mut first)?;
            if let Some(&r) = first.first().filter(|&&r| r != 0) {
                return Err(not_a_row_start(r));
            }
        }

        let values = values_of(
            &self.family,
            header.encoding,
            rest(data, values_start),
            &mut self.dictionary,
            &mut self.pages,
        )?;
        let id = self.next_id;
        self.next_id += 1;
        let body = match self.pages.decompresses(&header.body) {
            true => buffer.capacity().max(buffer.len()),
            false => 0,
        };
        let row_bounded = header.location.is_some();
        Ok(LeafPage {
            rep,
            def,
            values,
            levels_left: header.rows,
            buffered: 0,
            first: self.stream,
            carried_from: 0,
            values_start,
            id,
            held: PAGE_BYTES + body as u64,
            row_bounded,
            buffer,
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
            if let Some(loc) = header.location {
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
            .filter(|p| p.carried_from <= head)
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

    /// Decodes the next block of levels of the page being decoded to the
    /// buffer, or loads the next page if it has none left; whether either
    /// was done (`false` at the end of the chunk).
    fn decode_block(&mut self) -> Result<bool> {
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
        let k = page.levels_left.min(SCAN_BLOCK);
        let at = ahead.rep.len();
        page.rep.decode(k, &mut ahead.rep)?;
        page.def.decode(k, &mut ahead.def)?;
        let rep = ahead.rep.get(at..).unwrap_or_default();
        let def = ahead.def.get(at..).unwrap_or_default();
        if *fresh && let Some(&first) = rep.first().filter(|&&r| r != 0) {
            return Err(not_a_row_start(first));
        }
        *fresh = false;
        check_nesting(def, rep, &shape.list_defs, *prev_def)?;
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
            by_def,
            by_rep,
            value_bits,
            pair,
            shape,
            rows_begun,
            num_rows,
            ..
        } = self;
        // Page charges since the last scan included
        if a.soft >= MAX_BITS {
            return Err(estimate_overflow());
        }
        let base = shape.cost.base.min(MAX_LEVEL_BITS);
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
            base,
            by_def,
            by_rep,
            pair: pair.as_deref(),
            value: value_bits[usize::from(shape.max_def)],
            max_def: shape.max_def,
        };
        let (rep_chunks, _) = rep.as_chunks::<SCAN_CHUNK>();
        let (def_chunks, _) = def.as_chunks::<SCAN_CHUNK>();
        for (r, d) in rep_chunks.iter().zip(def_chunks) {
            let starts = count_eq(r, 0);
            let ready = a.ends.len() - a.ends_head;
            if *rows_begun + starts as u64 > *num_rows || ready + starts >= want {
                break;
            }
            let at = a.offset + i as u64;
            let len = a.ends.len();
            let (b, s) = costs.chunk(r, d, (bits, soft), a.open, at, &mut a.ends);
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

    /// [`LeafDecode::extend`] of a leaf with lists.
    fn extend_ahead(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        let rows = self.left(rows);
        self.ahead.compact();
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
            if !self.decode_block()? {
                if self.pages.is_sparse() {
                    self.ahead.close_open_row();
                    return Ok(true);
                }
                self.ahead.end_chunk();
            }
        }
    }

    /// Passes the next `levels` levels of the buffer: reads the values of
    /// their slots into the batch if `read`, else skips them. Returns the
    /// levels at the maximum.
    fn consume(&mut self, levels: usize, read: bool) -> Result<usize> {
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
                true => take_values(
                    page,
                    t,
                    def,
                    &self.shape,
                    &mut self.family,
                    &mut self.batch,
                    &mut self.scratch,
                )?,
                false => {
                    let values = count_eq(def, self.shape.max_def);
                    if values > 0 {
                        self.family.skip(&mut page.values, values)?;
                    }
                    values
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
        let at_max = self.consume(levels, read)?;
        let a = &mut self.ahead;
        a.last = a.head..a.head + levels;
        a.head += levels;
        a.ends_head += rows;
        (a.base_bits, a.base_soft) = (end.bits, end.soft);
        self.rows_left -= rows as u64;
        Ok((levels, at_max))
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
                    if let Some(loc) = header.location {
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
                        if (loc.row_count as usize) <= rows - starts {
                            starts += loc.row_count as usize;
                            self.stream += header.rows as u64;
                            self.fresh = true;
                            self.pages.record_page_skipped();
                            continue;
                        }
                    }
                    // A Data Page v2 of a column with repetition holds whole
                    // rows: its last row ends with it
                    if let DataKind::V2 { num_rows, .. } = header.kind
                        && num_rows as usize <= rows - starts
                    {
                        starts += num_rows as usize;
                        self.stream += header.rows as u64;
                        self.fresh = false;
                        self.pages.record_page_skipped();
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
            if fresh {
                let mut first = Vec::new();
                page.rep.clone().decode(1, &mut first)?;
                if let Some(&r) = first.first().filter(|&&r| r != 0) {
                    return Err(not_a_row_start(r));
                }
            }
            let skip = page.rep.skip_rows(rows - starts, page.levels_left)?;
            starts += skip.rows;
            let values = page.def.count_max(skip.levels)?;
            if values > 0 {
                self.family.skip(&mut page.values, values)?;
            }
            page.levels_left -= skip.levels;
            self.stream += skip.levels as u64;
            if skip.at_row_start {
                return Ok((starts, true));
            }
        }
    }

    /// [`LeafDecode::skip`] of a leaf with lists.
    fn skip_ahead(&mut self, n: usize) -> Result<usize> {
        let n = self.left(n);
        if n == 0 {
            return Ok(0);
        }
        self.ahead.compact();
        while self.ahead.scanned < self.ahead.rep.len() {
            self.scan(usize::MAX, u64::MAX, u64::MAX)?;
        }
        let ready = self.ahead.ready();
        if n <= ready {
            self.take_rows(n, false)?;
            return Ok(n);
        }

        // The whole buffer, the row it ends in, and rows after it
        let open = self.ahead.open;
        let ended = self.ahead.ended;
        let rest = self.ahead.rep.len() - self.ahead.head;
        self.consume(rest, false)?;
        let a = &mut self.ahead;
        a.rep.clear();
        a.def.clear();
        a.ends.clear();
        (a.head, a.scanned, a.ends_head, a.open) = (0, 0, 0, false);
        let (mut passed, mut cut) = (ready + usize::from(open), false);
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

    /// [`LeafDecode::read`] of a leaf without lists: a row per level.
    fn read_flat(&mut self, n: usize) -> Result<(usize, usize)> {
        let n = self.left(n);
        let max_def = self.shape.max_def;
        self.ahead.compact();
        self.ahead.def.clear();
        let (mut rows, mut at_max) = (0, 0);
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
                batch,
                scratch,
                ..
            } = self;
            let Some(page) = loaded.front_mut() else {
                break;
            };
            let at = ahead.def.len();
            if max_def > 0 {
                page.def.decode(take, &mut ahead.def)?;
            }
            let def = ahead.def.get(at..).unwrap_or_default();
            at_max += take_values(page, take, def, shape, family, batch, scratch)?;
            page.levels_left -= take;
            rows += take;
            self.cursor_row += take as u64;
        }
        self.ahead.last = 0..self.ahead.def.len();
        self.rows_left -= rows as u64;
        self.decoded += rows as u64;
        Ok((rows, at_max))
    }

    /// [`LeafDecode::skip`] of a leaf without lists.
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
                    if let Some(loc) = header.location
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
            let values = match self.shape.max_def {
                0 => take,
                _ => page.def.count_max(take)?,
            };
            if values > 0 {
                self.family.skip(&mut page.values, values)?;
            }
            page.levels_left -= take;
            rows += take;
            self.cursor_row += take as u64;
        }
        self.rows_left -= rows as u64;
        Ok(rows)
    }
}

/// Decodes the values of the slots of the next `take` levels of `page`,
/// whose definition levels are `def` (empty at a maximum of 0), into
/// `family` and `batch`; returns the levels at the maximum.
fn take_values<F: Family>(
    page: &mut LeafPage<F>,
    take: usize,
    def: &[u8],
    shape: &LeafShape,
    family: &mut F,
    batch: &mut Batch,
    scratch: &mut BooleanBufferBuilder,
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
            scratch.truncate(0);
            let levels = SlotLevels {
                len: take,
                def: Some(def),
                rep: None,
                slot_def,
                slot_rep: 0,
            };
            slot_bits(&levels, max_def, scratch)?
        }
    };
    if slots == 0 {
        return Ok(valid);
    }
    let total = batch.len().saturating_add(slots);
    if total > family.max_rows() {
        return Err(too_large(total));
    }
    family.reserve(slots)?;
    batch.reserve(slots)?;
    let ctx = PageCtx {
        buffer: &page.buffer,
        values_start: page.values_start,
        id: page.id,
        rows_left: page.buffered + page.levels_left,
    };
    if valid == slots {
        let t = family.dense(&mut page.values, &ctx, slots)?;
        if t < slots {
            return Err(too_large(total));
        }
        batch.valid(slots);
    } else if valid == 0 {
        family.nulls(slots)?;
        batch.null(slots);
    } else {
        let bits = Slots {
            bits: scratch.as_slice(),
            len: slots,
            valid,
        };
        let t = family.spaced(&mut page.values, &ctx, &bits)?;
        if t < slots {
            return Err(too_large(total));
        }
        batch.bits(scratch.as_slice(), slots, valid);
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
fn too_large(slots: usize) -> ParquetError {
    ParquetError::General(format!(
        "the {slots} values of a read of a nested column overflow its array; read with a smaller \
         batch size"
    ))
}

impl<F: Family> LeafDecode for LeafChunk<F> {
    fn extend(&mut self, rows: usize, limit: Limit) -> Result<bool> {
        match self.repeated() {
            true => self.extend_ahead(rows, limit),
            false => Ok(true),
        }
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
        let (levels, rows, at_max) = match self.repeated() {
            true => {
                let n = self.left(n);
                self.extend_ahead(n, Limit::NONE)?;
                let rows = n.min(self.ahead.ready());
                let (levels, at_max) = self.take_rows(rows, true)?;
                (levels, rows, at_max)
            }
            false => {
                let (rows, at_max) = self.read_flat(n)?;
                (rows, rows, at_max)
            }
        };
        self.last_read = (levels, at_max);
        let (len, nulls) = self.batch.take();
        let nulls = nulls.filter(|_| self.shape.nullable);
        *out = LeafBatch {
            rows,
            values: Some(self.family.finish(len, nulls)?),
        };
        Ok(())
    }

    fn levels(&self) -> LeafLevels<'_> {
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

/// The family of a leaf read as `Null`: its levels count, its values are
/// never decoded.
pub(super) struct NullValues;

impl Family for NullValues {
    type Dict = ();
    type Encoded<'a> = ();
    type Other<'a> = ();

    fn encoded(
        &self,
        _encoding: Encoding,
        _section: &[u8],
        _dictionary: DictionaryCtx<'_, ()>,
    ) -> Option<Result<()>> {
        Some(Ok(()))
    }

    fn other(&self, _encoding: Encoding, _section: &[u8]) -> Option<Result<()>> {
        Some(Ok(()))
    }

    fn reserve(&mut self, _rows: usize) -> Result<()> {
        Ok(())
    }

    fn dense(
        &mut self,
        _values: &mut Values<'_, (), ()>,
        _page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        Ok(n)
    }

    fn spaced(
        &mut self,
        _values: &mut Values<'_, (), ()>,
        _page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        Ok(slots.len)
    }

    fn nulls(&mut self, _n: usize) -> Result<()> {
        Ok(())
    }

    fn skip(&mut self, _values: &mut Values<'_, (), ()>, _n: usize) -> Result<()> {
        Ok(())
    }

    fn finish(&mut self, len: usize, _nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        Ok(Arc::new(NullArray::new(len)))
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

            let fits = max_def < 16 && max_rep < 16;
            for pair in [fits.then_some(&*pair), None] {
                let costs = Costs {
                    base,
                    by_def: &by_def,
                    by_rep: &by_rep,
                    pair,
                    value,
                    max_def,
                };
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
                let got = costs.chunk(&rep, &def, start, open, at, &mut ends);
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
}
