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
//! A read of `n` rows ends at a row boundary, which is known only once the
//! level after the row is seen (a level of repetition level 0) or the chunk
//! ends: the repetition levels are decoded a block at a time, ahead, and the
//! decoder is wound back to the start of the next row. Rows may span pages.
//!
//! Before a read, a plan ([`LeafDecode::plan`]) scans the levels of the rows
//! to come, without decoding a value, and tells how many of them fit in a
//! number of estimated bytes (see `crate::nested`): the pages it reaches are
//! loaded then, and kept for the reads that follow.

use std::collections::VecDeque;
use std::sync::Arc;

use arrow_array::{ArrayRef, NullArray};
use arrow_buffer::{BooleanBufferBuilder, Buffer, NullBuffer};
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_kernel::levels::nested::{
    RepDecoder, SlotLevels, check_nesting, count_ge, find_row_start, slot_bits,
};
use par1_kernel::levels::{LevelDecoder, count_eq};

use super::chunk::{
    Batch, Dictionary, DictionaryCtx, Family, PageCtx, Slots, Values, known, next_data_page, rest,
    v2_levels, values_of,
};
use super::page::{DataHeader, DataKind, Pages};

/// The fewest and the most repetition levels decoded ahead at a time.
const MIN_BLOCK: usize = 64;
const MAX_BLOCK: usize = 1 << 16;

/// The levels a plan decodes at a time.
const SCAN_BLOCK: usize = 4096;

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
    /// The estimated bytes of a level, by definition level (`max_def + 1`
    /// of them): its levels, and its slot or the padding of the fixed-size
    /// list it leaves empty (see `crate::nested`).
    pub(crate) level_bytes: Vec<u64>,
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

    /// The estimated bytes of a level that is a slot: of a row of a flat
    /// column of the leaf's type.
    pub(crate) fn slot_bytes(&self) -> u64 {
        self.level_bytes
            .get(usize::from(self.max_def))
            .copied()
            .unwrap_or(1)
    }
}

/// The levels and values of the rows of one read of a leaf, with buffers
/// reused from read to read.
#[derive(Debug, Default)]
pub(crate) struct LeafBatch {
    /// The definition levels; empty at a maximum definition level of 0.
    pub(crate) def: Vec<u8>,
    /// The repetition levels; empty at a maximum repetition level of 0.
    pub(crate) rep: Vec<u8>,
    /// The number of levels.
    pub(crate) levels: usize,
    /// The levels at the maximum definition level (the values).
    pub(crate) at_max: usize,
    /// The rows read.
    pub(crate) rows: usize,
    /// The array of the leaf's slots, until assembly takes it.
    pub(crate) values: Option<ArrayRef>,
}

impl LeafBatch {
    fn clear(&mut self) {
        self.def.clear();
        self.rep.clear();
        self.levels = 0;
        self.at_max = 0;
        self.rows = 0;
        self.values = None;
    }

    /// The definition levels, `None` if they are all at the maximum.
    pub(crate) fn def(&self) -> Option<&[u8]> {
        (self.at_max < self.levels).then_some(self.def.as_slice())
    }

    /// The repetition levels, `None` if the leaf has none.
    pub(crate) fn rep(&self) -> Option<&[u8]> {
        (self.rep.len() == self.levels && self.levels > 0).then_some(self.rep.as_slice())
    }

    /// Frees the level buffers that hold room for more than `max_bytes`,
    /// after a read of rows larger than the batches that usually follow.
    pub(crate) fn release(&mut self, max_bytes: usize) {
        for levels in [&mut self.def, &mut self.rep] {
            if levels.capacity() > max_bytes {
                *levels = Vec::new();
            }
        }
    }
}

/// What a plan found: how many of the rows asked for fit in the bytes it was
/// given, and the estimated bytes of the first of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RowPlan {
    /// The rows that fit, at least 1 (the first row always does, within
    /// the limit of one row); 0 only without a row left.
    pub(crate) rows: usize,
    /// The estimated bytes of the first row; once past the limit of one
    /// row, the plan stopped there and this is a part of them.
    pub(crate) first_row_bytes: u64,
}

/// The operations of a leaf reader, whatever its family.
pub(super) trait LeafDecode: Send {
    /// How many of the next `n` rows (at most those left) fit in `share`
    /// estimated bytes, at least one; the scan of the first row stops once
    /// it is past `max_row` bytes. Decodes no value, and loads the pages it
    /// reaches.
    fn plan(&mut self, n: usize, share: u64, max_row: u64) -> Result<RowPlan>;
    /// Reads the next `n` rows, at most those left, into `out`.
    fn read(&mut self, n: usize, out: &mut LeafBatch) -> Result<()>;
    /// Skips the next `n` rows, at most those left, and returns how many.
    fn skip(&mut self, n: usize) -> Result<usize>;
    /// The rows of the row group not read or skipped yet.
    fn rows_left(&self) -> u64;
}

/// A data page loaded; see `chunk::DataPage` for why the decoders may
/// borrow `buffer`, the last field, with the `'static` lifetime (the same
/// conditions hold here: the decoders are dropped first, are only replaced
/// by clones taken from this same page, and no slice leaves the struct; a
/// plan clones them to scan the levels ahead, and drops the clones before
/// it returns, with the page still loaded).
struct LeafPage<F: Family> {
    rep: RepDecoder<'static>,
    def: LevelDecoder<'static>,
    values: Values<'static, F::Encoded<'static>, F::Other<'static>>,
    /// The levels of the page not read yet.
    levels_left: usize,
    values_start: usize,
    id: u64,
    /// The bytes the page holds while it is loaded: the struct, and its
    /// body if it was decompressed (else it is a slice of the chunk).
    held: u64,
    buffer: Buffer,
}

/// The reader of a leaf column chunk of a nested field whose values `F`
/// decodes.
pub(super) struct LeafChunk<F: Family> {
    pages: Pages,
    family: F,
    shape: LeafShape,
    /// [`LeafShape::level_bytes`] by any level.
    level_bytes: Box<[u64; 256]>,
    dictionary: Dictionary<F::Dict>,
    /// The data pages loaded and not read to their end, the page being
    /// read first: a plan loads the pages its rows reach.
    loaded: VecDeque<LeafPage<F>>,
    next_id: u64,
    /// The validity of the slots being decoded, reused.
    scratch: BooleanBufferBuilder,
    batch: Batch,
    /// The levels a plan scans, reused.
    scan_rep: Vec<u8>,
    scan_def: Vec<u8>,
    /// The rows of the row group not read or skipped yet.
    rows_left: u64,
    /// Whether no level of the chunk was read or skipped yet: the first
    /// must start a row.
    fresh: bool,
    /// The definition level of the last level read, for
    /// [`check_nesting`] across blocks and pages.
    prev_def: u8,
    /// The levels and rows passed so far, for the size of a block.
    levels_seen: u64,
    rows_seen: u64,
}

/// The rows a plan has scanned so far.
#[derive(Debug, Default)]
struct Scan {
    /// The rows scanned to their end, and their estimated bytes.
    rows: usize,
    bytes: u64,
    /// The estimated bytes of the row being scanned so far.
    row: u64,
    /// Those of the first row, once it ends.
    first: u64,
    /// Whether a level was scanned.
    started: bool,
}

impl Scan {
    /// Scans the levels `rep` and `def`; the plan once it is decided.
    fn levels(
        &mut self,
        rep: &[u8],
        def: &[u8],
        level_bytes: &[u64; 256],
        n: usize,
        share: u64,
        max_row: u64,
    ) -> Option<RowPlan> {
        for (&r, &d) in rep.iter().zip(def) {
            if r == 0 && self.started && self.end_row(n) {
                return Some(self.plan());
            }
            self.started = true;
            self.row = self.row.saturating_add(level_bytes[usize::from(d)]);
            let over = match self.rows {
                0 => self.row > max_row,
                _ => self.bytes.saturating_add(self.row) > share,
            };
            if over {
                return Some(self.plan());
            }
        }
        None
    }

    /// Ends the row being scanned, which fits: its levels were checked as
    /// they came. Whether that makes the `n` rows asked for.
    fn end_row(&mut self, n: usize) -> bool {
        if self.rows == 0 {
            self.first = self.row;
        }
        self.bytes = self.bytes.saturating_add(self.row);
        self.rows += 1;
        self.row = 0;
        self.rows == n
    }

    fn plan(&self) -> RowPlan {
        RowPlan {
            rows: self.rows.max(1),
            first_row_bytes: match self.rows {
                0 => self.row,
                _ => self.first,
            },
        }
    }

    /// The plan at the end of the chunk, which ends the row being scanned.
    fn end(mut self, n: usize) -> RowPlan {
        if self.started {
            self.end_row(n);
        }
        self.plan()
    }
}

impl<F: Family> LeafChunk<F> {
    pub(super) fn new(pages: Pages, rows: u64, shape: LeafShape, family: F) -> Self {
        let mut level_bytes = Box::new([0u64; 256]);
        for (to, &from) in level_bytes.iter_mut().zip(&shape.level_bytes) {
            *to = from;
        }
        Self {
            pages,
            family,
            shape,
            level_bytes,
            dictionary: Dictionary::new(),
            loaded: VecDeque::new(),
            next_id: 0,
            scratch: BooleanBufferBuilder::new(0),
            batch: Batch::default(),
            scan_rep: Vec::new(),
            scan_def: Vec::new(),
            rows_left: rows,
            fresh: true,
            prev_def: 0,
            levels_seen: 0,
            rows_seen: 0,
        }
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
            true => buffer.len(),
            false => 0,
        };
        Ok(LeafPage {
            rep,
            def,
            values,
            levels_left: header.rows,
            values_start,
            id,
            held: (size_of::<LeafPage<F>>() + body) as u64,
            buffer,
        })
    }

    /// Loads the next data page after those loaded; whether there was one.
    fn load_next(&mut self) -> Result<bool> {
        let Some(header) = next_data_page(&mut self.pages, &mut self.dictionary)? else {
            return Ok(false);
        };
        let page = self.load(&header)?;
        self.loaded.push_back(page);
        Ok(true)
    }

    /// The levels left in the page being read, loading the next data page
    /// when it has none; `None` at the end of the chunk.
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

    /// How many repetition levels to decode ahead to find the start of row
    /// `want` (from 0) after the current level, of the `left` of the page.
    fn block_len(&self, want: usize, left: usize) -> usize {
        let per_row = self.levels_seen.div_ceil(self.rows_seen.max(1)).max(1);
        let guess = (want as u64 + 1).saturating_mul(per_row).saturating_add(8);
        usize::try_from(guess)
            .unwrap_or(MAX_BLOCK)
            .clamp(MIN_BLOCK, MAX_BLOCK)
            .min(left)
    }

    /// Decodes the next `block` repetition levels of the page to `rep`
    /// (appended), and finds the start of row `want` (from 0) among them.
    /// Returns the levels to take (those before that start, or all), the
    /// row starts among them, and whether the start was found; the decoder
    /// and `rep` then end at it.
    fn scan_rows(
        page: &mut LeafPage<F>,
        block: usize,
        want: usize,
        rep: &mut Vec<u8>,
        fresh: bool,
    ) -> Result<(usize, usize, bool)> {
        let saved = page.rep.clone();
        let at = rep.len();
        page.rep.decode(block, rep)?;
        let new = rep.get(at..).unwrap_or_default();
        if fresh && let Some(&first) = new.first().filter(|&&r| r != 0) {
            return Err(not_a_row_start(first));
        }
        match find_row_start(new, want) {
            Ok(pos) => {
                rep.truncate(at + pos);
                page.rep = saved;
                page.rep.skip(pos)?;
                Ok((pos, want, true))
            }
            Err(zeros) => Ok((block, zeros, false)),
        }
    }

    /// Reads the next `take` levels of the current page, whose repetition
    /// levels are the last `take` of `out.rep` (if the leaf has them): their
    /// definition levels, and the values of their slots.
    fn take_levels(&mut self, take: usize, out: &mut LeafBatch) -> Result<()> {
        let Self {
            loaded,
            family,
            shape,
            scratch,
            batch,
            prev_def,
            levels_seen,
            ..
        } = self;
        let Some(page) = loaded.front_mut() else {
            return Ok(());
        };
        if take == 0 {
            return Ok(());
        }

        let max_def = shape.max_def;
        let at = out.def.len();
        if max_def > 0 {
            page.def.decode(take, &mut out.def)?;
        }
        let def = out.def.get(at..).unwrap_or_default();
        if !shape.list_defs.is_empty() {
            let rep = out.rep.get(out.rep.len().saturating_sub(take)..);
            check_nesting(def, rep.unwrap_or_default(), &shape.list_defs, *prev_def)?;
            *prev_def = def.last().copied().unwrap_or(0);
        }

        let slot_def = shape.slot_def();
        let (slots, valid) = match max_def {
            0 => (take, take),
            _ => {
                let slots = match slot_def {
                    0 => take,
                    s => count_ge(def, s),
                };
                (slots, count_eq(def, max_def))
            }
        };
        if slots > 0 {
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
                rows_left: page.levels_left,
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
                scratch.truncate(0);
                let levels = SlotLevels {
                    len: take,
                    def: Some(def),
                    rep: None,
                    slot_def,
                    slot_rep: 0,
                };
                slot_bits(&levels, max_def, scratch)?;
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
        }
        page.levels_left -= take;
        out.levels += take;
        out.at_max += valid;
        *levels_seen += take as u64;
        Ok(())
    }

    /// Counts `rows` passed by a read or skip, which ended at the start of a
    /// row after them if `cut`.
    fn finish_rows(&mut self, rows: usize, cut: bool) -> Result<()> {
        if cut && rows as u64 == self.rows_left {
            return Err(ParquetError::General(format!(
                "a column chunk holds more rows than the {} its row group has left",
                self.rows_left
            )));
        }
        self.rows_left -= rows as u64;
        self.rows_seen += rows as u64;
        Ok(())
    }
}

/// The error of a column chunk whose first level continues a row.
#[cold]
fn not_a_row_start(rep: u8) -> ParquetError {
    ParquetError::General(format!(
        "the first level of a column chunk has repetition level {rep}, not 0: it starts no row"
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
    /// The levels of the rows are scanned a block at a time from clones of
    /// the decoders of the pages, loading the pages they reach: each level
    /// costs its [`LeafShape::level_bytes`], and each page loaded beyond the
    /// one after the page being read costs what it holds, so that the pages
    /// a batch keeps loaded count too. A leaf without lists above has a row
    /// per level, of [`LeafShape::slot_bytes`]: it scans nothing.
    fn plan(&mut self, n: usize, share: u64, max_row: u64) -> Result<RowPlan> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        if n == 0 {
            return Ok(RowPlan::default());
        }
        if self.shape.list_defs.is_empty() {
            let row = self.shape.slot_bytes().max(1);
            let rows = usize::try_from(share / row).unwrap_or(usize::MAX);
            return Ok(RowPlan {
                rows: rows.clamp(1, n),
                first_row_bytes: row,
            });
        }

        while self.loaded.front().is_some_and(|p| p.levels_left == 0) {
            self.loaded.pop_front();
        }
        let mut scan = Scan::default();
        for at in 0.. {
            while self.loaded.len() <= at {
                if !self.load_next()? {
                    return Ok(scan.end(n));
                }
            }
            let Self {
                loaded,
                level_bytes,
                scan_rep,
                scan_def,
                ..
            } = self;
            let Some(page) = loaded.get(at) else {
                break;
            };
            if at >= 2 {
                scan.row = scan.row.saturating_add(page.held);
            }
            let (mut rep, mut def) = (page.rep.clone(), page.def.clone());
            let mut left = page.levels_left;
            while left > 0 {
                let k = left.min(SCAN_BLOCK);
                scan_rep.clear();
                scan_def.clear();
                rep.decode(k, scan_rep)?;
                def.decode(k, scan_def)?;
                if let Some(plan) = scan.levels(scan_rep, scan_def, level_bytes, n, share, max_row)
                {
                    return Ok(plan);
                }
                left -= k;
            }
        }
        Ok(scan.end(n))
    }

    fn read(&mut self, n: usize, out: &mut LeafBatch) -> Result<()> {
        out.clear();
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let repeated = !self.shape.list_defs.is_empty();
        let mut rows = 0;
        let mut cut = false;
        while n > 0 && !cut && (repeated || rows < n) {
            let Some(left) = self.page_levels()? else {
                break;
            };
            let take = match repeated {
                false => {
                    let take = (n - rows).min(left);
                    rows += take;
                    take
                }
                true => {
                    let block = self.block_len(n - rows, left);
                    let fresh = std::mem::replace(&mut self.fresh, false);
                    let Some(page) = self.loaded.front_mut() else {
                        break;
                    };
                    let (take, starts, end) =
                        Self::scan_rows(page, block, n - rows, &mut out.rep, fresh)?;
                    rows += starts;
                    cut = end;
                    take
                }
            };
            self.fresh = false;
            self.take_levels(take, out)?;
        }

        self.finish_rows(rows, cut)?;
        out.rows = rows;
        let (len, nulls) = self.batch.take();
        let nulls = nulls.filter(|_| self.shape.nullable);
        out.values = Some(self.family.finish(len, nulls)?);
        Ok(())
    }

    /// Repetition levels are skipped a run at a time
    /// ([`RepDecoder::skip_rows`]), definition levels counted a run at a
    /// time, and only the values of the slots skipped: a row of any number
    /// of levels in a few bytes costs a few operations, and nothing is
    /// allocated for it. A page not loaded yet that the skip passes whole is
    /// not decompressed.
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
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let repeated = !self.shape.list_defs.is_empty();
        let mut rows = 0;
        let mut cut = false;
        while n > 0 && !cut && (repeated || rows < n) {
            match self.loaded.front().map(|p| p.levels_left) {
                Some(0) => {
                    self.loaded.pop_front();
                    continue;
                }
                Some(_) => {}
                None => {
                    let Some(header) = next_data_page(&mut self.pages, &mut self.dictionary)?
                    else {
                        break;
                    };
                    // A Data Page v2 of a column with repetition holds whole
                    // rows: its last row ends with it
                    let whole = match (repeated, header.kind) {
                        (false, _) => Some(header.rows).filter(|&r| r <= n - rows),
                        (true, DataKind::V2 { num_rows, .. }) => {
                            Some(num_rows as usize).filter(|&r| r <= n - rows)
                        }
                        (true, DataKind::V1 { .. }) => None,
                    };
                    match whole {
                        Some(page_rows) => {
                            rows += page_rows;
                            self.levels_seen += header.rows as u64;
                            self.fresh = false;
                        }
                        None => {
                            let page = self.load(&header)?;
                            self.loaded.push_back(page);
                        }
                    }
                    continue;
                }
            }

            let fresh = std::mem::replace(&mut self.fresh, false);
            let Some(page) = self.loaded.front_mut() else {
                break;
            };
            let left = page.levels_left;
            let take = match repeated {
                false => {
                    let take = (n - rows).min(left);
                    rows += take;
                    take
                }
                true => {
                    if fresh {
                        let mut first = Vec::new();
                        page.rep.clone().decode(1, &mut first)?;
                        if let Some(&r) = first.first().filter(|&&r| r != 0) {
                            return Err(not_a_row_start(r));
                        }
                    }
                    let skip = page.rep.skip_rows(n - rows, left)?;
                    rows += skip.rows;
                    cut = skip.at_row_start;
                    skip.levels
                }
            };
            let values = match self.shape.max_def {
                0 => take,
                _ => page.def.count_max(take)?,
            };
            if values > 0 {
                self.family.skip(&mut page.values, values)?;
            }
            page.levels_left -= take;
            self.levels_seen += take as u64;
        }

        self.finish_rows(rows, cut)?;
        Ok(rows)
    }

    fn rows_left(&self) -> u64 {
        self.rows_left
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
