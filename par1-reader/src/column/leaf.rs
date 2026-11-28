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

use std::sync::Arc;

use arrow_array::{ArrayRef, NullArray};
use arrow_buffer::{BooleanBufferBuilder, Buffer, NullBuffer};
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_kernel::levels::nested::{SlotLevels, check_nesting, count_ge, find_row_start, slot_bits};
use par1_kernel::levels::{LevelDecoder, count_eq};

use super::chunk::{
    Batch, Dictionary, DictionaryCtx, Family, PageCtx, Slots, Values, known, rest, values_of,
};
use super::page::{DataHeader, DataKind, Page, Pages};

/// The most levels one read of a leaf holds; a read of rows that hold more
/// is an error. It bounds the memory a few bytes of a page can claim (an RLE
/// run of `2^31` repetition levels is one row of `2^31` elements), and the
/// offsets of every list built from the levels fit `i32`.
pub(crate) const MAX_BATCH_LEVELS: usize = 1 << 26;

/// The levels past which a read of the leaf that paces a nested field ends,
/// at the next row start: a batch of rows of many elements is cut short.
pub(crate) const BATCH_LEVEL_BUDGET: usize = 1 << 22;

/// The fewest and the most repetition levels decoded ahead at a time.
const MIN_BLOCK: usize = 64;
const MAX_BLOCK: usize = 1 << 16;

/// The levels of a leaf and of the lists above it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LeafShape {
    /// The maximum definition level: a value.
    pub(crate) max_def: u8,
    /// The element level of each list above the leaf, outermost first: one
    /// per repetition level, so their number is the maximum repetition
    /// level. The last is the slot level of the leaf.
    pub(crate) list_defs: Vec<u8>,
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
}

/// The operations of a leaf reader, whatever its family.
pub(super) trait LeafDecode: Send {
    /// Reads the next `n` rows, at most those left, into `out`; fewer, but
    /// at least one, if they hold more than `budget` levels.
    fn read(&mut self, n: usize, budget: usize, out: &mut LeafBatch) -> Result<()>;
    /// Skips the next `n` rows, at most those left, and returns how many.
    fn skip(&mut self, n: usize) -> Result<usize>;
    /// The rows of the row group not read or skipped yet.
    fn rows_left(&self) -> u64;
}

/// The data page being read; see `chunk::DataPage` for why the decoders may
/// borrow `buffer`, the last field, with the `'static` lifetime (the same
/// conditions hold here: the decoders are dropped first, are only replaced
/// by clones taken from this same page, and no slice leaves the struct).
struct LeafPage<F: Family> {
    rep: LevelDecoder<'static>,
    def: LevelDecoder<'static>,
    values: Values<'static, F::Encoded<'static>, F::Other<'static>>,
    /// The levels of the page not read yet.
    levels_left: usize,
    values_start: usize,
    id: u64,
    buffer: Buffer,
}

/// The reader of a leaf column chunk of a nested field whose values `F`
/// decodes.
pub(super) struct LeafChunk<F: Family> {
    pages: Pages,
    family: F,
    shape: LeafShape,
    dictionary: Dictionary<F::Dict>,
    page: Option<LeafPage<F>>,
    next_id: u64,
    /// The validity of the slots being decoded, reused.
    scratch: BooleanBufferBuilder,
    batch: Batch,
    /// The repetition levels of a skip, reused.
    skip_rep: Vec<u8>,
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

impl<F: Family> LeafChunk<F> {
    pub(super) fn new(pages: Pages, rows: u64, shape: LeafShape, family: F) -> Self {
        Self {
            pages,
            family,
            shape,
            dictionary: Dictionary::new(),
            page: None,
            next_id: 0,
            scratch: BooleanBufferBuilder::new(0),
            batch: Batch::default(),
            skip_rep: Vec::new(),
            rows_left: rows,
            fresh: true,
            prev_def: 0,
            levels_seen: 0,
            rows_seen: 0,
        }
    }

    /// The header of the next data page, keeping a dictionary page before it
    /// for later.
    fn next_data_page(&mut self) -> Result<Option<DataHeader>> {
        while let Some(page) = self.pages.next()? {
            match page {
                Page::Dictionary(header) => self.dictionary.keep(header),
                Page::Data(header) => return Ok(Some(header)),
            }
        }
        Ok(None)
    }

    /// Makes the data page `header` the current page.
    fn load(&mut self, header: &DataHeader) -> Result<()> {
        self.page = None;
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
                let (rep, after) = LevelDecoder::v1(rep_encoding, data, max_rep, n)?;
                let def_encoding = encoding(max_def, def_level_encoding)?;
                let (def, after) = LevelDecoder::v1(def_encoding, after, max_def, n)?;
                (rep, def, data.len() - after.len())
            }
            DataKind::V2 {
                rep_levels_len,
                def_levels_len,
                ..
            } => {
                let end = rep_levels_len.checked_add(def_levels_len);
                let Some((rep, def, end)) = end.and_then(|end| {
                    Some((
                        data.get(..rep_levels_len)?,
                        data.get(rep_levels_len..end)?,
                        end,
                    ))
                }) else {
                    return Err(ParquetError::EOF(format!(
                        "levels of {rep_levels_len} and {def_levels_len} bytes overrun a page of {} bytes",
                        data.len()
                    )));
                };
                (
                    LevelDecoder::rle(rep, max_rep)?,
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
        self.page = Some(LeafPage {
            rep,
            def,
            values,
            levels_left: header.rows,
            values_start,
            id,
            buffer,
        });
        Ok(())
    }

    /// The levels left in the current page, loading the next data page when
    /// it has none; `None` at the end of the chunk.
    fn page_levels(&mut self) -> Result<Option<usize>> {
        loop {
            match self.page.as_ref().map_or(0, |p| p.levels_left) {
                0 => {}
                left => return Ok(Some(left)),
            }
            self.page = None;
            match self.next_data_page()? {
                Some(header) => self.load(&header)?,
                None => return Ok(None),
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
    /// (appended), and finds where among them the read ends: at the start of
    /// row `want` (from 0), or at the first row start from position `from`
    /// on. Returns the levels to take (those before the end, or all), the
    /// row starts among them, and whether the read ends there; the decoder
    /// and `rep` then end at that start.
    fn scan_rows(
        page: &mut LeafPage<F>,
        block: usize,
        want: usize,
        from: Option<usize>,
        rep: &mut Vec<u8>,
        fresh: bool,
    ) -> Result<(usize, usize, bool)> {
        let saved = page.rep.clone();
        let at = rep.len();
        page.rep.decode(block, rep)?;
        let new = rep.get(at..).unwrap_or_default();
        if fresh && new.first().is_some_and(|&r| r != 0) {
            return Err(ParquetError::General(format!(
                "the first level of a column chunk has repetition level {}, not 0: it starts no \
                 row",
                new.first().copied().unwrap_or_default()
            )));
        }
        let by_want = find_row_start(new, want);
        let by_budget = from.and_then(|from| {
            let tail = new.get(from..)?;
            find_row_start(tail, 0).ok().map(|pos| from + pos)
        });
        let end = match (by_want, by_budget) {
            (Ok(a), Some(b)) => Some(a.min(b)),
            (Ok(a), None) => Some(a),
            (Err(_), b) => b,
        };
        match (end, by_want) {
            (Some(pos), _) => {
                let starts = count_eq(new.get(..pos).unwrap_or_default(), 0);
                rep.truncate(at + pos);
                page.rep = saved;
                page.rep.skip(pos)?;
                Ok((pos, starts, true))
            }
            (None, Err(zeros)) => Ok((block, zeros, false)),
            (None, Ok(_)) => Ok((block, 0, false)),
        }
    }

    /// Reads the next `take` levels of the current page, whose repetition
    /// levels are the last `take` of `out.rep` (if the leaf has them): their
    /// definition levels, and the values of their slots.
    fn take_levels(&mut self, take: usize, out: &mut LeafBatch) -> Result<()> {
        let Self {
            page,
            family,
            shape,
            scratch,
            batch,
            prev_def,
            levels_seen,
            ..
        } = self;
        let Some(page) = page.as_mut() else {
            return Ok(());
        };
        if take == 0 {
            return Ok(());
        }
        let levels = out.levels.saturating_add(take);
        if levels > MAX_BATCH_LEVELS {
            return Err(ParquetError::General(format!(
                "the rows of a read hold more than {MAX_BATCH_LEVELS} levels of a leaf of a \
                 nested column; read with a smaller batch size"
            )));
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
        out.levels = levels;
        out.at_max += valid;
        *levels_seen += take as u64;
        Ok(())
    }

    fn read_rows(&mut self, n: usize, budget: usize, out: &mut LeafBatch) -> Result<()> {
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
                    // A row start past the budget ends the read, but for the
                    // first level of the read
                    let from = budget
                        .saturating_sub(out.levels)
                        .max(usize::from(out.levels == 0));
                    let from = (from < block).then_some(from);
                    let fresh = std::mem::replace(&mut self.fresh, false);
                    let Some(page) = self.page.as_mut() else {
                        break;
                    };
                    let (take, starts, end) =
                        Self::scan_rows(page, block, n - rows, from, &mut out.rep, fresh)?;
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
        out.values = Some(self.family.finish(len, nulls)?);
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

    fn skip_rows(&mut self, n: usize) -> Result<usize> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let repeated = !self.shape.list_defs.is_empty();
        let mut rows = 0;
        let mut cut = false;
        // The levels of the row being skipped so far: a row holds at most as
        // many as a read does
        let mut row_levels = 0usize;
        while n > 0 && !cut && (repeated || rows < n) {
            if self.page.as_ref().is_none_or(|p| p.levels_left == 0) {
                self.page = None;
                let Some(header) = self.next_data_page()? else {
                    break;
                };
                // A page entirely skipped is not decompressed. A Data Page v2
                // of a column with repetition holds whole rows: its last row
                // ends with it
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
                        row_levels = 0;
                        self.levels_seen += header.rows as u64;
                        self.fresh = false;
                    }
                    None => self.load(&header)?,
                }
                continue;
            }

            let left = self.page.as_ref().map_or(0, |p| p.levels_left);
            let block = self.block_len(n - rows, left);
            let fresh = std::mem::replace(&mut self.fresh, false);
            let Some(page) = self.page.as_mut() else {
                break;
            };
            let take = match repeated {
                false => {
                    let take = (n - rows).min(left);
                    rows += take;
                    take
                }
                true => {
                    self.skip_rep.clear();
                    let (take, starts, found) =
                        Self::scan_rows(page, block, n - rows, None, &mut self.skip_rep, fresh)?;
                    row_levels = match self.skip_rep.iter().rposition(|&r| r == 0) {
                        Some(last) => take - last,
                        None => row_levels.saturating_add(take),
                    };
                    if row_levels > MAX_BATCH_LEVELS {
                        return Err(ParquetError::General(format!(
                            "a row of a nested column holds more than {MAX_BATCH_LEVELS} levels"
                        )));
                    }
                    rows += starts;
                    cut = found;
                    take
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
}

#[cold]
fn too_large(slots: usize) -> ParquetError {
    ParquetError::General(format!(
        "the {slots} values of a read of a nested column overflow its array; read with a smaller \
         batch size"
    ))
}

impl<F: Family> LeafDecode for LeafChunk<F> {
    fn read(&mut self, n: usize, budget: usize, out: &mut LeafBatch) -> Result<()> {
        self.read_rows(n, budget, out)
    }

    fn skip(&mut self, n: usize) -> Result<usize> {
        self.skip_rows(n)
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
