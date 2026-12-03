//! The families of byte arrays: offsets and values ([`Offsets`], for
//! `Utf8`, `Binary` and their `Large` forms) and views ([`Views`], for
//! `Utf8View` and `BinaryView`), and their forms that replace invalid
//! UTF-8 ([`lossy`]).

mod lossy;

pub(super) use lossy::{LossyOffsets, LossyViews};

use std::sync::Arc;

use arrow_array::types::{BinaryViewType, StringViewType};
use arrow_array::{
    ArrayRef, GenericBinaryArray, GenericByteViewArray, GenericStringArray, OffsetSizeTrait,
};
use arrow_buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use par1_compress::MAX_PAGE_LEN;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::SharedBuffer;
use par1_kernel::bitpack::{low_bits, read_u64_le};
use par1_kernel::dict::gather::{
    OffsetDictionary, ViewDictionary, decode_dict_bytes, decode_dict_views,
    decode_dict_views_spaced,
};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::plain::decode_bytes::{decode_offsets, decode_views_long, skip, view_of};
use par1_kernel::rle::HybridDecoder;
use par1_kernel::spread::{spread_in_place, spread_offsets_in_place};
use par1_kernel::utf8::validate_run;

use super::page::PageBuffer;
use super::value::{
    Batch, ByteValues, DictEmit, DictionaryCtx, Indices, Lossy, PageCtx, SelectCtx, SelectPage,
    Slots, ValueDecoder, Values, indices, reserve, rest, select_dict_indices,
};
use crate::selection::MaskSlice;

/// Skips `n` byte array values.
fn skip_values<D>(values: &mut Values<'_, Indices<'_, D>, ByteValues<'_>>, n: usize) -> Result<()> {
    match values {
        Values::Plain { data, pos } => *pos += skip(rest(data, *pos), n)?,
        Values::Encoded(Indices { indices, .. }) => indices.skip(n)?,
        Values::Other(d) => d.skip(n)?,
    }
    Ok(())
}

/// The most bytes of `DELTA_BYTE_ARRAY` and dictionary values a batch of
/// byte arrays holds, whatever its offsets (and views): a value of a few
/// bytes of the page can repeat a value before it of up to all the bytes of
/// the page, and an index of a few bits a dictionary value of up to all the
/// bytes of the dictionary page, so the values of a batch are bounded by a
/// size, not by the bytes of its pages. A batch holds at least one value,
/// which is no longer than its page.
///
/// For 32-bit offsets this is no bound beyond theirs; views of dictionary
/// values point into the dictionary page and copy nothing.
const MAX_BUILT_BYTES: usize = MAX_PAGE_LEN;

/// Whether a call that took none of the `n` values it was asked for takes
/// the next one whatever its size: when the batch, of `slots` slots, has
/// none yet, so that a batch holds at least one value and every read makes
/// progress. A batch with slots ends instead.
fn takes_one(taken: usize, n: usize, slots: usize) -> bool {
    taken == 0 && n > 0 && slots == 0
}

/// The slots of `slots` that a call of [`ValueDecoder::spaced`] took, for the
/// `taken` of their valid values its values call took: all of them, or
/// those before the first value not taken.
fn rows_taken(slots: &Slots<'_>, taken: usize) -> usize {
    match taken == slots.valid {
        true => slots.len,
        false => slots.rows_for(taken),
    }
}

/// The bytes of values that the next `n` PLAIN byte arrays of a page take
/// at most, of the `rows` the page has left (at least its values) in
/// `rest` bytes: all the bytes after their lengths if they are all its
/// values, else their share of them.
fn page_supply(rest: usize, n: usize, rows: usize) -> usize {
    let bytes = rest.saturating_sub(n.saturating_mul(4));
    if n >= rows {
        return bytes;
    }
    // At most `bytes`, as `n < rows`
    (bytes as u128 * n as u128 / rows as u128) as usize
}

/// The most bytes a read of dictionary-encoded byte arrays reserves for
/// their values, from the mean length of the dictionary's: beyond, the
/// buffer grows with the values decoded.
const MAX_GUESS_BYTES: usize = 1 << 24;

/// The bytes past the values that the kernels may write to when they copy
/// a short value (16 or 64 bytes at a time), and keep room for.
const COPY_SLACK: usize = 64;

/// The room past its length that a buffer handed out in an array may keep:
/// more, beyond its length again, and it is shrunk to its length.
const KEPT_ROOM: usize = 64 << 10;

/// `v`, shrunk to its length if its room passes its length and
/// [`KEPT_ROOM`] bytes, for an array: a batch reserves from guesses (the
/// mean length of a dictionary's values, a share of a page, the rows asked
/// for), which an array must not keep, while growth by doubling stays
/// within it and is not copied again.
fn fit<T>(mut v: Vec<T>) -> Vec<T> {
    let room = (v.capacity() - v.len()).saturating_mul(size_of::<T>());
    if room > (v.len() * size_of::<T>()).saturating_add(KEPT_ROOM) {
        v.shrink_to_fit();
    }
    v
}

/// Whether a view of `views` is of a value of more than 12 bytes, which
/// points into a buffer.
fn any_long(views: &[u128]) -> bool {
    views
        .iter()
        .fold(false, |long, &v| long | ((v as u32) > 12))
}

/// Largest offset `O` can represent.
#[inline]
pub(super) fn max_offset<O: OffsetSizeTrait>() -> usize {
    match O::IS_LARGE {
        true => usize::try_from(i64::MAX).unwrap_or(usize::MAX),
        false => i32::MAX as usize,
    }
}

fn invalid_utf8() -> ParquetError {
    ParquetError::General("invalid UTF-8 in string column".to_string())
}

#[derive(Clone, Copy)]
enum Utf8Check {
    None,
    Immediate,
    Run,
}

impl Utf8Check {
    fn immediate(utf8: bool) -> Self {
        if utf8 { Self::Immediate } else { Self::None }
    }

    fn run(utf8: bool) -> Self {
        if utf8 { Self::Run } else { Self::None }
    }
}

#[derive(Default)]
struct Utf8Run(Option<(usize, usize)>);

impl Utf8Run {
    #[inline]
    fn flush(&mut self, data: &[u8]) -> Result<()> {
        if let Some((start, end)) = self.0.take()
            && !validate_run(&data[start..end])
        {
            return Err(invalid_utf8());
        }
        Ok(())
    }

    #[inline]
    fn extend(&mut self, start: usize, end: usize) {
        if let Some((_, prev_end)) = self.0.as_mut() {
            debug_assert_eq!(*prev_end, start);
            *prev_end = end;
        } else {
            self.0 = Some((start, end));
        }
    }
}

/// `PLAIN` `BYTE_ARRAY` selective scan (`PlainSelect`):
/// - Coalesces consecutive all-zero 64-bit mask words into [`skip`].
/// - For unselected rows in non-zero words, jumps `pos += 4 + len` without
///   copying bytes or validating UTF-8.
/// - Invokes `emit` only for selected rows and rewinds `levels` on [`DictEmit::Stop`].
/// - Validates runs of accepted values when `validate_utf8` is set; ASCII length
///   prefixes between strings guarantee their internal UTF-8 boundaries.
#[expect(
    clippy::too_many_arguments,
    reason = "shared PLAIN byte-array selective scan reusing chunk scratch"
)]
pub(super) fn select_plain_bytes(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    data: &[u8],
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    emit: impl FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    let mut pending = Utf8Run::default();
    let result = select_plain_bytes_inner(
        nullable,
        validate_utf8,
        levels,
        data,
        pos,
        sel,
        scratch,
        batch,
        &mut pending,
        emit,
    );
    // A later framing, level or emit error cannot hide an earlier invalid value.
    pending.flush(data)?;
    result
}

#[expect(clippy::too_many_arguments, reason = "shared selective scan state")]
fn select_plain_bytes_inner(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    data: &[u8],
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    pending: &mut Utf8Run,
    mut emit: impl FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    let total = sel.len();
    let mut row = 0usize;
    while row < total {
        let mut zero_rows = 0usize;
        while row + zero_rows < total {
            let (w, width) = sel.word_at(row + zero_rows);
            if w != 0 {
                break;
            }
            zero_rows += width;
        }
        if zero_rows > 0 {
            pending.flush(data)?;
            let valid = if nullable {
                levels.count_max(zero_rows)?
            } else {
                zero_rows
            };
            if valid > 0 {
                *pos += skip(rest(data, *pos), valid)?;
            }
            row += zero_rows;
            if row >= total {
                break;
            }
        }

        let (w, width) = sel.word_at(row);
        debug_assert!(w != 0 && width > 0);
        let saved_levels = nullable.then(|| levels.clone());
        let v_word = if nullable {
            scratch.truncate(0);
            let nulls = levels.decode_validity(width, scratch)?;
            if nulls == 0 {
                low_bits(width as u32)
            } else if nulls == width {
                0
            } else {
                read_u64_le(scratch.as_slice(), 0) & low_bits(width as u32)
            }
        } else {
            low_bits(width as u32)
        };
        let valid = v_word.count_ones() as usize;
        if (w & v_word) == 0 {
            pending.flush(data)?;
            if valid > 0 {
                *pos += skip(rest(data, *pos), valid)?;
            }
            let sel_count = w.count_ones() as usize;
            for _ in 0..sel_count {
                let _ = emit(None)?;
            }
            batch.null(sel_count);
            row += width;
            continue;
        }

        let mut out_valid_word = 0u64;
        let mut out_count = 0usize;
        let mut stopped_at: Option<usize> = None;
        for i in 0..width {
            let is_valid = ((v_word >> i) & 1) != 0;
            let is_sel = ((w >> i) & 1) != 0;
            if validate_utf8 && !is_sel {
                pending.flush(data)?;
            }
            if !is_valid {
                if is_sel {
                    let _ = emit(None)?;
                    out_count += 1;
                }
                continue;
            }
            let hdr = data.get(*pos..*pos + 4).ok_or_else(|| {
                ParquetError::EOF("PLAIN byte array truncated in length prefix".to_string())
            })?;
            let len = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
            let val_start = *pos + 4;
            let val_end = val_start
                .checked_add(len as usize)
                .filter(|&e| e <= data.len())
                .ok_or_else(|| {
                    ParquetError::EOF("PLAIN byte array value extends past end of page".to_string())
                })?;
            if !is_sel {
                *pos = val_end;
                continue;
            }
            let run_start = if validate_utf8 && len & 0x8080_8080 != 0 {
                pending.flush(data)?;
                val_start
            } else {
                *pos
            };
            match emit(Some((val_start, &data[val_start..val_end])))? {
                DictEmit::Continue => {
                    if validate_utf8 {
                        pending.extend(run_start, val_end);
                    }
                    *pos = val_end;
                    out_valid_word |= 1u64 << out_count;
                    out_count += 1;
                }
                DictEmit::Stop => {
                    stopped_at = Some(i);
                    break;
                }
            }
        }
        if out_count > 0 {
            batch.append_word(out_valid_word, out_count);
        }
        if let Some(stop_bit) = stopped_at {
            pending.flush(data)?;
            if let Some(mut lv) = saved_levels {
                if stop_bit > 0 {
                    lv.skip(stop_bit)?;
                }
                *levels = lv;
            }
            return Ok(row + stop_bit);
        }
        row += width;
    }
    Ok(total)
}

/// Finds the next set bit in `valid_bits` at or after `from` (`from < len`).
#[inline]
fn next_valid_row(valid_bits: &[u8], nullable: bool, len: usize, from: usize) -> usize {
    if !nullable {
        return from;
    }
    let mut p = from;
    while p < len {
        let byte = valid_bits[p / 8] >> (p % 8);
        if byte != 0 {
            return (p + byte.trailing_zeros() as usize).min(len);
        }
        p = (p / 8 + 1) * 8;
    }
    len
}

/// Selective scan over `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY`:
/// - Skips leading unselected rows via `values.skip`.
/// - Tracks lengths/prefixes up to `last_end` (`len - trailing_zeros`) via a
///   single `each()` pass, skipping UTF-8 validation and output copies on
///   unselected rows.
/// - Skips trailing unselected rows via `values.skip`.
/// - Rewinds `levels` (leaving `values` positioned before the stopped item)
///   if `on_valid` returns [`DictEmit::Stop`].
pub(super) fn select_delta_bytes(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    values: &mut ByteValues<'_>,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    mut emit: impl FnMut(Option<(Option<usize>, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    let total = sel.len();
    let Some(bounds) = sel.selected_bounds() else {
        let valid = if nullable {
            levels.count_max(total)?
        } else {
            total
        };
        if valid > 0 {
            values.skip(valid)?;
        }
        return Ok(total);
    };
    let lead = bounds.start;
    let last_end = bounds.end;
    let trail = total - last_end;

    if lead > 0 {
        let lv = if nullable {
            levels.count_max(lead)?
        } else {
            lead
        };
        if lv > 0 {
            values.skip(lv)?;
        }
    }

    let active_len = last_end - lead;
    let saved_levels = nullable.then(|| levels.clone());
    let active_valid = if nullable {
        scratch.truncate(0);
        let nulls = levels.decode_validity(active_len, scratch)?;
        active_len - nulls
    } else {
        active_len
    };

    if active_valid == 0 {
        let sel_count = sel.selected();
        for _ in 0..sel_count {
            let _ = emit(None)?;
        }
        batch.null(sel_count);
        if trail > 0 {
            let tv = levels.count_max(trail)?;
            if tv > 0 {
                values.skip(tv)?;
            }
        }
        return Ok(total);
    }

    let valid_bits: &[u8] = if nullable { scratch.as_slice() } else { &[] };
    let mut row_idx = 0usize;
    let mut stop_rel: Option<usize> = None;

    let mut visit = |at_opt: Option<usize>, slice: &[u8]| -> Result<bool> {
        let bit_k = next_valid_row(valid_bits, nullable, active_len, row_idx);
        debug_assert!(bit_k < active_len);
        for r in row_idx..bit_k {
            if sel.bit(lead + r) {
                let _ = emit(None)?;
                batch.push_valid(false);
            }
        }
        if !sel.bit(lead + bit_k) {
            row_idx = bit_k + 1;
            return Ok(true);
        }
        match emit(Some((at_opt, slice)))? {
            DictEmit::Continue => {
                batch.push_valid(true);
                row_idx = bit_k + 1;
                Ok(true)
            }
            DictEmit::Stop => {
                stop_rel = Some(bit_k);
                Ok(false)
            }
        }
    };

    match values {
        ByteValues::Length(d) => {
            d.each(active_valid, |at, v| visit(Some(at), v))?;
        }
        ByteValues::Bytes(d) => {
            d.each(active_valid, |v| visit(None, v))?;
        }
    }

    if let Some(stop_bit) = stop_rel {
        if let Some(mut lv) = saved_levels {
            if stop_bit > 0 {
                lv.skip(stop_bit)?;
            }
            *levels = lv;
        }
        return Ok(lead + stop_bit);
    }

    for r in row_idx..active_len {
        if sel.bit(lead + r) {
            let _ = emit(None)?;
            batch.push_valid(false);
        }
    }
    if trail > 0 {
        let tv = if nullable {
            levels.count_max(trail)?
        } else {
            trail
        };
        if tv > 0 {
            values.skip(tv)?;
        }
    }
    Ok(total)
}

/// Byte arrays as offsets `O` into one values buffer. With `utf8`, every
/// value is checked to be UTF-8, once, by the kernel that reads it from the
/// page.
pub(super) struct Offsets<O: OffsetSizeTrait + par1_ir::Offset> {
    /// Starts with 0, and ends with `values.len()`.
    offsets: Vec<O>,
    values: Vec<u8>,
    utf8: bool,
    /// The most bytes of values in a batch, besides the limit of `O`.
    max_bytes: usize,
}

impl<O: OffsetSizeTrait + par1_ir::Offset> Offsets<O> {
    pub(super) fn new(utf8: bool) -> Self {
        Self::with_max_bytes(utf8, usize::MAX)
    }

    /// The family whose batches hold at most `max_bytes` bytes of values
    /// (and at least one value).
    pub(super) fn with_max_bytes(utf8: bool, max_bytes: usize) -> Self {
        Self {
            offsets: vec![O::ZERO],
            values: Vec::new(),
            utf8,
            max_bytes,
        }
    }

    /// The bytes of built values the batch has room for.
    fn built_room(&self) -> usize {
        MAX_BUILT_BYTES.saturating_sub(self.values.len())
    }

    /// Spreads the `taken` values a [`ValueDecoder::spaced`] call appended after
    /// the offsets of `start` slots to the slots of `slots` they fill, and
    /// returns how many those are.
    fn spread(&mut self, start: usize, slots: &Slots<'_>, taken: usize) -> Result<usize> {
        let rows = rows_taken(slots, taken);
        spread_offsets_in_place(&mut self.offsets, start, &slots.validity(rows)?)?;
        Ok(rows)
    }

    /// Appends the next of `n` values, as many as fit `room` bytes.
    fn append(
        &mut self,
        values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
        n: usize,
        room: usize,
    ) -> Result<usize> {
        match values {
            Values::Plain { data, pos } => {
                let taken = decode_offsets(
                    rest(data, *pos),
                    n,
                    self.utf8,
                    room,
                    &mut self.offsets,
                    &mut self.values,
                )?;
                *pos += taken.bytes;
                Ok(taken.values)
            }
            Values::Encoded(Indices { indices, dict }) => {
                // One bound more per call, none per value: the kernel checks
                // every value against `room` already
                let room = room.min(self.built_room());
                decode_dict_bytes(indices, dict, n, room, &mut self.offsets, &mut self.values)
            }
            Values::Other(ByteValues::Length(d)) => {
                d.decode_offsets(n, self.utf8, room, &mut self.offsets, &mut self.values)
            }
            Values::Other(ByteValues::Bytes(d)) => {
                let room = room.min(self.built_room());
                d.decode_offsets(n, self.utf8, room, &mut self.offsets, &mut self.values)
            }
        }
    }

    /// The dictionary of the `n` PLAIN values of `page`.
    fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<OffsetDictionary<i32>> {
        let (mut offsets, mut values) = (Vec::new(), Vec::new());
        let taken = decode_offsets::<i32>(
            page.as_slice(),
            n,
            self.utf8,
            usize::MAX,
            &mut offsets,
            &mut values,
        )?;
        if taken.values < n {
            return Err(ParquetError::General(format!(
                "dictionary of {n} values overflows 32-bit offsets"
            )));
        }
        if offsets.is_empty() {
            offsets.push(0);
        }
        OffsetDictionary::try_new(offsets, bytes::Bytes::from(values))
    }

    /// Appends one null slot to `self.offsets`.
    #[inline]
    fn push_null_slot(&mut self) -> Result<()> {
        reserve(&mut self.offsets, 1)?;
        let last = self
            .offsets
            .last()
            .copied()
            .unwrap_or_else(<O as par1_ir::Offset>::zero);
        self.offsets.push(last);
        Ok(())
    }

    /// Appends one non-null value slice to `self`, checking `limit` (and
    /// allowing one value up to `max_offset::<O>()` when the batch is empty)
    /// and validating UTF-8 immediately or in the caller's run.
    fn push_strict_value(
        &mut self,
        slice: &[u8],
        limit: usize,
        check_utf8: Utf8Check,
    ) -> Result<DictEmit> {
        let len = slice.len();
        if len > limit.saturating_sub(self.values.len()) {
            if self.offsets.len() > 1 {
                return Ok(DictEmit::Stop);
            }
            if len > max_offset::<O>().saturating_sub(self.values.len()) {
                return Err(ParquetError::General(format!(
                    "byte array value of {len} bytes overflows array offsets"
                )));
            }
        }
        if matches!(check_utf8, Utf8Check::Immediate) && std::str::from_utf8(slice).is_err() {
            return Err(invalid_utf8());
        }
        let reserved = reserve(&mut self.offsets, 1).and_then(|()| reserve(&mut self.values, len));
        if let Err(error) = reserved {
            // Budget/offset failures precede validation; reserve failures follow it.
            if matches!(check_utf8, Utf8Check::Run) && !validate_run(slice) {
                return Err(invalid_utf8());
            }
            return Err(error);
        }
        self.values.extend_from_slice(slice);
        self.offsets
            .push(<O as par1_ir::Offset>::usize_as(self.values.len()));
        Ok(DictEmit::Continue)
    }
}

impl<O: OffsetSizeTrait + par1_ir::Offset> ValueDecoder for Offsets<O> {
    type Dict = OffsetDictionary<i32>;
    type Encoded<'a> = Indices<'a, OffsetDictionary<i32>>;
    type Other<'a> = ByteValues<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictionaryCtx<'_, OffsetDictionary<i32>>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        indices(encoding, section, dictionary, |page, n| {
            self.dictionary(page, n)
        })
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<ByteValues<'a>>> {
        ByteValues::new(encoding, section)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        reserve(&mut self.offsets, rows)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        let room = self.max_bytes.saturating_sub(self.values.len());
        // The bytes of a PLAIN page are there: reserve for those of the
        // batch at once. Dictionary indices do not tell the bytes they
        // select, which grow the buffer as they come.
        if let Values::Plain { data, pos } = values {
            let supply = page_supply(rest(data, *pos).len(), n, page.rows_left);
            reserve(
                &mut self.values,
                supply.min(room).saturating_add(COPY_SLACK),
            )?;
        }
        if let Values::Encoded(Indices { dict, .. }) = values {
            let mean = dict.values().len().div_ceil(dict.len().max(1));
            let guess = mean
                .saturating_mul(n)
                .min(room)
                .min(self.built_room())
                .min(MAX_GUESS_BYTES);
            reserve(&mut self.values, guess.saturating_add(COPY_SLACK))?;
        }
        let taken = self.append(values, n, room)?;
        if takes_one(taken, n, self.offsets.len() - 1) {
            return self.append(values, 1, usize::MAX);
        }
        Ok(taken)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        // The offsets end with the start of the next value
        let start = self.offsets.len() - 1;
        let taken = self.dense(values, page, slots.valid)?;
        self.spread(start, slots, taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.offsets, n)?;
        let last = self.offsets.last().copied().unwrap_or(O::ZERO);
        self.offsets.resize(self.offsets.len() + n, last);
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        skip_values(values, n)
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let offsets = fit(std::mem::replace(&mut self.offsets, vec![O::ZERO]));
        let values = Buffer::from_vec(fit(std::mem::take(&mut self.values)));
        debug_assert_eq!(offsets.len(), len + 1);
        // SAFETY: the offsets start at 0 and ascend within the values: each
        // kernel that appends a value (the `decode_offsets` of PLAIN and the
        // DELTA decoders, `decode_dict_bytes`) appends the offset of its
        // end, and `spread_offsets_in_place` and `Self::nulls` only repeat
        // offsets
        let offsets = unsafe { OffsetBuffer::new_unchecked(ScalarBuffer::from(offsets)) };
        if !self.utf8 {
            debug_assert!(
                GenericBinaryArray::<O>::try_new(offsets.clone(), values.clone(), nulls.clone())
                    .is_ok()
            );
            // SAFETY: the offsets are valid as above, and any bytes are a
            // binary value
            let array = unsafe { GenericBinaryArray::<O>::new_unchecked(offsets, values, nulls) };
            return Ok(Arc::new(array));
        }

        debug_assert!(
            GenericStringArray::<O>::try_new(offsets.clone(), values.clone(), nulls.clone())
                .is_ok()
        );
        // SAFETY: every value is valid UTF-8: the `decode_offsets` kernels
        // with `utf8` checked each value they took from a data page or from
        // the dictionary page (`Self::dictionary`), `LossyOffsets` appends
        // values it replaced (`lossy::push_replaced`), and
        // `decode_dict_bytes` copies whole values of a dictionary of either;
        // null slots are empty. The offsets are valid as above.
        let array = unsafe { GenericStringArray::<O>::new_unchecked(offsets, values, nulls) };
        Ok(Arc::new(array))
    }

    fn dictionary_indices_mut<'a, 'b>(
        values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        match values {
            Values::Encoded(Indices { indices, .. }) => Some(indices),
            _ => None,
        }
    }

    fn dictionary_array(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(ArrayRef, Option<Lossy>)>> {
        let saved = self.max_bytes;
        self.max_bytes = usize::MAX;
        let res = (|| {
            let mut values = Values::Plain {
                data: body.as_slice(),
                pos: 0,
            };
            let page = PageCtx {
                buffer: body,
                values_start: 0,
                id: u64::MAX,
                rows_left: n,
            };
            let taken = self.dense(&mut values, &page, n)?;
            if taken < n {
                let _ = self.finish(taken, None);
                return Ok(None);
            }
            Ok(Some((self.finish(n, None)?, None)))
        })();
        self.max_bytes = saved;
        res
    }

    fn select_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut SelectCtx<'_, '_>,
    ) -> Result<SelectPage> {
        let utf8 = self.utf8;
        let max_off = max_offset::<O>();
        let plain_limit = self.max_bytes.min(max_off);
        let built_limit = self.max_bytes.min(MAX_BUILT_BYTES).min(max_off);
        reserve(&mut self.offsets, ctx.sel.selected())?;

        let consumed_rows = match values {
            Values::Plain { data, pos } => select_plain_bytes(
                ctx.nullable,
                utf8,
                ctx.levels,
                data,
                pos,
                ctx.sel,
                ctx.scratch,
                ctx.batch,
                |row| match row {
                    None => {
                        self.push_null_slot()?;
                        Ok(DictEmit::Continue)
                    }
                    Some((_, slice)) => {
                        self.push_strict_value(slice, plain_limit, Utf8Check::run(utf8))
                    }
                },
            )?,
            Values::Encoded(Indices { indices, dict }) => {
                let dict_offsets = dict.offsets();
                let dict_bytes = dict.values();
                select_dict_indices(ctx, indices, dict.len(), |key| match key {
                    None => {
                        self.push_null_slot()?;
                        Ok(DictEmit::Continue)
                    }
                    Some(k) => {
                        let k = k as usize;
                        let s = dict_offsets[k] as usize;
                        let e = dict_offsets[k + 1] as usize;
                        // Dictionary values were validated when the dictionary page decoded.
                        self.push_strict_value(&dict_bytes[s..e], built_limit, Utf8Check::None)
                    }
                })?
            }
            Values::Other(d) => {
                let limit = match d {
                    ByteValues::Length(_) => plain_limit,
                    ByteValues::Bytes(_) => built_limit,
                };
                select_delta_bytes(
                    ctx.nullable,
                    ctx.levels,
                    d,
                    ctx.sel,
                    ctx.scratch,
                    ctx.batch,
                    |row| match row {
                        None => {
                            self.push_null_slot()?;
                            Ok(DictEmit::Continue)
                        }
                        Some((_, slice)) => {
                            self.push_strict_value(slice, limit, Utf8Check::immediate(utf8))
                        }
                    },
                )?
            }
        };
        Ok(SelectPage::Handled { consumed_rows })
    }
}

/// Byte arrays as views (`Utf8View` with `utf8`, `BinaryView`): values of
/// more than 12 bytes point into the page buffers, and into the dictionary
/// page. The array keeps a buffer only if a value points into it.
pub(super) struct Views {
    views: Vec<u128>,
    buffers: Vec<Buffer>,
    /// The page whose buffer is in `buffers`, and its index.
    page: Option<(u64, u32)>,
    /// The index of the first dictionary buffer in `buffers`, once added.
    dict_shift: Option<u32>,
    /// The values of more than 12 bytes of `DELTA_BYTE_ARRAY` pages, which
    /// are built rather than in a page, and the index in `buffers` that
    /// their views name, whose buffer is a placeholder until the batch is
    /// finished.
    built: Vec<u8>,
    built_index: Option<u32>,
    /// The most bytes of `built` in a batch.
    max_built: usize,
    utf8: bool,
}

impl Views {
    pub(super) fn new(utf8: bool) -> Self {
        Self::with_max_built(utf8, MAX_BUILT_BYTES)
    }

    /// The family whose batches hold at most `max_built` bytes of built
    /// values (and at least one value).
    pub(super) fn with_max_built(utf8: bool, max_built: usize) -> Self {
        Self {
            views: Vec::new(),
            buffers: Vec::new(),
            page: None,
            dict_shift: None,
            built: Vec::new(),
            built_index: None,
            max_built,
            utf8,
        }
    }

    fn next_buffer(&self) -> Result<u32> {
        u32::try_from(self.buffers.len())
            .map_err(|_| ParquetError::General("too many view buffers".to_string()))
    }

    /// Appends the views that `decode` makes of values of `page`, to which
    /// it gives the index in `buffers` that the views of long values name:
    /// the page's, or the next, which the page then takes if one of them is
    /// long. `decode` returns whether one is, `None` if it does not tell.
    fn page_views(
        &mut self,
        page: &PageCtx<'_>,
        decode: impl FnOnce(&mut Vec<u128>, u32) -> Result<Option<bool>>,
    ) -> Result<()> {
        let (index, kept) = match self.page {
            Some((id, index)) if id == page.id => (index, true),
            _ => (self.next_buffer()?, false),
        };
        let start = self.views.len();
        let long = decode(&mut self.views, index)?;
        if !kept && long.unwrap_or_else(|| any_long(&self.views[start..])) {
            self.buffers.push(Buffer::from(page.buffer.bytes()));
            self.page = Some((page.id, index));
        }
        Ok(())
    }

    /// The index in `buffers` of the values built in `built`, which the
    /// batch gets the first time.
    fn built_buffer(&mut self) -> Result<u32> {
        if let Some(index) = self.built_index {
            return Ok(index);
        }
        let index = self.next_buffer()?;
        self.buffers.push(Buffer::from_vec(Vec::<u8>::new()));
        self.built_index = Some(index);
        Ok(index)
    }

    /// Spreads the `taken` views a [`ValueDecoder::spaced`] call appended after
    /// `start` views to the slots of `slots` they fill, and returns how many
    /// those are.
    fn spread(&mut self, start: usize, slots: &Slots<'_>, taken: usize) -> Result<usize> {
        let rows = rows_taken(slots, taken);
        spread_in_place(&mut self.views, start, &slots.validity(rows)?)?;
        Ok(rows)
    }

    /// The index of the first buffer of `dict` in the batch, adding them
    /// first.
    fn dict_buffers(&mut self, dict: &ViewDictionary) -> Result<u32> {
        if let Some(shift) = self.dict_shift {
            return Ok(shift);
        }
        let shift = self.next_buffer()?;
        for buffer in dict.buffers() {
            let bytes = buffer.as_bytes_if_bytes().ok_or_else(|| {
                ParquetError::General("dictionary buffer is not backed by bytes".to_string())
            })?;
            self.buffers.push(Buffer::from(bytes));
        }
        self.dict_shift = Some(shift);
        Ok(shift)
    }

    /// The dictionary of the `n` PLAIN values of `page`, which keeps the
    /// page only if a value points into it.
    fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<ViewDictionary> {
        let mut views = Vec::new();
        let (_, long) = decode_views_long(page.as_slice(), n, self.utf8, 0, 0, &mut views)?;
        let buffers = match long {
            true => vec![SharedBuffer::from(page.bytes())],
            false => Vec::new(),
        };
        ViewDictionary::try_new(views, buffers)
    }

    /// Ensures `page.buffer` is registered in `self.buffers` and returns its
    /// buffer index.
    pub(super) fn ensure_page_buffer(&mut self, page: &PageCtx<'_>) -> Result<u32> {
        if let Some((id, idx)) = self.page
            && id == page.id
        {
            return Ok(idx);
        }
        let idx = self.next_buffer()?;
        self.buffers.push(Buffer::from(page.buffer.bytes()));
        self.page = Some((page.id, idx));
        Ok(idx)
    }

    /// Appends a value (validating UTF-8 when `check_utf8` is set) either
    /// inline, pointing into `page.buffer` (when `section_offset` is `Some`),
    /// or copied into `self.built` (when `section_offset` is `None`).
    fn push_strict_view(
        &mut self,
        page: &PageCtx<'_>,
        section_offset: Option<usize>,
        slice: &[u8],
        check_utf8: bool,
    ) -> Result<DictEmit> {
        if check_utf8 && std::str::from_utf8(slice).is_err() {
            return Err(invalid_utf8());
        }
        reserve(&mut self.views, 1)?;
        if slice.len() <= 12 {
            self.views.push(view_of(slice, 0, 0));
            return Ok(DictEmit::Continue);
        }
        if let Some(at) = section_offset {
            let offset = page
                .values_start
                .checked_add(at)
                .and_then(|o| u32::try_from(o).ok())
                .ok_or_else(|| {
                    ParquetError::General(format!(
                        "view offset overflows u32 for value of {} bytes",
                        slice.len()
                    ))
                })?;
            let buf_idx = self.ensure_page_buffer(page)?;
            self.views.push(view_of(slice, buf_idx, offset));
            return Ok(DictEmit::Continue);
        }
        // `DELTA_BYTE_ARRAY` long value: copy into `self.built` respecting `self.max_built`.
        let len = slice.len();
        if len > self.max_built.saturating_sub(self.built.len()) {
            if !self.views.is_empty() {
                return Ok(DictEmit::Stop);
            }
            if len > (u32::MAX as usize).saturating_sub(self.built.len()) {
                return Err(ParquetError::General(format!(
                    "built view value of {len} bytes overflows u32 offset"
                )));
            }
        }
        let start = self.built.len();
        let offset = u32::try_from(start)
            .ok()
            .filter(|_| u32::try_from(start + len).is_ok())
            .ok_or_else(|| {
                ParquetError::General(format!("built view value of {len} bytes overflows u32"))
            })?;
        reserve(&mut self.built, len)?;
        self.built.extend_from_slice(slice);
        let buf_idx = self.built_buffer()?;
        self.views
            .push(view_of(&self.built[start..], buf_idx, offset));
        Ok(DictEmit::Continue)
    }

    /// Compacts any backing buffer in `self.buffers` whose surviving long
    /// (`> 12B`) view bytes are strictly less than 75% (`retained * 4 < buf.len() * 3`)
    /// of the buffer's size, copying surviving long strings into a compact
    /// buffer so low-selectivity views do not pin large page buffers.
    pub(super) fn compact_sparse_buffers(&mut self) -> Result<()> {
        if self.buffers.is_empty() {
            return Ok(());
        }
        if let Some(index) = self.built_index.take() {
            let built = Buffer::from_vec(fit(std::mem::take(&mut self.built)));
            if let Some(slot) = self.buffers.get_mut(index as usize) {
                *slot = built;
            }
        }
        let mut retained = vec![0usize; self.buffers.len()];
        for &v in &self.views {
            let len = v as u32 as usize;
            if len > 12 {
                let buf_idx = (v >> 64) as u32 as usize;
                retained[buf_idx] = retained[buf_idx].saturating_add(len);
            }
        }
        let any_sparse = self
            .buffers
            .iter()
            .enumerate()
            .any(|(i, buf)| retained[i].saturating_mul(4) < buf.len().saturating_mul(3));
        if !any_sparse {
            return Ok(());
        }

        let mut is_dense = vec![false; self.buffers.len()];
        let mut remap = vec![0u32; self.buffers.len()];
        let mut new_buffers: Vec<Buffer> = Vec::new();
        let mut sparse_total = 0usize;
        for (i, buf) in self.buffers.iter().enumerate() {
            if retained[i] > 0 && retained[i].saturating_mul(4) >= buf.len().saturating_mul(3) {
                is_dense[i] = true;
                remap[i] = u32::try_from(new_buffers.len())
                    .map_err(|_| ParquetError::General("too many view buffers".to_string()))?;
                new_buffers.push(buf.clone());
            } else {
                sparse_total = sparse_total.saturating_add(retained[i]);
            }
        }

        let mut compact_data: Vec<u8> = Vec::new();
        if sparse_total > 0 {
            reserve(&mut compact_data, sparse_total.min(u32::MAX as usize))?;
        }
        let mut compact_buf_idx = u32::try_from(new_buffers.len())
            .map_err(|_| ParquetError::General("too many view buffers".to_string()))?;

        for v in &mut self.views {
            let len = *v as u32 as usize;
            if len <= 12 {
                continue;
            }
            let old_idx = (*v >> 64) as u32 as usize;
            if is_dense[old_idx] {
                let new_idx = remap[old_idx];
                *v = (*v & !(0xFFFF_FFFFu128 << 64)) | (u128::from(new_idx) << 64);
            } else {
                let old_off = (*v >> 96) as u32 as usize;
                let slice = &self.buffers[old_idx].as_slice()[old_off..old_off + len];
                if compact_data.len().saturating_add(len) > u32::MAX as usize {
                    new_buffers.push(Buffer::from_vec(std::mem::take(&mut compact_data)));
                    compact_buf_idx = u32::try_from(new_buffers.len())
                        .map_err(|_| ParquetError::General("too many view buffers".to_string()))?;
                }
                let new_off = compact_data.len() as u32;
                compact_data.extend_from_slice(slice);
                *v = view_of(slice, compact_buf_idx, new_off);
            }
        }

        if !compact_data.is_empty() {
            new_buffers.push(Buffer::from_vec(compact_data));
        }
        self.buffers = new_buffers;
        self.page = None;
        self.dict_shift = None;
        Ok(())
    }
}

impl ValueDecoder for Views {
    type Dict = ViewDictionary;
    type Encoded<'a> = Indices<'a, ViewDictionary>;
    type Other<'a> = ByteValues<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictionaryCtx<'_, ViewDictionary>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        indices(encoding, section, dictionary, |page, n| {
            self.dictionary(page, n)
        })
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<ByteValues<'a>>> {
        ByteValues::new(encoding, section)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        reserve(&mut self.views, rows)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        let utf8 = self.utf8;
        match values {
            Values::Plain { data, pos } => {
                let (base, input) = (page.values_start + *pos, rest(data, *pos));
                self.page_views(page, |views, index| {
                    let (bytes, long) = decode_views_long(input, n, utf8, index, base, views)?;
                    *pos += bytes;
                    Ok(Some(long))
                })?;
            }
            Values::Encoded(Indices { indices, dict }) => {
                let shift = self.dict_buffers(dict)?;
                decode_dict_views(indices, dict, shift, n, &mut self.views)?;
            }
            Values::Other(ByteValues::Length(d)) => {
                self.page_views(page, |views, index| {
                    d.decode_views(n, utf8, index, page.values_start, views)
                        .map(|()| None)
                })?;
            }
            Values::Other(ByteValues::Bytes(d)) => {
                let index = match self.built_index {
                    Some(index) => index,
                    None => self.next_buffer()?,
                };
                let had = self.built.len();
                let room = self.max_built.saturating_sub(had);
                let slots = self.views.len();
                let (built, views) = (&mut self.built, &mut self.views);
                let mut taken = d.decode_views(n, utf8, room, index, built, views)?;
                if takes_one(taken, n, slots) {
                    taken = d.decode_views(1, utf8, usize::MAX, index, built, views)?;
                }
                if self.built.len() > had {
                    self.built_buffer()?;
                }
                return Ok(taken);
            }
        }
        Ok(n)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        match values {
            Values::Encoded(Indices { indices, dict }) => {
                let validity = slots.validity(slots.len)?;
                let shift = self.dict_buffers(dict)?;
                decode_dict_views_spaced(indices, dict, shift, &validity, &mut self.views)?;
                Ok(slots.len)
            }
            Values::Plain { .. } | Values::Other(_) => {
                let start = self.views.len();
                // Fewer only for the bytes of `DELTA_BYTE_ARRAY` values
                let taken = self.dense(values, page, slots.valid)?;
                self.spread(start, slots, taken)
            }
        }
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.views, n)?;
        self.views.resize(self.views.len() + n, 0);
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        skip_values(values, n)
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let views = ScalarBuffer::from(fit(std::mem::take(&mut self.views)));
        if let Some(index) = self.built_index.take() {
            let built = Buffer::from_vec(fit(std::mem::take(&mut self.built)));
            if let Some(slot) = self.buffers.get_mut(index as usize) {
                *slot = built;
            }
        }
        let buffers: Arc<[Buffer]> = std::mem::take(&mut self.buffers).into();
        self.page = None;
        self.dict_shift = None;
        debug_assert_eq!(views.len(), len);
        if !self.utf8 {
            debug_assert!(
                GenericByteViewArray::<BinaryViewType>::try_new(
                    views.clone(),
                    Arc::clone(&buffers),
                    nulls.clone()
                )
                .is_ok()
            );
            // SAFETY: every view is valid for the buffers: `decode_views`
            // made the views of a page from the values in its buffer, at
            // the index of `Self::dense`, and the buffer is at that index
            // whenever a view points into it (an inline view points
            // nowhere), and so for `DeltaLengthDecoder::decode_views`;
            // `DeltaByteArrayDecoder::decode_views` made views into
            // `built`, which is at their index once a value is in it;
            // `ViewDictionary::try_new` checked the views of the
            // dictionary for its buffers, which `decode_dict_views` shifts
            // to their index in `buffers`; null slots are the empty view
            let array = unsafe {
                GenericByteViewArray::<BinaryViewType>::new_unchecked(views, buffers, nulls)
            };
            return Ok(Arc::new(array));
        }

        debug_assert!(
            GenericByteViewArray::<StringViewType>::try_new(
                views.clone(),
                Arc::clone(&buffers),
                nulls.clone()
            )
            .is_ok()
        );
        // SAFETY: the views are valid for the buffers, as above (and for the
        // views `LossyViews` makes, which point into the page or `built` as
        // those of the kernels do), and every value is valid UTF-8: the
        // `decode_views` kernels with `utf8` checked the values of the data
        // pages and of the dictionary page (`Self::dictionary`), whose views
        // `decode_dict_views` copies, and `LossyViews` makes views of valid
        // or replaced values only
        let array =
            unsafe { GenericByteViewArray::<StringViewType>::new_unchecked(views, buffers, nulls) };
        Ok(Arc::new(array))
    }

    fn finish_selected(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        self.compact_sparse_buffers()?;
        self.finish(len, nulls)
    }

    fn dictionary_indices_mut<'a, 'b>(
        values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        match values {
            Values::Encoded(Indices { indices, .. }) => Some(indices),
            _ => None,
        }
    }

    fn dictionary_array(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(ArrayRef, Option<Lossy>)>> {
        let saved = self.max_built;
        self.max_built = MAX_BUILT_BYTES;
        let res = (|| {
            let mut values = Values::Plain {
                data: body.as_slice(),
                pos: 0,
            };
            let page = PageCtx {
                buffer: body,
                values_start: 0,
                id: u64::MAX,
                rows_left: n,
            };
            let taken = self.dense(&mut values, &page, n)?;
            if taken < n {
                let _ = self.finish(taken, None);
                return Ok(None);
            }
            Ok(Some((self.finish(n, None)?, None)))
        })();
        self.max_built = saved;
        res
    }

    fn select_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut SelectCtx<'_, '_>,
    ) -> Result<SelectPage> {
        reserve(&mut self.views, ctx.sel.selected())?;
        let page = ctx.page;
        let utf8 = self.utf8;
        let consumed_rows = match values {
            Values::Plain { data, pos } => select_plain_bytes(
                ctx.nullable,
                utf8,
                ctx.levels,
                data,
                pos,
                ctx.sel,
                ctx.scratch,
                ctx.batch,
                |row| match row {
                    None => {
                        self.views.push(0);
                        Ok(DictEmit::Continue)
                    }
                    Some((at, slice)) => self
                        .push_strict_view(page, Some(at), slice, false)
                        .map_err(|error| {
                            // Views validate before attempting to reserve or append.
                            if utf8 && !validate_run(slice) {
                                invalid_utf8()
                            } else {
                                error
                            }
                        }),
                },
            )?,
            Values::Encoded(Indices { indices, dict }) => {
                let shift = self.dict_buffers(dict)?;
                let dict_views = dict.views();
                let out_views = &mut self.views;
                select_dict_indices(ctx, indices, dict.len(), |key| {
                    match key {
                        None => out_views.push(0),
                        Some(k) => {
                            let v = dict_views[k as usize];
                            let shifted = if (v as u32) > 12 {
                                v + (u128::from(shift) << 64)
                            } else {
                                v
                            };
                            out_views.push(shifted);
                        }
                    }
                    Ok(DictEmit::Continue)
                })?
            }
            Values::Other(d) => select_delta_bytes(
                ctx.nullable,
                ctx.levels,
                d,
                ctx.sel,
                ctx.scratch,
                ctx.batch,
                |row| match row {
                    None => {
                        self.views.push(0);
                        Ok(DictEmit::Continue)
                    }
                    Some((at_opt, slice)) => self.push_strict_view(page, at_opt, slice, utf8),
                },
            )?,
        };
        Ok(SelectPage::Handled { consumed_rows })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::selection::WindowSelection;
    use arrow_buffer::BooleanBuffer;

    fn frame(out: &mut Vec<u8>, value: &[u8]) {
        out.extend_from_slice(&u32::try_from(value.len()).unwrap().to_le_bytes());
        out.extend_from_slice(value);
    }

    fn selection(bits: &[bool]) -> WindowSelection {
        let bits: BooleanBuffer = bits.iter().copied().collect();
        WindowSelection::from_boolean_buffer(&bits)
    }

    type ScanOutput = (usize, usize, Vec<Option<Vec<u8>>>, Batch);

    fn scan(
        data: &[u8],
        scan_from: usize,
        keep: &[bool],
        def: Option<&[u8]>,
        validate_utf8: bool,
    ) -> Result<ScanOutput> {
        let mut levels =
            LevelDecoder::rle(def.unwrap_or_default(), u8::from(def.is_some())).unwrap();
        let mut pos = scan_from;
        let mut batch = Batch::default();
        let mut emitted = Vec::new();
        let took = select_plain_bytes(
            def.is_some(),
            validate_utf8,
            &mut levels,
            data,
            &mut pos,
            &selection(keep).as_mask_slice().unwrap(),
            &mut BitBufferBuilder::new(64),
            &mut batch,
            |value| {
                emitted.push(value.map(|(_, bytes)| bytes.to_vec()));
                Ok(DictEmit::Continue)
            },
        )?;
        Ok((took, pos, emitted, batch))
    }

    fn assert_invalid_utf8(error: ParquetError) {
        match error {
            ParquetError::General(s) => assert_eq!(s, "invalid UTF-8 in string column"),
            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn plain_utf8_runs_match_scalar_for_selected_values() {
        for count in [63, 64, 65, 257] {
            for nullable in [false, true] {
                let keep: Vec<_> = (0..count)
                    .map(|i| match i {
                        64 if count == 65 => true,
                        64..=127 => false,
                        128..=191 => !nullable || i % 2 == 0,
                        _ => i % 13 != 4,
                    })
                    .collect();
                let values: Vec<_> = (0..count)
                    .map(|i| {
                        if nullable && (i % 7 == 0 || ((128..192).contains(&i) && keep[i])) {
                            None
                        } else if keep[i] {
                            let len = [0, 12, 13, 127, 128, 255, 256, 32768][i % 8];
                            let mut value = vec![b'x'; len];
                            if len >= 4 {
                                value[..2].copy_from_slice("é".as_bytes());
                                value[len - 2..].copy_from_slice("ß".as_bytes());
                            }
                            Some(value)
                        } else {
                            Some(vec![0xff, 0xc2])
                        }
                    })
                    .collect();
                let mut data = vec![0xFF; 3];
                let mut def = Vec::new();
                for value in &values {
                    def.extend([2, u8::from(value.is_some())]);
                    if let Some(value) = value {
                        frame(&mut data, value);
                    }
                }
                let expected: Vec<_> = values
                    .into_iter()
                    .zip(&keep)
                    .filter(|(_, keep)| **keep)
                    .map(|(value, _)| {
                        value.inspect(|value| assert!(std::str::from_utf8(value).is_ok()))
                    })
                    .collect();
                let (took, pos, values, mut batch) =
                    scan(&data, 3, &keep, nullable.then_some(def.as_slice()), true).unwrap();
                assert_eq!((took, pos), (count, data.len()));
                let (slots, validity) = batch.take();
                assert_eq!(slots, expected.len());
                assert_eq!(values, expected);
                for (i, value) in expected.iter().enumerate() {
                    assert_eq!(
                        validity.as_ref().is_none_or(|v| v.is_valid(i)),
                        value.is_some()
                    );
                }
            }
        }
    }

    #[test]
    fn plain_utf8_run_boundaries_do_not_heal_invalid_values() {
        for len in [127, 128, 255, 256, 32768] {
            let next = vec![b'x'; len];
            for (values, keep) in [
                (
                    [b"\xc2".as_slice(), next.as_slice(), b"ignored".as_slice()],
                    [true, true, false],
                ),
                (
                    [b"\xc2".as_slice(), b"\x80".as_slice(), next.as_slice()],
                    [true, false, true],
                ),
                (
                    [next.as_slice(), b"\xff".as_slice(), b"\x80".as_slice()],
                    [true, false, true],
                ),
            ] {
                assert!(
                    values
                        .iter()
                        .zip(keep)
                        .any(|(v, k)| k && std::str::from_utf8(v).is_err())
                );
                let mut data = Vec::new();
                for value in values {
                    frame(&mut data, value);
                }
                let err = scan(&data, 0, &keep, None, true).err().unwrap();
                assert_invalid_utf8(err);
                assert!(scan(&data, 0, &keep, None, false).is_ok());
            }
        }
    }

    #[test]
    fn plain_utf8_run_flushes_before_later_errors() {
        let keep = [true, true, false];
        for (suffix, message) in [
            (
                b"\x01\x00".as_slice(),
                "PLAIN byte array truncated in length prefix",
            ),
            (
                b"\x02\x00\x00\x00x".as_slice(),
                "PLAIN byte array value extends past end of page",
            ),
        ] {
            for value in [b"valid".as_slice(), b"\xff".as_slice()] {
                let mut data = Vec::new();
                frame(&mut data, value);
                data.extend_from_slice(suffix);
                let err = scan(&data, 0, &keep, None, true).err().unwrap();
                if std::str::from_utf8(value).is_ok() {
                    assert!(matches!(err, ParquetError::EOF(s) if s == message));
                } else {
                    assert_invalid_utf8(err);
                }
            }
        }
        let mut data = Vec::new();
        for _ in 0..64 {
            frame(&mut data, b"\xff");
        }
        let mut keep = vec![true; 66];
        keep[65] = false;
        let def = [2, 1].repeat(64); // the next word runs out of definition levels
        assert_invalid_utf8(scan(&data, 0, &keep, Some(&def), true).err().unwrap());

        let mut levels = LevelDecoder::rle(&[], 0).unwrap();
        let mut calls = 0;
        let err = select_plain_bytes(
            false,
            true,
            &mut levels,
            &data,
            &mut 0,
            &selection(&[true, true, false]).as_mask_slice().unwrap(),
            &mut BitBufferBuilder::new(64),
            &mut Batch::default(),
            |_| {
                calls += 1;
                if calls == 1 {
                    Ok(DictEmit::Continue)
                } else {
                    Err(ParquetError::General("emit failed".into()))
                }
            },
        )
        .err()
        .unwrap();
        assert_invalid_utf8(err);
    }

    #[test]
    fn plain_utf8_stop_validates_accepted_values_and_rewinds_nullable_input() {
        for first in [b"ok".as_slice(), b"\xff".as_slice()] {
            let mut data = Vec::new();
            frame(&mut data, first);
            let second = data.len();
            frame(&mut data, b"\xc2");
            frame(&mut data, b"last");
            // A selected null has no bytes; the null immediately after Stop
            // is unselected and checks the level position on resume.
            let def = [2, 1, 2, 0, 2, 1, 2, 0, 2, 1];
            let mut levels = LevelDecoder::rle(&def, 1).unwrap();
            let mut scratch = BitBufferBuilder::new(64);
            let mut pos = 0;
            let mut batch = Batch::default();
            let mut offsets = Offsets::<i32>::with_max_bytes(true, first.len());
            let result = select_plain_bytes(
                true,
                true,
                &mut levels,
                &data,
                &mut pos,
                &selection(&[true, true, true, false, true])
                    .as_mask_slice()
                    .unwrap(),
                &mut scratch,
                &mut batch,
                |value| match value {
                    None => offsets.push_null_slot().map(|()| DictEmit::Continue),
                    Some((_, bytes)) => {
                        offsets.push_strict_value(bytes, first.len(), Utf8Check::Run)
                    }
                },
            );
            if first == b"\xff" {
                assert_invalid_utf8(result.unwrap_err());
                continue;
            }
            assert_eq!(result.unwrap(), 2);
            assert_eq!(pos, second);
            let (n, validity) = batch.take();
            assert_eq!(n, 2);
            assert_eq!(validity.unwrap().iter().collect::<Vec<_>>(), [true, false]);
            let keep = selection(&[true, false, true]);
            let mask = keep.as_mask_slice().unwrap();
            let mut seen = Vec::new();
            let mut trial_pos = pos;
            let err = select_plain_bytes(
                true,
                true,
                &mut levels.clone(),
                &data,
                &mut trial_pos,
                &mask,
                &mut scratch,
                &mut Batch::default(),
                |value| {
                    seen.push(value.map(|(offset, slice)| (offset, slice.to_vec())));
                    Ok(DictEmit::Continue)
                },
            )
            .unwrap_err();
            assert_invalid_utf8(err);
            assert_eq!(seen, [Some((second + 4, b"\xc2".to_vec()))]);
            let mut resumed = Vec::new();
            let rows = select_plain_bytes(
                true,
                false,
                &mut levels,
                &data,
                &mut pos,
                &mask,
                &mut scratch,
                &mut batch,
                |value| {
                    resumed.push(value.map(|(_, slice)| slice.to_vec()));
                    Ok(DictEmit::Continue)
                },
            )
            .unwrap();
            assert_eq!((rows, pos), (3, data.len()));
            assert_eq!(resumed, [Some(b"\xc2".to_vec()), Some(b"last".to_vec())]);
        }
    }
}
