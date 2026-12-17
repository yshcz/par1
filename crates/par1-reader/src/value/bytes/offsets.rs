//! Offset-encoded byte-array decoder ([`Offsets`]) for `Utf8`, `Binary`,
//! `LargeUtf8`, and `LargeBinary`.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::buffer::{ColumnPool, IrBuf, RawBuf};
use par1_ir::offset::Offsets as IrOffsets;
use par1_ir::values::{BinaryValues, Utf8Values};
use par1_ir::{IrColumn, Validity};
use par1_kernel::dict::gather::{OffsetDictionary, decode_dict_bytes};
use par1_kernel::plain::decode_bytes::{Taken, decode_offsets, each};
use par1_kernel::spread::spread_offsets_in_place;
use par1_kernel::utf8::validate_run;

use super::select::{select_delta_values, select_plain_bytes_values};
use super::utf8_run::{invalid_utf8, replaced_len, utf8_replace_overflow, write_replaced};
use super::{
    COPY_SLACK, MAX_BUILT_BYTES, MAX_GUESS_BYTES, Utf8Check, Utf8Policy, ValueSnapshot, each_value,
    fit, page_supply, rows_taken, skip_values, takes_one,
};
use crate::page::PageBuffer;
use crate::selection::MaskSlice;
use crate::value::{
    BoundValues, ByteValues, ByteValuesState, DecodeCtl, DictCtl, DictEmit, Indices, IndicesState,
    Lossy, MaskedStep, PageCtl, Slots, ValueDecoder, ValueMask, Values, check_nulls_len,
    default_dictionary_column, finish_masked_slots, indices, reserve, rest, select_dict_values,
    skip_empty_masked,
};

pub(crate) trait ByteOffset: par1_ir::Offset + par1_ir::column::Scalar {
    fn into_utf8_column(leaf: Utf8Values<Self>, nulls: Option<Validity>) -> Result<IrColumn>;
    fn into_binary_column(leaf: BinaryValues<Self>, nulls: Option<Validity>) -> Result<IrColumn>;
}

impl ByteOffset for i32 {
    #[inline]
    fn into_utf8_column(leaf: Utf8Values<Self>, nulls: Option<Validity>) -> Result<IrColumn> {
        Ok(IrColumn::from_utf8(leaf, nulls)?)
    }

    #[inline]
    fn into_binary_column(leaf: BinaryValues<Self>, nulls: Option<Validity>) -> Result<IrColumn> {
        Ok(IrColumn::from_binary(leaf, nulls)?)
    }
}

impl ByteOffset for i64 {
    #[inline]
    fn into_utf8_column(leaf: Utf8Values<Self>, nulls: Option<Validity>) -> Result<IrColumn> {
        Ok(IrColumn::from_large_utf8(leaf, nulls)?)
    }

    #[inline]
    fn into_binary_column(leaf: BinaryValues<Self>, nulls: Option<Validity>) -> Result<IrColumn> {
        Ok(IrColumn::from_large_binary(leaf, nulls)?)
    }
}

/// Largest offset `O` can represent.
#[inline]
pub(super) fn max_offset<O: par1_ir::Offset>() -> usize {
    O::MAX_OFFSET
}

/// Appends `slice` (replacing maximal invalid UTF-8 subparts with `U+FFFD`
/// when invalid) into `offsets`/`values` if it fits within `limit` bytes.
#[cold]
fn push_replaced_offset<O: par1_ir::Offset>(
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
    slice: &[u8],
    limit: usize,
) -> Result<bool> {
    let valid = std::str::from_utf8(slice).is_ok();
    let len = if valid {
        slice.len()
    } else {
        replaced_len(slice)
    };
    if len > limit.saturating_sub(values.len()) {
        return Ok(false);
    }
    reserve(offsets, 1)?;
    if valid {
        reserve(values, len)?;
        values.extend_from_slice(slice);
    } else {
        write_replaced(slice, len, values)?;
    }
    offsets.push(<O as par1_ir::Offset>::usize_as(values.len()));
    Ok(true)
}

/// Byte arrays as offsets `O` into one values buffer under [`Utf8Policy`].
/// Under [`Utf8Policy::Replace`], dense, dictionary, and masked reads attempt
/// the strict SIMD UTF-8 path first and repair invalid sequences only on error.
pub(crate) struct Offsets<O: ByteOffset> {
    /// Starts with 0, and ends with `values.len()`.
    offsets: Vec<O>,
    values: Vec<u8>,
    utf8: Utf8Policy,
    /// The most bytes of values in a batch, besides the limit of `O`.
    max_bytes: usize,
    pooled: bool,
}

impl<O: ByteOffset> Offsets<O> {
    pub(crate) fn new(utf8: Utf8Policy) -> Self {
        Self::with_max_bytes(utf8, usize::MAX)
    }

    /// The family whose batches hold at most `max_bytes` bytes of values
    /// (and at least one value).
    pub(crate) fn with_max_bytes(utf8: Utf8Policy, max_bytes: usize) -> Self {
        Self {
            offsets: vec![O::ZERO],
            values: Vec::new(),
            utf8,
            max_bytes,
            pooled: false,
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
        let check = self.utf8.is_utf8();
        match values {
            Values::Plain { data, pos } => {
                let taken = decode_offsets(
                    rest(data, *pos),
                    n,
                    check,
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
                d.decode_offsets(n, check, room, &mut self.offsets, &mut self.values)
            }
            Values::Other(ByteValues::Bytes(d)) => {
                let room = room.min(self.built_room());
                d.decode_offsets(n, check, room, &mut self.offsets, &mut self.values)
            }
        }
    }

    fn dense_strict(
        &mut self,
        values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        let room = self.max_bytes.saturating_sub(self.values.len());
        // The bytes of a PLAIN page are there: reserve for those of the
        // batch at once. Dictionary indices do not tell the bytes they
        // select, which grow the buffer as they come.
        if let Values::Plain { data, pos } = values {
            let supply = page_supply(rest(data, *pos).len(), n, page.rows_left());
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

    #[cold]
    #[inline(never)]
    fn replace_dense(
        &mut self,
        values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
        n: usize,
        error: ParquetError,
    ) -> Result<usize> {
        let slots = self.offsets.len() - 1;
        let max_off = max_offset::<O>();
        let limit = self.max_bytes.min(MAX_BUILT_BYTES).min(max_off);
        let Some(taken) = each_value(values, n, |_, v| {
            push_replaced_offset(&mut self.offsets, &mut self.values, v, limit)
        }) else {
            // Dictionary values were already replaced when loaded.
            return Err(error);
        };
        let taken = taken?;
        if !takes_one(taken, n, slots) {
            return Ok(taken);
        }
        let mut len = 0;
        let one = each_value(values, 1, |_, v| {
            len = replaced_len(v);
            push_replaced_offset(&mut self.offsets, &mut self.values, v, max_off)
        });
        match one {
            Some(Ok(0)) => Err(utf8_replace_overflow(len, "offsets of the array")),
            Some(r) => r,
            None => Err(error),
        }
    }

    #[cold]
    #[inline(never)]
    fn dictionary_replace(page: &PageBuffer, n: usize) -> Result<OffsetDictionary<i32>> {
        let (mut offsets, mut values) = (vec![0i32], Vec::new());
        let Taken { values: taken, .. } = each(page.as_slice(), n, |_, v| {
            push_replaced_offset(&mut offsets, &mut values, v, i32::MAX as usize)
        })?;
        if taken < n {
            return Err(ParquetError::general_fmt(format_args!(
                "dictionary of {n} values overflows 32-bit offsets once invalid UTF-8 is replaced"
            )));
        }
        OffsetDictionary::try_new(offsets, bytes::Bytes::from(values))
    }

    /// The dictionary of the `n` PLAIN values of `page`.
    fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<OffsetDictionary<i32>> {
        let (mut offsets, mut values) = (Vec::new(), Vec::new());
        let strict = decode_offsets::<i32>(
            page.as_slice(),
            n,
            self.utf8.is_utf8(),
            usize::MAX,
            &mut offsets,
            &mut values,
        )
        .and_then(|taken| {
            if taken.values < n {
                return Err(ParquetError::general_fmt(format_args!(
                    "dictionary of {n} values overflows 32-bit offsets"
                )));
            }
            if offsets.is_empty() {
                offsets.push(0);
            }
            OffsetDictionary::try_new(offsets, bytes::Bytes::from(values))
        });
        match strict {
            Ok(dict) => Ok(dict),
            Err(_) if self.utf8.is_replace() => Self::dictionary_replace(page, n),
            Err(err) => Err(err),
        }
    }

    fn decode_masked_strict(
        &mut self,
        values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
        vals: &MaskSlice<'_>,
        scratch_keys: &mut Vec<u32>,
    ) -> Result<usize> {
        let utf8 = self.utf8.is_utf8();
        let max_off = max_offset::<O>();
        let plain_limit = self.max_bytes.min(max_off);
        let built_limit = self.max_bytes.min(MAX_BUILT_BYTES).min(max_off);
        match values {
            Values::Plain { data, pos } => {
                select_plain_bytes_values(utf8, data, pos, vals, |_, slice| {
                    self.push_strict_value(slice, plain_limit, Utf8Check::run(utf8))
                })
            }
            Values::Encoded(Indices { indices, dict }) => {
                let dict_offsets = dict.offsets();
                let dict_bytes = dict.values();
                select_dict_values::<true>(vals, indices, dict.len(), scratch_keys, |k| {
                    let k = k as usize;
                    let s = dict_offsets[k] as usize;
                    let e = dict_offsets[k + 1] as usize;
                    // Dictionary values were validated (or replaced) when loaded.
                    self.push_strict_value(&dict_bytes[s..e], built_limit, Utf8Check::None)
                })
            }
            Values::Other(d) => {
                let limit = match d {
                    ByteValues::Length(_) => plain_limit,
                    ByteValues::Bytes(_) => built_limit,
                };
                select_delta_values(d, vals, |_, slice| {
                    self.push_strict_value(slice, limit, Utf8Check::immediate(utf8))
                })
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn replace_masked(
        &mut self,
        values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
        vals: &MaskSlice<'_>,
    ) -> Result<usize> {
        let max_off = max_offset::<O>();
        let limit = self.max_bytes.min(MAX_BUILT_BYTES).min(max_off);
        let mut push = |slice: &[u8]| -> Result<DictEmit> {
            let cap = if self.offsets.len() == 1 {
                max_off
            } else {
                limit
            };
            if push_replaced_offset(&mut self.offsets, &mut self.values, slice, cap)? {
                Ok(DictEmit::Continue)
            } else if self.offsets.len() > 1 {
                Ok(DictEmit::Stop)
            } else {
                Err(utf8_replace_overflow(
                    replaced_len(slice),
                    "offsets of the array",
                ))
            }
        };
        match values {
            Values::Plain { data, pos } => {
                select_plain_bytes_values(false, data, pos, vals, |_, slice| push(slice))
            }
            Values::Other(d) => select_delta_values(d, vals, |_, slice| push(slice)),
            Values::Encoded(_) => unreachable!(),
        }
    }

    /// Appends one null slot to `self.offsets`.
    #[cfg(test)]
    #[inline]
    pub(super) fn push_null_slot(&mut self) -> Result<()> {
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
                return Err(ParquetError::general_fmt(format_args!(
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

    #[cfg(test)]
    pub(super) fn test_push_strict_value(
        &mut self,
        slice: &[u8],
        limit: usize,
        check_utf8: Utf8Check,
    ) -> Result<DictEmit> {
        self.push_strict_value(slice, limit, check_utf8)
    }
}

impl<O: ByteOffset> ValueDecoder for Offsets<O> {
    type Dict = OffsetDictionary<i32>;
    type Encoded = IndicesState<OffsetDictionary<i32>>;
    type Other = ByteValuesState;

    fn encoded(
        &self,
        encoding: Encoding,
        section: &[u8],
        dictionary: DictCtl<'_>,
    ) -> Option<Result<Self::Encoded>> {
        indices(encoding, section, dictionary, |page, n| {
            self.dictionary(page, n)
        })
    }

    fn other(&self, encoding: Encoding, section: &[u8]) -> Option<Result<ByteValuesState>> {
        ByteValuesState::new(encoding, section)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        reserve(&mut self.offsets, rows)
    }

    fn dense(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        let (saved_offsets, saved_values) = (self.offsets.len(), self.values.len());
        match self.dense_strict(values, page, n) {
            Ok(taken) => Ok(taken),
            Err(err) => {
                self.offsets.truncate(saved_offsets);
                self.values.truncate(saved_values);
                if self.utf8.is_replace() {
                    self.replace_dense(values, n, err)
                } else {
                    Err(err)
                }
            }
        }
    }

    fn spaced(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        // The offsets end with the start of the next value
        let start = self.offsets.len() - 1;
        let taken = self.dense(values, page, slots.valid())?;
        self.spread(start, slots, taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.offsets, n)?;
        let last = self.offsets.last().copied().unwrap_or(O::ZERO);
        self.offsets.resize(self.offsets.len() + n, last);
        Ok(())
    }

    fn skip(&mut self, values: &mut BoundValues<'_, Self>, n: usize) -> Result<()> {
        skip_values(values, n)
    }

    fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.pooled = true;
        if self.offsets.len() == 1 {
            let mut vec = pool.take_primary::<O>();
            if vec.capacity() > 0 {
                vec.push(O::ZERO);
                self.offsets = vec;
            }
        }
        if self.values.is_empty() && self.values.capacity() == 0 {
            let values = pool.take_data();
            if values.capacity() > 0 {
                self.values = values;
            }
        }
    }

    fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.pooled = false;
        if self.offsets.len() == 1 && self.offsets.capacity() > 4 {
            let _ = pool.put_primary(std::mem::replace(&mut self.offsets, vec![O::ZERO]));
        }
        if self.values.is_empty() {
            let _ = pool.put_data(std::mem::take(&mut self.values));
        }
    }

    fn finish_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        let pooled = std::mem::replace(&mut self.pooled, false);
        let raw_offsets = std::mem::replace(&mut self.offsets, vec![O::ZERO]);
        let raw_values = std::mem::take(&mut self.values);
        let offsets = if pooled {
            raw_offsets
        } else {
            fit(raw_offsets)
        };
        let values = if pooled { raw_values } else { fit(raw_values) };
        let len = offsets
            .len()
            .checked_sub(1)
            .expect("offsets seeded with zero");
        check_nulls_len(len, nulls.as_ref())?;
        let values = RawBuf::from_vec(values);
        let offsets = IrOffsets::try_new(IrBuf::from_vec(offsets), 0, len)?;
        if self.utf8.is_utf8() {
            if offsets.as_slice()[len].as_usize() > values.len() {
                return Err(ParquetError::general("invalid byte offsets"));
            }
            // SAFETY: [invariant] `offsets` was verified non-negative,
            // monotonic, `len + 1` elements long, and bounded by
            // `values.len()`, and the decoder validated every UTF-8 slice and
            // character boundary as bytes were appended.
            #[expect(
                unsafe_code,
                reason = "avoids re-validating already verified UTF-8 byte offsets"
            )]
            let leaf = unsafe { Utf8Values::new_unchecked(offsets, values) };
            O::into_utf8_column(leaf, nulls)
        } else {
            O::into_binary_column(BinaryValues::try_new(offsets, values)?, nulls)
        }
    }

    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        let saved = self.max_bytes;
        self.max_bytes = usize::MAX;
        let res = default_dictionary_column(self, body, n);
        self.max_bytes = saved;
        res
    }

    fn can_select_masked(&self, _values: &BoundValues<'_, Self>, _sel: &MaskSlice<'_>) -> bool {
        true
    }

    fn decode_masked(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        mask: &ValueMask<'_>,
        ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        if mask.vals.selected() == 0 {
            return skip_empty_masked(self, values, mask, ctl);
        }
        reserve(&mut self.offsets, mask.out_slots())?;
        let start = self.offsets.len() - 1;
        let vals = &mask.vals;
        let (saved_offsets, saved_values) = (self.offsets.len(), self.values.len());
        let taken = if self.utf8.is_replace() && !matches!(values, Values::Encoded(_)) {
            let snap = ValueSnapshot::capture(values);
            match self.decode_masked_strict(values, vals, ctl.scratch_keys) {
                Ok(taken) => taken,
                Err(_) => {
                    self.offsets.truncate(saved_offsets);
                    self.values.truncate(saved_values);
                    snap.restore(values);
                    self.replace_masked(values, vals)?
                }
            }
        } else {
            match self.decode_masked_strict(values, vals, ctl.scratch_keys) {
                Ok(taken) => taken,
                Err(err) => {
                    self.offsets.truncate(saved_offsets);
                    self.values.truncate(saved_values);
                    return Err(err);
                }
            }
        };
        finish_masked_slots(mask, ctl, taken, |slots, t| self.spread(start, slots, t))
    }
}
