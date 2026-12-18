//! Offset-encoded byte-array decoder ([`Offsets`]) for `Utf8`, `Binary`,
//! `LargeUtf8`, and `LargeBinary`.
//!
//! [`Offsets`] sits above [`OffsetSink`], handling dictionary construction,
//! `Utf8Policy::Replace` fallback, pool handoff, and `ValueDecoder`
//! orchestration.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::buffer::ColumnPool;
use par1_ir::values::{BinaryValues, Utf8Values};
use par1_ir::{IrColumn, Validity};
use par1_kernel::byte_sink::{OffsetDictionary, OffsetLeaf, OffsetSink};
use par1_kernel::dict::gather::decode_dict_bytes_into;
use par1_kernel::plain::decode_bytes::{Taken, decode_offsets_into, each};

use super::select::{select_delta_values, select_plain_bytes_values};
use super::utf8_replace::{replaced_len, utf8_replace_overflow};
use super::{
    COPY_SLACK, MAX_BUILT_BYTES, MAX_GUESS_BYTES, Utf8Policy, each_value, page_supply, rows_taken,
    skip_values, takes_one, try_with_checkpoint,
};
use crate::page::PageBuffer;
use crate::selection::MaskSlice;
use crate::value::{
    BoundValues, ByteValues, ByteValuesState, DecodeCtl, DictCtl, DictEmit, Indices, IndicesState,
    Lossy, MaskedStep, PageCtl, Slots, ValueDecoder, ValueMask, Values, check_nulls_len,
    default_dictionary_column, finish_masked_slots, indices, rest, select_dict_values,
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
/// when invalid) into `buf` if it fits within `limit` bytes.
#[cold]
fn push_replaced_offset<O: par1_ir::Offset>(
    buf: &mut OffsetSink<O>,
    slice: &[u8],
    limit: usize,
) -> Result<bool> {
    if let Ok(valid) = std::str::from_utf8(slice) {
        return buf.push_str(valid, limit);
    }
    let len = replaced_len(slice);
    let cap = limit.min(O::MAX_OFFSET);
    if len > cap.saturating_sub(buf.values_len()) {
        return Ok(false);
    }
    let mut repaired = String::new();
    repaired.try_reserve(len).map_err(|e| {
        ParquetError::general_fmt(format_args!("cannot allocate {len} bytes of UTF-8: {e}"))
    })?;
    for chunk in slice.utf8_chunks() {
        repaired.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            repaired.push('\u{FFFD}');
        }
    }
    buf.push_str(&repaired, limit)
}

/// Byte arrays as offsets `O` into one values buffer under [`Utf8Policy`].
/// Under [`Utf8Policy::Replace`], dense, dictionary, and masked reads attempt
/// the strict SIMD UTF-8 path first and repair invalid sequences only on error.
pub(crate) struct Offsets<O: ByteOffset> {
    buf: OffsetSink<O>,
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
            buf: OffsetSink::new(utf8.is_utf8()),
            utf8,
            max_bytes,
            pooled: false,
        }
    }

    /// Spreads the `taken` values a [`ValueDecoder::spaced`] call appended after
    /// the offsets of `start` slots to the slots of `slots` they fill, and
    /// returns how many those are.
    fn spread(&mut self, start: usize, slots: &Slots<'_>, taken: usize) -> Result<usize> {
        let rows = rows_taken(slots, taken);
        self.buf.spread_in_place(start, &slots.validity(rows)?)?;
        Ok(rows)
    }

    #[cold]
    #[inline(never)]
    fn replace_dense(
        &mut self,
        values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
        n: usize,
        error: ParquetError,
    ) -> Result<usize> {
        let slots = self.buf.len();
        let max_off = max_offset::<O>();
        let limit = self.max_bytes.min(MAX_BUILT_BYTES).min(max_off);
        let Some(taken) = each_value(values, n, |_, v| {
            push_replaced_offset(&mut self.buf, v, limit)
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
            push_replaced_offset(&mut self.buf, v, max_off)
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
        let mut buf = OffsetSink::<i32>::new(true);
        let Taken { values: taken, .. } = each(page.as_slice(), n, |_, v| {
            push_replaced_offset(&mut buf, v, i32::MAX as usize)
        })?;
        if taken < n {
            return Err(ParquetError::general_fmt(format_args!(
                "dictionary of {n} values overflows 32-bit offsets once invalid UTF-8 is replaced"
            )));
        }
        buf.into_dictionary()
    }

    /// The dictionary of the `n` PLAIN values of `page`.
    fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<OffsetDictionary<i32>> {
        match OffsetDictionary::from_plain(page.as_slice(), n, self.utf8.is_utf8()) {
            Ok(dict) => Ok(dict),
            Err(_) if self.utf8.is_replace() => Self::dictionary_replace(page, n),
            Err(err) => Err(err),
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
            let cap = if self.buf.is_empty() { max_off } else { limit };
            if push_replaced_offset(&mut self.buf, slice, cap)? {
                Ok(DictEmit::Continue)
            } else if !self.buf.is_empty() {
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

    #[cfg(test)]
    pub(super) fn with_staged<R>(
        &mut self,
        f: impl FnOnce(&mut par1_kernel::byte_sink::OffsetBatch<'_, O>) -> Result<R>,
    ) -> Result<R> {
        self.buf.with_batch(0, usize::MAX, f)
    }
}

impl<O: ByteOffset> ValueDecoder for Offsets<O> {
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
        self.buf.reserve_offsets(rows)
    }

    fn dense(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        let max_bytes = self.max_bytes;
        let strict = self
            .buf
            .try_transaction(|buf| dense_strict_buf(buf, max_bytes, values, page, n));
        match strict {
            Ok(taken) => Ok(taken),
            Err(err) if self.utf8.is_replace() => self.replace_dense(values, n, err),
            Err(err) => Err(err),
        }
    }

    fn spaced(
        &mut self,
        values: &mut BoundValues<'_, Self>,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        // The offsets end with the start of the next value.
        let start = self.buf.len();
        let taken = self.dense(values, page, slots.valid())?;
        self.spread(start, slots, taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.buf.push_nulls(n)
    }

    fn skip(&mut self, values: &mut BoundValues<'_, Self>, n: usize) -> Result<()> {
        skip_values(values, n)
    }

    fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.pooled = true;
        let offsets = self.buf.is_empty().then(|| pool.take_primary::<O>());
        let values = self.buf.needs_values_pool().then(|| pool.take_data());
        self.buf.adopt_pool(offsets, values);
    }

    fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.pooled = false;
        let (offsets, values) = self.buf.take_empty_pool();
        if let Some(offsets) = offsets {
            let _ = pool.put_primary(offsets);
        }
        if let Some(values) = values {
            let _ = pool.put_data(values);
        }
    }

    fn finish_ir(&mut self, nulls: Option<Validity>) -> Result<IrColumn> {
        let pooled = std::mem::replace(&mut self.pooled, false);
        let leaf = self.buf.finish(!pooled)?;
        check_nulls_len(leaf.len(), nulls.as_ref())?;
        match leaf {
            OffsetLeaf::Utf8(leaf) => O::into_utf8_column(leaf, nulls),
            OffsetLeaf::Binary(leaf) => O::into_binary_column(leaf, nulls),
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
        self.buf.reserve_offsets(mask.out_slots())?;
        let start = self.buf.len();
        let vals = &mask.vals;
        let max_bytes = self.max_bytes;
        let taken = if self.utf8.is_replace() && !matches!(values, Values::Encoded(_)) {
            let attempt = try_with_checkpoint(values, |values| {
                self.buf.try_transaction(|buf| {
                    decode_masked_strict_buf(buf, max_bytes, values, vals, ctl.scratch_keys)
                })
            });
            match attempt {
                Ok(taken) => taken,
                Err(_) => self.replace_masked(values, vals)?,
            }
        } else {
            self.buf.try_transaction(|buf| {
                decode_masked_strict_buf(buf, max_bytes, values, vals, ctl.scratch_keys)
            })?
        };
        finish_masked_slots(mask, ctl, taken, |slots, t| self.spread(start, slots, t))
    }
}

fn append_buf<O: ByteOffset>(
    buf: &mut OffsetSink<O>,
    values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
    n: usize,
    room: usize,
) -> Result<usize> {
    let built_room = MAX_BUILT_BYTES.saturating_sub(buf.values_len());
    match values {
        Values::Plain { data, pos } => {
            let taken = decode_offsets_into(rest(data, *pos), n, room, buf)?;
            *pos += taken.bytes;
            Ok(taken.values)
        }
        Values::Encoded(Indices { indices, dict }) => {
            let room = room.min(built_room);
            decode_dict_bytes_into(indices, dict, n, room, buf)
        }
        Values::Other(ByteValues::Length(d)) => d.decode_offsets_into(n, room, buf),
        Values::Other(ByteValues::Bytes(d)) => {
            let room = room.min(built_room);
            d.decode_offsets_into(n, room, buf)
        }
    }
}

fn dense_strict_buf<O: ByteOffset>(
    buf: &mut OffsetSink<O>,
    max_bytes: usize,
    values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
    page: &PageCtl<'_>,
    n: usize,
) -> Result<usize> {
    let room = max_bytes.saturating_sub(buf.values_len());
    let built_room = MAX_BUILT_BYTES.saturating_sub(buf.values_len());
    if let Values::Plain { data, pos } = values {
        let supply = page_supply(rest(data, *pos).len(), n, page.rows_left());
        buf.reserve_values(supply.min(room).saturating_add(COPY_SLACK))?;
    }
    if let Values::Encoded(Indices { dict, .. }) = values {
        let mean = dict.values().len().div_ceil(dict.len().max(1));
        let guess = mean
            .saturating_mul(n)
            .min(room)
            .min(built_room)
            .min(MAX_GUESS_BYTES);
        buf.reserve_values(guess.saturating_add(COPY_SLACK))?;
    }
    let taken = append_buf(buf, values, n, room)?;
    if takes_one(taken, n, buf.len()) {
        return append_buf(buf, values, 1, usize::MAX);
    }
    Ok(taken)
}

#[inline(always)]
fn emit_from_bool(pushed: bool) -> DictEmit {
    if pushed {
        DictEmit::Continue
    } else {
        DictEmit::Stop
    }
}

fn decode_masked_strict_buf<O: ByteOffset>(
    buf: &mut OffsetSink<O>,
    max_bytes: usize,
    values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
    vals: &MaskSlice<'_>,
    scratch_keys: &mut Vec<u32>,
) -> Result<usize> {
    let max_off = max_offset::<O>();
    let plain_limit = max_bytes.min(max_off);
    let built_limit = max_bytes.min(MAX_BUILT_BYTES).min(max_off);
    match values {
        Values::Plain { data, pos } => buf.with_batch(0, usize::MAX, |sink| {
            select_plain_bytes_values(false, data, pos, vals, |_, slice| {
                sink.push_limited(slice, plain_limit).map(emit_from_bool)
            })
        }),
        Values::Encoded(Indices { indices, dict }) => {
            let mut writer = buf.dict_sink(dict);
            select_dict_values::<true>(vals, indices, dict.len(), scratch_keys, |k| {
                writer.push(k, built_limit).map(emit_from_bool)
            })
        }
        Values::Other(d) => {
            let limit = match d {
                ByteValues::Length(_) => plain_limit,
                ByteValues::Bytes(_) => built_limit,
            };
            select_delta_values(d, vals, |_, slice| {
                buf.push_slice(slice, limit).map(emit_from_bool)
            })
        }
    }
}
