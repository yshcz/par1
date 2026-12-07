//! Offset-encoded byte-array decoder ([`Offsets`]) for `Utf8`, `Binary`,
//! `LargeUtf8`, and `LargeBinary`.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::column::{ColumnData, IrColumn, IrNulls, Offsets as IrOffsets, Values as Storage};
use par1_kernel::dict::gather::{OffsetDictionary, decode_dict_bytes};
use par1_kernel::plain::decode_bytes::decode_offsets;
use par1_kernel::rle::HybridDecoder;
use par1_kernel::spread::spread_offsets_in_place;
use par1_kernel::utf8::validate_run;

use super::super::page::PageBuffer;
use super::super::value::{
    ByteValues, DictEmit, DictionaryCtx, Indices, Lossy, PageCtx, SelectCtx, SelectPage, Slots,
    ValueDecoder, Values, ViewPackMode, indices, reserve, rest, select_dict_indices,
};
use super::plain_source::SliceSource;
use super::select::{select_delta_bytes, select_plain_bytes_from};
use super::utf8_run::invalid_utf8;
use super::{
    COPY_SLACK, MAX_BUILT_BYTES, MAX_GUESS_BYTES, Utf8Check, fit, page_supply, rows_taken,
    skip_values, takes_one,
};

pub(in super::super) trait ByteOffset: par1_ir::Offset {
    fn storage(offsets: Vec<Self>) -> IrOffsets;
}

impl ByteOffset for i32 {
    fn storage(offsets: Vec<Self>) -> IrOffsets {
        IrOffsets::I32(Storage::Owned(offsets))
    }
}

impl ByteOffset for i64 {
    fn storage(offsets: Vec<Self>) -> IrOffsets {
        IrOffsets::I64(Storage::Owned(offsets))
    }
}

/// Largest offset `O` can represent.
#[inline]
pub(super) fn max_offset<O: par1_ir::Offset>() -> usize {
    O::MAX_OFFSET
}

/// Byte arrays as offsets `O` into one values buffer. With `utf8`, every
/// value is checked to be UTF-8, once, by the kernel that reads it from the
/// page.
pub(in super::super) struct Offsets<O: ByteOffset> {
    /// Starts with 0, and ends with `values.len()`.
    pub(super) offsets: Vec<O>,
    pub(super) values: Vec<u8>,
    utf8: bool,
    /// The most bytes of values in a batch, besides the limit of `O`.
    pub(super) max_bytes: usize,
}

impl<O: ByteOffset> Offsets<O> {
    pub(in super::super) fn new(utf8: bool) -> Self {
        Self::with_max_bytes(utf8, usize::MAX)
    }

    /// The family whose batches hold at most `max_bytes` bytes of values
    /// (and at least one value).
    pub(in super::super) fn with_max_bytes(utf8: bool, max_bytes: usize) -> Self {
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
    pub(super) fn spread(
        &mut self,
        start: usize,
        slots: &Slots<'_>,
        taken: usize,
    ) -> Result<usize> {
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
    pub(super) fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<OffsetDictionary<i32>> {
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
    pub(super) fn push_strict_value(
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

impl<O: ByteOffset> ValueDecoder for Offsets<O> {
    type Dict = OffsetDictionary<i32>;
    type Encoded<'a> = Indices<'a, OffsetDictionary<i32>>;
    type Other<'a> = ByteValues<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictionaryCtx<'_>,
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

    fn finish_ir(&mut self, len: usize, nulls: Option<IrNulls>) -> Result<IrColumn> {
        let offsets = fit(std::mem::replace(&mut self.offsets, vec![O::ZERO]));
        let values = fit(std::mem::take(&mut self.values));
        debug_assert_eq!(offsets.len(), len + 1);
        let data = ColumnData::Binary {
            offsets: O::storage(offsets),
            values: Storage::Owned(values),
        };
        Ok(IrColumn::new(data, 0, len, nulls)?)
    }

    fn dictionary_indices_mut<'a, 'b>(
        values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        match values {
            Values::Encoded(Indices { indices, .. }) => Some(indices),
            _ => None,
        }
    }

    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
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
                pack_mode: ViewPackMode::Default,
            };
            let taken = self.dense(&mut values, &page, n)?;
            if taken < n {
                let _ = self.finish_ir(taken, None);
                return Ok(None);
            }
            Ok(Some((self.finish_ir(n, None)?, None)))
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
            Values::Plain { data, pos } => {
                let mut source = SliceSource::new(data);
                select_plain_bytes_from(
                    ctx.nullable,
                    utf8,
                    ctx.levels,
                    &mut source,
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
                )?
            }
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
