//! Strings read with invalid UTF-8 replaced (`Utf8Mode::Replace`): the
//! families [`LossyOffsets`] and [`LossyViews`], around the string forms of
//! [`Offsets`] and [`Views`].
//!
//! Every maximal invalid sequence of a value becomes U+FFFD, as
//! `String::from_utf8_lossy` does. Valid values cost what they cost in
//! strict mode: a call is decoded by the strict family first, and only a
//! call that fails takes the slow path, which reads its values again from
//! where the call started (the kernels leave a decoder as it was on an
//! error) and writes each, replaced if it is invalid, straight to where it
//! stays. A `DELTA_BYTE_ARRAY` value is the bytes of its prefix and suffix
//! as stored, replaced as a whole: the prefix is taken from the stored value
//! before it, never from its replacement.
//!
//! Replacement makes values longer (a byte of an invalid sequence of one
//! byte takes the three of U+FFFD), so the slow path bounds the bytes of the
//! values of a batch after replacement: at most those of the strict family
//! (its byte budget, at most 2 GiB, and its offsets) for offsets, and the
//! budget of built values for views, to which a replaced value of more than
//! 12 bytes is copied. A flat batch ends early where the next value would
//! pass it, as in strict mode; a batch takes at least one value, and one
//! that passes the offsets alone is an error. Every buffer grows by a size
//! known before it is reserved.

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::buffer::IrBuf;
use par1_ir::{IrColumn, Validity};
use par1_kernel::dict::gather::{OffsetDictionary, ViewDictionary};
use par1_kernel::plain::decode_bytes::{Taken, each, view_of};
use par1_kernel::rle::HybridDecoder;

use super::{
    ByteOffset, MAX_BUILT_BYTES, Offsets, Views, max_offset, select_delta_bytes,
    select_plain_bytes, takes_one,
};
use crate::page::PageBuffer;
use crate::value::dict_filter::DictSelectCtl;
use crate::value::{
    BufMode, ByteValues, DictCtl, DictEmit, Indices, Lossy, MaskedStep, PageCtl, SelectCtl, Slots,
    ValueDecoder, Values, indices, reserve, rest,
};

#[cold]
fn overflow(bytes: usize, of: &str) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "replacing invalid UTF-8 makes a value of {bytes} bytes, past the {of}"
    ))
}

/// The pieces of `value` with every maximal invalid sequence replaced by
/// U+FFFD, given in order to `put`.
fn replaced(value: &[u8], mut put: impl FnMut(&[u8])) {
    for chunk in value.utf8_chunks() {
        put(chunk.valid().as_bytes());
        if !chunk.invalid().is_empty() {
            put(char::REPLACEMENT_CHARACTER
                .encode_utf8(&mut [0; 4])
                .as_bytes());
        }
    }
}

/// The length of `value` replaced.
pub(super) fn replaced_len(value: &[u8]) -> usize {
    let mut len = 0;
    replaced(value, |piece| len += piece.len());
    len
}

/// Appends the `len` bytes of `value` replaced to `out`.
pub(super) fn write_replaced(value: &[u8], len: usize, out: &mut Vec<u8>) -> Result<()> {
    reserve(out, len)?;
    replaced(value, |piece| out.extend_from_slice(piece));
    Ok(())
}

/// Appends `value`, replaced, to the offsets and values of an array if its
/// values then end within `limit` bytes, at most the largest offset of `O`;
/// returns whether it did.
pub(super) fn push_replaced<O: par1_ir::Offset>(
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
    value: &[u8],
    limit: usize,
) -> Result<bool> {
    let len = replaced_len(value);
    if len > limit.saturating_sub(values.len()) {
        return Ok(false);
    }
    reserve(offsets, 1)?;
    write_replaced(value, len, values)?;
    // At most `limit`, which `O` holds
    offsets.push(<O as par1_ir::Offset>::usize_as(values.len()));
    Ok(true)
}

/// Calls `f` with each of the next values of `values`, `n` of them or
/// fewer, and for those of a page section (PLAIN, `DELTA_LENGTH_BYTE_ARRAY`)
/// the offset of its bytes in the section, until `f` returns `false`;
/// returns the number `f` took. `None` for dictionary indices.
fn each_value<D>(
    values: &mut Values<'_, Indices<'_, D>, ByteValues<'_>>,
    n: usize,
    mut f: impl FnMut(Option<usize>, &[u8]) -> Result<bool>,
) -> Option<Result<usize>> {
    Some(match values {
        Values::Plain { data, pos } => {
            let at = *pos;
            each(rest(data, at), n, |start, v| f(Some(at + start), v)).map(|t| {
                *pos += t.bytes;
                t.values
            })
        }
        Values::Other(ByteValues::Length(d)) => d.each(n, |at, v| f(Some(at), v)),
        Values::Other(ByteValues::Bytes(d)) => d.each(n, |v| f(None, v)),
        Values::Encoded(_) => return None,
    })
}

/// Strings as offsets `O` into one values buffer, with invalid UTF-8
/// replaced.
pub(crate) struct LossyOffsets<O: ByteOffset> {
    /// The string family, which reads a call of valid values.
    inner: Offsets<O>,
}

impl<O: ByteOffset> LossyOffsets<O> {
    pub(crate) fn new() -> Self {
        Self::with_max_bytes(usize::MAX)
    }

    /// The family whose batches hold at most `max_bytes` bytes of values,
    /// replaced (and at least one value).
    pub(crate) fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Offsets::with_max_bytes(true, max_bytes),
        }
    }

    /// Appends the next of the `n` values of `values`, each replaced if it
    /// is invalid, as many as fit; for a call that the string family failed
    /// on, with `error`.
    #[cold]
    #[inline(never)]
    fn replace(
        &mut self,
        values: &mut Values<'_, Indices<'_, OffsetDictionary<i32>>, ByteValues<'_>>,
        n: usize,
        error: ParquetError,
    ) -> Result<usize> {
        let Offsets {
            offsets,
            values: bytes,
            max_bytes,
            ..
        } = &mut self.inner;
        let slots = offsets.len() - 1;
        let limit = (*max_bytes)
            .min(MAX_BUILT_BYTES)
            .min(<O as par1_ir::Offset>::MAX_OFFSET);
        let Some(taken) = each_value(values, n, |_, v| push_replaced(offsets, bytes, v, limit))
        else {
            // The values of the dictionary were replaced already
            return Err(error);
        };
        let taken = taken?;
        if !takes_one(taken, n, slots) {
            return Ok(taken);
        }
        let mut len = 0;
        let one = each_value(values, 1, |_, v| {
            len = replaced_len(v);
            push_replaced(offsets, bytes, v, <O as par1_ir::Offset>::MAX_OFFSET)
        });
        match one {
            Some(Ok(0)) => Err(overflow(len, "offsets of the array")),
            Some(r) => r,
            None => Err(error),
        }
    }

    /// The dictionary of the `n` PLAIN values of `page`, replaced.
    fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<OffsetDictionary<i32>> {
        if let Ok(dict) = self.inner.dictionary(page, n) {
            return Ok(dict);
        }
        let (mut offsets, mut values) = (vec![0i32], Vec::new());
        let Taken { values: taken, .. } = each(page.as_slice(), n, |_, v| {
            push_replaced(&mut offsets, &mut values, v, i32::MAX as usize)
        })?;
        if taken < n {
            return Err(ParquetError::general_fmt(format_args!(
                "dictionary of {n} values overflows 32-bit offsets once invalid UTF-8 is replaced"
            )));
        }
        OffsetDictionary::try_new(offsets, bytes::Bytes::from(values))
    }
}

impl<O: ByteOffset> ValueDecoder for LossyOffsets<O> {
    type Dict = OffsetDictionary<i32>;
    type Encoded<'a> = Indices<'a, OffsetDictionary<i32>>;
    type Other<'a> = ByteValues<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictCtl<'_>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        indices(encoding, section, dictionary, |page, n| {
            self.dictionary(page, n)
        })
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<ByteValues<'a>>> {
        self.inner.other(encoding, section)
    }

    fn max_rows(&self) -> usize {
        self.inner.max_rows()
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.inner.reserve(rows)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        match self.inner.dense(values, page, n) {
            Ok(taken) => Ok(taken),
            Err(e) => self.replace(values, n, e),
        }
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let start = self.inner.offsets.len() - 1;
        let taken = self.dense(values, page, slots.valid)?;
        self.inner.spread(start, slots, taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.inner.nulls(n)
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        self.inner.skip(values, n)
    }

    fn finish_ir(&mut self, len: usize, nulls: Option<Validity>) -> Result<IrColumn> {
        self.inner.finish_ir(len, nulls)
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
        let saved = self.inner.max_bytes;
        self.inner.max_bytes = usize::MAX;
        let res = (|| {
            let mut values = Values::Plain {
                data: body.as_slice(),
                pos: 0,
            };
            let page = PageCtl {
                buffer: body,
                values_start: 0,
                id: u64::MAX,
                rows_left: n,
                buf_mode: BufMode::Auto,
            };
            let taken = self.dense(&mut values, &page, n)?;
            if taken < n {
                let _ = self.finish_ir(taken, None);
                return Ok(None);
            }
            Ok(Some((self.finish_ir(n, None)?, None)))
        })();
        self.inner.max_bytes = saved;
        res
    }

    fn select_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        if matches!(values, Values::Encoded(_)) {
            return self.inner.select_page(values, ctx);
        }

        let max_off = max_offset::<O>();
        let limit = self.inner.max_bytes.min(MAX_BUILT_BYTES).min(max_off);
        reserve(&mut self.inner.offsets, ctx.sel.selected())?;

        let push_val = |inner: &mut Offsets<O>, slice: &[u8]| -> Result<DictEmit> {
            let valid = std::str::from_utf8(slice).is_ok();
            let len = if valid {
                slice.len()
            } else {
                replaced_len(slice)
            };
            if len > limit.saturating_sub(inner.values.len()) {
                if inner.offsets.len() > 1 {
                    return Ok(DictEmit::Stop);
                }
                if len > max_off.saturating_sub(inner.values.len()) {
                    return Err(overflow(len, "offsets of the array"));
                }
            }
            reserve(&mut inner.offsets, 1)?;
            if valid {
                reserve(&mut inner.values, len)?;
                inner.values.extend_from_slice(slice);
            } else {
                write_replaced(slice, len, &mut inner.values)?;
            }
            inner
                .offsets
                .push(<O as par1_ir::Offset>::usize_as(inner.values.len()));
            Ok(DictEmit::Continue)
        };

        let consumed_rows = match values {
            Values::Plain { data, pos } => select_plain_bytes(
                ctx.nullable,
                false,
                ctx.levels,
                data,
                pos,
                ctx.sel,
                ctx.scratch,
                ctx.batch,
                |row| match row {
                    None => {
                        self.inner.push_null_slot()?;
                        Ok(DictEmit::Continue)
                    }
                    Some((_, slice)) => push_val(&mut self.inner, slice),
                },
            )?,
            Values::Other(d) => select_delta_bytes(
                ctx.nullable,
                ctx.levels,
                d,
                ctx.sel,
                ctx.scratch,
                ctx.batch,
                |row| match row {
                    None => {
                        self.inner.push_null_slot()?;
                        Ok(DictEmit::Continue)
                    }
                    Some((_, slice)) => push_val(&mut self.inner, slice),
                },
            )?,
            Values::Encoded(_) => unreachable!(),
        };
        Ok(MaskedStep::Done(consumed_rows))
    }

    fn prepare_pool(&mut self, pool: &mut par1_ir::buffer::BufPool, base_slot: usize) {
        self.inner.prepare_pool(pool, base_slot);
    }

    fn release_pool(&mut self, pool: &mut par1_ir::buffer::BufPool, base_slot: usize) {
        self.inner.release_pool(pool, base_slot);
    }
}

/// The view of `value`, of at most 12 bytes, replaced to at most 12 bytes.
fn inline_replaced(value: &[u8]) -> u128 {
    let (mut b, mut len) = ([0u8; 12], 0);
    replaced(value, |piece| {
        b[len..len + piece.len()].copy_from_slice(piece);
        len += piece.len();
    });
    view_of(&b[..len], 0, 0)
}

/// Strings as views (`Utf8View`), with invalid UTF-8 replaced.
pub(crate) struct LossyViews {
    /// The string family, which reads a call of valid values.
    inner: Views,
}

impl LossyViews {
    pub(crate) fn new() -> Self {
        Self::with_max_built(MAX_BUILT_BYTES)
    }

    /// The family whose batches hold at most `max_built` bytes of built
    /// values, replaced ones included (and at least one value).
    pub(crate) fn with_max_built(max_built: usize) -> Self {
        Self {
            inner: Views::with_max_built(true, max_built),
        }
    }

    /// Appends the views of the next of the `n` values of `values` of
    /// `page`, each replaced if it is invalid, as many as fit; for a call
    /// that the string family failed on, with `error`.
    ///
    /// A valid value of more than 12 bytes of a page section points into the
    /// page, as in strict mode; one of a `DELTA_BYTE_ARRAY` page and a
    /// replaced one are copied to the built values.
    #[cold]
    #[inline(never)]
    fn replace(
        &mut self,
        values: &mut Values<'_, Indices<'_, ViewDictionary>, ByteValues<'_>>,
        page: &PageCtl<'_>,
        n: usize,
        error: ParquetError,
    ) -> Result<usize> {
        let slots = self.inner.views.len();
        let room = self.inner.max_built;
        let taken = self.replace_values(values, page, n, room);
        let Some(taken) = taken else {
            // The values of the dictionary were replaced already
            return Err(error);
        };
        let taken = taken?;
        if !takes_one(taken, n, slots) {
            return Ok(taken);
        }
        match self.replace_values(values, page, 1, u32::MAX as usize) {
            Some(Ok(0)) => Err(overflow(u32::MAX as usize, "offsets of views")),
            Some(r) => r,
            None => Err(error),
        }
    }

    /// [`Self::replace`], with at most `max_built` bytes of built values.
    fn replace_values(
        &mut self,
        values: &mut Values<'_, Indices<'_, ViewDictionary>, ByteValues<'_>>,
        page: &PageCtl<'_>,
        n: usize,
        max_built: usize,
    ) -> Option<Result<usize>> {
        let inner = &mut self.inner;
        let mut page_index = match inner.page {
            Some((id, index)) if id == page.id => Some(index),
            _ => None,
        };
        let had_page = page_index.is_some();
        let mut built_index = inner.built_index;
        let Views {
            views,
            buffers,
            built,
            ..
        } = &mut *inner;
        let next = |buffers: &[IrBuf<u8>]| {
            u32::try_from(buffers.len()).map_err(|_| ParquetError::general("too many view buffers"))
        };
        let taken = each_value(values, n, |at, v| {
            reserve(views, 1)?;
            let valid = std::str::from_utf8(v).is_ok();
            let view = match (valid, at) {
                (true, _) if v.len() <= 12 => view_of(v, 0, 0),
                (true, Some(at)) => {
                    let offset = page
                        .values_start
                        .checked_add(at)
                        .and_then(|o| u32::try_from(o).ok())
                        .ok_or_else(|| overflow(v.len(), "u32 offsets of views"))?;
                    let index = match page_index {
                        Some(index) => index,
                        None => {
                            let index = next(buffers)?;
                            buffers.push(page.buffer.bytes().into());
                            page_index = Some(index);
                            index
                        }
                    };
                    view_of(v, index, offset)
                }
                (false, _) if replaced_len(v) <= 12 => inline_replaced(v),
                _ => {
                    let len = match valid {
                        true => v.len(),
                        false => replaced_len(v),
                    };
                    if len > max_built.saturating_sub(built.len()) {
                        return Ok(false);
                    }
                    let start = built.len();
                    let offset = u32::try_from(start)
                        .ok()
                        .filter(|_| u32::try_from(start + len).is_ok())
                        .ok_or_else(|| overflow(len, "u32 offsets of views"))?;
                    match valid {
                        true => {
                            reserve(built, len)?;
                            built.extend_from_slice(v);
                        }
                        false => write_replaced(v, len, built)?,
                    }
                    let index = match built_index {
                        Some(index) => index,
                        None => {
                            let index = next(buffers)?;
                            buffers.push(IrBuf::from_vec(Vec::new()));
                            built_index = Some(index);
                            index
                        }
                    };
                    view_of(&built[start..], index, offset)
                }
            };
            views.push(view);
            Ok(true)
        });
        if !had_page && let Some(index) = page_index {
            inner.page = Some((page.id, index));
        }
        inner.built_index = built_index;
        taken
    }

    /// The dictionary of the `n` PLAIN values of `page`, replaced: valid
    /// values point into the page, replaced ones of more than 12 bytes into
    /// a buffer of the dictionary.
    fn dictionary(&self, page: &PageBuffer, n: usize) -> Result<ViewDictionary> {
        if let Ok(dict) = self.inner.dictionary(page, n) {
            return Ok(dict);
        }
        // Buffer 0 holds the replaced values, buffer 1 is the page
        let (mut views, mut repaired, mut in_page) = (Vec::new(), Vec::new(), false);
        let Taken { values: taken, .. } = each(page.as_slice(), n, |at, v| {
            reserve(&mut views, 1)?;
            let view = match std::str::from_utf8(v).is_ok() {
                true if v.len() <= 12 => view_of(v, 0, 0),
                true => {
                    in_page = true;
                    let offset =
                        u32::try_from(at).map_err(|_| overflow(v.len(), "u32 offsets of views"))?;
                    view_of(v, 1, offset)
                }
                false => {
                    let len = replaced_len(v);
                    match len <= 12 {
                        true => inline_replaced(v),
                        false => {
                            let start = repaired.len();
                            let offset = u32::try_from(start)
                                .ok()
                                .filter(|_| u32::try_from(start + len).is_ok())
                                .ok_or_else(|| overflow(len, "u32 offsets of views"))?;
                            write_replaced(v, len, &mut repaired)?;
                            view_of(&repaired[start..], 0, offset)
                        }
                    }
                }
            };
            views.push(view);
            Ok(true)
        })?;
        debug_assert_eq!(taken, n);
        let mut buffers = vec![IrBuf::from(bytes::Bytes::from(repaired))];
        if in_page {
            buffers.push(IrBuf::from(page.bytes()));
        }
        ViewDictionary::try_new(views, buffers)
    }
}

impl ValueDecoder for LossyViews {
    type Dict = ViewDictionary;
    type Encoded<'a> = Indices<'a, ViewDictionary>;
    type Other<'a> = ByteValues<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictCtl<'_>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        indices(encoding, section, dictionary, |page, n| {
            self.dictionary(page, n)
        })
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<ByteValues<'a>>> {
        self.inner.other(encoding, section)
    }

    fn max_rows(&self) -> usize {
        self.inner.max_rows()
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.inner.reserve(rows)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        // Keep the strict attempt atomic so `replace` can re-read from the
        // original cursor on invalid UTF-8 without leaving direct-packed bytes.
        let strict_page = if page.buf_mode == BufMode::Pack {
            PageCtl {
                buf_mode: BufMode::Auto,
                ..*page
            }
        } else {
            PageCtl { ..*page }
        };
        match self.inner.dense(values, &strict_page, n) {
            Ok(taken) => Ok(taken),
            Err(e) => self.replace(values, page, n, e),
        }
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        if let Values::Encoded(_) = values {
            return self.inner.spaced(values, page, slots);
        }
        let start = self.inner.views.len();
        let taken = self.dense(values, page, slots.valid)?;
        self.inner.spread(start, slots, taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.inner.nulls(n)
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        self.inner.skip(values, n)
    }

    fn finish_ir(&mut self, len: usize, nulls: Option<Validity>) -> Result<IrColumn> {
        self.inner.finish_ir(len, nulls)
    }

    fn finish_selected_ir(&mut self, len: usize, nulls: Option<Validity>) -> Result<IrColumn> {
        self.inner.finish_selected_ir(len, nulls)
    }

    fn supports_sparse_dict(&self) -> bool {
        true
    }

    fn resolve_sparse_dict(
        &mut self,
        pages: &mut crate::page::Pages,
        dict_header: &crate::page::DictionaryHeader,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<&[u8]>,
        cursor_out: Option<&mut Option<crate::value::SparseDictCursor>>,
    ) -> Result<()> {
        super::sparse_dict::resolve_sparse_dict_views(
            &mut self.inner,
            pages,
            dict_header,
            keys,
            slots,
            slots_validity,
            super::sparse_dict::SparseUtf8Mode::Replace,
            cursor_out,
        )
    }

    fn gather_sparse_dict_cached(
        &mut self,
        pages: &mut crate::page::Pages,
        dictionary: &mut crate::value::Dictionary,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<&[u8]>,
    ) -> Result<()> {
        let dict = DictCtl::new(dictionary, pages).get(|page, n| self.dictionary(page, n))?;
        self.inner
            .gather_from_view_dict(&dict, keys, slots, slots_validity)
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
        let saved = self.inner.max_built;
        self.inner.max_built = MAX_BUILT_BYTES;
        let res = (|| {
            let mut values = Values::Plain {
                data: body.as_slice(),
                pos: 0,
            };
            let page = PageCtl {
                buffer: body,
                values_start: 0,
                id: u64::MAX,
                rows_left: n,
                buf_mode: BufMode::Auto,
            };
            let taken = self.dense(&mut values, &page, n)?;
            if taken < n {
                let _ = self.finish_ir(taken, None);
                return Ok(None);
            }
            Ok(Some((self.finish_ir(n, None)?, None)))
        })();
        self.inner.max_built = saved;
        res
    }

    fn select_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        if matches!(values, Values::Encoded(_)) {
            return self.inner.select_page(values, ctx);
        }

        let page = ctx.page;
        reserve(&mut self.inner.views, ctx.sel.selected())?;
        let push_val = |inner: &mut Views, at: Option<usize>, slice: &[u8]| -> Result<DictEmit> {
            reserve(&mut inner.views, 1)?;
            let valid = std::str::from_utf8(slice).is_ok();
            if valid && slice.len() <= 12 {
                inner.views.push(view_of(slice, 0, 0));
                return Ok(DictEmit::Continue);
            }
            if valid && let Some(at) = at {
                let offset = page
                    .values_start
                    .checked_add(at)
                    .and_then(|o| u32::try_from(o).ok())
                    .ok_or_else(|| overflow(slice.len(), "u32 offsets of views"))?;
                let buf_idx = inner.ensure_page_buffer(page)?;
                inner.views.push(view_of(slice, buf_idx, offset));
                return Ok(DictEmit::Continue);
            }
            if !valid && replaced_len(slice) <= 12 {
                inner.views.push(inline_replaced(slice));
                return Ok(DictEmit::Continue);
            }
            let len = if valid {
                slice.len()
            } else {
                replaced_len(slice)
            };
            if len > inner.max_built.saturating_sub(inner.built.len()) {
                if !inner.views.is_empty() {
                    return Ok(DictEmit::Stop);
                }
                if len > (u32::MAX as usize).saturating_sub(inner.built.len()) {
                    return Err(overflow(len, "offsets of views"));
                }
            }
            let start = inner.built.len();
            let offset = u32::try_from(start)
                .ok()
                .filter(|_| u32::try_from(start + len).is_ok())
                .ok_or_else(|| overflow(len, "u32 offsets of views"))?;
            if valid {
                reserve(&mut inner.built, len)?;
                inner.built.extend_from_slice(slice);
            } else {
                write_replaced(slice, len, &mut inner.built)?;
            }
            let buf_idx = inner.built_buffer()?;
            inner
                .views
                .push(view_of(&inner.built[start..], buf_idx, offset));
            Ok(DictEmit::Continue)
        };

        let consumed_rows = match values {
            Values::Plain { data, pos } => select_plain_bytes(
                ctx.nullable,
                false,
                ctx.levels,
                data,
                pos,
                ctx.sel,
                ctx.scratch,
                ctx.batch,
                |row| match row {
                    None => {
                        self.inner.views.push(0);
                        Ok(DictEmit::Continue)
                    }
                    Some((at, slice)) => push_val(&mut self.inner, Some(at), slice),
                },
            )?,
            Values::Other(d) => select_delta_bytes(
                ctx.nullable,
                ctx.levels,
                d,
                ctx.sel,
                ctx.scratch,
                ctx.batch,
                |row| match row {
                    None => {
                        self.inner.views.push(0);
                        Ok(DictEmit::Continue)
                    }
                    Some((at_opt, slice)) => push_val(&mut self.inner, at_opt, slice),
                },
            )?,
            Values::Encoded(_) => unreachable!(),
        };
        Ok(MaskedStep::Done(consumed_rows))
    }

    fn supports_dict_select(&self) -> bool {
        true
    }

    fn eval_select_dict_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut DictSelectCtl<'_, '_>,
    ) -> Result<bool> {
        self.inner.eval_select_dict_page(values, ctx)
    }

    fn prepare_pool(&mut self, pool: &mut par1_ir::buffer::BufPool, base_slot: usize) {
        self.inner.prepare_pool(pool, base_slot);
    }

    fn release_pool(&mut self, pool: &mut par1_ir::buffer::BufPool, base_slot: usize) {
        self.inner.release_pool(pool, base_slot);
    }
}
