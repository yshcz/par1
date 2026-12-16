//! Fixed-width [`ValueDecoder`] implementations: primitives ([`Fixed`]),
//! booleans ([`Bool`]), and fixed-size binaries ([`FixedBinary`]).
//!
//! Each physical-to-logical conversion lives in a [`Plain`] specialization so
//! [`Fixed`] can share one page/dictionary/selection driver across `INT32`,
//! `INT64`, `INT96`, `FLOAT`, `DOUBLE`, `FIXED_LEN_BYTE_ARRAY` decimals, and
//! narrowed integer/temporal targets:
//!
//! - **Dense `PLAIN` fast path**: when alignment and target layout match the
//!   pooled 64-byte-aligned [`PageBuffer`], non-null `PLAIN` windows slice the
//!   page zero-copy (`FixedBatch::ZeroCopy`).
//! - **Selective decoding**: `PLAIN` slices copy or compact only selected runs,
//!   `BYTE_STREAM_SPLIT` gathers sparse rows directly from byte planes in O(1)
//!   per row, `RLE_DICTIONARY` decodes in L1-hot chunks directly into output
//!   buffers, and `DELTA_BINARY_PACKED` decodes contiguous active spans in bulk
//!   before in-place compaction.

use std::fmt::Write as _;
use std::marker::PhantomData;
use std::sync::Arc;

use par1_compress::MAX_PAGE_LEN;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::Mask;
use par1_ir::Validity;
use par1_ir::bit::BitChunks as IrBitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::{BufPool, IrBuf, MutRawBuf, RawBuf};
use par1_ir::column::{IrColumn, Scalar};
use par1_ir::schema::IrType;
use par1_kernel::bitpack::{low_bits, read_u64_le};
use par1_kernel::byte_stream_split::ByteStreamSplitDecoder;
use par1_kernel::delta::DeltaByteArrayDecoder;
use par1_kernel::dict::gather::{
    decode_dict, decode_dict_fixed, decode_dict_spaced, gather as gather_dict_values,
    select_dict_dense_counted,
};
use par1_kernel::filter::CompactPrimitive;
use par1_kernel::levels::LevelDecoder;
use par1_kernel::plain::PlainValue;
use par1_kernel::plain::decode::{self as plain, DecimalNative, Int96Unit, MAX_DECIMAL_LEN};
use par1_kernel::plain::decode_bytes;
use par1_kernel::rle::{HybridDecoder, RleBoolDecoder};
use par1_kernel::spread::spread_in_place;
#[cfg(target_endian = "little")]
use par1_kernel::validity::compact_copy_into;

#[cfg(target_endian = "little")]
use crate::compact::for_each_selected_validity;
use crate::page::PageBuffer;
use crate::selection::MaskSlice;

use super::dict_filter::{DictSelectCtl, filter_select_dict_rows};
use super::{
    Batch, BufMode, ByteValues, DecodeCtl, DictCtl, FlbaValues, Indices, IntValues, Lossy,
    MaskedStep, Never, PageCtl, SelectCtl, Slots, ValueDecoder, ValueMask, Values, indices,
    reserve, rest, select_dict_indices_all, select_dict_runs,
};

fn eof(n: usize, width: usize, len: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
        "{n} values of {width} bytes in {len} bytes of a page"
    ))
}

/// The bytes of `n` PLAIN values of `width` bytes, if `input` has them.
fn fixed_len(input: &[u8], n: usize, width: usize) -> Result<usize> {
    n.checked_mul(width)
        .filter(|&b| b <= input.len())
        .ok_or_else(|| eof(n, width, input.len()))
}

/// Reinterprets fixed-width column storage between two padding-free [`Scalar`]
/// types with identical size and alignment (zero allocation, zero copy).
#[cfg(test)]
pub(crate) fn reinterpret_storage<A: Scalar, B: Scalar>(storage: IrBuf<A>) -> IrBuf<B> {
    crate::gather::reinterpret_values(storage)
}

/// Static capabilities cached by [`Fixed`] so hot branches avoid virtual calls.
#[derive(Clone, Copy)]
pub(crate) struct PlainFlags {
    fixed_width: Option<usize>,
    gather_dense_plain: bool,
    select_other: bool,
    compact_simd: bool,
    zero_copy_plain: bool,
}

impl PlainFlags {
    const fn basic(fixed_width: Option<usize>) -> Self {
        Self {
            fixed_width,
            gather_dense_plain: false,
            select_other: false,
            compact_simd: false,
            zero_copy_plain: false,
        }
    }
}

/// Unified non-PLAIN, non-dictionary page decoder for [`Fixed`] so `Fixed<T>`
/// does not monomorphize per `Other` decoder type.
pub(crate) enum FixedOther<'a> {
    Int32(IntValues<'a, i32>),
    Int64(IntValues<'a, i64>),
    Flba(FlbaValues<'a>),
    Bytes(ByteValues<'a>),
}

impl<'a> FixedOther<'a> {
    fn skip(&mut self, n: usize) -> Result<()> {
        match self {
            Self::Int32(d) => d.skip(n),
            Self::Int64(d) => d.skip(n),
            Self::Flba(d) => d.skip(n),
            Self::Bytes(d) => d.skip(n),
        }
    }

    fn as_int32_mut(&mut self) -> &mut IntValues<'a, i32> {
        match self {
            Self::Int32(d) => d,
            _ => unreachable!("FixedOther variant matches Plain codec"),
        }
    }

    fn as_int64_mut(&mut self) -> &mut IntValues<'a, i64> {
        match self {
            Self::Int64(d) => d,
            _ => unreachable!("FixedOther variant matches Plain codec"),
        }
    }

    fn as_flba_mut(&mut self) -> &mut FlbaValues<'a> {
        match self {
            Self::Flba(d) => d,
            _ => unreachable!("FixedOther variant matches Plain codec"),
        }
    }

    fn as_bytes_mut(&mut self) -> &mut ByteValues<'a> {
        match self {
            Self::Bytes(d) => d,
            _ => unreachable!("FixedOther variant matches Plain codec"),
        }
    }
}

#[cold]
#[inline(never)]
fn dict_index_oob(k: u32, len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "dictionary index {k} out of range for dictionary of {len} entries"
    ))
}

#[inline(never)]
fn open_sparse_fixed_dict(
    pages: &mut crate::page::Pages,
    dict_header: &crate::page::DictionaryHeader,
    keys: &[u32],
    width: usize,
) -> Result<super::SparseDictCursor> {
    let dict_len = dict_header.num_values as usize;
    let max_key_u32 = *keys.iter().max().expect("keys non-empty");
    let max_key = max_key_u32 as usize;
    if max_key >= dict_len {
        return Err(dict_index_oob(max_key_u32, dict_len));
    }
    let need_bytes = max_key
        .checked_add(1)
        .and_then(|n| n.checked_mul(width))
        .ok_or_else(|| ParquetError::eof("dictionary byte offset overflow"))?;

    let uncomp = dict_header.body.uncompressed_size();
    let want_stream = pages.supports_streaming(&dict_header.body)
        && if uncomp > (256 << 10) {
            max_key.saturating_add(1).saturating_mul(16) < dict_len.saturating_mul(15)
        } else {
            max_key.saturating_add(1).saturating_mul(8) < dict_len.saturating_mul(7)
        };

    let src = if want_stream {
        match pages.begin_decompress(&dict_header.body)? {
            Some(mut dp) => {
                if dp.must_finish() {
                    pages.finish_decompressing(&mut dp)?;
                } else {
                    pages.fill_decompressing_to(&mut dp, need_bytes)?;
                }
                super::SparseDictCursor::Stream(Box::new(dp))
            }
            None => super::SparseDictCursor::Full(pages.body(&dict_header.body)?),
        }
    } else {
        super::SparseDictCursor::Full(pages.body(&dict_header.body)?)
    };

    let avail_len = match &src {
        super::SparseDictCursor::Full(b) => b.as_slice().len(),
        super::SparseDictCursor::Stream(dp) => dp.avail().len(),
    };
    if avail_len < need_bytes {
        return Err(ParquetError::eof_fmt(format_args!(
            "PLAIN fixed dictionary page holds {avail_len} bytes, need at least {need_bytes}",
        )));
    }
    Ok(src)
}

#[inline(never)]
fn finalize_sparse_cursor(
    src: super::SparseDictCursor,
    cursor_out: Option<&mut Option<super::SparseDictCursor>>,
) -> Result<()> {
    if let Some(slot) = cursor_out {
        *slot = Some(match src {
            super::SparseDictCursor::Full(b) => super::SparseDictCursor::Full(b),
            super::SparseDictCursor::Stream(dp) if dp.is_done() => {
                super::SparseDictCursor::Full(dp.into_page_buffer()?)
            }
            super::SparseDictCursor::Stream(dp) => super::SparseDictCursor::Stream(dp),
        });
    }
    Ok(())
}

#[cfg(target_endian = "little")]
#[inline(never)]
fn try_zero_copy_plain(
    page: &PageCtl<'_>,
    data: &[u8],
    pos: &mut usize,
    n: usize,
    width: usize,
    align: usize,
) -> Result<Option<IrBuf<u8>>> {
    let input = rest(data, *pos);
    let bytes = fixed_len(input, n, width)?;
    let slice_start = page.values_start.saturating_add(*pos);
    let slice_end = slice_start.saturating_add(bytes);
    let ptr = input.as_ptr();
    let page_len = page.buffer.len();
    let worth_zero_copy =
        bytes >= 4096 || bytes.saturating_mul(4) >= page_len || page_len <= (64 << 10);
    if worth_zero_copy
        && (ptr as usize).is_multiple_of(align)
        && slice_end <= page_len
        && page.buffer.as_slice()[slice_start..slice_end].as_ptr() == ptr
    {
        *pos += bytes;
        return Ok(Some(IrBuf::from(
            page.buffer.bytes().slice(slice_start..slice_end),
        )));
    }
    Ok(None)
}

#[cfg(target_endian = "little")]
#[inline(never)]
fn append_selected_validity_mask(sel: &MaskSlice<'_>, bits: &[u8], batch: &mut Batch) {
    for_each_selected_validity(sel, &IrBitChunks::new(bits, 0, sel.len()), |word, n| {
        batch.append_word(word, n);
    });
}

#[inline(never)]
fn probe_nullable_all_valid(levels: &mut LevelDecoder<'_>, len: usize) -> Result<bool> {
    let saved = levels.clone();
    if levels.skip_max_runs(len)? == len {
        Ok(false)
    } else {
        *levels = saved;
        Ok(true)
    }
}

#[inline(never)]
fn skip_other_rows(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    values: &mut FixedOther<'_>,
    n: usize,
) -> Result<()> {
    if n != 0 {
        let valid = if nullable { levels.count_max(n)? } else { n };
        if valid != 0 {
            values.skip(valid)?;
        }
    }
    Ok(())
}

#[inline(never)]
fn append_selected_validity_bits(
    sel: &MaskSlice<'_>,
    start: usize,
    len: usize,
    bits: &[u8],
    batch: &mut Batch,
) {
    for row in (0..len).step_by(64) {
        let (mut selected, _) = sel.word_at(start + row);
        if selected == 0 {
            continue;
        }
        let valid_w = read_u64_le(bits, row / 8);
        let mut packed = 0u64;
        let mut count = 0usize;
        while selected != 0 {
            let bit = selected.trailing_zeros();
            selected &= selected - 1;
            packed |= ((valid_w >> bit) & 1) << count;
            count += 1;
        }
        batch.append_word(packed, count);
    }
}

/// The decoding of one physical type to a canonical storage element `T`:
/// PLAIN, and the DELTA encodings and BYTE_STREAM_SPLIT the type allows.
/// The dictionary of a column is PLAIN values, decoded by the same methods.
///
/// Object-safe so [`Fixed<T>`] monomorphizes once per storage layout `T`
/// rather than once per `(PhysicalType, DataType)` conversion.
pub(crate) trait Plain<T: Scalar + Default>: Send + Sync + 'static {
    /// Static capability flags cached by [`Fixed::new`].
    fn flags(&self) -> PlainFlags {
        PlainFlags::basic(None)
    }

    /// Appends the `n` values at the front of `input` to `out`, and returns
    /// the bytes they took.
    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize>;

    /// Appends one value per slot of `validity` to `out`: the next value of
    /// `input` at a valid slot, the default at a null slot. Returns the bytes
    /// taken.
    fn decode_spaced(&self, input: &[u8], validity: &Mask<'_>, out: &mut Vec<T>) -> Result<usize> {
        let start = out.len();
        let bytes = self.decode(input, validity.valid_count(), out)?;
        spread_in_place(out, start, validity)?;
        Ok(bytes)
    }

    /// The bytes of the `n` values at the front of `input`.
    fn skip(&self, input: &[u8], n: usize) -> Result<usize>;

    /// Appends the `n` PLAIN values of the dictionary page `page` to `out`,
    /// as [`Self::decode`] does, but for the values its conversion refuses:
    /// those are appended converted as they can be, and returned as the
    /// entries a read must not return.
    fn decode_dictionary(
        &self,
        page: &PageBuffer,
        n: usize,
        out: &mut Vec<T>,
    ) -> Result<Option<Lossy>> {
        self.decode(page.as_slice(), n, out)?;
        Ok(None)
    }

    /// The decoder of the values section `section` of a page in `encoding`,
    /// a DELTA encoding or BYTE_STREAM_SPLIT, if the physical type allows it.
    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FixedOther<'a>>>;

    /// Appends the next `n` values of `values` to `out`, with `scratch` for
    /// the decodings that need a buffer.
    fn decode_other(
        &self,
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<T>,
        scratch: &mut Scratch,
    ) -> Result<()>;

    /// Appends mask-selected, non-null PLAIN values if the type supports
    /// bulk selective decoding. `None` leaves the output unchanged.
    fn decode_compacted(
        &self,
        _input: &[u8],
        _mask: &IrBitChunks<'_>,
        _out: &mut Vec<T>,
    ) -> Result<Option<usize>> {
        Ok(None)
    }

    /// Decodes a single PLAIN value from `bytes` (length == `fixed_width`),
    /// appending it to `out`.
    fn decode_one(&self, bytes: &[u8], out: &mut Vec<T>) -> Result<()> {
        self.decode(bytes, 1, out).map(drop)
    }

    /// Directly decodes selected values from a DELTA or BYTE_STREAM_SPLIT
    /// stream into `out` and `batch`, advancing `levels` and `values` through
    /// all `sel.len()` rows. Returns `Ok(true)` if handled directly.
    #[expect(
        clippy::too_many_arguments,
        reason = "selective encoding decoder sharing level, mask, and batch state"
    )]
    fn select_other_direct(
        &self,
        _nullable: bool,
        _levels: &mut LevelDecoder<'_>,
        _values: &mut FixedOther<'_>,
        _sel: &MaskSlice<'_>,
        _scratch: &mut BitBufferBuilder,
        _batch: &mut Batch,
        _out: &mut Vec<T>,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Compacts `values` (covering `sel[offset..offset + values.len()]`, with
    /// `selected` set bits) directly into `out`. Only called when
    /// `PlainFlags::compact_simd` is `true`.
    fn compact_values_into(
        &self,
        _values: &[T],
        _sel: &MaskSlice<'_>,
        _offset: usize,
        _selected: usize,
        _out: &mut Vec<T>,
    ) {
        unreachable!("compact_values_into requires compact_simd")
    }
}

/// The buffers of the decodings that go through one, kept from page to
/// page: they hold a bounded part of a call, whatever its size.
#[derive(Default)]
pub(crate) struct Scratch {
    /// The PLAIN bytes of `FIXED_LEN_BYTE_ARRAY` values (see
    /// [`through_plain`]).
    bytes: Vec<u8>,
    /// The dictionary indices of a call, checked against the entries a read
    /// must not return (see [`Lossy`]).
    indices: Vec<u32>,
}

/// The most values [`through_plain`] holds in its buffer at a time: 64 KiB
/// of values of the widest width that goes through it (a decimal of 64
/// bytes).
const THROUGH_PLAIN_VALUES: usize = 1024;

/// Appends the next `n` `DELTA_BYTE_ARRAY` values of `d`, of `width` bytes,
/// to `out` through their PLAIN bytes, which `plain` converts (the PLAIN
/// kernel of the family): at most [`THROUGH_PLAIN_VALUES`] at a time in
/// `scratch`.
#[inline]
fn through_plain<T>(
    d: &mut DeltaByteArrayDecoder<'_>,
    n: usize,
    width: usize,
    scratch: &mut Vec<u8>,
    out: &mut Vec<T>,
    mut plain: impl FnMut(&[u8], usize, &mut Vec<T>) -> Result<()>,
) -> Result<()> {
    let mut left = n;
    while left > 0 {
        let k = left.min(THROUGH_PLAIN_VALUES);
        scratch.clear();
        d.decode_fixed(k, width, scratch)?;
        plain(scratch, k, out)?;
        left -= k;
    }
    Ok(())
}

/// A canonical physical storage type (`i32` for `INT32`/`FLOAT`, `i64` for
/// `INT64`/`DOUBLE`, `u16` for `Float16` `FIXED_LEN_BYTE_ARRAY(2)`).
pub(crate) trait Stored: PlainValue + CompactPrimitive {
    /// Native numeric values can be selected after decoding DELTA or BSS.
    const SELECT_OTHER: bool = false;

    /// See [`Plain::other`].
    fn other(
        encoding: Encoding,
        section: &[u8],
        allow_delta: bool,
    ) -> Option<Result<FixedOther<'_>>>;

    /// Appends the next `n` values of `values` to `out`, with `scratch` for
    /// the decodings that need a buffer.
    fn decode(
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<Self>,
        scratch: &mut Vec<u8>,
    ) -> Result<()>;

    /// Appends `f(v)` for each of the next `n` values `v` of `values` to
    /// `out`.
    fn decode_map<T: Copy>(
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<T>,
        f: impl Fn(Self) -> T,
        scratch: &mut Vec<u8>,
    ) -> Result<()>;

    fn select_other(
        _nullable: bool,
        _levels: &mut LevelDecoder<'_>,
        _values: &mut FixedOther<'_>,
        _sel: &MaskSlice<'_>,
        _scratch: &mut BitBufferBuilder,
        _batch: &mut Batch,
        _out: &mut Vec<Self>,
    ) -> Result<bool> {
        Ok(false)
    }
}

macro_rules! stored_int {
    ($t:ty, $variant:ident, $as_mut:ident) => {
        impl Stored for $t {
            const SELECT_OTHER: bool = true;

            fn other(
                encoding: Encoding,
                section: &[u8],
                allow_delta: bool,
            ) -> Option<Result<FixedOther<'_>>> {
                if !allow_delta && encoding == Encoding::DELTA_BINARY_PACKED {
                    return None;
                }
                IntValues::<$t>::new(encoding, section).map(|r| r.map(FixedOther::$variant))
            }

            #[inline]
            fn decode(
                values: &mut FixedOther<'_>,
                n: usize,
                out: &mut Vec<$t>,
                _scratch: &mut Vec<u8>,
            ) -> Result<()> {
                match values.$as_mut() {
                    IntValues::Delta(d) => d.decode(n, out),
                    IntValues::Split(d) => d.decode(n, out),
                }
            }

            #[inline]
            fn decode_map<T: Copy>(
                values: &mut FixedOther<'_>,
                n: usize,
                out: &mut Vec<T>,
                f: impl Fn($t) -> T,
                _scratch: &mut Vec<u8>,
            ) -> Result<()> {
                match values.$as_mut() {
                    IntValues::Delta(d) => d.decode_map(n, out, f),
                    IntValues::Split(d) => d.decode_map::<$t, T>(n, out, f),
                }
            }

            fn select_other(
                nullable: bool,
                levels: &mut LevelDecoder<'_>,
                values: &mut FixedOther<'_>,
                sel: &MaskSlice<'_>,
                scratch: &mut BitBufferBuilder,
                batch: &mut Batch,
                out: &mut Vec<$t>,
            ) -> Result<bool> {
                match values.$as_mut() {
                    IntValues::Delta(_) => Ok(false),
                    IntValues::Split(d) => {
                        select_bss_native(d, nullable, levels, sel, scratch, batch, out)?;
                        Ok(true)
                    }
                }
            }
        }
    };
}

stored_int!(i32, Int32, as_int32_mut);
stored_int!(i64, Int64, as_int64_mut);

/// The bits of `Float16` values, `FIXED_LEN_BYTE_ARRAY(2)`: `DELTA_BYTE_ARRAY`
/// values go through their PLAIN bytes.
impl Stored for u16 {
    fn other(
        encoding: Encoding,
        section: &[u8],
        _allow_delta: bool,
    ) -> Option<Result<FixedOther<'_>>> {
        FlbaValues::new(encoding, section, 2).map(|r| r.map(FixedOther::Flba))
    }

    fn decode(
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<u16>,
        scratch: &mut Vec<u8>,
    ) -> Result<()> {
        match values.as_flba_mut() {
            FlbaValues::Bytes(d) => through_plain(d, n, 2, scratch, out, |b, k, out| {
                plain::decode(b, k, out).map(drop)
            }),
            FlbaValues::Split(d) => d.decode(n, out),
        }
    }

    fn decode_map<T: Copy>(
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<T>,
        f: impl Fn(u16) -> T,
        scratch: &mut Vec<u8>,
    ) -> Result<()> {
        match values.as_flba_mut() {
            FlbaValues::Bytes(d) => through_plain(d, n, 2, scratch, out, |b, k, out| {
                plain::decode_map(b, k, out, &f).map(drop)
            }),
            FlbaValues::Split(d) => d.decode_map::<u16, T>(n, out, f),
        }
    }
}

/// The error of a decimal of `what` that the kernel of an encoding other
/// than PLAIN refused, naming the column and the target.
#[cold]
fn decimal_error(what: &str, e: ParquetError) -> ParquetError {
    ParquetError::general_fmt(format_args!("{what}: {e}"))
}

/// A physical type whose values are stored verbatim in canonical type `P`.
/// `FLOAT` and `DOUBLE` share `Native<i32>` and `Native<i64>` with
/// `allow_delta = false` so `DELTA_BINARY_PACKED` remains rejected.
pub(crate) struct Native<P> {
    allow_delta: bool,
    _p: PhantomData<fn() -> P>,
}

impl<P> Native<P> {
    pub(crate) fn new() -> Self {
        Self {
            allow_delta: true,
            _p: PhantomData,
        }
    }

    /// `BYTE_STREAM_SPLIT`-only variant for `FLOAT` / `DOUBLE`.
    pub(crate) fn bss_only() -> Self {
        Self {
            allow_delta: false,
            _p: PhantomData,
        }
    }
}

impl<P: Stored + Scalar + Default> Plain<P> for Native<P> {
    fn flags(&self) -> PlainFlags {
        PlainFlags {
            fixed_width: Some(P::WIDTH),
            gather_dense_plain: true,
            select_other: P::SELECT_OTHER,
            compact_simd: true,
            zero_copy_plain: cfg!(target_endian = "little"),
        }
    }

    #[inline]
    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<P>) -> Result<usize> {
        plain::decode(input, n, out)
    }

    #[inline]
    fn decode_spaced(&self, input: &[u8], validity: &Mask<'_>, out: &mut Vec<P>) -> Result<usize> {
        plain::decode_spaced(input, validity, out)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, P::WIDTH)
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FixedOther<'a>>> {
        P::other(encoding, section, self.allow_delta)
    }

    #[inline]
    fn decode_other(
        &self,
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<P>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        P::decode(values, n, out, &mut scratch.bytes)
    }

    fn select_other_direct(
        &self,
        nullable: bool,
        levels: &mut LevelDecoder<'_>,
        values: &mut FixedOther<'_>,
        sel: &MaskSlice<'_>,
        scratch: &mut BitBufferBuilder,
        batch: &mut Batch,
        out: &mut Vec<P>,
    ) -> Result<bool> {
        P::select_other(nullable, levels, values, sel, scratch, batch, out)
    }

    fn decode_compacted(
        &self,
        input: &[u8],
        mask: &IrBitChunks<'_>,
        out: &mut Vec<P>,
    ) -> Result<Option<usize>> {
        plain::decode_compacted(input, mask, out).map(Some)
    }

    #[inline]
    fn compact_values_into(
        &self,
        values: &[P],
        sel: &MaskSlice<'_>,
        offset: usize,
        selected: usize,
        out: &mut Vec<P>,
    ) {
        compact_primitive_slice(values, sel, offset, selected, out);
    }
}

/// A physical type whose values convert to those of the array with `f`,
/// which must be exact for every value of a conforming file (see
/// `FlatLeafDecoder` for the conversions).
pub(crate) struct Cast<P, T> {
    f: fn(P) -> T,
}

impl<P, T> Cast<P, T> {
    pub(crate) fn new(f: fn(P) -> T) -> Self {
        Self { f }
    }
}

impl<P, T> Plain<T> for Cast<P, T>
where
    P: Stored,
    T: Scalar + Default,
{
    fn flags(&self) -> PlainFlags {
        PlainFlags::basic(Some(P::WIDTH))
    }

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
        plain::decode_map(input, n, out, self.f)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, P::WIDTH)
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FixedOther<'a>>> {
        P::other(encoding, section, true)
    }

    fn decode_other(
        &self,
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<T>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        P::decode_map(values, n, out, self.f, &mut scratch.bytes)
    }
}

/// Physical `INT32` values narrowed by low-bit truncation to `u8` or `u16`
/// (reinterpreted to `i8`/`i16` at finish time) using SIMD narrowing and bulk
/// selective compaction.
pub(crate) struct NarrowI32<T>(PhantomData<fn() -> T>);

impl<T> NarrowI32<T> {
    pub(crate) fn new() -> Self {
        Self(PhantomData)
    }
}

macro_rules! impl_narrow_i32 {
    ($t:ty, $decode:ident, $compacted:ident) => {
        impl Plain<$t> for NarrowI32<$t> {
            fn flags(&self) -> PlainFlags {
                PlainFlags {
                    fixed_width: Some(4),
                    gather_dense_plain: true,
                    select_other: <i32 as Stored>::SELECT_OTHER,
                    compact_simd: true,
                    zero_copy_plain: false,
                }
            }

            #[inline]
            fn decode(&self, input: &[u8], n: usize, out: &mut Vec<$t>) -> Result<usize> {
                plain::$decode(input, n, out)
            }

            #[inline]
            fn decode_spaced(
                &self,
                input: &[u8],
                validity: &Mask<'_>,
                out: &mut Vec<$t>,
            ) -> Result<usize> {
                let start = out.len();
                let bytes = plain::$decode(input, validity.valid_count(), out)?;
                spread_in_place(out, start, validity)?;
                Ok(bytes)
            }

            fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
                fixed_len(input, n, 4)
            }

            fn other<'a>(
                &self,
                encoding: Encoding,
                section: &'a [u8],
            ) -> Option<Result<FixedOther<'a>>> {
                <i32 as Stored>::other(encoding, section, true)
            }

            #[inline]
            fn decode_other(
                &self,
                values: &mut FixedOther<'_>,
                n: usize,
                out: &mut Vec<$t>,
                scratch: &mut Scratch,
            ) -> Result<()> {
                <i32 as Stored>::decode_map(values, n, out, |v| v as $t, &mut scratch.bytes)
            }

            #[inline]
            fn compact_values_into(
                &self,
                values: &[$t],
                sel: &MaskSlice<'_>,
                offset: usize,
                selected: usize,
                out: &mut Vec<$t>,
            ) {
                compact_primitive_slice(values, sel, offset, selected, out);
            }

            #[inline]
            fn decode_compacted(
                &self,
                input: &[u8],
                mask: &IrBitChunks<'_>,
                out: &mut Vec<$t>,
            ) -> Result<Option<usize>> {
                plain::$compacted(input, mask, out).map(Some)
            }

            #[inline]
            fn decode_one(&self, bytes: &[u8], out: &mut Vec<$t>) -> Result<()> {
                let b: [u8; 4] = bytes.try_into().map_err(|_| eof(1, 4, bytes.len()))?;
                out.push(i32::from_le_bytes(b) as $t);
                Ok(())
            }
        }
    };
}

impl_narrow_i32!(u8, decode_i32_to_u8, decode_compacted_i32_to_u8);
impl_narrow_i32!(u16, decode_i32_to_u16, decode_compacted_i32_to_u16);

/// INT64 values as `i32` (an INT64 decimal read as `Decimal32`): a value
/// out of the range of `i32` is an error that names it, when a read returns
/// it (see [`Lossy`] for the entries of a dictionary).
///
/// The values a call takes are checked with one reduction over them and no
/// branch per value: PLAIN values first, those of the other encodings as
/// they are decoded into the batch, which drops them again if one is out of
/// range.
pub(crate) struct NarrowI64 {
    /// The column and the target, for errors.
    what: Arc<str>,
}

impl NarrowI64 {
    pub(crate) fn new(what: Arc<str>) -> Self {
        Self { what }
    }

    /// Checks that the PLAIN INT64 values of `input` fit `i32`.
    #[inline]
    fn check(&self, input: &[u8], n: usize) -> Result<()> {
        let bytes = fixed_len(input, n, 8)?;
        let (values, _) = input[..bytes].as_chunks::<8>();
        let wide = values.iter().fold(0u64, |acc, &b| {
            let v = i64::from_le_bytes(b);
            acc | (v ^ i64::from(v as i32)) as u64
        });
        if wide == 0 {
            return Ok(());
        }
        Err(self.out_of_range(values))
    }

    #[cold]
    #[inline(never)]
    fn out_of_range(&self, values: &[[u8; 8]]) -> ParquetError {
        out_of_range(&self.what, values)
    }
}

/// The error of the first of the INT64 `values` of `what` that does not fit
/// `i32`.
#[cold]
fn out_of_range(what: &str, values: &[[u8; 8]]) -> ParquetError {
    let v = values
        .iter()
        .map(|&b| i64::from_le_bytes(b))
        .find(|&v| i32::try_from(v).is_err())
        .unwrap_or_default();
    ParquetError::general_fmt(format_args!(
        "{what}: the INT64 value {v} does not fit a 32-bit decimal"
    ))
}

impl Plain<i32> for NarrowI64 {
    fn flags(&self) -> PlainFlags {
        PlainFlags::basic(Some(8))
    }

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<i32>) -> Result<usize> {
        self.check(input, n)?;
        plain::decode_map(input, n, out, |v: i64| v as i32)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, 8)
    }

    fn decode_dictionary(
        &self,
        page: &PageBuffer,
        n: usize,
        out: &mut Vec<i32>,
    ) -> Result<Option<Lossy>> {
        let bytes = plain::decode_map(page.as_slice(), n, out, |v: i64| v as i32)?;
        let (entries, _) = page.as_slice()[..bytes].as_chunks::<8>();
        let wide = |b: &[u8; 8]| i32::try_from(i64::from_le_bytes(*b)).is_err();
        if !entries.iter().any(wide) {
            return Ok(None);
        }
        let refused = entries.iter().map(wide).collect();
        let (page, what) = (page.clone(), Arc::clone(&self.what));
        Ok(Lossy::new(refused, move |i| {
            let (entries, _) = page.as_slice().as_chunks::<8>();
            out_of_range(
                &what,
                entries.get(i).map(std::slice::from_ref).unwrap_or_default(),
            )
        }))
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FixedOther<'a>>> {
        IntValues::<i64>::new(encoding, section).map(|r| r.map(FixedOther::Int64))
    }

    fn decode_other(
        &self,
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<i32>,
        _scratch: &mut Scratch,
    ) -> Result<()> {
        // The range of the values, a reduction that the decoding loops keep
        // in registers; the kernels call the closure on every distinct value
        let (mut lo, mut hi) = (0i64, 0i64);
        let narrow = |v: i64| {
            lo = lo.min(v);
            hi = hi.max(v);
            v as i32
        };
        let start = out.len();
        match values.as_int64_mut() {
            IntValues::Delta(d) => d.decode_map(n, out, narrow)?,
            IntValues::Split(d) => d.decode_map::<i64, i32>(n, out, narrow)?,
        }
        if lo < i64::from(i32::MIN) || hi > i64::from(i32::MAX) {
            out.truncate(start);
            let v = if hi > i64::from(i32::MAX) { hi } else { lo };
            return Err(self.out_of_range(&[v.to_le_bytes()]));
        }
        Ok(())
    }
}

/// The Julian day of 1970-01-01.
const JULIAN_DAY_OF_EPOCH: i64 = 2_440_588;

/// INT96 timestamps, in a unit: the day (the last 4 bytes, a Julian day) and
/// the nanoseconds of the day (the first 8), as arrow-rs reads them, with
/// the nanoseconds below the unit dropped, rounding toward negative
/// infinity (the instant read is never later than the one stored). A value
/// the unit cannot hold in an `i64` is an error.
pub(crate) struct Int96(pub(crate) Int96Unit);

impl Int96 {
    /// [`Plain::decode`] in the unit of `per_day` units a day, of
    /// `per_unit` nanoseconds each.
    #[inline(never)]
    fn decode_in(
        input: &[u8],
        n: usize,
        out: &mut Vec<i64>,
        per_day: i64,
        per_unit: i64,
    ) -> Result<usize> {
        let start = out.len();
        let mut fits = true;
        let bytes = plain::decode_fixed_map::<12, i64>(input, n, out, |b| {
            let [n0, n1, n2, n3, n4, n5, n6, n7, d0, d1, d2, d3] = b;
            let nanos = i64::from_le_bytes([n0, n1, n2, n3, n4, n5, n6, n7]);
            let day = i64::from(i32::from_le_bytes([d0, d1, d2, d3])) - JULIAN_DAY_OF_EPOCH;
            let sub = if per_unit == 1 {
                nanos
            } else {
                nanos.div_euclid(per_unit)
            };
            let exact = i128::from(day) * i128::from(per_day) + i128::from(sub);
            fits &= i64::try_from(exact).is_ok();
            exact as i64
        })?;
        if !fits {
            out.truncate(start);
            return Err(ParquetError::general_fmt(format_args!(
                "INT96 timestamp out of the range of i64 in units of {per_unit} nanoseconds"
            )));
        }
        Ok(bytes)
    }
}

impl Plain<i64> for Int96 {
    fn flags(&self) -> PlainFlags {
        PlainFlags::basic(Some(12))
    }

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<i64>) -> Result<usize> {
        let (per_day, per_unit) = match self.0 {
            Int96Unit::Second => (86_400, 1_000_000_000),
            Int96Unit::Millisecond => (86_400_000, 1_000_000),
            Int96Unit::Microsecond => (86_400_000_000, 1_000),
            Int96Unit::Nanosecond => (86_400_000_000_000, 1),
        };
        Self::decode_in(input, n, out, per_day, per_unit)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, 12)
    }

    fn other<'a>(&self, _encoding: Encoding, _section: &'a [u8]) -> Option<Result<FixedOther<'a>>> {
        None
    }

    fn decode_other(
        &self,
        _values: &mut FixedOther<'_>,
        _n: usize,
        _out: &mut Vec<i64>,
        _scratch: &mut Scratch,
    ) -> Result<()> {
        unreachable!("INT96 has PLAIN and dictionary encodings only")
    }
}

/// An Arrow interval that keeps some of the parts of a Parquet `INTERVAL`
/// (months, days and milliseconds, little-endian `u32`s, read as `i32` as
/// arrow-rs reads them).
pub(crate) trait IntervalParts: Send + Sync + 'static {
    /// The value in the array.
    type T: Scalar + Default;
    /// The parts it drops, for errors.
    const DROPPED: &'static str;
    /// The parts it keeps.
    fn keep(b: [u8; 12]) -> Self::T;
    /// The bits of the parts it drops: 0 if they are all zero.
    fn dropped(b: [u8; 12]) -> u32;
}

/// The months, days and milliseconds of a Parquet `INTERVAL`, read as
/// `i32` as arrow-rs reads them.
#[inline(always)]
pub(crate) fn interval_parts(b: [u8; 12]) -> (i32, i32, i32) {
    let [m0, m1, m2, m3, d0, d1, d2, d3, s0, s1, s2, s3] = b;
    (
        i32::from_le_bytes([m0, m1, m2, m3]),
        i32::from_le_bytes([d0, d1, d2, d3]),
        i32::from_le_bytes([s0, s1, s2, s3]),
    )
}

/// `Interval(YearMonth)`: the months.
pub(crate) struct YearMonth;

impl IntervalParts for YearMonth {
    type T = i32;
    const DROPPED: &'static str = "days and milliseconds";

    #[inline(always)]
    fn keep(b: [u8; 12]) -> i32 {
        interval_parts(b).0
    }

    #[inline(always)]
    fn dropped(b: [u8; 12]) -> u32 {
        let (_, days, millis) = interval_parts(b);
        (days | millis) as u32
    }
}

/// `Interval(DayTime)`: the days (low 32 bits) and milliseconds (high 32 bits)
/// packed into `i64` so [`Fixed`] reuses the canonical 8-byte decoder.
pub(crate) struct DayTime;

impl IntervalParts for DayTime {
    type T = i64;
    const DROPPED: &'static str = "months";

    #[inline(always)]
    fn keep(b: [u8; 12]) -> i64 {
        let (_, days, milliseconds) = interval_parts(b);
        (u64::from(days.cast_unsigned()) | (u64::from(milliseconds.cast_unsigned()) << 32))
            .cast_signed()
    }

    #[inline(always)]
    fn dropped(b: [u8; 12]) -> u32 {
        interval_parts(b).0 as u32
    }
}

/// `INTERVAL` values (`FIXED_LEN_BYTE_ARRAY(12)`) as an Arrow interval that
/// drops some of their parts (`par1_arrow`'s `LossyTarget`): a value whose
/// dropped parts are not all zero is an error that names it, when a read
/// returns it. The values a call takes are checked with one reduction over
/// them and no branch per value; the entries of a dictionary are checked
/// when its page is decoded, and those that fail are refused to the reads
/// that select them ([`Lossy`]).
pub(crate) struct NarrowInterval<U> {
    /// The column and the target, for errors.
    what: Arc<str>,
    _u: PhantomData<fn() -> U>,
}

impl<U: IntervalParts> NarrowInterval<U> {
    pub(crate) fn new(what: Arc<str>) -> Self {
        Self {
            what,
            _u: PhantomData,
        }
    }

    /// Keeps the values a call appended to `out` from `start` if `dropped`
    /// is zero; else drops them and returns the error of the first value
    /// whose dropped parts are not, which `find` finds.
    #[inline]
    fn check(
        &self,
        dropped: u32,
        out: &mut Vec<U::T>,
        start: usize,
        find: impl FnOnce() -> Option<[u8; 12]>,
    ) -> Result<()> {
        if dropped == 0 {
            return Ok(());
        }
        out.truncate(start);
        Err(lost(&self.what, find(), U::DROPPED))
    }
}

/// The error of the `INTERVAL` `value` of `what`, whose parts `dropped` are
/// not zero.
#[cold]
#[inline(never)]
fn lost(what: &str, value: Option<[u8; 12]>, dropped: &'static str) -> ParquetError {
    let (months, days, millis) = interval_parts(value.unwrap_or_default());
    ParquetError::general_fmt(format_args!(
        "{what}: the INTERVAL of {months} months, {days} days and {millis} milliseconds would \
         lose its {dropped}"
    ))
}

/// The first value of the PLAIN `INTERVAL`s `values` whose parts that `U`
/// drops are not zero.
fn first_lost<U: IntervalParts>(values: &[u8]) -> Option<[u8; 12]> {
    let (values, _) = values.as_chunks::<12>();
    values.iter().copied().find(|&b| U::dropped(b) != 0)
}

impl<U: IntervalParts> Plain<U::T> for NarrowInterval<U> {
    fn flags(&self) -> PlainFlags {
        PlainFlags::basic(Some(12))
    }

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<U::T>) -> Result<usize> {
        let (start, mut dropped) = (out.len(), 0);
        let bytes = plain::decode_fixed_map::<12, U::T>(input, n, out, |b| {
            dropped |= U::dropped(b);
            U::keep(b)
        })?;
        self.check(dropped, out, start, || first_lost::<U>(&input[..bytes]))?;
        Ok(bytes)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, 12)
    }

    fn decode_dictionary(
        &self,
        page: &PageBuffer,
        n: usize,
        out: &mut Vec<U::T>,
    ) -> Result<Option<Lossy>> {
        let mut dropped = 0;
        let bytes = plain::decode_fixed_map::<12, U::T>(page.as_slice(), n, out, |b| {
            dropped |= U::dropped(b);
            U::keep(b)
        })?;
        if dropped == 0 {
            return Ok(None);
        }
        let (entries, _) = page.as_slice()[..bytes].as_chunks::<12>();
        let refused = entries.iter().map(|&b| U::dropped(b) != 0).collect();
        let (page, what) = (page.clone(), Arc::clone(&self.what));
        Ok(Lossy::new(refused, move |i| {
            let (entries, _) = page.as_slice().as_chunks::<12>();
            lost(&what, entries.get(i).copied(), U::DROPPED)
        }))
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FixedOther<'a>>> {
        FlbaValues::new(encoding, section, 12).map(|r| r.map(FixedOther::Flba))
    }

    fn decode_other(
        &self,
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<U::T>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        match values.as_flba_mut() {
            FlbaValues::Bytes(d) => {
                through_plain(d, n, 12, &mut scratch.bytes, out, |b, k, out| {
                    self.decode(b, k, out).map(drop)
                })
            }
            FlbaValues::Split(d) => {
                let saved = d.clone();
                let (start, mut dropped) = (out.len(), 0);
                d.decode_fixed_map::<12, U::T>(n, out, |b| {
                    dropped |= U::dropped(b);
                    U::keep(b)
                })?;
                self.check(dropped, out, start, || {
                    let mut raw = Vec::new();
                    let mut saved = saved;
                    saved
                        .decode_fixed_map::<12, [u8; 12]>(n, &mut raw, |b| b)
                        .ok()?;
                    raw.into_iter().find(|&b| U::dropped(b) != 0)
                })
            }
        }
    }
}

/// The error of the decimal `value` (big-endian bytes) of `what`, wider
/// than `bits`, or than any decimal.
#[cold]
#[inline(never)]
fn decimal_overflow(what: &str, value: &[u8], bits: usize) -> ParquetError {
    if value.len() > MAX_DECIMAL_LEN {
        return ParquetError::general_fmt(format_args!(
            "{what}: a decimal of {} bytes, more than the {MAX_DECIMAL_LEN} a decimal may take",
            value.len()
        ));
    }
    let mut hex = String::with_capacity(2 * value.len().min(64));
    for b in value.iter().take(64) {
        let _ = write!(hex, "{b:02x}");
    }
    let more = if value.len() > 64 { "…" } else { "" };
    ParquetError::general_fmt(format_args!(
        "{what}: the decimal 0x{hex}{more} of {} bytes does not fit {bits} bits",
        value.len(),
    ))
}

/// `FIXED_LEN_BYTE_ARRAY` decimals of `width` bytes; one wider than `T`
/// whose extra bytes are not sign extension is an error that names it.
pub(crate) struct FlbaDecimal<T> {
    width: usize,
    /// The column and the target, for errors.
    what: Arc<str>,
    _t: PhantomData<fn() -> T>,
}

impl<T> FlbaDecimal<T> {
    pub(crate) fn new(width: usize, what: Arc<str>) -> Self {
        Self {
            width,
            what,
            _t: PhantomData,
        }
    }
}

#[cold]
#[inline(never)]
fn flba_decimal_err<T: DecimalNative>(
    what: &str,
    input: &[u8],
    n: usize,
    width: usize,
    e: ParquetError,
) -> ParquetError {
    let mut one = Vec::new();
    input
        .chunks_exact(width)
        .take(n)
        .find(|v| plain::decode_decimal::<T>(v, 1, width, &mut one).is_err())
        .map_or(e, |v| decimal_overflow(what, v, 8 * size_of::<T>()))
}

impl<T: DecimalNative + Scalar> Plain<T> for FlbaDecimal<T> {
    fn flags(&self) -> PlainFlags {
        PlainFlags::basic(Some(self.width))
    }

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
        plain::decode_decimal(input, n, self.width, out)
            .map_err(|e| flba_decimal_err::<T>(&self.what, input, n, self.width, e))
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, self.width)
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FixedOther<'a>>> {
        FlbaValues::new(encoding, section, self.width).map(|r| r.map(FixedOther::Flba))
    }

    fn decode_other(
        &self,
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<T>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        match values.as_flba_mut() {
            // Through the PLAIN bytes, whose decoding names a decimal that
            // does not fit
            FlbaValues::Bytes(d) => {
                let width = self.width;
                through_plain(d, n, width, &mut scratch.bytes, out, |b, k, out| {
                    self.decode(b, k, out).map(drop)
                })
            }
            FlbaValues::Split(d) => d
                .decode_decimal(n, out)
                .map_err(|e| decimal_error(&self.what, e)),
        }
    }
}

/// `FIXED_LEN_BYTE_ARRAY` values of `W` bytes, converted with `f`.
pub(crate) struct FixedMap<const W: usize, F>(pub(crate) F);

impl<const W: usize, T, F> Plain<T> for FixedMap<W, F>
where
    T: Scalar + Default,
    F: Fn([u8; W]) -> T + Copy + Send + Sync + 'static,
{
    fn flags(&self) -> PlainFlags {
        PlainFlags::basic(Some(W))
    }

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
        plain::decode_fixed_map::<W, T>(input, n, out, self.0)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, W)
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FixedOther<'a>>> {
        FlbaValues::new(encoding, section, W).map(|r| r.map(FixedOther::Flba))
    }

    fn decode_other(
        &self,
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<T>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        match values.as_flba_mut() {
            FlbaValues::Bytes(d) => through_plain(d, n, W, &mut scratch.bytes, out, |b, k, out| {
                plain::decode_fixed_map::<W, T>(b, k, out, self.0).map(drop)
            }),
            FlbaValues::Split(d) => d.decode_fixed_map::<W, T>(n, out, self.0),
        }
    }
}

/// `BYTE_ARRAY` decimals; one longer than `T` whose extra bytes are not
/// sign extension is an error that names it.
pub(crate) struct ByteDecimal<T> {
    /// The column and the target, for errors.
    what: Arc<str>,
    _t: PhantomData<fn() -> T>,
}

impl<T> ByteDecimal<T> {
    pub(crate) fn new(what: Arc<str>) -> Self {
        Self {
            what,
            _t: PhantomData,
        }
    }
}

#[cold]
#[inline(never)]
fn byte_decimal_err<T: DecimalNative>(
    what: &str,
    input: &[u8],
    n: usize,
    e: ParquetError,
) -> ParquetError {
    let mut one = Vec::new();
    let mut pos = 0;
    for _ in 0..n {
        let value = rest(input, pos);
        let Ok(len) = decode_bytes::skip(value, 1) else {
            break;
        };
        if decode_bytes::decode_decimals::<T>(value, 1, &mut one).is_err() {
            let bytes = value.get(4..len).unwrap_or_default();
            return decimal_overflow(what, bytes, 8 * size_of::<T>());
        }
        pos += len;
    }
    e
}

impl<T: DecimalNative + Scalar> Plain<T> for ByteDecimal<T> {
    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
        decode_bytes::decode_decimals(input, n, out)
            .map_err(|e| byte_decimal_err::<T>(&self.what, input, n, e))
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        decode_bytes::skip(input, n)
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FixedOther<'a>>> {
        ByteValues::new(encoding, section).map(|r| r.map(FixedOther::Bytes))
    }

    fn decode_other(
        &self,
        values: &mut FixedOther<'_>,
        n: usize,
        out: &mut Vec<T>,
        _scratch: &mut Scratch,
    ) -> Result<()> {
        match values.as_bytes_mut() {
            ByteValues::Length(d) => d.decode_decimals(n, out),
            ByteValues::Bytes(d) => d.decode_decimals(n, out),
        }
        .map_err(|e| decimal_error(&self.what, e))
    }
}

/// Backing storage for a decoded [`FixedDict`].
///
/// Aligned little-endian `PLAIN` dictionaries of [`Native`] primitives borrow
/// the pooled [`PageBuffer`] directly with zero allocation and zero copy;
/// unaligned pages or converting codecs fall back to an owned `Vec<T>`.
enum FixedDictValues<T> {
    Owned(Vec<T>),
    Borrowed { buf: PageBuffer, len: usize },
}

impl<T: Scalar> FixedDictValues<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Borrowed { buf, len } => {
                if *len == 0 {
                    return &[];
                }
                let byte_len = *len * size_of::<T>();
                // SAFETY: `FixedDictValues::Borrowed` is only constructed on
                // little-endian targets when `buf.as_slice()[..byte_len]` is
                // aligned to `align_of::<T>()` and has exact byte length
                // `len * size_of::<T>()`, and `T: Scalar` has no padding or
                // invalid bit patterns.
                let (head, slice, tail) = unsafe { buf.as_slice()[..byte_len].align_to::<T>() };
                debug_assert!(head.is_empty() && tail.is_empty() && slice.len() == *len);
                slice
            }
        }
    }
}

/// The decoded dictionary page of a [`Fixed`] family: its values, and the
/// entries a read must not return.
pub(crate) struct FixedDict<T> {
    values: FixedDictValues<T>,
    lossy: Option<Lossy>,
}

/// Backing batch storage for [`Fixed`], allowing aligned little-endian `PLAIN`
/// primitive batches to reference their page or streaming slab zero-copy while
/// promoting seamlessly to `Owned(Vec<T>)` on page straddles, nulls, or
/// selective compaction.
enum FixedBatch<T> {
    Empty,
    /// Empty spare allocation leased from [`BufPool`], materialized into
    /// [`Self::Owned`] only if this batch writes owned values.
    Pooled(Vec<T>),
    ZeroCopy {
        buffer: IrBuf<u8>,
        len: usize,
        spare: Option<Vec<T>>,
    },
    Owned(Vec<T>),
}

impl<T: Scalar> FixedBatch<T> {
    /// Promotes `self` to [`FixedBatch::Owned`] (copying any active zero-copy
    /// prefix on page boundary straddle, nulls, or selection) and reserves
    /// space for at least `additional` more values.
    #[inline]
    fn ensure_owned(
        &mut self,
        pending_reserve: &mut usize,
        additional: usize,
    ) -> Result<&mut Vec<T>> {
        if !matches!(self, Self::Owned(vec) if vec.capacity() - vec.len() >= additional) {
            return self.ensure_owned_slow(pending_reserve, additional);
        }
        match self {
            Self::Owned(vec) => Ok(vec),
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn ensure_owned_slow(
        &mut self,
        pending_reserve: &mut usize,
        additional: usize,
    ) -> Result<&mut Vec<T>> {
        match self {
            Self::Empty => {
                let cap = (*pending_reserve).max(additional);
                *pending_reserve = 0;
                let mut vec = Vec::new();
                if cap > 0 {
                    reserve(&mut vec, cap)?;
                }
                *self = Self::Owned(vec);
            }
            Self::Pooled(_) => {
                let Self::Pooled(mut vec) = std::mem::replace(self, Self::Empty) else {
                    unreachable!()
                };
                let cap = (*pending_reserve).max(additional);
                *pending_reserve = 0;
                if cap > 0 {
                    reserve(&mut vec, cap)?;
                }
                *self = Self::Owned(vec);
            }
            Self::ZeroCopy { .. } => {
                let Self::ZeroCopy { buffer, len, spare } = std::mem::replace(self, Self::Empty)
                else {
                    unreachable!()
                };
                let cap = len.saturating_add(additional).max(*pending_reserve);
                *pending_reserve = 0;
                let mut vec = spare.unwrap_or_default();
                if cap > 0 {
                    reserve(&mut vec, cap)?;
                }
                if len > 0 {
                    // SAFETY: `FixedBatch::ZeroCopy` is only constructed on
                    // little-endian targets when `buffer.bytes()` is aligned to
                    // `align_of::<T>()` with byte length `len * size_of::<T>()`,
                    // and `T: Scalar` has no padding or invalid bit patterns.
                    let (head, slice, tail) = unsafe { buffer.bytes().align_to::<T>() };
                    debug_assert!(head.is_empty() && tail.is_empty() && slice.len() == len);
                    vec.extend_from_slice(slice);
                }
                *self = Self::Owned(vec);
            }
            Self::Owned(vec) => {
                if additional > 0 {
                    reserve(vec, additional)?;
                }
            }
        }
        match self {
            Self::Owned(vec) => Ok(vec),
            _ => unreachable!(),
        }
    }
}

#[cold]
#[inline(never)]
fn select_dict_lossy<T: Copy + Default>(
    ctx: &mut SelectCtl<'_, '_>,
    indices: &mut HybridDecoder<'_>,
    dict_values: &[T],
    lossy: &Lossy,
    out: &mut Vec<T>,
) -> Result<usize> {
    select_dict_indices_all(ctx, indices, dict_values.len(), |key| {
        match key {
            None => out.push(T::default()),
            Some(k) => {
                lossy.check(&[k])?;
                out.push(dict_values[k as usize]);
            }
        }
        Ok(())
    })
}

/// A fixed-width column stored in canonical [`Scalar`] type `T`.
pub(crate) struct Fixed<T: Scalar + Default> {
    kind: Box<dyn Plain<T>>,
    flags: PlainFlags,
    batch: FixedBatch<T>,
    unused_spare: Option<Vec<T>>,
    pending_reserve: usize,
    nullable_plain: Vec<T>,
    scratch: Scratch,
    data_type: IrType,
    convert: fn(IrBuf<T>) -> RawBuf,
}

impl<T: Scalar + Default> Fixed<T> {
    pub(crate) fn new(
        kind: impl Plain<T>,
        data_type: IrType,
        convert: fn(IrBuf<T>) -> RawBuf,
    ) -> Self {
        let flags = kind.flags();
        Self {
            kind: Box::new(kind),
            flags,
            batch: FixedBatch::Empty,
            unused_spare: None,
            pending_reserve: 0,
            nullable_plain: Vec::new(),
            scratch: Scratch::default(),
            data_type,
            convert,
        }
    }

    #[cfg(test)]
    fn owned_values(&self) -> &[T] {
        match &self.batch {
            FixedBatch::Owned(v) => v,
            FixedBatch::Empty | FixedBatch::Pooled(_) => &[],
            FixedBatch::ZeroCopy { .. } => panic!("expected Owned batch"),
        }
    }

    fn decode_fixed_dict(&self, page: &PageBuffer, n: usize) -> Result<FixedDict<T>> {
        #[cfg(target_endian = "little")]
        if Self::HAS_ZERO_COPY
            && self.flags.zero_copy_plain
            && let Some(byte_len) = n.checked_mul(size_of::<T>())
        {
            let raw = page.as_slice();
            if raw.len() >= byte_len
                && (n == 0 || (raw.as_ptr() as usize).is_multiple_of(align_of::<T>()))
            {
                return Ok(FixedDict {
                    values: FixedDictValues::Borrowed {
                        buf: page.clone(),
                        len: n,
                    },
                    lossy: None,
                });
            }
        }
        let mut values = Vec::new();
        let lossy = self.kind.decode_dictionary(page, n, &mut values)?;
        Ok(FixedDict {
            values: FixedDictValues::Owned(values),
            lossy,
        })
    }
}

impl<T: Scalar + Default> ValueDecoder for Fixed<T> {
    type Dict = FixedDict<T>;
    type Encoded<'a> = Indices<'a, FixedDict<T>>;
    type Other<'a> = FixedOther<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictCtl<'_>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        indices(encoding, section, dictionary, |page, n| {
            self.decode_fixed_dict(page, n)
        })
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FixedOther<'a>>> {
        self.kind.other(encoding, section)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        match &mut self.batch {
            FixedBatch::Owned(vec) => reserve(vec, rows),
            FixedBatch::Empty | FixedBatch::Pooled(_) | FixedBatch::ZeroCopy { .. } => {
                self.pending_reserve = self.pending_reserve.max(rows);
                Ok(())
            }
        }
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        match values {
            Values::Plain { data, pos } => {
                #[cfg(target_endian = "little")]
                if Self::HAS_ZERO_COPY
                    && self.flags.zero_copy_plain
                    && n > 0
                    && matches!(self.batch, FixedBatch::Empty | FixedBatch::Pooled(_))
                    && page.buf_mode != BufMode::Pack
                    && let Some(buffer) =
                        try_zero_copy_plain(page, data, pos, n, size_of::<T>(), align_of::<T>())?
                {
                    let spare = match std::mem::replace(&mut self.batch, FixedBatch::Empty) {
                        FixedBatch::Pooled(vec) => Some(vec),
                        _ => None,
                    };
                    self.batch = FixedBatch::ZeroCopy {
                        buffer,
                        len: n,
                        spare,
                    };
                    self.pending_reserve = 0;
                    return Ok(n);
                }
                let out = self.batch.ensure_owned(&mut self.pending_reserve, n)?;
                *pos += self.kind.decode(rest(data, *pos), n, out)?;
            }
            Values::Encoded(Indices { indices, dict }) => {
                if let Some(lossy) = &dict.lossy {
                    lossy.check_next(indices, n, &mut self.scratch.indices)?;
                }
                let out = self.batch.ensure_owned(&mut self.pending_reserve, n)?;
                decode_dict(indices, dict.values.as_slice(), n, out)?;
            }
            Values::Other(d) => {
                let out = self.batch.ensure_owned(&mut self.pending_reserve, n)?;
                self.kind.decode_other(d, n, out, &mut self.scratch)?;
            }
        }
        Ok(n)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        _page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let validity = slots.validity(slots.len)?;
        let out = self
            .batch
            .ensure_owned(&mut self.pending_reserve, slots.len)?;
        match values {
            Values::Plain { data, pos } => {
                *pos += self.kind.decode_spaced(rest(data, *pos), &validity, out)?;
            }
            Values::Encoded(Indices { indices, dict }) => {
                if let Some(lossy) = &dict.lossy {
                    lossy.check_next(indices, validity.valid_count(), &mut self.scratch.indices)?;
                }
                decode_dict_spaced(indices, dict.values.as_slice(), &validity, out)?;
            }
            Values::Other(d) => {
                let start = out.len();
                self.kind
                    .decode_other(d, slots.valid, out, &mut self.scratch)?;
                spread_in_place(out, start, &validity)?;
            }
        }
        Ok(slots.len)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        let out = self.batch.ensure_owned(&mut self.pending_reserve, n)?;
        out.resize(out.len() + n, T::default());
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        match values {
            Values::Plain { data, pos } => *pos += self.kind.skip(rest(data, *pos), n)?,
            Values::Encoded(Indices { indices, .. }) => indices.skip(n)?,
            Values::Other(d) => d.skip(n)?,
        }
        Ok(())
    }

    fn prepare_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        if matches!(self.batch, FixedBatch::Empty) {
            let vec = pool.take_vec::<T>(base_slot);
            if vec.capacity() > 0 {
                self.batch = FixedBatch::Pooled(vec);
            }
        }
    }

    fn release_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        if matches!(self.batch, FixedBatch::Pooled(_))
            && let FixedBatch::Pooled(vec) = std::mem::replace(&mut self.batch, FixedBatch::Empty)
            && let Some(spare) = MutRawBuf::from_vec(vec)
        {
            pool.put(base_slot, spare);
        }
        if let Some(vec) = self.unused_spare.take()
            && let Some(spare) = MutRawBuf::from_vec(vec)
        {
            pool.put(base_slot, spare);
        }
    }

    fn finish_ir(&mut self, len: usize, nulls: Option<Validity>) -> Result<IrColumn> {
        self.pending_reserve = 0;
        let storage = match std::mem::replace(&mut self.batch, FixedBatch::Empty) {
            FixedBatch::Empty => {
                debug_assert_eq!(len, 0);
                IrBuf::from_vec(Vec::new())
            }
            FixedBatch::Pooled(vec) => {
                debug_assert_eq!(len, 0);
                self.unused_spare = Some(vec);
                IrBuf::from_vec(Vec::new())
            }
            FixedBatch::ZeroCopy {
                buffer,
                len: zlen,
                spare,
            } => {
                debug_assert_eq!(zlen, len);
                self.unused_spare = spare;
                buffer.try_cast()?
            }
            FixedBatch::Owned(values) => {
                debug_assert_eq!(values.len(), len);
                IrBuf::from_vec(values)
            }
        };
        Ok(IrColumn::from_fixed(
            &self.data_type,
            (self.convert)(storage),
            0,
            len,
            nulls,
        )?)
    }

    fn supports_sparse_dict(&self) -> bool {
        cfg!(target_endian = "little") && Self::HAS_ZERO_COPY && self.flags.zero_copy_plain
    }

    fn resolve_sparse_dict(
        &mut self,
        pages: &mut crate::page::Pages,
        dict_header: &crate::page::DictionaryHeader,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<&[u8]>,
        cursor_out: Option<&mut Option<super::SparseDictCursor>>,
    ) -> Result<()> {
        if keys.is_empty() {
            return self.nulls(slots);
        }
        let width = size_of::<T>();
        let src = open_sparse_fixed_dict(pages, dict_header, keys, width)?;
        let avail = match &src {
            super::SparseDictCursor::Full(b) => b.as_slice(),
            super::SparseDictCursor::Stream(dp) => dp.avail(),
        };
        let out = self.batch.ensure_owned(&mut self.pending_reserve, slots)?;
        let start = out.len();
        #[cfg(target_endian = "little")]
        if Self::HAS_ZERO_COPY && self.flags.zero_copy_plain {
            for &k in keys {
                let off = (k as usize) * width;
                // SAFETY: `open_sparse_fixed_dict` verified `off + width <= avail.len()`,
                // and `T: Scalar` has no padding or invalid bit patterns.
                out.push(unsafe { avail.as_ptr().add(off).cast::<T>().read_unaligned() });
            }
        } else {
            for &k in keys {
                let off = (k as usize) * width;
                self.kind.decode_one(&avail[off..off + width], out)?;
            }
        }
        #[cfg(not(target_endian = "little"))]
        for &k in keys {
            let off = (k as usize) * width;
            self.kind.decode_one(&avail[off..off + width], out)?;
        }
        finalize_sparse_cursor(src, cursor_out)?;
        if let Some(bits) = slots_validity {
            let slots_spec = Slots {
                bits,
                len: slots,
                valid: keys.len(),
            };
            spread_in_place(out, start, &slots_spec.validity(slots)?)?;
        }
        Ok(())
    }

    fn gather_sparse_dict_cached(
        &mut self,
        pages: &mut crate::page::Pages,
        dictionary: &mut super::Dictionary,
        keys: &[u32],
        slots: usize,
        slots_validity: Option<&[u8]>,
    ) -> Result<()> {
        if keys.is_empty() {
            return self.nulls(slots);
        }
        let dict =
            DictCtl::new(dictionary, pages).get(|page, n| self.decode_fixed_dict(page, n))?;
        if let Some(lossy) = &dict.lossy {
            lossy.check(keys)?;
        }
        let dict_slice = dict.values.as_slice();
        let out = self.batch.ensure_owned(&mut self.pending_reserve, slots)?;
        let start = out.len();
        gather_dict_values(dict_slice, keys, out)?;
        if let Some(bits) = slots_validity {
            let slots_spec = Slots {
                bits,
                len: slots,
                valid: keys.len(),
            };
            spread_in_place(out, start, &slots_spec.validity(slots)?)?;
        }
        Ok(())
    }

    fn dictionary_column(
        &mut self,
        body: &PageBuffer,
        n: usize,
    ) -> Result<Option<(IrColumn, Option<Lossy>)>> {
        let out = self.batch.ensure_owned(&mut self.pending_reserve, n)?;
        let lossy = self.kind.decode_dictionary(body, n, out)?;
        Ok(Some((self.finish_ir(n, None)?, lossy)))
    }

    fn dictionary_indices_mut<'a, 'b>(
        values: &'b mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
    ) -> Option<&'b mut HybridDecoder<'a>> {
        match values {
            Values::Encoded(Indices { indices, .. }) => Some(indices),
            _ => None,
        }
    }

    fn select_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        match values {
            Values::Plain { data, pos } => {
                // Native PLAIN gathers across page boundaries even for dense
                // masks: the bulk fallback ends the output batch at one page.
                if !self.flags.gather_dense_plain
                    && ctx.sel.selected().saturating_mul(4) >= ctx.sel.len()
                {
                    return Ok(MaskedStep::Fallback);
                }
                let Some(width) = self.flags.fixed_width else {
                    return Ok(MaskedStep::Fallback);
                };
                self.batch
                    .ensure_owned(&mut self.pending_reserve, ctx.sel.selected())?;
                let sel = *ctx.sel;
                #[cfg(target_endian = "little")]
                let sel = if Self::HAS_FAST_PLAIN && ctx.nullable && self.flags.gather_dense_plain {
                    let mut sel = sel;
                    let leading = ctx.levels.skip_max_runs(sel.len())?;
                    if leading > 0 {
                        let prefix = if leading == sel.len() {
                            sel
                        } else {
                            sel.subslice(0, leading)
                        };
                        self.compact_non_null_plain(data, pos, &prefix, ctx.batch)?;
                        if leading == sel.len() {
                            return Ok(MaskedStep::Done(leading));
                        }
                        sel = sel.subslice(leading, sel.len() - leading);
                    }
                    if let Some(bounds) = sel.selected_bounds()
                        && sel.selected().saturating_mul(4) >= bounds.len()
                    {
                        let trailing = sel.len() - bounds.end;
                        let active = if bounds.len() == sel.len() {
                            sel
                        } else {
                            sel.subslice(bounds.start, bounds.len())
                        };
                        self.skip_nullable_plain(data, pos, ctx.levels, bounds.start)?;
                        self.compact_dense_nullable_plain(data, pos, &active, ctx)?;
                        self.skip_nullable_plain(data, pos, ctx.levels, trailing)?;
                        return Ok(MaskedStep::Done(ctx.sel.len()));
                    }
                    sel
                } else {
                    sel
                };
                let FixedBatch::Owned(out) = &mut self.batch else {
                    unreachable!()
                };
                let mut sink = FixedPlainSink {
                    kind: self.kind.as_ref(),
                    zero_copy_plain: self.flags.zero_copy_plain,
                    out,
                };
                let consumed_rows = select_plain_fixed(
                    ctx.nullable,
                    ctx.levels,
                    data,
                    pos,
                    width,
                    &sel,
                    ctx.scratch,
                    ctx.batch,
                    &mut sink,
                )?;
                let consumed_rows = ctx.sel.len() - sel.len() + consumed_rows;
                Ok(MaskedStep::Done(consumed_rows))
            }
            Values::Encoded(Indices { indices, dict }) => {
                let dict_values = dict.values.as_slice();
                let out = self
                    .batch
                    .ensure_owned(&mut self.pending_reserve, ctx.sel.selected())?;
                let consumed_rows = if let Some(lossy) = dict.lossy.as_ref() {
                    select_dict_lossy(ctx, indices, dict_values, lossy, out)?
                } else {
                    select_dict_runs(ctx, indices, out, |idx, words, off, len, known, out| {
                        select_dict_dense_counted(idx, dict_values, words, off, len, known, out)
                    })?
                };
                Ok(MaskedStep::Done(consumed_rows))
            }
            Values::Other(values) if Self::HAS_FAST_PLAIN && self.flags.select_other => {
                self.select_other(
                    ctx.nullable,
                    ctx.levels,
                    values,
                    ctx.sel,
                    ctx.scratch,
                    ctx.batch,
                )?;
                Ok(MaskedStep::Done(ctx.sel.len()))
            }
            Values::Other(_) => Ok(MaskedStep::Fallback),
        }
    }

    fn decode_masked<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        mask: &ValueMask<'_>,
        ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        let sel_vals = mask.vals.selected();
        if sel_vals == 0 {
            let total_vals = mask.vals.len();
            if total_vals > 0 {
                self.skip(values, total_vals)?;
            }
            if let Some(slots) = mask.slots.as_ref() {
                self.nulls(slots.len)?;
                ctl.batch.null(slots.len);
            }
            return Ok(MaskedStep::Done(0));
        }
        match values {
            Values::Plain { .. } => {
                if (!self.flags.gather_dense_plain && sel_vals.saturating_mul(4) >= mask.vals.len())
                    || self.flags.fixed_width.is_none()
                {
                    return Ok(MaskedStep::Fallback);
                }
            }
            Values::Other(_) if !self.flags.select_other => return Ok(MaskedStep::Fallback),
            _ => {}
        }
        let out_slots = mask.slots.as_ref().map_or(sel_vals, |s| s.len);
        let start = match &self.batch {
            FixedBatch::Empty | FixedBatch::Pooled(_) => 0,
            FixedBatch::ZeroCopy { len, .. } => *len,
            FixedBatch::Owned(v) => v.len(),
        };
        self.batch
            .ensure_owned(&mut self.pending_reserve, out_slots)?;
        let mut empty_levels = LevelDecoder::rle(&[], 0)?;
        let mut tmp_batch = Batch::default();
        let outcome = self.select_page(
            values,
            &mut SelectCtl {
                nullable: false,
                levels: &mut empty_levels,
                page: ctl.page,
                sel: &mask.vals,
                scratch: ctl.scratch,
                scratch_keys: ctl.scratch_keys,
                batch: &mut tmp_batch,
            },
        )?;
        let MaskedStep::Done(consumed_rows) = outcome else {
            return Ok(MaskedStep::Fallback);
        };
        debug_assert_eq!(consumed_rows, mask.vals.len());
        if let Some(slots) = mask.slots.as_ref() {
            let FixedBatch::Owned(out) = &mut self.batch else {
                unreachable!()
            };
            spread_in_place(out, start, &slots.validity(slots.len)?)?;
            ctl.batch.bits(slots.bits, slots.len, slots.valid);
        } else {
            ctl.batch.valid(sel_vals);
        }
        Ok(MaskedStep::Done(sel_vals))
    }

    fn supports_dict_select(&self) -> bool {
        true
    }

    fn eval_select_dict_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut DictSelectCtl<'_, '_>,
    ) -> Result<bool> {
        let Values::Encoded(Indices { indices, dict }) = values else {
            return Ok(false);
        };
        if dict.lossy.is_some() {
            return Ok(false);
        }
        let out = self.batch.ensure_owned(&mut self.pending_reserve, 0)?;
        filter_select_dict_rows(indices, dict.values.as_slice(), out, ctx)?;
        Ok(true)
    }
}

impl<T: Scalar + Default> Fixed<T> {
    /// Only 1-, 2-, 4-, and 8-byte canonical storage types implement dense
    /// PLAIN compaction or direct selective DELTA/BSS decoding.
    const HAS_FAST_PLAIN: bool = size_of::<T>() <= 8;

    /// Only 2-, 4-, and 8-byte native storage types support zero-copy PLAIN
    /// page slicing.
    const HAS_ZERO_COPY: bool = matches!(size_of::<T>(), 2 | 4 | 8);

    #[cfg(target_endian = "little")]
    fn skip_nullable_plain(
        &self,
        data: &[u8],
        pos: &mut usize,
        levels: &mut LevelDecoder<'_>,
        rows: usize,
    ) -> Result<()> {
        if rows != 0 {
            let values = levels.count_max(rows)?;
            *pos += self.kind.skip(rest(data, *pos), values)?;
        }
        Ok(())
    }

    #[cfg(target_endian = "little")]
    fn compact_non_null_plain(
        &mut self,
        data: &[u8],
        pos: &mut usize,
        sel: &MaskSlice<'_>,
        batch: &mut Batch,
    ) -> Result<()> {
        let out = self
            .batch
            .ensure_owned(&mut self.pending_reserve, sel.selected())?;
        let bytes = self
            .kind
            .decode_compacted(rest(data, *pos), &sel.bit_chunks(), out)?
            .expect("native PLAIN decoder supports compaction");
        *pos += bytes;
        batch.valid(sel.selected());
        Ok(())
    }

    #[cfg(target_endian = "little")]
    fn compact_dense_nullable_plain(
        &mut self,
        data: &[u8],
        pos: &mut usize,
        sel: &MaskSlice<'_>,
        ctx: &mut SelectCtl<'_, '_>,
    ) -> Result<()> {
        ctx.scratch.truncate(0);
        let nulls = ctx.levels.decode_validity(sel.len(), ctx.scratch)?;
        if nulls == 0 {
            return self.compact_non_null_plain(data, pos, sel, ctx.batch);
        }
        let out = self
            .batch
            .ensure_owned(&mut self.pending_reserve, sel.selected())?;
        if nulls == sel.len() {
            out.resize(out.len() + sel.selected(), T::default());
            ctx.batch.null(sel.selected());
            return Ok(());
        }
        let bits = ctx.scratch.as_slice();
        let validity = Mask::try_new(bits, 0, sel.len())?;
        let scratch = &mut self.nullable_plain;
        scratch.clear();
        *pos += self
            .kind
            .decode_spaced(rest(data, *pos), &validity, scratch)?;
        compact_copy_into(scratch, &sel.bit_chunks(), out);
        append_selected_validity_mask(sel, bits, ctx.batch);
        Ok(())
    }

    #[inline(never)]
    fn select_other(
        &mut self,
        nullable: bool,
        levels: &mut LevelDecoder<'_>,
        values: &mut FixedOther<'_>,
        sel: &MaskSlice<'_>,
        scratch: &mut BitBufferBuilder,
        batch: &mut Batch,
    ) -> Result<()> {
        let out = self
            .batch
            .ensure_owned(&mut self.pending_reserve, sel.selected())?;
        let nullable = if nullable {
            probe_nullable_all_valid(levels, sel.len())?
        } else {
            false
        };
        if self
            .kind
            .select_other_direct(nullable, levels, values, sel, scratch, batch, out)?
        {
            return Ok(());
        }
        let bounds = sel.selected_bounds().expect("nonempty page selection");
        skip_other_rows(nullable, levels, values, bounds.start)?;
        let len = bounds.len();
        let nulls = if nullable {
            scratch.truncate(0);
            levels.decode_validity(len, scratch)?
        } else {
            0
        };
        let valid = len - nulls;
        if valid == 0 {
            out.resize(out.len() + sel.selected(), T::default());
            batch.null(sel.selected());
        } else if nulls == 0 && sel.selected() == len {
            self.kind
                .decode_other(values, valid, out, &mut self.scratch)?;
            batch.valid(len);
        } else {
            debug_assert!(self.flags.compact_simd);
            let scratch_vals = &mut self.nullable_plain;
            scratch_vals.clear();
            self.kind
                .decode_other(values, valid, scratch_vals, &mut self.scratch)?;
            if nulls == 0 {
                self.kind
                    .compact_values_into(scratch_vals, sel, bounds.start, sel.selected(), out);
                batch.valid(sel.selected());
            } else {
                let bits = scratch.as_slice();
                spread_in_place(scratch_vals, 0, &Mask::try_new(bits, 0, len)?)?;
                self.kind
                    .compact_values_into(scratch_vals, sel, bounds.start, sel.selected(), out);
                append_selected_validity_bits(sel, bounds.start, len, bits, batch);
            }
        }
        skip_other_rows(nullable, levels, values, sel.len() - bounds.end)
    }
}

/// Chunk size for L1-resident nullable `BYTE_STREAM_SPLIT` selective decoding.
const BSS_SELECT_CHUNK: usize = 256;

/// Decodes selected native `BYTE_STREAM_SPLIT` values directly via sparse
/// per-plane byte gather (`<= 12.5%`) or L1-hot SIMD transpose + compaction.
fn select_bss_native<T: PlainValue + CompactPrimitive + Default>(
    split: &mut ByteStreamSplitDecoder<'_>,
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    out: &mut Vec<T>,
) -> Result<()> {
    let bounds = sel.selected_bounds().expect("nonempty page selection");
    if !nullable {
        if bounds.start > 0 {
            split.skip(bounds.start)?;
        }
        split.select_dense_into(
            sel.words(),
            sel.bit_offset() + bounds.start,
            bounds.len(),
            sel.selected(),
            out,
        )?;
        batch.valid(sel.selected());
        let trailing = sel.len() - bounds.end;
        if trailing > 0 {
            split.skip(trailing)?;
        }
        return Ok(());
    }
    select_bss_nullable(split, levels, sel, scratch, batch, out)
}

/// L1-resident chunked selective decoder for nullable native `BYTE_STREAM_SPLIT`
/// columns, skipping dead chunks and using sparse per-plane gather on sparse
/// dense selections.
fn select_bss_nullable<T: PlainValue + CompactPrimitive + Default>(
    split: &mut ByteStreamSplitDecoder<'_>,
    levels: &mut LevelDecoder<'_>,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    out: &mut Vec<T>,
) -> Result<()> {
    let bounds = sel.selected_bounds().expect("nonempty page selection");
    if bounds.start > 0 {
        let valid = levels.count_max(bounds.start)?;
        if valid > 0 {
            split.skip(valid)?;
        }
    }

    let mut tmp = [T::default(); BSS_SELECT_CHUNK];
    let mut row = bounds.start;
    while row < bounds.end {
        let k = (bounds.end - row).min(BSS_SELECT_CHUNK);
        let nw = k.div_ceil(64);
        let mut swords = [0u64; BSS_SELECT_CHUNK / 64];
        let mut slens = [0usize; BSS_SELECT_CHUNK / 64];
        let mut chunk_sel = 0usize;
        for wi in 0..nw {
            let hlen = (k - wi * 64).min(64);
            let (raw, _) = sel.word_at(row + wi * 64);
            let w = if hlen == 64 {
                raw
            } else {
                raw & low_bits(hlen as u32)
            };
            swords[wi] = w;
            slens[wi] = hlen;
            chunk_sel += w.count_ones() as usize;
        }
        if chunk_sel == 0 {
            let valid = levels.count_max(k)?;
            if valid > 0 {
                split.skip(valid)?;
            }
            row += k;
            continue;
        }
        scratch.truncate(0);
        let nulls = levels.decode_validity(k, scratch)?;
        if nulls == 0 {
            split.select_dense_into(&swords[..nw], 0, k, chunk_sel, out)?;
            batch.valid(chunk_sel);
        } else if nulls == k {
            out.resize(out.len() + chunk_sel, T::default());
            batch.null(chunk_sel);
        } else {
            let valid = k - nulls;
            let vbits = scratch.as_slice();
            let mut vwords = [0u64; BSS_SELECT_CHUNK / 64];
            let mut dense_sel = [0u64; BSS_SELECT_CHUNK / 64];
            let mut dense_selected = 0usize;
            let mut valid_base = 0usize;
            for wi in 0..nw {
                let hlen = slens[wi];
                let vmask = if hlen == 64 {
                    u64::MAX
                } else {
                    low_bits(hlen as u32)
                };
                let vw = read_u64_le(vbits, wi * 8) & vmask;
                vwords[wi] = vw;
                let mut sv = swords[wi] & vw;
                while sv != 0 {
                    let bit = sv.trailing_zeros();
                    sv &= sv - 1;
                    let d_idx = valid_base + (vw & ((1u64 << bit) - 1)).count_ones() as usize;
                    dense_sel[d_idx / 64] |= 1u64 << (d_idx % 64);
                    dense_selected += 1;
                }
                valid_base += vw.count_ones() as usize;
            }
            debug_assert_eq!(valid_base, valid);
            if dense_selected == 0 {
                split.skip(valid)?;
                out.resize(out.len() + chunk_sel, T::default());
                batch.null(chunk_sel);
            } else {
                split.select_dense_map_slice(
                    &dense_sel,
                    0,
                    valid,
                    dense_selected,
                    &mut tmp[..dense_selected],
                    |v| v,
                )?;
                let mut t = 0usize;
                for wi in 0..nw {
                    let mut sw = swords[wi];
                    if sw == 0 {
                        continue;
                    }
                    let vw = vwords[wi];
                    let mut packed = 0u64;
                    let mut cnt = 0usize;
                    while sw != 0 {
                        let bit = sw.trailing_zeros();
                        sw &= sw - 1;
                        if (vw >> bit) & 1 != 0 {
                            out.push(tmp[t]);
                            t += 1;
                            packed |= 1u64 << cnt;
                        } else {
                            out.push(T::default());
                        }
                        cnt += 1;
                    }
                    batch.append_word(packed, cnt);
                }
                debug_assert_eq!(t, dense_selected);
            }
        }
        row += k;
    }

    let trailing = sel.len() - bounds.end;
    if trailing > 0 {
        let valid = levels.count_max(trailing)?;
        if valid > 0 {
            split.skip(valid)?;
        }
    }
    Ok(())
}

/// Appends elements of `values` selected by `sel[offset..offset + values.len()]`
/// into `out` via branchless SIMD compress-store compaction (with 8 extra slack
/// slots reserved so wide stores run on every full 64-element block).
#[inline]
fn compact_primitive_slice<T: CompactPrimitive>(
    values: &[T],
    sel: &MaskSlice<'_>,
    offset: usize,
    selected: usize,
    out: &mut Vec<T>,
) {
    if selected == 0 {
        return;
    }
    out.reserve(selected + 8);
    let spare = out.spare_capacity_mut();
    let spare_cap = spare.len();
    let mut dst = spare.as_mut_ptr().cast::<T>();
    let mut written = 0usize;
    let (blocks, tail) = values.as_chunks::<64>();
    for (bi, block) in blocks.iter().enumerate() {
        let (w, _) = sel.word_at(offset + bi * 64);
        if w == 0 {
            continue;
        }
        // SAFETY: `block` has 64 elements, `dst` lives in `out`'s spare
        // capacity (disjoint from `values`), and `spare_cap - written` retains
        // at least the remaining selected count plus 8 slack slots.
        let n = unsafe { T::compact_chunk_into(block, w, dst, spare_cap - written) };
        // SAFETY: `written + n <= selected <= spare_cap`.
        dst = unsafe { dst.add(n) };
        written += n;
    }
    if !tail.is_empty() {
        let w = sel.word_at(offset + blocks.len() * 64).0 & low_bits(tail.len() as u32);
        if w != 0 {
            // SAFETY: `w` has zero bits at positions `>= tail.len()`, `dst` is
            // disjoint from `tail`, and `spare_cap - written` covers `w.count_ones()`.
            let n = unsafe { T::compact_chunk_into(tail, w, dst, spare_cap - written) };
            written += n;
        }
    }
    debug_assert_eq!(written, selected);
    // SAFETY: `compact_chunk_into` initialized exactly `written` elements.
    unsafe { out.set_len(out.len() + written) };
}

trait PlainSelectSink {
    fn compact(&mut self, input: &[u8], mask: &IrBitChunks<'_>) -> Result<Option<usize>>;
    fn emit_dense_word(
        &mut self,
        data: &[u8],
        base: usize,
        row: usize,
        bits: u64,
        width: usize,
    ) -> Result<()>;
    fn emit_nullable_word(
        &mut self,
        block: &[u8],
        w: u64,
        v_word: u64,
        width: usize,
    ) -> Result<(u64, usize)>;
}

struct FixedPlainSink<'a, T: Scalar + Default> {
    kind: &'a dyn Plain<T>,
    zero_copy_plain: bool,
    out: &'a mut Vec<T>,
}

impl<T: Scalar + Default> FixedPlainSink<'_, T> {
    #[inline(always)]
    fn push_raw(&mut self, slice: &[u8]) -> Result<()> {
        #[cfg(target_endian = "little")]
        if self.zero_copy_plain {
            debug_assert_eq!(slice.len(), size_of::<T>());
            // SAFETY: caller passes `width == size_of::<T>()` bytes in bounds
            // when `zero_copy_plain` is true, and `T: Scalar` has no padding or
            // invalid bit patterns.
            self.out
                .push(unsafe { slice.as_ptr().cast::<T>().read_unaligned() });
            return Ok(());
        }
        self.kind.decode_one(slice, self.out)
    }
}

impl<T: Scalar + Default> PlainSelectSink for FixedPlainSink<'_, T> {
    fn compact(&mut self, input: &[u8], mask: &IrBitChunks<'_>) -> Result<Option<usize>> {
        self.kind.decode_compacted(input, mask, self.out)
    }

    fn emit_dense_word(
        &mut self,
        data: &[u8],
        base: usize,
        row: usize,
        mut bits: u64,
        width: usize,
    ) -> Result<()> {
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = base + (row + bit) * width;
            self.push_raw(&data[off..off + width])?;
        }
        Ok(())
    }

    fn emit_nullable_word(
        &mut self,
        block: &[u8],
        mut bits: u64,
        v_word: u64,
        width: usize,
    ) -> Result<(u64, usize)> {
        let mut out_valid_word = 0u64;
        let mut out_count = 0usize;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if ((v_word >> bit) & 1) == 0 {
                self.out.push(T::default());
            } else {
                let dense_idx = (v_word & ((1u64 << bit) - 1)).count_ones() as usize;
                let off = dense_idx * width;
                self.push_raw(&block[off..off + width])?;
                out_valid_word |= 1u64 << out_count;
            }
            out_count += 1;
        }
        Ok((out_valid_word, out_count))
    }
}

struct BytesPlainSink<'a> {
    out: &'a mut Vec<u8>,
}

impl PlainSelectSink for BytesPlainSink<'_> {
    fn compact(&mut self, _input: &[u8], _mask: &IrBitChunks<'_>) -> Result<Option<usize>> {
        Ok(None)
    }

    fn emit_dense_word(
        &mut self,
        data: &[u8],
        base: usize,
        row: usize,
        mut bits: u64,
        width: usize,
    ) -> Result<()> {
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let off = base + (row + bit) * width;
            self.out.extend_from_slice(&data[off..off + width]);
        }
        Ok(())
    }

    fn emit_nullable_word(
        &mut self,
        block: &[u8],
        mut bits: u64,
        v_word: u64,
        width: usize,
    ) -> Result<(u64, usize)> {
        let mut out_valid_word = 0u64;
        let mut out_count = 0usize;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            if ((v_word >> bit) & 1) == 0 {
                self.out.resize(self.out.len() + width, 0);
            } else {
                let dense_idx = (v_word & ((1u64 << bit) - 1)).count_ones() as usize;
                let off = dense_idx * width;
                self.out.extend_from_slice(&block[off..off + width]);
                out_valid_word |= 1u64 << out_count;
            }
            out_count += 1;
        }
        Ok((out_valid_word, out_count))
    }
}

/// Selects fixed-width PLAIN values, using bulk compaction for native
/// values in all-valid spans and word-batched scalar gathering otherwise.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared PLAIN selection reusing chunk scratch buffers"
)]
fn select_plain_fixed(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    data: &[u8],
    pos: &mut usize,
    width: usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    sink: &mut dyn PlainSelectSink,
) -> Result<usize> {
    let total = sel.len();
    if !nullable {
        #[cfg(target_endian = "little")]
        if let Some(bytes) = sink.compact(rest(data, *pos), &sel.bit_chunks())? {
            *pos += bytes;
            batch.valid(sel.selected());
            return Ok(total);
        }
        let total_bytes = fixed_len(rest(data, *pos), total, width)?;
        let base = *pos;
        let mut row = 0usize;
        while row < total {
            let (bits, w_len) = sel.word_at(row);
            if bits != 0 {
                sink.emit_dense_word(data, base, row, bits, width)?;
            }
            row += w_len;
        }
        *pos = base + total_bytes;
        batch.valid(sel.selected());
        return Ok(total);
    }

    let mut row = 0usize;
    while row < total {
        let mut zero_rows = 0usize;
        while row + zero_rows < total {
            let (w, w_len) = sel.word_at(row + zero_rows);
            if w != 0 {
                break;
            }
            zero_rows += w_len;
        }
        if zero_rows > 0 {
            let valid = levels.count_max(zero_rows)?;
            if valid > 0 {
                *pos += fixed_len(rest(data, *pos), valid, width)?;
            }
            row += zero_rows;
            if row >= total {
                break;
            }
        }

        let (w, w_len) = sel.word_at(row);
        debug_assert!(w != 0 && w_len > 0);
        scratch.truncate(0);
        let nulls = levels.decode_validity(w_len, scratch)?;
        if nulls == 0 {
            let mask = w.to_le_bytes();
            let chunks = IrBitChunks::new(&mask, 0, w_len);
            if let Some(bytes) = sink.compact(rest(data, *pos), &chunks)? {
                *pos += bytes;
                batch.valid(w.count_ones() as usize);
                row += w_len;
                continue;
            }
        }
        let v_word = if nulls == 0 {
            low_bits(w_len as u32)
        } else if nulls == w_len {
            0
        } else {
            read_u64_le(scratch.as_slice(), 0) & low_bits(w_len as u32)
        };
        let valid = v_word.count_ones() as usize;
        let block_bytes = fixed_len(rest(data, *pos), valid, width)?;
        let block = &data[*pos..*pos + block_bytes];

        let (out_valid_word, out_count) = sink.emit_nullable_word(block, w, v_word, width)?;
        batch.append_word(out_valid_word, out_count);
        *pos += block_bytes;
        row += w_len;
    }
    Ok(total)
}

/// Booleans, PLAIN (bit-packed) or `RLE`.
pub(crate) struct Bool {
    values: BitBufferBuilder,
    /// The valid values of a page with nulls, before they are spread.
    dense: BitBufferBuilder,
}

impl Bool {
    pub(crate) fn new() -> Self {
        Self {
            values: BitBufferBuilder::new(0),
            dense: BitBufferBuilder::new(0),
        }
    }
}

/// Appends `n` booleans of `values` to `out`.
fn decode_bools(
    values: &mut Values<'_, RleBoolDecoder<'_>, Never>,
    n: usize,
    out: &mut BitBufferBuilder,
) -> Result<()> {
    match values {
        Values::Plain { data, pos } => *pos = plain::decode_bool(data, *pos, n, out)?,
        Values::Encoded(decoder) => {
            decoder.decode(n, out)?;
        }
        Values::Other(never) => never.absurd(),
    }
    Ok(())
}

impl ValueDecoder for Bool {
    /// Booleans have no dictionary encoding here.
    type Dict = ();
    type Encoded<'a> = RleBoolDecoder<'a>;
    /// Booleans have no DELTA encoding nor BYTE_STREAM_SPLIT.
    type Other<'a> = Never;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        _dictionary: DictCtl<'_>,
    ) -> Option<Result<RleBoolDecoder<'a>>> {
        // A page of nulls only may have no values at all, not even the
        // length of the runs
        (encoding == Encoding::RLE).then(|| {
            RleBoolDecoder::new(match section {
                [] => &[0; 4],
                s => s,
            })
        })
    }

    fn other(&self, _encoding: Encoding, _section: &[u8]) -> Option<Result<Never>> {
        None
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.values.reserve(rows);
        Ok(())
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, RleBoolDecoder<'a>, Never>,
        _page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        decode_bools(values, n, &mut self.values)?;
        Ok(n)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, RleBoolDecoder<'a>, Never>,
        _page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        self.dense.truncate(0);
        decode_bools(values, slots.valid, &mut self.dense)?;
        deposit_bits(self.dense.as_slice(), slots, &mut self.values)?;
        Ok(slots.len)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.values.append_n(n, false);
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, RleBoolDecoder<'a>, Never>,
        n: usize,
    ) -> Result<()> {
        match values {
            Values::Plain { data, pos } => {
                *pos = pos
                    .checked_add(n)
                    .filter(|&end| end.div_ceil(8) <= data.len())
                    .ok_or_else(|| eof(n, 1, data.len()))?;
            }
            Values::Encoded(decoder) => decoder.skip(n)?,
            Values::Other(never) => never.absurd(),
        }
        Ok(())
    }

    fn prepare_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        if self.values.is_empty() && self.values.capacity() == 0 {
            let buf = pool.take_vec::<u8>(base_slot);
            if buf.capacity() > 0 {
                self.values = BitBufferBuilder::from_vec(buf);
            }
        }
    }

    fn release_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        if self.values.is_empty() {
            let (buf, _) = std::mem::take(&mut self.values).finish();
            if let Some(spare) = MutRawBuf::from_vec(buf) {
                pool.put(base_slot, spare);
            }
        }
    }

    fn finish_ir(&mut self, len: usize, nulls: Option<Validity>) -> Result<IrColumn> {
        let (values, written) = std::mem::take(&mut self.values).finish();
        debug_assert_eq!(written, len);
        Ok(IrColumn::from_bool(
            RawBuf::from_vec(values),
            0,
            len,
            nulls,
        )?)
    }
}

/// Appends one bit per slot of `slots` to `out`: the next bit of `dense`
/// (from bit 0) at a valid slot, unset at a null one.
fn deposit_bits(dense: &[u8], slots: &Slots<'_>, out: &mut BitBufferBuilder) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if par1_kernel::cpu::has_fast_bmi2() {
        // SAFETY: BMI2 is available
        return unsafe { deposit_bits_bmi2(dense, slots, out) };
    }
    deposit_bits_with(dense, slots, out, deposit_nibbles)
}

/// [`deposit_bits`] with one `pdep` per mixed word.
///
/// # Safety
///
/// BMI2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn deposit_bits_bmi2(
    dense: &[u8],
    slots: &Slots<'_>,
    out: &mut BitBufferBuilder,
) -> Result<()> {
    deposit_bits_with(dense, slots, out, |src, word| {
        std::arch::x86_64::_pdep_u64(src, word)
    })
}

/// The low bits of `src` deposited at the set bits of `word`, in order, a
/// nibble at a time.
#[inline(always)]
fn deposit_nibbles(src: u64, word: u64) -> u64 {
    let (mut bits, mut taken) = (0u64, 0);
    for n in 0..16 {
        let m = (word >> (4 * n)) & 0xF;
        // `taken` is at most the 60 set bits before the last nibble
        let s = (src >> taken) & 0xF;
        bits |= u64::from(EXPAND4[((m << 4) | s) as usize]) << (4 * n);
        taken += m.count_ones();
    }
    bits
}

/// [`deposit_bits`] with `deposit(src, word)` for a mixed word: the low bits
/// of `src` at the set bits of `word`, in order.
#[inline(always)]
fn deposit_bits_with(
    dense: &[u8],
    slots: &Slots<'_>,
    out: &mut BitBufferBuilder,
    deposit: impl Fn(u64, u64) -> u64,
) -> Result<()> {
    let chunks = IrBitChunks::new(slots.bits, 0, slots.len);
    let tail =
        (chunks.remainder_len() != 0).then(|| (chunks.remainder_bits(), chunks.remainder_len()));
    out.try_append_with(slots.len, |mut dst, lead| {
        let mut k = 0;
        let mut carry = 0;
        for (word, width) in chunks.iter().map(|w| (w, 64)).chain(tail) {
            let ones = word.count_ones() as usize;
            let deposited = if ones == width {
                bits_at(dense, k) & low_bits(width as u32)
            } else if ones == 0 {
                0
            } else {
                deposit(bits_at(dense, k), word)
            };
            let (bytes, rest) = dst.split_at_mut(dst.len().min(8));
            let packed = (deposited << lead) | carry;
            bytes.copy_from_slice(&packed.to_le_bytes()[..bytes.len()]);
            dst = rest;
            carry = if lead == 0 {
                0
            } else {
                deposited >> (64 - lead)
            };
            k += ones;
        }
        if let Some(last) = dst.first_mut() {
            *last = carry as u8;
        }
        Ok(())
    })
}

/// The 64 bits of `data` from bit `at` on, zeros past its end.
#[inline]
fn bits_at(data: &[u8], at: usize) -> u64 {
    let word = |byte: usize| read_u64_le(data, byte);
    let (byte, shift) = (at / 8, at % 8);
    match shift {
        0 => word(byte),
        s => (word(byte) >> s) | (word(byte + 8) << (64 - s)),
    }
}

/// Entry `m << 4 | s` deposits the low bits of `s` at the set bits of the
/// nibble `m`, in order.
static EXPAND4: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let (m, s) = (i >> 4, i & 0xF);
        let (mut j, mut next, mut out) = (0, 0, 0);
        while j < 4 {
            if (m >> j) & 1 != 0 {
                out |= ((s >> next) & 1) << j;
                next += 1;
            }
            j += 1;
        }
        t[i] = out as u8;
        i += 1;
    }
    t
};

/// The bytes of values a `FixedSizeBinary` batch holds by default, besides
/// one value: 2 GiB, the most a `Utf8` or `Binary` batch holds (its 32-bit
/// offsets) and the most one page may decompress to, so that a column of
/// values of any usual width is never cut short of the batch size.
pub(crate) const FIXED_BINARY_BATCH_BYTES: usize = MAX_PAGE_LEN;

/// The most bytes a read of fixed-size binaries reserves before decoding
/// them: beyond, the buffer grows with the values decoded.
const MAX_RESERVE_BYTES: usize = 1 << 24;

/// `FIXED_LEN_BYTE_ARRAY` values as a `FixedSizeBinary` array.
pub(crate) struct FixedBinary {
    width: usize,
    data_type: IrType,
    values: Vec<u8>,
    /// The most bytes of values in a batch, besides one value.
    max_bytes: usize,
}

impl FixedBinary {
    /// The family of values of `width` bytes, at least 1.
    pub(crate) fn new(width: usize, data_type: IrType) -> Self {
        Self::with_max_bytes(width, data_type, FIXED_BINARY_BATCH_BYTES)
    }

    /// The family whose batches hold at most `max_bytes` bytes of values,
    /// and at least one value.
    pub(crate) fn with_max_bytes(width: usize, data_type: IrType, max_bytes: usize) -> Self {
        Self {
            width,
            data_type,
            values: Vec::new(),
            max_bytes,
        }
    }

    fn bytes(&self, n: usize) -> Result<usize> {
        n.checked_mul(self.width).ok_or_else(|| {
            ParquetError::general_fmt(format_args!("{n} values of {} bytes", self.width))
        })
    }
}

impl ValueDecoder for FixedBinary {
    type Dict = Vec<u8>;
    type Encoded<'a> = Indices<'a, Vec<u8>>;
    type Other<'a> = FlbaValues<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictCtl<'_>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        indices(encoding, section, dictionary, |page, n| {
            let mut dict = Vec::new();
            plain::decode_fixed_binary(page.as_slice(), n, self.width, &mut dict)?;
            Ok(dict)
        })
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<FlbaValues<'a>>> {
        FlbaValues::new(encoding, section, self.width)
    }

    fn max_rows(&self) -> usize {
        (self.max_bytes / self.width).max(1)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        let bytes = rows.saturating_mul(self.width).min(MAX_RESERVE_BYTES);
        reserve(&mut self.values, bytes)
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        _page: &PageCtl<'_>,
        n: usize,
    ) -> Result<usize> {
        match values {
            Values::Plain { data, pos } => {
                *pos +=
                    plain::decode_fixed_binary(rest(data, *pos), n, self.width, &mut self.values)?;
            }
            Values::Encoded(Indices { indices, dict }) => {
                decode_dict_fixed(indices, dict, self.width, n, &mut self.values)?;
            }
            Values::Other(d) => d.decode_fixed(n, self.width, &mut self.values)?,
        }
        Ok(n)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtl<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let start = self.values.len();
        self.dense(values, page, slots.valid)?;
        let null_bytes = self.bytes(slots.len - slots.valid)?;
        reserve(&mut self.values, null_bytes)?;
        spread_fixed(&mut self.values, start, self.width, slots);
        Ok(slots.len)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        let bytes = self.bytes(n)?;
        reserve(&mut self.values, bytes)?;
        self.values.resize(self.values.len() + bytes, 0);
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        match values {
            Values::Plain { data, pos } => *pos += fixed_len(rest(data, *pos), n, self.width)?,
            Values::Encoded(Indices { indices, .. }) => indices.skip(n)?,
            Values::Other(d) => d.skip(n)?,
        }
        Ok(())
    }

    fn prepare_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        if self.values.is_empty() && self.values.capacity() == 0 {
            let buf = pool.take_vec::<u8>(base_slot);
            if buf.capacity() > 0 {
                self.values = buf;
            }
        }
    }

    fn release_pool(&mut self, pool: &mut BufPool, base_slot: usize) {
        if self.values.is_empty()
            && let Some(spare) = MutRawBuf::from_vec(std::mem::take(&mut self.values))
        {
            pool.put(base_slot, spare);
        }
    }

    fn finish_ir(&mut self, len: usize, nulls: Option<Validity>) -> Result<IrColumn> {
        let values = RawBuf::from_vec(std::mem::take(&mut self.values));
        Ok(IrColumn::from_fixed(
            &self.data_type,
            values,
            0,
            len,
            nulls,
        )?)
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
        self.max_bytes = FIXED_BINARY_BATCH_BYTES;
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
        self.max_bytes = saved;
        res
    }

    fn select_page<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        ctx: &mut SelectCtl<'_, '_>,
    ) -> Result<MaskedStep> {
        let width = self.width;
        match values {
            Values::Plain { data, pos } => {
                if ctx.sel.selected().saturating_mul(4) >= ctx.sel.len() {
                    return Ok(MaskedStep::Fallback);
                }
                let bytes = self.bytes(ctx.sel.selected())?;
                reserve(&mut self.values, bytes)?;
                let mut sink = BytesPlainSink {
                    out: &mut self.values,
                };
                let consumed_rows = select_plain_fixed(
                    ctx.nullable,
                    ctx.levels,
                    data,
                    pos,
                    width,
                    ctx.sel,
                    ctx.scratch,
                    ctx.batch,
                    &mut sink,
                )?;
                Ok(MaskedStep::Done(consumed_rows))
            }
            Values::Encoded(Indices { indices, dict }) => {
                let dict_len = dict.len() / width;
                let bytes = self.bytes(ctx.sel.selected())?;
                reserve(&mut self.values, bytes)?;
                let out = &mut self.values;
                let consumed_rows = select_dict_indices_all(ctx, indices, dict_len, |key| {
                    match key {
                        None => out.resize(out.len() + width, 0),
                        Some(k) => {
                            let off = (k as usize) * width;
                            out.extend_from_slice(&dict[off..off + width]);
                        }
                    }
                    Ok(())
                })?;
                Ok(MaskedStep::Done(consumed_rows))
            }
            Values::Other(_) => Ok(MaskedStep::Fallback),
        }
    }

    fn decode_masked<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        mask: &ValueMask<'_>,
        ctl: &mut DecodeCtl<'_>,
    ) -> Result<MaskedStep> {
        let sel_vals = mask.vals.selected();
        if sel_vals == 0 {
            let total_vals = mask.vals.len();
            if total_vals > 0 {
                self.skip(values, total_vals)?;
            }
            if let Some(slots) = mask.slots.as_ref() {
                self.nulls(slots.len)?;
                ctl.batch.null(slots.len);
            }
            return Ok(MaskedStep::Done(0));
        }
        match values {
            Values::Plain { .. } if sel_vals.saturating_mul(4) >= mask.vals.len() => {
                return Ok(MaskedStep::Fallback);
            }
            Values::Other(_) => return Ok(MaskedStep::Fallback),
            _ => {}
        }
        let width = self.width;
        let out_slots = mask.slots.as_ref().map_or(sel_vals, |s| s.len);
        let bytes = self.bytes(out_slots)?;
        reserve(&mut self.values, bytes)?;
        let start = self.values.len();
        let mut empty_levels = LevelDecoder::rle(&[], 0)?;
        let mut tmp_batch = Batch::default();
        let outcome = self.select_page(
            values,
            &mut SelectCtl {
                nullable: false,
                levels: &mut empty_levels,
                page: ctl.page,
                sel: &mask.vals,
                scratch: ctl.scratch,
                scratch_keys: ctl.scratch_keys,
                batch: &mut tmp_batch,
            },
        )?;
        let MaskedStep::Done(consumed_rows) = outcome else {
            return Ok(MaskedStep::Fallback);
        };
        debug_assert_eq!(consumed_rows, mask.vals.len());
        if let Some(slots) = mask.slots.as_ref() {
            spread_fixed(&mut self.values, start, width, slots);
            ctl.batch.bits(slots.bits, slots.len, slots.valid);
        } else {
            ctl.batch.valid(sel_vals);
        }
        Ok(MaskedStep::Done(sel_vals))
    }
}

/// Spreads the dense values of `width` bytes at `values[start..]`, one per
/// valid slot of `slots`, to all the slots, zeros at the null ones, in
/// place from the back. The values must have room for all the slots.
fn spread_fixed(values: &mut Vec<u8>, start: usize, width: usize, slots: &Slots<'_>) {
    debug_assert_eq!(values.len() - start, slots.valid * width);
    values.resize(start + slots.len * width, 0);
    let out = &mut values[start..];
    let bit = |i: usize| {
        slots
            .bits
            .get(i / 8)
            .is_some_and(|&b| (b >> (i % 8)) & 1 != 0)
    };
    let mut src = slots.valid;
    // Dense value `k` is at or before slot `k`, so going from the last
    // slot, every dense value is read before its place is written
    for slot in (0..slots.len).rev() {
        let at = slot * width;
        if bit(slot) && src > 0 {
            src -= 1;
            if src != slot {
                out.copy_within(src * width..src * width + width, at);
            }
        } else {
            out[at..at + width].fill(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_native_plain_selection<P>(
        data_type: IrType,
        convert: fn(IrBuf<P>) -> RawBuf,
        value: impl Fn(usize) -> P,
    ) where
        P: Stored + Scalar + Default,
        P::PlainBytes: std::fmt::Debug + Eq + AsRef<[u8]>,
    {
        use arrow_buffer::BooleanBuffer;
        use par1_kernel::levels::DefLevelEncoder;

        use crate::selection::WindowSelection;

        const PAGE_ROWS: usize = 137;
        const ROWS: usize = 3 * PAGE_ROWS;
        for (nullable, null_percent, pattern) in [
            (false, 0, 0),
            (true, 0, 0),
            (true, 5, 0),
            (true, 100, 0),
            (true, 5, 1),
            (true, 50, 2),
            (true, 50, 3),
        ] {
            let selected = |i: usize| {
                let local = i % PAGE_ROWS;
                match pattern {
                    1 => i % 10 == 1,
                    2 => local % 4 == 1 && local != 65,
                    3 => local % 4 == 1,
                    _ => i % 7 != 1,
                }
            };
            let selection = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(
                (0..ROWS).map(selected).collect::<Vec<_>>(),
            ));
            let mask = selection.as_mask_slice().unwrap();
            let valid = |i: usize| (i * 23 + 3) % 100 >= null_percent;
            let mut fixed = Fixed::new(Native::new(), data_type.clone(), convert);
            fixed.reserve(mask.selected()).unwrap();
            let mut batch = Batch::default();
            let mut scratch = BitBufferBuilder::new(0);
            for start in (0..ROWS).step_by(PAGE_ROWS) {
                let rows = start..start + PAGE_ROWS;
                let mut bytes = vec![0xA5];
                for i in rows.clone().filter(|&i| valid(i)) {
                    bytes.extend_from_slice(value(i).plain_bytes().as_ref());
                }
                let body = PageBuffer::from_vec(bytes);
                let validity = BooleanBuffer::from(rows.map(valid).collect::<Vec<_>>());
                let mut def = DefLevelEncoder::default();
                def.push_bitmap(validity.values(), 0, PAGE_ROWS);
                let mut levels = LevelDecoder::rle(def.v2_block(), u8::from(nullable)).unwrap();
                let mut values = Values::Plain {
                    data: body.as_slice(),
                    pos: 1,
                };
                let base = fixed.owned_values().len();
                let outcome = fixed
                    .select_page(
                        &mut values,
                        &mut SelectCtl {
                            nullable,
                            levels: &mut levels,
                            page: &PageCtl {
                                buffer: &body,
                                values_start: 1,
                                id: start as u64,
                                rows_left: PAGE_ROWS,
                                buf_mode: BufMode::Auto,
                            },
                            sel: &mask.subslice(start, PAGE_ROWS),
                            scratch: &mut scratch,
                            scratch_keys: &mut Vec::new(),
                            batch: &mut batch,
                        },
                    )
                    .unwrap();
                assert!(matches!(outcome, MaskedStep::Done(PAGE_ROWS)));
                assert!(matches!(values, Values::Plain { pos, .. } if pos == body.len()));
                if nullable {
                    // Run the original scalar gather on the same span regardless
                    // of density to cross-check both compaction and dispatch.
                    let mut scalar = Vec::new();
                    let mut scalar_batch = Batch::default();
                    let mut scalar_pos = 1;
                    let mut levels = LevelDecoder::rle(def.v2_block(), 1).unwrap();
                    let sel = mask.subslice(start, PAGE_ROWS);
                    struct NoCompactSink<'a, T: Scalar + Default>(FixedPlainSink<'a, T>);
                    impl<T: Scalar + Default> PlainSelectSink for NoCompactSink<'_, T> {
                        fn compact(
                            &mut self,
                            _input: &[u8],
                            _mask: &IrBitChunks<'_>,
                        ) -> Result<Option<usize>> {
                            Ok(None)
                        }
                        fn emit_dense_word(
                            &mut self,
                            data: &[u8],
                            base: usize,
                            row: usize,
                            bits: u64,
                            width: usize,
                        ) -> Result<()> {
                            self.0.emit_dense_word(data, base, row, bits, width)
                        }
                        fn emit_nullable_word(
                            &mut self,
                            block: &[u8],
                            w: u64,
                            v_word: u64,
                            width: usize,
                        ) -> Result<(u64, usize)> {
                            self.0.emit_nullable_word(block, w, v_word, width)
                        }
                    }
                    let mut scalar_sink = NoCompactSink(FixedPlainSink {
                        kind: fixed.kind.as_ref(),
                        zero_copy_plain: false,
                        out: &mut scalar,
                    });
                    let consumed = select_plain_fixed(
                        true,
                        &mut levels,
                        body.as_slice(),
                        &mut scalar_pos,
                        P::WIDTH,
                        &sel,
                        &mut scratch,
                        &mut scalar_batch,
                        &mut scalar_sink,
                    )
                    .unwrap();
                    assert_eq!(consumed, PAGE_ROWS);
                    assert_eq!(scalar_pos, body.len());
                    assert!(
                        fixed.owned_values()[base..]
                            .iter()
                            .map(|v| v.plain_bytes())
                            .eq(scalar.iter().map(|v| v.plain_bytes()))
                    );
                    let (n, nulls) = scalar_batch.take_ir();
                    assert_eq!(n, sel.selected());
                    assert!(
                        (start..start + PAGE_ROWS)
                            .filter(|&i| selected(i))
                            .map(valid)
                            .eq((0..n).map(|i| nulls.as_ref().is_none_or(|n| n.mask().is_valid(i))))
                    );
                }
                if start + PAGE_ROWS == ROWS && body.len() > 1 {
                    let mut levels = LevelDecoder::rle(def.v2_block(), u8::from(nullable)).unwrap();
                    let mut truncated = Values::Plain {
                        data: &body.as_slice()[..body.len() - 1],
                        pos: 1,
                    };
                    let mut empty = Fixed::new(Native::new(), data_type.clone(), convert);
                    let outcome = empty.select_page(
                        &mut truncated,
                        &mut SelectCtl {
                            nullable,
                            levels: &mut levels,
                            page: &PageCtl {
                                buffer: &body,
                                values_start: 1,
                                id: start as u64,
                                rows_left: PAGE_ROWS,
                                buf_mode: BufMode::Auto,
                            },
                            sel: &mask.subslice(start, PAGE_ROWS),
                            scratch: &mut scratch,
                            scratch_keys: &mut Vec::new(),
                            batch: &mut Batch::default(),
                        },
                    );
                    assert!(matches!(
                        (outcome).as_ref().map_err(|e| e.kind()),
                        Err(par1_format::errors::ParquetErrorKind::EOF(_))
                    ));
                }
            }
            let (len, nulls) = batch.take_ir();
            assert_eq!(len, mask.selected());
            for (out, row) in (0..ROWS).filter(|&i| selected(i)).enumerate() {
                assert_eq!(
                    nulls.as_ref().is_none_or(|n| n.mask().is_valid(out)),
                    valid(row)
                );
                let expected = if valid(row) { value(row) } else { P::default() };
                assert_eq!(
                    fixed.owned_values()[out].plain_bytes(),
                    expected.plain_bytes()
                );
            }
        }
    }

    #[test]
    fn native_plain_selection_appends_across_unaligned_pages() {
        check_native_plain_selection(IrType::Int32, IrBuf::into_raw, |i| {
            (i as i32).wrapping_mul(-1729)
        });
        check_native_plain_selection(IrType::Int64, IrBuf::into_raw, |i| {
            (i as i64).wrapping_mul(-0x1234_5678_9876)
        });
        check_native_plain_selection(
            IrType::Float64,
            |s| reinterpret_storage::<i64, f64>(s).into_raw(),
            |i| {
                (match i % 5 {
                    0 => 0u64,
                    1 => 0x7FF0_0000_0000_0042,
                    2 => 1 << 63,
                    3 => 0xFFF8_0000_0000_1234,
                    _ => i as u64,
                }) as i64
            },
        );
    }

    /// Booleans spread to the valid slots of words of every density, against
    /// one slot at a time, after bits already in the output.
    #[test]
    fn deposit_bits_matches_slot_by_slot() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..300 {
            let len = (next() % 1500) as usize;
            let density = [0, 1, 50, 90, 99, 100][round % 6];
            let valid: Vec<bool> = (0..len).map(|_| next() % 100 < density).collect();
            let mut b = BitBufferBuilder::new(len);
            b.append_slice(&valid);
            let bits = b;
            let ones = valid.iter().filter(|&&v| v).count();
            let values: Vec<bool> = (0..ones).map(|_| next() % 2 == 0).collect();
            let mut d = BitBufferBuilder::new(ones);
            d.append_slice(&values);
            let dense = d;

            let lead = (next() % 70) as usize;
            let mut out = BitBufferBuilder::new(0);
            out.append_n(lead, true);
            let slots = Slots {
                bits: bits.as_slice(),
                len,
                valid: ones,
            };
            deposit_bits(dense.as_slice(), &slots, &mut out).unwrap();
            let got = out;
            let mut it = values.iter();
            let want = valid.iter().map(|&v| v && *it.next().unwrap());
            assert!(got.iter().take(lead).all(|b| b));
            assert!(
                got.iter().skip(lead).eq(want),
                "len {len} density {density}"
            );
        }
        // The portable deposit, which x86_64 with BMI2 does not run above
        for _ in 0..2000 {
            let (src, word) = (next(), next() & next());
            let want = (0..64)
                .filter(|j| (word >> j) & 1 != 0)
                .enumerate()
                .fold(0, |w, (r, j)| w | (((src >> r) & 1) << j));
            assert_eq!(deposit_nibbles(src, word), want);
        }
        assert_eq!(bits_at(&[0xAB], 0), 0xAB);
        assert_eq!(bits_at(&[0xAB, 0xCD], 4), 0xCDA);
        assert_eq!(bits_at(&[0xFF; 9], 7), u64::MAX);
        assert_eq!(bits_at(&[0xFF; 8], 7), u64::MAX >> 7);
        assert_eq!(bits_at(&[], 3), 0);
        assert_eq!(bits_at(&[1; 4], usize::MAX), 0);
        for (m, s) in [(0b1010, 0b11), (0b1111, 0b1001), (0, 0xF)] {
            let want = (0..4)
                .filter(|j| (m >> j) & 1 != 0)
                .enumerate()
                .fold(0, |w, (r, j)| w | (((s >> r) & 1) << j));
            assert_eq!(EXPAND4[(m << 4) | s], want as u8);
        }
    }

    #[test]
    fn wide_fixed_size_binaries_reserve_a_bounded_amount() {
        let mut f = FixedBinary::new(1 << 20, IrType::FixedSizeBinary(1 << 20));
        assert_eq!(f.max_rows(), 2047);
        f.reserve(65536).unwrap();
        assert!(f.values.capacity() <= MAX_RESERVE_BYTES);
        let mut f = FixedBinary::new(16, IrType::FixedSizeBinary(16));
        f.reserve(65536).unwrap();
        assert!(f.values.capacity() >= 16 << 16);
        assert_eq!(
            FixedBinary::new(i32::MAX as usize, IrType::FixedSizeBinary(i32::MAX as u32))
                .max_rows(),
            1
        );
    }

    #[cfg(target_endian = "little")]
    #[test]
    fn fixed_batch_zero_copy_aligned_misaligned_and_promotions() {
        use arrow_array::Int64Array;
        use arrow_array::cast::AsArray;
        use arrow_schema::DataType as ArrowType;
        use par1_arrow::convert::column_to_arrow;
        use par1_kernel::levels::DefLevelEncoder;

        use crate::selection::WindowSelection;

        let expected: Vec<i64> = (0..256i64).map(|i| i.wrapping_mul(17) - 500).collect();

        // 1. Aligned buffer (64B-aligned `AlignedBuf` / `PageBuffer`): `dense` produces
        //    `IrBuf::Shared` pointing directly into the page buffer and converts into
        //    Arrow `ScalarBuffer<i64>` with the exact same pointer (zero copy).
        let mut aligned = crate::page::AlignedBuf::try_with_capacity(expected.len() * 8).unwrap();
        let raw_bytes: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
        aligned.write_prefix(&raw_bytes);
        let pool = crate::page::PagePool::for_columns(1);
        let aligned_page = PageBuffer::from_pooled_aligned(aligned, raw_bytes.len(), &pool);
        let page_ptr = aligned_page.as_ptr();

        let mut fixed = Fixed::new(Native::<i64>::new(), IrType::Int64, IrBuf::into_raw);
        fixed.reserve(expected.len()).unwrap();
        let mut vals = Values::Plain {
            data: aligned_page.as_slice(),
            pos: 0,
        };
        let ctx = PageCtl {
            buffer: &aligned_page,
            values_start: 0,
            id: 1,
            rows_left: expected.len(),
            buf_mode: BufMode::Auto,
        };
        assert_eq!(
            fixed.dense(&mut vals, &ctx, expected.len()).unwrap(),
            expected.len()
        );
        let col = fixed.finish_ir(expected.len(), None).unwrap();
        let par1_ir::IrData::Int64(shared) = col.data() else {
            panic!("expected zero-copy Int64 for aligned PLAIN i64");
        };
        assert_eq!(
            shared.as_slice()[col.offset()..].as_ptr().cast::<u8>(),
            page_ptr
        );
        assert_eq!(col.as_i64_slice(), expected.as_slice());

        // Arrow conversion must preserve the exact pointer zero-copy.
        let arrow_arr = column_to_arrow(col, &ArrowType::Int64).unwrap();
        let int64_arr: &Int64Array = arrow_arr.as_primitive();
        assert_eq!(int64_arr.values().inner().as_ptr(), page_ptr);
        assert_eq!(int64_arr.values().as_ref(), expected.as_slice());

        // 2. Misaligned values_start (e.g. odd byte offset from nullable V1 levels):
        //    falls back cleanly to `IrBuf::Owned` with identical values.
        let mut misaligned_bytes = vec![0xAAu8; 3];
        misaligned_bytes.extend_from_slice(&raw_bytes);
        let misaligned_page = PageBuffer::from_vec(misaligned_bytes);
        let mut vals = Values::Plain {
            data: &misaligned_page.as_slice()[3..],
            pos: 0,
        };
        let ctx = PageCtl {
            buffer: &misaligned_page,
            values_start: 3,
            id: 2,
            rows_left: expected.len(),
            buf_mode: BufMode::Auto,
        };
        assert_eq!(
            fixed.dense(&mut vals, &ctx, expected.len()).unwrap(),
            expected.len()
        );
        let col_unaligned = fixed.finish_ir(expected.len(), None).unwrap();
        assert_eq!(col_unaligned.as_i64_slice(), expected.as_slice());
        let (par1_ir::IrData::Int64(unaligned_vals), _, _, _) = col_unaligned.into_parts() else {
            panic!("expected Int64 column");
        };
        assert_eq!(
            unaligned_vals
                .into_raw()
                .try_into_vec::<i64>()
                .expect("owned copy for misaligned PLAIN i64"),
            expected
        );

        // 3. Page-boundary straddle (`dense` -> `dense`): promotes `ZeroCopy -> Owned`.
        let mut vals_a = Values::Plain {
            data: aligned_page.as_slice(),
            pos: 0,
        };
        let mut vals_b = Values::Plain {
            data: aligned_page.as_slice(),
            pos: 0,
        };
        let ctx = PageCtl {
            buffer: &aligned_page,
            values_start: 0,
            id: 3,
            rows_left: expected.len(),
            buf_mode: BufMode::Auto,
        };
        fixed.dense(&mut vals_a, &ctx, 100).unwrap();
        assert!(matches!(fixed.batch, FixedBatch::ZeroCopy { len: 100, .. }));
        fixed.dense(&mut vals_b, &ctx, 50).unwrap();
        assert!(matches!(fixed.batch, FixedBatch::Owned(ref v) if v.len() == 150));
        let straddled = fixed.finish_ir(150, None).unwrap();
        let mut want_straddle = expected[..100].to_vec();
        want_straddle.extend_from_slice(&expected[..50]);
        assert_eq!(straddled.as_i64_slice(), want_straddle.as_slice());

        // 4. Promotion on `nulls()` after `ZeroCopy`.
        let mut vals = Values::Plain {
            data: aligned_page.as_slice(),
            pos: 0,
        };
        fixed.dense(&mut vals, &ctx, 16).unwrap();
        assert!(matches!(fixed.batch, FixedBatch::ZeroCopy { len: 16, .. }));
        fixed.nulls(4).unwrap();
        let col_nulls = fixed.finish_ir(20, None).unwrap();
        let mut want_nulls = expected[..16].to_vec();
        want_nulls.extend_from_slice(&[0; 4]);
        assert_eq!(col_nulls.as_i64_slice(), want_nulls.as_slice());

        // 5. Promotion on `spaced()` after `ZeroCopy`.
        let mut vals = Values::Plain {
            data: aligned_page.as_slice(),
            pos: 0,
        };
        fixed.dense(&mut vals, &ctx, 8).unwrap();
        assert!(matches!(fixed.batch, FixedBatch::ZeroCopy { len: 8, .. }));
        let bits = [0b0101u8]; // slots 0 and 2 valid, 1 and 3 null
        let slots = Slots {
            bits: &bits,
            len: 4,
            valid: 2,
        };
        fixed.spaced(&mut vals, &ctx, &slots).unwrap();
        let col_spaced = fixed.finish_ir(12, None).unwrap();
        let mut want_spaced = expected[..8].to_vec();
        want_spaced.extend_from_slice(&[expected[8], 0, expected[9], 0]);
        assert_eq!(col_spaced.as_i64_slice(), want_spaced.as_slice());

        // 6. Promotion on `select_page()` after `ZeroCopy`.
        let mut vals = Values::Plain {
            data: aligned_page.as_slice(),
            pos: 0,
        };
        fixed.dense(&mut vals, &ctx, 8).unwrap();
        assert!(matches!(fixed.batch, FixedBatch::ZeroCopy { len: 8, .. }));
        let sel_win =
            WindowSelection::from_boolean_buffer(&arrow_buffer::BooleanBuffer::from(vec![
                true, false, true, false,
            ]));
        let mask = sel_win.as_mask_slice().unwrap();
        let mut def = DefLevelEncoder::default();
        let mut levels = LevelDecoder::rle(def.v2_block(), 0).unwrap();
        let mut scratch = BitBufferBuilder::new(0);
        let mut batch = Batch::default();
        let outcome = fixed
            .select_page(
                &mut vals,
                &mut SelectCtl {
                    nullable: false,
                    levels: &mut levels,
                    page: &ctx,
                    sel: &mask,
                    scratch: &mut scratch,
                    scratch_keys: &mut Vec::new(),
                    batch: &mut batch,
                },
            )
            .unwrap();
        assert!(matches!(outcome, MaskedStep::Done(4)));
        let col_sel = fixed.finish_ir(10, None).unwrap();
        let mut want_sel = expected[..8].to_vec();
        want_sel.extend_from_slice(&[expected[8], expected[10]]);
        assert_eq!(col_sel.as_i64_slice(), want_sel.as_slice());
    }

    #[test]
    fn select_other_delta_and_bss_matches_expected_across_nullability() {
        use arrow_buffer::BooleanBuffer;
        use par1_kernel::byte_stream_split::ByteStreamSplitEncoder;
        use par1_kernel::delta::{DeltaBitPackEncoder, DeltaLayout};
        use par1_kernel::levels::DefLevelEncoder;

        use crate::selection::WindowSelection;

        const ROWS: usize = 700;
        const SPLIT: usize = 317;
        for (nullable, null_mode, sparse) in [
            (false, 0, false),
            (true, 0, false), // optional schema, 0 nulls (all-valid skip_max_runs fast path)
            (true, 0, true),  // optional schema, 0 nulls, sparse BSS gather
            (true, 1, false), // all-valid first 300 rows, nulls in second half
            (true, 2, false), // mixed nulls throughout (hits dense & mixed chunks)
            (true, 2, true),  // mixed nulls, sparse mask
            (true, 3, false), // all nulls
        ] {
            let valid = |i: usize| match null_mode {
                0 => true,
                1 => i < 300 || !i.is_multiple_of(7),
                2 => (i * 19 + 5) % 100 >= 12,
                _ => false,
            };
            let selected = |i: usize| {
                if sparse {
                    i % 29 == 3
                } else {
                    (i * 13 + 1) % 100 < 22
                }
            };
            let sel_win = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(
                (0..ROWS).map(selected).collect::<Vec<_>>(),
            ));
            let mask = sel_win.as_mask_slice().unwrap();
            let validity = BooleanBuffer::from((0..ROWS).map(valid).collect::<Vec<_>>());
            let mut def = DefLevelEncoder::default();
            def.push_bitmap(validity.values(), 0, ROWS);
            let def_bytes = def.v2_block().to_vec();

            // 1. DELTA_BINARY_PACKED i64 across two slices of one page.
            let i64_val = |i: usize| (i as i64).wrapping_mul(1_000_003) - 9_000;
            let dense_i64: Vec<i64> = (0..ROWS).filter(|&i| valid(i)).map(i64_val).collect();
            let mut d_enc = DeltaBitPackEncoder::new(DeltaLayout::default_for::<i64>());
            let mut d_page = Vec::new();
            d_enc.begin(dense_i64.len());
            d_enc.put(&mut d_page, &dense_i64);
            d_enc.finish(&mut d_page).unwrap();
            let d_buf = PageBuffer::from_vec(d_page);
            let mut d_fixed = Fixed::new(Native::<i64>::new(), IrType::Int64, IrBuf::into_raw);
            let mut d_vals = Values::Other(
                d_fixed
                    .other(Encoding::DELTA_BINARY_PACKED, d_buf.as_slice())
                    .unwrap()
                    .unwrap(),
            );
            let mut d_levels = LevelDecoder::rle(&def_bytes, u8::from(nullable)).unwrap();
            let mut scratch = BitBufferBuilder::new(0);
            let mut d_batch = Batch::default();
            for (off, len) in [(0, SPLIT), (SPLIT, ROWS - SPLIT)] {
                let sub = mask.subslice(off, len);
                if sub.is_empty() {
                    let v = if nullable {
                        d_levels.count_max(len).unwrap()
                    } else {
                        len
                    };
                    d_fixed.skip(&mut d_vals, v).unwrap();
                    continue;
                }
                let out = d_fixed
                    .select_page(
                        &mut d_vals,
                        &mut SelectCtl {
                            nullable,
                            levels: &mut d_levels,
                            page: &PageCtl {
                                buffer: &d_buf,
                                values_start: 0,
                                id: 10,
                                rows_left: ROWS - off,
                                buf_mode: BufMode::Auto,
                            },
                            sel: &sub,
                            scratch: &mut scratch,
                            scratch_keys: &mut Vec::new(),
                            batch: &mut d_batch,
                        },
                    )
                    .unwrap();
                assert!(matches!(out, MaskedStep::Done(consumed_rows) if consumed_rows == len));
            }
            let (n, nulls) = d_batch.take_ir();
            assert_eq!(n, mask.selected());
            for (out_i, row) in (0..ROWS).filter(|&i| selected(i)).enumerate() {
                assert_eq!(
                    nulls.as_ref().is_none_or(|m| m.mask().is_valid(out_i)),
                    valid(row)
                );
                let want = if valid(row) { i64_val(row) } else { 0 };
                assert_eq!(d_fixed.owned_values()[out_i], want);
            }

            // 2. BYTE_STREAM_SPLIT f64 across two slices of one page.
            let f64_val = |i: usize| (i as f64) * 1.25 - 42.5;
            let mut b_raw = Vec::new();
            for i in (0..ROWS).filter(|&i| valid(i)) {
                b_raw.extend_from_slice(&f64_val(i).to_le_bytes());
            }
            let mut b_enc = ByteStreamSplitEncoder::try_new(8).unwrap();
            let mut b_page = Vec::new();
            b_enc.begin(&mut b_page, b_raw.len() / 8);
            b_enc.put(&mut b_page, &b_raw).unwrap();
            b_enc.finish().unwrap();
            let b_buf = PageBuffer::from_vec(b_page);
            let mut b_fixed = Fixed::new(Native::<i64>::bss_only(), IrType::Float64, |s| {
                reinterpret_storage::<i64, f64>(s).into_raw()
            });
            let mut b_vals = Values::Other(
                b_fixed
                    .other(Encoding::BYTE_STREAM_SPLIT, b_buf.as_slice())
                    .unwrap()
                    .unwrap(),
            );
            let mut b_levels = LevelDecoder::rle(&def_bytes, u8::from(nullable)).unwrap();
            let mut b_batch = Batch::default();
            for (off, len) in [(0, SPLIT), (SPLIT, ROWS - SPLIT)] {
                let sub = mask.subslice(off, len);
                if sub.is_empty() {
                    let v = if nullable {
                        b_levels.count_max(len).unwrap()
                    } else {
                        len
                    };
                    b_fixed.skip(&mut b_vals, v).unwrap();
                    continue;
                }
                let out = b_fixed
                    .select_page(
                        &mut b_vals,
                        &mut SelectCtl {
                            nullable,
                            levels: &mut b_levels,
                            page: &PageCtl {
                                buffer: &b_buf,
                                values_start: 0,
                                id: 11,
                                rows_left: ROWS - off,
                                buf_mode: BufMode::Auto,
                            },
                            sel: &sub,
                            scratch: &mut scratch,
                            scratch_keys: &mut Vec::new(),
                            batch: &mut b_batch,
                        },
                    )
                    .unwrap();
                assert!(matches!(out, MaskedStep::Done(consumed_rows) if consumed_rows == len));
            }
            let (n, nulls) = b_batch.take_ir();
            assert_eq!(n, mask.selected());
            for (out_i, row) in (0..ROWS).filter(|&i| selected(i)).enumerate() {
                assert_eq!(
                    nulls.as_ref().is_none_or(|m| m.mask().is_valid(out_i)),
                    valid(row)
                );
                let want = if valid(row) { f64_val(row) } else { 0.0 };
                assert_eq!(b_fixed.owned_values()[out_i] as u64, want.to_bits());
            }
        }
    }

    #[cfg(target_endian = "little")]
    #[test]
    fn fixed_dict_borrows_aligned_page_buffer_and_falls_back_when_unaligned() {
        let vals: Vec<f64> = (0..128).map(|i| (i as f64) * 1.5 - 32.0).collect();
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let aligned_page = PageBuffer::from_vec(raw.clone());
        let fixed = Fixed::new(Native::<i64>::bss_only(), IrType::Float64, |s| {
            reinterpret_storage::<i64, f64>(s).into_raw()
        });

        // Aligned little-endian page borrows `PageBuffer` zero-copy.
        let borrowed = fixed.decode_fixed_dict(&aligned_page, vals.len()).unwrap();
        assert!(matches!(borrowed.values, FixedDictValues::Borrowed { .. }));
        assert_eq!(
            borrowed.values.as_slice().as_ptr().cast::<u8>(),
            aligned_page.as_slice().as_ptr()
        );
        let want_bits: Vec<i64> = vals.iter().map(|v| v.to_bits() as i64).collect();
        assert_eq!(borrowed.values.as_slice(), want_bits.as_slice());

        // Unaligned byte offset falls back safely to owned decoding.
        let mut padded = vec![0xAAu8; 1];
        padded.extend_from_slice(&raw);
        let unaligned_bytes = ::bytes::Bytes::from(padded).slice(1..);
        let unaligned_page = PageBuffer::borrowed(unaligned_bytes);
        let owned = fixed
            .decode_fixed_dict(&unaligned_page, vals.len())
            .unwrap();
        assert!(matches!(owned.values, FixedDictValues::Owned(_)));
        assert_eq!(owned.values.as_slice(), want_bits.as_slice());

        // Truncated dictionary page still returns EOF.
        let short_page = PageBuffer::from_vec(raw[..raw.len() - 4].to_vec());
        assert!(matches!(
            (fixed.decode_fixed_dict(&short_page, vals.len()))
                .as_ref()
                .map_err(|e| e.kind()),
            Err(par1_format::errors::ParquetErrorKind::EOF(_))
        ));
    }

    #[cfg(target_endian = "little")]
    trait Int64SliceExt {
        fn as_i64_slice(&self) -> &[i64];
    }

    #[cfg(target_endian = "little")]
    impl Int64SliceExt for IrColumn {
        fn as_i64_slice(&self) -> &[i64] {
            let par1_ir::IrData::Int64(v) = self.data() else {
                panic!("expected Int64");
            };
            &v.as_slice()[self.offset()..self.offset() + self.len()]
        }
    }
}
