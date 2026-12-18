//! Value DTOs, error constructors, and stateless view/offset/buffer helpers
//! shared by [`super::OffsetSink`], [`super::ViewSink`], and their callers.

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::Scalar;
use par1_ir::offset::Offsets as IrOffsets;
use par1_ir::values::{BinaryValues, MAX_VIEW_OFFSET, Utf8Values, checked_view_offset};
use par1_ir::{BinaryViews, BitSlice, Offset, Utf8Views};

use crate::buffers::{InitCursor, commit_spare, max_offset, stale_offsets};
use crate::utf8::validate_run;

/// High-bit mask covering the 12 inline byte positions (`bits 32..128`) of a
/// `BinaryView` / `Utf8View` `u128` whose length is `<= 12`.
///
/// `(view & INLINE_HIGH_MASK) == 0` holds if and only if every byte of the
/// inline string is 7-bit ASCII (`< 0x80`).
pub(super) const INLINE_HIGH_MASK: u128 = 0x8080_8080_8080_8080_8080_8080_0000_0000;

/// Excess capacity slack (`64 KiB`) tolerated before shrinking a finished
/// output buffer with [`fit_vec`].
const FIT_EXCESS_SLACK: usize = 64 << 10;

/// Shrinks `v` to its length if its spare capacity exceeds both its live byte
/// length and [`FIT_EXCESS_SLACK`].
#[inline]
fn fit_vec<T>(mut v: Vec<T>) -> Vec<T> {
    let room = (v.capacity() - v.len()).saturating_mul(size_of::<T>());
    if room > (v.len().saturating_mul(size_of::<T>())).saturating_add(FIT_EXCESS_SLACK) {
        v.shrink_to_fit();
    }
    v
}

/// Error returned when strict UTF-8 validation fails on a string column.
#[cold]
pub fn invalid_utf8() -> ParquetError {
    ParquetError::general("invalid UTF-8 in a byte array value")
}

/// Resolves a batch flush + body result and failure flag into the final value or first error.
#[inline(always)]
pub(super) fn finish_batch_result<R>(
    flush: Result<()>,
    inner: Result<R>,
    failed: bool,
) -> Result<R> {
    match (flush, inner, failed) {
        (Ok(()), Ok(val), false) => Ok(val),
        (Err(e), _, _) | (_, Err(e), _) => Err(e),
        (Ok(()), Ok(_), true) => Err(invalid_utf8()),
    }
}

/// Validates a contiguous UTF-8 byte run, returning [`invalid_utf8`] on failure.
#[inline(always)]
pub(super) fn check_utf8_run(slice: &[u8]) -> Result<()> {
    if validate_run(slice) {
        Ok(())
    } else {
        Err(invalid_utf8())
    }
}

/// Returns [`invalid_utf8`] if `is_utf8` and `slice` is not valid UTF-8, else `err`.
#[cold]
#[inline(never)]
pub(super) fn utf8_or_err(is_utf8: bool, slice: &[u8], err: ParquetError) -> ParquetError {
    if is_utf8 && !validate_run(slice) {
        invalid_utf8()
    } else {
        err
    }
}

/// Error returned when a byte-array value would overflow the offset type.
#[cold]
pub(super) fn value_offset_overflow(len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "byte array value of {len} bytes overflows array offsets"
    ))
}

/// Error returned when the view buffer table reaches `i32::MAX` entries.
#[cold]
pub fn too_many_view_buffers() -> ParquetError {
    ParquetError::general("too many view buffers")
}

/// Error returned when appending to the packed view arena overflows `i32::MAX`.
#[cold]
pub fn packed_overflow(len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "packed view value of {len} bytes overflows i32 offset"
    ))
}

/// Error returned when a zero-copy view offset overflows `i32::MAX`.
#[cold]
pub fn view_offset_overflow(len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "view offset overflows i32 for value of {len} bytes"
    ))
}

/// Error returned when appending to the built view arena overflows `i32::MAX`.
#[cold]
pub(crate) fn built_view_overflow(len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "built view value of {len} bytes overflows i32 offset"
    ))
}

/// Validates `a + b` without overflowing `usize` for short byte appends.
#[inline(always)]
pub(super) fn check_add_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| crate::buffers::alloc_error(format_args!("{a} + {b} bytes")))
}

/// Validates `from + p <= values_len` and `p + suffix_len` for prefixed appends.
#[inline(always)]
pub(super) fn check_prefix_range(
    values_len: usize,
    from: usize,
    p: usize,
    suffix_len: usize,
) -> Result<usize> {
    if from.checked_add(p).is_none_or(|end| end > values_len) {
        return Err(ParquetError::general_fmt(format_args!(
            "prefix of {p} bytes at {from} past the {values_len} bytes of values"
        )));
    }
    check_add_bytes(p, suffix_len)
}

#[cold]
#[inline(never)]
pub(super) fn reserve_err<T>(
    additional: usize,
    err: std::collections::TryReserveError,
) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "cannot allocate {additional} elements of {} bytes: {err}",
        size_of::<T>()
    ))
}

#[cold]
#[inline(never)]
fn reserve_vec_slow<T>(vec: &mut Vec<T>, additional: usize) -> Result<()> {
    vec.try_reserve(additional)
        .map_err(|e| reserve_err::<T>(additional, e))
}

#[inline(always)]
pub(super) fn reserve_vec<T>(vec: &mut Vec<T>, additional: usize) -> Result<()> {
    if vec.capacity() - vec.len() < additional {
        reserve_vec_slow(vec, additional)?;
    }
    Ok(())
}

#[inline(always)]
pub(super) fn extend_vec<T, R>(
    v: &mut Vec<T>,
    n: usize,
    f: impl FnOnce(&mut InitCursor<'_, T>) -> Result<R>,
) -> Result<R> {
    reserve_vec(v, n)?;
    commit_spare(v, Some(n), f)
}

#[inline(always)]
pub(super) fn adopt_offsets<O: Offset>(dst: &mut Vec<O>, src: Option<Vec<O>>) {
    if let Some(mut v) = src
        && dst.len() == 1
        && v.capacity() > 0
    {
        v.clear();
        v.push(O::ZERO);
        *dst = v;
    }
}

#[inline(always)]
pub(super) fn adopt_vec<T>(dst: &mut Vec<T>, src: Option<Vec<T>>, ok: bool) {
    if let Some(mut v) = src
        && ok
        && dst.is_empty()
        && dst.capacity() == 0
        && v.capacity() > 0
    {
        v.clear();
        *dst = v;
    }
}

#[inline(always)]
pub(super) fn take_empty_vec<T>(v: &mut Vec<T>, ok: bool) -> Option<Vec<T>> {
    (ok && v.is_empty()).then(|| std::mem::take(v))
}

#[inline(always)]
pub(super) fn take_empty_offsets<O: Offset>(v: &mut Vec<O>) -> Option<Vec<O>> {
    (v.len() == 1 && v.capacity() > 4).then(|| std::mem::replace(v, vec![O::ZERO]))
}

/// Whether byte `i` of `data` starts a UTF-8 character, or is past its end
/// (where an empty value at the end starts).
#[inline(always)]
pub(super) fn starts_char(data: &[u8], i: usize) -> bool {
    data.get(i).is_none_or(|&b| (b as i8) >= -0x40)
}

/// Whether every value of `data` (starting at offset `base`) begins at a UTF-8
/// character boundary, given the offsets of the value starts.
#[inline(never)]
pub(crate) fn starts_at_boundaries<O: Offset>(data: &[u8], base: usize, starts: &[O]) -> bool {
    starts.iter().fold(true, |ok, &s| {
        let b = data
            .get(s.as_usize().wrapping_sub(base))
            .copied()
            .unwrap_or(0);
        ok & ((b as i8) >= -0x40)
    })
}

/// Whether `b` is valid UTF-8, using the SIMD UTF-8 kernel (with ASCII fast path).
#[inline(always)]
pub(super) fn is_utf8_bytes(b: &[u8]) -> bool {
    validate_run(b)
}

#[cfg(not(target_endian = "little"))]
#[inline(always)]
fn view_of_fallback(value: &[u8], buffer: u32, at: u32) -> u128 {
    if value.len() <= 12 {
        let mut b = [0u8; 16];
        b[..4].copy_from_slice(&(value.len() as u32).to_le_bytes());
        b[4..4 + value.len()].copy_from_slice(value);
        u128::from_le_bytes(b)
    } else {
        let head = value.first_chunk::<4>().copied().unwrap_or_default();
        (value.len() as u32 as u128)
            | ((u32::from_le_bytes(head) as u128) << 32)
            | ((buffer as u128) << 64)
            | ((at as u128) << 96)
    }
}

/// Builds an inline Arrow byte view (`len <= 12`) directly from `avail`.
#[inline(always)]
pub fn inline_view_slice(avail: &[u8], len: usize) -> u128 {
    assert!(len <= 12 && len <= avail.len());
    #[cfg(target_endian = "little")]
    {
        if len == 0 {
            return 0;
        }
        if let Some(chunk) = avail.first_chunk::<16>() {
            let mask = u128::MAX >> (128 - (len as u32) * 8);
            return ((u128::from_le_bytes(*chunk) & mask) << 32) | (len as u128);
        }
        let s = &avail[..len];
        let payload: u128 = if len <= 3 {
            u128::from(s[0])
                | if len >= 2 { u128::from(s[1]) << 8 } else { 0 }
                | if len == 3 { u128::from(s[2]) << 16 } else { 0 }
        } else if len <= 8 {
            let lo = u64::from(u32::from_le_bytes(s[..4].try_into().expect("len >= 4")));
            let hi = u64::from(u32::from_le_bytes(
                s[len - 4..].try_into().expect("len >= 4"),
            ));
            u128::from(lo | (hi << ((len - 4) * 8)))
        } else {
            let lo = u128::from(u64::from_le_bytes(s[..8].try_into().expect("len >= 9")));
            let hi = u128::from(u64::from_le_bytes(
                s[len - 8..].try_into().expect("len >= 9"),
            ));
            lo | (hi << ((len - 8) * 8))
        };
        (payload << 32) | (len as u128)
    }
    #[cfg(not(target_endian = "little"))]
    {
        view_of_fallback(&avail[..len], 0, 0)
    }
}

/// Builds an inline 16-byte view (`len <= 12`) directly from the 4-byte
/// little-endian length prefix and payload starting at `input[pos..]`.
#[inline(always)]
pub(super) fn inline_view_from_plain(input: &[u8], pos: usize, len: usize) -> u128 {
    debug_assert!(len <= 12);
    match input.get(pos..).and_then(<[u8]>::first_chunk::<16>) {
        Some(block) => {
            let v = u128::from_le_bytes(*block);
            v & (u128::MAX >> (128 - 8 * (4 + len)))
        }
        None => {
            let mut block = [0u8; 16];
            let value = input.get(pos..pos + 4 + len).unwrap_or_default();
            block[..value.len()].copy_from_slice(value);
            u128::from_le_bytes(block)
        }
    }
}

/// Builds a long view (`len > 12`) directly from the 8 contiguous bytes
/// `[len: u32, prefix: [u8; 4]]` starting at `input[pos..]`.
#[inline(always)]
pub(super) fn long_view_from_plain(input: &[u8], pos: usize, buffer: u32, at: u32) -> u128 {
    let low = input
        .get(pos..)
        .and_then(<[u8]>::first_chunk::<8>)
        .map_or(0, |b| u64::from_le_bytes(*b));
    u128::from(low) | ((buffer as u128) << 64) | ((at as u128) << 96)
}

/// Builds an out-of-line Arrow byte view (`len > 12`) from its 4-byte prefix.
#[inline(always)]
pub fn outline_view_slice(slice: &[u8], buf_idx: u32, offset: u32) -> u128 {
    let len = slice.len();
    debug_assert!(len > 12 && u32::try_from(len).is_ok());
    #[cfg(target_endian = "little")]
    {
        let prefix = u32::from_le_bytes(*slice.first_chunk::<4>().expect("len > 12"));
        (len as u32 as u128)
            | (u128::from(prefix) << 32)
            | (u128::from(buf_idx) << 64)
            | (u128::from(offset) << 96)
    }
    #[cfg(not(target_endian = "little"))]
    {
        view_of_fallback(slice, buf_idx, offset)
    }
}

/// Builds an out-of-line Arrow byte view (`len > 12`) from a pre-loaded 4-byte
/// prefix without re-checking `slice.len() >= 4`.
#[inline(always)]
pub(super) fn outline_view_parts(slice: &[u8], prefix: [u8; 4], buf_idx: u32, offset: u32) -> u128 {
    debug_assert!(slice.len() > 12 && u32::try_from(slice.len()).is_ok());
    #[cfg(target_endian = "little")]
    {
        (slice.len() as u32 as u128)
            | (u128::from(u32::from_le_bytes(prefix)) << 32)
            | (u128::from(buf_idx) << 64)
            | (u128::from(offset) << 96)
    }
    #[cfg(not(target_endian = "little"))]
    {
        let _ = prefix;
        view_of_fallback(slice, buf_idx, offset)
    }
}

/// Verifies every out-of-line view in `views` satisfies `offset + len <= i32::MAX`.
#[cold]
#[inline(never)]
pub fn check_emitted_view_offsets(views: &[u128]) -> Result<()> {
    for &v in views {
        let len = v as u32 as usize;
        if len > 12 && checked_view_offset((v >> 96) as u32 as usize, len).is_none() {
            return Err(view_offset_overflow(len));
        }
    }
    Ok(())
}

/// Finished typed offset byte-array leaf returned by [`super::OffsetSink::finish`].
#[derive(Debug, Clone)]
pub enum OffsetLeaf<O: Offset + Scalar> {
    /// Validated UTF-8 offset values.
    Utf8(Utf8Values<O>),
    /// Raw binary offset values.
    Binary(BinaryValues<O>),
}

impl<O: Offset + Scalar> OffsetLeaf<O> {
    /// Number of values in this leaf.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Utf8(leaf) => leaf.len(),
            Self::Binary(leaf) => leaf.len(),
        }
    }

    /// Whether this leaf has zero values.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Finished typed byte-view leaf emitted by `ViewSink::finish`.
#[derive(Debug, Clone)]
pub enum ViewLeaf {
    /// Validated `Utf8View` leaf.
    Utf8(Utf8Views),
    /// Raw `BinaryView` leaf.
    Binary(BinaryViews),
}

impl ViewLeaf {
    /// Number of views in this leaf.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Utf8(v) => v.len(),
            Self::Binary(v) => v.len(),
        }
    }

    /// Whether this leaf has zero views.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Per-slot compaction action computed by the caller's retention policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactAction {
    /// Drop an unreferenced slot.
    Drop,
    /// Retain the slot verbatim.
    Keep,
    /// Copy the live `[start..end)` span into a fresh buffer and rebase offsets.
    Span {
        /// Inclusive start byte offset in the source buffer.
        start: usize,
        /// Exclusive end byte offset in the source buffer.
        end: usize,
    },
    /// Pack live entries individually into a compact arena.
    Pack,
}

/// Zero-copy slice location within a caller-held backing buffer.
#[derive(Clone, Copy)]
pub struct SliceRef<'a> {
    /// Full backing page or dictionary buffer bytes.
    pub buf: &'a [u8],
    /// Optional cached slot index in the target `ViewSink`.
    pub slot_hint: Option<u32>,
    /// Absolute byte offset of the slice inside `buf`.
    pub abs_off: usize,
}

/// Optional zero-copy backing buffer binding for [`super::ViewSink::with_batch`].
pub struct BoundSlice<'p> {
    /// Full backing page buffer slice.
    pub full_buf: &'p [u8],
    /// Byte offset where the values section starts inside `full_buf`.
    pub base: usize,
    /// Cached slot index hint if `full_buf` may already be registered.
    pub slot_hint: Option<u32>,
    /// Optional subslice aliasing `full_buf[base..base + len]`.
    pub section: Option<&'p [u8]>,
}

/// Byte input to a sink carrying either unchecked raw bytes or a Rust `&str`
/// UTF-8 witness.
#[derive(Clone, Copy)]
pub enum ByteInput<'a> {
    /// Raw bytes requiring UTF-8 validation when the sink enforces UTF-8.
    Raw(&'a [u8]),
    /// Pre-validated UTF-8 string slice.
    Str(&'a str),
}

#[inline(always)]
pub(super) fn checked_bytes(is_utf8: bool, input: ByteInput<'_>) -> Result<&[u8]> {
    match input {
        ByteInput::Str(s) => Ok(s.as_bytes()),
        ByteInput::Raw(b) => {
            if is_utf8 && !is_utf8_bytes(b) {
                return Err(invalid_utf8());
            }
            Ok(b)
        }
    }
}

#[inline]
pub(super) fn validate_appended_utf8<O: Offset>(
    data: &[u8],
    base: usize,
    starts: &[O],
) -> Result<()> {
    if !data.is_ascii()
        && (!crate::utf8::validate(data) || !starts_at_boundaries(data, base, starts))
    {
        return Err(invalid_utf8());
    }
    Ok(())
}

#[inline(always)]
pub(super) fn verify_slice(
    buf: &[u8],
    abs_off: usize,
    len: usize,
    ptr: Option<*const u8>,
    on_err: impl FnOnce(usize) -> ParquetError,
) -> Result<(&[u8], u32)> {
    let slice = abs_off
        .checked_add(len)
        .and_then(|e| buf.get(abs_off..e))
        .expect("zero-copy view slice out of bounds");
    if let Some(p) = ptr {
        assert!(
            std::ptr::eq(slice.as_ptr(), p),
            "slice does not alias buffer"
        );
    }
    Ok((
        slice,
        checked_view_offset(abs_off, len).ok_or_else(|| on_err(len))?,
    ))
}

#[inline(always)]
#[expect(clippy::too_many_arguments)]
pub(super) fn bound_entry_view<'a>(
    full_buf: &'a [u8],
    section: &'a [u8],
    base: usize,
    slot_idx: u32,
    fits_i32: bool,
    data: Option<&'a [u8]>,
    start: usize,
    len: usize,
) -> (&'a [u8], u128, bool) {
    let tail = &data.unwrap_or(section)[start..];
    let slice = &tail[..len];
    if len <= 12 {
        return (slice, inline_view_slice(tail, len), false);
    }
    let view = if data.is_some() {
        let abs = base.checked_add(start).expect("view offset overflow");
        let (s, off) = verify_slice(full_buf, abs, len, Some(slice.as_ptr()), |_| {
            panic!("offset exceeds i32")
        })
        .unwrap();
        outline_view_slice(s, slot_idx, off)
    } else {
        assert!(fits_i32, "bound section exceeds i32::MAX");
        outline_view_slice(slice, slot_idx, (base + start) as u32)
    };
    (slice, view, true)
}

#[inline(always)]
pub(super) fn verify_spread_count<'a>(
    len: usize,
    start: usize,
    extra: usize,
    validity: &BitSlice<'a>,
    what: &str,
) -> Result<BitSlice<'a>> {
    let dense = len
        .checked_sub(start)
        .and_then(|n| n.checked_sub(extra))
        .ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
                "dense {what} start at {start}, past the {len} {what}"
            ))
        })?;
    let validity = validity.verify();
    if dense != validity.valid_count() {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "{dense} dense values for {} valid slots",
            validity.valid_count()
        )));
    }
    Ok(validity)
}

#[inline(always)]
pub(super) fn room_fits(
    used: usize,
    max: usize,
    limit: Option<usize>,
    len: usize,
    allow_first: bool,
    on_err: fn(usize) -> ParquetError,
) -> Result<bool> {
    if let Some(lim) = limit
        && len > lim.min(max).saturating_sub(used)
    {
        if !allow_first {
            return Ok(false);
        }
        if len > max.saturating_sub(used) {
            return Err(on_err(len));
        }
    }
    Ok(true)
}

#[inline(always)]
pub(super) fn check_byte_out_base<O: Offset>(
    last_offset: Option<O>,
    base: usize,
    max_bytes: usize,
) -> Result<usize> {
    let max_off = max_offset::<O>();
    if last_offset.is_some_and(|o| o.as_usize() != base) || base > max_off {
        return Err(stale_offsets::<O>(last_offset.map(|o| o.as_usize()), base));
    }
    Ok(max_off.saturating_sub(base).min(max_bytes))
}

#[inline(always)]
pub(super) fn strided_fits(
    k: usize,
    w: usize,
    stride: usize,
    rem_fast: usize,
    rem_off: usize,
    src_len: usize,
) -> bool {
    k > 0
        && k.checked_mul(w).is_some_and(|b| b <= rem_fast)
        && k <= rem_off
        && k.checked_mul(stride)
            .and_then(|b| b.checked_add(w.max(16)))
            .is_some_and(|e| e <= src_len)
}

#[inline]
pub(super) fn finish_offset_parts<O: Offset + Scalar>(
    raw_o: Vec<O>,
    raw_v: Vec<u8>,
    fit_excess: bool,
) -> Result<(IrOffsets<O>, RawBuf)> {
    let (o, v) = if fit_excess {
        (fit_vec(raw_o), fit_vec(raw_v))
    } else {
        (raw_o, raw_v)
    };
    let len = o.len().checked_sub(1).expect("offsets seeded with zero");
    let offsets = IrOffsets::try_new(IrBuf::from_vec(o), 0, len)?;
    let values = RawBuf::from_vec(v);
    if offsets.as_slice()[len].as_usize() > values.len() {
        return Err(ParquetError::general("invalid byte offsets"));
    }
    Ok((offsets, values))
}

#[inline]
pub(super) fn checked_buf(buf_bytes: &[u8], make_buf: impl FnOnce() -> IrBuf<u8>) -> IrBuf<u8> {
    let buf = make_buf();
    assert!(
        std::ptr::eq(buf.bytes().as_ptr(), buf_bytes.as_ptr())
            && buf.bytes().len() == buf_bytes.len(),
        "buffer mismatch"
    );
    buf
}

#[inline]
pub(super) fn check_packed_utf8(
    is_utf8: bool,
    ascii_or: u128,
    arena_tail: Option<&[u8]>,
    slices: &[&[u8]],
) -> Result<()> {
    if is_utf8
        && ((ascii_or & INLINE_HIGH_MASK) != 0 || arena_tail.is_some_and(|t| !t.is_ascii()))
        && slices.iter().any(|&s| !is_utf8_bytes(s))
    {
        return Err(invalid_utf8());
    }
    Ok(())
}

#[inline(always)]
pub(super) fn rebase_view(v: u128, ni: u32, no: u32) -> u128 {
    (v & 0xFFFF_FFFF_FFFF_FFFF) | (u128::from(ni) << 64) | (u128::from(no) << 96)
}

#[inline(always)]
pub(super) fn shift_view(v: u128, shift_hi: u128) -> u128 {
    if (v as u32) > 12 { v + shift_hi } else { v }
}

#[inline(always)]
pub(super) fn shift_views(views: &mut [u128], shift_hi: u128) {
    for v in views {
        if *v as u32 > 12 {
            *v += shift_hi;
        }
    }
}

#[inline]
pub(super) fn empty_view_leaf(is_utf8: bool) -> ViewLeaf {
    if is_utf8 {
        ViewLeaf::Utf8(Utf8Views::empty())
    } else {
        ViewLeaf::Binary(BinaryViews::empty())
    }
}

#[inline]
pub(super) fn finish_view_parts(raw: Vec<u128>, fit_excess: bool) -> (IrBuf<u128>, usize) {
    let views = if fit_excess { fit_vec(raw) } else { raw };
    let len = views.len();
    (IrBuf::from_vec(views), len)
}

#[inline(always)]
pub(super) fn built_room_fits(
    arena_len: usize,
    views_empty: bool,
    len: usize,
    max_built: usize,
) -> bool {
    views_empty || len <= max_built.min(MAX_VIEW_OFFSET).saturating_sub(arena_len)
}

#[inline(always)]
pub(super) fn prefix_long_view<'a>(
    prev: u128,
    prefix_len: usize,
    utf8: bool,
    slot_bytes: impl FnOnce(usize) -> &'a [u8],
) -> Result<Option<u128>> {
    let prev_len = prev as u32 as usize;
    if prev_len <= 12 || prefix_len <= 12 || prefix_len > prev_len {
        return Ok(None);
    }
    if utf8 && prefix_len < prev_len {
        let (slot, off) = ((prev >> 64) as u32 as usize, (prev >> 96) as u32 as usize);
        if !starts_char(slot_bytes(slot), off + prefix_len) {
            return Err(invalid_utf8());
        }
    }
    Ok(Some((prev & !0xFFFF_FFFF_u128) | (prefix_len as u128)))
}
