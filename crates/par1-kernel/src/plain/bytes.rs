//! PLAIN encoding of byte arrays: each value as a little-endian `u32` length
//! followed by its bytes.

use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::Offset;

use crate::dispatch::{CpuToken, KernelRunner};
use crate::stats::{
    Extremes, MinMax, greater_from_tier, prefix_key, prefix_of_head, same_prefix_tier,
};

/// Validates an offsets window over `data`, returning the byte range it spans.
pub fn check_offsets<O: Offset>(offsets: &[O], data: &[u8]) -> Result<(usize, usize)> {
    let range = check_offset_range(offsets, data)?;
    check_value_lengths(offsets, range, |_| true)?;
    Ok(range)
}

/// [`check_offsets`] for the offsets of an array with validity `nulls`: null
/// slots may be of any length, as only valid values are encoded.
pub fn check_array_offsets<O: Offset>(
    offsets: &[O],
    data: &[u8],
    nulls: Option<BitSlice<'_>>,
) -> Result<()> {
    if nulls.is_some_and(|mask| mask.len() != offsets.len().saturating_sub(1)) {
        return Err(ParquetError::invalid_input(
            "validity length does not match byte array offsets",
        ));
    }
    let range = check_offset_range(offsets, data)?;
    check_value_lengths(offsets, range, |i| nulls.is_none_or(|n| n.is_valid(i)))
}

/// Checks that `offsets` ascend within `data`, returning the byte range they
/// span.
fn check_offset_range<O: Offset>(offsets: &[O], data: &[u8]) -> Result<(usize, usize)> {
    let (Some(first), Some(last)) = (offsets.first(), offsets.last()) else {
        return Ok((0, 0));
    };

    let (first, last) = (first.as_usize(), last.as_usize());
    let sorted = offsets
        .windows(2)
        .fold(true, |ok, w| ok & (w[0].as_usize() <= w[1].as_usize()));

    if !sorted || first > last || last > data.len() {
        return Err(ParquetError::general("invalid byte array offsets"));
    }

    Ok((first, last))
}

/// Checks that every value `i` of `offsets`, which span `first..last`, for
/// which `is_valid(i)` fits the `u32` length of its PLAIN encoding.
#[inline(always)]
fn check_value_lengths<O: Offset>(
    offsets: &[O],
    (first, last): (usize, usize),
    is_valid: impl Fn(usize) -> bool,
) -> Result<()> {
    if O::IS_LARGE && last - first > u32::MAX as usize {
        let too_long = offsets
            .windows(2)
            .enumerate()
            .any(|(i, w)| w[1].as_usize() - w[0].as_usize() > u32::MAX as usize && is_valid(i));

        if too_long {
            return Err(ParquetError::general(
                "byte array value longer than u32::MAX bytes",
            ));
        }
    }

    Ok(())
}

/// Validates value ranges `start..end` over `data`.
pub fn check_pairs(pairs: &[[u32; 2]], data: &[u8]) -> Result<()> {
    let len = data.len();
    let valid = pairs
        .iter()
        .fold(true, |ok, &[s, e]| ok & (s <= e) & (e as usize <= len));

    if !valid {
        return Err(ParquetError::general("invalid byte array value ranges"));
    }

    Ok(())
}

/// The byte ranges `start..end` of some values in a data buffer, validated against it.
pub trait Spans: Copy {
    /// Number of values.
    fn count(&self) -> usize;

    /// The range of value `i`.
    fn span(&self, i: usize) -> (usize, usize);

    /// The values `start..end`.
    fn sub(&self, start: usize, end: usize) -> Self;

    /// Iterates over `(start, end)` byte ranges for each value.
    fn iter(&self) -> impl Iterator<Item = (usize, usize)>;

    /// Sum of the value lengths.
    fn data_len(&self) -> usize;

    /// Sum of the value lengths, or `None` if it overflows `usize`.
    #[inline(always)]
    fn try_data_len(&self) -> Option<usize> {
        Some(self.data_len())
    }

    /// The smallest and largest value length, or `(usize::MAX, 0)` without values.
    fn len_range(&self) -> (usize, usize) {
        self.iter().fold((usize::MAX, 0), |(lo, hi), (s, e)| {
            (lo.min(e - s), hi.max(e - s))
        })
    }

    /// Whether every value length lies in `lo..=hi`.
    #[inline(always)]
    fn all_lens_in(&self, lo: usize, hi: usize) -> bool {
        debug_assert!(lo <= hi);
        let span = hi - lo;
        self.iter()
            .fold(true, |ok, (s, e)| ok & ((e - s).wrapping_sub(lo) <= span))
    }

    /// At least the start of every value.
    fn start_bound(&self) -> usize;
}

/// Consecutive values, as an offsets window.
#[derive(Debug, Clone, Copy)]
pub struct Window<'a, O>(&'a [O]);

impl<'a, O> Window<'a, O> {
    /// Wraps a slice of monotonic byte-array offsets.
    #[inline(always)]
    #[must_use]
    pub const fn new(offsets: &'a [O]) -> Self {
        Self(offsets)
    }
}

impl<O: Offset> Spans for Window<'_, O> {
    #[inline(always)]
    fn count(&self) -> usize {
        self.0.len().saturating_sub(1)
    }

    #[inline(always)]
    fn span(&self, i: usize) -> (usize, usize) {
        (self.0[i].as_usize(), self.0[i + 1].as_usize())
    }

    #[inline(always)]
    fn sub(&self, start: usize, end: usize) -> Self {
        Self(&self.0[start..=end])
    }

    #[inline(always)]
    fn iter(&self) -> impl Iterator<Item = (usize, usize)> {
        self.0
            .windows(2)
            .map(|w| (w[0].as_usize(), w[1].as_usize()))
    }

    #[inline(always)]
    fn data_len(&self) -> usize {
        match (self.0.first(), self.0.last()) {
            (Some(f), Some(l)) => l.as_usize() - f.as_usize(),
            _ => 0,
        }
    }

    #[inline(always)]
    fn all_lens_in(&self, lo: usize, hi: usize) -> bool {
        debug_assert!(lo <= hi);
        let span = hi - lo;
        if !O::IS_LARGE
            && let (Ok(lo), Ok(span)) = (u32::try_from(lo), u32::try_from(span))
        {
            return self.0.windows(2).fold(true, |ok, w| {
                let len = (w[1].as_usize() as u32).wrapping_sub(w[0].as_usize() as u32);
                ok & (len.wrapping_sub(lo) <= span)
            });
        }
        self.iter()
            .fold(true, |ok, (s, e)| ok & ((e - s).wrapping_sub(lo) <= span))
    }

    #[inline(always)]
    fn start_bound(&self) -> usize {
        // Offsets are sorted
        self.0.last().map_or(0, |l| l.as_usize())
    }
}

/// Values given by their ranges, such as the valid values of a nullable array.
#[derive(Debug, Clone, Copy)]
pub struct Pairs<'a>(pub &'a [[u32; 2]]);

impl Spans for Pairs<'_> {
    #[inline(always)]
    fn count(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn span(&self, i: usize) -> (usize, usize) {
        let [s, e] = self.0[i];
        (s as usize, e as usize)
    }

    #[inline(always)]
    fn sub(&self, start: usize, end: usize) -> Self {
        Self(&self.0[start..end])
    }

    #[inline(always)]
    fn iter(&self) -> impl Iterator<Item = (usize, usize)> {
        self.0.iter().map(|&[s, e]| (s as usize, e as usize))
    }

    #[inline(always)]
    fn data_len(&self) -> usize {
        self.try_data_len()
            .expect("byte array span lengths overflow usize")
    }

    #[inline(always)]
    fn try_data_len(&self) -> Option<usize> {
        self.0
            .iter()
            .try_fold(0usize, |acc, &[s, e]| acc.checked_add((e - s) as usize))
    }

    #[inline(always)]
    fn all_lens_in(&self, lo: usize, hi: usize) -> bool {
        debug_assert!(lo <= hi);
        if let (Ok(lo), Ok(span)) = (u32::try_from(lo), u32::try_from(hi - lo)) {
            return self.0.iter().fold(true, |ok, &[s, e]| {
                ok & (e.wrapping_sub(s).wrapping_sub(lo) <= span)
            });
        }
        false
    }

    #[inline(always)]
    fn start_bound(&self) -> usize {
        self.0.iter().fold(0, |m, &[s, _]| m.max(s)) as usize
    }
}

/// Bytes past the PLAIN encoding that [`encode`] and [`encode_pairs`] may
/// reserve.
pub const PLAIN_SLACK: usize = 16;

/// Appends the PLAIN encoding of the values `data[offsets[i]..offsets[i + 1]]` to `out`.
pub fn encode<O: Offset>(offsets: &[O], data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    check_offsets(offsets, data)?;
    encode_spans::<_, false>(Window::new(offsets), data, out)?;
    Ok(())
}

/// Appends the PLAIN encoding of the values `data[s..e]` of `pairs` to `out`.
pub fn encode_pairs(pairs: &[[u32; 2]], data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    check_pairs(pairs, data)?;
    encode_spans::<_, false>(Pairs(pairs), data, out)?;
    Ok(())
}

/// [`encode`] that also returns the ranges in `data` of the smallest and largest
/// value, if any.
pub fn encode_min_max<O: Offset>(
    offsets: &[O],
    data: &[u8],
    out: &mut Vec<u8>,
) -> Result<Option<MinMax>> {
    check_offsets(offsets, data)?;
    encode_spans::<_, true>(Window::new(offsets), data, out)
}

/// [`encode_pairs`] that also returns the ranges in `data` of the smallest and
/// largest value, if any.
pub fn encode_pairs_min_max(
    pairs: &[[u32; 2]],
    data: &[u8],
    out: &mut Vec<u8>,
) -> Result<Option<MinMax>> {
    check_pairs(pairs, data)?;
    encode_spans::<_, true>(Pairs(pairs), data, out)
}

/// Copies the `N` bytes at `src` to `dst`.
///
/// # Safety
///
/// `src` is readable and `dst` writable for `N` bytes.
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn copy_n<const N: usize>(src: *const u8, dst: *mut u8) {
    // SAFETY: [caller] as the caller guarantees; `[u8; N]` has alignment 1
    unsafe {
        dst.cast::<[u8; N]>()
            .write_unaligned(src.cast::<[u8; N]>().read_unaligned())
    }
}

/// Copies 64 bytes in one load and one store of four vector registers, which LLVM does
/// not turn a loop of into a call to `memcpy`, unlike plain loads and stores.
///
/// # Safety
///
/// `src` is readable and `dst` writable for 64 bytes.
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn copy_64(src: *const u8, dst: *mut u8) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: [caller] NEON is part of the aarch64 baseline; the caller guarantees the bytes
    unsafe {
        use std::arch::aarch64::{vld1q_u8_x4, vst1q_u8_x4};
        vst1q_u8_x4(dst, vld1q_u8_x4(src));
    }

    // Miri does not implement `vst1q_u8_x4`
    #[cfg(all(target_arch = "aarch64", miri))]
    // SAFETY: [caller] as above
    unsafe {
        store_x4(dst, std::arch::aarch64::vld1q_u8_x4(src));
    }

    #[cfg(not(target_arch = "aarch64"))]
    // SAFETY: [caller] as the caller guarantees
    unsafe {
        copy_n::<64>(src, dst)
    }
}

/// Stores `v` as `vst1q_u8_x4` does, with four `vst1q_u8`: the stand-in for it under
/// Miri, which does not implement it.
///
/// # Safety
///
/// `dst` is writable for 64 bytes.
#[cfg(all(target_arch = "aarch64", any(miri, test)))]
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn store_x4(dst: *mut u8, v: std::arch::aarch64::uint8x16x4_t) {
    use std::arch::aarch64::vst1q_u8;

    // SAFETY: [caller] the four stores cover the 64 bytes the caller guarantees
    unsafe {
        vst1q_u8(dst, v.0);
        vst1q_u8(dst.add(16), v.1);
        vst1q_u8(dst.add(32), v.2);
        vst1q_u8(dst.add(48), v.3);
    }
}

/// Copies `len` bytes, at least 16, from `src` to `dst` in words, the last of which
/// may overlap the one before, so that nothing outside the `len` bytes is touched.
///
/// # Safety
///
/// `src` is readable and `dst` writable for `len` bytes.
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn copy_words(src: *const u8, dst: *mut u8, len: usize) {
    debug_assert!(len >= 16);

    // SAFETY: [local] every word lies within the first `len` bytes
    unsafe {
        if len <= 32 {
            copy_n::<16>(src, dst);
            copy_n::<16>(src.add(len - 16), dst.add(len - 16));
        } else if len <= 64 {
            copy_n::<32>(src, dst);
            copy_n::<32>(src.add(len - 32), dst.add(len - 32));
        } else if len <= 96 {
            copy_64(src, dst);
            copy_n::<32>(src.add(len - 32), dst.add(len - 32));
        } else {
            let mut at = 0;
            while at + 64 < len {
                copy_64(src.add(at), dst.add(at));
                at += 64;
            }

            copy_64(src.add(len - 64), dst.add(len - 64));
        }
    }
}

/// Values longer than this are copied with `memcpy`.
const MEMCPY_LEN: usize = 256;

/// The longest value stored in a byte view.
const MAX_INLINE_VIEW: u32 = 12;

/// Spans of fewer values are not checked for a uniform length.
const MIN_UNIFORM: usize = 64;

/// The length of every value of `spans` if they have one of at most 64 bytes, found in
/// chunks that stop at the first that has another.
fn uniform_len<S: Spans>(spans: S) -> Option<usize> {
    const CHUNK: usize = 256;
    let n = spans.count();
    let (s, e) = spans.span(0);
    let len = e - s;
    if len > 64 {
        return None;
    }

    let mut at = 0;
    while at < n {
        let end = (at + CHUNK).min(n);
        if !spans
            .sub(at, end)
            .iter()
            .fold(true, |ok, (s, e)| ok & (e - s == len))
        {
            return None;
        }
        at = end;
    }

    Some(len)
}

/// Appends the PLAIN encoding of `spans` to `out` and, with `STATS`, returns the ranges
/// of their smallest and largest value, in one pass over the source bytes.
///
/// Values of one length, as fixed-width strings, are copied by a loop of their own
/// without per-value length dispatch.
#[inline(never)]
fn encode_spans<S: Spans, const STATS: bool>(
    spans: S,
    data: &[u8],
    out: &mut Vec<u8>,
) -> Result<Option<MinMax>> {
    struct Runner<'a, S: Spans, const STATS: bool> {
        spans: S,
        data: &'a [u8],
        out: &'a mut Vec<u8>,
    }
    impl<S: Spans, const STATS: bool> KernelRunner for Runner<'_, S, STATS> {
        type Output = Result<Option<MinMax>>;

        #[inline(always)]
        fn run<C: CpuToken>(self, token: C) -> Result<Option<MinMax>> {
            encode_spans_dispatch::<S, STATS, C>(self.spans, self.data, self.out, token)
        }
    }
    let use_simd = !cfg!(miri) && spans.count() >= 16;
    crate::dispatch_tiers!(
        Runner::<S, STATS> { spans, data, out };
        when use_simd => Avx2Popcnt, Baseline
    )
}

#[inline(always)]
fn encode_spans_dispatch<S: Spans, const STATS: bool, C: CpuToken>(
    spans: S,
    data: &[u8],
    out: &mut Vec<u8>,
    token: C,
) -> Result<Option<MinMax>> {
    if spans.count() >= MIN_UNIFORM
        && let Some(len) = uniform_len(spans)
    {
        match len {
            ..=16
                if spans
                    .start_bound()
                    .checked_add(16)
                    .is_some_and(|end| end <= data.len()) =>
            {
                return encode_spans_as::<S, STATS, 1, C>(spans, data, out, len, token);
            }
            17..=32 => return encode_spans_as::<S, STATS, 2, C>(spans, data, out, len, token),
            33..=64 => return encode_spans_as::<S, STATS, 3, C>(spans, data, out, len, token),
            _ => {}
        }
    }

    encode_spans_as::<S, STATS, 0, C>(spans, data, out, 0, token)
}

/// Writes the 4-byte little-endian length prefix and payload bytes of `src[s..s + len]`
/// to `dst` without reading back a comparison head word.
///
/// # Safety
///
/// Same buffer bounds and slack preconditions as [`encode_spans_as`].
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn write_span_payload<const WIDTH: u8>(
    src: *const u8,
    dst: *mut u8,
    s: usize,
    len: usize,
    dlen: usize,
) {
    // SAFETY: [caller] caller guarantees `dst` has room for `4 + len` bytes (plus slack for `<= 16`
    // byte values) and `src[s..s + len]` lies within `dlen` bytes.
    unsafe {
        dst.cast::<u32>().write_unaligned((len as u32).to_le());
        let d = dst.add(4);
        if WIDTH == 1 || (WIDTH == 0 && len <= 16 && s + 16 <= dlen) {
            copy_n::<16>(src.add(s), d);
        } else if WIDTH == 2 {
            copy_n::<16>(src.add(s), d);
            copy_n::<16>(src.add(s + len - 16), d.add(len - 16));
        } else if WIDTH == 3 {
            copy_n::<32>(src.add(s), d);
            copy_n::<32>(src.add(s + len - 32), d.add(len - 32));
        } else if (16..=MEMCPY_LEN).contains(&len) {
            copy_words(src.add(s), d, len);
        } else {
            std::ptr::copy_nonoverlapping(src.add(s), d, len);
        }
    }
}

/// Writes the 4-byte little-endian length prefix and payload bytes of `src[s..s + len]`
/// to `dst`, returning the little-endian first 8 bytes (zero-padded only when `len < 8`
/// and slack is unavailable).
///
/// # Safety
///
/// Same buffer bounds and slack preconditions as [`encode_spans_as`].
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn write_span_with_head<const WIDTH: u8>(
    src: *const u8,
    dst: *mut u8,
    s: usize,
    len: usize,
    dlen: usize,
) -> u64 {
    // SAFETY: [caller] caller guarantees `dst` and `src` preconditions match `encode_spans_as`.
    unsafe {
        dst.cast::<u32>().write_unaligned((len as u32).to_le());
        let d = dst.add(4);
        if WIDTH == 1 || (WIDTH == 0 && len <= 16 && s + 16 <= dlen) {
            let w = src.add(s).cast::<[u8; 16]>().read_unaligned();
            d.cast::<[u8; 16]>().write_unaligned(w);
            u64::from_le_bytes(w[..8].try_into().unwrap())
        } else if WIDTH == 2 {
            copy_n::<16>(src.add(s), d);
            copy_n::<16>(src.add(s + len - 16), d.add(len - 16));
            u64::from_le(src.add(s).cast::<u64>().read_unaligned())
        } else if WIDTH == 3 {
            copy_n::<32>(src.add(s), d);
            copy_n::<32>(src.add(s + len - 32), d.add(len - 32));
            u64::from_le(src.add(s).cast::<u64>().read_unaligned())
        } else if (16..=MEMCPY_LEN).contains(&len) {
            copy_words(src.add(s), d, len);
            u64::from_le(src.add(s).cast::<u64>().read_unaligned())
        } else {
            std::ptr::copy_nonoverlapping(src.add(s), d, len);
            let mut head = [0u8; 8];
            let n = len.min(8);
            std::ptr::copy_nonoverlapping(src.add(s), head.as_mut_ptr(), n);
            u64::from_le_bytes(head)
        }
    }
}

#[cold]
#[inline(never)]
fn push_edge_cold<'a>(acc: &mut Extremes<'a>, value: &'a [u8], head: u64, backing: &[u8]) {
    acc.push_edge(value, head, backing);
}

/// Fast loop once `acc`'s min and max already diverge within their first 8 bytes (`depth == 0`),
/// keeping only `(lo, hi, out_off)` live across iterations.
///
/// # Safety
///
/// Same buffer bounds and slack preconditions as [`encode_spans_as`].
#[inline(always)]
#[expect(unsafe_code)]
unsafe fn encode_depth_zero<'a, S: Spans, const WIDTH: u8>(
    spans: S,
    data: &'a [u8],
    dst: *mut u8,
    o: &mut usize,
    total: usize,
    width: usize,
    acc: &mut Extremes<'a>,
) {
    let src = data.as_ptr();
    let dlen = data.len();
    let (mut lo, mut hi) = acc.heads();
    let mut out_off = *o;
    for (s, e) in spans.iter() {
        let len = if WIDTH == 0 { e - s } else { width };
        debug_assert!(s <= e && e <= dlen && e - s == len);
        debug_assert!(out_off + 4 + len <= total);
        // SAFETY: [caller] caller guarantees validated `spans` and `total + PLAIN_SLACK` capacity.
        let head = unsafe { write_span_with_head::<WIDTH>(src, dst.add(out_off), s, len, dlen) };
        let head = prefix_of_head(head, len);
        if !(head > lo && head < hi) {
            push_edge_cold(acc, &data[s..s + len], head, &data[s..]);
            (lo, hi) = acc.heads();
        }
        out_off += 4 + len;
    }
    *o = out_off;
}

/// [`encode_spans`] of values of any length if `WIDTH` is 0, and else of values that
/// all have `width` bytes: up to 16, with 16 bytes of `data` after every start, if
/// `WIDTH` is 1, 17 to 32 if 2, and 33 to 64 if 3.
#[inline(always)]
#[expect(unsafe_code)]
fn encode_spans_as<S: Spans, const STATS: bool, const WIDTH: u8, C: CpuToken>(
    spans: S,
    data: &[u8],
    out: &mut Vec<u8>,
    width: usize,
    token: C,
) -> Result<Option<MinMax>> {
    let n = spans.count();
    if n == 0 {
        return Ok(None);
    }
    let total = spans
        .try_data_len()
        .and_then(|data_len| n.checked_mul(4)?.checked_add(data_len))
        .filter(|total| total.checked_add(PLAIN_SLACK).is_some())
        .ok_or_else(|| ParquetError::general("PLAIN byte array encoding length overflows usize"))?;
    out.reserve(total + PLAIN_SLACK);
    let start = out.len();
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    let src = data.as_ptr();
    let dlen = data.len();

    if !STATS {
        let mut o = 0;
        for (s, e) in spans.iter() {
            let len = if WIDTH == 0 { e - s } else { width };
            debug_assert!(s <= e && e <= dlen && e - s == len);
            debug_assert!(o + 4 + len <= total);
            // SAFETY: [invariant] bounds checked by `total` computation and validated `spans`.
            unsafe { write_span_payload::<WIDTH>(src, dst.add(o), s, len, dlen) };
            o += 4 + len;
        }
        assert!(o == total, "PLAIN length mismatch");
        // SAFETY: [local] the loop initialized `total` bytes after `start`.
        unsafe { out.set_len(start + total) };
        return Ok(None);
    }

    let (first_s, first_e) = spans.span(0);
    let first_len = if WIDTH == 0 { first_e - first_s } else { width };
    // SAFETY: [local] first span fits within `total` and `dlen`.
    unsafe { write_span_payload::<WIDTH>(src, dst, first_s, first_len, dlen) };
    let mut o = 4 + first_len;
    let mut idx = 1usize;
    let mut acc = Extremes::new(&data[first_s..first_s + first_len]);

    // Stay on a direct register/vector comparison against `max` while values arrive in
    // non-decreasing order; unsorted inputs leave after the first drop into the tight
    // `depth > 0` or `depth == 0` loops below.
    if WIDTH == 2 {
        // SAFETY: [invariant] `n > 0` and every span has validated length `width` in `17..=32`.
        let (mut hi_h, mut hi_t) = unsafe {
            (
                u128::from_be_bytes(src.add(first_s).cast::<[u8; 16]>().read_unaligned()),
                u128::from_be_bytes(
                    src.add(first_s + width - 16)
                        .cast::<[u8; 16]>()
                        .read_unaligned(),
                ),
            )
        };
        let mut max_s = first_s;
        let mut broke = None;
        for (s, e) in spans.sub(idx, n).iter() {
            debug_assert!(s <= e && e <= dlen && e - s == width);
            debug_assert!(o + 4 + width <= total);
            // SAFETY: [local] `o + 4 + width <= total` and `s + width <= dlen`.
            let (hb, tb) = unsafe {
                let d = dst.add(o);
                d.cast::<u32>().write_unaligned((width as u32).to_le());
                let hb = src.add(s).cast::<[u8; 16]>().read_unaligned();
                let tb = src.add(s + width - 16).cast::<[u8; 16]>().read_unaligned();
                d.add(4).cast::<[u8; 16]>().write_unaligned(hb);
                d.add(4 + width - 16).cast::<[u8; 16]>().write_unaligned(tb);
                (hb, tb)
            };
            o += 4 + width;
            idx += 1;
            let h = u128::from_be_bytes(hb);
            let t = u128::from_be_bytes(tb);
            if h > hi_h || (h == hi_h && t >= hi_t) {
                (hi_h, hi_t, max_s) = (h, t, s);
            } else {
                broke = Some(s);
                break;
            }
        }
        let Some(bs) = broke else {
            assert!(o == total, "PLAIN length mismatch");
            // SAFETY: [local] the loop initialized `total` bytes after `start`.
            unsafe { out.set_len(start + total) };
            return Ok(Some(MinMax {
                min: (first_s, first_s + width),
                max: (max_s, max_s + width),
            }));
        };
        if max_s != first_s {
            acc.advance_max(&data[max_s..max_s + width]);
        }
        let bval = &data[bs..bs + width];
        acc.push_edge_tier(bval, prefix_key(bval), &data[bs..], token);
    } else if WIDTH == 0 || WIDTH == 3 {
        let mut max_s = first_s;
        let mut max_len = first_len;
        let mut broke = None;
        for (s, e) in spans.sub(idx, n).iter() {
            let len = if WIDTH == 0 { e - s } else { width };
            debug_assert!(s <= e && e <= dlen && e - s == len);
            debug_assert!(o + 4 + len <= total);
            // SAFETY: [invariant] bounds checked by `total` computation and validated `spans`.
            unsafe { write_span_payload::<WIDTH>(src, dst.add(o), s, len, dlen) };
            o += 4 + len;
            idx += 1;
            if greater_from_tier::<C, true>(
                &data[s..s + len],
                &data[max_s..max_s + max_len],
                0,
                token,
            ) {
                (max_s, max_len) = (s, len);
            } else {
                broke = Some((s, len));
                break;
            }
        }
        let Some((bs, blen)) = broke else {
            assert!(o == total, "PLAIN length mismatch");
            // SAFETY: [local] the loop initialized `total` bytes after `start`.
            unsafe { out.set_len(start + total) };
            return Ok(Some(MinMax {
                min: (first_s, first_s + first_len),
                max: (max_s, max_s + max_len),
            }));
        };
        if (max_s, max_len) != (first_s, first_len) {
            acc.advance_max(&data[max_s..max_s + max_len]);
        }
        let bval = &data[bs..bs + blen];
        acc.push_edge_tier(bval, prefix_key(bval), &data[bs..], token);
    }

    // While `min` and `max` still share at least 8 bytes, check equality up to `depth` and
    // compare keys at `depth` in registers; exit permanently once `depth` drops to 0.
    if idx < n && acc.depth_state().0 > 0 {
        let (mut depth, mut min_slice, mut min_head, mut lo, mut hi) = acc.depth_state();
        for (s, e) in spans.sub(idx, n).iter() {
            let len = if WIDTH == 0 { e - s } else { width };
            debug_assert!(s <= e && e <= dlen && e - s == len);
            debug_assert!(o + 4 + len <= total);

            // SAFETY: [invariant] bounds checked by `total` computation and validated `spans`.
            let head = unsafe { write_span_with_head::<WIDTH>(src, dst.add(o), s, len, dlen) };
            let head = prefix_of_head(head, len);
            o += 4 + len;
            idx += 1;

            let inside = len >= depth
                && head == min_head
                && (depth == 8
                    || same_prefix_tier(&data[s + 8..s + len], &min_slice[8..], depth - 8, token))
                && {
                    let tail_start = s + depth;
                    let k = if dlen - tail_start >= 8 {
                        // SAFETY: [local] `dlen - tail_start >= 8`, so 8 bytes from `src + tail_start` are readable.
                        let raw = unsafe {
                            u64::from_le(src.add(tail_start).cast::<u64>().read_unaligned())
                        };
                        prefix_of_head(raw, len - depth)
                    } else {
                        prefix_key(&data[tail_start..s + len])
                    };
                    k > lo && k < hi
                };

            if !inside {
                acc.push_edge_tier(&data[s..s + len], head, &data[s..], token);
                (depth, min_slice, min_head, lo, hi) = acc.depth_state();
                if depth == 0 {
                    break;
                }
            }
        }
    }

    if idx < n {
        // SAFETY: [invariant] `spans.sub(idx, n)` is validated and its output fits in `total + PLAIN_SLACK`.
        unsafe {
            encode_depth_zero::<S, WIDTH>(
                spans.sub(idx, n),
                data,
                dst,
                &mut o,
                total,
                width,
                &mut acc,
            );
        }
    }

    // Not `assert_eq!`, whose reference to `o` kept it in memory, a store per value
    assert!(o == total, "PLAIN length mismatch");

    // SAFETY: [local] the loop initialized the `total` bytes after `start`
    unsafe { out.set_len(start + total) };

    // The extremes are slices of `data`
    let at = |v: &[u8]| {
        let s = v.as_ptr() as usize - src as usize;
        (s, s + v.len())
    };

    Ok(Some(MinMax {
        min: at(acc.min()),
        max: at(acc.max()),
    }))
}

// A few dozen buffers are typical. Keep that table on the stack, but
// retain support for arbitrarily many buffers without copying payloads.
const INLINE_VIEW_BUFFERS: usize = 32;

/// One stable byte slice per view buffer, each resolved once through
/// `AsRef`. Dereferences to the slice table; the table borrows only the
/// buffers, so payload slices outlive it.
pub struct ViewSlices<'data> {
    inline: [&'data [u8]; INLINE_VIEW_BUFFERS],
    heap: Vec<&'data [u8]>,
    len: usize,
}

impl<'data> ViewSlices<'data> {
    /// Resolves each of `buffers` once.
    #[inline]
    pub fn new<T: AsRef<[u8]>>(buffers: &'data [T]) -> Self {
        let mut table = Self {
            inline: [&[]; INLINE_VIEW_BUFFERS],
            heap: Vec::new(),
            len: buffers.len(),
        };
        if buffers.len() <= INLINE_VIEW_BUFFERS {
            for (slice, buffer) in table.inline.iter_mut().zip(buffers) {
                *slice = buffer.as_ref();
            }
        } else {
            table.heap = buffers.iter().map(AsRef::as_ref).collect();
        }
        table
    }
}

impl<'data> std::ops::Deref for ViewSlices<'data> {
    type Target = [&'data [u8]];

    #[inline]
    fn deref(&self) -> &Self::Target {
        if self.len <= INLINE_VIEW_BUFFERS {
            &self.inline[..self.len]
        } else {
            &self.heap
        }
    }
}

/// Appends the PLAIN encoding of validated byte `views` to `out`, optionally
/// updating running `acc` min/max statistics in the same pass.
///
/// `view_bytes` must be the raw little-endian bytes of `views` (`view_bytes.len() == views.len() * 16`),
/// so inline values (`len <= 12`) can be borrowed for `'a` when updating `acc`.
pub fn encode_views<'a>(
    views: &[u128],
    view_bytes: &'a [u8],
    buffers: &[&'a [u8]],
    out: &mut Vec<u8>,
    acc: Option<&mut Option<Extremes<'a>>>,
) {
    if views.is_empty() {
        return;
    }

    assert_eq!(view_bytes.len(), views.len() * 16);

    // A bit set in any length is set in `bits`, so `bits <= 12` means every view is
    // inline
    let (data_len, bits) = views
        .iter()
        .try_fold((0usize, 0u32), |(n, bits), &v| {
            let len = v as u32;
            Some((n.checked_add(len as usize)?, bits | len))
        })
        .expect("PLAIN byte view payload length overflows usize");
    let total = views
        .len()
        .checked_mul(4)
        .and_then(|prefixes| data_len.checked_add(prefixes))
        .filter(|total| total.checked_add(PLAIN_SLACK).is_some())
        .expect("PLAIN byte view encoding length overflows usize");
    let first = views[0] as u32;
    let uniform = || {
        let same = |c: &[u128]| c.iter().fold(true, |ok, &v| ok & (v as u32 == first));
        views.len() >= MIN_UNIFORM && views.chunks(256).all(same)
    };
    let width = match first {
        _ if bits <= MAX_INLINE_VIEW => 1,
        17..=32 if uniform() => 2,
        33..=64 if uniform() => 3,
        _ => 0,
    };

    macro_rules! encode {
        ($stats:literal, $acc:expr) => {
            match width {
                1 => encode_views_impl::<$stats, 1>(views, view_bytes, buffers, out, $acc, total),
                2 => encode_views_impl::<$stats, 2>(views, view_bytes, buffers, out, $acc, total),
                3 => encode_views_impl::<$stats, 3>(views, view_bytes, buffers, out, $acc, total),
                _ => encode_views_impl::<$stats, 0>(views, view_bytes, buffers, out, $acc, total),
            }
        };
    }

    match acc {
        Some(acc) => encode!(true, Some(acc)),
        None => encode!(false, None),
    }
}

/// [`encode_views`] of `views` of `total` PLAIN bytes, of any lengths if `WIDTH` is 0,
/// all inline if 1, which keeps that loop free of the out-of-line path and its
/// registers, and else all of one length out of line: 17 to 32 bytes if `WIDTH` is 2,
/// 33 to 64 if 3.
#[inline(never)]
#[expect(unsafe_code)]
fn encode_views_impl<'a, const STATS: bool, const WIDTH: u8>(
    views: &[u128],
    view_bytes: &'a [u8],
    buffers: &[&'a [u8]],
    out: &mut Vec<u8>,
    mut acc: Option<&mut Option<Extremes<'a>>>,
    total: usize,
) {
    out.reserve(total + PLAIN_SLACK);
    let start = out.len();
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();

    let view_slice = |i: usize, view: u128, len: usize| -> &'a [u8] {
        if len <= 12 {
            &view_bytes[16 * i + 4..16 * i + 4 + len]
        } else {
            let buf_idx = (view >> 64) as u32 as usize;
            let off = (view >> 96) as u32 as usize;
            &buffers[buf_idx][off..off + len]
        }
    };

    let mut ext = if STATS {
        *acc.as_deref_mut()
            .expect("STATS implies acc")
            .get_or_insert_with(|| Extremes::new(view_slice(0, views[0], views[0] as u32 as usize)))
    } else {
        Extremes::new(&[])
    };

    let (mut lo, mut hi) = ext.heads();
    let mut o = 0;

    for (i, &view) in views.iter().enumerate() {
        let len = view as u32 as usize;
        debug_assert!(o + 4 + len <= total);

        if WIDTH == 1 || (WIDTH == 0 && len <= MAX_INLINE_VIEW as usize) {
            // SAFETY: [local] `o <= total`, so `o + 16 <= total + PLAIN_SLACK` is within
            // `out`'s reserved spare capacity. Bytes `0..4 + len` of `view.to_le_bytes()`
            // are the exact 4-byte LE length prefix followed by the inline payload.
            unsafe {
                dst.add(o)
                    .cast::<[u8; 16]>()
                    .write_unaligned(view.to_le_bytes());
            }

            if STATS {
                let head = prefix_of_head((view >> 32) as u64, len);
                if !(head > lo && head < hi) {
                    ext.push_with_head(&view_bytes[16 * i + 4..16 * i + 4 + len], head);
                    (lo, hi) = ext.heads();
                }
            }
        } else {
            let slice = view_slice(i, view, len);

            // SAFETY: [local] `o + 4 + len <= total`, so writing the 4-byte length and `len`
            // payload bytes stays strictly within `out`'s reserved spare capacity.
            unsafe {
                let d = dst.add(o);
                d.cast::<u32>().write_unaligned((len as u32).to_le());
                let d = d.add(4);

                let p = slice.as_ptr();
                if WIDTH == 2 {
                    copy_n::<16>(p, d);
                    copy_n::<16>(p.add(len - 16), d.add(len - 16));
                } else if WIDTH == 3 {
                    copy_n::<32>(p, d);
                    copy_n::<32>(p.add(len - 32), d.add(len - 32));
                } else if !(16..=MEMCPY_LEN).contains(&len) {
                    std::ptr::copy_nonoverlapping(p, d, len);
                } else {
                    copy_words(p, d, len);
                }
            }

            if STATS {
                let head = u64::from_be_bytes(slice[..8].try_into().unwrap());
                if !(head > lo && head < hi) {
                    ext.push_with_head(slice, head);
                    (lo, hi) = ext.heads();
                }
            }
        }

        o += 4 + len;
    }

    debug_assert_eq!(o, total);

    // SAFETY: [local] `o == total` bytes starting at `start` have been initialized above.
    unsafe {
        out.set_len(start + o);
    }

    if STATS && let Some(slot) = acc {
        *slot = Some(ext);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, lengths, or_miri};
    use rand::prelude::*;

    #[test]
    fn view_statistics_use_the_encoded_slice() {
        use std::cell::Cell;

        struct ChangingBuffer(Cell<usize>);

        impl AsRef<[u8]> for ChangingBuffer {
            fn as_ref(&self) -> &[u8] {
                let call = self.0.get();
                self.0.set(call + 1);
                if call == 0 { b"first storage" } else { b"" }
            }
        }

        for count in [1, 65] {
            let buffers: Vec<_> = (0..count).map(|_| ChangingBuffer(Cell::new(0))).collect();
            let view = u128::from(13u32) | (((count - 1) as u128) << 64);
            let view_bytes = view.to_le_bytes();
            let mut out = Vec::new();
            let mut acc = None;
            let slices = ViewSlices::new(&buffers);
            encode_views(&[view], &view_bytes, &slices, &mut out, Some(&mut acc));
            assert!(buffers.iter().all(|b| b.0.get() == 1));
            assert_eq!(decode(&out), [b"first storage".to_vec()]);
            let extrema = acc.unwrap();
            assert_eq!(extrema.min(), b"first storage");
            assert_eq!(extrema.max(), b"first storage");
        }
    }

    /// Exact size of the PLAIN encoding of the values of an offsets window.
    fn plain_len<O: Offset>(offsets: &[O]) -> usize {
        match (offsets.first(), offsets.last()) {
            (Some(first), Some(last)) => {
                last.as_usize().saturating_sub(first.as_usize()) + 4 * (offsets.len() - 1)
            }
            _ => 0,
        }
    }

    fn decode(mut page: &[u8]) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        while !page.is_empty() {
            let len = u32::from_le_bytes(page[..4].try_into().unwrap()) as usize;
            out.push(page[4..4 + len].to_vec());
            page = &page[4 + len..];
        }

        out
    }

    fn min_max(values: &[Vec<u8>]) -> Option<(Vec<u8>, Vec<u8>)> {
        let min = values.iter().min()?.clone();
        let max = values.iter().max()?.clone();
        Some((min, max))
    }

    /// Encodes `values` from a buffer of exactly their bytes after `skip` bytes, through
    /// offsets and through pairs, with and without statistics.
    fn check<O: Offset>(values: &[Vec<u8>], skip: usize) {
        let mut bytes = vec![7u8; skip];
        let mut offsets = vec![O::usize_as(skip)];
        for v in values {
            bytes.extend_from_slice(v);
            offsets.push(O::usize_as(bytes.len()));
        }

        // Exactly as long as the values, so that reads past the end would be caught
        // by the allocator under a checking malloc
        let data: Box<[u8]> = bytes.into_boxed_slice();
        let pairs: Vec<[u32; 2]> = offsets
            .windows(2)
            .map(|w| [w[0].as_usize() as u32, w[1].as_usize() as u32])
            .collect();

        let expected = min_max(values);
        let as_values = |m: Option<MinMax>| {
            m.map(|m| {
                (
                    data[m.min.0..m.min.1].to_vec(),
                    data[m.max.0..m.max.1].to_vec(),
                )
            })
        };

        for mode in 0..4 {
            let mut out = vec![1, 2, 3];
            let stats = match mode {
                0 => encode(&offsets, &data, &mut out).map(|()| None),
                1 => encode_pairs(&pairs, &data, &mut out).map(|()| None),
                2 => encode_min_max(&offsets, &data, &mut out),
                _ => encode_pairs_min_max(&pairs, &data, &mut out),
            }
            .unwrap();

            assert_eq!(out.len(), 3 + plain_len(&offsets));
            assert_eq!(&out[..3], &[1, 2, 3]);
            assert_eq!(decode(&out[3..]), values);

            if mode >= 2 {
                assert_eq!(as_values(stats), expected);
            }
        }
    }

    /// The stand-in Miri runs for `vst1q_u8_x4` writes the same bytes, and no others,
    /// at every alignment of source and destination.
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[test]
    #[expect(unsafe_code)]
    fn four_stores_match_vst1q_u8_x4() {
        use std::arch::aarch64::{vld1q_u8_x4, vst1q_u8_x4};

        let src: Vec<u8> = (0..80u8).map(|i| i ^ 0xa5).collect();
        for from in 0..16 {
            for to in 0..16 {
                let (mut native, mut stand_in) = ([0u8; 96], [0u8; 96]);
                // SAFETY: [local] 64 bytes from `from < 16` lie within the 80 of `src`, and 64
                // from `to < 16` within the 96 of each output
                unsafe {
                    let v = vld1q_u8_x4(src.as_ptr().add(from));
                    vst1q_u8_x4(native.as_mut_ptr().add(to), v);
                    store_x4(stand_in.as_mut_ptr().add(to), v);
                }
                assert_eq!(native, stand_in, "{from} {to}");
                assert_eq!(native[to..to + 64], src[from..from + 64]);
            }
        }
    }

    #[test]
    fn round_trip() {
        let mut rng = StdRng::seed_from_u64(1);
        for n in or_miri(vec![0, 1, 2, 3, 10, 100, 1000], vec![0, 1, 33]) {
            for max_len in [0, 1, 8, 15, 16, 17, 31, 32, 33, 40, 64, 300] {
                let values: Vec<Vec<u8>> = (0..n)
                    .map(|_| {
                        let len = rng.random_range(0..=max_len);
                        (0..len).map(|_| rng.random_range(0..3u8)).collect()
                    })
                    .collect();

                check::<i32>(&values, 0);
                check::<i64>(&values, 5);
            }
        }
    }

    #[test]
    fn every_length_at_the_end_of_the_buffer() {
        for len in lengths(0..=300) {
            for tail in or_miri(vec![0, 1, 7, 16], vec![0, 16]) {
                let mut values: Vec<Vec<u8>> = (0..3).map(|k| vec![b'a' + k as u8; len]).collect();
                values.push(vec![b'q'; tail]);
                values.push(vec![b'b'; len]);
                check::<i32>(&values, 0);
                check::<i64>(&values[2..], 3);
            }
        }
    }

    /// Values of one length take the uniform loops, which must agree with the general
    /// one, up to the end of the buffer and with a last value of another length.
    #[test]
    fn uniform_lengths() {
        let mut rng = StdRng::seed_from_u64(3);
        // Under Miri the edges of the arms of `encode_spans`, at the least
        // count that takes them
        let lens = or_miri((0..=70).collect(), vec![0, 16, 17, 32, 33, 64, 65]);
        for len in lens {
            for n in or_miri(vec![63, 64, 65, 300], vec![64]) {
                let mut values: Vec<Vec<u8>> = (0..n)
                    .map(|_| (0..len).map(|_| rng.random_range(b'a'..b'e')).collect())
                    .collect();
                check::<i32>(&values, 0);
                check::<i64>(&values, 5);
                values.push(vec![b'c'; len + 1]);
                check::<i32>(&values, 0);
            }
        }
    }

    #[test]
    fn ties_on_prefixes() {
        let values: Vec<Vec<u8>> = [
            &b"prefix00b"[..],
            b"prefix00",
            b"prefix00a",
            b"prefix00\0",
            b"prefix0",
            b"prefix00zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
            b"prefix00",
        ]
        .iter()
        .map(|v| v.to_vec())
        .collect();

        check::<i32>(&values, 0);
        let rev: Vec<_> = values.iter().rev().cloned().collect();
        check::<i32>(&rev, 2);
    }

    /// Checks [`Extremes`] and the encoder's min / max against the naive ones, for
    /// `values` and their reverse, sorted and reverse sorted orders.
    fn check_extremes(values: &[Vec<u8>]) {
        let mut sorted = values.to_vec();
        sorted.sort();
        let orders = [
            values.to_vec(),
            values.iter().rev().cloned().collect(),
            sorted.clone(),
            sorted.iter().rev().cloned().collect(),
        ];

        for order in &orders {
            let mut it = order.iter();

            if let Some(first) = it.next() {
                let mut e = Extremes::new(first);
                for v in it {
                    e.push(v);
                }

                let (min, max) = min_max(order).unwrap();
                assert_eq!((e.min(), e.max()), (&min[..], &max[..]), "{order:?}");
            }

            // Under Miri only from an unaligned start
            for skip in or_miri(vec![0, 3], vec![3]) {
                check::<i32>(order, skip);
            }
        }
    }

    #[test]
    fn extremes_on_adversarial_values() {
        let v = |s: &[u8]| s.to_vec();
        let p40 = vec![b'p'; 40];
        let with = |p: &[u8], t: &[u8]| [p, t].concat();
        let cases: Vec<Vec<Vec<u8>>> = vec![
            vec![v(b"")],
            vec![v(b"single value of some length")],
            vec![v(b""), v(b""), v(b"")],
            vec![p40.clone(); or_miri(50, 20)],
            lengths(0..=48).into_iter().map(|n| vec![b'a'; n]).collect(),
            lengths(0..=48).into_iter().map(|n| vec![0u8; n]).collect(),
            lengths(0..=48).into_iter().map(|n| vec![0xFF; n]).collect(),
            vec![
                v(b"ab"),
                v(b"a"),
                v(b""),
                v(b"abc"),
                v(b"ab\0"),
                v(b"ab\0\0"),
            ],
            // A common prefix longer than the shorter value
            vec![
                with(&p40, b"x"),
                with(&p40, b"y"),
                v(&p40[..12]),
                with(&p40, b""),
            ],
            vec![
                with(&p40, b"x"),
                with(&p40, b"y"),
                v(&p40[..39]),
                with(&p40, b"\0"),
            ],
            // A new extreme in the last position, after values sharing a prefix
            (0..or_miri(100u32, 20))
                .map(|i| with(&p40, format!("{i:05}").as_bytes()))
                .chain([v(b"o")])
                .collect(),
            (0..or_miri(100u32, 20))
                .map(|i| with(&p40, format!("{i:05}").as_bytes()))
                .chain([v(b"q")])
                .collect(),
            (0..or_miri(100u32, 20))
                .map(|i| with(&p40, format!("{i:05}").as_bytes()))
                .chain([with(&p40[..17], b"\xff")])
                .collect(),
            vec![
                v(b"\0\0\0\0\0\0\0\0\0"),
                v(b"\0\0\0\0\0\0\0\0"),
                v(b"\xff\xff\xff\xff\xff\xff\xff\xff\0"),
            ],
        ];

        for values in &cases {
            check_extremes(values);
        }

        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..or_miri(3000, 2) {
            let prefix: Vec<u8> = (0..rng.random_range(0..40))
                .map(|_| [0u8, 1, b'a', 0xFF][rng.random_range(0..4)])
                .collect();

            let n = rng.random_range(1..40);
            let values: Vec<Vec<u8>> = (0..n)
                .map(|_| {
                    let keep = rng.random_range(0..=prefix.len());
                    let tail = rng.random_range(0..20);
                    let mut v = prefix
                        [..keep.max(prefix.len() * usize::from(rng.random_bool(0.8)))]
                        .to_vec();

                    v.extend((0..tail).map(|_| [0u8, 1, 0xFF][rng.random_range(0..3)]));
                    v
                })
                .collect();

            check_extremes(&values);
        }
    }

    #[test]
    fn invalid_offsets() {
        let data = [0u8; 10];
        let mut out = Vec::new();
        assert!(encode(&[0i32, 5, 3], &data, &mut out).is_err());
        assert!(encode(&[0i32, 11], &data, &mut out).is_err());
        assert!(encode(&[-1i32, 3], &data, &mut out).is_err());
        assert!(encode_pairs(&[[5, 3]], &data, &mut out).is_err());
        assert!(encode_pairs(&[[0, 3], [9, 11]], &data, &mut out).is_err());
        assert!(encode_pairs_min_max(&[[12, 12]], &data, &mut out).is_err());
        assert!(out.is_empty());
    }

    #[test]
    fn encode_views_roundtrip_and_min_max() {
        use arrow_array::BinaryViewArray;
        use arrow_buffer::ToByteSlice;

        let mut rng = StdRng::seed_from_u64(17);
        // Mixed lengths up to a maximum, then every single length, which takes the
        // uniform loops from 17 bytes, with fewer and more values than they need
        let mixed = [0, 4, 8, 12, 15, 16, 32, 300].map(|max| (0, max, or_miri(400, 64)));
        // Under Miri the edges of the widths of `encode_views`, at the counts
        // around the least that takes them
        let lens = or_miri(
            (0..=70).collect(),
            vec![0, 1, 12, 13, 16, 17, 32, 33, 64, 65],
        );
        let counts = or_miri(vec![63, 64, 200], vec![64]);
        let uniform = lens
            .into_iter()
            .flat_map(|len| counts.iter().map(move |&n| (len, len, n)));
        for (min_len, max_len, n) in mixed.into_iter().chain(uniform) {
            let values: Vec<Vec<u8>> = (0..n)
                .map(|_| {
                    let len = rng.random_range(min_len..=max_len);
                    (0..len).map(|_| rng.random_range(0..4u8)).collect()
                })
                .collect();

            let arr = BinaryViewArray::from_iter_values(values.iter());
            let mut out = vec![9, 8, 7];
            let mut acc = None;
            let buffers: Vec<_> = arr
                .data_buffers()
                .iter()
                .map(|buffer| buffer.as_slice())
                .collect();
            encode_views(
                arr.views(),
                arr.views().to_byte_slice(),
                &buffers,
                &mut out,
                Some(&mut acc),
            );
            assert_eq!(&out[..3], &[9, 8, 7]);
            assert_eq!(decode(&out[3..]), values);
            let ext = acc.unwrap();
            assert_eq!(
                Some((ext.min().to_vec(), ext.max().to_vec())),
                min_max(&values)
            );
            let mut out_no_stats = Vec::new();
            encode_views(
                arr.views(),
                arr.views().to_byte_slice(),
                &buffers,
                &mut out_no_stats,
                None,
            );
            assert_eq!(out_no_stats, &out[3..]);
        }
    }

    #[test]
    fn encode_shared_prefix_sorted_and_tail_boundaries() {
        let mut rng = StdRng::seed_from_u64(42);
        let prefix_lens: &[usize] = or_miri(&[0, 8, 16, 24, 32, 40, 41, 64], &[0, 40]);
        let suffix_lens: &[usize] =
            or_miri(&[0, 1, 7, 8, 16, 24, 26, 32, 33, 55, 56, 57], &[1, 25]);
        let n = or_miri(72usize, 65);
        let drop_points: &[usize] = or_miri(&[1, 2, 16, 65, 71], &[64]);
        for &prefix_len in prefix_lens {
            let prefix: Vec<u8> = (0..prefix_len)
                .map(|i| {
                    if i % 7 == 0 {
                        0xC3
                    } else {
                        b'a' + (i % 26) as u8
                    }
                })
                .collect();
            for &suffix_len in suffix_lens {
                let mut rows: Vec<Vec<u8>> = (0..n)
                    .map(|i| {
                        let mut v = prefix.clone();
                        for j in 0..suffix_len {
                            let b = if j + 2 >= suffix_len {
                                ((i >> (8 * (suffix_len - 1 - j))) & 0xff) as u8
                            } else {
                                b'0' + ((i / 10 + j) % 10) as u8
                            };
                            v.push(b);
                        }
                        v
                    })
                    .collect();
                check_extremes(&rows);
                rows.sort();
                if !cfg!(miri) {
                    check_extremes(&rows);
                }
                // Repeats inside ascending order.
                for i in (1..rows.len()).step_by(3) {
                    rows[i] = rows[i - 1].clone();
                }
                check_extremes(&rows);
                // Ascending prefix followed by a drop below the minimum and mid-range drop.
                for &drop_at in drop_points {
                    let mut dropped = rows.clone();
                    dropped[drop_at] = prefix[..prefix.len().saturating_sub(1)].to_vec();
                    check_extremes(&dropped);
                    dropped[drop_at].push(0);
                    check_extremes(&dropped);
                }
                if !cfg!(miri) {
                    rows.reverse();
                    check_extremes(&rows);
                }
                rows.shuffle(&mut rng);
                check_extremes(&rows);
            }
        }
        // Prefix-of-another, empty, NUL-terminated, and non-ASCII UTF-8 rows across 64/65/96/97B.
        let mut mixed: Vec<Vec<u8>> = vec![
            vec![],
            vec![0],
            b"abc".to_vec(),
            b"abc\0".to_vec(),
            b"abcd".to_vec(),
            "https://example.com/café/".as_bytes().to_vec(),
            "https://example.com/café/\0".as_bytes().to_vec(),
            "https://example.com/café/1".as_bytes().to_vec(),
        ];
        for len in [63, 64, 65, 67, 80, 95, 96, 97, 128, 256, 257] {
            let mut v = vec![b'x'; len];
            v[len - 1] = b'a';
            mixed.push(v.clone());
            v[len - 1] = 0xFF;
            mixed.push(v);
        }
        check_extremes(&mixed);
        mixed.sort();
        if !cfg!(miri) {
            check_extremes(&mixed);
        }
        // Verify payload bytes match between stats and non-stats paths on 64/65/96/97B lengths.
        let mut offsets = vec![0i32];
        let mut data = Vec::new();
        for row in &mixed {
            data.extend_from_slice(row);
            offsets.push(data.len() as i32);
        }
        let mut with_stats = Vec::new();
        let mut without_stats = Vec::new();
        let mm = encode_min_max(&offsets, &data, &mut with_stats)
            .unwrap()
            .unwrap();
        encode(&offsets, &data, &mut without_stats).unwrap();
        assert_eq!(with_stats, without_stats);
        assert_eq!(decode(&with_stats), mixed);
        assert_eq!(
            (
                data[mm.min.0..mm.min.1].to_vec(),
                data[mm.max.0..mm.max.1].to_vec()
            ),
            min_max(&mixed).unwrap()
        );
    }
}
