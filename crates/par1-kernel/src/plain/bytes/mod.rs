//! PLAIN encoding of variable-length byte arrays: each value written as a
//! little-endian `u32` byte length followed by its raw bytes.
//!
//! Encode contiguous offset-indexed slices with [`encode`] (or
//! [`encode_min_max`] to track min/max byte ranges in the same pass),
//! `(start, end)` span pairs with [`encode_pairs`] / [`encode_pairs_min_max`],
//! and 16-byte byte views with [`encode_views`]. Span validation and
//! windowing helpers ([`Spans`], [`Pairs`], [`Window`], [`PLAIN_SLACK`]) let
//! callers split large inputs across page boundaries without re-validating
//! offsets.

use par1_format::errors::Result;
use par1_ir::{Offset, OffsetSlice};

use crate::dispatch::{CpuToken, KernelRunner};
use crate::stats::{
    Extremes, MinMax, greater_from_tier, prefix_key, prefix_of_head, same_prefix_tier,
};

mod spans;
mod writer;

#[cfg(test)]
pub(crate) use spans::SealedSpan;
pub(crate) use spans::SpanSource;
pub use spans::{
    PLAIN_SLACK, Pairs, Spans, Window, check_array_offsets, check_offsets, check_pairs,
};

use writer::{
    MAX_INLINE_VIEW, PlainSpanWriter, SpanLayout, SpanPlan, ViewLayout, ViewPlan, classify_offsets,
    classify_pairs, classify_views,
};

impl<'a, S: SpanSource, const WIDTH: u8> PlainSpanWriter<'a, '_, S, WIDTH> {
    #[inline(always)]
    fn encode_all(&mut self) {
        self.emit_loop::<false>(|_, _, _| true);
    }

    #[inline(always)]
    fn emit_while(&mut self, mut f: impl FnMut(usize, &'a [u8]) -> bool) {
        self.emit_loop::<false>(|s, _, value| f(s, value));
    }

    #[inline(always)]
    fn for_each_with_head(&mut self, mut f: impl FnMut(usize, u64, &'a [u8])) {
        self.emit_loop::<true>(|s, head, value| {
            f(s, head, value);
            true
        });
    }

    #[inline(always)]
    fn emit_next(&mut self) -> Option<(usize, &'a [u8])> {
        let mut out = None;
        self.emit_loop::<false>(|s, _, v| {
            out = Some((s, v));
            false
        });
        out
    }

    #[inline(always)]
    fn emit_while_with_head(&mut self, f: impl FnMut(usize, u64, &'a [u8]) -> bool) {
        self.emit_loop::<true>(f);
    }
}

impl<S: SpanSource> PlainSpanWriter<'_, '_, S, 2> {
    #[inline(always)]
    fn emit_next_ends16(&mut self) -> Option<(usize, [u8; 16], [u8; 16])> {
        let mut out = None;
        self.emit_while_ends16(|s, hb, tb| {
            out = Some((s, hb, tb));
            false
        });
        out
    }
}

/// Appends the PLAIN encoding of the values `data[offsets[i]..offsets[i + 1]]` to `out`.
pub fn encode<O: Offset>(offsets: &[O], data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    let n = offsets.len().saturating_sub(1);
    match O::as_offset_slice(offsets) {
        OffsetSlice::I32(raw) => {
            encode_spans::<_, false>(classify_offsets(raw, data)?, n, out)?;
        }
        OffsetSlice::I64(raw) => {
            encode_spans::<_, false>(classify_offsets(raw, data)?, n, out)?;
        }
    }
    Ok(())
}

/// Appends the PLAIN encoding of the values `data[s..e]` of `pairs` to `out`.
pub fn encode_pairs(pairs: &[[u32; 2]], data: &[u8], out: &mut Vec<u8>) -> Result<()> {
    encode_spans::<_, false>(classify_pairs(pairs, data)?, pairs.len(), out)?;
    Ok(())
}

/// [`encode`] that also returns the ranges in `data` of the smallest and largest
/// value, if any.
pub fn encode_min_max<O: Offset>(
    offsets: &[O],
    data: &[u8],
    out: &mut Vec<u8>,
) -> Result<Option<MinMax>> {
    let n = offsets.len().saturating_sub(1);
    match O::as_offset_slice(offsets) {
        OffsetSlice::I32(raw) => encode_spans::<_, true>(classify_offsets(raw, data)?, n, out),
        OffsetSlice::I64(raw) => encode_spans::<_, true>(classify_offsets(raw, data)?, n, out),
    }
}

/// [`encode_pairs`] that also returns the ranges in `data` of the smallest and
/// largest value, if any.
pub fn encode_pairs_min_max(
    pairs: &[[u32; 2]],
    data: &[u8],
    out: &mut Vec<u8>,
) -> Result<Option<MinMax>> {
    encode_spans::<_, true>(classify_pairs(pairs, data)?, pairs.len(), out)
}

/// Appends the PLAIN encoding of `layout` to `out` and, with `STATS`, returns
/// the ranges of their smallest and largest value, in one pass over the source
/// bytes.
#[inline(never)]
fn encode_spans<S: SpanSource, const STATS: bool>(
    layout: SpanLayout<'_, S>,
    count: usize,
    out: &mut Vec<u8>,
) -> Result<Option<MinMax>> {
    if count == 0 {
        return Ok(None);
    }
    struct Runner<'a, S: SpanSource, const STATS: bool> {
        layout: SpanLayout<'a, S>,
        out: &'a mut Vec<u8>,
    }
    impl<S: SpanSource, const STATS: bool> KernelRunner for Runner<'_, S, STATS> {
        type Output = Result<Option<MinMax>>;

        #[inline(always)]
        fn run<C: CpuToken>(self, token: C) -> Result<Option<MinMax>> {
            match self.layout {
                SpanLayout::Padded16(plan) => {
                    encode_spans_as::<S, STATS, 1, C>(plan, self.out, token)
                }
                SpanLayout::Fixed17To32(plan) => {
                    encode_spans_width2::<S, STATS, C>(plan, self.out, token)
                }
                SpanLayout::Fixed33To64(plan) => {
                    encode_spans_as::<S, STATS, 3, C>(plan, self.out, token)
                }
                SpanLayout::VarLen(plan) => {
                    encode_spans_as::<S, STATS, 0, C>(plan, self.out, token)
                }
            }
        }
    }
    let use_simd = !cfg!(miri) && count >= 16;
    crate::dispatch_tiers!(
        Runner::<S, STATS> { layout, out };
        when use_simd => Avx2Popcnt, Baseline
    )
}

#[cold]
#[inline(never)]
fn push_edge_cold<'a>(acc: &mut Extremes<'a>, value: &'a [u8], head: u64, backing: &[u8]) {
    acc.push_edge(value, head, backing);
}

/// Fast loop once `acc`'s min and max already diverge within their first 8
/// bytes (`depth == 0`), keeping only `(lo, hi)` live across iterations.
#[inline(always)]
fn encode_depth_zero<'a, S: SpanSource, const WIDTH: u8>(
    w: &mut PlainSpanWriter<'a, '_, S, WIDTH>,
    acc: &mut Extremes<'a>,
) {
    let data = w.data();
    let (mut lo, mut hi) = acc.heads();
    w.for_each_with_head(|s, head, value| {
        let head = prefix_of_head(head, value.len());
        if !(head > lo && head < hi) {
            push_edge_cold(acc, value, head, &data[s..]);
            (lo, hi) = acc.heads();
        }
    });
}

/// Shared tail of [`encode_spans_as`] and [`encode_spans_width2`] after the
/// sorted fast path exits on its first out-of-order element.
#[inline(always)]
fn encode_spans_tail<'a, S: SpanSource, const WIDTH: u8, C: CpuToken>(
    w: &mut PlainSpanWriter<'a, '_, S, WIDTH>,
    mut acc: Extremes<'a>,
    token: C,
) -> MinMax {
    let data = w.data();
    let src_addr = data.as_ptr() as usize;

    // While `min` and `max` still share at least 8 bytes, check equality up to
    // `depth` and compare keys at `depth` in registers; exit permanently once
    // `depth` drops to 0.
    if w.has_remaining() && acc.depth_state().0 > 0 {
        let (mut depth, mut min_slice, mut min_head, mut lo, mut hi) = acc.depth_state();
        w.emit_while_with_head(|s, head, val| {
            let len = val.len();
            let head = prefix_of_head(head, len);

            let inside = len >= depth
                && head == min_head
                && (depth == 8 || same_prefix_tier(&val[8..], &min_slice[8..], depth - 8, token))
                && {
                    let tail_start = s + depth;
                    let k = if let Some(raw) = data
                        .get(tail_start..)
                        .and_then(|tail| tail.first_chunk::<8>())
                    {
                        prefix_of_head(u64::from_le_bytes(*raw), len - depth)
                    } else {
                        prefix_key(&val[depth..])
                    };
                    k > lo && k < hi
                };

            if !inside {
                acc.push_edge_tier(val, head, &data[s..], token);
                (depth, min_slice, min_head, lo, hi) = acc.depth_state();
                if depth == 0 {
                    return false;
                }
            }
            true
        });
    }

    if w.has_remaining() {
        encode_depth_zero::<S, WIDTH>(w, &mut acc);
    }

    let at = |v: &[u8]| {
        let s = v.as_ptr() as usize - src_addr;
        (s, s + v.len())
    };

    MinMax {
        min: at(acc.min()),
        max: at(acc.max()),
    }
}

/// Uniform `17..=32`-byte specialization using 128-bit head/tail register
/// comparison while values stay non-decreasing.
#[inline(always)]
fn encode_spans_width2<S: SpanSource, const STATS: bool, C: CpuToken>(
    plan: SpanPlan<'_, S, 2>,
    out: &mut Vec<u8>,
    token: C,
) -> Result<Option<MinMax>> {
    plan.encode(out, |w| {
        if !STATS {
            w.encode_all();
            return None;
        }

        let data = w.data();
        let width = w.width();
        let (first_s, first_h, first_t) = w.emit_next_ends16()?;
        let mut hi_h = u128::from_be_bytes(first_h);
        let mut hi_t = u128::from_be_bytes(first_t);
        let mut max_s = first_s;
        let mut broke = None;
        w.emit_while_ends16(|s, hb, tb| {
            let h = u128::from_be_bytes(hb);
            let t = u128::from_be_bytes(tb);
            if h > hi_h || (h == hi_h && t >= hi_t) {
                (hi_h, hi_t, max_s) = (h, t, s);
                true
            } else {
                broke = Some(s);
                false
            }
        });
        let Some(bs) = broke else {
            return Some(MinMax {
                min: (first_s, first_s + width),
                max: (max_s, max_s + width),
            });
        };
        let mut acc = Extremes::new(&data[first_s..first_s + width]);
        if max_s != first_s {
            acc.advance_max(&data[max_s..max_s + width]);
        }
        let bval = &data[bs..bs + width];
        acc.push_edge_tier(bval, prefix_key(bval), &data[bs..], token);
        Some(encode_spans_tail::<S, 2, C>(w, acc, token))
    })
}

/// Encodes `plan` using width specialization `WIDTH` (`0` general, `1` uniform
/// `<= 16` with 16-byte source slack, `3` uniform `33..=64`).
#[inline(always)]
fn encode_spans_as<S: SpanSource, const STATS: bool, const WIDTH: u8, C: CpuToken>(
    plan: SpanPlan<'_, S, WIDTH>,
    out: &mut Vec<u8>,
    token: C,
) -> Result<Option<MinMax>> {
    plan.encode(out, |w| {
        if !STATS {
            w.encode_all();
            return None;
        }

        let data = w.data();
        let (first_s, first_val) = w.emit_next()?;
        let first_len = first_val.len();
        let mut acc = Extremes::new(first_val);

        if WIDTH == 0 || WIDTH == 3 {
            let mut max_s = first_s;
            let mut max_len = first_len;
            let mut broke = None;
            w.emit_while(|s, val| {
                let len = val.len();
                if greater_from_tier::<C, true>(val, &data[max_s..max_s + max_len], 0, token) {
                    (max_s, max_len) = (s, len);
                    true
                } else {
                    broke = Some((s, len));
                    false
                }
            });
            let Some((bs, blen)) = broke else {
                return Some(MinMax {
                    min: (first_s, first_s + first_len),
                    max: (max_s, max_s + max_len),
                });
            };
            if (max_s, max_len) != (first_s, first_len) {
                acc.advance_max(&data[max_s..max_s + max_len]);
            }
            let bval = &data[bs..bs + blen];
            acc.push_edge_tier(bval, prefix_key(bval), &data[bs..], token);
        }

        Some(encode_spans_tail::<S, WIDTH, C>(w, acc, token))
    })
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
/// `view_bytes` must be the raw little-endian bytes of `views`
/// (`view_bytes.len() == views.len() * 16`), so inline values (`len <= 12`)
/// can be borrowed for `'a` when updating `acc`.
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

    let layout = classify_views(views, view_bytes, buffers);
    macro_rules! encode {
        ($stats:literal, $acc:expr) => {
            match layout {
                ViewLayout::Inline(plan) => encode_views_impl::<$stats, 1>(plan, out, $acc),
                ViewLayout::Fixed17To32(plan) => encode_views_impl::<$stats, 2>(plan, out, $acc),
                ViewLayout::Fixed33To64(plan) => encode_views_impl::<$stats, 3>(plan, out, $acc),
                ViewLayout::Mixed(plan) => encode_views_impl::<$stats, 0>(plan, out, $acc),
            }
        };
    }

    match acc {
        Some(acc) => encode!(true, Some(acc)),
        None => encode!(false, None),
    }
}

/// Updates running byte-slice extremes for one view value, avoiding a
/// multi-call-site closure that LLVM may outline on the hot encode loop.
#[inline(always)]
fn update_view_extremes<'a, const WIDTH: u8>(
    view: u128,
    slice: &'a [u8],
    ext: &mut Extremes<'a>,
    lo: &mut u64,
    hi: &mut u64,
) {
    let len = view as u32 as usize;
    let head = if WIDTH == 1 || (WIDTH == 0 && len <= MAX_INLINE_VIEW as usize) {
        prefix_of_head((view >> 32) as u64, len)
    } else {
        u64::from_be_bytes(slice[..8].try_into().unwrap())
    };
    if !(head > *lo && head < *hi) {
        ext.push_with_head(slice, head);
        (*lo, *hi) = ext.heads();
    }
}

/// Encodes `plan` using width specialization `WIDTH` (`0` mixed, `1` all
/// inline, `2` uniform `17..=32`, `3` uniform `33..=64`).
#[inline(never)]
fn encode_views_impl<'a, const STATS: bool, const WIDTH: u8>(
    plan: ViewPlan<'a, '_, WIDTH>,
    out: &mut Vec<u8>,
    acc: Option<&mut Option<Extremes<'a>>>,
) {
    plan.encode(out, |w| {
        if !STATS {
            while w.emit_next().is_some() {}
            return;
        }

        let Some((first_view, first_slice)) = w.emit_next() else {
            return;
        };
        let slot = acc.expect("STATS implies acc");
        let (mut ext, seeded) = match *slot {
            Some(ext) => (ext, false),
            None => (Extremes::new(first_slice), true),
        };
        let (mut lo, mut hi) = ext.heads();
        if !seeded {
            update_view_extremes::<WIDTH>(first_view, first_slice, &mut ext, &mut lo, &mut hi);
        }
        while let Some((view, slice)) = w.emit_next() {
            update_view_extremes::<WIDTH>(view, slice, &mut ext, &mut lo, &mut hi);
        }
        *slot = Some(ext);
    });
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
        // by the allocator under a checking malloc.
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

    #[test]
    fn round_trip() {
        let mut rng = StdRng::seed_from_u64(1);
        let max_lens: &[usize] = or_miri(
            &[0, 1, 8, 15, 16, 17, 31, 32, 33, 40, 64, 300],
            &[0, 1, 15, 16, 32, 64, 150],
        );
        for n in or_miri(vec![0, 1, 2, 3, 10, 100, 1000], vec![0, 1, 17]) {
            for &max_len in max_lens {
                let values: Vec<Vec<u8>> = (0..n)
                    .map(|_| {
                        let len = rng.random_range(0..=max_len);
                        (0..len).map(|_| rng.random_range(0..3u8)).collect()
                    })
                    .collect();

                check::<i32>(&values, 0);
                if !cfg!(miri) || n == 17 {
                    check::<i64>(&values, 5);
                }
            }
        }
    }

    #[test]
    fn every_length_at_the_end_of_the_buffer() {
        for len in lengths(0..=or_miri(300, 140)) {
            for tail in or_miri(vec![0, 1, 7, 16], vec![16]) {
                let mut values: Vec<Vec<u8>> = (0..3).map(|k| vec![b'a' + k as u8; len]).collect();
                values.push(vec![b'q'; tail]);
                values.push(vec![b'b'; len]);
                check::<i32>(&values, 0);
                if !cfg!(miri) || len <= 33 || len >= 127 {
                    check::<i64>(&values[2..], 3);
                }
            }
        }
    }

    /// Values of one length take the uniform loops, which must agree with the general
    /// one, up to the end of the buffer and with a last value of another length.
    #[test]
    fn uniform_lengths() {
        let mut rng = StdRng::seed_from_u64(3);
        let lens = or_miri((0..=70).collect(), vec![0, 16, 17, 32, 65]);
        for len in lens {
            for n in or_miri(vec![63, 64, 65, 300], vec![64]) {
                let mut values: Vec<Vec<u8>> = (0..n)
                    .map(|_| (0..len).map(|_| rng.random_range(b'a'..b'e')).collect())
                    .collect();
                check::<i32>(&values, 0);
                if !cfg!(miri) || len == 16 {
                    check::<i64>(&values, 5);
                }
                if !cfg!(miri) || matches!(len, 16 | 32 | 65) {
                    values.push(vec![b'c'; len + 1]);
                    check::<i32>(&values, 0);
                }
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

        for (idx, order) in orders.iter().enumerate() {
            let mut it = order.iter();

            if let Some(first) = it.next() {
                let mut e = Extremes::new(first);
                for v in it {
                    e.push(v);
                }

                let (min, max) = min_max(order).unwrap();
                assert_eq!((e.min(), e.max()), (&min[..], &max[..]), "{order:?}");
            }

            if !cfg!(miri) || idx == 0 {
                for skip in or_miri(vec![0, 3], vec![3]) {
                    check::<i32>(order, skip);
                }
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
        let mixed = [0, 4, 8, 12, 15, 16, 32, 300].map(|max| (0, max, or_miri(400, 24)));
        let lens = or_miri((0..=70).collect(), vec![0, 1, 12, 13, 16, 32, 65]);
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
        let shapes: Vec<(usize, usize)> = if cfg!(miri) {
            vec![(0, 1), (40, 25)]
        } else {
            let prefix_lens = [0, 8, 16, 24, 32, 40, 41, 64];
            let suffix_lens = [0, 1, 7, 8, 16, 24, 26, 32, 33, 55, 56, 57];
            prefix_lens
                .into_iter()
                .flat_map(|p| suffix_lens.into_iter().map(move |s| (p, s)))
                .collect()
        };
        let n = or_miri(72usize, 65);
        let drop_points: &[usize] = or_miri(&[1, 2, 16, 65, 71], &[64]);
        for (prefix_len, suffix_len) in shapes {
            let prefix: Vec<u8> = (0..prefix_len)
                .map(|i| {
                    if i % 7 == 0 {
                        0xC3
                    } else {
                        b'a' + (i % 26) as u8
                    }
                })
                .collect();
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
            if !cfg!(miri) {
                check_extremes(&rows);
                rows.sort();
                check_extremes(&rows);
            }
            for i in (1..rows.len()).step_by(3) {
                rows[i] = rows[i - 1].clone();
            }
            check_extremes(&rows);
            for &drop_at in drop_points {
                let mut dropped = rows.clone();
                dropped[drop_at] = prefix[..prefix.len().saturating_sub(1)].to_vec();
                check_extremes(&dropped);
                if !cfg!(miri) {
                    dropped[drop_at].push(0);
                    check_extremes(&dropped);
                }
            }
            if !cfg!(miri) {
                rows.reverse();
                check_extremes(&rows);
            }
            rows.shuffle(&mut rng);
            check_extremes(&rows);
        }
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
