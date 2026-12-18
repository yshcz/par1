//! Validated sequential PLAIN byte-array and byte-view writers isolating
//! unaligned word copies and slack-padded output writes.

use std::marker::PhantomData;

use par1_format::errors::Result;
use par1_ir::Offset;

use super::spans::{
    PLAIN_SLACK, Pairs, SpanSource, ViewInputs, Window, check_offsets, check_pairs,
    classify_span_width, classify_view_stats, plain_total_len,
};

/// Values longer than this are copied with `memcpy`.
const MEMCPY_LEN: usize = 256;

/// The longest value stored inline in a byte view.
pub(super) const MAX_INLINE_VIEW: u32 = 12;

/// Copies `N` bytes from `src` to `dst`.
///
/// # Safety
///
/// `src` must be readable and `dst` writable for `N` bytes.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "unaligned fixed-width byte copy within caller-verified bounds"
)]
unsafe fn copy_n<const N: usize>(src: *const u8, dst: *mut u8) {
    // SAFETY: [caller] caller guarantees `N` readable source and writable destination bytes.
    unsafe {
        dst.cast::<[u8; N]>()
            .write_unaligned(src.cast::<[u8; N]>().read_unaligned());
    }
}

/// Copies 64 bytes in four vector registers so LLVM avoids turning short
/// fixed-size copies into calls to `memcpy`.
///
/// # Safety
///
/// `src` must be readable and `dst` writable for 64 bytes.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "64-byte NEON or unaligned array copy within caller-verified bounds"
)]
unsafe fn copy_64(src: *const u8, dst: *mut u8) {
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    // SAFETY: [caller] NEON is baseline on aarch64 and caller guarantees 64 bytes.
    unsafe {
        use std::arch::aarch64::{vld1q_u8_x4, vst1q_u8_x4};
        vst1q_u8_x4(dst, vld1q_u8_x4(src));
    }

    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    // SAFETY: [caller] caller guarantees 64 bytes.
    unsafe {
        copy_n::<64>(src, dst);
    }
}

#[cold]
#[inline(never)]
#[expect(
    unsafe_code,
    reason = "non-overlapping byte copy within caller-verified bounds"
)]
unsafe fn copy_plain_slow<const HEAD: bool>(p: *const u8, d: *mut u8, len: usize) -> u64 {
    // SAFETY: [caller] `p` is readable and `d` writable for `len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(p, d, len);
        if !HEAD {
            return 0;
        }
        let mut head = [0u8; 8];
        std::ptr::copy_nonoverlapping(p, head.as_mut_ptr(), len.min(8));
        u64::from_le_bytes(head)
    }
}

/// Copies `len` bytes for PLAIN payload encoding under `WIDTH` (`0` general,
/// `2` uniform `17..=32`, `3` uniform `33..=64`), returning the 8-byte
/// little-endian head prefix when `HEAD == true`.
///
/// # Safety
///
/// `p` must be readable and `d` writable for `len` bytes, and `len` must match
/// `WIDTH` (`17..=32` for `2`, `33..=64` for `3`).
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "unaligned payload copy and head prefix load within caller-verified bounds"
)]
unsafe fn copy_plain_body<const WIDTH: u8, const HEAD: bool>(
    p: *const u8,
    d: *mut u8,
    len: usize,
) -> u64 {
    // SAFETY: [caller] `p` is readable and `d` writable for `len` bytes.
    unsafe {
        if WIDTH == 2 || (WIDTH == 0 && (16..=32).contains(&len)) {
            copy_n::<16>(p, d);
            copy_n::<16>(p.add(len - 16), d.add(len - 16));
        } else if WIDTH == 3 || (WIDTH == 0 && (33..=64).contains(&len)) {
            copy_n::<32>(p, d);
            copy_n::<32>(p.add(len - 32), d.add(len - 32));
        } else if WIDTH == 0 && (65..=96).contains(&len) {
            copy_64(p, d);
            copy_n::<32>(p.add(len - 32), d.add(len - 32));
        } else if WIDTH == 0 && (97..=MEMCPY_LEN).contains(&len) {
            let mut at = 0;
            while at + 64 < len {
                copy_64(p.add(at), d.add(at));
                at += 64;
            }
            copy_64(p.add(len - 64), d.add(len - 64));
        } else {
            return copy_plain_slow::<HEAD>(p, d, len);
        }
        if HEAD {
            u64::from_le(p.cast::<u64>().read_unaligned())
        } else {
            0
        }
    }
}

/// Width-classified byte-array spans carrying the proof required by each
/// specialized [`PlainSpanWriter`] loop.
pub(super) enum SpanLayout<'a, S: SpanSource> {
    Padded16(SpanPlan<'a, S, 1>),
    Fixed17To32(SpanPlan<'a, S, 2>),
    Fixed33To64(SpanPlan<'a, S, 3>),
    VarLen(SpanPlan<'a, S, 0>),
}

#[inline(always)]
fn classify_spans<S: SpanSource>(spans: S, data: &[u8]) -> SpanLayout<'_, S> {
    match classify_span_width(spans, data.len()) {
        (1, width) => SpanLayout::Padded16(SpanPlan { spans, data, width }),
        (2, width) => SpanLayout::Fixed17To32(SpanPlan { spans, data, width }),
        (3, width) => SpanLayout::Fixed33To64(SpanPlan { spans, data, width }),
        _ => SpanLayout::VarLen(SpanPlan {
            spans,
            data,
            width: 0,
        }),
    }
}

#[inline]
pub(super) fn classify_offsets<'a, O: Offset>(
    offsets: &'a [O],
    data: &'a [u8],
) -> Result<SpanLayout<'a, Window<'a, O>>>
where
    Window<'a, O>: SpanSource,
{
    check_offsets(offsets, data)?;
    Ok(classify_spans(Window::new(offsets), data))
}

#[inline]
pub(super) fn classify_pairs<'a>(
    pairs: &'a [[u32; 2]],
    data: &'a [u8],
) -> Result<SpanLayout<'a, Pairs<'a>>> {
    check_pairs(pairs, data)?;
    Ok(classify_spans(Pairs(pairs), data))
}

/// Validated encoding plan for `WIDTH` (`0` variable, `1` uniform `<= 16` with
/// 16B source slack, `2` uniform `17..=32`, `3` uniform `33..=64`).
pub(super) struct SpanPlan<'a, S: SpanSource, const WIDTH: u8> {
    spans: S,
    data: &'a [u8],
    width: usize,
}

impl<'a, S: SpanSource, const WIDTH: u8> SpanPlan<'a, S, WIDTH> {
    /// Reserves the exact PLAIN byte length plus [`PLAIN_SLACK`] in `out`,
    /// drives `f` with a sequential [`PlainSpanWriter`], verifies every span
    /// was emitted, and commits the initialized bytes to `out`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "commit Vec length after PlainSpanWriter emits all validated spans"
    )]
    pub(super) fn encode<R>(
        self,
        out: &mut Vec<u8>,
        f: impl for<'w> FnOnce(&mut PlainSpanWriter<'a, 'w, S, WIDTH>) -> R,
    ) -> Result<R> {
        let (n, total) = (self.spans.count(), plain_total_len(self.spans)?);
        out.reserve(total + PLAIN_SLACK);
        let start = out.len();
        let base_dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        let mut w = PlainSpanWriter {
            spans: self.spans,
            data: self.data,
            width: self.width,
            next: 0,
            n,
            dst: base_dst,
            out_off: 0,
            _scope: PhantomData,
        };
        let res = f(&mut w);
        assert!(
            std::ptr::eq(w.dst, base_dst) && w.next == n && w.out_off == total,
            "PLAIN length mismatch"
        );
        // SAFETY: [invariant] all `n` spans emitted sequentially into `base_dst`, initializing `total` bytes.
        unsafe { out.set_len(start + total) };
        Ok(res)
    }
}

/// Sequential PLAIN encoder over a [`SpanPlan`], advancing once per span so
/// both source reads and slack-padded destination writes stay strictly in bounds
/// without per-item bounds checks.
pub(super) struct PlainSpanWriter<'a, 'w, S: SpanSource, const WIDTH: u8> {
    spans: S,
    data: &'a [u8],
    width: usize,
    next: usize,
    n: usize,
    dst: *mut u8,
    out_off: usize,
    _scope: PhantomData<fn(&'w ()) -> &'w ()>,
}

impl<'a, S: SpanSource, const WIDTH: u8> PlainSpanWriter<'a, '_, S, WIDTH> {
    #[inline(always)]
    pub(super) fn data(&self) -> &'a [u8] {
        self.data
    }

    #[inline(always)]
    pub(super) fn width(&self) -> usize {
        self.width
    }

    #[inline(always)]
    pub(super) fn has_remaining(&self) -> bool {
        self.next < self.n
    }

    /// Writes one span's length prefix and payload at `dst`, returning
    /// `(head_le, value)` when `HEAD == true` (or `(0, value)` otherwise).
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned length-prefixed payload write within validated span and slack"
    )]
    unsafe fn write_payload<const HEAD: bool>(
        data: &'a [u8],
        src: *const u8,
        dlen: usize,
        dst: *mut u8,
        s: usize,
        len: usize,
    ) -> (u64, &'a [u8]) {
        // SAFETY: [caller] validated span (`s + len <= dlen`), `WIDTH` invariants, and
        // `dst` writable for `4 + len` bytes plus `PLAIN_SLACK`.
        unsafe {
            dst.cast::<u32>().write_unaligned((len as u32).to_le());
            let (p, d) = (src.add(s), dst.add(4));
            let head = if WIDTH == 1 || (WIDTH == 0 && len <= 16 && dlen - s >= 16) {
                let w = p.cast::<[u8; 16]>().read_unaligned();
                d.cast::<[u8; 16]>().write_unaligned(w);
                if HEAD {
                    u64::from_le_bytes(w[..8].try_into().unwrap())
                } else {
                    0
                }
            } else {
                copy_plain_body::<WIDTH, HEAD>(p, d, len)
            };
            (head, data.get_unchecked(s..s + len))
        }
    }

    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "sequential pointer writes over validated spans and reserved output"
    )]
    pub(super) fn emit_loop<const HEAD: bool>(
        &mut self,
        mut f: impl FnMut(usize, u64, &'a [u8]) -> bool,
    ) {
        let (data, width) = (self.data, self.width);
        let (src, dlen) = (data.as_ptr(), data.len());
        // SAFETY: [invariant] `self.out_off <= total` within reserved output buffer.
        let mut dst = unsafe { self.dst.add(self.out_off) };
        let mut count = 0usize;
        for (s, e) in self.spans.sub(self.next, self.n).iter() {
            let len = if WIDTH == 0 { e - s } else { width };
            // SAFETY: [invariant] validated span and reserved output capacity.
            let (head, value) =
                unsafe { Self::write_payload::<HEAD>(data, src, dlen, dst, s, len) };
            // SAFETY: [invariant] advancing `dst` stays within `base_dst..base_dst + total`.
            dst = unsafe { dst.add(4 + len) };
            count += 1;
            if !f(s, head, value) {
                break;
            }
        }
        self.next += count;
        // SAFETY: [invariant] `dst >= self.dst` within the same reserved allocation.
        self.out_off = unsafe { dst.offset_from(self.dst) as usize };
    }
}

impl<S: SpanSource> PlainSpanWriter<'_, '_, S, 2> {
    /// Emits remaining uniform `17..=32`-byte spans in a tight iterator loop
    /// while `f(start, head16, tail16)` returns `true`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned 16-byte head/tail copies for validated 17..=32-byte spans"
    )]
    pub(super) fn emit_while_ends16(
        &mut self,
        mut f: impl FnMut(usize, [u8; 16], [u8; 16]) -> bool,
    ) {
        let (src, width) = (self.data.as_ptr(), self.width);
        // SAFETY: [invariant] `self.out_off <= total` within reserved output buffer.
        let mut dst = unsafe { self.dst.add(self.out_off) };
        let mut count = 0usize;
        for (s, _e) in self.spans.sub(self.next, self.n).iter() {
            // SAFETY: [invariant] `WIDTH == 2` guarantees `width in 17..=32` and valid bounds.
            let (hb, tb) = unsafe {
                dst.cast::<u32>().write_unaligned((width as u32).to_le());
                let hb = src.add(s).cast::<[u8; 16]>().read_unaligned();
                let tb = src.add(s + width - 16).cast::<[u8; 16]>().read_unaligned();
                dst.add(4).cast::<[u8; 16]>().write_unaligned(hb);
                dst.add(4 + width - 16)
                    .cast::<[u8; 16]>()
                    .write_unaligned(tb);
                dst = dst.add(4 + width);
                (hb, tb)
            };
            count += 1;
            if !f(s, hb, tb) {
                break;
            }
        }
        self.next += count;
        // SAFETY: [invariant] `dst >= self.dst` within the same reserved allocation.
        self.out_off = unsafe { dst.offset_from(self.dst) as usize };
    }
}

/// Width-classified byte-view encoding plan.
pub(super) enum ViewLayout<'a, 'b> {
    Inline(ViewPlan<'a, 'b, 1>),
    Fixed17To32(ViewPlan<'a, 'b, 2>),
    Fixed33To64(ViewPlan<'a, 'b, 3>),
    Mixed(ViewPlan<'a, 'b, 0>),
}

/// Validated byte-view plan carrying `total` and `WIDTH` proof for [`PlainViewWriter`].
pub(super) struct ViewPlan<'a, 'b, const WIDTH: u8>(ViewInputs<'a, 'b>);

pub(super) fn classify_views<'a, 'b>(
    views: &'b [u128],
    view_bytes: &'a [u8],
    buffers: &'b [&'a [u8]],
) -> ViewLayout<'a, 'b> {
    assert_eq!(view_bytes.len(), views.len() * 16);
    let (total, class) = classify_view_stats(views, MAX_INLINE_VIEW);
    let inp = ViewInputs {
        views,
        view_bytes,
        buffers,
        total,
    };
    match class {
        1 => ViewLayout::Inline(ViewPlan(inp)),
        2 => ViewLayout::Fixed17To32(ViewPlan(inp)),
        3 => ViewLayout::Fixed33To64(ViewPlan(inp)),
        _ => ViewLayout::Mixed(ViewPlan(inp)),
    }
}

impl<'a, 'b, const WIDTH: u8> ViewPlan<'a, 'b, WIDTH> {
    /// Reserves `total + PLAIN_SLACK` bytes in `out`, drives `f` with a
    /// sequential [`PlainViewWriter`], verifies every view was emitted, and
    /// commits the initialized bytes to `out`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "commit Vec length after PlainViewWriter emits all validated views"
    )]
    pub(super) fn encode<R>(
        self,
        out: &mut Vec<u8>,
        f: impl for<'w> FnOnce(&mut PlainViewWriter<'a, 'b, 'w, WIDTH>) -> R,
    ) -> R {
        let inp = self.0;
        assert_eq!(inp.view_bytes.len(), inp.views.len() * 16);
        out.reserve(inp.total + PLAIN_SLACK);
        let start = out.len();
        let base_dst = out.spare_capacity_mut().as_mut_ptr().cast::<u8>();
        let mut w = PlainViewWriter {
            inp,
            next: 0,
            dst: base_dst,
            out_off: 0,
            _scope: PhantomData,
        };
        let res = f(&mut w);
        assert!(
            std::ptr::eq(w.dst, base_dst) && w.next == inp.views.len() && w.out_off == inp.total,
            "PLAIN length mismatch"
        );
        // SAFETY: [invariant] all views emitted sequentially into `base_dst`, initializing `inp.total` bytes.
        unsafe { out.set_len(start + inp.total) };
        res
    }
}

/// Sequential PLAIN encoder over a [`ViewPlan`].
pub(super) struct PlainViewWriter<'a, 'b, 'w, const WIDTH: u8> {
    inp: ViewInputs<'a, 'b>,
    next: usize,
    dst: *mut u8,
    out_off: usize,
    _scope: PhantomData<fn(&'w ()) -> &'w ()>,
}

impl<'a, const WIDTH: u8> PlainViewWriter<'a, '_, '_, WIDTH> {
    /// Emits the next view to the PLAIN buffer, returning `(view, payload_slice)`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unaligned view payload write within validated buffers and output slack"
    )]
    pub(super) fn emit_next(&mut self) -> Option<(u128, &'a [u8])> {
        let i = self.next;
        let &view = self.inp.views.get(i)?;
        self.next = i + 1;
        let len = view as u32 as usize;

        if WIDTH == 1 || (WIDTH == 0 && len <= MAX_INLINE_VIEW as usize) {
            // SAFETY: [invariant] `self.out_off + 4 + len <= total`, so `self.out_off + 16 <= total + PLAIN_SLACK`;
            // `view_bytes.len() == views.len() * 16` and `len <= 12`, so `16 * i + 4 + len <= view_bytes.len()`.
            let slice = unsafe {
                self.dst
                    .add(self.out_off)
                    .cast::<[u8; 16]>()
                    .write_unaligned(view.to_le_bytes());
                self.inp
                    .view_bytes
                    .get_unchecked(16 * i + 4..16 * i + 4 + len)
            };
            self.out_off += 4 + len;
            return Some((view, slice));
        }

        let buf_idx = (view >> 64) as u32 as usize;
        let off = (view >> 96) as u32 as usize;
        let end = off.checked_add(len).expect("byte view range overflow");
        let slice = &self.inp.buffers[buf_idx][off..end];

        // SAFETY: [invariant] `self.out_off + 4 + len <= total`, `slice.len() == len`, and for
        // `WIDTH == 2` / `3`, `classify_views` verified `len in 17..=32` / `33..=64`.
        unsafe {
            let d = self.dst.add(self.out_off);
            d.cast::<u32>().write_unaligned((len as u32).to_le());
            copy_plain_body::<WIDTH, false>(slice.as_ptr(), d.add(4), len);
        }
        self.out_off += 4 + len;
        Some((view, slice))
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::{SpanLayout, ViewLayout, classify_offsets, classify_views};

    #[test]
    fn span_writer_panic_and_early_exit_leave_out_unchanged() {
        let data = b"abcdef";
        let offsets = [0i32, 3, 6];

        let mut out = vec![0xAAu8, 0xBB];
        let res = catch_unwind(AssertUnwindSafe(|| {
            let SpanLayout::VarLen(plan) = classify_offsets(&offsets, data).unwrap() else {
                panic!("expected variable-length layout");
            };
            let _ = plan.encode(&mut out, |w| {
                w.emit_loop::<false>(|_, _, _| false);
                panic!("abort mid-encode");
            });
        }));
        assert!(res.is_err());
        assert_eq!(out, [0xAA, 0xBB]);

        let res = catch_unwind(AssertUnwindSafe(|| {
            let SpanLayout::VarLen(plan) = classify_offsets(&offsets, data).unwrap() else {
                panic!("expected variable-length layout");
            };
            let _ = plan.encode(&mut out, |w| {
                w.emit_loop::<false>(|_, _, _| false);
            });
        }));
        assert!(res.is_err());
        assert_eq!(out, [0xAA, 0xBB]);
    }

    #[test]
    fn view_writer_panic_and_early_exit_leave_out_unchanged() {
        let v0 = u128::from(3u32) | (u128::from(u32::from_le_bytes(*b"abc\0")) << 32);
        let v1 = u128::from(3u32) | (u128::from(u32::from_le_bytes(*b"def\0")) << 32);
        let views = [v0, v1];
        let mut view_bytes = Vec::new();
        for v in views {
            view_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let mut out = vec![0xCCu8, 0xDD];
        let res = catch_unwind(AssertUnwindSafe(|| {
            let ViewLayout::Inline(plan) = classify_views(&views, &view_bytes, &[]) else {
                panic!("expected inline layout");
            };
            plan.encode(&mut out, |w| {
                let _ = w.emit_next();
                panic!("abort mid-view-encode");
            });
        }));
        assert!(res.is_err());
        assert_eq!(out, [0xCC, 0xDD]);

        let res = catch_unwind(AssertUnwindSafe(|| {
            let ViewLayout::Inline(plan) = classify_views(&views, &view_bytes, &[]) else {
                panic!("expected inline layout");
            };
            plan.encode(&mut out, |w| {
                let _ = w.emit_next();
            });
        }));
        assert!(res.is_err());
        assert_eq!(out, [0xCC, 0xDD]);
    }
}
