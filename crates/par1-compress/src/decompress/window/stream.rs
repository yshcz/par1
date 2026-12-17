//! Streaming output window ([`StreamWindow`]) and pinned ZSTD output handle
//! (`ZstdStreamBuf`) owning a [`SegmentBuf`] for the duration of a streaming
//! decompression session.

#[cfg(any(feature = "snap", feature = "lz4"))]
use std::marker::PhantomData;
#[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
use std::mem::MaybeUninit;
#[cfg(feature = "zstd")]
use std::sync::atomic::{AtomicU64, Ordering};

use std::collections::TryReserveError;

#[cfg(feature = "zstd")]
use super::dst::Dst;
#[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
use super::dst::write_segment_range_uninit;
#[cfg(any(feature = "snap", feature = "lz4"))]
use super::match_window::MatchWindow;
use crate::SegmentBuf;

#[cfg(feature = "zstd")]
static NEXT_ZSTD_CTX_ID: AtomicU64 = AtomicU64::new(1);

/// Move-safe `libzstd` decompression context paired with a unique identity and
/// reset generation so `ZstdStreamBuf` stays valid across moves while
/// detecting both context swaps and interleaved resets.
#[cfg(feature = "zstd")]
pub(in crate::decompress) struct ZstdCtx {
    dctx: zstd::zstd_safe::DCtx<'static>,
    id: u64,
    generation: u64,
}

#[cfg(feature = "zstd")]
impl ZstdCtx {
    pub(in crate::decompress) fn try_create() -> Option<Self> {
        let dctx = zstd::zstd_safe::DCtx::try_create()?;
        let id = NEXT_ZSTD_CTX_ID.fetch_add(1, Ordering::Relaxed);
        Some(Self {
            dctx,
            id,
            generation: 0,
        })
    }
}

/// Pin state recording the output buffer address, [`ZstdCtx`] identity, and
/// reset generation bound to a `ZSTD_d_stableOutBuffer` streaming session.
#[cfg(feature = "zstd")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ZstdPin {
    out_addr: usize,
    ctx_id: u64,
    generation: u64,
}

/// Uninitialized output space adapter for `zstd_safe::WriteBuf`.
#[cfg(feature = "zstd")]
struct ZstdOut<'a> {
    buf: &'a mut [MaybeUninit<u8>],
    filled: usize,
}

// SAFETY: the pointer and capacity are those of `buf`, which is borrowed
// mutably for the life of `self` and never changes; `as_slice` covers only
// the first `filled` bytes, which `filled_until` is promised are
// initialized.
#[cfg(feature = "zstd")]
#[expect(
    unsafe_code,
    reason = "implements zstd_safe::WriteBuf for zero-copy decompression into MaybeUninit"
)]
unsafe impl zstd::zstd_safe::WriteBuf for ZstdOut<'_> {
    fn as_slice(&self) -> &[u8] {
        let filled = self.filled.min(self.buf.len());

        // SAFETY: [invariant] the first `filled` bytes are initialized.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<u8>(), filled) }
    }

    fn capacity(&self) -> usize {
        self.buf.len()
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.as_mut_ptr().cast::<u8>()
    }

    unsafe fn filled_until(&mut self, n: usize) {
        self.filled = n;
    }
}

#[cfg(feature = "zstd")]
impl Dst<'_> {
    /// Resets `ctx` and runs one-shot `zstd` decompression directly into
    /// `self.buf` via `ZstdOut`, advancing `self.init` by the filled byte
    /// count reported by `zstd_safe::WriteBuf`.
    pub(in crate::decompress) fn decompress_zstd(
        &mut self,
        ctx: &mut ZstdCtx,
        input: &[u8],
    ) -> std::result::Result<usize, zstd::zstd_safe::ErrorCode> {
        ctx.dctx
            .reset(zstd::zstd_safe::ResetDirective::SessionAndParameters)?;
        ctx.generation = ctx.generation.wrapping_add(1);
        let mut out = ZstdOut {
            buf: self.buf,
            filled: 0,
        };
        let written = ctx.dctx.decompress(&mut out, input)?;
        let filled = out.filled.min(self.buf.len());
        self.init = self.init.max(filled);
        Ok(written)
    }
}

#[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
struct FailOnUnwind<'a> {
    failed: &'a mut bool,
    armed: bool,
}

#[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
impl Drop for FailOnUnwind<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.armed {
            *self.failed = true;
        }
    }
}

#[cfg(feature = "zstd")]
type ZstdPinArg<'a> = &'a mut Option<ZstdPin>;

#[cfg(all(not(feature = "zstd"), any(feature = "snap", feature = "lz4")))]
type ZstdPinArg<'a> = ();

/// Exclusive owner of a streaming [`SegmentBuf`] backing [`crate::DecompressStream`].
///
/// Sealing `SegmentBuf` inside this type prevents reallocation or mutation of
/// committed bytes for the entire streaming session, enforcing both
/// [`SegmentBuf`]'s high-water-mark invariant and the `ZSTD_d_stableOutBuffer`
/// pin contract.
#[derive(Debug)]
pub(in crate::decompress) struct StreamWindow {
    buf: SegmentBuf,
    prefix_len: usize,
    values_len: usize,
    written: usize,
    wholly_init: bool,
    failed: bool,
    #[cfg(feature = "zstd")]
    zstd_pin: Option<ZstdPin>,
}

impl StreamWindow {
    /// Prepares `buf` with `prefix` followed by reserved capacity for
    /// `values_len` decompressed bytes.
    pub(in crate::decompress) fn prepare(
        mut buf: SegmentBuf,
        prefix: &[u8],
        values_len: usize,
    ) -> std::result::Result<Self, Option<(usize, TryReserveError)>> {
        let wholly_init = buf.prepare_with_prefix(prefix, values_len)?;
        Ok(Self {
            buf,
            prefix_len: prefix.len(),
            values_len,
            written: 0,
            wholly_init,
            failed: false,
            #[cfg(feature = "zstd")]
            zstd_pin: None,
        })
    }

    #[inline]
    pub(in crate::decompress) fn avail(&self) -> &[u8] {
        self.buf.as_slice()
    }

    #[inline]
    pub(in crate::decompress) fn avail_len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub(in crate::decompress) fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    #[inline]
    pub(in crate::decompress) fn values_len(&self) -> usize {
        self.values_len
    }

    #[inline]
    pub(in crate::decompress) fn written(&self) -> usize {
        self.written
    }

    #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
    #[inline]
    pub(in crate::decompress) fn mark_failed(&mut self) {
        self.failed = true;
    }

    /// Projects `self.buf`'s values tail (`prefix_len..prefix_len + values_len`)
    /// into `f(dst, prev_w, zstd_pin)` with unwind failure poisoning and
    /// monotonic cursor verification.
    ///
    /// # Safety
    ///
    /// `f` must not overwrite `dst[..prev_w]` with uninitialized bytes and on
    /// `Ok((next_w, _))` must ensure `dst[..next_w]` is initialized.
    #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
    #[inline]
    #[expect(
        unsafe_code,
        reason = "projects SegmentBuf values tail with monotonic high-water-mark verification"
    )]
    unsafe fn write_values_tail<R>(
        &mut self,
        f: impl FnOnce(
            &mut [MaybeUninit<u8>],
            usize,
            ZstdPinArg<'_>,
        ) -> std::result::Result<(usize, R), String>,
    ) -> std::result::Result<R, String> {
        assert!(!self.failed, "cannot fill failed StreamWindow");
        let prev_w = self.written;
        let prefix_len = self.prefix_len;
        let values_len = self.values_len;
        let total = prefix_len
            .checked_add(values_len)
            .expect("stream buffer length overflow");
        let init_end = prefix_len
            .checked_add(prev_w)
            .expect("stream offset overflow");
        assert!(prev_w <= values_len, "stream cursor exceeds values length");
        assert!(
            self.buf.init_len() >= total || self.buf.init_len() == init_end,
            "stream cursor must match initialized length unless wholly initialized"
        );

        let mut unwind = FailOnUnwind {
            failed: &mut self.failed,
            armed: true,
        };
        #[cfg(feature = "zstd")]
        let zstd_pin = &mut self.zstd_pin;
        #[cfg(not(feature = "zstd"))]
        let zstd_pin = ();
        // SAFETY: [caller] `prepare` reserved `total <= capacity`,
        // `0..prefix_len + prev_w` is initialized, and `f` guarantees
        // `dst[..next_w]` is initialized with `next_w >= prev_w`.
        let res = unsafe {
            write_segment_range_uninit(&mut self.buf, prefix_len, values_len, |dst, _| {
                let (next_w, out) = f(dst, prev_w, zstd_pin)?;
                assert!(next_w >= prev_w, "stream decoder rewound output cursor");
                Ok::<_, String>((next_w, (next_w, out)))
            })
        };
        match res {
            Ok((next_w, out)) => {
                unwind.armed = false;
                self.written = next_w;
                Ok(out)
            }
            Err(err) => Err(err),
        }
    }

    /// Advances an LZ77 streaming decoder (`SNAPPY` or `LZ4_RAW`) through a
    /// [`MatchWindow`] rooted at `self.prefix_len..self.prefix_len + self.values_len`.
    #[cfg(any(feature = "snap", feature = "lz4"))]
    #[inline]
    #[cfg_attr(
        not(feature = "zstd"),
        expect(
            clippy::ignored_unit_patterns,
            reason = "ZstdPinArg is () when zstd feature is disabled"
        )
    )]
    pub(in crate::decompress) fn fill_match_window<R>(
        &mut self,
        f: impl FnOnce(&mut MatchWindow<'_>) -> std::result::Result<R, String>,
    ) -> std::result::Result<R, String> {
        #[cfg(feature = "zstd")]
        assert!(
            self.zstd_pin.is_none(),
            "cannot mix ZSTD and LZ77 fills on the same StreamWindow"
        );
        // SAFETY: [invariant] `MatchWindow` only writes initialized bytes at
        // offsets `>= prev_w` and advances `win.written` monotonically.
        #[expect(
            unsafe_code,
            reason = "projects SegmentBuf values tail into MatchWindow for streaming LZ77 decode"
        )]
        unsafe {
            self.write_values_tail(|dst, prev_w, _| {
                let mut win = MatchWindow {
                    buf: dst,
                    written: prev_w,
                    _brand: PhantomData,
                };
                let out = f(&mut win)?;
                Ok((win.written, out))
            })
        }
    }

    /// Borrows this window as a pinned [`ZstdStreamBuf`] enforcing the
    /// `ZSTD_d_stableOutBuffer` stability contract.
    #[cfg(feature = "zstd")]
    #[inline]
    pub(in crate::decompress) fn zstd_buf(&mut self) -> ZstdStreamBuf<'_> {
        ZstdStreamBuf { window: self }
    }

    /// Seals and releases the underlying [`SegmentBuf`] and its committed
    /// `avail_len` after successful streaming.
    #[inline]
    pub(in crate::decompress) fn finish(self) -> (SegmentBuf, usize) {
        assert!(!self.failed, "cannot finish a failed StreamWindow");
        let avail_len = self.buf.len();
        debug_assert!(avail_len <= self.buf.init_len());
        (self.buf, avail_len)
    }

    /// Unconditionally releases the underlying [`SegmentBuf`], clearing its
    /// high-water mark if streaming failed on a buffer that was not already
    /// wholly initialized up to `prefix_len + values_len`.
    #[inline]
    pub(in crate::decompress) fn into_segment_buf(mut self) -> SegmentBuf {
        if self.failed && !self.wholly_init {
            self.buf.reset_init();
        }
        self.buf
    }
}

/// Sealed `ZSTD_d_stableOutBuffer` handle borrowed from [`StreamWindow`].
///
/// Initializes `DParameter::StableOutBuffer(true)` on the first step and
/// verifies that both the pinned output buffer address and the `DCtx` identity
/// remain unchanged on every subsequent step.
#[cfg(feature = "zstd")]
pub(in crate::decompress) struct ZstdStreamBuf<'a> {
    window: &'a mut StreamWindow,
}

#[cfg(feature = "zstd")]
impl ZstdStreamBuf<'_> {
    #[inline(always)]
    pub(in crate::decompress) fn values_len(&self) -> usize {
        self.window.values_len
    }

    #[inline(always)]
    pub(in crate::decompress) fn written(&self) -> usize {
        self.window.written
    }

    /// Advances ZSTD streaming decompression by feeding `input_chunk`,
    /// returning `(consumed, produced, next_hint)`.
    pub(in crate::decompress) fn step(
        &mut self,
        ctx: &mut ZstdCtx,
        input_chunk: &[u8],
    ) -> std::result::Result<(usize, usize, usize), String> {
        // SAFETY: [invariant] `StreamWindow` exclusively owns `buf`, never
        // reallocates or mutates `0..prefix_len + prev_w`, configures
        // `StableOutBuffer(true)` once on first entry, and asserts identical
        // `(out_addr, ctx_id, generation)` on every subsequent step.
        #[expect(
            unsafe_code,
            reason = "projects pinned SegmentBuf values tail to libzstd ZSTD_d_stableOutBuffer"
        )]
        unsafe {
            self.window.write_values_tail(|dst, prev_w, zstd_pin| {
                let out_addr = dst.as_ptr().addr();
                match *zstd_pin {
                    None => {
                        ctx.dctx
                            .reset(zstd::zstd_safe::ResetDirective::SessionAndParameters)
                            .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
                        ctx.dctx
                            .set_parameter(zstd::zstd_safe::DParameter::StableOutBuffer(true))
                            .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
                        ctx.generation = ctx.generation.wrapping_add(1);
                        *zstd_pin = Some(ZstdPin {
                            out_addr,
                            ctx_id: ctx.id,
                            generation: ctx.generation,
                        });
                    }
                    Some(pin) => {
                        assert_eq!(
                            pin.out_addr, out_addr,
                            "ZSTD_d_stableOutBuffer output buffer moved"
                        );
                        assert_eq!(
                            pin.ctx_id, ctx.id,
                            "ZSTD_d_stableOutBuffer ZstdCtx changed mid-stream"
                        );
                        assert_eq!(
                            pin.generation, ctx.generation,
                            "ZSTD_d_stableOutBuffer ZstdCtx reset mid-stream"
                        );
                    }
                }
                let mut zout = ZstdOut {
                    buf: dst,
                    filled: prev_w,
                };
                let mut out_buf = zstd::zstd_safe::OutBuffer::around_pos(&mut zout, prev_w);
                let mut in_buf = zstd::zstd_safe::InBuffer::around(input_chunk);
                let hint = ctx
                    .dctx
                    .decompress_stream(&mut out_buf, &mut in_buf)
                    .map_err(|e| zstd::zstd_safe::get_error_name(e).to_string())?;
                let new_w = out_buf.pos();
                assert!(new_w >= prev_w, "zstd stream rewound output cursor");
                let produced = new_w - prev_w;
                let consumed = in_buf.pos();
                Ok((new_w, (consumed, produced, hint)))
            })
        }
    }
}

#[cfg(all(test, feature = "zstd"))]
mod tests {
    use super::super::dst::Dst;
    use super::*;

    #[test]
    #[should_panic(expected = "ZSTD_d_stableOutBuffer ZstdCtx changed mid-stream")]
    fn zstd_stream_buf_rejects_dctx_swap_mid_stream() {
        let payload = vec![b'z'; 4096];
        let compressed = ::zstd::bulk::compress(&payload, 1).unwrap();
        let mut window =
            StreamWindow::prepare(SegmentBuf::with_capacity(payload.len()), &[], payload.len())
                .unwrap();
        let mut ctx_a = ZstdCtx::try_create().unwrap();
        let mut ctx_b = ZstdCtx::try_create().unwrap();
        let mut zbuf = window.zstd_buf();
        let _ = zbuf.step(&mut ctx_a, &compressed[..5]).unwrap();
        let _ = zbuf.step(&mut ctx_b, &compressed[5..]);
    }

    #[test]
    #[should_panic(expected = "ZSTD_d_stableOutBuffer ZstdCtx reset mid-stream")]
    fn zstd_stream_buf_rejects_dctx_reset_mid_stream() {
        let payload = vec![b'z'; 4096];
        let compressed = ::zstd::bulk::compress(&payload, 1).unwrap();
        let mut window =
            StreamWindow::prepare(SegmentBuf::with_capacity(payload.len()), &[], payload.len())
                .unwrap();
        let mut ctx = ZstdCtx::try_create().unwrap();
        let mut zbuf = window.zstd_buf();
        let _ = zbuf.step(&mut ctx, &compressed[..5]).unwrap();
        // Interleaved one-shot decompression resets `ctx` and bumps its generation.
        let mut other = vec![MaybeUninit::<u8>::uninit(); payload.len()];
        let mut dst = Dst::uninit(&mut other);
        let _ = dst.decompress_zstd(&mut ctx, &compressed).unwrap();
        let _ = zbuf.step(&mut ctx, &compressed[5..]);
    }
}
