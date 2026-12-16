//! Resumable tiled and prefix-bounded page decompression across `SNAPPY`,
//! `LZ4_RAW`, and `ZSTD`.

#[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering};

use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

#[cfg(any(
    feature = "snap",
    feature = "zstd",
    feature = "lz4",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
    feature = "brotli"
))]
use super::Codec;
use super::{Decompressor, corrupt, reserve_failed};

/// Global monotonic counter assigning each [`StreamBuf`] a unique ID so a
/// [`StreamState`] cannot be resumed into a different destination buffer.
static NEXT_STREAM_BUF_ID: AtomicU64 = AtomicU64::new(1);

/// Preferred L1/L2-hot tile size for LZ77 codecs (`SNAPPY`, `LZ4_RAW`) whose
/// lookback window is at most 64 KiB.
#[cfg(any(feature = "snap", feature = "lz4"))]
const LZ77_TILE_BYTES: usize = 32 << 10;

/// Preferred L2-hot tile size for `ZSTD` (matching its 128 KiB block size).
#[cfg(feature = "zstd")]
const ZSTD_TILE_BYTES: usize = 128 << 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamKind {
    Empty,
    #[cfg(feature = "snap")]
    Snappy {
        preamble: usize,
    },
    #[cfg(feature = "lz4")]
    Lz4Raw,
    #[cfg(feature = "zstd")]
    Zstd {
        started: bool,
        next_hint: usize,
    },
}

/// Owned output buffer for resumable [`Decompressor::fill_stream_to`] calls.
///
/// Tracks the initialized prefix (`prefix_len + written`) and whether the full
/// backing allocation is already initialized (`wholly_init`) so streaming
/// decompression can reuse pooled allocations without zero-filling and without
/// exposing uninitialized bytes to callers.
#[derive(Debug)]
pub struct StreamBuf {
    id: u64,
    buf: Vec<u8>,
    prefix_len: usize,
    values_len: usize,
    avail_len: usize,
    wholly_init: bool,
    failed: bool,
    taken: bool,
}

impl StreamBuf {
    /// Allocates a fresh stream buffer for `values_len` uncompressed bytes.
    pub fn try_new(values_len: usize) -> Result<Self> {
        Self::try_from_vec_with_prefix(Vec::new(), &[], values_len)
    }

    /// Prepares a stream buffer backed by `buf`, storing `prefix` ahead of
    /// `values_len` bytes of stream output.
    ///
    /// If `buf.len() >= prefix.len() + values_len`, its existing initialized
    /// length is preserved so subsequent recycling keeps the high-water mark
    /// without re-zeroing.
    pub fn try_from_vec_with_prefix(
        mut buf: Vec<u8>,
        prefix: &[u8],
        values_len: usize,
    ) -> Result<Self> {
        let total = prefix
            .len()
            .checked_add(values_len)
            .ok_or_else(|| ParquetError::general("stream buffer length overflow"))?;
        let wholly_init = if total <= buf.capacity() {
            if buf.len() >= total {
                buf[..prefix.len()].copy_from_slice(prefix);
                true
            } else {
                buf.clear();
                buf.extend_from_slice(prefix);
                false
            }
        } else {
            buf = Vec::new();
            buf.try_reserve_exact(total)
                .map_err(|e| reserve_failed(total, &e))?;
            buf.extend_from_slice(prefix);
            false
        };
        Ok(Self {
            id: NEXT_STREAM_BUF_ID.fetch_add(1, Ordering::Relaxed),
            buf,
            prefix_len: prefix.len(),
            values_len,
            avail_len: prefix.len(),
            wholly_init,
            failed: false,
            taken: false,
        })
    }

    /// Strictly initialized bytes available so far (`prefix` followed by
    /// committed decompressed value bytes).
    ///
    /// Remains valid and in-bounds even if a later fill call fails.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf[..self.avail_len]
    }

    /// Length of [`Self::as_slice`].
    #[inline]
    pub fn avail_len(&self) -> usize {
        self.avail_len
    }

    /// Length of the uncompressed prefix ahead of the stream values section.
    #[inline]
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Claimed uncompressed length of the stream values section.
    #[inline]
    pub fn values_len(&self) -> usize {
        self.values_len
    }

    /// Total claimed uncompressed length (`prefix_len + values_len`).
    #[inline]
    pub fn total_len(&self) -> usize {
        self.prefix_len + self.values_len
    }

    /// Number of decompressed value bytes committed after `prefix`.
    #[inline]
    pub fn written(&self) -> usize {
        self.avail_len - self.prefix_len
    }

    /// Whether a decompression error has invalidated this buffer for further
    /// filling or sealing.
    #[inline]
    pub fn is_failed(&self) -> bool {
        self.failed
    }

    /// Takes the backing `Vec<u8>` and initialized prefix length out of this
    /// buffer, rejecting buffers that failed decompression or were already
    /// taken.
    pub fn take_vec(&mut self) -> Result<(Vec<u8>, usize)> {
        if self.failed {
            return Err(ParquetError::general(
                "cannot seal a stream buffer after a decompression error",
            ));
        }
        if self.taken {
            return Err(ParquetError::general(
                "stream buffer has already been taken",
            ));
        }
        let len = self.avail_len;
        let vec = std::mem::take(&mut self.buf);
        debug_assert!(len <= vec.len());
        self.prefix_len = 0;
        self.values_len = 0;
        self.avail_len = 0;
        self.wholly_init = false;
        self.taken = true;
        Ok((vec, len))
    }

    /// Consumes this buffer and returns its backing `Vec<u8>` together with
    /// the initialized prefix length, rejecting failed buffers.
    pub fn into_vec(mut self) -> Result<(Vec<u8>, usize)> {
        self.take_vec()
    }

    /// Takes the backing `Vec<u8>` for pool recycling, clearing any partial
    /// length when the buffer was not wholly initialized and failed.
    pub fn take_recycle_vec(&mut self) -> Vec<u8> {
        let mut vec = std::mem::take(&mut self.buf);
        if self.failed && !self.wholly_init {
            vec.clear();
        }
        self.prefix_len = 0;
        self.values_len = 0;
        self.avail_len = 0;
        self.wholly_init = false;
        self.taken = true;
        vec
    }

    /// Consumes this buffer and returns its backing `Vec<u8>` for recycling.
    pub fn into_recycle_vec(mut self) -> Vec<u8> {
        self.take_recycle_vec()
    }

    /// Mutable uninit view of `[prefix_len..prefix_len + values_len]`.
    ///
    /// Codecs called through this view must only write initialized bytes (never
    /// `MaybeUninit::uninit()`) when `wholly_init` is true, and must never
    /// overwrite `..self.written()` when `wholly_init` is false.
    #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
    fn values_uninit_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        debug_assert!(self.prefix_len + self.values_len <= self.buf.capacity());
        // SAFETY: `self.buf.capacity() >= self.prefix_len + self.values_len`,
        // `self.buf` is uniquely borrowed, and `MaybeUninit<u8>` has the same
        // layout as `u8`. All streaming codecs preserve `wholly_init` and never
        // write below `self.written()`.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.buf
                    .as_mut_ptr()
                    .add(self.prefix_len)
                    .cast::<MaybeUninit<u8>>(),
                self.values_len,
            )
        }
    }

    /// Commits `new_written` initialized value bytes after a successful fill.
    ///
    /// # Safety
    /// `new_written <= self.values_len` and every byte in
    /// `[self.prefix_len..self.prefix_len + new_written]` must be initialized.
    #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
    unsafe fn commit_written(&mut self, new_written: usize) {
        debug_assert!(new_written <= self.values_len);
        let avail = self.prefix_len + new_written;
        if !self.wholly_init {
            // SAFETY: caller guarantees `buf[..avail]` is initialized and
            // `avail <= self.prefix_len + self.values_len <= self.buf.capacity()`.
            unsafe { self.buf.set_len(avail) };
        }
        self.avail_len = avail;
    }
}

/// Codec-agnostic cursor for resumable prefix-bounded or tiled decompression
/// driven via [`Decompressor::begin_stream`] and [`Decompressor::fill_stream_to`].
#[derive(Debug)]
pub struct StreamState {
    kind: StreamKind,
    r: usize,
    w: usize,
    total: usize,
    done: bool,
    must_finish: bool,
    decompressor_id: u64,
    generation: u64,
    input_len: usize,
    buf_id: Option<u64>,
}

impl StreamState {
    /// Decoded and initialized prefix length in the destination buffer so far.
    #[inline]
    pub fn written(&self) -> usize {
        self.w
    }

    /// Total claimed uncompressed length of the page values section.
    #[inline]
    pub fn total(&self) -> usize {
        self.total
    }

    /// Whether the entire compressed stream has been decoded and verified.
    #[inline]
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Whether the caller must fill all the way to [`Self::total`] before
    /// treating the page as verified (for example, a ZSTD frame with a content
    /// checksum when checksum verification is enabled).
    #[inline]
    pub fn must_finish(&self) -> bool {
        self.must_finish
    }

    /// Preferred tile step in uncompressed bytes for cache-resident pipelining.
    #[inline]
    pub fn preferred_tile_bytes(&self) -> usize {
        match self.kind {
            StreamKind::Empty => 0,
            #[cfg(feature = "snap")]
            StreamKind::Snappy { .. } => LZ77_TILE_BYTES,
            #[cfg(feature = "lz4")]
            StreamKind::Lz4Raw => LZ77_TILE_BYTES,
            #[cfg(feature = "zstd")]
            StreamKind::Zstd { .. } => ZSTD_TILE_BYTES,
        }
    }
}

impl Decompressor {
    /// Whether `codec` supports incremental tiled and prefix-bounded streaming
    /// in this build (`SNAPPY`, `LZ4_RAW`, `ZSTD`).
    pub fn codec_supports_streaming(codec: CompressionCodec) -> bool {
        match codec {
            #[cfg(feature = "snap")]
            CompressionCodec::SNAPPY => true,
            #[cfg(feature = "lz4")]
            CompressionCodec::LZ4_RAW => true,
            #[cfg(feature = "zstd")]
            CompressionCodec::ZSTD => true,
            _ => false,
        }
    }

    /// Whether this decompressor's codec supports incremental tiled and
    /// prefix-bounded streaming (`SNAPPY`, `LZ4_RAW`, `ZSTD`).
    pub fn supports_streaming(&self) -> bool {
        match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy => true,
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw => true,
            #[cfg(feature = "zstd")]
            Codec::Zstd(_) => true,
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop => false,
            #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
            Codec::Gzip(_) => false,
            #[cfg(feature = "brotli")]
            Codec::Brotli => false,
        }
    }

    /// Validates `uncompressed_len` against `input` and initializes a
    /// [`StreamState`] without allocating or decompressing any payload bytes.
    ///
    /// Returns an error if the codec does not support streaming
    /// (`!self.supports_streaming()`). Invalidates any earlier [`StreamState`]
    /// created by this decompressor so stateful codec contexts (such as ZSTD's
    /// `DCtx`) cannot be resumed out of order.
    pub fn begin_stream(
        &mut self,
        input: &[u8],
        uncompressed_len: usize,
        verify_checksums: bool,
    ) -> Result<StreamState> {
        if !self.supports_streaming() {
            return Err(ParquetError::general_fmt(format_args!(
                "Codec {} does not support streaming decompression",
                self.codec
            )));
        }
        let is_empty = self.check_claim_bounds(input, uncompressed_len)?;
        self.stream_gen = self.stream_gen.wrapping_add(1);
        let decompressor_id = self.id;
        let generation = self.stream_gen;
        let input_len = input.len();
        if is_empty {
            return Ok(StreamState {
                kind: StreamKind::Empty,
                r: 0,
                w: 0,
                total: 0,
                done: true,
                must_finish: false,
                decompressor_id,
                generation,
                input_len,
                buf_id: None,
            });
        }
        let _ = verify_checksums;
        match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy => {
                let (len, preamble) =
                    super::snappy::read_preamble(input).map_err(|m| corrupt(self.codec, m))?;
                if len != uncompressed_len {
                    return Err(corrupt(self.codec, format!("the stream holds {len} bytes")));
                }
                let done = uncompressed_len == 0 && preamble == input.len();
                Ok(StreamState {
                    kind: StreamKind::Snappy { preamble },
                    r: preamble,
                    w: 0,
                    total: uncompressed_len,
                    done,
                    must_finish: false,
                    decompressor_id,
                    generation,
                    input_len,
                    buf_id: None,
                })
            }
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw => Ok(StreamState {
                kind: StreamKind::Lz4Raw,
                r: 0,
                w: 0,
                total: uncompressed_len,
                done: false,
                must_finish: false,
                decompressor_id,
                generation,
                input_len,
                buf_id: None,
            }),
            #[cfg(feature = "zstd")]
            Codec::Zstd(_) => {
                let frames = super::zstd::check_frames(input, uncompressed_len)
                    .map_err(|m| corrupt(self.codec, m))?;
                Ok(StreamState {
                    kind: StreamKind::Zstd {
                        started: false,
                        next_hint: 0,
                    },
                    r: 0,
                    w: 0,
                    total: uncompressed_len,
                    done: false,
                    must_finish: verify_checksums && frames.has_content_checksum,
                    decompressor_id,
                    generation,
                    input_len,
                    buf_id: None,
                })
            }
            #[cfg(any(
                feature = "lz4",
                any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
                feature = "brotli"
            ))]
            _ => unreachable!("non-streaming codecs rejected above"),
        }
    }

    /// Fills the stream into `buf` (whose `values_len()` must equal
    /// `state.total()`) until `state.written() >= target.min(state.total())`
    /// or the stream reaches EOF.
    ///
    /// Returns the updated `state.written()`. On `Ok`, `buf.as_slice()` holds
    /// the prefix followed by `state.written()` initialized value bytes. On
    /// `Err`, both `state` and `buf` are marked failed so they cannot be filled
    /// again, while `buf.as_slice()` remains valid for the previously committed
    /// prefix.
    pub fn fill_stream_to(
        &mut self,
        state: &mut StreamState,
        input: &[u8],
        buf: &mut StreamBuf,
        target: usize,
    ) -> Result<usize> {
        if state.decompressor_id != self.id || state.generation != self.stream_gen {
            return Err(corrupt(
                self.codec,
                "stream state is stale or belongs to another decompressor",
            ));
        }
        if buf.failed {
            return Err(corrupt(
                self.codec,
                "stream buffer cannot be filled after a previous decompression error",
            ));
        }
        if buf.taken {
            return Err(corrupt(self.codec, "stream buffer has already been taken"));
        }
        if input.len() != state.input_len {
            return Err(corrupt(
                self.codec,
                format!(
                    "stream input length {} does not match initial length {}",
                    input.len(),
                    state.input_len
                ),
            ));
        }
        if buf.values_len != state.total {
            return Err(corrupt(
                self.codec,
                format!(
                    "stream buffer length {} does not match page length {}",
                    buf.values_len, state.total
                ),
            ));
        }
        match state.buf_id {
            Some(id) if id != buf.id => {
                return Err(corrupt(
                    self.codec,
                    "stream buffer does not match the buffer bound to this stream",
                ));
            }
            None => {
                if buf.written() != 0 {
                    return Err(corrupt(
                        self.codec,
                        "fresh stream requires an empty stream buffer",
                    ));
                }
                state.buf_id = Some(buf.id);
            }
            Some(_) => {}
        }
        if buf.written() != state.w {
            return Err(corrupt(
                self.codec,
                "stream buffer progress does not match stream state",
            ));
        }

        let target = target.min(state.total);
        if state.done {
            return Ok(state.w);
        }
        if state.w >= target && target < state.total {
            return Ok(state.w);
        }

        if matches!(state.kind, StreamKind::Empty) {
            state.done = true;
            return Ok(state.w);
        }

        #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
        let dst = buf.values_uninit_mut();
        let result: std::result::Result<(usize, usize, bool), String> = match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy => {
                let StreamKind::Snappy { preamble } = &mut state.kind else {
                    return Err(corrupt(
                        self.codec,
                        "stream state does not match decompressor codec",
                    ));
                };
                let src = &input[*preamble..];
                let mut rel_r = state.r - *preamble;
                let mut w = state.w;
                let res = super::snappy::fill(src, &mut rel_r, &mut w, dst, target);
                let r = *preamble + rel_r;
                res.map(|()| {
                    let done = state.done || (r == input.len() && w == state.total);
                    (r, w, done)
                })
            }
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw => {
                let StreamKind::Lz4Raw = &mut state.kind else {
                    return Err(corrupt(
                        self.codec,
                        "stream state does not match decompressor codec",
                    ));
                };
                let mut r = state.r;
                let mut w = state.w;
                let res = super::lz4::fill_lz4_raw(input, &mut r, &mut w, dst, target);
                res.map(|()| {
                    let done = state.done || (r == input.len() && w == state.total);
                    (r, w, done)
                })
            }
            #[cfg(feature = "zstd")]
            Codec::Zstd(ref mut dctx) => {
                let StreamKind::Zstd { started, next_hint } = &mut state.kind else {
                    return Err(corrupt(
                        self.codec,
                        "stream state does not match decompressor codec",
                    ));
                };
                let mut r = state.r;
                let mut w = state.w;
                let mut done = state.done;
                super::zstd::fill_zstd(
                    dctx, started, next_hint, input, &mut r, &mut w, &mut done, dst, target,
                )
                .map(|()| (r, w, done))
            }
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop => Err("stream state does not match decompressor codec".to_string()),
            #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
            Codec::Gzip(_) => Err("stream state does not match decompressor codec".to_string()),
            #[cfg(feature = "brotli")]
            Codec::Brotli => Err("stream state does not match decompressor codec".to_string()),
        };

        let (r, w, done) = match result {
            Ok(progress) => progress,
            Err(m) => {
                buf.failed = true;
                self.stream_gen = self.stream_gen.wrapping_add(1);
                return Err(corrupt(self.codec, m));
            }
        };
        state.r = r;
        state.w = w;
        state.done = done;
        #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
        // SAFETY: the codec succeeded and initialized `values[..w]`.
        unsafe {
            buf.commit_written(w);
        }
        Ok(state.w)
    }
}
