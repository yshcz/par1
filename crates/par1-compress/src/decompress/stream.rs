//! Resumable tiled and prefix-bounded page decompression across `SNAPPY`,
//! `LZ4_RAW`, and `ZSTD`.

use std::ops::DerefMut;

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
use super::{Decompressor, corrupt};
use crate::SegmentBuf;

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

#[derive(Debug)]
enum StreamPhase {
    Active {
        kind: StreamKind,
        r: usize,
        w: usize,
        done: bool,
    },
    #[cfg_attr(
        not(any(feature = "snap", feature = "zstd", feature = "lz4")),
        expect(
            dead_code,
            reason = "only streaming codecs transition a session to Failed"
        )
    )]
    Failed,
}

/// Fused resumable decompression session owning or borrowing a [`Decompressor`]
/// alongside its output [`SegmentBuf`] and codec cursor.
///
/// Exclusive ownership of both the decompressor handle and destination buffer
/// structurally prevents cross-decompressor reuse, buffer swapping, and
/// interleaved one-shot decompression without runtime guard identifiers.
/// When `D: Send + 'static`, `DecompressStream<D>` is also `Send + 'static`.
///
/// After a mid-stream fill error, further [`Self::fill_to`] calls and
/// [`Self::finish`] fail while [`Self::avail`] remains valid for the
/// uncompressed prefix plus all value bytes committed before the error until
/// the caller consumes the handle via [`Self::into_parts`].
#[derive(Debug)]
pub struct DecompressStream<D: DerefMut<Target = Decompressor>> {
    decompressor: D,
    buf: SegmentBuf,
    prefix_len: usize,
    values_len: usize,
    input_len: usize,
    wholly_init: bool,
    must_finish: bool,
    phase: StreamPhase,
}

fn init_stream(
    decompressor: &Decompressor,
    input: &[u8],
    values_len: usize,
    verify_checksums: bool,
) -> Result<(StreamKind, usize, bool, bool)> {
    if !decompressor.supports_streaming() {
        return Err(ParquetError::general_fmt(format_args!(
            "Codec {} does not support streaming decompression",
            decompressor.codec
        )));
    }
    if decompressor.check_claim_bounds(input, values_len)? {
        return Ok((StreamKind::Empty, 0, true, false));
    }
    let _ = verify_checksums;
    match decompressor.inner {
        #[cfg(feature = "snap")]
        Codec::Snappy => {
            let (len, preamble) =
                super::snappy::read_preamble(input).map_err(|m| corrupt(decompressor.codec, m))?;
            if len != values_len {
                return Err(corrupt(
                    decompressor.codec,
                    format!("the stream holds {len} bytes"),
                ));
            }
            let done = values_len == 0 && preamble == input.len();
            Ok((StreamKind::Snappy { preamble }, preamble, done, false))
        }
        #[cfg(feature = "lz4")]
        Codec::Lz4Raw => Ok((StreamKind::Lz4Raw, 0, false, false)),
        #[cfg(feature = "zstd")]
        Codec::Zstd(_) => {
            let frames = super::zstd::check_frames(input, values_len)
                .map_err(|m| corrupt(decompressor.codec, m))?;
            Ok((
                StreamKind::Zstd {
                    started: false,
                    next_hint: 0,
                },
                0,
                false,
                verify_checksums && frames.has_content_checksum,
            ))
        }
        #[cfg(any(
            feature = "lz4",
            any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
            feature = "brotli"
        ))]
        _ => unreachable!("non-streaming codecs rejected above"),
    }
}

impl<D: DerefMut<Target = Decompressor>> DecompressStream<D> {
    /// Validates `values_len` against `input` and opens a streaming session
    /// backed by a freshly allocated [`SegmentBuf`] with no prefix.
    ///
    /// # Errors
    ///
    /// Returns an error if the codec does not support streaming, if `input`
    /// fails header/length claim checks, or if buffer reservation fails.
    pub fn try_new(
        decompressor: D,
        input: &[u8],
        values_len: usize,
        verify_checksums: bool,
    ) -> Result<Self> {
        Self::try_with_buf_and_prefix(
            decompressor,
            SegmentBuf::default(),
            &[],
            input,
            values_len,
            verify_checksums,
        )
    }

    /// Validates `values_len` against `input`, prepares `buf` to store `prefix`
    /// ahead of `values_len` decompressed value bytes, and returns the fused
    /// decompression session.
    ///
    /// Claim validation runs before modifying or growing `buf`. When
    /// `buf.init_len() >= prefix.len() + values_len`, its existing high-water
    /// mark is preserved across reuse without re-zeroing.
    ///
    /// # Errors
    ///
    /// Returns an error if the codec does not support streaming, if `input`
    /// fails header/length claim checks, if `prefix.len() + values_len`
    /// overflows, or if resizing `buf` fails.
    pub fn try_with_buf_and_prefix(
        decompressor: D,
        mut buf: SegmentBuf,
        prefix: &[u8],
        input: &[u8],
        values_len: usize,
        verify_checksums: bool,
    ) -> Result<Self> {
        let (kind, r, done, must_finish) =
            init_stream(&decompressor, input, values_len, verify_checksums)?;
        let wholly_init = buf.prepare_with_prefix(prefix, values_len)?;
        Ok(Self {
            decompressor,
            buf,
            prefix_len: prefix.len(),
            values_len,
            input_len: input.len(),
            wholly_init,
            must_finish,
            phase: StreamPhase::Active {
                kind,
                r,
                w: 0,
                done,
            },
        })
    }

    /// Borrows the held decompressor handle.
    #[inline]
    #[must_use]
    pub fn decompressor(&self) -> &D {
        &self.decompressor
    }

    /// Strictly initialized bytes available so far (`prefix` followed by
    /// committed decompressed value bytes).
    ///
    /// Remains valid even after [`Self::fill_to`] returns an error, until
    /// [`Self::into_parts`] resets a partially initialized buffer.
    #[inline]
    #[must_use]
    pub fn avail(&self) -> &[u8] {
        self.buf.as_slice()
    }

    /// Length of [`Self::avail`] in bytes.
    #[inline]
    #[must_use]
    pub fn avail_len(&self) -> usize {
        self.buf.len()
    }

    /// Length of the uncompressed prefix ahead of the stream values section.
    #[inline]
    #[must_use]
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    /// Claimed uncompressed length of the stream values section.
    #[inline]
    #[must_use]
    pub fn values_len(&self) -> usize {
        self.values_len
    }

    /// Total claimed uncompressed length (`prefix_len + values_len`).
    #[inline]
    #[must_use]
    pub fn total_len(&self) -> usize {
        self.prefix_len + self.values_len
    }

    /// Number of committed decompressed value bytes written after `prefix`.
    #[inline]
    #[must_use]
    pub fn written(&self) -> usize {
        self.buf.len() - self.prefix_len
    }

    /// Whether the entire compressed stream has been decoded and verified.
    #[inline]
    #[must_use]
    pub fn is_done(&self) -> bool {
        matches!(self.phase, StreamPhase::Active { done: true, .. })
    }

    /// Whether a decompression error terminated this stream.
    #[inline]
    #[must_use]
    pub fn is_failed(&self) -> bool {
        matches!(self.phase, StreamPhase::Failed)
    }

    /// Whether the caller must fill all the way to [`Self::values_len`] before
    /// treating the page as verified (for example, a ZSTD frame with a content
    /// checksum when checksum verification is enabled).
    #[inline]
    #[must_use]
    pub fn must_finish(&self) -> bool {
        self.must_finish
    }

    /// Preferred tile step in uncompressed bytes for cache-resident pipelining.
    #[inline]
    #[must_use]
    pub fn preferred_tile_bytes(&self) -> usize {
        match self.phase {
            StreamPhase::Active { kind, .. } => match kind {
                StreamKind::Empty => 0,
                #[cfg(feature = "snap")]
                StreamKind::Snappy { .. } => LZ77_TILE_BYTES,
                #[cfg(feature = "lz4")]
                StreamKind::Lz4Raw => LZ77_TILE_BYTES,
                #[cfg(feature = "zstd")]
                StreamKind::Zstd { .. } => ZSTD_TILE_BYTES,
            },
            StreamPhase::Failed => 0,
        }
    }

    /// Advances decompression until `self.written() >= target.min(self.values_len())`
    /// or the stream reaches EOF, returning the updated [`Self::written`].
    ///
    /// # Errors
    ///
    /// Returns an error if the stream previously failed, if `input.len()`
    /// differs from the length passed when opening the stream, or if decoding
    /// `input` fails. On decode failure the stream transitions to a terminal
    /// failed phase while preserving [`Self::avail`] for previously committed
    /// bytes.
    pub fn fill_to(&mut self, input: &[u8], target: usize) -> Result<usize> {
        let codec = self.decompressor.codec;
        let StreamPhase::Active { kind, r, w, done } = &mut self.phase else {
            return Err(corrupt(
                codec,
                "stream cannot be filled after a previous decompression error",
            ));
        };
        if input.len() != self.input_len {
            return Err(corrupt(
                codec,
                format!(
                    "stream input length {} does not match initial length {}",
                    input.len(),
                    self.input_len
                ),
            ));
        }

        let target = target.min(self.values_len);
        if *done {
            return Ok(*w);
        }
        if *w >= target && target < self.values_len {
            return Ok(*w);
        }
        if matches!(kind, StreamKind::Empty) {
            *done = true;
            return Ok(*w);
        }

        #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
        {
            // SAFETY: `prepare_with_prefix` reserved `prefix_len + values_len`;
            // when `self.wholly_init` is true every byte in `dst` is already
            // initialized, and otherwise `into_parts` clears the high-water
            // mark on failure.
            let dst = unsafe { self.buf.range_uninit_mut(self.prefix_len, self.values_len) };
            let result: std::result::Result<(usize, usize, bool), String> =
                match (&mut self.decompressor.inner, kind) {
                    #[cfg(feature = "snap")]
                    (Codec::Snappy, StreamKind::Snappy { preamble }) => {
                        let src = &input[*preamble..];
                        let mut rel_r = *r - *preamble;
                        let mut next_w = *w;
                        let res = super::snappy::fill(src, &mut rel_r, &mut next_w, dst, target);
                        let next_r = *preamble + rel_r;
                        res.map(|()| {
                            let next_done =
                                *done || (next_r == input.len() && next_w == self.values_len);
                            (next_r, next_w, next_done)
                        })
                    }
                    #[cfg(feature = "lz4")]
                    (Codec::Lz4Raw, StreamKind::Lz4Raw) => {
                        let mut next_r = *r;
                        let mut next_w = *w;
                        let res =
                            super::lz4::fill_lz4_raw(input, &mut next_r, &mut next_w, dst, target);
                        res.map(|()| {
                            let next_done =
                                *done || (next_r == input.len() && next_w == self.values_len);
                            (next_r, next_w, next_done)
                        })
                    }
                    #[cfg(feature = "zstd")]
                    (Codec::Zstd(dctx), StreamKind::Zstd { started, next_hint }) => {
                        let mut next_r = *r;
                        let mut next_w = *w;
                        let mut next_done = *done;
                        super::zstd::fill_zstd(
                            dctx,
                            started,
                            next_hint,
                            input,
                            &mut next_r,
                            &mut next_w,
                            &mut next_done,
                            dst,
                            target,
                        )
                        .map(|()| (next_r, next_w, next_done))
                    }
                    _ => unreachable!("stream kind always matches held decompressor codec"),
                };

            let (next_r, next_w, next_done) = match result {
                Ok(progress) => progress,
                Err(message) => {
                    self.phase = StreamPhase::Failed;
                    return Err(corrupt(codec, message));
                }
            };
            *r = next_r;
            *w = next_w;
            *done = next_done;
            // SAFETY: the codec succeeded and initialized `values[..next_w]`,
            // while preserving prior bytes when `self.wholly_init` is true.
            unsafe {
                self.buf
                    .set_logical_len(self.prefix_len + next_w, self.wholly_init);
            }
            Ok(next_w)
        }

        #[cfg(not(any(feature = "snap", feature = "zstd", feature = "lz4")))]
        {
            let _ = (r, w, done, target);
            unreachable!("non-empty stream requires snap, lz4, or zstd");
        }
    }

    /// Consumes the stream and returns `(decompressor, buf, avail_len)` for
    /// sealing `[0..avail_len]`, rejecting streams that terminated in error.
    ///
    /// Use [`Self::into_parts`] to reclaim `decompressor` and `buf` for
    /// recycling unconditionally, including after an error.
    ///
    /// # Errors
    ///
    /// Returns an error if a prior [`Self::fill_to`] call failed.
    pub fn finish(self) -> Result<(D, SegmentBuf, usize)> {
        if matches!(self.phase, StreamPhase::Failed) {
            return Err(ParquetError::general(
                "cannot seal a stream buffer after a decompression error",
            ));
        }
        let avail_len = self.buf.len();
        debug_assert!(avail_len <= self.buf.init_len());
        Ok((self.decompressor, self.buf, avail_len))
    }

    /// Consumes the stream and unconditionally returns `(decompressor, buf)`
    /// for recycling.
    ///
    /// If decompression failed on a buffer that was not already wholly
    /// initialized up to `total_len()`, the buffer's initialized high-water
    /// mark is cleared via [`SegmentBuf::reset_init`].
    #[must_use]
    pub fn into_parts(mut self) -> (D, SegmentBuf) {
        if matches!(self.phase, StreamPhase::Failed) && !self.wholly_init {
            self.buf.reset_init();
        }
        (self.decompressor, self.buf)
    }
}

impl Decompressor {
    /// Whether `codec` supports incremental tiled and prefix-bounded streaming
    /// in this build (`SNAPPY`, `LZ4_RAW`, `ZSTD`).
    #[must_use]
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
    #[must_use]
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

    /// Validates `values_len` against `input` and confirms this decompressor
    /// supports streaming without allocating or modifying an output buffer.
    ///
    /// # Errors
    ///
    /// Returns an error if the codec does not support streaming or if `input`
    /// fails header/length claim checks.
    pub fn check_stream_claim(&self, input: &[u8], values_len: usize) -> Result<()> {
        init_stream(self, input, values_len, false).map(|_| ())
    }
}
