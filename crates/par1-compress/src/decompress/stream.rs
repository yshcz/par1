//! Resumable tiled and prefix-bounded page decompression across `SNAPPY`,
//! `LZ4_RAW`, and `ZSTD`.

use std::ops::DerefMut;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

#[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
use super::Codec;
use super::window::StreamWindow;
use super::{Decompressor, corrupt, prepare_failed};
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
        next_hint: usize,
    },
}

#[derive(Debug)]
enum StreamPhase {
    Active {
        kind: StreamKind,
        r: usize,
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
/// Supported codecs are `SNAPPY`, `LZ4_RAW`, and `ZSTD` when their Cargo
/// features are enabled; check [`Decompressor::supports_streaming`] or
/// [`Decompressor::codec_supports_streaming`] before opening a stream.
///
/// # Lifecycle
///
/// 1. Open with [`Self::try_new`] (fresh buffer) or
///    [`Self::try_with_buf_and_prefix`] (reusing a [`SegmentBuf`] with an
///    optional uncompressed prefix, such as Data Page v2 levels).
/// 2. Advance in steps with [`Self::fill_to`], typically advancing by
///    [`Self::preferred_tile_bytes`], and read decoded bytes from
///    [`Self::avail`]. Check [`Self::must_finish`] if content checksums must
///    be verified before stopping early.
/// 3. Release resources with [`Self::finish`] (returning `(decompressor, buf,
///    avail_len)` for a non-failed stream) or [`Self::into_parts`] (reclaiming
///    `decompressor` and `buf` unconditionally, including after an error or
///    early exit).
///
/// Holding exclusive access to both the decompressor handle and destination
/// buffer prevents cross-decompressor reuse, buffer swapping, and interleaved
/// whole-page calls. When `D: Send + 'static`, `DecompressStream<D>` is also
/// `Send + 'static`.
///
/// After a mid-stream fill error, further [`Self::fill_to`] calls and
/// [`Self::finish`] fail while [`Self::avail`] remains valid for the
/// uncompressed prefix plus all value bytes committed before the error until
/// the caller consumes the handle via [`Self::into_parts`].
///
/// # Example
///
/// ```
/// # #[cfg(feature = "snap")]
/// # fn main() -> par1_format::errors::Result<()> {
/// use par1_compress::{Compressor, DecompressStream, Decompressor};
/// use par1_format::types::{Compression, CompressionCodec};
///
/// let input = vec![b'x'; 65_536];
/// let mut compressed = Vec::new();
/// Compressor::try_new(Compression::SNAPPY)?
///     .unwrap()
///     .compress(&input, &mut compressed)?;
///
/// let mut decompressor = Decompressor::try_new(CompressionCodec::SNAPPY)?.unwrap();
/// assert!(decompressor.supports_streaming());
///
/// let mut stream = DecompressStream::try_new(&mut decompressor, &compressed, input.len(), false)?;
/// let tile = stream.preferred_tile_bytes();
/// let _ = stream.fill_to(&compressed, tile)?;
/// assert!(stream.avail().len() >= tile);
/// assert!(stream.avail().starts_with(&input[..128]));
///
/// stream.fill_to(&compressed, input.len())?;
/// assert!(stream.is_done());
/// let (_decompressor, buf, avail_len) = stream.finish()?;
/// assert_eq!(avail_len, input.len());
/// assert_eq!(buf.as_slice(), input.as_slice());
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "snap"))]
/// # fn main() {}
/// ```
#[derive(Debug)]
pub struct DecompressStream<D: DerefMut<Target = Decompressor>> {
    decompressor: D,
    window: StreamWindow,
    input_len: usize,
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
            let preamble = super::snappy::check_len(input, values_len)
                .map_err(|m| corrupt(decompressor.codec, m))?;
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
                StreamKind::Zstd { next_hint: 0 },
                0,
                false,
                verify_checksums && frames.has_content_checksum,
            ))
        }
        #[cfg(any(
            feature = "lz4",
            feature = "flate2-rust_backend",
            feature = "flate2-zlib-rs",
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
        buf: SegmentBuf,
        prefix: &[u8],
        input: &[u8],
        values_len: usize,
        verify_checksums: bool,
    ) -> Result<Self> {
        let (kind, r, done, must_finish) =
            init_stream(&decompressor, input, values_len, verify_checksums)?;
        let window = StreamWindow::prepare(buf, prefix, values_len).map_err(prepare_failed)?;
        Ok(Self {
            decompressor,
            window,
            input_len: input.len(),
            must_finish,
            phase: StreamPhase::Active { kind, r, done },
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
        self.window.avail()
    }

    /// Length of [`Self::avail`] in bytes.
    #[inline]
    #[must_use]
    pub fn avail_len(&self) -> usize {
        self.window.avail_len()
    }

    /// Length of the uncompressed prefix ahead of the stream values section.
    #[inline]
    #[must_use]
    pub fn prefix_len(&self) -> usize {
        self.window.prefix_len()
    }

    /// Claimed uncompressed length of the stream values section.
    #[inline]
    #[must_use]
    pub fn values_len(&self) -> usize {
        self.window.values_len()
    }

    /// Total claimed uncompressed length (`prefix_len + values_len`).
    #[inline]
    #[must_use]
    pub fn total_len(&self) -> usize {
        self.window.prefix_len() + self.window.values_len()
    }

    /// Number of committed decompressed value bytes written after `prefix`.
    #[inline]
    #[must_use]
    pub fn written(&self) -> usize {
        self.window.written()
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
        let StreamPhase::Active { kind, r, done } = &mut self.phase else {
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

        let values_len = self.window.values_len();
        let target = target.min(values_len);
        let cur_w = self.window.written();
        if *done {
            return Ok(cur_w);
        }
        if cur_w >= target && target < values_len {
            return Ok(cur_w);
        }
        if matches!(kind, StreamKind::Empty) {
            *done = true;
            return Ok(cur_w);
        }

        #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
        {
            let step: std::result::Result<(usize, bool), String> =
                match (&mut self.decompressor.inner, kind) {
                    #[cfg(feature = "snap")]
                    (Codec::Snappy, StreamKind::Snappy { preamble }) => {
                        let src = &input[*preamble..];
                        let mut rel_r = (*r)
                            .checked_sub(*preamble)
                            .expect("stream input cursor precedes Snappy preamble");
                        let res = self.window.fill_match_window(|win| {
                            super::snappy::fill(src, &mut rel_r, win, target)
                        });
                        res.map(|()| {
                            let next_r = *preamble + rel_r;
                            let next_done = *done
                                || (next_r == input.len() && self.window.written() == values_len);
                            (next_r, next_done)
                        })
                    }
                    #[cfg(feature = "lz4")]
                    (Codec::Lz4Raw, StreamKind::Lz4Raw) => {
                        let mut next_r = *r;
                        let res = self.window.fill_match_window(|win| {
                            super::lz4::fill_raw(input, &mut next_r, win, target)
                        });
                        res.map(|()| {
                            let next_done = *done
                                || (next_r == input.len() && self.window.written() == values_len);
                            (next_r, next_done)
                        })
                    }
                    #[cfg(feature = "zstd")]
                    (Codec::Zstd(dctx), StreamKind::Zstd { next_hint }) => {
                        let mut next_r = *r;
                        let mut next_done = *done;
                        let mut zbuf = self.window.zstd_buf();
                        super::zstd::fill(
                            dctx,
                            next_hint,
                            input,
                            &mut next_r,
                            &mut next_done,
                            &mut zbuf,
                            target,
                        )
                        .map(|()| (next_r, next_done))
                    }
                    _ => unreachable!("stream kind always matches held decompressor codec"),
                };

            let (next_r, next_done) = match step {
                Ok(progress) => progress,
                Err(message) => {
                    self.window.mark_failed();
                    self.phase = StreamPhase::Failed;
                    return Err(corrupt(codec, message));
                }
            };
            *r = next_r;
            *done = next_done;
            Ok(self.window.written())
        }

        #[cfg(not(any(feature = "snap", feature = "zstd", feature = "lz4")))]
        {
            let _ = (r, done, target);
            unreachable!("non-empty stream requires snap, lz4, or zstd");
        }
    }

    /// Consumes the stream and returns `(decompressor, buf, avail_len)`, where
    /// `buf.as_slice()` holds the `avail_len` initialized bytes (the
    /// uncompressed prefix plus all committed value bytes). Rejects streams
    /// that terminated in error.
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
        let (buf, avail_len) = self.window.finish();
        Ok((self.decompressor, buf, avail_len))
    }

    /// Consumes the stream and unconditionally returns `(decompressor, buf)`
    /// for recycling.
    ///
    /// If decompression failed on a buffer that was not already wholly
    /// initialized up to `total_len()`, the buffer's initialized high-water
    /// mark is cleared via [`SegmentBuf::reset_init`].
    #[must_use]
    pub fn into_parts(self) -> (D, SegmentBuf) {
        let buf = self.window.into_segment_buf();
        (self.decompressor, buf)
    }
}

impl Decompressor {
    /// Whether `codec` supports incremental tiled and prefix-bounded streaming
    /// in this build (`SNAPPY`, `LZ4_RAW`, `ZSTD`).
    #[must_use]
    pub fn codec_supports_streaming(codec: impl Into<CompressionCodec>) -> bool {
        match codec.into() {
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
        Self::codec_supports_streaming(self.codec)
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
