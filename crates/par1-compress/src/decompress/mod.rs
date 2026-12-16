//! Page decompression for all Parquet compression codecs.
//!
//! [`Decompressor`] is created once per column chunk and reused across every
//! page, exposing two execution shapes:
//!
//! - **Whole-page decompression** (`decompress`, `decompress_into`,
//!   `decompress_checked_partly_init`): produces the exact uncompressed byte
//!   length claimed by the page header directly into uninitialized memory
//!   (`&mut [MaybeUninit<u8>]`) for `SNAPPY`, `LZ4_RAW`, `ZSTD`, and zlib-rs
//!   `GZIP`, eliminating per-page zero-fill.
//! - **Incremental streaming** (`begin_stream` / `fill_stream_into`): decodes
//!   into a caller-owned [`StreamBuf`] only as far as the reader needs, letting
//!   sparse scans drop the [`StreamState`] early and skip decompressing the
//!   dead tail of a page.
//!
//! Codec implementations live in per-codec submodules (`snappy`, `lz4`, `zstd`,
//! `gzip`, `brotli`), with `SNAPPY` and `LZ4_RAW` sharing short-offset
//! overlapping pattern expansion in `pattern`.

use std::fmt;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering};

use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

use crate::{MAX_PAGE_LEN, SegmentBuf};

#[cfg(feature = "brotli")]
mod brotli;
#[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
mod gzip;
#[cfg(feature = "lz4")]
mod lz4;
#[cfg(any(feature = "snap", feature = "lz4"))]
mod pattern;
#[cfg(feature = "snap")]
mod snappy;
mod stream;
#[cfg(feature = "zstd")]
mod zstd;

pub use stream::{StreamBuf, StreamState};

/// The variants of the Snappy decoder's main loop, for benchmarks.
#[cfg(all(feature = "snap", feature = "test-utils"))]
pub mod snappy_variants {
    use std::mem::MaybeUninit;

    /// Decodes a raw Snappy block into all of `dst` as the decoder does,
    /// with `UNROLL` elements per bounds check of its main loop, and each
    /// element's move deferred to the next one if `DEFER`.
    pub fn decompress<const UNROLL: usize, const DEFER: bool>(
        input: &[u8],
        dst: &mut [MaybeUninit<u8>],
    ) -> Result<(), String> {
        super::snappy::decompress_with::<UNROLL, DEFER>(input, dst)
    }
}

#[cfg(test)]
mod tests;

/// Global monotonic counter assigning each [`Decompressor`] a unique ID so
/// [`StreamState`] values can never be accepted by a different instance.
static NEXT_DECOMPRESSOR_ID: AtomicU64 = AtomicU64::new(1);

/// A decompressor for one Parquet codec, created once per column chunk
/// reader and reused for every page.
///
/// Every call is given the uncompressed length from the page header and
/// produces exactly that many bytes: a page that decompresses to fewer or
/// more bytes, or that has bytes left over after its compressed stream, is an
/// error. For a Data Page v2, pass only the values section; its levels are
/// stored uncompressed in front of it.
///
/// Per codec, a call:
///
/// | codec     | writes the page into the destination           | allocates per call        |
/// |-----------|------------------------------------------------|---------------------------|
/// | `SNAPPY`  | uninitialised, no zero-fill                    | nothing                   |
/// | `ZSTD`    | uninitialised, no zero-fill                    | nothing after warm-up     |
/// | `LZ4_RAW` | uninitialised, no zero-fill                    | nothing                   |
/// | `LZ4`     | after zero-filling it                          | nothing                   |
/// | `GZIP`    | uninitialised, no zero-fill; after zero-filling it with only `flate2-rust_backend` [^miniz] | nothing after warm-up [^gzip] |
/// | `BROTLI`  | after zero-filling as the output grows: at most the page, and at most the largest of 64 KiB, 4 times the input and twice the output | a new decoder [^brotli] |
///
/// The zero-fill covers only the bytes past the high-water mark of a
/// [`SegmentBuf`], and none of an initialized `&mut [u8]` given to
/// [`Self::decompress_into`]. It is unavoidable in safe code: `lz4_flex`
/// (used for deprecated `LZ4` Hadoop/frame variants) and `brotli` only write
/// into `&mut [u8]`. zstd, `flate2`'s `decompress_uninit`, and this crate's
/// Snappy and `LZ4_RAW` decoders write directly into uninitialised memory.
///
/// [^miniz]: With miniz_oxide as its backend, `flate2`'s
/// `decompress_uninit` zero-fills all the output space of every call; the
/// zlib-rs backend (`flate2-zlib-rs`, or any crate that enables
/// `flate2/zlib-rs`) does not. miniz_oxide also zero-fills its 32 KiB window
/// at each gzip member.
///
/// [^gzip]: The inflate state and its window are allocated on the first
/// page and reset, not freed, between pages and members.
///
/// [^brotli]: `brotli` cannot reset a finished decoder, so every page
/// allocates and frees the Huffman tables and a ring buffer of at most the
/// stream's window (16 MiB; large-window streams are rejected), from which
/// the decoder copies the output.
///
/// # Untrusted input
///
/// The claimed length is trusted only as an upper bound: nothing is written
/// or allocated past it, so no stream can expand beyond it. Before any work
/// a claim the input cannot produce is rejected: it must match the sizes the
/// stream records (the Snappy preamble, the content sizes of ZSTD frames;
/// for `LZ4`, the Hadoop prefixes, or the length its LZ4 frames or raw block
/// decode to, read from their sequences) and stay within the codec's largest
/// expansion of the input (Snappy 22, LZ4 255, deflate 1032 and ZSTD 32768
/// times; Brotli has no useful bound). Within that, the destination is
/// reserved up front at the claimed length, at most [`MAX_PAGE_LEN`] (but
/// by [`Decompressor::decompress`] for Brotli, which grows a `Vec` as the
/// stream fills it, doubling):
/// bounding the claim further, for example by the column chunk's total
/// uncompressed size and the reader's memory limit, is the caller's job.
///
/// # Codec variants
///
/// * `GZIP`: any number of concatenated members, each with its CRC-32 and
///   length checked.
/// * `ZSTD`: any number of frames, with or without their content size, and
///   skippable frames.
/// * `LZ4`: tried in order, as arrow-rs reads it: Hadoop framing, then LZ4
///   frames, then one raw LZ4 block (Arrow C++ tries Hadoop framing, then a
///   raw block). Hadoop framing is a sequence of blocks, each a big-endian
///   uncompressed length followed by chunks, each a big-endian compressed
///   length and an LZ4 block, until the chunks hold the block: one chunk per
///   block as [`crate::Compressor`], parquet-mr and Arrow write it, several
///   where Hadoop's `BlockCompressorStream` splits a write larger than its
///   buffer. LZ4 frames: any number, skippable ones included, linked or
///   independent blocks, with their header, block and content checksums
///   verified.
pub struct Decompressor {
    id: u64,
    codec: CompressionCodec,
    inner: Codec,
    stream_gen: u64,
}

enum Codec {
    #[cfg(feature = "snap")]
    Snappy,
    #[cfg(feature = "zstd")]
    Zstd(::zstd::zstd_safe::DCtx<'static>),
    #[cfg(feature = "lz4")]
    Lz4Raw,
    #[cfg(feature = "lz4")]
    Lz4Hadoop,
    #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
    Gzip(flate2::Decompress),
    #[cfg(feature = "brotli")]
    Brotli,
}

impl fmt::Debug for Decompressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decompressor")
            .field("codec", &self.codec)
            .finish_non_exhaustive()
    }
}

impl Decompressor {
    /// Validates that `codec` is supported by this build without allocating
    /// codec state (returns `Ok(())` for [`CompressionCodec::UNCOMPRESSED`]).
    pub fn check_codec(codec: impl Into<CompressionCodec>) -> Result<()> {
        let codec = codec.into();
        match codec {
            CompressionCodec::UNCOMPRESSED => Ok(()),
            CompressionCodec::SNAPPY => {
                #[cfg(feature = "snap")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "snap"))]
                {
                    Err(crate::disabled("snap"))
                }
            }
            CompressionCodec::ZSTD => {
                #[cfg(feature = "zstd")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "zstd"))]
                {
                    Err(crate::disabled("zstd"))
                }
            }
            CompressionCodec::LZ4_RAW | CompressionCodec::LZ4 => {
                #[cfg(feature = "lz4")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "lz4"))]
                {
                    Err(crate::disabled("lz4"))
                }
            }
            CompressionCodec::GZIP => {
                #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
                {
                    Ok(())
                }
                #[cfg(not(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")))]
                {
                    Err(crate::disabled("flate2"))
                }
            }
            CompressionCodec::BROTLI => {
                #[cfg(feature = "brotli")]
                {
                    Ok(())
                }
                #[cfg(not(feature = "brotli"))]
                {
                    Err(crate::disabled("brotli"))
                }
            }
            CompressionCodec::LZO => Err(ParquetError::nyi_fmt(format_args!(
                "The codec type {codec} is not supported yet"
            ))),
        }
    }

    /// Creates the decompressor of `codec`, or `None` for
    /// [`CompressionCodec::UNCOMPRESSED`].
    ///
    /// Returns an error for `LZO` and for a codec whose cargo feature is
    /// disabled. A codec id outside [`CompressionCodec`] is already an error
    /// of `CompressionCodec::try_from`, which names it.
    pub fn try_new(codec: impl Into<CompressionCodec>) -> Result<Option<Self>> {
        let codec = codec.into();
        let inner = match codec {
            CompressionCodec::UNCOMPRESSED => return Ok(None),
            CompressionCodec::SNAPPY => snappy()?,
            CompressionCodec::ZSTD => zstd()?,
            CompressionCodec::LZ4_RAW => lz4(false)?,
            CompressionCodec::LZ4 => lz4(true)?,
            CompressionCodec::GZIP => gzip()?,
            CompressionCodec::BROTLI => brotli()?,
            CompressionCodec::LZO => {
                return Err(ParquetError::nyi_fmt(format_args!(
                    "The codec type {codec} is not supported yet"
                )));
            }
        };

        Ok(Some(Self {
            id: NEXT_DECOMPRESSOR_ID.fetch_add(1, Ordering::Relaxed),
            codec,
            inner,
            stream_gen: 0,
        }))
    }

    /// The codec.
    pub fn codec(&self) -> CompressionCodec {
        self.codec
    }

    /// Decompresses `input` and appends exactly `uncompressed_len` bytes to
    /// `out`.
    ///
    /// An empty `out` grows to exactly `uncompressed_len` bytes; one that
    /// already holds pages grows as `Vec::reserve` does (amortized, at least
    /// doubling). For a codec that does not [bound
    /// claims](Self::bounds_claims), `out` grows as the stream fills it
    /// instead, by doubling up to the claim. On an error the length of
    /// `out` is as it was.
    pub fn decompress(
        &mut self,
        input: &[u8],
        uncompressed_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.check_claim(input, uncompressed_len)?;
        self.decompress_checked(input, uncompressed_len, out)
    }

    /// [`Self::decompress`] of a claim that [`Self::check_claim`] accepted:
    /// it is not checked again.
    pub fn decompress_checked(
        &mut self,
        input: &[u8],
        uncompressed_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        // As `decompress_dst`: a values section may be absent
        #[cfg(feature = "brotli")]
        if matches!(self.inner, Codec::Brotli) && !(input.is_empty() && uncompressed_len == 0) {
            self.stream_gen = self.stream_gen.wrapping_add(1);
            let start = out.len();
            let result = brotli::decompress_brotli_vec(input, uncompressed_len, out);
            if result.is_err() {
                out.truncate(start);
            }
            return result.map_err(|message| match message {
                brotli::Grow::Reserve(len, e) => reserve_failed(len, &e),
                brotli::Grow::Stream(message) => corrupt(self.codec, message),
            });
        }

        if out.is_empty() {
            out.try_reserve_exact(uncompressed_len)
        } else {
            out.try_reserve(uncompressed_len)
        }
        .map_err(|e| reserve_failed(uncompressed_len, &e))?;
        let start = out.len();
        let mut dst = Dst::uninit(&mut out.spare_capacity_mut()[..uncompressed_len]);
        self.decompress_dst(input, &mut dst)?;

        // SAFETY: `decompress_dst` succeeds only with all of `dst`, the
        // `uncompressed_len` bytes of capacity after `start`, initialized.
        unsafe { out.set_len(start + uncompressed_len) };

        Ok(())
    }

    /// [`Self::decompress`] that appends to a [`SegmentBuf`], zero-filling
    /// only bytes past its high-water mark where the codec needs them.
    pub fn decompress_buf(
        &mut self,
        input: &[u8],
        uncompressed_len: usize,
        out: &mut SegmentBuf,
    ) -> Result<()> {
        self.check_claim(input, uncompressed_len)?;
        out.try_reserve(uncompressed_len)
            .map_err(|e| reserve_failed(uncompressed_len, &e))?;
        let (spare, initialized) = out.spare_mut(uncompressed_len);

        // SAFETY: `spare_mut` reports how many of the bytes are initialized.
        let mut dst = unsafe { Dst::partly_init(spare, initialized) };
        self.decompress_dst(input, &mut dst)?;

        // SAFETY: `decompress_dst` succeeds only with all of `dst`, the
        // `uncompressed_len` bytes after the length of `out`, initialized.
        unsafe { out.assume_appended(uncompressed_len) };

        Ok(())
    }

    /// Decompresses `input` into all of `out`, whose length is the
    /// uncompressed length. On an error the contents of `out` are
    /// unspecified.
    pub fn decompress_into(&mut self, input: &[u8], out: &mut [u8]) -> Result<()> {
        self.check_claim(input, out.len())?;
        self.decompress_checked_into(input, out)
    }

    /// [`Self::decompress_into`] of a claim that [`Self::check_claim`]
    /// accepted: it is not checked again.
    pub fn decompress_checked_into(&mut self, input: &[u8], out: &mut [u8]) -> Result<()> {
        self.decompress_dst(input, &mut Dst::init(out))
    }

    /// [`Self::decompress_checked_into`] into uninitialized or partially
    /// initialized memory whose first `*init` bytes are already initialized.
    ///
    /// Codecs that write directly into uninitialized memory (`SNAPPY`,
    /// `LZ4_RAW`, `ZSTD`) avoid zero-filling fresh buffers; codecs that
    /// require initialized slices zero-fill only past `*init`. Updates `*init`
    /// with the initialized prefix high-water mark on both `Ok` and `Err`.
    ///
    /// # Safety
    /// `*init <= out.len()` and the first `*init` bytes of `out` must be
    /// initialized.
    pub unsafe fn decompress_checked_partly_init(
        &mut self,
        input: &[u8],
        out: &mut [MaybeUninit<u8>],
        init: &mut usize,
    ) -> Result<()> {
        debug_assert!(*init <= out.len());
        // SAFETY: caller guarantees `out[..*init]` is initialized.
        let mut dst = unsafe { Dst::partly_init(out, *init) };
        let res = self.decompress_dst(input, &mut dst);
        *init = dst.init;
        res
    }

    /// [`Self::decompress_into`] uninitialised memory, such as the spare
    /// capacity of an output buffer, returning it initialized.
    pub fn decompress_uninit<'a>(
        &mut self,
        input: &[u8],
        out: &'a mut [MaybeUninit<u8>],
    ) -> Result<&'a mut [u8]> {
        self.check_claim(input, out.len())?;
        let mut dst = Dst::uninit(out);
        self.decompress_dst(input, &mut dst)?;
        Ok(dst.into_init())
    }

    /// Validates generic length and expansion ratio bounds before codec-specific
    /// header inspection. Returns `Ok(true)` when `input` and `len` are both 0.
    fn check_claim_bounds(&self, input: &[u8], len: usize) -> Result<bool> {
        if len > MAX_PAGE_LEN {
            return Err(ParquetError::general_fmt(format_args!(
                "Cannot decompress a page of {len} bytes, more than the maximum of {MAX_PAGE_LEN}"
            )));
        }

        if input.is_empty() && len == 0 {
            return Ok(true);
        }

        if let Some(ratio) = self.max_expansion()
            && len > input.len().saturating_mul(ratio)
        {
            return Err(corrupt(
                self.codec,
                format!("{} compressed bytes cannot hold {len} bytes", input.len()),
            ));
        }

        Ok(false)
    }

    /// Rejects a claimed length beyond [`MAX_PAGE_LEN`], beyond what the
    /// codec can expand `input` to, or other than the size the stream
    /// records (for `LZ4`, the sizes of each variant: some must hold
    /// `len`): the check every decompression runs before it allocates or
    /// fills anything. A caller that allocates or fills the destination
    /// itself runs it first, then decompresses with a `_checked` method.
    ///
    /// A claim this accepts is bounded by the input unless the codec does
    /// not [bound claims](Self::bounds_claims).
    pub fn check_claim(&self, input: &[u8], len: usize) -> Result<()> {
        if self.check_claim_bounds(input, len)? {
            return Ok(());
        }

        let recorded: std::result::Result<(), String> = match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy => check_snappy_len(input, len),
            #[cfg(feature = "zstd")]
            Codec::Zstd(_) => zstd::check_frames(input, len).map(|_| ()),
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop => lz4::check_lz4_len(input, len),
            #[cfg(any(
                feature = "lz4",
                any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
                feature = "brotli"
            ))]
            _ => Ok(()),
        };

        recorded.map_err(|message| corrupt(self.codec, message))
    }

    /// Whether [`Self::check_claim`] bounds a claim by the length of the
    /// input: for every codec but `BROTLI`, whose expansion has no useful
    /// bound. A caller must then not allocate a claim up front: the
    /// decompression into a `Vec` grows it as the stream fills it.
    pub fn bounds_claims(&self) -> bool {
        self.max_expansion().is_some()
    }

    /// The largest ratio of output to input length the codec's format
    /// allows, where it has one.
    fn max_expansion(&self) -> Option<usize> {
        match self.inner {
            // A copy of at most 64 bytes takes at least 3 bytes.
            #[cfg(feature = "snap")]
            Codec::Snappy => Some(22),
            // A block of at most 128 KiB takes at least 4 bytes (an RLE
            // block); zstd rejects longer blocks.
            #[cfg(feature = "zstd")]
            Codec::Zstd(_) => Some(32768),
            // Each byte of a match length adds at most 255.
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw | Codec::Lz4Hadoop => Some(255),
            // A match of 258 bytes takes at least 2 bits.
            #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
            Codec::Gzip(_) => Some(1032),
            // A metablock of 16 MiB with one-symbol Huffman codes takes a
            // few bytes.
            #[cfg(feature = "brotli")]
            Codec::Brotli => None,
        }
    }

    #[cfg_attr(
        not(any(
            feature = "snap",
            feature = "zstd",
            feature = "lz4",
            any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
            feature = "brotli"
        )),
        expect(
            clippy::needless_pass_by_ref_mut,
            reason = "no codecs enabled to write into `dst`"
        )
    )]
    fn decompress_dst(&mut self, input: &[u8], dst: &mut Dst<'_>) -> Result<()> {
        self.stream_gen = self.stream_gen.wrapping_add(1);
        // A Data Page v2 whose values are all null may have no values
        // section at all.
        if input.is_empty() && dst.len() == 0 {
            return Ok(());
        }

        let result: std::result::Result<(), String> = match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy => decompress_snappy(input, dst),
            #[cfg(feature = "zstd")]
            Codec::Zstd(ref mut context) => zstd::decompress_zstd(context, input, dst),
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw => decompress_lz4_raw_dst(input, dst),
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop => lz4::decompress_lz4(input, dst),
            #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
            Codec::Gzip(ref mut inflate) => {
                gzip::decompress_gzip(inflate, input, dst, gzip::INFLATE_UNINIT)
            }
            #[cfg(feature = "brotli")]
            Codec::Brotli => brotli::decompress_brotli(input, dst),
        };

        result.map_err(|message| corrupt(self.codec, message))?;

        // Each codec checks it wrote the whole page; this keeps the callers'
        // `set_len` sound even if one did not.
        if !dst.is_init() {
            return Err(corrupt(self.codec, "the page was not filled"));
        }

        Ok(())
    }
}

fn corrupt(codec: CompressionCodec, message: impl fmt::Display) -> ParquetError {
    ParquetError::general_fmt(format_args!("Corrupt {codec} page: {message}"))
}

fn reserve_failed(len: usize, e: &std::collections::TryReserveError) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "Cannot allocate {len} bytes for a decompressed page: {e}"
    ))
}

/// The output space of a page: exactly the claimed length, of which a prefix
/// is known to be initialized.
struct Dst<'a> {
    buf: &'a mut [MaybeUninit<u8>],
    init: usize,
}

impl<'a> Dst<'a> {
    fn uninit(buf: &'a mut [MaybeUninit<u8>]) -> Self {
        Self { buf, init: 0 }
    }

    fn init(buf: &'a mut [u8]) -> Self {
        let len = buf.len();

        // SAFETY: `MaybeUninit<u8>` has the layout of `u8`. Only initialized
        // bytes are ever written through a `Dst` whose bytes are all
        // initialized: zeros by `init_to`, decompressed bytes by the codec
        // libraries given `uninit_mut`, and by the Snappy decoder bytes it
        // copies from the input or from this space.
        let buf = unsafe {
            std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
        };

        Self { buf, init: len }
    }

    /// # Safety
    ///
    /// The first `init` bytes of `buf` must be initialized.
    unsafe fn partly_init(buf: &'a mut [MaybeUninit<u8>], init: usize) -> Self {
        let init = init.min(buf.len());
        Self { buf, init }
    }

    fn len(&self) -> usize {
        self.buf.len()
    }

    fn is_init(&self) -> bool {
        self.init == self.buf.len()
    }

    /// The whole space, for a codec library that writes into uninitialised
    /// memory. It must only ever write initialized bytes.
    #[cfg(any(
        feature = "zstd",
        any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")
    ))]
    fn uninit_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        self.buf
    }

    /// Records that the first `n` bytes have been written.
    ///
    /// # Safety
    ///
    /// The first `n` bytes must be initialized.
    #[cfg(any(
        feature = "snap",
        feature = "lz4",
        feature = "zstd",
        any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")
    ))]
    unsafe fn assume_init(&mut self, n: usize) {
        self.init = self.init.max(n.min(self.buf.len()));
    }

    /// The first `n` bytes (at most the length), zero-filling those not yet
    /// initialized.
    #[cfg(any(
        feature = "lz4",
        any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
        feature = "brotli"
    ))]
    fn init_to(&mut self, n: usize) -> &mut [u8] {
        let n = n.min(self.buf.len());
        if self.init < n {
            #[cfg(test)]
            tests::count_zeroed(n - self.init);
            self.buf[self.init..n].fill(MaybeUninit::new(0));
            self.init = n;
        }

        // SAFETY: the first `self.init >= n` bytes are initialized.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<u8>(), n) }
    }

    fn into_init(self) -> &'a mut [u8] {
        assert!(self.is_init());
        let len = self.buf.len();

        // SAFETY: all `len` bytes are initialized, as just checked.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<u8>(), len) }
    }
}

/// Splits the first `n` bytes off `input`.
#[cfg(any(
    feature = "lz4",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")
))]
fn take<'a>(input: &mut &'a [u8], n: usize) -> std::result::Result<&'a [u8], String> {
    let (head, rest) = input
        .split_at_checked(n)
        .ok_or_else(|| format!("{n} bytes expected, {} left", input.len()))?;
    *input = rest;
    Ok(head)
}

#[cfg(any(
    feature = "lz4",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")
))]
fn take_array<const N: usize>(input: &mut &[u8]) -> std::result::Result<[u8; N], String> {
    let (head, rest) = input
        .split_first_chunk::<N>()
        .ok_or_else(|| format!("{N} bytes expected, {} left", input.len()))?;
    *input = rest;
    Ok(*head)
}

#[cfg(feature = "snap")]
fn snappy() -> Result<Codec> {
    Ok(Codec::Snappy)
}

#[cfg(not(feature = "snap"))]
fn snappy() -> Result<Codec> {
    Err(crate::disabled("snap"))
}

/// The preamble of a Snappy stream is its uncompressed length.
#[cfg(feature = "snap")]
fn check_snappy_len(input: &[u8], len: usize) -> std::result::Result<(), String> {
    let (preamble, _) = snappy::read_preamble(input)?;
    if preamble != len {
        return Err(format!("the stream holds {preamble} bytes"));
    }

    Ok(())
}

/// Decodes a raw Snappy block into all of `dst`, without zero-filling it.
#[cfg(feature = "snap")]
fn decompress_snappy(input: &[u8], dst: &mut Dst<'_>) -> std::result::Result<(), String> {
    match snappy::decompress(input, dst.buf) {
        Ok(()) => {
            // SAFETY: a successful decode initializes all of the space.
            unsafe { dst.assume_init(dst.len()) };
            Ok(())
        }
        Err(message) => {
            // The decoder's wide moves past its output may have copied
            // uninitialised bytes of the space into the initialized prefix
            // the caller relies on: fill it again. A space that was wholly
            // initialized only ever had initialized bytes copied into it.
            if !dst.is_init() {
                dst.buf[..dst.init].fill(MaybeUninit::new(0));
            }
            Err(message)
        }
    }
}

/// Decodes a raw `LZ4_RAW` block into all of `dst`, without zero-filling it.
#[cfg(feature = "lz4")]
fn decompress_lz4_raw_dst(input: &[u8], dst: &mut Dst<'_>) -> std::result::Result<(), String> {
    match lz4::decompress_lz4_raw_uninit(input, dst.buf) {
        Ok(()) => {
            // SAFETY: a successful decode initializes all of the space.
            unsafe { dst.assume_init(dst.len()) };
            Ok(())
        }
        Err(message) => {
            // Wide wild copies past decoded output may have copied
            // uninitialized scratch bytes into the previously initialized
            // prefix: restore it so caller high-water invariants hold.
            if !dst.is_init() {
                dst.buf[..dst.init].fill(MaybeUninit::new(0));
            }
            Err(message)
        }
    }
}

#[cfg(feature = "zstd")]
fn zstd() -> Result<Codec> {
    let context = ::zstd::zstd_safe::DCtx::try_create()
        .ok_or_else(|| ParquetError::general("Cannot allocate zstd decompression context"))?;
    Ok(Codec::Zstd(context))
}

#[cfg(not(feature = "zstd"))]
fn zstd() -> Result<Codec> {
    Err(crate::disabled("zstd"))
}

#[cfg(feature = "lz4")]
fn lz4(hadoop: bool) -> Result<Codec> {
    Ok(if hadoop {
        Codec::Lz4Hadoop
    } else {
        Codec::Lz4Raw
    })
}

#[cfg(not(feature = "lz4"))]
fn lz4(_hadoop: bool) -> Result<Codec> {
    Err(crate::disabled("lz4"))
}

#[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
fn gzip() -> Result<Codec> {
    Ok(Codec::Gzip(flate2::Decompress::new(false)))
}

#[cfg(not(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")))]
fn gzip() -> Result<Codec> {
    Err(crate::disabled("flate2"))
}

#[cfg(feature = "brotli")]
fn brotli() -> Result<Codec> {
    Ok(Codec::Brotli)
}

#[cfg(not(feature = "brotli"))]
fn brotli() -> Result<Codec> {
    Err(crate::disabled("brotli"))
}
