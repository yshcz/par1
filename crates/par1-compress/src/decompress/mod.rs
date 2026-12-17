//! Page decompression for all Parquet compression codecs.
//!
//! [`Decompressor`] is created once per column chunk and reused across every
//! page, exposing two execution shapes:
//!
//! - **Whole-page decompression** (`decompress`, `decompress_into`,
//!   `decompress_uninit`): produces the exact uncompressed byte
//!   length claimed by the page header directly into uninitialized memory
//!   (`&mut [MaybeUninit<u8>]`) for `SNAPPY`, `LZ4_RAW`, `ZSTD`, and zlib-rs
//!   `GZIP`, eliminating per-page zero-fill.
//! - **Incremental streaming** ([`DecompressStream`]): fuses a decompressor
//!   handle, a [`SegmentBuf`], and codec cursor state to decode only as far as
//!   the caller needs, letting sparse scans drop the stream early and skip
//!   decompressing the dead tail of a page.
//!
//! Codec implementations live in per-codec submodules (`snappy`, `lz4`, `zstd`,
//! `gzip`, `brotli`), with `SNAPPY` and `LZ4_RAW` sharing short-offset
//! overlapping pattern expansion in `pattern`. Pure construction, claim
//! validation, and dispatch live in `codec`; this root module owns the narrow
//! initialized-prefix output boundary ([`Dst`] and the closed `Vec` /
//! [`SegmentBuf`] projection helpers).

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

use crate::SegmentBuf;

#[cfg(feature = "brotli")]
mod brotli;
mod codec;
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

use codec::corrupt;
pub(crate) use codec::reserve_failed;
#[cfg(any(
    feature = "lz4",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")
))]
use codec::{take, take_array};
pub use stream::DecompressStream;
#[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
use stream::StreamKind;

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
#[cfg_attr(
    feature = "lz4",
    expect(
        unsafe_code,
        reason = "decompress unit tests exercise Dst invariants directly"
    )
)]
mod tests;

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
/// reserved up front at the claimed length, at most [`crate::MAX_PAGE_LEN`]
/// (but by [`Decompressor::decompress`] for Brotli, which grows a `Vec` as the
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
    codec: CompressionCodec,
    inner: Codec,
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

#[cfg(any(feature = "snap", feature = "lz4"))]
enum RawBlockCodec {
    #[cfg(feature = "snap")]
    Snappy,
    #[cfg(feature = "lz4")]
    Lz4Raw,
}

impl Decompressor {
    #[inline]
    fn decompress_into_vec(
        &mut self,
        input: &[u8],
        uncompressed_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        if out.is_empty() {
            out.try_reserve_exact(uncompressed_len)
        } else {
            out.try_reserve(uncompressed_len)
        }
        .map_err(|e| reserve_failed(uncompressed_len, &e))?;
        let start = out.len();
        let mut dst = Dst::uninit(&mut out.spare_capacity_mut()[..uncompressed_len]);
        self.decompress_dst(input, &mut dst)?;

        // SAFETY: [local] `decompress_dst` succeeds only with all of `dst`, the
        // `uncompressed_len` bytes of capacity after `start`, initialized.
        #[expect(unsafe_code, reason = "commits bytes initialized by decompress_dst")]
        unsafe {
            out.set_len(start + uncompressed_len);
        }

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
        let start = out.len();
        // SAFETY: [local] `decompress_dst` restores any previously initialized
        // prefix on error and succeeds only after initializing all
        // `uncompressed_len` bytes of `spare`.
        #[expect(
            unsafe_code,
            reason = "projects SegmentBuf spare range into Dst and commits initialized bytes"
        )]
        unsafe {
            out.write_range_uninit(start, uncompressed_len, |spare, initialized| {
                let mut dst = Dst::partly_init(spare, initialized);
                self.decompress_dst(input, &mut dst)?;
                Ok::<_, ParquetError>((uncompressed_len, ()))
            })?;
        }

        Ok(())
    }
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

        // SAFETY: [invariant] `MaybeUninit<u8>` has the layout of `u8`. Only initialized
        // bytes are ever written through a `Dst` whose bytes are all
        // initialized: zeros by `init_to`, decompressed bytes by the codec
        // libraries given `uninit_mut`, and by the raw block decoders bytes
        // copied from the input or from this space.
        #[expect(
            unsafe_code,
            reason = "views fully initialized output slice as MaybeUninit for shared Dst API"
        )]
        let buf = unsafe {
            std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<MaybeUninit<u8>>(), len)
        };

        Self { buf, init: len }
    }

    /// # Safety
    ///
    /// The first `init` bytes of `buf` must be initialized.
    #[expect(
        unsafe_code,
        reason = "records caller-guaranteed initialized prefix length inside Dst"
    )]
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
    #[expect(
        unsafe_code,
        reason = "advances Dst initialized high-water mark after verified writes"
    )]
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

        // SAFETY: [invariant] the first `self.init >= n` bytes are initialized.
        #[expect(
            unsafe_code,
            reason = "borrows initialized prefix tracked by Dst::init"
        )]
        unsafe {
            std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<u8>(), n)
        }
    }

    fn into_init(self) -> &'a mut [u8] {
        assert!(self.is_init());
        let len = self.buf.len();

        // SAFETY: [invariant] all `len` bytes are initialized, as just checked.
        #[expect(unsafe_code, reason = "returns fully initialized Dst slice")]
        unsafe {
            std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<u8>(), len)
        }
    }
}

/// Decodes a raw `SNAPPY` or `LZ4_RAW` block into all of `dst` without
/// zero-filling it, restoring any previously initialized prefix on failure.
#[cfg(any(feature = "snap", feature = "lz4"))]
#[inline]
fn decompress_raw_block(
    codec: RawBlockCodec,
    input: &[u8],
    dst: &mut Dst<'_>,
) -> std::result::Result<(), String> {
    let result = match codec {
        #[cfg(feature = "snap")]
        RawBlockCodec::Snappy => snappy::decompress(input, dst.buf),
        #[cfg(feature = "lz4")]
        RawBlockCodec::Lz4Raw => lz4::decompress_lz4_raw_uninit(input, dst.buf),
    };
    match result {
        Ok(()) => {
            // SAFETY: [local] a successful raw block decode initializes all of `dst.buf`.
            #[expect(
                unsafe_code,
                reason = "successful raw block decode initialized entire dst"
            )]
            unsafe {
                dst.assume_init(dst.len());
            }
            Ok(())
        }
        Err(message) => {
            // Wide wild copies past decoded output may have copied
            // uninitialized scratch bytes into the previously initialized
            // prefix: restore it so caller high-water invariants hold. A space
            // that was wholly initialized only ever had initialized bytes
            // copied into it.
            if !dst.is_init() {
                dst.buf[..dst.init].fill(MaybeUninit::new(0));
            }
            Err(message)
        }
    }
}

/// Decodes a raw Snappy block into all of `dst` without zero-filling it.
#[cfg(feature = "snap")]
#[inline]
fn decompress_snappy(input: &[u8], dst: &mut Dst<'_>) -> std::result::Result<(), String> {
    decompress_raw_block(RawBlockCodec::Snappy, input, dst)
}

/// Decodes a raw `LZ4_RAW` block into all of `dst` without zero-filling it.
#[cfg(feature = "lz4")]
#[inline]
fn decompress_lz4_raw_dst(input: &[u8], dst: &mut Dst<'_>) -> std::result::Result<(), String> {
    decompress_raw_block(RawBlockCodec::Lz4Raw, input, dst)
}

/// Advances one of the internal streaming decoders inside `buf`'s reserved
/// `prefix_len..prefix_len + values_len` region after validating cursor bounds
/// and the buffer's initialized high-water invariant.
#[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal stream boundary wrapping SegmentBuf::write_range_uninit"
)]
fn fill_stream_range(
    decompressor: &mut Codec,
    kind: &mut StreamKind,
    buf: &mut SegmentBuf,
    prefix_len: usize,
    values_len: usize,
    input: &[u8],
    r: usize,
    w: usize,
    done: bool,
    target: usize,
) -> std::result::Result<(usize, usize, bool), String> {
    let total = prefix_len
        .checked_add(values_len)
        .expect("stream buffer length overflow");
    let init_end = prefix_len.checked_add(w).expect("stream offset overflow");
    assert!(w <= values_len, "stream cursor exceeds values length");
    assert!(r <= input.len(), "stream input cursor exceeds input length");
    assert!(
        buf.init_len() >= total || buf.init_len() == init_end,
        "stream cursor must match initialized length unless wholly initialized"
    );

    // SAFETY: [invariant] `write_range_uninit` asserts `prefix_len + values_len <= capacity`.
    // The checks above establish that `0..prefix_len + w` is initialized and either the whole
    // values span is already initialized (so wide copies only transfer initialized bytes) or
    // the high-water mark stops at `prefix_len + w` (and each internal streaming codec below
    // writes strictly at offsets `>= w`, leaving `0..prefix_len + w` untouched even on error).
    // Each branch returns `Ok` only with `dst[..next_w]` initialized.
    #[expect(
        unsafe_code,
        reason = "projects validated SegmentBuf tail to closed set of internal streaming codecs"
    )]
    unsafe {
        buf.write_range_uninit(prefix_len, values_len, |dst, _| {
            let step = match (decompressor, kind) {
                #[cfg(feature = "snap")]
                (Codec::Snappy, StreamKind::Snappy { preamble }) => {
                    let src = &input[*preamble..];
                    let mut rel_r = r
                        .checked_sub(*preamble)
                        .expect("stream input cursor precedes Snappy preamble");
                    let mut next_w = w;
                    let res = snappy::fill(src, &mut rel_r, &mut next_w, dst, target);
                    let next_r = *preamble + rel_r;
                    res.map(|()| {
                        let next_done = done || (next_r == input.len() && next_w == values_len);
                        (next_r, next_w, next_done)
                    })
                }
                #[cfg(feature = "lz4")]
                (Codec::Lz4Raw, StreamKind::Lz4Raw) => {
                    let mut next_r = r;
                    let mut next_w = w;
                    let res = lz4::fill_lz4_raw(input, &mut next_r, &mut next_w, dst, target);
                    res.map(|()| {
                        let next_done = done || (next_r == input.len() && next_w == values_len);
                        (next_r, next_w, next_done)
                    })
                }
                #[cfg(feature = "zstd")]
                (Codec::Zstd(dctx), StreamKind::Zstd { started, next_hint }) => {
                    let mut next_r = r;
                    let mut next_w = w;
                    let mut next_done = done;
                    zstd::fill_zstd(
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
            step.map(|progress| {
                assert!(progress.1 >= w, "stream decoder rewound output cursor");
                (progress.1, progress)
            })
        })
    }
}
