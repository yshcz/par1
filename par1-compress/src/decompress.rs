//! Page decompression into a destination of the length the page header
//! claims.

use std::fmt;
use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

use crate::{MAX_PAGE_LEN, SegmentBuf};

#[cfg(test)]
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
/// | `SNAPPY`  | after zero-filling it                          | nothing                   |
/// | `ZSTD`    | uninitialised, no zero-fill                    | nothing after warm-up     |
/// | `LZ4_RAW` | after zero-filling it                          | nothing                   |
/// | `LZ4`     | after zero-filling it                          | nothing                   |
/// | `GZIP`    | uninitialised, no zero-fill; after zero-filling it with only `flate2-rust_backend` [^miniz] | nothing after warm-up [^gzip] |
/// | `BROTLI`  | after zero-filling as the output grows: at most the page, and at most the largest of 64 KiB, 4 times the input and twice the output | a new decoder [^brotli] |
///
/// The zero-fill covers only the bytes past the high-water mark of a
/// [`SegmentBuf`], and none of an initialized `&mut [u8]` given to
/// [`Self::decompress_into`]. It is unavoidable in safe code: `snap`,
/// `lz4_flex` and `brotli` only write into `&mut [u8]`. zstd and `flate2`'s
/// `decompress_uninit` write into uninitialised memory.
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
    codec: CompressionCodec,
    inner: Codec,
}

enum Codec {
    #[cfg(feature = "snap")]
    Snappy(snap::raw::Decoder),
    #[cfg(feature = "zstd")]
    Zstd(zstd::bulk::Decompressor<'static>),
    #[cfg(feature = "lz4")]
    Lz4Raw,
    #[cfg(feature = "lz4")]
    Lz4Hadoop,
    #[cfg(feature = "flate2")]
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
                return Err(ParquetError::NYI(format!(
                    "The codec type {codec} is not supported yet"
                )));
            }
        };

        Ok(Some(Self { codec, inner }))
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
            let start = out.len();
            let result = decompress_brotli_vec(input, uncompressed_len, out);
            if result.is_err() {
                out.truncate(start);
            }
            return result.map_err(|message| match message {
                Grow::Reserve(len, e) => reserve_failed(len, &e),
                Grow::Stream(message) => corrupt(self.codec, message),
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
        if len > MAX_PAGE_LEN {
            return Err(ParquetError::General(format!(
                "Cannot decompress a page of {len} bytes, more than the maximum of {MAX_PAGE_LEN}"
            )));
        }

        if input.is_empty() && len == 0 {
            return Ok(());
        }

        if let Some(ratio) = self.max_expansion()
            && len > input.len().saturating_mul(ratio)
        {
            return Err(corrupt(
                self.codec,
                format!("{} compressed bytes cannot hold {len} bytes", input.len()),
            ));
        }

        let recorded: std::result::Result<(), String> = match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy(_) => check_snappy_len(input, len),
            #[cfg(feature = "zstd")]
            Codec::Zstd(_) => check_zstd_len(input, len),
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop => check_lz4_len(input, len),
            #[cfg(any(feature = "lz4", feature = "flate2", feature = "brotli"))]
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
            Codec::Snappy(_) => Some(22),
            // A block of at most 128 KiB takes at least 4 bytes (an RLE
            // block); zstd rejects longer blocks.
            #[cfg(feature = "zstd")]
            Codec::Zstd(_) => Some(32768),
            // Each byte of a match length adds at most 255.
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw | Codec::Lz4Hadoop => Some(255),
            // A match of 258 bytes takes at least 2 bits.
            #[cfg(feature = "flate2")]
            Codec::Gzip(_) => Some(1032),
            // A metablock of 16 MiB with one-symbol Huffman codes takes a
            // few bytes.
            #[cfg(feature = "brotli")]
            Codec::Brotli => None,
        }
    }

    #[cfg_attr(
        not(any(feature = "snap", feature = "zstd", feature = "flate2")),
        expect(
            clippy::needless_pass_by_ref_mut,
            reason = "the enabled codecs keep no state between pages"
        )
    )]
    fn decompress_dst(&mut self, input: &[u8], dst: &mut Dst<'_>) -> Result<()> {
        // A Data Page v2 whose values are all null may have no values
        // section at all.
        if input.is_empty() && dst.len() == 0 {
            return Ok(());
        }

        let result: std::result::Result<(), String> = match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy(ref mut decoder) => decompress_snappy(decoder, input, dst),
            #[cfg(feature = "zstd")]
            Codec::Zstd(ref mut context) => decompress_zstd(context, input, dst),
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw => decompress_lz4_raw(input, dst.init_to(dst.len())),
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop => decompress_lz4(input, dst),
            #[cfg(feature = "flate2")]
            Codec::Gzip(ref mut inflate) => decompress_gzip(inflate, input, dst, INFLATE_UNINIT),
            #[cfg(feature = "brotli")]
            Codec::Brotli => decompress_brotli(input, dst),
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
    ParquetError::General(format!("Corrupt {codec} page: {message}"))
}

fn reserve_failed(len: usize, e: &std::collections::TryReserveError) -> ParquetError {
    ParquetError::General(format!(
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
        // bytes are ever written through a `Dst`: zeros by `init_to`, and
        // decompressed bytes by the codec libraries given `uninit_mut`.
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
    #[cfg(any(feature = "zstd", feature = "flate2"))]
    fn uninit_mut(&mut self) -> &mut [MaybeUninit<u8>] {
        self.buf
    }

    /// Records that the first `n` bytes have been written.
    ///
    /// # Safety
    ///
    /// The first `n` bytes must be initialized.
    #[cfg(any(feature = "zstd", feature = "flate2"))]
    unsafe fn assume_init(&mut self, n: usize) {
        self.init = self.init.max(n.min(self.buf.len()));
    }

    /// The first `n` bytes (at most the length), zero-filling those not yet
    /// initialized.
    #[cfg(any(
        feature = "snap",
        feature = "lz4",
        feature = "flate2",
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
#[cfg(any(feature = "lz4", feature = "flate2"))]
fn take<'a>(input: &mut &'a [u8], n: usize) -> std::result::Result<&'a [u8], String> {
    let (head, rest) = input
        .split_at_checked(n)
        .ok_or_else(|| format!("{n} bytes expected, {} left", input.len()))?;
    *input = rest;
    Ok(head)
}

#[cfg(any(feature = "lz4", feature = "flate2"))]
fn take_array<const N: usize>(input: &mut &[u8]) -> std::result::Result<[u8; N], String> {
    let (head, rest) = input
        .split_first_chunk::<N>()
        .ok_or_else(|| format!("{N} bytes expected, {} left", input.len()))?;
    *input = rest;
    Ok(*head)
}

#[cfg(feature = "snap")]
fn snappy() -> Result<Codec> {
    Ok(Codec::Snappy(snap::raw::Decoder::new()))
}

#[cfg(not(feature = "snap"))]
fn snappy() -> Result<Codec> {
    Err(crate::disabled("snap"))
}

/// The preamble of a Snappy stream is its uncompressed length.
#[cfg(feature = "snap")]
fn check_snappy_len(input: &[u8], len: usize) -> std::result::Result<(), String> {
    let preamble = snap::raw::decompress_len(input).map_err(|e| e.to_string())?;
    if preamble != len {
        return Err(format!("the stream holds {preamble} bytes"));
    }

    Ok(())
}

/// Called after [`check_snappy_len`].
#[cfg(feature = "snap")]
fn decompress_snappy(
    decoder: &mut snap::raw::Decoder,
    input: &[u8],
    dst: &mut Dst<'_>,
) -> std::result::Result<(), String> {
    let len = dst.len();
    let written = decoder
        .decompress(input, dst.init_to(len))
        .map_err(|e| e.to_string())?;

    if written != len {
        return Err(format!("decompresses to {written} bytes"));
    }

    Ok(())
}

#[cfg(feature = "zstd")]
fn zstd() -> Result<Codec> {
    let context = zstd::bulk::Decompressor::new().map_err(crate::external)?;
    Ok(Codec::Zstd(context))
}

#[cfg(not(feature = "zstd"))]
fn zstd() -> Result<Codec> {
    Err(crate::disabled("zstd"))
}

/// Uninitialised output space for zstd.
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
unsafe impl zstd::zstd_safe::WriteBuf for ZstdOut<'_> {
    fn as_slice(&self) -> &[u8] {
        let filled = self.filled.min(self.buf.len());

        // SAFETY: the first `filled` bytes are initialized.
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

/// The content sizes the frames record in their headers must add up to
/// `len` (or at most to it, if a frame records none). Finding each next
/// frame walks the block headers of the one before.
#[cfg(feature = "zstd")]
fn check_zstd_len(input: &[u8], len: usize) -> std::result::Result<(), String> {
    let mut rest = input;
    let mut recorded = 0u64;
    let mut all_recorded = true;
    while !rest.is_empty() {
        let size = zstd::zstd_safe::get_frame_content_size(rest)
            .map_err(|_| "invalid zstd frame header".to_string())?;
        let frame_len = zstd::zstd_safe::find_frame_compressed_size(rest)
            .map_err(|e| format!("invalid zstd frame: {}", zstd::zstd_safe::get_error_name(e)))?;
        match size {
            Some(size) => recorded = recorded.saturating_add(size),
            None => all_recorded = false,
        }

        if recorded > len as u64 {
            return Err(format!("the frames hold at least {recorded} bytes"));
        }

        rest = rest
            .get(frame_len.max(1)..)
            .ok_or("invalid zstd frame length")?;
    }

    if all_recorded && recorded != len as u64 {
        return Err(format!("the frames hold {recorded} bytes"));
    }

    Ok(())
}

/// Called after [`check_zstd_len`].
#[cfg(feature = "zstd")]
fn decompress_zstd(
    context: &mut zstd::bulk::Decompressor<'static>,
    input: &[u8],
    dst: &mut Dst<'_>,
) -> std::result::Result<(), String> {
    let len = dst.len();
    let mut out = ZstdOut {
        buf: dst.uninit_mut(),
        filled: 0,
    };

    let written = context
        .decompress_to_buffer(input, &mut out)
        .map_err(|e| e.to_string())?;

    let filled = out.filled;

    // SAFETY: zstd marked the first `filled` bytes written.
    unsafe { dst.assume_init(filled) };

    if written != len || filled != len {
        return Err(format!("decompresses to {written} bytes"));
    }

    Ok(())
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

#[cfg(feature = "lz4")]
fn decompress_lz4_raw(input: &[u8], dst: &mut [u8]) -> std::result::Result<(), String> {
    let written = lz4_flex::block::decompress_into(input, dst).map_err(|e| e.to_string())?;
    if written != dst.len() {
        return Err(format!("decompresses to {written} bytes"));
    }

    Ok(())
}

/// The deprecated `LZ4` codec: Hadoop framing, else LZ4 frames, else a raw
/// block. Each variant is decompressed only if the sizes it records, read
/// without output, add up to the page, so the page is zero-filled only for
/// a claim that some variant backs.
#[cfg(feature = "lz4")]
fn decompress_lz4(input: &[u8], dst: &mut Dst<'_>) -> std::result::Result<(), String> {
    let len = dst.len();
    let hadoop = match check_lz4_hadoop(input, len) {
        Ok(()) => match decompress_lz4_hadoop(input, dst.init_to(len)) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        },
        Err(e) => e,
    };

    let frame = if is_lz4_frame(input) {
        let decoded = lz4_frames_len(input)
            .and_then(|n| holds(n, len, "the frames"))
            .and_then(|()| decompress_lz4_frames(input, dst.init_to(len)));
        match decoded {
            Ok(()) => return Ok(()),
            Err(e) => e,
        }
    } else {
        "no frame magic".to_string()
    };

    lz4_block_len(input)
        .and_then(|n| holds(n, len, "the block"))
        .and_then(|()| decompress_lz4_raw(input, dst.init_to(len)))
        .map_err(|raw| {
            format!(
                "not Hadoop-framed ({hadoop}), not LZ4 frames ({frame}), not a raw LZ4 block ({raw})"
            )
        })
}

/// Checks that some variant of the deprecated `LZ4` codec that
/// [`decompress_lz4`] tries records sizes that hold `len` bytes.
#[cfg(feature = "lz4")]
fn check_lz4_len(input: &[u8], len: usize) -> std::result::Result<(), String> {
    let hadoop = match check_lz4_hadoop(input, len) {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };

    let frame = if is_lz4_frame(input) {
        match lz4_frames_len(input).and_then(|n| holds(n, len, "the frames")) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        }
    } else {
        "no frame magic".to_string()
    };

    lz4_block_len(input)
        .and_then(|n| holds(n, len, "the block"))
        .map_err(|raw| {
            format!(
                "not Hadoop-framed ({hadoop}), not LZ4 frames ({frame}), not a raw LZ4 block ({raw})"
            )
        })
}

#[cfg(feature = "lz4")]
fn holds(n: usize, len: usize, what: &str) -> std::result::Result<(), String> {
    if n != len {
        return Err(format!("{what} hold {n} bytes"));
    }

    Ok(())
}

/// The length a raw LZ4 block decompresses to, read from its sequences
/// without decompressing it. It fails where `lz4_flex` fails for want of
/// bytes; match offsets are left to `lz4_flex`.
#[cfg(feature = "lz4")]
fn lz4_block_len(mut input: &[u8]) -> std::result::Result<usize, String> {
    /// The bytes that extend a length field of 15: their sum, up to and
    /// including the first that is not 255.
    fn extension(input: &mut &[u8]) -> std::result::Result<usize, String> {
        let mut n = 0usize;
        loop {
            let [byte] = take_array(input)?;
            n = n.saturating_add(usize::from(byte));
            if byte != 0xFF {
                return Ok(n);
            }
        }
    }

    let mut len = 0usize;
    loop {
        let [token] = take_array(&mut input)?;
        let mut literals = usize::from(token >> 4);
        if literals == 15 {
            literals = literals.saturating_add(extension(&mut input)?);
        }

        take(&mut input, literals)?;
        len = len.saturating_add(literals);

        // The last sequence has literals only.
        if input.is_empty() {
            return Ok(len);
        }

        take_array::<2>(&mut input)?;
        let mut matched = usize::from(token & 0xF) + 4;
        if token & 0xF == 0xF {
            matched = matched.saturating_add(extension(&mut input)?);
        }

        len = len.saturating_add(matched);
        if input.is_empty() {
            return Err("the block ends with a match".to_string());
        }
    }
}

#[cfg(feature = "lz4")]
fn be_u32(input: &mut &[u8]) -> std::result::Result<usize, String> {
    Ok(u32::from_be_bytes(take_array(input)?) as usize)
}

/// Splits one Hadoop chunk off `input`: its compressed bytes.
#[cfg(feature = "lz4")]
fn hadoop_chunk<'a>(input: &mut &'a [u8]) -> std::result::Result<&'a [u8], String> {
    let compressed = be_u32(input)?;
    take(input, compressed).map_err(|_| format!("a chunk of {compressed} bytes is truncated"))
}

/// Checks that the Hadoop framing of `input` holds exactly `len` bytes,
/// without decompressing it: as blocks of one chunk each, by their
/// uncompressed lengths, else as blocks of several chunks, whose lengths
/// are read from their sequences.
#[cfg(feature = "lz4")]
fn check_lz4_hadoop(input: &[u8], len: usize) -> std::result::Result<(), String> {
    let mut rest = input;
    let mut total = 0usize;
    let one_chunk_each = loop {
        if rest.is_empty() {
            break true;
        }

        let Ok(block_len) = be_u32(&mut rest) else {
            break false;
        };
        if hadoop_chunk(&mut rest).is_err() {
            break false;
        }

        total = total.saturating_add(block_len);
    };

    if one_chunk_each && total == len {
        return Ok(());
    }

    let mut rest = input;
    let mut total = 0usize;
    while !rest.is_empty() {
        let block_len = be_u32(&mut rest)?;
        let mut left = block_len;
        loop {
            let chunk = hadoop_chunk(&mut rest)?;
            let n = if chunk.is_empty() {
                0
            } else {
                lz4_block_len(chunk)?
            };

            left = left
                .checked_sub(n)
                .ok_or_else(|| format!("a block of {block_len} bytes has more in its chunks"))?;
            if left == 0 {
                break;
            }

            if n == 0 {
                return Err("an empty chunk in a block".to_string());
            }
        }

        total = total.saturating_add(block_len);
        if total > len {
            return Err(format!("the blocks hold at least {total} bytes"));
        }
    }

    holds(total, len, "the blocks")
}

/// Called after [`check_lz4_hadoop`].
#[cfg(feature = "lz4")]
fn decompress_lz4_hadoop(input: &[u8], dst: &mut [u8]) -> std::result::Result<(), String> {
    let mut rest = input;
    let mut pos = 0usize;
    while !rest.is_empty() {
        let block_len = be_u32(&mut rest)?;
        let end = pos
            .checked_add(block_len)
            .filter(|&end| end <= dst.len())
            .ok_or("the blocks hold more than the page")?;

        loop {
            let chunk = hadoop_chunk(&mut rest)?;
            let out = dst.get_mut(pos..end).ok_or("a chunk overran its block")?;

            // Hadoop writes an empty input as an empty chunk, which
            // `lz4_flex` rejects.
            let written = if chunk.is_empty() {
                0
            } else {
                lz4_flex::block::decompress_into(chunk, out).map_err(|e| e.to_string())?
            };

            pos += written.min(out.len());
            if pos == end {
                break;
            }

            if written == 0 {
                return Err("an empty chunk in a block".to_string());
            }
        }
    }

    holds(pos, dst.len(), "the blocks")
}

#[cfg(feature = "lz4")]
const LZ4_FRAME_MAGIC: u32 = 0x184D_2204;

/// The magic of skippable frames, whose low 4 bits are free.
#[cfg(feature = "lz4")]
const LZ4_SKIPPABLE_MAGIC: u32 = 0x184D_2A50;

/// The window of linked LZ4 blocks.
#[cfg(feature = "lz4")]
const LZ4_WINDOW: usize = 64 << 10;

#[cfg(feature = "lz4")]
fn is_lz4_frame(input: &[u8]) -> bool {
    input
        .first_chunk::<4>()
        .map(|magic| u32::from_le_bytes(*magic))
        .is_some_and(|magic| magic == LZ4_FRAME_MAGIC || magic & !0xF == LZ4_SKIPPABLE_MAGIC)
}

/// The descriptor of an LZ4 frame.
#[cfg(feature = "lz4")]
struct Lz4Frame {
    linked: bool,
    block_max: usize,
    content_size: Option<u64>,
}

/// What [`walk_lz4_frames`] finds, in order.
#[cfg(feature = "lz4")]
enum Lz4Item<'a> {
    Frame(Lz4Frame),
    /// A block, stored uncompressed or not.
    Block {
        data: &'a [u8],
        stored: bool,
    },
    /// The end of a frame, with its content checksum if it has one.
    End(Option<u32>),
}

/// Walks a sequence of LZ4 frames (the format of `lz4 -c`), skippable ones
/// included, checking the header checksums and, with `verify_blocks`, the
/// block checksums (xxHash32 of the stored block).
#[cfg(feature = "lz4")]
fn walk_lz4_frames<'a>(
    mut input: &'a [u8],
    verify_blocks: bool,
    mut visit: impl FnMut(Lz4Item<'a>) -> std::result::Result<(), String>,
) -> std::result::Result<(), String> {
    let u32_le = |b: [u8; 4]| u32::from_le_bytes(b);

    while !input.is_empty() {
        let magic = u32_le(take_array(&mut input)?);
        if magic & !0xF == LZ4_SKIPPABLE_MAGIC {
            let size = u32_le(take_array(&mut input)?) as usize;
            take(&mut input, size)?;
            continue;
        }

        if magic != LZ4_FRAME_MAGIC {
            return Err(format!("unknown frame magic {magic:#010x}"));
        }

        let descriptor = input;
        let [flags, block_descriptor] = take_array(&mut input)?;
        if flags >> 6 != 1 || flags & 0x02 != 0 || block_descriptor & 0x8F != 0 {
            return Err(format!(
                "unsupported frame descriptor {flags:#04x} {block_descriptor:#04x}"
            ));
        }

        let block_max = match (block_descriptor >> 4) & 7 {
            4 => 64 << 10,
            5 => 256 << 10,
            6 => 1 << 20,
            7 => 4 << 20,
            code => return Err(format!("invalid block maximum size code {code}")),
        };

        if flags & 0x01 != 0 {
            return Err("the frame needs a dictionary".to_string());
        }

        let content_size = if flags & 0x08 != 0 {
            Some(u64::from_le_bytes(take_array(&mut input)?))
        } else {
            None
        };

        let descriptor = &descriptor[..descriptor.len() - input.len()];
        let [header_checksum] = take_array(&mut input)?;
        if (xxh32(descriptor, 0) >> 8) as u8 != header_checksum {
            return Err("frame header checksum mismatch".to_string());
        }

        let block_checksums = flags & 0x10 != 0;
        let content_checksum = flags & 0x04 != 0;
        visit(Lz4Item::Frame(Lz4Frame {
            linked: flags & 0x20 == 0,
            block_max,
            content_size,
        }))?;

        loop {
            let word = u32_le(take_array(&mut input)?);
            if word == 0 {
                break;
            }

            let size = (word & 0x7FFF_FFFF) as usize;
            if size > block_max {
                return Err(format!(
                    "a block of {size} bytes exceeds the frame's maximum of {block_max}"
                ));
            }

            let data = take(&mut input, size)?;
            if block_checksums {
                let checksum = u32_le(take_array(&mut input)?);
                if verify_blocks && xxh32(data, 0) != checksum {
                    return Err("block checksum mismatch".to_string());
                }
            }

            visit(Lz4Item::Block {
                data,
                stored: word & 0x8000_0000 != 0,
            })?;
        }

        let checksum = if content_checksum {
            Some(u32_le(take_array(&mut input)?))
        } else {
            None
        };

        visit(Lz4Item::End(checksum))?;
    }

    Ok(())
}

/// The length a sequence of LZ4 frames decompresses to, read from the
/// lengths of their blocks' sequences and checked against the content sizes
/// they record, with their header and block checksums verified.
#[cfg(feature = "lz4")]
fn lz4_frames_len(input: &[u8]) -> std::result::Result<usize, String> {
    let mut total = 0usize;
    let mut frame_len = 0usize;
    let mut frame = None;
    walk_lz4_frames(input, true, |item| {
        match item {
            Lz4Item::Frame(descriptor) => {
                frame_len = 0;
                frame = Some(descriptor);
            }
            Lz4Item::Block { data, stored } => {
                let block_max = frame.as_ref().map_or(0, |f| f.block_max);
                let n = if stored {
                    data.len()
                } else {
                    lz4_block_len(data)?
                };
                if n > block_max {
                    return Err(format!(
                        "a block of {n} bytes exceeds the frame's maximum of {block_max}"
                    ));
                }

                frame_len = frame_len.saturating_add(n);
            }
            Lz4Item::End(_) => {
                if let Some(size) = frame.as_ref().and_then(|f| f.content_size)
                    && size != frame_len as u64
                {
                    return Err(format!("a frame of {size} bytes holds {frame_len}"));
                }

                total = total.saturating_add(frame_len);
            }
        }

        Ok(())
    })?;

    Ok(total)
}

/// Called after [`lz4_frames_len`] (which verifies the block checksums);
/// verifies the content checksums.
#[cfg(feature = "lz4")]
fn decompress_lz4_frames(input: &[u8], dst: &mut [u8]) -> std::result::Result<(), String> {
    let mut pos = 0;
    let mut frame_start = 0;
    let mut frame = None;

    walk_lz4_frames(input, false, |item| {
        match item {
            Lz4Item::Frame(descriptor) => {
                frame_start = pos;
                frame = Some(descriptor);
            }
            Lz4Item::Block { data, stored } => {
                let (linked, block_max) = frame
                    .as_ref()
                    .map_or((false, 0), |f| (f.linked, f.block_max));
                let (before, after) = dst.split_at_mut(pos);
                let limit = after.len().min(block_max);
                let out = &mut after[..limit];
                let written = if stored {
                    out.get_mut(..data.len())
                        .ok_or("the frames hold more than the page")?
                        .copy_from_slice(data);
                    data.len()
                } else if linked {
                    let dict = &before[pos.saturating_sub(LZ4_WINDOW).max(frame_start)..];
                    lz4_flex::block::decompress_into_with_dict(data, out, dict)
                        .map_err(|e| e.to_string())?
                } else {
                    lz4_flex::block::decompress_into(data, out).map_err(|e| e.to_string())?
                };

                pos = pos
                    .checked_add(written)
                    .filter(|&end| end <= dst.len())
                    .ok_or("lz4_flex reported more than it was given")?;
            }
            Lz4Item::End(checksum) => {
                let content = &dst[frame_start..pos];
                if let Some(size) = frame.as_ref().and_then(|f| f.content_size)
                    && size != content.len() as u64
                {
                    return Err(format!(
                        "a frame of {size} bytes decompresses to {}",
                        content.len()
                    ));
                }

                if checksum.is_some_and(|checksum| xxh32(content, 0) != checksum) {
                    return Err("content checksum mismatch".to_string());
                }
            }
        }

        Ok(())
    })?;

    holds(pos, dst.len(), "the frames")
}

/// xxHash32 of `input`, the checksum of LZ4 frames.
#[cfg(feature = "lz4")]
fn xxh32(input: &[u8], seed: u32) -> u32 {
    const P1: u32 = 0x9E37_79B1;
    const P2: u32 = 0x85EB_CA77;
    const P3: u32 = 0xC2B2_AE3D;
    const P4: u32 = 0x27D4_EB2F;
    const P5: u32 = 0x1656_67B1;

    let round = |acc: u32, lane: &[u8; 4]| {
        acc.wrapping_add(u32::from_le_bytes(*lane).wrapping_mul(P2))
            .rotate_left(13)
            .wrapping_mul(P1)
    };

    let (stripes, tail) = input.as_chunks::<16>();
    let mut h = if stripes.is_empty() {
        seed.wrapping_add(P5)
    } else {
        let mut v = [
            seed.wrapping_add(P1).wrapping_add(P2),
            seed.wrapping_add(P2),
            seed,
            seed.wrapping_sub(P1),
        ];
        for stripe in stripes {
            let (lanes, _) = stripe.as_chunks::<4>();
            for (v, lane) in v.iter_mut().zip(lanes) {
                *v = round(*v, lane);
            }
        }

        let [v1, v2, v3, v4] = v;
        v1.rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18))
    };

    // The length is added modulo 2^32.
    h = h.wrapping_add(input.len() as u32);

    let (words, bytes) = tail.as_chunks::<4>();
    for word in words {
        h = h
            .wrapping_add(u32::from_le_bytes(*word).wrapping_mul(P3))
            .rotate_left(17)
            .wrapping_mul(P4);
    }

    for &byte in bytes {
        h = h
            .wrapping_add(u32::from(byte).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
    }

    h ^= h >> 15;
    h = h.wrapping_mul(P2);
    h ^= h >> 13;
    h = h.wrapping_mul(P3);
    h ^ (h >> 16)
}

#[cfg(feature = "flate2")]
fn gzip() -> Result<Codec> {
    Ok(Codec::Gzip(flate2::Decompress::new(false)))
}

#[cfg(not(feature = "flate2"))]
fn gzip() -> Result<Codec> {
    Err(crate::disabled("flate2"))
}

/// Splits the header of a gzip member (RFC 1952) off `input`.
#[cfg(feature = "flate2")]
fn gzip_header(input: &mut &[u8]) -> std::result::Result<(), String> {
    const FHCRC: u8 = 0x02;
    const FEXTRA: u8 = 0x04;
    const FNAME: u8 = 0x08;
    const FCOMMENT: u8 = 0x10;
    const RESERVED: u8 = 0xE0;

    let whole = *input;
    let [id1, id2, method, flags, ..] = take_array::<10>(input)?;
    if [id1, id2, method] != [0x1f, 0x8b, 8] {
        return Err("not a gzip member".to_string());
    }

    if flags & RESERVED != 0 {
        return Err(format!("reserved gzip flags {flags:#04x}"));
    }

    if flags & FEXTRA != 0 {
        let len = u16::from_le_bytes(take_array(input)?);
        take(input, usize::from(len))?;
    }

    for flag in [FNAME, FCOMMENT] {
        if flags & flag != 0 {
            let end = input
                .iter()
                .position(|&b| b == 0)
                .ok_or("unterminated gzip header string")?;
            take(input, end + 1)?;
        }
    }

    if flags & FHCRC != 0 {
        let header_len = whole.len() - input.len();
        let expected = u16::from_le_bytes(take_array(input)?);
        let mut crc = flate2::Crc::new();
        crc.update(&whole[..header_len]);
        if crc.sum() as u16 != expected {
            return Err("gzip header CRC mismatch".to_string());
        }
    }

    Ok(())
}

/// Whether `flate2`'s inflate writes into uninitialised memory as it is.
/// With miniz_oxide as the backend (`flate2-rust_backend` alone),
/// `decompress_uninit` zero-fills all the output space of every call, the
/// rest of the page once per gzip member; zlib-rs, which `flate2-zlib-rs`
/// selects over miniz_oxide, does not.
#[cfg(feature = "flate2")]
const INFLATE_UNINIT: bool = cfg!(feature = "flate2-zlib-rs");

/// Decompresses one or more concatenated gzip members: into the
/// uninitialised page with `uninit`, else into the page zero-filled once.
#[cfg(feature = "flate2")]
fn decompress_gzip(
    inflate: &mut flate2::Decompress,
    mut input: &[u8],
    dst: &mut Dst<'_>,
    uninit: bool,
) -> std::result::Result<(), String> {
    use flate2::{FlushDecompress, Status};

    let len = dst.len();
    let mut written = 0;
    loop {
        gzip_header(&mut input)?;
        inflate.reset(false);
        let member_start = written;

        loop {
            let (in_before, out_before) = (inflate.total_in(), inflate.total_out());
            let room = len - written;
            let status = if uninit {
                let out = &mut dst.uninit_mut()[written..];
                inflate.decompress_uninit(input, out, FlushDecompress::None)
            } else {
                let out = &mut dst.init_to(len)[written..];
                inflate.decompress(input, out, FlushDecompress::None)
            }
            .map_err(|e| format!("invalid deflate stream: {e}"))?;
            let consumed = inflate.total_in() - in_before;
            let produced = inflate.total_out() - out_before;
            if produced > room as u64 || consumed > input.len() as u64 {
                return Err("inflate reported more than it was given".to_string());
            }

            written += produced as usize;

            // SAFETY: inflate wrote the `produced` bytes after the old
            // `written`, and the bytes before it were written by earlier
            // calls.
            unsafe { dst.assume_init(written) };

            input = &input[consumed as usize..];

            if status == Status::StreamEnd {
                break;
            }

            if consumed == 0 && produced == 0 {
                return Err(if written == len {
                    "decompresses to more than the page".to_string()
                } else {
                    format!("truncated deflate stream after {written} bytes")
                });
            }
        }

        let [c0, c1, c2, c3, s0, s1, s2, s3] =
            take_array(&mut input).map_err(|_| "truncated gzip trailer".to_string())?;
        let member = &dst.init_to(written)[member_start..];
        let mut crc = flate2::Crc::new();
        crc.update(member);
        if crc.sum() != u32::from_le_bytes([c0, c1, c2, c3]) {
            return Err("gzip CRC-32 mismatch".to_string());
        }

        if u32::from_le_bytes([s0, s1, s2, s3]) != member.len() as u32 {
            return Err("gzip length mismatch".to_string());
        }

        if input.is_empty() {
            break;
        }
    }

    if written != len {
        return Err(format!("decompresses to {written} bytes"));
    }

    Ok(())
}

#[cfg(feature = "brotli")]
fn brotli() -> Result<Codec> {
    Ok(Codec::Brotli)
}

#[cfg(not(feature = "brotli"))]
fn brotli() -> Result<Codec> {
    Err(crate::disabled("brotli"))
}

/// The output space zero-filled before the Brotli decoder first needs more.
#[cfg(feature = "brotli")]
const BROTLI_FIRST_WINDOW: usize = 64 << 10;

/// Why a decompression into a growing `Vec` failed.
#[cfg(feature = "brotli")]
enum Grow {
    /// The `Vec` could not grow by this many bytes.
    Reserve(usize, std::collections::TryReserveError),
    /// The stream is corrupt.
    Stream(String),
}

/// [`decompress_brotli`] appending to `out`, which grows as the decoder
/// fills it, doubling up to `len`: a claim the stream does not back is not
/// allocated. On an error `out` may hold more bytes than it did.
#[cfg(feature = "brotli")]
fn decompress_brotli_vec(
    input: &[u8],
    len: usize,
    out: &mut Vec<u8>,
) -> std::result::Result<(), Grow> {
    use brotli::enc::StandardAlloc;
    use brotli::{BrotliDecompressStream, BrotliResult, BrotliState};

    let start = out.len();
    let mut state = BrotliState::new_strict(
        StandardAlloc::default(),
        StandardAlloc::default(),
        StandardAlloc::default(),
    );

    let mut window = len.min(input.len().saturating_mul(4).max(BROTLI_FIRST_WINDOW));
    let mut available_in = input.len();
    let mut input_offset = 0;
    let mut output_offset = 0;
    let mut total_out = 0;
    loop {
        let more = (start + window).saturating_sub(out.len());
        out.try_reserve_exact(more)
            .map_err(|e| Grow::Reserve(more, e))?;
        #[cfg(test)]
        tests::count_zeroed(more);
        out.resize(start + window, 0);
        let dst = &mut out[start..];
        let mut available_out = dst.len() - output_offset;
        match BrotliDecompressStream(
            &mut available_in,
            &mut input_offset,
            input,
            &mut available_out,
            &mut output_offset,
            dst,
            &mut total_out,
            &mut state,
        ) {
            BrotliResult::ResultSuccess => break,
            BrotliResult::NeedsMoreOutput if window < len => {
                window = window.saturating_mul(2).min(len);
            }
            BrotliResult::NeedsMoreOutput => {
                return Err(Grow::Stream(
                    "decompresses to more than the page".to_string(),
                ));
            }
            BrotliResult::NeedsMoreInput => {
                return Err(Grow::Stream(format!(
                    "truncated brotli stream after {output_offset} bytes"
                )));
            }
            BrotliResult::ResultFailure => {
                return Err(Grow::Stream("invalid brotli stream".to_string()));
            }
        }
    }

    if available_in != 0 {
        return Err(Grow::Stream(format!(
            "{available_in} bytes follow the end of the brotli stream"
        )));
    }

    if output_offset != len {
        return Err(Grow::Stream(format!(
            "decompresses to {output_offset} bytes"
        )));
    }

    Ok(())
}

#[cfg(feature = "brotli")]
fn decompress_brotli(input: &[u8], dst: &mut Dst<'_>) -> std::result::Result<(), String> {
    use brotli::enc::StandardAlloc;
    use brotli::{BrotliDecompressStream, BrotliResult, BrotliState};

    let len = dst.len();
    let mut state = BrotliState::new_strict(
        StandardAlloc::default(),
        StandardAlloc::default(),
        StandardAlloc::default(),
    );

    // The output space doubles as the decoder fills it, so a claim the
    // stream does not back is not zero-filled.
    let mut window = len.min(input.len().saturating_mul(4).max(BROTLI_FIRST_WINDOW));
    let mut available_in = input.len();
    let mut input_offset = 0;
    let mut output_offset = 0;
    let mut total_out = 0;
    loop {
        let out = dst.init_to(window);
        let mut available_out = out.len() - output_offset;
        match BrotliDecompressStream(
            &mut available_in,
            &mut input_offset,
            input,
            &mut available_out,
            &mut output_offset,
            out,
            &mut total_out,
            &mut state,
        ) {
            BrotliResult::ResultSuccess => break,
            BrotliResult::NeedsMoreOutput if window < len => {
                window = window.saturating_mul(2).min(len);
            }
            BrotliResult::NeedsMoreOutput => {
                return Err("decompresses to more than the page".to_string());
            }
            BrotliResult::NeedsMoreInput => {
                return Err(format!(
                    "truncated brotli stream after {output_offset} bytes"
                ));
            }
            BrotliResult::ResultFailure => return Err("invalid brotli stream".to_string()),
        }
    }

    if available_in != 0 {
        return Err(format!(
            "{available_in} bytes follow the end of the brotli stream"
        ));
    }

    if output_offset != len {
        return Err(format!("decompresses to {output_offset} bytes"));
    }

    Ok(())
}
