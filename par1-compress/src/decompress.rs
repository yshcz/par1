//! Page decompression into a destination of the length the page header
//! claims.

use std::fmt;
use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

use crate::{MAX_PAGE_LEN, SegmentBuf};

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
/// | `GZIP`    | uninitialised, no zero-fill                    | nothing after warm-up [^gzip] |
/// | `BROTLI`  | after zero-filling as the output grows, at most twice what it holds | a new decoder [^brotli] |
///
/// The zero-fill covers only the bytes past the high-water mark of a
/// [`SegmentBuf`], and none of an initialized `&mut [u8]` given to
/// [`Self::decompress_into`]. It is unavoidable in safe code: `snap`,
/// `lz4_flex` and `brotli` only write into `&mut [u8]`. zstd and `flate2`'s
/// `decompress_uninit` write into uninitialised memory.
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
/// stream records (the Snappy preamble, the content sizes of ZSTD and LZ4
/// frames, the Hadoop LZ4 prefixes) and stay within the codec's largest
/// expansion of the input (Snappy 22, LZ4 255, deflate 1032 and ZSTD 32768
/// times; Brotli has no useful bound). Within that, the destination is
/// reserved up front at the claimed length, at most [`MAX_PAGE_LEN`]:
/// bounding the claim further, for example by the column chunk's total
/// uncompressed size and the reader's memory limit, is the caller's job.
///
/// # Codec variants
///
/// * `GZIP`: any number of concatenated members, each with its CRC-32 and
///   length checked.
/// * `ZSTD`: any number of frames, with or without their content size, and
///   skippable frames.
/// * `LZ4`: as Arrow C++ and arrow-rs read it, tried in order: Hadoop framing
///   (blocks each with a big-endian uncompressed and compressed length, as
///   [`crate::Compressor`] and parquet-mr write), then LZ4 frames (any
///   number, skippable ones included, linked or independent blocks; their
///   checksums are not verified), then one raw LZ4 block.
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
    /// Reserves exactly what is missing for `uncompressed_len` bytes, so
    /// appending several pages to one `Vec` should reserve for all of them
    /// first. On an error the length of `out` is as it was.
    pub fn decompress(
        &mut self,
        input: &[u8],
        uncompressed_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        self.check_claim(input, uncompressed_len)?;
        out.try_reserve_exact(uncompressed_len)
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
        out.try_reserve_exact(uncompressed_len)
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

    /// Rejects, before anything is allocated, a claimed length beyond
    /// [`MAX_PAGE_LEN`], beyond what the codec can expand `input` to, or
    /// other than the size the stream records.
    fn check_claim(&self, input: &[u8], len: usize) -> Result<()> {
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
            // The Hadoop prefixes are checked in `decompress_lz4_hadoop`:
            // the input may be in another LZ4 variant.
            #[cfg(any(feature = "lz4", feature = "flate2", feature = "brotli"))]
            _ => Ok(()),
        };

        recorded.map_err(|message| corrupt(self.codec, message))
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
            Codec::Lz4Hadoop => decompress_lz4(input, dst.init_to(dst.len())),
            #[cfg(feature = "flate2")]
            Codec::Gzip(ref mut inflate) => decompress_gzip(inflate, input, dst),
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
/// block.
#[cfg(feature = "lz4")]
fn decompress_lz4(input: &[u8], dst: &mut [u8]) -> std::result::Result<(), String> {
    let hadoop = match decompress_lz4_hadoop(input, dst) {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };

    let frame = if is_lz4_frame(input) {
        match decompress_lz4_frames(input, dst) {
            Ok(()) => return Ok(()),
            Err(e) => e,
        }
    } else {
        "no frame magic".to_string()
    };

    decompress_lz4_raw(input, dst).map_err(|raw| {
        format!(
            "not Hadoop-framed ({hadoop}), not LZ4 frames ({frame}), not a raw LZ4 block ({raw})"
        )
    })
}

/// Splits one Hadoop block off `input`: its uncompressed length and its
/// compressed bytes.
#[cfg(feature = "lz4")]
fn hadoop_block<'a>(input: &mut &'a [u8]) -> std::result::Result<(usize, &'a [u8]), String> {
    let prefix = take_array::<8>(input)?;
    let [d0, d1, d2, d3, c0, c1, c2, c3] = prefix;
    let uncompressed = u32::from_be_bytes([d0, d1, d2, d3]) as usize;
    let compressed = u32::from_be_bytes([c0, c1, c2, c3]) as usize;
    let block = take(input, compressed)
        .map_err(|_| format!("a block of {compressed} bytes is truncated"))?;
    Ok((uncompressed, block))
}

#[cfg(feature = "lz4")]
fn decompress_lz4_hadoop(input: &[u8], dst: &mut [u8]) -> std::result::Result<(), String> {
    // The prefixes must account for exactly the input and the page before
    // any block is decompressed.
    let mut rest = input;
    let mut total = 0usize;
    while !rest.is_empty() {
        let (uncompressed, _) = hadoop_block(&mut rest)?;
        total = total.saturating_add(uncompressed);
    }

    if total != dst.len() {
        return Err(format!("the blocks hold {total} bytes"));
    }

    let mut rest = input;
    let mut pos = 0;
    while !rest.is_empty() {
        let (uncompressed, block) = hadoop_block(&mut rest)?;
        let end = pos + uncompressed;
        let out = dst
            .get_mut(pos..end)
            .ok_or("the blocks hold more than the page")?;

        // Hadoop writes an empty input as an empty block, which `lz4_flex`
        // rejects.
        if !(uncompressed == 0 && block.is_empty()) {
            let written =
                lz4_flex::block::decompress_into(block, out).map_err(|e| e.to_string())?;
            if written != uncompressed {
                return Err(format!(
                    "a block of {uncompressed} bytes decompresses to {written}"
                ));
            }
        }

        pos = end;
    }

    Ok(())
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

/// Decompresses a sequence of LZ4 frames (the format of `lz4 -c`), without
/// verifying their checksums.
#[cfg(feature = "lz4")]
fn decompress_lz4_frames(mut input: &[u8], dst: &mut [u8]) -> std::result::Result<(), String> {
    let u32_le = |b: [u8; 4]| u32::from_le_bytes(b);
    let mut pos = 0;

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

        let linked = flags & 0x20 == 0;
        let block_checksums = flags & 0x10 != 0;
        let content_checksum = flags & 0x04 != 0;
        let content_size = if flags & 0x08 != 0 {
            Some(u64::from_le_bytes(take_array(&mut input)?))
        } else {
            None
        };

        if flags & 0x01 != 0 {
            return Err("the frame needs a dictionary".to_string());
        }

        // The header checksum.
        take(&mut input, 1)?;

        let frame_start = pos;
        if let Some(size) = content_size
            && size > (dst.len() - pos) as u64
        {
            return Err(format!("a frame of {size} bytes exceeds the page"));
        }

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

            let block = take(&mut input, size)?;
            let (before, after) = dst.split_at_mut(pos);
            let limit = after.len().min(block_max);
            let out = &mut after[..limit];
            let written = if word & 0x8000_0000 != 0 {
                out.get_mut(..size)
                    .ok_or("the frames hold more than the page")?
                    .copy_from_slice(block);
                size
            } else if linked {
                let dict = &before[pos.saturating_sub(LZ4_WINDOW).max(frame_start)..];
                lz4_flex::block::decompress_into_with_dict(block, out, dict)
                    .map_err(|e| e.to_string())?
            } else {
                lz4_flex::block::decompress_into(block, out).map_err(|e| e.to_string())?
            };

            pos = pos
                .checked_add(written)
                .filter(|&end| end <= dst.len())
                .ok_or("lz4_flex reported more than it was given")?;

            if block_checksums {
                take(&mut input, 4)?;
            }
        }

        if content_checksum {
            take(&mut input, 4)?;
        }

        if let Some(size) = content_size
            && (pos - frame_start) as u64 != size
        {
            return Err(format!(
                "a frame of {size} bytes decompresses to {}",
                pos - frame_start
            ));
        }
    }

    if pos != dst.len() {
        return Err(format!("the frames hold {pos} bytes"));
    }

    Ok(())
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

/// Decompresses one or more concatenated gzip members.
#[cfg(feature = "flate2")]
fn decompress_gzip(
    inflate: &mut flate2::Decompress,
    mut input: &[u8],
    dst: &mut Dst<'_>,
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
            let out = &mut dst.uninit_mut()[written..];
            let room = out.len();
            let status = inflate
                .decompress_uninit(input, out, FlushDecompress::None)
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
