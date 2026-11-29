//! Page compression that appends straight to a destination buffer, and
//! [`Decompressor`], page decompression that writes straight into one (its
//! documentation has the table for decompression).
//!
//! Per codec, [`Compressor::compress`]:
//!
//! | codec     | writes into the spare capacity of `out`        | allocates per call            |
//! |-----------|------------------------------------------------|-------------------------------|
//! | `SNAPPY`  | after zero-filling the bound                   | nothing after warm-up         |
//! | `ZSTD`    | uninitialised, no zero-fill                    | nothing after warm-up [^zstd] |
//! | `LZ4_RAW` | after zero-filling the bound                   | nothing after warm-up         |
//! | `LZ4`     | after zero-filling the bound + 8               | nothing after warm-up         |
//! | `GZIP`    | after zero-filling each window of at most 32 KiB, about the output size | nothing |
//! | `BROTLI`  | after zero-filling the bound                   | a new encoder [^brotli]       |
//!
//! The zero-fills are unavoidable in safe code: `snap`, `lz4_flex` and
//! `brotli` only write into `&mut [u8]`, and `flate2` writes into spare
//! capacity only through `compress_vec`, which cannot limit the output space
//! of a call as `GZIP` must.
//!
//! [^zstd]: The context's workspace grows when a page needs larger tables
//! than any before it, and zstd shrinks it again after 128 consecutive pages
//! that use less than a third of it.
//!
//! [^brotli]: `brotli` cannot reset a finished encoder, so every page
//! allocates and frees the window, hash tables and output storage.

#![cfg_attr(
    not(any(
        feature = "snap",
        feature = "zstd",
        feature = "lz4",
        feature = "flate2",
        feature = "brotli"
    )),
    expect(
        unused_variables,
        unreachable_code,
        reason = "`Codec` has no variants without codec features"
    )
)]

use std::fmt;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::{BrotliLevel, Compression, GzipLevel, ZstdLevel};

pub mod buffer;
pub use buffer::SegmentBuf;

mod decompress;
pub use decompress::Decompressor;

/// The largest page body, compressed or not, that a page header can describe.
pub const MAX_PAGE_LEN: usize = i32::MAX as usize;

/// A compressor for one Parquet codec, created once per column encoder and
/// reused for every page.
pub struct Compressor {
    codec: Compression,
    inner: Codec,
    #[cfg(any(test, feature = "test-utils"))]
    never_fits: bool,
}

enum Codec {
    #[cfg(feature = "snap")]
    Snappy(Box<snap::raw::Encoder>),
    #[cfg(feature = "zstd")]
    Zstd(zstd::bulk::Compressor<'static>),
    #[cfg(feature = "lz4")]
    Lz4Raw(Lz4),
    #[cfg(feature = "lz4")]
    Lz4Hadoop(Lz4),
    #[cfg(feature = "flate2")]
    Gzip(Gzip),
    #[cfg(feature = "brotli")]
    Brotli(Brotli),
}

impl fmt::Debug for Compressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Compressor")
            .field("codec", &self.codec)
            .finish_non_exhaustive()
    }
}

impl Compressor {
    /// Creates the compressor of `codec`, or `None` for
    /// [`Compression::UNCOMPRESSED`].
    ///
    /// Returns an error for `LZO` and for a codec whose cargo feature is
    /// disabled.
    pub fn try_new(codec: Compression) -> Result<Option<Self>> {
        let inner = match codec {
            Compression::UNCOMPRESSED => return Ok(None),
            Compression::SNAPPY => snappy()?,
            Compression::ZSTD(level) => zstd(level)?,
            Compression::LZ4_RAW => lz4(false)?,
            Compression::LZ4 => lz4(true)?,
            Compression::GZIP(level) => gzip(level)?,
            Compression::BROTLI(level) => brotli(level)?,
            Compression::LZO => {
                return Err(ParquetError::NYI(format!(
                    "The codec type {codec} is not supported yet"
                )));
            }
        };

        Ok(Some(Self {
            codec,
            inner,
            #[cfg(any(test, feature = "test-utils"))]
            never_fits: false,
        }))
    }

    /// The codec, as recorded in the column chunk metadata.
    pub fn codec(&self) -> Compression {
        self.codec
    }

    /// An upper bound on the bytes [`Self::compress`] appends for an input of
    /// `input_len` bytes, for any `input_len` up to [`MAX_PAGE_LEN`].
    ///
    /// With this much spare capacity in `out`, `compress` does not reallocate
    /// `out`. The bounds of `SNAPPY`, `ZSTD` and the `LZ4` codecs are the
    /// codec libraries' own guarantees. Deflate (`GZIP`) and `BROTLI` have no
    /// such guarantee for every level and backend, so for them this is
    /// zlib-ng's `compressBound` and brotli's `BrotliEncoderMaxCompressedSize`
    /// plus flush slack; should an encoder exceed it, `compress` grows `out`
    /// instead of failing.
    pub fn max_compressed_len(&self, input_len: usize) -> usize {
        match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy(_) => snappy_bound(input_len),
            #[cfg(feature = "zstd")]
            Codec::Zstd(_) => zstd::zstd_safe::compress_bound(input_len),
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw(_) => lz4_flex::block::get_maximum_output_size(input_len),
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop(_) => {
                HADOOP_PREFIX_LEN + lz4_flex::block::get_maximum_output_size(input_len)
            }
            #[cfg(feature = "flate2")]
            Codec::Gzip(_) => gzip_bound(input_len),
            #[cfg(feature = "brotli")]
            Codec::Brotli(_) => brotli_bound(input_len),
        }
    }

    /// Compresses `input` and appends the result to `out`.
    ///
    /// Reallocates `out` only if its spare capacity is less than
    /// [`Self::max_compressed_len`] of `input.len()`. On an error `out` is
    /// left as it was.
    pub fn compress(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<()> {
        self.compress_with(input, out, Grow::Yes).map(|_| ())
    }

    /// [`Self::compress`] that never reallocates `out`: returns `Ok(false)`
    /// and leaves `out` as it was if the output does not fit its spare
    /// capacity. With [`Self::max_compressed_len`] of spare capacity this
    /// only happens if a `GZIP` or `BROTLI` encoder exceeds its bound.
    pub fn compress_within(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<bool> {
        #[cfg(any(test, feature = "test-utils"))]
        if self.never_fits {
            return Ok(false);
        }

        let capacity = out.capacity();
        let fits = self.compress_with(input, out, Grow::No)?;
        debug_assert_eq!(out.capacity(), capacity);
        Ok(fits)
    }

    /// Compresses `input` into `out`, reusing its initialized tail without
    /// zero-filling previously initialized bytes.
    pub fn compress_buf(&mut self, input: &[u8], out: &mut SegmentBuf) -> Result<()> {
        self.compress_with_buf(input, out, Grow::Yes).map(|_| ())
    }

    /// [`Self::compress_within`] into a [`SegmentBuf`], avoiding repeated
    /// zero-fills on bytes below the segment's high-water mark.
    pub fn compress_within_buf(&mut self, input: &[u8], out: &mut SegmentBuf) -> Result<bool> {
        #[cfg(any(test, feature = "test-utils"))]
        if self.never_fits {
            return Ok(false);
        }

        let capacity = out.capacity();
        let fits = self.compress_with_buf(input, out, Grow::No)?;
        debug_assert_eq!(out.capacity(), capacity);
        Ok(fits)
    }

    #[cfg_attr(
        not(any(
            feature = "snap",
            feature = "zstd",
            feature = "lz4",
            feature = "flate2"
        )),
        expect(
            clippy::needless_pass_by_ref_mut,
            reason = "the enabled codecs keep no state between pages"
        )
    )]
    fn compress_with_buf(
        &mut self,
        input: &[u8],
        out: &mut SegmentBuf,
        grow: Grow,
    ) -> Result<bool> {
        if input.len() > MAX_PAGE_LEN {
            return Err(ParquetError::General(format!(
                "Cannot compress a page of {} bytes, more than the maximum of {MAX_PAGE_LEN}",
                input.len()
            )));
        }

        let start = out.len();

        if grow == Grow::No && self.bound_is_guaranteed() {
            let bound = self.max_compressed_len(input.len());
            if out.spare_capacity() < bound {
                return Ok(false);
            }
        }

        let result: Result<bool> = match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy(ref mut encoder) => {
                compress_snappy_buf(encoder, input, out).map(|()| true)
            }
            #[cfg(feature = "zstd")]
            Codec::Zstd(ref mut compressor) => {
                compress_zstd_buf(compressor, input, out).map(|()| true)
            }
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw(ref mut lz4) => lz4.compress_raw_buf(input, out).map(|()| true),
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop(ref mut lz4) => lz4.compress_hadoop_buf(input, out).map(|()| true),
            #[cfg(feature = "flate2")]
            Codec::Gzip(ref mut gzip) => gzip.compress_buf(input, out, grow),
            #[cfg(feature = "brotli")]
            Codec::Brotli(ref brotli) => brotli.compress_buf(input, out, grow),
        };

        if !matches!(result, Ok(true)) {
            out.truncate(start);
        }

        result
    }

    #[cfg_attr(
        not(any(
            feature = "snap",
            feature = "zstd",
            feature = "lz4",
            feature = "flate2"
        )),
        expect(
            clippy::needless_pass_by_ref_mut,
            reason = "the enabled codecs keep no state between pages"
        )
    )]
    fn compress_with(&mut self, input: &[u8], out: &mut Vec<u8>, grow: Grow) -> Result<bool> {
        if input.len() > MAX_PAGE_LEN {
            return Err(ParquetError::General(format!(
                "Cannot compress a page of {} bytes, more than the maximum of {MAX_PAGE_LEN}",
                input.len()
            )));
        }

        let start = out.len();

        if grow == Grow::No && self.bound_is_guaranteed() {
            let bound = self.max_compressed_len(input.len());
            if out.capacity() - start < bound {
                return Ok(false);
            }
        }

        let result: Result<bool> = match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy(ref mut encoder) => compress_snappy(encoder, input, out).map(|()| true),
            #[cfg(feature = "zstd")]
            Codec::Zstd(ref mut compressor) => compress_zstd(compressor, input, out).map(|()| true),
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw(ref mut lz4) => lz4.compress_raw(input, out).map(|()| true),
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop(ref mut lz4) => lz4.compress_hadoop(input, out).map(|()| true),
            #[cfg(feature = "flate2")]
            Codec::Gzip(ref mut gzip) => gzip.compress(input, out, grow),
            #[cfg(feature = "brotli")]
            Codec::Brotli(ref brotli) => brotli.compress(input, out, grow),
        };

        if !matches!(result, Ok(true)) {
            out.truncate(start);
        }

        result
    }

    /// Whether every output fits [`Self::max_compressed_len`], as the codec
    /// library guarantees.
    fn bound_is_guaranteed(&self) -> bool {
        match self.inner {
            #[cfg(feature = "flate2")]
            Codec::Gzip(_) => false,
            #[cfg(feature = "brotli")]
            Codec::Brotli(_) => false,
            #[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
            _ => true,
        }
    }

    /// Makes [`Self::compress_within`] report that no output fits, as if an
    /// encoder exceeded its bound.
    #[cfg(any(test, feature = "test-utils"))]
    #[doc(hidden)]
    pub fn set_never_fits(&mut self) {
        self.never_fits = true;
    }
}

/// Whether a compressor may reallocate its output buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Grow {
    Yes,
    No,
}

#[cfg(any(feature = "snap", feature = "zstd", feature = "lz4"))]
fn external(e: impl std::error::Error + Send + Sync + 'static) -> ParquetError {
    ParquetError::External(Box::new(e))
}

#[cfg(not(all(
    feature = "snap",
    feature = "zstd",
    feature = "lz4",
    feature = "flate2",
    feature = "brotli"
)))]
fn disabled(feature: &str) -> ParquetError {
    ParquetError::General(format!("Disabled feature at compile time: {feature}"))
}

/// Grows `out` by `len` zeros and returns them.
#[cfg(any(feature = "snap", feature = "lz4", feature = "brotli"))]
fn zeroed_tail(out: &mut Vec<u8>, len: usize) -> &mut [u8] {
    let start = out.len();
    out.resize(start + len, 0);
    &mut out[start..]
}

#[cfg(feature = "snap")]
fn snappy() -> Result<Codec> {
    Ok(Codec::Snappy(Box::new(snap::raw::Encoder::new())))
}

#[cfg(not(feature = "snap"))]
fn snappy() -> Result<Codec> {
    Err(disabled("snap"))
}

#[cfg(feature = "snap")]
fn snappy_bound(input_len: usize) -> usize {
    snap::raw::max_compress_len(input_len)
}

#[cfg(feature = "snap")]
fn compress_snappy(
    encoder: &mut snap::raw::Encoder,
    input: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    let start = out.len();
    let dst = zeroed_tail(out, snappy_bound(input.len()));
    let len = encoder.compress(input, dst).map_err(external)?;
    out.truncate(start + len);
    Ok(())
}

#[cfg(feature = "snap")]
fn compress_snappy_buf(
    encoder: &mut snap::raw::Encoder,
    input: &[u8],
    out: &mut SegmentBuf,
) -> Result<()> {
    let dst = out.tail_mut(snappy_bound(input.len()));
    let len = encoder.compress(input, dst).map_err(external)?;
    out.advance(len);
    Ok(())
}

#[cfg(feature = "zstd")]
fn zstd(level: ZstdLevel) -> Result<Codec> {
    let compressor = zstd::bulk::Compressor::new(level.compression_level()).map_err(external)?;
    Ok(Codec::Zstd(compressor))
}

#[cfg(not(feature = "zstd"))]
fn zstd(_level: ZstdLevel) -> Result<Codec> {
    Err(disabled("zstd"))
}

#[cfg(feature = "zstd")]
fn compress_zstd(
    compressor: &mut zstd::bulk::Compressor<'static>,
    input: &[u8],
    out: &mut Vec<u8>,
) -> Result<()> {
    let start = out.len();
    out.reserve(zstd::zstd_safe::compress_bound(input.len()));

    // The cursor makes zstd write after the existing bytes, into the
    // uninitialised spare capacity, and set the length to what it wrote.
    let mut cursor = std::io::Cursor::new(&mut *out);
    cursor.set_position(start as u64);
    compressor
        .compress_to_buffer(input, &mut cursor)
        .map_err(external)?;

    Ok(())
}

#[cfg(feature = "zstd")]
fn compress_zstd_buf(
    compressor: &mut zstd::bulk::Compressor<'static>,
    input: &[u8],
    out: &mut SegmentBuf,
) -> Result<()> {
    let start = out.len();
    out.reserve(zstd::zstd_safe::compress_bound(input.len()));
    let vec = out.as_vec_mut();
    let mut cursor = std::io::Cursor::new(&mut *vec);
    cursor.set_position(start as u64);
    compressor
        .compress_to_buffer(input, &mut cursor)
        .map_err(external)?;
    out.sync_len();

    Ok(())
}

#[cfg(feature = "lz4")]
const HADOOP_PREFIX_LEN: usize = 8;

/// `lz4_flex` block compression with reused hash tables. As
/// `lz4_flex::block::compress_into` does, inputs shorter than `u16::MAX`
/// use the 16-bit table and longer ones the 32-bit table, so the output is
/// the same.
#[cfg(feature = "lz4")]
struct Lz4 {
    small: lz4_flex::block::CompressTable,
    large: Option<lz4_flex::block::CompressTable>,
}

#[cfg(feature = "lz4")]
fn lz4(hadoop: bool) -> Result<Codec> {
    let lz4 = Lz4 {
        small: lz4_flex::block::CompressTable::small(),
        large: None,
    };

    Ok(if hadoop {
        Codec::Lz4Hadoop(lz4)
    } else {
        Codec::Lz4Raw(lz4)
    })
}

#[cfg(not(feature = "lz4"))]
fn lz4(_hadoop: bool) -> Result<Codec> {
    Err(disabled("lz4"))
}

#[cfg(feature = "lz4")]
impl Lz4 {
    fn compress_into(&mut self, input: &[u8], dst: &mut [u8]) -> Result<usize> {
        let table = if input.len() < usize::from(u16::MAX) {
            &mut self.small
        } else {
            self.large
                .get_or_insert_with(lz4_flex::block::CompressTable::large)
        };

        lz4_flex::block::compress_into_with_table(input, dst, table).map_err(external)
    }

    fn compress_raw(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let start = out.len();
        let bound = lz4_flex::block::get_maximum_output_size(input.len());
        let len = self.compress_into(input, zeroed_tail(out, bound))?;
        out.truncate(start + len);
        Ok(())
    }

    /// Hadoop LZ4 framing: one frame with big-endian uncompressed and
    /// compressed sizes followed by one LZ4 block.
    fn compress_hadoop(&mut self, input: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let start = out.len();
        let bound = lz4_flex::block::get_maximum_output_size(input.len());
        let dst = zeroed_tail(out, HADOOP_PREFIX_LEN + bound);
        let len = self.compress_into(input, &mut dst[HADOOP_PREFIX_LEN..])?;

        // Both fit: `compress` limits the input to `MAX_PAGE_LEN` and the
        // output is at most the bound, which `compress_into` checks.
        let sizes = [input.len(), len].map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        dst[..4].copy_from_slice(&sizes[0].to_be_bytes());
        dst[4..HADOOP_PREFIX_LEN].copy_from_slice(&sizes[1].to_be_bytes());
        out.truncate(start + HADOOP_PREFIX_LEN + len);

        Ok(())
    }

    fn compress_raw_buf(&mut self, input: &[u8], out: &mut SegmentBuf) -> Result<()> {
        let bound = lz4_flex::block::get_maximum_output_size(input.len());
        let len = self.compress_into(input, out.tail_mut(bound))?;
        out.advance(len);
        Ok(())
    }

    fn compress_hadoop_buf(&mut self, input: &[u8], out: &mut SegmentBuf) -> Result<()> {
        let bound = lz4_flex::block::get_maximum_output_size(input.len());
        let dst = out.tail_mut(HADOOP_PREFIX_LEN + bound);
        let len = self.compress_into(input, &mut dst[HADOOP_PREFIX_LEN..])?;
        let sizes = [input.len(), len].map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        dst[..4].copy_from_slice(&sizes[0].to_be_bytes());
        dst[4..HADOOP_PREFIX_LEN].copy_from_slice(&sizes[1].to_be_bytes());
        out.advance(HADOOP_PREFIX_LEN + len);
        Ok(())
    }
}

#[cfg(feature = "flate2")]
const GZIP_HEADER_LEN: usize = 10;

#[cfg(feature = "flate2")]
const GZIP_TRAILER_LEN: usize = 8;

/// A gzip member as `flate2::write::GzEncoder` writes it: the header of
/// `GzBuilder::new()`, a raw deflate stream and the CRC-32 and length.
#[cfg(feature = "flate2")]
struct Gzip {
    deflate: flate2::Compress,
    header: [u8; GZIP_HEADER_LEN],
}

#[cfg(feature = "flate2")]
fn gzip(level: GzipLevel) -> Result<Codec> {
    let level = flate2::Compression::new(level.compression_level());

    // XFL as `GzBuilder` sets it; no flags, mtime 0, OS 255 (unknown).
    let xfl = if level.level() >= flate2::Compression::best().level() {
        2
    } else if level.level() <= flate2::Compression::fast().level() {
        4
    } else {
        0
    };

    Ok(Codec::Gzip(Gzip {
        deflate: flate2::Compress::new(level, false),
        header: [0x1f, 0x8b, 8, 0, 0, 0, 0, 0, xfl, 255],
    }))
}

#[cfg(not(feature = "flate2"))]
fn gzip(_level: GzipLevel) -> Result<Codec> {
    Err(disabled("flate2"))
}

/// The bound of zlib-ng and `zlib-rs` (`compressBound` without the zlib
/// wrapper), whose level 1 writes fixed Huffman blocks of at most 9 bits per
/// byte. It also holds for `miniz_oxide`, which falls back to stored blocks
/// of at most 64 KiB with 5 bytes of overhead each.
#[cfg(feature = "flate2")]
fn deflate_bound(input_len: usize) -> usize {
    let n = input_len;
    n.saturating_add(n.saturating_add(7) >> 3).saturating_add(5)
}

#[cfg(feature = "flate2")]
fn gzip_bound(input_len: usize) -> usize {
    deflate_bound(input_len).saturating_add(GZIP_HEADER_LEN + GZIP_TRAILER_LEN)
}

/// The output space `flate2::write::GzEncoder` gives deflate per call.
/// `zlib-rs` writes different bytes when called with one large output buffer
/// and `Finish` from the start, so `Gzip` calls deflate as `GzEncoder` does.
#[cfg(feature = "flate2")]
const GZ_ENCODER_WINDOW: usize = 32 << 10;

#[cfg(feature = "flate2")]
impl Gzip {
    /// Calls deflate as `GzEncoder::write_all` and `try_finish` do: without
    /// flushing until all input is read, then finishing, with at most
    /// [`GZ_ENCODER_WINDOW`] bytes of output space per call. A call gets
    /// less only when the rest of the output fits in it, so that small pages
    /// zero-fill less; the tests check this keeps the output identical.
    ///
    /// Without [`Grow::Yes`], returns `Ok(false)` where the output space
    /// would have to grow.
    fn compress(&mut self, input: &[u8], out: &mut Vec<u8>, grow: Grow) -> Result<bool> {
        use flate2::{FlushCompress, Status};

        let spare = |out: &Vec<u8>| out.capacity() - out.len();

        match grow {
            Grow::Yes => out.reserve(gzip_bound(input.len())),
            Grow::No if spare(out) < GZIP_HEADER_LEN => return Ok(false),
            Grow::No => {}
        }

        out.extend_from_slice(&self.header);
        self.deflate.reset();
        let bound = deflate_bound(input.len());
        let mut read = 0;
        let mut finish = input.is_empty();
        loop {
            let start = out.len();
            let left = bound.saturating_sub(self.deflate.total_out() as usize);
            let window = match out.capacity() - start {
                0 if grow == Grow::No => return Ok(false),
                0 => GZ_ENCODER_WINDOW,
                spare => spare.min(GZ_ENCODER_WINDOW),
            }
            .min(left.max(64));

            out.resize(start + window, 0);
            let (in_before, out_before) = (self.deflate.total_in(), self.deflate.total_out());
            let flush = if finish {
                FlushCompress::Finish
            } else {
                FlushCompress::None
            };

            let status = self
                .deflate
                .compress(&input[read..], &mut out[start..], flush)
                .map_err(|e| ParquetError::External(Box::new(e)))?;
            let consumed = (self.deflate.total_in() - in_before) as usize;
            let written = (self.deflate.total_out() - out_before) as usize;
            out.truncate(start + written);
            read += consumed;

            if status == Status::StreamEnd {
                break;
            }

            if consumed == 0 && written == 0 {
                return Err(ParquetError::General(
                    "deflate stopped making progress".to_string(),
                ));
            }

            finish |= read == input.len();
        }

        if grow == Grow::No && spare(out) < GZIP_TRAILER_LEN {
            return Ok(false);
        }

        let mut crc = flate2::Crc::new();
        crc.update(input);
        out.extend_from_slice(&crc.sum().to_le_bytes());
        out.extend_from_slice(&crc.amount().to_le_bytes());

        Ok(true)
    }

    fn compress_buf(&mut self, input: &[u8], out: &mut SegmentBuf, grow: Grow) -> Result<bool> {
        use flate2::{FlushCompress, Status};

        match grow {
            Grow::Yes => out.reserve(gzip_bound(input.len())),
            Grow::No if out.spare_capacity() < GZIP_HEADER_LEN => return Ok(false),
            Grow::No => {}
        }

        out.extend_from_slice(&self.header);
        self.deflate.reset();
        let bound = deflate_bound(input.len());
        let mut read = 0;
        let mut finish = input.is_empty();
        loop {
            let left = bound.saturating_sub(self.deflate.total_out() as usize);
            let window = match out.spare_capacity() {
                0 if grow == Grow::No => return Ok(false),
                0 => GZ_ENCODER_WINDOW,
                spare => spare.min(GZ_ENCODER_WINDOW),
            }
            .min(left.max(64));

            if grow == Grow::Yes {
                out.reserve(window);
            }

            let (in_before, out_before) = (self.deflate.total_in(), self.deflate.total_out());
            let flush = if finish {
                FlushCompress::Finish
            } else {
                FlushCompress::None
            };

            let status = self
                .deflate
                .compress(&input[read..], out.tail_mut(window), flush)
                .map_err(|e| ParquetError::External(Box::new(e)))?;
            let consumed = (self.deflate.total_in() - in_before) as usize;
            let written = (self.deflate.total_out() - out_before) as usize;
            out.advance(written);
            read += consumed;

            if status == Status::StreamEnd {
                break;
            }

            if consumed == 0 && written == 0 {
                return Err(ParquetError::General(
                    "deflate stopped making progress".to_string(),
                ));
            }

            finish |= read == input.len();
        }

        if grow == Grow::No && out.spare_capacity() < GZIP_TRAILER_LEN {
            return Ok(false);
        }

        let mut crc = flate2::Crc::new();
        crc.update(input);
        out.extend_from_slice(&crc.sum().to_le_bytes());
        out.extend_from_slice(&crc.amount().to_le_bytes());

        Ok(true)
    }
}

/// Direct Brotli encoder without `CompressorWriter`'s intermediate 4 KiB
/// buffer.
#[cfg(feature = "brotli")]
struct Brotli {
    quality: u32,
}

/// Default Brotli sliding window size (`lgwin = 22`).
#[cfg(feature = "brotli")]
const BROTLI_LG_WINDOW_SIZE: u32 = 22;

/// Extra output slack for the empty metadata block and final empty meta-block
/// emitted by the `FLUSH` + `FINISH` sequence.
#[cfg(feature = "brotli")]
const BROTLI_FLUSH_SLACK: usize = 8;

#[cfg(feature = "brotli")]
fn brotli(level: BrotliLevel) -> Result<Codec> {
    Ok(Codec::Brotli(Brotli {
        quality: level.compression_level(),
    }))
}

#[cfg(not(feature = "brotli"))]
fn brotli(_level: BrotliLevel) -> Result<Codec> {
    Err(disabled("brotli"))
}

#[cfg(feature = "brotli")]
fn brotli_bound(input_len: usize) -> usize {
    brotli::enc::encode::BrotliEncoderMaxCompressedSize(input_len) + BROTLI_FLUSH_SLACK
}

#[cfg(feature = "brotli")]
impl Brotli {
    /// Runs the operations `parquet`'s codec runs, so that the output is the
    /// same: `PROCESS` over all of `input`, `FLUSH`, then `FINISH` (from
    /// dropping the writer). Without [`Grow::Yes`], returns `Ok(false)`
    /// where the output space would have to grow.
    fn compress(&self, input: &[u8], out: &mut Vec<u8>, grow: Grow) -> Result<bool> {
        use brotli::enc::encode::{
            BrotliEncoderDestroyInstance, BrotliEncoderOperation, BrotliEncoderParameter,
            BrotliEncoderStateStruct,
        };

        let mut state = BrotliEncoderStateStruct::new(brotli::enc::StandardAlloc::default());
        state.set_parameter(BrotliEncoderParameter::BROTLI_PARAM_QUALITY, self.quality);
        state.set_parameter(
            BrotliEncoderParameter::BROTLI_PARAM_LGWIN,
            BROTLI_LG_WINDOW_SIZE,
        );
        let start = out.len();
        let first = match grow {
            Grow::Yes => brotli_bound(input.len()),
            Grow::No => brotli_bound(input.len()).min(out.capacity() - start),
        };

        zeroed_tail(out, first);
        let mut written = 0;
        let mut read = 0;
        let mut result = Ok(true);
        for op in [
            BrotliEncoderOperation::BROTLI_OPERATION_PROCESS,
            BrotliEncoderOperation::BROTLI_OPERATION_FLUSH,
            BrotliEncoderOperation::BROTLI_OPERATION_FINISH,
        ] {
            loop {
                let dst = &mut out[start..];
                let mut available_in = input.len() - read;
                let mut available_out = dst.len() - written;
                let ok = state.compress_stream(
                    op,
                    &mut available_in,
                    input,
                    &mut read,
                    &mut available_out,
                    dst,
                    &mut written,
                    &mut None,
                    &mut |_, _, _, _| (),
                );

                if !ok {
                    result = Err(ParquetError::General("brotli encoder failed".to_string()));
                    break;
                }

                let done = match op {
                    BrotliEncoderOperation::BROTLI_OPERATION_PROCESS => read == input.len(),
                    BrotliEncoderOperation::BROTLI_OPERATION_FLUSH => !state.has_more_output(),
                    _ => state.is_finished(),
                };

                if done {
                    break;
                }

                if available_out == 0 {
                    if grow == Grow::No {
                        result = Ok(false);
                        break;
                    }

                    let more = (input.len() >> 3).max(4096);
                    zeroed_tail(out, more);
                }
            }

            if !matches!(result, Ok(true)) {
                break;
            }
        }

        BrotliEncoderDestroyInstance(&mut state);
        out.truncate(start + written);
        result
    }

    fn compress_buf(&self, input: &[u8], out: &mut SegmentBuf, grow: Grow) -> Result<bool> {
        use brotli::enc::encode::{
            BrotliEncoderDestroyInstance, BrotliEncoderOperation, BrotliEncoderParameter,
            BrotliEncoderStateStruct,
        };

        let mut state = BrotliEncoderStateStruct::new(brotli::enc::StandardAlloc::default());
        state.set_parameter(BrotliEncoderParameter::BROTLI_PARAM_QUALITY, self.quality);
        state.set_parameter(
            BrotliEncoderParameter::BROTLI_PARAM_LGWIN,
            BROTLI_LG_WINDOW_SIZE,
        );
        let mut window = match grow {
            Grow::Yes => {
                let bound = brotli_bound(input.len());
                out.reserve(bound);
                bound
            }
            Grow::No => brotli_bound(input.len()).min(out.spare_capacity()),
        };

        let mut written = 0;
        let mut read = 0;
        let mut result = Ok(true);
        for op in [
            BrotliEncoderOperation::BROTLI_OPERATION_PROCESS,
            BrotliEncoderOperation::BROTLI_OPERATION_FLUSH,
            BrotliEncoderOperation::BROTLI_OPERATION_FINISH,
        ] {
            loop {
                let dst = out.tail_mut(window);
                let mut available_in = input.len() - read;
                let mut available_out = dst.len() - written;
                let ok = state.compress_stream(
                    op,
                    &mut available_in,
                    input,
                    &mut read,
                    &mut available_out,
                    dst,
                    &mut written,
                    &mut None,
                    &mut |_, _, _, _| (),
                );

                if !ok {
                    result = Err(ParquetError::General("brotli encoder failed".to_string()));
                    break;
                }

                let done = match op {
                    BrotliEncoderOperation::BROTLI_OPERATION_PROCESS => read == input.len(),
                    BrotliEncoderOperation::BROTLI_OPERATION_FLUSH => !state.has_more_output(),
                    _ => state.is_finished(),
                };

                if done {
                    break;
                }

                if available_out == 0 {
                    if grow == Grow::No {
                        result = Ok(false);
                        break;
                    }

                    let more = (input.len() >> 3).max(4096);
                    out.reserve(window + more);
                    window += more;
                }
            }

            if !matches!(result, Ok(true)) {
                break;
            }
        }

        BrotliEncoderDestroyInstance(&mut state);

        if matches!(result, Ok(true)) {
            out.advance(written);
        }

        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncompressed_and_lzo() {
        assert!(
            Compressor::try_new(Compression::UNCOMPRESSED)
                .unwrap()
                .is_none()
        );
        let err = Compressor::try_new(Compression::LZO).unwrap_err();

        assert_eq!(
            err.to_string(),
            "NYI: The codec type LZO is not supported yet"
        );
    }

    /// `compress_within` writes what `compress` writes when the output fits
    /// and otherwise leaves `out` exactly as it was, without reallocating.
    #[test]
    fn compress_within_never_reallocates() {
        let codecs = [
            Compression::SNAPPY,
            Compression::ZSTD(Default::default()),
            Compression::LZ4_RAW,
            Compression::LZ4,
            Compression::GZIP(Default::default()),
            Compression::BROTLI(Default::default()),
        ];
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let random: Vec<u8> = (0..100_000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state as u8
            })
            .collect();

        let text: Vec<u8> = (0..100_000u32)
            .flat_map(|i| (i % 1000).to_le_bytes())
            .collect();

        for codec in codecs {
            let Ok(Some(mut c)) = Compressor::try_new(codec) else {
                continue;
            };

            for input in [&random[..], &text[..], &[][..]] {
                let mut expected = b"prefix".to_vec();
                c.compress(input, &mut expected).unwrap();
                let bound = c.max_compressed_len(input.len());
                let mut out = Vec::with_capacity(6 + bound);
                out.extend_from_slice(b"prefix");
                assert!(c.compress_within(input, &mut out).unwrap(), "{codec}");
                assert_eq!(out, expected, "{codec}");

                // Room for about half of incompressible output
                for spare in [0, 1, 9, 17, input.len() / 2] {
                    let mut out = Vec::with_capacity(6 + spare);
                    out.extend_from_slice(b"prefix");
                    let (ptr, capacity) = (out.as_ptr(), out.capacity());
                    let fits = c.compress_within(input, &mut out).unwrap();
                    assert_eq!((out.as_ptr(), out.capacity()), (ptr, capacity), "{codec}");

                    if fits {
                        assert_eq!(out, expected, "{codec} {spare}");
                    } else {
                        assert_eq!(out, b"prefix", "{codec} {spare}");
                    }

                    if input.len() == random.len() && spare < 17 {
                        assert!(!fits, "{codec} {spare}");
                    }
                }

                // Same checks for `SegmentBuf`: output matches and never reallocates.
                let mut seg = SegmentBuf::with_capacity(6 + bound);
                seg.extend_from_slice(b"prefix");
                let cap = seg.capacity();
                assert!(c.compress_within_buf(input, &mut seg).unwrap(), "{codec}");
                assert_eq!(seg.capacity(), cap, "{codec}");
                assert_eq!(seg.as_slice(), expected.as_slice(), "{codec}");

                // Reusing the segment produces identical output.
                seg.clear();
                seg.extend_from_slice(b"prefix");
                assert!(c.compress_within_buf(input, &mut seg).unwrap(), "{codec}");
                assert_eq!(seg.capacity(), cap, "{codec}");
                assert_eq!(seg.as_slice(), expected.as_slice(), "{codec}");
            }
        }
    }

    #[test]
    fn disabled_codecs_are_errors() {
        let codecs = [
            (Compression::SNAPPY, cfg!(feature = "snap"), "snap"),
            (
                Compression::ZSTD(Default::default()),
                cfg!(feature = "zstd"),
                "zstd",
            ),
            (Compression::LZ4_RAW, cfg!(feature = "lz4"), "lz4"),
            (Compression::LZ4, cfg!(feature = "lz4"), "lz4"),
            (
                Compression::GZIP(Default::default()),
                cfg!(feature = "flate2"),
                "flate2",
            ),
            (
                Compression::BROTLI(Default::default()),
                cfg!(feature = "brotli"),
                "brotli",
            ),
        ];

        for (codec, enabled, feature) in codecs {
            match Compressor::try_new(codec) {
                Ok(Some(c)) if enabled => assert_eq!(c.codec(), codec),
                Err(e) if !enabled => assert_eq!(
                    e.to_string(),
                    format!("Parquet error: Disabled feature at compile time: {feature}")
                ),
                other => panic!("{codec}: unexpected {other:?}"),
            }
        }
    }
}
