//! Safe [`Decompressor`] construction, claim validation, and codec dispatch.

use std::fmt;
use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

use super::{Codec, Decompressor, Dst};
use crate::MAX_PAGE_LEN;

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
        // As `decompress_dst`: a values section may be absent.
        #[cfg(feature = "brotli")]
        if matches!(self.inner, Codec::Brotli) && !(input.is_empty() && uncompressed_len == 0) {
            let start = out.len();
            let result = super::brotli::decompress_brotli_vec(input, uncompressed_len, out);
            if result.is_err() {
                out.truncate(start);
            }
            return result.map_err(|message| match message {
                super::brotli::Grow::Reserve(len, e) => reserve_failed(len, &e),
                super::brotli::Grow::Stream(message) => corrupt(self.codec, message),
            });
        }

        self.decompress_into_vec(input, uncompressed_len, out)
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
        self.decompress_checked_uninit(input, out)
    }

    /// [`Self::decompress_uninit`] of a claim that [`Self::check_claim`]
    /// accepted: it is not checked again.
    pub fn decompress_checked_uninit<'a>(
        &mut self,
        input: &[u8],
        out: &'a mut [MaybeUninit<u8>],
    ) -> Result<&'a mut [u8]> {
        let mut dst = Dst::uninit(out);
        self.decompress_dst(input, &mut dst)?;
        Ok(dst.into_init())
    }

    /// Validates generic length and expansion ratio bounds before codec-specific
    /// header inspection. Returns `Ok(true)` when `input` and `len` are both 0.
    pub(super) fn check_claim_bounds(&self, input: &[u8], len: usize) -> Result<bool> {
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
            Codec::Zstd(_) => super::zstd::check_frames(input, len).map(|_| ()),
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop => super::lz4::check_lz4_len(input, len),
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

    #[inline]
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
    pub(super) fn decompress_dst(&mut self, input: &[u8], dst: &mut Dst<'_>) -> Result<()> {
        // A Data Page v2 whose values are all null may have no values
        // section at all.
        if input.is_empty() && dst.len() == 0 {
            return Ok(());
        }

        let result: std::result::Result<(), String> = match self.inner {
            #[cfg(feature = "snap")]
            Codec::Snappy => super::decompress_snappy(input, dst),
            #[cfg(feature = "zstd")]
            Codec::Zstd(ref mut context) => super::zstd::decompress_zstd(context, input, dst),
            #[cfg(feature = "lz4")]
            Codec::Lz4Raw => super::decompress_lz4_raw_dst(input, dst),
            #[cfg(feature = "lz4")]
            Codec::Lz4Hadoop => super::lz4::decompress_lz4(input, dst),
            #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
            Codec::Gzip(ref mut inflate) => {
                super::gzip::decompress_gzip(inflate, input, dst, super::gzip::INFLATE_UNINIT)
            }
            #[cfg(feature = "brotli")]
            Codec::Brotli => super::brotli::decompress_brotli(input, dst),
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

pub(super) fn corrupt(codec: CompressionCodec, message: impl fmt::Display) -> ParquetError {
    ParquetError::general_fmt(format_args!("Corrupt {codec} page: {message}"))
}

pub(crate) fn reserve_failed(len: usize, e: &std::collections::TryReserveError) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "Cannot allocate {len} bytes for a decompressed page: {e}"
    ))
}

/// Splits the first `n` bytes off `input`.
#[cfg(any(
    feature = "lz4",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")
))]
pub(super) fn take<'a>(input: &mut &'a [u8], n: usize) -> std::result::Result<&'a [u8], String> {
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
pub(super) fn take_array<const N: usize>(
    input: &mut &[u8],
) -> std::result::Result<[u8; N], String> {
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
    let (preamble, _) = super::snappy::read_preamble(input)?;
    if preamble != len {
        return Err(format!("the stream holds {preamble} bytes"));
    }

    Ok(())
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
