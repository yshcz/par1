//! Parquet page compression, decompression, and reusable segment buffers.
//!
//! Create a [`Compressor`] or [`Decompressor`] once per column chunk and reuse
//! it across every page (both `try_new` constructors return `Ok(None)` for
//! uncompressed pages). [`MAX_PAGE_LEN`] caps the largest page body a Parquet
//! page header can describe (`i32::MAX` bytes).
//!
//! Choose a decompression method based on how much of the page you need.
//!
//! - Whole-page decompression on [`Decompressor`] (`decompress`,
//!   `decompress_buf`, `decompress_into`, `decompress_uninit`, and their
//!   `_checked` counterparts) produces the exact uncompressed byte length
//!   claimed by the page header, writing directly into uninitialized memory
//!   for `SNAPPY`, `LZ4_RAW`, `ZSTD`, and `flate2-zlib-rs` `GZIP`.
//! - Incremental streaming via [`DecompressStream`] pairs a [`Decompressor`],
//!   a reusable [`SegmentBuf`], and codec cursor state so sparse or tiled
//!   readers decode only as far into a page as needed (`SNAPPY`, `LZ4_RAW`,
//!   and `ZSTD`).
//!
//! [`SegmentBuf`] tracks the high-water mark of initialized bytes across page
//! reuse so codecs that require `&mut [u8]` output slices avoid repeating
//! zero-fills below previously written bytes.
//!
//! # Feature flags
//!
//! No codecs are enabled by default. Enable `codecs` for the full set, or
//! choose `snap` (Snappy), `zstd` (Zstandard), `lz4` (`LZ4` and `LZ4_RAW`),
//! `brotli` (Brotli), or `flate2-zlib-rs` (GZIP). You can also use
//! `flate2-rust_backend` for GZIP.
//!
//! # Example
//!
//! Enable `snap` to run this round trip.
//!
//! ```
//! # #[cfg(feature = "snap")]
//! # fn main() -> par1_format::errors::Result<()> {
//! use par1_compress::{Compressor, Decompressor};
//! use par1_format::types::{Compression, CompressionCodec};
//!
//! let input = b"parquet page payload repeated repeated repeated";
//! let mut compressor = Compressor::try_new(Compression::SNAPPY)?.unwrap();
//! let mut compressed = Vec::new();
//! compressor.compress(input, &mut compressed)?;
//!
//! let mut decompressor = Decompressor::try_new(CompressionCodec::SNAPPY)?.unwrap();
//! let mut output = Vec::new();
//! decompressor.decompress(&compressed, input.len(), &mut output)?;
//! assert_eq!(output, input);
//! # Ok(())
//! # }
//! # #[cfg(not(feature = "snap"))]
//! # fn main() {}
//! ```

#![deny(unsafe_code)]
#![cfg_attr(
    not(any(
        feature = "snap",
        feature = "zstd",
        feature = "lz4",
        feature = "flate2-rust_backend",
        feature = "flate2-zlib-rs",
        feature = "brotli"
    )),
    expect(
        unused_variables,
        unreachable_code,
        reason = "`Codec` has no variants without codec features"
    )
)]

use par1_format::errors::ParquetError;

mod buffer;
mod compress;
mod decompress;

pub use buffer::SegmentBuf;
pub use compress::Compressor;
#[cfg(all(feature = "snap", feature = "test-utils"))]
#[doc(hidden)]
pub use decompress::snappy_variants;
pub use decompress::{DecompressStream, Decompressor};

/// The largest page body, compressed or not, that a page header can describe.
pub const MAX_PAGE_LEN: usize = i32::MAX as usize;

#[cfg(any(
    feature = "snap",
    feature = "zstd",
    feature = "lz4",
    feature = "flate2-rust_backend",
    feature = "flate2-zlib-rs"
))]
fn external(e: impl std::error::Error + Send + Sync + 'static) -> ParquetError {
    ParquetError::external(Box::new(e))
}

#[cfg(not(all(
    feature = "snap",
    feature = "zstd",
    feature = "lz4",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
    feature = "brotli"
)))]
fn disabled(feature: &str) -> ParquetError {
    ParquetError::general_fmt(format_args!("Disabled feature at compile time: {feature}"))
}
