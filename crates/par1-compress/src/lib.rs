//! Page compression ([`Compressor`]), page decompression ([`Decompressor`]),
//! and reusable byte buffers ([`SegmentBuf`]) for Parquet pages.
//!
//! Each codec is gated behind its Cargo feature (`snap`, `zstd`, `lz4`,
//! `flate2-zlib-rs`, `flate2-rust_backend`, `brotli`). See [`Compressor`] and
//! [`Decompressor`] for per-codec allocation, zero-fill, and untrusted-input
//! behavior.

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
