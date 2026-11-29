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

use par1_format::errors::ParquetError;

pub mod buffer;
mod compress;
mod decompress;

pub use buffer::SegmentBuf;
pub use compress::Compressor;
pub use decompress::Decompressor;

/// The largest page body, compressed or not, that a page header can describe.
pub const MAX_PAGE_LEN: usize = i32::MAX as usize;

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
