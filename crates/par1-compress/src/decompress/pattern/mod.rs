//! Shared overlapping pattern expansion helpers for LZ77 decompressors
//! (`SNAPPY` `1..64` via `pattern64`, `LZ4_RAW` `1..16` via `pattern32`).

mod kernels;
mod tables;

#[cfg(feature = "lz4")]
pub(super) use kernels::pattern32;
#[cfg(feature = "snap")]
pub(super) use kernels::pattern64;
#[cfg(feature = "lz4")]
pub(super) use tables::PATTERN_PERIOD_32;
