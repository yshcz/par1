//! Low-level Apache Parquet encoding, compaction, dictionary, and statistics
//! kernels for `par1`.
//!
//! Pure Rust and SIMD kernels with no compression codec or C dependencies:
//!
//! - [`validity`]: validity bitmap run iteration and branchless compaction.
//! - [`bitpack`]: LSB-first bit packing of `u32` values.
//! - [`rle`]: Parquet RLE / bit-packing hybrid encoding for keys, levels, and
//!   booleans ([`rle::boolean`]).
//! - [`plain`]: PLAIN encoding for fixed-width values and byte arrays
//!   ([`plain::bytes`]).
//! - [`stats`]: prefix-key accelerated min / max tracking for byte strings.
//! - [`dict`]: SIMD-accelerated dictionary interners for fixed-width and byte
//!   array values.
//! - [`delta`]: `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, and
//!   `DELTA_BYTE_ARRAY` encoders.
//! - [`byte_stream_split`]: `BYTE_STREAM_SPLIT` encoder.
//! - [`levels`]: definition and repetition level encoding and row planning.

pub mod bitpack;
pub mod byte_stream_split;
pub mod delta;
pub mod dict;
pub mod levels;
pub mod plain;
pub mod rle;
pub mod stats;
pub mod validity;

#[inline]
pub(crate) fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zigzag_values() {
        assert_eq!(zigzag(0), 0);
        assert_eq!(zigzag(-1), 1);
        assert_eq!(zigzag(1), 2);
        assert_eq!(zigzag(i64::MIN), u64::MAX);
    }
}
