//! Low-level Apache Parquet encoding, compaction, dictionary, and statistics
//! kernels for `par1`.
//!
//! Pure Rust and SIMD kernels with no compression codec or C dependencies:
//!
//! - [`validity`]: validity bitmap run iteration and branchless compaction.
//! - [`bitpack`]: LSB-first bit packing and unpacking of `u32` values.
//! - [`rle`]: Parquet RLE / bit-packing hybrid encoding and decoding
//!   ([`rle::HybridDecoder`]) for keys, levels, and booleans
//!   ([`rle::boolean`]).
//! - [`plain`]: PLAIN encoding for fixed-width values and byte arrays
//!   ([`plain::bytes`]), and PLAIN decoding ([`plain::decode`],
//!   [`plain::decode_bytes`]).
//! - [`stats`]: prefix-key accelerated min / max tracking for byte strings.
//! - [`dict`]: SIMD-accelerated dictionary interners for fixed-width and byte
//!   array values, and dictionary gather ([`dict::gather`]).
//! - [`spread`]: null spreading of dense values to the slots of an array.
//! - [`delta`]: `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, and
//!   `DELTA_BYTE_ARRAY` encoders.
//! - [`byte_stream_split`]: `BYTE_STREAM_SPLIT` encoder.
//! - [`levels`]: definition and repetition level encoding and row planning,
//!   and level decoding to levels, validity and counts
//!   ([`levels::LevelDecoder`]).

pub mod bitpack;
pub mod byte_stream_split;
pub mod delta;
pub mod dict;
pub mod levels;
pub mod plain;
pub mod rle;
pub mod spread;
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
