//! Low-level Apache Parquet encoding, compaction, dictionary, and statistics
//! kernels for `par1`.
//!
//! Pure Rust and SIMD kernels with no compression codec or C dependencies:
//!
//! - [`validity`]: validity bitmap run iteration and compatibility re-exports.
//! - [`compare`]: SIMD compare-to-bitmask and small-`IN` matching kernels.
//! - [`compact`]: branchless and SIMD compress-store compaction kernels.
//! - [`dispatch`]: zero-sized CPU capability witness tokens and
//!   [`dispatch_tiers!`] runtime dispatch.
//! - [`bitops`]: parallel bit extract/deposit dispatch, mask scatter/compact,
//!   and 64-byte flag packing.
//! - [`bitpack`]: LSB-first bit packing and unpacking of `u32` values.
//! - [`bloom`]: xxHash64 (seed 0) hashing for Parquet split block bloom filters.
//! - [`rle`]: Parquet RLE / bit-packing hybrid encoding and decoding
//!   ([`rle::HybridDecoder`]) for keys, levels, and booleans
//!   ([`rle::boolean`]).
//! - [`plain`]: PLAIN encoding for fixed-width values and byte arrays
//!   ([`plain::bytes`]), and PLAIN decoding ([`plain::decode`],
//!   [`plain::decode_bytes`]).
//! - [`stats`]: prefix-key accelerated min / max tracking for byte strings.
//! - [`dict`]: SIMD-accelerated dictionary interners for fixed-width and byte
//!   array values, and dictionary gather and decoding ([`dict::gather`]).
//! - [`spread`]: null spreading of dense values to the slots of an array.
//! - [`delta`]: `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, and
//!   `DELTA_BYTE_ARRAY` encoders and decoders
//!   ([`delta::DeltaBitPackDecoder`], [`delta::DeltaLengthDecoder`],
//!   [`delta::DeltaByteArrayDecoder`]).
//! - [`byte_stream_split`]: `BYTE_STREAM_SPLIT` encoder and decoder
//!   ([`byte_stream_split::ByteStreamSplitDecoder`]).
//! - [`levels`]: definition and repetition level encoding and row planning,
//!   level decoding to levels, validity and counts
//!   ([`levels::LevelDecoder`]), and the kernels that assemble nested
//!   columns from decoded levels ([`levels::nested`]).
//! - [`utf8`]: SIMD UTF-8 validation (with 4-byte masked `u32` spans) and
//!   two-byte anchor-pair / substring search helpers.
//! - [`byte_sink`]: invariant-preserving byte-array ([`byte_sink::OffsetSink`])
//!   and byte-view ([`byte_sink::ViewSink`]) accumulators, validated
//!   dictionaries, and `PLAIN` chunk framing.
//!
//! # Decoding contract
//!
//! The decoders ([`bitpack::unpack`], [`rle::HybridDecoder`],
//! [`rle::RleBoolDecoder`], [`levels::LevelDecoder`], [`levels::nested`],
//! [`plain::decode`], [`plain::decode_bytes`], [`dict::gather`],
//! [`delta::DeltaBitPackDecoder`], [`delta::DeltaLengthDecoder`],
//! [`delta::DeltaByteArrayDecoder`],
//! [`byte_stream_split::ByteStreamSplitDecoder`] and [`spread`]) read bytes
//! they did not write, and for any input bytes and any count argument:
//!
//! - they return an error, and never panic or abort, on any input; a
//!   reservation that the bytes present do not bound fails with an error
//!   instead of aborting;
//! - on an error every output buffer they were given is exactly as it was
//!   on entry, its length and contents; a decoder they advance, such as a
//!   [`rle::HybridDecoder`], is then at an unspecified position;
//! - a few bytes can stand for billions of values (an RLE run, a maximum level
//!   of 0, a run of bit width 0), so the caller bounds every count it asks for,
//!   and every validity it spreads, by its batch size.

#![deny(unsafe_code)]

pub mod bitops;
pub mod bitpack;
pub mod bloom;
mod buffers;
pub mod byte_sink;
pub mod byte_stream_split;
pub mod compact;
pub mod compare;
pub(crate) mod cpu;
pub mod delta;
pub mod dict;
pub mod dispatch;
mod gather_table;
pub mod levels;
pub mod plain;
mod prefetch;
pub mod rle;
mod simd;
pub mod spread;
pub mod stats;
#[cfg(test)]
pub(crate) mod test_sizes;
pub mod utf8;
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
