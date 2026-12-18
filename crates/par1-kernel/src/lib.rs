//! Low-level Apache Parquet encoding, compaction, dictionary, and statistics
//! kernels for `par1`.
//!
//! Pure Rust and SIMD kernels with no compression codec or C dependencies.
//!
//! # Foundations and dispatch
//!
//! - [`dispatch`]: zero-sized CPU capability witness tokens and
//!   [`dispatch_tiers!`] runtime dispatch.
//! - [`bitops`]: word-level `pext` / `pdep` dispatch, mask scatter and
//!   compact, and 64-byte flag packing.
//! - [`compact`]: branchless and SIMD compress-store compaction kernels for
//!   slices selected by packed bitmasks.
//! - [`compare`]: SIMD compare-to-bitmask and small-`IN` matching kernels.
//! - [`spread`]: null spreading from dense page values into slotted column
//!   buffers.
//! - [`stats`]: dispatched slice min/max folding ([`stats::fold_min_max`]) and
//!   prefix-key accelerated min/max tracking for byte strings.
//! - [`bloom`]: xxHash64 (seed 0) hashing for Parquet split block bloom
//!   filters.
//! - [`validity`]: thin convenience re-export facade forwarding to
//!   [`par1_ir::bit`], [`par1_ir::mask`], [`compact`], and [`bitops`].
//!
//! # Encodings and codecs
//!
//! - [`bitpack`]: LSB-first bit packing and unpacking of `u32` values.
//! - [`rle`]: Parquet RLE / bit-packing hybrid encoding and decoding
//!   ([`rle::HybridDecoder`]) for keys, levels, and booleans
//!   ([`rle::boolean`], [`rle::RleBoolDecoder`]).
//! - [`plain`]: PLAIN encoding for fixed-width values and byte arrays
//!   ([`plain::bytes`]), and PLAIN decoding ([`plain::decode`],
//!   [`plain::decode_bytes`]).
//! - [`delta`]: `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, and
//!   `DELTA_BYTE_ARRAY` encoders and decoders
//!   ([`delta::DeltaBitPackDecoder`], [`delta::DeltaLengthDecoder`],
//!   [`delta::DeltaByteArrayDecoder`]).
//! - [`byte_stream_split`]: `BYTE_STREAM_SPLIT` encoder and decoder
//!   ([`byte_stream_split::ByteStreamSplitDecoder`]).
//! - [`dict`]: write-side dictionary interners ([`dict::fixed`],
//!   [`dict::wide`], [`dict::bytes`], [`dict::hash`]) alongside read-side
//!   value gather ([`dict::gather`]), typed key extraction ([`dict::keys`]),
//!   and direct key-stream predicate filtering ([`dict::filter`]).
//!
//! # Levels and nested assembly
//!
//! - [`levels`]: definition and repetition level encoding and row planning,
//!   level decoding ([`levels::LevelDecoder`]), 64-level comparison masks
//!   ([`levels::mask`]), and nested column assembly kernels
//!   ([`levels::nested`]).
//!
//! # Byte sinks and UTF-8
//!
//! - [`byte_sink`]: invariant-preserving byte-array ([`byte_sink::OffsetSink`])
//!   and byte-view ([`byte_sink::ViewSink`]) accumulators, validated
//!   dictionaries, and `PLAIN` chunk framing.
//! - [`utf8`]: SIMD UTF-8 validation (including 4-byte masked `u32` length
//!   spans) and two-byte anchor-pair / substring search helpers.
//!
//! # `*Decoder` vs `*State` / `Bound*`
//!
//! Streaming decoders come in two shapes:
//!
//! - `*Decoder<'a>` types (such as [`rle::HybridDecoder`],
//!   [`levels::LevelDecoder`], [`delta::DeltaBitPackDecoder`], and
//!   [`byte_stream_split::ByteStreamSplitDecoder`]) borrow the page slice
//!   directly for straightforward standalone use.
//! - Lifetime-free `*State` types (such as [`rle::HybridState`],
//!   [`levels::LevelState`], [`delta::DeltaBitPackState`], and
//!   [`byte_stream_split::ByteStreamSplitState`]) store only offsets and
//!   cursor registers so callers owning an `IrBuf<u8>` or reusable page buffer
//!   can keep decoder state without self-referential lifetimes. Binding a
//!   `*State` to a borrowed `&'a [u8]` yields a `Bound*<'a>` cursor (such as
//!   [`rle::BoundHybrid`], [`levels::BoundLevel`],
//!   [`delta::BoundDeltaBitPack`], and
//!   [`byte_stream_split::BoundByteStreamSplit`]) that writes cursor progress
//!   back on drop.
//!
//! # Decoding contract
//!
//! The decoders and accumulators ([`bitpack::unpack`], [`rle::HybridDecoder`],
//! [`rle::RleBoolDecoder`], [`levels::LevelDecoder`], [`levels::nested`],
//! [`plain::decode`], [`plain::decode_bytes`], [`dict::gather`],
//! [`dict::keys`], [`dict::filter`], [`delta::DeltaBitPackDecoder`],
//! [`delta::DeltaLengthDecoder`], [`delta::DeltaByteArrayDecoder`],
//! [`byte_stream_split::ByteStreamSplitDecoder`], [`byte_sink`], [`spread`],
//! and their `*State` / `Bound*` counterparts) read untrusted page bytes, and
//! for any input bytes and any count argument:
//!
//! - they return an error, and never panic or abort, on any input; a
//!   reservation that the bytes present do not bound fails with an error
//!   instead of aborting;
//! - on an error every output buffer or sink they were given is left at its
//!   entry length and contents; a decoder or `*State` cursor they advance,
//!   such as a [`rle::HybridDecoder`] or [`rle::BoundHybrid`], is then at an
//!   unspecified position;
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
