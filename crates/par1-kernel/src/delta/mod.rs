//! Parquet delta encodings and decoders.
//!
//! Covers all three Parquet delta formats, each split into an encoder, an
//! owned page decoder, and a lifetime-free `*State` / `Bound*` cursor pair
//! (`DeltaBitPackState` / `BoundDeltaBitPack`, `DeltaLengthState` /
//! `BoundDeltaLength`, and `DeltaByteArrayState` / `BoundDeltaByteArray`):
//!
//! - **`DELTA_BINARY_PACKED`** ([`binary_packed`] / [`decode`]): block/miniblock
//!   bit-packed deltas for `INT32` and `INT64`, decoded with partial-tail AVX2
//!   bit unpacking and single-pass unrolled prefix sums.
//! - **`DELTA_LENGTH_BYTE_ARRAY`** ([`length`] / [`decode_bytes`]): byte arrays
//!   whose lengths are stored as a `DELTA_BINARY_PACKED` prefix followed by
//!   concatenated value bytes.
//! - **`DELTA_BYTE_ARRAY`** ([`byte_array`] / [`decode_bytes`]): incremental
//!   prefix-compressed byte arrays storing shared prefix lengths and suffixes as
//!   two delta streams.

pub mod binary_packed;
pub mod byte_array;
pub mod decode;
pub mod decode_bytes;
#[cfg(test)]
mod fixtures;
pub mod length;

pub use binary_packed::{DeltaBitPackEncoder, DeltaInt, DeltaLayout};
pub use byte_array::DeltaByteArrayEncoder;
pub use decode::{BoundDeltaBitPack, DeltaBitPackDecoder, DeltaBitPackState, DeltaValue};
pub use decode_bytes::{
    BoundDeltaByteArray, BoundDeltaLength, DeltaByteArrayDecoder, DeltaByteArrayState,
    DeltaLengthDecoder, DeltaLengthState,
};
pub use length::DeltaLengthEncoder;
