//! Delta encodings: `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, and
//! `DELTA_BYTE_ARRAY`.

pub mod binary_packed;
pub mod byte_array;
pub mod decode;
pub mod decode_bytes;
#[cfg(test)]
mod fixtures;
pub mod length;

pub use binary_packed::{DeltaBitPackEncoder, DeltaInt, DeltaLayout};
pub use byte_array::DeltaByteArrayEncoder;
pub use decode::{DeltaBitPackDecoder, DeltaValue};
pub use decode_bytes::{DeltaByteArrayDecoder, DeltaLengthDecoder};
pub use length::DeltaLengthEncoder;
