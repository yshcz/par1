//! Delta encodings: `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, and
//! `DELTA_BYTE_ARRAY`.

pub mod binary_packed;
pub mod byte_array;
pub mod length;

pub use binary_packed::{DeltaBitPackEncoder, DeltaInt, DeltaLayout};
pub use byte_array::DeltaByteArrayEncoder;
pub use length::DeltaLengthEncoder;
