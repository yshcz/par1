//! The Thrift Compact Protocol, as Parquet uses it.
//!
//! [`StructEncoder`] appends the fields of one struct to a `Vec<u8>`;
//! [`Decoder`] decodes values from a byte slice and borrows binaries and
//! strings from it. Struct codecs are written by hand on top of both:
//! there is no generated code and no intermediate Thrift struct.
//!
//! Neither side allocates on its own (the encoder only grows the `Vec` it is
//! given), and nothing in the input can make the decoder panic or allocate:
//! every length and count is checked against the bytes that are left.
//!
//! # Wire format
//!
//! Every struct (and union, which is a struct with one field) is a sequence
//! of `(field header, value)` pairs terminated by a `0x00` stop byte:
//!
//! | Construct | Header byte | Following bytes | Meaning |
//! | --- | --- | --- | --- |
//! | Struct stop | `0000 \| 0000` | none | End of current struct |
//! | Short field header | `dddd \| tttt` | field value | `id = last + d` (`d = 1..=15`) |
//! | Long field header | `0000 \| tttt` | zigzag varint `id`, then value | Absolute `i16` field id (when delta not in `1..=15`) |
//! | Short list / set | `llll \| eeee` | `l` elements | `len = l` (`0..=14`), `elem = e` |
//! | Long list / set | `1111 \| eeee` | uvarint `len`, then `len` elements | `len >= 15`, `elem = e` |
//! | Empty legacy list | `0000 \| 0000` | none | `len = 0` (fastparquet quirk) |
//! | Varint non-final | `1xxx_xxxx` | next varint byte | 7 low data bits, continue |
//! | Varint final | `0xxx_xxxx` | none | 7 data bits, terminator |
//! | Varint 10th byte | `0000_000x` | none | bit 63 only (`> 1` overflows) |
//!
//! - **Booleans**: struct fields encode the value in the field type itself
//!   (`BooleanTrue` / `BooleanFalse`) with no payload byte; list elements are
//!   one byte (`1` for true, `2` or legacy `0` for false).
//! - **Numbers**: `i16`/`i32`/`i64` are zigzag-encoded unsigned LEB128
//!   varints; `byte` is 1 byte; `double` is 8-byte little-endian IEEE 754.
//! - **Binary / string**: unsigned varint byte length followed by raw bytes.
//!
//! Because field/list headers and varint continuation bits fully determine
//! struct boundaries without inspecting scalar or binary payloads,
//! [`crate::metadata::ColumnChunkSkipper`] can validate uniform `ColumnChunk`
//! byte lengths with a masked comparison `(bytes & mask) == pat`.
//!
//! Spec: <https://github.com/apache/thrift/blob/master/doc/specs/thrift-compact-protocol.md>
//!
//! # Example
//!
//! ```
//! use par1_format::thrift::{ElementType, FieldType, Decoder, StructEncoder};
//!
//! // struct RowGroup { 1: list<ColumnChunk> columns; 2: i64 total_byte_size }
//! // struct ColumnChunk { 2: i64 file_offset }
//! let mut out = Vec::new();
//! let mut w = StructEncoder::new(&mut out);
//! let mut columns = w.begin_list(1, ElementType::Struct, 2);
//! for offset in [4, 100] {
//!     let mut chunk = columns.begin_struct();
//!     chunk.i64(2, offset);
//!     chunk.end();
//! }
//! w.i64(2, 96);
//! w.end();
//!
//! let mut r = Decoder::new(&out);
//! let (mut last, mut offsets, mut size) = (0, Vec::new(), 0);
//! while let Some(f) = r.next_field(&mut last)? {
//!     match (f.id, f.ty) {
//!         (1, FieldType::List) => {
//!             for _ in 0..r.list_header()?.expect(ElementType::Struct)? {
//!                 let mut last = 0;
//!                 while let Some(f) = r.next_field(&mut last)? {
//!                     match (f.id, f.ty) {
//!                         (2, FieldType::I64) => offsets.push(r.i64()?),
//!                         _ => r.skip(f.ty)?,
//!                     }
//!                 }
//!             }
//!         }
//!         (2, FieldType::I64) => size = r.i64()?,
//!         _ => r.skip(f.ty)?,
//!     }
//! }
//! assert_eq!((offsets, size, r.remaining()), (vec![4, 100], 96, 0));
//! # Ok::<(), par1_format::thrift::ThriftError>(())
//! ```

use std::fmt;

use crate::errors::ParquetError;

mod decode;
mod encode;

#[cfg(test)]
pub(crate) mod diff;
#[cfg(test)]
mod tests;

pub use decode::{Decoder, FieldHeader, ListHeader, MAX_SKIP_DEPTH};
pub(crate) use decode::{Fields, require};
pub use encode::{ListEncoder, StructEncoder, encode_varint, encode_zigzag, varint_len};

/// The longest varint: a `u64` in groups of 7 bits.
pub const MAX_VARINT_LEN: usize = 10;
/// The longest zigzag varint of an `i32`.
pub const MAX_I32_LEN: usize = 5;

/// The type of a struct field, as the low nibble of its field header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FieldType {
    /// The end of a struct.
    Stop = 0,
    /// A `bool` field whose value is `true`; there is no payload.
    BooleanTrue = 1,
    /// A `bool` field whose value is `false`; there is no payload.
    BooleanFalse = 2,
    /// An `i8`, one byte.
    Byte = 3,
    /// An `i16`, zigzag varint.
    I16 = 4,
    /// An `i32`, zigzag varint.
    I32 = 5,
    /// An `i64`, zigzag varint.
    I64 = 6,
    /// An `f64`, 8 bytes little endian.
    Double = 7,
    /// A `binary` or `string`: varint length, then the bytes.
    Binary = 8,
    /// A `list`.
    List = 9,
    /// A `set`, encoded like a list.
    Set = 10,
    /// A `map`.
    Map = 11,
    /// A `struct` or `union`, terminated by a stop byte.
    Struct = 12,
    /// A `uuid`, 16 bytes.
    Uuid = 13,
}

impl FieldType {
    /// The field type of a type nibble, `None` for 14 and 15.
    #[inline]
    pub(crate) const fn from_nibble(n: u8) -> Option<Self> {
        Some(match n {
            0 => Self::Stop,
            1 => Self::BooleanTrue,
            2 => Self::BooleanFalse,
            3 => Self::Byte,
            4 => Self::I16,
            5 => Self::I32,
            6 => Self::I64,
            7 => Self::Double,
            8 => Self::Binary,
            9 => Self::List,
            10 => Self::Set,
            11 => Self::Map,
            12 => Self::Struct,
            13 => Self::Uuid,
            _ => return None,
        })
    }
}

/// The type of the elements of a list, set or map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ElementType {
    /// One byte per element: 1 is true, 2 (or 0 when reading) is false.
    /// Written as 1 or 2.
    Bool = 2,
    /// An `i8`.
    Byte = 3,
    /// An `i16`.
    I16 = 4,
    /// An `i32`.
    I32 = 5,
    /// An `i64`.
    I64 = 6,
    /// An `f64`.
    Double = 7,
    /// A `binary` or `string`.
    Binary = 8,
    /// A `list`.
    List = 9,
    /// A `set`.
    Set = 10,
    /// A `map`.
    Map = 11,
    /// A `struct` or `union`.
    Struct = 12,
    /// A `uuid`.
    Uuid = 13,
}

impl ElementType {
    /// The element type of a type nibble. Both 1 and 2 mean `bool`: the
    /// specification says 2, many writers emit 1.
    #[inline]
    pub(crate) const fn from_nibble(n: u8) -> Option<Self> {
        Some(match n {
            1 | 2 => Self::Bool,
            3 => Self::Byte,
            4 => Self::I16,
            5 => Self::I32,
            6 => Self::I64,
            7 => Self::Double,
            8 => Self::Binary,
            9 => Self::List,
            10 => Self::Set,
            11 => Self::Map,
            12 => Self::Struct,
            13 => Self::Uuid,
            _ => return None,
        })
    }

    /// The fewest bytes one element of this type takes on the wire.
    #[inline]
    pub(crate) const fn min_len(self) -> usize {
        match self {
            Self::Double => 8,
            Self::Uuid => 16,
            _ => 1,
        }
    }
}

/// An error returned when decoding Thrift Compact Protocol bytes.
///
/// Encoding ([`StructEncoder`] and [`ListEncoder`]) appends directly to a
/// `Vec<u8>` and is infallible, so this type covers decoding only. Values are
/// `Copy` with no heap data, deferring message formatting until conversion into
/// [`ParquetError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ThriftError {
    /// The input ended inside a value.
    Eof,
    /// A varint longer than 10 bytes, or above `u64::MAX`.
    VarintOverflow,
    /// An integer out of range of its type (`i16` or `i32`).
    IntOverflow,
    /// A field id past `i16::MAX`.
    FieldIdOverflow,
    /// A field type nibble that is not a Thrift type.
    InvalidFieldType(u8),
    /// An element type nibble that is not a Thrift type.
    InvalidElementType(u8),
    /// A `bool` list element that is not 0, 1 or 2.
    InvalidBool(u8),
    /// A `string` that is not UTF-8.
    InvalidUtf8,
    /// A list, set or map with more elements than the remaining input holds.
    ///
    /// Whether that is truncation or corruption depends on whether the input
    /// is whole, which only the struct decoder knows. A page header may be
    /// parsed from a prefix, so its reader reports this as
    /// [`ParquetErrorKind::EOF`](crate::errors::ParquetErrorKind::EOF) (more bytes may hold the elements); a footer or
    /// page index is always parsed whole, so its reader, like the `From`
    /// conversion here, reports it as [`ParquetErrorKind::General`](crate::errors::ParquetErrorKind::General). A `binary`
    /// longer than the input is [`ThriftError::Eof`] on both paths.
    TooManyElements,
    /// Values nested deeper than [`MAX_SKIP_DEPTH`].
    DepthLimit,
    /// A struct field with another type than its id has.
    UnexpectedFieldType {
        /// The field id.
        id: i16,
        /// The type on the wire.
        found: FieldType,
    },
    /// A non-empty list whose elements have another type than expected.
    UnexpectedElementType(ElementType),
    /// A required struct field that is missing, by name.
    MissingField(&'static str),
    /// A value the struct decoder rejects, with a static description.
    Invalid(&'static str),
}

/// A result with a [`ThriftError`].
pub type ThriftResult<T> = std::result::Result<T, ThriftError>;

impl fmt::Display for ThriftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Eof => f.write_str("Unexpected EOF in Thrift data"),
            Self::VarintOverflow => f.write_str("Thrift varint overflows 64 bits"),
            Self::IntOverflow => f.write_str("Thrift integer out of range"),
            Self::FieldIdOverflow => f.write_str("Thrift field id overflows i16"),
            Self::InvalidFieldType(t) => write!(f, "Invalid Thrift field type {t}"),
            Self::InvalidElementType(t) => write!(f, "Invalid Thrift element type {t}"),
            Self::InvalidBool(b) => write!(f, "Invalid Thrift bool {b}"),
            Self::InvalidUtf8 => f.write_str("Thrift string is not UTF-8"),
            Self::TooManyElements => {
                f.write_str("Thrift collection has more elements than the input holds")
            }
            Self::DepthLimit => write!(f, "Thrift values nested deeper than {MAX_SKIP_DEPTH}"),
            Self::UnexpectedFieldType { id, found } => {
                write!(f, "Unexpected Thrift type {found:?} of field {id}")
            }
            Self::UnexpectedElementType(t) => {
                write!(f, "Unexpected Thrift list element type {t:?}")
            }
            Self::MissingField(name) => write!(f, "Required Thrift field {name} is missing"),
            Self::Invalid(what) => write!(f, "Invalid Thrift value: {what}"),
        }
    }
}

impl std::error::Error for ThriftError {}

impl From<ThriftError> for ParquetError {
    #[cold]
    #[inline(never)]
    fn from(e: ThriftError) -> Self {
        match e {
            ThriftError::Eof => Self::eof(e.to_string()),
            _ => Self::general(e.to_string()),
        }
    }
}
