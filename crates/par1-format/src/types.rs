//! The enums and unions of the Parquet format: physical, converted and logical
//! types, encodings, compression codecs, repetitions, sort and column orders.
//!
//! The closed enums convert to and from their Thrift `i32` codes; the unions
//! ([`LogicalType`], [`TimeUnit`], [`ColumnOrder`]) carry only their data,
//! while their Thrift encoding lives in [`crate::metadata`].

use std::fmt;
use std::str::FromStr;

use crate::errors::{ParquetError, Result};

fn general(message: String) -> ParquetError {
    ParquetError::general(message)
}

/// Implements `Display` as the `Debug` text: the variant name, followed by
/// the data of a variant that has some.
macro_rules! display_as_debug {
    ($($name:ty),* $(,)?) => {$(
        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{self:?}")
            }
        }
    )*};
}

/// Defines a closed Thrift enum: the Rust enum with its codes as
/// discriminants, `Display` as the variant name, `TryFrom<i32>` (an error for
/// an unknown code), `From<Self> for i32` and `VARIANTS`.
///
/// The attributes after the variants go on the items that name every
/// variant, for an enum with a deprecated variant.
macro_rules! closed_enum {
    (
        $(#[$enum_attr:meta])*
        enum $name:ident {
            $($(#[$variant_attr:meta])* $variant:ident = $code:literal,)*
        }
        $(#[$use_attr:meta])*
    ) => {
        $(#[$enum_attr])*
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        #[repr(i32)]
        pub enum $name {
            $($(#[$variant_attr])* $variant = $code,)*
        }

        impl $name {
            /// Every variant, in the order of their codes.
            $(#[$use_attr])*
            pub const VARIANTS: &'static [Self] = &[$(Self::$variant),*];

            /// The variant with Thrift wire code `code`, or `None` if unknown.
            #[inline]
            $(#[$use_attr])*
            pub(crate) const fn from_code(code: i32) -> Option<Self> {
                match code {
                    $($code => Some(Self::$variant),)*
                    _ => None,
                }
            }
        }

        display_as_debug!($name);

        impl TryFrom<i32> for $name {
            type Error = ParquetError;

            fn try_from(code: i32) -> Result<Self> {
                Self::from_code(code).ok_or_else(|| {
                    general(format!(
                        concat!("Unexpected ", stringify!($name), " {}"),
                        code
                    ))
                })
            }
        }

        impl From<$name> for i32 {
            fn from(value: $name) -> i32 {
                value as i32
            }
        }
    };
}

closed_enum!(
    /// Physical types of Parquet.
    ///
    /// These are combined with the encodings to define the stored data; the
    /// converted and logical types describe how to interpret it.
    #[expect(non_camel_case_types, reason = "spec names of the Parquet format")]
    enum PhysicalType {
        /// 1-bit boolean.
        BOOLEAN = 0,
        /// 32-bit signed integer.
        INT32 = 1,
        /// 64-bit signed integer.
        INT64 = 2,
        /// 96-bit integer (deprecated; only written by legacy implementations).
        INT96 = 3,
        /// 32-bit IEEE 754 floating-point value.
        FLOAT = 4,
        /// 64-bit IEEE 754 floating-point value.
        DOUBLE = 5,
        /// Variable-length byte array.
        BYTE_ARRAY = 6,
        /// Fixed-length byte array whose width is given by the schema node.
        FIXED_LEN_BYTE_ARRAY = 7,
    }
);

closed_enum!(
    /// Repetition of a field of a schema (Thrift `FieldRepetitionType`).
    enum Repetition {
        /// The field is required: each row has exactly one value.
        REQUIRED = 0,
        /// The field is optional: each row has zero or one value.
        OPTIONAL = 1,
        /// The field is repeated: each row has zero or more values.
        REPEATED = 2,
    }
);

closed_enum!(
    /// Encodings of Parquet values and levels.
    ///
    /// Not every encoding is valid for every physical type.
    #[expect(non_camel_case_types, reason = "spec names of the Parquet format")]
    enum Encoding {
        /// The default encoding: values one after another, little-endian
        /// numbers, length-prefixed byte arrays, bit-packed booleans.
        PLAIN = 0,
        /// Deprecated dictionary encoding; the dictionary is PLAIN.
        PLAIN_DICTIONARY = 2,
        /// The RLE / bit-packing hybrid, for levels and booleans.
        RLE = 3,
        /// Deprecated bit-packed levels.
        #[deprecated(note = "deprecated by the Parquet format; use RLE instead")]
        BIT_PACKED = 4,
        /// Delta encoding of INT32 and INT64 values.
        DELTA_BINARY_PACKED = 5,
        /// Byte arrays as delta-encoded lengths followed by the bytes.
        DELTA_LENGTH_BYTE_ARRAY = 6,
        /// Incremental (prefix) encoding of byte arrays.
        DELTA_BYTE_ARRAY = 7,
        /// Dictionary indices with the RLE / bit-packing hybrid.
        RLE_DICTIONARY = 8,
        /// The bytes of fixed-width values split into one stream per byte.
        BYTE_STREAM_SPLIT = 9,
        /// Adaptive Lossless floating-Point encoding of FLOAT and DOUBLE.
        ALP = 10,
    }
    #[expect(deprecated, reason = "BIT_PACKED is a code of the format")]
);

impl FromStr for Encoding {
    type Err = ParquetError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "PLAIN" | "plain" => Ok(Self::PLAIN),
            "PLAIN_DICTIONARY" | "plain_dictionary" => Ok(Self::PLAIN_DICTIONARY),
            "RLE" | "rle" => Ok(Self::RLE),
            #[expect(deprecated, reason = "BIT_PACKED is a code of the format")]
            "BIT_PACKED" | "bit_packed" => Ok(Self::BIT_PACKED),
            "DELTA_BINARY_PACKED" | "delta_binary_packed" => Ok(Self::DELTA_BINARY_PACKED),
            "DELTA_LENGTH_BYTE_ARRAY" | "delta_length_byte_array" => {
                Ok(Self::DELTA_LENGTH_BYTE_ARRAY)
            }
            "DELTA_BYTE_ARRAY" | "delta_byte_array" => Ok(Self::DELTA_BYTE_ARRAY),
            "RLE_DICTIONARY" | "rle_dictionary" => Ok(Self::RLE_DICTIONARY),
            "BYTE_STREAM_SPLIT" | "byte_stream_split" => Ok(Self::BYTE_STREAM_SPLIT),
            "ALP" | "alp" => Ok(Self::ALP),
            _ => Err(general(format!("unknown encoding: {s}"))),
        }
    }
}

/// The set of [`Encoding`]s of a column chunk, as a bitmask with bit `code`
/// set for each encoding.
///
/// The Thrift `ColumnMetaData.encodings` list is written from and read into
/// this mask, in the order of the codes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct EncodingMask(i32);

impl EncodingMask {
    /// Bits that no encoding uses: bit 1 (the never used `GROUP_VAR_INT`) and
    /// every bit above the largest code, the last of [`Encoding::VARIANTS`].
    const DISALLOWED: u32 = {
        let max = Encoding::VARIANTS[Encoding::VARIANTS.len() - 1] as u32;
        !((1u32 << (max + 1)) - 1) | (1 << 1)
    };

    /// Creates a mask from its integer form, or an error when a bit that no
    /// encoding uses is set.
    pub fn try_new(val: i32) -> Result<Self> {
        if val as u32 & Self::DISALLOWED != 0 {
            return Err(general(format!(
                "Attempt to create invalid mask: 0x{val:x}"
            )));
        }
        Ok(Self(val))
    }

    /// Returns the integer form of this mask.
    pub fn as_i32(&self) -> i32 {
        self.0
    }

    /// Creates a mask holding each of `encodings`.
    pub fn new_from_encodings<'a>(encodings: impl Iterator<Item = &'a Encoding>) -> Self {
        let mut mask = Self(0);
        for &e in encodings {
            mask.insert(e);
        }
        mask
    }

    /// Adds `val` to this mask.
    #[inline]
    pub fn insert(&mut self, val: Encoding) {
        self.0 |= 1 << (val as i32);
    }

    /// Tests whether `val` is in this mask.
    #[inline]
    pub fn is_set(&self, val: Encoding) -> bool {
        self.0 & (1 << (val as i32)) != 0
    }

    /// Returns the encodings in this mask, in the order of their codes.
    pub fn encodings(&self) -> impl Iterator<Item = Encoding> + use<> {
        let mask = *self;
        Encoding::VARIANTS
            .iter()
            .copied()
            .filter(move |&e| mask.is_set(e))
    }
}

/// Defines a compression level type, valid in `$min..=$max`.
macro_rules! compression_level {
    ($(#[$attr:meta])* $name:ident($int:ty), $min:expr, $max:expr, $default:expr) => {
        $(#[$attr])*
        #[derive(Debug, Eq, PartialEq, Hash, Clone, Copy)]
        pub struct $name($int);

        impl $name {
            /// Creates a level, or an error when `level` is out of the valid
            /// range.
            pub fn try_new(level: $int) -> Result<Self> {
                if ($min..=$max).contains(&level) {
                    Ok(Self(level))
                } else {
                    Err(general(format!(
                        "valid compression range {}..={} exceeded.",
                        $min, $max
                    )))
                }
            }

            /// Returns the compression level.
            pub fn compression_level(&self) -> $int {
                self.0
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self($default)
            }
        }
    };
}

compression_level!(
    /// A gzip compression level, 0 (least) to 9 (most); the default is 6.
    GzipLevel(u32),
    0,
    9,
    6
);

compression_level!(
    /// A brotli compression level, 0 to 11; the default is 1.
    BrotliLevel(u32),
    0,
    11,
    1
);

compression_level!(
    /// A zstd compression level, -131072 to 22; the default is 1.
    ZstdLevel(i32),
    -131072,
    22,
    1
);

closed_enum!(
    /// Block compression codec of the Parquet wire format (Thrift
    /// `CompressionCodec`).
    ///
    /// Compression levels are not part of the wire format; see [`Compression`]
    /// for a codec paired with a writer compression level.
    #[expect(non_camel_case_types, reason = "spec names of the Parquet format")]
    enum CompressionCodec {
        /// No compression.
        UNCOMPRESSED = 0,
        /// Snappy.
        SNAPPY = 1,
        /// Gzip (RFC 1952).
        GZIP = 2,
        /// LZO.
        LZO = 3,
        /// Brotli (RFC 7932).
        BROTLI = 4,
        /// The deprecated Hadoop framing of LZ4.
        LZ4 = 5,
        /// Zstandard (RFC 8878).
        ZSTD = 6,
        /// LZ4 block format.
        LZ4_RAW = 7,
    }
);

/// Writer compression setting: a [`CompressionCodec`] paired with a level for
/// the codecs that take one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(non_camel_case_types, reason = "spec names of the Parquet format")]
pub enum Compression {
    /// No compression.
    UNCOMPRESSED,
    /// Snappy.
    SNAPPY,
    /// Gzip (RFC 1952).
    GZIP(GzipLevel),
    /// LZO.
    LZO,
    /// Brotli (RFC 7932).
    BROTLI(BrotliLevel),
    /// The deprecated Hadoop framing of LZ4.
    LZ4,
    /// Zstandard (RFC 8878).
    ZSTD(ZstdLevel),
    /// LZ4 block format.
    LZ4_RAW,
}

impl Compression {
    /// Returns the wire-format [`CompressionCodec`], dropping any level.
    #[inline]
    pub const fn codec(self) -> CompressionCodec {
        match self {
            Self::UNCOMPRESSED => CompressionCodec::UNCOMPRESSED,
            Self::SNAPPY => CompressionCodec::SNAPPY,
            Self::GZIP(_) => CompressionCodec::GZIP,
            Self::LZO => CompressionCodec::LZO,
            Self::BROTLI(_) => CompressionCodec::BROTLI,
            Self::LZ4 => CompressionCodec::LZ4,
            Self::ZSTD(_) => CompressionCodec::ZSTD,
            Self::LZ4_RAW => CompressionCodec::LZ4_RAW,
        }
    }
}

impl From<Compression> for CompressionCodec {
    #[inline]
    fn from(value: Compression) -> Self {
        value.codec()
    }
}

impl From<CompressionCodec> for Compression {
    #[inline]
    fn from(codec: CompressionCodec) -> Self {
        match codec {
            CompressionCodec::UNCOMPRESSED => Self::UNCOMPRESSED,
            CompressionCodec::SNAPPY => Self::SNAPPY,
            CompressionCodec::GZIP => Self::GZIP(GzipLevel::default()),
            CompressionCodec::LZO => Self::LZO,
            CompressionCodec::BROTLI => Self::BROTLI(BrotliLevel::default()),
            CompressionCodec::LZ4 => Self::LZ4,
            CompressionCodec::ZSTD => Self::ZSTD(ZstdLevel::default()),
            CompressionCodec::LZ4_RAW => Self::LZ4_RAW,
        }
    }
}

impl From<Compression> for i32 {
    fn from(value: Compression) -> i32 {
        value.codec().into()
    }
}

impl TryFrom<i32> for Compression {
    type Error = ParquetError;

    fn try_from(code: i32) -> Result<Self> {
        CompressionCodec::try_from(code).map(Self::from)
    }
}

display_as_debug!(Compression);

/// Splits `CODEC(level)` into the codec and the level.
fn split_compression_string(s: &str) -> Result<(&str, Option<i32>)> {
    let Some((codec, rest)) = s.split_once('(') else {
        return Ok((s, None));
    };
    let Some(digits) = rest.strip_suffix(')') else {
        return Err(general(format!("invalid compression level: {rest}")));
    };
    let level = digits
        .parse::<i32>()
        .map_err(|_| general(format!("invalid compression level: {rest}")))?;
    Ok((codec, Some(level)))
}

fn check_level_is_none(level: Option<i32>) -> Result<()> {
    match level {
        Some(_) => Err(general("compression level is not supported".to_string())),
        None => Ok(()),
    }
}

fn require_level(codec: &str, level: Option<i32>) -> Result<i32> {
    level.ok_or_else(|| general(format!("{codec} requires a compression level")))
}

fn unsigned_level(level: i32) -> Result<u32> {
    u32::try_from(level).map_err(|e| general(format!("Integer overflow: {e}")))
}

impl FromStr for Compression {
    type Err = ParquetError;

    fn from_str(s: &str) -> Result<Self> {
        let (codec, level) = split_compression_string(s)?;
        Ok(match codec {
            "UNCOMPRESSED" | "uncompressed" => {
                check_level_is_none(level)?;
                Self::UNCOMPRESSED
            }
            "SNAPPY" | "snappy" => {
                check_level_is_none(level)?;
                Self::SNAPPY
            }
            "GZIP" | "gzip" => {
                let level = unsigned_level(require_level(codec, level)?)?;
                Self::GZIP(GzipLevel::try_new(level)?)
            }
            "LZO" | "lzo" => {
                check_level_is_none(level)?;
                Self::LZO
            }
            "BROTLI" | "brotli" => {
                let level = unsigned_level(require_level(codec, level)?)?;
                Self::BROTLI(BrotliLevel::try_new(level)?)
            }
            "LZ4" | "lz4" => {
                check_level_is_none(level)?;
                Self::LZ4
            }
            "ZSTD" | "zstd" => Self::ZSTD(ZstdLevel::try_new(require_level(codec, level)?)?),
            "LZ4_RAW" | "lz4_raw" => {
                check_level_is_none(level)?;
                Self::LZ4_RAW
            }
            _ => return Err(general(format!("unsupported compression {codec}"))),
        })
    }
}

closed_enum!(
    /// Types of pages.
    #[expect(non_camel_case_types, reason = "spec names of the Parquet format")]
    enum PageType {
        /// Data Page v1.
        DATA_PAGE = 0,
        /// Index page (unused in the current Parquet format).
        INDEX_PAGE = 1,
        /// Dictionary page.
        DICTIONARY_PAGE = 2,
        /// Data Page v2.
        DATA_PAGE_V2 = 3,
    }
);

closed_enum!(
    /// Whether the page minima and maxima of a column index are ordered, and
    /// in which direction.
    enum BoundaryOrder {
        /// Page boundaries are not known to be ordered.
        UNORDERED = 0,
        /// Page minima and maxima are in ascending order.
        ASCENDING = 1,
        /// Page minima and maxima are in descending order.
        DESCENDING = 2,
    }
);

/// Converted types (the legacy annotations, superseded by [`LogicalType`]).
///
/// An absent annotation is represented as `Option<ConvertedType>::None`. A
/// code this crate does not know reads as [`ConvertedType::_Unknown`];
/// writers never produce it.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[expect(non_camel_case_types, reason = "spec names of the Parquet format")]
pub enum ConvertedType {
    /// UTF-8 encoded BYTE_ARRAY.
    UTF8,
    /// A map: a group with a repeated key/value group.
    MAP,
    /// The key/value group of a map.
    MAP_KEY_VALUE,
    /// A list: a group with a repeated element field.
    LIST,
    /// An enum stored as BYTE_ARRAY.
    ENUM,
    /// A decimal, with precision and scale in the schema element.
    DECIMAL,
    /// Days since the Unix epoch, as INT32.
    DATE,
    /// Milliseconds since midnight, as INT32.
    TIME_MILLIS,
    /// Microseconds since midnight, as INT64.
    TIME_MICROS,
    /// Milliseconds since the Unix epoch, as INT64.
    TIMESTAMP_MILLIS,
    /// Microseconds since the Unix epoch, as INT64.
    TIMESTAMP_MICROS,
    /// Unsigned 8-bit integer as INT32.
    UINT_8,
    /// Unsigned 16-bit integer as INT32.
    UINT_16,
    /// Unsigned 32-bit integer as INT32.
    UINT_32,
    /// Unsigned 64-bit integer as INT64.
    UINT_64,
    /// Signed 8-bit integer as INT32.
    INT_8,
    /// Signed 16-bit integer as INT32.
    INT_16,
    /// Signed 32-bit integer as INT32.
    INT_32,
    /// Signed 64-bit integer as INT64.
    INT_64,
    /// A JSON document in a UTF-8 column.
    JSON,
    /// A BSON document in a BYTE_ARRAY column.
    BSON,
    /// An interval as FIXED_LEN_BYTE_ARRAY(12): months, days, milliseconds.
    INTERVAL,
    /// A code this crate does not know, read from a file.
    _Unknown(i32),
}

impl ConvertedType {
    /// Every known variant (not [`ConvertedType::_Unknown`]), in the order of
    /// their codes.
    pub const VARIANTS: &'static [Self] = &[
        Self::UTF8,
        Self::MAP,
        Self::MAP_KEY_VALUE,
        Self::LIST,
        Self::ENUM,
        Self::DECIMAL,
        Self::DATE,
        Self::TIME_MILLIS,
        Self::TIME_MICROS,
        Self::TIMESTAMP_MILLIS,
        Self::TIMESTAMP_MICROS,
        Self::UINT_8,
        Self::UINT_16,
        Self::UINT_32,
        Self::UINT_64,
        Self::INT_8,
        Self::INT_16,
        Self::INT_32,
        Self::INT_64,
        Self::JSON,
        Self::BSON,
        Self::INTERVAL,
    ];
}

impl From<i32> for ConvertedType {
    /// Converts a Thrift code; an unknown code is [`ConvertedType::_Unknown`].
    fn from(code: i32) -> Self {
        match code {
            0 => Self::UTF8,
            1 => Self::MAP,
            2 => Self::MAP_KEY_VALUE,
            3 => Self::LIST,
            4 => Self::ENUM,
            5 => Self::DECIMAL,
            6 => Self::DATE,
            7 => Self::TIME_MILLIS,
            8 => Self::TIME_MICROS,
            9 => Self::TIMESTAMP_MILLIS,
            10 => Self::TIMESTAMP_MICROS,
            11 => Self::UINT_8,
            12 => Self::UINT_16,
            13 => Self::UINT_32,
            14 => Self::UINT_64,
            15 => Self::INT_8,
            16 => Self::INT_16,
            17 => Self::INT_32,
            18 => Self::INT_64,
            19 => Self::JSON,
            20 => Self::BSON,
            21 => Self::INTERVAL,
            other => Self::_Unknown(other),
        }
    }
}

impl From<ConvertedType> for i32 {
    /// The Thrift code.
    fn from(value: ConvertedType) -> i32 {
        match value {
            ConvertedType::UTF8 => 0,
            ConvertedType::MAP => 1,
            ConvertedType::MAP_KEY_VALUE => 2,
            ConvertedType::LIST => 3,
            ConvertedType::ENUM => 4,
            ConvertedType::DECIMAL => 5,
            ConvertedType::DATE => 6,
            ConvertedType::TIME_MILLIS => 7,
            ConvertedType::TIME_MICROS => 8,
            ConvertedType::TIMESTAMP_MILLIS => 9,
            ConvertedType::TIMESTAMP_MICROS => 10,
            ConvertedType::UINT_8 => 11,
            ConvertedType::UINT_16 => 12,
            ConvertedType::UINT_32 => 13,
            ConvertedType::UINT_64 => 14,
            ConvertedType::INT_8 => 15,
            ConvertedType::INT_16 => 16,
            ConvertedType::INT_32 => 17,
            ConvertedType::INT_64 => 18,
            ConvertedType::JSON => 19,
            ConvertedType::BSON => 20,
            ConvertedType::INTERVAL => 21,
            ConvertedType::_Unknown(code) => code,
        }
    }
}

display_as_debug!(ConvertedType);

/// The converted type written next to a logical type, for readers that only
/// know converted types; `None` when there is none.
///
/// An integer of a bit width other than 8, 16, 32 or 64 has none (the schema
/// builders reject it).
pub(crate) fn converted_type_of(logical_type: Option<&LogicalType>) -> Option<ConvertedType> {
    let logical_type = logical_type?;
    match logical_type {
        LogicalType::String => Some(ConvertedType::UTF8),
        LogicalType::Map => Some(ConvertedType::MAP),
        LogicalType::List => Some(ConvertedType::LIST),
        LogicalType::Enum => Some(ConvertedType::ENUM),
        LogicalType::Decimal(_) => Some(ConvertedType::DECIMAL),
        LogicalType::Date => Some(ConvertedType::DATE),
        LogicalType::Time(time) => match time.unit {
            TimeUnit::MILLIS => Some(ConvertedType::TIME_MILLIS),
            TimeUnit::MICROS => Some(ConvertedType::TIME_MICROS),
            TimeUnit::NANOS => None,
        },
        LogicalType::Timestamp(timestamp) => match timestamp.unit {
            TimeUnit::MILLIS => Some(ConvertedType::TIMESTAMP_MILLIS),
            TimeUnit::MICROS => Some(ConvertedType::TIMESTAMP_MICROS),
            TimeUnit::NANOS => None,
        },
        LogicalType::Integer(int) => match (int.bit_width, int.is_signed) {
            (8, true) => Some(ConvertedType::INT_8),
            (16, true) => Some(ConvertedType::INT_16),
            (32, true) => Some(ConvertedType::INT_32),
            (64, true) => Some(ConvertedType::INT_64),
            (8, false) => Some(ConvertedType::UINT_8),
            (16, false) => Some(ConvertedType::UINT_16),
            (32, false) => Some(ConvertedType::UINT_32),
            (64, false) => Some(ConvertedType::UINT_64),
            _ => None,
        },
        LogicalType::Json => Some(ConvertedType::JSON),
        LogicalType::Bson => Some(ConvertedType::BSON),
        LogicalType::Uuid
        | LogicalType::Float16
        | LogicalType::Variant(_)
        | LogicalType::Geometry(_)
        | LogicalType::Geography(_)
        | LogicalType::File
        | LogicalType::Unknown
        | LogicalType::_Unknown { .. } => None,
    }
}

/// Unit of the [`LogicalType::Time`] and [`LogicalType::Timestamp`] types.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TimeUnit {
    /// Milliseconds.
    MILLIS,
    /// Microseconds.
    MICROS,
    /// Nanoseconds.
    NANOS,
}

/// The parameters of [`LogicalType::Decimal`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DecimalType {
    /// The number of digits after the decimal point.
    pub scale: i32,
    /// The number of digits.
    pub precision: i32,
}

/// The parameters of [`LogicalType::Timestamp`] and [`LogicalType::Time`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct TimestampType {
    /// Whether the value is adjusted to UTC.
    pub is_adjusted_to_utc: bool,
    /// The unit of the value.
    pub unit: TimeUnit,
}

/// The parameters of [`LogicalType::Time`], the same as [`TimestampType`].
pub use TimestampType as TimeType;

/// The parameters of [`LogicalType::Integer`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct IntType {
    /// The number of bits: 8, 16, 32 or 64.
    pub bit_width: i8,
    /// Whether the integer is signed.
    pub is_signed: bool,
}

/// The parameters of [`LogicalType::Variant`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct VariantType {
    /// The version of the variant specification the value was written with.
    pub specification_version: Option<i8>,
}

/// The parameters of [`LogicalType::Geometry`].
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct GeometryType {
    /// A custom CRS; `OGC:CRS84` when unset.
    pub crs: Option<String>,
}

/// The parameters of [`LogicalType::Geography`].
///
/// The Parquet specification requires a geographic CRS (`[-180, 180] × [-90, 90]`).
/// `par1` treats `crs` as an opaque metadata string without a bundled CRS
/// registry (such as PROJ), so callers are responsible for supplying a valid
/// geographic CRS when constructing `GeographyType`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct GeographyType {
    /// A custom geographic CRS; `OGC:CRS84` when unset.
    pub crs: Option<String>,
    /// The edge interpolation; spherical when unset.
    pub algorithm: Option<EdgeInterpolationAlgorithm>,
}

/// Edge interpolation of [`LogicalType::Geography`]. A code this crate does
/// not know reads as [`EdgeInterpolationAlgorithm::_Unknown`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum EdgeInterpolationAlgorithm {
    /// Geodesics on a sphere.
    #[default]
    SPHERICAL,
    /// Vincenty's formulae.
    VINCENTY,
    /// Thomas (1970).
    THOMAS,
    /// Andoyer-Lambert (Thomas 1965).
    ANDOYER,
    /// Karney (2013).
    KARNEY,
    /// A code this crate does not know, read from a file.
    _Unknown(i32),
}

impl From<i32> for EdgeInterpolationAlgorithm {
    fn from(code: i32) -> Self {
        match code {
            0 => Self::SPHERICAL,
            1 => Self::VINCENTY,
            2 => Self::THOMAS,
            3 => Self::ANDOYER,
            4 => Self::KARNEY,
            other => Self::_Unknown(other),
        }
    }
}

impl From<EdgeInterpolationAlgorithm> for i32 {
    fn from(value: EdgeInterpolationAlgorithm) -> i32 {
        match value {
            EdgeInterpolationAlgorithm::SPHERICAL => 0,
            EdgeInterpolationAlgorithm::VINCENTY => 1,
            EdgeInterpolationAlgorithm::THOMAS => 2,
            EdgeInterpolationAlgorithm::ANDOYER => 3,
            EdgeInterpolationAlgorithm::KARNEY => 4,
            EdgeInterpolationAlgorithm::_Unknown(code) => code,
        }
    }
}

display_as_debug!(EdgeInterpolationAlgorithm);

/// Logical types (Thrift union `LogicalType`, format 2.4.0 and later).
///
/// A union member this crate does not know reads as
/// [`LogicalType::_Unknown`]; writers never produce it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LogicalType {
    /// A UTF-8 string.
    String,
    /// A map of key/value pairs.
    Map,
    /// A list.
    List,
    /// A value of a set of predefined strings.
    Enum,
    /// A decimal of a given scale and precision.
    Decimal(DecimalType),
    /// Days since the Unix epoch.
    Date,
    /// A time of day.
    Time(TimeType),
    /// An instant since the Unix epoch.
    Timestamp(TimestampType),
    /// An integer of a given bit width and signedness.
    Integer(IntType),
    /// Always null (the Thrift `UNKNOWN` member).
    Unknown,
    /// A JSON document.
    Json,
    /// A BSON document.
    Bson,
    /// A UUID as FIXED_LEN_BYTE_ARRAY(16).
    Uuid,
    /// A half-precision float as FIXED_LEN_BYTE_ARRAY(2).
    Float16,
    /// A Variant value.
    Variant(VariantType),
    /// A geospatial feature as WKB, with linear edges.
    Geometry(GeometryType),
    /// A geospatial feature as WKB, with an explicit edge interpolation.
    Geography(GeographyType),
    /// A reference to a range of bytes, stored inline or in another file.
    File,
    /// A union member this crate does not know, read from a file.
    _Unknown {
        /// The Thrift field id of the member.
        field_id: i16,
    },
}

impl LogicalType {
    /// Creates [`LogicalType::Integer`].
    pub fn integer(bit_width: i8, is_signed: bool) -> Self {
        Self::Integer(IntType {
            bit_width,
            is_signed,
        })
    }

    /// Creates [`LogicalType::Decimal`].
    pub fn decimal(scale: i32, precision: i32) -> Self {
        Self::Decimal(DecimalType { scale, precision })
    }

    /// Creates [`LogicalType::Time`].
    pub fn time(is_adjusted_to_utc: bool, unit: TimeUnit) -> Self {
        Self::Time(TimeType {
            is_adjusted_to_utc,
            unit,
        })
    }

    /// Creates [`LogicalType::Timestamp`].
    pub fn timestamp(is_adjusted_to_utc: bool, unit: TimeUnit) -> Self {
        Self::Timestamp(TimestampType {
            is_adjusted_to_utc,
            unit,
        })
    }

    /// Creates [`LogicalType::Variant`].
    pub fn variant(specification_version: Option<i8>) -> Self {
        Self::Variant(VariantType {
            specification_version,
        })
    }

    /// Creates [`LogicalType::Geometry`].
    pub fn geometry(crs: Option<String>) -> Self {
        Self::Geometry(GeometryType { crs })
    }

    /// Creates [`LogicalType::Geography`].
    pub fn geography(crs: Option<String>, algorithm: Option<EdgeInterpolationAlgorithm>) -> Self {
        Self::Geography(GeographyType { crs, algorithm })
    }
}

/// How the values of a column compare, for its statistics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(non_camel_case_types, reason = "spec names of the Parquet format")]
pub enum SortOrder {
    /// Signed comparison (of the value, or legacy signed byte-wise).
    SIGNED,
    /// Unsigned comparison (of the value, or byte-wise).
    UNSIGNED,
    /// No defined comparison.
    UNDEFINED,
    /// IEEE 754 total order.
    TOTAL_ORDER,
    /// The order of INT96 timestamps.
    INT96_TIMESTAMP,
}

impl SortOrder {
    /// Returns whether this is [`SortOrder::SIGNED`].
    pub fn is_signed(&self) -> bool {
        matches!(self, Self::SIGNED)
    }
}

display_as_debug!(SortOrder);

/// The column order of the footer (Thrift union `ColumnOrder`), with the
/// [`SortOrder`] it implies for the column's type.
///
/// An absent `column_orders` list in the footer is represented by `None`: the
/// format leaves the order of `min_value` and `max_value` undefined then (only
/// the deprecated `min` and `max` are always signed). A union member this
/// crate does not know reads as
/// [`ColumnOrder::_Unknown`] (statistics are ignored) and is never written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(non_camel_case_types, reason = "spec names of the Parquet format")]
pub enum ColumnOrder {
    /// The order of the logical type, or of the physical type when there is
    /// none (Thrift `TYPE_ORDER`).
    TYPE_DEFINED_ORDER(SortOrder),
    /// IEEE 754 total order, for floating point types.
    IEEE_754_TOTAL_ORDER,
    /// The order of INT96 timestamps.
    INT96_TIMESTAMP_ORDER,
    /// A member of the union this crate does not know, read from a file.
    _Unknown,
}

impl ColumnOrder {
    /// Returns the column order a writer records for a column of these types.
    pub fn column_order_for_type(
        logical_type: Option<&LogicalType>,
        converted_type: Option<ConvertedType>,
        physical_type: PhysicalType,
    ) -> Self {
        if logical_type == Some(&LogicalType::Float16)
            || matches!(physical_type, PhysicalType::FLOAT | PhysicalType::DOUBLE)
        {
            Self::IEEE_754_TOTAL_ORDER
        } else if physical_type == PhysicalType::INT96 {
            Self::INT96_TIMESTAMP_ORDER
        } else {
            Self::TYPE_DEFINED_ORDER(Self::sort_order_for_type(
                logical_type,
                converted_type,
                physical_type,
                true,
            ))
        }
    }

    /// Returns the sort order of a column of these types. `is_type_defined`
    /// tells whether the column order is [`ColumnOrder::TYPE_DEFINED_ORDER`].
    pub fn sort_order_for_type(
        logical_type: Option<&LogicalType>,
        converted_type: Option<ConvertedType>,
        physical_type: PhysicalType,
        is_type_defined: bool,
    ) -> SortOrder {
        let Some(logical_type) = logical_type else {
            return converted_sort_order(converted_type, physical_type, is_type_defined);
        };
        match logical_type {
            LogicalType::String | LogicalType::Enum | LogicalType::Json | LogicalType::Bson => {
                SortOrder::UNSIGNED
            }
            LogicalType::Integer(int) => {
                if int.is_signed {
                    SortOrder::SIGNED
                } else {
                    SortOrder::UNSIGNED
                }
            }
            LogicalType::Decimal(_)
            | LogicalType::Date
            | LogicalType::Time(_)
            | LogicalType::Timestamp(_) => SortOrder::SIGNED,
            LogicalType::Uuid => SortOrder::UNSIGNED,
            LogicalType::Float16 => {
                if is_type_defined {
                    SortOrder::SIGNED
                } else {
                    SortOrder::TOTAL_ORDER
                }
            }
            LogicalType::Map
            | LogicalType::List
            | LogicalType::Unknown
            | LogicalType::Variant(_)
            | LogicalType::Geometry(_)
            | LogicalType::Geography(_)
            | LogicalType::File
            | LogicalType::_Unknown { .. } => SortOrder::UNDEFINED,
        }
    }

    /// Returns the sort order this column order implies.
    pub fn sort_order(&self) -> SortOrder {
        match *self {
            Self::TYPE_DEFINED_ORDER(order) => order,
            Self::IEEE_754_TOTAL_ORDER => SortOrder::TOTAL_ORDER,
            Self::INT96_TIMESTAMP_ORDER => SortOrder::INT96_TIMESTAMP,
            Self::_Unknown => SortOrder::UNDEFINED,
        }
    }
}

display_as_debug!(ColumnOrder);

/// The sort order of a column without a logical type.
fn converted_sort_order(
    converted_type: Option<ConvertedType>,
    physical_type: PhysicalType,
    is_type_defined: bool,
) -> SortOrder {
    match converted_type {
        Some(
            ConvertedType::UTF8 | ConvertedType::JSON | ConvertedType::BSON | ConvertedType::ENUM,
        ) => SortOrder::UNSIGNED,
        Some(
            ConvertedType::INT_8
            | ConvertedType::INT_16
            | ConvertedType::INT_32
            | ConvertedType::INT_64
            | ConvertedType::DECIMAL
            | ConvertedType::DATE
            | ConvertedType::TIME_MILLIS
            | ConvertedType::TIME_MICROS
            | ConvertedType::TIMESTAMP_MILLIS
            | ConvertedType::TIMESTAMP_MICROS,
        ) => SortOrder::SIGNED,
        Some(
            ConvertedType::UINT_8
            | ConvertedType::UINT_16
            | ConvertedType::UINT_32
            | ConvertedType::UINT_64,
        ) => SortOrder::UNSIGNED,
        Some(
            ConvertedType::INTERVAL
            | ConvertedType::LIST
            | ConvertedType::MAP
            | ConvertedType::MAP_KEY_VALUE
            | ConvertedType::_Unknown(_),
        ) => SortOrder::UNDEFINED,
        None => physical_sort_order(physical_type, is_type_defined),
    }
}

/// The sort order of a column without a logical or converted type.
fn physical_sort_order(physical_type: PhysicalType, is_type_defined: bool) -> SortOrder {
    match physical_type {
        PhysicalType::BOOLEAN | PhysicalType::BYTE_ARRAY | PhysicalType::FIXED_LEN_BYTE_ARRAY => {
            SortOrder::UNSIGNED
        }
        PhysicalType::INT32 | PhysicalType::INT64 => SortOrder::SIGNED,
        PhysicalType::INT96 => {
            if is_type_defined {
                SortOrder::UNDEFINED
            } else {
                SortOrder::INT96_TIMESTAMP
            }
        }
        PhysicalType::FLOAT | PhysicalType::DOUBLE => {
            if is_type_defined {
                SortOrder::SIGNED
            } else {
                SortOrder::TOTAL_ORDER
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{
        converted_from_parquet, logical_from_parquet, parquet_logical_types, physical_from_parquet,
    };
    use parquet::basic as pq;

    /// Asserts that a closed enum agrees with its `parquet` counterpart on
    /// codes and text.
    macro_rules! assert_closed_enum {
        ($native:ty, $reference:ty) => {{
            assert_eq!(<$native>::VARIANTS.len(), <$reference>::VARIANTS.len());
            for (&n, &o) in <$native>::VARIANTS.iter().zip(<$reference>::VARIANTS) {
                assert_eq!(n as i32, o as i32);
                assert_eq!(i32::from(n), o as i32);
                assert_eq!(n.to_string(), o.to_string());
                assert_eq!(format!("{n:?}"), format!("{o:?}"));
                assert_eq!(<$native>::try_from(o as i32).unwrap(), n);
            }
            for code in -3..64 {
                let known = <$reference>::VARIANTS.iter().any(|&o| o as i32 == code);
                assert_eq!(<$native>::try_from(code).is_ok(), known, "code {code}");
            }
        }};
    }

    #[test]
    fn closed_enums_agree_with_parquet() {
        assert_closed_enum!(PhysicalType, pq::Type);
        assert_closed_enum!(Repetition, pq::Repetition);
        assert_closed_enum!(Encoding, pq::Encoding);
        assert_closed_enum!(CompressionCodec, pq::CompressionCodec);
        assert_closed_enum!(PageType, pq::PageType);
        assert_closed_enum!(BoundaryOrder, pq::BoundaryOrder);
        assert_eq!(
            PhysicalType::try_from(8).unwrap_err().to_string(),
            "Parquet error: Unexpected PhysicalType 8"
        );
    }

    /// Asserts that `FromStr` gives the same result as `parquet` for each of
    /// `inputs`, comparing the text of values and errors.
    macro_rules! assert_parse {
        ($native:ty, $reference:ty, $inputs:expr) => {{
            for s in $inputs {
                let n = s.parse::<$native>().map(|v| v.to_string());
                let o = s.parse::<$reference>().map(|v| v.to_string());
                match (n, o) {
                    (Ok(n), Ok(o)) => assert_eq!(n, o, "{s}"),
                    (Err(n), Err(o)) => assert_eq!(n.to_string(), o.to_string(), "{s}"),
                    (n, o) => panic!("{s}: {n:?} vs {o:?}"),
                }
            }
        }};
    }

    fn names_and_lowercase(names: impl Iterator<Item = String>) -> Vec<String> {
        let mut v: Vec<String> = names.flat_map(|n| [n.to_lowercase(), n]).collect();
        v.extend(["", "BINARY", "binary", "foo", "NONE", "Plain"].map(String::from));
        v
    }

    #[test]
    fn from_str_agrees_with_parquet() {
        assert_parse!(
            Encoding,
            pq::Encoding,
            names_and_lowercase(Encoding::VARIANTS.iter().map(Encoding::to_string))
        );

        let compressions = [
            "UNCOMPRESSED",
            "uncompressed",
            "UNCOMPRESSED(1)",
            "SNAPPY",
            "snappy",
            "SNAPPY(1)",
            "GZIP",
            "GZIP(0)",
            "gzip(6)",
            "GZIP(9)",
            "GZIP(10)",
            "GZIP(-1)",
            "GZIP(x)",
            "LZO",
            "lzo(3)",
            "BROTLI(0)",
            "brotli(11)",
            "BROTLI(12)",
            "BROTLI",
            "LZ4",
            "lz4",
            "ZSTD",
            "ZSTD(1)",
            "zstd(22)",
            "ZSTD(23)",
            "ZSTD(-131072)",
            "ZSTD(-131073)",
            "ZSTD(3",
            "LZ4_RAW",
            "lz4_raw",
            "LZ4_RAW(2)",
            "zstd(2)(3)",
            "foo",
            "foo(1)",
            "",
        ];
        assert_parse!(Compression, pq::Compression, compressions);
        // Unclosed / mismatched delimiter is strictly rejected.
        assert!("ZSTD(3]".parse::<Compression>().is_err());
    }

    #[test]
    fn converted_type_agrees_with_parquet() {
        let pq_real: Vec<_> = pq::ConvertedType::VARIANTS
            .iter()
            .copied()
            .filter(|&c| c != pq::ConvertedType::NONE)
            .collect();
        assert_eq!(ConvertedType::VARIANTS.len(), pq_real.len());
        for (&n, &o) in ConvertedType::VARIANTS.iter().zip(&pq_real) {
            assert_eq!(i32::from(n), o as i32);
            assert_eq!(ConvertedType::from(o as i32), n);
            assert_eq!(n.to_string(), o.to_string());
        }
        assert_eq!(ConvertedType::from(-1), ConvertedType::_Unknown(-1));
        assert_eq!(ConvertedType::from(22), ConvertedType::_Unknown(22));
        assert_eq!(i32::from(ConvertedType::_Unknown(-7)), -7);
    }

    #[test]
    fn edge_interpolation_agrees_with_parquet() {
        let reference = [
            pq::EdgeInterpolationAlgorithm::SPHERICAL,
            pq::EdgeInterpolationAlgorithm::VINCENTY,
            pq::EdgeInterpolationAlgorithm::THOMAS,
            pq::EdgeInterpolationAlgorithm::ANDOYER,
            pq::EdgeInterpolationAlgorithm::KARNEY,
        ];
        for (code, o) in reference.iter().enumerate() {
            let n = EdgeInterpolationAlgorithm::from(code as i32);
            assert_eq!(n.to_string(), o.to_string());
            assert_eq!(i32::from(n), code as i32);
        }
        assert_eq!(
            EdgeInterpolationAlgorithm::from(5),
            EdgeInterpolationAlgorithm::_Unknown(5)
        );
        assert_eq!(
            EdgeInterpolationAlgorithm::default(),
            EdgeInterpolationAlgorithm::SPHERICAL
        );
    }

    /// Asserts that a compression level type agrees with its `parquet`
    /// counterpart on the default and on each of `levels`.
    macro_rules! assert_level {
        ($native:ty, $reference:ty, $levels:expr) => {
            assert_eq!(
                <$native>::default().compression_level(),
                <$reference>::default().compression_level()
            );
            for level in $levels {
                match (<$native>::try_new(level), <$reference>::try_new(level)) {
                    (Ok(n), Ok(o)) => assert_eq!(n.compression_level(), o.compression_level()),
                    (Err(n), Err(o)) => assert_eq!(n.to_string(), o.to_string()),
                    (n, o) => panic!("{level}: {n:?} vs {o:?}"),
                }
            }
        };
    }

    #[test]
    fn compression_agrees_with_parquet() {
        assert_level!(GzipLevel, pq::GzipLevel, 0..20);
        assert_level!(BrotliLevel, pq::BrotliLevel, 0..20);
        assert_level!(
            ZstdLevel,
            pq::ZstdLevel,
            (-131_080..-131_060).chain(-30..30)
        );
        for &codec in pq::CompressionCodec::VARIANTS {
            let o = pq::Compression::from(codec);
            let n = Compression::try_from(codec as i32).unwrap();
            assert_eq!(n.to_string(), o.to_string());
            assert_eq!(i32::from(n), pq::CompressionCodec::from(o) as i32);
        }
        assert!(Compression::try_from(8).is_err());
        assert!(Compression::try_from(-1).is_err());
        assert_eq!(
            Compression::ZSTD(ZstdLevel::try_new(3).unwrap()).to_string(),
            pq::Compression::ZSTD(pq::ZstdLevel::try_new(3).unwrap()).to_string()
        );
    }

    #[test]
    fn encoding_mask_agrees_with_parquet() {
        let mut values: Vec<i32> = (0..32).map(|b| 1i32 << b).collect();
        values.extend([0, -1, 0x7ff, 0x7fd, 0x1, 0x109, 0x10d, 0x400, 0x800, 0x3fd]);
        for v in values {
            let n = EncodingMask::try_new(v);
            let o = pq::EncodingMask::try_new(v);
            assert_eq!(n.is_ok(), o.is_ok(), "{v:#x}");
            let (Ok(n), Ok(o)) = (n, o) else { continue };
            assert_eq!(n.as_i32(), o.as_i32());
            let n_list: Vec<i32> = n.encodings().map(|e| e as i32).collect();
            let o_list: Vec<i32> = o.encodings().map(|e| e as i32).collect();
            assert_eq!(n_list, o_list);
            for (&ne, &oe) in Encoding::VARIANTS.iter().zip(pq::Encoding::VARIANTS) {
                assert_eq!(n.is_set(ne), o.is_set(oe));
            }
        }
        let mut mask = EncodingMask::new_from_encodings(
            [Encoding::PLAIN, Encoding::RLE, Encoding::RLE].iter(),
        );
        assert_eq!(mask.as_i32(), 0b1001);
        mask.insert(Encoding::RLE_DICTIONARY);
        assert_eq!(
            mask.encodings().collect::<Vec<_>>(),
            [Encoding::PLAIN, Encoding::RLE, Encoding::RLE_DICTIONARY]
        );
    }

    #[test]
    fn converted_type_of_logical_type_agrees_with_parquet() {
        assert_eq!(converted_type_of(None), None);
        for o in parquet_logical_types() {
            let n = logical_from_parquet(&o);
            assert_eq!(
                converted_type_of(Some(&n)),
                converted_from_parquet(pq::ConvertedType::from(Some(o.clone()))),
                "{o:?}"
            );
        }
        assert_eq!(
            converted_type_of(Some(&LogicalType::integer(7, true))),
            None
        );
    }

    #[test]
    #[expect(
        deprecated,
        reason = "the reference's sort_order_for_type is deprecated"
    )]
    fn sort_and_column_orders_agree_with_parquet() {
        let mut logical: Vec<Option<pq::LogicalType>> =
            parquet_logical_types().into_iter().map(Some).collect();
        logical.push(None);
        let mut checked = 0;
        for o_logical in &logical {
            let n_logical = o_logical.as_ref().map(logical_from_parquet);
            for &o_converted in pq::ConvertedType::VARIANTS {
                let n_converted = converted_from_parquet(o_converted);
                for &o_physical in pq::Type::VARIANTS {
                    let n_physical = physical_from_parquet(o_physical);
                    let n = ColumnOrder::column_order_for_type(
                        n_logical.as_ref(),
                        n_converted,
                        n_physical,
                    );
                    let o = pq::ColumnOrder::column_order_for_type(
                        o_logical.as_ref(),
                        o_converted,
                        o_physical,
                    );
                    assert_eq!(n.to_string(), o.to_string());
                    assert_eq!(n.sort_order().to_string(), o.sort_order().to_string());
                    for defined in [false, true] {
                        let n = ColumnOrder::sort_order_for_type(
                            n_logical.as_ref(),
                            n_converted,
                            n_physical,
                            defined,
                        );
                        let o = pq::ColumnOrder::sort_order_for_type(
                            o_logical.as_ref(),
                            o_converted,
                            o_physical,
                            defined,
                        );
                        assert_eq!(n.to_string(), o.to_string());
                        assert_eq!(n.is_signed(), o.is_signed());
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, logical.len() * 23 * 8);
        assert_eq!(
            ColumnOrder::sort_order_for_type(
                None,
                Some(ConvertedType::_Unknown(30)),
                PhysicalType::INT32,
                true
            ),
            SortOrder::UNDEFINED
        );
    }

    #[test]
    fn column_order_variants_agree_with_parquet() {
        let sort_orders = [
            (SortOrder::SIGNED, pq::SortOrder::SIGNED),
            (SortOrder::UNSIGNED, pq::SortOrder::UNSIGNED),
            (SortOrder::UNDEFINED, pq::SortOrder::UNDEFINED),
            (SortOrder::TOTAL_ORDER, pq::SortOrder::TOTAL_ORDER),
            (SortOrder::INT96_TIMESTAMP, pq::SortOrder::INT96_TIMESTAMP),
        ];
        for (n, o) in sort_orders {
            assert_eq!(n.to_string(), o.to_string());
            assert_eq!(n.is_signed(), o.is_signed());
            let n = ColumnOrder::TYPE_DEFINED_ORDER(n);
            let o = pq::ColumnOrder::TYPE_DEFINED_ORDER(o);
            assert_eq!(n.to_string(), o.to_string());
            assert_eq!(n.sort_order().to_string(), o.sort_order().to_string());
        }
        let orders = [
            (
                ColumnOrder::IEEE_754_TOTAL_ORDER,
                pq::ColumnOrder::IEEE_754_TOTAL_ORDER,
            ),
            (
                ColumnOrder::INT96_TIMESTAMP_ORDER,
                pq::ColumnOrder::INT96_TIMESTAMP_ORDER,
            ),
        ];
        for (n, o) in orders {
            assert_eq!(n.to_string(), o.to_string());
            assert_eq!(n.sort_order().to_string(), o.sort_order().to_string());
        }
        assert_eq!(ColumnOrder::_Unknown.sort_order(), SortOrder::UNDEFINED);
    }
}
