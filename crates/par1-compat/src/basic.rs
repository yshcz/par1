//! The enums and unions of `par1_format::types` and `parquet::basic`.
//!
//! Every conversion is total except where one side has a value the other
//! lacks: a [`ConvertedType::_Unknown`] code (which `parquet` cannot hold)
//! and, in principle, a compression level outside the other crate's range
//! (the ranges are the same in `parquet` 60.2.0).

use par1_format::errors::{ParquetError, Result};
use par1_format::types::{
    BoundaryOrder, BrotliLevel, ColumnOrder, Compression, CompressionCodec, ConvertedType,
    EdgeInterpolationAlgorithm, Encoding, EncodingMask, GzipLevel, LogicalType, PageType,
    PhysicalType, Repetition, SortOrder, TimeUnit, ZstdLevel,
};
use parquet::basic as pq;

use crate::errors::error_from_parquet;

/// Converts a physical type to `parquet`'s.
pub fn physical_type_to_parquet(t: PhysicalType) -> pq::Type {
    match t {
        PhysicalType::BOOLEAN => pq::Type::BOOLEAN,
        PhysicalType::INT32 => pq::Type::INT32,
        PhysicalType::INT64 => pq::Type::INT64,
        PhysicalType::INT96 => pq::Type::INT96,
        PhysicalType::FLOAT => pq::Type::FLOAT,
        PhysicalType::DOUBLE => pq::Type::DOUBLE,
        PhysicalType::BYTE_ARRAY => pq::Type::BYTE_ARRAY,
        PhysicalType::FIXED_LEN_BYTE_ARRAY => pq::Type::FIXED_LEN_BYTE_ARRAY,
    }
}

/// Converts a physical type from `parquet`'s.
pub fn physical_type_from_parquet(t: pq::Type) -> PhysicalType {
    match t {
        pq::Type::BOOLEAN => PhysicalType::BOOLEAN,
        pq::Type::INT32 => PhysicalType::INT32,
        pq::Type::INT64 => PhysicalType::INT64,
        pq::Type::INT96 => PhysicalType::INT96,
        pq::Type::FLOAT => PhysicalType::FLOAT,
        pq::Type::DOUBLE => PhysicalType::DOUBLE,
        pq::Type::BYTE_ARRAY => PhysicalType::BYTE_ARRAY,
        pq::Type::FIXED_LEN_BYTE_ARRAY => PhysicalType::FIXED_LEN_BYTE_ARRAY,
    }
}

/// Converts a repetition to `parquet`'s.
pub fn repetition_to_parquet(r: Repetition) -> pq::Repetition {
    match r {
        Repetition::REQUIRED => pq::Repetition::REQUIRED,
        Repetition::OPTIONAL => pq::Repetition::OPTIONAL,
        Repetition::REPEATED => pq::Repetition::REPEATED,
    }
}

/// Converts a repetition from `parquet`'s.
pub fn repetition_from_parquet(r: pq::Repetition) -> Repetition {
    match r {
        pq::Repetition::REQUIRED => Repetition::REQUIRED,
        pq::Repetition::OPTIONAL => Repetition::OPTIONAL,
        pq::Repetition::REPEATED => Repetition::REPEATED,
    }
}

/// Converts an encoding to `parquet`'s.
pub fn encoding_to_parquet(e: Encoding) -> pq::Encoding {
    #[expect(deprecated, reason = "BIT_PACKED is a code of the format")]
    match e {
        Encoding::PLAIN => pq::Encoding::PLAIN,
        Encoding::PLAIN_DICTIONARY => pq::Encoding::PLAIN_DICTIONARY,
        Encoding::RLE => pq::Encoding::RLE,
        Encoding::BIT_PACKED => pq::Encoding::BIT_PACKED,
        Encoding::DELTA_BINARY_PACKED => pq::Encoding::DELTA_BINARY_PACKED,
        Encoding::DELTA_LENGTH_BYTE_ARRAY => pq::Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY => pq::Encoding::DELTA_BYTE_ARRAY,
        Encoding::RLE_DICTIONARY => pq::Encoding::RLE_DICTIONARY,
        Encoding::BYTE_STREAM_SPLIT => pq::Encoding::BYTE_STREAM_SPLIT,
        Encoding::ALP => pq::Encoding::ALP,
    }
}

/// Converts an encoding from `parquet`'s.
pub fn encoding_from_parquet(e: pq::Encoding) -> Encoding {
    #[expect(deprecated, reason = "BIT_PACKED is a code of the format")]
    match e {
        pq::Encoding::PLAIN => Encoding::PLAIN,
        pq::Encoding::PLAIN_DICTIONARY => Encoding::PLAIN_DICTIONARY,
        pq::Encoding::RLE => Encoding::RLE,
        pq::Encoding::BIT_PACKED => Encoding::BIT_PACKED,
        pq::Encoding::DELTA_BINARY_PACKED => Encoding::DELTA_BINARY_PACKED,
        pq::Encoding::DELTA_LENGTH_BYTE_ARRAY => Encoding::DELTA_LENGTH_BYTE_ARRAY,
        pq::Encoding::DELTA_BYTE_ARRAY => Encoding::DELTA_BYTE_ARRAY,
        pq::Encoding::RLE_DICTIONARY => Encoding::RLE_DICTIONARY,
        pq::Encoding::BYTE_STREAM_SPLIT => Encoding::BYTE_STREAM_SPLIT,
        pq::Encoding::ALP => Encoding::ALP,
    }
}

/// Converts a set of encodings to `parquet`'s.
pub fn encoding_mask_to_parquet(mask: EncodingMask) -> pq::EncodingMask {
    let mut out = pq::EncodingMask::default();
    for e in mask.encodings() {
        out.insert(encoding_to_parquet(e));
    }
    out
}

/// Converts a set of encodings from `parquet`'s.
pub fn encoding_mask_from_parquet(mask: pq::EncodingMask) -> EncodingMask {
    let mut out = EncodingMask::default();
    for e in mask.encodings() {
        out.insert(encoding_from_parquet(e));
    }
    out
}

/// Converts a codec and its level to `parquet`'s. Fails only for a level
/// outside `parquet`'s range.
pub fn compression_to_parquet(c: Compression) -> Result<pq::Compression> {
    Ok(match c {
        Compression::UNCOMPRESSED => pq::Compression::UNCOMPRESSED,
        Compression::SNAPPY => pq::Compression::SNAPPY,
        Compression::GZIP(l) => pq::Compression::GZIP(
            pq::GzipLevel::try_new(l.compression_level()).map_err(error_from_parquet)?,
        ),
        Compression::LZO => pq::Compression::LZO,
        Compression::BROTLI(l) => pq::Compression::BROTLI(
            pq::BrotliLevel::try_new(l.compression_level()).map_err(error_from_parquet)?,
        ),
        Compression::LZ4 => pq::Compression::LZ4,
        Compression::ZSTD(l) => pq::Compression::ZSTD(
            pq::ZstdLevel::try_new(l.compression_level()).map_err(error_from_parquet)?,
        ),
        Compression::LZ4_RAW => pq::Compression::LZ4_RAW,
    })
}

/// Converts a codec and its level from `parquet`'s. Fails only for a level
/// outside the native range.
pub fn compression_from_parquet(c: pq::Compression) -> Result<Compression> {
    Ok(match c {
        pq::Compression::UNCOMPRESSED => Compression::UNCOMPRESSED,
        pq::Compression::SNAPPY => Compression::SNAPPY,
        pq::Compression::GZIP(l) => Compression::GZIP(GzipLevel::try_new(l.compression_level())?),
        pq::Compression::LZO => Compression::LZO,
        pq::Compression::BROTLI(l) => {
            Compression::BROTLI(BrotliLevel::try_new(l.compression_level())?)
        }
        pq::Compression::LZ4 => Compression::LZ4,
        pq::Compression::ZSTD(l) => Compression::ZSTD(ZstdLevel::try_new(l.compression_level())?),
        pq::Compression::LZ4_RAW => Compression::LZ4_RAW,
    })
}

/// Converts a wire-format compression codec to `parquet`'s `Compression`
/// (with default level for codecs that take one).
pub fn compression_codec_to_parquet(c: CompressionCodec) -> pq::Compression {
    match c {
        CompressionCodec::UNCOMPRESSED => pq::Compression::UNCOMPRESSED,
        CompressionCodec::SNAPPY => pq::Compression::SNAPPY,
        CompressionCodec::GZIP => pq::Compression::GZIP(Default::default()),
        CompressionCodec::LZO => pq::Compression::LZO,
        CompressionCodec::BROTLI => pq::Compression::BROTLI(Default::default()),
        CompressionCodec::LZ4 => pq::Compression::LZ4,
        CompressionCodec::ZSTD => pq::Compression::ZSTD(Default::default()),
        CompressionCodec::LZ4_RAW => pq::Compression::LZ4_RAW,
    }
}

/// Converts `parquet`'s `Compression` to a wire-format [`CompressionCodec`],
/// dropping any writer level.
pub fn compression_codec_from_parquet(c: pq::Compression) -> CompressionCodec {
    match c {
        pq::Compression::UNCOMPRESSED => CompressionCodec::UNCOMPRESSED,
        pq::Compression::SNAPPY => CompressionCodec::SNAPPY,
        pq::Compression::GZIP(_) => CompressionCodec::GZIP,
        pq::Compression::LZO => CompressionCodec::LZO,
        pq::Compression::BROTLI(_) => CompressionCodec::BROTLI,
        pq::Compression::LZ4 => CompressionCodec::LZ4,
        pq::Compression::ZSTD(_) => CompressionCodec::ZSTD,
        pq::Compression::LZ4_RAW => CompressionCodec::LZ4_RAW,
    }
}

/// Converts a converted type to `parquet`'s (`None` maps to `NONE`). Fails for
/// [`ConvertedType::_Unknown`], a code that `parquet` cannot hold.
pub fn converted_type_to_parquet(t: Option<ConvertedType>) -> Result<pq::ConvertedType> {
    Ok(match t {
        None => pq::ConvertedType::NONE,
        Some(ConvertedType::UTF8) => pq::ConvertedType::UTF8,
        Some(ConvertedType::MAP) => pq::ConvertedType::MAP,
        Some(ConvertedType::MAP_KEY_VALUE) => pq::ConvertedType::MAP_KEY_VALUE,
        Some(ConvertedType::LIST) => pq::ConvertedType::LIST,
        Some(ConvertedType::ENUM) => pq::ConvertedType::ENUM,
        Some(ConvertedType::DECIMAL) => pq::ConvertedType::DECIMAL,
        Some(ConvertedType::DATE) => pq::ConvertedType::DATE,
        Some(ConvertedType::TIME_MILLIS) => pq::ConvertedType::TIME_MILLIS,
        Some(ConvertedType::TIME_MICROS) => pq::ConvertedType::TIME_MICROS,
        Some(ConvertedType::TIMESTAMP_MILLIS) => pq::ConvertedType::TIMESTAMP_MILLIS,
        Some(ConvertedType::TIMESTAMP_MICROS) => pq::ConvertedType::TIMESTAMP_MICROS,
        Some(ConvertedType::UINT_8) => pq::ConvertedType::UINT_8,
        Some(ConvertedType::UINT_16) => pq::ConvertedType::UINT_16,
        Some(ConvertedType::UINT_32) => pq::ConvertedType::UINT_32,
        Some(ConvertedType::UINT_64) => pq::ConvertedType::UINT_64,
        Some(ConvertedType::INT_8) => pq::ConvertedType::INT_8,
        Some(ConvertedType::INT_16) => pq::ConvertedType::INT_16,
        Some(ConvertedType::INT_32) => pq::ConvertedType::INT_32,
        Some(ConvertedType::INT_64) => pq::ConvertedType::INT_64,
        Some(ConvertedType::JSON) => pq::ConvertedType::JSON,
        Some(ConvertedType::BSON) => pq::ConvertedType::BSON,
        Some(ConvertedType::INTERVAL) => pq::ConvertedType::INTERVAL,
        Some(ConvertedType::_Unknown(code)) => {
            return Err(ParquetError::general_fmt(format_args!(
                "Unexpected ConvertedType {code}: parquet cannot represent it"
            )));
        }
    })
}

/// Converts a converted type from `parquet`'s (`NONE` maps to `None`).
pub fn converted_type_from_parquet(t: pq::ConvertedType) -> Option<ConvertedType> {
    Some(match t {
        pq::ConvertedType::NONE => return None,
        pq::ConvertedType::UTF8 => ConvertedType::UTF8,
        pq::ConvertedType::MAP => ConvertedType::MAP,
        pq::ConvertedType::MAP_KEY_VALUE => ConvertedType::MAP_KEY_VALUE,
        pq::ConvertedType::LIST => ConvertedType::LIST,
        pq::ConvertedType::ENUM => ConvertedType::ENUM,
        pq::ConvertedType::DECIMAL => ConvertedType::DECIMAL,
        pq::ConvertedType::DATE => ConvertedType::DATE,
        pq::ConvertedType::TIME_MILLIS => ConvertedType::TIME_MILLIS,
        pq::ConvertedType::TIME_MICROS => ConvertedType::TIME_MICROS,
        pq::ConvertedType::TIMESTAMP_MILLIS => ConvertedType::TIMESTAMP_MILLIS,
        pq::ConvertedType::TIMESTAMP_MICROS => ConvertedType::TIMESTAMP_MICROS,
        pq::ConvertedType::UINT_8 => ConvertedType::UINT_8,
        pq::ConvertedType::UINT_16 => ConvertedType::UINT_16,
        pq::ConvertedType::UINT_32 => ConvertedType::UINT_32,
        pq::ConvertedType::UINT_64 => ConvertedType::UINT_64,
        pq::ConvertedType::INT_8 => ConvertedType::INT_8,
        pq::ConvertedType::INT_16 => ConvertedType::INT_16,
        pq::ConvertedType::INT_32 => ConvertedType::INT_32,
        pq::ConvertedType::INT_64 => ConvertedType::INT_64,
        pq::ConvertedType::JSON => ConvertedType::JSON,
        pq::ConvertedType::BSON => ConvertedType::BSON,
        pq::ConvertedType::INTERVAL => ConvertedType::INTERVAL,
    })
}

/// Converts a time unit to `parquet`'s.
pub fn time_unit_to_parquet(u: TimeUnit) -> pq::TimeUnit {
    match u {
        TimeUnit::MILLIS => pq::TimeUnit::MILLIS,
        TimeUnit::MICROS => pq::TimeUnit::MICROS,
        TimeUnit::NANOS => pq::TimeUnit::NANOS,
    }
}

/// Converts a time unit from `parquet`'s.
pub fn time_unit_from_parquet(u: pq::TimeUnit) -> TimeUnit {
    match u {
        pq::TimeUnit::MILLIS => TimeUnit::MILLIS,
        pq::TimeUnit::MICROS => TimeUnit::MICROS,
        pq::TimeUnit::NANOS => TimeUnit::NANOS,
    }
}

/// Converts an edge interpolation algorithm to `parquet`'s.
pub fn edge_interpolation_algorithm_to_parquet(
    a: EdgeInterpolationAlgorithm,
) -> pq::EdgeInterpolationAlgorithm {
    match a {
        EdgeInterpolationAlgorithm::SPHERICAL => pq::EdgeInterpolationAlgorithm::SPHERICAL,
        EdgeInterpolationAlgorithm::VINCENTY => pq::EdgeInterpolationAlgorithm::VINCENTY,
        EdgeInterpolationAlgorithm::THOMAS => pq::EdgeInterpolationAlgorithm::THOMAS,
        EdgeInterpolationAlgorithm::ANDOYER => pq::EdgeInterpolationAlgorithm::ANDOYER,
        EdgeInterpolationAlgorithm::KARNEY => pq::EdgeInterpolationAlgorithm::KARNEY,
        EdgeInterpolationAlgorithm::_Unknown(code) => {
            pq::EdgeInterpolationAlgorithm::_Unknown(code)
        }
    }
}

/// Converts an edge interpolation algorithm from `parquet`'s.
pub fn edge_interpolation_algorithm_from_parquet(
    a: pq::EdgeInterpolationAlgorithm,
) -> EdgeInterpolationAlgorithm {
    match a {
        pq::EdgeInterpolationAlgorithm::SPHERICAL => EdgeInterpolationAlgorithm::SPHERICAL,
        pq::EdgeInterpolationAlgorithm::VINCENTY => EdgeInterpolationAlgorithm::VINCENTY,
        pq::EdgeInterpolationAlgorithm::THOMAS => EdgeInterpolationAlgorithm::THOMAS,
        pq::EdgeInterpolationAlgorithm::ANDOYER => EdgeInterpolationAlgorithm::ANDOYER,
        pq::EdgeInterpolationAlgorithm::KARNEY => EdgeInterpolationAlgorithm::KARNEY,
        pq::EdgeInterpolationAlgorithm::_Unknown(code) => {
            EdgeInterpolationAlgorithm::_Unknown(code)
        }
    }
}

/// Converts a logical type to `parquet`'s, unknown union members included.
pub fn logical_type_to_parquet(t: &LogicalType) -> pq::LogicalType {
    match t {
        LogicalType::String => pq::LogicalType::String,
        LogicalType::Map => pq::LogicalType::Map,
        LogicalType::List => pq::LogicalType::List,
        LogicalType::Enum => pq::LogicalType::Enum,
        LogicalType::Decimal(d) => pq::LogicalType::decimal(d.scale, d.precision),
        LogicalType::Date => pq::LogicalType::Date,
        LogicalType::Time(t) => {
            pq::LogicalType::time(t.is_adjusted_to_utc, time_unit_to_parquet(t.unit))
        }
        LogicalType::Timestamp(t) => {
            pq::LogicalType::timestamp(t.is_adjusted_to_utc, time_unit_to_parquet(t.unit))
        }
        LogicalType::Integer(i) => pq::LogicalType::integer(i.bit_width, i.is_signed),
        LogicalType::Unknown => pq::LogicalType::Unknown,
        LogicalType::Json => pq::LogicalType::Json,
        LogicalType::Bson => pq::LogicalType::Bson,
        LogicalType::Uuid => pq::LogicalType::Uuid,
        LogicalType::Float16 => pq::LogicalType::Float16,
        LogicalType::Variant(v) => pq::LogicalType::variant(v.specification_version),
        LogicalType::Geometry(g) => pq::LogicalType::geometry(g.crs.clone()),
        LogicalType::Geography(g) => pq::LogicalType::geography(
            g.crs.clone(),
            g.algorithm.map(edge_interpolation_algorithm_to_parquet),
        ),
        LogicalType::File => pq::LogicalType::File,
        LogicalType::_Unknown { field_id } => pq::LogicalType::_Unknown {
            field_id: *field_id,
        },
    }
}

/// Converts a logical type from `parquet`'s, unknown union members included.
pub fn logical_type_from_parquet(t: &pq::LogicalType) -> LogicalType {
    match t {
        pq::LogicalType::String => LogicalType::String,
        pq::LogicalType::Map => LogicalType::Map,
        pq::LogicalType::List => LogicalType::List,
        pq::LogicalType::Enum => LogicalType::Enum,
        pq::LogicalType::Decimal(d) => LogicalType::decimal(d.scale, d.precision),
        pq::LogicalType::Date => LogicalType::Date,
        pq::LogicalType::Time(t) => {
            LogicalType::time(t.is_adjusted_to_u_t_c, time_unit_from_parquet(t.unit))
        }
        pq::LogicalType::Timestamp(t) => {
            LogicalType::timestamp(t.is_adjusted_to_u_t_c, time_unit_from_parquet(t.unit))
        }
        pq::LogicalType::Integer(i) => LogicalType::integer(i.bit_width, i.is_signed),
        pq::LogicalType::Unknown => LogicalType::Unknown,
        pq::LogicalType::Json => LogicalType::Json,
        pq::LogicalType::Bson => LogicalType::Bson,
        pq::LogicalType::Uuid => LogicalType::Uuid,
        pq::LogicalType::Float16 => LogicalType::Float16,
        pq::LogicalType::Variant(v) => LogicalType::variant(v.specification_version),
        pq::LogicalType::Geometry(g) => LogicalType::geometry(g.crs.clone()),
        pq::LogicalType::Geography(g) => LogicalType::geography(
            g.crs.clone(),
            g.algorithm.map(edge_interpolation_algorithm_from_parquet),
        ),
        pq::LogicalType::File => LogicalType::File,
        pq::LogicalType::_Unknown { field_id } => LogicalType::_Unknown {
            field_id: *field_id,
        },
    }
}

/// Converts a sort order to `parquet`'s.
pub fn sort_order_to_parquet(o: SortOrder) -> pq::SortOrder {
    match o {
        SortOrder::SIGNED => pq::SortOrder::SIGNED,
        SortOrder::UNSIGNED => pq::SortOrder::UNSIGNED,
        SortOrder::UNDEFINED => pq::SortOrder::UNDEFINED,
        SortOrder::TOTAL_ORDER => pq::SortOrder::TOTAL_ORDER,
        SortOrder::INT96_TIMESTAMP => pq::SortOrder::INT96_TIMESTAMP,
    }
}

/// Converts a sort order from `parquet`'s.
pub fn sort_order_from_parquet(o: pq::SortOrder) -> SortOrder {
    match o {
        pq::SortOrder::SIGNED => SortOrder::SIGNED,
        pq::SortOrder::UNSIGNED => SortOrder::UNSIGNED,
        pq::SortOrder::UNDEFINED => SortOrder::UNDEFINED,
        pq::SortOrder::TOTAL_ORDER => SortOrder::TOTAL_ORDER,
        pq::SortOrder::INT96_TIMESTAMP => SortOrder::INT96_TIMESTAMP,
    }
}

/// Converts a column order to `parquet`'s (`None` maps to `UNDEFINED`).
pub fn column_order_to_parquet(o: Option<ColumnOrder>) -> pq::ColumnOrder {
    match o {
        Some(ColumnOrder::TYPE_DEFINED_ORDER(s)) => {
            pq::ColumnOrder::TYPE_DEFINED_ORDER(sort_order_to_parquet(s))
        }
        Some(ColumnOrder::IEEE_754_TOTAL_ORDER) => pq::ColumnOrder::IEEE_754_TOTAL_ORDER,
        Some(ColumnOrder::INT96_TIMESTAMP_ORDER) => pq::ColumnOrder::INT96_TIMESTAMP_ORDER,
        Some(ColumnOrder::_Unknown) => pq::ColumnOrder::UNKNOWN,
        None => pq::ColumnOrder::UNDEFINED,
    }
}

/// Converts a column order from `parquet`'s (`UNDEFINED` maps to `None`).
pub fn column_order_from_parquet(o: pq::ColumnOrder) -> Option<ColumnOrder> {
    Some(match o {
        pq::ColumnOrder::TYPE_DEFINED_ORDER(s) => {
            ColumnOrder::TYPE_DEFINED_ORDER(sort_order_from_parquet(s))
        }
        pq::ColumnOrder::IEEE_754_TOTAL_ORDER => ColumnOrder::IEEE_754_TOTAL_ORDER,
        pq::ColumnOrder::INT96_TIMESTAMP_ORDER => ColumnOrder::INT96_TIMESTAMP_ORDER,
        pq::ColumnOrder::UNKNOWN => ColumnOrder::_Unknown,
        pq::ColumnOrder::UNDEFINED => return None,
    })
}

/// Converts a boundary order to `parquet`'s.
pub fn boundary_order_to_parquet(o: BoundaryOrder) -> pq::BoundaryOrder {
    match o {
        BoundaryOrder::UNORDERED => pq::BoundaryOrder::UNORDERED,
        BoundaryOrder::ASCENDING => pq::BoundaryOrder::ASCENDING,
        BoundaryOrder::DESCENDING => pq::BoundaryOrder::DESCENDING,
    }
}

/// Converts a boundary order from `parquet`'s.
pub fn boundary_order_from_parquet(o: pq::BoundaryOrder) -> BoundaryOrder {
    match o {
        pq::BoundaryOrder::UNORDERED => BoundaryOrder::UNORDERED,
        pq::BoundaryOrder::ASCENDING => BoundaryOrder::ASCENDING,
        pq::BoundaryOrder::DESCENDING => BoundaryOrder::DESCENDING,
    }
}

/// Converts a page type to `parquet`'s.
pub fn page_type_to_parquet(t: PageType) -> pq::PageType {
    match t {
        PageType::DATA_PAGE => pq::PageType::DATA_PAGE,
        PageType::INDEX_PAGE => pq::PageType::INDEX_PAGE,
        PageType::DICTIONARY_PAGE => pq::PageType::DICTIONARY_PAGE,
        PageType::DATA_PAGE_V2 => pq::PageType::DATA_PAGE_V2,
    }
}

/// Converts a page type from `parquet`'s.
pub fn page_type_from_parquet(t: pq::PageType) -> PageType {
    match t {
        pq::PageType::DATA_PAGE => PageType::DATA_PAGE,
        pq::PageType::INDEX_PAGE => PageType::INDEX_PAGE,
        pq::PageType::DICTIONARY_PAGE => PageType::DICTIONARY_PAGE,
        pq::PageType::DATA_PAGE_V2 => PageType::DATA_PAGE_V2,
    }
}
