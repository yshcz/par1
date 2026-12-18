//! Convert schemas and metadata between `par1` and `parquet` for integration
//! tests. Writer comparisons start with native `WriteOptions` and translate
//! them for the reference writer. Tests exercise the native writer directly.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::{Schema, SchemaRef};
use bytes::Bytes;
use par1_arrow::schema::arrow_to_parquet_schema;
use par1_arrow::writer::options::{
    BloomFilterOptions, BloomFilterPosition, DEFAULT_STATISTICS_LEVEL, DataPageVersion,
    DeltaBinaryPackedOptions, StatisticsLevel, WriteOptions,
};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{KeyValue, SortingColumn};
use par1_format::schema::{ColumnPath, GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
use par1_format::types::{
    Compression, ConvertedType, EdgeInterpolationAlgorithm, Encoding, LogicalType, PhysicalType,
    Repetition, TimeUnit,
};
use parquet::arrow::arrow_writer::{ArrowWriter as PqArrowWriter, ArrowWriterOptions};
use parquet::basic as pq;
use parquet::file::metadata as pqm;
use parquet::file::properties as pqp;
use parquet::schema::types as pqt;

fn error_from_parquet(err: parquet::errors::ParquetError) -> ParquetError {
    ParquetError::general(err.to_string())
}

fn opt_non_neg(v: i32) -> Option<i32> {
    (v >= 0).then_some(v)
}

fn physical_type_to_parquet(t: PhysicalType) -> pq::Type {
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

fn physical_type_from_parquet(t: pq::Type) -> PhysicalType {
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

fn repetition_to_parquet(r: Repetition) -> pq::Repetition {
    match r {
        Repetition::REQUIRED => pq::Repetition::REQUIRED,
        Repetition::OPTIONAL => pq::Repetition::OPTIONAL,
        Repetition::REPEATED => pq::Repetition::REPEATED,
    }
}

fn repetition_from_parquet(r: pq::Repetition) -> Repetition {
    match r {
        pq::Repetition::REQUIRED => Repetition::REQUIRED,
        pq::Repetition::OPTIONAL => Repetition::OPTIONAL,
        pq::Repetition::REPEATED => Repetition::REPEATED,
    }
}

/// Converts a `par1` encoding to `parquet`'s `Encoding`.
pub fn encoding_to_parquet(e: Encoding) -> pq::Encoding {
    #[expect(deprecated, reason = "BIT_PACKED is a wire encoding")]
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

/// Converts a `par1` compression setting to `parquet`'s `Compression`.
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

fn converted_type_to_parquet(t: Option<ConvertedType>) -> Result<pq::ConvertedType> {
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

fn converted_type_from_parquet(t: pq::ConvertedType) -> Option<ConvertedType> {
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

fn time_unit_to_parquet(u: TimeUnit) -> pq::TimeUnit {
    match u {
        TimeUnit::MILLIS => pq::TimeUnit::MILLIS,
        TimeUnit::MICROS => pq::TimeUnit::MICROS,
        TimeUnit::NANOS => pq::TimeUnit::NANOS,
    }
}

fn time_unit_from_parquet(u: pq::TimeUnit) -> TimeUnit {
    match u {
        pq::TimeUnit::MILLIS => TimeUnit::MILLIS,
        pq::TimeUnit::MICROS => TimeUnit::MICROS,
        pq::TimeUnit::NANOS => TimeUnit::NANOS,
    }
}

fn edge_algorithm_to_parquet(a: EdgeInterpolationAlgorithm) -> pq::EdgeInterpolationAlgorithm {
    match a {
        EdgeInterpolationAlgorithm::SPHERICAL => pq::EdgeInterpolationAlgorithm::SPHERICAL,
        EdgeInterpolationAlgorithm::VINCENTY => pq::EdgeInterpolationAlgorithm::VINCENTY,
        EdgeInterpolationAlgorithm::THOMAS => pq::EdgeInterpolationAlgorithm::THOMAS,
        EdgeInterpolationAlgorithm::ANDOYER => pq::EdgeInterpolationAlgorithm::ANDOYER,
        EdgeInterpolationAlgorithm::KARNEY => pq::EdgeInterpolationAlgorithm::KARNEY,
        EdgeInterpolationAlgorithm::_Unknown(c) => pq::EdgeInterpolationAlgorithm::_Unknown(c),
    }
}

fn edge_algorithm_from_parquet(a: pq::EdgeInterpolationAlgorithm) -> EdgeInterpolationAlgorithm {
    match a {
        pq::EdgeInterpolationAlgorithm::SPHERICAL => EdgeInterpolationAlgorithm::SPHERICAL,
        pq::EdgeInterpolationAlgorithm::VINCENTY => EdgeInterpolationAlgorithm::VINCENTY,
        pq::EdgeInterpolationAlgorithm::THOMAS => EdgeInterpolationAlgorithm::THOMAS,
        pq::EdgeInterpolationAlgorithm::ANDOYER => EdgeInterpolationAlgorithm::ANDOYER,
        pq::EdgeInterpolationAlgorithm::KARNEY => EdgeInterpolationAlgorithm::KARNEY,
        pq::EdgeInterpolationAlgorithm::_Unknown(c) => EdgeInterpolationAlgorithm::_Unknown(c),
    }
}

fn logical_type_to_parquet(t: &LogicalType) -> pq::LogicalType {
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
        LogicalType::Geography(g) => {
            pq::LogicalType::geography(g.crs.clone(), g.algorithm.map(edge_algorithm_to_parquet))
        }
        LogicalType::File => pq::LogicalType::File,
        LogicalType::_Unknown { field_id } => pq::LogicalType::_Unknown {
            field_id: *field_id,
        },
    }
}

fn logical_type_from_parquet(t: &pq::LogicalType) -> LogicalType {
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
        pq::LogicalType::Geography(g) => {
            LogicalType::geography(g.crs.clone(), g.algorithm.map(edge_algorithm_from_parquet))
        }
        pq::LogicalType::File => LogicalType::File,
        pq::LogicalType::_Unknown { field_id } => LogicalType::_Unknown {
            field_id: *field_id,
        },
    }
}

/// Converts a key-value metadata entry to `parquet`'s `KeyValue`.
pub fn key_value_to_parquet(kv: &KeyValue) -> pqm::KeyValue {
    pqm::KeyValue::new(kv.key().to_string(), kv.value().map(str::to_string))
}

/// Converts a `parquet` `KeyValue` to `par1`'s `KeyValue`.
pub fn key_value_from_parquet(kv: &pqm::KeyValue) -> KeyValue {
    KeyValue::new(kv.key.clone(), kv.value.clone())
}

/// Converts a sorting column to `parquet`'s `SortingColumn`.
pub fn sorting_column_to_parquet(c: SortingColumn) -> pqm::SortingColumn {
    pqm::SortingColumn {
        column_idx: c.column_idx(),
        descending: c.descending(),
        nulls_first: c.nulls_first(),
    }
}

/// Converts a `parquet` `SortingColumn` to `par1`'s `SortingColumn`.
pub fn sorting_column_from_parquet(c: &pqm::SortingColumn) -> SortingColumn {
    SortingColumn::new(c.column_idx, c.descending, c.nulls_first)
}

/// Converts a `par1` column path to `parquet`'s `ColumnPath`.
pub fn column_path_to_parquet(path: &ColumnPath) -> pqt::ColumnPath {
    pqt::ColumnPath::new(path.parts().to_vec())
}

fn primitive_type_to_parquet(p: &PrimitiveType) -> Result<pqt::Type> {
    let logical = p.logical_type().map(logical_type_to_parquet);
    let converted = converted_type_to_parquet(p.converted_type())?;
    pqt::Type::primitive_type_builder(p.name(), physical_type_to_parquet(p.physical_type()))
        .with_repetition(repetition_to_parquet(p.repetition()))
        .with_logical_type(logical)
        .with_converted_type(converted)
        .with_length(p.type_length().unwrap_or(-1))
        .with_precision(p.precision().unwrap_or(-1))
        .with_scale(p.scale().unwrap_or(-1))
        .with_id(p.field_id())
        .build()
        .map_err(error_from_parquet)
}

fn group_type_to_parquet(g: &GroupType) -> Result<pqt::Type> {
    let logical = g.logical_type().map(logical_type_to_parquet);
    let converted = converted_type_to_parquet(g.converted_type())?;
    let fields = g
        .fields()
        .iter()
        .map(|f| schema_type_to_parquet(f).map(Arc::new))
        .collect::<Result<Vec<_>>>()?;
    let mut builder = pqt::Type::group_type_builder(g.name())
        .with_logical_type(logical)
        .with_converted_type(converted)
        .with_fields(fields)
        .with_id(g.field_id());
    if let Some(repetition) = g.repetition() {
        builder = builder.with_repetition(repetition_to_parquet(repetition));
    }
    builder.build().map_err(error_from_parquet)
}

/// Converts a `par1` schema node to `parquet`'s `Type`.
pub fn schema_type_to_parquet(t: &SchemaType) -> Result<pqt::Type> {
    match t {
        SchemaType::Primitive(p) => primitive_type_to_parquet(p),
        SchemaType::Group(g) => group_type_to_parquet(g),
    }
}

/// Converts a `parquet` schema node to `par1`'s `SchemaType`.
pub fn schema_type_from_parquet(t: &pqt::Type) -> Result<SchemaType> {
    let info = t.get_basic_info();
    let logical = info.logical_type_ref().map(logical_type_from_parquet);
    let converted = converted_type_from_parquet(info.converted_type());
    let id = info.has_id().then(|| info.id());
    let repetition = info
        .has_repetition()
        .then(|| repetition_from_parquet(info.repetition()));
    match t {
        pqt::Type::PrimitiveType {
            physical_type,
            type_length,
            scale,
            precision,
            ..
        } => {
            let Some(repetition) = repetition else {
                return Err(ParquetError::general_fmt(format_args!(
                    "Primitive type '{}' has no repetition",
                    t.name()
                )));
            };
            Ok(
                PrimitiveType::builder(t.name(), physical_type_from_parquet(*physical_type))
                    .with_repetition(repetition)
                    .with_logical_type(logical)
                    .with_converted_type(converted)
                    .with_length(opt_non_neg(*type_length))
                    .with_precision(opt_non_neg(*precision))
                    .with_scale(opt_non_neg(*scale))
                    .with_id(id)
                    .build()?
                    .into(),
            )
        }
        pqt::Type::GroupType { fields, .. } => {
            let fields = fields
                .iter()
                .map(|f| schema_type_from_parquet(f))
                .collect::<Result<Vec<_>>>()?;
            Ok(GroupType::builder(t.name())
                .with_repetition(repetition)
                .with_logical_type(logical)
                .with_converted_type(converted)
                .with_fields(fields)
                .with_id(id)
                .build()?
                .into())
        }
    }
}

/// Converts a `par1` schema descriptor to `parquet`'s `SchemaDescriptor`.
pub fn schema_descriptor_to_parquet(schema: &SchemaDescriptor) -> Result<pqt::SchemaDescriptor> {
    let root = group_type_to_parquet(schema.root())?;
    Ok(pqt::SchemaDescriptor::new(Arc::new(root)))
}

/// Converts a `parquet` schema descriptor to `par1`'s `SchemaDescriptor`.
pub fn schema_descriptor_from_parquet(schema: &pqt::SchemaDescriptor) -> Result<SchemaDescriptor> {
    let SchemaType::Group(root) = schema_type_from_parquet(schema.root_schema())? else {
        return Err(ParquetError::general("Root schema must be Group type"));
    };
    SchemaDescriptor::try_new(root)
}

fn data_page_version_to_parquet(v: DataPageVersion) -> pqp::WriterVersion {
    match v {
        DataPageVersion::V1 => pqp::WriterVersion::PARQUET_1_0,
        DataPageVersion::V2 => pqp::WriterVersion::PARQUET_2_0,
    }
}

fn statistics_level_to_parquet(s: StatisticsLevel) -> pqp::EnabledStatistics {
    match s {
        StatisticsLevel::None => pqp::EnabledStatistics::None,
        StatisticsLevel::Chunk => pqp::EnabledStatistics::Chunk,
        StatisticsLevel::Page => pqp::EnabledStatistics::Page,
    }
}

fn bloom_filter_position_to_parquet(p: BloomFilterPosition) -> pqp::BloomFilterPosition {
    match p {
        BloomFilterPosition::AfterRowGroup => pqp::BloomFilterPosition::AfterRowGroup,
        BloomFilterPosition::End => pqp::BloomFilterPosition::End,
    }
}

fn bloom_filter_options_to_parquet(b: &BloomFilterOptions) -> Result<pqp::BloomFilterProperties> {
    let mut builder = pqp::BloomFilterProperties::builder().with_fpp(b.fpp());
    if let Some(ndv) = b.ndv() {
        builder = builder.with_max_ndv(ndv);
    }
    builder.try_build().map_err(error_from_parquet)
}

fn delta_binary_packed_options_to_parquet(
    o: DeltaBinaryPackedOptions,
) -> Result<pqp::DeltaBinaryPackedEncoderOptions> {
    pqp::DeltaBinaryPackedEncoderOptions::try_new(o.block_size(), o.mini_blocks_per_block())
        .map_err(error_from_parquet)
}

/// Converts `par1` [`WriteOptions`] into `parquet` `WriterProperties` for
/// writing an Arrow `schema` with the reference `parquet::arrow::ArrowWriter`.
///
/// For `DataPageVersion::V2` columns without an explicit encoding override,
/// sets `Encoding::PLAIN` so the reference writer matches `par1`'s orthogonal
/// V2 default rather than `parquet`'s legacy `PARQUET_2_0` defaults.
pub fn write_options_to_parquet(
    options: &WriteOptions,
    schema: &Schema,
) -> Result<pqp::WriterProperties> {
    let native_schema = match options.parquet_schema() {
        Some(s) => s.clone(),
        None => arrow_to_parquet_schema(schema, options.coerce_types(), options.schema_root())?,
    };
    write_options_to_parquet_for_schema(options, &native_schema)
}

/// Converts `par1` [`WriteOptions`] into `parquet` `WriterProperties` for an
/// already-resolved Parquet [`SchemaDescriptor`].
pub fn write_options_to_parquet_for_schema(
    options: &WriteOptions,
    schema: &SchemaDescriptor,
) -> Result<pqp::WriterProperties> {
    options.validate()?;

    let kvs = options.key_value_metadata();
    let sorting = options.sorting_columns();
    let mut b = pqp::WriterProperties::builder()
        .set_writer_version(data_page_version_to_parquet(options.data_page_version()))
        .set_data_page_size_limit(options.data_page_bytes())
        .set_dictionary_page_size_limit(options.dictionary_page_bytes())
        .set_data_page_row_count_limit(options.data_page_rows())
        .set_data_page_v2_compression_ratio_threshold(options.page_v2_compression_ratio_threshold())
        .set_max_row_group_row_count(options.max_row_group_rows())
        .set_max_row_group_bytes(options.max_row_group_bytes())
        .set_bloom_filter_position(bloom_filter_position_to_parquet(
            options.bloom_filter_position(),
        ))
        .set_bloom_filter_for_dictionary_encoded_chunks(options.bloom_filter_for_dictionary())
        .set_created_by(options.created_by().to_string())
        .set_offset_index_disabled(!options.offset_index())
        .set_key_value_metadata(
            (!kvs.is_empty()).then(|| kvs.iter().map(key_value_to_parquet).collect()),
        )
        .set_sorting_columns((!sorting.is_empty()).then(|| {
            sorting
                .iter()
                .copied()
                .map(sorting_column_to_parquet)
                .collect()
        }))
        .set_column_index_truncate_length(options.column_index_truncate_length())
        .set_statistics_truncate_length(options.statistics_truncate_length())
        .set_coerce_types(options.coerce_types())
        .set_write_row_group_number_distinct_values(options.row_group_distinct_counts())
        .set_write_path_in_schema(options.write_path_in_schema());

    for column in schema.columns() {
        let path = column.path();
        let col = column_path_to_parquet(path);

        if let Some(encoding) = options.column_encoding(path) {
            b = b.set_column_encoding(col.clone(), encoding_to_parquet(encoding));
        } else if options.data_page_version() == DataPageVersion::V2 {
            b = b.set_column_encoding(col.clone(), pq::Encoding::PLAIN);
        }

        let statistics = options.column_statistics(path);
        if statistics != DEFAULT_STATISTICS_LEVEL {
            b = b.set_column_statistics_enabled(
                col.clone(),
                statistics_level_to_parquet(statistics),
            );
        }

        if let Some(bloom) = options.column_bloom_filter(path) {
            b = b.set_column_bloom_filter_properties(
                col.clone(),
                bloom_filter_options_to_parquet(&bloom)?,
            );
        }

        if let Some(delta) = options.column_delta_binary_packed(path) {
            b = b.set_column_delta_binary_packed_encoder_options(
                col.clone(),
                delta_binary_packed_options_to_parquet(delta)?,
            );
        }

        b = b
            .set_column_compression(
                col.clone(),
                compression_to_parquet(options.column_compression(path))?,
            )
            .set_column_dictionary_enabled(col.clone(), options.column_dictionary(path))
            .set_column_dictionary_page_size_limit(
                col.clone(),
                options.column_dictionary_page_bytes(path),
            )
            .set_column_data_page_size_limit(col.clone(), options.column_data_page_bytes(path))
            .set_column_data_page_row_count_limit(col.clone(), options.column_data_page_rows(path))
            .set_column_write_page_header_statistics(
                col.clone(),
                options.column_page_header_statistics(path),
            )
            .set_column_data_page_v2_compression_ratio_threshold(
                col.clone(),
                options.column_page_v2_compression_ratio_threshold(path),
            );
    }

    Ok(b.build())
}

/// Converts `par1` [`WriteOptions`] into `parquet`'s `ArrowWriterOptions`.
pub fn arrow_writer_options_to_parquet(
    options: &WriteOptions,
    schema: &Schema,
) -> Result<ArrowWriterOptions> {
    let props = write_options_to_parquet(options, schema)?;
    let mut out = ArrowWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(!options.embed_arrow_schema());
    if let Some(root) = options.schema_root() {
        out = out.with_schema_root(root.to_string());
    }
    if let Some(parquet_schema) = options.parquet_schema() {
        out = out.with_parquet_schema(schema_descriptor_to_parquet(parquet_schema)?);
    }
    Ok(out)
}

/// Writes `batches` with the reference `parquet::arrow::ArrowWriter` using
/// settings translated from `par1`'s [`WriteOptions`].
pub fn write_reference_file(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    options: Option<&WriteOptions>,
) -> Result<Bytes> {
    let mut out = Vec::new();
    let mut writer = match options {
        Some(opts) => {
            let pq_opts = arrow_writer_options_to_parquet(opts, schema)?;
            PqArrowWriter::try_new_with_options(&mut out, Arc::clone(schema), pq_opts)
                .map_err(error_from_parquet)?
        }
        None => PqArrowWriter::try_new(&mut out, Arc::clone(schema), None)
            .map_err(error_from_parquet)?,
    };
    for batch in batches {
        writer.write(batch).map_err(error_from_parquet)?;
    }
    writer.close().map_err(error_from_parquet)?;
    Ok(Bytes::from(out))
}
