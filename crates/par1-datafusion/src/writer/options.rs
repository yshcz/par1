//! Translation from DataFusion Parquet configuration types to `par1` writer
//! options and Parquet sorting metadata.
//!
//! Translates [`TableParquetOptions`], [`ParquetOptions`],
//! [`ParquetColumnOptions`], and [`LexRequirement`] / [`LexOrdering`] into
//! [`par1_arrow::writer::WriteOptions`], [`ColumnOptions`], and
//! [`SortingColumn`] values.
//!
//! # Explicitly rejected options
//!
//! Options that `par1` does not implement fail eagerly rather than being
//! silently ignored:
//!
//! - Parquet modular encryption (`crypto.file_encryption`,
//!   `crypto.file_decryption`, or `crypto.factory_id`).
//! - Content-defined chunking (`content_defined_chunking.enabled = true`).
//! - Unsupported fallback encodings (`alp`, `bit_packed`, and `rle`), as well
//!   as dictionary encodings (`plain_dictionary`, `rle_dictionary`) passed as
//!   fallback encodings instead of `dictionary_enabled`.

use arrow_schema::Schema;
use datafusion_common::config::{ParquetColumnOptions, ParquetOptions, TableParquetOptions};
use datafusion_common::parquet_config::{
    DFParquetCompression, DFParquetEncoding, DFParquetStatistics, DFParquetWriterVersion,
};
use datafusion_common::{DataFusionError, Result, internal_datafusion_err};
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr_common::sort_expr::{LexOrdering, LexRequirement, PhysicalSortExpr};
use par1_arrow::schema::arrow_to_parquet_schema;
use par1_arrow::writer::{
    BloomFilterOptions, BrotliLevel, ColumnOptions, ColumnPath, Compression, DataPageVersion,
    Encoding, GzipLevel, KeyValue, ParquetError, SortingColumn, StatisticsLevel, WriteOptions,
    ZstdLevel,
};
use par1_format::errors::ParquetErrorKind;

/// Sink-level concurrency and row-group sizing settings read by [`crate::Par1Sink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ParallelWriteConfig {
    pub(crate) allow_single_file_parallelism: bool,
    pub(crate) max_parallel_row_groups: usize,
    pub(crate) max_buffered_batches_per_stream: usize,
    pub(crate) max_row_group_rows: usize,
    pub(crate) has_max_row_group_bytes: bool,
}

/// Extracts sink-level parallelism and buffering parameters from `options`.
///
/// Channel capacities are clamped to at least `1` because bounded async
/// channels require a positive capacity. `write_batch_size` is not used to
/// re-chunk batches because `par1` shreds incoming Arrow batches directly.
pub(crate) fn parallel_write_config(options: &TableParquetOptions) -> ParallelWriteConfig {
    ParallelWriteConfig {
        allow_single_file_parallelism: options.global.allow_single_file_parallelism,
        max_parallel_row_groups: options.global.maximum_parallel_row_group_writers.max(1),
        max_buffered_batches_per_stream: options
            .global
            .maximum_buffered_record_batches_per_stream
            .max(1),
        max_row_group_rows: options.global.max_row_group_size,
        has_max_row_group_bytes: options.global.max_row_group_bytes.is_some(),
    }
}

/// Converts a runtime [`ParquetError`] into a [`DataFusionError`].
pub(crate) fn parquet_error_to_datafusion(err: ParquetError) -> DataFusionError {
    match err.kind() {
        ParquetErrorKind::NYI(_) => DataFusionError::NotImplemented(err.to_string()),
        ParquetErrorKind::InvalidInput(_) => DataFusionError::Execution(err.to_string()),
        ParquetErrorKind::Io(_) => match err.into_kind() {
            ParquetErrorKind::Io(io_err) => DataFusionError::IoError(io_err),
            _ => unreachable!("checked ParquetErrorKind::Io variant"),
        },
        _ => DataFusionError::External(Box::new(err)),
    }
}

/// Converts a configuration validation [`ParquetError`] into a [`DataFusionError`].
fn config_error_from_parquet(err: ParquetError) -> DataFusionError {
    match err.kind() {
        ParquetErrorKind::NYI(_) => DataFusionError::NotImplemented(err.to_string()),
        ParquetErrorKind::InvalidInput(_) | ParquetErrorKind::General(_) => {
            DataFusionError::Configuration(err.to_string())
        }
        _ => parquet_error_to_datafusion(err),
    }
}

/// Translates DataFusion [`TableParquetOptions`] and optional [`SortingColumn`]
/// metadata into validated [`WriteOptions`] for `par1_arrow::writer`.
///
/// Embedded Arrow schema metadata (`ARROW:schema`) is controlled by
/// `options.global.skip_arrow_metadata` via
/// [`WriteOptions::with_embed_arrow_schema`]: when `skip_arrow_metadata` is
/// `false`, `par1-arrow` automatically encodes and writes the writer's Arrow
/// schema without requiring callers to pre-populate `key_value_metadata`.
///
/// # Errors
///
/// Returns [`DataFusionError::NotImplemented`] for modular encryption,
/// content-defined chunking, or unsupported fallback encodings (`alp`,
/// `bit_packed`, `rle`), and [`DataFusionError::Configuration`] for invalid
/// limits, invalid compression/encoding/statistics strings, dictionary
/// encodings specified as fallback encodings, or out-of-range Bloom filter
/// parameters.
pub fn table_parquet_options_to_write_options(
    options: &TableParquetOptions,
    sorting_columns: Option<&[SortingColumn]>,
) -> Result<WriteOptions> {
    validate_supported_options(options)?;

    let ParquetOptions {
        data_pagesize_limit,
        write_batch_size: _,
        writer_version,
        compression,
        dictionary_enabled,
        dictionary_page_size_limit,
        statistics_enabled,
        max_row_group_size,
        max_row_group_bytes,
        created_by,
        column_index_truncate_length,
        statistics_truncate_length,
        data_page_row_count_limit,
        encoding,
        bloom_filter_on_write,
        bloom_filter_fpp,
        bloom_filter_ndv,
        write_row_group_number_distinct_values,
        content_defined_chunking: _,
        skip_arrow_metadata,
        // Sink-level concurrency knobs consumed directly by `Par1Sink`.
        allow_single_file_parallelism: _,
        maximum_parallel_row_group_writers: _,
        maximum_buffered_record_batches_per_stream: _,
        // Reader-only options have no effect on the writer.
        enable_page_index: _,
        pruning: _,
        skip_metadata: _,
        metadata_size_hint: _,
        pushdown_filters: _,
        reorder_filters: _,
        force_filter_selections: _,
        bloom_filter_on_read: _,
        schema_force_view_types: _,
        binary_as_string: _,
        coerce_int96: _,
        coerce_int96_tz: _,
        max_predicate_cache_size: _,
        max_in_list_size: _,
        enable_rle_to_dictionary: _,
        row_group_range_assignment: _,
    } = &options.global;

    let mut write_opts = WriteOptions::new()
        .with_data_page_version(map_writer_version(*writer_version))
        .with_max_row_group_rows(Some(*max_row_group_size))
        .with_max_row_group_bytes(max_row_group_bytes.map(|limit| limit.get()))
        .with_data_page_bytes(*data_pagesize_limit)
        .with_data_page_rows(*data_page_row_count_limit)
        .with_dictionary_page_bytes(*dictionary_page_size_limit)
        .with_statistics(map_statistics(
            statistics_enabled.unwrap_or(DFParquetStatistics::Page),
        ))
        .with_statistics_truncate_length(*statistics_truncate_length)
        .with_column_index_truncate_length(*column_index_truncate_length)
        .with_row_group_distinct_counts(*write_row_group_number_distinct_values)
        .with_embed_arrow_schema(!*skip_arrow_metadata)
        .with_created_by(created_by.clone());

    if let Some(enabled) = *dictionary_enabled {
        write_opts = write_opts.with_dictionary(enabled);
    }

    if let Some(codec) = *compression {
        write_opts = write_opts.with_compression(map_compression(codec)?);
    }

    if let Some(enc) = *encoding {
        write_opts = write_opts.with_encoding(map_encoding(enc)?);
    }

    let bloom_enabled =
        *bloom_filter_on_write || bloom_filter_fpp.is_some() || bloom_filter_ndv.is_some();

    write_opts = write_opts.with_bloom_filter(
        bloom_enabled.then(|| build_bloom_filter_options(*bloom_filter_fpp, *bloom_filter_ndv)),
    );

    if !options.key_value_metadata.is_empty() {
        let mut entries: Vec<(&String, &Option<String>)> =
            options.key_value_metadata.iter().collect();

        entries.sort_unstable_by_key(|(lhs, _)| *lhs);
        write_opts = write_opts.with_key_value_metadata(
            entries
                .into_iter()
                .map(|(k, v)| KeyValue::new(k.clone(), v.clone())),
        );
    }

    if !options.column_specific_options.is_empty() {
        let mut columns: Vec<(&String, &ParquetColumnOptions)> =
            options.column_specific_options.iter().collect();

        columns.sort_unstable_by_key(|(lhs, _)| *lhs);
        for (column_name, col_opts) in columns {
            let path = parse_column_path(column_name)?;
            let mapped = map_column_options(col_opts, &options.global)?;
            write_opts = write_opts.with_column(path, mapped);
        }
    }

    if let Some(cols) = sorting_columns
        && !cols.is_empty()
    {
        write_opts = write_opts.with_sorting_columns(cols.to_vec());
    }

    write_opts.validate().map_err(config_error_from_parquet)?;
    Ok(write_opts)
}

/// Converts a DataFusion [`LexRequirement`] into Parquet [`SortingColumn`]
/// entries indexed against the Parquet leaf columns of `writer_schema`.
///
/// Columns present in `input_schema` but omitted from `writer_schema` (such as
/// Hive partition columns excluded from data files) are skipped because each
/// output file holds a single constant value for them.
///
/// # Errors
///
/// Returns an error if any requirement is not a simple column reference,
/// references an out-of-bounds index in `input_schema`, or targets a nested
/// column (`Struct`, `List`, or `Map`) that does not correspond to a single
/// Parquet leaf column.
pub(crate) fn lex_requirement_to_sorting_columns(
    requirements: &LexRequirement,
    input_schema: &Schema,
    writer_schema: &Schema,
) -> Result<Vec<SortingColumn>> {
    let ordering: LexOrdering = requirements.clone().into();
    lex_ordering_to_sorting_columns(&ordering, input_schema, writer_schema)
}

/// Converts a DataFusion [`LexOrdering`] into Parquet [`SortingColumn`]
/// entries indexed against the Parquet leaf columns of `writer_schema`.
///
/// See [`lex_requirement_to_sorting_columns`] for omission and error rules.
pub(crate) fn lex_ordering_to_sorting_columns(
    ordering: &LexOrdering,
    input_schema: &Schema,
    writer_schema: &Schema,
) -> Result<Vec<SortingColumn>> {
    let parquet_schema =
        arrow_to_parquet_schema(writer_schema, false, None).map_err(parquet_error_to_datafusion)?;

    let parquet_columns = parquet_schema.columns();
    ordering
        .iter()
        .filter_map(|sort_expr| {
            sort_expr_to_sorting_column(sort_expr, input_schema, writer_schema, parquet_columns)
                .transpose()
        })
        .collect()
}

fn sort_expr_to_sorting_column(
    sort_expr: &PhysicalSortExpr,
    input_schema: &Schema,
    writer_schema: &Schema,
    parquet_columns: &[std::sync::Arc<par1_arrow::writer::ColumnDescriptor>],
) -> Result<Option<SortingColumn>> {
    let column = sort_expr.expr.downcast_ref::<Column>().ok_or_else(|| {
        DataFusionError::Plan(format!(
            "Parquet sorting_columns only supports simple column references, got expression: {}",
            sort_expr.expr
        ))
    })?;

    let input_field = input_schema.fields().get(column.index()).ok_or_else(|| {
        internal_datafusion_err!(
            "Parquet sorting column '{}' references index {} but input schema has {} columns",
            column.name(),
            column.index(),
            input_schema.fields().len()
        )
    })?;

    if writer_schema.column_with_name(input_field.name()).is_none() {
        // Stripped partition columns are constant within every output file.
        return Ok(None);
    }

    let leaf_idx = parquet_columns
        .iter()
        .position(|descr| {
            let parts = descr.path().parts();
            parts.len() == 1 && parts[0] == *input_field.name() && descr.max_rep_level() == 0
        })
        .ok_or_else(|| {
            DataFusionError::Plan(format!(
                "Parquet sorting_columns cannot target nested or non-leaf column '{}'",
                input_field.name()
            ))
        })?;

    let column_idx = i32::try_from(leaf_idx).map_err(|_| {
        DataFusionError::Plan(format!(
            "Parquet sorting column index {leaf_idx} exceeds i32::MAX"
        ))
    })?;

    Ok(Some(SortingColumn::new(
        column_idx,
        sort_expr.options.descending,
        sort_expr.options.nulls_first,
    )))
}

fn validate_supported_options(options: &TableParquetOptions) -> Result<()> {
    if options.crypto.file_encryption.is_some() {
        return Err(DataFusionError::NotImplemented(
            "Parquet modular encryption (`crypto.file_encryption`) is not supported by par1-datafusion"
                .to_string(),
        ));
    }

    if options.crypto.file_decryption.is_some() {
        return Err(DataFusionError::NotImplemented(
            "Parquet modular encryption (`crypto.file_decryption`) is not supported by par1-datafusion"
                .to_string(),
        ));
    }

    if options.crypto.factory_id.is_some() {
        return Err(DataFusionError::NotImplemented(
            "Parquet encryption factories (`crypto.factory_id`) are not supported by par1-datafusion"
                .to_string(),
        ));
    }

    if options.global.content_defined_chunking.enabled {
        return Err(DataFusionError::NotImplemented(
            "Content-defined chunking (`content_defined_chunking.enabled`) is not supported by par1-datafusion"
                .to_string(),
        ));
    }

    Ok(())
}

fn parse_column_path(column: &str) -> Result<ColumnPath> {
    if column.is_empty() {
        return Err(DataFusionError::Configuration(
            "Column-specific Parquet option path must not be empty".to_string(),
        ));
    }

    let parts: Vec<String> = column.split('.').map(str::to_owned).collect();
    if parts.iter().any(String::is_empty) {
        return Err(DataFusionError::Configuration(format!(
            "Invalid column-specific Parquet option path `{column}`: empty path segment"
        )));
    }

    Ok(ColumnPath::new(parts))
}

fn map_column_options(
    col_opts: &ParquetColumnOptions,
    global: &ParquetOptions,
) -> Result<ColumnOptions> {
    let ParquetColumnOptions {
        bloom_filter_enabled,
        encoding,
        dictionary_enabled,
        compression,
        statistics_enabled,
        bloom_filter_fpp,
        bloom_filter_ndv,
    } = col_opts;

    let mut mapped = ColumnOptions::new();

    if let Some(codec_str) = compression {
        let parsed: DFParquetCompression = codec_str.parse()?;
        mapped = mapped.with_compression(map_compression(parsed)?);
    }

    if let Some(enc_str) = encoding {
        let parsed: DFParquetEncoding = enc_str.parse()?;
        mapped = mapped.with_encoding(map_encoding(parsed)?);
    }

    if let Some(enabled) = *dictionary_enabled {
        mapped = mapped.with_dictionary(enabled);
    }

    if let Some(stats_str) = statistics_enabled {
        let parsed: DFParquetStatistics = stats_str.parse()?;
        mapped = mapped.with_statistics(map_statistics(parsed));
    }

    // An explicit `false` disables the column's filter; an explicit `true` or a
    // column-level `fpp`/`ndv` enables it, inheriting unset global parameters.
    if *bloom_filter_enabled == Some(false) {
        mapped = mapped.with_bloom_filter(None);
    } else if bloom_filter_enabled.is_some()
        || bloom_filter_fpp.is_some()
        || bloom_filter_ndv.is_some()
    {
        let bloom = build_bloom_filter_options(
            bloom_filter_fpp.or(global.bloom_filter_fpp),
            bloom_filter_ndv.or(global.bloom_filter_ndv),
        );

        mapped = mapped.with_bloom_filter(Some(bloom));
    }

    Ok(mapped)
}

fn build_bloom_filter_options(fpp: Option<f64>, ndv: Option<u64>) -> BloomFilterOptions {
    let mut bloom = BloomFilterOptions::new();
    if let Some(fpp) = fpp {
        bloom = bloom.with_fpp(fpp);
    }

    if let Some(ndv) = ndv {
        bloom = bloom.with_ndv(ndv);
    }

    bloom
}

fn map_writer_version(version: DFParquetWriterVersion) -> DataPageVersion {
    match version {
        DFParquetWriterVersion::V1_0 => DataPageVersion::V1,
        DFParquetWriterVersion::V2_0 => DataPageVersion::V2,
    }
}

fn map_statistics(stats: DFParquetStatistics) -> StatisticsLevel {
    match stats {
        DFParquetStatistics::None => StatisticsLevel::None,
        DFParquetStatistics::Chunk => StatisticsLevel::Chunk,
        DFParquetStatistics::Page => StatisticsLevel::Page,
    }
}

fn map_compression(codec: DFParquetCompression) -> Result<Compression> {
    match codec {
        DFParquetCompression::Uncompressed => Ok(Compression::UNCOMPRESSED),
        DFParquetCompression::Snappy => Ok(Compression::SNAPPY),
        DFParquetCompression::Gzip(level) => GzipLevel::try_new(level)
            .map(Compression::GZIP)
            .map_err(config_error_from_parquet),
        DFParquetCompression::Brotli(level) => BrotliLevel::try_new(level)
            .map(Compression::BROTLI)
            .map_err(config_error_from_parquet),
        DFParquetCompression::Lz4 => Ok(Compression::LZ4),
        DFParquetCompression::Zstd(level) => {
            let level = i32::try_from(level).map_err(|_| {
                DataFusionError::Configuration(format!("Invalid zstd compression level: {level}"))
            })?;

            ZstdLevel::try_new(level)
                .map(Compression::ZSTD)
                .map_err(config_error_from_parquet)
        }
        DFParquetCompression::Lz4Raw => Ok(Compression::LZ4_RAW),
    }
}

fn map_encoding(encoding: DFParquetEncoding) -> Result<Encoding> {
    match encoding {
        DFParquetEncoding::Plain => Ok(Encoding::PLAIN),
        DFParquetEncoding::DeltaBinaryPacked => Ok(Encoding::DELTA_BINARY_PACKED),
        DFParquetEncoding::DeltaLengthByteArray => Ok(Encoding::DELTA_LENGTH_BYTE_ARRAY),
        DFParquetEncoding::DeltaByteArray => Ok(Encoding::DELTA_BYTE_ARRAY),
        DFParquetEncoding::ByteStreamSplit => Ok(Encoding::BYTE_STREAM_SPLIT),
        DFParquetEncoding::PlainDictionary | DFParquetEncoding::RleDictionary => {
            Err(DataFusionError::Configuration(format!(
                "Parquet dictionary encoding `{encoding}` cannot be used as a fallback encoding; control dictionary encoding with `dictionary_enabled` instead"
            )))
        }
        DFParquetEncoding::Alp | DFParquetEncoding::BitPacked | DFParquetEncoding::Rle => {
            Err(DataFusionError::NotImplemented(format!(
                "Parquet fallback encoding `{encoding}` is not supported by par1-datafusion"
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Fields, SortOptions};
    use datafusion_common::ScalarValue;
    use datafusion_common::config::{
        ConfigFileDecryptionProperties, ConfigFileEncryptionProperties, MaxRowGroupBytes,
        ParquetCdcOptions,
    };
    use datafusion_physical_expr::expressions::Literal;
    use datafusion_physical_expr_common::sort_expr::PhysicalSortRequirement;

    use super::*;

    #[test]
    fn default_table_parquet_options_translate_cleanly() {
        let df_opts = TableParquetOptions::default();
        let write_opts = table_parquet_options_to_write_options(&df_opts, None).unwrap();

        let col = ColumnPath::from("a");
        assert_eq!(write_opts.data_page_version(), DataPageVersion::V1);
        assert_eq!(write_opts.max_row_group_rows(), Some(1024 * 1024));
        assert_eq!(write_opts.max_row_group_bytes(), None);
        assert_eq!(write_opts.data_page_bytes(), 1024 * 1024);
        assert_eq!(write_opts.data_page_rows(), 20_000);
        assert_eq!(write_opts.dictionary_page_bytes(), 1024 * 1024);
        assert!(write_opts.column_dictionary(&col));
        assert_eq!(
            write_opts.column_compression(&col),
            Compression::ZSTD(ZstdLevel::try_new(3).unwrap())
        );
        assert_eq!(write_opts.column_encoding(&col), None);
        assert_eq!(write_opts.column_statistics(&col), StatisticsLevel::Page);
        assert_eq!(write_opts.statistics_truncate_length(), Some(64));
        assert_eq!(write_opts.column_index_truncate_length(), Some(64));
        assert_eq!(write_opts.column_bloom_filter(&col), None);
        assert!(!write_opts.row_group_distinct_counts());
        assert!(write_opts.embed_arrow_schema());
        assert!(write_opts.created_by().starts_with("datafusion version"));
    }

    #[test]
    fn maps_all_compression_codecs_and_levels() {
        let cases = [
            (
                DFParquetCompression::Uncompressed,
                Compression::UNCOMPRESSED,
            ),
            (DFParquetCompression::Snappy, Compression::SNAPPY),
            (
                DFParquetCompression::Gzip(6),
                Compression::GZIP(GzipLevel::try_new(6).unwrap()),
            ),
            (
                DFParquetCompression::Brotli(4),
                Compression::BROTLI(BrotliLevel::try_new(4).unwrap()),
            ),
            (DFParquetCompression::Lz4, Compression::LZ4),
            (
                DFParquetCompression::Zstd(9),
                Compression::ZSTD(ZstdLevel::try_new(9).unwrap()),
            ),
            (DFParquetCompression::Lz4Raw, Compression::LZ4_RAW),
        ];

        for (df_codec, expected) in cases {
            let mut opts = TableParquetOptions::default();
            opts.global.compression = Some(df_codec);
            let mapped = table_parquet_options_to_write_options(&opts, None).unwrap();
            assert_eq!(mapped.column_compression(&"c".into()), expected);
        }
    }

    #[test]
    fn maps_all_supported_fallback_encodings() {
        let cases = [
            (DFParquetEncoding::Plain, Encoding::PLAIN),
            (
                DFParquetEncoding::DeltaBinaryPacked,
                Encoding::DELTA_BINARY_PACKED,
            ),
            (
                DFParquetEncoding::DeltaLengthByteArray,
                Encoding::DELTA_LENGTH_BYTE_ARRAY,
            ),
            (
                DFParquetEncoding::DeltaByteArray,
                Encoding::DELTA_BYTE_ARRAY,
            ),
            (
                DFParquetEncoding::ByteStreamSplit,
                Encoding::BYTE_STREAM_SPLIT,
            ),
        ];

        for (df_enc, expected) in cases {
            let mut opts = TableParquetOptions::default();
            opts.global.encoding = Some(df_enc);
            let mapped = table_parquet_options_to_write_options(&opts, None).unwrap();
            assert_eq!(mapped.column_encoding(&"c".into()), Some(expected));
        }
    }

    #[test]
    fn maps_global_column_metadata_and_bloom_overrides() {
        let mut opts = TableParquetOptions::default();
        opts.global.writer_version = DFParquetWriterVersion::V2_0;
        opts.global.max_row_group_size = 12_345;
        opts.global.max_row_group_bytes = Some(MaxRowGroupBytes::try_new(8 * 1024 * 1024).unwrap());
        opts.global.data_pagesize_limit = 32_768;
        opts.global.data_page_row_count_limit = 5_000;
        opts.global.dictionary_enabled = Some(false);
        opts.global.dictionary_page_size_limit = 65_536;
        opts.global.statistics_enabled = Some(DFParquetStatistics::Chunk);
        opts.global.statistics_truncate_length = Some(128);
        opts.global.column_index_truncate_length = None;
        opts.global.bloom_filter_on_write = true;
        opts.global.bloom_filter_fpp = Some(0.01);
        opts.global.bloom_filter_ndv = Some(500);
        opts.global.write_row_group_number_distinct_values = true;
        opts.global.skip_arrow_metadata = true;
        opts.global.created_by = "custom-writer".to_string();

        opts.key_value_metadata
            .insert("z_key".into(), Some("z_val".into()));
        opts.key_value_metadata.insert("a_key".into(), None);

        opts.column_specific_options.insert(
            "nested.col".into(),
            ParquetColumnOptions {
                compression: Some("gzip(3)".into()),
                encoding: Some("delta_binary_packed".into()),
                dictionary_enabled: Some(true),
                statistics_enabled: Some("none".into()),
                bloom_filter_enabled: Some(false),
                bloom_filter_fpp: None,
                bloom_filter_ndv: None,
            },
        );
        opts.column_specific_options.insert(
            "bloom_custom".into(),
            ParquetColumnOptions {
                compression: None,
                encoding: None,
                dictionary_enabled: None,
                statistics_enabled: Some("page".into()),
                bloom_filter_enabled: Some(true),
                bloom_filter_fpp: Some(0.02),
                bloom_filter_ndv: None,
            },
        );

        let sorting = [SortingColumn::new(0, true, false)];
        let write_opts = table_parquet_options_to_write_options(&opts, Some(&sorting)).unwrap();

        assert_eq!(write_opts.data_page_version(), DataPageVersion::V2);
        assert_eq!(write_opts.max_row_group_rows(), Some(12_345));
        assert_eq!(write_opts.max_row_group_bytes(), Some(8 * 1024 * 1024));
        assert_eq!(write_opts.data_page_bytes(), 32_768);
        assert_eq!(write_opts.data_page_rows(), 5_000);
        assert_eq!(write_opts.dictionary_page_bytes(), 65_536);
        assert_eq!(write_opts.statistics_truncate_length(), Some(128));
        assert_eq!(write_opts.column_index_truncate_length(), None);
        assert!(write_opts.row_group_distinct_counts());
        assert!(!write_opts.embed_arrow_schema());
        assert_eq!(write_opts.created_by(), "custom-writer");
        assert_eq!(write_opts.sorting_columns(), &sorting);
        assert_eq!(
            write_opts.key_value_metadata(),
            &[
                KeyValue::new("a_key".into(), None),
                KeyValue::new("z_key".into(), Some("z_val".into())),
            ]
        );

        let default_col = ColumnPath::from("plain_col");
        assert!(!write_opts.column_dictionary(&default_col));
        assert_eq!(
            write_opts.column_statistics(&default_col),
            StatisticsLevel::Chunk
        );
        let default_bf = write_opts.column_bloom_filter(&default_col).unwrap();
        assert_eq!(default_bf.fpp().to_bits(), 0.01_f64.to_bits());
        assert_eq!(default_bf.ndv(), Some(500));

        let nested = ColumnPath::new(vec!["nested".into(), "col".into()]);
        assert_eq!(
            write_opts.column_compression(&nested),
            Compression::GZIP(GzipLevel::try_new(3).unwrap())
        );
        assert_eq!(
            write_opts.column_encoding(&nested),
            Some(Encoding::DELTA_BINARY_PACKED)
        );
        assert!(write_opts.column_dictionary(&nested));
        assert_eq!(write_opts.column_statistics(&nested), StatisticsLevel::None);
        assert_eq!(write_opts.column_bloom_filter(&nested), None);

        let bloom_custom = ColumnPath::from("bloom_custom");
        assert_eq!(
            write_opts.column_statistics(&bloom_custom),
            StatisticsLevel::Page
        );
        let custom_bf = write_opts.column_bloom_filter(&bloom_custom).unwrap();
        assert_eq!(custom_bf.fpp().to_bits(), 0.02_f64.to_bits());
        // Inherits global NDV because column override left NDV unset.
        assert_eq!(custom_bf.ndv(), Some(500));
    }

    #[test]
    fn rejects_unsupported_encryption_cdc_and_encodings() {
        let mut enc_opts = TableParquetOptions::default();
        enc_opts.crypto.file_encryption = Some(ConfigFileEncryptionProperties::default());
        assert!(matches!(
            table_parquet_options_to_write_options(&enc_opts, None),
            Err(DataFusionError::NotImplemented(_))
        ));

        let mut dec_opts = TableParquetOptions::default();
        dec_opts.crypto.file_decryption = Some(ConfigFileDecryptionProperties::default());
        assert!(matches!(
            table_parquet_options_to_write_options(&dec_opts, None),
            Err(DataFusionError::NotImplemented(_))
        ));

        let mut factory_opts = TableParquetOptions::default();
        factory_opts.crypto.factory_id = Some("kms".into());
        assert!(matches!(
            table_parquet_options_to_write_options(&factory_opts, None),
            Err(DataFusionError::NotImplemented(_))
        ));

        let mut cdc_opts = TableParquetOptions::default();
        cdc_opts.global.content_defined_chunking = ParquetCdcOptions {
            enabled: true,
            min_chunk_size: 64 * 1024,
            max_chunk_size: 256 * 1024,
            norm_level: 0,
        };
        assert!(matches!(
            table_parquet_options_to_write_options(&cdc_opts, None),
            Err(DataFusionError::NotImplemented(_))
        ));

        // Disabled CDC parameters are ignored.
        cdc_opts.global.content_defined_chunking.enabled = false;
        assert!(table_parquet_options_to_write_options(&cdc_opts, None).is_ok());

        for unsupported in [
            DFParquetEncoding::Alp,
            DFParquetEncoding::BitPacked,
            DFParquetEncoding::Rle,
        ] {
            let mut opts = TableParquetOptions::default();
            opts.global.encoding = Some(unsupported);
            assert!(matches!(
                table_parquet_options_to_write_options(&opts, None),
                Err(DataFusionError::NotImplemented(_))
            ));
        }

        for dict_enc in [
            DFParquetEncoding::PlainDictionary,
            DFParquetEncoding::RleDictionary,
        ] {
            let mut opts = TableParquetOptions::default();
            opts.global.encoding = Some(dict_enc);
            assert!(matches!(
                table_parquet_options_to_write_options(&opts, None),
                Err(DataFusionError::Configuration(_))
            ));
        }

        // Per-column unsupported encoding and invalid path.
        let mut col_alp = TableParquetOptions::default();
        col_alp.column_specific_options.insert(
            "x".into(),
            ParquetColumnOptions {
                encoding: Some("alp".into()),
                ..Default::default()
            },
        );
        assert!(matches!(
            table_parquet_options_to_write_options(&col_alp, None),
            Err(DataFusionError::NotImplemented(_))
        ));

        let mut empty_path = TableParquetOptions::default();
        empty_path
            .column_specific_options
            .insert(String::new(), ParquetColumnOptions::default());
        assert!(matches!(
            table_parquet_options_to_write_options(&empty_path, None),
            Err(DataFusionError::Configuration(_))
        ));
    }

    #[test]
    fn rejects_invalid_numeric_limits_and_bloom_fpp() {
        let mut zero_rg = TableParquetOptions::default();
        zero_rg.global.max_row_group_size = 0;
        assert!(matches!(
            table_parquet_options_to_write_options(&zero_rg, None),
            Err(DataFusionError::Configuration(_))
        ));

        let mut zero_page_rows = TableParquetOptions::default();
        zero_page_rows.global.data_page_row_count_limit = 0;
        assert!(matches!(
            table_parquet_options_to_write_options(&zero_page_rows, None),
            Err(DataFusionError::Configuration(_))
        ));

        let mut bad_fpp = TableParquetOptions::default();
        bad_fpp.global.bloom_filter_on_write = true;
        bad_fpp.global.bloom_filter_fpp = Some(1.0);
        assert!(matches!(
            table_parquet_options_to_write_options(&bad_fpp, None),
            Err(DataFusionError::Configuration(_))
        ));
    }

    #[test]
    fn sorting_columns_resolve_parquet_leaf_indices_and_skip_partitions() {
        let struct_type = DataType::Struct(Fields::from(vec![
            Field::new("x", DataType::Int32, false),
            Field::new("y", DataType::Int32, false),
        ]));

        let input_schema = Schema::new(vec![
            Field::new("part", DataType::Utf8, false),
            Field::new("s", struct_type.clone(), true),
            Field::new("id", DataType::Int64, false),
            Field::new("ts", DataType::Int64, true),
        ]);

        // Partition column `part` is stripped from data files.
        let writer_schema = Schema::new(vec![
            Field::new("s", struct_type, true),
            Field::new("id", DataType::Int64, false),
            Field::new("ts", DataType::Int64, true),
        ]);

        let reqs = LexRequirement::new(vec![
            PhysicalSortRequirement::new(
                Arc::new(Column::new("part", 0)),
                Some(SortOptions::new(false, false)),
            ),
            PhysicalSortRequirement::new(
                Arc::new(Column::new("id", 2)),
                Some(SortOptions::new(true, true)),
            ),
            PhysicalSortRequirement::new(
                Arc::new(Column::new("ts", 3)),
                Some(SortOptions::new(false, false)),
            ),
        ])
        .unwrap();

        let sorting =
            lex_requirement_to_sorting_columns(&reqs, &input_schema, &writer_schema).unwrap();

        // `s.x` is leaf 0, `s.y` is leaf 1, so `id` is leaf 2 and `ts` is leaf 3.
        assert_eq!(
            sorting,
            vec![
                SortingColumn::new(2, true, true),
                SortingColumn::new(3, false, false),
            ]
        );

        // Sorting directly on a nested struct column cannot be represented as a leaf.
        let nested_req = LexRequirement::new(vec![PhysicalSortRequirement::new(
            Arc::new(Column::new("s", 1)),
            Some(SortOptions::new(false, false)),
        )])
        .unwrap();

        assert!(
            lex_requirement_to_sorting_columns(&nested_req, &input_schema, &writer_schema).is_err()
        );

        // Non-column expression is rejected.
        let lit_req = LexRequirement::new(vec![PhysicalSortRequirement::new(
            Arc::new(Literal::new(ScalarValue::Int64(Some(1)))),
            Some(SortOptions::new(false, false)),
        )])
        .unwrap();

        assert!(
            lex_requirement_to_sorting_columns(&lit_req, &input_schema, &writer_schema).is_err()
        );
    }
}
