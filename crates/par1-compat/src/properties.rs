//! Conversions between [`par1_arrow::writer::options`] and
//! `parquet::file::properties`.
//!
//! Each conversion resolves per-column settings across every leaf column of
//! the target Parquet schema.

use par1_arrow::writer::options::{
    BloomFilterOptions, BloomFilterPosition, ColumnOptions, DEFAULT_STATISTICS_LEVEL,
    DataPageVersion, DeltaBinaryPackedOptions, StatisticsLevel, WriteOptions,
};
use par1_format::errors::{ParquetError, Result};
use parquet::file::properties as pq;
use parquet::schema::types as pqt;

use crate::basic::{
    compression_from_parquet, compression_to_parquet, encoding_from_parquet, encoding_to_parquet,
};
use crate::errors::error_from_parquet;
use crate::metadata::{
    key_value_from_parquet, key_value_to_parquet, sorting_column_from_parquet,
    sorting_column_to_parquet,
};
use crate::schema::column_path_from_parquet;

/// Converts a data page version to `parquet`'s `WriterVersion`.
pub fn data_page_version_to_parquet(v: DataPageVersion) -> pq::WriterVersion {
    match v {
        DataPageVersion::V1 => pq::WriterVersion::PARQUET_1_0,
        DataPageVersion::V2 => pq::WriterVersion::PARQUET_2_0,
    }
}

/// Converts `parquet`'s `WriterVersion` to [`DataPageVersion`].
pub fn data_page_version_from_parquet(v: pq::WriterVersion) -> DataPageVersion {
    match v {
        pq::WriterVersion::PARQUET_1_0 => DataPageVersion::V1,
        pq::WriterVersion::PARQUET_2_0 => DataPageVersion::V2,
    }
}

/// Converts a statistics level to `parquet`'s.
pub fn statistics_level_to_parquet(s: StatisticsLevel) -> pq::EnabledStatistics {
    match s {
        StatisticsLevel::None => pq::EnabledStatistics::None,
        StatisticsLevel::Chunk => pq::EnabledStatistics::Chunk,
        StatisticsLevel::Page => pq::EnabledStatistics::Page,
    }
}

/// Converts a statistics level from `parquet`'s.
pub fn statistics_level_from_parquet(s: pq::EnabledStatistics) -> StatisticsLevel {
    match s {
        pq::EnabledStatistics::None => StatisticsLevel::None,
        pq::EnabledStatistics::Chunk => StatisticsLevel::Chunk,
        pq::EnabledStatistics::Page => StatisticsLevel::Page,
    }
}

/// Converts a Bloom filter position to `parquet`'s.
pub fn bloom_filter_position_to_parquet(p: BloomFilterPosition) -> pq::BloomFilterPosition {
    match p {
        BloomFilterPosition::AfterRowGroup => pq::BloomFilterPosition::AfterRowGroup,
        BloomFilterPosition::End => pq::BloomFilterPosition::End,
    }
}

/// Converts a Bloom filter position from `parquet`'s.
pub fn bloom_filter_position_from_parquet(p: pq::BloomFilterPosition) -> BloomFilterPosition {
    match p {
        pq::BloomFilterPosition::AfterRowGroup => BloomFilterPosition::AfterRowGroup,
        pq::BloomFilterPosition::End => BloomFilterPosition::End,
    }
}

/// Converts Bloom filter sizing options to `parquet`'s.
///
/// # Errors
///
/// Returns an error if `fpp` is outside `(0.0, 1.0)`.
pub fn bloom_filter_options_to_parquet(
    b: &BloomFilterOptions,
) -> Result<pq::BloomFilterProperties> {
    let mut builder = pq::BloomFilterProperties::builder().with_fpp(b.fpp());
    if let Some(ndv) = b.ndv() {
        builder = builder.with_max_ndv(ndv);
    }
    builder.try_build().map_err(error_from_parquet)
}

/// Converts Bloom filter sizing options from `parquet`'s.
///
/// # Errors
///
/// Returns an error if `fpp` is outside `(0.0, 1.0)`.
pub fn bloom_filter_options_from_parquet(
    b: &pq::BloomFilterProperties,
) -> Result<BloomFilterOptions> {
    let opts = BloomFilterOptions::new()
        .with_fpp(b.fpp())
        .with_ndv(b.ndv());
    opts.validate()?;
    Ok(opts)
}

/// Converts a `DELTA_BINARY_PACKED` layout to `parquet`'s.
///
/// # Errors
///
/// Returns an error if the block layout violates Parquet specification rules.
pub fn delta_binary_packed_options_to_parquet(
    o: DeltaBinaryPackedOptions,
) -> Result<pq::DeltaBinaryPackedEncoderOptions> {
    pq::DeltaBinaryPackedEncoderOptions::try_new(o.block_size(), o.mini_blocks_per_block())
        .map_err(error_from_parquet)
}

/// Converts a `DELTA_BINARY_PACKED` layout from `parquet`'s.
///
/// # Errors
///
/// Returns an error if the block layout violates Parquet specification rules.
pub fn delta_binary_packed_options_from_parquet(
    o: pq::DeltaBinaryPackedEncoderOptions,
) -> Result<DeltaBinaryPackedOptions> {
    let opts = DeltaBinaryPackedOptions::new(o.block_size(), o.mini_blocks_per_block());
    opts.validate()?;
    Ok(opts)
}

/// Returns [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI) for settings of `props` that par1 does
/// not implement.
fn check_supported(props: &pq::WriterProperties) -> Result<()> {
    let nyi = |what: &str| {
        Err(ParquetError::nyi_fmt(format_args!(
            "par1 does not support {what} yet"
        )))
    };

    if props.content_defined_chunking().is_some() {
        return nyi("content-defined chunking");
    }

    if props.file_encryption_properties().is_some() {
        return nyi("encryption");
    }

    Ok(())
}

/// Converts `parquet`'s `WriterProperties` for a file of `schema`, resolving
/// each setting for every leaf column.
///
/// When `props.writer_version()` is `PARQUET_2_0`, compatibility hooks preserve
/// `parquet`'s `FileMetaData.version = 2` and legacy v2 fallback encoding
/// defaults (`RLE` / `DELTA_BINARY_PACKED` / `DELTA_BYTE_ARRAY`) for columns
/// without an explicit encoding override.
///
/// # Errors
///
/// Returns [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI) for content-defined chunking and encryption
/// settings; `write_batch_size` is dropped.
pub fn write_options_from_parquet(
    props: &pq::WriterProperties,
    schema: &pqt::SchemaDescriptor,
) -> Result<WriteOptions> {
    write_options_from_parquet_for(props, schema.columns().iter().map(|c| c.path()))
}

/// [`write_options_from_parquet`] resolving the leaf columns at `paths`.
pub(crate) fn write_options_from_parquet_for<'a>(
    props: &pq::WriterProperties,
    paths: impl IntoIterator<Item = &'a pqt::ColumnPath>,
) -> Result<WriteOptions> {
    check_supported(props)?;

    let is_v2 = props.writer_version() == pq::WriterVersion::PARQUET_2_0;
    let mut opts = WriteOptions::new()
        .with_data_page_version(data_page_version_from_parquet(props.writer_version()))
        .with_data_page_bytes(props.data_page_size_limit())
        .with_dictionary_page_bytes(props.dictionary_page_size_limit())
        .with_data_page_rows(props.data_page_row_count_limit())
        .with_page_v2_compression_ratio_threshold(props.data_page_v2_compression_ratio_threshold())
        .with_max_row_group_rows(props.max_row_group_row_count())
        .with_max_row_group_bytes(props.max_row_group_bytes())
        .with_bloom_filter_position(bloom_filter_position_from_parquet(
            props.bloom_filter_position(),
        ))
        .with_bloom_filter_for_dictionary(props.bloom_filter_for_dictionary_encoded_chunks())
        .with_created_by(props.created_by().to_string())
        .with_offset_index(!props.offset_index_disabled())
        .with_column_index_truncate_length(props.column_index_truncate_length())
        .with_statistics_truncate_length(props.statistics_truncate_length())
        .with_coerce_types(props.coerce_types())
        .with_row_group_distinct_counts(props.write_row_group_number_distinct_values())
        .with_write_path_in_schema(props.write_path_in_schema());
    par1_writer::compat::set_options(
        par1_arrow::writer::compat::options_mut(&mut opts),
        par1_writer::compat::CompatOptions {
            file_version: props.writer_version().as_num(),
            legacy_v2_default_encodings: is_v2,
        },
    );

    if let Some(kvs) = props.key_value_metadata() {
        opts = opts.with_key_value_metadata(kvs.iter().map(key_value_from_parquet));
    }
    if let Some(cols) = props.sorting_columns() {
        opts = opts.with_sorting_columns(cols.iter().map(sorting_column_from_parquet).collect());
    }

    for path in paths {
        let col = column_path_from_parquet(path);
        let mut col_opts = ColumnOptions::new()
            .with_compression(compression_from_parquet(props.compression(path))?)
            .with_dictionary(props.dictionary_enabled(path))
            .with_dictionary_page_bytes(props.column_dictionary_page_size_limit(path))
            .with_data_page_bytes(props.column_data_page_size_limit(path))
            .with_data_page_rows(props.column_data_page_row_count_limit(path))
            .with_page_header_statistics(props.write_page_header_statistics(path))
            .with_page_v2_compression_ratio_threshold(
                props.column_data_page_v2_compression_ratio_threshold(path),
            );

        if let Some(encoding) = props.encoding(path) {
            col_opts = col_opts.with_encoding(encoding_from_parquet(encoding));
        }

        // An explicit `Page` would override a disabled offset index; leaving it
        // unset resolves to the same default without flipping `offset_index()`.
        let statistics = statistics_level_from_parquet(props.statistics_enabled(path));
        if statistics != DEFAULT_STATISTICS_LEVEL {
            col_opts = col_opts.with_statistics(statistics);
        }

        if let Some(bloom) = props.bloom_filter_properties(path) {
            col_opts = col_opts.with_bloom_filter(Some(bloom_filter_options_from_parquet(bloom)?));
        }

        if let Some(delta) = props.delta_binary_packed_encoder_options(path) {
            col_opts =
                col_opts.with_delta_binary_packed(delta_binary_packed_options_from_parquet(delta)?);
        }

        opts = opts.with_column(col, col_opts);
    }

    opts.validate()?;
    Ok(opts)
}

/// Converts [`WriteOptions`] to `parquet`'s `WriterProperties` for a file of
/// `schema`, resolving each setting for every leaf column.
///
/// The result has `parquet`'s default `write_batch_size`, and neither
/// content-defined chunking nor encryption.
///
/// # Errors
///
/// Returns an error if `options` fails validation or contains a setting that
/// `parquet` cannot represent.
pub fn write_options_to_parquet(
    options: &WriteOptions,
    schema: &pqt::SchemaDescriptor,
) -> Result<pq::WriterProperties> {
    options.validate()?;

    let kvs = options.key_value_metadata();
    let sorting = options.sorting_columns();
    let mut b = pq::WriterProperties::builder()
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
        let col = column.path();
        let path = &column_path_from_parquet(col);

        if let Some(encoding) = options.column_encoding(path) {
            b = b.set_column_encoding(col.clone(), encoding_to_parquet(encoding));
        }

        let statistics = statistics_level_to_parquet(options.column_statistics(path));
        if statistics != pq::DEFAULT_STATISTICS_ENABLED {
            b = b.set_column_statistics_enabled(col.clone(), statistics);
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
