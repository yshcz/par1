//! Writer properties of `par1_arrow::writer::properties` and
//! `parquet::file::properties`.
//!
//! Neither crate lists the columns that have settings of their own: both
//! answer for a column only through accessors that take its path. A
//! conversion therefore takes the schema whose leaf columns it resolves, and
//! sets every per-column setting of every leaf explicitly; the file-wide
//! values come from the accessors without a path. Afterwards every accessor
//! returns, for every leaf column of the schema and without a path, what the
//! source's returned. A path that is not a leaf of the schema gets the
//! target's defaults for the settings without a file-wide accessor (encoding,
//! compression, dictionary, statistics, page header statistics, bloom filter,
//! `DELTA_BINARY_PACKED` layout).
//!
//! The setters cannot panic on what a source holds: both crates' builders
//! check the same rules. A conversion costs O(leaves): about a dozen accessor
//! calls per leaf, each hashing the path, and as many setter calls, each
//! cloning it.
//!
//! # What does not convert
//!
//! - `parquet`'s `write_batch_size`: par1 has none and never read it; it
//!   is dropped, and the conversion to `parquet` leaves its default.
//! - `parquet`'s content-defined chunking and encryption, which par1
//!   does not implement: [`writer_properties_from_parquet`] returns
//!   [`ParquetError::NYI`] for them.
//! - What a builder remembers beyond the accessors, which
//!   `into_builder` would carry on: a request to disable the offset index
//!   that page statistics overrode is not repeated (`offset_index_disabled()`
//!   is `false` either way), and the NDV of every bloom filter is set
//!   explicitly, so a later `set_max_row_group_row_count` on the converted
//!   properties' builder no longer resizes a filter whose NDV followed it.
//! - `created_by` is copied: properties converted from `parquet`'s defaults
//!   keep `parquet`'s `parquet-rs version 60.2.0`, and the reverse keeps
//!   par1's text.

use par1_arrow::writer::properties::{
    BloomFilterPosition, BloomFilterProperties, DEFAULT_STATISTICS_ENABLED,
    DeltaBinaryPackedEncoderOptions, EnabledStatistics, WriterProperties, WriterVersion,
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

/// Converts a format version to `parquet`'s.
pub fn writer_version_to_parquet(v: WriterVersion) -> pq::WriterVersion {
    match v {
        WriterVersion::PARQUET_1_0 => pq::WriterVersion::PARQUET_1_0,
        WriterVersion::PARQUET_2_0 => pq::WriterVersion::PARQUET_2_0,
    }
}

/// Converts a format version from `parquet`'s.
pub fn writer_version_from_parquet(v: pq::WriterVersion) -> WriterVersion {
    match v {
        pq::WriterVersion::PARQUET_1_0 => WriterVersion::PARQUET_1_0,
        pq::WriterVersion::PARQUET_2_0 => WriterVersion::PARQUET_2_0,
    }
}

/// Converts a statistics level to `parquet`'s.
pub fn enabled_statistics_to_parquet(s: EnabledStatistics) -> pq::EnabledStatistics {
    match s {
        EnabledStatistics::None => pq::EnabledStatistics::None,
        EnabledStatistics::Chunk => pq::EnabledStatistics::Chunk,
        EnabledStatistics::Page => pq::EnabledStatistics::Page,
    }
}

/// Converts a statistics level from `parquet`'s.
pub fn enabled_statistics_from_parquet(s: pq::EnabledStatistics) -> EnabledStatistics {
    match s {
        pq::EnabledStatistics::None => EnabledStatistics::None,
        pq::EnabledStatistics::Chunk => EnabledStatistics::Chunk,
        pq::EnabledStatistics::Page => EnabledStatistics::Page,
    }
}

/// Converts a bloom filter position to `parquet`'s.
pub fn bloom_filter_position_to_parquet(p: BloomFilterPosition) -> pq::BloomFilterPosition {
    match p {
        BloomFilterPosition::AfterRowGroup => pq::BloomFilterPosition::AfterRowGroup,
        BloomFilterPosition::End => pq::BloomFilterPosition::End,
    }
}

/// Converts a bloom filter position from `parquet`'s.
pub fn bloom_filter_position_from_parquet(p: pq::BloomFilterPosition) -> BloomFilterPosition {
    match p {
        pq::BloomFilterPosition::AfterRowGroup => BloomFilterPosition::AfterRowGroup,
        pq::BloomFilterPosition::End => BloomFilterPosition::End,
    }
}

/// Converts the sizes of a bloom filter to `parquet`'s. Fails only for an
/// `fpp` outside `(0.0, 1.0)`, which neither crate holds.
pub fn bloom_filter_properties_to_parquet(
    b: &BloomFilterProperties,
) -> Result<pq::BloomFilterProperties> {
    pq::BloomFilterProperties::builder()
        .with_fpp(b.fpp())
        .with_max_ndv(b.ndv())
        .try_build()
        .map_err(error_from_parquet)
}

/// Converts the sizes of a bloom filter from `parquet`'s. Fails only for an
/// `fpp` outside `(0.0, 1.0)`, which neither crate holds.
pub fn bloom_filter_properties_from_parquet(
    b: &pq::BloomFilterProperties,
) -> Result<BloomFilterProperties> {
    BloomFilterProperties::builder()
        .with_fpp(b.fpp())
        .with_max_ndv(b.ndv())
        .try_build()
}

/// Converts a `DELTA_BINARY_PACKED` layout to `parquet`'s. Fails only for a
/// layout that neither crate holds.
pub fn delta_binary_packed_encoder_options_to_parquet(
    o: DeltaBinaryPackedEncoderOptions,
) -> Result<pq::DeltaBinaryPackedEncoderOptions> {
    pq::DeltaBinaryPackedEncoderOptions::try_new(o.block_size(), o.mini_blocks_per_block())
        .map_err(error_from_parquet)
}

/// Converts a `DELTA_BINARY_PACKED` layout from `parquet`'s. Fails only for a
/// layout that neither crate holds.
pub fn delta_binary_packed_encoder_options_from_parquet(
    o: pq::DeltaBinaryPackedEncoderOptions,
) -> Result<DeltaBinaryPackedEncoderOptions> {
    DeltaBinaryPackedEncoderOptions::try_new(o.block_size(), o.mini_blocks_per_block())
}

/// Returns [`ParquetError::NYI`] for settings of `props` that par1 does
/// not implement, with the messages its writer returned for them.
fn check_supported(props: &pq::WriterProperties) -> Result<()> {
    let nyi = |what: &str| {
        Err(ParquetError::NYI(format!(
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

/// Converts `parquet`'s writer properties for a file of `schema`, resolving
/// each setting for every leaf column (see the [module](self)).
///
/// Returns [`ParquetError::NYI`] for content-defined chunking and for
/// encryption settings; `write_batch_size` is dropped.
pub fn writer_properties_from_parquet(
    props: &pq::WriterProperties,
    schema: &pqt::SchemaDescriptor,
) -> Result<WriterProperties> {
    writer_properties_from_parquet_for(props, schema.columns().iter().map(|c| c.path()))
}

/// [`writer_properties_from_parquet`] resolving the leaf columns at `paths`.
pub(crate) fn writer_properties_from_parquet_for<'a>(
    props: &pq::WriterProperties,
    paths: impl IntoIterator<Item = &'a pqt::ColumnPath>,
) -> Result<WriterProperties> {
    check_supported(props)?;

    let mut b = WriterProperties::builder()
        .set_writer_version(writer_version_from_parquet(props.writer_version()))
        .set_data_page_size_limit(props.data_page_size_limit())
        .set_dictionary_page_size_limit(props.dictionary_page_size_limit())
        .set_data_page_row_count_limit(props.data_page_row_count_limit())
        .set_data_page_v2_compression_ratio_threshold(
            props.data_page_v2_compression_ratio_threshold(),
        )
        .set_max_row_group_row_count(props.max_row_group_row_count())
        .set_max_row_group_bytes(props.max_row_group_bytes())
        .set_bloom_filter_position(bloom_filter_position_from_parquet(
            props.bloom_filter_position(),
        ))
        .set_bloom_filter_for_dictionary_encoded_chunks(
            props.bloom_filter_for_dictionary_encoded_chunks(),
        )
        .set_created_by(props.created_by().to_string())
        .set_offset_index_disabled(props.offset_index_disabled())
        .set_key_value_metadata(
            props
                .key_value_metadata()
                .map(|kv| kv.iter().map(key_value_from_parquet).collect()),
        )
        .set_sorting_columns(
            props
                .sorting_columns()
                .map(|c| c.iter().map(sorting_column_from_parquet).collect()),
        )
        .set_column_index_truncate_length(props.column_index_truncate_length())
        .set_statistics_truncate_length(props.statistics_truncate_length())
        .set_coerce_types(props.coerce_types())
        .set_write_row_group_number_distinct_values(props.write_row_group_number_distinct_values())
        .set_write_path_in_schema(props.write_path_in_schema());

    for path in paths {
        let col = column_path_from_parquet(path);

        if let Some(encoding) = props.encoding(path) {
            b = b.set_column_encoding(col.clone(), encoding_from_parquet(encoding));
        }

        // An explicit `Page` would make the build override a disabled offset
        // index, which the source did not do if it reports it disabled; left
        // unset, the column resolves to the same default.
        let statistics = enabled_statistics_from_parquet(props.statistics_enabled(path));
        if statistics != DEFAULT_STATISTICS_ENABLED {
            b = b.set_column_statistics_enabled(col.clone(), statistics);
        }

        if let Some(bloom) = props.bloom_filter_properties(path) {
            b = b.set_column_bloom_filter_properties(
                col.clone(),
                bloom_filter_properties_from_parquet(bloom)?,
            );
        }

        if let Some(delta) = props.delta_binary_packed_encoder_options(path) {
            b = b.set_column_delta_binary_packed_encoder_options(
                col.clone(),
                delta_binary_packed_encoder_options_from_parquet(delta)?,
            );
        }

        b = b
            .set_column_compression(
                col.clone(),
                compression_from_parquet(props.compression(path))?,
            )
            .set_column_dictionary_enabled(col.clone(), props.dictionary_enabled(path))
            .set_column_dictionary_page_size_limit(
                col.clone(),
                props.column_dictionary_page_size_limit(path),
            )
            .set_column_data_page_size_limit(col.clone(), props.column_data_page_size_limit(path))
            .set_column_data_page_row_count_limit(
                col.clone(),
                props.column_data_page_row_count_limit(path),
            )
            .set_column_write_page_header_statistics(
                col.clone(),
                props.write_page_header_statistics(path),
            )
            .set_column_data_page_v2_compression_ratio_threshold(
                col,
                props.column_data_page_v2_compression_ratio_threshold(path),
            );
    }

    Ok(b.build())
}

/// Converts writer properties to `parquet`'s for a file of `schema`,
/// resolving each setting for every leaf column (see the [module](self)).
///
/// The result has `parquet`'s default `write_batch_size`, and neither
/// content-defined chunking nor encryption.
pub fn writer_properties_to_parquet(
    props: &WriterProperties,
    schema: &pqt::SchemaDescriptor,
) -> Result<pq::WriterProperties> {
    let mut b = pq::WriterProperties::builder()
        .set_writer_version(writer_version_to_parquet(props.writer_version()))
        .set_data_page_size_limit(props.data_page_size_limit())
        .set_dictionary_page_size_limit(props.dictionary_page_size_limit())
        .set_data_page_row_count_limit(props.data_page_row_count_limit())
        .set_data_page_v2_compression_ratio_threshold(
            props.data_page_v2_compression_ratio_threshold(),
        )
        .set_max_row_group_row_count(props.max_row_group_row_count())
        .set_max_row_group_bytes(props.max_row_group_bytes())
        .set_bloom_filter_position(bloom_filter_position_to_parquet(
            props.bloom_filter_position(),
        ))
        .set_bloom_filter_for_dictionary_encoded_chunks(
            props.bloom_filter_for_dictionary_encoded_chunks(),
        )
        .set_created_by(props.created_by().to_string())
        .set_offset_index_disabled(props.offset_index_disabled())
        .set_key_value_metadata(
            props
                .key_value_metadata()
                .map(|kv| kv.iter().map(key_value_to_parquet).collect()),
        )
        .set_sorting_columns(
            props
                .sorting_columns()
                .map(|c| c.iter().copied().map(sorting_column_to_parquet).collect()),
        )
        .set_column_index_truncate_length(props.column_index_truncate_length())
        .set_statistics_truncate_length(props.statistics_truncate_length())
        .set_coerce_types(props.coerce_types())
        .set_write_row_group_number_distinct_values(props.write_row_group_number_distinct_values())
        .set_write_path_in_schema(props.write_path_in_schema());

    for column in schema.columns() {
        let col = column.path();
        let path = &column_path_from_parquet(col);

        if let Some(encoding) = props.encoding(path) {
            b = b.set_column_encoding(col.clone(), encoding_to_parquet(encoding));
        }

        // As in `writer_properties_from_parquet_for`.
        let statistics = enabled_statistics_to_parquet(props.statistics_enabled(path));
        if statistics != pq::DEFAULT_STATISTICS_ENABLED {
            b = b.set_column_statistics_enabled(col.clone(), statistics);
        }

        if let Some(bloom) = props.bloom_filter_properties(path) {
            b = b.set_column_bloom_filter_properties(
                col.clone(),
                bloom_filter_properties_to_parquet(bloom)?,
            );
        }

        if let Some(delta) = props.delta_binary_packed_encoder_options(path) {
            b = b.set_column_delta_binary_packed_encoder_options(
                col.clone(),
                delta_binary_packed_encoder_options_to_parquet(delta)?,
            );
        }

        b = b
            .set_column_compression(
                col.clone(),
                compression_to_parquet(props.compression(path))?,
            )
            .set_column_dictionary_enabled(col.clone(), props.dictionary_enabled(path))
            .set_column_dictionary_page_size_limit(
                col.clone(),
                props.column_dictionary_page_size_limit(path),
            )
            .set_column_data_page_size_limit(col.clone(), props.column_data_page_size_limit(path))
            .set_column_data_page_row_count_limit(
                col.clone(),
                props.column_data_page_row_count_limit(path),
            )
            .set_column_write_page_header_statistics(
                col.clone(),
                props.write_page_header_statistics(path),
            )
            .set_column_data_page_v2_compression_ratio_threshold(
                col.clone(),
                props.column_data_page_v2_compression_ratio_threshold(path),
            );
    }

    Ok(b.build())
}
