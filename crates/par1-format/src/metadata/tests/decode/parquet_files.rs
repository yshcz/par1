//! Files written by `parquet`, decoded natively and by `parquet`'s reader.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, Fields, Schema, TimeUnit as ArrowTimeUnit};
use arrow::util::data_gen::create_random_batch;
use bytes::Bytes;
use parquet::arrow::ArrowWriter;
use parquet::basic as pq;
use parquet::file::metadata as pqm;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::schema::types::ColumnPath as PqColumnPath;

use super::*;
use crate::metadata::tests::fixtures::{
    compare_chunk_fields, compare_column_index, compare_offset_index, footer_of,
    native_root_from_parquet,
};
use crate::metadata::*;
use crate::schema::ColumnDescriptor;
use crate::statistics::Statistics;
use crate::types::PhysicalType;

fn arrow_schema() -> Arc<Schema> {
    let entries = Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Field::new("keys", DataType::Utf8, false),
            Field::new("values", DataType::Int64, true),
        ])),
        false,
    );
    Arc::new(Schema::new(vec![
        Field::new("bool", DataType::Boolean, true),
        Field::new("i8", DataType::Int8, true),
        Field::new("i32", DataType::Int32, false),
        Field::new("i64", DataType::Int64, true),
        Field::new("u32", DataType::UInt32, true),
        Field::new("u64", DataType::UInt64, true),
        Field::new("f16", DataType::Float16, true),
        Field::new("f32", DataType::Float32, true),
        Field::new("f64", DataType::Float64, true),
        Field::new("utf8", DataType::Utf8, true),
        Field::new("binary", DataType::Binary, true),
        Field::new("fixed", DataType::FixedSizeBinary(16), true),
        Field::new("date", DataType::Date32, true),
        Field::new(
            "time_ms",
            DataType::Time32(ArrowTimeUnit::Millisecond),
            true,
        ),
        Field::new("time_ns", DataType::Time64(ArrowTimeUnit::Nanosecond), true),
        Field::new(
            "ts_us",
            DataType::Timestamp(ArrowTimeUnit::Microsecond, Some("UTC".into())),
            true,
        ),
        Field::new(
            "ts_ns",
            DataType::Timestamp(ArrowTimeUnit::Nanosecond, None),
            true,
        ),
        Field::new("dec9", DataType::Decimal128(9, 2), true),
        Field::new("dec30", DataType::Decimal128(30, 5), true),
        Field::new(
            "dict",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
        Field::new(
            "list",
            DataType::List(Arc::new(Field::new_list_field(DataType::Int32, true))),
            true,
        ),
        Field::new(
            "struct",
            DataType::Struct(Fields::from(vec![
                Field::new("a", DataType::Int32, true),
                Field::new("b", DataType::Utf8, false),
            ])),
            true,
        ),
        Field::new("map", DataType::Map(Arc::new(entries), false), true),
    ]))
}

/// Files written by `ArrowWriter` with a spread of properties.
pub(super) fn parquet_files() -> Vec<Vec<u8>> {
    let schema = arrow_schema();
    let base = || {
        WriterProperties::builder()
            .set_max_row_group_row_count(Some(300))
            .set_data_page_row_count_limit(64)
            .set_write_batch_size(64)
    };
    let kv = vec![
        pqm::KeyValue::new("k".to_string(), "v".to_string()),
        pqm::KeyValue::new("empty".to_string(), None),
    ];
    let properties = vec![
        (WriterProperties::builder().build(), 0.2),
        (
            base()
                .set_statistics_enabled(EnabledStatistics::None)
                .build(),
            0.2,
        ),
        (
            base()
                .set_statistics_enabled(EnabledStatistics::Chunk)
                .build(),
            0.5,
        ),
        (
            base()
                .set_statistics_enabled(EnabledStatistics::Page)
                .set_bloom_filter_enabled(true)
                .set_key_value_metadata(Some(kv))
                .set_created_by("a test writer".to_string())
                .set_sorting_columns(Some(vec![pqm::SortingColumn {
                    column_idx: 2,
                    descending: true,
                    nulls_first: false,
                }]))
                .build(),
            0.1,
        ),
        (
            base()
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_dictionary_enabled(false)
                .set_statistics_truncate_length(Some(3))
                .set_column_index_truncate_length(Some(2))
                .set_column_encoding(PqColumnPath::from("i64"), pq::Encoding::DELTA_BINARY_PACKED)
                .build(),
            0.3,
        ),
        (
            base()
                .set_write_path_in_schema(false)
                .set_write_page_header_statistics(true)
                .set_coerce_types(true)
                .build(),
            0.95,
        ),
    ];
    properties
        .into_iter()
        .map(|(props, nulls)| {
            let batch = create_random_batch(Arc::clone(&schema), 700, nulls, 0.5).unwrap();
            let mut out = Vec::new();
            let mut writer = ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
            writer.write(&batch).unwrap();
            writer.close().unwrap();
            out
        })
        .collect()
}

fn compare_statistics(n: &Statistics, d: &parquet::file::statistics::Statistics, t: PhysicalType) {
    assert_eq!(n.min_bytes(), d.min_bytes_opt());
    assert_eq!(n.max_bytes(), d.max_bytes_opt());
    assert_eq!(n.null_count(), d.null_count_opt());
    assert_eq!(n.distinct_count(), d.distinct_count_opt());
    if matches!(
        t,
        PhysicalType::FLOAT | PhysicalType::DOUBLE | PhysicalType::FIXED_LEN_BYTE_ARRAY
    ) {
        assert_eq!(n.nan_count(), d.nan_count_opt());
    }
    assert_eq!(n.min_is_exact(), d.min_is_exact());
    assert_eq!(n.max_is_exact(), d.max_is_exact());
    if n.min().is_some() || n.max().is_some() {
        assert_eq!(
            !n.min_max_encoding().writes_current(),
            d.is_min_max_deprecated()
        );
    }
}

fn compare_chunk(n: ColumnChunkRef<'_>, d: &pqm::ColumnChunkMetaData, leaf: &ColumnDescriptor) {
    let t = leaf.physical_type();
    assert_eq!(d.column_type() as i32, i32::from(t));
    assert_eq!(d.column_path().parts(), leaf.path().parts());
    compare_chunk_fields(n, d);
    match (n.statistics(), d.statistics()) {
        (Some(n), Some(d)) => compare_statistics(n, d, t),
        (None, None) => {}
        (n, d) => panic!("{n:?} != {d:?}"),
    }
}

/// Decodes `file` with both crates and compares every field.
fn compare_with_parquet(file: &[u8]) -> (usize, usize) {
    let ours = decode(file);
    let options = pqm::ParquetMetaDataOptions::new().with_encoding_stats_as_mask(false);
    let theirs = pqm::ParquetMetaDataReader::new()
        .with_page_index_policy(pqm::PageIndexPolicy::Optional)
        .with_metadata_options(Some(options))
        .parse_and_finish(&Bytes::copy_from_slice(file))
        .unwrap();

    let footer = ours.footer();
    let (n, d) = (footer.properties(), theirs.file_metadata());
    assert_eq!(n.version(), d.version());
    assert_eq!(n.num_rows(), d.num_rows());
    assert_eq!(n.created_by(), d.created_by());
    assert_eq!(
        n.key_value_metadata()
            .map(|kv| kv.iter().map(|p| (p.key(), p.value())).collect::<Vec<_>>()),
        d.key_value_metadata().map(|kv| kv
            .iter()
            .map(|p| (p.key.as_str(), p.value.as_deref()))
            .collect())
    );
    assert_eq!(
        *footer.schema().root(),
        native_root_from_parquet(d.schema())
    );
    assert_eq!(
        n.column_orders().map(|o| format!("{o:?}")),
        d.column_orders().map(|o| format!("{o:?}"))
    );

    assert_eq!(footer.num_row_groups(), theirs.num_row_groups());
    let (mut column_indexes, mut offset_indexes) = (0, 0);
    let page_index = theirs.page_index();
    for (rg, (n, d)) in footer
        .row_groups()
        .iter()
        .zip(theirs.row_groups())
        .enumerate()
    {
        assert_eq!(n.num_rows(), d.num_rows());
        assert_eq!(n.total_byte_size(), d.total_byte_size());
        assert_eq!(n.compressed_size(), d.compressed_size());
        assert_eq!(n.file_offset(), d.file_offset());
        assert_eq!(n.ordinal().map(i32::from), d.ordinal());
        assert_eq!(
            n.sorting_columns().map(|s| s
                .iter()
                .map(|c| (c.column_idx(), c.descending(), c.nulls_first()))
                .collect::<Vec<_>>()),
            d.sorting_columns().map(|s| s
                .iter()
                .map(|c| (c.column_idx, c.descending, c.nulls_first))
                .collect())
        );
        assert_eq!(n.num_columns(), d.num_columns());
        for (col, (nc, dc)) in n.chunks().zip(d.columns()).enumerate() {
            compare_chunk(nc, dc, footer.schema().column(col));

            let ci = ours.page_indexes().column_index(rg, col);
            let theirs_ci = page_index.and_then(|p| p.column_index(rg, col));
            match (ci, theirs_ci) {
                (Some(n), Some(d)) => {
                    compare_column_index(n, d);
                    column_indexes += 1;
                }
                (None, None) => {}
                (n, d) => panic!("row group {rg}, column {col}: {n:?} != {d:?}"),
            }

            let oi = ours.page_indexes().offset_index(rg, col);
            let theirs_oi = page_index.and_then(|p| p.offset_index(rg, col));
            match (oi, theirs_oi) {
                (Some(n), Some(d)) => {
                    compare_offset_index(n, d);
                    offset_indexes += 1;
                }
                (None, None) => {}
                (None, Some(d)) if d.page_locations().is_empty() => {}
                (n, d) => panic!("row group {rg}, column {col}: {n:?} != {d:?}"),
            }
        }
    }
    (column_indexes, offset_indexes)
}

#[test]
fn files_written_by_parquet_match_its_reader() {
    let (mut column_indexes, mut offset_indexes) = (0, 0);
    for (i, file) in parquet_files().iter().enumerate() {
        let result = catch_unwind(AssertUnwindSafe(|| compare_with_parquet(file)));
        let (c, o) = result.unwrap_or_else(|_| panic!("file {i}"));
        column_indexes += c;
        offset_indexes += o;

        let location = locate_footer(&file[file.len() - 100..], file.len() as u64).unwrap();
        let metadata = footer_of(file);
        assert_eq!(location.metadata_len(), metadata.len());
        assert_eq!(
            location.metadata_range().end,
            file.len() as u64 - FOOTER_TAIL_LEN as u64
        );
        let start = location.metadata_offset() as usize;
        assert_eq!(&file[start..start + metadata.len()], metadata);
        assert_eq!(location.metadata_in(file), Some(metadata));
    }
    assert!(
        column_indexes > 100 && offset_indexes > 200,
        "{column_indexes} column indexes, {offset_indexes} offset indexes"
    );
}
