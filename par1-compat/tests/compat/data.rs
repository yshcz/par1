//! Arrow batches and `parquet` writer properties for the writer tests, and
//! reading files back with `parquet`'s reader.

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::*;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::file::metadata::{
    KeyValue, PageIndexPolicy, ParquetMetaData, ParquetMetaDataOptions, ParquetMetaDataReader,
    SortingColumn,
};
use parquet::file::properties::{
    BloomFilterPosition, EnabledStatistics, WriterProperties, WriterVersion,
};
use parquet::file::statistics::{Statistics, ValueStatistics};
use parquet::schema::types::ColumnPath;

use crate::generate::Rng;

/// A schema of flat and nested columns of most types.
pub fn schema() -> SchemaRef {
    let item = Arc::new(Field::new("item", DataType::Int32, true));
    Arc::new(Schema::new(vec![
        Field::new("i32", DataType::Int32, true),
        Field::new("i64", DataType::Int64, false),
        Field::new("f32", DataType::Float32, true),
        Field::new("f64", DataType::Float64, true),
        Field::new("bool", DataType::Boolean, true),
        Field::new("utf8", DataType::Utf8, true),
        Field::new("bin", DataType::LargeBinary, true),
        Field::new("date", DataType::Date32, true),
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into())),
            true,
        ),
        Field::new("dec", DataType::Decimal128(10, 2), true),
        Field::new("fixed", DataType::FixedSizeBinary(4), true),
        Field::new("list", DataType::List(item), true),
        Field::new(
            "struct",
            DataType::Struct(Fields::from(vec![
                Field::new("a", DataType::Int32, true),
                Field::new("b", DataType::Utf8, true),
            ])),
            true,
        ),
        Field::new_dictionary("dict", DataType::Int32, DataType::Utf8, true),
    ]))
}

/// The leaf paths of [`schema`], for per-column settings.
pub fn leaf_paths() -> Vec<ColumnPath> {
    let paths: &[&[&str]] = &[
        &["i32"],
        &["i64"],
        &["f32"],
        &["f64"],
        &["bool"],
        &["utf8"],
        &["bin"],
        &["date"],
        &["ts"],
        &["dec"],
        &["fixed"],
        &["list", "list", "item"],
        &["struct", "a"],
        &["struct", "b"],
        &["dict"],
    ];
    paths
        .iter()
        .map(|p| ColumnPath::new(p.iter().map(ToString::to_string).collect()))
        .collect()
}

fn nulls(rng: &mut Rng, n: usize, percent: u64) -> Option<NullBuffer> {
    Some((0..n).map(|_| !rng.chance(percent)).collect())
}

/// A batch of [`schema`] with `n` rows, about one in ten values null and
/// few distinct values in most columns, so that dictionaries pay off.
pub fn batch(schema: &SchemaRef, n: usize, rng: &mut Rng) -> RecordBatch {
    let small = |rng: &mut Rng| rng.below(50) as i64 - 10;
    let i32s: Int32Array = (0..n)
        .map(|_| (!rng.chance(10)).then(|| small(rng) as i32 * 1000 + rng.below(3) as i32))
        .collect();
    let i64s: Int64Array = (0..n).map(|_| Some(rng.i64())).collect();
    let f32s: Float32Array = (0..n)
        .map(|_| (!rng.chance(10)).then(|| small(rng) as f32 / 4.0))
        .collect();
    let f64s: Float64Array = (0..n)
        .map(|_| match rng.below(12) {
            0 => None,
            1 => Some(f64::NAN),
            _ => Some(rng.i64() as f64 / 1000.0),
        })
        .collect();
    let bools: BooleanArray = (0..n)
        .map(|_| (!rng.chance(10)).then(|| rng.chance(30)))
        .collect();
    let utf8: StringArray = (0..n)
        .map(|_| (!rng.chance(10)).then(|| format!("value number {}", small(rng))))
        .collect();
    let bin: LargeBinaryArray = (0..n)
        .map(|_| {
            let len = rng.below(20);
            (!rng.chance(10)).then(|| rng.bytes(len))
        })
        .collect();
    let dates: Date32Array = (0..n)
        .map(|_| (!rng.chance(10)).then(|| 19_000 + small(rng) as i32))
        .collect();
    let ts = TimestampMillisecondArray::from(
        (0..n)
            .map(|_| (!rng.chance(10)).then(|| 1_700_000_000_000 + rng.i64() % 1_000_000))
            .collect::<Vec<_>>(),
    )
    .with_timezone("UTC");
    let dec = Decimal128Array::from(
        (0..n)
            .map(|_| (!rng.chance(10)).then(|| i128::from(small(rng)) * 12_345))
            .collect::<Vec<_>>(),
    )
    .with_precision_and_scale(10, 2)
    .unwrap();
    let fixed = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        (0..n).map(|_| (!rng.chance(10)).then(|| vec![rng.below(4) as u8, 1, 2, 3])),
        4,
    )
    .unwrap();

    let lengths: Vec<usize> = (0..n).map(|_| rng.below(4)).collect();
    let items: Int32Array = (0..lengths.iter().sum::<usize>())
        .map(|_| (!rng.chance(10)).then(|| small(rng) as i32))
        .collect();
    let list = ListArray::new(
        Arc::new(Field::new("item", DataType::Int32, true)),
        OffsetBuffer::from_lengths(lengths),
        Arc::new(items),
        nulls(rng, n, 10),
    );

    let a: Int32Array = (0..n)
        .map(|_| (!rng.chance(10)).then(|| small(rng) as i32))
        .collect();
    let b: StringArray = (0..n)
        .map(|_| (!rng.chance(10)).then(|| format!("b{}", small(rng))))
        .collect();
    let DataType::Struct(fields) = schema.field(12).data_type().clone() else {
        unreachable!()
    };
    let structs = StructArray::new(
        fields,
        vec![Arc::new(a) as ArrayRef, Arc::new(b)],
        nulls(rng, n, 10),
    );

    let keys: Int32Array = (0..n)
        .map(|_| (!rng.chance(10)).then(|| rng.below(5) as i32))
        .collect();
    let values = StringArray::from(vec!["red", "green", "blue", "cyan", "magenta"]);
    let dict = DictionaryArray::new(keys, Arc::new(values));

    let columns: Vec<ArrayRef> = vec![
        Arc::new(i32s),
        Arc::new(i64s),
        Arc::new(f32s),
        Arc::new(f64s),
        Arc::new(bools),
        Arc::new(utf8),
        Arc::new(bin),
        Arc::new(dates),
        Arc::new(ts),
        Arc::new(dec),
        Arc::new(fixed),
        Arc::new(list),
        Arc::new(structs),
        Arc::new(dict),
    ];
    RecordBatch::try_new(Arc::clone(schema), columns).unwrap()
}

/// Random writer properties that both writers take, without a row group
/// byte limit (under which their row groups may split at other rows).
pub fn random_props(rng: &mut Rng) -> WriterProperties {
    let statistics = [
        EnabledStatistics::None,
        EnabledStatistics::Chunk,
        EnabledStatistics::Page,
    ];
    let compressions = [
        Compression::UNCOMPRESSED,
        Compression::SNAPPY,
        Compression::ZSTD(ZstdLevel::try_new(3).unwrap()),
        Compression::GZIP(GzipLevel::try_new(1).unwrap()),
        Compression::LZ4_RAW,
        Compression::BROTLI(BrotliLevel::try_new(1).unwrap()),
    ];
    let paths = leaf_paths();
    let mut b = WriterProperties::builder()
        .set_writer_version(*rng.pick(&[WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0]))
        .set_compression(*rng.pick(&compressions))
        .set_dictionary_enabled(rng.chance(70))
        .set_statistics_enabled(*rng.pick(&statistics))
        .set_max_row_group_row_count(*rng.pick(&[None, Some(700), Some(2_500)]))
        .set_data_page_row_count_limit(*rng.pick(&[20_000, 300]))
        .set_data_page_size_limit(*rng.pick(&[1 << 20, 4096]))
        .set_write_page_header_statistics(rng.chance(30))
        .set_statistics_truncate_length(*rng.pick(&[None, Some(4), Some(64)]))
        .set_column_index_truncate_length(*rng.pick(&[None, Some(3), Some(64)]))
        .set_coerce_types(rng.chance(50))
        .set_write_row_group_number_distinct_values(rng.chance(30))
        .set_offset_index_disabled(rng.chance(20))
        .set_bloom_filter_position(
            *rng.pick(&[BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End]),
        );
    if rng.chance(30) {
        b = b.set_bloom_filter_enabled(true).set_bloom_filter_fpp(0.01);
    }
    if rng.chance(30) {
        b = b.set_key_value_metadata(Some(vec![KeyValue::new("k".into(), "v".to_string())]));
    }
    if rng.chance(20) {
        b = b.set_sorting_columns(Some(vec![SortingColumn {
            column_idx: 1,
            descending: false,
            nulls_first: true,
        }]));
    }
    for _ in 0..rng.below(5) {
        let path = rng.pick(&paths).clone();
        b = match rng.below(5) {
            0 => b.set_column_statistics_enabled(path, *rng.pick(&statistics)),
            1 => b.set_column_dictionary_enabled(path, rng.chance(50)),
            2 => b.set_column_compression(path, *rng.pick(&compressions)),
            3 => b.set_column_bloom_filter_enabled(path, true),
            _ => b.set_column_data_page_row_count_limit(path, 1 + rng.below(500)),
        };
    }
    if rng.chance(30) {
        b = b
            .set_column_encoding(ColumnPath::from("i64"), Encoding::DELTA_BINARY_PACKED)
            .set_column_dictionary_enabled(ColumnPath::from("i64"), false)
            .set_column_encoding(ColumnPath::from("f64"), Encoding::BYTE_STREAM_SPLIT)
            .set_column_dictionary_enabled(ColumnPath::from("f64"), false);
    }
    b.build()
}

/// The batches `parquet`'s reader reads from `file`, concatenated.
pub fn read(file: &[u8]) -> RecordBatch {
    let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::copy_from_slice(file)).unwrap();
    let schema = Arc::clone(builder.schema());
    let batches: Vec<_> = builder.build().unwrap().collect::<Result<_, _>>().unwrap();
    arrow::compute::concat_batches(&schema, &batches).unwrap()
}

/// The metadata `parquet`'s reader decodes from `file`, with the page index
/// and the full page encoding stats, as the writers return them.
pub fn read_metadata(file: &[u8]) -> ParquetMetaData {
    ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Optional)
        .with_metadata_options(Some(
            ParquetMetaDataOptions::new().with_encoding_stats_as_mask(false),
        ))
        .parse_and_finish(&Bytes::copy_from_slice(file))
        .unwrap()
}

/// `stats` with the flags of whether min and max are (also) in the
/// deprecated fields as `parquet`'s reader decodes them: a writer knows
/// them (`parquet`'s returns them as the native writer does), the reader
/// infers both from whether the new fields are present.
fn statistics_as_read(stats: &Statistics) -> Statistics {
    let old_format = stats.is_min_max_deprecated()
        || (stats.min_bytes_opt().is_none() && stats.max_bytes_opt().is_none());
    macro_rules! rebuild {
        ($($variant:ident),*) => {
            match stats {
                $(Statistics::$variant(s) => Statistics::$variant(
                    ValueStatistics::new(
                        s.min_opt().cloned(),
                        s.max_opt().cloned(),
                        s.distinct_count(),
                        s.null_count_opt(),
                        old_format,
                    )
                    .with_nan_count(s.nan_count_opt())
                    .with_min_is_exact(s.min_is_exact())
                    .with_max_is_exact(s.max_is_exact()),
                ),)*
            }
        };
    }
    rebuild!(
        Boolean,
        Int32,
        Int64,
        Int96,
        Float,
        Double,
        ByteArray,
        FixedLenByteArray
    )
}

/// `metadata` as `parquet`'s reader decodes it from a file: see
/// [`statistics_as_read`].
pub fn as_read(metadata: &ParquetMetaData) -> ParquetMetaData {
    let mut b = metadata.clone().into_builder();
    let mut row_groups = b.take_row_groups();
    for row_group in &mut row_groups {
        for chunk in row_group.columns_mut() {
            if let Some(stats) = chunk.statistics() {
                let stats = statistics_as_read(stats);
                *chunk = chunk
                    .clone()
                    .into_builder()
                    .set_statistics(stats)
                    .build()
                    .unwrap();
            }
        }
    }
    b.set_row_groups(row_groups).build()
}

/// Asserts that `returned`, the metadata a writer returned, is what
/// `parquet`'s reader decodes from `file`.
pub fn assert_returned(returned: &ParquetMetaData, file: &[u8], what: &str) {
    assert_same_metadata(&as_read(returned), &read_metadata(file), what);
}

/// Asserts `a == b` part by part, for a readable failure.
pub fn assert_same_metadata(a: &ParquetMetaData, b: &ParquetMetaData, what: &str) {
    assert_eq!(
        a.file_metadata(),
        b.file_metadata(),
        "{what}: file metadata"
    );
    assert_eq!(a.num_row_groups(), b.num_row_groups(), "{what}");
    for (i, (x, y)) in a.row_groups().iter().zip(b.row_groups()).enumerate() {
        for (j, (cx, cy)) in x.columns().iter().zip(y.columns()).enumerate() {
            assert_eq!(cx, cy, "{what}: row group {i}, column {j}");
        }
        assert_eq!(x, y, "{what}: row group {i}");
    }
    match (a.page_index(), b.page_index()) {
        (None, None) => {}
        (Some(x), Some(y)) => {
            assert_eq!(x.has_column_indexes(), y.has_column_indexes(), "{what}");
            assert_eq!(x.has_offset_indexes(), y.has_offset_indexes(), "{what}");
            for (i, rg) in a.row_groups().iter().enumerate() {
                for j in 0..rg.num_columns() {
                    assert_eq!(
                        x.column_index(i, j),
                        y.column_index(i, j),
                        "{what}: column index {i}, {j}"
                    );
                    assert_eq!(
                        x.offset_index(i, j),
                        y.offset_index(i, j),
                        "{what}: offset index {i}, {j}"
                    );
                }
            }
        }
        (x, y) => panic!("{what}: page index {:?} vs {:?}", x.is_some(), y.is_some()),
    }
    assert!(a == b, "{what}: metadata differ");
}
