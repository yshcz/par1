//! Writer properties: after a generated sweep of builder calls on both
//! crates' builders, the converted properties answer every accessor, for
//! every leaf column and without a path, as the source does.

use par1_arrow::writer::properties::{
    BloomFilterPosition, BloomFilterProperties, DeltaBinaryPackedEncoderOptions, EnabledStatistics,
    WriterProperties, WriterPropertiesBuilder, WriterVersion,
};
use par1_compat::*;
use par1_format::metadata::{KeyValue, SortingColumn};
use par1_format::schema::ColumnPath;
use par1_format::types::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
use parquet::file::metadata as pqm;
use parquet::file::properties as pq;
use parquet::schema::parser::parse_message_type;
use parquet::schema::types as pqt;

use crate::generate::Rng;

const SCHEMA: &str = "
message m {
  required int32 a;
  optional binary b (STRING);
  optional group s {
    optional int64 a;
  }
  optional double c;
}";

/// The paths settings target: leaves, the group `s` and a path not in the
/// schema.
const PATHS: &[&[&str]] = &[&["a"], &["b"], &["s", "a"], &["c"], &["s"], &["x"]];

fn schema() -> pqt::SchemaDescriptor {
    pqt::SchemaDescriptor::new(std::sync::Arc::new(parse_message_type(SCHEMA).unwrap()))
}

fn path(i: usize) -> ColumnPath {
    ColumnPath::new(PATHS[i].iter().map(ToString::to_string).collect())
}

fn pq_path(i: usize) -> pqt::ColumnPath {
    column_path_to_parquet(&path(i))
}

/// Asserts that every accessor of `ours` agrees with `theirs`, without a
/// path and for every leaf of `schema`.
fn assert_same(
    ours: &WriterProperties,
    theirs: &pq::WriterProperties,
    schema: &pqt::SchemaDescriptor,
    context: &str,
) {
    macro_rules! same {
        ($($name:ident),* $(,)?) => {
            $(assert_eq!(ours.$name(), theirs.$name(), "{context}: {}", stringify!($name));)*
        };
    }
    same!(
        data_page_size_limit,
        dictionary_page_size_limit,
        data_page_row_count_limit,
        max_row_group_row_count,
        max_row_group_bytes,
        bloom_filter_for_dictionary_encoded_chunks,
        created_by,
        offset_index_disabled,
        column_index_truncate_length,
        statistics_truncate_length,
        coerce_types,
        write_row_group_number_distinct_values,
        write_path_in_schema,
    );
    assert_eq!(
        ours.data_page_v2_compression_ratio_threshold().to_bits(),
        theirs.data_page_v2_compression_ratio_threshold().to_bits(),
        "{context}"
    );
    assert_eq!(
        bloom_filter_position_to_parquet(ours.bloom_filter_position()),
        theirs.bloom_filter_position(),
        "{context}"
    );
    assert_eq!(
        writer_version_to_parquet(ours.writer_version()),
        theirs.writer_version(),
        "{context}"
    );
    assert_eq!(
        ours.key_value_metadata()
            .map(|kv| kv.iter().map(key_value_to_parquet).collect::<Vec<_>>())
            .as_ref(),
        theirs.key_value_metadata(),
        "{context}"
    );
    assert_eq!(
        ours.sorting_columns()
            .map(|c| c
                .iter()
                .copied()
                .map(sorting_column_to_parquet)
                .collect::<Vec<_>>())
            .as_ref(),
        theirs.sorting_columns(),
        "{context}"
    );

    for column in schema.columns() {
        let t = column.path();
        let o = &column_path_from_parquet(t);
        let context = format!("{context} at {o}");
        macro_rules! same_at {
            ($($name:ident),* $(,)?) => {
                $(assert_eq!(ours.$name(o), theirs.$name(t), "{context}: {}", stringify!($name));)*
            };
        }
        same_at!(
            column_data_page_size_limit,
            column_dictionary_page_size_limit,
            column_data_page_row_count_limit,
            dictionary_enabled,
            write_page_header_statistics,
        );
        assert_eq!(
            ours.column_data_page_v2_compression_ratio_threshold(o)
                .to_bits(),
            theirs
                .column_data_page_v2_compression_ratio_threshold(t)
                .to_bits(),
            "{context}"
        );
        assert_eq!(
            ours.delta_binary_packed_encoder_options(o)
                .map(|d| delta_binary_packed_encoder_options_to_parquet(d).unwrap()),
            theirs.delta_binary_packed_encoder_options(t),
            "{context}"
        );
        assert_eq!(
            ours.encoding(o).map(encoding_to_parquet),
            theirs.encoding(t),
            "{context}"
        );
        assert_eq!(
            compression_to_parquet(ours.compression(o)).unwrap(),
            theirs.compression(t),
            "{context}"
        );
        assert_eq!(
            enabled_statistics_to_parquet(ours.statistics_enabled(o)),
            theirs.statistics_enabled(t),
            "{context}"
        );
        assert_eq!(
            ours.bloom_filter_properties(o)
                .map(|b| (b.fpp().to_bits(), b.ndv())),
            theirs
                .bloom_filter_properties(t)
                .map(|b| (b.fpp().to_bits(), b.ndv())),
            "{context}"
        );
    }
}

/// A setter of both builders, file-wide or for the column `PATHS[col]`.
#[derive(Clone, Debug)]
enum Setting {
    WriterVersion(WriterVersion),
    MaxRowGroupRowCount(Option<usize>),
    MaxRowGroupBytes(Option<usize>),
    BloomFilterPosition(BloomFilterPosition),
    BloomForDictionary(bool),
    CreatedBy(&'static str),
    OffsetIndexDisabled(bool),
    KeyValueMetadata(Option<Vec<(&'static str, Option<&'static str>)>>),
    SortingColumns(Option<Vec<(i32, bool, bool)>>),
    ColumnIndexTruncateLength(Option<usize>),
    StatisticsTruncateLength(Option<usize>),
    CoerceTypes(bool),
    DistinctValues(bool),
    PathInSchema(bool),
    /// `parquet`'s only: dropped by the conversion.
    WriteBatchSize(usize),
    /// `build().into_builder()` on both.
    RoundTrip,
    // The settings below exist file-wide and per column.
    DataPageRowCountLimit(usize),
    V2Threshold(f64),
    Delta(usize, usize),
    Encoding(Encoding),
    Compression(Compression),
    DictionaryEnabled(bool),
    DictionaryPageSizeLimit(usize),
    DataPageSizeLimit(usize),
    StatisticsEnabled(EnabledStatistics),
    PageHeaderStatistics(bool),
    BloomEnabled(bool),
    BloomFpp(f64),
    BloomNdv(u64),
    BloomProperties(Option<f64>, Option<u64>),
}

type Builders = (WriterPropertiesBuilder, pq::WriterPropertiesBuilder);

/// Applies `setting` to both builders, for the column `col` if given and
/// the setting has a per-column setter.
fn apply((o, t): Builders, col: Option<usize>, setting: &Setting) -> Builders {
    macro_rules! both {
        ($file:ident, $column:ident, $ours:expr, $theirs:expr) => {
            match col {
                None => (o.$file($ours), t.$file($theirs)),
                Some(i) => (o.$column(path(i), $ours), t.$column(pq_path(i), $theirs)),
            }
        };
    }

    match setting.clone() {
        Setting::WriterVersion(v) => (
            o.set_writer_version(v),
            t.set_writer_version(writer_version_to_parquet(v)),
        ),
        Setting::MaxRowGroupRowCount(v) => (
            o.set_max_row_group_row_count(v),
            t.set_max_row_group_row_count(v),
        ),
        Setting::MaxRowGroupBytes(v) => {
            (o.set_max_row_group_bytes(v), t.set_max_row_group_bytes(v))
        }
        Setting::BloomFilterPosition(v) => (
            o.set_bloom_filter_position(v),
            t.set_bloom_filter_position(bloom_filter_position_to_parquet(v)),
        ),
        Setting::BloomForDictionary(v) => (
            o.set_bloom_filter_for_dictionary_encoded_chunks(v),
            t.set_bloom_filter_for_dictionary_encoded_chunks(v),
        ),
        Setting::CreatedBy(v) => (
            o.set_created_by(v.to_string()),
            t.set_created_by(v.to_string()),
        ),
        Setting::OffsetIndexDisabled(v) => (
            o.set_offset_index_disabled(v),
            t.set_offset_index_disabled(v),
        ),
        Setting::KeyValueMetadata(v) => {
            let ours: Option<Vec<KeyValue>> = v.as_ref().map(|kv| {
                kv.iter()
                    .map(|(k, v)| KeyValue::new((*k).to_string(), v.map(str::to_string)))
                    .collect()
            });
            let theirs: Option<Vec<pqm::KeyValue>> = ours
                .as_ref()
                .map(|kv| kv.iter().map(key_value_to_parquet).collect());
            (
                o.set_key_value_metadata(ours),
                t.set_key_value_metadata(theirs),
            )
        }
        Setting::SortingColumns(v) => {
            let ours = v.as_ref().map(|columns| {
                columns
                    .iter()
                    .map(|&(column_idx, descending, nulls_first)| SortingColumn {
                        column_idx,
                        descending,
                        nulls_first,
                    })
                    .collect::<Vec<_>>()
            });
            let theirs = ours
                .as_ref()
                .map(|c| c.iter().copied().map(sorting_column_to_parquet).collect());
            (o.set_sorting_columns(ours), t.set_sorting_columns(theirs))
        }
        Setting::ColumnIndexTruncateLength(v) => (
            o.set_column_index_truncate_length(v),
            t.set_column_index_truncate_length(v),
        ),
        Setting::StatisticsTruncateLength(v) => (
            o.set_statistics_truncate_length(v),
            t.set_statistics_truncate_length(v),
        ),
        Setting::CoerceTypes(v) => (o.set_coerce_types(v), t.set_coerce_types(v)),
        Setting::DistinctValues(v) => (
            o.set_write_row_group_number_distinct_values(v),
            t.set_write_row_group_number_distinct_values(v),
        ),
        Setting::PathInSchema(v) => (o.set_write_path_in_schema(v), t.set_write_path_in_schema(v)),
        Setting::WriteBatchSize(v) => (o, t.set_write_batch_size(v)),
        Setting::RoundTrip => (o.build().into_builder(), t.build().into_builder()),
        Setting::DataPageRowCountLimit(v) => both!(
            set_data_page_row_count_limit,
            set_column_data_page_row_count_limit,
            v,
            v
        ),
        Setting::V2Threshold(v) => both!(
            set_data_page_v2_compression_ratio_threshold,
            set_column_data_page_v2_compression_ratio_threshold,
            v,
            v
        ),
        Setting::Delta(block, mini) => {
            let ours = DeltaBinaryPackedEncoderOptions::try_new(block, mini).unwrap();
            let theirs = delta_binary_packed_encoder_options_to_parquet(ours).unwrap();
            both!(
                set_delta_binary_packed_encoder_options,
                set_column_delta_binary_packed_encoder_options,
                ours,
                theirs
            )
        }
        Setting::Encoding(v) => both!(set_encoding, set_column_encoding, v, encoding_to_parquet(v)),
        Setting::Compression(v) => both!(
            set_compression,
            set_column_compression,
            v,
            compression_to_parquet(v).unwrap()
        ),
        Setting::DictionaryEnabled(v) => {
            both!(set_dictionary_enabled, set_column_dictionary_enabled, v, v)
        }
        Setting::DictionaryPageSizeLimit(v) => both!(
            set_dictionary_page_size_limit,
            set_column_dictionary_page_size_limit,
            v,
            v
        ),
        Setting::DataPageSizeLimit(v) => both!(
            set_data_page_size_limit,
            set_column_data_page_size_limit,
            v,
            v
        ),
        Setting::StatisticsEnabled(v) => both!(
            set_statistics_enabled,
            set_column_statistics_enabled,
            v,
            enabled_statistics_to_parquet(v)
        ),
        Setting::PageHeaderStatistics(v) => both!(
            set_write_page_header_statistics,
            set_column_write_page_header_statistics,
            v,
            v
        ),
        Setting::BloomEnabled(v) => both!(
            set_bloom_filter_enabled,
            set_column_bloom_filter_enabled,
            v,
            v
        ),
        Setting::BloomFpp(v) => both!(set_bloom_filter_fpp, set_column_bloom_filter_fpp, v, v),
        Setting::BloomNdv(v) => both!(
            set_bloom_filter_max_ndv,
            set_column_bloom_filter_max_ndv,
            v,
            v
        ),
        Setting::BloomProperties(fpp, ndv) => {
            let mut ours = BloomFilterProperties::builder();
            if let Some(fpp) = fpp {
                ours = ours.with_fpp(fpp);
            }
            if let Some(ndv) = ndv {
                ours = ours.with_max_ndv(ndv);
            }
            let ours = ours.build();
            let theirs = bloom_filter_properties_to_parquet(&ours).unwrap();
            both!(
                set_bloom_filter_properties,
                set_column_bloom_filter_properties,
                ours,
                theirs
            )
        }
    }
}

fn encodings() -> Vec<Encoding> {
    #[expect(deprecated, reason = "BIT_PACKED is a valid fallback setting")]
    let bit_packed = Encoding::BIT_PACKED;
    vec![
        Encoding::PLAIN,
        Encoding::RLE,
        bit_packed,
        Encoding::DELTA_BINARY_PACKED,
        Encoding::DELTA_LENGTH_BYTE_ARRAY,
        Encoding::DELTA_BYTE_ARRAY,
        Encoding::BYTE_STREAM_SPLIT,
        Encoding::ALP,
    ]
}

fn compressions() -> Vec<Compression> {
    vec![
        Compression::UNCOMPRESSED,
        Compression::SNAPPY,
        Compression::GZIP(GzipLevel::try_new(9).unwrap()),
        Compression::LZO,
        Compression::BROTLI(BrotliLevel::default()),
        Compression::LZ4,
        Compression::ZSTD(ZstdLevel::try_new(-5).unwrap()),
        Compression::LZ4_RAW,
    ]
}

/// A random valid setting; per-column ones get a column half of the time.
fn random_setting(rng: &mut Rng) -> (Option<usize>, Setting) {
    let statistics = [
        EnabledStatistics::None,
        EnabledStatistics::Chunk,
        EnabledStatistics::Page,
    ];
    let bool = |rng: &mut Rng| rng.chance(50);
    let setting = match rng.below(30) {
        0 => Setting::WriterVersion(
            *rng.pick(&[WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0]),
        ),
        1 => Setting::MaxRowGroupRowCount(*rng.pick(&[
            None,
            Some(1),
            Some(3),
            Some(1000),
            Some(1 << 20),
            Some(usize::MAX),
        ])),
        2 => Setting::MaxRowGroupBytes(*rng.pick(&[None, Some(1), Some(1 << 20)])),
        3 => Setting::BloomFilterPosition(
            *rng.pick(&[BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End]),
        ),
        4 => Setting::BloomForDictionary(bool(rng)),
        5 => Setting::CreatedBy(rng.pick(&["", "me"])),
        6 => Setting::OffsetIndexDisabled(rng.chance(70)),
        7 => Setting::KeyValueMetadata(
            rng.pick(&[
                None,
                Some(vec![]),
                Some(vec![("k", Some("v"))]),
                Some(vec![("k", None), ("x", Some("y"))]),
            ])
            .clone(),
        ),
        8 => Setting::SortingColumns(
            rng.pick(&[
                None,
                Some(vec![]),
                Some(vec![(0, true, false), (2, false, true)]),
            ])
            .clone(),
        ),
        9 => Setting::ColumnIndexTruncateLength(*rng.pick(&[
            None,
            Some(1),
            Some(64),
            Some(usize::MAX),
        ])),
        10 => Setting::StatisticsTruncateLength(*rng.pick(&[
            None,
            Some(1),
            Some(64),
            Some(usize::MAX),
        ])),
        11 => Setting::CoerceTypes(bool(rng)),
        12 => Setting::DistinctValues(bool(rng)),
        13 => Setting::PathInSchema(bool(rng)),
        14 => Setting::RoundTrip,
        15 => Setting::WriteBatchSize(*rng.pick(&[1, 7, 1024, usize::MAX])),
        16 => Setting::DataPageRowCountLimit(*rng.pick(&[1, 5, 1000, 20_000, usize::MAX])),
        17 => Setting::V2Threshold(*rng.pick(&[
            0.01,
            0.5,
            1.0,
            1.5,
            100.0,
            f64::MIN_POSITIVE,
            f64::MAX,
        ])),
        18 => {
            let (block, mini) = *rng.pick(&[(128, 1), (128, 4), (256, 4), (256, 8), (1024, 32)]);
            Setting::Delta(block, mini)
        }
        19 => Setting::Encoding(*rng.pick(&encodings())),
        20 => Setting::Compression(*rng.pick(&compressions())),
        21 => Setting::DictionaryEnabled(bool(rng)),
        22 => Setting::DictionaryPageSizeLimit(*rng.pick(&[0, 1, 100, 1 << 20, usize::MAX])),
        23 => Setting::DataPageSizeLimit(*rng.pick(&[0, 1, 100, 1 << 20, usize::MAX])),
        24 => Setting::StatisticsEnabled(*rng.pick(&statistics)),
        25 => Setting::PageHeaderStatistics(bool(rng)),
        26 => Setting::BloomEnabled(rng.chance(60)),
        27 => Setting::BloomFpp(*rng.pick(&[1e-9, 0.01, 0.05, 0.5, 0.999])),
        28 => Setting::BloomNdv(*rng.pick(&[0, 1, 100, 1 << 20, u64::MAX])),
        _ => Setting::BloomProperties(
            *rng.pick(&[None, Some(0.01), Some(0.3)]),
            *rng.pick(&[None, Some(0), Some(77)]),
        ),
    };

    let per_column = matches!(
        setting,
        Setting::DataPageRowCountLimit(_)
            | Setting::V2Threshold(_)
            | Setting::Delta(..)
            | Setting::Encoding(_)
            | Setting::Compression(_)
            | Setting::DictionaryEnabled(_)
            | Setting::DictionaryPageSizeLimit(_)
            | Setting::DataPageSizeLimit(_)
            | Setting::StatisticsEnabled(_)
            | Setting::PageHeaderStatistics(_)
            | Setting::BloomEnabled(_)
            | Setting::BloomFpp(_)
            | Setting::BloomNdv(_)
            | Setting::BloomProperties(..)
    );
    let col = (per_column && rng.chance(60)).then(|| rng.below(PATHS.len()));
    (col, setting)
}

/// Checks both directions after `steps` on both default builders: the
/// conversion of each side answers as that side, so does a second
/// conversion back, and so do the converted properties rebuilt from their
/// builders.
fn check(steps: &[(Option<usize>, Setting)], context: &str) {
    let schema = schema();
    let mut builders = (WriterProperties::builder(), pq::WriterProperties::builder());
    for (col, setting) in steps {
        builders = apply(builders, *col, setting);
    }
    let (ours, theirs) = (builders.0.build(), builders.1.build());

    let from = writer_properties_from_parquet(&theirs, &schema).unwrap();
    assert_same(&from, &theirs, &schema, &format!("{context}: from"));
    let rebuilt = from.clone().into_builder().build();
    assert_same(
        &rebuilt,
        &theirs,
        &schema,
        &format!("{context}: from, rebuilt"),
    );
    let back = writer_properties_to_parquet(&from, &schema).unwrap();
    assert_same(&from, &back, &schema, &format!("{context}: from, back"));

    let to = writer_properties_to_parquet(&ours, &schema).unwrap();
    assert_same(&ours, &to, &schema, &format!("{context}: to"));
    let rebuilt = to.clone().into_builder().build();
    assert_same(&ours, &rebuilt, &schema, &format!("{context}: to, rebuilt"));
    let back = writer_properties_from_parquet(&to, &schema).unwrap();
    assert_same(&back, &to, &schema, &format!("{context}: to, back"));
}

#[test]
fn defaults_convert() {
    check(&[], "defaults");
    let props = writer_properties_from_parquet(&pq::WriterProperties::new(), &schema()).unwrap();
    assert_eq!(props.created_by(), pq::DEFAULT_CREATED_BY);
}

#[test]
fn builder_sweep_converts_both_ways() {
    let mut rng = Rng(0x5eed_0f9a);
    for case in 0..3000 {
        let n = rng.below(14);
        let steps: Vec<_> = (0..n).map(|_| random_setting(&mut rng)).collect();
        check(&steps, &format!("case {case}: {steps:?}"));
    }
}

/// The disabled offset index, alone, overridden by explicit page statistics
/// of any column, or by file-wide ones, survives both ways.
#[test]
fn offset_index_overrides_convert() {
    let cases: [&[(Option<usize>, Setting)]; 5] = [
        &[(None, Setting::OffsetIndexDisabled(true))],
        &[
            (None, Setting::OffsetIndexDisabled(true)),
            (None, Setting::StatisticsEnabled(EnabledStatistics::Page)),
        ],
        &[
            (None, Setting::OffsetIndexDisabled(true)),
            (Some(5), Setting::StatisticsEnabled(EnabledStatistics::Page)),
        ],
        &[
            (None, Setting::OffsetIndexDisabled(true)),
            (None, Setting::StatisticsEnabled(EnabledStatistics::Chunk)),
            (Some(1), Setting::StatisticsEnabled(EnabledStatistics::Page)),
        ],
        &[
            (None, Setting::OffsetIndexDisabled(true)),
            (None, Setting::StatisticsEnabled(EnabledStatistics::None)),
        ],
    ];
    for (i, steps) in cases.iter().enumerate() {
        check(steps, &format!("case {i}"));
    }
}

#[test]
fn content_defined_chunking_is_rejected() {
    let props = pq::WriterProperties::builder()
        .set_content_defined_chunking(Some(pq::CdcOptions::default()))
        .build();
    let err = writer_properties_from_parquet(&props, &schema()).unwrap_err();
    assert_eq!(
        err.to_string(),
        "NYI: par1 does not support content-defined chunking yet"
    );
}

#[test]
fn encryption_is_rejected() {
    use parquet::encryption::encrypt::FileEncryptionProperties;

    let encryption = FileEncryptionProperties::builder(vec![0; 16])
        .build()
        .unwrap();
    let props = pq::WriterProperties::builder()
        .with_file_encryption_properties(encryption)
        .build();
    let err = writer_properties_from_parquet(&props, &schema()).unwrap_err();
    assert_eq!(err.to_string(), "NYI: par1 does not support encryption yet");
}
