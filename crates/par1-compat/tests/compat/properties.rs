//! Writer options: after a generated sweep of option updates on both
//! [`WriteOptions`] and `parquet`'s `WriterPropertiesBuilder`, the converted
//! values answer every accessor, for every leaf column and without a path, as
//! the source does.

use par1_arrow::writer::options::{
    BloomFilterOptions, BloomFilterPosition, ColumnOptions, DEFAULT_BLOOM_FILTER_FPP,
    DEFAULT_BLOOM_FILTER_NDV, DataPageVersion, DeltaBinaryPackedOptions, StatisticsLevel,
    WriteOptions,
};
use par1_compat::*;
use par1_format::metadata::{KeyValue, SortingColumn};
use par1_format::schema::ColumnPath;
use par1_format::types::{BrotliLevel, Compression, Encoding, GzipLevel, ZstdLevel};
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
///
/// Empty `key_value_metadata` and `sorting_columns` (`Some(vec![])` in
/// `parquet`) normalize to `&[]` in [`WriteOptions`] and `None` when converted
/// back to `parquet`.
fn assert_same(
    ours: &WriteOptions,
    theirs: &pq::WriterProperties,
    schema: &pqt::SchemaDescriptor,
    context: &str,
) {
    assert_eq!(
        ours.data_page_bytes(),
        theirs.data_page_size_limit(),
        "{context}: data_page_bytes"
    );
    assert_eq!(
        ours.dictionary_page_bytes(),
        theirs.dictionary_page_size_limit(),
        "{context}: dictionary_page_bytes"
    );
    assert_eq!(
        ours.data_page_rows(),
        theirs.data_page_row_count_limit(),
        "{context}: data_page_rows"
    );
    assert_eq!(
        ours.max_row_group_rows(),
        theirs.max_row_group_row_count(),
        "{context}: max_row_group_rows"
    );
    assert_eq!(
        ours.max_row_group_bytes(),
        theirs.max_row_group_bytes(),
        "{context}: max_row_group_bytes"
    );
    assert_eq!(
        ours.bloom_filter_for_dictionary(),
        theirs.bloom_filter_for_dictionary_encoded_chunks(),
        "{context}: bloom_filter_for_dictionary"
    );
    assert_eq!(
        ours.created_by(),
        theirs.created_by(),
        "{context}: created_by"
    );
    assert_eq!(
        ours.offset_index(),
        !theirs.offset_index_disabled(),
        "{context}: offset_index"
    );
    assert_eq!(
        ours.column_index_truncate_length(),
        theirs.column_index_truncate_length(),
        "{context}: column_index_truncate_length"
    );
    assert_eq!(
        ours.statistics_truncate_length(),
        theirs.statistics_truncate_length(),
        "{context}: statistics_truncate_length"
    );
    assert_eq!(
        ours.coerce_types(),
        theirs.coerce_types(),
        "{context}: coerce_types"
    );
    assert_eq!(
        ours.row_group_distinct_counts(),
        theirs.write_row_group_number_distinct_values(),
        "{context}: row_group_distinct_counts"
    );
    assert_eq!(
        ours.write_path_in_schema(),
        theirs.write_path_in_schema(),
        "{context}: write_path_in_schema"
    );
    assert_eq!(
        ours.page_v2_compression_ratio_threshold().to_bits(),
        theirs.data_page_v2_compression_ratio_threshold().to_bits(),
        "{context}: page_v2_compression_ratio_threshold"
    );
    assert_eq!(
        bloom_filter_position_to_parquet(ours.bloom_filter_position()),
        theirs.bloom_filter_position(),
        "{context}: bloom_filter_position"
    );
    assert_eq!(
        data_page_version_to_parquet(ours.data_page_version()),
        theirs.writer_version(),
        "{context}: data_page_version"
    );
    let ours_kvs: Vec<_> = ours
        .key_value_metadata()
        .iter()
        .map(key_value_to_parquet)
        .collect();
    assert_eq!(
        ours_kvs.as_slice(),
        theirs
            .key_value_metadata()
            .map(Vec::as_slice)
            .unwrap_or_default(),
        "{context}: key_value_metadata"
    );
    let ours_sorting: Vec<_> = ours
        .sorting_columns()
        .iter()
        .copied()
        .map(sorting_column_to_parquet)
        .collect();
    assert_eq!(
        ours_sorting.as_slice(),
        theirs
            .sorting_columns()
            .map(Vec::as_slice)
            .unwrap_or_default(),
        "{context}: sorting_columns"
    );

    for column in schema.columns() {
        let t = column.path();
        let o = &column_path_from_parquet(t);
        let context = format!("{context} at {o}");
        assert_eq!(
            data_page_version_to_parquet(ours.column_data_page_version(o)),
            theirs.writer_version(),
            "{context}: column_data_page_version"
        );
        assert_eq!(
            ours.column_data_page_bytes(o),
            theirs.column_data_page_size_limit(t),
            "{context}: column_data_page_bytes"
        );
        assert_eq!(
            ours.column_dictionary_page_bytes(o),
            theirs.column_dictionary_page_size_limit(t),
            "{context}: column_dictionary_page_bytes"
        );
        assert_eq!(
            ours.column_data_page_rows(o),
            theirs.column_data_page_row_count_limit(t),
            "{context}: column_data_page_rows"
        );
        assert_eq!(
            ours.column_dictionary(o),
            theirs.dictionary_enabled(t),
            "{context}: column_dictionary"
        );
        assert_eq!(
            ours.column_page_header_statistics(o),
            theirs.write_page_header_statistics(t),
            "{context}: column_page_header_statistics"
        );
        assert_eq!(
            ours.column_page_v2_compression_ratio_threshold(o).to_bits(),
            theirs
                .column_data_page_v2_compression_ratio_threshold(t)
                .to_bits(),
            "{context}: column_page_v2_compression_ratio_threshold"
        );
        assert_eq!(
            ours.column_delta_binary_packed(o)
                .map(|d| delta_binary_packed_options_to_parquet(d).unwrap()),
            theirs.delta_binary_packed_encoder_options(t),
            "{context}: column_delta_binary_packed"
        );
        assert_eq!(
            ours.column_encoding(o).map(encoding_to_parquet),
            theirs.encoding(t),
            "{context}: column_encoding"
        );
        assert_eq!(
            compression_to_parquet(ours.column_compression(o)).unwrap(),
            theirs.compression(t),
            "{context}: column_compression"
        );
        assert_eq!(
            statistics_level_to_parquet(ours.column_statistics(o)),
            theirs.statistics_enabled(t),
            "{context}: column_statistics"
        );
        assert_eq!(
            ours.column_bloom_filter(o)
                .map(|b| (b.fpp().to_bits(), b.ndv().unwrap())),
            theirs
                .bloom_filter_properties(t)
                .map(|b| (b.fpp().to_bits(), b.ndv())),
            "{context}: column_bloom_filter"
        );
    }
}

/// Asserts compatibility hooks and default-only fields set by
/// [`write_options_from_parquet`].
fn assert_from_parquet_hooks(from: &WriteOptions, theirs: &pq::WriterProperties, context: &str) {
    let is_v2 = theirs.writer_version() == pq::WriterVersion::PARQUET_2_0;
    let compat = par1_writer::compat::options(par1_arrow::writer::compat::options(from));
    assert_eq!(
        compat.file_version,
        theirs.writer_version().as_num(),
        "{context}: file_version"
    );
    assert_eq!(
        compat.legacy_v2_default_encodings, is_v2,
        "{context}: legacy_v2_default_encodings"
    );
    assert!(!from.page_checksums(), "{context}: page_checksums");
    assert!(from.embed_arrow_schema(), "{context}: embed_arrow_schema");
}

/// Asserts that empty metadata and sorting slices convert to `None` in
/// `parquet`.
fn assert_empty_normalized(ours: &WriteOptions, to: &pq::WriterProperties, context: &str) {
    if ours.key_value_metadata().is_empty() {
        assert_eq!(
            to.key_value_metadata(),
            None,
            "{context}: empty key_value_metadata"
        );
    }
    if ours.sorting_columns().is_empty() {
        assert_eq!(
            to.sorting_columns(),
            None,
            "{context}: empty sorting_columns"
        );
    }
}

/// A setter applied to both [`WriteOptions`] and `parquet`'s builder, file-wide
/// or for the column `PATHS[col]`.
#[derive(Clone, Debug)]
enum Setting {
    DataPageVersion(DataPageVersion),
    MaxRowGroupRows(Option<usize>),
    MaxRowGroupBytes(Option<usize>),
    BloomFilterPosition(BloomFilterPosition),
    BloomForDictionary(bool),
    CreatedBy(&'static str),
    OffsetIndex(bool),
    /// [`WriteOptions`] only: dropped when converting to `parquet`.
    PageChecksums(bool),
    KeyValueMetadata(Option<Vec<(&'static str, Option<&'static str>)>>),
    SortingColumns(Option<Vec<(i32, bool, bool)>>),
    ColumnIndexTruncateLength(Option<usize>),
    StatisticsTruncateLength(Option<usize>),
    CoerceTypes(bool),
    DistinctValues(bool),
    PathInSchema(bool),
    /// `parquet` only: dropped by the conversion.
    WriteBatchSize(usize),
    /// `build().into_builder()` on `parquet`'s builder.
    RoundTrip,
    // The settings below exist file-wide and per column.
    DataPageRows(usize),
    V2Threshold(f64),
    Delta(usize, usize),
    Encoding(Encoding),
    Compression(Compression),
    Dictionary(bool),
    DictionaryPageBytes(usize),
    DataPageBytes(usize),
    Statistics(StatisticsLevel),
    PageHeaderStatistics(bool),
    BloomEnabled(bool),
    BloomFpp(f64),
    BloomNdv(u64),
    BloomOptions(Option<f64>, Option<u64>),
}

type Builders = (WriteOptions, pq::WriterPropertiesBuilder);

fn update_col(
    o: WriteOptions,
    i: usize,
    f: impl FnOnce(ColumnOptions) -> ColumnOptions,
) -> WriteOptions {
    let p = path(i);
    let col = f(o.column_override(&p).cloned().unwrap_or_default());
    o.with_column(p, col)
}

fn update_bloom(
    o: WriteOptions,
    col: Option<usize>,
    f: impl FnOnce(BloomFilterOptions) -> BloomFilterOptions,
) -> WriteOptions {
    match col {
        None => {
            let existing = o
                .column_defaults()
                .bloom_filter()
                .flatten()
                .unwrap_or_default();
            o.with_bloom_filter(Some(f(existing)))
        }
        Some(i) => update_col(o, i, |c| {
            let existing = c.bloom_filter().flatten().unwrap_or_default();
            c.with_bloom_filter(Some(f(existing)))
        }),
    }
}

/// Applies `setting` to both sides, for the column `col` if given and the
/// setting has a per-column setter.
fn apply((o, t): Builders, col: Option<usize>, setting: &Setting) -> Builders {
    macro_rules! both {
        ($ours_method:ident, $file:ident, $column:ident, $ours:expr, $theirs:expr) => {
            match col {
                None => (o.$ours_method($ours), t.$file($theirs)),
                Some(i) => (
                    update_col(o, i, |c| c.$ours_method($ours)),
                    t.$column(pq_path(i), $theirs),
                ),
            }
        };
    }

    match setting.clone() {
        Setting::DataPageVersion(v) => (
            o.with_data_page_version(v),
            t.set_writer_version(data_page_version_to_parquet(v)),
        ),
        Setting::MaxRowGroupRows(v) => (
            o.with_max_row_group_rows(v),
            t.set_max_row_group_row_count(v),
        ),
        Setting::MaxRowGroupBytes(v) => {
            (o.with_max_row_group_bytes(v), t.set_max_row_group_bytes(v))
        }
        Setting::BloomFilterPosition(v) => (
            o.with_bloom_filter_position(v),
            t.set_bloom_filter_position(bloom_filter_position_to_parquet(v)),
        ),
        Setting::BloomForDictionary(v) => (
            o.with_bloom_filter_for_dictionary(v),
            t.set_bloom_filter_for_dictionary_encoded_chunks(v),
        ),
        Setting::CreatedBy(v) => (o.with_created_by(v), t.set_created_by(v.to_string())),
        Setting::OffsetIndex(v) => (o.with_offset_index(v), t.set_offset_index_disabled(!v)),
        Setting::PageChecksums(v) => (o.with_page_checksums(v), t),
        Setting::KeyValueMetadata(v) => {
            let ours = v.as_ref().map(|kv| {
                kv.iter()
                    .map(|(k, v)| KeyValue::new((*k).to_string(), v.map(str::to_string)))
                    .collect::<Vec<_>>()
            });
            let theirs = ours
                .as_ref()
                .map(|kv| kv.iter().map(key_value_to_parquet).collect());
            let o = match ours {
                Some(kv) => o.with_key_value_metadata(kv),
                None => o,
            };
            (o, t.set_key_value_metadata(theirs))
        }
        Setting::SortingColumns(v) => {
            let ours = v.as_ref().map(|columns| {
                columns
                    .iter()
                    .map(|&(column_idx, descending, nulls_first)| {
                        SortingColumn::new(column_idx, descending, nulls_first)
                    })
                    .collect::<Vec<_>>()
            });
            let theirs = ours
                .as_ref()
                .map(|c| c.iter().copied().map(sorting_column_to_parquet).collect());
            (
                o.with_sorting_columns(ours.unwrap_or_default()),
                t.set_sorting_columns(theirs),
            )
        }
        Setting::ColumnIndexTruncateLength(v) => (
            o.with_column_index_truncate_length(v),
            t.set_column_index_truncate_length(v),
        ),
        Setting::StatisticsTruncateLength(v) => (
            o.with_statistics_truncate_length(v),
            t.set_statistics_truncate_length(v),
        ),
        Setting::CoerceTypes(v) => (o.with_coerce_types(v), t.set_coerce_types(v)),
        Setting::DistinctValues(v) => (
            o.with_row_group_distinct_counts(v),
            t.set_write_row_group_number_distinct_values(v),
        ),
        Setting::PathInSchema(v) => (
            o.with_write_path_in_schema(v),
            t.set_write_path_in_schema(v),
        ),
        Setting::WriteBatchSize(v) => (o, t.set_write_batch_size(v)),
        Setting::RoundTrip => (o, t.build().into_builder()),
        Setting::DataPageRows(v) => both!(
            with_data_page_rows,
            set_data_page_row_count_limit,
            set_column_data_page_row_count_limit,
            v,
            v
        ),
        Setting::V2Threshold(v) => both!(
            with_page_v2_compression_ratio_threshold,
            set_data_page_v2_compression_ratio_threshold,
            set_column_data_page_v2_compression_ratio_threshold,
            v,
            v
        ),
        Setting::Delta(block, mini) => {
            let ours = DeltaBinaryPackedOptions::new(block, mini);
            ours.validate().unwrap();
            let theirs = delta_binary_packed_options_to_parquet(ours).unwrap();
            both!(
                with_delta_binary_packed,
                set_delta_binary_packed_encoder_options,
                set_column_delta_binary_packed_encoder_options,
                ours,
                theirs
            )
        }
        Setting::Encoding(v) => both!(
            with_encoding,
            set_encoding,
            set_column_encoding,
            v,
            encoding_to_parquet(v)
        ),
        Setting::Compression(v) => both!(
            with_compression,
            set_compression,
            set_column_compression,
            v,
            compression_to_parquet(v).unwrap()
        ),
        Setting::Dictionary(v) => both!(
            with_dictionary,
            set_dictionary_enabled,
            set_column_dictionary_enabled,
            v,
            v
        ),
        Setting::DictionaryPageBytes(v) => both!(
            with_dictionary_page_bytes,
            set_dictionary_page_size_limit,
            set_column_dictionary_page_size_limit,
            v,
            v
        ),
        Setting::DataPageBytes(v) => both!(
            with_data_page_bytes,
            set_data_page_size_limit,
            set_column_data_page_size_limit,
            v,
            v
        ),
        Setting::Statistics(v) => both!(
            with_statistics,
            set_statistics_enabled,
            set_column_statistics_enabled,
            v,
            statistics_level_to_parquet(v)
        ),
        Setting::PageHeaderStatistics(v) => both!(
            with_page_header_statistics,
            set_write_page_header_statistics,
            set_column_write_page_header_statistics,
            v,
            v
        ),
        Setting::BloomEnabled(v) => both!(
            with_bloom_filter,
            set_bloom_filter_enabled,
            set_column_bloom_filter_enabled,
            v.then(BloomFilterOptions::new),
            v
        ),
        Setting::BloomFpp(v) => {
            let o = update_bloom(o, col, |b| b.with_fpp(v));
            let t = match col {
                None => t.set_bloom_filter_fpp(v),
                Some(i) => t.set_column_bloom_filter_fpp(pq_path(i), v),
            };
            (o, t)
        }
        Setting::BloomNdv(v) => {
            let o = update_bloom(o, col, |b| b.with_ndv(v));
            let t = match col {
                None => t.set_bloom_filter_max_ndv(v),
                Some(i) => t.set_column_bloom_filter_max_ndv(pq_path(i), v),
            };
            (o, t)
        }
        Setting::BloomOptions(fpp, ndv) => {
            let mut ours = BloomFilterOptions::new();
            if let Some(fpp) = fpp {
                ours = ours.with_fpp(fpp);
            }
            if let Some(ndv) = ndv {
                ours = ours.with_ndv(ndv);
            }
            let theirs = bloom_filter_options_to_parquet(&ours).unwrap();
            both!(
                with_bloom_filter,
                set_bloom_filter_properties,
                set_column_bloom_filter_properties,
                Some(ours),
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

/// A random valid setting; per-column ones get a column 60% of the time.
fn random_setting(rng: &mut Rng) -> (Option<usize>, Setting) {
    let statistics = [
        StatisticsLevel::None,
        StatisticsLevel::Chunk,
        StatisticsLevel::Page,
    ];
    let bool = |rng: &mut Rng| rng.chance(50);
    let setting = match rng.below(31) {
        0 => Setting::DataPageVersion(*rng.pick(&[DataPageVersion::V1, DataPageVersion::V2])),
        1 => Setting::MaxRowGroupRows(*rng.pick(&[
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
        5 => Setting::CreatedBy(rng.pick::<&str>(&["", "me"])),
        6 => Setting::OffsetIndex(rng.chance(30)),
        7 => Setting::PageChecksums(bool(rng)),
        8 => Setting::KeyValueMetadata(
            rng.pick(&[
                None,
                Some(vec![]),
                Some(vec![("k", Some("v"))]),
                Some(vec![("k", None), ("x", Some("y"))]),
            ])
            .clone(),
        ),
        9 => Setting::SortingColumns(
            rng.pick(&[
                None,
                Some(vec![]),
                Some(vec![(0, true, false), (2, false, true)]),
            ])
            .clone(),
        ),
        10 => Setting::ColumnIndexTruncateLength(*rng.pick(&[
            None,
            Some(1),
            Some(64),
            Some(usize::MAX),
        ])),
        11 => Setting::StatisticsTruncateLength(*rng.pick(&[
            None,
            Some(1),
            Some(64),
            Some(usize::MAX),
        ])),
        12 => Setting::CoerceTypes(bool(rng)),
        13 => Setting::DistinctValues(bool(rng)),
        14 => Setting::PathInSchema(bool(rng)),
        15 => Setting::RoundTrip,
        16 => Setting::WriteBatchSize(*rng.pick(&[1, 7, 1024, usize::MAX])),
        17 => Setting::DataPageRows(*rng.pick(&[1, 5, 1000, 20_000, usize::MAX])),
        18 => Setting::V2Threshold(*rng.pick(&[
            0.01,
            0.5,
            1.0,
            1.5,
            100.0,
            f64::MIN_POSITIVE,
            f64::MAX,
        ])),
        19 => {
            let (block, mini) = *rng.pick(&[(128, 1), (128, 4), (256, 4), (256, 8), (1024, 32)]);
            Setting::Delta(block, mini)
        }
        20 => Setting::Encoding(*rng.pick(&encodings())),
        21 => Setting::Compression(*rng.pick(&compressions())),
        22 => Setting::Dictionary(bool(rng)),
        23 => Setting::DictionaryPageBytes(*rng.pick(&[0, 1, 100, 1 << 20, usize::MAX])),
        24 => Setting::DataPageBytes(*rng.pick(&[0, 1, 100, 1 << 20, usize::MAX])),
        25 => Setting::Statistics(*rng.pick(&statistics)),
        26 => Setting::PageHeaderStatistics(bool(rng)),
        27 => Setting::BloomEnabled(rng.chance(60)),
        28 => Setting::BloomFpp(*rng.pick(&[1e-9, 0.01, 0.05, 0.5, 0.999])),
        29 => Setting::BloomNdv(*rng.pick(&[0, 1, 100, 1 << 20, u64::MAX])),
        _ => Setting::BloomOptions(
            *rng.pick(&[None, Some(0.01), Some(0.3)]),
            *rng.pick(&[None, Some(0), Some(77)]),
        ),
    };

    let per_column = matches!(
        setting,
        Setting::DataPageRows(_)
            | Setting::V2Threshold(_)
            | Setting::Delta(..)
            | Setting::Encoding(_)
            | Setting::Compression(_)
            | Setting::Dictionary(_)
            | Setting::DictionaryPageBytes(_)
            | Setting::DataPageBytes(_)
            | Setting::Statistics(_)
            | Setting::PageHeaderStatistics(_)
            | Setting::BloomEnabled(_)
            | Setting::BloomFpp(_)
            | Setting::BloomNdv(_)
            | Setting::BloomOptions(..)
    );
    let col = (per_column && rng.chance(60)).then(|| rng.below(PATHS.len()));
    (col, setting)
}

/// Checks both directions after `steps` on both defaults: the conversion of
/// each side answers as that side, so does a second conversion back, and so
/// does the converted `parquet` properties rebuilt from its builder.
fn check(steps: &[(Option<usize>, Setting)], context: &str) {
    let schema = schema();
    let mut builders = (WriteOptions::new(), pq::WriterProperties::builder());
    for (col, setting) in steps {
        builders = apply(builders, *col, setting);
    }
    let (ours, theirs) = (builders.0, builders.1.build());

    let from = write_options_from_parquet(&theirs, &schema).unwrap();
    let from_ctx = format!("{context}: from");
    assert_same(&from, &theirs, &schema, &from_ctx);
    assert_from_parquet_hooks(&from, &theirs, &from_ctx);
    let back = write_options_to_parquet(&from, &schema).unwrap();
    let from_back_ctx = format!("{context}: from, back");
    assert_same(&from, &back, &schema, &from_back_ctx);
    assert_empty_normalized(&from, &back, &from_back_ctx);

    let to = write_options_to_parquet(&ours, &schema).unwrap();
    let to_ctx = format!("{context}: to");
    assert_same(&ours, &to, &schema, &to_ctx);
    assert_empty_normalized(&ours, &to, &to_ctx);
    let rebuilt = to.clone().into_builder().build();
    assert_same(&ours, &rebuilt, &schema, &format!("{context}: to, rebuilt"));
    let back = write_options_from_parquet(&to, &schema).unwrap();
    let to_back_ctx = format!("{context}: to, back");
    assert_same(&back, &to, &schema, &to_back_ctx);
    assert_from_parquet_hooks(&back, &to, &to_back_ctx);
}

#[test]
fn defaults_convert() {
    check(&[], "defaults");
    let opts = write_options_from_parquet(&pq::WriterProperties::new(), &schema()).unwrap();
    assert_eq!(opts.created_by(), pq::DEFAULT_CREATED_BY);
    assert_eq!(opts.data_page_version(), DataPageVersion::V1);
    let compat = par1_writer::compat::options(par1_arrow::writer::compat::options(&opts));
    assert_eq!(compat.file_version, 1);
    assert!(!compat.legacy_v2_default_encodings);
    assert!(opts.offset_index());
    assert!(!opts.page_checksums());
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
        &[(None, Setting::OffsetIndex(false))],
        &[
            (None, Setting::OffsetIndex(false)),
            (None, Setting::Statistics(StatisticsLevel::Page)),
        ],
        &[
            (None, Setting::OffsetIndex(false)),
            (Some(5), Setting::Statistics(StatisticsLevel::Page)),
        ],
        &[
            (None, Setting::OffsetIndex(false)),
            (None, Setting::Statistics(StatisticsLevel::Chunk)),
            (Some(1), Setting::Statistics(StatisticsLevel::Page)),
        ],
        &[
            (None, Setting::OffsetIndex(false)),
            (None, Setting::Statistics(StatisticsLevel::None)),
        ],
    ];
    for (i, steps) in cases.iter().enumerate() {
        check(steps, &format!("case {i}"));
    }
}

/// `WriterVersion::PARQUET_1_0` and `PARQUET_2_0` map to [`DataPageVersion`]
/// plus `file_version` and `legacy_v2_default_encodings`, while native
/// [`WriteOptions`] keeps `file_version = 1` and modern defaults until
/// converted through `parquet`.
#[test]
fn writer_version_and_enum_conversions() {
    let schema = schema();

    let v1 = pq::WriterProperties::builder()
        .set_writer_version(pq::WriterVersion::PARQUET_1_0)
        .build();
    let from_v1 = write_options_from_parquet(&v1, &schema).unwrap();
    assert_eq!(from_v1.data_page_version(), DataPageVersion::V1);
    let compat_of =
        |o: &WriteOptions| par1_writer::compat::options(par1_arrow::writer::compat::options(o));
    assert_eq!(compat_of(&from_v1).file_version, 1);
    assert!(!compat_of(&from_v1).legacy_v2_default_encodings);

    let v2 = pq::WriterProperties::builder()
        .set_writer_version(pq::WriterVersion::PARQUET_2_0)
        .build();
    let from_v2 = write_options_from_parquet(&v2, &schema).unwrap();
    assert_eq!(from_v2.data_page_version(), DataPageVersion::V2);
    assert_eq!(compat_of(&from_v2).file_version, 2);
    assert!(compat_of(&from_v2).legacy_v2_default_encodings);

    let native_v2 = WriteOptions::new().with_data_page_version(DataPageVersion::V2);
    assert_eq!(compat_of(&native_v2).file_version, 1);
    assert!(!compat_of(&native_v2).legacy_v2_default_encodings);
    let to_v2 = write_options_to_parquet(&native_v2, &schema).unwrap();
    assert_eq!(to_v2.writer_version(), pq::WriterVersion::PARQUET_2_0);
    let round_tripped = write_options_from_parquet(&to_v2, &schema).unwrap();
    assert_eq!(round_tripped.data_page_version(), DataPageVersion::V2);
    assert_eq!(compat_of(&round_tripped).file_version, 2);
    assert!(compat_of(&round_tripped).legacy_v2_default_encodings);

    for v in [DataPageVersion::V1, DataPageVersion::V2] {
        assert_eq!(
            data_page_version_from_parquet(data_page_version_to_parquet(v)),
            v
        );
    }
    for s in [
        StatisticsLevel::None,
        StatisticsLevel::Chunk,
        StatisticsLevel::Page,
    ] {
        assert_eq!(
            statistics_level_from_parquet(statistics_level_to_parquet(s)),
            s
        );
    }
    for p in [BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End] {
        assert_eq!(
            bloom_filter_position_from_parquet(bloom_filter_position_to_parquet(p)),
            p
        );
    }
}

/// Empty `Some(vec![])` metadata and sorting columns in `parquet` map to `&[]`
/// in [`WriteOptions`] and normalize to `None` when converted back.
#[test]
fn empty_metadata_and_sorting_normalize_to_none() {
    let schema = schema();
    let props = pq::WriterProperties::builder()
        .set_key_value_metadata(Some(vec![]))
        .set_sorting_columns(Some(vec![]))
        .build();
    assert!(props.key_value_metadata().is_some_and(Vec::is_empty));
    assert!(props.sorting_columns().is_some_and(Vec::is_empty));

    let from = write_options_from_parquet(&props, &schema).unwrap();
    assert!(from.key_value_metadata().is_empty());
    assert!(from.sorting_columns().is_empty());

    let back = write_options_to_parquet(&from, &schema).unwrap();
    assert_eq!(back.key_value_metadata(), None);
    assert_eq!(back.sorting_columns(), None);
}

/// Settings without a `parquet` `WriterProperties` counterpart drop to defaults
/// when converted through `parquet`.
#[test]
fn page_checksums_and_per_column_page_version() {
    let schema = schema();
    let opts = WriteOptions::new().with_page_checksums(true).with_column(
        "a",
        ColumnOptions::new().with_data_page_version(DataPageVersion::V2),
    );
    assert!(opts.page_checksums());
    assert_eq!(opts.data_page_version(), DataPageVersion::V1);
    assert_eq!(opts.column_data_page_version(&path(0)), DataPageVersion::V2);

    let to = write_options_to_parquet(&opts, &schema).unwrap();
    assert_eq!(to.writer_version(), pq::WriterVersion::PARQUET_1_0);
    let back = write_options_from_parquet(&to, &schema).unwrap();
    assert!(!back.page_checksums());
    assert_eq!(back.column_data_page_version(&path(0)), DataPageVersion::V1);
}

#[test]
fn helper_conversions_and_validation() {
    let default_bloom = BloomFilterOptions::new();
    let pq_default = bloom_filter_options_to_parquet(&default_bloom).unwrap();
    assert_eq!(
        pq_default.fpp().to_bits(),
        DEFAULT_BLOOM_FILTER_FPP.to_bits()
    );
    assert_eq!(pq_default.ndv(), DEFAULT_BLOOM_FILTER_NDV);
    let back_default = bloom_filter_options_from_parquet(&pq_default).unwrap();
    assert_eq!(
        back_default.fpp().to_bits(),
        DEFAULT_BLOOM_FILTER_FPP.to_bits()
    );
    assert_eq!(back_default.ndv(), Some(DEFAULT_BLOOM_FILTER_NDV));

    let custom_bloom = BloomFilterOptions::new().with_fpp(0.01).with_ndv(1234);
    let pq_custom = bloom_filter_options_to_parquet(&custom_bloom).unwrap();
    let back_custom = bloom_filter_options_from_parquet(&pq_custom).unwrap();
    assert_eq!(back_custom.fpp().to_bits(), 0.01_f64.to_bits());
    assert_eq!(back_custom.ndv(), Some(1234));

    for bad_fpp in [0.0, 1.0, -0.1, f64::NAN, f64::INFINITY] {
        let bad = BloomFilterOptions::new().with_fpp(bad_fpp);
        assert!(
            bloom_filter_options_to_parquet(&bad).is_err(),
            "expected error for fpp={bad_fpp}"
        );
    }

    let delta = DeltaBinaryPackedOptions::new(256, 8);
    let pq_delta = delta_binary_packed_options_to_parquet(delta).unwrap();
    assert_eq!(
        delta_binary_packed_options_from_parquet(pq_delta).unwrap(),
        delta
    );
    for (block, mini) in [(0, 1), (64, 2), (128, 0), (128, 3), (128, 8)] {
        let bad = DeltaBinaryPackedOptions::new(block, mini);
        assert!(
            delta_binary_packed_options_to_parquet(bad).is_err(),
            "expected error for delta=({block}, {mini})"
        );
    }
}

#[test]
fn invalid_write_options_are_rejected() {
    let schema = schema();
    let cases = [
        WriteOptions::new().with_max_row_group_rows(Some(0)),
        WriteOptions::new().with_max_row_group_bytes(Some(0)),
        WriteOptions::new().with_column_index_truncate_length(Some(0)),
        WriteOptions::new().with_statistics_truncate_length(Some(0)),
        WriteOptions::new().with_data_page_rows(0),
        WriteOptions::new().with_encoding(Encoding::RLE_DICTIONARY),
        WriteOptions::new().with_encoding(Encoding::PLAIN_DICTIONARY),
        WriteOptions::new().with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.0))),
        WriteOptions::new().with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(1.0))),
        WriteOptions::new().with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(f64::NAN))),
        WriteOptions::new().with_page_v2_compression_ratio_threshold(0.0),
        WriteOptions::new().with_page_v2_compression_ratio_threshold(f64::INFINITY),
        WriteOptions::new().with_delta_binary_packed(DeltaBinaryPackedOptions::new(64, 2)),
        WriteOptions::new().with_column("a", ColumnOptions::new().with_data_page_rows(0)),
        WriteOptions::new().with_column("x", ColumnOptions::new().with_data_page_rows(0)),
    ];
    for opts in &cases {
        let err = write_options_to_parquet(opts, &schema).unwrap_err();
        assert!(
            matches!(
                err.kind(),
                par1_format::errors::ParquetErrorKind::InvalidInput(_)
            ),
            "expected InvalidInput, got {err:?} for {opts:?}"
        );
    }
}

#[test]
fn content_defined_chunking_is_rejected() {
    let props = pq::WriterProperties::builder()
        .set_content_defined_chunking(Some(pq::CdcOptions::default()))
        .build();
    let err = write_options_from_parquet(&props, &schema()).unwrap_err();
    assert!(
        matches!(err.kind(), par1_format::errors::ParquetErrorKind::NYI(_)),
        "{err:?}"
    );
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
    let err = write_options_from_parquet(&props, &schema()).unwrap_err();
    assert!(
        matches!(err.kind(), par1_format::errors::ParquetErrorKind::NYI(_)),
        "{err:?}"
    );
    assert_eq!(err.to_string(), "NYI: par1 does not support encryption yet");
}
