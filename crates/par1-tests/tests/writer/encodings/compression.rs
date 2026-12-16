//! Compressed pages and Data Page v2: every type family under every codec
//! and writer version, against `parquet::arrow::ArrowWriter`. Where both
//! writers encode a page to the same bytes, its stored (compressed) bytes
//! must be the same too.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::flba::drawn_ids;
use helpers::*;
use invariants::raw::{self, RawPage};
use parquet::basic::Compression;
use parquet::file::properties::{WriterProperties, WriterVersion};
use parquet::schema::types::ColumnPath;

const VERSIONS: [WriterVersion; 2] = [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0];

/// One type of each family: the physical types, their conversions, the
/// byte array layouts and the fixed-length logical types.
fn families() -> Vec<DataType> {
    use DataType::*;

    vec![
        Int32,
        UInt64,
        Float32,
        Float64,
        Date64,
        Decimal64(18, 3),
        Utf8,
        LargeBinary,
        Utf8View,
        Boolean,
        FixedSizeBinary(12),
        Decimal128(30, 2),
        Decimal256(50, 4),
        Float16,
        Interval(IntervalUnit::YearMonth),
        Interval(IntervalUnit::DayTime),
    ]
}

fn with_codec(
    props: &WriterProperties,
    codec: Compression,
    version: WriterVersion,
) -> WriterProperties {
    let mut b = props.clone().into_builder();
    b = b.set_compression(codec).set_writer_version(version);
    b.build()
}

/// The stored pages of every chunk of `file`, with their decompressed
/// bodies.
fn stored_pages(file: &Bytes) -> Vec<Vec<(RawPage, Bytes)>> {
    let metadata = invariants::read_metadata(file);
    let reader = parquet::file::reader::SerializedFileReader::new(file.clone()).unwrap();
    let mut out = vec![];
    for (rg, row_group) in metadata.row_groups().iter().enumerate() {
        for (c, col) in row_group.columns().iter().enumerate() {
            let stored = raw::chunk_pages(file, col).unwrap();
            let decoded = invariants::pages(&reader, rg, c);
            assert_eq!(stored.len(), decoded.len());
            out.push(
                stored
                    .into_iter()
                    .zip(decoded.into_iter().map(|p| p.buf))
                    .collect(),
            );
        }
    }

    out
}

/// Asserts that the pages both files decode to the same bytes are stored
/// as the same bytes, and returns how many there were and how many pages
/// `new` has.
fn compare_stored(old: &Bytes, new: &Bytes) -> (usize, usize) {
    let (old, new) = (stored_pages(old), stored_pages(new));
    assert_eq!(old.len(), new.len());
    let mut same = 0;
    let mut total = 0;
    for (a, b) in old.iter().zip(&new) {
        total += b.len();

        if a.len() != b.len() {
            continue;
        }

        for ((ra, da), (rb, db)) in a.iter().zip(b) {
            if ra.page_type != rb.page_type || da != db {
                continue;
            }

            assert_eq!(ra.uncompressed, rb.uncompressed);
            assert_eq!(ra.v2, rb.v2, "v2 header fields");
            assert!(ra.body == rb.body, "stored bodies of a page differ");
            same += 1;
        }
    }

    (same, total)
}

/// Writes `batches` with both writers under `props` and checks the new file
/// against its contents and the reference file. Returns
/// [`compare_stored`].
fn check_case(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriterProperties,
) -> (usize, usize) {
    let new = write_new(schema, batches, Some(props.clone()));
    let old = write_old(schema, batches, Some(props.clone()));
    let (new_data, new_meta) = read(&new);
    let (old_data, old_meta) = read(&old);
    assert_eq!(new_data, concat(schema, batches));
    assert_eq!(old_data, new_data);
    assert_eq!(summarize(&old_meta), summarize(&new_meta));

    for (a, b) in old_meta.row_groups().iter().zip(new_meta.row_groups()) {
        for (x, y) in a.columns().iter().zip(b.columns()) {
            assert_eq!(x.compression(), y.compression());
            assert_eq!(x.compressed_size() > 0, y.compressed_size() > 0);
        }
    }

    let errs = invariants::failures(&new, Some(props));
    assert!(errs.is_empty(), "{errs:#?}");

    if props.writer_version() == WriterVersion::PARQUET_1_0 {
        // The checker accepts the reference's files
        // The reference cuts pages past the row count limit
        let errs = invariants::failures(&old, None);
        assert!(errs.is_empty(), "reference: {errs:#?}");
    }

    compare_stored(&old, &new)
}

const SCENARIOS: [Scenario; 5] = [
    Scenario::Kept,
    Scenario::Abandoned,
    Scenario::Fallback,
    Scenario::Disabled,
    Scenario::SinglePage,
];

/// Every family under `codec` and both writer versions, each in one
/// scenario and nullability, chosen in turn starting from `variant`; or
/// every family, scenario and nullability with [`full`].
fn check_codec(codec: Compression, variant: usize) {
    let mut rng = rng(7);
    let mut same = 0;
    for (f, data_type) in families().into_iter().enumerate() {
        for nullable in [false, true] {
            let schema = schema_of(&data_type, nullable);

            for (s, scenario) in SCENARIOS.into_iter().enumerate() {
                let turn = f + variant;

                if !full() && (nullable != (turn % 2 == 1) || s != turn % SCENARIOS.len()) {
                    continue;
                }

                let (ids, props) = scenario.input(nullable, &mut rng);
                let array = array_of(&data_type, &ids);
                let batch = batch(&schema, array);
                let batches = [
                    batch.slice(0, 1000),
                    batch.slice(1000, batch.num_rows() - 1000),
                ];

                for version in VERSIONS {
                    let props = with_codec(&props, codec, version);
                    let ctx = format!("{data_type} nullable {nullable} {scenario:?} {version:?}");
                    let (s, total) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        check_case(&schema, &batches, &props)
                    }))
                    .unwrap_or_else(|_| panic!("{codec}: {ctx}"));
                    if scenario == Scenario::SinglePage && !nullable {
                        assert_eq!((s, total), (1, 1), "{codec}: {ctx}");
                    }
                    same += s;
                }
            }
        }
    }

    eprintln!("{codec}: {same} pages stored alike");
}

#[test]
fn uncompressed() {
    check_codec(Compression::UNCOMPRESSED, 0);
}

#[cfg(feature = "snap")]
#[test]
fn snappy() {
    check_codec(Compression::SNAPPY, 1);
}

#[cfg(feature = "zstd")]
#[test]
fn zstd_default() {
    check_codec(Compression::ZSTD(Default::default()), 2);
}

#[cfg(feature = "lz4")]
#[test]
fn lz4_raw() {
    check_codec(Compression::LZ4_RAW, 3);
}

#[cfg(feature = "lz4")]
#[test]
fn lz4_hadoop() {
    check_codec(Compression::LZ4, 4);
}

#[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
#[test]
fn gzip_default() {
    check_codec(Compression::GZIP(Default::default()), 5);
}

#[cfg(feature = "brotli")]
#[test]
fn brotli_default() {
    check_codec(Compression::BROTLI(Default::default()), 6);
}

/// Non-default levels, on single pages and on the scenarios with a
/// dictionary page.
#[cfg(all(
    feature = "zstd",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
    feature = "brotli"
))]
#[test]
fn other_levels() {
    let mut rng = rng(8);
    let codecs = [
        zstd(1),
        zstd(9),
        zstd(-3),
        gzip(1),
        gzip(9),
        brotli(4),
        brotli(9),
    ];
    let types = [DataType::Int64, DataType::Utf8, DataType::Decimal128(30, 2)];

    for (c, codec) in codecs.into_iter().enumerate() {
        // One type and nullability per level in turn, or all with `full`
        for (t, data_type) in types.iter().enumerate() {
            if !full() && t != c % types.len() {
                continue;
            }

            for nullable in [false, true] {
                if !full() && nullable != (c % 2 == 1) {
                    continue;
                }

                let schema = schema_of(data_type, nullable);

                for scenario in [Scenario::Kept, Scenario::Fallback, Scenario::SinglePage] {
                    let (ids, props) = scenario.input(nullable, &mut rng);
                    let batch = batch(&schema, array_of(data_type, &ids));

                    for version in VERSIONS {
                        let props = with_codec(&props, codec, version);
                        let (s, total) = check_case(&schema, std::slice::from_ref(&batch), &props);
                        if scenario == Scenario::SinglePage && !nullable {
                            assert_eq!((s, total), (1, 1), "{codec} {data_type} {version:?}");
                        }
                    }
                }
            }
        }
    }
}

/// `data_page_v2_compression_ratio_threshold` decides whether a v2 page's
/// values stay compressed, as in the reference.
#[cfg(feature = "snap")]
#[test]
fn v2_compression_threshold() {
    use rand::RngExt;
    let mut rng = rng(9);
    let schema = schema_of(&DataType::Binary, false);

    // Compressible text and incompressible random bytes, one page each
    let text = array_of(&DataType::Binary, &drawn_ids(3000, 0.0, 50, &mut rng));
    let random: ArrayRef = Arc::new(BinaryArray::from_iter_values((0..3000).map(|_| {
        let len = rng.random_range(20..50);
        (0..len).map(|_| rng.random::<u8>()).collect::<Vec<u8>>()
    })));

    for (array, compressible) in [(text, true), (random, false)] {
        let batch = batch(&schema, array);

        for threshold in [1e-9, 1.0, 1.5, 1e9] {
            let props = WriterProperties::builder()
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_compression(Compression::SNAPPY)
                .set_dictionary_enabled(false)
                .set_encoding(parquet::basic::Encoding::PLAIN)
                .set_data_page_v2_compression_ratio_threshold(threshold)
                .build();

            let (same, total) = check_case(&schema, std::slice::from_ref(&batch), &props);
            assert_eq!((same, total), (1, 1));
            let file = write_new(&schema, std::slice::from_ref(&batch), Some(props));
            let page = &stored_pages(&file)[0][0].0;
            let expected = match threshold {
                1e-9 => false,
                1.0 => compressible,
                _ => true,
            };

            assert_eq!(
                page.v2.unwrap().is_compressed,
                expected,
                "{threshold} {compressible}"
            );
        }
    }
}

/// The file does not depend on how the rows are split into batches, with
/// compression and Data Page v2 as without.
#[test]
fn batch_split_invariance() {
    let mut rng = rng(10);
    let codecs = [
        Compression::UNCOMPRESSED,
        #[cfg(feature = "snap")]
        Compression::SNAPPY,
        #[cfg(feature = "zstd")]
        zstd(3),
        #[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
        gzip(6),
    ];
    let types = [
        DataType::Int32,
        DataType::Utf8,
        DataType::Boolean,
        DataType::FixedSizeBinary(5),
    ];
    let fields: Vec<Field> = types
        .iter()
        .enumerate()
        .map(|(i, t)| Field::new(format!("c{i}"), t.clone(), true))
        .collect();

    let schema = Arc::new(Schema::new(fields));
    let columns = types
        .iter()
        .map(|t| array_of(t, &drawn_ids(30_000, 0.1, 3000, &mut rng)))
        .collect();

    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let splits: Vec<RecordBatch> = [0, 1, 7, 1000, 4096, 4097, 20_000, 30_000]
        .windows(2)
        .map(|w| batch.slice(w[0], w[1] - w[0]))
        .collect();

    for codec in codecs {
        for version in VERSIONS {
            let props = WriterProperties::builder()
                .set_compression(codec)
                .set_writer_version(version)
                .set_data_page_row_count_limit(5000)
                .set_max_row_group_row_count(Some(12_000))
                .build();
            let one = write_new(&schema, std::slice::from_ref(&batch), Some(props.clone()));
            let many = write_new(&schema, &splits, Some(props.clone()));
            assert!(one == many, "{codec} {version:?}");
            assert!(invariants::failures(&one, Some(&props)).is_empty());
        }
    }
}

/// One writer's encoders are reused across many row groups, whose
/// dictionaries are kept, abandoned and re-probed.
#[test]
fn encoders_reused_across_row_groups() {
    let mut rng = rng(11);
    let codecs = [
        #[cfg(feature = "snap")]
        Compression::SNAPPY,
        #[cfg(feature = "zstd")]
        zstd(3),
        #[cfg(feature = "lz4")]
        Compression::LZ4_RAW,
        #[cfg(feature = "brotli")]
        brotli(1),
    ];
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, true),
        Field::new("s", DataType::Utf8, false),
        Field::new("d", DataType::Decimal128(25, 1), true),
    ]));

    // Low then high cardinality, so that later row groups start PLAIN
    let mut batches = vec![];
    for (i, cardinality) in [10, 20_000, 20_000, 20_000, 50, 20_000, 5]
        .iter()
        .enumerate()
    {
        let ids = drawn_ids(20_000, 0.1, *cardinality, &mut rng);
        let required: Vec<Option<u64>> = ids.iter().map(|i| Some(i.unwrap_or(0))).collect();
        let columns = vec![
            array_of(&DataType::Int64, &ids),
            array_of(&DataType::Utf8, &required),
            array_of(&DataType::Decimal128(25, 1), &ids),
        ];
        batches.push(RecordBatch::try_new(Arc::clone(&schema), columns).unwrap());
        assert!(i < 8);
    }

    // The first two codecs, each under one writer version, or every codec
    // under both with `full`
    for (c, codec) in codecs.into_iter().enumerate() {
        for (v, version) in VERSIONS.into_iter().enumerate() {
            if !full() && (c >= 2 || v != c) {
                continue;
            }

            let props = WriterProperties::builder()
                .set_compression(codec)
                .set_writer_version(version)
                .set_max_row_group_row_count(Some(20_000))
                .build();

            check_case(&schema, &batches, &props);
        }
    }
}

/// Codecs that are disabled at compile time are the reference's errors,
/// for the file and for one column, before anything is written; LZO is not
/// implemented. Run with `--no-default-features` too.
#[test]
fn unavailable_codecs_are_errors() {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("c", DataType::Utf8, true),
    ]));

    let codecs = [
        (Compression::SNAPPY, cfg!(feature = "snap"), "snap"),
        (zstd(3), cfg!(feature = "zstd"), "zstd"),
        (Compression::LZ4_RAW, cfg!(feature = "lz4"), "lz4"),
        (Compression::LZ4, cfg!(feature = "lz4"), "lz4"),
        (
            gzip(6),
            cfg!(any(
                feature = "flate2-rust_backend",
                feature = "flate2-zlib-rs"
            )),
            "flate2",
        ),
        (brotli(1), cfg!(feature = "brotli"), "brotli"),
    ];

    for (codec, enabled, feature) in codecs {
        for version in VERSIONS {
            for per_column in [false, true] {
                let builder = WriterProperties::builder().set_writer_version(version);
                let props = match per_column {
                    false => builder.set_compression(codec),
                    true => builder.set_column_compression(ColumnPath::from("c"), codec),
                }
                .build();
                let mut out = Vec::new();
                let result =
                    par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props));
                match result {
                    Ok(mut writer) => {
                        assert!(enabled, "{codec}");
                        let batch = batch_of(
                            &schema,
                            vec![
                                Arc::new(Int32Array::from(vec![1, 2])),
                                Arc::new(StringArray::from(vec![Some("x"), None])),
                            ],
                        );
                        writer.write(&batch).unwrap();
                        writer.close().unwrap();
                    }
                    Err(e) => {
                        assert!(!enabled, "{codec}: {e}");
                        assert_eq!(
                            e.to_string(),
                            format!("Parquet error: Disabled feature at compile time: {feature}")
                        );
                        assert!(out.is_empty(), "{codec}: bytes written before the error");
                    }
                }
            }
        }
    }

    let props = WriterProperties::builder()
        .set_compression(Compression::LZO)
        .build();

    let err = par1_compat::ArrowWriter::try_new(Vec::new(), schema, Some(props)).unwrap_err();

    assert_eq!(
        err.to_string(),
        "NYI: The codec type LZO is not supported yet"
    );
}
