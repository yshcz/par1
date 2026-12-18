//! Compare output bytes across builds using a fixed matrix of types,
//! nullability, dictionary behavior, page versions, codecs, and statistics.
//!
//! Set `PAR1_SNAPSHOT_DIR` to an existing directory and run
//! `cargo test --release -p par1-tests --test writer snapshot -- --ignored`.
//! Compare `matrix.txt`, `fuzz.txt`, and `fuzz_nested.txt` across builds.
//! Each entry records the file length and hash or the write error.
//!
//! `PAR1_SNAPSHOT_FUZZ_CASES` controls the number of seeds in each fuzz list
//! (default 2,000). Set `PAR1_SNAPSHOT_FILES` to a substring to save matching
//! files under `files/` in the snapshot directory.

use crate::helpers;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use helpers::flba::{drawn_ids, flba_array};
use helpers::{drawn_array, random_array, rng, snapshot};
use par1_arrow::writer::{Compression, DataPageVersion, StatisticsLevel, WriteOptions, ZstdLevel};
use rand::RngExt;
use rand::rngs::StdRng;

const ROWS: usize = 36_000;

fn strings(rng: &mut StdRng, n: usize, cardinality: Option<usize>, len: usize) -> Vec<String> {
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let one = |rng: &mut StdRng| -> String {
        (0..len)
            .map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char)
            .collect()
    };

    match cardinality {
        None => (0..n).map(|_| one(rng)).collect(),
        Some(c) => {
            let pool: Vec<String> = (0..c).map(|_| one(rng)).collect();
            (0..n)
                .map(|_| pool[rng.random_range(0..c)].clone())
                .collect()
        }
    }
}

fn with_nulls(rng: &mut StdRng, array: ArrayRef, density: f64) -> ArrayRef {
    if density == 0.0 {
        return array;
    }

    let valid: Vec<bool> = (0..array.len())
        .map(|_| !rng.random_bool(density))
        .collect();

    let nulls = arrow::buffer::NullBuffer::from(valid);
    let data = array.to_data().into_builder().nulls(Some(nulls));
    make_array(data.build().unwrap())
}

fn ints(rng: &mut StdRng, n: usize) -> Vec<(&'static str, ArrayRef)> {
    let i64s = |f: &dyn Fn(usize) -> i64| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values((0..n).map(f)))
    };

    let dense: Vec<i64> = (0..n).map(|_| rng.random_range(0..65_536)).collect();
    let sparse_pool: Vec<i64> = (0..65_536).map(|_| rng.random()).collect();
    let sparse: Vec<i64> = (0..n)
        .map(|_| sparse_pool[rng.random_range(0..sparse_pool.len())])
        .collect();

    vec![
        ("i64_random", random_array(&DataType::Int64, n, 0.0, rng)),
        (
            "i64_card100",
            drawn_array(&DataType::Int64, n, 0.0, 100, rng),
        ),
        ("i64_c64k_dense", Arc::new(Int64Array::from(dense))),
        ("i64_c64k_sparse", Arc::new(Int64Array::from(sparse))),
        ("i64_sorted", i64s(&|i| i as i64 * 3 - 1000)),
        ("i64_runs", i64s(&|i| (i / 50) as i64 % 300)),
        (
            "i32_card100",
            drawn_array(&DataType::Int32, n, 0.0, 100, rng),
        ),
        ("i8_random", random_array(&DataType::Int8, n, 0.0, rng)),
        ("u32_random", random_array(&DataType::UInt32, n, 0.0, rng)),
        (
            "u64_card1k",
            drawn_array(&DataType::UInt64, n, 0.0, 1000, rng),
        ),
        (
            "date64_card500",
            drawn_array(&DataType::Date64, n, 0.0, 500, rng),
        ),
        (
            "ts_us_random",
            random_array(
                &DataType::Timestamp(TimeUnit::Microsecond, None),
                n,
                0.0,
                rng,
            ),
        ),
        (
            "dec128_18",
            drawn_array(&DataType::Decimal128(18, 4), n, 0.0, 1000, rng),
        ),
        (
            "dec32_9",
            drawn_array(&DataType::Decimal32(9, 2), n, 0.0, 50, rng),
        ),
    ]
}

fn floats(rng: &mut StdRng, n: usize) -> Vec<(&'static str, ArrayRef)> {
    vec![
        ("f64_random", random_array(&DataType::Float64, n, 0.0, rng)),
        (
            "f64_card100",
            drawn_array(&DataType::Float64, n, 0.0, 100, rng),
        ),
        ("f32_random", random_array(&DataType::Float32, n, 0.0, rng)),
        (
            "f32_card16",
            drawn_array(&DataType::Float32, n, 0.0, 16, rng),
        ),
    ]
}

fn byte_arrays(rng: &mut StdRng, n: usize) -> Vec<(&'static str, ArrayRef)> {
    let runs: Vec<String> = {
        let pool = strings(rng, 4096, None, 32);
        (0..n).map(|i| pool[(i / 37) % 4096].clone()).collect()
    };

    let binary: Vec<Vec<u8>> = {
        let pool: Vec<Vec<u8>> = (0..4096)
            .map(|_| (0..32).map(|_| rng.random()).collect())
            .collect();

        (0..n)
            .map(|_| pool[rng.random_range(0..4096)].clone())
            .collect()
    };

    vec![
        (
            "str_c16_l8",
            Arc::new(StringArray::from(strings(rng, n, Some(16), 8))),
        ),
        (
            "str_c4k_l32",
            Arc::new(StringArray::from(strings(rng, n, Some(4096), 32))),
        ),
        (
            "str_uniq_l32",
            Arc::new(StringArray::from(strings(rng, n, None, 32))),
        ),
        (
            "large_str_uniq_l128",
            Arc::new(LargeStringArray::from(strings(rng, n, None, 128))),
        ),
        (
            "view_c64k_l8",
            Arc::new(StringViewArray::from(strings(rng, n, Some(65_536), 8))),
        ),
        ("str_c4k_l32_runs", Arc::new(StringArray::from(runs))),
        (
            "bin_c4k_l32",
            Arc::new(BinaryArray::from_iter_values(binary.iter())),
        ),
        (
            "binview_uniq_l20",
            Arc::new(BinaryViewArray::from_iter_values(
                strings(rng, n, None, 20).iter().map(String::as_bytes),
            )),
        ),
        ("str_unicode", random_array(&DataType::Utf8, n, 0.0, rng)),
    ]
}

fn bools(rng: &mut StdRng, n: usize) -> Vec<(&'static str, ArrayRef)> {
    vec![
        (
            "bool_random",
            Arc::new(BooleanArray::from_iter((0..n).map(|_| Some(rng.random())))),
        ),
        (
            "bool_runs",
            Arc::new(BooleanArray::from_iter(
                (0..n).map(|i| Some(i / 700 % 2 == 0)),
            )),
        ),
        (
            "bool_mostly_true",
            Arc::new(BooleanArray::from_iter(
                (0..n).map(|_| Some(!rng.random_bool(0.02))),
            )),
        ),
        (
            "bool_all_true",
            Arc::new(BooleanArray::from_iter((0..n).map(|_| Some(true)))),
        ),
    ]
}

fn fixed_len(rng: &mut StdRng, n: usize) -> Vec<(&'static str, ArrayRef)> {
    let mut drawn = |data_type: DataType, cardinality: usize| {
        flba_array(&data_type, &drawn_ids(n, 0.0, cardinality, rng))
    };

    vec![
        ("fsb16_card4k", drawn(DataType::FixedSizeBinary(16), 4096)),
        ("fsb16_random", drawn(DataType::FixedSizeBinary(16), n)),
        ("fsb3_card1k", drawn(DataType::FixedSizeBinary(3), 1000)),
        ("fsb40_card100", drawn(DataType::FixedSizeBinary(40), 100)),
        ("dec128_38_card100", drawn(DataType::Decimal128(38, 5), 100)),
        (
            "dec256_76_card1k",
            drawn(DataType::Decimal256(76, 10), 1000),
        ),
        ("f16_card300", drawn(DataType::Float16, 300)),
        (
            "interval_ym",
            drawn(DataType::Interval(IntervalUnit::YearMonth), 50),
        ),
        (
            "interval_dt",
            drawn(DataType::Interval(IntervalUnit::DayTime), 5000),
        ),
    ]
}

type Family = fn(&mut StdRng, usize) -> Vec<(&'static str, ArrayRef)>;

const FAMILIES: [(&str, Family); 5] = [
    ("ints", ints),
    ("floats", floats),
    ("bytes", byte_arrays),
    ("bools", bools),
    ("flba", fixed_len),
];

/// The batch of `family`, with nulls if `nullable`: every column gets 10%
/// nulls, and an extra column 97%.
fn batch(family: Family, seed: u64, nullable: bool) -> RecordBatch {
    let mut rng = rng(seed);
    let mut columns = family(&mut rng, ROWS);

    if nullable {
        let (_, first) = &columns[0];
        let sparse = with_nulls(&mut rng, ArrayRef::clone(first), 0.97);

        for (_, column) in &mut columns {
            *column = with_nulls(&mut rng, ArrayRef::clone(column), 0.1);
        }

        columns.push(("sparse", sparse));
    }

    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, c)| Field::new(*name, c.data_type().clone(), nullable))
        .collect();

    let arrays = columns.into_iter().map(|(_, c)| c).collect();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

/// Splits `batch` at fixed rows, so that pages span batches.
fn split(batch: &RecordBatch) -> Vec<RecordBatch> {
    let mut out = vec![];
    let mut at = 0;
    for take in [1000, 7, 12_000, 1, usize::MAX] {
        let take = take.min(batch.num_rows() - at);
        out.push(batch.slice(at, take));
        at += take;
    }

    out
}

fn props(
    dictionary: &str,
    version: DataPageVersion,
    codec: Compression,
    pages: &str,
) -> WriteOptions {
    let mut b = WriteOptions::new()
        .with_data_page_version(version)
        .with_compression(codec);

    b = match dictionary {
        "default" => b,
        "fallback" => b.with_dictionary_page_bytes(2048),
        "disabled" => b.with_dictionary(false),
        d => panic!("{d}"),
    };

    match pages {
        "default" => b.with_max_row_group_rows(Some(ROWS / 2)),
        "small" => b
            .with_max_row_group_rows(Some(ROWS / 2))
            .with_data_page_bytes(8192)
            .with_data_page_rows(3000)
            .with_page_header_statistics(true)
            .with_statistics_truncate_length(Some(10))
            .with_column_index_truncate_length(Some(6)),
        "chunk" => b
            .with_max_row_group_rows(None)
            .with_statistics(StatisticsLevel::Chunk)
            .with_offset_index(false),
        "nostats" => b
            .with_max_row_group_bytes(Some(256 << 10))
            .with_statistics(StatisticsLevel::None),
        p => panic!("{p}"),
    }
}

#[test]
#[ignore = "writes the snapshot corpus list (PAR1_SNAPSHOT_DIR)"]
fn snapshot_matrix() {
    let codecs = [
        ("uncompressed", Compression::UNCOMPRESSED),
        ("snappy", Compression::SNAPPY),
        ("zstd", Compression::ZSTD(ZstdLevel::default())),
    ];
    let versions = [("v1", DataPageVersion::V1), ("v2", DataPageVersion::V2)];
    let mut corpus = snapshot::Corpus::new("matrix.txt");
    for (seed, (family_name, family)) in FAMILIES.into_iter().enumerate() {
        for nullable in [false, true] {
            let batch = batch(family, seed as u64, nullable);
            let batches = split(&batch);

            for dictionary in ["default", "fallback", "disabled"] {
                for (version_name, version) in versions {
                    for (codec_name, codec) in codecs {
                        for pages in ["default", "small", "chunk", "nostats"] {
                            let name = format!(
                                "{family_name}-{}-{dictionary}-{version_name}-{codec_name}-{pages}",
                                if nullable { "null" } else { "req" }
                            );

                            let p =
                                snapshot::plain_if_asked(props(dictionary, version, codec, pages));
                            let file = helpers::write_new(&batch.schema(), &batches, Some(p));
                            corpus.add(&name, Ok(&file[..]));
                        }
                    }
                }
            }
        }
    }

    corpus.finish();
}
