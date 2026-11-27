//! Writes one `RecordBatch` per case with `parquet::arrow::ArrowWriter`
//! (`<case>/old`) and `par1_writer::ArrowWriter` (`<case>/new`), with
//! default `WriterProperties` (see below), into a pre-reserved `Vec<u8>`.
//! Each writer is given its own crate's `WriterProperties`, built once from
//! the same settings; the files differ in `created_by` (`parquet-rs version
//! ..` against `par1 version ..`).
//!
//! Nested cases (`list_*`, `struct_*`, `map_*`) have 1,048,576 top-level
//! rows too. Cases the new writer cannot write yet only have `old`. Before measuring a
//! case, prints `size <case> old=<bytes> new=<bytes>`: the file size from
//! each writer. Set `PAR1_BENCH_ROWS` to change the number of rows (default
//! 1,048,576), and `PAR1_BENCH_CASES` to a comma-separated list of case names
//! to build and run only those. `PAR1_BEST=<reps>` replaces criterion with
//! alternating best-of-`reps` timings (see `best_of`).
//!
//! `PAR1_BENCH_COMPRESSION` (`snappy`, `zstd`, `lz4_raw`, `lz4`, `gzip` or
//! `brotli`, each at its default level; unset or `uncompressed` for none)
//! and `PAR1_BENCH_WRITER_VERSION` (`1`, the default, or `2` for Data Page v2)
//! set both writers' properties, so that the same cases can be run under
//! each setting into separate `CRITERION_HOME`s. `PAR1_BENCH_BLOOM=1` enables
//! bloom filters on every column, with the default `fpp` and `ndv`.

use std::hint::black_box;
use std::sync::Arc;

use arrow::util::data_gen::create_random_batch;
use arrow_array::builder::{
    Float64Builder, Int32Builder, Int64Builder, ListBuilder, MapBuilder, StringBuilder,
    StructBuilder,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Decimal128Array, DictionaryArray, FixedSizeBinaryArray,
    Float64Array, Int32Array, Int64Array, RecordBatch, StringArray, StringViewArray, StructArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Fields, Schema};
use criterion::{Criterion, Throughput, criterion_group};
use par1_writer::{Compression, ParquetError, WriterProperties, WriterVersion};
use parquet::basic::Compression as OldCompression;
use parquet::file::properties::{
    WriterProperties as OldProperties, WriterVersion as OldWriterVersion,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const DEFAULT_ROWS: usize = 1 << 20;

fn rows() -> usize {
    std::env::var("PAR1_BENCH_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_ROWS)
}

/// The writer properties of `PAR1_BENCH_COMPRESSION`,
/// `PAR1_BENCH_WRITER_VERSION` and `PAR1_BENCH_BLOOM`: `parquet`'s, and
/// the same settings for par1's native writer.
fn props() -> (OldProperties, WriterProperties) {
    let var = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let (old_compression, compression) = match var("PAR1_BENCH_COMPRESSION").as_deref() {
        None | Some("uncompressed") => (OldCompression::UNCOMPRESSED, Compression::UNCOMPRESSED),
        Some("snappy") => (OldCompression::SNAPPY, Compression::SNAPPY),
        Some("zstd") => (
            OldCompression::ZSTD(Default::default()),
            Compression::ZSTD(Default::default()),
        ),
        Some("lz4_raw") => (OldCompression::LZ4_RAW, Compression::LZ4_RAW),
        Some("lz4") => (OldCompression::LZ4, Compression::LZ4),
        Some("gzip") => (
            OldCompression::GZIP(Default::default()),
            Compression::GZIP(Default::default()),
        ),
        Some("brotli") => (
            OldCompression::BROTLI(Default::default()),
            Compression::BROTLI(Default::default()),
        ),
        Some(other) => panic!("unknown PAR1_BENCH_COMPRESSION {other}"),
    };

    let (old_version, version) = match var("PAR1_BENCH_WRITER_VERSION").as_deref() {
        None | Some("1") => (OldWriterVersion::PARQUET_1_0, WriterVersion::PARQUET_1_0),
        Some("2") => (OldWriterVersion::PARQUET_2_0, WriterVersion::PARQUET_2_0),
        Some(other) => panic!("unknown PAR1_BENCH_WRITER_VERSION {other}"),
    };

    let bloom = var("PAR1_BENCH_BLOOM").is_some_and(|v| v != "0");
    let old = OldProperties::builder()
        .set_compression(old_compression)
        .set_writer_version(old_version)
        .set_bloom_filter_enabled(bloom)
        .build();

    let new = WriterProperties::builder()
        .set_compression(compression)
        .set_writer_version(version)
        .set_bloom_filter_enabled(bloom)
        .build();

    (old, new)
}

fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

fn single(name: &str, array: ArrayRef) -> RecordBatch {
    let field = Field::new(name, array.data_type().clone(), array.null_count() > 0);
    RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![array]).unwrap()
}

fn nullable<T>(rng: &mut StdRng, null_density: f64, value: T) -> Option<T> {
    (!rng.random_bool(null_density)).then_some(value)
}

fn i64_random(rows: usize, null_density: f64) -> RecordBatch {
    let mut rng = rng(1);
    let array: Int64Array = (0..rows)
        .map(|_| {
            let v = rng.random();
            nullable(&mut rng, null_density, v)
        })
        .collect();

    single("i64", Arc::new(array))
}

fn i64_card100(rows: usize) -> RecordBatch {
    let mut rng = rng(2);
    let distinct: Vec<i64> = (0..100).map(|_| rng.random()).collect();
    let array: Int64Array = (0..rows)
        .map(|_| distinct[rng.random_range(0..distinct.len())])
        .collect();

    single("i64", Arc::new(array))
}

/// `rows` values drawn uniformly from `distinct`, sorted if `sorted`, with
/// `null_density` nulls.
fn drawn<T: Copy>(
    rows: usize,
    distinct: &[T],
    sorted: bool,
    null_density: f64,
    rng: &mut StdRng,
) -> Vec<Option<T>> {
    let mut picks: Vec<usize> = (0..rows)
        .map(|_| rng.random_range(0..distinct.len()))
        .collect();

    if sorted {
        picks.sort_unstable();
    }

    picks
        .into_iter()
        .map(|i| nullable(rng, null_density, distinct[i]))
        .collect()
}

/// `rows` values from `cardinality` distinct ones: random 64-bit values if
/// `sparse`, else `0..cardinality`.
fn i64_drawn(
    rows: usize,
    cardinality: usize,
    sparse: bool,
    sorted: bool,
    null_density: f64,
) -> RecordBatch {
    let mut rng = rng(7);
    let distinct: Vec<i64> = if sparse {
        (0..cardinality).map(|_| rng.random()).collect()
    } else {
        (0..cardinality as i64).collect()
    };

    let array = Int64Array::from(drawn(rows, &distinct, sorted, null_density, &mut rng));
    single("i64", Arc::new(array))
}

fn i32_card100(rows: usize) -> RecordBatch {
    let mut rng = rng(8);
    let distinct: Vec<i32> = (0..100).map(|_| rng.random()).collect();
    let array = Int32Array::from(drawn(rows, &distinct, false, 0.0, &mut rng));
    single("i32", Arc::new(array))
}

fn f64_card100(rows: usize) -> RecordBatch {
    let mut rng = rng(9);
    let distinct: Vec<f64> = (0..100).map(|_| rng.random::<f64>() * 1e3).collect();
    let array = Float64Array::from(drawn(rows, &distinct, false, 0.0, &mut rng));
    single("f64", Arc::new(array))
}

fn i64_sorted(rows: usize) -> RecordBatch {
    let mut rng = rng(3);
    let mut v = 0i64;
    let array: Int64Array = (0..rows)
        .map(|_| {
            v += rng.random_range(0..1000);
            v
        })
        .collect();

    single("i64", Arc::new(array))
}

/// Millisecond timestamps a second apart, with up to 50 ms of jitter.
fn i64_timestamps(rows: usize) -> RecordBatch {
    let mut rng = rng(12);
    let array: Int64Array = (0..rows as i64)
        .map(|i| 1_700_000_000_000 + i * 1000 + rng.random_range(-50..=50))
        .collect();
    single("ts", Arc::new(array))
}

/// A random walk, as of a sensor read at a fixed rate.
fn f64_sensor(rows: usize) -> RecordBatch {
    let mut rng = rng(13);
    let mut v = 20.0f64;
    let array: Float64Array = (0..rows)
        .map(|_| {
            v += rng.random::<f64>() * 0.02 - 0.01;
            v
        })
        .collect();

    single("f64", Arc::new(array))
}

/// Sorted URLs: long prefixes shared with the previous value.
fn str_sorted_urls(rows: usize) -> RecordBatch {
    let mut rng = rng(14);
    let mut values: Vec<String> = (0..rows)
        .map(|_| {
            format!(
                "https://www.example.com/catalog/category-{:03}/products/item-{:08}",
                rng.random_range(0..200),
                rng.random_range(0..100_000_000)
            )
        })
        .collect();

    values.sort_unstable();
    single("s", Arc::new(StringArray::from(values)))
}

/// A URL of the shape of [`str_sorted_urls`]: 67 bytes, the first 41 shared.
fn url(rng: &mut StdRng) -> String {
    format!(
        "https://www.example.com/catalog/category-{:03}/products/item-{:08}",
        rng.random_range(0..200),
        rng.random_range(0..100_000_000)
    )
}

/// `cardinality` distinct values from `one`.
fn distinct_of(
    rng: &mut StdRng,
    cardinality: usize,
    mut one: impl FnMut(&mut StdRng) -> String,
) -> Vec<String> {
    let mut seen = std::collections::HashSet::with_capacity(cardinality);
    let mut values = Vec::with_capacity(cardinality);
    while values.len() < cardinality {
        let v = one(rng);
        if seen.insert(v.clone()) {
            values.push(v);
        }
    }

    values
}

/// A `StringArray` of `values` with `null_density` nulls.
fn string_column(rng: &mut StdRng, values: Vec<String>, null_density: f64) -> RecordBatch {
    let array: StringArray = values
        .into_iter()
        .map(|v| nullable(rng, null_density, v))
        .collect();
    single("s", Arc::new(array))
}

/// `rows` values from `one`: each drawn independently if `cardinality` is
/// `None` (unique for the shapes used), else drawn uniformly from that many
/// distinct ones; sorted if `sorted`.
fn shaped(
    rows: usize,
    seed: u64,
    cardinality: Option<usize>,
    sorted: bool,
    null_density: f64,
    mut one: impl FnMut(&mut StdRng) -> String,
) -> RecordBatch {
    let mut rng = rng(seed);
    let mut values: Vec<String> = match cardinality {
        None => (0..rows).map(|_| one(&mut rng)).collect(),
        Some(c) => {
            let distinct = distinct_of(&mut rng, c, one);
            (0..rows)
                .map(|_| distinct[rng.random_range(0..c)].clone())
                .collect()
        }
    };

    if sorted {
        values.sort_unstable();
    }

    string_column(&mut rng, values, null_density)
}

/// Random alphanumeric strings of 4 to 48 bytes.
fn varlen(rng: &mut StdRng) -> String {
    let len = rng.random_range(4..=48);
    random_string(rng, len)
}

/// Words of 2 to 14 lowercase letters, about 50k distinct, drawn by Zipf
/// with exponent 1.
fn str_words_zipf(rows: usize) -> RecordBatch {
    let mut rng = rng(21);
    let words = distinct_of(&mut rng, 50_000, |rng| {
        let len = rng.random_range(2..=14);
        (0..len)
            .map(|_| (b'a' + rng.random_range(0..26u8)) as char)
            .collect()
    });

    let mut cdf = Vec::with_capacity(words.len());
    let mut total = 0.0;
    for k in 1..=words.len() {
        total += 1.0 / k as f64;
        cdf.push(total);
    }

    let values = (0..rows)
        .map(|_| {
            let u = rng.random::<f64>() * total;
            let k = cdf.partition_point(|&x| x < u).min(words.len() - 1);
            words[k].clone()
        })
        .collect();

    string_column(&mut rng, values, 0.0)
}

/// UUID-like strings: 36 lowercase hex digits and dashes.
fn uuid(rng: &mut StdRng) -> String {
    let v: u128 = rng.random();
    let h = format!("{v:032x}");

    format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..]
    )
}

/// File paths under a few shared directories, with variable tails.
fn path(rng: &mut StdRng) -> String {
    const ROOTS: &[&str] = &[
        "/var/log/service/",
        "/home/alice/projects/parquet/src/",
        "/usr/share/doc/",
        "/data/warehouse/events/year=2024/",
        "/opt/app/releases/current/lib/",
        "/tmp/",
        "/srv/www/static/assets/img/",
        "/mnt/backup/daily/",
    ];
    const EXT: &[&str] = &["log", "rs", "txt", "parquet", "json", "png", "so", "gz"];
    let root = ROOTS[rng.random_range(0..ROOTS.len())];
    let dirs = rng.random_range(0..3);
    let mut p = root.to_string();
    for _ in 0..dirs {
        let len = rng.random_range(3..10);
        p.push_str(&random_string(rng, len).to_lowercase());
        p.push('/');
    }

    let len = rng.random_range(3..16);
    p.push_str(&random_string(rng, len));
    p.push('.');
    p.push_str(EXT[rng.random_range(0..EXT.len())]);
    p
}

/// ISO 8601 millisecond timestamps about a second apart, sorted.
fn str_iso_ts_sorted(rows: usize) -> RecordBatch {
    let mut rng = rng(25);
    let mut values = (0..rows as i64)
        .map(|i| {
            let ms = 1_700_000_000_000 + i * 1000 + rng.random_range(0..1000);
            let (secs, ms) = (ms / 1000, ms % 1000);
            let (days, s) = (secs / 86_400, secs % 86_400);
            let (y, m, d) = civil_from_days(days);

            format!(
                "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{ms:03}Z",
                s / 3600,
                s / 60 % 60,
                s % 60
            )
        })
        .collect::<Vec<_>>();

    values.sort_unstable();
    string_column(&mut rng, values, 0.0)
}

/// The proleptic Gregorian date of `days` since 1970-01-01.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

/// A `DictionaryArray<Int32>` of `rows` rows drawn uniformly from `values`.
fn dictionary(rows: usize, values: ArrayRef, seed: u64) -> RecordBatch {
    let mut rng = rng(seed);
    let n = values.len() as i32;
    let keys: Int32Array = (0..rows).map(|_| rng.random_range(0..n)).collect();
    let array = DictionaryArray::try_new(keys, values).unwrap();
    single("d", Arc::new(array))
}

fn dict_str_c4k_l32(rows: usize) -> RecordBatch {
    let mut rng = rng(15);
    let values: StringArray = (0..4096)
        .map(|_| Some(random_string(&mut rng, 32)))
        .collect();
    dictionary(rows, Arc::new(values), 16)
}

fn dict_i64_card100(rows: usize) -> RecordBatch {
    let mut rng = rng(17);
    let values: Int64Array = (0..100).map(|_| rng.random::<i64>()).collect();
    dictionary(rows, Arc::new(values), 18)
}

fn dict_dec128_card100(rows: usize) -> RecordBatch {
    let mut rng = rng(19);
    let bound = 10i128.pow(38) - 1;
    let values: Decimal128Array = (0..100).map(|_| rng.random_range(-bound..=bound)).collect();
    let values = values.with_precision_and_scale(38, 10).unwrap();
    dictionary(rows, Arc::new(values), 20)
}

fn i32_random(rows: usize) -> RecordBatch {
    let mut rng = rng(4);
    let array: Int32Array = (0..rows).map(|_| rng.random::<i32>()).collect();
    single("i32", Arc::new(array))
}

fn f64_random(rows: usize, null_density: f64) -> RecordBatch {
    let mut rng = rng(5);
    let array: Float64Array = (0..rows)
        .map(|_| {
            let v = rng.random::<f64>() * 2e6 - 1e6;
            nullable(&mut rng, null_density, v)
        })
        .collect();

    single("f64", Arc::new(array))
}

/// Same as `parquet/benches/arrow_writer.rs`.
fn primitive(rows: usize, nullable: bool) -> RecordBatch {
    let fields = [
        DataType::Int32,
        DataType::Int64,
        DataType::UInt32,
        DataType::UInt64,
        DataType::Float32,
        DataType::Float64,
        DataType::Date64,
    ]
    .into_iter()
    .enumerate()
    .map(|(i, t)| Field::new(format!("_{}", i + 1), t, nullable))
    .collect::<Vec<_>>();

    create_random_batch(Arc::new(Schema::new(fields)), rows, 0.25, 0.75).unwrap()
}

fn random_string(rng: &mut StdRng, len: usize) -> String {
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    (0..len)
        .map(|_| CHARS[rng.random_range(0..CHARS.len())] as char)
        .collect()
}

/// How the values of a string case are drawn from its distinct strings.
#[derive(Clone, Copy)]
enum Draw {
    Uniform,
    /// Uniform, then sorted so equal values are adjacent.
    Runs,
    /// Zipf with exponent 1.
    Zipf,
}

/// `rows` strings of `len` bytes drawn from `cardinality` distinct values
/// (`None`: every value drawn independently, i.e. almost unique).
fn strings(
    rows: usize,
    cardinality: Option<usize>,
    len: usize,
    draw: Draw,
    null_density: f64,
) -> RecordBatch {
    let mut rng = rng(6);
    let mut values: Vec<String> = match cardinality {
        None => (0..rows).map(|_| random_string(&mut rng, len)).collect(),
        Some(c) => {
            let distinct: Vec<String> = (0..c).map(|_| random_string(&mut rng, len)).collect();

            match draw {
                Draw::Uniform | Draw::Runs => (0..rows)
                    .map(|_| distinct[rng.random_range(0..c)].clone())
                    .collect(),
                Draw::Zipf => {
                    let mut cdf = Vec::with_capacity(c);
                    let mut total = 0.0;
                    for k in 1..=c {
                        total += 1.0 / k as f64;
                        cdf.push(total);
                    }

                    (0..rows)
                        .map(|_| {
                            let u = rng.random::<f64>() * total;
                            let k = cdf.partition_point(|&x| x < u).min(c - 1);
                            distinct[k].clone()
                        })
                        .collect()
                }
            }
        }
    };

    if matches!(draw, Draw::Runs) {
        values.sort_unstable();
    }

    let array: StringArray = values
        .into_iter()
        .map(|v| nullable(&mut rng, null_density, v))
        .collect();

    single("s", Arc::new(array))
}

/// `rows` random booleans with `null_density` nulls, or runs of random
/// lengths up to 1000 if `runs`.
fn bools(rows: usize, null_density: f64, runs: bool) -> RecordBatch {
    let mut rng = rng(10);
    let mut run = (false, 0);
    let array: BooleanArray = (0..rows)
        .map(|_| {
            let v = if runs {
                if run.1 == 0 {
                    run = (!run.0, rng.random_range(1..1000));
                }
                run.1 -= 1;
                run.0
            } else {
                rng.random()
            };

            nullable(&mut rng, null_density, v)
        })
        .collect();

    single("b", Arc::new(array))
}

/// `rows` `Decimal128(38, 10)` values (`FIXED_LEN_BYTE_ARRAY(16)`), random
/// with `null_density` nulls, or drawn from `cardinality` random ones.
fn decimal128(rows: usize, cardinality: Option<usize>, null_density: f64) -> RecordBatch {
    let mut rng = rng(11);
    let bound = 10i128.pow(38) - 1;
    let value = |rng: &mut StdRng| rng.random_range(-bound..=bound);
    let values: Vec<Option<i128>> = match cardinality {
        None => (0..rows)
            .map(|_| {
                let v = value(&mut rng);
                nullable(&mut rng, null_density, v)
            })
            .collect(),
        Some(c) => {
            let distinct: Vec<i128> = (0..c).map(|_| value(&mut rng)).collect();
            drawn(rows, &distinct, false, null_density, &mut rng)
        }
    };

    let array = Decimal128Array::from(values)
        .with_precision_and_scale(38, 10)
        .unwrap();

    single("d", Arc::new(array))
}

/// `rows` `FixedSizeBinary(16)` values, random (unique) or drawn from
/// `cardinality` random ones.
fn fsb16(rows: usize, cardinality: Option<usize>) -> RecordBatch {
    let mut rng = rng(12);
    let values: Vec<[u8; 16]> = match cardinality {
        None => (0..rows).map(|_| rng.random()).collect(),
        Some(c) => {
            let distinct: Vec<[u8; 16]> = (0..c).map(|_| rng.random()).collect();
            (0..rows)
                .map(|_| distinct[rng.random_range(0..c)])
                .collect()
        }
    };

    let array = FixedSizeBinaryArray::try_from_iter(values.iter()).unwrap();
    single("f", Arc::new(array))
}

/// Lists of 0 to 6 elements (3 on average).
fn list_len(rng: &mut StdRng) -> usize {
    rng.random_range(0..=6)
}

/// `List<Int64>` of random values, with `null_density` null lists and null
/// items, or required lists and items if `null_density` is 0.
fn list_i64(rows: usize, null_density: f64) -> RecordBatch {
    let mut rng = rng(13);
    let has_nulls = null_density > 0.0;
    let item = Field::new_list_field(DataType::Int64, has_nulls);
    let mut b = ListBuilder::new(Int64Builder::new()).with_field(Arc::new(item));
    for _ in 0..rows {
        if rng.random_bool(null_density) {
            b.append_null();
            continue;
        }

        for _ in 0..list_len(&mut rng) {
            let v = rng.random();
            b.values()
                .append_option(nullable(&mut rng, null_density, v));
        }

        b.append(true);
    }

    let array = b.finish();
    let field = Field::new("l", array.data_type().clone(), has_nulls);
    RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![Arc::new(array)]).unwrap()
}

/// `List<Utf8>` of 32-byte strings drawn from 4096, with 10% null lists and
/// null items.
fn list_str(rows: usize) -> RecordBatch {
    let mut rng = rng(14);
    let distinct: Vec<String> = (0..4096).map(|_| random_string(&mut rng, 32)).collect();
    let mut b = ListBuilder::new(StringBuilder::new());
    for _ in 0..rows {
        if rng.random_bool(0.1) {
            b.append_null();
            continue;
        }

        for _ in 0..list_len(&mut rng) {
            let v = &distinct[rng.random_range(0..distinct.len())];
            b.values().append_option(nullable(&mut rng, 0.1, v));
        }

        b.append(true);
    }

    single("l", Arc::new(b.finish()))
}

/// A struct of `Int32`, `Int64` and `Float64` children, required without
/// nulls, or with 10% null structs and 10% nulls in each child.
fn struct_of(rows: usize, nullable: bool) -> RecordBatch {
    let mut rng = rng(15);
    let density = if nullable { 0.1 } else { 0.0 };
    let a: Int32Array = (0..rows)
        .map(|_| {
            let v = rng.random();
            self::nullable(&mut rng, density, v)
        })
        .collect();

    let b: Int64Array = (0..rows)
        .map(|_| {
            let v = rng.random();
            self::nullable(&mut rng, density, v)
        })
        .collect();

    let c: Float64Array = (0..rows)
        .map(|_| {
            let v = rng.random::<f64>();
            self::nullable(&mut rng, density, v)
        })
        .collect();

    let fields = Fields::from(vec![
        Field::new("a", DataType::Int32, nullable),
        Field::new("b", DataType::Int64, nullable),
        Field::new("c", DataType::Float64, nullable),
    ]);

    let nulls = nullable.then(|| NullBuffer::from_iter((0..rows).map(|_| !rng.random_bool(0.1))));
    let array = StructArray::new(fields, vec![Arc::new(a), Arc::new(b), Arc::new(c)], nulls);
    let field = Field::new("s", array.data_type().clone(), nullable);
    RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![Arc::new(array)]).unwrap()
}

/// `Map<Utf8, Int64>` with 16-byte keys drawn from 4096, 10% null maps and
/// 10% null values.
fn map_str_i64(rows: usize) -> RecordBatch {
    let mut rng = rng(16);
    let keys: Vec<String> = (0..4096).map(|_| random_string(&mut rng, 16)).collect();
    let mut b = MapBuilder::new(None, StringBuilder::new(), Int64Builder::new());
    for _ in 0..rows {
        if rng.random_bool(0.1) {
            b.append(false).unwrap();
            continue;
        }

        for _ in 0..list_len(&mut rng) {
            b.keys()
                .append_value(&keys[rng.random_range(0..keys.len())]);
            let v = rng.random();
            b.values().append_option(nullable(&mut rng, 0.1, v));
        }

        b.append(true).unwrap();
    }

    single("m", Arc::new(b.finish()))
}

/// `List<Struct<Int32, Float64>>` with 10% null lists, structs and floats.
fn list_struct(rows: usize) -> RecordBatch {
    let mut rng = rng(17);
    let fields = Fields::from(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Float64, true),
    ]);

    let values = StructBuilder::new(
        fields.clone(),
        vec![
            Box::new(Int32Builder::new()) as Box<dyn arrow_array::builder::ArrayBuilder>,
            Box::new(Float64Builder::new()),
        ],
    );

    let item = Field::new_list_field(DataType::Struct(fields), true);
    let mut b = ListBuilder::new(values).with_field(Arc::new(item));
    for _ in 0..rows {
        if rng.random_bool(0.1) {
            b.append_null();
            continue;
        }

        for _ in 0..list_len(&mut rng) {
            let s = b.values();
            let valid = !rng.random_bool(0.1);
            let (a, f) = (rng.random(), rng.random::<f64>());
            s.field_builder::<Int32Builder>(0).unwrap().append_value(a);
            let f = nullable(&mut rng, 0.1, f);
            s.field_builder::<Float64Builder>(1)
                .unwrap()
                .append_option(f);
            s.append(valid);
        }

        b.append(true);
    }

    single("l", Arc::new(b.finish()))
}

/// `List<List<Int32>>` with 10% nulls at each level.
fn list_list_i32(rows: usize) -> RecordBatch {
    let mut rng = rng(18);
    let mut b = ListBuilder::new(ListBuilder::new(Int32Builder::new()));
    for _ in 0..rows {
        if rng.random_bool(0.1) {
            b.append_null();
            continue;
        }

        for _ in 0..list_len(&mut rng) {
            let inner = b.values();

            if rng.random_bool(0.1) {
                inner.append_null();
                continue;
            }

            for _ in 0..list_len(&mut rng) {
                let v = rng.random();
                inner.values().append_option(nullable(&mut rng, 0.1, v));
            }

            inner.append(true);
        }

        b.append(true);
    }

    single("l", Arc::new(b.finish()))
}

type MakeBatch = Box<dyn Fn() -> RecordBatch>;

fn cases(rows: usize) -> Vec<(&'static str, MakeBatch)> {
    let s =
        |c, l, draw, density| -> MakeBatch { Box::new(move || strings(rows, c, l, draw, density)) };
    let sv = |c, l, draw, density| -> MakeBatch {
        Box::new(move || {
            let batch = strings(rows, c, l, draw, density);
            let arr = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap();

            let view: StringViewArray = arr.iter().collect();
            single("s", Arc::new(view))
        })
    };

    vec![
        ("i64_random", Box::new(move || i64_random(rows, 0.0))),
        ("i64_random_null10", Box::new(move || i64_random(rows, 0.1))),
        ("i64_card100", Box::new(move || i64_card100(rows))),
        (
            "i64_card100_null10",
            Box::new(move || i64_drawn(rows, 100, true, false, 0.1)),
        ),
        (
            "i64_c4k_sparse",
            Box::new(move || i64_drawn(rows, 4096, true, false, 0.0)),
        ),
        (
            "i64_c64k_dense",
            Box::new(move || i64_drawn(rows, 65536, false, false, 0.0)),
        ),
        (
            "i64_c64k_sparse",
            Box::new(move || i64_drawn(rows, 65536, true, false, 0.0)),
        ),
        (
            "i64_runs",
            Box::new(move || i64_drawn(rows, 4096, true, true, 0.0)),
        ),
        ("i32_card100", Box::new(move || i32_card100(rows))),
        ("f64_card100", Box::new(move || f64_card100(rows))),
        ("i64_sorted", Box::new(move || i64_sorted(rows))),
        ("i64_timestamps", Box::new(move || i64_timestamps(rows))),
        ("i32_random", Box::new(move || i32_random(rows))),
        ("f64_random", Box::new(move || f64_random(rows, 0.0))),
        ("f64_random_null10", Box::new(move || f64_random(rows, 0.1))),
        ("f64_sensor", Box::new(move || f64_sensor(rows))),
        (
            "primitive_non_null",
            Box::new(move || primitive(rows, false)),
        ),
        ("primitive", Box::new(move || primitive(rows, true))),
        ("str_c16_l8", s(Some(16), 8, Draw::Uniform, 0.0)),
        ("str_c16_l32", s(Some(16), 32, Draw::Uniform, 0.0)),
        ("str_c4k_l8", s(Some(4096), 8, Draw::Uniform, 0.0)),
        ("str_c4k_l32", s(Some(4096), 32, Draw::Uniform, 0.0)),
        ("str_c64k_l8", s(Some(65536), 8, Draw::Uniform, 0.0)),
        ("str_c64k_l32", s(Some(65536), 32, Draw::Uniform, 0.0)),
        ("str_c64k_l128", s(Some(65536), 128, Draw::Uniform, 0.0)),
        ("str_uniq_l8", s(None, 8, Draw::Uniform, 0.0)),
        ("str_uniq_l32", s(None, 32, Draw::Uniform, 0.0)),
        ("str_uniq_l128", s(None, 128, Draw::Uniform, 0.0)),
        ("strview_c4k_l8", sv(Some(4096), 8, Draw::Uniform, 0.0)),
        ("strview_c4k_l32", sv(Some(4096), 32, Draw::Uniform, 0.0)),
        ("strview_uniq_l8", sv(None, 8, Draw::Uniform, 0.0)),
        ("strview_uniq_l32", sv(None, 32, Draw::Uniform, 0.0)),
        (
            "strview_c4k_l32_null10",
            sv(Some(4096), 32, Draw::Uniform, 0.1),
        ),
        ("str_c4k_l32_runs", s(Some(4096), 32, Draw::Runs, 0.0)),
        ("str_c4k_l32_null10", s(Some(4096), 32, Draw::Uniform, 0.1)),
        ("str_zipf_c64k_l32", s(Some(65536), 32, Draw::Zipf, 0.0)),
        ("str_sorted_urls", Box::new(move || str_sorted_urls(rows))),
        (
            "str_urls_uniq",
            Box::new(move || shaped(rows, 19, None, false, 0.0, url)),
        ),
        (
            "str_urls_uniq_null10",
            Box::new(move || shaped(rows, 19, None, false, 0.1, url)),
        ),
        (
            "str_urls_c4k",
            Box::new(move || shaped(rows, 20, Some(4096), false, 0.0, url)),
        ),
        (
            "str_urls_c64k_sorted",
            Box::new(move || shaped(rows, 20, Some(65536), true, 0.0, url)),
        ),
        (
            "str_varlen_uniq",
            Box::new(move || shaped(rows, 22, None, false, 0.0, varlen)),
        ),
        (
            "str_varlen_c4k",
            Box::new(move || shaped(rows, 23, Some(4096), false, 0.0, varlen)),
        ),
        (
            "str_varlen_c4k_null10",
            Box::new(move || shaped(rows, 23, Some(4096), false, 0.1, varlen)),
        ),
        ("str_words_zipf", Box::new(move || str_words_zipf(rows))),
        (
            "str_uuid",
            Box::new(move || shaped(rows, 24, None, false, 0.0, uuid)),
        ),
        (
            "str_paths_c64k",
            Box::new(move || shaped(rows, 26, Some(65536), false, 0.0, path)),
        ),
        (
            "str_iso_ts_sorted",
            Box::new(move || str_iso_ts_sorted(rows)),
        ),
        ("dict_str_c4k_l32", Box::new(move || dict_str_c4k_l32(rows))),
        ("dict_i64_card100", Box::new(move || dict_i64_card100(rows))),
        (
            "dict_dec128_card100",
            Box::new(move || dict_dec128_card100(rows)),
        ),
        ("bool_random", Box::new(move || bools(rows, 0.0, false))),
        (
            "bool_random_null10",
            Box::new(move || bools(rows, 0.1, false)),
        ),
        ("bool_runs", Box::new(move || bools(rows, 0.0, true))),
        (
            "decimal128_random",
            Box::new(move || decimal128(rows, None, 0.0)),
        ),
        (
            "decimal128_card100",
            Box::new(move || decimal128(rows, Some(100), 0.0)),
        ),
        (
            "decimal128_random_null10",
            Box::new(move || decimal128(rows, None, 0.1)),
        ),
        ("fsb16_random", Box::new(move || fsb16(rows, None))),
        ("fsb16_card4k", Box::new(move || fsb16(rows, Some(4096)))),
        ("list_i64", Box::new(move || list_i64(rows, 0.1))),
        ("list_i64_non_null", Box::new(move || list_i64(rows, 0.0))),
        ("list_str_c4k_l32", Box::new(move || list_str(rows))),
        ("struct_non_null", Box::new(move || struct_of(rows, false))),
        ("struct_nullable", Box::new(move || struct_of(rows, true))),
        ("map_str_i64", Box::new(move || map_str_i64(rows))),
        ("list_struct", Box::new(move || list_struct(rows))),
        ("list_list_i32", Box::new(move || list_list_i32(rows))),
    ]
}

fn write_old(batch: &RecordBatch, props: &OldProperties, out: &mut Vec<u8>) {
    out.clear();
    let props = Some(props.clone());
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut *out, batch.schema(), props).unwrap();
    writer.write(batch).unwrap();
    black_box(writer.close().unwrap());
}

fn write_new(
    batch: &RecordBatch,
    props: &WriterProperties,
    out: &mut Vec<u8>,
) -> Result<(), ParquetError> {
    out.clear();
    let props = Some(props.clone());
    let mut writer = par1_writer::ArrowWriter::try_new(&mut *out, batch.schema(), props)?;
    writer.write(batch)?;
    black_box(writer.close()?);
    Ok(())
}

/// Whether `name` is among the comma-separated `PAR1_BENCH_CASES`, if set.
fn selected(name: &str) -> bool {
    std::env::var("PAR1_BENCH_CASES").map_or(true, |cases| cases.split(',').any(|c| c == name))
}

fn bench(c: &mut Criterion) {
    let rows = rows();
    let (old_props, props) = props();

    for (name, make) in cases(rows) {
        if !selected(name) {
            continue;
        }

        let batch = make();
        let mut out = Vec::with_capacity(batch.get_array_memory_size() * 2 + (1 << 20));
        write_old(&batch, &old_props, &mut out);
        let old_size = out.len();
        let new_supported = match write_new(&batch, &props, &mut out) {
            Ok(()) => true,
            Err(ParquetError::NYI(_)) => false,
            Err(e) => panic!("{name}: {e}"),
        };

        if new_supported {
            println!("size {name} old={old_size} new={}", out.len());
        } else {
            println!("size {name} old={old_size} new=NYI");
        }

        let mut group = c.benchmark_group(name);
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("old", |b| {
            b.iter(|| write_old(&batch, &old_props, &mut out));
        });

        if new_supported {
            group.bench_function("new", |b| {
                b.iter(|| write_new(&batch, &props, &mut out).unwrap());
            });
        }

        group.finish();
    }
}

/// Times both writers on each selected case alternately, `reps` times, and
/// prints the fastest run of each in milliseconds: on a busy machine this is
/// steadier than criterion's means. `PAR1_BEST_WRITERS=new` times only the new
/// writer, for comparing builds.
fn best_of(reps: usize) {
    let rows = rows();
    let (old_props, props) = props();
    let old = std::env::var("PAR1_BEST_WRITERS").map_or(true, |w| w.contains("old"));

    for (name, make) in cases(rows) {
        if !selected(name) {
            continue;
        }

        let batch = make();
        let mut out = Vec::with_capacity(batch.get_array_memory_size() * 2 + (1 << 20));

        if write_new(&batch, &props, &mut out).is_err() {
            continue;
        }

        let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);

        for _ in 0..reps {
            if old {
                let t = std::time::Instant::now();
                write_old(&batch, &old_props, &mut out);
                t_old = t_old.min(t.elapsed().as_secs_f64());
            }

            let t = std::time::Instant::now();
            write_new(&batch, &props, &mut out).unwrap();
            t_new = t_new.min(t.elapsed().as_secs_f64());
        }

        let ms = |t: f64| if t == f64::MAX { f64::NAN } else { t * 1e3 };

        println!(
            "best {name:<24} old {:8.2} new {:8.2} old/new {:5.2} bytes {}",
            ms(t_old),
            ms(t_new),
            t_old / t_new,
            out.len()
        );
    }
}

criterion_group!(benches, bench);

fn main() {
    if let Some(reps) = std::env::var("PAR1_BEST").ok().and_then(|v| v.parse().ok()) {
        best_of(reps);
        return;
    }

    benches();
    Criterion::default().configure_from_args().final_summary();
}
