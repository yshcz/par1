//! Cross-reads files of this writer and of `parquet::arrow::ArrowWriter` with
//! the DuckDB command line, which must find the same rows both ways, the same
//! per-column aggregates and the same rows for filters on values of the data.
//!
//! Needs the `duckdb` binary, so it is ignored by default:
//! `DUCKDB=/path/to/duckdb PAR1_DUCKDB_DIR=/tmp/pw cargo test --release
//! -p par1-writer --test duckdb -- --ignored`. `DUCKDB` defaults to
//! `duckdb` on the path and `PAR1_DUCKDB_DIR` to a directory under the
//! system temporary one, which keeps the files and `compare.sql`.

use crate::helpers;
use crate::helpers::bloom;

use std::fmt::Write as _;
use std::process::{Command, Stdio};
use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use arrow::util::display::array_value_to_string;
use helpers::{write_new, write_old};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::{
    EnabledStatistics, WriterProperties, WriterPropertiesBuilder, WriterVersion,
};
use parquet::schema::types::ColumnPath;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Whether DuckDB reads `DELTA_BYTE_ARRAY` pages of the column `c`: of
/// fixed-length byte arrays only without a logical type, whichever the
/// writer.
fn duckdb_reads_delta_bytes(c: &parquet::schema::types::ColumnDescriptor) -> bool {
    c.physical_type() != parquet::basic::Type::FIXED_LEN_BYTE_ARRAY
        || (c.logical_type_ref().is_none()
            && c.converted_type() == parquet::basic::ConvertedType::NONE)
}

/// `builder` with an encoding for every leaf column of `schema`, one the
/// reference accepts for its physical type and DuckDB reads: if `explicit`,
/// `DELTA_BINARY_PACKED` for integers, `BYTE_STREAM_SPLIT` for floats, `RLE`
/// for booleans, `DELTA_BYTE_ARRAY` for fixed-length byte arrays, and for
/// byte arrays `DELTA_LENGTH_BYTE_ARRAY` and `DELTA_BYTE_ARRAY` in turn;
/// else the defaults. DuckDB rejects `BYTE_STREAM_SPLIT` on other types than
/// floats and `DELTA_BYTE_ARRAY` on fixed-length byte arrays of logical
/// types, from either writer, so those are PLAIN.
fn encodings(
    schema: &Schema,
    explicit: bool,
    mut builder: WriterPropertiesBuilder,
) -> WriterPropertiesBuilder {
    use parquet::basic::Type;
    let parquet = parquet::arrow::ArrowSchemaConverter::new()
        .convert(schema)
        .unwrap();

    for (i, c) in parquet.columns().iter().enumerate() {
        let encoding = match c.physical_type() {
            Type::FIXED_LEN_BYTE_ARRAY if !duckdb_reads_delta_bytes(c) => Encoding::PLAIN,
            _ if !explicit => continue,
            Type::BOOLEAN => Encoding::RLE,
            Type::INT32 | Type::INT64 => Encoding::DELTA_BINARY_PACKED,
            Type::FLOAT | Type::DOUBLE => Encoding::BYTE_STREAM_SPLIT,
            Type::BYTE_ARRAY if i % 2 == 0 => Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Type::BYTE_ARRAY | Type::FIXED_LEN_BYTE_ARRAY => Encoding::DELTA_BYTE_ARRAY,
            Type::INT96 => Encoding::PLAIN,
        };

        builder = builder.set_column_encoding(c.path().clone(), encoding);
    }

    builder
}

fn dataset(rng: &mut StdRng, n: usize) -> RecordBatch {
    let valid = |rng: &mut StdRng, d: f64| !rng.random_bool(d);
    let mut fields = vec![];
    let mut cols: Vec<ArrayRef> = vec![];
    let mut add = |name: &str, nullable: bool, array: ArrayRef| {
        fields.push(Field::new(name, array.data_type().clone(), nullable));
        cols.push(array);
    };

    let v: Vec<Option<i32>> = (0..n)
        .map(|i| valid(rng, 0.1).then(|| rng.random_range(-1000..1000) + (i as i32 / 1000)))
        .collect();

    add("i32", true, Arc::new(Int32Array::from(v)));
    let v: Vec<i64> = (0..n).map(|i| (n - i) as i64 * 3 - 7).collect();
    add("i64_desc", false, Arc::new(Int64Array::from(v)));

    // Few values whose range widens past the direct table as rows go on
    let v: Vec<i64> = (0..n)
        .map(|i| (i as i64 % 50) << (2 * (i / 10_000)))
        .collect();

    add("i64_widening", false, Arc::new(Int64Array::from(v)));
    let v: Vec<Option<u32>> = (0..n)
        .map(|_| valid(rng, 0.2).then(|| rng.random()))
        .collect();

    add("u32", true, Arc::new(UInt32Array::from(v)));

    // Few values above the signed maximum, so only unsigned order is right
    let v: Vec<Option<u64>> = (0..n)
        .map(|_| valid(rng, 0.2).then(|| (1 << 63) + rng.random_range(0..300u64)))
        .collect();

    add("u64_dense", true, Arc::new(UInt64Array::from(v)));
    let v: Vec<Option<u64>> = (0..n)
        .map(|_| valid(rng, 0.2).then(|| rng.random()))
        .collect();

    add("u64", true, Arc::new(UInt64Array::from(v)));
    let v: Vec<Option<u8>> = (0..n)
        .map(|_| valid(rng, 0.2).then(|| rng.random()))
        .collect();

    add("u8", true, Arc::new(UInt8Array::from(v)));
    let v: Vec<Option<f64>> = (0..n)
        .map(|_| {
            valid(rng, 0.1).then(|| match rng.random_range(0..20) {
                0 => f64::NAN,
                1 => -0.0,
                2 => 0.0,
                3 => f64::INFINITY,
                _ => rng.random::<f64>() * 100.0 - 50.0,
            })
        })
        .collect();

    add("f64", true, Arc::new(Float64Array::from(v)));

    // Few values, with NaNs of several payloads and both zeros
    let specials = [
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7ff8_0000_0000_0001),
        0.0,
        -0.0,
    ];
    let v: Vec<Option<f64>> = (0..n)
        .map(|_| {
            valid(rng, 0.1).then(|| match rng.random_range(0..10) {
                0 => specials[rng.random_range(0..specials.len())],
                _ => rng.random_range(0..400) as f64 / 8.0 - 25.0,
            })
        })
        .collect();

    add("f64_dict", true, Arc::new(Float64Array::from(v)));
    let v: Vec<Option<f32>> = (0..n)
        .map(|_| valid(rng, 0.5).then(|| rng.random::<f32>()))
        .collect();

    add("f32", true, Arc::new(Float32Array::from(v)));
    let v: Vec<Option<f32>> = (0..n)
        .map(|_| valid(rng, 0.3).then(|| rng.random_range(-20..20) as f32 / 4.0))
        .collect();

    add("f32_dict", true, Arc::new(Float32Array::from(v)));
    let v: Vec<Option<i32>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_range(0..30000)))
        .collect();

    add("date", true, Arc::new(Date32Array::from(v)));
    let v: Vec<Option<i64>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_range(0..1000) * 86_400_000))
        .collect();

    add("date64", true, Arc::new(Date64Array::from(v)));
    let v: Vec<Option<i64>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_range(0..2_000_000_000_000_000)))
        .collect();

    add("ts", true, Arc::new(TimestampMicrosecondArray::from(v)));
    let v: Vec<Option<i64>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| 1_700_000_000_000 + rng.random_range(0..500) * 1000))
        .collect();

    add(
        "ts_dict",
        true,
        Arc::new(TimestampMillisecondArray::from(v)),
    );
    let v: Vec<Option<i128>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_range(-99999999..99999999)))
        .collect();

    let array = Decimal128Array::from(v)
        .with_precision_and_scale(9, 2)
        .unwrap();

    add("dec", true, Arc::new(array));
    let v: Vec<Option<i128>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_range(-999999999999999999..999999999999999999)))
        .collect();

    let array = Decimal128Array::from(v)
        .with_precision_and_scale(18, 3)
        .unwrap();

    add("dec18", true, Arc::new(array));
    let v: Vec<Option<i128>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_range(0..40) * 25))
        .collect();

    let array = Decimal128Array::from(v)
        .with_precision_and_scale(18, 3)
        .unwrap();

    add("dec18_dict", true, Arc::new(array));
    let words = [
        "alpha",
        "beta",
        "",
        "gamma",
        "\u{10ffff}x",
        "é",
        &"z".repeat(73),
    ];
    let v: Vec<Option<&str>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| words[rng.random_range(0..words.len())]))
        .collect();

    add("s_dict", true, Arc::new(StringArray::from(v)));

    // One value: keys of bit width 0
    let v: Vec<Option<&str>> = (0..n).map(|_| valid(rng, 0.3).then_some("only")).collect();
    add("s_one", true, Arc::new(StringViewArray::from(v)));

    // Almost unique: the dictionary is abandoned
    let v: Vec<Option<String>> = (0..n)
        .map(|i| {
            valid(rng, 0.05)
                .then(|| format!("key-{:08}-{}", rng.random_range(0..1_000_000), i % 13))
        })
        .collect();

    add("s_high", true, Arc::new(LargeStringArray::from(v)));

    // Outgrows the dictionary page limit: falls back
    let v: Vec<Option<String>> = (0..n)
        .map(|_| valid(rng, 0.05).then(|| format!("m{}", rng.random_range(0..30_000))))
        .collect();

    add("s_mid", true, Arc::new(StringViewArray::from(v)));
    let v: Vec<Option<Vec<u8>>> = (0..n)
        .map(|_| {
            valid(rng, 0.1).then(|| {
                let len = rng.random_range(0..40);
                (0..len)
                    .map(|_| [0u8, 0xff, 7][rng.random_range(0..3)])
                    .collect()
            })
        })
        .collect();

    add(
        "bin",
        true,
        Arc::new(BinaryArray::from(
            v.iter().map(|x| x.as_deref()).collect::<Vec<_>>(),
        )),
    );
    add(
        "bin_view",
        true,
        Arc::new(BinaryViewArray::from(
            v.iter().map(|x| x.as_deref()).collect::<Vec<_>>(),
        )),
    );
    let v: Vec<Option<bool>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_bool(0.3)))
        .collect();

    add("bool", true, Arc::new(BooleanArray::from(v)));
    let v: Vec<bool> = (0..n).map(|i| (i / 777) % 3 == 0).collect();
    add("bool_runs", false, Arc::new(BooleanArray::from(v)));

    // UUID-like: almost unique, the dictionary is abandoned
    let v: Vec<Option<[u8; 16]>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random::<[u8; 16]>()))
        .collect();

    let array = FixedSizeBinaryArray::try_from_sparse_iter_with_size(v.into_iter(), 16).unwrap();
    add("fsb16", true, Arc::new(array));
    let v: Vec<Option<[u8; 3]>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| [0, 0x80, 0xff].map(|b| b ^ rng.random_range(0..4u8))))
        .collect();

    let array = FixedSizeBinaryArray::try_from_sparse_iter_with_size(v.into_iter(), 3).unwrap();
    add("fsb3_dict", true, Arc::new(array));
    let bound = 10i128.pow(30) - 1;
    let v: Vec<Option<i128>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_range(-bound..=bound)))
        .collect();

    let array = Decimal128Array::from(v)
        .with_precision_and_scale(30, 6)
        .unwrap();

    add("dec30", true, Arc::new(array));
    let v: Vec<Option<i128>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_range(-60..60) * 10i128.pow(25)))
        .collect();

    let array = Decimal128Array::from(v)
        .with_precision_and_scale(38, 2)
        .unwrap();

    add("dec38_dict", true, Arc::new(array));
    let v: Vec<Option<<Float16Type as ArrowPrimitiveType>::Native>> = (0..n)
        .map(|_| {
            valid(rng, 0.1).then(|| match rng.random_range(0..20) {
                0 => <Float16Type as ArrowPrimitiveType>::Native::NAN,
                1 => <Float16Type as ArrowPrimitiveType>::Native::NEG_ZERO,
                _ => <Float16Type as ArrowPrimitiveType>::Native::from_f32(
                    rng.random_range(-500..500) as f32 / 4.0,
                ),
            })
        })
        .collect();

    add("f16", true, Arc::new(Float16Array::from(v)));
    let v: Vec<Option<i32>> = (0..n)
        .map(|_| valid(rng, 0.1).then(|| rng.random_range(-1000..1000)))
        .collect();

    add("ym", true, Arc::new(IntervalYearMonthArray::from(v)));
    add(
        "all_null",
        true,
        Arc::new(StringArray::from(vec![None::<&str>; n])),
    );
    add(
        "all_null_i",
        true,
        Arc::new(Int32Array::from(vec![None; n])),
    );
    RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).unwrap()
}

/// The SQL literal of row `i` of `array`, typed like the column.
fn literal(array: &dyn Array, i: usize) -> Option<String> {
    if array.is_null(i) {
        return None;
    }

    let text = array_value_to_string(array, i).unwrap();
    let quoted = |s: &str| format!("'{}'", s.replace('\'', "''"));

    Some(match array.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => {
            let s = array_value_to_string(array, i).unwrap();
            if s.contains('\0') {
                return None;
            }
            quoted(&s)
        }
        // No literals of these
        DataType::Interval(_) => return None,
        DataType::Binary | DataType::BinaryView | DataType::FixedSizeBinary(_) => {
            let bytes = arrow::compute::cast(&array.slice(i, 1), &DataType::Binary).unwrap();
            let hex = bytes
                .as_binary::<i32>()
                .value(0)
                .iter()
                .fold(String::new(), |mut h, b| {
                    write!(h, "{b:02X}").unwrap();
                    h
                });

            format!("unhex('{hex}')")
        }
        DataType::Float16 | DataType::Float32 => format!("{}::FLOAT", quoted(&text)),
        DataType::Float64 => format!("{}::DOUBLE", quoted(&text)),
        DataType::Date32 => format!("{}::DATE", quoted(&text)),
        // Written as INT64 without a date annotation
        DataType::Date64 => array.as_primitive::<Date64Type>().value(i).to_string(),
        DataType::Timestamp(..) => format!("{}::TIMESTAMP", quoted(&text)),
        DataType::Decimal128(p, s) => format!("{}::DECIMAL({p}, {s})", quoted(&text)),
        _ => text,
    })
}

fn compare_sql(name: &str, new: &str, old: &str, batch: &RecordBatch) -> String {
    let mut sql = String::new();
    let n = batch.num_rows();

    // Each query returns rows only on a difference
    writeln!(
        sql,
        "SELECT '{name} rows', count(*) FROM '{new}' HAVING count(*) != {n};"
    )
    .unwrap();

    for (a, b) in [(new, old), (old, new)] {
        writeln!(
            sql,
            "SELECT '{name} {a} except {b}', count(*) FROM (SELECT * FROM '{a}' EXCEPT ALL SELECT * FROM '{b}') HAVING count(*) > 0;"
        )
        .unwrap();
    }

    for (c, field) in batch.schema().fields().iter().enumerate() {
        let col = field.name();
        let aggregates = format!("count({col}), min({col}), max({col}), sum(hash({col}))");
        writeln!(
            sql,
            "SELECT '{name} {col} aggregates', * FROM (SELECT {aggregates} FROM '{new}' EXCEPT ALL SELECT {aggregates} FROM '{old}');"
        )
        .unwrap();
        let array = batch.column(c);
        let rows = [0, 1, 777, n / 3, n - 1];
        let literals = rows.iter().filter_map(|&i| literal(array.as_ref(), i));

        for lit in literals.collect::<std::collections::BTreeSet<_>>() {
            for op in ["=", "<", ">", "<=", ">=", "IS DISTINCT FROM"] {
                let count =
                    |f: &str| format!("(SELECT count(*) FROM '{f}' WHERE {col} {op} {lit})");
                let label = format!("{name} {col} {op} {lit}").replace('\'', "''");

                writeln!(
                    sql,
                    "SELECT '{label}', a, b FROM (SELECT {} AS a, {} AS b) WHERE a != b;",
                    count(new),
                    count(old)
                )
                .unwrap();
            }
        }
    }

    sql
}

#[test]
#[ignore = "needs the duckdb command line (DUCKDB)"]
fn duckdb_reads_both_writers_alike() {
    let dir = std::env::var("PAR1_DUCKDB_DIR").map_or_else(
        |_| std::env::temp_dir().join("par1-writer-duckdb"),
        std::path::PathBuf::from,
    );

    std::fs::create_dir_all(&dir).unwrap();
    let batch = dataset(&mut StdRng::seed_from_u64(42), 150_000);
    let schema = batch.schema();
    let batches: Vec<RecordBatch> = (0..150).map(|i| batch.slice(i * 1000, 1000)).collect();
    let props_sets: Vec<(&str, WriterProperties)> = vec![
        ("default", WriterProperties::default()),
        (
            "small",
            WriterProperties::builder()
                .set_max_row_group_row_count(Some(40_000))
                .set_data_page_row_count_limit(3000)
                .set_dictionary_page_size_limit(64 << 10)
                .set_column_dictionary_enabled(ColumnPath::from("bin"), false)
                .set_write_page_header_statistics(true)
                .build(),
        ),
        (
            "chunkstats",
            WriterProperties::builder()
                .set_statistics_enabled(EnabledStatistics::Chunk)
                .set_max_row_group_row_count(Some(33_333))
                .set_statistics_truncate_length(Some(3))
                .build(),
        ),
        (
            "plain",
            WriterProperties::builder()
                .set_dictionary_enabled(false)
                .set_data_page_size_limit(4096)
                .set_column_index_truncate_length(Some(2))
                .build(),
        ),
        (
            "snappy",
            WriterProperties::builder()
                .set_compression(Compression::SNAPPY)
                .build(),
        ),
        (
            "zstd_v2",
            encodings(&schema, false, WriterProperties::builder())
                .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).unwrap()))
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_max_row_group_row_count(Some(40_000))
                .set_data_page_row_count_limit(3000)
                .set_write_page_header_statistics(true)
                .build(),
        ),
        (
            "lz4_v2_plain",
            WriterProperties::builder()
                .set_compression(Compression::LZ4_RAW)
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_dictionary_enabled(false)
                .set_encoding(Encoding::PLAIN)
                .set_data_page_size_limit(8192)
                .build(),
        ),
        // The encodings of Data Page v2 without a dictionary
        (
            "v2_nodict",
            encodings(&schema, false, WriterProperties::builder())
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_dictionary_enabled(false)
                .set_max_row_group_row_count(Some(60_000))
                .set_data_page_size_limit(16 << 10)
                .build(),
        ),
        (
            "explicit_v1",
            encodings(&schema, true, WriterProperties::builder())
                .set_dictionary_page_size_limit(16 << 10)
                .build(),
        ),
        (
            "explicit_v2_nodict_snappy",
            encodings(&schema, true, WriterProperties::builder())
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_compression(Compression::SNAPPY)
                .set_dictionary_enabled(false)
                .set_write_page_header_statistics(true)
                .build(),
        ),
    ];
    let mut sql = String::new();
    for (name, props) in props_sets {
        let new = write_new(&schema, &batches, Some(props.clone()));
        let old = write_old(&schema, &batches, Some(props));

        if name == "default" {
            // The numeric columns of few values are dictionary encoded
            let (_, metadata) = helpers::read(&new);

            for col in [
                "i64_widening",
                "u64_dense",
                "f64_dict",
                "f32_dict",
                "ts_dict",
                "dec18_dict",
                "fsb3_dict",
                "dec38_dict",
            ] {
                let c = schema.index_of(col).unwrap();
                let chunk = metadata.row_group(0).column(c);
                assert!(chunk.dictionary_page_offset().is_some(), "{col}");
            }
        }

        let (new_name, old_name) = (format!("{name}_new.parquet"), format!("{name}_old.parquet"));
        std::fs::write(dir.join(&new_name), &new).unwrap();
        std::fs::write(dir.join(&old_name), &old).unwrap();
        sql.push_str(&compare_sql(name, &new_name, &old_name, &batch));
    }

    std::fs::write(dir.join("compare.sql"), &sql).unwrap();
    let duckdb = std::env::var("DUCKDB").unwrap_or_else(|_| "duckdb".to_string());
    let output = Command::new(duckdb)
        .args(["-csv", "-noheader", "-bail", "-f", "compare.sql"])
        .current_dir(&dir)
        .stdin(Stdio::null())
        .output()
        .expect("duckdb");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    eprintln!(
        "{} queries in {}",
        sql.lines().count(),
        dir.join("compare.sql").display()
    );
    assert!(output.status.success() && stderr.is_empty(), "{stderr}");
    assert!(stdout.trim().is_empty(), "differences:\n{stdout}");
}

/// Point queries and DuckDB's bloom filter probes for each column, the same
/// for both files, with the values of `batch` and of `absent`, rows of
/// other values.
fn bloom_sql(
    name: &str,
    new: &str,
    old: &str,
    batch: &RecordBatch,
    absent: &RecordBatch,
) -> String {
    let mut sql = String::new();
    for (c, field) in batch.schema().fields().iter().enumerate() {
        let col = field.name();
        let n = batch.num_rows();
        let present = [0, 1, 777, n / 3, n - 1].map(|i| (batch.column(c), i));
        let others = [0, 5, 999].map(|i| (absent.column(c), i));
        let literals = present
            .iter()
            .chain(&others)
            .filter_map(|(a, i)| literal(a.as_ref(), *i));

        for lit in literals.collect::<std::collections::BTreeSet<_>>() {
            let label = format!("{name} {col} {lit}").replace('\'', "''");
            let count = |f: &str| format!("(SELECT count(*) FROM '{f}' WHERE {col} = {lit})");
            writeln!(
                sql,
                "SELECT '{label} rows', a, b FROM (SELECT {} AS a, {} AS b) WHERE a != b;",
                count(new),
                count(old)
            )
            .unwrap();
            let probe = |f: &str| {
                format!(
                    "SELECT row_group_id, bloom_filter_excludes FROM parquet_bloom_probe('{f}', '{col}', {lit})"
                )
            };

            for (a, b) in [(new, old), (old, new)] {
                writeln!(
                    sql,
                    "SELECT '{label} probe {a}', * FROM ({} EXCEPT ALL {});",
                    probe(a),
                    probe(b)
                )
                .unwrap();
            }

            writeln!(
                sql,
                "INSERT INTO excluded SELECT count(*) FROM parquet_bloom_probe('{new}', '{col}', {lit}) WHERE bloom_filter_excludes;"
            )
            .unwrap();
        }
    }

    sql
}

#[test]
#[ignore = "needs the duckdb command line (DUCKDB)"]
fn duckdb_bloom_filters_prune_alike() {
    let dir = std::env::var("PAR1_DUCKDB_DIR").map_or_else(
        |_| std::env::temp_dir().join("par1-writer-duckdb"),
        std::path::PathBuf::from,
    );

    std::fs::create_dir_all(&dir).unwrap();
    let batch = dataset(&mut StdRng::seed_from_u64(42), 150_000);
    let absent = dataset(&mut StdRng::seed_from_u64(7), 1000);
    let schema = batch.schema();
    let batches: Vec<RecordBatch> = (0..150).map(|i| batch.slice(i * 1000, 1000)).collect();
    let props_sets: Vec<(&str, WriterProperties)> = vec![
        (
            "bloom",
            WriterProperties::builder()
                .set_bloom_filter_enabled(true)
                .build(),
        ),
        (
            "bloom_end_small",
            WriterProperties::builder()
                .set_bloom_filter_enabled(true)
                .set_bloom_filter_fpp(0.01)
                .set_bloom_filter_max_ndv(5000)
                .set_bloom_filter_position(parquet::file::properties::BloomFilterPosition::End)
                .set_max_row_group_row_count(Some(40_000))
                .set_dictionary_page_size_limit(16 << 10)
                .build(),
        ),
        (
            "bloom_plain_v2",
            encodings(&schema, false, WriterProperties::builder())
                .set_bloom_filter_enabled(true)
                .set_bloom_filter_max_ndv(200_000)
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_dictionary_enabled(false)
                .set_compression(Compression::SNAPPY)
                .build(),
        ),
        (
            "bloom_some_columns",
            WriterProperties::builder()
                .set_column_bloom_filter_enabled(ColumnPath::from("i32"), true)
                .set_column_bloom_filter_enabled(ColumnPath::from("s_high"), true)
                .set_column_bloom_filter_fpp(ColumnPath::from("dec18"), 0.2)
                .set_bloom_filter_for_dictionary_encoded_chunks(false)
                .build(),
        ),
    ];
    let mut sql = String::from("CREATE TABLE excluded (n BIGINT);\n");
    for (name, props) in props_sets {
        let new = write_new(&schema, &batches, Some(props.clone()));
        let old = write_old(&schema, &batches, Some(props));
        let (new_name, old_name) = (format!("{name}_new.parquet"), format!("{name}_old.parquet"));
        std::fs::write(dir.join(&new_name), &new).unwrap();
        std::fs::write(dir.join(&old_name), &old).unwrap();
        sql.push_str(&compare_sql(name, &new_name, &old_name, &batch));
        sql.push_str(&bloom_sql(name, &new_name, &old_name, &batch, &absent));
    }

    // DuckDB reads the filters: some probes of other values are excluded
    sql.push_str("SELECT 'no row group excluded' FROM excluded HAVING sum(n) = 0;\n");
    std::fs::write(dir.join("bloom.sql"), &sql).unwrap();
    let duckdb = std::env::var("DUCKDB").unwrap_or_else(|_| "duckdb".to_string());
    let output = Command::new(duckdb)
        .args(["-csv", "-noheader", "-bail", "-f", "bloom.sql"])
        .current_dir(&dir)
        .stdin(Stdio::null())
        .output()
        .expect("duckdb");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    eprintln!(
        "{} queries in {}",
        sql.lines().count(),
        dir.join("bloom.sql").display()
    );
    assert!(output.status.success() && stderr.is_empty(), "{stderr}");
    assert!(stdout.trim().is_empty(), "differences:\n{stdout}");
}

/// Nested columns: lists of every kind, structs, maps, and their nestings.
fn nested_dataset(rng: &mut StdRng, n: usize) -> RecordBatch {
    use helpers::flba::drawn_ids;
    use helpers::nested::{Shape, random_array};
    let item = |t: DataType, nullable: bool| Arc::new(Field::new_list_field(t, nullable));
    let map = |k: DataType, v: DataType| {
        let entries = Field::new(
            "entries",
            DataType::Struct(
                vec![Field::new("key", k, false), Field::new("value", v, true)].into(),
            ),
            false,
        );

        DataType::Map(Arc::new(entries), false)
    };

    let fields = vec![
        Field::new("li", DataType::List(item(DataType::Int32, true)), true),
        Field::new("ls", DataType::List(item(DataType::Utf8, true)), true),
        Field::new(
            "lls",
            DataType::LargeList(item(DataType::Int64, false)),
            false,
        ),
        Field::new(
            "fl",
            DataType::FixedSizeList(item(DataType::Float64, true), 3),
            true,
        ),
        Field::new(
            "st",
            DataType::Struct(
                vec![
                    Field::new("a", DataType::Int64, true),
                    Field::new("l", DataType::List(item(DataType::Utf8, true)), true),
                    Field::new("b", DataType::Boolean, false),
                ]
                .into(),
            ),
            true,
        ),
        Field::new("m", map(DataType::Utf8, DataType::Int64), true),
        Field::new(
            "lst",
            DataType::List(item(
                DataType::Struct(
                    vec![
                        Field::new("x", DataType::Int32, true),
                        Field::new("y", DataType::Utf8, true),
                    ]
                    .into(),
                ),
                true,
            )),
            true,
        ),
        Field::new(
            "ll",
            DataType::List(item(DataType::List(item(DataType::Int32, true)), true)),
            true,
        ),
    ];
    let shape = Shape {
        null_density: Some(0.1),
        gaps: 0.5,
        ..Shape::default()
    };

    let mut leaf = |rng: &mut StdRng, dt: &DataType, len: usize, nullable: bool| {
        let density = if nullable { 0.1 } else { 0.0 };
        helpers::array_of(dt, &drawn_ids(len, density, 500, rng))
    };

    let schema = Arc::new(Schema::new(fields));
    let cols = schema
        .fields()
        .iter()
        .map(|f| random_array(rng, f, n, &shape, &mut leaf))
        .collect();

    RecordBatch::try_new(schema, cols).unwrap()
}

/// Queries of `file` that unnest and filter the columns of
/// [`nested_dataset`], each returning one row.
fn nested_queries(file: &str) -> Vec<(&'static str, String)> {
    let q = |label, body: &str| (label, body.replace("$f", &format!("'{file}'")));

    vec![
        q(
            "li unnest",
            "SELECT count(x), sum(x), min(x) FROM (SELECT unnest(li) AS x FROM $f) WHERE x > 1000",
        ),
        q(
            "li len",
            "SELECT sum(len(li)), count(li), count(*) FILTER (WHERE len(li) = 0) FROM $f",
        ),
        q(
            "ls unnest",
            "SELECT count(*), max(s) FROM (SELECT unnest(ls) AS s FROM $f) WHERE s LIKE 'value-1%'",
        ),
        q(
            "lls",
            "SELECT sum(x) FROM (SELECT unnest(lls) AS x FROM $f)",
        ),
        q(
            "fl",
            "SELECT count(*), sum(fl[2]) FROM $f WHERE fl[1] IS NOT NULL",
        ),
        q(
            "st",
            "SELECT count(*), sum(st.a), sum(len(st.l)) FROM $f WHERE st.b",
        ),
        q(
            "st null",
            "SELECT count(*) FROM $f WHERE st IS NULL OR st.a IS NULL",
        ),
        q(
            "m keys",
            "SELECT count(*), min(k) FROM (SELECT unnest(map_keys(m)) AS k FROM $f) WHERE k > 'value-2'",
        ),
        q(
            "m values",
            "SELECT count(v), sum(v) FROM (SELECT unnest(map_values(m)) AS v FROM $f)",
        ),
        q(
            "lst",
            "SELECT count(*), sum(s.x) FROM (SELECT unnest(lst) AS s FROM $f) WHERE s.y IS NOT NULL",
        ),
        q(
            "ll",
            "SELECT count(x), sum(x) FROM (SELECT unnest(flatten(ll)) AS x FROM $f)",
        ),
        q("ll lens", "SELECT sum(len(ll)), count(ll) FROM $f"),
    ]
}

#[test]
#[ignore = "needs the duckdb command line (DUCKDB)"]
fn duckdb_reads_nested_columns_alike() {
    let dir = std::env::var("PAR1_DUCKDB_DIR").map_or_else(
        |_| std::env::temp_dir().join("par1-writer-duckdb"),
        std::path::PathBuf::from,
    );

    std::fs::create_dir_all(&dir).unwrap();
    let batch = nested_dataset(&mut StdRng::seed_from_u64(43), 60_000);
    let schema = batch.schema();
    let batches: Vec<RecordBatch> = (0..60).map(|i| batch.slice(i * 1000, 1000)).collect();
    let props_sets: Vec<(&str, WriterProperties)> = vec![
        ("nested_default", WriterProperties::default()),
        (
            "nested_small_v2_snappy",
            encodings(&schema, false, WriterProperties::builder())
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_compression(Compression::SNAPPY)
                .set_max_row_group_row_count(Some(25_000))
                .set_data_page_row_count_limit(700)
                .set_data_page_size_limit(4096)
                .set_write_page_header_statistics(true)
                .build(),
        ),
        (
            "nested_plain",
            WriterProperties::builder()
                .set_dictionary_enabled(false)
                .build(),
        ),
        (
            "nested_v2_nodict",
            encodings(&schema, false, WriterProperties::builder())
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_dictionary_enabled(false)
                .set_data_page_size_limit(8192)
                .build(),
        ),
        (
            "nested_explicit",
            encodings(&schema, true, WriterProperties::builder())
                .set_dictionary_page_size_limit(8192)
                .build(),
        ),
    ];
    let mut sql = String::new();
    let n = batch.num_rows();

    for (name, props) in props_sets {
        let new = write_new(&schema, &batches, Some(props.clone()));
        let old = write_old(&schema, &batches, Some(props));
        let (new_name, old_name) = (format!("{name}_new.parquet"), format!("{name}_old.parquet"));
        std::fs::write(dir.join(&new_name), &new).unwrap();
        std::fs::write(dir.join(&old_name), &old).unwrap();
        writeln!(
            sql,
            "SELECT '{name} rows', count(*) FROM '{new_name}' HAVING count(*) != {n};"
        )
        .unwrap();

        for (a, b) in [(&new_name, &old_name), (&old_name, &new_name)] {
            writeln!(
                sql,
                "SELECT '{name} {a} except {b}', count(*) FROM (SELECT * FROM '{a}' EXCEPT ALL SELECT * FROM '{b}') HAVING count(*) > 0;"
            )
            .unwrap();
        }

        for ((label, qn), (_, qo)) in nested_queries(&new_name)
            .into_iter()
            .zip(nested_queries(&old_name))
        {
            writeln!(
                sql,
                "SELECT '{name} {label}', a, b FROM (SELECT (SELECT t::VARCHAR FROM ({qn}) AS t) AS a, (SELECT t::VARCHAR FROM ({qo}) AS t) AS b) WHERE a IS DISTINCT FROM b;"
            )
            .unwrap();
        }
    }

    let script = dir.join("compare_nested.sql");
    std::fs::write(&script, &sql).unwrap();
    let duckdb = std::env::var("DUCKDB").unwrap_or_else(|_| "duckdb".to_string());
    let output = Command::new(duckdb)
        .args(["-csv", "-noheader", "-bail", "-f", "compare_nested.sql"])
        .current_dir(&dir)
        .stdin(Stdio::null())
        .output()
        .expect("duckdb");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    eprintln!("{} queries in {}", sql.lines().count(), script.display());
    assert!(output.status.success() && stderr.is_empty(), "{stderr}");
    assert!(stdout.trim().is_empty(), "differences:\n{stdout}");
}

/// Writes descending columns over many pages, PLAIN (`desc_plain_*`) and
/// dictionary encoded (`desc_dict_*`), for readers that prune pages with the
/// column index, such as parquet-java's `useColumnIndexFilter`.
#[test]
#[ignore = "writes files for an external reader (PAR1_DUCKDB_DIR)"]
fn write_descending_files() {
    let dir = std::env::var("PAR1_DUCKDB_DIR").expect("PAR1_DUCKDB_DIR");
    let n = 10_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("desc", DataType::Int64, false),
        Field::new("asc_str", DataType::Utf8, false),
    ]));

    for (name, dictionary, step) in [("plain", false, 1), ("dict", true, 10)] {
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values((0..n).map(|i| (n - i) / step))),
                Arc::new(StringArray::from_iter_values(
                    (0..n).map(|i| format!("{:06}", (n - i) / step)),
                )),
            ],
        )
        .unwrap();

        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(100)
            .set_write_batch_size(100)
            .set_dictionary_enabled(dictionary)
            .build();

        let batches = std::slice::from_ref(&batch);
        let new = write_new(&schema, batches, Some(props.clone()));
        let (_, metadata) = helpers::read(&new);
        let index = metadata.page_index_for_row_group(0);

        for c in 0..2 {
            let chunk = metadata.row_group(0).column(c);
            assert_eq!(chunk.dictionary_page_offset().is_some(), dictionary);
            let order = index.column_index(c).unwrap().get_boundary_order();
            assert_eq!(order, Some(parquet::basic::BoundaryOrder::DESCENDING));
        }

        std::fs::write(format!("{dir}/desc_{name}_new.parquet"), &new).unwrap();
        let old = write_old(&schema, batches, Some(props));
        std::fs::write(format!("{dir}/desc_{name}_old.parquet"), &old).unwrap();
    }
}

/// `a[i]` as a DuckDB literal of its type, `None` if null.
fn bloom_literal(a: &dyn Array, i: usize) -> Option<String> {
    let a = bloom::flatten(a);

    if a.is_null(i) {
        return None;
    }

    let s = arrow::util::display::array_value_to_string(a.as_ref(), i).ok()?;

    Some(match a.data_type() {
        DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8 => {
            format!("'{}'", s.replace('\'', "''"))
        }
        DataType::Date32 => format!("DATE '{s}'"),
        DataType::Timestamp(_, _) => {
            let raw = arrow::compute::cast(&a.slice(i, 1), &DataType::Int64).unwrap();
            format!(
                "make_timestamp({}::BIGINT)",
                raw.as_primitive::<Int64Type>().value(0)
            )
        }
        DataType::Boolean => s,
        DataType::Float64 if s == "NaN" => "'NaN'::DOUBLE".to_string(),
        DataType::Float64 => format!("'{s}'::DOUBLE"),
        DataType::Decimal128(p, sc) => format!("{s}::DECIMAL({p},{sc})"),
        _ => s,
    })
}

/// Point queries for values of every row group of columns in several
/// input forms, whose filters DuckDB probes (`parquet_bloom_probe`): no
/// filter of this writer excludes a row group that holds the value, and
/// the counts match those of the same file without filters and of
/// `parquet`'s file of the materialized rows.
#[test]
#[ignore = "needs the duckdb command line (DUCKDB)"]
fn duckdb_bloom_filters_hold_every_value() {
    let dir = std::env::var("PAR1_DUCKDB_DIR")
        .map_or_else(
            |_| std::env::temp_dir().join("par1-writer-duckdb"),
            std::path::PathBuf::from,
        )
        .join("bloom");

    std::fs::create_dir_all(&dir).unwrap();
    let mut rng = helpers::rng(21);
    let types = [
        DataType::Int8,
        DataType::UInt64,
        DataType::Int32,
        DataType::Date32,
        DataType::Timestamp(TimeUnit::Microsecond, None),
        DataType::Decimal128(9, 2),
        DataType::Decimal128(30, 2),
        DataType::Float64,
        DataType::Utf8,
        DataType::Utf8View,
        DataType::Boolean,
    ];
    let forms = [
        bloom::Form::Plain,
        bloom::Form::DictDict,
        bloom::Form::ReeDict,
        bloom::Form::DictRee,
        bloom::Form::Ree,
    ];
    let n_rg = 6;
    let rows_rg = 2000;
    let mut fields = vec![];
    let mut parts_by_col: Vec<Vec<ArrayRef>> = vec![];
    for (ti, dt) in types.iter().enumerate() {
        let form = forms[ti % forms.len()];

        // Each row group: the extremes of the pool, so min/max cannot prune,
        // and a disjoint set of other values.
        let p = bloom::pool(dt, 4000, 0.0, &mut rng);
        let mut parts = vec![];
        for rg in 0..n_rg {
            let lo = rg * 600;
            let mut idx: Vec<u32> = (0..rows_rg)
                .map(|_| (lo + rng.random_range(0..600)) as u32)
                .collect();

            idx[0] = 3600;
            idx[1] = 3601;
            let sub = arrow::compute::take(p.as_ref(), &UInt32Array::from(idx), None).unwrap();
            parts.push(bloom::input(form, &sub, rows_rg, 0.05, &mut rng));
        }

        fields.push(Field::new(
            format!("c{ti}"),
            parts[0].data_type().clone(),
            true,
        ));
        parts_by_col.push(parts);
    }

    let schema = Arc::new(Schema::new(fields));
    let batches: Vec<RecordBatch> = (0..n_rg)
        .map(|rg| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                parts_by_col.iter().map(|p| Arc::clone(&p[rg])).collect(),
            )
            .unwrap()
        })
        .collect();

    let cols: Vec<ArrayRef> = parts_by_col
        .iter()
        .map(|parts| {
            let flat: Vec<ArrayRef> = parts.iter().map(|a| bloom::flatten(a.as_ref())).collect();
            let refs: Vec<&dyn Array> = flat.iter().map(|a| a.as_ref()).collect();
            arrow::compute::concat(&refs).unwrap()
        })
        .collect();

    let mut sql = String::new();
    use parquet::file::properties::BloomFilterPosition;

    for (pi, position) in [BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End]
        .into_iter()
        .enumerate()
    {
        let props = WriterProperties::builder()
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_position(position)
            .set_max_row_group_row_count(Some(rows_rg))
            .set_dictionary_page_size_limit(if pi == 0 { 1 << 20 } else { 600 })
            .set_writer_version(WriterVersion::PARQUET_1_0)
            .build();

        let new = bloom::write_new(&schema, &batches, props.clone()).unwrap();
        let plain = bloom::write_new(
            &schema,
            &batches,
            props
                .clone()
                .into_builder()
                .set_bloom_filter_enabled(false)
                .build(),
        )
        .unwrap();

        let flat_schema = Arc::new(Schema::new(
            cols.iter()
                .enumerate()
                .map(|(i, c)| Field::new(format!("c{i}"), c.data_type().clone(), true))
                .collect::<Vec<_>>(),
        ));

        let flat_batches: Vec<RecordBatch> = batches
            .iter()
            .map(|b| {
                RecordBatch::try_new(
                    Arc::clone(&flat_schema),
                    b.columns()
                        .iter()
                        .map(|c| bloom::flatten(c.as_ref()))
                        .collect(),
                )
                .unwrap()
            })
            .collect();

        let old = bloom::write_old(&flat_schema, &flat_batches, props.clone()).unwrap();
        std::fs::write(dir.join(format!("old{pi}.parquet")), &old).unwrap();
        let nf = dir.join(format!("new{pi}.parquet"));
        let pf = dir.join(format!("plain{pi}.parquet"));
        std::fs::write(&nf, &new).unwrap();
        std::fs::write(&pf, &plain).unwrap();

        for (ti, col) in cols.iter().enumerate() {
            for _ in 0..40 {
                let i = rng.random_range(0..col.len());
                let Some(lit) = bloom_literal(col.as_ref(), i) else {
                    continue;
                };

                let lit_q = lit.replace('\'', "''");

                writeln!(
                    sql,
                    "SELECT '{pi} c{ti} ' || replace('{lit_q}', '''', ''), (SELECT count(*) FROM '{n}' WHERE c{ti} = {lit}), (SELECT count(*) FROM '{p}' WHERE c{ti} = {lit}), (SELECT count(*) FROM '{o}' WHERE c{ti} = {lit}), (SELECT count(*) FROM parquet_bloom_probe('{n}', 'c{ti}', {lit}) WHERE bloom_filter_excludes);",
                    n = nf.display(),
                    p = pf.display(),
                    o = dir.join(format!("old{pi}.parquet")).display(),
                )
                .unwrap();
            }
        }
    }

    std::fs::write(dir.join("q.sql"), &sql).unwrap();
    let out = Command::new(std::env::var("DUCKDB").unwrap_or_else(|_| "duckdb".to_string()))
        .args(["-csv", "-noheader", "-f"])
        .arg(dir.join("q.sql"))
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let mut bad = vec![];
    let mut n = 0;
    let mut excluded = 0;
    for line in stdout.lines() {
        let parts: Vec<&str> = line.rsplitn(5, ',').collect();

        if parts.len() < 5 {
            continue;
        }

        n += 1;
        let (ex, old, plain, new) = (parts[0], parts[1], parts[2], parts[3]);

        if old != plain {
            eprintln!("reference file loses rows too: {line}");
        }

        excluded += ex.parse::<usize>().unwrap_or(0);

        if plain != new && old != new {
            bad.push(line.to_string());
        }
    }

    eprintln!(
        "{n} queries, {excluded} row groups excluded by bloom filters; stderr: {}",
        &stderr[..stderr.len().min(2000)]
    );
    assert!(n > 500, "too few queries ran");
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
