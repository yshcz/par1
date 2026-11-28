//! The reader benchmark's cases for the encodings `parquet`'s writer only
//! picks when told to: DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY,
//! DELTA_BYTE_ARRAY and BYTE_STREAM_SPLIT. Each case is written with
//! dictionaries disabled and its encoding set for every column.

use std::sync::Arc;

use arrow_array::{Array, Float32Array, Int64Array, RecordBatch, StringArray, StringViewArray};
use parquet::basic::Encoding;
use rand::RngExt;

use crate::common::{
    MakeBatch, f64_random, i64_random, nullable, rng, shaped, single, url, varlen,
};

/// A sorted column: a random walk of steps below 1000, with `null_density`
/// nulls.
fn i64_sorted(rows: usize, null_density: f64) -> RecordBatch {
    let mut rng = rng(31);
    let mut v = 0i64;
    let array: Int64Array = (0..rows)
        .map(|_| {
            v += rng.random_range(0..1000);
            nullable(&mut rng, null_density, v)
        })
        .collect();

    single("i64", Arc::new(array))
}

fn f32_random(rows: usize, null_density: f64) -> RecordBatch {
    let mut rng = rng(32);
    let array: Float32Array = (0..rows)
        .map(|_| {
            let v = rng.random::<f32>() * 2e3 - 1e3;
            nullable(&mut rng, null_density, v)
        })
        .collect();

    single("f32", Arc::new(array))
}

/// The `Utf8` column of `batch` as `Utf8View`.
fn to_view(batch: &RecordBatch) -> RecordBatch {
    let strings = batch
        .column(0)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let view: StringViewArray = strings.iter().collect();
    single("s", Arc::new(view))
}

/// Variable-length strings of 4 to 48 bytes, unique.
fn varlen_strings(rows: usize, null_density: f64) -> RecordBatch {
    shaped(rows, 33, None, false, null_density, varlen)
}

/// Sorted unique URLs, sharing long prefixes with their predecessors.
fn sorted_urls(rows: usize, null_density: f64) -> RecordBatch {
    shaped(rows, 34, None, true, null_density, url)
}

/// The cases, with the encoding each is written in.
pub(crate) fn encoded_cases(rows: usize) -> Vec<(&'static str, MakeBatch, Encoding)> {
    use Encoding::{
        BYTE_STREAM_SPLIT, DELTA_BINARY_PACKED, DELTA_BYTE_ARRAY, DELTA_LENGTH_BYTE_ARRAY,
    };

    let case = |name, make: MakeBatch, encoding| (name, make, encoding);
    vec![
        case(
            "dbp_i64_sorted",
            Box::new(move || i64_sorted(rows, 0.0)),
            DELTA_BINARY_PACKED,
        ),
        case(
            "dbp_i64_sorted_null10",
            Box::new(move || i64_sorted(rows, 0.1)),
            DELTA_BINARY_PACKED,
        ),
        case(
            "dbp_i64_random",
            Box::new(move || i64_random(rows, 0.0)),
            DELTA_BINARY_PACKED,
        ),
        case(
            "dbp_i64_random_null10",
            Box::new(move || i64_random(rows, 0.1)),
            DELTA_BINARY_PACKED,
        ),
        case(
            "dlba_str_varlen",
            Box::new(move || varlen_strings(rows, 0.0)),
            DELTA_LENGTH_BYTE_ARRAY,
        ),
        case(
            "dlba_str_varlen_null10",
            Box::new(move || varlen_strings(rows, 0.1)),
            DELTA_LENGTH_BYTE_ARRAY,
        ),
        case(
            "dlba_strview_varlen",
            Box::new(move || to_view(&varlen_strings(rows, 0.0))),
            DELTA_LENGTH_BYTE_ARRAY,
        ),
        case(
            "dlba_strview_varlen_null10",
            Box::new(move || to_view(&varlen_strings(rows, 0.1))),
            DELTA_LENGTH_BYTE_ARRAY,
        ),
        case(
            "dba_str_urls_sorted",
            Box::new(move || sorted_urls(rows, 0.0)),
            DELTA_BYTE_ARRAY,
        ),
        case(
            "dba_str_urls_sorted_null10",
            Box::new(move || sorted_urls(rows, 0.1)),
            DELTA_BYTE_ARRAY,
        ),
        case(
            "dba_strview_urls_sorted",
            Box::new(move || to_view(&sorted_urls(rows, 0.0))),
            DELTA_BYTE_ARRAY,
        ),
        case(
            "dba_strview_urls_sorted_null10",
            Box::new(move || to_view(&sorted_urls(rows, 0.1))),
            DELTA_BYTE_ARRAY,
        ),
        case(
            "bss_f64_random",
            Box::new(move || f64_random(rows, 0.0)),
            BYTE_STREAM_SPLIT,
        ),
        case(
            "bss_f64_random_null10",
            Box::new(move || f64_random(rows, 0.1)),
            BYTE_STREAM_SPLIT,
        ),
        case(
            "bss_f32_random",
            Box::new(move || f32_random(rows, 0.0)),
            BYTE_STREAM_SPLIT,
        ),
        case(
            "bss_f32_random_null10",
            Box::new(move || f32_random(rows, 0.1)),
            BYTE_STREAM_SPLIT,
        ),
    ]
}
