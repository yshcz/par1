//! Random schemas, null densities, properties and batch splits: the file
//! must not depend on how the rows are split into batches.

use crate::helpers;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::NullBuffer;
use arrow::datatypes::*;
use helpers::*;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use rand::RngExt;
use rand::rngs::StdRng;

fn random_props(rng: &mut StdRng) -> WriterProperties {
    let mut builder = WriterProperties::builder();

    if rng.random_bool(0.5) {
        builder = builder.set_data_page_row_count_limit(rng.random_range(1..3000));
    }

    if rng.random_bool(0.3) {
        builder = builder.set_data_page_size_limit(rng.random_range(1..20_000));
    }

    if rng.random_bool(0.5) {
        builder = builder.set_max_row_group_row_count(Some(rng.random_range(1..10_000)));
    }

    if rng.random_bool(0.2) {
        builder = builder.set_dictionary_enabled(false);
    }

    if rng.random_bool(0.3) {
        builder = builder.set_dictionary_page_size_limit(rng.random_range(1..50_000));
    }

    if rng.random_bool(0.3) {
        let length = rng.random_bool(0.8).then(|| rng.random_range(1..100));
        builder = builder
            .set_statistics_truncate_length(length)
            .set_column_index_truncate_length(length);
    }

    let statistics = [
        EnabledStatistics::None,
        EnabledStatistics::Chunk,
        EnabledStatistics::Page,
    ][rng.random_range(0..3)];

    builder
        .set_statistics_enabled(statistics)
        .set_offset_index_disabled(rng.random_bool(0.2))
        .set_write_page_header_statistics(rng.random_bool(0.3))
        .build()
}

/// Splits `0..rows` into random batch lengths, including empty batches.
fn random_splits(rows: usize, rng: &mut StdRng) -> Vec<usize> {
    let mut lengths = vec![];
    let mut left = rows;
    while left > 0 {
        let len = match rng.random_range(0..4) {
            0 => 0,
            1 => rng.random_range(1..10),
            2 => rng.random_range(1..1000),
            _ => rng.random_range(1..20_000),
        }
        .min(left);

        lengths.push(len);
        left -= len;
    }

    lengths
}

/// Gives arrays without nulls an all-valid null buffer at random.
fn maybe_add_null_buffer(array: ArrayRef, rng: &mut StdRng) -> ArrayRef {
    if array.null_count() > 0 || !rng.random_bool(0.3) {
        return array;
    }

    let len = array.len();
    let data = array
        .into_data()
        .into_builder()
        .nulls(Some(NullBuffer::new_valid(len)));

    make_array(data.build().unwrap())
}

type MakeArray = fn(&DataType, usize, f64, &mut StdRng) -> ArrayRef;

// Each test runs `iterations` random cases, or 4 times as many with `full`.

#[test]
fn split_independence() {
    split_independence_of(&supported_types(), 30, 40_000, 42, random_array);
}

/// Byte arrays only, with chunks long enough for dictionary decisions.
#[test]
fn byte_split_independence() {
    split_independence_of(&byte_types(), 15, 70_000, 43, random_array);
}

/// Fixed-width types of varied cardinality, with chunks long enough for
/// dictionary decisions.
#[test]
fn numeric_split_independence() {
    fn drawn(data_type: &DataType, len: usize, nulls: f64, rng: &mut StdRng) -> ArrayRef {
        let cardinality = [1, 3, 100, 5000, 100_000][rng.random_range(0..5)];
        drawn_array(data_type, len, nulls, cardinality, rng)
    }
    split_independence_of(&numeric_types(), 15, 70_000, 44, drawn);
}

fn split_independence_of(
    types: &[DataType],
    iterations: usize,
    max_rows: usize,
    seed: u64,
    make: MakeArray,
) {
    let mut rng = rng(seed);
    let iterations = if full() { 4 * iterations } else { iterations };

    for iteration in 0..iterations {
        let num_columns = rng.random_range(1..5);
        let fields: Vec<Field> = (0..num_columns)
            .map(|i| {
                let data_type = types[rng.random_range(0..types.len())].clone();
                Field::new(format!("c{i}"), data_type, rng.random_bool(0.7))
            })
            .collect();

        let schema = Arc::new(Schema::new(fields));
        let rows = match rng.random_range(0..4) {
            0 => rng.random_range(0..10),
            1 => rng.random_range(0..2000),
            _ => rng.random_range(0..max_rows),
        };

        // Extra rows on both ends, so that the batches are slices at odd offsets.
        let pad = rng.random_range(0..9);
        let columns: Vec<ArrayRef> = schema
            .fields()
            .iter()
            .map(|f| {
                let density = if f.is_nullable() {
                    [0.0, 0.01, 0.3, 0.9, 1.0][rng.random_range(0..5)]
                } else {
                    0.0
                };

                make(f.data_type(), rows + 2 * pad, density, &mut rng)
            })
            .collect();

        let whole = RecordBatch::try_new(Arc::clone(&schema), columns)
            .unwrap()
            .slice(pad, rows);

        let props = random_props(&mut rng);

        let single = check_roundtrip(&schema, std::slice::from_ref(&whole), Some(props.clone()));

        let mut offset = 0;
        let batches: Vec<RecordBatch> = random_splits(rows, &mut rng)
            .into_iter()
            .map(|len| {
                let slice = whole.slice(offset, len);
                offset += len;
                let columns = slice
                    .columns()
                    .iter()
                    .map(|c| maybe_add_null_buffer(Arc::clone(c), &mut rng))
                    .collect();

                RecordBatch::try_new(Arc::clone(&schema), columns).unwrap()
            })
            .collect();

        let split = check_roundtrip(&schema, &batches, Some(props));
        assert_eq!(single, split, "iteration {iteration}: {schema:?}");
    }
}
