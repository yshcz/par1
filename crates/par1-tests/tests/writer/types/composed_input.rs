//! Layers of dictionary and run-end encoding: dictionaries of dictionaries
//! and of run-end encoded arrays, run-end encoded dictionaries and runs of
//! runs, of every value family, booleans and `Null` among them, flat and in
//! lists, sliced, with the Parquet dictionary kept, falling back and
//! disabled. Each file holds the logical values of its rows, the levels and
//! values of the reference writer's file of the same input, and its
//! invariants.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::{array_of, rng};
use invariants::failures;
use invariants::reference::compare_levels;
use par1_compat::ArrowWriterOptions;
use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
use parquet::file::properties::{WriterProperties, WriterVersion};
use rand::RngExt;
use rand::rngs::StdRng;

/// How the rows refer to the values of a base array.
#[derive(Debug, Clone, Copy)]
enum Layers {
    DictOfDict,
    ReeOfDict,
    DictOfRee,
    ReeOfRee,
    Dict,
    Ree,
}

const LAYERS: [Layers; 6] = [
    Layers::DictOfDict,
    Layers::ReeOfDict,
    Layers::DictOfRee,
    Layers::ReeOfRee,
    Layers::Dict,
    Layers::Ree,
];

/// A dictionary whose row `i` is row `rows[i]` of `values`, null where
/// `None`, alternating null keys and keys of a null entry it appends.
fn dictionary(rows: &[Option<usize>], values: &ArrayRef) -> ArrayRef {
    let n = values.len();
    let null_entry = new_null_array(values.data_type(), 1);
    let values = arrow::compute::concat(&[values.as_ref(), null_entry.as_ref()]).unwrap();
    let keys: Int32Array = rows
        .iter()
        .enumerate()
        .map(|(i, r)| match r {
            Some(r) => Some(*r as i32),
            None if i % 2 == 0 => None,
            None => Some(n as i32),
        })
        .collect();

    Arc::new(DictionaryArray::try_new(keys, values).unwrap())
}

/// Run-end encoded rows of `values`: runs of equal rows, null runs as runs
/// of a null value it appends.
fn runs(rows: &[Option<usize>], values: &ArrayRef) -> ArrayRef {
    let n = values.len();
    let null_entry = new_null_array(values.data_type(), 1);
    let values = arrow::compute::concat(&[values.as_ref(), null_entry.as_ref()]).unwrap();
    let mut ends: Vec<i32> = vec![];
    let mut picks: Vec<u32> = vec![];
    for (i, r) in rows.iter().enumerate() {
        let pick = r.unwrap_or(n) as u32;

        if picks.last() == Some(&pick) {
            *ends.last_mut().unwrap() = i as i32 + 1;
        } else {
            picks.push(pick);
            ends.push(i as i32 + 1);
        }
    }

    let run_values = arrow::compute::take(&values, &UInt32Array::from(picks), None).unwrap();
    let ends = Int32Array::from(ends);
    Arc::new(RunArray::<Int32Type>::try_new(&ends, run_values.as_ref()).unwrap())
}

/// The rows `rows` of `base` through `layers`.
fn layered(layers: Layers, rows: &[Option<usize>], base: &ArrayRef, rng: &mut StdRng) -> ArrayRef {
    let n = base.len();

    // Inner layers over the base in reverse, or each base row twice
    let reversed: Vec<Option<usize>> = (0..n).map(|j| Some(n - 1 - j)).collect();
    let back = |r: &Option<usize>| r.map(|r| n - 1 - r);
    let twice: Vec<Option<usize>> = (0..2 * n).map(|j| Some(j / 2)).collect();
    let mut pick_twice = |r: &Option<usize>| r.map(|r| 2 * r + usize::from(rng.random_bool(0.5)));

    match layers {
        Layers::Dict => dictionary(rows, base),
        Layers::Ree => runs(rows, base),
        Layers::DictOfDict => {
            let rows: Vec<_> = rows.iter().map(back).collect();
            dictionary(&rows, &dictionary(&reversed, base))
        }
        Layers::ReeOfDict => {
            let rows: Vec<_> = rows.iter().map(back).collect();
            runs(&rows, &dictionary(&reversed, base))
        }
        Layers::DictOfRee => {
            let rows: Vec<_> = rows.iter().map(&mut pick_twice).collect();
            dictionary(&rows, &runs(&twice, base))
        }
        Layers::ReeOfRee => {
            let rows: Vec<_> = rows.iter().map(&mut pick_twice).collect();
            runs(&rows, &runs(&twice, base))
        }
    }
}

/// `parquet`'s reader panics on the Arrow types of dictionaries of booleans
/// and of `Null`, and rejects others, so their files are read without the
/// embedded schema.
fn embeds_schema(base: &DataType) -> bool {
    let base = match base {
        DataType::List(f) => f.data_type(),
        d => d,
    };

    match base {
        DataType::Boolean | DataType::Null | DataType::Float16 => false,
        DataType::Decimal128(p, _) => *p <= 18,
        _ => true,
    }
}

fn write_new(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriterProperties,
    embed: bool,
) -> Bytes {
    let options = ArrowWriterOptions::new()
        .with_properties(props.clone())
        .with_skip_arrow_metadata(!embed);

    let mut out = Vec::new();
    let mut w =
        par1_compat::ArrowWriter::try_new_with_options(&mut out, Arc::clone(schema), options)
            .unwrap();

    for b in batches {
        w.write(b).unwrap();
    }

    w.close().unwrap();
    Bytes::from(out)
}

fn write_old(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    props: &WriterProperties,
    embed: bool,
) -> Bytes {
    let options = parquet::arrow::arrow_writer::ArrowWriterOptions::new()
        .with_properties(props.clone())
        .with_skip_arrow_metadata(!embed);

    let mut out = Vec::new();
    let mut w =
        parquet::arrow::ArrowWriter::try_new_with_options(&mut out, Arc::clone(schema), options)
            .unwrap();

    for b in batches {
        w.write(b).unwrap();
    }

    w.close().unwrap();
    Bytes::from(out)
}

/// The one column of `file`, as values of `data_type`.
fn read_column(file: &Bytes, data_type: &DataType) -> ArrayRef {
    let options = ArrowReaderOptions::new();
    let reader = ParquetRecordBatchReaderBuilder::try_new_with_options(file.clone(), options)
        .unwrap()
        .build()
        .unwrap();

    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
    let columns: Vec<ArrayRef> = batches.iter().map(|b| Arc::clone(b.column(0))).collect();
    let refs: Vec<&dyn Array> = columns.iter().map(|c| c.as_ref()).collect();
    let column = arrow::compute::concat(&refs).unwrap();
    arrow::compute::cast(&column, data_type).unwrap()
}

/// The base values of a case: `n` values of `data_type`.
fn base(data_type: &DataType, n: usize) -> ArrayRef {
    match data_type {
        DataType::Null => new_null_array(&DataType::Null, n),
        d => array_of(d, &(0..n as u64).map(Some).collect::<Vec<_>>()),
    }
}

fn check(
    ctx: &str,
    array: ArrayRef,
    expected: ArrayRef,
    props: &WriterProperties,
    lens: &[usize],
) -> Vec<String> {
    let embed = embeds_schema(expected.data_type());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        array.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap();
    let batches = helpers::cases::split_lens(&batch, lens);
    let new = write_new(&schema, &batches, props, embed);
    let old = write_old(&schema, &batches, props, embed);
    let mut errs = failures(&new, Some(props));
    errs.extend(compare_levels(&old, &new));
    let base_type = match expected.data_type() {
        DataType::List(f) => f.data_type().clone(),
        d => d.clone(),
    };

    if base_type != DataType::Null
        && read_column(&new, expected.data_type()).as_ref() != expected.as_ref()
    {
        errs.push("values differ from the input's".to_string());
    }

    errs.iter().map(|e| format!("{ctx}: {e}")).collect()
}

#[test]
fn layers_of_dictionaries_and_runs_match_the_reference() {
    let mut rng = rng(31);
    let mut errs = vec![];
    let types = [
        DataType::Int64,
        DataType::Int32,
        DataType::UInt16,
        DataType::Float64,
        DataType::Date32,
        DataType::Utf8,
        DataType::LargeBinary,
        DataType::Utf8View,
        DataType::FixedSizeBinary(3),
        DataType::Decimal128(30, 2),
        DataType::Float16,
        DataType::Boolean,
        DataType::Null,
    ];
    let settings = [
        WriterProperties::builder()
            .set_data_page_row_count_limit(500)
            .build(),
        WriterProperties::builder()
            .set_dictionary_page_size_limit(64)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .build(),
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .build(),
    ];

    for data_type in &types {
        let n = 40;
        let base = base(data_type, n);

        for layers in LAYERS {
            for (s, props) in settings.iter().enumerate() {
                let rows: Vec<Option<usize>> = (0..3000)
                    .map(|i| (i % 9 != 4).then(|| (i / 3 + rng.random_range(0..2)) % n))
                    .collect();
                let array = layered(layers, &rows, &base, &mut rng);
                let idx = UInt32Array::from_iter(rows.iter().map(|r| r.map(|r| r as u32)));
                let expected = arrow::compute::take(&base, &idx, None).unwrap();
                let ctx = format!("{data_type} {layers:?} settings {s}");
                let lens = [rng.random_range(1..1000), 1500];
                errs.extend(check(
                    &ctx,
                    Arc::clone(&array),
                    Arc::clone(&expected),
                    props,
                    &lens,
                ));
                // Sliced
                let (o, l) = (rng.random_range(0..100), 2000);
                let ctx = format!("{ctx} sliced {o}");
                errs.extend(check(
                    &ctx,
                    array.slice(o, l),
                    expected.slice(o, l),
                    props,
                    &[l],
                ));
                // As the items of lists
                let offsets = OffsetBuffer::from_lengths((0..1000).map(|i| i % 4));
                let item = Arc::new(Field::new_list_field(array.data_type().clone(), true));
                let lists: ArrayRef = Arc::new(ListArray::new(
                    item,
                    offsets.clone(),
                    array.slice(0, 1500),
                    None,
                ));
                let item = Arc::new(Field::new_list_field(expected.data_type().clone(), true));
                let want: ArrayRef =
                    Arc::new(ListArray::new(item, offsets, expected.slice(0, 1500), None));
                let ctx = format!("{data_type} {layers:?} settings {s} in lists");
                errs.extend(check(&ctx, lists, want, props, &[300, 700]));
            }
        }
    }

    assert!(
        errs.is_empty(),
        "{} errors:\n{}",
        errs.len(),
        errs[..errs.len().min(20)].join("\n")
    );
}
