//! Rows far larger than a page (the `force` path), dictionary fallback /
//! restart inside such rows, row groups cut inside batches of wildly
//! different row sizes, and huge offsets.

use crate::helpers;
use crate::helpers::raw;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use parquet::file::properties::{WriterProperties, WriterVersion};

fn list_of(
    values: ArrayRef,
    lens: &[usize],
    nulls: Option<Vec<bool>>,
    nullable_item: bool,
) -> ArrayRef {
    let mut o = vec![0i32];
    for l in lens {
        o.push(o.last().unwrap() + *l as i32);
    }

    let field = Arc::new(Field::new_list_field(
        values.data_type().clone(),
        nullable_item,
    ));

    Arc::new(ListArray::new(
        field,
        OffsetBuffer::new(ScalarBuffer::from(o)),
        values,
        nulls.map(NullBuffer::from),
    ))
}

fn strings(n: usize, card: usize, salt: u64) -> ArrayRef {
    Arc::new(StringArray::from_iter((0..n).map(|i| {
        let k = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ salt;
        (!k.is_multiple_of(11))
            .then(|| format!("v{:x}-{}", k % card as u64, "x".repeat((k % 40) as usize)))
    })))
}

fn run(name: &str, schema: SchemaRef, batches: Vec<RecordBatch>, props: Vec<WriterProperties>) {
    let mut bad = vec![];
    for (i, p) in props.into_iter().enumerate() {
        let errs = raw::check::check_case(i as u64, Arc::clone(&schema), batches.clone(), p);

        for e in errs.iter().filter(|e| e.contains("INFO")) {
            eprintln!("{name} props #{i}: {e}");
        }

        let errs: Vec<_> = errs.into_iter().filter(|e| !e.contains("INFO")).collect();

        if !errs.is_empty() {
            bad.push(format!("{name} props #{i}: {errs:#?}"));
        }
    }

    assert!(bad.is_empty(), "{bad:#?}");
}

fn props_set() -> Vec<WriterProperties> {
    vec![
        WriterProperties::default(),
        WriterProperties::builder()
            .set_dictionary_page_size_limit(3000)
            .set_data_page_size_limit(2000)
            .set_data_page_row_count_limit(3)
            .build(),
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_dictionary_page_size_limit(100_000)
            .set_data_page_size_limit(500)
            .set_max_row_group_row_count(Some(2))
            .set_write_page_header_statistics(true)
            .build(),
        WriterProperties::builder()
            .set_max_row_group_bytes(Some(30_000))
            .set_dictionary_page_size_limit(1)
            .build(),
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_size_limit(100)
            .build(),
    ]
}

/// Rows of 1, 200k, 0 (null), 3, 150k, 1 elements, strings of rising
/// cardinality so the dictionary fills inside the second row.
#[test]
fn huge_rows_of_strings() {
    let lens = [1usize, 200_000, 0, 3, 150_000, 1, 0, 70_000];
    let total: usize = lens.iter().sum();
    let values = strings(total, 1 << 20, 1);
    let nulls = Some(vec![true, true, false, true, true, true, true, true]);
    let a = list_of(values, &lens, nulls, true);
    let b: ArrayRef = Arc::new(Int64Array::from_iter_values(0..lens.len() as i64));
    let schema = Arc::new(Schema::new(vec![
        Field::new("l", a.data_type().clone(), true),
        Field::new("i", DataType::Int64, false),
    ]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![a, b]).unwrap();
    let batches = vec![batch.slice(0, 3), batch.slice(3, 5)];
    run("huge rows", schema, batches, props_set());
}

/// A struct of two lists with wildly different element counts per row, so
/// that sibling leaves' pages end at different rows, with row groups cut by
/// bytes inside a batch.
#[test]
fn sibling_leaves_with_different_row_sizes() {
    let n = 400;
    let la: Vec<usize> = (0..n)
        .map(|i| if i % 97 == 5 { 20_000 } else { i % 3 })
        .collect();

    let lb: Vec<usize> = (0..n)
        .map(|i| if i % 101 == 7 { 30_000 } else { (i + 1) % 2 })
        .collect();

    let va = strings(la.iter().sum(), 50, 2);
    let vb: ArrayRef = Arc::new(Int32Array::from_iter(
        (0..lb.iter().sum::<usize>()).map(|i| (i % 13 != 0).then_some(i as i32)),
    ));

    let a = list_of(va, &la, None, true);
    let b = list_of(vb, &lb, Some((0..n).map(|i| i % 17 != 3).collect()), true);
    let fields = Fields::from(vec![
        Field::new("a", a.data_type().clone(), true),
        Field::new("b", b.data_type().clone(), true),
    ]);

    let s: ArrayRef = Arc::new(StructArray::new(
        fields.clone(),
        vec![a, b],
        Some(NullBuffer::from(
            (0..n).map(|i| i % 23 != 11).collect::<Vec<_>>(),
        )),
    ));

    let schema = Arc::new(Schema::new(vec![Field::new(
        "s",
        DataType::Struct(fields),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![s]).unwrap();
    let batches = helpers::split_lens(&batch, &[150, 1, 249]);
    let mut props = props_set();
    props.push(
        WriterProperties::builder()
            .set_max_row_group_bytes(Some(4000))
            .set_data_page_row_count_limit(10)
            .build(),
    );
    run("siblings", schema, batches, props);
}

/// LargeList offsets beyond u32 / i32, over a child that has no buffers:
/// FixedSizeList(0) of Int32, so the huge child costs nothing.
#[test]
fn large_list_offsets_beyond_i32() {
    let base: i64 = 5_000_000_000;
    let inner_field = Arc::new(Field::new_list_field(DataType::Int32, true));
    let child_len = (base + 100) as usize;
    let fsl = FixedSizeListArray::try_new_with_length(
        Arc::clone(&inner_field),
        0,
        Arc::new(Int32Array::from(Vec::<i32>::new())),
        None,
        child_len,
    )
    .unwrap();

    let offsets: Vec<i64> = vec![base, base + 3, base + 3, base + 10];
    let field = Arc::new(Field::new_list_field(fsl.data_type().clone(), true));
    let ll: ArrayRef = Arc::new(LargeListArray::new(
        field,
        OffsetBuffer::new(ScalarBuffer::from(offsets)),
        Arc::new(fsl),
        Some(NullBuffer::from(vec![true, false, true])),
    ));

    let schema = Arc::new(Schema::new(vec![Field::new(
        "ll",
        ll.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![ll]).unwrap();

    run(
        "large offsets",
        schema,
        vec![batch],
        vec![WriterProperties::default()],
    );
}

/// How far past `dictionary_page_size_limit` the dictionary page of a chunk
/// grows when one row holds many distinct values (the forced step takes the
/// rest of the row before the next dictionary check).
#[test]
fn dictionary_page_size_with_one_huge_row() {
    let lens = [3usize, 400_000, 2];
    let total: usize = lens.iter().sum();
    let card: usize = std::env::var("PAR1_LARGE_ROWS_CARD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1 << 30);

    let values = strings(total, card, 7);
    let a = list_of(values, &lens, None, true);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "l",
        a.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![a]).unwrap();

    for limit in [64usize << 10, 1 << 20] {
        let p = WriterProperties::builder()
            .set_dictionary_page_size_limit(limit)
            .build();

        let new = raw::check::try_new(&schema, std::slice::from_ref(&batch), &p).unwrap();
        let old = raw::check::try_old(&schema, std::slice::from_ref(&batch), &p).unwrap();
        let dict_len = |f: &bytes::Bytes| {
            let m = helpers::read_full_metadata(f);
            let c = m.row_group(0).column(0);
            c.dictionary_page_offset()
                .map(|d| c.data_page_offset() - d)
                .unwrap_or(0)
        };

        println!(
            "limit {limit}: dictionary page new {} bytes, reference {} bytes",
            dict_len(&new),
            dict_len(&old)
        );
    }
}
