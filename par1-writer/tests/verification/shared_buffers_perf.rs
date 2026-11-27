//! The cost of a `write` follows the batch's rows, not the buffers it
//! shares with other batches: a large Arrow dictionary shared by many small
//! batches (slices of one `DictionaryArray`, as a reader of a
//! dictionary-encoded file or an IPC stream hands them out), and slices of one
//! list array, which keep its whole child. Those that compare with
//! `parquet`'s writer are ignored, as they time writes:
//!
//! cargo test --release -p par1-writer --test shared_buffers_perf -- --ignored --nocapture
//!
//! The others compare this writer with itself: the same batches over a
//! shared layer ten times as large must take about as long.

use std::sync::Arc;
use std::time::Instant;

use arrow::array::*;
use arrow::datatypes::*;
use parquet::file::properties::WriterProperties;

fn seconds<W: FnOnce()>(f: W) -> f64 {
    let t = Instant::now();
    f();
    t.elapsed().as_secs_f64()
}

fn compare(
    name: &str,
    values: ArrayRef,
    entries: usize,
    batch_rows: usize,
    batches: usize,
) -> (f64, f64) {
    let rows = batch_rows * batches;
    let keys = Int32Array::from_iter_values(
        (0..rows).map(|i| ((i as u64 * 2654435761) % entries as u64) as i32),
    );

    let dict: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(keys, values).unwrap());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        dict.data_type().clone(),
        true,
    )]));

    let all = RecordBatch::try_new(Arc::clone(&schema), vec![dict]).unwrap();
    let parts: Vec<RecordBatch> = (0..batches)
        .map(|i| all.slice(i * batch_rows, batch_rows))
        .collect();

    let props = WriterProperties::builder().build();
    let new = seconds(|| {
        let mut w =
            par1_compat::ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(props.clone()))
                .unwrap();

        parts.iter().for_each(|b| w.write(b).unwrap());
        w.close().unwrap();
    });

    let old = seconds(|| {
        let mut w = parquet::arrow::ArrowWriter::try_new(
            Vec::new(),
            Arc::clone(&schema),
            Some(props.clone()),
        )
        .unwrap();

        parts.iter().for_each(|b| w.write(b).unwrap());
        w.close().unwrap();
    });

    eprintln!(
        "{name}, {entries} entries, {batches} x {batch_rows} rows: par1-writer {new:.3}s, parquet {old:.3}s"
    );
    (new, old)
}

#[test]
#[ignore]
fn shared_large_dictionary_small_batches() {
    let entries = 1_000_000;
    let views: ArrayRef = Arc::new(StringViewArray::from_iter_values(
        (0..entries).map(|i| format!("value-{i:08}-long-enough")),
    ));

    let strings: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..entries).map(|i| format!("value-{i:08}")),
    ));

    // Same rows, same dictionary; only the batch size differs
    let (big, _) = compare("Utf8View", Arc::clone(&views), entries, 100_000, 10);
    let (small, old) = compare("Utf8View", Arc::clone(&views), entries, 100, 10_000);
    compare("Utf8", Arc::clone(&strings), entries, 100_000, 10);
    compare("Utf8", Arc::clone(&strings), entries, 100, 10_000);

    assert!(
        small < 5.0 * big.max(old),
        "cost per batch grows with the dictionary: {small:.3}s vs {big:.3}s"
    );
}

/// Batches that are slices of one list array: `ListArray::slice` keeps the
/// whole child array, and the leaf is normalized (keys widened and checked,
/// runs expanded) over the whole child on every batch.
/// Times both writers, or only this one without `reference`.
fn sliced_lists(
    name: &str,
    child: ArrayRef,
    per_list: usize,
    batches: usize,
    reference: bool,
) -> (f64, f64) {
    let n = child.len();
    let offsets: Vec<i32> = (0..=n / per_list).map(|i| (i * per_list) as i32).collect();
    let lists = offsets.len() - 1;
    let field = Arc::new(Field::new_list_field(child.data_type().clone(), true));
    let list: ArrayRef = Arc::new(ListArray::new(
        field,
        arrow::buffer::OffsetBuffer::new(offsets.into()),
        child,
        None,
    ));

    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        list.data_type().clone(),
        true,
    )]));

    let all = RecordBatch::try_new(Arc::clone(&schema), vec![list]).unwrap();
    let per = lists / batches;
    let parts: Vec<RecordBatch> = (0..batches).map(|i| all.slice(i * per, per)).collect();
    let props = WriterProperties::builder().build();
    let new = seconds(|| {
        let mut w =
            par1_compat::ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(props.clone()))
                .unwrap();

        parts.iter().for_each(|b| w.write(b).unwrap());
        w.close().unwrap();
    });

    let old = if !reference {
        f64::NAN
    } else {
        seconds(|| {
            let mut w = parquet::arrow::ArrowWriter::try_new(
                Vec::new(),
                Arc::clone(&schema),
                Some(props.clone()),
            )
            .unwrap();

            parts.iter().for_each(|b| w.write(b).unwrap());
            w.close().unwrap();
        })
    };

    eprintln!(
        "{name}: {n} child values, {batches} batches of {per} lists: par1-writer {new:.3}s, parquet {old:.3}s"
    );
    (new, old)
}

#[test]
#[ignore]
fn sliced_list_of_dictionaries() {
    let n: usize = 1_000_000;
    let values: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..100).map(|i| format!("v{i}")),
    ));

    let keys = Int8Array::from_iter_values((0..n).map(|i| (i % 100) as i8));
    let dict: ArrayRef = Arc::new(DictionaryArray::<Int8Type>::try_new(keys, values).unwrap());
    let ints: ArrayRef = Arc::new(Int32Array::from_iter_values(
        (0..n).map(|i| (i % 100) as i32),
    ));

    let (plain_big, _) = sliced_lists("List<Int32>", Arc::clone(&ints), 100, 10, true);
    let (plain_small, _) = sliced_lists("List<Int32>", Arc::clone(&ints), 100, 5000, true);
    let (dict_big, _) = sliced_lists(
        "List<Dictionary<Int8, Utf8>>",
        Arc::clone(&dict),
        100,
        10,
        true,
    );

    let (dict_small, dict_old) = sliced_lists(
        "List<Dictionary<Int8, Utf8>>",
        Arc::clone(&dict),
        100,
        5000,
        true,
    );

    assert!(
        plain_small < 5.0 * plain_big.max(0.01),
        "cost per batch grows with the child array"
    );

    assert!(
        dict_small < 5.0 * dict_old.max(dict_big),
        "cost per batch grows with the child array"
    );
}

/// Run-end encoded and `Null` list items, whose leaves are expanded. The
/// reference expands run-end encoded items over the whole child on every
/// batch, so it is timed on few batches only.
#[test]
#[ignore]
fn sliced_list_of_runs_and_nulls() {
    let n = 1_000_000;
    let ends = Int32Array::from_iter_values((1..=n / 10).map(|i| i * 10));
    let values: ArrayRef = Arc::new(Int64Array::from_iter_values(
        (0..n as i64 / 10).map(|i| i % 7),
    ));

    let runs: ArrayRef = Arc::new(RunArray::<Int32Type>::try_new(&ends, &values).unwrap());
    let (runs_big, _) = sliced_lists(
        "List<RunEndEncoded<Int32, Int64>>",
        Arc::clone(&runs),
        100,
        10,
        true,
    );

    let (runs_small, _) = sliced_lists("List<RunEndEncoded<Int32, Int64>>", runs, 100, 5000, false);
    let nulls: ArrayRef = Arc::new(NullArray::new(n as usize));
    let (nulls_big, _) = sliced_lists("List<Null>", Arc::clone(&nulls), 100, 10, true);
    let (nulls_small, _) = sliced_lists("List<Null>", nulls, 100, 5000, true);
    assert!(
        runs_small < 5.0 * runs_big.max(0.01),
        "cost per batch grows with the child array"
    );

    assert!(
        nulls_small < 5.0 * nulls_big.max(0.01),
        "cost per batch grows with the child array"
    );
}

/// The fastest of three timings of writing `batches` of `schema`.
fn best_of_three(schema: &SchemaRef, batches: &[RecordBatch]) -> f64 {
    (0..3)
        .map(|_| {
            seconds(|| {
                let mut w = par1_compat::ArrowWriter::try_new(Vec::new(), Arc::clone(schema), None)
                    .unwrap();
                batches.iter().for_each(|b| w.write(b).unwrap());
                w.close().unwrap();
            })
        })
        .fold(f64::INFINITY, f64::min)
}

/// 200 slices of 100 rows of a dictionary whose values are a layer of
/// `inner` rows made by `layer`.
fn layered_slices(
    inner: usize,
    layer: &dyn Fn(usize) -> ArrayRef,
) -> (SchemaRef, Vec<RecordBatch>) {
    let (batches, rows) = (200, 100);
    let keys = Int32Array::from_iter_values(
        (0..batches * rows).map(|i| ((i as u64 * 2654435761) % inner as u64) as i32),
    );

    let dict: ArrayRef =
        Arc::new(DictionaryArray::<Int32Type>::try_new(keys, layer(inner)).unwrap());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        dict.data_type().clone(),
        true,
    )]));

    let all = RecordBatch::try_new(Arc::clone(&schema), vec![dict]).unwrap();
    let parts = (0..batches).map(|i| all.slice(i * rows, rows)).collect();
    (schema, parts)
}

/// Dictionaries of dictionaries, of run-end encoded arrays and of nulls:
/// a batch costs its rows, not the inner layer that every slice shares.
#[test]
fn layered_dictionary_slices_cost_their_rows() {
    let dictionary = |n: usize| -> ArrayRef {
        let values: ArrayRef = Arc::new(Int64Array::from_iter_values(0..1000));
        let keys = Int32Array::from_iter_values((0..n).map(|i| (i % 1000) as i32));
        Arc::new(DictionaryArray::<Int32Type>::try_new(keys, values).unwrap())
    };

    let runs = |n: usize| -> ArrayRef {
        let ends = Int32Array::from_iter_values((1..=n / 2).map(|r| (r * 2) as i32));
        let values = Int64Array::from_iter_values(0..(n / 2) as i64);
        Arc::new(RunArray::<Int32Type>::try_new(&ends, &values).unwrap())
    };

    let nulls = |n: usize| -> ArrayRef { Arc::new(NullArray::new(n)) };
    let layers: [(&str, &dyn Fn(usize) -> ArrayRef); 3] = [
        ("dictionary", &dictionary),
        ("run-end", &runs),
        ("null", &nulls),
    ];

    for (name, layer) in layers {
        let (schema, small) = layered_slices(100_000, layer);
        let (_, large) = layered_slices(1_000_000, layer);
        let (a, b) = (
            best_of_three(&schema, &small),
            best_of_three(&schema, &large),
        );

        eprintln!("{name}: {a:.4}s with 100k inner rows, {b:.4}s with 1M");

        assert!(
            b < 4.0 * a + 0.01,
            "{name}: {a:.4}s with 100k inner rows, {b:.4}s with 1M"
        );
    }
}
