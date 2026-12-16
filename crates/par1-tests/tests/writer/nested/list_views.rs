//! `ListView` / `LargeListView` columns over children of every kind,
//! against the reference writer, and the cost of copying their values into
//! row order: linear in the values the views refer to, whatever the child,
//! run-end encoded ones below structs among them. The timings against the
//! reference are ignored by default.

use crate::helpers;
use crate::helpers::bloom;

use std::sync::Arc;
use std::time::Instant;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::*;
use bloom::*;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::properties::{WriterProperties, WriterVersion};
use rand::RngExt;
use rand::rngs::StdRng;

fn read_all(file: &Bytes) -> Vec<RecordBatch> {
    ParquetRecordBatchReaderBuilder::try_new(file.clone())
        .unwrap()
        .with_batch_size(100_000)
        .build()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap()
}

fn concat_read(file: &Bytes) -> RecordBatch {
    let b = read_all(file);
    let schema = b[0].schema();
    arrow::compute::concat_batches(&schema, &b).unwrap()
}

fn views<O: OffsetSizeTrait>(
    rng: &mut StdRng,
    item: FieldRef,
    values: ArrayRef,
    n: usize,
    max: usize,
) -> ArrayRef {
    let m = values.len();
    let mut offsets = Vec::with_capacity(n);
    let mut sizes = Vec::with_capacity(n);
    let mut valid = Vec::with_capacity(n);
    for _ in 0..n {
        let start = rng.random_range(0..=m);
        let size = rng.random_range(0..=(m - start).min(max));
        offsets.push(O::usize_as(start));
        sizes.push(O::usize_as(size));
        valid.push(!rng.random_bool(0.1));
    }

    Arc::new(
        GenericListViewArray::<O>::try_new(
            item,
            offsets.into(),
            sizes.into(),
            values,
            Some(NullBuffer::from(valid)),
        )
        .unwrap(),
    )
}

fn ree_of(values: ArrayRef, rng: &mut StdRng) -> ArrayRef {
    let mut ends = vec![];
    let mut at = 0i32;
    let len = values.len() * 2;

    while (at as usize) < len {
        at = (at + rng.random_range(1..=3)).min(len as i32);
        ends.push(at);
    }

    let idx: UInt32Array = (0..ends.len())
        .map(|_| Some(rng.random_range(0..values.len()) as u32))
        .collect();

    let vals = arrow::compute::take(values.as_ref(), &idx, None).unwrap();
    Arc::new(RunArray::<Int32Type>::try_new(&Int32Array::from(ends), vals.as_ref()).unwrap())
}

fn dict_of(values: ArrayRef, rng: &mut StdRng) -> ArrayRef {
    let n = values.len();
    let keys: Int16Array = (0..n * 2)
        .map(|_| (!rng.random_bool(0.1)).then(|| rng.random_range(0..n) as i16))
        .collect();
    Arc::new(DictionaryArray::<Int16Type>::try_new(keys, values).unwrap())
}

fn children(rng: &mut StdRng) -> Vec<(&'static str, ArrayRef)> {
    let ints = pool(&DataType::Int64, 300, 0.1, rng);
    let strs = pool(&DataType::Utf8, 300, 0.1, rng);
    let sv = pool(&DataType::Utf8View, 300, 0.1, rng);
    let bools = pool(&DataType::Boolean, 300, 0.1, rng);
    let fsb = pool(&DataType::FixedSizeBinary(12), 300, 0.1, rng);
    let dec = pool(&DataType::Decimal128(30, 2), 300, 0.1, rng);
    let f16 = pool(&DataType::Float16, 300, 0.1, rng);
    let dict = dict_of(Arc::clone(&strs), rng);
    let dict_ints = dict_of(Arc::clone(&ints), rng);
    let ree = ree_of(Arc::clone(&ints), rng);
    let ree_str = ree_of(Arc::clone(&strs), rng);
    let dict_dict = dict_of(dict_of(Arc::clone(&ints), rng), rng);
    let st: ArrayRef = Arc::new(StructArray::new(
        vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Utf8, true),
        ]
        .into(),
        vec![Arc::clone(&ints), Arc::clone(&strs)],
        Some(NullBuffer::from(
            (0..300).map(|i| i % 7 != 3).collect::<Vec<_>>(),
        )),
    ));

    let inner_lv = views::<i32>(
        rng,
        Arc::new(Field::new("item", DataType::Int64, true)),
        Arc::clone(&ints),
        400,
        4,
    );

    let list: ArrayRef = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::Utf8, true)),
        OffsetBuffer::from_lengths((0..100).map(|i| i % 4)),
        strs.slice(0, (0..100).map(|i| i % 4).sum()),
        None,
    ));

    vec![
        ("ints", ints),
        ("strs", strs),
        ("view", sv),
        ("bools", bools),
        ("fsb", fsb),
        ("dec", dec),
        ("f16", f16),
        ("dict", dict),
        ("dict_ints", dict_ints),
        ("ree_sliced", ree.slice(37, 500)),
        ("ree", ree),
        ("ree_str", ree_str),
        ("dict_dict", dict_dict),
        ("struct", st),
        ("listview_sliced", inner_lv.slice(11, 350)),
        ("listview", inner_lv),
        ("list", list),
    ]
}

/// List views over children of every kind, compared with the reference
/// (fed the same array, or the same as a `List` if it cannot write it).
#[test]
fn list_views_vs_reference() {
    let mut rng = helpers::rng(6);
    let mut errs = vec![];
    let mut stats = Stats::default();
    for (name, child) in children(&mut rng) {
        for large in [false, true] {
            for (vi, props) in [
                WriterProperties::builder()
                    .set_bloom_filter_enabled(true)
                    .set_write_row_group_number_distinct_values(true)
                    .set_data_page_row_count_limit(100)
                    .build(),
                WriterProperties::builder()
                    .set_bloom_filter_enabled(true)
                    .set_dictionary_enabled(false)
                    .set_writer_version(WriterVersion::PARQUET_2_0)
                    .set_max_row_group_row_count(Some(700))
                    .build(),
            ]
            .into_iter()
            .enumerate()
            {
                let item = Arc::new(Field::new("item", child.data_type().clone(), true));
                let lv = match large {
                    false => views::<i32>(&mut rng, item, Arc::clone(&child), 2000, 6),
                    true => views::<i64>(&mut rng, item, Arc::clone(&child), 2000, 6),
                };

                let lv = lv.slice(13, 1900);
                let ctx = format!("{name} large={large} props={vi}");
                let schema = Arc::new(Schema::new(vec![Field::new(
                    "c",
                    lv.data_type().clone(),
                    true,
                )]));

                let batch = RecordBatch::try_new(Arc::clone(&schema), vec![lv]).unwrap();
                let batches = vec![batch.slice(0, 950), batch.slice(950, 950)];
                let new = match write_new(&schema, &batches, props.clone()) {
                    Ok(f) => f,
                    Err(e) => {
                        errs.push(format!("{ctx}: new failed: {e}"));
                        continue;
                    }
                };

                let old = match write_old(&schema, &batches, props.clone()) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("{ctx}: reference cannot write: {e}");
                        continue;
                    }
                };

                stats.cases += 1;
                let (a, b) = (concat_read(&old), concat_read(&new));

                if a != b {
                    errs.push(format!("{ctx}: read back differs from the reference"));
                }

                compare(&ctx, &old, &new, &props, &mut errs, &mut stats);
                probe_physical(&ctx, &new, &mut errs, &mut stats);
            }
        }
    }

    eprintln!("{stats:?}");
    assert!(errs.is_empty(), "{}", errs.join("\n"));
}

/// `batches` written with `props` and without the embedded Arrow schema,
/// which names the input types.
fn write_bare(schema: &SchemaRef, batches: &[RecordBatch], props: WriterProperties) -> Vec<u8> {
    let options = par1_compat::ArrowWriterOptions::new()
        .with_properties(props)
        .with_skip_arrow_metadata(true);

    let mut w =
        par1_compat::ArrowWriter::try_new_with_options(Vec::new(), Arc::clone(schema), options)
            .unwrap();

    batches.iter().for_each(|b| w.write(b).unwrap());
    w.into_inner().unwrap()
}

/// A list view whose views are those of a list array, in order and
/// without gaps or overlaps, writes the bytes of that list array: the
/// values it copies into row order are those of the list, whatever the
/// child, run-end encoded ones (which become dictionaries before the copy)
/// and structs of them included.
#[test]
fn list_view_in_list_order_writes_the_list() {
    let mut rng = helpers::rng(10);
    for (name, child) in children(&mut rng) {
        let ree_struct: ArrayRef = Arc::new(StructArray::new(
            vec![Field::new("r", child.data_type().clone(), true)].into(),
            vec![Arc::clone(&child)],
            None,
        ));

        for (name, child) in [
            (name.to_string(), child),
            (format!("struct of {name}"), ree_struct),
        ] {
            let mut lens = vec![];
            let mut total = 0;
            for l in [0, 1, 2, 4, 5].into_iter().cycle() {
                if total + l > child.len() {
                    break;
                }
                lens.push(l);
                total += l;
            }
            let item = Arc::new(Field::new("item", child.data_type().clone(), true));
            let offsets = OffsetBuffer::<i32>::from_lengths(lens.iter().copied());
            let child = child.slice(0, total);
            let nulls = NullBuffer::from((0..lens.len()).map(|i| i % 7 != 3).collect::<Vec<_>>());
            let list: ArrayRef = Arc::new(ListArray::new(
                Arc::clone(&item),
                offsets.clone(),
                Arc::clone(&child),
                Some(nulls.clone()),
            ));
            let starts: Vec<i32> = offsets[..lens.len()].to_vec();
            let sizes: Vec<i32> = lens.iter().map(|&l| l as i32).collect();
            let view: ArrayRef = Arc::new(ListViewArray::new(
                item,
                starts.into(),
                sizes.into(),
                child,
                Some(nulls),
            ));
            for (lo, len) in [(0, list.len()), (7, list.len() / 2)] {
                let (list, view) = (list.slice(lo, len), view.slice(lo, len));
                let field = |a: &ArrayRef| Field::new("c", a.data_type().clone(), true);
                let ls = Arc::new(Schema::new(vec![field(&list)]));
                let vs = Arc::new(Schema::new(vec![field(&view)]));
                let lb = RecordBatch::try_new(Arc::clone(&ls), vec![list]).unwrap();
                let vb = RecordBatch::try_new(Arc::clone(&vs), vec![view]).unwrap();
                let props = WriterProperties::builder()
                    .set_bloom_filter_enabled(true)
                    .set_data_page_row_count_limit(20)
                    .build();
                let split =
                    |b: &RecordBatch| vec![b.slice(0, len / 3), b.slice(len / 3, len - len / 3)];
                assert!(
                    write_bare(&ls, &split(&lb), props.clone())
                        == write_bare(&vs, &split(&vb), props),
                    "{name} {lo}..{}: the list view's file differs from the list's",
                    lo + len
                );
            }
        }
    }
}

/// List views over a run-end encoded child: the gather should cost the
/// referenced elements, not views x runs.
#[test]
fn list_view_of_run_end_child_cost() {
    let mut rng = helpers::rng(7);
    let mut times = vec![];
    for n in [10_000usize, 40_000] {
        let ints: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n as i64));

        // n runs of length 1..=3 over n values
        let child = ree_of(Arc::clone(&ints), &mut rng);
        let m = child.len();
        let item = Arc::new(Field::new("item", child.data_type().clone(), true));
        let offsets: Vec<i32> = (0..n).map(|_| rng.random_range(0..m) as i32).collect();
        let sizes: Vec<i32> = vec![1; n];
        let lv: ArrayRef = Arc::new(
            ListViewArray::try_new(item, offsets.into(), sizes.into(), child, None).unwrap(),
        );

        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            lv.data_type().clone(),
            true,
        )]));

        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![lv]).unwrap();
        let t = Instant::now();
        write_new(&schema, &[batch], WriterProperties::default()).unwrap();
        times.push((n, t.elapsed()));
    }

    eprintln!("{times:?}");
    let ratio = times[1].1.as_secs_f64() / times[0].1.as_secs_f64();

    assert!(
        ratio < 8.0,
        "4x the views took {ratio:.1}x the time: {times:?}"
    );
}

/// Fan-out: a small child referenced by many views, plain child.
#[test]
fn list_view_fan_out_cost() {
    let mut times = vec![];
    for n in [100_000usize, 400_000] {
        let ints: ArrayRef = Arc::new(Int64Array::from_iter_values(0..10));
        let item = Arc::new(Field::new("item", DataType::Int64, true));
        let offsets: Vec<i32> = vec![0; n];
        let sizes: Vec<i32> = vec![10; n];
        let lv: ArrayRef = Arc::new(
            ListViewArray::try_new(item, offsets.into(), sizes.into(), ints, None).unwrap(),
        );

        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            lv.data_type().clone(),
            true,
        )]));

        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![lv]).unwrap();
        let t = Instant::now();
        write_new(&schema, &[batch], WriterProperties::default()).unwrap();
        times.push((n, t.elapsed()));
    }

    eprintln!("{times:?}");
    let ratio = times[1].1.as_secs_f64() / times[0].1.as_secs_f64();
    assert!(ratio < 8.0, "{times:?}");
}

/// Slices of one big list view: each batch should cost its own views.
#[test]
fn list_view_slices_cost() {
    let mut rng = helpers::rng(8);
    let n = 1_000_000;
    let ints: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n as i64));
    let item = Arc::new(Field::new("item", DataType::Int64, true));
    let lv = views::<i32>(&mut rng, item, ints, n, 3);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        lv.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![lv]).unwrap();
    let mut times = vec![];
    for rows in [100usize, 1000] {
        let batches: Vec<RecordBatch> = (0..rows).map(|i| batch.slice(i * 1000, 1000)).collect();
        let t = Instant::now();
        write_new(&schema, &batches, WriterProperties::default()).unwrap();
        times.push((rows, t.elapsed()));
    }

    eprintln!("{times:?}");
    let ratio = times[1].1.as_secs_f64() / times[0].1.as_secs_f64();
    assert!(ratio < 30.0, "{times:?}");
}

/// Dictionary child of a list view: each batch gathers into a dictionary
/// whose values are the shared ones, so its remap cache survives.
#[test]
fn list_view_dictionary_child_slices_cost() {
    let mut rng = helpers::rng(9);
    let nvals = 200_000;
    let values = pool(&DataType::Utf8, nvals, 0.0, &mut rng);
    let keys: Int32Array = (0..1_000_000)
        .map(|_| Some(rng.random_range(0..nvals) as i32))
        .collect();

    let child: ArrayRef = Arc::new(DictionaryArray::<Int32Type>::try_new(keys, values).unwrap());
    let item = Arc::new(Field::new("item", child.data_type().clone(), true));
    let lv = views::<i32>(&mut rng, item, child, 1_000_000, 3);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        lv.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![lv]).unwrap();
    let mut times = vec![];
    for rows in [50usize, 500] {
        let batches: Vec<RecordBatch> = (0..rows).map(|i| batch.slice(i * 100, 100)).collect();
        let t = Instant::now();
        write_new(&schema, &batches, WriterProperties::default()).unwrap();
        times.push((rows, t.elapsed()));
    }

    eprintln!("{times:?}");
    let ratio = times[1].1.as_secs_f64() / times[0].1.as_secs_f64();
    assert!(ratio < 30.0, "{times:?}");
}

/// The same input timed with both writers.
#[test]
#[ignore = "times both writers"]
fn list_view_of_run_end_child_timing() {
    let mut rng = helpers::rng(7);
    for n in [25_000usize, 50_000, 100_000, 200_000] {
        let ints: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n as i64));
        let child = ree_of(Arc::clone(&ints), &mut rng);
        let m = child.len();
        let item = Arc::new(Field::new("item", child.data_type().clone(), true));
        let offsets: Vec<i32> = (0..n).map(|_| rng.random_range(0..m) as i32).collect();
        let sizes: Vec<i32> = vec![1; n];
        let lv: ArrayRef = Arc::new(
            ListViewArray::try_new(item, offsets.into(), sizes.into(), child, None).unwrap(),
        );

        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            lv.data_type().clone(),
            true,
        )]));

        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![lv]).unwrap();
        let t = Instant::now();
        let new = write_new(
            &schema,
            std::slice::from_ref(&batch),
            WriterProperties::default(),
        )
        .unwrap();

        let tn = t.elapsed();
        let t = Instant::now();
        let old = write_old(&schema, &[batch], WriterProperties::default()).unwrap();
        let to = t.elapsed();
        assert_eq!(concat_read(&new), concat_read(&old));
        eprintln!("views {n}: par1-writer {tn:?}, reference {to:?}");
    }
}

/// The same cost with the run-end array one struct below the view.
#[test]
#[ignore = "times both writers"]
fn list_view_of_struct_of_run_end_timing() {
    let mut rng = helpers::rng(7);
    for n in [20_000usize, 40_000] {
        let ints: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n as i64));
        let ree = ree_of(Arc::clone(&ints), &mut rng);
        let m = ree.len();
        let st: ArrayRef = Arc::new(StructArray::new(
            vec![Field::new("r", ree.data_type().clone(), true)].into(),
            vec![ree],
            None,
        ));

        let item = Arc::new(Field::new("item", st.data_type().clone(), true));
        let offsets: Vec<i32> = (0..n).map(|_| rng.random_range(0..m) as i32).collect();
        let lv: ArrayRef = Arc::new(
            ListViewArray::try_new(item, offsets.into(), vec![1; n].into(), st, None).unwrap(),
        );

        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            lv.data_type().clone(),
            true,
        )]));

        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![lv]).unwrap();
        let t = Instant::now();
        write_new(
            &schema,
            std::slice::from_ref(&batch),
            WriterProperties::default(),
        )
        .unwrap();
        let tn = t.elapsed();
        let t = Instant::now();
        let r = write_old(&schema, &[batch], WriterProperties::default());

        eprintln!(
            "struct views {n}: par1-writer {tn:?}, reference {:?} ({})",
            t.elapsed(),
            r.is_ok()
        );
    }
}
