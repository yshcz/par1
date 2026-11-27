//! Arrays built unchecked with a layout Arrow's validation rejects: keys or
//! run ends outside their values in layers of dictionaries and run-end
//! encoding, and, drawn at random, a broken part at any depth of a nested
//! array (offsets out of order or outside their child, list views outside
//! their child, run ends that do not increase or stop short, children
//! shorter than their parent, validity of another length, keys and views
//! outside their values). Writing returns an error or a file that reads back
//! as the reference's; it never panics.
//!
//! Run once under Guard Malloc, to catch reads out of bounds that do not
//! panic: `DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib` with the test
//! binary. `PAR1_SEED` and `PAR1_CASES` set the random cases.

use crate::helpers;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{Buffer, NullBuffer, OffsetBuffer};
use arrow::datatypes::*;
use arrow_data::{ArrayData, ArrayDataBuilder};
use bytes::Bytes;
use parquet::file::properties::WriterProperties;
use rand::RngExt;
use rand::rngs::StdRng;

fn dict_unchecked(
    key_type: DataType,
    keys: Vec<i32>,
    nulls: Option<NullBuffer>,
    values: ArrayRef,
) -> ArrayRef {
    let keys_buf = match key_type {
        DataType::Int32 => Buffer::from_vec(keys.clone()),
        DataType::Int8 => Buffer::from_vec(keys.iter().map(|&k| k as i8).collect::<Vec<_>>()),
        DataType::UInt32 => Buffer::from_vec(keys.iter().map(|&k| k as u32).collect::<Vec<_>>()),
        DataType::UInt64 => {
            Buffer::from_vec(keys.iter().map(|&k| k as u32 as u64).collect::<Vec<_>>())
        }
        _ => unreachable!(),
    };

    let dt = DataType::Dictionary(Box::new(key_type), Box::new(values.data_type().clone()));
    let data = ArrayDataBuilder::new(dt)
        .len(keys.len())
        .add_buffer(keys_buf)
        .nulls(nulls)
        .add_child_data(values.to_data());

    // SAFETY: deliberately invalid input for the writer, which must not trust it
    make_array(unsafe { data.build_unchecked() })
}

fn ree_unchecked(ends: Vec<i32>, len: usize, values: ArrayRef) -> ArrayRef {
    let dt = DataType::RunEndEncoded(
        Arc::new(Field::new("run_ends", DataType::Int32, false)),
        Arc::new(Field::new("values", values.data_type().clone(), true)),
    );

    let ends = Int32Array::from(ends).into_data();
    let data = ArrayDataBuilder::new(dt)
        .len(len)
        .add_child_data(ends)
        .add_child_data(values.to_data());

    // SAFETY: deliberately invalid input for the writer, which must not trust it
    make_array(unsafe { data.build_unchecked() })
}

fn props() -> WriterProperties {
    WriterProperties::builder()
        .set_bloom_filter_enabled(true)
        .set_write_row_group_number_distinct_values(true)
        .build()
}

fn write_new(a: &ArrayRef) -> std::thread::Result<Result<Vec<u8>, String>> {
    let a = Arc::clone(a);

    catch_unwind(AssertUnwindSafe(move || {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            a.data_type().clone(),
            true,
        )]));

        let b = RecordBatch::try_new_with_options(
            Arc::clone(&schema),
            vec![a],
            &RecordBatchOptions::new().with_row_count(None),
        )
        .map_err(|e| e.to_string())?;
        let mut out = Vec::new();
        let mut w = par1_compat::ArrowWriter::try_new(&mut out, schema, Some(props()))
            .map_err(|e| e.to_string())?;
        w.write(&b).map_err(|e| e.to_string())?;
        w.close().map_err(|e| e.to_string())?;

        Ok(out)
    }))
}

fn write_old(a: &ArrayRef) -> Option<Vec<u8>> {
    let a = Arc::clone(a);

    catch_unwind(AssertUnwindSafe(move || {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            a.data_type().clone(),
            true,
        )]));

        let b = RecordBatch::try_new(Arc::clone(&schema), vec![a]).ok()?;
        let mut out = Vec::new();
        let mut w = parquet::arrow::ArrowWriter::try_new(&mut out, schema, Some(props())).ok()?;
        w.write(&b).ok()?;
        w.close().ok()?;

        Some(out)
    }))
    .ok()
    .flatten()
}

fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default()
}

#[test]
fn invalid_layers_error() {
    let ints: ArrayRef = Arc::new(Int64Array::from(vec![10, 20, 30]));
    let strs: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "c"]));
    let bools: ArrayRef = Arc::new(BooleanArray::from(vec![true, false, true]));
    let nulls3: ArrayRef = Arc::new(NullArray::new(3));
    let mut cases: Vec<(String, ArrayRef)> = vec![];
    for (vn, v) in [
        ("ints", &ints),
        ("strs", &strs),
        ("bools", &bools),
        ("nulls", &nulls3),
    ] {
        for kt in [
            DataType::Int8,
            DataType::Int32,
            DataType::UInt32,
            DataType::UInt64,
        ] {
            // inner key out of range, referenced
            let inner = dict_unchecked(kt.clone(), vec![0, 7, 2], None, Arc::clone(v));
            let outer = dict_unchecked(DataType::Int32, vec![1, 0, 2, 1], None, Arc::clone(&inner));
            cases.push((format!("{vn} {kt} dict(dict) inner oob referenced"), outer));

            // inner key out of range, not referenced by the outer keys
            let outer = dict_unchecked(DataType::Int32, vec![0, 2, 0], None, Arc::clone(&inner));
            cases.push((
                format!("{vn} {kt} dict(dict) inner oob unreferenced"),
                outer,
            ));

            // negative inner key
            let inner = dict_unchecked(kt.clone(), vec![0, -1, 2], None, Arc::clone(v));
            let outer = dict_unchecked(DataType::Int32, vec![1, 1], None, inner);
            cases.push((format!("{vn} {kt} dict(dict) inner negative"), outer));

            // outer key out of range of the inner dictionary
            let inner = dict_unchecked(kt.clone(), vec![0, 1, 2], None, Arc::clone(v));
            let outer = dict_unchecked(DataType::Int32, vec![0, 5], None, Arc::clone(&inner));
            cases.push((format!("{vn} {kt} dict(dict) outer oob"), outer));

            // outer key out of range at a null slot: valid
            let outer = dict_unchecked(
                DataType::Int32,
                vec![0, 1_000_000],
                Some(NullBuffer::from(vec![true, false])),
                Arc::clone(&inner),
            );

            cases.push((
                format!("{vn} {kt} dict(dict) outer oob at null (valid)"),
                outer,
            ));

            // inner key out of range at an inner null, referenced: valid
            let inner_n = dict_unchecked(
                kt.clone(),
                vec![0, 100, 2],
                Some(NullBuffer::from(vec![true, false, true])),
                Arc::clone(v),
            );

            let outer = dict_unchecked(DataType::Int32, vec![1, 0, 1], None, Arc::clone(&inner_n));
            cases.push((
                format!("{vn} {kt} dict(dict) inner oob at null (valid)"),
                outer,
            ));

            // run-end of a dictionary with oob keys
            let ree = ree_unchecked(vec![2, 4], 4, inner_n.slice(1, 2));
            cases.push((format!("{vn} {kt} ree(dict sliced) (valid)"), ree));
            let bad_inner = dict_unchecked(kt.clone(), vec![9, 9], None, Arc::clone(v));
            let ree = ree_unchecked(vec![2, 4], 4, bad_inner);
            cases.push((format!("{vn} {kt} ree(dict oob)"), ree));

            // dictionary of run-end whose run ends exceed its values
            let bad_ree = ree_unchecked(vec![2, 9], 9, Arc::clone(v).slice(0, 1));
            let outer = dict_unchecked(DataType::Int32, vec![0, 8, 3], None, bad_ree);
            cases.push((format!("{vn} {kt} dict(ree short values)"), outer));

            // run ends decreasing
            let bad_ree = ree_unchecked(vec![3, 1, 5], 5, Arc::clone(v));
            cases.push((format!("{vn} {kt} ree decreasing ends"), bad_ree));

            // run ends shorter than the length
            let bad_ree = ree_unchecked(vec![1, 2], 6, Arc::clone(v).slice(0, 2));
            cases.push((format!("{vn} {kt} ree ends short of len"), bad_ree));

            // three layers, oob in the middle
            let inner = dict_unchecked(kt.clone(), vec![0, 1, 2], None, Arc::clone(v));
            let mid = dict_unchecked(DataType::UInt32, vec![0, 3], None, inner);
            let outer = dict_unchecked(DataType::Int8, vec![1, 0], None, mid);
            cases.push((format!("{vn} {kt} three layers mid oob"), outer));

            // empty inner dictionary, null keys only: valid
            let empty = dict_unchecked(kt.clone(), vec![], None, Arc::clone(v));
            let outer = dict_unchecked(
                DataType::Int32,
                vec![5, 5],
                Some(NullBuffer::from(vec![false, false])),
                empty,
            );

            cases.push((format!("{vn} {kt} empty inner, null keys (valid)"), outer));
        }
    }

    let mut report = vec![];
    let mut panics = vec![];
    for (name, a) in cases {
        let validated = a.to_data().validate_full().is_ok();

        match write_new(&a) {
            Err(p) => panics.push(format!(
                "{name} (valid per arrow: {validated}): PANIC {}",
                panic_message(p.as_ref())
            )),
            Ok(Ok(_)) => report.push(format!("{name} (valid per arrow: {validated}): written")),
            Ok(Err(e)) => report.push(format!("{name} (valid per arrow: {validated}): error {e}")),
        }
    }

    if helpers::verbose() {
        eprintln!("{}", report.join("\n"));
    }

    assert!(panics.is_empty(), "{}", panics.join("\n"));
}

/// A run-end encoded column whose run ends stop short of its length.
#[test]
fn run_ends_short_of_len() {
    let values: ArrayRef = Arc::new(Int64Array::from(vec![10, 20]));
    let ree = ree_unchecked(vec![1, 2], 6, values);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        ree.data_type().clone(),
        true,
    )]));

    let b = RecordBatch::try_new(Arc::clone(&schema), vec![ree]).unwrap();
    let mut out = Vec::new();
    let mut w = par1_compat::ArrowWriter::try_new(&mut out, schema, None).unwrap();
    let r = w.write(&b);
    assert!(r.is_err(), "{r:?}");
}

/// Run ends that do not increase, or are zero or negative, are errors.
#[test]
fn run_ends_out_of_order_error() {
    let values: ArrayRef = Arc::new(Int64Array::from(vec![10, 20, 30]));

    for (ends, len) in [
        (vec![3, 1, 5], 5),
        (vec![0, 2, 4], 4),
        (vec![-1, 2, 4], 4),
        (vec![2, 2, 4], 4),
    ] {
        let ree = ree_unchecked(ends.clone(), len, Arc::clone(&values));
        assert!(matches!(write_new(&ree), Ok(Err(_))), "{ends:?}");
    }
}

/// The reference writer with the same input, for comparison.
#[test]
#[ignore = "prints how the reference writer handles the input"]
fn run_ends_short_of_len_reference() {
    let values: ArrayRef = Arc::new(Int64Array::from(vec![10, 20]));
    let ree = ree_unchecked(vec![1, 2], 6, values);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        ree.data_type().clone(),
        true,
    )]));

    let b = RecordBatch::try_new(Arc::clone(&schema), vec![ree]).unwrap();
    let mut out = Vec::new();
    let r = catch_unwind(AssertUnwindSafe(|| {
        let mut w = parquet::arrow::ArrowWriter::try_new(&mut out, schema, None).unwrap();
        w.write(&b)?;
        w.close().map(|_| ())
    }));

    eprintln!("reference: {:?}", r.as_ref().map_err(|_| "panic"));
}

/// A valid array of one of the kinds the writer takes apart, `depth` levels
/// of nesting at most.
fn valid_array(rng: &mut StdRng, len: usize, depth: usize) -> ArrayRef {
    let nulls = |rng: &mut StdRng, len: usize| {
        rng.random_bool(0.5)
            .then(|| NullBuffer::from((0..len).map(|_| rng.random_bool(0.8)).collect::<Vec<_>>()))
    };

    let leaf = depth == 0 || rng.random_bool(0.3);
    let kind = match leaf {
        true => rng.random_range(0..7),
        false => rng.random_range(7..14),
    };

    let child_len = |rng: &mut StdRng| rng.random_range(0..=len * 2 + 2);
    let item = |a: &ArrayRef| Arc::new(Field::new("item", a.data_type().clone(), true));

    match kind {
        0 => Arc::new(Int64Array::from_iter(
            (0..len).map(|i| rng.random_bool(0.8).then_some(i as i64 % 5)),
        )),
        1 => Arc::new(StringArray::from_iter(
            (0..len).map(|i| rng.random_bool(0.8).then(|| format!("s{}", i % 4))),
        )),
        2 => Arc::new(LargeBinaryArray::from_iter(
            (0..len).map(|i| rng.random_bool(0.8).then(|| vec![i as u8; i % 3])),
        )),
        3 => Arc::new(StringViewArray::from_iter((0..len).map(|i| {
            rng.random_bool(0.8)
                .then(|| format!("a string longer than twelve bytes {}", i % 3))
        }))),
        4 => {
            let values: ArrayRef = Arc::new(StringArray::from(vec!["x", "y", "z"]));
            let keys = Int8Array::from_iter(
                (0..len).map(|i| rng.random_bool(0.8).then_some((i % 3) as i8)),
            );
            Arc::new(DictionaryArray::try_new(keys, values).unwrap())
        }
        5 => {
            let runs = len.div_ceil(2).max(1);
            let mut ends: Vec<i32> = (1..runs).map(|r| (r * 2) as i32).collect();
            ends.push(len.max(1) as i32);
            let values = Int64Array::from_iter_values((0..ends.len()).map(|v| v as i64));
            let ree = RunArray::<Int32Type>::try_new(&Int32Array::from(ends), &values).unwrap();
            Arc::new(ree.slice(0, len))
        }
        6 => Arc::new(BooleanArray::from_iter(
            (0..len).map(|i| rng.random_bool(0.8).then_some(i % 2 == 0)),
        )),
        7 | 8 => {
            let n = child_len(rng);
            let child = valid_array(rng, n, depth - 1);
            let mut cuts: Vec<i32> = (0..len.saturating_sub(1))
                .map(|_| rng.random_range(0..=n) as i32)
                .collect();

            cuts.sort_unstable();
            let offsets: Vec<i32> = std::iter::once(0)
                .chain(cuts)
                .chain(std::iter::once(n as i32))
                .collect();

            let offsets = if len == 0 { vec![0] } else { offsets };
            let list = ListArray::new(
                item(&child),
                OffsetBuffer::new(offsets.into()),
                child,
                nulls(rng, len),
            );

            Arc::new(list)
        }
        9 | 10 => {
            let n = child_len(rng);
            let child = valid_array(rng, n, depth - 1);
            let starts: Vec<i32> = (0..len).map(|_| rng.random_range(0..=n) as i32).collect();
            let sizes: Vec<i32> = starts
                .iter()
                .map(|&s| rng.random_range(0..=(n as i32 - s).min(3)))
                .collect();

            let view = ListViewArray::new(
                item(&child),
                starts.into(),
                sizes.into(),
                child,
                nulls(rng, len),
            );

            Arc::new(view)
        }
        11 => {
            let a = valid_array(rng, len, depth - 1);
            let b = valid_array(rng, len, depth - 1);
            let fields = vec![
                Field::new("a", a.data_type().clone(), true),
                Field::new("b", b.data_type().clone(), true),
            ];
            Arc::new(StructArray::new(fields.into(), vec![a, b], nulls(rng, len)))
        }
        12 => {
            let child = valid_array(rng, len * 2, depth - 1);
            Arc::new(FixedSizeListArray::new(
                item(&child),
                2,
                child,
                nulls(rng, len),
            ))
        }
        _ => {
            let n = child_len(rng);
            let keys: ArrayRef = Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("k{i}")),
            ));

            let values = valid_array(rng, n, depth - 1);
            let entries = StructArray::new(
                vec![
                    Field::new("keys", DataType::Utf8, false),
                    Field::new("values", values.data_type().clone(), true),
                ]
                .into(),
                vec![keys, values],
                None,
            );

            let mut cuts: Vec<i32> = (0..len.saturating_sub(1))
                .map(|_| rng.random_range(0..=n) as i32)
                .collect();

            cuts.sort_unstable();
            let offsets: Vec<i32> = std::iter::once(0)
                .chain(cuts)
                .chain(std::iter::once(n as i32))
                .collect();

            let offsets = if len == 0 { vec![0] } else { offsets };
            let field = Arc::new(Field::new("entries", entries.data_type().clone(), false));

            Arc::new(MapArray::new(
                field,
                OffsetBuffer::new(offsets.into()),
                entries,
                nulls(rng, len),
                false,
            ))
        }
    }
}

/// `values` with the entry at `i` set to `v`.
fn with_entry<T: arrow::datatypes::ArrowNativeType>(
    buffer: &Buffer,
    i: usize,
    v: T,
) -> Option<Buffer> {
    let mut values: Vec<T> = buffer.typed_data::<T>().to_vec();
    *values.get_mut(i)? = v;
    Some(Buffer::from_vec(values))
}

/// `d` with one part broken, chosen at random, at its top or below.
fn broken(rng: &mut StdRng, d: &ArrayData) -> Option<(String, ArrayData)> {
    if !d.child_data().is_empty() && rng.random_bool(0.4) {
        let c = rng.random_range(0..d.child_data().len());
        let (what, child) = broken(rng, &d.child_data()[c])?;
        let mut children = d.child_data().to_vec();
        children[c] = child;
        let b = d.clone().into_builder().child_data(children);

        // SAFETY: deliberately invalid input for the writer, which must not trust it
        return Some((format!("{} > {what}", d.data_type()), unsafe {
            b.build_unchecked()
        }));
    }

    let (len, offset) = (d.len(), d.offset());
    let b = d.clone().into_builder();
    let pick_entry = |rng: &mut StdRng| offset + rng.random_range(0..=len);
    let bad_i32 = |rng: &mut StdRng| {
        *[-1, -1000, i32::MAX, 1 << 20, 3]
            .get(rng.random_range(0..5))
            .unwrap()
    };

    let (what, b) = match (rng.random_range(0..4), d.data_type()) {
        (0, _) => {
            let other = (len + rng.random_range(1..9)).saturating_sub(if rng.random_bool(0.5) {
                10
            } else {
                0
            });

            let other = if other == len { len + 1 } else { other };
            let bits: Vec<bool> = (0..other).map(|_| rng.random_bool(0.7)).collect();

            (
                "validity of another length".to_string(),
                b.nulls(Some(NullBuffer::from(bits))),
            )
        }
        (_, DataType::List(_) | DataType::Map(..) | DataType::Utf8 | DataType::Binary) => {
            let buffer = with_entry(&d.buffers()[0], pick_entry(rng), bad_i32(rng))?;
            let mut buffers = d.buffers().to_vec();
            buffers[0] = buffer;
            ("offset".to_string(), b.buffers(buffers))
        }
        (_, DataType::LargeList(_) | DataType::LargeUtf8 | DataType::LargeBinary) => {
            let v = i64::from(bad_i32(rng));
            let buffer = with_entry(&d.buffers()[0], pick_entry(rng), v)?;
            let mut buffers = d.buffers().to_vec();
            buffers[0] = buffer;
            ("large offset".to_string(), b.buffers(buffers))
        }
        (_, DataType::ListView(_)) if len > 0 => {
            let which = rng.random_range(0..2);
            let buffer = with_entry(
                &d.buffers()[which],
                offset + rng.random_range(0..len),
                bad_i32(rng),
            )?;
            let mut buffers = d.buffers().to_vec();
            buffers[which] = buffer;

            (
                format!("list view {}", ["offset", "size"][which]),
                b.buffers(buffers),
            )
        }
        (_, DataType::RunEndEncoded(..)) => {
            let ends = &d.child_data()[0];
            let mut values: Vec<i32> =
                ends.buffers()[0].typed_data::<i32>()[ends.offset()..][..ends.len()].to_vec();

            match rng.random_range(0..4) {
                0 => {
                    values.pop();
                }
                1 if !values.is_empty() => {
                    let i = rng.random_range(0..values.len());
                    values[i] = bad_i32(rng).min(0);
                }
                _ if values.len() > 1 => {
                    let i = rng.random_range(1..values.len());
                    values.swap(i - 1, i);
                }
                _ => return None,
            }

            let ends = Int32Array::from(values).into_data();
            let children = vec![ends, d.child_data()[1].clone()];
            ("run ends".to_string(), b.child_data(children))
        }
        (_, DataType::Dictionary(..)) if len > 0 => {
            let buffer = with_entry(&d.buffers()[0], offset + rng.random_range(0..len), i8::MAX)?;
            ("dictionary key".to_string(), b.buffers(vec![buffer]))
        }
        (_, DataType::Utf8View) if len > 0 => {
            let i = offset + rng.random_range(0..len);
            let view = d.buffers()[0].typed_data::<u128>()[i];
            let bad = view | (u128::from(rng.random_range(1u32..100)) << 64) | (40 << 96);
            let buffer = with_entry(&d.buffers()[0], i, bad)?;
            let mut buffers = d.buffers().to_vec();
            buffers[0] = buffer;
            ("byte view".to_string(), b.buffers(buffers))
        }
        (_, DataType::Struct(_) | DataType::FixedSizeList(..)) if !d.child_data().is_empty() => {
            let c = rng.random_range(0..d.child_data().len());
            let child = &d.child_data()[c];
            let shorter = child.slice(0, child.len() / 2);
            let mut children = d.child_data().to_vec();
            children[c] = shorter;
            ("shorter child".to_string(), b.child_data(children))
        }
        _ => return None,
    };

    // SAFETY: deliberately invalid input for the writer, which must not trust it
    Some((what, unsafe { b.build_unchecked() }))
}

/// Random arrays with a broken part: an error or a correct file, never a
/// panic. Where Arrow's validation accepts the broken array (the part was
/// unreachable, say below null lists) and the reference writes it, both
/// files read back alike.
#[test]
fn broken_layouts_error_without_panicking() {
    let (seed, cases) = (helpers::seed(0), helpers::num_cases(3000));
    let mut panics = vec![];
    let mut differ = vec![];
    let mut counts = [0usize; 3];
    for seed in seed..seed + cases {
        let mut rng = helpers::rng(seed);
        let len = rng.random_range(0..40);
        let valid = valid_array(&mut rng, len, 3);
        let valid = match rng.random_bool(0.3) && len > 2 {
            true => valid.slice(1, len - 2),
            false => valid,
        };

        let Some((what, data)) = broken(&mut rng, &valid.to_data()) else {
            continue;
        };

        // Arrays that cannot even be made are not the writer's concern
        let Ok(array) = catch_unwind(AssertUnwindSafe(|| make_array(data.clone()))) else {
            continue;
        };

        match write_new(&array) {
            Err(p) => panics.push(format!(
                "seed {seed}: {} {what}: {}",
                array.data_type(),
                panic_message(p.as_ref())
            )),
            Ok(Err(_)) => counts[0] += 1,
            Ok(Ok(new)) => {
                counts[1] += 1;

                if data.validate_full().is_ok()
                    && let Some(old) = write_old(&array)
                {
                    counts[2] += 1;
                    let read = |f: Vec<u8>| helpers::read(&Bytes::from(f)).0;
                    if read(new) != read(old) {
                        differ.push(format!("seed {seed}: {} {what}", array.data_type()));
                    }
                }
            }
        }
    }

    eprintln!("errors, files, files compared: {counts:?}");
    assert!(
        panics.is_empty(),
        "{} panics:\n{}",
        panics.len(),
        panics.join("\n")
    );
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}
