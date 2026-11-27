//! Unusual schemas and layouts, each written by both writers and compared
//! (see `raw::check::check_case`).

use crate::helpers::invariants;
use crate::helpers::raw;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use arrow_data::ArrayDataBuilder;
use parquet::file::properties::{WriterProperties, WriterVersion};

fn props() -> Vec<WriterProperties> {
    vec![
        WriterProperties::default(),
        WriterProperties::builder()
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_data_page_row_count_limit(2)
            .set_max_row_group_row_count(Some(3))
            .build(),
    ]
}

fn one(name: &str, array: ArrayRef, nullable: bool) -> Vec<String> {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        array.data_type().clone(),
        nullable,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap();
    let mut out = vec![];
    for (i, p) in props().into_iter().enumerate() {
        for e in raw::check::check_case(i as u64, Arc::clone(&schema), vec![batch.clone()], p) {
            out.push(format!("{name} #{i}: {e}"));
        }
    }

    out
}

fn report(all: Vec<String>) {
    for e in &all {
        eprintln!("{e}");
    }
    let bad: Vec<_> = all.iter().filter(|e| !e.contains("INFO")).collect();
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Lists 127 deep take more than the default 2 MiB of test thread stack in
/// unoptimized builds, so the cases run on a thread of their own.
#[test]
fn odd_schemas() {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(odd_schemas_on_a_large_stack)
        .unwrap()
        .join()
        .unwrap();
}

fn odd_schemas_on_a_large_stack() {
    let mut all = vec![];

    // struct without fields
    let empty = StructArray::new_empty_fields(
        5,
        Some(NullBuffer::from(vec![true, false, true, true, false])),
    );

    all.extend(one("empty struct", Arc::new(empty.clone()), true));

    // struct holding an empty struct and an int
    let fields = Fields::from(vec![
        Field::new("e", DataType::Struct(Fields::empty()), true),
        Field::new("i", DataType::Int32, true),
    ]);

    let s = StructArray::new(
        fields,
        vec![
            Arc::new(empty),
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
        ],
        None,
    );

    all.extend(one("struct with empty struct", Arc::new(s), true));

    // fixed size list of size 0 and 1 over structs
    for size in [0i32, 1] {
        let sf = Fields::from(vec![Field::new("x", DataType::Utf8, true)]);
        let child = StructArray::new(
            sf.clone(),
            vec![Arc::new(StringArray::from_iter(
                (0..5 * size as usize).map(|i| Some(format!("{i}"))),
            ))],
            None,
        );

        let f = Arc::new(Field::new_list_field(DataType::Struct(sf), true));
        let fsl = FixedSizeListArray::try_new_with_length(
            f,
            size,
            Arc::new(child),
            Some(NullBuffer::from(vec![true, false, true, false, true])),
            5,
        )
        .unwrap();

        all.extend(one(&format!("fsl {size} of struct"), Arc::new(fsl), true));
    }

    // a map with sorted keys and odd field names
    {
        let entries = Fields::from(vec![
            Field::new("the.key", DataType::Utf8, false),
            Field::new("the value", DataType::Int64, true),
        ]);

        let st = StructArray::new(
            entries.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
                Arc::new(Int64Array::from(vec![Some(1), None, Some(3), Some(4)])),
            ],
            None,
        );

        let m = MapArray::new(
            Arc::new(Field::new("ent ries", DataType::Struct(entries), false)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 2, 2, 4])),
            st,
            Some(NullBuffer::from(vec![true, false, true])),
            true,
        );

        all.extend(one("odd map", Arc::new(m), true));
    }

    // list whose child has an ArrayData offset and a null list over a
    // span of child slots, all sliced at the ArrayData level twice
    {
        let child = Int32Array::from_iter((0..40).map(|i| (i % 4 != 0).then_some(i)));
        let child = make_array(child.into_data().slice(3, 30));
        let offsets: Vec<i32> = vec![2, 5, 9, 9, 15, 20, 28];
        let data = ArrayDataBuilder::new(DataType::List(Arc::new(Field::new_list_field(
            DataType::Int32,
            true,
        ))))
        .len(6)
        .add_buffer(arrow::buffer::Buffer::from_vec(offsets))
        .nulls(Some(NullBuffer::from(vec![
            true, false, true, true, false, true,
        ])))
        .child_data(vec![child.to_data()])
        .build()
        .unwrap();

        let l = make_array(data.slice(1, 5).slice(1, 3));
        all.extend(one("double sliced list", l, true));
    }

    // deep nesting: nullable lists of nullable items, max_def = 2 * depth + 1
    // (the crate caps levels at 254); levels compared with the reference's
    // without the Arrow reader, whose IPC schema decoder has a depth limit
    for depth in [20usize, 126, 127] {
        let mut a: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(3), Some(4)]));
        for d in 0..depth {
            let n = a.len();
            let f = Arc::new(Field::new_list_field(a.data_type().clone(), true));
            let offsets: Vec<i32> = if d == 0 {
                vec![0, 2, 2, 4]
            } else {
                (0..=n as i32).collect()
            };

            let len = offsets.len() - 1;
            let nulls: Vec<bool> = (0..len).map(|i| d % 3 != 1 || i != 0).collect();

            a = Arc::new(ListArray::new(
                f,
                OffsetBuffer::new(ScalarBuffer::from(offsets)),
                a,
                Some(NullBuffer::from(nulls)),
            ));
        }

        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            a.data_type().clone(),
            true,
        )]));

        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![a]).unwrap();

        for p in props() {
            let new = raw::check::try_new(&schema, std::slice::from_ref(&batch), &p);
            let old = raw::check::try_old(&schema, std::slice::from_ref(&batch), &p);

            match (new, old) {
                (Ok(n), Ok(o)) => {
                    for e in invariants::reference::compare_levels(&o, &n) {
                        all.push(format!("lists {depth} deep: {e}"));
                    }

                    for e in invariants::check_file_with(&n, Some(&p)) {
                        all.push(format!("lists {depth} deep: {e}"));
                    }
                }
                (n, o) => all.push(format!(
                    "INFO lists {depth} deep: new {:?} old {:?}",
                    n.err(),
                    o.err().map(|e| e.len())
                )),
            }
        }
    }

    report(all);
}

/// Nulls in a non-nullable field at reached positions, declared nullable in
/// the batch schema: both writers must reject them.
#[test]
fn lying_schemas_are_rejected_like_the_reference() {
    let mut all = vec![];
    let cases: Vec<(&str, DataType, DataType, ArrayRef)> = {
        let mut v = vec![];

        // list item
        let vals = Int32Array::from(vec![Some(1), None, Some(3)]);
        let lie = Arc::new(Field::new_list_field(DataType::Int32, true));
        let l = ListArray::new(
            lie,
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 2, 3])),
            Arc::new(vals),
            None,
        );

        v.push((
            "list item",
            DataType::List(Arc::new(Field::new_list_field(DataType::Int32, false))),
            l.data_type().clone(),
            Arc::new(l) as ArrayRef,
        ));

        // fixed size list item, null only under a valid entry
        let vals = Int32Array::from(vec![Some(1), Some(2), None, Some(4)]);
        let lie = Arc::new(Field::new_list_field(DataType::Int32, true));
        let l = FixedSizeListArray::try_new(lie, 2, Arc::new(vals), None).unwrap();
        v.push((
            "fsl item",
            DataType::FixedSizeList(Arc::new(Field::new_list_field(DataType::Int32, false)), 2),
            l.data_type().clone(),
            Arc::new(l) as ArrayRef,
        ));

        // map value
        let entries = Fields::from(vec![
            Field::new("keys", DataType::Utf8, false),
            Field::new("values", DataType::Int64, true),
        ]);

        let st = StructArray::new(
            entries.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "b"])),
                Arc::new(Int64Array::from(vec![Some(1), None])),
            ],
            None,
        );

        let m = MapArray::new(
            Arc::new(Field::new("entries", DataType::Struct(entries), false)),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2])),
            st,
            None,
            false,
        );

        let honest = DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(Fields::from(vec![
                    Field::new("keys", DataType::Utf8, false),
                    Field::new("values", DataType::Int64, false),
                ])),
                false,
            )),
            false,
        );

        v.push((
            "map value",
            honest,
            m.data_type().clone(),
            Arc::new(m) as ArrayRef,
        ));
        v
    };

    for (name, writer_type, batch_type, array) in cases {
        let ws = Arc::new(Schema::new(vec![Field::new("c", writer_type, true)]));
        let bs = Arc::new(Schema::new(vec![Field::new("c", batch_type, true)]));
        let batch = RecordBatch::try_new(bs, vec![array]).unwrap();
        let p = WriterProperties::default();
        let new = raw::check::try_new(&ws, std::slice::from_ref(&batch), &p);
        let old = raw::check::try_old(&ws, &[batch], &p);

        if new.is_ok() != old.is_ok() {
            all.push(format!("{name}: new {:?} old {:?}", new.err(), old.err()));
        } else if new.is_ok() {
            all.push(format!("{name}: both accept (INFO)"));
        }
    }

    report(all);
}
