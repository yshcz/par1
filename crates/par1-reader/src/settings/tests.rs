use std::collections::HashMap;

use arrow_array::RecordBatch;
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use par1_arrow::schema_from_arrow;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::arrow::{ProjectionMask, parquet_to_arrow_schema_by_columns};

use super::*;
use crate::driver::ParquetReader;
use crate::filter::{ColumnSelector, col};
use crate::metadata::OpenOptions;

/// A nested schema: the leaves are `a`, `s.x`, `s.y.z`,
/// `s.y.w.list.item`, `l.list.item.p`, `l.list.item.q`,
/// `m.key_value.key`, `m.key_value.value.v` and `b`; `a` has field id 1.
fn nested_schema() -> Arc<Schema> {
    let list = |field: Field| DataType::List(Arc::new(field));
    let y = Fields::from(vec![
        Field::new("z", DataType::Utf8, true),
        Field::new(
            "w",
            list(Field::new_list_field(DataType::Int64, true)),
            true,
        ),
    ]);
    let s = Fields::from(vec![
        Field::new("x", DataType::Int32, false),
        Field::new("y", DataType::Struct(y), true),
    ]);
    let element = Fields::from(vec![
        Field::new("p", DataType::Int32, true),
        Field::new("q", DataType::LargeUtf8, true),
    ]);
    let entries = Fields::from(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new(
            "value",
            DataType::Struct(Fields::from(vec![Field::new("v", DataType::Int32, true)])),
            true,
        ),
    ]);
    let map = DataType::Map(
        Arc::new(Field::new("key_value", DataType::Struct(entries), false)),
        false,
    );
    let a = Field::new("a", DataType::Int32, true).with_metadata(HashMap::from([(
        "PARQUET:field_id".to_string(),
        "1".to_string(),
    )]));
    Arc::new(Schema::new(vec![
        a,
        Field::new("s", DataType::Struct(s), true),
        Field::new(
            "l",
            list(Field::new_list_field(DataType::Struct(element), true)),
            true,
        ),
        Field::new("m", map, true),
        Field::new("b", DataType::Utf8, true),
    ]))
}

fn nested_file() -> Bytes {
    let mut out = Vec::new();
    let batch = RecordBatch::new_empty(nested_schema());
    let mut writer = parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

/// The projected schema and leaves of every leaf and root subset against
/// those of arrow-rs, with and without the embedded schema.
#[test]
fn projected_schemas_match_arrow_rs() {
    let file = nested_file();
    for embedded in [true, false] {
        let mut meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();
        if embedded {
            let hint = schema_from_arrow(nested_schema().as_ref()).unwrap();
            meta = meta.with_schema_hint(&hint).unwrap();
        }
        let mapping = meta.leaf_mapping().mapping();
        let theirs = ArrowReaderMetadata::load(
            &file,
            ArrowReaderOptions::new().with_skip_arrow_metadata(!embedded),
        )
        .unwrap();
        let descr = theirs.metadata().file_metadata().schema_descr();
        let kv = theirs
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .filter(|_| embedded);
        let num_leaves = descr.num_columns();
        assert_eq!(num_leaves, 9);

        let check = |projection: Projection, mask: ProjectionMask| {
            let resolved = resolve_projection(mapping, &projection).unwrap();
            let expected: Vec<usize> = (0..num_leaves).filter(|&i| mask.leaf_included(i)).collect();
            assert_eq!(resolved.leaves, expected, "{projection:?}");
            let their_schema = parquet_to_arrow_schema_by_columns(descr, mask, kv).unwrap();
            assert_eq!(
                resolved.schema().fields(),
                schema_from_arrow(&their_schema).unwrap().fields(),
                "{projection:?}"
            );
            assert_eq!(resolved.schema().metadata(), meta.schema().metadata());
            assert_eq!(
                resolved.mapping.fields().len(),
                resolved.schema().fields().len()
            );
            let mut leaves = Vec::new();
            for field in resolved.mapping.fields() {
                field.leaves(&mut leaves);
            }
            assert_eq!(leaves, resolved.leaves);
        };
        for subset in 0u32..1 << num_leaves {
            let mut leaves: Vec<usize> =
                (0..num_leaves).filter(|i| subset & (1 << i) != 0).collect();
            let projection = Projection::leaves(leaves.clone());
            // A map is read whole: arrow-rs is given the whole map.
            if leaves.contains(&6) || leaves.contains(&7) {
                leaves.extend([6, 7]);
            }
            check(projection, ProjectionMask::leaves(descr, leaves));
        }
        for subset in 0u32..1 << 5 {
            let roots: Vec<usize> = (0..5).filter(|i| subset & (1 << i) != 0).collect();
            let mask = ProjectionMask::roots(descr, roots.iter().copied());
            check(Projection::roots(roots.clone()), mask.clone());
            let names = roots
                .iter()
                .rev()
                .map(|&r| meta.schema().fields()[r].name());
            check(Projection::names(names), mask);
        }
        check(Projection::All, ProjectionMask::all());
        check(Projection::None, ProjectionMask::none(num_leaves));
        check(
            Projection::paths([vec!["s", "y"], vec!["s", "y", "z"], vec!["b"]]),
            ProjectionMask::leaves(descr, [2, 3, 8]),
        );
        check(
            Projection::field_ids([1, 1]),
            ProjectionMask::leaves(descr, [0]),
        );
    }
}

/// The projection of a requested schema: only its columns, by its names.
#[test]
fn projections_of_a_requested_schema() {
    let file = nested_file();
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();
    let requested = Arc::new(Schema::new(vec![
        Field::new("b", DataType::Utf8View, true),
        par1_arrow::convert::field_to_arrow(&meta.schema().fields()[1])
            .unwrap()
            .as_ref()
            .clone(),
    ]));
    let meta = meta
        .with_requested_schema(&schema_from_arrow(&requested).unwrap())
        .unwrap();
    let mapping = meta.leaf_mapping().mapping();
    let all = resolve_projection(mapping, &Projection::All).unwrap();
    assert_eq!(all.leaves, [1, 2, 3, 8]);
    assert_eq!(all.schema(), meta.schema());
    // Roots are indices of the requested schema.
    let first = resolve_projection(mapping, &Projection::roots([0])).unwrap();
    assert_eq!(first.leaves, [8]);
    assert_eq!(
        first.schema().field(0).unwrap().data_type(),
        &par1_ir::schema::IrType::Utf8View
    );
    assert!(resolve_projection(mapping, &Projection::roots([2])).is_err());
    assert!(resolve_projection(mapping, &Projection::names(["a"])).is_err());
    assert!(resolve_projection(mapping, &Projection::leaves([0])).is_err());
    assert!(resolve_projection(mapping, &Projection::field_ids([1])).is_err());
    let s = resolve_projection(mapping, &Projection::paths([["s", "y", "z"]])).unwrap();
    assert_eq!(s.leaves, [2]);

    // Mixed selectors respect the requested schema too.
    let mixed = resolve_projection(
        mapping,
        &Projection::from([col("b"), ColumnSelector::path(["s", "y", "z"])]),
    )
    .unwrap();
    assert_eq!(mixed.leaves, [2, 8]);
    assert!(resolve_projection(mapping, &Projection::from([col("a")])).is_err());
    assert!(resolve_projection(mapping, &Projection::from([ColumnSelector::leaf(0)])).is_err());
    assert!(resolve_projection(mapping, &Projection::from([ColumnSelector::field_id(1)])).is_err());
    assert!(
        resolve_projection(
            mapping,
            &Projection::from([ColumnSelector::path(["l", "list", "item", "p"])])
        )
        .is_err()
    );
}

#[test]
fn mixed_selectors_dedup_map_keys_empty_and_errors() {
    let file = nested_file();
    let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();
    let mapping = meta.leaf_mapping().mapping();

    // Mixed name, path, field_id, and leaf resolve in schema order.
    let selectors = [
        col("b"),
        ColumnSelector::path(["s", "y", "z"]),
        ColumnSelector::field_id(1),
        ColumnSelector::leaf(4),
    ];
    let from_array = resolve_projection(mapping, &Projection::from(selectors.clone())).unwrap();
    assert_eq!(from_array.leaves, [0, 2, 4, 8]);
    assert_eq!(
        from_array.schema().fields(),
        resolve_projection(mapping, &Projection::leaves([0, 2, 4, 8]))
            .unwrap()
            .schema()
            .fields()
    );
    let from_vec = resolve_projection(mapping, &Projection::from(selectors.to_vec())).unwrap();
    assert_eq!(from_vec.leaves, from_array.leaves);
    let from_slice = resolve_projection(mapping, &Projection::from(selectors.as_slice())).unwrap();
    assert_eq!(from_slice.leaves, from_array.leaves);
    let from_ctor = resolve_projection(mapping, &Projection::selectors(selectors)).unwrap();
    assert_eq!(from_ctor.leaves, from_array.leaves);

    // Empty selectors match Projection::None.
    let empty: [ColumnSelector; 0] = [];
    let empty_arr = resolve_projection(mapping, &Projection::from(empty)).unwrap();
    assert!(empty_arr.leaves.is_empty());
    assert!(empty_arr.schema().fields().is_empty());
    let empty_ctor = resolve_projection(
        mapping,
        &Projection::selectors(std::iter::empty::<ColumnSelector>()),
    )
    .unwrap();
    assert!(empty_ctor.leaves.is_empty());

    // Overlapping group name, nested subgroup path, child path, and child leaf deduplicate.
    let dedup = resolve_projection(
        mapping,
        &Projection::from([
            col("s"),
            ColumnSelector::path(["s", "y"]),
            ColumnSelector::path(["s", "y", "z"]),
            ColumnSelector::leaf(1),
        ]),
    )
    .unwrap();
    let whole_s = resolve_projection(mapping, &Projection::names(["s"])).unwrap();
    assert_eq!(dedup.leaves, [1, 2, 3]);
    assert_eq!(dedup.schema().fields(), whole_s.schema().fields());

    // Selecting only a MAP value leaf preserves the MAP key leaf (and vice versa).
    let map_val = resolve_projection(
        mapping,
        &Projection::from([
            col("a"),
            ColumnSelector::path(["m", "key_value", "value", "v"]),
        ]),
    )
    .unwrap();
    assert_eq!(map_val.leaves, [0, 6, 7]);
    let map_key = resolve_projection(
        mapping,
        &Projection::from([ColumnSelector::leaf(6), col("b")]),
    )
    .unwrap();
    assert_eq!(map_key.leaves, [6, 7, 8]);

    // Missing selectors of every kind fail with clear messages.
    let err = resolve_projection(mapping, &Projection::from([col("missing")])).unwrap_err();
    assert!(err.to_string().contains("missing"), "{err}");
    let err = resolve_projection(
        mapping,
        &Projection::from([ColumnSelector::path(["s", "nope"])]),
    )
    .unwrap_err();
    assert!(err.to_string().contains("nope"), "{err}");
    let err =
        resolve_projection(mapping, &Projection::from([ColumnSelector::field_id(99)])).unwrap_err();
    assert!(err.to_string().contains("99"), "{err}");
    let err =
        resolve_projection(mapping, &Projection::from([ColumnSelector::leaf(99)])).unwrap_err();
    assert!(err.to_string().contains("99"), "{err}");
}
