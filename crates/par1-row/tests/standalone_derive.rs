//! Verifies that `par1-row --features derive` works standalone in a model crate
//! without depending on `par1`, `par1-reader`, `par1-writer`, `par1-kernel`, or
//! `par1-compress`.

#![cfg(feature = "derive")]

use par1_row::{
    ColumnCondition, ColumnSelector, ColumnStep, ParquetRead, ParquetRow, ParquetSchema,
    ParquetWrite, Predicate, ScalarValue, col, iter_batch,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
#[parquet(crate = "par1_row", rename_all = "snake_case")]
enum Status {
    Pending,
    InProgress,
    #[parquet(rename = "done")]
    Completed,
}

#[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
#[parquet(crate = "par1_row", transparent)]
struct UserId(i64);

#[derive(Debug, Clone, PartialEq, ParquetRow)]
#[parquet(crate = "par1_row", sort_by(id asc))]
struct Record {
    #[parquet(field_id = 1)]
    id: UserId,
    #[parquet(zstd = 3, bloom(fpp = 0.01, ndv = 1000))]
    name: String,
    status: Status,
    #[parquet(decimal(9, 2))]
    amount: Option<i32>,
    #[parquet(default)]
    note: String,
}

#[derive(Debug, PartialEq, ParquetRead)]
#[parquet(crate = "par1_row")]
struct RecordView<'a> {
    #[parquet(field_id = 1)]
    id: UserId,
    name: &'a str,
    status: Status,
}

#[derive(Debug, ParquetWrite)]
#[parquet(crate = "par1_row")]
struct RecordInsert<'a> {
    #[parquet(field_id = 1)]
    id: UserId,
    name: &'a str,
    status: Status,
}

#[derive(Debug, ParquetSchema)]
#[parquet(crate = "par1_row")]
#[expect(
    dead_code,
    reason = "schema-only test struct never instantiates fields"
)]
struct SchemaOnly {
    key: String,
    value: i64,
}

#[test]
fn standalone_batch_roundtrip_and_cols() {
    let rows = vec![
        Record {
            id: UserId(1),
            name: "alpha".to_string(),
            status: Status::Pending,
            amount: Some(1250),
            note: "first".to_string(),
        },
        Record {
            id: UserId(2),
            name: "beta".to_string(),
            status: Status::Completed,
            amount: None,
            note: String::new(),
        },
    ];

    let batch = Record::to_batch(&rows).expect("encode batch");
    assert_eq!(batch.num_rows(), 2);

    let owned: Vec<Record> = iter_batch::<Record>(&batch)
        .expect("bind owned")
        .collect::<par1_row::Result<_>>()
        .expect("decode owned");
    assert_eq!(owned, rows);

    let borrowed: Vec<RecordView<'_>> = iter_batch::<RecordView<'_>>(&batch)
        .expect("bind borrowed")
        .collect::<par1_row::Result<_>>()
        .expect("decode borrowed");
    assert_eq!(
        borrowed,
        vec![
            RecordView {
                id: UserId(1),
                name: "alpha",
                status: Status::Pending,
            },
            RecordView {
                id: UserId(2),
                name: "beta",
                status: Status::Completed,
            },
        ]
    );

    let inserts = [RecordInsert {
        id: UserId(9),
        name: "gamma",
        status: Status::InProgress,
    }];
    let insert_batch = RecordInsert::to_batch(&inserts).expect("encode insert");
    assert_eq!(insert_batch.num_rows(), 1);

    assert_eq!(SchemaOnly::schema().fields().len(), 2);
    assert_eq!(Record::fields().len(), 5);
    assert_eq!(Record::column_settings().len(), 1);
    assert_eq!(Record::sort_columns().len(), 1);

    let cols = Record::cols();
    let expected_id_selector = ColumnSelector::steps([ColumnStep::field_id("id", 1)]);
    assert_eq!(cols.id.field_id(), Some(1));
    assert_eq!(cols.id.steps(), Some(&[ColumnStep::field_id("id", 1)][..]));
    assert_eq!(cols.id.selector(), expected_id_selector);
    assert_eq!(ColumnSelector::from(&cols.id), expected_id_selector);
    assert_eq!(ColumnSelector::from(cols.name.clone()), col("name"));
    assert_eq!(
        cols.id.eq(42),
        ColumnCondition::new(expected_id_selector, Predicate::Eq(ScalarValue::Int64(42)))
    );
    assert_eq!(
        cols.status.eq(Status::Completed).or_null(),
        ColumnCondition {
            column: ColumnSelector::Name("status".to_string()),
            pred: Predicate::Eq(ScalarValue::Bytes(bytes::Bytes::from_static(b"done"))),
            null_allowed: true,
        }
    );
    assert_eq!(cols.name.path(), Some(&["name".to_string()][..]));
}
