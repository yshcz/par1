//! Verifies that `par1` derive macros expand cleanly with only `--features derive`
//! (without enabling `reader` or `writer`).

#![cfg(feature = "derive")]

use par1::row::{ParquetRead, ParquetSchema, ParquetWrite, iter_batch};
use par1::{
    ParquetRead as DeriveRead, ParquetRow, ParquetSchema as DeriveSchema,
    ParquetWrite as DeriveWrite,
};

#[derive(Debug, PartialEq, ParquetRow)]
struct SharedRecord {
    #[parquet(timestamp_us, zstd = 2, delta)]
    ts: i64,
    #[parquet(field_id = 1, bloom(fpp = 0.02))]
    name: Option<String>,
    #[parquet(float16)]
    score: u16,
}

#[derive(Debug, DeriveSchema)]
struct SchemaOnly {
    #[expect(dead_code, reason = "schema-only test struct never instantiates field")]
    id: i32,
}

#[derive(Debug, PartialEq, DeriveWrite)]
struct WriteOnly<'a> {
    name: &'a str,
}

#[derive(Debug, PartialEq, DeriveRead)]
struct ReadOnly<'a> {
    name: &'a str,
}

#[test]
fn derive_works_without_reader_or_writer_features() {
    assert_eq!(SharedRecord::schema().len(), 3);
    assert_eq!(SharedRecord::column_settings().len(), 2);
    assert_eq!(SchemaOnly::schema().len(), 1);
    assert_eq!(SharedRecord::cols().name.field_id(), Some(1));

    let rows = vec![SharedRecord {
        ts: 42,
        name: Some("ok".into()),
        score: 0x3c00,
    }];
    let batch = SharedRecord::to_batch(&rows).unwrap();
    let back: Vec<SharedRecord> = iter_batch(&batch).unwrap().map(Result::unwrap).collect();
    assert_eq!(back, rows);

    let wb = WriteOnly::to_batch(&[WriteOnly { name: "borrowed" }]).unwrap();
    let rb = ReadOnly::bind_batch(&wb).unwrap();
    assert_eq!(
        par1::row::RowBatchReader::read_row(&rb, 0).unwrap(),
        ReadOnly { name: "borrowed" }
    );
}
