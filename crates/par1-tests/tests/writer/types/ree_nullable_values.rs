//! A non-nullable run-end encoded field whose values field is nullable is
//! an optional Parquet column, as `parquet`'s schema conversion makes it,
//! below structs and lists too.

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::*;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

/// A run-end encoded array of 6 rows, no nulls, whose values field is
/// nullable (`RunArray::try_new` always makes it so).
fn runs() -> ArrayRef {
    let values: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
    let ends = Int32Array::from(vec![2, 4, 6]);
    Arc::new(RunArray::<Int32Type>::try_new(&ends, &values).unwrap())
}

fn write_both(column: ArrayRef) -> (Result<Bytes, String>, Bytes) {
    let schema = Arc::new(Schema::new(vec![Field::new(
        "c",
        column.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
    let new = (|| {
        let mut out = Vec::new();
        let mut w = par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None)
            .map_err(|e| e.to_string())?;
        w.write(&batch).map_err(|e| e.to_string())?;
        w.close().map_err(|e| e.to_string())?;
        Ok(Bytes::from(out))
    })();

    let mut out = Vec::new();
    let mut w = parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
    (new, Bytes::from(out))
}

fn rows(file: &Bytes) -> usize {
    ParquetRecordBatchReaderBuilder::try_new(file.clone())
        .unwrap()
        .build()
        .unwrap()
        .map(|b| b.unwrap().num_rows())
        .sum()
}

/// struct<r: RunEndEncoded (non-nullable field, nullable values)>
#[test]
fn ree_in_struct_with_nullable_values_is_written() {
    let r = runs();
    let field = Arc::new(Field::new("r", r.data_type().clone(), false));
    let column: ArrayRef = Arc::new(StructArray::from(vec![(field, r)]));
    let (new, old) = write_both(column);
    assert_eq!(rows(&old), 6, "the reference writes it");
    let new = new.expect("par1-writer rejects a valid batch the reference writes");
    assert_eq!(rows(&new), 6);
}

/// list<item: RunEndEncoded (non-nullable field, nullable values)>
#[test]
fn ree_list_item_with_nullable_values_is_written() {
    let r = runs();
    let item = Arc::new(Field::new("item", r.data_type().clone(), false));
    let column: ArrayRef = Arc::new(ListArray::new(
        item,
        OffsetBuffer::new(vec![0, 2, 6].into()),
        r,
        None,
    ));

    let (new, old) = write_both(column);
    assert_eq!(rows(&old), 2, "the reference writes it");
    let new = new.expect("par1-writer rejects a valid batch the reference writes");
    assert_eq!(rows(&new), 2);
}
