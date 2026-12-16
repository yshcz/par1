//! Validation at the native IR construction and writer intake boundaries.

use std::sync::Arc;

use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::offset::Offsets;
use par1_ir::schema::{IrField, IrSchema, IrType};
use par1_ir::values::{BinaryValues, DictKeys, Dictionary, SharedDict};
use par1_ir::{IrBatch, IrColumn, Validity};
use par1_writer::{IrColumnInput, ParquetWriter, shred_column};

#[test]
fn layout_and_semantic_failures_are_rejected_without_buffering_rows() {
    let field = IrField::new("payload", IrType::Binary, false);
    let schema = Arc::new(IrSchema::new(vec![field.clone()]));
    let mut writer = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();

    let wrong_col =
        IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64]), 0, 1, None).unwrap();
    assert!(
        shred_column(
            &field,
            IrColumnInput::new(&wrong_col, &IrType::Int64),
            false,
        )
        .is_err()
    );
    assert!(IrBatch::try_new(Arc::clone(&schema), vec![wrong_col], 1).is_err());
    assert_eq!(writer.metrics().buffered_rows, 0);

    let wrong_schema = Arc::new(IrSchema::new(vec![IrField::new(
        "payload",
        IrType::Int64,
        false,
    )]));
    let wrong_batch = IrBatch::try_new(
        wrong_schema,
        vec![
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![1i64]), 0, 1, None).unwrap(),
        ],
        1,
    )
    .unwrap();
    assert!(writer.write(&wrong_batch).is_err());
    assert_eq!(writer.metrics().buffered_rows, 0);

    let byte_array = |end: i32| {
        let offsets = Offsets::try_new(IrBuf::from_vec(vec![1i32, end]), 0, 1)?;
        let leaf = BinaryValues::try_new(offsets, RawBuf::from_vec(vec![0u8, 1, 2]))?;
        IrColumn::from_binary(leaf, None)
    };
    assert!(byte_array(0).is_err());
    assert!(byte_array(4).is_err());

    let batch = IrBatch::try_new(schema, vec![byte_array(3).unwrap()], 1).unwrap();
    writer.write(&batch).unwrap();
    assert_eq!(writer.finish().unwrap().file_metadata().num_rows(), 1);
}

#[test]
fn dict_leaf_rejects_key_outside_the_dictionary() {
    let values = SharedDict::new(
        IrColumn::from_typed(&IrType::Int32, IrBuf::from_vec(vec![42i32]), 0, 1, None).unwrap(),
    );
    let result = Dictionary::try_new(
        DictKeys::I8(IrBuf::from_vec(vec![0, -1])),
        values,
        1,
        1,
        None,
    );
    assert!(result.is_err());
}

#[test]
fn validity_computes_exact_null_count_without_trusting_caller_hints() {
    let validity = Validity::try_new(RawBuf::from_vec(vec![0b10]), 0, 2)
        .unwrap()
        .expect("bitmap contains one null");
    assert_eq!(validity.null_count(), 1);
    let all_valid = Validity::try_new(RawBuf::from_vec(vec![0b11]), 0, 2).unwrap();
    assert!(all_valid.is_none());
}

#[test]
fn projected_arrow_leaf_preserves_null_and_blank_row_placement() {
    use arrow_array::{Array, ArrayRef, ListArray, types::Int32Type};
    use arrow_schema::{Field as ArrowField, Schema as ArrowSchema};
    use par1_arrow::writer::{LeafColumn, ParquetWriter as ArrowParquetWriter};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let array: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>([
        Some(vec![Some(99)]),
        Some(vec![None, Some(10)]),
        Some(vec![]),
        None,
        Some(vec![Some(20), None, Some(30)]),
    ]));
    let array = array.slice(1, 4);
    let field = ArrowField::new("list", array.data_type().clone(), true);
    let schema = Arc::new(ArrowSchema::new(vec![field.clone()]));
    let mut out = Vec::new();
    let mut file = ArrowParquetWriter::try_new(&mut out, schema).unwrap();
    let mut encoder = file.column_encoders().unwrap().remove(0);
    let leaves = LeafColumn::compute(&field, &array).unwrap();
    encoder.write(&leaves[0]).unwrap();
    let mut rg = file.begin_row_group().unwrap();
    rg.append(&mut encoder.finish_chunk().unwrap()).unwrap();
    rg.finish().unwrap();
    file.finish().unwrap();

    let mut read = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(out))
        .unwrap()
        .build()
        .unwrap();
    let batch = read.next().unwrap().unwrap();
    assert_eq!(batch.column(0), &array);
    assert!(read.next().is_none());
}
