//! Validation at the Arrow-free writer intake.

use std::sync::Arc;

use par1_ir::column::{IrBuf, IrData, Offsets};
use par1_ir::levels::{Layer, Levels};
use par1_ir::schema::{IrField, IrSchema, IrType};
use par1_ir::{IrBatch, IrColumn, IrNulls};
use par1_writer::{IrLeaf, ParquetWriter};

#[test]
fn layout_and_semantic_failures_do_not_buffer_rows() {
    let schema = Arc::new(IrSchema::new(vec![IrField::new(
        "payload",
        IrType::Binary,
        false,
    )]));
    let mut writer = ParquetWriter::try_new(Vec::new(), Arc::clone(&schema)).unwrap();
    let wrong_layout = IrColumn::new(IrData::Int64(IrBuf::from_vec(vec![1])), 0, 1, None).unwrap();
    assert!(IrLeaf::try_new(IrType::Binary, wrong_layout.clone(), None).is_err());
    let byte_array = |end: i32| {
        IrColumn::new(
            IrData::Binary {
                offsets: Offsets::I32(IrBuf::from_vec(vec![1, end])),
                values: IrBuf::from_vec(vec![0, 1, 2]),
            },
            0,
            1,
            None,
        )
        .unwrap()
    };
    for input in [wrong_layout, byte_array(0), byte_array(4)] {
        let batch = IrBatch::new(Arc::clone(&schema), vec![input], 1).unwrap();
        assert!(writer.write(&batch).is_err());
        assert_eq!(writer.metrics().buffered_rows, 0);
    }
    let batch = IrBatch::new(schema, vec![byte_array(3)], 1).unwrap();
    writer.write(&batch).unwrap();
    assert_eq!(writer.finish().unwrap().file_metadata().num_rows(), 1);
}

#[test]
fn leaf_rejects_key_outside_the_dictionary() {
    let keys = IrColumn::new(IrData::Int8(IrBuf::from_vec(vec![0, -1])), 0, 2, None).unwrap();
    let values = IrColumn::new(IrData::Int32(IrBuf::from_vec(vec![42])), 0, 1, None).unwrap();
    let dictionary = IrData::Dictionary {
        keys: Box::new(keys),
        values: Arc::new(values),
    };
    let column = IrColumn::new(dictionary, 1, 1, None).unwrap();
    let ty = IrType::Dictionary(Box::new(IrType::Int8), Box::new(IrType::Int32));
    assert!(IrLeaf::try_new(ty, column, None).is_err());
}

#[test]
fn equal_counts_cannot_relocate_a_nested_value() {
    let validity = IrNulls::new(IrBuf::from_vec(vec![0b10]), 0, 2, Some(1)).unwrap();
    let column = IrColumn::new(
        IrData::Int32(IrBuf::from_vec(vec![10, 20])),
        0,
        2,
        Some(validity),
    )
    .unwrap();
    let rep = Arc::new(vec![0, 1]);
    let ambiguous = Levels::new(
        vec![2, 1],
        Some(Arc::clone(&rep)),
        2,
        1,
        1,
        vec![Layer::Fixed(2)],
        0,
    )
    .unwrap();
    assert!(IrLeaf::try_new(IrType::Int32, column.clone(), Some(Arc::new(ambiguous))).is_err());

    let compact = Levels::new(vec![1, 2], Some(rep), 2, 1, 1, vec![], 0).unwrap();
    assert!(IrLeaf::try_project(IrType::Int32, &column, Arc::new(compact), [1]).is_ok());
}

#[test]
fn false_all_valid_count_is_rejected() {
    let schema = Arc::new(IrSchema::new(vec![IrField::new(
        "values",
        IrType::Int32,
        true,
    )]));
    let validity = IrNulls::new(IrBuf::from_vec(vec![0b10]), 0, 2, Some(0)).unwrap();
    let column = IrColumn::new(
        IrData::Int32(IrBuf::from_vec(vec![10, 20])),
        0,
        2,
        Some(validity),
    )
    .unwrap();
    assert!(IrLeaf::try_new(IrType::Int32, column.clone(), None).is_err());
    let batch = IrBatch::new(Arc::clone(&schema), vec![column], 2).unwrap();
    let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
    assert!(writer.write(&batch).is_err());
    assert_eq!(writer.metrics().buffered_rows, 0);
}

#[test]
fn cached_counts_in_dictionary_values_are_checked() {
    let ty = IrType::Dictionary(Box::new(IrType::UInt32), Box::new(IrType::Int32));
    let schema = Arc::new(IrSchema::new(vec![IrField::new("keys", ty.clone(), true)]));
    let validity = IrNulls::new(IrBuf::from_vec(vec![0b10]), 0, 2, Some(0)).unwrap();
    let values = IrColumn::new(
        IrData::Int32(IrBuf::from_vec(vec![10, 20])),
        0,
        2,
        Some(validity),
    )
    .unwrap();
    let keys = IrColumn::new(IrData::UInt32(IrBuf::from_vec(vec![1])), 0, 1, None).unwrap();
    let dictionary = IrData::Dictionary {
        keys: Box::new(keys),
        values: Arc::new(values),
    };
    let column = IrColumn::new(dictionary, 0, 1, None).unwrap();
    assert!(IrLeaf::try_new(ty, column.clone(), None).is_err());
    let batch = IrBatch::new(Arc::clone(&schema), vec![column], 1).unwrap();
    let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
    assert!(writer.write(&batch).is_err());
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
