//! A native write and filtered read independently of the Arrow feature.

#![cfg(all(feature = "reader", feature = "writer"))]

use std::sync::Arc;

use bytes::Bytes;
use par1::ir::column::{IrBuf, IrData};
use par1::ir::schema::{IrField, IrSchema, IrType};
use par1::ir::{IrBatch, IrColumn};
use par1::{
    ColumnPred, ColumnTarget, Filter, ParquetReader, ParquetWriter, Projection, ReadOptions,
    Result, ScalarValue,
};

#[test]
fn native_facade_projects_and_filters() -> Result<()> {
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int32, false),
        IrField::new("payload", IrType::Int64, false),
    ]));
    let batch = IrBatch::new(
        Arc::clone(&schema),
        vec![
            IrColumn::new(IrData::Int32(IrBuf::from_vec(vec![1, 2, 1])), 0, 3, None)?,
            IrColumn::new(IrData::Int64(IrBuf::from_vec(vec![15, 20, 35])), 0, 3, None)?,
        ],
        3,
    )?;
    let mut file = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut file, schema)?;
    writer.write(&batch)?;
    writer.finish()?;

    let file = Bytes::from(file);
    let options = ReadOptions::new()
        .with_projection(Projection::names(["payload"]))
        .with_filter(Filter::Pred {
            target: ColumnTarget::Name("id".into()),
            pred: ColumnPred::Eq(ScalarValue::Int32(1)),
            null_allowed: false,
        });
    let mut reader = ParquetReader::open_with(file, options)?;
    let output = reader.next().expect("batch with matching rows")?;
    assert_eq!(output.row_count(), 2);
    assert_eq!(
        output.schema().fields(),
        &[IrField::new("payload", IrType::Int64, false)]
    );
    let IrData::Int64(values) = output.columns()[0].data() else {
        panic!("expected an i64 column");
    };
    assert_eq!(values.as_slice(), &[15, 35]);
    assert!(reader.next().is_none());
    Ok(())
}
