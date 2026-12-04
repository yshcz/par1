//! A native write and filtered read through the facade, without Arrow enabled.

#![cfg(all(feature = "reader", feature = "writer", not(feature = "arrow")))]

use std::sync::Arc;

use bytes::Bytes;
use par1::ir::column::{ColumnData, Values};
use par1::ir::schema::{DataType, Field, Schema};
use par1::ir::{IrBatch, IrColumn};
use par1::{
    ColumnPredicate, ColumnTarget, FileDecoderBuilder, Filter, OpenConfig, ParquetWriter,
    Projection, ReaderMetadata, Result, ScalarValue,
};

#[test]
fn native_facade_projects_and_filters() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Int64, false),
    ]));
    let batch = IrBatch::new(
        Arc::clone(&schema),
        vec![
            IrColumn::new(ColumnData::Int32(Values::Owned(vec![1, 2, 1])), 0, 3, None)?,
            IrColumn::new(
                ColumnData::Int64(Values::Owned(vec![15, 20, 35])),
                0,
                3,
                None,
            )?,
        ],
        3,
    )?;
    let mut file = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;

    let file = Bytes::from(file);
    let metadata = ReaderMetadata::open(&file, OpenConfig::default())?;
    let mut reader = FileDecoderBuilder::new(metadata)
        .with_projection(Projection::names(["payload"]))
        .with_filter(Filter::Column {
            target: ColumnTarget::Name("id".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(1)),
            null_allowed: false,
        })
        .build_reader(file)?;
    let output = reader.next().expect("batch with matching rows")?;
    assert_eq!(output.row_count(), 2);
    assert_eq!(
        output.schema().fields(),
        &[Field::new("payload", DataType::Int64, false)]
    );
    let ColumnData::Int64(values) = output.columns()[0].data() else {
        panic!("expected an i64 column");
    };
    assert_eq!(values.as_slice()?, &[15, 35]);
    assert!(reader.next().is_none());
    Ok(())
}
