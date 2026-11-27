//! `FileWriter`, `ColumnEncoder` and `EncodedChunk` of this crate: files
//! assembled from chunks, by this crate's writer or by `parquet`'s
//! `SerializedFileWriter`.

use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use par1_compat::{ArrowWriter, ColumnEncoder, EncodedChunk, FileWriter, LeafColumn};
use parquet::arrow::{ArrowSchemaConverter, add_encoded_arrow_schema_to_metadata};
use parquet::errors::ParquetError;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::{CdcOptions, EnabledStatistics, WriterProperties};
use parquet::file::writer::SerializedFileWriter;

use crate::data::{assert_returned, batch, read, read_metadata, schema};
use crate::generate::Rng;

/// Encodes `batch` with `encoders`, one chunk per leaf column.
fn encode(
    encoders: &mut [ColumnEncoder],
    schema: &SchemaRef,
    batch: &RecordBatch,
) -> Vec<EncodedChunk> {
    let leaves: Vec<LeafColumn> = schema
        .fields()
        .iter()
        .zip(batch.columns())
        .flat_map(|(field, column)| LeafColumn::compute(field, column).unwrap())
        .collect();
    encoders
        .iter_mut()
        .zip(&leaves)
        .map(|(encoder, leaf)| {
            encoder.write(leaf).unwrap();
            encoder.finish_chunk().unwrap()
        })
        .collect()
}

fn props() -> WriterProperties {
    WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(true)
        .build()
}

/// A file of `row_groups` written through this crate's `FileWriter`.
fn through_file_writer(schema: &SchemaRef, row_groups: &[RecordBatch]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut writer = FileWriter::try_new(&mut out, Arc::clone(schema), Some(props())).unwrap();
    let mut encoders = writer.column_encoders().unwrap();
    for batch in row_groups {
        let chunks = encode(&mut encoders, schema, batch);
        writer.start_row_group().unwrap();
        for (encoder, mut chunk) in encoders.iter_mut().zip(chunks) {
            writer.append_chunk(&mut chunk).unwrap();
            assert!(chunk.close_result().is_none());
            encoder.recycle(chunk);
        }
        writer.close_row_group().unwrap();
    }
    writer.append_key_value_metadata(KeyValue::new("k".into(), "v".to_string()));
    let metadata = writer.close().unwrap();
    assert_returned(&metadata, &out, "file writer");
    out
}

#[test]
fn file_writer_returns_what_the_file_holds() {
    let schema = schema();
    let mut rng = Rng(21);
    let row_groups: Vec<_> = [3_000, 1, 700]
        .map(|n| batch(&schema, n, &mut rng))
        .to_vec();
    let file = through_file_writer(&schema, &row_groups);

    let all = arrow::compute::concat_batches(&schema, &row_groups).unwrap();
    assert_eq!(read(&file).columns(), all.columns());
    let metadata = read_metadata(&file);
    assert!(metadata.page_index().is_some());
    let kv = metadata.file_metadata().key_value_metadata().unwrap();
    assert_eq!(kv.last().unwrap().key, "k");
    assert!(kv.iter().any(|kv| kv.key == "ARROW:schema"));

    // The same rows through the `ArrowWriter`, one row group per batch.
    let mut out = Vec::new();
    let mut w = ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props())).unwrap();
    for b in &row_groups {
        w.write(b).unwrap();
        w.flush().unwrap();
    }
    w.append_key_value_metadata(KeyValue::new("k".into(), "v".to_string()));
    w.close().unwrap();
    assert!(out == file, "ArrowWriter and FileWriter files differ");
}

#[test]
fn append_to_row_group_writes_what_parquet_reads() {
    let schema = schema();
    let mut rng = Rng(22);
    let row_groups: Vec<_> = [2_000, 3].map(|n| batch(&schema, n, &mut rng)).to_vec();
    let props = props();
    let parquet = ArrowSchemaConverter::new().convert(&schema).unwrap();
    let mut encoders = ColumnEncoder::try_new_for_schema(&schema, &parquet, &props).unwrap();
    for (encoder, descr) in encoders.iter().zip(parquet.columns()) {
        assert_eq!(encoder.column_descr(), descr);
    }

    let mut file_props = props.clone();
    add_encoded_arrow_schema_to_metadata(&schema, &mut file_props);
    let mut out = Vec::new();
    let mut writer =
        SerializedFileWriter::new(&mut out, parquet.root_schema_ptr(), Arc::new(file_props))
            .unwrap();
    for batch in &row_groups {
        let chunks = encode(&mut encoders, &schema, batch);
        let mut row_group = writer.next_row_group().unwrap();
        for (encoder, mut chunk) in encoders.iter_mut().zip(chunks) {
            let close = chunk.close_result().unwrap();
            assert_eq!(
                close.metadata.column_descr(),
                encoder.column_descr().as_ref()
            );
            assert_eq!(close.rows_written, batch.num_rows() as u64);
            chunk.append_to_row_group(&mut row_group).unwrap();
            assert!(chunk.close_result().is_none());
            assert!(chunk.append_to_row_group(&mut row_group).is_err());
            encoder.recycle(chunk);
        }
        row_group.close().unwrap();
    }
    writer.append_key_value_metadata(KeyValue::new("k".into(), "v".to_string()));
    writer.close().unwrap();

    let all = arrow::compute::concat_batches(&schema, &row_groups).unwrap();
    assert_eq!(read(&out).columns(), all.columns());
    assert!(read_metadata(&out).page_index().is_some());
    assert!(
        out == through_file_writer(&schema, &row_groups),
        "SerializedFileWriter and FileWriter files differ"
    );
}

#[test]
fn encoders_append_only_at_their_column() {
    let schema = schema();
    let batch = batch(&schema, 50, &mut Rng(23));
    let parquet = ArrowSchemaConverter::new().convert(&schema).unwrap();
    let props = WriterProperties::new();
    let leaves: Vec<LeafColumn> = schema
        .fields()
        .iter()
        .zip(batch.columns())
        .flat_map(|(field, column)| LeafColumn::compute(field, column).unwrap())
        .collect();
    // The leaf fields of the columns used below: the first and the list's
    // item, whose descriptor has a repeated ancestor.
    let list = parquet
        .columns()
        .iter()
        .position(|c| c.max_rep_level() > 0)
        .unwrap();
    let DataType::List(item) = schema.field(list).data_type() else {
        panic!("not a list");
    };
    let fields = [(0, schema.field(0)), (list, item.as_ref())];
    // The chunk of leaf `column` from an encoder made of `parquet`'s
    // descriptor.
    let encode_as = |field: &Field, column: usize| {
        let descr = Arc::clone(&parquet.columns()[column]);
        let mut encoder = ColumnEncoder::try_new(field, descr, &props).unwrap();
        encoder.write(&leaves[column]).unwrap();
        encoder.finish_chunk().unwrap()
    };

    let mut out = Vec::new();
    let mut writer = FileWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    let mut encoders = writer.column_encoders().unwrap();
    let mut chunks = encode(&mut encoders, &schema, &batch);
    writer.start_row_group().unwrap();

    // The chunk of column 1 at position 0; then every column in order, those
    // of `fields` from encoders made of `parquet`'s descriptors, each but
    // the last followed by a chunk of column 0, which fits only at 0.
    assert!(writer.append_chunk(&mut chunks[1]).is_err());
    let last = chunks.len() - 1;
    for (column, own) in chunks.iter_mut().enumerate() {
        match fields.iter().find(|(c, _)| *c == column) {
            Some(&(_, field)) => {
                let mut chunk = encode_as(field, column);
                writer.append_chunk(&mut chunk).unwrap();
                assert!(chunk.close_result().is_none());
            }
            None => writer.append_chunk(own).unwrap(),
        }
        if column < last {
            let mut chunk = encode_as(schema.field(0), 0);
            assert!(
                writer.append_chunk(&mut chunk).is_err(),
                "at {}",
                column + 1
            );
            assert!(chunk.close_result().is_some());
        }
    }
    writer.close_row_group().unwrap();
    writer.close().unwrap();
    assert_eq!(read(&out).columns(), batch.columns());
}

/// A chunk of the same column of a file of another schema: encoders of a
/// file with an `Int64` column, a file with an `Int32` column.
#[test]
fn chunks_of_another_schema_are_rejected() {
    let a64 = Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, false)]));
    let a32 = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
    let other = FileWriter::try_new(Vec::new(), Arc::clone(&a64), None).unwrap();
    let mut encoders = other.column_encoders().unwrap();
    let ints: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
    encoders[0]
        .write(&LeafColumn::compute(a64.field(0), &ints).unwrap()[0])
        .unwrap();
    let mut chunk = encoders[0].finish_chunk().unwrap();

    let mut out = Vec::new();
    let mut writer = FileWriter::try_new(&mut out, Arc::clone(&a32), None).unwrap();
    writer.start_row_group().unwrap();
    let err = writer.append_chunk(&mut chunk).unwrap_err();
    assert!(
        err.to_string().contains("column descriptor mismatch"),
        "{err}"
    );
    assert!(chunk.close_result().is_some());
}

#[test]
fn unsupported_properties_are_rejected() {
    let schema = schema();
    let props = WriterProperties::builder()
        .set_content_defined_chunking(Some(CdcOptions::default()))
        .build();
    let nyi =
        |r: Result<(), ParquetError>| assert!(matches!(r, Err(ParquetError::NYI(_))), "{r:?}");
    let mut out = Vec::new();
    nyi(FileWriter::try_new(&mut out, Arc::clone(&schema), Some(props.clone())).map(drop));
    assert!(out.is_empty());
    let parquet = ArrowSchemaConverter::new().convert(&schema).unwrap();
    nyi(ColumnEncoder::try_new_for_schema(&schema, &parquet, &props).map(drop));
    nyi(ColumnEncoder::try_new(schema.field(0), parquet.column(0), &props).map(drop));
}
