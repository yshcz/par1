//! The `ArrowWriter` of this crate against `parquet::arrow::ArrowWriter` and
//! the native writer, and the states it documents.

use std::io::Write;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int32Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use par1_compat::{ArrowWriter, ArrowWriterOptions, writer_properties_from_parquet};
use parquet::arrow::ArrowSchemaConverter;
use parquet::errors::ParquetError;
use parquet::file::metadata::{KeyValue, ParquetMetaData};
use parquet::file::properties::{CdcOptions, WriterProperties};
use parquet::schema::types::SchemaDescriptor;

use crate::data::{as_read, assert_returned, batch, random_props, read, read_metadata, schema};
use crate::generate::Rng;

/// The file of `parquet`'s writer and the metadata `close` returned.
fn write_parquet(props: &WriterProperties, batches: &[RecordBatch]) -> (Vec<u8>, ParquetMetaData) {
    let mut out = Vec::new();
    let mut w =
        parquet::arrow::ArrowWriter::try_new(&mut out, batches[0].schema(), Some(props.clone()))
            .unwrap();
    for b in batches {
        w.write(b).unwrap();
    }
    let metadata = w.close().unwrap();
    (out, metadata)
}

/// The file of this crate's writer and the metadata `close` returned.
fn write_compat(props: &WriterProperties, batches: &[RecordBatch]) -> (Vec<u8>, ParquetMetaData) {
    let mut out = Vec::new();
    let mut w = ArrowWriter::try_new(&mut out, batches[0].schema(), Some(props.clone())).unwrap();
    for b in batches {
        w.write(b).unwrap();
    }
    let metadata = w.close().unwrap();
    (out, metadata)
}

/// The file of the native writer, with the properties converted for the
/// schema `parquet`'s converter derives.
fn write_native(props: &WriterProperties, batches: &[RecordBatch]) -> Vec<u8> {
    let schema = batches[0].schema();
    let descr = ArrowSchemaConverter::new()
        .with_coerce_types(props.coerce_types())
        .convert(&schema)
        .unwrap();
    let native = writer_properties_from_parquet(props, &descr).unwrap();
    let mut out = Vec::new();
    let mut w = par1_arrow::writer::ParquetWriter::try_new(&mut out, schema, Some(native)).unwrap();
    for b in batches {
        w.write(b).unwrap();
    }
    w.close().unwrap();
    out
}

#[test]
fn files_read_as_parquet_writes_them() {
    let schema = schema();
    let mut rng = Rng(0xa770_0123);
    let mut with_stats = 0;
    for case in 0..40 {
        let props = random_props(&mut rng);
        let batches: Vec<_> = (0..1 + rng.below(3))
            .map(|_| batch(&schema, 1 + rng.below(3_000), &mut rng))
            .collect();
        let what = format!("case {case}");

        let (theirs, their_returned) = write_parquet(&props, &batches);
        let (ours, returned) = write_compat(&props, &batches);
        assert!(ours == write_native(&props, &batches), "{what}: not native");
        assert_eq!(read(&ours), read(&theirs), "{what}: data");

        let (o, t) = (read_metadata(&ours), read_metadata(&theirs));
        assert_returned(&returned, &ours, &what);
        assert_eq!(as_read(&their_returned), t, "{what}: parquet's returned");
        // What only a writer knows, as `parquet`'s writer returns it.
        for (x, y) in returned
            .row_groups()
            .iter()
            .zip(their_returned.row_groups())
        {
            for (cx, cy) in x.columns().iter().zip(y.columns()) {
                assert_eq!(
                    cx.statistics(),
                    cy.statistics(),
                    "{what}: returned statistics"
                );
            }
        }
        assert_eq!(o.file_metadata(), t.file_metadata(), "{what}");
        assert_eq!(o.num_row_groups(), t.num_row_groups(), "{what}");
        for (i, (x, y)) in o.row_groups().iter().zip(t.row_groups()).enumerate() {
            assert_eq!(x.num_rows(), y.num_rows(), "{what}, row group {i}");
            assert_eq!(x.sorting_columns(), y.sorting_columns(), "{what}");
            for (j, (cx, cy)) in x.columns().iter().zip(y.columns()).enumerate() {
                let what = format!("{what}, row group {i}, column {j}");
                assert_eq!(cx.column_descr(), cy.column_descr(), "{what}");
                assert_eq!(cx.num_values(), cy.num_values(), "{what}");
                assert_eq!(cx.compression(), cy.compression(), "{what}");
                assert_eq!(cx.statistics(), cy.statistics(), "{what}: statistics");
                with_stats += usize::from(cx.statistics().is_some());
            }
        }
    }
    assert!(with_stats > 1000, "{with_stats} chunks with statistics");
}

#[test]
fn explicit_schema_and_options() {
    let schema = schema();
    let mut rng = Rng(7);
    let batches = [batch(&schema, 500, &mut rng)];
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(200))
        .build();
    let descr: SchemaDescriptor = ArrowSchemaConverter::new()
        .schema_root("custom")
        .convert(&schema)
        .unwrap();

    let options = ArrowWriterOptions::new()
        .with_properties(props.clone())
        .with_parquet_schema(descr.clone())
        .with_skip_arrow_metadata(true);
    let mut ours = Vec::new();
    let mut w = ArrowWriter::try_new_with_options(&mut ours, Arc::clone(&schema), options).unwrap();
    w.write(&batches[0]).unwrap();
    let returned = w.close().unwrap();

    let options = parquet::arrow::arrow_writer::ArrowWriterOptions::new()
        .with_properties(props)
        .with_parquet_schema(descr)
        .with_skip_arrow_metadata(true);
    let mut theirs = Vec::new();
    let mut w =
        parquet::arrow::ArrowWriter::try_new_with_options(&mut theirs, schema, options).unwrap();
    w.write(&batches[0]).unwrap();
    w.close().unwrap();

    let (o, t) = (read_metadata(&ours), read_metadata(&theirs));
    assert_eq!(o.file_metadata(), t.file_metadata());
    assert_eq!(o.file_metadata().schema_descr().name(), "custom");
    assert_eq!(o.num_row_groups(), 3);
    assert_returned(&returned, &ours, "returned");
    assert_eq!(read(&ours), read(&theirs));
}

#[test]
fn flushed_row_groups_and_finish_then_into_inner() {
    let schema = schema();
    let mut rng = Rng(11);
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(1_000))
        .set_bloom_filter_enabled(true)
        .set_bloom_filter_position(parquet::file::properties::BloomFilterPosition::End)
        .build();
    let mut w = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(props)).unwrap();
    assert!(w.flushed_row_groups().is_empty());

    w.write(&batch(&schema, 2_500, &mut rng)).unwrap();
    assert_eq!(w.flushed_row_groups().len(), 2);
    assert_eq!(w.in_progress_rows(), 500);
    assert!(w.in_progress_size() > 0 && w.memory_size() > 0);
    w.flush().unwrap();
    assert_eq!(w.in_progress_rows(), 0);
    let rows: Vec<i64> = w
        .flushed_row_groups()
        .iter()
        .map(|r| r.num_rows())
        .collect();
    assert_eq!(rows, [1_000, 1_000, 500]);
    // The bloom filters go at the end, so their locations are not known yet.
    assert!(
        w.flushed_row_groups()
            .iter()
            .flat_map(|r| r.columns())
            .all(|c| c.bloom_filter_offset().is_none())
    );

    w.write(&batch(&schema, 10, &mut rng)).unwrap();
    w.append_key_value_metadata(KeyValue::new("before".into(), "finish".to_string()));
    let metadata = w.finish().unwrap();
    assert_eq!(metadata.num_row_groups(), 4);
    assert_eq!(w.flushed_row_groups(), metadata.row_groups());
    assert!(
        metadata
            .row_groups()
            .iter()
            .flat_map(|r| r.columns())
            .any(|c| c.bloom_filter_offset().is_some())
    );
    assert_eq!(w.in_progress_rows(), 0);

    // Finished: writes fail, metadata is ignored, the sink is the file.
    let len = w.bytes_written();
    assert!(w.write(&batch(&schema, 1, &mut rng)).is_err());
    assert!(w.flush().is_err());
    assert!(w.finish().is_err());
    assert!(w.write_all(b"x").is_err());
    w.sync().unwrap();
    w.append_key_value_metadata(KeyValue::new("after".into(), "finish".to_string()));
    assert_eq!(w.bytes_written(), len);
    assert_eq!(w.inner().len(), len);
    let file = w.into_inner().unwrap();
    assert_eq!(file.len(), len);

    assert_returned(&metadata, &file, "finished");
    let read_back = read_metadata(&file);
    let kv = read_back.file_metadata().key_value_metadata().unwrap();
    assert_eq!(kv.last().unwrap().key, "before");
    assert_eq!(read(&file).num_rows(), 2_510);
}

#[test]
fn into_inner_of_an_open_writer_writes_the_footer() {
    let schema = schema();
    let mut w = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), None).unwrap();
    w.write(&batch(&schema, 100, &mut Rng(3))).unwrap();
    let file = w.into_inner().unwrap();
    assert_eq!(read(&file).num_rows(), 100);
}

/// A sink that fails every write once `limit` bytes were taken.
struct Failing {
    out: Vec<u8>,
    limit: usize,
}

impl Write for Failing {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if self.out.len() + buf.len() > self.limit {
            return Err(std::io::Error::other("injected failure"));
        }
        self.out.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn failed_state() {
    let schema = schema();
    let mut rng = Rng(5);
    let batches: Vec<_> = (0..8).map(|_| batch(&schema, 1_000, &mut rng)).collect();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(1_000))
        .build();

    // Where the third row group ends in a complete file.
    let (_, metadata) = write_compat(&props, &batches);
    let third = metadata.row_group(2);
    let limit = (third.file_offset().unwrap() + third.compressed_size()) as usize;

    let sink = Failing { out: vec![], limit };
    let mut w = ArrowWriter::try_new(sink, Arc::clone(&schema), Some(props)).unwrap();

    // An invalid batch leaves the writer open.
    let other = Schema::new(vec![Field::new("x", DataType::Int32, false)]);
    let bad = RecordBatch::try_new(
        Arc::new(other),
        vec![Arc::new(Int32Array::from(vec![1])) as ArrayRef],
    )
    .unwrap();
    assert!(w.write(&bad).is_err());

    let mut written = 0;
    let err = loop {
        match w.write(&batches[written]) {
            Ok(()) => written += 1,
            Err(e) => break e,
        }
    };
    assert!(
        matches!(err, ParquetError::External(_) | ParquetError::General(_)),
        "{err}"
    );
    // Short writes are gathered, so a failure can surface a batch later.
    assert!((3..=4).contains(&written), "{written} batches written");
    let flushed = w.flushed_row_groups().to_vec();
    assert!(
        (3..=written + 1).contains(&flushed.len()),
        "{}",
        flushed.len()
    );
    for (x, y) in flushed.iter().zip(metadata.row_groups()) {
        assert_eq!(x.num_rows(), y.num_rows());
        assert_eq!(x.file_offset(), y.file_offset());
        assert_eq!(x.compressed_size(), y.compressed_size());
    }

    assert!(w.write(&batches[0]).is_err());
    assert!(w.flush().is_err());
    assert!(w.write_all(b"x").is_err());
    assert!(w.sync().is_err());
    assert!(w.finish().is_err());
    assert_eq!(w.flushed_row_groups(), &flushed[..]);
    assert!(w.inner().out.len() <= limit);
    assert!(w.into_inner().is_err());
}

#[test]
fn unsupported_properties_are_rejected_before_writing() {
    let schema = schema();
    let props = WriterProperties::builder()
        .set_content_defined_chunking(Some(CdcOptions::default()))
        .build();
    let mut out = Vec::new();
    let err = ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props)).unwrap_err();
    assert!(matches!(err, ParquetError::NYI(_)), "{err}");
    assert!(out.is_empty());
}

/// Encryption settings, which par1 does not implement, are rejected by
/// every writer before it writes, rather than dropped.
#[test]
fn encryption_is_rejected() {
    use par1_compat::{ColumnEncoder, FileWriter};
    use parquet::encryption::encrypt::FileEncryptionProperties;

    let encryption = FileEncryptionProperties::builder(vec![0; 16])
        .build()
        .unwrap();
    let props = WriterProperties::builder()
        .with_file_encryption_properties(encryption)
        .build();
    let schema = schema();
    let nyi =
        |r: Result<(), ParquetError>| assert!(matches!(r, Err(ParquetError::NYI(_))), "{r:?}");
    let mut out = Vec::new();
    nyi(ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props.clone())).map(drop));
    assert!(out.is_empty());
    nyi(FileWriter::try_new(&mut out, Arc::clone(&schema), Some(props.clone())).map(drop));
    assert!(out.is_empty());
    let parquet = ArrowSchemaConverter::new().convert(&schema).unwrap();
    nyi(ColumnEncoder::try_new(schema.field(0), parquet.column(0), &props).map(drop));
}
