//! The parts of `ArrowWriter`'s API beyond writing batches, against
//! `parquet::arrow::ArrowWriter`: options, row group and size accessors,
//! key-value metadata, the sink, finishing, and batches whose schema has
//! other metadata than the writer's.

use crate::helpers;

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use par1_compat::{ArrowWriter, ArrowWriterOptions};
use parquet::arrow::ArrowSchemaConverter;
use parquet::arrow::arrow_writer::ArrowWriterOptions as OldOptions;
use parquet::basic::{Encoding, LogicalType, Repetition, Type as PhysicalType};
use parquet::file::metadata::{KeyValue, ParquetMetaData};
use parquet::file::properties::{BloomFilterPosition, WriterProperties};
use parquet::schema::types::{SchemaDescriptor, Type};

fn batch() -> RecordBatch {
    let ints: ArrayRef = Arc::new(Int64Array::from_iter(
        (0..5000).map(|i| (i % 7 != 0).then_some(i % 100)),
    ));

    let strings: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..5000).map(|i| format!("v{}", i % 300)),
    ));

    RecordBatch::try_from_iter([("i", ints), ("s", strings)]).unwrap()
}

fn props() -> WriterProperties {
    WriterProperties::builder()
        .set_max_row_group_row_count(Some(3000))
        .build()
}

/// `batches` written by both writers with the same options, made by
/// `options` for either.
fn write_both(
    batches: &[RecordBatch],
    new_options: ArrowWriterOptions,
    old_options: OldOptions,
) -> (Bytes, Bytes) {
    let schema = batches[0].schema();
    let mut new = Vec::new();
    let mut writer =
        ArrowWriter::try_new_with_options(&mut new, Arc::clone(&schema), new_options).unwrap();
    let mut old = Vec::new();
    let mut reference =
        parquet::arrow::ArrowWriter::try_new_with_options(&mut old, schema, old_options).unwrap();

    for b in batches {
        writer.write(b).unwrap();
        reference.write(b).unwrap();
    }

    writer.close().unwrap();
    reference.close().unwrap();
    (Bytes::from(new), Bytes::from(old))
}

/// The schema, key-value metadata and data of `file`.
fn summary(file: &Bytes) -> (Arc<ParquetMetaData>, RecordBatch) {
    let (data, metadata) = helpers::read(file);
    (metadata, data)
}

fn assert_alike(new: &Bytes, old: &Bytes) {
    let (mn, dn) = summary(new);
    let (mo, d_old) = summary(old);
    let (fnew, fo) = (mn.file_metadata(), mo.file_metadata());
    assert_eq!(
        fnew.schema_descr().root_schema(),
        fo.schema_descr().root_schema()
    );
    assert_eq!(fnew.key_value_metadata(), fo.key_value_metadata());
    assert_eq!(dn, d_old);
    let rows = |m: &ParquetMetaData| {
        m.row_groups()
            .iter()
            .map(|r| r.num_rows())
            .collect::<Vec<_>>()
    };

    assert_eq!(rows(&mn), rows(&mo));
}

#[test]
fn options_match_the_reference() {
    let batch = batch();
    let batches = [batch.clone()];
    let (new, old) = write_both(
        &batches,
        ArrowWriterOptions::new().with_properties(props()),
        OldOptions::new().with_properties(props()),
    );

    assert_alike(&new, &old);
    let (new, old) = write_both(
        &batches,
        ArrowWriterOptions::new()
            .with_properties(props())
            .with_skip_arrow_metadata(true),
        OldOptions::new()
            .with_properties(props())
            .with_skip_arrow_metadata(true),
    );

    assert_alike(&new, &old);
    assert!(
        helpers::read(&new)
            .1
            .file_metadata()
            .key_value_metadata()
            .is_none()
    );
    let (new, old) = write_both(
        &batches,
        ArrowWriterOptions::new().with_schema_root("root".to_string()),
        OldOptions::new().with_schema_root("root".to_string()),
    );

    assert_alike(&new, &old);
    assert_eq!(
        helpers::read(&new)
            .1
            .file_metadata()
            .schema_descr()
            .root_schema()
            .name(),
        "root"
    );

    // A Parquet schema of other names and repetitions than the converter's
    let converted = ArrowSchemaConverter::new()
        .convert(&batch.schema())
        .unwrap();

    let fields: Vec<_> = converted
        .root_schema()
        .get_fields()
        .iter()
        .map(|f| {
            let renamed =
                Type::primitive_type_builder(&format!("x_{}", f.name()), f.get_physical_type())
                    .with_repetition(f.get_basic_info().repetition())
                    .with_logical_type(f.get_basic_info().logical_type_ref().cloned())
                    .build()
                    .unwrap();

            Arc::new(renamed)
        })
        .collect();

    let root = Type::group_type_builder("custom")
        .with_fields(fields)
        .build()
        .unwrap();

    let custom = SchemaDescriptor::new(Arc::new(root));
    let (new, old) = write_both(
        &batches,
        // The embedded Arrow schema would not match the names
        ArrowWriterOptions::new()
            .with_parquet_schema(custom.clone())
            .with_skip_arrow_metadata(true),
        OldOptions::new()
            .with_parquet_schema(custom)
            .with_skip_arrow_metadata(true),
    );

    assert_alike(&new, &old);
}

#[test]
fn accessors_follow_the_reference() {
    let batch = batch();
    let schema = batch.schema();
    let mut new = ArrowWriter::try_new(Vec::new(), Arc::clone(&schema), Some(props())).unwrap();
    let mut old = parquet::arrow::ArrowWriter::try_new(Vec::new(), schema, Some(props())).unwrap();
    assert_eq!((new.in_progress_rows(), new.in_progress_size()), (0, 0));
    assert_eq!(new.bytes_written(), old.bytes_written());

    for slice in [
        batch.slice(0, 1000),
        batch.slice(1000, 1500),
        batch.slice(2500, 2500),
    ] {
        new.write(&slice).unwrap();
        old.write(&slice).unwrap();
        assert_eq!(new.in_progress_rows(), old.in_progress_rows());
        assert_eq!(
            new.flushed_row_groups().len(),
            old.flushed_row_groups().len()
        );
        assert_eq!(new.in_progress_size() > 0, old.in_progress_size() > 0);
        assert!(new.memory_size() >= new.in_progress_size());
        assert!(new.bytes_written() >= new.inner().len());
    }

    let rows = |r: &[parquet::file::metadata::RowGroupMetaData]| {
        r.iter().map(|r| r.num_rows()).collect::<Vec<_>>()
    };

    assert_eq!(
        rows(new.flushed_row_groups()),
        rows(old.flushed_row_groups())
    );
    new.flush().unwrap();
    old.flush().unwrap();
    assert_eq!((new.in_progress_rows(), new.in_progress_size()), (0, 0));
    assert_eq!(
        rows(new.flushed_row_groups()),
        rows(old.flushed_row_groups())
    );

    // The sink holds every written byte once synced
    new.sync().unwrap();
    assert_eq!(new.bytes_written(), new.inner().len());

    let kv = KeyValue::new("added".to_string(), "after the rows".to_string());
    new.append_key_value_metadata(kv.clone());
    old.append_key_value_metadata(kv);
    let written = new.bytes_written();
    new.inner_mut().reserve(1);
    let metadata = new.finish().unwrap();
    assert!(new.bytes_written() > written);
    assert!(new.write(&batch).is_err(), "write after finish");
    assert!(new.finish().is_err(), "second finish");
    let file = Bytes::from(new.into_inner().unwrap());
    assert_eq!(metadata.file_metadata().num_rows(), 5000);
    let old = Bytes::from(old.into_inner().unwrap());
    let (mn, mo) = (helpers::read(&file).1, helpers::read(&old).1);
    assert_eq!(
        mn.file_metadata().key_value_metadata(),
        mo.file_metadata().key_value_metadata()
    );
    assert_eq!(helpers::read(&file).0, helpers::read(&old).0);
}

#[test]
fn into_inner_writes_the_footer() {
    let batch = batch();
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    let written = writer.bytes_written();
    let file = Bytes::from(writer.into_inner().unwrap());
    assert!(file.len() > written);
    assert_eq!(helpers::read(&file).0, batch);
}

#[test]
fn bytes_between_row_groups_are_skipped() {
    let batch = batch();
    let mut writer = ArrowWriter::try_new(Vec::new(), batch.schema(), None).unwrap();
    writer.write(&batch.slice(0, 2000)).unwrap();
    writer.flush().unwrap();
    writer.write_all(b"custom index").unwrap();
    writer.write(&batch.slice(2000, 3000)).unwrap();

    // Buffered rows are not yet in the file, so this is still between row groups
    writer.write_all(b"more").unwrap();
    let start = writer.bytes_written();
    let file = Bytes::from(writer.into_inner().unwrap());
    assert_eq!(helpers::read(&file).0, batch);
    let metadata = helpers::read(&file).1;
    assert_eq!(metadata.num_row_groups(), 2);
    assert!(metadata.row_group(1).file_offset().unwrap() as usize >= start);
    assert!(file.windows(12).any(|w| w == b"custom index"));
}

/// Batches whose schema has other metadata, field metadata or field names
/// than the writer's are written as the writer's, as the reference does.
#[test]
fn batch_schema_metadata_is_ignored() {
    let batch = batch();
    let fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let metadata = HashMap::from([("k".to_string(), format!("field {i}"))]);
            f.as_ref()
                .clone()
                .with_name(format!("other_{i}"))
                .with_metadata(metadata)
        })
        .collect();

    let metadata = HashMap::from([("batch".to_string(), "metadata".to_string())]);
    let other = Arc::new(Schema::new_with_metadata(fields, metadata));
    let renamed = RecordBatch::try_new(other, batch.columns().to_vec()).unwrap();
    let schema = batch.schema();
    let new = helpers::write_new(&schema, std::slice::from_ref(&renamed), None);
    let old = helpers::write_old(&schema, std::slice::from_ref(&renamed), None);
    assert_eq!(new, helpers::write_new(&schema, &[batch], None));
    assert_alike(&new, &old);
}

fn numbered(n: usize) -> RecordBatch {
    let a: ArrayRef = Arc::new(Int64Array::from_iter_values(0..n as i64));
    let s: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..n).map(|i| format!("v{i}")),
    ));
    RecordBatch::try_from_iter([("a", a), ("s", s)]).unwrap()
}

/// Properties under which both writers write the same bytes.
fn same_bytes_props() -> WriterProperties {
    WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_data_page_row_count_limit(usize::MAX)
        .set_data_page_size_limit(usize::MAX)
        .set_bloom_filter_enabled(true)
        .set_max_row_group_row_count(Some(700))
        .build()
}

#[test]
fn bytes_written_follows_the_reference() {
    for position in [BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End] {
        let props = same_bytes_props()
            .into_builder()
            .set_bloom_filter_position(position)
            .build();

        let b = numbered(3000);
        let mut new = ArrowWriter::try_new(Vec::new(), b.schema(), Some(props.clone())).unwrap();
        let mut old =
            parquet::arrow::ArrowWriter::try_new(Vec::new(), b.schema(), Some(props)).unwrap();
        let mut log = vec![];
        let mut step = |what: &str,
                        new: &mut ArrowWriter<Vec<u8>>,
                        old: &mut parquet::arrow::ArrowWriter<Vec<u8>>| {
            log.push((
                what.to_string(),
                (
                    new.bytes_written(),
                    new.in_progress_rows(),
                    new.flushed_row_groups().len(),
                ),
                (
                    old.bytes_written(),
                    old.in_progress_rows(),
                    old.flushed_row_groups().len(),
                ),
            ));
        };

        step("new", &mut new, &mut old);

        for (i, len) in [100usize, 650, 1, 949, 300].into_iter().enumerate() {
            let at: usize = [100usize, 650, 1, 949, 300][..i].iter().sum();
            new.write(&b.slice(at, len)).unwrap();
            old.write(&b.slice(at, len)).unwrap();
            step(&format!("write {len}"), &mut new, &mut old);
        }

        new.write_all(b"between").unwrap();
        old.write_all(b"between").unwrap();
        step("write_all", &mut new, &mut old);
        new.flush().unwrap();
        old.flush().unwrap();
        step("flush", &mut new, &mut old);
        new.write_all(b"after flush").unwrap();
        old.write_all(b"after flush").unwrap();
        step("write_all 2", &mut new, &mut old);
        new.write(&b.slice(2000, 1000)).unwrap();
        old.write(&b.slice(2000, 1000)).unwrap();
        step("write 1000", &mut new, &mut old);
        let mn = new.finish().unwrap();
        let mo = old.finish().unwrap();
        step("finish", &mut new, &mut old);
        let fnew = new.into_inner().unwrap();
        let fold = old.inner().clone();
        let mut errs = vec![];
        for (what, n, o) in &log {
            // `parquet`'s finish hands its row group metadata to the footer
            if what == "finish" && (n.0, n.1) == (o.0, o.1) {
                continue;
            }

            if n != o {
                errs.push(format!("{position:?} {what}: new {n:?} reference {o:?}"));
            }
        }

        if fnew != fold {
            errs.push(format!(
                "{position:?}: files differ ({} vs {} bytes)",
                fnew.len(),
                fold.len()
            ));
        }

        let _ = (mn, mo);
        assert!(errs.is_empty(), "{}", errs.join("\n"));
    }
}

fn leaf(name: &str, p: PhysicalType, r: Repetition) -> parquet::schema::types::TypePtr {
    Arc::new(
        Type::primitive_type_builder(name, p)
            .with_repetition(r)
            .build()
            .unwrap(),
    )
}

fn root(fields: Vec<parquet::schema::types::TypePtr>) -> SchemaDescriptor {
    SchemaDescriptor::new(Arc::new(
        Type::group_type_builder("schema")
            .with_fields(fields)
            .build()
            .unwrap(),
    ))
}

/// Parquet schemas that do not match the Arrow schema, which `parquet`'s
/// writer refuses, panics on, or writes unreadable files for: this writer
/// refuses them, or writes a file that reads back as the reference's, or as
/// the input where the reference writes no readable file.
#[test]
#[expect(non_upper_case_globals, reason = "repetitions named as in Parquet")]
fn mismatched_parquet_schema() {
    use PhysicalType::*;
    const Required: Repetition = Repetition::REQUIRED;
    const Optional: Repetition = Repetition::OPTIONAL;
    const Repeated: Repetition = Repetition::REPEATED;
    let ints: ArrayRef = Arc::new(Int32Array::from(vec![Some(1), None, Some(3)]));
    let req_ints: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
    let dec: ArrayRef = Arc::new(
        Decimal128Array::from(vec![12345678901i128, -2, 3])
            .with_precision_and_scale(12, 2)
            .unwrap(),
    );

    let ts: ArrayRef = Arc::new(TimestampMillisecondArray::from(vec![1000, 2000, 3000]));
    let list: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(vec![
        Some(vec![Some(1), Some(2)]),
        None,
        Some(vec![]),
    ]));

    let flba = |len: i32, name: &str| {
        Arc::new(
            Type::primitive_type_builder(name, FIXED_LEN_BYTE_ARRAY)
                .with_length(len)
                .with_logical_type(Some(LogicalType::Decimal(parquet::basic::DecimalType {
                    scale: 2,
                    precision: 12,
                })))
                .with_precision(12)
                .with_scale(2)
                .with_repetition(Required)
                .build()
                .unwrap(),
        )
    };

    let ts_micros = Arc::new(
        Type::primitive_type_builder("c", INT64)
            .with_logical_type(Some(LogicalType::Timestamp(
                parquet::basic::TimestampType {
                    is_adjusted_to_u_t_c: false,
                    unit: parquet::basic::TimeUnit::MICROS,
                },
            )))
            .with_repetition(Required)
            .build()
            .unwrap(),
    );

    let cases: Vec<(&str, ArrayRef, bool, SchemaDescriptor)> = vec![
        (
            "int32 as INT64",
            Arc::clone(&ints),
            true,
            root(vec![leaf("c", INT64, Optional)]),
        ),
        (
            "int32 as DOUBLE",
            Arc::clone(&ints),
            true,
            root(vec![leaf("c", DOUBLE, Optional)]),
        ),
        (
            "int32 as BYTE_ARRAY",
            Arc::clone(&ints),
            true,
            root(vec![leaf("c", BYTE_ARRAY, Optional)]),
        ),
        (
            "int32 as BOOLEAN",
            Arc::clone(&ints),
            true,
            root(vec![leaf("c", BOOLEAN, Optional)]),
        ),
        (
            "nullable as REQUIRED",
            Arc::clone(&ints),
            true,
            root(vec![leaf("c", INT32, Required)]),
        ),
        (
            "required as OPTIONAL",
            Arc::clone(&req_ints),
            false,
            root(vec![leaf("c", INT32, Optional)]),
        ),
        (
            "required as REPEATED",
            Arc::clone(&req_ints),
            false,
            root(vec![leaf("c", INT32, Repeated)]),
        ),
        (
            "decimal(12) as FLBA(7)",
            Arc::clone(&dec),
            false,
            root(vec![flba(7, "c")]),
        ),
        (
            "decimal(12) as FLBA(16)",
            Arc::clone(&dec),
            false,
            root(vec![flba(16, "c")]),
        ),
        (
            "decimal(12) as FLBA(6)",
            Arc::clone(&dec),
            false,
            root(vec![flba(6, "c")]),
        ),
        (
            "ts ms as TIMESTAMP(MICROS)",
            Arc::clone(&ts),
            false,
            root(vec![ts_micros]),
        ),
        (
            "list as flat",
            Arc::clone(&list),
            true,
            root(vec![leaf("c", INT32, Optional)]),
        ),
        (
            "flat as list",
            Arc::clone(&ints),
            true,
            root(vec![Arc::new(
                Type::group_type_builder("c")
                    .with_repetition(Optional)
                    .with_logical_type(Some(LogicalType::List))
                    .with_fields(vec![Arc::new(
                        Type::group_type_builder("list")
                            .with_repetition(Repeated)
                            .with_fields(vec![leaf("element", INT32, Optional)])
                            .build()
                            .unwrap(),
                    )])
                    .build()
                    .unwrap(),
            )]),
        ),
        (
            "extra column",
            Arc::clone(&ints),
            true,
            root(vec![leaf("c", INT32, Optional), leaf("d", INT32, Optional)]),
        ),
        ("missing column", Arc::clone(&ints), true, root(vec![])),
    ];
    let mut report = vec![];
    let mut wrong = vec![];
    for (name, array, nullable, descr) in cases {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            array.data_type().clone(),
            nullable,
        )]));

        let b = RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap();
        let new = (|| -> parquet::errors::Result<Vec<u8>> {
            let opts = ArrowWriterOptions::new()
                .with_parquet_schema(descr.clone())
                .with_skip_arrow_metadata(true);

            let mut w = ArrowWriter::try_new_with_options(Vec::new(), Arc::clone(&schema), opts)?;
            w.write(&b)?;
            w.into_inner()
        })();

        let old = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            (|| -> parquet::errors::Result<Vec<u8>> {
                let opts = parquet::arrow::arrow_writer::ArrowWriterOptions::new()
                    .with_parquet_schema(descr.clone())
                    .with_skip_arrow_metadata(true);

                let mut w = parquet::arrow::ArrowWriter::try_new_with_options(
                    Vec::new(),
                    Arc::clone(&schema),
                    opts,
                )?;
                w.write(&b)?;
                w.into_inner()
            })()
        }));

        let describe = |r: &parquet::errors::Result<Vec<u8>>| match r {
            Err(e) => format!("error: {e}"),
            Ok(f) => {
                let f = Bytes::from(f.clone());

                match parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(f)
                    .and_then(|b| b.build())
                {
                    Err(e) => format!("file, unreadable: {e}"),
                    Ok(r) => {
                        let batches: Result<Vec<_>, _> = r.collect();

                        match batches {
                            Err(e) => format!("file, read error: {e}"),
                            Ok(bs) => format!(
                                "file, reads back {:?}",
                                bs.iter()
                                    .map(|b| format!("{:?}", b.column(0)).replace('\n', " "))
                                    .collect::<Vec<_>>()
                            ),
                        }
                    }
                }
            }
        };

        let o = match &old {
            Ok(r) => describe(r),
            Err(_) => "panic".to_string(),
        };

        report.push(format!("{name}:\n  new: {}\n  old: {o}", describe(&new)));

        if let Ok(file) = &new {
            let got = helpers::read(&Bytes::from(file.clone())).0;

            // As the reference's file, if it writes a readable one, else as the input
            let reference = match &old {
                Ok(Ok(f)) => std::panic::catch_unwind(|| helpers::read(&Bytes::from(f.clone())).0)
                    .ok()
                    .map(|r| Arc::clone(r.column(0))),
                _ => None,
            };

            let want = reference.unwrap_or_else(|| Arc::clone(b.column(0)));

            if got.column(0) != &want {
                wrong.push(format!(
                    "{name}: the file reads back as {:?}",
                    got.column(0)
                ));
            }
        }
    }

    eprintln!("{}", report.join("\n"));
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
