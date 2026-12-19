//! Opening files: the footer decoder over sources and hostile tails, the
//! Arrow schema against arrow-rs, projection resolution against arrow-rs's
//! `ProjectionMask`, and the page index.

use std::collections::HashMap;
use std::io::Write;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow_array::builder::{Int32Builder, Int64Builder, ListBuilder, MapBuilder, StringBuilder};
use arrow_array::types::Int32Type;
use arrow_array::{
    ArrayRef, DictionaryArray, Int32Array, Int64Array, LargeStringArray, RecordBatch, StringArray,
    StructArray, TimestampMicrosecondArray,
};
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef, TimeUnit};
use bytes::Bytes;
use par1_arrow::reader::*;
use par1_format::metadata::{DecodedFooter, FileMetadata, FileProperties, RowGroupMetadata};
use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor, SchemaType};
use par1_format::types::{PhysicalType, Repetition};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowReaderMetadata, ArrowReaderOptions};
use parquet::file::metadata::PageIndexPolicy as TheirPageIndexPolicy;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// A source that counts its reads and records a read past its end.
struct Counting<R> {
    inner: R,
    reads: AtomicUsize,
    past_end: AtomicBool,
}

impl<R: ReadAt> Counting<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            reads: AtomicUsize::new(0),
            past_end: AtomicBool::new(false),
        }
    }

    fn check(&self, range: &Range<u64>) {
        if self.inner.size().is_ok_and(|size| range.end > size) {
            self.past_end.store(true, Ordering::Relaxed);
        }
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }
}

impl<R: ReadAt> ReadAt for Counting<R> {
    fn size(&self) -> std::io::Result<u64> {
        self.inner.size()
    }

    fn read_at(&self, range: Range<u64>) -> std::io::Result<Bytes> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.check(&range);
        self.inner.read_at(range)
    }

    fn read_ranges(&self, ranges: &[Range<u64>]) -> std::io::Result<Vec<Bytes>> {
        self.reads.fetch_add(ranges.len(), Ordering::Relaxed);
        ranges.iter().for_each(|r| self.check(r));
        self.inner.read_ranges(ranges)
    }

    fn hints(&self) -> IoHints {
        self.inner.hints()
    }
}

/// A temporary file, removed on drop.
struct TempFile(PathBuf);

impl TempFile {
    fn new(data: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "par1-reader-metadata-{}-{}.parquet",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::File::create(&path)
            .unwrap()
            .write_all(data)
            .unwrap();
        Self(path)
    }

    fn open(&self) -> std::fs::File {
        std::fs::File::open(&self.0).unwrap()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A batch of flat and nested columns, with Arrow types that only the
/// embedded schema gives (`LargeUtf8`, a dictionary, a timezone).
fn wide_batch(rows: usize) -> RecordBatch {
    let ids: Int64Array = (0..rows as i64).collect();
    let names: StringArray = (0..rows)
        .map(|i| (i % 3 != 0).then(|| format!("name{i}")))
        .collect();
    let large: LargeStringArray = (0..rows).map(|i| Some(format!("l{i}"))).collect();
    let ts = TimestampMicrosecondArray::from_iter_values((0..rows as i64).map(|i| i * 1000))
        .with_timezone("UTC");
    let dict: DictionaryArray<Int32Type> = (0..rows).map(|i| ["x", "y", "z"][i % 3]).collect();
    let mut list = ListBuilder::new(Int32Builder::new());
    for i in 0..rows {
        for j in 0..i % 4 {
            list.values().append_value(j as i32);
        }
        list.append(i % 5 != 0);
    }
    let list = list.finish();
    let inner_list = {
        let mut b = ListBuilder::new(StringBuilder::new());
        for i in 0..rows {
            b.values().append_value(format!("e{i}"));
            b.append(true);
        }
        b.finish()
    };
    let st = StructArray::from(vec![
        (
            Arc::new(Field::new("a", DataType::Int32, true)),
            Arc::new(Int32Array::from_iter_values(0..rows as i32)) as ArrayRef,
        ),
        (
            Arc::new(Field::new(
                "b",
                DataType::List(Arc::new(Field::new_list_field(DataType::Utf8, true))),
                true,
            )),
            Arc::new(inner_list) as ArrayRef,
        ),
    ]);
    let mut map = MapBuilder::new(None, StringBuilder::new(), Int64Builder::new());
    for i in 0..rows {
        map.keys().append_value(format!("k{i}"));
        map.values().append_value(i as i64);
        map.append(true).unwrap();
    }
    let map = map.finish();
    let columns: Vec<ArrayRef> = vec![
        Arc::new(ids),
        Arc::new(names),
        Arc::new(large),
        Arc::new(ts),
        Arc::new(dict),
        Arc::new(list),
        Arc::new(st),
        Arc::new(map),
    ];
    let fields: Vec<Field> = ["id", "name", "large", "ts", "dict", "list", "st", "map"]
        .iter()
        .zip(&columns)
        .map(|(name, c)| Field::new(*name, c.data_type().clone(), *name != "id"))
        .collect();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
}

/// `batch` written by arrow-rs, `row_group_rows` rows per row group.
fn arrow_rs_file(
    batch: &RecordBatch,
    row_group_rows: usize,
    props: Option<WriterProperties>,
) -> Bytes {
    let props = props.unwrap_or_else(|| {
        WriterProperties::builder()
            .set_max_row_group_row_count(Some(row_group_rows))
            .build()
    });
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

/// `batch` written by the par1 writer.
fn par1_file(batch: &RecordBatch) -> Bytes {
    let mut out = Vec::new();
    let mut writer = par1_arrow::writer::ParquetWriter::try_new(&mut out, batch.schema()).unwrap();
    writer.write(batch).unwrap();
    writer.finish().unwrap();
    Bytes::from(out)
}

/// The length of the footer and its 8-byte tail.
fn footer_len(file: &[u8]) -> u64 {
    let len = &file[file.len() - 8..file.len() - 4];
    u64::from(u32::from_le_bytes(len.try_into().unwrap())) + 8
}

fn config(hint: Option<u64>) -> OpenOptions {
    let mut config = OpenOptions::default();
    if let Some(hint) = hint {
        config = config.with_footer_size_hint(hint);
    }
    config
}

fn theirs(file: &Bytes, options: ArrowReaderOptions) -> SchemaRef {
    Arc::clone(ArrowReaderMetadata::load(file, options).unwrap().schema())
}

#[test]
fn opens_arrow_rs_and_par1_files_like_arrow_rs() {
    let batch = wide_batch(40);
    let files = [
        ("arrow-rs", arrow_rs_file(&batch, 16, None)),
        ("par1", par1_file(&batch)),
    ];
    for (writer, file) in files {
        let expected = theirs(&file, ArrowReaderOptions::new());
        assert_eq!(expected.fields(), batch.schema().fields(), "{writer}");
        let footer = footer_len(&file);
        let temp = TempFile::new(&file);
        // A hint below the footer, of the footer, and of the whole file.
        for (hint, reads) in [
            (Some(8), 2),
            (Some(footer - 1), 2),
            (Some(footer), 1),
            (None, 1),
        ] {
            let bytes = Counting::new(file.clone());
            let ours = ParquetFile::open(&bytes, config(hint)).unwrap();
            assert_eq!(ours.arrow_schema(), &expected, "{writer} {hint:?}");
            assert_eq!(bytes.reads(), reads, "{writer}, Bytes, hint {hint:?}");

            let source = Counting::new(temp.open());
            let ours = ParquetFile::open(&source, config(hint)).unwrap();
            assert_eq!(ours.arrow_schema(), &expected, "{writer} {hint:?}");
            assert_eq!(source.reads(), reads, "{writer}, File, hint {hint:?}");
            assert!(!source.past_end.load(Ordering::Relaxed));
        }
        let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        assert_eq!(meta.footer().num_rows(), 40);
        assert_eq!(meta.parquet_schema().num_columns(), 10);
        assert!(meta.page_index().is_none());
        assert!(
            meta.memory_size() > footer as usize,
            "{}",
            meta.memory_size()
        );

        // Without the embedded schema: arrow-rs then drops the key-value
        // metadata too, so only the fields compare.
        let no_hints = OpenOptions::new()
            .with_schema(SchemaOptions::new().with_use_embedded_arrow_schema(false));
        let ours = ParquetFile::open(&file, no_hints).unwrap();
        let expected = theirs(
            &file,
            ArrowReaderOptions::new().with_skip_arrow_metadata(true),
        );
        assert_eq!(ours.arrow_schema().fields(), expected.fields(), "{writer}");
        assert_eq!(ours.arrow_schema().field(2).data_type(), &DataType::Utf8);
        assert!(!ours.arrow_schema().metadata().contains_key("ARROW:schema"));

        // A requested schema.
        let mut fields: Vec<Field> = meta
            .arrow_schema()
            .fields()
            .iter()
            .map(|f| f.as_ref().clone())
            .collect();
        fields[1] = Field::new("name", DataType::Utf8View, true);
        fields[2] = Field::new("large", DataType::Utf8, true);
        fields[4] = Field::new("dict", DataType::Utf8, true);
        let requested = Arc::new(Schema::new(fields));
        let ours = meta.with_requested_schema(Arc::clone(&requested)).unwrap();
        let expected = theirs(
            &file,
            ArrowReaderOptions::new().with_schema(Arc::clone(&requested)),
        );
        assert_eq!(ours.arrow_schema(), &expected, "{writer}");
        assert_eq!(ours.arrow_schema().as_ref(), requested.as_ref());
        assert!(Arc::ptr_eq(
            &ours.footer().materialize().unwrap(),
            &meta.footer().materialize().unwrap()
        ));
    }
}

#[test]
fn a_requested_schema_reads_some_columns() {
    let batch = wide_batch(10);
    let file = arrow_rs_file(&batch, 100, None);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let requested = Schema::new(vec![
        Field::new("name", DataType::LargeUtf8, true),
        Field::new("id", DataType::Int64, true),
    ]);
    let ours = meta
        .with_requested_schema(Arc::new(requested.clone()))
        .unwrap();
    assert_eq!(ours.arrow_schema().as_ref(), &requested);
    let mapping = ours.leaf_mapping();
    // A name is one of the Arrow schema: `ts`, left out, has none; its
    // path still finds it.
    assert_eq!(mapping.leaf_for_name("ts"), None);
    assert_eq!(mapping.leaf_for_path(&["ts"]), Some(3));
    assert_eq!(mapping.leaf_for_name("name"), Some(1));
    assert!(mapping.arrow_field_for_leaf(3).is_none());
    assert_eq!(
        mapping.arrow_field_for_leaf(1).unwrap().data_type(),
        &DataType::LargeUtf8
    );
    assert_eq!(mapping.resolve_columns(&Columns::All).unwrap(), vec![0, 1]);
    let e = mapping
        .resolve_columns(&Columns::names(["ts"]))
        .unwrap_err();
    assert!(e.to_string().contains("\"ts\""), "{e}");
    let e = mapping
        .resolve_columns(&Columns::paths([["ts"]]))
        .unwrap_err();
    assert!(e.to_string().contains("ts"), "{e}");

    let e = meta
        .with_requested_schema(Arc::new(Schema::new(vec![Field::new(
            "missing",
            DataType::Int64,
            true,
        )])))
        .unwrap_err();
    assert!(e.to_string().contains("missing"), "{e}");

    // By position.
    let options = OpenOptions::new()
        .with_schema(SchemaOptions::new().with_field_matching(FieldMatching::Position));
    let meta = ParquetFile::open(&file, options).unwrap();
    let renamed = Schema::new(vec![Field::new("first", DataType::Int64, false)]);
    let ours = meta
        .with_requested_schema(Arc::new(renamed.clone()))
        .unwrap();
    assert_eq!(ours.arrow_schema().as_ref(), &renamed);
    // Every lookup by name uses the new name, the Parquet name selects
    // nothing; paths are Parquet paths.
    let mapping = ours.leaf_mapping();
    assert_eq!(mapping.leaf_for_name("first"), Some(0));
    assert_eq!(mapping.leaf_for_name("id"), None);
    assert_eq!(mapping.leaf_for_path(&["id"]), Some(0));
    assert_eq!(
        mapping.resolve_columns(&Columns::names(["first"])).unwrap(),
        [0]
    );
    assert!(mapping.resolve_columns(&Columns::names(["id"])).is_err());
    assert_eq!(
        mapping.resolve_columns(&Columns::paths([["id"]])).unwrap(),
        [0]
    );
    assert_eq!(converter_leaf(&ours, "first"), Some(0));
    assert_eq!(converter_leaf(&ours, "id"), None);
}

/// The leaf of `StatisticsConverter::for_name(meta, name)`, which is not
/// built beyond its lookup.
fn converter_leaf(meta: &ParquetFile, name: &str) -> Option<usize> {
    StatisticsConverter::for_name(meta, name)
        .ok()
        .map(|c| c.leaf_index())
}

#[test]
fn schema_options_map_to_the_arrow_types() {
    let leaf = PrimitiveType::builder("t", PhysicalType::INT96)
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap();
    let bin = PrimitiveType::builder("b", PhysicalType::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap();
    let root = GroupType::builder("schema")
        .with_fields(vec![
            SchemaType::Primitive(Arc::new(leaf)),
            SchemaType::Primitive(Arc::new(bin)),
        ])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));
    let props = FileProperties::new(1, 0, None, None, None);
    let parquet = Arc::new(DecodedFooter::new(
        props,
        schema,
        Arc::from(Vec::<RowGroupMetadata>::new()),
    ));

    let types = |options: SchemaOptions| {
        let meta =
            ParquetFile::from_metadata(FileMetadata::from(Arc::clone(&parquet)), 1000, options)
                .unwrap();
        let schema = meta.arrow_schema();
        (
            schema.field(0).data_type().clone(),
            schema.field(1).data_type().clone(),
        )
    };
    assert_eq!(
        types(SchemaOptions::default()),
        (
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            DataType::Binary
        )
    );
    let options = SchemaOptions::new()
        .with_int96_time_unit(TimeUnit::Millisecond)
        .with_binary_as_string(true);
    assert_eq!(
        types(options),
        (
            DataType::Timestamp(TimeUnit::Millisecond, None),
            DataType::Utf8
        )
    );
    let options = SchemaOptions::new()
        .with_int96_timezone("UTC")
        .with_force_view_types(true);
    assert_eq!(
        types(options),
        (
            DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
            DataType::BinaryView
        )
    );
}

#[test]
fn explicit_int96_time_unit_overrides_embedded_arrow_schema_including_nanosecond() {
    use arrow_array::cast::AsArray;
    use arrow_array::types::{
        TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
        TimestampSecondType,
    };
    use arrow_schema::{Field, Fields, Schema};
    use parquet::arrow::ARROW_SCHEMA_META_KEY;
    use parquet::data_type::{Int96, Int96Type};
    use parquet::file::metadata::KeyValue;
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;

    // 2025-01-01T12:00:00Z: 20_089 days since Unix epoch (Julian day 2_460_677), 12h = 43_200e9 ns.
    let epoch_secs: i64 = 1_735_732_800;
    let julian_day: u32 = 2_440_588 + 20_089;
    let nanos_of_day: u64 = 12 * 3_600 * 1_000_000_000;
    let mut int96_val = Int96::new();
    int96_val.set_data(nanos_of_day as u32, (nanos_of_day >> 32) as u32, julian_day);

    // Embedded ARROW:schema declares Timestamp(Microsecond, Some("UTC")) on flat, struct, and list INT96 leaves.
    let hint_ts = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
    let embedded_arrow_schema = Schema::new(vec![
        Field::new("ts", hint_ts.clone(), true),
        Field::new(
            "st",
            DataType::Struct(Fields::from(vec![Field::new("t", hint_ts.clone(), true)])),
            true,
        ),
        Field::new(
            "xs",
            DataType::List(Arc::new(Field::new("element", hint_ts.clone(), true))),
            true,
        ),
    ]);
    let mut ipc_writer =
        arrow_ipc::writer::StreamWriter::try_new(Vec::new(), &embedded_arrow_schema).unwrap();
    ipc_writer.finish().unwrap();
    let ipc_bytes = ipc_writer.into_inner().unwrap();
    let encoded_arrow_schema = base64_encode_std(&ipc_bytes);

    let parquet_schema = Arc::new(
        parse_message_type(
            "message root {
                OPTIONAL INT96 ts;
                OPTIONAL GROUP st { OPTIONAL INT96 t; }
                OPTIONAL GROUP xs (LIST) {
                    REPEATED GROUP list {
                        OPTIONAL INT96 element;
                    }
                }
            }",
        )
        .unwrap(),
    );
    let props = Arc::new(
        WriterProperties::builder()
            .set_key_value_metadata(Some(vec![KeyValue::new(
                ARROW_SCHEMA_META_KEY.to_string(),
                encoded_arrow_schema,
            )]))
            .build(),
    );
    let mut buf = Vec::new();
    let mut writer = SerializedFileWriter::new(&mut buf, parquet_schema, props).unwrap();
    let mut rg = writer.next_row_group().unwrap();
    // Column 0: flat ts
    {
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<Int96Type>()
            .write_batch(&[int96_val], Some(&[1]), None)
            .unwrap();
        col.close().unwrap();
    }
    // Column 1: st.t
    {
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<Int96Type>()
            .write_batch(&[int96_val], Some(&[2]), None)
            .unwrap();
        col.close().unwrap();
    }
    // Column 2: xs.list.element
    {
        let mut col = rg.next_column().unwrap().unwrap();
        col.typed::<Int96Type>()
            .write_batch(&[int96_val], Some(&[3]), Some(&[0]))
            .unwrap();
        col.close().unwrap();
    }
    rg.close().unwrap();
    writer.close().unwrap();
    let file_bytes = Bytes::from(buf);

    let read_with = |schema_opts: SchemaOptions| -> (SchemaRef, Vec<RecordBatch>) {
        let open_opts = OpenOptions::new().with_schema(schema_opts);
        let file = ParquetFile::open(&file_bytes, open_opts).unwrap();
        let schema = Arc::clone(file.arrow_schema());
        let batches: Vec<RecordBatch> = file
            .scan(ScanOptions::new())
            .unwrap()
            .into_reader(file_bytes.clone())
            .map(Result::unwrap)
            .collect();
        (schema, batches)
    };

    let assert_all_types = |schema: &Schema, expected: &DataType, label: &str| {
        assert_eq!(schema.field(0).data_type(), expected, "{label}: flat ts");
        let DataType::Struct(st_fields) = schema.field(1).data_type() else {
            panic!("{label}: expected Struct");
        };
        assert_eq!(st_fields[0].data_type(), expected, "{label}: struct st.t");
        let DataType::List(list_elem) = schema.field(2).data_type() else {
            panic!("{label}: expected List");
        };
        assert_eq!(list_elem.data_type(), expected, "{label}: list xs.element");
    };

    let extract_ts_i64 = |batch: &RecordBatch, unit: TimeUnit| -> (i64, i64, i64) {
        let read_arr = |arr: &dyn arrow_array::Array| -> i64 {
            match unit {
                TimeUnit::Second => arr.as_primitive::<TimestampSecondType>().value(0),
                TimeUnit::Millisecond => arr.as_primitive::<TimestampMillisecondType>().value(0),
                TimeUnit::Microsecond => arr.as_primitive::<TimestampMicrosecondType>().value(0),
                TimeUnit::Nanosecond => arr.as_primitive::<TimestampNanosecondType>().value(0),
            }
        };
        let flat = read_arr(batch.column(0).as_ref());
        let nested_st = read_arr(batch.column(1).as_struct().column(0).as_ref());
        let list_val = batch.column(2).as_list::<i32>().value(0);
        let nested_list = read_arr(list_val.as_ref());
        (flat, nested_st, nested_list)
    };

    // 1. Default (unset): ARROW:schema hint wins -> Timestamp(Microsecond, Some("UTC")).
    let (schema, batches) = read_with(SchemaOptions::new());
    assert_all_types(&schema, &hint_ts, "default");
    assert_eq!(
        extract_ts_i64(&batches[0], TimeUnit::Microsecond),
        (
            epoch_secs * 1_000_000,
            epoch_secs * 1_000_000,
            epoch_secs * 1_000_000
        )
    );

    // 2. Explicit with_int96_time_unit for ALL four units overrides ARROW:schema consistently.
    for (unit, scale) in [
        (TimeUnit::Second, 1_i64),
        (TimeUnit::Millisecond, 1_000),
        (TimeUnit::Microsecond, 1_000_000),
        (TimeUnit::Nanosecond, 1_000_000_000),
    ] {
        let (schema, batches) = read_with(SchemaOptions::new().with_int96_time_unit(unit));
        let expected_ty = DataType::Timestamp(unit, None);
        assert_all_types(&schema, &expected_ty, &format!("explicit {unit:?}"));
        let tick = epoch_secs * scale;
        assert_eq!(
            extract_ts_i64(&batches[0], unit),
            (tick, tick, tick),
            "explicit {unit:?} ticks"
        );
    }

    // 3. Explicit Nanosecond + timezone override, and timezone-only override.
    for (label, opts) in [
        (
            "explicit ns + tz",
            SchemaOptions::new()
                .with_int96_time_unit(TimeUnit::Nanosecond)
                .with_int96_timezone("America/New_York"),
        ),
        (
            "explicit tz only",
            SchemaOptions::new().with_int96_timezone("America/New_York"),
        ),
    ] {
        let (schema, batches) = read_with(opts);
        let expected_ty =
            DataType::Timestamp(TimeUnit::Nanosecond, Some("America/New_York".into()));
        assert_all_types(&schema, &expected_ty, label);
        let tick = epoch_secs * 1_000_000_000;
        assert_eq!(
            extract_ts_i64(&batches[0], TimeUnit::Nanosecond),
            (tick, tick, tick),
            "{label} ticks"
        );
    }
}

fn base64_encode_std(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

/// Drives `decoder` over `file` without a scheduler, checking each range
/// against the file.
fn drive(decoder: &mut MetadataLoader, file: &[u8]) -> Result<ParquetFile> {
    for _ in 0..100 {
        if let Some(meta) = decoder.poll_metadata()? {
            return Ok(meta);
        }
        let mut requests = Vec::new();
        decoder.drain_requests(&mut requests);
        assert!(!requests.is_empty(), "the decoder waits for nothing");
        for request in requests {
            assert!(request.range.end <= file.len() as u64, "{request:?}");
            assert_eq!(request.intent, IoIntent::Required);
            let data = Bytes::copy_from_slice(
                &file[request.range.start as usize..request.range.end as usize],
            );
            decoder.complete(request.id, data)?;
        }
    }
    panic!("the decoder did not finish");
}

#[test]
fn the_decoder_reads_the_tail_then_the_footer() {
    let file = arrow_rs_file(&wide_batch(5), 100, None);
    let len = file.len() as u64;
    let footer = footer_len(&file);

    let mut decoder = MetadataLoader::new(len, config(Some(16)));
    let mut requests = Vec::new();
    decoder.drain_requests(&mut requests);
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].range, len - 16..len);
    assert_eq!(requests[0].kind, RangeKind::FooterTail);
    let tail = file.slice(file.len() - 16..);
    // A wrong length and a wrong id fail, and leave the request waiting.
    assert!(decoder.complete(requests[0].id, tail.slice(1..)).is_err());
    assert!(decoder.complete(RequestId::fresh(), tail.clone()).is_err());
    decoder.complete(requests[0].id, tail).unwrap();
    assert!(decoder.poll_metadata().unwrap().is_none());
    let mut second = Vec::new();
    decoder.drain_requests(&mut second);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].kind, RangeKind::Footer);
    assert_eq!(second[0].range, len - footer..len - 16);
    let data = file.slice((len - footer) as usize..(len - 16) as usize);
    decoder.complete(second[0].id, data).unwrap();
    let meta = decoder.poll_metadata().unwrap().unwrap();
    assert_eq!(meta.num_rows(), 5);
    // Polling again after completion returns an error.
    assert!(decoder.poll_metadata().is_err());

    // From a suffix that holds the footer: no request.
    let mut decoder = MetadataLoader::from_suffix(
        len,
        file.slice(file.len() - footer as usize..),
        config(None),
    )
    .unwrap();
    assert!(decoder.poll_metadata().unwrap().is_some());
    let mut none = Vec::new();
    decoder.drain_requests(&mut none);
    assert!(none.is_empty());

    // From a suffix too short for the length: the tail is read again.
    let mut decoder =
        MetadataLoader::from_suffix(len, file.slice(file.len() - 3..), config(Some(4))).unwrap();
    assert!(drive(&mut decoder, &file).is_ok());
    // A suffix longer than the file, or a file too short.
    assert!(MetadataLoader::from_suffix(3, file.slice(..4), config(None)).is_err());
    assert!(MetadataLoader::from_suffix(11, file.slice(..4), config(None)).is_err());
}

#[test]
fn a_failed_read_fails_the_open() {
    let file = arrow_rs_file(&wide_batch(5), 100, None);
    let mut decoder = MetadataLoader::new(file.len() as u64, config(None));
    let mut requests = Vec::new();
    decoder.drain_requests(&mut requests);
    decoder.fail(RequestId::fresh(), std::io::Error::other("not mine"));
    assert!(decoder.poll_metadata().unwrap().is_none());
    decoder.fail(requests[0].id, std::io::Error::other("disk on fire"));
    let e = decoder.poll_metadata().unwrap_err();
    assert!(
        matches!(e.kind(), par1_arrow::reader::ParquetErrorKind::Io(e) if e.to_string() == "disk on fire"),
        "{e}"
    );
    assert!(decoder.poll_metadata().is_err());
    assert!(decoder.complete(requests[0].id, file.clone()).is_err());
}

#[test]
fn hostile_trailers_are_errors() {
    let file = arrow_rs_file(&wide_batch(5), 100, None);
    let with_tail = |len: u32, magic: &[u8; 4]| {
        let mut bytes = file[..file.len() - 8].to_vec();
        bytes.extend_from_slice(&len.to_le_bytes());
        bytes.extend_from_slice(magic);
        Bytes::from(bytes)
    };
    let real_len = u32::try_from(footer_len(&file) - 8).unwrap();
    let cases = [
        ("encrypted", with_tail(real_len, b"PARE")),
        ("bad magic", with_tail(real_len, b"PAR2")),
        ("too long", with_tail(u32::MAX, b"PAR1")),
        ("over the magic", with_tail(file.len() as u32 - 11, b"PAR1")),
        ("empty footer", with_tail(0, b"PAR1")),
        ("short footer", with_tail(real_len - 1, b"PAR1")),
        ("tiny", Bytes::from_static(b"PAR1\0\0\0\0PAR")),
        ("magic only", Bytes::from_static(b"PAR1")),
        ("empty", Bytes::new()),
        ("no leading magic", Bytes::from_static(b"\0\0\0\0PAR1")),
    ];
    for (what, bytes) in cases {
        for hint in [Some(0), Some(16), None] {
            let source = Counting::new(bytes.clone());
            let e = ParquetFile::open(&source, config(hint)).unwrap_err();
            assert!(!source.past_end.load(Ordering::Relaxed), "{what}");
            // At most the tail and one footer read, never a huge one.
            assert!(source.reads() <= 2, "{what}: {} reads", source.reads());
            if what == "encrypted" {
                assert!(
                    matches!(e.kind(), par1_arrow::reader::ParquetErrorKind::NYI(m) if m.contains("encrypt")),
                    "{what}: {e}"
                );
            }
        }
        // A file shorter than a Parquet file is not even read.
        if bytes.len() < 12 {
            let mut decoder = MetadataLoader::new(bytes.len() as u64, config(None));
            let mut requests = Vec::new();
            decoder.drain_requests(&mut requests);
            assert!(requests.is_empty(), "{what}");
            assert!(decoder.poll_metadata().is_err(), "{what}");
        }
    }
    // A file size larger than the source: the read fails, as I/O.
    let lying = OpenOptions::new().with_file_size(file.len() as u64 + 100);
    let e = ParquetFile::open(&file, lying).unwrap_err();
    assert!(
        matches!(e.kind(), par1_arrow::reader::ParquetErrorKind::Io(_)),
        "{e}"
    );
}

/// Opens `bytes` with every policy and a short and a long hint: Ok or Err,
/// no panic, no read past the end.
fn open_any_way(bytes: &Bytes) -> usize {
    let mut opened = 0;
    for policy in [
        PageIndexPolicy::Skip,
        PageIndexPolicy::Optional,
        PageIndexPolicy::Required,
    ] {
        for hint in [Some(16), None] {
            let options = config(hint).with_page_index(policy);
            let source = Counting::new(bytes.clone());
            if let Ok(meta) = ParquetFile::open(&source, options) {
                opened += 1;
                let _ = meta.memory_size();
            }
            assert!(!source.past_end.load(Ordering::Relaxed));
        }
    }
    opened
}

#[test]
fn every_truncation_is_ok_or_an_error() {
    let batch = wide_batch(3);
    let file = arrow_rs_file(&batch, 2, None);
    assert!(file.len() < 16 * 1024, "{}", file.len());
    assert_eq!(open_any_way(&file), 6);
    for n in 0..file.len() {
        // A prefix: the trailer is gone.
        open_any_way(&file.slice(..n));
        // A suffix: the footer is intact, its offsets are not.
        open_any_way(&file.slice(file.len() - n..));
    }
}

#[test]
fn random_corruption_of_the_tail_is_ok_or_an_error() {
    let batch = wide_batch(3);
    let file = arrow_rs_file(&batch, 2, None);
    // The footer and the page index before it.
    let region = (footer_len(&file) as usize + 512).min(file.len());
    let mut rng = StdRng::seed_from_u64(0x9a71);
    let mut opened = 0;
    for _ in 0..1500 {
        let mut bytes = file.to_vec();
        for _ in 0..rng.random_range(1..5) {
            let at = bytes.len() - 1 - rng.random_range(0..region);
            if rng.random_bool(0.5) {
                bytes[at] ^= 1 << rng.random_range(0..8);
            } else {
                bytes[at] = rng.random();
            }
        }
        opened += open_any_way(&Bytes::from(bytes));
    }
    assert!(opened > 0);
}

#[test]
fn the_page_index_matches_arrow_rs() {
    let batch = wide_batch(60);
    let file = arrow_rs_file(&batch, 25, None);
    let theirs = ArrowReaderMetadata::load(
        &file,
        ArrowReaderOptions::new().with_page_index_policy(TheirPageIndexPolicy::Required),
    )
    .unwrap();
    let their_index = theirs.metadata().page_index().unwrap();
    let temp = TempFile::new(&file);
    for policy in [PageIndexPolicy::Optional, PageIndexPolicy::Required] {
        // The whole file in the tail, or the footer only: the indexes, next
        // to each other, are then one coalesced read.
        for (hint, reads) in [(None, 1), (Some(footer_len(&file)), 2)] {
            let options = config(hint).with_page_index(policy);
            let source = Counting::new(temp.open());
            let meta = ParquetFile::open(&source, options.clone()).unwrap();
            assert_eq!(source.reads(), reads, "{policy:?} {hint:?}");
            let bytes = ParquetFile::open(&file, options).unwrap();
            assert_eq!(
                bytes.page_index().unwrap().memory_size(),
                meta.page_index().unwrap().memory_size()
            );
            let index = meta.page_index().unwrap();
            assert!(index.has_column_indexes() && index.has_offset_indexes());
            assert!(meta.memory_size() > index.memory_size());
            let num_columns = meta.parquet_schema().num_columns();
            for rg in 0..3 {
                for col in 0..num_columns {
                    compare_indexes(index.as_ref(), their_index.as_ref(), rg, col);
                }
            }
            assert!(index.offset_index(3, 0).is_none());
        }
    }
}

fn compare_indexes(
    ours: &dyn PageIndexProvider,
    theirs: &dyn parquet::file::metadata::page_index::PageIndexProvider,
    rg: usize,
    col: usize,
) {
    let (o, t) = (ours.offset_index(rg, col), theirs.offset_index(rg, col));
    assert_eq!(o.is_some(), t.is_some(), "offset index {rg} {col}");
    if let (Some(o), Some(t)) = (o, t) {
        let ours: Vec<_> = o
            .page_locations()
            .iter()
            .map(|p| (p.offset(), p.compressed_page_size(), p.first_row_index()))
            .collect();
        let theirs: Vec<_> = t
            .page_locations()
            .iter()
            .map(|p| (p.offset, p.compressed_page_size, p.first_row_index))
            .collect();
        assert_eq!(ours, theirs, "offset index {rg} {col}");
    }
    let (o, t) = (ours.column_index(rg, col), theirs.column_index(rg, col));
    assert_eq!(o.is_some(), t.is_some(), "column index {rg} {col}");
    if let (Some(o), Some(t)) = (o, t) {
        assert_eq!(o.num_pages() as u64, t.num_pages(), "{rg} {col}");
        for page in 0..o.num_pages() {
            assert_eq!(
                o.is_null_page(page),
                t.is_null_page(page),
                "{rg} {col} {page}"
            );
        }
    }
}

#[test]
fn a_file_without_a_page_index() {
    let batch = wide_batch(10);
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_offset_index_disabled(true)
        .build();
    let file = arrow_rs_file(&batch, 100, Some(props));
    let options = OpenOptions::new().with_page_index(PageIndexPolicy::Optional);
    let meta = ParquetFile::open(&file, options.clone()).unwrap();
    assert!(meta.page_index().is_none());
    let options = options.with_page_index(PageIndexPolicy::Required);
    let e = ParquetFile::open(&file, options).unwrap_err();
    assert!(e.to_string().contains("page index"), "{e}");
}

/// A level histogram list of a column index must hold one entry per level
/// of the leaf and page, as in the footer: one of another length is left
/// out (a length that only divides into the pages is not enough).
#[test]
fn column_index_histograms_of_another_length_than_the_leaf_are_left_out() {
    use par1_format::metadata::{ColumnIndexBuilder, encode_column_index};

    let file = arrow_rs_file(&wide_batch(60), 25, None);
    let options = OpenOptions::new().with_page_index(PageIndexPolicy::Required);
    let meta = ParquetFile::open(&file, options).unwrap();
    // `name`: optional, levels 0 and 1 of definition, 0 of repetition.
    let leaf = &meta.parquet_schema().columns()[1];
    assert_eq!((leaf.max_def_level(), leaf.max_rep_level()), (1, 0));
    let pages = meta
        .page_index()
        .and_then(|p| p.column_index(0, 1))
        .unwrap()
        .num_pages();
    let mut builder = ColumnIndexBuilder::new(PhysicalType::BYTE_ARRAY);
    for _ in 0..pages {
        builder.append(true, &[], &[], Some(0), None);
        builder.append_histograms(Some(&[4]), Some(&[1, 2, 3]));
    }
    let mut index = Vec::new();
    encode_column_index(&mut index, &builder.build().unwrap()).unwrap();
    let mut grown = file.to_vec();
    grown.extend_from_slice(&index);
    let grown = Bytes::from(grown);

    let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
    let mut row_groups: Vec<RowGroupMetadata> = parquet.row_groups().to_vec();
    row_groups[0]
        .column_mut(1)
        .set_column_index_offset(Some(file.len() as i64));
    row_groups[0]
        .column_mut(1)
        .set_column_index_length(Some(index.len() as i32));
    parquet.set_row_groups(row_groups.into());
    let meta = ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(parquet)),
        grown.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();
    let mut reader = meta
        .page_index_loader(&[(0, 1, PageIndexKind::Column)], IndexErrorPolicy::Fail)
        .unwrap();
    answer(&mut reader, &grown);
    let loaded = reader.poll_indexes().unwrap().unwrap();
    assert!(reader.poll_indexes().is_err());
    let index = loaded.column_index(0, 1).unwrap();
    assert_eq!(index.num_pages(), pages);
    assert_eq!(
        index.repetition_level_histograms().map(<[i64]>::len),
        Some(pages)
    );
    assert_eq!(index.definition_level_histograms(), None);
}

/// Answers every request of `reader` from `file`.
fn answer(reader: &mut PageIndexLoader, file: &[u8]) -> Vec<IoRequest> {
    let mut requests = Vec::new();
    reader.drain_requests(&mut requests);
    for r in &requests {
        let data = Bytes::copy_from_slice(&file[r.range.start as usize..r.range.end as usize]);
        reader.complete(r.id, data).unwrap();
    }
    requests
}

#[test]
fn the_loader_reads_only_its_targets() {
    let file = arrow_rs_file(&wide_batch(60), 25, None);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let parquet = meta.footer().materialize().unwrap();

    let mut reader = meta
        .page_index_loader(
            &[
                (1, 0, PageIndexKind::Offset),
                (2, 3, PageIndexKind::Offset),
                (1, 0, PageIndexKind::Offset),
            ],
            IndexErrorPolicy::Fail,
        )
        .unwrap();
    let requests = answer(&mut reader, &file);
    let mut kinds: Vec<_> = requests
        .iter()
        .map(|r| (r.kind, r.row_group, r.column))
        .collect();
    kinds.sort_by_key(|&(_, rg, col)| (rg, col));
    assert_eq!(
        kinds,
        [
            (RangeKind::OffsetIndex, Some(1), Some(0)),
            (RangeKind::OffsetIndex, Some(2), Some(3)),
        ]
    );
    // An answer to a request answered already.
    assert!(reader.complete(requests[0].id, Bytes::new()).is_err());
    let index = reader.poll_indexes().unwrap().unwrap();
    assert!(reader.poll_indexes().is_err());
    assert!(index.offset_index(1, 0).is_some() && index.offset_index(2, 3).is_some());
    assert!(index.offset_index(0, 0).is_none() && !index.has_column_indexes());
    let attached = meta.with_page_index(Arc::new(index));
    assert!(attached.page_index().unwrap().offset_index(1, 0).is_some());
    assert!(Arc::ptr_eq(
        &attached.footer().materialize().unwrap(),
        &parquet
    ));

    assert!(
        meta.page_index_loader(&[(3, 0, PageIndexKind::Column)], IndexErrorPolicy::Fail)
            .is_err()
    );
    assert!(
        meta.page_index_loader(&[(0, 10, PageIndexKind::Offset)], IndexErrorPolicy::Fail)
            .is_err()
    );

    // Unanswered and failed requests.
    let mut reader = meta
        .page_index_loader(
            &[(0, 0, PageIndexKind::Column), (0, 1, PageIndexKind::Column)],
            IndexErrorPolicy::SkipInvalid,
        )
        .unwrap();
    let mut requests = Vec::new();
    reader.drain_requests(&mut requests);
    assert_eq!(requests.len(), 2);
    let r = &requests[0];
    reader
        .complete(
            r.id,
            Bytes::copy_from_slice(&file[r.range.start as usize..r.range.end as usize]),
        )
        .unwrap();
    assert!(reader.poll_indexes().unwrap().is_none());
    reader.fail(requests[1].id, std::io::Error::other("gone"));
    reader.fail(RequestId::fresh(), std::io::Error::other("not mine"));
    let lenient = reader.poll_indexes().unwrap().unwrap();
    assert!(reader.poll_indexes().is_err());
    assert_eq!(
        (
            lenient.column_index(0, 0).is_some(),
            lenient.column_index(0, 1).is_some()
        ),
        (true, false)
    );
    let mut reader = meta
        .page_index_loader(
            &[(0, 0, PageIndexKind::Column), (0, 0, PageIndexKind::Offset)],
            IndexErrorPolicy::Fail,
        )
        .unwrap();
    assert!(
        reader.poll_indexes().unwrap().is_none(),
        "requests await answers"
    );
    let mut reader = meta
        .page_index_loader(&[(0, 0, PageIndexKind::Column)], IndexErrorPolicy::Fail)
        .unwrap();
    let mut requests = Vec::new();
    reader.drain_requests(&mut requests);
    reader.fail(requests[0].id, std::io::Error::other("gone"));
    assert!(matches!(
        (reader.poll_indexes()).as_ref().map_err(|e| e.kind()),
        Err(par1_arrow::reader::ParquetErrorKind::Io(_))
    ));
    assert!(reader.poll_indexes().is_err());
}

#[test]
fn hostile_index_locations_are_left_out() {
    let file = arrow_rs_file(&wide_batch(60), 25, None);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
    let mut row_groups: Vec<RowGroupMetadata> = parquet.row_groups().to_vec();
    // Column 1 claims the column index of column 0; column 2 a negative
    // offset; column 3 an empty range; column 4 a range past the end;
    // column 5 a range far past it, of a length that would be 2 GiB.
    let first_offset = row_groups[0].column(0).column_index_offset();
    let first_length = row_groups[0].column(0).column_index_length();
    row_groups[0]
        .column_mut(1)
        .set_column_index_offset(first_offset);
    row_groups[0]
        .column_mut(1)
        .set_column_index_length(first_length);
    row_groups[0]
        .column_mut(2)
        .set_column_index_offset(Some(-5));
    row_groups[0].column_mut(3).set_column_index_length(Some(0));
    row_groups[0]
        .column_mut(4)
        .set_column_index_offset(Some(file.len() as i64 - 2));
    row_groups[0]
        .column_mut(5)
        .set_column_index_offset(Some(1 << 50));
    row_groups[0]
        .column_mut(5)
        .set_column_index_length(Some(i32::MAX));
    // Column 6 is left alone.
    parquet.set_row_groups(row_groups.into());
    let meta = ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(parquet)),
        file.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();

    // Only the valid index is requested, and every request is in the file.
    let targets: Vec<_> = (0..7).map(|col| (0, col, PageIndexKind::Column)).collect();
    let mut reader = meta
        .page_index_loader(&targets, IndexErrorPolicy::SkipInvalid)
        .unwrap();
    let requests = answer(&mut reader, &file);
    let columns: Vec<_> = requests.iter().map(|r| r.column).collect();
    assert_eq!(columns, [Some(6)], "{requests:?}");
    let index = reader.poll_indexes().unwrap().unwrap();
    assert!(index.column_index(0, 6).is_some());
    assert!((0..6).all(|col| index.column_index(0, col).is_none()));
    let mut reader = meta
        .page_index_loader(&[(0, 5, PageIndexKind::Column)], IndexErrorPolicy::Fail)
        .unwrap();
    let mut requests = Vec::new();
    reader.drain_requests(&mut requests);
    assert!(requests.is_empty());
    let e = reader.poll_indexes().unwrap_err();
    assert!(e.to_string().contains("past the end"), "{e}");
}

/// A nested schema with field ids on `a` (1), `s.y` (2) and `m` (3), and
/// its leaves:
///
/// | leaf | path |
/// | --- | --- |
/// | 0 | `a` |
/// | 1 | `s.x` |
/// | 2 | `s.y.z` |
/// | 3 | `s.y.w.list.element` |
/// | 4 | `l.list.element.p` |
/// | 5 | `l.list.element.q` |
/// | 6 | `m.key_value.key` |
/// | 7 | `m.key_value.value.v` |
/// | 8 | `b` |
fn nested_schema() -> SchemaRef {
    let with_id = |field: Field, id: i32| {
        field.with_metadata(HashMap::from([(
            "PARQUET:field_id".to_string(),
            id.to_string(),
        )]))
    };
    let list = |field: Field| DataType::List(Arc::new(field));
    let y = Fields::from(vec![
        Field::new("z", DataType::Utf8, true),
        Field::new(
            "w",
            list(Field::new_list_field(DataType::Int64, true)),
            true,
        ),
    ]);
    let s = Fields::from(vec![
        Field::new("x", DataType::Int32, true),
        with_id(Field::new("y", DataType::Struct(y), true), 2),
    ]);
    let element = Fields::from(vec![
        Field::new("p", DataType::Int32, true),
        Field::new("q", DataType::Utf8, true),
    ]);
    let entries = Fields::from(vec![
        Field::new("key", DataType::Utf8, false),
        Field::new(
            "value",
            DataType::Struct(Fields::from(vec![Field::new("v", DataType::Int32, true)])),
            true,
        ),
    ]);
    let map = DataType::Map(
        Arc::new(Field::new("key_value", DataType::Struct(entries), false)),
        false,
    );
    Arc::new(Schema::new(vec![
        with_id(Field::new("a", DataType::Int32, true), 1),
        Field::new("s", DataType::Struct(s), true),
        Field::new(
            "l",
            list(Field::new_list_field(DataType::Struct(element), true)),
            true,
        ),
        with_id(Field::new("m", map, true), 3),
        Field::new("b", DataType::Utf8, true),
    ]))
}

fn resolve(meta: &ParquetFile, columns: Columns) -> Result<Vec<usize>> {
    meta.leaf_mapping().resolve_columns(&columns)
}

#[test]
fn projections_resolve_like_projection_masks() {
    let file = arrow_rs_file(&RecordBatch::new_empty(nested_schema()), 100, None);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let theirs = ArrowReaderMetadata::load(&file, ArrowReaderOptions::new()).unwrap();
    let descr = theirs.metadata().file_metadata().schema_descr();
    assert_eq!(descr.num_columns(), 9);
    let mask_leaves = |mask: ProjectionMask| -> Vec<usize> {
        (0..9).filter(|&i| mask.leaf_included(i)).collect()
    };

    for subset in 0u32..1 << 9 {
        let leaves: Vec<usize> = (0..9).filter(|i| subset & (1 << i) != 0).collect();
        let mut expected = mask_leaves(ProjectionMask::leaves(descr, leaves.iter().copied()));
        // A map is read whole.
        if expected.contains(&6) || expected.contains(&7) {
            expected.extend([6, 7]);
            expected.sort_unstable();
            expected.dedup();
        }
        assert_eq!(
            resolve(&meta, Columns::leaves(leaves.clone())).unwrap(),
            expected
        );
        // Repeated and out of order, the same.
        let mut shuffled: Vec<usize> = leaves.iter().rev().copied().collect();
        shuffled.extend(&leaves);
        assert_eq!(resolve(&meta, Columns::Leaves(shuffled)).unwrap(), expected);
    }
    let names = ["a", "s", "l", "m", "b"];
    for subset in 0u32..1 << 5 {
        let roots: Vec<usize> = (0..5).filter(|i| subset & (1 << i) != 0).collect();
        let expected = mask_leaves(ProjectionMask::roots(descr, roots.iter().copied()));
        assert_eq!(
            resolve(&meta, Columns::roots(roots.clone())).unwrap(),
            expected
        );
        let by_name = roots.iter().rev().map(|&r| names[r]);
        assert_eq!(resolve(&meta, Columns::names(by_name)).unwrap(), expected);
        let by_path = roots.iter().map(|&r| [names[r]]);
        assert_eq!(resolve(&meta, Columns::paths(by_path)).unwrap(), expected);
    }

    assert_eq!(
        resolve(&meta, Columns::All).unwrap(),
        (0..9).collect::<Vec<_>>()
    );
    assert!(resolve(&meta, Columns::None).unwrap().is_empty());
    assert_eq!(
        resolve(&meta, Columns::paths([["s", "y"]])).unwrap(),
        [2, 3]
    );
    assert_eq!(
        resolve(&meta, Columns::paths([vec!["s", "y", "w"]])).unwrap(),
        [3]
    );
    assert_eq!(
        resolve(
            &meta,
            Columns::paths([vec!["s"], vec!["s", "x"], vec!["l", "list", "item", "q"]])
        )
        .unwrap(),
        [1, 2, 3, 5]
    );
    // Into a map: the whole map.
    assert_eq!(
        resolve(&meta, Columns::paths([["m", "key_value", "key"]])).unwrap(),
        [6, 7]
    );
    assert_eq!(
        resolve(&meta, Columns::field_ids([2, 1, 2])).unwrap(),
        [0, 2, 3]
    );
    assert_eq!(resolve(&meta, Columns::field_ids([3])).unwrap(), [6, 7]);
    assert_eq!(meta.leaf_mapping().leaf_for_field_id(1), Some(0));
    assert_eq!(meta.leaf_mapping().leaf_for_path(&["s", "y", "z"]), Some(2));
    assert_eq!(meta.leaf_mapping().leaf_for_name("b"), Some(8));
    assert_eq!(meta.leaf_mapping().leaf_for_name("s"), None);
    assert_eq!(
        meta.leaf_mapping()
            .arrow_field_for_leaf(3)
            .unwrap()
            .data_type(),
        &DataType::Int64
    );
    assert!(meta.leaf_mapping().arrow_field_for_leaf(9).is_none());

    let errors = [
        (Columns::names(["a", "nope"]), "\"nope\""),
        (Columns::paths([["s", "nope"]]), "nope"),
        (Columns::paths([["s", "x", "deeper"]]), "deeper"),
        (Columns::field_ids([77]), "77"),
        (Columns::leaves([0, 9]), "9"),
        (Columns::roots([5]), "5"),
    ];
    for (projection, named) in errors {
        let e = resolve(&meta, projection.clone()).unwrap_err();
        assert!(
            matches!(
                e.kind(),
                par1_arrow::reader::ParquetErrorKind::InvalidInput(_)
            ),
            "{e}"
        );
        assert!(e.to_string().contains(named), "{projection:?}: {e}");
        // The reader checks the projection before anything else.
        let e = meta
            .scan(ScanOptions::new().with_columns(projection))
            .unwrap_err();
        assert!(
            matches!(
                e.kind(),
                par1_arrow::reader::ParquetErrorKind::InvalidInput(_)
            ),
            "{e}"
        );
    }
    // A nested projection builds.
    meta.scan(ScanOptions::new().with_columns(Columns::paths([["s", "x"]])))
        .unwrap();
}

/// Writes a 2-row-group Parquet file with `par1-writer`:
/// - col 0 (`id`): large bloom filter (bitset > 256 bytes, requires 2 RTTs without length)
/// - col 1 (`tag`): small bloom filter (bitset <= 64 bytes, fits in 256B probe)
/// - col 2 (`plain`): no bloom filter
fn bloom_test_file(position: par1_arrow::writer::BloomFilterPosition) -> Bytes {
    use par1_arrow::writer::{BloomFilterOptions, ColumnOptions, ParquetWriter, WriteOptions};
    use par1_format::schema::ColumnPath;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, false),
        Field::new("plain", DataType::Int64, false),
    ]));
    let options = WriteOptions::new()
        .with_max_row_group_rows(Some(500))
        .with_bloom_filter_position(position)
        .with_column(
            ColumnPath::from("id"),
            ColumnOptions::new().with_bloom_filter(Some(
                BloomFilterOptions::new().with_fpp(0.001).with_ndv(500),
            )),
        )
        .with_column(
            ColumnPath::from("tag"),
            ColumnOptions::new()
                .with_bloom_filter(Some(BloomFilterOptions::new().with_fpp(0.05).with_ndv(8))),
        );

    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), options).unwrap();
    for rg in 0..2i64 {
        let base = rg * 10_000;
        let ids: Int64Array = (0..500).map(|i| base + i).collect();
        let tags: StringArray = (0..500)
            .map(|i| Some(format!("rg{rg}-tag{}", i % 5)))
            .collect();
        let plain: Int64Array = (0..500).map(|i| base + i).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(ids), Arc::new(tags), Arc::new(plain)],
        )
        .unwrap();
        writer.write(&batch).unwrap();
    }
    writer.finish().unwrap();
    Bytes::from(out)
}

type LoadedFilters = Vec<((usize, usize), par1_format::bloom_filter::Sbbf)>;

/// Drives `loader` to completion against `file`, returning the requests issued in
/// each round and the decoded bloom filters.
fn drive_bloom_reader(
    reader: &mut BloomFilterLoader,
    file: &[u8],
) -> (Vec<Vec<IoRequest>>, LoadedFilters) {
    let mut rounds = Vec::new();
    loop {
        let mut reqs = Vec::new();
        reader.drain_requests(&mut reqs);
        if reqs.is_empty() {
            let filters = reader
                .poll_filters()
                .unwrap()
                .expect("reader must finish when no requests are pending");
            return (rounds, filters);
        }
        assert!(reader.poll_filters().unwrap().is_none());
        for r in &reqs {
            assert!(
                r.range.end <= file.len() as u64,
                "request {:?} read past EOF ({})",
                r.range,
                file.len()
            );
            let data = Bytes::copy_from_slice(&file[r.range.start as usize..r.range.end as usize]);
            reader.complete(r.id, data).unwrap();
        }
        rounds.push(reqs);
    }
}

/// Returns a copy of `meta` with `edit` applied to its cloned `DecodedFooter`.
fn edit_metadata(
    meta: &ParquetFile,
    file_size: u64,
    edit: impl FnOnce(&mut Vec<RowGroupMetadata>),
) -> ParquetFile {
    let mut parquet = meta.footer().materialize().unwrap().as_ref().clone();
    let mut row_groups = parquet.row_groups().to_vec();
    edit(&mut row_groups);
    parquet.set_row_groups(row_groups.into());
    ParquetFile::from_metadata(
        FileMetadata::from(Arc::new(parquet)),
        file_size,
        SchemaOptions::default(),
    )
    .unwrap()
}

#[test]
fn bloom_loader_reads_one_rtt_and_two_rtt_real_files() {
    use par1_arrow::writer::BloomFilterPosition;
    use par1_format::bloom_filter::BloomFilterHeader;
    use par1_kernel::bloom::hash_bytes;

    for position in [BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End] {
        let file = bloom_test_file(position);
        let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let parquet = meta.footer();
        assert_eq!(parquet.num_row_groups(), 2);
        // Sanity-check test setup: col 0 is > 256B, col 1 fits in <= 256B, col 2 has none.
        for rg in 0..2 {
            let group = parquet.row_group(rg).unwrap();
            assert!(
                group
                    .column(ColumnSelector::leaf(0))
                    .unwrap()
                    .bloom_filter_length()
                    .unwrap()
                    > 256
            );
            assert!(
                group
                    .column(ColumnSelector::leaf(1))
                    .unwrap()
                    .bloom_filter_length()
                    .unwrap()
                    <= 256
            );
            assert!(
                group
                    .column(ColumnSelector::leaf(2))
                    .unwrap()
                    .bloom_filter_offset()
                    .is_none()
            );
        }

        // Duplicate targets and columns without bloom filters.
        let targets = [(1, 1), (0, 0), (0, 2), (0, 1), (1, 0), (0, 0), (1, 2)];

        // 1-RTT path (`bloom_filter_length` present).
        let mut reader = meta.bloom_filter_loader(&targets).unwrap();
        let (rounds, filters_1rtt) = drive_bloom_reader(&mut reader, &file);
        assert_eq!(rounds.len(), 1, "{position:?}: expected 1 RTT");
        assert_eq!(rounds[0].len(), 4);
        assert!(
            rounds[0]
                .iter()
                .all(|r| r.kind == RangeKind::BloomFilterBitset)
        );
        let keys: Vec<_> = filters_1rtt.iter().map(|&(k, _)| k).collect();
        assert_eq!(keys, [(0, 0), (0, 1), (1, 0), (1, 1)]);
        // One-shot: a second poll after completion returns an error.
        assert!(reader.poll_filters().is_err());

        // Round-trip hash match / mismatch via shared `par1_kernel::bloom::hash_bytes`.
        let by_key: HashMap<_, _> = filters_1rtt.iter().map(|(k, f)| (*k, f)).collect();
        for rg in 0..2i64 {
            let id_filter = by_key[&(rg as usize, 0)];
            let base = rg * 10_000;
            for i in 0..500i64 {
                assert!(id_filter.check_hash(hash_bytes(&(base + i).to_le_bytes())));
            }
            let misses = (0..500i64)
                .filter(|&i| {
                    !id_filter.check_hash(hash_bytes(&(900_000 + rg * 1000 + i).to_le_bytes()))
                })
                .count();
            assert!(
                misses > 490,
                "expected low FPP on id filter, got {misses} misses"
            );

            let tag_filter = by_key[&(rg as usize, 1)];
            for i in 0..5 {
                let s = format!("rg{rg}-tag{i}");
                assert!(tag_filter.check_hash(hash_bytes(s.as_bytes())));
            }
            let tag_misses = (0..100)
                .filter(|i| {
                    !tag_filter.check_hash(hash_bytes(format!("absent-{rg}-{i}").as_bytes()))
                })
                .count();
            assert!(
                tag_misses > 80,
                "expected low FPP on tag filter, got {tag_misses} misses"
            );
        }

        // 2-RTT path (`bloom_filter_length` omitted, Parquet < 2.10).
        let meta_no_len = edit_metadata(&meta, file.len() as u64, |rgs| {
            for rg in rgs {
                for col in 0..rg.num_columns() {
                    rg.column_mut(col).set_bloom_filter_length(None);
                }
            }
        });
        let mut reader = meta_no_len.bloom_filter_loader(&targets).unwrap();
        let (rounds, filters_2rtt) = drive_bloom_reader(&mut reader, &file);
        assert_eq!(
            rounds.len(),
            2,
            "{position:?}: expected 2 RTTs for large filters"
        );
        assert_eq!(rounds[0].len(), 4);
        assert!(
            rounds[0]
                .iter()
                .all(|r| r.kind == RangeKind::BloomFilterHeader)
        );
        assert!(rounds[0].iter().all(|r| r.range.end - r.range.start <= 256));

        // Only the two large filters (col 0) should issue round 2; col 1 finished in round 1.
        assert_eq!(rounds[1].len(), 2);
        assert!(
            rounds[1]
                .iter()
                .all(|r| r.kind == RangeKind::BloomFilterBitset)
        );
        let round2_targets: Vec<_> = rounds[1]
            .iter()
            .map(|r| (r.row_group.unwrap(), r.column.unwrap()))
            .collect();
        assert_eq!(round2_targets, [(0, 0), (1, 0)]);
        for req in &rounds[1] {
            let rg = req.row_group.unwrap() as usize;
            let col = req.column.unwrap() as usize;
            let offset = parquet
                .row_group(rg)
                .unwrap()
                .column(ColumnSelector::leaf(col))
                .unwrap()
                .bloom_filter_offset()
                .unwrap() as u64;
            let (header, header_len) = BloomFilterHeader::decode(&file[offset as usize..]).unwrap();
            let bitset_len = header.bitset_length().unwrap() as u64;
            assert_eq!(
                req.range,
                offset + header_len as u64..offset + header_len as u64 + bitset_len
            );
        }
        assert_eq!(filters_2rtt, filters_1rtt);

        // Small filters alone complete in 1 RTT even when `bloom_filter_length` is omitted.
        let mut small_only = meta_no_len.bloom_filter_loader(&[(0, 1), (1, 1)]).unwrap();
        let (small_rounds, small_filters) = drive_bloom_reader(&mut small_only, &file);
        assert_eq!(small_rounds.len(), 1);
        assert!(
            small_rounds[0]
                .iter()
                .all(|r| r.kind == RangeKind::BloomFilterHeader)
        );
        assert_eq!(small_filters.len(), 2);
        assert_eq!(small_filters[0].1, *by_key[&(0, 1)]);
        assert_eq!(small_filters[1].1, *by_key[&(1, 1)]);
    }
}

#[test]
fn bloom_loader_clamps_header_probe_near_eof() {
    use par1_format::bloom_filter::{BloomFilterHeader, Sbbf};
    use par1_kernel::bloom::hash_bytes;

    let base_file = bloom_test_file(par1_arrow::writer::BloomFilterPosition::End);
    let base_meta = ParquetFile::open(&base_file, OpenOptions::default()).unwrap();

    // Place a 1-block filter (16B header + 32B bitset = 48B) 50 bytes before EOF.
    let mut sbbf = Sbbf::new_with_num_of_bytes(32);
    sbbf.insert_hash(hash_bytes(b"near-eof-hit"));
    let mut filter_bytes = Vec::new();
    sbbf.encode(&mut filter_bytes);
    assert!(filter_bytes.len() < 64);

    let mut buf = base_file.to_vec();
    let offset = buf.len() as u64;
    buf.extend_from_slice(&filter_bytes);
    buf.extend_from_slice(&[0u8; 2]);
    let file_size = buf.len() as u64;

    let meta = edit_metadata(&base_meta, file_size, |rgs| {
        let mut c0 = rgs[0].column_mut(0);
        c0.set_bloom_filter_offset(Some(offset as i64));
        c0.set_bloom_filter_length(None);
    });
    let mut reader = meta.bloom_filter_loader(&[(0, 0)]).unwrap();
    let (rounds, filters) = drive_bloom_reader(&mut reader, &buf);
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0][0].kind, RangeKind::BloomFilterHeader);
    assert_eq!(rounds[0][0].range, offset..file_size);
    assert_eq!(filters.len(), 1);
    assert!(filters[0].1.check_hash(hash_bytes(b"near-eof-hit")));
    assert!(!filters[0].1.check_hash(hash_bytes(b"near-eof-miss")));

    // A header near EOF whose bitset would extend past `file_size` is clamped on
    // round 1 and omitted without issuing an out-of-bounds round 2 read.
    let mut truncated = base_file.to_vec();
    let trunc_offset = truncated.len() as u64;
    BloomFilterHeader::new(1024).encode(&mut truncated);
    truncated.extend_from_slice(&[0u8; 8]); // far short of 1024B bitset
    let trunc_size = truncated.len() as u64;

    let trunc_meta = edit_metadata(&base_meta, trunc_size, |rgs| {
        let mut c0 = rgs[0].column_mut(0);
        c0.set_bloom_filter_offset(Some(trunc_offset as i64));
        c0.set_bloom_filter_length(None);
    });
    let mut reader = trunc_meta.bloom_filter_loader(&[(0, 0)]).unwrap();
    let (rounds, filters) = drive_bloom_reader(&mut reader, &truncated);
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0][0].range, trunc_offset..trunc_size);
    assert!(filters.is_empty());
}

#[test]
fn bloom_loader_omits_corrupt_out_of_bounds_and_failed_targets() {
    use par1_arrow::writer::{
        BloomFilterOptions, BloomFilterPosition, ParquetWriter, WriteOptions,
    };
    use par1_format::bloom_filter::{BITSET_MAX_LENGTH, BloomFilterHeader};

    // Build a 1-row-group, 12-column file where every column has a real bloom filter.
    let num_cols = 12usize;
    let fields: Vec<Field> = (0..num_cols)
        .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let options = WriteOptions::new()
        .with_bloom_filter_position(BloomFilterPosition::End)
        .with_bloom_filter(Some(
            BloomFilterOptions::new().with_fpp(0.001).with_ndv(500),
        ));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), options).unwrap();
    let cols: Vec<ArrayRef> = (0..num_cols)
        .map(|c| {
            let arr: Int64Array = (0..500).map(|i| (c as i64) * 10_000 + i).collect();
            Arc::new(arr) as ArrayRef
        })
        .collect();
    writer
        .write(&RecordBatch::try_new(Arc::clone(&schema), cols).unwrap())
        .unwrap();
    writer.finish().unwrap();

    // Parse the real footer first, then append synthetic corrupt payloads.
    let base_meta = ParquetFile::open(&Bytes::from(out.clone()), OpenOptions::default()).unwrap();

    let corrupt_header_offset = out.len() as i64;
    let corrupt_header_bytes = [0xffu8; 64];
    out.extend_from_slice(&corrupt_header_bytes);

    let bad_bitset_len_offset = out.len() as i64;
    let mut bad_bitset_payload = Vec::new();
    BloomFilterHeader::new(33).encode(&mut bad_bitset_payload);
    bad_bitset_payload.extend_from_slice(&[0u8; 40]);
    out.extend_from_slice(&bad_bitset_payload);

    let file = Bytes::from(out);
    let file_size = file.len() as u64;

    // Col 0: valid 1-RTT control
    // Col 1: valid 2-RTT control (`bloom_filter_length = None`, > 256B)
    // Col 2: negative offset
    // Col 3: offset >= file_size
    // Col 4: zero length
    // Col 5: length past EOF
    // Col 6: truncated `bloom_filter_length` (header valid, bitset cut short)
    // Col 7: corrupt Thrift header (1-RTT)
    // Col 8: invalid `num_bytes = 33` in header (2-RTT)
    // Col 9: `fail()` on round 1 (1-RTT)
    // Col 10: `fail()` on round 2 (2-RTT)
    // Col 11: no bloom filter (`offset = None`)
    let meta = edit_metadata(&base_meta, file_size, |rgs| {
        let rg = &mut rgs[0];
        rg.column_mut(1).set_bloom_filter_length(None);
        rg.column_mut(2).set_bloom_filter_offset(Some(-8));
        rg.column_mut(3)
            .set_bloom_filter_offset(Some(file_size as i64));
        rg.column_mut(4).set_bloom_filter_length(Some(0));
        rg.column_mut(5)
            .set_bloom_filter_length(Some(file_size as i32));
        rg.column_mut(6).set_bloom_filter_length(Some(24));
        rg.column_mut(7)
            .set_bloom_filter_offset(Some(corrupt_header_offset));
        rg.column_mut(7)
            .set_bloom_filter_length(Some(corrupt_header_bytes.len() as i32));
        rg.column_mut(8)
            .set_bloom_filter_offset(Some(bad_bitset_len_offset));
        rg.column_mut(8).set_bloom_filter_length(None);
        rg.column_mut(10).set_bloom_filter_length(None);
        rg.column_mut(11).set_bloom_filter_offset(None);
        rg.column_mut(11).set_bloom_filter_length(None);
    });

    let targets: Vec<_> = (0..num_cols).map(|c| (0, c)).collect();
    let mut loader = meta.bloom_filter_loader(&targets).unwrap();

    // Round 1
    let mut r1 = Vec::new();
    loader.drain_requests(&mut r1);
    let r1_cols: Vec<_> = r1.iter().map(|r| r.column.unwrap()).collect();
    // Cols 2, 3, 4, 5, 11 must be omitted before any I/O is requested.
    assert_eq!(r1_cols, [0, 1, 6, 7, 8, 9, 10]);
    // Unknown fail ID is ignored.
    loader.fail(RequestId::fresh(), std::io::Error::other("unknown"));
    for r in &r1 {
        if r.column == Some(9) {
            loader.fail(r.id, std::io::Error::other("r1 failure"));
        } else {
            let data = Bytes::copy_from_slice(&file[r.range.start as usize..r.range.end as usize]);
            loader.complete(r.id, data).unwrap();
        }
    }
    assert!(loader.poll_filters().unwrap().is_none());

    // Round 2: only col 1 and col 10 (col 8 had invalid `num_bytes = 33`, omitted in round 1).
    let mut r2 = Vec::new();
    loader.drain_requests(&mut r2);
    let r2_cols: Vec<_> = r2.iter().map(|r| r.column.unwrap()).collect();
    assert_eq!(r2_cols, [1, 10]);
    for r in &r2 {
        if r.column == Some(10) {
            loader.fail(r.id, std::io::Error::other("r2 failure"));
        } else {
            let data = Bytes::copy_from_slice(&file[r.range.start as usize..r.range.end as usize]);
            loader.complete(r.id, data).unwrap();
        }
    }

    let filters = loader.poll_filters().unwrap().unwrap();
    let keys: Vec<_> = filters.iter().map(|&(k, _)| k).collect();
    assert_eq!(keys, [(0, 0), (0, 1)]);

    // Also cover 2-RTT corrupt Thrift header, 1-RTT invalid `num_bytes = 33`,
    // and negative `bloom_filter_length`.
    let meta2 = edit_metadata(&base_meta, file_size, |rgs| {
        let rg = &mut rgs[0];
        rg.column_mut(1)
            .set_bloom_filter_offset(Some(corrupt_header_offset));
        rg.column_mut(1).set_bloom_filter_length(None);
        rg.column_mut(2)
            .set_bloom_filter_offset(Some(bad_bitset_len_offset));
        rg.column_mut(2)
            .set_bloom_filter_length(Some(bad_bitset_payload.len() as i32));
        rg.column_mut(3).set_bloom_filter_length(Some(-16));
    });
    let mut reader = meta2
        .bloom_filter_loader(&[(0, 0), (0, 1), (0, 2), (0, 3)])
        .unwrap();
    let (rounds, filters) = drive_bloom_reader(&mut reader, &file);
    assert_eq!(rounds.len(), 1);
    let keys: Vec<_> = filters.iter().map(|&(k, _)| k).collect();
    assert_eq!(keys, [(0, 0)]);

    // Oversized `bloom_filter_length` (> 128 MiB + header overhead) is omitted
    // before issuing a read even on a multi-gigabyte file.
    let huge_meta = edit_metadata(&base_meta, 1u64 << 32, |rgs| {
        rgs[0].column_mut(0).set_bloom_filter_offset(Some(4));
        rgs[0]
            .column_mut(0)
            .set_bloom_filter_length(Some((BITSET_MAX_LENGTH as i32) + 100_000));
        rgs[0]
            .column_mut(1)
            .set_bloom_filter_offset(Some(i64::MAX - 4));
        rgs[0].column_mut(1).set_bloom_filter_length(Some(100));
    });
    let mut loader = huge_meta.bloom_filter_loader(&[(0, 0), (0, 1)]).unwrap();
    let mut reqs = Vec::new();
    loader.drain_requests(&mut reqs);
    assert!(reqs.is_empty());
    assert!(loader.poll_filters().unwrap().unwrap().is_empty());
}

#[test]
fn bloom_loader_rejects_protocol_errors_and_handles_empty_targets() {
    let file = bloom_test_file(par1_arrow::writer::BloomFilterPosition::End);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    // Out-of-bounds targets fail construction.
    assert!(matches!(
        (meta.bloom_filter_loader(&[(2, 0)]))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_arrow::reader::ParquetErrorKind::InvalidInput(_))
    ));
    assert!(matches!(
        (meta.bloom_filter_loader(&[(0, 3)]))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_arrow::reader::ParquetErrorKind::InvalidInput(_))
    ));

    // Empty targets finish immediately with zero requests, then error on re-poll.
    let mut empty = meta.bloom_filter_loader(&[]).unwrap();
    let mut reqs = Vec::new();
    empty.drain_requests(&mut reqs);
    assert!(reqs.is_empty());
    assert!(empty.poll_filters().unwrap().unwrap().is_empty());
    assert!(empty.poll_filters().is_err());

    // Protocol errors in `complete`: unknown ID, wrong byte length (preserves
    // pending request), and duplicate completion.
    let mut loader = meta.bloom_filter_loader(&[(0, 1)]).unwrap();
    let mut reqs = Vec::new();
    loader.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 1);
    let req = &reqs[0];

    assert!(matches!(
        (loader.complete(RequestId::fresh(), Bytes::new()))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_arrow::reader::ParquetErrorKind::InvalidInput(_))
    ));
    let exact = Bytes::copy_from_slice(&file[req.range.start as usize..req.range.end as usize]);
    assert!(matches!(
        (loader.complete(req.id, exact.slice(..exact.len() - 1)))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_arrow::reader::ParquetErrorKind::InvalidInput(_))
    ));
    // Wrong length did not drop the pending request; valid completion still works.
    loader.complete(req.id, exact).unwrap();
    assert!(matches!(
        (loader.complete(req.id, Bytes::new()))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_arrow::reader::ParquetErrorKind::InvalidInput(_))
    ));
    let filters = loader.poll_filters().unwrap().unwrap();
    assert_eq!(filters.len(), 1);
    assert_eq!(filters[0].0, (0, 1));
}

#[test]
fn check_bloom_filter_matches_par1_writer_across_types_and_signed_zero() {
    use arrow_array::types::{ArrowPrimitiveType, Float16Type};
    use arrow_array::{FixedSizeBinaryArray, Float16Array, Float32Array, Float64Array};
    use par1_arrow::writer::{
        BloomFilterOptions, BloomFilterPosition, ColumnOptions, ParquetWriter, WriteOptions,
    };
    use par1_format::schema::ColumnPath;
    type F16 = <Float16Type as ArrowPrimitiveType>::Native;

    let schema = Arc::new(Schema::new(vec![
        Field::new("i32", DataType::Int32, false),
        Field::new("i64", DataType::Int64, false),
        Field::new("f32", DataType::Float32, false),
        Field::new("f64", DataType::Float64, false),
        Field::new("f16", DataType::Float16, false),
        Field::new("s", DataType::Utf8, false),
        Field::new("flba", DataType::FixedSizeBinary(4), false),
    ]));
    let bf = BloomFilterOptions::new().with_fpp(0.001).with_ndv(16);
    let options = WriteOptions::new()
        .with_bloom_filter_position(BloomFilterPosition::End)
        .with_column(
            ColumnPath::from("i32"),
            ColumnOptions::new().with_bloom_filter(Some(bf)),
        )
        .with_column(
            ColumnPath::from("i64"),
            ColumnOptions::new().with_bloom_filter(Some(bf)),
        )
        .with_column(
            ColumnPath::from("f32"),
            ColumnOptions::new().with_bloom_filter(Some(bf)),
        )
        .with_column(
            ColumnPath::from("f64"),
            ColumnOptions::new().with_bloom_filter(Some(bf)),
        )
        .with_column(
            ColumnPath::from("f16"),
            ColumnOptions::new().with_bloom_filter(Some(bf)),
        )
        .with_column(
            ColumnPath::from("s"),
            ColumnOptions::new().with_bloom_filter(Some(bf)),
        )
        .with_column(
            ColumnPath::from("flba"),
            ColumnOptions::new().with_bloom_filter(Some(bf)),
        );

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![10, 20])),
            Arc::new(Int64Array::from(vec![100, 200])),
            Arc::new(Float32Array::from(vec![-0.0_f32, 1.5_f32])),
            Arc::new(Float64Array::from(vec![-0.0_f64, 2.5_f64])),
            Arc::new(Float16Array::from(vec![F16::NEG_ZERO, F16::from_f32(3.5)])),
            Arc::new(StringArray::from(vec!["alpha", "beta"])),
            Arc::new(
                FixedSizeBinaryArray::try_from_iter(
                    [b"abcd".as_slice(), b"efgh".as_slice()].into_iter(),
                )
                .unwrap(),
            ),
        ],
    )
    .unwrap();

    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), options).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();

    let file = Bytes::from(out);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let targets: Vec<(usize, usize)> = (0..7).map(|c| (0, c)).collect();
    let mut reader = meta.bloom_filter_loader(&targets).unwrap();
    let (_, loaded) = drive_bloom_reader(&mut reader, &file);
    assert_eq!(loaded.len(), 7);
    let by_col: HashMap<usize, par1_format::bloom_filter::Sbbf> =
        loaded.into_iter().map(|((_, c), f)| (c, f)).collect();
    let ps = meta.parquet_schema();

    assert!(check_bloom_filter(&by_col[&0], &ScalarValue::Int32(20), ps.column(0)).unwrap());
    assert!(!check_bloom_filter(&by_col[&0], &ScalarValue::Int32(99), ps.column(0)).unwrap());

    assert!(check_bloom_filter(&by_col[&1], &ScalarValue::Int64(200), ps.column(1)).unwrap());
    assert!(!check_bloom_filter(&by_col[&1], &ScalarValue::Int64(999), ps.column(1)).unwrap());

    // Writer inserted -0.0; probing +0.0 hits via dual-probe and NaN returns Ok(true).
    assert!(check_bloom_filter(&by_col[&2], &ScalarValue::Float32(0.0), ps.column(2)).unwrap());
    assert!(
        check_bloom_filter(&by_col[&2], &ScalarValue::Float32(f32::NAN), ps.column(2)).unwrap()
    );
    assert!(!check_bloom_filter(&by_col[&2], &ScalarValue::Float32(9.25), ps.column(2)).unwrap());

    assert!(check_bloom_filter(&by_col[&3], &ScalarValue::Float64(0.0), ps.column(3)).unwrap());
    assert!(
        check_bloom_filter(&by_col[&3], &ScalarValue::Float64(f64::NAN), ps.column(3)).unwrap()
    );
    assert!(!check_bloom_filter(&by_col[&3], &ScalarValue::Float64(9.25), ps.column(3)).unwrap());

    assert!(check_bloom_filter(&by_col[&4], &ScalarValue::Float32(0.0), ps.column(4)).unwrap());
    assert!(
        check_bloom_filter(&by_col[&4], &ScalarValue::Float32(f32::NAN), ps.column(4)).unwrap()
    );
    assert!(!check_bloom_filter(&by_col[&4], &ScalarValue::Float32(9.25), ps.column(4)).unwrap());

    assert!(
        check_bloom_filter(
            &by_col[&5],
            &ScalarValue::Bytes(Bytes::from_static(b"alpha")),
            ps.column(5)
        )
        .unwrap()
    );
    assert!(
        !check_bloom_filter(
            &by_col[&5],
            &ScalarValue::Bytes(Bytes::from_static(b"gamma")),
            ps.column(5)
        )
        .unwrap()
    );

    assert!(
        check_bloom_filter(
            &by_col[&6],
            &ScalarValue::Bytes(Bytes::from_static(b"abcd")),
            ps.column(6)
        )
        .unwrap()
    );
    assert!(
        !check_bloom_filter(
            &by_col[&6],
            &ScalarValue::Bytes(Bytes::from_static(b"zzzz")),
            ps.column(6)
        )
        .unwrap()
    );
}

/// Writes a 2-row-group, multi-page Parquet file with page indexes using the
/// native `par1_arrow::writer::ParquetWriter` and returns the encoded bytes
/// together with the writer's `FileMetadata`.
fn write_indexed_two_rg_file() -> (Bytes, FileMetadata) {
    use par1_arrow::writer::{ParquetWriter as ArrowParquetWriter, StatisticsLevel, WriteOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Utf8, false),
    ]));
    let opts = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_rows(32)
        .with_max_row_group_rows(Some(128))
        .with_statistics(StatisticsLevel::Page);

    let mut buf = Vec::new();
    let mut writer = ArrowParquetWriter::try_new_with(&mut buf, Arc::clone(&schema), opts).unwrap();
    for rg in 0..2_i64 {
        let base = rg * 1000;
        let k: Int64Array = (0..128).map(|i| base + i).collect();
        let v: StringArray = (0..128).map(|i| Some(format!("row-{rg}-{i}"))).collect();
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(k), Arc::new(v)]).unwrap();
        writer.write(&batch).unwrap();
    }
    let meta = writer.finish().unwrap();
    (Bytes::from(buf), meta)
}

#[test]
fn parquet_file_open_sync_async_and_pull_driven_match() {
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    #[derive(Clone)]
    struct ReadyAsync(Bytes);
    impl AsyncReadAt for ReadyAsync {
        fn size(&self) -> IoFuture<u64> {
            Box::pin(std::future::ready(ReadAt::size(&self.0)))
        }
        fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
            Box::pin(std::future::ready(ReadAt::read_at(&self.0, range)))
        }
        fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
            let size = self.0.len() as u64;
            let start = size.saturating_sub(len);
            Some(Box::pin(std::future::ready(
                ReadAt::read_at(&self.0, start..size).map(|t| (size, t)),
            )))
        }
    }
    fn block_ready<F: Future>(fut: F) -> F::Output {
        let mut fut = pin!(fut);
        let mut cx = Context::from_waker(Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => out,
            Poll::Pending => panic!("unexpected Pending"),
        }
    }

    let (bytes, _) = write_indexed_two_rg_file();
    for policy in [
        PageIndexPolicy::Skip,
        PageIndexPolicy::Optional,
        PageIndexPolicy::Required,
    ] {
        let opts = OpenOptions::new().with_page_index(policy);
        let sync_file = ParquetFile::open(&bytes, opts.clone()).unwrap();
        let async_file = block_ready(ParquetFile::open_async(
            &ReadyAsync(bytes.clone()),
            opts.clone(),
        ))
        .unwrap();
        let mut reader = MetadataLoader::new(bytes.len() as u64, opts);
        let pull_file = drive(&mut reader, &bytes).unwrap();
        // One-shot contract: polling again after Ok(Some(_)) returns Err.
        assert!(reader.poll_metadata().is_err());

        for other in [&async_file, &pull_file] {
            assert_eq!(sync_file.arrow_schema(), other.arrow_schema());
            assert_eq!(sync_file.num_rows(), other.num_rows());
            assert_eq!(sync_file.num_row_groups(), other.num_row_groups());
            assert_eq!(sync_file.file_size(), other.file_size());
            assert_eq!(
                sync_file.page_index().is_some(),
                other.page_index().is_some()
            );
            if let (Some(a), Some(b)) = (sync_file.page_index(), other.page_index()) {
                for rg in 0..sync_file.num_row_groups() {
                    for leaf in 0..sync_file.parquet_schema().num_columns() {
                        assert_eq!(a.column_index(rg, leaf), b.column_index(rg, leaf));
                        assert_eq!(a.offset_index(rg, leaf), b.offset_index(rg, leaf));
                    }
                }
            }
        }
    }
}

#[test]
fn parquet_file_from_writer_metadata_avoids_footer_and_page_index_io() {
    use std::sync::Mutex;

    use par1_format::metadata::{PageIndexSet, PageIndexTable};

    struct RecordingSource {
        bytes: Bytes,
        ranges: Arc<Mutex<Vec<Range<u64>>>>,
    }
    impl ReadAt for RecordingSource {
        fn size(&self) -> std::io::Result<u64> {
            Ok(self.bytes.len() as u64)
        }
        fn read_at(&self, range: Range<u64>) -> std::io::Result<Bytes> {
            self.ranges.lock().unwrap().push(range.clone());
            self.bytes.read_at(range)
        }
    }

    let (bytes, writer_meta) = write_indexed_two_rg_file();
    assert!(!writer_meta.page_indexes().is_empty());

    // Dimension mismatch validation on `from_metadata`.
    let sample_ci = writer_meta
        .page_indexes()
        .column_indexes()
        .unwrap()
        .get(0, 0)
        .unwrap()
        .clone();
    let sample_oi = writer_meta
        .page_indexes()
        .offset_indexes()
        .unwrap()
        .get(0, 0)
        .unwrap()
        .clone();
    let bad_ci = PageIndexSet::new(
        Some(Arc::new(
            PageIndexTable::from_flat(2, vec![Some(sample_ci), None]).unwrap(),
        )),
        None,
    );
    let bad_meta = FileMetadata::new(Arc::clone(writer_meta.footer_ptr()), bad_ci);
    let err = ParquetFile::from_metadata(bad_meta, bytes.len() as u64, SchemaOptions::default())
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        par1_arrow::reader::ParquetErrorKind::InvalidInput(_)
    ));

    let bad_oi = PageIndexSet::new(
        None,
        Some(Arc::new(
            PageIndexTable::from_flat(1, vec![Some(sample_oi), None]).unwrap(),
        )),
    );
    let bad_meta = FileMetadata::new(Arc::clone(writer_meta.footer_ptr()), bad_oi);
    let err = ParquetFile::from_metadata(bad_meta, bytes.len() as u64, SchemaOptions::default())
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        par1_arrow::reader::ParquetErrorKind::InvalidInput(_)
    ));

    // Reuse writer `FileMetadata` directly without touching the file.
    let reused = ParquetFile::from_metadata(
        writer_meta.clone(),
        bytes.len() as u64,
        SchemaOptions::default(),
    )
    .unwrap();
    assert!(reused.page_index().is_some());

    // A `SharedPageIndex` handle remains valid after the `ParquetFile` and its
    // provider are dropped.
    let detached_ci = reused
        .page_index()
        .unwrap()
        .column_index(0, 0)
        .expect("writer wrote column index");
    let detached_oi = reused
        .page_index()
        .unwrap()
        .offset_index(1, 1)
        .expect("writer wrote offset index");
    let expected_pages = detached_ci.num_pages();
    assert_eq!(expected_pages, 4);

    // Compute exact forbidden footer and page-index byte ranges.
    let footer_start = bytes.len() as u64 - footer_len(&bytes);
    let mut index_ranges: Vec<Range<u64>> = Vec::new();
    let reused_footer = reused.footer().materialize().unwrap();
    for rg in reused_footer.row_groups() {
        for col in rg.chunks() {
            if let (Some(off), Some(len)) = (col.column_index_offset(), col.column_index_length()) {
                index_ranges.push(off as u64..off as u64 + len as u64);
            }
            if let (Some(off), Some(len)) = (col.offset_index_offset(), col.offset_index_length()) {
                index_ranges.push(off as u64..off as u64 + len as u64);
            }
        }
    }
    assert!(!index_ranges.is_empty());

    let filter = Filter::Pred {
        column: ColumnSelector::Name("k".into()),
        pred: Predicate::Range {
            lower: Some((ScalarValue::Int64(1040), true)),
            upper: Some((ScalarValue::Int64(1070), true)),
        },
        null_allowed: false,
    };
    let read_opts = ScanOptions::new()
        .with_filter(filter)
        .with_pruning(PruningOptions::ALL)
        .with_fetch_policy(FetchPolicy::FilterFirst);

    let recorded = Arc::new(Mutex::new(Vec::new()));
    let source = RecordingSource {
        bytes: bytes.clone(),
        ranges: Arc::clone(&recorded),
    };
    let reused_batches: Vec<RecordBatch> = reused
        .scan(read_opts.clone())
        .unwrap()
        .into_reader(source)
        .collect::<Result<_>>()
        .unwrap();

    // Handles obtained earlier remain valid after `reused` was moved and dropped.
    assert_eq!(detached_ci.num_pages(), expected_pages);
    assert_eq!(detached_oi.page_locations().len(), 4);

    // No read may overlap the footer or any page-index byte range.
    let seen = recorded.lock().unwrap();
    assert!(!seen.is_empty());
    for range in seen.iter() {
        assert!(
            range.end <= footer_start,
            "unexpected footer read {range:?} (footer starts at {footer_start})"
        );
        for idx in &index_ranges {
            let overlaps = range.start < idx.end && idx.start < range.end;
            assert!(
                !overlaps,
                "unexpected page-index read {range:?} overlapping {idx:?}"
            );
        }
    }

    // Output matches a fresh open from disk bytes.
    let fresh = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let fresh_batches: Vec<RecordBatch> = fresh
        .scan(read_opts)
        .unwrap()
        .into_reader(bytes)
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(reused_batches, fresh_batches);
    let total_rows: usize = reused_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 31);
}

#[test]
fn partial_page_index_provider_fetches_only_missing_kind_and_leaf_once() {
    let (bytes, writer_meta) = write_indexed_two_rg_file();
    let full =
        ParquetFile::from_metadata(writer_meta, bytes.len() as u64, SchemaOptions::default())
            .unwrap();
    let full_idx = full.page_index().unwrap();

    // Build a sparse external provider containing only (0, 0, ColumnIndex) and
    // (0, 1, OffsetIndex), omitting (0, 0, OffsetIndex), (0, 1, ColumnIndex),
    // and all of row group 1.
    #[derive(Debug)]
    struct SparseProvider {
        ci: HashMap<(usize, usize), SharedPageIndex<par1_format::metadata::ColumnIndex>>,
        oi: HashMap<(usize, usize), SharedPageIndex<par1_format::metadata::OffsetIndex>>,
    }
    impl PageIndexProvider for SparseProvider {
        fn has_column_indexes(&self) -> bool {
            !self.ci.is_empty()
        }
        fn has_offset_indexes(&self) -> bool {
            !self.oi.is_empty()
        }
        fn column_index(
            &self,
            row_group: usize,
            column: usize,
        ) -> Option<SharedPageIndex<par1_format::metadata::ColumnIndex>> {
            self.ci.get(&(row_group, column)).cloned()
        }
        fn offset_index(
            &self,
            row_group: usize,
            column: usize,
        ) -> Option<SharedPageIndex<par1_format::metadata::OffsetIndex>> {
            self.oi.get(&(row_group, column)).cloned()
        }
        fn memory_size(&self) -> usize {
            0
        }
    }
    let partial = SparseProvider {
        ci: HashMap::from([((0, 0), full_idx.column_index(0, 0).unwrap())]),
        oi: HashMap::from([((0, 1), full_idx.offset_index(0, 1).unwrap())]),
    };

    let file = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap()
    .with_page_index(Arc::new(partial));

    let opts = ScanOptions::new()
        .with_rows(Rows::row_groups([0, 0, 1]))
        .with_filter(Filter::Pred {
            column: ColumnSelector::Name("k".into()),
            pred: Predicate::Range {
                lower: Some((ScalarValue::Int64(40), true)),
                upper: Some((ScalarValue::Int64(1045), true)),
            },
            null_allowed: false,
        })
        .with_pruning(PruningOptions::ALL)
        .with_fetch_policy(FetchPolicy::FilterFirst);

    let mut decoder = file.scan(opts.clone()).unwrap();
    let mut idx_requests: Vec<(RangeKind, Option<u32>, Option<u32>)> = Vec::new();
    let mut batches = Vec::new();
    loop {
        match decoder.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => batches.push(batch),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                let mut reqs = Vec::new();
                decoder.drain_requests(&mut reqs);
                assert!(!reqs.is_empty());
                for req in reqs {
                    if matches!(req.kind, RangeKind::ColumnIndex | RangeKind::OffsetIndex) {
                        idx_requests.push((req.kind, req.row_group, req.column));
                    }
                    let start = usize::try_from(req.range.start).unwrap();
                    let end = usize::try_from(req.range.end).unwrap();
                    decoder.complete(req.id, bytes.slice(start..end)).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }

    // Already-cached keys must never be re-requested.
    assert!(
        !idx_requests.contains(&(RangeKind::ColumnIndex, Some(0), Some(0))),
        "cached (0, 0, ColumnIndex) was re-requested: {idx_requests:?}"
    );
    assert!(
        !idx_requests.contains(&(RangeKind::OffsetIndex, Some(0), Some(1))),
        "cached (0, 1, OffsetIndex) was re-requested: {idx_requests:?}"
    );
    // Missing (0, 0, OffsetIndex) must be fetched once, not twice across the
    // two visits to row group 0.
    let rg0_c0_oi = idx_requests
        .iter()
        .filter(|&&k| k == (RangeKind::OffsetIndex, Some(0), Some(0)))
        .count();
    assert_eq!(
        rg0_c0_oi, 1,
        "expected 1 fetch of (0,0) OffsetIndex: {idx_requests:?}"
    );
    // Row group 1 had no cached entries, so both column and offset indexes for
    // filter column 0 must be requested.
    assert!(idx_requests.contains(&(RangeKind::ColumnIndex, Some(1), Some(0))));
    assert!(idx_requests.contains(&(RangeKind::OffsetIndex, Some(1), Some(0))));

    // Decoded rows match a full-index scan.
    let expected: Vec<RecordBatch> = full
        .scan(opts)
        .unwrap()
        .into_reader(bytes)
        .collect::<Result<_>>()
        .unwrap();
    let got_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let exp_rows: usize = expected.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(got_rows, exp_rows);
    assert_eq!(got_rows, (128 - 40) * 2 + 46);
}

#[test]
fn reusing_parquet_file_on_replaced_or_truncated_source_fails() {
    let (v1, _) = write_indexed_two_rg_file();
    let file_v1 = ParquetFile::open(&v1, OpenOptions::default()).unwrap();

    // Truncated source: reading chunk ranges fails cleanly with an I/O error.
    let truncated = v1.slice(..v1.len() / 2);
    let err = file_v1
        .scan(ScanOptions::default())
        .unwrap()
        .into_reader(truncated)
        .collect::<Result<Vec<_>>>()
        .unwrap_err();
    assert!(matches!(
        err.kind(),
        par1_arrow::reader::ParquetErrorKind::Io(_)
    ));

    // Replaced same-length source with corrupted/different data bytes fails
    // rather than silently returning garbage.
    let mut replaced = vec![0xFFu8; v1.len()];
    replaced[..4].copy_from_slice(b"PAR1");
    let err = file_v1
        .scan(ScanOptions::default())
        .unwrap()
        .into_reader(Bytes::from(replaced))
        .collect::<Result<Vec<_>>>()
        .unwrap_err();
    assert!(!err.to_string().is_empty());
}

#[test]
fn page_index_loader_empty_duplicates_reverse_order_policies_and_tail_reuse() {
    use par1_format::metadata::decode_page_indexes;

    let (bytes, writer_meta) = write_indexed_two_rg_file();
    let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();

    // 1. Empty targets return empty index once, then error on second poll.
    let mut empty = file.page_index_loader(&[], IndexErrorPolicy::Fail).unwrap();
    let mut reqs = Vec::new();
    empty.drain_requests(&mut reqs);
    assert!(reqs.is_empty());
    let loaded = empty.poll_indexes().unwrap().unwrap();
    assert!(!loaded.has_column_indexes() && !loaded.has_offset_indexes());
    assert!(empty.poll_indexes().is_err());

    // 2. Duplicate targets + reverse-order responses + wrong-length protocol
    //    error (which preserves the pending request) match batch `decode_page_indexes`.
    let targets = [
        (1, 1, PageIndexKind::Offset),
        (0, 0, PageIndexKind::Column),
        (1, 0, PageIndexKind::Column),
        (0, 0, PageIndexKind::Column), // duplicate
        (0, 1, PageIndexKind::Offset),
        (0, 0, PageIndexKind::Offset),
        (1, 0, PageIndexKind::Offset),
        (1, 1, PageIndexKind::Column),
        (0, 1, PageIndexKind::Column),
    ];
    let mut reader = file
        .page_index_loader(&targets, IndexErrorPolicy::Fail)
        .unwrap();
    let mut reqs = Vec::new();
    reader.drain_requests(&mut reqs);
    assert_eq!(reqs.len(), 8);
    // Deliver responses in reverse order; inject a wrong-length error first.
    let first = &reqs[reqs.len() - 1];
    let exact = bytes.slice(first.range.start as usize..first.range.end as usize);
    assert!(matches!(
        reader
            .complete(first.id, exact.slice(..exact.len() - 1))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(par1_arrow::reader::ParquetErrorKind::InvalidInput(_))
    ));
    for req in reqs.iter().rev() {
        assert!(reader.poll_indexes().unwrap().is_none());
        let data = bytes.slice(req.range.start as usize..req.range.end as usize);
        reader.complete(req.id, data).unwrap();
    }
    let standalone = reader.poll_indexes().unwrap().unwrap();
    assert!(reader.poll_indexes().is_err());

    let materialized_footer = file.footer().materialize().unwrap();
    let batch_decoded = decode_page_indexes(&materialized_footer, &bytes, 0).unwrap();
    for rg in 0..2 {
        for leaf in 0..2 {
            assert_eq!(
                standalone.column_index(rg, leaf).as_deref(),
                batch_decoded.column_indexes().and_then(|t| t.get(rg, leaf))
            );
            assert_eq!(
                standalone.offset_index(rg, leaf).as_deref(),
                batch_decoded.offset_indexes().and_then(|t| t.get(rg, leaf))
            );
            assert_eq!(
                standalone.column_index(rg, leaf).as_deref(),
                writer_meta
                    .page_indexes()
                    .column_indexes()
                    .and_then(|t| t.get(rg, leaf))
            );
        }
    }

    // 3. Mixed ok + corrupt payload + I/O failure under `Fail` vs `SkipInvalid`,
    //    checking deterministic error ordering independent of arrival order.
    let subset = [
        (0, 0, PageIndexKind::Column),
        (0, 1, PageIndexKind::Column),
        (1, 0, PageIndexKind::Column),
        (1, 1, PageIndexKind::Column),
    ];
    let mut fail_msgs = Vec::new();
    for reverse in [false, true] {
        let mut r = file
            .page_index_loader(&subset, IndexErrorPolicy::Fail)
            .unwrap();
        let mut reqs = Vec::new();
        r.drain_requests(&mut reqs);
        assert_eq!(reqs.len(), 4);
        let order: Vec<usize> = if reverse {
            (0..reqs.len()).rev().collect()
        } else {
            (0..reqs.len()).collect()
        };
        for &i in &order {
            assert!(r.poll_indexes().unwrap().is_none());
            let req = &reqs[i];
            match (req.row_group, req.column) {
                (Some(0), Some(1)) => {
                    // Corrupt payload of exact length.
                    let len = (req.range.end - req.range.start) as usize;
                    r.complete(req.id, Bytes::from(vec![0xFFu8; len])).unwrap();
                }
                (Some(1), Some(0)) => {
                    r.fail(req.id, std::io::Error::other("injected io failure"));
                }
                _ => {
                    let data = bytes.slice(req.range.start as usize..req.range.end as usize);
                    r.complete(req.id, data).unwrap();
                }
            }
        }
        let err = r.poll_indexes().unwrap_err();
        assert!(err.to_string().contains("row group 0, column 1"), "{err}");
        assert!(r.poll_indexes().is_err());
        fail_msgs.push(err.to_string());
    }
    assert_eq!(fail_msgs[0], fail_msgs[1]);

    // Under `SkipInvalid`, the two valid targets survive and the corrupt/failed ones are omitted.
    let mut lenient = file
        .page_index_loader(&subset, IndexErrorPolicy::SkipInvalid)
        .unwrap();
    let mut reqs = Vec::new();
    lenient.drain_requests(&mut reqs);
    for req in reqs.iter().rev() {
        match (req.row_group, req.column) {
            (Some(0), Some(1)) => {
                let len = (req.range.end - req.range.start) as usize;
                lenient
                    .complete(req.id, Bytes::from(vec![0xFFu8; len]))
                    .unwrap();
            }
            (Some(1), Some(0)) => {
                lenient.fail(req.id, std::io::Error::other("injected io failure"));
            }
            _ => {
                let data = bytes.slice(req.range.start as usize..req.range.end as usize);
                lenient.complete(req.id, data).unwrap();
            }
        }
    }
    let partial = lenient.poll_indexes().unwrap().unwrap();
    assert!(lenient.poll_indexes().is_err());
    assert!(partial.column_index(0, 0).is_some());
    assert!(partial.column_index(0, 1).is_none());
    assert!(partial.column_index(1, 0).is_none());
    assert!(partial.column_index(1, 1).is_some());

    // 4. Tail reuse in `MetadataLoader`: passing a suffix large enough to cover
    //    footer + all page indexes completes with 0 extra I/O requests and
    //    matches standalone `PageIndexLoader`.
    let min_idx_start = materialized_footer
        .row_groups()
        .iter()
        .flat_map(|rg| rg.chunks())
        .flat_map(|c| [c.column_index_offset(), c.offset_index_offset()])
        .flatten()
        .min()
        .unwrap() as usize;
    let mut meta_reader = MetadataLoader::from_suffix(
        bytes.len() as u64,
        bytes.slice(min_idx_start..),
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let opened = meta_reader.poll_metadata().unwrap().unwrap();
    let mut extra = Vec::new();
    meta_reader.drain_requests(&mut extra);
    assert!(
        extra.is_empty(),
        "expected tail reuse with 0 extra reads: {extra:?}"
    );
    let opened_idx = opened.page_index().unwrap();
    for rg in 0..2 {
        for leaf in 0..2 {
            assert_eq!(
                opened_idx.column_index(rg, leaf),
                standalone.column_index(rg, leaf)
            );
            assert_eq!(
                opened_idx.offset_index(rg, leaf),
                standalone.offset_index(rg, leaf)
            );
        }
    }
}

#[test]
fn bloom_filter_loader_rejects_followup_bitset_crossing_next_structure_boundary() {
    use par1_format::bloom_filter::BloomFilterHeader;

    let base_file = bloom_test_file(par1_arrow::writer::BloomFilterPosition::End);
    let base_meta = ParquetFile::open(&base_file, OpenOptions::default()).unwrap();

    // Append a length-less Bloom header advertising a 1024-byte bitset at
    // `bloom_offset`, followed 64 bytes later by another column's recorded
    // structure offset (`next_offset < file_size`), with plenty of trailing
    // padding so `bloom_offset + header_len + 1024 < file_size` but `> next_offset`.
    let mut buf = base_file.to_vec();
    let bloom_offset = buf.len() as u64;
    let mut hdr = Vec::new();
    BloomFilterHeader::new(1024).encode(&mut hdr);
    assert!(hdr.len() < 64);
    buf.extend_from_slice(&hdr);
    buf.resize(bloom_offset as usize + 64, 0);
    let next_offset = buf.len() as u64;
    buf.resize(bloom_offset as usize + 2048, 0);
    let file_size = buf.len() as u64;

    let meta = edit_metadata(&base_meta, file_size, |rgs| {
        rgs[0]
            .column_mut(0)
            .set_bloom_filter_offset(Some(bloom_offset as i64));
        rgs[0].column_mut(0).set_bloom_filter_length(None);
        // Place column 1's bloom filter at `next_offset` to establish the next
        // structure boundary strictly below `file_size`.
        rgs[0]
            .column_mut(1)
            .set_bloom_filter_offset(Some(next_offset as i64));
        rgs[0].column_mut(1).set_bloom_filter_length(Some(32));
    });

    let mut reader = meta.bloom_filter_loader(&[(0, 0)]).unwrap();
    let (rounds, filters) = drive_bloom_reader(&mut reader, &buf);
    // Round 1 must be clamped to `bloom_offset..next_offset`, and round 2 must
    // NOT be issued because the 1024-byte bitset would cross `next_offset`.
    assert_eq!(rounds.len(), 1);
    assert_eq!(rounds[0][0].kind, RangeKind::BloomFilterHeader);
    assert_eq!(rounds[0][0].range, bloom_offset..next_offset);
    assert!(filters.is_empty());
    assert!(reader.poll_filters().is_err());
}

#[test]
fn sub_reader_failures_and_memory_accounting_in_file_decoder() {
    use par1_arrow::writer::{
        BloomFilterOptions, BloomFilterPosition, ParquetWriter as ArrowParquetWriter,
        StatisticsLevel, WriteOptions,
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Utf8, false),
    ]));
    let opts = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_rows(32)
        .with_max_row_group_rows(Some(128))
        .with_statistics(StatisticsLevel::Page)
        .with_bloom_filter_position(BloomFilterPosition::End)
        .with_bloom_filter(Some(
            BloomFilterOptions::new().with_fpp(0.001).with_ndv(500),
        ));
    let mut buf = Vec::new();
    let mut writer = ArrowParquetWriter::try_new_with(&mut buf, Arc::clone(&schema), opts).unwrap();
    for rg in 0..2_i64 {
        let base = rg * 1000;
        let k: Int64Array = (0..128).map(|i| base + i).collect();
        let v: StringArray = (0..128).map(|i| Some(format!("val-{rg}-{i}"))).collect();
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(k), Arc::new(v)]).unwrap();
        writer.write(&batch).unwrap();
    }
    writer.finish().unwrap();
    let bytes = Bytes::from(buf);

    // Strip `bloom_filter_length` so the parent `FileDecoder` must forward a
    // 2-round Bloom filter follow-up bitset request before yielding `NeedIo`.
    let base_file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
    let two_rtt_file = edit_metadata(&base_file, bytes.len() as u64, |rgs| {
        for rg in rgs {
            for col in 0..rg.num_columns() {
                rg.column_mut(col).set_bloom_filter_length(None);
            }
        }
    });

    let filter = Filter::Pred {
        column: ColumnSelector::Name("k".into()),
        pred: Predicate::Eq(ScalarValue::Int64(1042)),
        null_allowed: false,
    };
    let baseline: Vec<RecordBatch> = two_rtt_file
        .scan(
            ScanOptions::new()
                .with_filter(filter.clone())
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .unwrap()
        .into_reader(bytes.clone())
        .collect::<Result<_>>()
        .unwrap();

    // Case 1: Normal 2-RTT Bloom + lazy PageIndex through parent `ParquetScan`,
    // verifying `buffered_compressed_bytes == 0` during sub-reader stages and
    // exact `in_flight_request_bytes` accounting (no double counting).
    let mut dec = two_rtt_file
        .scan(
            ScanOptions::new()
                .with_filter(filter.clone())
                .with_pruning(PruningOptions::ALL)
                .with_fetch_policy(FetchPolicy::FilterFirst),
        )
        .unwrap();
    let mut saw_bloom_header = false;
    let mut saw_bloom_bitset = false;
    let mut saw_page_index = false;
    let mut got = Vec::new();
    loop {
        match dec.poll_batch().unwrap() {
            ScanPoll::Ready(b) => got.push(b),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                let mut reqs = Vec::new();
                dec.drain_requests(&mut reqs);
                assert!(!reqs.is_empty());
                let expected_in_flight: u64 =
                    reqs.iter().map(|r| r.range.end - r.range.start).sum();
                let is_aux = reqs.iter().all(|r| {
                    matches!(
                        r.kind,
                        RangeKind::BloomFilterHeader
                            | RangeKind::BloomFilterBitset
                            | RangeKind::ColumnIndex
                            | RangeKind::OffsetIndex
                    )
                });
                if is_aux {
                    let mem = dec.memory_usage();
                    assert_eq!(mem.buffered_compressed_bytes, 0);
                    assert_eq!(mem.in_flight_request_bytes, expected_in_flight);
                }
                for req in reqs {
                    match req.kind {
                        RangeKind::BloomFilterHeader => saw_bloom_header = true,
                        RangeKind::BloomFilterBitset => saw_bloom_bitset = true,
                        RangeKind::ColumnIndex | RangeKind::OffsetIndex => saw_page_index = true,
                        _ => {}
                    }
                    let data = bytes.slice(req.range.start as usize..req.range.end as usize);
                    dec.complete(req.id, data).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert!(saw_bloom_header && saw_bloom_bitset && saw_page_index);
    assert_eq!(got, baseline);

    // Case 2: Failing EVERY Bloom filter and PageIndex request still yields the
    // exact same rows as the pruning-disabled baseline.
    let mut dec_fail = two_rtt_file
        .scan(
            ScanOptions::new()
                .with_filter(filter)
                .with_pruning(PruningOptions::ALL)
                .with_fetch_policy(FetchPolicy::FilterFirst),
        )
        .unwrap();
    let mut got_after_failures = Vec::new();
    loop {
        match dec_fail.poll_batch().unwrap() {
            ScanPoll::Ready(b) => got_after_failures.push(b),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                let mut reqs = Vec::new();
                dec_fail.drain_requests(&mut reqs);
                assert!(!reqs.is_empty());
                for req in reqs {
                    if matches!(
                        req.kind,
                        RangeKind::BloomFilterHeader
                            | RangeKind::BloomFilterBitset
                            | RangeKind::ColumnIndex
                            | RangeKind::OffsetIndex
                    ) {
                        dec_fail.fail(req.id, std::io::Error::other("aux read failed"));
                    } else {
                        let data = bytes.slice(req.range.start as usize..req.range.end as usize);
                        dec_fail.complete(req.id, data).unwrap();
                    }
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(got_after_failures, baseline);
}

#[test]
fn lazy_footer_concurrent_projections_exact_chunk_counts_and_memory_release() {
    use par1_arrow::reader::{
        ColumnSelector, Columns, Filter, FooterMode, Predicate, ScalarValue, ScanOptions, ScanPoll,
    };
    use par1_arrow::writer::{BloomFilterOptions, ParquetWriter, StatisticsLevel, WriteOptions};

    // Wide 16-column, 4-row-group file with distinct RG key ranges, page indexes,
    // and bloom filters.
    let fields: Vec<Field> = (0..16)
        .map(|i| Field::new(format!("c{i}"), DataType::Int64, false))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let mut out = Vec::new();
    let write_opts = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_rows(16)
        .with_max_row_group_rows(Some(32))
        .with_statistics(StatisticsLevel::Page)
        .with_bloom_filter(Some(BloomFilterOptions::new()));
    let mut writer =
        ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), write_opts).unwrap();
    for rg in 0..4i64 {
        let base = rg * 1000;
        let cols: Vec<ArrayRef> = (0..16i64)
            .map(|c| {
                Arc::new(Int64Array::from_iter_values(
                    (0..32).map(|r| base + r + c * 10_000),
                )) as ArrayRef
            })
            .collect();
        writer
            .write(&RecordBatch::try_new(Arc::clone(&schema), cols).unwrap())
            .unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let bytes = Bytes::from(out);

    let eager_file = ParquetFile::open(&bytes, OpenOptions::new()).unwrap();

    // Open once in Lazy mode through a recording source to verify single footer read.
    struct OpenCountSource {
        bytes: Bytes,
        reads: std::sync::atomic::AtomicUsize,
    }
    impl ReadAt for OpenCountSource {
        fn size(&self) -> std::io::Result<u64> {
            Ok(self.bytes.len() as u64)
        }
        fn read_at(&self, range: Range<u64>) -> std::io::Result<Bytes> {
            self.reads
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.bytes.read_at(range)
        }
    }
    let open_src = OpenCountSource {
        bytes: bytes.clone(),
        reads: std::sync::atomic::AtomicUsize::new(0),
    };
    let lazy_file = ParquetFile::open(
        &open_src,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let open_reads = open_src.reads.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        open_reads <= 2,
        "expected single tail/footer open, got {open_reads}"
    );
    assert_eq!(lazy_file.footer().decoded_chunk_count(), Some(0));
    let base_file_mem = lazy_file.memory_size();

    // 1) Concurrent threads sharing one Lazy ParquetFile with distinct projections
    //    produce identical batches to Eager and never grow ParquetFile::memory_size().
    let queries = vec![
        ScanOptions::new().with_columns(Columns::names(["c0"])),
        ScanOptions::new().with_columns(Columns::names(["c7", "c15"])),
        ScanOptions::new().with_columns(Columns::none()),
        ScanOptions::new()
            .with_columns(Columns::names(["c3", "c12"]))
            .with_filter(Filter::Pred {
                column: ColumnSelector::Name("c0".into()),
                pred: Predicate::Range {
                    lower: Some((ScalarValue::Int64(2000), true)),
                    upper: Some((ScalarValue::Int64(3010), true)),
                },
                null_allowed: false,
            }),
    ];
    let handles: Vec<_> = queries
        .into_iter()
        .map(|opts| {
            let lf = lazy_file.clone();
            let ef = eager_file.clone();
            let src = bytes.clone();
            std::thread::spawn(move || {
                let got: Vec<RecordBatch> = lf
                    .scan(opts.clone())
                    .unwrap()
                    .into_reader(src.clone())
                    .collect::<Result<_>>()
                    .unwrap();
                let exp: Vec<RecordBatch> = ef
                    .scan(opts)
                    .unwrap()
                    .into_reader(src)
                    .collect::<Result<_>>()
                    .unwrap();
                assert_eq!(got, exp);
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(lazy_file.memory_size(), base_file_mem);

    // 2) Exact decoded_chunk_count checks on fresh Lazy ParquetFiles:
    //    (a) Columns::None unfiltered decodes 0 chunks.
    let lf_none = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let rows_none: usize = lf_none
        .scan(ScanOptions::new().with_columns(Columns::none()))
        .unwrap()
        .into_reader(bytes.clone())
        .map(|b| b.unwrap().num_rows())
        .sum();
    assert_eq!(rows_none, 128);
    assert_eq!(lf_none.footer().decoded_chunk_count(), Some(0));

    //    (b) Reading 1 column from 1 of 4 row groups decodes exactly 1 chunk.
    let lf_single = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let got_single: Vec<RecordBatch> = lf_single
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["c5"]))
                .with_rows(par1_arrow::reader::Rows::row_group(2)),
        )
        .unwrap()
        .into_reader(bytes.clone())
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(
        got_single.iter().map(RecordBatch::num_rows).sum::<usize>(),
        32
    );
    assert_eq!(lf_single.footer().decoded_chunk_count(), Some(1));

    //    (c) Stats-pruning filter on c0 (matches only RG 2 & 3) projecting c1:
    //        decodes c0 across all 4 RGs (4) + c1 only in surviving RGs 2 & 3 (2) = 6 chunks total.
    let lf_pruned = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let got_pruned: Vec<RecordBatch> = lf_pruned
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["c1"]))
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("c0".into()),
                    pred: Predicate::Range {
                        lower: Some((ScalarValue::Int64(2005), true)),
                        upper: None,
                    },
                    null_allowed: false,
                }),
        )
        .unwrap()
        .into_reader(bytes.clone())
        .collect::<Result<_>>()
        .unwrap();
    let exp_pruned: Vec<RecordBatch> = eager_file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["c1"]))
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("c0".into()),
                    pred: Predicate::Range {
                        lower: Some((ScalarValue::Int64(2005), true)),
                        upper: None,
                    },
                    null_allowed: false,
                }),
        )
        .unwrap()
        .into_reader(bytes.clone())
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(got_pruned, exp_pruned);
    assert_eq!(lf_pruned.footer().decoded_chunk_count(), Some(6));

    //    (d) OFFSET skipping RG 0 & 1 without filter decodes output chunk ONLY for RG 2 & 3 (2 chunks).
    let lf_offset = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let got_offset: Vec<RecordBatch> = lf_offset
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["c9"]))
                .with_offset(64)
                .with_limit(40),
        )
        .unwrap()
        .into_reader(bytes.clone())
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(
        got_offset.iter().map(RecordBatch::num_rows).sum::<usize>(),
        40
    );
    assert_eq!(lf_offset.footer().decoded_chunk_count(), Some(2));

    // 3) RG-end memory release via ParquetScan::poll_batch:
    //    decode_state_bytes returns to 0 after each completed or skipped RG.
    let lf_batch = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let mut dec = lf_batch
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["c2", "c8"]))
                .with_batch_size(32),
        )
        .unwrap();
    let mut total_rows = 0usize;
    loop {
        match dec.poll_batch().unwrap() {
            ScanPoll::Ready(batch) => {
                assert_eq!(batch.num_rows(), 32);
                total_rows += batch.num_rows();
            }
            ScanPoll::RowGroupSkipped { .. } => {
                assert_eq!(dec.memory_usage().decode_state_bytes, 0);
            }
            ScanPoll::NeedIo => {
                let mut reqs = Vec::new();
                dec.drain_requests(&mut reqs);
                for req in reqs {
                    dec.complete(
                        req.id,
                        bytes.slice(req.range.start as usize..req.range.end as usize),
                    )
                    .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(total_rows, 128);
    assert_eq!(dec.memory_usage().decode_state_bytes, 0);
    assert_eq!(lf_batch.footer().decoded_chunk_count(), Some(8));
    assert_eq!(lf_batch.memory_size(), base_file_mem);
}

#[test]
fn lazy_footer_corrupt_unused_column_error_timing() {
    use par1_arrow::reader::{
        ColumnSelector, Columns, Filter, FooterMode, Predicate, ScalarValue, ScanOptions, ScanPoll,
    };
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
        Field::new("bad_lazy_col", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from_iter_values(0..16)),
            Arc::new(Int64Array::from_iter_values(100..116)),
            Arc::new(Int64Array::from_iter_values(200..216)),
        ],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer =
        ParquetWriter::try_new_with(&mut out, schema, WriteOptions::new().with_dictionary(false))
            .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();

    // Corrupt column 2's CompressionCodec inside the footer body while keeping
    // Thrift struct framing intact: path_in_schema entry "bad_lazy_col" (len 12)
    // is immediately followed by field 4 (codec, delta 1 -> 0x15) and UNCOMPRESSED (0x00).
    let needle = b"\x0cbad_lazy_col\x15\x00";
    let pos = out
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("expected bad_lazy_col codec field in footer");
    out[pos + needle.len() - 1] = 0x7e;
    let corrupt_bytes = Bytes::from(out);

    // Eager mode rejects the corrupt column on open.
    assert!(ParquetFile::open(&corrupt_bytes, OpenOptions::new()).is_err());

    // Lazy mode opens cleanly.
    let lazy_file = ParquetFile::open(
        &corrupt_bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert_eq!(lazy_file.footer().decoded_chunk_count(), Some(0));

    // Reading only healthy columns (`a`, `b`) succeeds completely.
    let batches: Vec<RecordBatch> = lazy_file
        .scan(ScanOptions::new().with_columns(Columns::names(["a", "b"])))
        .unwrap()
        .into_reader(corrupt_bytes.clone())
        .collect::<Result<_>>()
        .unwrap();
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 16);
    assert_eq!(lazy_file.footer().decoded_chunk_count(), Some(2));

    // Projecting the corrupt column fails with (row group 0, column 2) BEFORE issuing I/O.
    let mut dec_proj = lazy_file
        .scan(ScanOptions::new().with_columns(Columns::names(["bad_lazy_col"])))
        .unwrap();
    let err = dec_proj.poll_batch().unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("row group 0") && msg.contains("column 2"),
        "{msg}"
    );
    let mut reqs = Vec::new();
    dec_proj.drain_requests(&mut reqs);
    assert!(reqs.is_empty(), "must fail before issuing data I/O");

    // Filtering on the corrupt column also fails before pruning or I/O.
    let mut dec_filt = lazy_file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["a"]))
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("bad_lazy_col".into()),
                    pred: Predicate::Eq(ScalarValue::Int64(999)),
                    null_allowed: false,
                }),
        )
        .unwrap();
    let err = match dec_filt.poll_batch() {
        Err(e) => e,
        Ok(ScanPoll::RowGroupSkipped { .. }) => {
            panic!("must not prune row group using corrupt chunk")
        }
        Ok(other) => panic!("expected error, got {other:?}"),
    };
    let msg = err.to_string();
    assert!(
        msg.contains("row group 0") && msg.contains("column 2"),
        "{msg}"
    );

    // Explicit materialization also fails naming (row group 0, column 2).
    let mat_err = lazy_file.footer().materialize().unwrap_err();
    let mat_msg = mat_err.to_string();
    assert!(
        mat_msg.contains("row group 0") && mat_msg.contains("column 2"),
        "{mat_msg}"
    );
}

#[test]
fn lazy_footer_page_index_preloading_and_lengthless_bloom_filters() {
    use par1_arrow::reader::{
        ColumnSelector, Columns, FooterMode, Predicate, ScalarValue, ScanOptions,
    };
    use par1_arrow::writer::{BloomFilterOptions, ParquetWriter, StatisticsLevel, WriteOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v1", DataType::Int64, false),
        Field::new("v2", DataType::Int64, false),
        Field::new("v3", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(16)
            .with_max_row_group_rows(Some(32))
            .with_statistics(StatisticsLevel::Page)
            .with_bloom_filter(Some(BloomFilterOptions::new())),
    )
    .unwrap();
    for rg in 0..2i64 {
        let base = rg * 100;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values((0..32).map(|i| base + i * 2))),
                Arc::new(Int64Array::from_iter_values(0..32)),
                Arc::new(Int64Array::from_iter_values(100..132)),
                Arc::new(Int64Array::from_iter_values(200..232)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush_row_group().unwrap();
    }
    writer.finish().unwrap();
    let bytes = Bytes::from(out);

    // 1) Lazy + PageIndexPolicy::{Optional, Required}: preloads page indexes
    //    matching Eager while decoding ZERO ColumnChunkMetadata entries!
    let eager_req = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    for policy in [PageIndexPolicy::Optional, PageIndexPolicy::Required] {
        let lazy_pi = ParquetFile::open(
            &bytes,
            OpenOptions::new()
                .with_footer_mode(FooterMode::Lazy)
                .with_page_index(policy),
        )
        .unwrap();
        assert_eq!(lazy_pi.footer().decoded_chunk_count(), Some(0));
        let eager_idx = eager_req.page_index().unwrap();
        let lazy_idx = lazy_pi.page_index().unwrap();
        for rg in 0..2 {
            for col in 0..4 {
                assert_eq!(
                    lazy_idx.column_index(rg, col),
                    eager_idx.column_index(rg, col)
                );
                assert_eq!(
                    lazy_idx.offset_index(rg, col),
                    eager_idx.offset_index(rg, col)
                );
            }
        }
    }

    // 2) Length-less Bloom filter under FooterMode::Lazy:
    //    strip `bloom_filter_length` from all chunks and re-frame footer.
    let mut footer = eager_req.footer().materialize().unwrap().as_ref().clone();
    let mut rgs = footer.row_groups().to_vec();
    for rg in &mut rgs {
        for col in 0..4 {
            rg.column_mut(col).set_bloom_filter_length(None);
        }
    }
    footer.set_row_groups(rgs.into());
    let old_footer_total = footer_len(&bytes) as usize;
    let mut stripped = bytes[..bytes.len() - old_footer_total].to_vec();
    par1_format::metadata::encode_footer(
        &mut stripped,
        footer.properties(),
        footer.schema(),
        footer.row_groups(),
        true,
    )
    .unwrap();
    let stripped = Bytes::from(stripped);

    let eager_bf = ParquetFile::open(&stripped, OpenOptions::new()).unwrap();
    let lazy_bf = ParquetFile::open(
        &stripped,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert_eq!(lazy_bf.footer().decoded_chunk_count(), Some(0));
    let mem_before_bloom = lazy_bf.memory_size();

    // Filter for odd value `11` (in stats range [0, 62] of RG 0, absent from Bloom filter!).
    let opts = ScanOptions::new()
        .with_columns(Columns::names(["v1"]))
        .with_filter(Filter::Pred {
            column: ColumnSelector::Name("k".into()),
            pred: Predicate::Eq(ScalarValue::Int64(11)),
            null_allowed: false,
        });
    let eager_reader = eager_bf
        .scan(opts.clone())
        .unwrap()
        .into_reader(stripped.clone());
    let eager_rows: usize = eager_reader.map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(eager_rows, 0);

    let lazy_bf_clone = lazy_bf.clone();
    let lazy_reader = lazy_bf_clone
        .scan(opts.clone())
        .unwrap()
        .into_reader(stripped.clone());
    let lazy_rows: usize = lazy_reader.map(|b| b.unwrap().num_rows()).sum();
    assert_eq!(lazy_rows, 0);

    // Building the lazy structure-offset table scanned offsets without decoding
    // unprojected columns `v1`, `v2`, `v3`: only `k` across 2 RGs was decoded!
    assert_eq!(lazy_bf.footer().decoded_chunk_count(), Some(2));
    let mem_after_first = lazy_bf.memory_size();
    assert!(
        mem_after_first > mem_before_bloom,
        "shared bloom structure offset table should be populated once on first use"
    );

    // Re-running on another clone reuses the shared OnceLock offset table without growing memory.
    let lazy_reader2 = lazy_bf.scan(opts).unwrap().into_reader(stripped);
    assert_eq!(
        lazy_reader2.map(|b| b.unwrap().num_rows()).sum::<usize>(),
        0
    );
    assert_eq!(lazy_bf.memory_size(), mem_after_first);
}

#[test]
fn parquet_footer_open_and_from_footer_preserves_embedded_arrow_schema() {
    let batch = wide_batch(40);
    let bytes = arrow_rs_file(&batch, 20, None);

    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer_opts = FooterOptions::new().with_footer_mode(mode);
        let footer = ParquetFooter::open(&bytes, footer_opts.clone()).unwrap();
        assert_eq!(footer.is_lazy(), mode == FooterMode::Lazy);
        assert_eq!(footer.as_decoded().is_some(), mode == FooterMode::Eager);
        assert_eq!(footer.num_rows(), 40);
        assert_eq!(footer.num_row_groups(), 2);
        assert_eq!(footer.file_size(), bytes.len() as u64);

        let via_open =
            ParquetFile::open(&bytes, OpenOptions::new().with_footer(footer_opts)).unwrap();
        let via_footer =
            ParquetFile::from_footer(footer.clone(), SchemaOptions::default()).unwrap();

        assert_eq!(via_footer.arrow_schema(), via_open.arrow_schema());
        assert_eq!(via_footer.arrow_schema().fields(), batch.schema().fields());
        assert_eq!(
            via_footer.arrow_schema().field(2).data_type(),
            &DataType::LargeUtf8
        );
        assert!(matches!(
            via_footer.arrow_schema().field(4).data_type(),
            DataType::Dictionary(_, _)
        ));
        assert_eq!(via_footer.num_rows(), 40);
        assert_eq!(via_footer.num_row_groups(), 2);
        assert_eq!(via_footer.num_columns(), footer.num_columns());
        assert_eq!(via_footer.properties(), footer.properties());
        assert_eq!(via_footer.footer().is_lazy(), mode == FooterMode::Lazy);
        if mode == FooterMode::Eager {
            assert!(Arc::ptr_eq(
                &via_footer.footer().materialize().unwrap(),
                &footer.materialize().unwrap()
            ));
        }

        let no_hints = ParquetFile::from_footer(
            footer.clone(),
            SchemaOptions::new().with_use_embedded_arrow_schema(false),
        )
        .unwrap();
        assert_eq!(
            no_hints.arrow_schema().field(2).data_type(),
            &DataType::Utf8
        );

        let read_batches: Vec<RecordBatch> = via_footer
            .scan(ScanOptions::default())
            .unwrap()
            .into_reader(bytes.clone())
            .collect::<Result<_>>()
            .unwrap();
        let total_rows: usize = read_batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(total_rows, 40);
        assert_eq!(read_batches[0].schema_ref(), via_footer.arrow_schema());

        let mut reader = ParquetFile::metadata_loader_from_suffix(
            bytes.len() as u64,
            bytes.clone(),
            OpenOptions::new().with_footer(FooterOptions::new().with_footer_mode(mode)),
        )
        .unwrap();
        let via_reader = reader.poll_metadata().unwrap().unwrap();
        assert_eq!(via_reader.arrow_schema(), via_footer.arrow_schema());
    }
}

#[test]
fn parquet_file_bidirectional_column_and_row_group_lookup() {
    let batch = wide_batch(40);
    let bytes = arrow_rs_file(&batch, 20, None);

    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let file = ParquetFile::open(&bytes, OpenOptions::new().with_footer_mode(mode)).unwrap();
        assert_eq!(file.num_row_groups(), 2);
        assert_eq!(file.columns().count(), file.num_columns());
        assert_eq!(file.row_groups().count(), file.num_row_groups());

        for name in ["id", "name", "large", "ts", "dict"] {
            let col_handle = file.column(name).unwrap();
            assert_eq!(col_handle.num_row_groups(), file.num_row_groups());
            for rg in 0..file.num_row_groups() {
                let via_column = col_handle.chunk(rg).unwrap();
                let via_row_group = file.row_group(rg).unwrap().column(name).unwrap();
                assert_eq!(via_column, via_row_group);
                assert_eq!(
                    via_column,
                    file.footer().column(name).unwrap().chunk(rg).unwrap()
                );
                assert_eq!(
                    via_row_group,
                    file.footer().row_group(rg).unwrap().column(name).unwrap()
                );
            }
        }

        for rg in 0..file.num_row_groups() {
            let rg_handle = file.row_group(rg).unwrap();
            assert_eq!(rg_handle.index(), rg);
            assert_eq!(rg_handle.num_columns(), file.num_columns());
            for leaf in 0..file.num_columns() {
                let sel = ColumnSelector::leaf(leaf);
                assert_eq!(
                    file.column(sel.clone()).unwrap().chunk(rg).unwrap(),
                    rg_handle.column(sel).unwrap()
                );
            }
            let nested = ColumnSelector::path(["st", "a"]);
            assert_eq!(
                file.column(nested.clone()).unwrap().chunk(rg).unwrap(),
                rg_handle.column(nested).unwrap()
            );
        }

        assert!(file.row_group(file.num_row_groups()).is_err());
        assert!(file.column("missing_col").is_err());
        assert!(file.row_group(0).unwrap().column("missing_col").is_err());
    }
}
