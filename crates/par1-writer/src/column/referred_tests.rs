//! Uncompressed pages whose values are referred to in the input arrays:
//! the files, size estimates and errors are those of copying the values, and
//! the input is released once the row group is written.

use std::io::Write;
use std::sync::Arc;

use arrow_array::types::Float16Type;
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BooleanArray, FixedSizeBinaryArray, Float16Array,
    Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch, TimestampMicrosecondArray,
    UInt64Array,
};
use arrow_buffer::Buffer;
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::page::{REFER_VALUES, REFERRED_PAGES};
use crate::options::{DataPageVersion, WriteOptions};
use crate::{Encoding, ParquetWriter, test_input};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("i32", DataType::Int32, false),
        Field::new("i64", DataType::Int64, true),
        Field::new("u64", DataType::UInt64, false),
        Field::new("f32", DataType::Float32, false),
        Field::new("f64", DataType::Float64, true),
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("fsb", DataType::FixedSizeBinary(16), false),
        Field::new("f16", DataType::Float16, false),
        Field::new("b", DataType::Boolean, false),
        Field::new("nulls", DataType::Int64, true),
        Field::new("few", DataType::Int64, false),
    ]))
}

/// An array of `n` random values of `field`, as a slice at a non-zero
/// offset of a longer array when `pre` or `post` are.
fn array(rng: &mut Rng, field: &Field, n: usize, pre: usize, post: usize) -> ArrayRef {
    let len = pre + n + post;
    let array: ArrayRef = match (field.name().as_str(), field.data_type()) {
        (_, DataType::Int32) => Arc::new(Int32Array::from_iter_values(
            (0..len).map(|_| rng.next() as i32),
        )),
        ("nulls", _) => Arc::new(Int64Array::from_iter(
            (0..len).map(|_| (rng.below(10) != 0).then(|| rng.next() as i64)),
        )),
        ("few", _) => Arc::new(Int64Array::from_iter_values(
            (0..len).map(|_| rng.below(50) as i64),
        )),
        (_, DataType::Int64) => Arc::new(Int64Array::from_iter_values(
            (0..len).map(|_| rng.next() as i64),
        )),
        (_, DataType::UInt64) => {
            Arc::new(UInt64Array::from_iter_values((0..len).map(|_| rng.next())))
        }
        (_, DataType::Float32) => {
            Arc::new(Float32Array::from_iter_values((0..len).map(
                |_| match rng.below(100) {
                    0 => f32::NAN,
                    _ => f32::from_bits(rng.next() as u32 & 0xBFFF_FFFF),
                },
            )))
        }
        (_, DataType::Float64) => Arc::new(Float64Array::from_iter_values(
            (0..len).map(|_| rng.next() as f64 / 7.0 - 1e18),
        )),
        (_, DataType::Timestamp(..)) => Arc::new(TimestampMicrosecondArray::from_iter_values(
            (0..len).map(|_| rng.below(1 << 50) as i64),
        )),
        (_, DataType::FixedSizeBinary(_)) => {
            let bytes: Vec<u8> = (0..len * 2)
                .flat_map(|_| rng.next().to_le_bytes())
                .collect();
            Arc::new(FixedSizeBinaryArray::new(16, Buffer::from(bytes), None))
        }
        (_, DataType::Float16) => Arc::new(Float16Array::from_iter_values((0..len).map(|_| {
            <Float16Type as ArrowPrimitiveType>::Native::from_bits(rng.next() as u16 & 0xBFFF)
        }))),
        (_, DataType::Boolean) => Arc::new(BooleanArray::from_iter(
            (0..len).map(|_| Some(rng.below(2) == 0)),
        )),
        (_, other) => unreachable!("{other}"),
    };

    array.slice(pre, n)
}

/// Batches of many sizes, so that pages start and end inside batches and
/// span several; some are slices of longer arrays, at offsets that keep
/// most of the array or only a small part.
fn batches(schema: &SchemaRef) -> Vec<RecordBatch> {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let sizes = [
        50_000, 41_000, 3_000, 1, 20_000, 77_784, 9_999, 120_000, 600_000, 500, 64_000, 7,
    ];

    sizes
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            let (pre, post) = match i % 4 {
                0 => (0, 0),
                1 => (13, 5),
                2 => (0, 3 * n),
                _ => (2 * n, 1),
            };
            let columns = schema
                .fields()
                .iter()
                .map(|f| array(&mut rng, f, n, pre, post))
                .collect();
            RecordBatch::try_new(Arc::clone(schema), columns).unwrap()
        })
        .collect()
}

/// What a caller sees of the writer after each call.
#[derive(Debug, PartialEq)]
struct Observed {
    rows: usize,
    in_progress: usize,
    memory: usize,
    written: u64,
    row_groups: usize,
}

/// Writes `batches` with `props`, referring to input values if `refer`, and
/// returns the file, what was observed after each batch and the number of
/// pages that referred to input values.
fn write(
    batches: &[RecordBatch],
    props: &WriteOptions,
    refer: bool,
) -> (Bytes, Vec<Observed>, usize) {
    REFER_VALUES.set(refer);
    REFERRED_PAGES.set(0);
    let schema = batches[0].schema();
    let mut writer =
        ParquetWriter::try_new_with(Vec::new(), test_input::schema(&schema), props.clone())
            .unwrap();
    let mut observed = vec![];

    for batch in batches {
        writer
            .write_leaves(batch.num_rows(), &test_input::batch_leaves(batch))
            .unwrap();
        let metrics = writer.metrics();
        observed.push(Observed {
            rows: metrics.buffered_rows,
            in_progress: metrics.estimated_row_group_bytes,
            memory: metrics.memory_bytes,
            written: metrics.bytes_written,
            row_groups: metrics.row_groups_written,
        });
    }

    let (_, file) = writer.finish_into_inner().unwrap();
    let file = Bytes::from(file);
    REFER_VALUES.set(true);
    (file, observed, REFERRED_PAGES.get())
}

#[test]
fn files_and_estimates_are_those_of_copied_values() {
    let schema = schema();
    let batches = batches(&schema);
    let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut configs = vec![];

    for version in [DataPageVersion::V1, DataPageVersion::V2] {
        for checksum in [false, true] {
            let base = || {
                WriteOptions::new()
                    .with_data_page_version(version)
                    .with_page_checksums(checksum)
            };
            configs.push(base());
            configs.push(base().with_encoding(Encoding::PLAIN));
            configs.push(base().with_max_row_group_rows(Some(70_000)));
            configs.push(
                base()
                    .with_max_row_group_rows(None)
                    .with_max_row_group_bytes(Some(8 << 20))
                    .with_dictionary(false)
                    .with_encoding(Encoding::PLAIN),
            );
            // Boolean pages reach the size that is referred to.
            configs.push(
                base()
                    .with_data_page_rows(300_000)
                    .with_data_page_bytes(4 << 20)
                    .with_dictionary(false),
            );
        }
    }

    for props in &configs {
        let ctx = format!(
            "{:?} checksum {} rows {:?} bytes {:?} page rows {}",
            props.data_page_version(),
            props.page_checksums(),
            props.max_row_group_rows(),
            props.max_row_group_bytes(),
            props.data_page_rows(),
        );
        let (copied, copied_observed, none) = write(&batches, props, false);
        let (file, observed, referred) = write(&batches, props, true);
        assert_eq!(none, 0, "{ctx}");
        assert!(referred > 0, "{ctx}");
        assert!(file == copied, "{ctx}");
        assert_eq!(observed, copied_observed, "{ctx}");

        // With checksums, `parquet`'s `crc` feature verifies them.
        let read: usize = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .build()
            .unwrap()
            .map(|b| b.unwrap().num_rows())
            .sum();
        assert_eq!(read, rows, "{ctx}");
    }
}

fn int64_batch(array: Int64Array) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    RecordBatch::try_new(schema, vec![Arc::new(array)]).unwrap()
}

/// Uncompressed, `PLAIN` pages of 20,000 rows.
fn plain_props() -> WriteOptions {
    WriteOptions::new()
        .with_dictionary(false)
        .with_max_row_group_rows(Some(60_000))
}

#[test]
fn input_is_released_when_its_row_group_is_written() {
    let array = Int64Array::from_iter_values((0..100_000).map(|i| i * 7919));
    let buffer = array.values().inner().clone();
    let batch = int64_batch(array);
    let mut writer = ParquetWriter::try_new_with(
        Vec::new(),
        test_input::schema(&batch.schema()),
        plain_props(),
    )
    .unwrap();
    assert_eq!(buffer.strong_count(), 2);

    // Rows 0..60,000 were written as the first row group; the second holds
    // two pages of the batch.
    writer
        .write_leaves(batch.num_rows(), &test_input::batch_leaves(&batch))
        .unwrap();
    assert_eq!(writer.row_groups().len(), 1);
    assert_eq!(buffer.strong_count(), 3);
    drop(batch);
    assert_eq!(buffer.strong_count(), 2);
    writer.flush_row_group().unwrap();
    assert_eq!(buffer.strong_count(), 1);
    writer.finish().unwrap();
}

#[test]
fn chunks_keep_their_input_until_recycled_or_dropped() {
    let array = Int64Array::from_iter_values((0..50_000).map(|i| i * 31));
    let buffer = array.values().inner().clone();
    let batch = int64_batch(array);
    let mut writer = ParquetWriter::try_new_with(
        Vec::new(),
        test_input::schema(&batch.schema()),
        plain_props(),
    )
    .unwrap();
    let mut encoders = writer.column_encoders().unwrap();
    let field = batch.schema().field(0).clone();
    let leaves = test_input::leaves(&field, batch.column(0));
    drop(batch);

    for recycle in [true, false] {
        encoders[0].write(&leaves[0]).unwrap();
        let mut chunk = encoders[0].finish_chunk().unwrap();
        // The leaf, and the chunk's pages of 20,000, 20,000 and 10,000 rows
        assert_eq!(buffer.strong_count(), 2);
        writer
            .write_row_group(std::slice::from_mut(&mut chunk))
            .unwrap();
        assert_eq!(buffer.strong_count(), 2);

        match recycle {
            true => encoders[0].recycle(chunk),
            false => drop(chunk),
        }

        assert_eq!(buffer.strong_count(), 2);
    }

    writer.finish().unwrap();
}

#[test]
fn small_slices_of_large_arrays_are_copied() {
    let array = Int64Array::from_iter_values((0..300_000).map(|i| i * 3));
    let buffer = array.values().inner().clone();

    for (offset, len, referred) in [(0, 100_000, false), (10, 200_000, true)] {
        let batch = int64_batch(array.slice(offset, len));
        let props = WriteOptions::new().with_dictionary(false);
        let mut writer =
            ParquetWriter::try_new_with(Vec::new(), test_input::schema(&batch.schema()), props)
                .unwrap();
        writer
            .write_leaves(batch.num_rows(), &test_input::batch_leaves(&batch))
            .unwrap();
        drop(batch);
        let expected = if referred { 3 } else { 2 };
        assert_eq!(buffer.strong_count(), expected, "{offset} {len}");
        writer.finish().unwrap();
        assert_eq!(buffer.strong_count(), 2);
    }
}

#[test]
fn boolean_pages_are_referred_from_byte_boundaries() {
    let array: BooleanArray = (0..1_000_000).map(|i| Some(i % 3 == 0)).collect();
    let buffer = array.values().inner().clone();
    let schema = Arc::new(Schema::new(vec![Field::new("b", DataType::Boolean, false)]));
    let props = WriteOptions::new()
        .with_data_page_rows(300_000)
        .with_data_page_bytes(4 << 20)
        .with_dictionary(false);

    // At offset 4, no page starts at a byte of the buffer; 300,000 values
    // cover less than half of it.
    for (offset, len, referred) in [(0, 900_000, 3), (4, 900_000, 0), (0, 300_000, 0)] {
        let column = Arc::new(array.slice(offset, len));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
        let mut writer =
            ParquetWriter::try_new_with(Vec::new(), test_input::schema(&schema), props.clone())
                .unwrap();
        writer
            .write_leaves(batch.num_rows(), &test_input::batch_leaves(&batch))
            .unwrap();
        drop(batch);
        assert_eq!(
            buffer.strong_count(),
            2 + usize::from(referred > 0),
            "{offset} {len}"
        );
        writer.finish().unwrap();
        assert_eq!(buffer.strong_count(), 2);
    }
}

/// Takes `limit` bytes, then fails.
struct Limited {
    out: Vec<u8>,
    limit: usize,
}

impl Write for Limited {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = buf.len().min(self.limit - self.out.len());

        if n == 0 && !buf.is_empty() {
            return Err(std::io::Error::other("sink full"));
        }

        self.out.extend_from_slice(&buf[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// What the writer and the sink hold after a write to a sink that fails
/// after `limit` bytes.
fn fail_after(batches: &[RecordBatch], limit: usize, refer: bool) -> (Vec<bool>, u64, Vec<u8>) {
    REFER_VALUES.set(refer);
    let mut sink = Limited { out: vec![], limit };
    let mut writer = ParquetWriter::try_new_with(
        &mut sink,
        test_input::schema(&batches[0].schema()),
        plain_props(),
    )
    .unwrap();
    let mut results: Vec<bool> = batches
        .iter()
        .map(|b| {
            writer
                .write_leaves(b.num_rows(), &test_input::batch_leaves(b))
                .is_ok()
        })
        .collect();
    results.push(writer.flush_row_group().is_ok());
    let written_before_finish = writer.metrics().bytes_written;
    results.push(writer.finish().is_ok());
    let out = sink.out;
    REFER_VALUES.set(true);
    (results, written_before_finish, out)
}

#[test]
fn failing_sinks_end_as_with_copied_values() {
    let schema = schema();
    let batches = &batches(&schema)[..8];
    let (file, _, _) = write(batches, &plain_props(), true);

    for limit in (0..file.len())
        .step_by(file.len() / 23)
        .chain([4, file.len() - 1])
    {
        let copied = fail_after(batches, limit, false);
        let referred = fail_after(batches, limit, true);
        assert!(copied == referred, "{limit}");
        assert!(!referred.0.iter().all(|ok| *ok), "{limit}");
    }

    // A chunk whose append failed is marked appended and keeps its input
    // until recycled.
    let array = Int64Array::from_iter_values((0..50_000).map(|i| i * 31));
    let buffer = array.values().inner().clone();
    let batch = int64_batch(array);
    let sink = Limited {
        out: vec![],
        limit: 1000,
    };
    let mut writer =
        ParquetWriter::try_new_with(sink, test_input::schema(&batch.schema()), plain_props())
            .unwrap();
    let mut encoders = writer.column_encoders().unwrap();
    let field = batch.schema().field(0).clone();
    let leaves = test_input::leaves(&field, batch.column(0));
    drop((batch, field));
    let mut rg = writer.begin_row_group().unwrap();
    encoders[0].write(&leaves[0]).unwrap();
    drop(leaves);
    let mut chunk = encoders[0].finish_chunk().unwrap();
    assert!(rg.append(&mut chunk).is_err());
    assert!(chunk.close_result().is_none());
    assert!(rg.append(&mut chunk).is_err());
    assert_eq!(buffer.strong_count(), 2);
    encoders[0].recycle(chunk);
    assert_eq!(buffer.strong_count(), 1);
    assert!(rg.finish().is_err());
}
