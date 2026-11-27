//! Sizes past 32 bits: `LargeBinary` / `LargeUtf8`
//! arrays whose null slots span more than 4 GiB of (lazily allocated, never
//! touched) data, so that the valid values of a step do not fit `u32`
//! offsets, and (ignored by default, ~5 GB of disk) a file whose last row
//! groups lie past 4 GiB.

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use bytes::Bytes;
use parquet::arrow::arrow_reader::{
    ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection, RowSelector,
};
use parquet::file::metadata::PageIndexPolicy;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};

const GAP: usize = (4 << 30) + 12345;

/// Rows: `head` valid values, one null slot of `GAP` bytes, `tail` valid
/// values, as a `LargeBinary` or `LargeUtf8` array, and the same rows built
/// compactly.
fn gapped(utf8: bool, head: &[&[u8]], tail: &[&[u8]], split: bool) -> (ArrayRef, ArrayRef) {
    let total: usize = head.iter().chain(tail).map(|v| v.len()).sum::<usize>() + GAP;

    // Zeroed and lazily mapped: only the pages written below are touched
    let mut data = vec![0u8; total];
    let mut offsets = vec![0i64];
    let mut at = 0;
    let mut valid = vec![];
    for v in head {
        data[at..at + v.len()].copy_from_slice(v);
        at += v.len();
        offsets.push(at as i64);
        valid.push(true);
    }

    // One null slot of `GAP` bytes, or two of half that, each shorter than
    // `u32::MAX` bytes
    let gaps: &[usize] = if split {
        &[GAP / 2, GAP - GAP / 2]
    } else {
        &[GAP]
    };

    for g in gaps {
        at += g;
        offsets.push(at as i64);
        valid.push(false);
    }

    for v in tail {
        data[at..at + v.len()].copy_from_slice(v);
        at += v.len();
        offsets.push(at as i64);
        valid.push(true);
    }

    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    let nulls = Some(NullBuffer::from(valid));
    let values = Buffer::from_vec(data);
    let compact: Vec<Option<&[u8]>> = head
        .iter()
        .map(|v| Some(*v))
        .chain(std::iter::repeat_n(None, if split { 2 } else { 1 }))
        .chain(tail.iter().map(|v| Some(*v)))
        .collect();

    if utf8 {
        // SAFETY: the values are ASCII, the gap zeros; offsets are valid
        let a = unsafe { LargeStringArray::new_unchecked(offsets, values, nulls) };
        let c: LargeStringArray = compact
            .iter()
            .map(|v| v.map(|v| std::str::from_utf8(v).unwrap()))
            .collect();

        (Arc::new(a), Arc::new(c))
    } else {
        let a = LargeBinaryArray::try_new(offsets, values, nulls).unwrap();
        (Arc::new(a), Arc::new(LargeBinaryArray::from(compact)))
    }
}

fn write(schema: &SchemaRef, col: ArrayRef, props: WriterProperties, ctx: &str) -> Bytes {
    let batch = RecordBatch::try_new(Arc::clone(schema), vec![col]).unwrap();
    let mut out = Vec::new();
    let mut w =
        par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(schema), Some(props)).unwrap();
    w.write(&batch).unwrap_or_else(|e| panic!("{ctx}: {e}"));

    // Sliced so that the values start past 4 GiB
    w.write(&batch.slice(batch.num_rows() - 3, 3)).unwrap();
    w.close().unwrap();
    Bytes::from(out)
}

/// Two null slots of about 2 GiB each: a step's valid values do not fit
/// `u32` offsets rebased to its first row, so the gather falls back.
#[test]
fn null_slots_spanning_more_than_4_gib() {
    run(&[(false, true), (true, true)]);
}

/// One null slot of more than `u32::MAX` bytes, which Arrow allows and
/// `parquet` writes (see `reference_accepts_a_null_slot_longer_than_u32_max`):
/// only valid values must fit a PLAIN length.
#[test]
fn one_null_slot_longer_than_u32_max() {
    run(&[(false, false), (true, false)]);
}

fn run(cases: &[(bool, bool)]) {
    let head: Vec<Vec<u8>> = (0..40u32)
        .map(|i| format!("head-{i:03}-{}", "x".repeat(i as usize)).into_bytes())
        .collect();

    let tail: Vec<Vec<u8>> = (0..40u32)
        .map(|i| format!("tail-{:03}", 39 - i).into_bytes())
        .collect();

    let head: Vec<&[u8]> = head.iter().map(|v| v.as_slice()).collect();
    let tail: Vec<&[u8]> = tail.iter().map(|v| v.as_slice()).collect();

    for &(utf8, split) in cases {
        let (col, compact) = gapped(utf8, &head, &tail, split);
        let dt = col.data_type().clone();
        let schema = Arc::new(Schema::new(vec![Field::new("v", dt, true)]));

        for dict in [true, false] {
            for v2 in [false, true] {
                let props = WriterProperties::builder()
                    .set_dictionary_enabled(dict)
                    .set_statistics_enabled(EnabledStatistics::Page)
                    .set_write_page_header_statistics(true)
                    .set_writer_version(if v2 {
                        WriterVersion::PARQUET_2_0
                    } else {
                        WriterVersion::PARQUET_1_0
                    })
                    .build();

                let file = write(
                    &schema,
                    Arc::clone(&col),
                    props.clone(),
                    &format!("utf8 {utf8} split {split} dict {dict} v2 {v2}"),
                );

                let reference = {
                    let batch =
                        RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(&compact)])
                            .unwrap();

                    let mut out = Vec::new();
                    let mut w = parquet::arrow::ArrowWriter::try_new(
                        &mut out,
                        Arc::clone(&schema),
                        Some(props),
                    )
                    .unwrap();

                    w.write(&batch).unwrap();
                    w.write(&batch.slice(batch.num_rows() - 3, 3)).unwrap();
                    w.close().unwrap();
                    Bytes::from(out)
                };

                let read = |f: &Bytes| {
                    let b = ParquetRecordBatchReaderBuilder::try_new(f.clone()).unwrap();
                    let s = Arc::clone(b.schema());
                    let batches: Vec<_> = b.build().unwrap().collect::<Result<_, _>>().unwrap();
                    (
                        arrow::compute::concat_batches(&s, &batches).unwrap(),
                        b_meta(f),
                    )
                };

                let (got, meta) = read(&file);
                let (want, ref_meta) = read(&reference);
                assert_eq!(got, want, "utf8 {utf8} dict {dict} v2 {v2}");
                let stats = |m: &parquet::file::metadata::ParquetMetaData| {
                    m.row_groups()
                        .iter()
                        .map(|r| {
                            let s = r.column(0).statistics().unwrap();
                            (
                                s.min_bytes_opt().map(<[u8]>::to_vec),
                                s.max_bytes_opt().map(<[u8]>::to_vec),
                                s.null_count_opt(),
                            )
                        })
                        .collect::<Vec<_>>()
                };

                assert_eq!(
                    stats(&meta),
                    stats(&ref_meta),
                    "utf8 {utf8} dict {dict} v2 {v2}"
                );
            }
        }
    }
}

fn b_meta(f: &Bytes) -> parquet::file::metadata::ParquetMetaData {
    parquet::file::metadata::ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Optional)
        .parse_and_finish(f)
        .unwrap()
}

/// About 4.6 GB of uncompressed pages written to a file, then the row
/// groups past 4 GiB read back through the page index.
#[test]
#[ignore = "writes ~4.6 GB to the scratch directory"]
fn file_past_4_gib() {
    let dir = std::env::var("PAR1_SCRATCH_DIR").expect("PAR1_SCRATCH_DIR");
    let path = std::path::Path::new(&dir).join("big.parquet");
    let value_len = 1 << 20;
    let values: Vec<Vec<u8>> = (0..64u32)
        .map(|i| {
            let mut v = vec![(i % 251) as u8; value_len];
            v[..4].copy_from_slice(&i.to_be_bytes());
            v
        })
        .collect();

    let col: LargeBinaryArray = values.iter().map(|v| Some(v.as_slice())).collect();
    let ints = Int64Array::from_iter_values(0..64);
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int64, false),
        Field::new("v", DataType::LargeBinary, true),
    ]));

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_max_row_group_row_count(Some(64 * 6))
        .set_data_page_size_limit(3 << 20)
        .build();

    let batches = 70;
    {
        let file = std::fs::File::create(&path).unwrap();
        let mut w =
            par1_compat::ArrowWriter::try_new(file, Arc::clone(&schema), Some(props)).unwrap();

        for b in 0..batches {
            let i = Int64Array::from_iter_values(ints.values().iter().map(|v| v + 64 * b));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(i), Arc::new(col.clone())],
            )
            .unwrap();

            w.write(&batch).unwrap();
        }

        w.close().unwrap();
    }

    let file = std::fs::File::open(&path).unwrap();
    let len = file.metadata().unwrap().len();
    assert!(len > 1 << 32, "{len}");
    let options = ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Required);
    let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(file, options).unwrap();
    let meta = Arc::clone(builder.metadata());
    let rgs = meta.num_row_groups();
    let last_start = meta.row_group(rgs - 1).column(0).byte_range().0;
    assert!(last_start > 1 << 32, "{last_start}");

    // Every offset index entry points at a page header that reads back
    let total_rows: i64 = meta.row_groups().iter().map(|r| r.num_rows()).sum();
    assert_eq!(total_rows, 64 * batches);

    // The last two row groups, every 5th row selected
    let first: i64 = meta.row_groups()[..rgs - 2]
        .iter()
        .map(|r| r.num_rows())
        .sum();

    let rows: i64 = meta.row_groups()[rgs - 2..]
        .iter()
        .map(|r| r.num_rows())
        .sum();

    let sel: Vec<RowSelector> = (0..rows)
        .map(|r| {
            if r % 5 == 0 {
                RowSelector::select(1)
            } else {
                RowSelector::skip(1)
            }
        })
        .collect();

    let reader = builder
        .with_row_groups(vec![rgs - 2, rgs - 1])
        .with_row_selection(RowSelection::from(sel))
        .build()
        .unwrap();

    let mut seen = 0;
    for batch in reader {
        let batch = batch.unwrap();
        let i = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();

        let v = batch
            .column(1)
            .as_any()
            .downcast_ref::<LargeBinaryArray>()
            .unwrap();

        for r in 0..batch.num_rows() {
            let row = i.value(r);
            assert_eq!((row - first) % 5, 0);
            assert_eq!(
                v.value(r),
                values[(row % 64) as usize].as_slice(),
                "row {row}"
            );
            seen += 1;
        }
    }

    assert_eq!(seen, (rows + 4) / 5);
    eprintln!("file {len} bytes, {rgs} row groups, last at {last_start}");
}

/// `parquet::arrow::ArrowWriter` writes an array whose one null slot spans
/// more than `u32::MAX` bytes; only valid values must fit a PLAIN length.
#[test]
fn reference_accepts_a_null_slot_longer_than_u32_max() {
    let (col, compact) = gapped(false, &[b"a", b"b"], &[b"c"], false);
    let schema = Arc::new(Schema::new(vec![Field::new(
        "v",
        DataType::LargeBinary,
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![col]).unwrap();
    let mut out = Vec::new();
    let mut w = parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), None).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
    let b = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(out)).unwrap();
    let got: Vec<_> = b.build().unwrap().collect::<Result<_, _>>().unwrap();
    assert_eq!(got[0].column(0), &compact);
}
