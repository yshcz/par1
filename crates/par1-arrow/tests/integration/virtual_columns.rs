//! Integration tests for synthesized virtual columns (`RowNumber`,
//! `RowGroupIndex`) across `ParquetFile`, `ParquetScan`, `ParquetReader`, and
//! `AsyncParquetReader`.

use std::collections::HashMap;
use std::future::ready;
use std::io;
use std::ops::Range;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

use arrow_array::builder::{ListBuilder, StringBuilder};
use arrow_array::{
    Array, BooleanArray, Int32Array, Int64Array, RecordBatch, StringArray, StructArray,
};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef, UnionFields, UnionMode};
use bytes::Bytes;
use par1_arrow::reader::{
    AsyncReadAt, ColumnFilter, ColumnPredicate, ColumnSelector, Columns, DynamicPredicateSource,
    FetchPolicy, FooterMode, IoFuture, IoHints, OpenOptions, PageIndexPolicy, ParquetErrorKind,
    ParquetFile, ParquetReader, PruningOptions, ReadAt, RowGroupIndex, RowNumber, Rows,
    ScalarValue, ScanFilter, ScanOptions, ScanPoll, SkipReason, ValuePredicate, VirtualColumn, col,
    is_virtual_column, row_group_index, row_number,
};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

/// Counting `ReadAt` wrapper recording how many byte ranges are requested.
struct CountingReadAt {
    bytes: Bytes,
    reads: Arc<AtomicUsize>,
    bytes_read: Arc<AtomicUsize>,
}

impl CountingReadAt {
    fn new(bytes: Bytes) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let reads = Arc::new(AtomicUsize::new(0));
        let bytes_read = Arc::new(AtomicUsize::new(0));
        (
            Self {
                bytes,
                reads: Arc::clone(&reads),
                bytes_read: Arc::clone(&bytes_read),
            },
            reads,
            bytes_read,
        )
    }
}

impl ReadAt for CountingReadAt {
    fn size(&self) -> io::Result<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes_read
            .fetch_add((range.end - range.start) as usize, Ordering::Relaxed);
        self.bytes.read_at(range)
    }
}

/// Immediately-ready `AsyncReadAt` wrapper over in-memory `Bytes`.
struct ReadyAsync(Bytes);

impl AsyncReadAt for ReadyAsync {
    fn size(&self) -> IoFuture<u64> {
        Box::pin(ready(Ok(self.0.len() as u64)))
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        Box::pin(ready(self.0.read_at(range)))
    }

    fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
        let size = self.0.len() as u64;
        let start = size.saturating_sub(len);
        Some(Box::pin(ready(
            self.0.read_at(start..size).map(|tail| (size, tail)),
        )))
    }
}

fn read_async_all(bytes: Bytes, file: &ParquetFile, options: ScanOptions) -> Vec<RecordBatch> {
    let mut reader = file
        .scan(options)
        .unwrap()
        .into_async_reader(ReadyAsync(bytes));
    let mut cx = Context::from_waker(Waker::noop());
    let mut out = Vec::new();
    loop {
        let Poll::Ready(next) = pin!(reader.next_batch()).poll(&mut cx) else {
            panic!("ready async source must complete immediately");
        };
        match next.unwrap() {
            Some(batch) => out.push(batch),
            None => return out,
        }
    }
}

fn slice_bytes(file: &Bytes, range: &Range<u64>) -> Bytes {
    file.slice(range.start as usize..range.end as usize)
}

fn i64_col(batch: &RecordBatch, idx: usize) -> Vec<i64> {
    let arr = batch
        .column(idx)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert_eq!(arr.null_count(), 0);
    arr.values().to_vec()
}

fn collect_id_rn_rg(batches: &[RecordBatch]) -> Vec<(i64, i64, i64)> {
    let mut out = Vec::new();
    for b in batches {
        let ids = i64_col(b, 0);
        let rns = i64_col(b, 1);
        let rgs = i64_col(b, 2);
        for ((id, rn), rg) in ids.into_iter().zip(rns).zip(rgs) {
            out.push((id, rn, rg));
        }
    }
    out
}

fn collect_rn_rg(batches: &[RecordBatch]) -> Vec<(i64, i64)> {
    let mut out = Vec::new();
    for b in batches {
        let rns = i64_col(b, 0);
        let rgs = i64_col(b, 1);
        for (rn, rg) in rns.into_iter().zip(rgs) {
            out.push((rn, rg));
        }
    }
    out
}

#[derive(Clone, Debug)]
struct TestRow {
    id: i64,
    group_val: i64,
    bloom_key: i64,
    tag: String,
    plain_text: String,
    rn: i64,
    rg: i64,
}

/// Builds a multi-row-group Parquet file with unequal RG sizes, schema + field
/// metadata, dictionary-encoded `tag`, non-dictionary `PLAIN` `plain_text` and
/// `id`, bloom-filter-enabled `bloom_key`, and page indexes.
fn build_multi_rg_file(rg_sizes: &[usize]) -> (Bytes, Vec<TestRow>) {
    let schema = Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("id", DataType::Int64, false)
                .with_metadata(HashMap::from([("col_meta".into(), "id_v1".into())])),
            Field::new("group_val", DataType::Int64, false),
            Field::new("bloom_key", DataType::Int64, false),
            Field::new("tag", DataType::Utf8, true),
            Field::new("plain_text", DataType::Utf8, false),
        ],
        HashMap::from([("table_meta".into(), "virtual_test".into())]),
    ));

    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(7)
        .set_write_batch_size(5)
        .set_column_dictionary_enabled("id".into(), false)
        .set_column_dictionary_enabled("group_val".into(), false)
        .set_column_dictionary_enabled("bloom_key".into(), false)
        .set_column_bloom_filter_enabled("bloom_key".into(), true)
        .set_column_dictionary_enabled("tag".into(), true)
        .set_column_dictionary_enabled("plain_text".into(), false)
        .build();

    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(props)).unwrap();
    let mut rows = Vec::new();
    let mut global_rn = 0i64;

    for (rg_idx, &count) in rg_sizes.iter().enumerate() {
        let mut ids = Vec::with_capacity(count);
        let mut group_vals = Vec::with_capacity(count);
        let mut bloom_keys = Vec::with_capacity(count);
        let mut tags: Vec<Option<String>> = Vec::with_capacity(count);
        let mut plain_texts = Vec::with_capacity(count);

        for local in 0..count {
            let id = global_rn * 10 + (local as i64 % 3);
            // Disjoint ranges per RG so stats pruning can target specific RGs.
            let group_val = (rg_idx as i64) * 1000 + local as i64;
            // All RGs span 0..=1000 in stats, but only odd RGs contain key 501.
            let bloom_key = if local == 0 {
                0
            } else if local + 1 == count {
                1000
            } else if rg_idx % 2 == 1 && local == count / 2 {
                501
            } else {
                (local as i64) * 2
            };
            let tag = match (global_rn + rg_idx as i64) % 4 {
                0 => Some("alpha".to_owned()),
                1 => Some("beta".to_owned()),
                2 => Some("gamma".to_owned()),
                _ => None,
            };
            let plain_text = format!("item-{rg_idx}-{local:03}-{}", "z".repeat((local % 5) * 4));

            ids.push(id);
            group_vals.push(group_val);
            bloom_keys.push(bloom_key);
            tags.push(tag.clone());
            plain_texts.push(plain_text.clone());

            rows.push(TestRow {
                id,
                group_val,
                bloom_key,
                tag: tag.unwrap_or_default(),
                plain_text,
                rn: global_rn,
                rg: rg_idx as i64,
            });
            global_rn += 1;
        }

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(group_vals)),
                Arc::new(Int64Array::from(bloom_keys)),
                Arc::new(StringArray::from(tags)),
                Arc::new(StringArray::from(plain_texts)),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    (Bytes::from(out), rows)
}

#[test]
fn virtual_columns_schema_metadata_duplicates_and_nullability() {
    let (file, rows) = build_multi_rg_file(&[11, 13]);
    let pf = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    assert_eq!(
        pf.arrow_schema()
            .metadata()
            .get("table_meta")
            .map(String::as_str),
        Some("virtual_test")
    );
    assert_eq!(
        pf.arrow_schema()
            .field(0)
            .metadata()
            .get("col_meta")
            .map(String::as_str),
        Some("id_v1")
    );

    // RowNumber only (Columns::All preserves embedded schema + field metadata).
    let reader = pf
        .scan(ScanOptions::new().with_virtual_columns(vec![VirtualColumn::row_number("rn")]))
        .unwrap()
        .into_reader(file.clone());
    assert_eq!(reader.schema().fields().len(), 6);
    assert_eq!(
        reader
            .schema()
            .metadata()
            .get("table_meta")
            .map(String::as_str),
        Some("virtual_test")
    );
    assert_eq!(
        reader
            .schema()
            .field(0)
            .metadata()
            .get("col_meta")
            .map(String::as_str),
        Some("id_v1")
    );
    assert_eq!(reader.schema().field(5).name(), "rn");
    assert_eq!(reader.schema().field(5).data_type(), &DataType::Int64);
    assert!(!reader.schema().field(5).is_nullable());
    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
    let got_rn: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 5)).collect();
    assert_eq!(got_rn, rows.iter().map(|r| r.rn).collect::<Vec<_>>());

    // RowGroupIndex only.
    let reader = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vec![VirtualColumn::row_group_index("rg")]),
        )
        .unwrap()
        .into_reader(file.clone());
    assert_eq!(reader.schema().fields().len(), 2);
    assert_eq!(reader.schema().field(1).name(), "rg");
    assert_eq!(reader.schema().field(1).data_type(), &DataType::Int64);
    assert!(!reader.schema().field(1).is_nullable());
    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
    let got_rg: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 1)).collect();
    assert_eq!(got_rg, rows.iter().map(|r| r.rg).collect::<Vec<_>>());

    // Duplicated, custom-named, nullable: true, and metadata-carrying fields.
    let custom_rn = Arc::new(Field::new("_row_num", DataType::Int64, true).with_metadata(
        HashMap::from([
            ("PARQUET:field_id".into(), "2147483545".into()),
            ("ARROW:extension:name".into(), "custom.row_number".into()),
        ]),
    ));
    let custom_rg = Arc::new(
        Field::new("_rg_idx", DataType::Int64, true)
            .with_metadata(HashMap::from([("custom_key".into(), "rg_meta".into())])),
    );
    // Also duplicate name with physical column `"id"` to ensure no collision.
    let dup_rn = Arc::new(Field::new("id", DataType::Int64, false));

    let reader = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vec![
                    VirtualColumn::RowNumber {
                        field: Arc::clone(&custom_rn),
                        offset: 0,
                    },
                    VirtualColumn::RowGroupIndex {
                        field: Arc::clone(&custom_rg),
                    },
                    VirtualColumn::RowNumber {
                        field: Arc::clone(&dup_rn),
                        offset: 0,
                    },
                    VirtualColumn::RowGroupIndex {
                        field: Arc::clone(&custom_rg),
                    },
                ]),
        )
        .unwrap()
        .into_reader(file);
    assert_eq!(reader.schema().fields().len(), 5);
    assert_eq!(
        reader
            .schema()
            .metadata()
            .get("table_meta")
            .map(String::as_str),
        Some("virtual_test")
    );
    assert_eq!(
        reader
            .schema()
            .field(0)
            .metadata()
            .get("col_meta")
            .map(String::as_str),
        Some("id_v1")
    );
    assert_eq!(reader.schema().field(1), custom_rn.as_ref());
    assert_eq!(reader.schema().field(2), custom_rg.as_ref());
    assert_eq!(reader.schema().field(3), dup_rn.as_ref());
    assert_eq!(reader.schema().field(4), custom_rg.as_ref());

    let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
    let got_ids: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 0)).collect();
    let got_rn1: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 1)).collect();
    let got_rg1: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 2)).collect();
    let got_rn2: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 3)).collect();
    let got_rg2: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 4)).collect();
    let want_ids: Vec<i64> = rows.iter().map(|r| r.id).collect();
    let want_rns: Vec<i64> = rows.iter().map(|r| r.rn).collect();
    let want_rgs: Vec<i64> = rows.iter().map(|r| r.rg).collect();
    assert_eq!(got_ids, want_ids);
    assert_eq!(got_rn1, want_rns);
    assert_eq!(got_rn2, want_rns);
    assert_eq!(got_rg1, want_rgs);
    assert_eq!(got_rg2, want_rgs);
}

#[test]
fn virtual_columns_multi_rg_pruning_reordering_and_selections() {
    let rg_sizes = [17, 23, 31, 19];
    let (file, rows) = build_multi_rg_file(&rg_sizes);
    let pf = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    assert_eq!(pf.footer().num_row_groups(), 4);

    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_group_index("rg"),
        ]
    };

    // 1. Statistics pruning skips RG 0 and RG 1 (`group_val >= 2000`): RG 2 and
    //    RG 3 retain file-global row numbers starting at 40 and 71.
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols())
                .with_filter(col("group_val").ge(2000i64)),
        )
        .unwrap();
    let mut skipped = Vec::new();
    let mut batches = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => batches.push(b),
            ScanPoll::RowGroupSkipped { row_group, reason } => skipped.push((row_group, reason)),
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    scan.complete(req.id, slice_bytes(&file, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(
        skipped,
        vec![(0, SkipReason::StatsPruned), (1, SkipReason::StatsPruned)]
    );
    let want: Vec<_> = rows
        .iter()
        .filter(|r| r.group_val >= 2000)
        .map(|r| (r.id, r.rn, r.rg))
        .collect();
    assert_eq!(collect_id_rn_rg(&batches), want);

    // 2. Bloom filter pruning skips even RGs (`bloom_key == 501` is only in RG 1 and RG 3).
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols())
                .with_filter(col("bloom_key").eq(501i64)),
        )
        .unwrap();
    skipped.clear();
    batches.clear();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => batches.push(b),
            ScanPoll::RowGroupSkipped { row_group, reason } => skipped.push((row_group, reason)),
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    scan.complete(req.id, slice_bytes(&file, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(
        skipped,
        vec![(0, SkipReason::BloomPruned), (2, SkipReason::BloomPruned)]
    );
    let want: Vec<_> = rows
        .iter()
        .filter(|r| r.bloom_key == 501)
        .map(|r| (r.id, r.rn, r.rg))
        .collect();
    assert_eq!(want.len(), 2);
    assert_eq!(collect_id_rn_rg(&batches), want);

    // 3. Page index pruning inside RG 2 (`2010 <= group_val <= 2022`) skips
    //    leading and trailing pages of RG 2 (plus stats-prunes RGs 0, 1, 3).
    let batches: Vec<RecordBatch> = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols())
                .with_filter(col("group_val").ge(2010i64))
                .with_filter(col("group_val").le(2022i64)),
        )
        .unwrap()
        .into_reader(file.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let want: Vec<_> = rows
        .iter()
        .filter(|r| (2010..=2022).contains(&r.group_val))
        .map(|r| (r.id, r.rn, r.rg))
        .collect();
    assert_eq!(collect_id_rn_rg(&batches), want);

    // 4. Reordered & repeated `Rows::row_groups([2, 0, 2])`.
    let rg_offsets = [0usize, 17, 40, 71];
    let batches: Vec<RecordBatch> = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols())
                .with_rows(Rows::row_groups([2, 0, 2]))
                .with_batch_size(11),
        )
        .unwrap()
        .into_reader(file.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let want_rgs: Vec<(i64, i64, i64)> = [2usize, 0, 2]
        .into_iter()
        .flat_map(|rg| {
            let base = rg_offsets[rg];
            let len = rg_sizes[rg];
            rows[base..base + len]
                .iter()
                .map(|r| (r.id, r.rn, r.rg))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(collect_id_rn_rg(&batches), want_rgs);

    // 5. Non-contiguous, reordered, duplicated `Rows::builder()` with per-RG
    //    selections, `row_group_unfiltered`, and global `offset` + `limit`.
    let plan_rows = Rows::builder()
        .row_group(3, [2..5, 14..18])
        .row_group(1, [0..3, 10..11, 20..23])
        .row_group_unfiltered(3, [0..2, 18..19])
        .row_group(0, 5..9)
        .build();
    let rows_ref = &rows;
    let expected_full: Vec<(i64, i64, i64)> = [
        (3usize, vec![2, 3, 4, 14, 15, 16, 17]),
        (1, vec![0, 1, 2, 10, 20, 21, 22]),
        (3, vec![0, 1, 18]),
        (0, vec![5, 6, 7, 8]),
    ]
    .into_iter()
    .flat_map(|(rg, locals)| {
        let base = rg_offsets[rg];
        locals.into_iter().map(move |l| {
            let r = &rows_ref[base + l];
            (r.id, r.rn, r.rg)
        })
    })
    .collect();

    for (offset, limit) in [(0, None), (4, Some(9)), (10, Some(100)), (25, Some(5))] {
        let mut opts = ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_virtual_columns(vcols())
            .with_rows(plan_rows.clone())
            .with_batch_size(4)
            .with_offset(offset);
        if let Some(lim) = limit {
            opts = opts.with_limit(lim);
        }
        let batches: Vec<RecordBatch> = pf
            .scan(opts)
            .unwrap()
            .into_reader(file.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        let want: Vec<_> = expected_full
            .iter()
            .copied()
            .skip(offset)
            .take(limit.unwrap_or(usize::MAX))
            .collect();
        assert_eq!(
            collect_id_rn_rg(&batches),
            want,
            "reordered specs offset={offset} limit={limit:?}"
        );
    }

    // 6. `row_group_unfiltered` bypasses row filters on one entry while keeping
    //    file-global coordinates intact across filtered and unfiltered entries.
    let mixed_rows = Rows::builder()
        .row_group(0, ..)
        .row_group_unfiltered(2, 0..5)
        .build();
    let batches: Vec<RecordBatch> = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols())
                .with_rows(mixed_rows)
                .with_filter(col("group_val").lt(5i64)),
        )
        .unwrap()
        .into_reader(file)
        .collect::<Result<_, _>>()
        .unwrap();
    let want_mixed: Vec<(i64, i64, i64)> = rows[0..5]
        .iter()
        .chain(&rows[40..45])
        .map(|r| (r.id, r.rn, r.rg))
        .collect();
    assert_eq!(collect_id_rn_rg(&batches), want_mixed);
}

struct ModFilter;

impl ColumnFilter for ModFilter {
    fn filter(&self, values: &dyn Array) -> par1_arrow::reader::Result<BooleanArray> {
        let arr = values.as_any().downcast_ref::<Int64Array>().unwrap();
        Ok(BooleanArray::from(
            arr.values().iter().map(|&v| v % 3 == 0).collect::<Vec<_>>(),
        ))
    }
}

#[test]
fn virtual_columns_filters_offset_limit_and_filter_first() {
    let rg_sizes = [19, 27, 22, 15];
    let (file, rows) = build_multi_rg_file(&rg_sizes);
    let pf = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();

    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_group_index("rg"),
        ]
    };

    // Test matrix: PLAIN pred, Dictionary pred, Column hook, Batch hook, and
    // conjunctive combination; across RowGroup & FilterFirst; with offset/limit.
    type FilterCase = (&'static str, Vec<ScanFilter>, Box<dyn Fn(&TestRow) -> bool>);
    let filter_cases: Vec<FilterCase> = vec![
        (
            "plain_int_pred",
            vec![ScanFilter::expr(ColumnPredicate::new(
                col("id"),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int64(150), true)),
                    upper: Some((ScalarValue::Int64(680), false)),
                },
            ))],
            Box::new(|r| r.id >= 150 && r.id < 680),
        ),
        (
            "plain_string_pred",
            vec![col("plain_text").contains("zzzz").into()],
            Box::new(|r| r.plain_text.contains("zzzz")),
        ),
        (
            "dict_string_pred",
            vec![col("tag").is_in(["alpha", "gamma"]).into()],
            Box::new(|r| r.tag == "alpha" || r.tag == "gamma"),
        ),
        (
            "opaque_column_filter",
            vec![ScanFilter::Column {
                column: col("group_val"),
                filter: Arc::new(ModFilter),
            }],
            Box::new(|r| r.group_val % 3 == 0),
        ),
        (
            "opaque_batch_filter",
            vec![ScanFilter::Batch {
                columns: Columns::names(["id", "group_val"]),
                filter: Arc::new(|batch: &RecordBatch| {
                    let ids = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    let gvs = batch
                        .column(1)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    let mask: Vec<bool> = ids
                        .values()
                        .iter()
                        .zip(gvs.values())
                        .map(|(&id, &gv)| (id + gv) % 5 == 0)
                        .collect();
                    Ok(BooleanArray::from(mask))
                }),
            }],
            Box::new(|r| (r.id + r.group_val) % 5 == 0),
        ),
        (
            "conjunctive_dict_plain_batch",
            vec![
                col("tag").eq("beta").or_null().into(),
                ScanFilter::Batch {
                    columns: Columns::names(["group_val"]),
                    filter: Arc::new(|batch: &RecordBatch| {
                        let gvs = batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap();
                        Ok(BooleanArray::from(
                            gvs.values().iter().map(|&v| v % 2 == 0).collect::<Vec<_>>(),
                        ))
                    }),
                },
            ],
            Box::new(|r| (r.tag == "beta" || r.tag.is_empty()) && r.group_val % 2 == 0),
        ),
    ];

    for (name, filters, expected_pred) in &filter_cases {
        let all_expected: Vec<(i64, i64, i64)> = rows
            .iter()
            .filter(|r| expected_pred(r))
            .map(|r| (r.id, r.rn, r.rg))
            .collect();
        assert!(!all_expected.is_empty(), "case {name} must match some rows");

        for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
            for (offset, limit) in [
                (0, None),
                (0, Some(0)),
                (3, Some(7)),
                (all_expected.len().saturating_sub(2), Some(5)),
                (all_expected.len() + 5, Some(5)),
            ] {
                let mut opts = ScanOptions::new()
                    .with_columns(Columns::names(["id"]))
                    .with_virtual_columns(vcols())
                    .with_filters(filters.clone())
                    .with_fetch_policy(policy)
                    .with_io_hints(IoHints::REMOTE)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_batch_size(6)
                    .with_offset(offset);
                if let Some(lim) = limit {
                    opts = opts.with_limit(lim);
                }

                let batches: Vec<RecordBatch> = pf
                    .scan(opts)
                    .unwrap()
                    .into_reader(file.clone())
                    .collect::<Result<_, _>>()
                    .unwrap();
                let want: Vec<_> = all_expected
                    .iter()
                    .copied()
                    .skip(offset)
                    .take(limit.unwrap_or(usize::MAX))
                    .collect();
                assert_eq!(
                    collect_id_rn_rg(&batches),
                    want,
                    "case={name} policy={policy:?} offset={offset} limit={limit:?}"
                );
            }
        }
    }
}

#[test]
fn virtual_columns_columns_none_zero_physical_io_and_batch_sizing() {
    let rg_sizes = [25, 19];
    let (file, rows) = build_multi_rg_file(&rg_sizes);
    let pf = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_group_index("rg"),
        ]
    };

    // 1. Unfiltered Columns::None + virtual columns: 0 physical I/O, honors
    //    batch_size across both row groups.
    let (counting, reads, bytes_read) = CountingReadAt::new(file.clone());
    let mut reader = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_batch_size(10),
        )
        .unwrap()
        .into_reader(counting);
    let batches: Vec<RecordBatch> = (&mut reader).collect::<Result<_, _>>().unwrap();
    assert_eq!(reads.load(Ordering::Relaxed), 0, "expected zero data reads");
    assert_eq!(bytes_read.load(Ordering::Relaxed), 0);
    let m = reader.metrics();
    assert_eq!(m.compressed_bytes_consumed, 0);
    assert_eq!(m.pages_decompressed, 0);
    assert_eq!(m.rows_emitted, rows.len() as u64);
    assert_eq!(m.rows_decoded, rows.len() as u64);
    let batch_lens: Vec<usize> = batches.iter().map(RecordBatch::num_rows).collect();
    assert_eq!(batch_lens, vec![10, 10, 5, 10, 9]);
    let want: Vec<(i64, i64)> = rows.iter().map(|r| (r.rn, r.rg)).collect();
    assert_eq!(collect_rn_rg(&batches), want);

    // 2. Unfiltered Columns::None + virtual columns honors batch_bytes too:
    //    RowNumber (8B) + RowGroupIndex (8B) = 16B/row -> batch_bytes=32 caps at 2 rows, 0 I/O.
    let (counting, reads, bytes_read) = CountingReadAt::new(file.clone());
    let batches: Vec<RecordBatch> = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_batch_size(100)
                .with_batch_bytes(32),
        )
        .unwrap()
        .into_reader(counting)
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(reads.load(Ordering::Relaxed), 0);
    assert_eq!(bytes_read.load(Ordering::Relaxed), 0);
    assert!(batches.iter().all(|b| b.num_rows() <= 2));
    assert_eq!(collect_rn_rg(&batches), want);

    // 3. Unfiltered Columns::None + virtual columns with offset/limit and
    //    reordered Rows::builder + tighten_limit (still 0 I/O).
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_rows(
                    Rows::builder()
                        .row_group(1, [1..6, 12..18])
                        .row_group(0, 3..10)
                        .build(),
                )
                .with_offset(2)
                .with_batch_size(4),
        )
        .unwrap();
    let mut out = Vec::new();
    let mut reqs = Vec::new();
    let mut first_batch_rows = None;
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => {
                let n = b.num_rows();
                out.push(b);
                if first_batch_rows.is_none() {
                    first_batch_rows = Some(n);
                    // Keep 8 more rows after the first batch, spanning into RG 0.
                    scan.tighten_limit(8);
                }
            }
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                panic!("unexpected I/O request for unfiltered virtual-only read: {reqs:?}");
            }
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::Finished => break,
        }
    }
    let total_expected = first_batch_rows.unwrap() + 8;
    let expected_seq: Vec<(i64, i64)> = [
        (1usize, vec![1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17]),
        (0, vec![3, 4, 5, 6, 7, 8, 9]),
    ]
    .into_iter()
    .flat_map(|(rg, locals)| {
        let base = if rg == 0 { 0 } else { 25 };
        locals
            .into_iter()
            .map(move |l| ((base + l) as i64, rg as i64))
    })
    .skip(2)
    .take(total_expected)
    .collect();
    assert_eq!(collect_rn_rg(&out), expected_seq);

    // 4. Filtered Columns::None + virtual columns: ONLY filter leaf (`group_val`,
    //    leaf 1) is requested, 0 physical output I/O, honors batch_size & offset/limit.
    let filter_leaf = pf.leaf_mapping().leaf_for_name("group_val").unwrap();
    for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
        let mut scan = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_virtual_columns(vcols())
                    .with_filter(col("group_val").ge(5i64))
                    .with_filter(col("group_val").le(1015i64))
                    .with_fetch_policy(policy)
                    .with_io_hints(IoHints::REMOTE)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_batch_size(5)
                    .with_offset(3)
                    .with_limit(14),
            )
            .unwrap();
        let mut batches = Vec::new();
        let mut requested_cols = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => batches.push(b),
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        if let Some(col) = req.column {
                            requested_cols.push(col as usize);
                        }
                        scan.complete(req.id, slice_bytes(&file, &req.range))
                            .unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        assert!(
            !requested_cols.is_empty() && requested_cols.iter().all(|&c| c == filter_leaf),
            "policy={policy:?}: expected only filter leaf {filter_leaf}, got {requested_cols:?}"
        );
        assert!(batches.iter().all(|b| b.num_rows() <= 5));
        let want: Vec<(i64, i64)> = rows
            .iter()
            .filter(|r| (5..=1015).contains(&r.group_val))
            .skip(3)
            .take(14)
            .map(|r| (r.rn, r.rg))
            .collect();
        assert_eq!(collect_rn_rg(&batches), want, "policy={policy:?}");
    }
}

#[test]
fn virtual_columns_coalescing_window_joining_and_short_read_splits() {
    // 1. Small-batch coalescing + window joining over sparse windows.
    let rg_sizes = [300, 250];
    let (file, rows) = build_multi_rg_file(&rg_sizes);
    let pf = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    // Filter on `group_val` (filter-only), output `plain_text` (output-only) +
    // virtual columns with tiny window_bytes so consecutive windows join and
    // small surviving batches coalesce into larger output batches.
    let batches: Vec<RecordBatch> = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["plain_text"]))
                .with_virtual_columns(vec![
                    VirtualColumn::row_number("rn"),
                    VirtualColumn::row_group_index("rg"),
                ])
                .with_filter(ScanFilter::Batch {
                    columns: Columns::names(["group_val"]),
                    filter: Arc::new(|batch: &RecordBatch| {
                        let gvs = batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap();
                        Ok(BooleanArray::from(
                            gvs.values()
                                .iter()
                                .map(|&v| v % 17 == 0)
                                .collect::<Vec<_>>(),
                        ))
                    }),
                })
                .with_fetch_policy(FetchPolicy::Eager)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_window_bytes(256)
                .with_batch_size(64),
        )
        .unwrap()
        .into_reader(file)
        .collect::<Result<_, _>>()
        .unwrap();
    // Should coalesce into 1 batch per row group (2 batches total, each < 64 rows).
    assert_eq!(batches.len(), 2, "expected coalesced/joined batch per RG");
    let got: Vec<(String, i64, i64)> = batches
        .iter()
        .flat_map(|b| {
            let texts = b.column(0).as_any().downcast_ref::<StringArray>().unwrap();
            let rns = i64_col(b, 1);
            let rgs = i64_col(b, 2);
            (0..b.num_rows())
                .map(|i| (texts.value(i).to_owned(), rns[i], rgs[i]))
                .collect::<Vec<_>>()
        })
        .collect();
    let want: Vec<(String, i64, i64)> = rows
        .iter()
        .filter(|r| r.group_val % 17 == 0)
        .map(|r| (r.plain_text.clone(), r.rn, r.rg))
        .collect();
    assert_eq!(got, want);

    // 2. Short-read window splitting on nested List<Utf8> + Struct with tight
    //    batch_bytes (forces `split_window` mid-window in both unfiltered and
    //    filtered reads).
    let struct_fields = Fields::from(vec![Field::new("k", DataType::Int32, false)]);
    let nested_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new(
            "items",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            false,
        ),
        Field::new("meta", DataType::Struct(struct_fields.clone()), false),
    ]));
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(&nested_schema), None).unwrap();
    let mut expected_nested = Vec::new();
    let mut global_rn = 0i64;
    for (rg_idx, &rg_len) in [24usize, 20].iter().enumerate() {
        let mut ids = Vec::with_capacity(rg_len);
        let mut ks = Vec::with_capacity(rg_len);
        let mut list_builder = ListBuilder::new(StringBuilder::new());
        for local in 0..rg_len {
            let id = global_rn * 3;
            let k = (local % 4) as i32;
            ids.push(id);
            ks.push(k);
            // Variable-size large string lists so tight batch_bytes splits windows.
            let n_items = 4 + (local % 6);
            for j in 0..n_items {
                list_builder
                    .values()
                    .append_value(format!("rg{rg_idx}-row{local}-elem{j}-{}", "x".repeat(64)));
            }
            list_builder.append(true);
            expected_nested.push((id, k, global_rn, rg_idx as i64));
            global_rn += 1;
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&nested_schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(list_builder.finish()),
                Arc::new(StructArray::new(
                    struct_fields.clone(),
                    vec![Arc::new(Int32Array::from(ks))],
                    None,
                )),
            ],
        )
        .unwrap();
        writer.write(&batch).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    let nested_file = Bytes::from(buf);
    let nested_pf = ParquetFile::open(&nested_file, OpenOptions::default()).unwrap();

    // Unfiltered tight batch_bytes forcing short-read splits.
    let batches: Vec<RecordBatch> = nested_pf
        .scan(
            ScanOptions::new()
                .with_virtual_columns(vec![
                    VirtualColumn::row_number("rn"),
                    VirtualColumn::row_group_index("rg"),
                ])
                .with_batch_size(64)
                .with_batch_bytes(1024),
        )
        .unwrap()
        .into_reader(nested_file.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(
        batches.len() > 6,
        "expected tight batch_bytes to split nested batches, got {}",
        batches.len()
    );
    let got: Vec<(i64, i64, i64)> = batches
        .iter()
        .flat_map(|b| {
            i64_col(b, 0)
                .into_iter()
                .zip(i64_col(b, 3))
                .zip(i64_col(b, 4))
                .map(|((id, rn), rg)| (id, rn, rg))
                .collect::<Vec<_>>()
        })
        .collect();
    let want: Vec<_> = expected_nested
        .iter()
        .map(|&(id, _, rn, rg)| (id, rn, rg))
        .collect();
    assert_eq!(got, want);

    // Filtered + offset + limit + tight batch_bytes on nested columns.
    let batches: Vec<RecordBatch> = nested_pf
        .scan(
            ScanOptions::new()
                .with_virtual_columns(vec![
                    VirtualColumn::row_number("rn"),
                    VirtualColumn::row_group_index("rg"),
                ])
                .with_filter(ColumnSelector::path(["meta", "k"]).eq(2i32))
                .with_batch_size(64)
                .with_batch_bytes(1024)
                .with_offset(2)
                .with_limit(7),
        )
        .unwrap()
        .into_reader(nested_file)
        .collect::<Result<_, _>>()
        .unwrap();
    let got: Vec<(i64, i64, i64)> = batches
        .iter()
        .flat_map(|b| {
            i64_col(b, 0)
                .into_iter()
                .zip(i64_col(b, 3))
                .zip(i64_col(b, 4))
                .map(|((id, rn), rg)| (id, rn, rg))
                .collect::<Vec<_>>()
        })
        .collect();
    let want: Vec<_> = expected_nested
        .iter()
        .filter(|&&(_, k, _, _)| k == 2)
        .skip(2)
        .take(7)
        .map(|&(id, _, rn, rg)| (id, rn, rg))
        .collect();
    assert_eq!(got, want);
}

#[test]
fn virtual_columns_empty_files_empty_rgs_and_all_filtered_rgs() {
    // 1. Empty file (0 row groups).
    let schema: SchemaRef = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
    let mut empty_buf = Vec::new();
    let writer = ArrowWriter::try_new(&mut empty_buf, Arc::clone(&schema), None).unwrap();
    writer.close().unwrap();
    let empty_file = Bytes::from(empty_buf);
    let empty_pf = ParquetFile::open(&empty_file, OpenOptions::default()).unwrap();
    assert_eq!(empty_pf.footer().num_row_groups(), 0);

    for cols in [Columns::All, Columns::None] {
        let reader = empty_pf
            .scan(
                ScanOptions::new()
                    .with_columns(cols.clone())
                    .with_virtual_columns(vec![
                        VirtualColumn::row_number("rn"),
                        VirtualColumn::row_group_index("rg"),
                    ]),
            )
            .unwrap()
            .into_reader(empty_file.clone());
        let expected_cols = if cols == Columns::None { 2 } else { 3 };
        assert_eq!(reader.schema().fields().len(), expected_cols);
        let batches: Vec<RecordBatch> = reader.collect::<Result<_, _>>().unwrap();
        assert!(batches.is_empty());
    }

    // 2. File with a 0-row row group between non-empty row groups (built via
    //    SerializedFileWriter so RG 1 genuinely has num_rows == 0).
    {
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::parser::parse_message_type;

        let pq_schema =
            Arc::new(parse_message_type("message root { REQUIRED INT64 id; }").unwrap());
        let mut buf = Vec::new();
        let mut writer = SerializedFileWriter::new(
            &mut buf,
            pq_schema,
            Arc::new(WriterProperties::builder().build()),
        )
        .unwrap();
        // RG 0: 3 rows
        {
            let mut rg = writer.next_row_group().unwrap();
            let mut col = rg.next_column().unwrap().unwrap();
            col.typed::<parquet::data_type::Int64Type>()
                .write_batch(&[10, 20, 30], None, None)
                .unwrap();
            col.close().unwrap();
            rg.close().unwrap();
        }
        // RG 1: 0 rows
        {
            let mut rg = writer.next_row_group().unwrap();
            let mut col = rg.next_column().unwrap().unwrap();
            col.typed::<parquet::data_type::Int64Type>()
                .write_batch(&[], None, None)
                .unwrap();
            col.close().unwrap();
            rg.close().unwrap();
        }
        // RG 2: 2 rows
        {
            let mut rg = writer.next_row_group().unwrap();
            let mut col = rg.next_column().unwrap().unwrap();
            col.typed::<parquet::data_type::Int64Type>()
                .write_batch(&[40, 50], None, None)
                .unwrap();
            col.close().unwrap();
            rg.close().unwrap();
        }
        writer.close().unwrap();
        let bytes = Bytes::from(buf);
        let pf = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        assert_eq!(pf.footer().num_row_groups(), 3);
        assert_eq!(pf.footer().row_group(1).unwrap().num_rows(), 0);

        let batches: Vec<RecordBatch> = pf
            .scan(ScanOptions::new().with_virtual_columns(vec![
                VirtualColumn::row_number("rn"),
                VirtualColumn::row_group_index("rg"),
            ]))
            .unwrap()
            .into_reader(bytes)
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            collect_id_rn_rg(&batches),
            vec![(10, 0, 0), (20, 1, 0), (30, 2, 0), (40, 3, 2), (50, 4, 2)]
        );
    }

    // 3. All-filtered RG (`SkipReason::FilteredOut`) and all-offset-skipped RG
    //    (`SkipReason::OffsetSkipped`) between surviving RGs.
    let (file, rows) = build_multi_rg_file(&[12, 15, 14]);
    let pf = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    // Filter keeps rows in RG 0 and RG 2, drops ALL rows in RG 1 (with stats
    // pruning disabled so RG 1 is decoded and reported as FilteredOut).
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vec![
                    VirtualColumn::row_number("rn"),
                    VirtualColumn::row_group_index("rg"),
                ])
                .with_filter(ScanFilter::Batch {
                    columns: Columns::names(["group_val"]),
                    filter: Arc::new(|batch: &RecordBatch| {
                        let gvs = batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap();
                        Ok(BooleanArray::from(
                            gvs.values()
                                .iter()
                                .map(|&v| !(1000..2000).contains(&v))
                                .collect::<Vec<_>>(),
                        ))
                    }),
                })
                .with_pruning(PruningOptions::DECODE_ONLY)
                // Skip all 12 survivors of RG 0 via offset -> RG 0 OffsetSkipped,
                // RG 1 FilteredOut, RG 2 emits starting at file row 27.
                .with_offset(12),
        )
        .unwrap();
    let mut skipped = Vec::new();
    let mut batches = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => batches.push(b),
            ScanPoll::RowGroupSkipped { row_group, reason } => skipped.push((row_group, reason)),
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    scan.complete(req.id, slice_bytes(&file, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(
        skipped,
        vec![(0, SkipReason::OffsetSkipped), (1, SkipReason::FilteredOut)]
    );
    let want: Vec<_> = rows
        .iter()
        .filter(|r| r.rg == 2)
        .map(|r| (r.id, r.rn, r.rg))
        .collect();
    assert_eq!(collect_id_rn_rg(&batches), want);
}

#[test]
fn virtual_columns_pull_scan_and_async_reader() {
    let (file, rows) = build_multi_rg_file(&[22, 26, 18]);
    let pf = ParquetFile::open(
        &file,
        OpenOptions::new().with_page_index(PageIndexPolicy::Required),
    )
    .unwrap();
    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_group_index("rg"),
        ]
    };

    let run_pull_scan = |options: ScanOptions| -> Vec<RecordBatch> {
        let mut scan = pf.scan(options).unwrap();
        let mut batches = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match scan.poll_batch().unwrap() {
                ScanPoll::Ready(b) => batches.push(b),
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::NeedIo => {
                    scan.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        scan.complete(req.id, slice_bytes(&file, &req.range))
                            .unwrap();
                    }
                }
                ScanPoll::Finished => break,
            }
        }
        batches
    };

    // 1. Unfiltered physical + virtual with offset & limit across sync, pull, async.
    let opts1 = ScanOptions::new()
        .with_columns(Columns::names(["id"]))
        .with_virtual_columns(vcols())
        .with_batch_size(5)
        .with_offset(7)
        .with_limit(31);
    let sync1: Vec<_> = pf
        .scan(opts1.clone())
        .unwrap()
        .into_reader(file.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let pull1 = run_pull_scan(opts1.clone());
    let async1 = read_async_all(file.clone(), &pf, opts1);
    let want1: Vec<_> = rows
        .iter()
        .skip(7)
        .take(31)
        .map(|r| (r.id, r.rn, r.rg))
        .collect();
    assert_eq!(collect_id_rn_rg(&sync1), want1);
    assert_eq!(collect_id_rn_rg(&pull1), want1);
    assert_eq!(collect_id_rn_rg(&async1), want1);

    // 2. Filtered physical + virtual across RowGroup & FilterFirst with offset & limit.
    let filter: ScanFilter = col("tag").ne("beta").into();
    for policy in [FetchPolicy::Eager, FetchPolicy::FilterFirst] {
        let opts2 = ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_virtual_columns(vcols())
            .with_filter(filter.clone())
            .with_fetch_policy(policy)
            .with_io_hints(IoHints::REMOTE)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(4)
            .with_offset(5)
            .with_limit(20);
        let sync2: Vec<_> = pf
            .scan(opts2.clone())
            .unwrap()
            .into_reader(file.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        let pull2 = run_pull_scan(opts2.clone());
        let async2 = read_async_all(file.clone(), &pf, opts2);
        let want2: Vec<_> = rows
            .iter()
            .filter(|r| !r.tag.is_empty() && r.tag != "beta")
            .skip(5)
            .take(20)
            .map(|r| (r.id, r.rn, r.rg))
            .collect();
        assert_eq!(collect_id_rn_rg(&sync2), want2, "policy={policy:?}");
        assert_eq!(collect_id_rn_rg(&pull2), want2, "policy={policy:?}");
        assert_eq!(collect_id_rn_rg(&async2), want2, "policy={policy:?}");
    }

    // 3. Columns::None + virtual columns, both unfiltered and filtered with offset + limit.
    let opts3_unfiltered = ScanOptions::new()
        .with_columns(Columns::None)
        .with_virtual_columns(vcols())
        .with_batch_size(6)
        .with_offset(4)
        .with_limit(35);
    let pull3 = run_pull_scan(opts3_unfiltered.clone());
    let async3 = read_async_all(file.clone(), &pf, opts3_unfiltered);
    let want3: Vec<(i64, i64)> = rows.iter().skip(4).take(35).map(|r| (r.rn, r.rg)).collect();
    assert_eq!(collect_rn_rg(&pull3), want3);
    assert_eq!(collect_rn_rg(&async3), want3);

    let opts3_filtered = ScanOptions::new()
        .with_columns(Columns::None)
        .with_virtual_columns(vcols())
        .with_filter(filter)
        .with_fetch_policy(FetchPolicy::FilterFirst)
        .with_io_hints(IoHints::REMOTE)
        .with_pruning(PruningOptions::DECODE_ONLY)
        .with_batch_size(4)
        .with_offset(3)
        .with_limit(18);
    let pull3f = run_pull_scan(opts3_filtered.clone());
    let async3f = read_async_all(file, &pf, opts3_filtered);
    let want3f: Vec<(i64, i64)> = rows
        .iter()
        .filter(|r| !r.tag.is_empty() && r.tag != "beta")
        .skip(3)
        .take(18)
        .map(|r| (r.rn, r.rg))
        .collect();
    assert_eq!(collect_rn_rg(&pull3f), want3f);
    assert_eq!(collect_rn_rg(&async3f), want3f);
}

#[test]
fn virtual_columns_lazy_footer_file_coordinates_and_plan_mutations() {
    let rg_sizes = [13, 19, 17];
    let (file, rows) = build_multi_rg_file(&rg_sizes);
    let total_rows = rows.len();

    let vcols = || {
        vec![
            VirtualColumn::row_number("rn"),
            VirtualColumn::row_group_index("rg"),
        ]
    };

    // 1. FooterMode::Lazy: scanning Columns::None + virtual columns decodes
    //    zero column chunks both at scan construction and after draining.
    let lazy_pf = ParquetFile::open(
        &file,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    let scan = lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_columns(vcols())
                .with_batch_size(8),
        )
        .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
    let batches: Vec<RecordBatch> = scan
        .into_reader(file.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));
    let want_all: Vec<(i64, i64)> = rows.iter().map(|r| (r.rn, r.rg)).collect();
    assert_eq!(collect_rn_rg(&batches), want_all);

    // 2. File-coordinate Arrow Rows constructors (range, ranges, none, indices,
    //    and sliced BooleanBuffer mask with non-zero bit offset).
    let read_rows = |r: Rows| -> Vec<(i64, i64)> {
        let batches: Vec<RecordBatch> = lazy_pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_virtual_columns(vcols())
                    .with_rows(r)
                    .with_batch_size(7),
            )
            .unwrap()
            .into_reader(file.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        collect_rn_rg(&batches)
    };

    assert!(read_rows(Rows::none()).is_empty());
    assert_eq!(read_rows(Rows::range(10..35)), want_all[10..35].to_vec());
    assert_eq!(
        read_rows(Rows::ranges([0..4, 12..18, 40..49])),
        want_all[0..4]
            .iter()
            .chain(&want_all[12..18])
            .chain(&want_all[40..49])
            .copied()
            .collect::<Vec<_>>()
    );

    let raw_indices = vec![48u64, 13, 0, 31, 13, 32, 48, 12, 14];
    let mut sorted_indices = raw_indices.clone();
    sorted_indices.sort_unstable();
    sorted_indices.dedup();
    let got_indices = read_rows(Rows::indices(raw_indices));
    assert_eq!(
        got_indices,
        sorted_indices
            .iter()
            .map(|&i| want_all[i as usize])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        got_indices
            .iter()
            .map(|&(rn, _)| rn as u64)
            .collect::<Vec<_>>(),
        sorted_indices
    );

    // Sliced BooleanBuffer with non-zero bit offset (offset = 7).
    let bit_offset = 7usize;
    let mut bits = vec![false; bit_offset + total_rows + 5];
    let mut expected_mask = Vec::new();
    for (idx, &pair) in want_all.iter().enumerate() {
        if idx % 4 == 1 || idx == total_rows - 1 {
            bits[bit_offset + idx] = true;
            expected_mask.push(pair);
        }
    }
    let full_mask = BooleanBuffer::from(bits);
    let sliced_mask = full_mask.slice(bit_offset, total_rows);
    assert_eq!(sliced_mask.offset(), bit_offset);
    let got_mask = read_rows(Rows::mask(sliced_mask));
    assert_eq!(got_mask, expected_mask);
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // 3. Mid-scan plan mutations (`skip_row_group` and `set_row_group_filter_enabled`)
    //    preserve file-global RowNumber and RowGroupIndex on subsequent row groups.
    let mut scan = lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vcols())
                .with_filter(col("tag").eq("alpha"))
                .with_batch_size(50),
        )
        .unwrap();
    assert!(scan.skip_row_group(1));
    assert!(scan.set_row_group_filter_enabled(2, false));

    let mut reqs = Vec::new();
    let mut batches = Vec::new();
    let mut skips = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => batches.push(b),
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    scan.complete(req.id, slice_bytes(&file, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(skips, vec![(1, SkipReason::CallerSkipped)]);
    let want_mut: Vec<(i64, i64, i64)> = rows
        .iter()
        .filter(|r| (r.rg == 0 && r.tag == "alpha") || r.rg == 2)
        .map(|r| (r.id, r.rn, r.rg))
        .collect();
    assert_eq!(collect_id_rn_rg(&batches), want_mut);
}

#[test]
fn virtual_columns_arrow_type_validation_errors() {
    let (file, _) = build_multi_rg_file(&[4]);
    let pf = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    let union_ty = DataType::Union(
        UnionFields::try_new(vec![0], vec![Field::new("a", DataType::Int64, false)]).unwrap(),
        UnionMode::Sparse,
    );
    let invalid_cases = [
        VirtualColumn::RowNumber {
            field: Arc::new(Field::new("rn", DataType::Utf8, false)),
            offset: 0,
        },
        VirtualColumn::RowNumber {
            field: Arc::new(Field::new("rn", DataType::Int32, false)),
            offset: 0,
        },
        VirtualColumn::RowNumber {
            field: Arc::new(Field::new("rn", DataType::UInt64, false)),
            offset: 0,
        },
        VirtualColumn::RowNumber {
            field: Arc::new(Field::new("rn", union_ty, false)),
            offset: 0,
        },
        VirtualColumn::RowGroupIndex {
            field: Arc::new(Field::new("rg", DataType::Utf8, false)),
        },
        VirtualColumn::RowGroupIndex {
            field: Arc::new(Field::new("rg", DataType::Int32, false)),
        },
        VirtualColumn::RowGroupIndex {
            field: Arc::new(Field::new("rg", DataType::UInt64, false)),
        },
    ];
    for vc in invalid_cases {
        // Direct TryFrom rejects mismatched Arrow DataType instead of coercing.
        let conv_err = par1_reader::settings::VirtualColumn::try_from(vc.clone()).unwrap_err();
        assert!(
            matches!(conv_err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput from TryFrom, got {conv_err:?}"
        );
        // ParquetFile::scan surfaces the InvalidInput error cleanly.
        let scan_err = pf
            .scan(ScanOptions::new().with_virtual_columns(vec![vc.clone()]))
            .unwrap_err();
        assert!(
            matches!(scan_err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput from ParquetFile::scan, got {scan_err:?}"
        );
        // ParquetReader::open_with surfaces the InvalidInput error cleanly.
        let reader_err = ParquetReader::open_with(
            file.clone(),
            ScanOptions::new().with_virtual_columns(vec![vc]),
        )
        .unwrap_err();
        assert!(
            matches!(reader_err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput from ParquetReader::open_with, got {reader_err:?}"
        );
    }
}

#[test]
fn virtual_columns_try_from_field_offset_filters_planned_range_and_footer_metadata() {
    use arrow_schema::FieldRef;

    let rg_sizes = [12usize, 18, 15];
    let (file, rows) = build_multi_rg_file(&rg_sizes);
    let lazy_pf = ParquetFile::open(
        &file,
        OpenOptions::new()
            .with_footer_mode(FooterMode::Lazy)
            .with_page_index(PageIndexPolicy::Skip),
    )
    .unwrap();
    assert_eq!(lazy_pf.footer().decoded_chunk_count(), Some(0));

    // 1. RowGroup::{total_compressed_size, row_index_offset} and ParquetFooter::row_groups_in_byte_range
    //    are directly accessible through `par1_arrow::reader`.
    assert_eq!(lazy_pf.row_group(0).unwrap().row_index_offset().unwrap(), 0);
    assert_eq!(
        lazy_pf.row_group(1).unwrap().row_index_offset().unwrap(),
        12
    );
    assert_eq!(
        lazy_pf.row_group(2).unwrap().row_index_offset().unwrap(),
        30
    );
    assert!(
        lazy_pf
            .row_group(0)
            .unwrap()
            .total_compressed_size()
            .unwrap()
            > 0
    );
    let all_rgs_in_file = lazy_pf
        .footer()
        .row_groups_in_byte_range(0..file.len() as u64)
        .unwrap();
    assert_eq!(all_rgs_in_file, vec![0, 1, 2]);

    // 2. TryFrom<&FieldRef> for VirtualColumn preserves extension & custom metadata.
    let rn_field: FieldRef = Arc::new(
        Field::new("_pos", DataType::Int64, true)
            .with_metadata(HashMap::from([(
                "PARQUET:field_id".to_owned(),
                "2147483540".to_owned(),
            )]))
            .with_extension_type(RowNumber),
    );
    let rg_field: FieldRef =
        Arc::new(Field::new("_rg", DataType::Int64, false).with_extension_type(RowGroupIndex));
    assert!(is_virtual_column(rn_field.as_ref()));
    assert!(is_virtual_column(rg_field.as_ref()));
    let vc_rn = VirtualColumn::try_from(&rn_field).unwrap();
    let vc_rg = VirtualColumn::try_from(&rg_field).unwrap();
    assert_eq!(vc_rn.row_number_offset(), Some(0));
    assert_eq!(vc_rg.row_number_offset(), None);

    let plain_field: FieldRef = Arc::new(Field::new("plain", DataType::Int64, false));
    assert!(matches!(
        VirtualColumn::try_from(&plain_field).unwrap_err().kind(),
        ParquetErrorKind::InvalidInput(_)
    ));

    let batches: Vec<RecordBatch> = lazy_pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vec![vc_rn, vc_rg]),
        )
        .unwrap()
        .into_reader(file.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let out_schema = batches[0].schema();
    assert_eq!(out_schema.field(1), rn_field.as_ref());
    assert_eq!(out_schema.field(2), rg_field.as_ref());
    assert_eq!(
        out_schema
            .field(1)
            .try_extension_type::<RowNumber>()
            .unwrap(),
        RowNumber
    );
    assert_eq!(
        out_schema
            .field(2)
            .try_extension_type::<RowGroupIndex>()
            .unwrap(),
        RowGroupIndex
    );
    let want_all: Vec<(i64, i64, i64)> = rows.iter().map(|r| (r.id, r.rn, r.rg)).collect();
    assert_eq!(collect_id_rn_rg(&batches), want_all);

    // 3. Unprojected static virtual filters (`row_number()` + `row_group_index()`)
    //    and `planned_row_range()` under `FooterMode::Lazy` (0 chunk decodes!).
    let fresh_lazy =
        ParquetFile::open(&file, OpenOptions::new().with_footer_mode(FooterMode::Lazy)).unwrap();
    let mut scan = fresh_lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_filter(row_number().between(15i64, 25i64))
                .with_filter(row_group_index().eq(1i64)),
        )
        .unwrap();
    assert_eq!(scan.planned_row_range().unwrap(), Some(15..26));
    assert_eq!(fresh_lazy.footer().decoded_chunk_count(), Some(0));

    let mut skips = Vec::new();
    let mut filtered_ids = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => filtered_ids.extend(i64_col(&b, 0)),
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => {
                scan.drain_requests(&mut reqs);
                for req in std::mem::take(&mut reqs) {
                    scan.complete(req.id, slice_bytes(&file, &req.range))
                        .unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(
        skips,
        vec![(0, SkipReason::StatsPruned), (2, SkipReason::StatsPruned)]
    );
    assert_eq!(
        filtered_ids,
        rows[15..=25].iter().map(|r| r.id).collect::<Vec<_>>()
    );

    // 4. `VirtualColumn::row_number_with_offset` (positive & negative offsets):
    //    filtering by registered name applies offset, while `planned_row_range()` stays 0-based.
    let pos_scan = fresh_lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vec![
                    VirtualColumn::row_number_with_offset("row_id", 10_000),
                    VirtualColumn::row_group_index("rg"),
                ])
                .with_filter(col("row_id").ge(10_032i64)),
        )
        .unwrap();
    assert_eq!(pos_scan.planned_row_range().unwrap(), Some(32..45));
    let pos_batches: Vec<RecordBatch> = pos_scan
        .into_reader(file.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let want_pos: Vec<(i64, i64, i64)> = rows[32..45]
        .iter()
        .map(|r| (r.id, r.rn + 10_000, r.rg))
        .collect();
    assert_eq!(collect_id_rn_rg(&pos_batches), want_pos);

    let neg_scan = fresh_lazy
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["id"]))
                .with_virtual_columns(vec![
                    VirtualColumn::row_number_with_offset("neg_rn", -100),
                    VirtualColumn::row_group_index("rg"),
                ])
                .with_filter(col("neg_rn").between(-95i64, -90i64)),
        )
        .unwrap();
    assert_eq!(neg_scan.planned_row_range().unwrap(), Some(5..11));
    let neg_batches: Vec<RecordBatch> = neg_scan
        .into_reader(file.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let want_neg: Vec<(i64, i64, i64)> = rows[5..=10]
        .iter()
        .map(|r| (r.id, r.rn - 100, r.rg))
        .collect();
    assert_eq!(collect_id_rn_rg(&neg_batches), want_neg);

    // 5. `planned_row_range()` edge cases: Rows::none, limit=0, reordered RGs, skip_row_group.
    let empty_scan = fresh_lazy
        .scan(ScanOptions::new().with_rows(Rows::none()))
        .unwrap();
    assert_eq!(empty_scan.planned_row_range().unwrap(), None);

    let zero_lim = fresh_lazy.scan(ScanOptions::new().with_limit(0)).unwrap();
    assert_eq!(zero_lim.planned_row_range().unwrap(), None);

    let mut reordered = fresh_lazy
        .scan(ScanOptions::new().with_rows(Rows::row_groups([2, 0])))
        .unwrap();
    assert_eq!(reordered.planned_row_range().unwrap(), Some(0..45));
    assert!(reordered.skip_row_group(0));
    assert_eq!(reordered.planned_row_range().unwrap(), Some(30..45));

    // Failed Arrow scan surfaces Err from `planned_row_range()`.
    let mut failing = fresh_lazy
        .scan(ScanOptions::new().with_columns(Columns::names(["id"])))
        .unwrap();
    assert!(matches!(failing.poll_batch().unwrap(), ScanPoll::NeedIo));
    reqs.clear();
    failing.drain_requests(&mut reqs);
    assert!(!reqs.is_empty());
    failing.fail(
        reqs[0].id,
        io::Error::new(io::ErrorKind::UnexpectedEof, "injected"),
    );
    assert!(matches!(
        failing.planned_row_range().unwrap_err().kind(),
        ParquetErrorKind::General(_)
    ));

    // 6. Dynamic virtual filter pruning all RGs (`DynamicFilterPruned` + `planned_row_range == None`),
    //    ambiguity rejection, and compile-time wiring of virtual Column/Batch filters.
    struct AlwaysEmptyRg;
    impl DynamicPredicateSource for AlwaysEmptyRg {
        fn snapshot(&self) -> par1_arrow::reader::PredicateSnapshot {
            par1_arrow::reader::PredicateSnapshot::new(
                1,
                Some(ValuePredicate::Eq(ScalarValue::Int64(99))),
            )
        }
    }

    let mut dyn_scan = fresh_lazy
        .scan(ScanOptions::new().with_filter(ScanFilter::dynamic(
            row_group_index(),
            Arc::new(AlwaysEmptyRg),
        )))
        .unwrap();
    assert_eq!(dyn_scan.planned_row_range().unwrap(), None);
    let mut dyn_skips = Vec::new();
    loop {
        match dyn_scan.poll_batch().unwrap() {
            ScanPoll::RowGroupSkipped { row_group, reason } => dyn_skips.push((row_group, reason)),
            ScanPoll::Finished => break,
            other => panic!("unexpected poll for pruned dynamic virtual filter: {other:?}"),
        }
    }
    assert_eq!(
        dyn_skips,
        vec![
            (0, SkipReason::DynamicFilterPruned),
            (1, SkipReason::DynamicFilterPruned),
            (2, SkipReason::DynamicFilterPruned),
        ]
    );

    // Physical vs virtual column name ambiguity fails scan construction.
    let ambig = fresh_lazy
        .scan(
            ScanOptions::new()
                .with_virtual_columns(vec![VirtualColumn::row_number("id")])
                .with_filter(col("id").eq(0i64)),
        )
        .unwrap_err();
    assert!(
        matches!(ambig.kind(), ParquetErrorKind::InvalidInput(_)),
        "expected InvalidInput for ambiguous physical/virtual filter target, got {ambig:?}"
    );

    // Virtual ScanFilter::Column and pure-virtual / mixed ScanFilter::Batch compile cleanly through scan().
    assert!(
        fresh_lazy
            .scan(
                ScanOptions::new()
                    .with_filter(ScanFilter::Column {
                        column: row_number(),
                        filter: Arc::new(ModFilter),
                    })
                    .with_filter(ScanFilter::Batch {
                        columns: Columns::from([col("id"), row_number()]),
                        filter: Arc::new(|batch: &RecordBatch| {
                            Ok(BooleanArray::from(vec![true; batch.num_rows()]))
                        }),
                    })
                    .with_filter(ScanFilter::Batch {
                        columns: Columns::from([row_number(), row_group_index()]),
                        filter: Arc::new(|batch: &RecordBatch| {
                            Ok(BooleanArray::from(vec![true; batch.num_rows()]))
                        }),
                    }),
            )
            .is_ok()
    );
}

#[test]
fn virtual_columns_arrow_extension_metadata_validation_on_direct_construction() {
    use arrow_schema::FieldRef;
    use arrow_schema::extension::{
        EXTENSION_TYPE_METADATA_KEY, EXTENSION_TYPE_NAME_KEY, ExtensionType,
    };

    let (file, rows) = build_multi_rg_file(&[5, 4]);
    let pf = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    let rn_tagged: FieldRef = Arc::new(
        Field::new("rn", DataType::Int64, false)
            .with_metadata(HashMap::from([("PARQUET:field_id".into(), "999".into())]))
            .with_extension_type(RowNumber),
    );
    let rg_tagged: FieldRef =
        Arc::new(Field::new("rg", DataType::Int64, false).with_extension_type(RowGroupIndex));
    let unknown_ext_i64: FieldRef = Arc::new(
        Field::new("v", DataType::Int64, false).with_metadata(HashMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                "parquet.virtual.unknown".to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), String::new()),
        ])),
    );
    let nonempty_rn_meta: FieldRef = Arc::new(
        Field::new("rn", DataType::Int64, false).with_metadata(HashMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                RowNumber::NAME.to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), "bad".to_owned()),
        ])),
    );
    let nonempty_rg_meta: FieldRef = Arc::new(
        Field::new("rg", DataType::Int64, false).with_metadata(HashMap::from([
            (
                EXTENSION_TYPE_NAME_KEY.to_owned(),
                RowGroupIndex::NAME.to_owned(),
            ),
            (EXTENSION_TYPE_METADATA_KEY.to_owned(), "bad".to_owned()),
        ])),
    );
    let missing_rn_meta: FieldRef = Arc::new(
        Field::new("rn", DataType::Int64, false).with_metadata(HashMap::from([(
            EXTENSION_TYPE_NAME_KEY.to_owned(),
            RowNumber::NAME.to_owned(),
        )])),
    );

    let invalid_cases = [
        // RowGroupIndex-tagged field inside VirtualColumn::RowNumber
        VirtualColumn::RowNumber {
            field: Arc::clone(&rg_tagged),
            offset: 0,
        },
        // RowNumber-tagged field inside VirtualColumn::RowGroupIndex
        VirtualColumn::RowGroupIndex {
            field: Arc::clone(&rn_tagged),
        },
        // Unknown parquet.virtual.* extension on both variants
        VirtualColumn::RowNumber {
            field: Arc::clone(&unknown_ext_i64),
            offset: 0,
        },
        VirtualColumn::RowGroupIndex {
            field: unknown_ext_i64,
        },
        // Non-empty ARROW:extension:metadata on direct construction
        VirtualColumn::RowNumber {
            field: nonempty_rn_meta,
            offset: 0,
        },
        VirtualColumn::RowGroupIndex {
            field: nonempty_rg_meta,
        },
        // Missing ARROW:extension:metadata on parquet.virtual.* field
        VirtualColumn::RowNumber {
            field: missing_rn_meta,
            offset: 0,
        },
    ];

    for vc in invalid_cases {
        let conv_err = par1_reader::settings::VirtualColumn::try_from(vc.clone()).unwrap_err();
        assert!(
            matches!(conv_err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput from TryFrom, got {conv_err:?}"
        );
        let scan_err = pf
            .scan(ScanOptions::new().with_virtual_column(vc))
            .unwrap_err();
        assert!(
            matches!(scan_err.kind(), ParquetErrorKind::InvalidInput(_)),
            "expected InvalidInput from scan, got {scan_err:?}"
        );
    }

    // Correctly tagged fields (including shifted RowNumber), plain untagged fields,
    // and fields with unrelated metadata all succeed.
    let plain_rn = VirtualColumn::row_number("plain_rn");
    let plain_rg = VirtualColumn::row_group_index("plain_rg");
    assert!(!is_virtual_column(plain_rn.field().as_ref()));
    assert!(!is_virtual_column(plain_rg.field().as_ref()));
    let unrelated_meta_field: FieldRef = Arc::new(
        Field::new("custom_rn", DataType::Int64, false).with_metadata(HashMap::from([
            ("PARQUET:field_id".into(), "42".into()),
            (EXTENSION_TYPE_NAME_KEY.into(), "custom.row_num".into()),
        ])),
    );
    assert!(!is_virtual_column(unrelated_meta_field.as_ref()));

    let batches: Vec<RecordBatch> = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_virtual_column(VirtualColumn::RowNumber {
                    field: Arc::clone(&rn_tagged),
                    offset: 100,
                })
                .with_virtual_column(VirtualColumn::RowGroupIndex {
                    field: Arc::clone(&rg_tagged),
                })
                .with_virtual_columns([
                    plain_rn,
                    plain_rg,
                    VirtualColumn::RowNumber {
                        field: Arc::clone(&unrelated_meta_field),
                        offset: 0,
                    },
                ]),
        )
        .unwrap()
        .into_reader(file)
        .collect::<Result<_, _>>()
        .unwrap();

    assert_eq!(batches[0].schema().field(0), rn_tagged.as_ref());
    assert_eq!(batches[0].schema().field(1), rg_tagged.as_ref());
    assert_eq!(batches[0].schema().field(4), unrelated_meta_field.as_ref());
    let got_shifted: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 0)).collect();
    let got_rg: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 1)).collect();
    let got_plain_rn: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 2)).collect();
    let got_plain_rg: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 3)).collect();
    let got_custom: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 4)).collect();
    assert_eq!(
        got_shifted,
        rows.iter().map(|r| r.rn + 100).collect::<Vec<_>>()
    );
    assert_eq!(got_rg, rows.iter().map(|r| r.rg).collect::<Vec<_>>());
    assert_eq!(got_plain_rn, rows.iter().map(|r| r.rn).collect::<Vec<_>>());
    assert_eq!(got_plain_rg, rows.iter().map(|r| r.rg).collect::<Vec<_>>());
    assert_eq!(got_custom, rows.iter().map(|r| r.rn).collect::<Vec<_>>());
}

#[test]
fn virtual_columns_row_number_overflow_checks_selected_rows_only() {
    use par1_arrow::reader::GroupRows;

    let (file, _) = build_multi_rg_file(&[100, 100]);
    let pf = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let offset = i64::MAX - 10;

    // 1. `Rows::range(0..5)` on a 100-row RG with `offset = i64::MAX - 10` succeeds
    //    and outputs `i64::MAX - 10..=i64::MAX - 6` (projection and virtual filter).
    let batches: Vec<RecordBatch> = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::range(0..5))
                .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset)),
        )
        .unwrap()
        .into_reader(file.clone())
        .collect::<Result<_, _>>()
        .unwrap();
    let got: Vec<i64> = batches.iter().flat_map(|b| i64_col(b, 0)).collect();
    assert_eq!(got, (0..5i64).map(|i| offset + i).collect::<Vec<_>>());

    for pruning in [PruningOptions::ALL, PruningOptions::DECODE_ONLY] {
        let filtered: Vec<RecordBatch> = pf
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::None)
                    .with_rows(Rows::range(0..5))
                    .with_pruning(pruning)
                    .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset))
                    .with_filter(col("rn").ge(offset + 2)),
            )
            .unwrap()
            .into_reader(file.clone())
            .collect::<Result<_, _>>()
            .unwrap();
        let got_f: Vec<i64> = filtered.iter().flat_map(|b| i64_col(b, 0)).collect();
        assert_eq!(got_f, vec![offset + 2, offset + 3, offset + 4]);
    }

    // 2. `Rows::builder().row_group(0, 0..5).row_group(1, GroupRows::none())`
    //    succeeds without spurious overflow on the skipped RG 1.
    let mut scan = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(
                    Rows::builder()
                        .row_group(0, 0..5)
                        .row_group(1, GroupRows::none())
                        .build(),
                )
                .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset)),
        )
        .unwrap();
    let mut got_builder = Vec::new();
    let mut skips = Vec::new();
    loop {
        match scan.poll_batch().unwrap() {
            ScanPoll::Ready(b) => got_builder.extend(i64_col(&b, 0)),
            ScanPoll::RowGroupSkipped { row_group, reason } => skips.push((row_group, reason)),
            ScanPoll::NeedIo => panic!("pure-virtual scan must not request I/O"),
            ScanPoll::Finished => break,
        }
    }
    assert_eq!(
        got_builder,
        (0..5i64).map(|i| offset + i).collect::<Vec<_>>()
    );
    assert_eq!(skips, vec![(1, SkipReason::Empty)]);

    // 3. `Rows::range(0..12)` overflows `i64::MAX` (`offset + 11 > i64::MAX`)
    //    and fails upfront in `ParquetFile::scan`.
    let err = pf
        .scan(
            ScanOptions::new()
                .with_columns(Columns::None)
                .with_rows(Rows::range(0..12))
                .with_virtual_column(VirtualColumn::row_number_with_offset("rn", offset)),
        )
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "expected General overflow error, got {err:?}"
    );
}
