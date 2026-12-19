//! Differential and behavioral tests for selective decoding of `OutputOnly`
//! payload columns across Parquet encodings (`PLAIN` fixed/string/views/FLBA,
//! `RLE_DICTIONARY` with `PLAIN` fallback, `DELTA_LENGTH_BYTE_ARRAY`,
//! `DELTA_BYTE_ARRAY`, `DELTA_BINARY_PACKED`, `BYTE_STREAM_SPLIT`, `RLE`),
//! selectivities (`0%`..`100%`), clustered (`avg_run >= 32`) vs scattered
//! (`avg_run < 32`) masks, mid-window `batch_bytes` short reads, float
//! `-0.0`/`NaN` bit preservation, `Utf8Mode::Replace`, and `Utf8View` sparse
//! buffer compaction.

use crate::common;

use std::sync::Arc;

use arrow_array::*;
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use common::reference_eval::{ReferenceQuery, assert_batches_eq_exact, evaluate_file};
use par1_arrow::reader::*;
use par1_arrow::writer::{
    ColumnOptions, DataPageVersion, ParquetWriter, StatisticsLevel, WriteOptions,
};
use par1_format::schema::ColumnPath;
use par1_format::types::{Encoding, PhysicalType};

fn write_par1(batches: &[RecordBatch], options: WriteOptions) -> Bytes {
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut out, batches[0].schema(), options).unwrap();
    for b in batches {
        writer.write(b).unwrap();
    }
    writer.finish().unwrap();
    Bytes::from(out)
}

#[test]
fn dictionary_values_keep_identity_across_filtered_coalesced_batches() {
    use arrow_array::types::Int8Type;

    const ROWS: usize = 192;
    const BATCH_SIZE: usize = 17;
    let dictionary = DictionaryArray::<Int8Type>::try_new(
        Int8Array::from_iter_values((0..ROWS).map(|i| (i % 3) as i8)),
        Arc::new(StringArray::from(vec!["red", "green", "blue"])),
    )
    .unwrap();
    let keep = BooleanArray::from_iter((0..ROWS).map(|i| Some(i % 2 == 0)));
    let input = RecordBatch::try_from_iter([
        ("keep", Arc::new(keep) as ArrayRef),
        ("color", Arc::new(dictionary) as ArrayRef),
    ])
    .unwrap();
    let file = write_par1(
        &[input],
        WriteOptions::new()
            .with_max_row_group_rows(Some(ROWS))
            .with_data_page_rows(16)
            .with_dictionary(true),
    );
    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    assert_eq!(metadata.num_row_groups(), 1);
    let reader = metadata
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["color"]))
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("keep".into()),
                    pred: Predicate::Eq(ScalarValue::Bool(true)),
                    null_allowed: false,
                })
                .with_batch_size(BATCH_SIZE)
                .with_window_bytes(1),
        )
        .map(|r| r.into_reader(file))
        .unwrap();
    let batches = reader.collect::<Result<Vec<_>>>().unwrap();
    assert_eq!(batches.len(), (ROWS / 2).div_ceil(BATCH_SIZE));
    assert_eq!(
        batches[0].num_rows(),
        BATCH_SIZE,
        "one-row windows should coalesce"
    );
    let mut previous = None;
    let mut colors = Vec::new();
    for batch in &batches {
        let dict = batch
            .column(0)
            .as_any()
            .downcast_ref::<DictionaryArray<Int8Type>>()
            .unwrap();
        if let Some(previous) = previous {
            assert!(Arc::ptr_eq(previous, dict.values()));
        }
        previous = Some(dict.values());
        let values = dict
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        colors.extend(
            dict.keys()
                .values()
                .iter()
                .map(|&key| values.value(usize::try_from(key).unwrap())),
        );
    }
    let expected = (0..ROWS)
        .step_by(2)
        .map(|i| ["red", "green", "blue"][i % 3])
        .collect::<Vec<_>>();
    assert_eq!(colors, expected);
}

fn drive_decoder_with_metrics(
    mut dec: ParquetScan,
    file: &Bytes,
) -> (Vec<RecordBatch>, ScanMetrics) {
    let mut batches = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match dec.poll_batch().unwrap() {
            ScanPoll::Ready(b) => batches.push(b),
            ScanPoll::RowGroupSkipped { .. } => {}
            ScanPoll::NeedIo => {
                reqs.clear();
                dec.drain_requests(&mut reqs);
                assert!(!reqs.is_empty(), "NeedIo with no queued requests");
                for req in &reqs {
                    let s = req.range.start as usize;
                    let e = req.range.end as usize;
                    dec.complete(req.id, file.slice(s..e)).unwrap();
                }
            }
            ScanPoll::Finished => break,
        }
    }
    let metrics = dec.metrics();
    (batches, metrics)
}

fn drive_decoder(dec: ParquetScan, file: &Bytes) -> Vec<RecordBatch> {
    drive_decoder_with_metrics(dec, file).0
}

fn build_all_encodings_batch(n: usize) -> RecordBatch {
    let schema = Arc::new(Schema::new(vec![
        // Filter columns:
        // - `k_clust`: value in 0..1000 changing in 48-row blocks (avg_run >= 32)
        // - `k_scat`: scattered permutation in 0..1000 (avg_run < 32)
        Field::new("k_clust", DataType::Int32, false),
        Field::new("k_scat", DataType::Int32, false),
        // Required & nullable PLAIN fixed-width
        Field::new("i32_req", DataType::Int32, false),
        Field::new("i32_opt", DataType::Int32, true),
        Field::new("i64_opt", DataType::Int64, true),
        Field::new("f32_opt", DataType::Float32, true),
        Field::new("f64_opt", DataType::Float64, true),
        Field::new("flba_opt", DataType::FixedSizeBinary(16), true),
        // PLAIN byte arrays (offsets + views)
        Field::new("str_plain", DataType::Utf8, true),
        Field::new("lstr_plain", DataType::LargeUtf8, true),
        Field::new("view_plain", DataType::Utf8View, true),
        Field::new("bin_plain", DataType::Binary, true),
        Field::new("bview_plain", DataType::BinaryView, true),
        // RLE_DICTIONARY (nullable + PLAIN fallback)
        Field::new("i32_dict", DataType::Int32, true),
        Field::new("str_dict", DataType::Utf8, true),
        Field::new("view_dict", DataType::Utf8View, true),
        Field::new("flba_dict", DataType::FixedSizeBinary(16), true),
        Field::new("dict_fallback", DataType::Utf8, true),
        // DELTA_LENGTH_BYTE_ARRAY & DELTA_BYTE_ARRAY
        Field::new("str_dlen", DataType::Utf8, true),
        Field::new("view_dlen", DataType::Utf8View, true),
        Field::new("str_dba", DataType::Utf8, true),
        Field::new("view_dba", DataType::Utf8View, true),
        // DELTA_BINARY_PACKED, BYTE_STREAM_SPLIT, RLE bool
        Field::new("i32_dbp", DataType::Int32, true),
        Field::new("f64_bss", DataType::Float64, true),
        Field::new("bool_rle", DataType::Boolean, true),
    ]));

    let mut k_clust = Vec::with_capacity(n);
    let mut k_scat = Vec::with_capacity(n);
    let mut i32_req = Vec::with_capacity(n);
    let mut i32_opt = Vec::with_capacity(n);
    let mut i64_opt = Vec::with_capacity(n);
    let mut f32_opt = Vec::with_capacity(n);
    let mut f64_opt = Vec::with_capacity(n);
    let mut flba_opt: Vec<Option<[u8; 16]>> = Vec::with_capacity(n);
    let mut str_plain = Vec::with_capacity(n);
    let mut lstr_plain = Vec::with_capacity(n);
    let mut view_plain = Vec::with_capacity(n);
    let mut bin_plain: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
    let mut bview_plain: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
    let mut i32_dict = Vec::with_capacity(n);
    let mut str_dict = Vec::with_capacity(n);
    let mut view_dict = Vec::with_capacity(n);
    let mut flba_dict: Vec<Option<[u8; 16]>> = Vec::with_capacity(n);
    let mut dict_fallback = Vec::with_capacity(n);
    let mut str_dlen = Vec::with_capacity(n);
    let mut view_dlen = Vec::with_capacity(n);
    let mut str_dba = Vec::with_capacity(n);
    let mut view_dba = Vec::with_capacity(n);
    let mut i32_dbp = Vec::with_capacity(n);
    let mut f64_bss = Vec::with_capacity(n);
    let mut bool_rle = Vec::with_capacity(n);

    for i in 0..n {
        // Clustered blocks of 48 rows so `k_clust < threshold` produces runs >= 48.
        let blk = i / 48;
        let clust_val = ((blk * 37) % 1000) as i32;
        k_clust.push(clust_val);

        // Scattered key in 0..1000 with period coprime to 1000 (avg_run < 32).
        let scat_val = ((i * 257 + 13) % 1000) as i32;
        k_scat.push(scat_val);

        let is_null = i % 7 == 0;
        let ii = i as i32;
        i32_req.push(ii.wrapping_mul(3).wrapping_sub(500));
        i32_opt.push((!is_null).then_some(ii * 11 - 100));
        i64_opt.push((!is_null).then_some((i as i64) * 100_003 - 5_000));
        f32_opt.push((!is_null).then_some((i as f32) * 0.25 - 50.0));
        f64_opt.push((!is_null).then_some((i as f64) * 0.125 - 25.0));

        let mut b16 = [0u8; 16];
        b16[0..4].copy_from_slice(&ii.to_le_bytes());
        b16[4..16].fill((i % 251) as u8);
        flba_opt.push((!is_null).then_some(b16));

        // Mix short (<= 12B inline) and long (> 12B buffer-backed) strings.
        let s = if i % 3 == 0 {
            format!("s{i}")
        } else {
            format!("long-payload-string-value-{i:06}-suffix-abcdef")
        };
        str_plain.push((!is_null).then(|| s.clone()));
        lstr_plain.push((!is_null).then(|| s.clone()));
        view_plain.push((!is_null).then(|| s.clone()));
        bin_plain.push((!is_null).then(|| s.as_bytes().to_vec()));
        bview_plain.push((!is_null).then(|| s.as_bytes().to_vec()));

        let dict_bucket = i % 11;
        i32_dict.push((!is_null).then_some((dict_bucket as i32) * 10));
        let ds = if dict_bucket % 2 == 0 {
            format!("d{dict_bucket}")
        } else {
            format!("dictionary-entry-long-text-{dict_bucket:02}-payload")
        };
        str_dict.push((!is_null).then(|| ds.clone()));
        view_dict.push((!is_null).then(|| ds.clone()));
        let mut d16 = [0u8; 16];
        d16.fill((dict_bucket as u8) + 1);
        flba_dict.push((!is_null).then_some(d16));

        // First ~200 rows repeat a few values, later rows are unique so
        // dictionary_page_size_limit triggers PLAIN fallback mid-chunk.
        let fb = if i < 200 {
            format!("fb-cat-{}", i % 4)
        } else {
            format!("fallback-unique-row-{i:06}-with-extra-bytes-to-overflow-dict")
        };
        dict_fallback.push((!is_null).then_some(fb));

        str_dlen.push((!is_null).then(|| s.clone()));
        view_dlen.push((!is_null).then(|| s.clone()));
        let dba = format!("shared-prefix-{:03}/leaf-{i:05}-tail", i / 16);
        str_dba.push((!is_null).then(|| dba.clone()));
        view_dba.push((!is_null).then_some(dba));

        i32_dbp.push((!is_null).then_some(ii * 5 + (ii % 13)));
        f64_bss.push((!is_null).then_some((i as f64) * 1.5 - 100.0));
        bool_rle.push((!is_null).then_some(i % 5 < 2));
    }

    let flba_opt_arr =
        FixedSizeBinaryArray::try_from_sparse_iter_with_size(flba_opt.into_iter(), 16).unwrap();
    let flba_dict_arr =
        FixedSizeBinaryArray::try_from_sparse_iter_with_size(flba_dict.into_iter(), 16).unwrap();

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(k_clust)),
            Arc::new(Int32Array::from(k_scat)),
            Arc::new(Int32Array::from(i32_req)),
            Arc::new(Int32Array::from(i32_opt)),
            Arc::new(Int64Array::from(i64_opt)),
            Arc::new(Float32Array::from(f32_opt)),
            Arc::new(Float64Array::from(f64_opt)),
            Arc::new(flba_opt_arr),
            Arc::new(StringArray::from(str_plain)),
            Arc::new(LargeStringArray::from(lstr_plain)),
            Arc::new(StringViewArray::from(view_plain)),
            Arc::new(BinaryArray::from_opt_vec(
                bin_plain.iter().map(|v| v.as_deref()).collect(),
            )),
            Arc::new(BinaryViewArray::from_iter(
                bview_plain.iter().map(|v| v.as_deref()),
            )),
            Arc::new(Int32Array::from(i32_dict)),
            Arc::new(StringArray::from(str_dict)),
            Arc::new(StringViewArray::from(view_dict)),
            Arc::new(flba_dict_arr),
            Arc::new(StringArray::from(dict_fallback)),
            Arc::new(StringArray::from(str_dlen)),
            Arc::new(StringViewArray::from(view_dlen)),
            Arc::new(StringArray::from(str_dba)),
            Arc::new(StringViewArray::from(view_dba)),
            Arc::new(Int32Array::from(i32_dbp)),
            Arc::new(Float64Array::from(f64_bss)),
            Arc::new(BooleanArray::from(bool_rle)),
        ],
    )
    .unwrap()
}

fn writer_props_all_encodings(version: DataPageVersion, n: usize) -> WriteOptions {
    let mut b = WriteOptions::new()
        .with_data_page_version(version)
        .with_statistics(StatisticsLevel::Page)
        .with_data_page_rows(100)
        .with_max_row_group_rows(Some(n))
        .with_dictionary(false);

    // Enable dictionary only for dictionary columns (with tiny dict budget on `dict_fallback`).
    for name in [
        "i32_dict",
        "str_dict",
        "view_dict",
        "flba_dict",
        "dict_fallback",
    ] {
        b = b.with_column(
            ColumnPath::from(name),
            ColumnOptions::new().with_dictionary(true),
        );
    }
    b = b.with_dictionary_page_bytes(128);

    // Explicit encodings for DELTA & BYTE_STREAM_SPLIT & RLE bool.
    b.with_column(
        ColumnPath::from("str_dlen"),
        ColumnOptions::new().with_encoding(Encoding::DELTA_LENGTH_BYTE_ARRAY),
    )
    .with_column(
        ColumnPath::from("view_dlen"),
        ColumnOptions::new().with_encoding(Encoding::DELTA_LENGTH_BYTE_ARRAY),
    )
    .with_column(
        ColumnPath::from("str_dba"),
        ColumnOptions::new().with_encoding(Encoding::DELTA_BYTE_ARRAY),
    )
    .with_column(
        ColumnPath::from("view_dba"),
        ColumnOptions::new().with_encoding(Encoding::DELTA_BYTE_ARRAY),
    )
    .with_column(
        ColumnPath::from("i32_dbp"),
        ColumnOptions::new().with_encoding(Encoding::DELTA_BINARY_PACKED),
    )
    .with_column(
        ColumnPath::from("f64_bss"),
        ColumnOptions::new().with_encoding(Encoding::BYTE_STREAM_SPLIT),
    )
    .with_column(
        ColumnPath::from("bool_rle"),
        ColumnOptions::new().with_encoding(Encoding::RLE),
    )
}

#[test]
fn selective_decode_all_encodings_selectivities_clustered_and_scattered_v1_and_v2() {
    let n = 1200usize;
    let batch = build_all_encodings_batch(n);
    // Project only the 23 payload columns so every payload column is OutputOnly.
    let payload_projection = Columns::Names(
        batch
            .schema()
            .fields()
            .iter()
            .skip(2)
            .map(|f| f.name().clone())
            .collect(),
    );

    // Selectivities: 0%, ~0.1%, ~1%, ~10%, ~25%, ~50%, ~90%, 100%.
    let thresholds: &[(&str, i32)] = &[
        ("0%", 0),
        ("0.1%", 1),
        ("1%", 10),
        ("10%", 100),
        ("25%", 250),
        ("50%", 500),
        ("90%", 900),
        ("100%", 1000),
    ];

    for version in [DataPageVersion::V1, DataPageVersion::V2] {
        let file = write_par1(
            std::slice::from_ref(&batch),
            writer_props_all_encodings(version, n),
        );
        let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();

        // Also build a requested schema reading `str_dict` and `dict_fallback` as Arrow Dictionary.
        let mut dict_fields: Vec<Arc<Field>> = meta
            .arrow_schema()
            .fields()
            .iter()
            .map(|f| {
                if f.name() == "str_dict" || f.name() == "dict_fallback" {
                    Arc::new(Field::new(
                        f.name(),
                        DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
                        f.is_nullable(),
                    ))
                } else {
                    Arc::clone(f)
                }
            })
            .collect();
        let dict_schema = Arc::new(Schema::new(std::mem::take(&mut dict_fields)));
        let dict_meta = meta.clone().with_requested_schema(dict_schema).unwrap();

        for (filter_col, mode_name) in [("k_clust", "clustered"), ("k_scat", "scattered")] {
            for &(sel_label, thresh) in thresholds {
                let filter = Filter::Pred {
                    column: ColumnSelector::Name(filter_col.into()),
                    pred: Predicate::Range {
                        lower: None,
                        upper: Some((ScalarValue::Int32(thresh), false)),
                    },
                    null_allowed: false,
                };
                let expected = evaluate_file(
                    &file,
                    &meta,
                    &ReferenceQuery::new()
                        .with_columns(payload_projection.clone())
                        .with_filter(filter.clone()),
                )
                .unwrap();

                let dec = meta
                    .scan(
                        ScanOptions::new()
                            .with_columns(payload_projection.clone())
                            .with_filter(filter.clone())
                            .with_pruning(PruningOptions::DECODE_ONLY)
                            .with_batch_size(4096),
                    )
                    .unwrap();
                let got = drive_decoder(dec, &file);
                assert_batches_eq_exact(
                    &got,
                    &expected.batches,
                    &format!("{version:?} {mode_name} {sel_label}"),
                );
            }
        }

        // Verify Arrow Dictionary target (`DictFamily::select_page`) across both
        // pure dictionary pages and mid-chunk PLAIN fallback pages.
        for (filter_col, thresh) in [("k_clust", 500), ("k_scat", 150)] {
            let filter = Filter::Pred {
                column: ColumnSelector::Name(filter_col.into()),
                pred: Predicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int32(thresh), false)),
                },
                null_allowed: false,
            };
            let proj = Columns::Names(vec!["str_dict".into(), "dict_fallback".into()]);
            let expected = evaluate_file(
                &file,
                &dict_meta,
                &ReferenceQuery::new()
                    .with_columns(proj.clone())
                    .with_filter(filter.clone()),
            )
            .unwrap();
            let dec = dict_meta
                .scan(
                    ScanOptions::new()
                        .with_columns(proj)
                        .with_filter(filter)
                        .with_pruning(PruningOptions::DECODE_ONLY),
                )
                .unwrap();
            let got = drive_decoder(dec, &file);
            assert_batches_eq_exact(
                &got,
                &expected.batches,
                &format!("{version:?} arrow-dict {filter_col}"),
            );
        }
    }
}

#[test]
fn dense_scattered_plain_values_span_page_boundaries() {
    const PAGE: usize = 512;
    const BATCH: usize = 8192;
    const ROWS: usize = 2 * BATCH;
    let schema = Arc::new(Schema::new(vec![
        Field::new("plain", DataType::Int64, false),
        Field::new("nullable", DataType::Int64, true),
        Field::new("strings", DataType::Utf8, true),
        Field::new("d32", DataType::Decimal32(9, 2), true),
        Field::new("d64", DataType::Decimal64(18, 3), false),
        Field::new("key", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from_iter_values((0..ROWS).map(|i| i as i64))),
            Arc::new(Int64Array::from_iter(
                (0..ROWS).map(|i| (i % 11 != 0).then_some(!(i as i64))),
            )),
            Arc::new(StringArray::from_iter((0..ROWS).map(|i| {
                (i % 13 != 0).then_some(["", "日本語", "hello", "🦀"][i % 4])
            }))),
            Arc::new(
                Decimal32Array::from_iter(
                    (0..ROWS).map(|i| (i % 7 != 0).then_some((i as i32 - BATCH as i32) * 127)),
                )
                .with_precision_and_scale(9, 2)
                .unwrap(),
            ),
            Arc::new(
                Decimal64Array::from_iter_values(
                    (0..ROWS).map(|i| (i as i64 - BATCH as i64) * 1_000_000_007),
                )
                .with_precision_and_scale(18, 3)
                .unwrap(),
            ),
            Arc::new(Int32Array::from_iter_values(
                (0..ROWS).map(|i| ((i * 37) % 100) as i32),
            )),
        ],
    )
    .unwrap();
    let file = write_par1(
        &[batch],
        WriteOptions::new()
            .with_dictionary(false)
            .with_encoding(Encoding::PLAIN)
            .with_data_page_rows(PAGE)
            .with_max_row_group_rows(Some(ROWS)),
    );
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let parquet_schema = meta.footer().schema();
    assert_eq!(
        parquet_schema.column(3).physical_type(),
        PhysicalType::INT32
    );
    assert_eq!(
        parquet_schema.column(4).physical_type(),
        PhysicalType::INT64
    );
    for cols in [
        &["plain"][..],
        &["plain", "nullable", "strings", "d32", "d64"][..],
        &["d32", "d64"][..],
    ] {
        let projection = Columns::Names(cols.iter().map(|&c| c.to_owned()).collect());
        for threshold in [0, 1, 10, 25, 50, 90, 100] {
            let filter = Filter::Pred {
                column: ColumnSelector::Name("key".into()),
                pred: Predicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int32(threshold), false)),
                },
                null_allowed: false,
            };
            let expected = evaluate_file(
                &file,
                &meta,
                &ReferenceQuery::new()
                    .with_columns(projection.clone())
                    .with_filter(filter.clone()),
            )
            .unwrap();
            let options = || {
                ScanOptions::new()
                    .with_columns(projection.clone())
                    .with_filter(filter.clone())
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_fetch_policy(FetchPolicy::RowGroup)
                    .with_batch_size(BATCH)
            };
            let got = drive_decoder(meta.scan(options()).unwrap(), &file);
            assert_batches_eq_exact(&got, &expected.batches, &format!("{cols:?}, {threshold}%"));
            assert!(got.iter().all(|b| b.num_rows() <= BATCH));
            if threshold == 50 {
                assert!(
                    got.len() <= ROWS / BATCH,
                    "{cols:?}: scattered selection split into {} batches",
                    got.len()
                );
                let limited =
                    drive_decoder(meta.scan(options().with_batch_bytes(4096)).unwrap(), &file);
                assert!(
                    limited.len() > got.len(),
                    "{cols:?}: byte budget did not split the output"
                );
                assert_batches_eq_exact(
                    &limited,
                    &expected.batches,
                    &format!("{cols:?}, byte budget"),
                );
            }
        }
    }
}

#[test]
fn selective_decode_small_batch_bytes_mid_window_short_reads() {
    let n = 600usize;
    let batch = build_all_encodings_batch(n);
    let file = write_par1(&[batch], writer_props_all_encodings(DataPageVersion::V2, n));
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    let proj = Columns::Names(vec![
        "str_plain".into(),
        "lstr_plain".into(),
        "str_dict".into(),
        "dict_fallback".into(),
        "str_dlen".into(),
        "str_dba".into(),
        "view_dba".into(),
        "flba_opt".into(),
    ]);

    for (filter_col, label) in [("k_scat", "scattered"), ("k_clust", "clustered")] {
        let filter = Filter::Pred {
            column: ColumnSelector::Name(filter_col.into()),
            pred: Predicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(200), false)),
            },
            null_allowed: false,
        };
        for &(budget, offset, limit) in &[
            (192usize, 0usize, None),
            (64usize, 7usize, Some(25usize)),
            (128usize, 0usize, Some(40usize)),
        ] {
            let mut query = ReferenceQuery::new()
                .with_columns(proj.clone())
                .with_filter(filter.clone())
                .with_offset(offset);
            if let Some(l) = limit {
                query = query.with_limit(l);
            }
            let expected = evaluate_file(&file, &meta, &query).unwrap();

            let mut opts = ScanOptions::new()
                .with_columns(proj.clone())
                .with_filter(filter.clone())
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_bytes(budget)
                .with_offset(offset);
            if let Some(l) = limit {
                opts = opts.with_limit(l);
            }
            let got = drive_decoder(meta.scan(opts).unwrap(), &file);
            assert!(
                got.len() > 1,
                "small batch_bytes={budget} should split output across multiple batches ({label})"
            );
            assert_batches_eq_exact(
                &got,
                &expected.batches,
                &format!("short-read budget={budget} off={offset} lim={limit:?} {label}"),
            );
        }
    }
}

#[test]
fn native_delta_and_split_selections_span_pages() {
    const ROWS: usize = 4096;
    const PAGE: usize = 127;
    const BATCH: usize = 768;
    let floats = [
        -0.0,
        0.0,
        f64::from_bits(0x7ff8_0123_4567_89ab),
        f64::from_bits(0xfff8_0000_0000_1234),
        -7.5,
    ];
    for version in [DataPageVersion::V1, DataPageVersion::V2] {
        for nullable in [false, true] {
            let schema = Arc::new(Schema::new(vec![
                Field::new("delta", DataType::Int64, nullable),
                Field::new("split", DataType::Float64, nullable),
                Field::new("key", DataType::Int32, false),
            ]));
            let present = |i: usize| !nullable || (i / PAGE % 5 != 1 && i % 11 != 1);
            let batch = RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(Int64Array::from_iter(
                        (0..ROWS).map(|i| present(i).then_some(3 * i as i64 - 4000)),
                    )),
                    Arc::new(Float64Array::from_iter(
                        (0..ROWS).map(|i| present(i).then_some(floats[i % floats.len()])),
                    )),
                    Arc::new(Int32Array::from_iter_values(
                        (0..ROWS).map(|i| ((i * 37 + 71) % 100) as i32),
                    )),
                ],
            )
            .unwrap();
            let props = WriteOptions::new()
                .with_data_page_version(version)
                .with_dictionary(false)
                .with_column(
                    ColumnPath::from("delta"),
                    ColumnOptions::new().with_encoding(Encoding::DELTA_BINARY_PACKED),
                )
                .with_column(
                    ColumnPath::from("split"),
                    ColumnOptions::new().with_encoding(Encoding::BYTE_STREAM_SPLIT),
                )
                .with_data_page_rows(PAGE)
                .with_max_row_group_rows(Some(ROWS));
            let file = write_par1(&[batch], props);
            let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
            let rg = meta.row_group(0).unwrap();
            assert!(
                rg.column(ColumnSelector::leaf(0))
                    .unwrap()
                    .encodings_mask()
                    .is_set(Encoding::DELTA_BINARY_PACKED)
            );
            assert!(
                rg.column(ColumnSelector::leaf(1))
                    .unwrap()
                    .encodings_mask()
                    .is_set(Encoding::BYTE_STREAM_SPLIT)
            );
            let proj = Columns::names(["delta", "split"]);
            let filter = Filter::Pred {
                column: ColumnSelector::Name("key".into()),
                pred: Predicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int32(10), false)),
                },
                null_allowed: false,
            };
            for (offset, limit) in [(0, ROWS), (13, 173)] {
                let expected = evaluate_file(
                    &file,
                    &meta,
                    &ReferenceQuery::new()
                        .with_columns(proj.clone())
                        .with_filter(filter.clone())
                        .with_offset(offset)
                        .with_limit(limit),
                )
                .unwrap();
                for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
                    let dec = meta
                        .scan(
                            ScanOptions::new()
                                .with_columns(proj.clone())
                                .with_filter(filter.clone())
                                .with_fetch_policy(policy)
                                .with_pruning(PruningOptions::DECODE_ONLY)
                                .with_batch_size(BATCH)
                                .with_offset(offset)
                                .with_limit(limit),
                        )
                        .unwrap();
                    let got = drive_decoder(dec, &file);
                    let label =
                        format!("{version:?} {policy:?} nullable={nullable} offset={offset}");
                    assert_batches_eq_exact(&got, &expected.batches, &label);
                    assert!(
                        got.len() <= ROWS.div_ceil(BATCH),
                        "{label}: produced {} batches for {} pages",
                        got.len(),
                        ROWS.div_ceil(PAGE)
                    );
                    let seen = got
                        .iter()
                        .flat_map(|b| {
                            b.column(1)
                                .as_any()
                                .downcast_ref::<Float64Array>()
                                .unwrap()
                                .iter()
                        })
                        .flatten()
                        .map(f64::to_bits)
                        .collect::<Vec<_>>();
                    for special in [floats[0], floats[2], floats[3]] {
                        assert!(
                            seen.contains(&special.to_bits()),
                            "{label}: lost float bits"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn selective_decode_float_signed_zero_and_nan_bits() {
    let n = 512usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k_scat", DataType::Int32, false),
        Field::new("k_clust", DataType::Int32, false),
        Field::new("f32_plain", DataType::Float32, true),
        Field::new("f64_plain", DataType::Float64, true),
        Field::new("f64_dict", DataType::Float64, true),
        Field::new("f64_bss", DataType::Float64, true),
    ]));

    let nan32_payload = f32::from_bits(0x7fc0_1234);
    let nan64_payload = f64::from_bits(0x7ff8_0000_0000_1234);
    let f32_vals: [Option<f32>; 7] = [
        Some(-0.0_f32),
        Some(0.0_f32),
        Some(nan32_payload),
        Some(f32::NEG_INFINITY),
        Some(f32::INFINITY),
        None,
        Some(-42.5_f32),
    ];
    let f64_vals: [Option<f64>; 7] = [
        Some(-0.0_f64),
        Some(0.0_f64),
        Some(nan64_payload),
        Some(f64::NEG_INFINITY),
        Some(f64::INFINITY),
        None,
        Some(-42.5_f64),
    ];

    let k_scat: Int32Array = (0..n as i32).map(|i| (i * 19) % 100).collect();
    let k_clust: Int32Array = (0..n as i32).map(|i| ((i / 48) * 19) % 100).collect();
    let f32_plain: Float32Array = (0..n).map(|i| f32_vals[i % f32_vals.len()]).collect();
    let f64_plain: Float64Array = (0..n).map(|i| f64_vals[i % f64_vals.len()]).collect();
    let f64_dict: Float64Array = (0..n).map(|i| f64_vals[i % f64_vals.len()]).collect();
    let f64_bss: Float64Array = (0..n).map(|i| f64_vals[i % f64_vals.len()]).collect();

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(k_scat),
            Arc::new(k_clust),
            Arc::new(f32_plain),
            Arc::new(f64_plain),
            Arc::new(f64_dict),
            Arc::new(f64_bss),
        ],
    )
    .unwrap();

    let props = WriteOptions::new()
        .with_dictionary(false)
        .with_column(
            ColumnPath::from("f64_dict"),
            ColumnOptions::new().with_dictionary(true),
        )
        .with_column(
            ColumnPath::from("f64_bss"),
            ColumnOptions::new().with_encoding(Encoding::BYTE_STREAM_SPLIT),
        )
        .with_data_page_rows(64)
        .with_max_row_group_rows(Some(n));
    let file = write_par1(&[batch], props);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let proj = Columns::Names(vec![
        "f32_plain".into(),
        "f64_plain".into(),
        "f64_dict".into(),
        "f64_bss".into(),
    ]);

    // Test sparse (< 25% trailing_zeros gather), dense (>= 25% compact_into),
    // and clustered (>= 32 run skip) masks.
    for (filter_col, thresh, label) in [
        ("k_scat", 10, "sparse-10%"),
        ("k_scat", 40, "dense-40%"),
        ("k_clust", 50, "clustered-50%"),
    ] {
        let filter = Filter::Pred {
            column: ColumnSelector::Name(filter_col.into()),
            pred: Predicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(thresh), false)),
            },
            null_allowed: false,
        };
        let expected = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery::new()
                .with_columns(proj.clone())
                .with_filter(filter.clone()),
        )
        .unwrap();
        let dec = meta
            .scan(
                ScanOptions::new()
                    .with_columns(proj.clone())
                    .with_filter(filter)
                    .with_pruning(PruningOptions::DECODE_ONLY),
            )
            .unwrap();
        let got = drive_decoder(dec, &file);
        assert_batches_eq_exact(&got, &expected.batches, label);

        // Explicitly assert bit-exact `-0.0` sign bits and `NaN` payloads survive.
        let mut saw_neg_zero_f32 = false;
        let mut saw_neg_zero_f64 = false;
        let mut saw_nan_f64_payload = false;
        for b in &got {
            let a32 = b.column(0).as_any().downcast_ref::<Float32Array>().unwrap();
            let a64 = b.column(1).as_any().downcast_ref::<Float64Array>().unwrap();
            for row in 0..b.num_rows() {
                if a32.is_valid(row) && a32.value(row).to_bits() == (-0.0_f32).to_bits() {
                    saw_neg_zero_f32 = true;
                }
                if a64.is_valid(row) {
                    let bits = a64.value(row).to_bits();
                    if bits == (-0.0_f64).to_bits() {
                        saw_neg_zero_f64 = true;
                    }
                    if bits == nan64_payload.to_bits() {
                        saw_nan_f64_payload = true;
                    }
                }
            }
        }
        assert!(saw_neg_zero_f32, "{label}: -0.0 f32 sign bit preserved");
        assert!(saw_neg_zero_f64, "{label}: -0.0 f64 sign bit preserved");
        assert!(
            saw_nan_f64_payload,
            "{label}: NaN f64 payload bit pattern preserved"
        );
    }
}

#[test]
fn selective_decode_utf8_replace_and_skipped_invalid_plain_utf8() {
    let n = 400usize;
    let write_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("s_plain", DataType::Binary, true),
        Field::new("v_plain", DataType::Binary, true),
        Field::new("s_dlen", DataType::Binary, true),
        Field::new("s_dba", DataType::Binary, true),
        Field::new("s_dict", DataType::Binary, true),
    ]));

    let mut k = Vec::with_capacity(n);
    let mut s_plain: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
    let mut v_plain: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
    let mut s_dlen: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
    let mut s_dba: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);
    let mut s_dict: Vec<Option<Vec<u8>>> = Vec::with_capacity(n);

    for i in 0..n {
        let key = match i % 10 {
            0..=2 => 0,
            5..=6 => 1,
            _ => 2,
        };
        k.push(key);
        // Short adjacent runs keep the scattered decoder active. Valid runs
        // include an empty, an inline multibyte and a long external value.
        let bytes = if key == 0 {
            match i % 10 {
                0 => Vec::new(),
                1 => "é".as_bytes().to_vec(),
                _ => format!("valid-selected-row-{i:04}-payload-text").into_bytes(),
            }
        } else if key == 1 {
            let mut b = format!("bad-row-{i:04}-").into_bytes();
            b.extend_from_slice(&[0xFF, 0xFE, b'!', b'-', b'e', b'n', b'd']);
            b
        } else {
            vec![0x80, 0xFF, b'x', b'y', b'z', 0xC0, 0xAF, (i % 127) as u8]
        };
        let opt = (i % 11 != 0).then_some(bytes);
        s_plain.push(opt.clone());
        v_plain.push(opt.clone());
        s_dlen.push(opt.clone());
        s_dba.push(opt.clone());
        s_dict.push((i % 11 != 0).then(|| {
            if key == 0 {
                b"dict-valid-entry".to_vec()
            } else {
                vec![b'd', 0xFF, b'x', (key as u8) + b'0']
            }
        }));
    }

    let batch = RecordBatch::try_new(
        write_schema,
        vec![
            Arc::new(Int32Array::from(k.clone())),
            Arc::new(BinaryArray::from_opt_vec(
                s_plain.iter().map(|v| v.as_deref()).collect(),
            )),
            Arc::new(BinaryArray::from_opt_vec(
                v_plain.iter().map(|v| v.as_deref()).collect(),
            )),
            Arc::new(BinaryArray::from_opt_vec(
                s_dlen.iter().map(|v| v.as_deref()).collect(),
            )),
            Arc::new(BinaryArray::from_opt_vec(
                s_dba.iter().map(|v| v.as_deref()).collect(),
            )),
            Arc::new(BinaryArray::from_opt_vec(
                s_dict.iter().map(|v| v.as_deref()).collect(),
            )),
        ],
    )
    .unwrap();

    let props = WriteOptions::new()
        .with_dictionary(false)
        .with_column(
            ColumnPath::from("s_dict"),
            ColumnOptions::new().with_dictionary(true),
        )
        .with_column(
            ColumnPath::from("s_plain"),
            ColumnOptions::new().with_encoding(Encoding::PLAIN),
        )
        .with_column(
            ColumnPath::from("v_plain"),
            ColumnOptions::new().with_encoding(Encoding::PLAIN),
        )
        .with_column(
            ColumnPath::from("s_dlen"),
            ColumnOptions::new().with_encoding(Encoding::DELTA_LENGTH_BYTE_ARRAY),
        )
        .with_column(
            ColumnPath::from("s_dba"),
            ColumnOptions::new().with_encoding(Encoding::DELTA_BYTE_ARRAY),
        )
        .with_data_page_rows(80)
        .with_max_row_group_rows(Some(n));
    let file = write_par1(&[batch], props);

    let read_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("s_plain", DataType::Utf8, true),
        Field::new("v_plain", DataType::Utf8View, true),
        Field::new("s_dlen", DataType::Utf8, true),
        Field::new("s_dba", DataType::Utf8, true),
        Field::new("s_dict", DataType::Utf8, true),
    ]));

    // 1) Utf8Mode::Replace on scattered rows containing invalid UTF-8 (`k == 1`).
    let cfg_replace =
        OpenOptions::new().with_schema(SchemaOptions::new().with_utf8_mode(Utf8Mode::Replace));
    let meta_replace = ParquetFile::open(&file, cfg_replace)
        .unwrap()
        .with_requested_schema(Arc::clone(&read_schema))
        .unwrap();
    let filter_bad = Filter::Pred {
        column: ColumnSelector::Name("k".into()),
        pred: Predicate::Eq(ScalarValue::Int32(1)),
        null_allowed: false,
    };
    let proj_all_str = Columns::Names(vec![
        "s_plain".into(),
        "v_plain".into(),
        "s_dlen".into(),
        "s_dba".into(),
        "s_dict".into(),
    ]);
    let expected = evaluate_file(
        &file,
        &meta_replace,
        &ReferenceQuery::new()
            .with_columns(proj_all_str.clone())
            .with_filter(filter_bad.clone()),
    )
    .unwrap();
    let dec = meta_replace
        .scan(
            ScanOptions::new()
                .with_columns(proj_all_str)
                .with_filter(filter_bad.clone())
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .unwrap();
    let got = drive_decoder(dec, &file);
    assert_batches_eq_exact(
        &got,
        &expected.batches,
        "Utf8Mode::Replace selective decode",
    );

    // 2) Utf8Mode::Strict with invalid UTF-8 only on unselected PLAIN rows (`k == 0`):
    //    PlainSelect jumps unselected rows without validating UTF-8 so reading
    //    `s_plain` and `v_plain` succeeds!
    let meta_strict = ParquetFile::open(&file, OpenOptions::default())
        .unwrap()
        .with_requested_schema(read_schema)
        .unwrap();
    let filter_valid = Filter::Pred {
        column: ColumnSelector::Name("k".into()),
        pred: Predicate::Eq(ScalarValue::Int32(0)),
        null_allowed: false,
    };
    let proj_plain = Columns::Names(vec!["s_plain".into(), "v_plain".into()]);
    let dec_strict = meta_strict
        .scan(
            ScanOptions::new()
                .with_columns(proj_plain)
                .with_filter(filter_valid)
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .unwrap();
    let got_strict = drive_decoder(dec_strict, &file);
    let expected: Vec<_> = s_plain
        .iter()
        .zip(&k)
        .filter(|(_, key)| **key == 0)
        .map(|(bytes, _)| bytes.as_deref().map(|b| std::str::from_utf8(b).unwrap()))
        .collect();
    let offsets: Vec<_> = got_strict
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .iter()
        })
        .collect();
    let views: Vec<_> = got_strict
        .iter()
        .flat_map(|b| {
            b.column(1)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap()
                .iter()
        })
        .collect();
    assert_eq!(offsets, expected);
    assert_eq!(views, expected);

    for name in ["s_plain", "v_plain"] {
        let mut reader = meta_strict
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::names([name]))
                    .with_filter(filter_bad.clone())
                    .with_pruning(PruningOptions::DECODE_ONLY),
            )
            .map(|r| r.into_reader(&file))
            .unwrap();
        let error = reader.next().unwrap().unwrap_err();
        assert!(
            matches!(error.kind(), par1_arrow::reader::ParquetErrorKind::General(msg) if msg == "invalid UTF-8 in a byte array value"),
            "{name}: {error}"
        );
    }
}

#[test]
fn selective_decode_utf8_view_compacts_sparse_page_buffers() {
    let n = 1000usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k_scat", DataType::Int32, false),
        Field::new("k_clust", DataType::Int32, false),
        Field::new("k_clust_multi", DataType::Int32, false),
        Field::new("text", DataType::Utf8View, false),
    ]));

    let pad = "x".repeat(180);
    let k_scat: Int32Array = (0..n as i32).map(|i| i % 20).collect();
    let k_clust: Int32Array = (0..n as i32).map(|i| i32::from(i >= 50)).collect();
    let k_clust_multi: Int32Array = (0..n as i32)
        .map(|i| i32::from(!((0..40).contains(&i) || (500..540).contains(&i))))
        .collect();
    // 1000 rows * ~200B = ~200 KB in one PLAIN data page.
    let text: StringViewArray = (0..n).map(|i| Some(format!("row-{i:04}-{pad}"))).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(k_scat),
            Arc::new(k_clust),
            Arc::new(k_clust_multi),
            Arc::new(text),
        ],
    )
    .unwrap();

    let props = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_bytes(1024 * 1024)
        .with_data_page_rows(n)
        .with_max_row_group_rows(Some(n));
    let file = write_par1(&[batch], props);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let proj = Columns::Names(vec!["text".into()]);

    // Low selectivity (5%–8% out of ~200 KB page) in scattered, single-run
    // clustered (trimmed to All), and multi-run clustered (avg_run >= 32)
    // modes MUST compact data_buffers().
    for (col, label) in [
        ("k_scat", "scattered-5%"),
        ("k_clust", "clustered-single-5%"),
        ("k_clust_multi", "clustered-multi-8%"),
    ] {
        let filter = Filter::Pred {
            column: ColumnSelector::Name(col.into()),
            pred: Predicate::Eq(ScalarValue::Int32(0)),
            null_allowed: false,
        };
        let expected = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery::new()
                .with_columns(proj.clone())
                .with_filter(filter.clone()),
        )
        .unwrap();
        let dec = meta
            .scan(
                ScanOptions::new()
                    .with_columns(proj.clone())
                    .with_filter(filter)
                    .with_pruning(PruningOptions::DECODE_ONLY),
            )
            .unwrap();
        let got = drive_decoder(dec, &file);
        assert_batches_eq_exact(&got, &expected.batches, label);

        let mut total_buf_bytes = 0usize;
        let mut total_str_bytes = 0usize;
        for b in &got {
            let v = b
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            total_buf_bytes += v.data_buffers().iter().map(|buf| buf.len()).sum::<usize>();
            for row in 0..v.len() {
                total_str_bytes += v.value(row).len();
            }
        }
        assert!(
            total_str_bytes > 8_000,
            "{label}: expected ~9.5 KB surviving"
        );
        assert_eq!(
            total_buf_bytes, total_str_bytes,
            "{label}: sparse Utf8View data buffers must compact to exact surviving string bytes, not pin the ~200 KB page buffer"
        );
    }

    // High selectivity (90% >= 75%) preserves exact output without over-copying.
    let filter_90 = Filter::Pred {
        column: ColumnSelector::Name("k_scat".into()),
        pred: Predicate::Range {
            lower: None,
            upper: Some((ScalarValue::Int32(18), false)),
        },
        null_allowed: false,
    };
    let expected_90 = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_columns(proj.clone())
            .with_filter(filter_90.clone()),
    )
    .unwrap();
    let dec_90 = meta
        .scan(
            ScanOptions::new()
                .with_columns(proj)
                .with_filter(filter_90)
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .unwrap();
    let got_90 = drive_decoder(dec_90, &file);
    assert_batches_eq_exact(&got_90, &expected_90.batches, "scattered-90%");
}

/// A `Utf8View` column filtered by its own `<> ''` keeps the decoded
/// dictionary's buffer when its dictionary keys are peeked at a low pass
/// ratio, rather than copying the surviving strings of each batch, and
/// matches the reference evaluator at low and high pass ratios, across
/// dictionary-encoded pages and their `PLAIN` fallback.
#[test]
fn self_filtered_view_dictionary_keeps_shared_buffers() {
    let n = 8192usize;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "text",
        DataType::Utf8View,
        true,
    )]));
    let phrase = |k: usize| format!("phrase-{:02}-abcdefghij", k % 40);
    let not_empty = Filter::Pred {
        column: ColumnSelector::Name("text".into()),
        pred: Predicate::NotEq(ScalarValue::Bytes(Bytes::new())),
        null_allowed: false,
    };
    let read = |file: &Bytes, label: &str| {
        let meta = ParquetFile::open(file, OpenOptions::default()).unwrap();
        let expected = evaluate_file(
            file,
            &meta,
            &ReferenceQuery::new()
                .with_columns(Columns::Names(vec!["text".into()]))
                .with_filter(not_empty.clone()),
        )
        .unwrap();
        let dec = meta
            .scan(
                ScanOptions::new()
                    .with_columns(Columns::Names(vec!["text".into()]))
                    .with_filter(not_empty.clone())
                    .with_batch_size(512),
            )
            .unwrap();
        let got = drive_decoder(dec, file);
        assert_batches_eq_exact(&got, &expected.batches, label);
        got
    };

    for (label, keep) in [
        (
            "low-pass",
            (|i: usize| i.is_multiple_of(20)) as fn(usize) -> bool,
        ),
        ("high-pass", |i: usize| !i.is_multiple_of(20)),
    ] {
        let values = |i: usize| {
            if i % 97 == 5 {
                None
            } else if keep(i) {
                Some(phrase(i / 3))
            } else {
                Some(String::new())
            }
        };

        // Every page dictionary-encoded: each long surviving value points
        // into the one dictionary buffer of the row group.
        let text: StringViewArray = (0..n).map(values).collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(text)]).unwrap();
        let file = write_par1(
            &[batch],
            WriteOptions::new()
                .with_dictionary(true)
                .with_data_page_rows(700)
                .with_max_row_group_rows(Some(n)),
        );
        let got = read(&file, &format!("{label} dictionary"));
        let mut buffers: Vec<*const u8> = got
            .iter()
            .flat_map(|b| {
                let v = b
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap();
                v.data_buffers()
                    .iter()
                    .map(|buf| buf.as_ptr())
                    .collect::<Vec<_>>()
            })
            .collect();
        buffers.sort_unstable();
        buffers.dedup();
        // Many 512-row windows feed the output, each compacted on its own
        // if compaction applied.
        assert!(got.iter().map(RecordBatch::num_rows).sum::<usize>() > 300);
        assert_eq!(
            buffers.len(),
            1,
            "{label}: surviving dictionary strings must share the dictionary buffer"
        );

        // Unique values after the first half overflow the dictionary, so
        // later pages fall back to PLAIN.
        let text: StringViewArray = (0..n)
            .map(|i| {
                values(i).map(|v| match (i >= n / 2, v.is_empty()) {
                    (true, false) => format!("unique-{i:05}-abcdefghij"),
                    _ => v,
                })
            })
            .collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(text)]).unwrap();
        let file = write_par1(
            &[batch],
            WriteOptions::new()
                .with_dictionary(true)
                .with_dictionary_page_bytes(2048)
                .with_data_page_rows(700)
                .with_max_row_group_rows(Some(n)),
        );
        read(&file, &format!("{label} dictionary then PLAIN"));
    }
}

/// `<> ''` and `= ''` on PLAIN string and binary pages, on a column only
/// filtered and on one also output, match the reference evaluator with
/// nulls and either null policy, and a strict string column still rejects
/// invalid UTF-8 in any row the predicate evaluates, whatever its result.
#[test]
fn plain_empty_comparisons_match_reference_and_check_utf8() {
    let n = 3000usize;
    let write_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("s", DataType::Binary, true),
    ]));
    let value = |i: usize| -> Option<Vec<u8>> {
        if i % 97 == 3 {
            return None;
        }
        Some(match i % 8 {
            0 => format!("value-{i:05}-with-a-long-payload").into_bytes(),
            1 => "é".as_bytes().to_vec(),
            2 if i.is_multiple_of(3) => vec![b'y'; 130],
            _ => Vec::new(),
        })
    };
    let write = |values: &[Option<Vec<u8>>]| {
        let batch = RecordBatch::try_new(
            Arc::clone(&write_schema),
            vec![
                Arc::new(Int32Array::from_iter_values(0..values.len() as i32)),
                Arc::new(BinaryArray::from_opt_vec(
                    values.iter().map(|v| v.as_deref()).collect(),
                )),
            ],
        )
        .unwrap();
        write_par1(
            &[batch],
            WriteOptions::new()
                .with_dictionary(false)
                .with_column(
                    ColumnPath::from("s"),
                    ColumnOptions::new().with_encoding(Encoding::PLAIN),
                )
                .with_data_page_rows(256)
                .with_max_row_group_rows(Some(values.len())),
        )
    };
    let open = |file: &Bytes, ty: &DataType| {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("s", ty.clone(), true),
        ]));
        ParquetFile::open(file, OpenOptions::default())
            .unwrap()
            .with_requested_schema(schema)
            .unwrap()
    };
    let filter = |want_empty: bool, null_allowed: bool| {
        let empty = ScalarValue::Bytes(Bytes::new());
        Filter::Pred {
            column: ColumnSelector::Name("s".into()),
            pred: if want_empty {
                Predicate::Eq(empty)
            } else {
                Predicate::NotEq(empty)
            },
            null_allowed,
        }
    };
    let read_options = |projection: &Columns, filter: &Filter| {
        ScanOptions::new()
            .with_columns(projection.clone())
            .with_filter(filter.clone())
            .with_pruning(PruningOptions::DECODE_ONLY)
            .with_batch_size(256)
    };
    let filter_only = Columns::Names(vec!["id".into()]);
    let with_output = Columns::Names(vec!["id".into(), "s".into()]);

    let values: Vec<_> = (0..n).map(value).collect();
    let file = write(&values);
    for ty in [DataType::Utf8View, DataType::Utf8, DataType::BinaryView] {
        let meta = open(&file, &ty);
        for want_empty in [false, true] {
            for null_allowed in [false, true] {
                let filter = filter(want_empty, null_allowed);
                for projection in [&filter_only, &with_output] {
                    let label =
                        format!("{ty} empty={want_empty} nulls={null_allowed} {projection:?}");
                    let expected = evaluate_file(
                        &file,
                        &meta,
                        &ReferenceQuery::new()
                            .with_columns(projection.clone())
                            .with_filter(filter.clone()),
                    )
                    .unwrap();
                    let dec = meta.scan(read_options(projection, &filter)).unwrap();
                    let got = drive_decoder(dec, &file);
                    assert_batches_eq_exact(&got, &expected.batches, &label);
                    let dec = meta
                        .scan(
                            read_options(projection, &filter)
                                .with_pruning(PruningOptions::default()),
                        )
                        .unwrap();
                    let got = drive_decoder(dec, &file);
                    assert_batches_eq_exact(&got, &expected.batches, &format!("{label} pruned"));
                }
            }
        }
    }

    // With a filter on `id` before or after it, in a fixed order, the
    // string filter sees narrowed windows or is not the last to run.
    let id_above = Filter::Pred {
        column: ColumnSelector::Name("id".into()),
        pred: Predicate::Range {
            lower: Some((ScalarValue::Int32(1000), false)),
            upper: None,
        },
        null_allowed: false,
    };
    let meta = open(&file, &DataType::Utf8View);
    for want_empty in [false, true] {
        let s_filter = filter(want_empty, false);
        for filters in [
            [id_above.clone(), s_filter.clone()],
            [s_filter.clone(), id_above.clone()],
        ] {
            let label = format!("empty={want_empty} {filters:?}");
            let expected = evaluate_file(
                &file,
                &meta,
                &ReferenceQuery::new()
                    .with_columns(with_output.clone())
                    .with_filters(filters.clone()),
            )
            .unwrap();
            let dec = meta
                .scan(
                    ScanOptions::new()
                        .with_columns(with_output.clone())
                        .with_filters(filters)
                        .with_filter_order(FilterOrder::Fixed)
                        .with_pruning(PruningOptions::DECODE_ONLY)
                        .with_batch_size(256),
                )
                .unwrap();
            let got = drive_decoder(dec, &file);
            assert_batches_eq_exact(&got, &expected.batches, &label);
        }
    }

    // One invalid value late in the column, which `<> ''` keeps and
    // `= ''` drops: a strict string read evaluates it either way.
    let mut values = values;
    values[2500] = Some(vec![b'b', b'a', b'd', 0xFF, 0xFE]);
    let file = write(&values);
    let meta = open(&file, &DataType::Utf8View);
    for want_empty in [false, true] {
        for projection in [&filter_only, &with_output] {
            let mut reader = meta
                .scan(read_options(projection, &filter(want_empty, false)))
                .map(|r| r.into_reader(&file))
                .unwrap();
            let error = reader
                .find_map(Result::err)
                .unwrap_or_else(|| panic!("empty={want_empty} {projection:?}: no error"));
            assert!(
                matches!(error.kind(), par1_arrow::reader::ParquetErrorKind::General(msg) if msg.starts_with("invalid UTF-8")),
                "empty={want_empty} {projection:?}: {error}"
            );
        }
    }
    let meta = open(&file, &DataType::BinaryView);
    let dec = meta
        .scan(read_options(&with_output, &filter(false, false)))
        .unwrap();
    assert!(!drive_decoder(dec, &file).is_empty());
}

/// High-density clustered selective reads spanning multiple batches of a single
/// `PLAIN` `Utf8View` page retain the shared page buffer zero-copy across
/// batches (no per-batch compaction copy), while low-density selective reads
/// direct-pack into exact surviving byte buffers.
#[test]
fn selective_decode_utf8_view_keeps_zero_copy_across_dense_page_batches() {
    for nullable in [false, true] {
        let n = 1200usize;
        let schema = Arc::new(Schema::new(vec![
            Field::new("keep_dense", DataType::Int32, false),
            Field::new("text", DataType::Utf8View, nullable),
        ]));
        let pad = "p".repeat(160);
        // Drop 1 row every 45 rows (~97.8% survival, avg_run >= 40 -> clustered).
        let keep_dense: Int32Array = (0..n as i32).map(|i| i32::from(i % 45 != 44)).collect();
        let text: StringViewArray = (0..n)
            .map(|i| {
                if nullable && i % 53 == 7 {
                    None
                } else {
                    Some(format!("row-{i:04}-{pad}"))
                }
            })
            .collect();
        let batch =
            RecordBatch::try_new(schema, vec![Arc::new(keep_dense), Arc::new(text)]).unwrap();
        let props = WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_bytes(1024 * 1024)
            .with_data_page_rows(n)
            .with_max_row_group_rows(Some(n));
        let file = write_par1(&[batch], props);
        let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let proj = Columns::Names(vec!["text".into()]);
        let filter = Filter::Pred {
            column: ColumnSelector::Name("keep_dense".into()),
            pred: Predicate::Eq(ScalarValue::Int32(1)),
            null_allowed: false,
        };
        let expected = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery::new()
                .with_columns(proj.clone())
                .with_filter(filter.clone()),
        )
        .unwrap();
        // Batch 0 reads 800 / 1200 rows (>= 50% of page) and promotes the page
        // to zero-copy; Batch 1 finishes the remaining 400 rows sharing the
        // exact same backing buffer pointer.
        let dec = meta
            .scan(
                ScanOptions::new()
                    .with_columns(proj)
                    .with_filter(filter)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_batch_size(800),
            )
            .unwrap();
        let got = drive_decoder(dec, &file);
        assert_batches_eq_exact(&got, &expected.batches, &format!("nullable={nullable}"));
        assert_eq!(got.len(), 2, "nullable={nullable}: expected 2 batches");
        let ptrs: Vec<Vec<*const u8>> = got
            .iter()
            .map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .unwrap()
                    .data_buffers()
                    .iter()
                    .map(|buf| buf.as_ptr())
                    .collect()
            })
            .collect();
        assert_eq!(
            ptrs[0].len(),
            1,
            "nullable={nullable}: batch 0 buffer count"
        );
        assert_eq!(
            ptrs[1].len(),
            1,
            "nullable={nullable}: batch 1 buffer count"
        );
        assert_eq!(
            ptrs[0][0], ptrs[1][0],
            "nullable={nullable}: batch 1 must share the zero-copy page buffer with batch 0"
        );
    }
}

/// Verifies single-pass `DictFilterMode::Select` and the `dict_len <= 64` LUT
/// across `Fixed` (`Int32`) and `Utf8View` dictionary `FilterAndOutput`
/// columns joined with `OutputOnly` columns: single-hit, `<= 64`-entry
/// multi-hit, `> 64`-entry multi-hit, nullable `null_allowed` false/true,
/// mixed whole-page zero-match skips, dictionary-to-PLAIN fallback, custom
/// `ColumnEval`, and shared `Utf8View` dictionary buffer identity.
#[test]
fn dict_select_mode_matches_reference_for_fixed_views_nulls_and_joins() {
    struct ContainsSubstr(&'static str);

    impl ArrayFilter for ContainsSubstr {
        fn filter(&self, values: &dyn Array) -> par1_format::errors::Result<BooleanArray> {
            let views = values
                .as_any()
                .downcast_ref::<StringViewArray>()
                .expect("StringViewArray");
            Ok(BooleanArray::from_iter((0..views.len()).map(|i| {
                if views.is_null(i) {
                    None
                } else {
                    Some(views.value(i).contains(self.0))
                }
            })))
        }
    }

    for nullable in [false, true] {
        let n = 6400usize;
        let schema = Arc::new(Schema::new(vec![
            // Small <= 64-entry dictionary string view column (like MobilePhoneModel).
            Field::new("model", DataType::Utf8View, nullable),
            // Small <= 64-entry dictionary integer column (like MobilePhone / RegionID).
            Field::new("small_id", DataType::Int32, nullable),
            // Wide > 64-entry dictionary integer column (200 distinct values).
            Field::new("wide_id", DataType::Int32, nullable),
            // OutputOnly high-cardinality payload column (like UserID).
            Field::new("user_id", DataType::Int64, nullable),
        ]));

        // Put empty-only pages in the middle (`1000..2000`) so whole-page
        // 0-match skips mix with matching pages in the same window.
        let model: StringViewArray = (0..n)
            .map(|i| {
                if nullable && i % 41 == 3 {
                    None
                } else if (1000..2000).contains(&i) || i % 11 != 0 {
                    Some(String::new())
                } else {
                    Some(format!("device-model-{:02}-long-suffix", (i / 11) % 45))
                }
            })
            .collect();
        let small_id: Int32Array = (0..n)
            .map(|i| {
                if nullable && i % 37 == 5 {
                    None
                } else if (2000..2600).contains(&i) {
                    Some(0)
                } else {
                    Some(((i * 7) % 50) as i32)
                }
            })
            .collect();
        let wide_id: Int32Array = (0..n)
            .map(|i| {
                if nullable && i % 43 == 2 {
                    None
                } else {
                    Some(((i * 13) % 200) as i32)
                }
            })
            .collect();
        let user_id: Int64Array = (0..n)
            .map(|i| {
                if nullable && i % 59 == 11 {
                    None
                } else {
                    Some((i as i64) * 1000 + (i % 97) as i64)
                }
            })
            .collect();

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(model),
                Arc::new(small_id),
                Arc::new(wide_id),
                Arc::new(user_id),
            ],
        )
        .unwrap();

        let props = WriteOptions::new()
            .with_dictionary(true)
            .with_data_page_rows(450)
            .with_max_row_group_rows(Some(n));
        let file = write_par1(&[batch], props);

        let filters: Vec<(&str, Filter, Columns)> = vec![
            (
                "view_not_empty_joined",
                Filter::Pred {
                    column: ColumnSelector::Name("model".into()),
                    pred: Predicate::NotEq(ScalarValue::Bytes(Bytes::new())),
                    null_allowed: false,
                },
                Columns::Names(vec!["model".into(), "small_id".into(), "user_id".into()]),
            ),
            (
                "view_not_empty_null_allowed",
                Filter::Pred {
                    column: ColumnSelector::Name("model".into()),
                    pred: Predicate::NotEq(ScalarValue::Bytes(Bytes::new())),
                    null_allowed: true,
                },
                Columns::Names(vec!["model".into(), "user_id".into()]),
            ),
            (
                "view_single_hit",
                Filter::Pred {
                    column: ColumnSelector::Name("model".into()),
                    pred: Predicate::Eq(ScalarValue::Bytes(Bytes::from_static(
                        b"device-model-07-long-suffix",
                    ))),
                    null_allowed: false,
                },
                Columns::Names(vec!["model".into(), "user_id".into()]),
            ),
            (
                "view_column_eval",
                Filter::Column {
                    column: ColumnSelector::Name("model".into()),
                    filter: Arc::new(ContainsSubstr("model-1")),
                },
                Columns::Names(vec!["model".into(), "user_id".into()]),
            ),
            (
                "fixed_small_multi_hit",
                Filter::Pred {
                    column: ColumnSelector::Name("small_id".into()),
                    pred: Predicate::In(Arc::from([
                        ScalarValue::Int32(3),
                        ScalarValue::Int32(17),
                        ScalarValue::Int32(49),
                    ])),
                    null_allowed: false,
                },
                Columns::Names(vec!["small_id".into(), "user_id".into()]),
            ),
            (
                "fixed_small_single_hit_null_allowed",
                Filter::Pred {
                    column: ColumnSelector::Name("small_id".into()),
                    pred: Predicate::Eq(ScalarValue::Int32(21)),
                    null_allowed: true,
                },
                Columns::Names(vec!["small_id".into(), "user_id".into()]),
            ),
            (
                "fixed_wide_multi_hit",
                Filter::Pred {
                    column: ColumnSelector::Name("wide_id".into()),
                    pred: Predicate::Range {
                        lower: Some((ScalarValue::Int32(175), false)),
                        upper: None,
                    },
                    null_allowed: false,
                },
                Columns::Names(vec!["wide_id".into(), "user_id".into()]),
            ),
        ];

        for (name, filter, proj) in filters {
            let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
            let expected = evaluate_file(
                &file,
                &meta,
                &ReferenceQuery::new()
                    .with_columns(proj.clone())
                    .with_filter(filter.clone()),
            )
            .unwrap();
            let dec = meta
                .scan(
                    ScanOptions::new()
                        .with_columns(proj)
                        .with_filter(filter)
                        .with_pruning(PruningOptions::DECODE_ONLY)
                        .with_batch_size(512),
                )
                .unwrap();
            let got = drive_decoder(dec, &file);
            assert_batches_eq_exact(
                &got,
                &expected.batches,
                &format!("nullable={nullable} case={name}"),
            );
            if name == "view_not_empty_joined" {
                let mut ptrs: Vec<*const u8> = got
                    .iter()
                    .flat_map(|b| {
                        b.column(0)
                            .as_any()
                            .downcast_ref::<StringViewArray>()
                            .unwrap()
                            .data_buffers()
                            .iter()
                            .map(|buf| buf.as_ptr())
                            .collect::<Vec<_>>()
                    })
                    .collect();
                ptrs.sort_unstable();
                ptrs.dedup();
                assert_eq!(
                    ptrs.len(),
                    1,
                    "nullable={nullable}: joined Utf8View DictFilterMode::Select must share one dictionary buffer"
                );
            }
        }
    }

    // Dictionary-to-PLAIN fallback mid-chunk on a FilterAndOutput Utf8View column.
    let n = 3000usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8View, true),
        Field::new("id", DataType::Int64, false),
    ]));
    let text: StringViewArray = (0..n)
        .map(|i| {
            if i < 1500 {
                if i % 5 == 0 {
                    Some(format!("dict-entry-{:02}-payload", i % 10))
                } else {
                    Some(String::new())
                }
            } else {
                // Force dictionary overflow into PLAIN pages.
                Some(format!("unique-plain-value-{i:06}-overflow-padding"))
            }
        })
        .collect();
    let id: Int64Array = (0..n as i64).collect();
    let batch = RecordBatch::try_new(schema, vec![Arc::new(text), Arc::new(id)]).unwrap();
    let props = WriteOptions::new()
        .with_dictionary(true)
        .with_dictionary_page_bytes(2048)
        .with_data_page_rows(400)
        .with_max_row_group_rows(Some(n));
    let file = write_par1(&[batch], props);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let proj = Columns::Names(vec!["text".into(), "id".into()]);
    let filter = Filter::Pred {
        column: ColumnSelector::Name("text".into()),
        pred: Predicate::NotEq(ScalarValue::Bytes(Bytes::new())),
        null_allowed: false,
    };
    let expected = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_columns(proj.clone())
            .with_filter(filter.clone()),
    )
    .unwrap();
    let dec = meta
        .scan(
            ScanOptions::new()
                .with_columns(proj)
                .with_filter(filter)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(512),
        )
        .unwrap();
    let got = drive_decoder(dec, &file);
    assert_batches_eq_exact(&got, &expected.batches, "dict_to_plain_fallback");
}

/// Multi-filter conjunctions decode trailing filter columns selectively once
/// earlier filters narrow the window, keeping `WindowColumn::Selected` columns
/// aligned across `Column`, `ColumnEval`, and `Batch` filters and skipping
/// untouched pages on trailing columns without decompressing them.
#[test]
fn multi_filter_selected_aware_execution_matches_reference_and_skips_pages() {
    struct ContainsEval(&'static str, bool);

    impl ArrayFilter for ContainsEval {
        fn filter(&self, values: &dyn Array) -> par1_format::errors::Result<BooleanArray> {
            let views = values
                .as_any()
                .downcast_ref::<StringViewArray>()
                .expect("StringViewArray");
            Ok(BooleanArray::from_iter((0..views.len()).map(|i| {
                if views.is_null(i) {
                    None
                } else {
                    let hit = views.value(i).contains(self.0);
                    Some(if self.1 { !hit } else { hit })
                }
            })))
        }
    }

    struct IdMatchesMod(i64);

    impl BatchFilter for IdMatchesMod {
        fn filter(&self, batch: &RecordBatch) -> par1_format::errors::Result<BooleanArray> {
            let ids = batch
                .column_by_name("user_id")
                .expect("user_id column")
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64Array");
            let phrases = batch
                .column_by_name("phrase")
                .expect("phrase column")
                .as_any()
                .downcast_ref::<StringViewArray>()
                .expect("StringViewArray");
            Ok(BooleanArray::from_iter((0..batch.num_rows()).map(|i| {
                if ids.is_null(i) || phrases.is_null(i) {
                    None
                } else {
                    Some(ids.value(i) % self.0 == 0 && !phrases.value(i).is_empty())
                }
            })))
        }
    }

    let n = 6000usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("phrase", DataType::Utf8View, true),
        Field::new("title", DataType::Utf8View, true),
        Field::new("url", DataType::Utf8View, true),
        Field::new("user_id", DataType::Int64, false),
    ]));
    // ~10% non-empty `phrase`, only 12 rows match `title` containing "Google"
    // clustered into 2 out of ~15 pages so most `url` pages are completely untouched.
    let phrase: StringViewArray = (0..n)
        .map(|i| {
            if i % 97 == 3 {
                None
            } else if i % 10 == 0 {
                Some(format!("query-term-{:04}-payload-text", i % 120))
            } else {
                Some(String::new())
            }
        })
        .collect();
    let title: StringViewArray = (0..n)
        .map(|i| {
            if i % 89 == 1 {
                None
            } else if matches!(i, 50 | 70 | 120 | 5100 | 5120 | 5180 | 5240) {
                Some(format!("Привет Google headline #{i}"))
            } else {
                Some(format!("Кириллица обычный заголовок страницы #{i}"))
            }
        })
        .collect();
    let url: StringViewArray = (0..n)
        .map(|i| {
            if i == 70 || i == 5120 {
                Some(format!("https://www.google.com/search?q={i}"))
            } else {
                Some(format!("https://example.org/article/path/{i:06}/details"))
            }
        })
        .collect();
    let user_id: Int64Array = (0..n as i64).collect();

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(phrase),
            Arc::new(title),
            Arc::new(url),
            Arc::new(user_id),
        ],
    )
    .unwrap();
    let props = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_rows(400)
        .with_max_row_group_rows(Some(n));
    let file = write_par1(&[batch], props);

    // 1. Q22-style 3-filter conjunction in Fixed order:
    //    `phrase <> ''` (FilterMode::Select -> WindowColumn::Selected)
    //    -> `title LIKE '%Google%'` (Selected-aware Column hook, keeps Selected)
    //    -> `url NOT LIKE '%google%'` (Selected-aware Column hook, skips untouched pages).
    let proj = Columns::Names(vec![
        "phrase".into(),
        "title".into(),
        "url".into(),
        "user_id".into(),
    ]);
    let f_phrase = Filter::Pred {
        column: ColumnSelector::Name("phrase".into()),
        pred: Predicate::NotEq(ScalarValue::Bytes(Bytes::new())),
        null_allowed: false,
    };
    let f_title = Filter::Column {
        column: ColumnSelector::Name("title".into()),
        filter: Arc::new(ContainsEval("Google", false)),
    };
    let f_url = Filter::Column {
        column: ColumnSelector::Name("url".into()),
        filter: Arc::new(ContainsEval("google", true)),
    };
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let expected = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_columns(proj.clone())
            .with_filter(f_phrase.clone())
            .with_filter(f_title.clone())
            .with_filter(f_url.clone()),
    )
    .unwrap();
    let dec = meta
        .scan(
            ScanOptions::new()
                .with_columns(proj.clone())
                .with_filter(f_phrase.clone())
                .with_filter(f_title.clone())
                .with_filter(f_url.clone())
                .with_filter_order(FilterOrder::Fixed)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(512),
        )
        .unwrap();
    let (got, metrics) = drive_decoder_with_metrics(dec, &file);
    assert_batches_eq_exact(&got, &expected.batches, "q22_fixed_selected_aware");
    assert!(
        metrics.pages_skipped > 0,
        "expected untouched url pages to be skipped without decompression"
    );

    // 2. Repeated filter on the SAME Selected column + Batch filter referencing
    //    both a Selected column (`phrase`) and an undecoded column (`user_id`).
    let f_phrase2 = Filter::Pred {
        column: ColumnSelector::Name("phrase".into()),
        pred: Predicate::StartsWith(Bytes::from_static(b"query-term-00")),
        null_allowed: false,
    };
    let f_batch = Filter::Batch {
        columns: Columns::Names(vec!["user_id".into(), "phrase".into()]),
        filter: Arc::new(IdMatchesMod(20)),
    };
    let meta2 = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let expected2 = evaluate_file(
        &file,
        &meta2,
        &ReferenceQuery::new()
            .with_columns(proj.clone())
            .with_filter(f_phrase.clone())
            .with_filter(f_phrase2.clone())
            .with_filter(f_batch.clone()),
    )
    .unwrap();
    let dec2 = meta2
        .scan(
            ScanOptions::new()
                .with_columns(proj)
                .with_filter(f_phrase)
                .with_filter(f_phrase2)
                .with_filter(f_batch)
                .with_filter_order(FilterOrder::Fixed)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(512),
        )
        .unwrap();
    let got2 = drive_decoder(dec2, &file);
    assert_batches_eq_exact(&got2, &expected2.batches, "repeated_selected_and_batch");
}

#[test]
fn plain_bytes_inverted_engine_compacts_sparse_skips_pages_and_checks_utf8() {
    let n = 8000usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("phrase", DataType::Utf8View, true),
        Field::new("title", DataType::Utf8View, true),
        Field::new("url", DataType::Utf8View, true),
        Field::new("gate", DataType::Int32, false),
    ]));

    let phrase: StringViewArray = (0..n)
        .map(|i| {
            if i % 101 == 7 {
                None
            } else if i % 8 == 0 {
                Some(format!("search-phrase-{i:05}-padding-text"))
            } else {
                Some(String::new())
            }
        })
        .collect();
    let title: StringViewArray = (0..n)
        .map(|i| {
            if i % 113 == 5 {
                None
            } else if matches!(i, 40 | 80 | 120 | 7120 | 7160 | 7200) {
                Some(format!("Привет Google headline #{i} with extra text"))
            } else {
                Some(format!("Кириллица обычный заголовок страницы #{i:06}"))
            }
        })
        .collect();
    let url: StringViewArray = (0..n)
        .map(|i| {
            if i % 131 == 9 {
                None
            } else if matches!(i, 80 | 512 | 2500 | 7120 | 7900) {
                Some(format!(
                    "https://www.google.com/search?q=par1&row={i:06}&pad=0123456789abcdef"
                ))
            } else {
                // Include >= 128B URLs too so masked-prefix UTF-8 validation runs.
                Some(format!(
                    "https://example.org/long/article/path/{i:06}/segment/{}",
                    "x".repeat(if i % 5 == 0 { 110 } else { 40 })
                ))
            }
        })
        .collect();
    let gate: Int32Array = (0..n as i32)
        .map(|i| i32::from((500..540).contains(&i)))
        .collect();

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(phrase),
            Arc::new(title),
            Arc::new(url),
            Arc::new(gate),
        ],
    )
    .unwrap();
    let props = WriteOptions::new()
        .with_dictionary(false)
        .with_data_page_rows(400)
        .with_max_row_group_rows(Some(n));
    let file = write_par1(&[batch], props);

    // 1. Sparse URL LIKE '%google%' (FilterAndOutput): matches reference and
    //    direct-packs surviving >12B URLs into tiny buffers (< 16 KiB total)
    //    instead of pinning ~20 x 50 KiB page buffers.
    let f_url_google = Filter::Pred {
        column: ColumnSelector::Name("url".into()),
        pred: Predicate::Like {
            pattern: Bytes::from_static(b"%google%"),
            escape: Some(b'\\'),
            negated: false,
        },
        null_allowed: false,
    };
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let expected = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_columns(Columns::names(["url"]))
            .with_filter(f_url_google.clone()),
    )
    .unwrap();
    let dec = meta
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["url"]))
                .with_filter(f_url_google.clone())
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(2048),
        )
        .unwrap();
    let got = drive_decoder(dec, &file);
    assert_batches_eq_exact(&got, &expected.batches, "sparse_url_like_google");
    let mut retained_url_bytes = 0usize;
    for b in &got {
        let sv = b
            .column(0)
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        for buf in sv.data_buffers().iter() {
            retained_url_bytes += buf.len();
        }
    }
    assert!(
        retained_url_bytes < 16 * 1024,
        "expected sparse URL LIKE survivors to direct-pack into < 16 KiB, retained {retained_url_bytes} bytes"
    );

    // 2. Consume-only (filter column not projected) + null_allowed = true.
    let f_url_not_google_null = Filter::Pred {
        column: ColumnSelector::Name("url".into()),
        pred: Predicate::Like {
            pattern: Bytes::from_static(b"%google%"),
            escape: Some(b'\\'),
            negated: true,
        },
        null_allowed: true,
    };
    let meta_c = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let expected_c = evaluate_file(
        &file,
        &meta_c,
        &ReferenceQuery::new()
            .with_columns(Columns::names(["gate"]))
            .with_filter(f_url_not_google_null.clone()),
    )
    .unwrap();
    let dec_c = meta_c
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["gate"]))
                .with_filter(f_url_not_google_null)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(1024),
        )
        .unwrap();
    let got_c = drive_decoder(dec_c, &file);
    assert_batches_eq_exact(&got_c, &expected_c.batches, "consume_only_not_like_null");

    // 3. Q22-style 3-filter first-class LIKE conjunction:
    //    `phrase <> ''` -> `title LIKE '%Google%'` -> `url NOT LIKE '%google%'`
    //    in both Fixed and Adaptive orders, skipping untouched url pages.
    let f_phrase = Filter::Pred {
        column: ColumnSelector::Name("phrase".into()),
        pred: Predicate::NotEq(ScalarValue::Bytes(Bytes::new())),
        null_allowed: false,
    };
    let f_title = Filter::Pred {
        column: ColumnSelector::Name("title".into()),
        pred: Predicate::Like {
            pattern: Bytes::from_static(b"%Google%"),
            escape: Some(b'\\'),
            negated: false,
        },
        null_allowed: false,
    };
    let f_url_not = Filter::Pred {
        column: ColumnSelector::Name("url".into()),
        pred: Predicate::Like {
            pattern: Bytes::from_static(b"%google%"),
            escape: Some(b'\\'),
            negated: true,
        },
        null_allowed: false,
    };
    let proj_all = Columns::names(["phrase", "title", "url", "gate"]);
    for order in [FilterOrder::Fixed, FilterOrder::Adaptive] {
        let meta_q22 = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let exp_q22 = evaluate_file(
            &file,
            &meta_q22,
            &ReferenceQuery::new()
                .with_columns(proj_all.clone())
                .with_filter(f_phrase.clone())
                .with_filter(f_title.clone())
                .with_filter(f_url_not.clone()),
        )
        .unwrap();
        let dec_q22 = meta_q22
            .scan(
                ScanOptions::new()
                    .with_columns(proj_all.clone())
                    .with_filter(f_phrase.clone())
                    .with_filter(f_title.clone())
                    .with_filter(f_url_not.clone())
                    .with_filter_order(order)
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_batch_size(512),
            )
            .unwrap();
        let (got_q22, metrics_q22) = drive_decoder_with_metrics(dec_q22, &file);
        assert_batches_eq_exact(&got_q22, &exp_q22.batches, &format!("q22_{order:?}"));
        assert!(
            metrics_q22.pages_skipped > 0,
            "order={order:?}: expected untouched pages to skip without decompression"
        );
    }

    // 4. Clustered (>= 16 consecutive selected rows) narrowed selection into
    //    PLAIN Contains filter (`gate == 1` selects 500..540).
    let f_gate = Filter::Pred {
        column: ColumnSelector::Name("gate".into()),
        pred: Predicate::Eq(ScalarValue::Int32(1)),
        null_allowed: false,
    };
    let meta_cl = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let exp_cl = evaluate_file(
        &file,
        &meta_cl,
        &ReferenceQuery::new()
            .with_columns(Columns::names(["url", "gate"]))
            .with_filter(f_gate.clone())
            .with_filter(f_url_google.clone()),
    )
    .unwrap();
    let dec_cl = meta_cl
        .scan(
            ScanOptions::new()
                .with_columns(Columns::names(["url", "gate"]))
                .with_filter(f_gate)
                .with_filter(f_url_google.clone())
                .with_filter_order(FilterOrder::Fixed)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_size(1024),
        )
        .unwrap();
    let got_cl = drive_decoder(dec_cl, &file);
    assert_batches_eq_exact(&got_cl, &exp_cl.batches, "clustered_selected_plain_like");

    // 5. Strict UTF-8 validation vs unselected invalid UTF-8 skip vs BinaryView
    //    vs Utf8Mode::Replace.
    let bin_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("raw", DataType::BinaryView, false),
    ]));
    let bin_batch = RecordBatch::try_new(
        bin_schema,
        vec![
            Arc::new(Int32Array::from(vec![0, 1, 2])),
            Arc::new(BinaryViewArray::from(vec![
                b"https://www.google.com/valid".as_slice(),
                b"bad_\xff_utf8_no_match".as_slice(),
                b"https://example.org/ok".as_slice(),
            ])),
        ],
    )
    .unwrap();
    let bin_file = write_par1(&[bin_batch], WriteOptions::new().with_dictionary(false));
    let utf8_target = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("raw", DataType::Utf8View, false),
    ]));
    let f_raw_google = Filter::Pred {
        column: ColumnSelector::Name("raw".into()),
        pred: Predicate::Contains(Bytes::from_static(b"google")),
        null_allowed: false,
    };

    // 5a. Strict Utf8View on all rows MUST fail on row 1's invalid UTF-8 even
    //     though row 1 does not match "google".
    let meta_strict = ParquetFile::open(&bin_file, OpenOptions::default())
        .unwrap()
        .with_requested_schema(utf8_target.clone())
        .unwrap();
    let strict_res: Result<Vec<RecordBatch>> = meta_strict
        .scan(
            ScanOptions::new()
                .with_filter(f_raw_google.clone())
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .map(|r| r.into_reader(bin_file.clone()))
        .unwrap()
        .collect();
    assert!(
        strict_res.is_err(),
        "Strict Utf8View must fail on invalid UTF-8 in non-matching active row"
    );

    // 5b. Narrowed selection (`id != 1`) drops row 1 before evaluating `raw`,
    //     so Strict Utf8View succeeds without validating unselected row 1.
    let meta_narrow = ParquetFile::open(&bin_file, OpenOptions::default())
        .unwrap()
        .with_requested_schema(utf8_target.clone())
        .unwrap();
    let narrow_batches: Vec<RecordBatch> = meta_narrow
        .scan(
            ScanOptions::new()
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("id".into()),
                    pred: Predicate::NotEq(ScalarValue::Int32(1)),
                    null_allowed: false,
                })
                .with_filter(f_raw_google.clone())
                .with_filter_order(FilterOrder::Fixed)
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .map(|r| r.into_reader(bin_file.clone()))
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        narrow_batches
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        1
    );

    // 5c. BinaryView succeeds on all rows including invalid UTF-8 row 1.
    let meta_bin = ParquetFile::open(&bin_file, OpenOptions::default()).unwrap();
    let bin_batches: Vec<RecordBatch> = meta_bin
        .scan(
            ScanOptions::new()
                .with_filter(f_raw_google.clone())
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .map(|r| r.into_reader(bin_file.clone()))
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        bin_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        1
    );

    // 5d. Utf8Mode::Replace succeeds on all rows and matches replacement char.
    let cfg_rep =
        OpenOptions::new().with_schema(SchemaOptions::new().with_utf8_mode(Utf8Mode::Replace));
    let meta_rep = ParquetFile::open(&bin_file, cfg_rep)
        .unwrap()
        .with_requested_schema(utf8_target)
        .unwrap();
    let rep_batches: Vec<RecordBatch> = meta_rep
        .scan(
            ScanOptions::new()
                .with_filter(Filter::Pred {
                    column: ColumnSelector::Name("raw".into()),
                    pred: Predicate::Contains(Bytes::from_static("\u{FFFD}".as_bytes())),
                    null_allowed: false,
                })
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .map(|r| r.into_reader(bin_file))
        .unwrap()
        .collect::<Result<Vec<_>>>()
        .unwrap();
    assert_eq!(
        rep_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        1
    );
}

#[test]
fn dense_selective_dict_views_keep_shared_buffer_while_sparse_compacts() {
    let n = 4096usize;
    let pad = "d".repeat(120);
    let schema = Arc::new(Schema::new(vec![
        Field::new("k_dense", DataType::Int32, false),
        Field::new("k_sparse", DataType::Int32, false),
        Field::new("text", DataType::Utf8View, false),
    ]));
    // 50% dense scattered filter vs 2% sparse scattered filter over a
    // dictionary-encoded Utf8View column with 2048 distinct ~135B strings
    // (~280 KiB dictionary buffer) where a single batch uses < 75% of the dict.
    let k_dense: Int32Array = (0..n as i32).map(|i| i % 2).collect();
    let k_sparse: Int32Array = (0..n as i32).map(|i| i % 50).collect();
    let text: StringViewArray = (0..n)
        .map(|i| Some(format!("dict-val-{:04}-{pad}", i % 2048)))
        .collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(k_dense), Arc::new(k_sparse), Arc::new(text)],
    )
    .unwrap();

    let props = WriteOptions::new()
        .with_dictionary(true)
        .with_dictionary_page_bytes(2 << 20)
        .with_data_page_bytes(2 << 20)
        .with_max_row_group_rows(Some(n));
    let file = write_par1(&[batch], props);
    let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let proj = Columns::Names(vec!["text".into()]);

    // Dense (50% across 2048-row batches): output batches must share the exact
    // same dictionary buffer pointer without compacting/copying per batch.
    let dense_filter = Filter::Pred {
        column: ColumnSelector::Name("k_dense".into()),
        pred: Predicate::Eq(ScalarValue::Int32(0)),
        null_allowed: false,
    };
    let dense_expected = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_columns(proj.clone())
            .with_filter(dense_filter.clone()),
    )
    .unwrap();
    let dense_dec = meta
        .scan(
            ScanOptions::new()
                .with_columns(proj.clone())
                .with_filter(dense_filter)
                .with_batch_size(2048)
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .unwrap();
    let dense_got = drive_decoder(dense_dec, &file);
    assert_batches_eq_exact(&dense_got, &dense_expected.batches, "dense-dict-50%");
    assert!(dense_got.len() >= 2);
    let ptrs: Vec<*const u8> = dense_got
        .iter()
        .map(|b| {
            let v = b
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            assert_eq!(v.data_buffers().len(), 1);
            v.data_buffers()[0].as_ptr()
        })
        .collect();
    assert!(
        ptrs.windows(2).all(|w| w[0] == w[1]),
        "dense selective dictionary batches must keep the shared dictionary buffer without per-batch compaction"
    );

    // Sparse (2%): output buffers must compact tightly instead of pinning the
    // ~280 KiB dictionary page.
    let sparse_filter = Filter::Pred {
        column: ColumnSelector::Name("k_sparse".into()),
        pred: Predicate::Eq(ScalarValue::Int32(0)),
        null_allowed: false,
    };
    let sparse_expected = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_columns(proj.clone())
            .with_filter(sparse_filter.clone()),
    )
    .unwrap();
    let sparse_dec = meta
        .scan(
            ScanOptions::new()
                .with_columns(proj)
                .with_filter(sparse_filter)
                .with_pruning(PruningOptions::DECODE_ONLY),
        )
        .unwrap();
    let sparse_got = drive_decoder(sparse_dec, &file);
    assert_batches_eq_exact(&sparse_got, &sparse_expected.batches, "sparse-dict-2%");
    let sparse_buf_bytes: usize = sparse_got
        .iter()
        .map(|b| {
            let v = b
                .column(0)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            v.data_buffers().iter().map(|buf| buf.len()).sum::<usize>()
        })
        .sum();
    assert!(
        sparse_buf_bytes < 32 << 10,
        "sparse 2% dict selection must compact instead of pinning ~280 KiB dict: got {sparse_buf_bytes}B"
    );
}

#[test]
fn filtered_dict_int8_compacts_before_interning_across_encodings_and_nesting() {
    use arrow_array::cast::AsArray;
    use arrow_array::types::Int8Type;
    use arrow_schema::Fields;

    const ROWS: usize = 300;
    let ids = Int32Array::from_iter_values(0..ROWS as i32);
    let flba_bytes: Vec<[u8; 16]> = (0..ROWS)
        .map(|i| {
            let mut b = [0u8; 16];
            b[0..4].copy_from_slice(&(i as u32).to_be_bytes());
            b[15] = 0xAA;
            b
        })
        .collect();
    let flba_req =
        FixedSizeBinaryArray::try_from_iter(flba_bytes.iter().map(|b| b.as_slice())).unwrap();
    let flba_opt = FixedSizeBinaryArray::try_from_sparse_iter_with_size(
        flba_bytes
            .iter()
            .enumerate()
            .map(|(i, b)| (i % 5 != 0).then_some(b.as_slice())),
        16,
    )
    .unwrap();
    let strs = StringArray::from_iter_values((0..ROWS).map(|i| format!("v-{i:04}")));
    let ints = Int32Array::from_iter_values((0..ROWS).map(|i| i as i32 * 7));
    let decs = Decimal128Array::from_iter_values((0..ROWS).map(|i| (i as i128) * 100 + 1))
        .with_precision_and_scale(38, 2)
        .unwrap();
    let struct_fields: Fields =
        vec![Field::new("inner", DataType::FixedSizeBinary(16), false)].into();
    let nested_struct = StructArray::try_new(
        struct_fields.clone(),
        vec![Arc::new(flba_req.clone()) as ArrayRef],
        None,
    )
    .unwrap();

    let write_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("flba_req", DataType::FixedSizeBinary(16), false),
        Field::new("flba_opt", DataType::FixedSizeBinary(16), true),
        Field::new("s", DataType::Utf8, false),
        Field::new("n", DataType::Int32, false),
        Field::new("dec", DataType::Decimal128(38, 2), false),
        Field::new("st", DataType::Struct(struct_fields), false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&write_schema),
        vec![
            Arc::new(ids),
            Arc::new(flba_req),
            Arc::new(flba_opt),
            Arc::new(strs),
            Arc::new(ints),
            Arc::new(decs),
            Arc::new(nested_struct),
        ],
    )
    .unwrap();

    let dict_i8 = |v: DataType| DataType::Dictionary(Box::new(DataType::Int8), Box::new(v));
    let requested = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("flba_req", dict_i8(DataType::FixedSizeBinary(16)), false),
        Field::new("flba_opt", dict_i8(DataType::FixedSizeBinary(16)), true),
        Field::new("s", dict_i8(DataType::Utf8), false),
        Field::new("n", dict_i8(DataType::Int32), false),
        Field::new("dec", dict_i8(DataType::Decimal128(38, 2)), false),
        Field::new(
            "st",
            DataType::Struct(
                vec![Field::new(
                    "inner",
                    dict_i8(DataType::FixedSizeBinary(16)),
                    false,
                )]
                .into(),
            ),
            false,
        ),
    ]));

    let mod3_ids: Vec<i32> = (0..ROWS as i32).filter(|i| i % 3 == 0).collect();
    let ends_ids = vec![0i32, (ROWS - 1) as i32];
    let ten_ids: Vec<i32> = (0..ROWS as i32)
        .filter(|i| i % 30 == 0 || *i == (ROWS - 1) as i32)
        .collect();

    for flba_enc in [
        Encoding::DELTA_BYTE_ARRAY,
        Encoding::BYTE_STREAM_SPLIT,
        Encoding::PLAIN,
    ] {
        let opts = WriteOptions::new()
            .with_dictionary(false)
            .with_column(
                "flba_req",
                ColumnOptions::new()
                    .with_dictionary(false)
                    .with_encoding(flba_enc),
            )
            .with_column(
                "flba_opt",
                ColumnOptions::new()
                    .with_dictionary(false)
                    .with_encoding(flba_enc),
            )
            .with_column(
                "s",
                ColumnOptions::new()
                    .with_dictionary(false)
                    .with_encoding(Encoding::PLAIN),
            )
            .with_column(
                "n",
                ColumnOptions::new()
                    .with_dictionary(false)
                    .with_encoding(Encoding::DELTA_BINARY_PACKED),
            )
            .with_column(
                "dec",
                ColumnOptions::new()
                    .with_dictionary(false)
                    .with_encoding(flba_enc),
            )
            .with_column(
                "st.inner",
                ColumnOptions::new()
                    .with_dictionary(false)
                    .with_encoding(flba_enc),
            );
        let file = write_par1(std::slice::from_ref(&batch), opts);
        let pf = ParquetFile::open(&file, OpenOptions::default())
            .unwrap()
            .with_requested_schema(Arc::clone(&requested))
            .unwrap();

        for (label, keep_ids) in [("ends", &ends_ids), ("mod3", &mod3_ids), ("ten", &ten_ids)] {
            let filter = col("id").is_in(keep_ids.iter().copied());
            let batches: Vec<RecordBatch> = pf
                .scan(
                    ScanOptions::new()
                        .with_batch_size(ROWS)
                        .with_filter(filter)
                        .with_pruning(PruningOptions::DECODE_ONLY),
                )
                .unwrap()
                .into_reader(file.clone())
                .collect::<Result<_, _>>()
                .unwrap_or_else(|e| panic!("{flba_enc:?} {label}: {e}"));

            let got_ids: Vec<i32> = batches
                .iter()
                .flat_map(|b| {
                    b.column(0)
                        .as_primitive::<types::Int32Type>()
                        .values()
                        .iter()
                        .copied()
                })
                .collect();
            assert_eq!(&got_ids, keep_ids, "{flba_enc:?} {label} ids");

            // Verify every dictionary column matches the expected surviving values.
            let mut cursor = 0usize;
            for b in &batches {
                let d_req = b.column(1).as_dictionary::<Int8Type>();
                let v_req = d_req.values().as_fixed_size_binary();
                let d_opt = b.column(2).as_dictionary::<Int8Type>();
                let v_opt = d_opt.values().as_fixed_size_binary();
                let d_str = b.column(3).as_dictionary::<Int8Type>();
                let v_str = d_str.values().as_string::<i32>();
                let d_num = b.column(4).as_dictionary::<Int8Type>();
                let v_num = d_num.values().as_primitive::<types::Int32Type>();
                let d_dec = b.column(5).as_dictionary::<Int8Type>();
                let v_dec = d_dec.values().as_primitive::<types::Decimal128Type>();
                let d_nested = b
                    .column(6)
                    .as_struct()
                    .column(0)
                    .as_dictionary::<Int8Type>();
                let v_nested = d_nested.values().as_fixed_size_binary();

                for row in 0..b.num_rows() {
                    let orig = keep_ids[cursor] as usize;
                    cursor += 1;
                    assert_eq!(
                        v_req.value(d_req.keys().value(row) as usize),
                        flba_bytes[orig].as_slice()
                    );
                    if orig.is_multiple_of(5) {
                        assert!(d_opt.is_null(row));
                    } else {
                        assert!(d_opt.is_valid(row));
                        assert_eq!(
                            v_opt.value(d_opt.keys().value(row) as usize),
                            flba_bytes[orig].as_slice()
                        );
                    }
                    assert_eq!(
                        v_str.value(d_str.keys().value(row) as usize),
                        format!("v-{orig:04}")
                    );
                    assert_eq!(
                        v_num.value(d_num.keys().value(row) as usize),
                        (orig as i32) * 7
                    );
                    assert_eq!(
                        v_dec.value(d_dec.keys().value(row) as usize),
                        (orig as i128) * 100 + 1
                    );
                    assert_eq!(
                        v_nested.value(d_nested.keys().value(row) as usize),
                        flba_bytes[orig].as_slice()
                    );
                }
            }
            assert_eq!(cursor, keep_ids.len());
        }

        // Control: selecting 129 genuinely distinct rows must still error with key overflow.
        let overflow: Result<Vec<RecordBatch>, _> = pf
            .scan(
                ScanOptions::new()
                    .with_batch_size(ROWS)
                    .with_filter(col("id").lt(129i32))
                    .with_pruning(PruningOptions::DECODE_ONLY),
            )
            .unwrap()
            .into_reader(file.clone())
            .collect();
        let err = overflow.unwrap_err();
        assert!(
            err.to_string().contains("overflow the keys"),
            "{flba_enc:?} expected key overflow for 129 distinct rows, got: {err}"
        );

        // Multi-filter chain at > 50% scattered selectivity (120/200 rows,
        // 60% > 1/select_denom) where the second filter touches a
        // Dictionary(Int8, FixedSizeBinary(16)) column.
        let pf_two = ParquetFile::open(&file, OpenOptions::default())
            .unwrap()
            .with_requested_schema(Arc::new(Schema::new(vec![
                Field::new("id", DataType::Int32, false),
                Field::new("flba_opt", dict_i8(DataType::FixedSizeBinary(16)), true),
            ])))
            .unwrap();
        let scattered_120: Vec<i32> = (0..200i32).filter(|i| i % 5 < 3).collect();
        assert_eq!(scattered_120.len(), 120);
        let batches: Vec<RecordBatch> = pf_two
            .scan(
                ScanOptions::new()
                    .with_batch_size(200)
                    .with_filter_order(FilterOrder::Fixed)
                    .with_filter(col("id").is_in(scattered_120.iter().copied()))
                    .with_filter(col("flba_opt").is_not_null())
                    .with_pruning(PruningOptions::DECODE_ONLY),
            )
            .unwrap()
            .into_reader(file)
            .collect::<Result<_, _>>()
            .unwrap_or_else(|e| panic!("{flba_enc:?} multi-filter >50%: {e}"));
        let got_ids: Vec<i32> = batches
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_primitive::<types::Int32Type>()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        let want_ids: Vec<i32> = scattered_120.into_iter().filter(|i| i % 5 != 0).collect();
        assert_eq!(got_ids, want_ids, "{flba_enc:?} multi-filter ids");
    }
}
