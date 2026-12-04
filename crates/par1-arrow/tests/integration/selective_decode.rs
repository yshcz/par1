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
use par1_arrow::writer::{EnabledStatistics, ParquetWriter, WriterProperties, WriterVersion};
use par1_format::schema::ColumnPath;
use par1_format::types::{Encoding, Type as PhysicalType};

fn write_par1(batches: &[RecordBatch], props: WriterProperties) -> Bytes {
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut out, batches[0].schema(), Some(props)).unwrap();
    for b in batches {
        writer.write(b).unwrap();
    }
    writer.close().unwrap();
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
        WriterProperties::builder()
            .set_max_row_group_row_count(Some(ROWS))
            .set_data_page_row_count_limit(16)
            .set_dictionary_enabled(true)
            .build(),
    );
    let metadata = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
    assert_eq!(metadata.parquet_metadata().row_groups.len(), 1);
    let reader = FileDecoderBuilder::new(metadata)
        .with_projection(Projection::names(["color"]))
        .with_filter(Filter::Column {
            target: ColumnTarget::Name("keep".into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Bool(true)),
            null_allowed: false,
        })
        .with_batch_size(BATCH_SIZE)
        .with_window_bytes(1)
        .build_reader(file)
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

fn drive_decoder(mut dec: FileDecoder, file: &Bytes) -> Vec<RecordBatch> {
    let mut batches = Vec::new();
    let mut reqs = Vec::new();
    loop {
        match dec.poll_batch().unwrap() {
            PollDecode::Ready(b) => batches.push(b),
            PollDecode::RowGroupSkipped { .. } => {}
            PollDecode::NeedIo => {
                reqs.clear();
                dec.drain_requests(&mut reqs);
                assert!(!reqs.is_empty(), "NeedIo with no queued requests");
                for req in &reqs {
                    let s = req.range.start as usize;
                    let e = req.range.end as usize;
                    dec.complete(req.id, file.slice(s..e)).unwrap();
                }
            }
            PollDecode::Finished => break,
        }
    }
    batches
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

fn writer_props_all_encodings(version: WriterVersion, n: usize) -> WriterProperties {
    let mut b = WriterProperties::builder()
        .set_writer_version(version)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_data_page_row_count_limit(100)
        .set_max_row_group_row_count(Some(n))
        .set_dictionary_enabled(false);

    // Enable dictionary only for dictionary columns (with tiny dict budget on `dict_fallback`).
    for name in [
        "i32_dict",
        "str_dict",
        "view_dict",
        "flba_dict",
        "dict_fallback",
    ] {
        b = b.set_column_dictionary_enabled(ColumnPath::from(name), true);
    }
    b = b.set_dictionary_page_size_limit(128);

    // Explicit encodings for DELTA & BYTE_STREAM_SPLIT & RLE bool.
    b = b
        .set_column_encoding(
            ColumnPath::from("str_dlen"),
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
        )
        .set_column_encoding(
            ColumnPath::from("view_dlen"),
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
        )
        .set_column_encoding(ColumnPath::from("str_dba"), Encoding::DELTA_BYTE_ARRAY)
        .set_column_encoding(ColumnPath::from("view_dba"), Encoding::DELTA_BYTE_ARRAY)
        .set_column_encoding(ColumnPath::from("i32_dbp"), Encoding::DELTA_BINARY_PACKED)
        .set_column_encoding(ColumnPath::from("f64_bss"), Encoding::BYTE_STREAM_SPLIT)
        .set_column_encoding(ColumnPath::from("bool_rle"), Encoding::RLE);

    b.build()
}

#[test]
fn selective_decode_all_encodings_selectivities_clustered_and_scattered_v1_and_v2() {
    let n = 1200usize;
    let batch = build_all_encodings_batch(n);
    // Project only the 23 payload columns so every payload column is OutputOnly.
    let payload_projection = Projection::Names(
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

    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let file = write_par1(
            std::slice::from_ref(&batch),
            writer_props_all_encodings(version, n),
        );
        let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();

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
                let filter = Filter::Column {
                    target: ColumnTarget::Name(filter_col.into()),
                    predicate: ColumnPredicate::Range {
                        lower: None,
                        upper: Some((ScalarValue::Int32(thresh), false)),
                    },
                    null_allowed: false,
                };
                let expected = evaluate_file(
                    &file,
                    &meta,
                    &ReferenceQuery::new()
                        .with_projection(payload_projection.clone())
                        .with_filter(filter.clone()),
                )
                .unwrap();

                let dec = FileDecoderBuilder::new(meta.clone())
                    .with_projection(payload_projection.clone())
                    .with_filter(filter.clone())
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_batch_size(4096)
                    .build()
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
            let filter = Filter::Column {
                target: ColumnTarget::Name(filter_col.into()),
                predicate: ColumnPredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int32(thresh), false)),
                },
                null_allowed: false,
            };
            let proj = Projection::Names(vec!["str_dict".into(), "dict_fallback".into()]);
            let expected = evaluate_file(
                &file,
                &dict_meta,
                &ReferenceQuery::new()
                    .with_projection(proj.clone())
                    .with_filter(filter.clone()),
            )
            .unwrap();
            let dec = FileDecoderBuilder::new(dict_meta.clone())
                .with_projection(proj)
                .with_filter(filter)
                .with_pruning(PruningOptions::DECODE_ONLY)
                .build()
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
        WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_encoding(Encoding::PLAIN)
            .set_data_page_row_count_limit(PAGE)
            .set_max_row_group_row_count(Some(ROWS))
            .build(),
    );
    let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
    let parquet_schema = &meta.parquet_metadata().file_metadata.schema_descr;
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
        let projection = Projection::Names(cols.iter().map(|&c| c.to_owned()).collect());
        for threshold in [0, 1, 10, 25, 50, 90, 100] {
            let filter = Filter::Column {
                target: ColumnTarget::Name("key".into()),
                predicate: ColumnPredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int32(threshold), false)),
                },
                null_allowed: false,
            };
            let expected = evaluate_file(
                &file,
                &meta,
                &ReferenceQuery::new()
                    .with_projection(projection.clone())
                    .with_filter(filter.clone()),
            )
            .unwrap();
            let builder = || {
                FileDecoderBuilder::new(meta.clone())
                    .with_projection(projection.clone())
                    .with_filter(filter.clone())
                    .with_pruning(PruningOptions::DECODE_ONLY)
                    .with_fetch_policy(FetchPolicy::RowGroup)
                    .with_batch_size(BATCH)
            };
            let got = drive_decoder(builder().build().unwrap(), &file);
            assert_batches_eq_exact(&got, &expected.batches, &format!("{cols:?}, {threshold}%"));
            assert!(got.iter().all(|b| b.num_rows() <= BATCH));
            if threshold == 50 {
                assert!(
                    got.len() <= ROWS / BATCH,
                    "{cols:?}: scattered selection split into {} batches",
                    got.len()
                );
                let limited =
                    drive_decoder(builder().with_batch_bytes(4096).build().unwrap(), &file);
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
    let file = write_par1(
        &[batch],
        writer_props_all_encodings(WriterVersion::PARQUET_2_0, n),
    );
    let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();

    let proj = Projection::Names(vec![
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
        let filter = Filter::Column {
            target: ColumnTarget::Name(filter_col.into()),
            predicate: ColumnPredicate::Range {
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
                .with_projection(proj.clone())
                .with_filter(filter.clone())
                .with_offset(offset);
            if let Some(l) = limit {
                query = query.with_limit(l);
            }
            let expected = evaluate_file(&file, &meta, &query).unwrap();

            let mut b = FileDecoderBuilder::new(meta.clone())
                .with_projection(proj.clone())
                .with_filter(filter.clone())
                .with_pruning(PruningOptions::DECODE_ONLY)
                .with_batch_bytes(budget)
                .with_offset(offset);
            if let Some(l) = limit {
                b = b.with_limit(l);
            }
            let got = drive_decoder(b.build().unwrap(), &file);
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
    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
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
            let props = WriterProperties::builder()
                .set_writer_version(version)
                .set_dictionary_enabled(false)
                .set_column_encoding(ColumnPath::from("delta"), Encoding::DELTA_BINARY_PACKED)
                .set_column_encoding(ColumnPath::from("split"), Encoding::BYTE_STREAM_SPLIT)
                .set_data_page_row_count_limit(PAGE)
                .set_max_row_group_row_count(Some(ROWS))
                .build();
            let file = write_par1(&[batch], props);
            let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
            let columns = &meta.parquet_metadata().row_groups[0].columns;
            assert!(columns[0].encodings.is_set(Encoding::DELTA_BINARY_PACKED));
            assert!(columns[1].encodings.is_set(Encoding::BYTE_STREAM_SPLIT));
            let proj = Projection::names(["delta", "split"]);
            let filter = Filter::Column {
                target: ColumnTarget::Name("key".into()),
                predicate: ColumnPredicate::Range {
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
                        .with_projection(proj.clone())
                        .with_filter(filter.clone())
                        .with_offset(offset)
                        .with_limit(limit),
                )
                .unwrap();
                for policy in [FetchPolicy::RowGroup, FetchPolicy::FilterFirst] {
                    let dec = FileDecoderBuilder::new(meta.clone())
                        .with_projection(proj.clone())
                        .with_filter(filter.clone())
                        .with_fetch_policy(policy)
                        .with_pruning(PruningOptions::DECODE_ONLY)
                        .with_batch_size(BATCH)
                        .with_offset(offset)
                        .with_limit(limit)
                        .build()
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

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_column_dictionary_enabled(ColumnPath::from("f64_dict"), true)
        .set_column_encoding(ColumnPath::from("f64_bss"), Encoding::BYTE_STREAM_SPLIT)
        .set_data_page_row_count_limit(64)
        .set_max_row_group_row_count(Some(n))
        .build();
    let file = write_par1(&[batch], props);
    let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
    let proj = Projection::Names(vec![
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
        let filter = Filter::Column {
            target: ColumnTarget::Name(filter_col.into()),
            predicate: ColumnPredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(thresh), false)),
            },
            null_allowed: false,
        };
        let expected = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery::new()
                .with_projection(proj.clone())
                .with_filter(filter.clone()),
        )
        .unwrap();
        let dec = FileDecoderBuilder::new(meta.clone())
            .with_projection(proj.clone())
            .with_filter(filter)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .build()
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

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_column_dictionary_enabled(ColumnPath::from("s_dict"), true)
        .set_column_encoding(ColumnPath::from("s_plain"), Encoding::PLAIN)
        .set_column_encoding(ColumnPath::from("v_plain"), Encoding::PLAIN)
        .set_column_encoding(
            ColumnPath::from("s_dlen"),
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
        )
        .set_column_encoding(ColumnPath::from("s_dba"), Encoding::DELTA_BYTE_ARRAY)
        .set_data_page_row_count_limit(80)
        .set_max_row_group_row_count(Some(n))
        .build();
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
    let mut cfg_replace = OpenConfig::default();
    cfg_replace.schema.utf8_mode = Utf8Mode::Replace;
    let meta_replace = ReaderMetadata::open(&file, cfg_replace)
        .unwrap()
        .with_requested_schema(Arc::clone(&read_schema))
        .unwrap();
    let filter_bad = Filter::Column {
        target: ColumnTarget::Name("k".into()),
        predicate: ColumnPredicate::Eq(ScalarValue::Int32(1)),
        null_allowed: false,
    };
    let proj_all_str = Projection::Names(vec![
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
            .with_projection(proj_all_str.clone())
            .with_filter(filter_bad.clone()),
    )
    .unwrap();
    let dec = FileDecoderBuilder::new(meta_replace)
        .with_projection(proj_all_str)
        .with_filter(filter_bad.clone())
        .with_pruning(PruningOptions::DECODE_ONLY)
        .build()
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
    let meta_strict = ReaderMetadata::open(&file, OpenConfig::default())
        .unwrap()
        .with_requested_schema(read_schema)
        .unwrap();
    let filter_valid = Filter::Column {
        target: ColumnTarget::Name("k".into()),
        predicate: ColumnPredicate::Eq(ScalarValue::Int32(0)),
        null_allowed: false,
    };
    let proj_plain = Projection::Names(vec!["s_plain".into(), "v_plain".into()]);
    let dec_strict = FileDecoderBuilder::new(meta_strict.clone())
        .with_projection(proj_plain)
        .with_filter(filter_valid)
        .with_pruning(PruningOptions::DECODE_ONLY)
        .build()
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
        let mut reader = FileDecoderBuilder::new(meta_strict.clone())
            .with_projection(Projection::names([name]))
            .with_filter(filter_bad.clone())
            .with_pruning(PruningOptions::DECODE_ONLY)
            .build_reader(&file)
            .unwrap();
        let error = reader.next().unwrap().unwrap_err();
        assert!(
            matches!(error, ParquetError::General(ref msg) if msg == "invalid UTF-8 in string column"),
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

    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_size_limit(1024 * 1024)
        .set_data_page_row_count_limit(n)
        .set_max_row_group_row_count(Some(n))
        .build();
    let file = write_par1(&[batch], props);
    let meta = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
    let proj = Projection::Names(vec!["text".into()]);

    // Low selectivity (5%–8% out of ~200 KB page) in scattered, single-run
    // clustered (trimmed to All), and multi-run clustered (avg_run >= 32)
    // modes MUST compact data_buffers().
    for (col, label) in [
        ("k_scat", "scattered-5%"),
        ("k_clust", "clustered-single-5%"),
        ("k_clust_multi", "clustered-multi-8%"),
    ] {
        let filter = Filter::Column {
            target: ColumnTarget::Name(col.into()),
            predicate: ColumnPredicate::Eq(ScalarValue::Int32(0)),
            null_allowed: false,
        };
        let expected = evaluate_file(
            &file,
            &meta,
            &ReferenceQuery::new()
                .with_projection(proj.clone())
                .with_filter(filter.clone()),
        )
        .unwrap();
        let dec = FileDecoderBuilder::new(meta.clone())
            .with_projection(proj.clone())
            .with_filter(filter)
            .with_pruning(PruningOptions::DECODE_ONLY)
            .build()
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
    let filter_90 = Filter::Column {
        target: ColumnTarget::Name("k_scat".into()),
        predicate: ColumnPredicate::Range {
            lower: None,
            upper: Some((ScalarValue::Int32(18), false)),
        },
        null_allowed: false,
    };
    let expected_90 = evaluate_file(
        &file,
        &meta,
        &ReferenceQuery::new()
            .with_projection(proj.clone())
            .with_filter(filter_90.clone()),
    )
    .unwrap();
    let dec_90 = FileDecoderBuilder::new(meta)
        .with_projection(proj)
        .with_filter(filter_90)
        .with_pruning(PruningOptions::DECODE_ONLY)
        .build()
        .unwrap();
    let got_90 = drive_decoder(dec_90, &file);
    assert_batches_eq_exact(&got_90, &expected_90.batches, "scattered-90%");
}
