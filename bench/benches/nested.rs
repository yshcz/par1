//! Synthetic nested-schema reader benchmark comparing `parquet`'s
//! `ParquetRecordBatchReader` (`old`) and `par1::arrow::reader::FileDecoder`
//! (`new`) across selectivity, clustering, intra-page heterogeneity, nesting
//! fanout, and Parquet encodings (`PLAIN`, `RLE_DICTIONARY`, `DELTA_BYTE_ARRAY`,
//! `BYTE_STREAM_SPLIT`, Data Page v2).
//!
//! Defaults to `UNCOMPRESSED` so decode/skip behavior is exposed without a
//! ZSTD decompression floor. Override compression with `PAR1_BENCH_COMPRESSION`
//! (`uncompressed`, `lz4_raw`, `snappy`, `zstd`), row count with
//! `PAR1_BENCH_ROWS` (default `131072`), case filter with `PAR1_BENCH_CASES`
//! (CSV substrings), and timing mode with `PAR1_BEST=<reps>` (omit for
//! Criterion).

use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use arrow::compute::kernels::cmp::{eq, lt, lt_eq};
use arrow_array::builder::{
    FixedSizeListBuilder, Float32Builder, Float64Builder, Int32Builder, Int64Builder, ListBuilder,
    MapBuilder, StringViewBuilder, StructBuilder,
};
use arrow_array::{
    Array, ArrayRef, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeBinaryArray,
    FixedSizeListArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeBinaryArray, LargeListArray, LargeStringArray, ListArray, MapArray, RecordBatch,
    StringArray, StringViewArray, StructArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use criterion::{Criterion, Throughput};
use par1::arrow::reader::{
    ColumnPred, ColumnTarget, Filter, OpenOptions, PageIndexPolicy, ParquetReader,
    PreparedMetadata, Projection, ReadOptions, ScalarValue,
};
use par1::arrow::writer::{
    ColumnPath, Compression, EnabledStatistics, Encoding, ParquetWriter, WriterProperties,
    WriterVersion,
};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions,
    ParquetRecordBatchReaderBuilder, RowFilter,
};
use parquet::file::metadata::PageIndexPolicy as ParquetPageIndexPolicy;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const DEFAULT_ROWS: usize = 131_072;
const ROW_GROUP_ROWS: usize = 65_536;
const PAGE_ROWS: usize = 8_192;
const BATCH_SIZE: usize = 8_192;

fn bench_rows() -> usize {
    std::env::var("PAR1_BENCH_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_ROWS)
}

fn bench_compression() -> Compression {
    match std::env::var("PAR1_BENCH_COMPRESSION")
        .unwrap_or_default()
        .as_str()
    {
        "" | "uncompressed" => Compression::UNCOMPRESSED,
        "lz4_raw" => Compression::LZ4_RAW,
        "snappy" => Compression::SNAPPY,
        "zstd" => Compression::ZSTD(Default::default()),
        other => panic!("unknown PAR1_BENCH_COMPRESSION={other:?}"),
    }
}

fn make_filter_columns(rows: usize) -> (ArrayRef, ArrayRef, ArrayRef) {
    let mut rng = StdRng::seed_from_u64(0x5EED_0001);

    // Uniform 0..1000 scattered key (`< 10` = 1%, `< 50` = 5%, `< 100` = 10%, `< 250` = 25%, `< 500` = 50%).
    let scat: Int32Array = (0..rows).map(|_| rng.random_range(0..1000i32)).collect();

    // Clustered key: 10% islands (`== 0`, run length 256 per 2560), 50% bands (`<= 1`, run length 1024 per 2048).
    let clust: Int32Array = (0..rows)
        .map(|i| {
            if i % 2560 < 256 {
                0
            } else if i % 2048 < 1024 {
                1
            } else {
                2
            }
        })
        .collect();

    // Intra-page mixed cycle of 1024 rows (fits inside every data page):
    // [0..256): 0% empty (value 999)
    // [256..512): ~2% sparse (5 hits)
    // [512..768): ~25% salt-and-pepper
    // [768..1024): 100% full (value 0)
    let mut mixed_rng = StdRng::seed_from_u64(0x5EED_0002);
    let mixed: Int32Array = (0..rows)
        .map(|i| match i % 1024 {
            0..=255 => 999,
            256..=511 => {
                if mixed_rng.random_range(0..50u32) == 0 {
                    0
                } else {
                    999
                }
            }
            512..=767 => {
                if mixed_rng.random_range(0..4u32) == 0 {
                    0
                } else {
                    999
                }
            }
            _ => 0,
        })
        .collect();

    (Arc::new(scat), Arc::new(clust), Arc::new(mixed))
}

fn rand_utf8(rng: &mut StdRng, min_len: usize, max_len: usize) -> String {
    const ASCII: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_-./";
    const UNICODE: &[&str] = &["서울", "東京", "München", "São", "αβγ"];
    let len = rng.random_range(min_len..=max_len);
    let mut s = String::with_capacity(len + 8);
    if rng.random_range(0..8u32) == 0 {
        s.push_str(UNICODE[rng.random_range(0..UNICODE.len())]);
        s.push(':');
    }
    while s.len() < len {
        s.push(ASCII[rng.random_range(0..ASCII.len())] as char);
    }
    s
}

struct BuiltFixture {
    bytes: Bytes,
    par1_meta: PreparedMetadata,
    pq_meta: ArrowReaderMetadata,
}

fn write_fixture(batch: &RecordBatch, props: WriterProperties) -> BuiltFixture {
    let mut buf = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();

    let bytes = Bytes::from(buf);
    let options = OpenOptions::new().with_page_index(PageIndexPolicy::Optional);
    let par1_meta = ParquetReader::open_metadata(&bytes, options).unwrap();
    let pq_meta = ArrowReaderMetadata::load(
        &bytes,
        ArrowReaderOptions::new().with_page_index_policy(ParquetPageIndexPolicy::Optional),
    )
    .unwrap();
    BuiltFixture {
        bytes,
        par1_meta,
        pq_meta,
    }
}

fn base_props(
    codec: Compression,
    version: WriterVersion,
) -> par1::arrow::writer::WriterPropertiesBuilder {
    WriterProperties::builder()
        .set_compression(codec)
        .set_writer_version(version)
        .set_max_row_group_row_count(Some(ROW_GROUP_ROWS))
        .set_data_page_row_count_limit(PAGE_ROWS)
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_offset_index_disabled(false)
}

fn build_struct_plain_fixture(rows: usize, codec: Compression) -> BuiltFixture {
    let (scat, clust, mixed) = make_filter_columns(rows);
    let mut rng = StdRng::seed_from_u64(0x1001);

    // s_f64: Struct<x: f64, y: f64, z: i64, tag: i32> (2% null structs)
    let f64_fields = Fields::from(vec![
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
        Field::new("z", DataType::Int64, false),
        Field::new("tag", DataType::Int32, false),
    ]);
    let mut sb_f64 = StructBuilder::new(
        f64_fields.clone(),
        vec![
            Box::new(Float64Builder::with_capacity(rows)),
            Box::new(Float64Builder::with_capacity(rows)),
            Box::new(Int64Builder::with_capacity(rows)),
            Box::new(Int32Builder::with_capacity(rows)),
        ],
    );
    for _ in 0..rows {
        let valid = rng.random_range(0..50u32) != 0;
        sb_f64
            .field_builder::<Float64Builder>(0)
            .unwrap()
            .append_value(rng.random::<f64>() * 360.0 - 180.0);
        sb_f64
            .field_builder::<Float64Builder>(1)
            .unwrap()
            .append_value(rng.random::<f64>() * 180.0 - 90.0);
        sb_f64
            .field_builder::<Int64Builder>(2)
            .unwrap()
            .append_value(rng.random::<i64>());
        sb_f64
            .field_builder::<Int32Builder>(3)
            .unwrap()
            .append_value(rng.random::<i32>());
        sb_f64.append(valid);
    }
    let s_f64: ArrayRef = Arc::new(sb_f64.finish());

    // s_str: Struct<a: Utf8View, b: Utf8View> (2% null structs, 32..80B strings)
    let str_fields = Fields::from(vec![
        Field::new("a", DataType::Utf8View, false),
        Field::new("b", DataType::Utf8View, false),
    ]);
    let mut sb_str = StructBuilder::new(
        str_fields.clone(),
        vec![
            Box::new(StringViewBuilder::with_capacity(rows)),
            Box::new(StringViewBuilder::with_capacity(rows)),
        ],
    );
    for _ in 0..rows {
        let valid = rng.random_range(0..50u32) != 0;
        let a = rand_utf8(&mut rng, 32, 72);
        let b = rand_utf8(&mut rng, 28, 64);
        sb_str
            .field_builder::<StringViewBuilder>(0)
            .unwrap()
            .append_value(&a);
        sb_str
            .field_builder::<StringViewBuilder>(1)
            .unwrap()
            .append_value(&b);
        sb_str.append(valid);
    }
    let s_str: ArrayRef = Arc::new(sb_str.finish());

    // fsl: FixedSizeList<f32, 8> (5% null lists)
    let mut fsl_b = FixedSizeListBuilder::new(Float32Builder::with_capacity(rows * 8), 8);
    for _ in 0..rows {
        let valid = rng.random_range(0..20u32) != 0;
        for _ in 0..8 {
            fsl_b.values().append_value(rng.random::<f32>());
        }
        fsl_b.append(valid);
    }
    let fsl: ArrayRef = Arc::new(fsl_b.finish());

    let schema = Arc::new(Schema::new(vec![
        Field::new("scat_k", DataType::Int32, false),
        Field::new("clust_k", DataType::Int32, false),
        Field::new("mixed_k", DataType::Int32, false),
        Field::new("s_f64", s_f64.data_type().clone(), true),
        Field::new("s_str", s_str.data_type().clone(), true),
        Field::new("fsl", fsl.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(schema, vec![scat, clust, mixed, s_f64, s_str, fsl]).unwrap();
    write_fixture(
        &batch,
        base_props(codec, WriterVersion::PARQUET_1_0).build(),
    )
}

fn build_list_plain_fixture(rows: usize, codec: Compression) -> BuiltFixture {
    let (scat, clust, mixed) = make_filter_columns(rows);
    let mut rng = StdRng::seed_from_u64(0x2002);

    // l_i64: List<i64> avg fanout F=8 (len 0..=16, 3% null lists)
    let mut lb_i64 = ListBuilder::new(Int64Builder::with_capacity(rows * 8));
    for _ in 0..rows {
        if rng.random_range(0..33u32) == 0 {
            lb_i64.append_null();
        } else {
            let len = rng.random_range(0..=16usize);
            for _ in 0..len {
                lb_i64.values().append_value(rng.random::<i64>());
            }
            lb_i64.append(true);
        }
    }
    let l_i64: ArrayRef = Arc::new(lb_i64.finish());

    // l_str: List<Utf8View> avg fanout F=8 (len 0..=16, 24..64B UTF-8, 3% null lists)
    let mut lb_str = ListBuilder::new(StringViewBuilder::with_capacity(rows * 8));
    for _ in 0..rows {
        if rng.random_range(0..33u32) == 0 {
            lb_str.append_null();
        } else {
            let len = rng.random_range(0..=16usize);
            for _ in 0..len {
                let s = rand_utf8(&mut rng, 24, 56);
                lb_str.values().append_value(&s);
            }
            lb_str.append(true);
        }
    }
    let l_str: ArrayRef = Arc::new(lb_str.finish());

    let schema = Arc::new(Schema::new(vec![
        Field::new("scat_k", DataType::Int32, false),
        Field::new("clust_k", DataType::Int32, false),
        Field::new("mixed_k", DataType::Int32, false),
        Field::new("l_i64", l_i64.data_type().clone(), true),
        Field::new("l_str", l_str.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(schema, vec![scat, clust, mixed, l_i64, l_str]).unwrap();
    write_fixture(
        &batch,
        base_props(codec, WriterVersion::PARQUET_1_0).build(),
    )
}

fn build_nested_dict_fixture(rows: usize, codec: Compression) -> BuiltFixture {
    let (scat, clust, _mixed) = make_filter_columns(rows);
    let mut rng = StdRng::seed_from_u64(0x3003);

    let dict_names: Vec<String> = (0..4096).map(|_| rand_utf8(&mut rng, 20, 44)).collect();
    let map_keys: Vec<String> = (0..8192).map(|_| rand_utf8(&mut rng, 16, 36)).collect();

    // l_l_struct: List<List<Struct<id: i64, name: Utf8View>>> (rep=2, avg F ~= 7.5)
    let item_fields = Fields::from(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8View, false),
    ]);
    let sb = StructBuilder::new(
        item_fields,
        vec![
            Box::new(Int64Builder::with_capacity(rows * 8)),
            Box::new(StringViewBuilder::with_capacity(rows * 8)),
        ],
    );
    let mut outer = ListBuilder::new(ListBuilder::new(sb));
    for _ in 0..rows {
        if rng.random_range(0..40u32) == 0 {
            outer.append_null();
        } else {
            let outer_len = rng.random_range(1..=4usize);
            for _ in 0..outer_len {
                let inner = outer.values();
                let inner_len = rng.random_range(1..=5usize);
                for _ in 0..inner_len {
                    let s = inner.values();
                    s.field_builder::<Int64Builder>(0)
                        .unwrap()
                        .append_value(rng.random::<i64>());
                    let name = &dict_names[rng.random_range(0..dict_names.len())];
                    s.field_builder::<StringViewBuilder>(1)
                        .unwrap()
                        .append_value(name);
                    s.append(true);
                }
                inner.append(true);
            }
            outer.append(true);
        }
    }
    let l_l_struct: ArrayRef = Arc::new(outer.finish());

    // m_str_i64: Map<Utf8View, i64> (avg 5 entries/row, 8192 distinct keys)
    let mut mb = MapBuilder::new(
        None,
        StringViewBuilder::with_capacity(rows * 5),
        Int64Builder::with_capacity(rows * 5),
    );
    for _ in 0..rows {
        if rng.random_range(0..40u32) == 0 {
            mb.append(false).unwrap();
        } else {
            let len = rng.random_range(0..=10usize);
            for _ in 0..len {
                let k = &map_keys[rng.random_range(0..map_keys.len())];
                mb.keys().append_value(k);
                mb.values().append_value(rng.random::<i64>());
            }
            mb.append(true).unwrap();
        }
    }
    let m_str_i64: ArrayRef = Arc::new(mb.finish());

    let schema = Arc::new(Schema::new(vec![
        Field::new("scat_k", DataType::Int32, false),
        Field::new("clust_k", DataType::Int32, false),
        Field::new("l_l_struct", l_l_struct.data_type().clone(), true),
        Field::new("m_str_i64", m_str_i64.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(schema, vec![scat, clust, l_l_struct, m_str_i64]).unwrap();

    let props = base_props(codec, WriterVersion::PARQUET_1_0)
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(4 * 1024 * 1024)
        .set_column_dictionary_enabled(ColumnPath::from("scat_k"), false)
        .set_column_dictionary_enabled(ColumnPath::from("clust_k"), false)
        .build();
    write_fixture(&batch, props)
}

fn build_special_enc_fixture(rows: usize, codec: Compression) -> BuiltFixture {
    let (scat, _clust, _mixed) = make_filter_columns(rows);
    let mut rng = StdRng::seed_from_u64(0x4004);

    // l_delta_str: List<Utf8View> (F=4, prefix-sharing paths for DELTA_BYTE_ARRAY)
    let prefixes = [
        "/org/overture/division/north_america/us/",
        "/org/overture/division/europe/germany/",
        "/org/overture/division/asia/korea/",
        "/org/overture/division/asia/japan/",
    ];
    let mut lb = ListBuilder::new(StringViewBuilder::with_capacity(rows * 4));
    for r in 0..rows {
        let len = rng.random_range(1..=7usize);
        let pfx = prefixes[(r / 32) % prefixes.len()];
        for j in 0..len {
            let s = format!("{pfx}region_{:05}/item_{j}", (r + j) % 4096);
            lb.values().append_value(&s);
        }
        lb.append(true);
    }
    let l_delta_str: ArrayRef = Arc::new(lb.finish());

    // s_bss: Struct<x: f64, y: f64> with BYTE_STREAM_SPLIT
    let bss_fields = Fields::from(vec![
        Field::new("x", DataType::Float64, false),
        Field::new("y", DataType::Float64, false),
    ]);
    let mut sb = StructBuilder::new(
        bss_fields,
        vec![
            Box::new(Float64Builder::with_capacity(rows)),
            Box::new(Float64Builder::with_capacity(rows)),
        ],
    );
    for _ in 0..rows {
        sb.field_builder::<Float64Builder>(0)
            .unwrap()
            .append_value(rng.random::<f64>() * 1e6);
        sb.field_builder::<Float64Builder>(1)
            .unwrap()
            .append_value(rng.random::<f64>() * 1e6);
        sb.append(true);
    }
    let s_bss: ArrayRef = Arc::new(sb.finish());

    let schema = Arc::new(Schema::new(vec![
        Field::new("scat_k", DataType::Int32, false),
        Field::new("l_delta_str", l_delta_str.data_type().clone(), true),
        Field::new("s_bss", s_bss.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(schema, vec![scat, l_delta_str, s_bss]).unwrap();

    let props = base_props(codec, WriterVersion::PARQUET_1_0)
        .set_column_encoding(
            ColumnPath::new(vec!["l_delta_str".into(), "list".into(), "item".into()]),
            Encoding::DELTA_BYTE_ARRAY,
        )
        .set_column_encoding(
            ColumnPath::new(vec!["s_bss".into(), "x".into()]),
            Encoding::BYTE_STREAM_SPLIT,
        )
        .set_column_encoding(
            ColumnPath::new(vec!["s_bss".into(), "y".into()]),
            Encoding::BYTE_STREAM_SPLIT,
        )
        .build();
    write_fixture(&batch, props)
}

fn build_list_v2_fixture(rows: usize, codec: Compression) -> BuiltFixture {
    let (scat, _clust, _mixed) = make_filter_columns(rows);
    let mut rng = StdRng::seed_from_u64(0x5005);

    let mut lb = ListBuilder::new(Int64Builder::with_capacity(rows * 8));
    for _ in 0..rows {
        if rng.random_range(0..33u32) == 0 {
            lb.append_null();
        } else {
            let len = rng.random_range(0..=16usize);
            for _ in 0..len {
                lb.values().append_value(rng.random::<i64>());
            }
            lb.append(true);
        }
    }
    let l_i64_v2: ArrayRef = Arc::new(lb.finish());

    let schema = Arc::new(Schema::new(vec![
        Field::new("scat_k", DataType::Int32, false),
        Field::new("l_i64_v2", l_i64_v2.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(schema, vec![scat, l_i64_v2]).unwrap();
    write_fixture(
        &batch,
        base_props(codec, WriterVersion::PARQUET_2_0).build(),
    )
}

fn build_map_rich_fixture(rows: usize, codec: Compression) -> BuiltFixture {
    let (scat, clust, mixed) = make_filter_columns(rows);
    let mut rng = StdRng::seed_from_u64(0x6006);

    // 1. m_str_plain: Map<Utf8View (PLAIN, required), Utf8View (PLAIN, 20% null)>
    //    avg F = 6 entries/row (len 0..=12, 3% null maps), 16..32B keys, 24..56B values.
    let mut mb_plain = MapBuilder::new(
        None,
        StringViewBuilder::with_capacity(rows * 6),
        StringViewBuilder::with_capacity(rows * 6),
    );
    for _ in 0..rows {
        if rng.random_range(0..33u32) == 0 {
            mb_plain.append(false).unwrap();
        } else {
            let len = rng.random_range(0..=12usize);
            for j in 0..len {
                let k = format!("k{j:02}_{}", rand_utf8(&mut rng, 12, 24));
                mb_plain.keys().append_value(&k);
                if rng.random_range(0..5u32) == 0 {
                    mb_plain.values().append_null();
                } else {
                    let v = rand_utf8(&mut rng, 24, 56);
                    mb_plain.values().append_value(&v);
                }
            }
            mb_plain.append(true).unwrap();
        }
    }
    let m_str_plain: ArrayRef = Arc::new(mb_plain.finish());

    // 2. m_hybrid_skew: Map<Utf8View (RLE_DICTIONARY 128 keys), Utf8View (PLAIN, 15% null)>
    //    Skewed Overture-like tag distribution: 25% null, 35% empty, 40% heavy (5..=25 entries).
    let tag_keys: Vec<String> = (0..128)
        .map(|i| format!("tag_ns_{:02}:attr_{:03}", i / 16, i))
        .collect();
    let mut mb_hybrid = MapBuilder::new(
        None,
        StringViewBuilder::with_capacity(rows * 6),
        StringViewBuilder::with_capacity(rows * 6),
    );
    for _ in 0..rows {
        let bucket = rng.random_range(0..100u32);
        if bucket < 25 {
            mb_hybrid.append(false).unwrap();
        } else if bucket < 60 {
            mb_hybrid.append(true).unwrap();
        } else {
            let len = rng.random_range(5..=25usize);
            for _ in 0..len {
                let k = &tag_keys[rng.random_range(0..tag_keys.len())];
                mb_hybrid.keys().append_value(k);
                if rng.random_range(0..7u32) == 0 {
                    mb_hybrid.values().append_null();
                } else {
                    let v = rand_utf8(&mut rng, 20, 56);
                    mb_hybrid.values().append_value(&v);
                }
            }
            mb_hybrid.append(true).unwrap();
        }
    }
    let m_hybrid_skew: ArrayRef = Arc::new(mb_hybrid.finish());

    // 3. m_list_val: Map<Utf8View (RLE_DICTIONARY 64 keys, rep=1), List<Utf8View> (PLAIN, rep=2)>
    //    Asymmetric repetition depths across sibling leaves (avg 2.5 entries x 3 items = F~7.5).
    let list_map_keys: Vec<String> = (0..64).map(|i| format!("lang_{i:02}")).collect();
    let mut mb_list = MapBuilder::new(
        None,
        StringViewBuilder::with_capacity(rows * 3),
        ListBuilder::new(StringViewBuilder::with_capacity(rows * 8)),
    );
    for _ in 0..rows {
        if rng.random_range(0..33u32) == 0 {
            mb_list.append(false).unwrap();
        } else {
            let entries = rng.random_range(0..=5usize);
            for _ in 0..entries {
                let k = &list_map_keys[rng.random_range(0..list_map_keys.len())];
                mb_list.keys().append_value(k);
                if rng.random_range(0..10u32) == 0 {
                    mb_list.values().append_null();
                } else {
                    let inner_len = rng.random_range(1..=5usize);
                    for _ in 0..inner_len {
                        let s = rand_utf8(&mut rng, 16, 40);
                        mb_list.values().values().append_value(&s);
                    }
                    mb_list.values().append(true);
                }
            }
            mb_list.append(true).unwrap();
        }
    }
    let m_list_val: ArrayRef = Arc::new(mb_list.finish());

    let schema = Arc::new(Schema::new(vec![
        Field::new("scat_k", DataType::Int32, false),
        Field::new("clust_k", DataType::Int32, false),
        Field::new("mixed_k", DataType::Int32, false),
        Field::new("m_str_plain", m_str_plain.data_type().clone(), true),
        Field::new("m_hybrid_skew", m_hybrid_skew.data_type().clone(), true),
        Field::new("m_list_val", m_list_val.data_type().clone(), true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![scat, clust, mixed, m_str_plain, m_hybrid_skew, m_list_val],
    )
    .unwrap();

    let props = base_props(codec, WriterVersion::PARQUET_1_0)
        .set_dictionary_page_size_limit(4 * 1024 * 1024)
        .set_column_dictionary_enabled(
            ColumnPath::new(vec!["m_hybrid_skew".into(), "entries".into(), "key".into()]),
            true,
        )
        .set_column_dictionary_enabled(
            ColumnPath::new(vec!["m_list_val".into(), "entries".into(), "key".into()]),
            true,
        )
        .build();
    write_fixture(&batch, props)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FixtureId {
    StructPlain,
    ListPlain,
    NestedDict,
    SpecialEnc,
    ListV2,
    MapRich,
}

#[derive(Clone, Copy)]
enum IntPred {
    Lt(i32),
    Eq(i32),
    Le(i32),
}

impl IntPred {
    fn to_par1(self, leaf: usize) -> Filter {
        let predicate = match self {
            Self::Lt(v) => ColumnPred::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(v), false)),
            },
            Self::Eq(v) => ColumnPred::Eq(ScalarValue::Int32(v)),
            Self::Le(v) => ColumnPred::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(v), true)),
            },
        };
        Filter::Pred {
            target: ColumnTarget::Leaf(leaf),
            pred: predicate,
            null_allowed: false,
        }
    }

    fn to_pq(self, mask: ProjectionMask) -> Box<dyn ArrowPredicate> {
        match self {
            Self::Lt(v) => Box::new(ArrowPredicateFn::new(mask, move |b| {
                lt(b.column(0), &Int32Array::new_scalar(v))
            })),
            Self::Eq(v) => Box::new(ArrowPredicateFn::new(mask, move |b| {
                eq(b.column(0), &Int32Array::new_scalar(v))
            })),
            Self::Le(v) => Box::new(ArrowPredicateFn::new(mask, move |b| {
                lt_eq(b.column(0), &Int32Array::new_scalar(v))
            })),
        }
    }
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    fixture: FixtureId,
    filter_col: usize,
    pred: IntPred,
    output_col: usize,
}

const CASES: &[Case] = &[
    // Axis 1: Fixed-width Struct<f64,f64,i64,i32> selectivity x clustering x mixed
    Case {
        name: "struct_f64_scat_1pct",
        fixture: FixtureId::StructPlain,
        filter_col: 0,
        pred: IntPred::Lt(10),
        output_col: 3,
    },
    Case {
        name: "struct_f64_scat_5pct",
        fixture: FixtureId::StructPlain,
        filter_col: 0,
        pred: IntPred::Lt(50),
        output_col: 3,
    },
    Case {
        name: "struct_f64_scat_10pct",
        fixture: FixtureId::StructPlain,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 3,
    },
    Case {
        name: "struct_f64_scat_25pct",
        fixture: FixtureId::StructPlain,
        filter_col: 0,
        pred: IntPred::Lt(250),
        output_col: 3,
    },
    Case {
        name: "struct_f64_scat_50pct",
        fixture: FixtureId::StructPlain,
        filter_col: 0,
        pred: IntPred::Lt(500),
        output_col: 3,
    },
    Case {
        name: "struct_f64_clust_10pct",
        fixture: FixtureId::StructPlain,
        filter_col: 1,
        pred: IntPred::Eq(0),
        output_col: 3,
    },
    Case {
        name: "struct_f64_clust_50pct",
        fixture: FixtureId::StructPlain,
        filter_col: 1,
        pred: IntPred::Le(1),
        output_col: 3,
    },
    Case {
        name: "struct_f64_mixed_page",
        fixture: FixtureId::StructPlain,
        filter_col: 2,
        pred: IntPred::Eq(0),
        output_col: 3,
    },
    // Axis 2: Expensive PLAIN UTF-8 Struct & List<Utf8View> (F=8)
    Case {
        name: "struct_str_scat_5pct",
        fixture: FixtureId::StructPlain,
        filter_col: 0,
        pred: IntPred::Lt(50),
        output_col: 4,
    },
    Case {
        name: "struct_str_scat_10pct",
        fixture: FixtureId::StructPlain,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 4,
    },
    Case {
        name: "struct_str_scat_25pct",
        fixture: FixtureId::StructPlain,
        filter_col: 0,
        pred: IntPred::Lt(250),
        output_col: 4,
    },
    Case {
        name: "struct_str_mixed_page",
        fixture: FixtureId::StructPlain,
        filter_col: 2,
        pred: IntPred::Eq(0),
        output_col: 4,
    },
    Case {
        name: "list_str_f8_scat_5pct",
        fixture: FixtureId::ListPlain,
        filter_col: 0,
        pred: IntPred::Lt(50),
        output_col: 4,
    },
    Case {
        name: "list_str_f8_scat_10pct",
        fixture: FixtureId::ListPlain,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 4,
    },
    Case {
        name: "list_str_f8_scat_25pct",
        fixture: FixtureId::ListPlain,
        filter_col: 0,
        pred: IntPred::Lt(250),
        output_col: 4,
    },
    Case {
        name: "list_str_f8_clust_10pct",
        fixture: FixtureId::ListPlain,
        filter_col: 1,
        pred: IntPred::Eq(0),
        output_col: 4,
    },
    Case {
        name: "list_str_f8_mixed_page",
        fixture: FixtureId::ListPlain,
        filter_col: 2,
        pred: IntPred::Eq(0),
        output_col: 4,
    },
    // Axis 3: Primitive List, rep=2 List<List<Struct>>, FixedSizeList
    Case {
        name: "list_i64_f8_scat_10pct",
        fixture: FixtureId::ListPlain,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 3,
    },
    Case {
        name: "list_i64_f8_scat_50pct",
        fixture: FixtureId::ListPlain,
        filter_col: 0,
        pred: IntPred::Lt(500),
        output_col: 3,
    },
    Case {
        name: "list_list_struct_5pct",
        fixture: FixtureId::NestedDict,
        filter_col: 0,
        pred: IntPred::Lt(50),
        output_col: 2,
    },
    Case {
        name: "list_list_struct_15pct",
        fixture: FixtureId::NestedDict,
        filter_col: 0,
        pred: IntPred::Lt(150),
        output_col: 2,
    },
    Case {
        name: "fsl_f32x8_scat_10pct",
        fixture: FixtureId::StructPlain,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 5,
    },
    // Axis 4: Special encodings & Data Page v2
    Case {
        name: "list_delta_ba_10pct",
        fixture: FixtureId::SpecialEnc,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 1,
    },
    Case {
        name: "struct_bss_f64_10pct",
        fixture: FixtureId::SpecialEnc,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 2,
    },
    Case {
        name: "list_i64_v2_10pct",
        fixture: FixtureId::ListV2,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 1,
    },
    // Axis 5: Map<K, V> suite (dict+i64, asymmetric PLAIN str+nullable str, hybrid skew, rep=1/2 Map<str, List<str>>)
    Case {
        name: "map_dict_i64_scat_5pct",
        fixture: FixtureId::NestedDict,
        filter_col: 0,
        pred: IntPred::Lt(50),
        output_col: 3,
    },
    Case {
        name: "map_dict_scat_10pct",
        fixture: FixtureId::NestedDict,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 3,
    },
    Case {
        name: "map_dict_i64_scat_50pct",
        fixture: FixtureId::NestedDict,
        filter_col: 0,
        pred: IntPred::Lt(500),
        output_col: 3,
    },
    Case {
        name: "map_dict_i64_clust_10pct",
        fixture: FixtureId::NestedDict,
        filter_col: 1,
        pred: IntPred::Eq(0),
        output_col: 3,
    },
    Case {
        name: "map_str_plain_scat_5pct",
        fixture: FixtureId::MapRich,
        filter_col: 0,
        pred: IntPred::Lt(50),
        output_col: 3,
    },
    Case {
        name: "map_str_plain_scat_10pct",
        fixture: FixtureId::MapRich,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 3,
    },
    Case {
        name: "map_str_plain_scat_25pct",
        fixture: FixtureId::MapRich,
        filter_col: 0,
        pred: IntPred::Lt(250),
        output_col: 3,
    },
    Case {
        name: "map_str_plain_clust_10pct",
        fixture: FixtureId::MapRich,
        filter_col: 1,
        pred: IntPred::Eq(0),
        output_col: 3,
    },
    Case {
        name: "map_str_plain_mixed_page",
        fixture: FixtureId::MapRich,
        filter_col: 2,
        pred: IntPred::Eq(0),
        output_col: 3,
    },
    Case {
        name: "map_hybrid_skew_10pct",
        fixture: FixtureId::MapRich,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 4,
    },
    Case {
        name: "map_list_val_10pct",
        fixture: FixtureId::MapRich,
        filter_col: 0,
        pred: IntPred::Lt(100),
        output_col: 5,
    },
];

struct Fixtures {
    struct_plain: Option<BuiltFixture>,
    list_plain: Option<BuiltFixture>,
    nested_dict: Option<BuiltFixture>,
    special_enc: Option<BuiltFixture>,
    list_v2: Option<BuiltFixture>,
    map_rich: Option<BuiltFixture>,
}

impl Fixtures {
    fn build_for(rows: usize, codec: Compression, cases: &[&Case]) -> Self {
        let need = |id: FixtureId| cases.iter().any(|c| c.fixture == id);
        Self {
            struct_plain: need(FixtureId::StructPlain)
                .then(|| build_struct_plain_fixture(rows, codec)),
            list_plain: need(FixtureId::ListPlain).then(|| build_list_plain_fixture(rows, codec)),
            nested_dict: need(FixtureId::NestedDict)
                .then(|| build_nested_dict_fixture(rows, codec)),
            special_enc: need(FixtureId::SpecialEnc)
                .then(|| build_special_enc_fixture(rows, codec)),
            list_v2: need(FixtureId::ListV2).then(|| build_list_v2_fixture(rows, codec)),
            map_rich: need(FixtureId::MapRich).then(|| build_map_rich_fixture(rows, codec)),
        }
    }

    fn get(&self, id: FixtureId) -> &BuiltFixture {
        match id {
            FixtureId::StructPlain => self.struct_plain.as_ref().expect("StructPlain built"),
            FixtureId::ListPlain => self.list_plain.as_ref().expect("ListPlain built"),
            FixtureId::NestedDict => self.nested_dict.as_ref().expect("NestedDict built"),
            FixtureId::SpecialEnc => self.special_enc.as_ref().expect("SpecialEnc built"),
            FixtureId::ListV2 => self.list_v2.as_ref().expect("ListV2 built"),
            FixtureId::MapRich => self.map_rich.as_ref().expect("MapRich built"),
        }
    }
}

fn run_old(case: &Case, fix: &BuiltFixture, mut on_batch: impl FnMut(&RecordBatch)) -> usize {
    let schema_descr = fix.pq_meta.parquet_schema();
    let pred_mask = ProjectionMask::leaves(schema_descr, [case.filter_col]);
    let out_mask = ProjectionMask::roots(schema_descr, [case.output_col]);
    let row_filter = RowFilter::new(vec![case.pred.to_pq(pred_mask)]);
    let reader =
        ParquetRecordBatchReaderBuilder::new_with_metadata(fix.bytes.clone(), fix.pq_meta.clone())
            .with_projection(out_mask)
            .with_row_filter(row_filter)
            .with_batch_size(BATCH_SIZE)
            .build()
            .unwrap();

    let mut rows = 0usize;
    for batch in reader {
        let batch = batch.unwrap();
        rows += batch.num_rows();
        on_batch(&batch);
        black_box(&batch);
    }
    rows
}

fn run_new(case: &Case, fix: &BuiltFixture, mut on_batch: impl FnMut(&RecordBatch)) -> usize {
    let col_name = fix.par1_meta.arrow_schema().field(case.output_col).name();
    let options = ReadOptions::new()
        .with_projection(Projection::names([col_name]))
        .with_filter(case.pred.to_par1(case.filter_col))
        .with_batch_size(BATCH_SIZE);
    let reader =
        ParquetReader::from_metadata(fix.bytes.clone(), fix.par1_meta.clone(), options).unwrap();

    let mut rows = 0usize;
    for batch in reader {
        let batch = batch.unwrap();
        rows += batch.num_rows();
        on_batch(&batch);
        black_box(&batch);
    }
    rows
}

fn hash_batch(batch: &RecordBatch, hasher: &mut DefaultHasher) {
    for c in 0..batch.num_columns() {
        hash_range(batch.column(c).as_ref(), 0..batch.num_rows(), hasher);
    }
}

fn hash_range(column: &dyn Array, range: Range<usize>, hasher: &mut DefaultHasher) {
    let any = column.as_any();
    macro_rules! hash_simple {
        ($($ty:ty),* $(,)?) => {
            $(
                if let Some(arr) = any.downcast_ref::<$ty>() {
                    for i in range {
                        if arr.is_null(i) {
                            0u8.hash(hasher);
                        } else {
                            1u8.hash(hasher);
                            arr.value(i).hash(hasher);
                        }
                    }
                    return;
                }
            )*
        };
    }

    hash_simple!(
        BooleanArray,
        Int8Array,
        Int16Array,
        Int32Array,
        Int64Array,
        UInt8Array,
        UInt16Array,
        UInt32Array,
        UInt64Array,
        StringArray,
        LargeStringArray,
        StringViewArray,
        BinaryArray,
        LargeBinaryArray,
        BinaryViewArray,
        FixedSizeBinaryArray,
    );

    if let Some(arr) = any.downcast_ref::<Float32Array>() {
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                arr.value(i).to_bits().hash(hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<Float64Array>() {
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                arr.value(i).to_bits().hash(hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<StructArray>() {
        let children = arr.columns();
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                for child in children {
                    hash_range(child.as_ref(), i..i + 1, hasher);
                }
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<ListArray>() {
        let offsets = arr.value_offsets();
        let values = arr.values().as_ref();
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                (end - start).hash(hasher);
                hash_range(values, start..end, hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<LargeListArray>() {
        let offsets = arr.value_offsets();
        let values = arr.values().as_ref();
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                (end - start).hash(hasher);
                hash_range(values, start..end, hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<FixedSizeListArray>() {
        let len = arr.value_length() as usize;
        let values = arr.values().as_ref();
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                let start = i * len;
                hash_range(values, start..start + len, hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<MapArray>() {
        let offsets = arr.value_offsets();
        let keys = arr.keys().as_ref();
        let values = arr.values().as_ref();
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                (end - start).hash(hasher);
                hash_range(keys, start..end, hasher);
                hash_range(values, start..end, hasher);
            }
        }
        return;
    }

    panic!("unsupported array type for hash: {:?}", column.data_type());
}

fn verify_case(case: &Case, fix: &BuiltFixture) -> usize {
    let mut h_old = DefaultHasher::new();
    let rows_old = run_old(case, fix, |b| hash_batch(b, &mut h_old));
    let mut h_new = DefaultHasher::new();
    let rows_new = run_new(case, fix, |b| hash_batch(b, &mut h_new));
    assert_eq!(
        rows_old, rows_new,
        "{}: row count mismatch (old={rows_old}, new={rows_new})",
        case.name
    );
    assert_eq!(
        h_old.finish(),
        h_new.finish(),
        "{}: nested value hash mismatch",
        case.name
    );
    rows_new
}

fn selected_cases() -> Vec<&'static Case> {
    let raw = std::env::var("PAR1_BENCH_CASES").unwrap_or_default();
    let filter: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let picked: Vec<_> = CASES
        .iter()
        .filter(|c| filter.is_empty() || filter.iter().any(|f| c.name.contains(f)))
        .collect();
    assert!(
        !picked.is_empty(),
        "PAR1_BENCH_CASES={raw:?} matched no synthetic nested cases"
    );
    picked
}

fn run_best(fixtures: &Fixtures, cases: &[&Case], rows: usize, codec: Compression, reps: usize) {
    let readers = std::env::var("PAR1_BEST_READERS").unwrap_or_default();
    let old_wanted = readers.is_empty() || readers.contains("old");
    let new_wanted = readers.is_empty() || readers.contains("new");
    println!(
        "synthetic nested suite (rows={rows}, codec={codec:?}, best of {reps}, Bytes vs Bytes)"
    );

    let mut log_ratio_sum = 0.0_f64;
    let mut ratio_count = 0usize;
    let mut verified = 0usize;

    for &case in cases {
        let fix = fixtures.get(case.fixture);
        let out_rows = if old_wanted && new_wanted {
            verified += 1;
            verify_case(case, fix)
        } else if new_wanted {
            run_new(case, fix, |_| {})
        } else {
            run_old(case, fix, |_| {})
        };

        let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);
        for _ in 0..reps {
            if old_wanted {
                let t0 = Instant::now();
                let n = run_old(case, fix, |_| {});
                let dt = t0.elapsed().as_secs_f64();
                assert_eq!(n, out_rows);
                t_old = t_old.min(dt);
            }
            if new_wanted {
                let t0 = Instant::now();
                let n = run_new(case, fix, |_| {});
                let dt = t0.elapsed().as_secs_f64();
                assert_eq!(n, out_rows);
                t_new = t_new.min(dt);
            }
        }

        let ms = |t: f64| if t == f64::MAX { f64::NAN } else { t * 1e3 };
        let ratio = if old_wanted && new_wanted {
            let r = t_old / t_new;
            log_ratio_sum += r.ln();
            ratio_count += 1;
            r
        } else {
            f64::NAN
        };
        println!(
            "best {:<24} rows {:>7} old {:8.2} new {:8.2} old/new {:5.2}",
            case.name,
            out_rows,
            ms(t_old),
            ms(t_new),
            ratio
        );
    }

    if ratio_count > 0 {
        let geomean = (log_ratio_sum / ratio_count as f64).exp();
        println!("geomean ({ratio_count} cases) old/new {geomean:.2}x");
    }
    println!("verified {verified} cases by row count and recursive nested value hashes");
}

fn run_criterion(fixtures: &Fixtures, cases: &[&Case]) {
    let mut c = Criterion::default().configure_from_args();
    for &case in cases {
        let fix = fixtures.get(case.fixture);
        let out_rows = verify_case(case, fix);
        let mut group = c.benchmark_group(format!("nested/{}", case.name));
        group.throughput(Throughput::Elements(out_rows as u64));
        group.bench_function("old", |b| b.iter(|| run_old(case, fix, |_| {})));
        group.bench_function("new", |b| b.iter(|| run_new(case, fix, |_| {})));
        group.finish();
    }
    c.final_summary();
}

fn main() {
    let rows = bench_rows();
    let codec = bench_compression();
    let cases = selected_cases();
    let fixtures = Fixtures::build_for(rows, codec, &cases);
    if let Ok(raw) = std::env::var("PAR1_BEST") {
        let reps: usize = raw
            .parse()
            .expect("PAR1_BEST must be a positive repetition count");
        assert!(reps > 0, "PAR1_BEST must be positive");
        run_best(&fixtures, &cases, rows, codec, reps);
    } else {
        run_criterion(&fixtures, &cases);
    }
}
