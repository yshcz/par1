//! Parquet footer Thrift decoding and page-index benchmarks, ported from
//! `arrow-rs`'s `parquet/benches/metadata.rs` (`old` = `parquet`, `new` =
//! `par1_format`).
//!
//! Uses `PARQUET_TEST_DATA/alltypes_tiny_pages.parquet` when present, else a
//! deterministic 13-column, 7,300-row, 20-rows/page synthetic file. Wide cases
//! use `arrow-rs`'s exact `encoded_meta` generator (`10,000 REQUIRED FLOAT` x
//! `10` row groups by default). Paired cases set `encoding_stats_as_mask=false`
//! on `old` because `par1_format` stores `Option<Vec<PageEncodingStats>>`;
//! `*_with_schema` and `*_stats_mask` run `old` alone. Note `encoded_meta(true,
//! true, true)` attaches 2/3-entry level histograms to `REQUIRED FLOAT` leaves,
//! which `par1_format` decodes and drops on length mismatch.
//!
//! Env: `PARQUET_TEST_DATA`, `PAR1_BENCH_COLS`, `PAR1_BENCH_ROW_GROUPS`.
//! Filter cases with Criterion's standard positional regex argument.

use std::fmt::Write as _;
use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;

use arrow::util::data_gen::create_random_batch;
use arrow_schema::{DataType, Field, Schema, TimeUnit};
use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use par1_format::metadata::{
    ColumnChunkSkipper, MetadataOptions, ParquetMetaData as Par1Metadata, column_index_range,
    decode_file_metadata, decode_file_summary, decode_footer, decode_leaf_column_index,
    decode_offset_index, decode_page_indexes, offset_index_range,
};
use par1_format::thrift::{Decoder, ElementType, FieldType};
use parquet::arrow::ArrowWriter;
use parquet::basic::{CompressionCodec, Encoding, PageType, Type as PhysicalType};
use parquet::file::metadata::{
    ColumnChunkMask, ColumnChunkMetaData, FileMetaData, LevelHistogram, PageEncodingStats,
    PageIndexPolicy, ParquetMetaData, ParquetMetaDataOptions, ParquetMetaDataReader,
    ParquetMetaDataWriter, ParquetStatisticsPolicy, RowGroupMetaData,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::reader::SerializedFileReader;
use parquet::file::serialized_reader::ReadOptionsBuilder;
use parquet::file::statistics::Statistics;
use parquet::file::writer::TrackedWrite;
use parquet::schema::parser::parse_message_type;
use parquet::schema::types::{
    ColumnDescPtr, ColumnDescriptor, ColumnPath, SchemaDescriptor, Type as SchemaType,
};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const REDUCED_CI_COLS: [usize; 1] = [0];
const REDUCED_OI_COLS: [usize; 3] = [0, 1, 4];

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

fn load_small_file() -> (Bytes, String) {
    if let Some(dir) = std::env::var_os("PARQUET_TEST_DATA") {
        let path = PathBuf::from(dir).join("alltypes_tiny_pages.parquet");
        if path.is_file() {
            return (
                Bytes::from(std::fs::read(&path).unwrap()),
                path.display().to_string(),
            );
        }
    }

    let types = [
        ("id", DataType::Int32),
        ("bool_col", DataType::Boolean),
        ("tinyint_col", DataType::Int32),
        ("smallint_col", DataType::Int32),
        ("int_col", DataType::Int32),
        ("bigint_col", DataType::Int64),
        ("float_col", DataType::Float32),
        ("double_col", DataType::Float64),
        ("date_string_col", DataType::Utf8),
        ("string_col", DataType::Utf8),
        (
            "timestamp_col",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
        ),
        ("year", DataType::Int32),
        ("month", DataType::Int32),
    ];

    let schema = Arc::new(Schema::new(
        types
            .into_iter()
            .map(|(k, t)| Field::new(k, t, true))
            .collect::<Vec<_>>(),
    ));

    let batch = create_random_batch(Arc::clone(&schema), 7_300, 0.0, 0.5).unwrap();
    let props = WriterProperties::builder()
        .set_dictionary_enabled(false)
        .set_data_page_row_count_limit(20)
        .set_write_batch_size(20)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();

    let mut out = Vec::new();
    let mut w = ArrowWriter::try_new(&mut out, schema, Some(props)).unwrap();
    w.write(&batch).unwrap();
    w.close().unwrap();
    (Bytes::from(out), "synthetic alltypes_tiny_pages".to_owned())
}

fn get_footer_bytes(data: &Bytes) -> Bytes {
    let end = data.len() - 8;
    let len = u32::from_le_bytes(data[end..end + 4].try_into().unwrap()) as usize;
    data.slice(end - len..end)
}

/// Mirrors `arrow-rs`'s `parquet/benches/metadata.rs::encoded_meta`.
fn encoded_meta(
    num_columns: usize,
    num_row_groups: usize,
    is_nullable: bool,
    has_lists: bool,
    write_path_in_schema: bool,
) -> Bytes {
    let mut rng = StdRng::seed_from_u64(42);
    let mut descs = Vec::with_capacity(num_columns);
    let mut msg = "message test_schema {".to_string();
    for i in 0..num_columns {
        write!(msg, "REQUIRED FLOAT {i};").ok();
        let ty = SchemaType::primitive_type_builder(&i.to_string(), PhysicalType::FLOAT)
            .build()
            .unwrap();
        descs.push(ColumnDescPtr::new(ColumnDescriptor::new(
            Arc::new(ty),
            0,
            0,
            ColumnPath::new(vec![]),
        )));
    }
    msg.push('}');

    let schema = Arc::new(SchemaDescriptor::new(Arc::new(
        parse_message_type(&msg).unwrap(),
    )));

    let stats = Statistics::float(Some(rng.random()), Some(rng.random()), None, Some(0), false);

    let (var_size, rep_hist, def_hist) = match (is_nullable, has_lists) {
        (true, true) => (
            Some(rng.random_range(0..1_000_000_000)),
            Some(LevelHistogram::from(vec![1500i64; 2])),
            Some(LevelHistogram::from(vec![1000i64; 3])),
        ),
        (true, false) => (
            Some(rng.random_range(0..1_000_000_000)),
            None,
            Some(LevelHistogram::from(vec![1500i64; 2])),
        ),
        _ => (None, None, None),
    };

    let row_groups = (0..num_row_groups)
        .map(|i| {
            let columns = (0..num_columns)
                .map(|j| {
                    ColumnChunkMetaData::builder(Arc::clone(&descs[j]))
                        .set_encodings(vec![Encoding::PLAIN, Encoding::RLE_DICTIONARY])
                        .set_compression_codec(CompressionCodec::UNCOMPRESSED)
                        .set_num_values(rng.random_range(1..1_000_000))
                        .set_total_compressed_size(rng.random_range(50_000..5_000_000))
                        .set_data_page_offset(rng.random_range(4..2_000_000_000))
                        .set_dictionary_page_offset(Some(rng.random_range(4..2_000_000_000)))
                        .set_statistics(stats.clone())
                        .set_page_encoding_stats(vec![
                            PageEncodingStats {
                                page_type: PageType::DICTIONARY_PAGE,
                                encoding: Encoding::PLAIN,
                                count: 1,
                            },
                            PageEncodingStats {
                                page_type: PageType::DATA_PAGE,
                                encoding: Encoding::RLE_DICTIONARY,
                                count: 10,
                            },
                        ])
                        .set_offset_index_offset(Some(rng.random_range(0..2_000_000_000)))
                        .set_offset_index_length(Some(rng.random_range(1..100_000)))
                        .set_column_index_offset(Some(rng.random_range(0..2_000_000_000)))
                        .set_column_index_length(Some(rng.random_range(1..100_000)))
                        .set_unencoded_byte_array_data_bytes(var_size)
                        .set_repetition_level_histogram(rep_hist.clone())
                        .set_definition_level_histogram(def_hist.clone())
                        .build()
                        .unwrap()
                })
                .collect();

            RowGroupMetaData::builder(Arc::clone(&schema))
                .set_column_metadata(columns)
                .set_total_byte_size(rng.random_range(1..2_000_000_000))
                .set_num_rows(rng.random_range(1..10_000_000_000))
                .set_ordinal(i as i32)
                .build()
                .unwrap()
        })
        .collect();

    let fm = FileMetaData::new(
        1,
        rng.random_range(1..2_000_000_000),
        Some("parquet-rs".into()),
        None,
        schema,
        None,
    );

    let metadata = ParquetMetaData::new(fm, row_groups);
    let mut buf = Vec::with_capacity(1024);
    let mut w = ParquetMetaDataWriter::new_with_tracked(TrackedWrite::new(&mut buf), &metadata);
    if !write_path_in_schema {
        w = w.with_write_path_in_schema(false);
    }
    w.finish().unwrap();
    black_box(buf).into()
}

fn read_reduced_page_indexes(meta: &Par1Metadata, data: &[u8]) {
    let leaves = meta.file_metadata().schema_descr().columns();
    let mut ci = Vec::with_capacity(meta.num_row_groups() * REDUCED_CI_COLS.len());
    let mut oi = Vec::with_capacity(meta.num_row_groups() * REDUCED_OI_COLS.len());
    for rg in meta.row_groups() {
        for &c in &REDUCED_CI_COLS {
            if let Some(r) = column_index_range(rg.column(c)).unwrap() {
                ci.push(
                    decode_leaf_column_index(&data[r.start as usize..r.end as usize], &leaves[c])
                        .unwrap(),
                );
            }
        }
        for &c in &REDUCED_OI_COLS {
            if let Some(r) = offset_index_range(rg.column(c)).unwrap() {
                oi.push(decode_offset_index(&data[r.start as usize..r.end as usize]).unwrap());
            }
        }
    }
    black_box((ci, oi));
}

fn assert_parity(name: &str, old: &ParquetMetaData, new: &Par1Metadata) {
    assert_eq!(
        old.file_metadata().version(),
        new.file_metadata().version(),
        "{name}: version"
    );
    assert_eq!(
        old.file_metadata().num_rows(),
        new.file_metadata().num_rows(),
        "{name}: num_rows"
    );
    assert_eq!(
        old.num_row_groups(),
        new.num_row_groups(),
        "{name}: row_groups"
    );
    assert_eq!(
        old.file_metadata().schema_descr().num_columns(),
        new.file_metadata().schema_descr().num_columns(),
        "{name}: columns"
    );
    let mut sum = (0i64, 0i64, 0i64, 0i64, 0usize, 0usize, 0usize, 0usize);
    for (org, nrg) in old.row_groups().iter().zip(new.row_groups().iter()) {
        assert_eq!(org.num_rows(), nrg.num_rows(), "{name}: rg num_rows");
        for (oc, nc) in org.columns().iter().zip(nrg.columns()) {
            sum.0 = sum.0.wrapping_add(oc.num_values());
            sum.1 = sum.1.wrapping_add(nc.num_values());
            sum.2 = sum.2.wrapping_add(oc.compressed_size());
            sum.3 = sum.3.wrapping_add(nc.total_compressed_size());
            sum.4 += usize::from(oc.statistics().is_some());
            sum.5 += usize::from(nc.statistics().is_some());
            sum.6 += usize::from(oc.page_encoding_stats().is_some());
            sum.7 += usize::from(nc.encoding_stats().is_some());
        }
    }
    assert_eq!(
        (sum.0, sum.2, sum.4, sum.6),
        (sum.1, sum.3, sum.5, sum.7),
        "{name}: chunk parity"
    );
}

fn bench_pair(
    c: &mut Criterion,
    name: &str,
    bytes: usize,
    mut old: impl FnMut(),
    mut new: impl FnMut(),
) {
    let mut g = c.benchmark_group(name);
    g.throughput(Throughput::Bytes(bytes as u64));
    g.bench_function("old", |b| b.iter(&mut old));
    g.bench_function("new", |b| b.iter(&mut new));
    g.finish();
}

fn bench_decode(
    c: &mut Criterion,
    name: &str,
    buf: &[u8],
    old_opts: &ParquetMetaDataOptions,
    new_opts: Option<&MetadataOptions>,
) {
    let mut g = c.benchmark_group(name);
    g.throughput(Throughput::Bytes(buf.len() as u64));
    g.bench_function("old", |b| {
        b.iter(|| {
            black_box(
                ParquetMetaDataReader::decode_metadata_with_options(buf, Some(old_opts)).unwrap(),
            )
        });
    });
    if let Some(new_opts) = new_opts {
        let o = ParquetMetaDataReader::decode_metadata_with_options(buf, Some(old_opts)).unwrap();
        let n = decode_file_metadata(buf, new_opts).unwrap();
        assert_parity(name, &o, &n);
        g.bench_function("new", |b| {
            b.iter(|| black_box(decode_file_metadata(buf, new_opts).unwrap()));
        });
    }
    g.finish();
}

fn bench_decode_variants(c: &mut Criterion, prefix: &str, buf: &[u8]) {
    let full = ParquetMetaDataOptions::new().with_encoding_stats_as_mask(false);
    let schema = ParquetMetaDataReader::decode_schema(buf).unwrap();
    bench_decode(
        c,
        &format!("{prefix}metadata"),
        buf,
        &full,
        Some(&MetadataOptions::new()),
    );
    bench_decode(
        c,
        &format!("{prefix}with_schema"),
        buf,
        &full.clone().with_schema(schema),
        None,
    );
    bench_decode(
        c,
        &format!("{prefix}stats_mask"),
        buf,
        &ParquetMetaDataOptions::new().with_encoding_stats_as_mask(true),
        None,
    );
    bench_decode(
        c,
        &format!("{prefix}skip_pes"),
        buf,
        &ParquetMetaDataOptions::new().with_encoding_stats_policy(ParquetStatisticsPolicy::SkipAll),
        Some(&MetadataOptions::new().with_skip_encoding_stats(true)),
    );
    bench_decode(
        c,
        &format!("{prefix}skip_col_stats"),
        buf,
        &full.with_column_stats_policy(ParquetStatisticsPolicy::SkipAll),
        Some(&MetadataOptions::new().with_skip_statistics(true)),
    );
}

fn row_groups_slice(buf: &[u8]) -> &[u8] {
    let mut r = Decoder::new(buf);
    let mut last = 0;
    while let Some(f) = r.next_field(&mut last).unwrap() {
        if f.id == 4 && f.ty == FieldType::List {
            let start = buf.len() - r.remaining();
            r.skip(f.ty).unwrap();
            let end = buf.len() - r.remaining();
            return &buf[start..end];
        }
        r.skip(f.ty).unwrap();
    }
    panic!("missing FileMetaData.row_groups field");
}

fn bench_skip_wide(c: &mut Criterion, name: &str, buf: &[u8]) {
    let rg_bytes = row_groups_slice(buf);
    let skip_generic = |bytes: &[u8]| {
        let mut r = Decoder::new(bytes);
        let len = r
            .list_header()
            .unwrap()
            .expect(ElementType::Struct)
            .unwrap();
        for _ in 0..len {
            r.skip(FieldType::Struct).unwrap();
        }
        (len, r.remaining())
    };
    let expected = skip_generic(rg_bytes);
    assert_eq!(expected.1, 0, "{name}: trailing row_groups bytes");
    {
        let mut r = Decoder::new(rg_bytes);
        let len = ColumnChunkSkipper::straight_only()
            .skip_row_groups(&mut r)
            .unwrap();
        assert_eq!((len, r.remaining()), expected, "{name}: straight parity");
    }
    {
        let mut r = Decoder::new(rg_bytes);
        let len = ColumnChunkSkipper::new().skip_row_groups(&mut r).unwrap();
        assert_eq!((len, r.remaining()), expected, "{name}: adaptive parity");
    }
    let summary = decode_file_summary(buf).unwrap();
    assert_eq!(
        summary.num_row_groups(),
        expected.0,
        "{name}: summary parity"
    );

    let mut g = c.benchmark_group(name);
    g.throughput(Throughput::Bytes(rg_bytes.len() as u64));
    g.bench_function("generic", |b| b.iter(|| black_box(skip_generic(rg_bytes))));
    g.bench_function("straight", |b| {
        b.iter(|| {
            let mut r = Decoder::new(rg_bytes);
            let n = ColumnChunkSkipper::straight_only()
                .skip_row_groups(&mut r)
                .unwrap();
            black_box((n, r.remaining()))
        });
    });
    g.bench_function("adaptive", |b| {
        b.iter(|| {
            let mut r = Decoder::new(rg_bytes);
            let n = ColumnChunkSkipper::new().skip_row_groups(&mut r).unwrap();
            black_box((n, r.remaining()))
        });
    });
    g.finish();

    let mut gs = c.benchmark_group(format!("{name}_summary"));
    gs.throughput(Throughput::Bytes(buf.len() as u64));
    gs.bench_function("new", |b| {
        b.iter(|| black_box(decode_file_summary(buf).unwrap()));
    });
    gs.finish();
}

fn bench(c: &mut Criterion) {
    let (data, src) = load_small_file();
    let footer = get_footer_bytes(&data);
    let old_meta = ParquetMetaDataReader::new()
        .with_page_index_policy(PageIndexPolicy::Skip)
        .parse_and_finish(&data)
        .unwrap();
    let mut new_meta = decode_footer(&data, &MetadataOptions::new()).unwrap();
    eprintln!("small {src}: file={}B footer={}B", data.len(), footer.len());

    bench_pair(
        c,
        "open_default",
        footer.len(),
        || {
            let opts = ReadOptionsBuilder::new()
                .with_encoding_stats_as_mask(false)
                .build();
            black_box(SerializedFileReader::new_with_options(data.clone(), opts).unwrap());
        },
        || {
            black_box(decode_footer(&data, &MetadataOptions::new()).unwrap());
        },
    );
    bench_pair(
        c,
        "open_page_index",
        data.len(),
        || {
            let opts = ReadOptionsBuilder::new()
                .with_page_index()
                .with_encoding_stats_as_mask(false)
                .build();
            black_box(SerializedFileReader::new_with_options(data.clone(), opts).unwrap());
        },
        || {
            let mut m = decode_footer(&data, &MetadataOptions::new()).unwrap();
            decode_page_indexes(&mut m, &data, 0).unwrap();
            black_box(m);
        },
    );

    let mut old_idx = ParquetMetaDataReader::new_with_metadata(old_meta.clone())
        .with_page_index_policy(PageIndexPolicy::Required);
    let idx_bytes = new_meta
        .row_groups()
        .iter()
        .flat_map(par1_format::metadata::RowGroupMetaData::columns)
        .map(|col| {
            (col.column_index_length().unwrap_or(0) + col.offset_index_length().unwrap_or(0))
                as usize
        })
        .sum();
    bench_pair(
        c,
        "read_page_index",
        idx_bytes,
        || {
            old_idx.read_page_indexes(&data).unwrap();
            black_box(&old_idx);
        },
        || {
            decode_page_indexes(&mut new_meta, &data, 0).unwrap();
            black_box(&new_meta);
        },
    );

    let mut old_red = ParquetMetaDataReader::new_with_metadata(old_meta)
        .with_page_index_policy(PageIndexPolicy::Required)
        .with_column_index_mask(ColumnChunkMask::columns(REDUCED_CI_COLS))
        .with_offset_index_mask(ColumnChunkMask::columns(REDUCED_OI_COLS));
    let red_bytes = new_meta
        .row_groups()
        .iter()
        .map(|rg| {
            REDUCED_CI_COLS
                .iter()
                .map(|&i| rg.column(i).column_index_length().unwrap_or(0) as usize)
                .sum::<usize>()
                + REDUCED_OI_COLS
                    .iter()
                    .map(|&i| rg.column(i).offset_index_length().unwrap_or(0) as usize)
                    .sum::<usize>()
        })
        .sum();
    bench_pair(
        c,
        "read_page_index_reduced_columns",
        red_bytes,
        || {
            old_red.read_page_indexes(&data).unwrap();
            black_box(&old_red);
        },
        || read_reduced_page_indexes(&new_meta, &data),
    );
    bench_decode_variants(c, "decode_", &footer);

    let cols = env_usize("PAR1_BENCH_COLS", 10_000);
    let rgs = env_usize("PAR1_BENCH_ROW_GROUPS", 10);
    let full = ParquetMetaDataOptions::new().with_encoding_stats_as_mask(false);

    let wide = encoded_meta(cols, rgs, false, false, true);
    eprintln!("wide {cols} cols x {rgs} rgs: {}B", wide.len());
    bench_decode_variants(c, "wide_decode_", &wide);
    bench_skip_wide(c, "wide_skip", &wide);

    let wide_no_path = encoded_meta(cols, rgs, false, false, false);
    bench_decode(
        c,
        "wide_decode_no_path_in_schema",
        &wide_no_path,
        &full,
        Some(&MetadataOptions::new()),
    );
    bench_skip_wide(c, "wide_skip_no_path", &wide_no_path);

    let wide_size = encoded_meta(cols, rgs, true, true, true);
    bench_decode(
        c,
        "wide_decode_size_stats",
        &wide_size,
        &full,
        Some(&MetadataOptions::new()),
    );
    bench_skip_wide(c, "wide_skip_size_stats", &wide_size);
    bench_decode(
        c,
        "wide_decode_size_stats_mask",
        &wide_size,
        &ParquetMetaDataOptions::default(),
        None,
    );
    bench_decode(
        c,
        "wide_decode_skip_size_stats",
        &wide_size,
        &full.with_size_stats_policy(ParquetStatisticsPolicy::SkipAll),
        Some(&MetadataOptions::new().with_skip_size_statistics(true)),
    );
    bench_decode(
        c,
        "wide_decode_skip_size_stats_mask",
        &wide_size,
        &ParquetMetaDataOptions::new().with_size_stats_policy(ParquetStatisticsPolicy::SkipAll),
        None,
    );
    bench_decode(
        c,
        "wide_decode_skip_all_stats",
        &wide_size,
        &ParquetMetaDataOptions::new()
            .with_column_stats_policy(ParquetStatisticsPolicy::SkipAll)
            .with_encoding_stats_policy(ParquetStatisticsPolicy::SkipAll)
            .with_size_stats_policy(ParquetStatisticsPolicy::SkipAll),
        Some(
            &MetadataOptions::new()
                .with_skip_statistics(true)
                .with_skip_encoding_stats(true)
                .with_skip_size_statistics(true),
        ),
    );
}

criterion_group!(benches, bench);
criterion_main!(benches);
