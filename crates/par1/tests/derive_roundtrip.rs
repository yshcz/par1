//! Integration tests for `#[derive(ParquetRow, ParquetRead, ParquetWrite, ParquetSchema)]`.

#![cfg(all(feature = "reader", feature = "writer", feature = "derive"))]

use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::io;
use std::ops::Range;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use par1::format::errors::ParquetErrorKind;
use par1::format::metadata::SortingColumn;
use par1::format::types::{
    Compression, Encoding, LogicalType, PhysicalType, TimeUnit as FmtTimeUnit,
};
use par1::ir::schema::{IrType, TimeUnit};
use par1::row::{
    AsyncRowWriter, ParquetRowView, ParquetSchema, ParquetWrite, RowWriter, read_from_bytes,
    write_file, write_options, write_to_bytes, write_to_vec,
};
use par1::{
    AsyncReadAt, ColumnSelector, IoFuture, OpenOptions, ParquetFile, ParquetRead, ParquetRow,
    ParquetWrite as DeriveParquetWrite, Result, ScanOptions, SchemaOptions, StatisticsLevel,
    read_file,
};

fn block_ready<F: Future>(fut: F) -> F::Output {
    let mut fut = pin!(fut);
    let mut cx = Context::from_waker(Waker::noop());
    match fut.as_mut().poll(&mut cx) {
        Poll::Ready(out) => out,
        Poll::Pending => panic!("unexpected Pending future"),
    }
}

#[derive(Clone)]
struct MemAsyncSource(Bytes);

impl AsyncReadAt for MemAsyncSource {
    fn size(&self) -> IoFuture<u64> {
        let len = self.0.len() as u64;
        Box::pin(std::future::ready(Ok(len)))
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        let end = range.end as usize;
        let start = range.start as usize;
        let result = if range.start > range.end || end > self.0.len() {
            Err(io::Error::new(io::ErrorKind::UnexpectedEof, "out of range"))
        } else {
            Ok(self.0.slice(start..end))
        };
        Box::pin(std::future::ready(result))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
#[parquet(transparent)]
struct UserId(i64);

#[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
#[parquet(rename_all = "snake_case")]
enum EventKind {
    PageView,
    ButtonClick,
    #[parquet(rename = "checkout_done")]
    Purchase,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct Address {
    city: String,
    zip: Option<String>,
    country_code: [u8; 2],
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct FullRecord {
    flag: bool,
    n_i8: i8,
    n_i16: i16,
    n_i32: i32,
    n_i64: i64,
    n_u8: u8,
    n_u16: u16,
    n_u32: u32,
    n_u64: u64,
    n_f32: f32,
    n_f64: f64,
    text: String,
    opt_text: Option<String>,
    payload: Vec<u8>,
    raw_bytes: Bytes,
    digest: [u8; 16],
    user_id: UserId,
    opt_user_id: Option<UserId>,
    kind: EventKind,
    opt_kind: Option<EventKind>,
    tags: Vec<String>,
    blobs: Vec<Vec<u8>>,
    nested_nums: Option<Vec<Option<i32>>>,
    opt_u8_list: Vec<Option<u8>>,
    address: Address,
    opt_address: Option<Address>,
    history: Vec<Address>,
    scores: BTreeMap<String, i64>,
    labels: HashMap<String, Option<String>>,
}

#[test]
fn full_types_and_nested_roundtrip() -> Result<()> {
    let addr1 = Address {
        city: "Seoul".into(),
        zip: Some("06000".into()),
        country_code: *b"KR",
    };
    let addr2 = Address {
        city: "Busan".into(),
        zip: None,
        country_code: *b"KR",
    };
    let rows = vec![
        FullRecord {
            flag: true,
            n_i8: -8,
            n_i16: -16,
            n_i32: -32,
            n_i64: -64,
            n_u8: 250,
            n_u16: 65000,
            n_u32: 4_000_000_000,
            n_u64: u64::MAX - 5,
            n_f32: 1.5,
            n_f64: -2.25,
            text: "short".into(),
            opt_text: Some("a string longer than twelve bytes".into()),
            payload: vec![0, 1, 2, 255],
            raw_bytes: Bytes::from_static(b"hello-bytes"),
            digest: [7u8; 16],
            user_id: UserId(101),
            opt_user_id: Some(UserId(202)),
            kind: EventKind::PageView,
            opt_kind: Some(EventKind::Purchase),
            tags: vec!["rust".into(), "parquet".into()],
            blobs: vec![vec![1, 2], vec![], vec![9]],
            nested_nums: Some(vec![Some(10), None, Some(30)]),
            opt_u8_list: vec![Some(1), None, Some(255)],
            address: addr1.clone(),
            opt_address: Some(addr2.clone()),
            history: vec![addr1.clone(), addr2.clone()],
            scores: BTreeMap::from([("a".into(), 1), ("b".into(), 2)]),
            labels: HashMap::from([("env".into(), Some("prod".into())), ("empty".into(), None)]),
        },
        FullRecord {
            flag: false,
            n_i8: 127,
            n_i16: 1024,
            n_i32: 0,
            n_i64: i64::MAX,
            n_u8: 0,
            n_u16: 0,
            n_u32: 0,
            n_u64: 42,
            n_f32: 0.0,
            n_f64: 99.5,
            text: "another string longer than twelve bytes!".into(),
            opt_text: None,
            payload: vec![],
            raw_bytes: Bytes::new(),
            digest: [0u8; 16],
            user_id: UserId(303),
            opt_user_id: None,
            kind: EventKind::ButtonClick,
            opt_kind: None,
            tags: vec![],
            blobs: vec![],
            nested_nums: None,
            opt_u8_list: vec![],
            address: addr2,
            opt_address: None,
            history: vec![],
            scores: BTreeMap::new(),
            labels: HashMap::new(),
        },
    ];

    // Confirm Vec<u8> maps to Binary (not List<u8>) and [u8; 16] to FixedSizeBinary(16).
    let schema = FullRecord::schema();
    let payload_field = schema
        .fields()
        .iter()
        .find(|f| f.name() == "payload")
        .unwrap();
    assert_eq!(payload_field.data_type(), &IrType::Binary);
    let digest_field = schema
        .fields()
        .iter()
        .find(|f| f.name() == "digest")
        .unwrap();
    assert_eq!(digest_field.data_type(), &IrType::FixedSizeBinary(16));

    let bytes = write_to_bytes(&rows)?;
    let meta = ParquetFile::open(&bytes, OpenOptions::default())?;
    let payload_leaf = meta.leaf_mapping().leaf_for_name("payload").unwrap();
    assert_eq!(
        meta.parquet_schema().column(payload_leaf).physical_type(),
        PhysicalType::BYTE_ARRAY
    );
    let digest_leaf = meta.leaf_mapping().leaf_for_name("digest").unwrap();
    let digest_descr = meta.parquet_schema().column(digest_leaf);
    assert_eq!(
        digest_descr.physical_type(),
        PhysicalType::FIXED_LEN_BYTE_ARRAY
    );
    assert_eq!(digest_descr.type_length(), Some(16));

    // Roundtrip with default offset strings and with force_view_types(true).
    let decoded: Vec<FullRecord> = read_from_bytes(bytes.clone())?;
    assert_eq!(decoded, rows);

    let view_open =
        OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true));
    let view_file = ParquetFile::open(&bytes, view_open)?;
    let decoded_views: Vec<FullRecord> =
        FullRecord::reader_from_file(view_file, bytes, ScanOptions::default())?
            .collect::<Result<_>>()?;
    assert_eq!(decoded_views, rows);
    Ok(())
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct LogicalRow {
    #[parquet(date)]
    day: i32,
    #[parquet(time_ms)]
    t_ms: i32,
    #[parquet(time_us)]
    t_us: i64,
    #[parquet(time_ns)]
    t_ns: Option<i64>,
    #[parquet(timestamp_ms)]
    ts_ms: i64,
    #[parquet(timestamp_us, tz = "UTC")]
    ts_us_utc: i64,
    #[parquet(timestamp_ns, tz = "UTC")]
    ts_ns_utc: Option<i64>,
    #[parquet(decimal(9, 2))]
    price_32: i32,
    #[parquet(decimal(18, 4))]
    price_64: i64,
    #[parquet(decimal(30, 6))]
    price_128: Option<i128>,
    #[parquet(float16)]
    half_bits: u16,
}

#[test]
fn logical_types_metadata_and_roundtrip() -> Result<()> {
    let schema = LogicalRow::schema();
    assert_eq!(schema.field(0).unwrap().data_type(), &IrType::Date32);
    assert_eq!(
        schema.field(1).unwrap().data_type(),
        &IrType::Time32(TimeUnit::Millisecond)
    );
    assert_eq!(
        schema.field(2).unwrap().data_type(),
        &IrType::Time64(TimeUnit::Microsecond)
    );
    assert_eq!(
        schema.field(4).unwrap().data_type(),
        &IrType::Timestamp(TimeUnit::Millisecond, None)
    );
    assert_eq!(
        schema.field(5).unwrap().data_type(),
        &IrType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
    );
    assert_eq!(
        schema.field(7).unwrap().data_type(),
        &IrType::Decimal32(9, 2)
    );
    assert_eq!(
        schema.field(8).unwrap().data_type(),
        &IrType::Decimal64(18, 4)
    );
    assert_eq!(
        schema.field(9).unwrap().data_type(),
        &IrType::Decimal128(30, 6)
    );
    assert_eq!(schema.field(10).unwrap().data_type(), &IrType::Float16);

    let rows = vec![
        LogicalRow {
            day: 19_800,
            t_ms: 43_200_000,
            t_us: 1_234_567,
            t_ns: Some(9_999_999_999),
            ts_ms: 1_700_000_000_000,
            ts_us_utc: 1_700_000_000_123_456,
            ts_ns_utc: Some(1_700_000_000_123_456_789),
            price_32: 12_345,
            price_64: -987_654_321,
            price_128: Some(123_456_789_012_345_678_901_234),
            half_bits: 0x3c00, // 1.0 in binary16
        },
        LogicalRow {
            day: 19_801,
            t_ms: 0,
            t_us: 0,
            t_ns: None,
            ts_ms: 0,
            ts_us_utc: 0,
            ts_ns_utc: None,
            price_32: 0,
            price_64: 0,
            price_128: None,
            half_bits: 0x4000, // 2.0 in binary16
        },
    ];

    let bytes = write_to_bytes(&rows)?;
    let meta = ParquetFile::open(&bytes, OpenOptions::default())?;
    let cols = meta.parquet_schema().columns();
    assert_eq!(cols[0].logical_type(), Some(&LogicalType::Date));
    assert_eq!(
        cols[5].logical_type(),
        Some(&LogicalType::timestamp(true, FmtTimeUnit::MICROS))
    );
    assert_eq!(cols[7].logical_type(), Some(&LogicalType::decimal(2, 9)));
    assert_eq!(cols[10].logical_type(), Some(&LogicalType::Float16));

    let back: Vec<LogicalRow> = read_from_bytes(bytes)?;
    assert_eq!(back, rows);
    Ok(())
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
#[parquet(sort_by(ts, id desc nulls_first))]
struct TunedLog {
    #[parquet(timestamp_us, delta)]
    ts: i64,
    #[parquet(field_id = 10, delta, no_dict)]
    id: u64,
    #[parquet(field_id = 20, rename = "uid", dict, bloom(fpp = 0.01, ndv = 256))]
    user_id: String,
    #[parquet(byte_stream_split, stats = "chunk")]
    latency: f32,
    #[parquet(stats = "none", uncompressed)]
    raw: Vec<u8>,
    bbox: Bbox,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct Bbox {
    xmin: f32,
    ymin: f32,
    xmax: f32,
    ymax: f32,
}

#[test]
fn storage_options_and_sort_by_are_applied() -> Result<()> {
    let opts = write_options::<TunedLog>();
    assert_eq!(
        opts.column_encoding(&"ts".into()),
        Some(Encoding::DELTA_BINARY_PACKED)
    );
    assert_eq!(
        opts.column_encoding(&"id".into()),
        Some(Encoding::DELTA_BINARY_PACKED)
    );
    assert_eq!(
        opts.column_statistics(&"latency".into()),
        StatisticsLevel::Chunk
    );
    assert_eq!(opts.column_statistics(&"raw".into()), StatisticsLevel::None);
    assert_eq!(
        opts.column_compression(&"raw".into()),
        Compression::UNCOMPRESSED
    );
    let bloom = opts.column_bloom_filter(&"uid".into()).expect("bloom set");
    assert!((bloom.fpp() - 0.01).abs() < 1e-12);
    assert_eq!(bloom.ndv(), Some(256));
    assert_eq!(
        opts.sorting_columns(),
        &[
            SortingColumn::new(0, false, false),
            SortingColumn::new(1, true, true),
        ]
    );

    let rows = vec![
        TunedLog {
            ts: 100,
            id: 2,
            user_id: "alice".into(),
            latency: 12.5,
            raw: b"abc".to_vec(),
            bbox: Bbox {
                xmin: -5.0,
                ymin: 1.0,
                xmax: 5.0,
                ymax: 2.0,
            },
        },
        TunedLog {
            ts: 200,
            id: 1,
            user_id: "bob-with-a-longer-id".into(),
            latency: 45.0,
            raw: b"xyz".to_vec(),
            bbox: Bbox {
                xmin: 10.0,
                ymin: 3.0,
                xmax: 20.0,
                ymax: 4.0,
            },
        },
    ];

    let bytes = write_to_bytes(&rows)?;
    let meta = ParquetFile::open(&bytes, OpenOptions::default())?;
    let rg = meta.row_group(0)?;
    assert_eq!(
        rg.sorting_columns(),
        Some(
            [
                SortingColumn::new(0, false, false),
                SortingColumn::new(1, true, true),
            ]
            .as_slice()
        )
    );
    assert!(
        rg.column(ColumnSelector::leaf(2))?
            .bloom_filter_offset()
            .is_some()
    );

    let back: Vec<TunedLog> = read_from_bytes(bytes)?;
    assert_eq!(back, rows);
    Ok(())
}

#[derive(Debug, Clone, PartialEq, ParquetRead)]
struct BboxXOnly {
    xmin: f32,
}

#[derive(Debug, Clone, PartialEq, ParquetRead)]
struct PartialLog {
    #[parquet(field_id = 20)]
    renamed_user: String,
    bbox: BboxXOnly,
    #[parquet(default)]
    missing_count: i32,
    #[parquet(default = "99")]
    missing_version: i32,
    #[parquet(skip, default = "true")]
    local_flag: bool,
}

#[test]
fn partial_projection_field_id_default_and_skip() -> Result<()> {
    let rows = vec![
        TunedLog {
            ts: 10,
            id: 1,
            user_id: "alice".into(),
            latency: 1.0,
            raw: vec![1],
            bbox: Bbox {
                xmin: -12.0,
                ymin: 2.0,
                xmax: 3.0,
                ymax: 4.0,
            },
        },
        TunedLog {
            ts: 20,
            id: 2,
            user_id: "carol".into(),
            latency: 2.0,
            raw: vec![2],
            bbox: Bbox {
                xmin: 42.0,
                ymin: 5.0,
                xmax: 6.0,
                ymax: 7.0,
            },
        },
    ];
    let bytes = write_to_bytes(&rows)?;

    // Verify only 2 leaf columns are projected (`uid` and `bbox.xmin`).
    let reader = PartialLog::reader(bytes.clone())?;
    assert_eq!(reader.schema().fields().len(), 2);
    assert_eq!(reader.schema().field(0).unwrap().name(), "uid");
    assert_eq!(reader.schema().field(1).unwrap().name(), "bbox");
    let IrType::Struct(bbox_children) = reader.schema().field(1).unwrap().data_type() else {
        panic!("expected struct");
    };
    assert_eq!(bbox_children.len(), 1);
    assert_eq!(bbox_children[0].name(), "xmin");

    let decoded: Vec<PartialLog> = read_from_bytes(bytes)?;
    assert_eq!(
        decoded,
        vec![
            PartialLog {
                renamed_user: "alice".into(),
                bbox: BboxXOnly { xmin: -12.0 },
                missing_count: 0,
                missing_version: 99,
                local_flag: true,
            },
            PartialLog {
                renamed_user: "carol".into(),
                bbox: BboxXOnly { xmin: 42.0 },
                missing_count: 0,
                missing_version: 99,
                local_flag: true,
            },
        ]
    );
    Ok(())
}

#[derive(Debug, PartialEq, DeriveParquetWrite)]
struct BorrowedWrite<'a> {
    id: i64,
    label: &'a str,
    opt_label: Option<&'a str>,
    data: &'a [u8],
    tags: Vec<&'a str>,
    meta: BTreeMap<&'a str, i32>,
}

#[derive(Debug, PartialEq, ParquetRead)]
struct BorrowedRead<'a> {
    id: i64,
    label: &'a str,
    opt_label: Option<&'a str>,
    data: &'a [u8],
    tags: Vec<&'a str>,
    meta: BTreeMap<&'a str, i32>,
}

#[test]
fn borrowed_zero_copy_read_and_write_across_offsets_and_views() -> Result<()> {
    let input = vec![
        BorrowedWrite {
            id: 1,
            label: "inline",
            opt_label: Some("this string exceeds twelve bytes inline limit"),
            data: b"bin-1",
            tags: vec!["a", "long-tag-value-here"],
            meta: BTreeMap::from([("k1", 10), ("k2", 20)]),
        },
        BorrowedWrite {
            id: 2,
            label: "long-label-over-12-bytes",
            opt_label: None,
            data: b"0123456789abcdef",
            tags: vec![],
            meta: BTreeMap::new(),
        },
    ];
    let bytes = write_to_bytes(&input)?;

    for force_views in [false, true] {
        let open_opts =
            OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(force_views));
        let file = ParquetFile::open(&bytes, open_opts)?;
        let mut reader =
            BorrowedRead::reader_from_file(file, bytes.clone(), ScanOptions::default())?;
        let mut seen = Vec::new();
        while let Some(batch) = reader.next_batch()? {
            for row in batch {
                let row = row?;
                seen.push((
                    row.id,
                    row.label.to_owned(),
                    row.opt_label.map(str::to_owned),
                    row.data.to_vec(),
                    row.tags.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>(),
                    row.meta
                        .iter()
                        .map(|(k, v)| ((*k).to_owned(), *v))
                        .collect::<BTreeMap<_, _>>(),
                ));
            }
        }
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].1, "inline");
        assert_eq!(
            seen[0].2.as_deref(),
            Some("this string exceeds twelve bytes inline limit")
        );
        assert_eq!(seen[1].1, "long-label-over-12-bytes");
        assert_eq!(seen[1].2, None);
        assert_eq!(seen[1].3, b"0123456789abcdef");
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct FilterRow {
    id: i64,
    #[parquet(field_id = 7)]
    region: Option<String>,
    kind: EventKind,
    user: Address,
}

#[test]
fn typed_column_handles_build_filters() -> Result<()> {
    let rows = vec![
        FilterRow {
            id: 1,
            region: Some("ap-northeast-2".into()),
            kind: EventKind::PageView,
            user: Address {
                city: "Seoul".into(),
                zip: None,
                country_code: *b"KR",
            },
        },
        FilterRow {
            id: 2,
            region: None,
            kind: EventKind::Purchase,
            user: Address {
                city: "Seoul".into(),
                zip: None,
                country_code: *b"KR",
            },
        },
        FilterRow {
            id: 3,
            region: Some("us-east-1".into()),
            kind: EventKind::Purchase,
            user: Address {
                city: "New York".into(),
                zip: None,
                country_code: *b"US",
            },
        },
    ];
    let bytes = write_to_bytes(&rows)?;
    let c = FilterRow::cols();

    let opts = ScanOptions::new()
        .with_filter(c.id.in_range(1..=3))
        .with_filter(c.region.starts_with("ap-").or_null())
        .with_filter(c.user.city.eq("Seoul"))
        .with_filter(c.kind.eq(EventKind::Purchase));

    let matched: Vec<FilterRow> = FilterRow::reader_with(bytes, opts)?.collect::<Result<_>>()?;
    assert_eq!(matched.len(), 1);
    assert_eq!(matched[0].id, 2);
    Ok(())
}

#[test]
fn streaming_multi_batch_and_async_and_empty_roundtrip() -> Result<()> {
    let data: Vec<Address> = (0..250)
        .map(|i| Address {
            city: format!("city-{i}"),
            zip: (i % 3 == 0).then(|| format!("{i:05}")),
            country_code: *b"KR",
        })
        .collect();

    // Sync streaming with tiny internal batch size and tiny row groups.
    let opts = write_options::<Address>().with_max_row_group_rows(Some(60));
    let mut writer =
        RowWriter::<Address, Vec<u8>>::try_new_with(Vec::new(), opts)?.with_batch_size(17)?;
    writer.write(&data[0])?;
    writer.write_slice(&data[1..120])?;
    writer.write_iter(data[120..].iter().cloned())?;
    let (meta, buf) = writer.finish_into_inner()?;
    assert_eq!(meta.num_rows(), 250);
    assert!(meta.row_groups().len() >= 4);

    let back: Vec<Address> = read_from_bytes(buf)?;
    assert_eq!(back, data);

    // Async streaming write + read.
    let mut async_w =
        AsyncRowWriter::<Address, Vec<u8>>::try_new(Vec::new())?.with_batch_size(32)?;
    block_ready(async_w.write_slice(&data))?;
    let (_, async_buf) = block_ready(async_w.finish_into_inner())?;
    let mut async_r = block_ready(Address::async_reader(MemAsyncSource(Bytes::from(
        async_buf.clone(),
    ))))?;
    let mut async_back = Vec::new();
    while let Some(row) = block_ready(async_r.next())? {
        async_back.push(row);
    }
    assert_eq!(async_back, data);

    // Async batch-lending borrowed views without turbofish.
    #[derive(ParquetRead)]
    struct AddressView<'a> {
        city: &'a str,
        zip: Option<&'a str>,
        country_code: [u8; 2],
    }
    let mut async_view_r = block_ready(AddressView::async_reader_with(
        MemAsyncSource(Bytes::from(async_buf)),
        ScanOptions::new().with_batch_size(23),
    ))?;
    let mut view_back = Vec::new();
    while let Some(batch) = block_ready(async_view_r.next_batch())? {
        assert!(!batch.is_empty());
        for row in batch {
            let row = row?;
            view_back.push(Address {
                city: row.city.to_owned(),
                zip: row.zip.map(str::to_owned),
                country_code: row.country_code,
            });
        }
    }
    assert_eq!(view_back, data);

    // Calling next_batch after partial Iterator::next fails instead of dropping rows.
    let mut mixed = Address::reader_with(
        Bytes::from(write_to_vec(&data[..10])?),
        ScanOptions::new().with_batch_size(5),
    )?;
    let first = mixed.next().transpose()?.expect("first row");
    assert_eq!(first, data[0]);
    let err = mixed.next_batch().unwrap_err();
    assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));

    // Empty 0-row file roundtrip.
    let empty_buf = write_to_vec::<Address>(&[])?;
    let empty_back: Vec<Address> = read_from_bytes(empty_buf)?;
    assert!(empty_back.is_empty());

    // Local file 1-liner roundtrip.
    let tmp = std::env::temp_dir().join(format!("par1-derive-test-{}.parquet", std::process::id()));
    write_file(&tmp, &data[..5])?;
    let from_disk: Vec<Address> = read_file(&tmp)?;
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(from_disk, &data[..5]);
    Ok(())
}

#[derive(Debug, ParquetRead)]
struct StrictNonNull {
    opt_text: String,
}

#[derive(Debug, ParquetRow)]
struct NullableSrc {
    opt_text: Option<String>,
}

#[test]
fn rejects_unexpected_null_and_wrong_logical_type_and_unknown_enum() -> Result<()> {
    let bytes = write_to_bytes(&[NullableSrc { opt_text: None }])?;
    let err = read_from_bytes::<StrictNonNull>(bytes).unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );

    #[derive(Debug, ParquetRead)]
    struct ExpectDate {
        #[expect(dead_code, reason = "negative test expects deserialization error")]
        #[parquet(date)]
        n_i32: i32,
    }
    #[derive(Debug, ParquetRow)]
    struct PlainI32 {
        n_i32: i32,
    }
    let plain_bytes = write_to_bytes(&[PlainI32 { n_i32: 1 }])?;
    let err = read_from_bytes::<ExpectDate>(plain_bytes).unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );

    #[derive(Debug, ParquetRow)]
    struct StrKind {
        kind: String,
    }
    #[derive(Debug, ParquetRead)]
    struct EnumHolder {
        #[expect(dead_code, reason = "negative test expects deserialization error")]
        kind: EventKind,
    }
    let bad_enum = write_to_bytes(&[StrKind {
        kind: "bogus".into(),
    }])?;
    let err = read_from_bytes::<EnumHolder>(bad_enum).unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );
    assert!(err.to_string().contains("bogus"), "{err}");

    // Direct to_batch helper sanity check.
    let batch = PlainI32::to_batch(&[PlainI32 { n_i32: 7 }, PlainI32 { n_i32: 9 }])?;
    assert_eq!(batch.num_rows(), 2);
    Ok(())
}

#[cfg(all(feature = "zstd", feature = "snap"))]
#[test]
fn codec_attributes_write_and_read() -> Result<()> {
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct CompressedRow {
        #[parquet(zstd = 3)]
        a: String,
        #[parquet(snappy)]
        b: i64,
    }
    let rows = vec![
        CompressedRow {
            a: "compressible-value-repeated-repeated".into(),
            b: 123,
        },
        CompressedRow {
            a: "compressible-value-repeated-repeated".into(),
            b: 456,
        },
    ];
    let bytes = write_to_bytes(&rows)?;
    let back: Vec<CompressedRow> = read_from_bytes(bytes)?;
    assert_eq!(back, rows);
    Ok(())
}

#[test]
fn row_reader_and_async_row_reader_clear_buffered_rows_on_fatal_error() -> Result<()> {
    // Batch with a valid row 0 followed by a NULL row 1 failing non-null decoding.
    let failing = write_to_bytes(&[
        NullableSrc {
            opt_text: Some("first".into()),
        },
        NullableSrc { opt_text: None },
    ])?;

    let mut sync_reader = StrictNonNull::reader(failing.clone())?;
    let err = sync_reader.next().expect("error row").unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );
    assert!(sync_reader.next().is_none());
    assert!(sync_reader.next_batch()?.is_none());

    let mut async_reader = block_ready(StrictNonNull::async_reader(MemAsyncSource(failing)))?;
    let err = block_ready(async_reader.next()).unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );
    assert!(block_ready(async_reader.next())?.is_none());
    assert!(block_ready(async_reader.next_batch())?.is_none());

    // Calling next_batch while next() holds buffered rows is a recoverable
    // InvalidInput error that does not end the reader.
    let valid = write_to_bytes(&[
        NullableSrc {
            opt_text: Some("first".into()),
        },
        NullableSrc {
            opt_text: Some("second".into()),
        },
    ])?;

    let mut sync_ok = StrictNonNull::reader(valid.clone())?;
    assert_eq!(sync_ok.next().unwrap()?.opt_text, "first");
    let err = sync_ok.next_batch().unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );
    assert_eq!(sync_ok.next().unwrap()?.opt_text, "second");
    assert!(sync_ok.next().is_none());
    assert!(sync_ok.next_batch()?.is_none());

    let mut async_ok = block_ready(StrictNonNull::async_reader(MemAsyncSource(valid)))?;
    assert_eq!(block_ready(async_ok.next())?.unwrap().opt_text, "first");
    let err = block_ready(async_ok.next_batch()).unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
        "{err}"
    );
    assert_eq!(block_ready(async_ok.next())?.unwrap().opt_text, "second");
    assert!(block_ready(async_ok.next())?.is_none());
    assert!(block_ready(async_ok.next_batch())?.is_none());
    Ok(())
}

#[test]
fn row_reader_open_with_forwards_io_hints_to_footer_reads() -> Result<()> {
    use std::sync::{Arc, Mutex};

    use par1::{AsyncParquetReader, IoHints, ParquetReader, ReadAt};

    #[derive(Clone)]
    struct RecordingSource {
        data: Bytes,
        ranges: Arc<Mutex<Vec<Range<u64>>>>,
    }

    impl RecordingSource {
        fn new(data: Bytes) -> Self {
            Self {
                data,
                ranges: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn read_lens(&self) -> Vec<u64> {
            self.ranges
                .lock()
                .unwrap()
                .iter()
                .map(|r| r.end - r.start)
                .collect()
        }
    }

    impl ReadAt for RecordingSource {
        fn size(&self) -> io::Result<u64> {
            Ok(self.data.len() as u64)
        }

        fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
            self.ranges.lock().unwrap().push(range.clone());
            ReadAt::read_at(&self.data, range)
        }
    }

    impl AsyncReadAt for RecordingSource {
        fn size(&self) -> IoFuture<u64> {
            let len = self.data.len() as u64;
            Box::pin(std::future::ready(Ok(len)))
        }

        fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
            self.ranges.lock().unwrap().push(range.clone());
            let res = ReadAt::read_at(&self.data, range);
            Box::pin(std::future::ready(res))
        }
    }

    let rows = vec![
        NullableSrc {
            opt_text: Some("alpha".into()),
        },
        NullableSrc {
            opt_text: Some("beta".into()),
        },
    ];
    let bytes = write_to_bytes(&rows)?;
    let custom = IoHints::REMOTE.with_footer_prefetch(16).with_max_fetch(64);
    let opts = ScanOptions::new().with_io_hints(custom);

    let native_sync_src = RecordingSource::new(bytes.clone());
    let _native_sync = ParquetReader::open_with(native_sync_src.clone(), opts.clone())?;
    let expected_sync = native_sync_src.read_lens();
    assert_eq!(expected_sync.first().copied(), Some(16));
    assert!(expected_sync.iter().all(|&n| n <= 64), "{expected_sync:?}");

    let row_sync_src = RecordingSource::new(bytes.clone());
    let _row_sync = NullableSrc::reader_with(row_sync_src.clone(), opts.clone())?;
    assert_eq!(row_sync_src.read_lens(), expected_sync);

    let native_async_src = RecordingSource::new(bytes.clone());
    let _native_async = block_ready(AsyncParquetReader::open_with(
        native_async_src.clone(),
        opts.clone(),
    ))?;
    let expected_async = native_async_src.read_lens();
    assert_eq!(expected_async, expected_sync);

    let row_async_src = RecordingSource::new(bytes);
    let _row_async = block_ready(NullableSrc::async_reader_with(row_async_src.clone(), opts))?;
    assert_eq!(row_async_src.read_lens(), expected_async);
    Ok(())
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct Decimal38Row {
    v: i128,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct OptDecimal38Row {
    v: Option<i128>,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
#[parquet(transparent)]
struct TransparentMoney(i128);

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct NestedDecimalChild {
    #[parquet(decimal(5, 2))]
    small: i32,
    wide: i128,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct AllDecimalsRow {
    #[parquet(decimal(5, 2))]
    d32: i32,
    #[parquet(decimal(10, 2))]
    d64: Option<i64>,
    #[parquet(decimal(19, 2))]
    d128_narrow: i128,
    raw_i128: i128,
    opt_i128: Option<i128>,
    list_i128: Vec<i128>,
    map_i128: BTreeMap<String, i128>,
    money: TransparentMoney,
    nested: Option<NestedDecimalChild>,
}

#[test]
fn decimal_precision_bounds_roundtrip_and_reject_overflow() -> Result<()> {
    use par1::format::errors::ParquetErrorKind;
    use par1::row::{AsyncRowWriter, RowWriter};

    let max5 = 99_999_i32;
    let max10 = 9_999_999_999_i64;
    let max19 = 10_i128.pow(19) - 1;
    let max38 = 10_i128.pow(38) - 1;

    // 1. Exact boundary values across every decimal shape roundtrip losslessly.
    let mut map = BTreeMap::new();
    map.insert("lo".to_string(), -max38);
    map.insert("hi".to_string(), max38);
    let valid_rows = vec![
        AllDecimalsRow {
            d32: -max5,
            d64: Some(-max10),
            d128_narrow: -max19,
            raw_i128: -max38,
            opt_i128: Some(-max38),
            list_i128: vec![-max38, 0, max38],
            map_i128: map,
            money: TransparentMoney(-max38),
            nested: Some(NestedDecimalChild {
                small: -max5,
                wide: max38,
            }),
        },
        AllDecimalsRow {
            d32: max5,
            d64: None,
            d128_narrow: max19,
            raw_i128: max38,
            opt_i128: None,
            list_i128: vec![],
            map_i128: BTreeMap::new(),
            money: TransparentMoney(max38),
            nested: None,
        },
        AllDecimalsRow {
            d32: 0,
            d64: Some(max10),
            d128_narrow: 0,
            raw_i128: 0,
            opt_i128: Some(max38),
            list_i128: vec![0],
            map_i128: BTreeMap::new(),
            money: TransparentMoney(0),
            nested: Some(NestedDecimalChild {
                small: max5,
                wide: -max38,
            }),
        },
    ];

    let bytes = write_to_bytes(&valid_rows)?;
    let back: Vec<AllDecimalsRow> = read_from_bytes(bytes)?;
    assert_eq!(back, valid_rows);

    let assert_invalid = |err: par1::ParquetError, label: &str| {
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: expected InvalidInput, got {err:?}"
        );
    };

    // 2. Default i128 (DECIMAL(38, 0)) rejects i128::MIN, i128::MAX, and +/-10^38.
    for bad in [i128::MIN, i128::MAX, -max38 - 1, max38 + 1] {
        assert_invalid(
            write_to_bytes(&[Decimal38Row { v: bad }]).unwrap_err(),
            "Decimal38Row write_to_bytes",
        );
        assert_invalid(
            write_to_bytes(&[OptDecimal38Row { v: Some(bad) }]).unwrap_err(),
            "OptDecimal38Row write_to_bytes",
        );

        let mut async_w = AsyncRowWriter::<Decimal38Row, _>::try_new(Vec::new())?;
        assert_invalid(
            block_ready(async_w.write(&Decimal38Row { v: bad })).unwrap_err(),
            "AsyncRowWriter write",
        );
    }

    // 3. Single-column RowWriter remains usable after rejecting an out-of-range row.
    let mut rw = RowWriter::<Decimal38Row, _>::try_new(Vec::new())?;
    rw.write(&Decimal38Row { v: -max38 })?;
    assert_invalid(
        rw.write(&Decimal38Row { v: i128::MIN }).unwrap_err(),
        "RowWriter single write i128::MIN",
    );
    rw.write(&Decimal38Row { v: max38 })?;
    let (_, buf) = rw.finish_into_inner()?;
    let recovered: Vec<Decimal38Row> = read_from_bytes(Bytes::from(buf))?;
    assert_eq!(
        recovered,
        vec![Decimal38Row { v: -max38 }, Decimal38Row { v: max38 }]
    );

    // 4. Every explicit decimal(p, s) and nested decimal field rejects overflow.
    let base = valid_rows[1].clone();

    let mut bad_d32_hi = base.clone();
    bad_d32_hi.d32 = max5 + 1;
    assert_invalid(write_to_bytes(&[bad_d32_hi]).unwrap_err(), "d32 +10^5");

    let mut bad_d32_lo = base.clone();
    bad_d32_lo.d32 = -max5 - 1;
    assert_invalid(write_to_bytes(&[bad_d32_lo]).unwrap_err(), "d32 -10^5");

    let mut bad_d64 = base.clone();
    bad_d64.d64 = Some(max10 + 1);
    assert_invalid(write_to_bytes(&[bad_d64]).unwrap_err(), "d64 +10^10");

    let mut bad_d64_min = base.clone();
    bad_d64_min.d64 = Some(i64::MIN);
    assert_invalid(write_to_bytes(&[bad_d64_min]).unwrap_err(), "d64 i64::MIN");

    let mut bad_d128_narrow = base.clone();
    bad_d128_narrow.d128_narrow = max19 + 1;
    assert_invalid(
        write_to_bytes(&[bad_d128_narrow]).unwrap_err(),
        "d128_narrow +10^19",
    );

    let mut bad_list = base.clone();
    bad_list.list_i128 = vec![0, i128::MIN];
    assert_invalid(write_to_bytes(&[bad_list]).unwrap_err(), "list i128::MIN");

    let mut bad_map = base.clone();
    bad_map.map_i128.insert("bad".to_string(), max38 + 1);
    assert_invalid(write_to_bytes(&[bad_map]).unwrap_err(), "map +10^38");

    let mut bad_transparent = base.clone();
    bad_transparent.money = TransparentMoney(i128::MAX);
    assert_invalid(
        write_to_bytes(&[bad_transparent]).unwrap_err(),
        "transparent i128::MAX",
    );

    let mut bad_nested_small = base.clone();
    bad_nested_small.nested = Some(NestedDecimalChild {
        small: -max5 - 1,
        wide: 0,
    });
    assert_invalid(
        write_to_bytes(&[bad_nested_small]).unwrap_err(),
        "nested decimal(5, 2)",
    );

    let mut bad_nested_wide = base;
    bad_nested_wide.nested = Some(NestedDecimalChild {
        small: 0,
        wide: i128::MIN,
    });
    assert_invalid(
        write_to_bytes(&[bad_nested_wide]).unwrap_err(),
        "nested wide i128::MIN",
    );

    Ok(())
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct Float16Inner {
    #[parquet(float16)]
    score: Option<u16>,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct Float16Row {
    id: i32,
    #[parquet(float16, field_id = 11, bloom)]
    val: u16,
    #[parquet(float16)]
    opt: Option<u16>,
    inner: Float16Inner,
}

#[test]
fn float16_cols_filters_and_pruning_match_ieee754_semantics() -> Result<()> {
    use par1::row::{F16, RowReader, RowWriter, write_options};

    // Row groups split every 3 rows so row-group statistics, page indexes,
    // and Bloom filters all exercise Float16 pruning.
    let rows = vec![
        Float16Row {
            id: 0,
            val: 0xfc00, // -inf
            opt: Some(0xfc00),
            inner: Float16Inner {
                score: Some(0xc000),
            }, // -2.0
        },
        Float16Row {
            id: 1,
            val: 0xc000,       // -2.0
            opt: Some(0xbc00), // -1.0
            inner: Float16Inner {
                score: Some(0x8000),
            }, // -0.0
        },
        Float16Row {
            id: 2,
            val: 0xbc00, // -1.0
            opt: None,
            inner: Float16Inner { score: None },
        },
        Float16Row {
            id: 3,
            val: 0x8000,       // -0.0
            opt: Some(0x0000), // +0.0
            inner: Float16Inner {
                score: Some(0x0000),
            }, // +0.0
        },
        Float16Row {
            id: 4,
            val: 0x0000,       // +0.0
            opt: Some(0x3c00), // 1.0
            inner: Float16Inner {
                score: Some(0x3c00),
            }, // 1.0
        },
        Float16Row {
            id: 5,
            val: 0x3c00,       // 1.0
            opt: Some(0x4000), // 2.0
            inner: Float16Inner {
                score: Some(0x4000),
            }, // 2.0
        },
        Float16Row {
            id: 6,
            val: 0x4000,       // 2.0
            opt: Some(0x7c00), // +inf
            inner: Float16Inner {
                score: Some(0x7c00),
            }, // +inf
        },
        Float16Row {
            id: 7,
            val: 0x7c00,       // +inf
            opt: Some(0x7e00), // NaN
            inner: Float16Inner {
                score: Some(0x7e00),
            }, // NaN
        },
        Float16Row {
            id: 8,
            val: 0x7e00, // NaN
            opt: None,
            inner: Float16Inner { score: None },
        },
    ];

    let opts = write_options::<Float16Row>()
        .with_max_row_group_rows(Some(3))
        .with_data_page_rows(2)
        .with_bloom_filter_for_dictionary(true);
    let mut writer = RowWriter::<Float16Row, _>::try_new_with(Vec::new(), opts)?;
    writer.write_slice(&rows)?;
    let (meta, buf) = writer.finish_into_inner()?;
    assert_eq!(meta.row_groups().len(), 3);
    let bytes = Bytes::from(buf);

    let read_ids = |filter: par1::ScanFilter| -> Result<Vec<i32>> {
        let reader = RowReader::<Float16Row, _>::open_with(
            bytes.clone(),
            ScanOptions::new().with_filter(filter),
        )?;
        reader.map(|r| Ok(r?.id)).collect::<Result<Vec<_>>>()
    };

    let c = Float16Row::cols();
    assert_eq!(c.val.field_id(), Some(11));
    assert_eq!(c.opt.path(), Some(&["opt".to_string()][..]));
    assert_eq!(
        c.inner.score.path(),
        Some(&["inner".to_string(), "score".to_string()][..])
    );

    // Unfiltered baseline.
    let all: Vec<Float16Row> = read_from_bytes(bytes.clone())?;
    assert_eq!(all, rows);

    // eq with u16 raw bits, F16, &F16, f32, f64, and unsuffixed literals.
    let one_f16 = F16::from_bits(0x3c00);
    let one_f16_ref: &F16 = &one_f16;
    assert_eq!(read_ids(c.val.eq(0x3c00u16).into())?, vec![5]);
    assert_eq!(read_ids(c.val.eq(0x3c00).into())?, vec![5]);
    assert_eq!(read_ids(c.val.eq(one_f16).into())?, vec![5]);
    assert_eq!(read_ids(c.val.eq(one_f16_ref).into())?, vec![5]);
    assert_eq!(read_ids(c.val.eq(1.0_f32).into())?, vec![5]);
    assert_eq!(read_ids(c.val.eq(1.0_f64).into())?, vec![5]);
    assert_eq!(read_ids(c.val.eq(1.0).into())?, vec![5]);

    // -0.0 == +0.0 under SQL IEEE-754 float semantics.
    assert_eq!(read_ids(c.val.eq(0x0000u16).into())?, vec![3, 4]);
    assert_eq!(read_ids(c.val.eq(F16::NEG_ZERO).into())?, vec![3, 4]);
    assert_eq!(read_ids(c.val.eq(-0.0_f64).into())?, vec![3, 4]);

    // NaN never matches eq or range; ne matches everything except NaN? (In SQL
    // IEEE-754 float semantics: NaN != x is true for non-NaN, and NaN != NaN is true.)
    assert_eq!(read_ids(c.val.eq(0x7e00u16).into())?, Vec::<i32>::new());
    assert_eq!(read_ids(c.val.eq(f64::NAN).into())?, Vec::<i32>::new());
    assert_eq!(
        read_ids(c.val.ne(0x3c00u16).into())?,
        vec![0, 1, 2, 3, 4, 6, 7, 8]
    );
    assert_eq!(
        read_ids(c.val.ne(0x7e00u16).into())?,
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8]
    );

    // Ordering (verifies negative half-floats sort below +0.0, unlike unsigned u16!).
    assert_eq!(read_ids(c.val.lt(0x0000u16).into())?, vec![0, 1, 2]);
    assert_eq!(read_ids(c.val.le(0xbc00u16).into())?, vec![0, 1, 2]);
    assert_eq!(read_ids(c.val.gt(0x0000u16).into())?, vec![5, 6, 7]);
    assert_eq!(
        read_ids(c.val.ge(F16::from_bits(0x3c00)).into())?,
        vec![5, 6, 7]
    );
    assert_eq!(read_ids(c.val.gt(1.5_f32).into())?, vec![6, 7]);
    assert_eq!(
        read_ids(c.val.between(0xbc00u16, 0x3c00u16).into())?,
        vec![2, 3, 4, 5]
    );
    assert_eq!(
        read_ids(c.val.in_range(-1.0_f64..2.0_f64).into())?,
        vec![2, 3, 4, 5]
    );

    // is_in / not_in.
    assert_eq!(
        read_ids(c.val.is_in([0xbc00u16, 0x4000u16]).into())?,
        vec![2, 6]
    );
    assert_eq!(
        read_ids(c.val.is_in([F16::NEG_INFINITY, F16::INFINITY]).into())?,
        vec![0, 7]
    );
    assert_eq!(
        read_ids(c.val.not_in([0x0000u16, 0x3c00u16, 0x4000u16]).into())?,
        vec![0, 1, 2, 7, 8]
    );

    // Optional Float16 column: NULL exclusion, or_null, is_null, is_not_null.
    assert_eq!(read_ids(c.opt.is_null().into())?, vec![2, 8]);
    assert_eq!(
        read_ids(c.opt.is_not_null().into())?,
        vec![0, 1, 3, 4, 5, 6, 7]
    );
    assert_eq!(read_ids(c.opt.ge(1.0_f64).into())?, vec![4, 5, 6]);
    assert_eq!(
        read_ids(c.opt.ge(1.0_f64).or_null().into())?,
        vec![2, 4, 5, 6, 8]
    );

    // Nested struct Float16 column.
    assert_eq!(read_ids(c.inner.score.eq(0x0000u16).into())?, vec![1, 3]);
    assert_eq!(read_ids(c.inner.score.gt(1.0_f32).into())?, vec![5, 6]);
    assert_eq!(read_ids(c.inner.score.is_null().into())?, vec![2, 8]);

    // Confirm row-group pruning actually skips non-matching row groups.
    let file = ParquetFile::open(&bytes, OpenOptions::default())?;
    let mut reader = file
        .scan(ScanOptions::new().with_filter(c.val.eq(0x4000u16)))?
        .into_reader(bytes);
    let mut total_rows = 0usize;
    for batch in &mut reader {
        total_rows += batch?.num_rows();
    }
    assert_eq!(total_rows, 1);
    assert!(reader.metrics().row_groups_pruned >= 2);

    Ok(())
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct ScaledAndZeroDecimals {
    #[parquet(decimal(9, 2))]
    dec9_s2: i32,
    #[parquet(decimal(9, 2))]
    opt_dec9_s2: Option<i32>,
    #[parquet(decimal(18, 4))]
    dec18_s4: i64,
    #[parquet(decimal(30, 6))]
    dec30_s6: i128,
    #[parquet(decimal(9, 0))]
    dec9_s0: i32,
    #[parquet(decimal(18, 0))]
    dec18_s0: i64,
    dec38_s0: i128,
}

#[derive(Debug, ParquetRead)]
struct UnannotatedI32Scaled {
    #[expect(dead_code, reason = "read fails on scaled decimal")]
    dec9_s2: i32,
}

#[derive(Debug, ParquetRead)]
struct UnannotatedOptI32Scaled {
    #[expect(dead_code, reason = "read fails on scaled decimal")]
    opt_dec9_s2: Option<i32>,
}

#[derive(Debug, ParquetRead)]
struct UnannotatedI64Scaled {
    #[expect(dead_code, reason = "read fails on scaled decimal")]
    dec18_s4: i64,
}

#[derive(Debug, ParquetRead)]
struct UnannotatedI128Scaled {
    #[expect(dead_code, reason = "read fails on scaled decimal")]
    dec30_s6: i128,
}

#[derive(Debug, PartialEq, ParquetRead)]
struct UnannotatedZeroDecimals {
    dec9_s0: i32,
    dec18_s0: i64,
    dec38_s0: i128,
}

#[derive(Debug, ParquetRead)]
struct WrongScaleAnnotated {
    #[expect(dead_code, reason = "read fails on mismatched scale")]
    #[parquet(decimal(9, 3))]
    dec9_s2: i32,
}

#[test]
fn unannotated_integers_reject_scaled_decimals_while_annotated_fields_succeed() -> par1::Result<()>
{
    let rows = vec![
        ScaledAndZeroDecimals {
            dec9_s2: 1234,
            opt_dec9_s2: Some(-9876),
            dec18_s4: 123_4567,
            dec30_s6: -987_654_321,
            dec9_s0: 42,
            dec18_s0: -100,
            dec38_s0: 10_i128.pow(37),
        },
        ScaledAndZeroDecimals {
            dec9_s2: -50,
            opt_dec9_s2: None,
            dec18_s4: 0,
            dec30_s6: 1,
            dec9_s0: -7,
            dec18_s0: 99,
            dec38_s0: -10_i128.pow(37),
        },
    ];
    let bytes = write_to_bytes(&rows)?;

    // Explicit #[parquet(decimal(p, s))] roundtrips cleanly.
    let roundtrip: Vec<ScaledAndZeroDecimals> = read_from_bytes(bytes.clone())?;
    assert_eq!(roundtrip, rows);

    // Unannotated integers still read scale-0 decimals cleanly.
    let zero_only: Vec<UnannotatedZeroDecimals> = read_from_bytes(bytes.clone())?;
    assert_eq!(
        zero_only,
        vec![
            UnannotatedZeroDecimals {
                dec9_s0: 42,
                dec18_s0: -100,
                dec38_s0: 10_i128.pow(37),
            },
            UnannotatedZeroDecimals {
                dec9_s0: -7,
                dec18_s0: 99,
                dec38_s0: -10_i128.pow(37),
            },
        ]
    );

    // Unannotated integers must reject scaled decimals rather than silently dropping scale.
    fn assert_invalid<T: std::fmt::Debug>(res: par1::Result<Vec<T>>, label: &str) {
        let err = res.unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: expected InvalidInput, got {err:?}"
        );
    }
    assert_invalid(
        read_from_bytes::<UnannotatedI32Scaled>(bytes.clone()),
        "unannotated i32 on decimal(9, 2)",
    );
    assert_invalid(
        read_from_bytes::<UnannotatedOptI32Scaled>(bytes.clone()),
        "unannotated Option<i32> on decimal(9, 2)",
    );
    assert_invalid(
        read_from_bytes::<UnannotatedI64Scaled>(bytes.clone()),
        "unannotated i64 on decimal(18, 4)",
    );
    assert_invalid(
        read_from_bytes::<UnannotatedI128Scaled>(bytes.clone()),
        "unannotated i128 on decimal(30, 6)",
    );
    assert_invalid(
        read_from_bytes::<WrongScaleAnnotated>(bytes),
        "annotated decimal(9, 3) on decimal(9, 2)",
    );

    Ok(())
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct RollbackListRow {
    xs: Vec<i128>,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct RollbackMapKeyRow {
    m: BTreeMap<i128, i32>,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct RollbackMapValRow {
    m: BTreeMap<i32, i128>,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct RollbackOrderRow {
    id: i32,
    tag: String,
    amount: i128,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
enum RollbackTier {
    Free,
    Pro,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
#[parquet(transparent)]
struct RollbackPrice(i128);

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct RollbackItem {
    sku: String,
    qty: i32,
    unit_price: RollbackPrice,
}

#[derive(Debug, Clone, PartialEq, ParquetRow)]
struct RollbackDeepRow {
    id: i64,
    active: bool,
    label: Option<String>,
    tier: Option<RollbackTier>,
    matrix: Vec<Vec<i128>>,
    items: Vec<RollbackItem>,
    by_key: HashMap<String, Vec<i128>>,
    opt_list: Option<Vec<i128>>,
    opt_item: Option<RollbackItem>,
    total: i128,
}

#[derive(Debug, Clone, PartialEq, ParquetWrite)]
struct RollbackBorrowedWrite<'a> {
    label: &'a str,
    nums: &'a [i128],
    note: Option<&'a str>,
}

#[derive(Debug, Clone, PartialEq, ParquetRead)]
struct RollbackBorrowedRead {
    label: String,
    nums: Vec<i128>,
    note: Option<String>,
}

#[test]
fn partial_push_errors_roll_back_cleanly_across_lists_maps_structs_and_writers() -> Result<()> {
    use par1::format::errors::ParquetErrorKind;

    let assert_invalid = |err: par1::ParquetError, label: &str| {
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: expected InvalidInput, got {err:?}"
        );
    };

    // 1. List mid-element error: rejected prefix elements must not leak into the next row.
    {
        let mut w = RowWriter::<RollbackListRow, _>::try_new(Vec::new())?;
        w.write(&RollbackListRow { xs: vec![1] })?;
        assert_invalid(
            w.write(&RollbackListRow {
                xs: vec![999, i128::MAX],
            })
            .unwrap_err(),
            "ListRow mid-element error",
        );
        w.write(&RollbackListRow { xs: vec![2] })?;
        let (_, buf) = w.finish_into_inner()?;
        let got: Vec<RollbackListRow> = read_from_bytes(Bytes::from(buf))?;
        assert_eq!(
            got,
            vec![
                RollbackListRow { xs: vec![1] },
                RollbackListRow { xs: vec![2] },
            ]
        );
    }

    // 2. Map mid-key error: earlier entries must not leak into the next row.
    {
        let mut w = RowWriter::<RollbackMapKeyRow, _>::try_new(Vec::new())?;
        w.write(&RollbackMapKeyRow {
            m: BTreeMap::from([(1, 10)]),
        })?;
        assert_invalid(
            w.write(&RollbackMapKeyRow {
                m: BTreeMap::from([(2, 20), (i128::MAX, 99)]),
            })
            .unwrap_err(),
            "MapKeyRow mid-key error",
        );
        w.write(&RollbackMapKeyRow {
            m: BTreeMap::from([(3, 30)]),
        })?;
        let (_, buf) = w.finish_into_inner()?;
        let got: Vec<RollbackMapKeyRow> = read_from_bytes(Bytes::from(buf))?;
        assert_eq!(
            got,
            vec![
                RollbackMapKeyRow {
                    m: BTreeMap::from([(1, 10)]),
                },
                RollbackMapKeyRow {
                    m: BTreeMap::from([(3, 30)]),
                },
            ]
        );
    }

    // 3. Map mid-value error: keys and values stay synchronized without poisoning finish.
    {
        let mut w = RowWriter::<RollbackMapValRow, _>::try_new(Vec::new())?;
        w.write(&RollbackMapValRow {
            m: BTreeMap::from([(1, 10)]),
        })?;
        assert_invalid(
            w.write(&RollbackMapValRow {
                m: BTreeMap::from([(2, 20), (3, i128::MAX)]),
            })
            .unwrap_err(),
            "MapValRow mid-value error",
        );
        w.write(&RollbackMapValRow {
            m: BTreeMap::from([(4, 40)]),
        })?;
        let (_, buf) = w.finish_into_inner()?;
        let got: Vec<RollbackMapValRow> = read_from_bytes(Bytes::from(buf))?;
        assert_eq!(
            got,
            vec![
                RollbackMapValRow {
                    m: BTreeMap::from([(1, 10)]),
                },
                RollbackMapValRow {
                    m: BTreeMap::from([(4, 40)]),
                },
            ]
        );
    }

    // 4. Multi-field struct rollback across write, write_slice (single & multi-chunk), write_iter.
    {
        let mut w = RowWriter::<RollbackOrderRow, _>::try_new(Vec::new())?.with_batch_size(3)?;
        let r0 = RollbackOrderRow {
            id: 1,
            tag: "a".into(),
            amount: 10,
        };
        let bad = RollbackOrderRow {
            id: 99,
            tag: "bad".into(),
            amount: i128::MAX,
        };
        let r1 = RollbackOrderRow {
            id: 2,
            tag: "b".into(),
            amount: 20,
        };
        let r2 = RollbackOrderRow {
            id: 3,
            tag: "c".into(),
            amount: 30,
        };
        let r3 = RollbackOrderRow {
            id: 4,
            tag: "d".into(),
            amount: 40,
        };
        let r4 = RollbackOrderRow {
            id: 5,
            tag: "e".into(),
            amount: 50,
        };

        w.write(&r0)?;
        assert_eq!(w.pending_rows(), 1);
        assert_invalid(w.write(&bad).unwrap_err(), "OrderRow write mid-field error");
        assert_eq!(w.pending_rows(), 1);

        // Single-chunk write_slice failure rolls back the entire slice, preserving staged r0.
        assert_invalid(
            w.write_slice(&[r1.clone(), bad.clone()]).unwrap_err(),
            "OrderRow single-chunk write_slice error",
        );
        assert_eq!(w.pending_rows(), 1);

        // Multi-chunk write_slice: first chunk [r1, r2] fills batch_size=3 and flushes [r0, r1, r2];
        // second chunk [r3, bad] rolls back cleanly to 0 pending rows.
        assert_invalid(
            w.write_slice(&[r1.clone(), r2.clone(), r3.clone(), bad.clone()])
                .unwrap_err(),
            "OrderRow multi-chunk write_slice error",
        );
        assert_eq!(w.pending_rows(), 0);

        // write_iter commits items before the failing item and rolls back the failing item.
        assert_invalid(
            w.write_iter([r3.clone(), bad, r4.clone()]).unwrap_err(),
            "OrderRow write_iter error",
        );
        assert_eq!(w.pending_rows(), 1);

        w.write(&r4)?;
        let (_, buf) = w.finish_into_inner()?;
        let got: Vec<RollbackOrderRow> = read_from_bytes(Bytes::from(buf))?;
        assert_eq!(got, vec![r0, r1, r2, r3, r4]);
    }

    // 5. AsyncRowWriter rollback across write, write_slice, and write_iter.
    {
        let mut aw =
            AsyncRowWriter::<RollbackOrderRow, _>::try_new(Vec::new())?.with_batch_size(2)?;
        let r0 = RollbackOrderRow {
            id: 10,
            tag: "x".into(),
            amount: 100,
        };
        let r1 = RollbackOrderRow {
            id: 11,
            tag: "y".into(),
            amount: 200,
        };
        let r2 = RollbackOrderRow {
            id: 12,
            tag: "z".into(),
            amount: 300,
        };
        let bad = RollbackOrderRow {
            id: 99,
            tag: "bad".into(),
            amount: i128::MIN,
        };

        block_ready(aw.write(&r0))?;
        assert_invalid(
            block_ready(aw.write(&bad)).unwrap_err(),
            "AsyncRowWriter write error",
        );
        assert_eq!(aw.pending_rows(), 1);

        // First chunk [r1] completes batch_size=2 and flushes [r0, r1];
        // second chunk [r2, bad] rolls back cleanly.
        assert_invalid(
            block_ready(aw.write_slice(&[r1.clone(), r2.clone(), bad.clone()])).unwrap_err(),
            "AsyncRowWriter write_slice error",
        );
        assert_eq!(aw.pending_rows(), 0);

        assert_invalid(
            block_ready(aw.write_iter([r2.clone(), bad])).unwrap_err(),
            "AsyncRowWriter write_iter error",
        );
        assert_eq!(aw.pending_rows(), 1);

        let (_, buf) = block_ready(aw.finish_into_inner())?;
        let got: Vec<RollbackOrderRow> = read_from_bytes(Bytes::from(buf))?;
        assert_eq!(got, vec![r0, r1, r2]);
    }

    // 6. Deeply nested struct/list/map/option/transparent/enum rollback crossing byte boundaries.
    {
        let make_good = |i: i64| RollbackDeepRow {
            id: i,
            active: i % 2 == 0,
            label: if i % 3 == 0 {
                None
            } else {
                Some(format!("row-{i}"))
            },
            tier: if i % 4 == 0 {
                None
            } else if i % 2 == 0 {
                Some(RollbackTier::Pro)
            } else {
                Some(RollbackTier::Free)
            },
            matrix: vec![vec![i128::from(i), i128::from(i + 1)]],
            items: vec![RollbackItem {
                sku: format!("sku-{i}"),
                qty: i as i32,
                unit_price: RollbackPrice(i128::from(i * 10)),
            }],
            by_key: HashMap::from([(format!("k{i}"), vec![i128::from(i)])]),
            opt_list: if i % 5 == 0 {
                None
            } else {
                Some(vec![i128::from(i)])
            },
            opt_item: if i % 2 == 0 {
                Some(RollbackItem {
                    sku: format!("opt-{i}"),
                    qty: 1,
                    unit_price: RollbackPrice(i128::from(i)),
                })
            } else {
                None
            },
            total: i128::from(i * 100),
        };

        let mut expected = Vec::new();
        let mut w = RowWriter::<RollbackDeepRow, _>::try_new(Vec::new())?;

        // Push 10 rows (crossing the 8-bit validity byte boundary) with alternating nulls.
        for i in 0..10 {
            let row = make_good(i);
            w.write(&row)?;
            expected.push(row);
        }

        // Fail in nested matrix (Vec<Vec<i128>>).
        let mut bad_matrix = make_good(100);
        bad_matrix.matrix = vec![vec![1, 2], vec![3, i128::MAX]];
        assert_invalid(w.write(&bad_matrix).unwrap_err(), "deep bad matrix");

        // Fail in nested struct list (Vec<RollbackItem> via transparent RollbackPrice).
        let mut bad_items = make_good(101);
        bad_items.items.push(RollbackItem {
            sku: "bad".into(),
            qty: 1,
            unit_price: RollbackPrice(i128::MIN),
        });
        assert_invalid(w.write(&bad_items).unwrap_err(), "deep bad items");

        // Fail in nested HashMap<String, Vec<i128>>.
        let mut bad_map = make_good(102);
        bad_map.by_key.insert("bad".into(), vec![7, i128::MAX]);
        assert_invalid(w.write(&bad_map).unwrap_err(), "deep bad map");

        // Fail in Option<Vec<i128>>.
        let mut bad_opt_list = make_good(103);
        bad_opt_list.opt_list = Some(vec![8, i128::MAX]);
        assert_invalid(w.write(&bad_opt_list).unwrap_err(), "deep bad opt_list");

        // Fail in Option<RollbackItem>.
        let mut bad_opt_item = make_good(104);
        bad_opt_item.opt_item = Some(RollbackItem {
            sku: "bad-opt".into(),
            qty: 2,
            unit_price: RollbackPrice(i128::MAX),
        });
        assert_invalid(w.write(&bad_opt_item).unwrap_err(), "deep bad opt_item");

        // Fail in write_slice after valid rows with None fields, rolling back validity bits too.
        let mut bad_tail = make_good(105);
        bad_tail.total = i128::MAX;
        assert_invalid(
            w.write_slice(&[make_good(12), make_good(15), bad_tail])
                .unwrap_err(),
            "deep write_slice bad tail",
        );

        assert_eq!(w.pending_rows(), 10);

        // Append more valid rows with mixed Some/None and verify exact roundtrip.
        for i in 10..18 {
            let row = make_good(i);
            w.write(&row)?;
            expected.push(row);
        }

        let (_, buf) = w.finish_into_inner()?;
        let got: Vec<RollbackDeepRow> = read_from_bytes(Bytes::from(buf))?;
        assert_eq!(got, expected);
    }

    // 7. Borrowed struct with lifetimes rolls back cleanly on write and write_slice.
    {
        let mut w = RowWriter::<RollbackBorrowedWrite<'_>, _>::try_new(Vec::new())?;
        let good0 = RollbackBorrowedWrite {
            label: "first",
            nums: &[1, 2],
            note: Some("ok"),
        };
        let bad = RollbackBorrowedWrite {
            label: "bad",
            nums: &[9, i128::MAX],
            note: None,
        };
        let good1 = RollbackBorrowedWrite {
            label: "second",
            nums: &[3],
            note: None,
        };

        w.write(&good0)?;
        assert_invalid(w.write(&bad).unwrap_err(), "borrowed write error");
        assert_invalid(
            w.write_slice(&[good1.clone(), bad]).unwrap_err(),
            "borrowed write_slice error",
        );
        w.write(&good1)?;

        let (_, buf) = w.finish_into_inner()?;
        let got: Vec<RollbackBorrowedRead> = read_from_bytes(Bytes::from(buf))?;
        assert_eq!(
            got,
            vec![
                RollbackBorrowedRead {
                    label: "first".into(),
                    nums: vec![1, 2],
                    note: Some("ok".into()),
                },
                RollbackBorrowedRead {
                    label: "second".into(),
                    nums: vec![3],
                    note: None,
                },
            ]
        );
    }

    Ok(())
}

#[test]
fn nested_mixed_field_id_projection_and_pruning_across_depths() -> Result<()> {
    use par1::row::{AsyncRowReader, RowReader, resolve_columns};

    // --- 1. Parent field_id + rename with mixed children (field_id + plain name) + pruning ---
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct InnerV1 {
        #[parquet(field_id = 11)]
        a: i32,
        b: i32,
        unused: String,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct OuterV1 {
        #[parquet(field_id = 10)]
        old_meta: InnerV1,
        top_unused: i64,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct InnerV2Default {
        #[parquet(field_id = 11)]
        a: i32,
        #[parquet(default)]
        b: i32,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct OuterV2Default {
        #[parquet(field_id = 10)]
        new_meta: InnerV2Default,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct InnerV2Req {
        #[parquet(field_id = 11)]
        a: i32,
        b: i32,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct OuterV2Req {
        #[parquet(field_id = 10)]
        new_meta: InnerV2Req,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct InnerV2NameOnly {
        b: i32,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct OuterV2NameOnly {
        #[parquet(field_id = 10)]
        new_meta: InnerV2NameOnly,
    }

    let bytes = write_to_bytes(&[
        OuterV1 {
            old_meta: InnerV1 {
                a: 1,
                b: 42,
                unused: "pruned".into(),
            },
            top_unused: 999,
        },
        OuterV1 {
            old_meta: InnerV1 {
                a: 2,
                b: 84,
                unused: "also-pruned".into(),
            },
            top_unused: 1000,
        },
    ])?;

    let file = ParquetFile::open(&bytes, OpenOptions::default())?;
    assert_eq!(
        resolve_columns::<OuterV2Default>(&file)?,
        par1::reader::Columns::Leaves(vec![0, 1])
    );
    assert_eq!(
        resolve_columns::<OuterV2Req>(&file)?,
        par1::reader::Columns::Leaves(vec![0, 1])
    );
    // Parent field_id with name-only child must still prune unread siblings (`a` and `unused`).
    assert_eq!(
        resolve_columns::<OuterV2NameOnly>(&file)?,
        par1::reader::Columns::Leaves(vec![1])
    );

    let reader_def = RowReader::<OuterV2Default, _>::open(bytes.clone())?;
    assert_eq!(reader_def.schema().fields().len(), 1);
    let IrType::Struct(meta_fields) = reader_def.schema().field(0).unwrap().data_type() else {
        panic!("expected struct");
    };
    assert_eq!(meta_fields.len(), 2);
    assert_eq!(meta_fields[0].name(), "a");
    assert_eq!(meta_fields[1].name(), "b");

    let got_def: Vec<OuterV2Default> = reader_def.collect::<Result<_>>()?;
    assert_eq!(
        got_def,
        vec![
            OuterV2Default {
                new_meta: InnerV2Default { a: 1, b: 42 },
            },
            OuterV2Default {
                new_meta: InnerV2Default { a: 2, b: 84 },
            },
        ]
    );

    let got_req: Vec<OuterV2Req> = read_from_bytes(bytes.clone())?;
    assert_eq!(
        got_req,
        vec![
            OuterV2Req {
                new_meta: InnerV2Req { a: 1, b: 42 },
            },
            OuterV2Req {
                new_meta: InnerV2Req { a: 2, b: 84 },
            },
        ]
    );

    let got_name_only: Vec<OuterV2NameOnly> = read_from_bytes(bytes.clone())?;
    assert_eq!(
        got_name_only,
        vec![
            OuterV2NameOnly {
                new_meta: InnerV2NameOnly { b: 42 },
            },
            OuterV2NameOnly {
                new_meta: InnerV2NameOnly { b: 84 },
            },
        ]
    );

    // AsyncRowReader resolves the exact same projection and values.
    let mut async_req = block_ready(AsyncRowReader::<OuterV2Req, _>::open(MemAsyncSource(
        bytes.clone(),
    )))?;
    let mut async_rows = Vec::new();
    while let Some(row) = block_ready(async_req.next())? {
        async_rows.push(row);
    }
    assert_eq!(async_rows, got_req);

    // --- 2. 3-level nesting with mixed field_ids and plain names at every depth ---
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct LeafAV1 {
        #[parquet(field_id = 301)]
        old_a: i32,
        b: i32,
        drop_a: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct LeafBV1 {
        #[parquet(field_id = 302)]
        old_c: i32,
        d: i32,
        drop_b: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct DropMid {
        z: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct MidV1 {
        #[parquet(field_id = 200)]
        old_mid: LeafAV1,
        plain_mid: LeafBV1,
        drop_mid: DropMid,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct DeepV1 {
        #[parquet(field_id = 100)]
        old_outer: MidV1,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct LeafAV2 {
        #[parquet(field_id = 301)]
        new_a: i32,
        b: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct LeafBV2 {
        #[parquet(field_id = 302)]
        new_c: i32,
        d: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct MidV2 {
        #[parquet(field_id = 200)]
        new_mid: LeafAV2,
        plain_mid: LeafBV2,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct DeepV2 {
        #[parquet(field_id = 100)]
        new_outer: MidV2,
    }

    let deep_bytes = write_to_bytes(&[DeepV1 {
        old_outer: MidV1 {
            old_mid: LeafAV1 {
                old_a: 10,
                b: 20,
                drop_a: 99,
            },
            plain_mid: LeafBV1 {
                old_c: 30,
                d: 40,
                drop_b: 98,
            },
            drop_mid: DropMid { z: 97 },
        },
    }])?;
    let deep_file = ParquetFile::open(&deep_bytes, OpenOptions::default())?;
    // Leaves in DeepV1: 0=old_a, 1=b, 2=drop_a, 3=old_c, 4=d, 5=drop_b, 6=drop_mid.z
    assert_eq!(
        resolve_columns::<DeepV2>(&deep_file)?,
        par1::reader::Columns::Leaves(vec![0, 1, 3, 4])
    );
    let deep_got: Vec<DeepV2> = read_from_bytes(deep_bytes.clone())?;
    assert_eq!(
        deep_got,
        vec![DeepV2 {
            new_outer: MidV2 {
                new_mid: LeafAV2 { new_a: 10, b: 20 },
                plain_mid: LeafBV2 { new_c: 30, d: 40 },
            },
        }]
    );
    let mut async_deep = block_ready(AsyncRowReader::<DeepV2, _>::open(MemAsyncSource(
        deep_bytes,
    )))?;
    assert_eq!(block_ready(async_deep.next())?, Some(deep_got[0].clone()));
    assert_eq!(block_ready(async_deep.next())?, None);

    // --- 3. Option<Inner>, #[parquet(transparent)], Vec<Inner>, BTreeMap & HashMap inside renamed parents ---
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    #[parquet(transparent)]
    struct WrapInnerV1(InnerV1);

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    #[parquet(transparent)]
    struct WrapInnerV2(InnerV2Req);

    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct ElemV1 {
        #[parquet(field_id = 51)]
        old_k: i32,
        v: String,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ElemV2 {
        #[parquet(field_id = 51)]
        new_k: i32,
        v: String,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct ContainerV1 {
        items: Vec<ElemV1>,
        by_tree: BTreeMap<String, ElemV1>,
        by_hash: HashMap<String, ElemV1>,
        drop_sibling: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ContainerV2 {
        items: Vec<ElemV2>,
        by_tree: BTreeMap<String, ElemV2>,
        by_hash: HashMap<String, ElemV2>,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct ComboV1 {
        #[parquet(field_id = 10)]
        old_opt: Option<InnerV1>,
        #[parquet(field_id = 20)]
        old_wrap: WrapInnerV1,
        #[parquet(field_id = 30)]
        old_container: ContainerV1,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ComboV2 {
        #[parquet(field_id = 10)]
        new_opt: Option<InnerV2Req>,
        #[parquet(field_id = 20)]
        new_wrap: WrapInnerV2,
        #[parquet(field_id = 30)]
        new_container: ContainerV2,
    }

    let combo_bytes = write_to_bytes(&[
        ComboV1 {
            old_opt: Some(InnerV1 {
                a: 1,
                b: 2,
                unused: "u1".into(),
            }),
            old_wrap: WrapInnerV1(InnerV1 {
                a: 3,
                b: 4,
                unused: "u2".into(),
            }),
            old_container: ContainerV1 {
                items: vec![ElemV1 {
                    old_k: 5,
                    v: "five".into(),
                }],
                by_tree: BTreeMap::from([(
                    "t".into(),
                    ElemV1 {
                        old_k: 6,
                        v: "six".into(),
                    },
                )]),
                by_hash: HashMap::from([(
                    "h".into(),
                    ElemV1 {
                        old_k: 7,
                        v: "seven".into(),
                    },
                )]),
                drop_sibling: 999,
            },
        },
        ComboV1 {
            old_opt: None,
            old_wrap: WrapInnerV1(InnerV1 {
                a: 8,
                b: 9,
                unused: "u3".into(),
            }),
            old_container: ContainerV1 {
                items: vec![],
                by_tree: BTreeMap::new(),
                by_hash: HashMap::new(),
                drop_sibling: 1000,
            },
        },
    ])?;

    let combo_file = ParquetFile::open(&combo_bytes, OpenOptions::default())?;
    let par1::reader::Columns::Leaves(combo_leaves) = resolve_columns::<ComboV2>(&combo_file)?
    else {
        panic!("expected leaves projection");
    };
    // Total leaves in ComboV1 = 3 (opt) + 3 (wrap) + 2 (items) + 3 (by_tree) + 3 (by_hash) + 1 (drop) = 15.
    // Unused leaves pruned: opt.unused (2), wrap.unused (5), container.drop_sibling (14) -> 12 leaves left.
    assert_eq!(combo_leaves.len(), 12);
    assert!(!combo_leaves.contains(&2));
    assert!(!combo_leaves.contains(&5));
    assert!(!combo_leaves.contains(&14));

    let combo_got: Vec<ComboV2> = read_from_bytes(combo_bytes)?;
    assert_eq!(
        combo_got,
        vec![
            ComboV2 {
                new_opt: Some(InnerV2Req { a: 1, b: 2 }),
                new_wrap: WrapInnerV2(InnerV2Req { a: 3, b: 4 }),
                new_container: ContainerV2 {
                    items: vec![ElemV2 {
                        new_k: 5,
                        v: "five".into(),
                    }],
                    by_tree: BTreeMap::from([(
                        "t".into(),
                        ElemV2 {
                            new_k: 6,
                            v: "six".into(),
                        },
                    )]),
                    by_hash: HashMap::from([(
                        "h".into(),
                        ElemV2 {
                            new_k: 7,
                            v: "seven".into(),
                        },
                    )]),
                },
            },
            ComboV2 {
                new_opt: None,
                new_wrap: WrapInnerV2(InnerV2Req { a: 8, b: 9 }),
                new_container: ContainerV2 {
                    items: vec![],
                    by_tree: BTreeMap::new(),
                    by_hash: HashMap::new(),
                },
            },
        ]
    );

    Ok(())
}

#[test]
fn nested_projection_defaults_type_mismatch_duplicate_ids_and_requested_schema() -> Result<()> {
    use par1::format::errors::ParquetErrorKind;
    use par1::ir::schema::{IrField, IrSchema};
    use par1::reader::SchemaOptions;
    use par1::row::{RowReader, resolve_columns};

    let assert_invalid = |err: par1::ParquetError, label: &str| {
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: expected InvalidInput, got {err:?}"
        );
    };

    // --- 1. Per-level default propagation matches bind_parts ---
    #[derive(Debug, Clone, PartialEq, Default, ParquetRow)]
    struct OnlyIdFile {
        id: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct PartialInnerFile {
        a: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct WithPartialMeta {
        id: i32,
        #[parquet(field_id = 10)]
        old_meta: PartialInnerFile,
    }

    #[derive(Debug, Clone, PartialEq, Default, ParquetRead)]
    struct ReqInner {
        a: i32,
        b: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ParentDefaultReqChild {
        id: i32,
        #[parquet(default, field_id = 10)]
        new_meta: ReqInner,
    }

    // Absent parent with #[parquet(default)] succeeds with Default::default().
    let no_meta_bytes = write_to_bytes(&[OnlyIdFile { id: 1 }])?;
    let got: Vec<ParentDefaultReqChild> = read_from_bytes(no_meta_bytes.clone())?;
    assert_eq!(
        got,
        vec![ParentDefaultReqChild {
            id: 1,
            new_meta: ReqInner { a: 0, b: 0 },
        }]
    );

    // Present parent missing a REQUIRED child fails immediately (even when parent has default).
    let partial_meta_bytes = write_to_bytes(&[WithPartialMeta {
        id: 1,
        old_meta: PartialInnerFile { a: 7 },
    }])?;
    assert_invalid(
        read_from_bytes::<ParentDefaultReqChild>(partial_meta_bytes).unwrap_err(),
        "present parent missing required child",
    );

    // Required parent with defaulted child must fail when parent is absent (even on 0-row file).
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct AllDefaultInner {
        #[parquet(default = 77)]
        new_col: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ReqParentDefaultChild {
        id: i32,
        #[parquet(field_id = 10)]
        new_meta: AllDefaultInner,
    }
    let empty_no_meta = write_to_bytes::<OnlyIdFile>(&[])?;
    assert_invalid(
        RowReader::<ReqParentDefaultChild, _>::open(empty_no_meta).unwrap_err(),
        "missing required parent on 0-row file",
    );
    assert_invalid(
        read_from_bytes::<ReqParentDefaultChild>(no_meta_bytes).unwrap_err(),
        "missing required parent on non-empty file",
    );

    // --- 2. Present struct whose declared children are ALL missing defaults ---
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct OptMetaFile {
        id: i32,
        #[parquet(field_id = 10)]
        old_meta: Option<PartialInnerFile>,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct OptMetaAllDefaultRead {
        id: i32,
        #[parquet(field_id = 10)]
        new_meta: Option<AllDefaultInner>,
    }
    fn custom_default_inner() -> AllDefaultInner {
        AllDefaultInner { new_col: 999 }
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct CustomDefaultParentRead {
        id: i32,
        #[parquet(default = custom_default_inner(), field_id = 10)]
        new_meta: AllDefaultInner,
    }

    let opt_meta_bytes = write_to_bytes(&[
        OptMetaFile {
            id: 1,
            old_meta: Some(PartialInnerFile { a: 10 }),
        },
        OptMetaFile {
            id: 2,
            old_meta: None,
        },
    ])?;
    // Preserves presence and NULL bitmap on `new_meta` even though `new_col` is absent.
    let got_opt: Vec<OptMetaAllDefaultRead> = read_from_bytes(opt_meta_bytes)?;
    assert_eq!(
        got_opt,
        vec![
            OptMetaAllDefaultRead {
                id: 1,
                new_meta: Some(AllDefaultInner { new_col: 77 }),
            },
            OptMetaAllDefaultRead {
                id: 2,
                new_meta: None,
            },
        ]
    );
    // When parent IS present in file, child default (77) wins over parent default (999).
    let non_null_meta = write_to_bytes(&[WithPartialMeta {
        id: 1,
        old_meta: PartialInnerFile { a: 10 },
    }])?;
    let got_custom: Vec<CustomDefaultParentRead> = read_from_bytes(non_null_meta)?;
    assert_eq!(
        got_custom,
        vec![CustomDefaultParentRead {
            id: 1,
            new_meta: AllDefaultInner { new_col: 77 },
        }]
    );

    // 3-level nested fallback: deepest fallback leaf satisfies ancestor too (only 1 leaf read).
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct DeepLegacySub {
        legacy_inner: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct DeepLegacyMid {
        legacy_outer: i32,
        sub: DeepLegacySub,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct DeepLegacyFile {
        mid: DeepLegacyMid,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct DeepFallbackSub {
        #[parquet(default = 5)]
        missing_inner: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct DeepFallbackMid {
        #[parquet(default = 3)]
        missing_outer: i32,
        sub: DeepFallbackSub,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct DeepFallbackRead {
        mid: DeepFallbackMid,
    }
    let deep_legacy_bytes = write_to_bytes(&[DeepLegacyFile {
        mid: DeepLegacyMid {
            legacy_outer: 1,
            sub: DeepLegacySub { legacy_inner: 2 },
        },
    }])?;
    let deep_legacy_file = ParquetFile::open(&deep_legacy_bytes, OpenOptions::default())?;
    assert_eq!(
        resolve_columns::<DeepFallbackRead>(&deep_legacy_file)?,
        par1::reader::Columns::Leaves(vec![1])
    );
    let deep_fallback_got: Vec<DeepFallbackRead> = read_from_bytes(deep_legacy_bytes)?;
    assert_eq!(
        deep_fallback_got,
        vec![DeepFallbackRead {
            mid: DeepFallbackMid {
                missing_outer: 3,
                sub: DeepFallbackSub { missing_inner: 5 },
            },
        }]
    );

    // --- 3. Non-struct intermediate node fails even with #[parquet(default)] ---
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct PrimitiveAtId10 {
        id: i32,
        #[parquet(field_id = 10)]
        old_meta: i32,
    }
    let prim_bytes = write_to_bytes(&[PrimitiveAtId10 {
        id: 1,
        old_meta: 42,
    }])?;
    let err = read_from_bytes::<CustomDefaultParentRead>(prim_bytes).unwrap_err();
    assert_invalid(err, "non-struct intermediate node");

    // --- 4. Duplicate field_ids across distinct subtrees stay scoped to their parent ---
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct BranchA {
        #[parquet(field_id = 100)]
        x: i32,
        other: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct BranchB {
        #[parquet(field_id = 100)]
        y: i32,
        #[parquet(field_id = 200)]
        z: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct TwoBranchFile {
        #[parquet(field_id = 10)]
        branch_a: BranchA,
        #[parquet(field_id = 20)]
        branch_b: BranchB,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ReadSubA {
        #[parquet(field_id = 100)]
        val: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ReadBranchA {
        #[parquet(field_id = 10)]
        a: ReadSubA,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ReadSubAMissing {
        #[parquet(field_id = 200)]
        z: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ReadBranchAMissing {
        #[parquet(field_id = 10)]
        a: ReadSubAMissing,
    }

    let dup_bytes = write_to_bytes(&[TwoBranchFile {
        branch_a: BranchA { x: 111, other: 222 },
        branch_b: BranchB { y: 333, z: 444 },
    }])?;
    let dup_file = ParquetFile::open(&dup_bytes, OpenOptions::default())?;
    assert_eq!(
        resolve_columns::<ReadBranchA>(&dup_file)?,
        par1::reader::Columns::Leaves(vec![0])
    );
    let got_a: Vec<ReadBranchA> = read_from_bytes(dup_bytes.clone())?;
    assert_eq!(
        got_a,
        vec![ReadBranchA {
            a: ReadSubA { val: 111 },
        }]
    );
    assert_invalid(
        resolve_columns::<ReadBranchAMissing>(&dup_file).unwrap_err(),
        "field_id in sibling subtree must not match",
    );

    // --- 5. ParquetFile::with_requested_schema + RowReader::from_file ---
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct OrigRow {
        orig_a: i32,
        orig_b: String,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct RemappedRow {
        renamed_b: String,
    }
    let remap_bytes = write_to_bytes(&[OrigRow {
        orig_a: 7,
        orig_b: "hello".into(),
    }])?;
    let requested = IrSchema::new(vec![
        IrField::new("renamed_a", IrType::Int32, false),
        IrField::new("renamed_b", IrType::Utf8, false),
    ]);
    let remapped_file = ParquetFile::open(
        &remap_bytes,
        OpenOptions::default()
            .with_schema(SchemaOptions::new().with_field_matching(par1::FieldMatching::Position)),
    )?
    .with_requested_schema(&requested)?;
    let got_remapped: Vec<RemappedRow> =
        RowReader::<RemappedRow, _>::from_file(remapped_file, remap_bytes, ScanOptions::default())?
            .collect::<Result<_>>()?;
    assert_eq!(
        got_remapped,
        vec![RemappedRow {
            renamed_b: "hello".into(),
        }]
    );

    Ok(())
}

#[test]
fn nested_field_id_cols_filters_projections_and_footer_match_row_binding() -> Result<()> {
    use par1::ColumnStep;
    use par1::reader::Columns;
    use par1::row::{AsyncRowReader, RowReader};

    // 1. Disambiguate renamed parent `field_id = 10` against another sibling
    //    struct whose Parquet name happens to match the new Rust field name.
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct MetaPairInner {
        b: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct WrittenPair {
        #[parquet(field_id = 10)]
        old_meta: MetaPairInner,
        #[parquet(field_id = 20)]
        new_meta: MetaPairInner,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ReadRenamedParent {
        #[parquet(field_id = 10)]
        new_meta: MetaPairInner,
    }

    let pair_bytes = write_to_bytes(&[
        WrittenPair {
            old_meta: MetaPairInner { b: 42 },
            new_meta: MetaPairInner { b: 84 },
        },
        WrittenPair {
            old_meta: MetaPairInner { b: 84 },
            new_meta: MetaPairInner { b: 42 },
        },
    ])?;

    let cols = ReadRenamedParent::cols();
    assert_eq!(
        cols.new_meta.b.steps(),
        Some(&[ColumnStep::field_id("new_meta", 10), ColumnStep::name("b"),][..])
    );
    assert_eq!(
        cols.new_meta.b.selector(),
        ColumnSelector::steps([ColumnStep::field_id("new_meta", 10), ColumnStep::name("b")])
    );

    // Sync RowReader filter must evaluate `old_meta.b == 42` (ID 10), not `new_meta.b` (ID 20).
    let got_sync: Vec<ReadRenamedParent> = RowReader::<ReadRenamedParent, _>::open_with(
        pair_bytes.clone(),
        ScanOptions::new().with_filter(cols.new_meta.b.eq(42)),
    )?
    .collect::<Result<_>>()?;
    assert_eq!(
        got_sync,
        vec![ReadRenamedParent {
            new_meta: MetaPairInner { b: 42 },
        }]
    );

    // AsyncRowReader filter must match identically.
    let mut async_reader = block_ready(AsyncRowReader::<ReadRenamedParent, _>::open_with(
        MemAsyncSource(pair_bytes.clone()),
        ScanOptions::new().with_filter(cols.new_meta.b.eq(42)),
    ))?;
    let mut got_async = Vec::new();
    while let Some(batch) = block_ready(async_reader.next_batch())? {
        for row in batch {
            got_async.push(row?);
        }
    }
    assert_eq!(got_async, got_sync);

    // Direct Columns::from and footer column lookup resolve the exact same leaf (old_meta.b = leaf 0).
    let pair_file = ParquetFile::open(&pair_bytes, OpenOptions::default())?;
    assert_eq!(
        pair_file.footer().column(&cols.new_meta.b)?.leaf_index(),
        0,
        "footer lookup must resolve old_meta.b via parent field_id 10"
    );
    let projected_batches: Vec<_> = pair_file
        .scan(
            ScanOptions::new()
                .with_columns(Columns::from([cols.new_meta.b.selector()]))
                .with_filter(cols.new_meta.b.eq(42)),
        )?
        .into_reader(pair_bytes.clone())
        .collect::<Result<_>>()?;
    assert_eq!(projected_batches.len(), 1);
    assert_eq!(projected_batches[0].num_rows(), 1);

    // 2. Renamed parent when the new name does not exist in the file at all,
    //    across 3 levels + Option + transparent wrapper + float16.
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct DeepLeafV1 {
        b: i32,
        #[parquet(float16)]
        score: u16,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct DeepMidV1 {
        #[parquet(field_id = 11)]
        old_inner: DeepLeafV1,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    #[parquet(transparent)]
    struct DeepMidWrapV1(DeepMidV1);
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct DeepOuterV1 {
        id: i32,
        #[parquet(field_id = 10)]
        old_mid: Option<DeepMidWrapV1>,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct DeepMidV2 {
        #[parquet(field_id = 11)]
        new_inner: DeepLeafV1,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    #[parquet(transparent)]
    struct DeepMidWrapV2(DeepMidV2);
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct DeepOuterV2 {
        id: i32,
        #[parquet(field_id = 10)]
        new_mid: Option<DeepMidWrapV2>,
    }

    let deep_bytes = write_to_bytes(&[
        DeepOuterV1 {
            id: 1,
            old_mid: Some(DeepMidWrapV1(DeepMidV1 {
                old_inner: DeepLeafV1 {
                    b: 10,
                    score: 0x3c00, // 1.0_f16
                },
            })),
        },
        DeepOuterV1 {
            id: 2,
            old_mid: Some(DeepMidWrapV1(DeepMidV1 {
                old_inner: DeepLeafV1 {
                    b: 20,
                    score: 0x4200, // 3.0_f16
                },
            })),
        },
        DeepOuterV1 {
            id: 3,
            old_mid: None,
        },
    ])?;

    let deep_cols = DeepOuterV2::cols();
    let by_b: Vec<DeepOuterV2> = RowReader::<DeepOuterV2, _>::open_with(
        deep_bytes.clone(),
        ScanOptions::new().with_filter(deep_cols.new_mid.new_inner.b.eq(20)),
    )?
    .collect::<Result<_>>()?;
    assert_eq!(by_b.len(), 1);
    assert_eq!(by_b[0].id, 2);

    let by_f16: Vec<DeepOuterV2> = RowReader::<DeepOuterV2, _>::open_with(
        deep_bytes,
        ScanOptions::new().with_filter(deep_cols.new_mid.new_inner.score.gt(2.0_f32)),
    )?
    .collect::<Result<_>>()?;
    assert_eq!(by_f16.len(), 1);
    assert_eq!(by_f16[0].id, 2);

    // 3. Sibling nested structs sharing the same child field_id must filter
    //    their respective subtrees without global field_id ambiguity.
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct SharedChildId {
        #[parquet(field_id = 1)]
        x: i32,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct SiblingDupId {
        id: i32,
        left: SharedChildId,
        right: SharedChildId,
    }

    let dup_bytes = write_to_bytes(&[
        SiblingDupId {
            id: 1,
            left: SharedChildId { x: 100 },
            right: SharedChildId { x: 999 },
        },
        SiblingDupId {
            id: 2,
            left: SharedChildId { x: 999 },
            right: SharedChildId { x: 200 },
        },
    ])?;
    let dup_cols = SiblingDupId::cols();
    assert_eq!(dup_cols.left.x.field_id(), Some(1));
    assert_eq!(dup_cols.right.x.field_id(), Some(1));

    let left_match: Vec<SiblingDupId> = RowReader::<SiblingDupId, _>::open_with(
        dup_bytes.clone(),
        ScanOptions::new().with_filter(dup_cols.left.x.eq(100)),
    )?
    .collect::<Result<_>>()?;
    assert_eq!(left_match.len(), 1);
    assert_eq!(left_match[0].id, 1);

    let right_match: Vec<SiblingDupId> = RowReader::<SiblingDupId, _>::open_with(
        dup_bytes,
        ScanOptions::new().with_filter(dup_cols.right.x.eq(200)),
    )?
    .collect::<Result<_>>()?;
    assert_eq!(right_match.len(), 1);
    assert_eq!(right_match[0].id, 2);

    // 4. Top-level field sharing the same field_id with a nested field must
    //    stay root-scoped across filters, projections, and footer lookups
    //    (both for scalar Col and list OpaqueCol handles).
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct NestedSameId {
        #[parquet(field_id = 1)]
        x: i32,
        #[parquet(field_id = 2)]
        tag: String,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct TopAndNestedSameId {
        #[parquet(field_id = 1)]
        top: i32,
        #[parquet(field_id = 2)]
        tags: Vec<String>,
        nested: NestedSameId,
    }

    let top_nested_bytes = write_to_bytes(&[
        TopAndNestedSameId {
            top: 42,
            tags: vec!["a".into()],
            nested: NestedSameId {
                x: 99,
                tag: "nested_a".into(),
            },
        },
        TopAndNestedSameId {
            top: 99,
            tags: vec!["b".into()],
            nested: NestedSameId {
                x: 42,
                tag: "nested_b".into(),
            },
        },
    ])?;

    let tn_cols = TopAndNestedSameId::cols();
    assert_eq!(tn_cols.top.field_id(), Some(1));
    assert_eq!(
        tn_cols.top.selector(),
        ColumnSelector::steps([ColumnStep::field_id("top", 1)])
    );
    assert_eq!(
        tn_cols.tags.selector(),
        ColumnSelector::steps([ColumnStep::field_id("tags", 2)])
    );

    let top_sync: Vec<TopAndNestedSameId> = RowReader::<TopAndNestedSameId, _>::open_with(
        top_nested_bytes.clone(),
        ScanOptions::new().with_filter(tn_cols.top.eq(42)),
    )?
    .collect::<Result<_>>()?;
    assert_eq!(top_sync.len(), 1);
    assert_eq!(top_sync[0].top, 42);
    assert_eq!(top_sync[0].nested.x, 99);

    let mut top_async_reader = block_ready(AsyncRowReader::<TopAndNestedSameId, _>::open_with(
        MemAsyncSource(top_nested_bytes.clone()),
        ScanOptions::new().with_filter(tn_cols.top.eq(42)),
    ))?;
    let mut top_async = Vec::new();
    while let Some(batch) = block_ready(top_async_reader.next_batch())? {
        for row in batch {
            top_async.push(row?);
        }
    }
    assert_eq!(top_async, top_sync);

    let nested_sync: Vec<TopAndNestedSameId> = RowReader::<TopAndNestedSameId, _>::open_with(
        top_nested_bytes.clone(),
        ScanOptions::new().with_filter(tn_cols.nested.x.eq(42)),
    )?
    .collect::<Result<_>>()?;
    assert_eq!(nested_sync.len(), 1);
    assert_eq!(nested_sync[0].top, 99);
    assert_eq!(nested_sync[0].nested.x, 42);

    let tn_file = ParquetFile::open(&top_nested_bytes, OpenOptions::default())?;
    assert_eq!(tn_file.footer().column(&tn_cols.top)?.leaf_index(), 0);
    assert_eq!(tn_file.footer().column(&tn_cols.nested.x)?.leaf_index(), 2);
    let top_proj_scan = tn_file.scan(
        ScanOptions::new()
            .with_columns(Columns::from([tn_cols.top.selector()]))
            .with_filter(tn_cols.top.eq(42)),
    )?;
    assert_eq!(top_proj_scan.schema().fields().len(), 1);
    assert_eq!(top_proj_scan.schema().fields()[0].name(), "top");
    let tags_proj_scan =
        tn_file.scan(ScanOptions::new().with_columns(Columns::from([tn_cols.tags.selector()])))?;
    assert_eq!(tags_proj_scan.schema().fields().len(), 1);
    assert_eq!(tags_proj_scan.schema().fields()[0].name(), "tags");

    // 5. Missing top-level defaulted field whose field_id matches a nested
    //    field must never silently filter or project the nested field.
    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct OnlyNestedId {
        nested: SharedChildId,
    }
    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ReadMissingTopWithSameId {
        #[parquet(field_id = 1, default)]
        top: i32,
        nested: SharedChildId,
    }

    let only_nested_bytes = write_to_bytes(&[OnlyNestedId {
        nested: SharedChildId { x: 42 },
    }])?;

    let unfiltered: Vec<ReadMissingTopWithSameId> =
        RowReader::<ReadMissingTopWithSameId, _>::open(only_nested_bytes.clone())?
            .collect::<Result<_>>()?;
    assert_eq!(
        unfiltered,
        vec![ReadMissingTopWithSameId {
            top: 0,
            nested: SharedChildId { x: 42 },
        }]
    );

    let miss_cols = ReadMissingTopWithSameId::cols();
    let filter_err = RowReader::<ReadMissingTopWithSameId, _>::open_with(
        only_nested_bytes.clone(),
        ScanOptions::new().with_filter(miss_cols.top.eq(42)),
    )
    .expect_err("filtering missing top-level field_id must fail instead of matching nested.x");
    assert!(
        matches!(
            filter_err.kind(),
            par1::format::errors::ParquetErrorKind::InvalidInput(_)
        ),
        "expected InvalidInput, got {filter_err:?}"
    );

    let only_nested_file = ParquetFile::open(&only_nested_bytes, OpenOptions::default())?;
    assert!(matches!(
        only_nested_file
            .footer()
            .column(&miss_cols.top)
            .unwrap_err()
            .kind(),
        par1::format::errors::ParquetErrorKind::InvalidInput(_)
    ));
    assert!(matches!(
        only_nested_file
            .scan(ScanOptions::new().with_columns(Columns::from([miss_cols.top.selector()])))
            .expect_err("projecting missing top-level field_id must fail")
            .kind(),
        par1::format::errors::ParquetErrorKind::InvalidInput(_)
    ));

    Ok(())
}

#[test]
fn transparent_logical_type_attrs_roundtrip_validate_and_match_named_fields() -> Result<()> {
    use par1::format::errors::ParquetErrorKind;
    use par1::format::types::{DecimalType, LogicalType};
    use par1::row::{F16, ParquetType, RowReader};

    let assert_invalid = |err: par1::ParquetError, label: &str| {
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{label}: expected InvalidInput, got {err:?}"
        );
    };

    // 1. Transparent decimal newtype matches named #[parquet(decimal(9, 2))] in schema,
    //    write validation, cross-read, Option, Vec, BTreeMap, and nested transparent wrappers.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, ParquetRow)]
    #[parquet(transparent)]
    struct TransparentPrice(#[parquet(decimal(9, 2))] i32);

    #[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
    #[parquet(transparent)]
    struct OuterPrice(TransparentPrice);

    #[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
    #[parquet(transparent)]
    struct TransparentOptPrice(#[parquet(decimal(9, 2))] Option<i32>);

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    struct WrapperTransparent {
        price: TransparentPrice,
    }

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    struct WrapperNamed {
        #[parquet(decimal(9, 2))]
        price: i32,
    }

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    struct WrapperWrongScale {
        #[parquet(decimal(9, 3))]
        price: i32,
    }

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    struct WrapperPlainI32 {
        price: i32,
    }

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    struct TransparentPriceContainers {
        direct: TransparentPrice,
        nested: OuterPrice,
        opt_wrap: Option<TransparentPrice>,
        opt_inner: TransparentOptPrice,
        list: Vec<TransparentPrice>,
        map: BTreeMap<TransparentPrice, TransparentPrice>,
    }

    assert_eq!(TransparentPrice::data_type(), IrType::Decimal32(9, 2));
    const { assert!(!TransparentPrice::NULLABLE) };
    assert_eq!(OuterPrice::data_type(), IrType::Decimal32(9, 2));
    assert_eq!(TransparentOptPrice::data_type(), IrType::Decimal32(9, 2));
    const { assert!(TransparentOptPrice::NULLABLE) };

    // Parquet schema matches named decimal field identically.
    let named_bytes = write_to_bytes(&[WrapperNamed { price: 12_345 }])?;
    let trans_bytes = write_to_bytes(&[WrapperTransparent {
        price: TransparentPrice(12_345),
    }])?;
    let named_file = ParquetFile::open(&named_bytes, OpenOptions::default())?;
    let trans_file = ParquetFile::open(&trans_bytes, OpenOptions::default())?;
    assert_eq!(
        trans_file.parquet_schema().column(0).logical_type(),
        Some(&LogicalType::Decimal(DecimalType {
            scale: 2,
            precision: 9
        }))
    );
    assert_eq!(
        trans_file.parquet_schema().column(0).logical_type(),
        named_file.parquet_schema().column(0).logical_type()
    );

    // Cross-read named <-> transparent succeeds; wrong scale and plain INT32 are rejected.
    let from_named: Vec<WrapperTransparent> = read_from_bytes(named_bytes)?;
    assert_eq!(
        from_named,
        vec![WrapperTransparent {
            price: TransparentPrice(12_345),
        }]
    );
    let from_trans: Vec<WrapperNamed> = read_from_bytes(trans_bytes)?;
    assert_eq!(from_trans, vec![WrapperNamed { price: 12_345 }]);

    let wrong_scale_bytes = write_to_bytes(&[WrapperWrongScale { price: 12_345 }])?;
    assert_invalid(
        read_from_bytes::<WrapperTransparent>(wrong_scale_bytes).unwrap_err(),
        "transparent decimal(9, 2) rejects decimal(9, 3)",
    );
    let plain_i32_bytes = write_to_bytes(&[WrapperPlainI32 { price: 12_345 }])?;
    assert_invalid(
        read_from_bytes::<WrapperTransparent>(plain_i32_bytes).unwrap_err(),
        "transparent decimal(9, 2) rejects plain INT32",
    );

    // Precision validation runs across direct, nested, Option, Vec, and Map usages.
    for bad in [1_000_000_000, -1_000_000_000, i32::MIN] {
        assert_invalid(
            write_to_bytes(&[WrapperTransparent {
                price: TransparentPrice(bad),
            }])
            .unwrap_err(),
            "direct transparent decimal overflow",
        );
    }

    let valid_containers = vec![
        TransparentPriceContainers {
            direct: TransparentPrice(-999_999_999),
            nested: OuterPrice(TransparentPrice(42)),
            opt_wrap: Some(TransparentPrice(100)),
            opt_inner: TransparentOptPrice(Some(250)),
            list: vec![TransparentPrice(1), TransparentPrice(2)],
            map: BTreeMap::from([(TransparentPrice(10), TransparentPrice(20))]),
        },
        TransparentPriceContainers {
            direct: TransparentPrice(999_999_999),
            nested: OuterPrice(TransparentPrice(0)),
            opt_wrap: None,
            opt_inner: TransparentOptPrice(None),
            list: vec![],
            map: BTreeMap::new(),
        },
    ];
    let c_bytes = write_to_bytes(&valid_containers)?;
    let c_back: Vec<TransparentPriceContainers> = read_from_bytes(c_bytes)?;
    assert_eq!(c_back, valid_containers);

    let mut bad_opt_inner = valid_containers[0].clone();
    bad_opt_inner.opt_inner = TransparentOptPrice(Some(1_000_000_000));
    assert_invalid(
        write_to_bytes(&[bad_opt_inner]).unwrap_err(),
        "transparent Option<i32> decimal overflow",
    );
    let mut bad_list = valid_containers[0].clone();
    bad_list.list = vec![TransparentPrice(1), TransparentPrice(1_000_000_000)];
    assert_invalid(
        write_to_bytes(&[bad_list]).unwrap_err(),
        "Vec<TransparentPrice> decimal overflow",
    );

    // 2. Float16, Date, Time, Timestamp+tz, and Uuid transparent newtypes.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
    #[parquet(transparent)]
    struct TransparentHalf(#[parquet(float16)] u16);

    #[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
    #[parquet(transparent)]
    struct TransparentOptHalf(#[parquet(float16)] Option<u16>);

    #[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
    #[parquet(transparent)]
    struct TransparentDate(#[parquet(date)] i32);

    #[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
    #[parquet(transparent)]
    struct TransparentTimeMs(#[parquet(time_ms)] i32);

    #[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
    #[parquet(transparent)]
    struct TransparentTsUtc(#[parquet(timestamp_ms, tz = "UTC")] i64);

    #[derive(Debug, Clone, Copy, PartialEq, Eq, ParquetRow)]
    #[parquet(transparent)]
    struct TransparentUuid(#[parquet(uuid)] [u8; 16]);

    #[derive(Debug, Clone, PartialEq, Eq, ParquetRow)]
    struct LogicalTransRow {
        id: i32,
        half: TransparentHalf,
        opt_half: TransparentOptHalf,
        day: TransparentDate,
        t_ms: TransparentTimeMs,
        ts_utc: TransparentTsUtc,
        uid: TransparentUuid,
    }

    let uid_bytes = [
        0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc,
        0xfe,
    ];
    let logical_rows = vec![
        LogicalTransRow {
            id: 1,
            half: TransparentHalf(0xbc00), // -1.0
            opt_half: TransparentOptHalf(Some(0x3c00)),
            day: TransparentDate(19_000),
            t_ms: TransparentTimeMs(3_600_000),
            ts_utc: TransparentTsUtc(1_700_000_000_000),
            uid: TransparentUuid(uid_bytes),
        },
        LogicalTransRow {
            id: 2,
            half: TransparentHalf(0x4000), // 2.0
            opt_half: TransparentOptHalf(None),
            day: TransparentDate(19_001),
            t_ms: TransparentTimeMs(7_200_000),
            ts_utc: TransparentTsUtc(1_700_000_060_000),
            uid: TransparentUuid([0u8; 16]),
        },
    ];
    let l_bytes = write_to_bytes(&logical_rows)?;
    let l_back: Vec<LogicalTransRow> = read_from_bytes(l_bytes.clone())?;
    assert_eq!(l_back, logical_rows);

    // Float16 transparent handle is Col<F16> and evaluates float ordering properly.
    let cols = LogicalTransRow::cols();
    let filtered: Vec<LogicalTransRow> = RowReader::<LogicalTransRow, _>::open_with(
        l_bytes,
        ScanOptions::new().with_filter(cols.half.gt(0.0_f64)),
    )?
    .collect::<Result<_>>()?;
    assert_eq!(filtered, vec![logical_rows[1].clone()]);
    assert!(!cols.half.eq(F16::from_bits(0x4000)).null_allowed);

    // Strict logical read checks reject mismatched unannotated columns.
    #[derive(Debug, PartialEq, ParquetRow)]
    struct PlainFixed16 {
        uid: [u8; 16],
    }
    #[derive(Debug, PartialEq, ParquetRead)]
    struct ReadTransparentUuid {
        uid: TransparentUuid,
    }
    let plain_fixed_bytes = write_to_bytes(&[PlainFixed16 { uid: uid_bytes }])?;
    assert_invalid(
        read_from_bytes::<ReadTransparentUuid>(plain_fixed_bytes).unwrap_err(),
        "transparent uuid rejects unannotated FixedSizeBinary(16)",
    );

    #[derive(Debug, PartialEq, ParquetRow)]
    struct PlainU16 {
        half: u16,
    }
    #[derive(Debug, PartialEq, ParquetRead)]
    struct ReadTransparentHalf {
        half: TransparentHalf,
    }
    let plain_u16_bytes = write_to_bytes(&[PlainU16 { half: 0x3c00 }])?;
    assert_invalid(
        read_from_bytes::<ReadTransparentHalf>(plain_u16_bytes).unwrap_err(),
        "transparent float16 rejects plain UInt16",
    );

    #[derive(Debug, PartialEq, ParquetRow)]
    struct NaiveTsMs {
        #[parquet(timestamp_ms)]
        ts_utc: i64,
    }
    #[derive(Debug, PartialEq, ParquetRead)]
    struct ReadTransparentTsUtc {
        ts_utc: TransparentTsUtc,
    }
    let naive_ts_bytes = write_to_bytes(&[NaiveTsMs { ts_utc: 1000 }])?;
    assert_invalid(
        read_from_bytes::<ReadTransparentTsUtc>(naive_ts_bytes).unwrap_err(),
        "transparent UTC timestamp rejects naive timestamp",
    );

    Ok(())
}

#[test]
fn default_expr_supports_string_prefixed_and_stringified_forms() -> Result<()> {
    use par1::row::RowReader;

    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct BaseRow {
        id: i32,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRow)]
    struct OwnedDefaultRow {
        id: i32,
        #[parquet(default = "unknown".to_string())]
        label: String,
    }

    #[derive(Debug, Clone, PartialEq, ParquetRead)]
    struct ExtendedRow<'a> {
        id: i32,
        #[parquet(default = "unknown".to_string())]
        label: String,
        #[parquet(default = "fallback".into(), rename = "lbl")]
        renamed: String,
        #[parquet(default = "a".to_string() + "b")]
        concat: String,
        #[parquet(default = "abc".len() as i32)]
        str_len: i32,
        #[parquet(default = "hello" == "world")]
        eq_flag: bool,
        #[parquet(default = ("static_str"))]
        borrowed: &'a str,
        #[parquet(default = "42")]
        legacy_int: i32,
        #[parquet(default = "String::from(\"legacy\")")]
        legacy_str: String,
        #[parquet(skip, default = "skipped".to_owned())]
        local_only: String,
    }

    let bytes = write_to_bytes(&[BaseRow { id: 1 }, BaseRow { id: 2 }])?;
    let owned: Vec<OwnedDefaultRow> = read_from_bytes(bytes.clone())?;
    assert_eq!(
        owned,
        vec![
            OwnedDefaultRow {
                id: 1,
                label: "unknown".into(),
            },
            OwnedDefaultRow {
                id: 2,
                label: "unknown".into(),
            },
        ]
    );
    let mut reader = RowReader::<ExtendedRow<'_>, _>::open(bytes)?;
    let mut ids = Vec::new();
    while let Some(batch) = reader.next_batch()? {
        for row in batch {
            let row = row?;
            ids.push(row.id);
            assert_eq!(row.label, "unknown");
            assert_eq!(row.renamed, "fallback");
            assert_eq!(row.concat, "ab");
            assert_eq!(row.str_len, 3);
            assert!(!row.eq_flag);
            assert_eq!(row.borrowed, "static_str");
            assert_eq!(row.legacy_int, 42);
            assert_eq!(row.legacy_str, "legacy");
            assert_eq!(row.local_only, "skipped");
        }
    }
    assert_eq!(ids, vec![1, 2]);

    Ok(())
}
