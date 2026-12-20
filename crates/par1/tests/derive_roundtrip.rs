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

    let read_ids = |filter: par1::Filter| -> Result<Vec<i32>> {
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
