//! End-to-end integration tests for `IrType::Uuid`, `uuid`, `jiff`, `chrono`,
//! unit overrides, Euclidean floor write rounding, strict schema validation,
//! and exact nanosecond temporal filter binding.
#![cfg(all(
    feature = "full",
    feature = "uuid",
    feature = "jiff",
    feature = "chrono"
))]

use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::{DateTime, NaiveDate, NaiveDateTime, NaiveTime, Utc};
use jiff::Timestamp as JiffTimestamp;
use jiff::civil::{Date as JiffDate, DateTime as JiffDateTime, Time as JiffTime, date, time};
use par1::format::bloom_filter::Sbbf;
use par1::format::types::{LogicalType, PhysicalType, TimeUnit as FormatTimeUnit};
use par1::ir::schema::{IrField, IrSchema, IrType};
use par1::ir::{IrBatch, IrColumn};
use par1::reader::{OpenOptions, ParquetReader, ReadOptions, check_bloom_filter};
use par1::row::{ParquetRead, ScalarValue};
use par1::{ParquetRead as DeriveRead, ParquetRow, RowReader, read_from_bytes, write_to_bytes};
use uuid::Uuid;

// ---------------------------------------------------------------------------
// UUID

#[derive(Debug, PartialEq, ParquetRow)]
struct UuidRecord {
    #[parquet(bloom)]
    id: Uuid,
    opt_id: Option<Uuid>,
    ids: Vec<Uuid>,
    labels: BTreeMap<Uuid, String>,
    #[parquet(uuid)]
    tagged_raw: [u8; 16],
    #[parquet(uuid)]
    opt_tagged_raw: Option<[u8; 16]>,
    plain_raw: [u8; 16],
}

#[derive(Debug, PartialEq, DeriveRead)]
struct ReadPlainAsUuid {
    plain_raw: Uuid,
}

#[derive(Debug, PartialEq, DeriveRead)]
struct ReadPlainAsTaggedRaw {
    #[parquet(uuid)]
    plain_raw: [u8; 16],
}

#[derive(Debug, PartialEq, DeriveRead)]
struct ReadUuidAsPlain {
    id: [u8; 16],
}

#[derive(Debug, PartialEq, DeriveRead)]
struct ReadUuidOnly {
    id: Uuid,
}

#[test]
fn uuid_roundtrip_footer_logical_types_strictness_and_filters() {
    let u1 = Uuid::from_bytes([0x01; 16]);
    let u2 = Uuid::from_bytes([0x02; 16]);
    let u3 = Uuid::from_bytes([0x55; 16]);
    let missing = Uuid::from_bytes([0xfe; 16]);

    let rows = vec![
        UuidRecord {
            id: u1,
            opt_id: Some(u2),
            ids: vec![u1, u3],
            labels: BTreeMap::from([(u1, "first".to_string())]),
            tagged_raw: *u2.as_bytes(),
            opt_tagged_raw: Some(*u3.as_bytes()),
            plain_raw: [0xaa; 16],
        },
        UuidRecord {
            id: u2,
            opt_id: None,
            ids: vec![],
            labels: BTreeMap::new(),
            tagged_raw: *u3.as_bytes(),
            opt_tagged_raw: None,
            plain_raw: [0xbb; 16],
        },
    ];

    let bytes = write_to_bytes(&rows).unwrap();

    // Footer records LogicalType::Uuid on UUID fields and None on plain [u8; 16].
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();
    let descr = meta.parquet_schema();
    let col_by_name = |name: &str| {
        (0..descr.num_columns())
            .map(|i| descr.column(i))
            .find(|c| c.name() == name)
            .unwrap()
    };
    for uuid_col in ["id", "opt_id", "tagged_raw", "opt_tagged_raw"] {
        let col = col_by_name(uuid_col);
        assert_eq!(col.physical_type(), PhysicalType::FIXED_LEN_BYTE_ARRAY);
        assert_eq!(col.type_length(), Some(16));
        assert_eq!(col.logical_type(), Some(&LogicalType::Uuid));
    }
    let plain = col_by_name("plain_raw");
    assert_eq!(plain.physical_type(), PhysicalType::FIXED_LEN_BYTE_ARRAY);
    assert_eq!(plain.type_length(), Some(16));
    assert_eq!(plain.logical_type(), None);

    // Full roundtrip.
    let back: Vec<UuidRecord> = read_from_bytes(bytes.clone()).unwrap();
    assert_eq!(back, rows);

    // Strict mismatches fail cleanly.
    assert!(read_from_bytes::<ReadPlainAsUuid>(bytes.clone()).is_err());
    assert!(read_from_bytes::<ReadPlainAsTaggedRaw>(bytes.clone()).is_err());
    assert!(read_from_bytes::<ReadUuidAsPlain>(bytes.clone()).is_err());

    // Typed column filters (`eq` with owned and borrowed `Uuid`, `is_in`).
    let cols = ReadUuidOnly::cols();
    let opts = ReadOptions::default().with_filter(cols.id.eq(u2));
    let filtered: Vec<ReadUuidOnly> =
        RowReader::open_with(bytes.clone(), OpenOptions::default(), opts)
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    assert_eq!(filtered, vec![ReadUuidOnly { id: u2 }]);

    let missing_ref = &missing;
    let opts = ReadOptions::default().with_filter(cols.id.eq(missing_ref));
    let empty: Vec<ReadUuidOnly> =
        RowReader::open_with(bytes.clone(), OpenOptions::default(), opts)
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
    assert!(empty.is_empty());

    let opts = ReadOptions::default().with_filter(cols.id.is_in([u1, missing]));
    let subset: Vec<ReadUuidOnly> = RowReader::open_with(bytes, OpenOptions::default(), opts)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(subset, vec![ReadUuidOnly { id: u1 }]);
}

// ---------------------------------------------------------------------------
// jiff & chrono symmetry, interop, defaults, unit overrides, floor rounding

#[derive(Debug, PartialEq, ParquetRow)]
struct JiffDefaults {
    d: JiffDate,
    t: JiffTime,
    dt: JiffDateTime,
    ts: JiffTimestamp,
    opt_ts: Option<JiffTimestamp>,
    dates: Vec<JiffDate>,
}

#[derive(Debug, PartialEq, ParquetRow)]
struct ChronoDefaults {
    d: NaiveDate,
    t: NaiveTime,
    dt: NaiveDateTime,
    ts: DateTime<Utc>,
    opt_ts: Option<DateTime<Utc>>,
    dates: Vec<NaiveDate>,
}

#[test]
fn jiff_and_chrono_defaults_floor_rounding_and_cross_interop() {
    let jiff_rows = vec![
        JiffDefaults {
            d: date(2026, 12, 9),
            t: time(14, 30, 59, 123_456_789),
            dt: date(2026, 12, 9).at(14, 30, 59, 123_456_789),
            ts: JiffTimestamp::from_nanosecond(1_001_999).unwrap(),
            opt_ts: Some(JiffTimestamp::from_nanosecond(-100).unwrap()),
            dates: vec![date(-9999, 1, 1), date(9999, 12, 31)],
        },
        JiffDefaults {
            d: date(-9999, 1, 1),
            t: time(0, 0, 0, 0),
            // Full civil::DateTime max exceeds jiff::Timestamp::MAX by ~2 hours.
            dt: date(9999, 12, 31).at(23, 59, 59, 0),
            ts: JiffTimestamp::from_nanosecond(-1_000_000_001).unwrap(),
            opt_ts: None,
            dates: vec![],
        },
    ];

    let bytes = write_to_bytes(&jiff_rows).unwrap();
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();
    let descr = meta.parquet_schema();
    assert_eq!(descr.column(0).logical_type(), Some(&LogicalType::Date));
    assert_eq!(
        descr.column(1).logical_type(),
        Some(&LogicalType::time(false, FormatTimeUnit::NANOS))
    );
    assert_eq!(
        descr.column(2).logical_type(),
        Some(&LogicalType::timestamp(false, FormatTimeUnit::MICROS))
    );
    assert_eq!(
        descr.column(3).logical_type(),
        Some(&LogicalType::timestamp(true, FormatTimeUnit::MICROS))
    );

    let back: Vec<JiffDefaults> = read_from_bytes(bytes.clone()).unwrap();
    // Time defaults to Time64(ns): lossless.
    assert_eq!(back[0].t, time(14, 30, 59, 123_456_789));
    // Positive timestamp floors 1_001_999 ns -> 1_001 us.
    assert_eq!(
        back[0].ts,
        JiffTimestamp::from_nanosecond(1_001_000).unwrap()
    );
    // Negative timestamp floors -100 ns -> -1 us (not 0).
    assert_eq!(
        back[0].opt_ts,
        Some(JiffTimestamp::from_nanosecond(-1_000).unwrap())
    );
    assert_eq!(
        back[1].ts,
        JiffTimestamp::from_nanosecond(-1_000_001_000).unwrap()
    );
    // Civil sentinel extremes roundtrip cleanly.
    assert_eq!(back[0].dates, vec![date(-9999, 1, 1), date(9999, 12, 31)]);
    assert_eq!(back[1].dt, date(9999, 12, 31).at(23, 59, 59, 0));

    // Read the jiff-written file directly into the matching chrono struct.
    let as_chrono: Vec<ChronoDefaults> = read_from_bytes(bytes).unwrap();
    assert_eq!(
        as_chrono[0].d,
        NaiveDate::from_ymd_opt(2026, 12, 9).unwrap()
    );
    assert_eq!(
        as_chrono[0].t,
        NaiveTime::from_hms_nano_opt(14, 30, 59, 123_456_789).unwrap()
    );
    assert_eq!(
        as_chrono[0].ts,
        DateTime::from_timestamp(0, 1_001_000).unwrap()
    );
    assert_eq!(
        as_chrono[0].opt_ts,
        Some(DateTime::from_timestamp(-1, 999_999_000).unwrap())
    );
    assert_eq!(
        as_chrono[1].dt,
        NaiveDate::from_ymd_opt(9999, 12, 31)
            .unwrap()
            .and_hms_opt(23, 59, 59)
            .unwrap()
    );

    // Write back with chrono (including sub-us floor) and read with jiff.
    let chrono_rows = vec![ChronoDefaults {
        d: NaiveDate::from_ymd_opt(1969, 12, 31).unwrap(),
        t: NaiveTime::from_hms_nano_opt(23, 59, 59, 999_999_999).unwrap(),
        dt: NaiveDate::from_ymd_opt(1969, 12, 31)
            .unwrap()
            .and_hms_nano_opt(23, 59, 59, 999_999_500)
            .unwrap(),
        ts: DateTime::from_timestamp(-1, 999_999_500).unwrap(),
        opt_ts: None,
        dates: vec![NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()],
    }];
    let chrono_bytes = write_to_bytes(&chrono_rows).unwrap();
    let roundtrip_jiff: Vec<JiffDefaults> = read_from_bytes(chrono_bytes).unwrap();
    assert_eq!(roundtrip_jiff[0].d, date(1969, 12, 31));
    assert_eq!(roundtrip_jiff[0].t, time(23, 59, 59, 999_999_999));
    assert_eq!(
        roundtrip_jiff[0].dt,
        date(1969, 12, 31).at(23, 59, 59, 999_999_000)
    );
    assert_eq!(
        roundtrip_jiff[0].ts,
        JiffTimestamp::from_nanosecond(-1_000).unwrap()
    );
}

#[derive(Debug, PartialEq, ParquetRow)]
struct UnitOverrides {
    #[parquet(time_ms)]
    t_ms: JiffTime,
    #[parquet(time_us)]
    t_us: NaiveTime,
    #[parquet(timestamp_ms, bloom)]
    ts_ms: Option<JiffTimestamp>,
    #[parquet(timestamp_ns)]
    ts_ns: DateTime<Utc>,
    #[parquet(timestamp_ms)]
    dt_ms: JiffDateTime,
}

#[derive(Debug, PartialEq, DeriveRead)]
struct UnannotatedRead {
    t_ms: JiffTime,
    t_us: NaiveTime,
    ts_ms: Option<JiffTimestamp>,
    ts_ns: DateTime<Utc>,
    dt_ms: JiffDateTime,
}

#[derive(Debug, PartialEq, DeriveRead)]
struct WrongUnitRead {
    #[parquet(timestamp_us)]
    ts_ms: Option<JiffTimestamp>,
}

#[derive(Debug, PartialEq, DeriveRead)]
struct ReadUtcAsNaive {
    ts_ms: Option<JiffDateTime>,
}

#[derive(Debug, PartialEq, DeriveRead)]
struct ReadNaiveAsUtc {
    dt_ms: JiffTimestamp,
}

#[derive(Debug, PartialEq, ParquetRow)]
struct NanosOverflowRow {
    #[parquet(timestamp_ns)]
    ts: JiffTimestamp,
}

#[derive(Debug, PartialEq, ParquetRow)]
struct ChronoTimeRow {
    t: NaiveTime,
}

#[derive(Debug, PartialEq, ParquetRow)]
struct ChronoDateTimeRow {
    dt: NaiveDateTime,
}

#[test]
fn unit_overrides_cross_unit_reads_and_error_cases() {
    let rows = vec![UnitOverrides {
        t_ms: time(1, 2, 3, 456_789_012),
        t_us: NaiveTime::from_hms_nano_opt(4, 5, 6, 789_123_999).unwrap(),
        ts_ms: Some(JiffTimestamp::from_nanosecond(-500_000).unwrap()),
        ts_ns: DateTime::from_timestamp(10, 987_654_321).unwrap(),
        dt_ms: date(1969, 12, 31).at(23, 59, 59, 999_500_000),
    }];
    let bytes = write_to_bytes(&rows).unwrap();

    // Unit-overridden UTC timestamp still sets is_adjusted_to_utc = true when tz is omitted.
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();
    let descr = meta.parquet_schema();
    assert_eq!(
        descr.column(2).logical_type(),
        Some(&LogicalType::timestamp(true, FormatTimeUnit::MILLIS))
    );
    assert_eq!(
        descr.column(3).logical_type(),
        Some(&LogicalType::timestamp(true, FormatTimeUnit::NANOS))
    );
    assert_eq!(
        descr.column(4).logical_type(),
        Some(&LogicalType::timestamp(false, FormatTimeUnit::MILLIS))
    );

    // Unannotated fields widen losslessly across ms / us / ns.
    let back: Vec<UnannotatedRead> = read_from_bytes(bytes.clone()).unwrap();
    assert_eq!(back[0].t_ms, time(1, 2, 3, 456_000_000));
    assert_eq!(
        back[0].t_us,
        NaiveTime::from_hms_nano_opt(4, 5, 6, 789_123_000).unwrap()
    );
    assert_eq!(
        back[0].ts_ms,
        Some(JiffTimestamp::from_nanosecond(-1_000_000).unwrap())
    );
    assert_eq!(
        back[0].ts_ns,
        DateTime::from_timestamp(10, 987_654_321).unwrap()
    );
    assert_eq!(
        back[0].dt_ms,
        date(1969, 12, 31).at(23, 59, 59, 999_000_000)
    );

    // Explicit wrong unit and UTC-vs-naive mismatches fail.
    assert!(read_from_bytes::<WrongUnitRead>(bytes.clone()).is_err());
    assert!(read_from_bytes::<ReadUtcAsNaive>(bytes.clone()).is_err());
    assert!(read_from_bytes::<ReadNaiveAsUtc>(bytes).is_err());

    // Year 2500 overflows i64 nanoseconds.
    let far_future = JiffTimestamp::from_nanosecond(16_725_225_600_i128 * 1_000_000_000).unwrap();
    assert!(write_to_bytes(&[NanosOverflowRow { ts: far_future }]).is_err());

    // chrono leap seconds are rejected on write.
    let leap_time = NaiveTime::from_hms_nano_opt(23, 59, 59, 1_500_000_000).unwrap();
    assert!(write_to_bytes(&[ChronoTimeRow { t: leap_time }]).is_err());
    let leap_dt = NaiveDate::from_ymd_opt(2016, 12, 31)
        .unwrap()
        .and_time(leap_time);
    assert!(write_to_bytes(&[ChronoDateTimeRow { dt: leap_dt }]).is_err());

    // Date32 outside jiff::civil::Date range (-9999..=9999) returns an error on read.
    #[derive(Debug, DeriveRead)]
    struct JiffDateOnly {
        #[expect(dead_code, reason = "read fails on out-of-range Date32 value")]
        d: JiffDate,
    }
    let schema = Arc::new(IrSchema::new(vec![IrField::new(
        "d",
        IrType::Date32,
        false,
    )]));
    let col = IrColumn::from_typed(
        &IrType::Date32,
        par1::ir::IrBuf::from_vec(vec![i32::MAX]),
        0,
        1,
        None,
    )
    .unwrap();
    let batch = IrBatch::try_new(schema, vec![col], 1).unwrap();
    let reader = JiffDateOnly::bind_batch(&batch).unwrap();
    assert!(par1::row::RowBatchReader::read_row(&reader, 0).is_err());
}

// ---------------------------------------------------------------------------
// Exact temporal filter tightening

#[derive(Debug, PartialEq, ParquetRow)]
struct TimedRow {
    id: i32,
    #[parquet(timestamp_ms, bloom)]
    ts: Option<JiffTimestamp>,
    #[parquet(time_ms)]
    t: JiffTime,
    d: JiffDate,
    #[parquet(timestamp_ns)]
    ts_ns: JiffTimestamp,
}

#[derive(Debug, PartialEq, DeriveRead)]
struct TimedRowUnannotated {
    id: i32,
    ts: Option<JiffTimestamp>,
    t: JiffTime,
    d: JiffDate,
    ts_ns: JiffTimestamp,
}

#[test]
fn temporal_filters_apply_exact_euclidean_bounds_across_units() {
    let ts_ms = |ms: i128| JiffTimestamp::from_nanosecond(ms * 1_000_000).unwrap();
    let ts_ns = |ns: i128| JiffTimestamp::from_nanosecond(ns).unwrap();
    let rows = vec![
        TimedRow {
            id: -1,
            ts: Some(ts_ms(-1)),
            t: time(0, 0, 0, 1_000_000),
            d: date(2026, 1, 1),
            ts_ns: ts_ns(-10),
        },
        TimedRow {
            id: 0,
            ts: Some(ts_ms(0)),
            t: time(0, 0, 0, 2_000_000),
            d: date(2026, 1, 2),
            ts_ns: ts_ns(0),
        },
        TimedRow {
            id: 1,
            ts: Some(ts_ms(1)),
            t: time(0, 0, 0, 3_000_000),
            d: date(2026, 1, 3),
            ts_ns: ts_ns(10),
        },
        TimedRow {
            id: 2,
            ts: Some(ts_ms(2)),
            t: time(0, 0, 0, 4_000_000),
            d: date(2026, 1, 4),
            ts_ns: ts_ns(20),
        },
        TimedRow {
            id: 99,
            ts: None,
            t: time(0, 0, 0, 5_000_000),
            d: date(2026, 1, 5),
            ts_ns: ts_ns(30),
        },
    ];
    let bytes = write_to_bytes(&rows).unwrap();

    // Filter via the unannotated struct (default write unit us) against the ms column.
    let cols = TimedRowUnannotated::cols();
    let query_ids = |filter: par1::row::ColFilter| -> Vec<i32> {
        let opts = ReadOptions::default().with_filter(filter);
        RowReader::<TimedRowUnannotated, _>::open_with(bytes.clone(), OpenOptions::default(), opts)
            .unwrap()
            .map(|r| r.unwrap().id)
            .collect()
    };

    let half_pos = ts_ns(500_000);
    let half_neg = ts_ns(-500_000);
    assert_eq!(query_ids(cols.ts.eq(half_pos)), Vec::<i32>::new());
    assert_eq!(query_ids(cols.ts.ne(half_pos)), vec![-1, 0, 1, 2]);
    assert_eq!(query_ids(cols.ts.ge(half_pos)), vec![1, 2]);
    assert_eq!(query_ids(cols.ts.gt(half_pos)), vec![1, 2]);
    assert_eq!(query_ids(cols.ts.lt(half_pos)), vec![-1, 0]);
    assert_eq!(query_ids(cols.ts.le(half_pos)), vec![-1, 0]);
    assert_eq!(query_ids(cols.ts.ge(half_neg)), vec![0, 1, 2]);
    assert_eq!(query_ids(cols.ts.lt(half_neg)), vec![-1]);
    assert_eq!(query_ids(cols.ts.eq(ts_ms(0))), vec![0]);
    assert_eq!(
        query_ids(cols.ts.is_in([ts_ms(0), half_pos, ts_ms(2)])),
        vec![0, 2]
    );
    assert_eq!(
        query_ids(cols.ts.not_in([ts_ms(0), half_pos])),
        vec![-1, 1, 2]
    );

    // Out-of-i64-ns-range filter (year 2500) folds cleanly instead of failing.
    let far_future = ts_ns(16_725_225_600_i128 * 1_000_000_000);
    assert_eq!(query_ids(cols.ts_ns.gt(far_future)), Vec::<i32>::new());
    assert_eq!(query_ids(cols.ts_ns.lt(far_future)), vec![-1, 0, 1, 2, 99]);

    // Time32(ms) sub-millisecond bounds.
    let t_mid = time(0, 0, 0, 2_500_000);
    assert_eq!(query_ids(cols.t.eq(t_mid)), Vec::<i32>::new());
    assert_eq!(query_ids(cols.t.ge(t_mid)), vec![1, 2, 99]);
    assert_eq!(query_ids(cols.t.lt(t_mid)), vec![-1, 0]);

    // Date32 comparison.
    assert_eq!(
        query_ids(cols.d.between(date(2026, 1, 2), date(2026, 1, 4))),
        vec![0, 1, 2]
    );

    // UTC-vs-naive predicate mismatch is rejected at filter compilation time.
    let wrong_tz = par1::row::ColFilter::new(
        par1::row::ColumnTarget::Name("ts".to_string()),
        par1::row::ColumnPred::Eq(ScalarValue::TimestampNanos {
            nanos: 0,
            utc: false,
        }),
    );
    let err = RowReader::<TimedRowUnannotated, _>::open_with(
        bytes.clone(),
        OpenOptions::default(),
        ReadOptions::default().with_filter(wrong_tz),
    )
    .and_then(Iterator::collect::<Result<Vec<_>, _>>);
    assert!(err.is_err());

    // Standalone bloom probe helper agrees on exact vs sub-millisecond TimestampNanos.
    let meta = ParquetReader::open_metadata(&bytes, OpenOptions::default()).unwrap();
    let chunk = meta.parquet_metadata().row_group(0).column(1);
    let offset = usize::try_from(chunk.bloom_filter_offset().unwrap()).unwrap();
    let length = usize::try_from(chunk.bloom_filter_length().unwrap()).unwrap();
    let rg_bloom = Sbbf::from_bytes(&bytes[offset..offset + length]).unwrap();
    let ts_descr = meta.parquet_schema().column(1);
    assert!(
        check_bloom_filter(
            &rg_bloom,
            &ScalarValue::TimestampNanos {
                nanos: 0,
                utc: true
            },
            ts_descr,
        )
        .unwrap()
    );
    assert!(
        !check_bloom_filter(
            &rg_bloom,
            &ScalarValue::TimestampNanos {
                nanos: 500_000,
                utc: true,
            },
            ts_descr,
        )
        .unwrap()
    );
    assert!(
        check_bloom_filter(
            &rg_bloom,
            &ScalarValue::TimestampNanos {
                nanos: 0,
                utc: false,
            },
            ts_descr,
        )
        .is_err()
    );
}
