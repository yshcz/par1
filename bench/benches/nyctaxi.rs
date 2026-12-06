//! NYC TLC Yellow Taxi reader benchmark comparing `parquet`'s
//! `ParquetPushDecoder` (`old`) against `par1::arrow::reader::ParquetReader`
//! (`new`).
//!
//! Suites:
//! - `nyctaxi`: original `yellow_tripdata_2023-11.parquet` (3,339,715 rows,
//!   4 RGs, 19 columns, `ZSTD`, 10 small `RLE_DICTIONARY` columns including
//!   1-bit `store_and_fwd_flag`, 9 `DOUBLE`, 2 `Timestamp` with `PLAIN`
//!   fallback, no min/max stats, ~4% NULL).
//! - `nyctaxi_v2`: in-memory `parquet` `ArrowWriter` repack using
//!   `DataPageV2`, `LZ4_RAW`, `RLE_DICTIONARY` on the 10 low-cardinality
//!   columns, `DELTA_BINARY_PACKED` on timestamps and location IDs, and
//!   `BYTE_STREAM_SPLIT` on high-cardinality `DOUBLE` columns.
//!
//! Fetch data first with `./scripts/fetch-bench-data nyctaxi`.

#[path = "common/dataset.rs"]
mod dataset;

use bytes::Bytes;
use dataset::{DatasetBench, Pred, Query, Variant, repack_with_arrow_writer};
use parquet::basic::{Compression, Encoding};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::schema::types::ColumnPath;

const ROWS: usize = 3_339_715;
const PAYMENT_IN: &[i64] = &[2, 3, 4];

// 2023-11-10T00:00:00Z .. 2023-11-16T00:00:00Z in microseconds (~21% of month).
const TS_LO: i64 = 1_699_574_400_000_000;
const TS_HI: i64 = 1_700_092_800_000_000;

const SMALL_DICT_COLS: &[&str] = &[
    "VendorID",
    "passenger_count",
    "RatecodeID",
    "store_and_fwd_flag",
    "payment_type",
    "extra",
    "mta_tax",
    "improvement_surcharge",
    "congestion_surcharge",
    "Airport_fee",
];

const DELTA_COLS: &[&str] = &[
    "tpep_pickup_datetime",
    "tpep_dropoff_datetime",
    "PULocationID",
    "DOLocationID",
];

const BSS_COLS: &[&str] = &[
    "trip_distance",
    "fare_amount",
    "tip_amount",
    "tolls_amount",
    "total_amount",
];

fn repack_v2(source: &Bytes) -> Bytes {
    let mut builder = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::LZ4_RAW)
        .set_max_row_group_row_count(Some(524_288))
        .set_data_page_row_count_limit(32_768)
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_statistics_enabled(EnabledStatistics::Page);
    let mut checks = Vec::new();
    for &col in SMALL_DICT_COLS {
        builder = builder.set_column_dictionary_enabled(ColumnPath::from(col), true);
        checks.push((col, Encoding::RLE_DICTIONARY));
    }
    for &col in DELTA_COLS {
        builder = builder.set_column_encoding(ColumnPath::from(col), Encoding::DELTA_BINARY_PACKED);
        checks.push((col, Encoding::DELTA_BINARY_PACKED));
    }
    for &col in BSS_COLS {
        builder = builder.set_column_encoding(ColumnPath::from(col), Encoding::BYTE_STREAM_SPLIT);
        checks.push((col, Encoding::BYTE_STREAM_SPLIT));
    }
    repack_with_arrow_writer(source, builder.build(), &checks)
}

const QUERIES: &[Query] = &[
    // --- nyctaxi (original ZSTD + small RLE_DICTIONARY + DOUBLE + ~4% NULL) ---
    Query {
        variant: Variant::Original,
        name: "taxi_full",
        projection: &["*"],
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::Original,
        name: "taxi_small_dict_all",
        projection: SMALL_DICT_COLS,
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::Original,
        name: "taxi_flag_1bit_sel",
        projection: &["VendorID", "total_amount"],
        predicates: &[Pred::EqStr("store_and_fwd_flag", "Y")],
        expected_rows: 14_080,
    },
    Query {
        variant: Variant::Original,
        name: "taxi_flag_1bit_dense",
        projection: &["store_and_fwd_flag", "payment_type", "total_amount"],
        predicates: &[Pred::EqStr("store_and_fwd_flag", "N")],
        expected_rows: 3_192_960,
    },
    Query {
        variant: Variant::Original,
        name: "taxi_vendor_eq",
        projection: &["tpep_pickup_datetime", "PULocationID", "total_amount"],
        predicates: &[Pred::EqI32("VendorID", 1)],
        expected_rows: 851_444,
    },
    Query {
        variant: Variant::Original,
        name: "taxi_payment_in",
        projection: &["payment_type", "fare_amount", "tip_amount", "total_amount"],
        predicates: &[Pred::InI64("payment_type", PAYMENT_IN)],
        expected_rows: 576_858,
    },
    Query {
        variant: Variant::Original,
        name: "taxi_passenger_null",
        projection: &["passenger_count", "trip_distance", "total_amount"],
        predicates: &[Pred::GeI64("passenger_count", 3)],
        expected_rows: 242_979,
    },
    Query {
        variant: Variant::Original,
        name: "taxi_double_gt",
        projection: &["trip_distance", "fare_amount", "tip_amount", "total_amount"],
        predicates: &[Pred::GtF64("total_amount", 50.0)],
        expected_rows: 407_333,
    },
    Query {
        variant: Variant::Original,
        name: "taxi_ts_range",
        projection: &["tpep_pickup_datetime", "PULocationID", "total_amount"],
        predicates: &[Pred::RangeTsMicros("tpep_pickup_datetime", TS_LO, TS_HI)],
        expected_rows: 705_550,
    },
    Query {
        variant: Variant::Original,
        name: "taxi_composite",
        projection: &[
            "VendorID",
            "tpep_pickup_datetime",
            "PULocationID",
            "DOLocationID",
            "trip_distance",
            "total_amount",
        ],
        // Ordered from cheapest/most selective dictionary predicates first.
        predicates: &[
            Pred::GtF64("Airport_fee", 0.0),
            Pred::EqI32("VendorID", 2),
            Pred::EqI64("payment_type", 1),
            Pred::GtF64("trip_distance", 10.0),
        ],
        expected_rows: 116_218,
    },
    // --- nyctaxi_v2 (LZ4_RAW + DELTA_BINARY_PACKED + BYTE_STREAM_SPLIT) ---
    Query {
        variant: Variant::V2,
        name: "taxi_v2_full",
        projection: &["*"],
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::V2,
        name: "taxi_v2_small_dict_all",
        projection: SMALL_DICT_COLS,
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::V2,
        name: "taxi_v2_bss_full",
        projection: BSS_COLS,
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::V2,
        name: "taxi_v2_delta_full",
        projection: DELTA_COLS,
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::V2,
        name: "taxi_v2_bss_delta_sel",
        projection: &[
            "tpep_pickup_datetime",
            "PULocationID",
            "trip_distance",
            "total_amount",
        ],
        predicates: &[Pred::InI64("payment_type", PAYMENT_IN)],
        expected_rows: 576_858,
    },
    Query {
        variant: Variant::V2,
        name: "taxi_v2_bss_delta_sparse",
        projection: &[
            "tpep_pickup_datetime",
            "trip_distance",
            "fare_amount",
            "total_amount",
        ],
        predicates: &[Pred::EqStr("store_and_fwd_flag", "Y")],
        expected_rows: 14_080,
    },
];

const BENCH: DatasetBench = DatasetBench {
    dataset: "nyctaxi",
    v2_suite: "nyctaxi_v2",
    env_var: "PAR1_NYCTAXI_FILE",
    rel_path: "nyctaxi/yellow_tripdata_2023-11.parquet",
    repack_v2,
    queries: QUERIES,
};

fn main() {
    dataset::run_main(&BENCH);
}
