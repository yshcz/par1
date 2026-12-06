//! Deephaven `airquality` reader benchmark comparing `parquet`'s
//! `ParquetPushDecoder` (`old`) against `par1::arrow::reader::ParquetReader`
//! (`new`).
//!
//! Suites:
//! - `airquality`: original `airquality.zstd.parquet` (823,743 rows, 1 RG,
//!   16 columns, `ZSTD`, 100% `PLAIN`, 12 physical `INT32` -> logical `Int16`
//!   columns, no min/max stats, 0% NULL).
//! - `airquality_v2`: in-memory `parquet` `ArrowWriter` repack using
//!   `DataPageV2`, `LZ4_RAW`, `DELTA_BINARY_PACKED` on `INT64`/timestamp
//!   columns, and `PLAIN` on `Int16` columns.
//!
//! Fetch data first with `./scripts/fetch-bench-data airquality`.

#[path = "common/dataset.rs"]
mod dataset;

use bytes::Bytes;
use dataset::{DatasetBench, Pred, Query, Variant, repack_with_arrow_writer};
use parquet::basic::{Compression, Encoding};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::schema::types::ColumnPath;

const ROWS: usize = 823_743;
const SMALL_IN: &[i16] = &[0, 2, 5, 10];

const I16_COLS: &[&str] = &[
    "pm_1",
    "pm_2_5",
    "pm_10",
    "pm_1_atmosphere",
    "pm_2_5_atmosphere",
    "pm_10_atmosphere",
    "p_0_3",
    "p_0_5",
    "p_1_0",
    "p_2_5",
    "p_5_0",
    "p_10",
];

const DELTA_COLS: &[&str] = &["KafkaOffset", "KafkaTimestamp", "timestamp"];

fn repack_v2(source: &Bytes) -> Bytes {
    let mut builder = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_compression(Compression::LZ4_RAW)
        .set_max_row_group_row_count(Some(262_144))
        .set_data_page_row_count_limit(16_384)
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_statistics_enabled(EnabledStatistics::Page);
    let mut checks = Vec::new();
    for &col in DELTA_COLS {
        builder = builder.set_column_encoding(ColumnPath::from(col), Encoding::DELTA_BINARY_PACKED);
        checks.push((col, Encoding::DELTA_BINARY_PACKED));
    }
    for &col in I16_COLS {
        checks.push((col, Encoding::PLAIN));
    }
    repack_with_arrow_writer(source, builder.build(), &checks)
}

const QUERIES: &[Query] = &[
    // --- airquality (original ZSTD + 100% PLAIN, 12x INT32 -> Int16) ---
    Query {
        variant: Variant::Original,
        name: "aq_full",
        projection: &["*"],
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::Original,
        name: "aq_i16_all",
        projection: I16_COLS,
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::Original,
        name: "aq_i16_filter_only",
        projection: &["KafkaOffset", "timestamp"],
        predicates: &[Pred::GtI16("pm_2_5", 10)],
        expected_rows: 43_444,
    },
    Query {
        variant: Variant::Original,
        name: "aq_i16_filter_out_sel",
        projection: &["pm_2_5", "pm_10", "p_0_3"],
        predicates: &[Pred::GeI16("pm_2_5", 20)],
        expected_rows: 1_000,
    },
    Query {
        variant: Variant::Original,
        name: "aq_i16_filter_out_dense",
        projection: &["pm_1", "pm_2_5", "pm_10"],
        predicates: &[Pred::GeI16("pm_2_5", 3)],
        expected_rows: 467_148,
    },
    Query {
        variant: Variant::Original,
        name: "aq_i16_range",
        projection: &["pm_2_5", "p_0_3", "p_0_5"],
        predicates: &[Pred::BetweenIncI16("p_0_3", 200, 800)],
        expected_rows: 502_571,
    },
    Query {
        variant: Variant::Original,
        name: "aq_i16_small_in",
        projection: &["pm_1", "pm_2_5", "pm_10", "timestamp"],
        predicates: &[Pred::InI16("pm_1", SMALL_IN)],
        expected_rows: 370_073,
    },
    Query {
        variant: Variant::Original,
        name: "aq_composite_wide",
        projection: &["*"],
        predicates: &[
            Pred::GtI16("pm_2_5", 10),
            Pred::GtI16("p_0_3", 500),
            Pred::GeI64("KafkaOffset", 200_000),
        ],
        expected_rows: 38_567,
    },
    // --- airquality_v2 (LZ4_RAW + DELTA_BINARY_PACKED + PLAIN Int16) ---
    Query {
        variant: Variant::V2,
        name: "aq_v2_full",
        projection: &["*"],
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::V2,
        name: "aq_v2_delta_full",
        projection: DELTA_COLS,
        predicates: &[],
        expected_rows: ROWS,
    },
    Query {
        variant: Variant::V2,
        name: "aq_v2_delta_sel",
        projection: &["KafkaOffset", "timestamp", "pm_2_5"],
        predicates: &[Pred::GeI16("pm_2_5", 20)],
        expected_rows: 1_000,
    },
    Query {
        variant: Variant::V2,
        name: "aq_v2_i16_filter_out",
        projection: &["pm_2_5", "pm_10", "p_0_3"],
        predicates: &[Pred::GeI16("pm_2_5", 20)],
        expected_rows: 1_000,
    },
    Query {
        variant: Variant::V2,
        name: "aq_v2_i16_small_in",
        projection: &["pm_1", "pm_2_5", "timestamp"],
        predicates: &[Pred::InI16("pm_1", SMALL_IN)],
        expected_rows: 370_073,
    },
];

const BENCH: DatasetBench = DatasetBench {
    dataset: "airquality",
    v2_suite: "airquality_v2",
    env_var: "PAR1_AIRQUALITY_FILE",
    rel_path: "airquality/airquality.zstd.parquet",
    repack_v2,
    queries: QUERIES,
};

fn main() {
    dataset::run_main(&BENCH);
}
