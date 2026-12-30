//! Differential SQL and edge-case fixture test suite for DataFusion Parquet formats.
//!
//! Compares DataFusion's built-in `ParquetFormat` (reference, `pushdown_filters = false`)
//! against `par1-datafusion`'s `Par1Format` (candidate, registered via
//! [`par1_datafusion::register_par1`]).
//!
//! Every test builds deterministic in-memory Parquet fixtures and verifies
//! row-for-row canonical output equivalence (schema, row count, and sorted or
//! ordered cell formatting) across:
//! - Schema evolution (missing columns, extra columns, column reordering,
//!   numeric/decimal widening, struct field evolution + filter pushdown)
//! - SQL three-valued NULL logic, `IS [NOT] DISTINCT FROM`, `NOT IN (..., NULL)`,
//!   `LIKE`/`NOT LIKE` with `\` escapes, `ILIKE`, and string UDFs
//! - Floating-point edge cases (`NaN`, `-0.0`, `+0.0`, `Float16`, `+/-Infinity`)
//! - Timestamps and timezones (naive, UTC, DST-observing IANA timezone),
//!   decimals, `UInt64 > i64::MAX`, and nested `Struct`/`List`/`Map`
//! - Empty and 0-row-group files, all-null columns, dictionary-only and
//!   dictionary-fallback pages, Page Index vs non-Page-Index files, multi-RG
//!   `FileRange` midpoint/start-offset splits, reverse scan & TopK
//!   `NULLS FIRST`/`NULLS LAST`, HashJoin dynamic filters, `LIMIT 0` and
//!   early stream cancellation, and `COPY TO` / `INSERT INTO` roundtrips.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::util::display::{ArrayFormatter, FormatOptions};
use arrow_array::builder::{Int32Builder, ListBuilder, MapBuilder, StringBuilder};
use arrow_array::types::Float16Type;
use arrow_array::{
    Array, ArrowPrimitiveType, Date32Array, Decimal128Array, Float16Array, Float32Array,
    Float64Array, Int32Array, Int64Array, RecordBatch, StringArray, StructArray,
    Time64MicrosecondArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt64Array, new_null_array,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Fields, Schema, SchemaRef, TimeUnit};
use bytes::Bytes;
use datafusion::common::parquet_config::RowGroupRangeAssignment;
use datafusion::datasource::file_format::FileFormat;
use datafusion::datasource::listing::{
    ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::prelude::{SessionConfig, SessionContext};
use futures::TryStreamExt;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use object_store::{ObjectStore, ObjectStoreExt, PutPayload};
use parquet::arrow::ArrowWriter;
use parquet::file::metadata::SortingColumn;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use url::Url;

type F16 = <Float16Type as ArrowPrimitiveType>::Native;

const MEM_SCHEME_URL: &str = "mem://diff";

/// Registers `par1-datafusion`'s `Par1FormatFactory` on the candidate
/// DataFusion [`SessionState`].
fn register_candidate_format(state: &mut SessionState) {
    par1_datafusion::register_par1(state).expect("register par1 format");
}

#[derive(Clone, Debug)]
struct HarnessConfig {
    target_partitions: usize,
    repartition_file_min_size: usize,
    row_group_range_assignment: RowGroupRangeAssignment,
    schema_force_view_types: bool,
    binary_as_string: bool,
    enable_page_index: bool,
    pruning: bool,
    bloom_filter_on_read: bool,
    /// Disable Parquet metadata/page/bloom pruning on the reference context
    /// so reference output reflects unpruned DataFusion SQL evaluation
    /// (avoids DataFusion 56.0.0's own float NaN/signed-zero pruning bugs).
    ref_disable_pruning: bool,
    batch_size: usize,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            target_partitions: 2,
            repartition_file_min_size: 10 * 1024 * 1024,
            row_group_range_assignment: RowGroupRangeAssignment::Midpoint,
            schema_force_view_types: true,
            binary_as_string: false,
            enable_page_index: true,
            pruning: true,
            bloom_filter_on_read: true,
            ref_disable_pruning: false,
            batch_size: 128,
        }
    }
}

struct DiffHarness {
    ref_store: Arc<InMemory>,
    cand_store: Arc<InMemory>,
    ref_ctx: SessionContext,
    cand_ctx: SessionContext,
}

impl DiffHarness {
    fn new(cfg: HarnessConfig) -> Self {
        let ref_store = Arc::new(InMemory::new());
        let cand_store = Arc::new(InMemory::new());
        let ref_ctx = build_ctx(&cfg, false, Arc::clone(&ref_store), false);
        let cand_ctx = build_ctx(&cfg, true, Arc::clone(&cand_store), true);
        Self {
            ref_store,
            cand_store,
            ref_ctx,
            cand_ctx,
        }
    }

    async fn put_file(&self, path: &str, bytes: Bytes) {
        let obj_path = ObjectPath::from(path);
        self.ref_store
            .put(&obj_path, PutPayload::from_bytes(bytes.clone()))
            .await
            .expect("put file to ref_store");
        self.cand_store
            .put(&obj_path, PutPayload::from_bytes(bytes))
            .await
            .expect("put file to cand_store");
    }

    async fn register_external_table(&self, name: &str, path: &str) {
        let sql = format!(
            "CREATE EXTERNAL TABLE {name} STORED AS PARQUET LOCATION '{MEM_SCHEME_URL}/{path}'"
        );
        self.ref_ctx
            .sql(&sql)
            .await
            .expect("ref CREATE EXTERNAL TABLE")
            .collect()
            .await
            .expect("ref collect DDL");
        self.cand_ctx
            .sql(&sql)
            .await
            .expect("cand CREATE EXTERNAL TABLE")
            .collect()
            .await
            .expect("cand collect DDL");
    }

    fn register_listing_table_with_schema(&self, name: &str, path: &str, schema: SchemaRef) {
        register_listing_table(&self.ref_ctx, name, path, Arc::clone(&schema));
        register_listing_table(&self.cand_ctx, name, path, schema);
    }

    async fn assert_sql_eq(&self, sql: &str) {
        let (ref_schema, mut ref_rows) = run_canonical(&self.ref_ctx, sql).await;
        let (cand_schema, mut cand_rows) = run_canonical(&self.cand_ctx, sql).await;
        assert_eq!(ref_schema, cand_schema, "schema mismatch for SQL:\n  {sql}");
        ref_rows.sort();
        cand_rows.sort();
        assert_rows_eq(sql, &ref_rows, &cand_rows);
    }

    async fn assert_sql_ordered_eq(&self, sql: &str) {
        let (ref_schema, ref_rows) = run_canonical(&self.ref_ctx, sql).await;
        let (cand_schema, cand_rows) = run_canonical(&self.cand_ctx, sql).await;
        assert_eq!(
            ref_schema, cand_schema,
            "schema mismatch for ordered SQL:\n  {sql}"
        );
        assert_rows_eq(sql, &ref_rows, &cand_rows);
    }

    async fn assert_sql_row_count(&self, sql: &str, expected: usize) {
        let (ref_schema, ref_rows) = run_canonical(&self.ref_ctx, sql).await;
        let (cand_schema, cand_rows) = run_canonical(&self.cand_ctx, sql).await;
        assert_eq!(ref_schema, cand_schema, "schema mismatch for SQL:\n  {sql}");
        assert_eq!(
            ref_rows.len(),
            expected,
            "reference row count mismatch for SQL:\n  {sql}"
        );
        assert_eq!(
            cand_rows.len(),
            expected,
            "candidate row count mismatch for SQL:\n  {sql}"
        );
    }
}

fn build_ctx(
    cfg: &HarnessConfig,
    pushdown: bool,
    store: Arc<InMemory>,
    is_candidate: bool,
) -> SessionContext {
    let mut sc = SessionConfig::new()
        .with_target_partitions(cfg.target_partitions)
        .with_batch_size(cfg.batch_size)
        .with_repartition_file_scans(true)
        .with_repartition_file_min_size(cfg.repartition_file_min_size);
    {
        let pq = &mut sc.options_mut().execution.parquet;
        pq.pushdown_filters = pushdown;
        pq.reorder_filters = pushdown;
        pq.schema_force_view_types = cfg.schema_force_view_types;
        pq.binary_as_string = cfg.binary_as_string;
        pq.enable_page_index = cfg.enable_page_index && (is_candidate || !cfg.ref_disable_pruning);
        pq.pruning = cfg.pruning && (is_candidate || !cfg.ref_disable_pruning);
        pq.bloom_filter_on_read =
            cfg.bloom_filter_on_read && (is_candidate || !cfg.ref_disable_pruning);
        pq.row_group_range_assignment = cfg.row_group_range_assignment;
    }

    let runtime = RuntimeEnvBuilder::new()
        .build_arc()
        .expect("build RuntimeEnv");
    let url = Url::parse(MEM_SCHEME_URL).expect("valid mem URL");
    runtime.register_object_store(&url, store as Arc<dyn ObjectStore>);

    let mut state = SessionStateBuilder::new()
        .with_config(sc)
        .with_runtime_env(runtime)
        .with_default_features()
        .build();
    if is_candidate {
        register_candidate_format(&mut state);
    }
    SessionContext::new_with_state(state)
}

fn active_parquet_format(ctx: &SessionContext) -> Arc<dyn FileFormat> {
    let state = ctx.state();
    let factory = state
        .get_file_format_factory("parquet")
        .expect("parquet FileFormatFactory must be registered");
    factory
        .create(&state, &HashMap::new())
        .expect("create active Parquet FileFormat")
}

fn register_listing_table(ctx: &SessionContext, name: &str, path: &str, schema: SchemaRef) {
    let format = active_parquet_format(ctx);
    let url = ListingTableUrl::parse(format!("{MEM_SCHEME_URL}/{path}")).expect("valid table URL");
    let opts = ListingOptions::new(format).with_file_extension(".parquet");
    let config = ListingTableConfig::new(url)
        .with_listing_options(opts)
        .with_schema(schema);
    let table = ListingTable::try_new(config).expect("build ListingTable");
    ctx.register_table(name, Arc::new(table))
        .expect("register ListingTable");
}

async fn run_canonical(
    ctx: &SessionContext,
    sql: &str,
) -> (Vec<(String, DataType)>, Vec<Vec<String>>) {
    let df = ctx
        .sql(sql)
        .await
        .unwrap_or_else(|e| panic!("plan failed for SQL `{sql}`: {e}"));
    let expected_schema: Vec<(String, DataType)> = df
        .schema()
        .fields()
        .iter()
        .map(|f| (f.name().clone(), f.data_type().clone()))
        .collect();
    let batches = df
        .collect()
        .await
        .unwrap_or_else(|e| panic!("collect failed for SQL `{sql}`: {e}"));
    let mut rows = Vec::new();
    for batch in &batches {
        let formatters: Vec<_> = batch
            .columns()
            .iter()
            .map(|c| make_column_formatter(c.as_ref()))
            .collect();
        for row_idx in 0..batch.num_rows() {
            let row = formatters.iter().map(|fmt| fmt(row_idx)).collect();
            rows.push(row);
        }
    }
    (expected_schema, rows)
}

fn make_column_formatter<'a>(array: &'a dyn Array) -> Box<dyn Fn(usize) -> String + 'a> {
    match array.data_type() {
        DataType::Float16 => {
            let arr = array.as_any().downcast_ref::<Float16Array>().unwrap();
            Box::new(move |i| {
                if arr.is_null(i) {
                    "<NULL>".to_owned()
                } else {
                    let v = arr.value(i);
                    if v.is_nan() {
                        "NaN".to_owned()
                    } else if v.to_f32() == 0.0 {
                        "0.0".to_owned()
                    } else {
                        format!("{v}")
                    }
                }
            })
        }
        DataType::Float32 => {
            let arr = array.as_any().downcast_ref::<Float32Array>().unwrap();
            Box::new(move |i| {
                if arr.is_null(i) {
                    "<NULL>".to_owned()
                } else {
                    let v = arr.value(i);
                    if v.is_nan() {
                        "NaN".to_owned()
                    } else if v == 0.0 {
                        "0.0".to_owned()
                    } else {
                        format!("{v}")
                    }
                }
            })
        }
        DataType::Float64 => {
            let arr = array.as_any().downcast_ref::<Float64Array>().unwrap();
            Box::new(move |i| {
                if arr.is_null(i) {
                    "<NULL>".to_owned()
                } else {
                    let v = arr.value(i);
                    if v.is_nan() {
                        "NaN".to_owned()
                    } else if v == 0.0 {
                        "0.0".to_owned()
                    } else {
                        format!("{v}")
                    }
                }
            })
        }
        _ => {
            let opts = FormatOptions::default().with_null("<NULL>");
            let formatter =
                ArrayFormatter::try_new(array, &opts).expect("build Arrow ArrayFormatter");
            Box::new(move |i| formatter.value(i).to_string())
        }
    }
}

fn assert_rows_eq(sql: &str, reference: &[Vec<String>], candidate: &[Vec<String>]) {
    if reference == candidate {
        return;
    }
    let first_diff = reference
        .iter()
        .zip(candidate.iter())
        .enumerate()
        .find(|(_, (a, b))| a != b);
    panic!(
        "row mismatch for SQL:\n  {sql}\n  ref_rows={}, cand_rows={}\n  first_diff={first_diff:?}\n  ref_sample={:?}\n  cand_sample={:?}",
        reference.len(),
        candidate.len(),
        &reference[..reference.len().min(5)],
        &candidate[..candidate.len().min(5)],
    );
}

fn write_parquet_bytes(
    schema: SchemaRef,
    batches: &[RecordBatch],
    props: WriterProperties,
) -> Bytes {
    let mut buf = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut buf, schema, Some(props)).expect("init ArrowWriter");
    for batch in batches {
        writer.write(batch).expect("write batch");
    }
    writer.close().expect("close ArrowWriter");
    Bytes::from(buf)
}

fn default_writer_props() -> WriterProperties {
    WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .build()
}

// ---------------------------------------------------------------------------
// 1. Schema evolution & filter-pushdown adaptation regressions
// ---------------------------------------------------------------------------

#[tokio::test]
async fn schema_evolution_missing_extra_reordered_widened_and_struct() {
    let harness = DiffHarness::new(HarnessConfig::default());

    // File A: narrow types (val: Int32, dec: Decimal(10,2), info: Struct{x: Int32, tag: Utf8}),
    // missing `extra_col` and missing struct field `info.y`.
    let info_a_fields = Fields::from(vec![
        Field::new("x", DataType::Int32, true),
        Field::new("tag", DataType::Utf8, true),
    ]);
    let schema_a = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, true),
        Field::new("dec", DataType::Decimal128(10, 2), true),
        Field::new("info", DataType::Struct(info_a_fields.clone()), true),
    ]));
    let info_a = StructArray::try_new(
        info_a_fields,
        vec![
            Arc::new(Int32Array::from(vec![Some(10), Some(60), None, Some(20)])),
            Arc::new(StringArray::from(vec![
                Some("alpha"),
                Some("beta"),
                Some("apricot"),
                None,
            ])),
        ],
        Some(NullBuffer::from(vec![true, true, true, true])),
    )
    .unwrap();
    let batch_a = RecordBatch::try_new(
        Arc::clone(&schema_a),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(Int32Array::from(vec![Some(10), Some(200), None, Some(-5)])),
            Arc::new(
                Decimal128Array::from(vec![Some(500), Some(1500), None, Some(1234)])
                    .with_precision_and_scale(10, 2)
                    .unwrap(),
            ),
            Arc::new(info_a),
        ],
    )
    .unwrap();
    harness
        .put_file(
            "evo/file_a.parquet",
            write_parquet_bytes(schema_a, &[batch_a], default_writer_props()),
        )
        .await;

    // File B: reordered columns, widened types (val: Int64 with values > i32::MAX,
    // dec: Decimal(18,2), info: Struct{y: Utf8, x: Int64, tag: Utf8}), plus extra unprojected column.
    let info_b_fields = Fields::from(vec![
        Field::new("y", DataType::Utf8, true),
        Field::new("x", DataType::Int64, true),
        Field::new("tag", DataType::Utf8, true),
    ]);
    let schema_b = Arc::new(Schema::new(vec![
        Field::new("extra_col", DataType::Utf8, true),
        Field::new("val", DataType::Int64, true),
        Field::new("id", DataType::Int32, false),
        Field::new("dec", DataType::Decimal128(18, 2), true),
        Field::new("info", DataType::Struct(info_b_fields.clone()), true),
        Field::new("unused_extra", DataType::Int32, true),
    ]));
    let info_b = StructArray::try_new(
        info_b_fields,
        vec![
            Arc::new(StringArray::from(vec![
                Some("present"),
                None,
                Some("other"),
                Some("present"),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(20),
                Some(5_000_000_000),
                Some(75),
                None,
            ])),
            Arc::new(StringArray::from(vec![
                Some("almond"),
                Some("berry"),
                Some("apple"),
                Some("cherry"),
            ])),
        ],
        Some(NullBuffer::from(vec![true, true, true, false])),
    )
    .unwrap();
    let batch_b = RecordBatch::try_new(
        Arc::clone(&schema_b),
        vec![
            Arc::new(StringArray::from(vec![
                Some("hi"),
                Some("b"),
                None,
                Some("hi"),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(5_000_000_000),
                Some(150),
                Some(10),
                None,
            ])),
            Arc::new(Int32Array::from(vec![5, 6, 7, 8])),
            Arc::new(
                Decimal128Array::from(vec![Some(99_999_999), Some(1235), Some(100), None])
                    .with_precision_and_scale(18, 2)
                    .unwrap(),
            ),
            Arc::new(info_b),
            Arc::new(Int32Array::from(vec![
                Some(99),
                Some(98),
                Some(97),
                Some(96),
            ])),
        ],
    )
    .unwrap();
    harness
        .put_file(
            "evo/file_b.parquet",
            write_parquet_bytes(schema_b, &[batch_b], default_writer_props()),
        )
        .await;

    // File C: missing `dec` and `info` altogether.
    let schema_c = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int32, true),
        Field::new("extra_col", DataType::Utf8, true),
    ]));
    let batch_c = RecordBatch::try_new(
        Arc::clone(&schema_c),
        vec![
            Arc::new(Int32Array::from(vec![9, 10])),
            Arc::new(Int32Array::from(vec![Some(250), Some(10)])),
            Arc::new(StringArray::from(vec![Some("b"), None])),
        ],
    )
    .unwrap();
    harness
        .put_file(
            "evo/file_c.parquet",
            write_parquet_bytes(schema_c, &[batch_c], default_writer_props()),
        )
        .await;

    // Unified table schema exposing all evolved fields.
    let unified_info_fields = Fields::from(vec![
        Field::new("x", DataType::Int64, true),
        Field::new("y", DataType::Utf8, true),
        Field::new("tag", DataType::Utf8, true),
    ]);
    let unified_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("val", DataType::Int64, true),
        Field::new("dec", DataType::Decimal128(18, 2), true),
        Field::new("extra_col", DataType::Utf8, true),
        Field::new("info", DataType::Struct(unified_info_fields), true),
    ]));
    harness.register_listing_table_with_schema("evo", "evo/", unified_schema);

    // Every query exercises filter pushdown under schema adaptation so no
    // conjunct reported as pushed down may silently drop after physical rewrite.
    let queries = [
        "SELECT id, val, dec, extra_col FROM evo",
        "SELECT id, extra_col FROM evo WHERE extra_col = 'hi'",
        "SELECT id, extra_col FROM evo WHERE extra_col IS NULL",
        "SELECT id, extra_col FROM evo WHERE extra_col IS NOT NULL",
        "SELECT id, extra_col FROM evo WHERE extra_col IS DISTINCT FROM 'hi'",
        "SELECT id, val FROM evo WHERE val > 100",
        "SELECT id, val FROM evo WHERE val = 5000000000",
        "SELECT id, val FROM evo WHERE val IN (10, 5000000000)",
        "SELECT id, dec FROM evo WHERE dec > CAST(12.34 AS DECIMAL(18, 2))",
        "SELECT id, dec FROM evo WHERE dec IS NULL",
        "SELECT id, info['x'] FROM evo WHERE info['x'] > 50",
        "SELECT id, info['x'], extra_col FROM evo WHERE info['x'] = 10 AND extra_col IS NULL",
        "SELECT id, info['y'] FROM evo WHERE info['y'] = 'present'",
        "SELECT id, info['tag'] FROM evo WHERE info['tag'] LIKE 'a%'",
        "SELECT id FROM evo WHERE val > 10 AND (extra_col = 'b' OR info['x'] = 20)",
        "SELECT COUNT(*) FROM evo WHERE extra_col = 'b' OR info['x'] > 50",
    ];

    for sql in queries {
        harness.assert_sql_eq(sql).await;
    }
}

// ---------------------------------------------------------------------------
// 2. SQL 3VL NULLs, IS [NOT] DISTINCT FROM, NOT IN, LIKE escapes & ILIKE
// ---------------------------------------------------------------------------

#[tokio::test]
async fn sql_3vl_nulls_distinct_not_in_and_like_escapes() {
    let harness = DiffHarness::new(HarnessConfig::default());

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("n", DataType::Int32, true),
        Field::new("s", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])),
            Arc::new(Int32Array::from(vec![
                Some(1),
                Some(2),
                Some(3),
                None,
                Some(1),
                None,
                Some(10),
                Some(20),
                Some(-5),
                Some(0),
                None,
            ])),
            Arc::new(StringArray::from(vec![
                Some("a%b"),
                Some("aXb"),
                Some("a_b"),
                Some(r"a\b"),
                Some(r"trailing\"),
                Some("100%"),
                Some("Google"),
                Some("google"),
                Some("GOOGLE"),
                Some("서울_강남"),
                None,
            ])),
        ],
    )
    .unwrap();
    harness
        .put_file(
            "sql3vl/data.parquet",
            write_parquet_bytes(schema, &[batch], default_writer_props()),
        )
        .await;
    harness
        .register_external_table("t3vl", "sql3vl/data.parquet")
        .await;

    let queries = [
        // 3VL comparisons and NOT inversion
        "SELECT id, n FROM t3vl WHERE n = 1",
        "SELECT id, n FROM t3vl WHERE n <> 1",
        "SELECT id, n FROM t3vl WHERE NOT (n = 1)",
        "SELECT id, n FROM t3vl WHERE NOT (n <> 1)",
        "SELECT id, n FROM t3vl WHERE n = NULL",
        "SELECT id, n FROM t3vl WHERE n <> NULL",
        // IS NULL / IS NOT NULL / IS [NOT] DISTINCT FROM
        "SELECT id, n FROM t3vl WHERE n IS NULL",
        "SELECT id, n FROM t3vl WHERE n IS NOT NULL",
        "SELECT id, n FROM t3vl WHERE n IS DISTINCT FROM 1",
        "SELECT id, n FROM t3vl WHERE n IS NOT DISTINCT FROM 1",
        "SELECT id, n FROM t3vl WHERE n IS DISTINCT FROM NULL",
        "SELECT id, n FROM t3vl WHERE n IS NOT DISTINCT FROM NULL",
        "SELECT id, n FROM t3vl WHERE n IS NULL OR n = 1",
        "SELECT id, n FROM t3vl WHERE n IS NULL OR n > 10",
        // IN / NOT IN with NULLs (SQL 3VL)
        "SELECT id, n FROM t3vl WHERE n IN (1, 2, NULL)",
        "SELECT id, n FROM t3vl WHERE n NOT IN (1, 2)",
        "SELECT id, n FROM t3vl WHERE n NOT IN (1, 2, NULL)",
        "SELECT id, n FROM t3vl WHERE NOT (n IN (1, 2, NULL))",
        // LIKE / NOT LIKE with default backslash escape semantics & UTF-8
        r"SELECT id, s FROM t3vl WHERE s LIKE 'a\%b'",
        r"SELECT id, s FROM t3vl WHERE s NOT LIKE 'a\%b'",
        r"SELECT id, s FROM t3vl WHERE s LIKE 'a\_b'",
        r"SELECT id, s FROM t3vl WHERE s LIKE 'a\\b'",
        r"SELECT id, s FROM t3vl WHERE s LIKE '%trailing\\'",
        r"SELECT id, s FROM t3vl WHERE s LIKE '100\%'",
        "SELECT id, s FROM t3vl WHERE s LIKE '%서울%'",
        "SELECT id, s FROM t3vl WHERE s LIKE 'a_b'",
        // ILIKE / NOT ILIKE
        "SELECT id, s FROM t3vl WHERE s ILIKE '%google%'",
        "SELECT id, s FROM t3vl WHERE s NOT ILIKE '%google%'",
        // String UDFs
        "SELECT id, s FROM t3vl WHERE starts_with(s, 'a')",
        "SELECT id, s FROM t3vl WHERE ends_with(s, 'b')",
        "SELECT id, s FROM t3vl WHERE contains(s, 'oo')",
        "SELECT id, s FROM t3vl WHERE NOT contains(s, 'oo')",
    ];

    for sql in queries {
        harness.assert_sql_eq(sql).await;
    }
    harness
        .assert_sql_row_count("SELECT id FROM t3vl WHERE n NOT IN (1, 2, NULL)", 0)
        .await;
}

// ---------------------------------------------------------------------------
// 3. Floating-point edge cases: NaN, -0.0, +0.0, Float16, +/-Infinity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn float_nan_signed_zero_float16_and_inf() {
    // Disable pruning on the reference context so reference results match pure
    // unpruned DataFusion SQL semantics (DataFusion 56.0.0's built-in Parquet
    // PruningPredicate/bloom filter drops NaN and -0.0 rows on mixed row groups),
    // while `Par1Format` runs with full pruning, page index, bloom, and pushdown.
    let harness = DiffHarness::new(HarnessConfig {
        ref_disable_pruning: true,
        ..HarnessConfig::default()
    });

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("f16", DataType::Float16, true),
        Field::new("f32", DataType::Float32, true),
        Field::new("f64", DataType::Float64, true),
    ]));

    // Separate row groups isolate -0.0, +0.0, NaN, and Infinity stats so
    // row-group pruning mistakes on signed zero or NaN are caught directly.
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(Float16Array::from(vec![
                Some(F16::from_f32(-0.0)),
                Some(F16::NEG_INFINITY),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(-0.0),
                Some(f32::NEG_INFINITY),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(f64::NEG_INFINITY),
            ])),
        ],
    )
    .unwrap();
    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![3, 4, 5])),
            Arc::new(Float16Array::from(vec![
                Some(F16::from_f32(0.0)),
                Some(F16::from_f32(1.5)),
                Some(F16::INFINITY),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(0.0),
                Some(1.5),
                Some(f32::INFINITY),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(0.0),
                Some(1.5),
                Some(f64::INFINITY),
            ])),
        ],
    )
    .unwrap();
    let rg2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![6, 7, 8, 9])),
            Arc::new(Float16Array::from(vec![
                Some(F16::NAN),
                Some(-F16::NAN),
                None,
                Some(F16::from_f32(42.0)),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(f32::NAN),
                Some(-f32::NAN),
                None,
                Some(42.0),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(f64::NAN),
                Some(-f64::NAN),
                None,
                Some(42.0),
            ])),
        ],
    )
    .unwrap();
    let rg3 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![10, 11])),
            Arc::new(Float16Array::from(vec![Some(F16::NAN), Some(F16::NAN)])),
            Arc::new(Float32Array::from(vec![Some(f32::NAN), Some(f32::NAN)])),
            Arc::new(Float64Array::from(vec![Some(f64::NAN), Some(f64::NAN)])),
        ],
    )
    .unwrap();

    let props_no_bloom = WriterProperties::builder()
        .set_max_row_group_row_count(Some(2))
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(false)
        .build();
    let props_with_bloom = WriterProperties::builder()
        .set_max_row_group_row_count(Some(2))
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(true)
        .build();
    let batches = [rg0, rg1, rg2, rg3];
    harness
        .put_file(
            "floats/data.parquet",
            write_parquet_bytes(Arc::clone(&schema), &batches, props_no_bloom),
        )
        .await;
    harness
        .put_file(
            "floats/data_bloom.parquet",
            write_parquet_bytes(schema, &batches, props_with_bloom),
        )
        .await;
    harness
        .register_external_table("tfloat", "floats/data.parquet")
        .await;
    harness
        .register_external_table("tfloat_bloom", "floats/data_bloom.parquet")
        .await;

    let queries = [
        "SELECT id, f16, f32, f64 FROM tfloat",
        "SELECT id, f64 FROM tfloat WHERE f64 = 0.0",
        "SELECT id, f32 FROM tfloat WHERE f32 = -0.0",
        "SELECT id, f32 FROM tfloat WHERE f32 <> 0.0",
        "SELECT id, f64 FROM tfloat WHERE f64 > -1e308",
        "SELECT id, f64 FROM tfloat WHERE f64 = f64",
        "SELECT id, f64 FROM tfloat WHERE f64 IS DISTINCT FROM 0.0",
        "SELECT id, f32 FROM tfloat WHERE f32 = CAST('NaN' AS FLOAT)",
        "SELECT id, f64 FROM tfloat WHERE f64 = CAST('-Infinity' AS DOUBLE)",
        "SELECT id, f16 FROM tfloat WHERE f16 IS NULL",
        "SELECT id, f16 FROM tfloat WHERE f16 IS NOT NULL",
        "SELECT id, f16 FROM tfloat WHERE CAST(f16 AS FLOAT) = 0.0",
        "SELECT id, f16 FROM tfloat WHERE CAST(f16 AS DOUBLE) > 1.0",
    ];
    for sql in queries {
        harness.assert_sql_eq(sql).await;
    }

    // Row groups mixing one finite/infinite value with `+NaN` (e.g. `[42.0, +NaN]` or
    // `[+Inf, +NaN]`) have Parquet stats `min == max` because Parquet statistics exclude
    // NaN. `Par1Format` must never mark those row groups fully matched or leak `+NaN`.
    harness
        .assert_sql_eq("SELECT id, f64 FROM tfloat WHERE f64 <= 1e308")
        .await;
    harness
        .assert_sql_eq("SELECT id, f64 FROM tfloat WHERE f64 IN (0.0, 42.0)")
        .await;
    harness
        .assert_sql_eq("SELECT id, f64 FROM tfloat WHERE f64 = CAST('Infinity' AS DOUBLE)")
        .await;

    // Both -0.0 (id=1) and +0.0 (id=3) must survive `= 0.0` via stats/page-index.
    harness
        .assert_sql_row_count("SELECT id FROM tfloat WHERE f64 = 0.0", 2)
        .await;

    // `Par1Format` dual-probes +/-0.0 in bloom filters so `-0.0` (id=1) and
    // `+0.0` (id=3) both survive `= 0.0` even when bloom filters are enabled.
    let (_schema, rows) = run_canonical(
        &harness.cand_ctx,
        "SELECT id FROM tfloat_bloom WHERE f64 = 0.0",
    )
    .await;
    assert_eq!(
        rows.len(),
        2,
        "Par1Format must dual-probe +/-0.0 in bloom filters"
    );

    harness
        .assert_sql_ordered_eq("SELECT id, f64 FROM tfloat ORDER BY f64 ASC NULLS FIRST, id ASC")
        .await;
    harness
        .assert_sql_ordered_eq("SELECT id, f64 FROM tfloat ORDER BY f64 DESC NULLS LAST, id ASC")
        .await;
}

// ---------------------------------------------------------------------------
// 4. Timestamps/timezones, decimals, UInt64 > i64::MAX, nested Struct/List/Map
// ---------------------------------------------------------------------------

#[tokio::test]
async fn temporal_decimal_u64_and_nested_types() {
    let harness = DiffHarness::new(HarnessConfig::default());

    let inner_fields = Fields::from(vec![Field::new("c", DataType::Int64, true)]);
    let st_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Utf8, true),
        Field::new("inner", DataType::Struct(inner_fields.clone()), true),
    ]);

    let mut list_builder = ListBuilder::new(Int32Builder::new());
    // row 0: [10, 42]
    list_builder.values().append_value(10);
    list_builder.values().append_value(42);
    list_builder.append(true);
    // row 1: []
    list_builder.append(true);
    // row 2: [null, 42, 7]
    list_builder.values().append_null();
    list_builder.values().append_value(42);
    list_builder.values().append_value(7);
    list_builder.append(true);
    // row 3: NULL list
    list_builder.append(false);
    let lst_arr = list_builder.finish();

    let mut map_builder = MapBuilder::new(None, StringBuilder::new(), Int32Builder::new());
    // row 0: {"k1": 10, "k2": 20}
    map_builder.keys().append_value("k1");
    map_builder.values().append_value(10);
    map_builder.keys().append_value("k2");
    map_builder.values().append_value(20);
    map_builder.append(true).unwrap();
    // row 1: {}
    map_builder.append(true).unwrap();
    // row 2: {"k1": 99}
    map_builder.keys().append_value("k1");
    map_builder.values().append_value(99);
    map_builder.append(true).unwrap();
    // row 3: NULL map
    map_builder.append(false).unwrap();
    let mp_arr = map_builder.finish();

    let inner_arr = StructArray::try_new(
        inner_fields,
        vec![Arc::new(Int64Array::from(vec![
            Some(100),
            Some(200),
            None,
            Some(100),
        ]))],
        Some(NullBuffer::from(vec![true, true, true, false])),
    )
    .unwrap();
    let st_arr = StructArray::try_new(
        st_fields.clone(),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), Some(10), Some(20), None])),
            Arc::new(StringArray::from(vec![
                Some("kilo"),
                Some("lima"),
                Some("kestrel"),
                None,
            ])),
            Arc::new(inner_arr),
        ],
        Some(NullBuffer::from(vec![true, true, true, true])),
    )
    .unwrap();

    // Timestamps spanning US DST spring-forward boundary (2024-03-10 02:00 America/New_York)
    // and winter date (2024-01-15).
    let ts_s_vals = vec![
        Some(1_705_276_800),
        Some(1_710_046_800),
        Some(1_710_054_000),
        None,
    ];
    let ts_ms_vals: Vec<Option<i64>> = ts_s_vals.iter().map(|v| v.map(|s| s * 1_000)).collect();
    let ts_us_vals: Vec<Option<i64>> = ts_s_vals.iter().map(|v| v.map(|s| s * 1_000_000)).collect();
    let ts_ns_vals: Vec<Option<i64>> = ts_s_vals
        .iter()
        .map(|v| v.map(|s| s * 1_000_000_000))
        .collect();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("ts_s", DataType::Timestamp(TimeUnit::Second, None), true),
        Field::new(
            "ts_ms",
            DataType::Timestamp(TimeUnit::Millisecond, None),
            true,
        ),
        Field::new(
            "ts_us",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            true,
        ),
        Field::new(
            "ts_ns",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            true,
        ),
        Field::new(
            "ts_utc_us",
            DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            true,
        ),
        Field::new(
            "ts_ny_us",
            DataType::Timestamp(TimeUnit::Microsecond, Some("America/New_York".into())),
            true,
        ),
        Field::new("d32", DataType::Date32, true),
        Field::new("time_us", DataType::Time64(TimeUnit::Microsecond), true),
        Field::new("dec_small", DataType::Decimal128(9, 2), true),
        Field::new("dec_wide", DataType::Decimal128(38, 6), true),
        Field::new("u64_col", DataType::UInt64, true),
        Field::new("st", DataType::Struct(st_fields), true),
        Field::new("lst", lst_arr.data_type().clone(), true),
        Field::new("mp", mp_arr.data_type().clone(), true),
    ]));

    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(TimestampSecondArray::from(ts_s_vals)),
            Arc::new(TimestampMillisecondArray::from(ts_ms_vals)),
            Arc::new(TimestampMicrosecondArray::from(ts_us_vals.clone())),
            Arc::new(TimestampNanosecondArray::from(ts_ns_vals)),
            Arc::new(TimestampMicrosecondArray::from(ts_us_vals.clone()).with_timezone("UTC")),
            Arc::new(TimestampMicrosecondArray::from(ts_us_vals).with_timezone("America/New_York")),
            Arc::new(Date32Array::from(vec![
                Some(19_737),
                Some(19_792),
                Some(19_793),
                None,
            ])),
            Arc::new(Time64MicrosecondArray::from(vec![
                Some(0),
                Some(3_600_000_000),
                Some(86_399_000_000),
                None,
            ])),
            Arc::new(
                Decimal128Array::from(vec![Some(-1250), Some(0), Some(1055), None])
                    .with_precision_and_scale(9, 2)
                    .unwrap(),
            ),
            Arc::new(
                Decimal128Array::from(vec![
                    Some(-999_999_000_000_i128),
                    Some(123_456_789_012_345_i128),
                    Some(0),
                    None,
                ])
                .with_precision_and_scale(38, 6)
                .unwrap(),
            ),
            Arc::new(UInt64Array::from(vec![
                Some(0),
                Some(i64::MAX as u64),
                Some((i64::MAX as u64) + 1),
                Some(u64::MAX),
            ])),
            Arc::new(st_arr),
            Arc::new(lst_arr),
            Arc::new(mp_arr),
        ],
    )
    .unwrap();

    harness
        .put_file(
            "types/data.parquet",
            write_parquet_bytes(schema, &[batch], default_writer_props()),
        )
        .await;
    harness
        .register_external_table("ttypes", "types/data.parquet")
        .await;

    let queries = [
        "SELECT id, ts_s, ts_ms, ts_us, ts_ns, ts_utc_us, ts_ny_us, d32, time_us FROM ttypes",
        "SELECT id, ts_us FROM ttypes WHERE ts_us >= TIMESTAMP '2024-03-10 05:00:00'",
        "SELECT id, ts_utc_us FROM ttypes WHERE ts_utc_us > TIMESTAMP '2024-01-15 00:00:00Z'",
        "SELECT id, ts_ny_us FROM ttypes WHERE CAST(ts_ny_us AS DATE) = DATE '2024-03-10'",
        "SELECT id, d32 FROM ttypes WHERE d32 >= DATE '2024-03-10'",
        "SELECT id, dec_small FROM ttypes WHERE dec_small > CAST(10.50 AS DECIMAL(9, 2))",
        "SELECT id, dec_small FROM ttypes WHERE dec_small < CAST(0.00 AS DECIMAL(9, 2))",
        "SELECT id, dec_wide FROM ttypes WHERE dec_wide >= CAST(0.000000 AS DECIMAL(38, 6))",
        // UInt64 values strictly above i64::MAX must never wrap to negative signed integers.
        "SELECT id, u64_col FROM ttypes WHERE u64_col > 9223372036854775807",
        "SELECT id, u64_col FROM ttypes WHERE u64_col = 18446744073709551615",
        "SELECT id, u64_col FROM ttypes WHERE u64_col IN (0, 9223372036854775808, 18446744073709551615)",
        // Nested Struct, List, Map
        "SELECT id, st, lst, mp FROM ttypes",
        "SELECT id, st['a'] FROM ttypes WHERE st['a'] > 5",
        "SELECT id, st['inner']['c'] FROM ttypes WHERE st['inner']['c'] = 100",
        "SELECT id, st['b'] FROM ttypes WHERE st['b'] LIKE 'k%'",
        "SELECT id, lst FROM ttypes WHERE array_has(lst, 42)",
        "SELECT id, lst FROM ttypes WHERE cardinality(lst) > 1",
        "SELECT id, mp['k1'] FROM ttypes WHERE mp['k1'] = 10",
    ];
    for sql in queries {
        harness.assert_sql_eq(sql).await;
    }
    harness
        .assert_sql_row_count(
            "SELECT id FROM ttypes WHERE u64_col > 9223372036854775807",
            2,
        )
        .await;
}

// ---------------------------------------------------------------------------
// 5. Empty/0-RG files, all-null columns, dict fallback, Page Index modes
// ---------------------------------------------------------------------------

#[tokio::test]
async fn empty_zero_rg_all_null_dict_fallback_and_page_index() {
    let harness = DiffHarness::new(HarnessConfig::default());

    let simple_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("all_null", DataType::Int32, true),
        Field::new("tag", DataType::Utf8, true),
    ]));

    // 0-row-group Parquet file (close immediately without writing any batch).
    harness
        .put_file(
            "empty/zero_rg.parquet",
            write_parquet_bytes(Arc::clone(&simple_schema), &[], default_writer_props()),
        )
        .await;
    harness
        .register_external_table("t_zero_rg", "empty/zero_rg.parquet")
        .await;

    // 0-row batch Parquet file.
    let empty_batch = RecordBatch::new_empty(Arc::clone(&simple_schema));
    harness
        .put_file(
            "empty/empty_batch.parquet",
            write_parquet_bytes(
                Arc::clone(&simple_schema),
                &[empty_batch],
                default_writer_props(),
            ),
        )
        .await;
    harness
        .register_external_table("t_empty_batch", "empty/empty_batch.parquet")
        .await;

    // All-null column file.
    let all_null_batch = RecordBatch::try_new(
        Arc::clone(&simple_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            new_null_array(&DataType::Int32, 5),
            new_null_array(&DataType::Utf8, 5),
        ],
    )
    .unwrap();
    harness
        .put_file(
            "allnull/data.parquet",
            write_parquet_bytes(
                Arc::clone(&simple_schema),
                &[all_null_batch],
                default_writer_props(),
            ),
        )
        .await;
    harness
        .register_external_table("t_all_null", "allnull/data.parquet")
        .await;

    // Dictionary-only low-cardinality column + dictionary-fallback high-cardinality column
    // (small dictionary_page_size_limit forces mid-row-group fallback to PLAIN).
    let dict_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("low_card", DataType::Utf8, true),
        Field::new("fallback_str", DataType::Utf8, true),
    ]));
    let n = 600i32;
    let low_card: Vec<Option<String>> = (0..n)
        .map(|i| {
            if i % 15 == 0 {
                None
            } else {
                Some(format!("cat_{}", i % 4))
            }
        })
        .collect();
    let fallback_str: Vec<Option<String>> = (0..n)
        .map(|i| {
            if i % 25 == 0 {
                None
            } else {
                Some(format!("unique_payload_value_{i:06}_suffix"))
            }
        })
        .collect();
    let dict_batch = RecordBatch::try_new(
        Arc::clone(&dict_schema),
        vec![
            Arc::new(Int32Array::from_iter_values(0..n)),
            Arc::new(StringArray::from(low_card)),
            Arc::new(StringArray::from(fallback_str)),
        ],
    )
    .unwrap();

    // Variant 1: Page Index enabled + V2 + tiny dictionary limit forcing fallback.
    let props_page_idx = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(256)
        .set_data_page_row_count_limit(100)
        .build();
    // Variant 2: Chunk stats only (no Page Index) + V1.
    let props_no_page_idx = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_1_0)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .set_dictionary_enabled(true)
        .set_dictionary_page_size_limit(256)
        .set_data_page_row_count_limit(100)
        .build();
    // Variant 3: No statistics at all.
    let props_no_stats = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::None)
        .set_dictionary_enabled(false)
        .build();

    harness
        .put_file(
            "pages/with_page_idx.parquet",
            write_parquet_bytes(
                Arc::clone(&dict_schema),
                std::slice::from_ref(&dict_batch),
                props_page_idx,
            ),
        )
        .await;
    harness
        .put_file(
            "pages/no_page_idx.parquet",
            write_parquet_bytes(
                Arc::clone(&dict_schema),
                std::slice::from_ref(&dict_batch),
                props_no_page_idx,
            ),
        )
        .await;
    harness
        .put_file(
            "pages/no_stats.parquet",
            write_parquet_bytes(dict_schema, &[dict_batch], props_no_stats),
        )
        .await;
    harness
        .register_external_table("t_page_idx", "pages/with_page_idx.parquet")
        .await;
    harness
        .register_external_table("t_no_page_idx", "pages/no_page_idx.parquet")
        .await;
    harness
        .register_external_table("t_no_stats", "pages/no_stats.parquet")
        .await;

    for tbl in ["t_zero_rg", "t_empty_batch"] {
        harness.assert_sql_eq(&format!("SELECT * FROM {tbl}")).await;
        harness
            .assert_sql_eq(&format!("SELECT COUNT(*) FROM {tbl}"))
            .await;
        harness
            .assert_sql_eq(&format!(
                "SELECT id FROM {tbl} WHERE id > 0 ORDER BY id LIMIT 5"
            ))
            .await;
    }

    for sql in [
        "SELECT id, all_null FROM t_all_null WHERE all_null IS NULL",
        "SELECT id, all_null FROM t_all_null WHERE all_null IS NOT NULL",
        "SELECT id, all_null FROM t_all_null WHERE all_null = 1",
        "SELECT COUNT(*), COUNT(all_null), COUNT(tag) FROM t_all_null",
    ] {
        harness.assert_sql_eq(sql).await;
    }

    for tbl in ["t_page_idx", "t_no_page_idx", "t_no_stats"] {
        for sql in [
            format!("SELECT id, low_card FROM {tbl} WHERE low_card = 'cat_2'"),
            format!("SELECT id, low_card FROM {tbl} WHERE low_card IN ('cat_1', 'cat_3')"),
            format!("SELECT id, low_card FROM {tbl} WHERE low_card IS NULL"),
            format!(
                "SELECT id, fallback_str FROM {tbl} WHERE fallback_str LIKE '%00042%' OR fallback_str = 'unique_payload_value_000555_suffix'"
            ),
            format!("SELECT id, fallback_str FROM {tbl} WHERE fallback_str NOT LIKE '%000%'"),
            format!("SELECT id, low_card, fallback_str FROM {tbl} WHERE id BETWEEN 250 AND 350"),
        ] {
            harness.assert_sql_eq(&sql).await;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Multi-RG FileRange splits, reverse scan/TopK, HashJoin dynamic filters,
//    LIMIT 0, early cancellation, and COPY TO / INSERT INTO roundtrips
// ---------------------------------------------------------------------------

fn build_multi_rg_fixture() -> (SchemaRef, Bytes) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("sort_key", DataType::Int64, true),
        Field::new("join_key", DataType::Int32, true),
        Field::new("payload", DataType::Utf8, true),
    ]));

    // 8 row groups x 200 rows = 1,600 rows; `sort_key` increases monotonically
    // across row groups (with periodic NULLs) so sorting_columns and reverse
    // TopK scans exercise real multi-RG ordering and NULLS FIRST/LAST handling.
    let mut batches = Vec::with_capacity(8);
    for rg in 0..8i32 {
        let base = rg * 200;
        let ids: Vec<i32> = (base..base + 200).collect();
        let sort_keys: Vec<Option<i64>> = ids
            .iter()
            .map(|&i| {
                if i % 97 == 0 {
                    None
                } else {
                    Some(i64::from(i) * 10)
                }
            })
            .collect();
        let join_keys: Vec<Option<i32>> = ids
            .iter()
            .map(|&i| if i % 53 == 0 { None } else { Some(i % 120) })
            .collect();
        let payloads: Vec<Option<String>> = ids
            .iter()
            .map(|&i| Some(format!("rg_{rg}_row_{i:04}_padding_for_byte_range_split")))
            .collect();
        batches.push(
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(Int64Array::from(sort_keys)),
                    Arc::new(Int32Array::from(join_keys)),
                    Arc::new(StringArray::from(payloads)),
                ],
            )
            .unwrap(),
        );
    }

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(200))
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(true)
        .set_sorting_columns(Some(vec![SortingColumn {
            column_idx: 0,
            descending: false,
            nulls_first: false,
        }]))
        .build();
    let bytes = write_parquet_bytes(Arc::clone(&schema), &batches, props);
    (schema, bytes)
}

#[tokio::test]
async fn multi_rg_file_range_splits_midpoint_and_start_offset() {
    let (_schema, bytes) = build_multi_rg_fixture();

    for assignment in [
        RowGroupRangeAssignment::Midpoint,
        RowGroupRangeAssignment::StartOffset,
    ] {
        let cfg = HarnessConfig {
            target_partitions: 4,
            repartition_file_min_size: 1,
            row_group_range_assignment: assignment,
            ..HarnessConfig::default()
        };
        let harness = DiffHarness::new(cfg);
        harness
            .put_file("ranges/multi_rg.parquet", bytes.clone())
            .await;
        harness
            .register_external_table("t_multi", "ranges/multi_rg.parquet")
            .await;

        harness
            .assert_sql_eq("SELECT COUNT(*), SUM(id) FROM t_multi")
            .await;
        harness
            .assert_sql_row_count("SELECT id FROM t_multi", 1_600)
            .await;
        harness
            .assert_sql_eq("SELECT id, payload FROM t_multi WHERE id % 7 = 0")
            .await;
        harness
            .assert_sql_eq("SELECT id, sort_key FROM t_multi WHERE sort_key BETWEEN 4000 AND 12000")
            .await;
    }
}

#[tokio::test]
async fn reverse_scan_topk_nulls_first_last_and_hash_join_dynamic_filters() {
    let harness = DiffHarness::new(HarnessConfig {
        target_partitions: 4,
        repartition_file_min_size: 1,
        ..HarnessConfig::default()
    });
    let (_schema, bytes) = build_multi_rg_fixture();
    harness.put_file("dyn/multi_rg.parquet", bytes).await;
    harness
        .register_external_table("t_probe", "dyn/multi_rg.parquet")
        .await;

    // Small build table, empty build table, and build table containing NULL join keys.
    let build_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("tag", DataType::Utf8, true),
    ]));
    let small_build = RecordBatch::try_new(
        Arc::clone(&build_schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(5), Some(42), Some(119)])),
            Arc::new(StringArray::from(vec![Some("a"), Some("b"), Some("c")])),
        ],
    )
    .unwrap();
    let null_build = RecordBatch::try_new(
        Arc::clone(&build_schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(5), None, Some(10)])),
            Arc::new(StringArray::from(vec![
                Some("x"),
                Some("null_key"),
                Some("y"),
            ])),
        ],
    )
    .unwrap();
    harness
        .put_file(
            "dyn/build_small.parquet",
            write_parquet_bytes(
                Arc::clone(&build_schema),
                &[small_build],
                default_writer_props(),
            ),
        )
        .await;
    harness
        .put_file(
            "dyn/build_null.parquet",
            write_parquet_bytes(
                Arc::clone(&build_schema),
                &[null_build],
                default_writer_props(),
            ),
        )
        .await;
    harness
        .put_file(
            "dyn/build_empty.parquet",
            write_parquet_bytes(build_schema, &[], default_writer_props()),
        )
        .await;
    harness
        .register_external_table("b_small", "dyn/build_small.parquet")
        .await;
    harness
        .register_external_table("b_null", "dyn/build_null.parquet")
        .await;
    harness
        .register_external_table("b_empty", "dyn/build_empty.parquet")
        .await;

    // Reverse scan and TopK with NULLS FIRST / NULLS LAST and multi-key tie-breaker.
    for sql in [
        "SELECT id, sort_key FROM t_probe ORDER BY id DESC LIMIT 12",
        "SELECT id, sort_key FROM t_probe ORDER BY sort_key ASC NULLS FIRST, id ASC LIMIT 25",
        "SELECT id, sort_key FROM t_probe ORDER BY sort_key ASC NULLS LAST, id ASC LIMIT 25",
        "SELECT id, sort_key FROM t_probe ORDER BY sort_key DESC NULLS FIRST, id DESC LIMIT 25",
        "SELECT id, sort_key FROM t_probe ORDER BY sort_key DESC NULLS LAST, id DESC LIMIT 25",
        "SELECT id, join_key, sort_key FROM t_probe ORDER BY join_key ASC NULLS LAST, sort_key DESC NULLS FIRST, id ASC LIMIT 20",
    ] {
        harness.assert_sql_ordered_eq(sql).await;
    }

    // HashJoin dynamic filter shapes: small build, empty build, NULL-preserving joins.
    for sql in [
        "SELECT p.id, p.join_key, b.tag FROM t_probe p INNER JOIN b_small b ON p.join_key = b.k",
        "SELECT p.id, p.join_key, b.tag FROM t_probe p INNER JOIN b_empty b ON p.join_key = b.k",
        "SELECT p.id, p.join_key FROM t_probe p LEFT ANTI JOIN b_empty b ON p.join_key = b.k",
        "SELECT p.id, p.join_key, b.tag FROM t_probe p INNER JOIN b_null b ON p.join_key IS NOT DISTINCT FROM b.k",
        "SELECT p.id, p.join_key FROM t_probe p WHERE p.join_key NOT IN (SELECT k FROM b_null)",
        "SELECT p.id, p.join_key FROM t_probe p WHERE p.join_key NOT IN (SELECT k FROM b_small)",
    ] {
        harness.assert_sql_eq(sql).await;
    }
    harness
        .assert_sql_row_count(
            "SELECT p.id FROM t_probe p INNER JOIN b_empty b ON p.join_key = b.k",
            0,
        )
        .await;
}

#[tokio::test]
async fn limit_zero_and_early_stream_cancellation() {
    let harness = DiffHarness::new(HarnessConfig {
        batch_size: 32,
        ..HarnessConfig::default()
    });
    let (_schema, bytes) = build_multi_rg_fixture();
    harness.put_file("cancel/multi_rg.parquet", bytes).await;
    harness
        .register_external_table("t_cancel", "cancel/multi_rg.parquet")
        .await;

    harness
        .assert_sql_row_count("SELECT * FROM t_cancel LIMIT 0", 0)
        .await;
    harness
        .assert_sql_ordered_eq(
            "SELECT id, sort_key FROM t_cancel WHERE id > 100 ORDER BY id ASC LIMIT 5",
        )
        .await;

    // Consume only the first non-empty batch from each stream and drop early.
    for ctx in [&harness.ref_ctx, &harness.cand_ctx] {
        let df = ctx
            .sql("SELECT id, payload FROM t_cancel")
            .await
            .expect("plan early-cancel query");
        let mut stream = df.execute_stream().await.expect("start stream");
        let first = stream
            .try_next()
            .await
            .expect("read first batch")
            .expect("expected at least one batch");
        assert!(first.num_rows() > 0);
        assert!(first.num_rows() < 1_600);
        drop(stream);
    }
}

#[tokio::test]
async fn copy_to_and_insert_into_roundtrip() {
    let harness = DiffHarness::new(HarnessConfig::default());

    let src_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("score", DataType::Float64, true),
        Field::new("name", DataType::Utf8, true),
    ]));
    let src_batch = RecordBatch::try_new(
        Arc::clone(&src_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(Float64Array::from(vec![
                Some(1.5),
                Some(-0.0),
                None,
                Some(42.25),
                Some(f64::INFINITY),
            ])),
            Arc::new(StringArray::from(vec![
                Some("alice"),
                Some("bob"),
                None,
                Some("carol"),
                Some("dave"),
            ])),
        ],
    )
    .unwrap();
    harness
        .put_file(
            "rw/src.parquet",
            write_parquet_bytes(
                Arc::clone(&src_schema),
                &[src_batch],
                default_writer_props(),
            ),
        )
        .await;
    harness
        .register_external_table("t_src", "rw/src.parquet")
        .await;

    // 1. COPY TO roundtrip on both reference and candidate.
    let copy_sql = format!(
        "COPY (SELECT id, score, name FROM t_src ORDER BY id) TO '{MEM_SCHEME_URL}/rw/copy_out.parquet' STORED AS PARQUET"
    );
    harness.assert_sql_eq(&copy_sql).await;
    harness
        .register_external_table("t_copy_readback", "rw/copy_out.parquet")
        .await;
    harness
        .assert_sql_ordered_eq("SELECT id, score, name FROM t_copy_readback ORDER BY id")
        .await;

    // Cross-read candidate's written Parquet bytes with the reference engine to
    // verify wire compatibility even when candidate is a distinct writer.
    let cand_written = harness
        .cand_store
        .get(&ObjectPath::from("rw/copy_out.parquet"))
        .await
        .expect("fetch candidate COPY TO output")
        .bytes()
        .await
        .expect("read candidate COPY TO bytes");
    harness
        .ref_store
        .put(
            &ObjectPath::from("rw/cross_readback.parquet"),
            PutPayload::from_bytes(cand_written),
        )
        .await
        .expect("put cross_readback");
    harness
        .ref_ctx
        .sql(&format!(
            "CREATE EXTERNAL TABLE t_cross STORED AS PARQUET LOCATION '{MEM_SCHEME_URL}/rw/cross_readback.parquet'"
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let (src_schema_out, src_rows) = run_canonical(
        &harness.ref_ctx,
        "SELECT id, score, name FROM t_src ORDER BY id",
    )
    .await;
    let (cross_schema_out, cross_rows) = run_canonical(
        &harness.ref_ctx,
        "SELECT id, score, name FROM t_cross ORDER BY id",
    )
    .await;
    assert_eq!(src_schema_out, cross_schema_out);
    assert_rows_eq("COPY TO cross-readback", &src_rows, &cross_rows);

    // 2. INSERT INTO external Parquet table roundtrip.
    let sink_ddl = format!(
        "CREATE EXTERNAL TABLE t_insert_sink (id INT NOT NULL, score DOUBLE, name VARCHAR) STORED AS PARQUET LOCATION '{MEM_SCHEME_URL}/rw/insert_out/'"
    );
    for ctx in [&harness.ref_ctx, &harness.cand_ctx] {
        ctx.sql(&sink_ddl)
            .await
            .expect("CREATE EXTERNAL TABLE sink")
            .collect()
            .await
            .unwrap();
        ctx.sql("INSERT INTO t_insert_sink SELECT id, score, name FROM t_src WHERE id >= 2")
            .await
            .expect("INSERT INTO sink")
            .collect()
            .await
            .unwrap();
        if let Some(list_cache) = ctx.runtime_env().cache_manager.get_list_files_cache() {
            list_cache.clear();
        }
    }
    harness
        .assert_sql_ordered_eq("SELECT id, score, name FROM t_insert_sink ORDER BY id")
        .await;
    harness
        .assert_sql_row_count("SELECT id FROM t_insert_sink", 4)
        .await;
}
