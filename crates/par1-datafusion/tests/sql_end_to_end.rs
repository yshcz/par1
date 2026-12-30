//! End-to-end DataFusion SQL and DataFrame integration tests for `par1-datafusion`.

#![expect(
    clippy::unwrap_used,
    reason = "integration tests assert expected behavior via unwrap"
)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use arrow_array::types::{Float16Type, Int32Type};
use arrow_array::{
    Array, ArrayRef, ArrowPrimitiveType, BinaryArray, BinaryViewArray, DictionaryArray,
    Float16Array, Float32Array, Float64Array, Int32Array, Int64Array, ListArray, MapArray,
    RecordBatch, StringArray, StringViewArray, StructArray, TimestampMicrosecondArray,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};

type F16 = <Float16Type as ArrowPrimitiveType>::Native;
use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit};
use datafusion::prelude::{DataFrame, Expr, SessionConfig, SessionContext, col, lit};
use datafusion_common::ScalarValue;
use datafusion_datasource::file_scan_config::FileScanConfig;
use datafusion_datasource::source::DataSourceExec;
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::filter::FilterExec;
use datafusion_physical_plan::sorts::sort::SortExec;
use par1_arrow::writer::{ParquetWriter, SortingColumn, StatisticsLevel, WriteOptions};
use par1_datafusion::{
    Par1DataFrameExt, Par1DataFrameWriteOptions, Par1Options, Par1SessionContextExt, Par1Source,
};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("par1_df_e2e_{prefix}_{}_{id}", std::process::id()));

        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_parquet_file(path: &Path, batches: &[RecordBatch], opts: WriteOptions) {
    let schema = batches[0].schema();
    let mut buf = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut buf, schema, opts).unwrap();
    for batch in batches {
        writer.write(batch).unwrap();
    }
    writer.finish().unwrap();

    fs::write(path, &buf).unwrap();
}

fn plan_contains_par1_source(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if let Some(exec) = (plan.as_ref() as &dyn std::any::Any).downcast_ref::<DataSourceExec>()
        && let Some(scan) =
            (exec.data_source().as_ref() as &dyn std::any::Any).downcast_ref::<FileScanConfig>()
        && scan.file_source().downcast_ref::<Par1Source>().is_some()
    {
        return true;
    }

    plan.children().into_iter().any(plan_contains_par1_source)
}

fn plan_contains_filter_exec(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if (plan.as_ref() as &dyn std::any::Any)
        .downcast_ref::<FilterExec>()
        .is_some()
    {
        return true;
    }

    plan.children().into_iter().any(plan_contains_filter_exec)
}

fn plan_contains_sort_exec(plan: &Arc<dyn ExecutionPlan>) -> bool {
    if (plan.as_ref() as &dyn std::any::Any)
        .downcast_ref::<SortExec>()
        .is_some()
    {
        return true;
    }

    plan.children().into_iter().any(plan_contains_sort_exec)
}

async fn collect_i32_col(df: DataFrame, col_idx: usize) -> Vec<Option<i32>> {
    let batches = df.collect().await.unwrap();
    let mut out = Vec::new();
    for batch in batches {
        let arr = batch
            .column(col_idx)
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();

        for i in 0..arr.len() {
            out.push(arr.is_valid(i).then(|| arr.value(i)));
        }
    }
    out
}

async fn collect_i64_col(df: DataFrame, col_idx: usize) -> Vec<Option<i64>> {
    let batches = df.collect().await.unwrap();
    let mut out = Vec::new();
    for batch in batches {
        let arr = batch
            .column(col_idx)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();

        for i in 0..arr.len() {
            out.push(arr.is_valid(i).then(|| arr.value(i)));
        }
    }
    out
}

#[tokio::test]
async fn copy_to_create_external_table_and_dataframe_roundtrip() {
    let tmp = TempDir::new("roundtrip");
    let copy_path = tmp.path().join("copied.parquet");
    let copy_path_str = copy_path.to_str().unwrap();

    let ctx = SessionContext::new();
    ctx.register_par1().unwrap();

    // 1. Write via SQL COPY TO ... STORED AS PARQUET (exercises Par1Format -> Par1Sink).
    let copy_sql = format!(
        "COPY (
            SELECT column1 AS id, column2 AS label, column3 AS score
            FROM (VALUES
                (1, 'alpha', 10.5),
                (2, 'drop',  99.0),
                (3, 'gamma', 30.25),
                (4, 'delta', 20.75),
                (5, 'eps',   40.0)
            )
        ) TO '{copy_path_str}' STORED AS PARQUET"
    );

    ctx.sql(&copy_sql).await.unwrap().collect().await.unwrap();

    let written = fs::read(&copy_path).unwrap();
    assert!(
        written.starts_with(b"PAR1") && written.ends_with(b"PAR1"),
        "COPY TO must write a valid Parquet file via Par1Sink"
    );

    // 2. Register via CREATE EXTERNAL TABLE ... STORED AS PARQUET.
    let ddl =
        format!("CREATE EXTERNAL TABLE roundtrip STORED AS PARQUET LOCATION '{copy_path_str}'");

    ctx.sql(&ddl).await.unwrap().collect().await.unwrap();

    // Verify the physical plan uses Par1Source (not DataFusion's built-in reader).
    let query = "SELECT id, label, score \
                 FROM roundtrip \
                 WHERE id >= 2 AND label != 'drop' \
                 ORDER BY score DESC \
                 LIMIT 2";

    let df = ctx.sql(query).await.unwrap();
    let physical = df.clone().create_physical_plan().await.unwrap();
    assert!(
        plan_contains_par1_source(&physical),
        "physical plan must execute through Par1Source: {physical:?}"
    );

    let batches = df.collect().await.unwrap();
    let mut rows = Vec::new();
    for batch in batches {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();

        let labels = batch.column(1);
        let scores = batch
            .column(2)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();

        for i in 0..batch.num_rows() {
            let label = ScalarValue::try_from_array(labels, i).unwrap().to_string();
            rows.push((ids.value(i), label, scores.value(i)));
        }
    }
    assert_eq!(
        rows,
        vec![
            (5, "eps".to_string(), 40.0),
            (3, "gamma".to_string(), 30.25),
        ]
    );

    // Verify RuntimeEnv's FileMetadataCache was populated by Par1Format/Par1Source.
    let meta_cache = ctx
        .state()
        .runtime_env()
        .cache_manager
        .get_file_metadata_cache();

    assert!(
        !meta_cache.list_entries().is_empty(),
        "FileMetadataCache should be populated after reading via Par1Format"
    );

    // Re-running the same SQL query hits the warm metadata cache and returns identical rows.
    let second_ids = collect_i64_col(ctx.sql(query).await.unwrap(), 0).await;
    assert_eq!(second_ids, vec![Some(5), Some(3)]);

    // 3. DataFrame::write_par1 -> SessionContext::read_par1 roundtrip.
    let df_out_path = tmp.path().join("df_out.parquet");
    let df_out_str = df_out_path.to_str().unwrap();
    ctx.sql("SELECT id, score FROM roundtrip WHERE id <= 3 ORDER BY id")
        .await
        .unwrap()
        .write_par1(
            df_out_str,
            Par1DataFrameWriteOptions::new().with_single_file_output(true),
            None,
        )
        .await
        .unwrap();

    let read_back = ctx
        .read_par1(df_out_str, Par1Options::new())
        .await
        .unwrap()
        .filter(col("id").gt_eq(lit(2i64)))
        .unwrap()
        .sort(vec![col("id").sort(true, false)])
        .unwrap();

    let ids = collect_i64_col(read_back, 0).await;
    assert_eq!(ids, vec![Some(2), Some(3)]);
}

#[tokio::test]
async fn float_total_order_nan_signed_zero_and_float16_sql_parity() {
    let tmp = TempDir::new("floats");
    let file_path = tmp.path().join("floats.parquet");
    let file_path_str = file_path.to_str().unwrap();

    let pos_nan64 = f64::from_bits(0x7ff8_0000_0000_0001);
    let neg_nan64 = f64::from_bits(0xfff8_0000_0000_0001);
    let pos_nan32 = f32::from_bits(0x7fc0_0001);
    let neg_nan32 = f32::from_bits(0xffc0_0001);
    let pos_nan16 = F16::from_bits(0x7e01);
    let neg_nan16 = F16::from_bits(0xfe01);

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("f64", DataType::Float64, true),
        Field::new("f32", DataType::Float32, true),
        Field::new("f16", DataType::Float16, true),
    ]));

    // Split across 3 row groups so both RG/page pruning and row-level TotalOrder
    // evaluation are exercised, including the canonical `[42.0, +NaN]` case.
    let rg0 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(Float64Array::from(vec![
                Some(42.0),
                Some(pos_nan64),
                Some(-0.0),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(42.0),
                Some(pos_nan32),
                Some(-0.0),
            ])),
            Arc::new(Float16Array::from(vec![
                Some(F16::from_f32(42.0)),
                Some(pos_nan16),
                Some(F16::from_f32(-0.0)),
            ])),
        ],
    )
    .unwrap();

    let rg1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![4, 5, 6])),
            Arc::new(Float64Array::from(vec![Some(0.0), Some(neg_nan64), None])),
            Arc::new(Float32Array::from(vec![Some(0.0), Some(neg_nan32), None])),
            Arc::new(Float16Array::from(vec![
                Some(F16::from_f32(0.0)),
                Some(neg_nan16),
                None,
            ])),
        ],
    )
    .unwrap();

    let rg2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![7, 8])),
            Arc::new(Float64Array::from(vec![
                Some(f64::NEG_INFINITY),
                Some(f64::INFINITY),
            ])),
            Arc::new(Float32Array::from(vec![
                Some(f32::NEG_INFINITY),
                Some(f32::INFINITY),
            ])),
            Arc::new(Float16Array::from(vec![
                Some(F16::NEG_INFINITY),
                Some(F16::INFINITY),
            ])),
        ],
    )
    .unwrap();

    let write_opts = WriteOptions::new()
        .with_max_row_group_rows(Some(3))
        .with_statistics(StatisticsLevel::Page);

    write_parquet_file(&file_path, &[rg0, rg1, rg2], write_opts);

    let ctx_push = SessionContext::new();
    ctx_push.register_par1().unwrap();
    ctx_push
        .register_par1_table("floats", file_path_str, Par1Options::new())
        .await
        .unwrap();

    let mut ref_config = SessionConfig::new();
    ref_config.options_mut().execution.parquet.pushdown_filters = false;
    let ctx_ref = SessionContext::new_with_config(ref_config);
    ctx_ref
        .register_par1_with_options(Par1Options::new().with_pushdown_filters(false))
        .unwrap();
    ctx_ref
        .register_par1_table(
            "floats",
            file_path_str,
            Par1Options::new().with_pushdown_filters(false),
        )
        .await
        .unwrap();

    // Confirm pushdown is genuinely active in `ctx_push` and genuinely disabled
    // (retaining `FilterExec` above the scan) in `ctx_ref`.
    let probe_sql = "SELECT id FROM floats WHERE f64 <= 1e308 ORDER BY id";
    let push_plan = ctx_push
        .sql(probe_sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let ref_plan = ctx_ref
        .sql(probe_sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    assert!(
        plan_contains_par1_source(&push_plan) && !plan_contains_filter_exec(&push_plan),
        "pushdown-enabled plan should eliminate FilterExec: {push_plan:?}"
    );
    assert!(
        plan_contains_par1_source(&ref_plan) && plan_contains_filter_exec(&ref_plan),
        "pushdown-disabled reference plan must retain FilterExec: {ref_plan:?}"
    );

    let queries: &[(&str, &[i32])] = &[
        // `[42.0, +NaN]`: `<= 1e308` must NEVER leak `+NaN` (id 2), `+Inf` (id 8), or NULL (id 6).
        (
            "SELECT id FROM floats WHERE f64 <= 1e308 ORDER BY id",
            &[1, 3, 4, 5, 7],
        ),
        // `> 1e308` must return `+NaN` (id 2) and `+Inf` (id 8).
        (
            "SELECT id FROM floats WHERE f64 > 1e308 ORDER BY id",
            &[2, 8],
        ),
        // `< -1e308` must return `-NaN` (id 5) and `-Inf` (id 7).
        (
            "SELECT id FROM floats WHERE f64 < -1e308 ORDER BY id",
            &[5, 7],
        ),
        // `-0.0 == +0.0` equality and inequality.
        ("SELECT id FROM floats WHERE f64 = 0.0 ORDER BY id", &[3, 4]),
        (
            "SELECT id FROM floats WHERE f64 != 0.0 ORDER BY id",
            &[1, 2, 5, 7, 8],
        ),
        // `IN` / `NOT IN` with signed zero and NaN.
        (
            "SELECT id FROM floats WHERE f64 IN (0.0, 42.0) ORDER BY id",
            &[1, 3, 4],
        ),
        (
            "SELECT id FROM floats WHERE f64 NOT IN (0.0, 42.0) ORDER BY id",
            &[2, 5, 7, 8],
        ),
        // Float32 pushdown.
        (
            "SELECT id FROM floats WHERE f32 <= CAST(100.0 AS FLOAT) ORDER BY id",
            &[1, 3, 4, 5, 7],
        ),
        (
            "SELECT id FROM floats WHERE f32 = CAST(0.0 AS FLOAT) ORDER BY id",
            &[3, 4],
        ),
        // TopK dynamic filter over float column (`-NaN < -Inf` smallest, `+NaN > +Inf` largest).
        ("SELECT id FROM floats ORDER BY f64 ASC LIMIT 2", &[5, 7]),
        (
            "SELECT id FROM floats ORDER BY f64 DESC NULLS LAST LIMIT 2",
            &[2, 8],
        ),
    ];

    for &(sql, expected) in queries {
        let got_push = collect_i32_col(ctx_push.sql(sql).await.unwrap(), 0).await;
        let got_ref = collect_i32_col(ctx_ref.sql(sql).await.unwrap(), 0).await;
        let expected_opt: Vec<Option<i32>> = expected.iter().copied().map(Some).collect();
        assert_eq!(got_push, expected_opt, "pushdown mismatch for `{sql}`");
        assert_eq!(
            got_push, got_ref,
            "pushdown vs reference mismatch for `{sql}`"
        );
    }

    // Float16 DataFrame filter pushdown (SQL has no float16 literal syntax).
    let f16_42 = Expr::Literal(ScalarValue::Float16(Some(F16::from_f32(42.0))), None);
    let f16_0 = Expr::Literal(ScalarValue::Float16(Some(F16::from_f32(0.0))), None);
    let f16_le_push = collect_i32_col(
        ctx_push
            .table("floats")
            .await
            .unwrap()
            .filter(col("f16").lt_eq(f16_42.clone()))
            .unwrap()
            .sort(vec![col("id").sort(true, false)])
            .unwrap()
            .select_columns(&["id"])
            .unwrap(),
        0,
    )
    .await;

    let f16_le_ref = collect_i32_col(
        ctx_ref
            .table("floats")
            .await
            .unwrap()
            .filter(col("f16").lt_eq(f16_42))
            .unwrap()
            .sort(vec![col("id").sort(true, false)])
            .unwrap()
            .select_columns(&["id"])
            .unwrap(),
        0,
    )
    .await;

    assert_eq!(
        f16_le_push,
        vec![Some(1), Some(3), Some(4), Some(5), Some(7)]
    );
    assert_eq!(f16_le_push, f16_le_ref);

    let f16_eq0_push = collect_i32_col(
        ctx_push
            .table("floats")
            .await
            .unwrap()
            .filter(col("f16").eq(f16_0))
            .unwrap()
            .sort(vec![col("id").sort(true, false)])
            .unwrap()
            .select_columns(&["id"])
            .unwrap(),
        0,
    )
    .await;

    assert_eq!(f16_eq0_push, vec![Some(3), Some(4)]);
}

#[tokio::test]
async fn schema_evolution_missing_and_widened_columns_never_drop_filters() {
    let tmp = TempDir::new("schema_evo");
    let inferred_dir = tmp.path().join("inferred");
    let widened_dir = tmp.path().join("widened");
    fs::create_dir_all(&inferred_dir).unwrap();
    fs::create_dir_all(&widened_dir).unwrap();

    // 1. Inferred-schema evolution: part-0 lacks `extra`; part-1 adds nullable `extra`.
    let schema_v1 = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, false),
    ]));

    let batch_v1 = RecordBatch::try_new(
        Arc::clone(&schema_v1),
        vec![
            Arc::new(Int32Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec!["a", "b"])),
        ],
    )
    .unwrap();

    let schema_v1_extra = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, false),
        Field::new("extra", DataType::Utf8, true),
    ]));

    let batch_v1_extra = RecordBatch::try_new(
        Arc::clone(&schema_v1_extra),
        vec![
            Arc::new(Int32Array::from(vec![3, 4, 5])),
            Arc::new(StringArray::from(vec!["c", "d", "e"])),
            Arc::new(StringArray::from(vec![Some("hit"), Some("miss"), None])),
        ],
    )
    .unwrap();

    write_parquet_file(
        &inferred_dir.join("part-0.parquet"),
        std::slice::from_ref(&batch_v1),
        WriteOptions::new(),
    );
    write_parquet_file(
        &inferred_dir.join("part-1.parquet"),
        &[batch_v1_extra],
        WriteOptions::new(),
    );

    // 2. Explicit-schema evolution: part-0 has Int32 `id` and lacks `extra`;
    //    part-1 widens `id` to Int64 and adds nullable `extra`.
    let schema_v2 = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, false),
        Field::new("extra", DataType::Utf8, true),
    ]));

    let batch_v2 = RecordBatch::try_new(
        Arc::clone(&schema_v2),
        vec![
            Arc::new(Int64Array::from(vec![3, 4, 5])),
            Arc::new(StringArray::from(vec!["c", "d", "e"])),
            Arc::new(StringArray::from(vec![Some("hit"), Some("miss"), None])),
        ],
    )
    .unwrap();

    write_parquet_file(
        &widened_dir.join("part-0.parquet"),
        &[batch_v1],
        WriteOptions::new(),
    );
    write_parquet_file(
        &widened_dir.join("part-1.parquet"),
        &[batch_v2],
        WriteOptions::new(),
    );

    let ctx = SessionContext::new();
    ctx.register_par1().unwrap();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE evolved_inferred STORED AS PARQUET LOCATION '{}/'",
        inferred_dir.to_str().unwrap()
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE evolved_widened (id BIGINT NOT NULL, tag VARCHAR NOT NULL, extra VARCHAR) \
         STORED AS PARQUET LOCATION '{}/'",
        widened_dir.to_str().unwrap()
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    // Missing column in part-0 must evaluate to NULL, so `extra = 'hit'` MUST NOT
    // leak rows 1 or 2 from part-0.
    let inferred_hit = collect_i32_col(
        ctx.sql("SELECT id FROM evolved_inferred WHERE extra = 'hit' ORDER BY id")
            .await
            .unwrap(),
        0,
    )
    .await;

    assert_eq!(inferred_hit, vec![Some(3)]);

    let inferred_null = collect_i32_col(
        ctx.sql("SELECT id FROM evolved_inferred WHERE extra IS NULL ORDER BY id")
            .await
            .unwrap(),
        0,
    )
    .await;

    assert_eq!(inferred_null, vec![Some(1), Some(2), Some(5)]);

    // Explicit widened table schema: missing `extra` + Int32->Int64 cast pushdown.
    let hit_ids = collect_i64_col(
        ctx.sql("SELECT id FROM evolved_widened WHERE extra = 'hit' ORDER BY id")
            .await
            .unwrap(),
        0,
    )
    .await;

    assert_eq!(hit_ids, vec![Some(3)]);

    let null_ids = collect_i64_col(
        ctx.sql("SELECT id FROM evolved_widened WHERE extra IS NULL ORDER BY id")
            .await
            .unwrap(),
        0,
    )
    .await;

    assert_eq!(null_ids, vec![Some(1), Some(2), Some(5)]);

    let range_ids = collect_i64_col(
        ctx.sql("SELECT id FROM evolved_widened WHERE id >= 2 AND id <= 4 ORDER BY id")
            .await
            .unwrap(),
        0,
    )
    .await;

    assert_eq!(range_ids, vec![Some(2), Some(3), Some(4)]);
}

#[tokio::test]
async fn topk_nulls_first_last_and_hash_join_dynamic_filter_sql() {
    let tmp = TempDir::new("dynamic_sql");
    let fact_path = tmp.path().join("fact.parquet");
    let dim_path = tmp.path().join("dim.parquet");

    let fact_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("score", DataType::Int32, true),
    ]));

    let mut fact_batches = Vec::new();
    for rg in 0..6 {
        let base = rg * 100;
        let ids: Vec<i32> = (base..base + 32).collect();
        let scores: Vec<Option<i32>> = (0..32)
            .map(|i| {
                if rg == 4 && i < 2 {
                    None
                } else {
                    Some((5 - rg) * 1000 + i)
                }
            })
            .collect();

        fact_batches.push(
            RecordBatch::try_new(
                Arc::clone(&fact_schema),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(Int32Array::from(scores)),
                ],
            )
            .unwrap(),
        );
    }
    write_parquet_file(
        &fact_path,
        &fact_batches,
        WriteOptions::new()
            .with_max_row_group_rows(Some(32))
            .with_statistics(StatisticsLevel::Page),
    );

    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("label", DataType::Utf8, false),
    ]));

    let dim_batch = RecordBatch::try_new(
        Arc::clone(&dim_schema),
        vec![
            Arc::new(Int32Array::from(vec![5, 210, 515])),
            Arc::new(StringArray::from(vec!["first", "mid", "last"])),
        ],
    )
    .unwrap();

    write_parquet_file(&dim_path, &[dim_batch], WriteOptions::new());

    let make_ctx = |pushdown: bool| {
        let mut config = SessionConfig::new().with_target_partitions(2);
        config.options_mut().execution.parquet.pushdown_filters = pushdown;
        config.options_mut().execution.parquet.reorder_filters = true;
        let ctx = SessionContext::new_with_config(config);
        ctx.register_par1_with_options(Par1Options::new().with_pushdown_filters(pushdown))
            .unwrap();
        ctx
    };

    let ctx_push = make_ctx(true);
    let ctx_ref = make_ctx(false);
    for ctx in [&ctx_push, &ctx_ref] {
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE fact STORED AS PARQUET LOCATION '{}'",
            fact_path.to_str().unwrap()
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE dim STORED AS PARQUET LOCATION '{}'",
            dim_path.to_str().unwrap()
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    }

    // 1. TopK NULLS FIRST (must retain NULL rows via `PredicateSnapshot::null_allowed = true`).
    let sql_nulls_first = "SELECT score FROM fact ORDER BY score ASC NULLS FIRST, id ASC LIMIT 4";
    let nf_push = collect_i32_col(ctx_push.sql(sql_nulls_first).await.unwrap(), 0).await;
    let nf_ref = collect_i32_col(ctx_ref.sql(sql_nulls_first).await.unwrap(), 0).await;
    assert_eq!(nf_push, vec![None, None, Some(0), Some(1)]);
    assert_eq!(nf_push, nf_ref);

    // 2. TopK NULLS LAST (must exclude NULL rows via `PredicateSnapshot::null_allowed = false`).
    let sql_nulls_last = "SELECT score FROM fact ORDER BY score ASC NULLS LAST, id ASC LIMIT 4";
    let nl_push = collect_i32_col(ctx_push.sql(sql_nulls_last).await.unwrap(), 0).await;
    let nl_ref = collect_i32_col(ctx_ref.sql(sql_nulls_last).await.unwrap(), 0).await;
    assert_eq!(nl_push, vec![Some(0), Some(1), Some(2), Some(3)]);
    assert_eq!(nl_push, nl_ref);

    // 3. HashJoin with dynamic filter pushdown from build side (`dim`) into probe (`fact`).
    let sql_join = "SELECT f.id FROM fact f JOIN dim d ON f.id = d.id ORDER BY f.id";
    let df_join = ctx_push.sql(sql_join).await.unwrap();
    let physical = df_join.clone().create_physical_plan().await.unwrap();
    assert!(
        plan_contains_par1_source(&physical),
        "join plan must read fact/dim through Par1Source"
    );
    let join_push = collect_i32_col(df_join, 0).await;
    let join_ref = collect_i32_col(ctx_ref.sql(sql_join).await.unwrap(), 0).await;
    assert_eq!(join_push, vec![Some(5), Some(210), Some(515)]);
    assert_eq!(join_push, join_ref);
}

fn build_nested_utf8_binary_batch() -> RecordBatch {
    let struct_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("b", DataType::Utf8, true),
        Field::new("c", DataType::Binary, true),
    ]);

    let map_entries_field = Arc::new(Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Field::new("keys", DataType::Utf8, false),
            Field::new("values", DataType::Int32, true),
        ])),
        false,
    ));

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8, true),
        Field::new("raw", DataType::Binary, true),
        Field::new(
            "tags",
            DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))),
            true,
        ),
        Field::new("st", DataType::Struct(struct_fields.clone()), true),
        Field::new(
            "mp",
            DataType::Map(Arc::clone(&map_entries_field), false),
            true,
        ),
    ]));

    let ids = Arc::new(Int32Array::from(vec![1, 2, 3])) as ArrayRef;
    let names = Arc::new(StringArray::from(vec![
        Some("alpha"),
        Some("beta"),
        Some("gamma"),
    ])) as ArrayRef;

    let raw = Arc::new(BinaryArray::from(vec![
        Some(b"bin-one".as_slice()),
        Some(b"bin-two".as_slice()),
        Some(b"bin-three".as_slice()),
    ])) as ArrayRef;

    let tags = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::Utf8, true)),
        OffsetBuffer::new(vec![0, 2, 3, 5].into()),
        Arc::new(StringArray::from(vec![
            Some("rust"),
            Some("parquet"),
            Some("sql"),
            Some("arrow"),
            Some("rust"),
        ])),
        None,
    )) as ArrayRef;

    let st = Arc::new(StructArray::new(
        struct_fields,
        vec![
            Arc::new(Int32Array::from(vec![10, 20, 30])) as ArrayRef,
            Arc::new(StringArray::from(vec![Some("s1"), None, Some("s3")])) as ArrayRef,
            Arc::new(BinaryArray::from(vec![
                Some(b"x1".as_slice()),
                Some(b"x2".as_slice()),
                None,
            ])) as ArrayRef,
        ],
        None,
    )) as ArrayRef;

    let map_entries = StructArray::new(
        Fields::from(vec![
            Field::new("keys", DataType::Utf8, false),
            Field::new("values", DataType::Int32, true),
        ]),
        vec![
            Arc::new(StringArray::from(vec!["k1", "k2", "k3"])) as ArrayRef,
            Arc::new(Int32Array::from(vec![Some(100), Some(200), None])) as ArrayRef,
        ],
        None,
    );

    let mp = Arc::new(MapArray::new(
        map_entries_field,
        OffsetBuffer::new(vec![0, 1, 2, 3].into()),
        map_entries,
        None,
        false,
    )) as ArrayRef;

    RecordBatch::try_new(schema, vec![ids, names, raw, tags, st, mp]).unwrap()
}

#[tokio::test]
async fn nested_schema_force_view_types_and_array_has_parity() {
    let tmp = TempDir::new("nested_views");
    let batch = build_nested_utf8_binary_batch();

    // Exercise both embedded ARROW:schema and plain Parquet (no ARROW:schema).
    for (label, embed_arrow) in [("embedded", true), ("plain", false)] {
        let path = tmp.path().join(format!("nested_{label}.parquet"));
        let path_str = path.to_str().unwrap();
        write_parquet_file(
            &path,
            std::slice::from_ref(&batch),
            WriteOptions::new().with_embed_arrow_schema(embed_arrow),
        );

        let ctx = SessionContext::new();
        ctx.register_par1().unwrap();
        let table = format!("array_test_{label}");
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE {table} STORED AS PARQUET LOCATION '{path_str}'"
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

        let df = ctx
            .sql(&format!(
                "SELECT id, name, raw, tags, st, mp FROM {table} ORDER BY id"
            ))
            .await
            .unwrap();

        let physical = df.clone().create_physical_plan().await.unwrap();
        assert!(plan_contains_par1_source(&physical));

        let batches = df.collect().await.unwrap();
        assert!(!batches.is_empty());
        let out_schema = batches[0].schema();

        // Top-level string/binary columns decode natively zero-copy as view types.
        assert_eq!(out_schema.field(1).data_type(), &DataType::Utf8View);
        assert_eq!(out_schema.field(2).data_type(), &DataType::BinaryView);
        assert!(
            batches[0]
                .column(1)
                .as_any()
                .downcast_ref::<StringViewArray>()
                .is_some()
        );
        assert!(
            batches[0]
                .column(2)
                .as_any()
                .downcast_ref::<BinaryViewArray>()
                .is_some()
        );

        // Nested List, Struct, and Map children stay Utf8/Binary (NOT Utf8View/BinaryView).
        match out_schema.field(3).data_type() {
            DataType::List(item) => assert_eq!(item.data_type(), &DataType::Utf8),
            other => panic!("expected List(Utf8), got {other:?}"),
        }
        match out_schema.field(4).data_type() {
            DataType::Struct(fields) => {
                assert_eq!(fields[0].data_type(), &DataType::Int32);
                assert_eq!(fields[1].data_type(), &DataType::Utf8);
                assert_eq!(fields[2].data_type(), &DataType::Binary);
            }
            other => panic!("expected Struct<Int32, Utf8, Binary>, got {other:?}"),
        }
        match out_schema.field(5).data_type() {
            DataType::Map(entries, _) => match entries.data_type() {
                DataType::Struct(kv) => {
                    assert_eq!(kv[0].data_type(), &DataType::Utf8);
                    assert_eq!(kv[1].data_type(), &DataType::Int32);
                }
                other => panic!("expected Map entries Struct, got {other:?}"),
            },
            other => panic!("expected Map<Utf8, Int32>, got {other:?}"),
        }

        // `array_has(tags, 'rust')` works cleanly on List(Utf8) with Par1Source.
        let matched = collect_i32_col(
            ctx.sql(&format!(
                "SELECT id, tags FROM {table} WHERE array_has(tags, 'rust') ORDER BY id"
            ))
            .await
            .unwrap(),
            0,
        )
        .await;

        assert_eq!(matched, vec![Some(1), Some(3)]);
    }
}

#[tokio::test]
async fn nested_binary_as_string_matches_datafusion_top_level_only() {
    let tmp = TempDir::new("nested_bin_as_str");
    let path = tmp.path().join("bin_nested.parquet");
    let path_str = path.to_str().unwrap();

    let struct_fields = Fields::from(vec![
        Field::new("x", DataType::Binary, true),
        Field::new("y", DataType::Utf8, true),
    ]);

    let map_entries_field = Arc::new(Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Field::new("keys", DataType::Binary, false),
            Field::new("values", DataType::Binary, true),
        ])),
        false,
    ));

    let dict_bin_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Binary));
    let schema = Arc::new(Schema::new(vec![
        Field::new("raw", DataType::Binary, true),
        Field::new("dict_bin", dict_bin_type, true),
        Field::new("st", DataType::Struct(struct_fields.clone()), true),
        Field::new(
            "lst",
            DataType::List(Arc::new(Field::new("item", DataType::Binary, true))),
            true,
        ),
        Field::new(
            "mp",
            DataType::Map(Arc::clone(&map_entries_field), false),
            true,
        ),
    ]));

    let dict_keys = Int32Array::from(vec![0, 1]);
    let dict_vals = Arc::new(BinaryArray::from(vec![
        b"dk0".as_slice(),
        b"dk1".as_slice(),
    ])) as ArrayRef;

    let dict_arr = Arc::new(DictionaryArray::<Int32Type>::try_new(dict_keys, dict_vals).unwrap());

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(BinaryArray::from(vec![
                Some(b"hello".as_slice()),
                Some(b"world".as_slice()),
            ])),
            dict_arr,
            Arc::new(StructArray::new(
                struct_fields,
                vec![
                    Arc::new(BinaryArray::from(vec![
                        Some(b"sb0".as_slice()),
                        Some(b"sb1".as_slice()),
                    ])) as ArrayRef,
                    Arc::new(StringArray::from(vec![Some("su0"), Some("su1")])) as ArrayRef,
                ],
                None,
            )),
            Arc::new(ListArray::new(
                Arc::new(Field::new("item", DataType::Binary, true)),
                OffsetBuffer::new(vec![0, 1, 2].into()),
                Arc::new(BinaryArray::from(vec![
                    Some(b"lb0".as_slice()),
                    Some(b"lb1".as_slice()),
                ])),
                None,
            )),
            Arc::new(MapArray::new(
                map_entries_field,
                OffsetBuffer::new(vec![0, 1, 2].into()),
                StructArray::new(
                    Fields::from(vec![
                        Field::new("keys", DataType::Binary, false),
                        Field::new("values", DataType::Binary, true),
                    ]),
                    vec![
                        Arc::new(BinaryArray::from(vec![
                            b"mk0".as_slice(),
                            b"mk1".as_slice(),
                        ])) as ArrayRef,
                        Arc::new(BinaryArray::from(vec![
                            Some(b"mv0".as_slice()),
                            Some(b"mv1".as_slice()),
                        ])) as ArrayRef,
                    ],
                    None,
                ),
                None,
                false,
            )),
        ],
    )
    .unwrap();

    write_parquet_file(&path, &[batch], WriteOptions::new());

    for force_views in [true, false] {
        let mut config = SessionConfig::new();
        config.options_mut().execution.parquet.binary_as_string = true;
        config
            .options_mut()
            .execution
            .parquet
            .schema_force_view_types = force_views;
        let ctx = SessionContext::new_with_config(config);
        ctx.register_par1().unwrap();
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE tbin STORED AS PARQUET LOCATION '{path_str}'"
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

        let batches = ctx
            .sql("SELECT raw, dict_bin, st, lst, mp FROM tbin ORDER BY raw")
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();

        let out_schema = batches[0].schema();

        let expected_raw = if force_views {
            DataType::Utf8View
        } else {
            DataType::Utf8
        };

        assert_eq!(out_schema.field(0).data_type(), &expected_raw);
        assert_eq!(
            out_schema.field(1).data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
        );
        // Nested children remain Binary / Utf8 regardless of binary_as_string or force_views.
        match out_schema.field(2).data_type() {
            DataType::Struct(fields) => {
                assert_eq!(fields[0].data_type(), &DataType::Binary);
                assert_eq!(fields[1].data_type(), &DataType::Utf8);
            }
            other => panic!("expected Struct<Binary, Utf8>, got {other:?}"),
        }
        match out_schema.field(3).data_type() {
            DataType::List(item) => assert_eq!(item.data_type(), &DataType::Binary),
            other => panic!("expected List(Binary), got {other:?}"),
        }
        match out_schema.field(4).data_type() {
            DataType::Map(entries, _) => match entries.data_type() {
                DataType::Struct(kv) => {
                    assert_eq!(kv[0].data_type(), &DataType::Binary);
                    assert_eq!(kv[1].data_type(), &DataType::Binary);
                }
                other => panic!("expected Map entries Struct, got {other:?}"),
            },
            other => panic!("expected Map<Binary, Binary>, got {other:?}"),
        }
        let s0 = ScalarValue::try_from_array(batches[0].column(0), 0)
            .unwrap()
            .to_string();

        assert_eq!(s0, "hello");
    }
}

#[tokio::test]
async fn copy_to_nested_struct_list_map_roundtrip() {
    let tmp = TempDir::new("copy_nested");
    let src_path = tmp.path().join("src_nested.parquet");
    let dst_path = tmp.path().join("copied_nested.parquet");
    let src_str = src_path.to_str().unwrap();
    let dst_str = dst_path.to_str().unwrap();

    let batch = build_nested_utf8_binary_batch();
    write_parquet_file(&src_path, &[batch], WriteOptions::new());

    let ctx = SessionContext::new();
    ctx.register_par1().unwrap();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE src_nested STORED AS PARQUET LOCATION '{src_str}'"
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    // Write nested Struct/List/Map via SQL COPY TO -> Par1Sink.
    ctx.sql(&format!(
        "COPY (SELECT id, name, raw, tags, st, mp FROM src_nested ORDER BY id) \
         TO '{dst_str}' STORED AS PARQUET"
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    // Read back via Par1Source and verify schema & rows match.
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE validate_parquet_nested STORED AS PARQUET LOCATION '{dst_str}'"
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let batches = ctx
        .sql("SELECT * FROM validate_parquet_nested ORDER BY id")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

    assert_eq!(batches[0].num_rows(), 3);
    let schema = batches[0].schema();
    assert_eq!(schema.field(1).data_type(), &DataType::Utf8View);
    assert_eq!(schema.field(2).data_type(), &DataType::BinaryView);
    match schema.field(3).data_type() {
        DataType::List(item) => assert_eq!(item.data_type(), &DataType::Utf8),
        other => panic!("expected List(Utf8), got {other:?}"),
    }
    match schema.field(4).data_type() {
        DataType::Struct(fields) => {
            assert_eq!(fields[1].data_type(), &DataType::Utf8);
            assert_eq!(fields[2].data_type(), &DataType::Binary);
        }
        other => panic!("expected Struct, got {other:?}"),
    }
    match schema.field(5).data_type() {
        DataType::Map(entries, _) => match entries.data_type() {
            DataType::Struct(kv) => assert_eq!(kv[0].data_type(), &DataType::Utf8),
            other => panic!("expected Map entries Struct, got {other:?}"),
        },
        other => panic!("expected Map, got {other:?}"),
    }

    let matched = collect_i32_col(
        ctx.sql("SELECT id FROM validate_parquet_nested WHERE array_has(tags, 'rust') ORDER BY id")
            .await
            .unwrap(),
        0,
    )
    .await;

    assert_eq!(matched, vec![Some(1), Some(3)]);
}

#[tokio::test]
async fn nested_columns_preserve_non_null_counts_and_is_not_null_filters() {
    let tmp = TempDir::new("nested_null_counts");
    let path = tmp.path().join("nested_nulls.parquet");
    let path_str = path.to_str().unwrap();

    let struct_fields = Fields::from(vec![Field::new("a", DataType::Int32, true)]);
    let map_entries_field = Arc::new(Field::new(
        "entries",
        DataType::Struct(Fields::from(vec![
            Field::new("keys", DataType::Utf8, false),
            Field::new("values", DataType::Int32, true),
        ])),
        false,
    ));

    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "xs",
            DataType::List(Arc::new(Field::new("item", DataType::Int32, true))),
            true,
        ),
        Field::new("st", DataType::Struct(struct_fields.clone()), true),
        Field::new(
            "mp",
            DataType::Map(Arc::clone(&map_entries_field), false),
            true,
        ),
    ]));

    // Three rows: [1], NULL, [2] across List, Struct, and Map columns.
    let xs = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::Int32, true)),
        OffsetBuffer::new(vec![0, 1, 1, 2].into()),
        Arc::new(Int32Array::from(vec![Some(1), Some(2)])),
        Some(NullBuffer::from(vec![true, false, true])),
    )) as ArrayRef;

    let st = Arc::new(StructArray::new(
        struct_fields,
        vec![Arc::new(Int32Array::from(vec![Some(10), None, Some(30)])) as ArrayRef],
        Some(NullBuffer::from(vec![true, false, true])),
    )) as ArrayRef;

    let map_entries = StructArray::new(
        Fields::from(vec![
            Field::new("keys", DataType::Utf8, false),
            Field::new("values", DataType::Int32, true),
        ]),
        vec![
            Arc::new(StringArray::from(vec!["k1", "k3"])) as ArrayRef,
            Arc::new(Int32Array::from(vec![Some(1), Some(3)])) as ArrayRef,
        ],
        None,
    );
    let mp = Arc::new(MapArray::new(
        map_entries_field,
        OffsetBuffer::new(vec![0, 1, 1, 2].into()),
        map_entries,
        Some(NullBuffer::from(vec![true, false, true])),
        false,
    )) as ArrayRef;

    let batch = RecordBatch::try_new(schema, vec![xs, st, mp]).unwrap();
    write_parquet_file(&path, &[batch], WriteOptions::new());

    let ctx = SessionContext::new();
    ctx.register_par1().unwrap();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE nested_nulls STORED AS PARQUET LOCATION '{path_str}'"
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    for col_name in ["xs", "st", "mp"] {
        let count_col = collect_i64_col(
            ctx.sql(&format!("SELECT COUNT({col_name}) FROM nested_nulls"))
                .await
                .unwrap(),
            0,
        )
        .await;
        assert_eq!(count_col, vec![Some(2)], "COUNT({col_name}) must be 2");

        let count_not_null = collect_i64_col(
            ctx.sql(&format!(
                "SELECT COUNT(*) FROM nested_nulls WHERE {col_name} IS NOT NULL"
            ))
            .await
            .unwrap(),
            0,
        )
        .await;
        assert_eq!(
            count_not_null,
            vec![Some(2)],
            "WHERE {col_name} IS NOT NULL must return 2"
        );

        let count_is_null = collect_i64_col(
            ctx.sql(&format!(
                "SELECT COUNT(*) FROM nested_nulls WHERE {col_name} IS NULL"
            ))
            .await
            .unwrap(),
            0,
        )
        .await;
        assert_eq!(
            count_is_null,
            vec![Some(1)],
            "WHERE {col_name} IS NULL must return 1"
        );
    }
}

#[tokio::test]
async fn coarsening_cast_preserves_composite_sort_and_distinct_count_accuracy() {
    let tmp = TempDir::new("cast_sort_distinct");
    let path = tmp.path().join("ts_sorted.parquet");
    let path_str = path.to_str().unwrap();

    // Physically sorted by `(ts_us ASC, k ASC)`: (1001us, 9), (1002us, 1).
    // Casting `ts` to millisecond precision collapses both timestamps to 1ms,
    // so the secondary key `k` is no longer ordered and distinct(ts) becomes 1.
    let file_schema = Arc::new(Schema::new(vec![
        Field::new(
            "ts",
            DataType::Timestamp(TimeUnit::Microsecond, None),
            false,
        ),
        Field::new("k", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&file_schema),
        vec![
            Arc::new(TimestampMicrosecondArray::from(vec![1001_i64, 1002_i64])),
            Arc::new(Int32Array::from(vec![9, 1])),
        ],
    )
    .unwrap();

    let opts = WriteOptions::new()
        .with_statistics(StatisticsLevel::Chunk)
        .with_row_group_distinct_counts(true)
        .with_sorting_columns(vec![
            SortingColumn::new(0, false, false),
            SortingColumn::new(1, false, false),
        ]);
    write_parquet_file(&path, &[batch], opts);

    let ctx = SessionContext::new();
    ctx.register_par1().unwrap();
    ctx.sql(&format!(
        "CREATE EXTERNAL TABLE s (ts TIMESTAMP(3) NOT NULL, k INT NOT NULL) \
         STORED AS PARQUET LOCATION '{path_str}'"
    ))
    .await
    .unwrap()
    .collect()
    .await
    .unwrap();

    let ordered_k = collect_i32_col(
        ctx.sql("SELECT ts, k FROM s ORDER BY ts, k LIMIT 1")
            .await
            .unwrap(),
        1,
    )
    .await;
    assert_eq!(
        ordered_k,
        vec![Some(1)],
        "ORDER BY ts, k LIMIT 1 must pick (1ms, 1), not (1ms, 9)"
    );

    let distinct_df = ctx
        .sql("SELECT COUNT(DISTINCT ts), COUNT(DISTINCT k) FROM s")
        .await
        .unwrap();
    let distinct_plan = distinct_df.clone().create_physical_plan().await.unwrap();
    assert!(
        plan_contains_par1_source(&distinct_plan),
        "COUNT(DISTINCT) must scan via Par1Source rather than folding Parquet distinct_count: {distinct_plan:?}"
    );
    let distinct_batches = distinct_df.collect().await.unwrap();
    let distinct_ts = distinct_batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    let distinct_k = distinct_batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(distinct_ts, 1, "COUNT(DISTINCT ts) after ms cast must be 1");
    assert_eq!(distinct_k, 2, "COUNT(DISTINCT k) must be 2");

    // Even when table types match file types exactly, single-RG Parquet
    // distinct_count is reported as Inexact so COUNT(DISTINCT) never folds into
    // PlaceholderRowExec without scanning.
    let same_type_df = ctx.read_par1(path_str, Par1Options::new()).await.unwrap();
    ctx.register_table("s_native", same_type_df.into_view())
        .unwrap();
    let native_distinct_df = ctx
        .sql("SELECT COUNT(DISTINCT ts), COUNT(DISTINCT k) FROM s_native")
        .await
        .unwrap();
    let native_plan = native_distinct_df
        .clone()
        .create_physical_plan()
        .await
        .unwrap();
    assert!(
        plan_contains_par1_source(&native_plan),
        "same-type COUNT(DISTINCT) must still scan via Par1Source: {native_plan:?}"
    );
    let native_batches = native_distinct_df.collect().await.unwrap();
    assert_eq!(
        native_batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        2
    );
    assert_eq!(
        native_batches[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        2
    );
}

#[tokio::test]
async fn pushdown_propagates_sql_runtime_error_on_null_in_dictionary_column() {
    let tmp = TempDir::new("opaque_null_err");
    let with_null_path = tmp.path().join("dict_with_null.parquet");
    let no_null_path = tmp.path().join("dict_no_null.parquet");

    let schema = Arc::new(Schema::new(vec![Field::new("i", DataType::Int32, true)]));
    let batch_with_null = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(vec![Some(1), None, Some(2)]))],
    )
    .unwrap();
    let batch_no_null = RecordBatch::try_new(
        schema,
        vec![Arc::new(Int32Array::from(vec![Some(1), Some(2)]))],
    )
    .unwrap();

    let write_opts = WriteOptions::new().with_dictionary(true);
    write_parquet_file(&with_null_path, &[batch_with_null], write_opts.clone());
    write_parquet_file(&no_null_path, &[batch_no_null], write_opts);

    let query = "SELECT i FROM t WHERE 10 / COALESCE(i, 0) > 0 ORDER BY i";

    for pushdown in [false, true] {
        let mut config = SessionConfig::new();
        config.options_mut().execution.parquet.pushdown_filters = pushdown;
        let ctx = SessionContext::new_with_config(config);
        ctx.register_par1_with_options(Par1Options::new().with_pushdown_filters(pushdown))
            .unwrap();
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE t STORED AS PARQUET LOCATION '{}'",
            with_null_path.to_str().unwrap()
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();

        let err = ctx
            .sql(query)
            .await
            .unwrap()
            .collect()
            .await
            .expect_err("10 / COALESCE(NULL, 0) must fail with divide-by-zero");
        assert!(
            err.to_string().contains("Divide by zero"),
            "pushdown={pushdown}: expected Divide by zero error, got: {err}"
        );
    }

    // When the file actually contains no NULLs, the same expression must succeed
    // under pushdown rather than failing eagerly during planning.
    let ctx_ok = SessionContext::new();
    ctx_ok.register_par1().unwrap();
    ctx_ok
        .sql(&format!(
            "CREATE EXTERNAL TABLE t STORED AS PARQUET LOCATION '{}'",
            no_null_path.to_str().unwrap()
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let ok_rows = collect_i32_col(ctx_ok.sql(query).await.unwrap(), 0).await;
    assert_eq!(ok_rows, vec![Some(1), Some(2)]);
}

#[tokio::test]
async fn float_widening_cast_requires_nan_free_proof_for_sort_ordering() {
    let tmp = TempDir::new("float_widen_sort");
    let collapse_path = tmp.path().join("collapse.parquet");
    let invert_path = tmp.path().join("invert.parquet");
    let finite_path = tmp.path().join("finite.parquet");

    let snan_p1 = f32::from_bits(0x7f80_0001);
    let snan_p2 = f32::from_bits(0x7f80_0002);
    let qnan_p1 = f32::from_bits(0x7fc0_0001);

    // Sanity-check IEEE 754 f32 -> f64 quietization behavior on this host.
    assert_eq!(snan_p1.total_cmp(&qnan_p1), std::cmp::Ordering::Less);
    assert_eq!(
        f64::from(snan_p1).to_bits(),
        f64::from(qnan_p1).to_bits(),
        "widening quietizes +sNaN(1) and +qNaN(1) to identical f64 bits"
    );
    assert_eq!(snan_p2.total_cmp(&qnan_p1), std::cmp::Ordering::Less);
    assert_eq!(
        f64::from(snan_p2).total_cmp(&f64::from(qnan_p1)),
        std::cmp::Ordering::Greater,
        "widening inverts +sNaN(2) < +qNaN(1) under f64::total_cmp"
    );

    let file_schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Float32, false),
        Field::new("k", DataType::Int32, false),
    ]));

    // 1. Composite tie-breaker collapse: sorted in Float32 by (ts, k) as
    // [(+sNaN(1), 9), (+qNaN(1), 1)]. Both widen to the same f64 qNaN, so
    // ORDER BY ts ASC NULLS LAST, k ASC NULLS LAST LIMIT 1 must pick k = 1.
    let collapse_batch = RecordBatch::try_new(
        Arc::clone(&file_schema),
        vec![
            Arc::new(Float32Array::from(vec![snan_p1, qnan_p1])),
            Arc::new(Int32Array::from(vec![9, 1])),
        ],
    )
    .unwrap();
    write_parquet_file(
        &collapse_path,
        &[collapse_batch],
        WriteOptions::new()
            .with_statistics(StatisticsLevel::Chunk)
            .with_sorting_columns(vec![
                SortingColumn::new(0, false, false),
                SortingColumn::new(1, false, false),
            ]),
    );

    // 2. Single-key order inversion: sorted in Float32 by (ts) as
    // [(+sNaN(2), 9), (+qNaN(1), 1)]. Widening to f64 inverts their total_cmp
    // order, so ORDER BY ts ASC NULLS LAST LIMIT 1 must pick k = 1.
    let invert_batch = RecordBatch::try_new(
        Arc::clone(&file_schema),
        vec![
            Arc::new(Float32Array::from(vec![snan_p2, qnan_p1])),
            Arc::new(Int32Array::from(vec![9, 1])),
        ],
    )
    .unwrap();
    write_parquet_file(
        &invert_path,
        &[invert_batch],
        WriteOptions::new()
            .with_statistics(StatisticsLevel::Chunk)
            .with_sorting_columns(vec![SortingColumn::new(0, false, false)]),
    );

    // 3. NaN-free Float32 -> Float64 with StatisticsLevel::Chunk: nan_count == 0
    // proves widening is strictly monotonic, so ordering is advertised and
    // SortExec is elided.
    let finite_batch = RecordBatch::try_new(
        Arc::clone(&file_schema),
        vec![
            Arc::new(Float32Array::from(vec![1.0_f32, 1.0_f32, 2.5_f32])),
            Arc::new(Int32Array::from(vec![1, 9, 3])),
        ],
    )
    .unwrap();
    write_parquet_file(
        &finite_path,
        &[finite_batch],
        WriteOptions::new()
            .with_statistics(StatisticsLevel::Chunk)
            .with_sorting_columns(vec![
                SortingColumn::new(0, false, false),
                SortingColumn::new(1, false, false),
            ]),
    );

    let ctx = SessionContext::new();
    ctx.register_par1().unwrap();
    for (table, path) in [
        ("s_collapse", &collapse_path),
        ("s_invert", &invert_path),
        ("s_finite", &finite_path),
    ] {
        ctx.sql(&format!(
            "CREATE EXTERNAL TABLE {table} (ts DOUBLE NOT NULL, k INT NOT NULL) \
             STORED AS PARQUET LOCATION '{}'",
            path.to_str().unwrap()
        ))
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    }

    let collapse_df = ctx
        .sql("SELECT ts, k FROM s_collapse ORDER BY ts ASC NULLS LAST, k ASC NULLS LAST LIMIT 1")
        .await
        .unwrap();
    let collapse_plan = collapse_df.clone().create_physical_plan().await.unwrap();
    assert!(plan_contains_par1_source(&collapse_plan));
    assert!(
        plan_contains_sort_exec(&collapse_plan),
        "NaN-containing Float32 -> Float64 must keep SortExec: {collapse_plan:?}"
    );
    assert_eq!(collect_i32_col(collapse_df, 1).await, vec![Some(1)]);

    let invert_df = ctx
        .sql("SELECT k FROM s_invert ORDER BY ts ASC NULLS LAST LIMIT 1")
        .await
        .unwrap();
    let invert_plan = invert_df.clone().create_physical_plan().await.unwrap();
    assert!(plan_contains_par1_source(&invert_plan));
    assert!(
        plan_contains_sort_exec(&invert_plan),
        "NaN-containing Float32 -> Float64 must keep SortExec: {invert_plan:?}"
    );
    assert_eq!(collect_i32_col(invert_df, 0).await, vec![Some(1)]);

    let finite_df = ctx
        .sql("SELECT ts, k FROM s_finite ORDER BY ts ASC NULLS LAST, k ASC NULLS LAST LIMIT 2")
        .await
        .unwrap();
    let finite_plan = finite_df.clone().create_physical_plan().await.unwrap();
    assert!(plan_contains_par1_source(&finite_plan));
    assert!(
        !plan_contains_sort_exec(&finite_plan),
        "NaN-free Float32 -> Float64 with Chunk stats should elide SortExec: {finite_plan:?}"
    );
    assert_eq!(collect_i32_col(finite_df, 1).await, vec![Some(1), Some(9)]);
}
