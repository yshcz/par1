//! End-to-end SQL and DataFrame quickstart for `par1-datafusion`.
//!
//! Demonstrates registering `par1` as DataFusion's Parquet format, writing a
//! Parquet file via SQL `COPY ... TO ... STORED AS PARQUET`, querying it back
//! with SQL filter pushdown and TopK ordering, and reading it via
//! [`Par1SessionContextExt::read_par1`].
//!
//! Run with:
//!
//! ```bash
//! cargo run -p par1-datafusion --example sql_quickstart --all-features
//! ```

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use arrow_array::{Float64Array, Int64Array, RecordBatch};
use datafusion_common::{DataFusionError, Result, ScalarValue};
use par1_datafusion::datafusion::prelude::{SessionContext, col, lit};
use par1_datafusion::{Par1Options, Par1SessionContextExt};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());

        let path = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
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

fn collect_event_rows(batches: &[RecordBatch]) -> Result<Vec<(i64, String, f64)>> {
    let mut rows = Vec::new();
    for batch in batches {
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| DataFusionError::Internal("expected Int64 id column".into()))?;

        let regions = batch.column(1);
        let latencies = batch
            .column(2)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| {
                DataFusionError::Internal("expected Float64 latency_ms column".into())
            })?;

        for row_idx in 0..batch.num_rows() {
            let region = ScalarValue::try_from_array(regions, row_idx)?.to_string();
            rows.push((ids.value(row_idx), region, latencies.value(row_idx)));
        }
    }
    Ok(rows)
}

#[tokio::main]
async fn main() -> Result<()> {
    let temp_dir = TempDir::new("par1_datafusion_quickstart")?;
    let parquet_path = temp_dir.path().join("events.parquet");
    let parquet_path_str = parquet_path
        .to_str()
        .ok_or_else(|| DataFusionError::Internal("non-UTF-8 temporary path".into()))?;

    let ctx = SessionContext::new();
    ctx.register_par1()?;

    // 1. Write Parquet via SQL COPY TO ... STORED AS PARQUET (Par1Format -> Par1Sink).
    let copy_sql = format!(
        "COPY (
            SELECT column1 AS id, column2 AS region, column3 AS latency_ms
            FROM (VALUES
                (1, 'us-east', 12.4),
                (2, 'eu-west', 48.1),
                (3, 'us-east',  7.8),
                (4, 'ap-east', 19.5),
                (5, 'us-west',  9.2)
            )
        ) TO '{parquet_path_str}' STORED AS PARQUET"
    );

    ctx.sql(&copy_sql).await?.collect().await?;

    let file_size = fs::metadata(&parquet_path)?.len();
    println!("Wrote Parquet via Par1Sink: {file_size} bytes");

    // 2. Register and query via SQL with filter pushdown and TopK ordering.
    let ddl =
        format!("CREATE EXTERNAL TABLE events STORED AS PARQUET LOCATION '{parquet_path_str}'");

    ctx.sql(&ddl).await?.collect().await?;

    let sql_batches = ctx
        .sql(
            "SELECT id, region, latency_ms
             FROM events
             WHERE region != 'eu-west' AND latency_ms < 15.0
             ORDER BY latency_ms ASC
             LIMIT 3",
        )
        .await?
        .collect()
        .await?;

    let sql_rows = collect_event_rows(&sql_batches)?;
    assert_eq!(
        sql_rows,
        vec![
            (3, "us-east".to_string(), 7.8),
            (5, "us-west".to_string(), 9.2),
            (1, "us-east".to_string(), 12.4),
        ]
    );
    println!("SQL filter + TopK rows ({}):", sql_rows.len());
    for (id, region, latency_ms) in &sql_rows {
        println!("  id={id} region={region} latency_ms={latency_ms:.1}");
    }

    // 3. Read back through Par1SessionContextExt::read_par1 with DataFrame filters.
    let df_batches = ctx
        .read_par1(parquet_path_str, Par1Options::new())
        .await?
        .filter(col("region").eq(lit("us-east")))?
        .sort(vec![col("id").sort(true, false)])?
        .collect()
        .await?;

    let df_rows = collect_event_rows(&df_batches)?;
    assert_eq!(
        df_rows,
        vec![
            (1, "us-east".to_string(), 12.4),
            (3, "us-east".to_string(), 7.8),
        ]
    );
    println!("DataFrame read_par1 rows ({}):", df_rows.len());
    for (id, region, latency_ms) in &df_rows {
        println!("  id={id} region={region} latency_ms={latency_ms:.1}");
    }

    Ok(())
}
