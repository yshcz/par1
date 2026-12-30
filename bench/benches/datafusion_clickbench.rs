//! DataFusion ClickBench SQL and multi-file simulated-RTT benchmark harness.
//!
//! Benchmarks DataFusion SQL execution over ClickBench `hits_1.parquet`
//! (105 columns, 1,000,000 rows) across Parquet format backends:
//! - `default`: DataFusion built-in `ParquetFormat` (`pushdown_filters = false`).
//! - `pushdown`: DataFusion built-in `ParquetFormat` (`pushdown_filters = true`,
//!   `reorder_filters = true`).
//! - `par1`: `par1-datafusion` (`Par1Format`).
//!
//! Also includes a multi-file simulated-RTT `ObjectStore` suite that splits
//! `hits_1.parquet` into multiple multi-row-group Parquet files in memory and
//! injects configurable async latency per object-store read while counting
//! exact I/O request rounds and bytes transferred.
//!
//! External data is never downloaded during benchmark execution. Fetch it first
//! with `./scripts/fetch-bench-data clickbench`.
//!
//! Environment variables:
//! - `PAR1_CLICKBENCH_FILE`: explicit path to `hits_1.parquet`.
//! - `PAR1_BENCH_DATA_DIR`: root directory holding `clickbench/hits_1.parquet`
//!   (defaults to `${XDG_CACHE_HOME:-$HOME/.cache}/par1/bench-data`).
//! - `PAR1_BENCH_CASES`: comma-separated query names (e.g. `Q1,Q20,Rtt_PointLookup`).
//! - `PAR1_BEST=<reps>`: alternating best-of-`reps` timing table instead of Criterion.
//! - `PAR1_DF_BACKENDS`: comma-separated backends (`default`, `pushdown`, `par1`;
//!   defaults to `default,pushdown,par1`).
//! - `PAR1_DF_THREADS`: `1`, `all`, or an explicit positive thread count
//!   (controls both Tokio worker threads and DataFusion `target_partitions`;
//!   defaults to `all`).
//! - `PAR1_DF_CACHE`: `warm`, `cold`, or `both` metadata cache mode
//!   (defaults to `warm`).
//! - `PAR1_RTT_MS`: simulated async RTT in milliseconds per object-store RPC
//!   for `Rtt_*` multi-file cases (defaults to `2`).
//! - `PAR1_RTT_FILES`: number of Parquet files generated for the multi-file
//!   RTT dataset (defaults to `8`).

use std::fmt;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array, Decimal128Array,
    FixedSizeBinaryArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, LargeBinaryArray, LargeStringArray, RecordBatch, StringArray, StringViewArray,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use async_trait::async_trait;
use bytes::Bytes;
use criterion::{Criterion, Throughput};
use datafusion::datasource::MemTable;
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::prelude::{SessionConfig, SessionContext};
use futures::TryStreamExt;
use futures::stream::BoxStream;
use object_store::memory::InMemory;
use object_store::path::Path as ObjectPath;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, OBJECT_STORE_COALESCE_DEFAULT,
    ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions, PutPayload,
    PutResult, Result as StoreResult, coalesce_ranges,
};
use par1_arrow::reader::{
    Columns, OpenOptions, PageIndexPolicy, ParquetFile, ScanOptions, SchemaOptions,
};
use par1_arrow::writer::{
    BloomFilterOptions, ColumnOptions, ColumnPath, Compression, ParquetWriter, StatisticsLevel,
    WriteOptions, ZstdLevel,
};
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};
use url::Url;

const BATCH_SIZE: usize = 8192;
const CLICKBENCH_REL_PATH: &str = "clickbench/hits_1.parquet";
const DEFAULT_RTT_MS: u64 = 2;
const DEFAULT_RTT_FILES: usize = 8;
const MULTI_FILE_RG_ROWS: usize = 31_250;

const MULTI_FILE_COLUMNS: &[&str] = &[
    "WatchID",
    "EventTime",
    "EventDate",
    "CounterID",
    "UserID",
    "AdvEngineID",
    "IsRefresh",
    "DontCountHits",
    "TraficSourceID",
    "MobilePhoneModel",
    "SearchPhrase",
    "URL",
    "Title",
    "Referer",
];

/// Parquet backend configuration under test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backend {
    /// DataFusion built-in `ParquetFormat` with `pushdown_filters = false`.
    BuiltinDefault,
    /// DataFusion built-in `ParquetFormat` with `pushdown_filters = true` and `reorder_filters = true`.
    BuiltinPushdown,
    /// `par1-datafusion` (`Par1Format`).
    Par1,
}

impl Backend {
    fn label(self) -> &'static str {
        match self {
            Self::BuiltinDefault => "default",
            Self::BuiltinPushdown => "pushdown",
            Self::Par1 => "par1",
        }
    }

    fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" | "builtin_default" => Self::BuiltinDefault,
            "pushdown" | "builtin_pushdown" => Self::BuiltinPushdown,
            "par1" => Self::Par1,
            other => panic!(
                "unknown backend {other:?} in PAR1_DF_BACKENDS (expected default, pushdown, or par1)"
            ),
        }
    }

    fn pushdown_filters(self) -> bool {
        match self {
            Self::BuiltinDefault => false,
            Self::BuiltinPushdown | Self::Par1 => true,
        }
    }

    fn reorder_filters(self) -> bool {
        match self {
            Self::BuiltinDefault => false,
            Self::BuiltinPushdown | Self::Par1 => true,
        }
    }
}

/// Metadata cache policy for benchmark runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheMode {
    /// Pre-warm `FileMetadataCache` and `FileStatisticsCache` before timing.
    Warm,
    /// Clear `FileMetadataCache` and `FileStatisticsCache` before every timed iteration.
    Cold,
}

impl CacheMode {
    fn label(self) -> &'static str {
        match self {
            Self::Warm => "warm",
            Self::Cold => "cold",
        }
    }
}

/// Which dataset table a query targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DatasetKind {
    /// Single-file `hits_1.parquet` backed by a zero-latency in-memory store.
    SingleFile,
    /// Multi-file partitioned ClickBench slice backed by a simulated-RTT store.
    MultiFileRtt,
}

/// Verification strategy for comparing query results across backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VerifyMode {
    /// Exact order-independent multiset verification over every projected column.
    FullMultiset,
    /// Exact ordered sequence verification over the named sort-key column plus
    /// total row count (suitable for `ORDER BY key LIMIT k` queries without a
    /// tie-breaking column).
    OrderedColumn(&'static str),
}

struct BenchQuery {
    name: &'static str,
    dataset: DatasetKind,
    verify: VerifyMode,
    sql: &'static str,
}

fn queries() -> &'static [BenchQuery] {
    &[
        // Full / narrow scans (Q0 family)
        BenchQuery {
            name: "Q0_count",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: "SELECT COUNT(*) FROM hits",
        },
        BenchQuery {
            name: "Q0_narrow",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "WatchID", "EventTime", "UserID", "URL" FROM hits"#,
        },
        BenchQuery {
            name: "Q0_wide",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: "SELECT * FROM hits",
        },
        // Selective equality / range / IN & GROUP BY aggregations
        BenchQuery {
            name: "Q1",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT COUNT(*) FROM hits WHERE "AdvEngineID" <> 0"#,
        },
        BenchQuery {
            name: "Q10",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "MobilePhoneModel", COUNT(DISTINCT "UserID") AS u
                    FROM hits
                    WHERE "MobilePhoneModel" <> ''
                    GROUP BY "MobilePhoneModel"
                    ORDER BY u DESC, "MobilePhoneModel" ASC
                    LIMIT 10"#,
        },
        BenchQuery {
            name: "Q11",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "MobilePhone", "MobilePhoneModel", COUNT(DISTINCT "UserID") AS u
                    FROM hits
                    WHERE "MobilePhoneModel" <> ''
                    GROUP BY "MobilePhone", "MobilePhoneModel"
                    ORDER BY u DESC, "MobilePhone" ASC, "MobilePhoneModel" ASC
                    LIMIT 10"#,
        },
        BenchQuery {
            name: "Q12",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "SearchPhrase", COUNT(*) AS c
                    FROM hits
                    WHERE "SearchPhrase" <> ''
                    GROUP BY "SearchPhrase"
                    ORDER BY c DESC, "SearchPhrase" ASC
                    LIMIT 10"#,
        },
        BenchQuery {
            name: "Q13",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "SearchPhrase", COUNT(DISTINCT "UserID") AS u
                    FROM hits
                    WHERE "SearchPhrase" <> ''
                    GROUP BY "SearchPhrase"
                    ORDER BY u DESC, "SearchPhrase" ASC
                    LIMIT 10"#,
        },
        BenchQuery {
            name: "Q14",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "SearchEngineID", "SearchPhrase", COUNT(*) AS c
                    FROM hits
                    WHERE "SearchPhrase" <> ''
                    GROUP BY "SearchEngineID", "SearchPhrase"
                    ORDER BY c DESC, "SearchEngineID" ASC, "SearchPhrase" ASC
                    LIMIT 10"#,
        },
        BenchQuery {
            name: "Q19",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "UserID", "WatchID", "URL"
                    FROM hits
                    WHERE "UserID" = 3233473875476175636"#,
        },
        BenchQuery {
            name: "Q19_range",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "CounterID", "EventDate", "URL"
                    FROM hits
                    WHERE "CounterID" = 62 AND "EventDate" >= 15890 AND "EventDate" <= 15900"#,
        },
        BenchQuery {
            name: "Q40_in",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "URLHash", "EventDate", COUNT(*) AS page_views
                    FROM hits
                    WHERE "CounterID" = 62
                      AND "IsRefresh" = 0
                      AND "TraficSourceID" IN (-1, 6)
                      AND "RefererHash" = 3594120000172545465
                    GROUP BY "URLHash", "EventDate"
                    ORDER BY page_views DESC, "URLHash" ASC, "EventDate" ASC
                    LIMIT 10"#,
        },
        // LIKE / NOT LIKE
        BenchQuery {
            name: "Q20",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT COUNT(*) FROM hits WHERE "URL" LIKE '%google%'"#,
        },
        BenchQuery {
            name: "Q21",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "SearchPhrase", MIN("URL"), COUNT(*) AS c
                    FROM hits
                    WHERE "URL" LIKE '%google%' AND "SearchPhrase" <> ''
                    GROUP BY "SearchPhrase"
                    ORDER BY c DESC, "SearchPhrase" ASC
                    LIMIT 10"#,
        },
        BenchQuery {
            name: "Q22",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "SearchPhrase", MIN("URL"), MIN("Title"), COUNT(*) AS c,
                           COUNT(DISTINCT "UserID")
                    FROM hits
                    WHERE "Title" LIKE '%Google%'
                      AND "URL" NOT LIKE '%google%'
                      AND "SearchPhrase" <> ''
                    GROUP BY "SearchPhrase"
                    ORDER BY c DESC, "SearchPhrase" ASC
                    LIMIT 10"#,
        },
        BenchQuery {
            name: "Q23",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::OrderedColumn("EventTime"),
            sql: r#"SELECT *
                    FROM hits
                    WHERE "URL" LIKE '%google%'
                    ORDER BY "EventTime" ASC
                    LIMIT 10"#,
        },
        // GROUP BY + selective filter
        BenchQuery {
            name: "Q30",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "SearchEngineID", "ClientIP", COUNT(*) AS c,
                           SUM("IsRefresh"), AVG("ResolutionWidth")
                    FROM hits
                    WHERE "SearchPhrase" <> ''
                    GROUP BY "SearchEngineID", "ClientIP"
                    ORDER BY c DESC, "SearchEngineID" ASC, "ClientIP" ASC
                    LIMIT 10"#,
        },
        // ORDER BY ... LIMIT TopK (NULLS LAST and NULLS FIRST)
        BenchQuery {
            name: "Q24_topk",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::OrderedColumn("EventTime"),
            sql: r#"SELECT "SearchPhrase", "EventTime"
                    FROM hits
                    WHERE "SearchPhrase" <> ''
                    ORDER BY "EventTime" ASC NULLS LAST
                    LIMIT 10"#,
        },
        BenchQuery {
            name: "TopK_NullsLast",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::OrderedColumn("EventTime"),
            sql: r#"SELECT "WatchID", "EventTime", "UserID", "URL"
                    FROM hits
                    ORDER BY "EventTime" DESC NULLS LAST
                    LIMIT 20"#,
        },
        BenchQuery {
            name: "TopK_NullsFirst",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::OrderedColumn("EventTime"),
            sql: r#"SELECT "WatchID", "EventTime", "UserID", "URL"
                    FROM hits
                    ORDER BY "EventTime" ASC NULLS FIRST
                    LIMIT 20"#,
        },
        // HashJoin dynamic filters (small dimension table + selective self-join)
        BenchQuery {
            name: "Join_DimUsers",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT h."WatchID", h."EventTime", h."URL", d.label
                    FROM hits h
                    INNER JOIN dim_users d ON h."UserID" = d.user_id"#,
        },
        BenchQuery {
            name: "Join_Self",
            dataset: DatasetKind::SingleFile,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT h."WatchID", h."EventTime", h."UserID"
                    FROM hits h
                    INNER JOIN (
                        SELECT DISTINCT "UserID"
                        FROM hits
                        WHERE "AdvEngineID" = 2
                        ORDER BY "UserID" ASC
                        LIMIT 16
                    ) s ON h."UserID" = s."UserID""#,
        },
        // Multi-file + simulated-RTT ObjectStore suite
        BenchQuery {
            name: "Rtt_PointLookup",
            dataset: DatasetKind::MultiFileRtt,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "WatchID", "URL", "Title"
                    FROM hits_multi
                    WHERE "UserID" = 3233473875476175636"#,
        },
        BenchQuery {
            name: "Rtt_SelectiveLike",
            dataset: DatasetKind::MultiFileRtt,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "WatchID", "EventTime", "URL", "Title", "Referer"
                    FROM hits_multi
                    WHERE "URL" LIKE '%google%'"#,
        },
        BenchQuery {
            name: "Rtt_MultiFilter",
            dataset: DatasetKind::MultiFileRtt,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT "WatchID", "URL", "Title", "Referer"
                    FROM hits_multi
                    WHERE "CounterID" = 62 AND "IsRefresh" = 0 AND "AdvEngineID" <> 0"#,
        },
        BenchQuery {
            name: "Rtt_TopK",
            dataset: DatasetKind::MultiFileRtt,
            verify: VerifyMode::OrderedColumn("EventTime"),
            sql: r#"SELECT "WatchID", "EventTime", "URL", "Title"
                    FROM hits_multi
                    ORDER BY "EventTime" ASC NULLS LAST
                    LIMIT 20"#,
        },
        BenchQuery {
            name: "Rtt_Join",
            dataset: DatasetKind::MultiFileRtt,
            verify: VerifyMode::FullMultiset,
            sql: r#"SELECT h."WatchID", h."EventTime", h."URL", d.label
                    FROM hits_multi h
                    INNER JOIN dim_users d ON h."UserID" = d.user_id"#,
        },
    ]
}

#[derive(Default)]
struct IoCounters {
    rpc_calls: AtomicUsize,
    head_calls: AtomicUsize,
    get_ranges_calls: AtomicUsize,
    get_ranges_subrequests: AtomicUsize,
    bytes_read: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default)]
struct IoSnapshot {
    rpc_calls: usize,
    head_calls: usize,
    get_ranges_calls: usize,
    get_ranges_subrequests: usize,
    bytes_read: u64,
}

impl IoCounters {
    fn reset(&self) {
        self.rpc_calls.store(0, Ordering::Release);
        self.head_calls.store(0, Ordering::Release);
        self.get_ranges_calls.store(0, Ordering::Release);
        self.get_ranges_subrequests.store(0, Ordering::Release);
        self.bytes_read.store(0, Ordering::Release);
    }

    fn snapshot(&self) -> IoSnapshot {
        IoSnapshot {
            rpc_calls: self.rpc_calls.load(Ordering::Acquire),
            head_calls: self.head_calls.load(Ordering::Acquire),
            get_ranges_calls: self.get_ranges_calls.load(Ordering::Acquire),
            get_ranges_subrequests: self.get_ranges_subrequests.load(Ordering::Acquire),
            bytes_read: self.bytes_read.load(Ordering::Acquire),
        }
    }
}

/// In-memory `ObjectStore` wrapper with optional simulated per-RPC async RTT
/// and exact request/byte instrumentation.
///
/// - When `rtt == Duration::ZERO`, `get_ranges` forwards directly to `InMemory`
///   for zero-copy CPU-bound measurements while counting one batched RPC and the
///   exact sum of requested range bytes.
/// - When `rtt > Duration::ZERO`, `get_ranges` delegates to
///   [`object_store::coalesce_ranges`] with [`OBJECT_STORE_COALESCE_DEFAULT`]
///   (matching remote S3/GCS HTTP range coalescing), so each coalesced GET
///   incurs `rtt` and is accounted in `rpc_calls` and `bytes_read` identically
///   to direct `get_opts` callers.
struct LatencyObjectStore {
    inner: Arc<InMemory>,
    rtt: Duration,
    counters: Arc<IoCounters>,
}

impl LatencyObjectStore {
    fn new(rtt: Duration) -> (Arc<Self>, Arc<IoCounters>) {
        let counters = Arc::new(IoCounters::default());
        let store = Arc::new(Self {
            inner: Arc::new(InMemory::new()),
            rtt,
            counters: Arc::clone(&counters),
        });
        (store, counters)
    }

    async fn put_bytes(&self, path: &str, data: Bytes) {
        self.inner
            .put(&ObjectPath::from(path), PutPayload::from_bytes(data))
            .await
            .expect("in-memory put failed");
    }
}

impl fmt::Debug for LatencyObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LatencyObjectStore")
            .field("rtt", &self.rtt)
            .finish()
    }
}

impl fmt::Display for LatencyObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LatencyObjectStore(rtt={}ms)", self.rtt.as_millis())
    }
}

#[async_trait]
impl ObjectStore for LatencyObjectStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: PutPayload,
        opts: PutOptions,
    ) -> StoreResult<PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: PutMultipartOptions,
    ) -> StoreResult<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(&self, location: &ObjectPath, options: GetOptions) -> StoreResult<GetResult> {
        self.counters.rpc_calls.fetch_add(1, Ordering::AcqRel);
        if options.head {
            self.counters.head_calls.fetch_add(1, Ordering::AcqRel);
        }
        if !self.rtt.is_zero() {
            tokio::time::sleep(self.rtt).await;
        }
        let is_head = options.head;
        let result = self.inner.get_opts(location, options).await?;
        if !is_head {
            let len = result.range.end.saturating_sub(result.range.start);
            self.counters.bytes_read.fetch_add(len, Ordering::AcqRel);
        }
        Ok(result)
    }

    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> StoreResult<Vec<Bytes>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        self.counters
            .get_ranges_calls
            .fetch_add(1, Ordering::AcqRel);
        self.counters
            .get_ranges_subrequests
            .fetch_add(ranges.len(), Ordering::AcqRel);
        if !self.rtt.is_zero() {
            return coalesce_ranges(
                ranges,
                |range| self.get_range(location, range),
                OBJECT_STORE_COALESCE_DEFAULT,
            )
            .await;
        }
        self.counters.rpc_calls.fetch_add(1, Ordering::AcqRel);
        let out = self.inner.get_ranges(location, ranges).await?;
        let total: u64 = out.iter().map(|b| b.len() as u64).sum();
        self.counters.bytes_read.fetch_add(total, Ordering::AcqRel);
        Ok(out)
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, StoreResult<ObjectPath>>,
    ) -> BoxStream<'static, StoreResult<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&ObjectPath>) -> BoxStream<'static, StoreResult<ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(&self, prefix: Option<&ObjectPath>) -> StoreResult<ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: CopyOptions,
    ) -> StoreResult<()> {
        self.inner.copy_opts(from, to, options).await
    }
}

fn resolve_hits_1_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("PAR1_CLICKBENCH_FILE")
        && !explicit.is_empty()
    {
        let p = PathBuf::from(&explicit);
        assert!(
            p.is_file(),
            "PAR1_CLICKBENCH_FILE does not exist: {}",
            p.display()
        );
        return p;
    }

    let root = if let Ok(dir) = std::env::var("PAR1_BENCH_DATA_DIR")
        && !dir.is_empty()
    {
        PathBuf::from(dir)
    } else {
        std::env::var("XDG_CACHE_HOME")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var("HOME")
                    .ok()
                    .filter(|s| !s.is_empty())
                    .map(|h| PathBuf::from(h).join(".cache"))
            })
            .map(|base| base.join("par1").join("bench-data"))
            .expect(
                "cannot locate bench-data directory: set PAR1_BENCH_DATA_DIR, \
                 XDG_CACHE_HOME, or HOME",
            )
    };

    let p = root.join(CLICKBENCH_REL_PATH);
    assert!(
        p.is_file(),
        "clickbench dataset not found at {}\n\
         fetch it with: ./scripts/fetch-bench-data clickbench",
        p.display()
    );
    p
}

fn load_file_bytes(path: &Path) -> Bytes {
    let raw =
        std::fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert!(
        raw.len() >= 12 && &raw[..4] == b"PAR1" && &raw[raw.len() - 4..] == b"PAR1",
        "invalid Parquet file at {} (missing PAR1 magic); re-fetch with: ./scripts/fetch-bench-data clickbench",
        path.display()
    );
    Bytes::from(raw)
}

/// Extract deterministic `UserID` samples from `hits_1.parquet` for the small
/// `dim_users` HashJoin dimension table, and optionally build the multi-file
/// Parquet slices for simulated-RTT benchmarks.
fn prepare_datasets(
    hits_bytes: &Bytes,
    build_multi_file: bool,
    num_files: usize,
) -> (RecordBatch, Vec<(String, Bytes)>) {
    let schema_opts = SchemaOptions::new()
        .with_force_view_types(true)
        .with_binary_as_string(true);
    let open_opts = OpenOptions::new()
        .with_page_index(PageIndexPolicy::Skip)
        .with_schema(schema_opts);
    let meta =
        ParquetFile::open(hits_bytes, open_opts).expect("failed to open hits_1.parquet metadata");

    let columns = if build_multi_file {
        Columns::names(MULTI_FILE_COLUMNS.iter().copied())
    } else {
        Columns::names(["UserID"])
    };
    let read_opts = ScanOptions::new()
        .with_batch_size(65_536)
        .with_columns(columns);
    let reader = meta
        .scan(read_opts)
        .expect("failed to construct ParquetReader for fixture prep")
        .into_reader(hits_bytes.clone());

    let mut dim_user_ids: Vec<i64> = vec![3_233_473_875_476_175_636];
    let mut all_batches: Vec<RecordBatch> = Vec::new();
    let mut total_rows: usize = 0;

    for batch_res in reader {
        let batch = batch_res.expect("failed reading hits_1.parquet batch");
        let uid_idx = batch
            .schema()
            .index_of("UserID")
            .expect("UserID column missing");
        let uid_col = batch
            .column(uid_idx)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("UserID must be Int64");
        if dim_user_ids.len() < 8 && !uid_col.is_empty() {
            let sample = uid_col.value(uid_col.len() / 2);
            if !dim_user_ids.contains(&sample) {
                dim_user_ids.push(sample);
            }
        }
        total_rows += batch.num_rows();
        if build_multi_file {
            all_batches.push(batch);
        }
    }

    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("user_id", DataType::Int64, false),
        Field::new("label", DataType::Utf8View, false),
    ]));
    let labels: Vec<String> = (0..dim_user_ids.len())
        .map(|i| format!("cohort_{i}"))
        .collect();
    let dim_batch = RecordBatch::try_new(
        dim_schema,
        vec![
            Arc::new(Int64Array::from(dim_user_ids)),
            Arc::new(StringViewArray::from(
                labels.iter().map(String::as_str).collect::<Vec<_>>(),
            )),
        ],
    )
    .expect("failed to build dim_users batch");

    if !build_multi_file {
        return (dim_batch, Vec::new());
    }

    assert!(num_files > 0, "PAR1_RTT_FILES must be positive");
    let schema = all_batches[0].schema();
    let rows_per_file = total_rows.div_ceil(num_files);

    let mut files = Vec::with_capacity(num_files);
    let mut file_idx = 0usize;
    let mut current_rows = 0usize;
    let mut writer_buf = Vec::<u8>::new();

    let make_writer = |buf: Vec<u8>| {
        let opts = WriteOptions::new()
            .with_max_row_group_rows(Some(MULTI_FILE_RG_ROWS))
            .with_compression(Compression::ZSTD(ZstdLevel::default()))
            .with_statistics(StatisticsLevel::Page)
            .with_column(
                ColumnPath::from("UserID"),
                ColumnOptions::new().with_bloom_filter(Some(BloomFilterOptions::new())),
            );
        ParquetWriter::try_new_with(buf, Arc::clone(&schema), opts)
            .expect("failed to initialize multi-file ParquetWriter")
    };

    let mut writer = make_writer(writer_buf);
    for batch in &all_batches {
        let mut offset = 0usize;
        while offset < batch.num_rows() {
            let remaining_in_file = rows_per_file.saturating_sub(current_rows);
            let take = remaining_in_file.min(batch.num_rows() - offset);
            let slice = batch.slice(offset, take);
            writer
                .write(&slice)
                .expect("failed writing multi-file slice");
            offset += take;
            current_rows += take;

            if current_rows >= rows_per_file && file_idx + 1 < num_files {
                let (_meta, buf) = writer
                    .finish_into_inner()
                    .expect("failed closing multi-file writer");
                files.push((
                    format!("multi/part_{file_idx:03}.parquet"),
                    Bytes::from(buf),
                ));
                file_idx += 1;
                current_rows = 0;
                writer_buf = Vec::new();
                writer = make_writer(writer_buf);
            }
        }
    }
    let (_meta, buf) = writer
        .finish_into_inner()
        .expect("failed closing final multi-file writer");
    files.push((
        format!("multi/part_{file_idx:03}.parquet"),
        Bytes::from(buf),
    ));

    (dim_batch, files)
}

struct BenchFixture {
    hits_len: usize,
    multi_file_count: usize,
    multi_total_bytes: usize,
    single_store: Arc<LatencyObjectStore>,
    single_counters: Arc<IoCounters>,
    rtt_store: Arc<LatencyObjectStore>,
    rtt_counters: Arc<IoCounters>,
    dim_users: RecordBatch,
    rtt_ms: u64,
}

impl BenchFixture {
    fn load(rt: &Runtime, need_rtt: bool, rtt_ms: u64, num_files: usize) -> Self {
        let path = resolve_hits_1_path();
        let hits_bytes = load_file_bytes(&path);
        let hits_len = hits_bytes.len();
        let (dim_users, multi_files) = prepare_datasets(&hits_bytes, need_rtt, num_files);
        let multi_file_count = multi_files.len();
        let multi_total_bytes: usize = multi_files.iter().map(|(_, b)| b.len()).sum();

        let (single_store, single_counters) = LatencyObjectStore::new(Duration::ZERO);
        let (rtt_store, rtt_counters) = LatencyObjectStore::new(Duration::from_millis(rtt_ms));

        rt.block_on(async {
            single_store.put_bytes("hits_1.parquet", hits_bytes).await;
            for (name, bytes) in multi_files {
                rtt_store.put_bytes(&name, bytes).await;
            }
        });

        Self {
            hits_len,
            multi_file_count,
            multi_total_bytes,
            single_store,
            single_counters,
            rtt_store,
            rtt_counters,
            dim_users,
            rtt_ms,
        }
    }

    fn counters_for(&self, dataset: DatasetKind) -> &IoCounters {
        match dataset {
            DatasetKind::SingleFile => &self.single_counters,
            DatasetKind::MultiFileRtt => &self.rtt_counters,
        }
    }

    async fn build_session(&self, backend: Backend, threads: usize) -> SessionContext {
        let mut config = SessionConfig::new()
            .with_target_partitions(threads)
            .with_batch_size(BATCH_SIZE);
        {
            let pq = &mut config.options_mut().execution.parquet;
            pq.binary_as_string = true;
            pq.schema_force_view_types = true;
            pq.enable_page_index = true;
            pq.pruning = true;
            pq.bloom_filter_on_read = true;
            pq.pushdown_filters = backend.pushdown_filters();
            pq.reorder_filters = backend.reorder_filters();
        }

        let runtime = RuntimeEnvBuilder::new()
            .build_arc()
            .expect("failed to build RuntimeEnv");
        let single_url = Url::parse("bench://single").expect("valid URL");
        let rtt_url = Url::parse("rtt://multi").expect("valid URL");
        runtime.register_object_store(&single_url, Arc::clone(&self.single_store) as _);
        runtime.register_object_store(&rtt_url, Arc::clone(&self.rtt_store) as _);

        let mut state = SessionStateBuilder::new()
            .with_config(config)
            .with_runtime_env(runtime)
            .with_default_features()
            .build();

        match backend {
            Backend::BuiltinDefault | Backend::BuiltinPushdown => {}
            Backend::Par1 => {
                par1_datafusion::register_par1(&mut state).expect("failed to register par1 format");
            }
        }

        let ctx = SessionContext::new_with_state(state);
        ctx.sql(
            "CREATE EXTERNAL TABLE hits STORED AS PARQUET LOCATION 'bench://single/hits_1.parquet'",
        )
        .await
        .expect("CREATE EXTERNAL TABLE hits failed")
        .collect()
        .await
        .expect("registering hits failed");

        if self.multi_file_count > 0 {
            ctx.sql(
                "CREATE EXTERNAL TABLE hits_multi STORED AS PARQUET LOCATION 'rtt://multi/multi/'",
            )
            .await
            .expect("CREATE EXTERNAL TABLE hits_multi failed")
            .collect()
            .await
            .expect("registering hits_multi failed");
        }

        let dim_table =
            MemTable::try_new(self.dim_users.schema(), vec![vec![self.dim_users.clone()]])
                .expect("failed to build dim_users MemTable");
        ctx.register_table("dim_users", Arc::new(dim_table))
            .expect("failed to register dim_users");

        ctx
    }
}

fn clear_metadata_caches(ctx: &SessionContext) {
    let cache_mgr = &ctx.runtime_env().cache_manager;
    cache_mgr.get_file_metadata_cache().clear();
    if let Some(stats_cache) = cache_mgr.get_file_statistic_cache() {
        stats_cache.clear();
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct QueryDigest {
    rows: usize,
    schema: Vec<(String, DataType)>,
    multiset_sum: u64,
    multiset_xor: u64,
    multiset_sq: u64,
    first_col_ordered: Option<u64>,
}

async fn execute_query_stream(
    ctx: &SessionContext,
    sql: &str,
) -> (Vec<(String, DataType)>, Vec<RecordBatch>) {
    let df = ctx
        .sql(sql)
        .await
        .unwrap_or_else(|e| panic!("SQL planning failed for {sql}: {e}"));
    let schema: Vec<(String, DataType)> = df
        .schema()
        .fields()
        .iter()
        .map(|f| (f.name().clone(), f.data_type().clone()))
        .collect();
    let mut stream = df
        .execute_stream()
        .await
        .unwrap_or_else(|e| panic!("SQL execution failed for {sql}: {e}"));
    let mut batches = Vec::new();
    while let Some(batch) = stream
        .try_next()
        .await
        .unwrap_or_else(|e| panic!("stream error for {sql}: {e}"))
    {
        batches.push(black_box(batch));
    }
    (schema, batches)
}

async fn execute_query_count(ctx: &SessionContext, sql: &str) -> usize {
    let df = ctx
        .sql(sql)
        .await
        .unwrap_or_else(|e| panic!("SQL planning failed for {sql}: {e}"));
    let mut stream = df
        .execute_stream()
        .await
        .unwrap_or_else(|e| panic!("SQL execution failed for {sql}: {e}"));
    let mut rows = 0usize;
    while let Some(batch) = stream
        .try_next()
        .await
        .unwrap_or_else(|e| panic!("stream error for {sql}: {e}"))
    {
        let batch = black_box(batch);
        rows += batch.num_rows();
    }
    rows
}

fn digest_batches(
    schema: Vec<(String, DataType)>,
    batches: &[RecordBatch],
    mode: VerifyMode,
) -> QueryDigest {
    let mut rows = 0usize;
    let mut multiset_sum = 0u64;
    let mut multiset_xor = 0u64;
    let mut multiset_sq = 0u64;
    let mut ordered_hasher = DefaultHasher::new();

    for batch in batches {
        let n = batch.num_rows();
        rows += n;

        match mode {
            VerifyMode::FullMultiset => {
                for row in 0..n {
                    let mut h = DefaultHasher::new();
                    for col in batch.columns() {
                        hash_cell(col.as_ref(), row, &mut h);
                    }
                    let v = h.finish();
                    multiset_sum = multiset_sum.wrapping_add(v);
                    multiset_xor ^= v;
                    multiset_sq = multiset_sq.wrapping_add(v.wrapping_mul(v | 1));
                }
            }
            VerifyMode::OrderedColumn(col_name) => {
                let col_idx = batch
                    .schema()
                    .index_of(col_name)
                    .unwrap_or_else(|e| panic!("sort column {col_name:?} missing in output: {e}"));
                let col = batch.column(col_idx);
                for row in 0..n {
                    hash_cell(col.as_ref(), row, &mut ordered_hasher);
                }
            }
        }
    }

    QueryDigest {
        rows,
        schema,
        multiset_sum,
        multiset_xor,
        multiset_sq,
        first_col_ordered: matches!(mode, VerifyMode::OrderedColumn(_))
            .then_some(ordered_hasher.finish()),
    }
}

fn hash_cell(column: &dyn Array, row: usize, hasher: &mut DefaultHasher) {
    if column.is_null(row) {
        0u8.hash(hasher);
        return;
    }
    1u8.hash(hasher);
    let any = column.as_any();
    macro_rules! hash_prim {
        ($($ty:ty),+ $(,)?) => {
            $(
                if let Some(arr) = any.downcast_ref::<$ty>() {
                    arr.value(row).hash(hasher);
                    return;
                }
            )+
        };
    }
    hash_prim!(
        BooleanArray,
        Int8Array,
        Int16Array,
        Int32Array,
        Int64Array,
        UInt8Array,
        UInt16Array,
        UInt32Array,
        UInt64Array,
        Date32Array,
        Date64Array,
        TimestampSecondArray,
        TimestampMillisecondArray,
        TimestampMicrosecondArray,
        TimestampNanosecondArray,
        Decimal128Array,
        StringArray,
        LargeStringArray,
        StringViewArray,
        BinaryArray,
        LargeBinaryArray,
        BinaryViewArray,
        FixedSizeBinaryArray,
    );
    if let Some(arr) = any.downcast_ref::<Float32Array>() {
        let v = arr.value(row);
        let canonical = if v.is_nan() {
            f32::NAN.to_bits()
        } else if v == 0.0 {
            0.0f32.to_bits()
        } else {
            v.to_bits()
        };
        canonical.hash(hasher);
        return;
    }
    if let Some(arr) = any.downcast_ref::<Float64Array>() {
        let v = arr.value(row);
        let canonical = if v.is_nan() {
            f64::NAN.to_bits()
        } else if v == 0.0 {
            0.0f64.to_bits()
        } else {
            v.to_bits()
        };
        canonical.hash(hasher);
        return;
    }
    panic!(
        "unsupported column type for digest: {:?}",
        column.data_type()
    );
}

fn parse_threads() -> (usize, String) {
    let avail = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    match std::env::var("PAR1_DF_THREADS").ok().as_deref() {
        None | Some("" | "all") => (avail, format!("all({avail})")),
        Some("1") => (1, "1".to_owned()),
        Some(other) => {
            let n: usize = other
                .parse()
                .unwrap_or_else(|_| panic!("invalid PAR1_DF_THREADS={other:?}"));
            assert!(n > 0, "PAR1_DF_THREADS must be positive");
            (n, n.to_string())
        }
    }
}

fn parse_backends() -> Vec<Backend> {
    let raw = std::env::var("PAR1_DF_BACKENDS").unwrap_or_default();
    if raw.trim().is_empty() {
        return vec![
            Backend::BuiltinDefault,
            Backend::BuiltinPushdown,
            Backend::Par1,
        ];
    }
    let out: Vec<Backend> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(Backend::parse)
        .collect();
    assert!(!out.is_empty(), "PAR1_DF_BACKENDS must not be empty");
    out
}

fn parse_cache_modes() -> Vec<CacheMode> {
    match std::env::var("PAR1_DF_CACHE")
        .unwrap_or_else(|_| "warm".to_owned())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "warm" => vec![CacheMode::Warm],
        "cold" => vec![CacheMode::Cold],
        "both" => vec![CacheMode::Warm, CacheMode::Cold],
        other => panic!("invalid PAR1_DF_CACHE={other:?} (expected warm, cold, or both)"),
    }
}

fn parse_env_u64(var: &str, default: u64) -> u64 {
    match std::env::var(var) {
        Ok(raw) if !raw.trim().is_empty() => raw
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("invalid {var}={raw:?}")),
        _ => default,
    }
}

fn selected_queries() -> Vec<&'static BenchQuery> {
    let raw = std::env::var("PAR1_BENCH_CASES").unwrap_or_default();
    let filter: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let picked: Vec<_> = queries()
        .iter()
        .filter(|q| filter.is_empty() || filter.contains(&q.name))
        .collect();
    assert!(
        !picked.is_empty(),
        "PAR1_BENCH_CASES={raw:?} matched no queries"
    );
    picked
}

fn build_runtime(threads: usize) -> Runtime {
    if threads == 1 {
        RuntimeBuilder::new_current_thread()
            .enable_time()
            .build()
            .expect("failed to build single-thread Tokio runtime")
    } else {
        RuntimeBuilder::new_multi_thread()
            .worker_threads(threads)
            .enable_time()
            .build()
            .expect("failed to build multi-thread Tokio runtime")
    }
}

#[derive(Clone, Copy)]
struct BestMeasurement {
    best_secs: f64,
    io: IoSnapshot,
}

struct RunConfig<'a> {
    selected: &'a [&'a BenchQuery],
    backends: &'a [Backend],
    cache_modes: &'a [CacheMode],
    threads: usize,
    threads_label: &'a str,
    reps: usize,
}

fn run_best(rt: &Runtime, fixture: &BenchFixture, cfg: &RunConfig<'_>) {
    let selected = cfg.selected;
    let backends = cfg.backends;
    let cache_modes = cfg.cache_modes;
    let threads = cfg.threads;
    let threads_label = cfg.threads_label;
    let reps = cfg.reps;
    let sessions: Vec<(Backend, SessionContext)> = rt.block_on(async {
        let mut out = Vec::with_capacity(backends.len());
        for &backend in backends {
            out.push((backend, fixture.build_session(backend, threads).await));
        }
        out
    });

    println!(
        "datafusion_clickbench (hits_1={} B, multi_files={} ({} B, rtt={}ms), threads={}, best of {reps})",
        fixture.hits_len,
        fixture.multi_file_count,
        fixture.multi_total_bytes,
        fixture.rtt_ms,
        threads_label,
    );

    // Cross-backend verification pass (also warms metadata caches for warm mode).
    let mut verified_rows: Vec<usize> = Vec::with_capacity(selected.len());
    for query in selected {
        let mut baseline_digest: Option<(Backend, QueryDigest)> = None;
        for (backend, ctx) in &sessions {
            let (schema, batches) = rt.block_on(execute_query_stream(ctx, query.sql));
            let digest = digest_batches(schema, &batches, query.verify);
            if let Some((base_backend, ref base)) = baseline_digest {
                assert_eq!(
                    digest,
                    *base,
                    "{}: output mismatch between {} and {}",
                    query.name,
                    base_backend.label(),
                    backend.label()
                );
            } else {
                baseline_digest = Some((*backend, digest));
            }
        }
        verified_rows.push(baseline_digest.unwrap().1.rows);
    }
    println!(
        "verified {} queries across [{}] ({})",
        selected.len(),
        backends
            .iter()
            .map(|b| b.label())
            .collect::<Vec<_>>()
            .join(", "),
        if backends.len() >= 2 {
            "exact schema + canonical row digest match"
        } else {
            "single backend"
        }
    );

    for &cache_mode in cache_modes {
        println!(
            "\n--- cache={} threads={} ---",
            cache_mode.label(),
            threads_label
        );
        if backends.len() == 2 {
            println!(
                "{:<18} {:>8} {:>9} {:>5} {:>7} {:>9} {:>5} {:>7} {:>8}",
                "query",
                "rows",
                format!("{}_ms", backends[0].label()),
                "rpc",
                "MiB",
                format!("{}_ms", backends[1].label()),
                "rpc",
                "MiB",
                format!("{}/{}", backends[0].label(), backends[1].label()),
            );
        } else if backends.len() == 3 {
            println!(
                "{:<18} {:>8} {:>8} {:>4} {:>6} {:>8} {:>4} {:>6} {:>8} {:>4} {:>6} {:>7} {:>7}",
                "query",
                "rows",
                format!("{}_ms", backends[0].label()),
                "rpc",
                "MiB",
                format!("{}_ms", backends[1].label()),
                "rpc",
                "MiB",
                format!("{}_ms", backends[2].label()),
                "rpc",
                "MiB",
                format!("{}/{}", backends[0].label(), backends[2].label()),
                format!("{}/{}", backends[1].label(), backends[2].label()),
            );
        }

        let mut single_log_ratios = 0.0f64;
        let mut single_log_ratios_b = 0.0f64;
        let mut single_ratio_count = 0usize;
        let mut rtt_log_ratios = 0.0f64;
        let mut rtt_log_ratios_b = 0.0f64;
        let mut rtt_ratio_count = 0usize;

        for (query, &expected_rows) in selected.iter().zip(&verified_rows) {
            let counters = fixture.counters_for(query.dataset);
            let mut results: Vec<BestMeasurement> = vec![
                BestMeasurement {
                    best_secs: f64::MAX,
                    io: IoSnapshot::default(),
                };
                sessions.len()
            ];

            // Ensure caches are warm before timing warm mode.
            if cache_mode == CacheMode::Warm {
                for (_, ctx) in &sessions {
                    let n = rt.block_on(execute_query_count(ctx, query.sql));
                    assert_eq!(n, expected_rows, "{}: warmup row mismatch", query.name);
                }
            }

            for _ in 0..reps {
                for (idx, (_, ctx)) in sessions.iter().enumerate() {
                    if cache_mode == CacheMode::Cold {
                        clear_metadata_caches(ctx);
                    }
                    counters.reset();
                    let start = Instant::now();
                    let n = rt.block_on(execute_query_count(ctx, query.sql));
                    let elapsed = start.elapsed().as_secs_f64();
                    let io = counters.snapshot();
                    assert_eq!(n, expected_rows, "{}: timed row mismatch", query.name);
                    if elapsed < results[idx].best_secs {
                        results[idx] = BestMeasurement {
                            best_secs: elapsed,
                            io,
                        };
                    }
                }
            }

            let mib = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
            if backends.len() == 2 {
                let a = results[0];
                let b = results[1];
                let ratio = a.best_secs / b.best_secs;
                match query.dataset {
                    DatasetKind::SingleFile => {
                        single_log_ratios += ratio.ln();
                        single_ratio_count += 1;
                    }
                    DatasetKind::MultiFileRtt => {
                        rtt_log_ratios += ratio.ln();
                        rtt_ratio_count += 1;
                    }
                }
                println!(
                    "{:<18} {:>8} {:>9.2} {:>5} {:>7.2} {:>9.2} {:>5} {:>7.2} {:>7.2}x",
                    query.name,
                    expected_rows,
                    a.best_secs * 1e3,
                    a.io.rpc_calls,
                    mib(a.io.bytes_read),
                    b.best_secs * 1e3,
                    b.io.rpc_calls,
                    mib(b.io.bytes_read),
                    ratio,
                );
            } else if backends.len() == 3 {
                let a = results[0];
                let b = results[1];
                let c = results[2];
                let ratio_ac = a.best_secs / c.best_secs;
                let ratio_bc = b.best_secs / c.best_secs;
                match query.dataset {
                    DatasetKind::SingleFile => {
                        single_log_ratios += ratio_ac.ln();
                        single_log_ratios_b += ratio_bc.ln();
                        single_ratio_count += 1;
                    }
                    DatasetKind::MultiFileRtt => {
                        rtt_log_ratios += ratio_ac.ln();
                        rtt_log_ratios_b += ratio_bc.ln();
                        rtt_ratio_count += 1;
                    }
                }
                println!(
                    "{:<18} {:>8} {:>8.2} {:>4} {:>6.2} {:>8.2} {:>4} {:>6.2} {:>8.2} {:>4} {:>6.2} {:>6.2}x {:>6.2}x",
                    query.name,
                    expected_rows,
                    a.best_secs * 1e3,
                    a.io.rpc_calls,
                    mib(a.io.bytes_read),
                    b.best_secs * 1e3,
                    b.io.rpc_calls,
                    mib(b.io.bytes_read),
                    c.best_secs * 1e3,
                    c.io.rpc_calls,
                    mib(c.io.bytes_read),
                    ratio_ac,
                    ratio_bc,
                );
            } else {
                let mut line = format!("{:<18} rows {:>8}", query.name, expected_rows);
                for (backend, m) in backends.iter().zip(&results) {
                    use std::fmt::Write;
                    let _ = write!(
                        line,
                        " | {} {:7.2}ms ({} rpc, {:.2} MiB, {} get_ranges/{} sub, {} head)",
                        backend.label(),
                        m.best_secs * 1e3,
                        m.io.rpc_calls,
                        mib(m.io.bytes_read),
                        m.io.get_ranges_calls,
                        m.io.get_ranges_subrequests,
                        m.io.head_calls,
                    );
                }
                println!("{line}");
            }
        }

        if single_ratio_count > 0 {
            if backends.len() == 3 {
                let gm_ac = (single_log_ratios / single_ratio_count as f64).exp();
                let gm_bc = (single_log_ratios_b / single_ratio_count as f64).exp();
                println!(
                    "geomean single-file ({single_ratio_count} queries) {}/{} = {gm_ac:.2}x, {}/{} = {gm_bc:.2}x",
                    backends[0].label(),
                    backends[2].label(),
                    backends[1].label(),
                    backends[2].label(),
                );
            } else {
                let gm = (single_log_ratios / single_ratio_count as f64).exp();
                println!(
                    "geomean single-file ({single_ratio_count} queries) {}/{} = {gm:.2}x",
                    backends[0].label(),
                    backends[1].label()
                );
            }
        }
        if rtt_ratio_count > 0 {
            if backends.len() == 3 {
                let gm_ac = (rtt_log_ratios / rtt_ratio_count as f64).exp();
                let gm_bc = (rtt_log_ratios_b / rtt_ratio_count as f64).exp();
                println!(
                    "geomean multi-file-rtt ({rtt_ratio_count} queries) {}/{} = {gm_ac:.2}x, {}/{} = {gm_bc:.2}x",
                    backends[0].label(),
                    backends[2].label(),
                    backends[1].label(),
                    backends[2].label(),
                );
            } else {
                let gm = (rtt_log_ratios / rtt_ratio_count as f64).exp();
                println!(
                    "geomean multi-file-rtt ({rtt_ratio_count} queries) {}/{} = {gm:.2}x",
                    backends[0].label(),
                    backends[1].label()
                );
            }
        }
    }
}

fn run_criterion(
    rt: &Runtime,
    fixture: &BenchFixture,
    selected: &[&BenchQuery],
    backends: &[Backend],
    cache_modes: &[CacheMode],
    threads: usize,
) {
    let sessions: Vec<(Backend, SessionContext)> = rt.block_on(async {
        let mut out = Vec::with_capacity(backends.len());
        for &backend in backends {
            out.push((backend, fixture.build_session(backend, threads).await));
        }
        out
    });

    let mut c = Criterion::default().configure_from_args();
    for query in selected {
        let mut baseline_digest: Option<(Backend, QueryDigest)> = None;
        for (backend, ctx) in &sessions {
            let (schema, batches) = rt.block_on(execute_query_stream(ctx, query.sql));
            let digest = digest_batches(schema, &batches, query.verify);
            if let Some((base_backend, ref base)) = baseline_digest {
                assert_eq!(
                    digest,
                    *base,
                    "{}: output mismatch between {} and {}",
                    query.name,
                    base_backend.label(),
                    backend.label()
                );
            } else {
                baseline_digest = Some((*backend, digest));
            }
        }
        let rows = baseline_digest.unwrap().1.rows;
        for &cache_mode in cache_modes {
            let mut group = c.benchmark_group(format!(
                "datafusion_clickbench/{}/{}",
                cache_mode.label(),
                query.name
            ));
            group.throughput(Throughput::Elements(rows.max(1) as u64));
            for (backend, ctx) in &sessions {
                group.bench_function(backend.label(), |b| {
                    b.iter(|| {
                        if cache_mode == CacheMode::Cold {
                            clear_metadata_caches(ctx);
                        }
                        let n = rt.block_on(execute_query_count(ctx, query.sql));
                        assert_eq!(n, rows);
                    });
                });
            }
            group.finish();
        }
    }
    c.final_summary();
}

fn main() {
    let selected = selected_queries();
    let backends = parse_backends();
    let cache_modes = parse_cache_modes();
    let (threads, threads_label) = parse_threads();
    let rtt_ms = parse_env_u64("PAR1_RTT_MS", DEFAULT_RTT_MS);
    let rtt_files = usize::try_from(parse_env_u64("PAR1_RTT_FILES", DEFAULT_RTT_FILES as u64))
        .expect("PAR1_RTT_FILES overflow");
    let need_rtt = selected
        .iter()
        .any(|q| q.dataset == DatasetKind::MultiFileRtt);

    let rt = build_runtime(threads);
    let fixture = BenchFixture::load(&rt, need_rtt, rtt_ms, rtt_files);

    if let Ok(raw) = std::env::var("PAR1_BEST") {
        let reps: usize = raw
            .parse()
            .expect("PAR1_BEST must be a positive repetition count");
        assert!(reps > 0, "PAR1_BEST must be positive");
        let cfg = RunConfig {
            selected: &selected,
            backends: &backends,
            cache_modes: &cache_modes,
            threads,
            threads_label: &threads_label,
            reps,
        };
        run_best(&rt, &fixture, &cfg);
    } else {
        run_criterion(&rt, &fixture, &selected, &backends, &cache_modes, threads);
    }
}
