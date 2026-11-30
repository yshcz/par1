//! Pruning, late materialization, selective decoding, and remote I/O
//! benchmark suite for `par1`.
//!
//! Builds a deterministic, single-threaded, multi-row-group, multi-page
//! Parquet fixture in memory and measures:
//!
//! 1. **Unfiltered full-read baselines** (`baseline_full`): `par1` and
//!    `parquet` (`arrow-rs`) reading all columns without filters.
//! 2. **Selectivity sweep x access pattern** (`0%`, `0.1%`, `1%`, `10%`,
//!    `50%`, `90%`, `100%`):
//!    - `sorted_*`: monotonically sorted `Int64` key exercising row-group
//!      statistics and page-index binary search pruning.
//!    - `clustered_*`: 64-row contiguous blocks (`avg_run >= 32`) with random
//!      per-block keys spanning every row group and page, exercising
//!      `FilterFirst` late materialization, `FetchPolicy::Adaptive` switching,
//!      and run-skipping decode.
//!    - `scattered_*`: uniformly scattered per-row keys (`avg_run < 32`),
//!      exercising bloom-filter pruning at `0%`, sparse page skipping at
//!      `0.1%`, and selective payload decoding at `1%`..`90%`.
//! 3. **Encoding and nested-type breakdown** (`enc_*`) at `1%` and `10%`
//!    (`clustered` and `scattered`): `RLE_DICTIONARY`, `PLAIN` `Utf8`,
//!    `PLAIN` `Utf8View`, `DELTA_BYTE_ARRAY`, nested `Struct`, and nested
//!    `List`. String payload columns include fixed-length ASCII, empty and
//!    1-2 byte values, variable-length strings, and non-ASCII UTF-8 text.
//! 4. **Remote I/O & `FetchPolicy` telemetry**: an in-memory `ReadAt` wrapper
//!    advertising `IoHints::REMOTE` reports physical bytes read, read calls,
//!    logical read rounds, rounds to first batch, `pages_decompressed`,
//!    `pages_skipped`, `row_groups_pruned`, wall time, and arithmetic
//!    simulated RTT estimates (`wall + rounds * 20ms` / `50ms`, without
//!    sleeping) across `FetchPolicy::RowGroup`, `FetchPolicy::FilterFirst`,
//!    and `FetchPolicy::Adaptive`.
//!
//! Environment variables:
//! - `PAR1_BENCH_ROWS`: total fixture rows (default `65536`).
//! - `PAR1_BENCH_CASES`: comma-separated case names or substrings to run.
//! - `PAR1_BENCH_COMPRESSION`: `uncompressed`, `snappy` (default), `zstd`,
//!   `lz4_raw`, `lz4`, `gzip`, or `brotli`.
//! - `PAR1_BEST=<reps>`: fast tabular best-of-`reps` mode with full I/O and
//!   `FetchPolicy` telemetry; when unset, runs Criterion.

use std::hint::black_box;
use std::io;
use std::ops::Range;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use arrow_array::builder::{Int64Builder, ListBuilder};
use arrow_array::{
    BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray, StructArray,
};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group};
use par1::{
    BloomFilterProperties, ColumnPath, ColumnPredicate, ColumnTarget, Compression, DecodeMetrics,
    EnabledStatistics, Encoding, FetchPolicy, FileDecoderBuilder, Filter, IoHints, OpenConfig,
    PageIndexPolicy, ParquetWriter, Projection, PruningOptions, ReadAt, ReaderMetadata,
    ScalarValue, SchemaOptions, WriterProperties,
};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
    RowFilter,
};
use parquet::file::metadata::PageIndexPolicy as OldPageIndexPolicy;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Default row count chosen to keep local single-threaded verification fast
/// while spanning 4 row groups and 128 pages per column.
const DEFAULT_ROWS: usize = 65_536;

/// Target number of row groups in the generated fixture.
const TARGET_ROW_GROUPS: usize = 4;

/// Target rows per data page so each row group spans many pages.
const PAGE_ROW_LIMIT: usize = 512;

/// Contiguous run length for the clustered key column (`>= 32`).
const CLUSTER_BLOCK_ROWS: usize = 64;

/// Output batch size for both `par1` and `parquet` readers.
const BATCH_SIZE: usize = 8_192;

/// Exclusive upper bound for keys in `k_clustered` and `k_scattered`.
const KEY_DOMAIN: i64 = 10_000;

/// Absent key inside `[0, KEY_DOMAIN)` used to trigger bloom-filter pruning.
const BLOOM_MISS_KEY: i64 = 5_000;

/// Fixed seed for deterministic fixture generation.
const FIXTURE_SEED: u64 = 0x5052_554E_494E_4731;

/// Cases where validation failed.
static FAILED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Records a validation failure for `name`.
fn record_failure(name: &str, reason: &str) {
    println!("FAIL {name:<28} {reason}");
    FAILED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(name.to_owned());
}

/// Fixture row count from `PAR1_BENCH_ROWS` or [`DEFAULT_ROWS`].
fn bench_rows() -> usize {
    std::env::var("PAR1_BENCH_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n >= 256)
        .unwrap_or(DEFAULT_ROWS)
}

/// Fixture compression codec from `PAR1_BENCH_COMPRESSION` (default `snappy`).
fn bench_compression() -> (&'static str, Compression) {
    match std::env::var("PAR1_BENCH_COMPRESSION")
        .ok()
        .filter(|v| !v.is_empty())
        .as_deref()
    {
        None | Some("snappy") => ("snappy", Compression::SNAPPY),
        Some("uncompressed") => ("uncompressed", Compression::UNCOMPRESSED),
        Some("zstd") => ("zstd", Compression::ZSTD(Default::default())),
        Some("lz4_raw") => ("lz4_raw", Compression::LZ4_RAW),
        Some("lz4") => ("lz4", Compression::LZ4),
        Some("gzip") => ("gzip", Compression::GZIP(Default::default())),
        Some("brotli") => ("brotli", Compression::BROTLI(Default::default())),
        Some(other) => panic!("unknown PAR1_BENCH_COMPRESSION: {other}"),
    }
}

/// Whether `name` matches the comma-separated `PAR1_BENCH_CASES` filter.
///
/// Matches exact case names as well as substring tokens so callers can run
/// groups such as `PAR1_BENCH_CASES=clustered,enc_delta`.
fn case_selected(name: &str) -> bool {
    std::env::var("PAR1_BENCH_CASES").map_or(true, |raw| {
        let mut any_token = false;
        for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            any_token = true;
            if name.contains(token) {
                return true;
            }
        }
        !any_token
    })
}

/// Snapshot of I/O counters observed on [`CountingRemoteSource`].
#[derive(Debug, Clone, Copy, Default)]
struct IoCounters {
    /// Physical bytes delivered by `read_at` / `read_ranges`.
    bytes_read: u64,
    /// Number of individual range reads executed.
    read_calls: u64,
    /// Number of batched read rounds (`read_ranges` / `read_at` calls).
    read_rounds: u64,
}

/// In-memory [`ReadAt`] wrapper advertising [`IoHints::REMOTE`] and counting
/// physical bytes, range calls, and logical read rounds.
#[derive(Debug)]
struct CountingRemoteSource {
    bytes: Bytes,
    bytes_read: AtomicU64,
    read_calls: AtomicU64,
    read_rounds: AtomicU64,
}

impl CountingRemoteSource {
    /// Wraps `bytes` with zeroed I/O counters.
    fn new(bytes: Bytes) -> Self {
        Self {
            bytes,
            bytes_read: AtomicU64::new(0),
            read_calls: AtomicU64::new(0),
            read_rounds: AtomicU64::new(0),
        }
    }

    /// Resets all counters to zero before a measured run.
    fn reset(&self) {
        self.bytes_read.store(0, Ordering::Relaxed);
        self.read_calls.store(0, Ordering::Relaxed);
        self.read_rounds.store(0, Ordering::Relaxed);
    }

    /// Returns a point-in-time snapshot of the counters.
    fn snapshot(&self) -> IoCounters {
        IoCounters {
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            read_calls: self.read_calls.load(Ordering::Relaxed),
            read_rounds: self.read_rounds.load(Ordering::Relaxed),
        }
    }

    /// Slices `range` out of the backing buffer with standard bounds checks.
    fn slice_range(&self, range: Range<u64>) -> io::Result<Bytes> {
        if range.start > range.end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid read range",
            ));
        }
        let len = self.bytes.len() as u64;
        if range.end > len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "read past end of buffer",
            ));
        }
        Ok(self.bytes.slice(range.start as usize..range.end as usize))
    }
}

impl ReadAt for CountingRemoteSource {
    fn size(&self) -> io::Result<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        let out = self.slice_range(range)?;
        self.bytes_read
            .fetch_add(out.len() as u64, Ordering::Relaxed);
        self.read_calls.fetch_add(1, Ordering::Relaxed);
        self.read_rounds.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    fn read_ranges(&self, ranges: &[Range<u64>]) -> io::Result<Vec<Bytes>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(ranges.len());
        let mut total_bytes = 0u64;
        for range in ranges {
            let buf = self.slice_range(range.clone())?;
            total_bytes += buf.len() as u64;
            out.push(buf);
        }
        self.bytes_read.fetch_add(total_bytes, Ordering::Relaxed);
        self.read_calls
            .fetch_add(ranges.len() as u64, Ordering::Relaxed);
        self.read_rounds.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    fn hints(&self) -> IoHints {
        IoHints::REMOTE
    }
}

/// Telemetry collected from one `par1` read execution.
#[derive(Debug, Clone, Copy)]
struct RunTelemetry {
    /// Total rows emitted by the read.
    rows: usize,
    /// Physical I/O counters observed during decoding.
    io: IoCounters,
    /// Logical read rounds executed before the first non-empty batch arrived.
    first_batch_rounds: u64,
    /// Decoder counters reported by [`par1::ParquetReader::metrics`].
    decode: DecodeMetrics,
}

/// Predicate specification evaluated identically by `par1` and `parquet`.
#[derive(Debug, Clone, Copy)]
enum Int64Pred {
    /// Exact match (`col == value`).
    Eq(i64),
    /// Half-open range (`lower <= col && col < upper`).
    Range { lower: i64, upper: i64 },
}

impl Int64Pred {
    /// Builds the corresponding `par1` column filter on `column_name`.
    fn to_par1_filter(self, column_name: &str) -> Filter {
        let predicate = match self {
            Self::Eq(v) => ColumnPredicate::Eq(ScalarValue::Int64(v)),
            Self::Range { lower, upper } => ColumnPredicate::Range {
                lower: Some((ScalarValue::Int64(lower), true)),
                upper: Some((ScalarValue::Int64(upper), false)),
            },
        };
        Filter::Column {
            target: ColumnTarget::Name(column_name.to_owned()),
            predicate,
            null_allowed: false,
        }
    }

    /// Evaluates the predicate on a decoded `Int64Array` for `parquet`'s
    /// [`ArrowPredicateFn`].
    fn eval_arrow(self, array: &Int64Array) -> BooleanArray {
        match self {
            Self::Eq(target) => array.iter().map(|opt| opt.map(|v| v == target)).collect(),
            Self::Range { lower, upper } => array
                .iter()
                .map(|opt| opt.map(|v| v >= lower && v < upper))
                .collect(),
        }
    }
}

/// Access pattern of a selectivity case.
#[derive(Debug, Clone, Copy)]
enum Pattern {
    /// Monotonically sorted `k_sorted` (`0..rows`).
    Sorted,
    /// 64-row contiguous blocks (`k_clustered`, `avg_run >= 32`).
    Clustered,
    /// Uniformly scattered per-row keys (`k_scattered`, `avg_run < 32`).
    Scattered,
}

impl Pattern {
    /// Label prefix for case names.
    const fn label(self) -> &'static str {
        match self {
            Self::Sorted => "sorted",
            Self::Clustered => "clustered",
            Self::Scattered => "scattered",
        }
    }

    /// Filter column name in the fixture schema.
    const fn column_name(self) -> &'static str {
        match self {
            Self::Sorted => "k_sorted",
            Self::Clustered => "k_clustered",
            Self::Scattered => "k_scattered",
        }
    }

    /// Root column index in the fixture schema.
    const fn root_index(self) -> usize {
        match self {
            Self::Sorted => 0,
            Self::Clustered => 1,
            Self::Scattered => 2,
        }
    }
}

/// Selectivity level swept in the benchmark matrix.
#[derive(Debug, Clone, Copy)]
enum Selectivity {
    /// 0% match (metadata or bloom-filter pruned).
    Pct0,
    /// ~0.1% match.
    Pct01,
    /// ~1% match.
    Pct1,
    /// ~10% match.
    Pct10,
    /// ~50% match.
    Pct50,
    /// ~90% match.
    Pct90,
    /// 100% match.
    Pct100,
}

impl Selectivity {
    /// Full sweep order from `0%` to `100%`.
    const ALL: [Self; 7] = [
        Self::Pct0,
        Self::Pct01,
        Self::Pct1,
        Self::Pct10,
        Self::Pct50,
        Self::Pct90,
        Self::Pct100,
    ];

    /// Short case-name suffix.
    const fn label(self) -> &'static str {
        match self {
            Self::Pct0 => "0pct",
            Self::Pct01 => "0.1pct",
            Self::Pct1 => "1pct",
            Self::Pct10 => "10pct",
            Self::Pct50 => "50pct",
            Self::Pct90 => "90pct",
            Self::Pct100 => "100pct",
        }
    }

    /// Builds the predicate matching this selectivity on `pattern`.
    fn predicate(self, pattern: Pattern, rows: usize) -> Int64Pred {
        match pattern {
            Pattern::Sorted => match self {
                Self::Pct0 => Int64Pred::Eq(-1),
                Self::Pct01 => Int64Pred::Range {
                    lower: 0,
                    upper: (rows / 1_000).max(CLUSTER_BLOCK_ROWS) as i64,
                },
                Self::Pct1 => Int64Pred::Range {
                    lower: 0,
                    upper: (rows / 100).max(1) as i64,
                },
                Self::Pct10 => Int64Pred::Range {
                    lower: 0,
                    upper: (rows / 10).max(1) as i64,
                },
                Self::Pct50 => Int64Pred::Range {
                    lower: 0,
                    upper: (rows / 2).max(1) as i64,
                },
                Self::Pct90 => Int64Pred::Range {
                    lower: 0,
                    upper: ((rows * 9) / 10).max(1) as i64,
                },
                Self::Pct100 => Int64Pred::Range {
                    lower: 0,
                    upper: rows as i64,
                },
            },
            Pattern::Clustered | Pattern::Scattered => match self {
                // Mid-range intervals centered around BLOOM_MISS_KEY (which is
                // absent from the data) so page min/max statistics span the
                // predicate on nearly every page, isolating bloom pruning (0%),
                // FilterFirst page skipping, and selective payload decoding.
                Self::Pct0 => Int64Pred::Eq(BLOOM_MISS_KEY),
                Self::Pct01 => Int64Pred::Range {
                    lower: BLOOM_MISS_KEY - 5,
                    upper: BLOOM_MISS_KEY + 6,
                },
                Self::Pct1 => Int64Pred::Range {
                    lower: BLOOM_MISS_KEY - 50,
                    upper: BLOOM_MISS_KEY + 51,
                },
                Self::Pct10 => Int64Pred::Range {
                    lower: BLOOM_MISS_KEY - 500,
                    upper: BLOOM_MISS_KEY + 501,
                },
                Self::Pct50 => Int64Pred::Range {
                    lower: BLOOM_MISS_KEY - 2_500,
                    upper: BLOOM_MISS_KEY + 2_501,
                },
                Self::Pct90 => Int64Pred::Range {
                    lower: BLOOM_MISS_KEY - 4_500,
                    upper: BLOOM_MISS_KEY + 4_501,
                },
                Self::Pct100 => Int64Pred::Range {
                    lower: 0,
                    upper: KEY_DOMAIN,
                },
            },
        }
    }
}

/// Pre-built Parquet fixture and pre-opened metadata handles for both readers.
struct Fixture {
    compression_name: &'static str,
    file_bytes: Bytes,
    remote: CountingRemoteSource,
    meta_open_io: IoCounters,
    par1_meta: ReaderMetadata,
    par1_meta_view: ReaderMetadata,
    old_meta: ArrowReaderMetadata,
}

/// Generates an alphanumeric ASCII string of `len` bytes.
fn ascii_token(rng: &mut StdRng, len: usize) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    (0..len)
        .map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char)
        .collect()
}

/// Generates a mixed string covering fixed-length ASCII, empty and 1-2 byte
/// strings, variable-length ASCII, and multi-byte UTF-8 sequences.
fn mixed_utf8_value(rng: &mut StdRng, row: usize) -> String {
    const UTF8_FRAGMENTS: &[&str] = &[
        "한글데이터",
        "日本語テキスト",
        "café-résumé",
        "naïve-über",
        "🚀-✨-📦",
        "서울-도쿄-파리",
    ];

    match row % 20 {
        0 => String::new(),
        1 => "a".to_owned(),
        2 => "xy".to_owned(),
        3 => "é".to_owned(),
        4..=6 => {
            // Fixed-length 16-byte ASCII identifier.
            format!("ID{:014X}", rng.random::<u64>() & 0x00FF_FFFF_FFFF_FFFF)
        }
        7..=13 => {
            // Variable-length ASCII string (12..=128 bytes).
            let len = rng.random_range(12..=128);
            ascii_token(rng, len)
        }
        _ => {
            // Variable-length non-ASCII UTF-8 string.
            let prefix = UTF8_FRAGMENTS[rng.random_range(0..UTF8_FRAGMENTS.len())];
            let tail_len = rng.random_range(4..=64);
            let tail = ascii_token(rng, tail_len);
            let suffix = UTF8_FRAGMENTS[rng.random_range(0..UTF8_FRAGMENTS.len())];
            format!("{prefix}/{tail}/{suffix}")
        }
    }
}

/// Generates shared-prefix path/URL strings with mixed ASCII and UTF-8 tails
/// for `DELTA_BYTE_ARRAY`.
fn delta_path_value(rng: &mut StdRng, row: usize) -> String {
    const ROOTS: &[&str] = &[
        "https://catalog.example.test/v2/region=ap-northeast/category-",
        "https://catalog.example.test/v2/region=us-west/category-",
        "https://catalog.example.test/v2/region=eu-central/category-",
        "/warehouse/events/partition=2026-11/segment-",
    ];
    const TAGS: &[&str] = &["item", "항목", "記事", "élément", "🚀"];
    let root = ROOTS[(row / 32) % ROOTS.len()];
    let bucket = (row / 8) % 64;
    let tag = TAGS[row % TAGS.len()];
    let tail_len = rng.random_range(4..=36);
    let tail = ascii_token(rng, tail_len);
    format!("{root}{bucket:02}/{tag}-{tail}")
}

/// Builds the wide multi-encoding fixture [`RecordBatch`].
fn build_fixture_batch(rows: usize) -> RecordBatch {
    let mut rng = StdRng::seed_from_u64(FIXTURE_SEED);

    // 0: k_sorted (0..rows)
    let k_sorted: Int64Array = (0..rows as i64).collect();

    // 1: k_clustered (64-row contiguous blocks with random bucket in 0..10_000,
    // excluding BLOOM_MISS_KEY). Ensure block 17 hits BLOOM_MISS_KEY + 1 so
    // 0.1% always has at least one matching block even at small row counts.
    let num_blocks = rows.div_ceil(CLUSTER_BLOCK_ROWS);
    let mut block_keys = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let mut key = rng.random_range(0..KEY_DOMAIN);
        if key == BLOOM_MISS_KEY {
            key += 1;
        }
        if b == 17.min(num_blocks.saturating_sub(1)) {
            key = BLOOM_MISS_KEY + 1;
        }
        block_keys.push(key);
    }
    let k_clustered: Int64Array = (0..rows)
        .map(|i| block_keys[i / CLUSTER_BLOCK_ROWS])
        .collect();

    // 2: k_scattered (uniform per-row key in 0..10_000 excluding BLOOM_MISS_KEY).
    let mut scattered_vals = Vec::with_capacity(rows);
    for _ in 0..rows {
        let mut key = rng.random_range(0..KEY_DOMAIN);
        if key == BLOOM_MISS_KEY {
            key += 1;
        }
        scattered_vals.push(key);
    }
    if !scattered_vals.is_empty() {
        scattered_vals[0] = BLOOM_MISS_KEY + 1;
    }
    let k_scattered = Int64Array::from(scattered_vals);

    // 3: dict_str (RLE_DICTIONARY, 256 distinct mixed UTF-8 values, 5% nulls).
    let dict_vocab: Vec<String> = (0..256)
        .map(|i| match i {
            0 => String::new(),
            1 => "k".to_owned(),
            2 => "ab".to_owned(),
            3 => "한글".to_owned(),
            _ => format!("dict-{i:03}-{}", mixed_utf8_value(&mut rng, i)),
        })
        .collect();
    let dict_str: StringArray = (0..rows)
        .map(|_| {
            if rng.random_bool(0.05) {
                None
            } else {
                Some(dict_vocab[rng.random_range(0..dict_vocab.len())].as_str())
            }
        })
        .collect();

    // 4: plain_str (PLAIN, fixed/short/empty/varlen/non-ASCII UTF-8, 5% nulls).
    let plain_str: StringArray = (0..rows)
        .map(|i| {
            if rng.random_bool(0.05) {
                None
            } else {
                Some(mixed_utf8_value(&mut rng, i))
            }
        })
        .collect();

    // 5: delta_str (DELTA_BYTE_ARRAY, shared prefixes + UTF-8 tails, 5% nulls).
    let delta_str: StringArray = (0..rows)
        .map(|i| {
            if rng.random_bool(0.05) {
                None
            } else {
                Some(delta_path_value(&mut rng, i))
            }
        })
        .collect();

    // 6: payload_i64 (PLAIN Int64, 5% nulls).
    let payload_i64: Int64Array = (0..rows)
        .map(|_| {
            if rng.random_bool(0.05) {
                None
            } else {
                Some(rng.random::<i64>())
            }
        })
        .collect();

    // 7: payload_struct (Struct<code: Int32, note: Utf8>, 10% nulls).
    let struct_code: Int32Array = (0..rows)
        .map(|_| {
            if rng.random_bool(0.10) {
                None
            } else {
                Some(rng.random::<i32>())
            }
        })
        .collect();
    let struct_note: StringArray = (0..rows)
        .map(|i| {
            if rng.random_bool(0.10) {
                None
            } else {
                Some(mixed_utf8_value(&mut rng, i + 7))
            }
        })
        .collect();
    let struct_fields = Fields::from(vec![
        Field::new("code", DataType::Int32, true),
        Field::new("note", DataType::Utf8, true),
    ]);
    let struct_nulls = NullBuffer::from_iter((0..rows).map(|_| !rng.random_bool(0.10)));
    let payload_struct = StructArray::new(
        struct_fields.clone(),
        vec![Arc::new(struct_code), Arc::new(struct_note)],
        Some(struct_nulls),
    );

    // 8: payload_list (List<Int64>, 0..=6 items, 10% null lists and items).
    let list_item = Field::new_list_field(DataType::Int64, true);
    let mut list_builder =
        ListBuilder::new(Int64Builder::new()).with_field(Arc::new(list_item.clone()));
    for _ in 0..rows {
        if rng.random_bool(0.10) {
            list_builder.append_null();
            continue;
        }
        let len = rng.random_range(0..=6);
        for _ in 0..len {
            if rng.random_bool(0.10) {
                list_builder.values().append_null();
            } else {
                list_builder.values().append_value(rng.random::<i64>());
            }
        }
        list_builder.append(true);
    }
    let payload_list = list_builder.finish();

    let schema = Arc::new(Schema::new(vec![
        Field::new("k_sorted", DataType::Int64, false),
        Field::new("k_clustered", DataType::Int64, false),
        Field::new("k_scattered", DataType::Int64, false),
        Field::new("dict_str", DataType::Utf8, true),
        Field::new("plain_str", DataType::Utf8, true),
        Field::new("delta_str", DataType::Utf8, true),
        Field::new("payload_i64", DataType::Int64, true),
        Field::new("payload_struct", DataType::Struct(struct_fields), true),
        Field::new("payload_list", DataType::List(Arc::new(list_item)), true),
    ]));

    RecordBatch::try_new(
        schema,
        vec![
            Arc::new(k_sorted),
            Arc::new(k_clustered),
            Arc::new(k_scattered),
            Arc::new(dict_str),
            Arc::new(plain_str),
            Arc::new(delta_str),
            Arc::new(payload_i64),
            Arc::new(payload_struct),
            Arc::new(payload_list),
        ],
    )
    .expect("valid benchmark batch")
}

// Leave the original wide fixture unchanged; only new encoding cases use
// the extra columns, so baseline_full and the selectivity sweep still read
// the same data as before.
const EXTRA_PAYLOAD_ROOT: usize = 9;
const EXTRA_PAYLOADS: [(&str, Encoding); 3] = [
    ("payload_delta_i64", Encoding::DELTA_BINARY_PACKED),
    ("payload_split_f64", Encoding::BYTE_STREAM_SPLIT),
    ("plain_ascii", Encoding::PLAIN),
];

fn with_extra_payloads(batch: RecordBatch) -> RecordBatch {
    let mut rng = StdRng::seed_from_u64(FIXTURE_SEED ^ 1);
    let mut value = 0i64;
    let delta = Int64Array::from_iter((0..batch.num_rows()).map(|_| {
        value += rng.random_range(-32..=32);
        (!rng.random_bool(0.05)).then_some(value)
    }));
    let split = Float64Array::from_iter(
        (0..batch.num_rows()).map(|_| (!rng.random_bool(0.05)).then(|| rng.random::<f64>())),
    );
    let mixed = batch
        .column(4)
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    // Keep the byte length and null positions identical to the mixed column.
    let ascii = StringArray::from_iter(mixed.iter().map(|value| {
        value.map(|s| {
            s.bytes()
                .map(|b| if b.is_ascii() { char::from(b) } else { 'x' })
                .collect::<String>()
        })
    }));
    let mut fields = batch.schema().fields().to_vec();
    let mut columns = batch.columns().to_vec();
    for ((name, _), ty) in
        EXTRA_PAYLOADS
            .into_iter()
            .zip([DataType::Int64, DataType::Float64, DataType::Utf8])
    {
        fields.push(Arc::new(Field::new(name, ty, true)));
    }
    columns.extend([
        Arc::new(delta) as _,
        Arc::new(split) as _,
        Arc::new(ascii) as _,
    ]);
    RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
        .expect("valid extended benchmark batch")
}

/// Writes the fixture using [`ParquetWriter`] with explicit per-column
/// encodings, page statistics, and bloom filters, then validates written
/// encodings and pre-opens metadata.
fn build_fixture(rows: usize, extra_payloads: bool) -> Fixture {
    let (compression_name, compression) = bench_compression();
    let mut batch = build_fixture_batch(rows);
    if extra_payloads {
        batch = with_extra_payloads(batch);
    }
    let rg_rows = (rows / TARGET_ROW_GROUPS).max(PAGE_ROW_LIMIT);

    let bloom = BloomFilterProperties::builder()
        .with_fpp(0.01)
        .with_max_ndv(KEY_DOMAIN as u64)
        .build();

    let col = |name: &str| ColumnPath::from(vec![name.to_owned()]);
    let mut props = WriterProperties::builder()
        .set_compression(compression)
        .set_max_row_group_row_count(Some(rg_rows))
        .set_data_page_row_count_limit(PAGE_ROW_LIMIT)
        .set_statistics_enabled(EnabledStatistics::Page)
        // Key columns: PLAIN (no dictionary) + bloom filters.
        .set_column_dictionary_enabled(col("k_sorted"), false)
        .set_column_bloom_filter_properties(col("k_sorted"), bloom.clone())
        .set_column_dictionary_enabled(col("k_clustered"), false)
        .set_column_bloom_filter_properties(col("k_clustered"), bloom.clone())
        .set_column_dictionary_enabled(col("k_scattered"), false)
        .set_column_bloom_filter_properties(col("k_scattered"), bloom)
        // Payload encoding diversity.
        .set_column_dictionary_enabled(col("dict_str"), true)
        .set_column_dictionary_enabled(col("plain_str"), false)
        .set_column_encoding(col("plain_str"), Encoding::PLAIN)
        .set_column_dictionary_enabled(col("delta_str"), false)
        .set_column_encoding(col("delta_str"), Encoding::DELTA_BYTE_ARRAY)
        .set_column_dictionary_enabled(col("payload_i64"), false)
        .set_column_encoding(col("payload_i64"), Encoding::PLAIN);
    if extra_payloads {
        for (name, encoding) in EXTRA_PAYLOADS {
            props = props
                .set_column_dictionary_enabled(col(name), false)
                .set_column_encoding(col(name), encoding);
        }
    }

    let mut out = Vec::with_capacity(rows * 160);
    let mut writer = ParquetWriter::try_new(&mut out, batch.schema(), Some(props.build()))
        .expect("create writer");
    writer.write(&batch).expect("write fixture");
    let written_meta = writer.close().expect("close writer");

    // Verify expected encodings on row group 0 so benchmarks never silently
    // test a fallback encoding.
    let rg0 = &written_meta.row_groups[0];
    let has_encoding =
        |leaf: usize, expected: Encoding| rg0.columns[leaf].encodings.is_set(expected);
    assert!(
        has_encoding(3, Encoding::RLE_DICTIONARY),
        "dict_str was not written with RLE_DICTIONARY"
    );
    assert!(
        !has_encoding(4, Encoding::RLE_DICTIONARY) && has_encoding(4, Encoding::PLAIN),
        "plain_str was not written with PLAIN"
    );
    assert!(
        has_encoding(5, Encoding::DELTA_BYTE_ARRAY),
        "delta_str was not written with DELTA_BYTE_ARRAY"
    );

    assert!(has_encoding(6, Encoding::PLAIN) && !has_encoding(6, Encoding::RLE_DICTIONARY));
    if extra_payloads {
        let first_extra_leaf = rg0.columns.len() - EXTRA_PAYLOADS.len();
        for (i, (name, encoding)) in EXTRA_PAYLOADS.into_iter().enumerate() {
            let leaf = first_extra_leaf + i;
            assert!(
                has_encoding(leaf, encoding) && !has_encoding(leaf, Encoding::RLE_DICTIONARY),
                "{name} was not written with {encoding:?}"
            );
        }
    }

    let file_bytes = Bytes::from(out);
    let remote = CountingRemoteSource::new(file_bytes.clone());

    let mut open_cfg = OpenConfig::default();
    open_cfg.page_index = PageIndexPolicy::Optional;
    let par1_meta = ReaderMetadata::open(&remote, open_cfg.clone()).expect("open par1 metadata");
    let meta_open_io = remote.snapshot();
    remote.reset();

    let mut view_schema = SchemaOptions::default();
    view_schema.force_view_types = true;
    open_cfg.schema = view_schema;
    let par1_meta_view =
        ReaderMetadata::open(&file_bytes, open_cfg).expect("open par1 Utf8View metadata");

    let old_opts = ArrowReaderOptions::new().with_page_index_policy(OldPageIndexPolicy::Optional);
    let old_meta = ArrowReaderMetadata::load(&file_bytes, old_opts).expect("open parquet metadata");

    Fixture {
        compression_name,
        file_bytes,
        remote,
        meta_open_io,
        par1_meta,
        par1_meta_view,
        old_meta,
    }
}

/// Executes a `par1` read over [`Fixture::remote`] and returns full decode and
/// remote I/O telemetry.
fn run_par1(
    fixture: &Fixture,
    use_view_schema: bool,
    projection: Projection,
    filter: Option<Filter>,
    policy: FetchPolicy,
) -> RunTelemetry {
    fixture.remote.reset();
    let meta = if use_view_schema {
        fixture.par1_meta_view.clone()
    } else {
        fixture.par1_meta.clone()
    };
    let mut builder = FileDecoderBuilder::new(meta)
        .with_projection(projection)
        .with_batch_size(BATCH_SIZE)
        .with_fetch_policy(policy)
        .with_pruning(PruningOptions::ALL);
    if let Some(f) = filter {
        builder = builder.with_filter(f);
    }

    let mut reader = builder
        .build_reader(&fixture.remote)
        .expect("build par1 reader");

    let mut rows = 0usize;
    let mut first_batch_rounds = None;
    for batch in &mut reader {
        let batch = black_box(batch.expect("decode par1 batch"));
        if batch.num_rows() > 0 && first_batch_rounds.is_none() {
            first_batch_rounds = Some(fixture.remote.snapshot().read_rounds);
        }
        rows += batch.num_rows();
    }
    let io = fixture.remote.snapshot();
    let decode = reader.metrics();
    RunTelemetry {
        rows,
        io,
        first_batch_rounds: first_batch_rounds.unwrap_or(io.read_rounds),
        decode,
    }
}

/// Executes an unfiltered or `RowFilter`-filtered `parquet` (`arrow-rs`) read
/// and returns the number of emitted rows.
fn run_parquet(
    fixture: &Fixture,
    projection_roots: Option<&[usize]>,
    filter: Option<(usize, Int64Pred)>,
) -> usize {
    let mut builder = ParquetRecordBatchReaderBuilder::new_with_metadata(
        fixture.file_bytes.clone(),
        fixture.old_meta.clone(),
    )
    .with_batch_size(BATCH_SIZE);

    if let Some(roots) = projection_roots {
        let mask = ProjectionMask::roots(builder.parquet_schema(), roots.iter().copied());
        builder = builder.with_projection(mask);
    }

    if let Some((filter_root, pred)) = filter {
        let filter_mask = ProjectionMask::roots(builder.parquet_schema(), [filter_root]);
        let predicate = ArrowPredicateFn::new(filter_mask, move |batch| {
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("Int64 filter column");
            Ok(pred.eval_arrow(col))
        });
        builder = builder.with_row_filter(RowFilter::new(vec![Box::new(predicate)]));
    }

    let reader = builder.build().expect("build parquet reader");
    let mut rows = 0usize;
    for batch in reader {
        rows += black_box(batch.expect("decode parquet batch")).num_rows();
    }
    rows
}

/// Times at least one repetition and returns the fastest wall duration in ms
/// and the value from that same repetition. The first sample wins ties.
fn best_ms<T>(reps: usize, mut f: impl FnMut() -> T) -> (f64, T) {
    let mut best = None;
    for _ in 0..reps.max(1) {
        let start = Instant::now();
        let value = f();
        let elapsed = start.elapsed();
        if best
            .as_ref()
            .is_none_or(|(duration, _)| elapsed < *duration)
        {
            best = Some((elapsed, value));
        }
    }
    let (duration, value) = best.expect("at least one rep");
    (duration.as_secs_f64() * 1e3, value)
}

/// Arithmetic simulated latency (`wall_ms + rounds * rtt_ms`), without sleep.
fn sim_rtt_ms(wall_ms: f64, rounds: u64, rtt_ms: f64) -> f64 {
    wall_ms + (rounds as f64) * rtt_ms
}

/// Definition of one selectivity sweep case.
struct SweepCase {
    name: String,
    pattern: Pattern,
    pred: Int64Pred,
}

/// Definition of one encoding/type breakdown case.
struct EncodingCase {
    name: String,
    pattern: Pattern,
    pred: Int64Pred,
    payload_col: &'static str,
    payload_root: usize,
    use_view_schema: bool,
}

/// Returns the 21 selectivity-sweep cases (`3 patterns x 7 selectivities`).
fn sweep_cases(rows: usize) -> Vec<SweepCase> {
    let mut out = Vec::with_capacity(21);
    for pattern in [Pattern::Sorted, Pattern::Clustered, Pattern::Scattered] {
        for sel in Selectivity::ALL {
            let name = format!("{}_{}", pattern.label(), sel.label());
            if case_selected(&name) {
                out.push(SweepCase {
                    name,
                    pattern,
                    pred: sel.predicate(pattern, rows),
                });
            }
        }
    }
    out
}

/// Returns the encoding and nested-type isolation cases at `1%` and `10%`
/// (`clustered` and `scattered`).
fn encoding_cases(rows: usize) -> Vec<EncodingCase> {
    const SPECS: &[(&str, &str, usize, bool)] = &[
        ("rle_dict", "dict_str", 3, false),
        ("plain_utf8", "plain_str", 4, false),
        ("plain_utf8view", "plain_str", 4, true),
        ("delta_bytes", "delta_str", 5, false),
        ("nested_struct", "payload_struct", 7, false),
        ("nested_list", "payload_list", 8, false),
        ("plain_i64", "payload_i64", 6, false),
        ("delta_i64", EXTRA_PAYLOADS[0].0, EXTRA_PAYLOAD_ROOT, false),
        (
            "split_f64",
            EXTRA_PAYLOADS[1].0,
            EXTRA_PAYLOAD_ROOT + 1,
            false,
        ),
        (
            "plain_ascii",
            EXTRA_PAYLOADS[2].0,
            EXTRA_PAYLOAD_ROOT + 2,
            false,
        ),
    ];

    let mut out = Vec::new();
    for &(enc_label, payload_col, payload_root, use_view_schema) in SPECS {
        for pattern in [Pattern::Clustered, Pattern::Scattered] {
            for sel in [Selectivity::Pct1, Selectivity::Pct10] {
                let name = format!("enc_{enc_label}_{}_{}", pattern.label(), sel.label());
                if case_selected(&name) {
                    out.push(EncodingCase {
                        name,
                        pattern,
                        pred: sel.predicate(pattern, rows),
                        payload_col,
                        payload_root,
                        use_view_schema,
                    });
                }
            }
        }
    }
    out
}

/// Runs the fast tabular best-of-`reps` report with full remote I/O and
/// `FetchPolicy` telemetry.
fn run_best_of(reps: usize) {
    let rows = bench_rows();
    let fixture = build_fixture(rows, false);
    let num_rgs = fixture.par1_meta.parquet_metadata().row_groups.len();
    println!(
        "# pruning bench rows={rows} rgs={num_rgs} page_rows={PAGE_ROW_LIMIT} compression={} file_bytes={} meta_bytes={} meta_rounds={} reps={reps}",
        fixture.compression_name,
        fixture.file_bytes.len(),
        fixture.meta_open_io.bytes_read,
        fixture.meta_open_io.read_rounds,
    );

    // 1. Unfiltered full-read baseline.
    let (base_par1_ms, base_old_ms) = if case_selected("baseline_full") {
        let par1_check = run_par1(
            &fixture,
            false,
            Projection::All,
            None,
            FetchPolicy::RowGroup,
        );
        let old_check = run_parquet(&fixture, None, None);
        if par1_check.rows != old_check || par1_check.rows != rows {
            record_failure(
                "baseline_full",
                &format!(
                    "row mismatch: expected {rows}, par1 {}, parquet {old_check}",
                    par1_check.rows
                ),
            );
            (f64::NAN, f64::NAN)
        } else {
            let (par1_ms, tel) = best_ms(reps, || {
                run_par1(
                    &fixture,
                    false,
                    Projection::All,
                    None,
                    FetchPolicy::RowGroup,
                )
            });
            let (old_ms, _) = best_ms(reps, || run_parquet(&fixture, None, None));
            println!();
            println!(
                "{:<28} {:>8} {:>9} {:>9} {:>10} {:>6} {:>7} {:>7}",
                "baseline", "rows", "par1_ms", "pq_ms", "bytes_rd", "rnds", "pg_dec", "pg_skp"
            );
            println!(
                "{:<28} {:>8} {:>9.2} {:>9.2} {:>10} {:>6} {:>7} {:>7}",
                "baseline_full",
                tel.rows,
                par1_ms,
                old_ms,
                tel.io.bytes_read,
                tel.io.read_rounds,
                tel.decode.pages_decompressed,
                tel.decode.pages_skipped,
            );
            (par1_ms, old_ms)
        }
    } else {
        (f64::NAN, f64::NAN)
    };

    // 2. Selectivity sweep x pattern x FetchPolicy + remote I/O telemetry.
    let sweeps = sweep_cases(rows);
    if !sweeps.is_empty() {
        println!();
        println!(
            "{:<20} {:<11} {:>6} {:>7} {:>7} {:>10} {:>9} {:>5} {:>5} {:>5} {:>6} {:>6} {:>4} {:>7} {:>7}",
            "case",
            "policy",
            "rows",
            "wall_ms",
            "pq_ms",
            "phys_b",
            "dec_b",
            "calls",
            "rnds",
            "1st_r",
            "pg_dec",
            "pg_skp",
            "rg_p",
            "sim20ms",
            "sim50ms"
        );

        let policies = [
            ("RowGroup", FetchPolicy::RowGroup),
            ("FilterFirst", FetchPolicy::FilterFirst),
            ("Adaptive", FetchPolicy::Adaptive),
        ];

        for case in &sweeps {
            let filter = case.pred.to_par1_filter(case.pattern.column_name());
            let old_rows =
                run_parquet(&fixture, None, Some((case.pattern.root_index(), case.pred)));
            let (pq_ms, _) = best_ms(reps, || {
                run_parquet(&fixture, None, Some((case.pattern.root_index(), case.pred)))
            });

            for (policy_name, policy) in policies {
                let check = run_par1(
                    &fixture,
                    false,
                    Projection::All,
                    Some(filter.clone()),
                    policy,
                );
                if check.rows != old_rows {
                    record_failure(
                        &format!("{}/{policy_name}", case.name),
                        &format!("row mismatch: par1 {} vs parquet {old_rows}", check.rows),
                    );
                    continue;
                }

                let (wall_ms, tel) = best_ms(reps, || {
                    run_par1(
                        &fixture,
                        false,
                        Projection::All,
                        Some(filter.clone()),
                        policy,
                    )
                });
                let sim20 = sim_rtt_ms(wall_ms, tel.io.read_rounds, 20.0);
                let sim50 = sim_rtt_ms(wall_ms, tel.io.read_rounds, 50.0);
                println!(
                    "{:<20} {:<11} {:>6} {:>7.2} {:>7.2} {:>10} {:>9} {:>5} {:>5} {:>5} {:>6} {:>6} {:>4} {:>7.1} {:>7.1}",
                    case.name,
                    policy_name,
                    tel.rows,
                    wall_ms,
                    pq_ms,
                    tel.io.bytes_read,
                    tel.decode.compressed_bytes_consumed,
                    tel.io.read_calls,
                    tel.io.read_rounds,
                    tel.first_batch_rounds,
                    tel.decode.pages_decompressed,
                    tel.decode.pages_skipped,
                    tel.decode.row_groups_pruned,
                    sim20,
                    sim50,
                );
            }
        }
        if !base_par1_ms.is_nan() && !base_old_ms.is_nan() {
            println!(
                "# unfiltered baseline: par1={base_par1_ms:.2}ms parquet={base_old_ms:.2}ms file_bytes={}",
                fixture.file_bytes.len()
            );
        }
    }

    // 3. Encoding & nested-type breakdown.
    let encodings = encoding_cases(rows);
    if !encodings.is_empty() {
        println!();
        println!(
            "{:<34} {:>6} {:>7} {:>7} {:>7} {:>7} {:>6} {:>9} {:>9} {:>6} {:>6}",
            "encoding_case",
            "rows",
            "full_ms",
            "rg_ms",
            "ff_ms",
            "pq_ms",
            "spd",
            "rg_phys_b",
            "ff_phys_b",
            "pg_dec",
            "pg_skp"
        );

        let mut extra = None;
        for case in &encodings {
            let fixture: &Fixture = if case.payload_root >= EXTRA_PAYLOAD_ROOT {
                extra.get_or_insert_with(|| build_fixture(rows, true))
            } else {
                &fixture
            };
            let filter_col = case.pattern.column_name();
            let proj = Projection::names([filter_col, case.payload_col]);
            let roots = [case.pattern.root_index(), case.payload_root];
            let filter = case.pred.to_par1_filter(filter_col);

            let old_rows = run_parquet(
                fixture,
                Some(&roots),
                Some((case.pattern.root_index(), case.pred)),
            );
            // Preserve the same warm-up as the original encoding cases.
            run_par1(
                fixture,
                case.use_view_schema,
                proj.clone(),
                Some(filter.clone()),
                FetchPolicy::FilterFirst,
            );
            let (full_ms, full_tel) = best_ms(reps, || {
                run_par1(
                    fixture,
                    case.use_view_schema,
                    proj.clone(),
                    None,
                    FetchPolicy::RowGroup,
                )
            });
            let (rg_ms, rg_tel) = best_ms(reps, || {
                run_par1(
                    fixture,
                    case.use_view_schema,
                    proj.clone(),
                    Some(filter.clone()),
                    FetchPolicy::RowGroup,
                )
            });
            let (ff_ms, ff_tel) = best_ms(reps, || {
                run_par1(
                    fixture,
                    case.use_view_schema,
                    proj.clone(),
                    Some(filter.clone()),
                    FetchPolicy::FilterFirst,
                )
            });
            let (pq_ms, _) = best_ms(reps, || {
                run_parquet(
                    fixture,
                    Some(&roots),
                    Some((case.pattern.root_index(), case.pred)),
                )
            });
            if full_tel.rows != rows || rg_tel.rows != old_rows || ff_tel.rows != old_rows {
                record_failure(
                    &case.name,
                    &format!(
                        "row mismatch: full {} vs {rows}, RowGroup {}, FilterFirst {}, parquet {old_rows}",
                        full_tel.rows, rg_tel.rows, ff_tel.rows
                    ),
                );
                continue;
            }
            let speedup = if ff_ms > 0.0 {
                full_ms / ff_ms
            } else {
                f64::INFINITY
            };
            println!(
                "{:<34} {:>6} {:>7.2} {:>7.2} {:>7.2} {:>7.2} {:>5.1}x {:>9} {:>9} {:>6} {:>6}",
                case.name,
                ff_tel.rows,
                full_ms,
                rg_ms,
                ff_ms,
                pq_ms,
                speedup,
                rg_tel.io.bytes_read,
                ff_tel.io.bytes_read,
                ff_tel.decode.pages_decompressed,
                ff_tel.decode.pages_skipped,
            );
        }
    }
}

/// Criterion benchmark group entry point (used when `PAR1_BEST` is unset).
fn bench_criterion(c: &mut Criterion) {
    let rows = bench_rows();
    let fixture = build_fixture(rows, false);

    if case_selected("baseline_full") {
        let mut group = c.benchmark_group("baseline_full");
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("par1_unfiltered", |b| {
            b.iter(|| {
                run_par1(
                    &fixture,
                    false,
                    Projection::All,
                    None,
                    FetchPolicy::RowGroup,
                )
            });
        });
        group.bench_function("parquet_unfiltered", |b| {
            b.iter(|| run_parquet(&fixture, None, None));
        });
        group.finish();
    }

    for case in sweep_cases(rows) {
        let filter = case.pred.to_par1_filter(case.pattern.column_name());
        let old_rows = run_parquet(&fixture, None, Some((case.pattern.root_index(), case.pred)));
        let par1_rows = run_par1(
            &fixture,
            false,
            Projection::All,
            Some(filter.clone()),
            FetchPolicy::Adaptive,
        )
        .rows;
        if par1_rows != old_rows {
            record_failure(
                &case.name,
                &format!("row mismatch: par1 {par1_rows} vs parquet {old_rows}"),
            );
            continue;
        }

        let mut group = c.benchmark_group(&case.name);
        group.throughput(Throughput::Elements(rows as u64));
        for (policy_name, policy) in [
            ("par1_row_group", FetchPolicy::RowGroup),
            ("par1_filter_first", FetchPolicy::FilterFirst),
            ("par1_adaptive", FetchPolicy::Adaptive),
        ] {
            let f = filter.clone();
            group.bench_function(policy_name, |b| {
                b.iter(|| run_par1(&fixture, false, Projection::All, Some(f.clone()), policy));
            });
        }
        group.bench_function("parquet_row_filter", |b| {
            b.iter(|| run_parquet(&fixture, None, Some((case.pattern.root_index(), case.pred))));
        });
        group.finish();
    }

    let mut extra = None;
    for case in encoding_cases(rows) {
        let fixture: &Fixture = if case.payload_root >= EXTRA_PAYLOAD_ROOT {
            extra.get_or_insert_with(|| build_fixture(rows, true))
        } else {
            &fixture
        };
        let filter_col = case.pattern.column_name();
        let proj = Projection::names([filter_col, case.payload_col]);
        let roots = [case.pattern.root_index(), case.payload_root];
        let filter = case.pred.to_par1_filter(filter_col);

        let old_rows = run_parquet(
            fixture,
            Some(&roots),
            Some((case.pattern.root_index(), case.pred)),
        );
        let par1_rows = run_par1(
            fixture,
            case.use_view_schema,
            proj.clone(),
            Some(filter.clone()),
            FetchPolicy::FilterFirst,
        )
        .rows;
        if par1_rows != old_rows {
            record_failure(
                &case.name,
                &format!("row mismatch: par1 {par1_rows} vs parquet {old_rows}"),
            );
            continue;
        }

        let mut group = c.benchmark_group(&case.name);
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("par1_unfiltered", |b| {
            b.iter(|| {
                run_par1(
                    fixture,
                    case.use_view_schema,
                    proj.clone(),
                    None,
                    FetchPolicy::RowGroup,
                )
            });
        });
        group.bench_function("par1_filter_first", |b| {
            b.iter(|| {
                run_par1(
                    fixture,
                    case.use_view_schema,
                    proj.clone(),
                    Some(filter.clone()),
                    FetchPolicy::FilterFirst,
                )
            });
        });
        group.bench_function("parquet_row_filter", |b| {
            b.iter(|| {
                run_parquet(
                    fixture,
                    Some(&roots),
                    Some((case.pattern.root_index(), case.pred)),
                )
            });
        });
        group.finish();
    }
}

criterion_group!(benches, bench_criterion);

fn main() -> ExitCode {
    if let Some(reps) = std::env::var("PAR1_BEST").ok().and_then(|v| v.parse().ok()) {
        run_best_of(reps);
    } else {
        benches();
        Criterion::default().configure_from_args().final_summary();
    }

    let failed = FAILED.lock().unwrap_or_else(PoisonError::into_inner);
    if failed.is_empty() {
        return ExitCode::SUCCESS;
    }
    println!("FAIL {} cases: {}", failed.len(), failed.join(", "));
    ExitCode::FAILURE
}
