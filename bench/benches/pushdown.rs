//! Predicate pushdown vs. reading the full scan projection and filtering Arrow batches.
//!
//! The non-empty string cases exercise short runs of empty and non-empty values across
//! PLAIN, dictionary, fallback, and nullable layouts. The narrow and wide scans test
//! scattered selections that touch nearly every page, so saved decode work has to
//! outweigh selection overhead. Keeping or dropping predicate columns tests the cost
//! of compacting materialized filter columns. Remote scans without page indexes and
//! short LIMITs expose wasted requests and trailing payload work.
//!
//! `PAR1_BEST=<reps>` prints best-of-N timings (milliseconds); unset it for Criterion.
//! `PAR1_BENCH_ROWS` (default 262144), `PAR1_BENCH_CASES` (CSV substrings), and
//! `PAR1_BENCH_COMPRESSION` (default snappy; narrow scans always uncompressed) apply
//! to both modes. `PAR1_BENCH_PATHS` selects CPU path names (CSV); selected paths
//! are verified once before timing. An explicit filter disables remote LIMIT
//! timings; remote-only cases map `par1_push` to the three par1 fetch policies
//! and `pq_push` to the parquet push decoder. File construction and metadata
//! loading are outside the timings.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::io;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use arrow::compute::kernels::cmp;
use arrow::compute::{and, filter_record_batch};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, Scalar,
    StringArray, StringViewArray, TimestampMillisecondArray,
};
use arrow_schema::{ArrowError, Field, Schema};
use bytes::Bytes;
use criterion::{Criterion, Throughput};
use par1::{
    ColumnPath, ColumnPredicate, ColumnTarget, Compression, DecodeMetrics, EnabledStatistics,
    Encoding, FetchPolicy, FileDecoderBuilder, Filter, IoHints, OpenConfig, PageIndexPolicy,
    ParquetWriter, Projection, ReadAt, ReaderMetadata, ScalarValue, WriterProperties,
};
use par1_format::types::PageType;
use parquet::DecodeResult;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions, RowFilter,
};
use parquet::arrow::push_decoder::ParquetPushDecoderBuilder;
use parquet::file::metadata::PageIndexPolicy as ParquetPageIndexPolicy;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const ROW_GROUP_ROWS: usize = 65_536;
const PAGE_ROWS: usize = 4_096;
const BATCH_ROWS: usize = 8_192;

#[derive(Clone, Copy)]
enum Data {
    TextView,
    TextUtf8,
    TextDictView,
    TextFallbackView,
    TextNullableView,
    Narrow {
        i64_values: bool,
        null_pct: Option<u8>,
    },
    Wide {
        rare: bool,
    },
}

#[derive(Clone, Copy)]
enum Test {
    NonEmpty,
    I32Lt(i32),
    I64Lt(i64),
    F64Gt(f64),
    TimestampGe(i64),
}

type Predicate = (usize, Test);

impl Test {
    fn arrow_scalar(self, exemplar: &dyn Array) -> Scalar<ArrayRef> {
        let value: ArrayRef = match self {
            Self::NonEmpty if exemplar.as_any().is::<StringViewArray>() => {
                Arc::new(StringViewArray::from(vec![""]))
            }
            Self::NonEmpty => Arc::new(StringArray::from(vec![""])),
            Self::I32Lt(v) => Arc::new(Int32Array::from(vec![v])),
            Self::I64Lt(v) => Arc::new(Int64Array::from(vec![v])),
            Self::F64Gt(v) => Arc::new(Float64Array::from(vec![v])),
            Self::TimestampGe(v) => Arc::new(TimestampMillisecondArray::from(vec![v])),
        };
        Scalar::new(value)
    }

    fn eval(
        self,
        column: &dyn Array,
        scalar: &Scalar<ArrayRef>,
    ) -> Result<BooleanArray, ArrowError> {
        match self {
            Self::NonEmpty => cmp::neq(&column, scalar),
            Self::I32Lt(_) | Self::I64Lt(_) => cmp::lt(&column, scalar),
            Self::F64Gt(_) => cmp::gt(&column, scalar),
            Self::TimestampGe(_) => cmp::gt_eq(&column, scalar),
        }
    }

    fn par1(self, leaf: usize) -> Filter {
        let predicate = match self {
            Self::NonEmpty => ColumnPredicate::NotEq(ScalarValue::Bytes(Bytes::new())),
            Self::I32Lt(v) => ColumnPredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int32(v), false)),
            },
            Self::I64Lt(v) => ColumnPredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Int64(v), false)),
            },
            Self::F64Gt(v) => ColumnPredicate::Range {
                lower: Some((ScalarValue::Float64(v), false)),
                upper: None,
            },
            Self::TimestampGe(v) => ColumnPredicate::Range {
                lower: Some((ScalarValue::Int64(v), true)),
                upper: None,
            },
        };
        Filter::Column {
            target: ColumnTarget::Leaf(leaf),
            predicate,
            null_allowed: false,
        }
    }
}

#[derive(Clone)]
struct Case {
    name: &'static str,
    predicates: &'static [Predicate],
    projection: Output,
    limit: Option<usize>,
    remote_only: bool,
}

#[derive(Clone, Copy)]
enum Output {
    AllColumns,
    ExcludeFilterColumn,
}

impl Output {
    const fn label(self) -> &'static str {
        match self {
            Self::AllColumns => "all",
            Self::ExcludeFilterColumn => "excl",
        }
    }
}

impl Case {
    fn cpu(name: &'static str, predicates: &'static [Predicate], projection: Output) -> Self {
        Self {
            name,
            predicates,
            projection,
            limit: None,
            remote_only: false,
        }
    }

    fn limit(name: &'static str, predicates: &'static [Predicate]) -> Self {
        Self {
            limit: Some(10),
            ..Self::cpu(name, predicates, Output::AllColumns)
        }
    }

    fn remote(name: &'static str, predicates: &'static [Predicate]) -> Self {
        Self {
            remote_only: true,
            ..Self::cpu(name, predicates, Output::ExcludeFilterColumn)
        }
    }

    fn id(&self) -> String {
        let projection = self.projection.label();
        if self.name.ends_with(projection) {
            self.name.to_owned()
        } else {
            format!("{}/{projection}", self.name)
        }
    }
}

const NON_EMPTY: &[Predicate] = &[(0, Test::NonEmpty)];
const COMPOSITE: &[Predicate] = &[(1, Test::F64Gt(99.0)), (3, Test::TimestampGe(9_000))];

fn cases() -> Vec<(Data, bool, Vec<Case>)> {
    use Output::{AllColumns as All, ExcludeFilterColumn as Excl};
    let both = |name, predicates| {
        [
            Case::cpu(name, predicates, All),
            Case::cpu(name, predicates, Excl),
        ]
    };
    let optional_narrow = |null_pct, name_40, name_90| {
        (
            Data::Narrow {
                i64_values: false,
                null_pct: Some(null_pct),
            },
            true,
            [
                both(name_40, &[(0, Test::I32Lt(40))]),
                both(name_90, &[(0, Test::I32Lt(90))]),
            ]
            .into_iter()
            .flatten()
            .collect(),
        )
    };
    vec![
        (
            Data::TextView,
            true,
            both("text_utf8view_neq_empty", NON_EMPTY)
                .into_iter()
                .chain([Case::limit("limit10_utf8view_neq_empty", NON_EMPTY)])
                .collect(),
        ),
        (
            Data::TextUtf8,
            true,
            both("text_utf8_neq_empty", NON_EMPTY).to_vec(),
        ),
        (
            Data::TextDictView,
            true,
            both("text_dict_utf8view_neq_empty", NON_EMPTY).to_vec(),
        ),
        (
            Data::TextFallbackView,
            true,
            both("text_dict_fallback_utf8view_neq_empty", NON_EMPTY).to_vec(),
        ),
        (
            Data::TextNullableView,
            true,
            both("text_nullable_utf8view_neq_empty", NON_EMPTY).to_vec(),
        ),
        (
            Data::Narrow {
                i64_values: false,
                null_pct: None,
            },
            true,
            [
                both("narrow_i32_unsel_40pct", &[(0, Test::I32Lt(40))]),
                both("narrow_i32_unsel_90pct", &[(0, Test::I32Lt(90))]),
                both("narrow_i32_sel_10pct", &[(0, Test::I32Lt(10))]),
            ]
            .into_iter()
            .flatten()
            .collect(),
        ),
        optional_narrow(0, "narrow_i32_null0_40pct", "narrow_i32_null0_90pct"),
        optional_narrow(5, "narrow_i32_null5_40pct", "narrow_i32_null5_90pct"),
        (
            Data::Narrow {
                i64_values: true,
                null_pct: None,
            },
            true,
            [
                both("narrow_i64_unsel_40pct", &[(0, Test::I64Lt(40))]),
                both("narrow_i64_unsel_90pct", &[(0, Test::I64Lt(90))]),
            ]
            .into_iter()
            .flatten()
            .collect(),
        ),
        (
            Data::Narrow {
                i64_values: true,
                null_pct: Some(0),
            },
            true,
            [
                both("narrow_i64_null0_40pct", &[(0, Test::I64Lt(40))]),
                both("narrow_i64_null0_90pct", &[(0, Test::I64Lt(90))]),
            ]
            .into_iter()
            .flatten()
            .collect(),
        ),
        (
            Data::Wide { rare: false },
            true,
            [
                both("wide_scattered_50pct", &[(0, Test::I64Lt(50))]),
                both("wide_scattered_90pct", &[(0, Test::I64Lt(90))]),
                both("wide_scattered_99pct", &[(0, Test::I64Lt(99))]),
            ]
            .into_iter()
            .flatten()
            .chain([
                Case::cpu("composite_and_all", COMPOSITE, All),
                Case::cpu("composite_and_excl", COMPOSITE, Excl),
                Case::cpu(
                    "composite_and_10x50_all",
                    &[(1, Test::F64Gt(90.0)), (0, Test::I64Lt(50))],
                    All,
                ),
                Case::cpu(
                    "composite_and_10x50_excl",
                    &[(1, Test::F64Gt(90.0)), (0, Test::I64Lt(50))],
                    Excl,
                ),
                Case::limit("limit10_scattered_10pct", &[(0, Test::I64Lt(10))]),
                Case::limit("limit10_composite_and", COMPOSITE),
            ])
            .collect(),
        ),
        (
            Data::Wide { rare: false },
            false,
            vec![
                Case::remote("no_page_idx_clustered_10pct", &[(5, Test::I64Lt(10))]),
                Case::remote("no_page_idx_scattered_50pct", &[(0, Test::I64Lt(50))]),
                Case::remote("no_page_idx_utf8view_15pct", &[(2, Test::NonEmpty)]),
            ],
        ),
        (
            Data::Wide { rare: true },
            false,
            vec![Case::remote(
                "no_page_idx_rare",
                &[(1, Test::F64Gt(99.9)), (0, Test::I64Lt(10))],
            )],
        ),
    ]
}

fn compression() -> Compression {
    match std::env::var("PAR1_BENCH_COMPRESSION")
        .as_deref()
        .unwrap_or("")
    {
        "" | "snappy" => Compression::SNAPPY,
        "uncompressed" => Compression::UNCOMPRESSED,
        "zstd" => Compression::ZSTD(Default::default()),
        "lz4_raw" => Compression::LZ4_RAW,
        "lz4" => Compression::LZ4,
        "gzip" => Compression::GZIP(Default::default()),
        "brotli" => Compression::BROTLI(Default::default()),
        other => panic!("unknown PAR1_BENCH_COMPRESSION: {other}"),
    }
}

fn random_text(rng: &mut StdRng) -> String {
    // Include inline views, multibyte UTF-8, and long out-of-line views.
    let len = rng.random_range(1..=48);
    let letters = ['a', 'b', 'C', 'D', 'é', '中', '0', '-', ' ', '/'];
    (0..len)
        .map(|_| letters[rng.random_range(0..letters.len())])
        .collect()
}

fn sparse_text(rows: usize, dict: bool) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(44);
    let phrases: Vec<_> = (0..256).map(|_| random_text(&mut rng)).collect();
    let mut out = Vec::with_capacity(rows);
    while out.len() < rows {
        // Mirror arrow-rs: choose a state for 1..=3 rows. Adjacent equal states
        // merge into runs of ~8 rows overall; matching runs average ~2.4 rows.
        let len = rng.random_range(1..=3).min(rows - out.len());
        let empty = rng.random_range(0..100) < 85;
        out.extend((0..len).map(|_| {
            if empty {
                String::new()
            } else if dict {
                phrases[rng.random_range(0..phrases.len())].clone()
            } else {
                random_text(&mut rng)
            }
        }));
    }
    out
}

fn data_batch(data: Data, rows: usize) -> RecordBatch {
    let mut rng = StdRng::seed_from_u64(82);
    let mut null_rng = StdRng::seed_from_u64(83);
    let ts = || TimestampMillisecondArray::from_iter_values((0..rows).map(|i| (i % 10_000) as i64));
    let columns: Vec<(&str, ArrayRef)> = match data {
        Data::Narrow {
            i64_values,
            null_pct,
        } => ["key", "int_1", "int_2", "int_3"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| {
                if i64_values {
                    let array = Int64Array::from_iter((0..rows).map(|_| {
                        let value = if i == 0 {
                            i64::from(rng.random_range(0..100))
                        } else {
                            rng.random::<i64>()
                        };
                        (null_rng.random_range(0..100) >= null_pct.unwrap_or(0)).then_some(value)
                    }));
                    return (name, Arc::new(array) as ArrayRef);
                }
                let array = Int32Array::from_iter((0..rows).map(|_| {
                    let value = if i == 0 {
                        rng.random_range(0..100)
                    } else {
                        rng.random::<i32>()
                    };
                    (null_rng.random_range(0..100) >= null_pct.unwrap_or(0)).then_some(value)
                }));
                (name, Arc::new(array) as ArrayRef)
            })
            .collect(),
        Data::Wide { rare } => vec![
            (
                "key",
                Arc::new(Int64Array::from_iter_values((0..rows).map(|i| {
                    if rare {
                        // Only group 1 has a high score AND a small key. Both
                        // statistics overlap in every complete group, so the
                        // other groups require filter reads to prove no match.
                        match i % ROW_GROUP_ROWS {
                            0 => return 0,
                            1 if i == ROW_GROUP_ROWS + 1 => return 0,
                            1 => return 99,
                            _ => {}
                        }
                    }
                    rng.random_range(0..100i64)
                }))),
            ),
            (
                "score",
                Arc::new(Float64Array::from_iter_values((0..rows).map(|i| {
                    if rare && i % ROW_GROUP_ROWS == 1 {
                        100.0
                    } else {
                        rng.random_range(0.0..if rare { 99.9 } else { 100.0 })
                    }
                }))),
            ),
            (
                "text",
                Arc::new(StringViewArray::from_iter_values(sparse_text(rows, false))),
            ),
            ("ts", Arc::new(ts())),
            (
                "dict_text",
                Arc::new(StringArray::from_iter_values(
                    (0..rows).map(|_| format!("category-{}", rng.random_range(0..128))),
                )),
            ),
            (
                "cluster_key",
                Arc::new(Int64Array::from_iter_values(
                    (0..rows).map(|i| i64::from(i % 10_000 >= 1_000) * 99),
                )),
            ),
            (
                "event_id",
                Arc::new(Int64Array::from_iter_values(
                    (0..rows).map(|_| rng.random::<i64>()),
                )),
            ),
            (
                "note",
                Arc::new(StringViewArray::from_iter_values(
                    (0..rows).map(|_| random_text(&mut rng)),
                )),
            ),
        ],
        Data::TextView
        | Data::TextUtf8
        | Data::TextDictView
        | Data::TextFallbackView
        | Data::TextNullableView => {
            let text = sparse_text(rows, matches!(data, Data::TextDictView));
            let text: ArrayRef = if matches!(data, Data::TextUtf8) {
                Arc::new(StringArray::from_iter_values(text))
            } else if matches!(data, Data::TextNullableView) {
                Arc::new(StringViewArray::from_iter(text.into_iter().map(|value| {
                    (null_rng.random_range(0..100) >= 5).then_some(value)
                })))
            } else {
                Arc::new(StringViewArray::from_iter_values(text))
            };
            vec![
                ("text", text),
                (
                    "event_id",
                    Arc::new(Int64Array::from_iter_values(
                        (0..rows).map(|_| rng.random::<i64>()),
                    )),
                ),
                ("ts", Arc::new(ts())),
            ]
        }
    };
    let (fields, arrays): (Vec<_>, Vec<_>) = columns
        .into_iter()
        .map(|(name, col)| {
            let nullable = matches!(
                data,
                Data::Narrow {
                    null_pct: Some(_),
                    ..
                }
            ) || (matches!(data, Data::TextNullableView)
                && name == "text");
            (Field::new(name, col.data_type().clone(), nullable), col)
        })
        .unzip();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

#[derive(Default)]
struct IoCounters {
    bytes: AtomicU64,
    calls: AtomicU64,
    rounds: AtomicU64,
}

impl IoCounters {
    fn request(&self, calls: usize, bytes: usize) {
        self.bytes.fetch_add(bytes as u64, Relaxed);
        self.calls.fetch_add(calls as u64, Relaxed);
        self.rounds.fetch_add(1, Relaxed);
    }
}

/// Zero-copy simulated remote storage. A batch of ranges requested by either
/// decoder counts as one round, and each range within it counts as one call.
struct CountingRemoteSource {
    file: Bytes,
    io: IoCounters,
}

impl CountingRemoteSource {
    fn new(file: &Bytes) -> Self {
        Self {
            file: file.clone(),
            io: IoCounters::default(),
        }
    }
}

impl ReadAt for CountingRemoteSource {
    fn size(&self) -> io::Result<u64> {
        ReadAt::size(&self.file)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        let bytes = self.file.read_at(range)?;
        self.io.request(1, bytes.len());
        Ok(bytes)
    }

    fn read_ranges(&self, ranges: &[Range<u64>]) -> io::Result<Vec<Bytes>> {
        let chunks = self.file.read_ranges(ranges)?;
        if !ranges.is_empty() {
            self.io
                .request(ranges.len(), chunks.iter().map(Bytes::len).sum());
        }
        Ok(chunks)
    }

    fn hints(&self) -> IoHints {
        IoHints::REMOTE
    }
}

struct Fixture {
    input: RecordBatch,
    file: Bytes,
    par1_meta: ReaderMetadata,
    pq_meta: ArrowReaderMetadata,
}

fn build_fixture(data: Data, page_index: bool, rows: usize, codec: Compression) -> Fixture {
    let input = data_batch(data, rows);
    let dict = match data {
        Data::TextDictView | Data::TextFallbackView => Some((0, "text")),
        Data::Wide { .. } => Some((4, "dict_text")),
        _ => None,
    };
    let mut props = WriterProperties::builder()
        .set_compression(if matches!(data, Data::Narrow { .. }) {
            Compression::UNCOMPRESSED
        } else {
            codec
        })
        .set_max_row_group_row_count(Some(ROW_GROUP_ROWS))
        .set_data_page_row_count_limit(PAGE_ROWS)
        .set_dictionary_enabled(false)
        .set_encoding(Encoding::PLAIN)
        .set_statistics_enabled(if page_index {
            EnabledStatistics::Page
        } else {
            EnabledStatistics::Chunk
        })
        .set_offset_index_disabled(!page_index);
    if let Some((_, name)) = dict {
        props = props.set_column_dictionary_enabled(ColumnPath::from(name), true);
        if matches!(data, Data::TextFallbackView) {
            props = props.set_column_dictionary_page_size_limit(ColumnPath::from(name), 8 * 1024);
        }
    }
    let mut file = Vec::new();
    let mut writer =
        ParquetWriter::try_new(&mut file, input.schema(), Some(props.build())).unwrap();
    writer.write(&input).unwrap();
    let meta = writer.close().unwrap();
    for group in meta.row_groups.iter() {
        for (leaf, column) in group.columns.iter().enumerate() {
            let pages = column
                .encoding_stats
                .as_deref()
                .expect("page encodings")
                .iter()
                .filter(|s| s.page_type != PageType::DICTIONARY_PAGE)
                .map(|s| s.encoding);
            let dict_leaf = dict.is_some_and(|(i, _)| i == leaf);
            if dict_leaf && matches!(data, Data::TextFallbackView) {
                let mut pages = pages.peekable();
                let first = pages.peek().copied();
                while pages.peek() == Some(&Encoding::RLE_DICTIONARY) {
                    pages.next();
                }
                let fell_back = pages.peek().is_some();
                assert!(pages.all(|encoding| encoding == Encoding::PLAIN));
                if group.num_rows >= i64::try_from(PAGE_ROWS * 2).unwrap() {
                    assert!(
                        first == Some(Encoding::RLE_DICTIONARY) && fell_back,
                        "fallback fixture must have dictionary and PLAIN data pages"
                    );
                }
            } else {
                let encoding = if dict_leaf {
                    Encoding::RLE_DICTIONARY
                } else {
                    Encoding::PLAIN
                };
                for found in pages {
                    assert_eq!(found, encoding, "data page encoding for leaf {leaf}");
                }
            }
            if !page_index {
                assert!(
                    column.column_index_offset.is_none() && column.offset_index_offset.is_none()
                );
            }
        }
    }
    let file = Bytes::from(file);
    let mut config = OpenConfig::default();
    config.page_index = PageIndexPolicy::Optional;
    let par1_meta = ReaderMetadata::open(&file, config).unwrap();
    let options =
        ArrowReaderOptions::new().with_page_index_policy(ParquetPageIndexPolicy::Optional);
    let pq_meta = ArrowReaderMetadata::load(&file, options).unwrap();
    Fixture {
        input,
        file,
        par1_meta,
        pq_meta,
    }
}

#[derive(Clone)]
struct TestScalar {
    leaf: usize,
    test: Test,
    scalar: Arc<Scalar<ArrayRef>>,
}

struct Plan<'a> {
    case: &'a Case,
    tests: Vec<TestScalar>,
    roots: Vec<usize>,
}

impl<'a> Plan<'a> {
    fn new(case: &'a Case, input: &RecordBatch) -> Self {
        let tests: Vec<_> = case
            .predicates
            .iter()
            .map(|&(leaf, test)| TestScalar {
                leaf,
                test,
                scalar: Arc::new(test.arrow_scalar(input.column(leaf).as_ref())),
            })
            .collect();
        let roots = (0..input.num_columns())
            .filter(|leaf| {
                matches!(case.projection, Output::AllColumns)
                    || !tests.iter().any(|test| test.leaf == *leaf)
            })
            .collect();
        Self { case, tests, roots }
    }

    fn mask(&self, batch: &RecordBatch) -> BooleanArray {
        let mut masks = self.tests.iter().map(|t| {
            t.test
                .eval(batch.column(t.leaf).as_ref(), &t.scalar)
                .unwrap()
        });
        let first = masks.next().unwrap();
        masks.fold(first, |acc, next| and(&acc, &next).unwrap())
    }

    fn compact(&self, batch: &RecordBatch, mask: &BooleanArray) -> RecordBatch {
        // Compute the predicate before dropping non-output columns, then compact
        // only the projected columns. Pushed and post-filtered outputs match.
        if self.roots.len() == batch.num_columns() {
            filter_record_batch(batch, mask).unwrap()
        } else {
            filter_record_batch(&batch.project(&self.roots).unwrap(), mask).unwrap()
        }
    }

    fn drain<E: std::fmt::Debug>(
        &self,
        batches: impl Iterator<Item = Result<RecordBatch, E>>,
        push: bool,
        mut visit: impl FnMut(&RecordBatch),
    ) -> usize {
        let mut rows = 0;
        for decoded in batches {
            let decoded = decoded.unwrap();
            if push {
                visit(&decoded);
                rows += black_box(&decoded).num_rows();
            } else {
                let mut batch = self.compact(&decoded, &self.mask(&decoded));
                if let Some(limit) = self.case.limit {
                    let remaining = limit - rows;
                    if batch.num_rows() > remaining {
                        batch = batch.slice(0, remaining);
                    }
                }
                visit(&batch);
                rows += black_box(&batch).num_rows();
                if self.case.limit == Some(rows) {
                    break;
                }
            }
        }
        rows
    }
}

fn par1_read(
    fixture: &Fixture,
    plan: &Plan<'_>,
    source: impl ReadAt,
    policy: FetchPolicy,
    push: bool,
    visit: impl FnMut(&RecordBatch),
) -> (usize, DecodeMetrics) {
    let mut builder = FileDecoderBuilder::new(fixture.par1_meta.clone())
        .with_batch_size(BATCH_ROWS)
        .with_fetch_policy(policy);
    if push {
        builder = builder
            .with_projection(Projection::roots(plan.roots.iter().copied()))
            .with_filters(plan.tests.iter().map(|t| t.test.par1(t.leaf)));
        if let Some(limit) = plan.case.limit {
            builder = builder.with_limit(limit);
        }
    }
    let mut reader = builder.build_reader(source).unwrap();
    let rows = plan.drain(&mut reader, push, visit);
    (rows, reader.metrics())
}

fn pq_read(
    fixture: &Fixture,
    plan: &Plan<'_>,
    source: impl ReadAt,
    push: bool,
    visit: impl FnMut(&RecordBatch),
) -> usize {
    // Use the decoder behind parquet's async reader so its default predicate
    // cache and selection heuristics are active. Drive it on the same in-memory
    // ranges as par1 without including an async runtime in the comparison.
    let mut builder = ParquetPushDecoderBuilder::new_with_metadata(fixture.pq_meta.clone())
        .with_batch_size(BATCH_ROWS);
    if push {
        let schema = builder.parquet_schema();
        let projection = ProjectionMask::roots(schema, plan.roots.iter().copied());
        // One predicate per input column so parquet can use the first selection
        // to avoid work on the subsequent filter columns as well as on payloads.
        let filters: Vec<Box<dyn ArrowPredicate>> = plan
            .tests
            .iter()
            .cloned()
            .map(|t| {
                let mask = ProjectionMask::roots(schema, [t.leaf]);
                Box::new(ArrowPredicateFn::new(mask, move |batch| {
                    t.test.eval(batch.column(0).as_ref(), &t.scalar)
                })) as Box<dyn ArrowPredicate>
            })
            .collect();
        builder = builder
            .with_projection(projection)
            .with_row_filter(RowFilter::new(filters));
        if let Some(limit) = plan.case.limit {
            builder = builder.with_limit(limit);
        }
    }
    let mut decoder = builder.build().unwrap();
    let batches = std::iter::from_fn(|| {
        loop {
            match decoder.try_decode().unwrap() {
                DecodeResult::Data(batch) => return Some(Ok::<_, std::convert::Infallible>(batch)),
                DecodeResult::NeedsData(ranges) => {
                    let buffers = source.read_ranges(&ranges).unwrap();
                    decoder.push_ranges(ranges, buffers).unwrap();
                }
                DecodeResult::Finished => return None,
            }
        }
    });
    plan.drain(batches, push, visit)
}

#[derive(Clone, Copy)]
enum Cpu {
    Par1Post,
    Par1Push,
    PqPost,
    PqPush,
}

const CPU: [Cpu; 4] = [Cpu::Par1Post, Cpu::Par1Push, Cpu::PqPost, Cpu::PqPush];

impl Cpu {
    const fn label(self) -> &'static str {
        match self {
            Self::Par1Post => "par1_post",
            Self::Par1Push => "par1_push",
            Self::PqPost => "pq_post",
            Self::PqPush => "pq_push",
        }
    }

    fn run(self, fixture: &Fixture, plan: &Plan<'_>, visit: impl FnMut(&RecordBatch)) -> usize {
        match self {
            Self::Par1Post | Self::Par1Push => {
                par1_read(
                    fixture,
                    plan,
                    &fixture.file,
                    FetchPolicy::RowGroup,
                    matches!(self, Self::Par1Push),
                    visit,
                )
                .0
            }
            Self::PqPost | Self::PqPush => pq_read(
                fixture,
                plan,
                &fixture.file,
                matches!(self, Self::PqPush),
                visit,
            ),
        }
    }
}

#[derive(Clone, Copy)]
enum Remote {
    Par1(FetchPolicy, &'static str),
    Pq,
}

const REMOTE: [Remote; 4] = [
    Remote::Par1(FetchPolicy::RowGroup, "row_group"),
    Remote::Par1(FetchPolicy::FilterFirst, "filter_first"),
    Remote::Par1(FetchPolicy::Adaptive, "adaptive"),
    Remote::Pq,
];

impl Remote {
    const fn label(self) -> &'static str {
        match self {
            Self::Par1(_, label) => label,
            Self::Pq => "pq_push",
        }
    }

    fn run(
        self,
        fixture: &Fixture,
        plan: &Plan<'_>,
        visit: impl FnMut(&RecordBatch),
    ) -> (usize, Telemetry) {
        let source = CountingRemoteSource::new(&fixture.file);
        let (rows, decode) = match self {
            Self::Par1(policy, _) => {
                let (rows, decode) = par1_read(fixture, plan, &source, policy, true, visit);
                (rows, Some(decode))
            }
            Self::Pq => (pq_read(fixture, plan, &source, true, visit), None),
        };
        let io = &source.io;
        (
            rows,
            Telemetry {
                bytes: io.bytes.load(Relaxed),
                calls: io.calls.load(Relaxed),
                rounds: io.rounds.load(Relaxed),
                decode,
            },
        )
    }
}

struct Telemetry {
    bytes: u64,
    calls: u64,
    rounds: u64,
    decode: Option<DecodeMetrics>,
}

/// Hash by column in row order, across batch boundaries. Hash logical string
/// values (not backing buffers or view descriptors), and floats by exact bits.
fn hash_batch(batch: &RecordBatch, expected: &Schema, hashes: &mut [DefaultHasher]) {
    assert_eq!(batch.schema().fields(), expected.fields());
    for (column, hash) in batch.columns().iter().zip(hashes) {
        let col = column.as_any();
        macro_rules! hash_values {
            ($array:ty) => {
                if let Some(col) = col.downcast_ref::<$array>() {
                    col.iter().for_each(|value| value.hash(hash));
                    continue;
                }
            };
        }
        hash_values!(Int32Array);
        hash_values!(Int64Array);
        hash_values!(TimestampMillisecondArray);
        hash_values!(StringArray);
        hash_values!(StringViewArray);
        let col = col
            .downcast_ref::<Float64Array>()
            .expect("fixture column type");
        col.iter()
            .for_each(|value| value.map(f64::to_bits).hash(hash));
    }
}

fn checksum(
    schema: &Schema,
    read: impl FnOnce(&mut dyn FnMut(&RecordBatch)) -> usize,
) -> (usize, Vec<u64>) {
    let mut hashes = vec![DefaultHasher::new(); schema.fields().len()];
    let rows = read(&mut |batch| hash_batch(batch, schema, &mut hashes));
    (rows, hashes.iter().map(Hasher::finish).collect())
}

struct CaseStats {
    rows_out: usize,
    match_pct: f64,
    mean_hit_run: f64,
}

fn count_as_f64(count: usize) -> f64 {
    f64::from(u32::try_from(count).expect("fixture too large"))
}

fn verify(
    fixture: &Fixture,
    plan: &Plan<'_>,
    id: &str,
    cpu: &[Cpu],
    remote: &[Remote],
) -> CaseStats {
    let expected = fixture.input.schema().project(&plan.roots).unwrap();
    let mask = plan.mask(&fixture.input);
    // Also check against the in-memory fixture so matching reader outputs cannot
    // hide a file encoding problem or a predicate that returns no rows.
    let reference = checksum(&expected, |visit| {
        let batch = plan.compact(&fixture.input, &mask);
        let rows = batch.num_rows().min(plan.case.limit.unwrap_or(usize::MAX));
        visit(&batch.slice(0, rows));
        rows
    });
    for &path in cpu {
        let got = checksum(&expected, |visit| path.run(fixture, plan, visit));
        assert_eq!(
            got,
            reference,
            "{id} {}: row count and column hashes",
            path.label()
        );
    }
    for &path in remote {
        let got = checksum(&expected, |visit| path.run(fixture, plan, visit).0);
        assert_eq!(
            got,
            reference,
            "{id} remote {}: row count and column hashes",
            path.label()
        );
    }
    let hits = count_as_f64(mask.true_count());
    let runs = mask.nulls().map_or_else(
        || mask.values().set_slices().count(),
        |valid| (mask.values() & valid.inner()).set_slices().count(),
    );
    CaseStats {
        rows_out: reference.0,
        match_pct: hits * 100.0 / count_as_f64(mask.len()),
        mean_hit_run: hits / count_as_f64(runs.max(1)),
    }
}

fn best<T>(reps: usize, mut run: impl FnMut() -> T) -> (f64, T) {
    (0..reps)
        .map(|_| {
            let start = Instant::now();
            let output = black_box(run());
            (start.elapsed().as_secs_f64() * 1e3, output)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap()
}

fn report_fixture(fixture: &Fixture, name: &str, page_index: bool) {
    let groups = &fixture.par1_meta.parquet_metadata().row_groups;
    let mut min = i32::MAX;
    let mut max = 0;
    for column in groups.iter().flat_map(|g| g.columns.iter()) {
        let pages = column
            .encoding_stats
            .as_deref()
            .expect("page encodings")
            .iter()
            .filter(|s| s.page_type != PageType::DICTIONARY_PAGE)
            .map(|s| s.count)
            .sum();
        min = min.min(pages);
        max = max.max(pages);
    }
    println!(
        "# fixture {name}: file_bytes={}, row_groups={}, data_pages_per_chunk={min}..{max}, page_index={page_index}",
        fixture.file.len(),
        groups.len()
    );
}

fn cpu_header() {
    println!(
        "{:<42} {:>9} {:>7} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "CPU case/projection",
        "rows_out",
        "match%",
        "hit_run",
        "par1_post",
        "par1_push",
        "push/post",
        "pq_post",
        "pq_push",
        "par1/pq"
    );
}

fn remote_table(samples: Vec<(String, &'static str, f64, Telemetry)>) {
    if samples.is_empty() {
        return;
    }
    println!(
        "\nRemote model: elapsed ms + serial request batches × RTT (no bandwidth charge); metadata cached"
    );
    println!(
        "{:<42} {:<12} {:>9} {:>12} {:>7} {:>7} {:>7} {:>7} {:>10} {:>10}",
        "Remote case/projection",
        "path",
        "ms",
        "phys_b",
        "calls",
        "rnds",
        "pg_dec",
        "pg_skp",
        "sim20ms",
        "sim50ms"
    );
    for (id, path, ms, t) in samples {
        let rounds = f64::from(u32::try_from(t.rounds).expect("benchmark round count"));
        let pg_dec = t
            .decode
            .map_or_else(|| "-".to_owned(), |d| d.pages_decompressed.to_string());
        let pg_skp = t
            .decode
            .map_or_else(|| "-".to_owned(), |d| d.pages_skipped.to_string());
        println!(
            "{id:<42} {path:<12} {ms:>9.3} {:>12} {:>7} {:>7} {pg_dec:>7} {pg_skp:>7} {:>10.3} {:>10.3}",
            t.bytes,
            t.calls,
            t.rounds,
            ms + rounds * 20.0,
            ms + rounds * 50.0
        );
    }
}

fn run_bench(mut criterion: Option<&mut Criterion>, reps: usize) {
    let rows = std::env::var("PAR1_BENCH_ROWS").ok().map_or(262_144, |s| {
        s.parse::<usize>()
            .expect("PAR1_BENCH_ROWS must be a positive row count")
    });
    assert!(rows > 0, "PAR1_BENCH_ROWS must be positive");
    let raw = std::env::var("PAR1_BENCH_CASES").unwrap_or_default();
    let selected: Vec<_> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let paths = std::env::var("PAR1_BENCH_PATHS").unwrap_or_default();
    let paths: Vec<_> = paths
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    for &path in &paths {
        assert!(
            CPU.iter().any(|p| p.label() == path),
            "unknown benchmark path: {path}"
        );
    }
    let cpu_selected = |p: Cpu| paths.is_empty() || paths.contains(&p.label());
    let cpu: Vec<_> = CPU.into_iter().filter(|&p| cpu_selected(p)).collect();
    let remote_only: Vec<_> = REMOTE
        .into_iter()
        .filter(|p| {
            cpu_selected(match p {
                Remote::Par1(..) => Cpu::Par1Push,
                Remote::Pq => Cpu::PqPush,
            })
        })
        .collect();
    let codec = compression();
    let mut samples = Vec::new();
    let mut verified = 0;
    if criterion.is_none() {
        println!(
            "{rows} input rows, compressed fixtures: {codec:?}, best of {reps}; times in ms; par1/pq = pq_push ÷ par1_push"
        );
        cpu_header();
    }
    for (data, page_index, cases) in cases() {
        let cases: Vec<_> = cases
            .into_iter()
            .filter(|case| !case.remote_only || !remote_only.is_empty())
            .filter(|case| selected.is_empty() || selected.iter().any(|s| case.id().contains(s)))
            .collect();
        if cases.is_empty() {
            continue;
        }
        let fixture = build_fixture(data, page_index, rows, codec);
        if criterion.is_none() {
            report_fixture(&fixture, cases[0].name, page_index);
        }
        for case in &cases {
            let plan = Plan::new(case, &fixture.input);
            let id = case.id();
            let remote: &[Remote] = if case.remote_only {
                &remote_only
            } else if case.limit.is_some() && paths.is_empty() {
                &REMOTE
            } else {
                &[]
            };
            let local_verify = if case.remote_only && !paths.is_empty() {
                &[]
            } else {
                cpu.as_slice()
            };
            let stats = verify(&fixture, &plan, &id, local_verify, remote);
            verified += 1;
            if let Some(c) = criterion.as_deref_mut() {
                let mut group = c.benchmark_group(format!("pushdown/{id}"));
                if case.limit.is_none() {
                    group.throughput(Throughput::Elements(rows as u64));
                }
                if !case.remote_only {
                    for &path in &cpu {
                        group.bench_function(path.label(), |b| {
                            b.iter(|| path.run(&fixture, &plan, |_| {}))
                        });
                    }
                }
                for &path in remote {
                    group.bench_function(format!("remote_{}", path.label()), |b| {
                        b.iter(|| path.run(&fixture, &plan, |_| {}))
                    });
                }
                group.finish();
            } else {
                if !case.remote_only {
                    let [post, push, pq_post, pq_push] = CPU.map(|p| {
                        cpu_selected(p).then(|| best(reps, || p.run(&fixture, &plan, |_| {})).0)
                    });
                    let fmt =
                        |v: Option<f64>| v.map_or_else(|| "-".to_owned(), |v| format!("{v:.3}"));
                    let push_post = fmt(push.zip(post).map(|(push, post)| push / post));
                    let par1_pq = fmt(pq_push.zip(push).map(|(pq, par1)| pq / par1));
                    println!(
                        "{id:<42} {:>9} {:>7.2} {:>8.2} {:>10} {:>10} {push_post:>10} {:>10} {:>10} {par1_pq:>10}",
                        stats.rows_out,
                        stats.match_pct,
                        stats.mean_hit_run,
                        fmt(post),
                        fmt(push),
                        fmt(pq_post),
                        fmt(pq_push),
                    );
                }
                for &path in remote {
                    let (ms, (_, telemetry)) = best(reps, || path.run(&fixture, &plan, |_| {}));
                    samples.push((id.clone(), path.label(), ms, telemetry));
                }
            }
        }
    }
    remote_table(samples);
    println!("Verified {verified} cases by row count and exact value hashes");
}

fn main() {
    if let Ok(reps) = std::env::var("PAR1_BEST") {
        let reps = reps
            .parse::<usize>()
            .expect("PAR1_BEST must be a positive repetition count");
        assert!(reps > 0, "PAR1_BEST must be positive");
        run_bench(None, reps);
    } else {
        let mut criterion = Criterion::default().configure_from_args();
        run_bench(Some(&mut criterion), 0);
        criterion.final_summary();
    }
}
