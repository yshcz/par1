//! ClickBench reader benchmark comparing `parquet`'s `ParquetPushDecoder`
//! (`old`) and `par1::arrow::reader::ParquetReader` (`new`) on `hits_1.parquet`
//! (105 columns, 1,000,000 rows).
//!
//! Covers the 22 filter-and-projection query patterns from `arrow-rs`'s
//! `arrow_reader_clickbench` benchmark (`Q1`, `Q10`–`Q14`, `Q19`–`Q24`,
//! `Q27`–`Q28`, `Q30`, `Q36`–`Q42`), plus unfiltered wide (`Q0_wide`) and
//! narrow (`Q0_narrow`) projections. Both readers read from the same
//! in-memory `Bytes` buffer with preloaded metadata, page indexes enabled,
//! 8192-row batches, and binary/string columns mapped to `Utf8View`.
//! `parquet` is driven through `ParquetPushDecoder` so its default predicate
//! cache and same-column filter fusion are active without async runtime
//! overhead.
//!
//! External data is never downloaded during benchmark execution. Fetch it first
//! with `./scripts/fetch-bench-data clickbench`.
//!
//! Environment variables:
//! - `PAR1_CLICKBENCH_FILE`: explicit path to `hits_1.parquet`.
//! - `PAR1_BENCH_DATA_DIR`: root directory holding `clickbench/hits_1.parquet`
//!   (defaults to `${XDG_CACHE_HOME:-$HOME/.cache}/par1/bench-data`).
//! - `PAR1_BENCH_CASES`: comma-separated query names (e.g. `Q1,Q20,Q23`).
//! - `PAR1_BEST=<reps>`: alternating best-of-`reps` timing table instead of Criterion.
//! - `PAR1_BEST_READERS=new|old`: restrict `PAR1_BEST` timing to one reader.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow::compute::kernels::cmp::{eq, neq};
use arrow::compute::{like, nlike, or};
use arrow_array::types::{Int16Type, Int32Type, Int64Type};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array, Decimal128Array,
    FixedSizeBinaryArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, LargeBinaryArray, LargeStringArray, PrimitiveArray, RecordBatch, StringArray,
    StringViewArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_schema::{DataType, Schema};
use bytes::Bytes;
use criterion::{Criterion, Throughput};
use par1::arrow::reader::{
    ColumnPred, ColumnTarget, Filter, OpenOptions, PageIndexPolicy, ParquetReader,
    PreparedMetadata, Projection, ReadOptions, ScalarValue, SchemaOptions,
};
use parquet::DecodeResult;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions, RowFilter,
};
use parquet::arrow::push_decoder::ParquetPushDecoderBuilder;
use parquet::file::metadata::PageIndexPolicy as ParquetPageIndexPolicy;
use parquet::schema::types::SchemaDescriptor;

const BATCH_SIZE: usize = 8192;
const CLICKBENCH_REL_PATH: &str = "clickbench/hits_1.parquet";
const HITS_1_ROWS: usize = 1_000_000;

#[derive(Clone, Copy)]
enum Pred {
    EqI16(&'static str, i16),
    NeqI16(&'static str, i16),
    InI16(&'static str, i16, i16),
    EqI32(&'static str, i32),
    EqI64(&'static str, i64),
    NotEmpty(&'static str),
    Like(&'static str, &'static str),
    NotLike(&'static str, &'static str),
}

impl Pred {
    fn column(self) -> &'static str {
        match self {
            Self::EqI16(c, _)
            | Self::NeqI16(c, _)
            | Self::InI16(c, _, _)
            | Self::EqI32(c, _)
            | Self::EqI64(c, _)
            | Self::NotEmpty(c)
            | Self::Like(c, _)
            | Self::NotLike(c, _) => c,
        }
    }

    fn to_parquet_predicate(self, mask: ProjectionMask) -> Box<dyn ArrowPredicate> {
        match self {
            Self::EqI16(_, v) => {
                let lit = PrimitiveArray::<Int16Type>::new_scalar(v);
                Box::new(ArrowPredicateFn::new(mask, move |b| eq(b.column(0), &lit)))
            }
            Self::NeqI16(_, v) => {
                let lit = PrimitiveArray::<Int16Type>::new_scalar(v);
                Box::new(ArrowPredicateFn::new(mask, move |b| neq(b.column(0), &lit)))
            }
            Self::InI16(_, a, b) => {
                let lit_a = PrimitiveArray::<Int16Type>::new_scalar(a);
                let lit_b = PrimitiveArray::<Int16Type>::new_scalar(b);
                Box::new(ArrowPredicateFn::new(mask, move |batch| {
                    let col = batch.column(0);
                    let m1 = eq(col, &lit_a)?;
                    let m2 = eq(col, &lit_b)?;
                    or(&m1, &m2)
                }))
            }
            Self::EqI32(_, v) => {
                let lit = PrimitiveArray::<Int32Type>::new_scalar(v);
                Box::new(ArrowPredicateFn::new(mask, move |b| eq(b.column(0), &lit)))
            }
            Self::EqI64(_, v) => {
                let lit = PrimitiveArray::<Int64Type>::new_scalar(v);
                Box::new(ArrowPredicateFn::new(mask, move |b| eq(b.column(0), &lit)))
            }
            Self::NotEmpty(_) => {
                let lit = StringViewArray::new_scalar("");
                Box::new(ArrowPredicateFn::new(mask, move |b| neq(b.column(0), &lit)))
            }
            Self::Like(_, pat) => {
                let lit = StringViewArray::new_scalar(pat);
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    like(b.column(0), &lit)
                }))
            }
            Self::NotLike(_, pat) => {
                let lit = StringViewArray::new_scalar(pat);
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    nlike(b.column(0), &lit)
                }))
            }
        }
    }

    fn to_par1_filter(self) -> Filter {
        let target = ColumnTarget::Name(self.column().to_owned());
        match self {
            Self::EqI16(_, v) => Filter::Pred {
                target,
                pred: ColumnPred::Eq(ScalarValue::Int32(i32::from(v))),
                null_allowed: false,
            },
            Self::NeqI16(_, v) => Filter::Pred {
                target,
                pred: ColumnPred::NotEq(ScalarValue::Int32(i32::from(v))),
                null_allowed: false,
            },
            Self::InI16(_, a, b) => Filter::Pred {
                target,
                pred: ColumnPred::In(Arc::from([
                    ScalarValue::Int32(i32::from(a)),
                    ScalarValue::Int32(i32::from(b)),
                ])),
                null_allowed: false,
            },
            Self::EqI32(_, v) => Filter::Pred {
                target,
                pred: ColumnPred::Eq(ScalarValue::Int32(v)),
                null_allowed: false,
            },
            Self::EqI64(_, v) => Filter::Pred {
                target,
                pred: ColumnPred::Eq(ScalarValue::Int64(v)),
                null_allowed: false,
            },
            Self::NotEmpty(_) => Filter::Pred {
                target,
                pred: ColumnPred::NotEq(ScalarValue::Bytes(Bytes::new())),
                null_allowed: false,
            },
            Self::Like(_, pat) => Filter::Pred {
                target,
                pred: ColumnPred::Like {
                    pattern: Bytes::from_static(pat.as_bytes()),
                    escape: Some(b'\\'),
                    negated: false,
                },
                null_allowed: false,
            },
            Self::NotLike(_, pat) => Filter::Pred {
                target,
                pred: ColumnPred::Like {
                    pattern: Bytes::from_static(pat.as_bytes()),
                    escape: Some(b'\\'),
                    negated: true,
                },
                null_allowed: false,
            },
        }
    }
}

struct Query {
    name: &'static str,
    projection: &'static [&'static str],
    predicates: &'static [Pred],
    expected_rows: usize,
}

fn queries() -> &'static [Query] {
    &[
        Query {
            name: "Q0_wide",
            projection: &["*"],
            predicates: &[],
            expected_rows: HITS_1_ROWS,
        },
        Query {
            name: "Q0_narrow",
            projection: &["WatchID", "EventTime", "UserID", "URL"],
            predicates: &[],
            expected_rows: HITS_1_ROWS,
        },
        // ClickBench filter+projection patterns matching arrow-rs arrow_reader_clickbench.
        Query {
            name: "Q1",
            projection: &["AdvEngineID"],
            predicates: &[Pred::NeqI16("AdvEngineID", 0)],
            expected_rows: 3_312,
        },
        Query {
            name: "Q10",
            projection: &["MobilePhoneModel", "UserID"],
            predicates: &[Pred::NotEmpty("MobilePhoneModel")],
            expected_rows: 34_276,
        },
        Query {
            name: "Q11",
            projection: &["MobilePhone", "MobilePhoneModel", "UserID"],
            predicates: &[Pred::NotEmpty("MobilePhoneModel")],
            expected_rows: 34_276,
        },
        Query {
            name: "Q12",
            projection: &["SearchPhrase"],
            predicates: &[Pred::NotEmpty("SearchPhrase")],
            expected_rows: 131_559,
        },
        Query {
            name: "Q13",
            projection: &["SearchPhrase", "UserID"],
            predicates: &[Pred::NotEmpty("SearchPhrase")],
            expected_rows: 131_559,
        },
        Query {
            name: "Q14",
            projection: &["SearchEngineID", "SearchPhrase"],
            predicates: &[Pred::NotEmpty("SearchPhrase")],
            expected_rows: 131_559,
        },
        Query {
            name: "Q19",
            projection: &["UserID"],
            predicates: &[Pred::EqI64("UserID", 3_233_473_875_476_175_636)],
            expected_rows: 4,
        },
        Query {
            name: "Q20",
            projection: &["URL"],
            predicates: &[Pred::Like("URL", "%google%")],
            expected_rows: 137,
        },
        Query {
            name: "Q21",
            projection: &["SearchPhrase", "URL"],
            predicates: &[
                Pred::Like("URL", "%google%"),
                Pred::NotEmpty("SearchPhrase"),
            ],
            expected_rows: 16,
        },
        Query {
            name: "Q22",
            projection: &["SearchPhrase", "URL", "Title", "UserID"],
            predicates: &[
                Pred::Like("Title", "%Google%"),
                Pred::NotLike("URL", "%google%"),
                Pred::NotEmpty("SearchPhrase"),
            ],
            expected_rows: 46,
        },
        Query {
            name: "Q23",
            projection: &["*"],
            predicates: &[Pred::Like("URL", "%google%")],
            expected_rows: 137,
        },
        Query {
            name: "Q24",
            projection: &["SearchPhrase", "EventTime"],
            predicates: &[Pred::NotEmpty("SearchPhrase")],
            expected_rows: 131_559,
        },
        Query {
            name: "Q27",
            projection: &["CounterID", "URL"],
            predicates: &[Pred::NotEmpty("URL")],
            expected_rows: 999_978,
        },
        Query {
            name: "Q28",
            projection: &["Referer"],
            predicates: &[Pred::NotEmpty("Referer")],
            expected_rows: 925_813,
        },
        Query {
            name: "Q30",
            projection: &["SearchEngineID", "ClientIP", "IsRefresh", "ResolutionWidth"],
            predicates: &[Pred::NotEmpty("SearchPhrase")],
            expected_rows: 131_559,
        },
        Query {
            name: "Q36",
            projection: &["URL"],
            predicates: &[
                Pred::EqI32("CounterID", 62),
                Pred::EqI16("DontCountHits", 0),
                Pred::EqI16("IsRefresh", 0),
                Pred::NotEmpty("URL"),
            ],
            expected_rows: 181_198,
        },
        Query {
            name: "Q37",
            projection: &["Title"],
            predicates: &[
                Pred::EqI32("CounterID", 62),
                Pred::EqI16("DontCountHits", 0),
                Pred::EqI16("IsRefresh", 0),
                Pred::NotEmpty("Title"),
            ],
            expected_rows: 178_323,
        },
        // Matches arrow-rs arrow_reader_clickbench (IsDownload <> 0 -> 419 rows).
        Query {
            name: "Q38",
            projection: &["URL"],
            predicates: &[
                Pred::EqI32("CounterID", 62),
                Pred::EqI16("IsRefresh", 0),
                Pred::NeqI16("IsLink", 0),
                Pred::NeqI16("IsDownload", 0),
            ],
            expected_rows: 419,
        },
        Query {
            name: "Q39",
            projection: &[
                "TraficSourceID",
                "SearchEngineID",
                "AdvEngineID",
                "Referer",
                "URL",
            ],
            predicates: &[Pred::EqI32("CounterID", 62), Pred::EqI16("IsRefresh", 0)],
            expected_rows: 194_225,
        },
        Query {
            name: "Q40",
            projection: &["URLHash", "EventDate"],
            predicates: &[
                Pred::EqI32("CounterID", 62),
                Pred::EqI16("IsRefresh", 0),
                Pred::InI16("TraficSourceID", -1, 6),
                Pred::EqI64("RefererHash", 3_594_120_000_172_545_465),
            ],
            expected_rows: 24_793,
        },
        Query {
            name: "Q41",
            projection: &["WindowClientWidth", "WindowClientHeight"],
            predicates: &[
                Pred::EqI32("CounterID", 62),
                Pred::EqI16("IsRefresh", 0),
                Pred::EqI16("DontCountHits", 0),
                Pred::EqI64("URLHash", 2_868_770_270_353_813_622),
            ],
            expected_rows: 29_201,
        },
        Query {
            name: "Q42",
            projection: &["EventTime"],
            predicates: &[
                Pred::EqI32("CounterID", 62),
                Pred::EqI16("IsRefresh", 0),
                Pred::EqI16("DontCountHits", 0),
            ],
            expected_rows: 181_200,
        },
    ]
}

fn resolve_hits_1_path() -> (PathBuf, bool) {
    if let Ok(explicit) = std::env::var("PAR1_CLICKBENCH_FILE")
        && !explicit.is_empty()
    {
        let p = PathBuf::from(&explicit);
        assert!(
            p.is_file(),
            "PAR1_CLICKBENCH_FILE does not exist: {}",
            p.display()
        );
        return (p, true);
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
    (p, false)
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

fn load_parquet_metadata(bytes: &Bytes) -> ArrowReaderMetadata {
    let options =
        ArrowReaderOptions::new().with_page_index_policy(ParquetPageIndexPolicy::Optional);
    let orig =
        ArrowReaderMetadata::load(bytes, options.clone()).expect("parquet metadata loading failed");

    let new_fields: Vec<_> = orig
        .schema()
        .fields()
        .iter()
        .map(|f| {
            if matches!(
                f.data_type(),
                DataType::Utf8 | DataType::Binary | DataType::BinaryView
            ) {
                Arc::new(f.as_ref().clone().with_data_type(DataType::Utf8View))
            } else {
                Arc::clone(f)
            }
        })
        .collect();

    let new_schema = Arc::new(Schema::new(new_fields));
    ArrowReaderMetadata::try_new(Arc::clone(orig.metadata()), options.with_schema(new_schema))
        .expect("parquet metadata schema remap failed")
}

fn load_par1_metadata(bytes: &Bytes) -> PreparedMetadata {
    let schema = SchemaOptions::new()
        .with_force_view_types(true)
        .with_binary_as_string(true);
    let options = OpenOptions::new()
        .with_page_index(PageIndexPolicy::Optional)
        .with_schema(schema);
    ParquetReader::open_metadata(bytes, options).expect("par1 metadata loading failed")
}

fn column_index(schema: &SchemaDescriptor, name: &str) -> usize {
    schema
        .root_schema()
        .get_fields()
        .iter()
        .enumerate()
        .take(schema.num_columns())
        .find_map(|(i, f)| (f.name() == name).then_some(i))
        .unwrap_or_else(|| panic!("column not found in schema: {name}"))
}

struct Fixture {
    bytes: Bytes,
    pq_meta: ArrowReaderMetadata,
    par1_meta: PreparedMetadata,
    custom_file: bool,
}

impl Fixture {
    fn load() -> Self {
        let (path, custom_file) = resolve_hits_1_path();
        let bytes = load_file_bytes(&path);
        let pq_meta = load_parquet_metadata(&bytes);
        let par1_meta = load_par1_metadata(&bytes);

        let pq_fields = pq_meta.schema().fields();
        let par1_fields = par1_meta.arrow_schema().fields();
        assert_eq!(
            pq_fields.len(),
            par1_fields.len(),
            "schema column count mismatch: parquet={} par1={}",
            pq_fields.len(),
            par1_fields.len()
        );
        for (a, b) in pq_fields.iter().zip(par1_fields.iter()) {
            assert_eq!(
                (a.name(), a.data_type()),
                (b.name(), b.data_type()),
                "schema mismatch on column {}",
                a.name()
            );
        }

        Self {
            bytes,
            pq_meta,
            par1_meta,
            custom_file,
        }
    }
}

struct PreparedQuery<'a> {
    query: &'a Query,
    pq_projection: ProjectionMask,
    pq_pred_masks: Vec<(Pred, ProjectionMask)>,
    par1_projection: Projection,
    par1_filters: Vec<Filter>,
}

impl<'a> PreparedQuery<'a> {
    fn new(query: &'a Query, fixture: &Fixture) -> Self {
        let pq_schema = fixture.pq_meta.metadata().file_metadata().schema_descr();
        let pq_projection = if query.projection == ["*"] {
            ProjectionMask::all()
        } else {
            let indices: Vec<usize> = query
                .projection
                .iter()
                .map(|name| column_index(pq_schema, name))
                .collect();
            ProjectionMask::leaves(pq_schema, indices)
        };
        let pq_pred_masks: Vec<(Pred, ProjectionMask)> = query
            .predicates
            .iter()
            .map(|&p| {
                let idx = column_index(pq_schema, p.column());
                (p, ProjectionMask::leaves(pq_schema, [idx]))
            })
            .collect();

        let par1_projection = if query.projection == ["*"] {
            Projection::All
        } else {
            Projection::Names(
                query
                    .projection
                    .iter()
                    .map(|&name| name.to_owned())
                    .collect(),
            )
        };

        let par1_filters = query
            .predicates
            .iter()
            .map(|p| p.to_par1_filter())
            .collect();

        Self {
            query,
            pq_projection,
            pq_pred_masks,
            par1_projection,
            par1_filters,
        }
    }

    fn run_old(&self, fixture: &Fixture, mut visit: impl FnMut(&RecordBatch)) -> usize {
        let mut builder = ParquetPushDecoderBuilder::new_with_metadata(fixture.pq_meta.clone())
            .with_batch_size(BATCH_SIZE)
            .with_projection(self.pq_projection.clone());

        if !self.pq_pred_masks.is_empty() {
            let preds: Vec<_> = self
                .pq_pred_masks
                .iter()
                .map(|(p, mask)| p.to_parquet_predicate(mask.clone()))
                .collect();
            builder = builder.with_row_filter(RowFilter::new(preds));
        }

        let mut decoder = builder.build().unwrap();
        let mut rows = 0;
        loop {
            match decoder.try_decode().unwrap() {
                DecodeResult::Data(batch) => {
                    let batch = black_box(batch);
                    visit(&batch);
                    rows += batch.num_rows();
                }
                DecodeResult::NeedsData(ranges) => {
                    let buffers: Vec<Bytes> = ranges
                        .iter()
                        .map(|r| {
                            let start = usize::try_from(r.start).unwrap();
                            let end = usize::try_from(r.end).unwrap();
                            fixture.bytes.slice(start..end)
                        })
                        .collect();
                    decoder.push_ranges(ranges, buffers).unwrap();
                }
                DecodeResult::Finished => break,
            }
        }
        rows
    }

    fn run_new(&self, fixture: &Fixture, mut visit: impl FnMut(&RecordBatch)) -> usize {
        let mut options = ReadOptions::new()
            .with_batch_size(BATCH_SIZE)
            .with_projection(self.par1_projection.clone());
        for filter in &self.par1_filters {
            options = options.with_filter(filter.clone());
        }
        let reader =
            ParquetReader::from_metadata(fixture.bytes.clone(), fixture.par1_meta.clone(), options)
                .unwrap();
        let mut rows = 0;
        for batch in reader {
            let batch = black_box(batch.unwrap());
            visit(&batch);
            rows += batch.num_rows();
        }
        rows
    }

    fn verify(&self, fixture: &Fixture) -> usize {
        let (old_rows, old_cols, old_hashes) = checksum(|visit| self.run_old(fixture, visit));
        let (new_rows, new_cols, new_hashes) = checksum(|visit| self.run_new(fixture, visit));
        assert_eq!(
            old_rows, new_rows,
            "{}: row count mismatch (old={old_rows}, new={new_rows})",
            self.query.name
        );
        if !fixture.custom_file {
            assert_eq!(
                new_rows, self.query.expected_rows,
                "{}: unexpected row count (got={new_rows}, expected={})",
                self.query.name, self.query.expected_rows
            );
        }
        assert_eq!(
            old_cols, new_cols,
            "{}: output schema mismatch (old={old_cols:?}, new={new_cols:?})",
            self.query.name
        );
        for (idx, ((name, _), (&old_h, &new_h))) in old_cols
            .iter()
            .zip(old_hashes.iter().zip(new_hashes.iter()))
            .enumerate()
        {
            assert_eq!(
                old_h, new_h,
                "{}: column {idx} ({name}) value hash mismatch between parquet and par1",
                self.query.name
            );
        }
        new_rows
    }
}

/// Streams a reader's batches and hashes each column in row order across batch
/// boundaries. Returns `(row_count, column_(name, type)_pairs, column_hashes)`.
fn checksum(
    read: impl FnOnce(&mut dyn FnMut(&RecordBatch)) -> usize,
) -> (usize, Vec<(String, DataType)>, Vec<u64>) {
    let mut cols: Option<Vec<(String, DataType)>> = None;
    let mut hashes: Vec<DefaultHasher> = Vec::new();
    let rows = read(&mut |batch| {
        let batch_cols: Vec<(String, DataType)> = batch
            .schema()
            .fields()
            .iter()
            .map(|f| (f.name().clone(), f.data_type().clone()))
            .collect();
        match &cols {
            Some(expected) => assert_eq!(&batch_cols, expected, "batch schema changed mid-stream"),
            None => {
                hashes = vec![DefaultHasher::new(); batch_cols.len()];
                cols = Some(batch_cols);
            }
        }
        for (column, hasher) in batch.columns().iter().zip(&mut hashes) {
            hash_column(column.as_ref(), hasher);
        }
    });
    (
        rows,
        cols.unwrap_or_default(),
        hashes.iter().map(Hasher::finish).collect(),
    )
}

fn hash_column(column: &dyn Array, hasher: &mut DefaultHasher) {
    let any = column.as_any();
    macro_rules! hash_iter {
        ($($ty:ty),+ $(,)?) => {
            $(
                if let Some(arr) = any.downcast_ref::<$ty>() {
                    arr.iter().for_each(|v| v.hash(hasher));
                    return;
                }
            )+
        };
    }
    hash_iter!(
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
        arr.iter().for_each(|v| v.map(f32::to_bits).hash(hasher));
        return;
    }
    if let Some(arr) = any.downcast_ref::<Float64Array>() {
        arr.iter().for_each(|v| v.map(f64::to_bits).hash(hasher));
        return;
    }
    panic!(
        "unsupported column type for checksum: {:?}",
        column.data_type()
    );
}

fn selected_queries() -> Vec<&'static Query> {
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
        "PAR1_BENCH_CASES={raw:?} matched no ClickBench queries"
    );
    picked
}

fn run_best(fixture: &Fixture, reps: usize) {
    let readers = std::env::var("PAR1_BEST_READERS").unwrap_or_default();
    let old_wanted = readers.is_empty() || readers.contains("old");
    let new_wanted = readers.is_empty() || readers.contains("new");
    assert!(
        old_wanted || new_wanted,
        "PAR1_BEST_READERS={readers:?} selected neither old nor new"
    );

    println!(
        "clickbench hits_1.parquet ({} bytes, {} cols, best of {reps}, Bytes vs Bytes)",
        fixture.bytes.len(),
        fixture.par1_meta.arrow_schema().fields().len()
    );

    let mut log_ratio_sum = 0.0_f64;
    let mut ratio_count = 0_usize;
    let mut verified = 0_usize;

    for query in selected_queries() {
        let prepared = PreparedQuery::new(query, fixture);
        let rows = if old_wanted && new_wanted {
            verified += 1;
            prepared.verify(fixture)
        } else if new_wanted {
            let n = prepared.run_new(fixture, |_| {});
            if !fixture.custom_file {
                assert_eq!(
                    n, query.expected_rows,
                    "{}: unexpected row count (got={n}, expected={})",
                    query.name, query.expected_rows
                );
            }
            n
        } else {
            let n = prepared.run_old(fixture, |_| {});
            if !fixture.custom_file {
                assert_eq!(
                    n, query.expected_rows,
                    "{}: unexpected row count (got={n}, expected={})",
                    query.name, query.expected_rows
                );
            }
            n
        };

        let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);
        for _ in 0..reps {
            if old_wanted {
                let start = Instant::now();
                let n = prepared.run_old(fixture, |_| {});
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(n, rows);
                t_old = t_old.min(elapsed);
            }
            if new_wanted {
                let start = Instant::now();
                let n = prepared.run_new(fixture, |_| {});
                let elapsed = start.elapsed().as_secs_f64();
                assert_eq!(n, rows);
                t_new = t_new.min(elapsed);
            }
        }

        let ms = |t: f64| if t == f64::MAX { f64::NAN } else { t * 1e3 };
        let ratio = if old_wanted && new_wanted {
            let r = t_old / t_new;
            log_ratio_sum += r.ln();
            ratio_count += 1;
            r
        } else {
            f64::NAN
        };
        println!(
            "best {:<12} rows {:>8} old {:8.2} new {:8.2} old/new {:5.2}",
            query.name,
            rows,
            ms(t_old),
            ms(t_new),
            ratio
        );
    }

    if ratio_count > 0 {
        let geomean = (log_ratio_sum / ratio_count as f64).exp();
        println!("geomean ({ratio_count} queries) old/new {geomean:.2}x");
    }
    println!("verified {verified} queries by schema, row count, and per-column value hashes");
}

fn run_criterion(fixture: &Fixture) {
    let mut c = Criterion::default().configure_from_args();
    for query in selected_queries() {
        let prepared = PreparedQuery::new(query, fixture);
        let rows = prepared.verify(fixture);
        let mut group = c.benchmark_group(format!("clickbench/{}", query.name));
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("old", |b| b.iter(|| prepared.run_old(fixture, |_| {})));
        group.bench_function("new", |b| b.iter(|| prepared.run_new(fixture, |_| {})));
        group.finish();
    }
    c.final_summary();
}

fn main() {
    let fixture = Fixture::load();
    if let Ok(raw) = std::env::var("PAR1_BEST") {
        let reps: usize = raw
            .parse()
            .expect("PAR1_BEST must be a positive repetition count");
        assert!(reps > 0, "PAR1_BEST must be positive");
        run_best(&fixture, reps);
    } else {
        run_criterion(&fixture);
    }
}
