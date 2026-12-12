//! Shared harness for external Parquet dataset benchmarks comparing `parquet`'s
//! `ParquetPushDecoder` (`old`) against `par1_arrow::reader::ParquetReader`
//! (`new`) over identical in-memory `Bytes`.
//!
//! Both readers use `batch_size = 8192`, `PageIndexPolicy::Optional`, and
//! `Utf8View` / `BinaryView` string remapping. `par1` sets
//! `PruningOptions::DECODE_ONLY` so both readers visit identical row groups and
//! chunks. Every query checks schema parity, exact row count, and row-order
//! per-column value hashes before timing.
//!
//! Environment variables:
//! - `PAR1_BENCH_DATA_DIR`: cache root (default `${XDG_CACHE_HOME:-$HOME/.cache}/par1/bench-data`).
//! - `PAR1_<DATASET>_FILE`: explicit path overriding the cached file.
//! - `PAR1_BENCH_SUITES`: comma-separated suite names (e.g. `nyctaxi_v2`).
//! - `PAR1_BENCH_CASES`: comma-separated query name substrings.
//! - `PAR1_BEST=<reps>`: alternating best-of-`reps` table instead of Criterion.
//! - `PAR1_BEST_READERS=new|old`: restrict `PAR1_BEST` timing to one reader.

use std::collections::HashSet;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow::compute::kernels::cmp::{eq, gt, gt_eq, lt, lt_eq};
use arrow::compute::{and, or};
use arrow_array::types::{Float64Type, Int16Type, Int32Type, Int64Type, TimestampMicrosecondType};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, Date32Array, Date64Array, Decimal128Array,
    FixedSizeBinaryArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, LargeBinaryArray, LargeStringArray, PrimitiveArray, RecordBatch, RecordBatchReader,
    StringArray, StringViewArray, TimestampMicrosecondArray, TimestampMillisecondArray,
    TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array,
};
use arrow_schema::{DataType, Schema};
use bytes::Bytes;
use criterion::{Criterion, Throughput};
use par1_arrow::reader::{
    ColumnPred, ColumnTarget, Filter, OpenOptions, PageIndexPolicy, ParquetReader,
    PreparedMetadata, Projection, PruningOptions, ReadOptions, ScalarValue, SchemaOptions,
};
use parquet::DecodeResult;
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions,
    ParquetRecordBatchReaderBuilder, RowFilter,
};
use parquet::arrow::push_decoder::ParquetPushDecoderBuilder;
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::{Encoding, PageType};
use parquet::file::metadata::{PageIndexPolicy as ParquetPageIndexPolicy, ParquetMetaData};
use parquet::file::properties::WriterProperties;
use parquet::schema::types::SchemaDescriptor;

const BATCH_SIZE: usize = 8_192;
const REPACK_BATCH_SIZE: usize = 65_536;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    Original,
    V2,
}

#[derive(Clone, Copy)]
#[expect(dead_code, reason = "shared across dataset benchmark binaries")]
pub enum Pred {
    GtI16(&'static str, i16),
    GeI16(&'static str, i16),
    BetweenIncI16(&'static str, i16, i16),
    InI16(&'static str, &'static [i16]),
    EqI32(&'static str, i32),
    EqI64(&'static str, i64),
    GeI64(&'static str, i64),
    InI64(&'static str, &'static [i64]),
    GtF64(&'static str, f64),
    RangeTsMicros(&'static str, i64, i64),
    EqStr(&'static str, &'static str),
}

impl Pred {
    const fn column(self) -> &'static str {
        match self {
            Self::GtI16(c, _)
            | Self::GeI16(c, _)
            | Self::BetweenIncI16(c, _, _)
            | Self::InI16(c, _)
            | Self::EqI32(c, _)
            | Self::EqI64(c, _)
            | Self::GeI64(c, _)
            | Self::InI64(c, _)
            | Self::GtF64(c, _)
            | Self::RangeTsMicros(c, _, _)
            | Self::EqStr(c, _) => c,
        }
    }

    fn to_parquet(self, mask: ProjectionMask) -> Box<dyn ArrowPredicate> {
        macro_rules! cmp_pred {
            ($ty:ty, $val:expr, $op:ident) => {{
                let lit = PrimitiveArray::<$ty>::new_scalar($val);
                Box::new(ArrowPredicateFn::new(mask, move |b| $op(b.column(0), &lit)))
            }};
        }
        macro_rules! in_pred {
            ($ty:ty, $vals:expr) => {{
                let scalars: Vec<_> = $vals
                    .iter()
                    .map(|&v| PrimitiveArray::<$ty>::new_scalar(v))
                    .collect();
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    let col = b.column(0);
                    let mut acc = eq(col, &scalars[0])?;
                    for scalar in &scalars[1..] {
                        acc = or(&acc, &eq(col, scalar)?)?;
                    }
                    Ok(acc)
                }))
            }};
        }
        match self {
            Self::GtI16(_, v) => cmp_pred!(Int16Type, v, gt),
            Self::GeI16(_, v) => cmp_pred!(Int16Type, v, gt_eq),
            Self::BetweenIncI16(_, lo, hi) => {
                let lo = PrimitiveArray::<Int16Type>::new_scalar(lo);
                let hi = PrimitiveArray::<Int16Type>::new_scalar(hi);
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    let col = b.column(0);
                    and(&gt_eq(col, &lo)?, &lt_eq(col, &hi)?)
                }))
            }
            Self::InI16(_, vals) => in_pred!(Int16Type, vals),
            Self::EqI32(_, v) => cmp_pred!(Int32Type, v, eq),
            Self::EqI64(_, v) => cmp_pred!(Int64Type, v, eq),
            Self::GeI64(_, v) => cmp_pred!(Int64Type, v, gt_eq),
            Self::InI64(_, vals) => in_pred!(Int64Type, vals),
            Self::GtF64(_, v) => cmp_pred!(Float64Type, v, gt),
            Self::RangeTsMicros(_, lo, hi) => {
                let lo = PrimitiveArray::<TimestampMicrosecondType>::new_scalar(lo);
                let hi = PrimitiveArray::<TimestampMicrosecondType>::new_scalar(hi);
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    let col = b.column(0);
                    and(&gt_eq(col, &lo)?, &lt(col, &hi)?)
                }))
            }
            Self::EqStr(_, s) => {
                let lit = StringViewArray::new_scalar(s);
                Box::new(ArrowPredicateFn::new(mask, move |b| eq(b.column(0), &lit)))
            }
        }
    }

    fn to_par1(self) -> Filter {
        let range = |lo, hi| ColumnPred::Range {
            lower: lo,
            upper: hi,
        };
        let pred = match self {
            Self::GtI16(_, v) => range(Some((ScalarValue::Int32(i32::from(v)), false)), None),
            Self::GeI16(_, v) => range(Some((ScalarValue::Int32(i32::from(v)), true)), None),
            Self::BetweenIncI16(_, lo, hi) => range(
                Some((ScalarValue::Int32(i32::from(lo)), true)),
                Some((ScalarValue::Int32(i32::from(hi)), true)),
            ),
            Self::InI16(_, vals) => ColumnPred::In(
                vals.iter()
                    .map(|&v| ScalarValue::Int32(i32::from(v)))
                    .collect(),
            ),
            Self::EqI32(_, v) => ColumnPred::Eq(ScalarValue::Int32(v)),
            Self::EqI64(_, v) => ColumnPred::Eq(ScalarValue::Int64(v)),
            Self::GeI64(_, v) => range(Some((ScalarValue::Int64(v), true)), None),
            Self::InI64(_, vals) => {
                ColumnPred::In(vals.iter().map(|&v| ScalarValue::Int64(v)).collect())
            }
            Self::GtF64(_, v) => range(Some((ScalarValue::Float64(v), false)), None),
            Self::RangeTsMicros(_, lo, hi) => range(
                Some((ScalarValue::Int64(lo), true)),
                Some((ScalarValue::Int64(hi), false)),
            ),
            Self::EqStr(_, s) => {
                ColumnPred::Eq(ScalarValue::Bytes(Bytes::from_static(s.as_bytes())))
            }
        };
        Filter::Pred {
            target: ColumnTarget::Name(self.column().to_owned()),
            pred,
            null_allowed: false,
        }
    }
}

#[derive(Clone, Copy)]
pub struct Query {
    pub variant: Variant,
    pub name: &'static str,
    pub projection: &'static [&'static str],
    pub predicates: &'static [Pred],
    pub expected_rows: usize,
}

pub struct DatasetBench {
    pub dataset: &'static str,
    pub v2_suite: &'static str,
    pub env_var: &'static str,
    pub rel_path: &'static str,
    pub repack_v2: fn(&Bytes) -> Bytes,
    pub queries: &'static [Query],
}

impl DatasetBench {
    const fn suite_name(&self, variant: Variant) -> &'static str {
        match variant {
            Variant::Original => self.dataset,
            Variant::V2 => self.v2_suite,
        }
    }
}

/// Repacks `source` in memory using `parquet`'s `ArrowWriter` so both readers
/// consume neutral writer output, then checks every row group's encoding stats.
pub fn repack_with_arrow_writer(
    source: &Bytes,
    props: WriterProperties,
    expected_encodings: &[(&str, Encoding)],
) -> Bytes {
    let reader = ParquetRecordBatchReaderBuilder::try_new(source.clone())
        .expect("open source for repack")
        .with_batch_size(REPACK_BATCH_SIZE)
        .build()
        .expect("build repack reader");
    let schema = reader.schema();
    let mut out = Vec::with_capacity(source.len());
    let mut writer =
        ArrowWriter::try_new(&mut out, schema, Some(props)).expect("create repack writer");
    for batch in reader {
        writer
            .write(&batch.expect("decode source batch"))
            .expect("write repacked batch");
    }
    let meta = writer.close().expect("close repack writer");
    verify_all_rg_encodings(&meta, expected_encodings);
    Bytes::from(out)
}

fn verify_all_rg_encodings(meta: &ParquetMetaData, expected: &[(&str, Encoding)]) {
    let descr = meta.file_metadata().schema_descr();
    for &(name, want) in expected {
        let idx = (0..descr.num_columns())
            .find(|&i| descr.column(i).path().parts() == [name])
            .unwrap_or_else(|| panic!("repack column not found: {name}"));
        for (rg_idx, rg) in meta.row_groups().iter().enumerate() {
            let stats = rg
                .column(idx)
                .page_encoding_stats()
                .expect("page_encoding_stats present");
            let found = stats
                .iter()
                .any(|s| s.page_type != PageType::DICTIONARY_PAGE && s.encoding == want);
            assert!(
                found,
                "column {name} in row group {rg_idx} missing expected data encoding {want:?} (got {stats:?})"
            );
        }
    }
}

struct Fixture {
    bytes: Bytes,
    pq_meta: ArrowReaderMetadata,
    par1_meta: PreparedMetadata,
    custom_file: bool,
}

impl Fixture {
    fn from_bytes(bytes: Bytes, custom_file: bool) -> Self {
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
                (a.name(), a.data_type(), a.is_nullable()),
                (b.name(), b.data_type(), b.is_nullable()),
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

struct Fixtures<'a> {
    spec: &'a DatasetBench,
    original: Option<Fixture>,
    v2: Option<Fixture>,
}

impl<'a> Fixtures<'a> {
    const fn new(spec: &'a DatasetBench) -> Self {
        Self {
            spec,
            original: None,
            v2: None,
        }
    }

    fn get(&mut self, variant: Variant) -> &Fixture {
        if self.original.is_none() {
            let (path, custom) =
                resolve_dataset_path(self.spec.env_var, self.spec.rel_path, self.spec.dataset);
            let bytes = load_file_bytes(&path, self.spec.dataset);
            self.original = Some(Fixture::from_bytes(bytes, custom));
        }
        match variant {
            Variant::Original => self.original.as_ref().unwrap(),
            Variant::V2 => {
                if self.v2.is_none() {
                    let orig = self.original.as_ref().unwrap();
                    let bytes = (self.spec.repack_v2)(&orig.bytes);
                    self.v2 = Some(Fixture::from_bytes(bytes, orig.custom_file));
                }
                self.v2.as_ref().unwrap()
            }
        }
    }
}

fn bench_data_root() -> PathBuf {
    if let Ok(dir) = std::env::var("PAR1_BENCH_DATA_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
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
        .expect("cannot locate bench-data dir: set PAR1_BENCH_DATA_DIR, XDG_CACHE_HOME, or HOME")
}

fn resolve_dataset_path(env_var: &str, rel_path: &str, dataset: &str) -> (PathBuf, bool) {
    if let Ok(explicit) = std::env::var(env_var)
        && !explicit.is_empty()
    {
        let p = PathBuf::from(&explicit);
        assert!(p.is_file(), "{env_var} does not exist: {}", p.display());
        return (p, true);
    }
    let p = bench_data_root().join(rel_path);
    assert!(
        p.is_file(),
        "{dataset} dataset not found at {}\nfetch it with: ./scripts/fetch-bench-data {dataset}",
        p.display()
    );
    (p, false)
}

fn load_file_bytes(path: &Path, dataset: &str) -> Bytes {
    let raw =
        std::fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    // Check trailing `PAR1` magic only: the Deephaven `airquality` snapshot
    // omits the leading 4-byte header (`data_page_offset == 0`) while keeping
    // a valid Parquet footer.
    assert!(
        raw.len() >= 12 && &raw[raw.len() - 4..] == b"PAR1",
        "invalid Parquet file at {} (missing trailing PAR1 magic); re-fetch with: ./scripts/fetch-bench-data {dataset}",
        path.display()
    );
    Bytes::from(raw)
}

fn load_parquet_metadata(bytes: &Bytes) -> ArrowReaderMetadata {
    let options =
        ArrowReaderOptions::new().with_page_index_policy(ParquetPageIndexPolicy::Optional);
    let orig = ArrowReaderMetadata::load(bytes, options.clone()).expect("parquet metadata load");
    let has_varlen = orig.schema().fields().iter().any(|f| {
        matches!(
            f.data_type(),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Binary | DataType::LargeBinary
        )
    });
    if !has_varlen {
        return orig;
    }
    let fields: Vec<_> = orig
        .schema()
        .fields()
        .iter()
        .map(|f| match f.data_type() {
            DataType::Utf8 | DataType::LargeUtf8 => {
                Arc::new(f.as_ref().clone().with_data_type(DataType::Utf8View))
            }
            DataType::Binary | DataType::LargeBinary => {
                Arc::new(f.as_ref().clone().with_data_type(DataType::BinaryView))
            }
            _ => Arc::clone(f),
        })
        .collect();
    let schema = Arc::new(Schema::new_with_metadata(
        fields,
        orig.schema().metadata().clone(),
    ));
    ArrowReaderMetadata::try_new(Arc::clone(orig.metadata()), options.with_schema(schema))
        .expect("parquet metadata schema remap")
}

fn load_par1_metadata(bytes: &Bytes) -> PreparedMetadata {
    let options = OpenOptions::new()
        .with_page_index(PageIndexPolicy::Optional)
        .with_schema(SchemaOptions::new().with_force_view_types(true));
    ParquetReader::open_metadata(bytes, options).expect("par1 metadata load")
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

// ---------------------------------------------------------------------------
// Core execution & verification (old: ParquetPushDecoder vs new: ParquetReader)
// ---------------------------------------------------------------------------

struct PreparedQuery<'a> {
    query: &'a Query,
    pq_projection: ProjectionMask,
    pq_preds: Vec<(Pred, ProjectionMask)>,
    par1_projection: Projection,
    par1_filters: Vec<Filter>,
}

impl<'a> PreparedQuery<'a> {
    fn new(query: &'a Query, fixture: &Fixture) -> Self {
        let pq_schema = fixture.pq_meta.metadata().file_metadata().schema_descr();
        let pq_projection = if query.projection == ["*"] {
            ProjectionMask::all()
        } else {
            let idxs = query
                .projection
                .iter()
                .map(|name| column_index(pq_schema, name));
            ProjectionMask::leaves(pq_schema, idxs)
        };
        let pq_preds = query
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
            Projection::Names(query.projection.iter().map(|&n| n.to_owned()).collect())
        };
        let par1_filters = query.predicates.iter().map(|p| p.to_par1()).collect();
        Self {
            query,
            pq_projection,
            pq_preds,
            par1_projection,
            par1_filters,
        }
    }

    fn run_old(&self, fixture: &Fixture, mut visit: impl FnMut(&RecordBatch)) -> usize {
        let mut builder = ParquetPushDecoderBuilder::new_with_metadata(fixture.pq_meta.clone())
            .with_batch_size(BATCH_SIZE)
            .with_projection(self.pq_projection.clone());
        if !self.pq_preds.is_empty() {
            let preds = self
                .pq_preds
                .iter()
                .map(|(p, mask)| p.to_parquet(mask.clone()))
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
                    let buffers = ranges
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
            .with_projection(self.par1_projection.clone())
            .with_pruning(PruningOptions::DECODE_ONLY);
        for filter in &self.par1_filters {
            options = options.with_filter(filter.clone());
        }
        let mut reader =
            ParquetReader::from_metadata(fixture.bytes.clone(), fixture.par1_meta.clone(), options)
                .unwrap();
        let mut rows = 0;
        for batch in &mut reader {
            let batch = black_box(batch.unwrap());
            visit(&batch);
            rows += batch.num_rows();
        }
        rows
    }

    fn verify(&self, fixture: &Fixture) -> usize {
        let (old_rows, old_cols, old_hashes) = checksum(|v| self.run_old(fixture, v));
        let (new_rows, new_cols, new_hashes) = checksum(|v| self.run_new(fixture, v));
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
        if new_rows > 0 {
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
                    "{}: column {idx} ({name}) value hash mismatch",
                    self.query.name
                );
            }
        }
        new_rows
    }
}

fn checksum(
    read: impl FnOnce(&mut dyn FnMut(&RecordBatch)) -> usize,
) -> (usize, Vec<(String, DataType)>, Vec<u64>) {
    let mut cols: Option<Vec<(String, DataType)>> = None;
    let mut hashes: Vec<DefaultHasher> = Vec::new();
    let rows = read(&mut |batch| {
        let batch_cols: Vec<_> = batch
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
    panic!("unsupported column type: {:?}", column.data_type());
}

// ---------------------------------------------------------------------------
// Drivers (PAR1_BEST alternating best-of-N and default Criterion)
// ---------------------------------------------------------------------------

fn selected_queries(spec: &DatasetBench) -> Vec<&'static Query> {
    let raw_suites = std::env::var("PAR1_BENCH_SUITES").unwrap_or_default();
    let suite_tokens: HashSet<&str> = raw_suites
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    for &tok in &suite_tokens {
        assert!(
            tok == spec.dataset || tok == spec.v2_suite,
            "unknown PAR1_BENCH_SUITES entry for {}: {tok} (expected {} or {})",
            spec.dataset,
            spec.dataset,
            spec.v2_suite
        );
    }

    let raw_cases = std::env::var("PAR1_BENCH_CASES").unwrap_or_default();
    let case_tokens: Vec<&str> = raw_cases
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();

    let picked: Vec<_> = spec
        .queries
        .iter()
        .filter(|q| suite_tokens.is_empty() || suite_tokens.contains(spec.suite_name(q.variant)))
        .filter(|q| case_tokens.is_empty() || case_tokens.iter().any(|tok| q.name.contains(tok)))
        .collect();
    assert!(
        !picked.is_empty(),
        "PAR1_BENCH_SUITES={raw_suites:?} PAR1_BENCH_CASES={raw_cases:?} matched no queries"
    );
    picked
}

fn run_best(spec: &DatasetBench, reps: usize) {
    let readers = std::env::var("PAR1_BEST_READERS").unwrap_or_default();
    let old_wanted = readers.is_empty() || readers.contains("old");
    let new_wanted = readers.is_empty() || readers.contains("new");
    assert!(
        old_wanted || new_wanted,
        "PAR1_BEST_READERS={readers:?} selected neither old nor new"
    );

    println!(
        "{} benchmark (best of {reps}, Bytes vs Bytes, batch_size={BATCH_SIZE})",
        spec.dataset
    );
    let picked = selected_queries(spec);
    let mut fixtures = Fixtures::new(spec);
    let (mut total_log, mut total_n, mut verified) = (0.0_f64, 0_usize, 0_usize);

    for variant in [Variant::Original, Variant::V2] {
        let queries: Vec<_> = picked
            .iter()
            .copied()
            .filter(|q| q.variant == variant)
            .collect();
        if queries.is_empty() {
            continue;
        }
        let fixture = fixtures.get(variant);
        let meta = fixture.par1_meta.parquet_metadata();
        let total_rows = meta.file_metadata().num_rows() as f64;
        println!(
            "\n# suite {} ({} bytes, {} rows, {} rgs, {} cols; PruningOptions::DECODE_ONLY vs ParquetPushDecoder)",
            spec.suite_name(variant),
            fixture.bytes.len(),
            meta.file_metadata().num_rows(),
            meta.num_row_groups(),
            fixture.par1_meta.arrow_schema().fields().len(),
        );

        let (mut suite_log, mut suite_n) = (0.0_f64, 0_usize);
        for query in queries {
            let prepared = PreparedQuery::new(query, fixture);
            let rows = if old_wanted && new_wanted {
                verified += 1;
                prepared.verify(fixture)
            } else {
                let n = if new_wanted {
                    prepared.run_new(fixture, |_| {})
                } else {
                    prepared.run_old(fixture, |_| {})
                };
                if !fixture.custom_file {
                    assert_eq!(
                        n, query.expected_rows,
                        "{}: unexpected row count",
                        query.name
                    );
                }
                n
            };

            let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);
            for _ in 0..reps {
                if old_wanted {
                    let start = Instant::now();
                    assert_eq!(prepared.run_old(fixture, |_| {}), rows);
                    t_old = t_old.min(start.elapsed().as_secs_f64());
                }
                if new_wanted {
                    let start = Instant::now();
                    assert_eq!(prepared.run_new(fixture, |_| {}), rows);
                    t_new = t_new.min(start.elapsed().as_secs_f64());
                }
            }
            let ms = |t: f64| if t == f64::MAX { f64::NAN } else { t * 1e3 };
            let pct = if total_rows > 0.0 {
                rows as f64 * 100.0 / total_rows
            } else {
                0.0
            };
            let ratio = if old_wanted && new_wanted {
                let r = t_old / t_new;
                suite_log += r.ln();
                suite_n += 1;
                total_log += r.ln();
                total_n += 1;
                r
            } else {
                f64::NAN
            };
            println!(
                "best {:<28} rows {:>8} ({:5.1}%) old {:8.2} new {:8.2} old/new {:5.2}",
                query.name,
                rows,
                pct,
                ms(t_old),
                ms(t_new),
                ratio
            );
        }
        if suite_n > 0 {
            let gm = (suite_log / suite_n as f64).exp();
            println!(
                "geomean {} ({suite_n} queries) old/new {gm:.2}x",
                spec.suite_name(variant)
            );
        }
    }

    if total_n > 0 {
        let gm = (total_log / total_n as f64).exp();
        println!("\ngeomean all ({total_n} queries) old/new {gm:.2}x");
    }
    println!("verified {verified} queries by schema, row count, and per-column value hashes");
}

fn run_criterion(spec: &DatasetBench) {
    let mut c = Criterion::default().configure_from_args();
    let picked = selected_queries(spec);
    let mut fixtures = Fixtures::new(spec);
    for variant in [Variant::Original, Variant::V2] {
        let suite = spec.suite_name(variant);
        for query in picked.iter().copied().filter(|q| q.variant == variant) {
            let fixture = fixtures.get(variant);
            let prepared = PreparedQuery::new(query, fixture);
            let rows = prepared.verify(fixture);
            let mut group = c.benchmark_group(format!("{suite}/{}", query.name));
            if rows > 0 {
                group.throughput(Throughput::Elements(rows as u64));
            }
            group.bench_function("old", |b| b.iter(|| prepared.run_old(fixture, |_| {})));
            group.bench_function("new", |b| b.iter(|| prepared.run_new(fixture, |_| {})));
            group.finish();
        }
    }
    c.final_summary();
}

pub fn run_main(spec: &DatasetBench) {
    if let Ok(raw) = std::env::var("PAR1_BEST") {
        let reps: usize = raw
            .parse()
            .expect("PAR1_BEST must be a positive repetition count");
        assert!(reps > 0, "PAR1_BEST must be positive");
        run_best(spec, reps);
    } else {
        run_criterion(spec);
    }
}
