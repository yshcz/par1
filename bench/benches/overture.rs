//! Overture Maps nested-schema reader benchmark comparing `parquet`'s
//! `ParquetRecordBatchReader` (`old`) and `par1::arrow::reader::ParquetReader`
//! (`new`) on the global `divisions/type=division` GeoParquet file (~4.7M rows,
//! 21 top-level columns, 46 leaves, 256 row groups, ZSTD).
//!
//! Covers full-table and per-nested-column scans (`List<List<Struct>>` at
//! repetition level 2, multilingual `Map<Utf8, Utf8>`, wide `List<Struct>`,
//! primitive `Struct`), sub-field leaf projections, flat-filter to nested-output
//! selective materialization, and `Struct`-leaf predicate pushdown, including
//! the official Overture Maps documentation query patterns (`D2_subtype_region`,
//! `D3_bbox_seattle`, `D3_marion_county`).
//!
//! External data is never downloaded during benchmark execution. Fetch it first
//! with `./scripts/fetch-bench-data overture-divisions`.
//!
//! Environment variables:
//! - `PAR1_OVERTURE_FILE`: explicit path to an Overture `division.parquet` file.
//! - `PAR1_BENCH_DATA_DIR`: root directory holding `overture/division.parquet`
//!   (defaults to `${XDG_CACHE_HOME:-$HOME/.cache}/par1/bench-data`).
//! - `PAR1_BENCH_CASES`: comma-separated query names (e.g. `D0_wide,D3_bbox_seattle`).
//! - `PAR1_BEST=<reps>`: alternating best-of-`reps` timing table instead of Criterion.
//! - `PAR1_BEST_READERS=new|old`: restrict `PAR1_BEST` timing to one reader.
//! - `PAR1_VIEW_TYPES=1|0`: map `Utf8`/`Binary` to `Utf8View`/`BinaryView` (default `1`).

use std::hash::{DefaultHasher, Hash, Hasher};
use std::hint::black_box;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use arrow::compute::is_not_null;
use arrow::compute::kernels::cmp::{eq, gt, gt_eq, lt, lt_eq};
use arrow::compute::{like, or};
use arrow_array::types::{Float64Type, Int32Type};
use arrow_array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeBinaryArray, FixedSizeListArray,
    Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, LargeBinaryArray,
    LargeListArray, LargeStringArray, ListArray, MapArray, PrimitiveArray, RecordBatch,
    StringArray, StringViewArray, StructArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use criterion::{Criterion, Throughput};
use par1::arrow::reader::{
    ColumnPredicate, ColumnTarget, FileDecoderBuilder, Filter, OpenConfig, PageIndexPolicy,
    Projection, ReaderMetadata, ScalarValue,
};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions,
    ParquetRecordBatchReaderBuilder, RowFilter,
};
use parquet::file::metadata::{PageIndexPolicy as ParquetPageIndexPolicy, ParquetMetaData};
use parquet::file::statistics::Statistics;
use parquet::schema::types::SchemaDescriptor;

const BATCH_SIZE: usize = 8192;
const OVERTURE_REL_PATH: &str = "overture/division.parquet";

#[derive(Clone, Copy)]
enum Pred {
    EqStr(&'static [&'static str], &'static str),
    InStr(&'static [&'static str], &'static [&'static str]),
    LikeStr(&'static [&'static str], &'static str),
    GeI32(&'static [&'static str], i32),
    IsNotNull(&'static [&'static str]),
    GtF64(&'static [&'static str], f64),
    LtF64(&'static [&'static str], f64),
    GeF64(&'static [&'static str], f64),
    LeF64(&'static [&'static str], f64),
}

fn unwrap_struct_leaf(batch: &RecordBatch, depth: usize) -> &dyn Array {
    let mut cur: &dyn Array = batch.column(0).as_ref();
    for _ in 1..depth {
        let s = cur
            .as_any()
            .downcast_ref::<StructArray>()
            .expect("expected single-child StructArray along filter path");
        cur = s.column(0).as_ref();
    }
    cur
}

fn eq_str_col(col: &dyn Array, v: &str) -> Result<BooleanArray, arrow_schema::ArrowError> {
    if col.data_type() == &DataType::Utf8View {
        let lit = StringViewArray::new_scalar(v);
        eq(&col, &lit)
    } else {
        let lit = StringArray::new_scalar(v);
        eq(&col, &lit)
    }
}

fn like_str_col(col: &dyn Array, pat: &str) -> Result<BooleanArray, arrow_schema::ArrowError> {
    if col.data_type() == &DataType::Utf8View {
        let lit = StringViewArray::new_scalar(pat);
        like(&col, &lit)
    } else {
        let lit = StringArray::new_scalar(pat);
        like(&col, &lit)
    }
}

impl Pred {
    fn rg_may_match(self, stats: &Statistics, num_rows: u64) -> bool {
        if stats.null_count_opt() == Some(num_rows) {
            return false;
        }
        match (self, stats) {
            (Self::IsNotNull(_) | Self::LikeStr(_, _), _) => true,
            (Self::EqStr(_, v), Statistics::ByteArray(s)) => {
                let needle = v.as_bytes();
                let above_min = s.min_opt().is_none_or(|min| needle >= min.data());
                let below_max = s.max_opt().is_none_or(|max| needle <= max.data());
                above_min && below_max
            }
            (Self::InStr(_, vals), Statistics::ByteArray(s)) => vals.iter().any(|&v| {
                let needle = v.as_bytes();
                let above_min = s.min_opt().is_none_or(|min| needle >= min.data());
                let below_max = s.max_opt().is_none_or(|max| needle <= max.data());
                above_min && below_max
            }),
            (Self::GeI32(_, v), Statistics::Int32(s)) => s.max_opt().is_none_or(|&max| max >= v),
            (Self::GtF64(_, v), Statistics::Double(s)) => {
                v.is_nan() || s.max_opt().is_none_or(|&max| max.is_nan() || max > v)
            }
            (Self::GeF64(_, v), Statistics::Double(s)) => {
                v.is_nan() || s.max_opt().is_none_or(|&max| max.is_nan() || max >= v)
            }
            (Self::LtF64(_, v), Statistics::Double(s)) => {
                v.is_nan() || s.min_opt().is_none_or(|&min| min.is_nan() || min < v)
            }
            (Self::LeF64(_, v), Statistics::Double(s)) => {
                v.is_nan() || s.min_opt().is_none_or(|&min| min.is_nan() || min <= v)
            }
            _ => true,
        }
    }

    fn path(self) -> &'static [&'static str] {
        match self {
            Self::EqStr(p, _)
            | Self::InStr(p, _)
            | Self::LikeStr(p, _)
            | Self::GeI32(p, _)
            | Self::IsNotNull(p)
            | Self::GtF64(p, _)
            | Self::LtF64(p, _)
            | Self::GeF64(p, _)
            | Self::LeF64(p, _) => p,
        }
    }

    fn to_parquet_predicate(self, mask: ProjectionMask) -> Box<dyn ArrowPredicate> {
        let depth = self.path().len();
        match self {
            Self::EqStr(_, v) => Box::new(ArrowPredicateFn::new(mask, move |b| {
                let col = unwrap_struct_leaf(&b, depth);
                eq_str_col(col, v)
            })),
            Self::InStr(_, vals) => Box::new(ArrowPredicateFn::new(mask, move |b| {
                let col = unwrap_struct_leaf(&b, depth);
                let mut acc = eq_str_col(col, vals[0])?;
                for &v in &vals[1..] {
                    let next = eq_str_col(col, v)?;
                    acc = or(&acc, &next)?;
                }
                Ok(acc)
            })),
            Self::LikeStr(_, pat) => Box::new(ArrowPredicateFn::new(mask, move |b| {
                let col = unwrap_struct_leaf(&b, depth);
                like_str_col(col, pat)
            })),
            Self::GeI32(_, v) => {
                let lit = PrimitiveArray::<Int32Type>::new_scalar(v);
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    let col = unwrap_struct_leaf(&b, depth);
                    gt_eq(&col, &lit)
                }))
            }
            Self::IsNotNull(_) => Box::new(ArrowPredicateFn::new(mask, move |b| {
                let col = unwrap_struct_leaf(&b, depth);
                is_not_null(col)
            })),
            Self::GtF64(_, v) => {
                let lit = PrimitiveArray::<Float64Type>::new_scalar(v);
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    let col = unwrap_struct_leaf(&b, depth);
                    gt(&col, &lit)
                }))
            }
            Self::LtF64(_, v) => {
                let lit = PrimitiveArray::<Float64Type>::new_scalar(v);
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    let col = unwrap_struct_leaf(&b, depth);
                    lt(&col, &lit)
                }))
            }
            Self::GeF64(_, v) => {
                let lit = PrimitiveArray::<Float64Type>::new_scalar(v);
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    let col = unwrap_struct_leaf(&b, depth);
                    gt_eq(&col, &lit)
                }))
            }
            Self::LeF64(_, v) => {
                let lit = PrimitiveArray::<Float64Type>::new_scalar(v);
                Box::new(ArrowPredicateFn::new(mask, move |b| {
                    let col = unwrap_struct_leaf(&b, depth);
                    lt_eq(&col, &lit)
                }))
            }
        }
    }

    fn to_par1_filter(self) -> Filter {
        let path = self.path();
        let target = if path.len() == 1 {
            ColumnTarget::Name(path[0].to_owned())
        } else {
            ColumnTarget::Path(path.iter().map(|&s| s.to_owned()).collect())
        };
        match self {
            Self::EqStr(_, v) => Filter::Column {
                target,
                predicate: ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(
                    v.as_bytes(),
                ))),
                null_allowed: false,
            },
            Self::InStr(_, vals) => Filter::Column {
                target,
                predicate: ColumnPredicate::In(
                    vals.iter()
                        .map(|&v| ScalarValue::Bytes(Bytes::from_static(v.as_bytes())))
                        .collect(),
                ),
                null_allowed: false,
            },
            Self::LikeStr(_, pat) => Filter::Column {
                target,
                predicate: ColumnPredicate::Like {
                    pattern: Bytes::from_static(pat.as_bytes()),
                    escape: Some(b'\\'),
                    negated: false,
                },
                null_allowed: false,
            },
            Self::GeI32(_, v) => Filter::Column {
                target,
                predicate: ColumnPredicate::Range {
                    lower: Some((ScalarValue::Int32(v), true)),
                    upper: None,
                },
                null_allowed: false,
            },
            Self::IsNotNull(_) => Filter::Column {
                target,
                predicate: ColumnPredicate::IsNotNull,
                null_allowed: false,
            },
            Self::GtF64(_, v) => Filter::Column {
                target,
                predicate: ColumnPredicate::Range {
                    lower: Some((ScalarValue::Float64(v), false)),
                    upper: None,
                },
                null_allowed: false,
            },
            Self::LtF64(_, v) => Filter::Column {
                target,
                predicate: ColumnPredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Float64(v), false)),
                },
                null_allowed: false,
            },
            Self::GeF64(_, v) => Filter::Column {
                target,
                predicate: ColumnPredicate::Range {
                    lower: Some((ScalarValue::Float64(v), true)),
                    upper: None,
                },
                null_allowed: false,
            },
            Self::LeF64(_, v) => Filter::Column {
                target,
                predicate: ColumnPredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Float64(v), true)),
                },
                null_allowed: false,
            },
        }
    }
}

struct Query {
    name: &'static str,
    /// Empty slice means `Projection::All` (`SELECT *`). Otherwise each entry is
    /// a Parquet path (whole group or individual leaf).
    projection: &'static [&'static [&'static str]],
    predicates: &'static [Pred],
}

fn queries() -> &'static [Query] {
    &[
        // Group A: Unfiltered full & per-nested-type scans.
        Query {
            name: "D0_wide",
            projection: &[],
            predicates: &[],
        },
        Query {
            name: "D0_hierarchies",
            projection: &[&["hierarchies"]],
            predicates: &[],
        },
        Query {
            name: "D0_names",
            projection: &[&["names"]],
            predicates: &[],
        },
        Query {
            name: "D0_sources",
            projection: &[&["sources"]],
            predicates: &[],
        },
        Query {
            name: "D0_bbox_carto",
            projection: &[&["bbox"], &["cartography"]],
            predicates: &[],
        },
        // Group B: Sub-field leaf projection inside Struct and List<List<Struct>>.
        Query {
            name: "D1_sub_names_primary",
            projection: &[&["id"], &["names", "primary"]],
            predicates: &[],
        },
        Query {
            name: "D1_sub_hier_name",
            projection: &[
                &["id"],
                &["hierarchies", "list", "element", "list", "element", "name"],
            ],
            predicates: &[],
        },
        // Group C: Flat filters -> nested output materialization across selectivities.
        Query {
            name: "D2_subtype_locality",
            projection: &[&["id"], &["names"], &["hierarchies"]],
            predicates: &[Pred::EqStr(&["subtype"], "locality")],
        },
        // Official Overture divisions guide query: subtype = 'region'.
        Query {
            name: "D2_subtype_region",
            projection: &[&["id"], &["names", "primary"], &["subtype"], &["geometry"]],
            predicates: &[Pred::EqStr(&["subtype"], "region")],
        },
        Query {
            name: "D2_country_us",
            projection: &[
                &["id"],
                &["subtype"],
                &["names"],
                &["hierarchies"],
                &["sources"],
            ],
            predicates: &[Pred::EqStr(&["country"], "US")],
        },
        Query {
            name: "D2_pop_100k_nested",
            projection: &[
                &["id"],
                &["country"],
                &["population"],
                &["names"],
                &["hierarchies"],
                &["sources"],
            ],
            predicates: &[Pred::GeI32(&["population"], 100_000)],
        },
        Query {
            name: "D2_pop_not_null",
            projection: &[&["id"], &["population"], &["names"], &["local_type"]],
            predicates: &[Pred::IsNotNull(&["population"])],
        },
        // Group D: Struct-leaf predicate pushdown & official Overture spatial/lookup queries.
        // Official Overture divisions guide query: Seattle localities & neighborhoods.
        Query {
            name: "D3_bbox_seattle",
            projection: &[&["subtype"], &["names", "primary"], &["geometry"]],
            predicates: &[
                Pred::InStr(&["subtype"], &["locality", "neighborhood"]),
                Pred::GtF64(&["bbox", "xmin"], -122.679_404),
                Pred::LtF64(&["bbox", "xmax"], -121.998_858),
                Pred::GtF64(&["bbox", "ymin"], 47.360_105),
                Pred::LtF64(&["bbox", "ymax"], 47.798_889),
            ],
        },
        Query {
            name: "D3_bbox_europe_nested",
            projection: &[
                &["id"],
                &["country"],
                &["subtype"],
                &["names"],
                &["hierarchies"],
            ],
            predicates: &[
                Pred::GeF64(&["bbox", "xmin"], -10.0),
                Pred::LeF64(&["bbox", "xmax"], 30.0),
                Pred::GeF64(&["bbox", "ymin"], 35.0),
                Pred::LeF64(&["bbox", "ymax"], 60.0),
            ],
        },
        Query {
            name: "D3_prominence_nested",
            projection: &[
                &["id"],
                &["country"],
                &["cartography"],
                &["names"],
                &["hierarchies"],
            ],
            predicates: &[Pred::GeI32(&["cartography", "prominence"], 50)],
        },
        // Official Overture divisions guide query: Marion County lookup.
        Query {
            name: "D3_marion_county",
            projection: &[&["id"], &["names", "primary"]],
            predicates: &[
                Pred::EqStr(&["names", "primary"], "Marion County"),
                Pred::EqStr(&["subtype"], "county"),
            ],
        },
        Query {
            name: "D3_name_like_nested",
            projection: &[&["id"], &["country"], &["names"], &["hierarchies"]],
            predicates: &[Pred::LikeStr(&["names", "primary"], "%San %")],
        },
    ]
}

fn use_view_types() -> bool {
    !matches!(
        std::env::var("PAR1_VIEW_TYPES").as_deref(),
        Ok("0" | "false" | "FALSE")
    )
}

fn resolve_overture_path() -> PathBuf {
    if let Ok(explicit) = std::env::var("PAR1_OVERTURE_FILE")
        && !explicit.is_empty()
    {
        let p = PathBuf::from(&explicit);
        assert!(
            p.is_file(),
            "PAR1_OVERTURE_FILE does not exist: {}",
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

    let p = root.join(OVERTURE_REL_PATH);
    assert!(
        p.is_file(),
        "overture-divisions dataset not found at {}\n\
         fetch it with: ./scripts/fetch-bench-data overture-divisions",
        p.display()
    );
    p
}

fn load_file_bytes(path: &Path) -> Bytes {
    let raw =
        std::fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert!(
        raw.len() >= 12 && &raw[..4] == b"PAR1" && &raw[raw.len() - 4..] == b"PAR1",
        "invalid Parquet file at {} (missing PAR1 magic); re-fetch with: ./scripts/fetch-bench-data overture-divisions",
        path.display()
    );
    Bytes::from(raw)
}

fn remap_field_to_view(field: &Field) -> Arc<Field> {
    let new_dt = match field.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 => DataType::Utf8View,
        DataType::Binary | DataType::LargeBinary => DataType::BinaryView,
        DataType::Struct(children) => {
            let mapped: Fields = children.iter().map(|c| remap_field_to_view(c)).collect();
            DataType::Struct(mapped)
        }
        DataType::List(item) => DataType::List(remap_field_to_view(item)),
        DataType::LargeList(item) => DataType::LargeList(remap_field_to_view(item)),
        DataType::ListView(item) => DataType::ListView(remap_field_to_view(item)),
        DataType::LargeListView(item) => DataType::LargeListView(remap_field_to_view(item)),
        DataType::FixedSizeList(item, len) => {
            DataType::FixedSizeList(remap_field_to_view(item), *len)
        }
        DataType::Map(entries, sorted) => DataType::Map(remap_field_to_view(entries), *sorted),
        other => other.clone(),
    };
    Arc::new(field.clone().with_data_type(new_dt))
}

fn load_parquet_metadata(bytes: &Bytes, view_types: bool) -> ArrowReaderMetadata {
    let options =
        ArrowReaderOptions::new().with_page_index_policy(ParquetPageIndexPolicy::Optional);
    let orig =
        ArrowReaderMetadata::load(bytes, options.clone()).expect("parquet metadata loading failed");
    if !view_types {
        return orig;
    }

    let new_fields: Vec<_> = orig
        .schema()
        .fields()
        .iter()
        .map(|f| remap_field_to_view(f))
        .collect();
    let new_schema = Arc::new(Schema::new_with_metadata(
        new_fields,
        orig.schema().metadata().clone(),
    ));
    ArrowReaderMetadata::try_new(Arc::clone(orig.metadata()), options.with_schema(new_schema))
        .expect("parquet metadata schema remap failed")
}

fn load_par1_metadata(bytes: &Bytes, view_types: bool) -> ReaderMetadata {
    let mut config = OpenConfig::default();
    config.page_index = PageIndexPolicy::Optional;
    config.schema.force_view_types = view_types;
    ReaderMetadata::open(bytes, config).expect("par1 metadata loading failed")
}

fn leaf_indices_for_path(schema: &SchemaDescriptor, path: &[&str]) -> Vec<usize> {
    let leaves: Vec<usize> = schema
        .columns()
        .iter()
        .enumerate()
        .filter_map(|(i, col)| {
            let parts = col.path().parts();
            (parts.len() >= path.len()
                && parts[..path.len()]
                    .iter()
                    .zip(path.iter())
                    .all(|(a, b)| a == b))
            .then_some(i)
        })
        .collect();
    assert!(
        !leaves.is_empty(),
        "path {path:?} matched no leaf columns in Parquet schema"
    );
    leaves
}

fn exact_leaf_index(schema: &SchemaDescriptor, path: &[&str]) -> usize {
    let matches: Vec<usize> = schema
        .columns()
        .iter()
        .enumerate()
        .filter_map(|(i, col)| {
            let parts = col.path().parts();
            (parts.len() == path.len() && parts.iter().zip(path.iter()).all(|(a, b)| a == b))
                .then_some(i)
        })
        .collect();
    assert_eq!(
        matches.len(),
        1,
        "filter path {path:?} must match exactly 1 leaf column (matched {matches:?})"
    );
    matches[0]
}

struct Fixture {
    bytes: Bytes,
    pq_meta: ArrowReaderMetadata,
    par1_meta: ReaderMetadata,
    view_types: bool,
}

impl Fixture {
    fn load() -> Self {
        let view_types = use_view_types();
        let path = resolve_overture_path();
        let bytes = load_file_bytes(&path);
        let pq_meta = load_parquet_metadata(&bytes, view_types);
        let par1_meta = load_par1_metadata(&bytes, view_types);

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
            view_types,
        }
    }
}

struct PreparedQuery<'a> {
    query: &'a Query,
    pq_projection: ProjectionMask,
    pq_pred_masks: Vec<(Pred, usize, ProjectionMask)>,
    par1_projection: Projection,
    par1_filters: Vec<Filter>,
}

impl<'a> PreparedQuery<'a> {
    fn new(query: &'a Query, fixture: &Fixture) -> Self {
        let pq_schema = fixture.pq_meta.metadata().file_metadata().schema_descr();
        let pq_projection = if query.projection.is_empty() {
            ProjectionMask::all()
        } else {
            let mut indices = Vec::new();
            for &path in query.projection {
                indices.extend(leaf_indices_for_path(pq_schema, path));
            }
            ProjectionMask::leaves(pq_schema, indices)
        };
        let pq_pred_masks: Vec<(Pred, usize, ProjectionMask)> = query
            .predicates
            .iter()
            .map(|&p| {
                let idx = exact_leaf_index(pq_schema, p.path());
                (p, idx, ProjectionMask::leaves(pq_schema, [idx]))
            })
            .collect();

        let par1_projection = if query.projection.is_empty() {
            Projection::All
        } else {
            Projection::paths(query.projection.iter().map(|p| p.iter().copied()))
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

    fn prune_row_groups(&self, meta: &ParquetMetaData) -> Vec<usize> {
        meta.row_groups()
            .iter()
            .enumerate()
            .filter_map(|(rg_idx, rg)| {
                let num_rows = u64::try_from(rg.num_rows()).unwrap_or(0);
                let keep = self.pq_pred_masks.iter().all(|&(pred, leaf_idx, _)| {
                    rg.column(leaf_idx)
                        .statistics()
                        .is_none_or(|stats| pred.rg_may_match(stats, num_rows))
                });
                keep.then_some(rg_idx)
            })
            .collect()
    }

    fn run_old(&self, fixture: &Fixture, mut visit: impl FnMut(&RecordBatch)) -> usize {
        let mut builder = ParquetRecordBatchReaderBuilder::new_with_metadata(
            fixture.bytes.clone(),
            fixture.pq_meta.clone(),
        )
        .with_batch_size(BATCH_SIZE)
        .with_projection(self.pq_projection.clone());

        if !self.pq_pred_masks.is_empty() {
            let kept_rgs = self.prune_row_groups(fixture.pq_meta.metadata());
            if kept_rgs.is_empty() {
                return 0;
            }
            let preds: Vec<_> = self
                .pq_pred_masks
                .iter()
                .map(|(p, _, mask)| p.to_parquet_predicate(mask.clone()))
                .collect();
            builder = builder
                .with_row_groups(kept_rgs)
                .with_row_filter(RowFilter::new(preds));
        }

        let reader = builder.build().unwrap();
        let mut rows = 0;
        for batch in reader {
            let batch = black_box(batch.unwrap());
            visit(&batch);
            rows += batch.num_rows();
        }
        rows
    }

    fn run_new(&self, fixture: &Fixture, mut visit: impl FnMut(&RecordBatch)) -> usize {
        let mut builder = FileDecoderBuilder::new(fixture.par1_meta.clone())
            .with_batch_size(BATCH_SIZE)
            .with_projection(self.par1_projection.clone());
        for filter in &self.par1_filters {
            builder = builder.with_filter(filter.clone());
        }
        let reader = builder.build_reader(fixture.bytes.clone()).unwrap();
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
        assert!(
            new_rows > 0,
            "{}: query matched 0 rows (dataset release may have shifted filter constants)",
            self.query.name
        );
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
            hash_range(column.as_ref(), 0..column.len(), hasher);
        }
    });
    (
        rows,
        cols.unwrap_or_default(),
        hashes.iter().map(Hasher::finish).collect(),
    )
}

/// Recursively hashes logical row values in `range`, ignoring masked child
/// slots beneath null `Struct`/`List`/`Map` entries so batching or placeholder
/// differences never produce false mismatches while every valid value, null
/// bit, and list length is checked.
fn hash_range(column: &dyn Array, range: Range<usize>, hasher: &mut DefaultHasher) {
    if range.is_empty() {
        return;
    }
    let any = column.as_any();

    macro_rules! hash_simple {
        ($($ty:ty),+ $(,)?) => {
            $(
                if let Some(arr) = any.downcast_ref::<$ty>() {
                    for i in range {
                        if arr.is_null(i) {
                            0u8.hash(hasher);
                        } else {
                            1u8.hash(hasher);
                            arr.value(i).hash(hasher);
                        }
                    }
                    return;
                }
            )+
        };
    }

    hash_simple!(
        BooleanArray,
        Int8Array,
        Int16Array,
        Int32Array,
        Int64Array,
        UInt8Array,
        UInt16Array,
        UInt32Array,
        UInt64Array,
        StringArray,
        LargeStringArray,
        StringViewArray,
        BinaryArray,
        LargeBinaryArray,
        BinaryViewArray,
        FixedSizeBinaryArray,
    );

    if let Some(arr) = any.downcast_ref::<Float32Array>() {
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                arr.value(i).to_bits().hash(hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<Float64Array>() {
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                arr.value(i).to_bits().hash(hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<StructArray>() {
        let children = arr.columns();
        if arr.null_count() == 0 {
            // Fast path when struct has no parent nulls: hash runs without per-row null check.
            for i in range {
                1u8.hash(hasher);
                for child in children {
                    hash_range(child.as_ref(), i..i + 1, hasher);
                }
            }
        } else {
            for i in range {
                if arr.is_null(i) {
                    0u8.hash(hasher);
                } else {
                    1u8.hash(hasher);
                    for child in children {
                        hash_range(child.as_ref(), i..i + 1, hasher);
                    }
                }
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<ListArray>() {
        let offsets = arr.value_offsets();
        let values = arr.values().as_ref();
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                (end - start).hash(hasher);
                hash_range(values, start..end, hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<LargeListArray>() {
        let offsets = arr.value_offsets();
        let values = arr.values().as_ref();
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                (end - start).hash(hasher);
                hash_range(values, start..end, hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<FixedSizeListArray>() {
        let len = arr.value_length() as usize;
        let values = arr.values().as_ref();
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                let start = i * len;
                hash_range(values, start..start + len, hasher);
            }
        }
        return;
    }
    if let Some(arr) = any.downcast_ref::<MapArray>() {
        let offsets = arr.value_offsets();
        let keys = arr.keys().as_ref();
        let values = arr.values().as_ref();
        for i in range {
            if arr.is_null(i) {
                0u8.hash(hasher);
            } else {
                1u8.hash(hasher);
                let start = offsets[i] as usize;
                let end = offsets[i + 1] as usize;
                (end - start).hash(hasher);
                hash_range(keys, start..end, hasher);
                hash_range(values, start..end, hasher);
            }
        }
        return;
    }

    panic!(
        "unsupported column type for nested checksum: {:?}",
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
        "PAR1_BENCH_CASES={raw:?} matched no Overture queries"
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
        "overture division.parquet ({} bytes, {} cols, {} rgs, view={}, best of {reps}, Bytes vs Bytes)",
        fixture.bytes.len(),
        fixture.par1_meta.arrow_schema().fields().len(),
        fixture.pq_meta.metadata().num_row_groups(),
        fixture.view_types,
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
            prepared.run_new(fixture, |_| {})
        } else {
            prepared.run_old(fixture, |_| {})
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
        let kept_rgs = if prepared.pq_pred_masks.is_empty() {
            fixture.pq_meta.metadata().num_row_groups()
        } else {
            prepared.prune_row_groups(fixture.pq_meta.metadata()).len()
        };
        println!(
            "best {:<22} rgs {:>3} rows {:>8} old {:8.2} new {:8.2} old/new {:5.2}",
            query.name,
            kept_rgs,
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
    println!("verified {verified} queries by schema, row count, and recursive nested value hashes");
}

fn run_criterion(fixture: &Fixture) {
    let mut c = Criterion::default().configure_from_args();
    for query in selected_queries() {
        let prepared = PreparedQuery::new(query, fixture);
        let rows = prepared.verify(fixture);
        let mut group = c.benchmark_group(format!("overture/{}", query.name));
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
