//! Predicate data types shared between `par1-row` (`Col`), `par1-reader`, and
//! callers building untyped column filters with [`col`] / [`ColumnSelector`].
//!
//! `par1_reader::filter` re-exports these types directly and implements
//! `From<ColumnPredicate> for ScanFilter`, so both typed `par1-row` handles and
//! untyped [`col`] selectors produce conditions that pass straight into
//! `ScanOptions`.

use std::fmt;
use std::ops::{Bound, Not, RangeBounds};
use std::sync::Arc;

use bytes::Bytes;
use par1_format::geospatial::BoundingBox;

/// One level in a [`ColumnSelector::Steps`] path.
///
/// Matches a sibling field by Parquet `field_id` when [`Self::field_id`] is
/// `Some`, or by [`Self::name`] otherwise.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ColumnStep {
    /// Parquet field name at this level (used when `field_id` is `None` and
    /// for diagnostics).
    pub name: String,
    /// Optional Parquet `field_id` at this level.
    pub field_id: Option<i32>,
}

impl ColumnStep {
    /// Creates a step matching a field by name.
    #[must_use]
    pub fn name(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            field_id: None,
        }
    }

    /// Creates a step matching a field by Parquet `field_id`, retaining `name`
    /// for diagnostics.
    #[must_use]
    pub fn field_id(name: impl Into<String>, field_id: i32) -> Self {
        Self {
            name: name.into(),
            field_id: Some(field_id),
        }
    }

    /// Creates a step with an explicit name and optional `field_id`.
    #[must_use]
    pub fn new(name: impl Into<String>, field_id: Option<i32>) -> Self {
        Self {
            name: name.into(),
            field_id,
        }
    }
}

/// Identifies a column for metadata lookup, projection, or single-column
/// filtering.
///
/// Fluent comparison and pattern methods (`eq`, `ne`, `lt`, `le`, `gt`, `ge`,
/// `between`, `in_range`, `is_in`, `not_in`, `starts_with`, `ends_with`,
/// `contains`, `not_contains`, `like`, `not_like`, `like_escape`,
/// `not_like_escape`, `bbox_intersects`) build [`ColumnPredicate`] values with SQL three-valued
/// NULL semantics (`null_allowed = false`). Chain [`ColumnPredicate::or_null`]
/// to allow NULL rows to match as well, or use [`Self::is_null`] and
/// [`Self::is_not_null`].
///
/// # Selecting rows by position
///
/// Use [`row_number()`] or [`row_group_index()`] in a filter even if you
/// don't need the position in the output. Both count from zero in the
/// original file. To include a position in the output, register a virtual
/// column with `ScanOptions::with_virtual_column`.
///
/// For example, if you register `"line"` with a row number offset of `1`,
/// `col("line").eq(3i64)` and `row_number().eq(2i64)` select the same row.
/// `ScanOptions::with_offset` skips rows after filtering.
///
/// ValuePredicate, dynamic, column, and batch filters accept virtual selectors.
/// For a batch filter, request virtual columns explicitly. `Columns::All`
/// includes only file columns. `ScanOptions::with_columns` and the column
/// lookups on `ParquetFooter`, `ParquetFile`, and `RowGroup` also operate
/// only on file columns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColumnSelector {
    /// A Parquet leaf column by index.
    Leaf(usize),
    /// A flat top-level column by its name in the output schema of the read
    /// (the Parquet name, unless a requested schema renamed it).
    Name(String),
    /// A leaf column by Parquet path, one Parquet name per level.
    Path(Vec<String>),
    /// A leaf column by Parquet `field_id`.
    FieldId(i32),
    /// A column addressed step by step from the root schema, matching each
    /// level by `field_id` when present or by `name` otherwise.
    Steps(Vec<ColumnStep>),
    /// The 0-based file-global row number (`Int64`, always offset `0`).
    RowNumber,
    /// The 0-based file-global row group index (`Int64`).
    RowGroupIndex,
}

/// Shorthand for [`ColumnSelector::name`].
///
/// Builds a top-level column selector by name for fluent filter construction
/// such as `col("age").ge(21)`.
#[must_use]
pub fn col(name: impl Into<String>) -> ColumnSelector {
    ColumnSelector::name(name)
}

/// Selects the original zero-based row number for a filter.
///
/// For example, `row_number().eq(0i64)` matches only the first row in
/// the file. To filter on a virtual column with an offset, use [`col`]
/// with its registered name.
#[must_use]
pub const fn row_number() -> ColumnSelector {
    ColumnSelector::RowNumber
}

/// Selects the original zero-based row group index for a filter.
///
/// For example, `row_group_index().is_in([0i64, 2i64])` accepts rows from
/// the first and third groups, even if the scan visits them in reverse.
#[must_use]
pub const fn row_group_index() -> ColumnSelector {
    ColumnSelector::RowGroupIndex
}

impl ColumnSelector {
    /// Selects a flat top-level column by name.
    #[must_use]
    pub fn name(name: impl Into<String>) -> Self {
        Self::Name(name.into())
    }

    /// Selects a leaf column by Parquet path segments.
    #[must_use]
    pub fn path<I, S>(segments: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::Path(segments.into_iter().map(Into::into).collect())
    }

    /// Selects a leaf column by Parquet `field_id`.
    #[must_use]
    pub const fn field_id(field_id: i32) -> Self {
        Self::FieldId(field_id)
    }

    /// Selects a Parquet leaf column by physical leaf index.
    #[must_use]
    pub const fn leaf(leaf: usize) -> Self {
        Self::Leaf(leaf)
    }

    /// Selects a column step by step from the root schema, honoring per-level
    /// `field_id`s where present and falling back to field names otherwise.
    #[must_use]
    pub fn steps<I>(steps: I) -> Self
    where
        I: IntoIterator<Item = ColumnStep>,
    {
        Self::Steps(steps.into_iter().collect())
    }

    /// Selects the 0-based file-global row number (`Int64`, always offset `0`).
    #[must_use]
    pub const fn row_number() -> Self {
        Self::RowNumber
    }

    /// Selects the 0-based file-global row group index (`Int64`).
    #[must_use]
    pub const fn row_group_index() -> Self {
        Self::RowGroupIndex
    }

    fn cond(&self, pred: ValuePredicate) -> ColumnPredicate {
        ColumnPredicate::new(self.clone(), pred)
    }

    /// Matches rows where this column is NULL.
    #[must_use]
    pub fn is_null(&self) -> ColumnPredicate {
        self.cond(ValuePredicate::IsNull)
    }

    /// Matches rows where this column is not NULL.
    #[must_use]
    pub fn is_not_null(&self) -> ColumnPredicate {
        self.cond(ValuePredicate::IsNotNull)
    }

    /// Matches rows equal to `value`.
    #[must_use]
    pub fn eq(&self, value: impl Into<ScalarValue>) -> ColumnPredicate {
        self.cond(ValuePredicate::Eq(value.into()))
    }

    /// Matches rows not equal to `value`.
    #[must_use]
    pub fn ne(&self, value: impl Into<ScalarValue>) -> ColumnPredicate {
        self.cond(ValuePredicate::NotEq(value.into()))
    }

    /// Matches rows strictly less than `value`.
    #[must_use]
    pub fn lt(&self, value: impl Into<ScalarValue>) -> ColumnPredicate {
        self.cond(ValuePredicate::Range {
            lower: None,
            upper: Some((value.into(), false)),
        })
    }

    /// Matches rows less than or equal to `value`.
    #[must_use]
    pub fn le(&self, value: impl Into<ScalarValue>) -> ColumnPredicate {
        self.cond(ValuePredicate::Range {
            lower: None,
            upper: Some((value.into(), true)),
        })
    }

    /// Matches rows strictly greater than `value`.
    #[must_use]
    pub fn gt(&self, value: impl Into<ScalarValue>) -> ColumnPredicate {
        self.cond(ValuePredicate::Range {
            lower: Some((value.into(), false)),
            upper: None,
        })
    }

    /// Matches rows greater than or equal to `value`.
    #[must_use]
    pub fn ge(&self, value: impl Into<ScalarValue>) -> ColumnPredicate {
        self.cond(ValuePredicate::Range {
            lower: Some((value.into(), true)),
            upper: None,
        })
    }

    /// Matches rows in the inclusive range `[low, high]`.
    #[must_use]
    pub fn between(
        &self,
        low: impl Into<ScalarValue>,
        high: impl Into<ScalarValue>,
    ) -> ColumnPredicate {
        self.cond(ValuePredicate::Range {
            lower: Some((low.into(), true)),
            upper: Some((high.into(), true)),
        })
    }

    /// Matches rows falling within a standard Rust range (`a..b`, `a..=b`,
    /// `a..`, `..b`, `..=b`, `..`).
    #[must_use]
    pub fn in_range<V>(&self, range: impl RangeBounds<V>) -> ColumnPredicate
    where
        V: Into<ScalarValue> + Clone,
    {
        let lower = match range.start_bound() {
            Bound::Included(v) => Some((v.clone().into(), true)),
            Bound::Excluded(v) => Some((v.clone().into(), false)),
            Bound::Unbounded => None,
        };
        let upper = match range.end_bound() {
            Bound::Included(v) => Some((v.clone().into(), true)),
            Bound::Excluded(v) => Some((v.clone().into(), false)),
            Bound::Unbounded => None,
        };
        self.cond(ValuePredicate::Range { lower, upper })
    }

    /// Matches rows belonging to `values`.
    #[must_use]
    pub fn is_in<V>(&self, values: impl IntoIterator<Item = V>) -> ColumnPredicate
    where
        V: Into<ScalarValue>,
    {
        self.cond(ValuePredicate::In(
            values.into_iter().map(Into::into).collect(),
        ))
    }

    /// Matches rows not belonging to `values`.
    #[must_use]
    pub fn not_in<V>(&self, values: impl IntoIterator<Item = V>) -> ColumnPredicate
    where
        V: Into<ScalarValue>,
    {
        self.cond(ValuePredicate::NotIn(
            values.into_iter().map(Into::into).collect(),
        ))
    }

    /// Matches rows whose bytes start with `prefix`.
    #[must_use]
    pub fn starts_with(&self, prefix: impl AsRef<[u8]>) -> ColumnPredicate {
        self.cond(ValuePredicate::StartsWith(Bytes::copy_from_slice(
            prefix.as_ref(),
        )))
    }

    /// Matches rows whose bytes end with `suffix`.
    #[must_use]
    pub fn ends_with(&self, suffix: impl AsRef<[u8]>) -> ColumnPredicate {
        self.cond(ValuePredicate::EndsWith(Bytes::copy_from_slice(
            suffix.as_ref(),
        )))
    }

    /// Matches rows whose bytes contain `needle`.
    #[must_use]
    pub fn contains(&self, needle: impl AsRef<[u8]>) -> ColumnPredicate {
        self.cond(ValuePredicate::Contains(Bytes::copy_from_slice(
            needle.as_ref(),
        )))
    }

    /// Matches rows whose bytes do not contain `needle`.
    #[must_use]
    pub fn not_contains(&self, needle: impl AsRef<[u8]>) -> ColumnPredicate {
        self.cond(ValuePredicate::NotContains(Bytes::copy_from_slice(
            needle.as_ref(),
        )))
    }

    /// Matches rows matching SQL `LIKE` `pattern` (`%` for zero or more
    /// elements, `_` for one Unicode scalar value on UTF-8 or one byte on
    /// binary, with no escape character).
    #[must_use]
    pub fn like(&self, pattern: impl AsRef<[u8]>) -> ColumnPredicate {
        self.cond(ValuePredicate::Like {
            pattern: Bytes::copy_from_slice(pattern.as_ref()),
            escape: None,
            negated: false,
        })
    }

    /// Matches rows not matching SQL `LIKE` `pattern` (`%` for zero or more
    /// elements, `_` for one Unicode scalar value on UTF-8 or one byte on
    /// binary, with no escape character).
    #[must_use]
    pub fn not_like(&self, pattern: impl AsRef<[u8]>) -> ColumnPredicate {
        self.cond(ValuePredicate::Like {
            pattern: Bytes::copy_from_slice(pattern.as_ref()),
            escape: None,
            negated: true,
        })
    }

    /// Matches rows matching SQL `LIKE` `pattern` using `escape` to quote the
    /// following pattern element.
    #[must_use]
    pub fn like_escape(&self, pattern: impl AsRef<[u8]>, escape: u8) -> ColumnPredicate {
        self.cond(ValuePredicate::Like {
            pattern: Bytes::copy_from_slice(pattern.as_ref()),
            escape: Some(escape),
            negated: false,
        })
    }

    /// Matches rows not matching SQL `LIKE` `pattern` using `escape` to quote
    /// the following pattern element.
    #[must_use]
    pub fn not_like_escape(&self, pattern: impl AsRef<[u8]>, escape: u8) -> ColumnPredicate {
        self.cond(ValuePredicate::Like {
            pattern: Bytes::copy_from_slice(pattern.as_ref()),
            escape: Some(escape),
            negated: true,
        })
    }

    /// Matches rows whose geospatial ISO WKB bounding box may intersect `bbox`.
    ///
    /// This is a **bounding-box candidate filter**, not exact geometry
    /// intersection (`ST_Intersects`):
    ///
    /// - **`GEOMETRY` (planar)**: evaluates each primitive component's
    ///   axis-aligned bounding box (`Multi*` and `GeometryCollection` match if
    ///   any primitive component's bbox intersects `bbox`). Empty geometries do
    ///   not match; malformed WKB or `±Inf` coordinates fail closed (`true`).
    /// - **`GEOGRAPHY` (spherical / ellipsoidal)**: evaluates `Point`,
    ///   `MultiPoint`, point-only `GeometryCollection` (equating `-180.0` and
    ///   `+180.0`), and empty geometries accurately, and fails closed (`true`)
    ///   on non-empty `LineString` and `Polygon` components, out-of-range
    ///   coordinates outside `[-180, 180] × [-90, 90]`, and malformed WKB so
    ///   geodesic edges and pole-enclosing polygons are never falsely dropped.
    ///   Consequently, both scan filters and `prune_row_groups_by_bbox` /
    ///   `row_group_may_match_bbox` prune `GEOGRAPHY` row groups only when
    ///   `geospatial_types` proves the chunk is point-only; callers that
    ///   explicitly trust raw geodesic coverage boxes from a known writer can
    ///   inspect `StatisticsConverter::row_group_geospatial_statistics` and
    ///   call `geography_bbox_may_intersect` directly.
    /// - **Column eligibility**: requires a binary geospatial column (Parquet
    ///   `GEOMETRY` or `GEOGRAPHY`, or `geoarrow.wkb` metadata from an embedded
    ///   `ARROW:schema` or requested schema). Unannotated plain `BYTE_ARRAY`
    ///   columns fail with `InvalidInput` unless mapped via a requested
    ///   geospatial schema.
    ///
    /// NULL rows do not match unless [`ColumnPredicate::or_null`] is chained.
    #[must_use]
    pub fn bbox_intersects(&self, bbox: BoundingBox) -> ColumnPredicate {
        self.cond(ValuePredicate::BboxIntersects(bbox))
    }
}

impl From<&str> for ColumnSelector {
    fn from(name: &str) -> Self {
        Self::name(name)
    }
}

impl From<String> for ColumnSelector {
    fn from(name: String) -> Self {
        Self::Name(name)
    }
}

impl From<&String> for ColumnSelector {
    fn from(name: &String) -> Self {
        Self::Name(name.clone())
    }
}

impl From<&ColumnSelector> for ColumnSelector {
    fn from(selector: &Self) -> Self {
        selector.clone()
    }
}

/// A typed literal in the domain of a column.
///
/// [`FloatComparison`] determines how predicates compare NaNs. Every mode
/// treats both signs of zero as equal. Decimals carry their unscaled integer
/// value (`Int32`, `Int64`, or `Int128`) or big-endian `Bytes`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ScalarValue {
    /// A `BOOLEAN`.
    Bool(bool),
    /// An `INT32`, or a logical type stored as one.
    Int32(i32),
    /// An `INT64`, or a logical type stored as one.
    Int64(i64),
    /// A `FLOAT`.
    Float32(f32),
    /// A `DOUBLE`.
    Float64(f64),
    /// A decimal's unscaled value (or unsigned 64-bit integer value).
    Int128(i128),
    /// A `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY`.
    Bytes(Bytes),
    /// A timestamp measured in nanoseconds since the Unix epoch (`1970-01-01T00:00:00`).
    ///
    /// When `utc` is `true`, the literal is an instant matching UTC-adjusted
    /// `Timestamp(_, Some(_))` columns; when `false`, it is a civil wall-clock
    /// value matching `Timestamp(_, None)` columns. Converted to the target
    /// column's unit using exact Euclidean bound tightening during filter
    /// compilation.
    TimestampNanos {
        /// Nanoseconds relative to `1970-01-01T00:00:00`.
        nanos: i128,
        /// Whether this timestamp represents a UTC-adjusted instant.
        utc: bool,
    },
    /// A timestamp leap second strictly after `after_sec` and strictly before
    /// `after_sec + 1` seconds relative to `1970-01-01T00:00:00`.
    ///
    /// Parquet `TIMESTAMP` columns cannot store leap seconds, so equality
    /// predicates never match and ordered bounds tighten strictly between
    /// `after_sec` and `after_sec + 1` (while still checking `utc` against the
    /// column's UTC-adjustment flag).
    TimestampLeapSecond {
        /// Whole seconds relative to `1970-01-01T00:00:00` of the regular
        /// second immediately preceding the leap second.
        after_sec: i64,
        /// Whether this timestamp represents a UTC-adjusted instant.
        utc: bool,
    },
    /// A wall-clock time of day in nanoseconds since midnight (`0..86_400_000_000_000`).
    ///
    /// Converted to the target `Time32` / `Time64` column's unit using exact
    /// Euclidean bound tightening during filter compilation.
    TimeNanos(i64),
    /// A wall-clock leap second strictly after `after_sec` and strictly before
    /// `after_sec + 1` seconds since midnight.
    ///
    /// Parquet `TIME` columns cannot store leap seconds, so equality predicates
    /// never match and ordered bounds tighten strictly between `after_sec` and
    /// `after_sec + 1`.
    TimeLeapSecond {
        /// Whole seconds since midnight of the regular second immediately
        /// preceding the leap second (`0..86_400`).
        after_sec: i64,
    },
}

macro_rules! impl_from_scalar {
    ($($src:ty => |$v:ident| $expr:expr),+ $(,)?) => {$(
        impl From<$src> for ScalarValue {
            fn from($v: $src) -> Self {
                $expr
            }
        }
    )+};
}

impl_from_scalar!(
    bool    => |v| Self::Bool(v),
    i8      => |v| Self::Int32(i32::from(v)),
    i16     => |v| Self::Int32(i32::from(v)),
    i32     => |v| Self::Int32(v),
    u8      => |v| Self::Int32(i32::from(v)),
    u16     => |v| Self::Int32(i32::from(v)),
    i64     => |v| Self::Int64(v),
    u32     => |v| Self::Int64(i64::from(v)),
    u64     => |v| Self::Int128(i128::from(v)),
    i128    => |v| Self::Int128(v),
    f32     => |v| Self::Float32(v),
    f64     => |v| Self::Float64(v),
    &str    => |v| Self::Bytes(Bytes::copy_from_slice(v.as_bytes())),
    String  => |v| Self::Bytes(Bytes::from(v)),
    &[u8]   => |v| Self::Bytes(Bytes::copy_from_slice(v)),
    Vec<u8> => |v| Self::Bytes(Bytes::from(v)),
    Bytes   => |v| Self::Bytes(v),
);

impl<const N: usize> From<[u8; N]> for ScalarValue {
    fn from(value: [u8; N]) -> Self {
        Self::Bytes(Bytes::copy_from_slice(&value))
    }
}

impl<const N: usize> From<&[u8; N]> for ScalarValue {
    fn from(value: &[u8; N]) -> Self {
        Self::Bytes(Bytes::copy_from_slice(value))
    }
}

/// A structured single-column predicate understood by the reader across every
/// tier: metadata pruning (statistics, page index, bloom filters), dictionary
/// mask caching, and raw-buffer page offload.
///
/// A NULL value satisfies only [`Self::IsNull`] unless `null_allowed` is set.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum ValuePredicate {
    /// The value is NULL.
    IsNull,
    /// The value is not NULL.
    IsNotNull,
    /// The value equals this literal.
    Eq(ScalarValue),
    /// The value differs from this literal.
    NotEq(ScalarValue),
    /// The value lies between optional bounds; `true` makes a bound inclusive.
    Range {
        /// Optional lower bound and inclusivity flag.
        lower: Option<(ScalarValue, bool)>,
        /// Optional upper bound and inclusivity flag.
        upper: Option<(ScalarValue, bool)>,
    },
    /// The value belongs to this set.
    In(Arc<[ScalarValue]>),
    /// The value does not belong to this set.
    NotIn(Arc<[ScalarValue]>),
    /// The byte representation starts with this prefix.
    StartsWith(Bytes),
    /// The byte representation ends with this suffix.
    EndsWith(Bytes),
    /// The byte representation contains this substring.
    Contains(Bytes),
    /// The byte representation does not contain this substring.
    NotContains(Bytes),
    /// Matches (or, when `negated`, rejects) a SQL `LIKE` pattern where `%`
    /// matches zero or more elements, `_` matches one Unicode scalar value on
    /// UTF-8 columns or one byte on binary columns, and an optional `escape`
    /// byte quotes the following element.
    ///
    /// UTF-8 columns require an ASCII `escape` byte (`< 0x80`); binary columns
    /// accept any byte. A trailing `escape` byte matches itself literally.
    Like {
        /// Raw pattern bytes.
        pattern: Bytes,
        /// Optional escape byte (for example, `Some(b'\\')`).
        escape: Option<u8>,
        /// Whether the match result is inverted (`NOT LIKE`).
        negated: bool,
    },
    /// Bounding-box candidate predicate on a binary geospatial ISO WKB column
    /// (`GEOMETRY`, `GEOGRAPHY`, or `geoarrow.wkb`).
    ///
    /// Evaluates component-wise planar bounding boxes for `GEOMETRY` and
    /// fails closed on non-empty `GEOGRAPHY` lines and polygons, malformed WKB,
    /// and non-finite coordinates; see [`ColumnSelector::bbox_intersects`] for
    /// full semantics.
    BboxIntersects(BoundingBox),
}

/// Floating-point comparison and ordering policy for structured predicates
/// ([`ValuePredicate`]) on `Float16`, `Float32`, and `Float64` columns.
///
/// Governs predicate compilation, metadata pruning (row-group statistics,
/// page indexes, and bloom filters), page-level offload, and row-level
/// evaluation. Every mode treats `-0.0` and `+0.0` as equal (`-0.0 == +0.0`);
/// modes differ in how `NaN` values compare and order:
///
/// - [`Self::Ieee`] (default): IEEE 754 partial order where `NaN` is
///   unordered. `NaN` fails `=`, `<`, `<=`, `>`, `>=`, `IN`, and range
///   predicates, and passes `!=` and `NOT IN`.
/// - [`Self::TotalOrder`]: IEEE 754 `total_cmp` with `-0.0` normalized to
///   `+0.0`: `-NaN < -inf < ... < -0.0 == +0.0 < ... < +inf < +NaN`. Distinct
///   `NaN` sign bits and quiet/payload bit patterns remain distinct and
///   ordered by bit pattern.
/// - [`Self::NanGreatest`]: total order where all `NaN` values compare equal
///   regardless of sign or payload bits and strictly greater than `+inf`
///   (matching PostgreSQL, DuckDB, and Polars).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FloatComparison {
    /// IEEE 754 partial order (`-0.0 == +0.0`; `NaN` unordered).
    #[default]
    Ieee,
    /// IEEE 754 total order with `-0.0 == +0.0`
    /// (`-NaN < -inf < ... < -0.0 == +0.0 < ... < +inf < +NaN`, preserving
    /// distinct `NaN` sign and payload bits).
    TotalOrder,
    /// Total order with `-0.0 == +0.0` and all `NaN` values equal and strictly
    /// greater than `+inf`.
    NanGreatest,
}

/// Comparison rules for UTF-8 equality, membership, and ranges.
///
/// Binary columns and explicit pattern operations such as [`ValuePredicate::Like`]
/// keep their byte or pattern semantics in every mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Collation {
    /// Compare the original UTF-8 bytes in lexicographic order.
    #[default]
    Binary,
    /// Compare bytes after mapping ASCII `A` through `Z` to lowercase.
    /// All other bytes, including non-ASCII letters, remain unchanged.
    AsciiCaseInsensitive,
}

/// Comparison rules for a scan or a single predicate.
///
/// A predicate inherits each unspecified rule from the scan. Unspecified scan
/// defaults use [`FloatComparison::Ieee`] and [`Collation::Binary`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PredicateSemantics {
    float: Option<FloatComparison>,
    collation: Option<Collation>,
}

impl PredicateSemantics {
    /// Inherit all comparison rules.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            float: None,
            collation: None,
        }
    }

    /// Override floating-point comparisons.
    #[must_use]
    pub const fn with_float_comparison(mut self, mode: FloatComparison) -> Self {
        self.float = Some(mode);
        self
    }

    /// Override UTF-8 comparisons.
    #[must_use]
    pub const fn with_collation(mut self, collation: Collation) -> Self {
        self.collation = Some(collation);
        self
    }

    /// Fill in rules that this predicate inherits from the scan.
    #[must_use]
    pub const fn with_defaults(self, defaults: Self) -> Self {
        Self {
            float: match self.float {
                Some(v) => Some(v),
                None => defaults.float,
            },
            collation: match self.collation {
                Some(v) => Some(v),
                None => defaults.collation,
            },
        }
    }

    /// Floating-point comparison mode, falling back to [`FloatComparison::Ieee`].
    #[must_use]
    pub const fn float_comparison(self) -> FloatComparison {
        match self.float {
            Some(v) => v,
            None => FloatComparison::Ieee,
        }
    }

    /// UTF-8 collation, falling back to [`Collation::Binary`].
    #[must_use]
    pub const fn collation(self) -> Collation {
        match self.collation {
            Some(v) => v,
            None => Collation::Binary,
        }
    }
}

/// A single-column structured predicate built from a [`ColumnSelector`] or a
/// typed `par1-row` `Col` handle.
///
/// Converts directly into `par1_reader::ScanFilter` via `From` / `Into`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ColumnPredicate {
    /// Selected leaf column.
    pub column: ColumnSelector,
    /// Structured value predicate.
    pub predicate: ValuePredicate,
    /// Whether logically NULL rows also pass.
    pub null_allowed: bool,
    /// Comparison rules that override the scan defaults.
    pub semantics: PredicateSemantics,
}

impl ColumnPredicate {
    /// Creates a new predicate with `null_allowed = false` and inherited scan
    /// comparison defaults.
    #[must_use]
    pub const fn new(column: ColumnSelector, predicate: ValuePredicate) -> Self {
        Self {
            column,
            predicate,
            null_allowed: false,
            semantics: PredicateSemantics::new(),
        }
    }

    /// Allows logically NULL rows to pass this predicate.
    #[must_use]
    pub const fn or_null(self) -> Self {
        self.with_null_allowed(true)
    }

    /// Sets whether logically NULL rows also pass this predicate.
    #[must_use]
    pub const fn with_null_allowed(mut self, allowed: bool) -> Self {
        self.null_allowed = allowed;
        self
    }

    /// Replaces the comparison overrides for this condition.
    #[must_use]
    pub const fn with_semantics(mut self, semantics: PredicateSemantics) -> Self {
        self.semantics = semantics;
        self
    }

    /// Overrides floating-point comparisons for this condition.
    #[must_use]
    pub const fn with_float_comparison(mut self, mode: FloatComparison) -> Self {
        self.semantics = self.semantics.with_float_comparison(mode);
        self
    }

    /// Overrides UTF-8 comparisons for this condition.
    #[must_use]
    pub const fn with_collation(mut self, mode: Collation) -> Self {
        self.semantics = self.semantics.with_collation(mode);
        self
    }

    /// Supplies comparison defaults for rules that this condition has not
    /// already overridden.
    #[must_use]
    pub const fn with_default_semantics(mut self, defaults: PredicateSemantics) -> Self {
        self.semantics = self.semantics.with_defaults(defaults);
        self
    }

    /// Supplies a floating-point comparison mode default if this condition has
    /// not already overridden it.
    #[must_use]
    pub const fn with_default_float_comparison(self, mode: FloatComparison) -> Self {
        self.with_default_semantics(PredicateSemantics::new().with_float_comparison(mode))
    }

    /// Supplies a UTF-8 comparison mode default if this condition has not
    /// already overridden it.
    #[must_use]
    pub const fn with_default_collation(self, mode: Collation) -> Self {
        self.with_default_semantics(PredicateSemantics::new().with_collation(mode))
    }

    /// Combines this condition with `rhs` using logical `AND`.
    #[must_use]
    pub fn and(self, rhs: impl Into<FilterExpr>) -> FilterExpr {
        FilterExpr::from(self).and(rhs)
    }

    /// Combines this condition with `rhs` using logical `OR`.
    #[must_use]
    pub fn or(self, rhs: impl Into<FilterExpr>) -> FilterExpr {
        FilterExpr::from(self).or(rhs)
    }
}

impl Not for ColumnPredicate {
    type Output = FilterExpr;

    fn not(self) -> Self::Output {
        FilterExpr::negate(self)
    }
}

/// Internal AST representation of [`FilterExpr`] inspected by `par1-reader`.
#[doc(hidden)]
#[derive(Debug)]
#[non_exhaustive]
pub enum FilterExprNode {
    /// Three-valued constant: `Some(true)` (`TRUE`), `Some(false)` (`FALSE`),
    /// or `None` (`UNKNOWN`).
    Literal(Option<bool>),
    /// Conjunction (`AND`). Empty evaluates to `TRUE`.
    And(Vec<FilterExpr>),
    /// Disjunction (`OR`). Empty evaluates to `FALSE`.
    Or(Vec<FilterExpr>),
    /// Three-valued negation (`NOT`), preserving `UNKNOWN`.
    Not(Box<FilterExpr>),
    /// Single-column structured leaf predicate.
    Predicate(ColumnPredicate),
}

/// A boolean filter expression combining [`ColumnPredicate`] leaves with
/// `AND`, `OR`, and `NOT` under SQL three-valued logic.
///
/// Start with a single-column condition (such as `col("amount").ge(100_i64)`),
/// then combine conditions with [`Self::and`], [`Self::or`], [`Self::all`],
/// [`Self::any`], or `!`. A row passes a scan filter only when the full
/// expression evaluates to `TRUE`; both `FALSE` and `UNKNOWN` are excluded.
///
/// Cloning, comparing, formatting, updating comparison semantics, and dropping
/// deeply nested trees all use bounded stack space.
pub struct FilterExpr {
    node: FilterExprNode,
}

impl FilterExpr {
    /// Creates a three-valued boolean literal (`Some(true)` for `TRUE`,
    /// `Some(false)` for `FALSE`, `None` for `UNKNOWN`).
    #[must_use]
    pub const fn literal(value: Option<bool>) -> Self {
        Self {
            node: FilterExprNode::Literal(value),
        }
    }

    /// Creates an `UNKNOWN` three-valued literal.
    #[must_use]
    pub const fn unknown() -> Self {
        Self::literal(None)
    }

    /// Wraps a leaf [`ColumnPredicate`].
    #[must_use]
    pub const fn predicate(predicate: ColumnPredicate) -> Self {
        Self {
            node: FilterExprNode::Predicate(predicate),
        }
    }

    /// Creates a conjunction (`AND`) over `children`. An empty iterator yields
    /// an expression that evaluates to `TRUE`.
    #[must_use]
    pub fn all<I, T>(children: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<Self>,
    {
        Self {
            node: FilterExprNode::And(children.into_iter().map(Into::into).collect()),
        }
    }

    /// Creates a disjunction (`OR`) over `children`. An empty iterator yields
    /// an expression that evaluates to `FALSE`.
    #[must_use]
    pub fn any<I, T>(children: I) -> Self
    where
        I: IntoIterator<Item = T>,
        T: Into<Self>,
    {
        Self {
            node: FilterExprNode::Or(children.into_iter().map(Into::into).collect()),
        }
    }

    /// Creates a three-valued negation (`NOT`) of `expr`.
    #[must_use]
    pub fn negate(expr: impl Into<Self>) -> Self {
        Self {
            node: FilterExprNode::Not(Box::new(expr.into())),
        }
    }

    /// Combines `self` and `rhs` with logical `AND`, extending an existing
    /// left-hand conjunction in place.
    #[must_use]
    pub fn and(mut self, rhs: impl Into<Self>) -> Self {
        let rhs = rhs.into();
        if let FilterExprNode::And(children) = &mut self.node {
            children.push(rhs);
            return self;
        }
        Self {
            node: FilterExprNode::And(vec![self, rhs]),
        }
    }

    /// Combines `self` and `rhs` with logical `OR`, extending an existing
    /// left-hand disjunction in place.
    #[must_use]
    pub fn or(mut self, rhs: impl Into<Self>) -> Self {
        let rhs = rhs.into();
        if let FilterExprNode::Or(children) = &mut self.node {
            children.push(rhs);
            return self;
        }
        Self {
            node: FilterExprNode::Or(vec![self, rhs]),
        }
    }

    fn map_leaf_semantics(mut self, mut f: impl FnMut(&mut PredicateSemantics)) -> Self {
        match &mut self.node {
            FilterExprNode::Literal(_) => return self,
            FilterExprNode::Predicate(cond) => {
                f(&mut cond.semantics);
                return self;
            }
            _ => {}
        }
        let mut stack = vec![&mut self];
        while let Some(expr) = stack.pop() {
            match &mut expr.node {
                FilterExprNode::Predicate(cond) => f(&mut cond.semantics),
                FilterExprNode::And(children) | FilterExprNode::Or(children) => {
                    stack.extend(children.iter_mut());
                }
                FilterExprNode::Not(inner) => stack.push(inner.as_mut()),
                FilterExprNode::Literal(_) => {}
            }
        }
        self
    }

    /// Replaces the comparison overrides on every leaf condition under this
    /// expression, matching [`ColumnPredicate::with_semantics`].
    ///
    /// Use [`Self::with_default_semantics`] to preserve existing per-leaf
    /// overrides and fill only unspecified rules.
    #[must_use]
    pub fn with_semantics(self, semantics: PredicateSemantics) -> Self {
        self.map_leaf_semantics(|cur| *cur = semantics)
    }

    /// Overrides floating-point comparisons on every leaf condition under this
    /// expression while preserving each leaf's UTF-8 comparison override.
    ///
    /// Use [`Self::with_default_float_comparison`] to preserve existing
    /// per-leaf floating-point overrides.
    #[must_use]
    pub fn with_float_comparison(self, mode: FloatComparison) -> Self {
        self.map_leaf_semantics(|cur| *cur = cur.with_float_comparison(mode))
    }

    /// Overrides UTF-8 comparisons on every leaf condition under this
    /// expression while preserving each leaf's floating-point override.
    ///
    /// Use [`Self::with_default_collation`] to preserve existing
    /// per-leaf UTF-8 overrides.
    #[must_use]
    pub fn with_collation(self, mode: Collation) -> Self {
        self.map_leaf_semantics(|cur| *cur = cur.with_collation(mode))
    }

    /// Applies `defaults` to every leaf condition under this expression that
    /// has not already overridden the corresponding rule.
    #[must_use]
    pub fn with_default_semantics(self, defaults: PredicateSemantics) -> Self {
        self.map_leaf_semantics(|cur| *cur = cur.with_defaults(defaults))
    }

    /// Applies a floating-point comparison mode default to leaves under this
    /// expression that have not already overridden it.
    #[must_use]
    pub fn with_default_float_comparison(self, mode: FloatComparison) -> Self {
        self.with_default_semantics(PredicateSemantics::new().with_float_comparison(mode))
    }

    /// Applies a UTF-8 comparison mode default to leaves under this expression
    /// that have not already overridden it.
    #[must_use]
    pub fn with_default_collation(self, mode: Collation) -> Self {
        self.with_default_semantics(PredicateSemantics::new().with_collation(mode))
    }

    /// Returns the inner [`ColumnPredicate`] when this expression is a single
    /// leaf predicate rather than a literal or compound `AND`/`OR`/`NOT` tree.
    #[inline]
    #[must_use]
    pub const fn as_predicate(&self) -> Option<&ColumnPredicate> {
        match &self.node {
            FilterExprNode::Predicate(pred) => Some(pred),
            _ => None,
        }
    }

    /// Inspects the internal AST node (workspace-internal helper for
    /// `par1-reader`).
    #[doc(hidden)]
    #[inline]
    #[must_use]
    pub fn as_node(&self) -> &FilterExprNode {
        &self.node
    }
}

impl From<ColumnPredicate> for FilterExpr {
    fn from(predicate: ColumnPredicate) -> Self {
        Self::predicate(predicate)
    }
}

impl From<bool> for FilterExpr {
    fn from(value: bool) -> Self {
        Self::literal(Some(value))
    }
}

impl Not for FilterExpr {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self::negate(self)
    }
}

impl Clone for FilterExpr {
    fn clone(&self) -> Self {
        match &self.node {
            FilterExprNode::Literal(v) => return Self::literal(*v),
            FilterExprNode::Predicate(c) => return Self::predicate(c.clone()),
            _ => {}
        }

        enum Frame<'a> {
            Enter(&'a FilterExpr),
            BuildNot,
            BuildAnd(usize),
            BuildOr(usize),
        }

        let mut work = vec![Frame::Enter(self)];
        let mut out: Vec<Self> = Vec::new();
        while let Some(frame) = work.pop() {
            match frame {
                Frame::Enter(expr) => match &expr.node {
                    FilterExprNode::Literal(v) => out.push(Self::literal(*v)),
                    FilterExprNode::Predicate(c) => out.push(Self::predicate(c.clone())),
                    FilterExprNode::Not(inner) => {
                        work.push(Frame::BuildNot);
                        work.push(Frame::Enter(inner));
                    }
                    FilterExprNode::And(children) => {
                        work.push(Frame::BuildAnd(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter(child));
                        }
                    }
                    FilterExprNode::Or(children) => {
                        work.push(Frame::BuildOr(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter(child));
                        }
                    }
                },
                Frame::BuildNot => {
                    let inner = out.pop().expect("BuildNot expects child");
                    out.push(Self::negate(inner));
                }
                Frame::BuildAnd(n) => {
                    let start = out.len() - n;
                    let children = out.split_off(start);
                    out.push(Self {
                        node: FilterExprNode::And(children),
                    });
                }
                Frame::BuildOr(n) => {
                    let start = out.len() - n;
                    let children = out.split_off(start);
                    out.push(Self {
                        node: FilterExprNode::Or(children),
                    });
                }
            }
        }
        out.pop().expect("Clone produces root FilterExpr")
    }
}

impl PartialEq for FilterExpr {
    fn eq(&self, other: &Self) -> bool {
        match (&self.node, &other.node) {
            (FilterExprNode::Literal(a), FilterExprNode::Literal(b)) => return a == b,
            (FilterExprNode::Predicate(a), FilterExprNode::Predicate(b)) => return a == b,
            (FilterExprNode::Literal(_) | FilterExprNode::Predicate(_), _)
            | (_, FilterExprNode::Literal(_) | FilterExprNode::Predicate(_)) => return false,
            _ => {}
        }

        let mut stack = vec![(self, other)];
        while let Some((lhs, rhs)) = stack.pop() {
            match (&lhs.node, &rhs.node) {
                (FilterExprNode::Literal(a), FilterExprNode::Literal(b)) => {
                    if a != b {
                        return false;
                    }
                }
                (FilterExprNode::Predicate(a), FilterExprNode::Predicate(b)) => {
                    if a != b {
                        return false;
                    }
                }
                (FilterExprNode::Not(a), FilterExprNode::Not(b)) => {
                    stack.push((a.as_ref(), b.as_ref()));
                }
                (FilterExprNode::And(a), FilterExprNode::And(b))
                | (FilterExprNode::Or(a), FilterExprNode::Or(b)) => {
                    if a.len() != b.len() {
                        return false;
                    }
                    for (x, y) in a.iter().zip(b.iter()) {
                        stack.push((x, y));
                    }
                }
                _ => return false,
            }
        }
        true
    }
}

impl fmt::Debug for FilterExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const MAX_DEBUG_DEPTH: usize = 64;

        fn fmt_depth(expr: &FilterExpr, f: &mut fmt::Formatter<'_>, depth: usize) -> fmt::Result {
            if depth >= MAX_DEBUG_DEPTH {
                return f.write_str("...");
            }
            match &expr.node {
                FilterExprNode::Literal(Some(true)) => f.write_str("Literal(true)"),
                FilterExprNode::Literal(Some(false)) => f.write_str("Literal(false)"),
                FilterExprNode::Literal(None) => f.write_str("Literal(unknown)"),
                FilterExprNode::Predicate(pred) => f.debug_tuple("Predicate").field(pred).finish(),
                FilterExprNode::Not(inner) => {
                    struct DebugDepth<'a>(&'a FilterExpr, usize);
                    impl fmt::Debug for DebugDepth<'_> {
                        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                            fmt_depth(self.0, f, self.1)
                        }
                    }
                    f.debug_tuple("Not")
                        .field(&DebugDepth(inner, depth + 1))
                        .finish()
                }
                FilterExprNode::And(children) | FilterExprNode::Or(children) => {
                    struct DebugDepth<'a>(&'a FilterExpr, usize);
                    impl fmt::Debug for DebugDepth<'_> {
                        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                            fmt_depth(self.0, f, self.1)
                        }
                    }
                    let name = if matches!(expr.node, FilterExprNode::And(_)) {
                        "And"
                    } else {
                        "Or"
                    };
                    let mut tuple = f.debug_tuple(name);
                    for child in children {
                        tuple.field(&DebugDepth(child, depth + 1));
                    }
                    tuple.finish()
                }
            }
        }

        fmt_depth(self, f, 0)
    }
}

impl Drop for FilterExpr {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        match &mut self.node {
            FilterExprNode::And(children) | FilterExprNode::Or(children) => {
                stack.append(children);
            }
            FilterExprNode::Not(inner) => {
                stack.push(std::mem::replace(inner.as_mut(), Self::literal(None)));
            }
            FilterExprNode::Literal(_) | FilterExprNode::Predicate(_) => return,
        }
        while let Some(mut node) = stack.pop() {
            match &mut node.node {
                FilterExprNode::And(children) | FilterExprNode::Or(children) => {
                    stack.append(children);
                }
                FilterExprNode::Not(inner) => {
                    stack.push(std::mem::replace(inner.as_mut(), Self::literal(None)));
                }
                FilterExprNode::Literal(_) | FilterExprNode::Predicate(_) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn selector_constructors_and_from_impls() {
        assert_eq!(col("id"), ColumnSelector::Name("id".to_string()));
        assert_eq!(col(String::from("id")), ColumnSelector::name("id"));
        assert_eq!(
            ColumnSelector::path(["user", "name"]),
            ColumnSelector::Path(vec!["user".to_string(), "name".to_string()])
        );
        assert_eq!(ColumnSelector::field_id(7), ColumnSelector::FieldId(7));
        assert_eq!(ColumnSelector::leaf(3), ColumnSelector::Leaf(3));

        assert_eq!(
            ColumnSelector::from("a"),
            ColumnSelector::Name("a".to_string())
        );
        let owned = String::from("b");
        assert_eq!(
            ColumnSelector::from(&owned),
            ColumnSelector::Name("b".to_string())
        );
        assert_eq!(
            ColumnSelector::from(owned),
            ColumnSelector::Name("b".to_string())
        );
        let by_id = ColumnSelector::field_id(9);
        assert_eq!(ColumnSelector::from(&by_id), by_id);

        let mut set = HashSet::new();
        set.insert(col("id"));
        set.insert(ColumnSelector::path(["a", "b"]));
        set.insert(ColumnSelector::field_id(1));
        set.insert(ColumnSelector::leaf(0));
        assert!(set.contains(&ColumnSelector::name("id")));
        assert_eq!(set.len(), 4);
    }

    #[test]
    fn scalar_value_from_conversions() {
        assert_eq!(ScalarValue::from(true), ScalarValue::Bool(true));
        assert_eq!(ScalarValue::from(-1_i8), ScalarValue::Int32(-1));
        assert_eq!(ScalarValue::from(-2_i16), ScalarValue::Int32(-2));
        assert_eq!(ScalarValue::from(-3_i32), ScalarValue::Int32(-3));
        assert_eq!(ScalarValue::from(4_u8), ScalarValue::Int32(4));
        assert_eq!(ScalarValue::from(5_u16), ScalarValue::Int32(5));
        assert_eq!(ScalarValue::from(-6_i64), ScalarValue::Int64(-6));
        assert_eq!(
            ScalarValue::from(u32::MAX),
            ScalarValue::Int64(i64::from(u32::MAX))
        );
        assert_eq!(
            ScalarValue::from(u64::MAX),
            ScalarValue::Int128(i128::from(u64::MAX))
        );
        assert_eq!(ScalarValue::from(i128::MIN), ScalarValue::Int128(i128::MIN));
        assert_eq!(ScalarValue::from(1.25_f32), ScalarValue::Float32(1.25));
        assert_eq!(ScalarValue::from(2.5_f64), ScalarValue::Float64(2.5));
        assert_eq!(
            ScalarValue::from("hi"),
            ScalarValue::Bytes(Bytes::from_static(b"hi"))
        );
        assert_eq!(
            ScalarValue::from(String::from("hi")),
            ScalarValue::Bytes(Bytes::from_static(b"hi"))
        );
        assert_eq!(
            ScalarValue::from(b"raw".as_slice()),
            ScalarValue::Bytes(Bytes::from_static(b"raw"))
        );
        assert_eq!(
            ScalarValue::from(vec![1_u8, 2, 3]),
            ScalarValue::Bytes(Bytes::from_static(&[1, 2, 3]))
        );
        assert_eq!(
            ScalarValue::from(Bytes::from_static(b"buf")),
            ScalarValue::Bytes(Bytes::from_static(b"buf"))
        );
        let fixed = [7_u8, 6];
        assert_eq!(
            ScalarValue::from(&fixed),
            ScalarValue::Bytes(Bytes::from_static(&[7, 6]))
        );
        assert_eq!(
            ScalarValue::from(fixed),
            ScalarValue::Bytes(Bytes::from_static(&[7, 6]))
        );
    }

    #[test]
    fn fluent_comparison_and_null_predicates() {
        let c = col("age");
        assert_eq!(
            c.is_null(),
            ColumnPredicate::new(c.clone(), ValuePredicate::IsNull)
        );
        assert_eq!(
            c.is_not_null(),
            ColumnPredicate::new(c.clone(), ValuePredicate::IsNotNull)
        );
        assert_eq!(
            c.eq(21_i32),
            ColumnPredicate::new(c.clone(), ValuePredicate::Eq(ScalarValue::Int32(21)))
        );
        assert_eq!(
            c.ne(21_i32),
            ColumnPredicate::new(c.clone(), ValuePredicate::NotEq(ScalarValue::Int32(21)))
        );
        assert_eq!(
            c.lt(10_i64),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int64(10), false)),
                }
            )
        );
        assert_eq!(
            c.le(10_i64),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int64(10), true)),
                }
            )
        );
        assert_eq!(
            c.gt(10_i64),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int64(10), false)),
                    upper: None,
                }
            )
        );
        assert_eq!(
            c.ge(10_i64),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int64(10), true)),
                    upper: None,
                }
            )
        );
        assert_eq!(
            c.between(10_i32, 20_i32),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(10), true)),
                    upper: Some((ScalarValue::Int32(20), true)),
                }
            )
        );
        assert_eq!(
            c.is_in([1_i32, 2, 3]),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::In(Arc::from([
                    ScalarValue::Int32(1),
                    ScalarValue::Int32(2),
                    ScalarValue::Int32(3),
                ]))
            )
        );
        assert_eq!(
            col("tag").not_in(["a", "b"]),
            ColumnPredicate::new(
                col("tag"),
                ValuePredicate::NotIn(Arc::from([
                    ScalarValue::Bytes(Bytes::from_static(b"a")),
                    ScalarValue::Bytes(Bytes::from_static(b"b")),
                ]))
            )
        );

        let strict = c.eq(21_i32);
        assert!(!strict.null_allowed);
        let nullable = strict.or_null();
        assert!(nullable.null_allowed);
        assert_eq!(nullable.column, c);
        assert_eq!(
            nullable.predicate,
            ValuePredicate::Eq(ScalarValue::Int32(21))
        );

        assert_eq!(
            ColumnSelector::leaf(2).gt(0_i64),
            ColumnPredicate::new(
                ColumnSelector::Leaf(2),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int64(0), false)),
                    upper: None,
                }
            )
        );
    }

    #[test]
    fn in_range_handles_all_rust_range_bounds() {
        let c = col("x");
        assert_eq!(
            c.in_range(10_i32..20),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(10), true)),
                    upper: Some((ScalarValue::Int32(20), false)),
                }
            )
        );
        assert_eq!(
            c.in_range(10_i32..=20),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(10), true)),
                    upper: Some((ScalarValue::Int32(20), true)),
                }
            )
        );
        assert_eq!(
            c.in_range(10_i32..),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(10), true)),
                    upper: None,
                }
            )
        );
        assert_eq!(
            c.in_range(..20_i32),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int32(20), false)),
                }
            )
        );
        assert_eq!(
            c.in_range(..=20_i32),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Int32(20), true)),
                }
            )
        );
        assert_eq!(
            c.in_range::<i32>(..),
            ColumnPredicate::new(
                c.clone(),
                ValuePredicate::Range {
                    lower: None,
                    upper: None,
                }
            )
        );
        assert_eq!(
            c.in_range((Bound::Excluded(10_i32), Bound::Excluded(20_i32))),
            ColumnPredicate::new(
                c,
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int32(10), false)),
                    upper: Some((ScalarValue::Int32(20), false)),
                }
            )
        );
    }

    #[test]
    fn fluent_bytes_and_like_predicates() {
        let s = col("name");
        assert_eq!(
            s.starts_with("pre"),
            ColumnPredicate::new(
                s.clone(),
                ValuePredicate::StartsWith(Bytes::from_static(b"pre"))
            )
        );
        assert_eq!(
            s.ends_with(b"suf"),
            ColumnPredicate::new(
                s.clone(),
                ValuePredicate::EndsWith(Bytes::from_static(b"suf"))
            )
        );
        assert_eq!(
            s.contains("mid"),
            ColumnPredicate::new(
                s.clone(),
                ValuePredicate::Contains(Bytes::from_static(b"mid"))
            )
        );
        assert_eq!(
            s.not_contains("bad"),
            ColumnPredicate::new(
                s.clone(),
                ValuePredicate::NotContains(Bytes::from_static(b"bad"))
            )
        );
        assert_eq!(
            s.like("a%b_"),
            ColumnPredicate::new(
                s.clone(),
                ValuePredicate::Like {
                    pattern: Bytes::from_static(b"a%b_"),
                    escape: None,
                    negated: false,
                }
            )
        );
        assert_eq!(
            s.not_like("a%b_"),
            ColumnPredicate::new(
                s.clone(),
                ValuePredicate::Like {
                    pattern: Bytes::from_static(b"a%b_"),
                    escape: None,
                    negated: true,
                }
            )
        );
        assert_eq!(
            s.like_escape(r"100\%", b'\\'),
            ColumnPredicate::new(
                s.clone(),
                ValuePredicate::Like {
                    pattern: Bytes::from_static(br"100\%"),
                    escape: Some(b'\\'),
                    negated: false,
                }
            )
        );
        assert_eq!(
            s.not_like_escape(r"100\_%", b'\\'),
            ColumnPredicate::new(
                s,
                ValuePredicate::Like {
                    pattern: Bytes::from_static(br"100\_%"),
                    escape: Some(b'\\'),
                    negated: true,
                }
            )
        );
    }

    #[test]
    fn virtual_column_selectors_and_fluent_conditions() {
        assert_eq!(row_number(), ColumnSelector::RowNumber);
        assert_eq!(ColumnSelector::row_number(), ColumnSelector::RowNumber);
        assert_eq!(row_group_index(), ColumnSelector::RowGroupIndex);
        assert_eq!(
            ColumnSelector::row_group_index(),
            ColumnSelector::RowGroupIndex
        );

        // Explicit virtual selectors are distinct from physical column names.
        let mut set = HashSet::new();
        set.insert(row_number());
        set.insert(row_group_index());
        set.insert(col("row_number"));
        set.insert(col("row_group_index"));
        assert_eq!(set.len(), 4);

        assert_eq!(
            row_number().between(100_i64, 199_i64),
            ColumnPredicate::new(
                ColumnSelector::RowNumber,
                ValuePredicate::Range {
                    lower: Some((ScalarValue::Int64(100), true)),
                    upper: Some((ScalarValue::Int64(199), true)),
                }
            )
        );
        assert_eq!(
            row_group_index().is_in([0_i64, 2_i64]),
            ColumnPredicate::new(
                ColumnSelector::RowGroupIndex,
                ValuePredicate::In(Arc::from([ScalarValue::Int64(0), ScalarValue::Int64(2)]))
            )
        );
        assert_eq!(
            row_number().is_null().or_null(),
            ColumnPredicate::new(ColumnSelector::RowNumber, ValuePredicate::IsNull)
                .with_null_allowed(true)
        );
        assert_eq!(
            row_group_index().is_not_null(),
            ColumnPredicate::new(ColumnSelector::RowGroupIndex, ValuePredicate::IsNotNull)
        );
    }

    #[test]
    fn fluent_bbox_intersects_predicate() {
        let bbox = BoundingBox::new(-10.0, 10.0, -5.0, 5.0).with_z_range(0.0, 100.0);
        let cond = col("geom").bbox_intersects(bbox);
        assert_eq!(
            cond,
            ColumnPredicate::new(col("geom"), ValuePredicate::BboxIntersects(bbox))
        );
        assert!(!cond.null_allowed);
        let nullable = cond.or_null();
        assert!(nullable.null_allowed);
        assert_eq!(nullable.predicate, ValuePredicate::BboxIntersects(bbox));
    }

    #[test]
    fn filter_expr_combinators_literals_and_semantics() {
        let kr = col("country").eq("KR").and(col("amount").ge(100_i64));
        let jp = col("country").eq("JP").and(col("amount").ge(200_i64));
        let combined = kr.or(jp).and(!col("cancelled").eq(true));

        let expected = FilterExpr::all([
            FilterExpr::any([
                FilterExpr::all([col("country").eq("KR"), col("amount").ge(100_i64)]),
                FilterExpr::all([col("country").eq("JP"), col("amount").ge(200_i64)]),
            ]),
            FilterExpr::negate(col("cancelled").eq(true)),
        ]);
        assert_eq!(combined, expected);
        assert_eq!(combined.clone(), expected);

        // Chained `.and()` / `.or()` flattens left-associative calls.
        let chained = col("a")
            .eq(1_i32)
            .and(col("b").eq(2_i32))
            .and(col("c").eq(3_i32));
        assert_eq!(
            chained,
            FilterExpr::all([col("a").eq(1_i32), col("b").eq(2_i32), col("c").eq(3_i32)])
        );
        let chained_or = col("a")
            .eq(1_i32)
            .or(col("b").eq(2_i32))
            .or(col("c").eq(3_i32));
        assert_eq!(
            chained_or,
            FilterExpr::any([col("a").eq(1_i32), col("b").eq(2_i32), col("c").eq(3_i32)])
        );

        // Three-valued literals.
        assert_eq!(FilterExpr::from(true), FilterExpr::literal(Some(true)));
        assert_eq!(FilterExpr::from(false), FilterExpr::literal(Some(false)));
        assert_eq!(FilterExpr::unknown(), FilterExpr::literal(None));
        assert_ne!(FilterExpr::from(false), FilterExpr::unknown());

        // `with_default_*` preserves explicit leaf overrides.
        let inner = col("name")
            .eq("seoul")
            .with_collation(Collation::AsciiCaseInsensitive);
        let scoped = inner
            .clone()
            .and(col("city").eq("Busan"))
            .and(col("score").gt(0.0_f64))
            .with_default_collation(Collation::Binary)
            .with_default_float_comparison(FloatComparison::NanGreatest);

        let FilterExprNode::And(children) = scoped.as_node() else {
            panic!("expected And");
        };
        assert_eq!(children.len(), 3);
        let FilterExprNode::Predicate(c0) = children[0].as_node() else {
            panic!("expected leaf 0");
        };
        assert_eq!(c0.semantics.collation(), Collation::AsciiCaseInsensitive);
        assert_eq!(
            c0.semantics.float_comparison(),
            FloatComparison::NanGreatest
        );
        let FilterExprNode::Predicate(c1) = children[1].as_node() else {
            panic!("expected leaf 1");
        };
        assert_eq!(c1.semantics.collation(), Collation::Binary);
        assert_eq!(
            c1.semantics.float_comparison(),
            FloatComparison::NanGreatest
        );

        // `with_*` overrides leaf rules symmetrically with `ColumnPredicate`.
        let overridden = inner
            .and(
                col("score")
                    .gt(0.0_f64)
                    .with_float_comparison(FloatComparison::Ieee),
            )
            .with_float_comparison(FloatComparison::TotalOrder);
        let FilterExprNode::And(ov_children) = overridden.as_node() else {
            panic!("expected And");
        };
        let FilterExprNode::Predicate(ov0) = ov_children[0].as_node() else {
            panic!("expected leaf 0");
        };
        assert_eq!(ov0.semantics.collation(), Collation::AsciiCaseInsensitive);
        assert_eq!(
            ov0.semantics.float_comparison(),
            FloatComparison::TotalOrder
        );
        let FilterExprNode::Predicate(ov1) = ov_children[1].as_node() else {
            panic!("expected leaf 1");
        };
        assert_eq!(
            ov1.semantics.float_comparison(),
            FloatComparison::TotalOrder
        );
    }

    #[test]
    fn filter_expr_deep_tree_clone_eq_debug_and_drop_are_stack_safe() {
        let mut expr = FilterExpr::from(col("id").eq(1_i64));
        for _ in 0..10_000 {
            expr = !expr;
        }
        let cloned = expr.clone();
        assert_eq!(expr, cloned);
        let dbg = format!("{expr:?}");
        assert!(dbg.contains("..."));
        drop(cloned);
        drop(expr);
    }
}
