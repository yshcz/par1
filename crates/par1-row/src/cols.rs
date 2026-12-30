//! Typed column handles returned by `T::cols()` on derived structs.
//!
//! Scalars and unit enums map to [`Col<T>`], nested structs map to their own
//! handle struct (supporting dot access), `Option<T>` delegates to `T`, and
//! lists or maps map to [`OpaqueCol`].

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::marker::PhantomData;
use std::ops::{Bound, RangeBounds};
use std::sync::Arc;

use bytes::Bytes;
use par1_format::F16;
use par1_format::geospatial::BoundingBox;

use crate::ParquetListElement;
use crate::pred::{ColumnPredicate, ColumnSelector, ColumnStep, ScalarValue, ValuePredicate};

/// Internal column key backing [`Col`] and [`OpaqueCol`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum FieldKey {
    Path(Vec<String>),
    FieldId(i32),
    Steps(Vec<ColumnStep>),
}

impl FieldKey {
    fn from_steps(steps: Vec<ColumnStep>) -> Self {
        if steps.iter().all(|s| s.field_id.is_none()) {
            return Self::Path(steps.into_iter().map(|s| s.name).collect());
        }
        Self::Steps(steps)
    }

    fn path(&self) -> Option<&[String]> {
        match self {
            Self::Path(p) => Some(p),
            Self::FieldId(_) | Self::Steps(_) => None,
        }
    }

    fn field_id(&self) -> Option<i32> {
        match self {
            Self::FieldId(id) => Some(*id),
            Self::Steps(steps) => steps.last()?.field_id,
            Self::Path(_) => None,
        }
    }

    fn steps(&self) -> Option<&[ColumnStep]> {
        match self {
            Self::Steps(steps) => Some(steps),
            Self::Path(_) | Self::FieldId(_) => None,
        }
    }

    fn selector(&self) -> ColumnSelector {
        match self {
            Self::FieldId(id) => ColumnSelector::FieldId(*id),
            Self::Path(path) if path.len() == 1 => ColumnSelector::Name(path[0].clone()),
            Self::Path(path) => ColumnSelector::Path(path.clone()),
            Self::Steps(steps) => ColumnSelector::Steps(steps.clone()),
        }
    }
}

/// A compile-time typed handle to a Parquet leaf column (`max_rep == 0`).
///
/// Generated on `<Struct>Cols` by `T::cols()`. ValuePredicate methods build
/// [`ColumnPredicate`] values whose literal types are checked against `T` at
/// compile time via [`IntoColScalar`], and convert directly into
/// `par1_reader::ScanFilter`.
///
/// # NULL semantics
///
/// Every comparison and pattern method (`eq`, `ne`, `lt`, `le`, `gt`, `ge`,
/// `between`, `in_range`, `is_in`, `not_in`, `starts_with`, `ends_with`,
/// `contains`, `not_contains`, `like`, `not_like`, `like_escape`,
/// `not_like_escape`) follows SQL three-valued
/// logic and excludes NULL rows (`null_allowed = false`). Chain
/// [`ColumnPredicate::or_null`] to allow NULL rows to match as well, or use
/// [`Self::is_null`] and [`Self::is_not_null`].
///
/// # String, byte, and typed literals
///
/// When `T: `[`BytesColType`] (strings, byte slices, fixed-width byte arrays,
/// and derived unit enums), `Col<T>` also exposes prefix, suffix, substring,
/// and SQL `LIKE` predicates. [`Self::like`] and [`Self::not_like`] treat `%`
/// as zero or more elements and `_` as one Unicode scalar value (UTF-8) or one
/// byte (binary) with no escape character (`escape: None`).
///
/// Derived unit enums accept enum values and references directly via
/// [`ParquetEnumStr`]; `#[parquet(float16)]` fields expose [`Col<F16>`]
/// accepting [`F16`], raw binary16 `u16` bits, `f32`, and `f64` literals; with
/// the `uuid`, `jiff`, or `chrono` features enabled, handles also accept
/// `uuid::Uuid` and temporal values by value or reference.
///
/// # Example
///
/// ```
/// # #[cfg(feature = "derive")]
/// # fn main() {
/// use par1_row::ParquetRow;
///
/// #[derive(ParquetRow)]
/// #[parquet(crate = "par1_row")]
/// struct User {
///     #[parquet(field_id = 1)]
///     id: i64,
///     name: Option<String>,
/// }
///
/// let c = User::cols();
/// let by_id = c.id.between(10, 20);
/// let by_name = c.name.starts_with("A").or_null();
///
/// assert_eq!(c.id.field_id(), Some(1));
/// assert_eq!(c.name.path(), Some(&["name".to_string()][..]));
/// assert!(!by_id.null_allowed);
/// assert!(by_name.null_allowed);
/// # }
/// # #[cfg(not(feature = "derive"))]
/// # fn main() {}
/// ```
pub struct Col<T> {
    key: FieldKey,
    _ty: PhantomData<fn() -> T>,
}

impl<T> Clone for Col<T> {
    fn clone(&self) -> Self {
        Self {
            key: self.key.clone(),
            _ty: PhantomData,
        }
    }
}

impl<T> fmt::Debug for Col<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Col").field("key", &self.key).finish()
    }
}

impl<T> Col<T> {
    /// Creates a handle referencing a column by Parquet path segments.
    #[must_use]
    pub fn from_path(path: Vec<String>) -> Self {
        Self {
            key: FieldKey::Path(path),
            _ty: PhantomData,
        }
    }

    /// Creates a handle referencing a column by Parquet `field_id`.
    #[must_use]
    pub fn from_field_id(field_id: i32) -> Self {
        Self {
            key: FieldKey::FieldId(field_id),
            _ty: PhantomData,
        }
    }

    /// Creates a handle referencing a column by step-by-step path segments and
    /// per-level `field_id`s.
    #[must_use]
    pub fn from_steps(steps: Vec<ColumnStep>) -> Self {
        Self {
            key: FieldKey::from_steps(steps),
            _ty: PhantomData,
        }
    }

    /// Returns the Parquet path segments if addressed purely by name path.
    #[must_use]
    pub fn path(&self) -> Option<&[String]> {
        self.key.path()
    }

    /// Returns the leaf's Parquet `field_id` if one is configured.
    #[must_use]
    pub fn field_id(&self) -> Option<i32> {
        self.key.field_id()
    }

    /// Returns the step-by-step path if addressed via `field_id` steps.
    #[must_use]
    pub fn steps(&self) -> Option<&[ColumnStep]> {
        self.key.steps()
    }

    /// Converts this column handle into a [`ColumnSelector`].
    #[must_use]
    pub fn selector(&self) -> ColumnSelector {
        self.key.selector()
    }

    fn pred(&self, pred: ValuePredicate) -> ColumnPredicate {
        ColumnPredicate::new(self.selector(), pred)
    }

    /// Matches rows where this column is NULL.
    #[must_use]
    pub fn is_null(&self) -> ColumnPredicate {
        self.pred(ValuePredicate::IsNull)
    }

    /// Matches rows where this column is not NULL.
    #[must_use]
    pub fn is_not_null(&self) -> ColumnPredicate {
        self.pred(ValuePredicate::IsNotNull)
    }

    /// Matches rows equal to `value`.
    #[must_use]
    pub fn eq(&self, value: impl IntoColScalar<T>) -> ColumnPredicate {
        self.pred(ValuePredicate::Eq(value.into_scalar()))
    }

    /// Matches rows not equal to `value`.
    #[must_use]
    pub fn ne(&self, value: impl IntoColScalar<T>) -> ColumnPredicate {
        self.pred(ValuePredicate::NotEq(value.into_scalar()))
    }

    /// Matches rows strictly less than `value`.
    #[must_use]
    pub fn lt(&self, value: impl IntoColScalar<T>) -> ColumnPredicate {
        self.pred(ValuePredicate::Range {
            lower: None,
            upper: Some((value.into_scalar(), false)),
        })
    }

    /// Matches rows less than or equal to `value`.
    #[must_use]
    pub fn le(&self, value: impl IntoColScalar<T>) -> ColumnPredicate {
        self.pred(ValuePredicate::Range {
            lower: None,
            upper: Some((value.into_scalar(), true)),
        })
    }

    /// Matches rows strictly greater than `value`.
    #[must_use]
    pub fn gt(&self, value: impl IntoColScalar<T>) -> ColumnPredicate {
        self.pred(ValuePredicate::Range {
            lower: Some((value.into_scalar(), false)),
            upper: None,
        })
    }

    /// Matches rows greater than or equal to `value`.
    #[must_use]
    pub fn ge(&self, value: impl IntoColScalar<T>) -> ColumnPredicate {
        self.pred(ValuePredicate::Range {
            lower: Some((value.into_scalar(), true)),
            upper: None,
        })
    }

    /// Matches rows in the inclusive range `[low, high]`.
    #[must_use]
    pub fn between(
        &self,
        low: impl IntoColScalar<T>,
        high: impl IntoColScalar<T>,
    ) -> ColumnPredicate {
        self.pred(ValuePredicate::Range {
            lower: Some((low.into_scalar(), true)),
            upper: Some((high.into_scalar(), true)),
        })
    }

    /// Matches rows falling within a standard Rust range (`a..b`, `a..=b`,
    /// `a..`, `..b`, `..=b`, `..`).
    #[must_use]
    pub fn in_range<V>(&self, range: impl RangeBounds<V>) -> ColumnPredicate
    where
        V: IntoColScalar<T> + Clone,
    {
        let lower = match range.start_bound() {
            Bound::Included(v) => Some((v.clone().into_scalar(), true)),
            Bound::Excluded(v) => Some((v.clone().into_scalar(), false)),
            Bound::Unbounded => None,
        };
        let upper = match range.end_bound() {
            Bound::Included(v) => Some((v.clone().into_scalar(), true)),
            Bound::Excluded(v) => Some((v.clone().into_scalar(), false)),
            Bound::Unbounded => None,
        };
        self.pred(ValuePredicate::Range { lower, upper })
    }

    /// Matches rows belonging to `values`.
    #[must_use]
    pub fn is_in<V>(&self, values: impl IntoIterator<Item = V>) -> ColumnPredicate
    where
        V: IntoColScalar<T>,
    {
        let vals: Arc<[ScalarValue]> = values.into_iter().map(IntoColScalar::into_scalar).collect();
        self.pred(ValuePredicate::In(vals))
    }

    /// Matches rows not belonging to `values`.
    #[must_use]
    pub fn not_in<V>(&self, values: impl IntoIterator<Item = V>) -> ColumnPredicate
    where
        V: IntoColScalar<T>,
    {
        let vals: Arc<[ScalarValue]> = values.into_iter().map(IntoColScalar::into_scalar).collect();
        self.pred(ValuePredicate::NotIn(vals))
    }
}

impl<T> From<&Col<T>> for ColumnSelector {
    fn from(col: &Col<T>) -> Self {
        col.selector()
    }
}

impl<T> From<Col<T>> for ColumnSelector {
    fn from(col: Col<T>) -> Self {
        col.selector()
    }
}

impl<T: BytesColType> Col<T> {
    /// Matches rows whose bytes start with `prefix`.
    #[must_use]
    pub fn starts_with(&self, prefix: impl AsRef<[u8]>) -> ColumnPredicate {
        self.pred(ValuePredicate::StartsWith(Bytes::copy_from_slice(
            prefix.as_ref(),
        )))
    }

    /// Matches rows whose bytes end with `suffix`.
    #[must_use]
    pub fn ends_with(&self, suffix: impl AsRef<[u8]>) -> ColumnPredicate {
        self.pred(ValuePredicate::EndsWith(Bytes::copy_from_slice(
            suffix.as_ref(),
        )))
    }

    /// Matches rows whose bytes contain `needle`.
    #[must_use]
    pub fn contains(&self, needle: impl AsRef<[u8]>) -> ColumnPredicate {
        self.pred(ValuePredicate::Contains(Bytes::copy_from_slice(
            needle.as_ref(),
        )))
    }

    /// Matches rows whose bytes do not contain `needle`.
    #[must_use]
    pub fn not_contains(&self, needle: impl AsRef<[u8]>) -> ColumnPredicate {
        self.pred(ValuePredicate::NotContains(Bytes::copy_from_slice(
            needle.as_ref(),
        )))
    }

    /// Matches rows matching SQL `LIKE` `pattern` (`%` for zero or more
    /// elements, `_` for one Unicode scalar value on UTF-8 or one byte on
    /// binary, with no escape character).
    #[must_use]
    pub fn like(&self, pattern: impl AsRef<[u8]>) -> ColumnPredicate {
        self.pred(ValuePredicate::Like {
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
        self.pred(ValuePredicate::Like {
            pattern: Bytes::copy_from_slice(pattern.as_ref()),
            escape: None,
            negated: true,
        })
    }

    /// Matches rows matching SQL `LIKE` `pattern` using `escape` to quote the
    /// following pattern element.
    #[must_use]
    pub fn like_escape(&self, pattern: impl AsRef<[u8]>, escape: u8) -> ColumnPredicate {
        self.pred(ValuePredicate::Like {
            pattern: Bytes::copy_from_slice(pattern.as_ref()),
            escape: Some(escape),
            negated: false,
        })
    }

    /// Matches rows not matching SQL `LIKE` `pattern` using `escape` to quote
    /// the following pattern element.
    #[must_use]
    pub fn not_like_escape(&self, pattern: impl AsRef<[u8]>, escape: u8) -> ColumnPredicate {
        self.pred(ValuePredicate::Like {
            pattern: Bytes::copy_from_slice(pattern.as_ref()),
            escape: Some(escape),
            negated: true,
        })
    }
}

/// Handle for a repeated or non-scalar column (`Vec<T>`, `&[T]` where
/// `T: ParquetListElement`, `HashMap`, `BTreeMap`) where single-column leaf
/// predicates do not apply.
///
/// Retains the column's Parquet path or `field_id` for inspection via
/// [`Self::path`] and [`Self::field_id`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpaqueCol {
    key: FieldKey,
}

impl OpaqueCol {
    /// Creates an opaque handle referencing a column path.
    #[must_use]
    pub fn from_path(path: Vec<String>) -> Self {
        Self {
            key: FieldKey::Path(path),
        }
    }

    /// Creates an opaque handle referencing a Parquet `field_id`.
    #[must_use]
    pub fn from_field_id(field_id: i32) -> Self {
        Self {
            key: FieldKey::FieldId(field_id),
        }
    }

    /// Creates an opaque handle referencing a column by step-by-step path
    /// segments and per-level `field_id`s.
    #[must_use]
    pub fn from_steps(steps: Vec<ColumnStep>) -> Self {
        Self {
            key: FieldKey::from_steps(steps),
        }
    }

    /// Returns the Parquet path segments if addressed purely by name path.
    #[must_use]
    pub fn path(&self) -> Option<&[String]> {
        self.key.path()
    }

    /// Returns the column's Parquet `field_id` if one is configured.
    #[must_use]
    pub fn field_id(&self) -> Option<i32> {
        self.key.field_id()
    }

    /// Returns the step-by-step path if addressed via `field_id` steps.
    #[must_use]
    pub fn steps(&self) -> Option<&[ColumnStep]> {
        self.key.steps()
    }

    /// Converts this opaque column handle into a [`ColumnSelector`].
    #[must_use]
    pub fn selector(&self) -> ColumnSelector {
        self.key.selector()
    }
}

impl From<&OpaqueCol> for ColumnSelector {
    fn from(col: &OpaqueCol) -> Self {
        col.selector()
    }
}

impl From<OpaqueCol> for ColumnSelector {
    fn from(col: OpaqueCol) -> Self {
        col.selector()
    }
}

/// A compile-time typed handle to a Parquet geospatial leaf column
/// (`GEOMETRY` or `GEOGRAPHY`, `max_rep == 0`).
///
/// Generated on `<Struct>Cols` by `T::cols()` for [`crate::Geometry`],
/// [`crate::Geography`], and byte fields annotated with
/// `#[parquet(geometry)]` or `#[parquet(geography)]`. Exposes null checks and
/// bounding-box intersection predicates without byte-order comparisons or
/// string pattern operations:
///
/// ```compile_fail
/// use par1_row::GeospatialCol;
///
/// let col = GeospatialCol::from_path(vec!["geom".into()]);
/// let _ = col.eq(b"wkb".as_slice());
/// ```
///
/// ```compile_fail
/// use par1_row::GeospatialCol;
///
/// let col = GeospatialCol::from_path(vec!["geom".into()]);
/// let _ = col.like(b"%");
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeospatialCol {
    key: FieldKey,
}

impl GeospatialCol {
    /// Creates a handle referencing a geospatial column by Parquet path
    /// segments.
    #[must_use]
    pub fn from_path(path: Vec<String>) -> Self {
        Self {
            key: FieldKey::Path(path),
        }
    }

    /// Creates a handle referencing a geospatial column by Parquet `field_id`.
    #[must_use]
    pub fn from_field_id(field_id: i32) -> Self {
        Self {
            key: FieldKey::FieldId(field_id),
        }
    }

    /// Creates a handle referencing a geospatial column by step-by-step path
    /// segments and per-level `field_id`s.
    #[must_use]
    pub fn from_steps(steps: Vec<ColumnStep>) -> Self {
        Self {
            key: FieldKey::from_steps(steps),
        }
    }

    /// Returns the Parquet path segments if addressed purely by name path.
    #[must_use]
    pub fn path(&self) -> Option<&[String]> {
        self.key.path()
    }

    /// Returns the leaf's Parquet `field_id` if one is configured.
    #[must_use]
    pub fn field_id(&self) -> Option<i32> {
        self.key.field_id()
    }

    /// Returns the step-by-step path if addressed via `field_id` steps.
    #[must_use]
    pub fn steps(&self) -> Option<&[ColumnStep]> {
        self.key.steps()
    }

    /// Converts this column handle into a [`ColumnSelector`].
    #[must_use]
    pub fn selector(&self) -> ColumnSelector {
        self.key.selector()
    }

    /// Matches rows where this column is NULL.
    #[must_use]
    pub fn is_null(&self) -> ColumnPredicate {
        ColumnPredicate::new(self.selector(), ValuePredicate::IsNull)
    }

    /// Matches rows where this column is not NULL.
    #[must_use]
    pub fn is_not_null(&self) -> ColumnPredicate {
        ColumnPredicate::new(self.selector(), ValuePredicate::IsNotNull)
    }

    /// Matches rows whose WKB geometry or geography bounding box may intersect
    /// `bbox` (evaluated in the column's CRS, using planar or geodesic
    /// semantics according to the column's geospatial type).
    #[must_use]
    pub fn bbox_intersects(&self, bbox: BoundingBox) -> ColumnPredicate {
        self.selector().bbox_intersects(bbox)
    }
}

impl From<&GeospatialCol> for ColumnSelector {
    fn from(col: &GeospatialCol) -> Self {
        col.selector()
    }
}

impl From<GeospatialCol> for ColumnSelector {
    fn from(col: GeospatialCol) -> Self {
        col.selector()
    }
}

/// Maps a Rust field type to the handle type exposed on `<Struct>Cols`.
///
/// - Primitives, strings (`String`, `&str`), binary buffers (`Vec<u8>`,
///   `&[u8]`, `bytes::Bytes`, `[u8; N]`), derived unit enums, and enabled
///   `uuid::Uuid` / `jiff` / `chrono` types resolve to [`Col`].
/// - Geospatial wrappers ([`crate::Geometry`], [`crate::Geography`]) and
///   fields annotated with `#[parquet(geometry)]` or `#[parquet(geography)]`
///   resolve to [`GeospatialCol`].
/// - Derived nested named structs resolve to their generated `<Inner>Cols`.
/// - `Option<T>` and `#[parquet(transparent)]` tuple structs delegate to their
///   inner type's `Handle`.
/// - Lists (`Vec<T>`, `&[T]` for `T: ParquetListElement`) and maps
///   (`BTreeMap`, `HashMap`) resolve to [`OpaqueCol`].
pub trait ParquetFieldCol {
    /// Handle type placed in `<Struct>Cols`.
    type Handle;

    /// Builds a handle given the field's step-by-step Parquet path and
    /// per-level `field_id`s from the root struct.
    fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle;
}

pub(crate) fn leaf_col<T>(steps: Vec<ColumnStep>) -> Col<T> {
    Col::from_steps(steps)
}

macro_rules! impl_scalar_field_col {
    ($($ty:ty => $handle:ty),+ $(,)?) => {$(
        impl ParquetFieldCol for $ty {
            type Handle = Col<$handle>;

            fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle {
                leaf_col(steps)
            }
        }
    )+};
}

impl_scalar_field_col!(
    bool    => bool,
    i8      => i8,
    i16     => i16,
    i32     => i32,
    i64     => i64,
    u8      => u8,
    u16     => u16,
    u32     => u32,
    u64     => u64,
    i128    => i128,
    F16     => F16,
    f32     => f32,
    f64     => f64,
    String  => String,
    &str    => String,
    Vec<u8> => Vec<u8>,
    &[u8]   => Vec<u8>,
    Bytes   => Vec<u8>,
);

impl<const N: usize> ParquetFieldCol for [u8; N] {
    type Handle = Col<[u8; N]>;

    fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle {
        leaf_col(steps)
    }
}

impl<T: ParquetFieldCol> ParquetFieldCol for Option<T> {
    type Handle = T::Handle;

    fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle {
        T::make_handle(steps)
    }
}

impl<T: ParquetListElement> ParquetFieldCol for Vec<T> {
    type Handle = OpaqueCol;

    fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle {
        OpaqueCol::from_steps(steps)
    }
}

impl<T: ParquetListElement> ParquetFieldCol for &[T] {
    type Handle = OpaqueCol;

    fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle {
        OpaqueCol::from_steps(steps)
    }
}

impl<K, V> ParquetFieldCol for BTreeMap<K, V> {
    type Handle = OpaqueCol;

    fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle {
        OpaqueCol::from_steps(steps)
    }
}

impl<K, V, S> ParquetFieldCol for HashMap<K, V, S> {
    type Handle = OpaqueCol;

    fn make_handle(steps: Vec<ColumnStep>) -> Self::Handle {
        OpaqueCol::from_steps(steps)
    }
}

/// Marker trait for string and byte column types supporting prefix, suffix,
/// substring, and SQL `LIKE` predicates on [`Col`].
///
/// Implemented for `String`, `Vec<u8>`, `[u8; N]`, and derived unit enums
/// (`&str` resolves to `Col<String>`, while `&[u8]` and `bytes::Bytes` resolve
/// to `Col<Vec<u8>>`). Omitted for `uuid::Uuid`.
pub trait BytesColType {}
impl BytesColType for String {}
impl BytesColType for Vec<u8> {}
impl<const N: usize> BytesColType for [u8; N] {}

/// Converts a Rust literal into a [`ScalarValue`] compatible with column type
/// `ColTy`.
pub trait IntoColScalar<ColTy> {
    /// Converts `self` into a [`ScalarValue`].
    fn into_scalar(self) -> ScalarValue;
}

macro_rules! impl_scalar_conv {
    ($($src:ty => $col:ty : |$v:ident| $expr:expr),+ $(,)?) => {$(
        impl IntoColScalar<$col> for $src {
            fn into_scalar(self) -> ScalarValue {
                let $v = self;
                $expr
            }
        }
    )+};
}

impl_scalar_conv!(
    bool    => bool    : |v| ScalarValue::Bool(v),
    i8      => i8      : |v| ScalarValue::Int32(i32::from(v)),
    i16     => i16     : |v| ScalarValue::Int32(i32::from(v)),
    i32     => i32     : |v| ScalarValue::Int32(v),
    i64     => i64     : |v| ScalarValue::Int64(v),
    u8      => u8      : |v| ScalarValue::Int32(i32::from(v)),
    u16     => u16     : |v| ScalarValue::Int32(i32::from(v)),
    u32     => u32     : |v| ScalarValue::Int64(i64::from(v)),
    u64     => u64     : |v| ScalarValue::Int128(i128::from(v)),
    i128    => i128    : |v| ScalarValue::Int128(v),
    F16     => F16     : |v| ScalarValue::Bytes(Bytes::copy_from_slice(&v.to_le_bytes())),
    &F16    => F16     : |v| ScalarValue::Bytes(Bytes::copy_from_slice(&v.to_le_bytes())),
    u16     => F16     : |v| ScalarValue::Bytes(Bytes::copy_from_slice(&v.to_le_bytes())),
    f32     => F16     : |v| ScalarValue::Float32(v),
    f64     => F16     : |v| ScalarValue::Float64(v),
    f32     => f32     : |v| ScalarValue::Float32(v),
    f64     => f64     : |v| ScalarValue::Float64(v),
    &str    => String  : |v| ScalarValue::Bytes(Bytes::copy_from_slice(v.as_bytes())),
    String  => String  : |v| ScalarValue::Bytes(Bytes::from(v)),
    &[u8]   => Vec<u8> : |v| ScalarValue::Bytes(Bytes::copy_from_slice(v)),
    Vec<u8> => Vec<u8> : |v| ScalarValue::Bytes(Bytes::from(v)),
    Bytes   => Vec<u8> : |v| ScalarValue::Bytes(v),
);

/// Implemented automatically for derived unit enums so `Col<MyEnum>` accepts
/// `MyEnum` and `&MyEnum` directly in typed predicates.
pub trait ParquetEnumStr {
    /// Wire string representation of this enum variant.
    fn as_str(&self) -> &str;
}

impl<E: ParquetEnumStr> IntoColScalar<E> for E {
    fn into_scalar(self) -> ScalarValue {
        ScalarValue::Bytes(Bytes::copy_from_slice(self.as_str().as_bytes()))
    }
}

impl<E: ParquetEnumStr> IntoColScalar<E> for &E {
    fn into_scalar(self) -> ScalarValue {
        ScalarValue::Bytes(Bytes::copy_from_slice(self.as_str().as_bytes()))
    }
}

impl<const N: usize> IntoColScalar<[u8; N]> for [u8; N] {
    fn into_scalar(self) -> ScalarValue {
        ScalarValue::Bytes(Bytes::copy_from_slice(&self))
    }
}

impl<const N: usize> IntoColScalar<[u8; N]> for &[u8; N] {
    fn into_scalar(self) -> ScalarValue {
        ScalarValue::Bytes(Bytes::copy_from_slice(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float16_col_converts_f16_bits_and_floats_to_float_scalars() {
        let c: Col<F16> = Col::from_path(vec!["val".to_string()]);
        let one_bits: u16 = 0x3c00;
        let one_f16 = F16::from_bits(one_bits);
        let one_ref: &F16 = &one_f16;
        let expected_le = ScalarValue::Bytes(Bytes::copy_from_slice(&one_bits.to_le_bytes()));

        assert_eq!(
            c.eq(one_f16).predicate,
            ValuePredicate::Eq(expected_le.clone())
        );
        assert_eq!(
            c.eq(one_ref).predicate,
            ValuePredicate::Eq(expected_le.clone())
        );
        assert_eq!(
            c.eq(one_bits).predicate,
            ValuePredicate::Eq(expected_le.clone())
        );
        // Unsuffixed integer infers to u16 (the sole integer impl for F16).
        assert_eq!(c.eq(0x3c00).predicate, ValuePredicate::Eq(expected_le));
        assert_eq!(
            c.gt(1.5_f32).predicate,
            ValuePredicate::Range {
                lower: Some((ScalarValue::Float32(1.5), false)),
                upper: None,
            }
        );
        assert_eq!(
            c.le(-2.0_f64).predicate,
            ValuePredicate::Range {
                lower: None,
                upper: Some((ScalarValue::Float64(-2.0), true)),
            }
        );
        // Unsuffixed float falls back to f64.
        assert_eq!(
            c.eq(1.0).predicate,
            ValuePredicate::Eq(ScalarValue::Float64(1.0))
        );
    }
}
