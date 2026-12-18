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

use crate::ParquetListElement;
use crate::pred::{ColFilter, ColumnPred, ColumnTarget, ScalarValue};

/// Internal target specification backing [`Col`] and [`OpaqueCol`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum TargetSpec {
    Path(Vec<String>),
    FieldId(i32),
}

/// A compile-time typed handle to a Parquet leaf column (`max_rep == 0`).
///
/// Generated on `<Struct>Cols` by `T::cols()`. Predicate methods build
/// [`ColFilter`] values whose literal types are checked against `T` at compile
/// time via [`IntoColScalar`], and convert directly into
/// `par1_reader::Filter`.
///
/// # NULL semantics
///
/// Every comparison and pattern method (`eq`, `ne`, `lt`, `le`, `gt`, `ge`,
/// `between`, `in_range`, `is_in`, `not_in`, `starts_with`, `ends_with`,
/// `contains`, `not_contains`, `like`, `not_like`) follows SQL three-valued
/// logic and excludes NULL rows (`null_allowed = false`). Chain
/// [`ColFilter::or_null`] to allow NULL rows to match as well, or use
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
/// [`ParquetEnumStr`]; with the `uuid`, `jiff`, or `chrono` features enabled,
/// handles also accept `uuid::Uuid` and temporal values by value or reference.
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
    spec: TargetSpec,
    _ty: PhantomData<fn() -> T>,
}

impl<T> Clone for Col<T> {
    fn clone(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            _ty: PhantomData,
        }
    }
}

impl<T> fmt::Debug for Col<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Col").field("spec", &self.spec).finish()
    }
}

impl<T> Col<T> {
    /// Creates a handle referencing a column by Parquet path segments.
    #[must_use]
    pub fn from_path(path: Vec<String>) -> Self {
        Self {
            spec: TargetSpec::Path(path),
            _ty: PhantomData,
        }
    }

    /// Creates a handle referencing a column by Parquet `field_id`.
    #[must_use]
    pub fn from_field_id(field_id: i32) -> Self {
        Self {
            spec: TargetSpec::FieldId(field_id),
            _ty: PhantomData,
        }
    }

    /// Returns the Parquet path segments if addressed by path.
    #[must_use]
    pub fn path(&self) -> Option<&[String]> {
        match &self.spec {
            TargetSpec::Path(p) => Some(p),
            TargetSpec::FieldId(_) => None,
        }
    }

    /// Returns the Parquet `field_id` if addressed by id.
    #[must_use]
    pub fn field_id(&self) -> Option<i32> {
        match &self.spec {
            TargetSpec::FieldId(id) => Some(*id),
            TargetSpec::Path(_) => None,
        }
    }

    /// Converts this column handle into a [`ColumnTarget`].
    #[must_use]
    pub fn target(&self) -> ColumnTarget {
        match &self.spec {
            TargetSpec::FieldId(id) => ColumnTarget::FieldId(*id),
            TargetSpec::Path(path) if path.len() == 1 => ColumnTarget::Name(path[0].clone()),
            TargetSpec::Path(path) => ColumnTarget::Path(path.clone()),
        }
    }

    fn pred(&self, pred: ColumnPred) -> ColFilter {
        ColFilter::new(self.target(), pred)
    }

    /// Matches rows where this column is NULL.
    #[must_use]
    pub fn is_null(&self) -> ColFilter {
        self.pred(ColumnPred::IsNull)
    }

    /// Matches rows where this column is not NULL.
    #[must_use]
    pub fn is_not_null(&self) -> ColFilter {
        self.pred(ColumnPred::IsNotNull)
    }

    /// Matches rows equal to `value`.
    #[must_use]
    pub fn eq(&self, value: impl IntoColScalar<T>) -> ColFilter {
        self.pred(ColumnPred::Eq(value.into_scalar()))
    }

    /// Matches rows not equal to `value`.
    #[must_use]
    pub fn ne(&self, value: impl IntoColScalar<T>) -> ColFilter {
        self.pred(ColumnPred::NotEq(value.into_scalar()))
    }

    /// Matches rows strictly less than `value`.
    #[must_use]
    pub fn lt(&self, value: impl IntoColScalar<T>) -> ColFilter {
        self.pred(ColumnPred::Range {
            lower: None,
            upper: Some((value.into_scalar(), false)),
        })
    }

    /// Matches rows less than or equal to `value`.
    #[must_use]
    pub fn le(&self, value: impl IntoColScalar<T>) -> ColFilter {
        self.pred(ColumnPred::Range {
            lower: None,
            upper: Some((value.into_scalar(), true)),
        })
    }

    /// Matches rows strictly greater than `value`.
    #[must_use]
    pub fn gt(&self, value: impl IntoColScalar<T>) -> ColFilter {
        self.pred(ColumnPred::Range {
            lower: Some((value.into_scalar(), false)),
            upper: None,
        })
    }

    /// Matches rows greater than or equal to `value`.
    #[must_use]
    pub fn ge(&self, value: impl IntoColScalar<T>) -> ColFilter {
        self.pred(ColumnPred::Range {
            lower: Some((value.into_scalar(), true)),
            upper: None,
        })
    }

    /// Matches rows in the inclusive range `[low, high]`.
    #[must_use]
    pub fn between(&self, low: impl IntoColScalar<T>, high: impl IntoColScalar<T>) -> ColFilter {
        self.pred(ColumnPred::Range {
            lower: Some((low.into_scalar(), true)),
            upper: Some((high.into_scalar(), true)),
        })
    }

    /// Matches rows falling within a standard Rust range (`a..b`, `a..=b`,
    /// `a..`, `..b`, `..=b`, `..`).
    #[must_use]
    pub fn in_range<V>(&self, range: impl RangeBounds<V>) -> ColFilter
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
        self.pred(ColumnPred::Range { lower, upper })
    }

    /// Matches rows belonging to `values`.
    #[must_use]
    pub fn is_in<V>(&self, values: impl IntoIterator<Item = V>) -> ColFilter
    where
        V: IntoColScalar<T>,
    {
        let vals: Arc<[ScalarValue]> = values.into_iter().map(IntoColScalar::into_scalar).collect();
        self.pred(ColumnPred::In(vals))
    }

    /// Matches rows not belonging to `values`.
    #[must_use]
    pub fn not_in<V>(&self, values: impl IntoIterator<Item = V>) -> ColFilter
    where
        V: IntoColScalar<T>,
    {
        let vals: Arc<[ScalarValue]> = values.into_iter().map(IntoColScalar::into_scalar).collect();
        self.pred(ColumnPred::NotIn(vals))
    }
}

impl<T: BytesColType> Col<T> {
    /// Matches rows whose bytes start with `prefix`.
    #[must_use]
    pub fn starts_with(&self, prefix: impl AsRef<[u8]>) -> ColFilter {
        self.pred(ColumnPred::StartsWith(Bytes::copy_from_slice(
            prefix.as_ref(),
        )))
    }

    /// Matches rows whose bytes end with `suffix`.
    #[must_use]
    pub fn ends_with(&self, suffix: impl AsRef<[u8]>) -> ColFilter {
        self.pred(ColumnPred::EndsWith(Bytes::copy_from_slice(
            suffix.as_ref(),
        )))
    }

    /// Matches rows whose bytes contain `needle`.
    #[must_use]
    pub fn contains(&self, needle: impl AsRef<[u8]>) -> ColFilter {
        self.pred(ColumnPred::Contains(Bytes::copy_from_slice(
            needle.as_ref(),
        )))
    }

    /// Matches rows whose bytes do not contain `needle`.
    #[must_use]
    pub fn not_contains(&self, needle: impl AsRef<[u8]>) -> ColFilter {
        self.pred(ColumnPred::NotContains(Bytes::copy_from_slice(
            needle.as_ref(),
        )))
    }

    /// Matches rows matching SQL `LIKE` `pattern` (`%` for zero or more
    /// elements, `_` for one Unicode scalar value on UTF-8 or one byte on
    /// binary, with no escape character).
    #[must_use]
    pub fn like(&self, pattern: impl AsRef<[u8]>) -> ColFilter {
        self.pred(ColumnPred::Like {
            pattern: Bytes::copy_from_slice(pattern.as_ref()),
            escape: None,
            negated: false,
        })
    }

    /// Matches rows not matching SQL `LIKE` `pattern` (`%` for zero or more
    /// elements, `_` for one Unicode scalar value on UTF-8 or one byte on
    /// binary, with no escape character).
    #[must_use]
    pub fn not_like(&self, pattern: impl AsRef<[u8]>) -> ColFilter {
        self.pred(ColumnPred::Like {
            pattern: Bytes::copy_from_slice(pattern.as_ref()),
            escape: None,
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
    spec: TargetSpec,
}

impl OpaqueCol {
    /// Creates an opaque handle referencing a column path.
    #[must_use]
    pub fn from_path(path: Vec<String>) -> Self {
        Self {
            spec: TargetSpec::Path(path),
        }
    }

    /// Creates an opaque handle referencing a Parquet `field_id`.
    #[must_use]
    pub fn from_field_id(field_id: i32) -> Self {
        Self {
            spec: TargetSpec::FieldId(field_id),
        }
    }

    /// Returns the Parquet path segments if addressed by path.
    #[must_use]
    pub fn path(&self) -> Option<&[String]> {
        match &self.spec {
            TargetSpec::Path(p) => Some(p),
            TargetSpec::FieldId(_) => None,
        }
    }

    /// Returns the Parquet `field_id` if addressed by id.
    #[must_use]
    pub fn field_id(&self) -> Option<i32> {
        match &self.spec {
            TargetSpec::FieldId(id) => Some(*id),
            TargetSpec::Path(_) => None,
        }
    }
}

/// Maps a Rust field type to the handle type exposed on `<Struct>Cols`.
///
/// - Primitives, strings (`String`, `&str`), binary buffers (`Vec<u8>`,
///   `&[u8]`, `bytes::Bytes`, `[u8; N]`), derived unit enums, and enabled
///   `uuid::Uuid` / `jiff` / `chrono` types resolve to [`Col`].
/// - Derived nested named structs resolve to their generated `<Inner>Cols`.
/// - `Option<T>` and `#[parquet(transparent)]` tuple structs delegate to their
///   inner type's `Handle`.
/// - Lists (`Vec<T>`, `&[T]` for `T: ParquetListElement`) and maps
///   (`BTreeMap`, `HashMap`) resolve to [`OpaqueCol`].
pub trait ParquetFieldCol {
    /// Handle type placed in `<Struct>Cols`.
    type Handle;

    /// Builds a handle given the field's full Parquet path and optional
    /// `field_id`.
    fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle;
}

pub(crate) fn leaf_col<T>(path: Vec<String>, field_id: Option<i32>) -> Col<T> {
    match field_id {
        Some(id) => Col::from_field_id(id),
        None => Col::from_path(path),
    }
}

macro_rules! impl_scalar_field_col {
    ($($ty:ty => $handle:ty),+ $(,)?) => {$(
        impl ParquetFieldCol for $ty {
            type Handle = Col<$handle>;

            fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
                leaf_col(path, field_id)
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

    fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
        leaf_col(path, field_id)
    }
}

impl<T: ParquetFieldCol> ParquetFieldCol for Option<T> {
    type Handle = T::Handle;

    fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
        T::make_handle(path, field_id)
    }
}

impl<T: ParquetListElement> ParquetFieldCol for Vec<T> {
    type Handle = OpaqueCol;

    fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
        match field_id {
            Some(id) => OpaqueCol::from_field_id(id),
            None => OpaqueCol::from_path(path),
        }
    }
}

impl<T: ParquetListElement> ParquetFieldCol for &[T] {
    type Handle = OpaqueCol;

    fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
        match field_id {
            Some(id) => OpaqueCol::from_field_id(id),
            None => OpaqueCol::from_path(path),
        }
    }
}

impl<K, V> ParquetFieldCol for BTreeMap<K, V> {
    type Handle = OpaqueCol;

    fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
        match field_id {
            Some(id) => OpaqueCol::from_field_id(id),
            None => OpaqueCol::from_path(path),
        }
    }
}

impl<K, V, S> ParquetFieldCol for HashMap<K, V, S> {
    type Handle = OpaqueCol;

    fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
        match field_id {
            Some(id) => OpaqueCol::from_field_id(id),
            None => OpaqueCol::from_path(path),
        }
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
