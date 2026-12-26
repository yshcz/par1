//! Logical batch schemas and Parquet-to-batch field mapping trees.
//!
//! [`IrType`], [`IrField`], [`IrSchema`], and the temporal and interval unit
//! enums describe the logical shape of a batch, while physical buffer layouts
//! live in [`crate::column`]. [`ParquetField`] pairs each batch node with the
//! definition and repetition levels used during decoding and nested assembly,
//! and [`LeafLookup`] resolves leaves of a
//! [`par1_format::schema::SchemaDescriptor`] by path or Parquet field id.
//!
//! [`ir_to_parquet_schema`] converts an [`IrSchema`] into a Parquet schema for
//! writing, and [`read`] maps Parquet metadata (with optional caller-supplied
//! or embedded schema hints) back into [`ParquetField`] trees. External
//! adapters such as `par1-arrow` translate between these schema types and
//! their own representations.
//!
//! # Example
//!
//! ```
//! use par1_ir::schema::read::{ReadSchemaOptions, parquet_to_schema};
//! use par1_ir::schema::{IrField, IrSchema, IrType, ir_to_parquet_schema};
//!
//! let schema = IrSchema::new(vec![
//!     IrField::new("id", IrType::Int64, false),
//!     IrField::new("name", IrType::Utf8, true),
//! ]);
//! let parquet = ir_to_parquet_schema(&schema, false, None)?;
//! let mapped = parquet_to_schema(&parquet, None, &ReadSchemaOptions::default(), None)?;
//!
//! assert_eq!(mapped.schema().as_ref(), &schema);
//! assert_eq!(mapped.leaf_for_path(&["name"]), Some(1));
//! # Ok::<(), par1_format::errors::ParquetError>(())
//! ```

pub mod read;
mod write;

pub use crate::geospatial::{GeospatialKind, GeospatialRef, GeospatialType};
pub use write::{decimal_length_from_precision, ir_to_parquet_schema, validate_map_key_type};

use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use crate::scalar::{DayTime, Int256, MonthDayNano};
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{SchemaDescriptor, SchemaType};
use par1_format::types::{EdgeInterpolationAlgorithm, GeographyType, GeometryType};

/// The metadata key whose integer value is a Parquet field id.
pub const PARQUET_FIELD_ID_META_KEY: &str = "PARQUET:field_id";

/// The field metadata key indicating whether a `TIME` column is UTC-adjusted.
pub const ADJUSTED_TO_UTC_META_KEY: &str = "adjusted_to_utc";

/// Returns whether field `metadata` marks a Parquet `TIME` column as
/// UTC-adjusted (`LogicalType::Time { is_adjusted_to_utc: true }`).
///
/// Absence returns `false`. Explicit `"false"` (ASCII case-insensitive,
/// trimmed) or `"0"` returns `false`; any other value — including the empty
/// string `""`, `"true"`, or `"1"` — returns `true` to preserve `arrow-rs`'s
/// presence-based convention.
#[must_use]
pub fn time_adjusted_to_utc(metadata: &BTreeMap<String, String>) -> bool {
    let Some(value) = metadata.get(ADJUSTED_TO_UTC_META_KEY) else {
        return false;
    };
    let trimmed = value.trim();
    !(trimmed.eq_ignore_ascii_case("false") || trimmed == "0")
}

/// Maximum nesting depth of a mapped Parquet schema group hierarchy.
pub const MAX_NESTING_DEPTH: usize = 256;

/// Maximum nesting depth permitted when lowering or validating a type tree.
///
/// A mapped Parquet group can contribute both a list or map wrapper and a
/// struct entry field, so twice [`MAX_NESTING_DEPTH`] plus two frames leaves
/// headroom for valid mapped trees while bounding arbitrary caller inputs.
pub const MAX_TYPE_DEPTH: usize = 2 * MAX_NESTING_DEPTH + 2;

/// Base-2 logarithm of `align_of::<T>()`.
#[inline]
#[must_use]
pub const fn align_log2_of<T>() -> u8 {
    align_of::<T>().trailing_zeros() as u8
}

/// Supported integer key widths for dictionary-encoded columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DictKey {
    /// Signed 8-bit integer keys.
    I8,
    /// Signed 16-bit integer keys.
    I16,
    /// Signed 32-bit integer keys.
    I32,
    /// Signed 64-bit integer keys.
    I64,
    /// Unsigned 8-bit integer keys.
    U8,
    /// Unsigned 16-bit integer keys.
    U16,
    /// Unsigned 32-bit integer keys.
    U32,
    /// Unsigned 64-bit integer keys.
    U64,
}

impl DictKey {
    /// Returns the corresponding integer [`IrType`].
    #[inline]
    #[must_use]
    pub const fn to_ir_type(self) -> IrType {
        match self {
            Self::I8 => IrType::Int8,
            Self::I16 => IrType::Int16,
            Self::I32 => IrType::Int32,
            Self::I64 => IrType::Int64,
            Self::U8 => IrType::UInt8,
            Self::U16 => IrType::UInt16,
            Self::U32 => IrType::UInt32,
            Self::U64 => IrType::UInt64,
        }
    }

    /// Width of one key element in bytes.
    #[inline]
    #[must_use]
    pub const fn byte_width(self) -> u32 {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 => 4,
            Self::I64 | Self::U64 => 8,
        }
    }

    /// Base-2 logarithm of the native alignment of this key type.
    #[inline]
    #[must_use]
    pub const fn align_log2(self) -> u8 {
        match self {
            Self::I8 | Self::U8 => align_log2_of::<i8>(),
            Self::I16 | Self::U16 => align_log2_of::<i16>(),
            Self::I32 | Self::U32 => align_log2_of::<i32>(),
            Self::I64 | Self::U64 => align_log2_of::<i64>(),
        }
    }
}

impl fmt::Display for DictKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::I8 => "Int8",
            Self::I16 => "Int16",
            Self::I32 => "Int32",
            Self::I64 => "Int64",
            Self::U8 => "UInt8",
            Self::U16 => "UInt16",
            Self::U32 => "UInt32",
            Self::U64 => "UInt64",
        })
    }
}

/// Metadata describing a map field's entry struct, key field, value field, and
/// key ordering.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct IrMap {
    /// Name of the map's synthetic entry struct field (commonly `"entries"`).
    pub entries_name: Box<str>,
    /// Metadata attached to the entry struct field.
    pub entries_meta: BTreeMap<String, String>,
    /// Map key field.
    pub key: IrField,
    /// Map value field.
    pub value: IrField,
    /// Whether entries within each map value are declared sorted by key.
    pub sorted: bool,
}

impl IrMap {
    /// Creates an [`IrMap`] with empty entry metadata.
    #[must_use]
    pub fn new(
        entries_name: impl Into<Box<str>>,
        key: IrField,
        value: IrField,
        sorted: bool,
    ) -> Self {
        Self {
            entries_name: entries_name.into(),
            entries_meta: BTreeMap::new(),
            key,
            value,
            sorted,
        }
    }

    /// Materializes the synthetic non-nullable entry struct [`IrField`].
    #[must_use]
    pub fn entries_field(&self) -> IrField {
        IrField::new(
            self.entries_name.as_ref(),
            IrType::Struct(vec![self.key.clone(), self.value.clone()].into_boxed_slice()),
            false,
        )
        .with_metadata(self.entries_meta.clone())
    }

    /// Attaches `metadata` to the synthetic entry struct field.
    #[must_use]
    pub fn with_entries_meta(mut self, metadata: BTreeMap<String, String>) -> Self {
        self.entries_meta = metadata;
        self
    }
}

/// Returns `(byte_width, align_log2)` for fixed-width leaf [`IrType`] variants,
/// or `None` for non-fixed types.
#[inline]
#[must_use]
pub const fn fixed_layout_of(ty: &IrType) -> Option<(u32, u8)> {
    match ty {
        IrType::Int8 | IrType::UInt8 => Some((1, align_log2_of::<i8>())),
        IrType::Int16 | IrType::UInt16 | IrType::Float16 => Some((2, align_log2_of::<i16>())),
        IrType::Int32
        | IrType::UInt32
        | IrType::Float32
        | IrType::Date32
        | IrType::Time32(_)
        | IrType::Interval(IntervalUnit::YearMonth)
        | IrType::Decimal32(_, _) => Some((4, align_log2_of::<i32>())),
        IrType::Int64
        | IrType::UInt64
        | IrType::Float64
        | IrType::Timestamp(_, _)
        | IrType::Date64
        | IrType::Time64(_)
        | IrType::Duration(_)
        | IrType::Decimal64(_, _) => Some((8, align_log2_of::<i64>())),
        IrType::Interval(IntervalUnit::DayTime) => Some((8, align_log2_of::<DayTime>())),
        IrType::Interval(IntervalUnit::MonthDayNano) => Some((16, align_log2_of::<MonthDayNano>())),
        IrType::Decimal128(_, _) => Some((16, align_log2_of::<i128>())),
        IrType::Decimal256(_, _) => Some((32, align_log2_of::<Int256>())),
        IrType::Uuid => Some((16, 0)),
        IrType::FixedSizeBinary(width) => Some((*width, 0)),
        _ => None,
    }
}

/// The unit of a timestamp, a time, or a duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeUnit {
    /// Seconds.
    Second,
    /// Milliseconds.
    Millisecond,
    /// Microseconds.
    Microsecond,
    /// Nanoseconds.
    Nanosecond,
}

impl fmt::Display for TimeUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Second => "Second",
            Self::Millisecond => "Millisecond",
            Self::Microsecond => "Microsecond",
            Self::Nanosecond => "Nanosecond",
        };
        f.write_str(name)
    }
}

/// Variable-width binary buffer layout shared by plain binary, `GEOMETRY`,
/// and `GEOGRAPHY` columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryLayout {
    /// 32-bit signed offsets (`IrData::Binary`).
    Binary,
    /// 64-bit signed offsets (`IrData::LargeBinary`).
    LargeBinary,
    /// 16-byte inline-or-referenced byte views (`IrData::BinaryView`).
    BinaryView,
}

impl BinaryLayout {
    /// Returns the plain (non-geospatial) binary [`IrType`] using this layout.
    #[inline]
    #[must_use]
    pub const fn to_plain_ir_type(self) -> IrType {
        match self {
            Self::Binary => IrType::Binary,
            Self::LargeBinary => IrType::LargeBinary,
            Self::BinaryView => IrType::BinaryView,
        }
    }

    /// Returns the UTF-8 string [`IrType`] matching this layout.
    #[inline]
    #[must_use]
    pub const fn to_utf8_ir_type(self) -> IrType {
        match self {
            Self::Binary => IrType::Utf8,
            Self::LargeBinary => IrType::LargeUtf8,
            Self::BinaryView => IrType::Utf8View,
        }
    }
}

impl fmt::Display for BinaryLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Binary => "Binary",
            Self::LargeBinary => "LargeBinary",
            Self::BinaryView => "BinaryView",
        })
    }
}

/// The unit of an interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntervalUnit {
    /// A number of months.
    YearMonth,
    /// A number of days and milliseconds.
    DayTime,
    /// A number of months, days, and nanoseconds.
    MonthDayNano,
}

impl fmt::Display for IntervalUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::YearMonth => "YearMonth",
            Self::DayTime => "DayTime",
            Self::MonthDayNano => "MonthDayNano",
        };
        f.write_str(name)
    }
}

/// The logical type of a batch field.
///
/// The variants mirror `arrow_schema::DataType` and distinguish nominal types
/// that share a physical representation (such as `Int32`, `Date32`, and
/// `Decimal32`). Physical column buffers live in [`crate::column::IrData`],
/// and [`crate::IrBatch::try_new`] checks that each column's storage matches
/// its field's `IrType`.
///
/// Deeply nested trees (`List`, `Struct`, `Map`, `Dict`) clone and drop
/// iteratively so untrusted inputs cannot overflow the call stack. Use
/// [`fixed_layout_of`] to query the `(byte_width, align_log2)` of fixed-width
/// leaf variants.
#[derive(Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IrType {
    /// No values, only nulls.
    Null,
    /// A boolean.
    Boolean,
    /// A signed 8-bit integer.
    Int8,
    /// A signed 16-bit integer.
    Int16,
    /// A signed 32-bit integer.
    Int32,
    /// A signed 64-bit integer.
    Int64,
    /// An unsigned 8-bit integer.
    UInt8,
    /// An unsigned 16-bit integer.
    UInt16,
    /// An unsigned 32-bit integer.
    UInt32,
    /// An unsigned 64-bit integer.
    UInt64,
    /// A 16-bit floating point number, stored as its 16 bits.
    Float16,
    /// A 32-bit floating point number.
    Float32,
    /// A 64-bit floating point number.
    Float64,
    /// A timestamp and the timezone it is displayed in.
    Timestamp(TimeUnit, Option<Arc<str>>),
    /// Days since the Unix epoch.
    Date32,
    /// Milliseconds since the Unix epoch.
    Date64,
    /// A time in the day, seconds or milliseconds.
    Time32(TimeUnit),
    /// A time in the day, microseconds or nanoseconds.
    Time64(TimeUnit),
    /// An elapsed time in a unit.
    Duration(TimeUnit),
    /// A calendar interval.
    Interval(IntervalUnit),
    /// Opaque bytes with 32-bit offsets.
    Binary,
    /// Opaque bytes of a fixed width.
    FixedSizeBinary(u32),
    /// A 16-byte UUID (`FIXED_LEN_BYTE_ARRAY(16)` with Parquet logical type `UUID`).
    Uuid,
    /// Opaque bytes with 64-bit offsets.
    LargeBinary,
    /// Opaque bytes as views.
    BinaryView,
    /// Planar WKB geometry (`BYTE_ARRAY` with Parquet logical type `GEOMETRY`).
    Geometry(BinaryLayout, Arc<GeometryType>),
    /// Geodesic WKB geography (`BYTE_ARRAY` with Parquet logical type `GEOGRAPHY`).
    Geography(BinaryLayout, Arc<GeographyType>),
    /// UTF-8 with 32-bit offsets.
    Utf8,
    /// UTF-8 with 64-bit offsets.
    LargeUtf8,
    /// UTF-8 as views.
    Utf8View,
    /// A variable list with 32-bit offsets.
    List(Box<IrField>),
    /// A variable list as views.
    ListView(Box<IrField>),
    /// A list of a fixed number of elements.
    FixedSizeList(Box<IrField>, u32),
    /// A variable list with 64-bit offsets.
    LargeList(Box<IrField>),
    /// A variable list as views, with 64-bit offsets.
    LargeListView(Box<IrField>),
    /// A struct of fields.
    Struct(Box<[IrField]>),
    /// A dictionary with typed integer keys, value type, and ordering flag.
    Dict {
        /// Integer key width and signedness.
        key: DictKey,
        /// Dictionary values logical type.
        value: Box<IrType>,
        /// Whether dictionary entries are declared sorted (unverified schema metadata).
        ordered: bool,
    },
    /// A decimal with a precision and a scale, 32 bits wide.
    Decimal32(u8, i8),
    /// A decimal with a precision and a scale, 64 bits wide.
    Decimal64(u8, i8),
    /// A decimal with a precision and a scale, 128 bits wide.
    Decimal128(u8, i8),
    /// A decimal with a precision and a scale, 256 bits wide.
    Decimal256(u8, i8),
    /// A map of key-value entry metadata.
    Map(Box<IrMap>),
}

const _: () = assert!(size_of::<IrType>() == 24);

impl Clone for IrType {
    fn clone(&self) -> Self {
        match self {
            Self::Null => Self::Null,
            Self::Boolean => Self::Boolean,
            Self::Int8 => Self::Int8,
            Self::Int16 => Self::Int16,
            Self::Int32 => Self::Int32,
            Self::Int64 => Self::Int64,
            Self::UInt8 => Self::UInt8,
            Self::UInt16 => Self::UInt16,
            Self::UInt32 => Self::UInt32,
            Self::UInt64 => Self::UInt64,
            Self::Float16 => Self::Float16,
            Self::Float32 => Self::Float32,
            Self::Float64 => Self::Float64,
            Self::Timestamp(u, tz) => Self::Timestamp(*u, tz.clone()),
            Self::Date32 => Self::Date32,
            Self::Date64 => Self::Date64,
            Self::Time32(u) => Self::Time32(*u),
            Self::Time64(u) => Self::Time64(*u),
            Self::Duration(u) => Self::Duration(*u),
            Self::Interval(u) => Self::Interval(*u),
            Self::Binary => Self::Binary,
            Self::FixedSizeBinary(w) => Self::FixedSizeBinary(*w),
            Self::Uuid => Self::Uuid,
            Self::LargeBinary => Self::LargeBinary,
            Self::BinaryView => Self::BinaryView,
            Self::Geometry(layout, g) => Self::Geometry(*layout, Arc::clone(g)),
            Self::Geography(layout, g) => Self::Geography(*layout, Arc::clone(g)),
            Self::Utf8 => Self::Utf8,
            Self::LargeUtf8 => Self::LargeUtf8,
            Self::Utf8View => Self::Utf8View,
            Self::Decimal32(p, s) => Self::Decimal32(*p, *s),
            Self::Decimal64(p, s) => Self::Decimal64(*p, *s),
            Self::Decimal128(p, s) => Self::Decimal128(*p, *s),
            Self::Decimal256(p, s) => Self::Decimal256(*p, *s),
            Self::Dict {
                key,
                value,
                ordered,
            } if !value.is_nested() && !matches!(value.as_ref(), Self::Dict { .. }) => Self::Dict {
                key: *key,
                value: Box::new((**value).clone()),
                ordered: *ordered,
            },
            nested => clone_nested_ir_type(nested),
        }
    }
}

#[inline(never)]
fn clone_nested_ir_type(root: &IrType) -> IrType {
    enum Step<'a> {
        Enter(&'a IrType),
        WrapField(&'a IrField),
        List,
        ListView,
        FixedSizeList(u32),
        LargeList,
        LargeListView,
        Struct(usize),
        Dict { key: DictKey, ordered: bool },
        Map(&'a IrMap),
    }
    let mut stack = vec![Step::Enter(root)];
    let mut types = Vec::new();
    let mut fields = Vec::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(ty) => match ty {
                IrType::List(f) => {
                    stack.push(Step::List);
                    stack.push(Step::WrapField(f));
                    stack.push(Step::Enter(&f.data_type));
                }
                IrType::ListView(f) => {
                    stack.push(Step::ListView);
                    stack.push(Step::WrapField(f));
                    stack.push(Step::Enter(&f.data_type));
                }
                IrType::FixedSizeList(f, n) => {
                    stack.push(Step::FixedSizeList(*n));
                    stack.push(Step::WrapField(f));
                    stack.push(Step::Enter(&f.data_type));
                }
                IrType::LargeList(f) => {
                    stack.push(Step::LargeList);
                    stack.push(Step::WrapField(f));
                    stack.push(Step::Enter(&f.data_type));
                }
                IrType::LargeListView(f) => {
                    stack.push(Step::LargeListView);
                    stack.push(Step::WrapField(f));
                    stack.push(Step::Enter(&f.data_type));
                }
                IrType::Struct(fs) => {
                    stack.push(Step::Struct(fs.len()));
                    for f in fs.iter().rev() {
                        stack.push(Step::WrapField(f));
                        stack.push(Step::Enter(&f.data_type));
                    }
                }
                IrType::Dict {
                    key,
                    value,
                    ordered,
                } => {
                    stack.push(Step::Dict {
                        key: *key,
                        ordered: *ordered,
                    });
                    stack.push(Step::Enter(value));
                }
                IrType::Map(map) => {
                    stack.push(Step::Map(map));
                    stack.push(Step::WrapField(&map.value));
                    stack.push(Step::Enter(&map.value.data_type));
                    stack.push(Step::WrapField(&map.key));
                    stack.push(Step::Enter(&map.key.data_type));
                }
                leaf => types.push(leaf.clone()),
            },
            Step::WrapField(f) => {
                let data_type = types.pop().expect("cloned field type");
                fields.push(IrField {
                    name: f.name.clone(),
                    data_type,
                    nullable: f.nullable,
                    metadata: f.metadata.clone(),
                });
            }
            Step::List => types.push(IrType::List(Box::new(fields.pop().expect("list field")))),
            Step::ListView => {
                types.push(IrType::ListView(Box::new(
                    fields.pop().expect("list field"),
                )));
            }
            Step::FixedSizeList(n) => {
                types.push(IrType::FixedSizeList(
                    Box::new(fields.pop().expect("fixed list field")),
                    n,
                ));
            }
            Step::LargeList => {
                types.push(IrType::LargeList(Box::new(
                    fields.pop().expect("list field"),
                )));
            }
            Step::LargeListView => {
                types.push(IrType::LargeListView(Box::new(
                    fields.pop().expect("list field"),
                )));
            }
            Step::Struct(n) => {
                let start = fields.len() - n;
                types.push(IrType::Struct(fields.split_off(start).into_boxed_slice()));
            }
            Step::Dict { key, ordered } => {
                let value = Box::new(types.pop().expect("dict value"));
                types.push(IrType::Dict {
                    key,
                    value,
                    ordered,
                });
            }
            Step::Map(map) => {
                let value = fields.pop().expect("map value");
                let key = fields.pop().expect("map key");
                types.push(IrType::Map(Box::new(
                    IrMap::new(map.entries_name.clone(), key, value, map.sorted)
                        .with_entries_meta(map.entries_meta.clone()),
                )));
            }
        }
    }
    types.pop().expect("cloned root type")
}

impl IrType {
    /// Constructs a struct [`IrType`] from any sequence of fields.
    #[inline]
    #[must_use]
    pub fn struct_type(fields: impl Into<Box<[IrField]>>) -> Self {
        Self::Struct(fields.into())
    }

    /// Constructs an unordered dictionary [`IrType`].
    #[inline]
    #[must_use]
    pub fn dict(key: DictKey, value: Self) -> Self {
        Self::Dict {
            key,
            value: Box::new(value),
            ordered: false,
        }
    }

    /// Whether the type has children.
    #[must_use]
    pub fn is_nested(&self) -> bool {
        matches!(
            self,
            Self::List(_)
                | Self::ListView(_)
                | Self::FixedSizeList(_, _)
                | Self::LargeList(_)
                | Self::LargeListView(_)
                | Self::Struct(_)
                | Self::Map(_)
        )
    }

    /// Whether the bytes of values of the type are UTF-8.
    #[must_use]
    pub fn is_utf8(&self) -> bool {
        matches!(self, Self::Utf8 | Self::LargeUtf8 | Self::Utf8View)
    }

    /// Constructs a planar [`IrType::Geometry`] using 32-bit binary offsets
    /// ([`BinaryLayout::Binary`]).
    #[inline]
    #[must_use]
    pub fn geometry(crs: Option<String>) -> Self {
        Self::geometry_with_layout(BinaryLayout::Binary, crs)
    }

    /// Constructs a planar [`IrType::Geometry`] with an explicit
    /// [`BinaryLayout`].
    #[inline]
    #[must_use]
    pub fn geometry_with_layout(layout: BinaryLayout, crs: Option<String>) -> Self {
        Self::Geometry(layout, Arc::new(GeometryType { crs }))
    }

    /// Constructs a geodesic [`IrType::Geography`] using 32-bit binary offsets
    /// ([`BinaryLayout::Binary`]).
    #[inline]
    #[must_use]
    pub fn geography(crs: Option<String>, algorithm: Option<EdgeInterpolationAlgorithm>) -> Self {
        Self::geography_with_layout(BinaryLayout::Binary, crs, algorithm)
    }

    /// Constructs a geodesic [`IrType::Geography`] with an explicit
    /// [`BinaryLayout`].
    #[inline]
    #[must_use]
    pub fn geography_with_layout(
        layout: BinaryLayout,
        crs: Option<String>,
        algorithm: Option<EdgeInterpolationAlgorithm>,
    ) -> Self {
        Self::Geography(layout, Arc::new(GeographyType { crs, algorithm }))
    }

    /// Attaches a [`GeospatialType`] to a binary-storage [`IrType`] (preserving
    /// its [`BinaryLayout`] and any surrounding [`Self::Dict`] wrappers).
    ///
    /// # Errors
    ///
    /// Returns [`par1_format::errors::ParquetErrorKind::InvalidInput`] if the
    /// underlying storage is not variable-width binary (`Binary`,
    /// `LargeBinary`, `BinaryView`, `Geometry`, or `Geography`).
    pub fn with_geospatial(mut self, geospatial: GeospatialType) -> Result<Self> {
        let mut cur = &mut self;
        while let Self::Dict { value, .. } = cur {
            cur = value;
        }
        let Some(layout) = cur.binary_layout() else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Geospatial logical type requires Binary, LargeBinary, or BinaryView storage, found {cur}",
            )));
        };
        *cur = match geospatial {
            GeospatialType::Geometry(g) => Self::Geometry(layout, Arc::new(g)),
            GeospatialType::Geography(g) => Self::Geography(layout, Arc::new(g)),
        };
        Ok(self)
    }

    /// Copies any geospatial logical type (`Geometry` or `Geography`) from
    /// `source` onto this binary-storage [`IrType`], sharing the underlying
    /// `Arc` metadata without cloning CRS strings.
    ///
    /// Returns `Ok(self)` unchanged when `source` is not geospatial.
    ///
    /// # Errors
    ///
    /// Returns [`par1_format::errors::ParquetErrorKind::InvalidInput`] if
    /// `source` is geospatial and this type does not use variable-width binary
    /// storage.
    pub fn with_geospatial_from(mut self, mut source: &Self) -> Result<Self> {
        while let Self::Dict { value, .. } = source {
            source = value;
        }
        let mut cur = &mut self;
        while let Self::Dict { value, .. } = cur {
            cur = value;
        }
        match source {
            Self::Geometry(_, g) => {
                let Some(layout) = cur.binary_layout() else {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Geospatial logical type requires Binary, LargeBinary, or BinaryView storage, found {cur}",
                    )));
                };
                *cur = Self::Geometry(layout, Arc::clone(g));
            }
            Self::Geography(_, g) => {
                let Some(layout) = cur.binary_layout() else {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Geospatial logical type requires Binary, LargeBinary, or BinaryView storage, found {cur}",
                    )));
                };
                *cur = Self::Geography(layout, Arc::clone(g));
            }
            _ => {}
        }
        Ok(self)
    }

    /// Returns this type with its variable-width binary layout changed to
    /// `layout`, preserving any geospatial metadata (`Geometry`/`Geography`).
    /// Non-binary types are returned unchanged.
    #[inline]
    #[must_use]
    pub fn with_binary_layout(mut self, layout: BinaryLayout) -> Self {
        match &mut self {
            Self::Binary | Self::LargeBinary | Self::BinaryView => self = layout.to_plain_ir_type(),
            Self::Geometry(l, _) | Self::Geography(l, _) => *l = layout,
            _ => {}
        }
        self
    }

    /// Returns the variable-width [`BinaryLayout`] for plain binary and
    /// geospatial leaf types (`Binary`, `LargeBinary`, `BinaryView`,
    /// `Geometry`, `Geography`), or `None` for other types.
    #[inline]
    #[must_use]
    pub const fn binary_layout(&self) -> Option<BinaryLayout> {
        match self {
            Self::Binary => Some(BinaryLayout::Binary),
            Self::LargeBinary => Some(BinaryLayout::LargeBinary),
            Self::BinaryView => Some(BinaryLayout::BinaryView),
            Self::Geometry(layout, _) | Self::Geography(layout, _) => Some(*layout),
            _ => None,
        }
    }

    /// Whether the underlying storage (looking through dictionary wrappers) is
    /// variable-width binary (`Binary`, `LargeBinary`, `BinaryView`,
    /// `Geometry`, or `Geography`).
    #[must_use]
    pub fn is_binary_storage(&self) -> bool {
        let mut ty = self;
        while let Self::Dict { value, .. } = ty {
            ty = value;
        }
        ty.binary_layout().is_some()
    }

    /// Borrows the geospatial logical type metadata (`GEOMETRY` or
    /// `GEOGRAPHY`), looking through dictionary wrappers.
    #[inline]
    #[must_use]
    pub fn geospatial_ref(&self) -> Option<GeospatialRef<'_>> {
        let mut ty = self;
        while let Self::Dict { value, .. } = ty {
            ty = value;
        }
        match ty {
            Self::Geometry(_, g) => Some(GeospatialRef::Geometry(g)),
            Self::Geography(_, g) => Some(GeospatialRef::Geography(g)),
            _ => None,
        }
    }

    /// Clones the geospatial logical type metadata (`GEOMETRY` or `GEOGRAPHY`),
    /// looking through dictionary wrappers.
    #[inline]
    #[must_use]
    pub fn geospatial(&self) -> Option<GeospatialType> {
        self.geospatial_ref().map(GeospatialRef::to_owned)
    }

    /// Returns the planar vs. geodesic [`GeospatialKind`], looking through
    /// dictionary wrappers.
    #[inline]
    #[must_use]
    pub fn geospatial_kind(&self) -> Option<GeospatialKind> {
        self.geospatial_ref().map(GeospatialRef::kind)
    }

    /// Returns whether this type (looking through dictionary wrappers) is
    /// `Geometry` or `Geography`.
    #[inline]
    #[must_use]
    pub fn is_geospatial(&self) -> bool {
        self.geospatial_ref().is_some()
    }

    /// The child field of a list type.
    #[must_use]
    pub fn list_element(&self) -> Option<&IrField> {
        match self {
            Self::List(field)
            | Self::ListView(field)
            | Self::FixedSizeList(field, _)
            | Self::LargeList(field)
            | Self::LargeListView(field) => Some(field),
            _ => None,
        }
    }
}

impl fmt::Display for IrType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => f.write_str("Null"),
            Self::Boolean => f.write_str("Boolean"),
            Self::Int8 => f.write_str("Int8"),
            Self::Int16 => f.write_str("Int16"),
            Self::Int32 => f.write_str("Int32"),
            Self::Int64 => f.write_str("Int64"),
            Self::UInt8 => f.write_str("UInt8"),
            Self::UInt16 => f.write_str("UInt16"),
            Self::UInt32 => f.write_str("UInt32"),
            Self::UInt64 => f.write_str("UInt64"),
            Self::Float16 => f.write_str("Float16"),
            Self::Float32 => f.write_str("Float32"),
            Self::Float64 => f.write_str("Float64"),
            Self::Timestamp(unit, timezone) => match timezone {
                Some(timezone) => write!(f, "Timestamp({unit}, Some(\"{timezone}\"))"),
                None => write!(f, "Timestamp({unit}, None)"),
            },
            Self::Date32 => f.write_str("Date32"),
            Self::Date64 => f.write_str("Date64"),
            Self::Time32(unit) => write!(f, "Time32({unit})"),
            Self::Time64(unit) => write!(f, "Time64({unit})"),
            Self::Duration(unit) => write!(f, "Duration({unit})"),
            Self::Interval(unit) => write!(f, "Interval({unit})"),
            Self::Binary => f.write_str("Binary"),
            Self::FixedSizeBinary(width) => write!(f, "FixedSizeBinary({width})"),
            Self::Uuid => f.write_str("Uuid"),
            Self::LargeBinary => f.write_str("LargeBinary"),
            Self::BinaryView => f.write_str("BinaryView"),
            Self::Geometry(layout, g) => match (*layout, &g.crs) {
                (BinaryLayout::Binary, None) => f.write_str("Geometry"),
                (BinaryLayout::Binary, Some(crs)) => write!(f, "Geometry({crs})"),
                (layout, None) => write!(f, "Geometry({layout})"),
                (layout, Some(crs)) => write!(f, "Geometry({layout}, {crs})"),
            },
            Self::Geography(layout, g) => match (*layout, &g.crs, g.algorithm) {
                (BinaryLayout::Binary, None, None) => f.write_str("Geography"),
                (BinaryLayout::Binary, Some(crs), None) => write!(f, "Geography({crs})"),
                (BinaryLayout::Binary, None, Some(alg)) => write!(f, "Geography({alg:?})"),
                (BinaryLayout::Binary, Some(crs), Some(alg)) => {
                    write!(f, "Geography({crs}, {alg:?})")
                }
                (layout, None, None) => write!(f, "Geography({layout})"),
                (layout, Some(crs), None) => write!(f, "Geography({layout}, {crs})"),
                (layout, None, Some(alg)) => write!(f, "Geography({layout}, {alg:?})"),
                (layout, Some(crs), Some(alg)) => {
                    write!(f, "Geography({layout}, {crs}, {alg:?})")
                }
            },
            Self::Utf8 => f.write_str("Utf8"),
            Self::LargeUtf8 => f.write_str("LargeUtf8"),
            Self::Utf8View => f.write_str("Utf8View"),
            Self::List(field) => write!(f, "List({field})"),
            Self::ListView(field) => write!(f, "ListView({field})"),
            Self::FixedSizeList(field, size) => write!(f, "FixedSizeList({field}, {size})"),
            Self::LargeList(field) => write!(f, "LargeList({field})"),
            Self::LargeListView(field) => write!(f, "LargeListView({field})"),
            Self::Struct(fields) => {
                f.write_str("Struct(")?;
                for (i, field) in fields.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{field}")?;
                }
                f.write_str(")")
            }
            Self::Dict { key, value, .. } => write!(f, "Dict({key}, {value})"),
            Self::Decimal32(precision, scale) => write!(f, "Decimal32({precision}, {scale})"),
            Self::Decimal64(precision, scale) => write!(f, "Decimal64({precision}, {scale})"),
            Self::Decimal128(precision, scale) => write!(f, "Decimal128({precision}, {scale})"),
            Self::Decimal256(precision, scale) => write!(f, "Decimal256({precision}, {scale})"),
            Self::Map(map) => write!(f, "Map({}, {})", map.entries_field(), map.sorted),
        }
    }
}

/// One field of an [`IrSchema`]: name, logical [`IrType`], nullability, and
/// string key-value metadata.
///
/// Non-nullable fields (`is_nullable() == false`) reject columns containing
/// nulls during [`crate::IrBatch::try_new`]. Field metadata carries optional
/// annotations such as [`PARQUET_FIELD_ID_META_KEY`], parsed by
/// [`Self::field_id`].
#[derive(PartialEq, Eq, Hash)]
pub struct IrField {
    name: String,
    data_type: IrType,
    nullable: bool,
    metadata: BTreeMap<String, String>,
}

impl fmt::Debug for IrField {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrField")
            .field("name", &self.name)
            .field("data_type", &self.data_type)
            .field("nullable", &self.nullable)
            .field("metadata", &self.metadata)
            .finish()
    }
}

const fn is_compound_ir_type(ty: &IrType) -> bool {
    matches!(
        ty,
        IrType::List(_)
            | IrType::ListView(_)
            | IrType::FixedSizeList(..)
            | IrType::LargeList(_)
            | IrType::LargeListView(_)
            | IrType::Struct(_)
            | IrType::Dict { .. }
            | IrType::Map(_)
    )
}

fn has_compound_child(ty: &IrType) -> bool {
    match ty {
        IrType::List(f)
        | IrType::ListView(f)
        | IrType::FixedSizeList(f, _)
        | IrType::LargeList(f)
        | IrType::LargeListView(f) => is_compound_ir_type(&f.data_type),
        IrType::Struct(fields) => fields.iter().any(|f| is_compound_ir_type(&f.data_type)),
        IrType::Dict { value, .. } => is_compound_ir_type(value),
        IrType::Map(map) => {
            is_compound_ir_type(&map.key.data_type) || is_compound_ir_type(&map.value.data_type)
        }
        _ => false,
    }
}

impl Drop for IrType {
    fn drop(&mut self) {
        if has_compound_child(self) {
            let root = std::mem::replace(self, Self::Null);
            drop_nested_ir_type(root);
        }
    }
}

#[inline(never)]
fn drop_nested_ir_type(root: IrType) {
    fn push_if_compound(stack: &mut Vec<IrType>, slot: &mut IrType) {
        let inner = std::mem::replace(slot, IrType::Null);
        if is_compound_ir_type(&inner) {
            stack.push(inner);
        }
    }
    let mut stack = vec![root];
    while let Some(mut ty) = stack.pop() {
        match &mut ty {
            IrType::List(f)
            | IrType::ListView(f)
            | IrType::FixedSizeList(f, _)
            | IrType::LargeList(f)
            | IrType::LargeListView(f) => push_if_compound(&mut stack, &mut f.data_type),
            IrType::Struct(fields) => {
                for f in fields.iter_mut() {
                    push_if_compound(&mut stack, &mut f.data_type);
                }
            }
            IrType::Dict { value, .. } => push_if_compound(&mut stack, value),
            IrType::Map(map) => {
                push_if_compound(&mut stack, &mut map.key.data_type);
                push_if_compound(&mut stack, &mut map.value.data_type);
            }
            _ => {}
        }
        // Every direct child of `ty` is now `IrType::Null`, so dropping `ty`
        // sees `has_compound_child(&ty) == false` and frees only its shell.
    }
}

impl Clone for IrField {
    #[inline(never)]
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            data_type: self.data_type.clone(),
            nullable: self.nullable,
            metadata: self.metadata.clone(),
        }
    }
}

impl IrField {
    /// A field named `name` of `data_type`, nullable when `nullable`.
    #[must_use]
    pub fn new(name: impl Into<String>, data_type: IrType, nullable: bool) -> Self {
        Self {
            name: name.into(),
            data_type,
            nullable,
            metadata: BTreeMap::new(),
        }
    }

    /// The name.
    #[inline]
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The type.
    #[inline]
    #[must_use]
    pub fn data_type(&self) -> &IrType {
        &self.data_type
    }

    /// Whether the field can be null.
    #[inline]
    #[must_use]
    pub const fn is_nullable(&self) -> bool {
        self.nullable
    }

    /// The metadata.
    #[inline]
    #[must_use]
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// The metadata, mutable.
    #[inline]
    pub fn metadata_mut(&mut self) -> &mut BTreeMap<String, String> {
        &mut self.metadata
    }

    /// This field with `metadata`.
    #[must_use]
    pub fn with_metadata(mut self, metadata: impl IntoIterator<Item = (String, String)>) -> Self {
        self.metadata.clear();
        for (k, v) in metadata {
            self.metadata.insert(k, v);
        }
        self
    }

    /// The Parquet field id of [`PARQUET_FIELD_ID_META_KEY`], when its value
    /// is an integer.
    #[must_use]
    pub fn field_id(&self) -> Option<i32> {
        self.metadata.get(PARQUET_FIELD_ID_META_KEY)?.parse().ok()
    }
}

impl fmt::Display for IrField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.name, self.data_type)
    }
}

/// Ordered schema of an [`crate::IrBatch`], pairing top-level [`IrField`]
/// definitions with batch-level string key-value metadata.
///
/// Batches hold schemas inside an `Arc<IrSchema>` so slicing and cloning
/// batches share schema metadata without copying. Convert to and from Parquet
/// schemas with [`ir_to_parquet_schema`] and [`read::parquet_to_schema`].
#[derive(Default, PartialEq, Eq)]
pub struct IrSchema {
    fields: Vec<IrField>,
    metadata: BTreeMap<String, String>,
}

impl fmt::Debug for IrSchema {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrSchema")
            .field("fields", &self.fields)
            .field("metadata", &self.metadata)
            .finish()
    }
}

impl Clone for IrSchema {
    #[inline(never)]
    fn clone(&self) -> Self {
        Self {
            fields: self.fields.clone(),
            metadata: self.metadata.clone(),
        }
    }
}

impl IrSchema {
    /// A schema of `fields`, without metadata.
    #[must_use]
    pub fn new(fields: Vec<IrField>) -> Self {
        Self {
            fields,
            metadata: BTreeMap::new(),
        }
    }

    /// A schema of `fields` with `metadata`.
    #[must_use]
    pub fn new_with_metadata(
        fields: Vec<IrField>,
        metadata: impl IntoIterator<Item = (String, String)>,
    ) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in metadata {
            map.insert(k, v);
        }
        Self {
            fields,
            metadata: map,
        }
    }

    /// The fields.
    #[inline]
    #[must_use]
    pub fn fields(&self) -> &[IrField] {
        &self.fields
    }

    /// Field `index`, or `None` past the end.
    #[inline]
    #[must_use]
    pub fn field(&self, index: usize) -> Option<&IrField> {
        self.fields.get(index)
    }

    /// The first field named `name`.
    #[must_use]
    pub fn field_with_name(&self, name: &str) -> Option<&IrField> {
        self.fields.iter().find(|field| field.name() == name)
    }

    /// The number of fields.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Whether the schema has no fields.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// The metadata of the batch.
    #[inline]
    #[must_use]
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
}

/// How the fields of a requested schema find their Parquet fields.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum FieldMatching {
    /// By name.
    #[default]
    Name,
    /// By the `PARQUET:field_id` metadata of the requested field and the field
    /// id of the Parquet field.
    FieldId,
    /// By position among the fields that have a leaf.
    Position,
}

impl FieldMatching {
    /// A short name of the rule, for error messages.
    #[must_use]
    pub const fn describe(self) -> &'static str {
        match self {
            Self::Name => "name",
            Self::FieldId => "field id",
            Self::Position => "position",
        }
    }
}

/// The part of the stored values a leaf's type drops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LossyTarget {
    /// `INTERVAL` read as `Interval(YearMonth)`: the days and milliseconds.
    IntervalDaysAndMillis,
    /// `INTERVAL` read as `Interval(DayTime)`: the months.
    IntervalMonths,
    /// `INT96` read as a timestamp in a unit below nanoseconds: the
    /// nanoseconds below the unit.
    Int96BelowUnit,
}

/// The shape of a [`ParquetField`].
#[derive(Debug, Clone, PartialEq)]
pub enum ParquetFieldKind<F = IrField> {
    /// A leaf column, decoded to the type of the field.
    Primitive {
        /// The index of the leaf column in the Parquet schema.
        leaf: usize,
    },
    /// A struct of the fields, in the order of the struct.
    Struct {
        /// The fields.
        children: Vec<ParquetField<F>>,
    },
    /// A list of any list representation (`List`, `LargeList`, `ListView`,
    /// `LargeListView`, or `FixedSizeList`).
    List {
        /// The element.
        element: Box<ParquetField<F>>,
    },
    /// A map of the key and the value.
    Map {
        /// The key.
        key: Box<ParquetField<F>>,
        /// The value.
        value: Box<ParquetField<F>>,
    },
}

/// One field of a batch and how a decoder assembles it from Parquet leaves.
///
/// The definition level `D` of a node and its repetition level `R` specify what
/// each slot's definition level `d` and repetition level `r` mean:
///
/// - a primitive leaf has the maximum levels of its column;
/// - a struct is present at `D` and repeats with its parent's `R`;
/// - for a list or map, `D` is the level of an element, `D - 1` denotes
///   an empty container, and `D - 2` denotes a null container if nullable.
///   `r < R` starts a new container, `r == R` starts another element, and
///   `r > R` continues an element containing repeated descendants.
#[derive(Debug, Clone, PartialEq)]
pub struct ParquetField<F = IrField> {
    field: F,
    rep_level: i16,
    def_level: i16,
    nullable: bool,
    kind: ParquetFieldKind<F>,
    lossy: Option<LossyTarget>,
}

impl<F> ParquetField<F> {
    /// A node of the tree.
    #[must_use]
    pub fn new(
        field: F,
        rep_level: i16,
        def_level: i16,
        nullable: bool,
        kind: ParquetFieldKind<F>,
    ) -> Self {
        Self {
            field,
            rep_level,
            def_level,
            nullable,
            kind,
            lossy: None,
        }
    }

    /// This node with the part its type drops, if any.
    #[must_use]
    pub fn with_lossy(mut self, lossy: Option<LossyTarget>) -> Self {
        self.lossy = lossy;
        self
    }

    /// The field metadata stored on this node.
    #[inline]
    #[must_use]
    pub const fn field(&self) -> &F {
        &self.field
    }

    /// The repetition level of the node.
    #[inline]
    #[must_use]
    pub const fn rep_level(&self) -> i16 {
        self.rep_level
    }

    /// The definition level of the node.
    #[inline]
    #[must_use]
    pub const fn def_level(&self) -> i16 {
        self.def_level
    }

    /// Whether the Parquet field can be null.
    #[inline]
    #[must_use]
    pub const fn nullable(&self) -> bool {
        self.nullable
    }

    /// The shape and the children.
    #[inline]
    #[must_use]
    pub const fn kind(&self) -> &ParquetFieldKind<F> {
        &self.kind
    }

    /// The part of the stored values the leaf's type drops.
    #[inline]
    #[must_use]
    pub const fn lossy(&self) -> Option<LossyTarget> {
        self.lossy
    }

    /// The leaf column of a primitive node.
    #[inline]
    #[must_use]
    pub fn leaf(&self) -> Option<usize> {
        match self.kind {
            ParquetFieldKind::Primitive { leaf } => Some(leaf),
            _ => None,
        }
    }

    /// Appends the leaf columns under this node to `out`, in schema order.
    pub fn leaves(&self, out: &mut Vec<usize>) {
        match &self.kind {
            ParquetFieldKind::Primitive { leaf } => out.push(*leaf),
            ParquetFieldKind::Struct { children } => {
                for child in children {
                    child.leaves(out);
                }
            }
            ParquetFieldKind::List { element } => element.leaves(out),
            ParquetFieldKind::Map { key, value } => {
                key.leaves(out);
                value.leaves(out);
            }
        }
    }

    /// The number of leaves under the node.
    #[must_use]
    pub fn leaf_count(&self) -> usize {
        match &self.kind {
            ParquetFieldKind::Primitive { .. } => 1,
            ParquetFieldKind::List { element } => element.leaf_count(),
            ParquetFieldKind::Map { key, value } => key.leaf_count() + value.leaf_count(),
            ParquetFieldKind::Struct { children } => children.iter().map(Self::leaf_count).sum(),
        }
    }

    /// Whether leaf `leaf` is under the node.
    #[must_use]
    pub fn contains_leaf(&self, leaf: usize) -> bool {
        match &self.kind {
            ParquetFieldKind::Primitive { leaf: own } => *own == leaf,
            ParquetFieldKind::List { element } => element.contains_leaf(leaf),
            ParquetFieldKind::Map { key, value } => {
                key.contains_leaf(leaf) || value.contains_leaf(leaf)
            }
            ParquetFieldKind::Struct { children } => {
                children.iter().any(|child| child.contains_leaf(leaf))
            }
        }
    }
}

impl ParquetField<IrField> {
    /// The type the decoder produces.
    #[inline]
    #[must_use]
    pub fn data_type(&self) -> &IrType {
        self.field.data_type()
    }
}

/// The leaves of a Parquet schema by path and by field id.
///
/// Cloning copies the paths, so a mapping keeps its lookup behind an [`Arc`]
/// when it clones cheaply.
#[derive(Debug, Clone, Default)]
pub struct LeafLookup {
    /// The path of every leaf and the leaf, sorted.
    paths: Vec<(Vec<String>, usize)>,
    /// The field id of every node that has one and the range of its leaves,
    /// sorted.
    ids: Vec<(i32, Range<usize>)>,
    /// The field id of every leaf that has one and the leaf, sorted.
    leaf_ids: Vec<(i32, usize)>,
}

fn compare_path(path: &[String], parts: &[&str]) -> std::cmp::Ordering {
    path.iter().map(String::as_str).cmp(parts.iter().copied())
}

impl LeafLookup {
    /// The lookup of `schema`.
    #[must_use]
    pub fn new(schema: &SchemaDescriptor) -> Self {
        let mut paths: Vec<(Vec<String>, usize)> = schema
            .columns()
            .iter()
            .enumerate()
            .map(|(leaf, column)| (column.path().parts().to_vec(), leaf))
            .collect();
        crate::sort::sort(&mut paths);
        let mut lookup = Self {
            paths,
            ids: Vec::new(),
            leaf_ids: Vec::new(),
        };
        let mut next_leaf = 0;
        for field in schema.root().fields() {
            lookup.add_ids(field, &mut next_leaf);
        }
        crate::sort::sort_by(&mut lookup.ids, |a, b| (a.0, a.1.start) < (b.0, b.1.start));
        crate::sort::sort(&mut lookup.leaf_ids);
        lookup
    }

    fn add_ids(&mut self, node: &SchemaType, next_leaf: &mut usize) {
        let start = *next_leaf;
        match node {
            SchemaType::Primitive(_) => {
                if let Some(id) = node.field_id() {
                    self.leaf_ids.push((id, start));
                }
                *next_leaf += 1;
            }
            SchemaType::Group(group) => {
                for field in group.fields() {
                    self.add_ids(field, next_leaf);
                }
            }
        }
        if let Some(id) = node.field_id()
            && start < *next_leaf
        {
            self.ids.push((id, start..*next_leaf));
        }
    }

    /// The first leaf at exactly `parts`.
    #[must_use]
    pub fn leaf_for_path(&self, parts: &[&str]) -> Option<usize> {
        let i = self
            .paths
            .partition_point(|(path, _)| compare_path(path, parts).is_lt());
        let (path, leaf) = self.paths.get(i)?;
        compare_path(path, parts).is_eq().then_some(*leaf)
    }

    /// The leaves whose path starts with `parts`, in schema order.
    #[must_use]
    pub fn leaves_for_path(&self, parts: &[&str]) -> Vec<usize> {
        let start = self
            .paths
            .partition_point(|(path, _)| compare_path(path, parts).is_lt());
        let mut leaves: Vec<usize> = self.paths[start..]
            .iter()
            .take_while(|(path, _)| {
                path.len() >= parts.len() && compare_path(&path[..parts.len()], parts).is_eq()
            })
            .map(|(_, leaf)| *leaf)
            .collect();
        crate::sort::sort_usize(&mut leaves);
        leaves
    }

    /// The first leaf whose own field id is `id`.
    #[must_use]
    pub fn leaf_for_field_id(&self, id: i32) -> Option<usize> {
        let i = self.leaf_ids.partition_point(|&(other, _)| other < id);
        self.leaf_ids
            .get(i)
            .filter(|&&(other, _)| other == id)
            .map(|&(_, leaf)| leaf)
    }

    /// The leaves under the nodes of field id `id`, in schema order.
    #[must_use]
    pub fn leaves_for_field_id(&self, id: i32) -> Vec<usize> {
        let start = self.ids.partition_point(|(other, _)| *other < id);
        let mut leaves: Vec<usize> = self.ids[start..]
            .iter()
            .take_while(|(other, _)| *other == id)
            .flat_map(|(_, leaves)| leaves.clone())
            .collect();
        crate::sort::sort_usize(&mut leaves);
        leaves.dedup();
        leaves
    }

    /// The number of leaves of the schema.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.paths.len()
    }

    /// Whether the schema has no leaves.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use par1_format::schema::{GroupType, PrimitiveType};
    use par1_format::types::{PhysicalType, Repetition};

    use super::*;

    fn leaf(name: &str, id: i32) -> SchemaType {
        PrimitiveType::builder(name, PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(id)
            .build()
            .unwrap()
            .into()
    }

    #[test]
    fn data_types_display_like_arrow() {
        assert_eq!(IrType::Int32.to_string(), "Int32");
        assert_eq!(
            IrType::Timestamp(TimeUnit::Microsecond, None).to_string(),
            "Timestamp(Microsecond, None)"
        );
        assert_eq!(
            IrType::Timestamp(TimeUnit::Second, Some("UTC".into())).to_string(),
            "Timestamp(Second, Some(\"UTC\"))"
        );
        assert_eq!(
            IrType::List(Box::new(IrField::new("item", IrType::Int32, true))).to_string(),
            "List(item: Int32)"
        );
        assert_eq!(
            IrType::Struct(vec![IrField::new("a", IrType::Utf8, false)].into()).to_string(),
            "Struct(a: Utf8)"
        );
        assert!(IrType::List(Box::new(IrField::new("x", IrType::Int32, true))).is_nested());
        assert!(IrType::LargeUtf8.is_utf8());
        assert!(IrType::Binary.is_binary_storage());
        assert!(IrType::LargeBinary.is_binary_storage());
        assert!(IrType::BinaryView.is_binary_storage());
        assert!(
            IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::BinaryView),
                ordered: false,
            }
            .is_binary_storage()
        );
        assert!(!IrType::Utf8.is_binary_storage());
        assert!(!IrType::FixedSizeBinary(16).is_binary_storage());
        assert!(!IrType::Int32.is_binary_storage());
        assert!(
            !IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Utf8),
                ordered: false,
            }
            .is_binary_storage()
        );
        assert!(
            !IrType::List(Box::new(IrField::new("b", IrType::Binary, true))).is_binary_storage()
        );
    }

    #[test]
    fn cloned_schemas_preserve_nested_dictionary_ordering() {
        let dict = IrField::new(
            "item",
            IrType::Dict {
                key: DictKey::I32,
                value: Box::new(IrType::Utf8),
                ordered: true,
            },
            true,
        );
        let list = IrField::new("items", IrType::List(Box::new(dict)), false);
        let schema = IrSchema::new(vec![list]);
        let cloned = schema.clone();
        let element = cloned.field(0).unwrap().data_type().list_element().unwrap();
        assert!(matches!(
            element.data_type(),
            IrType::Dict { ordered: true, .. }
        ));
    }

    #[test]
    fn fields_keep_their_metadata_and_id() {
        let field = IrField::new("a", IrType::Int32, true).with_metadata([
            ("k".to_string(), "v".to_string()),
            (PARQUET_FIELD_ID_META_KEY.to_string(), "7".to_string()),
        ]);
        assert_eq!(field.name(), "a");
        assert!(field.is_nullable());
        assert_eq!(field.metadata().get("k").map(String::as_str), Some("v"));
        assert_eq!(field.field_id(), Some(7));
        let mut field = field;
        field
            .metadata_mut()
            .insert("x".to_string(), "y".to_string());
        assert_eq!(field.metadata().len(), 3);
        assert_eq!(field.data_type(), &IrType::Int32);
        assert_eq!(field.to_string(), "a: Int32");
    }

    #[test]
    fn schemas_share_fields_and_metadata() {
        let schema = IrSchema::new_with_metadata(
            vec![
                IrField::new("a", IrType::Int32, true),
                IrField::new("b", IrType::Utf8, true),
            ],
            [("x".to_string(), "y".to_string())],
        );
        assert_eq!(schema.len(), 2);
        assert!(!schema.is_empty());
        assert_eq!(schema.field(1).unwrap().name(), "b");
        assert_eq!(schema.field_with_name("a").unwrap().name(), "a");
        assert_eq!(schema.field_with_name("z"), None);
        assert_eq!(schema.metadata().get("x").map(String::as_str), Some("y"));
        assert_eq!(FieldMatching::default().describe(), "name");
        assert_eq!(FieldMatching::FieldId.describe(), "field id");
    }

    #[test]
    fn parquet_fields_expose_their_leaves() {
        let struct_field = ParquetField::new(
            IrField::new("s", IrType::Struct(vec![].into()), true),
            0,
            1,
            true,
            ParquetFieldKind::Struct {
                children: vec![
                    ParquetField::new(
                        IrField::new("a", IrType::Int32, true),
                        0,
                        2,
                        true,
                        ParquetFieldKind::Primitive { leaf: 3 },
                    ),
                    ParquetField::new(
                        IrField::new("b", IrType::Int32, true),
                        0,
                        2,
                        true,
                        ParquetFieldKind::Primitive { leaf: 5 },
                    ),
                ],
            },
        );
        let mut leaves = Vec::new();
        struct_field.leaves(&mut leaves);
        assert_eq!(leaves, [3, 5]);
        assert_eq!(struct_field.leaf_count(), 2);
        assert!(struct_field.contains_leaf(5));
        assert!(!struct_field.contains_leaf(4));
        assert_eq!(struct_field.leaf(), None);
        assert!(matches!(
            struct_field.kind(),
            ParquetFieldKind::Struct { children } if children.len() == 2
        ));
        assert_eq!(
            struct_field
                .clone()
                .with_lossy(Some(LossyTarget::IntervalMonths))
                .lossy(),
            Some(LossyTarget::IntervalMonths)
        );
        assert_eq!(struct_field.rep_level(), 0);
        assert_eq!(struct_field.def_level(), 1);
        assert!(struct_field.nullable());
    }

    fn lookup_schema() -> SchemaDescriptor {
        let group = GroupType::builder("m")
            .with_fields(vec![
                leaf("a", 1),
                SchemaType::Group(
                    GroupType::builder("g")
                        .with_repetition(Repetition::OPTIONAL)
                        .with_id(1)
                        .with_fields(vec![leaf("b", 2)])
                        .build()
                        .unwrap(),
                ),
            ])
            .build()
            .unwrap();
        SchemaDescriptor::try_new(group).unwrap()
    }

    #[test]
    fn lookups_find_leaves_by_path_and_id() {
        let lookup = LeafLookup::new(&lookup_schema());
        assert_eq!(lookup.len(), 2);
        assert!(!lookup.is_empty());
        assert_eq!(lookup.leaf_for_path(&["a"]), Some(0));
        assert_eq!(lookup.leaf_for_path(&["g", "b"]), Some(1));
        assert_eq!(lookup.leaf_for_path(&["b"]), None);
        assert_eq!(lookup.leaves_for_path(&["g"]), [1]);
        assert_eq!(lookup.leaves_for_path(&["a"]), [0]);
        assert_eq!(lookup.leaf_for_field_id(1), Some(0));
        assert_eq!(lookup.leaf_for_field_id(2), Some(1));
        assert_eq!(lookup.leaves_for_field_id(1), [0, 1]);
        assert!(lookup.leaves_for_field_id(3).is_empty());
        assert!(LeafLookup::default().is_empty());
    }

    #[test]
    fn geospatial_type_survives_nested_clone_and_layout_changes() {
        let ty = IrType::geometry_with_layout(BinaryLayout::BinaryView, Some("EPSG:3857".into()));
        let child = IrField::new("g", ty.clone(), true);
        let nested = IrField::new("items", IrType::List(Box::new(child)), false);
        let cloned = nested.clone();
        let inner = cloned.data_type().list_element().unwrap();
        assert_eq!(inner.data_type(), &ty);
        assert_eq!(
            inner.data_type().geospatial(),
            Some(GeospatialType::geometry(Some("EPSG:3857".into())))
        );
        assert_eq!(
            inner.data_type().binary_layout(),
            Some(BinaryLayout::BinaryView)
        );
        assert!(inner.data_type().is_binary_storage());
        assert_eq!(nested, cloned);

        let dict = IrType::dict(DictKey::I32, ty.clone());
        assert!(dict.is_binary_storage());
        assert!(dict.is_geospatial());
        assert_eq!(dict.geospatial_kind(), Some(GeospatialKind::Geometry));

        let downgraded = ty.clone().with_binary_layout(BinaryLayout::LargeBinary);
        assert_eq!(
            downgraded,
            IrType::geometry_with_layout(BinaryLayout::LargeBinary, Some("EPSG:3857".into()))
        );
        assert!(
            IrType::Int32
                .with_geospatial(GeospatialType::geometry(None))
                .is_err()
        );
    }
}
