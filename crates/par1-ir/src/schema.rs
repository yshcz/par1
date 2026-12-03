//! Logical types and field metadata without an Arrow dependency.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

/// The metadata key whose integer value is a Parquet field id.
pub const PARQUET_FIELD_ID_META_KEY: &str = "PARQUET:field_id";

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

/// The type of a field.
///
/// The variants mirror `arrow_schema::DataType`. The physical storage of a
/// column is in physical column storage; this type is the logical type of the
/// schema.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DataType {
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
    FixedSizeBinary(i32),
    /// Opaque bytes with 64-bit offsets.
    LargeBinary,
    /// Opaque bytes as views.
    BinaryView,
    /// UTF-8 with 32-bit offsets.
    Utf8,
    /// UTF-8 with 64-bit offsets.
    LargeUtf8,
    /// UTF-8 as views.
    Utf8View,
    /// A variable list with 32-bit offsets.
    List(Box<Field>),
    /// A variable list as views.
    ListView(Box<Field>),
    /// A list of a fixed number of elements.
    FixedSizeList(Box<Field>, i32),
    /// A variable list with 64-bit offsets.
    LargeList(Box<Field>),
    /// A variable list as views, with 64-bit offsets.
    LargeListView(Box<Field>),
    /// A struct of fields.
    Struct(Vec<Field>),
    /// A dictionary of `(key type, value type)`.
    Dictionary(Box<DataType>, Box<DataType>),
    /// A decimal with a precision and a scale, 32 bits wide.
    Decimal32(u8, i8),
    /// A decimal with a precision and a scale, 64 bits wide.
    Decimal64(u8, i8),
    /// A decimal with a precision and a scale, 128 bits wide.
    Decimal128(u8, i8),
    /// A decimal with a precision and a scale, 256 bits wide.
    Decimal256(u8, i8),
    /// A map of a key and a value.
    Map(Box<Field>, bool),
    /// Run-end encoded values.
    RunEndEncoded(Box<Field>, Box<Field>),
}

/// The type a decoder produces for a field.
pub type Target = DataType;

impl DataType {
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
                | Self::Map(_, _)
                | Self::RunEndEncoded(_, _)
        )
    }

    /// Whether the bytes of values of the type are UTF-8.
    #[must_use]
    pub fn is_utf8(&self) -> bool {
        matches!(self, Self::Utf8 | Self::LargeUtf8 | Self::Utf8View)
    }

    /// The child field of a list type.
    #[must_use]
    pub fn list_element(&self) -> Option<&Field> {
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

impl fmt::Display for DataType {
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
            Self::LargeBinary => f.write_str("LargeBinary"),
            Self::BinaryView => f.write_str("BinaryView"),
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
            Self::Dictionary(key, value) => write!(f, "Dictionary({key}, {value})"),
            Self::Decimal32(precision, scale) => write!(f, "Decimal32({precision}, {scale})"),
            Self::Decimal64(precision, scale) => write!(f, "Decimal64({precision}, {scale})"),
            Self::Decimal128(precision, scale) => write!(f, "Decimal128({precision}, {scale})"),
            Self::Decimal256(precision, scale) => write!(f, "Decimal256({precision}, {scale})"),
            Self::Map(entries, sorted) => write!(f, "Map({entries}, {sorted})"),
            Self::RunEndEncoded(run_ends, values) => {
                write!(f, "RunEndEncoded({run_ends}, {values})")
            }
        }
    }
}

/// One field of a batch: name, type, nullability, dictionary ordering, and metadata.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Field {
    name: String,
    data_type: DataType,
    nullable: bool,
    dict_is_ordered: bool,
    metadata: BTreeMap<String, String>,
}

impl Field {
    /// A field named `name` of `data_type`, nullable when `nullable`.
    #[must_use]
    pub fn new(name: impl Into<String>, data_type: DataType, nullable: bool) -> Self {
        Self {
            name: name.into(),
            data_type,
            nullable,
            dict_is_ordered: false,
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
    pub fn data_type(&self) -> &DataType {
        &self.data_type
    }

    /// Whether the field can be null.
    #[inline]
    #[must_use]
    pub const fn is_nullable(&self) -> bool {
        self.nullable
    }

    /// [`Self::is_nullable`] under the name the Parquet schema uses.
    #[inline]
    #[must_use]
    pub const fn nullable(&self) -> bool {
        self.nullable
    }

    /// The metadata.
    #[inline]
    #[must_use]
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    /// Whether the dictionary values are ordered, or `None` for other types.
    pub const fn dict_is_ordered(&self) -> Option<bool> {
        match self.data_type {
            DataType::Dictionary(_, _) => Some(self.dict_is_ordered),
            _ => None,
        }
    }

    /// Sets dictionary ordering; leaves a non-dictionary field unchanged.
    pub fn with_dict_is_ordered(mut self, ordered: bool) -> Self {
        if matches!(self.data_type, DataType::Dictionary(_, _)) {
            self.dict_is_ordered = ordered;
        }
        self
    }

    /// The metadata, mutable.
    #[inline]
    pub fn metadata_mut(&mut self) -> &mut BTreeMap<String, String> {
        &mut self.metadata
    }

    /// This field with `metadata`.
    #[must_use]
    pub fn with_metadata(mut self, metadata: impl IntoIterator<Item = (String, String)>) -> Self {
        self.metadata = metadata.into_iter().collect();
        self
    }

    /// The Parquet field id of [`PARQUET_FIELD_ID_META_KEY`], when its value
    /// is an integer.
    #[must_use]
    pub fn field_id(&self) -> Option<i32> {
        self.metadata.get(PARQUET_FIELD_ID_META_KEY)?.parse().ok()
    }
}

impl fmt::Display for Field {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.name, self.data_type)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_types_display_like_arrow() {
        assert_eq!(DataType::Int32.to_string(), "Int32");
        assert_eq!(
            DataType::Timestamp(TimeUnit::Microsecond, None).to_string(),
            "Timestamp(Microsecond, None)"
        );
        assert_eq!(
            DataType::Timestamp(TimeUnit::Second, Some("UTC".into())).to_string(),
            "Timestamp(Second, Some(\"UTC\"))"
        );
        assert_eq!(
            DataType::List(Box::new(Field::new("item", DataType::Int32, true))).to_string(),
            "List(item: Int32)"
        );
        assert_eq!(
            DataType::Struct(vec![Field::new("a", DataType::Utf8, false)]).to_string(),
            "Struct(a: Utf8)"
        );
        assert!(DataType::List(Box::new(Field::new("x", DataType::Int32, true))).is_nested());
        assert!(DataType::LargeUtf8.is_utf8());
    }

    #[test]
    fn fields_keep_their_metadata_and_id() {
        let field = Field::new("a", DataType::Int32, true).with_metadata([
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
        assert_eq!(field.data_type(), &DataType::Int32);
        assert_eq!(field.to_string(), "a: Int32");
    }
}
