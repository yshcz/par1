//! The schema of a Parquet file: a tree of groups ([`GroupType`]) and
//! primitive leaves ([`PrimitiveType`]) joined by [`SchemaType`], the descriptor of
//! each leaf column ([`ColumnDescriptor`]), and the descriptor of the whole
//! schema ([`SchemaDescriptor`]).
//!
//! Nodes are built with [`PrimitiveType::builder`] and [`GroupType::builder`].
//! A schema flattens into the Thrift `FileMetaData.schema` list with
//! [`SchemaDescriptor::schema_elements`] and is rebuilt from it with
//! [`schema_from_elements`].

use std::fmt;
use std::sync::Arc;

use crate::errors::{ParquetError, Result};
use crate::types::{
    ColumnOrder, ConvertedType, LogicalType, PhysicalType, Repetition, SortOrder, TimeType,
    TimeUnit, converted_type_of,
};

/// The deepest nesting [`schema_from_elements`] accepts, counting the root.
pub const MAX_SCHEMA_DEPTH: usize = 1024;

fn general(message: String) -> ParquetError {
    ParquetError::general(message)
}

/// A primitive leaf node of a Parquet schema.
///
/// Construct with [`Self::builder`], which validates that the physical type,
/// fixed byte length (`FIXED_LEN_BYTE_ARRAY`), decimal precision/scale,
/// [`LogicalType`], and legacy [`ConvertedType`] agree, and derives the leaf's
/// [`SortOrder`]. Wrap inside a [`GroupType`] to form a complete
/// [`SchemaDescriptor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimitiveType {
    name: String,
    repetition: Repetition,
    physical_type: PhysicalType,
    type_length: Option<i32>,
    precision: Option<i32>,
    scale: Option<i32>,
    converted_type: Option<ConvertedType>,
    logical_type: Option<LogicalType>,
    field_id: Option<i32>,
    sort_order: SortOrder,
}

impl PrimitiveType {
    /// Creates a builder of a primitive leaf.
    pub fn builder(name: &str, physical_type: PhysicalType) -> PrimitiveTypeBuilder<'_> {
        PrimitiveTypeBuilder {
            name,
            repetition: Repetition::OPTIONAL,
            physical_type,
            converted_type: None,
            logical_type: None,
            length: None,
            precision: None,
            scale: None,
            field_id: None,
        }
    }

    /// Returns the field name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the repetition of this leaf.
    #[inline]
    pub fn repetition(&self) -> Repetition {
        self.repetition
    }

    /// Returns the physical type.
    #[inline]
    pub fn physical_type(&self) -> PhysicalType {
        self.physical_type
    }

    /// Returns the length of a `FIXED_LEN_BYTE_ARRAY`, if set.
    #[inline]
    pub fn type_length(&self) -> Option<i32> {
        self.type_length
    }

    /// Returns the decimal precision, if set.
    #[inline]
    pub fn precision(&self) -> Option<i32> {
        self.precision
    }

    /// Returns the decimal scale, if set.
    #[inline]
    pub fn scale(&self) -> Option<i32> {
        self.scale
    }

    /// Returns the legacy converted type, if set.
    #[inline]
    pub fn converted_type(&self) -> Option<ConvertedType> {
        self.converted_type
    }

    /// Returns the logical type, if set.
    #[inline]
    pub fn logical_type(&self) -> Option<&LogicalType> {
        self.logical_type.as_ref()
    }

    /// Returns the field id, if set.
    #[inline]
    pub fn field_id(&self) -> Option<i32> {
        self.field_id
    }

    /// Returns the sort order of the values of this leaf.
    #[inline]
    pub fn sort_order(&self) -> SortOrder {
        self.sort_order
    }

    /// Returns the Thrift `SchemaElement` of this primitive leaf.
    fn schema_element(&self) -> SchemaElement<'_> {
        SchemaElement {
            physical_type: Some(self.physical_type),
            type_length: self.type_length,
            repetition: Some(self.repetition),
            name: &self.name,
            num_children: None,
            converted_type: self.converted_type,
            scale: self.scale,
            precision: self.precision,
            field_id: self.field_id,
            logical_type: self.logical_type.clone(),
        }
    }
}

/// A group node of a Parquet schema (either the root message or a nested
/// group such as a struct, list, or map container).
///
/// Construct with [`Self::builder`]. A root message has no [`Repetition`]
/// (`repetition() == None`), while every nested group carries a `REQUIRED`,
/// `OPTIONAL`, or `REPEATED` repetition and optional [`LogicalType`] /
/// [`ConvertedType`] annotation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupType {
    name: String,
    repetition: Option<Repetition>,
    converted_type: Option<ConvertedType>,
    logical_type: Option<LogicalType>,
    field_id: Option<i32>,
    fields: Vec<SchemaType>,
}

impl GroupType {
    /// Creates a builder of a group. Without a repetition the group is a root.
    pub fn builder(name: &str) -> GroupTypeBuilder<'_> {
        GroupTypeBuilder {
            name,
            repetition: None,
            converted_type: None,
            logical_type: None,
            fields: Vec::new(),
            field_id: None,
        }
    }

    /// Returns the group name.
    #[inline]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the repetition, or `None` for the root schema.
    #[inline]
    pub fn repetition(&self) -> Option<Repetition> {
        self.repetition
    }

    /// Returns the legacy converted type, if set.
    #[inline]
    pub fn converted_type(&self) -> Option<ConvertedType> {
        self.converted_type
    }

    /// Returns the logical type, if set.
    #[inline]
    pub fn logical_type(&self) -> Option<&LogicalType> {
        self.logical_type.as_ref()
    }

    /// Returns the field id, if set.
    #[inline]
    pub fn field_id(&self) -> Option<i32> {
        self.field_id
    }

    /// Returns the child fields in order.
    #[inline]
    pub fn fields(&self) -> &[SchemaType] {
        &self.fields
    }

    /// Returns the Thrift `SchemaElement` of this group alone (its children are
    /// not included).
    fn schema_element(&self) -> SchemaElement<'_> {
        SchemaElement {
            physical_type: None,
            type_length: None,
            repetition: self.repetition,
            name: &self.name,
            // The group builder rejects more fields than an i32 holds.
            num_children: Some(self.fields.len() as i32),
            converted_type: self.converted_type,
            scale: None,
            precision: None,
            field_id: self.field_id,
            logical_type: self.logical_type.clone(),
        }
    }
}

/// A node of a schema tree: a primitive leaf or a group of fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchemaType {
    /// A primitive leaf, shared with its [`ColumnDescriptor`].
    Primitive(Arc<PrimitiveType>),
    /// A group of fields.
    Group(GroupType),
}

impl From<PrimitiveType> for SchemaType {
    fn from(primitive: PrimitiveType) -> Self {
        Self::Primitive(Arc::new(primitive))
    }
}

impl From<Arc<PrimitiveType>> for SchemaType {
    fn from(primitive: Arc<PrimitiveType>) -> Self {
        Self::Primitive(primitive)
    }
}

impl From<GroupType> for SchemaType {
    fn from(group: GroupType) -> Self {
        Self::Group(group)
    }
}

impl SchemaType {
    /// Creates a builder of a primitive leaf.
    pub fn primitive_builder(name: &str, physical_type: PhysicalType) -> PrimitiveTypeBuilder<'_> {
        PrimitiveType::builder(name, physical_type)
    }

    /// Creates a builder of a group.
    pub fn group_builder(name: &str) -> GroupTypeBuilder<'_> {
        GroupType::builder(name)
    }

    /// Returns the node name.
    #[inline]
    pub fn name(&self) -> &str {
        match self {
            Self::Primitive(p) => p.name(),
            Self::Group(g) => g.name(),
        }
    }

    /// Returns the repetition, or `None` for a root group.
    #[inline]
    pub fn repetition(&self) -> Option<Repetition> {
        match self {
            Self::Primitive(p) => Some(p.repetition()),
            Self::Group(g) => g.repetition(),
        }
    }

    /// Returns the legacy converted type, if set.
    #[inline]
    pub fn converted_type(&self) -> Option<ConvertedType> {
        match self {
            Self::Primitive(p) => p.converted_type(),
            Self::Group(g) => g.converted_type(),
        }
    }

    /// Returns the logical type, if set.
    #[inline]
    pub fn logical_type(&self) -> Option<&LogicalType> {
        match self {
            Self::Primitive(p) => p.logical_type(),
            Self::Group(g) => g.logical_type(),
        }
    }

    /// Returns the field id, if set.
    #[inline]
    pub fn field_id(&self) -> Option<i32> {
        match self {
            Self::Primitive(p) => p.field_id(),
            Self::Group(g) => g.field_id(),
        }
    }

    /// Returns the child fields of a group, or an empty slice for a primitive.
    #[inline]
    pub fn fields(&self) -> &[SchemaType] {
        match self {
            Self::Group(g) => g.fields(),
            Self::Primitive(_) => &[],
        }
    }

    /// Returns the underlying [`PrimitiveType`] if this node is a primitive.
    #[inline]
    pub fn as_primitive(&self) -> Option<&PrimitiveType> {
        match self {
            Self::Primitive(p) => Some(p),
            Self::Group(_) => None,
        }
    }

    /// Returns the underlying [`GroupType`] if this node is a group.
    #[inline]
    pub fn as_group(&self) -> Option<&GroupType> {
        match self {
            Self::Group(g) => Some(g),
            Self::Primitive(_) => None,
        }
    }

    /// Returns whether this is a primitive leaf.
    #[inline]
    pub fn is_primitive(&self) -> bool {
        matches!(self, Self::Primitive(_))
    }

    /// Returns whether this is a group.
    #[inline]
    pub fn is_group(&self) -> bool {
        matches!(self, Self::Group(_))
    }

    /// Returns the Thrift `SchemaElement` of this node alone.
    fn schema_element(&self) -> SchemaElement<'_> {
        match self {
            Self::Primitive(p) => p.schema_element(),
            Self::Group(g) => g.schema_element(),
        }
    }
}

/// A builder of a [`PrimitiveType`]. Repetition defaults to `OPTIONAL`;
/// length, precision and scale default to `None`.
#[derive(Clone, Debug)]
pub struct PrimitiveTypeBuilder<'a> {
    name: &'a str,
    repetition: Repetition,
    physical_type: PhysicalType,
    converted_type: Option<ConvertedType>,
    logical_type: Option<LogicalType>,
    length: Option<i32>,
    precision: Option<i32>,
    scale: Option<i32>,
    field_id: Option<i32>,
}

impl PrimitiveTypeBuilder<'_> {
    /// Sets the repetition.
    pub fn with_repetition(self, repetition: Repetition) -> Self {
        Self { repetition, ..self }
    }

    /// Sets the converted type. With a logical type it must be the converted
    /// type of that logical type; when left out it is derived from it.
    pub fn with_converted_type(self, converted_type: impl Into<Option<ConvertedType>>) -> Self {
        Self {
            converted_type: converted_type.into(),
            ..self
        }
    }

    /// Sets the logical type.
    pub fn with_logical_type(self, logical_type: impl Into<Option<LogicalType>>) -> Self {
        Self {
            logical_type: logical_type.into(),
            ..self
        }
    }

    /// Sets the length of a `FIXED_LEN_BYTE_ARRAY`.
    pub fn with_length(self, length: impl Into<Option<i32>>) -> Self {
        Self {
            length: length.into(),
            ..self
        }
    }

    /// Sets the decimal precision.
    pub fn with_precision(self, precision: impl Into<Option<i32>>) -> Self {
        Self {
            precision: precision.into(),
            ..self
        }
    }

    /// Sets the decimal scale.
    pub fn with_scale(self, scale: impl Into<Option<i32>>) -> Self {
        Self {
            scale: scale.into(),
            ..self
        }
    }

    /// Sets the field id.
    pub fn with_id(self, field_id: impl Into<Option<i32>>) -> Self {
        Self {
            field_id: field_id.into(),
            ..self
        }
    }

    /// Builds the leaf, or returns an error when the annotations do not fit
    /// the physical type, length, precision, and scale.
    pub fn build(self) -> Result<PrimitiveType> {
        let sort_order = ColumnOrder::column_order_for_type(
            self.logical_type.as_ref(),
            self.converted_type,
            self.physical_type,
        )
        .sort_order();

        if self.physical_type == PhysicalType::FIXED_LEN_BYTE_ARRAY {
            match self.length {
                Some(length) if length >= 0 => {}
                Some(length) => {
                    return Err(general(format!(
                        "Invalid FIXED_LEN_BYTE_ARRAY length: {length} for field '{}'",
                        self.name
                    )));
                }
                None => {
                    return Err(general(format!(
                        "Missing FIXED_LEN_BYTE_ARRAY length for field '{}'",
                        self.name
                    )));
                }
            }
        }

        let mut converted_type = self.converted_type;
        if let Some(logical_type) = &self.logical_type {
            check_integer_width(logical_type)?;
            let implied = converted_type_of(Some(logical_type));
            if converted_type.is_none() {
                converted_type = implied;
            } else if converted_type != implied {
                return Err(general(format!(
                    "Logical type {logical_type:?} is incompatible with converted type {:?} for field '{}'",
                    self.converted_type, self.name
                )));
            }
            self.check_logical_type(logical_type)?;
        }
        self.check_converted_type()?;

        Ok(PrimitiveType {
            name: self.name.to_string(),
            repetition: self.repetition,
            physical_type: self.physical_type,
            type_length: self.length.filter(|&l| l >= 0),
            precision: self.precision.filter(|&p| p >= 0),
            scale: self.scale.filter(|&s| s >= 0),
            converted_type,
            logical_type: self.logical_type,
            field_id: self.field_id,
            sort_order,
        })
    }

    fn check_logical_type(&self, logical_type: &LogicalType) -> Result<()> {
        let name = self.name;
        if let LogicalType::Decimal(decimal) = logical_type {
            if self.scale != Some(decimal.scale) {
                return Err(general(format!(
                    "DECIMAL logical type scale {} must match scale {:?} for field '{name}'",
                    decimal.scale, self.scale
                )));
            }
            if self.precision != Some(decimal.precision) {
                return Err(general(format!(
                    "DECIMAL logical type precision {} must match precision {:?} for field '{name}'",
                    decimal.precision, self.precision
                )));
            }
            return self.check_decimal_precision_scale();
        }
        if logical_type_applies(logical_type, self.physical_type, self.length) {
            return Ok(());
        }
        match (logical_type, self.physical_type) {
            (LogicalType::Map | LogicalType::List | LogicalType::File, _) => Err(general(format!(
                "{logical_type:?} cannot be applied to a primitive type for field '{name}'"
            ))),
            (
                LogicalType::Time(TimeType {
                    unit: TimeUnit::MILLIS,
                    ..
                }),
                PhysicalType::INT64,
            ) => Err(general(format!(
                "Cannot use millisecond unit on INT64 type for field '{name}'"
            ))),
            (LogicalType::Uuid, PhysicalType::FIXED_LEN_BYTE_ARRAY) => Err(general(format!(
                "UUID cannot annotate field '{name}' because it is not a FIXED_LEN_BYTE_ARRAY(16) field"
            ))),
            (LogicalType::Float16, PhysicalType::FIXED_LEN_BYTE_ARRAY) => Err(general(format!(
                "FLOAT16 cannot annotate field '{name}' because it is not a FIXED_LEN_BYTE_ARRAY(2) field"
            ))),
            (a, b) => Err(general(format!(
                "Cannot annotate {a:?} from {b} for field '{name}'"
            ))),
        }
    }

    fn check_converted_type(&self) -> Result<()> {
        let Some(converted) = self.converted_type else {
            return Ok(());
        };
        let name = self.name;
        let required = match converted {
            ConvertedType::_Unknown(_) => return Ok(()),
            ConvertedType::DECIMAL => return self.check_decimal_precision_scale(),
            ConvertedType::UTF8 | ConvertedType::BSON | ConvertedType::JSON => {
                (PhysicalType::BYTE_ARRAY, "BYTE_ARRAY")
            }
            ConvertedType::DATE
            | ConvertedType::TIME_MILLIS
            | ConvertedType::UINT_8
            | ConvertedType::UINT_16
            | ConvertedType::UINT_32
            | ConvertedType::INT_8
            | ConvertedType::INT_16
            | ConvertedType::INT_32 => (PhysicalType::INT32, "INT32"),
            ConvertedType::TIME_MICROS
            | ConvertedType::TIMESTAMP_MILLIS
            | ConvertedType::TIMESTAMP_MICROS
            | ConvertedType::UINT_64
            | ConvertedType::INT_64 => (PhysicalType::INT64, "INT64"),
            ConvertedType::INTERVAL => {
                if self.physical_type != PhysicalType::FIXED_LEN_BYTE_ARRAY
                    || self.length != Some(12)
                {
                    return Err(general(format!(
                        "INTERVAL cannot annotate field '{name}' because it is not a FIXED_LEN_BYTE_ARRAY(12) field"
                    )));
                }
                return Ok(());
            }
            ConvertedType::ENUM => {
                if self.physical_type != PhysicalType::BYTE_ARRAY {
                    return Err(general(format!(
                        "ENUM cannot annotate field '{name}' because it is not a BYTE_ARRAY field"
                    )));
                }
                return Ok(());
            }
            ConvertedType::MAP | ConvertedType::MAP_KEY_VALUE | ConvertedType::LIST => {
                return Err(general(format!(
                    "{converted} cannot be applied to primitive field '{name}'"
                )));
            }
        };
        if self.physical_type != required.0 {
            return Err(general(format!(
                "{converted} cannot annotate field '{name}' because it is not a {} field",
                required.1
            )));
        }
        Ok(())
    }

    fn check_decimal_precision_scale(&self) -> Result<()> {
        if !matches!(
            self.physical_type,
            PhysicalType::INT32
                | PhysicalType::INT64
                | PhysicalType::BYTE_ARRAY
                | PhysicalType::FIXED_LEN_BYTE_ARRAY
        ) {
            return Err(general(
                "DECIMAL can only annotate INT32, INT64, BYTE_ARRAY and FIXED_LEN_BYTE_ARRAY"
                    .to_string(),
            ));
        }
        let precision = match self.precision {
            Some(precision) if precision >= 1 => precision,
            Some(precision) => {
                return Err(general(format!("Invalid DECIMAL precision: {precision}")));
            }
            None => return Err(general("Missing DECIMAL precision".to_string())),
        };
        let scale = match self.scale {
            Some(scale) if scale >= 0 => scale,
            Some(scale) => return Err(general(format!("Invalid DECIMAL scale: {scale}"))),
            None => return Err(general("Missing DECIMAL scale".to_string())),
        };
        if scale > precision {
            return Err(general(format!(
                "Invalid DECIMAL: scale ({scale}) cannot be greater than precision ({precision})"
            )));
        }
        match self.physical_type {
            PhysicalType::INT32 if precision > 9 => Err(general(format!(
                "Cannot represent INT32 as DECIMAL with precision {precision}"
            ))),
            PhysicalType::INT64 if precision > 18 => Err(general(format!(
                "Cannot represent INT64 as DECIMAL with precision {precision}"
            ))),
            PhysicalType::FIXED_LEN_BYTE_ARRAY => {
                let length = self.length.unwrap_or(-1);
                let bits = length
                    .checked_mul(8)
                    .ok_or_else(|| general(format!("Invalid length {length} for Decimal")))?;
                // Maximum decimal digits representable by a signed `bits`-bit integer.
                let max_precision = (2f64.powi(bits - 1) - 1f64).log10().floor() as i32;
                if precision > max_precision {
                    return Err(general(format!(
                        "Cannot represent FIXED_LEN_BYTE_ARRAY as DECIMAL with length {length} and \
                         precision {precision}. The max precision can only be {max_precision}"
                    )));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

/// Rejects an integer logical type of a bit width the format does not have.
fn check_integer_width(logical_type: &LogicalType) -> Result<()> {
    match logical_type {
        LogicalType::Integer(int) if !matches!(int.bit_width, 8 | 16 | 32 | 64) => Err(general(
            "Bit width must be 8, 16, 32, or 64 for Integer logical type".to_string(),
        )),
        _ => Ok(()),
    }
}

/// A builder of a [`GroupType`]. Without a repetition the group is a root.
#[derive(Clone, Debug)]
pub struct GroupTypeBuilder<'a> {
    name: &'a str,
    repetition: Option<Repetition>,
    converted_type: Option<ConvertedType>,
    logical_type: Option<LogicalType>,
    fields: Vec<SchemaType>,
    field_id: Option<i32>,
}

impl GroupTypeBuilder<'_> {
    /// Sets the repetition; a group without one is a root.
    pub fn with_repetition(self, repetition: impl Into<Option<Repetition>>) -> Self {
        Self {
            repetition: repetition.into(),
            ..self
        }
    }

    /// Sets the converted type; when left out it is derived from the logical
    /// type.
    pub fn with_converted_type(self, converted_type: impl Into<Option<ConvertedType>>) -> Self {
        Self {
            converted_type: converted_type.into(),
            ..self
        }
    }

    /// Sets the logical type.
    pub fn with_logical_type(self, logical_type: impl Into<Option<LogicalType>>) -> Self {
        Self {
            logical_type: logical_type.into(),
            ..self
        }
    }

    /// Sets the fields.
    pub fn with_fields(self, fields: Vec<SchemaType>) -> Self {
        Self { fields, ..self }
    }

    /// Sets the field id.
    pub fn with_id(self, field_id: impl Into<Option<i32>>) -> Self {
        Self {
            field_id: field_id.into(),
            ..self
        }
    }

    /// Builds the group, or an error for more fields than the format can
    /// count, or for the fields of a FILE group that its specification does
    /// not allow.
    pub fn build(self) -> Result<GroupType> {
        if i32::try_from(self.fields.len()).is_err() {
            return Err(general(format!(
                "Group '{}' has {} fields, more than a schema can hold",
                self.name,
                self.fields.len()
            )));
        }
        if let Some(logical_type) = &self.logical_type {
            check_integer_width(logical_type)?;
        }
        if self.logical_type == Some(LogicalType::File) {
            validate_file_type_fields(self.name, &self.fields)?;
        }
        let converted_type = self
            .converted_type
            .or_else(|| converted_type_of(self.logical_type.as_ref()));
        Ok(GroupType {
            name: self.name.to_string(),
            repetition: self.repetition,
            converted_type,
            logical_type: self.logical_type,
            field_id: self.field_id,
            fields: self.fields,
        })
    }
}

/// Checks the fields of a FILE group: each is one of the fields its
/// specification names, OPTIONAL, primitive, of the physical and logical type
/// it gives.
fn validate_file_type_fields(name: &str, fields: &[SchemaType]) -> Result<()> {
    const VALID_FIELDS: [(&str, PhysicalType, bool); 6] = [
        ("uri", PhysicalType::BYTE_ARRAY, true),
        ("offset", PhysicalType::INT64, false),
        ("size", PhysicalType::INT64, false),
        ("content_type", PhysicalType::BYTE_ARRAY, true),
        ("checksum", PhysicalType::BYTE_ARRAY, true),
        ("inline", PhysicalType::BYTE_ARRAY, false),
    ];
    for field in fields {
        let field_name = field.name();
        let Some(&(_, physical, is_string)) = VALID_FIELDS.iter().find(|f| f.0 == field_name)
        else {
            return Err(general(format!(
                "FILE type group '{name}' contains unrecognized field '{field_name}'. \
                 Valid fields are: uri, offset, size, content_type, checksum, inline"
            )));
        };
        if field.repetition() != Some(Repetition::OPTIONAL) {
            return Err(general(format!(
                "FILE type field '{field_name}' must be OPTIONAL in group '{name}'"
            )));
        }
        let Some(primitive) = field.as_primitive() else {
            return Err(general(format!(
                "FILE type field '{field_name}' in group '{name}' must be a primitive type"
            )));
        };
        if primitive.physical_type() != physical {
            return Err(general(format!(
                "FILE type field '{field_name}' in group '{name}' must have physical type {physical:?}"
            )));
        }
        let logical = is_string.then_some(LogicalType::String);
        if primitive.logical_type() != logical.as_ref() {
            return Err(general(format!(
                "FILE type field '{field_name}' in group '{name}' must have logical type {logical:?}"
            )));
        }
    }
    Ok(())
}

/// A Thrift `SchemaElement`: one node of a schema, with its number of fields
/// in place of the fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchemaElement<'a> {
    /// Field 1, `type`: the physical type of a primitive.
    pub physical_type: Option<PhysicalType>,
    /// Field 2: the length of a `FIXED_LEN_BYTE_ARRAY`.
    pub type_length: Option<i32>,
    /// Field 3, `repetition_type`: absent for the root.
    pub repetition: Option<Repetition>,
    /// Field 4.
    pub name: &'a str,
    /// Field 5: the number of fields of a group.
    pub num_children: Option<i32>,
    /// Field 6.
    pub converted_type: Option<ConvertedType>,
    /// Field 7.
    pub scale: Option<i32>,
    /// Field 8.
    pub precision: Option<i32>,
    /// Field 9.
    pub field_id: Option<i32>,
    /// Field 10.
    pub logical_type: Option<LogicalType>,
}

/// The nodes of a schema in the order of the Thrift `FileMetaData.schema`
/// list (see [`SchemaDescriptor::schema_elements`]).
#[derive(Clone, Debug)]
pub struct SchemaElements<'a> {
    root: Option<&'a GroupType>,
    stack: Vec<std::slice::Iter<'a, SchemaType>>,
}

impl<'a> Iterator for SchemaElements<'a> {
    type Item = SchemaElement<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if let Some(root) = self.root.take() {
            self.stack.push(root.fields().iter());
            return Some(root.schema_element());
        }
        loop {
            let top = self.stack.last_mut()?;
            let Some(node) = top.next() else {
                self.stack.pop();
                continue;
            };
            if let SchemaType::Group(group) = node {
                self.stack.push(group.fields().iter());
            }
            return Some(node.schema_element());
        }
    }
}

/// A group whose fields are being read by [`schema_from_elements`].
struct PendingGroup<'a> {
    element: SchemaElement<'a>,
    remaining: usize,
    fields: Vec<SchemaType>,
}

impl PendingGroup<'_> {
    fn build(self, is_root: bool) -> Result<GroupType> {
        let element = self.element;
        let mut builder = GroupType::builder(element.name)
            .with_converted_type(element.converted_type)
            .with_logical_type(element.logical_type)
            .with_fields(self.fields)
            .with_id(element.field_id);
        // Some writers set a repetition on the root; it is not kept.
        if !is_root {
            let Some(repetition) = element.repetition else {
                return Err(general(
                    "Repetition level must be defined for non-root types".to_string(),
                ));
            };
            builder = builder.with_repetition(repetition);
        }
        builder.build()
    }
}

/// Builds a node without fields: a primitive, or an empty group.
fn leaf_from_element(mut element: SchemaElement<'_>) -> Result<SchemaType> {
    let Some(repetition) = element.repetition else {
        return Err(general(
            "Repetition level must be defined for a primitive type".to_string(),
        ));
    };
    if let (Some(logical_type), Some(physical_type)) =
        (&element.logical_type, element.physical_type)
        && !logical_type_applies(logical_type, physical_type, element.type_length)
    {
        // The specification: a reader ignores a logical type on a physical
        // type it does not define it for, and the column order with it,
        // and reads the physical type, as it does an unknown logical type
        // (Arrow C++ drops such a logical type too). The converted type it
        // implies goes with it; another one is the annotation for older
        // readers, kept as next to an unknown logical type.
        let field_id = logical_type_field_id(logical_type);
        if element.converted_type.is_none()
            || element.converted_type == converted_type_of(Some(logical_type))
        {
            element.converted_type = None;
            element.logical_type = Some(LogicalType::_Unknown { field_id });
        } else {
            element.logical_type = None;
        }
    }
    match element.physical_type {
        Some(physical_type) => Ok(PrimitiveType::builder(element.name, physical_type)
            .with_repetition(repetition)
            .with_converted_type(element.converted_type)
            .with_logical_type(element.logical_type)
            .with_length(element.type_length)
            .with_precision(element.precision)
            .with_scale(element.scale)
            .with_id(element.field_id)
            .build()?
            .into()),
        None => Ok(GroupType::builder(element.name)
            .with_repetition(repetition)
            .with_converted_type(element.converted_type)
            .with_logical_type(element.logical_type)
            .with_id(element.field_id)
            .build()?
            .into()),
    }
}

/// Whether the specification defines `logical_type` on a leaf of
/// `physical_type` (of `length` bytes, for a `FIXED_LEN_BYTE_ARRAY`), as
/// Arrow C++'s `LogicalType::is_applicable` judges it, except for decimals.
/// Parameters are not judged here (a decimal scale above its precision, or
/// a precision that its type cannot hold): the builder rejects them.
fn logical_type_applies(
    logical_type: &LogicalType,
    physical_type: PhysicalType,
    length: Option<i32>,
) -> bool {
    use PhysicalType as P;
    let flba = |len: i32| physical_type == P::FIXED_LEN_BYTE_ARRAY && length == Some(len);
    match logical_type {
        LogicalType::String
        | LogicalType::Enum
        | LogicalType::Json
        | LogicalType::Bson
        | LogicalType::Geometry(_)
        | LogicalType::Geography(_) => physical_type == P::BYTE_ARRAY,
        LogicalType::Map | LogicalType::List | LogicalType::Variant(_) | LogicalType::File => false,
        // A precision the type cannot hold is wrong, not unknown: reading
        // the integers without their scale would misread every value
        // (DuckDB reads them as wider decimals; Arrow C++ drops the type).
        LogicalType::Decimal(_) => matches!(
            physical_type,
            P::INT32 | P::INT64 | P::BYTE_ARRAY | P::FIXED_LEN_BYTE_ARRAY
        ),
        LogicalType::Date => physical_type == P::INT32,
        LogicalType::Time(t) => match t.unit {
            TimeUnit::MILLIS => physical_type == P::INT32,
            TimeUnit::MICROS | TimeUnit::NANOS => physical_type == P::INT64,
        },
        LogicalType::Timestamp(_) => physical_type == P::INT64,
        LogicalType::Integer(int) => match physical_type {
            P::INT32 => int.bit_width <= 32,
            P::INT64 => int.bit_width == 64,
            _ => false,
        },
        LogicalType::Uuid => flba(16),
        LogicalType::Float16 => flba(2),
        LogicalType::Unknown | LogicalType::_Unknown { .. } => true,
    }
}

/// The member of the Thrift `LogicalType` union that holds `logical_type`.
fn logical_type_field_id(logical_type: &LogicalType) -> i16 {
    match logical_type {
        LogicalType::String => 1,
        LogicalType::Map => 2,
        LogicalType::List => 3,
        LogicalType::Enum => 4,
        LogicalType::Decimal(_) => 5,
        LogicalType::Date => 6,
        LogicalType::Time(_) => 7,
        LogicalType::Timestamp(_) => 8,
        LogicalType::Integer(_) => 10,
        LogicalType::Unknown => 11,
        LogicalType::Json => 12,
        LogicalType::Bson => 13,
        LogicalType::Uuid => 14,
        LogicalType::Float16 => 15,
        LogicalType::Variant(_) => 16,
        LogicalType::Geometry(_) => 17,
        LogicalType::Geography(_) => 18,
        LogicalType::File => 19,
        LogicalType::_Unknown { field_id } => *field_id,
    }
}

/// Rebuilds a schema tree from the Thrift `FileMetaData.schema` list: the
/// first element is the root (its repetition is ignored, and without children
/// it is an empty schema), an element with children is a group, and one
/// without is a primitive when it has a physical type and an empty group
/// otherwise.
///
/// A leaf whose logical type the specification does not define on its
/// physical type (UUID on an `INT32`, a timestamp on a
/// `FIXED_LEN_BYTE_ARRAY`) reads as one of an unknown logical type,
/// [`LogicalType::_Unknown`] with the union member of the type, which
/// readers read as the physical type and whose column order is undefined;
/// the converted type that logical type implies is dropped with it.
///
/// Errors on a list that is not exactly one tree, a node other than the root
/// without a repetition, a negative number of children, nesting deeper than
/// [`MAX_SCHEMA_DEPTH`], and annotations the builders reject.
pub fn schema_from_elements(elements: Vec<SchemaElement<'_>>) -> Result<GroupType> {
    let num_elements = elements.len();
    let mut elements = elements.into_iter();
    let Some(root) = elements.next() else {
        return Err(general(
            "Expected exactly one root node, but found 0".to_string(),
        ));
    };
    let root_children = match root.num_children {
        None | Some(0) => {
            if elements.len() > 0 {
                return Err(general(format!(
                    "Expected exactly one root node, but the root has no children and {} more elements follow",
                    elements.len()
                )));
            }
            return GroupType::builder(root.name).build();
        }
        Some(n) => children_count(n, elements.len())?,
    };
    check_element_logical_type(&root)?;
    // Reserve only a small initial slice per group: reserving full claimed
    // counts upfront can exceed memory budgets before an invalid element fails.
    const INITIAL_GROUP_CAP: usize = 64;
    if root_children == elements.len()
        && elements
            .as_slice()
            .iter()
            .all(|e| matches!(e.num_children, None | Some(0)))
    {
        let mut fields = Vec::with_capacity(root_children.min(INITIAL_GROUP_CAP));
        for element in elements {
            check_element_logical_type(&element)?;
            fields.push(leaf_from_element(element)?);
        }
        return PendingGroup {
            element: root,
            remaining: 0,
            fields,
        }
        .build(true);
    }
    let mut stack = vec![PendingGroup {
        element: root,
        remaining: root_children,
        fields: Vec::with_capacity(root_children.min(INITIAL_GROUP_CAP)),
    }];

    for (index, element) in (1..num_elements).zip(elements.by_ref()) {
        if stack.is_empty() {
            return Err(general(format!(
                "Expected exactly one root node, but element {index} follows the end of the root"
            )));
        }
        check_element_logical_type(&element)?;
        let mut node = match element.num_children {
            None | Some(0) => leaf_from_element(element)?,
            Some(n) => {
                if stack.len() >= MAX_SCHEMA_DEPTH {
                    return Err(general(format!(
                        "Schema is nested deeper than {MAX_SCHEMA_DEPTH} levels"
                    )));
                }
                let remaining = children_count(n, num_elements - index - 1)?;
                stack.push(PendingGroup {
                    element,
                    remaining,
                    fields: Vec::with_capacity(remaining.min(INITIAL_GROUP_CAP)),
                });
                continue;
            }
        };
        // Attach the finished node, and every group it finishes, to its parent.
        loop {
            let Some(parent) = stack.last_mut() else {
                return Err(general("Schema has a node outside the root".to_string()));
            };
            parent.fields.push(node);
            parent.remaining -= 1;
            if parent.remaining > 0 {
                break;
            }
            let Some(done) = stack.pop() else { break };
            let is_root = stack.is_empty();
            let group = done.build(is_root)?;
            if is_root {
                if elements.len() > 0 {
                    return Err(general(format!(
                        "Expected exactly one root node, but {} more elements follow the root",
                        elements.len()
                    )));
                }
                return Ok(group);
            }
            node = SchemaType::Group(group);
        }
    }
    Err(general(format!(
        "Schema ended with {} groups missing fields",
        stack.len()
    )))
}

/// Converts a `num_children`, which must fit in the `remaining` elements.
fn children_count(n: i32, remaining: usize) -> Result<usize> {
    let count = usize::try_from(n).map_err(|e| general(format!("Integer overflow: {e}")))?;
    if count > remaining {
        return Err(general(format!(
            "Schema children count {count} exceeds remaining schema elements {remaining}"
        )));
    }
    Ok(count)
}

fn check_element_logical_type(element: &SchemaElement<'_>) -> Result<()> {
    element
        .logical_type
        .as_ref()
        .map_or(Ok(()), check_integer_width)
}

/// The path of a column: the names from a root field down to the leaf.
#[derive(Clone, PartialEq, Debug, Eq, Hash)]
pub struct ColumnPath {
    parts: Vec<String>,
}

impl ColumnPath {
    /// Creates a path from its names.
    pub fn new(parts: Vec<String>) -> Self {
        Self { parts }
    }

    /// Returns the names.
    #[inline]
    pub fn parts(&self) -> &[String] {
        &self.parts
    }
}

impl fmt::Display for ColumnPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, part) in self.parts.iter().enumerate() {
            if i > 0 {
                f.write_str(".")?;
            }
            f.write_str(part)?;
        }
        Ok(())
    }
}

impl From<Vec<String>> for ColumnPath {
    fn from(parts: Vec<String>) -> Self {
        Self { parts }
    }
}

impl From<&str> for ColumnPath {
    /// The path of a root field.
    fn from(name: &str) -> Self {
        Self::from(name.to_string())
    }
}

impl From<String> for ColumnPath {
    /// The path of a root field.
    fn from(name: String) -> Self {
        Self { parts: vec![name] }
    }
}

/// Metadata for one flattened leaf column in a [`SchemaDescriptor`]: its
/// [`PrimitiveType`], dot-separated [`ColumnPath`], and Dremel level bounds.
///
/// [`Self::max_def_level`] and [`Self::max_rep_level`] give the maximum
/// definition and repetition levels encoded in this leaf's pages, and
/// [`Self::repeated_ancestor_def_level`] gives the definition level of the
/// nearest repeated ancestor (used when skipping or assembling nested rows).
/// Convenience accessors delegate physical, logical, decimal, and sort-order
/// queries to [`Self::primitive`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnDescriptor {
    primitive: Arc<PrimitiveType>,
    max_def_level: i16,
    max_rep_level: i16,
    repeated_ancestor_def_level: i16,
    path: ColumnPath,
}

impl ColumnDescriptor {
    /// Creates the descriptor of a leaf of `primitive`.
    pub fn new(
        primitive: Arc<PrimitiveType>,
        max_def_level: i16,
        max_rep_level: i16,
        path: ColumnPath,
    ) -> Self {
        Self {
            primitive,
            max_def_level,
            max_rep_level,
            repeated_ancestor_def_level: 0,
            path,
        }
    }

    /// Returns the maximum definition level.
    #[inline]
    pub fn max_def_level(&self) -> i16 {
        self.max_def_level
    }

    /// Returns the maximum repetition level.
    #[inline]
    pub fn max_rep_level(&self) -> i16 {
        self.max_rep_level
    }

    /// Returns the definition level of the nearest repeated ancestor (the
    /// leaf itself included), 0 when there is none.
    #[inline]
    pub fn repeated_ancestor_def_level(&self) -> i16 {
        self.repeated_ancestor_def_level
    }

    /// Sets [`Self::repeated_ancestor_def_level`], which [`Self::new`] sets
    /// to 0, for a descriptor made apart from its schema.
    #[must_use]
    pub fn with_repeated_ancestor_def_level(mut self, level: i16) -> Self {
        self.repeated_ancestor_def_level = level;
        self
    }

    /// Returns the path.
    #[inline]
    pub fn path(&self) -> &ColumnPath {
        &self.path
    }

    /// Returns the leaf's primitive type.
    #[inline]
    pub fn primitive(&self) -> &PrimitiveType {
        &self.primitive
    }

    /// Returns the name of the leaf.
    #[inline]
    pub fn name(&self) -> &str {
        self.primitive.name()
    }

    /// Returns the repetition of the leaf.
    #[inline]
    pub fn repetition(&self) -> Repetition {
        self.primitive.repetition()
    }

    /// Returns the converted type, if set.
    #[inline]
    pub fn converted_type(&self) -> Option<ConvertedType> {
        self.primitive.converted_type()
    }

    /// Returns the logical type, if set.
    #[inline]
    pub fn logical_type(&self) -> Option<&LogicalType> {
        self.primitive.logical_type()
    }

    /// Returns the field id, if set.
    #[inline]
    pub fn field_id(&self) -> Option<i32> {
        self.primitive.field_id()
    }

    /// Returns the physical type.
    #[inline]
    pub fn physical_type(&self) -> PhysicalType {
        self.primitive.physical_type()
    }

    /// Returns the length of a `FIXED_LEN_BYTE_ARRAY`, if set.
    #[inline]
    pub fn type_length(&self) -> Option<i32> {
        self.primitive.type_length()
    }

    /// Returns the decimal precision, if set.
    #[inline]
    pub fn precision(&self) -> Option<i32> {
        self.primitive.precision()
    }

    /// Returns the decimal scale, if set.
    #[inline]
    pub fn scale(&self) -> Option<i32> {
        self.primitive.scale()
    }

    /// Returns the sort order of the values, from the logical, converted and
    /// physical type.
    #[inline]
    pub fn sort_order(&self) -> SortOrder {
        self.primitive.sort_order()
    }
}

/// The validated schema of a Parquet file: the root [`GroupType`] paired with
/// one [`ColumnDescriptor`] per primitive leaf in depth-first order.
///
/// Construct from a root group with [`Self::try_new`] (which computes each
/// leaf's [`ColumnPath`], maximum definition/repetition levels, and repeated
/// ancestor definition level). Flatten back to Thrift `SchemaElement` entries
/// via [`Self::schema_elements`], or rebuild a root group from Thrift elements
/// via [`schema_from_elements`].
///
/// # Example
///
/// ```
/// use par1_format::schema::{
///     GroupType, PrimitiveType, SchemaDescriptor, schema_from_elements,
/// };
/// use par1_format::types::{LogicalType, PhysicalType, Repetition};
///
/// let id = PrimitiveType::builder("id", PhysicalType::INT64)
///     .with_repetition(Repetition::REQUIRED)
///     .build()?;
/// let tag = PrimitiveType::builder("tag", PhysicalType::BYTE_ARRAY)
///     .with_repetition(Repetition::OPTIONAL)
///     .with_logical_type(LogicalType::String)
///     .build()?;
/// let root = GroupType::builder("record")
///     .with_fields(vec![id.into(), tag.into()])
///     .build()?;
///
/// let schema = SchemaDescriptor::try_new(root)?;
/// assert_eq!(schema.num_columns(), 2);
/// assert_eq!(schema.column(0).max_def_level(), 0);
/// assert_eq!(schema.column(1).max_def_level(), 1);
///
/// let elements = schema.schema_elements().collect();
/// let rebuilt = SchemaDescriptor::try_new(schema_from_elements(elements)?)?;
/// assert_eq!(rebuilt, schema);
/// # Ok::<(), par1_format::errors::ParquetError>(())
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct SchemaDescriptor {
    root: GroupType,
    leaves: Vec<Arc<ColumnDescriptor>>,
    num_nodes: usize,
}

impl fmt::Debug for SchemaDescriptor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SchemaDescriptor")
            .field("root", &self.root)
            .finish()
    }
}

impl SchemaDescriptor {
    /// Creates the descriptor of the schema `root`.
    ///
    /// # Panics
    ///
    /// Panics where [`Self::try_new`] errors.
    pub fn new(root: GroupType) -> Self {
        match Self::try_new(root) {
            Ok(descriptor) => descriptor,
            Err(e) => panic!("invalid schema: {e}"),
        }
    }

    /// Creates the descriptor of the schema `root`, or an error when a node
    /// below the root has no repetition or a level exceeds `i16::MAX`.
    pub fn try_new(root: GroupType) -> Result<Self> {
        let mut builder = LeafBuilder {
            leaves: Vec::with_capacity(root.fields().len()),
            path: Vec::new(),
            num_nodes: 1,
        };
        for field in root.fields() {
            builder.visit(field, SchemaLevels::default())?;
        }
        Ok(Self {
            leaves: builder.leaves,
            num_nodes: builder.num_nodes,
            root,
        })
    }

    /// Returns the descriptor of leaf `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i >= self.num_columns()`.
    #[inline]
    pub fn column(&self, i: usize) -> &Arc<ColumnDescriptor> {
        &self.leaves[i]
    }

    /// Returns the descriptors of the leaves.
    #[inline]
    pub fn columns(&self) -> &[Arc<ColumnDescriptor>] {
        &self.leaves
    }

    /// Returns the number of leaves.
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.leaves.len()
    }

    /// Returns the root group of the schema.
    #[inline]
    pub fn root(&self) -> &GroupType {
        &self.root
    }

    /// Returns the name of the root.
    #[inline]
    pub fn name(&self) -> &str {
        self.root.name()
    }

    /// Returns the number of nodes of the tree, the root included: the length
    /// of the Thrift `FileMetaData.schema` list.
    #[inline]
    pub fn num_schema_elements(&self) -> usize {
        self.num_nodes
    }

    /// Returns the nodes of the tree depth-first, each followed by its
    /// fields: the order of the Thrift `FileMetaData.schema` list.
    pub fn schema_elements(&self) -> SchemaElements<'_> {
        SchemaElements {
            root: Some(&self.root),
            stack: Vec::new(),
        }
    }

    /// Approximate heap bytes owned by this schema descriptor (tree nodes,
    /// names, and per-leaf descriptors with column paths), excluding
    /// `size_of::<Self>()`.
    pub fn heap_size(&self) -> usize {
        fn tree(ty: &SchemaType) -> usize {
            size_of::<SchemaType>() + ty.name().len() + ty.fields().iter().map(tree).sum::<usize>()
        }
        let leaves: usize = self
            .leaves
            .iter()
            .map(|leaf| {
                let parts = leaf.path().parts();
                // An `Arc` stores strong and weak counts alongside its payload.
                2 * size_of::<usize>()
                    + size_of_val(leaf.as_ref())
                    + size_of_val(parts)
                    + parts.iter().map(String::len).sum::<usize>()
            })
            .sum();
        self.root.name().len() + self.root.fields().iter().map(tree).sum::<usize>() + leaves
    }
}

#[derive(Clone, Copy, Default)]
struct SchemaLevels {
    max_rep: i16,
    max_def: i16,
    repeated_ancestor_def: i16,
}

struct LeafBuilder<'a> {
    leaves: Vec<Arc<ColumnDescriptor>>,
    path: Vec<&'a str>,
    num_nodes: usize,
}

impl<'a> LeafBuilder<'a> {
    fn visit(&mut self, node: &'a SchemaType, mut levels: SchemaLevels) -> Result<()> {
        let overflow = || {
            general(format!(
                "Schema levels exceed {} at '{}'",
                i16::MAX,
                node.name()
            ))
        };
        self.num_nodes += 1;
        match node.repetition() {
            None => {
                return Err(general(format!(
                    "Field '{}' below the root has no repetition",
                    node.name()
                )));
            }
            Some(Repetition::REQUIRED) => {}
            Some(Repetition::OPTIONAL) => {
                levels.max_def = levels.max_def.checked_add(1).ok_or_else(overflow)?;
            }
            Some(Repetition::REPEATED) => {
                levels.max_def = levels.max_def.checked_add(1).ok_or_else(overflow)?;
                levels.max_rep = levels.max_rep.checked_add(1).ok_or_else(overflow)?;
                levels.repeated_ancestor_def = levels.max_def;
            }
        }
        match node {
            SchemaType::Primitive(primitive) => {
                let path = if self.path.is_empty() {
                    vec![primitive.name().to_string()]
                } else {
                    let mut parts = Vec::with_capacity(self.path.len() + 1);
                    parts.extend(self.path.iter().map(|s| (*s).to_string()));
                    parts.push(primitive.name().to_string());
                    parts
                };
                self.leaves.push(Arc::new(ColumnDescriptor {
                    primitive: Arc::clone(primitive),
                    max_def_level: levels.max_def,
                    max_rep_level: levels.max_rep,
                    repeated_ancestor_def_level: levels.repeated_ancestor_def,
                    path: ColumnPath::new(path),
                }));
            }
            SchemaType::Group(group) => {
                self.path.push(node.name());
                for field in group.fields() {
                    self.visit(field, levels)?;
                }
                self.path.pop();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{
        converted_from_parquet, logical_from_parquet, parquet_logical_types, physical_from_parquet,
        repetition_from_parquet,
    };
    use parquet::basic as pq;
    use parquet::schema::parser::parse_message_type;
    use parquet::schema::types as pqs;

    fn opt_non_neg(v: i32) -> Option<i32> {
        (v >= 0).then_some(v)
    }

    /// Builds the native tree of a `parquet` tree through the builders.
    pub(crate) fn native_from_parquet(t: &pqs::Type) -> SchemaType {
        let info = t.get_basic_info();
        let logical = info.logical_type_ref().map(logical_from_parquet);
        let converted = converted_from_parquet(info.converted_type());
        let id = info.has_id().then(|| info.id());
        match t {
            pqs::Type::PrimitiveType {
                physical_type,
                type_length,
                scale,
                precision,
                ..
            } => PrimitiveType::builder(t.name(), physical_from_parquet(*physical_type))
                .with_repetition(repetition_from_parquet(info.repetition()))
                .with_logical_type(logical)
                .with_converted_type(converted)
                .with_length(opt_non_neg(*type_length))
                .with_precision(opt_non_neg(*precision))
                .with_scale(opt_non_neg(*scale))
                .with_id(id)
                .build()
                .unwrap()
                .into(),
            pqs::Type::GroupType { fields, .. } => {
                let fields = fields.iter().map(|f| native_from_parquet(f)).collect();
                let mut b = GroupType::builder(t.name())
                    .with_logical_type(logical)
                    .with_converted_type(converted)
                    .with_fields(fields)
                    .with_id(id);
                if info.has_repetition() {
                    b = b.with_repetition(repetition_from_parquet(info.repetition()));
                }
                b.build().unwrap().into()
            }
        }
    }

    pub(crate) fn native_root_from_parquet(t: &pqs::Type) -> GroupType {
        match native_from_parquet(t) {
            SchemaType::Group(g) => g,
            SchemaType::Primitive(_) => panic!("expected group root"),
        }
    }

    /// Asserts that a native node has the annotations of a `parquet` node.
    fn assert_same_node(n: &SchemaType, o: &pqs::Type) {
        let oi = o.get_basic_info();
        assert_eq!(n.name(), oi.name());
        assert_eq!(
            n.repetition().is_some(),
            oi.has_repetition(),
            "{}",
            oi.name()
        );
        if oi.has_repetition() {
            assert_eq!(
                n.repetition().unwrap().to_string(),
                oi.repetition().to_string()
            );
        }
        assert_eq!(
            n.converted_type(),
            converted_from_parquet(oi.converted_type())
        );
        assert_eq!(
            n.logical_type(),
            oi.logical_type_ref().map(logical_from_parquet).as_ref()
        );
        assert_eq!(n.field_id(), oi.has_id().then(|| oi.id()));
        assert_eq!(n.is_primitive(), o.is_primitive());
        if let Some(p) = n.as_primitive() {
            assert_eq!(p.sort_order().to_string(), oi.sort_order().to_string());
            assert_eq!(
                p.physical_type().to_string(),
                o.get_physical_type().to_string()
            );
            assert_eq!(p.precision().unwrap_or(-1), o.get_precision());
            assert_eq!(p.scale().unwrap_or(-1), o.get_scale());
        } else {
            assert_eq!(n.fields().len(), o.get_fields().len());
        }
    }

    /// Asserts that two descriptors agree on every leaf.
    fn assert_same_descriptor(n: &SchemaDescriptor, o: &pqs::SchemaDescriptor) {
        assert_eq!(n.name(), o.name());
        assert_eq!(n.num_columns(), o.num_columns());
        for i in 0..o.num_columns() {
            let (nc, oc) = (n.column(i), o.column(i));
            assert_eq!(nc.path().parts(), oc.path().parts());
            assert_eq!(nc.path().to_string(), oc.path().string());
            assert_eq!(nc.name(), oc.name());
            assert_eq!(nc.max_def_level(), oc.max_def_level(), "{}", oc.path());
            assert_eq!(nc.max_rep_level(), oc.max_rep_level(), "{}", oc.path());
            assert_eq!(
                nc.repeated_ancestor_def_level(),
                oc.repeated_ancestor_def_level(),
                "{}",
                oc.path()
            );
            assert_eq!(
                nc.physical_type().to_string(),
                oc.physical_type().to_string()
            );
            assert_eq!(nc.type_length().unwrap_or(-1), oc.type_length());
            assert_eq!(nc.precision().unwrap_or(-1), oc.type_precision());
            assert_eq!(nc.scale().unwrap_or(-1), oc.type_scale());
            assert_eq!(
                nc.converted_type(),
                converted_from_parquet(oc.converted_type())
            );
            assert_eq!(
                nc.logical_type(),
                oc.logical_type_ref().map(logical_from_parquet).as_ref()
            );
            assert_eq!(nc.sort_order().to_string(), oc.sort_order().to_string());
            assert_same_node(&SchemaType::from(nc.primitive().clone()), oc.self_type());
        }
    }

    /// The nodes of a `parquet` tree in its writer's order, as elements.
    fn parquet_elements<'a>(t: &'a pqs::Type, out: &mut Vec<SchemaElement<'a>>) {
        let info = t.get_basic_info();
        let mut element = SchemaElement {
            physical_type: None,
            type_length: None,
            repetition: info
                .has_repetition()
                .then(|| repetition_from_parquet(info.repetition())),
            name: t.name(),
            num_children: None,
            converted_type: converted_from_parquet(info.converted_type()),
            scale: None,
            precision: None,
            field_id: info.has_id().then(|| info.id()),
            logical_type: info.logical_type_ref().map(logical_from_parquet),
        };
        match t {
            pqs::Type::PrimitiveType {
                physical_type,
                type_length,
                scale,
                precision,
                ..
            } => {
                element.physical_type = Some(physical_from_parquet(*physical_type));
                element.type_length = opt_non_neg(*type_length);
                element.scale = opt_non_neg(*scale);
                element.precision = opt_non_neg(*precision);
                out.push(element);
            }
            pqs::Type::GroupType { fields, .. } => {
                element.num_children = Some(fields.len() as i32);
                out.push(element);
                for f in fields {
                    parquet_elements(f, out);
                }
            }
        }
    }

    const MESSAGES: &[&str] = &[
        "message empty {}",
        "message flat {
            required int32 a;
            optional int64 b = 7;
            required boolean c;
            optional float d;
            optional double e = 0;
            optional int96 f;
            optional binary g (STRING) = -3;
            optional fixed_len_byte_array(16) h (UUID);
            optional fixed_len_byte_array(2) i (FLOAT16);
            required fixed_len_byte_array(12) j (INTERVAL);
            optional binary k (ENUM);
            optional binary l (JSON);
            optional binary m (BSON);
            optional binary n;
            repeated int32 o;
        }",
        "message decimals {
            required int32 d1 (DECIMAL(9,2));
            optional int64 d2 (DECIMAL(18,4)) = 3;
            optional fixed_len_byte_array(16) d3 (DECIMAL(38,10));
            optional fixed_len_byte_array(5) d4 (DECIMAL(11,0));
            optional binary d5 (DECIMAL(50,49));
            optional int32 d6 (DECIMAL(1,1));
        }",
        "message times {
            optional int32 date (DATE);
            optional int32 t1 (TIME(MILLIS,false));
            optional int64 t2 (TIME(MICROS,true));
            optional int64 t3 (TIME(NANOS,false));
            optional int64 ts1 (TIMESTAMP(MILLIS,true));
            optional int64 ts2 (TIMESTAMP(MICROS,false));
            optional int64 ts3 (TIMESTAMP(NANOS,true)) = 12;
            optional int64 ts4 (TIMESTAMP_MICROS);
            optional int32 tm (TIME_MILLIS);
        }",
        "message ints {
            required int32 i8 (INTEGER(8,true));
            required int32 u8 (INTEGER(8,false));
            required int32 i16 (INTEGER(16,true));
            required int32 u16 (INTEGER(16,false));
            required int32 i32 (INTEGER(32,true));
            required int32 u32 (INTEGER(32,false));
            required int64 i64 (INTEGER(64,true));
            required int64 u64 (INTEGER(64,false));
            required int32 c8 (INT_8);
            required int64 cu64 (UINT_64);
        }",
        "message nested {
            optional group list (LIST) = 1 {
                repeated group list {
                    optional int32 element = 2;
                }
            }
            required group map (MAP) = 3 {
                repeated group key_value {
                    required binary key (STRING);
                    optional group value {
                        optional int64 x;
                        repeated group y {
                            required double z;
                            optional group w (LIST) {
                                repeated group list {
                                    required binary element (UTF8);
                                }
                            }
                        }
                    }
                }
            }
            optional group s {
                required group t {
                    optional group u {
                        required int32 v;
                        optional int32 v2;
                    }
                }
                repeated int64 r;
            }
            repeated group rr {
                repeated group rrr {
                    repeated boolean leaf;
                }
            }
            optional group legacy_map (MAP_KEY_VALUE) {
                repeated group map {
                    required int32 key;
                    optional int32 value;
                }
            }
            optional group legacy_list (LIST) {
                repeated int32 array;
            }
            optional group empty {}
            required int32 tail;
        }",
    ];

    #[test]
    fn descriptors_agree_with_parquet() {
        for message in MESSAGES {
            let reference = Arc::new(parse_message_type(message).unwrap());
            let native = native_root_from_parquet(&reference);
            let o = pqs::SchemaDescriptor::new(Arc::clone(&reference));
            let n = SchemaDescriptor::new(native.clone());
            assert_same_descriptor(&n, &o);

            let mut expected = Vec::new();
            parquet_elements(&reference, &mut expected);
            let elements: Vec<_> = n.schema_elements().collect();
            assert_eq!(elements.len(), n.num_schema_elements());
            assert_eq!(elements, expected);

            let rebuilt = schema_from_elements(elements).unwrap();
            assert_eq!(rebuilt, native, "{message}");
        }
    }

    fn leaf(name: &str, t: PhysicalType) -> PrimitiveTypeBuilder<'_> {
        PrimitiveType::builder(name, t)
    }

    #[test]
    fn hand_built_schema_agrees_with_parquet() {
        let list = GroupType::builder("tags")
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::List)
            .with_id(4)
            .with_fields(vec![
                GroupType::builder("list")
                    .with_repetition(Repetition::REPEATED)
                    .with_fields(vec![
                        leaf("element", PhysicalType::BYTE_ARRAY)
                            .with_logical_type(LogicalType::String)
                            .build()
                            .unwrap()
                            .into(),
                    ])
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap();
        let map = GroupType::builder("attrs")
            .with_repetition(Repetition::REQUIRED)
            .with_logical_type(LogicalType::Map)
            .with_fields(vec![
                GroupType::builder("key_value")
                    .with_repetition(Repetition::REPEATED)
                    .with_fields(vec![
                        leaf("key", PhysicalType::INT32)
                            .with_repetition(Repetition::REQUIRED)
                            .with_logical_type(LogicalType::integer(16, false))
                            .build()
                            .unwrap()
                            .into(),
                        leaf("value", PhysicalType::FIXED_LEN_BYTE_ARRAY)
                            .with_length(9)
                            .with_precision(20)
                            .with_scale(3)
                            .with_logical_type(LogicalType::decimal(3, 20))
                            .build()
                            .unwrap()
                            .into(),
                    ])
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap();
        let fields = vec![
            leaf("id", PhysicalType::INT64)
                .with_repetition(Repetition::REQUIRED)
                .with_id(1)
                .build()
                .unwrap()
                .into(),
            leaf("ts", PhysicalType::INT64)
                .with_logical_type(LogicalType::timestamp(true, TimeUnit::MICROS))
                .with_id(2)
                .build()
                .unwrap()
                .into(),
            leaf("price", PhysicalType::INT32)
                .with_converted_type(ConvertedType::DECIMAL)
                .with_logical_type(LogicalType::decimal(2, 7))
                .with_precision(7)
                .with_scale(2)
                .build()
                .unwrap()
                .into(),
            list.into(),
            map.into(),
        ];
        let native = GroupType::builder("spark_schema")
            .with_fields(fields)
            .build()
            .unwrap();
        let reference = parse_message_type(
            "message spark_schema {
                required int64 id = 1;
                optional int64 ts (TIMESTAMP(MICROS,true)) = 2;
                optional int32 price (DECIMAL(7,2));
                optional group tags (LIST) = 4 {
                    repeated group list {
                        optional binary element (STRING);
                    }
                }
                required group attrs (MAP) {
                    repeated group key_value {
                        required int32 key (INTEGER(16,false));
                        optional fixed_len_byte_array(9) value (DECIMAL(20,3));
                    }
                }
            }",
        )
        .unwrap();
        let n = SchemaDescriptor::new(native);
        let o = pqs::SchemaDescriptor::new(Arc::new(reference));
        assert_same_descriptor(&n, &o);
    }

    fn primitive_settings() -> Vec<(i32, i32, i32)> {
        let mut v = Vec::new();
        for length in [-1, 0, 2, 5, 12, 16] {
            for (precision, scale) in [
                (-1, -1),
                (1, 0),
                (9, 2),
                (11, 11),
                (18, 4),
                (38, 10),
                (5, 6),
                (0, 0),
            ] {
                v.push((length, precision, scale));
            }
        }
        v
    }

    #[test]
    fn primitive_builder_agrees_with_parquet() {
        let mut logical: Vec<Option<pq::LogicalType>> =
            parquet_logical_types().into_iter().map(Some).collect();
        logical.extend([
            None,
            Some(pq::LogicalType::decimal(2, 9)),
            Some(pq::LogicalType::decimal(10, 38)),
            Some(pq::LogicalType::decimal(11, 11)),
            Some(pq::LogicalType::decimal(-1, -1)),
        ]);
        let settings = primitive_settings();
        let mut built = 0;
        for o_logical in &logical {
            let n_logical = o_logical.as_ref().map(logical_from_parquet);
            for &o_converted in pq::ConvertedType::VARIANTS {
                let n_converted = converted_from_parquet(o_converted);
                for &o_physical in pq::Type::VARIANTS {
                    let n_physical = physical_from_parquet(o_physical);
                    for &(length, precision, scale) in &settings {
                        let o = pqs::Type::primitive_type_builder("f", o_physical)
                            .with_logical_type(o_logical.clone())
                            .with_converted_type(o_converted)
                            .with_length(length)
                            .with_precision(precision)
                            .with_scale(scale)
                            .build();
                        let n = leaf("f", n_physical)
                            .with_logical_type(n_logical.clone())
                            .with_converted_type(n_converted)
                            .with_length(opt_non_neg(length))
                            .with_precision(opt_non_neg(precision))
                            .with_scale(opt_non_neg(scale))
                            .build();
                        match (n, o) {
                            (Ok(n), Ok(o)) => {
                                assert_same_node(&SchemaType::from(n), &o);
                                built += 1;
                            }
                            (Err(_), Err(_)) => {}
                            (n, o) => panic!(
                                "{o_logical:?} {o_converted} {o_physical} {length} {precision} {scale}: {n:?} vs {o:?}"
                            ),
                        }
                    }
                }
            }
        }
        assert!(built > 1000, "{built}");
        assert!(
            leaf("f", PhysicalType::INT32)
                .with_logical_type(LogicalType::integer(7, true))
                .build()
                .is_err()
        );
    }

    #[test]
    fn group_builder_agrees_with_parquet() {
        let file_fields = |fields: Vec<pqs::Type>| -> (Vec<SchemaType>, Vec<pqs::TypePtr>) {
            let n = fields.iter().map(native_from_parquet).collect();
            (n, fields.into_iter().map(Arc::new).collect())
        };
        let p = |name: &str, t: pq::Type, l: Option<pq::LogicalType>, r: pq::Repetition| {
            pqs::Type::primitive_type_builder(name, t)
                .with_logical_type(l)
                .with_repetition(r)
                .build()
                .unwrap()
        };
        use pq::FieldRepetitionType::{OPTIONAL, REQUIRED};
        let cases = vec![
            vec![],
            vec![
                p(
                    "uri",
                    pq::Type::BYTE_ARRAY,
                    Some(pq::LogicalType::String),
                    OPTIONAL,
                ),
                p("offset", pq::Type::INT64, None, OPTIONAL),
                p("size", pq::Type::INT64, None, OPTIONAL),
                p(
                    "content_type",
                    pq::Type::BYTE_ARRAY,
                    Some(pq::LogicalType::String),
                    OPTIONAL,
                ),
                p(
                    "checksum",
                    pq::Type::BYTE_ARRAY,
                    Some(pq::LogicalType::String),
                    OPTIONAL,
                ),
                p("inline", pq::Type::BYTE_ARRAY, None, OPTIONAL),
            ],
            vec![p(
                "uri",
                pq::Type::BYTE_ARRAY,
                Some(pq::LogicalType::String),
                REQUIRED,
            )],
            vec![p("uri", pq::Type::BYTE_ARRAY, None, OPTIONAL)],
            vec![p("offset", pq::Type::INT32, None, OPTIONAL)],
            vec![p("other", pq::Type::INT64, None, OPTIONAL)],
            vec![p(
                "inline",
                pq::Type::BYTE_ARRAY,
                Some(pq::LogicalType::String),
                OPTIONAL,
            )],
            vec![
                pqs::Type::group_type_builder("size")
                    .with_repetition(OPTIONAL)
                    .build()
                    .unwrap(),
            ],
        ];
        for fields in cases {
            let (n_fields, o_fields) = file_fields(fields);
            for (n_logical, o_logical) in [
                (Some(LogicalType::File), Some(pq::LogicalType::File)),
                (Some(LogicalType::List), Some(pq::LogicalType::List)),
                (None, None),
            ] {
                let n = GroupType::builder("g")
                    .with_repetition(Repetition::OPTIONAL)
                    .with_logical_type(n_logical)
                    .with_fields(n_fields.clone())
                    .build();
                let o = pqs::Type::group_type_builder("g")
                    .with_repetition(OPTIONAL)
                    .with_logical_type(o_logical)
                    .with_fields(o_fields.clone())
                    .build();
                match (n, o) {
                    (Ok(n), Ok(o)) => assert_same_node(&SchemaType::from(n), &o),
                    (Err(n), Err(o)) => assert_eq!(n.to_string(), o.to_string()),
                    (n, o) => panic!("{n:?} vs {o:?}"),
                }
            }
        }
        let g = GroupType::builder("g")
            .with_logical_type(LogicalType::Map)
            .with_converted_type(ConvertedType::MAP_KEY_VALUE)
            .build()
            .unwrap();
        assert_eq!(g.converted_type(), Some(ConvertedType::MAP_KEY_VALUE));
        assert!(g.repetition().is_none());
    }

    fn element(name: &str) -> SchemaElement<'_> {
        SchemaElement {
            physical_type: None,
            type_length: None,
            repetition: None,
            name,
            num_children: None,
            converted_type: None,
            scale: None,
            precision: None,
            field_id: None,
            logical_type: None,
        }
    }

    fn group(name: &str, children: i32, repetition: Option<Repetition>) -> SchemaElement<'_> {
        SchemaElement {
            num_children: Some(children),
            repetition,
            ..element(name)
        }
    }

    fn int(name: &str) -> SchemaElement<'_> {
        SchemaElement {
            physical_type: Some(PhysicalType::INT32),
            repetition: Some(Repetition::REQUIRED),
            ..element(name)
        }
    }

    #[test]
    fn schema_from_elements_handles_edge_cases() {
        // Empty and childless roots; the root's repetition is dropped.
        let empty = schema_from_elements(vec![group("r", 0, Some(Repetition::REQUIRED))]).unwrap();
        assert!(empty.repetition().is_none() && empty.fields().is_empty());
        let root = schema_from_elements(vec![
            group("r", 2, Some(Repetition::REPEATED)),
            int("a"),
            SchemaElement {
                num_children: Some(0),
                repetition: Some(Repetition::OPTIONAL),
                ..element("e")
            },
        ])
        .unwrap();
        assert!(root.repetition().is_none());
        assert!(root.fields()[1].is_group());
        let descr = SchemaDescriptor::new(root);
        assert_eq!(descr.num_columns(), 1);
        assert_eq!(descr.num_schema_elements(), 3);

        let errors: Vec<Vec<SchemaElement<'_>>> = vec![
            vec![],
            vec![group("r", -1, None), int("a")],
            vec![group("r", 2, None), int("a")],
            vec![group("r", 1, None), int("a"), int("b")],
            vec![group("r", 0, None), int("a")],
            vec![group("r", 1, None), group("g", 1, None), int("a")],
            vec![group("r", 1, None), element("no_repetition")],
            vec![
                group("r", 2, None),
                group("g", 2, Some(Repetition::REQUIRED)),
                int("a"),
            ],
            vec![
                group("r", 1, None),
                SchemaElement {
                    logical_type: Some(LogicalType::integer(12, true)),
                    ..int("a")
                },
            ],
            // A decimal whose scale is above its precision, on any type.
            vec![
                group("r", 1, None),
                SchemaElement {
                    logical_type: Some(LogicalType::decimal(5, 3)),
                    converted_type: Some(ConvertedType::DECIMAL),
                    scale: Some(5),
                    precision: Some(3),
                    ..int("a")
                },
            ],
            // A converted type alone is still checked.
            vec![
                group("r", 1, None),
                SchemaElement {
                    converted_type: Some(ConvertedType::UTF8),
                    ..int("a")
                },
            ],
            // A decimal of more digits than its type holds: a wrong
            // precision, not an unknown type.
            vec![
                group("r", 1, None),
                SchemaElement {
                    logical_type: Some(LogicalType::decimal(2, 39)),
                    converted_type: Some(ConvertedType::DECIMAL),
                    scale: Some(2),
                    precision: Some(39),
                    ..int("a")
                },
            ],
        ];
        for elements in errors {
            let text = format!("{elements:?}");
            assert!(schema_from_elements(elements).is_err(), "{text}");
        }

        let names: Vec<String> = (0..MAX_SCHEMA_DEPTH + 1).map(|i| format!("g{i}")).collect();
        let deep = |depth: usize| -> Vec<SchemaElement<'_>> {
            let mut v: Vec<_> = names[..depth]
                .iter()
                .enumerate()
                .map(|(i, n)| group(n, 1, (i > 0).then_some(Repetition::OPTIONAL)))
                .collect();
            v.push(int("leaf"));
            v
        };
        let ok = schema_from_elements(deep(MAX_SCHEMA_DEPTH)).unwrap();
        let descr = SchemaDescriptor::new(ok);
        assert_eq!(descr.column(0).max_def_level(), MAX_SCHEMA_DEPTH as i16 - 1);
        assert!(schema_from_elements(deep(MAX_SCHEMA_DEPTH + 1)).is_err());
    }

    #[test]
    fn logical_types_not_defined_on_the_physical_type_read_as_unknown() {
        let flba = |name, len| SchemaElement {
            physical_type: Some(PhysicalType::FIXED_LEN_BYTE_ARRAY),
            type_length: Some(len),
            ..int(name)
        };
        let int64 = |name| SchemaElement {
            physical_type: Some(PhysicalType::INT64),
            ..int(name)
        };
        let decimal = |precision| LogicalType::decimal(0, precision);
        let unknown = |field_id| Some(LogicalType::_Unknown { field_id });
        let cases = [
            // UUID on an INT32 (parquet-testing's int32_with_uuid_logical_type).
            (int("a"), Some(LogicalType::Uuid), None, unknown(14), None),
            // A timestamp on FIXED_LEN_BYTE_ARRAY(12) (flba12_timestamp).
            (
                flba("b", 12),
                Some(LogicalType::timestamp(true, TimeUnit::MILLIS)),
                Some(ConvertedType::TIMESTAMP_MILLIS),
                unknown(8),
                None,
            ),
            // A decimal on a type that holds none; the implied converted
            // type goes too.
            (
                SchemaElement {
                    physical_type: Some(PhysicalType::DOUBLE),
                    ..int("c")
                },
                Some(decimal(10)),
                Some(ConvertedType::DECIMAL),
                unknown(5),
                None,
            ),
            (
                SchemaElement {
                    physical_type: Some(PhysicalType::BOOLEAN),
                    ..int("d")
                },
                Some(decimal(1)),
                None,
                unknown(5),
                None,
            ),
            (
                int64("e"),
                Some(LogicalType::integer(32, true)),
                None,
                unknown(10),
                None,
            ),
            (int("f"), Some(LogicalType::String), None, unknown(1), None),
            (
                int("g"),
                Some(LogicalType::Float16),
                None,
                unknown(15),
                None,
            ),
            (
                flba("h", 3),
                Some(LogicalType::Float16),
                None,
                unknown(15),
                None,
            ),
            (int("i"), Some(LogicalType::List), None, unknown(3), None),
            // Another converted type is kept, as next to an unknown logical
            // type, and checked.
            (
                int("j"),
                Some(LogicalType::String),
                Some(ConvertedType::DATE),
                None,
                Some(ConvertedType::DATE),
            ),
            // Logical types that apply are kept.
            (
                int("k"),
                Some(decimal(9)),
                None,
                Some(decimal(9)),
                Some(ConvertedType::DECIMAL),
            ),
            (
                flba("l", 16),
                Some(LogicalType::Uuid),
                None,
                Some(LogicalType::Uuid),
                None,
            ),
            (
                int("m"),
                Some(LogicalType::integer(16, false)),
                None,
                Some(LogicalType::integer(16, false)),
                Some(ConvertedType::UINT_16),
            ),
        ];
        for (element, logical_type, converted_type, want_logical, want_converted) in cases {
            let (scale, precision) = match &logical_type {
                Some(LogicalType::Decimal(d)) => (Some(d.scale), Some(d.precision)),
                _ => (None, None),
            };
            let name = element.name;
            let element = SchemaElement {
                converted_type,
                scale,
                precision,
                logical_type,
                ..element
            };
            let root = schema_from_elements(vec![group("r", 1, None), element])
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let descr = SchemaDescriptor::new(root);
            let leaf = descr.column(0);
            assert_eq!(leaf.logical_type(), want_logical.as_ref(), "{name}");
            assert_eq!(leaf.converted_type(), want_converted, "{name}");
            // Floats keep their IEEE 754 order, whatever the annotation.
            let float = leaf.physical_type() == PhysicalType::DOUBLE;
            if matches!(want_logical, Some(LogicalType::_Unknown { .. })) && !float {
                assert_eq!(leaf.sort_order(), SortOrder::UNDEFINED, "{name}");
            }
        }
    }

    #[test]
    fn descriptor_rejects_invalid_trees() {
        let a: SchemaType = leaf("a", PhysicalType::INT32).build().unwrap().into();
        let nested_root: SchemaType = GroupType::builder("inner").build().unwrap().into();
        let root = GroupType::builder("r")
            .with_fields(vec![a, nested_root])
            .build()
            .unwrap();
        assert!(SchemaDescriptor::try_new(root).is_err());

        let mut node: SchemaType = leaf("x", PhysicalType::INT32).build().unwrap().into();
        for _ in 0..i16::MAX {
            node = GroupType::builder("g")
                .with_repetition(Repetition::OPTIONAL)
                .with_fields(vec![node])
                .build()
                .unwrap()
                .into();
        }
        let root = GroupType::builder("r")
            .with_fields(vec![node])
            .build()
            .unwrap();
        let result = std::thread::Builder::new()
            .stack_size(256 << 20)
            .spawn(move || {
                let result = SchemaDescriptor::try_new(root.clone()).map(|_| ());
                // Drop the deep tree on the big stack.
                drop(root);
                result
            })
            .unwrap()
            .join()
            .unwrap();
        assert!(result.is_err());
    }

    #[test]
    fn column_path_display_and_parts() {
        let parts = || vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let n = ColumnPath::new(parts());
        let o = pqs::ColumnPath::new(parts());
        assert_eq!(n.to_string(), "a.b.c");
        assert_eq!(n.to_string(), o.string());
        assert_eq!(n.parts(), o.parts());
        assert_eq!(
            ColumnPath::from("x").parts(),
            pqs::ColumnPath::from("x").parts()
        );
    }
}
