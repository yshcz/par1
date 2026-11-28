//! Conversion of a Parquet schema to an Arrow schema (the read direction),
//! and the tree that tells a decoder how to assemble each Arrow field from
//! the leaf columns ([`ParquetField`]).
//!
//! [`parquet_to_arrow`] maps the schema of a file, following the Arrow
//! schema a writer embedded in its key-value metadata where the Parquet
//! schema allows it; [`parquet_to_arrow_requested`] maps it to a schema the
//! caller chooses. Both return an [`ArrowSchemaMapping`]: the Arrow schema,
//! one tree per top-level field, and the lookups and projections a reader
//! needs.
//!
//! # Mapping
//!
//! Groups follow the specification (`LogicalTypes.md`), including its
//! backward-compatibility rules for two-level lists and legacy maps: a
//! `LIST` group is a `List`, a `MAP` group (or a `MAP_KEY_VALUE` one outside
//! a map) a `Map` with a non-nullable key, a repeated field outside a `LIST`
//! group a non-nullable `List` of non-nullable values, any other group a
//! `Struct`. A group without a leaf below it is left out. A `MAP` whose
//! key-value group has only a key is a list of the keys.
//!
//! Leaves take the type of their logical type, or of their converted type
//! when there is no logical type; a logical or converted type that is
//! unknown or that Arrow cannot hold leaves the type of the physical type.
//! `INT96` is `Timestamp(Nanosecond, None)`, strings `Utf8`, binaries
//! `Binary`, `INTERVAL` `Interval(MonthDayNano)`. Decimals take the width
//! arrow-rs gives them: `Decimal128` from `INT32` and `INT64`, from
//! `FIXED_LEN_BYTE_ARRAY` by its length (up to 16 bytes `Decimal128`, up to
//! 32 `Decimal256`), from `BYTE_ARRAY` by the precision. A Parquet field id
//! is `PARQUET:field_id` metadata of its field (of the list, for a repeated
//! field outside a `LIST` group).
//!
//! An embedded Arrow schema gives the fields their metadata, and changes a
//! leaf's type only to one the decoder can produce from it (see
//! [`ParquetField`] for the table); it changes no structure. Where it does
//! not fit the Parquet schema it is ignored from that field down; one that
//! cannot be decoded is ignored.

mod embedded;
mod lookup;
mod primitive;
mod retarget;
mod visitor;

#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, FieldRef, Metadata, Schema, SchemaRef, TimeUnit};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_format::schema::SchemaDescriptor;

pub use embedded::decode_arrow_schema;

use crate::schema::ARROW_SCHEMA_META_KEY;
use lookup::LeafLookup;
use retarget::Context;
use visitor::Visitor;

/// The deepest nesting of groups the conversion accepts. The Parquet
/// schema reader accepts deeper schemas, but each Arrow type is a nested
/// value that a decoder walks recursively.
pub const MAX_NESTING_DEPTH: usize = 256;

/// How [`parquet_to_arrow`] chooses Arrow types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowSchemaOptions {
    /// Follow the Arrow schema embedded under `ARROW:schema`, where it fits
    /// the Parquet schema (default: `true`).
    pub use_embedded_arrow_schema: bool,
    /// Read strings and binaries as `Utf8View` and `BinaryView`, after the
    /// embedded schema (default: `false`). Dictionaries are kept.
    pub force_view_types: bool,
    /// Read a `BYTE_ARRAY` without a logical or converted type as a string
    /// of the layout its binary type has (`Utf8` for `Binary`, ...), in a
    /// dictionary too (default: `false`). The decoder checks the UTF-8.
    pub binary_as_string: bool,
    /// The type of every `INT96` leaf. `None` (the default):
    /// `Timestamp(Nanosecond, None)`, or the timestamp the embedded schema
    /// asks for.
    pub int96: Option<Int96Timestamp>,
}

impl Default for ArrowSchemaOptions {
    fn default() -> Self {
        Self {
            use_embedded_arrow_schema: true,
            force_view_types: false,
            binary_as_string: false,
            int96: None,
        }
    }
}

/// The Arrow timestamp `INT96` values are read as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Int96Timestamp {
    /// The unit. The decoder fails on a value the unit cannot hold in an
    /// `i64`.
    pub unit: TimeUnit,
    /// The timezone of the Arrow type; the values are not shifted.
    pub timezone: Option<Arc<str>>,
}

/// How the fields of a requested schema find their Parquet fields, at every
/// level of structs. List elements and map keys and values match by their
/// place.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FieldMatching {
    /// By name.
    #[default]
    Name,
    /// By the `PARQUET:field_id` metadata of the requested field and the
    /// field id of the Parquet field.
    FieldId,
    /// By position among the fields that have a leaf.
    Position,
}

impl FieldMatching {
    fn describe(self) -> &'static str {
        match self {
            Self::Name => "name",
            Self::FieldId => "field id",
            Self::Position => "position",
        }
    }
}

/// One Arrow field and how a decoder assembles it from Parquet leaf
/// columns.
///
/// The levels follow arrow-rs's `ParquetField`. A leaf's are those of its
/// column. A list's or map's are those at which an element (an entry) is
/// present: [`Self::rep_level`] is the repetition level that starts a new
/// element of this list, [`Self::def_level`] the definition level at which
/// one exists; one level below (two for a nullable list) the list is empty,
/// and below that (when [`Self::nullable`]) null. A struct's
/// [`Self::def_level`] is the level at which it is not null.
///
/// The types a decoder must produce for a leaf of a given default type
/// (the type [`parquet_to_arrow`] gives without hints or options) are:
///
/// | Default type | Accepted targets besides itself |
/// | --- | --- |
/// | `Int32` | `Timestamp(_, _)`, `Time32(Second)`, `Time32(Millisecond)` |
/// | `Int64` | `Timestamp(_, _)`, `Time64(Microsecond)`, `Time64(Nanosecond)`, `Duration(_)`, `Date64` |
/// | `Date32` | `Date64` |
/// | `Timestamp(u, _)` | `Timestamp(u, Some(_))`; from `INT96`, any `Timestamp(_, _)` |
/// | `Utf8` | `LargeUtf8`, `Utf8View` |
/// | `Binary` | `LargeBinary`, `BinaryView`, `Utf8`, `LargeUtf8`, `Utf8View` |
/// | `Interval(_)` | `Interval(_)` |
/// | `Decimal128(p, s)`, `Decimal256(p, s)` | `Decimal32(p, s)`, `Decimal64(p, s)`, `Decimal128(p, s)`, `Decimal256(p, s)` that hold `p` digits |
/// | any of the above | `Dictionary(k, v)` with an integer `k` and an accepted `v` that is an integer, float, decimal, date, time, timestamp, string or binary |
///
/// The same table bounds the embedded schema and a requested schema.
#[derive(Debug, Clone, PartialEq)]
pub struct ParquetField {
    field: FieldRef,
    rep_level: i16,
    def_level: i16,
    nullable: bool,
    kind: ParquetFieldKind,
}

/// The shape of a [`ParquetField`].
#[derive(Debug, Clone, PartialEq)]
pub enum ParquetFieldKind {
    /// A leaf column, decoded to the type of the field.
    Primitive {
        /// The index of the leaf column in the Parquet schema.
        leaf: usize,
    },
    /// A struct of the fields, in the order of the Arrow struct.
    Struct {
        /// The fields.
        children: Vec<ParquetField>,
    },
    /// A list (of any Arrow list type) of the element.
    List {
        /// The element.
        element: Box<ParquetField>,
    },
    /// A map of the key and the value.
    Map {
        /// The key.
        key: Box<ParquetField>,
        /// The value.
        value: Box<ParquetField>,
    },
}

impl ParquetField {
    /// The Arrow field: name, type the decoder produces, nullability and
    /// metadata.
    #[inline]
    pub fn field(&self) -> &FieldRef {
        &self.field
    }

    /// The Arrow type the decoder produces.
    #[inline]
    pub fn data_type(&self) -> &DataType {
        self.field.data_type()
    }

    /// The repetition level (see the type's documentation).
    #[inline]
    pub fn rep_level(&self) -> i16 {
        self.rep_level
    }

    /// The definition level (see the type's documentation).
    #[inline]
    pub fn def_level(&self) -> i16 {
        self.def_level
    }

    /// Whether the Parquet field can be null (it is optional). The Arrow
    /// field can differ: a map key is never nullable (the decoder fails on
    /// a null one), and a requested field may be nullable where the Parquet
    /// field is not.
    #[inline]
    pub fn nullable(&self) -> bool {
        self.nullable
    }

    /// The shape and the children.
    #[inline]
    pub fn kind(&self) -> &ParquetFieldKind {
        &self.kind
    }

    /// Appends the leaf columns under this field to `out`, in schema order.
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

    fn record_leaves(&self, root: usize, info: &mut [Option<(FieldRef, usize)>]) {
        match &self.kind {
            ParquetFieldKind::Primitive { leaf } => {
                if let Some(slot) = info.get_mut(*leaf) {
                    *slot = Some((Arc::clone(&self.field), root));
                }
            }
            ParquetFieldKind::Struct { children } => {
                for child in children {
                    child.record_leaves(root, info);
                }
            }
            ParquetFieldKind::List { element } => element.record_leaves(root, info),
            ParquetFieldKind::Map { key, value } => {
                key.record_leaves(root, info);
                value.record_leaves(root, info);
            }
        }
    }
}

/// The Arrow schema of a Parquet schema, how to assemble each of its
/// top-level fields, and lookups between Arrow fields and leaf columns.
///
/// Cloning is cheap for the lookups (shared); the trees are copied.
#[derive(Debug, Clone)]
pub struct ArrowSchemaMapping {
    schema: SchemaRef,
    fields: Vec<ParquetField>,
    /// The field of each leaf of the Parquet schema in this mapping, and its
    /// top-level field.
    leaf_info: Vec<Option<(FieldRef, usize)>>,
    lookup: Arc<LeafLookup>,
}

impl ArrowSchemaMapping {
    fn new(
        fields: Vec<ParquetField>,
        metadata: Metadata,
        num_leaves: usize,
        lookup: Arc<LeafLookup>,
    ) -> Self {
        let schema = Arc::new(Schema::new_with_metadata(
            fields
                .iter()
                .map(|f| Arc::clone(&f.field))
                .collect::<Vec<_>>(),
            metadata,
        ));
        let mut leaf_info = vec![None; num_leaves];
        for (root, field) in fields.iter().enumerate() {
            field.record_leaves(root, &mut leaf_info);
        }
        Self {
            schema,
            fields,
            leaf_info,
            lookup,
        }
    }

    /// The Arrow schema.
    #[inline]
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// One tree per field of [`Self::schema`].
    #[inline]
    pub fn fields(&self) -> &[ParquetField] {
        &self.fields
    }

    /// The leaf columns this mapping reads, in schema order.
    pub fn leaves(&self) -> Vec<usize> {
        let mut leaves = Vec::new();
        for field in &self.fields {
            field.leaves(&mut leaves);
        }
        leaves.sort_unstable();
        leaves
    }

    /// The number of leaf columns of the Parquet schema (read or not).
    #[inline]
    pub fn num_parquet_leaves(&self) -> usize {
        self.leaf_info.len()
    }

    /// The leaf of the top-level primitive column `name`.
    pub fn leaf_for_name(&self, name: &str) -> Option<usize> {
        self.lookup.leaf_for_path(&[name])
    }

    /// The leaf at the Parquet path `parts`, one name per level (a name may
    /// contain `.`): `["a", "list", "element"]` for the element of a list
    /// `a`. The first in schema order if a corrupt schema has several.
    pub fn leaf_for_path(&self, parts: &[&str]) -> Option<usize> {
        self.lookup.leaf_for_path(parts)
    }

    /// The leaves under the Parquet path `parts` (a leaf or a group), in
    /// schema order.
    pub fn leaves_for_path(&self, parts: &[&str]) -> Vec<usize> {
        self.lookup.leaves_for_path(parts)
    }

    /// The leaf whose Parquet field id is `id`; the first in schema order
    /// if several have it.
    pub fn leaf_for_field_id(&self, id: i32) -> Option<usize> {
        self.lookup.leaf_for_field_id(id)
    }

    /// The leaves under the Parquet fields (leaves or groups) of field id
    /// `id`, in schema order.
    pub fn leaves_for_field_id(&self, id: i32) -> Vec<usize> {
        self.lookup.leaves_for_field_id(id)
    }

    /// The Arrow field leaf `leaf` is read as (for a list of integers, its
    /// element field); `None` when this mapping does not read it.
    pub fn field_for_leaf(&self, leaf: usize) -> Option<&FieldRef> {
        self.leaf_info.get(leaf)?.as_ref().map(|(field, _)| field)
    }

    /// The index in [`Self::schema`] of the top-level field leaf `leaf`
    /// belongs to; `None` when this mapping does not read it.
    pub fn root_for_leaf(&self, leaf: usize) -> Option<usize> {
        self.leaf_info.get(leaf)?.as_ref().map(|(_, root)| *root)
    }

    /// The mapping of the leaves `leaves` only, with the groups above them
    /// and in schema order (the order of `leaves` and repeats do not
    /// matter). A map is kept whole when any of its leaves is in `leaves`;
    /// a top-level field without a selected leaf is left out. The schema
    /// keeps its metadata.
    ///
    /// Fails on a leaf this mapping does not read.
    pub fn project_leaves(&self, leaves: &[usize]) -> Result<Self> {
        let mut selected = vec![false; self.leaf_info.len()];
        for &leaf in leaves {
            if self.leaf_info.get(leaf).is_none_or(Option::is_none) {
                return Err(ParquetError::InvalidInput(format!(
                    "Leaf column {leaf} is not in the schema (of {} leaves) being projected",
                    self.leaf_info.len()
                )));
            }
            selected[leaf] = true;
        }
        let fields = self
            .fields
            .iter()
            .filter_map(|field| lookup::project(field, &selected))
            .collect();
        Ok(Self::new(
            fields,
            self.schema.metadata().clone(),
            self.leaf_info.len(),
            Arc::clone(&self.lookup),
        ))
    }

    /// The mapping of the top-level fields at the indices `roots` of
    /// [`Self::schema`], in schema order (the order of `roots` and repeats
    /// do not matter). Fails on an index out of range.
    pub fn project_roots(&self, roots: &[usize]) -> Result<Self> {
        let mut selected = vec![false; self.fields.len()];
        for &root in roots {
            let Some(slot) = selected.get_mut(root) else {
                return Err(ParquetError::InvalidInput(format!(
                    "Field {root} is not in a schema of {} fields",
                    self.fields.len()
                )));
            };
            *slot = true;
        }
        let fields = self
            .fields
            .iter()
            .zip(selected)
            .filter(|(_, selected)| *selected)
            .map(|(field, _)| field.clone())
            .collect();
        Ok(Self::new(
            fields,
            self.schema.metadata().clone(),
            self.leaf_info.len(),
            Arc::clone(&self.lookup),
        ))
    }
}

/// Converts the Parquet schema `schema` of a file whose key-value metadata
/// is `key_value_metadata`.
///
/// The Arrow schema's metadata is the key-value metadata that has a value,
/// without `ARROW:schema` (the last pair wins a repeated key), and the
/// embedded schema's metadata for the keys the file does not have.
///
/// The schema comes from a file: errors on a `LIST` or `MAP` group of the
/// wrong shape (other than the specification's backward-compatible ones),
/// a repeated `LIST` or `MAP` group outside a list, a group annotated as
/// both, and nesting deeper than [`MAX_NESTING_DEPTH`]. An embedded Arrow
/// schema that cannot be decoded is ignored.
pub fn parquet_to_arrow(
    schema: &SchemaDescriptor,
    key_value_metadata: Option<&[KeyValue]>,
    options: &ArrowSchemaOptions,
) -> Result<ArrowSchemaMapping> {
    let mut metadata: HashMap<String, String> = key_value_metadata
        .unwrap_or_default()
        .iter()
        .filter_map(|kv| Some((kv.key.clone(), kv.value.clone()?)))
        .collect();
    let embedded = metadata
        .remove(ARROW_SCHEMA_META_KEY)
        .filter(|_| options.use_embedded_arrow_schema)
        .and_then(|value| decode_arrow_schema(&value).ok());
    if let Some(embedded) = &embedded {
        for (key, value) in embedded.metadata() {
            metadata.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }

    let defaults = Visitor::visit_schema(schema)?;
    let context = Context {
        columns: schema.columns(),
        options,
    };
    let fields = retarget::apply_hints(&defaults, embedded.as_ref().map(|e| e.fields()), &context)?;
    Ok(ArrowSchemaMapping::new(
        fields,
        metadata.into(),
        schema.num_columns(),
        Arc::new(LeafLookup::new(schema)),
    ))
}

/// Converts the Parquet schema `schema` to `requested`: each requested
/// field (at every level of structs) is matched to a Parquet field by
/// `matching`, and must be of a shape and leaf types the Parquet field can
/// be read as (see [`ParquetField`] for the leaf types). Parquet fields not
/// requested are not read. The Arrow schema is `requested`, field for field.
///
/// A requested field may be nullable where the Parquet field is not, not
/// the other way round.
///
/// Errors (naming the field and the Parquet column) on a requested field
/// that matches no Parquet field, matches one matched already or several,
/// or cannot be read from it; and where [`parquet_to_arrow`] errors.
pub fn parquet_to_arrow_requested(
    schema: &SchemaDescriptor,
    requested: &Schema,
    matching: FieldMatching,
) -> Result<ArrowSchemaMapping> {
    let defaults = Visitor::visit_schema(schema)?;
    let options = ArrowSchemaOptions::default();
    let context = Context {
        columns: schema.columns(),
        options: &options,
    };
    let fields = retarget::retarget_fields(&defaults, requested.fields(), matching, &context, "")?;
    Ok(ArrowSchemaMapping::new(
        fields,
        requested.metadata().clone(),
        schema.num_columns(),
        Arc::new(LeafLookup::new(schema)),
    ))
}
