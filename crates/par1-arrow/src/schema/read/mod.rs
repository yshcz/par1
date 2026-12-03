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
pub use par1_ir::schema::FieldMatching;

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
    /// the Parquet schema (default: `true`). Decoding needs the `ipc`
    /// feature (enabled by default); without it, the embedded schema is
    /// ignored.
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
    /// `i64`; in a unit other than nanoseconds, it truncates the
    /// nanoseconds below the unit toward negative infinity (see
    /// [`LossyTarget::Int96BelowUnit`]).
    pub unit: TimeUnit,
    /// The timezone of the Arrow type; the values are not shifted.
    pub timezone: Option<Arc<str>>,
}

/// One Arrow field and how a decoder assembles it from Parquet leaf
/// columns.
///
/// # Levels
///
/// The levels are those of arrow-rs's `ParquetField`. Each value of a leaf
/// column has a definition level `d` (how many of the optional and repeated
/// fields on its path are present) and a repetition level `r` (0 for the
/// first value of a record, else the depth, in repeated fields, of the one
/// that repeats). A node reads them from any leaf under it, for the slots
/// its parent has; with `D` its [`Self::def_level`] and `R` its
/// [`Self::rep_level`]:
///
/// - Primitive: `D` and `R` are the maximum levels of its column. `d == D`
///   is a value; `d == D - 1`, when [`Self::nullable`], a null; a lower `d`
///   belongs to an ancestor (a null struct above, under which this slot is
///   null too, or a null or empty list or map above, which has no slot for
///   it). Example: `optional group s { optional int32 x; }`: `x` has `D` 2,
///   `R` 0: `d` 2 is a value, 1 a null `x`, 0 a null `s`.
/// - Struct: `D` is the level at which the struct is present (its parent's,
///   plus one when it is optional) and `R` its parent's (a struct repeats
///   only with a list above it). `d >= D` is a present struct; `d == D - 1`,
///   when [`Self::nullable`], a null one; a lower `d` belongs to an
///   ancestor. Example: `optional group s { required int32 a; optional
///   int32 b; }`: `s` has `D` 1, `R` 0 (`d` 1 or more is present, 0 null),
///   `a` `D` 1 and `b` `D` 2.
/// - List: `D` is the level at which an element exists, one above the
///   list's own, and `R` the repetition level of its elements. `d >= D` is
///   an element (the element's own levels say whether it is null);
///   `d == D - 1` an empty list, whether or not the list is nullable;
///   `d == D - 2`, only when [`Self::nullable`], a null list; a lower `d`
///   belongs to an ancestor. `r < R` starts a new list, `r == R` a new
///   element of the same list, and `r > R` continues the element (a list
///   inside it repeats). Example: `optional group a (LIST) { repeated group
///   list { optional int32 element; } }`: `a` has `D` 2, `R` 1: `d` 0 is a
///   null list, 1 an empty list, 2 a null element and 3 a value (the
///   element has `D` 3, `R` 1); `r` 0 starts a list, 1 continues it. A
///   repeated field outside a `LIST` group is a list that is not nullable:
///   `repeated int32 r;` has `D` 1, `R` 1, and its element `D` 1.
/// - Map: as a list of entries. `D` is the level at which an entry exists,
///   one above the map's own, and `R` the repetition level of its entries;
///   `d == D - 1` is an empty map, `d == D - 2` (only when
///   [`Self::nullable`]) a null map; `r` as for a list. The key and the value
///   are at or above `D`. Example: `optional group m (MAP) { repeated group
///   key_value { required binary key (STRING); optional int32 value; } }`:
///   `m` has `D` 2, `R` 1, the key `D` 2 and the value `D` 3; on the value's
///   column `d` 0 is a null map, 1 an empty map, 2 an entry whose value is
///   null and 3 a value. An optional Parquet key is [`Self::nullable`],
///   with a `D` one above the map's, but its Arrow field is not: the
///   decoder fails on a null key (on the key's column, a `d` equal to the
///   map's `D`).
///
/// In a list of lists, `optional group o (LIST) { repeated group list {
/// optional group element (LIST) { repeated group list { optional int32
/// element; } } } }`, the outer list has `R` 1 and the inner one `R` 2: on
/// the leaf, `r` 0 starts a record, 1 a new outer element (a new inner
/// list) and 2 a new inner element.
///
/// # Leaf types
///
/// The types a decoder must produce for a leaf of a given default type
/// (the type [`parquet_to_arrow`] gives without hints or options) are:
///
/// | Default type | Accepted targets besides itself |
/// | --- | --- |
/// | `Int32` | `Timestamp(_, _)`, `Time32(Second)`, `Time32(Millisecond)` |
/// | `Int64` | `Timestamp(_, _)`, `Time64(Microsecond)`, `Time64(Nanosecond)`, `Duration(_)`, `Date64` |
/// | `Date32` | `Date64` |
/// | `Timestamp(u, _)` | `Timestamp(u, Some(_))`; from `INT96`, any `Timestamp(_, _)` (lossy for a unit other than `Nanosecond`) |
/// | `Utf8` | `LargeUtf8`, `Utf8View` |
/// | `Binary` | `LargeBinary`, `BinaryView`, `Utf8`, `LargeUtf8`, `Utf8View` |
/// | `Interval(MonthDayNano)` (from `INTERVAL`) | `Interval(YearMonth)`, `Interval(DayTime)` (both lossy) |
/// | `Decimal128(p, s)`, `Decimal256(p, s)` | `Decimal32(p, s)`, `Decimal64(p, s)`, `Decimal128(p, s)`, `Decimal256(p, s)` that hold `p` digits |
/// | any | `Dictionary(k, v)` with an integer `k` and a `v` accepted by the rows above (or the default type itself) that is not nested: null, boolean, integer, float, decimal, date, time, timestamp, duration, interval, string, binary or fixed-size binary |
///
/// The same table bounds the embedded schema and a requested schema.
///
/// The lossy targets drop part of what the column stores, and
/// [`Self::lossy`] says which part (in a dictionary too). They are accepted
/// because arrow-rs stores `Interval(YearMonth)` and `Interval(DayTime)` as
/// `INTERVAL` and embeds the type, and readers ask for `INT96` timestamps in
/// coarser units (the `int96` option, a hint, a requested schema). What a
/// decoder does with the dropped part:
///
/// | Column | Target | Dropped ([`LossyTarget`]) | A value whose dropped part is not zero |
/// | --- | --- | --- | --- |
/// | `INTERVAL` | `Interval(YearMonth)` | the days and milliseconds ([`LossyTarget::IntervalDaysAndMillis`]) | an error, naming the column, the value and the part |
/// | `INTERVAL` | `Interval(DayTime)` | the months ([`LossyTarget::IntervalMonths`]) | an error, naming the column, the value and the part |
/// | `INT96` | `Timestamp(Second \| Millisecond \| Microsecond, _)` | the nanoseconds below the unit ([`LossyTarget::Int96BelowUnit`]) | truncated toward negative infinity, silently: the instant read is never later than the one stored (arrow-rs and Spark truncate the nanoseconds of the day toward zero, which is the same for the non-negative ones a conforming file stores) |
///
/// An `INT96` value outside the range of `i64` in the target unit is an
/// error, whatever the unit.
#[derive(Debug, Clone, PartialEq)]
pub struct ParquetField {
    field: FieldRef,
    rep_level: i16,
    def_level: i16,
    nullable: bool,
    kind: ParquetFieldKind,
    /// Of a leaf whose type drops part of the stored values.
    lossy: Option<LossyTarget>,
}

/// The part of the stored values a leaf's type drops (see
/// [`ParquetField`]), and what a decoder does with a value whose dropped
/// part is not zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum LossyTarget {
    /// `INTERVAL` read as `Interval(YearMonth)`: the days and the
    /// milliseconds. A value with days or milliseconds is an error that
    /// names the column, the value and the part.
    IntervalDaysAndMillis,
    /// `INTERVAL` read as `Interval(DayTime)`: the months. A value with
    /// months is an error that names the column, the value and the part.
    IntervalMonths,
    /// `INT96` read as a timestamp in seconds, milliseconds or
    /// microseconds: the nanoseconds below the unit, which are truncated
    /// toward negative infinity without an error (floor division: the
    /// instant read is never later than the one stored); files of Impala
    /// store nanoseconds and are read at microseconds. arrow-rs and Spark
    /// truncate the nanoseconds of the day toward zero instead: they read
    /// the same values when the nanoseconds of the day are not negative, as
    /// in a conforming file, and for a negative one par1 reads the earlier
    /// instant. A value outside the range of `i64` in the unit is an error.
    Int96BelowUnit,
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

    /// For a leaf whose type drops part of the stored values (its own or a
    /// dictionary's values), the part; `None` for other leaves and for
    /// groups.
    #[inline]
    pub fn lossy(&self) -> Option<LossyTarget> {
        self.lossy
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
    /// Adapts a native reader mapping for consumers still using Arrow fields.
    #[doc(hidden)]
    pub fn from_native(
        schema: &par1_ir::schema::Schema,
        fields: &[par1_ir::schema::ParquetField],
        num_leaves: usize,
        lookup: Arc<LeafLookup>,
    ) -> Result<Self> {
        use par1_ir::schema::{LossyTarget as L, ParquetField as F, ParquetFieldKind as K};

        fn adapt(node: &F, depth: usize) -> Result<ParquetField> {
            // Repeated groups contribute both a list and a struct node.
            if depth >= crate::schema::depth::MAX_TYPE_DEPTH {
                return Err(ParquetError::InvalidInput(
                    "Parquet schema nesting exceeds the mapping limit".into(),
                ));
            }
            let child = |node: &F| adapt(node, depth + 1);
            let kind = match node.kind() {
                K::Primitive { leaf } => ParquetFieldKind::Primitive { leaf: *leaf },
                K::Struct { children } => ParquetFieldKind::Struct {
                    children: children.iter().map(child).collect::<Result<_>>()?,
                },
                K::List { element } => ParquetFieldKind::List {
                    element: Box::new(child(element)?),
                },
                K::Map { key, value } => ParquetFieldKind::Map {
                    key: Box::new(child(key)?),
                    value: Box::new(child(value)?),
                },
            };
            let lossy = match node.lossy() {
                None => None,
                Some(L::IntervalDaysAndMillis) => Some(LossyTarget::IntervalDaysAndMillis),
                Some(L::IntervalMonths) => Some(LossyTarget::IntervalMonths),
                Some(L::Int96BelowUnit) => Some(LossyTarget::Int96BelowUnit),
                Some(_) => return Err(ParquetError::NYI("Unknown lossy target".into())),
            };
            Ok(ParquetField {
                field: super::native_schema::field_to_arrow(node.field())?,
                rep_level: node.rep_level(),
                def_level: node.def_level(),
                nullable: node.nullable(),
                kind,
                lossy,
            })
        }

        let fields = fields
            .iter()
            .map(|node| adapt(node, 0))
            .collect::<Result<_>>()?;
        let metadata = schema
            .metadata()
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Ok(Self::new(fields, metadata, num_leaves, lookup))
    }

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
    /// matter). A map with a leaf in `leaves` keeps all of its key, and of
    /// its value the leaves in `leaves` (all of it when only leaves of the
    /// key are): the leaves of the key become part of the mapping's
    /// [`Self::leaves`]. A top-level field without a selected leaf is left
    /// out. The schema keeps its metadata.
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
/// without `ARROW:schema` (the last pair with a value wins a repeated
/// key), and the embedded schema's metadata for keys the file does not
/// have.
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
    let key_values = key_value_metadata.unwrap_or_default();
    let mut metadata: HashMap<String, String> = key_values
        .iter()
        .filter(|kv| kv.key != ARROW_SCHEMA_META_KEY)
        .filter_map(|kv| Some((kv.key.clone(), kv.value.clone()?)))
        .collect();
    let embedded = if cfg!(feature = "ipc") && options.use_embedded_arrow_schema {
        key_values
            .iter()
            .rfind(|kv| kv.key == ARROW_SCHEMA_META_KEY && kv.value.is_some())
            .and_then(|kv| kv.value.as_deref())
            .and_then(|value| decode_arrow_schema(value).ok())
    } else {
        None
    };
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
/// the other way round. A requested struct must select a leaf (at any
/// depth): a decoder learns its length and nulls from a leaf's levels, so
/// an empty struct is an error, as the element of a list or the value of a
/// map too. An empty `requested` schema is not: it reads no column, and the
/// rows are those of the row groups.
///
/// Errors (naming the field and the Parquet column) on a requested field
/// that matches no Parquet field, matches one matched already or several,
/// or cannot be read from it, on an empty requested struct; and where
/// [`parquet_to_arrow`] errors.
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
