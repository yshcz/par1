//! Unified mapping from Parquet schemas to [`ParquetField`] assembly trees.
//!
//! [`parquet_to_schema`] applies an optional exact-matched embedded
//! [`HintSchema`] and [`ReadSchemaOptions`] without altering Parquet nesting or
//! level assignments, while [`parquet_to_schema_with_hints`] layers an optional
//! name-matched explicit [`HintSchema`] over an embedded hint.
//! [`parquet_to_requested`] matches and validates a caller-chosen [`IrSchema`]
//! by name, field id, or position.

mod hints;
mod lookup;
mod metadata;
mod primitive;
mod retarget;
mod visitor;

use std::collections::BTreeMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor};

use crate::schema::{
    DictKey, FieldMatching, IrField, IrMap, IrSchema, IrType, LeafLookup, MAX_NESTING_DEPTH,
    ParquetField, ParquetFieldKind, TimeUnit,
};

use hints::HintContext;
use visitor::Visitor;

pub(super) fn column_descriptor(
    columns: &[Arc<ColumnDescriptor>],
    leaf: usize,
) -> Result<&ColumnDescriptor> {
    columns.get(leaf).map(Arc::as_ref).ok_or_else(|| {
        ParquetError::general_fmt(format_args!(
            "The assembly tree contains leaf {leaf}, which is absent from the schema"
        ))
    })
}

/// Parquet footer key-value metadata entry carrying an embedded Arrow IPC schema.
pub const ARROW_SCHEMA_META_KEY: &str = "ARROW:schema";

pub use metadata::{ARROW_EXTENSION_METADATA_META_KEY, ARROW_EXTENSION_NAME_META_KEY};

/// Explicit target timestamp type for Parquet `INT96` leaf columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Int96Timestamp {
    /// Timestamp unit to emit; units coarser than nanoseconds truncate sub-unit
    /// nanoseconds toward negative infinity.
    pub unit: TimeUnit,
    /// Optional timezone metadata (stored values are not shifted).
    pub timezone: Option<Arc<str>>,
}

/// Options governing [`parquet_to_schema`] leaf type selection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadSchemaOptions {
    /// Read strings and binaries as `Utf8View` and `BinaryView` after applying
    /// schema hints. Dictionaries keep their encoding.
    pub force_view_types: bool,
    /// Interpret unannotated `BYTE_ARRAY` leaves as UTF-8 strings (preserving
    /// offset/view/dictionary shape).
    pub binary_as_string: bool,
    /// Explicit override for `INT96` leaves. `Some` overrides any embedded
    /// hint (even `Timestamp(Nanosecond, None)`); `None` defers to the hint
    /// and otherwise defaults to `Timestamp(Nanosecond, None)`.
    pub int96: Option<Int96Timestamp>,
}

/// A lossless hint schema tree whose unsupported source types map to
/// [`HintType::Unsupported`] so sibling hints remain active.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HintSchema {
    /// Top-level field hints.
    pub fields: Vec<HintField>,
    /// Fallback schema metadata copied for keys absent from Parquet metadata.
    pub metadata: BTreeMap<String, String>,
}

/// One field inside a [`HintSchema`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HintField {
    /// Declared field name.
    pub name: String,
    /// Declared hint type (or [`HintType::Unsupported`]).
    pub data_type: HintType,
    /// Whether dictionary values are declared ordered, when applicable.
    pub dict_is_ordered: Option<bool>,
    /// Field metadata adopted when this hint matches its Parquet node.
    pub metadata: BTreeMap<String, String>,
}

/// Type tree carried by [`HintField`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HintType {
    /// A type directly representable as [`IrType`].
    Ir(IrType),
    /// A dictionary hint whose key type may or may not be a valid [`DictKey`].
    Dict {
        /// Parsed integer key width, or `None` if unsupported (falls through to `value`).
        key: Option<DictKey>,
        /// Inner value type hint.
        value: Box<Self>,
    },
    /// Struct container hint.
    Struct(Vec<HintField>),
    /// 32-bit offset list hint.
    List(Box<HintField>),
    /// 64-bit offset list hint.
    LargeList(Box<HintField>),
    /// 32-bit offset/size list-view hint.
    ListView(Box<HintField>),
    /// 64-bit offset/size list-view hint.
    LargeListView(Box<HintField>),
    /// Fixed-length list hint.
    FixedSizeList(Box<HintField>, i32),
    /// Map hint pairing entry struct metadata with `keys_sorted`.
    Map(Box<HintField>, bool),
    /// Source type with no IR counterpart; ignored without discarding siblings.
    Unsupported,
    /// Source-only field (such as a virtual column) excluded from physical
    /// matching.
    ///
    /// Ignored during name lookup so it never collides with same-named
    /// physical siblings, while marking the enclosing struct's declared
    /// storage shape as altered so container extensions are invalidated
    /// rather than matched against the narrower physical struct.
    Excluded,
}

impl Drop for HintField {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        let root = std::mem::replace(&mut self.data_type, HintType::Unsupported);
        stack.push(root);
        while let Some(ty) = stack.pop() {
            match ty {
                HintType::Struct(fields) => {
                    for mut f in fields {
                        stack.push(std::mem::replace(&mut f.data_type, HintType::Unsupported));
                    }
                }
                HintType::List(mut f)
                | HintType::LargeList(mut f)
                | HintType::ListView(mut f)
                | HintType::LargeListView(mut f)
                | HintType::FixedSizeList(mut f, _)
                | HintType::Map(mut f, _) => {
                    stack.push(std::mem::replace(&mut f.data_type, HintType::Unsupported));
                }
                HintType::Dict { value, .. } => stack.push(*value),
                HintType::Ir(_) | HintType::Unsupported | HintType::Excluded => {}
            }
        }
    }
}

impl From<&IrField> for HintField {
    fn from(root: &IrField) -> Self {
        enum Wrap<'a> {
            Struct(&'a IrField, usize),
            List(&'a IrField),
            LargeList(&'a IrField),
            ListView(&'a IrField),
            LargeListView(&'a IrField),
            FixedSizeList(&'a IrField, i32),
            Map(&'a IrField, bool),
            MapEntries(&'a crate::schema::IrMap),
        }
        enum Step<'a> {
            Enter(&'a IrField),
            Finish(Wrap<'a>),
        }
        fn make_field(src: &IrField, data_type: HintType) -> HintField {
            HintField {
                name: src.name().to_owned(),
                data_type,
                dict_is_ordered: match src.data_type() {
                    IrType::Dict { ordered, .. } => Some(*ordered),
                    _ => None,
                },
                metadata: src.metadata().clone(),
            }
        }
        let mut stack = vec![Step::Enter(root)];
        let mut out = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                Step::Enter(field) => match field.data_type() {
                    IrType::Struct(children) => {
                        stack.push(Step::Finish(Wrap::Struct(field, children.len())));
                        for child in children.iter().rev() {
                            stack.push(Step::Enter(child));
                        }
                    }
                    IrType::List(e) => {
                        stack.push(Step::Finish(Wrap::List(field)));
                        stack.push(Step::Enter(e));
                    }
                    IrType::LargeList(e) => {
                        stack.push(Step::Finish(Wrap::LargeList(field)));
                        stack.push(Step::Enter(e));
                    }
                    IrType::ListView(e) => {
                        stack.push(Step::Finish(Wrap::ListView(field)));
                        stack.push(Step::Enter(e));
                    }
                    IrType::LargeListView(e) => {
                        stack.push(Step::Finish(Wrap::LargeListView(field)));
                        stack.push(Step::Enter(e));
                    }
                    IrType::FixedSizeList(e, n) => {
                        if let Ok(len) = i32::try_from(*n) {
                            stack.push(Step::Finish(Wrap::FixedSizeList(field, len)));
                            stack.push(Step::Enter(e));
                        } else {
                            out.push(make_field(field, HintType::Unsupported));
                        }
                    }
                    IrType::Map(map) => {
                        stack.push(Step::Finish(Wrap::Map(field, map.sorted)));
                        stack.push(Step::Finish(Wrap::MapEntries(map)));
                        stack.push(Step::Enter(&map.value));
                        stack.push(Step::Enter(&map.key));
                    }
                    other => out.push(make_field(field, HintType::Ir(other.clone()))),
                },
                Step::Finish(wrap) => {
                    let built = match wrap {
                        Wrap::Struct(field, n) => {
                            let children = out.split_off(out.len() - n);
                            make_field(field, HintType::Struct(children))
                        }
                        Wrap::List(field) => {
                            make_field(field, HintType::List(Box::new(out.pop().expect("child"))))
                        }
                        Wrap::LargeList(field) => make_field(
                            field,
                            HintType::LargeList(Box::new(out.pop().expect("child"))),
                        ),
                        Wrap::ListView(field) => make_field(
                            field,
                            HintType::ListView(Box::new(out.pop().expect("child"))),
                        ),
                        Wrap::LargeListView(field) => make_field(
                            field,
                            HintType::LargeListView(Box::new(out.pop().expect("child"))),
                        ),
                        Wrap::FixedSizeList(field, len) => make_field(
                            field,
                            HintType::FixedSizeList(Box::new(out.pop().expect("child")), len),
                        ),
                        Wrap::Map(field, sorted) => make_field(
                            field,
                            HintType::Map(Box::new(out.pop().expect("map entries")), sorted),
                        ),
                        Wrap::MapEntries(map) => {
                            let children = out.split_off(out.len() - 2);
                            HintField {
                                name: map.entries_name.to_string(),
                                data_type: HintType::Struct(children),
                                dict_is_ordered: None,
                                metadata: map.entries_meta.clone(),
                            }
                        }
                    };
                    out.push(built);
                }
            }
        }
        out.pop().expect("root hint field")
    }
}

impl From<&IrSchema> for HintSchema {
    fn from(schema: &IrSchema) -> Self {
        Self {
            fields: schema.fields().iter().map(HintField::from).collect(),
            metadata: schema.metadata().clone(),
        }
    }
}

fn record_leaves(node: &ParquetField, root: usize, info: &mut [Option<(IrField, usize)>]) {
    match node.kind() {
        ParquetFieldKind::Primitive { leaf } => info[*leaf] = Some((node.field().clone(), root)),
        ParquetFieldKind::Struct { children } => {
            for child in children {
                record_leaves(child, root, info);
            }
        }
        ParquetFieldKind::List { element } => record_leaves(element, root, info),
        ParquetFieldKind::Map { key, value } => {
            record_leaves(key, root, info);
            record_leaves(value, root, info);
        }
    }
}

/// The resolved output [`IrSchema`], per-root [`ParquetField`] assembly trees,
/// and physical Parquet [`LeafLookup`] indices.
#[derive(Debug, Clone)]
pub struct SchemaMapping {
    schema: Arc<IrSchema>,
    fields: Vec<ParquetField>,
    leaf_info: Vec<Option<(IrField, usize)>>,
    lookup: Arc<LeafLookup>,
}

impl SchemaMapping {
    fn new(
        fields: Vec<ParquetField>,
        metadata: BTreeMap<String, String>,
        num_leaves: usize,
        lookup: Arc<LeafLookup>,
    ) -> Self {
        let schema = Arc::new(IrSchema::new_with_metadata(
            fields.iter().map(|f| f.field().clone()).collect::<Vec<_>>(),
            metadata,
        ));
        let mut leaf_info = vec![None; num_leaves];
        for (root, field) in fields.iter().enumerate() {
            record_leaves(field, root, &mut leaf_info);
        }
        Self {
            schema,
            fields,
            leaf_info,
            lookup,
        }
    }

    /// The resolved output schema.
    #[inline]
    #[must_use]
    pub const fn schema(&self) -> &Arc<IrSchema> {
        &self.schema
    }

    /// One assembly tree per top-level field of [`Self::schema`].
    #[inline]
    #[must_use]
    pub fn fields(&self) -> &[ParquetField] {
        &self.fields
    }

    /// The underlying shared leaf lookup table.
    #[inline]
    #[must_use]
    pub const fn lookup(&self) -> &Arc<LeafLookup> {
        &self.lookup
    }

    /// The physical leaf count of the Parquet schema, including unread leaves.
    #[inline]
    #[must_use]
    pub fn num_parquet_leaves(&self) -> usize {
        self.leaf_info.len()
    }

    /// Estimated heap bytes retained by this mapping's schema, lookup index,
    /// assembly trees, and per-leaf entries.
    #[must_use]
    pub fn heap_size(&self) -> usize {
        use IrType as D;
        use ParquetFieldKind as K;

        fn metadata_size(meta: &BTreeMap<String, String>) -> usize {
            meta.iter()
                .map(|(k, v)| size_of::<(String, String)>() + k.len() + v.len())
                .sum()
        }

        fn type_size(ty: &D) -> usize {
            match ty {
                D::List(field)
                | D::LargeList(field)
                | D::ListView(field)
                | D::LargeListView(field)
                | D::FixedSizeList(field, _) => field_size(field),
                D::Map(map) => {
                    size_of::<IrMap>()
                        + map.entries_name.len()
                        + field_size(&map.key)
                        + field_size(&map.value)
                }
                D::Struct(fields) => fields.iter().map(field_size).sum(),
                D::Dict { value, .. } => size_of::<D>() + type_size(value),
                D::Timestamp(_, Some(tz)) => tz.len(),
                _ => 0,
            }
        }

        fn field_size(field: &IrField) -> usize {
            size_of::<IrField>()
                + field.name().len()
                + type_size(field.data_type())
                + metadata_size(field.metadata())
        }

        fn tree(node: &ParquetField) -> usize {
            size_of::<ParquetField>() - size_of::<IrField>()
                + field_size(node.field())
                + match node.kind() {
                    K::Primitive { .. } => 0,
                    K::Struct { children } => children.iter().map(tree).sum(),
                    K::List { element } => tree(element),
                    K::Map { key, value } => tree(key) + tree(value),
                }
        }

        let leaf_fields = self
            .leaf_info
            .iter()
            .flatten()
            .map(|(field, _)| field_size(field) - size_of::<IrField>())
            .sum::<usize>();
        // The lookups hold each leaf's path, field id, and position.
        let lookups = self
            .lookup
            .paths
            .iter()
            .map(|(parts, _)| {
                size_of_val(parts.as_slice())
                    + parts.iter().map(String::len).sum::<usize>()
                    + 6 * size_of::<usize>()
            })
            .sum::<usize>();
        size_of::<IrSchema>()
            + lookups
            + self.schema.fields().iter().map(field_size).sum::<usize>()
            + metadata_size(self.schema.metadata())
            + self.fields.iter().map(tree).sum::<usize>()
            + self.leaf_info.len() * size_of::<Option<(IrField, usize)>>()
            + leaf_fields
    }

    /// Sorted indices of the Parquet leaf columns read by this mapping.
    #[must_use]
    pub fn leaves(&self) -> Vec<usize> {
        let mut leaves = Vec::new();
        for field in &self.fields {
            field.leaves(&mut leaves);
        }
        crate::sort::sort_usize(&mut leaves);
        leaves
    }

    /// First Parquet leaf matching `parts`, one segment per level.
    #[must_use]
    pub fn leaf_for_path(&self, parts: &[&str]) -> Option<usize> {
        self.lookup.leaf_for_path(parts)
    }

    /// All Parquet leaves beneath `parts`, in schema order.
    #[must_use]
    pub fn leaves_for_path(&self, parts: &[&str]) -> Vec<usize> {
        self.lookup.leaves_for_path(parts)
    }

    /// First Parquet leaf with field id `id`.
    #[must_use]
    pub fn leaf_for_field_id(&self, id: i32) -> Option<usize> {
        self.lookup.leaf_for_field_id(id)
    }

    /// All Parquet leaves beneath fields carrying field id `id`, in schema order.
    #[must_use]
    pub fn leaves_for_field_id(&self, id: i32) -> Vec<usize> {
        self.lookup.leaves_for_field_id(id)
    }

    /// Output field that `leaf` decodes into, or `None` if unread.
    #[must_use]
    pub fn field_for_leaf(&self, leaf: usize) -> Option<&IrField> {
        self.leaf_info.get(leaf)?.as_ref().map(|(field, _)| field)
    }

    /// Top-level column index owning `leaf`, or `None` if unread.
    #[must_use]
    pub fn root_for_leaf(&self, leaf: usize) -> Option<usize> {
        self.leaf_info.get(leaf)?.as_ref().map(|(_, root)| *root)
    }

    /// Projects this mapping onto `leaves`, retaining enclosing groups (and
    /// full map keys whenever a map leaf is selected).
    ///
    /// Whenever partial nested projection alters a `Struct`, `List`, or `Map`
    /// container's storage structure, Arrow extension metadata
    /// ([`ARROW_EXTENSION_NAME_META_KEY`] and
    /// [`ARROW_EXTENSION_METADATA_META_KEY`]) is stripped from the altered
    /// container (and `Map` entries) while preserving unchanged child
    /// extensions and non-extension metadata.
    ///
    /// # Errors
    ///
    /// Returns [`par1_format::errors::ParquetErrorKind::InvalidInput`] if any
    /// entry in `leaves` is not present in this mapping.
    pub fn project_leaves(&self, leaves: &[usize]) -> Result<Self> {
        let mut selected = vec![false; self.leaf_info.len()];
        for &leaf in leaves {
            if self.leaf_info.get(leaf).is_none_or(Option::is_none) {
                return Err(ParquetError::invalid_input_fmt(format_args!(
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

    /// Projects this mapping onto the top-level field indices `roots`, in
    /// schema order.
    ///
    /// # Errors
    ///
    /// Returns [`par1_format::errors::ParquetErrorKind::InvalidInput`] if any
    /// index is out of range.
    pub fn project_roots(&self, roots: &[usize]) -> Result<Self> {
        let mut selected = vec![false; self.fields.len()];
        for &root in roots {
            let Some(slot) = selected.get_mut(root) else {
                return Err(ParquetError::invalid_input_fmt(format_args!(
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

/// Resolves `schema` with optional footer key-value metadata, mapping
/// `options`, and an optional exact-matched embedded-schema `hint`.
///
/// Equivalent to calling [`parquet_to_schema_with_hints`] with `hint` as the
/// embedded hint and no explicit hint.
///
/// # Errors
///
/// Returns an error if the Parquet schema has malformed `LIST`/`MAP` groups or
/// exceeds [`crate::schema::MAX_NESTING_DEPTH`].
pub fn parquet_to_schema(
    schema: &SchemaDescriptor,
    key_value_metadata: Option<&[KeyValue]>,
    options: &ReadSchemaOptions,
    hint: Option<&HintSchema>,
) -> Result<SchemaMapping> {
    parquet_to_schema_with_hints(schema, key_value_metadata, options, hint, None)
}

/// Resolves `schema` with optional footer key-value metadata, mapping
/// `options`, an optional exact-matched `embedded_hint`, and an optional
/// name-matched `explicit_hint`.
///
/// `embedded_hint` applies at the root and within nested structs only when
/// field counts, names, and order match one-to-one. `explicit_hint` matches
/// fields by unique name at the root and within nested structs so partial,
/// reordered, or superset hints still apply to uniquely matching fields while
/// ambiguous duplicate names are ignored.
///
/// At every field and for top-level schema metadata, precedence is:
///
/// 1. Authoritative Parquet metadata (Thrift `PARQUET:field_id`, `TIME`
///    `adjusted_to_utc` reconciliation against Parquet's `isAdjustedToUTC`
///    flag, and footer key-value metadata other than `ARROW:schema`).
/// 2. Compatible `explicit_hint` type and metadata.
/// 3. Compatible `embedded_hint` type and metadata.
/// 4. Default Parquet-to-IR mapping.
///
/// Arrow extension annotations ([`ARROW_EXTENSION_NAME_META_KEY`] and
/// [`ARROW_EXTENSION_METADATA_META_KEY`]) are selected atomically and kept
/// only when the declaring layer's Arrow storage type matches the final
/// resolved output type after [`ReadSchemaOptions`] run; an explicit
/// extension invalidated by type options or container shape differences is
/// dropped without resurrecting an embedded extension, and orphan extension
/// payloads without a name are ignored. For nested containers, storage
/// compatibility compares struct child names/order and map entry `key`/`value`
/// field names, while intentionally ignoring List element slot names (such as
/// `"item"` vs `"element"`) and Map entries slot names (such as `"entries"` vs
/// `"key_value"`) as well as nested nullability.
///
/// Incompatible, [`HintType::Unsupported`], or [`HintType::Excluded`] field
/// hints are ignored locally so lower-precedence hints or defaults remain
/// intact. [`ReadSchemaOptions`] apply after hint type resolution.
///
/// # Errors
///
/// Returns an error if the Parquet schema has malformed `LIST`/`MAP` groups or
/// exceeds [`crate::schema::MAX_NESTING_DEPTH`].
pub fn parquet_to_schema_with_hints(
    schema: &SchemaDescriptor,
    key_value_metadata: Option<&[KeyValue]>,
    options: &ReadSchemaOptions,
    embedded_hint: Option<&HintSchema>,
    explicit_hint: Option<&HintSchema>,
) -> Result<SchemaMapping> {
    let mut metadata = embedded_hint
        .map(|hint| hint.metadata.clone())
        .unwrap_or_default();
    if let Some(explicit) = explicit_hint {
        for (key, value) in &explicit.metadata {
            metadata.insert(key.clone(), value.clone());
        }
    }
    for kv in key_value_metadata.unwrap_or_default() {
        if kv.key() != ARROW_SCHEMA_META_KEY
            && let Some(value) = kv.value()
        {
            metadata.insert(kv.key().to_owned(), value.to_owned());
        }
    }
    metadata.remove(ARROW_SCHEMA_META_KEY);
    let defaults = Visitor::visit_schema(schema)?;
    let context = HintContext {
        columns: schema.columns(),
        options,
    };
    let fields = hints::apply_hints(
        &defaults,
        embedded_hint.map(|h| h.fields.as_slice()),
        explicit_hint.map(|h| h.fields.as_slice()),
        &context,
    )?;
    Ok(SchemaMapping::new(
        fields,
        metadata,
        schema.num_columns(),
        Arc::new(LeafLookup::new(schema)),
    ))
}

/// Resolves `schema` against a caller-specified `requested` schema matched via
/// `matching`.
///
/// # Errors
///
/// Returns an error on malformed Parquet nesting, unmatched or ambiguous
/// fields, narrowing nullability, empty structs, or incompatible leaf types.
pub fn parquet_to_requested(
    schema: &SchemaDescriptor,
    requested: &IrSchema,
    matching: FieldMatching,
) -> Result<SchemaMapping> {
    let defaults = Visitor::visit_schema(schema)?;
    let fields = retarget::retarget_fields(
        &defaults,
        requested.fields(),
        matching,
        schema.columns(),
        "",
    )?;
    Ok(SchemaMapping::new(
        fields,
        requested.metadata().clone(),
        schema.num_columns(),
        Arc::new(LeafLookup::new(schema)),
    ))
}

#[cfg(test)]
mod tests {
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{ConvertedType, PhysicalType, Repetition};

    use super::*;

    #[test]
    fn primitive_defaults_and_dictionary_value_predicate() {
        let binary = PrimitiveType::builder("b", PhysicalType::BYTE_ARRAY)
            .build()
            .unwrap();
        assert_eq!(primitive::default_type(&binary), IrType::Binary);
        assert!(primitive::is_dictionary_value(&IrType::Utf8));
        assert!(!primitive::is_dictionary_value(&IrType::Struct(Box::new(
            []
        ))));
    }

    #[test]
    fn optional_list_and_element_have_distinct_levels() {
        let item = PrimitiveType::builder("element", PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL)
            .with_id(4)
            .build()
            .unwrap();
        let repeated = GroupType::builder("list")
            .with_repetition(Repetition::REPEATED)
            .with_fields(vec![item.into()])
            .build()
            .unwrap();
        let list = GroupType::builder("items")
            .with_repetition(Repetition::OPTIONAL)
            .with_converted_type(ConvertedType::LIST)
            .with_id(3)
            .with_fields(vec![repeated.into()])
            .build()
            .unwrap();
        let binary = PrimitiveType::builder("b", PhysicalType::BYTE_ARRAY)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap();
        let root = GroupType::builder("s")
            .with_fields(vec![list.into(), binary.into()])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(root);
        let roots = Visitor::visit_schema(&schema).unwrap();
        let list = &roots[0];
        let ParquetFieldKind::List { element } = list.kind() else {
            panic!("expected an optional list");
        };
        assert_eq!(list.def_level(), 2);
        assert_eq!((element.rep_level(), element.def_level()), (1, 3));
        assert!(element.field().is_nullable());
    }

    #[test]
    fn timestamp_timezone_retargeting_and_hints_preserve_utc_flag() {
        use crate::schema::{DictKey, TimeUnit as IrTimeUnit};
        use par1_format::types::{LogicalType, TimeUnit};

        let ts_utc = PrimitiveType::builder("ts_utc", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::timestamp(true, TimeUnit::MICROS))
            .build()
            .unwrap();
        let ts_naive = PrimitiveType::builder("ts_naive", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::timestamp(false, TimeUnit::MICROS))
            .build()
            .unwrap();
        let ts_i96 = PrimitiveType::builder("ts_i96", PhysicalType::INT96)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let root = GroupType::builder("root")
            .with_fields(vec![ts_utc.into(), ts_naive.into(), ts_i96.into()])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(root);

        let def_utc = IrType::Timestamp(IrTimeUnit::Microsecond, Some("UTC".into()));
        let def_naive = IrType::Timestamp(IrTimeUnit::Microsecond, None);
        let def_i96 = IrType::Timestamp(IrTimeUnit::Nanosecond, None);
        let empty_tz = IrType::Timestamp(IrTimeUnit::Microsecond, Some("".into()));
        let ny_tz = IrType::Timestamp(IrTimeUnit::Microsecond, Some("America/New_York".into()));
        let dict_of = |v: IrType| IrType::Dict {
            key: DictKey::I8,
            value: Box::new(v),
            ordered: false,
        };

        // UTC-adjusted column accepts non-empty timezones of the same unit and
        // rejects None and Some("").
        assert!(primitive::accepts(&def_utc, PhysicalType::INT64, &def_utc));
        assert!(primitive::accepts(&def_utc, PhysicalType::INT64, &ny_tz));
        assert!(primitive::accepts(
            &def_utc,
            PhysicalType::INT64,
            &dict_of(ny_tz.clone())
        ));
        assert!(!primitive::accepts(
            &def_utc,
            PhysicalType::INT64,
            &def_naive
        ));
        assert!(!primitive::accepts(
            &def_utc,
            PhysicalType::INT64,
            &empty_tz
        ));
        assert!(!primitive::accepts(
            &def_utc,
            PhysicalType::INT64,
            &dict_of(empty_tz.clone())
        ));

        // Timezone-naive column accepts None and Some("") of the same unit and
        // rejects any non-empty timezone.
        assert!(primitive::accepts(
            &def_naive,
            PhysicalType::INT64,
            &def_naive
        ));
        assert!(primitive::accepts(
            &def_naive,
            PhysicalType::INT64,
            &empty_tz
        ));
        assert!(!primitive::accepts(
            &def_naive,
            PhysicalType::INT64,
            &def_utc
        ));
        assert!(!primitive::accepts(&def_naive, PhysicalType::INT64, &ny_tz));
        assert!(!primitive::accepts(
            &def_naive,
            PhysicalType::INT64,
            &dict_of(ny_tz.clone())
        ));

        // INT96 has no isAdjustedToUTC flag and accepts any unit / timezone.
        for target in [
            IrType::Timestamp(IrTimeUnit::Second, None),
            IrType::Timestamp(IrTimeUnit::Millisecond, Some("".into())),
            IrType::Timestamp(IrTimeUnit::Microsecond, Some("UTC".into())),
            IrType::Timestamp(IrTimeUnit::Nanosecond, Some("America/New_York".into())),
        ] {
            assert!(primitive::accepts(&def_i96, PhysicalType::INT96, &target));
        }

        // Direct IR HintSchema: incompatible hints fall back to defaults.
        let bad_hint = HintSchema {
            fields: vec![
                HintField {
                    name: "ts_utc".into(),
                    data_type: HintType::Ir(empty_tz.clone()),
                    metadata: BTreeMap::new(),
                    dict_is_ordered: None,
                },
                HintField {
                    name: "ts_naive".into(),
                    data_type: HintType::Ir(ny_tz.clone()),
                    metadata: BTreeMap::new(),
                    dict_is_ordered: None,
                },
                HintField {
                    name: "ts_i96".into(),
                    data_type: HintType::Ir(ny_tz.clone()),
                    metadata: BTreeMap::new(),
                    dict_is_ordered: None,
                },
            ],
            metadata: BTreeMap::new(),
        };
        let mapped = parquet_to_schema(
            &schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&bad_hint),
        )
        .unwrap();
        assert_eq!(mapped.schema().field(0).unwrap().data_type(), &def_utc);
        assert_eq!(mapped.schema().field(1).unwrap().data_type(), &def_naive);
        assert_eq!(mapped.schema().field(2).unwrap().data_type(), &ny_tz);

        // Requested schema rejects contradictory UTC/naive retargets.
        let req_bad_utc = IrSchema::new(vec![IrField::new("ts_utc", empty_tz, true)]);
        assert!(parquet_to_requested(&schema, &req_bad_utc, FieldMatching::Name).is_err());

        let req_bad_naive = IrSchema::new(vec![IrField::new("ts_naive", ny_tz, true)]);
        assert!(parquet_to_requested(&schema, &req_bad_naive, FieldMatching::Name).is_err());
    }

    #[test]
    fn utc_time_columns_preserve_adjusted_to_utc_metadata() {
        use crate::schema::{
            ADJUSTED_TO_UTC_META_KEY, DictKey, TimeUnit as IrTimeUnit, ir_to_parquet_schema,
        };
        use par1_format::types::{LogicalType, TimeUnit};

        let make_time = |name: &str, phys: PhysicalType, utc: bool, unit: TimeUnit| {
            PrimitiveType::builder(name, phys)
                .with_repetition(Repetition::OPTIONAL)
                .with_logical_type(LogicalType::time(utc, unit))
                .build()
                .unwrap()
        };
        // Explicit LogicalType(false) alongside legacy ConvertedType must stay naive.
        let naive_with_legacy = PrimitiveType::builder("t_naive_conv", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::time(false, TimeUnit::MICROS))
            .with_converted_type(ConvertedType::TIME_MICROS)
            .build()
            .unwrap();
        let legacy_ms = PrimitiveType::builder("t_legacy_ms", PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL)
            .with_converted_type(ConvertedType::TIME_MILLIS)
            .build()
            .unwrap();
        let legacy_us = PrimitiveType::builder("t_legacy_us", PhysicalType::INT64)
            .with_repetition(Repetition::OPTIONAL)
            .with_converted_type(ConvertedType::TIME_MICROS)
            .build()
            .unwrap();
        let in_struct = GroupType::builder("s")
            .with_repetition(Repetition::OPTIONAL)
            .with_fields(vec![
                make_time("st", PhysicalType::INT64, true, TimeUnit::MICROS).into(),
            ])
            .build()
            .unwrap();
        let in_list = GroupType::builder("l")
            .with_repetition(Repetition::OPTIONAL)
            .with_converted_type(ConvertedType::LIST)
            .with_fields(vec![
                GroupType::builder("list")
                    .with_repetition(Repetition::REPEATED)
                    .with_fields(vec![
                        make_time("element", PhysicalType::INT64, true, TimeUnit::NANOS).into(),
                    ])
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap();
        let in_map = GroupType::builder("m")
            .with_repetition(Repetition::OPTIONAL)
            .with_logical_type(LogicalType::Map)
            .with_fields(vec![
                GroupType::builder("key_value")
                    .with_repetition(Repetition::REPEATED)
                    .with_fields(vec![
                        PrimitiveType::builder("key", PhysicalType::INT32)
                            .with_repetition(Repetition::REQUIRED)
                            .with_logical_type(LogicalType::time(true, TimeUnit::MILLIS))
                            .build()
                            .unwrap()
                            .into(),
                        make_time("value", PhysicalType::INT64, true, TimeUnit::MICROS).into(),
                    ])
                    .build()
                    .unwrap()
                    .into(),
            ])
            .build()
            .unwrap();

        let root = GroupType::builder("root")
            .with_fields(vec![
                make_time("t_ms_utc", PhysicalType::INT32, true, TimeUnit::MILLIS).into(),
                make_time("t_us_utc", PhysicalType::INT64, true, TimeUnit::MICROS).into(),
                make_time("t_ns_utc", PhysicalType::INT64, true, TimeUnit::NANOS).into(),
                make_time("t_ms_naive", PhysicalType::INT32, false, TimeUnit::MILLIS).into(),
                make_time("t_us_naive", PhysicalType::INT64, false, TimeUnit::MICROS).into(),
                make_time("t_ns_naive", PhysicalType::INT64, false, TimeUnit::NANOS).into(),
                naive_with_legacy.into(),
                legacy_ms.into(),
                legacy_us.into(),
                in_struct.into(),
                in_list.into(),
                in_map.into(),
            ])
            .build()
            .unwrap();
        let schema = SchemaDescriptor::new(root);
        let mapped = parquet_to_schema(&schema, None, &ReadSchemaOptions::default(), None).unwrap();

        let utc_meta = |idx: usize| {
            mapped
                .schema()
                .field(idx)
                .unwrap()
                .metadata()
                .get(ADJUSTED_TO_UTC_META_KEY)
                .map(String::as_str)
        };
        assert_eq!(utc_meta(0), Some("true"));
        assert_eq!(utc_meta(1), Some("true"));
        assert_eq!(utc_meta(2), Some("true"));
        assert_eq!(utc_meta(3), None);
        assert_eq!(utc_meta(4), None);
        assert_eq!(utc_meta(5), None);
        assert_eq!(utc_meta(6), None);
        assert_eq!(utc_meta(7), Some("true"));
        assert_eq!(utc_meta(8), Some("true"));

        // Nested Struct, List, Map leaves all preserve adjusted_to_utc = "true".
        let IrType::Struct(s_fields) = mapped.schema().field(9).unwrap().data_type() else {
            panic!("expected struct");
        };
        assert_eq!(
            s_fields[0]
                .metadata()
                .get(ADJUSTED_TO_UTC_META_KEY)
                .map(String::as_str),
            Some("true")
        );
        let IrType::List(elem) = mapped.schema().field(10).unwrap().data_type() else {
            panic!("expected list");
        };
        assert_eq!(
            elem.metadata()
                .get(ADJUSTED_TO_UTC_META_KEY)
                .map(String::as_str),
            Some("true")
        );
        let IrType::Map(map) = mapped.schema().field(11).unwrap().data_type() else {
            panic!("expected map");
        };
        assert_eq!(
            map.key
                .metadata()
                .get(ADJUSTED_TO_UTC_META_KEY)
                .map(String::as_str),
            Some("true")
        );
        assert_eq!(
            map.value
                .metadata()
                .get(ADJUSTED_TO_UTC_META_KEY)
                .map(String::as_str),
            Some("true")
        );

        // Round-tripping back through ir_to_parquet_schema preserves exact UTC flags.
        let rewritten = ir_to_parquet_schema(mapped.schema(), false, None).unwrap();
        let expected_utc = [
            true, true, true, false, false, false, false, true, true, true, true, true, true,
        ];
        assert_eq!(rewritten.num_columns(), expected_utc.len());
        for (i, &want_utc) in expected_utc.iter().enumerate() {
            let Some(LogicalType::Time(t)) = rewritten.column(i).logical_type() else {
                panic!("expected LogicalType::Time on col {i}");
            };
            assert_eq!(t.is_adjusted_to_utc, want_utc, "col {i}");
        }

        // Hint interaction on UTC vs naive TIME columns:
        // - truthy hint value ("") is preserved verbatim on UTC TIME
        // - missing, "false", or incompatible type hint on UTC TIME retains "adjusted_to_utc": "true"
        // - dictionary hint on UTC TIME also preserves "adjusted_to_utc": "true"
        // - naive TIME strips contradictory truthy hints ("true", "", "1"),
        //   while keeping absent or explicit falsy hints ("false", "0")
        // - unannotated INT32 hinted as Time32(Second) is untouched
        let plain_i32 = PrimitiveType::builder("plain_sec", PhysicalType::INT32)
            .with_repetition(Repetition::OPTIONAL)
            .build()
            .unwrap();
        let small_root = GroupType::builder("small")
            .with_fields(vec![
                make_time("keep_empty", PhysicalType::INT64, true, TimeUnit::MICROS).into(),
                make_time("missing_key", PhysicalType::INT64, true, TimeUnit::MICROS).into(),
                make_time("false_key", PhysicalType::INT64, true, TimeUnit::MICROS).into(),
                make_time("dict_utc", PhysicalType::INT64, true, TimeUnit::MICROS).into(),
                make_time("bad_type_utc", PhysicalType::INT64, true, TimeUnit::MICROS).into(),
                make_time("naive_col", PhysicalType::INT64, false, TimeUnit::MICROS).into(),
                make_time("naive_true", PhysicalType::INT64, false, TimeUnit::MICROS).into(),
                make_time("naive_empty", PhysicalType::INT64, false, TimeUnit::MICROS).into(),
                make_time("naive_one", PhysicalType::INT64, false, TimeUnit::MICROS).into(),
                make_time("naive_false", PhysicalType::INT64, false, TimeUnit::MICROS).into(),
                make_time("naive_zero", PhysicalType::INT64, false, TimeUnit::MICROS).into(),
                plain_i32.into(),
            ])
            .build()
            .unwrap();
        let small_schema = SchemaDescriptor::new(small_root);
        let hint_field = |name: &str, data_type: HintType, meta: Option<&str>| HintField {
            name: name.into(),
            data_type,
            metadata: meta
                .map(|v| BTreeMap::from([(ADJUSTED_TO_UTC_META_KEY.to_string(), v.to_string())]))
                .unwrap_or_default(),
            dict_is_ordered: None,
        };
        let time_us = || HintType::Ir(IrType::Time64(IrTimeUnit::Microsecond));
        let hint = HintSchema {
            fields: vec![
                hint_field("keep_empty", time_us(), Some("")),
                hint_field("missing_key", time_us(), None),
                hint_field("false_key", time_us(), Some("false")),
                HintField {
                    name: "dict_utc".into(),
                    data_type: HintType::Dict {
                        key: Some(DictKey::I8),
                        value: Box::new(time_us()),
                    },
                    metadata: BTreeMap::new(),
                    dict_is_ordered: Some(false),
                },
                hint_field("bad_type_utc", HintType::Ir(IrType::Utf8), None),
                hint_field("naive_col", time_us(), None),
                hint_field("naive_true", time_us(), Some("true")),
                hint_field("naive_empty", time_us(), Some("")),
                hint_field("naive_one", time_us(), Some("1")),
                hint_field("naive_false", time_us(), Some("false")),
                hint_field("naive_zero", time_us(), Some("0")),
                hint_field(
                    "plain_sec",
                    HintType::Ir(IrType::Time32(IrTimeUnit::Second)),
                    Some(""),
                ),
            ],
            metadata: BTreeMap::new(),
        };
        let hinted = parquet_to_schema(
            &small_schema,
            None,
            &ReadSchemaOptions::default(),
            Some(&hint),
        )
        .unwrap();
        let hinted_meta = |idx: usize| {
            hinted
                .schema()
                .field(idx)
                .unwrap()
                .metadata()
                .get(ADJUSTED_TO_UTC_META_KEY)
                .map(String::as_str)
        };
        assert_eq!(hinted_meta(0), Some(""));
        assert_eq!(hinted_meta(1), Some("true"));
        assert_eq!(hinted_meta(2), Some("true"));
        assert!(matches!(
            hinted.schema().field(3).unwrap().data_type(),
            IrType::Dict { .. }
        ));
        assert_eq!(hinted_meta(3), Some("true"));
        assert_eq!(
            hinted.schema().field(4).unwrap().data_type(),
            &IrType::Time64(IrTimeUnit::Microsecond)
        );
        assert_eq!(hinted_meta(4), Some("true"));
        assert_eq!(hinted_meta(5), None);
        assert_eq!(hinted_meta(6), None);
        assert_eq!(hinted_meta(7), None);
        assert_eq!(hinted_meta(8), None);
        assert_eq!(hinted_meta(9), Some("false"));
        assert_eq!(hinted_meta(10), Some("0"));
        assert_eq!(
            hinted.schema().field(11).unwrap().data_type(),
            &IrType::Time32(IrTimeUnit::Second)
        );
        assert_eq!(hinted_meta(11), Some(""));

        // Corrupt/fallback physical + TIME pairings decoded from Thrift
        // SchemaElements fall back to plain physical types with no
        // adjusted_to_utc metadata.
        let make_elem = |name: &'static str,
                         physical_type: PhysicalType,
                         logical_type: Option<LogicalType>,
                         converted_type: Option<ConvertedType>| {
            par1_format::schema::SchemaElement {
                physical_type: Some(physical_type),
                type_length: None,
                repetition: Some(Repetition::OPTIONAL),
                name,
                num_children: None,
                converted_type,
                scale: None,
                precision: None,
                field_id: None,
                logical_type,
            }
        };
        let fallback_root = par1_format::schema::schema_from_elements(vec![
            par1_format::schema::SchemaElement {
                physical_type: None,
                type_length: None,
                repetition: None,
                name: "corrupt",
                num_children: Some(3),
                converted_type: None,
                scale: None,
                precision: None,
                field_id: None,
                logical_type: None,
            },
            make_elem(
                "i32_micros",
                PhysicalType::INT32,
                Some(LogicalType::time(true, TimeUnit::MICROS)),
                None,
            ),
            make_elem(
                "i64_millis",
                PhysicalType::INT64,
                Some(LogicalType::time(true, TimeUnit::MILLIS)),
                None,
            ),
            make_elem(
                "bin_time_millis",
                PhysicalType::BYTE_ARRAY,
                Some(LogicalType::time(true, TimeUnit::MILLIS)),
                Some(ConvertedType::TIME_MILLIS),
            ),
        ])
        .unwrap();
        let fallback_schema = SchemaDescriptor::new(fallback_root);
        for i in 0..3 {
            assert_eq!(
                primitive::time_utc_flag(fallback_schema.column(i).primitive()),
                None,
                "col {i}"
            );
        }
        let fallback_mapped =
            parquet_to_schema(&fallback_schema, None, &ReadSchemaOptions::default(), None).unwrap();
        assert_eq!(
            fallback_mapped.schema().field(0).unwrap().data_type(),
            &IrType::Int32
        );
        assert_eq!(
            fallback_mapped.schema().field(1).unwrap().data_type(),
            &IrType::Int64
        );
        assert_eq!(
            fallback_mapped.schema().field(2).unwrap().data_type(),
            &IrType::Binary
        );
        for i in 0..3 {
            assert_eq!(
                fallback_mapped
                    .schema()
                    .field(i)
                    .unwrap()
                    .metadata()
                    .get(ADJUSTED_TO_UTC_META_KEY),
                None,
                "col {i}"
            );
        }
    }
}
