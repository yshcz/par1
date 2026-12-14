//! Changing the Arrow types of a default [`ParquetField`] tree: to the
//! types an embedded Arrow schema hints at and the options choose
//! ([`apply_hints`]), or to the types of a requested schema
//! ([`retarget_fields`]). Neither changes the structure or the levels.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Fields};
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::Type as PhysicalType;

use super::primitive::{
    accepts, binary_as_string, default_type, hinted_type, is_unannotated_binary, lossy, view_type,
};
use super::{ArrowSchemaOptions, FieldMatching, ParquetField, ParquetFieldKind};
use par1_ir::schema::PARQUET_FIELD_ID_META_KEY;

/// The schema's leaves and the options, for both passes.
pub(super) struct Context<'a> {
    pub(super) columns: &'a [Arc<ColumnDescriptor>],
    pub(super) options: &'a ArrowSchemaOptions,
}

impl Context<'_> {
    fn column(&self, leaf: usize) -> Result<&ColumnDescriptor> {
        self.columns.get(leaf).map(AsRef::as_ref).ok_or_else(|| {
            ParquetError::general_fmt(format_args!(
                "The Arrow tree has a leaf {leaf} the schema has not"
            ))
        })
    }
}

/// Whether `hints` name `nodes` one by one, in order.
fn same_names(nodes: &[ParquetField], hints: &Fields) -> bool {
    nodes.len() == hints.len()
        && nodes
            .iter()
            .zip(hints.iter())
            .all(|(node, hint)| node.field.name() == hint.name())
}

/// `base` with type `data_type`, and the metadata (and dictionary order) of
/// `hint` when there is one.
fn rebuild(base: &Field, data_type: DataType, hint: Option<&Field>) -> FieldRef {
    let metadata = hint.map_or_else(|| base.metadata(), |hint| hint.metadata());
    let mut field =
        Field::new(base.name(), data_type, base.is_nullable()).with_metadata(metadata.clone());
    if let Some(ordered) = hint.and_then(Field::dict_is_ordered) {
        field = field.with_dict_is_ordered(ordered);
    }
    Arc::new(field)
}

/// The fields of the root with the hints of an embedded schema's `hints`,
/// which apply only when they name the fields one by one, and the options.
pub(super) fn apply_hints(
    nodes: &[ParquetField],
    hints: Option<&Fields>,
    context: &Context<'_>,
) -> Result<Vec<ParquetField>> {
    let hints = hints.filter(|hints| same_names(nodes, hints));
    nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            apply_hint(
                node,
                hints.and_then(|h| h.get(i)).map(AsRef::as_ref),
                context,
            )
        })
        .collect()
}

/// `node` with the types `hint` asks for where they are accepted.
///
/// A hint whose shape does not fit the node (a struct of other fields, a
/// list hint for a struct, ...) is ignored, with the hints below it.
fn apply_hint(
    node: &ParquetField,
    hint: Option<&Field>,
    context: &Context<'_>,
) -> Result<ParquetField> {
    let base = node.field.as_ref();
    let mut leaf_lossy = None;
    let (field, kind) = match &node.kind {
        ParquetFieldKind::Primitive { leaf } => {
            let primitive = context.column(*leaf)?.primitive();
            let physical = primitive.physical_type();
            let options = context.options;
            let mut data_type = match (&options.int96, physical) {
                (Some(int96), PhysicalType::INT96) => {
                    DataType::Timestamp(int96.unit, int96.timezone.clone())
                }
                _ => match hint {
                    Some(hint) => hinted_type(base.data_type(), physical, hint.data_type()),
                    None => base.data_type().clone(),
                },
            };
            if options.binary_as_string && is_unannotated_binary(primitive) {
                data_type = binary_as_string(data_type);
            }
            if options.force_view_types {
                data_type = view_type(data_type);
            }
            leaf_lossy = lossy(base.data_type(), physical, &data_type);
            (rebuild(base, data_type, hint), node.kind.clone())
        }
        ParquetFieldKind::Struct { children } => {
            let hints = match hint.map(Field::data_type) {
                Some(DataType::Struct(hints)) if same_names(children, hints) => Some(hints),
                _ => None,
            };
            let hint = hint.filter(|_| hints.is_some());
            let children = children
                .iter()
                .enumerate()
                .map(|(i, child)| {
                    apply_hint(
                        child,
                        hints.and_then(|h| h.get(i)).map(AsRef::as_ref),
                        context,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let fields: Fields = children.iter().map(|c| Arc::clone(&c.field)).collect();
            (
                rebuild(base, DataType::Struct(fields), hint),
                ParquetFieldKind::Struct { children },
            )
        }
        ParquetFieldKind::List { element } => {
            let (hint, element_hint) = match hint.map(|h| (h, h.data_type())) {
                Some((
                    hint,
                    DataType::List(e)
                    | DataType::LargeList(e)
                    | DataType::ListView(e)
                    | DataType::LargeListView(e),
                )) => (Some(hint), Some(e.as_ref())),
                Some((hint, DataType::FixedSizeList(e, size))) if *size >= 0 => {
                    (Some(hint), Some(e.as_ref()))
                }
                _ => (None, None),
            };
            let element = apply_hint(element, element_hint, context)?;
            let item = Arc::clone(&element.field);
            let data_type = match hint.map(Field::data_type) {
                Some(DataType::LargeList(_)) => DataType::LargeList(item),
                Some(DataType::ListView(_)) => DataType::ListView(item),
                Some(DataType::LargeListView(_)) => DataType::LargeListView(item),
                Some(DataType::FixedSizeList(_, size)) => DataType::FixedSizeList(item, *size),
                _ => DataType::List(item),
            };
            (
                rebuild(base, data_type, hint),
                ParquetFieldKind::List {
                    element: Box::new(element),
                },
            )
        }
        ParquetFieldKind::Map { key, value } => {
            let DataType::Map(base_entries, _) = base.data_type() else {
                return Err(ParquetError::general_fmt(format_args!(
                    "The Arrow tree has a map '{}' of type {}",
                    base.name(),
                    base.data_type()
                )));
            };
            let (hint, entries_hint, sorted, key_hint, value_hint) =
                match hint.map(|h| (h, h.data_type())) {
                    Some((hint, DataType::Map(entries, sorted))) => match entries.data_type() {
                        DataType::Struct(kv) if kv.len() == 2 => (
                            Some(hint),
                            Some(entries.as_ref()),
                            *sorted,
                            kv.first().map(AsRef::as_ref),
                            kv.get(1).map(AsRef::as_ref),
                        ),
                        _ => (None, None, false, None, None),
                    },
                    _ => (None, None, false, None, None),
                };
            let key = apply_hint(key, key_hint, context)?;
            let value = apply_hint(value, value_hint, context)?;
            let entries = rebuild(
                base_entries,
                DataType::Struct(Fields::from(vec![
                    Arc::clone(&key.field),
                    Arc::clone(&value.field),
                ])),
                entries_hint,
            );
            (
                rebuild(base, DataType::Map(entries, sorted), hint),
                ParquetFieldKind::Map {
                    key: Box::new(key),
                    value: Box::new(value),
                },
            )
        }
    };
    Ok(ParquetField {
        field,
        rep_level: node.rep_level,
        def_level: node.def_level,
        nullable: node.nullable,
        kind,
        lossy: leaf_lossy,
    })
}

fn invalid(message: String) -> ParquetError {
    ParquetError::invalid_input(message)
}

/// The field id in `field`'s `PARQUET:field_id` metadata.
fn field_id(field: &Field) -> Option<i32> {
    field
        .metadata()
        .get(PARQUET_FIELD_ID_META_KEY)?
        .trim()
        .parse()
        .ok()
}

/// Where the nodes of one struct level are, by what requested fields match:
/// the node of each name or field id, `None` when several have it.
enum NodeIndex<'a> {
    Name(HashMap<&'a str, Option<usize>>),
    FieldId(HashMap<i32, Option<usize>>),
    Position(usize),
}

impl<'a> NodeIndex<'a> {
    fn new(nodes: &'a [ParquetField], matching: FieldMatching) -> Self {
        fn insert<K: Eq + std::hash::Hash>(map: &mut HashMap<K, Option<usize>>, key: K, i: usize) {
            map.entry(key)
                .and_modify(|found| *found = None)
                .or_insert(Some(i));
        }
        match matching {
            FieldMatching::Name => {
                let mut map = HashMap::with_capacity(nodes.len());
                for (i, node) in nodes.iter().enumerate() {
                    insert(&mut map, node.field.name().as_str(), i);
                }
                Self::Name(map)
            }
            FieldMatching::FieldId => {
                let mut map = HashMap::with_capacity(nodes.len());
                for (i, node) in nodes.iter().enumerate() {
                    if let Some(id) = field_id(&node.field) {
                        insert(&mut map, id, i);
                    }
                }
                Self::FieldId(map)
            }
            FieldMatching::Position => Self::Position(nodes.len()),
        }
    }

    /// The node `requested`, at `position` among the requested fields,
    /// matches; `None` when none does. Errors when several do, or when it
    /// has no field id to match by.
    fn find(&self, requested: &Field, position: usize, place: &str) -> Result<Option<usize>> {
        let several = |what: String| {
            invalid(format!(
                "Requested field '{}'{what} matches several fields of {place}",
                requested.name()
            ))
        };
        match self {
            Self::Name(map) => match map.get(requested.name().as_str()) {
                Some(None) => Err(several(String::new())),
                found => Ok(found.copied().flatten()),
            },
            Self::FieldId(map) => {
                let Some(id) = field_id(requested) else {
                    return Err(invalid(format!(
                        "Requested field '{}' has no {PARQUET_FIELD_ID_META_KEY} to match",
                        requested.name()
                    )));
                };
                match map.get(&id) {
                    Some(None) => Err(several(format!(" (field id {id})"))),
                    found => Ok(found.copied().flatten()),
                }
            }
            Self::Position(len) => Ok((position < *len).then_some(position)),
        }
    }
}

/// The nodes `requested` asks for, in its order, matched by `matching`
/// among `nodes`, the children of `path` (empty for the root).
///
/// Every requested field must match a node, and no node twice; nodes not
/// requested are left out.
pub(super) fn retarget_fields(
    nodes: &[ParquetField],
    requested: &Fields,
    matching: FieldMatching,
    context: &Context<'_>,
    path: &str,
) -> Result<Vec<ParquetField>> {
    let mut used = vec![false; nodes.len()];
    let place = if path.is_empty() {
        "the Parquet schema".to_string()
    } else {
        format!("Parquet group '{path}'")
    };
    let index = NodeIndex::new(nodes, matching);
    requested
        .iter()
        .enumerate()
        .map(|(position, requested)| {
            let found = index.find(requested, position, &place)?;
            let Some((node, used)) = found.and_then(|i| nodes.get(i).zip(used.get_mut(i))) else {
                return Err(invalid(format!(
                    "Requested field '{}' matches no field of {place} (by {})",
                    requested.name(),
                    matching.describe()
                )));
            };
            if std::mem::replace(used, true) {
                return Err(invalid(format!(
                    "Requested field '{}' matches field '{}' of {place}, matched already",
                    requested.name(),
                    node.field.name()
                )));
            }
            let child_path = if path.is_empty() {
                node.field.name().clone()
            } else {
                format!("{path}.{}", node.field.name())
            };
            retarget(node, requested, matching, context, &child_path)
        })
        .collect()
}

/// `node` read as `requested`, the Parquet field at `path`.
fn retarget(
    node: &ParquetField,
    requested: &FieldRef,
    matching: FieldMatching,
    context: &Context<'_>,
    path: &str,
) -> Result<ParquetField> {
    if !requested.is_nullable() && node.field.is_nullable() {
        return Err(invalid(format!(
            "Requested field '{}' is not nullable, but Parquet field '{path}' is",
            requested.name()
        )));
    }
    let mismatch = |what: &str| {
        invalid(format!(
            "Requested field '{}' of type {} cannot be read from Parquet {what} '{path}'",
            requested.name(),
            requested.data_type()
        ))
    };
    let mut leaf_lossy = None;
    let kind = match (&node.kind, requested.data_type()) {
        (ParquetFieldKind::Primitive { leaf }, target) => {
            let column = context.column(*leaf)?;
            let primitive = column.primitive();
            let default = default_type(primitive);
            if !accepts(&default, primitive.physical_type(), target) {
                return Err(invalid(format!(
                    "Requested field '{}' of type {target} cannot be read from Parquet column \
                     '{}' of physical type {}, logical type {:?}, converted type {:?}, which reads \
                     as {default}",
                    requested.name(),
                    column.path(),
                    primitive.physical_type(),
                    primitive.logical_type(),
                    primitive.converted_type(),
                )));
            }
            leaf_lossy = lossy(&default, primitive.physical_type(), target);
            node.kind.clone()
        }
        (ParquetFieldKind::Struct { .. }, DataType::Struct(fields)) if fields.is_empty() => {
            return Err(invalid(format!(
                "Requested struct field '{}' selects no column of Parquet group '{path}': a \
                 struct needs a leaf to read its length and nulls from",
                requested.name()
            )));
        }
        (ParquetFieldKind::Struct { children }, DataType::Struct(fields)) => {
            ParquetFieldKind::Struct {
                children: retarget_fields(children, fields, matching, context, path)?,
            }
        }
        (ParquetFieldKind::Struct { .. }, _) => return Err(mismatch("struct")),
        (
            ParquetFieldKind::List { element },
            DataType::List(item)
            | DataType::LargeList(item)
            | DataType::ListView(item)
            | DataType::LargeListView(item),
        ) => ParquetFieldKind::List {
            element: Box::new(retarget(element, item, matching, context, path)?),
        },
        (ParquetFieldKind::List { element }, DataType::FixedSizeList(item, size)) if *size >= 0 => {
            ParquetFieldKind::List {
                element: Box::new(retarget(element, item, matching, context, path)?),
            }
        }
        (ParquetFieldKind::List { .. }, _) => return Err(mismatch("list")),
        (ParquetFieldKind::Map { key, value }, DataType::Map(entries, _)) => {
            let DataType::Struct(kv) = entries.data_type() else {
                return Err(mismatch("map"));
            };
            let [requested_key, requested_value] = kv.as_ref() else {
                return Err(mismatch("map"));
            };
            ParquetFieldKind::Map {
                key: Box::new(retarget(key, requested_key, matching, context, path)?),
                value: Box::new(retarget(value, requested_value, matching, context, path)?),
            }
        }
        (ParquetFieldKind::Map { .. }, _) => return Err(mismatch("map")),
    };
    Ok(ParquetField {
        field: Arc::clone(requested),
        rep_level: node.rep_level,
        def_level: node.def_level,
        nullable: node.nullable,
        kind,
        lossy: leaf_lossy,
    })
}
