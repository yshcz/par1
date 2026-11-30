//! Changing the Arrow types of a default [`ParquetField`] tree: to the
//! types an embedded Arrow schema hints at and the options choose
//! ([`apply_hints`]). Hints do not change the structure or the levels.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::Type as PhysicalType;
use par1_ir::schema::{DataType, Field};

use super::primitive::{binary_as_string, hinted_type, is_unannotated_binary, lossy, view_type};
use super::{ParquetField, ParquetFieldKind, SchemaOptions};

/// The schema's leaves and the options, for both passes.
pub(super) struct Context<'a> {
    pub(super) columns: &'a [Arc<ColumnDescriptor>],
    pub(super) options: &'a SchemaOptions,
}

impl Context<'_> {
    fn column(&self, leaf: usize) -> Result<&ColumnDescriptor> {
        self.columns.get(leaf).map(Arc::as_ref).ok_or_else(|| {
            ParquetError::General(format!(
                "The Arrow tree has a leaf {leaf} the schema has not"
            ))
        })
    }
}

/// Whether `hints` name `nodes` one by one, in order.
fn same_names(nodes: &[ParquetField], hints: &[Field]) -> bool {
    nodes.len() == hints.len()
        && nodes
            .iter()
            .zip(hints.iter())
            .all(|(node, hint)| node.field().name() == hint.name())
}

/// `base` with type `data_type`, and the metadata (and dictionary order) of
/// `hint` when there is one.
fn rebuild(base: &Field, data_type: DataType, hint: Option<&Field>) -> Field {
    let metadata = hint.map_or_else(|| base.metadata(), |hint| hint.metadata());
    let mut field =
        Field::new(base.name(), data_type, base.is_nullable()).with_metadata(metadata.clone());
    if let Some(ordered) = hint.and_then(Field::dict_is_ordered) {
        field = field.with_dict_is_ordered(ordered);
    }
    field
}

/// The fields of the root with the hints of an embedded schema's `hints`,
/// which apply only when they name the fields one by one, and the options.
pub(super) fn apply_hints(
    nodes: &[ParquetField],
    hints: Option<&[Field]>,
    context: &Context<'_>,
) -> Result<Vec<ParquetField>> {
    let hints = hints.filter(|hints| same_names(nodes, hints));
    nodes
        .iter()
        .enumerate()
        .map(|(i, node)| apply_hint(node, hints.and_then(|h| h.get(i)), context))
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
    let base = node.field();
    let mut leaf_lossy = None;
    let (field, kind) = match node.kind() {
        ParquetFieldKind::Primitive { leaf } => {
            let primitive = context.column(*leaf)?.primitive();
            let physical = primitive.physical_type();
            let options = context.options;
            let mut data_type = match physical {
                PhysicalType::INT96
                    if options.int96_time_unit != par1_ir::schema::TimeUnit::Nanosecond
                        || options.int96_timezone.is_some() =>
                {
                    DataType::Timestamp(options.int96_time_unit, options.int96_timezone.clone())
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
            (rebuild(base, data_type, hint), node.kind().clone())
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
                .map(|(i, child)| apply_hint(child, hints.and_then(|h| h.get(i)), context))
                .collect::<Result<Vec<_>>>()?;
            let fields: Vec<Field> = children.iter().map(|c| c.field().clone()).collect();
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
            let item = Box::new(element.field().clone());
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
                return Err(ParquetError::General(format!(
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
                            kv.first(),
                            kv.get(1),
                        ),
                        _ => (None, None, false, None, None),
                    },
                    _ => (None, None, false, None, None),
                };
            let key = apply_hint(key, key_hint, context)?;
            let value = apply_hint(value, value_hint, context)?;
            let entries = rebuild(
                base_entries,
                DataType::Struct(vec![key.field().clone(), value.field().clone()]),
                entries_hint,
            );
            (
                rebuild(base, DataType::Map(Box::new(entries), sorted), hint),
                ParquetFieldKind::Map {
                    key: Box::new(key),
                    value: Box::new(value),
                },
            )
        }
    };
    Ok(ParquetField::new(
        field,
        node.rep_level(),
        node.def_level(),
        node.nullable(),
        kind,
    )
    .with_lossy(leaf_lossy))
}
