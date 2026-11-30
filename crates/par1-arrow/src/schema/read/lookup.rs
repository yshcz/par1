//! Finding leaf columns by path and field id, and projecting a
//! [`ParquetField`] tree onto some of its leaves.

use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Fields};
pub(super) use par1_ir::schema::LeafLookup;

use super::{ParquetField, ParquetFieldKind};

/// Whether a leaf under `node` is selected.
fn any_selected(node: &ParquetField, selected: &[bool]) -> bool {
    match &node.kind {
        ParquetFieldKind::Primitive { leaf } => selected.get(*leaf).copied().unwrap_or(false),
        ParquetFieldKind::Struct { children } => {
            children.iter().any(|child| any_selected(child, selected))
        }
        ParquetFieldKind::List { element } => any_selected(element, selected),
        ParquetFieldKind::Map { key, value } => {
            any_selected(key, selected) || any_selected(value, selected)
        }
    }
}

fn with_type(field: &Field, data_type: DataType) -> FieldRef {
    Arc::new(
        Field::new(field.name(), data_type, field.is_nullable())
            .with_metadata(field.metadata().clone()),
    )
}

/// `node` with the leaves `selected` and the groups above them; `None`
/// when none is under it.
///
/// A map with a selected leaf keeps its key whole, and of its value the
/// selected leaves (the whole value when only leaves of the key are
/// selected): a map cannot be read without its keys.
pub(super) fn project(node: &ParquetField, selected: &[bool]) -> Option<ParquetField> {
    let (field, kind) = match &node.kind {
        ParquetFieldKind::Primitive { .. } => {
            return any_selected(node, selected).then(|| node.clone());
        }
        ParquetFieldKind::Map { key, value } => {
            if !any_selected(node, selected) {
                return None;
            }
            let value = project(value, selected).unwrap_or_else(|| value.as_ref().clone());
            let DataType::Map(entries, sorted) = node.field.data_type() else {
                return Some(node.clone());
            };
            let kv = Fields::from(vec![Arc::clone(&key.field), Arc::clone(&value.field)]);
            let entries = with_type(entries, DataType::Struct(kv));
            (
                with_type(&node.field, DataType::Map(entries, *sorted)),
                ParquetFieldKind::Map {
                    key: key.clone(),
                    value: Box::new(value),
                },
            )
        }
        ParquetFieldKind::Struct { children } => {
            let children: Vec<ParquetField> = children
                .iter()
                .filter_map(|child| project(child, selected))
                .collect();
            if children.is_empty() {
                return None;
            }
            let fields: Fields = children.iter().map(|c| Arc::clone(&c.field)).collect();
            (
                with_type(&node.field, DataType::Struct(fields)),
                ParquetFieldKind::Struct { children },
            )
        }
        ParquetFieldKind::List { element } => {
            let element = project(element, selected)?;
            let item = Arc::clone(&element.field);
            let data_type = match node.field.data_type() {
                DataType::LargeList(_) => DataType::LargeList(item),
                DataType::ListView(_) => DataType::ListView(item),
                DataType::LargeListView(_) => DataType::LargeListView(item),
                DataType::FixedSizeList(_, size) => DataType::FixedSizeList(item, *size),
                _ => DataType::List(item),
            };
            (
                with_type(&node.field, data_type),
                ParquetFieldKind::List {
                    element: Box::new(element),
                },
            )
        }
    };
    Some(ParquetField {
        field,
        rep_level: node.rep_level,
        def_level: node.def_level,
        nullable: node.nullable,
        kind,
        lossy: node.lossy,
    })
}
