//! Project a field tree onto a set of leaves.

use par1_ir::schema::{IrField, IrType};

use super::{ParquetField, ParquetFieldKind};

fn any_selected(node: &ParquetField, selected: &[bool]) -> bool {
    match node.kind() {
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

fn with_type(field: &IrField, data_type: IrType) -> IrField {
    IrField::new(field.name(), data_type, field.is_nullable())
        .with_metadata(field.metadata().clone())
}

/// `node` with the leaves `selected` and the groups above them; `None`
/// when none is under it.
///
/// A map with a selected leaf keeps its key whole, and of its value the
/// selected leaves (the whole value when only leaves of the key are
/// selected): a map cannot be read without its keys.
pub(super) fn project(node: &ParquetField, selected: &[bool]) -> Option<ParquetField> {
    let (field, kind) = match node.kind() {
        ParquetFieldKind::Primitive { .. } => {
            return any_selected(node, selected).then(|| node.clone());
        }
        ParquetFieldKind::Map { key, value } => {
            if !any_selected(node, selected) {
                return None;
            }
            let value = project(value, selected).unwrap_or_else(|| value.as_ref().clone());
            let IrType::Map(entries, sorted) = node.field().data_type() else {
                return Some(node.clone());
            };
            let kv = vec![key.field().clone(), value.field().clone()];
            let entries = with_type(entries, IrType::Struct(kv));
            (
                with_type(node.field(), IrType::Map(Box::new(entries), *sorted)),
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
            let fields: Vec<IrField> = children.iter().map(|c| c.field().clone()).collect();
            (
                with_type(node.field(), IrType::Struct(fields)),
                ParquetFieldKind::Struct { children },
            )
        }
        ParquetFieldKind::List { element } => {
            let element = project(element, selected)?;
            let item = Box::new(element.field().clone());
            let data_type = match node.field().data_type() {
                IrType::LargeList(_) => IrType::LargeList(item),
                IrType::ListView(_) => IrType::ListView(item),
                IrType::LargeListView(_) => IrType::LargeListView(item),
                IrType::FixedSizeList(_, size) => IrType::FixedSizeList(item, *size),
                _ => IrType::List(item),
            };
            (
                with_type(node.field(), data_type),
                ParquetFieldKind::List {
                    element: Box::new(element),
                },
            )
        }
    };
    Some(
        ParquetField::new(
            field,
            node.rep_level(),
            node.def_level(),
            node.nullable(),
            kind,
        )
        .with_lossy(node.lossy()),
    )
}
