//! Project a field tree onto a set of leaves.

use crate::schema::IrMap;
use crate::schema::{IrField, IrType};

use super::{ParquetField, ParquetFieldKind};

fn any_selected(root: &ParquetField, selected: &[bool]) -> bool {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node.kind() {
            ParquetFieldKind::Primitive { leaf } => {
                if selected.get(*leaf).copied().unwrap_or(false) {
                    return true;
                }
            }
            ParquetFieldKind::Struct { children } => stack.extend(children.iter()),
            ParquetFieldKind::List { element } => stack.push(element),
            ParquetFieldKind::Map { key, value } => {
                stack.push(key);
                stack.push(value);
            }
        }
    }
    false
}

fn with_type(field: &IrField, data_type: IrType) -> IrField {
    IrField::new(field.name(), data_type, field.is_nullable())
        .with_metadata(field.metadata().clone())
}

fn clone_parquet_field(root: &ParquetField) -> ParquetField {
    enum Step<'a> {
        Enter(&'a ParquetField),
        Struct(&'a ParquetField, usize),
        List(&'a ParquetField),
        Map(&'a ParquetField),
    }
    let mut stack = vec![Step::Enter(root)];
    let mut out: Vec<ParquetField> = Vec::new();
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(node) => match node.kind() {
                ParquetFieldKind::Primitive { leaf } => {
                    out.push(
                        ParquetField::new(
                            node.field().clone(),
                            node.rep_level(),
                            node.def_level(),
                            node.nullable(),
                            ParquetFieldKind::Primitive { leaf: *leaf },
                        )
                        .with_lossy(node.lossy()),
                    );
                }
                ParquetFieldKind::Struct { children } => {
                    stack.push(Step::Struct(node, children.len()));
                    for child in children.iter().rev() {
                        stack.push(Step::Enter(child));
                    }
                }
                ParquetFieldKind::List { element } => {
                    stack.push(Step::List(node));
                    stack.push(Step::Enter(element));
                }
                ParquetFieldKind::Map { key, value } => {
                    stack.push(Step::Map(node));
                    stack.push(Step::Enter(value));
                    stack.push(Step::Enter(key));
                }
            },
            Step::Struct(node, count) => {
                let start = out.len() - count;
                let children = out.split_off(start);
                out.push(
                    ParquetField::new(
                        node.field().clone(),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::Struct { children },
                    )
                    .with_lossy(node.lossy()),
                );
            }
            Step::List(node) => {
                let element = Box::new(out.pop().expect("cloned list element"));
                out.push(
                    ParquetField::new(
                        node.field().clone(),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::List { element },
                    )
                    .with_lossy(node.lossy()),
                );
            }
            Step::Map(node) => {
                let value = Box::new(out.pop().expect("cloned map value"));
                let key = Box::new(out.pop().expect("cloned map key"));
                out.push(
                    ParquetField::new(
                        node.field().clone(),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::Map { key, value },
                    )
                    .with_lossy(node.lossy()),
                );
            }
        }
    }
    out.pop().expect("cloned root field")
}

/// `node` with the leaves `selected` and the groups above them; `None`
/// when none is under it.
///
/// A map with a selected leaf keeps its key whole, and of its value the
/// selected leaves (the whole value when only leaves of the key are
/// selected): a map cannot be read without its keys.
pub(super) fn project(root: &ParquetField, selected: &[bool]) -> Option<ParquetField> {
    enum Step<'a> {
        Enter(&'a ParquetField),
        Struct(&'a ParquetField, usize),
        List(&'a ParquetField),
        Map(&'a ParquetField, &'a ParquetField, &'a ParquetField),
    }
    let mut stack = vec![Step::Enter(root)];
    let mut out: Vec<Option<ParquetField>> = Vec::new();
    while let Some(step) = stack.pop() {
        let built = match step {
            Step::Enter(node) => match node.kind() {
                ParquetFieldKind::Primitive { leaf } => {
                    out.push(
                        selected
                            .get(*leaf)
                            .copied()
                            .unwrap_or(false)
                            .then(|| clone_parquet_field(node)),
                    );
                    continue;
                }
                ParquetFieldKind::Struct { children } => {
                    stack.push(Step::Struct(node, children.len()));
                    for child in children.iter().rev() {
                        stack.push(Step::Enter(child));
                    }
                    continue;
                }
                ParquetFieldKind::List { element } => {
                    stack.push(Step::List(node));
                    stack.push(Step::Enter(element));
                    continue;
                }
                ParquetFieldKind::Map { key, value } => {
                    if !any_selected(node, selected) {
                        out.push(None);
                        continue;
                    }
                    stack.push(Step::Map(node, key, value));
                    stack.push(Step::Enter(value));
                    continue;
                }
            },
            Step::Struct(node, count) => {
                let start = out.len() - count;
                let children: Vec<ParquetField> = out.drain(start..).flatten().collect();
                if children.is_empty() {
                    None
                } else {
                    let fields: Box<[IrField]> =
                        children.iter().map(|c| c.field().clone()).collect();
                    Some(
                        ParquetField::new(
                            with_type(node.field(), IrType::Struct(fields)),
                            node.rep_level(),
                            node.def_level(),
                            node.nullable(),
                            ParquetFieldKind::Struct { children },
                        )
                        .with_lossy(node.lossy()),
                    )
                }
            }
            Step::List(node) => out.pop().flatten().map(|element| {
                let item = Box::new(element.field().clone());
                let data_type = match node.field().data_type() {
                    IrType::LargeList(_) => IrType::LargeList(item),
                    IrType::ListView(_) => IrType::ListView(item),
                    IrType::LargeListView(_) => IrType::LargeListView(item),
                    IrType::FixedSizeList(_, size) => IrType::FixedSizeList(item, *size),
                    _ => IrType::List(item),
                };
                ParquetField::new(
                    with_type(node.field(), data_type),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::List {
                        element: Box::new(element),
                    },
                )
                .with_lossy(node.lossy())
            }),
            Step::Map(node, key, orig_value) => {
                let value = out
                    .pop()
                    .flatten()
                    .unwrap_or_else(|| clone_parquet_field(orig_value));
                match node.field().data_type() {
                    IrType::Map(map) => {
                        let next_map = IrMap::new(
                            map.entries_name.clone(),
                            key.field().clone(),
                            value.field().clone(),
                            map.sorted,
                        )
                        .with_entries_meta(map.entries_meta.clone());
                        Some(
                            ParquetField::new(
                                with_type(node.field(), IrType::Map(Box::new(next_map))),
                                node.rep_level(),
                                node.def_level(),
                                node.nullable(),
                                ParquetFieldKind::Map {
                                    key: Box::new(clone_parquet_field(key)),
                                    value: Box::new(value),
                                },
                            )
                            .with_lossy(node.lossy()),
                        )
                    }
                    _ => Some(clone_parquet_field(node)),
                }
            }
        };
        out.push(built);
    }
    out.pop().flatten()
}
