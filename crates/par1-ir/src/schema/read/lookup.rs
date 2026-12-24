//! Projects a field tree onto the Parquet leaf columns selected for a read.
//!
//! For example, selecting only `user.name` from a struct with `name` and
//! `email` keeps the `user` struct with just its `name` field.
//!
//! Each container determines which fields the reader keeps.
//!
//! - **Structs** keep the selected children in their original order.
//! - **Lists** preserve their layout. Selecting `name` from a list of users
//!   produces a list of structs containing just `name`.
//! - **Maps** always keep the entire key. The reader keeps the selected
//!   parts of the value, or the entire value if only key columns were selected.
//!
//! If projection changes a container's structure, the reader drops its Arrow
//! extension and keeps its other metadata. Unchanged fields keep their
//! extensions.

use crate::schema::IrMap;
use crate::schema::{IrField, IrType};

use super::metadata::strip_extension_metadata;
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

fn with_type(field: &IrField, data_type: IrType, storage_changed: bool) -> IrField {
    let mut metadata = field.metadata().clone();
    if storage_changed {
        strip_extension_metadata(&mut metadata);
    }
    IrField::new(field.name(), data_type, field.is_nullable()).with_metadata(metadata)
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
    let mut out: Vec<Option<(ParquetField, bool)>> = Vec::new();
    while let Some(step) = stack.pop() {
        let built = match step {
            Step::Enter(node) => match node.kind() {
                ParquetFieldKind::Primitive { leaf } => {
                    out.push(
                        selected
                            .get(*leaf)
                            .copied()
                            .unwrap_or(false)
                            .then(|| (clone_parquet_field(node), false)),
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
                let items: Vec<(ParquetField, bool)> = out.drain(start..).flatten().collect();
                if items.is_empty() {
                    None
                } else {
                    let mut storage_changed = items.len() != count;
                    let mut children = Vec::with_capacity(items.len());
                    for (child, child_changed) in items {
                        storage_changed |= child_changed;
                        children.push(child);
                    }
                    let fields: Box<[IrField]> =
                        children.iter().map(|c| c.field().clone()).collect();
                    Some((
                        ParquetField::new(
                            with_type(node.field(), IrType::Struct(fields), storage_changed),
                            node.rep_level(),
                            node.def_level(),
                            node.nullable(),
                            ParquetFieldKind::Struct { children },
                        )
                        .with_lossy(node.lossy()),
                        storage_changed,
                    ))
                }
            }
            Step::List(node) => out.pop().flatten().map(|(element, elem_changed)| {
                let item = Box::new(element.field().clone());
                let data_type = match node.field().data_type() {
                    IrType::LargeList(_) => IrType::LargeList(item),
                    IrType::ListView(_) => IrType::ListView(item),
                    IrType::LargeListView(_) => IrType::LargeListView(item),
                    IrType::FixedSizeList(_, size) => IrType::FixedSizeList(item, *size),
                    _ => IrType::List(item),
                };
                (
                    ParquetField::new(
                        with_type(node.field(), data_type, elem_changed),
                        node.rep_level(),
                        node.def_level(),
                        node.nullable(),
                        ParquetFieldKind::List {
                            element: Box::new(element),
                        },
                    )
                    .with_lossy(node.lossy()),
                    elem_changed,
                )
            }),
            Step::Map(node, key, orig_value) => {
                let (value, val_changed) = out
                    .pop()
                    .flatten()
                    .unwrap_or_else(|| (clone_parquet_field(orig_value), false));
                match node.field().data_type() {
                    IrType::Map(map) => {
                        let mut entries_meta = map.entries_meta.clone();
                        if val_changed {
                            strip_extension_metadata(&mut entries_meta);
                        }
                        let next_map = IrMap::new(
                            map.entries_name.clone(),
                            key.field().clone(),
                            value.field().clone(),
                            map.sorted,
                        )
                        .with_entries_meta(entries_meta);
                        Some((
                            ParquetField::new(
                                with_type(
                                    node.field(),
                                    IrType::Map(Box::new(next_map)),
                                    val_changed,
                                ),
                                node.rep_level(),
                                node.def_level(),
                                node.nullable(),
                                ParquetFieldKind::Map {
                                    key: Box::new(clone_parquet_field(key)),
                                    value: Box::new(value),
                                },
                            )
                            .with_lossy(node.lossy()),
                            val_changed,
                        ))
                    }
                    _ => Some((clone_parquet_field(node), false)),
                }
            }
        };
        out.push(built);
    }
    out.pop().flatten().map(|(field, _)| field)
}
