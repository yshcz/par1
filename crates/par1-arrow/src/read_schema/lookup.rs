//! Finding leaf columns by path and field id, and projecting a
//! [`ParquetField`] tree onto some of its leaves.

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;

use arrow_schema::{DataType, Field, FieldRef, Fields};
use par1_format::schema::{SchemaDescriptor, Type};

use super::{ParquetField, ParquetFieldKind};

/// The leaves of a Parquet schema by path and by field id.
#[derive(Debug, Clone, Default)]
pub(super) struct LeafLookup {
    /// The path of every leaf and the leaf, sorted.
    paths: Vec<(Vec<String>, usize)>,
    /// The field id of every node that has one and the range of its leaves,
    /// sorted.
    ids: Vec<(i32, Range<usize>)>,
    /// The field id of every leaf that has one and the leaf, sorted.
    leaf_ids: Vec<(i32, usize)>,
}

fn compare_path(path: &[String], parts: &[&str]) -> Ordering {
    path.iter().map(String::as_str).cmp(parts.iter().copied())
}

impl LeafLookup {
    pub(super) fn new(schema: &SchemaDescriptor) -> Self {
        let mut paths: Vec<(Vec<String>, usize)> = schema
            .columns()
            .iter()
            .enumerate()
            .map(|(leaf, column)| (column.path().parts().to_vec(), leaf))
            .collect();
        paths.sort_unstable();
        let mut lookup = Self {
            paths,
            ids: Vec::new(),
            leaf_ids: Vec::new(),
        };
        // The schema's depth is bounded: `schema_from_elements` checks it,
        // and the conversion before this checks it again.
        let mut next_leaf = 0;
        for field in schema.root().fields() {
            lookup.add_ids(field, &mut next_leaf);
        }
        lookup
            .ids
            .sort_unstable_by_key(|(id, leaves)| (*id, leaves.start));
        lookup.leaf_ids.sort_unstable();
        lookup
    }

    fn add_ids(&mut self, node: &Type, next_leaf: &mut usize) {
        let start = *next_leaf;
        match node {
            Type::Primitive(_) => {
                if let Some(id) = node.field_id() {
                    self.leaf_ids.push((id, start));
                }
                *next_leaf += 1;
            }
            Type::Group(group) => {
                for field in group.fields() {
                    self.add_ids(field, next_leaf);
                }
            }
        }
        if let Some(id) = node.field_id()
            && start < *next_leaf
        {
            self.ids.push((id, start..*next_leaf));
        }
    }

    /// The first leaf at exactly `parts`.
    pub(super) fn leaf_for_path(&self, parts: &[&str]) -> Option<usize> {
        let i = self
            .paths
            .partition_point(|(path, _)| compare_path(path, parts) == Ordering::Less);
        let (path, leaf) = self.paths.get(i)?;
        (compare_path(path, parts) == Ordering::Equal).then_some(*leaf)
    }

    /// The leaves whose path starts with `parts`, in schema order.
    pub(super) fn leaves_for_path(&self, parts: &[&str]) -> Vec<usize> {
        let start = self
            .paths
            .partition_point(|(path, _)| compare_path(path, parts) == Ordering::Less);
        let mut leaves: Vec<usize> = self.paths[start..]
            .iter()
            .take_while(|(path, _)| {
                path.len() >= parts.len()
                    && compare_path(&path[..parts.len()], parts) == Ordering::Equal
            })
            .map(|(_, leaf)| *leaf)
            .collect();
        leaves.sort_unstable();
        leaves
    }

    /// The first leaf whose own field id is `id`.
    pub(super) fn leaf_for_field_id(&self, id: i32) -> Option<usize> {
        let i = self.leaf_ids.partition_point(|&(other, _)| other < id);
        self.leaf_ids
            .get(i)
            .filter(|&&(other, _)| other == id)
            .map(|&(_, leaf)| leaf)
    }

    /// The leaves under the nodes of field id `id`, in schema order.
    pub(super) fn leaves_for_field_id(&self, id: i32) -> Vec<usize> {
        let start = self.ids.partition_point(|(other, _)| *other < id);
        let mut leaves: Vec<usize> = self.ids[start..]
            .iter()
            .take_while(|(other, _)| *other == id)
            .flat_map(|(_, leaves)| leaves.clone())
            .collect();
        leaves.sort_unstable();
        leaves.dedup();
        leaves
    }
}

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
