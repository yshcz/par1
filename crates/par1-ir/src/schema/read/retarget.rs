//! Matches a requested output schema to the fields in a Parquet file.
//!
//! At the root and within each struct, [`FieldMatching`] determines how
//! the reader finds each requested field.
//!
//! - **Name** matches fields with the same name.
//! - **Field ID** matches fields by their Parquet ID, so a caller can read
//!   `user_name` as `display_name` if both fields have the same ID.
//! - **Position** matches the first requested field to the first field in
//!   the file, the second to the second, and so on.
//!
//! Each requested field must match exactly one file field, and no file field
//! can be used twice. The reader returns an error if the types or nesting
//! are incompatible or if the request makes a nullable field required.
//!
//! The output follows the requested field order, names, types, and metadata.
//! Schema hints and type overrides used for inference do not apply here.

use std::collections::HashMap;
use std::sync::Arc;

use crate::geospatial::crs::geospatial_ref_compatible;
use crate::schema::{IrField, IrType, PARQUET_FIELD_ID_META_KEY};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_format::schema::ColumnDescriptor;
use par1_format::types::EdgeInterpolationAlgorithm;

use super::column_descriptor;
use super::primitive::{accepts, default_type, is_unannotated_binary, lossy};
use super::{FieldMatching, ParquetField, ParquetFieldKind};

fn invalid(message: String) -> ParquetError {
    ParquetError::invalid_input(message)
}

/// The field id in `field`'s `PARQUET:field_id` metadata.
fn field_id(field: &IrField) -> Option<i32> {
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
                    insert(&mut map, node.field().name(), i);
                }
                Self::Name(map)
            }
            FieldMatching::FieldId => {
                let mut map = HashMap::with_capacity(nodes.len());
                for (i, node) in nodes.iter().enumerate() {
                    if let Some(id) = field_id(node.field()) {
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
    fn find(&self, requested: &IrField, position: usize, place: &str) -> Result<Option<usize>> {
        let several = |what: String| {
            invalid(format!(
                "Requested field '{}'{what} matches several fields of {place}",
                requested.name()
            ))
        };
        match self {
            Self::Name(map) => match map.get(requested.name()) {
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

fn match_struct_level<'a>(
    nodes: &'a [ParquetField],
    requested: &'a [IrField],
    matching: FieldMatching,
    path: &str,
) -> Result<Vec<(&'a ParquetField, &'a IrField, String)>> {
    let mut used = vec![false; nodes.len()];
    let place = if path.is_empty() {
        "the Parquet schema".to_string()
    } else {
        format!("Parquet group '{path}'")
    };
    let index = NodeIndex::new(nodes, matching);
    let mut matched = Vec::with_capacity(requested.len());
    for (position, req) in requested.iter().enumerate() {
        let found = index.find(req, position, &place)?;
        let Some((node, used)) = found.and_then(|i| nodes.get(i).zip(used.get_mut(i))) else {
            return Err(invalid(format!(
                "Requested field '{}' matches no field of {place} (by {})",
                req.name(),
                matching.describe()
            )));
        };
        if std::mem::replace(used, true) {
            return Err(invalid(format!(
                "Requested field '{}' matches field '{}' of {place}, matched already",
                req.name(),
                node.field().name()
            )));
        }
        let child_path = if path.is_empty() {
            node.field().name().to_owned()
        } else {
            format!("{path}.{}", node.field().name())
        };
        matched.push((node, req, child_path));
    }
    Ok(matched)
}

/// The nodes `requested` asks for, in its order, matched by `matching`
/// among `nodes`, the children of `path` (empty for the root).
pub(super) fn retarget_fields(
    nodes: &[ParquetField],
    requested: &[IrField],
    matching: FieldMatching,
    columns: &[Arc<ColumnDescriptor>],
    key_value_metadata: Option<&[KeyValue]>,
    path: &str,
) -> Result<Vec<ParquetField>> {
    enum Step<'a> {
        Enter(&'a ParquetField, &'a IrField, String),
        Struct(&'a ParquetField, &'a IrField, usize),
        List(&'a ParquetField, &'a IrField),
        Map(&'a ParquetField, &'a IrField),
    }
    let root_pairs = match_struct_level(nodes, requested, matching, path)?;
    let root_count = root_pairs.len();
    let mut stack: Vec<Step<'_>> = root_pairs
        .into_iter()
        .rev()
        .map(|(n, r, p)| Step::Enter(n, r, p))
        .collect();
    let mut out: Vec<ParquetField> = Vec::with_capacity(root_count);

    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(node, req, cur_path) => {
                if !req.is_nullable() && node.field().is_nullable() {
                    return Err(invalid(format!(
                        "Requested field '{}' is not nullable, but Parquet field '{cur_path}' is",
                        req.name()
                    )));
                }
                let mismatch = |what: &str| {
                    invalid(format!(
                        "Requested field '{}' of type {} cannot be read from Parquet {what} '{cur_path}'",
                        req.name(),
                        req.data_type()
                    ))
                };
                match (node.kind(), req.data_type()) {
                    (ParquetFieldKind::Primitive { leaf }, target) => {
                        let column = column_descriptor(columns, *leaf)?;
                        let primitive = column.primitive();
                        let default = default_type(primitive);
                        if !accepts(
                            &default,
                            primitive.physical_type(),
                            is_unannotated_binary(primitive),
                            target,
                        ) {
                            return Err(invalid(format!(
                                "Requested field '{}' of type {target} cannot be read from Parquet column \
                                 '{}' of physical type {}, logical type {:?}, converted type {:?}, which reads \
                                 as {default}",
                                req.name(),
                                column.path(),
                                primitive.physical_type(),
                                primitive.logical_type(),
                                primitive.converted_type(),
                            )));
                        }
                        if let Some(req_geo) = target.geospatial_ref() {
                            if let Some(pq_geo) = default.geospatial_ref() {
                                if !geospatial_ref_compatible(pq_geo, req_geo, key_value_metadata) {
                                    return Err(invalid(format!(
                                        "Requested field '{}' with geospatial type {req_geo} cannot be read \
                                         from Parquet column '{}' with geospatial logical type {pq_geo}",
                                        req.name(),
                                        column.path(),
                                    )));
                                }
                            } else if matches!(
                                req_geo.algorithm(),
                                Some(EdgeInterpolationAlgorithm::_Unknown(_))
                            ) {
                                return Err(invalid(format!(
                                    "Requested field '{}' specifies unknown geospatial edge interpolation \
                                     algorithm {req_geo}",
                                    req.name(),
                                )));
                            }
                        }
                        let leaf_lossy = lossy(&default, primitive.physical_type(), target);
                        out.push(
                            ParquetField::new(
                                req.clone(),
                                node.rep_level(),
                                node.def_level(),
                                node.nullable(),
                                node.kind().clone(),
                            )
                            .with_lossy(leaf_lossy),
                        );
                    }
                    (ParquetFieldKind::Struct { .. }, IrType::Struct(fields))
                        if fields.is_empty() =>
                    {
                        return Err(invalid(format!(
                            "Requested struct field '{}' selects no column of Parquet group '{cur_path}': a \
                             struct needs a leaf to read its length and nulls from",
                            req.name()
                        )));
                    }
                    (ParquetFieldKind::Struct { children }, IrType::Struct(fields)) => {
                        let pairs = match_struct_level(children, fields, matching, &cur_path)?;
                        stack.push(Step::Struct(node, req, pairs.len()));
                        for (cn, cr, cp) in pairs.into_iter().rev() {
                            stack.push(Step::Enter(cn, cr, cp));
                        }
                    }
                    (ParquetFieldKind::Struct { .. }, _) => return Err(mismatch("struct")),
                    (
                        ParquetFieldKind::List { element },
                        IrType::List(item)
                        | IrType::LargeList(item)
                        | IrType::ListView(item)
                        | IrType::LargeListView(item),
                    ) => {
                        stack.push(Step::List(node, req));
                        stack.push(Step::Enter(element, item, cur_path));
                    }
                    (ParquetFieldKind::List { element }, IrType::FixedSizeList(item, _)) => {
                        stack.push(Step::List(node, req));
                        stack.push(Step::Enter(element, item, cur_path));
                    }
                    (ParquetFieldKind::List { .. }, _) => return Err(mismatch("list")),
                    (ParquetFieldKind::Map { key, value }, IrType::Map(map)) => {
                        stack.push(Step::Map(node, req));
                        stack.push(Step::Enter(value, &map.value, cur_path.clone()));
                        stack.push(Step::Enter(key, &map.key, cur_path));
                    }
                    (ParquetFieldKind::Map { .. }, _) => return Err(mismatch("map")),
                }
            }
            Step::Struct(node, req, count) => {
                let start = out.len() - count;
                let children = out.split_off(start);
                out.push(ParquetField::new(
                    req.clone(),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::Struct { children },
                ));
            }
            Step::List(node, req) => {
                let element = Box::new(out.pop().expect("list element processed"));
                out.push(ParquetField::new(
                    req.clone(),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::List { element },
                ));
            }
            Step::Map(node, req) => {
                let value = Box::new(out.pop().expect("map value processed"));
                let key = Box::new(out.pop().expect("map key processed"));
                out.push(ParquetField::new(
                    req.clone(),
                    node.rep_level(),
                    node.def_level(),
                    node.nullable(),
                    ParquetFieldKind::Map { key, value },
                ));
            }
        }
    }
    Ok(out)
}
