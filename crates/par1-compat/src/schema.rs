//! Schema trees and descriptors of `par1_format::schema` and
//! `parquet::schema::types`.
//!
//! A tree is rebuilt node by node through the other crate's builders, so
//! names, repetitions, physical types, lengths, logical and converted types,
//! precision, scale and field ids are kept, and the builders recompute what
//! they derive (sort orders, levels, paths). Both crates' builders check the
//! same rules, so a tree one crate built converts. Each conversion allocates
//! every node of the tree once: O(nodes).

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{
    ColumnDescriptor, ColumnPath, GroupType, PrimitiveType, SchemaDescriptor, SchemaType,
};
use parquet::schema::types as pq;

use crate::basic::{
    converted_type_from_parquet, converted_type_to_parquet, logical_type_from_parquet,
    logical_type_to_parquet, physical_type_from_parquet, physical_type_to_parquet,
    repetition_from_parquet, repetition_to_parquet,
};
use crate::errors::error_from_parquet;

fn opt_non_neg(v: i32) -> Option<i32> {
    (v >= 0).then_some(v)
}

/// Converts a primitive node to `parquet`'s.
pub fn primitive_type_to_parquet(p: &PrimitiveType) -> Result<pq::Type> {
    let logical = p.logical_type().map(logical_type_to_parquet);
    let converted = converted_type_to_parquet(p.converted_type())?;
    pq::Type::primitive_type_builder(p.name(), physical_type_to_parquet(p.physical_type()))
        .with_repetition(repetition_to_parquet(p.repetition()))
        .with_logical_type(logical)
        .with_converted_type(converted)
        .with_length(p.type_length().unwrap_or(-1))
        .with_precision(p.precision().unwrap_or(-1))
        .with_scale(p.scale().unwrap_or(-1))
        .with_id(p.field_id())
        .build()
        .map_err(error_from_parquet)
}

/// Converts a group node to `parquet`'s.
pub fn group_type_to_parquet(g: &GroupType) -> Result<pq::Type> {
    let logical = g.logical_type().map(logical_type_to_parquet);
    let converted = converted_type_to_parquet(g.converted_type())?;
    let fields = g
        .fields()
        .iter()
        .map(|f| schema_type_to_parquet(f).map(Arc::new))
        .collect::<Result<Vec<_>>>()?;
    let mut builder = pq::Type::group_type_builder(g.name())
        .with_logical_type(logical)
        .with_converted_type(converted)
        .with_fields(fields)
        .with_id(g.field_id());
    if let Some(repetition) = g.repetition() {
        builder = builder.with_repetition(repetition_to_parquet(repetition));
    }
    builder.build().map_err(error_from_parquet)
}

/// Converts a schema tree (a root or any node) to `parquet`'s.
///
/// Fails where `parquet`'s builders reject the node, which they do not for a
/// tree the native builders accepted, or for a [`ConvertedType::_Unknown`].
///
/// [`ConvertedType::_Unknown`]: par1_format::types::ConvertedType::_Unknown
pub fn schema_type_to_parquet(t: &SchemaType) -> Result<pq::Type> {
    match t {
        SchemaType::Primitive(p) => primitive_type_to_parquet(p),
        SchemaType::Group(g) => group_type_to_parquet(g),
    }
}

/// Converts a schema tree (a root or any node) from `parquet`'s.
///
/// Fails where the native builders reject the node, which they do not for a
/// tree `parquet`'s builders accepted.
pub fn schema_type_from_parquet(t: &pq::Type) -> Result<SchemaType> {
    let info = t.get_basic_info();
    let logical = info.logical_type_ref().map(logical_type_from_parquet);
    let converted = converted_type_from_parquet(info.converted_type());
    let id = info.has_id().then(|| info.id());
    let repetition = info
        .has_repetition()
        .then(|| repetition_from_parquet(info.repetition()));
    match t {
        pq::Type::PrimitiveType {
            physical_type,
            type_length,
            scale,
            precision,
            ..
        } => {
            let Some(repetition) = repetition else {
                return Err(ParquetError::general_fmt(format_args!(
                    "Primitive type '{}' has no repetition",
                    t.name()
                )));
            };
            Ok(
                PrimitiveType::builder(t.name(), physical_type_from_parquet(*physical_type))
                    .with_repetition(repetition)
                    .with_logical_type(logical)
                    .with_converted_type(converted)
                    .with_length(opt_non_neg(*type_length))
                    .with_precision(opt_non_neg(*precision))
                    .with_scale(opt_non_neg(*scale))
                    .with_id(id)
                    .build()?
                    .into(),
            )
        }
        pq::Type::GroupType { fields, .. } => {
            let fields = fields
                .iter()
                .map(|f| schema_type_from_parquet(f))
                .collect::<Result<Vec<_>>>()?;
            Ok(GroupType::builder(t.name())
                .with_repetition(repetition)
                .with_logical_type(logical)
                .with_converted_type(converted)
                .with_fields(fields)
                .with_id(id)
                .build()?
                .into())
        }
    }
}

/// Converts a schema descriptor to `parquet`'s: the tree, then `parquet`
/// derives the leaves, their levels and paths.
pub fn schema_descriptor_to_parquet(schema: &SchemaDescriptor) -> Result<pq::SchemaDescriptor> {
    let root = group_type_to_parquet(schema.root())?;
    Ok(pq::SchemaDescriptor::new(Arc::new(root)))
}

/// Converts a schema descriptor from `parquet`'s: the tree, then the native
/// descriptor derives the leaves, their levels and paths.
pub fn schema_descriptor_from_parquet(schema: &pq::SchemaDescriptor) -> Result<SchemaDescriptor> {
    let SchemaType::Group(root) = schema_type_from_parquet(schema.root_schema())? else {
        return Err(ParquetError::general("Root schema must be Group type"));
    };
    SchemaDescriptor::try_new(root)
}

/// Converts a column path to `parquet`'s.
pub fn column_path_to_parquet(path: &ColumnPath) -> pq::ColumnPath {
    pq::ColumnPath::new(path.parts().to_vec())
}

/// Converts a column path from `parquet`'s.
pub fn column_path_from_parquet(path: &pq::ColumnPath) -> ColumnPath {
    ColumnPath::new(path.parts().to_vec())
}

/// Converts the descriptor of a leaf column from `parquet`'s: its type node
/// (see [`schema_type_from_parquet`]), levels, path and
/// `repeated_ancestor_def_level`, so that it equals the leaf of the schema
/// converted with [`schema_descriptor_from_parquet`].
pub fn column_descriptor_from_parquet(column: &pq::ColumnDescriptor) -> Result<ColumnDescriptor> {
    let SchemaType::Primitive(primitive) = schema_type_from_parquet(column.self_type())? else {
        return Err(ParquetError::general_fmt(format_args!(
            "Column '{}' must be a primitive type",
            column.name()
        )));
    };
    Ok(ColumnDescriptor::new(
        primitive,
        column.max_def_level(),
        column.max_rep_level(),
        column_path_from_parquet(column.path()),
    )
    .with_repeated_ancestor_def_level(column.repeated_ancestor_def_level()))
}

/// Converts the descriptor of a leaf column to `parquet`'s: its type node
/// (see [`schema_type_to_parquet`]), levels and path.
/// `repeated_ancestor_def_level` is not carried: `parquet`'s descriptor gets
/// it only from a schema, and one made on its own has 0.
pub fn column_descriptor_to_parquet(column: &ColumnDescriptor) -> Result<pq::ColumnDescriptor> {
    Ok(pq::ColumnDescriptor::new(
        Arc::new(primitive_type_to_parquet(column.primitive())?),
        column.max_def_level(),
        column.max_rep_level(),
        column_path_to_parquet(column.path()),
    ))
}
