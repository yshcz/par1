//! Map Parquet fields to decoder targets and resolve projections.

mod lookup;
mod primitive;
mod retarget;
#[cfg(test)]
mod tests;
mod visitor;

use par1_ir::schema::TimeUnit;

use std::collections::BTreeMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::KeyValue;
use par1_format::schema::SchemaDescriptor;
use par1_ir::schema::{Field, FieldMatching, LeafLookup, ParquetField, ParquetFieldKind, Schema};

use retarget::Context;
use visitor::Visitor;

type SchemaRef = Arc<Schema>;
const MAX_NESTING_DEPTH: usize = 256;
const ARROW_SCHEMA_META_KEY: &str = "ARROW:schema";

fn record_leaves(node: &ParquetField, root: usize, info: &mut [Option<(Field, usize)>]) {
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

/// The output schema, its mapping trees, and Parquet leaf lookups.
#[derive(Debug, Clone)]
pub(crate) struct SchemaMapping {
    schema: SchemaRef,
    fields: Vec<ParquetField>,
    /// The field of each leaf of the Parquet schema in this mapping, and its
    /// top-level field.
    leaf_info: Vec<Option<(Field, usize)>>,
    lookup: Arc<LeafLookup>,
}

impl SchemaMapping {
    fn new(
        fields: Vec<ParquetField>,
        metadata: BTreeMap<String, String>,
        num_leaves: usize,
        lookup: Arc<LeafLookup>,
    ) -> Self {
        let schema = Arc::new(Schema::new_with_metadata(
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

    /// The output schema.
    #[inline]
    pub(crate) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// One tree per field of [`Self::schema`].
    #[inline]
    pub(crate) fn fields(&self) -> &[ParquetField] {
        &self.fields
    }

    /// The shared path and field-id lookups of the physical schema.
    pub(crate) fn lookup(&self) -> &Arc<LeafLookup> {
        &self.lookup
    }

    /// The physical leaf count, including unread leaves.
    pub(crate) fn num_parquet_leaves(&self) -> usize {
        self.leaf_info.len()
    }

    /// The leaf columns this mapping reads, in schema order.
    #[cfg_attr(not(test), expect(dead_code))] // Used by the native projection path once callers migrate.
    pub(crate) fn leaves(&self) -> Vec<usize> {
        let mut leaves = Vec::new();
        for field in &self.fields {
            field.leaves(&mut leaves);
        }
        leaves.sort_unstable();
        leaves
    }

    /// The leaf at the Parquet path `parts`, one name per level (a name may
    /// contain `.`): `["a", "list", "element"]` for the element of a list
    /// `a`. The first in schema order if a corrupt schema has several.
    pub(crate) fn leaf_for_path(&self, parts: &[&str]) -> Option<usize> {
        self.lookup.leaf_for_path(parts)
    }

    /// The leaves under the Parquet path `parts` (a leaf or a group), in
    /// schema order.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn leaves_for_path(&self, parts: &[&str]) -> Vec<usize> {
        self.lookup.leaves_for_path(parts)
    }

    /// The leaf whose Parquet field id is `id`; the first in schema order
    /// if several have it.
    pub(crate) fn leaf_for_field_id(&self, id: i32) -> Option<usize> {
        self.lookup.leaf_for_field_id(id)
    }

    /// The leaves under the Parquet fields (leaves or groups) of field id
    /// `id`, in schema order.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn leaves_for_field_id(&self, id: i32) -> Vec<usize> {
        self.lookup.leaves_for_field_id(id)
    }

    /// The output field leaf `leaf` is read as (for a list of integers, its
    /// element field); `None` when this mapping does not read it.
    pub(crate) fn field_for_leaf(&self, leaf: usize) -> Option<&Field> {
        self.leaf_info.get(leaf)?.as_ref().map(|(field, _)| field)
    }

    /// The index in [`Self::schema`] of the top-level field leaf `leaf`
    /// belongs to; `None` when this mapping does not read it.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn root_for_leaf(&self, leaf: usize) -> Option<usize> {
        self.leaf_info.get(leaf)?.as_ref().map(|(_, root)| *root)
    }

    /// The mapping of the leaves `leaves` only, with the groups above them
    /// and in schema order (the order of `leaves` and repeats do not
    /// matter). A map with a leaf in `leaves` keeps all of its key, and of
    /// its value the leaves in `leaves` (all of it when only leaves of the
    /// key are): the leaves of the key become part of the mapping's
    /// [`Self::leaves`]. A top-level field without a selected leaf is left
    /// out. The schema keeps its metadata.
    ///
    /// Fails on a leaf this mapping does not read.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn project_leaves(&self, leaves: &[usize]) -> Result<Self> {
        let mut selected = vec![false; self.leaf_info.len()];
        for &leaf in leaves {
            if self.leaf_info.get(leaf).is_none_or(Option::is_none) {
                return Err(ParquetError::InvalidInput(format!(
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

    /// The mapping of the top-level fields at the indices `roots` of
    /// [`Self::schema`], in schema order (the order of `roots` and repeats
    /// do not matter). Fails on an index out of range.
    #[cfg_attr(not(test), expect(dead_code))]
    pub(crate) fn project_roots(&self, roots: &[usize]) -> Result<Self> {
        let mut selected = vec![false; self.fields.len()];
        for &root in roots {
            let Some(slot) = selected.get_mut(root) else {
                return Err(ParquetError::InvalidInput(format!(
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

pub(crate) fn parquet_to_schema(
    schema: &SchemaDescriptor,
    key_value_metadata: Option<&[KeyValue]>,
    options: &SchemaOptions,
    hint: Option<&Schema>,
) -> Result<SchemaMapping> {
    let mut metadata: BTreeMap<String, String> = key_value_metadata
        .unwrap_or_default()
        .iter()
        .filter(|kv| kv.key != ARROW_SCHEMA_META_KEY)
        .filter_map(|kv| Some((kv.key.clone(), kv.value.clone()?)))
        .collect();
    if let Some(hint) = hint {
        for (key, value) in hint.metadata() {
            metadata.entry(key.clone()).or_insert_with(|| value.clone());
        }
    }
    let defaults = Visitor::visit_schema(schema)?;
    let context = Context {
        columns: schema.columns(),
        options,
    };
    let fields = retarget::apply_hints(&defaults, hint.map(Schema::fields), &context)?;
    Ok(SchemaMapping::new(
        fields,
        metadata,
        schema.num_columns(),
        Arc::new(LeafLookup::new(schema)),
    ))
}

pub(crate) fn parquet_to_requested(
    schema: &SchemaDescriptor,
    requested: &Schema,
    matching: FieldMatching,
) -> Result<SchemaMapping> {
    let defaults = Visitor::visit_schema(schema)?;
    let options = SchemaOptions::default();
    let context = Context {
        columns: schema.columns(),
        options: &options,
    };
    let fields = retarget::retarget_fields(&defaults, requested.fields(), matching, &context, "")?;
    Ok(SchemaMapping::new(
        fields,
        requested.metadata().clone(),
        schema.num_columns(),
        Arc::new(LeafLookup::new(schema)),
    ))
}

/// Native options that affect the mapped output schema.
pub(crate) struct SchemaOptions {
    pub(crate) force_view_types: bool,
    pub(crate) binary_as_string: bool,
    pub(crate) int96_time_unit: TimeUnit,
    pub(crate) int96_timezone: Option<Arc<str>>,
}

impl Default for SchemaOptions {
    fn default() -> Self {
        Self {
            force_view_types: false,
            binary_as_string: false,
            int96_time_unit: TimeUnit::Nanosecond,
            int96_timezone: None,
        }
    }
}
