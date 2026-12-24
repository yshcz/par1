//! Mapping between native read-schema fields and Parquet leaf columns.

use par1_format::errors::Result;
use par1_ir::schema::read::{Int96Timestamp, ReadSchemaOptions, SchemaMapping};
use par1_ir::schema::{self as ir, IrField};

use crate::settings::{Columns, SchemaOptions, resolve_columns};

/// Maps names, paths and Parquet `field_id`s to Parquet leaf column
/// indices, and leaves to their native fields, for one file.
///
/// The words mean what they mean everywhere in this crate
/// ([`Columns`], [`ColumnSelector`](crate::ColumnSelector)):
///
/// - a *name* is the name of a top-level field of the file schema
///   ([`ParquetFile::schema`](super::ParquetFile::schema)), which is the
///   Parquet name unless a requested schema
///   ([`ParquetFile::with_requested_schema`](super::ParquetFile::with_requested_schema))
///   renamed it. With [`FieldMatching::Position`](crate::FieldMatching::Position)
///   and a requested schema that calls column `c0` `a`, the name is `a`, and
///   `c0` names nothing;
/// - a *path* is a Parquet column path, one Parquet name per level, the
///   `list` and `element` levels of a list included;
/// - a *field id* is a Parquet `field_id`.
///
/// A leaf the schema does not read (one a requested schema left out)
/// has no name or field, but is still found by path and field id.
#[derive(Debug, Clone)]
pub struct LeafMapping {
    mapping: SchemaMapping,
    /// Top-level flat fields, sorted by name and then index.
    by_name: Vec<usize>,
}

impl LeafMapping {
    pub(crate) fn new(mapping: SchemaMapping) -> Self {
        let fields = mapping.fields();
        let mut by_name: Vec<usize> = fields
            .iter()
            .enumerate()
            .filter(|(_, field)| matches!(field.kind(), ir::ParquetFieldKind::Primitive { .. }))
            .map(|(root, _)| root)
            .collect();
        // Deterministic tie-break by root index preserves schema order.
        par1_ir::sort::sort_by(&mut by_name, |&a, &b| {
            (fields[a].field().name(), a) < (fields[b].field().name(), b)
        });
        Self { mapping, by_name }
    }

    /// The mapped native schema and assembly trees used by the planner.
    pub(crate) fn mapping(&self) -> &SchemaMapping {
        &self.mapping
    }

    /// The heap bytes of the name lookup.
    pub(crate) fn lookup_heap_size(&self) -> usize {
        size_of_val(self.by_name.as_slice())
    }

    /// The leaf of the top-level field `name`, if it is a flat (primitive)
    /// column; the first in schema order if a corrupt schema has several.
    /// `name` is the name in the read schema, even if renamed.
    pub fn leaf_for_name(&self, name: &str) -> Option<usize> {
        let fields = self.mapping.fields();
        let name_of = |root: usize| fields.get(root).map(|f| f.field().name());
        let at = self
            .by_name
            .partition_point(|&root| name_of(root).is_some_and(|n| n < name));
        let root = *self.by_name.get(at)?;
        if name_of(root) != Some(name) {
            return None;
        }
        match fields.get(root)?.kind() {
            ir::ParquetFieldKind::Primitive { leaf } => Some(*leaf),
            _ => None,
        }
    }

    /// The leaf at `path`, one name per level; the first in schema order if
    /// a corrupt schema has several.
    pub fn leaf_for_path(&self, path: &[&str]) -> Option<usize> {
        self.mapping.leaf_for_path(path)
    }

    /// All Parquet leaves at or beneath `path`, one name per level, sorted and
    /// without repeats.
    ///
    /// Includes Parquet leaves excluded from the read schema; filter with
    /// [`Self::field_for_leaf`] or [`Self::root_for_leaf`] to keep only read
    /// leaves. Passing an empty slice returns every Parquet leaf in the file.
    #[must_use]
    pub fn leaves_for_path(&self, path: &[&str]) -> Vec<usize> {
        self.mapping.leaves_for_path(path)
    }

    /// The leaf with Parquet `field_id`; the first in schema order if
    /// several have it.
    pub fn leaf_for_field_id(&self, field_id: i32) -> Option<usize> {
        self.mapping.leaf_for_field_id(field_id)
    }

    /// All Parquet leaves at or beneath fields carrying Parquet `field_id`,
    /// sorted and without repeats.
    ///
    /// Includes Parquet leaves excluded from the read schema; filter with
    /// [`Self::field_for_leaf`] or [`Self::root_for_leaf`] to keep only read
    /// leaves.
    #[must_use]
    pub fn leaves_for_field_id(&self, field_id: i32) -> Vec<usize> {
        self.mapping.leaves_for_field_id(field_id)
    }

    /// The native field leaf `leaf` is read as, if this mapping reads it.
    pub fn field_for_leaf(&self, leaf: usize) -> Option<&IrField> {
        self.mapping.field_for_leaf(leaf)
    }

    /// Index into [`Self::fields`] (and
    /// [`ParquetFile::schema`](super::ParquetFile::schema)`().fields()`) for
    /// the top-level column owning `leaf`, or `None` if `leaf` is unread or
    /// out of range.
    #[must_use]
    pub fn root_for_leaf(&self, leaf: usize) -> Option<usize> {
        self.mapping.root_for_leaf(leaf)
    }

    /// Mapped assembly trees for the top-level fields of
    /// [`ParquetFile::schema`](super::ParquetFile::schema).
    #[inline]
    #[must_use]
    pub fn fields(&self) -> &[ir::ParquetField] {
        self.mapping.fields()
    }

    /// The leaves `columns` selects, sorted and without repeats, for
    /// [`Columns::Leaves`]. Fails if it names a field, a path, a field id
    /// or a leaf that does not exist or that the schema does not read.
    ///
    /// The leaves are those the read decodes: selecting a leaf of a map
    /// also selects its whole key, and its whole value if no leaf of the
    /// value is selected.
    pub fn resolve_columns(&self, columns: &Columns) -> Result<Vec<usize>> {
        Ok(resolve_columns(self.mapping(), columns)?.leaves)
    }
}

pub(crate) fn ir_options(options: &SchemaOptions) -> ReadSchemaOptions {
    let int96 = (options.int96_time_unit_override().is_some()
        || options.int96_timezone().is_some())
    .then(|| Int96Timestamp {
        unit: options.int96_time_unit(),
        timezone: options.int96_timezone_arc().cloned(),
    });
    ReadSchemaOptions {
        force_view_types: options.force_view_types(),
        binary_as_string: options.binary_as_string(),
        int96,
    }
}
