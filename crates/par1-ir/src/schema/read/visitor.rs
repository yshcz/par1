//! Builds the default [`ParquetField`] tree for each top-level field in a
//! Parquet file.
//!
//! The reader uses these trees both to infer an output schema and to check
//! a schema requested by the caller.
//!
//! - **Leaf columns** get a column index and a [default IR type](default_type)
//!   based on their physical type and annotations.
//! - **Groups** become structs, lists, or maps according to their annotations
//!   and the layout of their children. Groups with no leaf columns are omitted.
//!
//! As it descends the tree, the visitor tracks the definition and repetition
//! levels the decoder needs to reconstruct nested values. For example, if
//! both `user` and `user.name` are optional, the definition level distinguishes
//! a missing user from a user whose name is null.

use std::sync::Arc;

use crate::schema::{ADJUSTED_TO_UTC_META_KEY, IrField, IrMap, IrType, PARQUET_FIELD_ID_META_KEY};
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{
    ColumnDescriptor, GroupType, PrimitiveType, SchemaDescriptor, SchemaType,
};
use par1_format::types::{ConvertedType, LogicalType, Repetition};

use super::primitive::{default_type, time_utc_flag};
use super::{MAX_NESTING_DEPTH, ParquetField, ParquetFieldKind};

fn general(message: String) -> ParquetError {
    ParquetError::general(message)
}

/// The definition and repetition levels at a node.
#[derive(Clone, Copy, Default)]
struct PathLevels {
    rep: i16,
    def: i16,
}

impl PathLevels {
    fn overflow(name: &str) -> ParquetError {
        general(format!("Schema levels exceed {} at '{name}'", i16::MAX))
    }

    /// The levels of an optional field below `self`.
    fn optional(self, name: &str) -> Result<Self> {
        Ok(Self {
            rep: self.rep,
            def: self
                .def
                .checked_add(1)
                .ok_or_else(|| Self::overflow(name))?,
        })
    }

    /// The levels of a repeated field below `self`.
    fn repeated(self, name: &str) -> Result<Self> {
        Ok(Self {
            rep: self
                .rep
                .checked_add(1)
                .ok_or_else(|| Self::overflow(name))?,
            def: self
                .def
                .checked_add(1)
                .ok_or_else(|| Self::overflow(name))?,
        })
    }
}

/// How a group is read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GroupKind {
    Struct,
    List,
    Map,
}

/// The kind of `group` from its annotations: `LIST` makes a list; `MAP`, or
/// `MAP_KEY_VALUE` outside a map, a map; anything else (no annotation, or
/// one of a primitive type) a struct. Errors when it says both.
fn group_kind(group: &GroupType) -> Result<GroupKind> {
    let list = group.converted_type() == Some(ConvertedType::LIST)
        || group.logical_type() == Some(&LogicalType::List);
    let map = matches!(
        group.converted_type(),
        Some(ConvertedType::MAP | ConvertedType::MAP_KEY_VALUE)
    ) || group.logical_type() == Some(&LogicalType::Map);
    match (list, map) {
        (true, true) => Err(general(format!(
            "Group '{}' is annotated as both a list and a map ({:?}, {:?})",
            group.name(),
            group.logical_type(),
            group.converted_type()
        ))),
        (true, false) => Ok(GroupKind::List),
        (false, true) => Ok(GroupKind::Map),
        (false, false) => Ok(GroupKind::Struct),
    }
}

/// A field named `name` with the metadata `PARQUET:field_id` when `id` is
/// set.
pub(super) fn new_field(name: &str, data_type: IrType, nullable: bool, id: Option<i32>) -> IrField {
    let mut field = IrField::new(name, data_type, nullable);
    if let Some(id) = id {
        field
            .metadata_mut()
            .insert(PARQUET_FIELD_ID_META_KEY.to_string(), id.to_string());
    }
    field
}

/// A list of `element`, at its levels.
fn list_of(name: &str, id: Option<i32>, element: ParquetField, nullable: bool) -> ParquetField {
    ParquetField::new(
        new_field(
            name,
            IrType::List(Box::new(element.field().clone())),
            nullable,
            id,
        ),
        element.rep_level(),
        element.def_level(),
        nullable,
        ParquetFieldKind::List {
            element: Box::new(element),
        },
    )
}

pub(super) struct Visitor<'a> {
    columns: &'a [Arc<ColumnDescriptor>],
    next_leaf: usize,
    depth: usize,
}

impl<'a> Visitor<'a> {
    /// The default trees of the fields of `schema`'s root. Fields without a
    /// leaf (empty groups) are left out.
    pub(super) fn visit_schema(schema: &'a SchemaDescriptor) -> Result<Vec<ParquetField>> {
        let mut visitor = Visitor {
            columns: schema.columns(),
            next_leaf: 0,
            depth: 0,
        };
        let fields = visitor.visit_fields(schema.root().fields(), PathLevels::default())?;
        if visitor.next_leaf != schema.num_columns() {
            return Err(general(format!(
                "The schema walk found {} leaves of {}",
                visitor.next_leaf,
                schema.num_columns()
            )));
        }
        Ok(fields)
    }

    fn visit_fields(
        &mut self,
        fields: &[SchemaType],
        levels: PathLevels,
    ) -> Result<Vec<ParquetField>> {
        let mut out = Vec::new();
        for field in fields {
            if let Some(field) = self.visit_field(field, levels)? {
                out.push(field);
            }
        }
        Ok(out)
    }

    /// A field of a struct (or of the root, or a map's key or value), below
    /// `parent`: its own repetition applies, and a repeated field is a
    /// non-nullable list of its non-nullable values.
    fn visit_field(
        &mut self,
        node: &SchemaType,
        parent: PathLevels,
    ) -> Result<Option<ParquetField>> {
        let name = node.name();
        match node.repetition() {
            None => Err(general(format!("Field '{name}' has no repetition"))),
            Some(Repetition::REQUIRED) => self.visit_node(node, parent, false, true),
            Some(Repetition::OPTIONAL) => self.visit_node(node, parent.optional(name)?, true, true),
            Some(Repetition::REPEATED) => {
                if let SchemaType::Group(group) = node {
                    let kind = group_kind(group)?;
                    if kind != GroupKind::Struct {
                        let kind = if kind == GroupKind::List {
                            "LIST"
                        } else {
                            "MAP"
                        };
                        return Err(general(format!(
                            "The {kind} group '{name}' is repeated outside a LIST group"
                        )));
                    }
                }
                // The field id belongs to the list, the one output field of the
                // node.
                let levels = parent.repeated(name)?;
                Ok(self
                    .visit_node(node, levels, false, false)?
                    .map(|element| list_of(name, node.field_id(), element, false)))
            }
        }
    }

    /// `node` as a value at `levels` (its own repetition counted already),
    /// `nullable` when it is optional.
    fn visit_node(
        &mut self,
        node: &SchemaType,
        levels: PathLevels,
        nullable: bool,
        with_id: bool,
    ) -> Result<Option<ParquetField>> {
        let id = node.field_id().filter(|_| with_id);
        match node {
            SchemaType::Primitive(primitive) => {
                self.visit_primitive(primitive, levels, nullable, id)
            }
            SchemaType::Group(group) => {
                self.depth += 1;
                if self.depth > MAX_NESTING_DEPTH {
                    return Err(general(format!(
                        "Schema is nested deeper than {MAX_NESTING_DEPTH} groups at '{}'",
                        group.name()
                    )));
                }
                let field = match group_kind(group)? {
                    GroupKind::Struct => self.visit_struct(group, levels, nullable, id),
                    GroupKind::List => self.visit_list(group, levels, nullable, id, false),
                    GroupKind::Map => self.visit_map(group, levels, nullable, id),
                };
                self.depth -= 1;
                field
            }
        }
    }

    fn visit_primitive(
        &mut self,
        primitive: &PrimitiveType,
        levels: PathLevels,
        nullable: bool,
        id: Option<i32>,
    ) -> Result<Option<ParquetField>> {
        let leaf = self.next_leaf;
        self.next_leaf += 1;
        // The tree and the descriptor must agree on the leaf order and the
        // levels, or the decoder would read the wrong column.
        let column = self
            .columns
            .get(leaf)
            .filter(|column| std::ptr::eq(column.primitive(), primitive))
            .ok_or_else(|| {
                general(format!(
                    "Leaf '{}' is not column {leaf} of the schema",
                    primitive.name()
                ))
            })?;
        if (column.max_rep_level(), column.max_def_level()) != (levels.rep, levels.def) {
            return Err(general(format!(
                "Leaf '{}' has levels ({}, {}) in the schema and ({}, {}) in its assembly tree",
                column.path(),
                column.max_rep_level(),
                column.max_def_level(),
                levels.rep,
                levels.def
            )));
        }
        let mut field = new_field(primitive.name(), default_type(primitive), nullable, id);
        if time_utc_flag(primitive) == Some(true) {
            field
                .metadata_mut()
                .insert(ADJUSTED_TO_UTC_META_KEY.to_string(), "true".to_string());
        }
        Ok(Some(ParquetField::new(
            field,
            levels.rep,
            levels.def,
            nullable,
            ParquetFieldKind::Primitive { leaf },
        )))
    }

    fn visit_struct(
        &mut self,
        group: &GroupType,
        levels: PathLevels,
        nullable: bool,
        id: Option<i32>,
    ) -> Result<Option<ParquetField>> {
        let children = self.visit_fields(group.fields(), levels)?;
        if children.is_empty() {
            return Ok(None);
        }
        let fields: Vec<IrField> = children.iter().map(|c| c.field().clone()).collect();
        Ok(Some(ParquetField::new(
            new_field(group.name(), IrType::Struct(fields.into()), nullable, id),
            levels.rep,
            levels.def,
            nullable,
            ParquetFieldKind::Struct { children },
        )))
    }

    /// A `LIST` group, by the rules of the specification
    /// (`LogicalTypes.md`, "Backward-compatibility rules"), with `levels` of
    /// the group itself; or a `MAP` group of keys only (`in_map`), whose
    /// key-value group is not a map of its own.
    fn visit_list(
        &mut self,
        group: &GroupType,
        levels: PathLevels,
        nullable: bool,
        id: Option<i32>,
        in_map: bool,
    ) -> Result<Option<ParquetField>> {
        let name = group.name();
        let [repeated] = group.fields() else {
            return Err(general(format!(
                "LIST group '{name}' has {} fields instead of one",
                group.fields().len()
            )));
        };
        if repeated.repetition() != Some(Repetition::REPEATED) {
            return Err(general(format!(
                "The field '{}' of LIST group '{name}' is not repeated",
                repeated.name()
            )));
        }
        let inner = levels.repeated(repeated.name())?;
        let element = match repeated {
            // 1: a repeated primitive is the element.
            SchemaType::Primitive(_) => self.visit_node(repeated, inner, false, true)?,
            SchemaType::Group(r) => match r.fields() {
                // 2: a repeated group of several fields is a struct element.
                [] | [_, _, ..] => self.visit_struct_element(r, inner)?,
                // 3: so is one of a single repeated field, as what its own
                // annotation makes it.
                [child] if child.repetition() == Some(Repetition::REPEATED) => {
                    if in_map && group_kind(r)? == GroupKind::Map {
                        self.visit_struct_element(r, inner)?
                    } else {
                        self.visit_node(repeated, inner, false, true)?
                    }
                }
                // 4: and one named `array` or `<list>_tuple`.
                [_] if group_kind(r)? != GroupKind::List
                    && (r.name() == "array" || r.name().strip_suffix("_tuple") == Some(name)) =>
                {
                    self.visit_struct_element(r, inner)?
                }
                // 5: otherwise its one field is the element.
                [child] => self.visit_field(child, inner)?,
            },
        };
        let Some(element) = element else {
            return Ok(None);
        };
        Ok(Some(ParquetField::new(
            new_field(
                name,
                IrType::List(Box::new(element.field().clone())),
                nullable,
                id,
            ),
            inner.rep,
            inner.def,
            nullable,
            ParquetFieldKind::List {
                element: Box::new(element),
            },
        )))
    }

    /// The repeated group of a list as its struct element.
    fn visit_struct_element(
        &mut self,
        group: &GroupType,
        levels: PathLevels,
    ) -> Result<Option<ParquetField>> {
        self.depth += 1;
        if self.depth > MAX_NESTING_DEPTH {
            return Err(general(format!(
                "Schema is nested deeper than {MAX_NESTING_DEPTH} groups at '{}'",
                group.name()
            )));
        }
        let field = self.visit_struct(group, levels, false, group.field_id());
        self.depth -= 1;
        field
    }

    /// A `MAP` (or lone `MAP_KEY_VALUE`) group with `levels` of the group
    /// itself. A key-value group of one field (keys without values) is a
    /// list of the keys; a repeated value is a list.
    fn visit_map(
        &mut self,
        group: &GroupType,
        levels: PathLevels,
        nullable: bool,
        id: Option<i32>,
    ) -> Result<Option<ParquetField>> {
        let name = group.name();
        let [key_value] = group.fields() else {
            return Err(general(format!(
                "MAP group '{name}' has {} fields instead of one",
                group.fields().len()
            )));
        };
        if key_value.repetition() != Some(Repetition::REPEATED) {
            return Err(general(format!(
                "The field '{}' of MAP group '{name}' is not repeated",
                key_value.name()
            )));
        }
        let SchemaType::Group(entries) = key_value else {
            return Err(general(format!(
                "The field '{}' of MAP group '{name}' is not a group",
                key_value.name()
            )));
        };
        let (key, value) = match entries.fields() {
            [_] => return self.visit_list(group, levels, nullable, id, true),
            [key, value] => (key, value),
            fields => {
                return Err(general(format!(
                    "The key-value group '{}' of MAP group '{name}' has {} fields instead of two",
                    entries.name(),
                    fields.len()
                )));
            }
        };
        if key.repetition() == Some(Repetition::REPEATED) {
            return Err(general(format!(
                "The key '{}' of MAP group '{name}' is repeated",
                key.name()
            )));
        }
        let inner = levels.repeated(entries.name())?;
        let key = self.visit_field(key, inner)?;
        let value = self.visit_field(value, inner)?;
        let (Some(key), Some(value)) = (key, value) else {
            return Ok(None);
        };
        // A map key cannot be null; the decoder rejects a null key of
        // an optional one.
        let key = if key.field().is_nullable() {
            let field = key.field();
            let required = IrField::new(field.name(), field.data_type().clone(), false)
                .with_metadata(field.metadata().clone());
            ParquetField::new(
                required,
                key.rep_level(),
                key.def_level(),
                key.nullable(),
                key.kind().clone(),
            )
        } else {
            key
        };
        let mut map = IrMap::new(
            entries.name(),
            key.field().clone(),
            value.field().clone(),
            false,
        );
        if let Some(entries_id) = entries.field_id() {
            map.entries_meta.insert(
                crate::schema::PARQUET_FIELD_ID_META_KEY.to_owned(),
                entries_id.to_string(),
            );
        }
        Ok(Some(ParquetField::new(
            new_field(name, IrType::Map(Box::new(map)), nullable, id),
            inner.rep,
            inner.def,
            nullable,
            ParquetFieldKind::Map {
                key: Box::new(key),
                value: Box::new(value),
            },
        )))
    }
}
