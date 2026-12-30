//! Column references in the context of a particular scan.
//!
//! A selector can identify different columns as the requested schema changes.
//! For example, two fields in a file can share a field ID while only one
//! appears in the requested schema. [`FilterSchema::bind`] considers only
//! readable matches. The binding and the scan planner use the same result
//! to interpret literals and check conditions.
//!
//! The intended use also determines which matches count. A comparison needs
//! a primitive or virtual column. A null check can also target a group, so
//! that a missing struct remains distinguishable from a present struct whose
//! children are all null.

use std::fmt;
use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::SchemaType;
use par1_format::types::{LogicalType, PhysicalType, Repetition};
use par1_ir::geospatial::GeospatialType;
use par1_ir::schema::{IrType, ParquetField, ParquetFieldKind};
use par1_reader::{ColumnSelector, ColumnStep, ParquetFile, ValuePredicate, VirtualColumn};

/// The operation that determines which columns can match a selector.
///
/// When a struct and its primitive child share a field ID, a comparison
/// by that ID selects the child. A null check can refer to either field,
/// so [`FilterSchema::bind`] reports an ambiguous selector if both are
/// readable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColumnUse {
    /// A comparison or string match requires a non-repeated primitive
    /// column or a virtual column.
    Value,
    /// `IsNull` and `IsNotNull` also accept a struct, list, or map when
    /// the group itself represents a single value per row.
    NullCheck,
}

impl ColumnUse {
    /// Returns the [`ColumnUse`] required by `pred`.
    #[must_use]
    pub const fn for_predicate(pred: &ValuePredicate) -> Self {
        match pred {
            ValuePredicate::IsNull | ValuePredicate::IsNotNull => Self::NullCheck,
            _ => Self::Value,
        }
    }
}

/// The position of a field in the file's mapped output schema.
///
/// The root identifies a top-level field. Each child index selects a field
/// of the enclosing struct. Projecting a subset of fields can change both
/// the root index and the child indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FieldPath {
    pub(super) root: usize,
    pub(super) children: Vec<usize>,
}

/// The identity of a virtual column within a filter batch.
///
/// Repeated references share a slot. A registered row number retains its
/// configured offset and has a separate slot from the built-in row number,
/// which always starts at zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum VirtualKey {
    RowNumber,
    RowGroupIndex,
    Registered(usize),
}

/// The source of a bound column and the information needed to read it.
///
/// A primitive identifies its own leaf. A group needs one readable leaf
/// to recover the group's validity. A virtual column requires no file data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum BoundTarget {
    /// Non-repeated primitive leaf eligible for native `ScanFilter::Pred` pushdown.
    Primitive {
        path: FieldPath,
        data_type: IrType,
        leaf: usize,
    },
    /// Non-repeated group column (`Struct`, `List`, `Map`) whose validity is
    /// checked via `ScanFilter::Batch` by projecting a single readable `anchor_leaf`.
    Group {
        path: FieldPath,
        data_type: IrType,
        anchor_leaf: usize,
    },
    /// Built-in or registered `Int64` virtual column.
    Virtual {
        key: VirtualKey,
        selector: ColumnSelector,
    },
}

/// The column that a selector identifies for a particular [`ColumnUse`].
///
/// A binding uses [`Self::data_type`] to describe the column and
/// [`Self::value_type`] to convert a filter literal. For a dictionary of
/// strings, the first describes the dictionary and the second describes
/// the strings that the caller compares.
#[derive(Clone, PartialEq, Eq)]
pub struct BoundColumn(BoundTarget);

impl fmt::Debug for BoundColumn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoundColumn")
            .field("data_type", self.data_type())
            .field("is_virtual", &self.is_virtual())
            .field("is_group", &self.is_group())
            .finish()
    }
}

impl BoundColumn {
    /// Returns the effective output [`IrType`] of the bound column.
    ///
    /// Dictionary-encoded columns return [`IrType::Dict`]; call
    /// [`Self::value_type`] when coercing scalar literals against the
    /// underlying value type. Virtual columns always report [`IrType::Int64`].
    #[must_use]
    pub fn data_type(&self) -> &IrType {
        static INT64_TYPE: IrType = IrType::Int64;
        match &self.0 {
            BoundTarget::Virtual { .. } => &INT64_TYPE,
            BoundTarget::Primitive { data_type, .. } | BoundTarget::Group { data_type, .. } => {
                data_type
            }
        }
    }

    /// Returns the underlying value [`IrType`] after peeling any enclosing
    /// [`IrType::Dict`] wrappers.
    #[must_use]
    pub fn value_type(&self) -> &IrType {
        let mut ty = self.data_type();
        while let IrType::Dict { value, .. } = ty {
            ty = value;
        }
        ty
    }

    /// Returns `true` if this column is a built-in or registered virtual column.
    #[must_use]
    pub const fn is_virtual(&self) -> bool {
        matches!(self.0, BoundTarget::Virtual { .. })
    }

    /// Returns `true` if this column is a group column (`Struct`, `List`, or `Map`).
    #[must_use]
    pub const fn is_group(&self) -> bool {
        matches!(self.0, BoundTarget::Group { .. })
    }

    pub(super) const fn supports_pushdown(&self) -> bool {
        matches!(
            self.0,
            BoundTarget::Primitive { .. } | BoundTarget::Virtual { .. }
        )
    }

    pub(super) fn into_target(self) -> BoundTarget {
        self.0
    }
}

/// The file schema and virtual columns visible to a scan's filters.
///
/// A binding uses [`Self::bind`] while converting host values into typed
/// conditions. It then passes the complete expression to [`Self::lower`]
/// on the same schema. Both steps see the same field names, requested
/// columns, and virtual columns.
///
/// The schema borrows the file and the virtual column definitions. It can
/// serve multiple expressions for the same scan configuration.
#[derive(Debug, Clone, Copy)]
pub struct FilterSchema<'a> {
    file: &'a ParquetFile,
    virtual_columns: &'a [VirtualColumn],
}

impl<'a> FilterSchema<'a> {
    /// Creates a filter schema view over `file` and `virtual_columns`.
    #[must_use]
    pub const fn new(file: &'a ParquetFile, virtual_columns: &'a [VirtualColumn]) -> Self {
        Self {
            file,
            virtual_columns,
        }
    }

    /// Returns the underlying [`ParquetFile`].
    #[must_use]
    pub const fn file(&self) -> &'a ParquetFile {
        self.file
    }

    /// Returns the registered [`VirtualColumn`]s visible to filters.
    #[must_use]
    pub const fn virtual_columns(&self) -> &'a [VirtualColumn] {
        self.virtual_columns
    }

    /// Returns the [`IrType`] used to compile a predicate against physical
    /// `leaf`, attaching the file's Parquet `GEOMETRY` or `GEOGRAPHY` logical
    /// type when a `BYTE_ARRAY` leaf is projected as a plain binary type.
    ///
    /// Matches `par1-reader`'s native predicate binding precedence: the file's
    /// Parquet geospatial logical type takes precedence over the mapped IR
    /// type, falling back to `data_type` when the file carries no geospatial
    /// logical type.
    pub(super) fn compile_type_for_leaf(&self, leaf: usize, data_type: &IrType) -> IrType {
        let descr = self.file.parquet_schema().column(leaf);
        if descr.physical_type() == PhysicalType::BYTE_ARRAY {
            let parquet_geo = match descr.logical_type() {
                Some(LogicalType::Geometry(g)) => Some(GeospatialType::Geometry(g.clone())),
                Some(LogicalType::Geography(g)) => Some(GeospatialType::Geography(g.clone())),
                _ => None,
            };
            if let Some(geo) = parquet_geo
                && let Ok(enriched) = data_type.clone().with_geospatial(geo)
            {
                return enriched;
            }
        }
        data_type.clone()
    }

    /// Returns the [`IrType`] used to compile a predicate against `column`.
    pub(super) fn compile_type_for_column(&self, column: &BoundColumn) -> IrType {
        match &column.0 {
            BoundTarget::Virtual { .. } => IrType::Int64,
            BoundTarget::Group { data_type, .. } => data_type.clone(),
            BoundTarget::Primitive {
                data_type, leaf, ..
            } => self.compile_type_for_leaf(*leaf, data_type),
        }
    }

    /// Binds `selector` against this schema for the requested [`ColumnUse`].
    ///
    /// Resolution follows the same coordinate rules as `par1-reader`:
    /// - [`ColumnSelector::Name`] matches top-level output field names and
    ///   registered virtual columns, rejecting collisions between them.
    /// - [`ColumnSelector::Path`] and [`ColumnSelector::FieldId`] match
    ///   physical Parquet paths and field IDs while ignoring unread leaves,
    ///   distinguishing [`ColumnUse::Value`] (primitive leaves only) from
    ///   [`ColumnUse::NullCheck`] (primitive leaves and non-repeated groups).
    /// - [`ColumnSelector::Steps`] traverses output struct fields (matching
    ///   each step's `field_id` when set, otherwise its name).
    /// - [`ColumnSelector::Leaf`] binds an exact readable non-repeated Parquet
    ///   leaf index.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `selector` matches no readable column, is ambiguous, targets a
    /// repeated leaf, or targets a group column under [`ColumnUse::Value`].
    pub fn bind(&self, selector: &ColumnSelector, usage: ColumnUse) -> Result<BoundColumn> {
        let target = match selector {
            ColumnSelector::RowNumber => BoundTarget::Virtual {
                key: VirtualKey::RowNumber,
                selector: ColumnSelector::RowNumber,
            },
            ColumnSelector::RowGroupIndex => BoundTarget::Virtual {
                key: VirtualKey::RowGroupIndex,
                selector: ColumnSelector::RowGroupIndex,
            },
            ColumnSelector::Name(name) => self.bind_by_name(name, usage)?,
            ColumnSelector::Leaf(leaf) => self.bind_primitive_leaf(*leaf)?,
            ColumnSelector::Path(path) => self.bind_by_parquet_path(path, usage)?,
            ColumnSelector::FieldId(id) => self.bind_by_field_id(*id, usage)?,
            ColumnSelector::Steps(steps) => self.bind_by_steps(steps, usage)?,
            _ => {
                return Err(ParquetError::nyi_fmt(format_args!(
                    "ColumnSelector variant {selector:?}"
                )));
            }
        };
        Ok(BoundColumn(target))
    }

    fn bind_by_name(&self, name: &str, usage: ColumnUse) -> Result<BoundTarget> {
        let fields = self.file.leaf_mapping().fields();
        let phys_matches: Vec<usize> = fields
            .iter()
            .enumerate()
            .filter(|(_, f)| f.field().name() == name)
            .map(|(idx, _)| idx)
            .collect();
        let virt_matches: Vec<usize> = self
            .virtual_columns
            .iter()
            .enumerate()
            .filter(|(_, vc)| vc.field().name() == name)
            .map(|(idx, _)| idx)
            .collect();

        if !virt_matches.is_empty() {
            if !phys_matches.is_empty() {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Filter target column name {name:?} is ambiguous: matches both a physical and virtual column"
                )));
            }
            if virt_matches.len() > 1 {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Filter target virtual column name {name:?} is ambiguous"
                )));
            }
            let v_idx = virt_matches[0];
            if *self.virtual_columns[v_idx].field().data_type() != IrType::Int64 {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Virtual column {name:?} must have type Int64"
                )));
            }
            return Ok(BoundTarget::Virtual {
                key: VirtualKey::Registered(v_idx),
                selector: ColumnSelector::Name(name.to_owned()),
            });
        }

        match phys_matches.as_slice() {
            [root_index] => self.bind_physical_node(
                FieldPath {
                    root: *root_index,
                    children: Vec::new(),
                },
                &fields[*root_index],
                usage,
                format_args!("{name:?}"),
            ),
            [] => Err(ParquetError::invalid_input_fmt(format_args!(
                "The schema has no field named {name:?}"
            ))),
            _ => Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target column name {name:?} is ambiguous"
            ))),
        }
    }

    fn bind_primitive_leaf(&self, leaf: usize) -> Result<BoundTarget> {
        let mapping = self.file.leaf_mapping();
        let Some(root_index) = mapping.root_for_leaf(leaf) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target leaf {leaf} is not in the output schema"
            )));
        };
        let descriptor = self.file.parquet_schema().column(leaf);
        if descriptor.max_rep_level() > 0 {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Single-column filter cannot target repeated leaf '{}' (max_rep_level = {})",
                descriptor.path(),
                descriptor.max_rep_level()
            )));
        }
        let (children, node) = find_struct_leaf_in_root(&mapping.fields()[root_index], leaf)?;
        Ok(BoundTarget::Primitive {
            path: FieldPath {
                root: root_index,
                children,
            },
            data_type: node.field().data_type().clone(),
            leaf,
        })
    }

    fn bind_by_parquet_path(&self, path: &[String], usage: ColumnUse) -> Result<BoundTarget> {
        if path.is_empty() {
            return Err(ParquetError::invalid_input(
                "Filter target path cannot be empty",
            ));
        }
        if usage == ColumnUse::Value {
            let parts: Vec<&str> = path.iter().map(String::as_str).collect();
            let raw_leaves = self.file.leaf_mapping().leaves_for_path(&parts);
            return self.bind_value_leaves(
                raw_leaves,
                |leaf| self.file.parquet_schema().column(leaf).path().parts() == parts.as_slice(),
                format_args!("path {path:?}"),
            );
        }

        self.bind_null_check_in_parquet_tree(
            |_node, cur_path| {
                cur_path.len() == path.len()
                    && cur_path.iter().zip(path).all(|(a, b)| *a == b.as_str())
            },
            format_args!("path {path:?}"),
        )
    }

    fn bind_by_field_id(&self, field_id: i32, usage: ColumnUse) -> Result<BoundTarget> {
        if usage == ColumnUse::Value {
            let raw_leaves = self.file.leaf_mapping().leaves_for_field_id(field_id);
            return self.bind_value_leaves(
                raw_leaves,
                |leaf| {
                    self.file
                        .parquet_schema()
                        .column(leaf)
                        .primitive()
                        .field_id()
                        == Some(field_id)
                },
                format_args!("field_id {field_id}"),
            );
        }

        self.bind_null_check_in_parquet_tree(
            |node, _cur_path| node.field_id() == Some(field_id),
            format_args!("field_id {field_id}"),
        )
    }

    /// Uses `LeafMapping`'s indexed lookups for value predicates instead of
    /// scanning the full Parquet schema tree, matching `par1-reader` directly.
    fn bind_value_leaves(
        &self,
        raw_leaves: Vec<usize>,
        is_exact: impl Fn(usize) -> bool,
        label: fmt::Arguments<'_>,
    ) -> Result<BoundTarget> {
        let mapping = self.file.leaf_mapping();
        let candidates: Vec<usize> = raw_leaves
            .into_iter()
            .filter(|&leaf| mapping.field_for_leaf(leaf).is_some())
            .collect();
        let exact: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|&leaf| is_exact(leaf))
            .collect();
        match exact.as_slice() {
            [leaf] => self.bind_primitive_leaf(*leaf),
            [] if !candidates.is_empty() => Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target {label} names a group, not a leaf column"
            ))),
            [] => Err(ParquetError::invalid_input_fmt(format_args!(
                "The schema has no leaf column for {label}"
            ))),
            _ => Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target {label} is ambiguous ({} matching leaves)",
                exact.len()
            ))),
        }
    }

    fn bind_null_check_in_parquet_tree(
        &self,
        mut matches: impl FnMut(&SchemaType, &[&str]) -> bool,
        label: fmt::Arguments<'_>,
    ) -> Result<BoundTarget> {
        let mapping = self.file.leaf_mapping();
        let mut prim_matches = Vec::new();
        let mut group_matches = Vec::new();
        let mut next_leaf = 0usize;
        let mut path_buf = Vec::new();

        scan_parquet_tree(
            self.file.parquet_schema().root().fields(),
            0,
            false,
            &mut next_leaf,
            &mut path_buf,
            &mut |node, cur_path, depth, has_repeated_ancestor, leaf_range| {
                if !matches(node, cur_path) {
                    return;
                }
                match node {
                    SchemaType::Primitive(prim) => {
                        let leaf = leaf_range.start;
                        if mapping.field_for_leaf(leaf).is_some() {
                            // Legacy 1-level `REPEATED` primitives map to a
                            // `ParquetFieldKind::List` node in `par1-ir` and
                            // behave like group columns under `NullCheck`
                            // (matching `Name` and `Steps`).
                            if prim.repetition() == Repetition::REPEATED && !has_repeated_ancestor {
                                group_matches.push(ParquetGroupMatch {
                                    depth,
                                    read_leaves: vec![leaf],
                                    has_repeated_ancestor: false,
                                });
                            } else {
                                prim_matches.push(leaf);
                            }
                        }
                    }
                    SchemaType::Group(_) => {
                        let read_leaves: Vec<usize> = leaf_range
                            .clone()
                            .filter(|&l| mapping.field_for_leaf(l).is_some())
                            .collect();
                        if !read_leaves.is_empty() {
                            group_matches.push(ParquetGroupMatch {
                                depth,
                                read_leaves,
                                has_repeated_ancestor,
                            });
                        }
                    }
                }
            },
        );

        let total = prim_matches.len() + group_matches.len();
        match total {
            0 => Err(ParquetError::invalid_input_fmt(format_args!(
                "The schema has no column for {label}"
            ))),
            1 => {
                if let [leaf] = prim_matches.as_slice() {
                    self.bind_primitive_leaf(*leaf)
                } else {
                    let matched = &group_matches[0];
                    if matched.has_repeated_ancestor {
                        return Err(ParquetError::invalid_input_fmt(format_args!(
                            "Filter target {label} lies inside a repeated List/Map column"
                        )));
                    }
                    self.bind_group_at_depth(matched, label)
                }
            }
            _ => Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target {label} is ambiguous ({total} matching columns)"
            ))),
        }
    }

    fn bind_group_at_depth(
        &self,
        matched: &ParquetGroupMatch,
        label: fmt::Arguments<'_>,
    ) -> Result<BoundTarget> {
        let mapping = self.file.leaf_mapping();
        let anchor_leaf = matched.read_leaves[0];
        let Some(root_index) = mapping.root_for_leaf(anchor_leaf) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target {label} is not in the output schema"
            )));
        };
        let mut node = &mapping.fields()[root_index];

        let mut children = Vec::with_capacity(matched.depth);
        for _ in 0..matched.depth {
            let ParquetFieldKind::Struct {
                children: struct_children,
            } = node.kind()
            else {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Filter target {label} lies inside a non-struct List/Map column"
                )));
            };
            let Some((child_idx, child)) = struct_children
                .iter()
                .enumerate()
                .find(|(_, c)| c.contains_leaf(anchor_leaf))
            else {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Filter target {label} could not be resolved in output schema"
                )));
            };
            children.push(child_idx);
            node = child;
        }

        // Confirm the landed output node matches the Parquet group's readable
        // leaves exactly.
        let mut node_leaves = Vec::new();
        node.leaves(&mut node_leaves);
        if !node_leaves.is_sorted() {
            node_leaves.sort_unstable();
        }
        if matches!(node.kind(), ParquetFieldKind::Primitive { .. })
            || node_leaves != matched.read_leaves
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target {label} does not align with a group in the output schema"
            )));
        }

        self.bind_physical_node(
            FieldPath {
                root: root_index,
                children,
            },
            node,
            ColumnUse::NullCheck,
            label,
        )
    }

    fn bind_by_steps(&self, steps: &[ColumnStep], usage: ColumnUse) -> Result<BoundTarget> {
        let Some((first, rest)) = steps.split_first() else {
            return Err(ParquetError::invalid_input(
                "Filter target steps cannot be empty",
            ));
        };
        let matches_step = |field: &ParquetField, step: &ColumnStep| -> bool {
            match step.field_id {
                Some(fid) => field.field().field_id() == Some(fid),
                None => field.field().name() == step.name,
            }
        };

        let roots = self.file.leaf_mapping().fields();
        let mut current: Vec<(usize, Vec<usize>, &ParquetField)> = roots
            .iter()
            .enumerate()
            .filter(|(_, f)| matches_step(f, first))
            .map(|(root_idx, f)| (root_idx, Vec::new(), f))
            .collect();

        for step in rest {
            let mut next = Vec::new();
            for (root_idx, path, node) in current {
                if let ParquetFieldKind::Struct { children } = node.kind() {
                    for (child_idx, child) in children.iter().enumerate() {
                        if matches_step(child, step) {
                            let mut child_path = path.clone();
                            child_path.push(child_idx);
                            next.push((root_idx, child_path, child));
                        }
                    }
                }
            }
            current = next;
            if current.is_empty() {
                break;
            }
        }

        match current.as_slice() {
            [(root_idx, children, node)] => self.bind_physical_node(
                FieldPath {
                    root: *root_idx,
                    children: children.clone(),
                },
                node,
                usage,
                format_args!("steps {steps:?}"),
            ),
            [] => Err(ParquetError::invalid_input_fmt(format_args!(
                "The schema has no column at steps {steps:?}"
            ))),
            _ => Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target steps {steps:?} is ambiguous ({} matching columns)",
                current.len()
            ))),
        }
    }

    fn bind_physical_node(
        &self,
        path: FieldPath,
        node: &ParquetField,
        usage: ColumnUse,
        label: fmt::Arguments<'_>,
    ) -> Result<BoundTarget> {
        match node.kind() {
            ParquetFieldKind::Primitive { leaf } => {
                let descriptor = self.file.parquet_schema().column(*leaf);
                if descriptor.max_rep_level() > 0 {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Single-column filter cannot target repeated leaf '{}' (max_rep_level = {})",
                        descriptor.path(),
                        descriptor.max_rep_level()
                    )));
                }
                Ok(BoundTarget::Primitive {
                    path,
                    data_type: node.field().data_type().clone(),
                    leaf: *leaf,
                })
            }
            _ => {
                if usage != ColumnUse::NullCheck {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target {label} is a group column; only IsNull/IsNotNull are supported"
                    )));
                }
                let anchor_leaf = pick_group_anchor_leaf(node).ok_or_else(|| {
                    ParquetError::invalid_input_fmt(format_args!(
                        "Filter target {label} selects no readable Parquet leaf"
                    ))
                })?;
                Ok(BoundTarget::Group {
                    path,
                    data_type: node.field().data_type().clone(),
                    anchor_leaf,
                })
            }
        }
    }
}

/// A group candidate for a null check, located in the physical Parquet tree.
///
/// The depth and readable leaves identify the corresponding node in the
/// output schema even when the binding has renamed or reordered fields.
struct ParquetGroupMatch {
    depth: usize,
    read_leaves: Vec<usize>,
    has_repeated_ancestor: bool,
}

fn scan_parquet_tree<'a>(
    fields: &'a [SchemaType],
    depth: usize,
    has_repeated_ancestor: bool,
    next_leaf: &mut usize,
    path_buf: &mut Vec<&'a str>,
    visit: &mut impl FnMut(&SchemaType, &[&str], usize, bool, Range<usize>),
) {
    for node in fields {
        let start = *next_leaf;
        path_buf.push(node.name());
        match node {
            SchemaType::Primitive(_) => {
                *next_leaf += 1;
                visit(
                    node,
                    path_buf,
                    depth,
                    has_repeated_ancestor,
                    start..*next_leaf,
                );
            }
            SchemaType::Group(group) => {
                let child_repeated =
                    has_repeated_ancestor || group.repetition() == Some(Repetition::REPEATED);
                scan_parquet_tree(
                    group.fields(),
                    depth + 1,
                    child_repeated,
                    next_leaf,
                    path_buf,
                    visit,
                );
                visit(
                    node,
                    path_buf,
                    depth,
                    has_repeated_ancestor,
                    start..*next_leaf,
                );
            }
        }
        path_buf.pop();
    }
}

/// Picks a single readable Parquet leaf under `node` so `ScanFilter::Batch`
/// projects `node` (and its validity bitmap) with minimal I/O, preferring a
/// non-repeated primitive leaf inside structs before falling back to any leaf.
fn pick_group_anchor_leaf(node: &ParquetField) -> Option<usize> {
    if let ParquetFieldKind::Struct { children } = node.kind() {
        for child in children {
            if let ParquetFieldKind::Primitive { leaf } = child.kind() {
                return Some(*leaf);
            }
        }
        for child in children {
            if matches!(child.kind(), ParquetFieldKind::Struct { .. })
                && let Some(leaf) = pick_group_anchor_leaf(child)
            {
                return Some(leaf);
            }
        }
    }
    let mut leaves = Vec::new();
    node.leaves(&mut leaves);
    leaves.first().copied()
}

fn find_struct_leaf_in_root(
    root: &ParquetField,
    target_leaf: usize,
) -> Result<(Vec<usize>, &ParquetField)> {
    fn walk<'a>(
        node: &'a ParquetField,
        target_leaf: usize,
        path: &mut Vec<usize>,
    ) -> Option<&'a ParquetField> {
        match node.kind() {
            ParquetFieldKind::Primitive { leaf } => (*leaf == target_leaf).then_some(node),
            ParquetFieldKind::Struct { children } => {
                for (child_idx, child) in children.iter().enumerate() {
                    path.push(child_idx);
                    if let Some(found) = walk(child, target_leaf, path) {
                        return Some(found);
                    }
                    path.pop();
                }
                None
            }
            ParquetFieldKind::List { .. } | ParquetFieldKind::Map { .. } => None,
        }
    }

    let mut path = Vec::new();
    if let Some(found) = walk(root, target_leaf, &mut path) {
        return Ok((path, found));
    }
    Err(ParquetError::invalid_input_fmt(format_args!(
        "Leaf column {target_leaf} is not a non-repeated column in the output schema"
    )))
}
