//! Schema-aware column resolution for filter compilation and host-language
//! literal typing.

pub(crate) mod bound;
pub(crate) mod float;
pub(crate) mod projection;
pub(crate) mod scalar;
pub(crate) mod target;

pub(crate) use projection::{any_selected, project_struct_path};

use std::fmt;
use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::{SchemaDescriptor, SchemaType};
use par1_format::types::Repetition;
use par1_ir::pred::{ColumnSelector, ColumnStep, ValuePredicate};
use par1_ir::schema::read::SchemaMapping;
use par1_ir::schema::{IrType, ParquetField, ParquetFieldKind};

use crate::file::ParquetFile;
use crate::filter::predicate::{CompileContext, PhysicalTarget};
use crate::settings::{VirtualColumn, VirtualColumnKind};
use target::{find_struct_leaf, resolve_unique_virtual_name};

/// Operation class that determines which columns a selector may match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ColumnUse {
    /// Comparisons and pattern matches require a non-repeated primitive leaf
    /// or a virtual column.
    Value,
    /// `IsNull` and `IsNotNull` also accept non-repeated struct, list, or map
    /// groups so a missing group stays distinct from a present group whose
    /// children are null.
    NullCheck,
}

impl ColumnUse {
    pub(crate) const fn for_predicate(pred: &ValuePredicate) -> Self {
        match pred {
            ValuePredicate::IsNull | ValuePredicate::IsNotNull => Self::NullCheck,
            _ => Self::Value,
        }
    }
}

/// Position of a field in the file's mapped output schema.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct FieldPath {
    pub(crate) root: usize,
    pub(crate) children: Vec<usize>,
}

/// Identity of a virtual column within a filter batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VirtualKey {
    RowNumber,
    RowGroupIndex,
    Registered(usize),
}

/// Resolved target of one leaf predicate inside a
/// [`ScanFilter::Expr`](crate::filter::ScanFilter::Expr).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BoundTarget {
    /// Non-repeated primitive leaf eligible for native `CompiledFilter::Predicate` pushdown.
    Primitive {
        path: FieldPath,
        target: PhysicalTarget,
    },
    /// Non-repeated group column (`Struct`, `List`, `Map`) checked via
    /// `CompiledFilter::Expr` by projecting one readable `anchor_leaf`.
    Group {
        path: FieldPath,
        data_type: IrType,
        anchor_leaf: usize,
    },
    /// Built-in or registered `Int64` virtual column.
    Virtual {
        key: VirtualKey,
        kind: VirtualColumnKind,
        selector: ColumnSelector,
    },
}

impl BoundTarget {
    pub(super) fn into_value_type(self) -> IrType {
        match self {
            Self::Virtual { .. } => IrType::Int64,
            Self::Primitive { target, .. } => peel_dict_owned(target.data_type),
            Self::Group { data_type, .. } => peel_dict_owned(data_type),
        }
    }
}

fn peel_dict_owned(mut ty: IrType) -> IrType {
    while let IrType::Dict { ref value, .. } = ty {
        ty = value.as_ref().clone();
    }
    ty
}

impl ParquetFile {
    /// Resolves the effective value [`IrType`] for a value-comparing filter
    /// targeting `selector`.
    ///
    /// Dictionary wrappers are peeled to their element value type, and built-in
    /// or registered virtual columns resolve to [`IrType::Int64`]. Host-language
    /// bindings use this lookup so scalar literal parsing follows the exact same
    /// column resolution rules as scan filter planning.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `selector` does not match a single readable non-repeated primitive
    /// leaf or virtual column.
    pub fn filter_value_type(
        &self,
        selector: &ColumnSelector,
        virtual_columns: &[VirtualColumn],
    ) -> Result<IrType> {
        FilterBinder::from_file(self, virtual_columns).value_type(selector)
    }
}

/// Binds [`ColumnSelector`]s against a file's Parquet schema, mapped output
/// schema, and registered virtual columns.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FilterBinder<'a> {
    parquet_schema: &'a SchemaDescriptor,
    mapping: &'a SchemaMapping,
    virtual_columns: &'a [VirtualColumn],
}

impl<'a> FilterBinder<'a> {
    pub(crate) const fn from_ctl(ctl: &CompileContext<'a>) -> Self {
        Self {
            parquet_schema: ctl.parquet_schema,
            mapping: ctl.mapping,
            virtual_columns: ctl.virtual_columns,
        }
    }

    pub(crate) fn from_file(file: &'a ParquetFile, virtual_columns: &'a [VirtualColumn]) -> Self {
        Self {
            parquet_schema: file.parquet_schema(),
            mapping: file.leaf_mapping().mapping(),
            virtual_columns,
        }
    }

    pub(crate) const fn parquet_schema(&self) -> &'a SchemaDescriptor {
        self.parquet_schema
    }

    pub(crate) fn fields(&self) -> &'a [ParquetField] {
        self.mapping.fields()
    }

    /// Resolves the effective value [`IrType`] for a value-comparing predicate
    /// targeting `selector`.
    pub(crate) fn value_type(&self, selector: &ColumnSelector) -> Result<IrType> {
        Ok(self.bind(selector, ColumnUse::Value)?.into_value_type())
    }

    pub(crate) fn bind(&self, selector: &ColumnSelector, usage: ColumnUse) -> Result<BoundTarget> {
        match selector {
            ColumnSelector::RowNumber => Ok(BoundTarget::Virtual {
                key: VirtualKey::RowNumber,
                kind: VirtualColumnKind::RowNumber { offset: 0 },
                selector: ColumnSelector::RowNumber,
            }),
            ColumnSelector::RowGroupIndex => Ok(BoundTarget::Virtual {
                key: VirtualKey::RowGroupIndex,
                kind: VirtualColumnKind::RowGroupIndex,
                selector: ColumnSelector::RowGroupIndex,
            }),
            ColumnSelector::Name(name) => self.bind_by_name(name, usage),
            ColumnSelector::Leaf(leaf) => self.bind_primitive_leaf(*leaf),
            ColumnSelector::Path(path) => self.bind_by_parquet_path(path, usage),
            ColumnSelector::FieldId(id) => self.bind_by_field_id(*id, usage),
            ColumnSelector::Steps(steps) => self.bind_by_steps(steps, usage),
            _ => Err(ParquetError::nyi_fmt(format_args!(
                "ColumnSelector variant {selector:?}"
            ))),
        }
    }

    fn bind_by_name(&self, name: &str, usage: ColumnUse) -> Result<BoundTarget> {
        let fields = self.mapping.fields();
        let mut total_count = 0usize;
        let mut first_total: Option<usize> = None;
        let mut prim_count = 0usize;
        let mut first_prim: Option<usize> = None;
        let mut has_group = false;

        for (idx, field) in fields.iter().enumerate() {
            if field.field().name() != name {
                continue;
            }
            if first_total.is_none() {
                first_total = Some(idx);
            }
            total_count += 1;
            match field.kind() {
                ParquetFieldKind::Primitive { .. } => {
                    if first_prim.is_none() {
                        first_prim = Some(idx);
                    }
                    prim_count += 1;
                }
                _ => has_group = true,
            }
        }

        if let Some(v_idx) =
            resolve_unique_virtual_name(self.virtual_columns, name, total_count > 0)?
        {
            return Ok(BoundTarget::Virtual {
                key: VirtualKey::Registered(v_idx),
                kind: self.virtual_columns[v_idx].kind(),
                selector: ColumnSelector::Name(name.to_owned()),
            });
        }

        if usage == ColumnUse::Value {
            return match (prim_count, first_prim) {
                (1, Some(root_index)) => self.bind_physical_node(
                    FieldPath {
                        root: root_index,
                        children: Vec::new(),
                    },
                    &fields[root_index],
                    usage,
                    format_args!("{name:?}"),
                ),
                (0, _) if has_group => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Filter target {name:?} is a group column; only IsNull/IsNotNull are supported"
                ))),
                (0, _) => Err(ParquetError::invalid_input_fmt(format_args!(
                    "The schema has no field named {name:?}"
                ))),
                _ => Err(ParquetError::invalid_input_fmt(format_args!(
                    "Filter target column name {name:?} is ambiguous ({prim_count} matching columns)"
                ))),
            };
        }

        match (total_count, first_total) {
            (1, Some(root_index)) => self.bind_physical_node(
                FieldPath {
                    root: root_index,
                    children: Vec::new(),
                },
                &fields[root_index],
                usage,
                format_args!("{name:?}"),
            ),
            (0, _) => Err(ParquetError::invalid_input_fmt(format_args!(
                "The schema has no field named {name:?}"
            ))),
            _ => Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target column name {name:?} is ambiguous ({total_count} matching columns)"
            ))),
        }
    }

    fn bind_primitive_leaf(&self, leaf: usize) -> Result<BoundTarget> {
        let Some(root_index) = self.mapping.root_for_leaf(leaf) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target leaf {leaf} is not in the output schema (of {} Parquet leaves)",
                self.mapping.num_parquet_leaves()
            )));
        };
        let descriptor = self.parquet_schema.column(leaf);
        if descriptor.max_rep_level() > 0 {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Single-column filter cannot target repeated leaf '{}' (max_rep_level = {}); \
                 use ScanFilter::Batch over the assembled List/Map column instead",
                descriptor.path(),
                descriptor.max_rep_level()
            )));
        }
        let mut children = Vec::new();
        let node = find_struct_leaf(&self.mapping.fields()[root_index], leaf, &mut children)
            .ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!(
                    "Single-column filter cannot target leaf '{}' inside a List/Map; \
                     use ScanFilter::Batch over the assembled column instead",
                    descriptor.path()
                ))
            })?;
        Ok(BoundTarget::Primitive {
            path: FieldPath {
                root: root_index,
                children,
            },
            target: PhysicalTarget {
                leaf,
                data_type: node.field().data_type().clone(),
                lossy: node.lossy(),
            },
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
            let raw_leaves = self.mapping.leaves_for_path(&parts);
            return self.bind_value_leaves(
                raw_leaves,
                |leaf| self.parquet_schema.column(leaf).path().parts() == parts.as_slice(),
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
            let raw_leaves = self.mapping.leaves_for_field_id(field_id);
            return self.bind_value_leaves(
                raw_leaves,
                |leaf| self.parquet_schema.column(leaf).primitive().field_id() == Some(field_id),
                format_args!("field_id {field_id}"),
            );
        }

        self.bind_null_check_in_parquet_tree(
            |node, _cur_path| node.field_id() == Some(field_id),
            format_args!("field_id {field_id}"),
        )
    }

    fn bind_value_leaves(
        &self,
        raw_leaves: Vec<usize>,
        is_exact: impl Fn(usize) -> bool,
        label: fmt::Arguments<'_>,
    ) -> Result<BoundTarget> {
        let candidates: Vec<usize> = raw_leaves
            .into_iter()
            .filter(|&leaf| self.mapping.field_for_leaf(leaf).is_some())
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
        let mut prim_matches = Vec::new();
        let mut group_matches = Vec::new();
        let mut next_leaf = 0usize;
        let mut path_buf = Vec::new();

        scan_parquet_tree(
            self.parquet_schema.root().fields(),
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
                        if self.mapping.field_for_leaf(leaf).is_some() {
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
                            .filter(|&l| self.mapping.field_for_leaf(l).is_some())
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
        let anchor_leaf = matched.read_leaves[0];
        let Some(root_index) = self.mapping.root_for_leaf(anchor_leaf) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target {label} is not in the output schema"
            )));
        };
        let mut node = &self.mapping.fields()[root_index];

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

        let roots = self.mapping.fields();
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
                let descriptor = self.parquet_schema.column(*leaf);
                if descriptor.max_rep_level() > 0 {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Single-column filter cannot target repeated leaf '{}' (max_rep_level = {}); \
                         use ScanFilter::Batch over the assembled List/Map column instead",
                        descriptor.path(),
                        descriptor.max_rep_level()
                    )));
                }
                Ok(BoundTarget::Primitive {
                    path,
                    target: PhysicalTarget {
                        leaf: *leaf,
                        data_type: node.field().data_type().clone(),
                        lossy: node.lossy(),
                    },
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

fn find_non_repeated_struct_leaf(node: &ParquetField) -> Option<usize> {
    let ParquetFieldKind::Struct { children } = node.kind() else {
        return None;
    };
    for child in children {
        if let ParquetFieldKind::Primitive { leaf } = child.kind() {
            return Some(*leaf);
        }
    }
    for child in children {
        if matches!(child.kind(), ParquetFieldKind::Struct { .. })
            && let Some(leaf) = find_non_repeated_struct_leaf(child)
        {
            return Some(leaf);
        }
    }
    None
}

fn pick_group_anchor_leaf(node: &ParquetField) -> Option<usize> {
    if let Some(leaf) = find_non_repeated_struct_leaf(node) {
        return Some(leaf);
    }
    let mut leaves = Vec::new();
    node.leaves(&mut leaves);
    leaves.first().copied()
}
