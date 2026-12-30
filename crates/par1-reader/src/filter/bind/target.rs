//! Resolves filter inputs to file columns or computed positions.
//!
//! A named virtual column keeps its configured offset. The built-in
//! row number selector always starts at zero. If a name identifies both
//! a stored and a virtual column, the caller must disambiguate the input.
//!
//! A batch filter receives file fields in schema order, followed by the
//! distinct virtual columns in the order the filter requested them.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{ConvertedType, LogicalType, PhysicalType, SortOrder};
use par1_ir::schema::read::SchemaMapping;
use par1_ir::schema::{IrField, IrSchema, IrType, ParquetField, ParquetFieldKind};

use super::scalar::bind_predicate;
use crate::filter::predicate::{
    BytesPredicate, Comparison, CompileContext, PhysicalPredicate, PhysicalPredicateKind,
    PhysicalTarget, PruningCapabilities, ResolvedBatchColumns, TypedPredicate, VirtualPredicate,
    VirtualPredicateKind,
};
use crate::filter::{ColumnSelector, ValuePredicate};
use crate::settings::{
    Columns, PredicateSemantics, ResolvedColumns, VirtualColumn, VirtualColumnKind, match_steps,
    read_leaves, resolve_columns,
};

/// Resolved target of a single-column filter: either a physical Parquet leaf
/// column or a synthesized virtual column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FilterTarget {
    /// Physical non-repeated leaf column (`max_rep_level == 0`).
    Physical(PhysicalTarget),
    /// Synthesized virtual column (`Int64`, always non-null).
    Virtual(VirtualColumnKind),
}

/// Deduplication key for virtual columns selected in a
/// [`ScanFilter::Batch`](crate::filter::ScanFilter::Batch).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BatchVirtualKey {
    /// Registered `ScanOptions::with_virtual_columns` entry by registration index.
    Registered(usize),
    /// Explicit [`ColumnSelector::RowNumber`] (always offset `0`).
    ExplicitRowNumber,
    /// Explicit [`ColumnSelector::RowGroupIndex`].
    ExplicitRowGroupIndex,
}

/// Resolves `target` against `ctl` to either a physical leaf or a virtual
/// column, rejecting missing/ambiguous targets and repeated leaves
/// (`max_rep_level > 0`) with
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
pub(crate) fn resolve_filter_target(
    ctl: &CompileContext<'_>,
    target: &ColumnSelector,
) -> Result<FilterTarget> {
    match target {
        ColumnSelector::RowNumber => {
            return Ok(FilterTarget::Virtual(VirtualColumnKind::RowNumber {
                offset: 0,
            }));
        }
        ColumnSelector::RowGroupIndex => {
            return Ok(FilterTarget::Virtual(VirtualColumnKind::RowGroupIndex));
        }
        _ => {}
    }

    let mapping = ctl.mapping;
    let leaf = match target {
        ColumnSelector::Leaf(idx) => {
            if mapping.field_for_leaf(*idx).is_none() {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Filter target leaf {idx} is not in the output schema (of {} Parquet leaves)",
                    mapping.num_parquet_leaves()
                )));
            }
            *idx
        }
        ColumnSelector::Name(name) => {
            let mut flat_matches = Vec::new();
            let mut nested_match = false;
            for field in mapping.fields() {
                if field.field().name() == name {
                    match field.kind() {
                        ParquetFieldKind::Primitive { leaf } => flat_matches.push(*leaf),
                        _ => nested_match = true,
                    }
                }
            }
            let phys_matched = !flat_matches.is_empty() || nested_match;
            if let Some(v_idx) =
                resolve_unique_virtual_name(ctl.virtual_columns, name, phys_matched)?
            {
                return Ok(FilterTarget::Virtual(ctl.virtual_columns[v_idx].kind()));
            }
            match flat_matches.as_slice() {
                [leaf] => *leaf,
                [] if nested_match => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target column {name:?} is a nested column; use ColumnSelector::Path \
                         for struct leaves or ScanFilter::Batch for List/Map columns"
                    )));
                }
                [] => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "The schema has no flat column named {name:?}"
                    )));
                }
                _ => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target column name {name:?} is ambiguous ({} matching columns)",
                        flat_matches.len()
                    )));
                }
            }
        }
        ColumnSelector::Path(path) => {
            let parts: Vec<&str> = path.iter().map(String::as_str).collect();
            let candidates: Vec<usize> = mapping
                .leaves_for_path(&parts)
                .into_iter()
                .filter(|&leaf| mapping.root_for_leaf(leaf).is_some())
                .collect();
            let exact: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&leaf| ctl.parquet_schema.column(leaf).path().parts() == parts.as_slice())
                .collect();
            match exact.as_slice() {
                [leaf] => *leaf,
                [] if !candidates.is_empty() => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target path {path:?} names a group, not a leaf column"
                    )));
                }
                [] => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "The schema has no leaf column at path {path:?}"
                    )));
                }
                _ => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target path {path:?} is ambiguous ({} matching leaves)",
                        exact.len()
                    )));
                }
            }
        }
        ColumnSelector::FieldId(id) => {
            let candidates: Vec<usize> = mapping
                .leaves_for_field_id(*id)
                .into_iter()
                .filter(|&leaf| mapping.root_for_leaf(leaf).is_some())
                .collect();
            let exact: Vec<usize> = candidates
                .iter()
                .copied()
                .filter(|&leaf| ctl.parquet_schema.column(leaf).primitive().field_id() == Some(*id))
                .collect();
            match exact.as_slice() {
                [leaf] => *leaf,
                [] if !candidates.is_empty() => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target field_id {id} names a group, not a leaf column"
                    )));
                }
                [] => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "The schema has no leaf column with field_id {id}"
                    )));
                }
                _ => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target field_id {id} is ambiguous ({} matching leaves)",
                        exact.len()
                    )));
                }
            }
        }
        ColumnSelector::Steps(steps) => {
            if steps.is_empty() {
                return Err(ParquetError::invalid_input(
                    "Filter target steps cannot be empty",
                ));
            }
            let matched = match_steps(mapping.fields(), steps);
            let mut leaves = Vec::new();
            let mut group_matches = 0usize;
            for node in matched {
                match node.kind() {
                    ParquetFieldKind::Primitive { leaf }
                        if mapping.root_for_leaf(*leaf).is_some() =>
                    {
                        leaves.push(*leaf);
                    }
                    ParquetFieldKind::Primitive { .. } => {}
                    _ => group_matches += 1,
                }
            }
            match (leaves.as_slice(), group_matches) {
                ([leaf], 0) => *leaf,
                ([], g) if g > 0 => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target steps {steps:?} names a group, not a leaf column"
                    )));
                }
                ([], 0) => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "The schema has no leaf column at steps {steps:?}"
                    )));
                }
                (ls, g) => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target steps {steps:?} is ambiguous ({} matching nodes: {} leaf, {g} group)",
                        ls.len() + g,
                        ls.len()
                    )));
                }
            }
        }
        ColumnSelector::RowNumber | ColumnSelector::RowGroupIndex => unreachable!(),
        _ => return crate::nyi(format_args!("ColumnSelector variant {target:?}")),
    };

    let descriptor = ctl.parquet_schema.column(leaf);
    if descriptor.max_rep_level() > 0 {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Single-column filter cannot target repeated leaf '{}' (max_rep_level = {}); \
             use ScanFilter::Batch over the assembled List/Map column instead",
            descriptor.path(),
            descriptor.max_rep_level()
        )));
    }

    let root_index = mapping.root_for_leaf(leaf).ok_or_else(|| {
        ParquetError::invalid_input_fmt(format_args!(
            "Leaf column {leaf} is not in the output schema"
        ))
    })?;
    let root_field = &mapping.fields()[root_index];
    let leaf_field = find_struct_leaf(root_field, leaf, &mut Vec::new()).ok_or_else(|| {
        ParquetError::invalid_input_fmt(format_args!(
            "Single-column filter cannot target leaf '{}' inside a List/Map; \
             use ScanFilter::Batch over the assembled column instead",
            descriptor.path()
        ))
    })?;

    Ok(FilterTarget::Physical(PhysicalTarget {
        leaf,
        data_type: leaf_field.data_type().clone(),
        lossy: leaf_field.lossy(),
    }))
}

/// Test-only helper resolving a physical single-column target directly.
#[cfg(test)]
pub(crate) fn resolve_target(
    ctl: &CompileContext<'_>,
    target: &ColumnSelector,
) -> Result<PhysicalTarget> {
    match resolve_filter_target(ctl, target)? {
        FilterTarget::Physical(resolved) => Ok(resolved),
        FilterTarget::Virtual(kind) => Err(ParquetError::invalid_input_fmt(format_args!(
            "Expected physical filter target, resolved virtual column {kind:?}"
        ))),
    }
}

/// Compiles `pred` against a non-null `Int64` virtual column `target`.
///
/// Virtual columns never produce NULL values, so `IsNull` folds to
/// [`VirtualPredicateKind::AlwaysFalse`], `IsNotNull` folds to
/// [`VirtualPredicateKind::AlwaysTrue`], and `null_allowed` has no effect on
/// surviving rows.
pub(crate) fn compile_virtual_pred(
    target: VirtualColumnKind,
    pred: &ValuePredicate,
) -> Result<VirtualPredicate> {
    let kind = match bind_predicate(
        &IrType::Int64,
        None,
        None,
        pred,
        false,
        PredicateSemantics::new(),
    )? {
        PhysicalPredicateKind::AlwaysTrue | PhysicalPredicateKind::IsNotNull => {
            VirtualPredicateKind::AlwaysTrue
        }
        PhysicalPredicateKind::AlwaysFalse | PhysicalPredicateKind::IsNull => {
            VirtualPredicateKind::AlwaysFalse
        }
        PhysicalPredicateKind::Value {
            pred: TypedPredicate::Int64(ord),
            ..
        } => VirtualPredicateKind::Ord(ord),
        PhysicalPredicateKind::Value { .. } => {
            unreachable!(
                "bind_predicate(&IrType::Int64, ...) always produces TypedPredicate::Int64"
            )
        }
    };
    Ok(VirtualPredicate { target, kind })
}

/// Resolves `columns` for a [`ScanFilter::Batch`](crate::filter::ScanFilter::Batch)
/// hook with virtual-column awareness: physical columns appear first in
/// file/output schema order, followed by deduplicated virtual columns in
/// first-appearance selection order.
pub(crate) fn resolve_batch_columns(
    ctl: &CompileContext<'_>,
    columns: &Columns,
) -> Result<ResolvedBatchColumns> {
    let mapping = ctl.mapping;
    match columns {
        Columns::All
        | Columns::None
        | Columns::Paths(_)
        | Columns::FieldIds(_)
        | Columns::Leaves(_)
        | Columns::Roots(_) => {
            let physical = resolve_columns(mapping, columns)?;
            let schema = Arc::clone(physical.schema());
            Ok(ResolvedBatchColumns {
                physical,
                virtual_cols: Vec::new(),
                schema,
            })
        }
        Columns::Names(names) => {
            let fields = mapping.schema().fields();
            let mut roots = Vec::with_capacity(names.len());
            let mut seen_virtual: Vec<BatchVirtualKey> = Vec::new();
            let mut virtual_cols: Vec<VirtualColumnKind> = Vec::new();
            let mut virtual_fields: Vec<IrField> = Vec::new();

            for name in names {
                let phys_start = roots.len();
                roots.extend(
                    fields
                        .iter()
                        .enumerate()
                        .filter(|(_, f)| f.name() == name)
                        .map(|(i, _)| i),
                );
                let phys_matched = roots.len() > phys_start;
                if let Some(v_idx) =
                    resolve_unique_virtual_name(ctl.virtual_columns, name, phys_matched)?
                {
                    let vc = &ctl.virtual_columns[v_idx];
                    push_unique_virtual(
                        BatchVirtualKey::Registered(v_idx),
                        vc.kind(),
                        vc.field(),
                        &mut seen_virtual,
                        &mut virtual_cols,
                        &mut virtual_fields,
                    );
                } else if !phys_matched {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "The schema has no field named {name:?}"
                    )));
                }
            }

            let projected = mapping.project_roots(&roots)?;
            Ok(finish_batch_columns(
                projected,
                virtual_cols,
                virtual_fields,
            ))
        }
        Columns::Selectors(selectors) => {
            if selectors.is_empty() {
                let physical = resolve_columns(mapping, columns)?;
                let schema = Arc::clone(physical.schema());
                return Ok(ResolvedBatchColumns {
                    physical,
                    virtual_cols: Vec::new(),
                    schema,
                });
            }
            let mut leaves = Vec::with_capacity(selectors.len());
            let mut seen_virtual: Vec<BatchVirtualKey> = Vec::new();
            let mut virtual_cols: Vec<VirtualColumnKind> = Vec::new();
            let mut virtual_fields: Vec<IrField> = Vec::new();

            for selector in selectors {
                match selector {
                    ColumnSelector::RowNumber => {
                        let field = IrField::new("row_number", IrType::Int64, false);
                        push_unique_virtual(
                            BatchVirtualKey::ExplicitRowNumber,
                            VirtualColumnKind::RowNumber { offset: 0 },
                            &field,
                            &mut seen_virtual,
                            &mut virtual_cols,
                            &mut virtual_fields,
                        );
                    }
                    ColumnSelector::RowGroupIndex => {
                        let field = IrField::new("row_group_index", IrType::Int64, false);
                        push_unique_virtual(
                            BatchVirtualKey::ExplicitRowGroupIndex,
                            VirtualColumnKind::RowGroupIndex,
                            &field,
                            &mut seen_virtual,
                            &mut virtual_cols,
                            &mut virtual_fields,
                        );
                    }
                    ColumnSelector::Name(name) => {
                        let mut phys_matched = false;
                        for field in mapping.fields() {
                            if field.field().name() == name {
                                phys_matched = true;
                                field.leaves(&mut leaves);
                            }
                        }
                        if let Some(v_idx) =
                            resolve_unique_virtual_name(ctl.virtual_columns, name, phys_matched)?
                        {
                            let vc = &ctl.virtual_columns[v_idx];
                            push_unique_virtual(
                                BatchVirtualKey::Registered(v_idx),
                                vc.kind(),
                                vc.field(),
                                &mut seen_virtual,
                                &mut virtual_cols,
                                &mut virtual_fields,
                            );
                        } else if !phys_matched {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "The schema has no field named {name:?}"
                            )));
                        }
                    }
                    ColumnSelector::Path(path) => {
                        let parts: Vec<&str> = path.iter().map(String::as_str).collect();
                        if !read_leaves(mapping, mapping.leaves_for_path(&parts), &mut leaves) {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "The schema has no column at path {path:?}"
                            )));
                        }
                    }
                    ColumnSelector::FieldId(id) => {
                        if !read_leaves(mapping, mapping.leaves_for_field_id(*id), &mut leaves) {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "The schema has no column with field id {id}"
                            )));
                        }
                    }
                    ColumnSelector::Leaf(leaf) => {
                        if mapping.root_for_leaf(*leaf).is_none() {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "Leaf column {leaf} is not in the schema (of {} leaves) being projected",
                                mapping.num_parquet_leaves()
                            )));
                        }
                        leaves.push(*leaf);
                    }
                    ColumnSelector::Steps(steps) => {
                        if steps.is_empty() {
                            return Err(ParquetError::invalid_input(
                                "Column steps cannot be empty",
                            ));
                        }
                        let matched = match_steps(mapping.fields(), steps);
                        let mut found = Vec::new();
                        for node in matched {
                            node.leaves(&mut found);
                        }
                        if !read_leaves(mapping, found, &mut leaves) {
                            return Err(ParquetError::invalid_input_fmt(format_args!(
                                "The schema has no column at steps {steps:?}"
                            )));
                        }
                    }
                    _ => {
                        return crate::nyi(format_args!("ColumnSelector variant {selector:?}"));
                    }
                }
            }

            let projected = if leaves.is_empty() {
                mapping.project_roots(&[])?
            } else {
                mapping.project_leaves(&leaves)?
            };
            Ok(finish_batch_columns(
                projected,
                virtual_cols,
                virtual_fields,
            ))
        }
    }
}

/// Resolves a unique registered virtual column matching `name`, validating its
/// `Int64` type and rejecting physical/virtual or duplicate-virtual ambiguity.
fn resolve_unique_virtual_name(
    virtual_columns: &[VirtualColumn],
    name: &str,
    phys_matched: bool,
) -> Result<Option<usize>> {
    let mut matched: Option<usize> = None;
    let mut count = 0usize;
    for (idx, vc) in virtual_columns.iter().enumerate() {
        if vc.field().name() == name {
            matched = Some(idx);
            count += 1;
        }
    }
    if count == 0 {
        return Ok(None);
    }
    if phys_matched {
        if count == 1
            && let Some(idx) = matched
            && let VirtualColumn::RowNumber { offset, .. } = virtual_columns[idx]
            && offset != 0
        {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target column name {name:?} is ambiguous: matches both a physical column \
                 and a registered virtual column (with offset {offset}); use \
                 ColumnSelector::Path/FieldId/Leaf for the physical column, or give the virtual \
                 column a distinct name (ColumnSelector::RowNumber always uses 0-based file \
                 positions without offset)"
            )));
        }
        let has_nonzero_offset = virtual_columns.iter().any(|vc| {
            vc.field().name() == name
                && matches!(vc, VirtualColumn::RowNumber { offset, .. } if *offset != 0)
        });
        if has_nonzero_offset {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter target column name {name:?} is ambiguous: matches both a physical column \
                 and {count} registered virtual columns; use ColumnSelector::Path/FieldId/Leaf for \
                 the physical column, or give each virtual column a distinct name \
                 (ColumnSelector::RowNumber always uses 0-based file positions without offset)"
            )));
        }
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Filter target column name {name:?} is ambiguous: matches both a physical column and \
             a registered virtual column; use ColumnSelector::Path/FieldId/Leaf for the physical \
             column or ColumnSelector::RowNumber/RowGroupIndex (or a distinct virtual column name) \
             for the virtual column"
        )));
    }
    if count > 1 {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Filter target virtual column name {name:?} is ambiguous ({count} matching virtual \
             columns)"
        )));
    }
    let idx = matched.expect("count == 1 implies matched is Some");
    let field = virtual_columns[idx].field();
    if *field.data_type() != IrType::Int64 {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Virtual column {:?} must have type Int64, got {}",
            field.name(),
            field.data_type()
        )));
    }
    Ok(Some(idx))
}

fn push_unique_virtual(
    key: BatchVirtualKey,
    kind: VirtualColumnKind,
    field: &IrField,
    seen: &mut Vec<BatchVirtualKey>,
    virtual_cols: &mut Vec<VirtualColumnKind>,
    virtual_fields: &mut Vec<IrField>,
) {
    if !seen.contains(&key) {
        seen.push(key);
        virtual_cols.push(kind);
        virtual_fields.push(field.clone());
    }
}

fn finish_batch_columns(
    projected: SchemaMapping,
    virtual_cols: Vec<VirtualColumnKind>,
    virtual_fields: Vec<IrField>,
) -> ResolvedBatchColumns {
    let physical = ResolvedColumns {
        leaves: projected.leaves(),
        mapping: projected,
    };
    let schema = if virtual_fields.is_empty() {
        Arc::clone(physical.schema())
    } else {
        let base = physical.schema();
        let mut fields = Vec::with_capacity(base.fields().len() + virtual_fields.len());
        fields.extend(base.fields().iter().cloned());
        fields.extend(virtual_fields);
        Arc::new(IrSchema::new_with_metadata(fields, base.metadata().clone()))
    };
    ResolvedBatchColumns {
        physical,
        virtual_cols,
        schema,
    }
}

/// Finds the primitive field of `target_leaf` under `node`, walking through
/// `Struct` ancestors only (a leaf inside a `List` or `Map` is not found), and
/// leaves in `path` the child index of each `Struct` on the way to it.
pub(crate) fn find_struct_leaf<'a>(
    node: &'a ParquetField,
    target_leaf: usize,
    path: &mut Vec<usize>,
) -> Option<&'a ParquetField> {
    match node.kind() {
        ParquetFieldKind::Primitive { leaf } => (*leaf == target_leaf).then_some(node),
        ParquetFieldKind::Struct { children } => {
            for (idx, child) in children.iter().enumerate() {
                path.push(idx);
                if let Some(found) = find_struct_leaf(child, target_leaf, path) {
                    return Some(found);
                }
                path.pop();
            }
            None
        }
        ParquetFieldKind::List { .. } | ParquetFieldKind::Map { .. } => None,
    }
}

/// Compiles `pred` against `target` and `descriptor` with default comparison rules.
#[cfg(test)]
pub(crate) fn compile_pred(
    target: &PhysicalTarget,
    descriptor: &ColumnDescriptor,
    utf8_replace: bool,
    pred: &ValuePredicate,
    null_allowed: bool,
) -> Result<PhysicalPredicate> {
    compile_pred_with_semantics(
        target,
        descriptor,
        utf8_replace,
        PredicateSemantics::new(),
        pred,
        null_allowed,
    )
}

/// Compiles `pred` against `target` and `descriptor`, performing domain
/// binding, NULL-aware constant folding, and [`PruningCapabilities`] analysis under
/// `semantics`.
pub(crate) fn compile_pred_with_semantics(
    target: &PhysicalTarget,
    descriptor: &ColumnDescriptor,
    utf8_replace: bool,
    semantics: PredicateSemantics,
    pred: &ValuePredicate,
    null_allowed: bool,
) -> Result<PhysicalPredicate> {
    let kind = bind_predicate(
        target.value_type(),
        Some(descriptor.physical_type()),
        descriptor.logical_type(),
        pred,
        null_allowed,
        semantics,
    )?;
    let caps = match &kind {
        PhysicalPredicateKind::Value { pred, .. } => {
            compute_caps(target, descriptor, utf8_replace, pred)
        }
        _ => PruningCapabilities::NONE,
    };

    Ok(PhysicalPredicate {
        target: target.clone(),
        kind,
        caps,
    })
}

/// Computes explicit metadata-pruning eligibility flags for a non-terminal value predicate.
fn compute_caps(
    target: &PhysicalTarget,
    descriptor: &ColumnDescriptor,
    utf8_replace: bool,
    typed: &TypedPredicate,
) -> PruningCapabilities {
    let val_ty = target.value_type();
    let physical = descriptor.physical_type();

    // Geospatial bounding-box predicates use column-chunk `GeospatialStatistics`
    // rather than ordered min/max or Bloom filters, so they remain eligible for
    // `geo_bbox` pruning even though `GEOMETRY`/`GEOGRAPHY` have `SortOrder::UNDEFINED`.
    if matches!(
        typed,
        TypedPredicate::Bytes(BytesPredicate::BboxIntersects { .. })
    ) {
        let geo_bbox = target.lossy.is_none()
            && physical == PhysicalType::BYTE_ARRAY
            && matches!(
                descriptor.logical_type(),
                Some(LogicalType::Geometry(_) | LogicalType::Geography(_))
            );
        return PruningCapabilities {
            geo_bbox,
            ..PruningCapabilities::NONE
        };
    }

    // Lossy targets (INT96 sub-unit truncation, INTERVAL narrowing),
    // INT96 (even Nanosecond), and SortOrder::UNDEFINED (GEOMETRY, GEOGRAPHY,
    // VARIANT, INTERVAL, UNKNOWN) disable all value-based stats and Bloom pruning.
    let is_lossy_or_undefined = target.lossy.is_some()
        || physical == PhysicalType::INT96
        || descriptor.sort_order() == SortOrder::UNDEFINED
        || descriptor.converted_type() == Some(ConvertedType::INTERVAL);
    if is_lossy_or_undefined {
        return PruningCapabilities::NONE;
    }

    // Narrow integers backed by INT32 wrap out-of-range stored values to their
    // low bits (e.g. INT32 256 -> UInt8 0). Pruning is sound iff the row group
    // or page's trusted `(min, max)` statistics prove every stored value lies
    // inside the target's exact domain `[lo, hi]`.
    let domain_guard = if physical == PhysicalType::INT32 {
        match val_ty {
            IrType::Int8 => Some((i32::from(i8::MIN), i32::from(i8::MAX))),
            IrType::Int16 => Some((i32::from(i16::MIN), i32::from(i16::MAX))),
            IrType::UInt8 => Some((0, i32::from(u8::MAX))),
            IrType::UInt16 => Some((0, i32::from(u16::MAX))),
            _ => None,
        }
    } else {
        None
    };

    let is_utf8_replace =
        utf8_replace && matches!(val_ty, IrType::Utf8 | IrType::LargeUtf8 | IrType::Utf8View);

    let mut stats_order = !is_utf8_replace;
    let mut stats_eq = true;

    // Bloom filters apply only to Eq/In, never to BOOLEAN or variable-length
    // BYTE_ARRAY DECIMAL (multiple encodings of the same numeric value), and
    // never to float Eq/In predicates containing a NaN literal (different NaN
    // bit patterns hash differently under NanGreatest, and third-party writers
    // may canonicalize or omit NaN entries).
    let is_variable_byte_array_decimal = physical == PhysicalType::BYTE_ARRAY
        && matches!(
            val_ty,
            IrType::Decimal32(_, _)
                | IrType::Decimal64(_, _)
                | IrType::Decimal128(_, _)
                | IrType::Decimal256(_, _)
        );
    let mut bloom = physical != PhysicalType::BOOLEAN
        && !is_variable_byte_array_decimal
        && typed.point_count().is_some()
        && !typed.has_nan_point();

    // ValuePredicate-specific restrictions on byte predicates.
    if let TypedPredicate::Bytes(bp) = typed {
        match bp {
            // Byte statistics and Bloom filters describe the original bytes.
            // ASCII folding can change both equality and order.
            BytesPredicate::AsciiCaseInsensitive(_) => return PruningCapabilities::NONE,
            BytesPredicate::EndsWith(_)
            | BytesPredicate::Contains(_)
            | BytesPredicate::NotContains(_)
            | BytesPredicate::Like(_)
            | BytesPredicate::BboxIntersects { .. } => {
                return PruningCapabilities::NONE;
            }
            BytesPredicate::StartsWith(_) => {
                stats_eq = false;
                bloom = false;
            }
            BytesPredicate::Cmp(Comparison::Eq(b) | Comparison::NotEq(b)) => {
                if is_utf8_replace && has_ambiguous_utf8_replace_preimage(b) {
                    stats_eq = false;
                    bloom = false;
                }
            }
            BytesPredicate::Cmp(Comparison::In(vs) | Comparison::NotIn(vs)) => {
                if is_utf8_replace && vs.iter().any(|b| has_ambiguous_utf8_replace_preimage(b)) {
                    stats_eq = false;
                    bloom = false;
                }
            }
            BytesPredicate::Cmp(Comparison::Range { .. }) => {
                stats_eq = false;
                bloom = false;
            }
        }
    }

    // `StartsWith`/`Range` don't use equality pruning, and `Eq`/`In` may still
    // use order bounds (`v < min || v > max`), so keep `stats_order`
    // reflecting column order soundness (false for Utf8Mode::Replace).
    if is_utf8_replace {
        stats_order = false;
    }

    PruningCapabilities {
        stats_order,
        stats_eq,
        bloom,
        geo_bbox: false,
        domain_guard,
    }
}

/// Under `Utf8Mode::Replace`, any invalid UTF-8 byte sequence is replaced by
/// `U+FFFD`. A literal that contains `U+FFFD` (or is itself invalid UTF-8) has
/// an ambiguous raw-byte preimage, so raw stats/Bloom cannot prove absence.
fn has_ambiguous_utf8_replace_preimage(bytes: &[u8]) -> bool {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.contains('\u{FFFD}'),
        Err(_) => true,
    }
}
