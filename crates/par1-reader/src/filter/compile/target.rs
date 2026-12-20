//! Filter target resolution, nested struct-leaf lookup, and pruning-capability
//! analysis.

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{ConvertedType, PhysicalType, SortOrder};
use par1_ir::schema::{IrType, ParquetField, ParquetFieldKind};

use super::super::{ColumnSelector, Predicate};
use super::bind::bind_predicate;
use super::{
    BytesPred, CmpPred, CompileCtl, CompiledPred, CompiledPredKind, PruneCaps, ResolvedTarget,
    TypedPred,
};
use crate::settings::match_steps;

/// Resolves `target` against `ctl`, rejecting missing/ambiguous targets and
/// repeated leaves (`max_rep_level > 0`) with
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
pub(crate) fn resolve_target(
    ctl: &CompileCtl<'_>,
    target: &ColumnSelector,
) -> Result<ResolvedTarget> {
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
            match flat_matches.as_slice() {
                [leaf] => *leaf,
                [] if nested_match => {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Filter target column {name:?} is a nested column; use ColumnSelector::Path \
                         for struct leaves or Filter::Batch for List/Map columns"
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
        _ => return crate::nyi(format_args!("ColumnSelector variant {target:?}")),
    };

    let descriptor = ctl.parquet_schema.column(leaf);
    if descriptor.max_rep_level() > 0 {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "Single-column filter cannot target repeated leaf '{}' (max_rep_level = {}); \
             use Filter::Batch over the assembled List/Map column instead",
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
             use Filter::Batch over the assembled column instead",
            descriptor.path()
        ))
    })?;

    Ok(ResolvedTarget {
        leaf,
        data_type: leaf_field.data_type().clone(),
        lossy: leaf_field.lossy(),
    })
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

/// Compiles `pred` against `target` and `descriptor`, performing domain
/// binding, NULL-aware constant folding, and [`PruneCaps`] analysis.
pub(crate) fn compile_pred(
    target: &ResolvedTarget,
    descriptor: &ColumnDescriptor,
    utf8_replace: bool,
    pred: &Predicate,
    null_allowed: bool,
) -> Result<CompiledPred> {
    let val_ty = target.value_type();
    let physical = descriptor.physical_type();

    // Fast path for IsNull / IsNotNull (valid on every non-repeated leaf type).
    match pred {
        Predicate::IsNull => {
            let kind = if matches!(val_ty, IrType::Null) {
                CompiledPredKind::AlwaysTrue
            } else {
                CompiledPredKind::IsNull
            };
            return Ok(CompiledPred::terminal(target.clone(), kind));
        }
        Predicate::IsNotNull => {
            let kind = if null_allowed {
                CompiledPredKind::AlwaysTrue
            } else if matches!(val_ty, IrType::Null) {
                CompiledPredKind::AlwaysFalse
            } else {
                CompiledPredKind::IsNotNull
            };
            return Ok(CompiledPred::terminal(target.clone(), kind));
        }
        _ => {}
    }

    // Bind scalar(s) to the target value domain with NULL-aware constant folding.
    let kind = bind_predicate(val_ty, physical, pred, null_allowed)?;
    let caps = match &kind {
        CompiledPredKind::Value { pred, .. } => {
            compute_caps(target, descriptor, utf8_replace, pred)
        }
        _ => PruneCaps::NONE,
    };

    Ok(CompiledPred {
        target: target.clone(),
        kind,
        caps,
    })
}

/// Computes explicit metadata-pruning eligibility flags for a non-terminal value predicate.
fn compute_caps(
    target: &ResolvedTarget,
    descriptor: &ColumnDescriptor,
    utf8_replace: bool,
    typed: &TypedPred,
) -> PruneCaps {
    let val_ty = target.value_type();
    let physical = descriptor.physical_type();

    // Lossy targets (INT96 sub-unit truncation, INTERVAL narrowing),
    // INT96 (even Nanosecond), and SortOrder::UNDEFINED (GEOMETRY, GEOGRAPHY,
    // VARIANT, INTERVAL, UNKNOWN) disable all value-based stats and Bloom pruning.
    let is_lossy_or_undefined = target.lossy.is_some()
        || physical == PhysicalType::INT96
        || descriptor.sort_order() == SortOrder::UNDEFINED
        || descriptor.converted_type() == Some(ConvertedType::INTERVAL);
    if is_lossy_or_undefined {
        return PruneCaps::NONE;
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

    // Bloom filters apply only to Eq/In, and never to BOOLEAN or variable-length
    // BYTE_ARRAY DECIMAL (multiple encodings of the same numeric value).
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
        && typed.point_count().is_some();

    // Predicate-specific restrictions on byte predicates.
    if let TypedPred::Bytes(bp) = typed {
        match bp {
            BytesPred::EndsWith(_)
            | BytesPred::Contains(_)
            | BytesPred::NotContains(_)
            | BytesPred::Like(_) => {
                return PruneCaps::NONE;
            }
            BytesPred::StartsWith(_) => {
                stats_eq = false;
                bloom = false;
            }
            BytesPred::Cmp(CmpPred::Eq(b) | CmpPred::NotEq(b)) => {
                if is_utf8_replace && has_ambiguous_utf8_replace_preimage(b) {
                    stats_eq = false;
                    bloom = false;
                }
            }
            BytesPred::Cmp(CmpPred::In(vs) | CmpPred::NotIn(vs)) => {
                if is_utf8_replace && vs.iter().any(|b| has_ambiguous_utf8_replace_preimage(b)) {
                    stats_eq = false;
                    bloom = false;
                }
            }
            BytesPred::Cmp(CmpPred::Range { .. }) => {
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

    PruneCaps {
        stats_order,
        stats_eq,
        bloom,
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
