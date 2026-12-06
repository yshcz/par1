//! Parquet page-index pruning (`ColumnIndex` + `OffsetIndex`) with
//! full-column validated `BoundaryOrder` overlapping binary search and safe
//! linear fallback.
//!
//! Validates each column's `OffsetIndex` and `ColumnIndex` via
//! [`crate::metadata::validate`]. When a `ColumnIndex` declares
//! `BoundaryOrder::ASCENDING` or `BoundaryOrder::DESCENDING`, every consecutive
//! pair of non-null pages is validated across the entire column in the SQL
//! comparison domain before enabling overlapping `O(log P)` `partition_point`
//! binary search (permitting overlapping pages where `max[i] > min[i + 1]`).
//! Any monotonicity violation, untrusted or missing bound, `NaN` bound,
//! `Utf8Mode::Replace`, lossy/wrapping/undefined sort-order guard, or
//! non-interval predicate falls back to linear page-by-page evaluation.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::Range;

use par1_format::metadata::{ColumnIndex, FileMetaData};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::BoundaryOrder;
use par1_ir::column::Int256;

use crate::filter::compile::{
    BytesPred, CompiledColumnPredicate, CompiledFilters, F16, FloatPred, OrdPred, TypedPredicate,
};
use crate::metadata::validate::{
    ValidatedOffsetIndex, chunk_range, pad_range, validate_column_index, validate_offset_index,
};
use crate::metadata::{PageIndexProvider, ReaderMetadata};
use crate::pruning::stats::{PruningResult, eval_stats_predicate, next_prefix};
use crate::pruning::trust::{ResolvedStats, StatValueRef, resolve_page_stats};
use crate::selection::RowSelection;

/// Maximum `In` literal set size evaluated via overlapping binary search;
/// larger `In` sets fall back to linear evaluation.
const MAX_BINARY_SEARCH_IN_LEN: usize = 16;

/// Outcome of evaluating active filters against a row group's page indexes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PageIndexPruning {
    /// No filter column had a usable validated page index; keep the caller's
    /// selection unchanged.
    Unchanged,
    /// Page-index pruning proved zero rows survive in this row group.
    /// `by_dynamic` is `true` iff static predicates alone still left surviving
    /// rows and a dynamic filter snapshot eliminated the rest.
    AllExcluded { by_dynamic: bool },
    /// Surviving row selection (intersected with `initial_selection` if
    /// supplied), plus the count of pages pruned across evaluated columns.
    Selection {
        selection: RowSelection,
        pages_skipped: u64,
    },
}

/// Evaluates active single-column static and dynamic filters against
/// `row_group`'s page index attached to `metadata`.
#[cfg(test)]
pub(crate) fn eval_page_index(
    metadata: &ReaderMetadata,
    row_group: usize,
    compiled_filters: &CompiledFilters,
    skip_filter: &[bool],
    initial_selection: Option<&RowSelection>,
    pad_parquet_816: bool,
) -> PageIndexPruning {
    let Some(provider) = metadata.page_index() else {
        return PageIndexPruning::Unchanged;
    };
    eval_page_index_with_provider(
        metadata,
        provider.as_ref(),
        row_group,
        compiled_filters,
        skip_filter,
        initial_selection,
        pad_parquet_816,
    )
}

/// Evaluates active single-column static and dynamic filters against
/// `row_group`'s page index supplied by `provider` (either attached to
/// `ReaderMetadata` or lazily loaded by `PageIndexLoader`).
///
/// Missing or invalid page indexes on one column are gracefully ignored so
/// other columns continue pruning.
pub(crate) fn eval_page_index_with_provider(
    metadata: &ReaderMetadata,
    provider: &dyn PageIndexProvider,
    row_group: usize,
    compiled_filters: &CompiledFilters,
    skip_filter: &[bool],
    initial_selection: Option<&RowSelection>,
    pad_parquet_816: bool,
) -> PageIndexPruning {
    let parquet = metadata.parquet_metadata();
    let Some(rg_meta) = parquet.row_groups.get(row_group) else {
        return PageIndexPruning::Unchanged;
    };
    let Ok(rg_rows) = usize::try_from(rg_meta.num_rows) else {
        return PageIndexPruning::Unchanged;
    };
    if rg_rows == 0 {
        return PageIndexPruning::Unchanged;
    }

    // Group active predicates by Parquet leaf index, distinguishing static
    // predicates from dynamic snapshots so `by_dynamic` is exact.
    let mut static_by_leaf: BTreeMap<usize, Vec<CompiledColumnPredicate>> = BTreeMap::new();
    for compiled in compiled_filters.merged_static(skip_filter) {
        static_by_leaf
            .entry(compiled.target.leaf)
            .or_default()
            .push(compiled);
    }

    let mut dynamic_by_leaf: BTreeMap<usize, Vec<CompiledColumnPredicate>> = BTreeMap::new();
    for compiled in compiled_filters.dynamic_snapshots(skip_filter) {
        dynamic_by_leaf
            .entry(compiled.target.leaf)
            .or_default()
            .push(compiled);
    }

    let mut candidate_leaves: Vec<usize> = static_by_leaf
        .keys()
        .chain(dynamic_by_leaf.keys())
        .copied()
        .collect();
    candidate_leaves.sort_unstable();
    candidate_leaves.dedup();

    if candidate_leaves.is_empty() {
        return PageIndexPruning::Unchanged;
    }

    let schema = &parquet.file_metadata.schema_descr;
    let file_size = metadata.file_size();
    let mut combined_sel: Option<RowSelection> = None;
    let mut static_sel: Option<RowSelection> = None;
    let mut pages_skipped: u64 = 0;

    for leaf in candidate_leaves {
        let Some(chunk) = rg_meta.columns.get(leaf) else {
            continue;
        };
        let Some(descr) = schema.columns().get(leaf) else {
            continue;
        };
        let (Some(oi), Some(ci)) = (
            provider.offset_index(row_group, leaf),
            provider.column_index(row_group, leaf),
        ) else {
            // Partial index graceful degradation: missing index on this leaf
            // never disables pruning on other leaves.
            continue;
        };
        let Ok(chunk_range) = chunk_range(chunk, file_size) else {
            continue;
        };
        let chunk_range = if pad_parquet_816 {
            pad_range(chunk_range, file_size)
        } else {
            chunk_range
        };
        let Some(validated_oi) = validate_offset_index(&oi, chunk_range, rg_meta.num_rows) else {
            continue;
        };
        if !validate_column_index(&ci, &validated_oi, &parquet.file_metadata, leaf, descr) {
            continue;
        }

        let static_preds = static_by_leaf.get(&leaf).map(Vec::as_slice).unwrap_or(&[]);
        let dynamic_preds = dynamic_by_leaf.get(&leaf).map(Vec::as_slice).unwrap_or(&[]);

        let (keep_static, keep_all) = eval_leaf_pages(
            &parquet.file_metadata,
            leaf,
            descr,
            &validated_oi,
            &ci,
            static_preds,
            dynamic_preds,
        );

        let skipped_here = keep_all.iter().filter(|&&k| !k).count() as u64;
        pages_skipped = pages_skipped.saturating_add(skipped_here);

        let page_ranges = validated_oi.page_row_ranges();
        let col_all_sel = RowSelection::from_page_mask(rg_rows, &page_ranges, &keep_all);
        combined_sel = Some(match combined_sel {
            None => col_all_sel,
            Some(prev) => prev.intersect(&col_all_sel),
        });
        if !static_preds.is_empty() {
            let col_static_sel = RowSelection::from_page_mask(rg_rows, &page_ranges, &keep_static);
            static_sel = Some(match static_sel {
                None => col_static_sel,
                Some(prev) => prev.intersect(&col_static_sel),
            });
        }
    }

    let Some(mut sel) = combined_sel else {
        return PageIndexPruning::Unchanged;
    };
    if let Some(init) = initial_selection {
        sel = init.intersect(&sel);
    }
    if sel.selects_none() {
        let static_eliminated = match (static_sel, initial_selection) {
            (Some(s), Some(init)) => init.intersect(&s).selects_none(),
            (Some(s), None) => s.selects_none(),
            (None, Some(init)) => init.selects_none(),
            (None, None) => false,
        };
        return PageIndexPruning::AllExcluded {
            by_dynamic: !static_eliminated,
        };
    }

    PageIndexPruning::Selection {
        selection: sel,
        pages_skipped,
    }
}

// ---------------------------------------------------------------------------
// Full-column BoundaryOrder validation & overlapping binary search

/// One non-null page entry in a monotonicity-validated column index.
#[derive(Debug, Clone, Copy)]
struct OrderedPage<'a> {
    page_idx: usize,
    min: StatValueRef<'a>,
    max: StatValueRef<'a>,
}

/// Full-column validated `BoundaryOrder` index over all non-null pages of one
/// column chunk, permitting overlapping pages (`max[i] > min[i + 1]` under
/// `ASCENDING`, `min[i] < max[i + 1]` under `DESCENDING`).
#[derive(Debug)]
pub(super) struct ValidatedOrderedColumn<'a> {
    order: BoundaryOrder,
    non_null: Vec<OrderedPage<'a>>,
    /// Every page whose `null_count != Some(0)` (including all-null pages and
    /// mixed pages with positive or unknown `null_count`), retained whenever a
    /// predicate has `passes_null() == true`.
    possible_null_pages: Vec<usize>,
}

/// Inclusive or exclusive endpoint bound for overlapping binary search.
#[derive(Debug, Clone, Copy)]
enum SearchBound<T> {
    None,
    Inc(T),
    Exc(T),
}

/// Evaluates `static_preds` and `dynamic_preds` on one validated column chunk,
/// using full-column validated `BoundaryOrder` overlapping binary search when
/// eligible and falling back to linear evaluation otherwise.
pub(super) fn eval_leaf_pages(
    file_meta: &FileMetaData,
    leaf: usize,
    descr: &ColumnDescriptor,
    validated_oi: &ValidatedOffsetIndex,
    ci: &ColumnIndex,
    static_preds: &[CompiledColumnPredicate],
    dynamic_preds: &[CompiledColumnPredicate],
) -> (Vec<bool>, Vec<bool>) {
    let any_bsearch_candidate = ci.boundary_order() != BoundaryOrder::UNORDERED
        && static_preds
            .iter()
            .chain(dynamic_preds.iter())
            .any(is_binary_search_candidate);

    if !any_bsearch_candidate {
        return eval_leaf_pages_linear(
            file_meta,
            leaf,
            descr,
            validated_oi,
            ci,
            static_preds,
            dynamic_preds,
        );
    }

    let num_pages = validated_oi.pages.len();
    let resolved: Vec<ResolvedStats<'_>> = validated_oi
        .pages
        .iter()
        .enumerate()
        .map(|(page_idx, page)| {
            let page_value_count = (descr.max_rep_level() == 0).then_some(page.row_count as u64);
            resolve_page_stats(file_meta, leaf, descr, ci, page_idx, page_value_count)
        })
        .collect();

    let ordered = validate_ordered_column(ci.boundary_order(), &resolved);

    let mut keep_static = vec![true; num_pages];
    for pred in static_preds {
        apply_predicate(ordered.as_ref(), &resolved, pred, &mut keep_static);
    }

    let mut keep_all = keep_static.clone();
    for pred in dynamic_preds {
        apply_predicate(ordered.as_ref(), &resolved, pred, &mut keep_all);
    }

    (keep_static, keep_all)
}

/// Pure linear page-by-page baseline evaluation for one validated column chunk.
pub(super) fn eval_leaf_pages_linear(
    file_meta: &FileMetaData,
    leaf: usize,
    descr: &ColumnDescriptor,
    validated_oi: &ValidatedOffsetIndex,
    ci: &ColumnIndex,
    static_preds: &[CompiledColumnPredicate],
    dynamic_preds: &[CompiledColumnPredicate],
) -> (Vec<bool>, Vec<bool>) {
    let num_pages = validated_oi.pages.len();
    let mut keep_static = vec![true; num_pages];
    let mut keep_all = vec![true; num_pages];

    for (page_idx, page) in validated_oi.pages.iter().enumerate() {
        let page_value_count = (descr.max_rep_level() == 0).then_some(page.row_count as u64);
        let resolved = resolve_page_stats(file_meta, leaf, descr, ci, page_idx, page_value_count);
        for pred in static_preds {
            if eval_stats_predicate(pred, &resolved) == PruningResult::AllExcluded {
                keep_static[page_idx] = false;
                keep_all[page_idx] = false;
                break;
            }
        }
        if keep_all[page_idx] {
            for pred in dynamic_preds {
                if eval_stats_predicate(pred, &resolved) == PruningResult::AllExcluded {
                    keep_all[page_idx] = false;
                    break;
                }
            }
        }
    }

    (keep_static, keep_all)
}

/// Applies one predicate to `keep`, using validated overlapping binary search
/// when available and eligible, else linear evaluation over surviving pages.
fn apply_predicate(
    ordered: Option<&ValidatedOrderedColumn<'_>>,
    resolved: &[ResolvedStats<'_>],
    pred: &CompiledColumnPredicate,
    keep: &mut [bool],
) {
    if let Some(ord) = ordered
        && let Some(mask) = try_eval_predicate_binary_search(ord, pred, keep.len())
    {
        for (dst, src) in keep.iter_mut().zip(mask) {
            *dst &= src;
        }
        return;
    }

    for (page_idx, slot) in keep.iter_mut().enumerate() {
        if *slot && eval_stats_predicate(pred, &resolved[page_idx]) == PruningResult::AllExcluded {
            *slot = false;
        }
    }
}

/// Whether `pred` is an interval/set predicate eligible for overlapping binary
/// search when full-column monotonicity holds.
fn is_binary_search_candidate(pred: &CompiledColumnPredicate) -> bool {
    let caps = pred.capabilities;
    if !caps.can_prune_stats_order {
        return false;
    }
    match &pred.predicate {
        TypedPredicate::Bool(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Int8(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Int16(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Int32(p) | TypedPredicate::Date64FromDays(p) => {
            ord_pred_searchable(p, caps.can_prune_stats_eq)
        }
        TypedPredicate::Int64(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::UInt8(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::UInt16(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::UInt32(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::UInt64(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Decimal32(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Decimal64(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Decimal128(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Decimal256(p) => ord_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Float16(p) => float_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Float32(p) => float_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Float64(p) => float_pred_searchable(p, caps.can_prune_stats_eq),
        TypedPredicate::Bytes(p) => match p {
            BytesPred::Eq(_) => caps.can_prune_stats_eq,
            BytesPred::Range { .. } | BytesPred::StartsWith(_) => true,
            BytesPred::In(set) => caps.can_prune_stats_eq && set.len() <= MAX_BINARY_SEARCH_IN_LEN,
            BytesPred::NotEq(_)
            | BytesPred::NotIn(_)
            | BytesPred::EndsWith(_)
            | BytesPred::Contains(_)
            | BytesPred::NotContains(_)
            | BytesPred::Like(_) => false,
        },
        TypedPredicate::AlwaysTrue
        | TypedPredicate::AlwaysFalse
        | TypedPredicate::IsNull
        | TypedPredicate::IsNotNull => false,
    }
}

fn ord_pred_searchable<T>(pred: &OrdPred<T>, can_eq: bool) -> bool {
    match pred {
        OrdPred::Eq(_) => can_eq,
        OrdPred::Range { .. } => true,
        OrdPred::In(set) => can_eq && set.len() <= MAX_BINARY_SEARCH_IN_LEN,
        OrdPred::NotEq(_) | OrdPred::NotIn(_) => false,
    }
}

fn float_pred_searchable<T>(pred: &FloatPred<T>, can_eq: bool) -> bool {
    match pred {
        FloatPred::Eq(_) => can_eq,
        FloatPred::Range { .. } => true,
        FloatPred::In(set) => can_eq && set.len() <= MAX_BINARY_SEARCH_IN_LEN,
        FloatPred::NotEq(_) | FloatPred::NotIn(_) => false,
    }
}

/// Validates monotonicity across EVERY consecutive pair of non-null pages in
/// `resolved` using SQL numeric/type comparison (`-0.0 == +0.0`, no `NaN`).
///
/// Returns `None` if `boundary_order == UNORDERED`, any non-null page has
/// missing/untrusted/`NaN` bounds or `min > max`, or any consecutive pair
/// violates `ASCENDING` (`min[i] <= min[i+1] && max[i] <= max[i+1]`) or
/// `DESCENDING` (`min[i] >= min[i+1] && max[i] >= max[i+1]`).
pub(super) fn validate_ordered_column<'a>(
    boundary_order: BoundaryOrder,
    resolved: &[ResolvedStats<'a>],
) -> Option<ValidatedOrderedColumn<'a>> {
    if boundary_order == BoundaryOrder::UNORDERED {
        return None;
    }

    let mut non_null: Vec<OrderedPage<'a>> = Vec::with_capacity(resolved.len());
    let mut possible_null_pages = Vec::new();

    for (page_idx, stats) in resolved.iter().enumerate() {
        if stats.null_count != Some(0) {
            possible_null_pages.push(page_idx);
        }
        if stats.all_null {
            continue;
        }
        if stats.all_non_null_are_nan {
            return None;
        }
        let (Some(min), Some(max)) = (stats.min, stats.max) else {
            return None;
        };
        // Every non-null page must satisfy `min <= max` in SQL order.
        if !matches!(
            cmp_stat_sql(min, max),
            Some(Ordering::Less | Ordering::Equal)
        ) {
            return None;
        }
        if let Some(prev) = non_null.last() {
            let min_ord = cmp_stat_sql(prev.min, min)?;
            let max_ord = cmp_stat_sql(prev.max, max)?;
            let ok = match boundary_order {
                BoundaryOrder::ASCENDING => {
                    min_ord != Ordering::Greater && max_ord != Ordering::Greater
                }
                BoundaryOrder::DESCENDING => min_ord != Ordering::Less && max_ord != Ordering::Less,
                BoundaryOrder::UNORDERED => false,
            };
            if !ok {
                return None;
            }
        }
        non_null.push(OrderedPage { page_idx, min, max });
    }

    Some(ValidatedOrderedColumn {
        order: boundary_order,
        non_null,
        possible_null_pages,
    })
}

/// SQL comparison between two validated non-NaN bound values (`-0.0 == +0.0`).
/// Returns `None` on `NaN` or mismatched value variants.
fn cmp_stat_sql(a: StatValueRef<'_>, b: StatValueRef<'_>) -> Option<Ordering> {
    match (a, b) {
        (StatValueRef::Bool(x), StatValueRef::Bool(y)) => Some(x.cmp(&y)),
        (StatValueRef::Int32(x), StatValueRef::Int32(y)) => Some(x.cmp(&y)),
        (StatValueRef::Int64(x), StatValueRef::Int64(y)) => Some(x.cmp(&y)),
        (StatValueRef::UInt32(x), StatValueRef::UInt32(y)) => Some(x.cmp(&y)),
        (StatValueRef::UInt64(x), StatValueRef::UInt64(y)) => Some(x.cmp(&y)),
        (StatValueRef::Float16(x), StatValueRef::Float16(y)) => x.partial_cmp(&y),
        (StatValueRef::Float32(x), StatValueRef::Float32(y)) => x.partial_cmp(&y),
        (StatValueRef::Float64(x), StatValueRef::Float64(y)) => x.partial_cmp(&y),
        (StatValueRef::Decimal(x), StatValueRef::Decimal(y)) => Some(x.cmp(&y)),
        (StatValueRef::Bytes(x), StatValueRef::Bytes(y)) => Some(x.cmp(y)),
        _ => None,
    }
}

/// Evaluates `pred` via overlapping `O(log P)` `partition_point` binary search
/// over `ordered`, returning `None` if `pred` is ineligible or its domain does
/// not match the validated bounds.
pub(super) fn try_eval_predicate_binary_search(
    ordered: &ValidatedOrderedColumn<'_>,
    pred: &CompiledColumnPredicate,
    num_pages: usize,
) -> Option<Vec<bool>> {
    if !is_binary_search_candidate(pred) {
        return None;
    }

    let pages = &ordered.non_null;
    let order = ordered.order;
    let mut keep = vec![false; num_pages];

    if !pages.is_empty() {
        if let Some(guard) = pred.capabilities.domain_guard
            && !narrow_int_endpoints_fit(pages, order, guard)
        {
            return None;
        }

        let mut mark_range = |range: Range<usize>| {
            for p in &pages[range] {
                keep[p.page_idx] = true;
            }
        };

        match &pred.predicate {
            TypedPredicate::Bool(p) => {
                if !matches!(pages[0].min, StatValueRef::Bool(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::Bool(x) => x.cmp(v),
                    _ => unreachable!("validated Bool bounds"),
                });
            }
            TypedPredicate::Int8(p) => {
                if !matches!(pages[0].min, StatValueRef::Int32(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::Int32(x) => x.cmp(&i32::from(*v)),
                    _ => unreachable!("validated Int32 bounds for Int8"),
                });
            }
            TypedPredicate::Int16(p) => {
                if !matches!(pages[0].min, StatValueRef::Int32(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::Int32(x) => x.cmp(&i32::from(*v)),
                    _ => unreachable!("validated Int32 bounds for Int16"),
                });
            }
            TypedPredicate::Int32(p) | TypedPredicate::Date64FromDays(p) => {
                if !matches!(pages[0].min, StatValueRef::Int32(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::Int32(x) => x.cmp(v),
                    _ => unreachable!("validated Int32 bounds"),
                });
            }
            TypedPredicate::Int64(p) => {
                if !matches!(pages[0].min, StatValueRef::Int64(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::Int64(x) => x.cmp(v),
                    _ => unreachable!("validated Int64 bounds"),
                });
            }
            TypedPredicate::UInt8(p) => {
                if !matches!(pages[0].min, StatValueRef::UInt32(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::UInt32(x) => x.cmp(&u32::from(*v)),
                    _ => unreachable!("validated UInt32 bounds for UInt8"),
                });
            }
            TypedPredicate::UInt16(p) => {
                if !matches!(pages[0].min, StatValueRef::UInt32(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::UInt32(x) => x.cmp(&u32::from(*v)),
                    _ => unreachable!("validated UInt32 bounds for UInt16"),
                });
            }
            TypedPredicate::UInt32(p) => {
                if !matches!(pages[0].min, StatValueRef::UInt32(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::UInt32(x) => x.cmp(v),
                    _ => unreachable!("validated UInt32 bounds"),
                });
            }
            TypedPredicate::UInt64(p) => {
                if !matches!(pages[0].min, StatValueRef::UInt64(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::UInt64(x) => x.cmp(v),
                    _ => unreachable!("validated UInt64 bounds"),
                });
            }
            TypedPredicate::Decimal32(p) => {
                if !decimal_endpoints_fit(pages, order, |d| {
                    d.to_i128().and_then(|x| i32::try_from(x).ok()).is_some()
                }) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::Decimal(d) => d.cmp(&Int256::from_i128(i128::from(*v))),
                    _ => unreachable!("validated Decimal32 bounds"),
                });
            }
            TypedPredicate::Decimal64(p) => {
                if !decimal_endpoints_fit(pages, order, |d| {
                    d.to_i128().and_then(|x| i64::try_from(x).ok()).is_some()
                }) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::Decimal(d) => d.cmp(&Int256::from_i128(i128::from(*v))),
                    _ => unreachable!("validated Decimal64 bounds"),
                });
            }
            TypedPredicate::Decimal128(p) => {
                if !decimal_endpoints_fit(pages, order, |d| d.to_i128().is_some()) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::Decimal(d) => d.cmp(&Int256::from_i128(*v)),
                    _ => unreachable!("validated Decimal128 bounds"),
                });
            }
            TypedPredicate::Decimal256(p) => {
                if !matches!(pages[0].min, StatValueRef::Decimal(_)) {
                    return None;
                }
                search_ord(pages, order, p, &mut mark_range, |s, v| match s {
                    StatValueRef::Decimal(d) => d.cmp(v),
                    _ => unreachable!("validated Decimal256 bounds"),
                });
            }
            TypedPredicate::Float16(p) => {
                if !matches!(pages[0].min, StatValueRef::Float16(_)) {
                    return None;
                }
                search_float(pages, order, p, &mut mark_range, |s, v: &F16| match s {
                    StatValueRef::Float16(x) => x
                        .partial_cmp(v)
                        .expect("validated non-NaN Float16 bounds and predicate"),
                    _ => unreachable!("validated Float16 bounds"),
                });
            }
            TypedPredicate::Float32(p) => {
                if !matches!(pages[0].min, StatValueRef::Float32(_)) {
                    return None;
                }
                search_float(pages, order, p, &mut mark_range, |s, v: &f32| match s {
                    StatValueRef::Float32(x) => x
                        .partial_cmp(v)
                        .expect("validated non-NaN Float32 bounds and predicate"),
                    _ => unreachable!("validated Float32 bounds"),
                });
            }
            TypedPredicate::Float64(p) => {
                if !matches!(pages[0].min, StatValueRef::Float64(_)) {
                    return None;
                }
                search_float(pages, order, p, &mut mark_range, |s, v: &f64| match s {
                    StatValueRef::Float64(x) => x
                        .partial_cmp(v)
                        .expect("validated non-NaN Float64 bounds and predicate"),
                    _ => unreachable!("validated Float64 bounds"),
                });
            }
            TypedPredicate::Bytes(p) => {
                if !matches!(pages[0].min, StatValueRef::Bytes(_)) {
                    return None;
                }
                let cmp = |s: StatValueRef<'_>, v: &&[u8]| match s {
                    StatValueRef::Bytes(b) => b.cmp(*v),
                    _ => unreachable!("validated Bytes bounds"),
                };
                match p {
                    BytesPred::Eq(v) => {
                        let b = v.as_ref();
                        mark_range(binary_search_interval(
                            pages,
                            order,
                            SearchBound::Inc(b),
                            SearchBound::Inc(b),
                            cmp,
                        ));
                    }
                    BytesPred::Range { lower, upper } => {
                        let lo = match lower {
                            None => SearchBound::None,
                            Some((b, true)) => SearchBound::Inc(b.as_ref()),
                            Some((b, false)) => SearchBound::Exc(b.as_ref()),
                        };
                        let hi = match upper {
                            None => SearchBound::None,
                            Some((b, true)) => SearchBound::Inc(b.as_ref()),
                            Some((b, false)) => SearchBound::Exc(b.as_ref()),
                        };
                        mark_range(binary_search_interval(pages, order, lo, hi, cmp));
                    }
                    BytesPred::In(set) => {
                        for v in set {
                            let b = v.as_ref();
                            mark_range(binary_search_interval(
                                pages,
                                order,
                                SearchBound::Inc(b),
                                SearchBound::Inc(b),
                                cmp,
                            ));
                        }
                    }
                    BytesPred::StartsWith(prefix) => {
                        let p_bytes = prefix.as_ref();
                        let upper = next_prefix(p_bytes);
                        let hi = match upper.as_deref() {
                            Some(u) => SearchBound::Exc(u),
                            None => SearchBound::None,
                        };
                        mark_range(binary_search_interval(
                            pages,
                            order,
                            SearchBound::Inc(p_bytes),
                            hi,
                            cmp,
                        ));
                    }
                    BytesPred::NotEq(_)
                    | BytesPred::NotIn(_)
                    | BytesPred::EndsWith(_)
                    | BytesPred::Contains(_)
                    | BytesPred::NotContains(_)
                    | BytesPred::Like(_) => {
                        return None;
                    }
                }
            }
            _ => return None,
        }
    }

    if pred.passes_null() {
        for &page_idx in &ordered.possible_null_pages {
            keep[page_idx] = true;
        }
    }

    Some(keep)
}

/// Because `pages` is monotonicity-validated, the global min and max across
/// every page sit at the two endpoints (`first` and `last`), so O(1) endpoint
/// checking proves whether every page's physical `INT32` bounds lie inside a
/// narrow-integer target's exact domain `[lo, hi]`.
fn narrow_int_endpoints_fit(
    pages: &[OrderedPage<'_>],
    order: BoundaryOrder,
    (lo, hi): (i32, i32),
) -> bool {
    let (Some(first), Some(last)) = (pages.first(), pages.last()) else {
        return true;
    };
    let (min_v, max_v) = match order {
        BoundaryOrder::ASCENDING => (first.min, last.max),
        BoundaryOrder::DESCENDING => (last.min, first.max),
        BoundaryOrder::UNORDERED => return false,
    };
    match (min_v, max_v) {
        (StatValueRef::Int32(mn), StatValueRef::Int32(mx)) if lo < 0 => mn >= lo && mx <= hi,
        (StatValueRef::UInt32(mn), StatValueRef::UInt32(mx)) if lo >= 0 => {
            mn >= lo as u32 && mx <= hi as u32
        }
        _ => false,
    }
}

/// Because `pages` is monotonicity-validated, the global min and max across
/// every page sit at the two endpoints (`first` and `last`), so O(1) endpoint
/// checking proves whether every page's `Decimal` fits a narrower target width.
fn decimal_endpoints_fit(
    pages: &[OrderedPage<'_>],
    order: BoundaryOrder,
    fits: impl Fn(Int256) -> bool,
) -> bool {
    let (Some(first), Some(last)) = (pages.first(), pages.last()) else {
        return true;
    };
    let (lo, hi) = match order {
        BoundaryOrder::ASCENDING => (first.min, last.max),
        BoundaryOrder::DESCENDING => (last.min, first.max),
        BoundaryOrder::UNORDERED => return false,
    };
    matches!((lo, hi), (StatValueRef::Decimal(a), StatValueRef::Decimal(b)) if fits(a) && fits(b))
}

fn search_ord<T: Copy>(
    pages: &[OrderedPage<'_>],
    order: BoundaryOrder,
    pred: &OrdPred<T>,
    mark: &mut impl FnMut(Range<usize>),
    cmp: impl Fn(StatValueRef<'_>, &T) -> Ordering,
) {
    match pred {
        OrdPred::Eq(v) => {
            mark(binary_search_interval(
                pages,
                order,
                SearchBound::Inc(*v),
                SearchBound::Inc(*v),
                &cmp,
            ));
        }
        OrdPred::Range { lower, upper } => {
            let lo = lower.map_or(SearchBound::None, SearchBound::Inc);
            let hi = upper.map_or(SearchBound::None, SearchBound::Inc);
            mark(binary_search_interval(pages, order, lo, hi, &cmp));
        }
        OrdPred::In(set) => {
            for &v in set {
                mark(binary_search_interval(
                    pages,
                    order,
                    SearchBound::Inc(v),
                    SearchBound::Inc(v),
                    &cmp,
                ));
            }
        }
        OrdPred::NotEq(_) | OrdPred::NotIn(_) => unreachable!("filtered by candidate check"),
    }
}

fn search_float<T: Copy>(
    pages: &[OrderedPage<'_>],
    order: BoundaryOrder,
    pred: &FloatPred<T>,
    mark: &mut impl FnMut(Range<usize>),
    cmp: impl Fn(StatValueRef<'_>, &T) -> Ordering,
) {
    match pred {
        FloatPred::Eq(v) => {
            mark(binary_search_interval(
                pages,
                order,
                SearchBound::Inc(*v),
                SearchBound::Inc(*v),
                &cmp,
            ));
        }
        FloatPred::Range { lower, upper } => {
            let lo = match *lower {
                None => SearchBound::None,
                Some((b, true)) => SearchBound::Inc(b),
                Some((b, false)) => SearchBound::Exc(b),
            };
            let hi = match *upper {
                None => SearchBound::None,
                Some((b, true)) => SearchBound::Inc(b),
                Some((b, false)) => SearchBound::Exc(b),
            };
            mark(binary_search_interval(pages, order, lo, hi, &cmp));
        }
        FloatPred::In(set) => {
            for &v in set {
                mark(binary_search_interval(
                    pages,
                    order,
                    SearchBound::Inc(v),
                    SearchBound::Inc(v),
                    &cmp,
                ));
            }
        }
        FloatPred::NotEq(_) | FloatPred::NotIn(_) => unreachable!("filtered by candidate check"),
    }
}

/// Overlapping `O(log P)` two-endpoint binary search over monotonicity-validated
/// non-null pages: returns the exact index range `lo..hi` in `pages` whose
/// `[min, max]` interval can intersect `(lower, upper)`.
fn binary_search_interval<T>(
    pages: &[OrderedPage<'_>],
    order: BoundaryOrder,
    lower: SearchBound<T>,
    upper: SearchBound<T>,
    cmp: impl Fn(StatValueRef<'_>, &T) -> Ordering,
) -> Range<usize> {
    let (lo, hi) = match order {
        BoundaryOrder::ASCENDING => {
            let lo = match &lower {
                SearchBound::None => 0,
                SearchBound::Inc(l) => pages.partition_point(|p| cmp(p.max, l) == Ordering::Less),
                SearchBound::Exc(l) => {
                    pages.partition_point(|p| cmp(p.max, l) != Ordering::Greater)
                }
            };
            let hi = match &upper {
                SearchBound::None => pages.len(),
                SearchBound::Inc(u) => {
                    pages.partition_point(|p| cmp(p.min, u) != Ordering::Greater)
                }
                SearchBound::Exc(u) => pages.partition_point(|p| cmp(p.min, u) == Ordering::Less),
            };
            (lo, hi)
        }
        BoundaryOrder::DESCENDING => {
            let lo = match &upper {
                SearchBound::None => 0,
                SearchBound::Inc(u) => {
                    pages.partition_point(|p| cmp(p.min, u) == Ordering::Greater)
                }
                SearchBound::Exc(u) => pages.partition_point(|p| cmp(p.min, u) != Ordering::Less),
            };
            let hi = match &lower {
                SearchBound::None => pages.len(),
                SearchBound::Inc(l) => pages.partition_point(|p| cmp(p.max, l) != Ordering::Less),
                SearchBound::Exc(l) => {
                    pages.partition_point(|p| cmp(p.max, l) == Ordering::Greater)
                }
            };
            (lo, hi)
        }
        BoundaryOrder::UNORDERED => (0, pages.len()),
    };
    if lo < hi { lo..hi } else { 0..0 }
}
