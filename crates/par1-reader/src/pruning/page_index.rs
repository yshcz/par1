//! Linear Parquet page-index pruning (`ColumnIndex` + `OffsetIndex`).
//!
//! Validates each column's `OffsetIndex` and `ColumnIndex` via
//! [`crate::metadata::validate`], evaluates active predicates page-by-page
//! using the same trust and 3-value rules as row-group statistics pruning, and
//! intersects surviving page selections across columns with partial-index
//! graceful degradation.

use std::collections::BTreeMap;

use crate::filter::compile::{CompiledColumnPredicate, CompiledFilter, CompiledFilters};
use crate::metadata::validate::{chunk_byte_range, validate_column_index, validate_offset_index};
use crate::metadata::{PageIndexProvider, ReaderMetadata};
use crate::pruning::stats::{PruningResult, eval_stats_predicate};
use crate::pruning::trust::resolve_page_stats;
use crate::selection::RowSelection;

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
    let mut dynamic_by_leaf: BTreeMap<usize, Vec<CompiledColumnPredicate>> = BTreeMap::new();

    for cf in compiled_filters.filters() {
        if skip_filter.get(cf.id()).copied().unwrap_or(false) {
            continue;
        }
        match cf {
            CompiledFilter::Column { compiled, .. } => {
                let entry = static_by_leaf.entry(compiled.target.leaf).or_default();
                if let Some(last) = entry.last_mut()
                    && let Some(merged) = last.intersect(compiled)
                {
                    *last = merged;
                } else {
                    entry.push(compiled.clone());
                }
            }
            CompiledFilter::DynamicColumn { target, source, .. } => {
                if let Some(pred) = source.current()
                    && let Ok(Some(compiled)) = cf.compile_dynamic_snapshot(Some(&pred))
                {
                    dynamic_by_leaf
                        .entry(target.leaf)
                        .or_default()
                        .push(compiled);
                }
            }
            CompiledFilter::ColumnEval { .. } | CompiledFilter::Batch { .. } => {}
        }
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
        let Some(chunk_range) = chunk_byte_range(chunk, file_size, pad_parquet_816) else {
            continue;
        };
        let Some(validated_oi) = validate_offset_index(&oi, chunk_range, rg_meta.num_rows) else {
            continue;
        };
        if !validate_column_index(&ci, &validated_oi, &parquet.file_metadata, leaf, descr) {
            continue;
        }

        let num_pages = validated_oi.pages.len();
        let static_preds = static_by_leaf.get(&leaf).map(Vec::as_slice).unwrap_or(&[]);
        let dynamic_preds = dynamic_by_leaf.get(&leaf).map(Vec::as_slice).unwrap_or(&[]);

        let mut keep_static = vec![true; num_pages];
        let mut keep_all = vec![true; num_pages];

        // Safe linear scan across every page of this column chunk.
        for (page_idx, page) in validated_oi.pages.iter().enumerate() {
            let page_value_count = (descr.max_rep_level() == 0).then_some(page.row_count as u64);
            let resolved = resolve_page_stats(
                &parquet.file_metadata,
                leaf,
                descr,
                &ci,
                page_idx,
                page_value_count,
            );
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
