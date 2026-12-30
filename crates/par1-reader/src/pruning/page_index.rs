//! Linear Parquet page-index pruning (`ColumnIndex` + `OffsetIndex`).
//!
//! Validates each column's `OffsetIndex` and `ColumnIndex` via
//! [`crate::file::validate`] and evaluates active static and dynamic
//! predicates linearly across pages via [`crate::pruning::stats::prune_stats_pred`].

use par1_format::errors::Result;
use par1_format::metadata::{ColumnIndex, FileProperties};
use par1_format::schema::ColumnDescriptor;

use crate::file::footer::RowGroupChunkCache;
use crate::file::validate::{
    ValidatedOffsetIndex, chunk_range, pad_range, validate_column_index, validate_offset_index,
};
use crate::file::{PageIndexProvider, ParquetFile};
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::predicate::PhysicalPredicate;
use crate::pruning::stats::{PruningResult, prune_stats_pred};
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

/// Output of [`prune_pages_with_static_selection`], pairing the pruning outcome
/// with every `OffsetIndex` validated across candidate filter leaves (sorted
/// strictly ascending by leaf index) so fetch planning reuses them without
/// validating a second time, plus an optional `partial_selection` restricting
/// which surviving rows still require residual filter evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PageIndexPruneResult {
    pub(crate) outcome: PageIndexPruning,
    pub(crate) validated_offset_indexes: Vec<(usize, ValidatedOffsetIndex)>,
    /// When `Some(partial)`, every row selected by `outcome` outside `partial`
    /// is statically proven `AllMatched` by every active filter (with no
    /// active dynamic/callback predicates, repeated filter columns, or
    /// missing/invalid column indexes). `None` conservatively treats all
    /// surviving rows as partial.
    pub(crate) partial_selection: Option<RowSelection>,
    /// Total pages across filter columns whose `ColumnIndex` and `OffsetIndex`
    /// were evaluated during page-index pruning.
    pub(crate) pages_evaluated: u64,
    /// Pages eliminated by page-index pruning across evaluated filter columns.
    pub(crate) pages_pruned: u64,
}

impl PageIndexPruneResult {
    fn unchanged() -> Self {
        Self {
            outcome: PageIndexPruning::Unchanged,
            validated_offset_indexes: Vec::new(),
            partial_selection: None,
            pages_evaluated: 0,
            pages_pruned: 0,
        }
    }

    /// Total pages across candidate filter leaves whose `OffsetIndex` passed
    /// validation.
    pub(crate) fn validated_page_count(&self) -> u64 {
        self.validated_offset_indexes
            .iter()
            .map(|(_, oi)| oi.pages.len() as u64)
            .fold(0, u64::saturating_add)
    }
}

/// Prunes pages for `row_group` using the page index attached to `file`.
#[cfg(test)]
pub(crate) fn prune_pages_attached(
    file: &ParquetFile,
    row_group: usize,
    plan: &ScanFilterPlan,
    skip_filter: &[bool],
    initial_selection: Option<&RowSelection>,
    pad_parquet_816: bool,
) -> PageIndexPruning {
    let Some(provider) = file.page_index() else {
        return PageIndexPruning::Unchanged;
    };
    let mut rg_chunks = RowGroupChunkCache::new();
    prune_pages(
        file,
        provider.as_ref(),
        row_group,
        &mut rg_chunks,
        plan,
        skip_filter,
        initial_selection,
        pad_parquet_816,
    )
    .expect("test page index pruning should not fail chunk decoding")
    .outcome
}

/// Test wrapper around [`prune_pages_with_static_selection`] with no separate
/// pre-dynamic selection.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal page-index pruning entry point reusing per-RG chunk cache"
)]
pub(crate) fn prune_pages(
    file: &ParquetFile,
    provider: &dyn PageIndexProvider,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    initial_selection: Option<&RowSelection>,
    pad_parquet_816: bool,
) -> Result<PageIndexPruneResult> {
    prune_pages_with_static_selection(
        file,
        provider,
        row_group,
        rg_chunks,
        compiled_filters,
        skip_filter,
        initial_selection,
        None,
        pad_parquet_816,
    )
}

/// Prunes pages for `row_group` against active static and dynamic filters using
/// `provider` (either attached to [`ParquetFile`] or lazily loaded).
///
/// Missing or invalid page indexes on one column are ignored so other columns
/// continue pruning. Any `OffsetIndex` that passes structural validation is
/// returned in [`PageIndexPruneResult::validated_offset_indexes`] sorted by
/// leaf index.
///
/// When a dynamic virtual filter narrowed `initial_selection`, pass the
/// pre-dynamic selection in `static_initial_selection` so joint elimination
/// with static physical page indexes reports `AllExcluded { by_dynamic: true }`
/// iff static predicates alone still left surviving rows.
#[expect(
    clippy::too_many_arguments,
    reason = "internal page-index pruning entry point reusing per-RG chunk cache"
)]
pub(crate) fn prune_pages_with_static_selection(
    file: &ParquetFile,
    provider: &dyn PageIndexProvider,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    initial_selection: Option<&RowSelection>,
    static_initial_selection: Option<&RowSelection>,
    pad_parquet_816: bool,
) -> Result<PageIndexPruneResult> {
    fn leaf_lt(a: &PhysicalPredicate, b: &PhysicalPredicate) -> bool {
        a.target.leaf < b.target.leaf
    }
    fn leaf_slice(preds: &[PhysicalPredicate], leaf: usize) -> &[PhysicalPredicate] {
        let start = preds.partition_point(|p| p.target.leaf < leaf);
        let end = start + preds[start..].partition_point(|p| p.target.leaf == leaf);
        &preds[start..end]
    }

    let parquet = file.footer_view();
    let Some(rg_meta) = parquet.get_row_group(row_group) else {
        return Ok(PageIndexPruneResult::unchanged());
    };
    let Ok(rg_rows) = usize::try_from(rg_meta.num_rows()) else {
        return Ok(PageIndexPruneResult::unchanged());
    };
    if rg_rows == 0 {
        return Ok(PageIndexPruneResult::unchanged());
    }

    // Group active predicates by Parquet leaf index via sorted Vec slices,
    // distinguishing static predicates from dynamic snapshots so `by_dynamic`
    // is exact.
    let mut all_static: Vec<PhysicalPredicate> = compiled_filters.merged_static(skip_filter);
    par1_ir::sort::sort_by(&mut all_static, leaf_lt);
    let mut all_dynamic: Vec<PhysicalPredicate> =
        compiled_filters.dynamic_snapshots(skip_filter).collect();
    par1_ir::sort::sort_by(&mut all_dynamic, leaf_lt);

    let mut candidate_leaves: Vec<usize> = all_static
        .iter()
        .chain(all_dynamic.iter())
        .map(|p| p.target.leaf)
        .collect();
    par1_ir::sort::sort_usize(&mut candidate_leaves);
    candidate_leaves.dedup();

    if candidate_leaves.is_empty() {
        return Ok(PageIndexPruneResult::unchanged());
    }

    let schema = parquet.schema();
    let file_size = file.file_size();
    let num_cols = rg_meta.num_columns();
    let mut validated_offset_indexes: Vec<(usize, ValidatedOffsetIndex)> = Vec::new();
    let mut combined_sel: Option<RowSelection> = None;
    let mut static_sel: Option<RowSelection> = None;
    let mut partial_sel: Option<RowSelection> = None;
    // Dynamic filters may tighten after pruning, and callback filters are
    // opaque to page metadata, so either disables `AllMatched` tracking.
    let mut all_partial = compiled_filters
        .filters()
        .iter()
        .any(|cf| !cf.is_skipped(skip_filter) && !matches!(cf, CompiledFilter::Predicate { .. }));
    let track_static_separately = !all_dynamic.is_empty() || static_initial_selection.is_some();
    let mut pages_evaluated: u64 = 0;
    let mut pages_skipped: u64 = 0;

    for leaf in candidate_leaves {
        if leaf >= num_cols {
            all_partial = true;
            continue;
        }
        let Some(descr) = schema.columns().get(leaf) else {
            all_partial = true;
            continue;
        };
        if descr.max_rep_level() > 0 {
            all_partial = true;
        }
        let Some(oi) = provider.offset_index(row_group, leaf) else {
            all_partial = true;
            continue;
        };
        let chunk = rg_chunks.get_or_decode(parquet, row_group, leaf)?;
        let Ok(chunk_range) = chunk_range(chunk, file_size) else {
            all_partial = true;
            continue;
        };
        let chunk_range = if pad_parquet_816 {
            pad_range(chunk_range, file_size)
        } else {
            chunk_range
        };
        let Some(validated_oi) = validate_offset_index(&oi, chunk_range, rg_meta.num_rows()) else {
            all_partial = true;
            continue;
        };
        validated_offset_indexes.push((leaf, validated_oi));
        let validated_oi = &validated_offset_indexes
            .last()
            .expect("validated offset index just pushed")
            .1;
        let Some(ci) = provider.column_index(row_group, leaf) else {
            // Partial index graceful degradation: missing index on this leaf
            // never disables pruning on other leaves.
            all_partial = true;
            continue;
        };
        if !validate_column_index(&ci, validated_oi, parquet.properties(), leaf, descr) {
            all_partial = true;
            continue;
        }

        let static_preds = leaf_slice(&all_static, leaf);
        let dynamic_preds = leaf_slice(&all_dynamic, leaf);

        let (keep_static, keep_all, partial_static) = classify_leaf_pages(
            parquet.properties(),
            leaf,
            descr,
            validated_oi,
            &ci,
            static_preds,
            dynamic_preds,
        );

        pages_evaluated = pages_evaluated.saturating_add(keep_all.len() as u64);
        let skipped_here = keep_all.iter().filter(|&&k| !k).count() as u64;
        pages_skipped = pages_skipped.saturating_add(skipped_here);

        let page_ranges = validated_oi.page_row_ranges();
        let col_all_sel = RowSelection::from_page_mask(rg_rows, &page_ranges, &keep_all);
        combined_sel = Some(match combined_sel {
            None => col_all_sel,
            Some(prev) => prev.intersect(&col_all_sel),
        });
        if track_static_separately && !static_preds.is_empty() {
            let col_static_sel = RowSelection::from_page_mask(rg_rows, &page_ranges, &keep_static);
            static_sel = Some(match static_sel {
                None => col_static_sel,
                Some(prev) => prev.intersect(&col_static_sel),
            });
        }
        if !all_partial {
            let col_partial_sel =
                RowSelection::from_page_mask(rg_rows, &page_ranges, &partial_static);
            partial_sel = Some(match partial_sel {
                None => col_partial_sel,
                Some(prev) => prev.union(&col_partial_sel),
            });
        }
    }

    let mut partial_selection = None;
    let outcome = match combined_sel {
        None => PageIndexPruning::Unchanged,
        Some(mut sel) => {
            if let Some(init) = initial_selection {
                sel = init.intersect(&sel);
            }
            if sel.selects_none() {
                let static_eliminated = if !track_static_separately {
                    true
                } else {
                    let static_init = static_initial_selection.or(initial_selection);
                    match (static_sel, static_init) {
                        (Some(s), Some(init)) => !init.intersects(&s),
                        (Some(s), None) => s.selects_none(),
                        (None, Some(init)) => init.selects_none(),
                        (None, None) => false,
                    }
                };
                PageIndexPruning::AllExcluded {
                    by_dynamic: !static_eliminated,
                }
            } else {
                if !all_partial {
                    partial_selection = Some(
                        partial_sel
                            .unwrap_or_else(|| RowSelection::none(rg_rows))
                            .intersect(&sel),
                    );
                }
                PageIndexPruning::Selection {
                    selection: sel,
                    pages_skipped,
                }
            }
        }
    };

    let pages_pruned = match outcome {
        PageIndexPruning::AllExcluded { .. } => pages_evaluated,
        PageIndexPruning::Unchanged | PageIndexPruning::Selection { .. } => pages_skipped,
    };

    Ok(PageIndexPruneResult {
        outcome,
        validated_offset_indexes,
        partial_selection,
        pages_evaluated,
        pages_pruned,
    })
}

/// Evaluates `static_preds` and `dynamic_preds` linearly across one validated
/// column chunk (test wrapper preserving the original tuple shape).
#[cfg(test)]
pub(super) fn prune_leaf_pages(
    file_meta: &FileProperties,
    leaf: usize,
    descr: &ColumnDescriptor,
    validated_oi: &ValidatedOffsetIndex,
    ci: &ColumnIndex,
    static_preds: &[PhysicalPredicate],
    dynamic_preds: &[PhysicalPredicate],
) -> (Vec<bool>, Vec<bool>) {
    let (keep_static, keep_all, _) = classify_leaf_pages(
        file_meta,
        leaf,
        descr,
        validated_oi,
        ci,
        static_preds,
        dynamic_preds,
    );
    (keep_static, keep_all)
}

/// Evaluates `static_preds` and `dynamic_preds` linearly across one validated
/// column chunk, returning `(keep_static, keep_all, partial_static)`.
///
/// `partial_static[i]` is `true` iff page `i` survives `static_preds` and at
/// least one predicate in `static_preds` evaluated to [`PruningResult::Partial`].
fn classify_leaf_pages(
    file_meta: &FileProperties,
    leaf: usize,
    descr: &ColumnDescriptor,
    validated_oi: &ValidatedOffsetIndex,
    ci: &ColumnIndex,
    static_preds: &[PhysicalPredicate],
    dynamic_preds: &[PhysicalPredicate],
) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
    let num_pages = validated_oi.pages.len();
    let mut keep_static = vec![true; num_pages];
    let mut keep_all = vec![true; num_pages];
    let mut partial_static = vec![false; num_pages];

    for (page_idx, page) in validated_oi.pages.iter().enumerate() {
        let page_value_count = (descr.max_rep_level() == 0).then_some(page.row_count as u64);
        let resolved = resolve_page_stats(file_meta, leaf, descr, ci, page_idx, page_value_count);
        for pred in static_preds {
            match prune_stats_pred(pred, &resolved) {
                PruningResult::AllExcluded => {
                    keep_static[page_idx] = false;
                    keep_all[page_idx] = false;
                    partial_static[page_idx] = false;
                    break;
                }
                PruningResult::AllMatched => {}
                PruningResult::Partial => {
                    partial_static[page_idx] = true;
                }
            }
        }
        if keep_all[page_idx] {
            for pred in dynamic_preds {
                if prune_stats_pred(pred, &resolved) == PruningResult::AllExcluded {
                    keep_all[page_idx] = false;
                    break;
                }
            }
        }
    }

    (keep_static, keep_all, partial_static)
}
