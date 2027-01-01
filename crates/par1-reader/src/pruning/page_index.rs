//! Linear Parquet page-index pruning (`ColumnIndex` + `OffsetIndex`).
//!
//! Validates each column's `OffsetIndex` and `ColumnIndex` via
//! [`crate::file::validate`], evaluates active single-column static and dynamic
//! predicates linearly across pages via [`crate::pruning::stats::prune_stats_pred`],
//! and evaluates compound [`CompiledFilter::Expr`] trees with three-valued
//! [`TruthSet`] intervals across aligned page boundaries.

use std::ops::Range;

use par1_format::errors::Result;
use par1_format::metadata::{ColumnIndex, FileProperties};
use par1_format::schema::ColumnDescriptor;

use crate::file::footer::RowGroupChunkCache;
use crate::file::page_index::SharedPageIndex;
use crate::file::validate::{
    ValidatedOffsetIndex, chunk_range, pad_range, validate_column_index, validate_offset_index,
};
use crate::file::{PageIndexProvider, ParquetFile};
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::optimize::{
    BoundExprLeaf, BoundExprNode, ResidualExpr, collect_page_index_leaves,
};
use crate::filter::predicate::{
    OrdPredicate, PhysicalPredicate, PhysicalPredicateKind, VirtualPredicate, VirtualPredicateKind,
};
use crate::filter::truth::TruthSet;
use crate::pruning::stats::{PruneDecision, prune_stats_pred, truth_set_stats_pred};
use crate::pruning::trust::{ResolvedStats, resolve_page_stats};
use crate::pruning::virtual_cols::{VirtualPredEval, eval_virtual_pred_on_rg};
use crate::selection::RowSelection;
use crate::settings::VirtualColumnKind;

/// Maximum aligned row intervals evaluated per compound `CompiledFilter::Expr`
/// during page-index pruning before falling back to implied single-column
/// predicates.
const MAX_EXPR_PAGE_INTERVALS: usize = 4_096;

/// Outcome of evaluating active filters against a row group's page indexes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PagePruneDecision {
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
#[derive(Debug, Clone)]
pub(crate) struct PagePruneOutcome {
    pub(crate) outcome: PagePruneDecision,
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

impl PagePruneOutcome {
    fn unchanged() -> Self {
        Self {
            outcome: PagePruneDecision::Unchanged,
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
) -> PagePruneDecision {
    let Some(provider) = file.page_index() else {
        return PagePruneDecision::Unchanged;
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
) -> Result<PagePruneOutcome> {
    prune_pages_with_static_selection(
        file,
        provider,
        row_group,
        rg_chunks,
        compiled_filters,
        skip_filter,
        &[],
        initial_selection,
        None,
        None,
        pad_parquet_816,
    )
}

/// Validated per-leaf page index state cached once per candidate leaf during
/// [`prune_pages_with_static_selection`].
struct ValidatedLeafIndex {
    leaf: usize,
    /// Index into `validated_offset_indexes`.
    oi_idx: usize,
    ci: SharedPageIndex<ColumnIndex>,
    /// Whether this leaf already had its pages counted by single-column
    /// `Pred`/`Dynamic` evaluation.
    counted_by_pred: bool,
    /// Whether this leaf participated in at least one evaluated `Expr` or
    /// fallback implied predicate.
    used_by_expr: bool,
}

/// Prunes pages for `row_group` against active static, dynamic, and compound
/// expression filters using `provider` (either attached to [`ParquetFile`] or
/// lazily loaded).
///
/// Missing or invalid page indexes on one column are ignored so other columns
/// continue pruning. Any `OffsetIndex` that passes structural validation is
/// returned in [`PagePruneOutcome::validated_offset_indexes`] sorted by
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
    residual_exprs: &[Option<ResidualExpr>],
    initial_selection: Option<&RowSelection>,
    static_initial_selection: Option<&RowSelection>,
    rg_virtual: Option<(i64, usize)>,
    pad_parquet_816: bool,
) -> Result<PagePruneOutcome> {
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
        return Ok(PagePruneOutcome::unchanged());
    };
    let Ok(rg_rows) = usize::try_from(rg_meta.num_rows()) else {
        return Ok(PagePruneOutcome::unchanged());
    };
    if rg_rows == 0 {
        return Ok(PagePruneOutcome::unchanged());
    }

    let mut all_static: Vec<PhysicalPredicate> = compiled_filters.merged_static(skip_filter);
    par1_ir::sort::sort_by(&mut all_static, leaf_lt);
    let mut all_dynamic: Vec<PhysicalPredicate> =
        compiled_filters.dynamic_snapshots(skip_filter).collect();
    par1_ir::sort::sort_by(&mut all_dynamic, leaf_lt);

    let mut active_exprs: Vec<(&BoundExprNode, &[PhysicalPredicate])> = Vec::new();
    let mut candidate_leaves: Vec<usize> = all_static
        .iter()
        .chain(all_dynamic.iter())
        .map(|p| p.target.leaf)
        .collect();
    for prog in compiled_filters.filters() {
        if prog.is_skipped(skip_filter) {
            continue;
        }
        if let CompiledFilter::Expr {
            id,
            expr: compiled_expr,
            ..
        } = prog
        {
            let state = residual_exprs.get(*id).and_then(Option::as_ref);
            let root = state.map_or_else(|| compiled_expr.root(), ResidualExpr::simplified);
            let implied = state.map_or_else(
                || compiled_expr.implied_preds(),
                ResidualExpr::implied_preds,
            );
            collect_page_index_leaves(root, &mut candidate_leaves);
            active_exprs.push((root, implied));
        }
    }
    par1_ir::sort::sort_usize(&mut candidate_leaves);
    candidate_leaves.dedup();

    if candidate_leaves.is_empty() && active_exprs.is_empty() {
        return Ok(PagePruneOutcome::unchanged());
    }

    let schema = parquet.schema();
    let file_size = file.file_size();
    let num_cols = rg_meta.num_columns();
    let mut validated_offset_indexes: Vec<(usize, ValidatedOffsetIndex)> = Vec::new();
    let mut validated_leaves: Vec<ValidatedLeafIndex> = Vec::new();
    let mut combined_sel: Option<RowSelection> = None;
    let mut static_sel: Option<RowSelection> = None;
    let mut partial_sel: Option<RowSelection> = None;
    // Dynamic filters may tighten after pruning, and callback filters are
    // opaque to page metadata, so either disables `AllMatched` tracking.
    // Both `CompiledFilter::Predicate` and `CompiledFilter::Expr` track exact `partial_sel`.
    let mut all_partial = compiled_filters.filters().iter().any(|cf| {
        !cf.is_skipped(skip_filter)
            && !matches!(
                cf,
                CompiledFilter::Predicate { .. } | CompiledFilter::Expr { .. }
            )
    });
    let track_static_separately = !all_dynamic.is_empty() || static_initial_selection.is_some();
    let mut pages_evaluated: u64 = 0;
    let mut pages_skipped: u64 = 0;

    for leaf in candidate_leaves {
        let static_preds = leaf_slice(&all_static, leaf);
        let dynamic_preds = leaf_slice(&all_dynamic, leaf);
        let has_pred_or_dyn = !static_preds.is_empty() || !dynamic_preds.is_empty();

        if leaf >= num_cols {
            if has_pred_or_dyn {
                all_partial = true;
            }
            continue;
        }
        let Some(descr) = schema.columns().get(leaf) else {
            if has_pred_or_dyn {
                all_partial = true;
            }
            continue;
        };
        if has_pred_or_dyn && descr.max_rep_level() > 0 {
            all_partial = true;
        }
        let Some(oi) = provider.offset_index(row_group, leaf) else {
            if has_pred_or_dyn {
                all_partial = true;
            }
            continue;
        };
        let chunk = rg_chunks.get_or_decode(parquet, row_group, leaf)?;
        let Ok(chunk_range) = chunk_range(chunk, file_size) else {
            if has_pred_or_dyn {
                all_partial = true;
            }
            continue;
        };
        let chunk_range = if pad_parquet_816 {
            pad_range(chunk_range, file_size)
        } else {
            chunk_range
        };
        let Some(validated_oi) = validate_offset_index(&oi, chunk_range, rg_meta.num_rows()) else {
            if has_pred_or_dyn {
                all_partial = true;
            }
            continue;
        };
        let oi_idx = validated_offset_indexes.len();
        validated_offset_indexes.push((leaf, validated_oi));
        let validated_oi = &validated_offset_indexes[oi_idx].1;
        let Some(ci) = provider.column_index(row_group, leaf) else {
            // Partial index graceful degradation: missing index on this leaf
            // never disables pruning on other leaves.
            if has_pred_or_dyn {
                all_partial = true;
            }
            continue;
        };
        if !validate_column_index(&ci, validated_oi, parquet.properties(), leaf, descr) {
            if has_pred_or_dyn {
                all_partial = true;
            }
            continue;
        }

        if has_pred_or_dyn {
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
                let col_static_sel =
                    RowSelection::from_page_mask(rg_rows, &page_ranges, &keep_static);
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

        validated_leaves.push(ValidatedLeafIndex {
            leaf,
            oi_idx,
            ci,
            counted_by_pred: has_pred_or_dyn,
            used_by_expr: false,
        });
    }

    // Evaluate active compound `CompiledFilter::Expr` trees with three-valued
    // `TruthSet` intervals across aligned page boundaries.
    for (root, implied_preds) in active_exprs {
        match eval_expr_page_intervals(
            root,
            parquet.properties(),
            schema,
            row_group,
            rg_rows,
            rg_virtual,
            &validated_offset_indexes,
            &mut validated_leaves,
        ) {
            ExprPageEval::Evaluated { keep, partial } => {
                combined_sel = Some(match combined_sel {
                    None => keep.clone(),
                    Some(prev) => prev.intersect(&keep),
                });
                if track_static_separately {
                    static_sel = Some(match static_sel {
                        None => keep,
                        Some(prev) => prev.intersect(&keep),
                    });
                }
                if !all_partial {
                    partial_sel = Some(match partial_sel {
                        None => partial,
                        Some(prev) => prev.union(&partial),
                    });
                }
            }
            ExprPageEval::NoMetadata => {
                all_partial = true;
            }
            ExprPageEval::FallbackToImplied => {
                all_partial = true;
                for pred in implied_preds {
                    let Ok(pos) =
                        validated_leaves.binary_search_by_key(&pred.target.leaf, |v| v.leaf)
                    else {
                        continue;
                    };
                    let vleaf = &mut validated_leaves[pos];
                    let Some(descr) = schema.columns().get(vleaf.leaf) else {
                        continue;
                    };
                    vleaf.used_by_expr = true;
                    let validated_oi = &validated_offset_indexes[vleaf.oi_idx].1;
                    let (keep_static, _, _) = classify_leaf_pages(
                        parquet.properties(),
                        vleaf.leaf,
                        descr,
                        validated_oi,
                        &vleaf.ci,
                        std::slice::from_ref(pred),
                        &[],
                    );
                    let page_ranges = validated_oi.page_row_ranges();
                    let col_sel = RowSelection::from_page_mask(rg_rows, &page_ranges, &keep_static);
                    combined_sel = Some(match combined_sel {
                        None => col_sel.clone(),
                        Some(prev) => prev.intersect(&col_sel),
                    });
                    if track_static_separately {
                        static_sel = Some(match static_sel {
                            None => col_sel,
                            Some(prev) => prev.intersect(&col_sel),
                        });
                    }
                }
            }
        }
    }

    // Account page metrics for expr-only leaves (leaves not already counted by
    // single-column `Pred`/`Dynamic` evaluation).
    if let Some(sel) = &combined_sel {
        for vleaf in &validated_leaves {
            if !vleaf.counted_by_pred && vleaf.used_by_expr {
                let oi = &validated_offset_indexes[vleaf.oi_idx].1;
                pages_evaluated = pages_evaluated.saturating_add(oi.pages.len() as u64);
                let pruned_here = oi
                    .pages
                    .iter()
                    .filter(|p| {
                        let start = p.first_row_index;
                        let end = start.saturating_add(p.row_count).min(rg_rows);
                        start >= end || !sel.any_selected_in(start..end)
                    })
                    .count() as u64;
                pages_skipped = pages_skipped.saturating_add(pruned_here);
            }
        }
    }

    let mut partial_selection = None;
    let outcome = match combined_sel {
        None => PagePruneDecision::Unchanged,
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
                PagePruneDecision::AllExcluded {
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
                PagePruneDecision::Selection {
                    selection: sel,
                    pages_skipped,
                }
            }
        }
    };

    let pages_pruned = match outcome {
        PagePruneDecision::AllExcluded { .. } => pages_evaluated,
        PagePruneDecision::Unchanged | PagePruneDecision::Selection { .. } => pages_skipped,
    };

    Ok(PagePruneOutcome {
        outcome,
        validated_offset_indexes,
        partial_selection,
        pages_evaluated,
        pages_pruned,
    })
}

#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
enum ExprPageEval {
    FallbackToImplied,
    NoMetadata,
    Evaluated {
        keep: RowSelection,
        partial: RowSelection,
    },
}

/// Evaluates `root` over aligned page and virtual-row intervals using
/// three-valued [`TruthSet`] algebra.
#[expect(
    clippy::too_many_arguments,
    reason = "internal interval evaluator sharing validated page indexes across leaves"
)]
fn eval_expr_page_intervals(
    root: &BoundExprNode,
    file_meta: &FileProperties,
    schema: &par1_format::schema::SchemaDescriptor,
    row_group: usize,
    rg_rows: usize,
    rg_virtual: Option<(i64, usize)>,
    validated_offset_indexes: &[(usize, ValidatedOffsetIndex)],
    validated_leaves: &mut [ValidatedLeafIndex],
) -> ExprPageEval {
    enum EvalOp {
        Literal(TruthSet),
        Leaf(usize),
        Not,
        And(usize),
        Or(usize),
    }

    enum CompiledPageLeaf<'a> {
        Indexed {
            slot: usize,
            page_truths: Vec<TruthSet>,
            fallback: TruthSet,
        },
        Constant(TruthSet),
        Virtual(&'a VirtualPredicate),
    }

    // 1. Collect distinct validated leaves referenced by `root` and flatten
    //    `root` into post-order RPN bytecode iteratively.
    let mut distinct_vleaf_positions: Vec<usize> = Vec::new();
    let mut raw_leaves: Vec<&BoundExprLeaf> = Vec::new();
    let mut ops: Vec<EvalOp> = Vec::new();
    {
        enum Frame<'a> {
            Enter(&'a BoundExprNode),
            EmitNot,
            EmitAnd(usize),
            EmitOr(usize),
        }
        let mut work = vec![Frame::Enter(root)];
        while let Some(frame) = work.pop() {
            match frame {
                Frame::Enter(node) => match node {
                    BoundExprNode::Literal(v) => {
                        ops.push(EvalOp::Literal(TruthSet::from_literal(*v)))
                    }
                    BoundExprNode::Not(inner) => {
                        work.push(Frame::EmitNot);
                        work.push(Frame::Enter(inner));
                    }
                    BoundExprNode::And(children) => {
                        work.push(Frame::EmitAnd(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter(child));
                        }
                    }
                    BoundExprNode::Or(children) => {
                        work.push(Frame::EmitOr(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter(child));
                        }
                    }
                    BoundExprNode::Leaf(leaf) => {
                        let leaf_ref = leaf.as_ref();
                        let idx = raw_leaves.len();
                        raw_leaves.push(leaf_ref);
                        ops.push(EvalOp::Leaf(idx));
                        match leaf_ref {
                            BoundExprLeaf::Physical { pred, .. } => {
                                if !matches!(
                                    pred.kind,
                                    PhysicalPredicateKind::AlwaysTrue
                                        | PhysicalPredicateKind::AlwaysFalse
                                ) && let Ok(pos) = validated_leaves
                                    .binary_search_by_key(&pred.target.leaf, |v| v.leaf)
                                {
                                    distinct_vleaf_positions.push(pos);
                                }
                            }
                            BoundExprLeaf::Group {
                                anchor_leaf,
                                is_struct: true,
                                is_null_pred,
                                null_allowed,
                                ..
                            } if !*null_allowed || *is_null_pred => {
                                if schema
                                    .columns()
                                    .get(*anchor_leaf)
                                    .is_some_and(|d| d.max_rep_level() == 0)
                                    && let Ok(pos) = validated_leaves
                                        .binary_search_by_key(anchor_leaf, |v| v.leaf)
                                {
                                    distinct_vleaf_positions.push(pos);
                                }
                            }
                            BoundExprLeaf::Group { .. } | BoundExprLeaf::Virtual { .. } => {}
                        }
                    }
                },
                Frame::EmitNot => ops.push(EvalOp::Not),
                Frame::EmitAnd(n) => ops.push(EvalOp::And(n)),
                Frame::EmitOr(n) => ops.push(EvalOp::Or(n)),
            }
        }
    }

    par1_ir::sort::sort_usize(&mut distinct_vleaf_positions);
    distinct_vleaf_positions.dedup();

    // 2. Collect sorted unique interval boundaries across indexed leaves and
    //    virtual row-number predicates.
    let mut boundaries: Vec<usize> = Vec::with_capacity(16);
    boundaries.push(0);
    boundaries.push(rg_rows);
    for &pos in &distinct_vleaf_positions {
        let oi = &validated_offset_indexes[validated_leaves[pos].oi_idx].1;
        for page in &oi.pages {
            let start = page.first_row_index.min(rg_rows);
            let end = page
                .first_row_index
                .saturating_add(page.row_count)
                .min(rg_rows);
            boundaries.push(start);
            boundaries.push(end);
        }
    }
    let mut has_virtual_leaf = false;
    if let Some((file_row_offset, _)) = rg_virtual {
        for leaf in &raw_leaves {
            if let BoundExprLeaf::Virtual { pred, .. } = leaf {
                has_virtual_leaf = true;
                push_virtual_boundaries(pred, file_row_offset, rg_rows, &mut boundaries);
            }
        }
    }
    if distinct_vleaf_positions.is_empty() && !has_virtual_leaf {
        return ExprPageEval::NoMetadata;
    }

    par1_ir::sort::sort_usize(&mut boundaries);
    boundaries.dedup();
    let num_intervals = boundaries.len().saturating_sub(1);
    if num_intervals == 0 {
        return ExprPageEval::NoMetadata;
    }
    if num_intervals > MAX_EXPR_PAGE_INTERVALS {
        return ExprPageEval::FallbackToImplied;
    }

    // 3. Precompute resolved page statistics ONCE per distinct indexed leaf.
    let mut resolved_per_slot: Vec<Vec<ResolvedStats>> =
        Vec::with_capacity(distinct_vleaf_positions.len());
    for &pos in &distinct_vleaf_positions {
        let vleaf = &validated_leaves[pos];
        let oi = &validated_offset_indexes[vleaf.oi_idx].1;
        let descr = schema.column(vleaf.leaf);
        let non_repeated = descr.max_rep_level() == 0;
        let mut pages = Vec::with_capacity(oi.pages.len());
        for (page_idx, page) in oi.pages.iter().enumerate() {
            let page_value_count = non_repeated.then_some(page.row_count as u64);
            pages.push(resolve_page_stats(
                file_meta,
                vleaf.leaf,
                descr,
                &vleaf.ci,
                page_idx,
                page_value_count,
            ));
        }
        resolved_per_slot.push(pages);
    }

    // 4. Precompute per-leaf-predicate page `TruthSet`s once.
    let mut compiled_leaves: Vec<CompiledPageLeaf<'_>> = Vec::with_capacity(raw_leaves.len());
    for leaf in raw_leaves {
        match leaf {
            BoundExprLeaf::Physical {
                pred,
                is_two_valued,
                ..
            } => {
                let fallback = if *is_two_valued {
                    TruthSet::TRUE_OR_FALSE
                } else {
                    TruthSet::ALL
                };
                match &pred.kind {
                    PhysicalPredicateKind::AlwaysTrue => {
                        compiled_leaves.push(CompiledPageLeaf::Constant(TruthSet::TRUE));
                    }
                    PhysicalPredicateKind::AlwaysFalse => {
                        compiled_leaves.push(CompiledPageLeaf::Constant(if *is_two_valued {
                            TruthSet::FALSE
                        } else {
                            TruthSet::FALSE_OR_UNKNOWN
                        }));
                    }
                    _ => {
                        if let Ok(pos) =
                            validated_leaves.binary_search_by_key(&pred.target.leaf, |v| v.leaf)
                            && let Ok(slot) = distinct_vleaf_positions.binary_search(&pos)
                        {
                            let page_truths = resolved_per_slot[slot]
                                .iter()
                                .map(|resolved| {
                                    truth_set_stats_pred(pred, *is_two_valued, resolved)
                                })
                                .collect();
                            compiled_leaves.push(CompiledPageLeaf::Indexed {
                                slot,
                                page_truths,
                                fallback,
                            });
                        } else {
                            compiled_leaves.push(CompiledPageLeaf::Constant(fallback));
                        }
                    }
                }
            }
            BoundExprLeaf::Group {
                anchor_leaf,
                is_struct,
                is_null_pred,
                null_allowed,
                ..
            } => {
                if *null_allowed && !*is_null_pred {
                    compiled_leaves.push(CompiledPageLeaf::Constant(TruthSet::TRUE));
                } else if *is_struct
                    && schema
                        .columns()
                        .get(*anchor_leaf)
                        .is_some_and(|d| d.max_rep_level() == 0)
                    && let Ok(pos) = validated_leaves.binary_search_by_key(anchor_leaf, |v| v.leaf)
                    && let Ok(slot) = distinct_vleaf_positions.binary_search(&pos)
                {
                    let page_truths = resolved_per_slot[slot]
                        .iter()
                        .map(|resolved| {
                            if resolved.null_count == Some(0) {
                                if *is_null_pred {
                                    TruthSet::FALSE
                                } else {
                                    TruthSet::TRUE
                                }
                            } else {
                                TruthSet::TRUE_OR_FALSE
                            }
                        })
                        .collect();
                    compiled_leaves.push(CompiledPageLeaf::Indexed {
                        slot,
                        page_truths,
                        fallback: TruthSet::TRUE_OR_FALSE,
                    });
                } else {
                    compiled_leaves.push(CompiledPageLeaf::Constant(TruthSet::TRUE_OR_FALSE));
                }
            }
            BoundExprLeaf::Virtual { pred, .. } => {
                if rg_virtual.is_some() {
                    compiled_leaves.push(CompiledPageLeaf::Virtual(pred));
                } else {
                    compiled_leaves.push(CompiledPageLeaf::Constant(TruthSet::TRUE_OR_FALSE));
                }
            }
        }
    }

    // 5. Monotonic cursor sweep over aligned intervals reusing a single scratch stack.
    let mut cursors = vec![0usize; distinct_vleaf_positions.len()];
    let mut vals: Vec<TruthSet> = Vec::with_capacity(16);
    let mut keep_ranges: Vec<Range<usize>> = Vec::new();
    let mut partial_ranges: Vec<Range<usize>> = Vec::new();
    let mut any_excluded = false;
    let mut any_definite_true = false;

    for pair in boundaries.windows(2) {
        let start = pair[0];
        let end = pair[1];
        if start >= end {
            continue;
        }
        for (slot, &pos) in distinct_vleaf_positions.iter().enumerate() {
            let oi = &validated_offset_indexes[validated_leaves[pos].oi_idx].1;
            let cur = &mut cursors[slot];
            while *cur < oi.pages.len()
                && oi.pages[*cur]
                    .first_row_index
                    .saturating_add(oi.pages[*cur].row_count)
                    <= start
            {
                *cur += 1;
            }
        }

        vals.clear();
        for op in &ops {
            match *op {
                EvalOp::Literal(t) => vals.push(t),
                EvalOp::Leaf(idx) => {
                    let t = match &compiled_leaves[idx] {
                        CompiledPageLeaf::Constant(c) => *c,
                        CompiledPageLeaf::Indexed {
                            slot,
                            page_truths,
                            fallback,
                        } => {
                            let cur = cursors[*slot];
                            let pos = distinct_vleaf_positions[*slot];
                            let oi = &validated_offset_indexes[validated_leaves[pos].oi_idx].1;
                            if let Some(page) = oi.pages.get(cur)
                                && page.first_row_index <= start
                                && end <= page.first_row_index.saturating_add(page.row_count)
                            {
                                page_truths[cur]
                            } else {
                                *fallback
                            }
                        }
                        CompiledPageLeaf::Virtual(pred) => {
                            let Some((file_row_offset, _)) = rg_virtual else {
                                unreachable!("Virtual only emitted when rg_virtual is Some");
                            };
                            eval_virtual_pred_on_interval(
                                pred,
                                row_group,
                                file_row_offset,
                                start,
                                end,
                            )
                        }
                    };
                    vals.push(t);
                }
                EvalOp::Not => {
                    let t = vals.pop().expect("Not expects operand").not();
                    vals.push(t);
                }
                EvalOp::And(n) => {
                    let split = vals.len() - n;
                    let mut acc = TruthSet::TRUE;
                    for t in vals.drain(split..) {
                        acc = acc.and(t);
                    }
                    vals.push(acc);
                }
                EvalOp::Or(n) => {
                    let split = vals.len() - n;
                    let mut acc = TruthSet::FALSE;
                    for t in vals.drain(split..) {
                        acc = acc.or(t);
                    }
                    vals.push(acc);
                }
            }
        }

        let root_truth = vals.pop().expect("interval eval produces root");
        if !root_truth.may_be_true() {
            any_excluded = true;
            continue;
        }
        let definite_true = root_truth.is_definitely_true();
        push_coalesced_range(&mut keep_ranges, start..end);
        if definite_true {
            any_definite_true = true;
        } else {
            push_coalesced_range(&mut partial_ranges, start..end);
        }
    }

    // If no physical page index existed and virtual evaluation neither excluded
    // nor proved definite matches, report NoMetadata so pure-virtual exprs
    // without page indexes preserve `PagePruneDecision::Unchanged`.
    if distinct_vleaf_positions.is_empty() && !any_excluded && !any_definite_true {
        return ExprPageEval::NoMetadata;
    }

    for &pos in &distinct_vleaf_positions {
        validated_leaves[pos].used_by_expr = true;
    }

    ExprPageEval::Evaluated {
        keep: RowSelection::from_normalized_ranges(rg_rows, keep_ranges),
        partial: RowSelection::from_normalized_ranges(rg_rows, partial_ranges),
    }
}

#[inline]
fn push_coalesced_range(out: &mut Vec<Range<usize>>, range: Range<usize>) {
    if let Some(last) = out.last_mut()
        && last.end == range.start
    {
        last.end = range.end;
    } else {
        out.push(range);
    }
}

fn eval_virtual_pred_on_interval(
    pred: &VirtualPredicate,
    row_group: usize,
    file_row_offset: i64,
    start: usize,
    end: usize,
) -> TruthSet {
    let len = end.saturating_sub(start);
    if len == 0 {
        return TruthSet::TRUE;
    }
    let Ok(start_i64) = i64::try_from(start) else {
        return TruthSet::TRUE_OR_FALSE;
    };
    let Some(interval_offset) = file_row_offset.checked_add(start_i64) else {
        return TruthSet::TRUE_OR_FALSE;
    };
    match eval_virtual_pred_on_rg(pred, row_group, interval_offset, len) {
        VirtualPredEval::AllMatched => TruthSet::TRUE,
        VirtualPredEval::AllExcluded => TruthSet::FALSE,
        VirtualPredEval::Exact(_) => TruthSet::TRUE_OR_FALSE,
    }
}

fn push_virtual_boundaries(
    pred: &VirtualPredicate,
    file_row_offset: i64,
    rg_rows: usize,
    boundaries: &mut Vec<usize>,
) {
    let VirtualColumnKind::RowNumber { offset } = pred.target else {
        return;
    };
    let VirtualPredicateKind::Ord(ord) = &pred.kind else {
        return;
    };
    let rg_min = i128::from(offset) + i128::from(file_row_offset);
    let rg_max = rg_min + i128::from(rg_rows as u64) - 1;
    let push_point = |v: i128, boundaries: &mut Vec<usize>| {
        if v >= rg_min && v <= rg_max {
            let local = (v - rg_min) as usize;
            boundaries.push(local);
            boundaries.push(local + 1);
        }
    };
    match ord {
        OrdPredicate::Eq(v) | OrdPredicate::NotEq(v) => push_point(i128::from(*v), boundaries),
        OrdPredicate::Range { lower, upper } => {
            let lo = lower.map_or(rg_min, |l| i128::from(l).max(rg_min));
            let hi = upper.map_or(rg_max, |u| i128::from(u).min(rg_max));
            if lo <= hi {
                boundaries.push((lo - rg_min) as usize);
                boundaries.push((hi - rg_min) as usize + 1);
            }
        }
        OrdPredicate::In(sorted) | OrdPredicate::NotIn(sorted) => {
            if rg_min <= i128::from(i64::MAX) && rg_max >= i128::from(i64::MIN) {
                let lo_i64 = rg_min.max(i128::from(i64::MIN)) as i64;
                let hi_i64 = rg_max.min(i128::from(i64::MAX)) as i64;
                let lo_idx = sorted.partition_point(|&v| v < lo_i64);
                let hi_idx = lo_idx + sorted[lo_idx..].partition_point(|&v| v <= hi_i64);
                let hits = &sorted[lo_idx..hi_idx];
                if hits.len() <= 64 {
                    for &v in hits {
                        push_point(i128::from(v), boundaries);
                    }
                }
            }
        }
    }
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
/// least one predicate in `static_preds` evaluated to [`PruneDecision::MayMatch`].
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
                PruneDecision::NoMatch => {
                    keep_static[page_idx] = false;
                    keep_all[page_idx] = false;
                    partial_static[page_idx] = false;
                    break;
                }
                PruneDecision::AllMatch => {}
                PruneDecision::MayMatch => {
                    partial_static[page_idx] = true;
                }
            }
        }
        if keep_all[page_idx] {
            for pred in dynamic_preds {
                if prune_stats_pred(pred, &resolved) == PruneDecision::NoMatch {
                    keep_all[page_idx] = false;
                    break;
                }
            }
        }
    }

    (keep_static, keep_all, partial_static)
}
