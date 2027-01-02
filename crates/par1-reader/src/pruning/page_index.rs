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
    BoundExprLeaf, BoundExprNode, IntervalLeafSpecialize, ResidualExpr,
    collect_expr_physical_leaves, collect_page_index_leaves, specialize_expr_for_interval,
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

/// Maximum distinct simplified residual expression variants compiled per
/// `CompiledFilter::Expr` within one row group before falling back to the single
/// row-group plan.
const MAX_EXPR_INTERVAL_VARIANTS: usize = 16;

/// Maximum coalesced interval spans retained per `CompiledFilter::Expr` within one
/// row group before falling back to the single row-group plan.
const MAX_EXPR_INTERVAL_SPANS: usize = 256;

/// Action selected for one row span of a compound [`CompiledFilter::Expr`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntervalAction {
    /// Every row in this span is statically proven `TRUE` for this expression.
    AcceptAll,
    /// Evaluate using the row group's full (or RG-specialized) plan.
    EvaluateFull,
    /// Evaluate using the deduplicated residual variant at this index.
    EvaluateResidual(u16),
}

/// One contiguous row-group-local span `[start, end)` sharing an interval
/// variant for a compound [`CompiledFilter::Expr`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IntervalSpan {
    pub(crate) range: Range<usize>,
    pub(crate) variant: IntervalAction,
}

/// Deduplicated per-interval simplified residual states for one active
/// [`CompiledFilter::Expr`], retained only when dead branches skip at least one
/// page without excessive fragmentation.
#[derive(Debug, Clone)]
pub(crate) struct IntervalResiduals {
    /// Registration ID of the owning [`CompiledFilter::Expr`].
    pub(crate) filter_id: usize,
    /// Deduplicated residual expression states indexed by
    /// [`IntervalAction::EvaluateResidual`].
    pub(crate) variants: Vec<ResidualExpr>,
    /// Strictly ascending, non-overlapping spans covering every surviving row
    /// of the row group's pruned selection.
    pub(crate) spans: Vec<IntervalSpan>,
}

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
/// which surviving rows still require residual filter evaluation and any
/// per-interval simplified residual plans for compound expressions.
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
    /// Per-`CompiledFilter::Expr` deduplicated interval residual plans (empty when
    /// no compound expression skips dead pages via interval specialization).
    pub(crate) interval_residuals: Vec<IntervalResiduals>,
    /// `CompiledFilter::Expr` IDs statically proven `AllMatched` on every surviving
    /// row of the final pruned selection (even when sibling filters stay partial).
    pub(crate) matched_expr_ids: Vec<usize>,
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
            interval_residuals: Vec::new(),
            matched_expr_ids: Vec::new(),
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

    let mut active_exprs: Vec<(usize, &BoundExprNode, &[PhysicalPredicate], usize, usize)> =
        Vec::new();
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
            active_exprs.push((
                *id,
                root,
                implied,
                compiled_expr.num_physical_roots(),
                compiled_expr.num_virtual_slots(),
            ));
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
    let mut raw_expr_intervals: Vec<(usize, &BoundExprNode, Vec<ResidualExpr>, Vec<IntervalSpan>)> =
        Vec::new();
    for (filter_id, root, implied_preds, num_physical_roots, num_virtual_slots) in active_exprs {
        match eval_expr_page_intervals(
            root,
            num_physical_roots,
            num_virtual_slots,
            parquet.properties(),
            schema,
            row_group,
            rg_rows,
            rg_virtual,
            &validated_offset_indexes,
            &mut validated_leaves,
        ) {
            ExprPageEval::Evaluated {
                keep,
                partial,
                intervals,
            } => {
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
                if let Some((variants, spans)) = intervals {
                    raw_expr_intervals.push((filter_id, root, variants, spans));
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
    let mut interval_residuals = Vec::new();
    let mut matched_expr_ids = Vec::new();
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
                if !raw_expr_intervals.is_empty()
                    && !partial_selection
                        .as_ref()
                        .is_some_and(RowSelection::selects_none)
                {
                    finalize_expr_intervals(
                        raw_expr_intervals,
                        &sel,
                        rg_rows,
                        &validated_offset_indexes,
                        &mut interval_residuals,
                        &mut matched_expr_ids,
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
        interval_residuals,
        matched_expr_ids,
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
        intervals: Option<(Vec<ResidualExpr>, Vec<IntervalSpan>)>,
    },
}

/// Normalizes a leaf `TruthSet` for interval signature deduplication:
/// - under positive polarity (`top_level_where`), any non-`TRUE`-reachable
///   value (`{F}`, `{U}`, `{F, U}`) folds identically to `FALSE`;
/// - `{T, F}` and `{T, F, U}` behave identically for constant/non-`TRUE`
///   folding on single-occurrence AST leaves, so merging them coalesces
///   adjacent nullable and non-nullable pages into one interval.
#[inline]
fn normalize_interval_truth(t: TruthSet, top_level_where: bool) -> TruthSet {
    if top_level_where && !t.may_be_true() {
        TruthSet::FALSE
    } else if t == TruthSet::TRUE_OR_FALSE {
        TruthSet::ALL
    } else {
        t
    }
}

/// Evaluates `root` over aligned page and virtual-row intervals using
/// three-valued [`TruthSet`] algebra, optionally emitting deduplicated
/// per-interval residual states when branches fold on surviving intervals.
#[expect(
    clippy::too_many_arguments,
    reason = "internal interval evaluator sharing validated page indexes across leaves"
)]
fn eval_expr_page_intervals(
    root: &BoundExprNode,
    num_physical_roots: usize,
    num_virtual_slots: usize,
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
        Leaf { idx: usize, top_level_where: bool },
        Not { top_level_where: bool },
        And { n: usize, top_level_where: bool },
        Or { n: usize, top_level_where: bool },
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
            Enter {
                node: &'a BoundExprNode,
                top_level_where: bool,
            },
            EmitNot {
                top_level_where: bool,
            },
            EmitAnd {
                n: usize,
                top_level_where: bool,
            },
            EmitOr {
                n: usize,
                top_level_where: bool,
            },
        }
        let mut work = vec![Frame::Enter {
            node: root,
            top_level_where: true,
        }];
        while let Some(frame) = work.pop() {
            match frame {
                Frame::Enter {
                    node,
                    top_level_where,
                } => match node {
                    BoundExprNode::Literal(v) => {
                        ops.push(EvalOp::Literal(TruthSet::from_literal(*v)))
                    }
                    BoundExprNode::Not(inner) => {
                        work.push(Frame::EmitNot { top_level_where });
                        work.push(Frame::Enter {
                            node: inner,
                            top_level_where: false,
                        });
                    }
                    BoundExprNode::And(children) => {
                        work.push(Frame::EmitAnd {
                            n: children.len(),
                            top_level_where,
                        });
                        for child in children.iter().rev() {
                            work.push(Frame::Enter {
                                node: child,
                                top_level_where,
                            });
                        }
                    }
                    BoundExprNode::Or(children) => {
                        work.push(Frame::EmitOr {
                            n: children.len(),
                            top_level_where,
                        });
                        for child in children.iter().rev() {
                            work.push(Frame::Enter {
                                node: child,
                                top_level_where,
                            });
                        }
                    }
                    BoundExprNode::Leaf(leaf) => {
                        let leaf_ref = leaf.as_ref();
                        let idx = raw_leaves.len();
                        raw_leaves.push(leaf_ref);
                        ops.push(EvalOp::Leaf {
                            idx,
                            top_level_where,
                        });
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
                Frame::EmitNot { top_level_where } => ops.push(EvalOp::Not { top_level_where }),
                Frame::EmitAnd { n, top_level_where } => {
                    ops.push(EvalOp::And { n, top_level_where });
                }
                Frame::EmitOr { n, top_level_where } => {
                    ops.push(EvalOp::Or { n, top_level_where });
                }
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
    let mut cur_sig: Vec<TruthSet> = Vec::with_capacity(compiled_leaves.len());
    let mut keep_ranges: Vec<Range<usize>> = Vec::new();
    let mut partial_ranges: Vec<Range<usize>> = Vec::new();
    let mut any_excluded = false;
    let mut any_definite_true = false;

    // Interval residual tracking stays zero-allocation until at least one
    // surviving interval simplifies or proves `AllMatched`.
    let mut track_intervals = true;
    let mut any_non_full = false;
    let mut sig_table: Vec<Vec<TruthSet>> = Vec::new();
    let mut raw_spans: Vec<IntervalSpan> = Vec::new();
    let last_op = ops.len().saturating_sub(1);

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
        cur_sig.clear();
        let mut any_simplifiable = false;
        for (op_idx, op) in ops.iter().enumerate() {
            match *op {
                EvalOp::Literal(t) => vals.push(t),
                EvalOp::Leaf {
                    idx,
                    top_level_where,
                } => {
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
                    if track_intervals {
                        debug_assert_eq!(cur_sig.len(), idx);
                        let norm = normalize_interval_truth(t, top_level_where);
                        if norm.as_constant().is_some() {
                            any_simplifiable = true;
                        }
                        cur_sig.push(norm);
                    }
                    vals.push(t);
                }
                EvalOp::Not { top_level_where } => {
                    let t = vals.pop().expect("Not expects operand").not();
                    if track_intervals
                        && op_idx < last_op
                        && (t.as_constant().is_some() || (top_level_where && !t.may_be_true()))
                    {
                        any_simplifiable = true;
                    }
                    vals.push(t);
                }
                EvalOp::And { n, top_level_where } => {
                    let split = vals.len() - n;
                    let mut acc = TruthSet::TRUE;
                    for t in vals.drain(split..) {
                        acc = acc.and(t);
                    }
                    if track_intervals
                        && op_idx < last_op
                        && (acc.as_constant().is_some() || (top_level_where && !acc.may_be_true()))
                    {
                        any_simplifiable = true;
                    }
                    vals.push(acc);
                }
                EvalOp::Or { n, top_level_where } => {
                    let split = vals.len() - n;
                    let mut acc = TruthSet::FALSE;
                    for t in vals.drain(split..) {
                        acc = acc.or(t);
                    }
                    if track_intervals
                        && op_idx < last_op
                        && (acc.as_constant().is_some() || (top_level_where && !acc.may_be_true()))
                    {
                        any_simplifiable = true;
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
        if track_intervals {
            let variant = if definite_true {
                Some(IntervalAction::AcceptAll)
            } else if !any_simplifiable {
                Some(IntervalAction::EvaluateFull)
            } else if let Some(pos) = sig_table.iter().position(|s| s.as_slice() == cur_sig) {
                Some(IntervalAction::EvaluateResidual(pos as u16))
            } else if sig_table.len() < MAX_EXPR_INTERVAL_VARIANTS {
                let pos = sig_table.len();
                sig_table.push(cur_sig.clone());
                Some(IntervalAction::EvaluateResidual(pos as u16))
            } else {
                track_intervals = false;
                sig_table.clear();
                raw_spans.clear();
                None
            };
            if let Some(variant) = variant {
                if !any_non_full && variant != IntervalAction::EvaluateFull {
                    any_non_full = true;
                    raw_spans.reserve(keep_ranges.len() + 1);
                    for prev in &keep_ranges {
                        raw_spans.push(IntervalSpan {
                            range: prev.clone(),
                            variant: IntervalAction::EvaluateFull,
                        });
                    }
                }
                if any_non_full {
                    if let Some(last) = raw_spans.last_mut()
                        && last.variant == variant
                        && last.range.end == start
                    {
                        last.range.end = end;
                    } else {
                        raw_spans.push(IntervalSpan {
                            range: start..end,
                            variant,
                        });
                    }
                }
            }
        }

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

    let intervals = if track_intervals && any_non_full {
        let mut variants: Vec<ResidualExpr> = Vec::with_capacity(sig_table.len());
        let mut remap: Vec<Option<IntervalAction>> = Vec::with_capacity(sig_table.len());
        let mut any_remapped = false;
        for sig in &sig_table {
            match specialize_expr_for_interval(root, sig, num_physical_roots, num_virtual_slots) {
                IntervalLeafSpecialize::AllMatched => {
                    remap.push(Some(IntervalAction::AcceptAll));
                    any_remapped = true;
                }
                IntervalLeafSpecialize::Excluded => {
                    remap.push(None);
                    any_remapped = true;
                }
                IntervalLeafSpecialize::Residual(state) => {
                    let next_idx = variants.len() as u16;
                    variants.push(state);
                    remap.push(Some(IntervalAction::EvaluateResidual(next_idx)));
                }
            }
        }
        if any_remapped {
            let mut remapped_spans: Vec<IntervalSpan> = Vec::with_capacity(raw_spans.len());
            keep_ranges.clear();
            partial_ranges.clear();
            for span in raw_spans {
                let mapped = match span.variant {
                    IntervalAction::EvaluateResidual(v) => remap[v as usize],
                    other => Some(other),
                };
                let Some(variant) = mapped else {
                    continue;
                };
                push_coalesced_range(&mut keep_ranges, span.range.clone());
                if variant != IntervalAction::AcceptAll {
                    push_coalesced_range(&mut partial_ranges, span.range.clone());
                }
                if let Some(last) = remapped_spans.last_mut()
                    && last.variant == variant
                    && last.range.end == span.range.start
                {
                    last.range.end = span.range.end;
                } else {
                    remapped_spans.push(IntervalSpan {
                        range: span.range,
                        variant,
                    });
                }
            }
            (!remapped_spans.is_empty()).then_some((variants, remapped_spans))
        } else {
            Some((variants, raw_spans))
        }
    } else {
        None
    };

    ExprPageEval::Evaluated {
        keep: RowSelection::from_normalized_ranges(rg_rows, keep_ranges),
        partial: RowSelection::from_normalized_ranges(rg_rows, partial_ranges),
        intervals,
    }
}

/// Filters candidate per-interval expression plans against the final surviving
/// row selection, enforces fragmentation and dead-page-savings thresholds, and
/// separates expressions proven `AllMatched` on every surviving row.
fn finalize_expr_intervals(
    raw_expr_intervals: Vec<(usize, &BoundExprNode, Vec<ResidualExpr>, Vec<IntervalSpan>)>,
    selection: &RowSelection,
    rg_rows: usize,
    validated_offset_indexes: &[(usize, ValidatedOffsetIndex)],
    out_intervals: &mut Vec<IntervalResiduals>,
    out_matched_ids: &mut Vec<usize>,
) {
    let mut root_leaves = Vec::new();
    for (filter_id, root, variants, raw_spans) in raw_expr_intervals {
        // Keep only spans overlapping the final surviving selection and
        // coalesce consecutive spans sharing the same variant across excluded
        // row gaps.
        let mut spans: Vec<IntervalSpan> = Vec::with_capacity(raw_spans.len());
        for span in raw_spans {
            if !selection.any_selected_in(span.range.clone()) {
                continue;
            }
            if let Some(last) = spans.last_mut()
                && last.variant == span.variant
            {
                last.range.end = span.range.end;
            } else {
                spans.push(span);
            }
        }
        if spans.is_empty() {
            continue;
        }
        if spans.len() == 1 {
            match spans[0].variant {
                IntervalAction::EvaluateFull => continue,
                IntervalAction::AcceptAll => {
                    out_matched_ids.push(filter_id);
                    continue;
                }
                IntervalAction::EvaluateResidual(v) => {
                    let chosen = variants[v as usize].clone();
                    spans[0].variant = IntervalAction::EvaluateResidual(0);
                    out_intervals.push(IntervalResiduals {
                        filter_id,
                        variants: vec![chosen],
                        spans,
                    });
                    continue;
                }
            }
        }
        if spans.len() > MAX_EXPR_INTERVAL_SPANS {
            continue;
        }

        // Compute how many indexed pages across this expression's physical
        // leaves become dead under interval specialization.
        root_leaves.clear();
        collect_expr_physical_leaves(root, &mut root_leaves);
        let variant_leaves: Vec<Vec<usize>> = variants
            .iter()
            .map(|st| {
                let mut leaves = Vec::new();
                collect_expr_physical_leaves(st.simplified(), &mut leaves);
                leaves
            })
            .collect();

        let mut dead_pages_saved = 0usize;
        for &leaf in &root_leaves {
            let Ok(oi_pos) = validated_offset_indexes.binary_search_by_key(&leaf, |(l, _)| *l)
            else {
                continue;
            };
            let oi = &validated_offset_indexes[oi_pos].1;
            let mut baseline_pages = 0usize;
            let mut needed_pages = 0usize;
            let mut s_idx = 0usize;
            for page in &oi.pages {
                let p_start = page.first_row_index;
                let p_end = p_start.saturating_add(page.row_count).min(rg_rows);
                if p_start >= p_end || !selection.any_selected_in(p_start..p_end) {
                    continue;
                }
                baseline_pages += 1;
                while s_idx < spans.len() && spans[s_idx].range.end <= p_start {
                    s_idx += 1;
                }
                let mut j = s_idx;
                let mut page_needed = false;
                while let Some(span) = spans.get(j) {
                    if span.range.start >= p_end {
                        break;
                    }
                    let uses_leaf = match span.variant {
                        IntervalAction::AcceptAll => false,
                        IntervalAction::EvaluateFull => true,
                        IntervalAction::EvaluateResidual(v) => {
                            variant_leaves[v as usize].binary_search(&leaf).is_ok()
                        }
                    };
                    if uses_leaf {
                        let ov_start = p_start.max(span.range.start);
                        let ov_end = p_end.min(span.range.end);
                        if ov_start < ov_end && selection.any_selected_in(ov_start..ov_end) {
                            page_needed = true;
                            break;
                        }
                    }
                    j += 1;
                }
                if page_needed {
                    needed_pages += 1;
                }
            }
            dead_pages_saved =
                dead_pages_saved.saturating_add(baseline_pages.saturating_sub(needed_pages));
        }

        if dead_pages_saved == 0
            || spans.len() > dead_pages_saved.saturating_mul(4).saturating_add(4)
        {
            continue;
        }

        // Compact `variants` to only those referenced by surviving spans.
        let mut remap = vec![None; variants.len()];
        let mut compact_variants = Vec::new();
        for span in &mut spans {
            if let IntervalAction::EvaluateResidual(old) = span.variant {
                let idx = old as usize;
                let new_idx = match remap[idx] {
                    Some(mapped) => mapped,
                    None => {
                        let mapped = compact_variants.len() as u16;
                        remap[idx] = Some(mapped);
                        compact_variants.push(variants[idx].clone());
                        mapped
                    }
                };
                span.variant = IntervalAction::EvaluateResidual(new_idx);
            }
        }
        out_intervals.push(IntervalResiduals {
            filter_id,
            variants: compact_variants,
            spans,
        });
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
