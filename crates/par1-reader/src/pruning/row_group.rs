//! Row-group metadata pruning orchestrators across single predicates, dynamic
//! snapshots, and compound [`CompiledExpr`] trees (statistics, virtual
//! coordinates, and Split Block Bloom Filters).

use std::collections::HashMap;

use par1_format::bloom_filter::Sbbf;
use par1_format::errors::Result;
use par1_format::metadata::FooterView;

use super::StatisticsTrustPolicy;
use super::bloom::{
    is_bloom_eligible, is_bloom_value_eligible, probe_bloom_any_hit, probe_compiled_excluded,
    validated_bloom_null_count,
};
use super::stats::{PruneDecision, prune_stats_pred, truth_set_stats_pred};
use super::trust::resolve_row_group_stats;
use super::virtual_cols::{VirtualPredEval, eval_virtual_pred_on_rg};
use crate::file::footer::RowGroupChunkCache;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::optimize::{
    BoundExprLeaf, BoundExprNode, CompiledExpr, ExprPruneOutcome, ResidualExpr,
};
use crate::filter::predicate::{PhysicalPredicate, PhysicalPredicateKind};
use crate::filter::truth::TruthSet;

/// Overall statistics-pruning outcome for one row group across all active
/// filters of a read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatsPruneDecision {
    /// At least one static filter proved no row in the row group can pass.
    Excluded,
    /// A dynamic filter snapshot proved no row in the row group can pass.
    DynamicExcluded,
    /// Every active filter is statically proven `AllMatched` with no opaque or
    /// dynamic filters; row-level filter execution can be skipped.
    AllMatched,
    /// Row group survives statistics pruning and needs further filtering.
    Partial,
}

/// Detailed row-group statistics pruning result, recording which individual
/// static filters were proven `AllMatched` and any per-row-group specialized
/// [`ResidualExpr`] overrides so dead branches and columns can be skipped.
#[derive(Debug, Clone)]
pub(crate) struct StatsPruneOutcome {
    /// Overall row-group outcome.
    pub(crate) outcome: StatsPruneDecision,
    /// Indexed by [`CompiledFilter::id`]: `true` iff that static filter was
    /// proven `AllMatched` on this row group.
    pub(crate) matched_filters: Vec<bool>,
    /// Indexed by [`CompiledFilter::id`]: per-row-group specialized state for
    /// compound `FilterExpr` filters whose branches simplified on this row
    /// group (empty when no expression specialized).
    pub(crate) residual_exprs: Vec<Option<ResidualExpr>>,
}

/// Outcome of evaluating bloom filters for one row group.
///
/// A bloom filter hit never proves `AllMatched` (false positives are possible
/// and bloom filters only represent a subset of predicates).
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BloomPruneDecision {
    /// No bloom filter ruled the row group out.
    Keep,
    /// A static `Eq`/`In` filter missed on every candidate -> `SkipReason::BloomPruned`.
    Excluded,
    /// A dynamic `Eq`/`In` filter snapshot missed on every candidate ->
    /// `SkipReason::DynamicFilterPruned`.
    DynamicExcluded,
}

/// Rich outcome of evaluating bloom filters across static predicates, compound
/// expressions, and dynamic snapshots for one row group.
#[derive(Debug)]
pub(crate) enum BloomPruneOutcome {
    /// A static predicate or compound `FilterExpr` proved zero rows can match.
    Excluded,
    /// A dynamic filter snapshot proved zero rows can match.
    DynamicExcluded,
    /// Row group survives; carries any compound `FilterExpr` IDs newly proven
    /// `AllMatched` or specialized to a simpler per-RG expression.
    Keep {
        matched_ids: Vec<usize>,
        updated_residuals: Vec<(usize, ResidualExpr)>,
    },
}

/// Prunes `row_group` against footer statistics for every filter in `plan`.
#[cfg(test)]
pub(crate) fn prune_row_group(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    plan: &ScanFilterPlan,
    policy: StatisticsTrustPolicy,
) -> Result<StatsPruneOutcome> {
    prune_row_group_with_matched(footer, row_group, rg_chunks, plan, policy, &[])
}

/// Prunes `row_group` against footer statistics for every filter in `plan`,
/// honoring `pre_matched` flags already proven by zero-I/O virtual pruning.
#[cfg(test)]
pub(crate) fn prune_row_group_with_matched(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    plan: &ScanFilterPlan,
    policy: StatisticsTrustPolicy,
    pre_matched: &[bool],
) -> Result<StatsPruneOutcome> {
    prune_row_group_with_context(
        footer,
        row_group,
        rg_chunks,
        plan,
        policy,
        pre_matched,
        true,
        None,
    )
}

/// Prunes `row_group` against footer statistics (when `use_stats`) and virtual
/// row coordinates (`rg_virtual`) for every filter in `plan`, honoring
/// `pre_matched` flags already proven by zero-I/O virtual pruning.
#[expect(
    clippy::too_many_arguments,
    reason = "internal row-group pruning entry point reusing chunk cache and virtual coordinates"
)]
pub(crate) fn prune_row_group_with_context(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    plan: &ScanFilterPlan,
    policy: StatisticsTrustPolicy,
    pre_matched: &[bool],
    use_stats: bool,
    rg_virtual: Option<(i64, usize)>,
) -> Result<StatsPruneOutcome> {
    let filter_count = plan.filters().len();
    let mut matched_filters = vec![false; filter_count];
    let mut residual_exprs: Vec<Option<ResidualExpr>> = Vec::new();

    if plan.is_statically_false() {
        return Ok(StatsPruneOutcome {
            outcome: StatsPruneDecision::Excluded,
            matched_filters,
            residual_exprs,
        });
    }

    let file_meta = footer.properties();
    let schema = footer.schema();
    let num_cols = footer.row_group(row_group).num_columns();

    if use_stats {
        // Check merged same-leaf static predicates first so conjunctions like
        // `IsNull AND Eq(7, true)` or `x >= 10 AND x <= 20` can exclude the row group.
        for merged in plan.pruning_preds() {
            let leaf = merged.target.leaf;
            if leaf >= num_cols {
                continue;
            }
            let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
            let descr = schema.column(leaf);
            let resolved = resolve_row_group_stats(file_meta, leaf, descr, &chunk, policy);
            if prune_stats_pred(merged, &resolved) == PruneDecision::NoMatch {
                return Ok(StatsPruneOutcome {
                    outcome: StatsPruneDecision::Excluded,
                    matched_filters,
                    residual_exprs,
                });
            }
        }
    }

    let mut all_matched = true;
    for filter in plan.filters() {
        match filter {
            CompiledFilter::Predicate { id, pred } => {
                if !use_stats {
                    all_matched = false;
                    continue;
                }
                let leaf = pred.target.leaf;
                if leaf >= num_cols {
                    all_matched = false;
                    continue;
                }
                let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
                let descr = schema.column(leaf);
                let resolved = resolve_row_group_stats(file_meta, leaf, descr, &chunk, policy);
                match prune_stats_pred(pred, &resolved) {
                    PruneDecision::NoMatch => {
                        return Ok(StatsPruneOutcome {
                            outcome: StatsPruneDecision::Excluded,
                            matched_filters,
                            residual_exprs,
                        });
                    }
                    PruneDecision::AllMatch => {
                        matched_filters[*id] = true;
                    }
                    PruneDecision::MayMatch => {
                        all_matched = false;
                    }
                }
            }
            CompiledFilter::Dynamic { target, .. } => {
                // Dynamic filters may tighten later, so they never allow
                // proving RG-wide `AllMatched`; a snapshot that proves
                // `AllExcluded` is sound because dynamic bounds only tighten.
                all_matched = false;
                if use_stats
                    && let Some(compiled) = filter.dynamic_snapshot()
                    && target.leaf < num_cols
                {
                    let chunk = rg_chunks.get_or_decode(footer, row_group, target.leaf)?;
                    let descr = schema.column(target.leaf);
                    let resolved =
                        resolve_row_group_stats(file_meta, target.leaf, descr, &chunk, policy);
                    if prune_stats_pred(&compiled, &resolved) == PruneDecision::NoMatch {
                        return Ok(StatsPruneOutcome {
                            outcome: StatsPruneDecision::DynamicExcluded,
                            matched_filters,
                            residual_exprs,
                        });
                    }
                }
            }
            CompiledFilter::VirtualPredicate { id, .. } => {
                if pre_matched.get(*id).copied().unwrap_or(false) {
                    matched_filters[*id] = true;
                } else {
                    all_matched = false;
                }
            }
            CompiledFilter::Expr {
                id,
                expr: compiled_expr,
                ..
            } => {
                match prune_expr_row_group(
                    compiled_expr,
                    footer,
                    row_group,
                    rg_chunks,
                    policy,
                    use_stats,
                    rg_virtual,
                )? {
                    ExprPruneOutcome::Excluded => {
                        return Ok(StatsPruneOutcome {
                            outcome: StatsPruneDecision::Excluded,
                            matched_filters,
                            residual_exprs,
                        });
                    }
                    ExprPruneOutcome::AllMatched => {
                        matched_filters[*id] = true;
                    }
                    ExprPruneOutcome::Keep(opt_state) => {
                        all_matched = false;
                        if let Some(state) = opt_state {
                            if residual_exprs.is_empty() {
                                residual_exprs.resize(filter_count, None);
                            }
                            residual_exprs[*id] = Some(state);
                        }
                    }
                }
            }
            CompiledFilter::VirtualDynamic { .. }
            | CompiledFilter::VirtualColumn { .. }
            | CompiledFilter::Column { .. }
            | CompiledFilter::Batch { .. } => {
                all_matched = false;
            }
        }
    }

    let outcome = if all_matched {
        StatsPruneDecision::AllMatched
    } else {
        StatsPruneDecision::Partial
    };

    Ok(StatsPruneOutcome {
        outcome,
        matched_filters,
        residual_exprs,
    })
}

/// Returns sorted, deduplicated Parquet leaf indices in `row_group` that have a
/// bloom filter recorded and at least one Bloom-eligible active predicate.
#[cfg(test)]
pub(crate) fn bloom_probe_targets(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    policy: StatisticsTrustPolicy,
) -> Result<Vec<usize>> {
    bloom_probe_targets_with_exprs(
        footer,
        row_group,
        rg_chunks,
        compiled_filters,
        skip_filter,
        &[],
        policy,
        true,
    )
}

/// Returns sorted, deduplicated Parquet leaf indices in `row_group` that have a
/// bloom filter recorded and at least one Bloom-eligible active predicate or
/// compound `FilterExpr` target.
#[expect(
    clippy::too_many_arguments,
    reason = "internal per-RG Bloom target collection reusing chunk cache and stats flags"
)]
pub(crate) fn bloom_probe_targets_with_exprs(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    residual_exprs: &[Option<ResidualExpr>],
    policy: StatisticsTrustPolicy,
    use_stats: bool,
) -> Result<Vec<usize>> {
    let file_meta = footer.properties();
    let schema = footer.schema();
    let num_cols = footer.row_group(row_group).num_columns();
    let mut leaves = Vec::new();
    let mut consider = |pred: &PhysicalPredicate| -> Result<()> {
        let leaf = pred.target.leaf;
        if leaf >= num_cols {
            return Ok(());
        }
        let Some(descr) = schema.columns().get(leaf) else {
            return Ok(());
        };
        let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
        if chunk.bloom_filter_offset().is_none() {
            return Ok(());
        }
        if is_bloom_eligible(pred, file_meta, leaf, descr, &chunk, policy, use_stats) {
            leaves.push(leaf);
        }
        Ok(())
    };

    // Merged same-leaf conjunctions (`x IN (1, 2) AND x IN (2, 3)`) need
    // fewer probes, and never revive a filter that `skip_filter` marks.
    for pred in compiled_filters.merged_static(skip_filter) {
        consider(&pred)?;
    }
    for pred in compiled_filters.dynamic_snapshots(skip_filter) {
        consider(&pred)?;
    }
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
            collect_expr_bloom_targets(
                compiled_expr,
                residual_exprs.get(*id).and_then(Option::as_ref),
                footer,
                row_group,
                rg_chunks,
                policy,
                use_stats,
                &mut leaves,
            )?;
        }
    }

    par1_ir::sort::sort_usize(&mut leaves);
    leaves.dedup();
    Ok(leaves)
}

/// Evaluates loaded bloom filters (`filters_by_leaf`, keyed by Parquet leaf
/// index) against active static and dynamic predicates for `row_group`.
#[cfg(test)]
pub(crate) fn probe_bloom(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    filters_by_leaf: &HashMap<usize, Sbbf>,
    policy: StatisticsTrustPolicy,
) -> Result<BloomPruneDecision> {
    match probe_bloom_with_exprs(
        footer,
        row_group,
        rg_chunks,
        compiled_filters,
        skip_filter,
        &[],
        filters_by_leaf,
        policy,
        true,
        None,
    )? {
        BloomPruneOutcome::Excluded => Ok(BloomPruneDecision::Excluded),
        BloomPruneOutcome::DynamicExcluded => Ok(BloomPruneDecision::DynamicExcluded),
        BloomPruneOutcome::Keep { .. } => Ok(BloomPruneDecision::Keep),
    }
}

/// Evaluates loaded bloom filters (`filters_by_leaf`, keyed by Parquet leaf
/// index) against active static predicates, compound expressions, and dynamic
/// snapshots for `row_group`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal per-RG Bloom evaluation reusing chunk cache and virtual coordinates"
)]
pub(crate) fn probe_bloom_with_exprs(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    residual_exprs: &[Option<ResidualExpr>],
    filters_by_leaf: &HashMap<usize, Sbbf>,
    policy: StatisticsTrustPolicy,
    use_stats: bool,
    rg_virtual: Option<(i64, usize)>,
) -> Result<BloomPruneOutcome> {
    if filters_by_leaf.is_empty() {
        return Ok(BloomPruneOutcome::Keep {
            matched_ids: Vec::new(),
            updated_residuals: Vec::new(),
        });
    }

    for pred in compiled_filters.merged_static(skip_filter) {
        if probe_compiled_excluded(
            footer,
            row_group,
            rg_chunks,
            filters_by_leaf,
            &pred,
            policy,
            use_stats,
        )? {
            return Ok(BloomPruneOutcome::Excluded);
        }
    }

    let mut matched_ids = Vec::new();
    let mut updated_residuals = Vec::new();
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
            match prune_expr_bloom(
                compiled_expr,
                residual_exprs.get(*id).and_then(Option::as_ref),
                footer,
                row_group,
                rg_chunks,
                filters_by_leaf,
                policy,
                use_stats,
                rg_virtual,
            )? {
                ExprPruneOutcome::Excluded => return Ok(BloomPruneOutcome::Excluded),
                ExprPruneOutcome::AllMatched => matched_ids.push(*id),
                ExprPruneOutcome::Keep(Some(residual)) => updated_residuals.push((*id, residual)),
                ExprPruneOutcome::Keep(None) => {}
            }
        }
    }

    for pred in compiled_filters.dynamic_snapshots(skip_filter) {
        if probe_compiled_excluded(
            footer,
            row_group,
            rg_chunks,
            filters_by_leaf,
            &pred,
            policy,
            use_stats,
        )? {
            return Ok(BloomPruneOutcome::DynamicExcluded);
        }
    }

    Ok(BloomPruneOutcome::Keep {
        matched_ids,
        updated_residuals,
    })
}

/// Evaluates three-valued [`TruthSet`] bounds for `expr` against `row_group`'s
/// footer statistics (when `use_stats`) and virtual row coordinates (when
/// `rg_virtual` is `Some`).
fn prune_expr_row_group(
    expr: &CompiledExpr,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    policy: StatisticsTrustPolicy,
    use_stats: bool,
    rg_virtual: Option<(i64, usize)>,
) -> Result<ExprPruneOutcome> {
    // Fast check on extracted necessary conditions first when physical stats are enabled.
    if use_stats && !expr.implied_preds().is_empty() {
        let file_meta = footer.properties();
        let schema = footer.schema();
        let num_cols = footer.row_group(row_group).num_columns();
        for pred in expr.implied_preds() {
            let leaf = pred.target.leaf;
            if leaf >= num_cols {
                continue;
            }
            let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
            let descr = schema.column(leaf);
            let resolved = resolve_row_group_stats(file_meta, leaf, descr, &chunk, policy);
            if prune_stats_pred(pred, &resolved) == PruneDecision::NoMatch {
                return Ok(ExprPruneOutcome::Excluded);
            }
        }
    }

    if !(use_stats || (expr.has_virtual_leaves() && rg_virtual.is_some())) {
        return Ok(ExprPruneOutcome::Keep(None));
    }

    expr.eval_and_specialize_with(expr.root(), |leaf| {
        eval_leaf_truth(
            leaf, footer, row_group, rg_chunks, policy, use_stats, rg_virtual, None,
        )
    })
}

/// Collects Parquet leaf indices eligible for Bloom probing on `row_group`,
/// using `rg_state` when `expr` was already simplified for `row_group`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal per-RG Bloom target collection reusing chunk cache and stats flags"
)]
fn collect_expr_bloom_targets(
    expr: &CompiledExpr,
    rg_state: Option<&ResidualExpr>,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    policy: StatisticsTrustPolicy,
    use_stats: bool,
    out_leaves: &mut Vec<usize>,
) -> Result<()> {
    let file_meta = footer.properties();
    let schema = footer.schema();
    let num_cols = footer.row_group(row_group).num_columns();

    let mut consider = |pred: &PhysicalPredicate, negated: bool| -> Result<()> {
        let leaf = pred.target.leaf;
        if leaf >= num_cols {
            return Ok(());
        }
        let Some(descr) = schema.columns().get(leaf) else {
            return Ok(());
        };
        let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
        if chunk.bloom_filter_offset().is_none() {
            return Ok(());
        }
        // Under negation, a Bloom miss only folds the leaf to definite `FALSE`
        // (turning `NOT` into `TRUE` for branch elimination or `AllMatched`)
        // when NULL is proven absent; otherwise `UNKNOWN` stays possible and
        // `NOT({F, U}) = {T, U}` cannot simplify.
        let eligible = if negated {
            is_bloom_value_eligible(pred, file_meta, leaf, descr, &chunk, policy, use_stats)
                && validated_bloom_null_count(file_meta, leaf, descr, &chunk, policy, use_stats)
                    == Some(0)
        } else {
            is_bloom_eligible(pred, file_meta, leaf, descr, &chunk, policy, use_stats)
        };
        if eligible {
            out_leaves.push(leaf);
        }
        Ok(())
    };

    let implied = rg_state.map_or_else(|| expr.implied_preds(), ResidualExpr::implied_preds);
    for pred in implied {
        consider(pred, false)?;
    }

    // Probe physical leaves across compound branches (including negated leaves
    // with proven zero nulls so `NOT(x = 101 AND y >= 500)` can prove
    // `AllMatched` from a Bloom miss on `x`).
    let active_root = rg_state.map_or_else(|| expr.root(), ResidualExpr::simplified);
    let mut stack = vec![(active_root, false)];
    while let Some((node, negated)) = stack.pop() {
        match node {
            BoundExprNode::Literal(_) => {}
            BoundExprNode::Not(inner) => stack.push((inner, !negated)),
            BoundExprNode::And(children) | BoundExprNode::Or(children) => {
                for child in children {
                    stack.push((child, negated));
                }
            }
            BoundExprNode::Leaf(leaf) => {
                if let BoundExprLeaf::Physical { pred, .. } = leaf.as_ref() {
                    consider(pred, negated)?;
                }
            }
        }
    }
    Ok(())
}

/// Evaluates loaded Bloom filters (`by_leaf`) against `expr` (or its
/// RG-specialized `rg_state`).
#[expect(
    clippy::too_many_arguments,
    reason = "internal per-RG Bloom evaluation reusing chunk cache and stats flags"
)]
fn prune_expr_bloom(
    expr: &CompiledExpr,
    rg_state: Option<&ResidualExpr>,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    by_leaf: &HashMap<usize, Sbbf>,
    policy: StatisticsTrustPolicy,
    use_stats: bool,
    rg_virtual: Option<(i64, usize)>,
) -> Result<ExprPruneOutcome> {
    if by_leaf.is_empty() {
        return Ok(ExprPruneOutcome::Keep(None));
    }
    let implied = rg_state.map_or_else(|| expr.implied_preds(), ResidualExpr::implied_preds);
    for pred in implied {
        if probe_compiled_excluded(
            footer, row_group, rg_chunks, by_leaf, pred, policy, use_stats,
        )? {
            return Ok(ExprPruneOutcome::Excluded);
        }
    }

    let active_root = rg_state.map_or_else(|| expr.root(), ResidualExpr::simplified);
    // Only walk the tree if at least one leaf in `active_root` has a loaded Bloom filter.
    let has_matching_leaf = {
        let mut found = false;
        let mut stack = vec![active_root];
        while let Some(node) = stack.pop() {
            match node {
                BoundExprNode::Literal(_) => {}
                BoundExprNode::Not(inner) => stack.push(inner),
                BoundExprNode::And(children) | BoundExprNode::Or(children) => {
                    stack.extend(children.iter());
                }
                BoundExprNode::Leaf(leaf) => {
                    if let BoundExprLeaf::Physical { pred, .. } = leaf.as_ref()
                        && by_leaf.contains_key(&pred.target.leaf)
                    {
                        found = true;
                        break;
                    }
                }
            }
        }
        found
    };
    if !has_matching_leaf {
        return Ok(ExprPruneOutcome::Keep(None));
    }

    expr.eval_and_specialize_with(active_root, |leaf| {
        eval_leaf_truth(
            leaf,
            footer,
            row_group,
            rg_chunks,
            policy,
            use_stats,
            rg_virtual,
            Some(by_leaf),
        )
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-leaf metadata evaluator"
)]
fn eval_leaf_truth(
    leaf: &BoundExprLeaf,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    policy: StatisticsTrustPolicy,
    use_stats: bool,
    rg_virtual: Option<(i64, usize)>,
    blooms: Option<&HashMap<usize, Sbbf>>,
) -> Result<TruthSet> {
    match leaf {
        BoundExprLeaf::Physical {
            pred,
            is_two_valued,
            ..
        } => {
            let leaf_idx = pred.target.leaf;
            let num_cols = footer.row_group(row_group).num_columns();
            let mut validated_null_count = None;
            let mut truth = if use_stats && leaf_idx < num_cols {
                let chunk = rg_chunks.get_or_decode(footer, row_group, leaf_idx)?;
                let descr = footer.schema().column(leaf_idx);
                let resolved =
                    resolve_row_group_stats(footer.properties(), leaf_idx, descr, &chunk, policy);
                validated_null_count = if descr.max_def_level() == 0 {
                    Some(0)
                } else {
                    resolved.null_count
                };
                truth_set_stats_pred(pred, *is_two_valued, &resolved)
            } else {
                if leaf_idx < num_cols
                    && footer
                        .schema()
                        .columns()
                        .get(leaf_idx)
                        .is_some_and(|d| d.max_def_level() == 0)
                {
                    validated_null_count = Some(0);
                }
                if *is_two_valued {
                    TruthSet::TRUE_OR_FALSE
                } else {
                    TruthSet::ALL
                }
            };

            if let Some(by_leaf) = blooms
                && truth.may_be_true()
                && let Some(sbbf) = by_leaf.get(&leaf_idx)
                && leaf_idx < num_cols
                && let Some(descr) = footer.schema().columns().get(leaf_idx)
            {
                let chunk = rg_chunks.get_or_decode(footer, row_group, leaf_idx)?;
                if is_bloom_value_eligible(
                    pred,
                    footer.properties(),
                    leaf_idx,
                    descr,
                    &chunk,
                    policy,
                    use_stats,
                ) && let PhysicalPredicateKind::Value { pred: typed, .. } = &pred.kind
                    && !probe_bloom_any_hit(sbbf, descr, typed)
                    && (!pred.passes_null() || validated_null_count == Some(0))
                {
                    // Non-null values cannot match; if validated null_count is
                    // 0, result is definitely FALSE, else drop T safely.
                    if validated_null_count == Some(0) {
                        truth = TruthSet::FALSE;
                    } else if let Some(narrowed) = truth.without_true() {
                        truth = narrowed;
                    }
                }
            }

            Ok(truth)
        }
        BoundExprLeaf::Group {
            anchor_leaf,
            is_struct,
            is_null_pred,
            null_allowed,
            ..
        } => {
            if *null_allowed && !*is_null_pred {
                return Ok(TruthSet::TRUE);
            }
            if use_stats && *is_struct && *anchor_leaf < footer.row_group(row_group).num_columns() {
                let descr = footer.schema().column(*anchor_leaf);
                // Only non-repeated struct leaves (`max_rep_level == 0`) have
                // 1:1 row-to-value null counts that rule out NULL parent structs.
                if descr.max_rep_level() == 0 {
                    let chunk = rg_chunks.get_or_decode(footer, row_group, *anchor_leaf)?;
                    let resolved = resolve_row_group_stats(
                        footer.properties(),
                        *anchor_leaf,
                        descr,
                        &chunk,
                        policy,
                    );
                    if resolved.null_count == Some(0) {
                        return Ok(if *is_null_pred {
                            TruthSet::FALSE
                        } else {
                            TruthSet::TRUE
                        });
                    }
                }
            }
            Ok(TruthSet::TRUE_OR_FALSE)
        }
        BoundExprLeaf::Virtual { pred, .. } => {
            let Some((file_row_offset, rg_rows)) = rg_virtual else {
                return Ok(TruthSet::TRUE_OR_FALSE);
            };
            Ok(
                match eval_virtual_pred_on_rg(pred, row_group, file_row_offset, rg_rows) {
                    VirtualPredEval::AllMatched => TruthSet::TRUE,
                    VirtualPredEval::AllExcluded => TruthSet::FALSE,
                    VirtualPredEval::Exact(_) => TruthSet::TRUE_OR_FALSE,
                },
            )
        }
    }
}
