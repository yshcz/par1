//! Row-group metadata pruning orchestrators across single predicates and
//! dynamic snapshots (statistics and Split Block Bloom Filters).

use std::collections::HashMap;

use par1_format::bloom_filter::Sbbf;
use par1_format::errors::Result;
use par1_format::metadata::FooterView;

use super::StatisticsTrustPolicy;
use super::bloom::{is_bloom_eligible, probe_compiled_excluded};
use super::stats::{PruneDecision, prune_stats_pred, truth_set_stats_pred};
use super::trust::resolve_row_group_stats;
use super::virtual_cols::{VirtualPredEval, eval_virtual_pred_on_rg};
use crate::file::footer::RowGroupChunkCache;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::optimize::{BoundExprLeaf, CompiledExpr, ExprPruneOutcome, ResidualExpr};
use crate::filter::predicate::PhysicalPredicate;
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
/// [`ResidualExpr`] overrides so dead branches can be skipped.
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
/// row-group coordinates (when `rg_virtual` is `Some((file_row_offset,
/// rg_rows))`), producing per-row-group specialized [`ResidualExpr`]s for
/// compound [`CompiledFilter::Expr`] filters.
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
                // `NoMatch` is sound because dynamic bounds only tighten.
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
pub(crate) fn bloom_probe_targets(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    policy: StatisticsTrustPolicy,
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
        if is_bloom_eligible(pred, file_meta, leaf, descr, &chunk, policy) {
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

    par1_ir::sort::sort_usize(&mut leaves);
    leaves.dedup();
    Ok(leaves)
}

/// Evaluates loaded bloom filters (`filters_by_leaf`, keyed by Parquet leaf
/// index) against active static and dynamic predicates for `row_group`.
///
/// Uses AND-conjunct short-circuiting across filters: an `In(S)` predicate
/// excludes the row group only when ALL candidates (and equivalent `±0.0`
/// encodings) miss.
pub(crate) fn probe_bloom(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    compiled_filters: &ScanFilterPlan,
    skip_filter: &[bool],
    filters_by_leaf: &HashMap<usize, Sbbf>,
    policy: StatisticsTrustPolicy,
) -> Result<BloomPruneDecision> {
    if filters_by_leaf.is_empty() {
        return Ok(BloomPruneDecision::Keep);
    }

    for pred in compiled_filters.merged_static(skip_filter) {
        if probe_compiled_excluded(footer, row_group, rg_chunks, filters_by_leaf, &pred, policy)? {
            return Ok(BloomPruneDecision::Excluded);
        }
    }
    for pred in compiled_filters.dynamic_snapshots(skip_filter) {
        if probe_compiled_excluded(footer, row_group, rg_chunks, filters_by_leaf, &pred, policy)? {
            return Ok(BloomPruneDecision::DynamicExcluded);
        }
    }

    Ok(BloomPruneDecision::Keep)
}

/// Evaluates three-valued [`TruthSet`] pruning and expression specialization
/// for `expr` against footer statistics (when `use_stats`) and virtual
/// row-group coordinates (when `rg_virtual` is `Some`).
fn prune_expr_row_group(
    expr: &CompiledExpr,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    policy: StatisticsTrustPolicy,
    use_stats: bool,
    rg_virtual: Option<(i64, usize)>,
) -> Result<ExprPruneOutcome> {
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
            leaf, footer, row_group, rg_chunks, policy, use_stats, rg_virtual,
        )
    })
}

/// Evaluates the three-valued [`TruthSet`] upper bound of a single
/// [`BoundExprLeaf`] on `row_group` from footer statistics and virtual
/// coordinates.
fn eval_leaf_truth(
    leaf: &BoundExprLeaf,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    policy: StatisticsTrustPolicy,
    use_stats: bool,
    rg_virtual: Option<(i64, usize)>,
) -> Result<TruthSet> {
    match leaf {
        BoundExprLeaf::Physical {
            pred,
            is_two_valued,
            ..
        } => {
            let leaf_idx = pred.target.leaf;
            let num_cols = footer.row_group(row_group).num_columns();
            let truth = if use_stats && leaf_idx < num_cols {
                let chunk = rg_chunks.get_or_decode(footer, row_group, leaf_idx)?;
                let descr = footer.schema().column(leaf_idx);
                let resolved =
                    resolve_row_group_stats(footer.properties(), leaf_idx, descr, &chunk, policy);
                truth_set_stats_pred(pred, *is_two_valued, &resolved)
            } else if *is_two_valued {
                TruthSet::TRUE_OR_FALSE
            } else {
                TruthSet::ALL
            };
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
