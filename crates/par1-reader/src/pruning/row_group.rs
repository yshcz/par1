//! Row-group metadata pruning orchestrators across single predicates and
//! dynamic snapshots (statistics and Split Block Bloom Filters).

use std::collections::HashMap;

use par1_format::bloom_filter::Sbbf;
use par1_format::errors::Result;
use par1_format::metadata::FooterView;

use super::StatisticsTrustPolicy;
use super::bloom::{is_bloom_eligible, probe_compiled_excluded};
use super::stats::{PruneDecision, prune_stats_pred};
use super::trust::resolve_row_group_stats;
use crate::file::footer::RowGroupChunkCache;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::predicate::PhysicalPredicate;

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
/// static filters were proven `AllMatched` so they can be skipped for this row
/// group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StatsPruneOutcome {
    /// Overall row-group outcome.
    pub(crate) outcome: StatsPruneDecision,
    /// Indexed by [`CompiledFilter::id`]: `true` iff that static filter was
    /// proven `AllMatched` on this row group.
    pub(crate) matched_filters: Vec<bool>,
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
pub(crate) fn prune_row_group_with_matched(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    plan: &ScanFilterPlan,
    policy: StatisticsTrustPolicy,
    pre_matched: &[bool],
) -> Result<StatsPruneOutcome> {
    let filter_count = plan.filters().len();
    let mut matched_filters = vec![false; filter_count];

    if plan.is_statically_false() {
        return Ok(StatsPruneOutcome {
            outcome: StatsPruneDecision::Excluded,
            matched_filters,
        });
    }

    let file_meta = footer.properties();
    let schema = footer.schema();
    let num_cols = footer.row_group(row_group).num_columns();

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
            });
        }
    }

    let mut all_matched = true;
    for filter in plan.filters() {
        match filter {
            CompiledFilter::Predicate { id, pred } => {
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
                if let Some(compiled) = filter.dynamic_snapshot()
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
            CompiledFilter::Expr { expr, .. } => {
                all_matched = false;
                for pred in expr.implied_preds() {
                    let leaf = pred.target.leaf;
                    if leaf >= num_cols {
                        continue;
                    }
                    let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
                    let descr = schema.column(leaf);
                    let resolved = resolve_row_group_stats(file_meta, leaf, descr, &chunk, policy);
                    if prune_stats_pred(pred, &resolved) == PruneDecision::NoMatch {
                        return Ok(StatsPruneOutcome {
                            outcome: StatsPruneDecision::Excluded,
                            matched_filters,
                        });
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
