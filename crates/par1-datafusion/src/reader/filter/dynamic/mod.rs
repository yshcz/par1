//! Bind a direct DataFusion dynamic filter to one Parquet leaf. Its source
//! may change between row groups or windows, so readers need a consistent
//! generation and bound even while another thread updates the expression.

mod compile;
#[cfg(test)]
mod tests;

use std::any::Any;
use std::sync::{Arc, Mutex};

use arrow_schema::FieldRef;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_physical_expr::expressions::{Column, DynamicFilterPhysicalExpr};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use par1_arrow::reader::{
    ColumnSelector, DynamicPredicateSource, ParquetFile, PredicateSnapshot, ScanFilter,
    ValuePredicate,
};

use super::compile::ColumnOutcome;
use compile::DynamicPredicateCompiler;

/// A nested dynamic expression can be bypassed by another branch of an OR.
/// Only a direct conjunct can impose a bound on all rows.
pub(super) fn try_dynamic_bound(
    conjunct: &Arc<dyn PhysicalExpr>,
    metadata: &ParquetFile,
) -> Option<ScanFilter> {
    let expr: Arc<dyn Any + Send + Sync> = conjunct.clone();
    let expr = expr.downcast::<DynamicFilterPhysicalExpr>().ok()?;
    let mut leading = None;
    conjunct
        .apply(|node| {
            if let Some(col) = node.downcast_ref::<Column>() {
                leading = Some(col.name().to_owned());
                return Ok(TreeNodeRecursion::Stop);
            }

            Ok(TreeNodeRecursion::Continue)
        })
        .ok()?;

    let name = leading?;
    let schema = metadata.arrow_schema();
    let field = &schema.fields()[schema.index_of(&name).ok()?];
    let leaf = metadata.leaf_mapping().leaf_for_name(&name)?;
    if field.data_type().is_nested() || metadata.parquet_schema().column(leaf).max_rep_level() > 0 {
        return None;
    }

    Some(ScanFilter::dynamic(
        ColumnSelector::Leaf(leaf),
        Arc::new(DfDynamicFilterBridge::new(expr, Arc::clone(field))),
    ))
}

/// Poll DataFusion without holding the publication lock during compilation.
struct DfDynamicFilterBridge {
    expr: Arc<DynamicFilterPhysicalExpr>,
    compiler: DynamicPredicateCompiler,
    cache: Mutex<SnapshotCache>,
}

impl DfDynamicFilterBridge {
    fn new(expr: Arc<DynamicFilterPhysicalExpr>, field: FieldRef) -> Self {
        Self {
            expr,
            compiler: DynamicPredicateCompiler::new(field),
            cache: Mutex::new(SnapshotCache::default()),
        }
    }

    /// DataFusion exposes generation and expression through separate reads.
    /// Under sustained contention, retry at the next reader boundary.
    fn read_snapshot(&self) -> Option<(u64, Arc<dyn PhysicalExpr>)> {
        const MAX_RETRIES: usize = 8;

        for _ in 0..MAX_RETRIES {
            let generation = self.expr.snapshot_generation();
            let expr = self.expr.current().ok()?;
            if generation == self.expr.snapshot_generation() {
                return Some((generation, expr));
            }
        }

        None
    }
}

impl DynamicPredicateSource for DfDynamicFilterBridge {
    fn snapshot(&self) -> PredicateSnapshot {
        let generation = self.expr.snapshot_generation();
        {
            let cache = self.cache.lock().expect("dynamic filter mutex poisoned");
            if cache.last_seen == Some(generation) {
                return cache.emitted.clone();
            }
        }

        let update = self
            .read_snapshot()
            .map(|(generation, expr)| (generation, self.compiler.compile(&expr)));

        let mut cache = self.cache.lock().expect("dynamic filter mutex poisoned");
        if let Some((generation, outcome)) = update {
            cache.publish(generation, outcome);
        }

        cache.emitted.clone()
    }
}

/// An unsupported update counts as seen, but the reader keeps the previous
/// bound and its generation. DataFusion starts at 1, reserving generation 0
/// for the initial unrestricted snapshot.
#[derive(Default)]
struct SnapshotCache {
    last_seen: Option<u64>,
    emitted: PredicateSnapshot,
}

impl SnapshotCache {
    fn publish(&mut self, generation: u64, outcome: Option<ColumnOutcome>) {
        // Another poll may have finished compiling a newer update first.
        if self.last_seen.is_some_and(|seen| seen >= generation) {
            return;
        }

        self.last_seen = Some(generation);
        let Some(outcome) = outcome else {
            return;
        };

        let next = match outcome {
            ColumnOutcome::AlwaysTrue => PredicateSnapshot::new(generation, None),
            ColumnOutcome::AlwaysFalse => {
                PredicateSnapshot::new(generation, Some(ValuePredicate::In(Arc::from([]))))
            }
            ColumnOutcome::Pred {
                predicate,
                null_allowed,
            } => {
                PredicateSnapshot::new(generation, Some(predicate)).with_null_allowed(null_allowed)
            }
        };

        // DataFusion tightens the source condition. Never discard an existing
        // bound or re-enable NULLs when extracting a partial condition.
        if self.emitted.predicate.is_some()
            && (next.predicate.is_none() || (!self.emitted.null_allowed && next.null_allowed))
        {
            return;
        }

        self.emitted = next;
    }
}
