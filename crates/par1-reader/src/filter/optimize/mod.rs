//! Compile-time simplification, exact conjunction/disjunction merging,
//! necessary-condition extraction, and per-row-group expression specialization.

pub(crate) mod expr;
pub(crate) mod implied;
pub(crate) mod intersect;
pub(crate) mod simplify;
pub(crate) mod specialize;
#[cfg(test)]
mod tests;
pub(crate) mod union;

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::pred::{ColumnPredicate, FilterExpr, FilterExprNode};

use crate::filter::bind::FilterBinder;
use crate::filter::predicate::{CompileContext, PhysicalPredicate, VirtualPredicate};
use crate::settings::Columns;

pub(crate) use expr::{BoundExprLeaf, BoundExprNode, CompiledExpr};
use simplify::{bind_and_simplify_expr, bind_single_leaf, finalize_compound_expr};
pub(crate) use specialize::{
    ExprPruneOutcome, IntervalLeafSpecialize, ResidualExpr, collect_expr_physical_leaves,
    collect_page_index_leaves, specialize_expr_for_interval,
};

/// Maximum nesting depth accepted for a [`FilterExpr`] tree.
pub(crate) const MAX_FILTER_DEPTH: usize = 256;

/// Maximum total AST node count accepted for a single [`FilterExpr`] tree.
pub(crate) const MAX_FILTER_NODES: usize = 65_536;

/// One lowered conjunctive term emitted by [`lower_expr`].
pub(crate) enum LoweredTerm {
    /// Conjunct proven `TRUE` for all rows (contributes no filter program).
    AlwaysTrue,
    /// Conjunct proven `FALSE` or `UNKNOWN` at top-level WHERE (marks the plan
    /// statically false for filtered row groups).
    AlwaysFalse,
    /// Compiled non-repeated physical primitive leaf predicate eligible for
    /// native pushdown (`CompiledFilter::Predicate`).
    Predicate(PhysicalPredicate),
    /// Compiled virtual leaf predicate eligible for native pushdown
    /// (`CompiledFilter::VirtualPredicate`).
    VirtualPredicate(VirtualPredicate),
    /// Residual declarative three-valued expression or group null check backed
    /// by a [`CompiledExpr`] (`CompiledFilter::Expr`).
    Expr {
        columns: Columns,
        expr: Arc<CompiledExpr>,
    },
}

/// Validates, binds, simplifies, and lowers `expr`, emitting each resulting
/// top-level conjunctive [`LoweredTerm`] to `emit`.
///
/// Single-predicate expressions (`FilterExprNode::Predicate`) take a direct
/// unboxed fast path without allocating an intermediate AST node or term list.
/// Every branch of compound expressions is validated against `ctl` before
/// constant folding removes unreachable terms, so `TRUE OR <unknown column>`
/// and `FALSE AND <bad literal>` both return
/// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
pub(crate) fn lower_expr(
    expr: &FilterExpr,
    ctl: &CompileContext<'_>,
    mut emit: impl FnMut(LoweredTerm) -> Result<()>,
) -> Result<()> {
    if let Some(pred) = expr.as_predicate() {
        return emit(lower_single_predicate(pred, ctl)?);
    }

    check_expr_limits(expr)?;
    let simplified = bind_and_simplify_expr(expr, ctl)?;

    // Split top-level `AND` into independent conjunctive terms.
    let mut stack = vec![simplified];
    while let Some(mut node) = stack.pop() {
        if let BoundExprNode::And(children) = &mut node {
            for child in children.drain(..).rev() {
                stack.push(child);
            }
            continue;
        }
        emit(lower_top_level_node(node, ctl)?)?;
    }
    Ok(())
}

/// Binds and lowers a single [`ColumnPredicate`] directly without allocating an
/// intermediate `Box<BoundExprLeaf>` except for group null checks that need a
/// [`CompiledExpr`].
fn lower_single_predicate(pred: &ColumnPredicate, ctl: &CompileContext<'_>) -> Result<LoweredTerm> {
    let binder = FilterBinder::from_ctl(ctl);
    match bind_single_leaf(pred, &binder, ctl)? {
        BoundExprLeaf::Physical { pred, .. } => Ok(LoweredTerm::Predicate(pred)),
        BoundExprLeaf::Virtual { pred, .. } => Ok(LoweredTerm::VirtualPredicate(pred)),
        leaf @ BoundExprLeaf::Group { .. } => {
            finalize_compound_expr(BoundExprNode::Leaf(Box::new(leaf)), ctl)
        }
    }
}

fn lower_top_level_node(mut node: BoundExprNode, ctl: &CompileContext<'_>) -> Result<LoweredTerm> {
    match &mut node {
        BoundExprNode::Literal(Some(true)) => Ok(LoweredTerm::AlwaysTrue),
        BoundExprNode::Literal(Some(false) | None) => Ok(LoweredTerm::AlwaysFalse),
        BoundExprNode::Leaf(leaf) => match leaf.as_mut() {
            BoundExprLeaf::Physical { pred, .. } => Ok(LoweredTerm::Predicate(pred.take())),
            BoundExprLeaf::Virtual { pred, .. } => Ok(LoweredTerm::VirtualPredicate(pred.take())),
            BoundExprLeaf::Group { .. } => finalize_compound_expr(node, ctl),
        },
        _ => finalize_compound_expr(node, ctl),
    }
}

fn check_expr_limits(root: &FilterExpr) -> Result<()> {
    let mut stack = vec![(root, 0usize)];
    let mut nodes = 0usize;
    while let Some((expr, depth)) = stack.pop() {
        if depth >= MAX_FILTER_DEPTH {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter expression nesting depth exceeds maximum of {MAX_FILTER_DEPTH}"
            )));
        }
        nodes += 1;
        if nodes > MAX_FILTER_NODES {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter expression node count exceeds maximum of {MAX_FILTER_NODES}"
            )));
        }
        match expr.as_node() {
            FilterExprNode::And(children) | FilterExprNode::Or(children) => {
                for child in children {
                    stack.push((child, depth + 1));
                }
            }
            FilterExprNode::Not(inner) => stack.push((inner, depth + 1)),
            FilterExprNode::Literal(_) | FilterExprNode::Predicate(_) => {}
            _ => {
                return crate::nyi(format_args!("FilterExprNode variant {:?}", expr.as_node()));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn flatten_and<'a>(root: &'a FilterExpr, out: &mut Vec<&'a FilterExpr>) {
    let mut stack = vec![root];
    while let Some(expr) = stack.pop() {
        match expr.as_node() {
            FilterExprNode::And(children) => {
                for child in children.iter().rev() {
                    stack.push(child);
                }
            }
            FilterExprNode::Or(children) if children.len() == 1 => {
                stack.push(&children[0]);
            }
            FilterExprNode::Not(inner) => match inner.as_node() {
                FilterExprNode::Not(double_inner) => stack.push(double_inner),
                _ => out.push(expr),
            },
            _ => out.push(expr),
        }
    }
}
