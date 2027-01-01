//! Necessary-condition extraction (`root == TRUE => pred == TRUE`) from a
//! compound [`BoundExprNode`], bounded iteratively without DNF/CNF expansion.

use crate::filter::predicate::{PhysicalPredicate, PhysicalPredicateKind};

use super::expr::{BoundExprLeaf, BoundExprNode};

/// Maximum distinct physical leaf constraints tracked per node during
/// necessary-condition extraction so planning stays linear in tree size.
const MAX_IMPLIED_LEAVES: usize = 32;

/// Necessary physical predicates implied when an expression evaluates to `TRUE`.
pub(crate) enum Implied {
    /// Expression is proven unsatisfiable (`FALSE` or `UNKNOWN` everywhere).
    Unsat,
    /// Sound necessary predicates (at most [`MAX_IMPLIED_LEAVES`] distinct leaves).
    Constraints(Vec<PhysicalPredicate>),
}

/// Extracts sound necessary single-column physical predicates (`root == TRUE =>
/// pred == TRUE`) from `root` iteratively without DNF/CNF blowup.
pub(crate) fn extract_implied(root: &BoundExprNode) -> Implied {
    enum Frame<'a> {
        Enter(&'a BoundExprNode),
        MergeAnd(usize),
        MergeOr(usize),
    }

    let mut work = vec![Frame::Enter(root)];
    let mut vals: Vec<Implied> = Vec::new();

    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter(node) => match node {
                BoundExprNode::Literal(Some(true)) => vals.push(Implied::Constraints(Vec::new())),
                BoundExprNode::Literal(Some(false) | None) => vals.push(Implied::Unsat),
                BoundExprNode::Not(_) => vals.push(Implied::Constraints(Vec::new())),
                BoundExprNode::Leaf(leaf) => match leaf.as_ref() {
                    BoundExprLeaf::Physical { pred, .. } => match &pred.kind {
                        PhysicalPredicateKind::AlwaysTrue => {
                            vals.push(Implied::Constraints(Vec::new()))
                        }
                        PhysicalPredicateKind::AlwaysFalse => vals.push(Implied::Unsat),
                        _ => vals.push(Implied::Constraints(vec![pred.clone()])),
                    },
                    BoundExprLeaf::Group { .. } | BoundExprLeaf::Virtual { .. } => {
                        vals.push(Implied::Constraints(Vec::new()));
                    }
                },
                BoundExprNode::And(children) => {
                    work.push(Frame::MergeAnd(children.len()));
                    for child in children.iter().rev() {
                        work.push(Frame::Enter(child));
                    }
                }
                BoundExprNode::Or(children) => {
                    work.push(Frame::MergeOr(children.len()));
                    for child in children.iter().rev() {
                        work.push(Frame::Enter(child));
                    }
                }
            },
            Frame::MergeAnd(n) => {
                let start = vals.len() - n;
                let merged = merge_implied_and(vals.drain(start..));
                vals.push(merged);
            }
            Frame::MergeOr(n) => {
                let start = vals.len() - n;
                let merged = merge_implied_or(vals.drain(start..));
                vals.push(merged);
            }
        }
    }

    vals.pop().expect("extract_implied produces root")
}

fn merge_implied_and(items: impl Iterator<Item = Implied>) -> Implied {
    let mut acc: Vec<PhysicalPredicate> = Vec::new();
    let mut unsat = false;
    for item in items {
        let preds = match item {
            Implied::Unsat => {
                unsat = true;
                continue;
            }
            Implied::Constraints(p) => p,
        };
        if unsat {
            continue;
        }
        for pred in preds {
            if let Some(pos) = acc.iter().position(|p| p.target.leaf == pred.target.leaf) {
                if let Some(inter) = acc[pos].intersect_exact(&pred) {
                    if matches!(inter.kind, PhysicalPredicateKind::AlwaysFalse) {
                        unsat = true;
                        break;
                    }
                    acc[pos] = inter;
                }
            } else if acc.len() < MAX_IMPLIED_LEAVES {
                acc.push(pred);
            }
        }
    }
    if unsat {
        Implied::Unsat
    } else {
        acc.retain(|p| !matches!(p.kind, PhysicalPredicateKind::AlwaysTrue));
        Implied::Constraints(acc)
    }
}

fn merge_implied_or(items: impl Iterator<Item = Implied>) -> Implied {
    let mut acc: Option<Vec<PhysicalPredicate>> = None;
    for item in items {
        let preds = match item {
            Implied::Unsat => continue,
            Implied::Constraints(p) => p,
        };
        match &mut acc {
            None => acc = Some(preds),
            Some(cur) => {
                let mut next = Vec::with_capacity(cur.len().min(preds.len()));
                for existing in cur.drain(..) {
                    if let Some(rhs) = preds.iter().find(|p| p.target.leaf == existing.target.leaf)
                        && let Some(bound) = existing.union_bound(rhs)
                        && !matches!(bound.kind, PhysicalPredicateKind::AlwaysTrue)
                    {
                        next.push(bound);
                    }
                }
                *cur = next;
            }
        }
    }
    match acc {
        None => Implied::Unsat,
        Some(preds) => Implied::Constraints(preds),
    }
}
