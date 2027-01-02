//! Metadata-agnostic three-valued expression specialization and leaf collection.

use par1_format::errors::Result;

use crate::filter::predicate::{PhysicalPredicate, PhysicalPredicateKind};
use crate::filter::truth::TruthSet;

use super::expr::{BoundExprLeaf, BoundExprNode, CompiledExpr};
use super::implied::{Implied, extract_implied};
use super::simplify::simplify_expr;

/// Outcome of pruning a [`CompiledExpr`] against one row group's
/// metadata (footer statistics, virtual row range, or Bloom filters).
#[derive(Debug)]
pub(crate) enum ExprPruneOutcome {
    /// No row in this row group can make the expression `TRUE`.
    Excluded,
    /// Every row in this row group makes the expression `TRUE`.
    AllMatched,
    /// Expression stays active on this row group; `Some(state)` holds a
    /// simplified per-RG expression dropping dead branches/columns.
    Keep(Option<ResidualExpr>),
}

/// Row-group-specialized expression state built when statistics or Bloom
/// filters eliminate one or more branches/columns of a [`CompiledExpr`].
#[derive(Debug, Clone)]
pub(crate) struct ResidualExpr {
    simplified: BoundExprNode,
    implied_preds: Vec<PhysicalPredicate>,
    /// Sorted unique physical root slots (`0..num_physical_roots`) still
    /// referenced by `simplified`.
    active_physical_roots: Vec<usize>,
    /// Sorted unique virtual slots (`0..num_virtual`) still referenced by
    /// `simplified`.
    active_virtual_slots: Vec<usize>,
}

impl ResidualExpr {
    /// Necessary physical predicates implied by this row group's simplified
    /// expression (sound for exclusion only).
    #[inline]
    pub(crate) fn implied_preds(&self) -> &[PhysicalPredicate] {
        &self.implied_preds
    }

    /// Simplified per-row-group expression tree.
    #[inline]
    pub(crate) fn simplified(&self) -> &BoundExprNode {
        &self.simplified
    }

    /// Sorted unique physical root slots still referenced by `simplified`.
    #[inline]
    pub(crate) fn active_physical_roots(&self) -> &[usize] {
        &self.active_physical_roots
    }

    /// Sorted unique virtual slots still referenced by `simplified`.
    #[inline]
    pub(crate) fn active_virtual_slots(&self) -> &[usize] {
        &self.active_virtual_slots
    }
}

impl CompiledExpr {
    /// Evaluates three-valued [`TruthSet`] bounds bottom-up over `root` using
    /// `eval_leaf` for each leaf, folding proven-constant subtrees (and any
    /// non-`TRUE`-reachable subtree at top-level WHERE) into a simplified
    /// [`ResidualExpr`] when any branch simplifies.
    pub(crate) fn eval_and_specialize_with(
        &self,
        root: &BoundExprNode,
        mut eval_leaf: impl FnMut(&BoundExprLeaf) -> Result<TruthSet>,
    ) -> Result<ExprPruneOutcome> {
        // Pass 1: evaluate TruthSet bottom-up (zero tree cloning unless a sub-node simplifies).
        enum EvalFrame<'a> {
            Enter {
                node: &'a BoundExprNode,
                top_level_where: bool,
            },
            EvalNot {
                top_level_where: bool,
            },
            EvalAnd {
                n: usize,
                top_level_where: bool,
            },
            EvalOr {
                n: usize,
                top_level_where: bool,
            },
        }

        let mut work = vec![EvalFrame::Enter {
            node: root,
            top_level_where: true,
        }];
        let mut vals: Vec<TruthSet> = Vec::new();
        let mut leaf_truths: Vec<TruthSet> = Vec::new();
        let mut any_simplifiable = false;

        while let Some(frame) = work.pop() {
            match frame {
                EvalFrame::Enter {
                    node,
                    top_level_where,
                } => match node {
                    BoundExprNode::Literal(v) => vals.push(TruthSet::from_literal(*v)),
                    BoundExprNode::Leaf(leaf) => {
                        let truth = eval_leaf(leaf)?;
                        if truth.as_constant().is_some()
                            || (top_level_where && !truth.may_be_true())
                        {
                            any_simplifiable = true;
                        }
                        leaf_truths.push(truth);
                        vals.push(truth);
                    }
                    BoundExprNode::Not(inner) => {
                        work.push(EvalFrame::EvalNot { top_level_where });
                        work.push(EvalFrame::Enter {
                            node: inner,
                            top_level_where: false,
                        });
                    }
                    BoundExprNode::And(children) => {
                        work.push(EvalFrame::EvalAnd {
                            n: children.len(),
                            top_level_where,
                        });
                        for child in children.iter().rev() {
                            work.push(EvalFrame::Enter {
                                node: child,
                                top_level_where,
                            });
                        }
                    }
                    BoundExprNode::Or(children) => {
                        work.push(EvalFrame::EvalOr {
                            n: children.len(),
                            top_level_where,
                        });
                        for child in children.iter().rev() {
                            work.push(EvalFrame::Enter {
                                node: child,
                                top_level_where,
                            });
                        }
                    }
                },
                EvalFrame::EvalNot { top_level_where } => {
                    let t = vals.pop().expect("EvalNot expects child").not();
                    if !work.is_empty()
                        && (t.as_constant().is_some() || (top_level_where && !t.may_be_true()))
                    {
                        any_simplifiable = true;
                    }
                    vals.push(t);
                }
                EvalFrame::EvalAnd { n, top_level_where } => {
                    let start = vals.len() - n;
                    let mut acc = TruthSet::TRUE;
                    for t in vals.drain(start..) {
                        acc = acc.and(t);
                    }
                    if !work.is_empty()
                        && (acc.as_constant().is_some() || (top_level_where && !acc.may_be_true()))
                    {
                        any_simplifiable = true;
                    }
                    vals.push(acc);
                }
                EvalFrame::EvalOr { n, top_level_where } => {
                    let start = vals.len() - n;
                    let mut acc = TruthSet::FALSE;
                    for t in vals.drain(start..) {
                        acc = acc.or(t);
                    }
                    if !work.is_empty()
                        && (acc.as_constant().is_some() || (top_level_where && !acc.may_be_true()))
                    {
                        any_simplifiable = true;
                    }
                    vals.push(acc);
                }
            }
        }

        let root_truth = vals.pop().expect("truth evaluation produces root");
        if !root_truth.may_be_true() {
            return Ok(ExprPruneOutcome::Excluded);
        }
        if root_truth.is_definitely_true() {
            return Ok(ExprPruneOutcome::AllMatched);
        }
        if !any_simplifiable {
            return Ok(ExprPruneOutcome::Keep(None));
        }

        // Pass 2: specialize by replacing proven-constant subtrees (and any
        // non-TRUE-reachable subtree when `top_level_where` holds), reusing
        // Pass 1 leaf truth sets without re-reading statistics or Bloom filters.
        let specialized = specialize_node(root, &leaf_truths);
        let simplified = simplify_expr(specialized);

        match &simplified {
            BoundExprNode::Literal(Some(true)) => return Ok(ExprPruneOutcome::AllMatched),
            BoundExprNode::Literal(Some(false) | None) => return Ok(ExprPruneOutcome::Excluded),
            _ => {}
        }

        let implied_preds = match extract_implied(&simplified) {
            Implied::Unsat => return Ok(ExprPruneOutcome::Excluded),
            Implied::Constraints(preds) => preds,
        };
        let (active_physical_roots, active_virtual_slots) = collect_active_slots(
            &simplified,
            self.num_physical_roots(),
            self.num_virtual_slots(),
        );

        Ok(ExprPruneOutcome::Keep(Some(ResidualExpr {
            simplified,
            implied_preds,
            active_physical_roots,
            active_virtual_slots,
        })))
    }
}

fn specialize_node(root: &BoundExprNode, leaf_truths: &[TruthSet]) -> BoundExprNode {
    enum Frame<'a> {
        Enter {
            node: &'a BoundExprNode,
            top_level_where: bool,
        },
        BuildNot {
            top_level_where: bool,
        },
        BuildAnd {
            n: usize,
            top_level_where: bool,
        },
        BuildOr {
            n: usize,
            top_level_where: bool,
        },
    }

    let fold_by_truth =
        |node: BoundExprNode, truth: TruthSet, top_level_where: bool| -> BoundExprNode {
            if let Some(c) = truth.as_constant() {
                BoundExprNode::Literal(c.into_literal())
            } else if top_level_where && !truth.may_be_true() {
                BoundExprNode::Literal(Some(false))
            } else {
                node
            }
        };

    let mut work = vec![Frame::Enter {
        node: root,
        top_level_where: true,
    }];
    let mut out: Vec<(BoundExprNode, TruthSet)> = Vec::new();
    let mut leaf_cursor = 0usize;

    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter {
                node,
                top_level_where,
            } => match node {
                BoundExprNode::Literal(v) => {
                    let t = TruthSet::from_literal(*v);
                    out.push((
                        fold_by_truth(BoundExprNode::Literal(*v), t, top_level_where),
                        t,
                    ));
                }
                BoundExprNode::Leaf(leaf) => {
                    let t = leaf_truths[leaf_cursor];
                    leaf_cursor += 1;
                    let specialized =
                        fold_by_truth(BoundExprNode::Leaf(leaf.clone()), t, top_level_where);
                    out.push((specialized, t));
                }
                BoundExprNode::Not(inner) => {
                    work.push(Frame::BuildNot { top_level_where });
                    work.push(Frame::Enter {
                        node: inner,
                        top_level_where: false,
                    });
                }
                BoundExprNode::And(children) => {
                    work.push(Frame::BuildAnd {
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
                    work.push(Frame::BuildOr {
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
            },
            Frame::BuildNot { top_level_where } => {
                let (inner, inner_t) = out.pop().expect("BuildNot expects child");
                let t = inner_t.not();
                let node = fold_by_truth(BoundExprNode::Not(Box::new(inner)), t, top_level_where);
                out.push((node, t));
            }
            Frame::BuildAnd { n, top_level_where } => {
                let start = out.len() - n;
                let mut children = Vec::with_capacity(n);
                let mut acc_t = TruthSet::TRUE;
                for (child, ct) in out.drain(start..) {
                    acc_t = acc_t.and(ct);
                    children.push(child);
                }
                let node = fold_by_truth(BoundExprNode::And(children), acc_t, top_level_where);
                out.push((node, acc_t));
            }
            Frame::BuildOr { n, top_level_where } => {
                let start = out.len() - n;
                let mut children = Vec::with_capacity(n);
                let mut acc_t = TruthSet::FALSE;
                for (child, ct) in out.drain(start..) {
                    acc_t = acc_t.or(ct);
                    children.push(child);
                }
                let node = fold_by_truth(BoundExprNode::Or(children), acc_t, top_level_where);
                out.push((node, acc_t));
            }
        }
    }

    debug_assert_eq!(leaf_cursor, leaf_truths.len());
    out.pop().expect("specialize_node produces root").0
}

fn collect_active_slots(
    root: &BoundExprNode,
    num_physical_roots: usize,
    num_virtual_slots: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut phys_seen = vec![false; num_physical_roots];
    let mut virt_seen = vec![false; num_virtual_slots];
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            BoundExprNode::Literal(_) => {}
            BoundExprNode::Not(inner) => stack.push(inner),
            BoundExprNode::And(children) | BoundExprNode::Or(children) => {
                stack.extend(children.iter())
            }
            BoundExprNode::Leaf(leaf) => match leaf.as_ref() {
                BoundExprLeaf::Physical { batch_root, .. }
                | BoundExprLeaf::Group { batch_root, .. } => {
                    phys_seen[*batch_root] = true;
                }
                BoundExprLeaf::Virtual { virtual_slot, .. } => {
                    virt_seen[*virtual_slot] = true;
                }
            },
        }
    }
    let phys = phys_seen
        .into_iter()
        .enumerate()
        .filter_map(|(i, used)| used.then_some(i))
        .collect();
    let virt = virt_seen
        .into_iter()
        .enumerate()
        .filter_map(|(i, used)| used.then_some(i))
        .collect();
    (phys, virt)
}

/// Outcome of specializing a [`BoundExprNode`] against precomputed leaf truth
/// sets for a row-group interval.
#[derive(Debug)]
pub(crate) enum IntervalLeafSpecialize {
    /// Expression proved `TRUE` for every row in the interval.
    AllMatched,
    /// Expression proved non-`TRUE` (`FALSE` or `UNKNOWN`) at top-level WHERE.
    Excluded,
    /// Simplified residual expression state for the interval.
    Residual(ResidualExpr),
}

/// Specializes `root` against `leaf_truths` (one [`TruthSet`] per
/// [`BoundExprNode::Leaf`] in pre-order traversal of `root`), folding proven
/// constants and top-level non-`TRUE` subtrees and simplifying the residual.
pub(crate) fn specialize_expr_for_interval(
    root: &BoundExprNode,
    leaf_truths: &[TruthSet],
    num_physical_roots: usize,
    num_virtual_slots: usize,
) -> IntervalLeafSpecialize {
    let specialized = specialize_node(root, leaf_truths);
    let simplified = simplify_expr(specialized);
    match &simplified {
        BoundExprNode::Literal(Some(true)) => return IntervalLeafSpecialize::AllMatched,
        BoundExprNode::Literal(Some(false) | None) => return IntervalLeafSpecialize::Excluded,
        _ => {}
    }
    let implied_preds = match extract_implied(&simplified) {
        Implied::Unsat => return IntervalLeafSpecialize::Excluded,
        Implied::Constraints(preds) => preds,
    };
    let (active_physical_roots, active_virtual_slots) =
        collect_active_slots(&simplified, num_physical_roots, num_virtual_slots);
    IntervalLeafSpecialize::Residual(ResidualExpr {
        simplified,
        implied_preds,
        active_physical_roots,
        active_virtual_slots,
    })
}

/// Collects sorted, unique Parquet leaf indices referenced by physical
/// primitive and group leaves in `root`.
pub(crate) fn collect_expr_physical_leaves(root: &BoundExprNode, out: &mut Vec<usize>) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            BoundExprNode::Literal(_) => {}
            BoundExprNode::Not(inner) => stack.push(inner),
            BoundExprNode::And(children) | BoundExprNode::Or(children) => {
                stack.extend(children.iter())
            }
            BoundExprNode::Leaf(leaf) => match leaf.as_ref() {
                BoundExprLeaf::Physical { pred, .. } => out.push(pred.target.leaf),
                BoundExprLeaf::Group { anchor_leaf, .. } => out.push(*anchor_leaf),
                BoundExprLeaf::Virtual { .. } => {}
            },
        }
    }
    par1_ir::sort::sort_usize(out);
    out.dedup();
}

/// Collects Parquet leaf indices eligible for page-level `ColumnIndex`
/// evaluation across `root` (both physical primitive leaves and non-trivial
/// struct `Group` anchor leaves).
pub(crate) fn collect_page_index_leaves(root: &BoundExprNode, out: &mut Vec<usize>) {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            BoundExprNode::Literal(_) => {}
            BoundExprNode::Not(inner) => stack.push(inner),
            BoundExprNode::And(children) | BoundExprNode::Or(children) => {
                stack.extend(children.iter())
            }
            BoundExprNode::Leaf(leaf) => match leaf.as_ref() {
                BoundExprLeaf::Physical { pred, .. } => {
                    if !matches!(
                        pred.kind,
                        PhysicalPredicateKind::AlwaysTrue | PhysicalPredicateKind::AlwaysFalse
                    ) {
                        out.push(pred.target.leaf);
                    }
                }
                BoundExprLeaf::Group {
                    anchor_leaf,
                    is_struct: true,
                    is_null_pred,
                    null_allowed,
                    ..
                } if !*null_allowed || *is_null_pred => {
                    out.push(*anchor_leaf);
                }
                BoundExprLeaf::Group { .. } | BoundExprLeaf::Virtual { .. } => {}
            },
        }
    }
}
