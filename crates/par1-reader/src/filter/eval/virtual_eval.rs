//! Zero-allocation row-level evaluation of virtual leaves and pure-virtual
//! [`WindowExprPlan`]s.

use par1_format::errors::Result;
use par1_ir::{BitBuf, BitBuilder};

use crate::file::footer::{checked_row_group_index_i64, checked_row_number_window_bounds};
use crate::filter::plan::{WindowExprLeaf, WindowExprNode, WindowExprPlan};
use crate::filter::predicate::{OrdPredicate, VirtualPredicate, VirtualPredicateKind};
use crate::filter::truth::TruthMask;
use crate::selection::WindowSelection;
use crate::settings::VirtualColumnKind;

/// Evaluates a single virtual predicate over the selected rows of `sel`
/// directly into a two-valued [`TruthMask`] without materializing a column.
pub(crate) fn eval_virtual_leaf_mask(
    pred: &VirtualPredicate,
    row_group: usize,
    file_row_offset: i64,
    rg_start: usize,
    sel: &WindowSelection,
) -> Result<TruthMask> {
    let n = sel.selected_count();
    if n == 0 {
        return Ok(TruthMask::constant(0, false));
    }
    let ord = match &pred.kind {
        VirtualPredicateKind::AlwaysTrue => return Ok(TruthMask::constant(n, true)),
        VirtualPredicateKind::AlwaysFalse => return Ok(TruthMask::constant(n, false)),
        VirtualPredicateKind::Ord(ord) => ord,
    };
    match pred.target {
        VirtualColumnKind::RowGroupIndex => {
            let rg_i64 = checked_row_group_index_i64(row_group, "VirtualColumn::RowGroupIndex")?;
            Ok(TruthMask::constant(n, ord.matches_i64(rg_i64)))
        }
        VirtualColumnKind::RowNumber { offset } => {
            let view = sel.as_view();
            let Some(bounds) = view.selected_bounds() else {
                return Ok(TruthMask::constant(0, false));
            };
            let (base, _) = checked_row_number_window_bounds(
                row_group,
                file_row_offset,
                offset,
                rg_start,
                bounds.end - 1,
                "VirtualColumn::RowNumber",
            )?;
            let mut bb = BitBuilder::new(n);
            for run in view.iter_runs() {
                let run_len = run.end - run.start;
                let run_lo = base + run.start as i64;
                let run_hi = base + (run.end - 1) as i64;
                match ord {
                    OrdPredicate::Range { lower, upper } => {
                        let lo = lower.map_or(run_lo, |l| l.max(run_lo));
                        let hi = upper.map_or(run_hi, |u| u.min(run_hi));
                        if lo > hi {
                            bb.append_n(run_len, false);
                        } else {
                            let pre = (i128::from(lo) - i128::from(run_lo)) as usize;
                            let mid = (i128::from(hi) - i128::from(lo)) as usize + 1;
                            let post = run_len - pre - mid;
                            bb.append_n(pre, false);
                            bb.append_n(mid, true);
                            bb.append_n(post, false);
                        }
                    }
                    OrdPredicate::Eq(target) | OrdPredicate::NotEq(target) => {
                        let keep_match = !ord.is_negated();
                        if *target < run_lo || *target > run_hi {
                            bb.append_n(run_len, !keep_match);
                        } else {
                            let pos = (i128::from(*target) - i128::from(run_lo)) as usize;
                            bb.append_n(pos, !keep_match);
                            bb.append(keep_match);
                            bb.append_n(run_len - pos - 1, !keep_match);
                        }
                    }
                    OrdPredicate::In(sorted) | OrdPredicate::NotIn(sorted) => {
                        let keep_match = !ord.is_negated();
                        let lo_pos = sorted.partition_point(|&v| v < run_lo);
                        let hi_pos = lo_pos + sorted[lo_pos..].partition_point(|&v| v <= run_hi);
                        let hits = &sorted[lo_pos..hi_pos];
                        if hits.is_empty() {
                            bb.append_n(run_len, !keep_match);
                        } else {
                            let mut cursor = 0usize;
                            for &v in hits {
                                let pos = (i128::from(v) - i128::from(run_lo)) as usize;
                                bb.append_n(pos - cursor, !keep_match);
                                bb.append(keep_match);
                                cursor = pos + 1;
                            }
                            bb.append_n(run_len - cursor, !keep_match);
                        }
                    }
                }
            }
            Ok(TruthMask::new(bb.finish_bit_buf(), None))
        }
    }
}

/// Evaluates a pure-virtual [`WindowExprPlan`] directly over `sel` with
/// short-circuiting and zero column materialization.
pub(crate) fn eval_virtual_window_expr(
    plan: &WindowExprPlan,
    row_group: usize,
    file_row_offset: i64,
    rg_start: usize,
    sel: &WindowSelection,
) -> Result<BitBuf> {
    enum Frame<'a> {
        Enter {
            node: &'a WindowExprNode,
            top_level_where: bool,
        },
        ApplyNot,
        StepAnd {
            children: &'a [WindowExprNode],
            next_idx: usize,
            top_level_where: bool,
            has_pushed_active: bool,
        },
        StepOr {
            children: &'a [WindowExprNode],
            next_idx: usize,
            top_level_where: bool,
            has_pushed_active: bool,
        },
    }

    let n = sel.selected_count();
    let mut work = vec![Frame::Enter {
        node: plan.root(),
        top_level_where: true,
    }];
    let mut vals: Vec<TruthMask> = Vec::new();
    let mut active_stack: Vec<BitBuf> = Vec::new();

    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter {
                node,
                top_level_where,
            } => match node {
                WindowExprNode::Literal(Some(v)) => vals.push(TruthMask::constant(n, *v)),
                WindowExprNode::Literal(None) => vals.push(TruthMask::unknown(n)),
                WindowExprNode::Leaf(leaf) => match leaf.as_ref() {
                    WindowExprLeaf::Virtual { pred } => {
                        vals.push(eval_virtual_leaf_mask(
                            pred,
                            row_group,
                            file_row_offset,
                            rg_start,
                            sel,
                        )?);
                    }
                    WindowExprLeaf::Physical { .. } | WindowExprLeaf::Group { .. } => {
                        unreachable!("pure-virtual WindowExprPlan cannot contain physical leaves");
                    }
                },
                WindowExprNode::Not(inner) => {
                    work.push(Frame::ApplyNot);
                    work.push(Frame::Enter {
                        node: inner,
                        top_level_where: false,
                    });
                }
                WindowExprNode::And(children) => {
                    if children.is_empty() {
                        vals.push(TruthMask::constant(n, true));
                    } else if children.len() == 1 {
                        work.push(Frame::Enter {
                            node: &children[0],
                            top_level_where,
                        });
                    } else {
                        work.push(Frame::StepAnd {
                            children,
                            next_idx: 1,
                            top_level_where,
                            has_pushed_active: false,
                        });
                        work.push(Frame::Enter {
                            node: &children[0],
                            top_level_where,
                        });
                    }
                }
                WindowExprNode::Or(children) => {
                    if children.is_empty() {
                        vals.push(TruthMask::constant(n, false));
                    } else if children.len() == 1 {
                        work.push(Frame::Enter {
                            node: &children[0],
                            top_level_where,
                        });
                    } else {
                        work.push(Frame::StepOr {
                            children,
                            next_idx: 1,
                            top_level_where,
                            has_pushed_active: false,
                        });
                        work.push(Frame::Enter {
                            node: &children[0],
                            top_level_where,
                        });
                    }
                }
            },
            Frame::ApplyNot => {
                let mask = vals.pop().expect("ApplyNot expects child");
                vals.push(mask.not());
            }
            Frame::StepAnd {
                children,
                next_idx,
                top_level_where,
                has_pushed_active,
            } => {
                let child_mask = vals.pop().expect("StepAnd expects child");
                let acc = if next_idx == 1 {
                    child_mask
                } else {
                    vals.pop()
                        .expect("StepAnd expects accumulator")
                        .and(&child_mask)
                };
                if next_idx >= children.len() {
                    if has_pushed_active {
                        active_stack.pop();
                    }
                    vals.push(acc);
                    continue;
                }
                let prev_act = active_stack.last().map(BitBuf::mask);
                let Some((next_active, _)) = acc.narrow_and_active_opt(prev_act, top_level_where)
                else {
                    if has_pushed_active {
                        active_stack.pop();
                    }
                    vals.push(acc);
                    continue;
                };
                if has_pushed_active {
                    *active_stack.last_mut().expect("pushed active") = next_active;
                } else {
                    active_stack.push(next_active);
                }
                vals.push(acc);
                work.push(Frame::StepAnd {
                    children,
                    next_idx: next_idx + 1,
                    top_level_where,
                    has_pushed_active: true,
                });
                work.push(Frame::Enter {
                    node: &children[next_idx],
                    top_level_where,
                });
            }
            Frame::StepOr {
                children,
                next_idx,
                top_level_where,
                has_pushed_active,
            } => {
                let child_mask = vals.pop().expect("StepOr expects child");
                let acc = if next_idx == 1 {
                    child_mask
                } else {
                    vals.pop()
                        .expect("StepOr expects accumulator")
                        .or(&child_mask)
                };
                if next_idx >= children.len() {
                    if has_pushed_active {
                        active_stack.pop();
                    }
                    vals.push(acc);
                    continue;
                }
                let prev_act = active_stack.last().map(BitBuf::mask);
                let Some((next_active, _)) = acc.narrow_or_active_opt(prev_act) else {
                    if has_pushed_active {
                        active_stack.pop();
                    }
                    vals.push(acc);
                    continue;
                };
                if has_pushed_active {
                    *active_stack.last_mut().expect("pushed active") = next_active;
                } else {
                    active_stack.push(next_active);
                }
                vals.push(acc);
                work.push(Frame::StepOr {
                    children,
                    next_idx: next_idx + 1,
                    top_level_where,
                    has_pushed_active: true,
                });
                work.push(Frame::Enter {
                    node: &children[next_idx],
                    top_level_where,
                });
            }
        }
    }

    Ok(vals
        .pop()
        .expect("virtual expr eval produces root")
        .into_selection())
}
