//! Lazy, short-circuiting window evaluator for compound [`WindowExprPlan`]s.
//!
//! Evaluates declarative three-valued [`WindowExprNode`] trees directly against
//! [`DecodeState`] and [`RowWindow`] without assembling an intermediate
//! `IrBatch`:
//! - Short-circuits `AND` and `OR` once every active row in the window is
//!   decided, leaving unvisited columns `WindowColumn::Undecoded` so their
//!   pages skip in O(1) via `pending_skips`.
//! - Restarts cleanly on the head slice if a lazy column decode triggers
//!   `split_open_window`, reusing already-decoded columns without re-decoding.

use std::time::Instant;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::BufPool;
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, BitSlice, IrColumn, IrData, Validity};

use super::filters::RowGroupFilterPlan;
use super::state::DecodeState;
use super::window::{RowWindow, WindowColumn};
use crate::filter::FilterOrder;
use crate::filter::eval::eval_virtual_leaf_mask;
use crate::filter::eval::materialized::struct_leaf;
use crate::filter::plan::{WindowExprLeaf, WindowExprNode, WindowExprPlan};
use crate::filter::predicate::PhysicalPredicateKind;
use crate::filter::truth::TruthMask;
use crate::selection::WindowSelection;
use crate::transform::{compact_shared_column, compact_validity};

#[expect(
    clippy::large_enum_variant,
    reason = "transient stack return value never stored in collections"
)]
enum LeafEval {
    Mask(TruthMask),
    SplitRestart,
    EmptyHead,
}

/// Evaluates `plan` over `win`'s surviving rows lazily with three-valued
/// short-circuiting.
///
/// Returns `Ok(None)` if a lazy column short-read split leaves `win.sel`
/// empty (with the tail already pushed onto `pending_windows`). Otherwise
/// returns `Ok(Some((mask, eval_nanos)))` where `mask.len() ==
/// win.sel.selected_count()` and `eval_nanos` measures predicate evaluation
/// and truth-mask combining excluding column decoding overhead (zero when
/// top-level adaptive filter ranking is inactive or single-filter).
pub(super) fn eval_physical_window_expr(
    plan: &WindowExprPlan,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    mut pool: Option<&mut BufPool>,
) -> Result<Option<(BitBuf, u64)>> {
    let measure_eval =
        chain.scan_plan.order() == FilterOrder::Adaptive && chain.run_order.len() > 1;
    let total_start = measure_eval.then(Instant::now);
    let mut decode_nanos: u64 = 0;

    loop {
        if win.sel.is_empty() {
            return Ok(None);
        }
        match eval_window_pass(
            plan,
            chain,
            state,
            win,
            file_row_offset,
            pool.as_deref_mut(),
            measure_eval,
            &mut decode_nanos,
        )? {
            LeafEval::Mask(mask) => {
                let eval_nanos =
                    total_start.map_or(0, |t0| elapsed_nanos(t0).saturating_sub(decode_nanos));
                return Ok(Some((mask.into_selection(), eval_nanos)));
            }
            LeafEval::SplitRestart => {}
            LeafEval::EmptyHead => {
                return Ok(None);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal iterative evaluator threading decode state, pool, and timing"
)]
fn eval_window_pass(
    plan: &WindowExprPlan,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    mut pool: Option<&mut BufPool>,
    measure_eval: bool,
    decode_nanos: &mut u64,
) -> Result<LeafEval> {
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

    let n = win.sel.selected_count();
    let mut work = Vec::with_capacity(8);
    work.push(Frame::Enter {
        node: plan.root(),
        top_level_where: true,
    });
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
                WindowExprNode::Leaf(leaf) => match eval_leaf(
                    leaf,
                    chain,
                    state,
                    win,
                    file_row_offset,
                    pool.as_deref_mut(),
                    measure_eval,
                    decode_nanos,
                )? {
                    LeafEval::Mask(m) => vals.push(m),
                    LeafEval::SplitRestart => return Ok(LeafEval::SplitRestart),
                    LeafEval::EmptyHead => return Ok(LeafEval::EmptyHead),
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
                let mask = vals.pop().expect("ApplyNot expects child").not();
                vals.push(mask);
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

    Ok(LeafEval::Mask(
        vals.pop().expect("window eval produces root mask"),
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal leaf evaluator threading decode state, pool, and timing"
)]
fn eval_leaf(
    leaf: &WindowExprLeaf,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    pool: Option<&mut BufPool>,
    measure_eval: bool,
    decode_nanos: &mut u64,
) -> Result<LeafEval> {
    match leaf {
        WindowExprLeaf::Virtual { pred } => {
            let mask = eval_virtual_leaf_mask(
                pred,
                state.row_group,
                file_row_offset,
                win.rg_start,
                &win.sel,
            )?;
            Ok(LeafEval::Mask(mask))
        }
        WindowExprLeaf::Group {
            col_idx,
            struct_path,
            condition,
        } => {
            let col_idx = *col_idx;
            let want = win.sel.len();
            let dec_start = measure_eval.then(Instant::now);
            if win.columns[col_idx].is_undecoded() {
                let ok = state.prepare_filter_columns(chain, win, &[col_idx], true, 2, pool)?;
                if let Some(t0) = dec_start {
                    *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                }
                if !ok {
                    return Ok(LeafEval::EmptyHead);
                }
                if win.sel.len() != want {
                    return Ok(LeafEval::SplitRestart);
                }
            } else {
                win.columns[col_idx].materialize(&state.columns[col_idx].ir_type)?;
                if let Some(t0) = dec_start {
                    *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                }
            }
            let mask = match &win.columns[col_idx] {
                WindowColumn::Selected { col, rel_pos } => {
                    debug_assert!(rel_pos.is_none());
                    eval_group_column(col, struct_path, condition)?
                }
                WindowColumn::Dense(col) => {
                    let full = eval_group_column(col, struct_path, condition)?;
                    if win.sel.is_all() {
                        full
                    } else {
                        TruthMask::new(win.sel.compact_mask(full.into_selection().mask()), None)
                    }
                }
                WindowColumn::Undecoded | WindowColumn::Consumed => {
                    unreachable!("group column decoded before evaluation")
                }
            };
            Ok(LeafEval::Mask(mask))
        }
        WindowExprLeaf::Physical {
            col_idx,
            struct_path,
            kind,
            is_two_valued,
        } => {
            let col_idx = *col_idx;
            let n = win.sel.selected_count();
            let want = win.sel.len();
            let is_non_nullable_flat = struct_path.is_empty()
                && state.columns[col_idx].nested.is_none()
                && !matches!(state.columns[col_idx].ir_type, IrType::Null)
                && state.columns[col_idx]
                    .leaves
                    .first()
                    .is_some_and(|l| l.descriptor.max_def_level() == 0);
            let two_valued_ok = *is_two_valued || is_non_nullable_flat;
            if two_valued_ok {
                match kind {
                    PhysicalPredicateKind::AlwaysTrue => {
                        return Ok(LeafEval::Mask(TruthMask::constant(n, true)));
                    }
                    PhysicalPredicateKind::AlwaysFalse => {
                        return Ok(LeafEval::Mask(TruthMask::constant(n, false)));
                    }
                    _ => {}
                }
            }

            let dec_start = measure_eval.then(Instant::now);
            if win.columns[col_idx].is_undecoded() {
                let ok = state.prepare_filter_columns(chain, win, &[col_idx], true, 2, pool)?;
                if let Some(t0) = dec_start {
                    *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                }
                if !ok {
                    return Ok(LeafEval::EmptyHead);
                }
                if win.sel.len() != want {
                    return Ok(LeafEval::SplitRestart);
                }
            } else {
                win.columns[col_idx].materialize(&state.columns[col_idx].ir_type)?;
                if let Some(t0) = dec_start {
                    *decode_nanos = decode_nanos.saturating_add(elapsed_nanos(t0));
                }
            }

            let root_ty = &state.columns[col_idx].ir_type;
            let mask = match &win.columns[col_idx] {
                WindowColumn::Selected { col, rel_pos } => {
                    debug_assert!(rel_pos.is_none());
                    eval_selected_physical(col, struct_path, kind, two_valued_ok)?
                }
                WindowColumn::Dense(col) => {
                    eval_dense_physical(col, root_ty, struct_path, kind, two_valued_ok, &win.sel)?
                }
                WindowColumn::Undecoded | WindowColumn::Consumed => {
                    unreachable!("physical filter column decoded before evaluation")
                }
            };
            Ok(LeafEval::Mask(mask))
        }
    }
}

fn eval_group_column(
    col: &IrColumn,
    struct_path: &[usize],
    condition: &PhysicalPredicateKind,
) -> Result<TruthMask> {
    let val = if struct_path.is_empty() {
        condition.evaluate_ir(col, None)?
    } else {
        let leaf = struct_leaf(col, struct_path)?;
        condition.evaluate_ir(leaf.column(), leaf.ancestor_mask())?
    };
    Ok(TruthMask::new(val, None))
}

fn eval_selected_physical(
    col: &IrColumn,
    struct_path: &[usize],
    kind: &PhysicalPredicateKind,
    two_valued_ok: bool,
) -> Result<TruthMask> {
    if struct_path.is_empty() {
        return eval_pred_truth(col, None, kind, two_valued_ok);
    }
    let leaf = struct_leaf(col, struct_path)?;
    eval_pred_truth(leaf.column(), leaf.ancestor_mask(), kind, two_valued_ok)
}

fn eval_dense_physical(
    col: &IrColumn,
    root_ty: &IrType,
    struct_path: &[usize],
    kind: &PhysicalPredicateKind,
    two_valued_ok: bool,
    sel: &WindowSelection,
) -> Result<TruthMask> {
    if sel.is_all() {
        return eval_selected_physical(col, struct_path, kind, two_valued_ok);
    }
    if struct_path.is_empty() {
        let compacted = compact_shared_column(col, root_ty, sel)?;
        eval_pred_truth(&compacted, None, kind, two_valued_ok)
    } else {
        let leaf = struct_leaf(col, struct_path)?;
        let leaf_ty = struct_field_type(root_ty, struct_path)?;
        let compacted = compact_shared_column(leaf.column(), leaf_ty, sel)?;
        let compact_ancestor = compact_opt_ancestor(leaf.ancestor_mask(), sel)?;
        eval_pred_truth(
            &compacted,
            compact_ancestor.as_ref().map(Validity::mask),
            kind,
            two_valued_ok,
        )
    }
}

fn eval_pred_truth(
    col: &IrColumn,
    ancestor: Option<BitSlice<'_>>,
    kind: &PhysicalPredicateKind,
    two_valued_ok: bool,
) -> Result<TruthMask> {
    let val = kind.evaluate_ir(col, ancestor)?;
    let all_known = two_valued_ok
        || (!matches!(col.data(), IrData::Null | IrData::Dict(_))
            && col.mask().is_none_or(|m| m.null_count() == 0)
            && ancestor.is_none_or(|m| m.null_count() == 0));
    let known = if all_known {
        None
    } else {
        Some(PhysicalPredicateKind::IsNotNull.evaluate_ir(col, ancestor)?)
    };
    Ok(TruthMask::new(val, known))
}

fn compact_opt_ancestor(
    ancestor: Option<BitSlice<'_>>,
    sel: &WindowSelection,
) -> Result<Option<Validity>> {
    let Some(mask) = ancestor else {
        return Ok(None);
    };
    match Validity::from_mask(mask)? {
        Some(v) => Ok(compact_validity(v, sel)?),
        None => Ok(None),
    }
}

fn struct_field_type<'a>(mut ty: &'a IrType, path: &[usize]) -> Result<&'a IrType> {
    for &idx in path {
        let IrType::Struct(fields) = ty else {
            return Err(ParquetError::general(
                "Struct filter path does not match column type",
            ));
        };
        ty = fields
            .get(idx)
            .ok_or_else(|| ParquetError::general("Struct filter child index out of bounds"))?
            .data_type();
    }
    Ok(ty)
}

#[inline]
fn elapsed_nanos(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}
