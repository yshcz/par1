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

/// Reusable per-row-group scratch stacks for [`eval_physical_window_expr`],
/// avoiding fresh `Vec` allocations on every row window.
#[derive(Default)]
pub(super) struct ExprEvalScratch {
    vals: Vec<TruthMask>,
    active_stack: Vec<(BitBuf, usize)>,
}

impl std::fmt::Debug for ExprEvalScratch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExprEvalScratch")
            .field("vals_cap", &self.vals.capacity())
            .field("active_cap", &self.active_stack.capacity())
            .finish()
    }
}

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
    scratch: &mut ExprEvalScratch,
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
            scratch,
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
    reason = "internal iterative evaluator threading decode state, pool, and scratch"
)]
fn eval_window_pass(
    plan: &WindowExprPlan,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    mut pool: Option<&mut BufPool>,
    scratch: &mut ExprEvalScratch,
    measure_eval: bool,
    decode_nanos: &mut u64,
) -> Result<LeafEval> {
    enum Frame<'a> {
        Enter {
            node: &'a WindowExprNode,
            top_level_where: bool,
        },
        ApplyNot {
            top_level_where: bool,
        },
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
    scratch.vals.clear();
    scratch.active_stack.clear();

    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter {
                node,
                top_level_where,
            } => match node {
                WindowExprNode::Literal(Some(v)) => scratch.vals.push(TruthMask::constant(n, *v)),
                WindowExprNode::Literal(None) => scratch.vals.push(if top_level_where {
                    TruthMask::constant(n, false)
                } else {
                    TruthMask::unknown(n)
                }),
                WindowExprNode::Leaf(leaf) => {
                    let active = scratch
                        .active_stack
                        .last()
                        .map(|(buf, count)| (buf.mask(), *count));
                    match eval_leaf(
                        leaf,
                        chain,
                        state,
                        win,
                        file_row_offset,
                        active,
                        top_level_where,
                        pool.as_deref_mut(),
                        measure_eval,
                        decode_nanos,
                    )? {
                        LeafEval::Mask(m) => scratch.vals.push(m),
                        LeafEval::SplitRestart => {
                            scratch.vals.clear();
                            scratch.active_stack.clear();
                            return Ok(LeafEval::SplitRestart);
                        }
                        LeafEval::EmptyHead => {
                            scratch.vals.clear();
                            scratch.active_stack.clear();
                            return Ok(LeafEval::EmptyHead);
                        }
                    }
                }
                WindowExprNode::Not(inner) => {
                    work.push(Frame::ApplyNot { top_level_where });
                    work.push(Frame::Enter {
                        node: inner,
                        top_level_where: false,
                    });
                }
                WindowExprNode::And(children) => {
                    if children.is_empty() {
                        scratch.vals.push(TruthMask::constant(n, true));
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
                        scratch.vals.push(TruthMask::constant(n, false));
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
            Frame::ApplyNot { top_level_where } => {
                let mask = scratch.vals.pop().expect("ApplyNot expects child").not();
                scratch.vals.push(if top_level_where {
                    mask.drop_known()
                } else {
                    mask
                });
            }
            Frame::StepAnd {
                children,
                next_idx,
                top_level_where,
                has_pushed_active,
            } => {
                let child_mask = scratch.vals.pop().expect("StepAnd expects child");
                let acc = if next_idx == 1 {
                    child_mask
                } else {
                    scratch
                        .vals
                        .pop()
                        .expect("StepAnd expects accumulator")
                        .and(&child_mask)
                };
                if next_idx >= children.len() {
                    if has_pushed_active {
                        scratch.active_stack.pop();
                    }
                    scratch.vals.push(acc);
                    continue;
                }
                let prev_act = scratch.active_stack.last().map(|(b, _)| b.mask());
                let Some((next_active, remaining)) =
                    acc.narrow_and_active_opt(prev_act, top_level_where)
                else {
                    if has_pushed_active {
                        scratch.active_stack.pop();
                    }
                    scratch.vals.push(acc);
                    continue;
                };
                if has_pushed_active {
                    *scratch.active_stack.last_mut().expect("pushed active") =
                        (next_active, remaining);
                } else {
                    scratch.active_stack.push((next_active, remaining));
                }
                scratch.vals.push(acc);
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
                let child_mask = scratch.vals.pop().expect("StepOr expects child");
                let acc = if next_idx == 1 {
                    child_mask
                } else {
                    scratch
                        .vals
                        .pop()
                        .expect("StepOr expects accumulator")
                        .or(&child_mask)
                };
                if next_idx >= children.len() {
                    if has_pushed_active {
                        scratch.active_stack.pop();
                    }
                    scratch.vals.push(acc);
                    continue;
                }
                let prev_act = scratch.active_stack.last().map(|(b, _)| b.mask());
                let Some((next_active, remaining)) = acc.narrow_or_active_opt(prev_act) else {
                    if has_pushed_active {
                        scratch.active_stack.pop();
                    }
                    scratch.vals.push(acc);
                    continue;
                };
                if has_pushed_active {
                    *scratch.active_stack.last_mut().expect("pushed active") =
                        (next_active, remaining);
                } else {
                    scratch.active_stack.push((next_active, remaining));
                }
                scratch.vals.push(acc);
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
        scratch.vals.pop().expect("window eval produces root mask"),
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal leaf evaluator threading window, decode state, and pool"
)]
fn eval_leaf(
    leaf: &WindowExprLeaf,
    chain: &RowGroupFilterPlan,
    state: &mut DecodeState,
    win: &mut RowWindow,
    file_row_offset: i64,
    active: Option<(BitSlice<'_>, usize)>,
    top_level_where: bool,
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
            is_expensive,
        } => {
            let col_idx = *col_idx;
            let n = win.sel.selected_count();
            let want = win.sel.len();
            let (active_mask, active_count) = match active {
                Some((m, c)) => (Some(m), c),
                None => (None, n),
            };
            if active_count == 0 {
                return Ok(LeafEval::Mask(TruthMask::constant(n, false)));
            }
            let is_non_nullable_flat = struct_path.is_empty()
                && state.columns[col_idx].nested.is_none()
                && !matches!(state.columns[col_idx].ir_type, IrType::Null)
                && state.columns[col_idx]
                    .leaves
                    .first()
                    .is_some_and(|l| l.descriptor.max_def_level() == 0);
            let two_valued_ok = *is_two_valued || top_level_where || is_non_nullable_flat;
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
            let is_var_bytes = state.columns[col_idx].ir_type.is_utf8()
                || state.columns[col_idx].ir_type.binary_layout().is_some();
            let select_denom = if is_var_bytes { 2 } else { 8 };

            let dec_start = measure_eval.then(Instant::now);
            if win.columns[col_idx].is_undecoded() {
                let ok = state.prepare_filter_columns(
                    chain,
                    win,
                    &[col_idx],
                    true,
                    select_denom,
                    pool,
                )?;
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
            let compact_sparse = active_mask.is_some()
                && active_count < n
                && (*is_expensive || (is_var_bytes && active_count.saturating_mul(4) <= n));
            let mask = match &win.columns[col_idx] {
                WindowColumn::Selected { col, rel_pos } => {
                    debug_assert!(rel_pos.is_none());
                    debug_assert_eq!(col.len(), n);
                    eval_selected_physical(
                        col,
                        root_ty,
                        struct_path,
                        kind,
                        two_valued_ok,
                        compact_sparse.then_some(active_mask).flatten(),
                    )?
                }
                WindowColumn::Dense(col) => eval_dense_physical(
                    col,
                    root_ty,
                    struct_path,
                    kind,
                    two_valued_ok,
                    &win.sel,
                    active_mask,
                    compact_sparse,
                )?,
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
    root_ty: &IrType,
    struct_path: &[usize],
    kind: &PhysicalPredicateKind,
    two_valued_ok: bool,
    sparse_active: Option<BitSlice<'_>>,
) -> Result<TruthMask> {
    if struct_path.is_empty() {
        if let Some(act) = sparse_active {
            let act_sel = WindowSelection::from_mask(act);
            let compacted = compact_shared_column(col, root_ty, &act_sel)?;
            return Ok(eval_pred_truth(&compacted, None, kind, two_valued_ok)?.scatter(act));
        }
        return eval_pred_truth(col, None, kind, two_valued_ok);
    }
    let leaf = struct_leaf(col, struct_path)?;
    if let Some(act) = sparse_active {
        let leaf_ty = struct_field_type(root_ty, struct_path)?;
        let act_sel = WindowSelection::from_mask(act);
        let compacted = compact_shared_column(leaf.column(), leaf_ty, &act_sel)?;
        let compact_ancestor = compact_opt_ancestor(leaf.ancestor_mask(), &act_sel)?;
        return Ok(eval_pred_truth(
            &compacted,
            compact_ancestor.as_ref().map(Validity::mask),
            kind,
            two_valued_ok,
        )?
        .scatter(act));
    }
    eval_pred_truth(leaf.column(), leaf.ancestor_mask(), kind, two_valued_ok)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal dense-column physical leaf evaluator"
)]
fn eval_dense_physical(
    col: &IrColumn,
    root_ty: &IrType,
    struct_path: &[usize],
    kind: &PhysicalPredicateKind,
    two_valued_ok: bool,
    sel: &WindowSelection,
    active: Option<BitSlice<'_>>,
    compact_sparse: bool,
) -> Result<TruthMask> {
    if sel.is_all() {
        return eval_selected_physical(
            col,
            root_ty,
            struct_path,
            kind,
            two_valued_ok,
            compact_sparse.then_some(active).flatten(),
        );
    }

    if compact_sparse && let Some(act) = active {
        let mut eff_sel = sel.clone();
        eff_sel.and_relative(act);
        if struct_path.is_empty() {
            let compacted = compact_shared_column(col, root_ty, &eff_sel)?;
            return Ok(eval_pred_truth(&compacted, None, kind, two_valued_ok)?.scatter(act));
        }
        let leaf = struct_leaf(col, struct_path)?;
        let leaf_ty = struct_field_type(root_ty, struct_path)?;
        let compacted = compact_shared_column(leaf.column(), leaf_ty, &eff_sel)?;
        let compact_ancestor = compact_opt_ancestor(leaf.ancestor_mask(), &eff_sel)?;
        return Ok(eval_pred_truth(
            &compacted,
            compact_ancestor.as_ref().map(Validity::mask),
            kind,
            two_valued_ok,
        )?
        .scatter(act));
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
