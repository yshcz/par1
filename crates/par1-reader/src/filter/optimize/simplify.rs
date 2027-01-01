//! Single-pass leaf binding, exact three-valued `NOT` leaf inversion, constant
//! folding, and grouped `O(n log n)` same-column `OR` simplification.

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::Result;
use par1_ir::pred::{ColumnPredicate, ColumnSelector, FilterExpr, FilterExprNode, ValuePredicate};
use par1_ir::schema::IrType;

use crate::filter::bind::target::{compile_pred_with_semantics, compile_virtual_pred};
use crate::filter::bind::{
    BoundTarget, ColumnUse, FieldPath, FilterBinder, VirtualKey, any_selected, project_struct_path,
};
use crate::filter::predicate::{
    CompileContext, PhysicalPredicate, PhysicalPredicateKind, VirtualPredicate,
    VirtualPredicateKind,
};
use crate::settings::{Collation, Columns, FloatComparison, PredicateSemantics, VirtualColumnKind};

use super::LoweredTerm;
use super::expr::{BoundExprLeaf, BoundExprNode, CompiledExpr};
use super::implied::{Implied, extract_implied};
use super::intersect::{
    AndBatchMerge, AndPredItem, merge_and_physical_batch, merge_and_virtual_batch,
};
use super::union::{OrBatchMerge, OrPredItem, merge_or_physical_batch, merge_or_virtual_batch};

/// Binds a [`FilterExpr`] into a validated, simplified [`BoundExprNode`] using a
/// single binding pass per leaf.
pub(crate) fn bind_and_simplify_expr(
    expr: &FilterExpr,
    ctl: &CompileContext<'_>,
) -> Result<BoundExprNode> {
    enum Frame<'a> {
        Enter { expr: &'a FilterExpr, negated: bool },
        BuildNot,
        BuildAnd(usize),
        BuildOr(usize),
    }

    let binder = FilterBinder::from_ctl(ctl);
    let mut work = vec![Frame::Enter {
        expr,
        negated: false,
    }];
    let mut out: Vec<BoundExprNode> = Vec::new();

    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter { expr, negated } => match expr.as_node() {
                FilterExprNode::Literal(v) => {
                    let val = if negated { v.map(|b| !b) } else { *v };
                    out.push(BoundExprNode::Literal(val));
                }
                FilterExprNode::Not(inner) => {
                    work.push(Frame::Enter {
                        expr: inner,
                        negated: !negated,
                    });
                }
                FilterExprNode::Predicate(cond) => {
                    out.push(bind_condition_node(cond, negated, &binder, ctl)?);
                }
                FilterExprNode::And(children) => {
                    if negated {
                        work.push(Frame::BuildNot);
                    }
                    work.push(Frame::BuildAnd(children.len()));
                    for child in children.iter().rev() {
                        work.push(Frame::Enter {
                            expr: child,
                            negated: false,
                        });
                    }
                }
                FilterExprNode::Or(children) => {
                    if negated {
                        // Kleene three-valued De Morgan's law:
                        // `NOT(A OR B) == (NOT A) AND (NOT B)` identically across `{T, F, U}`.
                        work.push(Frame::BuildAnd(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter {
                                expr: child,
                                negated: true,
                            });
                        }
                    } else {
                        work.push(Frame::BuildOr(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter {
                                expr: child,
                                negated: false,
                            });
                        }
                    }
                }
                _ => {
                    return crate::nyi(format_args!("FilterExprNode variant {:?}", expr.as_node()));
                }
            },
            Frame::BuildNot => {
                let inner = out.pop().expect("BuildNot expects child");
                out.push(BoundExprNode::Not(Box::new(inner)));
            }
            Frame::BuildAnd(n) => {
                let start = out.len() - n;
                let children = out.split_off(start);
                out.push(BoundExprNode::And(children));
            }
            Frame::BuildOr(n) => {
                let start = out.len() - n;
                let children = out.split_off(start);
                out.push(BoundExprNode::Or(children));
            }
        }
    }

    let bound = out.pop().expect("bind_and_simplify_expr produces root");
    Ok(simplify_expr(bound))
}

/// Binds one standalone [`ColumnPredicate`] directly into a [`BoundExprLeaf`]
/// without boxing it into an expression tree.
pub(crate) fn bind_single_leaf(
    cond: &ColumnPredicate,
    binder: &FilterBinder<'_>,
    ctl: &CompileContext<'_>,
) -> Result<BoundExprLeaf> {
    let usage = ColumnUse::for_predicate(&cond.predicate);
    let target = binder.bind(&cond.column, usage)?;
    let semantics = cond.semantics.with_defaults(ctl.semantics);
    compile_bound_leaf(target, cond, semantics, ctl)
}

/// Binds one leaf [`ColumnPredicate`], pushing an enclosing `negated` (`NOT`)
/// directly into the leaf predicate whenever the inversion is exact in all
/// three Kleene truth values (`{T, F, U}`).
fn bind_condition_node(
    cond: &ColumnPredicate,
    negated: bool,
    binder: &FilterBinder<'_>,
    ctl: &CompileContext<'_>,
) -> Result<BoundExprNode> {
    if !negated {
        return Ok(BoundExprNode::Leaf(Box::new(bind_single_leaf(
            cond, binder, ctl,
        )?)));
    }

    let usage = ColumnUse::for_predicate(&cond.predicate);
    let target = binder.bind(&cond.column, usage)?;
    let semantics = cond.semantics.with_defaults(ctl.semantics);

    // Handle `NOT(IsNull)` / `NOT(IsNotNull)` uniformly across all target kinds.
    match (&cond.predicate, cond.null_allowed) {
        (ValuePredicate::IsNull, _) => {
            let inverted = ColumnPredicate::new(cond.column.clone(), ValuePredicate::IsNotNull)
                .with_semantics(semantics);
            return Ok(BoundExprNode::Leaf(Box::new(compile_bound_leaf(
                target, &inverted, semantics, ctl,
            )?)));
        }
        (ValuePredicate::IsNotNull, false) => {
            let inverted = ColumnPredicate::new(cond.column.clone(), ValuePredicate::IsNull)
                .with_semantics(semantics);
            return Ok(BoundExprNode::Leaf(Box::new(compile_bound_leaf(
                target, &inverted, semantics, ctl,
            )?)));
        }
        (ValuePredicate::IsNotNull, true) => {
            // `IsNotNull.or_null()` is always TRUE -> `NOT(TRUE) == FALSE`.
            return Ok(BoundExprNode::Literal(Some(false)));
        }
        _ => {}
    }

    if !cond.null_allowed
        && let Some(inv_pred) = try_invert_value_predicate(&cond.predicate, &target, semantics)
    {
        let inverted =
            ColumnPredicate::new(cond.column.clone(), inv_pred).with_semantics(semantics);
        return Ok(BoundExprNode::Leaf(Box::new(compile_bound_leaf(
            target, &inverted, semantics, ctl,
        )?)));
    }

    let leaf_node =
        BoundExprNode::Leaf(Box::new(compile_bound_leaf(target, cond, semantics, ctl)?));
    Ok(BoundExprNode::Not(Box::new(leaf_node)))
}

fn try_invert_value_predicate(
    pred: &ValuePredicate,
    target: &BoundTarget,
    semantics: PredicateSemantics,
) -> Option<ValuePredicate> {
    let is_ieee_float = match target {
        BoundTarget::Primitive { target, .. } => {
            matches!(
                target.value_type(),
                IrType::Float16 | IrType::Float32 | IrType::Float64
            ) && semantics.float_comparison() == FloatComparison::Ieee
        }
        BoundTarget::Virtual { .. } | BoundTarget::Group { .. } => false,
    };

    match pred {
        ValuePredicate::Eq(v) => Some(ValuePredicate::NotEq(v.clone())),
        ValuePredicate::NotEq(v) => Some(ValuePredicate::Eq(v.clone())),
        ValuePredicate::In(vs) => Some(ValuePredicate::NotIn(Arc::clone(vs))),
        ValuePredicate::NotIn(vs) => Some(ValuePredicate::In(Arc::clone(vs))),
        ValuePredicate::Contains(b) => Some(ValuePredicate::NotContains(b.clone())),
        ValuePredicate::NotContains(b) => Some(ValuePredicate::Contains(b.clone())),
        ValuePredicate::Like {
            pattern,
            escape,
            negated,
        } => Some(ValuePredicate::Like {
            pattern: pattern.clone(),
            escape: *escape,
            negated: !negated,
        }),
        ValuePredicate::Range {
            lower: Some((v, inc)),
            upper: None,
        } if !is_ieee_float => Some(ValuePredicate::Range {
            lower: None,
            upper: Some((v.clone(), !inc)),
        }),
        ValuePredicate::Range {
            lower: None,
            upper: Some((v, inc)),
        } if !is_ieee_float => Some(ValuePredicate::Range {
            lower: Some((v.clone(), !inc)),
            upper: None,
        }),
        _ => None,
    }
}

fn compile_bound_leaf(
    target: BoundTarget,
    cond: &ColumnPredicate,
    semantics: PredicateSemantics,
    ctl: &CompileContext<'_>,
) -> Result<BoundExprLeaf> {
    let is_two_valued = matches!(
        cond.predicate,
        ValuePredicate::IsNull | ValuePredicate::IsNotNull
    ) || cond.null_allowed;
    match target {
        BoundTarget::Primitive { path, target } => {
            let descriptor = ctl.parquet_schema.column(target.leaf);
            let pred = compile_pred_with_semantics(
                &target,
                descriptor,
                ctl.utf8_replace,
                semantics,
                &cond.predicate,
                cond.null_allowed,
            )?;
            Ok(BoundExprLeaf::Physical {
                path,
                pred,
                is_two_valued,
                semantics,
                batch_root: 0,
                batch_struct_path: Vec::new(),
            })
        }
        BoundTarget::Virtual {
            key,
            kind,
            selector,
        } => {
            let pred = compile_virtual_pred(kind, &cond.predicate)?;
            Ok(BoundExprLeaf::Virtual {
                key,
                selector,
                pred,
                virtual_slot: 0,
            })
        }
        BoundTarget::Group {
            path,
            data_type,
            anchor_leaf,
        } => {
            let condition = PhysicalPredicateKind::compile_ir_with_semantics(
                &data_type,
                &cond.predicate,
                cond.null_allowed,
                semantics,
            )?;
            let is_struct = matches!(data_type, IrType::Struct(_));
            let is_null_pred = matches!(cond.predicate, ValuePredicate::IsNull);
            Ok(BoundExprLeaf::Group {
                path,
                anchor_leaf,
                is_struct,
                is_null_pred,
                null_allowed: cond.null_allowed,
                condition,
                batch_root: 0,
                batch_struct_path: Vec::new(),
            })
        }
    }
}

/// Three-valued-exact iterative simplification: flattens nested `AND`/`OR`,
/// strips double negations, folds constants (independently of operand order),
/// and merges compatible same-column `OR` disjuncts in `O(n log n)` time.
pub(crate) fn simplify_expr(root: BoundExprNode) -> BoundExprNode {
    enum Frame {
        Enter(BoundExprNode),
        BuildNot,
        BuildAnd(usize),
        BuildOr(usize),
    }

    let mut work = vec![Frame::Enter(root)];
    let mut out: Vec<BoundExprNode> = Vec::new();

    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter(mut node) => match &mut node {
                BoundExprNode::Literal(v) => out.push(BoundExprNode::Literal(*v)),
                BoundExprNode::Leaf(_) => {
                    let leaf = std::mem::replace(&mut node, BoundExprNode::Literal(None));
                    out.push(leaf);
                }
                BoundExprNode::Not(inner) => {
                    let child = std::mem::replace(inner.as_mut(), BoundExprNode::Literal(None));
                    work.push(Frame::BuildNot);
                    work.push(Frame::Enter(child));
                }
                BoundExprNode::And(children) => {
                    work.push(Frame::BuildAnd(children.len()));
                    for child in children.drain(..).rev() {
                        work.push(Frame::Enter(child));
                    }
                }
                BoundExprNode::Or(children) => {
                    work.push(Frame::BuildOr(children.len()));
                    for child in children.drain(..).rev() {
                        work.push(Frame::Enter(child));
                    }
                }
            },
            Frame::BuildNot => {
                let mut inner = out.pop().expect("BuildNot expects child");
                let simplified = match &mut inner {
                    BoundExprNode::Literal(v) => BoundExprNode::Literal(v.map(|b| !b)),
                    BoundExprNode::Not(double_inner) => {
                        std::mem::replace(double_inner.as_mut(), BoundExprNode::Literal(None))
                    }
                    BoundExprNode::Leaf(leaf) => {
                        if let Some(inverted) = try_invert_terminal_leaf(leaf) {
                            inverted
                        } else {
                            BoundExprNode::Not(Box::new(inner))
                        }
                    }
                    _ => BoundExprNode::Not(Box::new(inner)),
                };
                out.push(simplified);
            }
            Frame::BuildAnd(n) => {
                let start = out.len() - n;
                let raw: Vec<BoundExprNode> = out.drain(start..).collect();
                out.push(simplify_and(raw));
            }
            Frame::BuildOr(n) => {
                let start = out.len() - n;
                let raw: Vec<BoundExprNode> = out.drain(start..).collect();
                out.push(simplify_or(raw));
            }
        }
    }

    out.pop().expect("simplify_expr produces root")
}

/// Exact three-valued negation for terminal and nullability leaf predicates
/// produced during bottom-up simplification (preserving Bloom-eligible
/// positive value predicates inside `Not(...)` for negated Bloom pruning).
fn try_invert_terminal_leaf(leaf: &BoundExprLeaf) -> Option<BoundExprNode> {
    match leaf {
        BoundExprLeaf::Physical {
            path,
            pred,
            is_two_valued,
            semantics,
            batch_root,
            batch_struct_path,
        } => {
            let (new_kind, new_two_valued) = match &pred.kind {
                PhysicalPredicateKind::AlwaysTrue => {
                    return Some(BoundExprNode::Literal(Some(false)));
                }
                PhysicalPredicateKind::AlwaysFalse => {
                    if *is_two_valued {
                        return Some(BoundExprNode::Literal(Some(true)));
                    }
                    (PhysicalPredicateKind::IsNotNull, false)
                }
                PhysicalPredicateKind::IsNull => (PhysicalPredicateKind::IsNotNull, true),
                PhysicalPredicateKind::IsNotNull => {
                    if *is_two_valued {
                        (PhysicalPredicateKind::IsNull, true)
                    } else {
                        (PhysicalPredicateKind::AlwaysFalse, false)
                    }
                }
                PhysicalPredicateKind::Value { .. } => return None,
            };
            Some(BoundExprNode::Leaf(Box::new(BoundExprLeaf::Physical {
                path: path.clone(),
                pred: PhysicalPredicate::terminal(pred.target.clone(), new_kind),
                is_two_valued: new_two_valued,
                semantics: *semantics,
                batch_root: *batch_root,
                batch_struct_path: batch_struct_path.clone(),
            })))
        }
        BoundExprLeaf::Virtual { pred, .. } => match &pred.kind {
            VirtualPredicateKind::AlwaysTrue => Some(BoundExprNode::Literal(Some(false))),
            VirtualPredicateKind::AlwaysFalse => Some(BoundExprNode::Literal(Some(true))),
            VirtualPredicateKind::Ord(_) => None,
        },
        BoundExprLeaf::Group {
            path,
            anchor_leaf,
            is_struct,
            is_null_pred,
            null_allowed,
            batch_root,
            batch_struct_path,
            ..
        } => {
            if !*is_null_pred && *null_allowed {
                return Some(BoundExprNode::Literal(Some(false)));
            }
            let new_is_null = !*is_null_pred;
            let condition = if new_is_null {
                PhysicalPredicateKind::IsNull
            } else {
                PhysicalPredicateKind::IsNotNull
            };
            Some(BoundExprNode::Leaf(Box::new(BoundExprLeaf::Group {
                path: path.clone(),
                anchor_leaf: *anchor_leaf,
                is_struct: *is_struct,
                is_null_pred: new_is_null,
                null_allowed: false,
                condition,
                batch_root: *batch_root,
                batch_struct_path: batch_struct_path.clone(),
            })))
        }
    }
}

fn simplify_and(raw: Vec<BoundExprNode>) -> BoundExprNode {
    let mut flat = Vec::with_capacity(raw.len());
    let mut stack: Vec<BoundExprNode> = raw.into_iter().rev().collect();
    while let Some(mut node) = stack.pop() {
        match &mut node {
            BoundExprNode::And(children) => {
                for child in children.drain(..).rev() {
                    stack.push(child);
                }
            }
            _ => flat.push(node),
        }
    }

    let mut has_false = false;
    let mut has_unknown = false;
    let mut non_literals = Vec::with_capacity(flat.len());
    for node in flat {
        match &node {
            BoundExprNode::Literal(Some(true)) => {}
            BoundExprNode::Literal(Some(false)) => has_false = true,
            BoundExprNode::Literal(None) => has_unknown = true,
            _ => non_literals.push(node),
        }
    }

    if has_false {
        return BoundExprNode::Literal(Some(false));
    }
    if non_literals.is_empty() {
        return BoundExprNode::Literal(if has_unknown { None } else { Some(true) });
    }

    enum AndSlot {
        Node(BoundExprNode),
        Physical(usize),
        Virtual(usize),
        Group(usize),
    }

    struct PhysicalBucket {
        path: FieldPath,
        semantics: PredicateSemantics,
        batch_root: usize,
        batch_struct_path: Vec<usize>,
        items: Vec<AndPredItem>,
    }

    struct VirtualBucket {
        key: VirtualKey,
        selector: ColumnSelector,
        virtual_slot: usize,
        preds: Vec<VirtualPredicate>,
    }

    let mut slots: Vec<AndSlot> = Vec::with_capacity(non_literals.len());
    let mut phys_index: HashMap<(usize, (u8, u8)), usize> = HashMap::new();
    let mut phys_buckets: Vec<PhysicalBucket> = Vec::new();
    let mut virt_index: HashMap<VirtualColumnKind, usize> = HashMap::new();
    let mut virt_buckets: Vec<VirtualBucket> = Vec::new();
    let mut group_index: HashMap<FieldPath, usize> = HashMap::new();
    let mut group_buckets: Vec<Option<BoundExprNode>> = Vec::new();

    for mut node in non_literals {
        let is_group_first = match &mut node {
            BoundExprNode::Leaf(leaf) => match leaf.as_mut() {
                BoundExprLeaf::Physical {
                    path,
                    pred,
                    is_two_valued,
                    semantics,
                    batch_root,
                    batch_struct_path,
                } => {
                    let key = (pred.target.leaf, semantics_bucket_key(*semantics));
                    let moved_pred = pred.take();
                    let item = AndPredItem {
                        pred: moved_pred,
                        is_two_valued: *is_two_valued,
                    };
                    if let Some(&bidx) = phys_index.get(&key) {
                        phys_buckets[bidx].items.push(item);
                    } else {
                        let bidx = phys_buckets.len();
                        phys_index.insert(key, bidx);
                        phys_buckets.push(PhysicalBucket {
                            path: FieldPath {
                                root: path.root,
                                children: std::mem::take(&mut path.children),
                            },
                            semantics: *semantics,
                            batch_root: *batch_root,
                            batch_struct_path: std::mem::take(batch_struct_path),
                            items: vec![item],
                        });
                        slots.push(AndSlot::Physical(bidx));
                    }
                    continue;
                }
                BoundExprLeaf::Virtual {
                    key,
                    selector,
                    pred,
                    virtual_slot,
                } => {
                    let target = pred.target;
                    let moved_pred = pred.take();
                    if let Some(&bidx) = virt_index.get(&target) {
                        virt_buckets[bidx].preds.push(moved_pred);
                    } else {
                        let bidx = virt_buckets.len();
                        virt_index.insert(target, bidx);
                        virt_buckets.push(VirtualBucket {
                            key: key.clone(),
                            selector: selector.clone(),
                            virtual_slot: *virtual_slot,
                            preds: vec![moved_pred],
                        });
                        slots.push(AndSlot::Virtual(bidx));
                    }
                    continue;
                }
                BoundExprLeaf::Group {
                    path,
                    is_null_pred,
                    null_allowed,
                    ..
                } => {
                    if !*is_null_pred && *null_allowed {
                        // `IsNotNull.or_null()` is always TRUE.
                        continue;
                    }
                    if let Some(&bidx) = group_index.get(path) {
                        if let Some(BoundExprNode::Leaf(existing)) = group_buckets[bidx].as_mut()
                            && let BoundExprLeaf::Group {
                                is_null_pred: dn, ..
                            } = existing.as_mut()
                            && *dn != *is_null_pred
                        {
                            // `IsNull AND IsNotNull` is always FALSE.
                            return BoundExprNode::Literal(Some(false));
                        }
                        continue;
                    }
                    Some(path.clone())
                }
            },
            _ => {
                slots.push(AndSlot::Node(node));
                continue;
            }
        };
        if let Some(path) = is_group_first {
            let bidx = group_buckets.len();
            group_index.insert(path, bidx);
            group_buckets.push(Some(node));
            slots.push(AndSlot::Group(bidx));
        }
    }

    let mut kept: Vec<BoundExprNode> = Vec::with_capacity(slots.len());
    for slot in slots {
        match slot {
            AndSlot::Node(node) => kept.push(node),
            AndSlot::Physical(bidx) => {
                let b = &mut phys_buckets[bidx];
                let items = std::mem::take(&mut b.items);
                match merge_and_physical_batch(items) {
                    AndBatchMerge::AlwaysFalse => return BoundExprNode::Literal(Some(false)),
                    AndBatchMerge::AlwaysTrue => {}
                    AndBatchMerge::Items(merged) => {
                        for item in merged {
                            kept.push(BoundExprNode::Leaf(Box::new(BoundExprLeaf::Physical {
                                path: b.path.clone(),
                                pred: item.pred,
                                is_two_valued: item.is_two_valued,
                                semantics: b.semantics,
                                batch_root: b.batch_root,
                                batch_struct_path: b.batch_struct_path.clone(),
                            })));
                        }
                    }
                }
            }
            AndSlot::Virtual(bidx) => {
                let b = &mut virt_buckets[bidx];
                let preds = std::mem::take(&mut b.preds);
                for pred in merge_and_virtual_batch(preds) {
                    if matches!(pred.kind, VirtualPredicateKind::AlwaysFalse) {
                        return BoundExprNode::Literal(Some(false));
                    }
                    kept.push(BoundExprNode::Leaf(Box::new(BoundExprLeaf::Virtual {
                        key: b.key.clone(),
                        selector: b.selector.clone(),
                        pred,
                        virtual_slot: b.virtual_slot,
                    })));
                }
            }
            AndSlot::Group(bidx) => {
                if let Some(node) = group_buckets[bidx].take() {
                    kept.push(node);
                }
            }
        }
    }

    if kept.is_empty() {
        return BoundExprNode::Literal(if has_unknown { None } else { Some(true) });
    }
    if has_unknown {
        kept.push(BoundExprNode::Literal(None));
    }
    if kept.len() == 1 {
        kept.pop().expect("len == 1")
    } else {
        BoundExprNode::And(kept)
    }
}

fn semantics_bucket_key(sem: PredicateSemantics) -> (u8, u8) {
    let f = match sem.float_comparison() {
        FloatComparison::Ieee => 0,
        FloatComparison::TotalOrder => 1,
        FloatComparison::NanGreatest => 2,
        _ => 255,
    };
    let s = match sem.collation() {
        Collation::Binary => 0,
        Collation::AsciiCaseInsensitive => 1,
        _ => 255,
    };
    (f, s)
}

fn simplify_or(raw: Vec<BoundExprNode>) -> BoundExprNode {
    let mut flat = Vec::with_capacity(raw.len());
    let mut stack: Vec<BoundExprNode> = raw.into_iter().rev().collect();
    while let Some(mut node) = stack.pop() {
        match &mut node {
            BoundExprNode::Or(children) => {
                for child in children.drain(..).rev() {
                    stack.push(child);
                }
            }
            _ => flat.push(node),
        }
    }

    let mut has_true = false;
    let mut has_unknown = false;
    let mut non_literals = Vec::with_capacity(flat.len());
    for node in flat {
        match &node {
            BoundExprNode::Literal(Some(false)) => {}
            BoundExprNode::Literal(Some(true)) => has_true = true,
            BoundExprNode::Literal(None) => has_unknown = true,
            _ => non_literals.push(node),
        }
    }

    if has_true {
        return BoundExprNode::Literal(Some(true));
    }
    if non_literals.is_empty() {
        return BoundExprNode::Literal(if has_unknown { None } else { Some(false) });
    }

    enum OrSlot {
        Node(BoundExprNode),
        Physical(usize),
        Virtual(usize),
        Group(usize),
    }

    struct PhysicalBucket {
        path: FieldPath,
        semantics: PredicateSemantics,
        batch_root: usize,
        batch_struct_path: Vec<usize>,
        items: Vec<OrPredItem>,
    }

    struct VirtualBucket {
        key: VirtualKey,
        selector: ColumnSelector,
        virtual_slot: usize,
        preds: Vec<VirtualPredicate>,
    }

    let mut slots: Vec<OrSlot> = Vec::with_capacity(non_literals.len());
    let mut phys_index: HashMap<(usize, (u8, u8)), usize> = HashMap::new();
    let mut phys_buckets: Vec<PhysicalBucket> = Vec::new();
    let mut virt_index: HashMap<VirtualColumnKind, usize> = HashMap::new();
    let mut virt_buckets: Vec<VirtualBucket> = Vec::new();
    let mut group_index: HashMap<FieldPath, usize> = HashMap::new();
    let mut group_buckets: Vec<Option<BoundExprNode>> = Vec::new();

    for mut node in non_literals {
        let is_group_first = match &mut node {
            BoundExprNode::Leaf(leaf) => match leaf.as_mut() {
                BoundExprLeaf::Physical {
                    path,
                    pred,
                    is_two_valued,
                    semantics,
                    batch_root,
                    batch_struct_path,
                } => {
                    let key = (pred.target.leaf, semantics_bucket_key(*semantics));
                    let moved_pred = pred.take();
                    let item = OrPredItem {
                        pred: moved_pred,
                        is_two_valued: *is_two_valued,
                    };
                    if let Some(&bidx) = phys_index.get(&key) {
                        phys_buckets[bidx].items.push(item);
                    } else {
                        let bidx = phys_buckets.len();
                        phys_index.insert(key, bidx);
                        phys_buckets.push(PhysicalBucket {
                            path: FieldPath {
                                root: path.root,
                                children: std::mem::take(&mut path.children),
                            },
                            semantics: *semantics,
                            batch_root: *batch_root,
                            batch_struct_path: std::mem::take(batch_struct_path),
                            items: vec![item],
                        });
                        slots.push(OrSlot::Physical(bidx));
                    }
                    continue;
                }
                BoundExprLeaf::Virtual {
                    key,
                    selector,
                    pred,
                    virtual_slot,
                } => {
                    let target = pred.target;
                    let moved_pred = pred.take();
                    if let Some(&bidx) = virt_index.get(&target) {
                        virt_buckets[bidx].preds.push(moved_pred);
                    } else {
                        let bidx = virt_buckets.len();
                        virt_index.insert(target, bidx);
                        virt_buckets.push(VirtualBucket {
                            key: key.clone(),
                            selector: selector.clone(),
                            virtual_slot: *virtual_slot,
                            preds: vec![moved_pred],
                        });
                        slots.push(OrSlot::Virtual(bidx));
                    }
                    continue;
                }
                BoundExprLeaf::Group {
                    path,
                    is_null_pred,
                    null_allowed,
                    ..
                } => {
                    if let Some(&bidx) = group_index.get(path) {
                        if let Some(BoundExprNode::Leaf(existing)) = group_buckets[bidx].as_mut()
                            && let BoundExprLeaf::Group {
                                is_null_pred: dn,
                                null_allowed: dna,
                                ..
                            } = existing.as_mut()
                        {
                            if *dn != *is_null_pred || (!*dn && (*dna || *null_allowed)) {
                                return BoundExprNode::Literal(Some(true));
                            }
                            *dna = *dna || *null_allowed;
                        }
                        continue;
                    }
                    Some(path.clone())
                }
            },
            _ => {
                slots.push(OrSlot::Node(node));
                continue;
            }
        };
        if let Some(path) = is_group_first {
            let bidx = group_buckets.len();
            group_index.insert(path, bidx);
            group_buckets.push(Some(node));
            slots.push(OrSlot::Group(bidx));
        }
    }

    let mut kept: Vec<BoundExprNode> = Vec::with_capacity(slots.len());
    for slot in slots {
        match slot {
            OrSlot::Node(node) => kept.push(node),
            OrSlot::Physical(bidx) => {
                let b = &mut phys_buckets[bidx];
                let items = std::mem::take(&mut b.items);
                match merge_or_physical_batch(items) {
                    OrBatchMerge::AlwaysTrue => return BoundExprNode::Literal(Some(true)),
                    OrBatchMerge::Items(merged) => {
                        for item in merged {
                            kept.push(BoundExprNode::Leaf(Box::new(BoundExprLeaf::Physical {
                                path: b.path.clone(),
                                pred: item.pred,
                                is_two_valued: item.is_two_valued,
                                semantics: b.semantics,
                                batch_root: b.batch_root,
                                batch_struct_path: b.batch_struct_path.clone(),
                            })));
                        }
                    }
                }
            }
            OrSlot::Virtual(bidx) => {
                let b = &mut virt_buckets[bidx];
                let preds = std::mem::take(&mut b.preds);
                for pred in merge_or_virtual_batch(preds) {
                    if matches!(pred.kind, VirtualPredicateKind::AlwaysTrue) {
                        return BoundExprNode::Literal(Some(true));
                    }
                    kept.push(BoundExprNode::Leaf(Box::new(BoundExprLeaf::Virtual {
                        key: b.key.clone(),
                        selector: b.selector.clone(),
                        pred,
                        virtual_slot: b.virtual_slot,
                    })));
                }
            }
            OrSlot::Group(bidx) => {
                if let Some(node) = group_buckets[bidx].take() {
                    kept.push(node);
                }
            }
        }
    }

    if kept.is_empty() {
        return BoundExprNode::Literal(if has_unknown { None } else { Some(false) });
    }
    if has_unknown {
        kept.push(BoundExprNode::Literal(None));
    }
    if kept.len() == 1 {
        kept.pop().expect("len == 1")
    } else {
        BoundExprNode::Or(kept)
    }
}

/// Projects a compound [`BoundExprNode`] (which did not collapse to a single native
/// predicate or constant) into a [`LoweredTerm`] (returning
/// [`LoweredTerm::AlwaysFalse`] if implied constraints prove unsatisfiability).
pub(crate) fn finalize_compound_expr(
    mut root: BoundExprNode,
    ctl: &CompileContext<'_>,
) -> Result<LoweredTerm> {
    let implied_preds = match extract_implied(&root) {
        Implied::Unsat => return Ok(LoweredTerm::AlwaysFalse),
        Implied::Constraints(preds) => preds,
    };

    let binder = FilterBinder::from_ctl(ctl);
    let mut selected_leaves = vec![false; binder.parquet_schema().num_columns()];
    let mut virtual_order: Vec<VirtualKey> = Vec::new();
    let mut virtual_selectors: Vec<ColumnSelector> = Vec::new();
    let mut has_physical_leaves = false;
    let mut has_virtual_leaves = false;

    // Pass 1: collect all required physical leaves and virtual slots.
    {
        let mut stack = vec![&mut root];
        while let Some(node) = stack.pop() {
            match node {
                BoundExprNode::Literal(_) => {}
                BoundExprNode::Not(inner) => stack.push(inner.as_mut()),
                BoundExprNode::And(children) | BoundExprNode::Or(children) => {
                    for child in children.iter_mut().rev() {
                        stack.push(child);
                    }
                }
                BoundExprNode::Leaf(leaf) => match leaf.as_mut() {
                    BoundExprLeaf::Physical { pred, .. } => {
                        has_physical_leaves = true;
                        selected_leaves[pred.target.leaf] = true;
                    }
                    BoundExprLeaf::Group { anchor_leaf, .. } => {
                        has_physical_leaves = true;
                        selected_leaves[*anchor_leaf] = true;
                    }
                    BoundExprLeaf::Virtual {
                        key,
                        selector,
                        virtual_slot,
                        ..
                    } => {
                        has_virtual_leaves = true;
                        let pos = if let Some(p) = virtual_order.iter().position(|k| k == key) {
                            p
                        } else {
                            let p = virtual_order.len();
                            virtual_order.push(key.clone());
                            virtual_selectors.push(selector.clone());
                            p
                        };
                        *virtual_slot = pos;
                    }
                },
            }
        }
    }

    let roots = binder.fields();
    let mut root_batch_indices = vec![None; roots.len()];
    let mut num_physical_roots = 0usize;
    for (idx, field) in roots.iter().enumerate() {
        if any_selected(field, &selected_leaves) {
            root_batch_indices[idx] = Some(num_physical_roots);
            num_physical_roots += 1;
        }
    }

    // Pass 2: assign projected `(batch_root, batch_struct_path)` on every physical/group leaf.
    {
        let mut stack = vec![&mut root];
        while let Some(node) = stack.pop() {
            match node {
                BoundExprNode::Literal(_) => {}
                BoundExprNode::Not(inner) => stack.push(inner.as_mut()),
                BoundExprNode::And(children) | BoundExprNode::Or(children) => {
                    for child in children.iter_mut().rev() {
                        stack.push(child);
                    }
                }
                BoundExprNode::Leaf(leaf) => match leaf.as_mut() {
                    BoundExprLeaf::Physical {
                        path,
                        batch_root,
                        batch_struct_path,
                        ..
                    }
                    | BoundExprLeaf::Group {
                        path,
                        batch_root,
                        batch_struct_path,
                        ..
                    } => {
                        *batch_root = root_batch_indices[path.root]
                            .expect("selected physical target root must be projected");
                        *batch_struct_path = project_struct_path(
                            &roots[path.root],
                            &path.children,
                            &selected_leaves,
                        );
                    }
                    BoundExprLeaf::Virtual { .. } => {}
                },
            }
        }
    }

    let mut selectors = Vec::new();
    for (leaf, &is_sel) in selected_leaves.iter().enumerate() {
        if is_sel {
            selectors.push(ColumnSelector::Leaf(leaf));
        }
    }
    selectors.extend(virtual_selectors);

    let columns = if selectors.is_empty() {
        Columns::None
    } else {
        Columns::Selectors(selectors)
    };

    let num_virtual_slots = virtual_order.len();

    let compiled = Arc::new(CompiledExpr::new(
        root,
        implied_preds,
        has_physical_leaves,
        has_virtual_leaves,
        num_physical_roots,
        num_virtual_slots,
    ));
    Ok(LoweredTerm::Expr {
        columns,
        expr: compiled,
    })
}
