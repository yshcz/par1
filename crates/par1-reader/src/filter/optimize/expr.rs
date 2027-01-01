//! Bound expression AST ([`BoundExprNode`], [`BoundExprLeaf`]) and compiled
//! compound expression container ([`CompiledExpr`]).

use par1_ir::pred::ColumnSelector;

use crate::filter::bind::{FieldPath, VirtualKey};
use crate::filter::predicate::{PhysicalPredicate, PhysicalPredicateKind, VirtualPredicate};
use crate::settings::PredicateSemantics;

/// Bound, compiled leaf inside a [`BoundExprNode`].
#[derive(Debug, Clone)]
pub(crate) enum BoundExprLeaf {
    /// Non-repeated physical primitive leaf.
    Physical {
        path: FieldPath,
        pred: PhysicalPredicate,
        /// `true` iff logically NULL rows produce a definite boolean (`IsNull`,
        /// `IsNotNull`, or `null_allowed == true`) rather than `UNKNOWN`.
        is_two_valued: bool,
        semantics: PredicateSemantics,
        /// Index into the owning [`CompiledExpr`]'s physical root columns.
        batch_root: usize,
        /// Child struct indices inside the projected root column.
        batch_struct_path: Vec<usize>,
    },
    /// Non-repeated group (`Struct`/`List`/`Map`) `IsNull` / `IsNotNull` leaf.
    Group {
        path: FieldPath,
        anchor_leaf: usize,
        is_struct: bool,
        is_null_pred: bool,
        null_allowed: bool,
        condition: PhysicalPredicateKind,
        batch_root: usize,
        batch_struct_path: Vec<usize>,
    },
    /// Built-in or registered `Int64` virtual column (always two-valued).
    Virtual {
        key: VirtualKey,
        selector: ColumnSelector,
        pred: VirtualPredicate,
        /// Index into the owning [`CompiledExpr`]'s virtual columns.
        virtual_slot: usize,
    },
}

/// Bound expression AST with iterative `Clone` and `Drop`.
#[derive(Debug)]
pub(crate) enum BoundExprNode {
    Literal(Option<bool>),
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
    Leaf(Box<BoundExprLeaf>),
}

impl Clone for BoundExprNode {
    fn clone(&self) -> Self {
        enum Frame<'a> {
            Enter(&'a BoundExprNode),
            BuildNot,
            BuildAnd(usize),
            BuildOr(usize),
        }

        let mut work = vec![Frame::Enter(self)];
        let mut out: Vec<Self> = Vec::new();
        while let Some(frame) = work.pop() {
            match frame {
                Frame::Enter(node) => match node {
                    Self::Literal(v) => out.push(Self::Literal(*v)),
                    Self::Leaf(leaf) => out.push(Self::Leaf(leaf.clone())),
                    Self::Not(inner) => {
                        work.push(Frame::BuildNot);
                        work.push(Frame::Enter(inner));
                    }
                    Self::And(children) => {
                        work.push(Frame::BuildAnd(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter(child));
                        }
                    }
                    Self::Or(children) => {
                        work.push(Frame::BuildOr(children.len()));
                        for child in children.iter().rev() {
                            work.push(Frame::Enter(child));
                        }
                    }
                },
                Frame::BuildNot => {
                    let inner = out.pop().expect("BuildNot expects child");
                    out.push(Self::Not(Box::new(inner)));
                }
                Frame::BuildAnd(n) => {
                    let start = out.len() - n;
                    let children = out.split_off(start);
                    out.push(Self::And(children));
                }
                Frame::BuildOr(n) => {
                    let start = out.len() - n;
                    let children = out.split_off(start);
                    out.push(Self::Or(children));
                }
            }
        }
        out.pop().expect("Clone produces root BoundExprNode")
    }
}

impl Drop for BoundExprNode {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        match self {
            Self::And(children) | Self::Or(children) => stack.append(children),
            Self::Not(inner) => {
                stack.push(std::mem::replace(inner.as_mut(), Self::Literal(None)));
            }
            Self::Literal(_) | Self::Leaf(_) => return,
        }
        while let Some(mut node) = stack.pop() {
            match &mut node {
                Self::And(children) | Self::Or(children) => stack.append(children),
                Self::Not(inner) => {
                    stack.push(std::mem::replace(inner.as_mut(), Self::Literal(None)));
                }
                Self::Literal(_) | Self::Leaf(_) => {}
            }
        }
    }
}

/// Compiled compound expression owned by
/// [`CompiledFilter::Expr`](crate::filter::compile::CompiledFilter::Expr).
#[derive(Debug)]
pub(crate) struct CompiledExpr {
    root: BoundExprNode,
    implied_preds: Vec<PhysicalPredicate>,
    has_physical_leaves: bool,
    has_virtual_leaves: bool,
    num_physical_roots: usize,
    num_virtual_slots: usize,
}

impl CompiledExpr {
    pub(super) fn new(
        root: BoundExprNode,
        implied_preds: Vec<PhysicalPredicate>,
        has_physical_leaves: bool,
        has_virtual_leaves: bool,
        num_physical_roots: usize,
        num_virtual_slots: usize,
    ) -> Self {
        Self {
            root,
            implied_preds,
            has_physical_leaves,
            has_virtual_leaves,
            num_physical_roots,
            num_virtual_slots,
        }
    }

    /// Root expression AST before per-row-group specialization.
    #[inline]
    pub(crate) fn root(&self) -> &BoundExprNode {
        &self.root
    }

    /// Number of physical root slots bound by this expression.
    #[inline]
    pub(crate) const fn num_physical_roots(&self) -> usize {
        self.num_physical_roots
    }

    /// Number of virtual column slots bound by this expression.
    #[inline]
    pub(crate) const fn num_virtual_slots(&self) -> usize {
        self.num_virtual_slots
    }

    /// Whether this expression references any physical Parquet leaf.
    #[inline]
    pub(crate) const fn has_physical_leaves(&self) -> bool {
        self.has_physical_leaves
    }

    /// Whether this expression references any virtual column leaf.
    #[inline]
    pub(crate) const fn has_virtual_leaves(&self) -> bool {
        self.has_virtual_leaves
    }

    /// Necessary physical predicates implied whenever this expression is `TRUE`
    /// (sound for exclusion only).
    #[inline]
    pub(crate) fn implied_preds(&self) -> &[PhysicalPredicate] {
        &self.implied_preds
    }
}
