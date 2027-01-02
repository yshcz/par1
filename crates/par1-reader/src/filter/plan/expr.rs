//! Window-level expression AST ([`WindowExprNode`], [`WindowExprLeaf`]) with
//! iterative [`Drop`].

use crate::filter::predicate::{PhysicalPredicateKind, VirtualPredicate};

#[derive(Debug, Clone)]
pub(crate) enum WindowExprLeaf {
    /// Non-repeated physical primitive predicate bound to `BoundColumn[col_idx]`.
    Physical {
        /// Unique sequential ID within the owning
        /// [`WindowExprPlan`](super::WindowExprPlan) (`0..`), used to cache a
        /// pre-evaluated mask across a sparse short-read split.
        leaf_id: usize,
        col_idx: usize,
        struct_path: Vec<usize>,
        kind: PhysicalPredicateKind,
        /// `true` iff logically NULL rows produce a definite boolean (`IsNull`,
        /// `IsNotNull`, or `null_allowed == true`) rather than `UNKNOWN`.
        is_two_valued: bool,
        /// `true` when per-row evaluation is expensive enough (`LIKE`,
        /// `Contains`, `BboxIntersects`, ASCII case-insensitive, or large `IN`)
        /// to justify compacting even moderately dense active subsets.
        is_expensive: bool,
        /// `true` iff no other leaf in the same
        /// [`WindowExprPlan`](super::WindowExprPlan) reads `col_idx`, making
        /// non-materializing sub-mask decoding sound when `col_idx` is
        /// exclusive filter-only.
        unique_col_ref: bool,
    },
    /// Non-repeated group (`Struct`/`List`/`Map`) `IsNull` / `IsNotNull` check.
    Group {
        col_idx: usize,
        struct_path: Vec<usize>,
        condition: PhysicalPredicateKind,
    },
    /// Built-in or registered `Int64` virtual column predicate (always two-valued).
    Virtual { pred: VirtualPredicate },
}

/// Declarative expression tree compiled for lazy, short-circuiting window
/// evaluation with iterative [`Drop`].
#[derive(Debug, Clone)]
pub(crate) enum WindowExprNode {
    Literal(Option<bool>),
    Leaf(Box<WindowExprLeaf>),
    Not(Box<Self>),
    /// Children ordered cheapest-first for short-circuiting.
    And(Vec<Self>),
    /// Children ordered cheapest-first for short-circuiting.
    Or(Vec<Self>),
}

impl Drop for WindowExprNode {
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
