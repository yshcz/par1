//! Residual execution plans ([`ResidualPlan`]) lowering simplified
//! [`ResidualExpr`] trees to native predicates, conjunctions, or compiled
//! [`WindowExprPlan`]s.

use std::sync::Arc;

use super::window::WindowExprPlan;
use crate::filter::optimize::expr::{BoundExprLeaf, BoundExprNode};
use crate::filter::optimize::specialize::ResidualExpr;
use crate::filter::predicate::{PhysicalPredicate, VirtualPredicate};
use crate::settings::VirtualColumnKind;

/// Builds a [`ResidualPlan`] for `residual.simplified()`, lowering collapsed
/// single predicates and pure native conjunctions directly to native execution
/// and compiling residual compound expressions into a short-circuiting
/// [`WindowExprPlan`].
pub(crate) fn build_residual_plan(
    residual: &ResidualExpr,
    base_col_indices: &[usize],
    base_virtual_cols: &[VirtualColumnKind],
    leaf_tier: &mut impl FnMut(usize) -> u8,
) -> ResidualPlan {
    match residual.simplified() {
        BoundExprNode::Leaf(leaf) => match leaf.as_ref() {
            BoundExprLeaf::Physical {
                pred,
                batch_root,
                batch_struct_path,
                ..
            } => {
                return ResidualPlan::Predicate {
                    pred: pred.clone(),
                    col_idx: base_col_indices[*batch_root],
                    struct_path: batch_struct_path.clone(),
                };
            }
            BoundExprLeaf::Virtual { pred, .. } => {
                return ResidualPlan::VirtualPredicate(pred.clone());
            }
            BoundExprLeaf::Group { .. } => {}
        },
        BoundExprNode::And(children)
            if !children.is_empty()
                && children.iter().all(|c| {
                    matches!(
                        c,
                        BoundExprNode::Leaf(leaf)
                            if matches!(
                                leaf.as_ref(),
                                BoundExprLeaf::Physical { .. } | BoundExprLeaf::Virtual { .. }
                            )
                    )
                }) =>
        {
            let mut virtual_terms = Vec::new();
            let mut physical_terms = Vec::new();
            let mut col_indices = Vec::new();
            for child in children {
                let BoundExprNode::Leaf(leaf) = child else {
                    unreachable!("checked all children are native leaves");
                };
                match leaf.as_ref() {
                    BoundExprLeaf::Virtual { pred, .. } => {
                        virtual_terms.push(PredicateTerm::Virtual(pred.clone()));
                    }
                    BoundExprLeaf::Physical {
                        pred,
                        batch_root,
                        batch_struct_path,
                        ..
                    } => {
                        let col_idx = base_col_indices[*batch_root];
                        col_indices.push(col_idx);
                        physical_terms.push(PredicateTerm::Physical {
                            pred: pred.clone(),
                            col_idx,
                            struct_path: batch_struct_path.clone(),
                        });
                    }
                    BoundExprLeaf::Group { .. } => unreachable!("checked above"),
                }
            }
            par1_ir::sort::sort_usize(&mut col_indices);
            col_indices.dedup();
            virtual_terms.extend(physical_terms);
            return ResidualPlan::Conjunction {
                terms: virtual_terms,
                col_indices,
            };
        }
        _ => {}
    }

    let col_indices: Vec<usize> = residual
        .active_physical_roots()
        .iter()
        .map(|&old_root| base_col_indices[old_root])
        .collect();
    let virtual_cols: Vec<VirtualColumnKind> = residual
        .active_virtual_slots()
        .iter()
        .map(|&old_vslot| base_virtual_cols[old_vslot])
        .collect();
    let plan = Arc::new(WindowExprPlan::compile(
        residual.simplified(),
        base_col_indices,
        leaf_tier,
    ));
    ResidualPlan::Compound(Box::new(CompoundPlan {
        col_indices,
        virtual_cols,
        plan,
    }))
}

/// One native leaf term inside a residual conjunction.
#[derive(Debug, Clone)]
pub(crate) enum PredicateTerm {
    Virtual(VirtualPredicate),
    Physical {
        pred: PhysicalPredicate,
        col_idx: usize,
        struct_path: Vec<usize>,
    },
}

/// Compacted residual compound expression plan.
#[derive(Clone)]
pub(crate) struct CompoundPlan {
    pub(crate) col_indices: Vec<usize>,
    pub(crate) virtual_cols: Vec<VirtualColumnKind>,
    pub(crate) plan: Arc<WindowExprPlan>,
}

/// Execution plan selected for a simplified
/// [`CompiledFilter::Expr`](crate::filter::compile::CompiledFilter::Expr)
/// residual expression.
#[derive(Clone)]
pub(crate) enum ResidualPlan {
    /// Collapsed to a single native physical predicate.
    Predicate {
        pred: PhysicalPredicate,
        col_idx: usize,
        struct_path: Vec<usize>,
    },
    /// Collapsed to a single zero-I/O native virtual predicate.
    VirtualPredicate(VirtualPredicate),
    /// Collapsed to a pure conjunction of native virtual and/or physical
    /// predicates (virtual terms first).
    Conjunction {
        terms: Vec<PredicateTerm>,
        /// Sorted unique physical `BoundColumn` indices referenced by `terms`.
        col_indices: Vec<usize>,
    },
    /// Residual compound expression or group null check.
    Compound(Box<CompoundPlan>),
}

impl ResidualPlan {
    /// Physical `BoundColumn` indices referenced by this residual plan.
    #[inline]
    pub(crate) fn column_indices(&self) -> &[usize] {
        match self {
            Self::Predicate { col_idx, .. } => std::slice::from_ref(col_idx),
            Self::VirtualPredicate(_) => &[],
            Self::Conjunction { col_indices, .. } => col_indices,
            Self::Compound(c) => &c.col_indices,
        }
    }

    /// Whether this residual plan evaluates solely over virtual columns with
    /// zero physical Parquet I/O.
    #[inline]
    pub(crate) fn is_virtual_only(&self) -> bool {
        match self {
            Self::VirtualPredicate(_) => true,
            Self::Conjunction {
                col_indices, terms, ..
            } => col_indices.is_empty() && !terms.is_empty(),
            Self::Compound(c) => c.col_indices.is_empty() && !c.virtual_cols.is_empty(),
            Self::Predicate { .. } => false,
        }
    }
}

impl std::fmt::Debug for ResidualPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Predicate {
                col_idx,
                struct_path,
                ..
            } => f
                .debug_struct("ResidualPlan::Predicate")
                .field("col_idx", col_idx)
                .field("struct_path", struct_path)
                .finish_non_exhaustive(),
            Self::VirtualPredicate(_) => f.write_str("ResidualPlan::VirtualPredicate(..)"),
            Self::Conjunction { terms, col_indices } => f
                .debug_struct("ResidualPlan::Conjunction")
                .field("terms", &terms.len())
                .field("col_indices", col_indices)
                .finish(),
            Self::Compound(c) => f
                .debug_struct("ResidualPlan::Compound")
                .field("col_indices", &c.col_indices)
                .field("virtual_cols", &c.virtual_cols)
                .finish_non_exhaustive(),
        }
    }
}
