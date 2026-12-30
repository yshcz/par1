//! Derive a necessary condition on one column from a dynamic expression.
//! The full batch filter still checks ties, other join keys and any residual
//! expression. A bound must keep every row the snapshot could accept.

use std::sync::Arc;

use arrow_schema::FieldRef;
use datafusion_common::ScalarValue as DfScalarValue;
use datafusion_expr::Operator;
use datafusion_physical_expr::expressions::{
    BinaryExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, Literal,
};
use datafusion_physical_expr::utils::{split_conjunction, split_disjunction};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use par1_arrow::reader::ValuePredicate;

use super::super::compile::{ColumnOutcome, is_lossless_order_preserving_cast};
use super::super::literal::{PredicateLiteral, in_list_literals, to_predicate_literal};

/// Larger join key sets are summarized by their two endpoints.
pub(super) const MAX_DYNAMIC_IN_LIST_LEN: usize = 1024;

/// The leading field is fixed for the entire scan of this file.
pub(super) struct DynamicPredicateCompiler {
    field: FieldRef,
}

impl DynamicPredicateCompiler {
    pub(super) fn new(field: FieldRef) -> Self {
        Self { field }
    }

    pub(super) fn compile(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<ColumnOutcome> {
        if let Some(lit) = expr.downcast_ref::<Literal>() {
            return match lit.value() {
                DfScalarValue::Boolean(Some(true)) => Some(ColumnOutcome::AlwaysTrue),
                DfScalarValue::Boolean(Some(false) | None) | DfScalarValue::Null => {
                    Some(ColumnOutcome::AlwaysFalse)
                }
                _ => None,
            };
        }

        if let Some(is_null) = expr.downcast_ref::<IsNullExpr>()
            && self.matches_column(is_null.arg())
        {
            return Some(ColumnOutcome::pred(ValuePredicate::IsNull));
        }

        if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>()
            && self.matches_column(is_not_null.arg())
        {
            return Some(ColumnOutcome::pred(ValuePredicate::IsNotNull));
        }

        if let Some(bin) = expr.downcast_ref::<BinaryExpr>() {
            return match bin.op() {
                Operator::Or => self.compile_or(expr),
                Operator::And => self.compile_and(expr),
                _ => self.compile_comparison(bin),
            };
        }

        if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
            return self.compile_in_list(in_list);
        }

        None
    }

    fn compile_or(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<ColumnOutcome> {
        let disjuncts = split_disjunction(expr);
        let mut null_allowed = false;
        let mut non_null_disjuncts = Vec::with_capacity(disjuncts.len());
        for d in disjuncts {
            if let Some(is_null) = d.downcast_ref::<IsNullExpr>()
                && self.matches_column(is_null.arg())
            {
                null_allowed = true;
            } else {
                non_null_disjuncts.push(d);
            }
        }

        match non_null_disjuncts.as_slice() {
            [] => Some(ColumnOutcome::pred(ValuePredicate::IsNull)),
            [only] => {
                let outcome = self.compile(only)?;
                Some(match outcome {
                    ColumnOutcome::AlwaysTrue => ColumnOutcome::AlwaysTrue,
                    ColumnOutcome::AlwaysFalse => ColumnOutcome::pred(ValuePredicate::IsNull),
                    ColumnOutcome::Pred { predicate, .. } => ColumnOutcome::Pred {
                        predicate,
                        null_allowed: true,
                    },
                })
            }
            disjuncts => Some(ColumnOutcome::Pred {
                predicate: self.topk_bound(disjuncts)?,
                null_allowed,
            }),
        }
    }

    /// Recognizes multi-key TopK lexicographic disjunctions such as
    /// `(a < T1) OR (a = T1 AND b < T2)` or `(a > T1) OR (a = T1 AND b > T2)`
    /// and extracts the sound single-column tightening bound `a <= T1` or `a >= T1`.
    fn topk_bound(&self, disjuncts: &[&Arc<dyn PhysicalExpr>]) -> Option<ValuePredicate> {
        let bounds = disjuncts
            .iter()
            .map(|expr| self.leading_bounds(expr))
            .reduce(LeadingBounds::shared)?;

        if let Some(upper) = bounds.upper {
            return Some(ValuePredicate::Range {
                lower: None,
                upper: Some((upper, true)),
            });
        }

        bounds.lower.map(|lower| ValuePredicate::Range {
            lower: Some((lower, true)),
            upper: None,
        })
    }

    fn leading_bounds(&self, disjunct: &Arc<dyn PhysicalExpr>) -> LeadingBounds {
        let mut bounds = LeadingBounds::default();
        for conj in split_conjunction(disjunct) {
            let Some(bin) = conj.downcast_ref::<BinaryExpr>() else {
                continue;
            };

            let Some((op, lit)) = self.target_comparison(bin) else {
                continue;
            };

            // DataFusion normalizes signed zeros before evaluating comparisons.
            // Normalize before conversion, including Float16 stored as bytes.
            let Some(val) = to_predicate_literal(&lit.clone().normalize(), self.field.data_type())
            else {
                continue;
            };

            match op {
                Operator::Lt | Operator::LtEq => bounds.upper = Some(val),
                Operator::Gt | Operator::GtEq => bounds.lower = Some(val),
                Operator::Eq => {
                    bounds.upper = Some(val.clone());
                    bounds.lower = Some(val);
                }
                _ => {}
            }
        }

        bounds
    }

    fn compile_and(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<ColumnOutcome> {
        let mut lower_bound: Option<(PredicateLiteral, bool)> = None;
        let mut upper_bound: Option<(PredicateLiteral, bool)> = None;
        let mut best_point_or_set: Option<ValuePredicate> = None;

        for conj in split_conjunction(expr) {
            let pred = match self.compile(conj) {
                Some(ColumnOutcome::AlwaysFalse) => return Some(ColumnOutcome::AlwaysFalse),
                Some(ColumnOutcome::Pred {
                    predicate,
                    null_allowed: false,
                }) => predicate,
                _ => continue,
            };

            match pred {
                ValuePredicate::Range { lower, upper } => {
                    lower_bound = lower.or(lower_bound);
                    upper_bound = upper.or(upper_bound);
                }
                ValuePredicate::Eq(_) | ValuePredicate::In(_) => best_point_or_set = Some(pred),
                other if best_point_or_set.is_none() => best_point_or_set = Some(other),
                _ => {}
            }
        }

        // Prefer an exact `Eq` or bounded `In` set (which also drives Bloom and
        // dictionary pruning); otherwise emit the combined `[lower, upper]` range.
        if let Some(pred) = best_point_or_set {
            return Some(ColumnOutcome::pred(pred));
        }

        if lower_bound.is_none() && upper_bound.is_none() {
            return None;
        }

        Some(ColumnOutcome::pred(ValuePredicate::Range {
            lower: lower_bound,
            upper: upper_bound,
        }))
    }

    fn compile_comparison(&self, bin: &BinaryExpr) -> Option<ColumnOutcome> {
        let (op, lit) = self.target_comparison(bin)?;
        if lit.is_null() {
            ColumnOutcome::compare_null(op)
        } else {
            ColumnOutcome::compare(op, to_predicate_literal(lit, self.field.data_type())?)
        }
    }

    fn compile_in_list(&self, in_list: &InListExpr) -> Option<ColumnOutcome> {
        if !self.matches_column(in_list.expr()) {
            return None;
        }

        let items = in_list.list();
        if items.len() > MAX_DYNAMIC_IN_LIST_LEN {
            // A range can cover a large join key set only for a positive IN.
            if in_list.negated() {
                return None;
            }

            let (lo, hi) = self.in_list_bounds(items)?;
            return Some(ColumnOutcome::pred(ValuePredicate::Range {
                lower: Some((lo, true)),
                upper: Some((hi, true)),
            }));
        }

        let (vals, has_null) = in_list_literals(items, self.field.data_type())?;
        Some(ColumnOutcome::in_list(vals, has_null, in_list.negated()))
    }

    fn in_list_bounds(
        &self,
        items: &[Arc<dyn PhysicalExpr>],
    ) -> Option<(PredicateLiteral, PredicateLiteral)> {
        let mut bounds: Option<(&DfScalarValue, &DfScalarValue)> = None;
        for item in items {
            let val = item.downcast_ref::<Literal>()?.value();
            if val.is_null() {
                continue;
            }

            bounds = Some(match bounds {
                None => (val, val),
                Some((lo, hi)) => (
                    if val.partial_cmp(lo)?.is_lt() {
                        val
                    } else {
                        lo
                    },
                    if val.partial_cmp(hi)?.is_gt() {
                        val
                    } else {
                        hi
                    },
                ),
            });
        }

        let (lo, hi) = bounds?;
        Some((
            to_predicate_literal(lo, self.field.data_type())?,
            to_predicate_literal(hi, self.field.data_type())?,
        ))
    }

    fn matches_column(&self, expr: &Arc<dyn PhysicalExpr>) -> bool {
        if let Some(col) = expr.downcast_ref::<Column>() {
            return col.name() == self.field.name();
        }

        if let Some(cast) = expr.downcast_ref::<CastExpr>()
            && is_lossless_order_preserving_cast(self.field.data_type(), cast.cast_type())
        {
            return self.matches_column(cast.expr());
        }

        false
    }

    fn target_comparison<'a>(&self, bin: &'a BinaryExpr) -> Option<(Operator, &'a DfScalarValue)> {
        if self.matches_column(bin.left())
            && let Some(lit) = bin.right().downcast_ref::<Literal>()
        {
            return Some((*bin.op(), lit.value()));
        }

        if self.matches_column(bin.right())
            && let Some(lit) = bin.left().downcast_ref::<Literal>()
        {
            return Some((bin.op().swap()?, lit.value()));
        }

        None
    }
}

/// Inclusive bounds implied by one branch of a TopK predicate.
#[derive(Default)]
struct LeadingBounds {
    lower: Option<PredicateLiteral>,
    upper: Option<PredicateLiteral>,
}

impl LeadingBounds {
    /// An OR can keep a threshold only when every branch implies it.
    fn shared(self, other: Self) -> Self {
        Self {
            lower: Self::same_threshold(self.lower, other.lower),
            upper: Self::same_threshold(self.upper, other.upper),
        }
    }

    fn same_threshold(
        left: Option<PredicateLiteral>,
        right: Option<PredicateLiteral>,
    ) -> Option<PredicateLiteral> {
        let (left, right) = (left?, right?);
        // After zero normalization, equal NaNs must still have identical
        // sign and payload bits to denote the same threshold.
        let same = match (&left, &right) {
            (PredicateLiteral::Float32(a), PredicateLiteral::Float32(b)) => {
                a.to_bits() == b.to_bits()
            }
            (PredicateLiteral::Float64(a), PredicateLiteral::Float64(b)) => {
                a.to_bits() == b.to_bits()
            }
            _ => left == right,
        };

        same.then_some(left)
    }
}
