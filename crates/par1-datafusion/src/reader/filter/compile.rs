//! Structured single-column predicate compilation (`ScanFilter::Expr`), leaf
//! target resolution, and lossless cast inversion.

use std::ops::ControlFlow;
use std::sync::Arc;

use arrow_schema::{DataType, Schema};
use bytes::Bytes;
use datafusion_common::ScalarValue as DfScalarValue;
use datafusion_expr::Operator;
use datafusion_functions::core::getfield::GetFieldFunc;
use datafusion_functions::string::contains::ContainsFunc;
use datafusion_functions::string::ends_with::EndsWithFunc;
use datafusion_functions::string::starts_with::StartsWithFunc;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions::{
    BinaryExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr, Literal,
    NotExpr, TryCastExpr,
};
use datafusion_physical_expr::utils::{split_conjunction, split_disjunction};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use par1_arrow::reader::{
    ColumnPredicate, ColumnSelector, ParquetFile, ScanFilter, ValuePredicate,
};

use crate::reader::cast::classify_cast;
use crate::reader::schema::unwrap_dictionary_type;

use super::literal::{
    PredicateLiteral, extract_utf8_scalar, in_list_literals, to_predicate_literal,
};

/// Milliseconds per calendar day (`Date32 -> Date64` exact scaling factor).
const MS_PER_DAY: i64 = 86_400_000;

/// An exact result for one static expression. A single predicate retains
/// its target so an outer OR can combine predicates on the same leaf.
pub(super) enum StaticFilterOutcome {
    AlwaysTrue,
    AlwaysFalse,
    ValuePredicate(ColumnPredicate),
    Conjunction(Vec<ScanFilter>),
}

impl StaticFilterOutcome {
    fn predicate(column: ColumnSelector, predicate: ValuePredicate) -> Self {
        Self::ValuePredicate(ColumnPredicate::new(column, predicate))
    }

    /// Append conditions to an AND, stopping if no row can satisfy it.
    pub(super) fn append_to(self, filters: &mut Vec<ScanFilter>) -> ControlFlow<()> {
        match self {
            Self::AlwaysTrue => {}
            Self::AlwaysFalse => return ControlFlow::Break(()),
            Self::ValuePredicate(predicate) => filters.push(predicate.into()),
            Self::Conjunction(parts) => filters.extend(parts),
        }

        ControlFlow::Continue(())
    }
}

/// A single-column condition after SQL constant folding. Both compilers
/// return `None` when they cannot derive a condition. That differs from
/// `AlwaysTrue`, which explicitly accepts every row, including NULLs.
#[derive(Debug, PartialEq)]
pub(super) enum ColumnOutcome {
    AlwaysTrue,
    AlwaysFalse,
    Pred {
        predicate: ValuePredicate,
        null_allowed: bool,
    },
}

impl ColumnOutcome {
    pub(super) fn pred(predicate: ValuePredicate) -> Self {
        Self::Pred {
            predicate,
            null_allowed: false,
        }
    }

    /// `x op NULL`: only `IS [NOT] DISTINCT FROM` can pass.
    pub(super) fn compare_null(op: Operator) -> Option<Self> {
        Some(match op {
            Operator::IsDistinctFrom => Self::pred(ValuePredicate::IsNotNull),
            Operator::IsNotDistinctFrom => Self::pred(ValuePredicate::IsNull),
            Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq => Self::AlwaysFalse,
            _ => return None,
        })
    }

    /// `x op val` for a non-NULL `val`.
    pub(super) fn compare(op: Operator, val: PredicateLiteral) -> Option<Self> {
        let range = |lower, upper| ValuePredicate::Range { lower, upper };
        Some(match op {
            Operator::Eq | Operator::IsNotDistinctFrom => Self::pred(ValuePredicate::Eq(val)),
            Operator::NotEq => Self::pred(ValuePredicate::NotEq(val)),
            Operator::IsDistinctFrom => Self::Pred {
                predicate: ValuePredicate::NotEq(val),
                null_allowed: true,
            },
            Operator::Lt => Self::pred(range(None, Some((val, false)))),
            Operator::LtEq => Self::pred(range(None, Some((val, true)))),
            Operator::Gt => Self::pred(range(Some((val, false)), None)),
            Operator::GtEq => Self::pred(range(Some((val, true)), None)),
            _ => return None,
        })
    }

    /// `x op lit` for a non-NULL `lit` outside the column's value domain:
    /// below it when `below` is set, above it otherwise.
    fn compare_out_of_domain(op: Operator, below: bool) -> Option<Self> {
        Some(match (op, below) {
            (Operator::Eq | Operator::IsNotDistinctFrom, _)
            | (Operator::Lt | Operator::LtEq, true)
            | (Operator::Gt | Operator::GtEq, false) => Self::AlwaysFalse,
            (Operator::NotEq, _)
            | (Operator::Gt | Operator::GtEq, true)
            | (Operator::Lt | Operator::LtEq, false) => Self::pred(ValuePredicate::IsNotNull),
            (Operator::IsDistinctFrom, _) => Self::AlwaysTrue,
            _ => return None,
        })
    }

    /// `x [NOT] IN (vals)`, where `has_null` records a NULL list item.
    pub(super) fn in_list(mut vals: Vec<PredicateLiteral>, has_null: bool, negated: bool) -> Self {
        match (negated, vals.len()) {
            // SQL 3VL: `x NOT IN (..., NULL)` never evaluates to true.
            (true, _) if has_null => Self::AlwaysFalse,
            // `x NOT IN ()` is always true (even for NULL).
            (true, 0) => Self::AlwaysTrue,
            (true, _) => Self::pred(ValuePredicate::NotIn(Arc::from(vals))),
            (false, 0) => Self::AlwaysFalse,
            (false, 1) => Self::pred(ValuePredicate::Eq(vals.pop().expect("len == 1"))),
            (false, _) => Self::pred(ValuePredicate::In(Arc::from(vals))),
        }
    }

    fn bind(self, column: ColumnSelector) -> StaticFilterOutcome {
        match self {
            Self::AlwaysTrue => StaticFilterOutcome::AlwaysTrue,
            Self::AlwaysFalse => StaticFilterOutcome::AlwaysFalse,
            Self::Pred {
                predicate,
                null_allowed,
            } => StaticFilterOutcome::ValuePredicate(
                ColumnPredicate::new(column, predicate).with_null_allowed(null_allowed),
            ),
        }
    }
}

/// A non-repeated Parquet leaf and the casts applied to it. The compiler
/// uses the cast chain to translate comparisons back to the leaf's Arrow type.
#[derive(Debug, Clone)]
struct LeafTarget {
    column: ColumnSelector,
    leaf: usize,
    data_type: DataType,
    cast_chain: Vec<DataType>,
}

impl LeafTarget {
    fn is_string(&self) -> bool {
        matches!(
            unwrap_dictionary_type(&self.data_type),
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        )
    }

    fn is_date32_to_date64(&self) -> bool {
        matches!(unwrap_dictionary_type(&self.data_type), DataType::Date32)
            && self
                .cast_chain
                .last()
                .is_some_and(|t| matches!(unwrap_dictionary_type(t), DataType::Date64))
    }
}

/// Resolves table expressions adapted to one file against its Parquet leaves.
/// A successful compilation must enforce the entire expression. If any part
/// cannot be represented exactly, the caller keeps the DataFusion expression.
pub(super) struct PredicateCompiler<'a> {
    metadata: &'a ParquetFile,
}

impl<'a> PredicateCompiler<'a> {
    pub(super) fn new(metadata: &'a ParquetFile) -> Self {
        Self { metadata }
    }

    pub(super) fn compile(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<StaticFilterOutcome> {
        self.compile_expr(expr, false)
    }

    fn compile_expr(
        &self,
        expr: &Arc<dyn PhysicalExpr>,
        negated: bool,
    ) -> Option<StaticFilterOutcome> {
        if let Some(lit) = expr.downcast_ref::<Literal>() {
            return match lit.value() {
                DfScalarValue::Boolean(Some(b)) => Some(if b ^ negated {
                    StaticFilterOutcome::AlwaysTrue
                } else {
                    StaticFilterOutcome::AlwaysFalse
                }),
                DfScalarValue::Boolean(None) | DfScalarValue::Null => {
                    // `NOT NULL` is still `NULL` (falsy in WHERE).
                    Some(StaticFilterOutcome::AlwaysFalse)
                }
                _ => None,
            };
        }

        if let Some(not_expr) = expr.downcast_ref::<NotExpr>() {
            return self.compile_expr(not_expr.arg(), !negated);
        }

        if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
            let target = self.resolve_leaf(is_null.arg())?;
            let pred = if negated {
                ValuePredicate::IsNotNull
            } else {
                ValuePredicate::IsNull
            };

            return Some(StaticFilterOutcome::predicate(target.column, pred));
        }

        if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
            let target = self.resolve_leaf(is_not_null.arg())?;
            let pred = if negated {
                ValuePredicate::IsNull
            } else {
                ValuePredicate::IsNotNull
            };

            return Some(StaticFilterOutcome::predicate(target.column, pred));
        }

        if let Some(target) = self.resolve_leaf(expr)
            && matches!(unwrap_dictionary_type(&target.data_type), DataType::Boolean)
            && target.cast_chain.is_empty()
        {
            return Some(StaticFilterOutcome::predicate(
                target.column,
                ValuePredicate::Eq(PredicateLiteral::Bool(!negated)),
            ));
        }

        if let Some(bin) = expr.downcast_ref::<BinaryExpr>() {
            return match bin.op() {
                Operator::Or if negated => {
                    // Apply De Morgan's law before compiling each disjunct.
                    self.compile_conjunction(split_disjunction(expr), true)
                }
                Operator::Or => self.compile_or(expr),
                Operator::And if !negated => {
                    self.compile_conjunction(split_conjunction(expr), false)
                }
                Operator::And => None, // Evaluate the negated conjunction as a whole.
                _ => self.compile_comparison(bin, negated),
            };
        }

        if let Some(in_list) = expr.downcast_ref::<InListExpr>() {
            return self.compile_in_list(in_list, negated);
        }

        if let Some(like) = expr.downcast_ref::<LikeExpr>() {
            if like.case_insensitive() {
                return None;
            }

            let target = self.resolve_leaf(like.expr())?;
            if !target.is_string() {
                return None;
            }

            let pat_lit = like.pattern().downcast_ref::<Literal>()?;
            if pat_lit.value().is_null() {
                return Some(StaticFilterOutcome::AlwaysFalse);
            }

            let pat = extract_utf8_scalar(pat_lit.value())?;
            return Some(StaticFilterOutcome::predicate(
                target.column,
                ValuePredicate::Like {
                    pattern: Bytes::copy_from_slice(pat.as_bytes()),
                    escape: Some(b'\\'),
                    negated: like.negated() ^ negated,
                },
            ));
        }

        if let Some(func) = expr.downcast_ref::<ScalarFunctionExpr>() {
            return self.compile_string_udf(func, negated);
        }

        None
    }

    /// Lowers every part (each negated when `negated` is set) as one conjunction,
    /// folding constant parts; `None` if any part has no structured form.
    fn compile_conjunction<'b>(
        &self,
        parts: impl IntoIterator<Item = &'b Arc<dyn PhysicalExpr>>,
        negated: bool,
    ) -> Option<StaticFilterOutcome> {
        let mut filters = Vec::new();
        for part in parts {
            let outcome = self.compile_expr(part, negated)?;
            if outcome.append_to(&mut filters).is_break() {
                return Some(StaticFilterOutcome::AlwaysFalse);
            }
        }

        Some(if filters.is_empty() {
            StaticFilterOutcome::AlwaysTrue
        } else {
            StaticFilterOutcome::Conjunction(filters)
        })
    }

    fn compile_comparison(&self, bin: &BinaryExpr, negated: bool) -> Option<StaticFilterOutcome> {
        let (target, raw_op, lit) = if let Some(t) = self.resolve_leaf(bin.left())
            && let Some(l) = bin.right().downcast_ref::<Literal>()
        {
            (t, *bin.op(), l.value())
        } else if let Some(t) = self.resolve_leaf(bin.right())
            && let Some(l) = bin.left().downcast_ref::<Literal>()
        {
            (t, bin.op().swap()?, l.value())
        } else {
            return None;
        };

        let op = if negated { raw_op.negate()? } else { raw_op };

        // SQL 3VL for NULL literal RHS.
        let outcome = if lit.is_null() {
            ColumnOutcome::compare_null(op)?
        } else if target.is_date32_to_date64() {
            // Exact Euclidean bound tightening for `CAST(date32 AS Date64) op lit_ms`.
            date32_cast_date64_outcome(op, lit)?
        } else if let Some(outcome) = out_of_range_int_outcome(&target.data_type, op, lit) {
            // Out-of-range integer literals from lossless widening casts (for
            // example `CAST(int32_col AS Int64) = i64::MAX`).
            outcome
        } else {
            ColumnOutcome::compare(op, to_predicate_literal(lit, &target.data_type)?)?
        };

        Some(outcome.bind(target.column))
    }

    fn compile_in_list(
        &self,
        in_list: &InListExpr,
        outer_negated: bool,
    ) -> Option<StaticFilterOutcome> {
        let target = self.resolve_leaf(in_list.expr())?;
        if target.is_date32_to_date64() {
            return None;
        }

        let (vals, has_null) = in_list_literals(in_list.list(), &target.data_type)?;
        let negated = in_list.negated() ^ outer_negated;
        Some(ColumnOutcome::in_list(vals, has_null, negated).bind(target.column))
    }

    /// For `(x = a AND ...) OR (x = b AND ...)`, every matching row
    /// satisfies `x IN (a, b)`. Each branch must constrain the same leaf.
    /// Keep the full disjunction to check the remaining conditions.
    pub(super) fn disjunction_bound(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<ScanFilter> {
        let branches = split_disjunction(expr);
        if branches.len() < 2 {
            return None;
        }

        let mut common = None;
        let mut values = Vec::with_capacity(branches.len());
        for branch in branches {
            let (leaf, value) = split_conjunction(branch).into_iter().find_map(|part| {
                let bin = part.downcast_ref::<BinaryExpr>()?;
                if *bin.op() != Operator::Eq {
                    return None;
                }

                let StaticFilterOutcome::ValuePredicate(ColumnPredicate {
                    column,
                    predicate: ValuePredicate::Eq(value),
                    null_allowed: false,
                    ..
                }) = self.compile_comparison(bin, false)?
                else {
                    return None;
                };

                let leaf = self.leaf_index(&column)?;
                common
                    .is_none_or(|previous| previous == leaf)
                    .then_some((leaf, value))
            })?;

            common = Some(leaf);
            values.push(value);
        }

        Some(ScanFilter::expr(ColumnPredicate::new(
            ColumnSelector::Leaf(common?),
            ValuePredicate::In(values.into()),
        )))
    }

    fn compile_or(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<StaticFilterOutcome> {
        let disjuncts = split_disjunction(expr);
        if disjuncts.len() < 2 {
            return None;
        }

        // Separate `col IS NULL` disjuncts from value disjuncts.
        let mut null_leaf: Option<(usize, ColumnSelector)> = None;
        let mut rest = Vec::with_capacity(disjuncts.len());
        for d in disjuncts {
            if let Some(is_null) = d.downcast_ref::<IsNullExpr>()
                && let Some(t) = self.resolve_leaf(is_null.arg())
            {
                if let Some((prev_leaf, _)) = &null_leaf
                    && *prev_leaf != t.leaf
                {
                    return None;
                }

                null_leaf = Some((t.leaf, t.column));
            } else {
                rest.push(d);
            }
        }

        if rest.is_empty() {
            let (_, target) = null_leaf?;
            return Some(StaticFilterOutcome::predicate(
                target,
                ValuePredicate::IsNull,
            ));
        }

        // A single predicate on the same leaf can accept NULLs directly.
        if rest.len() == 1
            && let Some((nl, null_target)) = null_leaf
        {
            return match self.compile(rest[0])? {
                StaticFilterOutcome::AlwaysTrue => Some(StaticFilterOutcome::AlwaysTrue),
                StaticFilterOutcome::AlwaysFalse => Some(StaticFilterOutcome::predicate(
                    null_target,
                    ValuePredicate::IsNull,
                )),
                StaticFilterOutcome::ValuePredicate(p)
                    if self.leaf_index(&p.column) == Some(nl) =>
                {
                    Some(StaticFilterOutcome::ValuePredicate(p.or_null()))
                }
                _ => None,
            };
        }

        // Equalities on the same leaf form one IN list.
        let mut common_leaf: Option<(usize, ColumnSelector)> = null_leaf.clone();
        let mut eq_vals = Vec::with_capacity(rest.len());
        for d in rest {
            match self.compile(d)? {
                StaticFilterOutcome::AlwaysTrue => return Some(StaticFilterOutcome::AlwaysTrue),
                StaticFilterOutcome::AlwaysFalse => {}
                StaticFilterOutcome::ValuePredicate(ColumnPredicate {
                    column,
                    predicate: ValuePredicate::Eq(v),
                    null_allowed: false,
                    ..
                }) => {
                    let leaf = self.leaf_index(&column)?;
                    if let Some((prev, _)) = &common_leaf {
                        if *prev != leaf {
                            return None;
                        }
                    } else {
                        common_leaf = Some((leaf, column));
                    }

                    eq_vals.push(v);
                }
                _ => return None,
            }
        }

        let (_, target) = common_leaf?;
        if eq_vals.is_empty() {
            return Some(if null_leaf.is_some() {
                StaticFilterOutcome::predicate(target, ValuePredicate::IsNull)
            } else {
                StaticFilterOutcome::AlwaysFalse
            });
        }

        let predicate = if eq_vals.len() == 1 {
            ValuePredicate::Eq(eq_vals.pop().expect("len == 1"))
        } else {
            ValuePredicate::In(Arc::from(eq_vals))
        };

        Some(StaticFilterOutcome::ValuePredicate(
            ColumnPredicate::new(target, predicate).with_null_allowed(null_leaf.is_some()),
        ))
    }

    fn compile_string_udf(
        &self,
        func: &ScalarFunctionExpr,
        negated: bool,
    ) -> Option<StaticFilterOutcome> {
        if func.args().len() != 2 {
            return None;
        }

        let inner: &dyn std::any::Any = func.fun().inner().as_ref();
        let is_starts = inner.is::<StartsWithFunc>();
        let is_ends = inner.is::<EndsWithFunc>();
        let is_contains = inner.is::<ContainsFunc>();
        if !is_starts && !is_ends && !is_contains {
            return None;
        }

        if negated && !is_contains {
            // `ValuePredicate` has `NotContains`, not `NotStartsWith`/`NotEndsWith`.
            return None;
        }

        let target = self.resolve_leaf(&func.args()[0])?;
        if !target.is_string() {
            return None;
        }

        let lit = func.args()[1].downcast_ref::<Literal>()?;
        if lit.value().is_null() {
            return Some(StaticFilterOutcome::AlwaysFalse);
        }

        let needle = extract_utf8_scalar(lit.value())?;
        let bytes = Bytes::copy_from_slice(needle.as_bytes());
        let pred = if is_starts {
            ValuePredicate::StartsWith(bytes)
        } else if is_ends {
            ValuePredicate::EndsWith(bytes)
        } else if negated {
            ValuePredicate::NotContains(bytes)
        } else {
            ValuePredicate::Contains(bytes)
        };

        Some(StaticFilterOutcome::predicate(target.column, pred))
    }

    fn resolve_leaf(&self, expr: &Arc<dyn PhysicalExpr>) -> Option<LeafTarget> {
        // Reject `TryCastExpr` explicitly — it may convert non-null values to NULL.
        if expr.downcast_ref::<TryCastExpr>().is_some() {
            return None;
        }

        // Unwrap lossless, order-preserving `CastExpr` chains.
        if let Some(cast) = expr.downcast_ref::<CastExpr>() {
            let mut inner = self.resolve_leaf(cast.expr())?;
            let prev_type = inner.cast_chain.last().unwrap_or(&inner.data_type);
            if !is_lossless_order_preserving_cast(prev_type, cast.cast_type()) {
                return None;
            }

            inner.cast_chain.push(cast.cast_type().clone());
            return Some(inner);
        }

        // Flat top-level column.
        if let Some(col) = expr.downcast_ref::<Column>() {
            let leaf = self.metadata.leaf_mapping().leaf_for_name(col.name())?;
            let descr = self.metadata.parquet_schema().columns().get(leaf)?;
            if descr.max_rep_level() > 0 {
                return None;
            }

            let field = self.metadata.leaf_mapping().arrow_field_for_leaf(leaf)?;
            return Some(LeafTarget {
                column: ColumnSelector::Leaf(leaf),
                leaf,
                data_type: field.data_type().clone(),
                cast_chain: Vec::new(),
            });
        }

        // Nested struct leaf via `get_field(col, 'f')` chain (strictly non-repeated,
        // no intermediate CastExpr wrapping the struct).
        let mut path = Vec::new();
        if extract_struct_get_field_path(expr, &mut path) {
            let parts: Vec<&str> = path.iter().map(String::as_str).collect();
            let leaf = self.metadata.leaf_mapping().leaf_for_path(&parts)?;
            let descr = self.metadata.parquet_schema().columns().get(leaf)?;
            if descr.max_rep_level() > 0 {
                return None;
            }

            // Confirm the root column in `physical_schema` is a Struct chain (never List/Map).
            if !path_is_pure_struct_chain(self.metadata.arrow_schema(), &parts) {
                return None;
            }

            let field = self.metadata.leaf_mapping().arrow_field_for_leaf(leaf)?;
            return Some(LeafTarget {
                column: ColumnSelector::Path(path),
                leaf,
                data_type: field.data_type().clone(),
                cast_chain: Vec::new(),
            });
        }

        None
    }

    fn leaf_index(&self, target: &ColumnSelector) -> Option<usize> {
        match target {
            ColumnSelector::Leaf(idx) => Some(*idx),
            ColumnSelector::Name(name) => self.metadata.leaf_mapping().leaf_for_name(name),
            ColumnSelector::Path(path) => {
                let parts: Vec<&str> = path.iter().map(String::as_str).collect();
                self.metadata.leaf_mapping().leaf_for_path(&parts)
            }
            ColumnSelector::FieldId(id) => self.metadata.leaf_mapping().leaf_for_field_id(*id),
            _ => None,
        }
    }
}

fn int_domain_bounds(dt: &DataType) -> Option<(i128, i128)> {
    match unwrap_dictionary_type(dt) {
        DataType::Int8 => Some((i128::from(i8::MIN), i128::from(i8::MAX))),
        DataType::Int16 => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
        DataType::Int32 => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        DataType::Int64 => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
        DataType::UInt8 => Some((0, i128::from(u8::MAX))),
        DataType::UInt16 => Some((0, i128::from(u16::MAX))),
        DataType::UInt32 => Some((0, i128::from(u32::MAX))),
        DataType::UInt64 => Some((0, i128::from(u64::MAX))),
        _ => None,
    }
}

fn scalar_as_i128(lit: &DfScalarValue) -> Option<i128> {
    match lit {
        DfScalarValue::Int8(Some(v)) => Some(i128::from(*v)),
        DfScalarValue::Int16(Some(v)) => Some(i128::from(*v)),
        DfScalarValue::Int32(Some(v)) => Some(i128::from(*v)),
        DfScalarValue::Int64(Some(v)) => Some(i128::from(*v)),
        DfScalarValue::UInt8(Some(v)) => Some(i128::from(*v)),
        DfScalarValue::UInt16(Some(v)) => Some(i128::from(*v)),
        DfScalarValue::UInt32(Some(v)) => Some(i128::from(*v)),
        DfScalarValue::UInt64(Some(v)) => Some(i128::from(*v)),
        DfScalarValue::Dictionary(_, inner) => scalar_as_i128(inner),
        _ => None,
    }
}

fn out_of_range_int_outcome(
    data_type: &DataType,
    op: Operator,
    lit: &DfScalarValue,
) -> Option<ColumnOutcome> {
    let (min_v, max_v) = int_domain_bounds(data_type)?;
    let v = scalar_as_i128(lit)?;
    if v < min_v {
        ColumnOutcome::compare_out_of_domain(op, true)
    } else if v > max_v {
        ColumnOutcome::compare_out_of_domain(op, false)
    } else {
        None
    }
}

fn date32_cast_date64_outcome(op: Operator, lit: &DfScalarValue) -> Option<ColumnOutcome> {
    let DfScalarValue::Date64(Some(ms)) = *lit else {
        return None;
    };

    let ms = i128::from(ms);
    let day_ms = i128::from(MS_PER_DAY);
    let (q, r) = (ms.div_euclid(day_ms), ms.rem_euclid(day_ms));
    if q < i128::from(i32::MIN) {
        return ColumnOutcome::compare_out_of_domain(op, true);
    }

    if q > i128::from(i32::MAX) || (q == i128::from(i32::MAX) && r != 0) {
        return ColumnOutcome::compare_out_of_domain(op, false);
    }

    let day = PredicateLiteral::Int32(i32::try_from(q).ok()?);
    if r == 0 {
        return ColumnOutcome::compare(op, day);
    }

    // The literal falls strictly inside day `q`: no day equals it, `x < lit`
    // is `x <= q`, and `x > lit` is `x > q`.
    match op {
        Operator::Lt | Operator::LtEq => ColumnOutcome::compare(Operator::LtEq, day),
        Operator::Gt | Operator::GtEq => ColumnOutcome::compare(Operator::Gt, day),
        _ => ColumnOutcome::compare_out_of_domain(op, false),
    }
}

fn extract_struct_get_field_path(expr: &Arc<dyn PhysicalExpr>, out: &mut Vec<String>) -> bool {
    let Some(func) = expr.downcast_ref::<ScalarFunctionExpr>() else {
        return false;
    };

    let inner: &dyn std::any::Any = func.fun().inner().as_ref();
    if !inner.is::<GetFieldFunc>() || func.args().len() != 2 {
        return false;
    }

    let Some(lit) = func.args()[1].downcast_ref::<Literal>() else {
        return false;
    };

    let Some(field_name) = extract_utf8_scalar(lit.value()) else {
        return false;
    };

    let parent = &func.args()[0];
    if let Some(col) = parent.downcast_ref::<Column>() {
        out.push(col.name().to_string());
        out.push(field_name.to_string());
        true
    } else if extract_struct_get_field_path(parent, out) {
        out.push(field_name.to_string());
        true
    } else {
        false
    }
}

fn path_is_pure_struct_chain(schema: &Schema, parts: &[&str]) -> bool {
    let Some((&root_name, rest)) = parts.split_first() else {
        return false;
    };

    let Ok(root_field) = schema.field_with_name(root_name) else {
        return false;
    };

    let mut current = root_field.data_type();
    for &part in rest {
        let DataType::Struct(children) = current else {
            return false;
        };

        let Some(child) = children.iter().find(|f| f.name() == part) else {
            return false;
        };

        current = child.data_type();
    }
    !current.is_nested()
}

/// Returns whether casting `from_type` to `to_type` is strictly lossless,
/// injective, and order-preserving over the full domain of `from_type`, so
/// comparisons `CAST(col AS to_type) op lit` can be inverted onto `col`.
///
/// ValuePredicate literal inversion requires both an unconditionally strictly
/// monotonic cast (`classify_cast(from_type, to_type).is_strictly_monotonic()`)
/// and explicit literal-inversion support in `compile.rs` and `literal.rs`.
/// Float widening (`Float16 -> Float32/Float64`, `Float32 -> Float64`) is
/// already rejected by `is_strictly_monotonic()` because signaling NaNs can
/// quietize; some unconditionally strictly monotonic casts — such as lossless
/// `Int -> Float`, `Utf8 -> Binary`, and `Date32 -> Timestamp` — are
/// intentionally excluded here because `literal.rs` does not invert literals
/// for them.
#[must_use]
pub(super) fn is_lossless_order_preserving_cast(from_type: &DataType, to_type: &DataType) -> bool {
    if !classify_cast(from_type, to_type).is_strictly_monotonic() {
        return false;
    }

    let from = unwrap_dictionary_type(from_type);
    let to = unwrap_dictionary_type(to_type);
    if from == to {
        return true;
    }

    use DataType::{
        Binary, BinaryView, Date32, Date64, Decimal32, Decimal64, Decimal128, Decimal256, Int8,
        Int16, Int32, Int64, LargeBinary, LargeUtf8, Timestamp, UInt8, UInt16, UInt32, UInt64,
        Utf8, Utf8View,
    };

    match (from, to) {
        // String family <-> string family.
        (Utf8 | LargeUtf8 | Utf8View, Utf8 | LargeUtf8 | Utf8View) => true,
        // Binary family <-> binary family.
        (Binary | LargeBinary | BinaryView, Binary | LargeBinary | BinaryView) => true,
        // Widening signed integers.
        (Int8, Int16 | Int32 | Int64) | (Int16, Int32 | Int64) | (Int32, Int64) => true,
        // Widening unsigned integers.
        (UInt8, UInt16 | UInt32 | UInt64) | (UInt16, UInt32 | UInt64) | (UInt32, UInt64) => true,
        // Unsigned -> strictly wider signed integer.
        (UInt8, Int16 | Int32 | Int64) | (UInt16, Int32 | Int64) | (UInt32, Int64) => true,
        // Exact calendar-day to epoch-millisecond cast.
        (Date32, Date64) => true,
        // Lossless decimal widening (exact rescaling validated per literal).
        (
            Decimal32(p1, s1) | Decimal64(p1, s1) | Decimal128(p1, s1) | Decimal256(p1, s1),
            Decimal32(p2, s2) | Decimal64(p2, s2) | Decimal128(p2, s2) | Decimal256(p2, s2),
        ) => {
            let int_digits1 = i16::from(*p1) - i16::from(*s1);
            let int_digits2 = i16::from(*p2) - i16::from(*s2);
            *s2 >= *s1 && int_digits2 >= int_digits1
        }
        // Same-unit UTC-adjusted timestamp display timezone change (underlying
        // UTC epoch ticks are identical).
        (Timestamp(u1, Some(tz1)), Timestamp(u2, Some(tz2)))
            if u1 == u2 && !tz1.is_empty() && !tz2.is_empty() =>
        {
            true
        }
        _ => false,
    }
}
