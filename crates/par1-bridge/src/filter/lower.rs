//! Choosing which parts of a filter the reader can apply independently.
//!
//! Each filter in a scan must pass for a row to survive. That lets the reader
//! apply the terms of a top-level `AND` separately and use eligible column
//! conditions to skip data. Splitting an `OR` the same way would require both
//! branches to pass.
//!
//! [`FilterSchema::lower`] simplifies each term and checks its columns and
//! literals before the scan starts. Conditions that still need to run together
//! become a batch predicate. Group null checks also take this path because
//! they depend on the assembled column's validity.

use par1_format::errors::{ParquetError, Result};
use par1_reader::{ColumnPredicate, ColumnSelector, CompiledCondition, ScanFilter, ValuePredicate};

use super::binding::{ColumnUse, FilterSchema};
use super::predicate::{ResidualExpr, compile_residual};
use super::{FilterExpr, MAX_FILTER_DEPTH};

impl FilterSchema<'_> {
    /// Lowers `expr` into zero or more [`ScanFilter`]s ready to pass to
    /// [`ScanOptions::with_filters`](par1_reader::ScanOptions::with_filters).
    ///
    /// Every column target and predicate scalar is validated upfront under SQL
    /// three-valued Kleene semantics (keeping only `TRUE` rows at selection,
    /// while leaf conditions marked `.or_null()` evaluate as two-valued before
    /// any enclosing `Not`). Standalone conjuncts—including unwrapped
    /// singleton `Or`, double negations `Not(Not(_))`, and negated nullability
    /// checks—lower to native [`ScanFilter::Expr`] pushdown filters whenever
    /// eligible; remaining `Or` / `Not` subtrees and group-column nullability
    /// checks compile into residual [`ScanFilter::Batch`] predicates.
    ///
    /// # Errors
    ///
    /// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if `expr` exceeds [`MAX_FILTER_DEPTH`], references an unknown/ambiguous
    /// column, or binds an incompatible predicate scalar.
    pub fn lower(&self, expr: &FilterExpr) -> Result<Vec<ScanFilter>> {
        validate_depth(expr)?;

        let mut conjuncts = Vec::new();
        flatten_and(expr, &mut conjuncts);

        let mut filters = Vec::with_capacity(conjuncts.len());
        for conjunct in conjuncts {
            match lower_conjunct(conjunct, *self)? {
                LoweredConjunct::AlwaysTrue => {}
                LoweredConjunct::AlwaysFalse => {
                    // `RowNumber IS NULL` folds to `VirtualPredKind::AlwaysFalse`
                    // and prunes every row group at plan time with zero batch calls.
                    filters.push(ScanFilter::from(ColumnSelector::RowNumber.is_null()));
                }
                LoweredConjunct::Pushdown(cond) => filters.push(ScanFilter::from(cond)),
                LoweredConjunct::Residual(residual) => {
                    filters.push(compile_residual(residual, *self)?);
                }
            }
        }
        Ok(filters)
    }
}

/// The plan for one term of a top-level conjunction.
///
/// A constant can admit or reject every row. Other terms become either a
/// native column condition or a predicate over a projected batch.
enum LoweredConjunct<'a> {
    AlwaysTrue,
    AlwaysFalse,
    Pushdown(ColumnPredicate),
    Residual(ResidualExpr<'a>),
}

pub(super) fn validate_depth(root: &FilterExpr) -> Result<()> {
    let mut stack = vec![(root, 0usize)];
    while let Some((node, depth)) = stack.pop() {
        if depth >= MAX_FILTER_DEPTH {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Filter expression nesting depth exceeds maximum of {MAX_FILTER_DEPTH}"
            )));
        }
        match node {
            FilterExpr::And(children) | FilterExpr::Or(children) => {
                for child in children {
                    stack.push((child, depth + 1));
                }
            }
            FilterExpr::Not(inner) => stack.push((inner, depth + 1)),
            FilterExpr::Condition(_) => {}
        }
    }
    Ok(())
}

pub(super) fn flatten_and<'a>(expr: &'a FilterExpr, out: &mut Vec<&'a FilterExpr>) {
    match expr {
        FilterExpr::And(children) => {
            for child in children {
                flatten_and(child, out);
            }
        }
        FilterExpr::Or(children) if children.len() == 1 => {
            flatten_and(&children[0], out);
        }
        FilterExpr::Not(inner) => match inner.as_ref() {
            FilterExpr::Not(double_inner) => flatten_and(double_inner, out),
            _ => out.push(expr),
        },
        other => out.push(other),
    }
}

fn lower_leaf_condition<'a>(
    cond: ColumnPredicate,
    schema: FilterSchema<'_>,
) -> Result<LoweredConjunct<'a>> {
    let column = schema.bind(&cond.column, ColumnUse::for_predicate(&cond.predicate))?;
    let compile_type = schema.compile_type_for_column(&column);
    let compiled = CompiledCondition::compile_with_semantics(
        &compile_type,
        &cond.predicate,
        cond.null_allowed,
        cond.semantics,
    )?;
    if column.supports_pushdown() {
        Ok(LoweredConjunct::Pushdown(cond))
    } else {
        Ok(LoweredConjunct::Residual(ResidualExpr::BoundCondition {
            target: column.into_target(),
            condition: compiled,
        }))
    }
}

fn lower_conjunct<'a>(
    expr: &'a FilterExpr,
    schema: FilterSchema<'_>,
) -> Result<LoweredConjunct<'a>> {
    match expr {
        FilterExpr::Or(children) if children.is_empty() => Ok(LoweredConjunct::AlwaysFalse),
        FilterExpr::Condition(cond) => lower_leaf_condition(cond.clone(), schema),
        FilterExpr::Not(inner) => match inner.as_ref() {
            FilterExpr::And(children) if children.is_empty() => Ok(LoweredConjunct::AlwaysFalse),
            FilterExpr::Or(children) if children.is_empty() => Ok(LoweredConjunct::AlwaysTrue),
            FilterExpr::Condition(ColumnPredicate {
                column,
                predicate: ValuePredicate::IsNull,
                ..
            }) => lower_leaf_condition(column.clone().is_not_null(), schema),
            FilterExpr::Condition(ColumnPredicate {
                column,
                predicate: ValuePredicate::IsNotNull,
                null_allowed: false,
                ..
            }) => lower_leaf_condition(column.clone().is_null(), schema),
            FilterExpr::Condition(ColumnPredicate {
                column,
                predicate: ValuePredicate::IsNotNull,
                null_allowed: true,
                ..
            }) => {
                // Validate the referenced column before folding `NOT(TRUE)`.
                let _ = schema.bind(column, ColumnUse::NullCheck)?;
                Ok(LoweredConjunct::AlwaysFalse)
            }
            _ => Ok(LoweredConjunct::Residual(ResidualExpr::Expr(expr))),
        },
        other => Ok(LoweredConjunct::Residual(ResidualExpr::Expr(other))),
    }
}
