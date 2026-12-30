//! Translating a host language's boolean expressions into Parquet scan filters.
//!
//! A binding represents the caller's conditions as a [`FilterExpr`]. The same
//! expression can combine comparisons, null checks, and nested groups of
//! conditions with `AND`, `OR`, and `NOT`.
//!
//! # Interpreting a literal
//!
//! A host number such as `90` might refer to an integer score in one file
//! and a floating-point score in another. [`FilterSchema::bind`] identifies
//! the column in the schema selected for the scan. The binding uses
//! [`BoundColumn::value_type`] to convert the literal, even when the column
//! uses a dictionary.
//!
//! # Planning a scan
//!
//! A scan selects active users who either live in Korea or have a score
//! of at least 90. Every matching row must be active, so the reader can
//! use file statistics to skip row groups that contain no active users.
//! The country and score tests stay together because either one suffices
//! for an active user.
//!
//! [`FilterSchema::lower`] makes that split. The example accepts files with
//! either a 32-bit integer or a 64-bit floating-point score.
//!
//! ```no_run
//! use par1_bridge::filter::{ColumnUse, FilterExpr, FilterSchema};
//! use par1_bridge::ir::IrType;
//! use par1_bridge::reader::{OpenOptions, ParquetFile, ScanOptions, col};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let source = std::fs::File::open("users.parquet")?;
//! let file = ParquetFile::open(&source, OpenOptions::default())?;
//! let schema = FilterSchema::new(&file, &[]);
//!
//! let score = col("score");
//! let bound = schema.bind(&score, ColumnUse::Value)?;
//! let high_score = match bound.value_type() {
//!     IrType::Int32 => score.ge(90_i32),
//!     IrType::Float64 => score.ge(90.0_f64),
//!     _ => return Err("unsupported score type".into()),
//! };
//!
//! let expr = FilterExpr::and([
//!     col("active").eq(true).into(),
//!     FilterExpr::or([col("country").eq("KR").into(), high_score.into()]),
//! ]);
//! let options = ScanOptions::new().with_filters(schema.lower(&expr)?);
//! let scan = file.scan(options)?;
//! # let _ = scan;
//! # Ok(())
//! # }
//! ```
//!
//! A missing score makes the comparison unknown under SQL null semantics.
//! An active user with a missing score still qualifies if the country is
//! `"KR"`. Only rows for which the full expression is true pass the filter.

mod binding;
mod lower;
mod mask;
mod predicate;
#[cfg(test)]
mod tests;

use std::ops::Not;

use par1_format::errors::Result;
use par1_reader::{ColumnPredicate, ParquetFile, ScanFilter, VirtualColumn};

pub use binding::{BoundColumn, ColumnUse, FilterSchema};

/// Maximum nesting depth of a [`FilterExpr`] tree.
pub const MAX_FILTER_DEPTH: usize = 256;

/// A condition that determines which rows a scan returns.
///
/// A binding can combine column conditions with [`Self::and`], [`Self::or`],
/// and [`Self::negate`] while preserving the caller's grouping. A row passes
/// only when the whole expression is true. A comparison with a null value
/// normally gives an unknown result, even under negation.
///
/// [`FilterSchema::lower`] checks the expression against the scan schema
/// and rejects nesting beyond [`MAX_FILTER_DEPTH`]. Dropping the tree uses
/// an explicit stack so even rejected expressions can be released safely.
#[derive(Debug, Clone, PartialEq)]
pub enum FilterExpr {
    /// True when every child is true. An empty conjunction is true.
    And(Vec<Self>),
    /// True when any child is true. An empty disjunction is false.
    Or(Vec<Self>),
    /// Reverses true and false while preserving unknown.
    ///
    /// For a null `x`, `NOT(x = 1)` is unknown. If the condition uses
    /// `.or_null()`, the null passes the condition before negation, so
    /// the negated result is false.
    Not(Box<Self>),
    /// A test on one column. With `.or_null()`, null values pass the test.
    Condition(ColumnPredicate),
}

impl FilterExpr {
    /// Creates an `AND` expression.
    #[must_use]
    pub fn and(children: impl IntoIterator<Item = Self>) -> Self {
        Self::And(children.into_iter().collect())
    }

    /// Creates an `OR` expression.
    #[must_use]
    pub fn or(children: impl IntoIterator<Item = Self>) -> Self {
        Self::Or(children.into_iter().collect())
    }

    /// Creates a `NOT` expression.
    #[must_use]
    pub fn negate(inner: Self) -> Self {
        Self::Not(Box::new(inner))
    }

    /// Wraps a leaf [`ColumnPredicate`].
    #[must_use]
    pub fn condition(condition: ColumnPredicate) -> Self {
        Self::Condition(condition)
    }
}

impl Not for FilterExpr {
    type Output = Self;

    fn not(self) -> Self::Output {
        Self::negate(self)
    }
}

impl From<ColumnPredicate> for FilterExpr {
    fn from(condition: ColumnPredicate) -> Self {
        Self::Condition(condition)
    }
}

impl Drop for FilterExpr {
    fn drop(&mut self) {
        let mut stack = Vec::new();
        match self {
            Self::And(children) | Self::Or(children) => stack.append(children),
            Self::Not(inner) => {
                stack.push(std::mem::replace(inner.as_mut(), Self::And(Vec::new())));
            }
            Self::Condition(_) => return,
        }
        while let Some(mut node) = stack.pop() {
            match &mut node {
                Self::And(children) | Self::Or(children) => stack.append(children),
                Self::Not(inner) => {
                    stack.push(std::mem::replace(inner.as_mut(), Self::And(Vec::new())));
                }
                Self::Condition(_) => {}
            }
        }
    }
}

/// Lowers `expr` into zero or more [`ScanFilter`]s ready to pass to
/// [`ScanOptions::with_filters`](par1_reader::ScanOptions::with_filters).
///
/// Convenience wrapper over [`FilterSchema::new`] and [`FilterSchema::lower`].
///
/// # Errors
///
/// Returns [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
/// if `expr` exceeds [`MAX_FILTER_DEPTH`], references an unknown/ambiguous
/// column, or binds an incompatible predicate scalar.
pub fn lower_filter_expr(
    expr: &FilterExpr,
    file: &ParquetFile,
    virtual_columns: &[VirtualColumn],
) -> Result<Vec<ScanFilter>> {
    FilterSchema::new(file, virtual_columns).lower(expr)
}
