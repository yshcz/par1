//! Compile each conjunct for one file. Native predicates and DataFusion
//! expressions can run side by side. A dynamic bound may skip work, but the
//! original expression still decides which rows pass.

mod compile;
mod dynamic;
mod literal;
mod opaque;
#[cfg(all(test, feature = "writer"))]
mod tests;

use std::sync::Arc;

use arrow_schema::Schema;
use datafusion_common::Result;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_functions::core::file_row_index::FileRowIndexFunc;
use datafusion_functions::core::input_file_name::InputFileNameFunc;
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::utils::split_conjunction;
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use par1_arrow::reader::{ParquetFile, ScanFilter};

use crate::reader::schema::contains_dynamic_filter;

use compile::{PredicateCompiler, StaticFilterOutcome};
use dynamic::try_dynamic_bound;
use opaque::build_opaque_filter;

/// Returns whether `expr` can be safely reported as exact pushdown against
/// `table_schema`.
///
/// Rejects volatile expressions, virtual-column functions (`file_row_index`,
/// `input_file_name`), and expressions referencing columns outside
/// `table_schema`. Any expression accepted here is guaranteed to lower without
/// silent drop after per-file schema adaptation via [`lower_filters`].
#[must_use]
pub(crate) fn can_pushdown_filter(expr: &Arc<dyn PhysicalExpr>, table_schema: &Schema) -> bool {
    let mut supported = true;
    let visit = expr.apply(|node| {
        if node.is_volatile_node() {
            supported = false;
            return Ok(TreeNodeRecursion::Stop);
        }

        if let Some(func) = node.downcast_ref::<ScalarFunctionExpr>() {
            let inner: &dyn std::any::Any = func.fun().inner().as_ref();
            if inner.is::<FileRowIndexFunc>() || inner.is::<InputFileNameFunc>() {
                supported = false;
                return Ok(TreeNodeRecursion::Stop);
            }
        }

        if let Some(col) = node.downcast_ref::<Column>()
            && table_schema.index_of(col.name()).is_err()
        {
            supported = false;
            return Ok(TreeNodeRecursion::Stop);
        }

        Ok(TreeNodeRecursion::Continue)
    });

    visit.is_ok() && supported
}

/// Result of lowering a DataFusion filter expression for one physical Parquet
/// file.
#[derive(Debug, Default)]
pub(crate) struct LoweredFilters {
    /// Compiled `par1` filters; a row must satisfy every entry.
    pub(crate) filters: Vec<ScanFilter>,
    /// `true` when at least one conjunct folded statically to `false` or
    /// `NULL`, proving zero rows can match this file.
    pub(crate) statically_false: bool,
}

impl LoweredFilters {
    /// Marks the file as matching no row, dropping every compiled filter.
    fn into_statically_false(mut self) -> Self {
        self.statically_false = true;
        self.filters.clear();
        self
    }
}

/// Only an exact lowering can replace the original DataFusion expression.
/// An inexact filter must retain every row for which the expression is true.
enum Pushdown {
    Exact(StaticFilterOutcome),
    Inexact { candidate: Option<ScanFilter> },
}

/// The parent may remove its filter once the source accepts a predicate.
/// Every conjunct must therefore be enforced, folded, or return an error.
pub(crate) fn lower_filters(
    expr: &Arc<dyn PhysicalExpr>,
    metadata: &ParquetFile,
) -> Result<LoweredFilters> {
    let compiler = PredicateCompiler::new(metadata);
    let mut out = LoweredFilters::default();

    for conjunct in split_conjunction(expr) {
        let dynamic = contains_dynamic_filter(conjunct);
        let pushdown = if dynamic {
            Pushdown::Inexact {
                candidate: try_dynamic_bound(conjunct, metadata),
            }
        } else if let Some(exact) = compiler.compile(conjunct) {
            Pushdown::Exact(exact)
        } else {
            Pushdown::Inexact {
                candidate: compiler.disjunction_bound(conjunct),
            }
        };

        match pushdown {
            Pushdown::Exact(outcome) => {
                if outcome.append_to(&mut out.filters).is_break() {
                    return Ok(out.into_statically_false());
                }
            }
            Pushdown::Inexact { candidate } => {
                out.filters.extend(candidate);
                out.filters
                    .push(build_opaque_filter(conjunct, metadata, dynamic)?);
            }
        }
    }

    Ok(out)
}
