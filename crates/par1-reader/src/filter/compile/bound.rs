//! Shared range-bound and predicate-error helpers for scalar domain binding.

use par1_format::errors::{ParquetError, Result};

use super::super::ScalarValue;

#[cold]
#[inline(never)]
pub(super) fn string_pred_invalid() -> ParquetError {
    ParquetError::invalid_input(
        "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns",
    )
}

/// A bound of a [`ColumnPred::Range`](super::super::ColumnPred::Range) with its
/// scalar read by `scalar`.
pub(super) fn bind_bound<T>(
    bound: Option<&(ScalarValue, bool)>,
    scalar: impl Fn(&ScalarValue) -> Result<T>,
) -> Result<Option<(T, bool)>> {
    bound
        .map(|(value, inclusive)| Ok((scalar(value)?, *inclusive)))
        .transpose()
}
