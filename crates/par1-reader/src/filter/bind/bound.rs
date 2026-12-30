//! Shared range-bound and predicate-error helpers for scalar domain binding.

use par1_format::errors::{ParquetError, Result};

use crate::filter::ScalarValue;

#[cold]
#[inline(never)]
pub(super) fn string_pred_invalid() -> ParquetError {
    ParquetError::invalid_input(
        "StartsWith/EndsWith/Contains/NotContains/Like is only valid on string or binary columns",
    )
}

#[cold]
#[inline(never)]
pub(super) fn bbox_pred_invalid() -> ParquetError {
    ParquetError::invalid_input(
        "BboxIntersects is only valid on binary geospatial columns (GEOMETRY, GEOGRAPHY, or geoarrow.wkb)",
    )
}

/// A bound of a [`ValuePredicate::Range`](super::super::ValuePredicate::Range) with its
/// scalar read by `scalar`.
pub(super) fn bind_bound<T>(
    bound: Option<&(ScalarValue, bool)>,
    scalar: impl Fn(&ScalarValue) -> Result<T>,
) -> Result<Option<(T, bool)>> {
    bound
        .map(|(value, inclusive)| Ok((scalar(value)?, *inclusive)))
        .transpose()
}
