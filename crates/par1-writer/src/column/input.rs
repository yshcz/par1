//! Checked access to leaf storage and its logical windows.

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::SharedBuffer;
use par1_ir::column::{ColumnData, Scalar, Values};
use par1_ir::{IrColumn, Mask};

pub(crate) fn invalid(expected: &str) -> ParquetError {
    ParquetError::InvalidInput(format!("Incompatible column storage: expected {expected}"))
}

pub(crate) fn validity(input: &IrColumn) -> Option<Mask<'_>> {
    input.nulls().map(par1_ir::IrNulls::mask)
}

pub(crate) fn window<'a, T: Scalar>(values: &'a Values<T>, column: &IrColumn) -> Result<&'a [T]> {
    Ok(&values.as_slice()?[column.offset()..column.offset() + column.len()])
}

pub(crate) fn dictionary_values(column: &IrColumn) -> Option<&IrColumn> {
    match column.data() {
        ColumnData::Dictionary { values, .. } => Some(values),
        _ => None,
    }
}

/// Selects a window from a native validity mask.
pub(crate) fn mask_window(
    nulls: Option<Mask<'_>>,
    offset: usize,
    len: usize,
) -> Result<Option<Mask<'_>>> {
    Ok(nulls.map(|mask| mask.window(offset, len)).transpose()?)
}

/// Selects a native validity window whose valid count is already known.
pub(crate) fn known_mask_window(
    nulls: Option<Mask<'_>>,
    offset: usize,
    len: usize,
    valid: usize,
) -> Result<Option<Mask<'_>>> {
    Ok(nulls
        .filter(|_| valid != len)
        .map(|mask| mask.window_with_valid(offset, len, valid))
        .transpose()?)
}

/// Counts valid rows in a validated column window.
pub(crate) fn valid_values(nulls: Option<Mask<'_>>, offset: usize, rows: usize) -> usize {
    nulls
        .filter(|n| n.known_valid_count() != Some(n.len()))
        .map_or(rows, |mask| {
            mask.window(offset, rows)
                .expect("validated column window")
                .valid_count()
        })
}

/// A validated PLAIN value range within a pinned input view.
pub(crate) enum Borrowed<'a> {
    Shared {
        source: &'a SharedBuffer,
        range: Range<usize>,
    },
    Owned(&'a [u8]),
}

impl<'a> Borrowed<'a> {
    pub(crate) fn bytes(&self) -> &'a [u8] {
        match self {
            Self::Shared { source, range } => &source.bytes()[range.clone()],
            Self::Owned(bytes) => bytes,
        }
    }

    pub(crate) fn refer(&self, covered: u128) -> Option<SharedBuffer> {
        let Self::Shared { source, range } = self else {
            return None;
        };
        if covered * 2 < source.allocation_size() as u128 {
            return None;
        }
        let referred = source.try_slice(range.clone()).ok()?;
        let source_range = source.allocation_range()?;
        let target = referred.allocation_range()?;
        (source.alloc_id() == referred.alloc_id()
            && target.start >= source_range.start
            && target.end <= source_range.end)
            .then_some(referred)
    }
}

pub(crate) fn borrow<T>(values: &Values<T>, range: Range<usize>) -> Option<Borrowed<'_>> {
    match values {
        Values::Shared(source) => Some(Borrowed::Shared { source, range }),
        Values::Owned(_) => None,
    }
}

pub(crate) fn borrow_bytes(values: &Values<u8>, range: Range<usize>) -> Borrowed<'_> {
    match values {
        Values::Shared(source) => Borrowed::Shared { source, range },
        Values::Owned(values) => Borrowed::Owned(&values[range]),
    }
}
