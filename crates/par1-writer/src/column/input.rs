//! Checked access to normalized leaf storage and its logical windows.

use std::ops::Range;

use par1_format::errors::ParquetError;
use par1_ir::Mask;
use par1_ir::buffer::{IrBuf, RawBuf};

use crate::leaf::LeafColumnData;

pub(crate) fn invalid(expected: &str) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Incompatible column storage: expected {expected}"
    ))
}

#[inline]
pub(crate) fn validity(input: &LeafColumnData) -> Option<Mask<'_>> {
    input.validity()
}

/// A validated PLAIN value range within a pinned input leaf buffer.
#[derive(Clone)]
pub(crate) struct Borrowed<'a> {
    source: &'a RawBuf,
    range: Range<usize>,
}

impl<'a> Borrowed<'a> {
    #[inline]
    pub(crate) fn bytes(&self) -> &'a [u8] {
        &self.source.as_bytes()[self.range.clone()]
    }

    pub(crate) fn refer(&self, covered: u128) -> Option<IrBuf<u8>> {
        if covered * 2 < self.source.allocation_size() as u128 {
            return None;
        }
        let source = self.source.clone();
        let referred = source.try_slice(self.range.clone()).ok()?;
        let source_range = source.allocation_range()?;
        let target = referred.allocation_range()?;
        (source.alloc_id() == referred.alloc_id()
            && target.start >= source_range.start
            && target.end <= source_range.end)
            .then(|| IrBuf::from(referred))
    }
}

#[inline]
pub(crate) fn borrow_raw(values: &RawBuf, range: Range<usize>) -> Borrowed<'_> {
    Borrowed {
        source: values,
        range,
    }
}
