//! Checked access to leaf storage and its logical windows.

use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::IrBuf;
use par1_ir::column::{IrData, Scalar};
use par1_ir::{IrColumn, Mask};

pub(crate) fn invalid(expected: &str) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Incompatible column storage: expected {expected}"
    ))
}

pub(crate) fn validity(input: &IrColumn) -> Option<Mask<'_>> {
    input.nulls().map(par1_ir::IrNulls::mask)
}

pub(crate) fn window<'a, T: Scalar>(values: &'a IrBuf<T>, column: &IrColumn) -> Result<&'a [T]> {
    Ok(&values.as_slice()[column.offset()..column.offset() + column.len()])
}

trait ShareableBytes {
    fn raw_bytes(&self) -> &[u8];
    fn allocation_size(&self) -> usize;
    fn as_byte_buf(&self) -> IrBuf<u8>;
}

impl<T: Scalar> ShareableBytes for IrBuf<T> {
    fn raw_bytes(&self) -> &[u8] {
        T::as_bytes(self.as_slice())
    }

    fn allocation_size(&self) -> usize {
        IrBuf::allocation_size(self)
    }

    fn as_byte_buf(&self) -> IrBuf<u8> {
        IrBuf::as_byte_buf(self)
    }
}

/// A validated PLAIN value range within an input column buffer.
pub(crate) struct Borrowed<'a> {
    source: &'a dyn ShareableBytes,
    range: Range<usize>,
}

impl<'a> Borrowed<'a> {
    pub(crate) fn bytes(&self) -> &'a [u8] {
        &self.source.raw_bytes()[self.range.clone()]
    }

    pub(crate) fn refer(&self, covered: u128) -> Option<IrBuf<u8>> {
        if covered * 2 < self.source.allocation_size() as u128 {
            return None;
        }
        let source = self.source.as_byte_buf();
        let referred = source.try_slice(self.range.clone()).ok()?;
        let source_range = source.allocation_range()?;
        let target = referred.allocation_range()?;
        (source.alloc_id() == referred.alloc_id()
            && target.start >= source_range.start
            && target.end <= source_range.end)
            .then_some(referred)
    }
}

pub(crate) fn borrow<T: Scalar>(values: &IrBuf<T>, range: Range<usize>) -> Option<Borrowed<'_>> {
    Some(Borrowed {
        source: values,
        range,
    })
}

pub(crate) fn borrow_bytes(values: &IrBuf<u8>, range: Range<usize>) -> Borrowed<'_> {
    Borrowed {
        source: values,
        range,
    }
}

pub(crate) fn dictionary_values(column: &IrColumn) -> Option<&IrColumn> {
    match column.data() {
        IrData::Dictionary { values, .. } => Some(values),
        _ => None,
    }
}
