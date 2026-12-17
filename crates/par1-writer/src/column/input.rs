//! Checked access to normalized leaf storage and its logical windows.

use std::ops::Range;

use par1_format::errors::Result;
use par1_ir::BitSlice;
use par1_ir::buffer::{IrBuf, RawBuf};

use crate::leaf::LeafColumnData;

/// Selects a window of a validity bitmap, omitting null-free input.
pub(crate) fn mask_window(
    nulls: Option<BitSlice<'_>>,
    offset: usize,
    len: usize,
) -> Result<Option<BitSlice<'_>>> {
    Ok(nulls
        .filter(|m| m.known_valid_count() != Some(m.len()))
        .map(|m| m.window(offset, len))
        .transpose()?)
}

/// Selects a window of a validity bitmap, omitting null-free input and windows
/// whose caller-known valid count equals `len`.
pub(crate) fn page_mask_window(
    nulls: Option<BitSlice<'_>>,
    offset: usize,
    len: usize,
    valid: usize,
) -> Result<Option<BitSlice<'_>>> {
    mask_window(nulls.filter(|_| valid != len), offset, len)
}

#[inline]
pub(crate) fn validity(input: &LeafColumnData) -> Option<BitSlice<'_>> {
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
        let referred = self.source.try_slice(self.range.clone()).ok()?;
        Some(IrBuf::from(referred))
    }
}

#[inline]
pub(crate) fn borrow_raw(values: &RawBuf, range: Range<usize>) -> Borrowed<'_> {
    Borrowed {
        source: values,
        range,
    }
}
