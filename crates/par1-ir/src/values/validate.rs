//! Byte-value and byte-view validation and view-offset bounds helpers shared
//! across [`super::raw`].

use crate::buffer::{IrBuf, RawBuf};
use crate::error::{IrError, Result};
use crate::offset::{Offset, Offsets};
use crate::scalar::Scalar;

/// Maximum byte-view backing buffer index accepted across view decoders,
/// compaction, and span remapping (matching Arrow's signed 32-bit index field).
pub const MAX_VIEW_BUF_INDEX: usize = i32::MAX as usize;

/// Maximum byte-view payload offset (and inclusive end offset `offset + len`)
/// within a single backing buffer (matching Arrow's signed 32-bit offset).
pub const MAX_VIEW_OFFSET: usize = i32::MAX as usize;

/// Converts a byte-view buffer index to its wire `u32` representation when it
/// does not exceed [`MAX_VIEW_BUF_INDEX`].
#[inline]
#[must_use]
pub const fn checked_view_buf_index(index: usize) -> Option<u32> {
    if index <= MAX_VIEW_BUF_INDEX {
        Some(index as u32)
    } else {
        None
    }
}

/// Converts the start of byte range `offset..offset + len` to its wire `u32`
/// representation when `offset + len` does not overflow or exceed
/// [`MAX_VIEW_OFFSET`].
#[inline]
#[must_use]
pub const fn checked_view_offset(offset: usize, len: usize) -> Option<u32> {
    match offset.checked_add(len) {
        Some(end) if end <= MAX_VIEW_OFFSET => Some(offset as u32),
        _ => None,
    }
}

pub(super) fn validate_values<O: Offset + Scalar>(
    offsets: &Offsets<O>,
    values: &RawBuf,
    utf8: bool,
) -> Result<()> {
    let last = offsets.last_usize();
    if last > values.len() {
        return Err(IrError::row_range("binary values", 0, last, values.len()));
    }
    if utf8 {
        let start = offsets.first_usize();
        let bytes = values.as_bytes();
        let span = std::str::from_utf8(&bytes[start..last])
            .map_err(|_| IrError::invalid("utf8 leaf contains invalid UTF-8 bytes"))?;
        for &raw in offsets.as_slice() {
            if !span.is_char_boundary(raw.as_usize() - start) {
                return Err(IrError::invalid(
                    "utf8 leaf offset does not lie on a character boundary",
                ));
            }
        }
    }
    Ok(())
}

pub(super) fn validate_views(
    views: &IrBuf<u128>,
    buffers: &[RawBuf],
    offset: usize,
    len: usize,
    utf8: bool,
) -> Result<()> {
    let end = offset
        .checked_add(len)
        .filter(|&e| e <= views.len())
        .ok_or_else(|| IrError::row_range("byte views", offset, len, views.len()))?;
    for &view in &views.as_slice()[offset..end] {
        let raw = view.to_le_bytes();
        let raw_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
        if raw_len > i32::MAX as u32 {
            return Err(IrError::invalid("byte view length exceeds i32::MAX"));
        }
        let byte_len = raw_len as usize;
        let payload = if byte_len <= 12 {
            if raw[4 + byte_len..16].iter().any(|&b| b != 0) {
                return Err(IrError::invalid(
                    "inline byte view tail padding is non-zero",
                ));
            }
            &raw[4..4 + byte_len]
        } else {
            let buf_idx = usize::try_from(i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]))
                .map_err(|_| IrError::invalid("byte view buffer index is negative"))?;
            let buf = buffers
                .get(buf_idx)
                .ok_or_else(|| IrError::invalid("byte view buffer index out of bounds"))?
                .as_bytes();
            let start = usize::try_from(i32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]))
                .map_err(|_| IrError::invalid("byte view offset is negative"))?;
            let stop = start
                .checked_add(byte_len)
                .ok_or_else(|| IrError::invalid("byte view range overflows usize"))?;
            let slice = buf
                .get(start..stop)
                .ok_or_else(|| IrError::invalid("byte view range exceeds backing buffer"))?;
            if slice[..4] != raw[4..8] {
                return Err(IrError::invalid(
                    "byte view prefix does not match target bytes",
                ));
            }
            slice
        };
        if utf8 && std::str::from_utf8(payload).is_err() {
            return Err(IrError::invalid("utf8 view contains invalid UTF-8 bytes"));
        }
    }
    Ok(())
}

#[inline]
pub(super) fn view_bytes<'a>(
    views: &'a IrBuf<u128>,
    buffers: &'a [RawBuf],
    slot: usize,
) -> &'a [u8] {
    const {
        assert!(cfg!(target_endian = "little"));
    }
    let raw = views.as_slice()[slot].to_le_bytes();
    let len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    if len <= 12 {
        let byte_start = slot * 16 + 4;
        &views.as_raw().as_bytes()[byte_start..byte_start + len]
    } else {
        let buf_idx = i32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
        let buf_off = i32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
        &buffers[buf_idx].as_bytes()[buf_off..buf_off + len]
    }
}
