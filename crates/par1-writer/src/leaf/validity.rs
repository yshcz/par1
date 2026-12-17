//! Windowed validity extraction reusing verified null counts when the owned
//! buffer preserves the borrowed mask allocation.

use par1_format::errors::Result;
use par1_ir::Validity;

use crate::input::ColumnInput;
use crate::invalid;

#[inline]
pub(super) fn validity_window<C: ColumnInput>(
    input: C,
    start: usize,
    len: usize,
) -> Result<Option<Validity>> {
    if len == 0 {
        return Ok(None);
    }
    let Some((buf, bit_offset)) = input.validity_buf() else {
        return Ok(None);
    };
    let Some(mask) = input.validity() else {
        return Err(invalid("validity mask matching validity_buf"));
    };
    let windowed = mask.window(start, len)?.verify();
    if windowed.null_count() == 0 {
        return Ok(None);
    }
    let shifted = bit_offset
        .checked_add(start)
        .ok_or_else(|| invalid("validity bit offset overflow"))?;
    let raw = input.to_raw_buf(buf);
    Ok(Validity::try_from_raw_matching(raw, shifted, windowed)?)
}
