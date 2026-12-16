//! Shared out-of-line byte-view descriptor rewriting parameterized over caller
//! buffer ownership and slot validity.

use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;

/// Action assigned to each original backing buffer when rewriting byte views.
#[derive(Clone, Copy)]
pub(crate) enum ViewBufPlan {
    Drop,
    Keep(u32),
    Span { new_idx: u32, base: u32 },
    Pack,
}

/// Per-slot validity query for [`rewrite_view_buffers`].
pub(crate) trait SlotValidity: Copy {
    fn is_valid(self, index: usize) -> bool;
}

/// Marks every view slot valid without branching.
#[derive(Clone, Copy)]
pub(crate) struct AllValidSlots;

impl SlotValidity for AllValidSlots {
    #[inline(always)]
    fn is_valid(self, _index: usize) -> bool {
        true
    }
}

impl SlotValidity for Option<BitSlice<'_>> {
    #[inline(always)]
    fn is_valid(self, index: usize) -> bool {
        self.is_none_or(|m| m.is_valid(index))
    }
}

/// Rewrites out-of-line (`> 12`-byte) descriptors in `views` according to
/// `plans`, copying entries routed to [`ViewBufPlan::Pack`] into buffers capped
/// at `max_packed_bytes` (allocated lazily on demand via `alloc_packed` and
/// finalized via `seal_packed`) while bounding buffer indices by `max_buf_idx`.
/// Slots for which `valid.is_valid(i)` is `false` are zeroed.
#[expect(
    clippy::too_many_arguments,
    reason = "shared view-buffer rewriter parameterized over caller buffer ownership"
)]
pub(crate) fn rewrite_view_buffers<V: SlotValidity, B>(
    views: &mut [u128],
    valid: V,
    old_buffers: &[B],
    plans: &[ViewBufPlan],
    new_buffers: &mut Vec<B>,
    max_packed_bytes: usize,
    max_buf_idx: usize,
    buf_bytes: impl Fn(&B) -> &[u8],
    mut alloc_packed: impl FnMut() -> Result<Vec<u8>>,
    mut seal_packed: impl FnMut(Vec<u8>) -> B,
    mut on_overflow: impl FnMut() -> ParquetError,
) -> Result<()> {
    let mut packed = Vec::<u8>::new();
    let mut packed_idx: Option<u32> = None;
    for (i, v) in views.iter_mut().enumerate() {
        if !valid.is_valid(i) {
            *v = 0;
            continue;
        }
        let len = *v as u32 as usize;
        if len <= 12 {
            continue;
        }
        let old_idx = (*v >> 64) as u32 as usize;
        match plans[old_idx] {
            ViewBufPlan::Keep(new_idx) => {
                *v = (*v & !(u128::from(u32::MAX) << 64)) | (u128::from(new_idx) << 64);
            }
            ViewBufPlan::Span { new_idx, base } => {
                let old_off = (*v >> 96) as u32;
                let new_off = old_off - base;
                let low64 = *v as u64;
                *v = u128::from(low64) | (u128::from(new_idx) << 64) | (u128::from(new_off) << 96);
            }
            ViewBufPlan::Pack => {
                let old_off = (*v >> 96) as u32 as usize;
                let slice = &buf_bytes(&old_buffers[old_idx])[old_off..old_off + len];
                if packed_idx.is_some() && packed.len().saturating_add(len) > max_packed_bytes {
                    new_buffers.push(seal_packed(std::mem::take(&mut packed)));
                    packed_idx = None;
                }
                let buf_idx = match packed_idx {
                    Some(idx) => idx,
                    None => {
                        if packed.capacity() == 0 {
                            packed = alloc_packed()?;
                        }
                        if new_buffers.len() > max_buf_idx {
                            return Err(on_overflow());
                        }
                        let idx = new_buffers.len() as u32;
                        packed_idx = Some(idx);
                        idx
                    }
                };
                if packed.len().saturating_add(len) > max_packed_bytes {
                    return Err(on_overflow());
                }
                let new_off = packed.len() as u32;
                packed.extend_from_slice(slice);
                let low64 = *v as u64;
                *v = u128::from(low64) | (u128::from(buf_idx) << 64) | (u128::from(new_off) << 96);
            }
            ViewBufPlan::Drop => unreachable!("long view referenced dropped buffer"),
        }
    }
    if packed_idx.is_some() && !packed.is_empty() {
        new_buffers.push(seal_packed(packed));
    }
    Ok(())
}
