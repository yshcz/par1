//! Pure alignment and layout arithmetic shared by [`super::raw`] and
//! [`super`] buffer APIs.

use std::alloc::Layout;
use std::mem::ManuallyDrop;
use std::num::NonZeroUsize;
use std::ptr::{self, NonNull};

use crate::error::{IrError, Result};
use crate::scalar::Scalar;

/// Maximum power-of-two byte alignment supported by [`super::InitBuf`] and
/// inline [`super::RawBuf`] allocations (64 bytes, cache-line aligned).
pub const MAX_BUF_ALIGN: usize = 64;

pub(crate) const MAX_BUF_ALIGN_LOG2: u8 = 6;

#[inline]
pub(super) const fn align_from_log2(align_log2: u8) -> usize {
    1usize << align_log2
}

#[inline]
pub(super) const fn dangling_aligned(align_log2: u8) -> NonNull<u8> {
    let align = NonZeroUsize::new(align_from_log2(align_log2)).expect("power of two is non-zero");
    NonNull::new(ptr::without_provenance_mut(align.get())).expect("non-zero address is non-null")
}

#[inline]
pub(super) fn vec_into_raw_parts<T>(vec: Vec<T>) -> (*mut T, usize, usize) {
    let mut vec = ManuallyDrop::new(vec);
    (vec.as_mut_ptr(), vec.len(), vec.capacity())
}

#[inline]
pub(super) const fn max_cap_for_align(align: usize) -> usize {
    (isize::MAX as usize) - (align - 1)
}

#[inline]
pub(super) fn align_to_log2(align: usize) -> Result<u8> {
    if !align.is_power_of_two() || align > MAX_BUF_ALIGN {
        return Err(IrError::invalid(
            "buffer alignment must be a power of two up to 64 bytes",
        ));
    }
    Ok(align.trailing_zeros() as u8)
}

pub(super) fn aligned_layout(min_cap: usize, align_log2: u8) -> Result<Layout> {
    debug_assert!(align_log2 <= MAX_BUF_ALIGN_LOG2 && min_cap > 0);
    let align = align_from_log2(align_log2);
    let max_cap = max_cap_for_align(align);
    let cap = min_cap
        .checked_next_multiple_of(align)
        .filter(|&c| c <= max_cap)
        .ok_or_else(|| IrError::count("init buffer bytes", min_cap, max_cap))?;
    Layout::from_size_align(cap, align).map_err(|_| IrError::invalid("invalid buffer layout"))
}

#[inline]
pub(super) const fn assert_inline_scalar<T: Scalar>() {
    const {
        assert!(size_of::<T>() > 0 && align_of::<T>() <= MAX_BUF_ALIGN);
    }
}
