//! Dictionary interners, the gather of decoded dictionaries ([`gather`]),
//! and the keys of a dictionary array from dictionary indices ([`keys`]).

pub mod bytes;
pub mod fixed;
pub mod gather;
pub mod hash;
pub mod keys;

pub use bytes::ByteDictionary;
pub use fixed::{Bits, FixedDictionary, FixedValue};

/// Hints that `*p` will be read soon.
#[inline(always)]
fn prefetch<T>(p: &T) {
    let p = std::ptr::from_ref(p);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint that cannot fault, and `p` is a valid reference anyway
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{0}]",
            in(reg) p,
            options(nostack, readonly, preserves_flags)
        );
    }

    #[cfg(target_arch = "x86_64")]
    // SAFETY: as above; SSE is part of the x86_64 baseline
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast());
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}
