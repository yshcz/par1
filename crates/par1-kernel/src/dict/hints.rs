//! Hardware cache prefetch hints shared by dictionary kernels.

/// Hints that `*p` will be read soon.
#[inline(always)]
pub(super) fn prefetch<T>(p: &T) {
    let p = std::ptr::from_ref(p);
    // Not under Miri, which cannot interpret inline assembly; the hint changes nothing
    // it could observe
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    #[expect(unsafe_code, reason = "non-faulting L1 hardware prefetch hint")]
    // SAFETY: [local] `prfm` is a hint that cannot fault, and `p` is a valid reference.
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{0}]",
            in(reg) p,
            options(nostack, readonly, preserves_flags)
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[expect(unsafe_code, reason = "non-faulting SSE hardware prefetch hint")]
    // SAFETY: [cpu-feature] SSE is baseline on x86_64 and `_mm_prefetch` is a non-faulting hint.
    unsafe {
        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(p.cast());
    }

    #[cfg(not(any(all(target_arch = "aarch64", not(miri)), target_arch = "x86_64")))]
    let _ = p;
}
