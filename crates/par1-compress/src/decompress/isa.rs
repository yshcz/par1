//! Sealed runtime CPU feature capability tokens ([`SimdToken`], `IsaToken`)
//! shared across LZ77 decompression codecs.

/// Sealed zero-sized capability token for runtime-detected AVX2 execution.
#[cfg(feature = "lz4")]
#[derive(Clone, Copy)]
pub(super) struct IsaToken<const AVX2: bool>(());

/// Capability token witnessing runtime CPU SIMD feature detection.
#[cfg(any(feature = "snap", feature = "lz4"))]
#[derive(Clone, Copy)]
pub(super) struct SimdToken {
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
}

#[cfg(any(feature = "snap", feature = "lz4"))]
impl SimdToken {
    #[inline(always)]
    pub(super) fn detect() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            avx2: std::arch::is_x86_feature_detected!("avx2"),
        }
    }

    #[cfg(all(feature = "snap", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) fn has_avx2(self) -> bool {
        self.avx2
    }

    #[cfg(feature = "lz4")]
    #[inline(always)]
    pub(super) const fn portable(self) -> IsaToken<false> {
        let _ = self;
        IsaToken(())
    }

    #[cfg(all(feature = "lz4", target_arch = "x86_64"))]
    #[inline(always)]
    pub(super) const fn avx2(self) -> Option<IsaToken<true>> {
        if self.avx2 { Some(IsaToken(())) } else { None }
    }
}
