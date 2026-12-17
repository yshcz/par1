//! Zero-sized CPU capability witness tokens and explicit once-per-call runtime
//! dispatch via [`dispatch_tiers!`].
//!
//! Each kernel lists only the capability tokens it specializes against,
//! ending in [`Baseline`]. On `x86_64`, `Avx2FastBmi2` is always gated on
//! `crate::cpu::has_fast_bmi2` so processors with microcoded `pext`/`pdep`
//! stay on the non-BMI2 path. On non-`x86_64` targets only [`Baseline`] is
//! compiled and executed.

use crate::bitops::{BitOps, PortableBitOps};
#[cfg(target_arch = "x86_64")]
use crate::bitops::{Bmi2BitOps, pdep_u64_bmi2, pext_u64_bmi2};

pub use crate::dispatch_tiers;

mod sealed {
    pub trait Sealed {}
}

/// Sealed zero-sized witness certifying the CPU features active inside a
/// [`KernelRunner::run`] invocation dispatched through [`dispatch_tiers!`].
pub trait CpuToken: sealed::Sealed + Copy + Send + Sync + 'static {
    /// [`BitOps`] implementation matching the features certified by `Self`.
    type BitOps: BitOps;

    /// Whether `x86_64` hardware `popcnt` is certified enabled.
    const HAS_POPCNT: bool = false;

    /// Whether `x86_64` hardware `avx2` (alongside `popcnt`) is certified
    /// enabled.
    const HAS_AVX2: bool = false;

    /// Whether `x86_64` fast (non-microcoded) `bmi2` is certified enabled via
    /// `crate::cpu::has_fast_bmi2`.
    const HAS_FAST_BMI2: bool = false;

    /// Returns the paired [`BitOps`] capability token without re-checking CPU
    /// features.
    fn bitops(self) -> Self::BitOps;

    /// Compresses the bits of `src` at set positions of `mask` into the low
    /// `mask.count_ones()` bits using fast BMI2 when certified by `Self`, or
    /// [`crate::bitops::pext_u64_portable`] otherwise.
    #[inline(always)]
    fn pext_u64(self, src: u64, mask: u64) -> u64 {
        self.bitops().pext_u64(src, mask)
    }

    /// Deposits the low `mask.count_ones()` bits of `src` into the set
    /// positions of `mask` using fast BMI2 when certified by `Self`, or
    /// [`crate::bitops::pdep_u64_portable`] otherwise.
    #[inline(always)]
    fn pdep_u64(self, src: u64, mask: u64) -> u64 {
        self.bitops().pdep_u64(src, mask)
    }
}

/// Computation parameterized over a [`CpuToken`] for once-per-call runtime
/// dispatch via [`dispatch_tiers!`].
///
/// Annotate [`Self::run`] with `#[inline(always)]` so its loop compiles inside
/// each `x86_64` `#[target_feature]` trampoline with no per-chunk call
/// boundary.
pub trait KernelRunner {
    /// Return value of [`Self::run`].
    type Output;

    /// Executes the kernel using capability witness `token`.
    fn run<T: CpuToken>(self, token: T) -> Self::Output;
}

/// Unconditional baseline capability witness (`SSE2` on `x86_64`, baseline
/// `NEON` on `aarch64`, portable code elsewhere).
#[derive(Debug, Clone, Copy, Default)]
pub struct Baseline;

impl Baseline {
    /// Returns [`Baseline`].
    #[inline]
    #[must_use]
    pub const fn detect() -> Option<Self> {
        Some(Self)
    }

    /// Executes `runner` with the baseline capability witness.
    #[inline]
    pub fn invoke<R: KernelRunner>(self, runner: R) -> R::Output {
        runner.run(self)
    }
}

impl sealed::Sealed for Baseline {}

impl CpuToken for Baseline {
    type BitOps = PortableBitOps;

    #[inline(always)]
    fn bitops(self) -> Self::BitOps {
        PortableBitOps
    }
}

/// `x86_64` capability witness certifying hardware `popcnt`.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy)]
pub struct Popcnt(());

#[cfg(target_arch = "x86_64")]
impl Popcnt {
    /// Returns a witness when `popcnt` is reported by runtime feature
    /// detection.
    #[inline]
    #[must_use]
    pub fn detect() -> Option<Self> {
        std::is_x86_feature_detected!("popcnt").then_some(Self(()))
    }

    /// Executes `runner` inside a `#[target_feature(enable = "popcnt")]`
    /// trampoline.
    #[inline]
    pub fn invoke<R: KernelRunner>(self, runner: R) -> R::Output {
        #[target_feature(enable = "popcnt")]
        #[inline]
        fn trampoline<R: KernelRunner>(runner: R, token: Popcnt) -> R::Output {
            runner.run(token)
        }
        #[expect(unsafe_code, reason = "POPCNT witness trampoline dispatch")]
        // SAFETY: [cpu-feature] `self` can only be constructed after `Popcnt::detect()`.
        unsafe {
            trampoline(runner, self)
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl sealed::Sealed for Popcnt {}

#[cfg(target_arch = "x86_64")]
impl CpuToken for Popcnt {
    type BitOps = PortableBitOps;

    const HAS_POPCNT: bool = true;

    #[inline(always)]
    fn bitops(self) -> Self::BitOps {
        PortableBitOps
    }
}

/// `x86_64` capability witness certifying hardware `avx2` and `popcnt`.
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy)]
pub struct Avx2Popcnt(());

#[cfg(target_arch = "x86_64")]
impl Avx2Popcnt {
    /// Returns a witness when both `avx2` and `popcnt` are reported by runtime
    /// feature detection.
    #[inline]
    #[must_use]
    pub fn detect() -> Option<Self> {
        (std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt"))
            .then_some(Self(()))
    }

    /// Executes `runner` inside a `#[target_feature(enable = "avx2,popcnt")]`
    /// trampoline.
    #[inline]
    pub fn invoke<R: KernelRunner>(self, runner: R) -> R::Output {
        #[target_feature(enable = "avx2,popcnt")]
        #[inline]
        fn trampoline<R: KernelRunner>(runner: R, token: Avx2Popcnt) -> R::Output {
            runner.run(token)
        }
        #[expect(unsafe_code, reason = "AVX2/POPCNT witness trampoline dispatch")]
        // SAFETY: [cpu-feature] `self` can only be constructed after `Avx2Popcnt::detect()`.
        unsafe {
            trampoline(runner, self)
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl sealed::Sealed for Avx2Popcnt {}

#[cfg(target_arch = "x86_64")]
impl CpuToken for Avx2Popcnt {
    type BitOps = PortableBitOps;

    const HAS_POPCNT: bool = true;
    const HAS_AVX2: bool = true;

    #[inline(always)]
    fn bitops(self) -> Self::BitOps {
        PortableBitOps
    }
}

/// `x86_64` capability witness certifying hardware `avx2`, `popcnt`, and fast
/// (non-microcoded) `bmi2` checked through [`crate::cpu::has_fast_bmi2`].
#[cfg(target_arch = "x86_64")]
#[derive(Debug, Clone, Copy)]
pub struct Avx2FastBmi2(Bmi2BitOps);

#[cfg(target_arch = "x86_64")]
impl Avx2FastBmi2 {
    /// Returns a witness when `avx2`, `popcnt`, and
    /// [`crate::cpu::has_fast_bmi2`] all report support.
    #[inline]
    #[must_use]
    pub fn detect() -> Option<Self> {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("popcnt") {
            Bmi2BitOps::new().map(Self)
        } else {
            None
        }
    }

    /// Executes `runner` inside a
    /// `#[target_feature(enable = "avx2,popcnt,bmi2")]` trampoline.
    #[inline]
    pub fn invoke<R: KernelRunner>(self, runner: R) -> R::Output {
        #[target_feature(enable = "avx2,popcnt,bmi2")]
        #[inline]
        fn trampoline<R: KernelRunner>(runner: R, token: Avx2FastBmi2) -> R::Output {
            runner.run(token)
        }
        #[expect(unsafe_code, reason = "AVX2/POPCNT/BMI2 witness trampoline dispatch")]
        // SAFETY: [cpu-feature] `self` can only be constructed after `Avx2FastBmi2::detect()`.
        unsafe {
            trampoline(runner, self)
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl sealed::Sealed for Avx2FastBmi2 {}

#[cfg(target_arch = "x86_64")]
impl CpuToken for Avx2FastBmi2 {
    type BitOps = Bmi2BitOps;

    const HAS_POPCNT: bool = true;
    const HAS_AVX2: bool = true;
    const HAS_FAST_BMI2: bool = true;

    #[inline(always)]
    fn bitops(self) -> Self::BitOps {
        self.0
    }

    #[inline(always)]
    fn pext_u64(self, src: u64, mask: u64) -> u64 {
        #[expect(unsafe_code, reason = "BMI2 witness pext dispatch")]
        // SAFETY: [cpu-feature] `Avx2FastBmi2` is only built after `has_fast_bmi2()`.
        unsafe {
            pext_u64_bmi2(src, mask)
        }
    }

    #[inline(always)]
    fn pdep_u64(self, src: u64, mask: u64) -> u64 {
        #[expect(unsafe_code, reason = "BMI2 witness pdep dispatch")]
        // SAFETY: [cpu-feature] `Avx2FastBmi2` is only built after `has_fast_bmi2()`.
        unsafe {
            pdep_u64_bmi2(src, mask)
        }
    }
}

/// Dispatches a [`crate::dispatch::KernelRunner`] to the first supported
/// witness token in an explicit ordered list terminating in `Baseline`.
///
/// Prefixing the token list with `when <expr> =>` bypasses runtime detection
/// and invokes `Baseline` directly when `<expr>` evaluates to `false` (for
/// example on short tails or under Miri). `<expr>` is evaluated before moving
/// `$runner`.
#[macro_export]
macro_rules! dispatch_tiers {
    ($runner:expr; Baseline $(,)?) => {
        $crate::dispatch::Baseline.invoke($runner)
    };
    ($runner:expr; when $cond:expr => $($tokens:ident),+ $(,)?) => {{
        #[cfg(target_arch = "x86_64")]
        let __allow = $cond;
        #[cfg(not(target_arch = "x86_64"))]
        let _ = $cond;
        let __runner = $runner;
        #[cfg(target_arch = "x86_64")]
        {
            if __allow {
                $crate::dispatch_tiers!(__runner; $($tokens),+)
            } else {
                $crate::dispatch::Baseline.invoke(__runner)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            $crate::dispatch::Baseline.invoke(__runner)
        }
    }};
    ($runner:expr; $token:ident, $($rest:ident),+ $(,)?) => {{
        let __runner = $runner;
        #[cfg(target_arch = "x86_64")]
        {
            if let ::core::option::Option::Some(__tok) = $crate::dispatch::$token::detect() {
                __tok.invoke(__runner)
            } else {
                $crate::dispatch_tiers!(__runner; $($rest),+)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            $crate::dispatch_tiers!(__runner; $($rest),+)
        }
    }};
}

/// Returns `true` on `x86_64` when `avx2` and `popcnt` are both available.
#[cfg(target_arch = "x86_64")]
#[inline]
#[must_use]
pub(crate) fn has_avx2() -> bool {
    Avx2Popcnt::detect().is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitops::pext_u64_portable;

    #[test]
    fn dispatched_pext_u64_matches_bit_by_bit() {
        struct Pext(u64, u64);
        impl KernelRunner for Pext {
            type Output = u64;

            #[inline(always)]
            fn run<T: CpuToken>(self, token: T) -> u64 {
                token.pext_u64(self.0, self.1)
            }
        }

        let cases = [
            (0u64, 0u64),
            (u64::MAX, u64::MAX),
            (0b10011, 0b10110),
            (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
            (0xF0F0_F0F0_F0F0_F0F0, 0xFF00_FF00_FF00_FF00),
            (0x8000_0000_0000_0001, 0x8000_0000_0000_0001),
            (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
        ];
        for (sel, valid) in cases {
            let mut expected = 0u64;
            let mut d = 0u32;
            for bit in 0..64 {
                if (valid >> bit) & 1 != 0 {
                    if (sel >> bit) & 1 != 0 {
                        expected |= 1u64 << d;
                    }
                    d += 1;
                }
            }
            assert_eq!(
                pext_u64_portable(sel, valid),
                expected,
                "portable sel={sel:#x} valid={valid:#x}"
            );
            assert_eq!(
                dispatch_tiers!(Pext(sel, valid); Avx2FastBmi2, Baseline),
                expected,
                "dispatched sel={sel:#x} valid={valid:#x}"
            );
        }
    }
}
