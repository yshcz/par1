//! Facts about the CPU that kernels choose code paths by at run time, where
//! `is_x86_feature_detected!` alone would choose badly.

/// Whether the CPU has BMI2 with fast `pdep` and `pext`.
///
/// AMD processors before Zen 3 (family 17h and earlier, and Hygon's 18h) have
/// BMI2 but run `pdep` and `pext` in microcode, at a cost that grows with the
/// bits set in the mask, tens to hundreds of cycles: slower than the code the
/// instructions would replace. This is false on them.
#[cfg(target_arch = "x86_64")]
pub fn has_fast_bmi2() -> bool {
    use std::arch::x86_64::__cpuid;
    use std::sync::OnceLock;

    static FAST: OnceLock<bool> = OnceLock::new();

    *FAST.get_or_init(|| {
        if !std::is_x86_feature_detected!("bmi2") {
            return false;
        }

        // Miri cannot interpret `__cpuid` (inline assembly). It reports BMI2 only when the
        // build enables it, and then the `pext` paths are what it should check
        if cfg!(miri) {
            return true;
        }

        // SAFETY: [cpu-feature] `cpuid` is baseline on all x86_64 CPUs; Rust 1.88
        // (MSRV) still marks `__cpuid` as `unsafe fn`.
        #[expect(unsafe_code, reason = "__cpuid requires unsafe block on MSRV 1.88")]
        #[allow(
            unused_unsafe,
            clippy::allow_attributes,
            reason = "__cpuid requires unsafe on Rust 1.88 but is safe on newer toolchains"
        )]
        let (id, version) = unsafe { (__cpuid(0), __cpuid(1)) };
        let mut vendor = [0; 12];
        vendor[..4].copy_from_slice(&id.ebx.to_le_bytes());
        vendor[4..8].copy_from_slice(&id.edx.to_le_bytes());
        vendor[8..].copy_from_slice(&id.ecx.to_le_bytes());
        !microcoded_bmi2(&vendor, family(version.eax))
    })
}

/// The family of the processor signature `eax` of CPUID leaf 1.
#[cfg(any(test, target_arch = "x86_64"))]
fn family(eax: u32) -> u32 {
    let base = (eax >> 8) & 0xf;
    if base == 0xf {
        base + ((eax >> 20) & 0xff)
    } else {
        base
    }
}

/// Whether a processor of `vendor` and `family` runs `pdep` and `pext` in
/// microcode, if it has them.
#[cfg(any(test, target_arch = "x86_64"))]
fn microcoded_bmi2(vendor: &[u8; 12], family: u32) -> bool {
    /// The first AMD family with `pdep` and `pext` in hardware: Zen 3.
    const ZEN3: u32 = 0x19;

    matches!(vendor, b"AuthenticAMD" | b"HygonGenuine") && family < ZEN3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn families() {
        // Zen 2 (Ryzen 3000), Zen 3 (EPYC 7R13), Skylake, Excavator
        assert_eq!(family(0x0087_0f10), 0x17);
        assert_eq!(family(0x00a0_0f11), 0x19);
        assert_eq!(family(0x0005_06e3), 6);
        assert_eq!(family(0x0066_0f01), 0x15);
    }

    #[test]
    fn microcoded_on_amd_before_zen3() {
        assert!(microcoded_bmi2(b"AuthenticAMD", 0x15));
        assert!(microcoded_bmi2(b"AuthenticAMD", 0x17));
        assert!(microcoded_bmi2(b"HygonGenuine", 0x18));
        assert!(!microcoded_bmi2(b"AuthenticAMD", 0x19));
        assert!(!microcoded_bmi2(b"AuthenticAMD", 0x1a));
        assert!(!microcoded_bmi2(b"GenuineIntel", 6));
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn fast_needs_the_feature() {
        assert!(!has_fast_bmi2() || std::is_x86_feature_detected!("bmi2"));
    }
}
