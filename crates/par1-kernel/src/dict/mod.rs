//! Dictionary encoding, decoding, and key-matching kernels.
//!
//! Split cleanly between the write path and the read path:
//!
//! - **Write-side interning**: [`fixed`] ([`FixedDictionary`]), [`wide`]
//!   ([`WideTable`]), [`bytes`] ([`ByteDictionary`]), and [`hash`] map values
//!   to compact dictionary keys while building a column chunk's dictionary
//!   page.
//! - **Read-side value resolution**: [`gather`] resolves RLE/bit-packed index
//!   streams against a decoded dictionary into flat primitive, offset, or view
//!   buffers.
//! - **Read-side key & filter fast paths**: [`keys`] extracts normalized
//!   dictionary key arrays directly when the output stays dictionary-encoded,
//!   and [`filter`] matches predicates directly on dictionary index streams
//!   without materializing rejected values.

pub mod bytes;
pub mod filter;
pub mod fixed;
pub mod gather;
pub mod hash;
pub mod keys;
pub mod wide;

pub use bytes::ByteDictionary;
pub use filter::{
    DictKeyPred, match_bitpacked_keys, match_bitpacked_keys_selected, match_dict_runs_all,
    match_dict_runs_selected, match_keys_bitset64, match_keys_bitset64_words,
};
pub use fixed::{Bits, FixedDictionary, FixedValue};
pub use wide::WideTable;

/// Hints that `*p` will be read soon.
#[inline(always)]
fn prefetch<T>(p: &T) {
    let p = std::ptr::from_ref(p);
    // Not under Miri, which cannot interpret inline assembly; the hint changes nothing
    // it could observe
    #[cfg(all(target_arch = "aarch64", not(miri)))]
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

    #[cfg(not(any(all(target_arch = "aarch64", not(miri)), target_arch = "x86_64")))]
    let _ = p;
}
