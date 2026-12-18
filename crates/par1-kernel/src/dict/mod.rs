//! Dictionary encoding, decoding, and key-matching kernels.
//!
//! Organized into write-side interners and read-side decoding and filtering:
//!
//! - Write-side interning: [`fixed`] ([`FixedDictionary`]), [`wide`]
//!   ([`WideDictionary`]), [`bytes`] ([`ByteDictionary`]), and [`hash`] map
//!   values to compact dictionary keys while building a column chunk's
//!   dictionary page.
//! - Read-side value resolution: [`gather`] resolves RLE / bit-packed index
//!   streams against a decoded dictionary into flat primitive, offset, or view
//!   buffers.
//! - Read-side key and filter fast paths: [`keys`] extracts normalized
//!   dictionary key buffers directly when the output stays dictionary-encoded,
//!   and [`filter`] matches predicates directly on dictionary index streams
//!   without materializing rejected values.

mod bucket_table;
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
pub use wide::WideDictionary;

/// 16-byte aligned wrapper for padding-free bucket lane arrays so SSE2 probes
/// emit aligned `movdqa`/`pcmpeqd` memory operands without raw casts in callers.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default)]
struct Aligned16<T>(T);

impl<T> std::ops::Deref for Aligned16<T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for Aligned16<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

#[cfg(target_arch = "x86_64")]
impl<const N: usize> Aligned16<[u32; N]> {
    #[target_feature(enable = "sse2")]
    #[inline]
    fn load_m128i<const CHUNK: usize>(&self) -> std::arch::x86_64::__m128i {
        const { assert!((CHUNK + 1) * 4 <= N) };
        let i = CHUNK * 4;
        std::arch::x86_64::_mm_setr_epi32(
            self.0[i].cast_signed(),
            self.0[i + 1].cast_signed(),
            self.0[i + 2].cast_signed(),
            self.0[i + 3].cast_signed(),
        )
    }
}

#[cfg(target_arch = "x86_64")]
impl<const N: usize> Aligned16<[u64; N]> {
    #[target_feature(enable = "sse2")]
    #[inline]
    fn load_m128i<const CHUNK: usize>(&self) -> std::arch::x86_64::__m128i {
        const { assert!((CHUNK + 1) * 2 <= N) };
        let i = CHUNK * 2;
        std::arch::x86_64::_mm_set_epi64x(self.0[i + 1].cast_signed(), self.0[i].cast_signed())
    }
}

#[cfg(target_arch = "x86_64")]
impl<const N: usize> Aligned16<[u128; N]> {
    #[target_feature(enable = "sse2")]
    #[inline]
    fn load_m128i<const CHUNK: usize>(&self) -> std::arch::x86_64::__m128i {
        const { assert!(CHUNK < N) };
        let v = self.0[CHUNK];
        std::arch::x86_64::_mm_set_epi64x((v >> 64) as i64, v as i64)
    }
}
