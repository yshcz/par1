//! Bounded dictionary gather primitives and SIMD LUT tables shared by `dict`
//! and `byte_sink`.

use par1_format::errors::{ParquetError, Result};
#[cfg(target_arch = "x86_64")]
use par1_ir::BitSlice;
use par1_ir::Pod;

use crate::buffers::InitCursor;

pub(crate) mod lut;
pub(crate) mod table;

const TWO_PASS_THRESHOLD: usize = 96;

impl<'a, U: Copy> table::GatherTable<'a, U> {
    #[inline(always)]
    pub(crate) fn get(self, key: u32) -> Result<&'a U> {
        self.dict()
            .get(key as usize)
            .ok_or_else(|| out_of_range(key, self.dict().len()))
    }

    /// Validates every key in `indices` locally and appends `dict[k]` to `out`.
    #[inline(always)]
    pub(crate) fn gather_checked(self, indices: &[u32], out: &mut InitCursor<'_, U>) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        if indices.len() < TWO_PASS_THRESHOLD {
            table::gather_scalar_branchless(self.dict(), indices, out)
        } else {
            table::gather_scalar_two_pass(self.dict(), indices, out)
        }
    }
}

impl<U: Pod> table::GatherTable<'_, U> {
    /// Validates every key in `indices` locally and gathers via prefetching,
    /// in-register SIMD LUT, or hybrid scalar lookups.
    #[inline(always)]
    pub(crate) fn gather_lut_or_scalar(
        self,
        indices: &[u32],
        prepared: &lut::PreparedLut,
        prefetch: bool,
        out: &mut InitCursor<'_, U>,
    ) -> Result<()> {
        if indices.is_empty() {
            return Ok(());
        }
        if size_of::<U>() > 0 && prefetch && indices.len() > table::PREFETCH_DIST {
            return table::gather_prefetch_two_pass(self.dict(), indices, out);
        }
        if matches!(size_of::<U>(), 1 | 2 | 4 | 8) && prepared.is_active() {
            check_max(max_index(indices), self.dict().len())?;
            let done = out.as_pod_bytes_cursor(|dst| {
                lut::gather_prepared_bytes(prepared, size_of::<U>(), indices, dst)
            });
            if done < indices.len() {
                table::gather_scalar_branchless(self.dict(), &indices[done..], out)?;
            }
            return Ok(());
        }
        self.gather_checked(indices, out)
    }
}

#[cfg(target_arch = "x86_64")]
impl table::GatherTable<'_, u128> {
    /// Validates `validity` and `indices` locally and scatters 16-byte values
    /// with a zero default via SSE2 vector loads and stores.
    #[inline(always)]
    pub(crate) fn gather_spaced_u128_zero(
        self,
        indices: &[u32],
        validity: &BitSlice<'_>,
        out: &mut InitCursor<'_, u128>,
    ) -> Result<()> {
        out.as_pod_bytes_cursor(|bytes| {
            bytes.write_unaligned_pod::<[u8; 16], _>(|dst| {
                self.gather_spaced_m128_zero(indices, validity, dst, |v| {
                    let b = v.to_ne_bytes();
                    // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
                    #[expect(unsafe_code, reason = "baseline SSE2 vector load")]
                    unsafe {
                        crate::simd::x86::load_m128i(&b)
                    }
                })
            })
        })
    }
}

#[cfg(target_arch = "x86_64")]
impl table::GatherTable<'_, [u8; 16]> {
    /// Validates `validity` and `indices` locally and scatters 16-byte byte
    /// arrays with a zero default via SSE2 vector loads and stores.
    #[inline(always)]
    pub(crate) fn gather_spaced_bytes16_zero(
        self,
        indices: &[u32],
        validity: &BitSlice<'_>,
        out: &mut InitCursor<'_, [u8; 16]>,
    ) -> Result<()> {
        self.gather_spaced_m128_zero(indices, validity, out, |v| {
            // SAFETY: [cpu-feature] SSE2 is baseline on x86_64.
            #[expect(unsafe_code, reason = "baseline SSE2 vector load")]
            unsafe {
                crate::simd::x86::load_m128i(v)
            }
        })
    }
}

#[cold]
#[inline(never)]
pub(crate) fn out_of_range(index: u32, len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "dictionary index {index} out of a dictionary of {len} values"
    ))
}

/// Returns an error unless `max`, the largest of some indices, is below `len`.
#[inline(always)]
pub(crate) fn check_max(max: u32, len: usize) -> Result<()> {
    if max as usize >= len {
        return Err(out_of_range(max, len));
    }
    Ok(())
}

/// AVX2 4x-unrolled unsigned `u32` maximum over `indices`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
fn max_index_avx2(indices: &[u32]) -> u32 {
    use std::arch::x86_64::{_mm256_max_epu32, _mm256_setzero_si256};

    use crate::simd::x86::{load_m256i_u32, m256i_to_u32x8};

    let (blocks, tail) = indices.as_chunks::<32>();
    let mut m0 = _mm256_setzero_si256();
    let mut m1 = m0;
    let mut m2 = m0;
    let mut m3 = m0;
    for b in blocks {
        let (v, _) = b.as_chunks::<8>();
        m0 = _mm256_max_epu32(m0, load_m256i_u32(&v[0]));
        m1 = _mm256_max_epu32(m1, load_m256i_u32(&v[1]));
        m2 = _mm256_max_epu32(m2, load_m256i_u32(&v[2]));
        m3 = _mm256_max_epu32(m3, load_m256i_u32(&v[3]));
    }
    let (chunks, rem) = tail.as_chunks::<8>();
    for c in chunks {
        m0 = _mm256_max_epu32(m0, load_m256i_u32(c));
    }
    let m = _mm256_max_epu32(_mm256_max_epu32(m0, m1), _mm256_max_epu32(m2, m3));
    let mut top = m256i_to_u32x8(m).into_iter().fold(0u32, u32::max);
    for &i in rem {
        top = top.max(i);
    }
    top
}

/// Largest value of `indices`, or `0` when empty.
#[inline(always)]
pub(crate) fn max_index(indices: &[u32]) -> u32 {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if indices.len() >= 64 && crate::dispatch::has_avx2_popcnt() {
        // SAFETY: [cpu-feature] AVX2 verified above.
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        return unsafe { max_index_avx2(indices) };
    }
    indices.iter().fold(0, |m, &i| m.max(i))
}

/// Maximum of the 8 `W`-bit keys packed in `x`.
#[inline(always)]
pub(crate) fn max_group8<const W: usize>(x: u64) -> u32 {
    let mask = (1u64 << W) - 1;
    let mut m = 0u32;
    for i in 0..8 {
        m = m.max(((x >> (i * W)) & mask) as u32);
    }
    m
}

/// Validates that all 8 `W`-bit keys packed in `x` are `< dict_len`.
#[inline(always)]
pub(crate) fn check_group8<const W: usize>(x: u64, dict_len: usize) -> Result<()> {
    if W == 1 {
        if dict_len == 1 && x != 0 {
            return Err(out_of_range(1, 1));
        }
        return Ok(());
    }
    if W == 2 {
        let direct = match dict_len {
            1 => 0xFFFF,
            2 => 0xAAAA,
            _ => 0,
        };
        let both = if dict_len == 3 { 0x5555 } else { 0 };
        if (x & direct) | (x & (x >> 1) & both) != 0 {
            return Err(out_of_range(max_group8::<2>(x), dict_len));
        }
        return Ok(());
    }
    check_max(max_group8::<W>(x), dict_len)
}
