//! Bounded dictionary gather helpers verifying key ranges locally before any
//! unchecked table lookup.

use par1_format::errors::Result;
use par1_ir::BitSlice;

use crate::bitpack::NarrowGroups8;
use crate::buffers::InitCursor;
use crate::spread::{checked_dense, scatter_cursor_with_default};

use super::{check_group8, check_max, max_group8, max_index, out_of_range};

pub(super) const PREFETCH_DIST: usize = 8;

/// Single-pass branchless scalar gather with local bounds validation:
/// tracks `max_k`, clamps any out-of-range key to `0` (`dict_len >= 1`), and
/// rejects `max_k >= dict_len` on exit.
#[inline(always)]
#[expect(unsafe_code, reason = "unchecked dictionary lookup after local clamp")]
pub(super) fn gather_scalar_branchless<U: Copy>(
    dict: &[U],
    indices: &[u32],
    out: &mut InitCursor<'_, U>,
) -> Result<()> {
    let dict_len = dict.len();
    if dict_len == 0 {
        return Err(out_of_range(indices[0], 0));
    }
    let mut max_k = 0u32;
    out.write_map(indices, |k| {
        max_k = max_k.max(k);
        let idx = if (k as usize) < dict_len {
            k as usize
        } else {
            0
        };
        // SAFETY: [local] `dict_len >= 1`, so `idx < dict_len` always holds.
        unsafe { *dict.get_unchecked(idx) }
    });
    check_max(max_k, dict_len)
}

/// Two-pass scalar gather for large batches (`>= TWO_PASS_THRESHOLD`): verifies
/// `max_index(indices) < dict.len()` up front so the gather loop has no
/// per-element clamp on the load-address critical path and unrolls freely.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "unchecked dictionary lookup after local max_index check"
)]
pub(super) fn gather_scalar_two_pass<U: Copy>(
    dict: &[U],
    indices: &[u32],
    out: &mut InitCursor<'_, U>,
) -> Result<()> {
    check_max(max_index(indices), dict.len())?;
    out.write_map(indices, |k| {
        // SAFETY: [local] `k <= max_index(indices) < dict.len()`.
        unsafe { *dict.get_unchecked(k as usize) }
    });
    Ok(())
}

/// Two-pass prefetching gather for large batches.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "unchecked dictionary lookup and prefetch after local max_index check"
)]
pub(super) fn gather_prefetch_two_pass<U: Copy>(
    dict: &[U],
    indices: &[u32],
    out: &mut InitCursor<'_, U>,
) -> Result<()> {
    check_max(max_index(indices), dict.len())?;
    let split = indices.len() - PREFETCH_DIST;
    let (head, tail) = indices.split_at(split);
    let ahead = &indices[PREFETCH_DIST..];
    out.write_map_zip(head, ahead, |k, next_k| {
        // SAFETY: [local] `next_k <= max_index(indices) < dict.len()`.
        crate::prefetch::prefetch(unsafe { dict.get_unchecked(next_k as usize) });
        // SAFETY: [local] `k <= max_index(indices) < dict.len()`.
        unsafe { *dict.get_unchecked(k as usize) }
    });
    out.write_map(tail, |k| {
        // SAFETY: [local] `k <= max_index(indices) < dict.len()`.
        unsafe { *dict.get_unchecked(k as usize) }
    });
    Ok(())
}

/// Borrowed dictionary slice whose gather methods validate all key indices
/// locally before performing unchecked table lookups.
#[derive(Clone, Copy)]
pub(crate) struct GatherTable<'a, U: Copy> {
    dict: &'a [U],
}

impl<'a, U: Copy> GatherTable<'a, U> {
    #[inline(always)]
    pub(crate) const fn new(dict: &'a [U]) -> Self {
        Self { dict }
    }

    #[inline(always)]
    pub(super) const fn dict(self) -> &'a [U] {
        self.dict
    }

    /// Validates every 8-key narrow (`W = 1..=8`) group against `dict.len()`
    /// and writes its gathered values directly into `out`.
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked dictionary lookup after local group bounds check"
    )]
    pub(crate) fn gather_narrow_groups<const W: usize>(
        self,
        groups: &NarrowGroups8<'_, W>,
        out: &mut InitCursor<'_, U>,
    ) -> Result<()> {
        struct InBoundsGroup8(u64);
        let mask = (1u64 << W) - 1;
        let dict = self.dict;
        let dict_len = dict.len();
        let n_groups = groups.len();
        if n_groups == 0 {
            return Ok(());
        }
        if dict_len == 0 {
            return Err(out_of_range(max_group8::<W>(groups.load(0)), 0));
        }
        out.try_write_groups8(
            n_groups,
            |g| {
                let x = groups.load(g);
                check_group8::<W>(x, dict_len)?;
                Ok(InBoundsGroup8(x))
            },
            |group, i| {
                let key = ((group.0 >> (i * W)) & mask) as usize;
                // SAFETY: [local] `InBoundsGroup8` is only constructed after verifying
                // all 8 `W`-bit keys in `group.0` are `< dict.len()`.
                unsafe { *dict.get_unchecked(key) }
            },
        )
    }

    /// Validates `validity.valid_count() == indices.len()` and every key in
    /// `indices` locally, then scatters `dict[indices[k]]` and `default` into `out`.
    #[inline(never)]
    #[expect(
        unsafe_code,
        reason = "unchecked dictionary lookup after local max_index check"
    )]
    pub(crate) fn gather_spaced(
        self,
        indices: &[u32],
        validity: &BitSlice<'_>,
        default: U,
        out: &mut InitCursor<'_, U>,
    ) -> Result<()> {
        let validity = checked_dense(validity, indices.len())?;
        if !indices.is_empty() {
            check_max(max_index(indices), self.dict.len())?;
        }
        let dict = self.dict;
        scatter_cursor_with_default(&validity, out, default, |k| {
            let key = indices[k] as usize;
            // SAFETY: [local] `key <= max_index(indices) < dict.len()`.
            unsafe { *dict.get_unchecked(key) }
        });
        Ok(())
    }

    /// Validates `validity` and `indices` locally and scatters 16-byte values
    /// loaded by `load` with a zero default via SSE2 vector stores.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    #[expect(
        unsafe_code,
        reason = "unchecked dictionary lookup after local max_index check"
    )]
    pub(super) fn gather_spaced_m128_zero(
        self,
        indices: &[u32],
        validity: &BitSlice<'_>,
        out: &mut InitCursor<'_, [u8; 16]>,
        load: impl Fn(&U) -> std::arch::x86_64::__m128i,
    ) -> Result<()> {
        let validity = checked_dense(validity, indices.len())?;
        if !indices.is_empty() {
            check_max(max_index(indices), self.dict.len())?;
        }
        let dict = self.dict;
        crate::spread::scatter_u128_zero_cursor(&validity, out, |k| {
            let key = indices[k] as usize;
            // SAFETY: [local] `key <= max_index(indices) < dict.len()`.
            load(unsafe { dict.get_unchecked(key) })
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::lut;
    use super::*;
    use crate::buffers::try_extend_with;

    #[test]
    fn gather_lut_or_scalar_zst_prefetch_is_sound() {
        let dict: [[u8; 0]; 4] = [[]; 4];
        let indices: Vec<u32> = (0..16).map(|i| i % 4).collect();
        let table = GatherTable::new(&dict);
        let prepared = lut::PreparedLut::none();
        let mut out: Vec<[u8; 0]> = Vec::new();
        try_extend_with(&mut out, indices.len(), |cursor| {
            table.gather_lut_or_scalar(&indices, &prepared, true, cursor)
        })
        .unwrap();
        assert_eq!(out.len(), indices.len());
    }

    #[test]
    fn max_index_matches_scalar_across_lengths_and_positions() {
        assert_eq!(max_index(&[]), 0);
        for len in [
            1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 129, 256,
        ] {
            let mut vals: Vec<u32> = (0..len).map(|i| (i as u32).wrapping_mul(17) % 97).collect();
            let want = vals.iter().copied().max().unwrap_or(0);
            assert_eq!(max_index(&vals), want, "len={len}");
            for &pos in &[0, len / 2, len - 1] {
                let prev = vals[pos];
                vals[pos] = u32::MAX - (pos as u32);
                assert_eq!(max_index(&vals), vals[pos], "len={len} pos={pos}");
                vals[pos] = prev;
            }
        }
    }
}
