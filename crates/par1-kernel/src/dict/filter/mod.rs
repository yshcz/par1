//! Dictionary-key predicate matching for `RLE_DICTIONARY` data pages.
//!
//! Rather than gathering values only to discard rejected rows, the reader
//! matches a single-column predicate once against the dictionary page to obtain
//! a compact key-match representation ([`DictKeyPred`]), then matches each data
//! page's key stream straight into packed 64-bit bitmap words:
//!
//! - Small dictionaries (`<= 64` entries): the entire match set fits in one
//!   `u64` bitmask; [`match_keys_bitset64`] and [`match_keys_bitset64_words`]
//!   test keys directly in AVX2 / NEON registers without memory lookups.
//! - Fused bit-packed key matching: [`match_bitpacked_keys`] unpacks
//!   bit-packed `RLE_DICTIONARY` groups, validates key bounds (`key < dict_len`),
//!   and matches [`DictKeyPred`] (single key, 64-entry bitset, or general
//!   bitmap) in one pass directly into output bitmap words.

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::{BitChunks, BitWordWriter, WordMask, low_bits, read_bits64_at, read_u64_le};
use par1_ir::bitmap::BitBuilder;

use crate::bitpack::{BitPackedSlice, Whole32, packed_len, with_bit_width};
use crate::rle::{BoundHybrid, NarrowRun};

mod simd;

/// Evaluates whether each dictionary key in `keys` (`keys.len() <= 64`, every
/// key `< 64`) has its bit set in `mask`, returning a packed little-endian
/// 64-bit bitmap with bit `i` set iff `(mask >> keys[i]) & 1 != 0`.
///
/// Bits at positions `>= keys.len()` are zero. Callers must validate that
/// every key is `< 64`; output bits for keys `>= 64` are unspecified (and
/// checked by `debug_assert!` in debug builds).
///
/// # Panics
///
/// Panics if `keys.len() > 64`.
#[inline]
pub fn match_keys_bitset64(keys: &[u32], mask: u64) -> u64 {
    assert!(
        keys.len() <= 64,
        "match_keys_bitset64 accepts at most 64 keys, got {}",
        keys.len()
    );
    debug_assert!(keys.iter().all(|&k| k < 64));
    if let Some((bits, done)) = simd::match_keys_bitset64_prefix(keys, mask) {
        return if done < keys.len() {
            bits | (match_keys_bitset64_scalar(&keys[done..], mask) << done)
        } else {
            bits
        };
    }
    match_keys_bitset64_scalar(keys, mask)
}

/// Evaluates `keys` (every key `< 64`) in 64-key blocks against `mask`,
/// writing `keys.len().div_ceil(64)` packed little-endian 64-bit result words
/// into `out`.
///
/// Checks CPU feature availability once per call instead of per block.
/// Callers must validate that every key is `< 64`; output bits for keys
/// `>= 64` are unspecified (and checked by `debug_assert!` in debug builds).
///
/// # Panics
///
/// Panics if `out.len() < keys.len().div_ceil(64)`.
pub fn match_keys_bitset64_words(keys: &[u32], mask: u64, out: &mut [u64]) {
    let need = keys.len().div_ceil(64);
    assert!(
        out.len() >= need,
        "output word slice of {} words is shorter than required {need}",
        out.len()
    );
    debug_assert!(keys.iter().all(|&k| k < 64));
    if keys.is_empty() {
        return;
    }

    if let Some(done) = simd::match_keys_bitset64_words_prefix(keys, mask, &mut out[..need]) {
        if done < keys.len() {
            let word_idx = done / 64;
            let bit_off = done % 64;
            let tail_bits = match_keys_bitset64_scalar(&keys[done..], mask);
            if bit_off == 0 {
                out[word_idx] = tail_bits;
            } else {
                out[word_idx] |= tail_bits << bit_off;
            }
        }
        return;
    }
    for (dst, chunk) in out[..need].iter_mut().zip(keys.chunks(64)) {
        *dst = match_keys_bitset64_scalar(chunk, mask);
    }
}

/// Portable scalar fallback for up to 64 keys (`< 64`).
#[inline]
fn match_keys_bitset64_scalar(keys: &[u32], mask: u64) -> u64 {
    debug_assert!(keys.len() <= 64);
    debug_assert!(keys.iter().all(|&k| k < 64));
    let mut out = 0u64;
    for (i, &k) in keys.iter().enumerate() {
        debug_assert!(k < 64);
        out |= ((mask >> (k & 63)) & 1) << i;
    }
    out
}

/// Dictionary-key predicate evaluated directly over a bit-packed key stream.
#[derive(Debug, Clone, Copy)]
pub enum DictKeyPred<'a> {
    /// Zero dictionary entries match: validates bounds and outputs all-zero words.
    None,
    /// Exactly one dictionary entry (`needle < dict_len`) matches.
    Single(u32),
    /// Dictionary of length `<= 16` with 16-bit match mask.
    Small16(u16),
    /// Dictionary of length `<= 64` with 64-bit match mask.
    Small64(u64),
    /// General dictionary (`dict_len > 64`) with little-endian `u64` bitset words.
    Wide(&'a [u64]),
}

impl DictKeyPred<'_> {
    /// Returns whether a pre-validated dictionary `key` satisfies this
    /// predicate.
    ///
    /// Callers must ensure `key` lies within the variant's domain (`< 16` for
    /// [`Self::Small16`], `< 64` for [`Self::Small64`], and `< words.len() * 64`
    /// for [`Self::Wide`]).
    #[inline(always)]
    #[must_use]
    pub fn matches(self, key: u32) -> bool {
        match self {
            Self::None => false,
            Self::Single(needle) => key == needle,
            Self::Small16(mask) => ((mask >> (key & 15)) & 1) != 0,
            Self::Small64(mask) => ((mask >> (key & 63)) & 1) != 0,
            Self::Wide(words) => {
                let i = key as usize;
                ((words[i / 64] >> (i % 64)) & 1) != 0
            }
        }
    }

    /// Evaluates pre-validated dictionary `keys` against `self`, writing
    /// `keys.len().div_ceil(64)` packed little-endian match words into `out`
    /// (clearing trailing bits at positions `>= keys.len()`) and returning the
    /// number of words written.
    ///
    /// Callers must ensure every key lies within the variant's domain (`< 16`
    /// for [`Self::Small16`], `< 64` for [`Self::Small64`], and
    /// `< words.len() * 64` for [`Self::Wide`]).
    ///
    /// # Panics
    ///
    /// Panics if `out.len() < keys.len().div_ceil(64)`.
    pub fn match_slice(self, keys: &[u32], out: &mut [u64]) -> usize {
        let n_words = keys.len().div_ceil(64);
        assert!(
            out.len() >= n_words,
            "output word slice of {} words is shorter than required {n_words}",
            out.len()
        );
        if keys.is_empty() {
            return 0;
        }
        let dst = &mut out[..n_words];
        match self {
            Self::None => dst.fill(0),
            Self::Single(needle) => {
                crate::compare::MatchPrimitive::match_words_into(
                    keys,
                    crate::compare::PrimPred::Eq(needle),
                    dst,
                );
            }
            Self::Small16(mask) => {
                debug_assert!(keys.iter().all(|&k| k < 16));
                match_keys_bitset64_words(keys, u64::from(mask), dst);
            }
            Self::Small64(mask) => match_keys_bitset64_words(keys, mask, dst),
            Self::Wide(words) => {
                let (blocks, tail) = keys.as_chunks::<64>();
                for (slot, block) in dst.iter_mut().zip(blocks) {
                    let mut flags = [0u8; 64];
                    for (flag, &k) in flags.iter_mut().zip(block) {
                        let i = k as usize;
                        *flag = ((words[i / 64] >> (i % 64)) & 1) as u8;
                    }
                    *slot = crate::bitops::pack_flags64(&flags);
                }
                if !tail.is_empty() {
                    let mut flags = [0u8; 64];
                    for (flag, &k) in flags.iter_mut().zip(tail) {
                        let i = k as usize;
                        *flag = ((words[i / 64] >> (i % 64)) & 1) as u8;
                    }
                    dst[blocks.len()] = crate::bitops::pack_flags64(&flags);
                }
            }
        }
        n_words
    }
}

#[cold]
#[inline(never)]
fn key_oob(key: u32, dict_len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "dictionary index {key} out of bounds for dictionary of length {dict_len}"
    ))
}

#[cold]
#[inline(never)]
fn short_bitpack(bit_width: u8, need: usize, have: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
        "bit-packed dictionary run of width {bit_width} needs {need} bytes, got {have}"
    ))
}

/// Compacts the 32 even-indexed bits (`0, 2, ..., 62`) of `x` (with all odd
/// bits guaranteed zero) into the low 32 bits in ascending order.
#[inline(always)]
fn compact_even_bits(mut x: u64) -> u64 {
    debug_assert_eq!(x & 0xAAAA_AAAA_AAAA_AAAA, 0);
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF
}

/// Materializes the low `dict_len.min(max_keys)` (`<= 16`) match bits of `pred`
/// into a single `u16` lookup mask.
#[inline(always)]
fn pred_mask16(pred: DictKeyPred<'_>, dict_len: usize, max_keys: usize) -> u16 {
    debug_assert!(max_keys <= 16);
    let limit = dict_len.min(max_keys);
    let mask = low_bits(limit as u32);
    match pred {
        DictKeyPred::None => 0,
        DictKeyPred::Single(needle) => {
            if (needle as usize) < limit {
                1u16 << needle
            } else {
                0
            }
        }
        DictKeyPred::Small16(m) => m & (mask as u16),
        DictKeyPred::Small64(m) => (m & mask) as u16,
        DictKeyPred::Wide(words) => (words.first().copied().unwrap_or(0) & mask) as u16,
    }
}

/// Evaluates `count` (`1..=64`) 1-bit keys using one word read and bitwise ops.
#[inline(always)]
fn match_w1_range(
    stream: &[u8],
    start_idx: usize,
    count: usize,
    dict_len: usize,
    need_bounds: bool,
    pred: DictKeyPred<'_>,
) -> Result<u64> {
    debug_assert!((1..=64).contains(&count));
    let bits = read_bits64_at(stream, start_idx, count);
    if need_bounds && bits != 0 {
        return Err(key_oob(1, dict_len));
    }
    let valid = low_bits(count as u32);
    match pred_mask16(pred, dict_len, 2) {
        0 => Ok(0),
        1 => Ok((!bits) & valid),
        2 => Ok(bits),
        _ => Ok(valid),
    }
}

/// Evaluates `count` (`1..=32`) 2-bit keys in parallel via SWAR bit-plane ops.
#[inline(always)]
fn match_w2_chunk32(
    stream: &[u8],
    start_idx: usize,
    count: usize,
    dict_len: usize,
    need_bounds: bool,
    m: u16,
) -> Result<u64> {
    const EVEN: u64 = 0x5555_5555_5555_5555;
    debug_assert!((1..=32).contains(&count));
    let x = read_bits64_at(stream, start_idx * 2, count * 2);
    let valid = if count == 32 {
        EVEN
    } else {
        EVEN & low_bits((2 * count) as u32)
    };
    let lo = x & valid;
    let hi = (x >> 1) & valid;
    if need_bounds {
        let oob = match dict_len {
            1 => lo | hi,
            2 => hi,
            3 => lo & hi,
            _ => 0,
        };
        if oob != 0 {
            let pos = (oob.trailing_zeros() / 2) as usize;
            return Err(key_oob(((x >> (2 * pos)) & 3) as u32, dict_len));
        }
    }
    if m == 0 {
        return Ok(0);
    }
    if m == 0x0F {
        return Ok(low_bits(count as u32));
    }
    let mut hits = 0u64;
    if (m & 1) != 0 {
        hits |= !hi & !lo;
    }
    if (m & 2) != 0 {
        hits |= !hi & lo;
    }
    if (m & 4) != 0 {
        hits |= hi & !lo;
    }
    if (m & 8) != 0 {
        hits |= hi & lo;
    }
    Ok(compact_even_bits(hits & valid))
}

/// Evaluates `count` (`1..=64`) 2-bit keys via up to two SWAR 32-key passes.
#[inline(always)]
fn match_w2_range(
    stream: &[u8],
    start_idx: usize,
    count: usize,
    dict_len: usize,
    need_bounds: bool,
    pred: DictKeyPred<'_>,
) -> Result<u64> {
    debug_assert!((1..=64).contains(&count));
    let m = pred_mask16(pred, dict_len, 4);
    if count <= 32 {
        return match_w2_chunk32(stream, start_idx, count, dict_len, need_bounds, m);
    }
    let lo = match_w2_chunk32(stream, start_idx, 32, dict_len, need_bounds, m)?;
    let hi = match_w2_chunk32(stream, start_idx + 32, count - 32, dict_len, need_bounds, m)?;
    Ok(lo | (hi << 32))
}

/// Evaluates `count` (`1..=64`) 3- or 4-bit keys in register-resident 16-key
/// chunks with hoisted match mask and deferred bounds validation.
#[inline(always)]
fn match_w3_or_w4_range<const W: usize>(
    stream: &[u8],
    start_idx: usize,
    count: usize,
    dict_len: usize,
    need_bounds: bool,
    pred: DictKeyPred<'_>,
) -> Result<u64> {
    debug_assert!(W == 3 || W == 4);
    debug_assert!((1..=64).contains(&count));
    let m = pred_mask16(pred, dict_len, 1 << W);
    let mask_w = (1u64 << W) - 1;
    let mut out = 0u64;
    let mut done = 0usize;
    let mut max_k = 0u64;
    while done < count {
        let take = (count - done).min(16);
        let mut x = read_bits64_at(stream, (start_idx + done) * W, take * W);
        let mut chunk_bits = 0u64;
        if need_bounds {
            for i in 0..take {
                let k = x & mask_w;
                x >>= W;
                max_k = max_k.max(k);
                chunk_bits |= u64::from((m >> k) & 1) << i;
            }
        } else {
            for i in 0..take {
                let k = x & mask_w;
                x >>= W;
                chunk_bits |= u64::from((m >> k) & 1) << i;
            }
        }
        out |= chunk_bits << done;
        done += take;
    }
    if need_bounds && max_k as usize >= dict_len {
        return Err(key_oob(max_k as u32, dict_len));
    }
    Ok(out)
}

/// Evaluates `count` (`1..=64`) runtime `w`-bit keys starting at value index
/// `start_idx` in `stream`, validating bounds when `need_bounds` is true and
/// returning their match bits packed into the low `count` bits.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper matching the bit-packed range evaluation arguments"
)]
fn match_range_dyn(
    w: usize,
    stream: &[u8],
    start_idx: usize,
    count: usize,
    dict_len: usize,
    need_bounds: bool,
    pred: DictKeyPred<'_>,
    max_key: &mut u32,
) -> Result<u64> {
    debug_assert!((1..=64).contains(&count));
    match w {
        1 => return match_w1_range(stream, start_idx, count, dict_len, need_bounds, pred),
        2 => return match_w2_range(stream, start_idx, count, dict_len, need_bounds, pred),
        3 => {
            return match_w3_or_w4_range::<3>(
                stream,
                start_idx,
                count,
                dict_len,
                need_bounds,
                pred,
            );
        }
        4 => {
            return match_w3_or_w4_range::<4>(
                stream,
                start_idx,
                count,
                dict_len,
                need_bounds,
                pred,
            );
        }
        _ => {}
    }
    let mask_w = low_bits(w as u32);
    let mut local_max = 0u32;
    let mut bits = 0u64;
    let mut bit = start_idx * w;
    match pred {
        DictKeyPred::None => {
            if need_bounds {
                for _ in 0..count {
                    let k = ((read_u64_le(stream, bit >> 3) >> (bit & 7)) & mask_w) as u32;
                    local_max = local_max.max(k);
                    bit += w;
                }
            }
        }
        DictKeyPred::Single(needle) => {
            for i in 0..count {
                let k = ((read_u64_le(stream, bit >> 3) >> (bit & 7)) & mask_w) as u32;
                if need_bounds {
                    local_max = local_max.max(k);
                }
                bits |= u64::from(k == needle) << i;
                bit += w;
            }
        }
        DictKeyPred::Small16(m) => {
            for i in 0..count {
                let k = ((read_u64_le(stream, bit >> 3) >> (bit & 7)) & mask_w) as u32;
                if need_bounds {
                    local_max = local_max.max(k);
                }
                bits |= u64::from((m >> (k & 15)) & 1) << i;
                bit += w;
            }
        }
        DictKeyPred::Small64(m) => {
            for i in 0..count {
                let k = ((read_u64_le(stream, bit >> 3) >> (bit & 7)) & mask_w) as u32;
                if need_bounds {
                    local_max = local_max.max(k);
                }
                bits |= ((m >> (k & 63)) & 1) << i;
                bit += w;
            }
        }
        DictKeyPred::Wide(words) => {
            for i in 0..count {
                let k = ((read_u64_le(stream, bit >> 3) >> (bit & 7)) & mask_w) as u32;
                if need_bounds && k as usize >= dict_len {
                    return Err(key_oob(k, dict_len));
                }
                let ki = k as usize;
                bits |= ((words[ki / 64] >> (ki % 64)) & 1) << i;
                bit += w;
            }
            return Ok(bits);
        }
    }
    if need_bounds {
        if local_max as usize >= dict_len {
            return Err(key_oob(local_max, dict_len));
        }
        *max_key = (*max_key).max(local_max);
    }
    Ok(bits)
}

/// Evaluates `keys` (length a multiple of 32) against `pred`, updating
/// `max_key` when `need_bounds` is true and emitting 32 match bits per block
/// into `writer`. Hoists predicate setup / SIMD LUTs outside the block loop.
#[inline(never)]
fn match_unpacked_blocks32(
    keys: &[u32],
    dict_len: usize,
    need_bounds: bool,
    pred: DictKeyPred<'_>,
    max_key: &mut u32,
    writer: &mut BitWordWriter<&mut [u64]>,
) -> Result<()> {
    debug_assert_eq!(keys.len() % 32, 0);
    if need_bounds {
        let mut m = [0u32; 8];
        for c in keys.as_chunks::<8>().0 {
            for (acc, &v) in m.iter_mut().zip(c) {
                *acc = (*acc).max(v);
            }
        }
        let bmax = m.into_iter().fold(0u32, u32::max);
        *max_key = (*max_key).max(bmax);
        if matches!(pred, DictKeyPred::Wide(_)) && bmax as usize >= dict_len {
            return Err(key_oob(bmax, dict_len));
        }
    }

    let (blocks, _) = keys.as_chunks::<32>();
    match pred {
        DictKeyPred::None => {
            for _ in blocks {
                writer.push_bits(0, 32);
            }
        }
        DictKeyPred::Single(needle) => {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            {
                simd::match_blocks32_single_neon(blocks, needle, writer);
                return Ok(());
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
            for block in blocks {
                let mut bits = 0u32;
                for (i, &k) in block.iter().enumerate() {
                    bits |= u32::from(k == needle) << i;
                }
                writer.push_bits(u64::from(bits), 32);
            }
        }
        DictKeyPred::Small16(mask16) => {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            {
                simd::match_blocks32_small16_neon(blocks, mask16, writer);
                return Ok(());
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
            for block in blocks {
                let mut bits = 0u32;
                for (i, &k) in block.iter().enumerate() {
                    bits |= u32::from(((mask16 >> (k & 15)) & 1) != 0) << i;
                }
                writer.push_bits(u64::from(bits), 32);
            }
        }
        DictKeyPred::Small64(mask64) => {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
            {
                simd::match_blocks32_small64_neon(blocks, mask64, writer);
                return Ok(());
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", not(miri))))]
            for block in blocks {
                let mut bits = 0u32;
                for (i, &k) in block.iter().enumerate() {
                    bits |= u32::from(((mask64 >> (k & 63)) & 1) != 0) << i;
                }
                writer.push_bits(u64::from(bits), 32);
            }
        }
        DictKeyPred::Wide(words) => {
            for block in blocks {
                let mut bits = 0u32;
                for (i, &k) in block.iter().enumerate() {
                    let ki = k as usize;
                    bits |= (((words[ki / 64] >> (ki % 64)) & 1) as u32) << i;
                }
                writer.push_bits(u64::from(bits), 32);
            }
        }
    }
    Ok(())
}

/// Evaluates `len` bit-packed dictionary keys of `bit_width` (`1..=32`) bits
/// using runtime-width fused AVX2 on `x86_64` and L1-batched unpacking plus
/// NEON/portable matching elsewhere.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper mirroring match_bitpacked_keys plus precomputed need_bounds"
)]
fn match_bitpacked(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    len: usize,
    dict_len: usize,
    need_bounds: bool,
    pred: DictKeyPred<'_>,
    out: &mut [u64],
) -> Result<()> {
    let w = usize::from(bit_width);
    let data = slice.data();
    let stream = slice.stream();
    if bit_width == 1 {
        let chunks = BitChunks::new(stream, offset, len);
        let mask = pred_mask16(pred, dict_len, 2);
        for (slot, (bits, width)) in out.iter_mut().zip(chunks.iter_sized()) {
            if need_bounds && bits != 0 {
                return Err(key_oob(1, dict_len));
            }
            let valid = low_bits(width as u32);
            *slot = match mask {
                0 => 0,
                1 => (!bits) & valid,
                2 => bits,
                _ => valid,
            };
        }
        return Ok(());
    }
    if bit_width == 2 {
        let m = pred_mask16(pred, dict_len, 4);
        let mut pos = 0usize;
        for slot in out.iter_mut() {
            let take = (len - pos).min(64);
            if take == 0 {
                break;
            }
            *slot = if take <= 32 {
                match_w2_chunk32(stream, offset + pos, take, dict_len, need_bounds, m)?
            } else {
                let lo = match_w2_chunk32(stream, offset + pos, 32, dict_len, need_bounds, m)?;
                let hi = match_w2_chunk32(
                    stream,
                    offset + pos + 32,
                    take - 32,
                    dict_len,
                    need_bounds,
                    m,
                )?;
                lo | (hi << 32)
            };
            pos += take;
        }
        return Ok(());
    }
    let split = Whole32::new_dyn(w, data, offset, len);
    let mut writer = BitWordWriter::new(out);
    let mut max_key = 0u32;

    if split.head() > 0 {
        let bits = match_range_dyn(
            w,
            stream,
            offset,
            split.head(),
            dict_len,
            need_bounds,
            pred,
            &mut max_key,
        )?;
        writer.push_bits(bits, split.head() as u32);
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    let groups_done = {
        let first_byte = (offset + split.head()) / 8 * w;
        let fused_pred = match pred {
            DictKeyPred::None => simd::FusedPred::None,
            DictKeyPred::Single(needle) => simd::FusedPred::Single(needle),
            DictKeyPred::Small16(mask16) => simd::FusedPred::Small16(mask16),
            DictKeyPred::Small64(mask64) => simd::FusedPred::Small64(mask64),
            DictKeyPred::Wide(words) => simd::FusedPred::Wide(words),
        };
        let (done, amax) = simd::try_match_groups32_fused(
            w,
            slice,
            first_byte,
            split.groups(),
            dict_len,
            need_bounds,
            fused_pred,
            &mut writer,
        )
        .map_err(|k| key_oob(k, dict_len))?;
        max_key = max_key.max(amax);
        done
    };
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    let groups_done = 0usize;

    if groups_done < split.groups() {
        let stride = 4 * w;
        simd::for_each_unpacked_batch32(
            bit_width,
            &split.src()[groups_done * stride..],
            split.groups() - groups_done,
            |keys| {
                match_unpacked_blocks32(
                    keys,
                    dict_len,
                    need_bounds,
                    pred,
                    &mut max_key,
                    &mut writer,
                )
            },
        )?;
    }

    let tail_start = split.tail_offset();
    let mut tail_rem = offset + len - tail_start;
    let mut cur = tail_start;
    while tail_rem > 0 {
        let take = tail_rem.min(64);
        let bits = match_range_dyn(
            w,
            stream,
            cur,
            take,
            dict_len,
            need_bounds,
            pred,
            &mut max_key,
        )?;
        writer.push_bits(bits, take as u32);
        cur += take;
        tail_rem -= take;
    }

    writer.finish();
    if need_bounds && max_key as usize >= dict_len {
        return Err(key_oob(max_key, dict_len));
    }
    Ok(())
}

fn validate_bitpacked_range(
    bit_width: u8,
    slice_len: usize,
    offset: usize,
    len: usize,
) -> Result<()> {
    if bit_width > 32 {
        return Err(ParquetError::general_fmt(format_args!(
            "dictionary bit width {bit_width} exceeds 32"
        )));
    }
    let end_idx = offset
        .checked_add(len)
        .ok_or_else(|| ParquetError::eof("bit-packed dictionary run index overflow"))?;
    let need_bytes = packed_len(end_idx, bit_width)
        .ok_or_else(|| ParquetError::eof("bit-packed dictionary run byte overflow"))?;
    if need_bytes > slice_len {
        return Err(short_bitpack(bit_width, need_bytes, slice_len));
    }
    Ok(())
}

/// Evaluates only the set positions of `sel_word` starting at `base_idx`,
/// bounds-checking selected keys against `dict_len`.
#[inline]
fn match_sparse_selected_word(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    base_idx: usize,
    sel_word: u64,
    dict_len: usize,
    pred: DictKeyPred<'_>,
) -> Result<u64> {
    if sel_word == 0 {
        return Ok(0);
    }
    if bit_width == 0 {
        if dict_len == 0 {
            return Err(key_oob(0, 0));
        }
        return Ok(if pred.matches(0) { sel_word } else { 0 });
    }
    let mut hit_w = 0u64;
    slice.for_each_selected(bit_width, base_idx, sel_word, |i, k| {
        if k as usize >= dict_len {
            return Err(key_oob(k, dict_len));
        }
        if pred.matches(k) {
            hit_w |= 1u64 << i;
        }
        Ok(())
    })?;
    Ok(hit_w)
}

/// Matches the selected subset of `len` bit-packed dictionary keys of
/// `bit_width` bits starting at value index `offset` in `slice`, governed by
/// `sel`, appending `len` match bits (cleared on unselected positions) to
/// `out`.
///
/// Only selected keys are bounds-checked against `dict_len`. Zero words in
/// `sel` are skipped without reading keys, sparse words (`popcount <= 4`) use
/// [`BitPackedSlice::for_each_selected`], and up to four consecutive dense
/// words coalesce into [`match_bitpacked_keys`] with a sparse fallback when an
/// unselected key is out of bounds.
///
/// # Errors
///
/// Returns an error if `bit_width > 32`, `offset + len` overflows or exceeds
/// `slice.len()`, or any selected key is `>= dict_len`.
///
/// # Panics
///
/// Panics if `sel.len() != len`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors match_bitpacked_keys with an additional selection mask"
)]
pub fn match_bitpacked_keys_selected(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    len: usize,
    sel: WordMask<'_>,
    dict_len: usize,
    pred: DictKeyPred<'_>,
    out: &mut BitBuilder,
) -> Result<()> {
    const SPARSE_THRESH: u32 = 4;
    assert_eq!(sel.len(), len, "selection mask length mismatch");
    if len == 0 {
        return Ok(());
    }
    validate_bitpacked_range(bit_width, slice.len(), offset, len)?;

    let need_bounds = (1u64 << bit_width) > (dict_len as u64);
    if matches!(pred, DictKeyPred::None) && !need_bounds {
        out.append_n(len, false);
        return Ok(());
    }
    if bit_width == 1 && !need_bounds {
        match pred_mask16(pred, dict_len, 2) {
            0 => out.append_n(len, false),
            3 => {
                let mut pos = 0usize;
                while pos < len {
                    let (sw, width) = sel.word_at_bounded(pos, len - pos);
                    out.append_word(sw, width);
                    pos += width;
                }
            }
            2 => {
                let mut pos = 0usize;
                for (kw, width) in BitChunks::new(slice.data(), offset, len).iter_sized() {
                    let (sw, _) = sel.word_at_bounded(pos, width);
                    out.append_word(kw & sw, width);
                    pos += width;
                }
            }
            _ => {
                let mut pos = 0usize;
                for (kw, width) in BitChunks::new(slice.data(), offset, len).iter_sized() {
                    let (sw, _) = sel.word_at_bounded(pos, width);
                    out.append_word((!kw) & sw, width);
                    pos += width;
                }
            }
        }
        return Ok(());
    }

    let mut pos = 0usize;
    let mut words = [0u64; 4];
    while pos < len {
        let (w, width) = sel.word_at_bounded(pos, len - pos);
        if w == 0 {
            out.append_n(width, false);
            pos += width;
            continue;
        }
        let pop = w.count_ones();
        if pop <= SPARSE_THRESH {
            let hit_w =
                match_sparse_selected_word(bit_width, slice, offset + pos, w, dict_len, pred)?;
            out.append_word(hit_w, width);
            pos += width;
            continue;
        }
        let mut dense_words = [(0u64, 0usize); 4];
        dense_words[0] = (w, width);
        let mut n_dense = 1usize;
        let mut chunk_rows = width;
        let mut chunk_sel = pop as usize;
        while n_dense < dense_words.len() && pos + chunk_rows < len {
            let (nw, nwidth) = sel.word_at_bounded(pos + chunk_rows, len - (pos + chunk_rows));
            let npop = nw.count_ones();
            if npop <= SPARSE_THRESH {
                break;
            }
            dense_words[n_dense] = (nw, nwidth);
            n_dense += 1;
            chunk_rows += nwidth;
            chunk_sel += npop as usize;
        }
        let n_words = chunk_rows.div_ceil(64);
        match match_bitpacked_keys(
            bit_width,
            slice,
            offset + pos,
            chunk_rows,
            dict_len,
            pred,
            &mut words[..n_words],
        ) {
            Ok(()) => {
                for (wi, &(dw, dwidth)) in dense_words[..n_dense].iter().enumerate() {
                    out.append_word(words[wi] & dw, dwidth);
                }
            }
            Err(e) if chunk_sel == chunk_rows => return Err(e),
            Err(_) => {
                let mut sub_off = 0usize;
                for &(dw, dwidth) in &dense_words[..n_dense] {
                    let hit_w = match_sparse_selected_word(
                        bit_width,
                        slice,
                        offset + pos + sub_off,
                        dw,
                        dict_len,
                        pred,
                    )?;
                    out.append_word(hit_w, dwidth);
                    sub_off += dwidth;
                }
            }
        }
        pos += chunk_rows;
    }
    Ok(())
}

const RUN_MATCH_CHUNK: usize = 4096;

/// Register-buffered 64-bit accumulator feeding [`BitBuilder`] in full words
/// across short RLE and bit-packed dictionary runs.
struct BitAcc {
    bits: u64,
    len: usize,
    hits: usize,
}

impl BitAcc {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            bits: 0,
            len: 0,
            hits: 0,
        }
    }

    #[inline(always)]
    fn push_bits<const COUNT_HITS: bool>(&mut self, w: u64, n: usize, out: &mut BitBuilder) {
        debug_assert!((1..=64).contains(&n));
        let w = w & low_bits(n as u32);
        if COUNT_HITS {
            self.hits += w.count_ones() as usize;
        }
        let room = 64 - self.len;
        if n < room {
            self.bits |= w << self.len;
            self.len += n;
        } else {
            out.append_word(self.bits | (w << self.len), 64);
            if n == room {
                self.bits = 0;
                self.len = 0;
            } else {
                self.bits = w >> room;
                self.len = n - room;
            }
        }
    }

    #[inline(always)]
    fn push_repeat<const COUNT_HITS: bool>(&mut self, n: usize, val: bool, out: &mut BitBuilder) {
        if n == 0 {
            return;
        }
        if COUNT_HITS && val {
            self.hits += n;
        }
        if n <= 64 {
            let w = if val { low_bits(n as u32) } else { 0 };
            self.push_bits::<false>(w, n, out);
            return;
        }
        self.flush(out);
        out.append_n(n, val);
    }

    #[inline(always)]
    fn flush(&mut self, out: &mut BitBuilder) {
        if self.len > 0 {
            out.append_word(self.bits, self.len);
            self.bits = 0;
            self.len = 0;
        }
    }
}

#[inline(always)]
fn match_narrow_word<const W: usize>(
    stream: &[u8],
    offset: usize,
    len: usize,
    dict_len: usize,
    need_bounds: bool,
    pred: DictKeyPred<'_>,
) -> Result<u64> {
    debug_assert!((1..=64).contains(&len));
    match W {
        1 => match_w1_range(stream, offset, len, dict_len, need_bounds, pred),
        2 => {
            let m = pred_mask16(pred, dict_len, 4);
            if len <= 32 {
                match_w2_chunk32(stream, offset, len, dict_len, need_bounds, m)
            } else {
                let lo = match_w2_chunk32(stream, offset, 32, dict_len, need_bounds, m)?;
                let hi = match_w2_chunk32(stream, offset + 32, len - 32, dict_len, need_bounds, m)?;
                Ok(lo | (hi << 32))
            }
        }
        3 => match_w3_or_w4_range::<3>(stream, offset, len, dict_len, need_bounds, pred),
        4 => match_w3_or_w4_range::<4>(stream, offset, len, dict_len, need_bounds, pred),
        _ => unreachable!(),
    }
}

#[inline]
fn word_mask_any_in(sel: WordMask<'_>, start: usize, len: usize) -> bool {
    let mut done = 0usize;
    while done < len {
        let (w, width) = sel.word_at_bounded(start + done, len - done);
        if w != 0 {
            return true;
        }
        done += width;
    }
    false
}

#[inline(never)]
fn match_dict_runs_all_width<const W: usize, const COUNT_HITS: bool>(
    indices: &mut BoundHybrid<'_>,
    count: usize,
    dict_len: usize,
    pred: DictKeyPred<'_>,
    out: &mut BitBuilder,
) -> Result<Option<usize>> {
    let need_bounds = (1usize << W) > dict_len;
    let w1_mask = if W == 1 {
        pred_mask16(pred, dict_len, 2)
    } else {
        0
    };
    let mut words = [0u64; RUN_MATCH_CHUNK / 64];
    let mut acc = BitAcc::new();
    let complete = indices.for_each_narrow_run::<W>(count, |run| {
        let (data, offset, len) = match run {
            NarrowRun::Rle { value, len } => {
                if need_bounds && value as usize >= dict_len {
                    return Err(key_oob(value, dict_len));
                }
                acc.push_repeat::<COUNT_HITS>(len, pred.matches(value), out);
                return Ok(());
            }
            NarrowRun::PackedAligned { data, len } => (data, 0usize, len),
            NarrowRun::Packed { data, offset, len } => (data, offset, len),
        };
        if len == 0 {
            return Ok(());
        }
        if dict_len == 0 {
            return Err(key_oob(0, 0));
        }
        if W == 1 {
            if !need_bounds && (w1_mask == 0 || w1_mask == 3) {
                acc.push_repeat::<COUNT_HITS>(len, w1_mask == 3, out);
                return Ok(());
            }
            for (bits, width) in BitChunks::new(data.stream(), offset, len).iter_sized() {
                if need_bounds && bits != 0 {
                    return Err(key_oob(1, dict_len));
                }
                let mapped = match w1_mask {
                    0 => 0,
                    1 => (!bits) & low_bits(width as u32),
                    2 => bits,
                    _ => low_bits(width as u32),
                };
                acc.push_bits::<COUNT_HITS>(mapped, width, out);
            }
            return Ok(());
        }
        if matches!(W, 2..=4) && len <= 64 {
            let bits =
                match_narrow_word::<W>(data.stream(), offset, len, dict_len, need_bounds, pred)?;
            acc.push_bits::<COUNT_HITS>(bits, len, out);
            return Ok(());
        }
        let mut pos = 0usize;
        while pos < len {
            let chunk = (len - pos).min(RUN_MATCH_CHUNK);
            let n_words = chunk.div_ceil(64);
            match_bitpacked(
                W as u8,
                data,
                offset + pos,
                chunk,
                dict_len,
                need_bounds,
                pred,
                &mut words[..n_words],
            )?;
            if matches!(pred, DictKeyPred::None) {
                acc.push_repeat::<false>(chunk, false, out);
            } else if chunk <= 64 {
                acc.push_bits::<COUNT_HITS>(words[0], chunk, out);
            } else {
                let rem = chunk % 64;
                if rem != 0 {
                    words[n_words - 1] &= low_bits(rem as u32);
                }
                if COUNT_HITS {
                    for &w in &words[..n_words] {
                        acc.hits += w.count_ones() as usize;
                    }
                }
                acc.flush(out);
                out.append_words(&words[..n_words], chunk);
            }
            pos += chunk;
        }
        Ok(())
    })?;
    if !complete {
        return Ok(None);
    }
    acc.flush(out);
    Ok(Some(acc.hits))
}

#[inline(never)]
fn match_dict_runs_selected_width<const W: usize>(
    indices: &mut BoundHybrid<'_>,
    sel: WordMask<'_>,
    dict_len: usize,
    pred: DictKeyPred<'_>,
    out: &mut BitBuilder,
) -> Result<bool> {
    let count = sel.len();
    let need_bounds = (1usize << W) > dict_len;
    let mut acc = BitAcc::new();
    let mut cur_row = 0usize;
    let complete = indices.for_each_narrow_run::<W>(count, |run| {
        let (data, offset, len) = match run {
            NarrowRun::Rle { value, len } => {
                if len <= 64 {
                    let (sw, _) = sel.word_at_bounded(cur_row, len);
                    if sw == 0 {
                        acc.push_repeat::<false>(len, false, out);
                    } else {
                        if need_bounds && value as usize >= dict_len {
                            return Err(key_oob(value, dict_len));
                        }
                        let bits = if pred.matches(value) { sw } else { 0 };
                        acc.push_bits::<false>(bits, len, out);
                    }
                } else if !word_mask_any_in(sel, cur_row, len) {
                    acc.push_repeat::<false>(len, false, out);
                } else {
                    if need_bounds && value as usize >= dict_len {
                        return Err(key_oob(value, dict_len));
                    }
                    if pred.matches(value) {
                        let mut done = 0usize;
                        while done < len {
                            let (sw, width) = sel.word_at_bounded(cur_row + done, len - done);
                            acc.push_bits::<false>(sw, width, out);
                            done += width;
                        }
                    } else {
                        acc.push_repeat::<false>(len, false, out);
                    }
                }
                cur_row += len;
                return Ok(());
            }
            NarrowRun::PackedAligned { data, len } => (data, 0usize, len),
            NarrowRun::Packed { data, offset, len } => (data, offset, len),
        };
        if len == 0 {
            return Ok(());
        }
        if len <= 64 {
            let (sw, _) = sel.word_at_bounded(cur_row, len);
            if sw == 0 {
                acc.push_repeat::<false>(len, false, out);
                cur_row += len;
                return Ok(());
            }
            if dict_len == 0 {
                return Err(key_oob(0, 0));
            }
            if matches!(W, 1..=4) {
                let hit_w = match match_narrow_word::<W>(
                    data.stream(),
                    offset,
                    len,
                    dict_len,
                    need_bounds,
                    pred,
                ) {
                    Ok(bits) => bits & sw,
                    Err(_) if need_bounds => {
                        match_sparse_selected_word(W as u8, data, offset, sw, dict_len, pred)?
                    }
                    Err(e) => return Err(e),
                };
                acc.push_bits::<false>(hit_w, len, out);
                cur_row += len;
                return Ok(());
            }
        }
        acc.flush(out);
        let sub_sel = sel
            .slice(cur_row, len)
            .expect("narrow run stays within selection mask");
        match_bitpacked_keys_selected(W as u8, data, offset, len, sub_sel, dict_len, pred, out)?;
        cur_row += len;
        Ok(())
    })?;
    if !complete {
        return Ok(false);
    }
    acc.flush(out);
    Ok(true)
}

/// Evaluates `count` non-null dictionary indices of narrow bit width (`1..=8`)
/// directly from `indices` against `pred`, appending `count` result bits to
/// `out` via a 64-bit register accumulator.
///
/// Returns `Ok(Some(hits))` with the number of appended set bits when all
/// `count` keys are present (when `count_hits` is `false`, the count is `0`),
/// or `Ok(None)` if `indices` terminates before `count` keys.
///
/// # Errors
///
/// Returns an error if `indices.bit_width()` is outside `1..=8`, the hybrid
/// stream is malformed, or any decoded key is `>= dict_len`.
pub fn match_dict_runs_all(
    indices: &mut BoundHybrid<'_>,
    count: usize,
    dict_len: usize,
    pred: DictKeyPred<'_>,
    count_hits: bool,
    out: &mut BitBuilder,
) -> Result<Option<usize>> {
    let bw = indices.bit_width();
    if !(1..=8).contains(&bw) {
        return Err(ParquetError::invalid_input(format!(
            "narrow dictionary run matcher requires bit width 1..=8, got {bw}"
        )));
    }
    if count == 0 {
        return Ok(Some(0));
    }
    if count_hits {
        with_bit_width!(
            bw,
            [1 2 3 4 5 6 7 8],
            W => match_dict_runs_all_width::<W, true>(indices, count, dict_len, pred, out),
            _ => unreachable!()
        )
    } else {
        with_bit_width!(
            bw,
            [1 2 3 4 5 6 7 8],
            W => match_dict_runs_all_width::<W, false>(indices, count, dict_len, pred, out),
            _ => unreachable!()
        )
    }
}

/// Evaluates the subset of non-null dictionary indices of narrow bit width
/// (`1..=8`) selected by `sel` directly from `indices` against `pred`,
/// appending `sel.len()` match bits (cleared on unselected positions) to `out`.
///
/// Only selected keys are bounds-checked against `dict_len`. Returns `Ok(true)`
/// when all `sel.len()` keys are present, or `Ok(false)` on early stream EOF.
///
/// # Errors
///
/// Returns an error if `indices.bit_width()` is outside `1..=8`, the hybrid
/// stream is malformed, or any selected key is `>= dict_len`.
pub fn match_dict_runs_selected(
    indices: &mut BoundHybrid<'_>,
    sel: WordMask<'_>,
    dict_len: usize,
    pred: DictKeyPred<'_>,
    out: &mut BitBuilder,
) -> Result<bool> {
    let bw = indices.bit_width();
    if !(1..=8).contains(&bw) {
        return Err(ParquetError::invalid_input(format!(
            "narrow dictionary run matcher requires bit width 1..=8, got {bw}"
        )));
    }
    if sel.is_empty() {
        return Ok(true);
    }
    with_bit_width!(
        bw,
        [1 2 3 4 5 6 7 8],
        W => match_dict_runs_selected_width::<W>(indices, sel, dict_len, pred, out),
        _ => unreachable!()
    )
}

/// Matches `len` bit-packed dictionary keys of `bit_width` bits starting at
/// value index `offset` in `slice`, validating that every key is `< dict_len`
/// and writing `len.div_ceil(64)` little-endian match words into `out` (with
/// trailing bits `>= len` zeroed).
///
/// # Errors
///
/// Returns an error if `bit_width > 32`, `offset + len` overflows or exceeds
/// `slice.len()`, or any key in the range is `>= dict_len`.
///
/// # Panics
///
/// Panics if `out.len() < len.div_ceil(64)`.
pub fn match_bitpacked_keys(
    bit_width: u8,
    slice: BitPackedSlice<'_>,
    offset: usize,
    len: usize,
    dict_len: usize,
    pred: DictKeyPred<'_>,
    out: &mut [u64],
) -> Result<()> {
    let n_words = len.div_ceil(64);
    assert!(
        out.len() >= n_words,
        "output word slice of {} words is shorter than required {n_words}",
        out.len()
    );
    if len == 0 {
        return Ok(());
    }
    validate_bitpacked_range(bit_width, slice.len(), offset, len)?;
    if dict_len == 0 {
        return Err(key_oob(0, 0));
    }
    if bit_width == 0 {
        let hit = pred.matches(0);
        if !hit {
            out[..n_words].fill(0);
        } else {
            out[..n_words - 1].fill(u64::MAX);
            let rem = len % 64;
            out[n_words - 1] = if rem == 0 {
                u64::MAX
            } else {
                low_bits(rem as u32)
            };
        }
        return Ok(());
    }

    let need_bounds = (1u64 << bit_width) > (dict_len as u64);
    if matches!(pred, DictKeyPred::None) && !need_bounds {
        out[..n_words].fill(0);
        return Ok(());
    }

    if len <= 64 {
        let stream = slice.stream();
        match bit_width {
            1 => {
                out[0] = match_w1_range(stream, offset, len, dict_len, need_bounds, pred)?;
                return Ok(());
            }
            2 => {
                out[0] = match_w2_range(stream, offset, len, dict_len, need_bounds, pred)?;
                return Ok(());
            }
            3 => {
                out[0] =
                    match_w3_or_w4_range::<3>(stream, offset, len, dict_len, need_bounds, pred)?;
                return Ok(());
            }
            4 => {
                out[0] =
                    match_w3_or_w4_range::<4>(stream, offset, len, dict_len, need_bounds, pred)?;
                return Ok(());
            }
            _ => {}
        }
    }

    match_bitpacked(
        bit_width,
        slice,
        offset,
        len,
        dict_len,
        need_bounds,
        pred,
        &mut out[..n_words],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rle::HybridDecoder;
    use crate::test_sizes::{StdRng, lengths, or_miri};
    use rand::RngExt;
    use rand::SeedableRng;

    #[test]
    fn match_keys_bitset64_matches_scalar_across_lengths_and_bits() {
        let mut rng = StdRng::seed_from_u64(0x64b1_75e7);
        let masks: Vec<u64> = [
            0u64,
            u64::MAX,
            1,
            1u64 << 63,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0F0F_0F0F_0F0F_0F0F,
            0x00FF_00FF_00FF_00FF,
        ]
        .into_iter()
        .chain((0..64).map(|bit| 1u64 << bit))
        .chain((0..32).map(|_| rng.random::<u64>()))
        .collect();

        // Single-word check across every length 0..=64.
        for len in lengths(0..=64) {
            let keys: Vec<u32> = (0..len).map(|i| ((i * 13 + 7) % 64) as u32).collect();
            for &mask in &masks[..or_miri(16, 6)] {
                let expected = match_keys_bitset64_scalar(&keys, mask);
                assert_eq!(
                    match_keys_bitset64(&keys, mask),
                    expected,
                    "len={len} mask={mask:#x}"
                );
            }
        }

        // Verify every single bit position 0..64 in exact lane order 0..64.
        let ordered: Vec<u32> = (0..64).collect();
        for &mask in &masks {
            assert_eq!(match_keys_bitset64(&ordered, mask), mask);
        }

        // Multi-word check across lengths 0..=260.
        let multi_lens: &[usize] = or_miri(
            &[
                0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 255, 256, 260,
            ],
            &[0, 1, 16, 64, 65, 129],
        );
        for &len in multi_lens {
            let keys: Vec<u32> = (0..len).map(|_| rng.random_range(0..64)).collect();
            for &mask in &masks[..or_miri(12, 4)] {
                let mut words = vec![0xDEAD_BEEF_u64; len.div_ceil(64)];
                match_keys_bitset64_words(&keys, mask, &mut words);
                for (w_idx, chunk) in keys.chunks(64).enumerate() {
                    let expected = match_keys_bitset64_scalar(chunk, mask);
                    assert_eq!(
                        words[w_idx], expected,
                        "len={len} word={w_idx} mask={mask:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn match_keys_bitset64_unaligned_and_direct_simd_match_scalar() {
        let mut rng = StdRng::seed_from_u64(0x9a11_64ed);
        let backing: Vec<u32> = (0..300).map(|_| rng.random_range(0..64)).collect();
        let masks: &[u64] = or_miri(
            &[
                0u64,
                u64::MAX,
                1,
                1u64 << 63,
                0x0123_4567_89AB_CDEF,
                0xF0F0_0F0F_AAAA_5555,
            ],
            &[0u64, u64::MAX, 0x0123_4567_89AB_CDEF],
        );
        let starts = or_miri((0..16usize).collect::<Vec<_>>(), vec![0, 1, 3, 7, 15]);
        let lens: &[usize] = or_miri(
            &[
                0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 128, 131, 256,
            ],
            &[0, 1, 15, 16, 33, 64, 65, 131],
        );

        for &start in &starts {
            for &len in lens {
                let keys = &backing[start..start + len];
                for &mask in masks {
                    let mut words = vec![0xCAFE_BABEu64; len.div_ceil(64)];
                    match_keys_bitset64_words(keys, mask, &mut words);
                    for (w_idx, chunk) in keys.chunks(64).enumerate() {
                        let expected = match_keys_bitset64_scalar(chunk, mask);
                        assert_eq!(
                            words[w_idx], expected,
                            "dispatch words start={start} len={len} word={w_idx}"
                        );
                    }
                    if len <= 64 {
                        let expected = match_keys_bitset64_scalar(keys, mask);
                        assert_eq!(
                            match_keys_bitset64(keys, mask),
                            expected,
                            "dispatch single start={start} len={len}"
                        );
                    }

                    #[cfg(target_arch = "x86_64")]
                    if crate::dispatch::has_avx2_popcnt() {
                        let mut avx_words = vec![0x1111_2222u64; len.div_ceil(64)];
                        let done =
                            simd::match_keys_bitset64_words_avx2_test(keys, mask, &mut avx_words);
                        if done < keys.len() {
                            let tail = match_keys_bitset64_scalar(&keys[done..], mask);
                            if done.is_multiple_of(64) {
                                avx_words[done / 64] = tail;
                            } else {
                                avx_words[done / 64] |= tail << (done % 64);
                            }
                        }
                        assert_eq!(
                            avx_words, words,
                            "AVX2 words start={start} len={len} mask={mask:#x}"
                        );
                        if len <= 64 {
                            let mut one = [0u64; 1];
                            let done =
                                simd::match_keys_bitset64_words_avx2_test(keys, mask, &mut one);
                            let avx = if done < keys.len() {
                                one[0] | (match_keys_bitset64_scalar(&keys[done..], mask) << done)
                            } else {
                                one[0]
                            };
                            assert_eq!(
                                avx,
                                match_keys_bitset64_scalar(keys, mask),
                                "AVX2 single start={start} len={len}"
                            );
                        }
                    }

                    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
                    if len <= 64 {
                        let got = if let Some((bits, done)) =
                            simd::match_keys_bitset64_prefix(keys, mask)
                        {
                            if done < keys.len() {
                                bits | (match_keys_bitset64_scalar(&keys[done..], mask) << done)
                            } else {
                                bits
                            }
                        } else {
                            match_keys_bitset64_scalar(keys, mask)
                        };
                        assert_eq!(
                            got,
                            match_keys_bitset64_scalar(keys, mask),
                            "NEON single start={start} len={len}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn match_bitpacked_keys_fused_differential_and_oob() {
        fn pack_dyn(bw: u8, values: &[u32]) -> Vec<u8> {
            let nbytes = packed_len(values.len(), bw).unwrap();
            let mut out = vec![0u8; nbytes];
            let w = usize::from(bw);
            for (i, &v) in values.iter().enumerate() {
                for b in 0..w {
                    if (v >> b) & 1 != 0 {
                        let bit = i * w + b;
                        out[bit / 8] |= 1u8 << (bit % 8);
                    }
                }
            }
            out
        }

        let mut rng = StdRng::seed_from_u64(0xF05E_D1C7);
        let configs: &[(u8, usize)] = or_miri(
            &[
                (0u8, 1usize),
                (1, 2),
                (2, 3),
                (4, 15),
                (4, 16),
                (5, 17),
                (6, 50),
                (6, 64),
                (7, 65),
                (8, 130),
                (11, 1500),
                (16, 40_000),
            ],
            &[
                (0u8, 1usize),
                (1, 2),
                (2, 3),
                (4, 15),
                (4, 16),
                (6, 64),
                (8, 130),
                (11, 1500),
            ],
        );
        let total = or_miri(280usize, 140usize);
        let offsets: &[usize] = or_miri(&[0, 1, 5, 7, 8, 13], &[0, 7]);
        let lens: &[usize] = or_miri(
            &[0, 1, 7, 31, 32, 33, 63, 64, 65, 129, 257],
            &[0, 1, 33, 65, 129],
        );
        for &(bw, dict_len) in configs {
            let keys: Vec<u32> = if bw == 0 {
                vec![0; total]
            } else {
                (0..total)
                    .map(|_| rng.random_range(0..dict_len as u32))
                    .collect()
            };
            let packed = pack_dyn(bw, &keys);
            let mut with_slack = packed.clone();
            with_slack.extend_from_slice(&[0xA5u8; 32]);

            let wide_words: Vec<u64> = (0..dict_len.div_ceil(64))
                .map(|_| rng.random::<u64>())
                .collect();
            let mask64 = wide_words[0];
            let mask16 = mask64 as u16;
            let needle = (dict_len / 2) as u32;

            let mut preds: Vec<DictKeyPred<'_>> =
                vec![DictKeyPred::None, DictKeyPred::Single(needle)];
            if dict_len <= 16 {
                preds.push(DictKeyPred::Small16(mask16));
            }
            if dict_len <= 64 {
                preds.push(DictKeyPred::Small64(mask64));
            }
            preds.push(DictKeyPred::Wide(&wide_words));

            for &offset in offsets {
                for &len in lens {
                    if offset + len > total {
                        continue;
                    }
                    let nw = len.div_ceil(64);
                    let slices = [
                        BitPackedSlice::from_stream(&with_slack, packed.len()),
                        BitPackedSlice::new(&packed),
                    ];
                    let active_slices = if cfg!(miri) && offset != 0 {
                        &slices[..1]
                    } else {
                        &slices[..]
                    };
                    for &slice in active_slices {
                        for &pred in &preds {
                            let mut got = vec![0xDEAD_BEEFu64; nw];
                            match_bitpacked_keys(bw, slice, offset, len, dict_len, pred, &mut got)
                                .unwrap();
                            let mut exp = vec![0u64; nw];
                            for i in 0..len {
                                if pred.matches(keys[offset + i]) {
                                    exp[i / 64] |= 1u64 << (i % 64);
                                }
                            }
                            assert_eq!(
                                got, exp,
                                "bw={bw} dict_len={dict_len} off={offset} len={len} pred={pred:?}"
                            );
                        }
                    }
                }
            }
        }

        // Verify OOB keys are rejected across all predicate variants (including
        // `None`, `Single`, `Small16`, `Small64`, `Wide`) even at the last index.
        let dict_len = 12usize; // 2^4 = 16 > 12 -> bounds check required
        let mut keys = vec![3u32; 130];
        keys[100] = 12; // exact OOB
        let packed = pack_dyn(4, &keys);
        let wide = [0xFFFFu64];
        let mut out = vec![0u64; 3];
        for pred in [
            DictKeyPred::None,
            DictKeyPred::Single(3),
            DictKeyPred::Small16(0x0F0F),
            DictKeyPred::Small64(0x0F0F),
            DictKeyPred::Wide(&wide),
        ] {
            assert!(
                match_bitpacked_keys(
                    4,
                    BitPackedSlice::new(&packed),
                    0,
                    130,
                    dict_len,
                    pred,
                    &mut out,
                )
                .is_err(),
                "must reject OOB key for {pred:?}"
            );
        }
    }

    #[test]
    fn short_narrow_runs_oob_and_slack_isolation() {
        fn pack_lsb(bw: u8, keys: &[u32]) -> Vec<u8> {
            let mut out = vec![0u8; (keys.len() * usize::from(bw)).div_ceil(8)];
            for (i, &k) in keys.iter().enumerate() {
                for b in 0..usize::from(bw) {
                    if (k >> b) & 1 != 0 {
                        let bit = i * usize::from(bw) + b;
                        out[bit / 8] |= 1u8 << (bit % 8);
                    }
                }
            }
            out
        }
        let mut rng = StdRng::seed_from_u64(0x51a0_0002);
        let offsets: &[usize] = or_miri(&[0, 1, 3, 7, 8], &[0, 7]);
        let lens: &[usize] = or_miri(&[1, 3, 8, 15, 16, 24, 31, 32, 33, 48, 64], &[1, 33, 64]);
        for bw in 1u8..=4 {
            let domain = 1usize << bw;
            let dict_lens = or_miri(
                vec![1usize, (domain - 1).max(1), domain, domain + 3, 70],
                vec![(domain - 1).max(1), domain, 70],
            );
            for dict_len in dict_lens {
                let valid_max = dict_len.min(domain) as u32;
                let mask16 = rng.random::<u16>();
                let wide = [u64::from(mask16), 0u64];
                let preds = [
                    DictKeyPred::None,
                    DictKeyPred::Single(valid_max - 1),
                    DictKeyPred::Small16(mask16),
                    DictKeyPred::Small64(u64::from(mask16)),
                    DictKeyPred::Wide(&wide),
                ];
                for &offset in offsets {
                    for &len in lens {
                        let total = offset + len;
                        let keys: Vec<u32> =
                            (0..total).map(|_| rng.random_range(0..valid_max)).collect();
                        let packed = pack_lsb(bw, &keys);
                        let mut stream = packed.clone();
                        // Set all trailing unused bits in the final byte plus 16 slack bytes.
                        let used_bits = total * usize::from(bw);
                        if !used_bits.is_multiple_of(8) {
                            let last = stream.last_mut().unwrap();
                            *last |= !((1u8 << (used_bits % 8)) - 1);
                        }
                        stream.extend(std::iter::repeat_n(0xFFu8, 16));
                        let slice = BitPackedSlice::from_stream(&stream, packed.len());
                        for pred in preds {
                            let mut got = [0xDEAD_BEEFu64];
                            match_bitpacked_keys(bw, slice, offset, len, dict_len, pred, &mut got)
                                .unwrap();
                            let mut exp = 0u64;
                            for i in 0..len {
                                if pred.matches(keys[offset + i]) {
                                    exp |= 1u64 << i;
                                }
                            }
                            assert_eq!(
                                got[0], exp,
                                "bw={bw} dict_len={dict_len} off={offset} len={len} pred={pred:?}"
                            );
                        }

                        if dict_len < domain {
                            let mut bad_keys = keys;
                            bad_keys[offset + len - 1] = dict_len as u32;
                            let bad_packed = pack_lsb(bw, &bad_keys);
                            let mut bad_stream = bad_packed.clone();
                            bad_stream.extend(std::iter::repeat_n(0u8, 16));
                            let bad_slice =
                                BitPackedSlice::from_stream(&bad_stream, bad_packed.len());
                            for pred in preds {
                                let mut out = [0u64];
                                assert!(
                                    match_bitpacked_keys(
                                        bw, bad_slice, offset, len, dict_len, pred, &mut out,
                                    )
                                    .is_err(),
                                    "expected OOB error: bw={bw} dict_len={dict_len} off={offset} len={len} pred={pred:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn pack_keys_lsb(bw: u8, keys: &[u32]) -> Vec<u8> {
        let mut out = vec![0u8; (keys.len() * usize::from(bw)).div_ceil(8)];
        for (i, &k) in keys.iter().enumerate() {
            for b in 0..usize::from(bw) {
                if (k >> b) & 1 != 0 {
                    let bit = i * usize::from(bw) + b;
                    out[bit / 8] |= 1u8 << (bit % 8);
                }
            }
        }
        out
    }

    #[test]
    fn long_narrow_w1_w2_and_match_slice_match_scalar() {
        let mut rng = StdRng::seed_from_u64(0x1200_CAFE);
        let offsets: &[usize] = or_miri(&[0, 1, 5, 7], &[0, 1, 7]);
        let lens: &[usize] = or_miri(&[63, 64, 65, 128, 193], &[63, 65, 129]);
        for bw in [1u8, 2] {
            let domain = 1u32 << bw;
            for dict_len in [1usize, domain as usize] {
                let valid_max = dict_len.min(domain as usize) as u32;
                let mask16 = rng.random::<u16>();
                let pred = DictKeyPred::Small16(mask16);
                for &offset in offsets {
                    for &len in lens {
                        let keys: Vec<u32> = (0..offset + len)
                            .map(|_| rng.random_range(0..valid_max))
                            .collect();
                        let packed = pack_keys_lsb(bw, &keys);
                        let mut got = vec![0xAAAA_AAAAu64; len.div_ceil(64)];
                        match_bitpacked_keys(
                            bw,
                            BitPackedSlice::new(&packed),
                            offset,
                            len,
                            dict_len,
                            pred,
                            &mut got,
                        )
                        .unwrap();
                        let mut from_slice = vec![0u64; len.div_ceil(64)];
                        assert_eq!(
                            pred.match_slice(&keys[offset..offset + len], &mut from_slice),
                            len.div_ceil(64)
                        );
                        assert_eq!(got, from_slice, "bw={bw} off={offset} len={len}");
                    }
                }
            }
        }
        let wide = [0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210];
        let preds = [
            (16u32, DictKeyPred::None),
            (16, DictKeyPred::Single(9)),
            (16, DictKeyPred::Small16(0xA55A)),
            (64, DictKeyPred::Small64(wide[0])),
            (128, DictKeyPred::Wide(&wide)),
        ];
        for (limit, pred) in preds {
            for len in [0usize, 1, 63, 64, 65, 128] {
                let keys: Vec<u32> = (0..len).map(|_| rng.random_range(0..limit)).collect();
                let mut got = vec![u64::MAX; len.div_ceil(64)];
                assert_eq!(pred.match_slice(&keys, &mut got), len.div_ceil(64));
                for (i, &k) in keys.iter().enumerate() {
                    assert_eq!((got[i / 64] >> (i % 64)) & 1 != 0, pred.matches(k));
                }
            }
        }
    }

    #[test]
    fn for_each_selected_and_match_selected_cover_slack_and_unselected_oob() {
        let mut rng = StdRng::seed_from_u64(0x5E1E_C701);
        for bw in [0u8, 1, 3, 7, 13, 32] {
            let mask_w = low_bits(u32::from(bw));
            let keys: Vec<u32> = (0..80)
                .map(|_| (u64::from(rng.random::<u32>()) & mask_w) as u32)
                .collect();
            let packed = pack_keys_lsb(bw, &keys);
            let mut with_slack = packed.clone();
            with_slack.extend_from_slice(&[0xFF; 16]);
            let sel = 0x8000_1004_0020_0005u64;
            for slice in [
                BitPackedSlice::new(&packed),
                BitPackedSlice::from_stream(&with_slack, packed.len()),
            ] {
                let mut seen = Vec::new();
                let Ok(()) =
                    slice.for_each_selected::<std::convert::Infallible>(bw, 9, sel, |i, v| {
                        seen.push((i, v));
                        Ok(())
                    });
                let want: Vec<(usize, u32)> = (0..64)
                    .filter(|&i| (sel >> i) & 1 != 0)
                    .map(|i| (i, keys[9 + i]))
                    .collect();
                assert_eq!(seen, want, "bw={bw}");
            }
        }

        let sel_words = [
            0x0000_0001_0000_0010u64,
            0xFFFF_FFFF_FFFF_FFFF,
            0x0000_0000_0000_0000,
            0xF0F0_F0F0_0F0F_0F0F,
            0x0000_0000_00FF_00FF,
            0x5555_5555_5555_5555,
        ];
        let offsets: &[usize] = or_miri(&[0, 3], &[3]);
        let sel_offs: &[usize] = or_miri(&[0, 5, 63], &[0, 63]);
        let lens: &[usize] = or_miri(&[0, 1, 63, 64, 65, 128, 300], &[0, 1, 65, 130]);
        for bw in [0u8, 1, 2, 5, 13] {
            let dict_len = if bw == 0 { 1 } else { (1usize << bw) - 1 };
            let pred = DictKeyPred::Single(0);
            for &offset in offsets {
                for &sel_off in sel_offs {
                    for &len in lens {
                        let sel = WordMask::try_new(&sel_words, sel_off, len).unwrap();
                        let mut keys = vec![0u32; offset + len];
                        for i in 0..len {
                            let selected = (sel.word_at_bounded(i, 1).0 & 1) != 0;
                            keys[offset + i] = if !selected && bw > 0 {
                                dict_len as u32
                            } else {
                                rng.random_range(0..dict_len as u32)
                            };
                        }
                        let packed = pack_keys_lsb(bw, &keys);
                        let mut out = BitBuilder::new(len);
                        match_bitpacked_keys_selected(
                            bw,
                            BitPackedSlice::new(&packed),
                            offset,
                            len,
                            sel,
                            dict_len,
                            pred,
                            &mut out,
                        )
                        .unwrap();
                        assert_eq!(out.len(), len);
                        for i in 0..len {
                            let selected = (sel.word_at_bounded(i, 1).0 & 1) != 0;
                            assert_eq!(out.get_bit(i), selected && pred.matches(keys[offset + i]));
                        }
                    }
                }
            }
        }

        // Empty selection succeeds even when `dict_len == 0`; selecting any row fails.
        let zero_sel = WordMask::try_new(&[0u64], 0, 8).unwrap();
        let one_sel = WordMask::try_new(&[1u64 << 3], 0, 8).unwrap();
        let mut out = BitBuilder::new(8);
        match_bitpacked_keys_selected(
            0,
            BitPackedSlice::new(&[]),
            0,
            8,
            zero_sel,
            0,
            DictKeyPred::None,
            &mut out,
        )
        .unwrap();
        assert_eq!(out.iter().filter(|&b| b).count(), 0);
        assert!(
            match_bitpacked_keys_selected(
                0,
                BitPackedSlice::new(&[]),
                0,
                8,
                one_sel,
                0,
                DictKeyPred::None,
                &mut out,
            )
            .is_err()
        );
    }

    #[test]
    fn match_dict_runs_all_and_selected_match_model() {
        let sel_words = [
            0xA5A5_00FF_1234_5678u64,
            0x0000_0000_0000_0000,
            0xFFFF_FFFF_FFFF_FFFF,
            0x8001_0000_0F0F_3333,
            0x5555_AAAA_0102_0408,
            0xF00F_0FF0_C3C3_3C3C,
        ];
        let rle_lens: &[usize] = or_miri(&[1, 3, 8, 17, 64, 70, 5, 2], &[1, 65]);
        for bw in 1u8..=8 {
            let full = 1usize << bw;
            let dict_lens = if cfg!(miri) && !matches!(bw, 1 | 2 | 4 | 8) {
                vec![(full - 1).max(1)]
            } else {
                vec![full, (full - 1).max(1)]
            };
            for dict_len in dict_lens {
                let mut keys = Vec::new();
                for (r, &run_len) in rle_lens.iter().enumerate() {
                    let v = (r % dict_len) as u32;
                    keys.extend(std::iter::repeat_n(v, run_len));
                    let bp_len = if cfg!(miri) {
                        if r == 1 { 65 } else { 8 }
                    } else if r == 3 {
                        72
                    } else {
                        8
                    };
                    for k in 0..bp_len {
                        keys.push(((r * 3 + k) % dict_len) as u32);
                    }
                }
                let mut stream = Vec::new();
                crate::rle::encode_hybrid(&keys, bw, &mut stream).unwrap();
                let wide = [0x0005_0011_0103_000Au64; 4];
                let mut preds = vec![
                    DictKeyPred::None,
                    DictKeyPred::Single((dict_len - 1) as u32),
                ];
                if dict_len <= 16 {
                    preds.push(DictKeyPred::Small16(0b1010_0101_0011_0001));
                }
                if dict_len <= 64 {
                    preds.push(DictKeyPred::Small64(0x0123_4567_89AB_CDEF));
                }
                preds.push(DictKeyPred::Wide(&wide));
                let chunks = or_miri(
                    vec![1usize, 7, 64, 129, keys.len()],
                    vec![7usize, keys.len()],
                );
                for pred in preds {
                    let want: Vec<bool> = keys.iter().map(|&k| pred.matches(k)).collect();
                    let want_hits = want.iter().filter(|&&b| b).count();
                    for &chunk in &chunks {
                        let mut dec = HybridDecoder::new(&stream, bw).unwrap();
                        let mut out = BitBuilder::new(keys.len() + 3);
                        // Start unaligned to verify accumulator flushing across bit offsets.
                        out.append_word(0b101, 3);
                        let mut pos = 0;
                        let mut hits = 0;
                        while pos < keys.len() {
                            let take = chunk.min(keys.len() - pos);
                            hits += match_dict_runs_all(
                                &mut dec.as_bound(),
                                take,
                                dict_len,
                                pred,
                                true,
                                &mut out,
                            )
                            .unwrap()
                            .unwrap();
                            pos += take;
                        }
                        let got: Vec<bool> = out.iter().skip(3).collect();
                        assert_eq!(got, want, "all bw={bw} dict={dict_len} chunk={chunk}");
                        assert_eq!(
                            hits, want_hits,
                            "hits bw={bw} dict={dict_len} chunk={chunk}"
                        );
                    }
                    let sel = WordMask::try_new(&sel_words, 5, keys.len()).unwrap();
                    let want_sel: Vec<bool> = keys
                        .iter()
                        .enumerate()
                        .map(|(i, &k)| sel.word_at_bounded(i, 1).0 != 0 && pred.matches(k))
                        .collect();
                    let mut dec = HybridDecoder::new(&stream, bw).unwrap();
                    let mut out = BitBuilder::new(keys.len() + 5);
                    out.append_word(0b11001, 5);
                    assert!(
                        match_dict_runs_selected(
                            &mut dec.as_bound(),
                            sel,
                            dict_len,
                            pred,
                            &mut out
                        )
                        .unwrap()
                    );
                    let got_sel: Vec<bool> = out.iter().skip(5).collect();
                    assert_eq!(got_sel, want_sel, "sel bw={bw} dict={dict_len}");
                }
                if dict_len < full {
                    // Unselected OOB key must succeed under match_dict_runs_selected.
                    let mut bad = vec![0u32; 8];
                    bad[6] = dict_len as u32;
                    let mut bad_stream = Vec::new();
                    crate::rle::encode_hybrid(&bad, bw, &mut bad_stream).unwrap();
                    let keep_low = WordMask::try_new(&[0b0011_1111u64], 0, 8).unwrap();
                    let keep_bad = WordMask::try_new(&[0b0100_0000u64], 0, 8).unwrap();
                    let mut dec = HybridDecoder::new(&bad_stream, bw).unwrap();
                    let mut out = BitBuilder::new(8);
                    assert!(
                        match_dict_runs_selected(
                            &mut dec.as_bound(),
                            keep_low,
                            dict_len,
                            DictKeyPred::Single(0),
                            &mut out
                        )
                        .unwrap()
                    );
                    let mut dec2 = HybridDecoder::new(&bad_stream, bw).unwrap();
                    let mut out2 = BitBuilder::new(8);
                    assert!(
                        match_dict_runs_selected(
                            &mut dec2.as_bound(),
                            keep_bad,
                            dict_len,
                            DictKeyPred::Single(0),
                            &mut out2
                        )
                        .is_err()
                    );
                }
            }
            // Empty dictionary (`dict_len == 0`) errors on all-rows and selected rows,
            // and succeeds when no row is selected.
            let zeros = vec![0u32; 8];
            let mut zstream = Vec::new();
            crate::rle::encode_hybrid(&zeros, bw, &mut zstream).unwrap();
            let mut dec = HybridDecoder::new(&zstream, bw).unwrap();
            assert!(
                match_dict_runs_all(
                    &mut dec.as_bound(),
                    8,
                    0,
                    DictKeyPred::None,
                    false,
                    &mut BitBuilder::new(8)
                )
                .is_err()
            );
            let mut dec_s = HybridDecoder::new(&zstream, bw).unwrap();
            let empty_sel = WordMask::try_new(&[0u64], 0, 8).unwrap();
            assert!(
                match_dict_runs_selected(
                    &mut dec_s.as_bound(),
                    empty_sel,
                    0,
                    DictKeyPred::None,
                    &mut BitBuilder::new(8)
                )
                .unwrap()
            );
        }
    }
}
