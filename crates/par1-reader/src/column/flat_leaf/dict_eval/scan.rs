//! Run-native dictionary key matching, nullable BMI2/portable mask scatter,
//! and fused single-pass key evaluation + value gather scans.

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::bitpack::{low_bits, read_u64_le, unpack_max_in_stream};
use par1_kernel::dict::{
    DictKeyPred, eval_bitpacked_dict_keys, match_keys_bitset64, match_keys_bitset64_words,
};
use par1_kernel::filter::{FilterPrimitive, PrimPred};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::{HybridDecoder, Run};

use super::super::super::value::{Batch, reserve};
use super::cache::DictFilterCache;
use crate::selection::MaskSlice;

/// Chunk size for unpacking bit-packed dictionary keys into reusable scratch.
const DICT_KEY_CHUNK: usize = 256;

/// Chunk size (4096 rows = 64 output words) for fused dense bit-packed
/// dictionary predicate evaluation.
const DICT_EVAL_CHUNK: usize = 4096;

/// Maximum set bits in a 64-row word before switching from direct bit-offset
/// key extraction to register-fused SIMD evaluation.
const SPARSE_DICT_THRESH: u32 = 4;

#[inline(always)]
fn cache_to_key_pred(cache: &DictFilterCache) -> DictKeyPred<'_> {
    if cache.match_count == 0 {
        DictKeyPred::None
    } else if let Some(needle) = cache.single_hit {
        DictKeyPred::Single(needle)
    } else if cache.dict_len <= 16 {
        DictKeyPred::Small16(cache.mask[0] as u16)
    } else if cache.dict_len <= 64 {
        DictKeyPred::Small64(cache.mask[0])
    } else {
        DictKeyPred::Wide(&cache.mask)
    }
}

/// The 64 bits of `data` starting at bit `at`, zero-padded past the end.
#[inline]
fn read_bits_at(data: &[u8], at: usize) -> u64 {
    let (byte, shift) = (at / 8, at % 8);
    match shift {
        0 => read_u64_le(data, byte),
        s => (read_u64_le(data, byte) >> s) | (read_u64_le(data, byte + 8) << (64 - s)),
    }
}

/// Evaluates `keys` (`every key < cache.dict_len`, `keys.len() <= DICT_KEY_CHUNK`)
/// into packed little-endian 64-bit match words in `out_words`, returning the
/// number of words written.
#[inline(always)]
fn eval_key_chunk_words(keys: &[u32], cache: &DictFilterCache, out_words: &mut [u64]) -> usize {
    let n_words = keys.len().div_ceil(64);
    if cache.match_count == 0 {
        out_words[..n_words].fill(0);
        return n_words;
    }
    if let Some(needle) = cache.single_hit {
        u32::eval_words_into(keys, PrimPred::Eq(needle), &mut out_words[..n_words]);
        return n_words;
    }
    if cache.dict_len <= 64 {
        match_keys_bitset64_words(keys, cache.mask[0], &mut out_words[..n_words]);
        return n_words;
    }
    let mask = &cache.mask;
    let (blocks, tail) = keys.as_chunks::<64>();
    let mut idx = 0usize;
    for block in blocks {
        let mut flags = [0u8; 64];
        for (flag, &k) in flags.iter_mut().zip(block.iter()) {
            let i = k as usize;
            *flag = ((mask[i / 64] >> (i % 64)) & 1) as u8;
        }
        out_words[idx] = crate::filter::eval::pack_flags64(&flags);
        idx += 1;
    }
    if !tail.is_empty() {
        let mut flags = [0u8; 64];
        for (flag, &k) in flags.iter_mut().zip(tail.iter()) {
            let i = k as usize;
            *flag = ((mask[i / 64] >> (i % 64)) & 1) as u8;
        }
        out_words[idx] = crate::filter::eval::pack_flags64(&flags);
    }
    n_words
}

/// Appends `total_bits` bits from `words` to `out`, returning total set bits.
#[inline(always)]
fn append_mask_words(out: &mut BitBufferBuilder, words: &[u64], total_bits: usize) -> usize {
    let mut rem = total_bits;
    let mut hits = 0usize;
    for &raw_w in words {
        let take = rem.min(64);
        let w = raw_w & low_bits(take as u32);
        out.append_word(w, take);
        hits += w.count_ones() as usize;
        rem -= take;
    }
    hits
}

/// Evaluates up to 64 keys (`every key < cache.dict_len`) into one 64-bit
/// match word (high bits `>= keys.len()` cleared).
#[inline]
fn eval_keys_word64(keys: &[u32], cache: &DictFilterCache) -> u64 {
    debug_assert!(keys.len() <= 64);
    if cache.match_count == 0 || keys.is_empty() {
        return 0;
    }
    if let Some(needle) = cache.single_hit {
        return u32::eval_word(keys, PrimPred::Eq(needle));
    }
    if cache.dict_len <= 64 {
        return match_keys_bitset64(keys, cache.mask[0]);
    }
    let mut flags = [0u8; 64];
    let mask = &cache.mask;
    for (flag, &k) in flags.iter_mut().zip(keys.iter()) {
        let i = k as usize;
        *flag = ((mask[i / 64] >> (i % 64)) & 1) as u8;
    }
    crate::filter::eval::pack_flags64(&flags)
}

/// Evaluates `count` non-null dictionary indices against `cache`, checking
/// bounds against `cache.dict_len` and appending `count` result bits to `out`.
fn eval_dense_keys(
    indices: &mut HybridDecoder<'_>,
    count: usize,
    cache: &DictFilterCache,
    out: &mut BitBufferBuilder,
) -> Result<()> {
    let mut left = count;
    let bit_width = indices.bit_width();
    let pred = cache_to_key_pred(cache);
    let mut words = [0u64; DICT_EVAL_CHUNK.div_ceil(64)];
    while left > 0 {
        let Some(run) = indices.next_run(left)? else {
            return Err(ParquetError::EOF(format!(
                "dictionary index stream ends before {count} values"
            )));
        };
        match run {
            Run::Rle { value, len } => {
                if value as usize >= cache.dict_len {
                    return Err(ParquetError::General(format!(
                        "dictionary index {value} out of bounds for dictionary of length {}",
                        cache.dict_len
                    )));
                }
                let matched = match cache.single_hit {
                    Some(needle) => value == needle,
                    None if cache.match_count == 0 => false,
                    None => cache.matches_key(value),
                };
                out.append_n(len, matched);
                left -= len;
            }
            Run::BitPacked { data, offset, len } => {
                if bit_width == 1 && cache.dict_len == 2 {
                    match (cache.matches_key(0), cache.matches_key(1)) {
                        (false, false) => out.append_n(len, false),
                        (true, true) => out.append_n(len, true),
                        (false, true) => {
                            let chunks = BitChunks::new(data.data(), offset, len);
                            for w in chunks {
                                out.append_word(w, 64);
                            }
                            let rem = chunks.remainder_len();
                            if rem > 0 {
                                out.append_word(chunks.remainder_bits(), rem);
                            }
                        }
                        (true, false) => {
                            let chunks = BitChunks::new(data.data(), offset, len);
                            for w in chunks {
                                out.append_word(!w, 64);
                            }
                            let rem = chunks.remainder_len();
                            if rem > 0 {
                                out.append_word(
                                    (!chunks.remainder_bits()) & low_bits(rem as u32),
                                    rem,
                                );
                            }
                        }
                    }
                    left -= len;
                    continue;
                }
                if len <= 64 {
                    let mut word = 0u64;
                    eval_bitpacked_dict_keys(
                        bit_width,
                        data,
                        offset,
                        len,
                        cache.dict_len,
                        pred,
                        std::slice::from_mut(&mut word),
                    )?;
                    if cache.match_count == 0 {
                        out.append_n(len, false);
                    } else {
                        out.append_word(word, len);
                    }
                    left -= len;
                    continue;
                }
                let mut pos = 0;
                while pos < len {
                    let chunk = (len - pos).min(DICT_EVAL_CHUNK);
                    let n_words = chunk.div_ceil(64);
                    eval_bitpacked_dict_keys(
                        bit_width,
                        data,
                        offset + pos,
                        chunk,
                        cache.dict_len,
                        pred,
                        &mut words[..n_words],
                    )?;
                    if cache.match_count == 0 {
                        out.append_n(chunk, false);
                    } else {
                        let mut rem = chunk;
                        for &raw_w in &words[..n_words] {
                            let take = rem.min(64);
                            out.append_word(raw_w & low_bits(take as u32), take);
                            rem -= take;
                        }
                    }
                    pos += chunk;
                }
                left -= len;
            }
        }
    }
    Ok(())
}

/// Evaluates `count` non-null dictionary indices under a selection slice
/// `sel[sel_off..sel_off + count]`, skipping zero words, extracting sparse
/// (`pop <= 4`) keys directly by bit offset, and running register-fused SIMD
/// evaluation on dense words.
fn eval_dense_keys_selected(
    indices: &mut HybridDecoder<'_>,
    sel: MaskSlice<'_>,
    sel_off: usize,
    count: usize,
    cache: &DictFilterCache,
    out: &mut BitBufferBuilder,
) -> Result<()> {
    let mut left = count;
    let bit_width = indices.bit_width();
    let bw = usize::from(bit_width);
    let mask_w = low_bits(u32::from(bit_width));
    let pred = cache_to_key_pred(cache);
    let dict_len = cache.dict_len;

    while left > 0 {
        let cur_row = count - left;
        let Some(run) = indices.next_run(left)? else {
            return Err(ParquetError::EOF(format!(
                "dictionary index stream ends before {count} values"
            )));
        };
        match run {
            Run::Rle { value, len } => {
                if !sel.any_in(sel_off + cur_row, len) {
                    out.append_n(len, false);
                    left -= len;
                    continue;
                }
                if value as usize >= dict_len {
                    return Err(ParquetError::General(format!(
                        "dictionary index {value} out of bounds for dictionary of length {dict_len}"
                    )));
                }
                let matched = match cache.single_hit {
                    Some(needle) => value == needle,
                    None if cache.match_count == 0 => false,
                    None => cache.matches_key(value),
                };
                if !matched {
                    out.append_n(len, false);
                } else {
                    let mut r = 0usize;
                    while r < len {
                        let (raw_w, raw_len) = sel.word_at(sel_off + cur_row + r);
                        let take = raw_len.min(len - r);
                        out.append_word(raw_w & low_bits(take as u32), take);
                        r += take;
                    }
                }
                left -= len;
            }
            Run::BitPacked { data, offset, len } => {
                if bit_width == 1 && dict_len == 2 {
                    match (cache.matches_key(0), cache.matches_key(1)) {
                        (false, false) => out.append_n(len, false),
                        (true, true) => {
                            let mut r = 0usize;
                            while r < len {
                                let (raw_w, raw_len) = sel.word_at(sel_off + cur_row + r);
                                let take = raw_len.min(len - r);
                                out.append_word(raw_w & low_bits(take as u32), take);
                                r += take;
                            }
                        }
                        (false, true) => {
                            let chunks = BitChunks::new(data.data(), offset, len);
                            let mut r = 0usize;
                            for kw in chunks {
                                let (sw, _) = sel.word_at(sel_off + cur_row + r);
                                out.append_word(kw & sw, 64);
                                r += 64;
                            }
                            let rem = chunks.remainder_len();
                            if rem > 0 {
                                let (sw, _) = sel.word_at(sel_off + cur_row + r);
                                out.append_word(
                                    chunks.remainder_bits() & sw & low_bits(rem as u32),
                                    rem,
                                );
                            }
                        }
                        (true, false) => {
                            let chunks = BitChunks::new(data.data(), offset, len);
                            let mut r = 0usize;
                            for kw in chunks {
                                let (sw, _) = sel.word_at(sel_off + cur_row + r);
                                out.append_word((!kw) & sw, 64);
                                r += 64;
                            }
                            let rem = chunks.remainder_len();
                            if rem > 0 {
                                let (sw, _) = sel.word_at(sel_off + cur_row + r);
                                out.append_word(
                                    (!chunks.remainder_bits()) & sw & low_bits(rem as u32),
                                    rem,
                                );
                            }
                        }
                    }
                    left -= len;
                    continue;
                }
                let src_stream = data.stream();
                let all_fast = bit_width > 0
                    && offset
                        .checked_add(len - 1)
                        .and_then(|last| last.checked_mul(bw))
                        .map(|bit| (bit >> 3).saturating_add(8) <= src_stream.len())
                        .unwrap_or(false);
                let mut pos = 0usize;
                let mut words = [0u64; DICT_KEY_CHUNK.div_ceil(64)];
                while pos < len {
                    let (raw_w, raw_len) = sel.word_at(sel_off + cur_row + pos);
                    let width = raw_len.min(len - pos);
                    let w = raw_w & low_bits(width as u32);
                    if w == 0 {
                        out.append_n(width, false);
                        pos += width;
                        continue;
                    }
                    let pop = w.count_ones();
                    if pop <= SPARSE_DICT_THRESH {
                        let hit_w = eval_sparse_bitpacked_word(
                            bit_width,
                            bw,
                            mask_w,
                            src_stream,
                            all_fast,
                            offset + pos,
                            w,
                            dict_len,
                            cache,
                        )?;
                        out.append_word(hit_w, width);
                        pos += width;
                        continue;
                    }

                    // Coalesce up to 4 consecutive dense words (<= 256 rows).
                    let mut dense_words = [(0u64, 0usize); 4];
                    dense_words[0] = (w, width);
                    let mut n_dense = 1usize;
                    let mut chunk_rows = width;
                    let mut chunk_sel = pop as usize;
                    while n_dense < dense_words.len() && pos + chunk_rows < len {
                        let rem = len - (pos + chunk_rows);
                        let (nrw, nrl) = sel.word_at(sel_off + cur_row + pos + chunk_rows);
                        let nwidth = nrl.min(rem);
                        let nw = nrw & low_bits(nwidth as u32);
                        let npop = nw.count_ones();
                        if npop <= SPARSE_DICT_THRESH {
                            break;
                        }
                        dense_words[n_dense] = (nw, nwidth);
                        n_dense += 1;
                        chunk_rows += nwidth;
                        chunk_sel += npop as usize;
                    }

                    let n_words = chunk_rows.div_ceil(64);
                    match eval_bitpacked_dict_keys(
                        bit_width,
                        data,
                        offset + pos,
                        chunk_rows,
                        dict_len,
                        pred,
                        &mut words[..n_words],
                    ) {
                        Ok(()) => {
                            let mut bit_off = 0usize;
                            for &(dw, dwidth) in &dense_words[..n_dense] {
                                let wi = bit_off / 64;
                                let bi = bit_off % 64;
                                let cmp_w = if bi == 0 {
                                    words[wi]
                                } else {
                                    (words[wi] >> bi)
                                        | (words.get(wi + 1).copied().unwrap_or(0) << (64 - bi))
                                };
                                out.append_word(cmp_w & dw, dwidth);
                                bit_off += dwidth;
                            }
                        }
                        Err(e) if chunk_sel == chunk_rows => return Err(e),
                        Err(_) => {
                            // Cold path: an unselected key may be out of bounds;
                            // evaluate only the selected bits to match sparse semantics.
                            let mut sub_off = 0usize;
                            for &(dw, dwidth) in &dense_words[..n_dense] {
                                let hit_w = eval_sparse_bitpacked_word(
                                    bit_width,
                                    bw,
                                    mask_w,
                                    src_stream,
                                    all_fast,
                                    offset + pos + sub_off,
                                    dw,
                                    dict_len,
                                    cache,
                                )?;
                                out.append_word(hit_w, dwidth);
                                sub_off += dwidth;
                            }
                        }
                    }
                    pos += chunk_rows;
                }
                left -= len;
            }
        }
    }
    Ok(())
}

/// Evaluates only the set bit positions of `sel_word` in a bit-packed key
/// stream starting at value index `base_idx`, validating `k < dict_len` on
/// selected keys only.
#[expect(
    clippy::too_many_arguments,
    reason = "hot sparse bit-offset dictionary key probe"
)]
#[inline]
fn eval_sparse_bitpacked_word(
    bit_width: u8,
    bw: usize,
    mask_w: u64,
    src_stream: &[u8],
    all_fast: bool,
    base_idx: usize,
    mut sel_word: u64,
    dict_len: usize,
    cache: &DictFilterCache,
) -> Result<u64> {
    if bit_width == 0 {
        if dict_len == 0 {
            return Err(ParquetError::General(
                "dictionary index 0 out of bounds for dictionary of length 0".to_string(),
            ));
        }
        return Ok(if cache.matches_key(0) { sel_word } else { 0 });
    }
    let mut hit_w = 0u64;
    if all_fast {
        let ptr = src_stream.as_ptr();
        while sel_word != 0 {
            let i = sel_word.trailing_zeros() as usize;
            sel_word &= sel_word - 1;
            let bit = (base_idx + i) * bw;
            let byte = bit >> 3;
            let shift = (bit & 7) as u32;
            // SAFETY: `all_fast` guarantees `byte + 8 <= src_stream.len()`.
            let raw = u64::from_le(unsafe { ptr.add(byte).cast::<u64>().read_unaligned() });
            let k = ((raw >> shift) & mask_w) as u32;
            if k as usize >= dict_len {
                return Err(ParquetError::General(format!(
                    "dictionary index {k} out of bounds for dictionary of length {dict_len}"
                )));
            }
            if cache.matches_key(k) {
                hit_w |= 1u64 << i;
            }
        }
    } else {
        while sel_word != 0 {
            let i = sel_word.trailing_zeros() as usize;
            sel_word &= sel_word - 1;
            let bit = (base_idx + i) * bw;
            let byte = bit >> 3;
            let shift = (bit & 7) as u32;
            let raw = read_u64_le(src_stream, byte);
            let k = ((raw >> shift) & mask_w) as u32;
            if k as usize >= dict_len {
                return Err(ParquetError::General(format!(
                    "dictionary index {k} out of bounds for dictionary of length {dict_len}"
                )));
            }
            if cache.matches_key(k) {
                hit_w |= 1u64 << i;
            }
        }
    }
    Ok(hit_w)
}

/// Evaluates `n` rows of dictionary indices combined with definition levels,
/// returning the number of non-null indices consumed from `indices`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers to avoid allocations"
)]
pub(super) fn eval_dict_keys(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    indices: &mut HybridDecoder<'_>,
    n: usize,
    cache: &DictFilterCache,
    scratch_validity: &mut BitBufferBuilder,
    scratch_dense: &mut BitBufferBuilder,
    out: &mut BitBufferBuilder,
) -> Result<usize> {
    if !nullable {
        eval_dense_keys(indices, n, cache, out)?;
        return Ok(n);
    }
    let m = levels.skip_max_runs(n)?;
    if m > 0 {
        eval_dense_keys(indices, m, cache, out)?;
    }
    let rem = n - m;
    if rem == 0 {
        return Ok(m);
    }
    scratch_validity.truncate(0);
    let nulls = levels.decode_validity(rem, scratch_validity)?;
    let valid = rem - nulls;
    if nulls == 0 {
        eval_dense_keys(indices, rem, cache, out)?;
        return Ok(m + rem);
    }
    if valid == 0 {
        out.append_n(rem, cache.null_matches);
        return Ok(m);
    }
    scratch_dense.truncate(0);
    eval_dense_keys(indices, valid, cache, scratch_dense)?;
    #[cfg(target_arch = "x86_64")]
    if par1_kernel::cpu::has_fast_bmi2() {
        // SAFETY: `has_fast_bmi2()` verified BMI2 support once for this call.
        unsafe {
            scatter_dense_mask_bmi2(
                scratch_validity.as_slice(),
                rem,
                valid,
                scratch_dense.as_slice(),
                cache.null_matches,
                out,
            );
        }
        return Ok(m + valid);
    }
    scatter_dense_mask_with(
        scratch_validity.as_slice(),
        rem,
        valid,
        scratch_dense.as_slice(),
        cache.null_matches,
        out,
        deposit_dense_to_rows_portable,
    );
    Ok(m + valid)
}

/// Evaluates `sel.len()` rows of dictionary indices under a narrowed selection
/// mask `sel`, returning the number of non-null indices consumed from `indices`.
/// Unselected rows are cleared to `false` in `out` without unpacking their keys.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers to avoid allocations"
)]
pub(super) fn eval_dict_keys_selected(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    indices: &mut HybridDecoder<'_>,
    sel: MaskSlice<'_>,
    cache: &DictFilterCache,
    scratch_validity: &mut BitBufferBuilder,
    scratch_dense: &mut BitBufferBuilder,
    out: &mut BitBufferBuilder,
) -> Result<usize> {
    let total = sel.len();
    if total == 0 {
        return Ok(0);
    }
    if !nullable {
        eval_dense_keys_selected(indices, sel, 0, total, cache, out)?;
        return Ok(total);
    }

    #[cfg(target_arch = "x86_64")]
    let fast_bmi2 = par1_kernel::cpu::has_fast_bmi2();
    #[cfg(not(target_arch = "x86_64"))]
    let fast_bmi2 = false;

    let mut consumed_dense = 0usize;
    let mut row = 0usize;
    while row < total {
        let chunk_rows = (total - row).min(DICT_KEY_CHUNK);
        if !sel.any_in(row, chunk_rows) {
            let skip_dense = levels.count_max(chunk_rows)?;
            if skip_dense > 0 {
                indices.skip(skip_dense)?;
                consumed_dense += skip_dense;
            }
            out.append_n(chunk_rows, false);
            row += chunk_rows;
            continue;
        }
        scratch_validity.truncate(0);
        let nulls = levels.decode_validity(chunk_rows, scratch_validity)?;
        let valid = chunk_rows - nulls;
        if nulls == 0 {
            eval_dense_keys_selected(indices, sel, row, chunk_rows, cache, out)?;
            consumed_dense += chunk_rows;
            row += chunk_rows;
            continue;
        }
        if valid == 0 {
            let mut sub = 0usize;
            while sub < chunk_rows {
                let (raw_w, raw_len) = sel.word_at(row + sub);
                let w_len = raw_len.min(chunk_rows - sub);
                if cache.null_matches {
                    out.append_word(raw_w & low_bits(w_len as u32), w_len);
                } else {
                    out.append_n(w_len, false);
                }
                sub += w_len;
            }
            row += chunk_rows;
            continue;
        }

        // Compact row-level `sel` onto the `valid` non-null positions of this
        // chunk so `eval_dense_keys_selected` evaluates only selected non-null keys.
        let v_bytes = scratch_validity.as_slice();
        let mut dense_sel = [0u64; DICT_KEY_CHUNK.div_ceil(64)];
        let mut d_pos = 0usize;
        let mut d_selected = 0usize;
        let mut sub = 0usize;
        while sub < chunk_rows {
            let w_len = (chunk_rows - sub).min(64);
            let width_mask = low_bits(w_len as u32);
            let v_w = read_u64_le(v_bytes, sub / 8) & width_mask;
            let sel_w = sel.word_at(row + sub).0 & width_mask;
            let ones = v_w.count_ones() as usize;
            if (sel_w & v_w) != 0 {
                let mut avail = v_w;
                let mut local = 0usize;
                while avail != 0 {
                    let b = avail.trailing_zeros() as usize;
                    avail &= avail - 1;
                    if (sel_w >> b) & 1 != 0 {
                        let idx = d_pos + local;
                        dense_sel[idx / 64] |= 1u64 << (idx % 64);
                        d_selected += 1;
                    }
                    local += 1;
                }
            }
            d_pos += ones;
            sub += w_len;
        }
        debug_assert_eq!(d_pos, valid);

        if d_selected == 0 {
            // Every selected row in this chunk is null: skip all dense keys.
            indices.skip(valid)?;
            consumed_dense += valid;
            let mut sub = 0usize;
            while sub < chunk_rows {
                let w_len = (chunk_rows - sub).min(64);
                let width_mask = low_bits(w_len as u32);
                let v_w = read_u64_le(v_bytes, sub / 8) & width_mask;
                let sel_w = sel.word_at(row + sub).0 & width_mask;
                let hit_w = if cache.null_matches {
                    sel_w & (!v_w & width_mask)
                } else {
                    0
                };
                out.append_word(hit_w, w_len);
                sub += w_len;
            }
            row += chunk_rows;
            continue;
        }

        scratch_dense.truncate(0);
        let dense_mask = MaskSlice::from_words(&dense_sel, valid);
        eval_dense_keys_selected(indices, dense_mask, 0, valid, cache, scratch_dense)?;
        consumed_dense += valid;

        let d_bytes = scratch_dense.as_slice();
        let mut dense_pos = 0usize;
        let mut sub = 0usize;
        while sub < chunk_rows {
            let w_len = (chunk_rows - sub).min(64);
            let width_mask = low_bits(w_len as u32);
            let v_w = read_u64_le(v_bytes, sub / 8) & width_mask;
            let sel_w = sel.word_at(row + sub).0 & width_mask;
            let ones = v_w.count_ones() as usize;
            let mut row_match = if ones == w_len {
                read_bits_at(d_bytes, dense_pos) & width_mask
            } else if ones == 0 {
                0
            } else {
                deposit_dense_bits(read_bits_at(d_bytes, dense_pos), v_w, fast_bmi2)
            };
            if cache.null_matches {
                row_match |= (!v_w) & width_mask;
            }
            out.append_word(row_match & sel_w, w_len);
            dense_pos += ones;
            sub += w_len;
        }
        debug_assert_eq!(dense_pos, valid);
        row += chunk_rows;
    }

    Ok(consumed_dense)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn deposit_dense_bmi2_word(dense_bits: u64, valid_word: u64) -> u64 {
    std::arch::x86_64::_pdep_u64(dense_bits, valid_word)
}

/// Scatters dense predicate match bits in `dense_bytes` across `rem` nullable
/// rows according to `validity_bytes`, parameterized over `deposit` so BMI2
/// `pdep` inlines directly into its `#[target_feature(enable = "bmi2")]` caller.
#[inline(always)]
fn scatter_dense_mask_with(
    validity_bytes: &[u8],
    rem: usize,
    valid: usize,
    dense_bytes: &[u8],
    null_matches: bool,
    out: &mut BitBufferBuilder,
    mut deposit: impl FnMut(u64, u64) -> u64,
) {
    let chunks = BitChunks::new(validity_bytes, 0, rem);
    let words = chunks.iter().map(|w| (w, 64)).chain(std::iter::once((
        chunks.remainder_bits(),
        chunks.remainder_len(),
    )));
    let mut dense_pos = 0usize;
    for (v_word, width) in words {
        if width == 0 {
            continue;
        }
        let ones = v_word.count_ones() as usize;
        if ones == width {
            out.append_word(
                read_bits_at(dense_bytes, dense_pos) & low_bits(width as u32),
                width,
            );
        } else if ones == 0 {
            out.append_n(width, null_matches);
        } else {
            let dense_bits = read_bits_at(dense_bytes, dense_pos);
            let mut deposited = deposit(dense_bits, v_word);
            if null_matches {
                deposited |= (!v_word) & low_bits(width as u32);
            }
            out.append_word(deposited, width);
        }
        dense_pos += ones;
    }
    debug_assert_eq!(dense_pos, valid);
}

/// [`scatter_dense_mask_with`] with one hardware `pdep` per mixed-null word.
///
/// # Safety
///
/// BMI2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn scatter_dense_mask_bmi2(
    validity_bytes: &[u8],
    rem: usize,
    valid: usize,
    dense_bytes: &[u8],
    null_matches: bool,
    out: &mut BitBufferBuilder,
) {
    scatter_dense_mask_with(
        validity_bytes,
        rem,
        valid,
        dense_bytes,
        null_matches,
        out,
        |dense_bits, v_word| std::arch::x86_64::_pdep_u64(dense_bits, v_word),
    );
}

/// Deposits the low `valid_word.count_ones()` bits of `dense_bits` into the
/// set-bit positions of `valid_word`, using hardware BMI2 `pdep` when
/// `fast_bmi2` is true on `x86_64`.
#[inline(always)]
pub(in super::super) fn deposit_dense_bits(
    dense_bits: u64,
    valid_word: u64,
    fast_bmi2: bool,
) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if fast_bmi2 {
        // SAFETY: caller verified `has_fast_bmi2()`.
        return unsafe { deposit_dense_bmi2_word(dense_bits, valid_word) };
    }
    let _ = fast_bmi2;
    deposit_dense_to_rows_portable(dense_bits, valid_word)
}

/// Deposits the low `valid_word.count_ones()` bits of `dense_bits` into the
/// set-bit positions of `valid_word`.
#[inline(always)]
pub(super) fn deposit_dense_to_rows_portable(dense_bits: u64, valid_word: u64) -> u64 {
    let mut d = dense_bits;
    let mut avail = valid_word;
    let mut deposited = 0u64;
    while avail != 0 {
        let tz = avail.trailing_zeros();
        deposited |= (d & 1) << tz;
        d >>= 1;
        avail &= avail - 1;
    }
    deposited
}

/// Dictionary table lookup used by [`eval_select_dict_rows`].
pub(in super::super::super) trait DictLookup {
    type Out: Copy + Default;

    fn len(&self) -> usize;

    /// Returns dictionary entry `k`.
    ///
    /// # Safety
    ///
    /// `k as usize < self.len()`.
    unsafe fn get_unchecked(&self, k: u32) -> Self::Out;
}

impl<T: Copy + Default> DictLookup for [T] {
    type Out = T;

    #[inline(always)]
    fn len(&self) -> usize {
        <[T]>::len(self)
    }

    #[inline(always)]
    unsafe fn get_unchecked(&self, k: u32) -> T {
        // SAFETY: as the caller guarantees
        *unsafe { <[T]>::get_unchecked(self, k as usize) }
    }
}

/// Context passed into [`ValueDecoder::eval_select_dict_page`] for single-pass
/// dictionary predicate evaluation + surviving-value gather.
pub(in super::super::super) struct DictSelectCtx<'a, 'l> {
    pub(in super::super::super) nullable: bool,
    pub(in super::super::super) levels: &'a mut LevelDecoder<'l>,
    pub(in super::super::super) rows: usize,
    pub(in super::super::super) cache: &'a DictFilterCache,
    pub(in super::super::super) scratch_validity: &'a mut BitBufferBuilder,
    pub(in super::super::super) scratch_keys: &'a mut Vec<u32>,
    pub(in super::super::super) out_mask: &'a mut BitBufferBuilder,
    pub(in super::super::super) batch: &'a mut Batch,
}

/// Appends `words` to `out_mask` and gathers only the matching keys from
/// `keys` (every key `< dict.len()`) directly into `out`'s spare capacity.
///
/// # Safety
///
/// Every key in `keys` is below `dict.len()`.
#[inline]
unsafe fn gather_matched_chunk<D: DictLookup + ?Sized>(
    dict: &D,
    keys: &[u32],
    words: &[u64],
    out_mask: &mut BitBufferBuilder,
    out: &mut Vec<D::Out>,
    batch: &mut Batch,
) -> Result<()> {
    let total_hits = append_mask_words(out_mask, words, keys.len());
    if total_hits == 0 {
        return Ok(());
    }
    reserve(out, total_hits)?;
    let start = out.len();
    let dst = &mut out.spare_capacity_mut()[..total_hits];
    let mut dst_pos = 0usize;
    let mut base = 0usize;
    let mut rem = keys.len();
    for &raw_w in words {
        let take = rem.min(64);
        let full = low_bits(take as u32);
        let w = raw_w & full;
        if w == full {
            for &k in &keys[base..base + take] {
                // SAFETY: every key `< dict.len()` and `dst_pos < total_hits`.
                unsafe {
                    dst.get_unchecked_mut(dst_pos).write(dict.get_unchecked(k));
                }
                dst_pos += 1;
            }
        } else {
            let mut bits = w;
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                // SAFETY: `base + i < keys.len()`, key `< dict.len()`, and `dst_pos < total_hits`.
                unsafe {
                    let k = *keys.get_unchecked(base + i);
                    dst.get_unchecked_mut(dst_pos).write(dict.get_unchecked(k));
                }
                dst_pos += 1;
            }
        }
        base += take;
        rem -= take;
    }
    debug_assert_eq!(dst_pos, total_hits);
    // SAFETY: every slot in `out.spare_capacity_mut()[..total_hits]` was initialized.
    unsafe { out.set_len(start + total_hits) };
    batch.valid(total_hits);
    Ok(())
}

/// Evaluates `count` non-null dictionary indices against `cache` and gathers
/// only the matching entries from `dict` into `out` and `batch` in one pass.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers"
)]
fn eval_select_dict_dense<D: DictLookup + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &D,
    count: usize,
    cache: &DictFilterCache,
    scratch_keys: &mut Vec<u32>,
    out_mask: &mut BitBufferBuilder,
    out: &mut Vec<D::Out>,
    batch: &mut Batch,
) -> Result<()> {
    let dict_len = dict.len();
    debug_assert_eq!(cache.dict_len, dict_len);
    let mut left = count;
    let bit_width = indices.bit_width();
    while left > 0 {
        let Some(run) = indices.next_run(left)? else {
            return Err(ParquetError::EOF(format!(
                "dictionary index stream ends before {count} values"
            )));
        };
        match run {
            Run::Rle { value, len } => {
                if value as usize >= dict_len {
                    return Err(ParquetError::General(format!(
                        "dictionary index {value} out of bounds for dictionary of length {dict_len}"
                    )));
                }
                let matched = match cache.single_hit {
                    Some(needle) => value == needle,
                    None if cache.match_count == 0 => false,
                    None => cache.matches_key(value),
                };
                out_mask.append_n(len, matched);
                if matched {
                    // SAFETY: `value < dict_len` was checked above.
                    let v = unsafe { dict.get_unchecked(value) };
                    reserve(out, len)?;
                    out.resize(out.len() + len, v);
                    batch.valid(len);
                }
                left -= len;
            }
            Run::BitPacked { data, offset, len } => {
                let mut pos = 0usize;
                while pos < len {
                    let chunk = (len - pos).min(DICT_KEY_CHUNK);
                    scratch_keys.clear();
                    let max_key =
                        unpack_max_in_stream(bit_width, data, offset + pos, chunk, scratch_keys)?;
                    if max_key as usize >= dict_len {
                        return Err(ParquetError::General(format!(
                            "dictionary index {max_key} out of bounds for dictionary of length {dict_len}"
                        )));
                    }
                    if cache.match_count == 0 {
                        out_mask.append_n(chunk, false);
                    } else {
                        let mut words = [0u64; DICT_KEY_CHUNK.div_ceil(64)];
                        let n_words = eval_key_chunk_words(scratch_keys, cache, &mut words);
                        if let Some(needle) = cache.single_hit {
                            let hits = append_mask_words(out_mask, &words[..n_words], chunk);
                            if hits > 0 {
                                // SAFETY: `needle` was derived from a set bit `< dict_len`.
                                let v = unsafe { dict.get_unchecked(needle) };
                                reserve(out, hits)?;
                                out.resize(out.len() + hits, v);
                                batch.valid(hits);
                            }
                        } else {
                            // SAFETY: `max_key < dict_len` was checked above.
                            unsafe {
                                gather_matched_chunk(
                                    dict,
                                    scratch_keys,
                                    &words[..n_words],
                                    out_mask,
                                    out,
                                    batch,
                                )?;
                            }
                        }
                    }
                    pos += chunk;
                }
                left -= len;
            }
        }
    }
    Ok(())
}

/// Single-pass dictionary filter + gather driver shared by `Fixed` and `Views`.
///
/// Evaluates `ctx.rows` rows against `ctx.cache`, appending the full row-level
/// predicate bitmap to `ctx.out_mask` and gathering ONLY the surviving values
/// into `out` and `ctx.batch`.
pub(in super::super::super) fn eval_select_dict_rows<D: DictLookup + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &D,
    out: &mut Vec<D::Out>,
    ctx: &mut DictSelectCtx<'_, '_>,
) -> Result<()> {
    let dict_len = dict.len();
    debug_assert_eq!(ctx.cache.dict_len, dict_len);
    if !ctx.nullable {
        return eval_select_dict_dense(
            indices,
            dict,
            ctx.rows,
            ctx.cache,
            ctx.scratch_keys,
            ctx.out_mask,
            out,
            ctx.batch,
        );
    }

    let m = ctx.levels.skip_max_runs(ctx.rows)?;
    if m > 0 {
        eval_select_dict_dense(
            indices,
            dict,
            m,
            ctx.cache,
            ctx.scratch_keys,
            ctx.out_mask,
            out,
            ctx.batch,
        )?;
    }
    let rem = ctx.rows - m;
    if rem == 0 {
        return Ok(());
    }

    ctx.scratch_validity.truncate(0);
    let nulls = ctx.levels.decode_validity(rem, ctx.scratch_validity)?;
    let valid = rem - nulls;
    if nulls == 0 {
        return eval_select_dict_dense(
            indices,
            dict,
            rem,
            ctx.cache,
            ctx.scratch_keys,
            ctx.out_mask,
            out,
            ctx.batch,
        );
    }
    if valid == 0 {
        ctx.out_mask.append_n(rem, ctx.cache.null_matches);
        if ctx.cache.null_matches {
            reserve(out, rem)?;
            out.resize(out.len() + rem, D::Out::default());
            ctx.batch.null(rem);
        }
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    if par1_kernel::cpu::has_fast_bmi2() {
        // SAFETY: `has_fast_bmi2()` verified BMI2 support once for this call.
        return unsafe { eval_select_dict_mixed_bmi2(indices, dict, out, ctx, rem) };
    }
    eval_select_dict_mixed_with(indices, dict, out, ctx, rem, deposit_dense_to_rows_portable)
}

/// [`eval_select_dict_mixed_with`] with one hardware `pdep` per mixed-null word.
///
/// # Safety
///
/// BMI2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn eval_select_dict_mixed_bmi2<D: DictLookup + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &D,
    out: &mut Vec<D::Out>,
    ctx: &mut DictSelectCtx<'_, '_>,
    rem: usize,
) -> Result<()> {
    eval_select_dict_mixed_with(indices, dict, out, ctx, rem, |dense_match, v_word| {
        std::arch::x86_64::_pdep_u64(dense_match, v_word)
    })
}

/// Mixed-null loop of [`eval_select_dict_rows`], parameterized over `deposit`
/// so BMI2 `pdep` inlines directly into its `#[target_feature(enable = "bmi2")]`
/// caller without per-word feature checks.
#[inline(always)]
fn eval_select_dict_mixed_with<D: DictLookup + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &D,
    out: &mut Vec<D::Out>,
    ctx: &mut DictSelectCtx<'_, '_>,
    rem: usize,
    mut deposit: impl FnMut(u64, u64) -> u64,
) -> Result<()> {
    let dict_len = dict.len();
    let chunks = BitChunks::new(ctx.scratch_validity.as_slice(), 0, rem);
    let words = chunks.iter().map(|w| (w, 64)).chain(std::iter::once((
        chunks.remainder_bits(),
        chunks.remainder_len(),
    )));
    for (v_word, width) in words {
        if width == 0 {
            continue;
        }
        let ones = v_word.count_ones() as usize;
        if ones == width {
            eval_select_dict_dense(
                indices,
                dict,
                width,
                ctx.cache,
                ctx.scratch_keys,
                ctx.out_mask,
                out,
                ctx.batch,
            )?;
        } else if ones == 0 {
            ctx.out_mask.append_n(width, ctx.cache.null_matches);
            if ctx.cache.null_matches {
                reserve(out, width)?;
                out.resize(out.len() + width, D::Out::default());
                ctx.batch.null(width);
            }
        } else {
            ctx.scratch_keys.clear();
            indices.decode_checked(ones, dict_len as u32, ctx.scratch_keys)?;
            let dense_match = eval_keys_word64(ctx.scratch_keys, ctx.cache);
            let mut row_match = deposit(dense_match, v_word);
            if !ctx.cache.null_matches {
                ctx.out_mask.append_word(row_match, width);
                let hits = dense_match.count_ones() as usize;
                if hits > 0 {
                    reserve(out, hits)?;
                    let start = out.len();
                    let dst = &mut out.spare_capacity_mut()[..hits];
                    let mut dst_pos = 0usize;
                    let mut bits = dense_match;
                    while bits != 0 {
                        let d = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        // SAFETY: `decode_checked` verified every key `< dict_len`,
                        // `d < ones == scratch_keys.len()`, and `dst_pos < hits`.
                        unsafe {
                            let k = *ctx.scratch_keys.get_unchecked(d);
                            dst.get_unchecked_mut(dst_pos).write(dict.get_unchecked(k));
                        }
                        dst_pos += 1;
                    }
                    debug_assert_eq!(dst_pos, hits);
                    // SAFETY: `hits` slots were initialized above.
                    unsafe { out.set_len(start + hits) };
                    ctx.batch.valid(hits);
                }
            } else {
                let null_bits = (!v_word) & low_bits(width as u32);
                row_match |= null_bits;
                ctx.out_mask.append_word(row_match, width);
                let total_hits = row_match.count_ones() as usize;
                reserve(out, total_hits)?;
                let mut d_idx = 0usize;
                let mut valid_out_word = 0u64;
                let mut out_pos = 0usize;
                for row in 0..width {
                    if (v_word >> row) & 1 != 0 {
                        if (dense_match >> d_idx) & 1 != 0 {
                            // SAFETY: `decode_checked` verified every key `< dict_len`.
                            let k = ctx.scratch_keys[d_idx];
                            out.push(unsafe { dict.get_unchecked(k) });
                            valid_out_word |= 1u64 << out_pos;
                            out_pos += 1;
                        }
                        d_idx += 1;
                    } else {
                        out.push(D::Out::default());
                        out_pos += 1;
                    }
                }
                debug_assert_eq!(d_idx, ones);
                debug_assert_eq!(out_pos, total_hits);
                ctx.batch.append_word(valid_out_word, total_hits);
            }
        }
    }
    Ok(())
}
