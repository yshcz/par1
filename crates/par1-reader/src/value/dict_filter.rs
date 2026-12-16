//! Per-entry dictionary mask caching ([`DictMaskCache`], [`DictFilterState`])
//! and fused single-pass key-match + value-gather (`filter_select_dict_rows`)
//! shared between [`crate::value`] decoders and [`crate::flat::filter_dict`].

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::schema::IrType;
use par1_ir::{Bitmap, IrColumn};
use par1_ir::{IrData, RawBuf};
use par1_kernel::bitpack::{low_bits, unpack_max_in_stream};
use par1_kernel::dict::{match_keys_bitset64, match_keys_bitset64_words};
use par1_kernel::filter::{MatchPrimitive, PrimPred};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::{HybridDecoder, Run};

use crate::page::{DataHeader, DataKind, PageBuffer};

use super::{Batch, reserve};

/// Chunk size for unpacking bit-packed dictionary keys into reusable scratch.
pub(crate) const DICT_KEY_CHUNK: usize = 256;

/// Cache key for pre-matched dictionary entry bitsets:
/// `(filter_id, target_type)` for static filters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct DictCacheKey {
    /// Registration index of the filter.
    pub(crate) filter_id: usize,
    /// Target type of the decoded column.
    pub(crate) target_type: IrType,
}

/// Pre-matched bitset over every entry of a column chunk's dictionary page.
#[derive(Debug, Clone)]
pub(crate) struct DictMaskCache {
    /// Packed 64-bit bitset of matching dictionary entry indices.
    pub(crate) mask: Vec<u64>,
    /// Number of dictionary entries matching the predicate.
    pub(crate) match_count: usize,
    /// Sole matching dictionary index when `match_count == 1`.
    pub(crate) single_hit: Option<u32>,
    /// Whether a logically NULL value passes the filter.
    pub(crate) passes_null: bool,
    /// Number of entries in the dictionary page.
    pub(crate) dict_len: usize,
}

impl DictMaskCache {
    /// Bytes charged for one logical cache entry, including the key and Arc,
    /// the Arc allocation (value and two reference counts), and mask words.
    pub(crate) fn entry_bytes(dict_len: usize) -> usize {
        size_of::<(DictCacheKey, Arc<Self>)>()
            .saturating_add(size_of::<Self>() + 2 * size_of::<usize>())
            .saturating_add(dict_len.div_ceil(64) * size_of::<u64>())
    }

    /// Builds a [`DictMaskCache`] directly from packed 64-bit match words
    /// (with unused trailing bits in the last word already cleared).
    pub(crate) fn from_words(mask: Vec<u64>, dict_len: usize, passes_null: bool) -> Self {
        let mut match_count = 0usize;
        let mut single_hit: Option<u32> = None;
        for (word_idx, &word) in mask.iter().enumerate() {
            let ones = word.count_ones() as usize;
            if ones > 0 {
                if match_count == 0 && ones == 1 {
                    single_hit = u32::try_from(word_idx * 64 + word.trailing_zeros() as usize).ok();
                } else {
                    single_hit = None;
                }
                match_count += ones;
            }
        }
        if match_count != 1 {
            single_hit = None;
        }
        Self {
            mask,
            match_count,
            single_hit,
            passes_null,
            dict_len,
        }
    }

    /// Builds a [`DictMaskCache`] from a per-entry match bitmap.
    pub(crate) fn from_mask(buf: &Bitmap, passes_null: bool) -> Self {
        let dict_len = buf.len();
        let mut mask = vec![0u64; dict_len.div_ceil(64)];
        let window = buf.mask();
        let chunks = BitChunks::new(window.bytes(), window.offset(), window.len());
        for (slot, word) in mask.iter_mut().zip(chunks.iter_padded()) {
            *slot = word;
        }
        Self::from_words(mask, dict_len, passes_null)
    }

    /// Returns whether dictionary entry `idx` (`idx < dict_len`) matched.
    #[inline(always)]
    pub(crate) fn matches_key(&self, idx: u32) -> bool {
        let i = idx as usize;
        (self.mask[i / 64] >> (i % 64)) & 1 != 0
    }
}

/// Chunk-level dictionary filter cache attached to `Dictionary`.
pub(crate) struct DictFilterState {
    /// Decompressed PLAIN body of the dictionary page kept only while
    /// `Dictionary::decoded` is still `None`, so `DictCtl::get`
    /// takes it without re-decompressing and releases it immediately.
    pub(crate) body: Option<PageBuffer>,
    /// Number of entries in the dictionary page.
    pub(crate) len: usize,
    /// Lazily decoded native dictionary values for non-raw filter matching.
    pub(crate) array: Option<IrColumn>,
    /// Bytes charged for `array`, excluding any buffer backed by input.
    pub(crate) array_bytes: usize,
    /// Extra allocation held by `body` but not by `array`.
    pub(crate) body_bytes: usize,
    /// Cached per-entry match bitsets for static filters.
    pub(crate) cache: HashMap<DictCacheKey, Arc<DictMaskCache>>,
}

pub(crate) fn retained_dictionary_bytes(column: &IrColumn, body: &PageBuffer) -> (usize, bool) {
    let mut shares_body = false;
    let bytes = if let Some((raw, _, _)) = column.data().as_fixed_raw() {
        raw.allocation_size()
    } else {
        match column.data() {
            IrData::Null => 0,
            IrData::Boolean(b) => b.allocation_size(),
            IrData::Binary(leaf) => {
                leaf.offsets().buffer().allocation_size() + leaf.values().allocation_size()
            }
            IrData::LargeBinary(leaf) => {
                leaf.offsets().buffer().allocation_size() + leaf.values().allocation_size()
            }
            IrData::Utf8(leaf) => {
                leaf.offsets().buffer().allocation_size() + leaf.values().allocation_size()
            }
            IrData::LargeUtf8(leaf) => {
                leaf.offsets().buffer().allocation_size() + leaf.values().allocation_size()
            }
            IrData::BinaryView(leaf) => {
                let buffers = leaf.buffers();
                let mut bytes =
                    leaf.views_buffer().allocation_size() + std::mem::size_of_val(buffers);
                for v in buffers {
                    let data = v.as_bytes();
                    if !data.is_empty()
                        && data.as_ptr() == body.as_ptr()
                        && data.len() == body.len()
                    {
                        if !shares_body {
                            bytes = bytes.saturating_add(body.capacity());
                        }
                        shares_body = true;
                    } else {
                        bytes = bytes.saturating_add(RawBuf::allocation_size(v));
                    }
                }
                bytes
            }
            IrData::Utf8View(leaf) => {
                let buffers = leaf.buffers();
                let mut bytes =
                    leaf.views_buffer().allocation_size() + std::mem::size_of_val(buffers);
                for v in buffers {
                    let data = v.as_bytes();
                    if !data.is_empty()
                        && data.as_ptr() == body.as_ptr()
                        && data.len() == body.len()
                    {
                        if !shares_body {
                            bytes = bytes.saturating_add(body.capacity());
                        }
                        shares_body = true;
                    } else {
                        bytes = bytes.saturating_add(RawBuf::allocation_size(v));
                    }
                }
                bytes
            }
            // Column decoders can only produce primitive dictionary values.
            _ => return (usize::MAX, false),
        }
    };
    (bytes.saturating_add(size_of::<IrColumn>()), shares_body)
}

impl DictFilterState {
    pub(crate) fn take_body(&mut self) -> Option<(PageBuffer, usize)> {
        let body = self.body.take()?;
        self.body_bytes = 0;
        Some((body, self.len))
    }

    pub(crate) fn bytes_with_next_entry(&self) -> usize {
        self.array_bytes
            .saturating_add(self.body_bytes)
            .saturating_add(
                self.cache
                    .len()
                    .saturating_add(1)
                    .saturating_mul(DictMaskCache::entry_bytes(self.len)),
            )
    }
}

#[inline]
pub(crate) fn is_dict_encoding(code: EncodingCode) -> bool {
    matches!(
        code.known(),
        Some(Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY)
    )
}

/// Returns whether a dictionary-encoded data page has zero matching rows
/// (including nulls) and can be bypassed without decompressing or CRC checks.
pub(crate) fn can_whole_page_skip(
    nullable: bool,
    header: &DataHeader,
    cache: &DictMaskCache,
) -> bool {
    if cache.match_count > 0 {
        return false;
    }
    if !cache.passes_null || !nullable {
        return true;
    }
    matches!(
        header.kind,
        DataKind::V2 {
            num_nulls: Some(0),
            num_values,
            ..
        } if num_values as usize == header.rows
    )
}

/// Evaluates `keys` (`every key < cache.dict_len`, `keys.len() <= DICT_KEY_CHUNK`)
/// into packed little-endian 64-bit match words in `out_words`, returning the
/// number of words written.
#[inline(always)]
pub(crate) fn match_key_chunk_words(
    keys: &[u32],
    cache: &DictMaskCache,
    out_words: &mut [u64],
) -> usize {
    let n_words = keys.len().div_ceil(64);
    if cache.match_count == 0 {
        out_words[..n_words].fill(0);
        return n_words;
    }
    if let Some(needle) = cache.single_hit {
        u32::match_words_into(keys, PrimPred::Eq(needle), &mut out_words[..n_words]);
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
        out_words[idx] = crate::filter::run::pack_flags64(&flags);
        idx += 1;
    }
    if !tail.is_empty() {
        let mut flags = [0u8; 64];
        for (flag, &k) in flags.iter_mut().zip(tail.iter()) {
            let i = k as usize;
            *flag = ((mask[i / 64] >> (i % 64)) & 1) as u8;
        }
        out_words[idx] = crate::filter::run::pack_flags64(&flags);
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
pub(crate) fn match_keys_word64(keys: &[u32], cache: &DictMaskCache) -> u64 {
    debug_assert!(keys.len() <= 64);
    if cache.match_count == 0 || keys.is_empty() {
        return 0;
    }
    if let Some(needle) = cache.single_hit {
        return u32::match_word(keys, PrimPred::Eq(needle));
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
    crate::filter::run::pack_flags64(&flags)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
unsafe fn deposit_dense_bmi2_word(dense_bits: u64, valid_word: u64) -> u64 {
    std::arch::x86_64::_pdep_u64(dense_bits, valid_word)
}

/// Deposits the low `valid_word.count_ones()` bits of `dense_bits` into the
/// set-bit positions of `valid_word`, using hardware BMI2 `pdep` when
/// `fast_bmi2` is true on `x86_64`.
#[inline(always)]
pub(crate) fn deposit_dense_bits(dense_bits: u64, valid_word: u64, fast_bmi2: bool) -> u64 {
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
pub(crate) fn deposit_dense_to_rows_portable(dense_bits: u64, valid_word: u64) -> u64 {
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

/// Dictionary table lookup used by [`filter_select_dict_rows`].
pub(super) trait DictLookup {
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

/// Control block passed into [`super::ValueDecoder::eval_select_dict_page`]
/// for single-pass dictionary predicate evaluation + surviving-value gather.
pub(crate) struct DictSelectCtl<'a, 'l> {
    pub(crate) nullable: bool,
    pub(crate) levels: &'a mut LevelDecoder<'l>,
    pub(crate) rows: usize,
    pub(crate) cache: &'a DictMaskCache,
    pub(crate) scratch_validity: &'a mut BitBufferBuilder,
    pub(crate) scratch_keys: &'a mut Vec<u32>,
    pub(crate) out_mask: &'a mut BitBufferBuilder,
    pub(crate) batch: &'a mut Batch,
}

#[cold]
#[inline(never)]
fn dict_stream_eof(count: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
        "dictionary index stream ends before {count} values"
    ))
}

#[cold]
#[inline(never)]
fn dict_index_oob(key: u32, dict_len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "dictionary index {key} out of bounds for dictionary of length {dict_len}"
    ))
}

/// Per-chunk dictionary value sink so [`eval_select_dict_dense`] and the
/// portable/BMI2 mixed-null drivers compile once across all element types.
trait DictSelectSink {
    /// # Safety
    /// `key as usize < dict_len`.
    unsafe fn push_repeated(&mut self, key: u32, count: usize) -> Result<()>;

    fn push_nulls(&mut self, count: usize) -> Result<()>;

    /// # Safety
    /// Every key in `keys` is `< dict_len`, and `total_hits` equals the number
    /// of set bits in the masked low `keys.len()` bits of `words`.
    unsafe fn gather_matched(
        &mut self,
        keys: &[u32],
        words: &[u64],
        total_hits: usize,
    ) -> Result<()>;

    /// # Safety
    /// Every key in `keys` is `< dict_len`, `keys.len() == v_word.count_ones()`,
    /// and `total_hits` equals the total emitted rows (matched valid + null).
    unsafe fn gather_mixed_nullable(
        &mut self,
        keys: &[u32],
        v_word: u64,
        dense_match: u64,
        width: usize,
        total_hits: usize,
    ) -> Result<u64>;
}

struct TypedDictSelectSink<'a, D: DictLookup + ?Sized> {
    dict: &'a D,
    out: &'a mut Vec<D::Out>,
}

impl<D: DictLookup + ?Sized> DictSelectSink for TypedDictSelectSink<'_, D> {
    unsafe fn push_repeated(&mut self, key: u32, count: usize) -> Result<()> {
        // SAFETY: caller verified `key < dict.len()`.
        let v = unsafe { self.dict.get_unchecked(key) };
        reserve(self.out, count)?;
        self.out.resize(self.out.len() + count, v);
        Ok(())
    }

    fn push_nulls(&mut self, count: usize) -> Result<()> {
        reserve(self.out, count)?;
        self.out.resize(self.out.len() + count, D::Out::default());
        Ok(())
    }

    unsafe fn gather_matched(
        &mut self,
        keys: &[u32],
        words: &[u64],
        total_hits: usize,
    ) -> Result<()> {
        reserve(self.out, total_hits)?;
        let start = self.out.len();
        let dst = &mut self.out.spare_capacity_mut()[..total_hits];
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
                        dst.get_unchecked_mut(dst_pos)
                            .write(self.dict.get_unchecked(k));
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
                        dst.get_unchecked_mut(dst_pos)
                            .write(self.dict.get_unchecked(k));
                    }
                    dst_pos += 1;
                }
            }
            base += take;
            rem -= take;
        }
        debug_assert_eq!(dst_pos, total_hits);
        // SAFETY: every slot in `out.spare_capacity_mut()[..total_hits]` was initialized.
        unsafe { self.out.set_len(start + total_hits) };
        Ok(())
    }

    unsafe fn gather_mixed_nullable(
        &mut self,
        keys: &[u32],
        v_word: u64,
        dense_match: u64,
        width: usize,
        total_hits: usize,
    ) -> Result<u64> {
        reserve(self.out, total_hits)?;
        let mut d_idx = 0usize;
        let mut valid_out_word = 0u64;
        let mut out_pos = 0usize;
        for row in 0..width {
            if (v_word >> row) & 1 != 0 {
                if (dense_match >> d_idx) & 1 != 0 {
                    let k = keys[d_idx];
                    // SAFETY: caller verified every key `< dict.len()`.
                    self.out.push(unsafe { self.dict.get_unchecked(k) });
                    valid_out_word |= 1u64 << out_pos;
                    out_pos += 1;
                }
                d_idx += 1;
            } else {
                self.out.push(D::Out::default());
                out_pos += 1;
            }
        }
        debug_assert_eq!(d_idx, keys.len());
        debug_assert_eq!(out_pos, total_hits);
        Ok(valid_out_word)
    }
}

/// Evaluates `count` non-null dictionary indices against `cache` and gathers
/// only the matching entries through `sink` into `batch` in one pass.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers"
)]
fn eval_select_dict_dense(
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    count: usize,
    cache: &DictMaskCache,
    scratch_keys: &mut Vec<u32>,
    out_mask: &mut BitBufferBuilder,
    sink: &mut dyn DictSelectSink,
    batch: &mut Batch,
) -> Result<()> {
    debug_assert_eq!(cache.dict_len, dict_len);
    let mut left = count;
    let bit_width = indices.bit_width();
    while left > 0 {
        let Some(run) = indices.next_run(left)? else {
            return Err(dict_stream_eof(count));
        };
        match run {
            Run::Rle { value, len } => {
                if value as usize >= dict_len {
                    return Err(dict_index_oob(value, dict_len));
                }
                let matched = match cache.single_hit {
                    Some(needle) => value == needle,
                    None if cache.match_count == 0 => false,
                    None => cache.matches_key(value),
                };
                out_mask.append_n(len, matched);
                if matched {
                    // SAFETY: `value < dict_len` was checked above.
                    unsafe { sink.push_repeated(value, len)? };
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
                        return Err(dict_index_oob(max_key, dict_len));
                    }
                    if cache.match_count == 0 {
                        out_mask.append_n(chunk, false);
                    } else {
                        let mut words = [0u64; DICT_KEY_CHUNK.div_ceil(64)];
                        let n_words = match_key_chunk_words(scratch_keys, cache, &mut words);
                        let hits = append_mask_words(out_mask, &words[..n_words], chunk);
                        if hits > 0 {
                            if let Some(needle) = cache.single_hit {
                                // SAFETY: `needle` was derived from a set bit `< dict_len`.
                                unsafe { sink.push_repeated(needle, hits)? };
                            } else {
                                // SAFETY: `max_key < dict_len` was checked above.
                                unsafe {
                                    sink.gather_matched(scratch_keys, &words[..n_words], hits)?;
                                }
                            }
                            batch.valid(hits);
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

#[inline(never)]
fn filter_select_dict_rows_erased(
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    sink: &mut dyn DictSelectSink,
    ctl: &mut DictSelectCtl<'_, '_>,
) -> Result<()> {
    debug_assert_eq!(ctl.cache.dict_len, dict_len);
    if !ctl.nullable {
        return eval_select_dict_dense(
            indices,
            dict_len,
            ctl.rows,
            ctl.cache,
            ctl.scratch_keys,
            ctl.out_mask,
            sink,
            ctl.batch,
        );
    }

    let m = ctl.levels.skip_max_runs(ctl.rows)?;
    if m > 0 {
        eval_select_dict_dense(
            indices,
            dict_len,
            m,
            ctl.cache,
            ctl.scratch_keys,
            ctl.out_mask,
            sink,
            ctl.batch,
        )?;
    }
    let rem = ctl.rows - m;
    if rem == 0 {
        return Ok(());
    }

    ctl.scratch_validity.truncate(0);
    let nulls = ctl.levels.decode_validity(rem, ctl.scratch_validity)?;
    let valid = rem - nulls;
    if nulls == 0 {
        return eval_select_dict_dense(
            indices,
            dict_len,
            rem,
            ctl.cache,
            ctl.scratch_keys,
            ctl.out_mask,
            sink,
            ctl.batch,
        );
    }
    if valid == 0 {
        ctl.out_mask.append_n(rem, ctl.cache.passes_null);
        if ctl.cache.passes_null {
            sink.push_nulls(rem)?;
            ctl.batch.null(rem);
        }
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    if par1_kernel::cpu::has_fast_bmi2() {
        // SAFETY: `has_fast_bmi2()` verified BMI2 support once for this call.
        return unsafe { eval_select_dict_mixed_bmi2(indices, dict_len, sink, ctl, rem) };
    }
    eval_select_dict_mixed_with(
        indices,
        dict_len,
        sink,
        ctl,
        rem,
        deposit_dense_to_rows_portable,
    )
}

/// Single-pass dictionary filter + gather driver shared by `Fixed` and `Views`.
///
/// Evaluates `ctl.rows` rows against `ctl.cache`, appending the full row-level
/// predicate bitmap to `ctl.out_mask` and gathering ONLY the surviving values
/// into `out` and `ctl.batch`.
pub(super) fn filter_select_dict_rows<D: DictLookup + ?Sized>(
    indices: &mut HybridDecoder<'_>,
    dict: &D,
    out: &mut Vec<D::Out>,
    ctl: &mut DictSelectCtl<'_, '_>,
) -> Result<()> {
    let dict_len = dict.len();
    let mut sink = TypedDictSelectSink { dict, out };
    filter_select_dict_rows_erased(indices, dict_len, &mut sink, ctl)
}

/// [`eval_select_dict_mixed_with`] with one hardware `pdep` per mixed-null word.
///
/// # Safety
///
/// BMI2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn eval_select_dict_mixed_bmi2(
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    sink: &mut dyn DictSelectSink,
    ctl: &mut DictSelectCtl<'_, '_>,
    rem: usize,
) -> Result<()> {
    eval_select_dict_mixed_with(indices, dict_len, sink, ctl, rem, |dense_match, v_word| {
        std::arch::x86_64::_pdep_u64(dense_match, v_word)
    })
}

/// Mixed-null loop of [`filter_select_dict_rows`], parameterized over `deposit`
/// so BMI2 `pdep` inlines directly into its `#[target_feature(enable = "bmi2")]`
/// caller without per-word feature checks.
#[inline(always)]
fn eval_select_dict_mixed_with(
    indices: &mut HybridDecoder<'_>,
    dict_len: usize,
    sink: &mut dyn DictSelectSink,
    ctl: &mut DictSelectCtl<'_, '_>,
    rem: usize,
    mut deposit: impl FnMut(u64, u64) -> u64,
) -> Result<()> {
    let chunks = BitChunks::new(ctl.scratch_validity.as_slice(), 0, rem);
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
                dict_len,
                width,
                ctl.cache,
                ctl.scratch_keys,
                ctl.out_mask,
                sink,
                ctl.batch,
            )?;
        } else if ones == 0 {
            ctl.out_mask.append_n(width, ctl.cache.passes_null);
            if ctl.cache.passes_null {
                sink.push_nulls(width)?;
                ctl.batch.null(width);
            }
        } else {
            ctl.scratch_keys.clear();
            indices.decode_checked(ones, dict_len as u32, ctl.scratch_keys)?;
            let dense_match = match_keys_word64(ctl.scratch_keys, ctl.cache);
            let mut row_match = deposit(dense_match, v_word);
            if !ctl.cache.passes_null {
                ctl.out_mask.append_word(row_match, width);
                let hits = dense_match.count_ones() as usize;
                if hits > 0 {
                    // SAFETY: `decode_checked` verified every key `< dict_len`,
                    // and `dense_match` has zero bits at `>= ones == scratch_keys.len()`.
                    unsafe {
                        sink.gather_matched(ctl.scratch_keys, &[dense_match], hits)?;
                    }
                    ctl.batch.valid(hits);
                }
            } else {
                let null_bits = (!v_word) & low_bits(width as u32);
                row_match |= null_bits;
                ctl.out_mask.append_word(row_match, width);
                let total_hits = row_match.count_ones() as usize;
                // SAFETY: `decode_checked` verified every key `< dict_len`.
                let valid_out_word = unsafe {
                    sink.gather_mixed_nullable(
                        ctl.scratch_keys,
                        v_word,
                        dense_match,
                        width,
                        total_hits,
                    )?
                };
                ctl.batch.append_word(valid_out_word, total_hits);
            }
        }
    }
    Ok(())
}
