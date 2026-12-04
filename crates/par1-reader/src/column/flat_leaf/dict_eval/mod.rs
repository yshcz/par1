//! Dictionary-level predicate evaluation and caching for [`FlatLeaf`].

mod cache;
#[cfg(test)]
mod tests;

use cache::DictFilterCache;
use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::EncodingCode;
use par1_format::types::Encoding;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, Offsets, Values};
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrColumn};
use par1_kernel::bitpack::{low_bits, read_u64_le, unpack};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::{HybridDecoder, Run};

use super::super::page::{DataHeader, DataKind, PageBuffer};
use super::super::value::{MAX_RESERVE, ValueDecoder, known, rest};
use super::{FastPage, FlatLeaf, decode_page_levels};

/// How a dictionary-filter evaluation interacts with value decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictEvalMode {
    /// Only bypass whole 0-match dictionary-encoded pages without decompressing
    /// them; if any entry (or NULL) can match, fall back to row-level decoding.
    SkipOnly,
    /// Evaluate the predicate directly on dictionary keys without materializing
    /// column values (for exclusive filter-only columns).
    FilterOnly,
    /// Decode the output array once while evaluating the cached dictionary
    /// predicate mask on the page's keys (for `ArrayEvaluator` filters on
    /// filter-and-output columns).
    MaterializeOutput,
}

/// Outcome of attempting dictionary-level filter evaluation on the next rows.
pub(crate) enum DictFilterOutcome {
    /// Evaluated the predicate on the next `mask.len()` rows (advancing the
    /// reader cursor by `mask.len()`), without materializing a column array.
    Evaluated(Bitmap),
    /// Evaluated the predicate on the next `mask.len()` rows while decoding
    /// their output array in a single pass (advancing the reader cursor by
    /// `mask.len()`).
    EvaluatedWithArray { array: IrColumn, mask: Bitmap },
    /// Dictionary evaluation did not apply; zero rows were consumed and the
    /// caller should fall back to standard row-level evaluation.
    Fallback,
}

/// Cache key for pre-evaluated dictionary filter masks:
/// `(filter_id, target_type)` for static filters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct DictFilterKey {
    /// Registration index of the filter.
    pub(crate) filter_id: usize,
    /// Target type of the decoded column.
    pub(crate) target_type: DataType,
}

/// Cached dictionary page state, decoded native column, and per-filter bitsets
/// for dictionary-level filter evaluation.
pub(in super::super) struct DictEvalState {
    /// Decompressed PLAIN body of the dictionary page kept only while
    /// `Dictionary::decoded` is still `None`, so `DictionaryCtx::get`
    /// takes it without re-decompressing and releases it immediately.
    body: Option<PageBuffer>,
    /// Number of entries in the dictionary page.
    len: usize,
    /// Decoded dictionary values for filter pre-evaluation.
    array: IrColumn,
    /// Bytes charged for the array, excluding any buffer backed by input.
    array_bytes: usize,
    /// Extra allocation held by `body` but not by `array`.
    body_bytes: usize,
    /// Cached masks for static filters.
    cache: HashMap<DictFilterKey, Arc<DictFilterCache>>,
}

fn retained_dictionary_bytes(column: &IrColumn, body: &PageBuffer) -> (usize, bool) {
    fn capacity<T>(values: &Values<T>) -> usize {
        match values {
            Values::Owned(v) => v.capacity() * size_of::<T>(),
            Values::Shared(v) => v.allocation_size(),
        }
    }
    let mut shares_body = false;
    let bytes = match column.data() {
        C::Null => 0,
        C::Boolean(v) | C::UInt8(v) | C::FixedSizeBinary { values: v, .. } => capacity(v),
        C::Int8(v) => capacity(v),
        C::Int16(v) => capacity(v),
        C::Int32(v) | C::YearMonth(v) => capacity(v),
        C::Int64(v) => capacity(v),
        C::UInt16(v) | C::Float16(v) => capacity(v),
        C::UInt32(v) => capacity(v),
        C::UInt64(v) => capacity(v),
        C::Float32(v) => capacity(v),
        C::Float64(v) => capacity(v),
        C::Decimal128(v) => capacity(v),
        C::Decimal256(v) => capacity(v),
        C::DayTime(v) => capacity(v),
        C::MonthDayNano(v) => capacity(v),
        C::Binary { offsets, values } => {
            capacity(values)
                + match offsets {
                    Offsets::I32(v) => capacity(v),
                    Offsets::I64(v) => capacity(v),
                }
        }
        C::View { views, buffers } => {
            let mut bytes = capacity(views) + buffers.capacity() * size_of::<Values<u8>>();
            for v in buffers {
                let data = v.bytes();
                if !data.is_empty() && data.as_ptr() == body.as_ptr() && data.len() == body.len() {
                    if !shares_body {
                        bytes = bytes.saturating_add(body.capacity());
                    }
                    shares_body = true;
                } else {
                    bytes = bytes.saturating_add(capacity(v));
                }
            }
            bytes
        }
        // Column decoders can only produce primitive dictionary values.
        _ => return (usize::MAX, false),
    };
    (bytes.saturating_add(size_of::<IrColumn>()), shares_body)
}

impl DictEvalState {
    pub(in super::super) fn take_body(&mut self) -> Option<(PageBuffer, usize)> {
        let body = self.body.take()?;
        self.body_bytes = 0;
        Some((body, self.len))
    }

    fn bytes_with_next_entry(&self) -> usize {
        self.array_bytes
            .saturating_add(self.body_bytes)
            .saturating_add(
                self.cache
                    .len()
                    .saturating_add(1)
                    .saturating_mul(DictFilterCache::entry_bytes(self.len)),
            )
    }
}

#[inline]
fn is_dict_encoding(code: EncodingCode) -> bool {
    matches!(
        code.known(),
        Some(Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY)
    )
}

/// Returns whether a dictionary-encoded data page has zero matching rows
/// (including nulls) and can be bypassed without decompressing or CRC checks.
fn can_whole_page_skip(nullable: bool, header: &DataHeader, cache: &DictFilterCache) -> bool {
    if cache.match_count > 0 {
        return false;
    }
    if !cache.null_matches || !nullable {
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

/// The 64 bits of `data` starting at bit `at`, zero-padded past the end.
#[inline]
fn read_bits_at(data: &[u8], at: usize) -> u64 {
    let (byte, shift) = (at / 8, at % 8);
    match shift {
        0 => read_u64_le(data, byte),
        s => (read_u64_le(data, byte) >> s) | (read_u64_le(data, byte + 8) << (64 - s)),
    }
}

/// Chunk size for unpacking bit-packed dictionary keys into reusable scratch.
const DICT_KEY_CHUNK: usize = 256;

/// Evaluates `count` non-null dictionary indices against `cache`, checking
/// bounds against `cache.dict_len` and appending `count` result bits to `out`.
fn eval_dense_keys(
    indices: &mut HybridDecoder<'_>,
    count: usize,
    cache: &DictFilterCache,
    scratch_keys: &mut Vec<u32>,
    out: &mut BitBufferBuilder,
) -> Result<()> {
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
                let mut pos = 0;
                while pos < len {
                    let chunk = (len - pos).min(DICT_KEY_CHUNK);
                    scratch_keys.clear();
                    unpack(bit_width, data.data(), offset + pos, chunk, scratch_keys)?;
                    let max_key = scratch_keys.iter().copied().fold(0u32, u32::max);
                    if max_key as usize >= cache.dict_len {
                        return Err(ParquetError::General(format!(
                            "dictionary index {max_key} out of bounds for dictionary of length {}",
                            cache.dict_len
                        )));
                    }
                    if cache.match_count == 0 {
                        out.append_n(chunk, false);
                    } else if let Some(needle) = cache.single_hit {
                        for group in scratch_keys.chunks(64) {
                            let mut word = 0u64;
                            for (bit, &k) in group.iter().enumerate() {
                                word |= u64::from(k == needle) << bit;
                            }
                            out.append_word(word, group.len());
                        }
                    } else {
                        let mask = &cache.mask;
                        for group in scratch_keys.chunks(64) {
                            let mut word = 0u64;
                            for (bit, &k) in group.iter().enumerate() {
                                let i = k as usize;
                                let hit = (mask[i / 64] >> (i % 64)) & 1;
                                word |= hit << bit;
                            }
                            out.append_word(word, group.len());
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

/// Evaluates `n` rows of dictionary indices combined with definition levels,
/// returning the number of non-null indices consumed from `indices`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers to avoid allocations"
)]
fn eval_dict_keys(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    indices: &mut HybridDecoder<'_>,
    n: usize,
    cache: &DictFilterCache,
    scratch_validity: &mut BitBufferBuilder,
    scratch_keys: &mut Vec<u32>,
    scratch_dense: &mut BitBufferBuilder,
    out: &mut BitBufferBuilder,
) -> Result<usize> {
    if !nullable {
        eval_dense_keys(indices, n, cache, scratch_keys, out)?;
        return Ok(n);
    }
    let m = levels.skip_max_runs(n)?;
    if m > 0 {
        eval_dense_keys(indices, m, cache, scratch_keys, out)?;
    }
    let rem = n - m;
    if rem == 0 {
        return Ok(m);
    }
    scratch_validity.truncate(0);
    let nulls = levels.decode_validity(rem, scratch_validity)?;
    let valid = rem - nulls;
    if nulls == 0 {
        eval_dense_keys(indices, rem, cache, scratch_keys, out)?;
        return Ok(m + rem);
    }
    if valid == 0 {
        out.append_n(rem, cache.null_matches);
        return Ok(m);
    }
    scratch_dense.truncate(0);
    eval_dense_keys(indices, valid, cache, scratch_keys, scratch_dense)?;
    let dense_bytes = scratch_dense.as_slice();
    let chunks = BitChunks::new(scratch_validity.as_slice(), 0, rem);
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
            out.append_n(width, cache.null_matches);
        } else {
            let mut dense_bits = read_bits_at(dense_bytes, dense_pos);
            let mut deposited = 0u64;
            let mut avail = v_word;
            while avail != 0 {
                let tz = avail.trailing_zeros();
                deposited |= (dense_bits & 1) << tz;
                dense_bits >>= 1;
                avail &= avail - 1;
            }
            if cache.null_matches {
                deposited |= (!v_word) & low_bits(width as u32);
            }
            out.append_word(deposited, width);
        }
        dense_pos += ones;
    }
    debug_assert_eq!(dense_pos, valid);
    Ok(m + valid)
}

impl<F: ValueDecoder> FlatLeaf<F> {
    /// Loads a dictionary-encoded data page into [`FastPage::DictKeys`]
    /// without decoding the value decoder's own dictionary representation.
    fn load_dict_keys_only(&mut self, header: DataHeader, rows_consumed: usize) -> Result<()> {
        debug_assert!(self.page.is_none() && self.fast_page.is_none());
        let buffer = self.pages.body(&header.body)?;
        // SAFETY: `buffer` moves into `FastPage::DictKeys.buffer` (last
        // field), keeping its heap bytes pinned while `levels` and `indices`
        // borrow it.
        let data: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(buffer.as_slice()) };
        let (mut levels, values_start) = decode_page_levels(&header, data, self.nullable)?;
        let section = rest(data, values_start);
        let mut indices = HybridDecoder::dictionary_indices(section)?;
        let values_consumed = if rows_consumed > 0 {
            let dense = if self.nullable {
                levels.count_max(rows_consumed)?
            } else {
                rows_consumed
            };
            if dense > 0 {
                indices.skip(dense)?;
            }
            dense
        } else {
            0
        };
        let rows_left = header.rows.saturating_sub(rows_consumed);
        self.fast_page = Some(FastPage::DictKeys {
            header,
            levels,
            indices,
            rows_consumed,
            rows_left,
            values_consumed,
            values_start,
            buffer,
        });
        Ok(())
    }

    /// Looks up or computes the [`DictFilterCache`] for `key` on this chunk's
    /// dictionary page, enforcing `dict_budget_bytes`, the large-dictionary /
    /// small-selection guard, and non-lossy dictionary decoding.
    fn get_or_eval_dict_filter(
        &mut self,
        key: &DictFilterKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<Option<Arc<DictFilterCache>>> {
        if self.dictionary.eval_disabled {
            return Ok(None);
        }
        if let Some(eval_state) = &self.dictionary.eval
            && let Some(cached) = eval_state.cache.get(key)
        {
            return Ok(Some(Arc::clone(cached)));
        }

        if self.dictionary.eval.is_none() {
            let Some(header) = self.dictionary.pending.as_ref() else {
                return Ok(None);
            };
            if !matches!(
                known(header.encoding)?,
                Encoding::PLAIN | Encoding::PLAIN_DICTIONARY
            ) {
                return Ok(None);
            }
            let dict_len = header.num_values as usize;
            if dict_len >= 20_000 && active_rows <= 1024 {
                return Ok(None);
            }
            let decompressed_size = self.pages.decompressed_size(&header.body);
            let keep_body = self.dictionary.decoded.is_none();
            let min_body_bytes = if keep_body {
                decompressed_size.unwrap_or(0)
            } else {
                0
            };
            if min_body_bytes.saturating_add(DictFilterCache::entry_bytes(dict_len))
                > dict_budget_bytes
            {
                self.dictionary.eval_disabled = true;
                return Ok(None);
            }

            // Leave the pending header in place until ordinary decode can use
            // it, including when this attempt rejects the opened body.
            let body = self.pages.dictionary_eval_body(&header.body)?;
            let Some((array, None)) = self.values.dictionary_column(&body, dict_len)? else {
                self.dictionary.eval_disabled = true;
                return Ok(None);
            };
            // View arrays can share the dictionary body. Count a decompressed
            // allocation once, and never charge a slice of the existing input.
            let (array_bytes, shares_body) = retained_dictionary_bytes(&array, &body);
            let body_bytes = if keep_body && !shares_body && decompressed_size.is_some() {
                body.capacity()
            } else {
                0
            };
            let state = DictEvalState {
                body: keep_body.then_some(body),
                len: dict_len,
                array: array.into_shared(),
                array_bytes,
                body_bytes,
                cache: HashMap::new(),
            };
            if state.bytes_with_next_entry() > dict_budget_bytes {
                self.dictionary.eval_disabled = true;
                return Ok(None);
            }
            self.dictionary.eval = Some(state);
        }

        let Some(eval_state) = self.dictionary.eval.as_mut() else {
            return Ok(None);
        };
        if eval_state.len >= 20_000 && active_rows <= 1024 {
            return Ok(None);
        }
        if eval_state.bytes_with_next_entry() > dict_budget_bytes {
            return Ok(None);
        }
        let arr = &eval_state.array;
        let buf = if arr.is_empty() {
            BitBufferBuilder::new(0).finish_bitmap()
        } else {
            eval(arr)?
        };
        if buf.len() != arr.len() {
            return Err(ParquetError::General(
                "dictionary predicate returned a mask of the wrong length".into(),
            ));
        }
        let entry = Arc::new(DictFilterCache::from_mask(&buf, null_matches));
        eval_state.cache.insert(key.clone(), Arc::clone(&entry));
        Ok(Some(entry))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal method carrying filter context without extra allocation"
    )]
    pub(super) fn eval_dict_filter_rows(
        &mut self,
        n: usize,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<DictFilterOutcome> {
        let mut n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        if mode == DictEvalMode::MaterializeOutput {
            n = n.min(self.values.max_rows());
        }
        if n == 0 || self.dictionary.eval_disabled {
            return Ok(DictFilterOutcome::Fallback);
        }

        // Verify the current (or next) page is dictionary-encoded before
        // touching or decompressing the dictionary page.
        loop {
            if let Some(fp) = &self.fast_page {
                if fp.rows_left() == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                if !is_dict_encoding(fp.header().encoding) {
                    return Ok(DictFilterOutcome::Fallback);
                }
                break;
            }
            if let Some(page) = self.page.as_mut() {
                if page.rows_left == 0 {
                    self.page = None;
                    continue;
                }
                if F::dictionary_indices_mut(&mut page.values).is_none() {
                    return Ok(DictFilterOutcome::Fallback);
                }
                break;
            }
            let Some(header) = self.next_data_page()? else {
                return Ok(DictFilterOutcome::Fallback);
            };
            if let Some(loc) = header.location
                && loc.first_row_index != self.cursor_row
            {
                return Err(ParquetError::General(format!(
                    "sparse page {} starts at row {}, expected row {}",
                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                )));
            }
            if header.rows == 0 {
                continue;
            }
            let is_dict = is_dict_encoding(header.encoding);
            self.stashed = Some(header);
            if !is_dict {
                return Ok(DictFilterOutcome::Fallback);
            }
            break;
        }

        let Some(cache) =
            self.get_or_eval_dict_filter(key, null_matches, active_rows, dict_budget_bytes, eval)?
        else {
            return Ok(DictFilterOutcome::Fallback);
        };

        let mut out = BitBufferBuilder::new(n);
        let mut done = 0usize;
        let mut materialized = false;
        let mut reserved_for_batch = false;

        while done < n {
            if self.fast_page.is_some() {
                let left = self.fast_page.as_ref().map_or(0, FastPage::rows_left);
                if left == 0 {
                    if let Some(FastPage::Header {
                        count_as_skipped: true,
                        ..
                    }) = self.fast_page.take()
                    {
                        self.pages.record_page_skipped();
                    }
                    continue;
                }
                let enc = self.fast_page.as_ref().expect("checked").header().encoding;
                if !is_dict_encoding(enc) {
                    break;
                }
                match self.fast_page.as_mut().expect("checked") {
                    FastPage::Header {
                        header,
                        rows_consumed,
                        rows_left,
                        count_as_skipped,
                    } => {
                        let can_skip =
                            !materialized && can_whole_page_skip(self.nullable, header, &cache);
                        if can_skip {
                            let k = (n - done).min(*rows_left);
                            out.append_n(k, false);
                            *rows_consumed += k;
                            *rows_left -= k;
                            done += k;
                            self.cursor_row += k as u64;
                            if *rows_left == 0 {
                                let record = *count_as_skipped;
                                self.fast_page = None;
                                if record {
                                    self.pages.record_page_skipped();
                                }
                            }
                            continue;
                        }
                        match mode {
                            DictEvalMode::SkipOnly => break,
                            DictEvalMode::FilterOnly => {
                                let Some(FastPage::Header {
                                    header,
                                    rows_consumed,
                                    ..
                                }) = self.fast_page.take()
                                else {
                                    unreachable!()
                                };
                                self.load_dict_keys_only(header, rows_consumed)?;
                                continue;
                            }
                            DictEvalMode::MaterializeOutput => {
                                if done > 0 && !materialized {
                                    break;
                                }
                                self.materialize_fast_page()?;
                                continue;
                            }
                        }
                    }
                    FastPage::V2Levels {
                        header,
                        levels,
                        rows_consumed,
                        rows_left,
                        ..
                    } => {
                        let can_skip =
                            !materialized && can_whole_page_skip(self.nullable, header, &cache);
                        if can_skip {
                            let k = (n - done).min(*rows_left);
                            out.append_n(k, false);
                            if k == *rows_left {
                                self.fast_page = None;
                            } else {
                                if self.nullable {
                                    levels.skip(k)?;
                                }
                                *rows_consumed += k;
                                *rows_left -= k;
                            }
                            done += k;
                            self.cursor_row += k as u64;
                            continue;
                        }
                        match mode {
                            DictEvalMode::SkipOnly => break,
                            DictEvalMode::FilterOnly => {
                                let Some(FastPage::V2Levels {
                                    header,
                                    rows_consumed,
                                    ..
                                }) = self.fast_page.take()
                                else {
                                    unreachable!()
                                };
                                self.load_dict_keys_only(header, rows_consumed)?;
                                continue;
                            }
                            DictEvalMode::MaterializeOutput => {
                                if done > 0 && !materialized {
                                    break;
                                }
                                self.materialize_fast_page()?;
                                continue;
                            }
                        }
                    }
                    FastPage::DictKeys {
                        levels,
                        indices,
                        rows_consumed,
                        rows_left,
                        values_consumed,
                        ..
                    } => match mode {
                        DictEvalMode::SkipOnly => break,
                        DictEvalMode::MaterializeOutput => {
                            if done > 0 && !materialized {
                                break;
                            }
                            self.materialize_fast_page()?;
                            continue;
                        }
                        DictEvalMode::FilterOnly => {
                            let k = (n - done).min(*rows_left);
                            let valid = eval_dict_keys(
                                self.nullable,
                                levels,
                                indices,
                                k,
                                &cache,
                                &mut self.scratch,
                                &mut self.scratch_keys,
                                &mut self.scratch_dense,
                                &mut out,
                            )?;
                            *rows_consumed += k;
                            *rows_left -= k;
                            *values_consumed += valid;
                            done += k;
                            self.cursor_row += k as u64;
                            if *rows_left == 0 {
                                self.fast_page = None;
                            }
                            continue;
                        }
                    },
                }
            }

            if self.page.is_some() {
                let page_rows = self.page.as_ref().map_or(0, |p| p.rows_left);
                if page_rows == 0 {
                    self.page = None;
                    continue;
                }
                let is_dict_page = self
                    .page
                    .as_mut()
                    .and_then(|p| F::dictionary_indices_mut(&mut p.values))
                    .is_some();
                if !is_dict_page || mode == DictEvalMode::SkipOnly {
                    break;
                }
                self.flush_deferred_value_skips()?;
                match mode {
                    DictEvalMode::SkipOnly => unreachable!(),
                    DictEvalMode::FilterOnly => {
                        let k = (n - done).min(page_rows);
                        let page = self.page.as_mut().expect("checked");
                        let indices = F::dictionary_indices_mut(&mut page.values).expect("checked");
                        eval_dict_keys(
                            self.nullable,
                            &mut page.levels,
                            indices,
                            k,
                            &cache,
                            &mut self.scratch,
                            &mut self.scratch_keys,
                            &mut self.scratch_dense,
                            &mut out,
                        )?;
                        page.rows_left -= k;
                        done += k;
                        self.cursor_row += k as u64;
                        if page.rows_left == 0 {
                            self.page = None;
                        }
                    }
                    DictEvalMode::MaterializeOutput => {
                        if done > 0 && !materialized {
                            break;
                        }
                        if !reserved_for_batch {
                            let reserve = (n - done).min(MAX_RESERVE);
                            self.values.reserve(reserve)?;
                            self.batch.capacity = reserve;
                            reserved_for_batch = true;
                        }
                        let want = (n - done).min(page_rows);
                        let (mut eval_levels, mut eval_indices) = {
                            let page = self.page.as_mut().expect("checked");
                            let indices =
                                F::dictionary_indices_mut(&mut page.values).expect("checked");
                            (page.levels.clone(), indices.clone())
                        };
                        let got = self.read_page(want)?;
                        if got == 0 {
                            break;
                        }
                        eval_dict_keys(
                            self.nullable,
                            &mut eval_levels,
                            &mut eval_indices,
                            got,
                            &cache,
                            &mut self.scratch,
                            &mut self.scratch_keys,
                            &mut self.scratch_dense,
                            &mut out,
                        )?;
                        materialized = true;
                        done += got;
                        self.cursor_row += got as u64;
                        if self.page.as_ref().is_some_and(|p| p.rows_left == 0) {
                            self.page = None;
                        }
                        if got < want {
                            break;
                        }
                    }
                }
                continue;
            }

            let Some(header) = self.next_data_page()? else {
                break;
            };
            if let Some(loc) = header.location
                && loc.first_row_index != self.cursor_row
            {
                return Err(ParquetError::General(format!(
                    "sparse page {} starts at row {}, expected row {}",
                    loc.page_ordinal, loc.first_row_index, self.cursor_row
                )));
            }
            if header.rows == 0 {
                continue;
            }
            if !is_dict_encoding(header.encoding) {
                self.stashed = Some(header);
                break;
            }
            if can_whole_page_skip(self.nullable, &header, &cache) {
                if materialized {
                    self.stashed = Some(header);
                    break;
                }
                if header.rows <= n - done {
                    out.append_n(header.rows, false);
                    done += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.pages.record_page_skipped();
                } else {
                    self.fast_page = Some(FastPage::Header {
                        rows_left: header.rows,
                        header,
                        rows_consumed: 0,
                        count_as_skipped: true,
                    });
                }
                continue;
            }
            match mode {
                DictEvalMode::SkipOnly => {
                    self.stashed = Some(header);
                    break;
                }
                DictEvalMode::FilterOnly => {
                    self.load_dict_keys_only(header, 0)?;
                }
                DictEvalMode::MaterializeOutput => {
                    if done > 0 && !materialized {
                        self.stashed = Some(header);
                        break;
                    }
                    self.load(&header)?;
                }
            }
        }

        if done == 0 {
            return Ok(DictFilterOutcome::Fallback);
        }
        self.rows_left -= done as u64;
        let mask = out.finish_bitmap();
        debug_assert_eq!(mask.len(), done);
        if materialized {
            let (len, nulls) = self.batch.take_ir();
            debug_assert_eq!(len, done);
            let array = self.values.finish_ir(len, nulls)?;
            Ok(DictFilterOutcome::EvaluatedWithArray { array, mask })
        } else {
            Ok(DictFilterOutcome::Evaluated(mask))
        }
    }
}
