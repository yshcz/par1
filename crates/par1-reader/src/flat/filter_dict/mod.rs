//! Dictionary-page mask caching and key-stream filtering for [`FlatLeaf`].
//!
//! Splits filtering into two layers:
//! - **Dictionary cache** ([`DictMaskCache`]): matches a [`ColumnPred`](crate::filter::ColumnPred)
//!   or [`ColumnFilter`](crate::filter::ColumnFilter) once per dictionary page,
//!   caching a packed key-match bitset (`u64` bitset for `<= 64` entries,
//!   general bitmap otherwise) or bypassing whole pages when zero entries match.
//! - **Key-stream scan** ([`scan`]): matches `RLE_DICTIONARY` data pages
//!   directly in [`PageStage::DictKeysOpened`] without building decoded values,
//!   and supports fused select-gather ([`DictFilterMode::Select`]) in one pass.

mod raw_bytes;
mod scan;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::{Bitmap, IrColumn};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::rle::HybridDecoder;

use super::page::{
    DictKeysDecoders, LevelScratch, PageDecoder, PageStage, decode_page_levels,
    validate_sparse_location,
};
use super::{DictFilterMode, FilterStep, FlatLeaf};
use crate::filter::compile::BytesPred;
use crate::page::{DataHeader, PageBuffer, PinnedPage};
use crate::selection::WindowSelection;
use crate::value::bytes::Utf8Policy;
use crate::value::dict_filter::{
    DictCacheKey, DictFilterState, DictMaskCache, DictSelectCtl, can_whole_page_skip,
    is_dict_encoding, retained_dictionary_bytes,
};
use crate::value::extent::{ExtentMask, PageExtent};
use crate::value::{known, rest};
use raw_bytes::match_raw_plain_dict_bytes;
use scan::{match_dict_keys, match_dict_keys_selected};

/// Reusable scratch context for matching a [`PageExtent`] against a page's
/// definition levels and dictionary index stream.
struct DictExtentMatcher<'a> {
    levels: &'a mut LevelScratch,
    cache: &'a DictMaskCache,
    scratch_dense: &'a mut BitBufferBuilder,
    out: &'a mut BitBufferBuilder,
}

impl DictExtentMatcher<'_> {
    /// Evaluates `demand` against `level_dec` and `indices`, appending
    /// `demand.len` match bits to `self.out` and returning the count of
    /// non-null indices consumed. When `peek` is `true`, non-hole demands clone
    /// `level_dec` and `indices` so the caller's cursors remain untouched
    /// (returning `0`).
    fn match_extent(
        &mut self,
        level_dec: &mut LevelDecoder<'static>,
        indices: &mut HybridDecoder<'static>,
        demand: PageExtent<'_>,
        peek: bool,
    ) -> Result<usize> {
        if matches!(demand.mask, ExtentMask::Hole) {
            let skipped = if !peek && !demand.is_page_tail {
                let dense = self.levels.count_valid(level_dec, demand.len)?;
                if dense > 0 {
                    indices.skip(dense)?;
                }
                dense
            } else {
                0
            };
            self.out.append_n(demand.len, false);
            return Ok(skipped);
        }

        let mut cloned;
        let (level_dec, indices) = if peek {
            cloned = (level_dec.clone(), indices.clone());
            (&mut cloned.0, &mut cloned.1)
        } else {
            (level_dec, indices)
        };
        let nullable = self.levels.is_nullable();
        let scratch = self.levels.bits_mut();
        let consumed = match demand.mask {
            ExtentMask::Full => match_dict_keys(
                nullable,
                level_dec,
                indices,
                demand.len,
                self.cache,
                scratch,
                self.scratch_dense,
                self.out,
            )?,
            ExtentMask::Masked { active, dead_tail } => {
                let valid = match_dict_keys_selected(
                    nullable,
                    level_dec,
                    indices,
                    active,
                    self.cache,
                    scratch,
                    self.scratch_dense,
                    self.out,
                )?;
                if dead_tail > 0 {
                    debug_assert!(demand.is_page_tail);
                    self.out.append_n(dead_tail, false);
                }
                valid
            }
            ExtentMask::Hole | ExtentMask::Runs { .. } => unreachable!(),
        };
        Ok(if peek { 0 } else { consumed })
    }
}

impl FlatLeaf {
    /// Returns an untouched `PageStage::Parsed` page header back to
    /// `self.stashed` so `PruneOnly` and trailing `Peek` exits leave page
    /// staging unchanged.
    fn stash_untouched_parsed(&mut self) {
        if self
            .page
            .as_ref()
            .is_some_and(|p| p.rows_consumed == 0 && matches!(p.stage, PageStage::Parsed(_)))
        {
            let PageStage::Parsed(parsed) = self.page.take().expect("checked").stage else {
                unreachable!()
            };
            self.stashed = Some(parsed.header);
        }
    }
    /// Loads a dictionary-encoded data page into [`PageStage::DictKeysOpened`]
    /// without decoding the value decoder's own dictionary representation.
    pub(super) fn load_dict_keys_only(
        &mut self,
        header: DataHeader,
        rows_consumed: usize,
    ) -> Result<()> {
        debug_assert!(self.page.is_none());
        let buffer = self.pages.body(&header.body)?;
        let max_def = self.levels.max_def();
        let mut values_start = 0usize;
        let mut values_consumed = 0usize;
        // SAFETY: `decode_page_levels` and `HybridDecoder::dictionary_indices`
        // store only slices borrowed from `data` within `DictKeysDecoders`,
        // never leaking the `'static` reference.
        let pinned = unsafe {
            PinnedPage::try_new(buffer, |data| {
                let (mut levels, start) = decode_page_levels(&header, data, max_def)?;
                values_start = start;
                let section = rest(data, start);
                let mut indices = HybridDecoder::dictionary_indices(section)?;
                if rows_consumed > 0 {
                    let dense = if max_def > 0 {
                        levels.count_max(rows_consumed)?
                    } else {
                        rows_consumed
                    };
                    if dense > 0 {
                        indices.skip(dense)?;
                    }
                    values_consumed = dense;
                }
                Ok::<_, ParquetError>(DictKeysDecoders { levels, indices })
            })?
        };
        self.page = Some(PageDecoder::dict_keys_opened(
            header,
            pinned,
            rows_consumed,
            values_consumed,
            values_start,
        ));
        Ok(())
    }

    /// Looks up or computes the [`DictMaskCache`] for `key` on this chunk's
    /// dictionary page, enforcing `dict_budget_bytes`, the large-dictionary /
    /// small-selection guard, and non-lossy dictionary decoding.
    ///
    /// When `raw_bytes` is `Some((pred, mode))`, evaluates `PLAIN` byte-array
    /// dictionaries directly over the raw decompressed page without allocating
    /// an [`IrColumn`] or `ViewDictionary`, falling back to materialized
    /// decoding only when `Utf8Replace` encounters invalid UTF-8.
    fn get_or_build_dict_mask(
        &mut self,
        key: &DictCacheKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, Utf8Policy)>,
        match_dict: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<Option<Arc<DictMaskCache>>> {
        if self.dictionary.is_filter_disabled() {
            return Ok(None);
        }
        if let Some(filter_state) = self.dictionary.filter_state()
            && let Some(cached) = filter_state.cache.get(key)
        {
            return Ok(Some(Arc::clone(cached)));
        }

        let skip_large_dict =
            |dict_len: usize| raw_bytes.is_none() && dict_len >= 20_000 && active_rows <= 1024;
        let is_fresh = self.dictionary.filter_state().is_none();
        let reject_fresh = |dict: &mut crate::value::Dictionary, disable: bool| {
            if is_fresh || disable {
                dict.clear_filter_state(disable);
            }
        };
        let mut transient_body: Option<PageBuffer> = None;

        // 1. Seed `DictFilterState` from the dictionary page header if absent,
        // leaving the header intact for ordinary decode even when rejected.
        if is_fresh {
            let Some(header) = self.dictionary.header() else {
                return Ok(None);
            };
            if !matches!(
                known(header.encoding)?,
                Encoding::PLAIN | Encoding::PLAIN_DICTIONARY
            ) {
                return Ok(None);
            }
            let dict_len = header.num_values as usize;
            if skip_large_dict(dict_len) {
                return Ok(None);
            }
            let decompressed_size = self.pages.decompressed_size(&header.body);
            let keep_body = !self.dictionary.is_decoded();
            let min_body_bytes = if keep_body {
                decompressed_size.unwrap_or(0)
            } else {
                0
            };
            if min_body_bytes.saturating_add(DictMaskCache::entry_bytes(dict_len))
                > dict_budget_bytes
            {
                self.dictionary.clear_filter_state(true);
                return Ok(None);
            }
            let body = self.pages.unpooled_body(&header.body)?;
            let body_bytes = if keep_body && decompressed_size.is_some() {
                body.capacity()
            } else {
                0
            };
            let stored_body = if keep_body {
                Some(body)
            } else {
                transient_body = Some(body);
                None
            };
            self.dictionary.set_filter_state(DictFilterState {
                body: stored_body,
                len: dict_len,
                array: None,
                array_bytes: 0,
                body_bytes,
                cache: HashMap::new(),
            });
        }

        // 2. Evaluate raw `PLAIN` byte-array dictionary entries when `array`
        // has not been materialized yet.
        if let Some((pred, utf8_mode)) = raw_bytes
            && self
                .dictionary
                .filter_state()
                .is_some_and(|s| s.array.is_none())
        {
            let filter_state = self.dictionary.filter_state().expect("checked");
            if !is_fresh && filter_state.bytes_with_next_entry() > dict_budget_bytes {
                return Ok(None);
            }
            let dict_len = filter_state.len;
            if transient_body.is_none() && filter_state.body.is_none() {
                let Some(header) = self.dictionary.header() else {
                    return Ok(None);
                };
                transient_body = Some(self.pages.unpooled_body(&header.body)?);
            }
            let body_ref = transient_body
                .as_ref()
                .or_else(|| {
                    self.dictionary
                        .filter_state()
                        .expect("checked")
                        .body
                        .as_ref()
                })
                .expect("checked");
            let raw_res = match_raw_plain_dict_bytes(
                body_ref.as_slice(),
                dict_len,
                pred,
                utf8_mode,
                null_matches,
            );
            let raw_cache = match raw_res {
                Ok(cache) => cache,
                Err(err) => {
                    reject_fresh(&mut self.dictionary, false);
                    return Err(err);
                }
            };
            if let Some(cache) = raw_cache {
                let filter_state = self.dictionary.filter_state_mut().expect("checked");
                if filter_state.bytes_with_next_entry() > dict_budget_bytes {
                    reject_fresh(&mut self.dictionary, is_fresh);
                    return Ok(None);
                }
                let entry = Arc::new(cache);
                filter_state.cache.insert(key.clone(), Arc::clone(&entry));
                return Ok(Some(entry));
            }
        }

        // 3. Materialize `DictFilterState.array` when absent. View arrays can
        // share the dictionary body; count a decompressed allocation once, and
        // never charge a slice of the existing input.
        if self
            .dictionary
            .filter_state()
            .is_some_and(|s| s.array.is_none())
        {
            let dict_len = self.dictionary.filter_state().expect("checked").len;
            if skip_large_dict(dict_len) {
                reject_fresh(&mut self.dictionary, false);
                return Ok(None);
            }
            if transient_body.is_none()
                && self
                    .dictionary
                    .filter_state()
                    .expect("checked")
                    .body
                    .is_none()
            {
                let Some(header) = self.dictionary.header() else {
                    return Ok(None);
                };
                transient_body = Some(self.pages.unpooled_body(&header.body)?);
            }
            let (array, array_bytes, shares_body) = {
                let body_ref = transient_body
                    .as_ref()
                    .or_else(|| {
                        self.dictionary
                            .filter_state()
                            .expect("checked")
                            .body
                            .as_ref()
                    })
                    .expect("checked");
                match self.values.dictionary_column(body_ref, dict_len) {
                    Ok(Some((array, None))) => {
                        let (array_bytes, shares_body) =
                            retained_dictionary_bytes(&array, body_ref);
                        (array, array_bytes, shares_body)
                    }
                    Ok(_) => {
                        reject_fresh(&mut self.dictionary, true);
                        return Ok(None);
                    }
                    Err(err) => {
                        reject_fresh(&mut self.dictionary, false);
                        return Err(err);
                    }
                }
            };
            let filter_state = self.dictionary.filter_state_mut().expect("checked");
            let new_body_bytes = if filter_state.body.is_some() && !shares_body {
                filter_state.body_bytes
            } else {
                0
            };
            if filter_state.projected_bytes_with_array(array_bytes, new_body_bytes)
                > dict_budget_bytes
            {
                reject_fresh(&mut self.dictionary, is_fresh);
                return Ok(None);
            }
            filter_state.array = Some(array);
            filter_state.array_bytes = array_bytes;
            filter_state.body_bytes = new_body_bytes;
        }

        // 4. Evaluate the predicate against the materialized dictionary array.
        let Some(filter_state) = self.dictionary.filter_state_mut() else {
            return Ok(None);
        };
        if skip_large_dict(filter_state.len) {
            return Ok(None);
        }
        if filter_state.bytes_with_next_entry() > dict_budget_bytes {
            return Ok(None);
        }
        let arr = filter_state
            .array
            .as_ref()
            .expect("dictionary array materialized above");
        let buf = if arr.is_empty() {
            BitBufferBuilder::new(0).finish_bitmap()
        } else {
            match_dict(arr)?
        };
        if buf.len() != arr.len() {
            return Err(ParquetError::general(
                "dictionary predicate returned a mask of the wrong length",
            ));
        }
        let entry = Arc::new(DictMaskCache::from_mask(&buf, null_matches));
        filter_state.cache.insert(key.clone(), Arc::clone(&entry));
        Ok(Some(entry))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal dictionary filter entry point with optional raw byte predicate fast path"
    )]
    pub(super) fn filter_dict_rows(
        &mut self,
        sel: &WindowSelection,
        mode: DictFilterMode,
        key: &DictCacheKey,
        null_matches: bool,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, Utf8Policy)>,
        match_dict: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<FilterStep> {
        let mode = if mode == DictFilterMode::Select && !self.values.supports_dict_select() {
            DictFilterMode::Peek
        } else {
            mode
        };
        let n = self.rows.clamp(sel.len());
        let n = if mode == DictFilterMode::Select {
            n.min(self.values.max_rows())
        } else {
            n
        };
        if n == 0 || self.dictionary.is_filter_disabled() {
            return Ok(FilterStep::Fallback);
        }
        let active_rows = sel.selected_count();
        let sel_view = sel.as_view().subslice(0, n);

        // Verify the current (or next) page is dictionary-encoded before
        // touching or decompressing the dictionary page.
        loop {
            if self.retire_page_if_empty()? {
                continue;
            }
            if let Some(page) = self.page.as_mut() {
                if let Some(header) = page.unmaterialized_header() {
                    if !is_dict_encoding(header.encoding) {
                        return Ok(FilterStep::Fallback);
                    }
                    break;
                }
                if let Some(data) = page.as_materialized_mut() {
                    if self
                        .values
                        .dictionary_indices_mut(data.values_mut())
                        .is_none()
                    {
                        return Ok(FilterStep::Fallback);
                    }
                    break;
                }
            }
            let Some(header) = self.next_data_page()? else {
                return Ok(FilterStep::Fallback);
            };
            validate_sparse_location(&header, self.rows.cursor)?;
            if header.rows == 0 {
                continue;
            }
            let is_dict = is_dict_encoding(header.encoding);
            self.stashed = Some(header);
            if !is_dict {
                return Ok(FilterStep::Fallback);
            }
            break;
        }

        let Some(cache) = self.get_or_build_dict_mask(
            key,
            null_matches,
            active_rows,
            dict_budget_bytes,
            raw_bytes,
            match_dict,
        )?
        else {
            return Ok(FilterStep::Fallback);
        };

        let mut out = BitBufferBuilder::new(n);
        let mut done = 0usize;

        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }
            if self.page.is_none() {
                let Some(header) = self.next_data_page()? else {
                    break;
                };
                validate_sparse_location(&header, self.rows.cursor)?;
                if header.rows == 0 {
                    continue;
                }
                if !is_dict_encoding(header.encoding) {
                    self.stashed = Some(header);
                    break;
                }
                self.page = Some(PageDecoder::parsed(header, 0, true));
                continue;
            }
            if self
                .page
                .as_ref()
                .and_then(PageDecoder::unmaterialized_header)
                .is_some_and(|h| !is_dict_encoding(h.encoding))
            {
                break;
            }

            let page_rows = self.page.as_ref().expect("checked").rows_left();
            let k = (n - done).min(page_rows);
            match &self.page.as_ref().expect("checked").stage {
                PageStage::Parsed(_) | PageStage::LevelsOpened(_) => {
                    let page = self.page.as_mut().expect("checked");
                    let header = page.unmaterialized_header().expect("checked");
                    let skip_for_sel = mode == DictFilterMode::Consume
                        && PageExtent::classify(sel_view, done, k, k == page_rows, false, true)
                            .is_hole();
                    if can_whole_page_skip(self.levels.is_nullable(), header, &cache)
                        || skip_for_sel
                    {
                        out.append_n(k, false);
                        if let PageStage::LevelsOpened(p) = &mut page.stage
                            && k < page_rows
                            && self.levels.is_nullable()
                        {
                            p.levels.get_mut().skip(k)?;
                        }
                        self.advance_open_page(k)?;
                        done += k;
                        continue;
                    }
                    match mode {
                        DictFilterMode::PruneOnly => {
                            self.stash_untouched_parsed();
                            break;
                        }
                        DictFilterMode::Peek if done > 0 => {
                            self.stash_untouched_parsed();
                            break;
                        }
                        DictFilterMode::Consume | DictFilterMode::Peek => {
                            let page = self.page.take().expect("checked");
                            let rows_consumed = page.rows_consumed;
                            let header = match page.stage {
                                PageStage::Parsed(p) => p.header,
                                PageStage::LevelsOpened(p) => p.header,
                                _ => unreachable!(),
                            };
                            self.load_dict_keys_only(header, rows_consumed)?;
                        }
                        DictFilterMode::Select => {
                            self.materialize_page()?;
                        }
                    }
                }
                PageStage::Decompressing(_) => break,
                PageStage::DictKeysOpened(_) | PageStage::Materialized(_) => match mode {
                    DictFilterMode::PruneOnly => break,
                    DictFilterMode::Peek if done > 0 => break,
                    DictFilterMode::Select => {
                        let Self {
                            page,
                            values,
                            levels,
                            scratch_keys,
                            batch,
                            ..
                        } = self;
                        let PageStage::Materialized(data) =
                            &mut page.as_mut().expect("checked").stage
                        else {
                            self.materialize_page()?;
                            continue;
                        };
                        if data.split_dict_indices_mut(values.as_mut()).is_none() {
                            break;
                        }
                        data.flush_skips(values.as_mut())?;
                        let handled = {
                            let decoders = data.pinned.get_mut();
                            let nullable = levels.is_nullable();
                            let mut ctx = DictSelectCtl {
                                nullable,
                                levels: &mut decoders.levels,
                                rows: k,
                                cache: &cache,
                                scratch_validity: levels.bits_mut(),
                                scratch_keys,
                                out_mask: &mut out,
                                batch,
                            };
                            values.select_matching_dict_page(decoders.values.as_mut(), &mut ctx)?
                        };
                        if !handled {
                            break;
                        }
                        self.advance_open_page(k)?;
                        done += k;
                    }
                    DictFilterMode::Peek | DictFilterMode::Consume => {
                        let peek = mode == DictFilterMode::Peek;
                        let demand =
                            PageExtent::classify(sel_view, done, k, k == page_rows, false, true);
                        let Self {
                            page,
                            values,
                            levels,
                            scratch_dense,
                            ..
                        } = self;
                        let mut matcher = DictExtentMatcher {
                            levels,
                            cache: &cache,
                            scratch_dense,
                            out: &mut out,
                        };
                        match &mut page.as_mut().expect("checked").stage {
                            PageStage::DictKeysOpened(dk) => {
                                let (level_dec, indices, consumed) = dk.split_mut();
                                *consumed +=
                                    matcher.match_extent(level_dec, indices, demand, peek)?;
                            }
                            PageStage::Materialized(data) => {
                                let decoder = values.as_mut();
                                if data.split_dict_indices_mut(decoder).is_none() {
                                    break;
                                }
                                data.flush_skips(decoder)?;
                                let (level_dec, indices) =
                                    data.split_dict_indices_mut(decoder).expect("checked");
                                matcher.match_extent(level_dec, indices, demand, peek)?;
                            }
                            _ => unreachable!(),
                        }
                        if peek {
                            let mask = out.finish_bitmap();
                            debug_assert_eq!(mask.len(), k);
                            return Ok(FilterStep::Peeked(mask));
                        }
                        self.advance_open_page(k)?;
                        done += k;
                    }
                },
            }
        }

        if done == 0 {
            return Ok(FilterStep::Fallback);
        }
        let mask = out.finish_bitmap();
        debug_assert_eq!(mask.len(), done);
        if mode == DictFilterMode::Select {
            let (len, nulls) = self.batch.take_ir();
            debug_assert_eq!(len, mask.count_set());
            let array = self.values.finish_ir(nulls)?;
            debug_assert_eq!(array.len(), len);
            return Ok(FilterStep::Selected {
                values: Box::new(array),
                mask,
            });
        }
        Ok(FilterStep::Consumed(mask))
    }
}
