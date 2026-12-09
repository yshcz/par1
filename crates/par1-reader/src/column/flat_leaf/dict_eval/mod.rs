//! Dictionary-level predicate evaluation and caching for [`FlatLeaf`].
//!
//! Splits evaluation into two layers:
//! - `cache` ([`DictFilterCache`]): evaluates a [`ColumnPredicate`](crate::filter::ColumnPredicate)
//!   once per dictionary page, caching a key-match mask (`u64` bitset for
//!   `<= 64` entries, general bitmap otherwise) or a whole-page skip verdict
//!   when zero dictionary entries match.
//! - `scan`: evaluates `RLE_DICTIONARY` data pages directly in
//!   [`PageStage::DictKeysOpened`] without building decoded values—skipping
//!   whole pages on zero matches, using a zero-unpack 64-bit `BitChunks` fast
//!   path for 1-bit boolean dictionaries, and fusing bitpack unpack + bounds +
//!   predicate matching for wider keys. Also supports `FilterAndOutput` by
//!   gathering only surviving keys in the same pass.

mod cache;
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
use par1_kernel::rle::HybridDecoder;

use super::super::page::{DataHeader, PinnedPage};
use super::super::value::{known, rest};
use super::FlatLeaf;
use super::demand::{PageDemand, PageMask};
use super::page_decoder::{
    DictKeysDecoders, PageDecoder, PageStage, decode_page_levels, validate_sparse_location,
};
use crate::filter::compile::BytesPred;
use crate::selection::WindowSelection;
use cache::{DictFilterCache, can_whole_page_skip, is_dict_encoding, retained_dictionary_bytes};
use raw_bytes::eval_raw_plain_dict_bytes;
use scan::{eval_dict_keys, eval_dict_keys_selected};

pub(in super::super) use cache::DictEvalState;
pub(crate) use cache::{DictEvalMode, DictFilterKey, DictFilterOutcome};
pub(crate) use raw_bytes::RawDictBytesMode;
pub(super) use scan::deposit_dense_bits;
pub(in super::super) use scan::{DictLookup, DictSelectCtx, eval_select_dict_rows};

impl FlatLeaf {
    /// Loads a dictionary-encoded data page into [`PageStage::DictKeysOpened`]
    /// without decoding the value decoder's own dictionary representation.
    pub(super) fn load_dict_keys_only(
        &mut self,
        header: DataHeader,
        rows_consumed: usize,
    ) -> Result<()> {
        debug_assert!(self.page.is_none());
        let buffer = self.pages.body(&header.body)?;
        let max_def = self.max_def;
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

    /// Looks up or computes the [`DictFilterCache`] for `key` on this chunk's
    /// dictionary page, enforcing `dict_budget_bytes`, the large-dictionary /
    /// small-selection guard, and non-lossy dictionary decoding.
    ///
    /// When `raw_bytes` is `Some((pred, mode))`, evaluates `PLAIN` byte-array
    /// dictionaries directly over the raw decompressed page without allocating
    /// an [`IrColumn`] or `ViewDictionary`, falling back to materialized
    /// decoding only when `Utf8Replace` encounters invalid UTF-8.
    fn get_or_eval_dict_filter(
        &mut self,
        key: &DictFilterKey,
        null_matches: bool,
        active_rows: usize,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, RawDictBytesMode)>,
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
            if raw_bytes.is_none() && dict_len >= 20_000 && active_rows <= 1024 {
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

            if let Some((pred, utf8_mode)) = raw_bytes
                && let Some(cache) = eval_raw_plain_dict_bytes(
                    body.as_slice(),
                    dict_len,
                    pred,
                    utf8_mode,
                    null_matches,
                )?
            {
                let body_bytes = if keep_body && decompressed_size.is_some() {
                    body.capacity()
                } else {
                    0
                };
                let mut state = DictEvalState {
                    body: keep_body.then_some(body),
                    len: dict_len,
                    array: None,
                    array_bytes: 0,
                    body_bytes,
                    cache: HashMap::new(),
                };
                if state.bytes_with_next_entry() > dict_budget_bytes {
                    self.dictionary.eval_disabled = true;
                    return Ok(None);
                }
                let entry = Arc::new(cache);
                state.cache.insert(key.clone(), Arc::clone(&entry));
                self.dictionary.eval = Some(state);
                return Ok(Some(entry));
            }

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
                array: Some(array.into_shared()),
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

        // Fast path when `DictEvalState` already exists (e.g. second predicate
        // on the same dictionary) and `array` has not been materialized yet.
        if let Some((pred, utf8_mode)) = raw_bytes {
            let need_raw = self
                .dictionary
                .eval
                .as_ref()
                .is_some_and(|s| s.array.is_none());
            if need_raw {
                let eval_state = self.dictionary.eval.as_ref().expect("checked");
                if eval_state.bytes_with_next_entry() > dict_budget_bytes {
                    return Ok(None);
                }
                let dict_len = eval_state.len;
                let raw_cache = if let Some(body) = eval_state.body.as_ref() {
                    eval_raw_plain_dict_bytes(
                        body.as_slice(),
                        dict_len,
                        pred,
                        utf8_mode,
                        null_matches,
                    )?
                } else if let Some(header) = self.dictionary.pending.as_ref() {
                    let body = self.pages.dictionary_eval_body(&header.body)?;
                    eval_raw_plain_dict_bytes(
                        body.as_slice(),
                        dict_len,
                        pred,
                        utf8_mode,
                        null_matches,
                    )?
                } else {
                    return Ok(None);
                };
                if let Some(cache) = raw_cache {
                    let entry = Arc::new(cache);
                    let eval_state = self.dictionary.eval.as_mut().expect("checked");
                    eval_state.cache.insert(key.clone(), Arc::clone(&entry));
                    return Ok(Some(entry));
                }
            }
        }

        // Lazily materialize `DictEvalState.array` if an earlier raw-bytes
        // filter created `DictEvalState` with `array: None`.
        if self
            .dictionary
            .eval
            .as_ref()
            .is_some_and(|s| s.array.is_none())
        {
            let dict_len = self.dictionary.eval.as_ref().expect("checked").len;
            if raw_bytes.is_none() && dict_len >= 20_000 && active_rows <= 1024 {
                return Ok(None);
            }
            let transient_body = if self
                .dictionary
                .eval
                .as_ref()
                .expect("checked")
                .body
                .is_none()
            {
                let Some(header) = self.dictionary.pending.as_ref() else {
                    return Ok(None);
                };
                Some(self.pages.dictionary_eval_body(&header.body)?)
            } else {
                None
            };
            let (array_opt, array_bytes, shares_body) = {
                let body_ref = match &transient_body {
                    Some(b) => b,
                    None => self
                        .dictionary
                        .eval
                        .as_ref()
                        .expect("checked")
                        .body
                        .as_ref()
                        .expect("checked"),
                };
                let Some((array, None)) = self.values.dictionary_column(body_ref, dict_len)? else {
                    self.dictionary.eval_disabled = true;
                    return Ok(None);
                };
                let (array_bytes, shares_body) = retained_dictionary_bytes(&array, body_ref);
                (array.into_shared(), array_bytes, shares_body)
            };
            let eval_state = self.dictionary.eval.as_mut().expect("checked");
            let new_body_bytes = if eval_state.body.is_some() && !shares_body {
                eval_state.body_bytes
            } else {
                0
            };
            let projected_bytes = array_bytes.saturating_add(new_body_bytes).saturating_add(
                eval_state
                    .cache
                    .len()
                    .saturating_add(1)
                    .saturating_mul(DictFilterCache::entry_bytes(eval_state.len)),
            );
            if projected_bytes > dict_budget_bytes {
                return Ok(None);
            }
            eval_state.array = Some(array_opt);
            eval_state.array_bytes = array_bytes;
            eval_state.body_bytes = new_body_bytes;
        }

        let Some(eval_state) = self.dictionary.eval.as_mut() else {
            return Ok(None);
        };
        if raw_bytes.is_none() && eval_state.len >= 20_000 && active_rows <= 1024 {
            return Ok(None);
        }
        if eval_state.bytes_with_next_entry() > dict_budget_bytes {
            return Ok(None);
        }
        let arr = eval_state
            .array
            .as_ref()
            .expect("dictionary array materialized above");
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
        reason = "internal dictionary filter entry point with optional raw byte predicate fast path"
    )]
    pub(super) fn eval_dict_filter_rows(
        &mut self,
        sel: &WindowSelection,
        mode: DictEvalMode,
        key: &DictFilterKey,
        null_matches: bool,
        dict_budget_bytes: usize,
        raw_bytes: Option<(&BytesPred, RawDictBytesMode)>,
        eval: &mut dyn FnMut(&IrColumn) -> Result<Bitmap>,
    ) -> Result<DictFilterOutcome> {
        let mode = if mode == DictEvalMode::Select && !self.values.supports_dict_select() {
            DictEvalMode::PeekMask
        } else {
            mode
        };
        let n = sel
            .len()
            .min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let n = if mode == DictEvalMode::Select {
            n.min(self.values.max_rows())
        } else {
            n
        };
        if n == 0 || self.dictionary.eval_disabled {
            return Ok(DictFilterOutcome::Fallback);
        }
        let active_rows = sel.selected_count();
        let sel_mask = sel.as_mask_slice().map(|m| m.subslice(0, n));

        // Verify the current (or next) page is dictionary-encoded before
        // touching or decompressing the dictionary page.
        loop {
            if self.retire_page_if_empty()? {
                continue;
            }
            if let Some(page) = self.page.as_mut() {
                if let Some(header) = page.unmaterialized_header() {
                    if !is_dict_encoding(header.encoding) {
                        return Ok(DictFilterOutcome::Fallback);
                    }
                    break;
                }
                if let Some(data) = page.as_materialized_mut() {
                    if self
                        .values
                        .dictionary_indices_mut(data.values_mut())
                        .is_none()
                    {
                        return Ok(DictFilterOutcome::Fallback);
                    }
                    break;
                }
            }
            let Some(header) = self.next_data_page()? else {
                return Ok(DictFilterOutcome::Fallback);
            };
            validate_sparse_location(&header, self.cursor_row)?;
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

        let Some(cache) = self.get_or_eval_dict_filter(
            key,
            null_matches,
            active_rows,
            dict_budget_bytes,
            raw_bytes,
            eval,
        )?
        else {
            return Ok(DictFilterOutcome::Fallback);
        };

        let mut out = BitBufferBuilder::new(n);
        let mut done = 0usize;

        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }

            if let Some(header) = self
                .page
                .as_ref()
                .and_then(PageDecoder::unmaterialized_header)
                && !is_dict_encoding(header.encoding)
            {
                break;
            }

            if let Some(page) = self.page.as_mut() {
                let page_rows = page.rows_left();
                match &mut page.stage {
                    PageStage::Parsed { .. } | PageStage::LevelsOpened { .. } => {
                        let header = page.unmaterialized_header().expect("checked");
                        let k = (n - done).min(page_rows);
                        let skip_for_sel = mode == DictEvalMode::FilterOnly
                            && PageDemand::for_window(
                                sel_mask,
                                done,
                                k,
                                k == page_rows,
                                false,
                                true,
                            )
                            .is_empty();
                        if can_whole_page_skip(self.max_def > 0, header, &cache) || skip_for_sel {
                            out.append_n(k, false);
                            if let PageStage::LevelsOpened { levels, .. } = &mut page.stage
                                && k < page_rows
                                && self.max_def > 0
                            {
                                levels.get_mut().skip(k)?;
                            }
                            page.advance(k);
                            done += k;
                            self.cursor_row += k as u64;
                            self.retire_page_if_empty()?;
                            continue;
                        }
                        match mode {
                            DictEvalMode::SkipOnly => break,
                            DictEvalMode::PeekMask if done > 0 => break,
                            DictEvalMode::FilterOnly | DictEvalMode::PeekMask => {
                                let page = self.page.take().expect("checked");
                                let rows_consumed = page.rows_consumed;
                                let (PageStage::Parsed { header, .. }
                                | PageStage::LevelsOpened { header, .. }) = page.stage
                                else {
                                    unreachable!()
                                };
                                self.load_dict_keys_only(header, rows_consumed)?;
                                continue;
                            }
                            DictEvalMode::Select => {
                                self.materialize_page()?;
                                continue;
                            }
                        }
                    }
                    PageStage::DictKeysOpened {
                        pinned,
                        values_consumed,
                        ..
                    } => match mode {
                        DictEvalMode::SkipOnly => break,
                        DictEvalMode::PeekMask => {
                            if done > 0 {
                                break;
                            }
                            let k = n.min(page_rows);
                            let demand =
                                PageDemand::for_window(sel_mask, 0, k, k == page_rows, false, true);
                            match demand.mask {
                                PageMask::Empty => out.append_n(k, false),
                                PageMask::All => {
                                    let dk = pinned.get_mut();
                                    let mut eval_levels = dk.levels.clone();
                                    let mut eval_indices = dk.indices.clone();
                                    eval_dict_keys(
                                        self.max_def > 0,
                                        &mut eval_levels,
                                        &mut eval_indices,
                                        k,
                                        &cache,
                                        &mut self.scratch,
                                        &mut self.scratch_dense,
                                        &mut out,
                                    )?;
                                }
                                PageMask::Narrowed { active, dead_tail } => {
                                    let dk = pinned.get_mut();
                                    let mut eval_levels = dk.levels.clone();
                                    let mut eval_indices = dk.indices.clone();
                                    eval_dict_keys_selected(
                                        self.max_def > 0,
                                        &mut eval_levels,
                                        &mut eval_indices,
                                        active,
                                        &cache,
                                        &mut self.scratch,
                                        &mut self.scratch_dense,
                                        &mut out,
                                    )?;
                                    if dead_tail > 0 {
                                        out.append_n(dead_tail, false);
                                    }
                                }
                                PageMask::Clustered { .. } => unreachable!(),
                            }
                            let mask = out.finish_bitmap();
                            debug_assert_eq!(mask.len(), k);
                            return Ok(DictFilterOutcome::Peeked(mask));
                        }
                        DictEvalMode::Select => {
                            self.materialize_page()?;
                            continue;
                        }
                        DictEvalMode::FilterOnly => {
                            let k = (n - done).min(page_rows);
                            let demand = PageDemand::for_window(
                                sel_mask,
                                done,
                                k,
                                k == page_rows,
                                false,
                                true,
                            );
                            let dk = pinned.get_mut();
                            match demand.mask {
                                PageMask::Empty => {
                                    if !demand.is_page_tail {
                                        let dense = if self.max_def > 0 {
                                            dk.levels.count_max(k)?
                                        } else {
                                            k
                                        };
                                        if dense > 0 {
                                            dk.indices.skip(dense)?;
                                            *values_consumed += dense;
                                        }
                                    }
                                    out.append_n(k, false);
                                }
                                PageMask::All => {
                                    let valid = eval_dict_keys(
                                        self.max_def > 0,
                                        &mut dk.levels,
                                        &mut dk.indices,
                                        k,
                                        &cache,
                                        &mut self.scratch,
                                        &mut self.scratch_dense,
                                        &mut out,
                                    )?;
                                    *values_consumed += valid;
                                }
                                PageMask::Narrowed { active, dead_tail } => {
                                    let valid = eval_dict_keys_selected(
                                        self.max_def > 0,
                                        &mut dk.levels,
                                        &mut dk.indices,
                                        active,
                                        &cache,
                                        &mut self.scratch,
                                        &mut self.scratch_dense,
                                        &mut out,
                                    )?;
                                    *values_consumed += valid;
                                    if dead_tail > 0 {
                                        out.append_n(dead_tail, false);
                                        if !demand.is_page_tail {
                                            let dense_tail = if self.max_def > 0 {
                                                dk.levels.count_max(dead_tail)?
                                            } else {
                                                dead_tail
                                            };
                                            if dense_tail > 0 {
                                                dk.indices.skip(dense_tail)?;
                                                *values_consumed += dense_tail;
                                            }
                                        }
                                    }
                                }
                                PageMask::Clustered { .. } => unreachable!(),
                            }
                            page.advance(k);
                            done += k;
                            self.cursor_row += k as u64;
                            self.retire_page_if_empty()?;
                            continue;
                        }
                    },
                    PageStage::Decompressing { .. } => break,
                    PageStage::Materialized(data) => {
                        let is_dict_page = self
                            .values
                            .dictionary_indices_mut(data.values_mut())
                            .is_some();
                        if !is_dict_page || mode == DictEvalMode::SkipOnly {
                            break;
                        }
                        self.flush_deferred_value_skips()?;
                        match mode {
                            DictEvalMode::SkipOnly => unreachable!(),
                            DictEvalMode::PeekMask => {
                                if done > 0 {
                                    break;
                                }
                                let k = n.min(page_rows);
                                let demand = PageDemand::for_window(
                                    sel_mask,
                                    0,
                                    k,
                                    k == page_rows,
                                    false,
                                    true,
                                );
                                match demand.mask {
                                    PageMask::Empty => out.append_n(k, false),
                                    PageMask::All | PageMask::Narrowed { .. } => {
                                        let (mut eval_levels, mut eval_indices) = {
                                            let data = self
                                                .page
                                                .as_mut()
                                                .and_then(PageDecoder::as_materialized_mut)
                                                .expect("checked");
                                            let decoders = data.pinned.get_mut();
                                            let indices = self
                                                .values
                                                .dictionary_indices_mut(decoders.values.as_mut())
                                                .expect("checked");
                                            (decoders.levels.clone(), indices.clone())
                                        };
                                        match demand.mask {
                                            PageMask::All => {
                                                eval_dict_keys(
                                                    self.max_def > 0,
                                                    &mut eval_levels,
                                                    &mut eval_indices,
                                                    k,
                                                    &cache,
                                                    &mut self.scratch,
                                                    &mut self.scratch_dense,
                                                    &mut out,
                                                )?;
                                            }
                                            PageMask::Narrowed { active, dead_tail } => {
                                                eval_dict_keys_selected(
                                                    self.max_def > 0,
                                                    &mut eval_levels,
                                                    &mut eval_indices,
                                                    active,
                                                    &cache,
                                                    &mut self.scratch,
                                                    &mut self.scratch_dense,
                                                    &mut out,
                                                )?;
                                                if dead_tail > 0 {
                                                    out.append_n(dead_tail, false);
                                                }
                                            }
                                            _ => unreachable!(),
                                        }
                                    }
                                    PageMask::Clustered { .. } => unreachable!(),
                                }
                                let mask = out.finish_bitmap();
                                debug_assert_eq!(mask.len(), k);
                                return Ok(DictFilterOutcome::Peeked(mask));
                            }
                            DictEvalMode::FilterOnly => {
                                let k = (n - done).min(page_rows);
                                let demand = PageDemand::for_window(
                                    sel_mask,
                                    done,
                                    k,
                                    k == page_rows,
                                    false,
                                    true,
                                );
                                let page = self.page.as_mut().expect("checked");
                                let decoders = page
                                    .as_materialized_mut()
                                    .expect("checked")
                                    .pinned
                                    .get_mut();
                                let indices = self
                                    .values
                                    .dictionary_indices_mut(decoders.values.as_mut())
                                    .expect("checked");
                                match demand.mask {
                                    PageMask::Empty => {
                                        if !demand.is_page_tail {
                                            let dense = if self.max_def > 0 {
                                                decoders.levels.count_max(k)?
                                            } else {
                                                k
                                            };
                                            if dense > 0 {
                                                indices.skip(dense)?;
                                            }
                                        }
                                        out.append_n(k, false);
                                    }
                                    PageMask::All => {
                                        eval_dict_keys(
                                            self.max_def > 0,
                                            &mut decoders.levels,
                                            indices,
                                            k,
                                            &cache,
                                            &mut self.scratch,
                                            &mut self.scratch_dense,
                                            &mut out,
                                        )?;
                                    }
                                    PageMask::Narrowed { active, dead_tail } => {
                                        eval_dict_keys_selected(
                                            self.max_def > 0,
                                            &mut decoders.levels,
                                            indices,
                                            active,
                                            &cache,
                                            &mut self.scratch,
                                            &mut self.scratch_dense,
                                            &mut out,
                                        )?;
                                        if dead_tail > 0 {
                                            out.append_n(dead_tail, false);
                                            if !demand.is_page_tail {
                                                let dense_tail = if self.max_def > 0 {
                                                    decoders.levels.count_max(dead_tail)?
                                                } else {
                                                    dead_tail
                                                };
                                                if dense_tail > 0 {
                                                    indices.skip(dense_tail)?;
                                                }
                                            }
                                        }
                                    }
                                    PageMask::Clustered { .. } => unreachable!(),
                                }
                                page.advance(k);
                                done += k;
                                self.cursor_row += k as u64;
                                self.retire_page_if_empty()?;
                            }
                            DictEvalMode::Select => {
                                let k = (n - done).min(page_rows);
                                let handled = {
                                    let Self {
                                        page,
                                        values: decoder,
                                        scratch,
                                        scratch_keys,
                                        batch,
                                        max_def,
                                        ..
                                    } = self;
                                    let decoders = page
                                        .as_mut()
                                        .and_then(PageDecoder::as_materialized_mut)
                                        .expect("checked")
                                        .pinned
                                        .get_mut();
                                    let mut ctx = DictSelectCtx {
                                        nullable: *max_def > 0,
                                        levels: &mut decoders.levels,
                                        rows: k,
                                        cache: &cache,
                                        scratch_validity: scratch,
                                        scratch_keys,
                                        out_mask: &mut out,
                                        batch,
                                    };
                                    decoder
                                        .eval_select_dict_page(decoders.values.as_mut(), &mut ctx)?
                                };
                                if !handled {
                                    break;
                                }
                                self.page.as_mut().expect("checked").advance(k);
                                done += k;
                                self.cursor_row += k as u64;
                                self.retire_page_if_empty()?;
                            }
                        }
                        continue;
                    }
                }
            }

            let Some(header) = self.next_data_page()? else {
                break;
            };
            validate_sparse_location(&header, self.cursor_row)?;
            if header.rows == 0 {
                continue;
            }
            if !is_dict_encoding(header.encoding) {
                self.stashed = Some(header);
                break;
            }
            if can_whole_page_skip(self.max_def > 0, &header, &cache) {
                if header.rows <= n - done {
                    out.append_n(header.rows, false);
                    done += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.pages.record_page_skipped();
                } else {
                    self.page = Some(PageDecoder::parsed(header, 0, true));
                }
                continue;
            }
            if mode == DictEvalMode::FilterOnly {
                let k = header.rows.min(n - done);
                let demand =
                    PageDemand::for_window(sel_mask, done, k, k == header.rows, false, true);
                if demand.is_empty() {
                    if demand.is_page_tail {
                        out.append_n(header.rows, false);
                        done += header.rows;
                        self.cursor_row += header.rows as u64;
                        self.pages.record_page_skipped();
                        continue;
                    }
                    self.page = Some(PageDecoder::parsed(header, k, true));
                    out.append_n(k, false);
                    done += k;
                    self.cursor_row += k as u64;
                    break;
                }
            }
            match mode {
                DictEvalMode::SkipOnly => {
                    self.stashed = Some(header);
                    break;
                }
                DictEvalMode::FilterOnly => {
                    self.load_dict_keys_only(header, 0)?;
                }
                DictEvalMode::PeekMask => {
                    if done > 0 {
                        self.stashed = Some(header);
                        break;
                    }
                    self.load_dict_keys_only(header, 0)?;
                }
                DictEvalMode::Select => {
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
        if mode == DictEvalMode::Select {
            let (len, nulls) = self.batch.take_ir();
            debug_assert_eq!(len, mask.count_set());
            let array = self.values.finish_ir(len, nulls)?;
            return Ok(DictFilterOutcome::Selected { array, mask });
        }
        Ok(DictFilterOutcome::Evaluated(mask))
    }
}
