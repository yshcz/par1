//! Dictionary-page mask caching and key-stream filtering over [`LeafCore`].
//!
//! Splits filtering into two layers:
//! - **Dictionary cache** ([`DictMaskCache`]): matches a [`ValuePredicate`](crate::filter::ValuePredicate)
//!   or [`ColumnFilter`](crate::filter::ColumnFilter) once per dictionary page,
//!   caching a packed key-match bitset (`u64` bitset for `<= 64` entries,
//!   general bitmap otherwise) or bypassing whole pages when zero entries match.
//! - **Key-stream scan** ([`crate::value::dict_scan`]): matches `RLE_DICTIONARY`
//!   data pages directly in [`PageStage::DictKeysOpened`] without building
//!   decoded values, and supports fused select-gather
//!   ([`DictFilterMode::Select`]) in one pass.

mod raw_bytes;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBuilder;
use par1_ir::{BitBuf, IrColumn, IrData, RawBuf};
use par1_kernel::bitpack::low_bits;

use super::{DictFilterMode, PageFilterOutcome};
use crate::filter::predicate::BytesPredicate;
use crate::leaf::LeafCore;
use crate::leaf::header::validate_sparse_location;
use crate::leaf::slot::{PageSlot, PageStage};
use crate::page::{DataKind, PageBuffer};
use crate::selection::{SelectionView, WindowSelection};
use crate::value::bytes::Utf8Policy;
use crate::value::dict_filter::{DictCacheKey, DictFilterState, DictMaskCache, is_dict_encoding};
use crate::value::dict_scan::DictMatchCtl;
use crate::value::extent::PageExtent;
use crate::value::known;
use raw_bytes::match_raw_plain_dict_bytes;

fn view_buffers_bytes(views_alloc: usize, buffers: &[RawBuf], body: &PageBuffer) -> (usize, bool) {
    let mut shares_body = false;
    let mut bytes = views_alloc + std::mem::size_of_val(buffers);
    for v in buffers {
        let data = v.as_bytes();
        if !data.is_empty() && data.as_ptr() == body.as_ptr() && data.len() == body.len() {
            if !shares_body {
                bytes = bytes.saturating_add(body.capacity());
            }
            shares_body = true;
        } else {
            bytes = bytes.saturating_add(RawBuf::allocation_size(v));
        }
    }
    (bytes, shares_body)
}

pub(super) fn retained_dictionary_bytes(column: &IrColumn, body: &PageBuffer) -> (usize, bool) {
    let mut shares_body = false;
    let bytes = if let Some((raw, _, _)) = column.data().as_fixed_raw() {
        raw.allocation_size()
    } else {
        match column.data() {
            IrData::Null => 0,
            IrData::Boolean { values: b, .. } => b.allocation_size(),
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
                let (b, shared) =
                    view_buffers_bytes(leaf.views_buffer().allocation_size(), leaf.buffers(), body);
                shares_body = shared;
                b
            }
            IrData::Utf8View(leaf) => {
                let (b, shared) =
                    view_buffers_bytes(leaf.views_buffer().allocation_size(), leaf.buffers(), body);
                shares_body = shared;
                b
            }
            // Column decoders can only produce primitive dictionary values.
            _ => return (usize::MAX, false),
        }
    };
    (bytes.saturating_add(size_of::<IrColumn>()), shares_body)
}

/// Returns whether a dictionary-encoded data page has zero matching rows
/// (including nulls) known from schema and dictionary alone, without reading
/// or decompressing the page body.
fn can_whole_page_skip(nullable: bool, cache: &DictMaskCache) -> bool {
    cache.match_count() == 0 && (!cache.passes_null() || !nullable)
}

/// Appends `(!valid) & sel` for `n` rows whose validity bits were decoded into
/// `scratch` with `nulls` nulls.
fn append_selected_null_mask(
    nulls: usize,
    n: usize,
    scratch: &BitBuilder,
    sel: SelectionView<'_>,
    out: &mut BitBuilder,
) {
    if nulls == 0 {
        out.append_n(n, false);
        return;
    }
    match sel {
        SelectionView::Empty(_) => out.append_n(n, false),
        SelectionView::All(_) => {
            if nulls == n {
                out.append_n(n, true);
            } else {
                let chunks = BitChunks::new(scratch.as_slice(), 0, n);
                for w in &chunks {
                    out.append_word(!w, 64);
                }
                let rem = chunks.remainder_len();
                if rem > 0 {
                    out.append_word(!chunks.remainder_bits() & low_bits(rem as u32), rem);
                }
            }
        }
        SelectionView::Mask(mask) => {
            if nulls == n {
                let chunks = mask.bit_chunks();
                for w in &chunks {
                    out.append_word(w, 64);
                }
                let rem = chunks.remainder_len();
                if rem > 0 {
                    out.append_word(chunks.remainder_bits(), rem);
                }
            } else {
                let val_chunks = BitChunks::new(scratch.as_slice(), 0, n);
                let sel_chunks = mask.bit_chunks();
                for (vw, sw) in val_chunks.iter().zip(sel_chunks.iter()) {
                    out.append_word(!vw & sw, 64);
                }
                let rem = val_chunks.remainder_len();
                if rem > 0 {
                    out.append_word(
                        !val_chunks.remainder_bits() & sel_chunks.remainder_bits(),
                        rem,
                    );
                }
            }
        }
    }
}

/// Looks up or computes the [`DictMaskCache`] for `key` on this chunk's
/// dictionary page, enforcing `dict_budget_bytes`, the large-dictionary /
/// small-selection guard, and non-lossy dictionary decoding.
fn get_or_build_dict_mask(
    core: &mut LeafCore,
    key: &DictCacheKey,
    null_matches: bool,
    active_rows: usize,
    dict_budget_bytes: usize,
    raw_bytes: Option<(&BytesPredicate, Utf8Policy)>,
    match_dict: &mut dyn FnMut(&IrColumn) -> Result<BitBuf>,
) -> Result<Option<Arc<DictMaskCache>>> {
    let dictionary = &mut core.stream.dictionary;
    let pages = &mut core.stream.pages;
    if dictionary.is_filter_disabled() {
        return Ok(None);
    }
    if let Some(filter_state) = dictionary.filter_state_mut() {
        if let Some(cached) = filter_state.cache.get(key) {
            return Ok(Some(Arc::clone(cached)));
        }
        // A dynamic filter at a new generation: its older masks are dead.
        filter_state.evict_superseded(key);
    }

    let skip_large_dict =
        |dict_len: usize| raw_bytes.is_none() && dict_len >= 20_000 && active_rows <= 1024;
    let is_fresh = dictionary.filter_state().is_none();
    let reject_fresh = |dict: &mut crate::value::Dictionary, disable: bool| {
        if is_fresh || disable {
            dict.clear_filter_state(disable);
        }
    };
    let mut transient_body: Option<PageBuffer> = None;

    if is_fresh {
        let Some(header) = dictionary.header() else {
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
        let decompressed_size = pages.decompressed_size(&header.body);
        let keep_body = !dictionary.is_decoded();
        let min_body_bytes = if keep_body {
            decompressed_size.unwrap_or(0)
        } else {
            0
        };
        if min_body_bytes.saturating_add(DictMaskCache::entry_bytes(dict_len)) > dict_budget_bytes {
            dictionary.clear_filter_state(true);
            return Ok(None);
        }
        let body = pages.unpooled_body(&header.body)?;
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
        dictionary.set_filter_state(DictFilterState {
            body: stored_body,
            len: dict_len,
            array: None,
            array_bytes: 0,
            body_bytes,
            cache: HashMap::new(),
        });
    }

    if let Some((pred, utf8_mode)) = raw_bytes
        && dictionary.filter_state().is_some_and(|s| s.array.is_none())
    {
        let filter_state = dictionary.filter_state().expect("checked");
        if !is_fresh && filter_state.bytes_with_next_entry() > dict_budget_bytes {
            return Ok(None);
        }
        let dict_len = filter_state.len;
        if transient_body.is_none() && filter_state.body.is_none() {
            let Some(header) = dictionary.header() else {
                return Ok(None);
            };
            transient_body = Some(pages.unpooled_body(&header.body)?);
        }
        let body_ref = transient_body
            .as_ref()
            .or_else(|| dictionary.filter_state().expect("checked").body.as_ref())
            .expect("checked");
        let raw_cache = match match_raw_plain_dict_bytes(
            body_ref.as_slice(),
            dict_len,
            pred,
            utf8_mode,
            null_matches,
        ) {
            Ok(cache) => cache,
            Err(err) => {
                reject_fresh(dictionary, false);
                return Err(err);
            }
        };
        if let Some(cache) = raw_cache {
            let filter_state = dictionary.filter_state_mut().expect("checked");
            if filter_state.bytes_with_next_entry() > dict_budget_bytes {
                reject_fresh(dictionary, is_fresh);
                return Ok(None);
            }
            let entry = Arc::new(cache);
            filter_state.cache.insert(key.clone(), Arc::clone(&entry));
            return Ok(Some(entry));
        }
    }

    if dictionary.filter_state().is_some_and(|s| s.array.is_none()) {
        let dict_len = dictionary.filter_state().expect("checked").len;
        if skip_large_dict(dict_len) {
            reject_fresh(dictionary, false);
            return Ok(None);
        }
        if transient_body.is_none() && dictionary.filter_state().expect("checked").body.is_none() {
            let Some(header) = dictionary.header() else {
                return Ok(None);
            };
            transient_body = Some(pages.unpooled_body(&header.body)?);
        }
        let (array, array_bytes, shares_body) = {
            let body_ref = transient_body
                .as_ref()
                .or_else(|| dictionary.filter_state().expect("checked").body.as_ref())
                .expect("checked");
            match core.values.dictionary_column(body_ref, dict_len) {
                Ok(Some((array, None))) => {
                    let (array_bytes, shares_body) = retained_dictionary_bytes(&array, body_ref);
                    (array, array_bytes, shares_body)
                }
                Ok(_) => {
                    reject_fresh(dictionary, true);
                    return Ok(None);
                }
                Err(err) => {
                    reject_fresh(dictionary, false);
                    return Err(err);
                }
            }
        };
        let filter_state = dictionary.filter_state_mut().expect("checked");
        let new_body_bytes = if filter_state.body.is_some() && !shares_body {
            filter_state.body_bytes
        } else {
            0
        };
        if filter_state.projected_bytes_with_array(array_bytes, new_body_bytes) > dict_budget_bytes
        {
            reject_fresh(dictionary, is_fresh);
            return Ok(None);
        }
        filter_state.array = Some(array);
        filter_state.array_bytes = array_bytes;
        filter_state.body_bytes = new_body_bytes;
    }

    let Some(filter_state) = dictionary.filter_state_mut() else {
        return Ok(None);
    };
    if skip_large_dict(filter_state.len) || filter_state.bytes_with_next_entry() > dict_budget_bytes
    {
        return Ok(None);
    }
    let arr = filter_state
        .array
        .as_ref()
        .expect("dictionary array materialized above");
    let buf = if arr.is_empty() {
        BitBuilder::new(0).finish_bit_buf()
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
pub(crate) fn filter_dict_rows(
    core: &mut LeafCore,
    sel: &WindowSelection,
    mode: DictFilterMode,
    key: &DictCacheKey,
    null_matches: bool,
    dict_budget_bytes: usize,
    raw_bytes: Option<(&BytesPredicate, Utf8Policy)>,
    match_dict: &mut dyn FnMut(&IrColumn) -> Result<BitBuf>,
) -> Result<PageFilterOutcome> {
    if core.is_null_only {
        return Ok(PageFilterOutcome::Fallback);
    }
    let mode = if mode == DictFilterMode::Select && !core.values.supports_dict_select() {
        DictFilterMode::Peek
    } else {
        mode
    };
    let n = core.rows.clamp(sel.len());
    let n = if mode == DictFilterMode::Select {
        n.min(core.values.max_rows())
    } else {
        n
    };
    if n == 0 || core.stream.dictionary.is_filter_disabled() {
        return Ok(PageFilterOutcome::Fallback);
    }
    let active_rows = sel.selected_count();
    let sel_view = sel.as_view().subslice(0, n);

    loop {
        if core.retire_page_if_empty()? {
            continue;
        }
        if let Some(page) = core.page.as_mut() {
            if let Some(header) = page.unmaterialized_header() {
                if !is_dict_encoding(header.encoding) {
                    return Ok(PageFilterOutcome::Fallback);
                }
                break;
            }
            if let Some(data) = page.as_materialized_mut() {
                if !data.is_dict_encoded(core.values.as_ref()) {
                    return Ok(PageFilterOutcome::Fallback);
                }
                break;
            }
        }
        let Some(header) = core.stream.next_data_page()? else {
            return Ok(PageFilterOutcome::Fallback);
        };
        validate_sparse_location(&header, core.rows.cursor)?;
        if header.rows == 0 {
            continue;
        }
        let is_dict = is_dict_encoding(header.encoding);
        core.stream.stash(header);
        if !is_dict {
            return Ok(PageFilterOutcome::Fallback);
        }
        break;
    }

    let Some(cache) = get_or_build_dict_mask(
        core,
        key,
        null_matches,
        active_rows,
        dict_budget_bytes,
        raw_bytes,
        match_dict,
    )?
    else {
        return Ok(PageFilterOutcome::Fallback);
    };

    let mut out = BitBuilder::new(n);
    let mut done = 0usize;

    while done < n {
        if core.retire_page_if_empty()? {
            continue;
        }
        if core.page.is_none() {
            let Some(header) = core.stream.next_data_page()? else {
                break;
            };
            validate_sparse_location(&header, core.rows.cursor)?;
            if header.rows == 0 {
                continue;
            }
            if !is_dict_encoding(header.encoding) {
                core.stream.stash(header);
                break;
            }
            core.page = Some(PageSlot::parsed(header, 0, true));
            continue;
        }
        if core
            .page
            .as_ref()
            .and_then(PageSlot::unmaterialized_header)
            .is_some_and(|h| !is_dict_encoding(h.encoding))
        {
            break;
        }

        let page_rows = core.page.as_ref().expect("checked").rows_left();
        let k = (n - done).min(page_rows);
        let zero_match_nullable_null_passes =
            cache.match_count() == 0 && cache.passes_null() && core.levels.is_nullable();
        match &core.page.as_ref().expect("checked").stage {
            PageStage::Parsed(_) | PageStage::LevelsOpened(_) => {
                let page = core.page.as_mut().expect("checked");
                let skip_for_sel = mode == DictFilterMode::Consume
                    && PageExtent::classify(sel_view, done, k, k == page_rows, false, true)
                        .is_hole();
                if can_whole_page_skip(core.levels.is_nullable(), &cache) || skip_for_sel {
                    out.append_n(k, false);
                    if let PageStage::LevelsOpened(p) = &mut page.stage
                        && k < page_rows
                        && core.levels.is_nullable()
                    {
                        p.skip_levels(k)?;
                    }
                    core.advance_open_page(k)?;
                    done += k;
                    continue;
                }
                if zero_match_nullable_null_passes {
                    if let PageStage::Parsed(p) = &page.stage
                        && let DataKind::V2 {
                            rep_levels_len,
                            def_levels_len,
                            ..
                        } = p.header.kind
                    {
                        let page = core.page.take().expect("checked");
                        let rows_consumed = page.rows_consumed;
                        let PageStage::Parsed(p) = page.stage else {
                            unreachable!()
                        };
                        core.load_v2_levels_only(
                            p.header,
                            rep_levels_len,
                            def_levels_len,
                            rows_consumed,
                        )?;
                        continue;
                    }
                    if let PageStage::LevelsOpened(p) = &mut page.stage {
                        if mode == DictFilterMode::Consume {
                            let scratch = core.levels.bits_mut();
                            scratch.truncate(0);
                            let nulls = p.decode_validity(k, scratch)?;
                            append_selected_null_mask(
                                nulls,
                                k,
                                scratch,
                                sel_view.subslice(done, k),
                                &mut out,
                            );
                            core.advance_open_page(k)?;
                            done += k;
                            continue;
                        }
                        if p.try_skip_all_valid(k)? {
                            out.append_n(k, false);
                            core.advance_open_page(k)?;
                            done += k;
                            continue;
                        }
                    }
                }
                match mode {
                    DictFilterMode::PruneOnly => {
                        core.stash_untouched_parsed();
                        break;
                    }
                    DictFilterMode::Peek if done > 0 => {
                        core.stash_untouched_parsed();
                        break;
                    }
                    DictFilterMode::Consume | DictFilterMode::Peek => {
                        let page = core.page.take().expect("checked");
                        let rows_consumed = page.rows_consumed;
                        let header = match page.stage {
                            PageStage::Parsed(p) => p.header,
                            PageStage::LevelsOpened(p) => p.header,
                            _ => unreachable!(),
                        };
                        core.load_dict_keys_only(header, rows_consumed, cache.dict_len() as u32)?;
                    }
                    DictFilterMode::Select => {
                        core.materialize_page()?;
                    }
                }
            }
            PageStage::Decompressing(_) => break,
            PageStage::DictKeysOpened(_) | PageStage::Materialized(_) => match mode {
                DictFilterMode::PruneOnly => break,
                DictFilterMode::Peek if done > 0 => break,
                DictFilterMode::Select => {
                    let LeafCore {
                        page,
                        values,
                        levels,
                        scratch_keys,
                        batch,
                        ..
                    } = core;
                    let PageStage::Materialized(data) = &mut page.as_mut().expect("checked").stage
                    else {
                        core.materialize_page()?;
                        continue;
                    };
                    let handled = data.select_matching_dict_page(
                        values.as_mut(),
                        levels.is_nullable(),
                        k,
                        &cache,
                        levels.bits_mut(),
                        scratch_keys,
                        &mut out,
                        batch,
                    )?;
                    if !handled {
                        break;
                    }
                    core.advance_open_page(k)?;
                    done += k;
                }
                DictFilterMode::Peek | DictFilterMode::Consume => {
                    let peek = mode == DictFilterMode::Peek;
                    let demand =
                        PageExtent::classify(sel_view, done, k, k == page_rows, false, true);
                    let LeafCore {
                        page,
                        values,
                        levels,
                        scratch_dense,
                        ..
                    } = core;
                    let nullable = levels.is_nullable();
                    let mut ctl = DictMatchCtl {
                        nullable,
                        cache: &cache,
                        scratch_validity: levels.bits_mut(),
                        scratch_dense,
                        out: &mut out,
                    };
                    match &mut page.as_mut().expect("checked").stage {
                        PageStage::DictKeysOpened(dk) => {
                            dk.match_dict_extent(demand, peek, &mut ctl)?;
                        }
                        PageStage::Materialized(data) => {
                            if !data.match_dict_extent(values.as_mut(), demand, peek, &mut ctl)? {
                                break;
                            }
                        }
                        _ => unreachable!(),
                    }
                    if peek {
                        let mask = out.finish_bit_buf();
                        debug_assert_eq!(mask.len(), k);
                        return Ok(PageFilterOutcome::Peeked(mask));
                    }
                    core.advance_open_page(k)?;
                    done += k;
                }
            },
        }
    }

    if done == 0 {
        return Ok(PageFilterOutcome::Fallback);
    }
    let mask = out.finish_bit_buf();
    debug_assert_eq!(mask.len(), done);
    if mode == DictFilterMode::Select {
        let (len, nulls) = core.batch.take_ir();
        debug_assert_eq!(len, mask.count_set());
        let array = core.values.finish_ir(nulls)?;
        debug_assert_eq!(array.len(), len);
        return Ok(PageFilterOutcome::Selected {
            values: Box::new(array),
            mask,
        });
    }
    Ok(PageFilterOutcome::Consumed(mask))
}
