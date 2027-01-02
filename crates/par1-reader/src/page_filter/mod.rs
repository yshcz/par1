//! Raw-page predicate filter offload layered above [`crate::leaf`] and
//! [`crate::value`].
//!
//! Dispatches compiled single-column predicates ([`filter_pred`]) and opaque
//! dictionary filter hooks ([`filter_dict_hook`]) directly over a
//! [`FlatLeafDecoder`]'s non-generic [`LeafCore`] and [`PageSlot`] staging:
//! - [`null`]: header-metadata and Data Page v2 definition-level-only
//!   `IsNull` / `IsNotNull` evaluation.
//! - [`dict`]: dictionary-page mask caching, raw `PLAIN` byte-array dictionary
//!   matching, whole-page skip, and key-stream / fused select-gather scans.
//! - [`bytes`]: raw-buffer and tiled streaming `PLAIN` byte-array filtering.
//! - [`fixed`]: raw-buffer SIMD `PLAIN` primitive filtering and fused
//!   compress-store selection.

mod bytes;
mod dict;
mod fixed;
mod null;

pub(crate) use bytes::filter_bytes_rows;
pub(crate) use dict::filter_dict_rows;
pub(crate) use fixed::{PlainFilterKind, filter_fixed_pred_rows};
#[cfg(test)]
pub(crate) use fixed::{PlainFixedKind, filter_fixed_rows};
pub(crate) use null::filter_nulls_rows;

use par1_format::errors::Result;
use par1_format::types::PhysicalType;
use par1_ir::bitmap::BitBuilder;
use par1_ir::schema::IrType;
use par1_ir::{BitBuf, IrColumn};

use crate::filter::predicate::{PhysicalPredicateKind, TypedPredicate};
use crate::leaf::header::is_plain;
use crate::leaf::slot::{ActiveDemand, PageSlot};
use crate::leaf::{FlatLeafDecoder, LeafCore};
use crate::selection::WindowSelection;
use crate::value::Utf8Mode;
use crate::value::bytes::Utf8Policy;
pub(crate) use crate::value::dict_filter::DictCacheKey;
use crate::value::extent::PageExtent;

/// How a page-level `PLAIN` filter handles passing values (the page cursor
/// always advances across the filtered prefix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FilterMode {
    /// Emit only the pass bitmap (exclusive filter-only column).
    Consume,
    /// Emit both the pass bitmap and the compacted values of passing rows.
    Select,
}

/// How a dictionary-page filter interacts with value decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictFilterMode {
    /// Bypass whole zero-match dictionary pages without decompressing; fall
    /// back to row-level decoding if any entry (or NULL) can match.
    PruneOnly,
    /// Match keys directly without materializing values (exclusive filter-only).
    Consume,
    /// Bypass whole zero-match pages; on matching pages match cloned cursors
    /// and return [`PageFilterOutcome::Peeked`] without advancing the column cursor.
    Peek,
    /// Bypass whole zero-match pages; on matching pages match keys and gather
    /// only passing values in one pass ([`PageFilterOutcome::Selected`]), downgrading
    /// to [`Self::Peek`] when the decoder lacks fused selection.
    Select,
}

/// Outcome of one page-level filter offload attempt on a flat leaf.
///
/// Mirrors [`MaskedStep`](crate::value::MaskedStep): each variant states both
/// the resulting pass mask and how the decoder's cursor moved.
pub(crate) enum PageFilterOutcome {
    /// Consumed `mask.len()` rows (cursor advanced) without materializing values.
    Consumed(BitBuf),
    /// Matched `mask.len()` rows without advancing the cursor or building
    /// values; caller leaves the column undecoded for later selective gather.
    Peeked(BitBuf),
    /// Consumed `mask.len()` rows (cursor advanced) and materialized only the
    /// passing rows into `values` in the same pass.
    Selected { mask: BitBuf, values: Box<IrColumn> },
    /// Offload did not apply (zero rows consumed); caller falls back to
    /// decoding and host-side [`crate::filter::eval::materialized`].
    Fallback,
}

/// Dictionary-cache offload parameters shared by [`PageFilterRequest`] and
/// [`filter_dict_hook`].
pub(crate) struct DictFilterOptions<'a> {
    pub(crate) mode: DictFilterMode,
    pub(crate) key: &'a DictCacheKey,
    pub(crate) budget_bytes: usize,
}

/// Control block for offloading a compiled single-column predicate onto a
/// [`FlatLeafDecoder`].
pub(crate) struct PageFilterRequest<'a> {
    /// Active window selection.
    pub(crate) sel: &'a WindowSelection,
    /// Normalized compiled predicate to match.
    pub(crate) pred: &'a PhysicalPredicateKind,
    /// Whether this column is an exclusive filter-only leaf (no output or later
    /// filter needs its values).
    pub(crate) exclusive_filter_only: bool,
    /// Optional dictionary-cache offload parameters (`None` disables dictionary
    /// offload, e.g. for nullability-only predicates or when dictionary pruning
    /// is off).
    pub(crate) dict: Option<DictFilterOptions<'a>>,
}

/// Offloads a compiled single-column predicate onto `decoder`'s page stream,
/// trying nullability, dictionary mask caching, `PLAIN` byte-array, and
/// `PLAIN` fixed-width paths in order before returning [`PageFilterOutcome::Fallback`].
pub(crate) fn filter_pred(
    decoder: &mut FlatLeafDecoder,
    ctl: &PageFilterRequest<'_>,
    match_dict: &mut dyn FnMut(&IrColumn) -> Result<BitBuf>,
) -> Result<PageFilterOutcome> {
    let physical = decoder.physical_type();
    let utf8 = decoder.utf8_mode();
    let plain_bytes = plain_bytes_mode(physical, decoder.data_type(), utf8);
    let raw_dict_bytes = raw_dict_bytes_policy(physical, decoder.data_type(), utf8);
    let plain_fixed = PlainFilterKind::from_column(physical, decoder.data_type());

    decoder.run_guarded(|leaf| {
        let core = leaf.core_mut();
        let (pred, null_allowed) = match ctl.pred {
            PhysicalPredicateKind::AlwaysTrue | PhysicalPredicateKind::AlwaysFalse => {
                return Ok(PageFilterOutcome::Fallback);
            }
            PhysicalPredicateKind::IsNull | PhysicalPredicateKind::IsNotNull => {
                if ctl.exclusive_filter_only {
                    let keep_nulls = matches!(ctl.pred, PhysicalPredicateKind::IsNull);
                    let mask = filter_nulls_rows(core, ctl.sel.len(), keep_nulls)?;
                    return Ok(PageFilterOutcome::Consumed(mask));
                }
                return Ok(PageFilterOutcome::Fallback);
            }
            PhysicalPredicateKind::Value { pred, null_allowed } => (pred, *null_allowed),
        };

        if let Some(dict) = &ctl.dict {
            let raw_bytes = match pred {
                TypedPredicate::Bytes(bytes_pred) => raw_dict_bytes.map(|m| (bytes_pred, m)),
                _ => None,
            };
            let step = filter_dict_rows(
                core,
                ctl.sel,
                dict.mode,
                dict.key,
                null_allowed,
                dict.budget_bytes,
                raw_bytes,
                match_dict,
            )?;
            if !matches!(step, PageFilterOutcome::Fallback) {
                return Ok(step);
            }
        }

        let mode = if ctl.exclusive_filter_only {
            FilterMode::Consume
        } else {
            FilterMode::Select
        };
        if let TypedPredicate::Bytes(bytes_pred) = pred {
            if let Some(utf8) = plain_bytes {
                return filter_bytes_rows(core, ctl.sel, bytes_pred, null_allowed, utf8, mode);
            }
        } else if let Some(kind) = plain_fixed {
            return filter_fixed_pred_rows(core, ctl.sel, kind, pred, null_allowed, mode);
        }

        Ok(PageFilterOutcome::Fallback)
    })
}

/// Offloads an opaque [`ColumnFilter`](crate::filter::ColumnFilter) hook onto
/// `decoder`'s dictionary page when the next pages are dictionary-encoded.
pub(crate) fn filter_dict_hook(
    decoder: &mut FlatLeafDecoder,
    sel: &WindowSelection,
    dict: &DictFilterOptions<'_>,
    passes_null: bool,
    match_dict: &mut dyn FnMut(&IrColumn) -> Result<BitBuf>,
) -> Result<PageFilterOutcome> {
    decoder.run_guarded(|leaf| {
        filter_dict_rows(
            leaf.core_mut(),
            sel,
            dict.mode,
            dict.key,
            passes_null,
            dict.budget_bytes,
            None,
            match_dict,
        )
    })
}

/// Drives page-level `PLAIN` predicate filtering across consecutive `PLAIN`
/// pages of `sel`, returning `Ok(None)` when zero rows were consumed and
/// `Ok(Some((mask, empty_sel)))` otherwise.
pub(super) fn filter_plain_rows(
    core: &mut LeafCore,
    sel: &WindowSelection,
    mut filter_page: impl FnMut(&mut LeafCore, ActiveDemand<'_>, &mut BitBuilder) -> Result<bool>,
) -> Result<Option<(BitBuf, bool)>> {
    if core.is_null_only {
        return Ok(None);
    }
    debug_assert_eq!(core.batch.len(), 0, "no read in progress");
    let n = core.rows.clamp(sel.len());
    if n == 0 {
        return Ok(None);
    }
    if sel.is_empty() {
        let skipped = core.skip_rows_deferred(n)?;
        if skipped == 0 {
            return Ok(None);
        }
        let mut out = BitBuilder::new(skipped);
        out.append_n(skipped, false);
        return Ok(Some((out.finish_bit_buf(), true)));
    }

    let sel_view = sel.as_view().subslice(0, n);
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
            if header.rows == 0 {
                continue;
            }
            let gap = header
                .location
                .is_some_and(|loc| loc.first_row_index != core.rows.cursor);
            if gap || !is_plain(&header) {
                core.stream.stash(header);
                break;
            }
            core.page = Some(PageSlot::parsed(header, 0, true));
        }
        let page = core.page.as_ref().expect("installed above");
        if page.unmaterialized_header().is_some_and(|h| !is_plain(h)) {
            break;
        }
        let page_rows = page.rows_left();
        let span = page_rows.min(n - done);
        let demand = PageExtent::classify(sel_view, done, span, span == page_rows, false, true);
        let is_page_tail = demand.is_page_tail;
        let Some(active) = ActiveDemand::from_extent(demand) else {
            if is_page_tail && page.is_materialized() {
                core.retire_page_now()?;
                out.append_n(span, false);
                done += span;
                core.rows.advance(span);
                continue;
            }
            let s = core.skip_rows_deferred(span)?;
            out.append_n(s, false);
            done += s;
            if s < span {
                break;
            }
            continue;
        };
        if !filter_page(core, active, &mut out)? {
            break;
        }
        core.advance_open_page(span)?;
        done += span;
    }

    if done == 0 {
        return Ok(None);
    }
    let mask = out.finish_bit_buf();
    debug_assert_eq!(mask.len(), done);
    Ok(Some((mask, false)))
}

fn plain_bytes_mode(physical: PhysicalType, target: &IrType, utf8: Utf8Mode) -> Option<bool> {
    if physical != PhysicalType::BYTE_ARRAY {
        return None;
    }
    if target.is_utf8() {
        (utf8 == Utf8Mode::Strict).then_some(true)
    } else if target.binary_layout().is_some() {
        Some(false)
    } else {
        None
    }
}

fn raw_dict_bytes_policy(
    physical: PhysicalType,
    target: &IrType,
    utf8: Utf8Mode,
) -> Option<Utf8Policy> {
    if physical != PhysicalType::BYTE_ARRAY {
        return None;
    }
    let value_type = match target {
        IrType::Dict { value, .. } => value.as_ref(),
        other => other,
    };
    if value_type.is_utf8() {
        Some(Utf8Policy::from_mode(true, utf8))
    } else if value_type.binary_layout().is_some() {
        Some(Utf8Policy::Binary)
    } else {
        None
    }
}
