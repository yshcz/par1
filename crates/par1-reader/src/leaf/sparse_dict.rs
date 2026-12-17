//! Eligibility, key-accumulation, and flushing helpers for deferred sparse
//! dictionary resolution shared by row-aligned and repeated leaf readers.

use par1_format::errors::Result;
use par1_ir::BitSlice;
use par1_kernel::rle::HybridDecoder;

use super::header::PageHeaderStream;
use crate::page::DataHeader;
use crate::value::dict_filter::is_dict_encoding;
use crate::value::{Batch, Dictionary, DynValueDecoder, PendingSparseDict};

/// Selective-window sizing metadata used to decide whether dictionary-encoded
/// data pages should stage raw index keys in [`PendingSparseDict`] instead of
/// decoding the full dictionary page upfront.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SparseDictHint {
    pub(crate) compact_views: bool,
    pub(crate) selected_rows: usize,
    pub(crate) window_rows: usize,
    pub(crate) initial_rows_left: u64,
}

impl SparseDictHint {
    /// Returns the dictionary entry count if this window qualifies for deferred
    /// sparse dictionary resolution.
    #[inline]
    pub(crate) fn dict_len(
        self,
        dictionary: &Dictionary,
        supports_sparse_dict: bool,
    ) -> Option<usize> {
        if !self.compact_views || !supports_sparse_dict {
            return None;
        }
        dictionary.sparse_dict_len(self.selected_rows, self.window_rows, self.initial_rows_left)
    }

    /// Like [`Self::dict_len`], additionally verifying that `header` uses a
    /// dictionary encoding and its dictionary length fits in `u32`.
    #[inline]
    pub(crate) fn dict_len_for_header(
        self,
        header: &DataHeader,
        dictionary: &Dictionary,
        supports_sparse_dict: bool,
    ) -> Option<u32> {
        if !is_dict_encoding(header.encoding) {
            return None;
        }
        u32::try_from(self.dict_len(dictionary, supports_sparse_dict)?).ok()
    }
}

/// Resolves any queued sparse dictionary keys into `family` and `batch`.
#[inline]
pub(crate) fn flush_pending_dict(
    pending: &mut PendingSparseDict,
    family: &mut dyn DynValueDecoder,
    stream: &mut PageHeaderStream,
    batch: &mut Batch,
    prefer_cached: bool,
    retain_cursor: bool,
) -> Result<()> {
    pending.flush(
        family,
        &mut stream.pages,
        &mut stream.dictionary,
        batch,
        prefer_cached,
        retain_cursor,
    )
}

/// Decodes `valid` checked dictionary indices (out of `slots` output slots,
/// using `validity_mask` when `0 < valid < slots`) into `pending`, returning
/// the count of dictionary indices consumed.
#[inline]
pub(crate) fn push_dict_key_slots(
    indices: &mut HybridDecoder<'_>,
    dict_len: u32,
    slots: usize,
    valid: usize,
    validity_mask: Option<BitSlice<'_>>,
    pending: &mut PendingSparseDict,
) -> Result<usize> {
    if slots == 0 {
        return Ok(0);
    }
    if valid == slots {
        indices.decode_checked(slots, dict_len, &mut pending.keys)?;
        pending.push_valid(slots);
        return Ok(slots);
    }
    if valid == 0 {
        pending.push_nulls(slots);
        return Ok(0);
    }
    let mask = validity_mask.expect("mixed slot validity mask");
    debug_assert_eq!(mask.len(), slots);
    debug_assert_eq!(mask.valid_count(), valid);
    indices.decode_checked(valid, dict_len, &mut pending.keys)?;
    pending.push_mask(mask);
    Ok(valid)
}
