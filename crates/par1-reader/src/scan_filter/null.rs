//! Nullability predicate offload (`IsNull` / `IsNotNull`) over [`LeafCore`],
//! exploiting page header metadata and uncompressed Data Page v2 levels before
//! touching page value payloads.

use par1_format::errors::Result;
use par1_ir::BitBuf;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBuilder;
use par1_kernel::bitpack::low_bits;
use par1_kernel::levels::LevelDecoder;

use crate::leaf::LeafCore;
use crate::leaf::header::{no_row_read, validate_sparse_location};
use crate::leaf::slot::{PageSlot, PageStage};
use crate::page::{DataHeader, DataKind};

/// Returns whether a data page has a constant nullability result (`Some(true)`
/// for all-null, `Some(false)` for all-non-null) known from header metadata
/// alone, without reading or decompressing the page body.
fn constant_page_nullability(nullable: bool, header: &DataHeader) -> Option<bool> {
    if !nullable {
        return Some(false);
    }
    match header.kind {
        DataKind::V2 {
            num_nulls: Some(0),
            num_values,
            ..
        } if num_values as usize == header.rows => Some(false),
        DataKind::V2 {
            num_nulls: Some(nn),
            num_values,
            ..
        } if nn == num_values && num_values as usize == header.rows => Some(true),
        _ => None,
    }
}

/// Decodes `n` definition levels and appends `IsNull` (`keep_nulls = true`) or
/// `IsNotNull` (`keep_nulls = false`) bits to `out`, returning the count of
/// non-null (valid) rows consumed.
fn append_null_mask(
    levels: &mut LevelDecoder<'_>,
    n: usize,
    keep_nulls: bool,
    scratch: &mut BitBuilder,
    out: &mut BitBuilder,
) -> Result<usize> {
    scratch.truncate(0);
    let nulls = levels.decode_validity(n, scratch)?;
    let valid = n - nulls;
    if nulls == 0 {
        out.append_n(n, !keep_nulls);
    } else if valid == 0 {
        out.append_n(n, keep_nulls);
    } else if !keep_nulls {
        out.append_packed_range(0..n, scratch.as_slice());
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
    Ok(valid)
}

pub(crate) fn filter_nulls_rows(core: &mut LeafCore, n: usize, keep_nulls: bool) -> Result<BitBuf> {
    if core.is_null_only {
        let rows = core.advance_null_only(n, true)?;
        let mut out = BitBuilder::new(rows);
        out.append_n(rows, keep_nulls);
        return Ok(out.finish_bit_buf());
    }
    let n = core.rows.clamp(n);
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
            core.page = Some(PageSlot::parsed(header, 0, true));
        }
        let page = core.page.as_mut().expect("installed above");
        let rows_left = page.rows_left();
        let k = (n - done).min(rows_left);
        if let PageStage::Parsed(p) = &page.stage {
            if let Some(all_null) = constant_page_nullability(core.levels.is_nullable(), &p.header)
            {
                let bit = if all_null { keep_nulls } else { !keep_nulls };
                out.append_n(k, bit);
                core.advance_open_page(k)?;
                done += k;
                continue;
            }
            if let DataKind::V2 {
                rep_levels_len,
                def_levels_len,
                ..
            } = p.header.kind
            {
                let page = core.page.take().expect("checked Some above");
                let rows_consumed = page.rows_consumed;
                let PageStage::Parsed(p) = page.stage else {
                    unreachable!()
                };
                core.load_v2_levels_only(p.header, rep_levels_len, def_levels_len, rows_consumed)?;
            } else {
                core.materialize_page()?;
            }
            continue;
        }
        let valid = if !core.levels.is_nullable() {
            out.append_n(k, !keep_nulls);
            k
        } else {
            let levels = page.levels_mut().expect("Parsed handled above");
            append_null_mask(levels, k, keep_nulls, core.levels.bits_mut(), &mut out)?
        };
        page.defer_or_skip_non_nulls(valid, k == rows_left)?;
        core.advance_open_page(k)?;
        done += k;
    }

    if done == 0 && n > 0 {
        return Err(no_row_read(core.rows.left));
    }
    Ok(out.finish_bit_buf())
}
