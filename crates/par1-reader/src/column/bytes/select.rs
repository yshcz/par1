//! Selective scans over PLAIN (materialized or streamed) and DELTA byte-array
//! pages.

use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::bitpack::{low_bits, read_u64_le};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::utf8::validate_run;

use super::super::page::{DecompressingPage, Pages};
use super::super::value::{Batch, ByteValues, DictEmit};
use super::page_supply;
use super::plain_source::{PlainSource, SliceSource, StreamSource, ensure_with_utf8};
use super::utf8_run::{Utf8Run, invalid_utf8};
use super::views::Views;
use crate::selection::MaskSlice;

/// `PLAIN` `BYTE_ARRAY` selective scan over any [`PlainSource`]:
/// - Coalesces consecutive all-zero 64-bit mask words into
///   [`PlainSource::skip_values`].
/// - For unselected rows in non-zero words, jumps `pos += 4 + len` without
///   copying bytes or validating UTF-8.
/// - Invokes `emit` only for selected rows and rewinds `levels` on
///   [`DictEmit::Stop`].
/// - Validates runs of accepted values when `validate_utf8` is set; ASCII
///   length prefixes between strings guarantee their internal UTF-8 boundaries.
#[expect(
    clippy::too_many_arguments,
    reason = "shared PLAIN byte-array selective scan reusing chunk scratch"
)]
pub(super) fn select_plain_bytes_from<S: PlainSource>(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut S,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    emit: impl FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    let mut pending = Utf8Run::default();
    let result = select_plain_bytes_inner(
        nullable,
        validate_utf8,
        levels,
        source,
        pos,
        sel,
        scratch,
        batch,
        &mut pending,
        emit,
    );
    // A later framing, level, decompression, or emit error cannot hide an
    // earlier invalid UTF-8 value.
    pending.flush(source.avail())?;
    result
}

/// `PLAIN` `BYTE_ARRAY` selective scan over a materialized page slice.
#[expect(
    clippy::too_many_arguments,
    reason = "shared PLAIN byte-array selective scan reusing chunk scratch"
)]
pub(super) fn select_plain_bytes(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    data: &[u8],
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    emit: impl FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    let mut source = SliceSource::new(data);
    select_plain_bytes_from(
        nullable,
        validate_utf8,
        levels,
        &mut source,
        pos,
        sel,
        scratch,
        batch,
        emit,
    )
}

#[expect(clippy::too_many_arguments, reason = "shared selective scan state")]
fn select_plain_bytes_inner<S: PlainSource>(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut S,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    pending: &mut Utf8Run,
    mut emit: impl FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    let total = sel.len();
    let mut row = 0usize;
    while row < total {
        let mut zero_rows = 0usize;
        while row + zero_rows < total {
            let (w, width) = sel.word_at(row + zero_rows);
            if w != 0 {
                break;
            }
            zero_rows += width;
        }
        if zero_rows > 0 {
            if validate_utf8 {
                pending.flush(source.avail())?;
            }
            let valid = if nullable {
                levels.count_max(zero_rows)?
            } else {
                zero_rows
            };
            if valid > 0 {
                source.skip_values(pos, valid)?;
            }
            row += zero_rows;
            if row >= total {
                break;
            }
        }

        let (w, width) = sel.word_at(row);
        debug_assert!(w != 0 && width > 0);
        let saved_levels = nullable.then(|| levels.clone());
        let v_word = if nullable {
            scratch.truncate(0);
            let nulls = levels.decode_validity(width, scratch)?;
            if nulls == 0 {
                low_bits(width as u32)
            } else if nulls == width {
                0
            } else {
                read_u64_le(scratch.as_slice(), 0) & low_bits(width as u32)
            }
        } else {
            low_bits(width as u32)
        };
        let valid = v_word.count_ones() as usize;
        if (w & v_word) == 0 {
            if valid > 0 {
                if validate_utf8 {
                    pending.flush(source.avail())?;
                }
                source.skip_values(pos, valid)?;
            }
            let sel_count = w.count_ones() as usize;
            for _ in 0..sel_count {
                let _ = emit(None)?;
            }
            batch.null(sel_count);
            row += width;
            continue;
        }

        let mut out_valid_word = 0u64;
        let mut out_count = 0usize;
        let mut stopped_at: Option<usize> = None;
        for i in 0..width {
            let is_valid = ((v_word >> i) & 1) != 0;
            let is_sel = ((w >> i) & 1) != 0;
            if !is_valid {
                if is_sel {
                    let _ = emit(None)?;
                    out_count += 1;
                }
                continue;
            }
            if validate_utf8 && !is_sel {
                pending.flush(source.avail())?;
            }
            let p = *pos;
            let val_start = p.checked_add(4).ok_or_else(|| {
                ParquetError::EOF("PLAIN byte array truncated in length prefix".to_string())
            })?;
            if !ensure_with_utf8(source, val_start, validate_utf8, pending)? {
                return Err(ParquetError::EOF(
                    "PLAIN byte array truncated in length prefix".to_string(),
                ));
            }
            let avail = source.avail();
            let len = u32::from_le_bytes([avail[p], avail[p + 1], avail[p + 2], avail[p + 3]]);
            let val_end = val_start.checked_add(len as usize).ok_or_else(|| {
                ParquetError::EOF("PLAIN byte array value extends past end of page".to_string())
            })?;
            if !ensure_with_utf8(source, val_end, validate_utf8, pending)? {
                return Err(ParquetError::EOF(
                    "PLAIN byte array value extends past end of page".to_string(),
                ));
            }
            if !is_sel {
                *pos = val_end;
                continue;
            }
            let high_prefix = len & 0x8080_8080 != 0;
            let avail = source.avail();
            match emit(Some((val_start, &avail[val_start..val_end])))? {
                DictEmit::Continue => {
                    if validate_utf8 {
                        pending.push(avail, p, val_start, val_end, high_prefix)?;
                    }
                    *pos = val_end;
                    out_valid_word |= 1u64 << out_count;
                    out_count += 1;
                }
                DictEmit::Stop => {
                    stopped_at = Some(i);
                    break;
                }
            }
        }
        if out_count > 0 {
            batch.append_word(out_valid_word, out_count);
        }
        if let Some(stop_bit) = stopped_at {
            if validate_utf8 {
                pending.flush(source.avail())?;
            }
            if let Some(mut lv) = saved_levels {
                if stop_bit > 0 {
                    lv.skip(stop_bit)?;
                }
                *levels = lv;
            }
            return Ok(row + stop_bit);
        }
        row += width;
    }
    Ok(total)
}

/// Tiled, prefix-bounded `DirectPack` selective decoder for a `PLAIN`
/// `BYTE_ARRAY` page backed by [`DecompressingPage`].
///
/// Decodes only rows `0..sel.len()` (`sel` already truncated after the last
/// selected row) in cache-resident tiles, validating UTF-8 strictly on
/// selected values and copying surviving `> 12B` strings straight into
/// `views.packed` so the unselected tail of the page is never decompressed.
#[expect(
    clippy::too_many_arguments,
    reason = "streamed PLAIN byte-array selective decode reusing caller state"
)]
pub(in super::super) fn select_plain_views_streamed(
    pages: &mut Pages,
    stream: &mut DecompressingPage,
    views: &mut Views,
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    values_start: usize,
    total_page_rows: usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
) -> Result<()> {
    let tile_step = stream.preferred_tile_bytes().max(32 << 10);
    let validate_utf8 = views.is_utf8();
    let mut source = StreamSource::new(pages, stream, tile_step);
    let est = page_supply(
        source.total_len().saturating_sub(values_start),
        sel.selected(),
        total_page_rows,
    );
    views.reserve_views(sel.selected())?;

    let mut val_pos = values_start;
    select_plain_bytes_from(
        nullable,
        validate_utf8,
        levels,
        &mut source,
        &mut val_pos,
        sel,
        scratch,
        batch,
        |row| match row {
            None => {
                views.push_null_view()?;
                Ok(DictEmit::Continue)
            }
            Some((_, slice)) => {
                views
                    .push_direct_pack_bytes(slice, est.max(slice.len()))
                    .map_err(|error| {
                        if validate_utf8 && !validate_run(slice) {
                            invalid_utf8()
                        } else {
                            error
                        }
                    })?;
                Ok(DictEmit::Continue)
            }
        },
    )?;
    Ok(())
}

/// Finds the next set bit in `valid_bits` at or after `from` (`from < len`).
#[inline]
fn next_valid_row(valid_bits: &[u8], nullable: bool, len: usize, from: usize) -> usize {
    if !nullable {
        return from;
    }
    let mut p = from;
    while p < len {
        let byte = valid_bits[p / 8] >> (p % 8);
        if byte != 0 {
            return (p + byte.trailing_zeros() as usize).min(len);
        }
        p = (p / 8 + 1) * 8;
    }
    len
}

/// Selective scan over `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY`:
/// - Skips leading unselected rows via `values.skip`.
/// - Tracks lengths/prefixes up to `last_end` (`len - trailing_zeros`) via a
///   single `each()` pass, skipping UTF-8 validation and output copies on
///   unselected rows.
/// - Skips trailing unselected rows via `values.skip`.
/// - Rewinds `levels` (leaving `values` positioned before the stopped item)
///   if `emit` returns [`DictEmit::Stop`].
pub(super) fn select_delta_bytes(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    values: &mut ByteValues<'_>,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    mut emit: impl FnMut(Option<(Option<usize>, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    let total = sel.len();
    let Some(bounds) = sel.selected_bounds() else {
        let valid = if nullable {
            levels.count_max(total)?
        } else {
            total
        };
        if valid > 0 {
            values.skip(valid)?;
        }
        return Ok(total);
    };
    let lead = bounds.start;
    let last_end = bounds.end;
    let trail = total - last_end;

    if lead > 0 {
        let lv = if nullable {
            levels.count_max(lead)?
        } else {
            lead
        };
        if lv > 0 {
            values.skip(lv)?;
        }
    }

    let active_len = last_end - lead;
    let saved_levels = nullable.then(|| levels.clone());
    let active_valid = if nullable {
        scratch.truncate(0);
        let nulls = levels.decode_validity(active_len, scratch)?;
        active_len - nulls
    } else {
        active_len
    };

    if active_valid == 0 {
        let sel_count = sel.selected();
        for _ in 0..sel_count {
            let _ = emit(None)?;
        }
        batch.null(sel_count);
        if trail > 0 {
            let tv = levels.count_max(trail)?;
            if tv > 0 {
                values.skip(tv)?;
            }
        }
        return Ok(total);
    }

    let valid_bits: &[u8] = if nullable { scratch.as_slice() } else { &[] };
    let mut row_idx = 0usize;
    let mut stop_rel: Option<usize> = None;

    let mut visit = |at_opt: Option<usize>, slice: &[u8]| -> Result<bool> {
        let bit_k = next_valid_row(valid_bits, nullable, active_len, row_idx);
        debug_assert!(bit_k < active_len);
        for r in row_idx..bit_k {
            if sel.bit(lead + r) {
                let _ = emit(None)?;
                batch.push_valid(false);
            }
        }
        if !sel.bit(lead + bit_k) {
            row_idx = bit_k + 1;
            return Ok(true);
        }
        match emit(Some((at_opt, slice)))? {
            DictEmit::Continue => {
                batch.push_valid(true);
                row_idx = bit_k + 1;
                Ok(true)
            }
            DictEmit::Stop => {
                stop_rel = Some(bit_k);
                Ok(false)
            }
        }
    };

    match values {
        ByteValues::Length(d) => {
            d.each(active_valid, |at, v| visit(Some(at), v))?;
        }
        ByteValues::Bytes(d) => {
            d.each(active_valid, |v| visit(None, v))?;
        }
    }

    if let Some(stop_bit) = stop_rel {
        if let Some(mut lv) = saved_levels {
            if stop_bit > 0 {
                lv.skip(stop_bit)?;
            }
            *levels = lv;
        }
        return Ok(lead + stop_bit);
    }

    for r in row_idx..active_len {
        if sel.bit(lead + r) {
            let _ = emit(None)?;
            batch.push_valid(false);
        }
    }
    if trail > 0 {
        let tv = if nullable {
            levels.count_max(trail)?
        } else {
            trail
        };
        if tv > 0 {
            values.skip(tv)?;
        }
    }
    Ok(total)
}
