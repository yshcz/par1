//! Sparse streaming resolution of `PLAIN` `BYTE_ARRAY` dictionary pages into
//! `DirectPack` byte views ([`Views`] and [`LossyViews`]).
//!
//! When a selective read references only a small fraction of a large
//! dictionary page, resolves only the referenced keys in a single framing walk
//! up to `max_key` without constructing a full `ViewDictionary` or pinning the
//! dictionary page in the output batch. On streaming codecs without trailing
//! content checksums (`!DecompressingPage::must_finish()`), decompression stops
//! as soon as `max_key` is read and the pooled buffer and decompressor return
//! immediately to [`PagePool`](crate::page::PagePool).

use par1_format::errors::{ParquetError, Result};
use par1_kernel::spread::spread_in_place;
use par1_kernel::utf8::validate_run;

use super::lossy::{replaced_len, write_replaced};
use super::utf8_run::invalid_utf8;
use super::views::Views;
use crate::page::{DecompressingPage, DictionaryHeader, Pages};
use crate::value::{Slots, SparseDictCursor, reserve};

/// UTF-8 handling policy for sparse `PLAIN` byte-array dictionary resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SparseUtf8Mode {
    /// Binary views: no UTF-8 check.
    Binary,
    /// Strict UTF-8: invalid bytes on a referenced entry return an error.
    Strict,
    /// Lossy UTF-8 replacement: valid referenced entries pack directly; invalid
    /// sequences become `U+FFFD`.
    Replace,
}

#[inline(always)]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[cold]
fn refill_stream(
    pages: &Pages,
    dp: &mut DecompressingPage,
    need: usize,
    entry: usize,
    dict_len: usize,
) -> Result<()> {
    let tile = dp.preferred_tile_bytes().max(64 << 10);
    let target = need.max(dp.avail_len().saturating_add(tile));
    pages.fill_decompressing_to(dp, target)?;
    if need > dp.avail_len() {
        return Err(truncated_dict(entry, dict_len, dp.avail_len()));
    }
    Ok(())
}

#[inline]
fn ensure_stream(
    pages: &Pages,
    dp: &mut DecompressingPage,
    need: usize,
    entry: usize,
    dict_len: usize,
) -> Result<()> {
    if need > dp.avail_len() {
        refill_stream(pages, dp, need, entry, dict_len)?;
    }
    Ok(())
}

/// Sticky per-dictionary stride classification shared across all gaps of a
/// sparse resolution pass.
///
/// Probed once on the first gap of `>= 8` entries: fixed-width dictionaries
/// (such as 36-byte UUIDs) validate 8 entries in parallel with loop-invariant
/// stride, while variable-length dictionaries latch `Variable` and run a tight
/// 4-instruction inline scalar loop without per-entry probing overhead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StrideMode {
    Probe,
    Fixed(u32),
    Variable,
}

#[inline(always)]
fn skip_plain_entries_slice(
    buf: &[u8],
    pos: &mut usize,
    cur_entry: &mut usize,
    mut rem: usize,
    dict_len: usize,
    stride_mode: &mut StrideMode,
) -> Result<()> {
    let mut p = *pos;
    let start_entry = *cur_entry;
    let start_rem = rem;
    let buf_len = buf.len();

    if *stride_mode == StrideMode::Probe && rem >= 8 && buf_len - p >= 4 {
        let w = read_u32_le(buf, p);
        if let Some(stride) = (w as usize).checked_add(4)
            && let Some(step) = stride.checked_mul(8)
            && buf_len - p >= step
        {
            if read_u32_le(buf, p + stride) == w {
                *stride_mode = StrideMode::Fixed(w);
            } else {
                *stride_mode = StrideMode::Variable;
                p += stride;
                rem -= 1;
            }
        }
    }

    if let StrideMode::Fixed(w) = *stride_mode
        && rem >= 8
        && let Some(stride) = (w as usize).checked_add(4)
        && let Some(step) = stride.checked_mul(8)
    {
        let s2 = stride + stride;
        let s3 = s2 + stride;
        let s4 = s2 + s2;
        let s5 = s4 + stride;
        let s6 = s4 + s2;
        let s7 = s4 + s3;
        while rem >= 8 && buf_len - p >= step {
            let win = &buf[p..p + step];
            let diff = (read_u32_le(win, 0) ^ w)
                | (read_u32_le(win, stride) ^ w)
                | (read_u32_le(win, s2) ^ w)
                | (read_u32_le(win, s3) ^ w)
                | (read_u32_le(win, s4) ^ w)
                | (read_u32_le(win, s5) ^ w)
                | (read_u32_le(win, s6) ^ w)
                | (read_u32_le(win, s7) ^ w);
            if diff != 0 {
                *stride_mode = StrideMode::Variable;
                break;
            }
            p += step;
            rem -= 8;
        }
    }

    while rem > 0 {
        let avail = buf_len - p;
        if avail < 4 {
            return Err(truncated_dict(
                start_entry + (start_rem - rem),
                dict_len,
                buf_len,
            ));
        }
        let len = read_u32_le(buf, p) as usize;
        if len > avail - 4 {
            return Err(truncated_dict(
                start_entry + (start_rem - rem),
                dict_len,
                buf_len,
            ));
        }
        p += 4 + len;
        rem -= 1;
    }

    *pos = p;
    *cur_entry = start_entry + start_rem;
    Ok(())
}

#[inline(always)]
fn skip_plain_entries_stream(
    pages: &Pages,
    dp: &mut DecompressingPage,
    pos: &mut usize,
    cur_entry: &mut usize,
    mut rem: usize,
    dict_len: usize,
    stride_mode: &mut StrideMode,
) -> Result<()> {
    let mut p = *pos;
    let start_entry = *cur_entry;
    let start_rem = rem;

    while rem > 0 {
        {
            let avail = dp.avail();
            let avail_len = avail.len();

            if *stride_mode == StrideMode::Probe && rem >= 8 && avail_len - p >= 4 {
                let w = read_u32_le(avail, p);
                if let Some(stride) = (w as usize).checked_add(4)
                    && let Some(step) = stride.checked_mul(8)
                    && avail_len - p >= step
                {
                    if read_u32_le(avail, p + stride) == w {
                        *stride_mode = StrideMode::Fixed(w);
                    } else {
                        *stride_mode = StrideMode::Variable;
                        p += stride;
                        rem -= 1;
                    }
                }
            }

            if let StrideMode::Fixed(w) = *stride_mode
                && rem >= 8
                && let Some(stride) = (w as usize).checked_add(4)
                && let Some(step) = stride.checked_mul(8)
            {
                let s2 = stride + stride;
                let s3 = s2 + stride;
                let s4 = s2 + s2;
                let s5 = s4 + stride;
                let s6 = s4 + s2;
                let s7 = s4 + s3;
                while rem >= 8 && avail_len - p >= step {
                    let win = &avail[p..p + step];
                    let diff = (read_u32_le(win, 0) ^ w)
                        | (read_u32_le(win, stride) ^ w)
                        | (read_u32_le(win, s2) ^ w)
                        | (read_u32_le(win, s3) ^ w)
                        | (read_u32_le(win, s4) ^ w)
                        | (read_u32_le(win, s5) ^ w)
                        | (read_u32_le(win, s6) ^ w)
                        | (read_u32_le(win, s7) ^ w);
                    if diff != 0 {
                        *stride_mode = StrideMode::Variable;
                        break;
                    }
                    p += step;
                    rem -= 8;
                }
            }

            // Tight in-buffer variable-length loop across the entire already-
            // decompressed tile before touching cold stream refill.
            while rem > 0 {
                let left = avail_len - p;
                if left < 4 {
                    break;
                }
                let len = read_u32_le(avail, p) as usize;
                if len > left - 4 {
                    break;
                }
                p += 4 + len;
                rem -= 1;
            }
        }

        if rem == 0 {
            break;
        }

        let entry = start_entry + (start_rem - rem);
        let Some(header_end) = p.checked_add(4) else {
            return Err(truncated_dict(entry, dict_len, dp.avail_len()));
        };
        ensure_stream(pages, dp, header_end, entry, dict_len)?;
        let len = read_u32_le(dp.avail(), p) as usize;
        let Some(val_end) = header_end.checked_add(len) else {
            return Err(truncated_dict(entry, dict_len, dp.avail_len()));
        };
        ensure_stream(pages, dp, val_end, entry, dict_len)?;
        p = val_end;
        rem -= 1;
    }

    *pos = p;
    *cur_entry = start_entry + start_rem;
    Ok(())
}

#[inline]
fn pack_sparse_entry(
    views: &mut Views,
    val: &[u8],
    est_bytes: usize,
    utf8_mode: SparseUtf8Mode,
    replaced_scratch: &mut Vec<u8>,
) -> Result<u128> {
    match utf8_mode {
        SparseUtf8Mode::Binary => views.pack_direct_view(val, est_bytes),
        SparseUtf8Mode::Strict => {
            if !validate_run(val) {
                return Err(invalid_utf8());
            }
            views.pack_direct_view(val, est_bytes)
        }
        SparseUtf8Mode::Replace => {
            if validate_run(val) {
                views.pack_direct_view(val, est_bytes)
            } else {
                replaced_scratch.clear();
                let rep_len = replaced_len(val);
                write_replaced(val, rep_len, replaced_scratch)?;
                views.pack_direct_view(replaced_scratch, est_bytes)
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SparseResolveSpec<'a> {
    dict_len: usize,
    order: &'a [(u32, u32)],
    start_view: usize,
    est_bytes: usize,
    utf8_mode: SparseUtf8Mode,
}

fn resolve_from_slice(views: &mut Views, buf: &[u8], spec: SparseResolveSpec<'_>) -> Result<()> {
    let mut pos = 0usize;
    let mut cur_entry = 0usize;
    let mut oi = 0usize;
    let mut stride_mode = StrideMode::Probe;
    let mut replaced_scratch = Vec::new();
    let buf_len = buf.len();

    while oi < spec.order.len() {
        let key_u32 = spec.order[oi].0;
        let target_key = key_u32 as usize;
        let gap = target_key - cur_entry;
        if gap > 0 {
            skip_plain_entries_slice(
                buf,
                &mut pos,
                &mut cur_entry,
                gap,
                spec.dict_len,
                &mut stride_mode,
            )?;
        }

        if buf_len - pos < 4 {
            return Err(truncated_dict(cur_entry, spec.dict_len, buf_len));
        }
        let len = read_u32_le(buf, pos) as usize;
        let val_start = pos + 4;
        let Some(val_end) = val_start.checked_add(len) else {
            return Err(truncated_dict(cur_entry, spec.dict_len, buf_len));
        };
        if val_end > buf_len {
            return Err(truncated_dict(cur_entry, spec.dict_len, buf_len));
        }

        let val = &buf[val_start..val_end];
        let view = pack_sparse_entry(
            views,
            val,
            spec.est_bytes,
            spec.utf8_mode,
            &mut replaced_scratch,
        )?;
        let dst = views.views_tail_mut(spec.start_view);
        while oi < spec.order.len() && spec.order[oi].0 == key_u32 {
            dst[spec.order[oi].1 as usize] = view;
            oi += 1;
        }
        pos = val_end;
        cur_entry += 1;
    }
    Ok(())
}

fn resolve_from_stream(
    views: &mut Views,
    pages: &Pages,
    dp: &mut DecompressingPage,
    spec: SparseResolveSpec<'_>,
) -> Result<()> {
    let mut pos = 0usize;
    let mut cur_entry = 0usize;
    let mut oi = 0usize;
    let mut stride_mode = StrideMode::Probe;
    let mut replaced_scratch = Vec::new();

    while oi < spec.order.len() {
        let key_u32 = spec.order[oi].0;
        let target_key = key_u32 as usize;
        let gap = target_key - cur_entry;
        if gap > 0 {
            skip_plain_entries_stream(
                pages,
                dp,
                &mut pos,
                &mut cur_entry,
                gap,
                spec.dict_len,
                &mut stride_mode,
            )?;
        }

        let Some(header_end) = pos.checked_add(4) else {
            return Err(truncated_dict(cur_entry, spec.dict_len, dp.avail_len()));
        };
        ensure_stream(pages, dp, header_end, cur_entry, spec.dict_len)?;
        let len = read_u32_le(dp.avail(), pos) as usize;
        let val_start = header_end;
        let Some(val_end) = val_start.checked_add(len) else {
            return Err(truncated_dict(cur_entry, spec.dict_len, dp.avail_len()));
        };
        ensure_stream(pages, dp, val_end, cur_entry, spec.dict_len)?;

        let val = &dp.avail()[val_start..val_end];
        let view = pack_sparse_entry(
            views,
            val,
            spec.est_bytes,
            spec.utf8_mode,
            &mut replaced_scratch,
        )?;
        let dst = views.views_tail_mut(spec.start_view);
        while oi < spec.order.len() && spec.order[oi].0 == key_u32 {
            dst[spec.order[oi].1 as usize] = view;
            oi += 1;
        }
        pos = val_end;
        cur_entry += 1;
    }
    Ok(())
}

#[cold]
fn truncated_dict(entry: usize, dict_len: usize, bytes: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
        "PLAIN byte-array dictionary page ended at entry {entry} of {dict_len} ({bytes} bytes)"
    ))
}

#[cold]
fn key_out_of_range(key: u32, dict_len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "dictionary index {key} out of range for dictionary of {dict_len} entries"
    ))
}

/// Resolves `keys` (valid dictionary indices for `slots` output slots) from
/// `dict_header` into `views` via `DirectPack`, leaving `Dictionary::decoded`
/// untouched.
#[expect(
    clippy::too_many_arguments,
    reason = "sparse resolution context with optional resumable cursor output"
)]
pub(super) fn resolve_sparse_dict_views(
    views: &mut Views,
    pages: &mut Pages,
    dict_header: &DictionaryHeader,
    keys: &[u32],
    slots: usize,
    slots_validity: Option<&[u8]>,
    utf8_mode: SparseUtf8Mode,
    cursor_out: Option<&mut Option<SparseDictCursor>>,
) -> Result<()> {
    if keys.is_empty() {
        return views.nulls_raw(slots);
    }

    let dict_len = dict_header.num_values as usize;
    if u32::try_from(keys.len()).is_err() {
        return Err(ParquetError::general_fmt(format_args!(
            "sparse dictionary batch of {} keys overflows u32",
            keys.len()
        )));
    }
    let mut order: Vec<(u32, u32)> = Vec::new();
    reserve(&mut order, keys.len())?;
    for (idx, &k) in keys.iter().enumerate() {
        order.push((k, idx as u32));
    }
    par1_ir::sort::sort_u32_pairs_by_first(&mut order);

    let max_key_u32 = order.last().expect("keys non-empty").0;
    let max_key = max_key_u32 as usize;
    if max_key >= dict_len {
        return Err(key_out_of_range(max_key_u32, dict_len));
    }

    let avg_bytes = dict_header
        .body
        .uncompressed_size()
        .checked_div(dict_len)
        .unwrap_or(16)
        .saturating_sub(4)
        .max(16);
    let est_bytes = keys.len().saturating_mul(avg_bytes);

    let start_view = views.views_len();
    views.reserve_and_extend_zero_views(slots, keys.len())?;

    let spec = SparseResolveSpec {
        dict_len,
        order: &order,
        start_view,
        est_bytes,
        utf8_mode,
    };

    // Stream-decompress only the prefix through `max_key` when `max_key` falls
    // meaningfully before the end of the dictionary and the stream does not
    // require full verification (e.g. ZSTD without a content checksum). For
    // large multi-block dictionaries (> 256 KiB uncompressed), stream up to
    // 15/16 so the final 128 KiB block can still be skipped. When `must_finish`
    // is set, decompress to completion so checksums are always verified and run
    // the specialized slice resolver directly on `avail`. Retain the cursor
    // only when `cursor_out` is provided (more rows remain in the chunk);
    // otherwise release transient buffers immediately to the pool.
    let uncomp = dict_header.body.uncompressed_size();
    let want_stream = pages.supports_streaming(&dict_header.body)
        && if uncomp > (256 << 10) {
            max_key.saturating_add(1).saturating_mul(16) < dict_len.saturating_mul(15)
        } else {
            max_key.saturating_add(1).saturating_mul(8) < dict_len.saturating_mul(7)
        };
    if want_stream && let Some(mut dp) = pages.begin_decompress(&dict_header.body)? {
        if dp.must_finish() {
            pages.finish_decompressing(&mut dp)?;
            resolve_from_slice(views, dp.avail(), spec)?;
        } else {
            resolve_from_stream(views, pages, &mut dp, spec)?;
        }
        if let Some(slot) = cursor_out {
            *slot = Some(if dp.is_done() {
                SparseDictCursor::Full(dp.into_page_buffer()?)
            } else {
                SparseDictCursor::Stream(Box::new(dp))
            });
        } else {
            drop(dp);
        }
    } else {
        let buf = pages.body(&dict_header.body)?;
        resolve_from_slice(views, buf.as_slice(), spec)?;
        if let Some(slot) = cursor_out {
            *slot = Some(SparseDictCursor::Full(buf));
        } else {
            drop(buf);
        }
    }

    if let Some(bits) = slots_validity {
        let slots_spec = Slots {
            bits,
            len: slots,
            valid: keys.len(),
        };
        spread_in_place(
            views.views_vec_mut(),
            start_view,
            &slots_spec.validity(slots)?,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{
        DataPageV1Header, DictionaryPageHeader, encode_data_page_v1_header,
        encode_dictionary_page_header,
    };
    use par1_format::types::{Compression, CompressionCodec, Encoding};
    use par1_ir::IrData;
    use par1_ir::bitmap::BitBufferBuilder;
    use par1_ir::buffer::IrBuf;
    use par1_ir::schema::IrType;

    use super::*;
    use crate::flat::{FlatLeaf, FlatLeafDecode};
    use crate::nested::leaf::{LeafBatch, LeafShape, LevelCost, NestedLeaf, NestedLeafDecode};
    use crate::page::Page;
    use crate::selection::WindowSelection;
    use crate::value::ValueDecoder;
    use crate::value::bytes::LossyViews;
    use crate::value::fixed::{Fixed, Native};

    fn encode_plain_bytes(entries: &[&[u8]]) -> Vec<u8> {
        let mut out = Vec::new();
        for e in entries {
            out.extend_from_slice(&(e.len() as u32).to_le_bytes());
            out.extend_from_slice(e);
        }
        out
    }

    fn make_dict_header_pages(
        compressed_body: Vec<u8>,
        uncompressed_len: usize,
        num_values: u32,
        codec: CompressionCodec,
        verify_checksums: bool,
    ) -> (Pages, DictionaryHeader) {
        let mut chunk = Vec::new();
        encode_dictionary_page_header(
            &mut chunk,
            &DictionaryPageHeader {
                uncompressed_size: uncompressed_len,
                compressed_size: compressed_body.len(),
                crc: None,
                num_values,
                encoding: Encoding::PLAIN,
                is_sorted: false,
            },
        )
        .unwrap();
        chunk.extend_from_slice(&compressed_body);
        let decomp = Decompressor::try_new(codec).unwrap();
        let mut pages = Pages::new(
            Bytes::from(chunk),
            0,
            u64::from(num_values).max(1),
            decomp,
            16 << 20,
            verify_checksums,
        );
        let Some(Page::Dictionary(hdr)) = pages.next().unwrap() else {
            panic!("expected dictionary page");
        };
        (pages, hdr)
    }

    fn view_bytes(col: &par1_ir::IrColumn) -> Vec<Option<Vec<u8>>> {
        let (views, buffers) = match col.data() {
            IrData::BinaryView(leaf) => (leaf.as_slice(), leaf.buffers()),
            IrData::Utf8View(leaf) => (leaf.as_slice(), leaf.buffers()),
            _ => panic!("expected View column"),
        };
        let nulls = col.mask();
        (0..col.len())
            .map(|i| {
                if nulls.is_some_and(|m| !m.is_valid(i)) {
                    return None;
                }
                let v = views[i];
                let len = (v as u32) as usize;
                if len <= 12 {
                    let raw = v.to_le_bytes();
                    Some(raw[4..4 + len].to_vec())
                } else {
                    let buf_idx = ((v >> 64) as u32) as usize;
                    let off = ((v >> 96) as u32) as usize;
                    Some(buffers[buf_idx].as_bytes()[off..off + len].to_vec())
                }
            })
            .collect()
    }

    #[test]
    fn sparse_dict_views_strict_binary_lossy_dedup_and_zero_valid() {
        let mut owned: Vec<Vec<u8>> = (0..512)
            .map(|i| {
                if i % 4 == 0 {
                    format!("s{i}").into_bytes()
                } else {
                    format!("long_dictionary_entry_{i:04}_beyond_inline_12b").into_bytes()
                }
            })
            .collect();
        // Inject an unreferenced invalid UTF-8 entry (index 100) and a
        // referenced invalid UTF-8 entry (index 25).
        owned[100] = b"unselected_\xff_invalid_utf8_long_payload".to_vec();
        owned[25] = b"selected_\xff_bad_utf8_long_payload".to_vec();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let raw = encode_plain_bytes(&slices);

        let mut comp = Compressor::try_new(Compression::ZSTD(Default::default()))
            .unwrap()
            .unwrap();
        let mut zstd_body = Vec::new();
        comp.compress(&raw, &mut zstd_body).unwrap();

        // 1. Zero-valid fast path decompresses ZERO dictionary pages.
        let (mut pages, hdr) = make_dict_header_pages(
            zstd_body.clone(),
            raw.len(),
            slices.len() as u32,
            CompressionCodec::ZSTD,
            false,
        );
        let mut v_zero = Views::new(true);
        v_zero
            .resolve_sparse_dict(&mut pages, &hdr, &[], 5, None, None)
            .unwrap();
        assert_eq!(pages.take_metrics().pages_decompressed, 0);
        let col_zero = v_zero.finish_selected_ir(5, None).unwrap();
        assert_eq!(col_zero.len(), 5);

        // 2. Strict UTF-8 with valid referenced keys (duplicate keys + nulls),
        //    ignoring unreferenced invalid UTF-8 at index 100.
        let keys_valid = [3u32, 0, 3, 12, 3];
        let mut val_bits = BitBufferBuilder::new(7);
        for b in [true, false, true, true, false, true, true] {
            val_bits.append(b);
        }
        let (mut pages, hdr) = make_dict_header_pages(
            zstd_body.clone(),
            raw.len(),
            slices.len() as u32,
            CompressionCodec::ZSTD,
            false,
        );
        let mut v_strict = Views::new(true);
        v_strict
            .resolve_sparse_dict(
                &mut pages,
                &hdr,
                &keys_valid,
                7,
                Some(val_bits.as_slice()),
                None,
            )
            .unwrap();
        let mut nulls_b = BitBufferBuilder::new(7);
        for b in [true, false, true, true, false, true, true] {
            nulls_b.append(b);
        }
        let col = v_strict
            .finish_selected_ir(7, par1_ir::Validity::from_bitmap(nulls_b.finish_bitmap()))
            .unwrap();
        let got = view_bytes(&col);
        assert_eq!(
            got,
            vec![
                Some(owned[3].clone()),
                None,
                Some(owned[0].clone()),
                Some(owned[3].clone()),
                None,
                Some(owned[12].clone()),
                Some(owned[3].clone()),
            ]
        );
        // Compact DirectPack: duplicate key 3 packed ONCE, zero full dict pinned.
        let buffers = match col.data() {
            IrData::BinaryView(leaf) => Some(leaf.buffers()),
            IrData::Utf8View(leaf) => Some(leaf.buffers()),
            _ => None,
        };
        if let Some(buffers) = buffers {
            let total_buf_bytes: usize = buffers.iter().map(|b| b.len()).sum();
            assert!(
                total_buf_bytes < 512,
                "expected compact DirectPack arena, got {total_buf_bytes} bytes"
            );
        }

        // 3. Referenced invalid UTF-8 entry (key 25):
        //    - Strict rejects,
        //    - Binary keeps raw bytes,
        //    - LossyViews replaces with U+FFFD.
        let keys_bad = [3u32, 25, 25];
        let (mut pages, hdr) = make_dict_header_pages(
            zstd_body.clone(),
            raw.len(),
            slices.len() as u32,
            CompressionCodec::ZSTD,
            false,
        );
        let mut v_strict_err = Views::new(true);
        assert!(
            v_strict_err
                .resolve_sparse_dict(&mut pages, &hdr, &keys_bad, 3, None, None)
                .is_err()
        );

        let (mut pages, hdr) = make_dict_header_pages(
            zstd_body.clone(),
            raw.len(),
            slices.len() as u32,
            CompressionCodec::ZSTD,
            false,
        );
        let mut v_bin = Views::new(false);
        v_bin
            .resolve_sparse_dict(&mut pages, &hdr, &keys_bad, 3, None, None)
            .unwrap();
        let col_bin = v_bin.finish_selected_ir(3, None).unwrap();
        assert_eq!(
            view_bytes(&col_bin),
            vec![
                Some(owned[3].clone()),
                Some(owned[25].clone()),
                Some(owned[25].clone()),
            ]
        );

        let (mut pages, hdr) = make_dict_header_pages(
            zstd_body,
            raw.len(),
            slices.len() as u32,
            CompressionCodec::ZSTD,
            false,
        );
        let mut v_lossy = LossyViews::new();
        v_lossy
            .resolve_sparse_dict(&mut pages, &hdr, &keys_bad, 3, None, None)
            .unwrap();
        let col_lossy = v_lossy.finish_selected_ir(3, None).unwrap();
        let replaced = "selected_\u{FFFD}_bad_utf8_long_payload"
            .as_bytes()
            .to_vec();
        assert_eq!(
            view_bytes(&col_lossy),
            vec![
                Some(owned[3].clone()),
                Some(replaced.clone()),
                Some(replaced),
            ]
        );
    }

    #[test]
    fn sparse_dict_streaming_tail_skip_must_finish_oob_and_truncation() {
        // 2048 entries of ~150 bytes (~315 KiB uncompressed, > 2 ZSTD 128 KiB blocks).
        let owned: Vec<Vec<u8>> = (0..2048)
            .map(|i| format!("entry_{i:04}_{}", "x".repeat(140)).into_bytes())
            .collect();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let raw = encode_plain_bytes(&slices);

        let mut comp = Compressor::try_new(Compression::ZSTD(Default::default()))
            .unwrap()
            .unwrap();
        let mut single_frame = Vec::new();
        comp.compress(&raw, &mut single_frame).unwrap();

        // 1. Out-of-range key rejected BEFORE decompressing dictionary.
        let (mut pages, hdr) = make_dict_header_pages(
            single_frame.clone(),
            raw.len(),
            slices.len() as u32,
            CompressionCodec::ZSTD,
            false,
        );
        let mut v = Views::new(true);
        assert!(
            v.resolve_sparse_dict(&mut pages, &hdr, &[2048], 1, None, None)
                .is_err()
        );
        assert_eq!(pages.take_metrics().pages_decompressed, 0);

        // 2. Unchecksummed single-frame ZSTD skips dead tail even with
        //    `verify_checksums = true`: corrupting the trailing compressed
        //    bytes (well past entry 5) still resolves key 5.
        assert_eq!(
            single_frame[4] & 0x04,
            0,
            "default ZSTD frame should not carry a content checksum"
        );
        let mut tail_corrupt = single_frame.clone();
        let len = tail_corrupt.len();
        for b in &mut tail_corrupt[len - 16..] {
            *b ^= 0xFF;
        }
        let (mut pages, hdr) = make_dict_header_pages(
            tail_corrupt,
            raw.len(),
            slices.len() as u32,
            CompressionCodec::ZSTD,
            true,
        );
        let mut v_stream = Views::new(true);
        v_stream
            .resolve_sparse_dict(&mut pages, &hdr, &[5], 1, None, None)
            .unwrap();
        let col = v_stream.finish_selected_ir(1, None).unwrap();
        assert_eq!(view_bytes(&col), vec![Some(owned[5].clone())]);

        // 3. Checksummed ZSTD frame (`Content_Checksum_flag` bit 2 set in
        //    Frame_Header_Descriptor) sets `must_finish() == true` when
        //    `verify_checksums = true`: appending a bogus 4-byte content
        //    checksum MUST fail even when only key 5 is requested.
        let mut checksummed = single_frame;
        checksummed[4] |= 0x04;
        checksummed.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

        let (mut pages, hdr) = make_dict_header_pages(
            checksummed,
            raw.len(),
            slices.len() as u32,
            CompressionCodec::ZSTD,
            true,
        );
        let mut v_must = Views::new(true);
        assert!(
            v_must
                .resolve_sparse_dict(&mut pages, &hdr, &[5], 1, None, None)
                .is_err(),
            "must_finish() stream must verify trailing content checksum"
        );

        // 4. Truncated dictionary page returns EOF cleanly.
        let trunc = raw[..100].to_vec();
        let (mut pages, hdr) = make_dict_header_pages(
            trunc.clone(),
            trunc.len(),
            slices.len() as u32,
            CompressionCodec::UNCOMPRESSED,
            false,
        );
        let mut v_eof = Views::new(true);
        assert!(matches!(
            (v_eof.resolve_sparse_dict(&mut pages, &hdr, &[50], 1, None, None))
                .as_ref()
                .map_err(|e| e.kind()),
            Err(par1_format::errors::ParquetErrorKind::EOF(_))
        ));
    }

    fn build_zstd_i32_dict_chunk(
        dict_vals: &[i32],
        keys: &[u32],
        def_levels: Option<&[u8]>,
    ) -> Bytes {
        let dict_raw: Vec<u8> = dict_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut comp = Compressor::try_new(Compression::ZSTD(Default::default()))
            .unwrap()
            .unwrap();
        let mut dict_comp = Vec::new();
        comp.compress(&dict_raw, &mut dict_comp).unwrap();

        let mut chunk = Vec::new();
        encode_dictionary_page_header(
            &mut chunk,
            &DictionaryPageHeader {
                uncompressed_size: dict_raw.len(),
                compressed_size: dict_comp.len(),
                crc: None,
                num_values: dict_vals.len() as u32,
                encoding: Encoding::PLAIN,
                is_sorted: false,
            },
        )
        .unwrap();
        chunk.extend_from_slice(&dict_comp);

        let max_key = dict_vals.len().saturating_sub(1) as u32;
        let bit_width = (32 - max_key.leading_zeros()).max(1) as u8;
        let width_bytes = usize::from(bit_width.div_ceil(8));
        let mut data_raw = Vec::new();
        let num_rows = if let Some(defs) = def_levels {
            let mut rle = Vec::new();
            par1_kernel::rle::encode_levels(defs, 1, &mut rle).unwrap();
            data_raw.extend_from_slice(&(rle.len() as u32).to_le_bytes());
            data_raw.extend_from_slice(&rle);
            defs.len()
        } else {
            keys.len()
        };
        data_raw.push(bit_width);
        for &k in keys {
            data_raw.push(2); // RLE run of length 1
            data_raw.extend_from_slice(&k.to_le_bytes()[..width_bytes]);
        }
        let mut data_comp = Vec::new();
        comp.compress(&data_raw, &mut data_comp).unwrap();
        encode_data_page_v1_header(
            &mut chunk,
            &DataPageV1Header {
                uncompressed_size: data_raw.len(),
                compressed_size: data_comp.len(),
                crc: None,
                num_values: num_rows as u32,
                encoding: Encoding::RLE_DICTIONARY,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        chunk.extend_from_slice(&data_comp);
        Bytes::from(chunk)
    }

    #[test]
    fn sparse_dict_fixed_and_sparse_then_dense_reuse_on_flat_and_nested() {
        use arrow_buffer::BooleanBuffer;

        let dict_vals: Vec<i32> = (0..512).map(|i| i * 10 - 500).collect();
        let num_rows = 600usize;
        let keys: Vec<u32> = (0..num_rows).map(|i| (i % 512) as u32).collect();
        let chunk = build_zstd_i32_dict_chunk(&dict_vals, &keys, None);

        // 1. FlatLeaf: Window 0 sparse (4 hits in rows 0..100) stays on sparse
        //    dict, then Window 1 dense (rows 100..600) transitions cleanly to
        //    full dictionary decode.
        let pages = Pages::new(
            chunk,
            0,
            num_rows as u64,
            Decompressor::try_new(CompressionCodec::ZSTD).unwrap(),
            16 << 20,
            false,
        );
        let mut flat = FlatLeaf::new(
            pages,
            num_rows as u64,
            0,
            Fixed::new(Native::<i32>::new(), IrType::Int32, IrBuf::into_raw),
        );
        let sparse_sel = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(
            (0..100)
                .map(|i| matches!(i, 3 | 17 | 42 | 95))
                .collect::<Vec<_>>(),
        ));
        let (col0, consumed0) = flat
            .read_selected(&sparse_sel, &IrType::Int32, true)
            .unwrap();
        assert_eq!(consumed0, 100);
        let IrData::Int32(buf0) = col0.data() else {
            panic!("expected Int32");
        };
        let vals0 = &buf0.as_slice()[col0.offset()..col0.offset() + col0.len()];
        assert_eq!(
            vals0,
            &[dict_vals[3], dict_vals[17], dict_vals[42], dict_vals[95]]
        );

        let (col1, consumed1) = flat
            .read_selected(&WindowSelection::All(500), &IrType::Int32, true)
            .unwrap();
        assert_eq!(consumed1, 500);
        let IrData::Int32(buf1) = col1.data() else {
            panic!("expected Int32");
        };
        let vals1 = &buf1.as_slice()[col1.offset()..col1.offset() + col1.len()];
        let expected1: Vec<i32> = (100..600).map(|i| dict_vals[i % 512]).collect();
        assert_eq!(vals1, expected1.as_slice());

        // 2. NestedLeaf (non-repeated nullable leaf): sparse window selecting
        //    only null rows skips dictionary decompression completely.
        let defs: Vec<u8> = (0..100).map(|i| u8::from(i % 2 == 1)).collect();
        let valid_keys: Vec<u32> = (0..50u32).collect();
        let nullable_chunk = build_zstd_i32_dict_chunk(&dict_vals, &valid_keys, Some(&defs));
        let shape = LeafShape {
            max_def: 1,
            list_defs: vec![],
            nullable: true,
            cost: LevelCost {
                base: 16,
                by_def: vec![32, 32],
                by_rep: vec![0],
                value: 0,
                value_scale: 8,
                weight: 6,
            },
            tables: None,
        };
        let pages = Pages::new(
            nullable_chunk,
            0,
            100,
            Decompressor::try_new(CompressionCodec::ZSTD).unwrap(),
            16 << 20,
            false,
        );
        let mut nested = NestedLeaf::new(
            pages,
            100,
            shape,
            Box::new(Fixed::new(
                Native::<i32>::new(),
                IrType::Int32,
                IrBuf::into_raw,
            )),
        );
        // Select even rows 0, 2, 4 (all def == 0 -> all NULL).
        nested.begin_selected(true, 3, 100);
        assert_eq!(nested.take_selected(1).unwrap(), 1);
        assert_eq!(nested.skip(1).unwrap(), 1);
        assert_eq!(nested.take_selected(1).unwrap(), 1);
        assert_eq!(nested.skip(1).unwrap(), 1);
        assert_eq!(nested.take_selected(1).unwrap(), 1);
        let mut batch = LeafBatch::default();
        nested.finish_selected(&mut batch).unwrap();
        assert_eq!(batch.rows, 3);
        let col = batch.values.take().unwrap();
        assert_eq!(col.len(), 3);
        assert_eq!(col.null_count(), 3);
        // Only the 1 data page was decompressed; the ZSTD dictionary page was
        // never decompressed.
        assert_eq!(nested.take_page_metrics().pages_decompressed, 1);

        // Subsequent dense read on the remaining rows resolves the dictionary
        // cleanly and produces exact values.
        nested.read(10, &mut batch).unwrap();
        assert_eq!(batch.rows, 10);
        let col_dense = batch.values.take().unwrap();
        assert_eq!(col_dense.len(), 10);
        assert_eq!(col_dense.null_count(), 5);
        let IrData::Int32(dense_buf) = col_dense.data() else {
            panic!("expected Int32");
        };
        let dense_slice =
            &dense_buf.as_slice()[col_dense.offset()..col_dense.offset() + col_dense.len()];
        for (idx, row) in (5usize..15).enumerate() {
            if row % 2 == 1 {
                assert_eq!(dense_slice[idx], dict_vals[row / 2]);
            }
        }
    }

    fn build_zstd_utf8_dict_chunk(dict_entries: &[&[u8]], keys: &[u32]) -> Bytes {
        let dict_raw = encode_plain_bytes(dict_entries);
        let mut comp = Compressor::try_new(Compression::ZSTD(Default::default()))
            .unwrap()
            .unwrap();
        let mut dict_comp = Vec::new();
        comp.compress(&dict_raw, &mut dict_comp).unwrap();

        let max_key = dict_entries.len().saturating_sub(1) as u32;
        let bit_width = (32 - max_key.leading_zeros()).max(1) as u8;
        let width_bytes = usize::from(bit_width.div_ceil(8));
        let mut data_raw = Vec::new();
        data_raw.push(bit_width);
        for &k in keys {
            data_raw.push(2); // RLE run of length 1
            data_raw.extend_from_slice(&k.to_le_bytes()[..width_bytes]);
        }
        let mut data_comp = Vec::new();
        comp.compress(&data_raw, &mut data_comp).unwrap();

        let mut chunk = Vec::new();
        encode_dictionary_page_header(
            &mut chunk,
            &DictionaryPageHeader {
                uncompressed_size: dict_raw.len(),
                compressed_size: dict_comp.len(),
                crc: None,
                num_values: dict_entries.len() as u32,
                encoding: Encoding::PLAIN,
                is_sorted: false,
            },
        )
        .unwrap();
        chunk.extend_from_slice(&dict_comp);
        encode_data_page_v1_header(
            &mut chunk,
            &DataPageV1Header {
                uncompressed_size: data_raw.len(),
                compressed_size: data_comp.len(),
                crc: None,
                num_values: keys.len() as u32,
                encoding: Encoding::RLE_DICTIONARY,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        chunk.extend_from_slice(&data_comp);
        Bytes::from(chunk)
    }

    #[test]
    fn nested_leaf_retained_dict_keys_page_caches_dict_across_multi_batch_splits_and_dense_read() {
        let owned: Vec<Vec<u8>> = (0..512usize)
            .map(|i| format!("entry-{i:04}-payload-longer-than-twelve-bytes").into_bytes())
            .collect();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let keys: Vec<u32> = (0..200u32).map(|i| (i * 3) % 512).collect();
        let chunk = build_zstd_utf8_dict_chunk(&slices, &keys);

        let shape = LeafShape {
            max_def: 0,
            list_defs: vec![],
            nullable: false,
            cost: LevelCost {
                base: 16,
                by_def: vec![32],
                by_rep: vec![0],
                value: 64,
                value_scale: 8,
                weight: 16,
            },
            tables: None,
        };
        let pages = Pages::new(
            chunk,
            0,
            200,
            Decompressor::try_new(CompressionCodec::ZSTD).unwrap(),
            16 << 20,
            false,
        );
        let mut nested = NestedLeaf::new(pages, 200, shape, Box::new(Views::new(true)));

        // Simulate 6 selective batches splitting mid-page from the same
        // retained `LeafValues::DictKeys` page, followed by a dense `read()`.
        let mut cursor = 0usize;
        let mut batch = LeafBatch::default();
        for b in 0..6usize {
            nested.begin_selected(true, 4, 200);
            let mut expected = Vec::new();
            for _ in 0..4 {
                assert_eq!(nested.take_selected(1).unwrap(), 1);
                expected.push(Some(owned[keys[cursor] as usize].clone()));
                cursor += 1;
                assert_eq!(nested.skip(2).unwrap(), 2);
                cursor += 2;
            }
            nested.finish_selected(&mut batch).unwrap();
            assert_eq!(batch.rows, 4, "batch {b} row count");
            let col = batch.values.take().unwrap();
            assert_eq!(view_bytes(&col), expected, "batch {b} values");
        }

        // Transition mid-page from `read_selected` to dense `read()` on the
        // remaining rows of the same retained `DictKeys` page.
        let rem = 200 - cursor;
        nested.read(rem, &mut batch).unwrap();
        assert_eq!(batch.rows, rem);
        let col_dense = batch.values.take().unwrap();
        let expected_dense: Vec<Option<Vec<u8>>> = (cursor..200)
            .map(|i| Some(owned[keys[i] as usize].clone()))
            .collect();
        assert_eq!(view_bytes(&col_dense), expected_dense);

        // Total pages decompressed: 1 data page + 1 single dictionary load
        // (batch 0 retains `SparseDictCursor`, batch 1 finishes/reuses it without
        // re-decompressing, and batches 2..6 + dense read reuse `dictionary.decoded`).
        let decompressed = nested.take_page_metrics().pages_decompressed;
        assert_eq!(
            decompressed, 2,
            "expected exactly 1 data + 1 dict decompression across 7 batches, got {decompressed}"
        );
    }

    #[test]
    fn sparse_dict_fixed_stride_widths_full_and_stream_match_reference() {
        for &width in &[0usize, 13, 36, 64, 128] {
            let dict_len = 320usize;
            let owned: Vec<Vec<u8>> = (0..dict_len)
                .map(|i| {
                    if width == 0 {
                        Vec::new()
                    } else {
                        let tag = format!("{i:08x}-");
                        let mut v = Vec::with_capacity(width);
                        while v.len() < width {
                            let rem = width - v.len();
                            let src = tag.as_bytes();
                            v.extend_from_slice(&src[..rem.min(src.len())]);
                        }
                        v
                    }
                })
                .collect();
            let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
            let raw = encode_plain_bytes(&slices);

            let mut comp = Compressor::try_new(Compression::ZSTD(Default::default()))
                .unwrap()
                .unwrap();
            let mut zstd_body = Vec::new();
            comp.compress(&raw, &mut zstd_body).unwrap();

            // Case A: max_key near the end (>= 7/8 of dict_len) -> Full slice path.
            // Case B: max_key < 7/8 of dict_len on ZSTD -> Stream path (exercises
            // in-buffer fixed-stride burst across refills).
            let key_sets: &[&[u32]] = &[
                &[319, 0, 17, 17, 150, 290, 318, 9, 150],
                &[120, 3, 64, 120, 211, 212, 213, 7, 199],
            ];
            for &keys in key_sets {
                for (codec, body) in [
                    (CompressionCodec::UNCOMPRESSED, raw.clone()),
                    (CompressionCodec::ZSTD, zstd_body.clone()),
                ] {
                    let (mut pages, hdr) =
                        make_dict_header_pages(body, raw.len(), dict_len as u32, codec, false);
                    let mut v = Views::new(true);
                    v.resolve_sparse_dict(&mut pages, &hdr, keys, keys.len(), None, None)
                        .unwrap();
                    let col = v.finish_selected_ir(keys.len(), None).unwrap();
                    let expected: Vec<Option<Vec<u8>>> = keys
                        .iter()
                        .map(|&k| Some(owned[k as usize].clone()))
                        .collect();
                    assert_eq!(
                        view_bytes(&col),
                        expected,
                        "mismatch for width={width} codec={codec:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn sparse_dict_mixed_stride_transitions_and_utf8_modes_match_reference() {
        let mut owned: Vec<Vec<u8>> = Vec::new();
        // 1. Fixed-stride 36B prefix (40 entries).
        for i in 0..40 {
            owned.push(format!("00000000-0000-4000-8000-{i:012x}").into_bytes());
        }
        // 2. For every offset k in 1..=7 within an 8-entry group, place 7 entries
        //    of length 36 and one entry of length 19 at offset k so every branch
        //    of the 8-entry length check is exercised.
        for k in 1..8usize {
            for j in 0..8usize {
                if j == k {
                    owned.push(format!("short_{k}_{j}_19bytes!!").into_bytes());
                } else {
                    owned.push(format!("11111111-{k:04x}-4000-8000-{j:012x}").into_bytes());
                }
            }
        }
        // 3. Single very large entry followed by a fixed-stride 24B suffix (72 entries).
        owned.push(vec![b'L'; 4096]);
        for i in 0..72 {
            owned.push(format!("fixed24_entry_{i:010}").into_bytes());
        }
        // 4. Variable-length tail including invalid UTF-8 at one selected key.
        for i in 0..48 {
            if i == 15 {
                owned.push(b"mixed_tail_\xff_invalid_utf8_payload".to_vec());
            } else {
                owned.push(vec![b'a' + (i % 26) as u8; (i * 7 + 3) % 53]);
            }
        }

        let dict_len = owned.len();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let raw = encode_plain_bytes(&slices);

        let mut comp = Compressor::try_new(Compression::ZSTD(Default::default()))
            .unwrap()
            .unwrap();
        let mut zstd_body = Vec::new();
        comp.compress(&raw, &mut zstd_body).unwrap();

        let bad_key = (40 + 7 * 8 + 1 + 72 + 15) as u32;
        let valid_keys: Vec<u32> = vec![
            0,
            39,
            40,
            55,
            96,  // the 4096-byte entry
            97,  // first 24B fixed entry
            168, // last 24B fixed entry
            175,
            (dict_len - 1) as u32,
            96, // duplicate
            39, // duplicate
        ];

        for &(codec, ref body) in &[
            (CompressionCodec::UNCOMPRESSED, raw.clone()),
            (CompressionCodec::ZSTD, zstd_body.clone()),
        ] {
            let (mut pages, hdr) =
                make_dict_header_pages(body.clone(), raw.len(), dict_len as u32, codec, false);
            let mut v = Views::new(true);
            v.resolve_sparse_dict(&mut pages, &hdr, &valid_keys, valid_keys.len(), None, None)
                .unwrap();
            let col = v.finish_selected_ir(valid_keys.len(), None).unwrap();
            let expected: Vec<Option<Vec<u8>>> = valid_keys
                .iter()
                .map(|&k| Some(owned[k as usize].clone()))
                .collect();
            assert_eq!(view_bytes(&col), expected, "valid_keys codec={codec:?}");

            // Strict rejects invalid UTF-8, Binary preserves raw bytes, Replace substitutes U+FFFD.
            let keys_with_bad = [39u32, bad_key, 96, bad_key];
            let (mut pages, hdr) =
                make_dict_header_pages(body.clone(), raw.len(), dict_len as u32, codec, false);
            let mut v_strict = Views::new(true);
            assert!(
                v_strict
                    .resolve_sparse_dict(
                        &mut pages,
                        &hdr,
                        &keys_with_bad,
                        keys_with_bad.len(),
                        None,
                        None,
                    )
                    .is_err()
            );

            let (mut pages, hdr) =
                make_dict_header_pages(body.clone(), raw.len(), dict_len as u32, codec, false);
            let mut v_bin = Views::new(false);
            v_bin
                .resolve_sparse_dict(
                    &mut pages,
                    &hdr,
                    &keys_with_bad,
                    keys_with_bad.len(),
                    None,
                    None,
                )
                .unwrap();
            let col_bin = v_bin.finish_selected_ir(keys_with_bad.len(), None).unwrap();
            assert_eq!(
                view_bytes(&col_bin),
                vec![
                    Some(owned[39].clone()),
                    Some(owned[bad_key as usize].clone()),
                    Some(owned[96].clone()),
                    Some(owned[bad_key as usize].clone()),
                ]
            );

            let (mut pages, hdr) =
                make_dict_header_pages(body.clone(), raw.len(), dict_len as u32, codec, false);
            let mut v_lossy = LossyViews::new();
            v_lossy
                .resolve_sparse_dict(
                    &mut pages,
                    &hdr,
                    &keys_with_bad,
                    keys_with_bad.len(),
                    None,
                    None,
                )
                .unwrap();
            let col_lossy = v_lossy
                .finish_selected_ir(keys_with_bad.len(), None)
                .unwrap();
            let replaced = "mixed_tail_\u{FFFD}_invalid_utf8_payload"
                .as_bytes()
                .to_vec();
            assert_eq!(
                view_bytes(&col_lossy),
                vec![
                    Some(owned[39].clone()),
                    Some(replaced.clone()),
                    Some(owned[96].clone()),
                    Some(replaced),
                ]
            );
        }
    }

    #[test]
    fn sparse_dict_truncation_inside_fixed_and_variable_skips_returns_eof() {
        // 64 fixed-stride 36B entries (40B each = 2560B), then 32 variable-length entries.
        let mut owned: Vec<Vec<u8>> = (0..64)
            .map(|i| format!("aaaaaaaa-bbbb-4ccc-8ddd-{i:012x}").into_bytes())
            .collect();
        for i in 0..32 {
            owned.push(vec![b'z'; 5 + (i * 11) % 37]);
        }
        let dict_len = owned.len();
        let slices: Vec<&[u8]> = owned.iter().map(Vec::as_slice).collect();
        let raw = encode_plain_bytes(&slices);

        // Compute exact byte offsets of each entry.
        let mut offsets = Vec::with_capacity(dict_len + 1);
        let mut off = 0usize;
        for s in &slices {
            offsets.push(off);
            off += 4 + s.len();
        }
        offsets.push(off);

        let cases = [
            // Truncate header of entry 20 while skipping fixed-stride prefix to key 50.
            (offsets[20] + 2, 50u32),
            // Truncate payload of entry 20 while skipping fixed-stride prefix to key 50.
            (offsets[20] + 15, 50u32),
            // Truncate header of target key 40 itself.
            (offsets[40] + 3, 40u32),
            // Truncate payload of target key 40 itself.
            (offsets[40] + 10, 40u32),
            // Truncate inside variable-length skip (entry 75) targeting key 90.
            (offsets[75] + 4 + 2, 90u32),
            // Truncate inside variable-length header (entry 75) targeting key 90.
            (offsets[75] + 1, 90u32),
        ];

        let mut comp = Compressor::try_new(Compression::ZSTD(Default::default()))
            .unwrap()
            .unwrap();
        for &(cut, target_key) in &cases {
            let trunc = raw[..cut].to_vec();

            // Full slice path (UNCOMPRESSED).
            let (mut pages, hdr) = make_dict_header_pages(
                trunc.clone(),
                trunc.len(),
                dict_len as u32,
                CompressionCodec::UNCOMPRESSED,
                false,
            );
            let mut v = Views::new(true);
            let err = v
                .resolve_sparse_dict(&mut pages, &hdr, &[target_key], 1, None, None)
                .unwrap_err();
            assert!(
                matches!(err.kind(), par1_format::errors::ParquetErrorKind::EOF(_)),
                "UNCOMPRESSED cut={cut} target={target_key} got {err:?}"
            );

            // Stream path (ZSTD; target_key < 7/8 of dict_len for early targets,
            // and Full ZSTD for target 90).
            let mut zstd_trunc = Vec::new();
            comp.compress(&trunc, &mut zstd_trunc).unwrap();
            let (mut pages, hdr) = make_dict_header_pages(
                zstd_trunc,
                trunc.len(),
                dict_len as u32,
                CompressionCodec::ZSTD,
                false,
            );
            let mut v = Views::new(true);
            let err = v
                .resolve_sparse_dict(&mut pages, &hdr, &[target_key], 1, None, None)
                .unwrap_err();
            assert!(
                matches!(err.kind(), par1_format::errors::ParquetErrorKind::EOF(_)),
                "ZSTD cut={cut} target={target_key} got {err:?}"
            );
        }
    }
}
