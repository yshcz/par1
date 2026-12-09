//! Sparse streaming resolution of `PLAIN` `BYTE_ARRAY` dictionary pages into
//! `DirectPack` byte views ([`Views`] and [`LossyViews`]).
//!
//! When a selective read references only a small fraction of a large
//! dictionary page, resolves only the referenced keys in a single framing walk
//! up to `max_key` without constructing a full `ViewDictionary` or pinning the
//! dictionary page in the output batch. On streaming codecs without trailing
//! content checksums (`!DecompressingPage::must_finish()`), decompression stops
//! as soon as `max_key` is read and the pooled buffer and decompressor return
//! immediately to [`PagePool`](super::super::page::PagePool).

use par1_format::errors::{ParquetError, Result};
use par1_kernel::spread::spread_in_place;
use par1_kernel::utf8::validate_run;

use super::super::page::{DecompressingPage, DictionaryHeader, PageBuffer, Pages};
use super::super::value::{Slots, reserve};
use super::lossy::{replaced_len, write_replaced};
use super::utf8_run::invalid_utf8;
use super::views::Views;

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

enum DictSource {
    Full(PageBuffer),
    Stream(Box<DecompressingPage>),
}

impl DictSource {
    #[inline]
    fn avail(&self) -> &[u8] {
        match self {
            Self::Full(buf) => buf.as_slice(),
            Self::Stream(dp) => dp.avail(),
        }
    }

    #[inline]
    fn ensure(&mut self, pages: &Pages, need: usize, entry: usize, dict_len: usize) -> Result<()> {
        match self {
            Self::Full(buf) => {
                if need > buf.len() {
                    return Err(truncated_dict(entry, dict_len, buf.len()));
                }
            }
            Self::Stream(dp) => {
                if need > dp.avail_len() {
                    let tile = dp.preferred_tile_bytes().max(64 << 10);
                    let target = need.max(dp.avail_len().saturating_add(tile));
                    pages.fill_decompressing_to(dp, target)?;
                    if need > dp.avail_len() {
                        return Err(truncated_dict(entry, dict_len, dp.avail_len()));
                    }
                }
            }
        }
        Ok(())
    }
}

#[cold]
fn truncated_dict(entry: usize, dict_len: usize, bytes: usize) -> ParquetError {
    ParquetError::EOF(format!(
        "PLAIN byte-array dictionary page ended at entry {entry} of {dict_len} ({bytes} bytes)"
    ))
}

#[cold]
fn key_out_of_range(key: u32, dict_len: usize) -> ParquetError {
    ParquetError::General(format!(
        "dictionary index {key} out of range for dictionary of {dict_len} entries"
    ))
}

/// Resolves `keys` (valid dictionary indices for `slots` output slots) from
/// `dict_header` into `views` via `DirectPack`, leaving `Dictionary::decoded`
/// untouched.
pub(super) fn resolve_sparse_dict_views(
    views: &mut Views,
    pages: &mut Pages,
    dict_header: &DictionaryHeader,
    keys: &[u32],
    slots: usize,
    slots_validity: Option<&[u8]>,
    utf8_mode: SparseUtf8Mode,
) -> Result<()> {
    if keys.is_empty() {
        return views.nulls_raw(slots);
    }

    let dict_len = dict_header.num_values as usize;
    if u32::try_from(keys.len()).is_err() {
        return Err(ParquetError::General(format!(
            "sparse dictionary batch of {} keys overflows u32",
            keys.len()
        )));
    }
    let mut order: Vec<(u32, u32)> = Vec::new();
    reserve(&mut order, keys.len())?;
    for (idx, &k) in keys.iter().enumerate() {
        order.push((k, idx as u32));
    }
    order.sort_unstable_by_key(|&(k, _)| k);

    let max_key_u32 = order.last().expect("keys non-empty").0;
    let max_key = max_key_u32 as usize;
    if max_key >= dict_len {
        return Err(key_out_of_range(max_key_u32, dict_len));
    }

    // Stream-decompress only the prefix through `max_key` when `max_key` falls
    // meaningfully before the end of the dictionary and the stream does not
    // require full verification (e.g. ZSTD without a content checksum). When
    // `must_finish()` is set, decompress to completion so checksums are always
    // verified.
    let want_stream = max_key.saturating_add(1).saturating_mul(8) < dict_len.saturating_mul(7)
        && pages.supports_streaming(&dict_header.body);
    let mut src = if want_stream {
        match pages.begin_decompress(&dict_header.body)? {
            Some(mut dp) => {
                if dp.must_finish() {
                    pages.finish_decompressing(&mut dp)?;
                }
                DictSource::Stream(Box::new(dp))
            }
            None => DictSource::Full(pages.body(&dict_header.body)?),
        }
    } else {
        DictSource::Full(pages.body(&dict_header.body)?)
    };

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

    let mut pos = 0usize;
    let mut oi = 0usize;
    let mut replaced_scratch = Vec::new();

    for entry in 0..=max_key {
        let header_end = pos
            .checked_add(4)
            .ok_or_else(|| truncated_dict(entry, dict_len, src.avail().len()))?;
        src.ensure(pages, header_end, entry, dict_len)?;
        let len = {
            let avail = src.avail();
            u32::from_le_bytes([avail[pos], avail[pos + 1], avail[pos + 2], avail[pos + 3]])
                as usize
        };
        let val_start = header_end;
        let val_end = val_start
            .checked_add(len)
            .ok_or_else(|| truncated_dict(entry, dict_len, src.avail().len()))?;
        src.ensure(pages, val_end, entry, dict_len)?;

        if oi < order.len() && order[oi].0 as usize == entry {
            let val = &src.avail()[val_start..val_end];
            let view = match utf8_mode {
                SparseUtf8Mode::Binary => views.pack_direct_view(val, est_bytes)?,
                SparseUtf8Mode::Strict => {
                    if !validate_run(val) {
                        return Err(invalid_utf8());
                    }
                    views.pack_direct_view(val, est_bytes)?
                }
                SparseUtf8Mode::Replace => {
                    if validate_run(val) {
                        views.pack_direct_view(val, est_bytes)?
                    } else {
                        replaced_scratch.clear();
                        let rep_len = replaced_len(val);
                        write_replaced(val, rep_len, &mut replaced_scratch)?;
                        views.pack_direct_view(&replaced_scratch, est_bytes)?
                    }
                }
            };
            let dst = views.views_tail_mut(start_view);
            while oi < order.len() && order[oi].0 as usize == entry {
                dst[order[oi].1 as usize] = view;
                oi += 1;
            }
        }
        pos = val_end;
    }

    // Release transient dictionary buffer / streaming decompressor immediately
    // so the pool can recycle them before any subsequent work.
    drop(src);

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
        DataPageV1Header, DictionaryPageHeader, write_data_page_v1_header,
        write_dictionary_page_header,
    };
    use par1_format::types::{Compression, CompressionCodec, Encoding};
    use par1_ir::bitmap::BitBufferBuilder;
    use par1_ir::column::ColumnData;
    use par1_ir::schema::DataType;

    use super::*;
    use crate::column::bytes::LossyViews;
    use crate::column::fixed::{Fixed, Native};
    use crate::column::flat_leaf::{FlatLeaf, FlatLeafDecode};
    use crate::column::nested_leaf::{
        LeafBatch, LeafShape, LevelCost, NestedLeaf, NestedLeafDecode,
    };
    use crate::column::page::Page;
    use crate::column::value::ValueDecoder;
    use crate::selection::WindowSelection;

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
        write_dictionary_page_header(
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
        let ColumnData::View { views, buffers } = col.data() else {
            panic!("expected View column");
        };
        let slice = &views.as_slice().unwrap()[col.offset()..col.offset() + col.len()];
        let nulls = col.nulls().map(|n| n.mask());
        (0..col.len())
            .map(|i| {
                if nulls.as_ref().is_some_and(|m| !m.is_valid(i)) {
                    return None;
                }
                let v = slice[i];
                let len = (v as u32) as usize;
                if len <= 12 {
                    let raw = v.to_le_bytes();
                    Some(raw[4..4 + len].to_vec())
                } else {
                    let buf_idx = ((v >> 64) as u32) as usize;
                    let off = ((v >> 96) as u32) as usize;
                    Some(buffers[buf_idx].bytes()[off..off + len].to_vec())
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
            .resolve_sparse_dict(&mut pages, &hdr, &[], 5, None)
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
            .resolve_sparse_dict(&mut pages, &hdr, &keys_valid, 7, Some(val_bits.as_slice()))
            .unwrap();
        let mut nulls_b = BitBufferBuilder::new(7);
        for b in [true, false, true, true, false, true, true] {
            nulls_b.append(b);
        }
        let col = v_strict
            .finish_selected_ir(
                7,
                Some(par1_ir::IrNulls::from_valid_bits(nulls_b.finish_bitmap())),
            )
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
        if let ColumnData::View { buffers, .. } = col.data() {
            let total_buf_bytes: usize = buffers.iter().map(|b| b.bytes().len()).sum();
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
                .resolve_sparse_dict(&mut pages, &hdr, &keys_bad, 3, None)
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
            .resolve_sparse_dict(&mut pages, &hdr, &keys_bad, 3, None)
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
            .resolve_sparse_dict(&mut pages, &hdr, &keys_bad, 3, None)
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
            v.resolve_sparse_dict(&mut pages, &hdr, &[2048], 1, None)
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
            .resolve_sparse_dict(&mut pages, &hdr, &[5], 1, None)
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
                .resolve_sparse_dict(&mut pages, &hdr, &[5], 1, None)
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
            v_eof.resolve_sparse_dict(&mut pages, &hdr, &[50], 1, None),
            Err(ParquetError::EOF(_))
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
        write_dictionary_page_header(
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
        write_data_page_v1_header(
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
            Fixed::new(Native::<i32>::new(), ColumnData::Int32),
        );
        let sparse_sel = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(
            (0..100)
                .map(|i| matches!(i, 3 | 17 | 42 | 95))
                .collect::<Vec<_>>(),
        ));
        let (col0, consumed0) = flat
            .read_selected(&sparse_sel, &DataType::Int32, true)
            .unwrap();
        assert_eq!(consumed0, 100);
        let ColumnData::Int32(vals0) = col0.data() else {
            panic!("expected Int32");
        };
        assert_eq!(
            vals0.as_slice().unwrap(),
            &[dict_vals[3], dict_vals[17], dict_vals[42], dict_vals[95]]
        );

        let (col1, consumed1) = flat
            .read_selected(&WindowSelection::All(500), &DataType::Int32, true)
            .unwrap();
        assert_eq!(consumed1, 500);
        let ColumnData::Int32(vals1) = col1.data() else {
            panic!("expected Int32");
        };
        let expected1: Vec<i32> = (100..600).map(|i| dict_vals[i % 512]).collect();
        assert_eq!(vals1.as_slice().unwrap(), expected1.as_slice());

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
            Box::new(Fixed::new(Native::<i32>::new(), ColumnData::Int32)),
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
        assert_eq!(col.nulls().map_or(0, |n| n.null_count()), 3);
        // Only the 1 data page was decompressed; the ZSTD dictionary page was
        // never decompressed.
        assert_eq!(nested.take_page_metrics().pages_decompressed, 1);

        // Subsequent dense read on the remaining rows resolves the dictionary
        // cleanly and produces exact values.
        nested.read(10, &mut batch).unwrap();
        assert_eq!(batch.rows, 10);
        let col_dense = batch.values.take().unwrap();
        assert_eq!(col_dense.len(), 10);
        assert_eq!(col_dense.nulls().map_or(0, |n| n.null_count()), 5);
        let ColumnData::Int32(dense_vals) = col_dense.data() else {
            panic!("expected Int32");
        };
        let dense_slice = dense_vals.as_slice().unwrap();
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
        write_dictionary_page_header(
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
        write_data_page_v1_header(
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

        // Total pages decompressed: 1 data page + at most 2 dictionary loads
        // (1 sparse resolution on batch 0 + 1 cached materialization on batch 1;
        // batches 2..6 and the final dense read reuse the cached dictionary).
        let decompressed = nested.take_page_metrics().pages_decompressed;
        assert!(
            decompressed <= 3,
            "expected at most 1 data + 2 dict decompressions across 7 batches, got {decompressed}"
        );
    }
}
