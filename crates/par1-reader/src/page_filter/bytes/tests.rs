use bytes::Bytes;

use par1_format::errors::Result;
use par1_format::types::Encoding;
use par1_ir::bitmap::BitBuilder;
use par1_ir::{BitBuf, IrColumn};

use super::super::{FilterMode, PageFilterOutcome, filter_nulls_rows};
use super::filter_bytes_rows;
use super::scan::{filter_plain_chunked, walk_plain_empty};
use super::sink::ChunkViewSink;
use crate::filter::pattern::{CompiledContains, LoweredLike, compile_like};
use crate::filter::predicate::{BytesPredicate, Comparison};
use crate::leaf::FlatLeaf;
use crate::page::{PageBuffer, Pages};
use crate::selection::WindowSelection;
use crate::value::bytes::plain_source::SliceSource;
use crate::value::bytes::{Utf8Policy, Views};
use crate::value::{Batch, BufMode, PageCtl};

/// Test helper constructing the 16-byte view of the value of `len` bytes at
/// `start` of `data`: inline up to 12 bytes (deriving length strictly from
/// `len`), else out-of-line at `at` of `buffer`.
fn plain_view(data: &[u8], start: usize, len: usize, buffer: u32, at: u32) -> u128 {
    use par1_kernel::byte_sink::inline_view_slice;
    use par1_kernel::plain::decode_bytes::long_view;
    if len <= 12 {
        inline_view_slice(&data[start..], len)
    } else {
        long_view(&data[start..start + len], buffer, at)
    }
}

impl FlatLeaf {
    fn test_filter_bytes(
        &mut self,
        sel: &WindowSelection,
        pred: &BytesPredicate,
        null_allowed: bool,
        utf8: bool,
        mode: FilterMode,
    ) -> Result<Option<(BitBuf, Option<IrColumn>)>> {
        match filter_bytes_rows(self.core_mut(), sel, pred, null_allowed, utf8, mode)? {
            PageFilterOutcome::Consumed(mask) => Ok(Some((mask, None))),
            PageFilterOutcome::Selected { mask, values } => Ok(Some((mask, Some(*values)))),
            PageFilterOutcome::Fallback => Ok(None),
            PageFilterOutcome::Peeked(_) => unreachable!("PLAIN bytes never peeks"),
        }
    }
}

fn page(values: &[Option<&[u8]>]) -> (Vec<u8>, Vec<u8>) {
    let mut data = Vec::new();
    let mut valid = vec![0u8; values.len().div_ceil(8)];
    for (i, v) in values.iter().enumerate() {
        if let Some(v) = v {
            valid[i / 8] |= 1 << (i % 8);
            data.extend_from_slice(&(v.len() as u32).to_le_bytes());
            data.extend_from_slice(v);
        }
    }
    (data, valid)
}

fn bits(mask: &BitBuf) -> Vec<bool> {
    (0..mask.len()).map(|i| mask.mask().is_valid(i)).collect()
}

fn empty_bits(
    data: &[u8],
    rows: usize,
    valid: Option<&[u8]>,
    want_empty: bool,
    null_allowed: bool,
    utf8: bool,
) -> Result<(usize, Vec<bool>)> {
    let mut out = BitBuilder::new(0);
    let mut source = SliceSource::new(data);
    let mut batch = Batch::default();
    let end = walk_plain_empty(
        &mut source,
        0,
        rows,
        valid,
        want_empty,
        null_allowed,
        utf8,
        &mut ChunkViewSink::None,
        &mut batch,
        &mut out,
    )?;
    Ok((end, bits(&out.finish_bit_buf())))
}

#[test]
fn walk_matches_lengths_nulls_and_blocks() {
    let long = [b'x'; 200];
    let mut values: Vec<Option<&[u8]>> = Vec::new();
    for i in 0..300usize {
        values.push(match i % 11 {
            0 => None,
            1 => Some(b"abc"),
            2 => Some(&long),
            3 => Some("é".as_bytes()),
            _ => Some(b""),
        });
    }
    for nullable in [false, true] {
        let values: Vec<_> = values
            .iter()
            .map(|v| if nullable { *v } else { Some(v.unwrap_or(b"")) })
            .collect();
        let (data, valid) = page(&values);
        let valid = nullable.then_some(valid.as_slice());
        for want_empty in [false, true] {
            for null_allowed in [false, true] {
                let (end, got) =
                    empty_bits(&data, values.len(), valid, want_empty, null_allowed, true).unwrap();
                assert_eq!(end, data.len());
                let expected: Vec<bool> = values
                    .iter()
                    .map(|v| v.map_or(null_allowed, |v| v.is_empty() == want_empty))
                    .collect();
                assert_eq!(got, expected);
            }
        }
    }
}

#[test]
fn walk_non_null_zero_copy_batched_masks_and_l1_flush() {
    let long_ascii = "a".repeat(200);
    let long_utf8 = "Привет世界".repeat(16); // 288 bytes (>128)
    let short_utf8 = "Москва"; // 12 bytes (inline max)
    let mut values: Vec<Option<&[u8]>> = Vec::new();
    // Over 70 values with len >= 128 (> EMPTY_MASK_CAP = 64) and > 16 KiB total
    // (> EMPTY_UTF8_FLUSH_BYTES = 12 KiB), plus long empty runs crossing word edges.
    for i in 0..220usize {
        values.push(match i % 3 {
            0 if i % 9 == 0 => Some(b""),
            0 => Some(long_ascii.as_bytes()),
            1 => Some(long_utf8.as_bytes()),
            _ => Some(short_utf8.as_bytes()),
        });
    }
    values.extend(std::iter::repeat_n(Some(b"".as_slice()), 135));
    values.push(Some(b"tail-value-over-12-bytes"));
    let (data, _) = page(&values);

    for want_empty in [false, true] {
        let mut raw_page = vec![0u8; 16];
        raw_page.extend_from_slice(&data);
        let page_buf = PageBuffer::from_vec(raw_page);
        let page_ctl = PageCtl::new(&page_buf, 16, 7, values.len(), BufMode::Auto);
        let mut out = BitBuilder::new(0);
        let mut source = SliceSource::new(&page_buf.as_slice()[16..]);
        let mut batch = Batch::default();
        let mut views = Views::new(Utf8Policy::Strict);
        views.reserve_views(values.len()).unwrap();
        let writer = views.page_writer(&page_ctl).unwrap();
        let mut sink = ChunkViewSink::ZeroCopy(writer);
        let end = walk_plain_empty(
            &mut source,
            0,
            values.len(),
            None,
            want_empty,
            false,
            true,
            &mut sink,
            &mut batch,
            &mut out,
        )
        .unwrap();
        let ChunkViewSink::ZeroCopy(writer) = sink else {
            unreachable!()
        };
        let long = writer.any_long();
        assert_eq!(end, data.len());
        let got_bits = bits(&out.finish_bit_buf());
        let mut expected_bits = Vec::with_capacity(values.len());
        let mut expected_views = Vec::new();
        let mut pos = 0usize;
        for v in values.iter().map(|v| v.unwrap()) {
            let start = pos + 4;
            let ok = v.is_empty() == want_empty;
            expected_bits.push(ok);
            if ok {
                expected_views.push(plain_view(&data, start, v.len(), 0, (16 + start) as u32));
            }
            pos = start + v.len();
        }
        assert_eq!(got_bits, expected_bits);
        assert_eq!(views.test_views_slice(), expected_views);
        assert_eq!(batch.len(), expected_views.len());
        assert_eq!(long, !want_empty);
    }

    // Invalid UTF-8 after crossing the 64-mask flush must still fail.
    let mut bad = data.clone();
    let len = bad.len();
    bad[len - 1] = 0xff;
    assert!(empty_bits(&bad, values.len(), None, false, false, true).is_err());
    // Binary (utf8 = false) accepts the same invalid byte.
    assert!(empty_bits(&bad, values.len(), None, false, false, false).is_ok());
}

#[test]
fn walk_checks_utf8_and_framing() {
    // An invalid byte in a value, and a character split across two
    // values whose length prefixes hold a high byte, are both errors.
    let bad: [&[u8]; 2] = [b"ok", &[0xE2, 0x82]];
    let (data, _) = page(&bad.map(Some));
    assert!(empty_bits(&data, 2, None, false, false, true).is_err());
    assert!(empty_bits(&data, 2, None, false, false, false).is_ok());

    let mut head = vec![b'a'; 126];
    head.extend([0xE2, 0x82]);
    let mut tail = vec![0xACu8];
    tail.extend([b'a'; 127]);
    let (data, _) = page(&[Some(&head), Some(&tail)]);
    assert!(empty_bits(&data, 2, None, false, false, true).is_err());

    let (data, _) = page(&[Some(b"abcd")]);
    assert!(empty_bits(&data[..6], 1, None, false, false, true).is_err());
    assert!(empty_bits(&data[..3], 1, None, false, false, true).is_err());
}

#[test]
fn plain_view_matches_view_of() {
    use par1_kernel::plain::decode_bytes::view_of;
    let bytes: Vec<u8> = (0..40u8).map(|b| b.wrapping_mul(37)).collect();
    for len in 0..=20usize {
        let (data, _) = page(&[Some(&bytes[..len])]);
        // With and without bytes after the value to load past.
        for data in [data.clone(), [data.as_slice(), &[0xFF; 16]].concat()] {
            let got = plain_view(&data, 4, len, 3, 4);
            assert_eq!(got, view_of(&bytes[..len], 3, 4), "len {len}");
        }
    }
}

#[test]
fn chunked_inverted_engine_prevents_boundary_false_positives_and_checks_utf8() {
    // Construct values whose length prefix bytes + adjacent value bytes
    // would spell "g\0\0\0g" or span across two adjacent rows ("goo" + "gle").
    let len_g = vec![b'a'; b'g' as usize]; // length prefix starts with b'g' (0x67)!
    let mut values: Vec<Option<&[u8]>> = vec![
        Some(b"prefix_goo"),
        Some(b"gle_suffix"),
        Some(&len_g),
        Some(b"https://www.google.com/google"),
        None,
        Some(b""),
        Some("Привет Google!".as_bytes()),
        Some(b"foo_123_bar"),
    ];
    // Extend past 256 rows to exercise multiple chunks.
    for i in 0..300usize {
        values.push(match i % 9 {
            0 => None,
            1 => Some(b"https://google.com/x"),
            2 => Some(&len_g),
            _ => Some(b"normal_row_without_needle"),
        });
    }

    let LoweredLike::General(like_pat) =
        compile_like(b"foo_%_bar", Some(b'\\'), false, true).unwrap()
    else {
        panic!("expected General");
    };
    let preds = [
        BytesPredicate::Contains(CompiledContains::new(Bytes::from_static(b"google"))),
        BytesPredicate::NotContains(CompiledContains::new(Bytes::from_static(b"google"))),
        BytesPredicate::Contains(CompiledContains::new(Bytes::from_static(b"g\0\0\0a"))),
        BytesPredicate::StartsWith(Bytes::from_static(b"https://")),
        BytesPredicate::EndsWith(Bytes::from_static(b"bar")),
        BytesPredicate::Like(std::sync::Arc::new(like_pat)),
    ];

    for nullable in [false, true] {
        let vals: Vec<_> = values
            .iter()
            .map(|v| if nullable { *v } else { Some(v.unwrap_or(b"")) })
            .collect();
        let (data, valid_buf) = page(&vals);
        let valid = nullable.then_some(valid_buf.as_slice());
        for pred in &preds {
            for null_allowed in [false, true] {
                let mut out = BitBuilder::new(vals.len());
                let mut batch = Batch::default();
                let mut hits = Vec::new();
                let mut sink = ChunkViewSink::None;
                let end = filter_plain_chunked(
                    &mut SliceSource::new(&data),
                    0,
                    vals.len(),
                    valid,
                    pred,
                    null_allowed,
                    true,
                    &mut sink,
                    &mut batch,
                    &mut out,
                    &mut hits,
                )
                .unwrap();
                assert_eq!(end, data.len());
                let got = bits(&out.finish_bit_buf());
                let expected: Vec<bool> = vals
                    .iter()
                    .map(|v| v.map_or(null_allowed, |b| pred.matches_slice(b)))
                    .collect();
                assert_eq!(got, expected, "nullable={nullable} pred={pred:?}");
            }
        }
    }

    // Invalid UTF-8 on a non-matching row must still error when utf8 == true,
    // and succeed when utf8 == false.
    let bad_vals: [Option<&[u8]>; 2] = [Some(b"https://google.com"), Some(&[0xff, 0xfe])];
    let (bad_data, _) = page(&bad_vals);
    let pred = BytesPredicate::Contains(CompiledContains::new(Bytes::from_static(b"google")));
    let mut out = BitBuilder::new(2);
    let mut batch = Batch::default();
    let mut hits = Vec::new();
    let mut sink = ChunkViewSink::None;
    assert!(
        filter_plain_chunked(
            &mut SliceSource::new(&bad_data),
            0,
            2,
            None,
            &pred,
            false,
            true,
            &mut sink,
            &mut batch,
            &mut out,
            &mut hits,
        )
        .is_err()
    );
    let mut out2 = BitBuilder::new(2);
    assert!(
        filter_plain_chunked(
            &mut SliceSource::new(&bad_data),
            0,
            2,
            None,
            &pred,
            false,
            false,
            &mut sink,
            &mut batch,
            &mut out2,
            &mut hits,
        )
        .is_ok()
    );
    assert_eq!(bits(&out2.finish_bit_buf()), vec![true, false]);
}

#[test]
fn tiled_plain_stream_eval_multi_window_dead_tail_and_empty_comparisons() {
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{DataPageV1Header, encode_data_page_v1_header};
    use par1_format::types::{Compression, CompressionCodec};
    use par1_ir::IrData;

    let build_chunk = |raw: &[u8], rows: usize, codec: Compression, corrupt_tail: bool| -> Bytes {
        let mut compressed = Vec::new();
        Compressor::try_new(codec)
            .unwrap()
            .unwrap()
            .compress(raw, &mut compressed)
            .unwrap();
        if corrupt_tail {
            assert!(compressed.len() > 64);
            let at = compressed.len() - 48;
            for b in &mut compressed[at..at + 16] {
                *b ^= 0xFF;
            }
        }
        let mut chunk = Vec::new();
        encode_data_page_v1_header(
            &mut chunk,
            &DataPageV1Header {
                uncompressed_size: raw.len(),
                compressed_size: compressed.len(),
                crc: None,
                num_values: rows as u32,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        chunk.extend_from_slice(&compressed);
        Bytes::from(chunk)
    };

    let extract_strings = |col: &IrColumn| -> Vec<String> {
        let (views, buffers) = match col.data() {
            IrData::BinaryView(leaf) => (leaf.as_slice(), leaf.buffers()),
            IrData::Utf8View(leaf) => (leaf.as_slice(), leaf.buffers()),
            _ => panic!("expected View"),
        };
        views
            .iter()
            .map(|&v| {
                let len = v as u32 as usize;
                if len <= 12 {
                    let inline = (v >> 32).to_le_bytes();
                    String::from_utf8(inline[..len].to_vec()).unwrap()
                } else {
                    let bi = (v >> 64) as u32 as usize;
                    let off = (v >> 96) as u32 as usize;
                    let raw = buffers[bi].as_bytes();
                    std::str::from_utf8(&raw[off..off + len])
                        .unwrap()
                        .to_string()
                }
            })
            .collect()
    };

    // Long URL page (~450 KiB, 9000 rows, ~1.5% matching "google").
    let rows = 9000usize;
    let mut urls = Vec::with_capacity(rows);
    let mut url_raw = Vec::new();
    for r in 0..rows {
        let s = if r % 67 == 5 {
            format!("https://www.google.com/search?q=clickbench&row={r:06}")
        } else {
            format!("https://example.net/hits/article/{r:06}?lang=en")
        };
        url_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        url_raw.extend_from_slice(s.as_bytes());
        urls.push(s);
    }

    // Mostly-empty SearchPhrase page (~190 KiB, 25000 rows, ~7% non-empty).
    let sp_rows = 25_000usize;
    let mut phrases = Vec::with_capacity(sp_rows);
    let mut sp_raw = Vec::new();
    for r in 0..sp_rows {
        let s = if r % 15 == 3 {
            format!("search query number {r:06} parquet")
        } else {
            String::new()
        };
        sp_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        sp_raw.extend_from_slice(s.as_bytes());
        phrases.push(s);
    }

    let contains_google =
        BytesPredicate::Contains(CompiledContains::new(Bytes::from_static(b"google")));
    let not_empty = BytesPredicate::Cmp(Comparison::NotEq(Bytes::new()));

    for (codec, codec_id) in [
        (Compression::SNAPPY, CompressionCodec::SNAPPY),
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
        (
            Compression::ZSTD(Default::default()),
            CompressionCodec::ZSTD,
        ),
    ] {
        // 1. Multi-window PageStage::Decompressing Contains (`Select` + `DirectPack`) across 3000-row windows.
        let url_chunk = build_chunk(&url_raw, rows, codec, false);
        let pages = Pages::new(
            url_chunk.clone(),
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(Utf8Policy::Strict));
        let mut all_mask = Vec::new();
        let mut all_strings = Vec::new();
        for _ in 0..3 {
            let (m, col) = leaf
                .test_filter_bytes(
                    &WindowSelection::All(3000),
                    &contains_google,
                    false,
                    true,
                    FilterMode::Select,
                )
                .unwrap()
                .unwrap();
            all_mask.extend(bits(&m));
            let col = col.unwrap();
            let buffers = match col.data() {
                IrData::BinaryView(leaf) => leaf.buffers(),
                IrData::Utf8View(leaf) => leaf.buffers(),
                _ => panic!("expected View"),
            };
            let pinned: usize = buffers.iter().map(|b| b.len()).sum();
            assert!(pinned < url_raw.len() / 4, "{codec:?} pinned {pinned}");
            all_strings.extend(extract_strings(&col));
        }
        let exp_mask: Vec<bool> = urls.iter().map(|s| s.contains("google")).collect();
        let exp_strings: Vec<String> = urls
            .iter()
            .filter(|s| s.contains("google"))
            .cloned()
            .collect();
        assert_eq!(all_mask, exp_mask, "{codec:?} URL multi-window mask");
        assert_eq!(all_strings, exp_strings, "{codec:?} URL multi-window views");

        // 2. Narrowed mask on final window drops dead tail without decompressing it.
        let bad_tail_chunk = build_chunk(&url_raw, rows, codec, true);
        let mut mask_bools = vec![false; rows];
        for idx in [5usize, 72, 139, 206, 500, 900] {
            mask_bools[idx] = true;
        }
        let mut mb = BitBuilder::new(rows);
        mb.append_slice(&mask_bools);
        let narrow_sel = WindowSelection::from_mask(mb.finish_bit_buf().mask());
        let pages = Pages::new(
            bad_tail_chunk,
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(Utf8Policy::Strict));
        let (m, col) = leaf
            .test_filter_bytes(
                &narrow_sel,
                &contains_google,
                false,
                true,
                FilterMode::Select,
            )
            .unwrap()
            .unwrap();
        let exp_narrow: Vec<bool> = urls
            .iter()
            .enumerate()
            .map(|(i, s)| mask_bools[i] && s.contains("google"))
            .collect();
        assert_eq!(bits(&m), exp_narrow, "{codec:?} narrowed dead tail");
        let exp_narrow_s: Vec<String> = urls
            .iter()
            .enumerate()
            .filter(|(i, s)| mask_bools[*i] && s.contains("google"))
            .map(|(_, s)| s.clone())
            .collect();
        assert_eq!(extract_strings(&col.unwrap()), exp_narrow_s);

        // 2b. Dense-survival `NotContains` (`URL NOT LIKE '%google%'`) under a
        //     sparse narrowed mask also streams via PageStage::Decompressing and skips the dead tail.
        let not_contains_google =
            BytesPredicate::NotContains(CompiledContains::new(Bytes::from_static(b"google")));
        let bad_tail_not_chunk = build_chunk(&url_raw, rows, codec, true);
        let pages = Pages::new(
            bad_tail_not_chunk,
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(Utf8Policy::Strict));
        let (m, col) = leaf
            .test_filter_bytes(
                &narrow_sel,
                &not_contains_google,
                false,
                true,
                FilterMode::Select,
            )
            .unwrap()
            .unwrap();
        let exp_not_narrow: Vec<bool> = urls
            .iter()
            .enumerate()
            .map(|(i, s)| mask_bools[i] && !s.contains("google"))
            .collect();
        assert_eq!(bits(&m), exp_not_narrow, "{codec:?} NotContains dead tail");
        let exp_not_s: Vec<String> = urls
            .iter()
            .enumerate()
            .filter(|(i, s)| mask_bools[*i] && !s.contains("google"))
            .map(|(_, s)| s.clone())
            .collect();
        assert_eq!(extract_strings(&col.unwrap()), exp_not_s);

        // 3. Short-string SearchPhrase `<> ''` across 8192-row batches via PageStage::Decompressing DirectPack.
        let sp_chunk = build_chunk(&sp_raw, sp_rows, codec, false);
        let pages = Pages::new(
            sp_chunk,
            0,
            sp_rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, sp_rows as u64, 0, Views::new(Utf8Policy::Strict));
        let mut sp_mask = Vec::new();
        let mut sp_strings = Vec::new();
        while sp_mask.len() < sp_rows {
            let step = (sp_rows - sp_mask.len()).min(8192);
            let (m, col) = leaf
                .test_filter_bytes(
                    &WindowSelection::All(step),
                    &not_empty,
                    false,
                    true,
                    FilterMode::Select,
                )
                .unwrap()
                .unwrap();
            sp_mask.extend(bits(&m));
            sp_strings.extend(extract_strings(&col.unwrap()));
        }
        let exp_sp_mask: Vec<bool> = phrases.iter().map(|s| !s.is_empty()).collect();
        let exp_sp_s: Vec<String> = phrases.iter().filter(|s| !s.is_empty()).cloned().collect();
        assert_eq!(sp_mask, exp_sp_mask, "{codec:?} SearchPhrase mask");
        assert_eq!(sp_strings, exp_sp_s, "{codec:?} SearchPhrase views");

        // 4. Long-string URL `<> ''` via materialized pooled PageBuffer shared zero-copy across 2 batches.
        let pages = Pages::new(
            url_chunk.clone(),
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(Utf8Policy::Strict));
        let (m0, c0) = leaf
            .test_filter_bytes(
                &WindowSelection::All(6000),
                &not_empty,
                false,
                true,
                FilterMode::Select,
            )
            .unwrap()
            .unwrap();
        let (m1, c1) = leaf
            .test_filter_bytes(
                &WindowSelection::All(rows - 6000),
                &not_empty,
                false,
                true,
                FilterMode::Select,
            )
            .unwrap()
            .unwrap();
        assert_eq!(m0.count_set() + m1.count_set(), rows);
        let c0 = c0.unwrap();
        let c1 = c1.unwrap();
        let (b0, b1) = match (c0.data(), c1.data()) {
            (IrData::Utf8View(l0), IrData::Utf8View(l1)) => (l0.buffers(), l1.buffers()),
            (IrData::BinaryView(l0), IrData::BinaryView(l1)) => (l0.buffers(), l1.buffers()),
            _ => panic!("expected View columns"),
        };
        assert_eq!(
            b0.len(),
            1,
            "{codec:?} batch 0 must keep 1 zero-copy buffer"
        );
        assert_eq!(
            b1.len(),
            1,
            "{codec:?} batch 1 must keep 1 zero-copy buffer"
        );
        assert_eq!(
            b0[0].as_bytes().as_ptr(),
            b1[0].as_bytes().as_ptr(),
            "{codec:?} dense URL <> '' batches must share one zero-copy PageBuffer"
        );
        assert_eq!(b0[0].len(), url_raw.len());
        assert_eq!(b1[0].len(), url_raw.len());
        let mut got_urls = extract_strings(&c0);
        got_urls.extend(extract_strings(&c1));
        assert_eq!(got_urls, urls, "{codec:?} URL <> '' zero-copy");

        // 5. Mid-stream handoff from PageStage::Decompressing to standard `read_rows` (materialize_page).
        let pages = Pages::new(
            url_chunk,
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(Utf8Policy::Strict));
        let (m, _) = leaf
            .test_filter_bytes(
                &WindowSelection::All(1000),
                &contains_google,
                false,
                true,
                FilterMode::Consume,
            )
            .unwrap()
            .unwrap();
        assert_eq!(bits(&m), exp_mask[..1000]);
        let rest_col = leaf.read_rows(rows - 1000).unwrap();
        assert_eq!(extract_strings(&rest_col), urls[1000..]);
    }
}

#[test]
fn plain_stream_nullable_v1_rle_bitpacked_v2_materialize_and_corrupt_precedence() {
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{
        DataPageV1Header, DataPageV2Header, encode_data_page_v1_header, encode_data_page_v2_header,
    };
    use par1_format::types::{Compression, CompressionCodec};
    use par1_ir::IrData;

    fn encode_v2_rle_def(valid: &[bool]) -> Vec<u8> {
        let mut body = Vec::new();
        let mut i = 0usize;
        while i < valid.len() {
            let v = valid[i];
            let mut count = 1usize;
            while i + count < valid.len() && valid[i + count] == v {
                count += 1;
            }
            let mut header = (count as u64) << 1;
            while header >= 0x80 {
                body.push((header as u8) | 0x80);
                header >>= 7;
            }
            body.push(header as u8);
            body.push(u8::from(v));
            i += count;
        }
        body
    }

    fn encode_v1_rle_def(valid: &[bool]) -> Vec<u8> {
        let body = encode_v2_rle_def(valid);
        let mut out = (body.len() as u32).to_le_bytes().to_vec();
        out.extend_from_slice(&body);
        out
    }

    fn encode_v1_bitpacked_def(valid: &[bool]) -> Vec<u8> {
        // Parquet v1 BIT_PACKED stores 1-bit levels MSB-first per byte.
        let mut out = vec![0u8; valid.len().div_ceil(8)];
        for (i, &v) in valid.iter().enumerate() {
            if v {
                out[i / 8] |= 1u8 << (7 - (i % 8));
            }
        }
        out
    }

    fn extract_opt_strings(col: &IrColumn) -> Vec<Option<String>> {
        let (views, buffers) = match col.data() {
            IrData::BinaryView(leaf) => (leaf.as_slice(), leaf.buffers()),
            IrData::Utf8View(leaf) => (leaf.as_slice(), leaf.buffers()),
            _ => panic!("expected View"),
        };
        let mask = col.mask();
        views
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if mask.is_some_and(|m| !m.is_valid(i)) {
                    return None;
                }
                let len = v as u32 as usize;
                if len <= 12 {
                    let inline = (v >> 32).to_le_bytes();
                    Some(String::from_utf8(inline[..len].to_vec()).unwrap())
                } else {
                    let bi = (v >> 64) as u32 as usize;
                    let off = (v >> 96) as u32 as usize;
                    let raw = buffers[bi].as_bytes();
                    Some(
                        std::str::from_utf8(&raw[off..off + len])
                            .unwrap()
                            .to_string(),
                    )
                }
            })
            .collect()
    }

    #[derive(Clone, Copy)]
    enum PageFormat {
        V1Rle,
        V1BitPacked,
        V2,
    }

    let rows = 5_400usize;
    let mut expected: Vec<Option<String>> = Vec::with_capacity(rows);
    let mut valid: Vec<bool> = Vec::with_capacity(rows);
    let mut values_raw = Vec::new();
    for i in 0..rows {
        // Mix null runs, single nulls, and non-nulls with ~2% "google" hits.
        let is_null = (i % 11 == 0) || (1_000..1_040).contains(&i);
        valid.push(!is_null);
        if is_null {
            expected.push(None);
        } else {
            let s = if i % 47 == 0 {
                format!("https://www.google.com/q?id={i:05}&tag=nullable-stream-entry")
            } else {
                format!("https://news.example.org/item/{i:05}/slug-value-padding-abcdef")
            };
            values_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            values_raw.extend_from_slice(s.as_bytes());
            expected.push(Some(s));
        }
    }
    assert!(values_raw.len() > 256 << 10);

    let build_nullable_chunk = |fmt: PageFormat, codec: Compression| -> Bytes {
        let mut chunk = Vec::new();
        match fmt {
            PageFormat::V1Rle | PageFormat::V1BitPacked => {
                let (def_enc, def_bytes) = match fmt {
                    PageFormat::V1Rle => (Encoding::RLE, encode_v1_rle_def(&valid)),
                    #[expect(deprecated, reason = "testing v1 BIT_PACKED levels")]
                    PageFormat::V1BitPacked => {
                        (Encoding::BIT_PACKED, encode_v1_bitpacked_def(&valid))
                    }
                    PageFormat::V2 => unreachable!(),
                };
                let mut raw = def_bytes;
                raw.extend_from_slice(&values_raw);
                let mut compressed = Vec::new();
                Compressor::try_new(codec)
                    .unwrap()
                    .unwrap()
                    .compress(&raw, &mut compressed)
                    .unwrap();
                encode_data_page_v1_header(
                    &mut chunk,
                    &DataPageV1Header {
                        uncompressed_size: raw.len(),
                        compressed_size: compressed.len(),
                        crc: None,
                        num_values: rows as u32,
                        encoding: Encoding::PLAIN,
                        def_level_encoding: def_enc,
                        rep_level_encoding: Encoding::RLE,
                        statistics: None,
                    },
                )
                .unwrap();
                chunk.extend_from_slice(&compressed);
            }
            PageFormat::V2 => {
                let def_bytes = encode_v2_rle_def(&valid);
                let mut compressed_vals = Vec::new();
                Compressor::try_new(codec)
                    .unwrap()
                    .unwrap()
                    .compress(&values_raw, &mut compressed_vals)
                    .unwrap();
                let num_nulls = valid.iter().filter(|&&v| !v).count() as u32;
                encode_data_page_v2_header(
                    &mut chunk,
                    &DataPageV2Header {
                        uncompressed_size: def_bytes.len() + values_raw.len(),
                        compressed_size: def_bytes.len() + compressed_vals.len(),
                        crc: None,
                        num_values: rows as u32,
                        num_nulls,
                        num_rows: rows as u32,
                        encoding: Encoding::PLAIN,
                        def_levels_byte_len: def_bytes.len() as u32,
                        rep_levels_byte_len: 0,
                        is_compressed: true,
                        statistics: None,
                    },
                )
                .unwrap();
                chunk.extend_from_slice(&def_bytes);
                chunk.extend_from_slice(&compressed_vals);
            }
        }
        Bytes::from(chunk)
    };

    let contains_google =
        BytesPredicate::Contains(CompiledContains::new(Bytes::from_static(b"google")));

    for (codec, codec_id) in [
        (Compression::SNAPPY, CompressionCodec::SNAPPY),
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
        (
            Compression::ZSTD(Default::default()),
            CompressionCodec::ZSTD,
        ),
    ] {
        for fmt in [PageFormat::V1Rle, PageFormat::V1BitPacked, PageFormat::V2] {
            let chunk = build_nullable_chunk(fmt, codec);

            // A. Multi-window nullable PageStage::Decompressing Select (with null_allowed = true).
            let pages = Pages::new(
                chunk.clone(),
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(pages, rows as u64, 1, Views::new(Utf8Policy::Strict));
            let mut got_mask = Vec::new();
            let mut got_vals = Vec::new();
            while got_mask.len() < rows {
                let step = (rows - got_mask.len()).min(1_800);
                let (m, col) = leaf
                    .test_filter_bytes(
                        &WindowSelection::All(step),
                        &contains_google,
                        true,
                        true,
                        FilterMode::Select,
                    )
                    .unwrap()
                    .unwrap();
                got_mask.extend(bits(&m));
                got_vals.extend(extract_opt_strings(&col.unwrap()));
            }
            let exp_mask: Vec<bool> = expected
                .iter()
                .map(|v| v.as_deref().is_none_or(|s| s.contains("google")))
                .collect();
            let exp_vals: Vec<Option<String>> = expected
                .iter()
                .zip(&exp_mask)
                .filter(|&(_, &ok)| ok)
                .map(|(v, _)| v.clone())
                .collect();
            assert_eq!(got_mask, exp_mask);
            assert_eq!(got_vals, exp_vals);

            // B. PageStage::Decompressing -> filter_nulls_rows (deferred_value_skips > 0) -> skip -> materialize_page.
            let pages = Pages::new(
                chunk.clone(),
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(pages, rows as u64, 1, Views::new(Utf8Policy::Strict));
            let (m0, _) = leaf
                .test_filter_bytes(
                    &WindowSelection::All(600),
                    &contains_google,
                    false,
                    true,
                    FilterMode::Consume,
                )
                .unwrap()
                .unwrap();
            let exp0: Vec<bool> = expected[..600]
                .iter()
                .map(|v| v.as_deref().is_some_and(|s| s.contains("google")))
                .collect();
            assert_eq!(bits(&m0), exp0);
            // `filter_nulls_rows` accumulates `deferred_value_skips > 0` on PageStage::Decompressing.
            let nulls_m = filter_nulls_rows(leaf.core_mut(), 500, false).unwrap();
            assert_eq!(bits(&nulls_m), valid[600..1100]);
            // `materialize_page` via `read_rows` must flush deferred skips accurately.
            let rest = leaf.read_rows(rows - 1100).unwrap();
            assert_eq!(extract_opt_strings(&rest), expected[1100..]);

            // C. PageStage::Decompressing -> skip() -> early drop (drop order check).
            let pages = Pages::new(
                chunk,
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(pages, rows as u64, 1, Views::new(Utf8Policy::Strict));
            let _ = leaf
                .test_filter_bytes(
                    &WindowSelection::All(400),
                    &contains_google,
                    false,
                    true,
                    FilterMode::Consume,
                )
                .unwrap()
                .unwrap();
            assert_eq!(leaf.skip_rows(300).unwrap(), 300);
            drop(leaf);
        }
    }

    // D. `filter_plain_chunked`: invalid UTF-8 in tile 1 must take
    //    precedence over a corrupt LZ4_RAW / ZSTD second tile.
    for (codec, codec_id) in [
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
        (
            Compression::ZSTD(Default::default()),
            CompressionCodec::ZSTD,
        ),
    ] {
        let mut raw = Vec::new();
        let mut rng_state = 0x1234_5678_9abc_def0u64;
        let n_rows = 6_000usize;
        for i in 0..n_rows {
            let mut s = if i == 3 {
                b"bad-utf8-\xff-in-chunk-prefix-".to_vec()
            } else {
                format!("https://example.net/tile/{i:05}-").into_bytes()
            };
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            s.extend_from_slice(format!("{rng_state:016x}").as_bytes());
            raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            raw.extend_from_slice(&s);
        }
        let mut compressed = Vec::new();
        Compressor::try_new(codec)
            .unwrap()
            .unwrap()
            .compress(&raw, &mut compressed)
            .unwrap();
        if codec_id == CompressionCodec::ZSTD {
            let at = compressed.len() - 32;
            for b in &mut compressed[at..at + 16] {
                *b ^= 0xFF;
            }
        } else {
            compressed.truncate(compressed.len() - 8);
        }
        let mut chunk = Vec::new();
        encode_data_page_v1_header(
            &mut chunk,
            &DataPageV1Header {
                uncompressed_size: raw.len(),
                compressed_size: compressed.len(),
                crc: None,
                num_values: n_rows as u32,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        chunk.extend_from_slice(&compressed);

        let pages = Pages::new(
            Bytes::from(chunk),
            0,
            n_rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, n_rows as u64, 0, Views::new(Utf8Policy::Strict));
        let err = leaf
            .test_filter_bytes(
                &WindowSelection::All(n_rows),
                &contains_google,
                false,
                true,
                FilterMode::Select,
            )
            .unwrap_err();
        match err.kind() {
            par1_format::errors::ParquetErrorKind::General(msg) => assert_eq!(
                msg.as_ref(),
                "invalid UTF-8 in a byte array value",
                "{codec:?} must report invalid UTF-8 before stream error"
            ),
            other => panic!("{codec:?}: expected invalid UTF-8 error, got {other:?}"),
        }
    }

    // E. `FilterMode::Select` on an uncompressed page compacts sparse
    //    adaptive chunks via `finish_selected_ir` instead of pinning the whole page.
    let mut uncomp_raw = Vec::new();
    let uncomp_rows = 4_000usize;
    for i in 0..uncomp_rows {
        let s = if i == 10 || i == 2_000 {
            format!("https://www.google.com/match-{i}-padding-bytes-here")
        } else {
            format!("https://example.org/non-matching-row-{i:05}-padding-bytes")
        };
        uncomp_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        uncomp_raw.extend_from_slice(s.as_bytes());
    }
    let mut uncomp_chunk = Vec::new();
    encode_data_page_v1_header(
        &mut uncomp_chunk,
        &DataPageV1Header {
            uncompressed_size: uncomp_raw.len(),
            compressed_size: uncomp_raw.len(),
            crc: None,
            num_values: uncomp_rows as u32,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        },
    )
    .unwrap();
    uncomp_chunk.extend_from_slice(&uncomp_raw);
    let pages = Pages::new(
        Bytes::from(uncomp_chunk),
        0,
        uncomp_rows as u64,
        None,
        4 << 20,
        false,
    );
    let mut leaf = FlatLeaf::new(pages, uncomp_rows as u64, 0, Views::new(Utf8Policy::Strict));
    let (m, col) = leaf
        .test_filter_bytes(
            &WindowSelection::All(uncomp_rows),
            &contains_google,
            false,
            true,
            FilterMode::Select,
        )
        .unwrap()
        .unwrap();
    assert_eq!(m.count_set(), 2);
    let col = col.unwrap();
    let buffers = match col.data() {
        IrData::BinaryView(leaf) => leaf.buffers(),
        IrData::Utf8View(leaf) => leaf.buffers(),
        _ => panic!("expected View"),
    };
    let pinned: usize = buffers.iter().map(|b| b.len()).sum();
    assert!(
        pinned < 1024,
        "sparse adaptive selection pinned {pinned} bytes of {}B page",
        uncomp_raw.len()
    );
}

#[test]
fn plain_eval_select_keeps_dense_zero_copy_and_compacts_sparse() {
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{DataPageV1Header, encode_data_page_v1_header};
    use par1_format::types::{Compression, CompressionCodec};
    use par1_ir::IrData;

    fn v1_chunk(raw: &[u8], rows: usize, codec: Option<Compression>) -> Bytes {
        let body = if let Some(c) = codec {
            let mut out = Vec::new();
            Compressor::try_new(c)
                .unwrap()
                .unwrap()
                .compress(raw, &mut out)
                .unwrap();
            out
        } else {
            raw.to_vec()
        };
        let mut chunk = Vec::new();
        encode_data_page_v1_header(
            &mut chunk,
            &DataPageV1Header {
                uncompressed_size: raw.len(),
                compressed_size: body.len(),
                crc: None,
                num_values: rows as u32,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        chunk.extend_from_slice(&body);
        Bytes::from(chunk)
    }

    fn single_buf(col: &IrColumn) -> (*const u8, usize) {
        let buffers = match col.data() {
            IrData::BinaryView(leaf) => leaf.buffers(),
            IrData::Utf8View(leaf) => leaf.buffers(),
            _ => panic!("expected View column"),
        };
        assert_eq!(buffers.len(), 1, "expected 1 backing buffer");
        (buffers[0].as_bytes().as_ptr(), buffers[0].len())
    }

    let not_empty = BytesPredicate::Cmp(Comparison::NotEq(Bytes::new()));
    let contains_google =
        BytesPredicate::Contains(CompiledContains::new(Bytes::from_static(b"google")));
    let not_contains_google =
        BytesPredicate::NotContains(CompiledContains::new(Bytes::from_static(b"google")));

    // 1. Dense `<> ''` (~93% non-empty Referer/URL page) across 3 batches
    //    starting with `k * 4 >= rows && k * 3 < rows` (loaded `walk_plain`,
    //    not `walk_plain (streamed)`): all 3 batches share the exact same page
    //    buffer zero-copy. Meanwhile a tiny 64-row prefix on the same page
    //    still compacts instead of pinning the whole page.
    let dense_rows = 12_000usize;
    let mut dense_raw = Vec::new();
    for i in 0..dense_rows {
        let s = if i % 15 == 0 {
            String::new()
        } else {
            format!("https://referer.example.org/path/{i:06}/article-details")
        };
        dense_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        dense_raw.extend_from_slice(s.as_bytes());
    }
    let dense_chunk = v1_chunk(&dense_raw, dense_rows, Some(Compression::SNAPPY));
    let pages = Pages::new(
        dense_chunk.clone(),
        0,
        dense_rows as u64,
        Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
        4 << 20,
        false,
    );
    let mut leaf = FlatLeaf::new(pages, dense_rows as u64, 0, Views::new(Utf8Policy::Strict));
    let (_, c0) = leaf
        .test_filter_bytes(
            &WindowSelection::All(3_000),
            &not_empty,
            false,
            true,
            FilterMode::Select,
        )
        .unwrap()
        .unwrap();
    let (_, c1) = leaf
        .test_filter_bytes(
            &WindowSelection::All(8_192),
            &not_empty,
            false,
            true,
            FilterMode::Select,
        )
        .unwrap()
        .unwrap();
    let (_, c2) = leaf
        .test_filter_bytes(
            &WindowSelection::All(dense_rows - 11_192),
            &not_empty,
            false,
            true,
            FilterMode::Select,
        )
        .unwrap()
        .unwrap();
    let b0 = single_buf(&c0.unwrap());
    let b1 = single_buf(&c1.unwrap());
    let b2 = single_buf(&c2.unwrap());
    assert_eq!(b0.0 as usize % 64, 0);
    assert_eq!(b0.1, dense_raw.len());
    assert_eq!(b1, b0, "batch 1 must share the zero-copy PageBuffer");
    assert_eq!(b2, b0, "tail batch 2 must share the zero-copy PageBuffer");

    let tiny_pages = Pages::new(
        dense_chunk,
        0,
        dense_rows as u64,
        Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
        4 << 20,
        false,
    );
    let mut tiny_leaf = FlatLeaf::new(
        tiny_pages,
        dense_rows as u64,
        0,
        Views::new(Utf8Policy::Strict),
    );
    let (_, tiny_col) = tiny_leaf
        .test_filter_bytes(
            &WindowSelection::All(64),
            &not_empty,
            false,
            true,
            FilterMode::Select,
        )
        .unwrap()
        .unwrap();
    let (_, tiny_pinned) = single_buf(&tiny_col.unwrap());
    assert!(
        tiny_pinned < dense_raw.len() / 20,
        "tiny 64-row prefix pinned {tiny_pinned}B of {}B page",
        dense_raw.len()
    );

    // 2. Byte-dense / row-sparse SearchPhrase-like `<> ''` (~13% row survival,
    //    ~60B phrases -> ~11.8 B/row >= 8 B/row, >50% surviving payload bytes)
    //    must stay zero-copy across batches on both <64 KiB and >=64 KiB pages.
    for (label, sp_rows, codec) in [
        ("small-snappy", 4_500usize, Some(Compression::SNAPPY)),
        ("large-uncomp", 10_000usize, None),
    ] {
        let mut sp_raw = Vec::new();
        for i in 0..sp_rows {
            let s = if i % 8 == 1 {
                format!("search-phrase-query-for-clickbench-row-{i:06}-utf8-payload")
            } else {
                String::new()
            };
            sp_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            sp_raw.extend_from_slice(s.as_bytes());
        }
        assert!(sp_raw.len() >= sp_rows * 8, "{label} should be >= 8 B/row");
        let sp_chunk = v1_chunk(&sp_raw, sp_rows, codec);
        let decomp = codec.and_then(|_| Decompressor::try_new(CompressionCodec::SNAPPY).unwrap());
        let pages = Pages::new(sp_chunk, 0, sp_rows as u64, decomp, 4 << 20, false);
        let mut leaf = FlatLeaf::new(pages, sp_rows as u64, 0, Views::new(Utf8Policy::Strict));
        let first = sp_rows / 2;
        let (_, s0) = leaf
            .test_filter_bytes(
                &WindowSelection::All(first),
                &not_empty,
                false,
                true,
                FilterMode::Select,
            )
            .unwrap()
            .unwrap();
        let (_, s1) = leaf
            .test_filter_bytes(
                &WindowSelection::All(sp_rows - first),
                &not_empty,
                false,
                true,
                FilterMode::Select,
            )
            .unwrap()
            .unwrap();
        let sb0 = single_buf(&s0.unwrap());
        let sb1 = single_buf(&s1.unwrap());
        assert_eq!(sb0.1, sp_raw.len(), "{label}: batch 0 must stay zero-copy");
        assert_eq!(sb1, sb0, "{label}: batch 1 must share zero-copy buffer");
    }

    // 3. Dense `ChunkViewSink::Adaptive` (`NotContains`, ~99% survival) on
    //    an uncompressed multi-batch page stays zero-copy across batches.
    let adap_rows = 6_000usize;
    let mut adap_raw = Vec::new();
    for i in 0..adap_rows {
        let s = if i % 100 == 0 {
            format!("https://www.google.com/match/{i:05}-padding-bytes")
        } else {
            format!("https://example.org/dense-url/{i:05}-padding-bytes")
        };
        adap_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        adap_raw.extend_from_slice(s.as_bytes());
    }
    let adap_chunk = v1_chunk(&adap_raw, adap_rows, None);
    let pages = Pages::new(adap_chunk, 0, adap_rows as u64, None, 4 << 20, false);
    let mut leaf = FlatLeaf::new(pages, adap_rows as u64, 0, Views::new(Utf8Policy::Strict));
    let (_, a0) = leaf
        .test_filter_bytes(
            &WindowSelection::All(3_000),
            &not_contains_google,
            false,
            true,
            FilterMode::Select,
        )
        .unwrap()
        .unwrap();
    let (_, a1) = leaf
        .test_filter_bytes(
            &WindowSelection::All(3_000),
            &not_contains_google,
            false,
            true,
            FilterMode::Select,
        )
        .unwrap()
        .unwrap();
    let ab0 = single_buf(&a0.unwrap());
    let ab1 = single_buf(&a1.unwrap());
    assert_eq!(ab0.1, adap_raw.len());
    assert_eq!(ab1, ab0, "dense Adaptive batches must stay zero-copy");

    // 4. Clustered-sparse `ChunkViewSink::Adaptive` (200 matches in chunk 0
    //    so chunk 0 enters zero-copy `page_views`, 0 matches in rows 200..4000)
    //    must still compact at `finish_selected_ir`.
    let cl_rows = 4_000usize;
    let mut cl_raw = Vec::new();
    for i in 0..cl_rows {
        let s = if i < 200 {
            format!("https://www.google.com/cluster/{i:05}-padding-bytes")
        } else {
            format!("https://example.org/non-matching/{i:05}-padding-bytes")
        };
        cl_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        cl_raw.extend_from_slice(s.as_bytes());
    }
    let cl_chunk = v1_chunk(&cl_raw, cl_rows, None);
    let pages = Pages::new(cl_chunk, 0, cl_rows as u64, None, 4 << 20, false);
    let mut leaf = FlatLeaf::new(pages, cl_rows as u64, 0, Views::new(Utf8Policy::Strict));
    let (cl_m, cl_col) = leaf
        .test_filter_bytes(
            &WindowSelection::All(cl_rows),
            &contains_google,
            false,
            true,
            FilterMode::Select,
        )
        .unwrap()
        .unwrap();
    assert_eq!(cl_m.count_set(), 200);
    let (_, cl_pinned) = single_buf(&cl_col.unwrap());
    assert!(
        cl_pinned < cl_raw.len() / 10,
        "clustered-sparse Adaptive page pinned {cl_pinned}B of {}B",
        cl_raw.len()
    );

    // 5. Large (>= 64 KiB) sparse uncompressed `<> ''` page (~1% non-empty)
    //    must still compact instead of pinning the full page buffer.
    let sp_uncomp_rows = 30_000usize;
    let mut sp_uncomp_raw = Vec::new();
    for i in 0..sp_uncomp_rows {
        let s = if i % 100 == 0 {
            format!("https://example.org/rare-non-empty/{i:05}")
        } else {
            String::new()
        };
        sp_uncomp_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        sp_uncomp_raw.extend_from_slice(s.as_bytes());
    }
    assert!(sp_uncomp_raw.len() >= (64 << 10));
    let sp_uncomp_chunk = v1_chunk(&sp_uncomp_raw, sp_uncomp_rows, None);
    let pages = Pages::new(
        sp_uncomp_chunk,
        0,
        sp_uncomp_rows as u64,
        None,
        4 << 20,
        false,
    );
    let mut leaf = FlatLeaf::new(
        pages,
        sp_uncomp_rows as u64,
        0,
        Views::new(Utf8Policy::Strict),
    );
    let (sp_m, sp_col) = leaf
        .test_filter_bytes(
            &WindowSelection::All(sp_uncomp_rows),
            &not_empty,
            false,
            true,
            FilterMode::Select,
        )
        .unwrap()
        .unwrap();
    assert_eq!(sp_m.count_set(), 300);
    let (_, sp_pinned) = single_buf(&sp_col.unwrap());
    assert!(
        sp_pinned < sp_uncomp_raw.len() / 5,
        "large sparse uncompressed <> '' page pinned {sp_pinned}B of {}B",
        sp_uncomp_raw.len()
    );
}

#[test]
fn compressed_plain_preserves_strict_utf8_across_v1_v2_and_codecs() {
    use arrow_buffer::BooleanBuffer;
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{
        DataPageV1Header, DataPageV2Header, encode_data_page_v1_header, encode_data_page_v2_header,
    };
    use par1_format::types::{Compression, CompressionCodec};

    use crate::value::bytes::Offsets;
    use par1_ir::schema::IrType;

    let build_v1 = |raw: &[u8], rows: usize, codec: Compression| -> Bytes {
        let mut comp = Compressor::try_new(codec).unwrap().unwrap();
        let mut compressed = Vec::new();
        comp.compress(raw, &mut compressed).unwrap();
        let mut out = Vec::new();
        encode_data_page_v1_header(
            &mut out,
            &DataPageV1Header {
                uncompressed_size: raw.len(),
                compressed_size: compressed.len(),
                crc: None,
                num_values: rows as u32,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        out.extend_from_slice(&compressed);
        Bytes::from(out)
    };

    let build_v2_with_levels = |raw: &[u8], rows: usize, codec: Compression| -> Bytes {
        // Non-empty uncompressed v2 definition-level block (`all valid`)
        // exercises non-zero v2 level-prefix offset coordinate mapping.
        let mut def_levels = Vec::new();
        let mut rem = rows;
        while rem > 0 {
            let run = rem.min(60);
            def_levels.push((run << 1) as u8);
            def_levels.push(1);
            rem -= run;
        }
        let mut comp = Compressor::try_new(codec).unwrap().unwrap();
        let mut compressed = Vec::new();
        comp.compress(raw, &mut compressed).unwrap();
        let mut out = Vec::new();
        encode_data_page_v2_header(
            &mut out,
            &DataPageV2Header {
                uncompressed_size: def_levels.len() + raw.len(),
                compressed_size: def_levels.len() + compressed.len(),
                crc: None,
                num_values: rows as u32,
                num_nulls: 0,
                num_rows: rows as u32,
                encoding: Encoding::PLAIN,
                def_levels_byte_len: def_levels.len() as u32,
                rep_levels_byte_len: 0,
                is_compressed: true,
                statistics: None,
            },
        )
        .unwrap();
        out.extend_from_slice(&def_levels);
        out.extend_from_slice(&compressed);
        Bytes::from(out)
    };

    // Pure ASCII page (> 160 KiB, multi-tile) + corrupted variants:
    // (a) pure ASCII (all lengths < 128 -> every tile proven ASCII)
    // (b) single invalid UTF-8 byte in tile 2
    // (c) long string (len == 160 >= 128) followed by invalid UTF-8
    let rows = 3_600usize;
    let mut clean_raw = Vec::new();
    for i in 0..rows {
        let s = format!("https://example.org/ascii/tile-test?row={i:05}");
        clean_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        clean_raw.extend_from_slice(s.as_bytes());
    }
    assert!(clean_raw.len() > 160_000);

    let mut bad_tile2_raw = Vec::new();
    for i in 0..rows {
        let mut s = format!("https://example.org/ascii/tile-test?row={i:05}").into_bytes();
        if i == 3_100 {
            s[10] = 0xFF;
        }
        bad_tile2_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        bad_tile2_raw.extend_from_slice(&s);
    }

    let mut bad_long_raw = Vec::new();
    for i in 0..rows {
        let mut s = if i == 10 {
            vec![b'u'; 160]
        } else {
            format!("https://example.org/ascii/tile-test?row={i:05}").into_bytes()
        };
        if i == 2_900 {
            s[5..8].copy_from_slice(&[0xED, 0xA0, 0x80]); // UTF-16 lone surrogate
        }
        bad_long_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        bad_long_raw.extend_from_slice(&s);
    }

    let contains_pred =
        BytesPredicate::Contains(CompiledContains::new(Bytes::from_static(b"tile-test")));
    let not_empty = BytesPredicate::Cmp(Comparison::NotEq(Bytes::new()));

    let sel_bools: BooleanBuffer = (0..rows)
        .map(|r| matches!(r, 0 | 10 | 2_900 | 3_100))
        .collect();
    let sel_bad = WindowSelection::from_boolean_buffer(&sel_bools);

    for (codec, codec_id) in [
        (Compression::SNAPPY, CompressionCodec::SNAPPY),
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
    ] {
        for v2 in [false, true] {
            // Pure ASCII succeeds across dense Views, Offsets, and predicate eval.
            let clean_chunk = if v2 {
                build_v2_with_levels(&clean_raw, rows, codec)
            } else {
                build_v1(&clean_raw, rows, codec)
            };
            let pages = Pages::new(
                clean_chunk.clone(),
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf_views = FlatLeaf::new(
                pages,
                rows as u64,
                u8::from(v2),
                Views::new(Utf8Policy::Strict),
            );
            let col = leaf_views.read_rows(rows).unwrap();
            assert_eq!(col.len(), rows);

            let pages = Pages::new(
                clean_chunk.clone(),
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf_off = FlatLeaf::new(
                pages,
                rows as u64,
                u8::from(v2),
                Offsets::<i32>::new(Utf8Policy::Strict),
            );
            let col = leaf_off.read_rows(rows).unwrap();
            assert_eq!(col.len(), rows);

            for pred in [&contains_pred, &not_empty] {
                let pages = Pages::new(
                    clean_chunk.clone(),
                    0,
                    rows as u64,
                    Decompressor::try_new(codec_id).unwrap(),
                    4 << 20,
                    false,
                );
                let mut leaf = FlatLeaf::new(
                    pages,
                    rows as u64,
                    u8::from(v2),
                    Views::new(Utf8Policy::Strict),
                );
                let (m, _) = leaf
                    .test_filter_bytes(
                        &WindowSelection::All(rows),
                        pred,
                        false,
                        true,
                        FilterMode::Select,
                    )
                    .unwrap()
                    .unwrap();
                assert_eq!(m.count_set(), rows);
            }

            // Both invalid UTF-8 variants MUST fail strictly on every path.
            for (name, bad_raw) in [("bad-tile2", &bad_tile2_raw), ("bad-long", &bad_long_raw)] {
                let bad_chunk = if v2 {
                    build_v2_with_levels(bad_raw, rows, codec)
                } else {
                    build_v1(bad_raw, rows, codec)
                };

                // Dense Views (tiled & materialized)
                let pages = Pages::new(
                    bad_chunk.clone(),
                    0,
                    rows as u64,
                    Decompressor::try_new(codec_id).unwrap(),
                    4 << 20,
                    false,
                );
                let mut leaf_views = FlatLeaf::new(
                    pages,
                    rows as u64,
                    u8::from(v2),
                    Views::new(Utf8Policy::Strict),
                );
                assert!(
                    leaf_views.read_rows(rows).is_err(),
                    "{codec:?} v2={v2} {name} Views::read must reject invalid UTF-8"
                );

                // Dense Offsets
                let pages = Pages::new(
                    bad_chunk.clone(),
                    0,
                    rows as u64,
                    Decompressor::try_new(codec_id).unwrap(),
                    4 << 20,
                    false,
                );
                let mut leaf_off = FlatLeaf::new(
                    pages,
                    rows as u64,
                    u8::from(v2),
                    Offsets::<i32>::new(Utf8Policy::Strict),
                );
                assert!(
                    leaf_off.read_rows(rows).is_err(),
                    "{codec:?} v2={v2} {name} Offsets::read must reject invalid UTF-8"
                );

                // ValuePredicate eval (Contains & NotEq)
                for pred in [&contains_pred, &not_empty] {
                    let pages = Pages::new(
                        bad_chunk.clone(),
                        0,
                        rows as u64,
                        Decompressor::try_new(codec_id).unwrap(),
                        4 << 20,
                        false,
                    );
                    let mut leaf = FlatLeaf::new(
                        pages,
                        rows as u64,
                        u8::from(v2),
                        Views::new(Utf8Policy::Strict),
                    );
                    assert!(
                        leaf.test_filter_bytes(
                            &WindowSelection::All(rows),
                            pred,
                            false,
                            true,
                            FilterMode::Consume,
                        )
                        .is_err(),
                        "{codec:?} v2={v2} {name} filter_bytes_rows must reject invalid UTF-8"
                    );
                }

                // Selective read selecting the invalid row
                let pages = Pages::new(
                    bad_chunk.clone(),
                    0,
                    rows as u64,
                    Decompressor::try_new(codec_id).unwrap(),
                    4 << 20,
                    false,
                );
                let mut leaf = FlatLeaf::new(
                    pages,
                    rows as u64,
                    u8::from(v2),
                    Views::new(Utf8Policy::Strict),
                );
                assert!(
                    leaf.read_selected(&sel_bad, &IrType::Utf8View, true)
                        .is_err(),
                    "{codec:?} v2={v2} {name} read_selected_rows must reject invalid UTF-8"
                );
            }
        }
    }
}
