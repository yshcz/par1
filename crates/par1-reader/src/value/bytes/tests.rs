use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrData;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::IrBuf;
use par1_kernel::levels::LevelDecoder;
use par1_kernel::plain::decode_bytes::view_of;

use super::*;
use crate::page::{PageBuffer, PagePool, Pages};
use crate::selection::WindowSelection;
use crate::value::{Batch, BufMode, DictEmit, PageCtl, ValueDecoder};
use arrow_buffer::BooleanBuffer;

fn frame(out: &mut Vec<u8>, value: &[u8]) {
    out.extend_from_slice(&u32::try_from(value.len()).unwrap().to_le_bytes());
    out.extend_from_slice(value);
}

fn selection(bits: &[bool]) -> WindowSelection {
    let bits: BooleanBuffer = bits.iter().copied().collect();
    WindowSelection::from_boolean_buffer(&bits)
}

type ScanOutput = (usize, usize, Vec<Option<Vec<u8>>>, Batch);

fn scan(
    data: &[u8],
    scan_from: usize,
    keep: &[bool],
    def: Option<&[u8]>,
    validate_utf8: bool,
) -> Result<ScanOutput> {
    let mut levels = LevelDecoder::rle(def.unwrap_or_default(), u8::from(def.is_some())).unwrap();
    let mut pos = scan_from;
    let mut batch = Batch::default();
    let mut emitted = Vec::new();
    let took = select_plain_bytes(
        def.is_some(),
        validate_utf8,
        &mut levels,
        data,
        &mut pos,
        &selection(keep).as_mask_slice().unwrap(),
        &mut BitBufferBuilder::new(64),
        &mut batch,
        |value| {
            emitted.push(value.map(|(_, bytes)| bytes.to_vec()));
            Ok(DictEmit::Continue)
        },
    )?;
    Ok((took, pos, emitted, batch))
}

fn assert_invalid_utf8(error: ParquetError) {
    match error.kind() {
        par1_format::errors::ParquetErrorKind::General(s) => {
            assert_eq!(s.as_ref(), "invalid UTF-8 in string column");
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

/// Views of every `step`-th 20-byte value of a 4096-value page, from
/// one family that compacts into buffers of `pool`.
fn sparse_views(pool: &Arc<PagePool>, step: usize, span: bool) -> (Views, Vec<Vec<u8>>) {
    let value = |i: usize| format!("value-{i:05}-abcdefgh").into_bytes();
    let mut page = Vec::new();
    let mut views = Vec::new();
    let mut kept = Vec::new();
    for i in 0..4096 {
        let at = u32::try_from(page.len()).unwrap();
        page.extend_from_slice(&value(i));
        // A dense run in the middle: its span is short enough to copy
        // whole; otherwise the survivors are packed one by one
        let keep = if span {
            (1024..3584).contains(&i) && i % 5 != 0
        } else {
            i % step == 0
        };
        if keep {
            views.push(view_of(&value(i), 0, at));
            kept.push(value(i));
        }
    }
    let mut family = Views::new(true).with_page_pool(Some(Arc::clone(pool)));
    family.views = views;
    family.buffers = vec![IrBuf::from_vec(page)];
    (family, kept)
}

fn view_values(family: &Views) -> Vec<Vec<u8>> {
    family
        .views
        .iter()
        .map(|&v| {
            let buf = family.buffers[(v >> 64) as u32 as usize].bytes();
            let at = (v >> 96) as u32 as usize;
            buf[at..at + v as u32 as usize].to_vec()
        })
        .collect()
}

#[test]
fn compaction_buffers_return_to_the_pool_within_the_retention_bound() {
    for span in [false, true] {
        let pool = PagePool::for_columns(1);
        let (mut first, kept) = sparse_views(&pool, 20, span);
        first.compact_sparse_buffers().unwrap();
        assert_eq!(view_values(&first), kept, "span={span}");
        let live: usize = kept.iter().map(Vec::len).sum();
        let visible: usize = first.buffers.iter().map(|b| b.bytes().len()).sum();
        assert!(
            visible >= live && visible.saturating_mul(3) <= live.saturating_mul(4),
            "span={span}: {visible} bytes kept for {live} live"
        );
        let arena = first.buffers[0].bytes().as_ptr();
        assert_eq!(pool.len(), 0);

        // Dropping the batch hands its buffer back, within the bound
        drop(std::mem::take(&mut first.buffers));
        assert_eq!(pool.len(), 1, "span={span}");
        assert!(pool.total_bytes().saturating_mul(3) <= visible.saturating_mul(4));

        // The next batch of the same shape reuses it
        let (mut second, kept) = sparse_views(&pool, 20, span);
        second.compact_sparse_buffers().unwrap();
        assert_eq!(view_values(&second), kept, "span={span}");
        assert_eq!(second.buffers[0].bytes().as_ptr(), arena, "span={span}");
        assert_eq!(pool.len(), 0);
        drop(second);

        // A batch with far fewer survivors does not take a buffer that
        // would keep more than 4/3 of its bytes
        let (mut sparse, kept) = sparse_views(&pool, 400, false);
        sparse.compact_sparse_buffers().unwrap();
        assert_eq!(view_values(&sparse), kept, "span={span}");
        assert_ne!(sparse.buffers[0].bytes().as_ptr(), arena, "span={span}");
        assert_eq!(pool.len(), 1, "span={span}");
    }
}

#[test]
fn plain_utf8_runs_match_scalar_for_selected_values() {
    for count in [63, 64, 65, 257] {
        for nullable in [false, true] {
            let keep: Vec<_> = (0..count)
                .map(|i| match i {
                    64 if count == 65 => true,
                    64..=127 => false,
                    128..=191 => !nullable || i % 2 == 0,
                    _ => i % 13 != 4,
                })
                .collect();
            let values: Vec<_> = (0..count)
                .map(|i| {
                    if nullable && (i % 7 == 0 || ((128..192).contains(&i) && keep[i])) {
                        None
                    } else if keep[i] {
                        let len = [0, 12, 13, 127, 128, 255, 256, 32768][i % 8];
                        let mut value = vec![b'x'; len];
                        if len >= 4 {
                            value[..2].copy_from_slice("é".as_bytes());
                            value[len - 2..].copy_from_slice("ß".as_bytes());
                        }
                        Some(value)
                    } else {
                        Some(vec![0xff, 0xc2])
                    }
                })
                .collect();
            let mut data = vec![0xFF; 3];
            let mut def = Vec::new();
            for value in &values {
                def.extend([2, u8::from(value.is_some())]);
                if let Some(value) = value {
                    frame(&mut data, value);
                }
            }
            let expected: Vec<_> = values
                .into_iter()
                .zip(&keep)
                .filter(|(_, keep)| **keep)
                .map(|(value, _)| {
                    value.inspect(|value| assert!(std::str::from_utf8(value).is_ok()))
                })
                .collect();
            let (took, pos, values, mut batch) =
                scan(&data, 3, &keep, nullable.then_some(def.as_slice()), true).unwrap();
            assert_eq!((took, pos), (count, data.len()));
            let (slots, validity) = batch.take_ir();
            assert_eq!(slots, expected.len());
            assert_eq!(values, expected);
            for (i, value) in expected.iter().enumerate() {
                assert_eq!(
                    validity.as_ref().is_none_or(|v| v.mask().is_valid(i)),
                    value.is_some()
                );
            }
        }
    }
}

#[test]
fn plain_utf8_run_boundaries_do_not_heal_invalid_values() {
    for len in [127, 128, 255, 256, 32768] {
        let next = vec![b'x'; len];
        for (values, keep) in [
            (
                [b"\xc2".as_slice(), next.as_slice(), b"ignored".as_slice()],
                [true, true, false],
            ),
            (
                [b"\xc2".as_slice(), b"\x80".as_slice(), next.as_slice()],
                [true, false, true],
            ),
            (
                [next.as_slice(), b"\xff".as_slice(), b"\x80".as_slice()],
                [true, false, true],
            ),
        ] {
            assert!(
                values
                    .iter()
                    .zip(keep)
                    .any(|(v, k)| k && std::str::from_utf8(v).is_err())
            );
            let mut data = Vec::new();
            for value in values {
                frame(&mut data, value);
            }
            let err = scan(&data, 0, &keep, None, true).err().unwrap();
            assert_invalid_utf8(err);
            assert!(scan(&data, 0, &keep, None, false).is_ok());
        }
    }
}

#[test]
fn plain_utf8_run_flushes_before_later_errors() {
    let keep = [true, true, false];
    for (suffix, message) in [
        (
            b"\x01\x00".as_slice(),
            "PLAIN byte array truncated in length prefix",
        ),
        (
            b"\x02\x00\x00\x00x".as_slice(),
            "PLAIN byte array value extends past end of page",
        ),
    ] {
        for value in [b"valid".as_slice(), b"\xff".as_slice()] {
            let mut data = Vec::new();
            frame(&mut data, value);
            data.extend_from_slice(suffix);
            let err = scan(&data, 0, &keep, None, true).err().unwrap();
            if std::str::from_utf8(value).is_ok() {
                assert!(
                    matches!(err.kind(), par1_format::errors::ParquetErrorKind::EOF(s) if s == message)
                );
            } else {
                assert_invalid_utf8(err);
            }
        }
    }
    let mut data = Vec::new();
    for _ in 0..64 {
        frame(&mut data, b"\xff");
    }
    let mut keep = vec![true; 66];
    keep[65] = false;
    let def = [2, 1].repeat(64); // the next word runs out of definition levels
    assert_invalid_utf8(scan(&data, 0, &keep, Some(&def), true).err().unwrap());

    let mut levels = LevelDecoder::rle(&[], 0).unwrap();
    let mut calls = 0;
    let err = select_plain_bytes(
        false,
        true,
        &mut levels,
        &data,
        &mut 0,
        &selection(&[true, true, false]).as_mask_slice().unwrap(),
        &mut BitBufferBuilder::new(64),
        &mut Batch::default(),
        |_| {
            calls += 1;
            if calls == 1 {
                Ok(DictEmit::Continue)
            } else {
                Err(ParquetError::general("emit failed"))
            }
        },
    )
    .err()
    .unwrap();
    assert_invalid_utf8(err);
}

#[test]
fn plain_utf8_stop_validates_accepted_values_and_rewinds_nullable_input() {
    for first in [b"ok".as_slice(), b"\xff".as_slice()] {
        let mut data = Vec::new();
        frame(&mut data, first);
        let second = data.len();
        frame(&mut data, b"\xc2");
        frame(&mut data, b"last");
        // A selected null has no bytes; the null immediately after Stop
        // is unselected and checks the level position on resume.
        let def = [2, 1, 2, 0, 2, 1, 2, 0, 2, 1];
        let mut levels = LevelDecoder::rle(&def, 1).unwrap();
        let mut scratch = BitBufferBuilder::new(64);
        let mut pos = 0;
        let mut batch = Batch::default();
        let mut offsets = Offsets::<i32>::with_max_bytes(true, first.len());
        let result = select_plain_bytes(
            true,
            true,
            &mut levels,
            &data,
            &mut pos,
            &selection(&[true, true, true, false, true])
                .as_mask_slice()
                .unwrap(),
            &mut scratch,
            &mut batch,
            |value| match value {
                None => offsets.push_null_slot().map(|()| DictEmit::Continue),
                Some((_, bytes)) => offsets.push_strict_value(bytes, first.len(), Utf8Check::Run),
            },
        );
        if first == b"\xff" {
            assert_invalid_utf8(result.unwrap_err());
            continue;
        }
        assert_eq!(result.unwrap(), 2);
        assert_eq!(pos, second);
        let (n, validity) = batch.take_ir();
        assert_eq!(n, 2);
        let validity = validity.unwrap();
        assert!(validity.mask().is_valid(0));
        assert!(!validity.mask().is_valid(1));
        let keep = selection(&[true, false, true]);
        let mask = keep.as_mask_slice().unwrap();
        let mut seen = Vec::new();
        let mut trial_pos = pos;
        let err = select_plain_bytes(
            true,
            true,
            &mut levels.clone(),
            &data,
            &mut trial_pos,
            &mask,
            &mut scratch,
            &mut Batch::default(),
            |value| {
                seen.push(value.map(|(offset, slice)| (offset, slice.to_vec())));
                Ok(DictEmit::Continue)
            },
        )
        .unwrap_err();
        assert_invalid_utf8(err);
        // The unselected null at row 1 does not advance `pos`, so `b"\xc2"` and
        // `b"last"` stay contiguous in one batched UTF-8 run validated on flush.
        assert_eq!(
            seen,
            [
                Some((second + 4, b"\xc2".to_vec())),
                Some((second + 9, b"last".to_vec())),
            ]
        );
        let mut resumed = Vec::new();
        let rows = select_plain_bytes(
            true,
            false,
            &mut levels,
            &data,
            &mut pos,
            &mask,
            &mut scratch,
            &mut batch,
            |value| {
                resumed.push(value.map(|(_, slice)| slice.to_vec()));
                Ok(DictEmit::Continue)
            },
        )
        .unwrap();
        assert_eq!((rows, pos), (3, data.len()));
        assert_eq!(resumed, [Some(b"\xc2".to_vec()), Some(b"last".to_vec())]);
    }
}

#[test]
fn direct_pack_dense_validates_masked_prefixes_and_preserves_error_precedence() {
    let pool = PagePool::for_columns(1);
    for count in [1usize, 255, 256, 257, 600] {
        let mut data = Vec::new();
        let mut expected = Vec::new();
        for i in 0..count {
            let len = [0, 5, 12, 13, 127, 128, 255, 256][i % 8];
            let mut val = vec![b'a' + (i % 26) as u8; len];
            if len >= 4 {
                val[..2].copy_from_slice("é".as_bytes());
                val[len - 2..].copy_from_slice("ß".as_bytes());
            }
            frame(&mut data, &val);
            expected.push(val);
        }
        let mut views = Views::new(true).with_page_pool(Some(Arc::clone(&pool)));
        let page_buf = PageBuffer::from_vec(data.clone());
        let page_ctx = PageCtl {
            buffer: &page_buf,
            values_start: 0,
            id: 0,
            rows_left: count,
            buf_mode: BufMode::Pack,
        };
        let mut pos = 0;
        views
            .decode_plain_direct_pack(&data, &mut pos, count, &page_ctx)
            .unwrap();
        assert_eq!(pos, data.len());
        let col = views.finish_selected_ir(count, None).unwrap();
        let (raw_views, buffers) = match col.data() {
            IrData::BinaryView(leaf) => (leaf.as_slice(), leaf.buffers()),
            IrData::Utf8View(leaf) => (leaf.as_slice(), leaf.buffers()),
            _ => panic!("expected views"),
        };
        let mut live_long = 0usize;
        for (i, &v) in raw_views.iter().enumerate() {
            let len = v as u32 as usize;
            let got = if len <= 12 {
                v.to_le_bytes()[4..4 + len].to_vec()
            } else {
                live_long += len;
                let bi = (v >> 64) as u32 as usize;
                let off = (v >> 96) as u32 as usize;
                buffers[bi].as_bytes()[off..off + len].to_vec()
            };
            assert_eq!(got, expected[i], "count={count} row={i}");
        }
        let buf_bytes: usize = buffers.iter().map(|b| b.len()).sum();
        assert_eq!(buf_bytes, live_long, "count={count}");
    }

    // Split multi-byte UTF-8 across a high-byte length prefix must fail.
    let mut head = vec![b'a'; 126];
    head.extend_from_slice(&[0xE2, 0x82]);
    let mut tail = vec![0xAC];
    tail.extend_from_slice(&[b'b'; 127]);
    let mut bad_split = Vec::new();
    frame(&mut bad_split, &head);
    frame(&mut bad_split, &tail);
    let mut views = Views::new(true);
    let bad_split_buf = PageBuffer::from_vec(bad_split.clone());
    let bad_split_ctx = PageCtl {
        buffer: &bad_split_buf,
        values_start: 0,
        id: 0,
        rows_left: 2,
        buf_mode: BufMode::Pack,
    };
    let mut pos = 0;
    let err = views
        .decode_plain_direct_pack(&bad_split, &mut pos, 2, &bad_split_ctx)
        .unwrap_err();
    assert_invalid_utf8(err);

    // Invalid UTF-8 earlier in a chunk takes precedence over a later truncation error.
    let mut bad_before_eof = Vec::new();
    frame(&mut bad_before_eof, b"invalid-\xff-bytes-long-value");
    bad_before_eof.extend_from_slice(&10u32.to_le_bytes());
    bad_before_eof.extend_from_slice(b"short");
    let bad_eof_buf = PageBuffer::from_vec(bad_before_eof.clone());
    let bad_eof_ctx = PageCtl {
        buffer: &bad_eof_buf,
        values_start: 0,
        id: 0,
        rows_left: 2,
        buf_mode: BufMode::Pack,
    };
    let mut views = Views::new(true);
    let mut pos = 0;
    let err = views
        .decode_plain_direct_pack(&bad_before_eof, &mut pos, 2, &bad_eof_ctx)
        .unwrap_err();
    assert_invalid_utf8(err);

    // Even when `n > input.len() / 4` (truncated page claiming many rows),
    // invalid UTF-8 in an earlier complete value must take precedence over EOF.
    let bad_eof_ctx_many = PageCtl {
        buffer: &bad_eof_buf,
        values_start: 0,
        id: 0,
        rows_left: 1000,
        buf_mode: BufMode::Pack,
    };
    let mut views = Views::new(true);
    let mut pos = 0;
    let err = views
        .decode_plain_direct_pack(&bad_before_eof, &mut pos, 1000, &bad_eof_ctx_many)
        .unwrap_err();
    assert_invalid_utf8(err);

    // Requesting a packed value larger than `u32::MAX` must error before
    // attempting a 4 GiB reservation.
    let mut views = Views::new(false);
    assert!(views.ensure_packed_room(u32::MAX as usize + 1, 0).is_err());
}

#[test]
fn select_plain_views_streamed_corrupt_tail_and_utf8_precedence() {
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{DataPageV1Header, encode_data_page_v1_header};
    use par1_format::types::{Compression, CompressionCodec, Encoding};
    use par1_kernel::levels::LevelDecoder;

    use crate::page::Page;

    let build_raw = |corrupt_first_utf8: bool| -> (Vec<u8>, usize) {
        let mut raw = Vec::new();
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let rows = 6_000usize;
        for i in 0..rows {
            let mut s = if corrupt_first_utf8 && i == 2 {
                b"invalid-utf8-\xff-in-first-tile-".to_vec()
            } else {
                format!("https://example.org/stream/row-{i:05}-").into_bytes()
            };
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            s.extend_from_slice(format!("{state:016x}").as_bytes());
            frame(&mut raw, &s);
        }
        (raw, rows)
    };

    for (codec, codec_id) in [
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
        (
            Compression::ZSTD(Default::default()),
            CompressionCodec::ZSTD,
        ),
    ] {
        for corrupt_first_utf8 in [false, true] {
            let (raw, rows) = build_raw(corrupt_first_utf8);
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

            let mut page_bytes = Vec::new();
            encode_data_page_v1_header(
                &mut page_bytes,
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
            page_bytes.extend_from_slice(&compressed);

            // Fresh pool (`!wholly_init`) so a failed fill exercises
            // `DecompressingPage::avail()` bounds without OOB panic.
            let mut pages = Pages::new(
                bytes::Bytes::from(page_bytes),
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            )
            .with_page_pool(PagePool::for_columns(1));
            let Some(Page::Data(header)) = pages.next().unwrap() else {
                panic!("expected data page");
            };
            let mut stream = pages.begin_decompress(&header.body).unwrap().unwrap();
            let mut mask_bits = BitBufferBuilder::new(rows);
            // Select row 2 (in tile 1) and row `rows - 1` (forces filling
            // into the corrupted tail).
            let mut flags = vec![false; rows];
            flags[2] = true;
            flags[rows - 1] = true;
            mask_bits.append_slice(&flags);
            let bitmap = mask_bits.finish_bitmap();
            let win_sel = crate::selection::WindowSelection::from_mask(bitmap.mask());
            let sel = win_sel.as_mask_slice().unwrap();
            let mut levels = LevelDecoder::rle(&[], 0).unwrap();
            let mut views = Views::new(true);
            views.reserve_views(sel.selected()).unwrap();
            let mut scratch = BitBufferBuilder::new(0);
            let mut batch = Batch::default();
            let tile_step = stream.preferred_tile_bytes().max(32 << 10);
            let mut source =
                super::plain_source::StreamSource::new(&mut pages, &mut stream, tile_step);
            let mut val_pos = 0usize;

            let err = select_plain_views_direct_pack_from(
                false,
                &mut levels,
                &mut source,
                &mut val_pos,
                &sel,
                &mut scratch,
                &mut batch,
                &mut views,
                256,
            )
            .unwrap_err();
            if corrupt_first_utf8 {
                assert_invalid_utf8(err);
            } else {
                assert!(
                    matches!(err.kind(), par1_format::errors::ParquetErrorKind::General(m) if m.starts_with("Corrupt ")),
                    "expected corrupt stream error for {codec:?}, got {err:?}"
                );
            }
        }
    }
}

#[test]
fn conditional_nul_staged_and_direct_pack_utf8_boundary_isolation() {
    use super::utf8_run::StagedUtf8;
    use crate::value::SelectCtl;

    // 1. StagedUtf8 directly: adjacent truncated lead + stray continuation must NEVER heal.
    for (a, b) in [
        (b"\xc2".as_slice(), b"\x80".as_slice()),
        (b"prefix\xe0\xa0".as_slice(), b"\x80suffix".as_slice()),
        (b"prefix\xf0\x9f\x98".as_slice(), b"\x80suffix".as_slice()),
        (
            b"0123456789abc\xc2".as_slice(),
            b"\x80abcdefghijklm".as_slice(),
        ),
    ] {
        let mut s = StagedUtf8::new();
        let res = s.push(a).and_then(|()| s.push(b)).and_then(|()| s.flush());
        assert_invalid_utf8(res.unwrap_err());
    }

    // Valid multi-byte endings exceeding 4 KiB staging buffer capacity must succeed.
    {
        let mut s = StagedUtf8::new();
        for i in 0..400usize {
            let text = match i % 4 {
                0 => "café",
                1 => "日本語テスト文字列",
                2 => "😀🚀🎉",
                _ => "ascii-tail-0123456789",
            };
            s.push(text.as_bytes()).unwrap();
        }
        // Large (>= 1024B) valid and invalid strings flush prior staged bytes first.
        let big_ok = "é".repeat(700);
        s.push(big_ok.as_bytes()).unwrap();
        s.flush().unwrap();

        let mut s2 = StagedUtf8::new();
        s2.push(b"\xc2").unwrap();
        assert_invalid_utf8(s2.push(big_ok.as_bytes()).unwrap_err());

        let mut s3 = StagedUtf8::new();
        s3.push(b"valid").unwrap();
        let mut big_bad = vec![b'a'; 1200];
        big_bad[600] = 0xFF;
        assert_invalid_utf8(s3.push(&big_bad).unwrap_err());
    }

    // 2. DirectPack and ZeroCopy via Views::select_page: boundary-split invalid
    //    sequences (both inline <= 12B and long > 12B) must always fail, while
    //    valid multi-byte strings mixed with unselected garbage bytes succeed
    //    with exact payload bytes (no leaked NUL separator).
    for buf_mode in [BufMode::Pack, BufMode::Pin] {
        // Adjacent long strings ending in 0xC2 and starting with 0x80.
        for (a, b) in [
            (
                b"0123456789abc\xc2".as_slice(),
                b"\x80abcdefghijklm".as_slice(),
            ),
            (b"inline\xc2".as_slice(), b"\x80tail".as_slice()),
            (
                b"0123456789abc\xe0\xa0".as_slice(),
                b"\x80abcdefghijklm".as_slice(),
            ),
        ] {
            let mut raw = Vec::new();
            frame(&mut raw, a);
            frame(&mut raw, b"\xff\xfe"); // unselected garbage row
            frame(&mut raw, b);
            let page_buf = PageBuffer::from_vec(raw);
            let sel_win = selection(&[true, false, true]);
            let sel = sel_win.as_mask_slice().unwrap();
            let mut levels = LevelDecoder::rle(&[], 0).unwrap();
            let mut views = Views::new(true);
            let mut values = Values::Plain {
                data: page_buf.as_slice(),
                pos: 0,
            };
            let mut scratch = BitBufferBuilder::new(0);
            let mut batch = Batch::default();
            let err = views
                .select_page(
                    &mut values,
                    &mut SelectCtl {
                        nullable: false,
                        levels: &mut levels,
                        page: &PageCtl {
                            buffer: &page_buf,
                            values_start: 0,
                            id: 1,
                            rows_left: 3,
                            buf_mode,
                        },
                        sel: &sel,
                        scratch: &mut scratch,
                        scratch_keys: &mut Vec::new(),
                        batch: &mut batch,
                    },
                )
                .err()
                .unwrap();
            assert_invalid_utf8(err);
        }

        // Valid mixed runs (< 8 and >= 8) with unselected invalid UTF-8 rows and
        // non-ASCII-ending strings (verifying no NUL leaks into view payloads).
        let mut raw = Vec::new();
        let mut keep = Vec::new();
        let mut expected = Vec::new();
        for i in 0..80usize {
            let selected = i % 5 == 0 || (20..36).contains(&i);
            keep.push(selected);
            if selected {
                let s = match i % 4 {
                    0 => format!("café-{i:03}"), // inline <= 12B non-ASCII
                    1 => format!("https://example.org/path/{i:04}/é"), // > 12B ends >= 0x80
                    2 => format!("https://example.org/ascii/{i:04}"), // > 12B ends ASCII
                    _ => format!("日本語-{i:04}-テスト文字列"), // > 12B multi-byte
                };
                frame(&mut raw, s.as_bytes());
                expected.push(s);
            } else {
                frame(&mut raw, b"\xff\xc2\x80\xfe");
            }
        }
        let page_buf = PageBuffer::from_vec(raw);
        let sel_win = selection(&keep);
        let sel = sel_win.as_mask_slice().unwrap();
        let mut levels = LevelDecoder::rle(&[], 0).unwrap();
        let mut views = Views::new(true);
        let mut values = Values::Plain {
            data: page_buf.as_slice(),
            pos: 0,
        };
        let mut scratch = BitBufferBuilder::new(0);
        let mut batch = Batch::default();
        views
            .select_page(
                &mut values,
                &mut SelectCtl {
                    nullable: false,
                    levels: &mut levels,
                    page: &PageCtl {
                        buffer: &page_buf,
                        values_start: 0,
                        id: 2,
                        rows_left: keep.len(),
                        buf_mode,
                    },
                    sel: &sel,
                    scratch: &mut scratch,
                    scratch_keys: &mut Vec::new(),
                    batch: &mut batch,
                },
            )
            .unwrap();
        let (n, nulls) = batch.take_ir();
        assert_eq!(n, expected.len());
        let col = views.finish_selected_ir(n, nulls).unwrap();
        let (out_views, buffers) = match col.data() {
            IrData::BinaryView(leaf) => (leaf.as_slice(), leaf.buffers()),
            IrData::Utf8View(leaf) => (leaf.as_slice(), leaf.buffers()),
            _ => panic!("expected View"),
        };
        let got: Vec<String> = out_views
            .iter()
            .map(|&v| {
                let len = v as u32 as usize;
                if len <= 12 {
                    let bytes = (v >> 32).to_le_bytes();
                    String::from_utf8(bytes[..len].to_vec()).unwrap()
                } else {
                    let bi = (v >> 64) as u32 as usize;
                    let off = (v >> 96) as u32 as usize;
                    let raw = buffers[bi].as_bytes();
                    std::str::from_utf8(&raw[off..off + len])
                        .unwrap()
                        .to_string()
                }
            })
            .collect();
        assert_eq!(got, expected, "{buf_mode:?}");

        // Error precedence: invalid UTF-8 (inline or long) precedes later truncation EOF.
        for bad in [b"bad\xff".as_slice(), b"0123456789abc\xff".as_slice()] {
            let mut trunc = Vec::new();
            frame(&mut trunc, bad);
            trunc.extend_from_slice(&[0x10, 0x00, 0x00, 0x00, b'a', b'b']); // truncated row 1
            let page_buf = PageBuffer::from_vec(trunc);
            let sel_win = selection(&[true, true, false]);
            let sel = sel_win.as_mask_slice().unwrap();
            let mut levels = LevelDecoder::rle(&[], 0).unwrap();
            let mut views = Views::new(true);
            let mut values = Values::Plain {
                data: page_buf.as_slice(),
                pos: 0,
            };
            let mut scratch = BitBufferBuilder::new(0);
            let mut batch = Batch::default();
            let err = views
                .select_page(
                    &mut values,
                    &mut SelectCtl {
                        nullable: false,
                        levels: &mut levels,
                        page: &PageCtl {
                            buffer: &page_buf,
                            values_start: 0,
                            id: 3,
                            rows_left: 3,
                            buf_mode,
                        },
                        sel: &sel,
                        scratch: &mut scratch,
                        scratch_keys: &mut Vec::new(),
                        batch: &mut batch,
                    },
                )
                .err()
                .unwrap();
            assert_invalid_utf8(err);
        }
    }
}
