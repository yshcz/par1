use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::IrData;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::IrBuf;
use par1_kernel::levels::LevelDecoder;
use par1_kernel::plain::decode_bytes::view_of;

use super::buffer_table::{Retention, ViewBufferTable};
use super::*;
use crate::page::{PageBuffer, PagePool, Pages};
use crate::selection::WindowSelection;
use crate::value::extent::{MAX_VIEW_BUF_INDEX, MAX_VIEW_OFFSET};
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
    let mut family = Views::new(Utf8Policy::Strict).with_page_pool(Some(Arc::clone(pool)));
    family.views = views;
    family
        .buffers
        .register_page(0, IrBuf::from_vec(page), Retention::Inspect)
        .unwrap();
    (family, kept)
}

fn view_values(family: &Views) -> Vec<Vec<u8>> {
    family
        .views
        .iter()
        .map(|&v| {
            let buf = family
                .buffers
                .slot_bytes((v >> 64) as u32 as usize)
                .unwrap();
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
        let visible: usize = first.buffers.iter_sealed().map(|(b, _, _)| b.len()).sum();
        assert!(
            visible >= live && visible.saturating_mul(3) <= live.saturating_mul(4),
            "span={span}: {visible} bytes kept for {live} live"
        );
        let arena = first.buffers.slot_bytes(0).unwrap().as_ptr();
        assert_eq!(pool.len(), 0);

        // Dropping the batch hands its buffer back, within the bound
        drop(first.buffers.take_raw_buffers());
        assert_eq!(pool.len(), 1, "span={span}");
        assert!(pool.total_bytes().saturating_mul(3) <= visible.saturating_mul(4));

        // The next batch of the same shape reuses it
        let (mut second, kept) = sparse_views(&pool, 20, span);
        second.compact_sparse_buffers().unwrap();
        assert_eq!(view_values(&second), kept, "span={span}");
        assert_eq!(
            second.buffers.slot_bytes(0).unwrap().as_ptr(),
            arena,
            "span={span}"
        );
        assert_eq!(pool.len(), 0);
        drop(second);

        // A batch with far fewer survivors does not take a buffer that
        // would keep more than 4/3 of its bytes
        let (mut sparse, kept) = sparse_views(&pool, 400, false);
        sparse.compact_sparse_buffers().unwrap();
        assert_eq!(view_values(&sparse), kept, "span={span}");
        assert_ne!(
            sparse.buffers.slot_bytes(0).unwrap().as_ptr(),
            arena,
            "span={span}"
        );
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
        let mut offsets = Offsets::<i32>::with_max_bytes(Utf8Policy::Strict, first.len());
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
        let mut views = Views::new(Utf8Policy::Strict).with_page_pool(Some(Arc::clone(&pool)));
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
        let col = views.finish_selected_ir(None).unwrap();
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
    let mut views = Views::new(Utf8Policy::Strict);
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
    let mut views = Views::new(Utf8Policy::Strict);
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
    let mut views = Views::new(Utf8Policy::Strict);
    let mut pos = 0;
    let err = views
        .decode_plain_direct_pack(&bad_before_eof, &mut pos, 1000, &bad_eof_ctx_many)
        .unwrap_err();
    assert_invalid_utf8(err);

    // Requesting a packed value larger than `MAX_VIEW_OFFSET` must error before
    // attempting a multi-GiB reservation.
    let mut views = Views::new(Utf8Policy::Binary);
    assert!(views.ensure_packed_room(MAX_VIEW_OFFSET + 1, 0).is_err());
    assert!(views.ensure_packed_room(u32::MAX as usize + 1, 0).is_err());
}

#[test]
fn view_buffer_table_retention_transitions_and_i32_bounds() {
    let mut table = ViewBufferTable::default();
    assert!(table.is_empty());

    let page_idx = table
        .ensure_page(
            10,
            || IrBuf::from_vec(b"page-ten".to_vec()),
            Retention::Inspect,
        )
        .unwrap();
    assert_eq!(page_idx, 0);
    assert_eq!(table.slot_retention(0), Some(Retention::Inspect));
    assert!(!table.all_kept());
    assert!(!table.mark_page_kept(99));
    assert!(table.mark_page_kept(10));
    assert_eq!(table.slot_retention(0), Some(Retention::Keep));
    // Re-registering an already-kept page with `Inspect` never downgrades it.
    let page_idx_again = table
        .ensure_page(
            10,
            || unreachable!("page already registered"),
            Retention::Inspect,
        )
        .unwrap();
    assert_eq!(page_idx_again, 0);
    assert_eq!(table.slot_retention(0), Some(Retention::Keep));
    assert!(table.all_kept());

    let dict = [
        IrBuf::from_vec(b"dict-a".to_vec()),
        IrBuf::from_vec(b"dict-b".to_vec()),
    ];
    let shift = table.ensure_dict(&dict, Retention::Inspect).unwrap();
    assert_eq!(shift, 1);
    assert_eq!(table.slot_retention(1), Some(Retention::Inspect));
    assert_eq!(table.slot_retention(2), Some(Retention::Inspect));
    assert!(!table.all_kept());
    assert_eq!(table.ensure_dict(&dict, Retention::Keep).unwrap(), 1);
    assert_eq!(table.slot_retention(1), Some(Retention::Keep));
    assert_eq!(table.slot_retention(2), Some(Retention::Keep));
    assert!(table.all_kept());

    let built_idx = table.open_built().unwrap();
    let packed_idx = table.open_packed().unwrap();
    assert_eq!((built_idx, packed_idx), (3, 4));
    assert_eq!(table.slot_retention(3), Some(Retention::Inspect));
    assert_eq!(table.slot_retention(4), Some(Retention::Keep));
    table.seal_built(|| IrBuf::from_vec(b"built".to_vec()));
    table.seal_packed(|| IrBuf::from_vec(b"packed".to_vec()));
    assert_eq!(table.slot_bytes(3), Some(b"built".as_slice()));
    assert_eq!(table.slot_bytes(4), Some(b"packed".as_slice()));

    table.mark_kept(built_idx);
    assert!(table.all_kept());
    table.clear_retention();
    assert_eq!(table.len(), 5);
    for i in 0..table.len() {
        assert_eq!(table.slot_retention(i), Some(Retention::Inspect));
    }

    let raw = table.take_raw_buffers();
    assert_eq!(raw.len(), 5);
    assert!(table.is_empty());

    assert_eq!(
        ViewBufferTable::checked_index(MAX_VIEW_BUF_INDEX).unwrap(),
        i32::MAX as u32
    );
    assert!(ViewBufferTable::checked_index(MAX_VIEW_BUF_INDEX + 1).is_err());
    assert_eq!(
        ViewBufferTable::checked_range(MAX_VIEW_OFFSET - 16, 16),
        Some((MAX_VIEW_OFFSET - 16) as u32)
    );
    assert_eq!(
        ViewBufferTable::checked_range(MAX_VIEW_OFFSET, 0),
        Some(i32::MAX as u32)
    );
    assert_eq!(
        ViewBufferTable::checked_range(MAX_VIEW_OFFSET - 15, 16),
        None
    );
    assert_eq!(ViewBufferTable::checked_range(MAX_VIEW_OFFSET, 1), None);
    assert_eq!(ViewBufferTable::checked_range(usize::MAX, 1), None);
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
            let mut views = Views::new(Utf8Policy::Strict);
            views.reserve_views(sel.selected()).unwrap();
            let mut scratch = BitBufferBuilder::new(0);
            let mut batch = Batch::default();
            let tile_step = stream.preferred_tile_bytes().max(32 << 10);
            let mut source = super::plain_source::StreamSource::new(&mut stream, tile_step);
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
            let mut views = Views::new(Utf8Policy::Strict);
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
        let mut views = Views::new(Utf8Policy::Strict);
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
        let col = views.finish_selected_ir(nulls).unwrap();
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
            let mut views = Views::new(Utf8Policy::Strict);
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

fn encode_rle_bools(values: &[bool]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < values.len() {
        let v = values[i];
        let start = i;
        while i < values.len() && values[i] == v {
            i += 1;
        }
        let mut header = ((i - start) << 1) as u64;
        loop {
            let byte = (header & 0x7f) as u8;
            header >>= 7;
            if header == 0 {
                out.push(byte);
                break;
            }
            out.push(byte | 0x80);
        }
        out.push(u8::from(v));
    }
    out
}

fn pack_slot_bits(bits: &[bool]) -> Vec<u8> {
    let mut out = vec![0u8; bits.len().div_ceil(8)];
    for (i, &b) in bits.iter().enumerate() {
        if b {
            out[i / 8] |= 1u8 << (i % 8);
        }
    }
    out
}

fn extract_strings(col: &par1_ir::IrColumn, valid: &[bool]) -> Vec<Option<String>> {
    match col.data() {
        IrData::Utf8(leaf) => valid
            .iter()
            .enumerate()
            .map(|(i, &ok)| ok.then(|| leaf.value(i).to_string()))
            .collect(),
        IrData::Utf8View(leaf) => {
            let buffers = leaf.buffers();
            leaf.as_slice()
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    valid[i].then(|| {
                        let len = v as u32 as usize;
                        if len <= 12 {
                            let bytes = (v >> 32).to_le_bytes();
                            std::str::from_utf8(&bytes[..len]).unwrap().to_string()
                        } else {
                            let bi = (v >> 64) as u32 as usize;
                            let off = (v >> 96) as u32 as usize;
                            let raw = buffers[bi].as_bytes();
                            std::str::from_utf8(&raw[off..off + len])
                                .unwrap()
                                .to_string()
                        }
                    })
                })
                .collect()
        }
        _ => panic!("expected Utf8 or Utf8View IrColumn"),
    }
}

fn finish_batch_strings<D: ValueDecoder>(dec: &mut D, batch: &mut Batch) -> Vec<Option<String>> {
    let (n, nulls) = batch.take_ir();
    let valid: Vec<bool> = (0..n)
        .map(|i| nulls.as_ref().is_none_or(|v| v.mask().is_valid(i)))
        .collect();
    let col = dec.finish_ir(nulls).unwrap();
    extract_strings(&col, &valid)
}

#[test]
fn decode_masked_offsets_and_lossy_codecs() {
    use crate::value::{DecodeCtl, MaskedStep, ValueMask};

    let strict_inputs: &[&[u8]] = &[
        b"skip-bad-\xff",
        b"alpha",
        b"skip-mid-\xc2",
        b"long-strict-string-012345",
        b"caf\xc3\xa9",
        b"skip-tail-\xfe",
    ];
    let lossy_inputs: &[&[u8]] = &[
        b"skip-bad-\xff",
        b"hi\xff!",
        b"skip-mid-\xc2",
        b"0123456789abcd\xfftail",
        b"valid-string",
        b"skip-tail-\xfe",
    ];
    let val_keep = [false, true, false, true, true, false];
    let mixed_slots = [false, true, false, false, true, true, false];
    let slot_cases: &[Option<&[bool]>] = &[None, Some(&mixed_slots)];

    for &slot_pattern in slot_cases {
        let slot_bytes = slot_pattern.map(pack_slot_bits);
        let vals_win = selection(&val_keep);
        let mask = ValueMask {
            vals: vals_win.as_mask_slice().unwrap(),
            slots: slot_pattern.map(|p| Slots {
                bits: slot_bytes.as_deref().unwrap(),
                len: p.len(),
                valid: p.iter().filter(|&&b| b).count(),
            }),
        };
        let build_expected = |inputs: &[&[u8]]| -> Vec<Option<String>> {
            let mut selected = inputs
                .iter()
                .zip(val_keep)
                .filter(|&(_, k)| k)
                .map(|(b, _)| String::from_utf8_lossy(b).into_owned());
            match slot_pattern {
                None => selected.map(Some).collect(),
                Some(p) => p
                    .iter()
                    .map(|&ok| ok.then(|| selected.next().unwrap()))
                    .collect(),
            }
        };

        fn run_masked<D: ValueDecoder>(
            mut dec: D,
            buf: &PageBuffer,
            id: u64,
            mask: &ValueMask<'_>,
            expected_taken: usize,
        ) -> Vec<Option<String>> {
            let page = PageCtl {
                buffer: buf,
                values_start: 0,
                id,
                rows_left: mask.vals.len(),
                buf_mode: BufMode::Auto,
            };
            let mut values = Values::Plain {
                data: buf.as_slice(),
                pos: 0,
            };
            let mut scratch_keys = Vec::new();
            let mut batch = Batch::default();
            let step = dec
                .decode_masked(
                    &mut values,
                    mask,
                    &mut DecodeCtl {
                        page: &page,
                        scratch_keys: &mut scratch_keys,
                        batch: &mut batch,
                    },
                )
                .unwrap();
            assert!(matches!(step, MaskedStep::Done(t) if t == expected_taken));
            assert!(matches!(values, Values::Plain { pos, .. } if pos == buf.len()));
            finish_batch_strings(&mut dec, &mut batch)
        }

        let mut raw = Vec::new();
        for b in strict_inputs {
            frame(&mut raw, b);
        }
        let page_buf = PageBuffer::from_vec(raw);
        let expected_strict = build_expected(strict_inputs);
        assert_eq!(
            run_masked(
                Offsets::<i32>::new(Utf8Policy::Strict),
                &page_buf,
                1,
                &mask,
                3
            ),
            expected_strict
        );
        assert_eq!(
            run_masked(
                Offsets::<i32>::new(Utf8Policy::Replace),
                &page_buf,
                4,
                &mask,
                3
            ),
            expected_strict
        );
        assert_eq!(
            run_masked(Views::new(Utf8Policy::Replace), &page_buf, 5, &mask, 3),
            expected_strict
        );

        let mut lossy_raw = Vec::new();
        for b in lossy_inputs {
            frame(&mut lossy_raw, b);
        }
        let lossy_buf = PageBuffer::from_vec(lossy_raw);
        let expected_lossy = build_expected(lossy_inputs);
        assert_eq!(
            run_masked(
                Offsets::<i32>::new(Utf8Policy::Replace),
                &lossy_buf,
                2,
                &mask,
                3,
            ),
            expected_lossy
        );
        assert_eq!(
            run_masked(Views::new(Utf8Policy::Replace), &lossy_buf, 3, &mask, 3),
            expected_lossy
        );
    }

    // Empty value selection with null surviving slots skips all encoded values.
    let mut raw = Vec::new();
    for b in strict_inputs {
        frame(&mut raw, b);
    }
    let page_buf = PageBuffer::from_vec(raw);
    let page = PageCtl {
        buffer: &page_buf,
        values_start: 0,
        id: 3,
        rows_left: strict_inputs.len(),
        buf_mode: BufMode::Auto,
    };
    let zero_word = [0u64];
    let mask = ValueMask {
        vals: crate::selection::MaskSlice::from_words(&zero_word, strict_inputs.len()),
        slots: Some(Slots {
            bits: &[0u8],
            len: 3,
            valid: 0,
        }),
    };
    let mut dec = Offsets::<i32>::new(Utf8Policy::Strict);
    let mut values = Values::Plain {
        data: page_buf.as_slice(),
        pos: 0,
    };
    let mut scratch_keys = Vec::new();
    let mut batch = Batch::default();
    let step = dec
        .decode_masked(
            &mut values,
            &mask,
            &mut DecodeCtl {
                page: &page,
                scratch_keys: &mut scratch_keys,
                batch: &mut batch,
            },
        )
        .unwrap();
    assert!(matches!(step, MaskedStep::Done(0)));
    assert!(matches!(values, Values::Plain { pos, .. } if pos == page_buf.len()));
    assert_eq!(
        finish_batch_strings(&mut dec, &mut batch),
        vec![None, None, None]
    );
}

#[test]
fn chunked_nullable_select_page_spans_chunks_and_rewinds_on_max_bytes() {
    use crate::value::{MaskedStep, SelectCtl};

    const ROWS: usize = 700;
    let mut valid = Vec::with_capacity(ROWS);
    let mut keep = Vec::with_capacity(ROWS);
    let mut strict_raw = Vec::new();
    let mut lossy_raw = Vec::new();
    let mut expected_strict = Vec::new();
    let mut expected_lossy = Vec::new();

    for i in 0..ROWS {
        let is_valid = match i {
            17..150 => true,
            290..370 => false,
            _ => i % 3 != 1,
        };
        let is_kept = match i {
            0..17 | 150..290 | 680..ROWS => false,
            _ => i % 4 == 0 || i % 7 == 2,
        };
        valid.push(is_valid);
        keep.push(is_kept);
        if is_valid {
            let strict_bytes = if is_kept {
                format!("row-{i:03}-payload").into_bytes()
            } else {
                b"unselected-\xff".to_vec()
            };
            let lossy_bytes = if is_kept && i % 8 == 0 {
                let mut b = format!("row-{i:03}-").into_bytes();
                b.push(0xff);
                b.extend_from_slice(b"-long-payload");
                b
            } else {
                strict_bytes.clone()
            };
            frame(&mut strict_raw, &strict_bytes);
            frame(&mut lossy_raw, &lossy_bytes);
            if is_kept {
                expected_strict.push(Some(String::from_utf8(strict_bytes).unwrap()));
                expected_lossy.push(Some(String::from_utf8_lossy(&lossy_bytes).into_owned()));
            }
        } else if is_kept {
            expected_strict.push(None);
            expected_lossy.push(None);
        }
    }

    let def = encode_rle_bools(&valid);
    let sel_win = selection(&keep);
    let sel = sel_win.as_mask_slice().unwrap();
    let strict_buf = PageBuffer::from_vec(strict_raw);
    let lossy_buf = PageBuffer::from_vec(lossy_raw);
    let mut scratch = BitBufferBuilder::new(0);
    let mut scratch_keys = Vec::new();

    fn select_full_plain<D: ValueDecoder>(
        mut dec: D,
        buf: &PageBuffer,
        def: &[u8],
        sel: &crate::selection::MaskSlice<'_>,
        id: u64,
        scratch: &mut BitBufferBuilder,
        scratch_keys: &mut Vec<u32>,
    ) -> Vec<Option<String>> {
        let mut levels = LevelDecoder::rle(def, 1).unwrap();
        let mut values = Values::Plain {
            data: buf.as_slice(),
            pos: 0,
        };
        let mut batch = Batch::default();
        let rows = sel.len();
        let step = dec
            .select_page(
                &mut values,
                &mut SelectCtl {
                    nullable: true,
                    levels: &mut levels,
                    page: &PageCtl {
                        buffer: buf,
                        values_start: 0,
                        id,
                        rows_left: rows,
                        buf_mode: BufMode::Auto,
                    },
                    sel,
                    scratch,
                    scratch_keys,
                    batch: &mut batch,
                },
            )
            .unwrap();
        assert!(matches!(step, MaskedStep::Done(n) if n == rows));
        assert!(matches!(values, Values::Plain { pos, .. } if pos == buf.len()));
        finish_batch_strings(&mut dec, &mut batch)
    }

    assert_eq!(
        select_full_plain(
            Offsets::<i32>::new(Utf8Policy::Strict),
            &strict_buf,
            &def,
            &sel,
            10,
            &mut scratch,
            &mut scratch_keys,
        ),
        expected_strict
    );
    assert_eq!(
        select_full_plain(
            Offsets::<i32>::new(Utf8Policy::Replace),
            &lossy_buf,
            &def,
            &sel,
            11,
            &mut scratch,
            &mut scratch_keys,
        ),
        expected_lossy
    );
    assert_eq!(
        select_full_plain(
            Views::new(Utf8Policy::Replace),
            &lossy_buf,
            &def,
            &sel,
            12,
            &mut scratch,
            &mut scratch_keys,
        ),
        expected_lossy
    );

    // Byte-capped iteration forcing early stops and exact level/value rewinds.
    let mut levels = LevelDecoder::rle(&def, 1).unwrap();
    let mut values = Values::Plain {
        data: strict_buf.as_slice(),
        pos: 0,
    };
    let mut cursor = 0usize;
    let mut batches = 0usize;
    let mut gathered = Vec::new();
    while cursor < ROWS {
        let mut dec = Offsets::<i32>::with_max_bytes(Utf8Policy::Strict, 48);
        let mut batch = Batch::default();
        let sub = sel.subslice(cursor, ROWS - cursor);
        let MaskedStep::Done(consumed) = dec
            .select_page(
                &mut values,
                &mut SelectCtl {
                    nullable: true,
                    levels: &mut levels,
                    page: &PageCtl {
                        buffer: &strict_buf,
                        values_start: 0,
                        id: 13,
                        rows_left: ROWS - cursor,
                        buf_mode: BufMode::Auto,
                    },
                    sel: &sub,
                    scratch: &mut scratch,
                    scratch_keys: &mut scratch_keys,
                    batch: &mut batch,
                },
            )
            .unwrap()
        else {
            panic!("expected MaskedStep::Done");
        };
        assert!(consumed > 0);
        gathered.extend(finish_batch_strings(&mut dec, &mut batch));
        cursor += consumed;
        batches += 1;
    }
    assert!(batches > 10);
    assert!(matches!(values, Values::Plain { pos, .. } if pos == strict_buf.len()));
    assert_eq!(gathered, expected_strict);

    // Early stop on the sole selected valid row with trailing unselected zeros,
    // including a preceding selected null slot inside a mixed-null chunk.
    for (nullable, row_valid, row_keep, expected_first) in [
        (
            false,
            [true, true, true, true],
            [false, false, true, false],
            vec![Some("seed".into())],
        ),
        (
            true,
            [true, true, true, true],
            [false, false, true, false],
            vec![Some("seed".into())],
        ),
        (
            true,
            [true, false, true, false],
            [false, true, true, false],
            vec![Some("seed".into()), None],
        ),
    ] {
        let mut seed_raw = Vec::new();
        frame(&mut seed_raw, b"seed");
        let seed_buf = PageBuffer::from_vec(seed_raw);
        let mut dec = Offsets::<i32>::with_max_bytes(Utf8Policy::Strict, 8);
        let mut batch = Batch::default();
        let mut seed_vals = Values::Plain {
            data: seed_buf.as_slice(),
            pos: 0,
        };
        let seed_page = PageCtl {
            buffer: &seed_buf,
            values_start: 0,
            id: 20,
            rows_left: 1,
            buf_mode: BufMode::Auto,
        };
        assert_eq!(dec.dense(&mut seed_vals, &seed_page, 1).unwrap(), 1);
        batch.valid(1);

        let mut page_raw = Vec::new();
        for (idx, &ok) in row_valid.iter().enumerate() {
            if ok {
                let bytes = if idx == 2 {
                    b"exceeds-limit-payload".as_slice()
                } else {
                    b"skip".as_slice()
                };
                frame(&mut page_raw, bytes);
            }
        }
        let page_buf = PageBuffer::from_vec(page_raw);
        let row_def = if nullable {
            encode_rle_bools(&row_valid)
        } else {
            Vec::new()
        };
        let mut levels = LevelDecoder::rle(&row_def, u8::from(nullable)).unwrap();
        let win = selection(&row_keep);
        let mask = win.as_mask_slice().unwrap();
        let mut vals = Values::Plain {
            data: page_buf.as_slice(),
            pos: 0,
        };
        let first_step = dec
            .select_page(
                &mut vals,
                &mut SelectCtl {
                    nullable,
                    levels: &mut levels,
                    page: &PageCtl {
                        buffer: &page_buf,
                        values_start: 0,
                        id: 21,
                        rows_left: 4,
                        buf_mode: BufMode::Auto,
                    },
                    sel: &mask,
                    scratch: &mut scratch,
                    scratch_keys: &mut scratch_keys,
                    batch: &mut batch,
                },
            )
            .unwrap();
        assert!(matches!(first_step, MaskedStep::Done(2)));
        assert_eq!(finish_batch_strings(&mut dec, &mut batch), expected_first);

        let mut next_dec = Offsets::<i32>::with_max_bytes(Utf8Policy::Strict, 8);
        let tail = mask.subslice(2, 2);
        let second_step = next_dec
            .select_page(
                &mut vals,
                &mut SelectCtl {
                    nullable,
                    levels: &mut levels,
                    page: &PageCtl {
                        buffer: &page_buf,
                        values_start: 0,
                        id: 21,
                        rows_left: 2,
                        buf_mode: BufMode::Auto,
                    },
                    sel: &tail,
                    scratch: &mut scratch,
                    scratch_keys: &mut scratch_keys,
                    batch: &mut batch,
                },
            )
            .unwrap();
        assert!(matches!(second_step, MaskedStep::Done(2)));
        assert!(matches!(vals, Values::Plain { pos, .. } if pos == page_buf.len()));
        assert_eq!(
            finish_batch_strings(&mut next_dec, &mut batch),
            vec![Some("exceeds-limit-payload".to_string())]
        );
    }
}

#[test]
fn decode_masked_replace_rolls_back_mid_batch_on_invalid_utf8() {
    use crate::value::{DecodeCtl, MaskedStep, ValueMask};

    fn run_step<'a, D: ValueDecoder>(
        dec: &mut D,
        vals: &mut Values<'a, D::Encoded<'a>, D::Other<'a>>,
        page: &PageCtl<'_>,
        keep: &[bool],
        batch: &mut Batch,
    ) -> usize {
        let sel = selection(keep);
        let mut scratch = Vec::new();
        let mask = ValueMask {
            vals: sel.as_mask_slice().unwrap(),
            slots: None,
        };
        let mut ctl = DecodeCtl {
            page,
            scratch_keys: &mut scratch,
            batch,
        };
        match dec.decode_masked(vals, &mask, &mut ctl).unwrap() {
            MaskedStep::Done(taken) => taken,
            MaskedStep::Fallback => panic!("expected MaskedStep::Done"),
        }
    }

    let mut raw = Vec::new();
    for s in [
        b"prefix-valid-entry".as_slice(),
        b"skip-0",
        b"second-valid",
        b"0123456789abcd\xfftail",
        b"skip-1",
    ] {
        frame(&mut raw, s);
    }
    let buf = PageBuffer::from_vec(raw);
    let page = PageCtl {
        buffer: &buf,
        values_start: 0,
        id: 77,
        rows_left: 5,
        buf_mode: BufMode::Pack,
    };
    let mut views = Views::new(Utf8Policy::Replace);
    assert!(views.as_views().is_none());
    let mut vals = Values::Plain {
        data: buf.as_slice(),
        pos: 0,
    };
    let mut batch = Batch::default();
    assert_eq!(
        run_step(&mut views, &mut vals, &page, &[true, false], &mut batch),
        1
    );
    assert_eq!(
        run_step(
            &mut views,
            &mut vals,
            &page,
            &[true, true, false],
            &mut batch
        ),
        2
    );
    assert_eq!(
        finish_batch_strings(&mut views, &mut batch),
        vec![
            Some("prefix-valid-entry".to_string()),
            Some("second-valid".to_string()),
            Some("0123456789abcd\u{FFFD}tail".to_string()),
        ]
    );

    // Raw payload (6B) fits remaining budget (10 - 2 = 8B), but UTF-8 repair
    // expands it to 10B; rollback must restore cursor and return Done(0).
    let mut cap_raw = Vec::new();
    for s in [b"hi".as_slice(), b"skip", b"abcd\xff\xff", b"skip"] {
        frame(&mut cap_raw, s);
    }
    let cap_buf = PageBuffer::from_vec(cap_raw);
    let cap_page = PageCtl {
        buffer: &cap_buf,
        values_start: 0,
        id: 78,
        rows_left: 4,
        buf_mode: BufMode::Auto,
    };
    let mut offsets = Offsets::<i32>::with_max_bytes(Utf8Policy::Replace, 10);
    let mut cap_vals = Values::Plain {
        data: cap_buf.as_slice(),
        pos: 0,
    };
    let mut cap_batch = Batch::default();
    assert_eq!(
        run_step(
            &mut offsets,
            &mut cap_vals,
            &cap_page,
            &[true, false],
            &mut cap_batch
        ),
        1
    );
    let Values::Plain {
        pos: after_first, ..
    } = cap_vals
    else {
        unreachable!();
    };
    assert_eq!(
        run_step(
            &mut offsets,
            &mut cap_vals,
            &cap_page,
            &[true, false],
            &mut cap_batch
        ),
        0
    );
    assert!(matches!(cap_vals, Values::Plain { pos, .. } if pos == after_first));
    assert_eq!(
        finish_batch_strings(&mut offsets, &mut cap_batch),
        vec![Some("hi".to_string())]
    );
}
