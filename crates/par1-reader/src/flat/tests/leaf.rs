use bytes::Bytes;
use par1_compress::{Compressor, Decompressor};
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, encode_data_page_v1_header, encode_data_page_v2_header,
};
use par1_format::types::{Compression, CompressionCodec, Encoding};
use par1_ir::IrData;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::IrBuf;
use par1_ir::schema::IrType;

use super::super::*;
use crate::page::{PageMetrics, Pages};
use crate::selection::{RowSelection, RowSelector, WindowSelection};
use crate::value::bytes::{MAX_BATCH_PINNED_WASTE_BYTES, Views};
use crate::value::fixed::{Fixed, Native};

#[test]
fn null_flat_leaf_counts_only_whole_page_skips() {
    use bytes::Bytes;
    use par1_format::page_header::{DataPageV1Header, encode_data_page_v1_header};

    let mut chunk_bytes = Vec::new();
    for _ in 0..3 {
        encode_data_page_v1_header(
            &mut chunk_bytes,
            &DataPageV1Header {
                uncompressed_size: 4,
                compressed_size: 4,
                crc: None,
                num_values: 10,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        chunk_bytes.extend_from_slice(&[0u8; 4]);
    }
    let make = || {
        let pages = Pages::new(
            Bytes::from(chunk_bytes.clone()),
            4,
            30,
            None,
            1 << 20,
            false,
        );
        NullFlatLeaf::new(pages, 30)
    };

    // Full read: never increments `pages_skipped`.
    let mut full = make();
    assert_eq!(full.read(30).unwrap().len(), 30);
    assert_eq!(full.take_page_metrics(), PageMetrics::default());

    // Partial skip of first page (< 10 rows) then read: still 0 skipped pages.
    let mut partial = make();
    assert_eq!(partial.skip(5).unwrap(), 5);
    assert_eq!(partial.read(25).unwrap().len(), 25);
    assert_eq!(partial.take_page_metrics(), PageMetrics::default());

    // Skip 23 rows: skips pages 0 and 1 whole (2 skipped), partially skips page 2.
    let mut whole = make();
    assert_eq!(whole.skip(23).unwrap(), 23);
    let m = whole.take_page_metrics();
    assert_eq!((m.pages_decompressed, m.pages_skipped), (0, 2));
    assert_eq!(whole.read(7).unwrap().len(), 7);
    assert_eq!(whole.take_page_metrics(), PageMetrics::default());
}

#[test]
fn zero_copy_plain_views_multi_batch_and_nullable() {
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{
        DataPageV1Header, DataPageV2Header, encode_data_page_v1_header, encode_data_page_v2_header,
    };
    use par1_format::types::{Compression, CompressionCodec};

    use crate::value::bytes::Views;

    let rows = 6000usize;
    let mut strings: Vec<String> = Vec::with_capacity(rows);
    let mut raw = Vec::new();
    for r in 0..rows {
        let s = if r == 500 {
            // Single > 70 KiB string straddling 64 KiB tile boundary.
            "tiled-zero-copy-segment-".repeat(3000)
        } else {
            format!("https://example.org/watch/{r:06}?ref=stream_zero_copy")
        };
        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        raw.extend_from_slice(s.as_bytes());
        strings.push(s);
    }
    assert!(raw.len() > 256 << 10);

    let extract_views = |col: &IrColumn| -> Vec<Option<String>> {
        let (views, buffers) = match col.data() {
            IrData::BinaryView(leaf) => (leaf.as_slice(), leaf.buffers()),
            IrData::Utf8View(leaf) => (leaf.as_slice(), leaf.buffers()),
            _ => panic!("expected View column"),
        };
        let nulls = col.mask();
        (0..col.len())
            .map(|i| {
                if nulls.is_some_and(|n| !n.is_valid(i)) {
                    return None;
                }
                let v = views[i];
                let len = v as u32 as usize;
                let s = if len <= 12 {
                    let inline = (v >> 32).to_le_bytes();
                    String::from_utf8(inline[..len].to_vec()).unwrap()
                } else {
                    let bi = (v >> 64) as u32 as usize;
                    let off = (v >> 96) as u32 as usize;
                    let raw = buffers[bi].as_bytes();
                    std::str::from_utf8(&raw[off..off + len])
                        .unwrap()
                        .to_string()
                };
                Some(s)
            })
            .collect()
    };

    for (codec, codec_id) in [
        (Compression::SNAPPY, CompressionCodec::SNAPPY),
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
        (
            Compression::ZSTD(Default::default()),
            CompressionCodec::ZSTD,
        ),
    ] {
        // 1. Non-nullable Data Page v1 split across two batches (4096 + 1904)
        //    must share one zero-copy sealed PageBuffer.
        let mut compressed = Vec::new();
        Compressor::try_new(codec)
            .unwrap()
            .unwrap()
            .compress(&raw, &mut compressed)
            .unwrap();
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

        let pages = Pages::new(
            Bytes::from(chunk),
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(true));
        let b0 = leaf.read_rows(4096).unwrap();
        let b1 = leaf.read_rows(rows - 4096).unwrap();
        assert!(leaf.page.as_ref().is_none_or(PageDecoder::is_exhausted));
        let IrData::Utf8View(leaf0) = b0.data() else {
            panic!("expected View");
        };
        let IrData::Utf8View(leaf1) = b1.data() else {
            panic!("expected View");
        };
        let bufs0 = leaf0.buffers();
        let bufs1 = leaf1.buffers();
        assert_eq!(bufs0.len(), 1);
        assert_eq!(bufs1.len(), 1);
        // Both batches share the exact same 64B-aligned pooled PageBuffer zero-copy.
        assert_eq!(bufs0[0].as_bytes().as_ptr() as usize % 64, 0);
        assert_eq!(
            bufs0[0].as_bytes().as_ptr(),
            bufs1[0].as_bytes().as_ptr(),
            "{codec:?}: batches must share one zero-copy PageBuffer"
        );
        assert_eq!(bufs0[0].len(), raw.len());
        assert_eq!(bufs1[0].len(), raw.len());

        let mut got = extract_views(&b0);
        got.extend(extract_views(&b1));
        let expected: Vec<Option<String>> = strings.iter().cloned().map(Some).collect();
        assert_eq!(got, expected, "{codec:?} v1 non-nullable");

        // 2. Nullable Data Page v2 (mixed nulls + valid runs) across 2 batches.
        let mut def_rle = Vec::new();
        let write_rle = |dst: &mut Vec<u8>, count: usize, val: u8| {
            let mut header = (count as u64) << 1;
            while header >= 0x80 {
                dst.push(header as u8 | 0x80);
                header >>= 7;
            }
            dst.push(header as u8);
            dst.push(val);
        };
        write_rle(&mut def_rle, 1000, 1);
        write_rle(&mut def_rle, 500, 0);
        write_rle(&mut def_rle, rows - 1500, 1);

        let valid_count = rows - 500;
        let mut v2_raw = Vec::new();
        for s in &strings[..valid_count] {
            v2_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            v2_raw.extend_from_slice(s.as_bytes());
        }
        let mut v2_comp = Vec::new();
        Compressor::try_new(codec)
            .unwrap()
            .unwrap()
            .compress(&v2_raw, &mut v2_comp)
            .unwrap();
        let mut v2_chunk = Vec::new();
        encode_data_page_v2_header(
            &mut v2_chunk,
            &DataPageV2Header {
                uncompressed_size: def_rle.len() + v2_raw.len(),
                compressed_size: def_rle.len() + v2_comp.len(),
                crc: None,
                num_values: rows as u32,
                num_nulls: 500,
                num_rows: rows as u32,
                encoding: Encoding::PLAIN,
                def_levels_byte_len: def_rle.len() as u32,
                rep_levels_byte_len: 0,
                is_compressed: true,
                statistics: None,
            },
        )
        .unwrap();
        v2_chunk.extend_from_slice(&def_rle);
        v2_chunk.extend_from_slice(&v2_comp);

        let pages = Pages::new(
            Bytes::from(v2_chunk),
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, rows as u64, 1, Views::new(true));
        let b0 = leaf.read_rows(4096).unwrap();
        let b1 = leaf.read_rows(rows - 4096).unwrap();
        let mut got = extract_views(&b0);
        got.extend(extract_views(&b1));
        let mut expected = Vec::with_capacity(rows);
        expected.extend(strings[..1000].iter().cloned().map(Some));
        expected.extend(std::iter::repeat_n(None, 500));
        expected.extend(strings[1000..valid_count].iter().cloned().map(Some));
        assert_eq!(got, expected, "{codec:?} v2 nullable");
    }
}

fn make_v1_chunk(
    raw_values: &[u8],
    num_values: u32,
    codec: Compression,
    corrupt_tail: bool,
) -> Bytes {
    let mut compressed = Vec::new();
    Compressor::try_new(codec)
        .unwrap()
        .unwrap()
        .compress(raw_values, &mut compressed)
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
            uncompressed_size: raw_values.len(),
            compressed_size: compressed.len(),
            crc: None,
            num_values,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        },
    )
    .unwrap();
    chunk.extend_from_slice(&compressed);
    Bytes::from(chunk)
}

fn make_v2_nullable_chunk(
    def_rle: &[u8],
    raw_values: &[u8],
    num_values: u32,
    num_nulls: u32,
    codec: Compression,
    corrupt_tail: bool,
) -> Bytes {
    let mut compressed = Vec::new();
    Compressor::try_new(codec)
        .unwrap()
        .unwrap()
        .compress(raw_values, &mut compressed)
        .unwrap();
    if corrupt_tail {
        assert!(compressed.len() > 64);
        let at = compressed.len() - 48;
        for b in &mut compressed[at..at + 16] {
            *b ^= 0xFF;
        }
    }
    let mut chunk = Vec::new();
    encode_data_page_v2_header(
        &mut chunk,
        &DataPageV2Header {
            uncompressed_size: def_rle.len() + raw_values.len(),
            compressed_size: def_rle.len() + compressed.len(),
            crc: None,
            num_values,
            num_nulls,
            num_rows: num_values,
            encoding: Encoding::PLAIN,
            def_levels_byte_len: def_rle.len() as u32,
            rep_levels_byte_len: 0,
            is_compressed: true,
            statistics: None,
        },
    )
    .unwrap();
    chunk.extend_from_slice(def_rle);
    chunk.extend_from_slice(&compressed);
    Bytes::from(chunk)
}

/// Prefix-bounded streaming decode on `PLAIN` `INT64` and `DirectPack`
/// `PLAIN` `Utf8View` (v1 non-nullable + v2 nullable, including a `> 40 KiB`
/// string straddling tiles) matches exact row values and physically skips
/// corrupt compressed tails past `last_selected_row`.
#[test]
fn prefix_bounded_select_fixed_and_views_skips_dead_tail_across_codecs() {
    let rows = 16_000usize;
    let ints: Vec<i64> = (0..rows as i64)
        .map(|i| i.wrapping_mul(1_000_003) ^ 0x55AA_33CC)
        .collect();
    let ints_raw: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).collect();

    // Build PLAIN BYTE_ARRAY strings including one 44 KiB string straddling
    // 32 KiB tile boundaries at row 300.
    let mut strings: Vec<String> = Vec::with_capacity(rows);
    let mut bytes_raw = Vec::new();
    for r in 0..rows {
        let s = if r == 300 {
            "long-tile-straddling-url-segment/".repeat(1400)
        } else {
            format!("https://clickbench.example/hits/row-{r:06}?q=stream")
        };
        bytes_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        bytes_raw.extend_from_slice(s.as_bytes());
        strings.push(s);
    }

    // Two selections: scattered in first 10% and clustered 80-row run at start.
    let scattered_indices = [0usize, 17, 63, 64, 300, 999, 1500];
    let mut scattered_bools = vec![false; rows];
    for &idx in &scattered_indices {
        scattered_bools[idx] = true;
    }
    let mut sb = BitBufferBuilder::new(rows);
    sb.append_slice(&scattered_bools);
    let scattered_sel = WindowSelection::from_mask(sb.finish_bitmap().mask());

    let clustered_sel = WindowSelection::from_mask(
        RowSelection::from_selectors(vec![
            RowSelector {
                count: 100,
                skip: true,
            },
            RowSelector {
                count: 250,
                skip: false,
            },
            RowSelector {
                count: rows - 350,
                skip: true,
            },
        ])
        .to_mask()
        .mask(),
    );

    for (codec, codec_id) in [
        (Compression::SNAPPY, CompressionCodec::SNAPPY),
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
        (
            Compression::ZSTD(Default::default()),
            CompressionCodec::ZSTD,
        ),
    ] {
        // Corrupt compressed tail on `DirectPack` views proves dead tail is never
        // decompressed; fixed-width INT64 selective decode uses full-page pool.
        let int_chunk = make_v1_chunk(&ints_raw, rows as u32, codec, false);
        let str_chunk = make_v1_chunk(&bytes_raw, rows as u32, codec, true);

        for (sel, expected_rows) in [
            (&scattered_sel, scattered_indices.to_vec()),
            (&clustered_sel, (100..350).collect::<Vec<_>>()),
        ] {
            let pages = Pages::new(
                int_chunk.clone(),
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(
                pages,
                rows as u64,
                0,
                Fixed::new(Native::<i64>::new(), IrType::Int64, IrBuf::into_raw),
            );
            let (col, consumed) = leaf.read_selected_rows(sel, &IrType::Int64, true).unwrap();
            assert_eq!(consumed, rows);
            let IrData::Int64(buf) = col.data() else {
                panic!("expected Int64");
            };
            let vals = &buf.as_slice()[col.offset()..col.offset() + col.len()];
            let expected_ints: Vec<i64> = expected_rows.iter().map(|&r| ints[r]).collect();
            assert_eq!(vals, expected_ints.as_slice(), "{codec:?}");

            let pages = Pages::new(
                str_chunk.clone(),
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(true));
            let (col, consumed) = leaf
                .read_selected_rows(sel, &IrType::Utf8View, true)
                .unwrap();
            assert_eq!(consumed, rows);
            let (view_slice, buffers) = match col.data() {
                IrData::BinaryView(leaf) => (leaf.as_slice(), leaf.buffers()),
                IrData::Utf8View(leaf) => (leaf.as_slice(), leaf.buffers()),
                _ => panic!("expected View"),
            };
            assert_eq!(view_slice.len(), expected_rows.len());
            // DirectPack must never pin the full >800 KiB page buffer.
            let pinned_bytes: usize = buffers.iter().map(|b| b.len()).sum();
            assert!(
                pinned_bytes < bytes_raw.len() / 2,
                "{codec:?} pinned too much: {pinned_bytes}"
            );
            for (i, &r) in expected_rows.iter().enumerate() {
                let v = view_slice[i];
                let len = v as u32 as usize;
                let got = if len <= 12 {
                    let inline = (v >> 32).to_le_bytes();
                    String::from_utf8(inline[..len].to_vec()).unwrap()
                } else {
                    let bi = (v >> 64) as u32 as usize;
                    let off = (v >> 96) as u32 as usize;
                    let raw = buffers[bi].as_bytes();
                    std::str::from_utf8(&raw[off..off + len])
                        .unwrap()
                        .to_string()
                };
                assert_eq!(got, strings[r], "{codec:?} row {r}");
            }
        }

        // Data Page v2 nullable with alternating valid/null prefix.
        let mut def_rle = Vec::new();
        // RLE run of 500 nulls (0), then RLE run of (rows - 500) valids (1).
        let write_rle = |dst: &mut Vec<u8>, count: usize, val: u8| {
            let mut header = (count as u64) << 1;
            while header >= 0x80 {
                dst.push(header as u8 | 0x80);
                header >>= 7;
            }
            dst.push(header as u8);
            dst.push(val);
        };
        write_rle(&mut def_rle, 500, 0);
        write_rle(&mut def_rle, rows - 500, 1);

        let valid_rows = rows - 500;
        let v2_int_raw: Vec<u8> = ints[..valid_rows]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let v2_chunk =
            make_v2_nullable_chunk(&def_rle, &v2_int_raw, rows as u32, 500, codec, false);
        let pages = Pages::new(
            v2_chunk,
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(
            pages,
            rows as u64,
            1,
            Fixed::new(Native::<i64>::new(), IrType::Int64, IrBuf::into_raw),
        );
        let (col, consumed) = leaf
            .read_selected_rows(&scattered_sel, &IrType::Int64, true)
            .unwrap();
        assert_eq!(consumed, rows);
        assert_eq!(col.len(), scattered_indices.len());
        let nulls = col.mask().expect("first 500 rows are null");
        assert_eq!(nulls.null_count(), 5); // 0, 17, 63, 64, 300 are < 500
        let IrData::Int64(buf) = col.data() else {
            panic!("expected Int64");
        };
        let vals = &buf.as_slice()[col.offset()..col.offset() + col.len()];
        assert_eq!(vals[5], ints[999 - 500]);
        assert_eq!(vals[6], ints[1500 - 500]);
    }
}

#[cfg(target_endian = "little")]
#[test]
fn materialized_fixed_width_zero_copy_multi_batch_nullable_and_skip() {
    use arrow_array::cast::AsArray;
    use arrow_schema::DataType as ArrowType;
    use par1_arrow::convert::column_to_arrow;

    let rows = 16_384usize;
    let ints: Vec<i64> = (0..rows as i64)
        .map(|i| i.wrapping_mul(97) ^ 0x55AA)
        .collect();
    let raw: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).collect();

    for (codec, codec_id) in [
        (Compression::SNAPPY, CompressionCodec::SNAPPY),
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
        (
            Compression::ZSTD(Default::default()),
            CompressionCodec::ZSTD,
        ),
    ] {
        // 1. Non-nullable multi-batch scan emits contiguous 64B-aligned
        //    `Storage::Shared` zero-copy slices backed by one pooled PageBuffer.
        let chunk = make_v1_chunk(&raw, rows as u32, codec, false);
        let pages = Pages::new(
            chunk.clone(),
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(
            pages,
            rows as u64,
            0,
            Fixed::new(Native::<i64>::new(), IrType::Int64, IrBuf::into_raw),
        );
        let b0 = leaf.read_rows(4096).unwrap();
        let b1 = leaf.read_rows(4096).unwrap();
        assert_eq!(leaf.skip_rows(4096).unwrap(), 4096);
        let b2 = leaf.read_rows(4096).unwrap();
        assert!(leaf.page.as_ref().is_none_or(PageDecoder::is_exhausted));

        let s0_ptr = {
            let Some((r0, w0, _)) = b0.data().as_fixed_raw() else {
                panic!("{codec:?}: batch 0 expected Int64");
            };
            let Some((r1, w1, _)) = b1.data().as_fixed_raw() else {
                panic!("{codec:?}: batch 1 expected Int64");
            };
            let Some((r2, w2, _)) = b2.data().as_fixed_raw() else {
                panic!("{codec:?}: batch 2 expected Int64");
            };
            let s0 =
                &r0.as_bytes()[b0.offset() * w0 as usize..(b0.offset() + b0.len()) * w0 as usize];
            let s1 =
                &r1.as_bytes()[b1.offset() * w1 as usize..(b1.offset() + b1.len()) * w1 as usize];
            let s2 =
                &r2.as_bytes()[b2.offset() * w2 as usize..(b2.offset() + b2.len()) * w2 as usize];
            assert_eq!(s0.as_ptr() as usize % 64, 0);
            // SAFETY: `s0`, `s1`, `s2` are sub-slices of the same contiguous PageBuffer.
            assert_eq!(unsafe { s0.as_ptr().add(s0.len()) }, s1.as_ptr());
            // SAFETY: `s2` starts 4096 * 8 skipped bytes after `s1`.
            assert_eq!(unsafe { s1.as_ptr().add(s1.len() + 4096 * 8) }, s2.as_ptr());
            s0.as_ptr()
        };
        let a0 = column_to_arrow(b0, &ArrowType::Int64).unwrap();
        assert_eq!(
            a0.as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .inner()
                .as_ptr(),
            s0_ptr
        );
        assert_eq!(
            a0.as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .as_ref(),
            &ints[..4096]
        );
        let a1 = column_to_arrow(b1, &ArrowType::Int64).unwrap();
        assert_eq!(
            a1.as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .as_ref(),
            &ints[4096..8192]
        );
        let a2 = column_to_arrow(b2, &ArrowType::Int64).unwrap();
        assert_eq!(
            a2.as_primitive::<arrow_array::types::Int64Type>()
                .values()
                .as_ref(),
            &ints[12288..16384]
        );

        // 2. Nullable Data Page v2 with all-valid first batch and mixed-null second batch.
        let mut def_rle = Vec::new();
        let write_rle = |dst: &mut Vec<u8>, count: usize, val: u8| {
            let mut header = (count as u64) << 1;
            while header >= 0x80 {
                dst.push(header as u8 | 0x80);
                header >>= 7;
            }
            dst.push(header as u8);
            dst.push(val);
        };
        write_rle(&mut def_rle, 8192, 1);
        write_rle(&mut def_rle, 1024, 0);
        write_rle(&mut def_rle, rows - 9216, 1);
        let valid_count = rows - 1024;
        let v2_raw: Vec<u8> = ints[..valid_count]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let v2_chunk = make_v2_nullable_chunk(&def_rle, &v2_raw, rows as u32, 1024, codec, false);
        let pages = Pages::new(
            v2_chunk,
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(
            pages,
            rows as u64,
            1,
            Fixed::new(Native::<i64>::new(), IrType::Int64, IrBuf::into_raw),
        );
        let c0 = leaf.read_rows(8192).unwrap();
        let c1 = leaf.read_rows(rows - 8192).unwrap();
        assert!(c0.validity().is_none());
        let IrData::Int64(b0) = c0.data() else {
            panic!("expected Int64");
        };
        let v0 = &b0.as_slice()[c0.offset()..c0.offset() + c0.len()];
        assert_eq!(v0, &ints[..8192]);
        assert_eq!(c1.null_count(), 1024);
        let IrData::Int64(b1) = c1.data() else {
            panic!("expected Int64");
        };
        let s1 = &b1.as_slice()[c1.offset()..c1.offset() + c1.len()];
        assert!(s1[..1024].iter().all(|&x| x == 0));
        assert_eq!(&s1[1024..], &ints[8192..valid_count]);
    }
}

#[test]
fn buf_mode_two_tier_density_and_pinned_waste_budget() {
    let page_bytes = 1 << 20; // 1 MiB page
    let total_rows = 10_000usize;
    let empty_budget = ViewRetentionBudget::default();

    // Below 16.7% -> Pack.
    assert_eq!(
        decide_buf_mode(
            true,
            500,
            total_rows,
            total_rows,
            false,
            page_bytes,
            empty_budget
        ),
        BufMode::Pack
    );
    assert_eq!(
        decide_buf_mode(
            true,
            1666,
            total_rows,
            total_rows,
            false,
            page_bytes,
            empty_budget
        ),
        BufMode::Pack
    );

    // >= 16.7% (Tier 2: 16.7% .. 49.9%) -> Pin while within 4 MiB cumulative waste cap.
    assert_eq!(
        decide_buf_mode(
            true,
            1667,
            total_rows,
            total_rows,
            false,
            page_bytes,
            empty_budget
        ),
        BufMode::Pin
    );
    assert_eq!(
        decide_buf_mode(
            true,
            2500,
            total_rows,
            total_rows,
            false,
            page_bytes,
            empty_budget
        ),
        BufMode::Pin
    );

    // Accumulate 25% selectivity across 1 MiB pages (256 KiB live, 768 KiB waste each):
    // 5 pages = 3.75 MiB waste (<= 4 MiB -> Pin); 6th page = 4.5 MiB (> 4 MiB -> Pack).
    let mut budget = ViewRetentionBudget::default();
    for page_idx in 0..5usize {
        assert_eq!(
            decide_buf_mode(
                true, 2500, total_rows, total_rows, false, page_bytes, budget
            ),
            BufMode::Pin,
            "page {page_idx} should stay within 4 MiB waste budget"
        );
        let (live, waste) = estimate_pinned_bytes(page_bytes, 2500, total_rows, false);
        budget.pinned_live_bytes += live;
        budget.pinned_waste_bytes += waste;
    }
    assert!(budget.pinned_waste_bytes <= MAX_BATCH_PINNED_WASTE_BYTES);
    assert_eq!(
        decide_buf_mode(
            true, 2500, total_rows, total_rows, false, page_bytes, budget
        ),
        BufMode::Pack,
        "6th 25% 1 MiB page exceeds 4 MiB cumulative waste cap and must fall back to Pack"
    );

    // Dense Tier 1 (>= 50%) stays Pin even when Tier 2 waste budget is full.
    assert_eq!(
        decide_buf_mode(
            true, 6000, total_rows, total_rows, false, page_bytes, budget
        ),
        BufMode::Pin
    );
}

#[test]
fn multi_batch_selective_views_direct_pack_streams_and_defers_skip() {
    let rows = 16_000usize;
    let mut strings = Vec::with_capacity(rows);
    let mut raw = Vec::new();
    for r in 0..rows {
        let s = if r % 19 == 0 {
            format!("short{r:04}")
        } else {
            format!("https://example.org/multi-batch-selective/{r:06}?ref=tiled_slab_test")
        };
        raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
        raw.extend_from_slice(s.as_bytes());
        strings.push(s);
    }
    assert!(raw.len() > 800 << 10);

    let extract_views = |col: &par1_ir::IrColumn| -> (Vec<String>, usize) {
        let (views, buffers) = match col.data() {
            IrData::BinaryView(leaf) => (leaf.as_slice(), leaf.buffers()),
            IrData::Utf8View(leaf) => (leaf.as_slice(), leaf.buffers()),
            _ => panic!("expected View"),
        };
        let pinned: usize = buffers.iter().map(|b| b.len()).sum();
        let vals = views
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
            .collect();
        (vals, pinned)
    };

    fn make_window_sel(len: usize, pred: impl Fn(usize) -> bool) -> WindowSelection {
        let mut bits = BitBufferBuilder::new(len);
        for i in 0..len {
            bits.append(pred(i));
        }
        WindowSelection::from_mask(bits.finish_bitmap().mask())
    }

    for (codec, codec_id) in [
        (Compression::SNAPPY, CompressionCodec::SNAPPY),
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
    ] {
        // Corrupt the compressed tail; DirectPack subtests below must stay in
        // `PageStage::Decompressing` across windows and retire without ever
        // decompressing the corrupt tail.
        let chunk = make_v1_chunk(&raw, rows as u32, codec, true);

        // A. DirectPack across Window 0 and Window 1, then empty Window 2
        //    retiring without decompressing the corrupt tail.
        {
            let pages = Pages::new(
                chunk.clone(),
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(true));
            let w0_sel = make_window_sel(4000, |i| (50..1200).contains(&i) && i % 23 == 0);
            let exp0: Vec<String> = (50..1200)
                .filter(|&i| i % 23 == 0)
                .map(|i| strings[i].clone())
                .collect();
            let (c0, n0) = leaf
                .read_selected_rows(&w0_sel, &IrType::Utf8View, true)
                .unwrap();
            assert_eq!(n0, 4000);
            assert!(
                leaf.page
                    .as_ref()
                    .is_some_and(PageDecoder::is_decompressing)
            );
            let (got0, pinned0) = extract_views(&c0);
            assert_eq!(got0, exp0, "{codec:?} B/w0");
            assert!(pinned0 < raw.len() / 20);

            let w1_sel = make_window_sel(4000, |i| (100..1200).contains(&i) && i % 29 == 0);
            let exp1: Vec<String> = (100..1200)
                .filter(|&i| i % 29 == 0)
                .map(|i| strings[4000 + i].clone())
                .collect();
            let (c1, n1) = leaf
                .read_selected_rows(&w1_sel, &IrType::Utf8View, true)
                .unwrap();
            assert_eq!(n1, 4000);
            assert!(
                leaf.page
                    .as_ref()
                    .is_some_and(PageDecoder::is_decompressing)
            );
            let (got1, pinned1) = extract_views(&c1);
            assert_eq!(got1, exp1, "{codec:?} B/w1");
            assert!(pinned1 < raw.len() / 20);

            let empty_8k = make_window_sel(8000, |_| false);
            let (c2, n2) = leaf
                .read_selected_rows(&empty_8k, &IrType::Utf8View, true)
                .unwrap();
            assert_eq!((c2.len(), n2), (0, 8000));
            assert!(leaf.page.is_none());
        }

        // C. Empty Window 0 opens `PageStage::Parsed`, Window 1 promotes
        //    `Parsed -> Decompressing`, and empty Window 2 retires corrupt tail.
        {
            let pages = Pages::new(
                chunk,
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(true));
            let empty_4k = make_window_sel(4000, |_| false);
            let (c0, n0) = leaf
                .read_selected_rows(&empty_4k, &IrType::Utf8View, true)
                .unwrap();
            assert_eq!((c0.len(), n0), (0, 4000));
            assert!(leaf.page.as_ref().is_some_and(|p| !p.is_materialized()));

            let w1_sel = make_window_sel(4000, |i| (50..500).contains(&i) && i % 17 == 0);
            let exp1: Vec<String> = (50..500)
                .filter(|&i| i % 17 == 0)
                .map(|i| strings[4000 + i].clone())
                .collect();
            let (c1, n1) = leaf
                .read_selected_rows(&w1_sel, &IrType::Utf8View, true)
                .unwrap();
            assert_eq!(n1, 4000);
            assert!(
                leaf.page
                    .as_ref()
                    .is_some_and(PageDecoder::is_decompressing),
                "{codec:?}: Window 1 must promote Parsed -> Decompressing"
            );
            let (got1, _) = extract_views(&c1);
            assert_eq!(got1, exp1, "{codec:?} C/w1");

            let empty_8k = make_window_sel(8000, |_| false);
            let (c2, n2) = leaf
                .read_selected_rows(&empty_8k, &IrType::Utf8View, true)
                .unwrap();
            assert_eq!((c2.len(), n2), (0, 8000));
            assert!(leaf.page.is_none());
        }
    }

    // D. Strict UTF-8 validation: invalid bytes in unselected rows are ignored,
    //    while invalid bytes in a selected row of Window 1 return Err.
    let mut bad_raw = Vec::new();
    for (r, s) in strings.iter().enumerate() {
        if r == 100 || r == 4200 || r == 12_000 {
            let bad = b"https://bad.example/\xff\xfe/invalid-utf8-payload";
            bad_raw.extend_from_slice(&(bad.len() as u32).to_le_bytes());
            bad_raw.extend_from_slice(bad);
        } else {
            let s = s.as_bytes();
            bad_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
            bad_raw.extend_from_slice(s);
        }
    }
    let bad_chunk = make_v1_chunk(&bad_raw, rows as u32, Compression::SNAPPY, false);
    // Selecting around row 100 and row 4200 without selecting them must succeed.
    {
        let pages = Pages::new(
            bad_chunk.clone(),
            0,
            rows as u64,
            Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(true));
        let w0 = make_window_sel(4000, |i| i == 99 || i == 101);
        let (c0, _) = leaf
            .read_selected_rows(&w0, &IrType::Utf8View, true)
            .unwrap();
        assert_eq!(
            extract_views(&c0).0,
            vec![strings[99].clone(), strings[101].clone()]
        );
        let w1 = make_window_sel(4000, |i| i == 199 || i == 201);
        let (c1, _) = leaf
            .read_selected_rows(&w1, &IrType::Utf8View, true)
            .unwrap();
        assert_eq!(
            extract_views(&c1).0,
            vec![strings[4199].clone(), strings[4201].clone()]
        );
    }
    // Selecting row 4200 in Window 1 must fail with strict UTF-8 error.
    {
        let pages = Pages::new(
            bad_chunk,
            0,
            rows as u64,
            Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(true));
        let w0 = make_window_sel(4000, |i| i == 99);
        leaf.read_selected_rows(&w0, &IrType::Utf8View, true)
            .unwrap();
        let w1 = make_window_sel(4000, |i| i == 200);
        assert!(
            leaf.read_selected_rows(&w1, &IrType::Utf8View, true)
                .is_err()
        );
    }

    // E. ZSTD multi-batch selective streaming retires cleanly and verifies the
    //    frame when reaching end-of-page.
    let zstd_chunk = make_v1_chunk(
        &raw,
        rows as u32,
        Compression::ZSTD(Default::default()),
        false,
    );
    let pages = Pages::new(
        zstd_chunk,
        0,
        rows as u64,
        Decompressor::try_new(CompressionCodec::ZSTD).unwrap(),
        4 << 20,
        false,
    );
    let mut leaf = FlatLeaf::new(pages, rows as u64, 0, Views::new(true));
    let w0 = make_window_sel(4000, |i| i == 10 || i == 3990);
    let (c0, _) = leaf
        .read_selected_rows(&w0, &IrType::Utf8View, true)
        .unwrap();
    assert_eq!(
        extract_views(&c0).0,
        vec![strings[10].clone(), strings[3990].clone()]
    );
    let empty_12k = make_window_sel(12_000, |_| false);
    let (c1, n1) = leaf
        .read_selected_rows(&empty_12k, &IrType::Utf8View, true)
        .unwrap();
    assert_eq!((c1.len(), n1), (0, 12_000));
    assert!(leaf.page.is_none());
}

#[cfg(target_endian = "little")]
#[test]
fn multi_batch_selective_fixed_materialized_and_deferred_parsed() {
    let rows = 16_384usize;
    let ints: Vec<i64> = (0..rows as i64)
        .map(|i| i.wrapping_mul(131) ^ 0x1357_9BDF)
        .collect();
    let raw: Vec<u8> = ints.iter().flat_map(|v| v.to_le_bytes()).collect();

    fn make_window_sel(len: usize, pred: impl Fn(usize) -> bool) -> WindowSelection {
        let mut bits = BitBufferBuilder::new(len);
        for i in 0..len {
            bits.append(pred(i));
        }
        WindowSelection::from_mask(bits.finish_bitmap().mask())
    }

    for (codec, codec_id) in [
        (Compression::SNAPPY, CompressionCodec::SNAPPY),
        (Compression::LZ4_RAW, CompressionCodec::LZ4_RAW),
        (
            Compression::ZSTD(Default::default()),
            CompressionCodec::ZSTD,
        ),
    ] {
        // A. Non-nullable multi-window selective: empty Window 0 stays Parsed,
        //    All-selected Window 1 materializes zero-copy, sparse Windows 2 & 3 finish.
        let chunk = make_v1_chunk(&raw, rows as u32, codec, false);
        let pages = Pages::new(
            chunk,
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(
            pages,
            rows as u64,
            0,
            Fixed::new(Native::<i64>::new(), IrType::Int64, IrBuf::into_raw),
        );
        let empty_4k = make_window_sel(4096, |_| false);
        let (c0, n0) = leaf
            .read_selected_rows(&empty_4k, &IrType::Int64, true)
            .unwrap();
        assert_eq!((c0.len(), n0), (0, 4096));
        assert!(leaf.page.as_ref().is_some_and(|p| !p.is_materialized()));

        let all_4k = make_window_sel(4096, |_| true);
        let (c1, n1) = leaf
            .read_selected_rows(&all_4k, &IrType::Int64, true)
            .unwrap();
        assert_eq!(n1, 4096);
        let IrData::Int64(b1) = c1.data() else {
            panic!("expected Int64");
        };
        let v1 = &b1.as_slice()[c1.offset()..c1.offset() + c1.len()];
        assert_eq!(v1, &ints[4096..8192]);

        let w2 = make_window_sel(4096, |i| i == 8 || i == 808);
        let (c2, n2) = leaf.read_selected_rows(&w2, &IrType::Int64, true).unwrap();
        assert_eq!(n2, 4096);
        let IrData::Int64(b2) = c2.data() else {
            panic!("expected Int64");
        };
        let v2 = &b2.as_slice()[c2.offset()..c2.offset() + c2.len()];
        assert_eq!(v2, &[ints[8200], ints[9000]]);

        let w3 = make_window_sel(4096, |i| i == 712 || i == 4095);
        let (c3, n3) = leaf.read_selected_rows(&w3, &IrType::Int64, true).unwrap();
        assert_eq!(n3, 4096);
        assert!(leaf.page.is_none());
        let IrData::Int64(b3) = c3.data() else {
            panic!("expected Int64");
        };
        let v3 = &b3.as_slice()[c3.offset()..c3.offset() + c3.len()];
        assert_eq!(v3, &[ints[13_000], ints[16_383]]);

        // B. Nullable Data Page v2 across all-null, valid, and empty tail windows.
        let mut def_rle = Vec::new();
        let write_rle = |dst: &mut Vec<u8>, count: usize, val: u8| {
            let mut header = (count as u64) << 1;
            while header >= 0x80 {
                dst.push(header as u8 | 0x80);
                header >>= 7;
            }
            dst.push(header as u8);
            dst.push(val);
        };
        write_rle(&mut def_rle, 4096, 0);
        write_rle(&mut def_rle, rows - 4096, 1);
        let valid_count = rows - 4096;
        let v2_raw: Vec<u8> = ints[..valid_count]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let v2_chunk = make_v2_nullable_chunk(&def_rle, &v2_raw, rows as u32, 4096, codec, false);
        let pages = Pages::new(
            v2_chunk,
            0,
            rows as u64,
            Decompressor::try_new(codec_id).unwrap(),
            4 << 20,
            false,
        );
        let mut leaf = FlatLeaf::new(
            pages,
            rows as u64,
            1,
            Fixed::new(Native::<i64>::new(), IrType::Int64, IrBuf::into_raw),
        );
        let w0 = make_window_sel(4096, |i| i == 10 || i == 2000);
        let (c0, n0) = leaf.read_selected_rows(&w0, &IrType::Int64, true).unwrap();
        assert_eq!((c0.len(), n0), (2, 4096));
        assert_eq!(c0.null_count(), 2);

        let w1 = make_window_sel(4096, |i| i == 0 || i == 404 || i == 904);
        let (c1, n1) = leaf.read_selected_rows(&w1, &IrType::Int64, true).unwrap();
        assert_eq!(n1, 4096);
        assert!(c1.validity().is_none());
        let IrData::Int64(b1) = c1.data() else {
            panic!("expected Int64");
        };
        let v1 = &b1.as_slice()[c1.offset()..c1.offset() + c1.len()];
        assert_eq!(v1, &[ints[0], ints[404], ints[904]]);

        let empty_8k = make_window_sel(8192, |_| false);
        let (c2, n2) = leaf
            .read_selected_rows(&empty_8k, &IrType::Int64, true)
            .unwrap();
        assert_eq!((c2.len(), n2), (0, 8192));
        assert!(leaf.page.is_none());
    }
}

#[test]
fn flat_leaf_supports_arbitrary_max_def_levels_across_page_formats_and_eval_paths() {
    use par1_format::page_header::{DictionaryPageHeader, encode_dictionary_page_header};
    use par1_kernel::levels::level_bit_width;
    use par1_kernel::rle::encode_levels;

    use super::super::{DictFilterMode, FilterMode, FilterStep, PlainFixedKind};
    use crate::filter::compile::{BytesPred, OrdPred, TypedPred};
    use crate::value::dict_filter::DictCacheKey;

    /// Packs `levels` MSB-first into deprecated Parquet v1 `BIT_PACKED` bytes.
    fn pack_msb_levels(levels: &[u8], bit_width: u8) -> Vec<u8> {
        let bw = usize::from(bit_width);
        let mut out = vec![0u8; (levels.len() * bw).div_ceil(8)];
        for (i, &lvl) in levels.iter().enumerate() {
            for b in 0..bw {
                if (lvl >> (bw - 1 - b)) & 1 != 0 {
                    let bit = i * bw + b;
                    out[bit / 8] |= 0x80 >> (bit % 8);
                }
            }
        }
        out
    }

    fn build_v1_page(
        def_levels: &[u8],
        max_def: u8,
        bit_packed_levels: bool,
        values_raw: &[u8],
        encoding: Encoding,
        codec: Compression,
    ) -> Bytes {
        let bw = level_bit_width(max_def);
        let mut body = Vec::new();
        let def_encoding = if bit_packed_levels {
            body.extend_from_slice(&pack_msb_levels(def_levels, bw));
            #[expect(deprecated, reason = "test deprecated v1 BIT_PACKED levels")]
            Encoding::BIT_PACKED
        } else {
            let mut rle = Vec::new();
            encode_levels(def_levels, bw, &mut rle).unwrap();
            body.extend_from_slice(&(rle.len() as u32).to_le_bytes());
            body.extend_from_slice(&rle);
            Encoding::RLE
        };
        body.extend_from_slice(values_raw);
        let mut compressed = Vec::new();
        match Compressor::try_new(codec).unwrap() {
            Some(mut c) => c.compress(&body, &mut compressed).unwrap(),
            None => compressed.extend_from_slice(&body),
        }
        let mut out = Vec::new();
        encode_data_page_v1_header(
            &mut out,
            &DataPageV1Header {
                uncompressed_size: body.len(),
                compressed_size: compressed.len(),
                crc: None,
                num_values: def_levels.len() as u32,
                encoding,
                def_level_encoding: def_encoding,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        out.extend_from_slice(&compressed);
        Bytes::from(out)
    }

    let rows = 300usize;
    let codec = Compression::ZSTD(Default::default());
    let codec_id = CompressionCodec::ZSTD;

    for max_def in [2u8, 3, 4] {
        // Mixed definition levels spanning 0..=max_def (every d < max_def is NULL,
        // only d == max_def is valid), plus an all-max case for skip_max_runs.
        let mixed_defs: Vec<u8> = (0..rows)
            .map(|i| {
                if i % 5 == 0 {
                    0
                } else if i % 7 == 0 {
                    max_def - 1
                } else if i % 11 == 0 {
                    1.min(max_def - 1)
                } else {
                    max_def
                }
            })
            .collect();
        let all_max_defs = vec![max_def; rows];
        let bw = level_bit_width(max_def);

        // 1. Fixed-width Int32 across V1 RLE, V1 BIT_PACKED, and V2 (mixed + all-max):
        //    verifies read_rows, null_eval (IsNull/IsNotNull + load_v2_levels_only),
        //    skip_max_runs, and plain_fixed_eval.
        for (is_all_max, defs) in [(false, &mixed_defs), (true, &all_max_defs)] {
            let mut dense_vals = Vec::new();
            let mut expected: Vec<Option<i32>> = Vec::with_capacity(rows);
            let mut num_nulls = 0u32;
            for (i, &d) in defs.iter().enumerate() {
                if d == max_def {
                    let v = (i as i32) * 3 - 200;
                    dense_vals.push(v);
                    expected.push(Some(v));
                } else {
                    num_nulls += 1;
                    expected.push(None);
                }
            }
            let raw_vals: Vec<u8> = dense_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

            let mut v2_def_rle = Vec::new();
            encode_levels(defs, bw, &mut v2_def_rle).unwrap();
            let v1_rle = build_v1_page(defs, max_def, false, &raw_vals, Encoding::PLAIN, codec);
            let v1_bp = build_v1_page(defs, max_def, true, &raw_vals, Encoding::PLAIN, codec);
            let v2_chunk = make_v2_nullable_chunk(
                &v2_def_rle,
                &raw_vals,
                rows as u32,
                num_nulls,
                codec,
                false,
            );

            for (fmt, chunk) in [("v1_rle", v1_rle), ("v1_bp", v1_bp), ("v2", v2_chunk)] {
                // 1a. Full read_rows
                let pages = Pages::new(
                    chunk.clone(),
                    0,
                    rows as u64,
                    Decompressor::try_new(codec_id).unwrap(),
                    4 << 20,
                    false,
                );
                let mut leaf = FlatLeaf::new(
                    pages,
                    rows as u64,
                    max_def,
                    Fixed::new(Native::<i32>::new(), IrType::Int32, IrBuf::into_raw),
                );
                let col = leaf.read_rows(rows).unwrap();
                assert_eq!(col.len(), rows, "max_def={max_def} fmt={fmt}");
                let IrData::Int32(buf) = col.data() else {
                    panic!("expected Int32");
                };
                let slice = &buf.as_slice()[col.offset()..col.offset() + col.len()];
                if is_all_max {
                    assert!(col.validity().is_none(), "all-max must omit nulls");
                }
                for (i, exp) in expected.iter().enumerate() {
                    let valid = col.mask().is_none_or(|n| n.is_valid(i));
                    assert_eq!(valid, exp.is_some(), "max_def={max_def} fmt={fmt} row={i}");
                    if let Some(v) = exp {
                        assert_eq!(slice[i], *v);
                    }
                }

                // 1b. null_eval (IsNull and IsNotNull — exercises load_v2_levels_only on v2)
                for is_null in [true, false] {
                    let pages = Pages::new(
                        chunk.clone(),
                        0,
                        rows as u64,
                        Decompressor::try_new(codec_id).unwrap(),
                        4 << 20,
                        false,
                    );
                    let mut leaf = FlatLeaf::new(
                        pages,
                        rows as u64,
                        max_def,
                        Fixed::new(Native::<i32>::new(), IrType::Int32, IrBuf::into_raw),
                    );
                    let mask = leaf.filter_nulls(rows, is_null).unwrap();
                    let got: Vec<bool> = (0..rows).map(|i| mask.mask().is_valid(i)).collect();
                    let want: Vec<bool> = expected
                        .iter()
                        .map(|e| if is_null { e.is_none() } else { e.is_some() })
                        .collect();
                    assert_eq!(
                        got, want,
                        "null_eval max_def={max_def} fmt={fmt} is_null={is_null}"
                    );
                }

                // 1c. filter_fixed (Consume + Select)
                let pred = TypedPred::Int32(OrdPred::Range {
                    lower: Some(-50),
                    upper: Some(250),
                });
                for mode in [FilterMode::Consume, FilterMode::Select] {
                    let pages = Pages::new(
                        chunk.clone(),
                        0,
                        rows as u64,
                        Decompressor::try_new(codec_id).unwrap(),
                        4 << 20,
                        false,
                    );
                    let mut leaf = FlatLeaf::new(
                        pages,
                        rows as u64,
                        max_def,
                        Fixed::new(Native::<i32>::new(), IrType::Int32, IrBuf::into_raw),
                    );
                    let (mask, out_col) = match leaf
                        .filter_fixed_rows(
                            &WindowSelection::All(rows),
                            PlainFixedKind::I32,
                            &pred,
                            false,
                            mode,
                        )
                        .unwrap()
                    {
                        FilterStep::Consumed(mask) => (mask, None),
                        FilterStep::Selected { mask, values } => (mask, Some(*values)),
                        _ => panic!("expected Consumed/Selected"),
                    };
                    let got: Vec<bool> = (0..rows).map(|i| mask.mask().is_valid(i)).collect();
                    let want: Vec<bool> = expected
                        .iter()
                        .map(|e| e.is_some_and(|v| (-50..=250).contains(&v)))
                        .collect();
                    assert_eq!(
                        got, want,
                        "plain_fixed max_def={max_def} fmt={fmt} mode={mode:?}"
                    );
                    if mode == FilterMode::Select {
                        let out_col = out_col.unwrap();
                        let want_vals: Vec<i32> = expected
                            .iter()
                            .filter_map(|&e| e.filter(|v| (-50..=250).contains(v)))
                            .collect();
                        let IrData::Int32(buf) = out_col.data() else {
                            panic!("expected Int32");
                        };
                        let vs =
                            &buf.as_slice()[out_col.offset()..out_col.offset() + out_col.len()];
                        assert_eq!(vs, want_vals.as_slice());
                    }
                }
            }
        }

        // 2. Streaming PLAIN Utf8View (V1 RLE, V1 BIT_PACKED, V2) via plain_eval:
        //    specifically exercises `extract_owned_stream_levels`, `decode_v1_level_bounds`
        //    with `packed_len(n, level_bit_width(max_def))`, and `OwnedLevels::from_v1(..., max_def)`.
        let mut plain_bytes_raw = Vec::new();
        let mut expected_strs: Vec<Option<String>> = Vec::with_capacity(rows);
        let mut str_nulls = 0u32;
        for (i, &d) in mixed_defs.iter().enumerate() {
            if d == max_def {
                let s = if i % 4 == 0 {
                    format!("needle-long-string-payload-{i:04}-tail")
                } else {
                    format!("other-long-string-payload-{i:04}-tail")
                };
                plain_bytes_raw.extend_from_slice(&(s.len() as u32).to_le_bytes());
                plain_bytes_raw.extend_from_slice(s.as_bytes());
                expected_strs.push(Some(s));
            } else {
                str_nulls += 1;
                expected_strs.push(None);
            }
        }
        let mut v2_def_rle = Vec::new();
        encode_levels(&mixed_defs, bw, &mut v2_def_rle).unwrap();
        let sv1_rle = build_v1_page(
            &mixed_defs,
            max_def,
            false,
            &plain_bytes_raw,
            Encoding::PLAIN,
            codec,
        );
        let sv1_bp = build_v1_page(
            &mixed_defs,
            max_def,
            true,
            &plain_bytes_raw,
            Encoding::PLAIN,
            codec,
        );
        let sv2 = make_v2_nullable_chunk(
            &v2_def_rle,
            &plain_bytes_raw,
            rows as u32,
            str_nulls,
            codec,
            false,
        );
        let str_pred = BytesPred::StartsWith(Bytes::from_static(b"needle-long"));
        for (fmt, chunk) in [("v1_rle", sv1_rle), ("v1_bp", sv1_bp), ("v2", sv2)] {
            let pages = Pages::new(
                chunk,
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(pages, rows as u64, max_def, Views::new(true));
            let FilterStep::Consumed(mask) = leaf
                .filter_bytes_rows(
                    &WindowSelection::All(rows),
                    &str_pred,
                    false,
                    true,
                    FilterMode::Consume,
                )
                .unwrap()
            else {
                panic!("expected Consumed");
            };
            let got: Vec<bool> = (0..rows).map(|i| mask.mask().is_valid(i)).collect();
            let want: Vec<bool> = expected_strs
                .iter()
                .map(|e| e.as_deref().is_some_and(|s| s.contains("needle-long")))
                .collect();
            assert_eq!(got, want, "plain_eval stream max_def={max_def} fmt={fmt}");
        }

        // 3. Dictionary-encoded page with `max_def` (dict_eval FilterOnly + Select).
        let dict_vals = [10i32, 20, 30, 40];
        let dict_raw: Vec<u8> = dict_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut dict_chunk = Vec::new();
        encode_dictionary_page_header(
            &mut dict_chunk,
            &DictionaryPageHeader {
                uncompressed_size: dict_raw.len(),
                compressed_size: dict_raw.len(),
                crc: None,
                num_values: dict_vals.len() as u32,
                encoding: Encoding::PLAIN,
                is_sorted: false,
            },
        )
        .unwrap();
        dict_chunk.extend_from_slice(&dict_raw);

        let mut keys: Vec<u8> = Vec::new();
        let mut dict_expected: Vec<Option<i32>> = Vec::with_capacity(rows);
        for (i, &d) in mixed_defs.iter().enumerate() {
            if d == max_def {
                let k = (i % dict_vals.len()) as u8;
                keys.push(k);
                dict_expected.push(Some(dict_vals[usize::from(k)]));
            } else {
                dict_expected.push(None);
            }
        }
        let mut idx_section = vec![2u8]; // bit_width = 2
        encode_levels(&keys, 2, &mut idx_section).unwrap();
        let data_page = build_v1_page(
            &mixed_defs,
            max_def,
            false,
            &idx_section,
            Encoding::RLE_DICTIONARY,
            Compression::UNCOMPRESSED,
        );
        dict_chunk.extend_from_slice(&data_page);
        let dict_chunk = Bytes::from(dict_chunk);

        let filter_key = DictCacheKey {
            filter_id: 0,
            target_type: IrType::Int32,
        };
        let mut eval_eq_20 = |col: &IrColumn| -> Result<Bitmap> {
            let IrData::Int32(buf) = col.data() else {
                panic!("expected Int32");
            };
            let vs = &buf.as_slice()[col.offset()..col.offset() + col.len()];
            let mut b = BitBufferBuilder::new(col.len());
            for &v in vs {
                b.append(v == 20);
            }
            let (bytes, len) = b.finish();
            Ok(Bitmap::try_new(
                par1_ir::column::IrBuf::from_vec(bytes),
                0,
                len,
            )?)
        };
        for mode in [DictFilterMode::Consume, DictFilterMode::Select] {
            let pages = Pages::new(dict_chunk.clone(), 0, rows as u64, None, 4 << 20, false);
            let mut leaf = FlatLeaf::new(
                pages,
                rows as u64,
                max_def,
                Fixed::new(Native::<i32>::new(), IrType::Int32, IrBuf::into_raw),
            );
            let outcome = leaf
                .filter_dict_rows(
                    &WindowSelection::All(rows),
                    mode,
                    &filter_key,
                    false,
                    1 << 20,
                    None,
                    &mut eval_eq_20,
                )
                .unwrap();
            let (mask, selected) = match outcome {
                FilterStep::Consumed(mask) => (mask, None),
                FilterStep::Selected { values, mask } => (mask, Some(*values)),
                _ => panic!("expected Consumed/Selected for max_def={max_def} mode={mode:?}"),
            };
            let got: Vec<bool> = (0..rows).map(|i| mask.mask().is_valid(i)).collect();
            let want: Vec<bool> = dict_expected.iter().map(|&e| e == Some(20)).collect();
            assert_eq!(got, want, "filter_dict max_def={max_def} mode={mode:?}");
            if mode == DictFilterMode::Select {
                let col = selected.unwrap();
                let IrData::Int32(buf) = col.data() else {
                    panic!("expected Int32");
                };
                let vs = &buf.as_slice()[col.offset()..col.offset() + col.len()];
                assert!(vs.iter().all(|&v| v == 20));
                assert_eq!(col.len(), want.iter().filter(|&&b| b).count());
            }
        }
    }
}
