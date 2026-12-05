use bytes::Bytes;
use par1_compress::{Compressor, Decompressor};
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, write_data_page_v1_header, write_data_page_v2_header,
};
use par1_format::types::{Compression, CompressionCodec, Encoding};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::ColumnData;
use par1_ir::schema::DataType;

use super::super::bytes::Views;
use super::super::fixed::{Fixed, Native};
use super::super::page::{PageMetrics, Pages};
use super::*;
use crate::selection::{RowSelection, RowSelector, WindowSelection};

#[test]
fn null_flat_leaf_counts_only_whole_page_skips() {
    use bytes::Bytes;
    use par1_format::page_header::{DataPageV1Header, write_data_page_v1_header};

    let mut chunk_bytes = Vec::new();
    for _ in 0..3 {
        write_data_page_v1_header(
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
fn tiled_zero_copy_plain_views_multi_batch_and_nullable() {
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{
        DataPageV1Header, DataPageV2Header, write_data_page_v1_header, write_data_page_v2_header,
    };
    use par1_format::types::{Compression, CompressionCodec};

    use super::super::bytes::Views;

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
        let ColumnData::View { views, buffers } = col.data() else {
            panic!("expected View column");
        };
        let vs = views.as_slice().unwrap();
        let nulls = col.nulls();
        (0..col.len())
            .map(|i| {
                if nulls.is_some_and(|n| !n.mask().is_valid(i)) {
                    return None;
                }
                let v = vs[i];
                let len = v as u32 as usize;
                let s = if len <= 12 {
                    let inline = (v >> 32).to_le_bytes();
                    String::from_utf8(inline[..len].to_vec()).unwrap()
                } else {
                    let bi = (v >> 64) as u32 as usize;
                    let off = (v >> 96) as u32 as usize;
                    std::str::from_utf8(&buffers[bi].bytes()[off..off + len])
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
        write_data_page_v1_header(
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
        let mut leaf = FlatLeaf::new(pages, rows as u64, false, Views::new(true));
        let b0 = leaf.read_rows(4096).unwrap();
        let b1 = leaf.read_rows(rows - 4096).unwrap();
        let ColumnData::View { buffers: bufs0, .. } = b0.data() else {
            panic!("expected View");
        };
        let ColumnData::View { buffers: bufs1, .. } = b1.data() else {
            panic!("expected View");
        };
        assert_eq!(bufs0.len(), 1);
        assert_eq!(bufs1.len(), 1);
        // Both batches share the exact same sealed page buffer zero-copy.
        assert_eq!(bufs0[0].bytes().as_ptr(), bufs1[0].bytes().as_ptr());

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
        write_data_page_v2_header(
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
        let mut leaf = FlatLeaf::new(pages, rows as u64, true, Views::new(true));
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
    write_data_page_v1_header(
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
    write_data_page_v2_header(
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
        // Corrupt compressed tail proves dead tail is never decompressed.
        let int_chunk = make_v1_chunk(&ints_raw, rows as u32, codec, true);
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
                false,
                Fixed::new(Native::<i64>::new(), ColumnData::Int64),
            );
            let (col, consumed) = leaf
                .read_selected_rows(sel, &DataType::Int64, true)
                .unwrap();
            assert_eq!(consumed, rows);
            let ColumnData::Int64(vals) = col.data() else {
                panic!("expected Int64");
            };
            let expected_ints: Vec<i64> = expected_rows.iter().map(|&r| ints[r]).collect();
            assert_eq!(
                vals.as_slice().unwrap(),
                expected_ints.as_slice(),
                "{codec:?}"
            );

            let pages = Pages::new(
                str_chunk.clone(),
                0,
                rows as u64,
                Decompressor::try_new(codec_id).unwrap(),
                4 << 20,
                false,
            );
            let mut leaf = FlatLeaf::new(pages, rows as u64, false, Views::new(true));
            let (col, consumed) = leaf
                .read_selected_rows(sel, &DataType::Utf8View, true)
                .unwrap();
            assert_eq!(consumed, rows);
            let ColumnData::View { views, buffers } = col.data() else {
                panic!("expected View");
            };
            let view_slice = views.as_slice().unwrap();
            assert_eq!(view_slice.len(), expected_rows.len());
            // DirectPack must never pin the full >800 KiB page buffer.
            let pinned_bytes: usize = buffers.iter().map(|b| b.bytes().len()).sum();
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
                    std::str::from_utf8(&buffers[bi].bytes()[off..off + len])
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
        let v2_chunk = make_v2_nullable_chunk(&def_rle, &v2_int_raw, rows as u32, 500, codec, true);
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
            true,
            Fixed::new(Native::<i64>::new(), ColumnData::Int64),
        );
        let (col, consumed) = leaf
            .read_selected_rows(&scattered_sel, &DataType::Int64, true)
            .unwrap();
        assert_eq!(consumed, rows);
        assert_eq!(col.len(), scattered_indices.len());
        let nulls = col.nulls().expect("first 500 rows are null");
        assert_eq!(nulls.null_count(), 5); // 0, 17, 63, 64, 300 are < 500
        let ColumnData::Int64(vals) = col.data() else {
            panic!("expected Int64");
        };
        let vals = vals.as_slice().unwrap();
        assert_eq!(vals[5], ints[999 - 500]);
        assert_eq!(vals[6], ints[1500 - 500]);
    }
}
