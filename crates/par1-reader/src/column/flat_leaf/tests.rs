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
fn zero_copy_plain_views_multi_batch_and_nullable() {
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
        assert!(leaf.page.as_ref().is_none_or(PageDecoder::is_exhausted));
        let ColumnData::View { buffers: bufs0, .. } = b0.data() else {
            panic!("expected View");
        };
        let ColumnData::View { buffers: bufs1, .. } = b1.data() else {
            panic!("expected View");
        };
        assert_eq!(bufs0.len(), 1);
        assert_eq!(bufs1.len(), 1);
        // Both batches share the exact same 64B-aligned pooled PageBuffer zero-copy.
        assert_eq!(bufs0[0].bytes().as_ptr() as usize % 64, 0);
        assert_eq!(
            bufs0[0].bytes().as_ptr(),
            bufs1[0].bytes().as_ptr(),
            "{codec:?}: batches must share one zero-copy PageBuffer"
        );
        assert_eq!(bufs0[0].bytes().len(), raw.len());
        assert_eq!(bufs1[0].bytes().len(), raw.len());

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

#[cfg(target_endian = "little")]
#[test]
fn materialized_fixed_width_zero_copy_multi_batch_nullable_and_skip() {
    use arrow_array::cast::AsArray;
    use arrow_schema::DataType as ArrowType;
    use par1_arrow::convert::column_to_arrow;
    use par1_ir::column::Values as Storage;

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
            false,
            Fixed::new(Native::<i64>::new(), ColumnData::Int64),
        );
        let b0 = leaf.read_rows(4096).unwrap();
        let b1 = leaf.read_rows(4096).unwrap();
        assert_eq!(leaf.skip_rows(4096).unwrap(), 4096);
        let b2 = leaf.read_rows(4096).unwrap();
        assert!(leaf.page.as_ref().is_none_or(PageDecoder::is_exhausted));

        let ColumnData::Int64(Storage::Shared(s0)) = b0.data() else {
            panic!("{codec:?}: batch 0 expected Storage::Shared");
        };
        let ColumnData::Int64(Storage::Shared(s1)) = b1.data() else {
            panic!("{codec:?}: batch 1 expected Storage::Shared");
        };
        let ColumnData::Int64(Storage::Shared(s2)) = b2.data() else {
            panic!("{codec:?}: batch 2 expected Storage::Shared");
        };
        assert_eq!(s0.bytes().as_ptr() as usize % 64, 0);
        // SAFETY: `s0`, `s1`, `s2` are sub-slices of the same contiguous PageBuffer.
        assert_eq!(
            unsafe { s0.bytes().as_ptr().add(s0.len()) },
            s1.bytes().as_ptr()
        );
        // SAFETY: `s2` starts 4096 * 8 skipped bytes after `s1`.
        assert_eq!(
            unsafe { s1.bytes().as_ptr().add(s1.len() + 4096 * 8) },
            s2.bytes().as_ptr()
        );
        let s0_ptr = s0.bytes().as_ptr();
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
            true,
            Fixed::new(Native::<i64>::new(), ColumnData::Int64),
        );
        let c0 = leaf.read_rows(8192).unwrap();
        let c1 = leaf.read_rows(rows - 8192).unwrap();
        assert!(c0.nulls().is_none());
        let ColumnData::Int64(v0) = c0.data() else {
            panic!("expected Int64");
        };
        assert_eq!(v0.as_slice().unwrap(), &ints[..8192]);
        assert_eq!(c1.nulls().unwrap().null_count(), 1024);
        let ColumnData::Int64(v1) = c1.data() else {
            panic!("expected Int64");
        };
        let s1 = v1.as_slice().unwrap();
        assert!(s1[..1024].iter().all(|&x| x == 0));
        assert_eq!(&s1[1024..], &ints[8192..valid_count]);
    }
}

#[test]
fn view_pack_mode_two_tier_density_and_pinned_waste_budget() {
    let page_bytes = 1 << 20; // 1 MiB page
    let total_rows = 10_000usize;
    let empty_budget = ViewRetentionBudget::default();

    // Below 16.7% -> DirectPack.
    assert_eq!(
        decide_view_pack_mode(
            true,
            500,
            total_rows,
            total_rows,
            false,
            page_bytes,
            empty_budget
        ),
        ViewPackMode::DirectPack
    );
    assert_eq!(
        decide_view_pack_mode(
            true,
            1666,
            total_rows,
            total_rows,
            false,
            page_bytes,
            empty_budget
        ),
        ViewPackMode::DirectPack
    );

    // >= 16.7% (Tier 2: 16.7% .. 49.9%) -> ZeroCopy while within 4 MiB cumulative waste cap.
    assert_eq!(
        decide_view_pack_mode(
            true,
            1667,
            total_rows,
            total_rows,
            false,
            page_bytes,
            empty_budget
        ),
        ViewPackMode::ZeroCopy
    );
    assert_eq!(
        decide_view_pack_mode(
            true,
            2500,
            total_rows,
            total_rows,
            false,
            page_bytes,
            empty_budget
        ),
        ViewPackMode::ZeroCopy
    );

    // Accumulate 25% selectivity across 1 MiB pages (256 KiB live, 768 KiB waste each):
    // 5 pages = 3.75 MiB waste (<= 4 MiB -> ZeroCopy); 6th page = 4.5 MiB (> 4 MiB -> DirectPack).
    let mut budget = ViewRetentionBudget::default();
    for page_idx in 0..5usize {
        assert_eq!(
            decide_view_pack_mode(
                true, 2500, total_rows, total_rows, false, page_bytes, budget
            ),
            ViewPackMode::ZeroCopy,
            "page {page_idx} should stay within 4 MiB waste budget"
        );
        let (live, waste) = estimate_pinned_bytes(page_bytes, 2500, total_rows, false);
        budget.pinned_live_bytes += live;
        budget.pinned_waste_bytes += waste;
    }
    assert!(budget.pinned_waste_bytes <= MAX_BATCH_PINNED_WASTE_BYTES);
    assert_eq!(
        decide_view_pack_mode(
            true, 2500, total_rows, total_rows, false, page_bytes, budget
        ),
        ViewPackMode::DirectPack,
        "6th 25% 1 MiB page exceeds 4 MiB cumulative waste cap and must fall back to DirectPack"
    );

    // Dense Tier 1 (>= 50%) stays ZeroCopy even when Tier 2 waste budget is full.
    assert_eq!(
        decide_view_pack_mode(
            true, 6000, total_rows, total_rows, false, page_bytes, budget
        ),
        ViewPackMode::ZeroCopy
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
        let ColumnData::View { views, buffers } = col.data() else {
            panic!("expected View");
        };
        let pinned: usize = buffers.iter().map(|b| b.bytes().len()).sum();
        let vals = views
            .as_slice()
            .unwrap()
            .iter()
            .map(|&v| {
                let len = v as u32 as usize;
                if len <= 12 {
                    let inline = (v >> 32).to_le_bytes();
                    String::from_utf8(inline[..len].to_vec()).unwrap()
                } else {
                    let bi = (v >> 64) as u32 as usize;
                    let off = (v >> 96) as u32 as usize;
                    std::str::from_utf8(&buffers[bi].bytes()[off..off + len])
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
            let mut leaf = FlatLeaf::new(pages, rows as u64, false, Views::new(true));
            let w0_sel = make_window_sel(4000, |i| (50..1200).contains(&i) && i % 23 == 0);
            let exp0: Vec<String> = (50..1200)
                .filter(|&i| i % 23 == 0)
                .map(|i| strings[i].clone())
                .collect();
            let (c0, n0) = leaf
                .read_selected_rows(&w0_sel, &DataType::Utf8View, true)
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
                .read_selected_rows(&w1_sel, &DataType::Utf8View, true)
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
                .read_selected_rows(&empty_8k, &DataType::Utf8View, true)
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
            let mut leaf = FlatLeaf::new(pages, rows as u64, false, Views::new(true));
            let empty_4k = make_window_sel(4000, |_| false);
            let (c0, n0) = leaf
                .read_selected_rows(&empty_4k, &DataType::Utf8View, true)
                .unwrap();
            assert_eq!((c0.len(), n0), (0, 4000));
            assert!(leaf.page.as_ref().is_some_and(|p| !p.is_materialized()));

            let w1_sel = make_window_sel(4000, |i| (50..500).contains(&i) && i % 17 == 0);
            let exp1: Vec<String> = (50..500)
                .filter(|&i| i % 17 == 0)
                .map(|i| strings[4000 + i].clone())
                .collect();
            let (c1, n1) = leaf
                .read_selected_rows(&w1_sel, &DataType::Utf8View, true)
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
                .read_selected_rows(&empty_8k, &DataType::Utf8View, true)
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
        let mut leaf = FlatLeaf::new(pages, rows as u64, false, Views::new(true));
        let w0 = make_window_sel(4000, |i| i == 99 || i == 101);
        let (c0, _) = leaf
            .read_selected_rows(&w0, &DataType::Utf8View, true)
            .unwrap();
        assert_eq!(
            extract_views(&c0).0,
            vec![strings[99].clone(), strings[101].clone()]
        );
        let w1 = make_window_sel(4000, |i| i == 199 || i == 201);
        let (c1, _) = leaf
            .read_selected_rows(&w1, &DataType::Utf8View, true)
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
        let mut leaf = FlatLeaf::new(pages, rows as u64, false, Views::new(true));
        let w0 = make_window_sel(4000, |i| i == 99);
        leaf.read_selected_rows(&w0, &DataType::Utf8View, true)
            .unwrap();
        let w1 = make_window_sel(4000, |i| i == 200);
        assert!(
            leaf.read_selected_rows(&w1, &DataType::Utf8View, true)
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
    let mut leaf = FlatLeaf::new(pages, rows as u64, false, Views::new(true));
    let w0 = make_window_sel(4000, |i| i == 10 || i == 3990);
    let (c0, _) = leaf
        .read_selected_rows(&w0, &DataType::Utf8View, true)
        .unwrap();
    assert_eq!(
        extract_views(&c0).0,
        vec![strings[10].clone(), strings[3990].clone()]
    );
    let empty_12k = make_window_sel(12_000, |_| false);
    let (c1, n1) = leaf
        .read_selected_rows(&empty_12k, &DataType::Utf8View, true)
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
            false,
            Fixed::new(Native::<i64>::new(), ColumnData::Int64),
        );
        let empty_4k = make_window_sel(4096, |_| false);
        let (c0, n0) = leaf
            .read_selected_rows(&empty_4k, &DataType::Int64, true)
            .unwrap();
        assert_eq!((c0.len(), n0), (0, 4096));
        assert!(leaf.page.as_ref().is_some_and(|p| !p.is_materialized()));

        let all_4k = make_window_sel(4096, |_| true);
        let (c1, n1) = leaf
            .read_selected_rows(&all_4k, &DataType::Int64, true)
            .unwrap();
        assert_eq!(n1, 4096);
        let ColumnData::Int64(v1) = c1.data() else {
            panic!("expected Int64");
        };
        assert_eq!(v1.as_slice().unwrap(), &ints[4096..8192]);

        let w2 = make_window_sel(4096, |i| i == 8 || i == 808);
        let (c2, n2) = leaf
            .read_selected_rows(&w2, &DataType::Int64, true)
            .unwrap();
        assert_eq!(n2, 4096);
        let ColumnData::Int64(v2) = c2.data() else {
            panic!("expected Int64");
        };
        assert_eq!(v2.as_slice().unwrap(), &[ints[8200], ints[9000]]);

        let w3 = make_window_sel(4096, |i| i == 712 || i == 4095);
        let (c3, n3) = leaf
            .read_selected_rows(&w3, &DataType::Int64, true)
            .unwrap();
        assert_eq!(n3, 4096);
        assert!(leaf.page.is_none());
        let ColumnData::Int64(v3) = c3.data() else {
            panic!("expected Int64");
        };
        assert_eq!(v3.as_slice().unwrap(), &[ints[13_000], ints[16_383]]);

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
            true,
            Fixed::new(Native::<i64>::new(), ColumnData::Int64),
        );
        let w0 = make_window_sel(4096, |i| i == 10 || i == 2000);
        let (c0, n0) = leaf
            .read_selected_rows(&w0, &DataType::Int64, true)
            .unwrap();
        assert_eq!((c0.len(), n0), (2, 4096));
        assert_eq!(c0.nulls().unwrap().null_count(), 2);

        let w1 = make_window_sel(4096, |i| i == 0 || i == 404 || i == 904);
        let (c1, n1) = leaf
            .read_selected_rows(&w1, &DataType::Int64, true)
            .unwrap();
        assert_eq!(n1, 4096);
        assert!(c1.nulls().is_none());
        let ColumnData::Int64(v1) = c1.data() else {
            panic!("expected Int64");
        };
        assert_eq!(v1.as_slice().unwrap(), &[ints[0], ints[404], ints[904]]);

        let empty_8k = make_window_sel(8192, |_| false);
        let (c2, n2) = leaf
            .read_selected_rows(&empty_8k, &DataType::Int64, true)
            .unwrap();
        assert_eq!((c2.len(), n2), (0, 8192));
        assert!(leaf.page.is_none());
    }
}
