use std::cell::Cell;

use bytes::Bytes;
use par1_compress::{Compressor, Decompressor};
use par1_format::errors::Result;
use par1_format::page_header::{
    DataPageV1Header, DictionaryPageHeader, write_data_page_v1_header, write_dictionary_page_header,
};
use par1_format::types::{Compression, CompressionCodec, Encoding};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, ColumnData};
use par1_ir::schema::DataType;
use par1_ir::{Bitmap, IrColumn};

use super::super::super::fixed::{Fixed, Native};
use super::super::super::page::{PageBuffer, Pages};
use super::super::FlatLeaf;
use super::cache::{
    DictEvalMode, DictFilterCache, DictFilterKey, DictFilterOutcome, retained_dictionary_bytes,
};
use super::scan::{deposit_dense_to_rows_portable, eval_dict_keys_selected};
use crate::selection::{MaskSlice, WindowSelection};

#[test]
fn dict_filter_cache_handles_zero_single_multi_and_wide_masks() {
    // Empty dictionary
    let empty = DictFilterCache::from_mask(&BitBufferBuilder::new(0).finish_bitmap(), false);
    assert_eq!(empty.dict_len, 0);
    assert_eq!(empty.match_count, 0);
    assert_eq!(empty.single_hit, None);
    assert!(!empty.null_matches);

    // Zero matches across >64 entries with tail bits
    let mut b = BitBufferBuilder::new(131);
    b.append_n(131, false);
    let zero = DictFilterCache::from_mask(&b.finish_bitmap(), true);
    assert_eq!(zero.dict_len, 131);
    assert_eq!(zero.match_count, 0);
    assert_eq!(zero.single_hit, None);
    assert!(zero.null_matches);
    for i in 0..131 {
        assert!(!zero.matches_key(i));
    }

    // A full word has no tail slot to store.
    let mut full = BitBufferBuilder::new(64);
    full.append_n(64, true);
    let full = DictFilterCache::from_mask(&full.finish_bitmap(), false);
    assert_eq!(full.match_count, 64);
    assert_eq!(full.mask, [u64::MAX]);

    // Single hit in tail word (index 130)
    let mut b = BitBufferBuilder::new(131);
    for i in 0..131 {
        b.append(i == 130);
    }
    let single = DictFilterCache::from_mask(&b.finish_bitmap(), false);
    assert_eq!(single.match_count, 1);
    assert_eq!(single.single_hit, Some(130));
    assert!(single.matches_key(130));
    assert!(!single.matches_key(0));
    assert!(!single.matches_key(129));

    // Multiple hits across full and tail words
    let mut b = BitBufferBuilder::new(131);
    for i in 0..131 {
        b.append(i == 3 || i == 64 || i == 130);
    }
    let multi = DictFilterCache::from_mask(&b.finish_bitmap(), false);
    assert_eq!(multi.match_count, 3);
    assert_eq!(multi.single_hit, None);
    for i in 0..131u32 {
        assert_eq!(multi.matches_key(i), matches!(i, 3 | 64 | 130));
    }
}

#[test]
fn dict_eval_state_bounds_cached_filters_and_releases_dictionary_body() {
    // Build one dictionary page [10, 20, 30] and two RLE_DICTIONARY data pages
    // (4 rows each, bit_width=2, RLE runs of index 1 and index 2).
    let mut chunk_bytes = Vec::new();
    let mut dict_body = Vec::new();
    for v in [10i32, 20, 30] {
        dict_body.extend_from_slice(&v.to_le_bytes());
    }
    let mut compressor = Compressor::try_new(Compression::SNAPPY).unwrap().unwrap();
    let mut compressed_dict = Vec::new();
    compressor
        .compress(&dict_body, &mut compressed_dict)
        .unwrap();
    write_dictionary_page_header(
        &mut chunk_bytes,
        &DictionaryPageHeader {
            uncompressed_size: dict_body.len(),
            compressed_size: compressed_dict.len(),
            crc: None,
            num_values: 3,
            encoding: Encoding::PLAIN,
            is_sorted: false,
        },
    )
    .unwrap();
    chunk_bytes.extend_from_slice(&compressed_dict);

    for idx in [1u8, 2u8] {
        // bit_width = 2, RLE header = (4 << 1) = 8, value = idx
        let data_body = [2u8, 8u8, idx];
        let mut compressed_data = Vec::new();
        compressor
            .compress(&data_body, &mut compressed_data)
            .unwrap();
        write_data_page_v1_header(
            &mut chunk_bytes,
            &DataPageV1Header {
                uncompressed_size: data_body.len(),
                compressed_size: compressed_data.len(),
                crc: None,
                num_values: 4,
                encoding: Encoding::RLE_DICTIONARY,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        chunk_bytes.extend_from_slice(&compressed_data);
    }

    let make_leaf = || {
        let decompressor = Decompressor::try_new(CompressionCodec::SNAPPY).unwrap();
        let pages = Pages::new(
            Bytes::from(chunk_bytes.clone()),
            4,
            8,
            decompressor,
            1 << 20,
            false,
        );
        let values = Fixed::new(Native::<i32>::new(), ColumnData::Int32);
        FlatLeaf::new(pages, 8, false, values)
    };

    // 1. Unfiltered read must NOT populate `dictionary.eval` (no pinned body).
    let mut unfiltered = make_leaf();
    let to_arrow = |column| {
        par1_arrow::convert::column_to_arrow(column, &arrow_schema::DataType::Int32).unwrap()
    };
    let arr = to_arrow(unfiltered.read_rows(8).unwrap());
    assert_eq!(arr.len(), 8);
    assert!(unfiltered.dictionary.decoded.is_some());
    assert!(unfiltered.dictionary.eval.is_none());

    let key0 = DictFilterKey {
        filter_id: 0,
        target_type: DataType::Int32,
    };
    let key1 = DictFilterKey {
        filter_id: 1,
        target_type: DataType::Int32,
    };
    let entry_bytes = DictFilterCache::entry_bytes(3);
    let mut never_eval = |_: &IrColumn| -> Result<Bitmap> {
        panic!("cache hit or budget rejection must not invoke the evaluator");
    };

    // Enough budget to open the body and build the array, but not enough
    // to keep both together with the first entry. Ordinary decoding must
    // still find the header, and the rejected body must not stay pinned.
    let mut rejected = make_leaf();
    assert!(matches!(
        rejected
            .eval_dict_filter_rows(
                &WindowSelection::All(2),
                DictEvalMode::FilterOnly,
                &key0,
                false,
                dict_body.len() + entry_bytes,
                &mut never_eval
            )
            .unwrap(),
        DictFilterOutcome::Fallback
    ));
    assert!(rejected.dictionary.pending.is_some());
    assert!(rejected.dictionary.eval.is_none());
    assert_eq!(rejected.pages.kept_capacity(), 0);
    assert_eq!(
        to_arrow(rejected.read_rows(8).unwrap()).to_data(),
        arr.to_data()
    );

    // Allow the array, body, and one entry, with less than a second
    // entry's worth of spare space even after handing off the body.
    let mut filtered = make_leaf();
    let eval_calls = Cell::new(0);
    let body = PageBuffer::from_vec(dict_body.clone());
    let (decoded, _) = make_leaf()
        .values
        .dictionary_column(&body, 3)
        .unwrap()
        .unwrap();
    let budget = retained_dictionary_bytes(&decoded, &body).0 + dict_body.len() + entry_bytes;
    let eval = |dict: &IrColumn, value| {
        eval_calls.set(eval_calls.get() + 1);
        let C::Int32(ints) = dict.data() else {
            panic!("expected Int32 dictionary")
        };
        let mut b = BitBufferBuilder::new(dict.len());
        for &v in &ints.as_slice()?[dict.offset()..dict.offset() + dict.len()] {
            b.append(v == value);
        }
        Ok(b.finish_bitmap())
    };
    let out0 = filtered
        .eval_dict_filter_rows(
            &WindowSelection::All(2),
            DictEvalMode::FilterOnly,
            &key0,
            false,
            budget,
            &mut |dict| eval(dict, 20),
        )
        .unwrap();
    assert!(matches!(out0, DictFilterOutcome::Evaluated(ref m) if m.count_set() == 2));
    assert_eq!(eval_calls.get(), 1);
    let state = filtered.dictionary.eval.as_ref().unwrap();
    assert!(state.body.is_some());
    assert!(state.body_bytes >= dict_body.len());
    assert_eq!(state.cache.len(), 1);

    // A distinct key does not fit. Rejection consumes no rows and keeps
    // the original entry available for the second half of the same page.
    assert!(matches!(
        filtered
            .eval_dict_filter_rows(
                &WindowSelection::All(2),
                DictEvalMode::FilterOnly,
                &key1,
                false,
                budget,
                &mut never_eval
            )
            .unwrap(),
        DictFilterOutcome::Fallback
    ));
    assert_eq!(filtered.dictionary.eval.as_ref().unwrap().cache.len(), 1);
    let out1 = filtered
        .eval_dict_filter_rows(
            &WindowSelection::All(2),
            DictEvalMode::FilterOnly,
            &key0,
            false,
            budget,
            &mut never_eval,
        )
        .unwrap();
    assert!(matches!(out1, DictFilterOutcome::Evaluated(ref m) if m.count_set() == 2));

    // Repeat the miss on the next page and compare ordinary fallback
    // rows with the same rows from the unfiltered decode.
    assert!(matches!(
        filtered
            .eval_dict_filter_rows(
                &WindowSelection::All(2),
                DictEvalMode::FilterOnly,
                &key1,
                false,
                budget,
                &mut never_eval
            )
            .unwrap(),
        DictFilterOutcome::Fallback
    ));
    assert_eq!(
        to_arrow(filtered.read_rows(2).unwrap()).to_data(),
        arr.slice(4, 2).to_data()
    );
    assert!(filtered.dictionary.decoded.is_some());
    let state = filtered.dictionary.eval.as_ref().unwrap();
    assert!(state.body.is_none(), "ordinary decode must take the body");
    assert_eq!(state.body_bytes, 0);
    // `FixedDict` copies the entries, so the body goes back to the pool
    assert!(filtered.pages.kept_capacity() >= dict_body.len());

    // With room for a second filter, gather matching rows while evaluating
    // the new static mask on the rest of the page.
    let out2 = filtered
        .eval_dict_filter_rows(
            &WindowSelection::All(2),
            DictEvalMode::Select,
            &key1,
            false,
            1 << 20,
            &mut |dict| eval(dict, 30),
        )
        .unwrap();
    assert!(matches!(
        out2,
        DictFilterOutcome::Selected { ref array, ref mask }
        if array.len() == 2 && mask.count_set() == 2
    ));
    assert_eq!(eval_calls.get(), 2);
}

#[test]
fn deposit_dense_to_rows_matches_bit_by_bit() {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi2")]
    unsafe fn deposit_bmi2(dense: u64, valid: u64) -> u64 {
        std::arch::x86_64::_pdep_u64(dense, valid)
    }

    let cases = [
        (0u64, 0u64),
        (u64::MAX, u64::MAX),
        (0b101, 0b10110),
        (0x00FF_00FF_00FF_00FF, 0xAAAA_AAAA_AAAA_AAAA),
        (0x8000_0000_0000_0001, 0x8000_0000_0000_0001),
        (0x1357_9BDF_2468_ACE0, 0xF0F0_F0F0_0F0F_0F0F),
    ];
    for (dense, valid) in cases {
        let mut expected = 0u64;
        let mut d = 0u32;
        for bit in 0..64 {
            if (valid >> bit) & 1 != 0 {
                if (dense >> d) & 1 != 0 {
                    expected |= 1u64 << bit;
                }
                d += 1;
            }
        }
        assert_eq!(
            deposit_dense_to_rows_portable(dense, valid),
            expected,
            "portable dense={dense:#x} valid={valid:#x}"
        );
        #[cfg(target_arch = "x86_64")]
        if par1_kernel::cpu::has_fast_bmi2() {
            // SAFETY: `has_fast_bmi2()` verified BMI2 support.
            assert_eq!(
                unsafe { deposit_bmi2(dense, valid) },
                expected,
                "bmi2 dense={dense:#x} valid={valid:#x}"
            );
        }
    }
}

#[test]
fn eval_dict_keys_selected_nullable_sparse_dense_and_oob_contract() {
    use par1_kernel::levels::LevelDecoder;
    use par1_kernel::rle::HybridDecoder;

    fn encode_bitpacked_rle(bit_width: u8, values: &[u32]) -> Vec<u8> {
        let mut out = vec![bit_width];
        let groups = values.len().div_ceil(8);
        let mut hdr = ((groups as u64) << 1) | 1;
        loop {
            let mut b = (hdr & 0x7F) as u8;
            hdr >>= 7;
            if hdr != 0 {
                b |= 0x80;
            }
            out.push(b);
            if hdr == 0 {
                break;
            }
        }
        let w = usize::from(bit_width);
        let start = out.len();
        out.resize(start + groups * w, 0);
        for (i, &v) in values.iter().enumerate() {
            for b in 0..w {
                if (v >> b) & 1 != 0 {
                    let bit = i * w + b;
                    out[start + bit / 8] |= 1u8 << (bit % 8);
                }
            }
        }
        out
    }

    fn encode_1bit_levels(valid: &[bool]) -> Vec<u8> {
        let groups = valid.len().div_ceil(8);
        let mut out = Vec::new();
        let mut hdr = ((groups as u64) << 1) | 1;
        loop {
            let mut b = (hdr & 0x7F) as u8;
            hdr >>= 7;
            if hdr != 0 {
                b |= 0x80;
            }
            out.push(b);
            if hdr == 0 {
                break;
            }
        }
        let mut bytes = vec![0u8; groups];
        for (i, &v) in valid.iter().enumerate() {
            if v {
                bytes[i / 8] |= 1 << (i % 8);
            }
        }
        out.extend_from_slice(&bytes);
        out
    }

    let rows = 300usize;
    let valid: Vec<bool> = (0..rows)
        .map(|i| i % 4 != 0 && !(128..192).contains(&i))
        .collect();
    let sel_sparse_words: Vec<u64> = {
        let mut w = vec![0u64; rows.div_ceil(64)];
        for i in (3..rows).step_by(23) {
            w[i / 64] |= 1u64 << (i % 64);
        }
        w
    };
    let sel_dense_words: Vec<u64> = {
        let mut w = vec![0u64; rows.div_ceil(64)];
        for i in 10..270 {
            if i % 3 != 0 {
                w[i / 64] |= 1u64 << (i % 64);
            }
        }
        w
    };
    let sel_slices = [
        MaskSlice::from_words(&sel_sparse_words, rows),
        MaskSlice::from_words(&sel_dense_words, rows),
    ];

    for &(bw, dict_len) in &[(1u8, 2usize), (4, 15), (6, 60), (8, 130)] {
        let mut dict_bits = BitBufferBuilder::new(dict_len);
        for d in 0..dict_len {
            dict_bits.append(d == 1 || d % 7 == 0);
        }
        let dict_bm = dict_bits.finish_bitmap();
        for nullable in [false, true] {
            let all_keys: Vec<u32> = (0..rows)
                .map(|i| ((i * 11 + 3) % dict_len) as u32)
                .collect();
            let dense_keys: Vec<u32> = if nullable {
                all_keys
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| valid[i])
                    .map(|(_, &k)| k)
                    .collect()
            } else {
                all_keys.clone()
            };
            let encoded_idx = encode_bitpacked_rle(bw, &dense_keys);
            let encoded_lv = encode_1bit_levels(&valid);
            for null_matches in [false, true] {
                let cache = DictFilterCache::from_mask(&dict_bm, null_matches);
                for sel in sel_slices {
                    let mut levels = if nullable {
                        LevelDecoder::rle(&encoded_lv, 1).unwrap()
                    } else {
                        LevelDecoder::rle(&[], 0).unwrap()
                    };
                    let mut indices = HybridDecoder::dictionary_indices(&encoded_idx).unwrap();
                    let mut sv = BitBufferBuilder::new(0);
                    let mut sd = BitBufferBuilder::new(0);
                    let mut out = BitBufferBuilder::new(rows);
                    let consumed = eval_dict_keys_selected(
                        nullable,
                        &mut levels,
                        &mut indices,
                        sel,
                        &cache,
                        &mut sv,
                        &mut sd,
                        &mut out,
                    )
                    .unwrap();
                    assert_eq!(consumed, dense_keys.len());
                    let bm = out.finish_bitmap();
                    assert_eq!(bm.len(), rows);
                    for i in 0..rows {
                        let exp = sel.bit(i)
                            && if nullable && !valid[i] {
                                null_matches
                            } else {
                                cache.matches_key(all_keys[i])
                            };
                        assert_eq!(
                            bm.mask().is_valid(i),
                            exp,
                            "bw={bw} dict_len={dict_len} nullable={nullable} null_matches={null_matches} row={i}"
                        );
                    }
                }
            }
        }
    }

    // Unselected OOB keys (in zero words, sparse words, and dense words) must
    // NOT fail; a selected OOB key MUST fail.
    let dict_len = 12usize;
    let mut dict_bits = BitBufferBuilder::new(dict_len);
    for d in 0..dict_len {
        dict_bits.append(d == 5);
    }
    let cache = DictFilterCache::from_mask(&dict_bits.finish_bitmap(), false);
    let mut keys = vec![5u32; 192];
    keys[10] = 15; // unselected in zero word 0
    keys[70] = 15; // unselected in sparse word 1
    keys[130] = 15; // unselected in dense word 2
    let encoded_idx = encode_bitpacked_rle(4, &keys);
    let mut sel_words = [0u64; 3];
    sel_words[1] = 1u64 << 2; // sparse word 1 (only bit 2 -> row 66 selected, not row 70)
    sel_words[2] = u64::MAX ^ (1u64 << 2); // dense word 2 (every bit EXCEPT row 130)
    let sel_ok = MaskSlice::from_words(&sel_words, 192);
    let mut levels = LevelDecoder::rle(&[], 0).unwrap();
    let mut indices = HybridDecoder::dictionary_indices(&encoded_idx).unwrap();
    let mut sv = BitBufferBuilder::new(0);
    let mut sd = BitBufferBuilder::new(0);
    let mut out = BitBufferBuilder::new(192);
    eval_dict_keys_selected(
        false,
        &mut levels,
        &mut indices,
        sel_ok,
        &cache,
        &mut sv,
        &mut sd,
        &mut out,
    )
    .unwrap();
    let bm = out.finish_bitmap();
    assert_eq!(bm.count_set(), 1 + 63);

    // Selecting row 130 (OOB key 15) must return Err.
    sel_words[2] = u64::MAX;
    let sel_oob = MaskSlice::from_words(&sel_words, 192);
    let mut indices = HybridDecoder::dictionary_indices(&encoded_idx).unwrap();
    let mut out = BitBufferBuilder::new(192);
    assert!(
        eval_dict_keys_selected(
            false,
            &mut levels,
            &mut indices,
            sel_oob,
            &cache,
            &mut sv,
            &mut sd,
            &mut out,
        )
        .is_err()
    );

    // Exhaustively test all four (key 0, key 1) match combinations on the
    // zero-unpack `bit_width == 1 && dict_len == 2` selected fast path across
    // aligned and unaligned selection bit offsets and non-64-multiple lengths.
    let bin_rows = 197usize;
    let bin_keys: Vec<u32> = (0..bin_rows).map(|i| ((i * 5 + 1) & 1) as u32).collect();
    let bin_encoded = encode_bitpacked_rle(1, &bin_keys);
    let mut wide_sel_words = [0u64; 5];
    for i in 0..320usize {
        if i % 5 == 0 || i % 7 == 0 {
            wide_sel_words[i / 64] |= 1u64 << (i % 64);
        }
    }
    let full_sel = MaskSlice::from_words(&wide_sel_words, 320);
    for (m0, m1) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut db = BitBufferBuilder::new(2);
        db.append(m0);
        db.append(m1);
        let bin_cache = DictFilterCache::from_mask(&db.finish_bitmap(), false);
        for &bit_off in &[0usize, 1, 13, 63, 64] {
            for &len in &[1usize, 7, 63, 64, 65, 131, bin_rows] {
                let sel_sub = full_sel.subslice(bit_off, len);
                let mut indices = HybridDecoder::dictionary_indices(&bin_encoded).unwrap();
                let mut levels = LevelDecoder::rle(&[], 0).unwrap();
                let mut sv = BitBufferBuilder::new(0);
                let mut sd = BitBufferBuilder::new(0);
                let mut out = BitBufferBuilder::new(len);
                let consumed = eval_dict_keys_selected(
                    false,
                    &mut levels,
                    &mut indices,
                    sel_sub,
                    &bin_cache,
                    &mut sv,
                    &mut sd,
                    &mut out,
                )
                .unwrap();
                assert_eq!(consumed, len);
                let bm = out.finish_bitmap();
                assert_eq!(bm.len(), len);
                for (i, &k) in bin_keys.iter().enumerate().take(len) {
                    let exp = sel_sub.bit(i) && if k == 0 { m0 } else { m1 };
                    assert_eq!(
                        bm.mask().is_valid(i),
                        exp,
                        "m0={m0} m1={m1} bit_off={bit_off} len={len} row={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn eval_dict_filter_skips_zero_selected_pages_without_decompressing() {
    use arrow_buffer::BooleanBuffer;

    let dict_vals: [i32; 4] = [10, 20, 30, 40];
    let dict_body: Vec<u8> = dict_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut comp = Compressor::try_new(Compression::SNAPPY).unwrap().unwrap();
    let mut compressed_dict = Vec::new();
    comp.compress(&dict_body, &mut compressed_dict).unwrap();

    // Two Snappy-compressed RLE_DICTIONARY data pages of 64 rows each.
    // Page 0 has corrupt Snappy bytes and zero selected rows: it must be skipped
    // without ever decompressing. Page 1 has a valid RLE run of 64 copies of
    // key 1 (value 20): ULEB128(64 << 1 = 128) = [0x80, 0x01], value = 1.
    let data_body = [2u8, 0x80, 0x01, 1];
    let mut compressed_data = Vec::new();
    comp.compress(&data_body, &mut compressed_data).unwrap();
    let corrupt_page0 = [0xFFu8, 0xFF, 0xFF, 0xFF];

    let mut chunk = Vec::new();
    write_dictionary_page_header(
        &mut chunk,
        &DictionaryPageHeader {
            uncompressed_size: dict_body.len(),
            compressed_size: compressed_dict.len(),
            crc: None,
            num_values: 4,
            encoding: Encoding::PLAIN,
            is_sorted: false,
        },
    )
    .unwrap();
    chunk.extend_from_slice(&compressed_dict);
    for (uncomp, payload) in [
        (data_body.len(), corrupt_page0.as_slice()),
        (data_body.len(), compressed_data.as_slice()),
    ] {
        write_data_page_v1_header(
            &mut chunk,
            &DataPageV1Header {
                uncompressed_size: uncomp,
                compressed_size: payload.len(),
                crc: None,
                num_values: 64,
                encoding: Encoding::RLE_DICTIONARY,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        chunk.extend_from_slice(payload);
    }

    let pages = Pages::new(
        Bytes::from(chunk),
        0,
        128,
        Decompressor::try_new(CompressionCodec::SNAPPY).unwrap(),
        1 << 20,
        false,
    );
    let mut leaf = FlatLeaf::new(
        pages,
        128,
        false,
        Fixed::new(Native::<i32>::new(), ColumnData::Int32),
    );
    // Select ONLY rows in page 1 (rows 64..128); page 0 has zero active rows.
    let sel = WindowSelection::from_boolean_buffer(
        &(0..128)
            .map(|i| i == 66 || i == 90)
            .collect::<BooleanBuffer>(),
    );
    let key = DictFilterKey {
        filter_id: 0,
        target_type: DataType::Int32,
    };
    let outcome = leaf
        .eval_dict_filter_rows(
            &sel,
            DictEvalMode::FilterOnly,
            &key,
            false,
            1 << 20,
            &mut |dict| {
                let C::Int32(ints) = dict.data() else {
                    panic!("expected Int32");
                };
                let mut b = BitBufferBuilder::new(dict.len());
                for &v in ints.as_slice()? {
                    b.append(v == 20);
                }
                Ok(b.finish_bitmap())
            },
        )
        .unwrap();
    let DictFilterOutcome::Evaluated(mask) = outcome else {
        panic!("expected Evaluated");
    };
    assert_eq!(mask.len(), 128);
    assert_eq!(mask.count_set(), 2);
    assert!(mask.mask().is_valid(66));
    assert!(mask.mask().is_valid(90));
    let metrics = leaf.pages.take_metrics();
    assert_eq!(
        metrics.pages_skipped, 1,
        "zero-selected page 0 must be skipped"
    );
    // 1 dict page + 1 active data page (page 1) = 2 decompressed (NOT 3).
    assert_eq!(metrics.pages_decompressed, 2);
}
