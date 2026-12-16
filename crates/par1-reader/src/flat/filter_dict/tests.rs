use std::cell::Cell;

use bytes::Bytes;
use par1_compress::{Compressor, Decompressor};
use par1_format::errors::Result;
use par1_format::page_header::{
    DataPageV1Header, DictionaryPageHeader, encode_data_page_v1_header,
    encode_dictionary_page_header,
};
use par1_format::types::{Compression, CompressionCodec, Encoding};
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::IrBuf;
use par1_ir::schema::IrType;
use par1_ir::{Bitmap, IrColumn, IrData};

use super::super::{DictFilterMode, FilterStep, FlatLeaf};
use super::scan::eval_dict_keys_selected;
use crate::page::{PageBuffer, Pages};
use crate::selection::{MaskSlice, WindowSelection};
use crate::value::dict_filter::{
    DictCacheKey, DictMaskCache, deposit_dense_to_rows_portable, retained_dictionary_bytes,
};
use crate::value::fixed::{Fixed, Native};

#[test]
fn dict_filter_cache_handles_zero_single_multi_and_wide_masks() {
    // Empty dictionary
    let empty = DictMaskCache::from_mask(&BitBufferBuilder::new(0).finish_bitmap(), false);
    assert_eq!(empty.dict_len, 0);
    assert_eq!(empty.match_count, 0);
    assert_eq!(empty.single_hit, None);
    assert!(!empty.passes_null);

    // Zero matches across >64 entries with tail bits
    let mut b = BitBufferBuilder::new(131);
    b.append_n(131, false);
    let zero = DictMaskCache::from_mask(&b.finish_bitmap(), true);
    assert_eq!(zero.dict_len, 131);
    assert_eq!(zero.match_count, 0);
    assert_eq!(zero.single_hit, None);
    assert!(zero.passes_null);
    for i in 0..131 {
        assert!(!zero.matches_key(i));
    }

    // A full word has no tail slot to store.
    let mut full = BitBufferBuilder::new(64);
    full.append_n(64, true);
    let full = DictMaskCache::from_mask(&full.finish_bitmap(), false);
    assert_eq!(full.match_count, 64);
    assert_eq!(full.mask, [u64::MAX]);

    // Single hit in tail word (index 130)
    let mut b = BitBufferBuilder::new(131);
    for i in 0..131 {
        b.append(i == 130);
    }
    let single = DictMaskCache::from_mask(&b.finish_bitmap(), false);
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
    let multi = DictMaskCache::from_mask(&b.finish_bitmap(), false);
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
    encode_dictionary_page_header(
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
        encode_data_page_v1_header(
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
        let values = Fixed::new(Native::<i32>::new(), IrType::Int32, IrBuf::into_raw);
        FlatLeaf::new(pages, 8, 0, values)
    };

    // 1. Unfiltered read must NOT populate `dictionary.eval` (no pinned body).
    let mut unfiltered = make_leaf();
    let to_arrow = |column| {
        par1_arrow::convert::column_to_arrow(column, &arrow_schema::DataType::Int32).unwrap()
    };
    let arr = to_arrow(unfiltered.read_rows(8).unwrap());
    assert_eq!(arr.len(), 8);
    assert!(unfiltered.dictionary.decoded.is_some());
    assert!(unfiltered.dictionary.filter.is_none());

    let key0 = DictCacheKey {
        filter_id: 0,
        target_type: IrType::Int32,
    };
    let key1 = DictCacheKey {
        filter_id: 1,
        target_type: IrType::Int32,
    };
    let entry_bytes = DictMaskCache::entry_bytes(3);
    let mut never_eval = |_: &IrColumn| -> Result<Bitmap> {
        panic!("cache hit or budget rejection must not invoke the evaluator");
    };

    // Enough budget to open the body and build the array, but not enough
    // to keep both together with the first entry. Ordinary decoding must
    // still find the header, and the rejected body must not stay pinned.
    let mut rejected = make_leaf();
    assert!(matches!(
        rejected
            .filter_dict_rows(
                &WindowSelection::All(2),
                DictFilterMode::Consume,
                &key0,
                false,
                dict_body.len() + entry_bytes,
                None,
                &mut never_eval
            )
            .unwrap(),
        FilterStep::Fallback
    ));
    assert!(rejected.dictionary.pending.is_some());
    assert!(rejected.dictionary.filter.is_none());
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
        let IrData::Int32(buf) = dict.data() else {
            panic!("expected Int32 dictionary")
        };
        let ints = &buf.as_slice()[dict.offset()..dict.offset() + dict.len()];
        let mut b = BitBufferBuilder::new(dict.len());
        for &v in ints {
            b.append(v == value);
        }
        Ok(b.finish_bitmap())
    };
    let out0 = filtered
        .filter_dict_rows(
            &WindowSelection::All(2),
            DictFilterMode::Consume,
            &key0,
            false,
            budget,
            None,
            &mut |dict| eval(dict, 20),
        )
        .unwrap();
    assert!(matches!(out0, FilterStep::Consumed(ref m) if m.count_set() == 2));
    assert_eq!(eval_calls.get(), 1);
    let state = filtered.dictionary.filter.as_ref().unwrap();
    assert!(state.body.is_some());
    assert!(state.body_bytes >= dict_body.len());
    assert_eq!(state.cache.len(), 1);

    // A distinct key does not fit. Rejection consumes no rows and keeps
    // the original entry available for the second half of the same page.
    assert!(matches!(
        filtered
            .filter_dict_rows(
                &WindowSelection::All(2),
                DictFilterMode::Consume,
                &key1,
                false,
                budget,
                None,
                &mut never_eval
            )
            .unwrap(),
        FilterStep::Fallback
    ));
    assert_eq!(filtered.dictionary.filter.as_ref().unwrap().cache.len(), 1);
    let out1 = filtered
        .filter_dict_rows(
            &WindowSelection::All(2),
            DictFilterMode::Consume,
            &key0,
            false,
            budget,
            None,
            &mut never_eval,
        )
        .unwrap();
    assert!(matches!(out1, FilterStep::Consumed(ref m) if m.count_set() == 2));

    // Repeat the miss on the next page and compare ordinary fallback
    // rows with the same rows from the unfiltered decode.
    assert!(matches!(
        filtered
            .filter_dict_rows(
                &WindowSelection::All(2),
                DictFilterMode::Consume,
                &key1,
                false,
                budget,
                None,
                &mut never_eval
            )
            .unwrap(),
        FilterStep::Fallback
    ));
    assert_eq!(
        to_arrow(filtered.read_rows(2).unwrap()).to_data(),
        arr.slice(4, 2).to_data()
    );
    assert!(filtered.dictionary.decoded.is_some());
    let state = filtered.dictionary.filter.as_ref().unwrap();
    assert!(state.body.is_none(), "ordinary decode must take the body");
    assert_eq!(state.body_bytes, 0);
    // On little-endian aligned dictionaries, `FixedDict` borrows `body`
    // zero-copy instead of copying and recycling it; on big-endian it copies
    // the entries and returns `body` to the pool.
    #[cfg(not(target_endian = "little"))]
    assert!(filtered.pages.kept_capacity() >= dict_body.len());
    #[cfg(target_endian = "little")]
    let _ = dict_body;

    // With room for a second filter, gather matching rows while evaluating
    // the new static mask on the rest of the page.
    let out2 = filtered
        .filter_dict_rows(
            &WindowSelection::All(2),
            DictFilterMode::Select,
            &key1,
            false,
            1 << 20,
            None,
            &mut |dict| eval(dict, 30),
        )
        .unwrap();
    assert!(matches!(
        out2,
        FilterStep::Selected { ref values, ref mask }
        if values.len() == 2 && mask.count_set() == 2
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
                let cache = DictMaskCache::from_mask(&dict_bm, null_matches);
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
    let cache = DictMaskCache::from_mask(&dict_bits.finish_bitmap(), false);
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
        let bin_cache = DictMaskCache::from_mask(&db.finish_bitmap(), false);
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
    encode_dictionary_page_header(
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
        encode_data_page_v1_header(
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
        0,
        Fixed::new(Native::<i32>::new(), IrType::Int32, IrBuf::into_raw),
    );
    // Select ONLY rows in page 1 (rows 64..128); page 0 has zero active rows.
    let sel = WindowSelection::from_boolean_buffer(
        &(0..128)
            .map(|i| i == 66 || i == 90)
            .collect::<BooleanBuffer>(),
    );
    let key = DictCacheKey {
        filter_id: 0,
        target_type: IrType::Int32,
    };
    let outcome = leaf
        .filter_dict_rows(
            &sel,
            DictFilterMode::Consume,
            &key,
            false,
            1 << 20,
            None,
            &mut |dict| {
                let IrData::Int32(buf) = dict.data() else {
                    panic!("expected Int32");
                };
                let ints = &buf.as_slice()[dict.offset()..dict.offset() + dict.len()];
                let mut b = BitBufferBuilder::new(dict.len());
                for &v in ints {
                    b.append(v == 20);
                }
                Ok(b.finish_bitmap())
            },
        )
        .unwrap();
    let FilterStep::Consumed(mask) = outcome else {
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

fn encode_plain_byte_array_dict(entries: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for entry in entries {
        out.extend_from_slice(&(entry.len() as u32).to_le_bytes());
        out.extend_from_slice(entry);
    }
    out
}

fn build_rle_dict_byte_chunk(dict_entries: &[&[u8]], key_pages: &[&[u32]]) -> Bytes {
    let dict_body = encode_plain_byte_array_dict(dict_entries);
    let mut chunk = Vec::new();
    let dict_hdr = DictionaryPageHeader {
        uncompressed_size: dict_body.len(),
        compressed_size: dict_body.len(),
        crc: None,
        num_values: dict_entries.len() as u32,
        encoding: Encoding::PLAIN,
        is_sorted: false,
    };
    encode_dictionary_page_header(&mut chunk, &dict_hdr).unwrap();
    chunk.extend_from_slice(&dict_body);

    let max_key = dict_entries.len().saturating_sub(1) as u32;
    let bit_width = if max_key == 0 {
        0
    } else {
        (32 - max_key.leading_zeros()) as u8
    };
    let width_bytes = usize::from(bit_width.div_ceil(8));
    for keys in key_pages {
        let mut page_body = vec![bit_width];
        if bit_width > 0 {
            for &k in *keys {
                // RLE run of length 1: header = (1 << 1) | 0 = 2.
                page_body.push(2);
                page_body.extend_from_slice(&k.to_le_bytes()[..width_bytes]);
            }
        }
        let data_hdr = DataPageV1Header {
            uncompressed_size: page_body.len(),
            compressed_size: page_body.len(),
            crc: None,
            num_values: keys.len() as u32,
            encoding: Encoding::RLE_DICTIONARY,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        };
        encode_data_page_v1_header(&mut chunk, &data_hdr).unwrap();
        chunk.extend_from_slice(&page_body);
    }
    Bytes::from(chunk)
}

#[test]
fn raw_plain_dict_bytes_matches_reference_across_all_predicates() {
    use super::super::filter_bytes::pred::match_bytes_pred;
    use super::raw_bytes::{RawDictBytesMode, eval_raw_plain_dict_bytes};
    use crate::filter::compile::BytesPred;
    use crate::filter::pattern::{CompiledContains, LoweredLike, compile_like};

    // Empty dictionary returns an empty cache cleanly.
    let empty_cache = eval_raw_plain_dict_bytes(
        &[],
        0,
        &BytesPred::Eq(Bytes::from_static(b"Paris")),
        RawDictBytesMode::Utf8Strict,
        true,
    )
    .unwrap()
    .unwrap();
    assert_eq!(empty_cache.dict_len, 0);
    assert_eq!(empty_cache.match_count, 0);
    assert!(empty_cache.passes_null);

    // 305 entries (> 256 chunk boundary, non-multiple-of-64 tail), including
    // empty strings, 1-byte strings, UTF-8 multi-byte strings, long strings
    // >= 128 bytes (non-ASCII 4-byte length prefixes), and interior false
    // positive anchor occurrences.
    let long_a = format!("prefix-{}-suffix", "a".repeat(140));
    let long_b = format!("mid-{}Paris-tail-{}", "x".repeat(130), "y".repeat(20));
    let long_c = format!("{}-Paris", "z".repeat(200));
    let mut owned: Vec<String> = vec![
        String::new(),
        "a".into(),
        "P".into(),
        "Paris".into(),
        "Parisian".into(),
        "New Paris".into(),
        "New Paris Center".into(),
        "Par_is".into(),
        "ParXis".into(),
        "Par\u{00E9}is".into(),
        "\u{6771}\u{4EAC}Paris\u{90FD}".into(),
        "foo-Paris-bar-Paris-baz".into(),
        long_a,
        long_b,
        long_c,
    ];
    for i in owned.len()..305 {
        match i % 7 {
            0 => owned.push(format!("city_{i:04}_Paris")),
            1 => owned.push(format!("Paris_{i:04}")),
            2 => owned.push(format!("x_{i:04}_ar_y")),
            3 => owned.push(format!("entry_{i:04}_{}", "m".repeat(128 + (i % 19)))),
            4 => owned.push(format!("P{i}s")),
            5 => owned.push(format!("alpha_{i:04}")),
            _ => owned.push(format!("zeta_{i:04}_end")),
        }
    }
    let slices: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
    let body = encode_plain_byte_array_dict(&slices);

    let like_pred =
        |pat: &[u8], negated: bool| match compile_like(pat, None, negated, true).unwrap() {
            LoweredLike::General(like) => BytesPred::Like(std::sync::Arc::new(like)),
            other => panic!("expected LoweredLike::General for {pat:?}, got {other:?}"),
        };

    let preds = vec![
        BytesPred::Eq(Bytes::from_static(b"Paris")),
        BytesPred::NotEq(Bytes::from_static(b"Paris")),
        BytesPred::Eq(Bytes::from_static(b"")),
        BytesPred::NotEq(Bytes::from_static(b"")),
        BytesPred::Eq(Bytes::from_static(b"a")),
        BytesPred::NotEq(Bytes::from_static(b"a")),
        BytesPred::StartsWith(Bytes::from_static(b"Paris")),
        BytesPred::StartsWith(Bytes::from_static(b"P")),
        BytesPred::EndsWith(Bytes::from_static(b"Paris")),
        BytesPred::EndsWith(Bytes::from_static(b"s")),
        BytesPred::Contains(CompiledContains::new(Bytes::from_static(b"Paris"))),
        BytesPred::NotContains(CompiledContains::new(Bytes::from_static(b"Paris"))),
        BytesPred::Contains(CompiledContains::new(Bytes::from_static(b"P"))),
        BytesPred::NotContains(CompiledContains::new(Bytes::from_static(b"P"))),
        BytesPred::In(vec![
            Bytes::from_static(b""),
            Bytes::from_static(b"New Paris"),
            Bytes::from_static(b"Paris"),
        ]),
        BytesPred::NotIn(vec![Bytes::from_static(b""), Bytes::from_static(b"Paris")]),
        BytesPred::Range {
            lower: Some((Bytes::from_static(b"New Paris"), true)),
            upper: Some((Bytes::from_static(b"Parisian"), false)),
        },
        like_pred(b"%Paris%baz", false),
        like_pred(b"%Paris%baz", true),
        like_pred(b"Par_is", false),
        like_pred(b"Par_is", true),
        like_pred(b"_a_", false),
        like_pred(b"_a_", true),
    ];

    for mode in [
        RawDictBytesMode::Utf8Strict,
        RawDictBytesMode::Utf8Replace,
        RawDictBytesMode::Binary,
    ] {
        for null_matches in [false, true] {
            for pred in &preds {
                let got = eval_raw_plain_dict_bytes(&body, slices.len(), pred, mode, null_matches)
                    .unwrap()
                    .expect("valid UTF-8 must stay on raw path");
                let mut ref_bits = BitBufferBuilder::new(slices.len());
                for s in &slices {
                    ref_bits.append(match_bytes_pred(s, pred));
                }
                let expected = DictMaskCache::from_mask(&ref_bits.finish_bitmap(), null_matches);
                assert_eq!(
                    got.dict_len, expected.dict_len,
                    "pred={pred:?} mode={mode:?}"
                );
                assert_eq!(
                    got.match_count, expected.match_count,
                    "pred={pred:?} mode={mode:?}"
                );
                assert_eq!(
                    got.single_hit, expected.single_hit,
                    "pred={pred:?} mode={mode:?}"
                );
                assert_eq!(got.mask, expected.mask, "pred={pred:?} mode={mode:?}");
                assert_eq!(got.passes_null, expected.passes_null);
            }
        }
    }
}

#[test]
fn raw_plain_dict_bytes_utf8_strict_replace_and_truncation() {
    use super::raw_bytes::{RawDictBytesMode, eval_raw_plain_dict_bytes};
    use crate::filter::compile::BytesPred;

    let bad_entries: &[&[u8]] = &[b"ok", b"bad\xffutf8", b"Paris"];
    let bad_body = encode_plain_byte_array_dict(bad_entries);
    let anchored = BytesPred::Eq(Bytes::from_static(b"Paris"));
    let unanchored = BytesPred::In(vec![
        Bytes::from_static(b"ok"),
        Bytes::from_static(b"Paris"),
    ]);

    for pred in [&anchored, &unanchored] {
        assert!(
            eval_raw_plain_dict_bytes(&bad_body, 3, pred, RawDictBytesMode::Utf8Strict, false)
                .is_err(),
            "Utf8Strict must reject invalid UTF-8 for {pred:?}"
        );
        assert!(
            eval_raw_plain_dict_bytes(&bad_body, 3, pred, RawDictBytesMode::Utf8Replace, false)
                .unwrap()
                .is_none(),
            "Utf8Replace must request lossy fallback for {pred:?}"
        );
        let bin = eval_raw_plain_dict_bytes(&bad_body, 3, pred, RawDictBytesMode::Binary, false)
            .unwrap()
            .unwrap();
        assert!(bin.matches_key(2));
    }

    // Invalid UTF-8 before a truncated trailing entry must report UTF-8 error
    // under Utf8Strict.
    let mut bad_then_trunc = encode_plain_byte_array_dict(&[b"bad\xffutf8"]);
    bad_then_trunc.extend_from_slice(&100u32.to_le_bytes());
    bad_then_trunc.extend_from_slice(b"short");
    let err = eval_raw_plain_dict_bytes(
        &bad_then_trunc,
        2,
        &anchored,
        RawDictBytesMode::Utf8Strict,
        false,
    )
    .unwrap_err();
    assert!(
        !matches!(err.kind(), par1_format::errors::ParquetErrorKind::EOF(_)),
        "invalid UTF-8 precedes truncation; got {err:?}"
    );

    // Valid prefix followed by truncated length header or truncated payload
    // must return EOF without panicking.
    let mut trunc_hdr = encode_plain_byte_array_dict(&[b"Paris"]);
    trunc_hdr.extend_from_slice(&[1, 2]);
    assert!(matches!(
        (eval_raw_plain_dict_bytes(
            &trunc_hdr,
            2,
            &anchored,
            RawDictBytesMode::Utf8Strict,
            false
        ))
        .as_ref()
        .map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::EOF(_))
    ));

    let mut trunc_payload = encode_plain_byte_array_dict(&[b"Paris"]);
    trunc_payload.extend_from_slice(&10u32.to_le_bytes());
    trunc_payload.extend_from_slice(b"abc");
    assert!(matches!(
        (eval_raw_plain_dict_bytes(
            &trunc_payload,
            2,
            &anchored,
            RawDictBytesMode::Binary,
            false
        ))
        .as_ref()
        .map_err(|e| e.kind()),
        Err(par1_format::errors::ParquetErrorKind::EOF(_))
    ));

    // Untrusted huge `dict_len` on a tiny body must fail before allocating
    // the dictionary mask, preserving UTF-8-before-EOF precedence under
    // Utf8Strict and returning EOF otherwise.
    let huge_dict_len = 1usize << 30;
    let tiny_bad = encode_plain_byte_array_dict(&[b"bad\xff"]);
    let err = eval_raw_plain_dict_bytes(
        &tiny_bad,
        huge_dict_len,
        &anchored,
        RawDictBytesMode::Utf8Strict,
        false,
    )
    .unwrap_err();
    assert!(
        !matches!(err.kind(), par1_format::errors::ParquetErrorKind::EOF(_)),
        "Utf8Strict must report invalid UTF-8 before EOF on huge dict_len; got {err:?}"
    );
    for mode in [RawDictBytesMode::Utf8Replace, RawDictBytesMode::Binary] {
        assert!(matches!(
            (eval_raw_plain_dict_bytes(&tiny_bad, huge_dict_len, &anchored, mode, false))
                .as_ref()
                .map_err(|e| e.kind()),
            Err(par1_format::errors::ParquetErrorKind::EOF(_))
        ));
    }

    let tiny_ok = encode_plain_byte_array_dict(&[b"ok"]);
    for mode in [
        RawDictBytesMode::Utf8Strict,
        RawDictBytesMode::Utf8Replace,
        RawDictBytesMode::Binary,
    ] {
        assert!(matches!(
            (eval_raw_plain_dict_bytes(&tiny_ok, huge_dict_len, &anchored, mode, false))
                .as_ref()
                .map_err(|e| e.kind()),
            Err(par1_format::errors::ParquetErrorKind::EOF(_))
        ));
    }
}

#[test]
fn eval_dict_filter_raw_bytes_skips_array_bypasses_large_dict_guard_and_lazily_materializes() {
    use super::raw_bytes::RawDictBytesMode;
    use crate::filter::compile::BytesPred;
    use crate::value::bytes::Views;

    // 20_005 distinct strings (>= 20_000 threshold) with only 16 active rows
    // (<= 1024 threshold): raw byte evaluation must bypass the guard, avoid
    // materializing `DictFilterState.array`, and never invoke the fallback `eval`.
    let owned: Vec<String> = (0..20_005).map(|i| format!("place_{i:05}")).collect();
    let slices: Vec<&[u8]> = owned.iter().map(String::as_bytes).collect();
    let page_keys: Vec<u32> = (0..32)
        .map(|i| if i % 5 == 0 { 12_345 } else { i })
        .collect();
    let chunk = build_rle_dict_byte_chunk(&slices, &[&page_keys]);

    let make_leaf = || {
        let pages = Pages::new(chunk.clone(), 0, 32, None, 16 << 20, false);
        FlatLeaf::new(pages, 32, 0, Views::new(true))
    };

    let pred1 = BytesPred::Eq(Bytes::from_static(b"place_12345"));
    let pred2 = BytesPred::StartsWith(Bytes::from_static(b"place_1234"));
    let key1 = DictCacheKey {
        filter_id: 1,
        target_type: IrType::Utf8View,
    };
    let key2 = DictCacheKey {
        filter_id: 2,
        target_type: IrType::Utf8View,
    };
    let key3 = DictCacheKey {
        filter_id: 3,
        target_type: IrType::Utf8View,
    };
    let mut never_eval = |_: &IrColumn| -> Result<Bitmap> {
        panic!("raw-bytes path must not invoke materialized eval closure");
    };

    // Tiny budget still falls back cleanly.
    let mut tiny_budget = make_leaf();
    assert!(matches!(
        tiny_budget
            .filter_dict_rows(
                &WindowSelection::All(16),
                DictFilterMode::Consume,
                &key1,
                false,
                16,
                Some((&pred1, RawDictBytesMode::Utf8Strict)),
                &mut never_eval,
            )
            .unwrap(),
        FilterStep::Fallback
    ));

    // Normal budget evaluates 16 active rows on 20_005-entry dictionary without
    // building `array`.
    let mut leaf = make_leaf();
    let out1 = leaf
        .filter_dict_rows(
            &WindowSelection::All(16),
            DictFilterMode::Consume,
            &key1,
            false,
            16 << 20,
            Some((&pred1, RawDictBytesMode::Utf8Strict)),
            &mut never_eval,
        )
        .unwrap();
    let FilterStep::Consumed(mask1) = out1 else {
        panic!("expected Evaluated on large raw-bytes dictionary");
    };
    assert_eq!(mask1.len(), 16);
    assert_eq!(mask1.count_set(), 4); // rows 0, 5, 10, 15
    let state = leaf.dictionary.filter.as_ref().unwrap();
    assert!(state.array.is_none(), "must not materialize IrColumn");
    assert_eq!(state.cache.len(), 1);

    // Second raw predicate on the same chunk also keeps `array == None`.
    let out2 = leaf
        .filter_dict_rows(
            &WindowSelection::All(16),
            DictFilterMode::Consume,
            &key2,
            false,
            16 << 20,
            Some((&pred2, RawDictBytesMode::Utf8Strict)),
            &mut never_eval,
        )
        .unwrap();
    let FilterStep::Consumed(mask2) = out2 else {
        panic!("expected Evaluated for second raw-bytes predicate");
    };
    assert_eq!(mask2.len(), 16);
    assert_eq!(mask2.count_set(), 3); // rows 20, 25, 30
    let state = leaf.dictionary.filter.as_ref().unwrap();
    assert!(
        state.array.is_none(),
        "second raw predicate must keep array None"
    );
    assert_eq!(state.cache.len(), 2);

    // A subsequent non-raw filter on a smaller dictionary lazily materializes
    // `DictFilterState.array` from the retained body.
    let small_slices = &slices[..64];
    let small_keys: Vec<u32> = (0..16).collect();
    let small_chunk = build_rle_dict_byte_chunk(small_slices, &[&small_keys]);
    let mut small_leaf = FlatLeaf::new(
        Pages::new(small_chunk, 0, 16, None, 4 << 20, false),
        16,
        0,
        Views::new(true),
    );
    let pred_small = BytesPred::Eq(Bytes::from_static(b"place_00003"));
    let _ = small_leaf
        .filter_dict_rows(
            &WindowSelection::All(8),
            DictFilterMode::Consume,
            &key1,
            false,
            4 << 20,
            Some((&pred_small, RawDictBytesMode::Utf8Strict)),
            &mut never_eval,
        )
        .unwrap();
    assert!(
        small_leaf
            .dictionary
            .filter
            .as_ref()
            .unwrap()
            .array
            .is_none()
    );

    let eval_calls = Cell::new(0usize);
    let out3 = small_leaf
        .filter_dict_rows(
            &WindowSelection::All(8),
            DictFilterMode::Consume,
            &key3,
            false,
            4 << 20,
            None,
            &mut |dict| {
                eval_calls.set(eval_calls.get() + 1);
                let mut b = BitBufferBuilder::new(dict.len());
                for i in 0..dict.len() {
                    b.append(i == 10);
                }
                Ok(b.finish_bitmap())
            },
        )
        .unwrap();
    let FilterStep::Consumed(mask3) = out3 else {
        panic!("expected Evaluated after lazy materialization");
    };
    assert_eq!(eval_calls.get(), 1);
    assert_eq!(mask3.count_set(), 1);
    assert!(mask3.mask().is_valid(2)); // global row 10 is index 2 in second window
    assert!(
        small_leaf
            .dictionary
            .filter
            .as_ref()
            .unwrap()
            .array
            .is_some()
    );
}

#[test]
fn eval_dict_filter_raw_bytes_utf8_replace_falls_back_to_lossy_match() {
    use super::raw_bytes::RawDictBytesMode;
    use crate::filter::compile::BytesPred;
    use crate::value::bytes::LossyViews;

    let dict_entries: &[&[u8]] = &[b"good", b"bad\xffval", b"other"];
    let keys = [0u32, 1, 2, 1, 0, 1];
    let chunk = build_rle_dict_byte_chunk(dict_entries, &[&keys]);
    let mut leaf = FlatLeaf::new(
        Pages::new(chunk, 0, keys.len() as u64, None, 4 << 20, false),
        keys.len() as u64,
        0,
        LossyViews::new(),
    );

    let target = "bad\u{FFFD}val";
    let pred = BytesPred::Eq(Bytes::copy_from_slice(target.as_bytes()));
    let key = DictCacheKey {
        filter_id: 9,
        target_type: IrType::Utf8View,
    };
    let out = leaf
        .filter_dict_rows(
            &WindowSelection::All(keys.len()),
            DictFilterMode::Consume,
            &key,
            false,
            4 << 20,
            Some((&pred, RawDictBytesMode::Utf8Replace)),
            &mut |dict| {
                let (views, buffers) = match dict.data() {
                    IrData::BinaryView(leaf) => (leaf.as_slice(), leaf.buffers()),
                    IrData::Utf8View(leaf) => (leaf.as_slice(), leaf.buffers()),
                    _ => panic!("expected View dictionary column"),
                };
                let mut b = BitBufferBuilder::new(dict.len());
                for &v in views {
                    let len = (v as u32) as usize;
                    if len <= 12 {
                        let raw = v.to_le_bytes();
                        b.append(&raw[4..4 + len] == target.as_bytes());
                    } else {
                        let buf_idx = ((v >> 64) as u32) as usize;
                        let off = ((v >> 96) as u32) as usize;
                        b.append(&buffers[buf_idx].as_bytes()[off..off + len] == target.as_bytes());
                    }
                }
                Ok(b.finish_bitmap())
            },
        )
        .unwrap();
    let FilterStep::Consumed(mask) = out else {
        panic!("expected Evaluated via lossy fallback");
    };
    let got: Vec<bool> = (0..keys.len()).map(|i| mask.mask().is_valid(i)).collect();
    assert_eq!(got, vec![false, true, false, true, false, true]);
    assert!(leaf.dictionary.filter.as_ref().unwrap().array.is_some());
}
