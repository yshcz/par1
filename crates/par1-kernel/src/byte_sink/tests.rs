use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::bit::WordMask;
use par1_ir::buffer::{IrBuf, SliceBatch};
use par1_ir::values::{BinaryValues, BinaryViews, Utf8Values, Utf8Views};

use crate::byte_sink::{
    ArenaPool, ArenaRelease, BoundSlice, CompactAction, OffsetLeaf, OffsetSink, SliceRef, ViewLeaf,
    ViewSink, compact_views, seal_packed_with_pool, with_pool_slabs,
};
use crate::delta::{
    DeltaByteArrayDecoder, DeltaByteArrayEncoder, DeltaLayout, DeltaLengthDecoder,
    DeltaLengthEncoder,
};
use crate::dict::gather::{
    decode_dict_bytes, decode_dict_bytes_into, decode_dict_views, decode_dict_views_into,
    decode_dict_views_spaced_into, select_dict_views_dense_mask, select_dict_views_dense_mask_into,
};
use crate::plain::decode_bytes::{
    decode_offset_dictionary, decode_offsets, decode_offsets_into, decode_view_dictionary,
    decode_views_into, decode_views_into_section, decode_views_long,
};
use crate::rle::{HybridDecoder, encode_hybrid};

struct TestRelease(Arc<AtomicUsize>);

impl ArenaRelease for TestRelease {
    fn release(self, _buf: Vec<u8>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

struct TestPool {
    slab_cap: usize,
    releases: Arc<AtomicUsize>,
    unused_releases: AtomicUsize,
}

impl TestPool {
    fn new(slab_cap: usize) -> Self {
        Self {
            slab_cap,
            releases: Arc::new(AtomicUsize::new(0)),
            unused_releases: AtomicUsize::new(0),
        }
    }
}

impl ArenaPool for TestPool {
    type Releaser = TestRelease;

    fn acquire(&self, min_cap: usize, est: usize) -> Result<Vec<u8>> {
        Ok(Vec::with_capacity(min_cap.max(est).max(self.slab_cap)))
    }

    fn acquire_trimmed(&self, len: usize, cap: usize) -> Option<Vec<u8>> {
        (cap > len.saturating_mul(2).max(64)).then(|| Vec::with_capacity(len))
    }

    fn release_hook(&self, _len: usize, _cap: usize) -> Option<Self::Releaser> {
        Some(TestRelease(Arc::clone(&self.releases)))
    }

    fn release_unused(&self, _buf: Vec<u8>) {
        self.unused_releases.fetch_add(1, Ordering::Relaxed);
    }
}

fn encode_plain(values: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for v in values {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        out.extend_from_slice(v);
    }
    out
}

fn encode_delta_length(values: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = DeltaLengthEncoder::new(DeltaLayout::default_for::<i32>());
    enc.begin(values.len());
    enc.put_lengths_slices(&mut out, values.iter().copied())
        .unwrap();
    enc.put_bytes_slices(&mut out, values.iter().copied())
        .unwrap();
    enc.finish(&mut out).unwrap();
    out
}

fn encode_delta_bytes(values: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = DeltaByteArrayEncoder::new(DeltaLayout::default_for::<i32>());
    enc.begin(values.len());
    enc.put_slices(&mut out, values.iter().copied()).unwrap();
    enc.finish(&mut out).unwrap();
    out
}

fn collect_view_leaf(leaf: ViewLeaf, expect_utf8: bool) -> Vec<Vec<u8>> {
    match leaf {
        ViewLeaf::Utf8(v) => {
            assert!(expect_utf8);
            let verified = Utf8Views::try_new(
                v.views_buffer().clone(),
                v.buffers().to_vec().into_boxed_slice(),
                v.offset(),
                v.len(),
            )
            .expect("ViewSink produced invalid Utf8Views");
            (0..verified.len())
                .map(|i| verified.value(i).as_bytes().to_vec())
                .collect()
        }
        ViewLeaf::Binary(v) => {
            assert!(!expect_utf8);
            let verified = BinaryViews::try_new(
                v.views_buffer().clone(),
                v.buffers().to_vec().into_boxed_slice(),
                v.offset(),
                v.len(),
            )
            .expect("ViewSink produced invalid BinaryViews");
            (0..verified.len())
                .map(|i| verified.value(i).to_vec())
                .collect()
        }
    }
}

fn collect_offset_leaf(leaf: OffsetLeaf<i32>, expect_utf8: bool) -> Vec<Vec<u8>> {
    match leaf {
        OffsetLeaf::Utf8(v) => {
            assert!(expect_utf8);
            let (offsets, values) = v.into_parts();
            let verified =
                Utf8Values::try_new(offsets, values).expect("OffsetSink produced invalid Utf8");
            (0..verified.len())
                .map(|i| verified.value(i).as_bytes().to_vec())
                .collect()
        }
        OffsetLeaf::Binary(v) => {
            assert!(!expect_utf8);
            let (offsets, values) = v.into_parts();
            let verified =
                BinaryValues::try_new(offsets, values).expect("OffsetSink produced invalid Binary");
            (0..verified.len())
                .map(|i| verified.value(i).to_vec())
                .collect()
        }
    }
}

#[test]
fn plain_offsets_and_views_into_match_legacy_and_error_precedence() {
    let mut samples: Vec<String> = Vec::new();
    // 32 equal-width inline values (len = 8)
    for i in 0..32 {
        samples.push(format!("inln{i:04}"));
    }
    // 32 equal-width long values (len = 24)
    for i in 0..32 {
        samples.push(format!("fixed-long-payload-{i:05}"));
    }
    // Variable lengths including empty, inline, non-ASCII, and >= 128 bytes
    samples.push(String::new());
    samples.push("é".to_string());
    samples.push("🚀".repeat(5));
    samples.push("a".repeat(200));
    samples.push("日本語テスト文字列長いペイロード".to_string());
    let refs: Vec<&[u8]> = samples.iter().map(String::as_bytes).collect();
    let encoded = encode_plain(&refs);

    // Offset parity
    let mut legacy_off = Vec::<i32>::new();
    let mut legacy_val = Vec::new();
    let legacy_taken = decode_offsets(
        &encoded,
        refs.len(),
        true,
        usize::MAX,
        &mut legacy_off,
        &mut legacy_val,
    )
    .unwrap();
    let mut osink = OffsetSink::<i32>::new(true);
    let new_taken = decode_offsets_into(&encoded, refs.len(), usize::MAX, &mut osink).unwrap();
    assert_eq!(new_taken, legacy_taken);
    let got_off = collect_offset_leaf(osink.finish(true).unwrap(), true);
    let expected: Vec<Vec<u8>> = refs.iter().map(|s| s.to_vec()).collect();
    assert_eq!(got_off, expected);

    // View parity + deferred slot registration when all inline
    let page = IrBuf::from_vec(encoded.clone());
    let mut legacy_views = Vec::new();
    let (legacy_bytes, legacy_long) =
        decode_views_long(page.bytes(), refs.len(), true, 0, 0, &mut legacy_views).unwrap();
    assert!(legacy_long);

    let mut vsink = ViewSink::new(true);
    let (new_bytes, slot) = decode_views_into(
        page.bytes(),
        0,
        page.len(),
        refs.len(),
        None,
        || page.clone(),
        &mut vsink,
    )
    .unwrap();
    assert_eq!(new_bytes, legacy_bytes);
    assert_eq!(slot, Some(0));
    assert_eq!(vsink.views(), &legacy_views);
    assert_eq!(
        collect_view_leaf(vsink.finish(true).unwrap(), true),
        expected
    );

    // Inline-only page does not invoke make_buf or register a slot
    let inline_only = encode_plain(&[b"short", b"ok", b""]);
    let inline_buf = IrBuf::from_vec(inline_only);
    let mut inline_sink = ViewSink::new(true);
    let (_, slot) = decode_views_into(
        inline_buf.bytes(),
        0,
        inline_buf.len(),
        3,
        None,
        || panic!("inline-only decode must not retain page buffer"),
        &mut inline_sink,
    )
    .unwrap();
    assert_eq!(slot, None);
    assert_eq!(inline_sink.slots_len(), 0);
    assert_eq!(
        collect_view_leaf(inline_sink.finish(false).unwrap(), true),
        vec![b"short".to_vec(), b"ok".to_vec(), b"".to_vec()]
    );

    // UTF-8 error precedes truncation EOF on both sinks and rolls back cleanly
    let mut bad_trunc = encode_plain(&[b"good-prefix-value", b"\xff\xfe\xfd"]);
    bad_trunc.extend_from_slice(&100u32.to_le_bytes());
    let mut os = OffsetSink::<i32>::new(true);
    os.push_str("kept", usize::MAX).unwrap();
    let err = decode_offsets_into(&bad_trunc, 5, usize::MAX, &mut os).unwrap_err();
    assert!(err.to_string().contains("invalid UTF-8"), "got: {err}");
    assert_eq!(os.len(), 1);

    let bad_buf = IrBuf::from_vec(bad_trunc);
    let mut vs = ViewSink::new(true);
    vs.push_null().unwrap();
    let err = decode_views_into(
        bad_buf.bytes(),
        0,
        bad_buf.len(),
        5,
        None,
        || bad_buf.clone(),
        &mut vs,
    )
    .unwrap_err();
    assert!(err.to_string().contains("invalid UTF-8"), "got: {err}");
    assert_eq!(vs.len(), 1);
    assert_eq!(vs.slots_len(), 0);
}

#[test]
fn delta_length_and_byte_array_into_match_legacy_and_rollback() {
    let vals: Vec<&[u8]> = vec![
        b"",
        b"alpha",
        b"alpha-beta-gamma-long",
        b"alpha-beta-delta-long",
        "café-long-utf8-string".as_bytes(),
        "café".as_bytes(),
    ];
    let expected: Vec<Vec<u8>> = vals.iter().map(|s| s.to_vec()).collect();

    // DELTA_LENGTH_BYTE_ARRAY
    let dl_raw = encode_delta_length(&vals);
    let dl_buf = IrBuf::from_vec(dl_raw.clone());
    let mut dl_off = DeltaLengthDecoder::try_new(&dl_raw).unwrap();
    let mut osink = OffsetSink::<i32>::new(true);
    let n = dl_off
        .as_bound()
        .decode_offsets_into(vals.len(), usize::MAX, &mut osink)
        .unwrap();
    assert_eq!(n, vals.len());
    assert_eq!(
        collect_offset_leaf(osink.finish(false).unwrap(), true),
        expected
    );

    let mut dl_view = DeltaLengthDecoder::try_new(dl_buf.bytes()).unwrap();
    let mut vsink = ViewSink::new(true);
    let slot = dl_view
        .as_bound()
        .decode_views_into(
            dl_buf.bytes(),
            0,
            vals.len(),
            None,
            || dl_buf.clone(),
            &mut vsink,
        )
        .unwrap();
    assert_eq!(slot, Some(0));
    assert_eq!(
        collect_view_leaf(vsink.finish(false).unwrap(), true),
        expected
    );

    // Split multi-byte char across adjacent DELTA_LENGTH values rejected
    let split = encode_delta_length(&[&[0xC3], &[0xA9]]);
    let split_buf = IrBuf::from_vec(split);
    let mut dl_bad = DeltaLengthDecoder::try_new(split_buf.bytes()).unwrap();
    let mut vs_bad = ViewSink::new(true);
    let err = dl_bad
        .as_bound()
        .decode_views_into(
            split_buf.bytes(),
            0,
            2,
            None,
            || split_buf.clone(),
            &mut vs_bad,
        )
        .unwrap_err();
    assert!(err.to_string().contains("UTF-8"));
    assert_eq!(vs_bad.len(), 0);
    assert_eq!(dl_bad.len(), 2);

    // DELTA_BYTE_ARRAY with max_built cap and error rollback preserving prev
    let dba_raw = encode_delta_bytes(&vals);
    let mut dba_off = DeltaByteArrayDecoder::try_new(&dba_raw).unwrap();
    let mut os = OffsetSink::<i32>::new(true);
    let mut total = 0;
    while total < vals.len() {
        let taken = dba_off
            .as_bound()
            .decode_offsets_into(vals.len() - total, 25, &mut os)
            .unwrap();
        assert!(taken > 0);
        total += taken;
    }
    assert_eq!(
        collect_offset_leaf(os.finish(false).unwrap(), true),
        expected
    );

    let mut dba_view = DeltaByteArrayDecoder::try_new(&dba_raw).unwrap();
    let mut vs = ViewSink::new(true);
    let taken1 = dba_view
        .as_bound()
        .decode_views_into(vals.len(), 30, &mut vs)
        .unwrap();
    assert!(taken1 > 0 && taken1 < vals.len());
    let mut rest_vs = ViewSink::new(true);
    let taken2 = dba_view
        .as_bound()
        .decode_views_into(vals.len() - taken1, usize::MAX, &mut rest_vs)
        .unwrap();
    assert_eq!(taken1 + taken2, vals.len());
    let mut combined = collect_view_leaf(vs.finish(false).unwrap(), true);
    combined.extend(collect_view_leaf(rest_vs.finish(false).unwrap(), true));
    assert_eq!(combined, expected);

    // Invalid UTF-8 in DELTA_BYTE_ARRAY rolls back both decoder and sink
    let bad_dba = encode_delta_bytes(&[b"valid-long-entry-0123", b"valid-long-entry-\xff"]);
    let mut dba_err = DeltaByteArrayDecoder::try_new(&bad_dba).unwrap();
    let mut vs_err = ViewSink::new(true);
    vs_err.push_null().unwrap();
    assert!(
        dba_err
            .as_bound()
            .decode_views_into(2, usize::MAX, &mut vs_err)
            .is_err()
    );
    assert_eq!(vs_err.len(), 1);
    assert_eq!(dba_err.len(), 2);
}

#[test]
#[should_panic(expected = "does not alias page buffer")]
fn delta_length_decode_views_into_rejects_unrelated_buffer() {
    let raw = encode_delta_length(&[b"0123456789abcdef"]);
    let other = IrBuf::from_vec(vec![0u8; raw.len() + 16]);
    let mut dec = DeltaLengthDecoder::try_new(&raw).unwrap();
    let mut sink = ViewSink::new(true);
    let _ =
        dec.as_bound()
            .decode_views_into(other.bytes(), 0, 1, None, || other.clone(), &mut sink);
}

#[test]
fn dict_bytes_and_views_into_match_legacy_across_widths_and_shifts() {
    // Equal-width widths 2, 4, 8, 12, 16, 32 plus variable-length
    for width in [2usize, 4, 8, 12, 16, 32] {
        let entries: Vec<String> = (0..12u8)
            .map(|i| {
                let mut s = format!("{i:02}");
                while s.len() < width {
                    s.push((b'a' + (i % 26)) as char);
                }
                s.truncate(width);
                s
            })
            .collect();
        let refs: Vec<&[u8]> = entries.iter().map(String::as_bytes).collect();
        let plain = encode_plain(&refs);
        let dict = decode_offset_dictionary(&plain, refs.len(), true).unwrap();
        let keys: Vec<u32> = (0..96u32)
            .map(|i| (i * 5 + 1) % refs.len() as u32)
            .collect();
        let mut rle_buf = Vec::new();
        encode_hybrid(&keys, 4, &mut rle_buf).unwrap();

        let mut leg_off = Vec::<i32>::new();
        let mut leg_val = Vec::new();
        let mut h1 = HybridDecoder::new(&rle_buf, 4).unwrap();
        let leg_n = decode_dict_bytes(
            &mut h1.as_bound(),
            &dict,
            keys.len(),
            usize::MAX,
            &mut leg_off,
            &mut leg_val,
        )
        .unwrap();

        let mut h2 = HybridDecoder::new(&rle_buf, 4).unwrap();
        let mut osink = OffsetSink::<i32>::new(true);
        let new_n = decode_dict_bytes_into(
            &mut h2.as_bound(),
            &dict,
            keys.len(),
            usize::MAX,
            &mut osink,
        )
        .unwrap();
        assert_eq!(new_n, leg_n);
        let got = collect_offset_leaf(osink.finish(false).unwrap(), true);
        let expected: Vec<Vec<u8>> = keys.iter().map(|&k| refs[k as usize].to_vec()).collect();
        assert_eq!(got, expected);
    }

    // Variable-width views: direct (slot 0) AND shifted (slot 1 after pre-existing slot)
    let dict_vals: Vec<&[u8]> = vec![
        b"",
        b"short",
        b"long-dictionary-entry-alpha",
        "long-utf8-日本語-dictionary-entry".as_bytes(),
    ];
    let dict_page = IrBuf::from_vec(encode_plain(&dict_vals));
    let vdict = decode_view_dictionary(dict_page, dict_vals.len(), true).unwrap();
    let keys: Vec<u32> = (0..80u32).map(|i| i % 4).collect();
    let mut rle = Vec::new();
    encode_hybrid(&keys, 2, &mut rle).unwrap();

    // Direct (base == 0)
    let mut h_leg = HybridDecoder::new(&rle, 2).unwrap();
    let mut leg_views = Vec::new();
    decode_dict_views(&mut h_leg.as_bound(), &vdict, 0, keys.len(), &mut leg_views).unwrap();
    let mut vs = ViewSink::new(true);
    let mut h_new = HybridDecoder::new(&rle, 2).unwrap();
    let base0 =
        decode_dict_views_into(&mut h_new.as_bound(), &vdict, keys.len(), None, &mut vs).unwrap();
    assert_eq!(base0, 0);
    assert_eq!(vs.views(), &leg_views);
    let expected: Vec<Vec<u8>> = keys
        .iter()
        .map(|&k| dict_vals[k as usize].to_vec())
        .collect();
    assert_eq!(collect_view_leaf(vs.finish(false).unwrap(), true), expected);

    // Shifted (pre-register a slot via push_slice_str so dict lands at base == 1)
    let pre = IrBuf::from_vec(b"pre-existing-long-buffer-value".to_vec());
    let mut vs_shifted = ViewSink::new(true);
    vs_shifted
        .push_slice_str(
            SliceRef {
                buf: pre.bytes(),
                abs_off: 0,
                slot_hint: None,
            },
            std::str::from_utf8(pre.bytes()).unwrap(),
            || pre.clone(),
            |_| ParquetError::general("overflow"),
        )
        .unwrap();
    let mut h_s1 = HybridDecoder::new(&rle, 2).unwrap();
    let base1 = decode_dict_views_into(
        &mut h_s1.as_bound(),
        &vdict,
        keys.len(),
        None,
        &mut vs_shifted,
    )
    .unwrap();
    assert_eq!(base1, 1);
    // Second call with cached_base reuses slot 1
    let mut h_s2 = HybridDecoder::new(&rle, 2).unwrap();
    let base1_again = decode_dict_views_into(
        &mut h_s2.as_bound(),
        &vdict,
        keys.len(),
        Some(base1),
        &mut vs_shifted,
    )
    .unwrap();
    assert_eq!(base1_again, 1);
    assert_eq!(vs_shifted.slots_len(), 2);

    // Spaced decode + dense mask selection into shifted sink
    let mask_bytes = [0b1010_0101u8; 2];
    let validity = BitSlice::try_new(&mask_bytes, 0, 16).unwrap();
    let mut h_sp = HybridDecoder::new(&rle, 2).unwrap();
    let base_sp = decode_dict_views_spaced_into(
        &mut h_sp.as_bound(),
        &vdict,
        &validity,
        Some(base1),
        &mut vs_shifted,
    )
    .unwrap();
    assert_eq!(base_sp, 1);

    let sel_words = [0xAAAA_5555_1234_5678u64, 0x0000_FFFFu64];
    let sel_mask = WordMask::try_new(&sel_words, 0, keys.len()).unwrap();
    let mut h_sel_leg = HybridDecoder::new(&rle, 2).unwrap();
    let mut leg_sel = Vec::new();
    let leg_sel_n =
        select_dict_views_dense_mask(&mut h_sel_leg.as_bound(), &vdict, 1, sel_mask, &mut leg_sel)
            .unwrap();
    let mut h_sel_new = HybridDecoder::new(&rle, 2).unwrap();
    let before = vs_shifted.len();
    let (new_sel_n, base_sel) = select_dict_views_dense_mask_into(
        &mut h_sel_new.as_bound(),
        &vdict,
        sel_mask,
        Some(base1),
        &mut vs_shifted,
    )
    .unwrap();
    assert_eq!(base_sel, 1);
    assert_eq!(new_sel_n, leg_sel_n);
    assert_eq!(&vs_shifted.views()[before..], &leg_sel);

    let all = collect_view_leaf(vs_shifted.finish(true).unwrap(), true);
    assert_eq!(all[0], b"pre-existing-long-buffer-value");
    assert_eq!(&all[1..1 + keys.len()], &expected);
}

#[test]
#[should_panic(expected = "non-UTF-8 OffsetDictionary used with UTF-8 OffsetSink")]
fn non_utf8_offset_dict_rejected_on_utf8_sink() {
    let bad = encode_plain(&[b"\xff\xfe"]);
    let dict = decode_offset_dictionary(&bad, 1, false).unwrap();
    let mut sink = OffsetSink::<i32>::new(true);
    let _ = sink.dict_sink(&dict);
}

#[test]
#[should_panic(expected = "non-UTF-8 ViewDictionary used with UTF-8 ViewSink")]
fn non_utf8_view_dict_rejected_on_utf8_sink() {
    let bad = IrBuf::from_vec(encode_plain(&[
        b"\xff\xfe\xfd\xfc\xfb\xfa\xf9\xf8\xf7\xf6\xf5\xf4\xf3",
    ]));
    let dict = decode_view_dictionary(bad, 1, false).unwrap();
    let mut sink = ViewSink::new(true);
    let _ = sink.with_dict_sink(&dict, None, |_| Ok(()));
}

#[test]
fn truncate_inside_transaction_rolls_back_to_empty_valid_sink() {
    let mut sink = ViewSink::new(true);
    let pool = TestPool::new(64);
    with_pool_slabs(&pool, 64, |slabs| {
        sink.push_packed_str("aa", slabs).unwrap();
        sink.push_packed_str("bb", slabs).unwrap();
    });
    let err: Result<()> = sink.try_transaction(|s| {
        s.truncate_to(0);
        assert!(
            s.push_built_str("long-built-value-referencing-slot-0", usize::MAX, |_| {
                ParquetError::general("overflow")
            })?
        );
        Err(ParquetError::general("abort"))
    });
    assert!(err.is_err());
    assert_eq!(sink.len(), 0);
    assert_eq!(sink.slots_len(), 0);
    // Must remain 100% valid and never produce dangling slot indices on finish.
    assert!(collect_view_leaf(sink.finish(true).unwrap(), true).is_empty());
}

#[test]
fn packed_batch_compact_views_scatter_and_spread_preserve_invariants() {
    let pool = TestPool::new(64);
    let mut sink = ViewSink::new(true);

    // push_packed_batch: inline + long ASCII + valid UTF-8 + invalid UTF-8 rollback
    let mut batch = SliceBatch::<12, 8>::new();
    batch.push(b"short");
    batch.push(b"long-ascii-packed-batch-item");
    batch.push("long-utf8-éééé-packed-batch".as_bytes());
    with_pool_slabs(&pool, 64, |slabs| {
        sink.push_packed_batch(&batch, slabs).unwrap();
    });
    assert_eq!(sink.len(), 3);

    let mut bad_batch = SliceBatch::<12, 4>::new();
    bad_batch.push(b"valid-long-item-123456");
    bad_batch.push(b"invalid-\xff-long-item-123456");
    let res = with_pool_slabs(&pool, 64, |slabs| sink.push_packed_batch(&bad_batch, slabs));
    assert!(res.is_err());
    assert_eq!(sink.len(), 3);

    // Seal packed arena, register two extra page buffers, compact with Keep/Span/Pack/Drop
    seal_packed_with_pool(&mut sink, &pool);
    let page1 = IrBuf::from_vec(b"XXXXkept-span-value-01234YYYY".to_vec());
    let page2 = IrBuf::from_vec(b"repacked-into-slab-value-9999".to_vec());
    let unused = IrBuf::from_vec(b"unused-buffer-for-drop-action".to_vec());
    sink.push_slice_str(
        SliceRef {
            buf: page1.bytes(),
            abs_off: 4,
            slot_hint: None,
        },
        std::str::from_utf8(&page1.bytes()[4..25]).unwrap(),
        || page1.clone(),
        |_| ParquetError::general("ovf"),
    )
    .unwrap();
    sink.push_slice_str(
        SliceRef {
            buf: page2.bytes(),
            abs_off: 0,
            slot_hint: None,
        },
        std::str::from_utf8(page2.bytes()).unwrap(),
        || page2.clone(),
        |_| ParquetError::general("ovf"),
    )
    .unwrap();
    // Register then truncate away a view referencing `unused` so `unused` has 0 live refs.
    let pre_len = sink.len();
    sink.push_slice_str(
        SliceRef {
            buf: unused.bytes(),
            abs_off: 0,
            slot_hint: None,
        },
        std::str::from_utf8(unused.bytes()).unwrap(),
        || unused.clone(),
        |_| ParquetError::general("ovf"),
    )
    .unwrap();
    sink.truncate_to(pre_len);
    assert_eq!(sink.slots_len(), 4);

    let sources = compact_views(
        &mut sink,
        &[
            CompactAction::Keep,
            CompactAction::Span { start: 4, end: 25 },
            CompactAction::Pack,
            CompactAction::Drop,
        ],
        64,
        &pool,
        |len, _| Ok(Vec::with_capacity(len)),
        |cap| Ok(Vec::with_capacity(cap)),
    )
    .unwrap();
    assert_eq!(sources, vec![Some(0), Some(1), None]);

    // Spread in place + scatter
    let spread_start = sink.len();
    with_pool_slabs(&pool, 64, |slabs| {
        sink.push_packed_str("dense-a-long-value", slabs).unwrap();
        sink.push_packed_str("dense-b", slabs).unwrap();
    });
    let vbits = [0b0101u8];
    sink.spread_in_place(spread_start, &BitSlice::try_new(&vbits, 0, 4).unwrap())
        .unwrap();

    let scat_start = sink.len();
    sink.push_nulls(3).unwrap();
    with_pool_slabs(&pool, 64, |slabs| {
        sink.scatter_str(
            "scattered-long-entry-value",
            scat_start,
            &[(0, 0), (1, 2)],
            slabs,
        )
        .unwrap();
    });

    let got = collect_view_leaf(sink.finish(true).unwrap(), true);
    assert_eq!(
        got,
        vec![
            b"short".to_vec(),
            b"long-ascii-packed-batch-item".to_vec(),
            "long-utf8-éééé-packed-batch".as_bytes().to_vec(),
            b"kept-span-value-01234".to_vec(),
            b"repacked-into-slab-value-9999".to_vec(),
            b"dense-a-long-value".to_vec(),
            b"".to_vec(),
            b"dense-b".to_vec(),
            b"".to_vec(),
            b"scattered-long-entry-value".to_vec(),
            b"".to_vec(),
            b"scattered-long-entry-value".to_vec(),
        ]
    );
    assert!(pool.releases.load(Ordering::Relaxed) >= 1);
}

#[test]
#[should_panic(expected = "compaction dropped a slot with live view references")]
fn compact_views_panics_when_dropping_live_slot() {
    let pool = TestPool::new(64);
    let mut sink = ViewSink::new(true);
    let page = IrBuf::from_vec(b"live-long-payload-value".to_vec());
    sink.push_slice_str(
        SliceRef {
            buf: page.bytes(),
            abs_off: 0,
            slot_hint: None,
        },
        std::str::from_utf8(page.bytes()).unwrap(),
        || page.clone(),
        |_| ParquetError::general("ovf"),
    )
    .unwrap();
    let _ = compact_views(
        &mut sink,
        &[CompactAction::Drop],
        0,
        &pool,
        |len, _| Ok(Vec::with_capacity(len)),
        |cap| Ok(Vec::with_capacity(cap)),
    );
}

#[test]
#[should_panic(expected = "slice does not alias buffer")]
fn push_slice_str_rejects_non_aliasing_string() {
    let page = IrBuf::from_vec(b"live-long-payload-value".to_vec());
    let mut sink = ViewSink::new(true);
    let _ = sink.push_slice_str(
        SliceRef {
            buf: page.bytes(),
            abs_off: 0,
            slot_hint: None,
        },
        "live-long-payload-value",
        || page.clone(),
        |_| ParquetError::general("ovf"),
    );
}

#[test]
fn view_batch_section_frames_four_empty_and_conditional_nul_flush() {
    let raw = encode_plain(&[
        b"",
        b"",
        b"",
        b"",
        b"non-empty-long-frame-value",
        "utf8-éééé-long-frame-value".as_bytes(),
    ]);
    let page = IrBuf::from_vec(raw);
    let mut sink = ViewSink::new(true);
    let spec = BoundSlice {
        full_buf: page.bytes(),
        base: 0,
        slot_hint: None,
        section: Some(page.bytes()),
    };
    let ((), reg) = sink
        .with_batch(
            Some(spec),
            0,
            true,
            || page.clone(),
            |sec| {
                assert!(sec.try_four_empty(true));
                assert!(!sec.try_four_empty(true));
                sec.consume_plain_frame(26, true)?;
                sec.maybe_flush_section_utf8(8)?;
                let consumed = decode_views_into_section(sec, 1)?;
                assert!(consumed > 0);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(reg, Some(0));
    let got = collect_view_leaf(sink.finish(false).unwrap(), true);
    assert_eq!(
        got,
        vec![
            b"".to_vec(),
            b"".to_vec(),
            b"".to_vec(),
            b"".to_vec(),
            b"non-empty-long-frame-value".to_vec(),
            "utf8-éééé-long-frame-value".as_bytes().to_vec(),
        ]
    );

    // Conditional-NUL isolation across multi-byte non-ASCII long values in open arena
    // Ensure a truncated multi-byte suffix cannot accidentally merge with a following continuation byte.
    let pool = TestPool::new(128);
    let mut sink2 = ViewSink::new(true);
    let bad_split_res = with_pool_slabs(&pool, 128, |slabs| {
        sink2.with_batch(
            None,
            0,
            true,
            || unreachable!(),
            |b| {
                let mut s1 = vec![b'a'; 16];
                s1.push(0xC3); // incomplete 2-byte UTF-8 lead byte
                let mut s2 = vec![0xA9]; // continuation byte
                s2.extend_from_slice(&[b'b'; 16]);
                b.push_packed(&s1, slabs)?;
                b.push_packed(&s2, slabs)?;
                Ok(())
            },
        )
    });
    assert!(bad_split_res.is_err());
    assert_eq!(sink2.len(), 0);
}

#[test]
fn offset_sink_with_batch_stage_rejected_precedence_and_spread() {
    let mut sink = OffsetSink::<i32>::new(true);
    sink.push_str("kept", usize::MAX).unwrap();
    let err: Result<()> = sink.with_batch(4, usize::MAX, |b| {
        assert!(b.push_span(b"good")?);
        b.stage_rejected(b"\xff\xfe")?;
        Err(ParquetError::general("later-error"))
    });
    assert!(err.unwrap_err().to_string().contains("UTF-8"));
    assert_eq!(sink.len(), 1);

    let start = sink.len();
    sink.push_str("a", usize::MAX).unwrap();
    sink.push_str("bb", usize::MAX).unwrap();
    let bits = [0b1010u8];
    sink.spread_in_place(start, &BitSlice::try_new(&bits, 0, 4).unwrap())
        .unwrap();
    assert_eq!(
        collect_offset_leaf(sink.finish(true).unwrap(), true),
        vec![
            b"kept".to_vec(),
            b"".to_vec(),
            b"a".to_vec(),
            b"".to_vec(),
            b"bb".to_vec(),
        ]
    );
}

struct FailingPool;

impl ArenaPool for FailingPool {
    type Releaser = ();

    fn acquire(&self, _need: usize, _est: usize) -> Result<Vec<u8>> {
        Err(ParquetError::general("simulated arena OOM"))
    }
}

#[test]
fn ensure_arena_slot_oom_leaves_no_orphaned_open_slot() {
    let mut sink = ViewSink::new(true);
    with_pool_slabs(&FailingPool, 64, |slabs| {
        sink.push_packed_str("inline", slabs).unwrap();
        let err = sink
            .push_packed_str("long-string-exceeding-twelve-bytes", slabs)
            .unwrap_err();
        assert!(err.to_string().contains("simulated arena OOM"));
    });
    assert_eq!(sink.slots_len(), 0);
    assert_eq!(sink.arena_info().0, None);
    let got = collect_view_leaf(sink.finish(false).unwrap(), true);
    assert_eq!(got, vec![b"inline".to_vec()]);
}

#[test]
fn offset_sink_transaction_spread_rollback_resets_cleanly() {
    let mut sink = OffsetSink::<i32>::new(true);
    sink.push_str("alpha", usize::MAX).unwrap();
    sink.push_str("beta", usize::MAX).unwrap();
    let bits = [0b1010u8];
    let mask = BitSlice::try_new(&bits, 0, 4).unwrap();
    let err: Result<()> = sink.try_transaction(|s| {
        s.spread_in_place(0, &mask)?;
        Err(ParquetError::general("abort after spread"))
    });
    assert!(err.is_err());
    assert_eq!(sink.len(), 0);
    assert_eq!(sink.values_len(), 0);
    sink.push_str("fresh", usize::MAX).unwrap();
    let got = collect_offset_leaf(sink.finish(false).unwrap(), true);
    assert_eq!(got, vec![b"fresh".to_vec()]);
}

#[test]
fn offset_batch_room_saturates_after_oversized_first_limited_push() {
    let mut sink = OffsetSink::<i32>::new(true);
    sink.with_batch(2, 4, |b| {
        assert!(b.push_limited(b"oversized-first-value", 4)?);
        assert_eq!(b.room(), 0);
        assert!(!b.push_span(b"a")?);
        Ok(())
    })
    .unwrap();
    let got = collect_offset_leaf(sink.finish(false).unwrap(), true);
    assert_eq!(got, vec![b"oversized-first-value".to_vec()]);
}

#[test]
#[should_panic(expected = "batch pos out of bounds")]
fn view_sink_with_batch_rejects_bound_pos_past_section() {
    let page = IrBuf::from_vec(b"abcd".to_vec());
    let spec = BoundSlice {
        full_buf: page.bytes(),
        base: 0,
        slot_hint: None,
        section: Some(page.bytes()),
    };
    let mut sink = ViewSink::new(false);
    let _ = sink.with_batch(Some(spec), 5, false, || page.clone(), |_| Ok(()));
}

#[test]
#[should_panic(expected = "unbound batch requires pos == 0")]
fn view_sink_with_batch_rejects_nonzero_unbound_pos() {
    let mut sink = ViewSink::new(false);
    let _ = sink.with_batch(None, 1, false, || unreachable!(), |_| Ok(()));
}

#[test]
fn nested_view_transaction_preserves_prior_rows_on_inner_utf8_rollback() {
    let pool = TestPool::new(64);
    let mut sink = ViewSink::new(true);
    with_pool_slabs(&pool, 64, |slabs| {
        sink.push_packed_str("earlier-long-committed-row", slabs)
            .unwrap();
        let res = sink.try_transaction(|outer| {
            outer.push_packed_str("outer-row-before-inner", slabs)?;
            let inner = outer.with_batch(
                None,
                0,
                true,
                || unreachable!(),
                |b| {
                    b.push_packed(b"bad-utf8-\xff\xfe-payload", slabs)?;
                    Ok(())
                },
            );
            assert!(inner.is_err());
            outer.push_packed_str("outer-row-after-inner", slabs)?;
            Ok(())
        });
        assert!(res.is_ok());
    });
    let got = collect_view_leaf(sink.finish(false).unwrap(), true);
    assert_eq!(
        got,
        vec![
            b"earlier-long-committed-row".to_vec(),
            b"outer-row-before-inner".to_vec(),
            b"outer-row-after-inner".to_vec(),
        ]
    );
}

#[test]
fn open_packed_arena_grows_in_place_without_fragmenting_slots() {
    let pool = TestPool::new(32);
    let mut sink = ViewSink::new(true);
    with_pool_slabs(&pool, 32, |slabs| {
        for i in 0..32 {
            let s = format!("packed-window-value-{i:04}-payload");
            sink.push_packed_str(&s, slabs).unwrap();
        }
    });
    assert_eq!(sink.slots_len(), 1);
    let got = collect_view_leaf(sink.finish(false).unwrap(), true);
    assert_eq!(got.len(), 32);
}

#[test]
fn delta_byte_array_views_into_reuses_repeated_long_prefix_and_rejects_mid_char() {
    use crate::test_sizes::or_miri;

    let repeated = vec![b'x'; or_miri(5_000, 500)];
    let rows: Vec<&[u8]> = vec![repeated.as_slice(); or_miri(200, 16)];
    let page = encode_delta_bytes(&rows);
    let mut dec = DeltaByteArrayDecoder::try_new(&page).unwrap();
    let mut sink = ViewSink::new(true);
    let taken = dec
        .decode_views_into(rows.len(), 64 * 1024, &mut sink)
        .unwrap();
    assert_eq!(taken, rows.len());
    assert!(
        sink.built_len() <= or_miri(6_000, 600),
        "repeated long value should reuse prefix view without copying (got {} bytes)",
        sink.built_len()
    );
    let got = collect_view_leaf(sink.finish(false).unwrap(), true);
    assert_eq!(got.len(), rows.len());
    assert!(got.iter().all(|v| v == &repeated));

    // Truncating a repeated long UTF-8 string mid-codepoint must fail UTF-8 validation.
    let s0 = "0123456789abcé-tail".as_bytes();
    let s1 = &s0[..14]; // splits 2-byte 'é' (0xC3 0xA9) after 0xC3
    let bad_page = encode_delta_bytes(&[s0, s1]);
    let mut bad_dec = DeltaByteArrayDecoder::try_new(&bad_page).unwrap();
    let mut bad_sink = ViewSink::new(true);
    assert!(
        bad_dec
            .decode_views_into(2, usize::MAX, &mut bad_sink)
            .is_err()
    );
    assert_eq!(bad_sink.len(), 0);
}

#[test]
fn decode_view_dictionary_covers_inline_long_blocks_and_utf8_eof_precedence() {
    let mut rows: Vec<Vec<u8>> = Vec::new();
    for i in 0..40 {
        rows.push(format!("inln{i:04}").into_bytes());
    }
    for i in 0..40 {
        rows.push(format!("fixed-long-block-row-{i:03}").into_bytes());
    }
    rows.push("mixed-utf8-ééé-variable-length-string".as_bytes().to_vec());
    let refs: Vec<&[u8]> = rows.iter().map(Vec::as_slice).collect();
    let raw = IrBuf::from_vec(encode_plain(&refs));
    let dict = decode_view_dictionary(raw, refs.len(), true).unwrap();
    assert_eq!(dict.len(), refs.len());
    assert!(dict.is_utf8());

    // Invalid UTF-8 before truncated EOF must report UTF-8 error, not EOF.
    let mut truncated = encode_plain(&[b"bad-\xff-utf8-value"]);
    truncated.extend_from_slice(&100u32.to_le_bytes());
    let err = decode_view_dictionary(IrBuf::from_vec(truncated), 5, true).unwrap_err();
    assert!(err.to_string().contains("UTF-8"));
}

#[test]
fn push_plain_run_and_step_plain_frame_cover_fast_paths_and_precedence() {
    use par1_ir::buffer::{SliceBatch, StackBuf};

    let inline_rows: Vec<&[u8]> = vec![b"", b"a", b"short", b"twelve_bytes"];
    let mixed_rows: Vec<&[u8]> = vec![b"ok", b"longer-than-twelve-bytes-utf8-\xc3\xa9", b""];
    let inline_raw = encode_plain(&inline_rows);
    let mixed_raw = encode_plain(&mixed_rows);

    let mut sink = ViewSink::new(true);
    let pool = TestPool::new(64);
    let mut slices = SliceBatch::<12, { super::PLAIN_CHUNK_CAP }>::new();
    let mut masked = StackBuf::<usize, { super::PLAIN_CHUNK_CAP }>::new();
    sink.with_batch(
        None,
        0,
        true,
        || unreachable!(),
        |batch| {
            batch.push_inline(b"seed", 4)?;
            batch.with_flushed_sink(|s| {
                with_pool_slabs(&pool, 64, |slabs| {
                    let (r1, c1) = super::frame_plain_slice_run(
                        &inline_raw,
                        inline_rows.len(),
                        true,
                        &mut slices,
                        &mut masked,
                    )?;
                    assert_eq!(c1, inline_raw.len());
                    s.push_plain_run(r1, slabs)?;
                    let (r2, c2) = super::frame_plain_slice_run(
                        &mixed_raw,
                        mixed_rows.len(),
                        true,
                        &mut slices,
                        &mut masked,
                    )?;
                    assert_eq!(c2, mixed_raw.len());
                    s.push_plain_run(r2, slabs)
                })
            })
        },
    )
    .unwrap();
    let got = collect_view_leaf(sink.finish(false).unwrap(), true);
    let mut exp: Vec<Vec<u8>> = vec![b"seed".to_vec()];
    exp.extend(inline_rows.iter().map(|s| s.to_vec()));
    exp.extend(mixed_rows.iter().map(|s| s.to_vec()));
    assert_eq!(got, exp);

    // step_plain_frame::<true> and ::<false> + skip_plain_frame.
    let sec_rows: Vec<&[u8]> = vec![b"", b"short", b"long-section-payload-over-twelve", b""];
    let sec_buf = IrBuf::from_vec(encode_plain(&sec_rows));
    let mut empty_sink = ViewSink::new(true);
    let mut non_empty_sink = ViewSink::new(true);
    for (want_empty, target_sink, expected) in [
        (true, &mut empty_sink, vec![b"".to_vec(), b"".to_vec()]),
        (
            false,
            &mut non_empty_sink,
            vec![
                b"short".to_vec(),
                b"long-section-payload-over-twelve".to_vec(),
            ],
        ),
    ] {
        let spec = BoundSlice {
            full_buf: sec_buf.bytes(),
            base: 0,
            section: Some(sec_buf.bytes()),
            slot_hint: None,
        };
        target_sink
            .with_batch(
                Some(spec),
                0,
                true,
                || sec_buf.clone(),
                |b| {
                    b.reserve(sec_rows.len())?;
                    for &r in &sec_rows {
                        let is_empty = if want_empty {
                            b.step_plain_frame::<true>()?
                        } else {
                            b.step_plain_frame::<false>()?
                        };
                        assert_eq!(is_empty, r.is_empty());
                    }
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            collect_view_leaf(target_sink.finish(false).unwrap(), true),
            expected
        );
    }

    // skip_plain_frame + UTF-8 error before truncated EOF precedence.
    let mut bad_raw = encode_plain(&[b"bad-\xff-utf8"]);
    bad_raw.extend_from_slice(&99u32.to_le_bytes());
    let bad_buf = IrBuf::from_vec(bad_raw);
    let mut err_sink = ViewSink::new(true);
    let err = err_sink
        .with_batch(
            Some(BoundSlice {
                full_buf: bad_buf.bytes(),
                base: 0,
                section: Some(bad_buf.bytes()),
                slot_hint: None,
            }),
            0,
            true,
            || bad_buf.clone(),
            |b| {
                assert!(!b.skip_plain_frame()?);
                let _ = b.step_plain_frame::<false>()?;
                Ok(())
            },
        )
        .unwrap_err();
    assert!(err.to_string().contains("UTF-8"));
    assert_eq!(err_sink.len(), 0);
}

#[test]
#[should_panic(expected = "unvalidated PlainSliceRun pushed into UTF-8 ViewSink")]
fn push_plain_run_rejects_unvalidated_run_on_utf8_sink() {
    use par1_ir::buffer::{SliceBatch, StackBuf};

    let raw = encode_plain(&[b"hello"]);
    let mut slices = SliceBatch::<12, { super::PLAIN_CHUNK_CAP }>::new();
    let mut masked = StackBuf::<usize, { super::PLAIN_CHUNK_CAP }>::new();
    let (run, _) = super::frame_plain_slice_run(&raw, 1, false, &mut slices, &mut masked).unwrap();
    let mut sink = ViewSink::new(true);
    let pool = TestPool::new(64);
    with_pool_slabs(&pool, 64, |slabs| {
        let _ = sink.push_plain_run(run, slabs);
    });
}
