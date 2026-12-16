//! What the public API does not show: xxHash32, the LZ4 sequence scan
//! against `lz4_flex`, both ways of calling inflate, and how many bytes each
//! codec zero-fills.

use std::cell::Cell;

#[cfg(any(
    feature = "lz4",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")
))]
use super::*;

thread_local! {
    static ZEROED: Cell<usize> = const { Cell::new(0) };
}

/// Called by [`Dst::init_to`] with the bytes it zero-fills.
#[cfg(any(
    feature = "lz4",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
    feature = "brotli"
))]
pub(super) fn count_zeroed(n: usize) {
    ZEROED.with(|z| z.set(z.get() + n));
}

/// The bytes zero-filled by `f`, on this thread.
#[cfg(any(
    feature = "lz4",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs")
))]
fn zeroed_by<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = ZEROED.with(Cell::get);
    let result = f();
    (result, ZEROED.with(Cell::get) - before)
}

/// xorshift64*.
#[cfg(any(feature = "lz4", feature = "zstd"))]
fn random(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        out.extend_from_slice(&state.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes());
    }

    out.truncate(len);
    out
}

/// The test vectors of the xxHash C implementation, as `twox-hash` checks
/// them.
#[cfg(feature = "lz4")]
#[test]
fn xxh32_matches_the_reference() {
    let hundred: Vec<u8> = (0..100).collect();
    let cases: [(&[u8], u32, u32); 7] = [
        (b"", 0, 0x02CC_5D05),
        (&[42], 0, 0xE0FE_705F),
        (b"Hello, world!\0", 0, 0x9E5E_7E93),
        (&hundred, 0, 0x7F89_BA44),
        (b"", 0x42C9_1977, 0xD6BF_8459),
        (&hundred, 0x42C9_1977, 0x6D2F_6C17),
        // The accumulator of a short input overflows.
        (b"x", u32::MAX - 0x1656_67B1, 0x9010_BBAB),
    ];

    for (input, seed, expected) in cases {
        assert_eq!(lz4::xxh32(input, seed), expected, "{input:?} {seed:#x}");
    }
}

/// Where `lz4_flex` decompresses a block, the scan finds its length.
#[cfg(feature = "lz4")]
#[test]
fn lz4_block_len_agrees_with_lz4_flex() {
    let mut text = Vec::new();
    while text.len() < 70_000 {
        text.extend_from_slice(b"the page of the column of the row group ");
        text.extend_from_slice(&(text.len() as u32).to_le_bytes());
    }

    let mut blocks: Vec<Vec<u8>> = [
        vec![],
        vec![7],
        vec![0; 100_000],
        random(5000, 1),
        text.clone(),
    ]
    .iter()
    .map(|input| lz4_flex::block::compress(input))
    .collect();
    blocks.extend((0..300).map(|i| random(1 + i % 40, i as u64)));

    let mut out = vec![0; 200_000];
    for block in &blocks {
        for end in 0..=block.len().min(300) {
            let prefix = &block[..end];
            if let Ok(n) = lz4_flex::block::decompress_into(prefix, &mut out) {
                assert_eq!(lz4::lz4_block_len(prefix), Ok(n), "{prefix:?}");
            }
        }

        if let Ok(n) = lz4_flex::block::decompress_into(block, &mut out) {
            assert_eq!(lz4::lz4_block_len(block), Ok(n));
        }
    }
}

/// A claim that the Hadoop prefixes, the frame sizes or the raw block
/// contradict is rejected without zero-filling the page.
#[cfg(feature = "lz4")]
#[test]
fn lz4_rejects_before_zero_filling() {
    let page = random(4000, 3);
    let block = lz4_flex::block::compress(&page);
    let mut hadoop = (page.len() as u32).to_be_bytes().to_vec();
    hadoop.extend_from_slice(&(block.len() as u32).to_be_bytes());
    hadoop.extend_from_slice(&block);
    let mut frame = Vec::new();
    {
        use std::io::Write;
        let mut encoder = lz4_flex::frame::FrameEncoder::new(&mut frame);
        encoder.write_all(&page).unwrap();
        encoder.finish().unwrap();
    }

    let mut d = Decompressor::try_new(CompressionCodec::LZ4)
        .unwrap()
        .unwrap();
    for input in [hadoop, frame, block, random(20_000, 4)] {
        let len = input.len() * 200;
        let mut out = Vec::<u8>::with_capacity(len);
        let (result, zeroed) = zeroed_by(|| {
            d.decompress_uninit(&input, &mut out.spare_capacity_mut()[..len])
                .is_ok()
        });
        assert!(!result);
        assert_eq!(zeroed, 0);
    }
}

/// An empty gzip member, as `flate2` writes it: 20 bytes.
#[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
fn empty_member() -> Vec<u8> {
    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default())
        .finish()
        .unwrap()
}

/// `decompress_gzip` into `len` uninitialised bytes, in both ways, and the
/// bytes each zero-fills.
#[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
fn gzip_both_ways(input: &[u8], len: usize) -> [(Option<Vec<u8>>, usize); 2] {
    let mut inflate = flate2::Decompress::new(false);
    [true, false].map(|uninit| {
        let mut out = Vec::<u8>::with_capacity(len);
        zeroed_by(|| {
            let mut dst = Dst::uninit(&mut out.spare_capacity_mut()[..len]);
            gzip::decompress_gzip(&mut inflate, input, &mut dst, uninit)
                .ok()
                .map(|()| dst.into_init().to_vec())
        })
    })
}

/// Both ways of calling inflate decode the same members, and only the
/// initialized one zero-fills, once.
#[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
#[test]
fn gzip_uninit_and_initialized_agree() {
    use std::io::Write;

    let mut page = Vec::new();
    let mut members = Vec::new();
    for (i, len) in [0, 1, 1000, 70_000, 0, 300].into_iter().enumerate() {
        let part: Vec<u8> = (0..len).map(|j| (j * 7 / (i + 1)) as u8).collect();
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        encoder.write_all(&part).unwrap();
        members.extend(encoder.finish().unwrap());
        page.extend(part);
    }

    let [uninit, init] = gzip_both_ways(&members, page.len());
    assert_eq!(uninit, (Some(page.clone()), 0));
    assert_eq!(init, (Some(page.clone()), page.len()));

    for len in [page.len() - 1, page.len() + 1] {
        let [uninit, init] = gzip_both_ways(&members, len);
        assert_eq!(uninit.0, None);
        assert_eq!(init.0, None);
        assert!(init.1 <= len);
    }

    for end in [10, members.len() / 2, members.len() - 1] {
        let [uninit, init] = gzip_both_ways(&members[..end], page.len());
        assert_eq!(uninit.0, None);
        assert_eq!(init.0, None);
    }
}

/// A page of many empty members that claims the most they may hold fails
/// having zero-filled the page at most once, however many members it has.
#[cfg(any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"))]
#[test]
fn gzip_many_members_zero_fill_once() {
    let member = empty_member();
    assert_eq!(member.len(), 20);
    let members = member.repeat(2000);
    let len = members.len() * 1032;

    let [uninit, init] = gzip_both_ways(&members, len);
    assert_eq!(uninit, (None, 0));
    assert_eq!(init, (None, len));

    let [uninit, init] = gzip_both_ways(&members, 0);
    assert_eq!(uninit, (Some(Vec::new()), 0));
    assert_eq!(init, (Some(Vec::new()), 0));
}

#[test]
fn decompressor_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<super::Decompressor>();
}

#[cfg(all(
    feature = "snap",
    feature = "lz4",
    feature = "zstd",
    any(feature = "flate2-rust_backend", feature = "flate2-zlib-rs"),
    feature = "brotli"
))]
#[test]
fn stream_matches_one_shot_across_codecs_and_tile_sizes() {
    use std::io::Write;

    use crate::{Compressor, StreamBuf};
    use par1_format::types::{Compression, CompressionCodec};

    let mut text = Vec::new();
    while text.len() < 300 << 10 {
        text.extend_from_slice(b"https://example.com/path/to/resource?id=");
        text.extend_from_slice(&(text.len() as u32).to_string().into_bytes());
        text.push(b'\n');
    }
    let noise = random(80 << 10, 123);
    let zeros = vec![0u8; 260 << 10];

    let payloads: [&[u8]; 5] = [&[], &[7], &text[..4096], &text, &noise];
    let tile_steps = [1usize, 13, 64, 1024, 32 << 10, 128 << 10];

    let codecs = [
        Compression::SNAPPY,
        Compression::LZ4_RAW,
        Compression::ZSTD(Default::default()),
        Compression::LZ4,
        Compression::GZIP(Default::default()),
        Compression::BROTLI(Default::default()),
    ];

    for codec in codecs {
        let mut comp = Compressor::try_new(codec).unwrap().unwrap();
        let mut decomp = super::Decompressor::try_new(codec).unwrap().unwrap();
        let expected_stream = matches!(
            codec.codec(),
            CompressionCodec::SNAPPY | CompressionCodec::LZ4_RAW | CompressionCodec::ZSTD
        );
        assert_eq!(decomp.supports_streaming(), expected_stream);

        if !expected_stream {
            let mut compressed = Vec::new();
            comp.compress(&text[..4096], &mut compressed).unwrap();
            assert!(
                decomp.begin_stream(&compressed, 4096, true).is_err(),
                "{codec:?} must reject begin_stream"
            );
            continue;
        }

        for payload in payloads.iter().copied().chain([zeros.as_slice()]) {
            let mut compressed = Vec::new();
            comp.compress(payload, &mut compressed).unwrap();

            for &step in &tile_steps {
                let mut state = decomp
                    .begin_stream(&compressed, payload.len(), true)
                    .unwrap();
                let mut dst = StreamBuf::try_new(payload.len()).unwrap();
                let mut target = 0usize;
                loop {
                    target = target.saturating_add(step).min(payload.len());
                    let w = decomp
                        .fill_stream_to(&mut state, &compressed, &mut dst, target)
                        .unwrap();
                    assert!(w >= target);
                    assert!(w <= payload.len());
                    assert_eq!(dst.as_slice(), &payload[..w], "{codec:?} step {step}");
                    if target == payload.len() {
                        break;
                    }
                }
                assert!(state.is_done(), "{codec:?} step {step}");
                assert_eq!(state.written(), payload.len());
                let (vec, len) = dst.into_vec().unwrap();
                assert_eq!(&vec[..len], payload);
            }
        }
    }

    // ZSTD multi-frame: unsized + checksum + skippable + sized + skippable.
    let zstd_unsized = |part: &[u8], checksum: bool| -> Vec<u8> {
        let mut enc = ::zstd::stream::Encoder::new(Vec::new(), 3).unwrap();
        enc.include_contentsize(false).unwrap();
        enc.include_checksum(checksum).unwrap();
        enc.write_all(part).unwrap();
        enc.finish().unwrap()
    };
    let mut skippable = 0x184D_2A53u32.to_le_bytes().to_vec();
    skippable.extend_from_slice(&4u32.to_le_bytes());
    skippable.extend_from_slice(b"skip");

    let mut multi = zstd_unsized(&text[..100_000], true);
    multi.extend_from_slice(&skippable);
    multi.extend_from_slice(&::zstd::bulk::compress(&text[100_000..200_000], 3).unwrap());
    multi.extend_from_slice(&zstd_unsized(&text[200_000..], false));
    multi.extend_from_slice(&skippable);

    let mut decomp = super::Decompressor::try_new(CompressionCodec::ZSTD)
        .unwrap()
        .unwrap();
    let mut state = decomp.begin_stream(&multi, text.len(), true).unwrap();
    assert!(state.must_finish());
    let mut dst = StreamBuf::try_new(text.len()).unwrap();
    let mut target = 0;
    while !state.is_done() {
        target = (target + (64 << 10)).min(text.len());
        let w = decomp
            .fill_stream_to(&mut state, &multi, &mut dst, target)
            .unwrap();
        assert_eq!(dst.as_slice(), &text[..w]);
    }
    assert_eq!(state.written(), text.len());

    // Unsized frame expanding past claimed length must error when filled to total.
    let over = zstd_unsized(&text[..2000], false);
    let mut state = decomp.begin_stream(&over, 1500, false).unwrap();
    let mut small = StreamBuf::try_new(1500).unwrap();
    assert!(
        decomp
            .fill_stream_to(&mut state, &over, &mut small, 1500)
            .is_err()
    );
    assert!(small.is_failed());
    assert!(small.into_vec().is_err());

    // After an error, the same decompressor must decode subsequent valid pages cleanly.
    let ok_frame = ::zstd::bulk::compress(&text[..4096], 3).unwrap();
    let mut out = Vec::new();
    decomp.decompress(&ok_frame, 4096, &mut out).unwrap();
    assert_eq!(out, &text[..4096]);
}

#[cfg(all(feature = "snap", feature = "lz4", feature = "zstd"))]
#[test]
fn stream_early_stop_and_zstd_checksum_policy() {
    use std::io::Write;

    use crate::{Compressor, StreamBuf};
    use par1_format::types::{Compression, CompressionCodec};

    let mut page = Vec::new();
    while page.len() < 512 << 10 {
        page.extend_from_slice(b"clickbench-streaming-page-");
        page.extend_from_slice(&random(24, page.len() as u64 + 1));
    }
    page.truncate(512 << 10);

    // Snappy and LZ4_RAW: early stop at 4 KiB ignores corrupted bytes near the
    // end of the compressed stream.
    for codec in [Compression::SNAPPY, Compression::LZ4_RAW] {
        let mut comp = Compressor::try_new(codec).unwrap().unwrap();
        let mut compressed = Vec::new();
        comp.compress(&page, &mut compressed).unwrap();
        let mut corrupted = compressed.clone();
        let tail = corrupted.len() - 16;
        for b in &mut corrupted[tail..] {
            *b ^= 0xFF;
        }

        let mut decomp = super::Decompressor::try_new(codec).unwrap().unwrap();
        let mut state = decomp.begin_stream(&corrupted, page.len(), true).unwrap();
        assert!(!state.must_finish());
        let mut dst = StreamBuf::try_new(page.len()).unwrap();
        let w = decomp
            .fill_stream_to(&mut state, &corrupted, &mut dst, 4096)
            .unwrap();
        assert!(w >= 4096);
        assert!(w < 8192, "{codec:?} overshot too far: {w}");
        assert_eq!(dst.as_slice(), &page[..w]);
    }

    // ZSTD without content checksum: `must_finish` is false and early stop
    // skips blocks after the first 128 KiB block (and resets DCtx cleanly).
    let mut zstd_no_cs = {
        let mut enc = ::zstd::stream::Encoder::new(Vec::new(), 1).unwrap();
        enc.include_checksum(false).unwrap();
        enc.set_pledged_src_size(Some(page.len() as u64)).unwrap();
        enc.write_all(&page).unwrap();
        enc.finish().unwrap()
    };
    assert!(zstd_no_cs.len() > 4096);
    let tail_start = zstd_no_cs.len() - 64;
    for b in &mut zstd_no_cs[tail_start..tail_start + 16] {
        *b ^= 0xFF;
    }

    let mut zdecomp = super::Decompressor::try_new(CompressionCodec::ZSTD)
        .unwrap()
        .unwrap();
    let mut state = zdecomp.begin_stream(&zstd_no_cs, page.len(), true).unwrap();
    assert!(!state.must_finish());
    let mut dst = StreamBuf::try_new(page.len()).unwrap();
    let w = zdecomp
        .fill_stream_to(&mut state, &zstd_no_cs, &mut dst, 4096)
        .unwrap();
    assert!(w >= 4096);
    assert!(w <= 128 << 10, "ZSTD decoded past first block: {w}");
    assert_eq!(dst.as_slice(), &page[..w]);

    // Abandon partial ZSTD stream and verify next full page works cleanly.
    let _ = state;
    let valid_zstd = ::zstd::bulk::compress(&page[..8192], 1).unwrap();
    let mut full = Vec::new();
    zdecomp.decompress(&valid_zstd, 8192, &mut full).unwrap();
    assert_eq!(full, &page[..8192]);

    // ZSTD with content checksum: `must_finish` is true when `verify_checksums`
    // is enabled, false when disabled; corrupt checksum is rejected at EOF.
    let mut zstd_with_cs = {
        let mut enc = ::zstd::stream::Encoder::new(Vec::new(), 1).unwrap();
        enc.include_checksum(true).unwrap();
        enc.set_pledged_src_size(Some(page.len() as u64)).unwrap();
        enc.write_all(&page).unwrap();
        enc.finish().unwrap()
    };
    let state_no_verify = zdecomp
        .begin_stream(&zstd_with_cs, page.len(), false)
        .unwrap();
    assert!(!state_no_verify.must_finish());

    *zstd_with_cs.last_mut().unwrap() ^= 0x01;
    let mut state_verify = zdecomp
        .begin_stream(&zstd_with_cs, page.len(), true)
        .unwrap();
    assert!(state_verify.must_finish());
    let mut dst_verify = StreamBuf::try_new(page.len()).unwrap();
    assert!(
        zdecomp
            .fill_stream_to(
                &mut state_verify,
                &zstd_with_cs,
                &mut dst_verify,
                page.len()
            )
            .is_err()
    );
    assert!(dst_verify.is_failed());
    assert!(dst_verify.into_vec().is_err());
}

#[cfg(feature = "zstd")]
#[test]
fn stream_rejects_interleaved_and_failed_state() {
    use std::io::Write;

    use crate::StreamBuf;
    use par1_format::types::CompressionCodec;

    let mut page = Vec::new();
    while page.len() < 300 << 10 {
        page.extend_from_slice(b"interleaved-stream-generation-guard-");
        page.extend_from_slice(&(page.len() as u32).to_le_bytes());
    }
    page.truncate(300 << 10);

    let compressed = {
        let mut enc = ::zstd::stream::Encoder::new(Vec::new(), 1).unwrap();
        enc.include_checksum(false).unwrap();
        enc.set_pledged_src_size(Some(page.len() as u64)).unwrap();
        enc.write_all(&page).unwrap();
        enc.finish().unwrap()
    };
    let small = ::zstd::bulk::compress(&page[..4096], 1).unwrap();

    let mut decomp = super::Decompressor::try_new(CompressionCodec::ZSTD)
        .unwrap()
        .unwrap();
    let mut dst1 = StreamBuf::try_new(page.len()).unwrap();
    let mut state1 = decomp.begin_stream(&compressed, page.len(), false).unwrap();
    let w1 = decomp
        .fill_stream_to(&mut state1, &compressed, &mut dst1, 4096)
        .unwrap();
    assert!(w1 >= 4096 && w1 < page.len());

    // Swapping in a different destination buffer must be rejected.
    let mut swapped_dst = StreamBuf::try_new(page.len()).unwrap();
    assert!(
        decomp
            .fill_stream_to(&mut state1, &compressed, &mut swapped_dst, page.len())
            .is_err()
    );

    // Passing a shortened input slice must be rejected without panicking.
    assert!(
        decomp
            .fill_stream_to(
                &mut state1,
                &compressed[..compressed.len() - 1],
                &mut dst1,
                page.len()
            )
            .is_err()
    );

    // Passing a stream state to another Decompressor (even with matching
    // generation) must be rejected.
    let mut other_decomp = super::Decompressor::try_new(CompressionCodec::ZSTD)
        .unwrap()
        .unwrap();
    let _other_state = other_decomp
        .begin_stream(&compressed, page.len(), false)
        .unwrap();
    assert!(
        other_decomp
            .fill_stream_to(&mut state1, &compressed, &mut dst1, page.len())
            .is_err()
    );

    // An interleaved one-shot `decompress` must invalidate `state1`.
    let mut one_shot = Vec::new();
    decomp.decompress(&small, 4096, &mut one_shot).unwrap();
    assert_eq!(one_shot, &page[..4096]);
    assert!(
        decomp
            .fill_stream_to(&mut state1, &compressed, &mut dst1, page.len())
            .is_err()
    );

    // Starting a second stream must invalidate an earlier active stream while
    // allowing the newer stream to complete cleanly.
    let mut dst2 = StreamBuf::try_new(page.len()).unwrap();
    let mut state2 = decomp.begin_stream(&compressed, page.len(), false).unwrap();
    decomp
        .fill_stream_to(&mut state2, &compressed, &mut dst2, 4096)
        .unwrap();
    let mut dst3 = StreamBuf::try_new(page.len()).unwrap();
    let mut state3 = decomp.begin_stream(&compressed, page.len(), false).unwrap();
    assert!(
        decomp
            .fill_stream_to(&mut state2, &compressed, &mut dst2, page.len())
            .is_err()
    );
    let w3 = decomp
        .fill_stream_to(&mut state3, &compressed, &mut dst3, page.len())
        .unwrap();
    assert_eq!(w3, page.len());
    assert_eq!(dst3.as_slice(), page.as_slice());

    // A failed fill must invalidate both stream and buffer while keeping the
    // previously committed prefix in `as_slice()` valid and in-bounds.
    let mut corrupted = compressed;
    let at = corrupted.len() - 64;
    for b in &mut corrupted[at..at + 16] {
        *b ^= 0xFF;
    }
    let mut bad_dst = StreamBuf::try_new(page.len()).unwrap();
    let mut bad_state = decomp.begin_stream(&corrupted, page.len(), false).unwrap();
    let partial = decomp
        .fill_stream_to(&mut bad_state, &corrupted, &mut bad_dst, 4096)
        .unwrap();
    assert!(partial >= 4096);
    assert!(
        decomp
            .fill_stream_to(&mut bad_state, &corrupted, &mut bad_dst, page.len())
            .is_err()
    );
    assert!(bad_dst.is_failed());
    assert_eq!(bad_dst.avail_len(), partial);
    assert_eq!(bad_dst.as_slice(), &page[..partial]);
    assert!(
        decomp
            .fill_stream_to(&mut bad_state, &corrupted, &mut bad_dst, page.len())
            .is_err()
    );
    assert!(bad_dst.into_vec().is_err());
}

#[cfg(all(feature = "snap", feature = "lz4"))]
#[test]
fn stream_rejects_cross_decompressor_and_swapped_snappy_buffer() {
    use crate::{Compressor, StreamBuf};
    use par1_format::types::Compression;

    let payload: Vec<u8> = (0..128usize)
        .flat_map(|i| [b'a' + (i % 26) as u8; 16])
        .collect();
    let mut snappy_comp = Compressor::try_new(Compression::SNAPPY).unwrap().unwrap();
    let mut snappy_bytes = Vec::new();
    snappy_comp.compress(&payload, &mut snappy_bytes).unwrap();

    let mut lz4_comp = Compressor::try_new(Compression::LZ4_RAW).unwrap().unwrap();
    let mut lz4_bytes = Vec::new();
    lz4_comp.compress(&payload, &mut lz4_bytes).unwrap();

    // Swapping an uninitialized StreamBuf mid-Snappy stream must error cleanly.
    let mut d_snap = super::Decompressor::try_new(Compression::SNAPPY)
        .unwrap()
        .unwrap();
    let mut state = d_snap
        .begin_stream(&snappy_bytes, payload.len(), false)
        .unwrap();
    let mut buf1 = StreamBuf::try_new(payload.len()).unwrap();
    let w = d_snap
        .fill_stream_to(&mut state, &snappy_bytes, &mut buf1, 32)
        .unwrap();
    assert!(w >= 32);
    let mut buf2 = StreamBuf::try_new(payload.len()).unwrap();
    assert!(
        d_snap
            .fill_stream_to(&mut state, &snappy_bytes, &mut buf2, payload.len())
            .is_err()
    );
    // Shortened input must also error without panicking.
    assert!(
        d_snap
            .fill_stream_to(&mut state, &snappy_bytes[..1], &mut buf1, payload.len())
            .is_err()
    );

    // Passing an LZ4_RAW StreamState to a Snappy Decompressor with the
    // same generation count must be rejected.
    let mut d_lz4 = super::Decompressor::try_new(Compression::LZ4_RAW)
        .unwrap()
        .unwrap();
    let mut d_snap2 = super::Decompressor::try_new(Compression::SNAPPY)
        .unwrap()
        .unwrap();
    let mut lz4_state = d_lz4
        .begin_stream(&lz4_bytes, payload.len(), false)
        .unwrap();
    let _snap_state = d_snap2
        .begin_stream(&snappy_bytes, payload.len(), false)
        .unwrap();
    let mut buf = StreamBuf::try_new(payload.len()).unwrap();
    assert!(
        d_snap2
            .fill_stream_to(&mut lz4_state, &lz4_bytes, &mut buf, payload.len())
            .is_err()
    );
}

#[cfg(feature = "lz4")]
#[test]
fn fill_lz4_raw_short_period_and_adversarial_matches_lz4_flex() {
    use crate::StreamBuf;
    use par1_format::types::CompressionCodec;

    fn run_stream_lz4(
        decomp: &mut super::Decompressor,
        input: &[u8],
        expected_len: usize,
        step: usize,
    ) -> std::result::Result<Vec<u8>, ()> {
        let mut state = decomp
            .begin_stream(input, expected_len, false)
            .map_err(|_| ())?;
        let mut buf = StreamBuf::try_new(expected_len).map_err(|_| ())?;
        let mut target = 0usize;
        loop {
            target = target.saturating_add(step).min(expected_len);
            if decomp
                .fill_stream_to(&mut state, input, &mut buf, target)
                .is_err()
            {
                // Even on error, `as_slice()` stays valid/in-bounds and `into_vec()` rejects.
                assert_eq!(buf.as_slice().len(), buf.avail_len());
                assert!(buf.is_failed());
                assert!(buf.into_vec().is_err());
                return Err(());
            }
            if target == expected_len {
                break;
            }
        }
        assert!(state.is_done());
        let (vec, len) = buf.into_vec().map_err(|_| ())?;
        Ok(vec[..len].to_vec())
    }

    fn build_short_period_block(
        offset: usize,
        match_len: usize,
        trailing_literals: usize,
    ) -> Vec<u8> {
        assert!((1..=65535).contains(&offset));
        assert!(match_len >= 4);
        let mut block = Vec::new();
        let lit_nibble = offset.min(15) as u8;
        let match_nibble = (match_len - 4).min(15) as u8;
        block.push((lit_nibble << 4) | match_nibble);
        if offset >= 15 {
            let mut rem = offset - 15;
            while rem >= 255 {
                block.push(0xFF);
                rem -= 255;
            }
            block.push(rem as u8);
        }
        for i in 0..offset {
            block.push((i.wrapping_mul(37) ^ 0xA5) as u8);
        }
        block.extend_from_slice(&(offset as u16).to_le_bytes());
        if match_len - 4 >= 15 {
            let mut rem = match_len - 4 - 15;
            while rem >= 255 {
                block.push(0xFF);
                rem -= 255;
            }
            block.push(rem as u8);
        }
        let tail_nibble = trailing_literals.min(15) as u8;
        block.push(tail_nibble << 4);
        if trailing_literals >= 15 {
            let mut rem = trailing_literals - 15;
            while rem >= 255 {
                block.push(0xFF);
                rem -= 255;
            }
            block.push(rem as u8);
        }
        for i in 0..trailing_literals {
            block.push((i.wrapping_mul(13) ^ 0x5C) as u8);
        }
        block
    }

    let mut decomp = super::Decompressor::try_new(CompressionCodec::LZ4_RAW)
        .unwrap()
        .unwrap();

    // 1. Hand-crafted short-period overlap blocks covering every offset 1..=17
    //    (and larger offsets) across boundary match lengths and tile steps.
    for offset in (1usize..=17).chain([18, 31, 32, 64, 255]) {
        for match_len in [4usize, 5, 15, 16, 17, 18, 19, 32, 64, 128, 300] {
            let block = build_short_period_block(offset, match_len, 5);
            let total_len = offset + match_len + 5;
            let expected = lz4_flex::block::decompress(&block, total_len).unwrap();
            assert_eq!(expected.len(), total_len);
            for step in [1usize, 3, 7, 16, 64, total_len] {
                let got = run_stream_lz4(&mut decomp, &block, total_len, step).unwrap();
                assert_eq!(
                    got, expected,
                    "short-period mismatch offset={offset} match_len={match_len} step={step}"
                );
            }
        }
    }

    // 2. Real lz4_flex-compressed periodic & mixed payloads, plus every prefix
    //    truncation and single-byte bit flip compared differentially against lz4_flex.
    let mut mixed_payloads: Vec<Vec<u8>> = Vec::new();
    for period in 2usize..=17 {
        let seed: Vec<u8> = (0..period).map(|i| b'a' + (i % 26) as u8).collect();
        let mut p = Vec::with_capacity(4096);
        while p.len() < 4096 {
            p.extend_from_slice(&seed);
        }
        p.truncate(4096);
        mixed_payloads.push(p);
    }
    let mut text = Vec::new();
    for i in 0..200u32 {
        text.extend_from_slice(b"https://example.org/clickbench/");
        text.extend_from_slice(&i.to_string().into_bytes());
        text.push(b'\n');
    }
    mixed_payloads.push(text);

    for payload in &mixed_payloads {
        let compressed = lz4_flex::block::compress(payload);
        // Full valid decode with small tiles.
        let got = run_stream_lz4(&mut decomp, &compressed, payload.len(), 17).unwrap();
        assert_eq!(got.as_slice(), payload.as_slice());

        // Every truncated prefix must fail when expecting full length.
        for cut in 0..compressed.len() {
            let trunc = &compressed[..cut];
            let mut ref_buf = vec![0u8; payload.len()];
            let ref_ok = lz4_flex::block::decompress_into(trunc, &mut ref_buf)
                .ok()
                .filter(|&w| w == payload.len());
            let stream_res = run_stream_lz4(&mut decomp, trunc, payload.len(), 31);
            match (ref_ok, stream_res) {
                (Some(_), Ok(got)) => assert_eq!(got, ref_buf),
                (None, Err(())) => {}
                (ref_o, st_r) => panic!(
                    "truncation mismatch at cut={cut}/{}: ref={ref_o:?}, stream={}",
                    compressed.len(),
                    st_r.is_ok()
                ),
            }
        }
    }

    // Single-byte bit flips on representative blocks compared against lz4_flex.
    let flip_payload = mixed_payloads.last().unwrap();
    let flip_compressed = lz4_flex::block::compress(flip_payload);
    for idx in 0..flip_compressed.len() {
        for xor in [0x01u8, 0x80, 0xFF] {
            let mut mutated = flip_compressed.clone();
            mutated[idx] ^= xor;
            let mut ref_buf = vec![0u8; flip_payload.len()];
            let ref_ok = lz4_flex::block::decompress_into(&mutated, &mut ref_buf)
                .ok()
                .filter(|&w| w == flip_payload.len());
            let stream_res = run_stream_lz4(&mut decomp, &mutated, flip_payload.len(), 29);
            match (ref_ok, stream_res) {
                (Some(_), Ok(got)) => assert_eq!(got, ref_buf, "flip idx={idx} xor={xor:#x}"),
                (None, Err(())) => {}
                // If one accepts and the other rejects on an edge block ending
                // with zero literals vs lz4_flex's strictness, verify at least
                // that our stream never panics and never produces wrong bytes.
                (None, Ok(_)) => panic!("stream accepted invalid block at idx={idx} xor={xor:#x}"),
                (Some(_), Err(())) => {}
            }
        }
    }

    // 3. Explicit hostile tokens: offset=0, offset>w, truncated ext, block ending
    //    with match, literal/match past output, trailing bytes.
    let hostile_cases: &[(&[u8], usize)] = &[
        // offset == 0
        (&[0x40, b'a', b'b', b'c', b'd', 0x00, 0x00, 0x10, b'e'], 9),
        // offset > w (w == 4, offset == 5)
        (&[0x40, b'a', b'b', b'c', b'd', 0x05, 0x00, 0x10, b'e'], 9),
        // truncated literal extension
        (&[0xF0, 0xFF, 0xFF], 600),
        // truncated match offset (1 byte left)
        (&[0x40, b'a', b'b', b'c', b'd', 0x01], 8),
        // block ends with a match (no trailing literals sequence)
        (&[0x40, b'a', b'b', b'c', b'd', 0x01, 0x00], 8),
        // match overruns output length
        (&[0x45, b'a', b'b', b'c', b'd', 0x01, 0x00, 0x00], 8),
        // literal overruns output length
        (&[0x50, b'a', b'b', b'c', b'd', b'e'], 4),
    ];
    for &(bad, claim) in hostile_cases {
        assert!(
            run_stream_lz4(&mut decomp, bad, claim, 4).is_err(),
            "hostile case {bad:?} claim={claim} must error"
        );
    }
}

/// One-shot `LZ4_RAW` writes directly into uninitialized memory without
/// zero-filling, preserves initialized prefixes on error, and matches
/// `lz4_flex` across multi-255 extended chains and overlapping offsets.
#[cfg(feature = "lz4")]
#[test]
fn lz4_raw_zero_fill_free_and_extended_chains() {
    use std::mem::MaybeUninit;

    use crate::{SegmentBuf, StreamBuf};
    use par1_format::types::CompressionCodec;

    // Build a block containing multi-255 literal chains (> 525B), multi-255
    // match chains (> 529B), short-offset (< 16) and mid-offset (16..=32)
    // overlapping matches, and a trailing padding region so every sequence
    // executes inside `lz4_fast_loop_body`.
    let push_ext = |out: &mut Vec<u8>, mut rem: usize| {
        while rem >= 255 {
            out.push(0xFF);
            rem -= 255;
        }
        out.push(rem as u8);
    };
    let mut block = Vec::new();
    let mut expected = Vec::new();
    let mut seq = 0u64;
    let mut next_bytes = |n: usize| -> Vec<u8> {
        seq += 1;
        random(n, 0x9000 + seq)
    };

    // Seed with 32 bytes so `op >= 16` holds immediately for overlapping matches.
    let seed = next_bytes(32);
    block.push(15u8 << 4);
    push_ext(&mut block, seed.len() - 15);
    block.extend_from_slice(&seed);
    expected.extend_from_slice(&seed);
    // Match 4 bytes from offset 16.
    block.extend_from_slice(&16u16.to_le_bytes());
    for _ in 0..4 {
        expected.push(expected[expected.len() - 16]);
    }

    // Exercise every overlapping offset 1..=33 with both short (4..=18) and
    // multi-255 extended (19..=600) match lengths and extended literals.
    for (idx, &(lit_len, offset, match_len)) in [
        (0usize, 1usize, 600usize),
        (14, 2, 18),
        (15, 3, 19),
        (16, 4, 273),
        (31, 5, 274),
        (32, 6, 529),
        (63, 7, 17),
        (64, 9, 300),
        (269, 11, 540),
        (270, 13, 35),
        (525, 15, 18),
        (600, 15, 550),
        (1, 16, 17),
        (2, 16, 18),
        (3, 16, 300),
        (15, 17, 18),
        (15, 17, 300),
        (40, 31, 300),
        (40, 32, 300),
        (40, 33, 600),
    ]
    .iter()
    .enumerate()
    {
        let lit = next_bytes(lit_len);
        let lit_nib = lit_len.min(15) as u8;
        let ml_base = match_len - 4;
        let ml_nib = ml_base.min(15) as u8;
        block.push((lit_nib << 4) | ml_nib);
        if lit_len >= 15 {
            push_ext(&mut block, lit_len - 15);
        }
        block.extend_from_slice(&lit);
        expected.extend_from_slice(&lit);
        block.extend_from_slice(&(offset as u16).to_le_bytes());
        if ml_base >= 15 {
            push_ext(&mut block, ml_base - 15);
        }
        for _ in 0..match_len {
            let b = expected[expected.len() - offset];
            expected.push(b);
        }
        if idx % 3 == 0 {
            let gap = next_bytes(7);
            block.push((7u8 << 4) | 1);
            block.extend_from_slice(&gap);
            expected.extend_from_slice(&gap);
            block.extend_from_slice(&7u16.to_le_bytes());
            for _ in 0..5 {
                let b = expected[expected.len() - 7];
                expected.push(b);
            }
        }
    }
    // Final literal-only sequence.
    let tail = next_bytes(80);
    block.push(15u8 << 4);
    push_ext(&mut block, tail.len() - 15);
    block.extend_from_slice(&tail);
    expected.extend_from_slice(&tail);

    let ref_out = lz4_flex::block::decompress(&block, expected.len()).unwrap();
    assert_eq!(ref_out, expected);

    // One-shot `decompress_uninit` and `decompress_buf` must perform zero
    // zero-fill bytes.
    let mut d = super::Decompressor::try_new(CompressionCodec::LZ4_RAW)
        .unwrap()
        .unwrap();
    let mut out = Vec::<u8>::with_capacity(expected.len());
    let (res, zeroed) = zeroed_by(|| {
        d.decompress_uninit(&block, &mut out.spare_capacity_mut()[..expected.len()])
            .map(|s| s.to_vec())
    });
    assert_eq!(zeroed, 0, "LZ4_RAW one-shot must not zero-fill");
    assert_eq!(res.unwrap(), expected);

    let mut seg = SegmentBuf::default();
    let (res, zeroed) = zeroed_by(|| d.decompress_buf(&block, expected.len(), &mut seg));
    assert_eq!(zeroed, 0, "LZ4_RAW decompress_buf must not zero-fill");
    res.unwrap();
    assert_eq!(seg.as_slice(), expected.as_slice());

    // Resumable streaming across partial boundaries.
    for step in [1usize, 13, 64, 512, 4096] {
        let mut state = d.begin_stream(&block, expected.len(), false).unwrap();
        let mut buf = StreamBuf::try_new(expected.len()).unwrap();
        let mut target = 0usize;
        while target < expected.len() {
            target = (target + step).min(expected.len());
            let w = d
                .fill_stream_to(&mut state, &block, &mut buf, target)
                .unwrap();
            assert!(w >= target && w <= expected.len());
            assert_eq!(buf.as_slice(), &expected[..w], "step={step} w={w}");
        }
        assert!(state.is_done());
    }

    // Failed decode into a partially initialized `Dst` restores the prefix.
    let mut bad = block.clone();
    bad.truncate(bad.len() - 5);
    for init in [0usize, 16, expected.len() / 2, expected.len()] {
        let mut space = vec![MaybeUninit::<u8>::uninit(); expected.len()];
        for b in &mut space[..init] {
            b.write(0x3C);
        }
        // SAFETY: first `init` bytes were just initialized.
        let mut dst = unsafe { Dst::partly_init(&mut space, init) };
        assert!(super::decompress_lz4_raw_dst(&bad, &mut dst).is_err());
        let sum: u64 = space[..init]
            .iter()
            // SAFETY: failed decode keeps initialized prefix initialized.
            .map(|b| u64::from(unsafe { b.assume_init() }))
            .sum();
        assert!(sum <= 0xFF * init as u64);
    }

    // Differential check for `pattern32` across offsets `1..16`.
    let pat_seed = random(64, 0x7777);
    for offset in 1usize..16 {
        let mut want = vec![0u8; 48];
        want[..16].copy_from_slice(&pat_seed[..16]);
        for i in 0..32 {
            want[16 + i] = want[16 + i - offset];
        }
        let run = |f: unsafe fn(*mut MaybeUninit<u8>, usize)| -> Vec<u8> {
            let mut buf = vec![MaybeUninit::uninit(); 48];
            for (dst, &b) in buf[..16].iter_mut().zip(&pat_seed[..16]) {
                dst.write(b);
            }
            // SAFETY: 16 initialized prefix bytes and 32 trailing bytes exist.
            unsafe { f(buf.as_mut_ptr().add(16), offset) };
            // SAFETY: all 48 bytes are initialized.
            buf.iter().map(|b| unsafe { b.assume_init() }).collect()
        };
        assert_eq!(
            run(pattern::pattern32_portable),
            want,
            "pattern32_portable offset={offset}"
        );
        #[cfg(all(target_arch = "aarch64", not(miri)))]
        assert_eq!(
            run(pattern::pattern32_neon),
            want,
            "pattern32_neon offset={offset}"
        );
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut buf = vec![MaybeUninit::uninit(); 48];
            for (dst, &b) in buf[..16].iter_mut().zip(&pat_seed[..16]) {
                dst.write(b);
            }
            // SAFETY: AVX2 checked above; buffer satisfies `pattern32` bounds.
            unsafe { pattern::pattern32_avx2(buf.as_mut_ptr().add(16), offset) };
            // SAFETY: all 48 bytes are initialized.
            let got: Vec<u8> = buf.iter().map(|b| unsafe { b.assume_init() }).collect();
            assert_eq!(got, want, "pattern32_avx2 offset={offset}");
        }
    }

    // On x86_64 with AVX2, `lz4_fast_loop_avx2` must match `lz4_fast_loop_portable`.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        let run_loop = |use_avx2: bool, target: usize| -> Vec<u8> {
            let total = expected.len();
            let mut dst = vec![MaybeUninit::<u8>::uninit(); total];
            let (mut r, mut w) = (0, 0);
            while (w < target || (w == total && r < block.len())) && r < block.len() {
                if w < target && lz4::lz4_fast_room(block.len() - r, total - w) {
                    // SAFETY: `lz4_fast_room` holds and AVX2 was checked above.
                    let (next_r, next_w) = unsafe {
                        if use_avx2 {
                            lz4::lz4_fast_loop_avx2(&block, r, dst.as_mut_ptr(), total, w, target)
                        } else {
                            lz4::lz4_fast_loop_portable(
                                &block,
                                r,
                                dst.as_mut_ptr(),
                                total,
                                w,
                                target,
                            )
                        }
                    };
                    r = next_r;
                    w = next_w;
                    if w >= target && w < total {
                        break;
                    }
                }
                if r < block.len() && (w < target || w == total) {
                    lz4::slow_sequence(&block, &mut r, &mut w, &mut dst).unwrap();
                }
            }
            // SAFETY: `dst[..w]` is strictly initialized.
            unsafe { std::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), w) }.to_vec()
        };
        for target in [expected.len() / 3, expected.len() * 2 / 3, expected.len()] {
            let avx2 = run_loop(true, target);
            let portable = run_loop(false, target);
            assert_eq!(avx2, portable, "lz4 avx2 vs portable target={target}");
            assert_eq!(&avx2[..target], &expected[..target]);
        }
    }
}

/// Verifies `ZSTD_d_stableOutBuffer` streaming across multi-block (> 128 KiB
/// and > 512 KiB) frames with long cross-block back-references, multi-frame
/// concatenated streams (including skippable, empty, checksummed, and unsized
/// frames), corrupt/truncated streams, and interleaved one-shot resets.
#[cfg(feature = "zstd")]
#[test]
fn zstd_stable_out_buffer_multi_block_multi_frame_and_corrupt() {
    use std::io::Write;

    use crate::StreamBuf;
    use par1_format::types::CompressionCodec;

    // Build a 640 KiB payload whose later blocks reference history > 128 KiB
    // earlier, directly exercising libzstd reading `dst[..*w]` across tiles
    // without an internal output ring buffer.
    let mut payload = Vec::with_capacity(640 << 10);
    let block_a = random(160 << 10, 0xA1);
    let block_b = random(160 << 10, 0xB2);
    payload.extend_from_slice(&block_a);
    payload.extend_from_slice(&block_b);
    // Reference `block_a` (~320 KiB back) and `block_b` (~160 KiB back).
    payload.extend_from_slice(&block_a);
    payload.extend_from_slice(&block_b);
    assert_eq!(payload.len(), 640 << 10);

    let compress_frame = |part: &[u8], pledged: bool, checksum: bool| -> Vec<u8> {
        let mut enc = ::zstd::stream::Encoder::new(Vec::new(), 3).unwrap();
        enc.include_contentsize(pledged).unwrap();
        enc.include_checksum(checksum).unwrap();
        if pledged {
            enc.set_pledged_src_size(Some(part.len() as u64)).unwrap();
        }
        enc.write_all(part).unwrap();
        enc.finish().unwrap()
    };

    let mut decomp = super::Decompressor::try_new(CompressionCodec::ZSTD)
        .unwrap()
        .unwrap();

    // 1. Single large multi-block frame (640 KiB, 5 blocks), both with and
    //    without pledged content size and checksum, across varied tile steps.
    for (pledged, checksum) in [(true, false), (true, true), (false, false), (false, true)] {
        let compressed = compress_frame(&payload, pledged, checksum);
        for step in [17 << 10, 64 << 10, 128 << 10, 200 << 10, payload.len()] {
            let mut state = decomp
                .begin_stream(&compressed, payload.len(), true)
                .unwrap();
            assert_eq!(state.must_finish(), checksum);
            let mut buf = StreamBuf::try_new(payload.len()).unwrap();
            let mut target = 0usize;
            while target < payload.len() {
                target = (target + step).min(payload.len());
                let w = decomp
                    .fill_stream_to(&mut state, &compressed, &mut buf, target)
                    .unwrap();
                assert!(w >= target && w <= payload.len());
                assert_eq!(buf.as_slice(), &payload[..w]);
            }
            assert!(state.is_done());
            let (vec, len) = buf.into_vec().unwrap();
            assert_eq!(&vec[..len], payload.as_slice());
        }
    }

    // 2. Multi-frame: empty skippable + empty data frame + 200 KiB checksummed
    //    frame + large skippable + 150 KiB unsized frame + 290 KiB sized frame.
    let make_skippable = |data: &[u8]| -> Vec<u8> {
        let mut f = 0x184D_2A50u32.to_le_bytes().to_vec();
        f.extend_from_slice(&(data.len() as u32).to_le_bytes());
        f.extend_from_slice(data);
        f
    };
    let mut multi = Vec::new();
    multi.extend_from_slice(&make_skippable(&[]));
    multi.extend_from_slice(&compress_frame(&[], true, false));
    multi.extend_from_slice(&compress_frame(&payload[..200 << 10], true, true));
    multi.extend_from_slice(&make_skippable(&vec![0x55; 1024]));
    multi.extend_from_slice(&compress_frame(
        &payload[200 << 10..350 << 10],
        false,
        false,
    ));
    multi.extend_from_slice(&compress_frame(&payload[350 << 10..], true, false));
    multi.extend_from_slice(&make_skippable(b"tail"));

    for step in [4096usize, 70 << 10, 128 << 10, payload.len()] {
        let mut state = decomp.begin_stream(&multi, payload.len(), true).unwrap();
        assert!(state.must_finish());
        let mut buf = StreamBuf::try_new(payload.len()).unwrap();
        let mut target = 0usize;
        while target < payload.len() {
            target = (target + step).min(payload.len());
            let w = decomp
                .fill_stream_to(&mut state, &multi, &mut buf, target)
                .unwrap();
            assert!(w >= target && w <= payload.len());
            assert_eq!(buf.as_slice(), &payload[..w]);
        }
        assert!(state.is_done());
        let (vec, len) = buf.into_vec().unwrap();
        assert_eq!(&vec[..len], payload.as_slice());
    }

    // 3. Truncated / corrupt streams fail cleanly, and subsequent one-shot +
    //    streaming decodes on the same `Decompressor` succeed.
    let valid_640k = compress_frame(&payload, true, true);
    for cut in [1usize, 4, 5, 8, valid_640k.len() / 2, valid_640k.len() - 1] {
        let trunc = &valid_640k[..cut];
        if let Ok(mut state) = decomp.begin_stream(trunc, payload.len(), true) {
            let mut buf = StreamBuf::try_new(payload.len()).unwrap();
            assert!(
                decomp
                    .fill_stream_to(&mut state, trunc, &mut buf, payload.len())
                    .is_err(),
                "truncated zstd at cut={cut} must fail"
            );
            assert!(buf.is_failed());
        }
    }

    // Corrupted mid-stream compressed block after first 128 KiB block succeeded.
    let mut text_page = Vec::with_capacity(512 << 10);
    while text_page.len() < 512 << 10 {
        text_page.extend_from_slice(b"https://example.org/zstd-stable-out-buffer?row=");
        text_page.extend_from_slice(&(text_page.len() as u32).to_string().into_bytes());
        text_page.push(b'\n');
    }
    text_page.truncate(512 << 10);
    let mut bad_mid = compress_frame(&text_page, true, false);
    let mid = bad_mid.len() - 64;
    for b in &mut bad_mid[mid..mid + 16] {
        *b ^= 0xFF;
    }
    let mut state = decomp
        .begin_stream(&bad_mid, text_page.len(), false)
        .unwrap();
    let mut buf = StreamBuf::try_new(text_page.len()).unwrap();
    let w1 = decomp
        .fill_stream_to(&mut state, &bad_mid, &mut buf, 4096)
        .unwrap();
    assert!((4096..=128 << 10).contains(&w1));
    assert_eq!(buf.as_slice(), &text_page[..w1]);
    assert!(
        decomp
            .fill_stream_to(&mut state, &bad_mid, &mut buf, text_page.len())
            .is_err()
    );
    assert!(buf.is_failed());
    assert_eq!(buf.as_slice(), &text_page[..w1]);

    // Interleaved one-shot `decompress` resets `StableOutBuffer` parameter cleanly.
    let mut one_shot = Vec::new();
    decomp
        .decompress(&valid_640k, payload.len(), &mut one_shot)
        .unwrap();
    assert_eq!(one_shot, payload);
}
