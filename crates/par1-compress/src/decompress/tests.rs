//! What the public API does not show: xxHash32, the LZ4 sequence scan
//! against `lz4_flex`, both ways of calling inflate, and how many bytes each
//! codec zero-fills.

use std::cell::Cell;

#[cfg(any(feature = "lz4", feature = "flate2"))]
use super::*;

thread_local! {
    static ZEROED: Cell<usize> = const { Cell::new(0) };
}

/// Called by [`Dst::init_to`] with the bytes it zero-fills.
#[cfg(any(
    feature = "snap",
    feature = "lz4",
    feature = "flate2",
    feature = "brotli"
))]
pub(super) fn count_zeroed(n: usize) {
    ZEROED.with(|z| z.set(z.get() + n));
}

/// The bytes zero-filled by `f`, on this thread.
#[cfg(any(feature = "lz4", feature = "flate2"))]
fn zeroed_by<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = ZEROED.with(Cell::get);
    let result = f();
    (result, ZEROED.with(Cell::get) - before)
}

/// xorshift64*.
#[cfg(feature = "lz4")]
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
#[cfg(feature = "flate2")]
fn empty_member() -> Vec<u8> {
    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default())
        .finish()
        .unwrap()
}

/// `decompress_gzip` into `len` uninitialised bytes, in both ways, and the
/// bytes each zero-fills.
#[cfg(feature = "flate2")]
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
#[cfg(feature = "flate2")]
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
#[cfg(feature = "flate2")]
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
