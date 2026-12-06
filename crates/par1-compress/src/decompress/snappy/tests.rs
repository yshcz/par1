//! The decoder against a byte-at-a-time reference evaluator and against
//! `snap`: streams built element by element (every tag form, offset and
//! length near the bounds of the fast loop), streams `snap` compresses, and
//! malformed streams.

use std::cell::Cell;
use std::mem::MaybeUninit;

use super::*;

/// `full`, or a hundredth of it under Miri.
fn scale(full: usize) -> usize {
    if cfg!(miri) {
        (full / 100).max(2)
    } else {
        full
    }
}

/// Under Miri, only `subset` of the values.
fn sample(value: usize, subset: &[usize]) -> bool {
    !cfg!(miri) || subset.contains(&value)
}

/// xorshift64*, behind a `Cell` so that draws can nest.
struct Rng(Cell<u64>);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(Cell::new(seed | 1))
    }

    fn next(&self) -> u64 {
        let mut x = self.0.get();
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0.set(x);
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// In `0..n`.
    fn below(&self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn bytes(&self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }
}

/// A raw Snappy block built element by element, with the output it
/// decodes to.
#[derive(Default)]
struct Stream {
    body: Vec<u8>,
    out: Vec<u8>,
}

impl Stream {
    /// A literal, its length in the tag if `extra` is 0, else in `extra`
    /// bytes after it (1 to 4, as many as it needs or more).
    fn literal(&mut self, bytes: &[u8], extra: usize) -> &mut Self {
        let n = bytes.len() - 1;
        if extra == 0 {
            assert!(n < 60);
            self.body.push((n as u8) << 2);
        } else {
            assert!(extra == 4 || n < 1 << (8 * extra));
            self.body.push(((59 + extra) as u8) << 2);
            self.body
                .extend_from_slice(&(n as u32).to_le_bytes()[..extra]);
        }
        self.body.extend_from_slice(bytes);
        self.out.extend_from_slice(bytes);
        self
    }

    /// A copy with a `kind`-byte offset: 1 (lengths 4 to 11, offsets
    /// below 2048), 2 or 4.
    fn copy(&mut self, kind: usize, offset: usize, len: usize) -> &mut Self {
        match kind {
            1 => {
                assert!((4..=11).contains(&len) && offset < 2048);
                self.body
                    .push(1 | (((len - 4) as u8) << 2) | (((offset >> 8) as u8) << 5));
                self.body.push(offset as u8);
            }
            2 => {
                assert!((1..=64).contains(&len) && offset < 1 << 16);
                self.body.push(2 | (((len - 1) as u8) << 2));
                self.body.extend_from_slice(&(offset as u16).to_le_bytes());
            }
            _ => {
                assert!((1..=64).contains(&len));
                self.body.push(3 | (((len - 1) as u8) << 2));
                self.body.extend_from_slice(&(offset as u32).to_le_bytes());
            }
        }
        for _ in 0..len {
            self.out.push(self.out[self.out.len() - offset]);
        }
        self
    }

    /// Short literals and copies, enough that the elements before them
    /// run in the fast loop.
    fn padding(&mut self, rng: &Rng) -> &mut Self {
        for _ in 0..12 {
            let bytes = rng.bytes(1 + rng.below(20));
            self.literal(&bytes, 0);
            let offset = 1 + rng.below(self.out.len().min(200));
            self.copy(2, offset, 1 + rng.below(64));
        }
        self
    }

    fn block(&self) -> Vec<u8> {
        let mut block = Vec::new();
        let mut len = self.out.len();
        while len >= 0x80 {
            block.push(len as u8 | 0x80);
            len >>= 7;
        }
        block.push(len as u8);
        block.extend_from_slice(&self.body);
        block
    }
}

/// Decodes a raw block a byte at a time, as the format describes it.
fn reference_decode(block: &[u8]) -> Option<Vec<u8>> {
    let mut len = 0u64;
    let mut r = 0;
    loop {
        let byte = *block.get(r)?;
        len |= u64::from(byte & 0x7F) << (7 * r);
        r += 1;
        if byte < 0x80 {
            break;
        }
        if r == 5 {
            return None;
        }
    }
    if len > u64::from(u32::MAX) {
        return None;
    }

    let len = len as usize;
    let mut out = Vec::new();
    while r < block.len() {
        let tag = block[r];
        r += 1;
        let c = usize::from(tag >> 2);
        let read = |r: &mut usize, n: usize| -> Option<usize> {
            let bytes = block.get(*r..*r + n)?;
            *r += n;
            Some(
                bytes
                    .iter()
                    .rev()
                    .fold(0, |v, &b| (v << 8) | usize::from(b)),
            )
        };
        if tag & 3 == 0 {
            let n = if c < 60 {
                c + 1
            } else {
                read(&mut r, c - 59)? + 1
            };
            out.extend_from_slice(block.get(r..r + n)?);
            r += n;
        } else {
            let (n, offset) = match tag & 3 {
                1 => (4 + (c & 7), (usize::from(tag >> 5) << 8) | read(&mut r, 1)?),
                2 => (c + 1, read(&mut r, 2)?),
                _ => (c + 1, read(&mut r, 4)?),
            };
            if offset == 0 || offset > out.len() {
                return None;
            }
            for _ in 0..n {
                out.push(out[out.len() - offset]);
            }
        }
        if out.len() > len {
            return None;
        }
    }

    (out.len() == len).then_some(out)
}

/// What `snap` decodes `block` to, given the length its preamble records.
fn snap_decode(block: &[u8], len: usize) -> Option<Vec<u8>> {
    let mut out = vec![0; len];
    let n = snap::raw::Decoder::new().decompress(block, &mut out).ok()?;
    (n == len).then_some(out)
}

type Decode = fn(&[u8], &mut [MaybeUninit<u8>]) -> Result<(), String>;

const VARIANTS: [(&str, Decode); 4] = [
    ("1", decompress_with::<1, false>),
    ("2", decompress_with::<2, false>),
    ("1 deferred", decompress_with::<1, true>),
    ("2 deferred", decompress_with::<2, true>),
];

/// Each variant into uninitialised memory and into memory that holds
/// other bytes, which must agree.
fn decode_all(block: &[u8], len: usize) -> Option<Vec<u8>> {
    let mut results = Vec::new();
    for (name, decode) in VARIANTS {
        let mut out = Vec::with_capacity(len);
        let uninit = decode(block, &mut out.spare_capacity_mut()[..len])
            .ok()
            .map(|()| {
                // SAFETY: a successful decode initializes all `len` bytes.
                unsafe { out.set_len(len) };
                out
            });

        let mut filled = vec![MaybeUninit::new(0xA5); len];
        let init = decode(block, &mut filled).ok().map(|()| {
            filled
                .iter()
                // SAFETY: every byte was initialized before and after.
                .map(|b| unsafe { b.assume_init() })
                .collect::<Vec<u8>>()
        });

        assert_eq!(uninit, init, "{name}");
        results.push(uninit);
    }

    let first = results[0].clone();
    for (result, (name, _)) in results.iter().zip(VARIANTS) {
        assert_eq!(result, &first, "{name}");
    }
    first
}

/// Every variant, the reference evaluator and `snap` agree on `block`.
fn check(block: &[u8]) -> Option<Vec<u8>> {
    let expected = reference_decode(block);
    let snap_len = snap::raw::decompress_len(block).ok();
    assert_eq!(
        read_preamble(block).ok().map(|(len, _)| len),
        snap_len.filter(|_| !block.is_empty()),
        "{block:?}"
    );

    let Ok((len, _)) = read_preamble(block) else {
        assert_eq!(expected, None);
        return None;
    };

    // Malformed preambles may claim far more than the body holds.
    if len > 1 << 22 {
        assert_eq!(expected, None);
        return None;
    }

    let got = decode_all(block, len);
    assert_eq!(got, expected, "{block:?}");
    assert_eq!(snap_decode(block, len), expected, "{block:?}");
    got
}

#[test]
fn preamble_as_snap_reads_it() {
    type Case = (&'static [u8], Option<(usize, usize)>);
    let cases: [Case; 9] = [
        (&[0], Some((0, 1))),
        (&[0x80, 0], Some((0, 2))),
        (&[0x81, 0x80, 0x80, 0x80, 0], Some((1, 5))),
        (
            &[0xFF, 0xFF, 0xFF, 0xFF, 0x0F],
            Some((u32::MAX as usize, 5)),
        ),
        (&[0xFF, 0xFF, 0xFF, 0xFF, 0x10], None),
        (&[0x80, 0x80, 0x80, 0x80, 0x80, 0], None),
        (&[0x80], None),
        (&[], None),
        (&[0xE8, 0x07, 0xAA], Some((1000, 2))),
    ];
    for (input, expected) in cases {
        assert_eq!(read_preamble(input).ok(), expected, "{input:?}");
    }

    let rng = Rng::new(7);
    for _ in 0..scale(20_000) {
        let len = 1 + rng.below(7);
        let mut input = rng.bytes(len);
        // Mostly continuation bytes.
        for b in &mut input {
            if rng.below(4) != 0 {
                *b |= 0x80;
            }
        }
        assert_eq!(
            read_preamble(&input).ok().map(|(len, _)| len),
            snap::raw::decompress_len(&input).ok(),
            "{input:?}"
        );
    }
}

/// Every copy form with every offset and length near the 16, 32 and 64
/// byte moves, in the fast loop (with padding after it) and at the end.
#[test]
fn copies_of_every_offset_and_length() {
    let rng = Rng::new(11);
    let history = rng.bytes(300);
    for kind in [1, 2, 4] {
        let lens: Vec<usize> = if kind == 1 {
            (4..=11).collect()
        } else {
            (1..=64).collect()
        };
        let offsets = [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65];
        for offset in (1..=70).filter(|&o| sample(o, &offsets)) {
            for len in lens
                .iter()
                .copied()
                .filter(|&l| kind == 1 || sample(l, &[1, 16, 17, 33, 64]))
            {
                for padded in [false, true] {
                    let mut stream = Stream::default();
                    // A short history, so that copies reach its start.
                    stream.literal(&history[..offset.max(1)], 2);
                    stream.copy(kind, offset, len);
                    if padded {
                        stream.padding(&rng);
                    }
                    let block = stream.block();
                    assert_eq!(
                        check(&block),
                        Some(stream.out.clone()),
                        "{kind} {offset} {len}"
                    );
                }
            }
        }
    }
}

/// Literals of every length to 70 and around 256 and 65536, with the
/// length in the tag and in 1 to 4 bytes, including more than it needs.
#[test]
fn literals_of_every_form() {
    let rng = Rng::new(13);
    let lens = (1..=70).chain([255, 256, 257, 4096, 65535, 65536, 65537, 70_000]);
    for len in lens.filter(|&l| sample(l, &[1, 2, 16, 33, 60, 61, 64, 257, 65537])) {
        let bytes = rng.bytes(len);
        for extra in 0..=4 {
            if (extra == 0 && len > 60) || (extra > 0 && extra < 4 && len > 1 << (8 * extra)) {
                continue;
            }
            for padded in [false, true] {
                let mut stream = Stream::default();
                stream.literal(&bytes, extra);
                if padded {
                    stream.padding(&rng);
                    stream.literal(&bytes, extra);
                    stream.padding(&rng);
                }
                assert_eq!(
                    check(&stream.block()),
                    Some(stream.out.clone()),
                    "{len} {extra}"
                );
            }
        }
    }

    // A literal with a 1-byte length, the last bytes of the block.
    assert_eq!(check(&[1, 0xF0, 0, b'x']), Some(b"x".to_vec()));
}

/// Random elements of every form: long runs of them exercise the fast loop
/// stopping at, and starting again after, elements it does not handle.
#[test]
fn random_streams() {
    let rng = Rng::new(17);
    for round in 0..scale(400).max(7) {
        let mut stream = Stream::default();
        let target = [0, 1, 50, 200, 1000, 5000, scale(70_000)][round % 7];
        stream.literal(&rng.bytes(1 + rng.below(8)), 0);
        while stream.out.len() < target {
            let w = stream.out.len();
            match rng.below(10) {
                0..=3 => {
                    let len = 1 + rng.below(if rng.below(8) == 0 { 300 } else { 60 });
                    let extra = if len > 60 {
                        1 + rng.below(4)
                    } else {
                        [0, 0, 0, 1][rng.below(4)]
                    };
                    let extra = if extra > 0 && extra < 4 && len > 1 << (8 * extra) {
                        4
                    } else {
                        extra
                    };
                    stream.literal(&rng.bytes(len), extra);
                }
                4..=5 => {
                    let offset = 1 + rng.below(w.min(if rng.below(2) == 0 { 16 } else { 2047 }));
                    stream.copy(1, offset, 4 + rng.below(8));
                }
                6..=8 => {
                    let offset = 1 + rng.below(w.min(if rng.below(2) == 0 { 70 } else { 65535 }));
                    stream.copy(2, offset, 1 + rng.below(64));
                }
                _ => {
                    let offset = 1 + rng.below(w);
                    stream.copy(4, offset, 1 + rng.below(64));
                }
            }
        }
        assert_eq!(
            check(&stream.block()),
            Some(stream.out.clone()),
            "round {round}"
        );
    }
}

/// What `snap` compresses: text, runs, short periods and noise.
#[test]
fn snap_streams() {
    let rng = Rng::new(19);
    let mut inputs: Vec<Vec<u8>> = vec![vec![], vec![7], vec![0; scale(100_000)]];
    for period in 1..=20 {
        let unit = rng.bytes(period);
        inputs.push(unit.iter().copied().cycle().take(5000 + period).collect());
    }
    let words: [&[u8]; 6] = [b"http://", b"example.com/", b"?id=", b"&q=", b"page", b"/"];
    let mut text = Vec::new();
    while text.len() < scale(200_000) {
        text.extend_from_slice(words[rng.below(words.len())]);
        if rng.below(3) == 0 {
            text.extend_from_slice(rng.next().to_string().as_bytes());
        }
    }
    inputs.push(text);
    inputs.push(rng.bytes(scale(100_000)));
    let mut mixed = Vec::new();
    for i in 0..scale(300) {
        mixed.extend(rng.bytes(rng.below(100)));
        mixed.extend(std::iter::repeat_n((i % 7) as u8, rng.below(200)));
    }
    inputs.push(mixed);

    let mut encoder = snap::raw::Encoder::new();
    for input in &inputs {
        let block = encoder.compress_vec(input).unwrap();
        assert_eq!(check(&block).as_ref(), Some(input));
        for len in input
            .len()
            .checked_sub(1)
            .into_iter()
            .chain([input.len() + 1])
        {
            let mut out = vec![MaybeUninit::uninit(); len];
            assert!(decompress(&block, &mut out).is_err());
        }
    }
}

/// Truncated, extended and corrupted streams: each variant accepts exactly
/// what `snap` and the reference evaluator accept, with the same bytes.
#[test]
fn malformed_streams() {
    let rng = Rng::new(23);
    let mut encoder = snap::raw::Encoder::new();
    let mut blocks = Vec::new();
    for len in [10, 100, 300, 2000] {
        let mut text = Vec::new();
        while text.len() < len {
            text.extend_from_slice(b"abcabcabd");
            text.extend(rng.bytes(rng.below(5)));
        }
        blocks.push(encoder.compress_vec(&text).unwrap());
    }

    for block in &blocks {
        for end in 0..block.len() {
            check(&block[..end]);
        }

        let mut longer = block.clone();
        longer.push(0);
        assert_eq!(check(&longer), None);

        for _ in 0..scale(3000) {
            let mut bad = block.clone();
            for _ in 0..1 + rng.below(3) {
                let i = rng.below(bad.len());
                bad[i] = match rng.below(3) {
                    0 => rng.next() as u8,
                    1 => bad[i] ^ (1 << rng.below(8)),
                    _ => bad[i].wrapping_add(1),
                };
            }
            check(&bad);
        }
    }

    // Offsets 0 and past the output, in the fast loop and after it.
    let rng = Rng::new(29);
    for offset in [0, 5, 6] {
        for padded in [false, true] {
            let mut stream = Stream::default();
            stream.literal(b"hello", 0);
            // A copy of 4 bytes, with the preamble counting them either way.
            stream
                .body
                .extend_from_slice(&[2 | (3 << 2), offset as u8, 0]);
            let ok = offset != 0 && offset <= 5;
            for _ in 0..4 {
                let byte = if ok {
                    stream.out[stream.out.len() - offset]
                } else {
                    0
                };
                stream.out.push(byte);
            }
            if padded {
                stream.padding(&rng);
            }
            let got = check(&stream.block());
            assert_eq!(got.is_some(), ok, "{offset} {padded}");
        }
    }
}

/// A failed decode into a space whose prefix was initialized leaves the
/// prefix initialized (Miri checks the reads).
#[test]
fn error_keeps_initialized_prefix() {
    let rng = Rng::new(31);
    let mut stream = Stream::default();
    stream.literal(&rng.bytes(40), 0);
    stream.padding(&rng);
    let mut block = stream.block();
    // A copy from before the start, after the padding.
    block.extend_from_slice(&[2, 0xFF, 0xFF]);
    block.extend(stream.body.clone());

    let len = read_preamble(&block).unwrap().0;
    for init in [0, 10, len / 2, len] {
        let mut space = vec![MaybeUninit::<u8>::uninit(); len];
        for b in &mut space[..init] {
            b.write(0x5A);
        }
        // SAFETY: the first `init` bytes were just initialized.
        let mut dst = unsafe { super::super::Dst::partly_init(&mut space, init) };
        assert!(super::super::decompress_snappy(&block, &mut dst).is_err());
        let sum: u64 = space[..init]
            .iter()
            // SAFETY: the decoder keeps the initialized prefix initialized.
            .map(|b| u64::from(unsafe { b.assume_init() }))
            .sum();
        assert!(sum <= 0xFF * init as u64);
    }
}

/// Resumable `fill` matches one-shot decode across arbitrary tile steps and
/// catches trailing/truncated corruption.
#[test]
fn fill_matches_one_shot_across_tile_sizes() {
    let rng = Rng::new(37);
    let mut encoder = snap::raw::Encoder::new();

    let mut payloads = vec![vec![], vec![42], vec![b'z'; scale(80_000)]];
    let mut text = Vec::new();
    while text.len() < scale(96_000) {
        text.extend_from_slice(b"https://example.org/search?q=parquet&p=");
        text.extend_from_slice(rng.next().to_string().as_bytes());
        text.push(b'\n');
    }
    payloads.push(text);
    payloads.push(rng.bytes(scale(40_000)));

    let steps = [1, 7, 16, 63, 64, 65, 128, 1024, 32_768];
    for payload in &payloads {
        let block = encoder.compress_vec(payload).unwrap();
        let (len, preamble) = read_preamble(&block).unwrap();
        assert_eq!(len, payload.len());
        let body = &block[preamble..];

        for &step in steps.iter().filter(|&&s| sample(s, &[1, 64, 1024, 32_768])) {
            let mut out = vec![MaybeUninit::<u8>::uninit(); len];
            let (mut r, mut w) = (0, 0);
            let mut target = 0usize;
            loop {
                target = target.saturating_add(step).min(len);
                fill(body, &mut r, &mut w, &mut out, target).unwrap();
                assert!(w >= target);
                assert!(w <= len);
                // SAFETY: `fill` strictly initializes `out[..w]`.
                let got = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), w) };
                assert_eq!(got, &payload[..w], "step {step} w {w}");
                if target == len {
                    break;
                }
            }
            assert_eq!(r, body.len());
            assert_eq!(w, len);
        }

        // Trailing junk after an otherwise valid stream must be rejected once
        // filled to `len`.
        let mut with_junk = body.to_vec();
        with_junk.push(0x00);
        let mut out = vec![MaybeUninit::<u8>::uninit(); len];
        let (mut r, mut w) = (0, 0);
        assert!(fill(&with_junk, &mut r, &mut w, &mut out, len).is_err());
    }
}

/// Differential test for `pattern64`: verifies SIMD (`pattern64_avx2` on
/// x86_64 with AVX2, `pattern64_neon` on aarch64) and division-free
/// `pattern64_portable` match a byte-at-a-time reference across every offset
/// `1..64`.
#[test]
fn pattern64_matches_reference_all_offsets() {
    let rng = Rng::new(43);
    let seed = rng.bytes(128);

    for offset in 1usize..64 {
        let history_len = offset.max(16);
        let mut expected = vec![0u8; history_len + 64];
        expected[..history_len].copy_from_slice(&seed[..history_len]);
        for i in 0..64 {
            expected[history_len + i] = expected[history_len + i - offset];
        }

        let run = |f: unsafe fn(*mut MaybeUninit<u8>, usize)| -> Vec<u8> {
            let mut buf = vec![MaybeUninit::uninit(); history_len + 64];
            for (dst, &b) in buf[..history_len].iter_mut().zip(&seed[..history_len]) {
                dst.write(b);
            }
            // SAFETY: `offset` is in `1..64`, `history_len >= offset.max(16)`
            // prefix bytes are initialized, and 64 trailing bytes are valid.
            unsafe { f(buf.as_mut_ptr().add(history_len), offset) };
            buf.iter()
                // SAFETY: prefix and 64 written bytes are all initialized.
                .map(|b| unsafe { b.assume_init() })
                .collect()
        };

        assert_eq!(
            run(pattern64_portable),
            expected,
            "pattern64_portable mismatch for offset={offset}"
        );

        #[cfg(all(target_arch = "aarch64", not(miri)))]
        assert_eq!(
            run(pattern64_neon),
            expected,
            "pattern64_neon mismatch for offset={offset}"
        );

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut buf = vec![MaybeUninit::uninit(); history_len + 64];
            for (dst, &b) in buf[..history_len].iter_mut().zip(&seed[..history_len]) {
                dst.write(b);
            }
            // SAFETY: AVX2 support checked above; buffer meets `pattern64` bounds.
            unsafe { pattern64_avx2(buf.as_mut_ptr().add(history_len), offset) };
            let got: Vec<u8> = buf
                .iter()
                // SAFETY: prefix and 64 written bytes are initialized.
                .map(|b| unsafe { b.assume_init() })
                .collect();
            assert_eq!(got, expected, "pattern64_avx2 mismatch for offset={offset}");
        }
    }
}

/// Exercises inline 1-byte-extra literals (`tag == 60 << 2`, lengths `1..=256`)
/// back-to-back, interleaved with short/overlapping copies, and straddling the
/// `fast_loop` / `slow_tag` boundary across all loop variants.
#[test]
fn inline_long_literals_and_boundaries() {
    let rng = Rng::new(47);
    let lens = [
        1usize, 15, 16, 31, 32, 33, 60, 61, 63, 64, 65, 95, 96, 97, 127, 128, 129, 191, 192, 223,
        224, 225, 254, 255, 256,
    ];

    // Back-to-back 61..=256B literals interleaved with short-offset copies.
    let mut stream = Stream::default();
    stream.literal(&rng.bytes(32), 0);
    for &len in &lens {
        stream.literal(&rng.bytes(len), 1);
        let offset = 1 + (len % 15);
        stream.copy(2, offset, 1 + (len % 64));
        stream.literal(&rng.bytes(len), 1);
    }
    // Near-EOF long literals at decreasing tail padding to hit both the inline
    // fast path and the `slow_tag` boundary.
    for tail_pad in [0usize, 1, 16, 32, 64, 66, 132] {
        let mut s = Stream::default();
        s.padding(&rng);
        s.literal(&rng.bytes(200), 1);
        s.literal(&rng.bytes(256), 1);
        if tail_pad > 0 {
            let mut rem = tail_pad;
            while rem > 0 {
                let take = rem.min(60);
                s.literal(&rng.bytes(take), 0);
                rem -= take;
            }
        }
        assert_eq!(
            check(&s.block()),
            Some(s.out.clone()),
            "tail_pad={tail_pad}"
        );
    }
    assert_eq!(check(&stream.block()), Some(stream.out.clone()));

    // Also verify partial streaming targets landing inside inline long literals.
    let block = stream.block();
    let (len, preamble) = read_preamble(&block).unwrap();
    let body = &block[preamble..];
    for step in [17usize, 64, 199, 256, 513] {
        let mut out = vec![MaybeUninit::uninit(); len];
        let (mut r, mut w) = (0, 0);
        let mut target = 0usize;
        loop {
            target = target.saturating_add(step).min(len);
            fill(body, &mut r, &mut w, &mut out, target).unwrap();
            assert!(w >= target && w <= len);
            // SAFETY: `fill` initializes `out[..w]`.
            let got = unsafe { std::slice::from_raw_parts(out.as_ptr().cast::<u8>(), w) };
            assert_eq!(got, &stream.out[..w], "step={step} w={w}");
            if target == len {
                break;
            }
        }
        assert_eq!(r, body.len());
        assert_eq!(w, len);
    }
}

/// On x86_64 hosts with AVX2, `fast_loop_avx2` and `fast_loop_portable` must
/// produce identical `(r, w)` and decoded bytes across all variants.
#[cfg(target_arch = "x86_64")]
#[test]
fn fast_loop_avx2_matches_portable() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }

    let rng = Rng::new(41);
    let mut encoder = snap::raw::Encoder::new();
    let mut text = Vec::new();
    while text.len() < scale(120_000) {
        text.extend_from_slice(b"http://clickbench.example/hits?q=");
        text.extend(rng.bytes(1 + rng.below(24)));
        text.extend(std::iter::repeat_n(b'a', rng.below(40)));
    }

    let mut long_lit = Stream::default();
    long_lit.literal(&rng.bytes(32), 0);
    for len in [61usize, 64, 96, 128, 200, 255, 256] {
        long_lit.literal(&rng.bytes(len), 1);
        long_lit.copy(2, 1 + (len % 15), 48);
    }
    long_lit.padding(&rng);

    let mut inputs = vec![text, rng.bytes(scale(40_000)), long_lit.out.clone()];
    for period in [1, 2, 3, 7, 15, 16, 17, 32, 63] {
        let unit = rng.bytes(period);
        inputs.push(unit.iter().copied().cycle().take(scale(8_000)).collect());
    }

    let mut blocks: Vec<(Vec<u8>, Vec<u8>)> = inputs
        .into_iter()
        .map(|payload| {
            let block = encoder.compress_vec(&payload).unwrap();
            (block, payload)
        })
        .collect();
    blocks.push((long_lit.block(), long_lit.out));

    for (block, payload) in &blocks {
        let (len, preamble) = read_preamble(block).unwrap();
        let src = &block[preamble..];

        let run = |use_avx2: bool, defer: bool, target: usize| -> Vec<u8> {
            let mut dst = vec![MaybeUninit::<u8>::uninit(); len];
            let (mut r, mut w) = (0, 0);
            while w < target && r < src.len() {
                if fast_room::<2>(src.len() - r, len - w) {
                    // SAFETY: `fast_room` guarantees in-bounds reads and writes;
                    // AVX2 availability was checked at the start of the test.
                    let (next_r, next_w) = unsafe {
                        match (use_avx2, defer) {
                            (true, false) => {
                                fast_loop_avx2::<2, false>(src, r, dst.as_mut_ptr(), len, w, target)
                            }
                            (true, true) => {
                                fast_loop_avx2::<2, true>(src, r, dst.as_mut_ptr(), len, w, target)
                            }
                            (false, false) => fast_loop_portable::<2, false>(
                                src,
                                r,
                                dst.as_mut_ptr(),
                                len,
                                w,
                                target,
                            ),
                            (false, true) => fast_loop_portable::<2, true>(
                                src,
                                r,
                                dst.as_mut_ptr(),
                                len,
                                w,
                                target,
                            ),
                        }
                    };
                    r = next_r;
                    w = next_w;
                    if w >= target {
                        break;
                    }
                }
                if r < src.len() {
                    (r, w) = slow_tag(src, &mut dst, r, w).unwrap();
                }
            }
            // SAFETY: `dst[..w]` is strictly initialized.
            unsafe { std::slice::from_raw_parts(dst.as_ptr().cast::<u8>(), w) }.to_vec()
        };

        for defer in [false, true] {
            for target in [len / 4, len / 2, len] {
                let avx2 = run(true, defer, target);
                let portable = run(false, defer, target);
                assert_eq!(avx2, portable, "defer={defer} target={target}");
                assert_eq!(&avx2[..target], &payload[..target]);
            }
        }
    }
}
