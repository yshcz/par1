//! The byte dictionary's wide blocks on values whose partial hashes collide
//! by construction (same length, first and last 16 bytes; one differing byte at every
//! position), mixed lengths across 8/9, 15/16, 32/33, 64/65, values longer than 64,
//! from offsets, pairs and views, with exact-size buffers ending at a guard page,
//! against a `HashMap` model.

mod env {
    fn parse(name: &str, default: u64) -> u64 {
        std::env::var(name)
            .ok()
            .map_or(default, |s| s.parse().expect(name))
    }

    pub(super) fn seed(default: u64) -> u64 {
        parse("PAR1_SEED", default)
    }

    pub(super) fn num_cases(default: u64) -> u64 {
        parse("PAR1_CASES", default)
    }

    /// `native`, or `miri` under Miri, which interprets the code two to three
    /// orders of magnitude slower: it checks the unsafe code on fewer and
    /// smaller cases.
    pub(super) fn or_miri<T>(native: T, miri: T) -> T {
        if cfg!(miri) { miri } else { native }
    }
}

use std::collections::HashMap;

use arrow_array::BinaryViewArray;
use arrow_buffer::Buffer;
use par1_kernel::dict::ByteDictionary;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use env::or_miri;
use guard::guarded;

/// Copies of bytes whose last byte is the last of readable memory.
#[cfg(not(miri))]
mod guard {
    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut u8, len: usize) -> i32;
        fn getpagesize() -> i32;
    }

    #[cfg(target_os = "macos")]
    const MAP_ANON: i32 = 0x1000;
    #[cfg(not(target_os = "macos"))]
    const MAP_ANON: i32 = 0x20;
    const MAP_PRIVATE: i32 = 0x02;

    /// A copy of bytes whose last byte is the last before an inaccessible page, unmapped
    /// when dropped: the cases map more buffers than a process may keep on Linux.
    pub(super) struct Guarded {
        base: *mut u8,
        len: usize,
        start: *const u8,
        bytes: usize,
    }

    impl std::ops::Deref for Guarded {
        type Target = [u8];

        fn deref(&self) -> &[u8] {
            // SAFETY: the mapping holds `bytes` initialized bytes from `start` until dropped
            unsafe { std::slice::from_raw_parts(self.start, self.bytes) }
        }
    }

    impl Drop for Guarded {
        fn drop(&mut self) {
            // SAFETY: `base` and `len` are a mapping of `mmap` that nothing refers to now
            assert_eq!(unsafe { munmap(self.base, self.len) }, 0);
        }
    }

    /// `bytes` copied so that its last byte is the last before an inaccessible page.
    pub(super) fn guarded(bytes: &[u8]) -> Guarded {
        // SAFETY: libc calls on a fresh anonymous mapping
        unsafe {
            let page = getpagesize() as usize;
            let data_pages = bytes.len().div_ceil(page).max(1);
            let len = (data_pages + 1) * page;
            let base = mmap(std::ptr::null_mut(), len, 3, MAP_PRIVATE | MAP_ANON, -1, 0);
            assert!(!base.is_null() && base as isize != -1);
            assert_eq!(mprotect(base.add(len - page), page, 0), 0);
            let start = base.add(len - page - bytes.len());
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), start, bytes.len());
            Guarded {
                base,
                len,
                start,
                bytes: bytes.len(),
            }
        }
    }
}

/// Miri has neither `getpagesize` nor `mprotect`, but reports any access outside an
/// allocation: a copy of exactly the bytes ends where readable memory ends, and starts
/// where it starts. Its alignment is 1, so under `-Zmiri-symbolic-alignment-check` an
/// access that needs more is reported at every length, where natively the start is as
/// aligned as the length leaves it before the page boundary.
#[cfg(miri)]
mod guard {
    pub(super) fn guarded(bytes: &[u8]) -> Box<[u8]> {
        bytes.into()
    }
}

struct Model {
    map: HashMap<Vec<u8>, u32>,
    order: Vec<Vec<u8>>,
}

impl Model {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: vec![],
        }
    }
    fn key(&mut self, v: &[u8]) -> u32 {
        let next = self.order.len() as u32;
        *self.map.entry(v.to_vec()).or_insert_with(|| {
            self.order.push(v.to_vec());
            next
        })
    }
    fn check(&self, dict: &ByteDictionary, ctx: &str) {
        assert_eq!(dict.len(), self.order.len(), "{ctx}");
        let mut page = vec![];
        for (k, v) in self.order.iter().enumerate() {
            assert_eq!(dict.value(k as u32), v.as_slice(), "{ctx}: key {k}");
            page.extend_from_slice(&(v.len() as u32).to_le_bytes());
            page.extend_from_slice(v);
        }

        assert!(dict.page_bytes() == page.as_slice(), "{ctx}: page");
    }
}

/// Families of values colliding under the head-and-tail hash: one base per length,
/// with one byte changed at each position (under Miri at every 16th and the last),
/// or at the middle positions only.
fn colliding(rng: &mut StdRng, lens: &[usize]) -> Vec<Vec<u8>> {
    let mut out = vec![];
    for &len in lens {
        let base: Vec<u8> = (0..len).map(|_| rng.random_range(b'a'..=b'c')).collect();
        out.push(base.clone());

        let positions = (0..len).filter(|at| or_miri(true, at % 16 == 0 || at + 1 == len));
        for at in positions {
            for b in [0u8, 0xFF] {
                let mut v = base.clone();
                v[at] = b;
                out.push(v);
            }
        }
    }

    out
}

/// Interns `values` in calls of `call` values through `mode`, from a buffer ending
/// at a guard page (or with `tail` bytes after the values), checking every key.
fn run(
    dict: &mut ByteDictionary,
    model: &mut Model,
    values: &[Vec<u8>],
    call: usize,
    mode: u8,
    tail: usize,
    ctx: &str,
) {
    for chunk in values.chunks(call.max(1)) {
        let mut bytes = vec![];
        let mut offsets = vec![0i32];
        for v in chunk {
            bytes.extend_from_slice(v);
            offsets.push(bytes.len() as i32);
        }

        bytes.extend(std::iter::repeat_n(0x55, tail));
        let data = guarded(&bytes);
        let data: &[u8] = &data;
        let mut keys = vec![];

        match mode {
            0 => dict.intern_offsets(&offsets, data, &mut keys).unwrap(),
            1 => {
                let pairs: Vec<[u32; 2]> = offsets
                    .windows(2)
                    .map(|w| [w[0] as u32, w[1] as u32])
                    .collect();
                dict.intern_pairs(&pairs, data, &mut keys).unwrap()
            }
            2 => {
                // pairs in a shuffled order over the same buffer
                let mut idx: Vec<usize> = (0..chunk.len()).collect();
                let mut r = StdRng::seed_from_u64(chunk.len() as u64);
                for i in (1..idx.len()).rev() {
                    idx.swap(i, r.random_range(0..=i));
                }

                let pairs: Vec<[u32; 2]> = idx
                    .iter()
                    .map(|&i| [offsets[i] as u32, offsets[i + 1] as u32])
                    .collect();

                dict.intern_pairs(&pairs, data, &mut keys).unwrap();
                let want: Vec<u32> = idx.iter().map(|&i| model.key(&chunk[i])).collect();
                assert_eq!(keys, want, "{ctx}: shuffled pairs");
                continue;
            }
            _ => {
                let a = BinaryViewArray::from_iter_values(chunk.iter());
                let views: &[u128] = a.views();
                let bufs: Vec<Buffer> = a.data_buffers().to_vec();
                dict.intern_views(views, &bufs, &mut keys).unwrap()
            }
        }

        let want: Vec<u32> = chunk.iter().map(|v| model.key(v)).collect();

        if keys != want {
            let i = keys.iter().zip(&want).position(|(a, b)| a != b).unwrap();
            panic!(
                "{ctx}: mode {mode}: value {i} ({:?}, len {}) got key {} ({:?}) want {}",
                chunk[i],
                chunk[i].len(),
                keys[i],
                dict.value(keys[i]),
                want[i]
            );
        }
    }

    model.check(dict, ctx);
}

#[test]
fn wide_blocks_of_colliding_values() {
    let start = env::seed(0);

    // Under Miri the first two kinds of lengths, fewer of them, the first around
    // the word sizes as the third is
    for seed in start..start + env::num_cases(or_miri(40, 2)) {
        let mut rng = StdRng::seed_from_u64(seed);
        let lens: Vec<usize> = match seed % 4 {
            0 => or_miri(
                (9..=64).collect(),
                vec![8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65],
            ),
            1 => or_miri((65..=130).step_by(3).collect(), vec![65, 128]),
            2 => vec![8, 9, 15, 16, 17, 32, 33, 63, 64, 65],
            _ => (1..=or_miri(8, 3))
                .map(|_| rng.random_range(9..=70))
                .collect(),
        };

        let mut values = colliding(&mut rng, &lens);

        // A few long and short fillers so that blocks are neither short nor mid
        for _ in 0..values.len() / 8 {
            let l = [0usize, 3, 8, 9, 100, 200][rng.random_range(0..6)];
            values.push((0..l).map(|_| rng.random_range(0..=255u8)).collect());
        }

        // Repeats, shuffled
        let n = values.len();

        for _ in 0..n {
            let v = values[rng.random_range(0..n)].clone();
            values.push(v);
        }

        for i in (1..values.len()).rev() {
            values.swap(i, rng.random_range(0..=i));
        }

        // Under Miri two of the four modes per seed, the other two in the next
        let half = 2 * (seed as u8 % 2);
        let modes = or_miri(vec![0, 1, 2, 3], vec![half, half + 1]);
        for mode in modes {
            for &call in or_miri(&[256usize, 1000, 7, 300][..], &[256]) {
                for &tail in &[0usize, 64] {
                    let mut dict = ByteDictionary::new();
                    let mut model = Model::new();
                    let ctx = format!("seed {seed} mode {mode} call {call} tail {tail}");
                    run(&mut dict, &mut model, &values, call, mode, tail, &ctx);

                    // again: every value is found now
                    run(&mut dict, &mut model, &values, call, mode, tail, &ctx);
                    dict.clear();
                    let mut model = Model::new();

                    run(
                        &mut dict,
                        &mut model,
                        &values,
                        call,
                        mode,
                        tail,
                        &format!("{ctx} after clear"),
                    );
                }
            }
        }
    }
}

/// Values equal but for the last byte, of lengths 9..=64, in blocks that take the
/// wide path (every value start has 64 bytes after it), many thousands of them so
/// that 28-bit tags collide by chance, too.
#[test]
fn wide_blocks_last_byte_differs() {
    let mut rng = StdRng::seed_from_u64(99);
    let mut values = vec![];
    // Under Miri the lengths around the word sizes and one byte in 64: too few
    // values for tags to collide by chance
    let lens = or_miri((9..=64).collect(), vec![9, 15, 16, 17, 31, 32, 33, 63, 64]);
    for len in lens {
        let base: Vec<u8> = (0..len).map(|_| rng.random_range(0..=255u8)).collect();

        for b in (0..=255u8).step_by(or_miri(1, 64)) {
            let mut v = base.clone();
            *v.last_mut().unwrap() = b;
            values.push(v);

            // and the first byte, and a middle one
            let mut v = base.clone();
            v[0] = b;
            values.push(v);
            let mut v = base.clone();
            v[len / 2] = b;
            values.push(v);
        }
    }

    // A long value first, so that blocks have 64 bytes after their last start
    for i in (1..values.len()).rev() {
        values.swap(i, rng.random_range(0..=i));
    }

    for mode in [0u8, 1, 2] {
        let mut dict = ByteDictionary::new();
        let mut model = Model::new();
        run(
            &mut dict,
            &mut model,
            &values,
            256,
            mode,
            64,
            &format!("last byte mode {mode}"),
        );

        run(
            &mut dict,
            &mut model,
            &values,
            256,
            mode,
            0,
            &format!("last byte again mode {mode}"),
        );
    }
}
