//! `Extremes` and the fused PLAIN copy loop's min / max against a naive
//! `min` / `max` over `&[u8]`, checked after every value, on adversarial pools,
//! exhaustive permutations and random walks.

use par1_kernel::plain::bytes::{encode_min_max, encode_pairs_min_max};
use par1_kernel::stats::{Extremes, MinMax, prefix_key};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

mod env {
    pub(super) fn num_cases(default: u64) -> u64 {
        std::env::var("PAR1_CASES")
            .ok()
            .map_or(default, |s| s.parse().expect("PAR1_CASES"))
    }

    /// `native`, or `miri` under Miri, which interprets the code two to three
    /// orders of magnitude slower: it checks the unsafe code on fewer cases.
    pub(super) fn or_miri<T>(native: T, miri: T) -> T {
        if cfg!(miri) { miri } else { native }
    }
}

use env::or_miri;

fn naive<'a>(vals: &[&'a [u8]]) -> (&'a [u8], &'a [u8]) {
    (*vals.iter().min().unwrap(), *vals.iter().max().unwrap())
}

/// Pushes `values` one at a time, checking min and max after each.
fn check_standalone(values: &[Vec<u8>]) {
    let Some(first) = values.first() else { return };
    let mut e = Extremes::new(first);
    assert_eq!((e.min(), e.max()), (&first[..], &first[..]));
    let mut seen: Vec<&[u8]> = vec![first];
    for v in &values[1..] {
        e.push(v);
        seen.push(v);
        let (mn, mx) = naive(&seen);
        assert_eq!(
            (e.min(), e.max()),
            (mn, mx),
            "after {} of {values:?}",
            seen.len()
        );
    }

    // push_with_head with a cached head, as `key_min_max` does
    let mut e = Extremes::new(first);
    let (mut lo, mut hi) = e.heads();
    let mut seen: Vec<&[u8]> = vec![first];
    for v in &values[1..] {
        let p = prefix_key(v);

        if p <= lo || p >= hi {
            e.push_with_head(v, p);
            (lo, hi) = e.heads();
        }

        seen.push(v);
        let (mn, mx) = naive(&seen);

        assert_eq!(
            (e.min(), e.max()),
            (mn, mx),
            "heads, after {} of {values:?}",
            seen.len()
        );
    }
}

/// The fused PLAIN encoder over every prefix of `values`, from an exact-size buffer
/// whose values start after `skip` bytes, through offsets and pairs.
fn check_fused(values: &[Vec<u8>], skip: usize, every_prefix: bool) {
    let mut bytes = vec![0xAAu8; skip];
    let mut offsets = vec![skip as i32];
    for v in values {
        bytes.extend_from_slice(v);
        offsets.push(bytes.len() as i32);
    }

    let data: Box<[u8]> = bytes.into_boxed_slice();
    let pairs: Vec<[u32; 2]> = offsets
        .windows(2)
        .map(|w| [w[0] as u32, w[1] as u32])
        .collect();

    let ks: Vec<usize> = if every_prefix {
        (1..=values.len()).collect()
    } else {
        vec![values.len()]
    };

    for k in ks {
        let seen: Vec<&[u8]> = values[..k].iter().map(|v| &v[..]).collect();
        let (mn, mx) = naive(&seen);
        let get = |m: MinMax| (&data[m.min.0..m.min.1], &data[m.max.0..m.max.1]);
        let mut out = Vec::new();
        let m = encode_min_max(&offsets[..=k], &data, &mut out)
            .unwrap()
            .unwrap();

        assert_eq!(get(m), (mn, mx), "fused offsets, {k} of {values:?}");
        let mut out = Vec::new();
        let m = encode_pairs_min_max(&pairs[..k], &data, &mut out)
            .unwrap()
            .unwrap();

        assert_eq!(get(m), (mn, mx), "fused pairs, {k} of {values:?}");

        // pairs in reverse order (nullable gathers are in order, but any order is valid)
        let rev: Vec<[u32; 2]> = pairs[..k].iter().rev().copied().collect();
        let mut out = Vec::new();
        let m = encode_pairs_min_max(&rev, &data, &mut out)
            .unwrap()
            .unwrap();

        assert_eq!(get(m), (mn, mx), "fused reversed pairs, {k} of {values:?}");
    }
}

fn check_all(values: &[Vec<u8>]) {
    check_standalone(values);
    check_fused(values, 0, true);
    check_fused(values, 5, false);
}

/// A pool built to hit the comparison's corners: prefixes of 0..=48 bytes (around 8,
/// 16, 24 ...) followed by short tails of 0x00 / 0x01 / 0x7F / 0x80 / 0xFE / 0xFF, and
/// truncations.
fn pool(rng: &mut StdRng) -> Vec<Vec<u8>> {
    let alphabet = [0x00u8, 0x01, 0x7F, 0x80, 0xFE, 0xFF];
    let base: Vec<u8> = (0..64)
        .map(|_| alphabet[rng.random_range(0..alphabet.len())])
        .collect();

    let mut out = vec![vec![]];
    for &plen in &[
        0usize, 1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 40, 47, 48,
    ] {
        for _ in 0..3 {
            let mut v = base[..plen].to_vec();
            let tail = rng.random_range(0..20);
            v.extend((0..tail).map(|_| alphabet[rng.random_range(0..alphabet.len())]));
            out.push(v);
        }

        out.push(base[..plen].to_vec());
        let mut v = base[..plen].to_vec();
        v.push(0);
        out.push(v);
        let mut v = base[..plen].to_vec();
        v.push(0xFF);
        out.push(v);
    }

    out
}

fn permutations(n: usize, f: &mut impl FnMut(&[usize])) {
    fn go(a: &mut Vec<usize>, k: usize, f: &mut impl FnMut(&[usize])) {
        if k == a.len() {
            f(a);
            return;
        }

        for i in k..a.len() {
            a.swap(k, i);
            go(a, k + 1, f);
            a.swap(k, i);
        }
    }

    let mut a: Vec<usize> = (0..n).collect();
    go(&mut a, 0, f);
}

#[test]
fn extremes_hand_picked() {
    let p = |n: usize, b: u8| vec![b; n];
    let cat = |a: &[u8], b: &[u8]| [a, b].concat();
    let x16 = p(16, b'x');
    let cases: Vec<Vec<Vec<u8>>> = vec![
        // min == max, then longer / shorter / partial
        vec![p(20, b'a'), p(30, b'a'), p(5, b'a'), p(20, b'a')],
        vec![
            p(24, b'a'),
            cat(&p(16, b'a'), b"b"),
            cat(&p(16, b'a'), b"\0"),
            p(16, b'a'),
        ],
        // common prefix grows as both extremes are replaced
        vec![
            cat(&p(9, b'a'), b"x"),
            cat(&p(9, b'b'), b"y"),
            cat(&p(9, b'a'), b"\0"),
            cat(&p(9, b'a'), b"\xff"),
            cat(&p(9, b'a'), b"\x01"),
        ],
        vec![
            cat(&x16, b"aaaaaaaaaaaaaaaaaaaa1"),
            cat(&x16, b"aaaaaaaaaaaaaaaaaaaa9"),
            cat(&x16, b"aaaaaaaaaaaaaaaaaaaa"),
            cat(&x16, b"aaaaaaaaaaaaaaaaaaaa\xff"),
            cat(&x16, b"aaaaaaaa"),
            cat(&x16, b"aaaaaaaaaaaaaaaaaaaa0"),
        ],
        // ties beyond depth + 16
        vec![
            cat(&p(40, b'q'), b"1"),
            cat(&p(40, b'q'), b"2"),
            cat(&p(40, b'q'), b"0"),
            cat(&p(40, b'q'), b"3"),
            cat(&p(40, b'q'), b""),
            cat(&p(40, b'q'), b"\0\0"),
        ],
        vec![vec![], vec![], vec![0], vec![], vec![0, 0]],
        vec![
            p(8, 0xFF),
            p(7, 0xFF),
            p(9, 0xFF),
            p(8, 0),
            p(7, 0),
            p(9, 0),
            vec![],
        ],
    ];

    for c in &cases {
        check_all(c);
        let mut r = c.clone();
        r.reverse();
        check_all(&r);
        let mut n = 0;

        // Under Miri no permutations: the pools below have them
        if c.len() <= 7 && !cfg!(miri) {
            permutations(c.len(), &mut |perm| {
                let v: Vec<Vec<u8>> = perm.iter().map(|&i| c[i].clone()).collect();
                check_standalone(&v);
                check_fused(&v, 0, true);
                n += 1;
            });
        }
    }
}

#[test]
fn extremes_permutations_of_adversarial_pools() {
    let mut rng = StdRng::seed_from_u64(0x5eed_0005);
    let mut cases = 0u64;
    let rounds = env::num_cases(or_miri(300, 2));

    for _ in 0..rounds {
        let pool = pool(&mut rng);
        let n = rng.random_range(4..=or_miri(6, 4));
        let pick: Vec<Vec<u8>> = (0..n)
            .map(|_| pool[rng.random_range(0..pool.len())].clone())
            .collect();

        permutations(n, &mut |perm| {
            let v: Vec<Vec<u8>> = perm.iter().map(|&i| pick[i].clone()).collect();
            check_standalone(&v);
            check_fused(&v, 0, false);
            cases += 1;
        });
    }

    eprintln!("{cases} permutations");
}

#[test]
fn extremes_random_walks() {
    let mut rng = StdRng::seed_from_u64(0x5eed_1005);
    let rounds = env::num_cases(or_miri(4000, 6));

    for _ in 0..rounds {
        let alpha: Vec<u8> = match rng.random_range(0..3) {
            0 => vec![0, 0xFF],
            1 => vec![b'a', b'b'],
            _ => vec![0, 1, 0x7F, 0x80, 0xFF],
        };

        let base_len = rng.random_range(0..=96);
        let base: Vec<u8> = (0..base_len)
            .map(|_| alpha[rng.random_range(0..alpha.len())])
            .collect();

        let n = rng.random_range(1..or_miri(60, 20));
        let values: Vec<Vec<u8>> = (0..n)
            .map(|_| {
                let keep = rng.random_range(0..=base.len().min(80));
                let mut v = base[..keep].to_vec();

                // occasionally mutate one byte inside the shared part
                if keep > 0 && rng.random_bool(0.2) {
                    let at = rng.random_range(0..keep);
                    v[at] = alpha[rng.random_range(0..alpha.len())];
                }

                let tail = rng.random_range(0..24);
                v.extend((0..tail).map(|_| alpha[rng.random_range(0..alpha.len())]));
                v
            })
            .collect();

        check_standalone(&values);
        check_fused(&values, rng.random_range(0..3), true);
    }
}
