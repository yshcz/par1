//! The dictionary interners: keys stay those of first occurrence, and no
//! value is stored twice, across table growth, new hash multipliers, the
//! switch from the direct table to hashing, `clear` and reuse, and random
//! sequences of calls against a `HashMap` model.

mod env {
    pub(super) fn full() -> bool {
        std::env::var_os("PAR1_FULL_TESTS").is_some()
    }

    pub(super) fn num_cases(default: u64) -> u64 {
        std::env::var("PAR1_CASES")
            .ok()
            .map_or(default, |s| s.parse().expect("PAR1_CASES"))
    }

    /// `native`, or `miri` under Miri, which interprets the code two to three
    /// orders of magnitude slower: it checks the unsafe code on fewer and
    /// smaller cases.
    pub(super) fn or_miri<T>(native: T, miri: T) -> T {
        if cfg!(miri) { miri } else { native }
    }
}

use env::or_miri;

use std::collections::HashMap;
use std::hash::Hash;

use arrow_array::{Array, BinaryViewArray};
use par1_kernel::dict::fixed::DIRECT_MAX_SPAN;
use par1_kernel::dict::{Bits, ByteDictionary, FixedDictionary, FixedValue};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Keys in first-occurrence order.
struct Model<K> {
    keys: HashMap<K, u32>,
    order: Vec<K>,
}

impl<K: Bits + Hash> Model<K> {
    fn new() -> Self {
        Self {
            keys: HashMap::new(),
            order: Vec::new(),
        }
    }

    fn key(&mut self, v: K) -> u32 {
        let next = self.order.len() as u32;
        *self.keys.entry(v).or_insert_with(|| {
            self.order.push(v);
            next
        })
    }

    fn check(&self, dict: &FixedDictionary<K>, ctx: &str) {
        assert_eq!(dict.len(), self.order.len(), "{ctx}");
        let mut page = Vec::new();
        for (key, &v) in self.order.iter().enumerate() {
            assert_eq!(dict.value(key as u32), v, "{ctx}: key {key}");
            v.put_le(&mut page);
        }

        assert_eq!(dict.page_bytes(), page.as_slice(), "{ctx}");
    }
}

/// Interns `values` in calls of `call_len` with `range` hints, checking the
/// keys and the dictionary against `model`.
fn intern<T: FixedValue>(
    dict: &mut FixedDictionary<T::Bits>,
    model: &mut Model<T::Bits>,
    values: &[T],
    call_len: usize,
    range: impl Fn(&[T]) -> Option<(T, T)>,
) where
    T::Bits: Hash,
{
    let mut keys = vec![u32::MAX];
    for call in values.chunks(call_len) {
        dict.intern(call, range(call), &mut keys).unwrap();
    }

    assert_eq!(keys.len(), values.len() + 1);

    for (&v, &k) in values.iter().zip(&keys[1..]) {
        assert_eq!(k, model.key(v.bits()));
    }

    model.check(dict, "");
}

/// Looks up every value of the dictionary, which must find its key and add
/// none.
fn look_up_all<T: FixedValue>(
    dict: &mut FixedDictionary<T::Bits>,
    model: &mut Model<T::Bits>,
    values: &[T],
) where
    T::Bits: Hash,
{
    let len = dict.len();
    intern(dict, model, values, 256, |_| None);
    assert_eq!(dict.len(), len);
}

fn min_max<T: Copy + PartialOrd>(values: &[T]) -> Option<(T, T)> {
    let first = *values.first()?;
    Some(values.iter().fold((first, first), |(lo, hi), &v| {
        (if v < lo { v } else { lo }, if v > hi { v } else { hi })
    }))
}

/// Many hash multipliers on inputs that make long probes for some of them,
/// which pick new multipliers up to the per-chunk limit, at every table size.
#[test]
fn hash_tables_under_new_multipliers_and_growth() {
    let mut rng = StdRng::seed_from_u64(21);
    // Under Miri each size once, of a few blocks at most
    let sizes = or_miri([70, 500, 5000, 12_000], [30, 60, 257, 100]);
    for round in 0..or_miri(100u64, 4) {
        let n = sizes[round as usize % 4];
        let stride = [1i64, 4096, 1 << 32, 0x9e37_79b9][rng.random_range(0..4)];
        let values: Vec<i64> = (0..n).map(|i| i * stride).collect();
        let call_len = [1, 255, 256, 4096][rng.random_range(0..4)];
        let mut dict = FixedDictionary::new();
        let mut model = Model::new();
        for _ in 0..2 {
            intern(&mut dict, &mut model, &values, call_len, |_| None);
            assert!(dict.is_hashed());
            look_up_all(&mut dict, &mut model, &values);

            // The same values in another order find the same keys
            let mut shuffled = values.clone();
            shuffled.reverse();
            look_up_all(&mut dict, &mut model, &shuffled);
            dict.clear();
            assert!(dict.is_empty());
            model = Model::new();
        }

        let values: Vec<i32> = values.iter().map(|&v| v as i32).collect();
        let mut dict = FixedDictionary::new();
        let mut model = Model::new();
        intern(&mut dict, &mut model, &values, call_len, |_| None);
        look_up_all(&mut dict, &mut model, &values);
    }
}

/// Direct tables that widen across calls, then switch to hashing mid-call
/// when the values leave every table of at most `DIRECT_MAX_SPAN`.
#[test]
fn direct_tables_widen_and_switch_to_hashing() {
    let span = DIRECT_MAX_SPAN as i64;
    let mut rng = StdRng::seed_from_u64(22);
    // Under Miri each base once, calls of fewer values, and direct tables of at
    // most 2^16 values before the switch
    let (rounds, call_len, dense_len) = or_miri((40, 300, 2000), (5, 40, 100));
    let reaches = or_miri(vec![10, 1000, span / 4, span / 2], vec![10, 1000, span / 8]);
    for round in 0..rounds {
        let mut dict = FixedDictionary::new();
        let mut model = Model::new();
        let base = [0i64, -1, i64::MIN, i64::MAX - span, 1 << 40][round % 5];
        let mut values = Vec::new();

        // Each call reaches a little further from `base` on both sides
        for &reach in &reaches {
            let call: Vec<i64> = (0..call_len)
                .map(|_| base.wrapping_add(rng.random_range(-reach..=reach)))
                .collect();

            let hint = |c: &[i64]| if round % 2 == 0 { min_max(c) } else { None };
            intern(&mut dict, &mut model, &call, call.len(), hint);
            values.extend(call);
        }

        // Past any direct table: the keys of the direct ones must survive
        let far: Vec<i64> = (0..call_len)
            .map(|i| {
                if i % 2 == 0 {
                    base.wrapping_add(span * 4 + i)
                } else {
                    values[i as usize]
                }
            })
            .collect();

        intern(&mut dict, &mut model, &far, 77, min_max);
        assert!(dict.is_hashed());
        values.extend(far);
        look_up_all(&mut dict, &mut model, &values);

        // Reuse: the other strategy first
        dict.clear();
        let mut model = Model::new();
        intern(
            &mut dict,
            &mut model,
            &values[..or_miri(500, 100)],
            64,
            min_max,
        );
        dict.clear();
        let mut model = Model::new();
        let dense: Vec<i64> = (0..dense_len).map(|i| base.wrapping_add(i % 300)).collect();
        intern(&mut dict, &mut model, &dense, dense.len(), min_max);
        assert!(!dict.is_hashed());
        look_up_all(&mut dict, &mut model, &dense);
    }
}

/// Floats are interned by bits: NaN payloads and both zeros are distinct
/// values, and equal bits are one value however they are hinted.
#[test]
fn float_bits_across_growth_and_reuse() {
    let mut rng = StdRng::seed_from_u64(23);
    let n = or_miri(3000, 100);
    let mut values: Vec<f64> = (0..n as u64)
        .map(|i| f64::from_bits(0x7ff8_0000_0000_0000 | i))
        .chain([0.0, -0.0, f64::INFINITY, -f64::NAN])
        .collect();

    values.extend((0..n).map(|_| rng.random_range(0..500) as f64 / 4.0));
    let mut dict = FixedDictionary::new();
    for _ in 0..3 {
        let mut model = Model::new();
        intern(&mut dict, &mut model, &values, 333, |_| None);
        look_up_all(&mut dict, &mut model, &values);
        dict.clear();
    }

    let float32: Vec<f32> = values
        .iter()
        .map(|&v| f32::from_bits(v.to_bits() as u32))
        .collect();

    let mut dict = FixedDictionary::new();
    let mut model = Model::new();
    intern(&mut dict, &mut model, &float32, 1000, |_| None);
    look_up_all(&mut dict, &mut model, &float32);
}

// Random sequences of `intern` (with right, narrow, wrong and wrapping range
// hints), `reserve` and `clear`, checked against the model after every call.

/// A sequence of calls with values of the integer type `T` of several shapes.
macro_rules! fixed_case {
    ($name:ident, $t:ty, $u:ty) => {
        pub(super) fn $name(seed: u64) {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut dict = FixedDictionary::<<$t as FixedValue>::Bits>::new();
            let mut model = Model::new();
            let mut base: $t = match rng.random_range(0..5) {
                0 => 0,
                1 => <$t>::MIN,
                2 => <$t>::MAX,
                3 => (<$u>::MAX / 2) as $t,
                _ => rng.random(),
            };
            let ops = rng.random_range(1..or_miri(60, 6));
            for op in 0..ops {
                let ctx = format!("seed {seed} op {op}");
                match rng.random_range(0..20) {
                    0 => {
                        dict.clear();
                        model = Model::new();
                        model.check(&dict, &ctx);
                        continue;
                    }
                    1 => {
                        dict.reserve(rng.random_range(0..or_miri(100_000, 5000)));
                        model.check(&dict, &ctx);
                        continue;
                    }
                    2 => base = rng.random(),
                    _ => {}
                }
                // Under Miri at most 257 values
                let n = [0usize, 1, 2, 15, 16, 17, 255, 256, 257, 1000, 4096]
                    [rng.random_range(0..or_miri(11, 9))];
                let span: u64 = [
                    1u64,
                    2,
                    255,
                    1 << 12,
                    (1 << 18) - 1,
                    1 << 18,
                    (1 << 18) + 1,
                    1 << 19,
                    1 << 40,
                    u64::MAX,
                ][rng.random_range(0..10)];
                let mode = rng.random_range(0..6);
                let values: Vec<$t> = (0..n)
                    .map(|i| {
                        let off: u64 = match mode {
                            0 => rng.random_range(0..=span.min(u64::MAX - 1)),
                            // around the base on both sides, wrapping
                            1 => rng
                                .random_range(0..=span.min(1 << 40))
                                .wrapping_sub(span.min(1 << 40) / 2),
                            2 => (i as u64).wrapping_mul(span | 1),
                            3 => (i as u64) << rng.random_range(0..32),
                            4 => [0u64, 1, u64::MAX, 1 << 31, (1 << 31) - 1, 1 << 63]
                                [rng.random_range(0..6)],
                            _ => rng.random(),
                        };
                        (base as $u).wrapping_add(off as $u) as $t
                    })
                    .collect();
                let (mut lo, mut hi) = values
                    .iter()
                    .fold((<$t>::MAX, <$t>::MIN), |(a, b), &v| (a.min(v), b.max(v)));
                let hint = match rng.random_range(0..7) {
                    0 | 1 if !values.is_empty() => Some((lo, hi)),
                    // narrower than the values
                    2 if !values.is_empty() => {
                        lo = lo.saturating_add(1);
                        hi = hi.saturating_sub(1);
                        Some((lo, hi))
                    }
                    // unsigned order on signed bits, or swapped (wrapping)
                    3 if !values.is_empty() => Some((hi, lo)),
                    4 => Some((rng.random(), rng.random())),
                    5 => {
                        let a: $t = rng.random();
                        Some((
                            a,
                            (a as $u).wrapping_add(rng.random_range(0..(1 << 18)) as $u) as $t,
                        ))
                    }
                    _ => None,
                };
                let mut keys = vec![u32::MAX];
                dict.intern(&values, hint, &mut keys).unwrap();
                assert_eq!(keys.len(), values.len() + 1, "{ctx}");
                for (i, (&v, &k)) in values.iter().zip(&keys[1..]).enumerate() {
                    let want = model.key(v.bits());
                    assert_eq!(
                        k,
                        want,
                        "{ctx}: value {i} {v} hint {hint:?} hashed {}",
                        dict.is_hashed()
                    );
                }
                model.check(&dict, &ctx);
            }
        }
    };
}

mod sequences {
    #![allow(
        trivial_numeric_casts,
        reason = "the value type may be its unsigned type"
    )]
    use super::*;

    fixed_case!(case_i32, i32, u32);
    fixed_case!(case_u32, u32, u32);
    fixed_case!(case_i64, i64, u64);
    fixed_case!(case_u64, u64, u64);
}
use sequences::{case_i32, case_i64, case_u32, case_u64};

fn case_u128(seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut dict = FixedDictionary::<u128>::new();
    let mut model = Model::new();
    for op in 0..rng.random_range(1..or_miri(40, 6)) {
        let ctx = format!("seed {seed} op {op}");

        match rng.random_range(0..12) {
            0 => {
                dict.clear();
                model = Model::new();
                continue;
            }
            1 => {
                dict.reserve(rng.random_range(0..or_miri(50_000, 2000)));
                continue;
            }
            _ => {}
        }

        let n = rng.random_range(0..or_miri(3000, 300));
        let shift = rng.random_range(0..120);
        let values: Vec<u128> = (0..n)
            .map(|i| match rng.random_range(0..3) {
                0 => (i as u128) << shift,
                1 => rng.random_range(0..500u128) << 64,
                _ => rng.random(),
            })
            .collect();

        let mut keys = vec![];
        dict.intern(&values, None, &mut keys).unwrap();

        for (&v, &k) in values.iter().zip(&keys) {
            assert_eq!(k, model.key(v), "{ctx}");
        }

        model.check(&dict, &ctx);
    }
}

/// Sequences per test: `PAR1_CASES`, default 40 (1 under Miri), or 300 with
/// `PAR1_FULL_TESTS`.
fn cases() -> u64 {
    env::num_cases(if env::full() { 300 } else { or_miri(40, 1) })
}

#[test]
fn fixed_dictionary_random_sequences_match_a_model() {
    for seed in 0..cases() {
        case_i32(seed);
        case_u32(seed);
        case_i64(seed);
        case_u64(seed);

        if seed % 4 == 0 {
            case_u128(seed);
        }
    }
}

fn byte_value(rng: &mut StdRng, pool: &[Vec<u8>]) -> Vec<u8> {
    if !pool.is_empty() && rng.random_bool(0.7) {
        return pool[rng.random_range(0..pool.len())].clone();
    }

    let len =
        [0usize, 1, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 64, 65, 200][rng.random_range(0..15)];
    let mut v = vec![b'z'; len];

    if len > 0 {
        let k = rng.random_range(0..3);
        for _ in 0..k {
            let at = rng.random_range(0..len);
            v[at] = rng.random();
        }
    }

    v
}

#[test]
fn byte_dictionary_random_sequences_match_a_model() {
    for seed in 0..cases() {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut dict = ByteDictionary::new();
        let mut model: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut order: Vec<Vec<u8>> = vec![];
        let pool: Vec<Vec<u8>> = {
            let mut p = vec![];
            for _ in 0..rng.random_range(0..or_miri(400, 100)) {
                let v = byte_value(&mut rng, &[]);
                p.push(v);
            }

            p
        };

        for op in 0..rng.random_range(1..or_miri(30, 10)) {
            let ctx = format!("seed {seed} op {op}");

            match rng.random_range(0..10) {
                0 => {
                    dict.clear();
                    model.clear();
                    order.clear();
                    continue;
                }
                1 => {
                    dict.reserve(rng.random_range(0..20_000));
                    continue;
                }
                _ => {}
            }

            // Under Miri at most 600 values
            let n = [1usize, 2, 16, 255, 256, 257, 600, 3000][rng.random_range(0..or_miri(8, 7))];
            let vals: Vec<Vec<u8>> = (0..n).map(|_| byte_value(&mut rng, &pool)).collect();
            let mut keys = vec![];

            match rng.random_range(0..3) {
                0 => {
                    let mut data = vec![];
                    let mut offs = vec![0i32];
                    for v in &vals {
                        data.extend_from_slice(v);
                        offs.push(data.len() as i32);
                    }

                    let data = data.into_boxed_slice();
                    dict.intern_offsets(&offs, &data, &mut keys).unwrap();
                }
                1 => {
                    let mut data = vec![];
                    let mut pairs = vec![];
                    for v in &vals {
                        pairs.push([data.len() as u32, (data.len() + v.len()) as u32]);
                        data.extend_from_slice(v);
                    }

                    let data = data.into_boxed_slice();
                    dict.intern_pairs(&pairs, &data, &mut keys).unwrap();
                }
                _ => {
                    let a = BinaryViewArray::from_iter_values(vals.iter());
                    dict.intern_views(a.views(), a.data_buffers(), &mut keys)
                        .unwrap();
                    assert_eq!(a.len(), vals.len());
                }
            }

            for (v, &k) in vals.iter().zip(&keys) {
                let next = order.len() as u32;
                let want = *model.entry(v.clone()).or_insert_with(|| {
                    order.push(v.clone());
                    next
                });

                assert_eq!(k, want, "{ctx}: {v:?}");
            }

            assert_eq!(dict.len(), order.len(), "{ctx}");
            let mut page = dict.page_bytes();
            for (k, v) in order.iter().enumerate() {
                assert_eq!(dict.value(k as u32), v.as_slice(), "{ctx}");
                let l = u32::from_le_bytes(page[..4].try_into().unwrap()) as usize;
                assert_eq!(&page[4..4 + l], v.as_slice());
                page = &page[4 + l..];
            }

            assert!(page.is_empty());
        }
    }
}
