//! Benchmarks of the fixed-width dictionary interner against a replica of `DictEncoder`.
//!
//! `PAR1_BENCH_ROWS` overrides the number of values per dataset (default 1,048,576).
//!
//! `PAR1_COMPARE=<name substring | all>` instead times the baseline and new interners on
//! the matching datasets alternately, printing the fastest of `PAR1_REPS` (default 15)
//! runs of each: on a busy machine this is steadier than criterion's means.

use std::collections::HashSet;
use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group};
use par1_kernel::dict::{FixedDictionary, FixedValue};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};

/// Values passed to the interner per call, as the column encoder does between checks.
const CALL_LEN: usize = 4096;

fn rows() -> usize {
    std::env::var("PAR1_BENCH_ROWS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1 << 20)
}

/// Replica of `DictEncoder<T>` in `parquet/src/encodings/encoding/dict_encoder.rs` with
/// the `Interner` of `parquet/src/util/interner.rs`, for INT32, INT64 and DOUBLE.
mod baseline {

    /// `ParquetValueType::as_bytes` of the native types, as an array.
    pub trait Native: Copy {
        type Bytes: AsRef<[u8]>;
        fn as_bytes(&self) -> Self::Bytes;
    }

    macro_rules! native {
        ($($t:ty),*) => {$(
            impl Native for $t {
                type Bytes = [u8; size_of::<$t>()];
                #[inline]
                fn as_bytes(&self) -> Self::Bytes {
                    self.to_ne_bytes()
                }
            }
        )*};
    }
    native!(i32, i64, f64);

    const DEFAULT_DEDUP_CAPACITY: usize = 4096;

    pub struct Interner<T> {
        state: ahash::RandomState,
        dedup: hashbrown::HashTable<u64>,
        uniques: Vec<T>,
        size_in_bytes: usize,
    }

    impl<T: Native> Interner<T> {
        fn new() -> Self {
            Self {
                state: Default::default(),
                dedup: hashbrown::HashTable::with_capacity(DEFAULT_DEDUP_CAPACITY),
                uniques: Vec::new(),
                size_in_bytes: 0,
            }
        }

        #[inline]
        fn intern(&mut self, value: &T) -> u64 {
            let hash = self.state.hash_one(value.as_bytes().as_ref());

            *self
                .dedup
                .entry(
                    hash,
                    |index| {
                        value.as_bytes().as_ref()
                            == self.uniques[*index as usize].as_bytes().as_ref()
                    },
                    |key| {
                        self.state
                            .hash_one(self.uniques[*key as usize].as_bytes().as_ref())
                    },
                )
                .or_insert_with(|| {
                    self.size_in_bytes += size_of::<T>();
                    let key = self.uniques.len() as u64;
                    self.uniques.push(*value);
                    key
                })
                .get()
        }
    }

    pub struct DictEncoder<T> {
        interner: Interner<T>,
        pub indices: Vec<u64>,
    }

    impl<T: Native> DictEncoder<T> {
        pub fn new(indices: Vec<u64>) -> Self {
            Self {
                interner: Interner::new(),
                indices,
            }
        }

        pub fn put(&mut self, values: &[T]) {
            self.indices.reserve(values.len());
            for v in values {
                self.indices.push(self.interner.intern(v));
            }
        }

        /// The PLAIN dictionary page, as `write_dict` encodes it.
        pub fn write_dict(&self) -> Vec<u8> {
            let mut page = Vec::with_capacity(self.interner.uniques.len() * size_of::<T>());
            for v in &self.interner.uniques {
                page.extend_from_slice(v.as_bytes().as_ref());
            }
            page
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    I64,
    I32,
    F64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Dist {
    /// Values in a small offset range, as small integer codes or ids
    Dense,
    /// Random values over the whole type
    Sparse,
    /// Half the distinct values in `0..C / 2`, the rest spread over `0..2^24` and only in
    /// the second half of the data, so the range outgrows the direct table midway
    Widening,
    /// C values in `0..2^bits`
    Gappy(u32),
}

#[derive(Clone, Copy)]
enum Order {
    Random,
    Runs,
    Zipf,
}

struct Spec {
    ty: Ty,
    dist: Dist,
    /// `None` for all-distinct values
    cardinality: Option<usize>,
    order: Order,
    /// Values in the dataset instead of [`rows`]
    rows: Option<usize>,
}

impl Spec {
    fn name(&self) -> String {
        let ty = match self.ty {
            Ty::I64 => "i64",
            Ty::I32 => "i32",
            Ty::F64 => "f64",
        };

        let dist = match self.dist {
            Dist::Dense => "dense",
            Dist::Sparse => "sparse",
            Dist::Widening => "widening",
            Dist::Gappy(bits) => &format!("gappy{bits}"),
        };

        let c = match self.cardinality {
            Some(c) => format!("C{c}"),
            None => "unique".to_string(),
        };

        let o = match self.order {
            Order::Random => "",
            Order::Runs => "_runs",
            Order::Zipf => "_zipf",
        };

        let r = match self.rows {
            Some(r) => format!("_{}k", r / 1024),
            None => String::new(),
        };

        format!("{ty}/{dist}_{c}{o}{r}")
    }

    fn rows(&self) -> usize {
        self.rows.unwrap_or_else(rows)
    }

    /// The distinct values as `i64`, for `i32` within its range.
    fn pool(&self, rng: &mut StdRng, distinct: usize) -> Vec<i64> {
        let mut seen = HashSet::with_capacity(distinct);
        let mut pool = Vec::with_capacity(distinct);
        let mut add = |v: i64, pool: &mut Vec<i64>| {
            if seen.insert(v) {
                pool.push(v);
            }
        };

        match self.dist {
            Dist::Dense => {
                let base = if self.ty == Ty::I32 { -1000 } else { 1_000_000 };
                pool.extend((0..distinct as i64).map(|k| base + k));
                pool.shuffle(rng);
            }
            Dist::Sparse => {
                while pool.len() < distinct {
                    let v = match self.ty {
                        Ty::I32 => i64::from(rng.random::<i32>()),
                        Ty::I64 => rng.random::<i64>(),
                        // Cents up to about 10,000.00
                        Ty::F64 => rng.random_range(0..1 << 20),
                    };

                    add(v, &mut pool);
                }
            }
            Dist::Gappy(bits) => {
                while pool.len() < distinct {
                    add(rng.random_range(0..1 << bits), &mut pool);
                }
            }
            Dist::Widening => {
                pool.extend(0..(distinct / 2) as i64);
                while pool.len() < distinct {
                    add(rng.random_range(0..1 << 24), &mut pool);
                }
            }
        }

        pool
    }

    fn build(&self) -> Vec<i64> {
        let rows = self.rows();
        let seed = self.name().bytes().fold(0x5eed, |h: u64, b| {
            h.wrapping_mul(0x100_0000_01b3) ^ u64::from(b)
        });

        let mut rng = StdRng::seed_from_u64(seed);
        let distinct = self.cardinality.unwrap_or(rows);
        let pool = self.pool(&mut rng, distinct);
        let mut idx: Vec<usize> = match (self.cardinality, self.order) {
            (None, _) => (0..rows).collect(),
            (Some(c), Order::Random | Order::Runs) if self.dist == Dist::Widening => (0..rows)
                .map(|i| {
                    let n = if i < rows / 2 { c / 2 } else { c };
                    rng.random_range(0..n)
                })
                .collect(),
            (Some(c), Order::Random | Order::Runs) => {
                (0..rows).map(|_| rng.random_range(0..c)).collect()
            }
            (Some(c), Order::Zipf) => {
                let mut cdf = Vec::with_capacity(c);
                let mut total = 0.0;
                for k in 1..=c {
                    total += 1.0 / (k as f64).powf(1.1);
                    cdf.push(total);
                }

                (0..rows)
                    .map(|_| {
                        let u = rng.random::<f64>() * total;
                        cdf.partition_point(|&x| x < u).min(c - 1)
                    })
                    .collect()
            }
        };

        if matches!(self.order, Order::Runs) {
            idx.sort_unstable();
        }

        idx.iter().map(|&i| pool[i]).collect()
    }
}

fn specs() -> Vec<Spec> {
    let spec = |ty, dist, cardinality, order, rows| Spec {
        ty,
        dist,
        cardinality,
        order,
        rows,
    };

    let mut specs = Vec::new();
    for ty in [Ty::I64, Ty::I32] {
        for dist in [Dist::Dense, Dist::Sparse] {
            for c in [Some(16), Some(100), Some(4096), Some(65536), None] {
                specs.push(spec(ty, dist, c, Order::Random, None));
            }
        }
    }

    for (dist, c, order) in [
        (Dist::Dense, 100, Order::Runs),
        (Dist::Dense, 4096, Order::Zipf),
        (Dist::Sparse, 16, Order::Runs),
        (Dist::Sparse, 4096, Order::Runs),
        (Dist::Sparse, 65536, Order::Zipf),
        (Dist::Widening, 4096, Order::Random),
    ] {
        specs.push(spec(Ty::I64, dist, Some(c), order, None));
    }

    // Almost-unique columns are abandoned after about this many values
    for (ty, dist) in [
        (Ty::I64, Dist::Dense),
        (Ty::I64, Dist::Sparse),
        (Ty::I32, Dist::Dense),
    ] {
        specs.push(spec(ty, dist, None, Order::Random, Some(16384)));
    }

    // Integers spread over the direct table's largest span and over four times it, and
    // few values over that span in a short chunk, which costs the most to set up
    for (bits, c, rows) in [(18, 4096, None), (20, 4096, None), (18, 16, Some(16384))] {
        specs.push(spec(
            Ty::I64,
            Dist::Gappy(bits),
            Some(c),
            Order::Random,
            rows,
        ));
    }

    for c in [100, 4096] {
        specs.push(spec(Ty::F64, Dist::Sparse, Some(c), Order::Random, None));
    }

    specs
}

/// A dataset in its native type, with the range of each call as the statistics pass
/// computes it.
struct Data<T> {
    values: Vec<T>,
    ranges: Vec<Option<(T, T)>>,
}

impl<T: FixedValue + baseline::Native> Data<T> {
    fn new(values: Vec<T>, range: impl Fn(&[T]) -> Option<(T, T)>) -> Self {
        let ranges = values.chunks(CALL_LEN).map(range).collect();
        Self { values, ranges }
    }

    /// Interns the values as `DictEncoder` does, with a fresh encoder as for every column
    /// chunk.
    fn baseline(&self, out: &mut Vec<u64>) {
        let mut encoder = baseline::DictEncoder::new(std::mem::take(out));
        for chunk in self.values.chunks(CALL_LEN) {
            encoder.put(chunk);
        }

        black_box((encoder.write_dict().len(), encoder.indices.len()));
        *out = encoder.indices;
        out.clear();
    }

    /// Interns the values in calls of [`CALL_LEN`] values, as the column encoder does.
    fn new_dict(&self, keys: &mut Vec<u32>) {
        let mut dict = FixedDictionary::<T::Bits>::new();
        for (chunk, &range) in self.values.chunks(CALL_LEN).zip(&self.ranges) {
            dict.intern(chunk, range, keys).unwrap();
        }

        black_box((dict.page_bytes().len(), keys.len()));
        keys.clear();
    }
}

fn int_range<T: Ord + Copy>(chunk: &[T]) -> Option<(T, T)> {
    Some((*chunk.iter().min()?, *chunk.iter().max()?))
}

enum AnyData {
    I64(Data<i64>),
    I32(Data<i32>),
    F64(Data<f64>),
}

impl AnyData {
    fn new(spec: &Spec) -> Self {
        let v = spec.build();

        match spec.ty {
            Ty::I64 => Self::I64(Data::new(v, int_range)),
            Ty::I32 => Self::I32(Data::new(
                v.into_iter().map(|v| v as i32).collect(),
                int_range,
            )),
            Ty::F64 => Self::F64(Data::new(
                v.into_iter().map(|v| v as f64 / 100.0).collect(),
                |_| None,
            )),
        }
    }

    fn baseline(&self, out: &mut Vec<u64>) {
        match self {
            Self::I64(d) => d.baseline(out),
            Self::I32(d) => d.baseline(out),
            Self::F64(d) => d.baseline(out),
        }
    }

    fn new_dict(&self, keys: &mut Vec<u32>) {
        match self {
            Self::I64(d) => d.new_dict(keys),
            Self::I32(d) => d.new_dict(keys),
            Self::F64(d) => d.new_dict(keys),
        }
    }
}

fn bench_intern(c: &mut Criterion) {
    for spec in specs() {
        let rows = spec.rows();
        let data = AnyData::new(&spec);
        let mut group = c.benchmark_group(format!("intern/{}", spec.name()));
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("baseline", |b| {
            let mut out = Vec::with_capacity(rows);
            b.iter(|| data.baseline(&mut out));
        });

        group.bench_function("new", |b| {
            let mut keys = Vec::with_capacity(rows);
            b.iter(|| data.new_dict(&mut keys));
        });

        group.finish();
    }
}

criterion_group!(benches, bench_intern);

/// Times baseline and new interning alternately and prints the fastest of `reps` runs of
/// each, which is robust to other load on the machine.
fn compare_intern(filter: &str, reps: usize) {
    for spec in specs() {
        let name = spec.name();

        if filter != "all" && !name.contains(filter) {
            continue;
        }

        let rows = spec.rows();
        let data = AnyData::new(&spec);
        let mut out = Vec::with_capacity(rows);
        let mut keys = Vec::with_capacity(rows);
        let (mut baseline, mut new) = (f64::MAX, f64::MAX);

        for _ in 0..reps {
            let t = std::time::Instant::now();
            data.baseline(&mut out);
            baseline = baseline.min(t.elapsed().as_secs_f64());
            let t = std::time::Instant::now();
            data.new_dict(&mut keys);
            new = new.min(t.elapsed().as_secs_f64());
        }

        let ns = |t: f64| t * 1e9 / rows as f64;

        println!(
            "{name:<28} baseline {:6.2} ns  new {:6.2} ns  speedup {:5.2}x",
            ns(baseline),
            ns(new),
            baseline / new
        );
    }
}

fn main() {
    if let Ok(filter) = std::env::var("PAR1_COMPARE") {
        let reps = std::env::var("PAR1_REPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(15);

        compare_intern(&filter, reps);
        return;
    }

    benches();
    Criterion::default().configure_from_args().final_summary();
}
