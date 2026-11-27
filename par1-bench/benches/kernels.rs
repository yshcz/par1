//! Benchmarks of the encoding kernels.
//!
//! `PAR1_BENCH_ROWS` overrides the number of values per dataset (default 1,048,576).
//!
//! `PAR1_COMPARE=<name substring | all>` instead times the baseline and new interners on
//! the matching datasets alternately, printing the fastest of `PAR1_REPS` (default 15)
//! runs of each: on a busy machine this is steadier than criterion's means.

use std::cell::OnceCell;
use std::collections::HashSet;
use std::hint::black_box;

use arrow::array::{Array, StringArray, StringViewArray};
use criterion::{Criterion, Throughput, criterion_group};
use par1_kernel::dict::ByteDictionary;
use par1_kernel::plain::bytes as plain_bytes;
use par1_kernel::rle;
use rand::distr::Alphanumeric;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Values passed to the interner per call, as the column encoder does between checks.
const CALL_LEN: usize = 4096;

fn rows() -> usize {
    std::env::var("PAR1_BENCH_ROWS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1 << 20)
}

/// Replica of `ByteArrayInterner` and `DictEncoder::encode` in
/// `parquet/src/arrow/arrow_writer/byte_array.rs`.
mod baseline {
    use arrow::array::ArrayAccessor;

    const SHORT_VALUE_LEN: usize = std::mem::size_of::<u64>() - 1;

    #[derive(Debug, Clone, Copy)]
    struct Entry {
        hash: u64,
        offset_or_inline: OffsetOrInlineView,
        index_in_dict: u64,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct OffsetOrInlineView(u64);

    impl OffsetOrInlineView {
        const INLINE_FLAG: u64 = 1 << 63;
        const LEN_SHIFT: u32 = 56;

        #[inline]
        fn is_non_inlined(self) -> bool {
            (self.0 & Self::INLINE_FLAG) == 0
        }

        #[inline]
        fn new_inlined(value: &[u8]) -> Self {
            let mut buf = [0u8; 8];
            buf[..value.len()].copy_from_slice(value);
            let packed = u64::from_le_bytes(buf);
            Self(Self::INLINE_FLAG | ((value.len() as u64) << Self::LEN_SHIFT) | packed)
        }

        fn maybe_non_inlined_value(self) -> Option<u64> {
            self.is_non_inlined().then_some(self.0)
        }
    }

    fn maybe_inline_value(value: &[u8]) -> Option<OffsetOrInlineView> {
        (value.len() <= SHORT_VALUE_LEN).then(|| OffsetOrInlineView::new_inlined(value))
    }

    #[derive(Debug, Default)]
    pub struct Interner {
        state: ahash::RandomState,
        map: hashbrown::hash_table::HashTable<Entry>,
        pub page: Vec<u8>,
    }

    impl Interner {
        #[inline]
        fn intern(&mut self, value: &[u8]) -> u64 {
            let hash = self.state.hash_one(value);
            let (found_entry, inline) = if let Some(inline) = maybe_inline_value(value) {
                let entry = self
                    .map
                    .find(hash, |header| inline == header.offset_or_inline);
                (entry, Some(inline))
            } else {
                let entry = self.map.find(hash, |header| {
                    if header.hash != hash {
                        return false;
                    }

                    let Some(offset) = header.offset_or_inline.maybe_non_inlined_value() else {
                        return false;
                    };

                    self.is_at(offset, value)
                });

                (entry, None)
            };

            if let Some(entry) = found_entry {
                return entry.index_in_dict;
            }

            self.insert(value, hash, inline)
        }

        #[inline(always)]
        fn is_at(&self, offset: u64, value: &[u8]) -> bool {
            let offset = offset as usize;

            // SAFETY: every value in the page is preceded by its length
            let stored_len = unsafe { self.page.get_unchecked(offset - 4..offset) };

            if u32::from_le_bytes(stored_len.try_into().unwrap()) as usize != value.len() {
                return false;
            }

            // SAFETY: the value at `offset` has the length just checked
            let existing = unsafe { self.page.get_unchecked(offset..offset + value.len()) };
            existing == value
        }

        fn insert(&mut self, value: &[u8], hash: u64, inline: Option<OffsetOrInlineView>) -> u64 {
            assert!(u32::try_from(value.len()).is_ok());
            let key = self.map.len() as u64;
            self.page.reserve(4 + value.len());
            self.page
                .extend_from_slice(&(value.len() as u32).to_le_bytes());
            let offset = self.page.len() as u64;
            self.page.extend_from_slice(value);
            let new_header = Entry {
                hash,
                offset_or_inline: inline.unwrap_or(OffsetOrInlineView(offset)),
                index_in_dict: key,
            };

            self.map
                .insert_unique(hash, new_header, |header| header.hash);
            key
        }
    }

    #[derive(Debug, Default)]
    pub struct DictEncoder {
        pub interner: Interner,
        pub indices: Vec<u64>,
        pub variable_length_bytes: i64,
    }

    impl DictEncoder {
        pub fn encode<T>(&mut self, values: T, indices: &[usize])
        where
            T: ArrayAccessor + Copy,
            T::Item: AsRef<[u8]>,
        {
            self.indices.reserve(indices.len());

            for &idx in indices {
                let value = values.value(idx);
                let interned = self.interner.intern(value.as_ref());
                self.indices.push(interned);
                self.variable_length_bytes += value.as_ref().len() as i64;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Order {
    Uniform,
    Runs,
    Zipf,
}

struct Spec {
    len: usize,
    /// Values have `min_len..=len` bytes if set, else `len`
    min_len: Option<usize>,
    /// `None` for all-distinct values
    cardinality: Option<usize>,
    order: Order,
    /// Values in the dataset instead of [`rows`]
    rows: Option<usize>,
}

impl Spec {
    fn name(&self) -> String {
        let c = match self.cardinality {
            Some(c) => format!("C{c}"),
            None => "unique".to_string(),
        };

        let o = match self.order {
            Order::Uniform => "",
            Order::Runs => "_runs",
            Order::Zipf => "_zipf",
        };

        let r = match self.rows {
            Some(r) => format!("_{}k", r / 1024),
            None => String::new(),
        };

        let l = match self.min_len {
            Some(m) => format!("{m}-{}", self.len),
            None => self.len.to_string(),
        };

        format!("L{l}_{c}{o}{r}")
    }

    fn rows(&self) -> usize {
        self.rows.unwrap_or_else(rows)
    }

    fn build(&self) -> StringArray {
        let rows = self.rows();
        let mut rng = StdRng::seed_from_u64(0x5eed ^ ((self.len as u64) << 32));
        let distinct = self.cardinality.unwrap_or(rows);
        let mut seen = HashSet::with_capacity(distinct);
        let mut values = Vec::with_capacity(distinct);
        while values.len() < distinct {
            let len = match self.min_len {
                Some(m) => rng.random_range(m..=self.len),
                None => self.len,
            };

            let v: String = (&mut rng)
                .sample_iter(Alphanumeric)
                .take(len)
                .map(char::from)
                .collect();

            if seen.insert(v.clone()) {
                values.push(v);
            }
        }

        let mut idx: Vec<usize> = match (self.cardinality, self.order) {
            (None, _) => (0..rows).collect(),
            (Some(c), Order::Uniform | Order::Runs) => {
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

        idx.iter().map(|&i| Some(values[i].as_str())).collect()
    }
}

fn specs() -> Vec<Spec> {
    let mut specs = Vec::new();
    for len in [8, 32, 128] {
        for cardinality in [Some(16), Some(4096), Some(65536), None] {
            specs.push(Spec {
                len,
                min_len: None,
                cardinality,
                order: Order::Uniform,
                rows: None,
            });
        }
    }

    for (len, c, order) in [
        (8, 16, Order::Runs),
        (32, 65536, Order::Runs),
        (32, 65536, Order::Zipf),
    ] {
        specs.push(Spec {
            len,
            min_len: None,
            cardinality: Some(c),
            order,
            rows: None,
        });
    }

    // Mixed lengths within a block, within and across the 16..=32 class
    for (min_len, len, c) in [
        (16, 32, 16),
        (16, 32, 4096),
        (17, 32, 65536),
        (9, 40, 4096),
        (8, 24, 4096),
        (24, 48, 4096),
    ] {
        specs.push(Spec {
            len,
            min_len: Some(min_len),
            cardinality: Some(c),
            order: Order::Uniform,
            rows: None,
        });
    }

    // Almost-unique columns are abandoned after about this many values
    for len in [8, 32] {
        specs.push(Spec {
            len,
            min_len: None,
            cardinality: None,
            order: Order::Uniform,
            rows: Some(16384),
        });
    }

    specs
}

/// Interns `array` as `DictEncoder::encode` does, with a fresh interner as for every
/// column chunk.
fn intern_baseline(array: &StringArray, indices: &[usize], out: &mut Vec<u64>) {
    let mut encoder = baseline::DictEncoder {
        indices: std::mem::take(out),
        ..Default::default()
    };

    encoder.encode(array, indices);
    black_box((encoder.interner.page.len(), encoder.indices.len()));
    *out = encoder.indices;
    out.clear();
}

/// Interns `array` in calls of [`CALL_LEN`] values, as the column encoder does.
fn intern_new(dict: &mut ByteDictionary, array: &StringArray, keys: &mut Vec<u32>) {
    let offsets = array.value_offsets();
    let data = array.value_data();
    let n = array.len();

    for start in (0..n).step_by(CALL_LEN) {
        let end = (start + CALL_LEN).min(n);
        dict.intern_offsets(&offsets[start..=end], data, keys)
            .unwrap();
    }
}

fn bench_intern(c: &mut Criterion) {
    for spec in specs() {
        let rows = spec.rows();
        let data = OnceCell::new();
        let get = || data.get_or_init(|| spec.build());
        let mut group = c.benchmark_group(format!("intern/{}", spec.name()));
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("baseline", |b| {
            let array = get();
            let indices: Vec<usize> = (0..array.len()).collect();
            let mut out = Vec::with_capacity(rows);
            b.iter(|| intern_baseline(array, &indices, &mut out));
        });

        group.bench_function("new", |b| {
            let array = get();
            let mut keys = Vec::with_capacity(rows);
            b.iter(|| {
                let mut dict = ByteDictionary::new();
                intern_new(&mut dict, array, &mut keys);
                black_box((dict.page_bytes().len(), keys.len()));
                keys.clear();
            });
        });

        group.finish();
    }
}

fn bench_intern_views(c: &mut Criterion) {
    for len in [8, 32] {
        let spec = Spec {
            len,
            min_len: None,
            cardinality: Some(4096),
            order: Order::Uniform,
            rows: None,
        };

        let rows = spec.rows();
        let data = OnceCell::new();
        let get = || data.get_or_init(|| StringViewArray::from_iter(spec.build().iter()));
        let mut group = c.benchmark_group(format!("intern_views/{}", spec.name()));
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("new", |b| {
            let array = get();
            let mut keys = Vec::with_capacity(rows);

            b.iter(|| {
                let mut dict = ByteDictionary::new();
                for views in array.views().chunks(CALL_LEN) {
                    dict.intern_views(views, array.data_buffers(), &mut keys)
                        .unwrap();
                }

                black_box((dict.page_bytes().len(), keys.len()));
                keys.clear();
            });
        });

        group.finish();
    }
}

fn bench_hybrid_rle(c: &mut Criterion) {
    let rows = rows();
    let mut rng = StdRng::seed_from_u64(3);
    for bit_width in [1u8, 3, 8, 12, 16, 20, 32] {
        let max = if bit_width == 32 {
            u32::MAX
        } else {
            (1 << bit_width) - 1
        };

        let random: Vec<u32> = (0..rows).map(|_| rng.random_range(0..=max)).collect();
        let mut runs = Vec::with_capacity(rows);
        while runs.len() < rows {
            let v = rng.random_range(0..=max);
            let len = rng.random_range(1..64usize).min(rows - runs.len());
            runs.extend(std::iter::repeat_n(v, len));
        }

        let mut group = c.benchmark_group(format!("hybrid_rle/{bit_width}"));
        group.throughput(Throughput::Elements(rows as u64));

        for (name, values) in [("random", &random), ("runs", &runs)] {
            let mut out = Vec::with_capacity(rle::max_encoded_len(rows, bit_width));
            group.bench_function(name, |b| {
                b.iter(|| {
                    out.clear();
                    rle::encode_hybrid(values, bit_width, &mut out).unwrap();
                    black_box(out.len());
                });
            });
        }

        group.finish();
    }
}

fn bench_plain_bytes(c: &mut Criterion) {
    let rows = rows();

    for len in [8, 32, 128] {
        let spec = Spec {
            len,
            min_len: None,
            cardinality: Some(4096),
            order: Order::Uniform,
            rows: None,
        };

        let data = OnceCell::new();
        let get = || data.get_or_init(|| spec.build());
        let mut group = c.benchmark_group(format!("plain_bytes/{len}"));
        group.throughput(Throughput::Elements(rows as u64));

        // Pages of about 1 MiB, encoded into a reused buffer as the column writer does
        let page_values = (1 << 20) / (len + 4);
        group.bench_function("naive", |b| {
            let array = get();
            let mut out = Vec::new();

            b.iter(|| {
                for start in (0..array.len()).step_by(page_values) {
                    out.clear();

                    for i in start..(start + page_values).min(array.len()) {
                        let v = array.value(i).as_bytes();
                        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                        out.extend_from_slice(v);
                    }

                    black_box(out.len());
                }
            });
        });

        group.bench_function("new", |b| {
            let array = get();
            let offsets = array.value_offsets();
            let mut out = Vec::new();

            b.iter(|| {
                for start in (0..array.len()).step_by(page_values) {
                    out.clear();
                    let end = (start + page_values).min(array.len());
                    plain_bytes::encode(&offsets[start..=end], array.value_data(), &mut out)
                        .unwrap();
                    black_box(out.len());
                }
            });
        });

        group.finish();
    }
}

/// Writes `pages` of values from `array` into segments of 4 MiB, fresh unless `warm`
/// is given, as the column store does, with `write` encoding one page.
fn into_segments(
    array: &StringArray,
    page_values: usize,
    warm: Option<&mut Vec<Vec<u8>>>,
    mut write: impl FnMut(&[i32], &[u8], &mut Vec<u8>),
) {
    const SEGMENT: usize = 4 << 20;
    let mut fresh = Vec::new();
    let segments = match warm {
        Some(w) => {
            w.iter_mut().for_each(Vec::clear);
            w
        }
        None => &mut fresh,
    };

    let offsets = array.value_offsets();
    let mut current = 0;
    for start in (0..array.len()).step_by(page_values) {
        let end = (start + page_values).min(array.len());
        let need = (offsets[end] - offsets[start]) as usize + 4 * (end - start) + 64;

        while current < segments.len()
            && segments[current].capacity() - segments[current].len() < need
        {
            current += 1;
        }

        if current == segments.len() {
            segments.push(Vec::with_capacity(SEGMENT.max(need)));
        }

        write(
            &offsets[start..=end],
            array.value_data(),
            &mut segments[current],
        );
    }

    black_box(segments.len());
}

/// PLAIN encoding of long values into fresh memory, against copies of the same bytes:
/// how much of the encoding is memory traffic.
fn bench_plain_memory(c: &mut Criterion) {
    let rows = rows();

    for (len, nulls) in [(128, false), (128, true), (32, true), (8, true)] {
        let spec = Spec {
            len,
            min_len: None,
            cardinality: None,
            order: Order::Uniform,
            rows: None,
        };

        let array = spec.build();
        let mut rng = StdRng::seed_from_u64(4);
        let valid: Vec<bool> = (0..rows).map(|_| !nulls || rng.random_bool(0.9)).collect();
        let null_buffer = arrow::buffer::NullBuffer::from(valid.clone());
        let mut group = c.benchmark_group(format!(
            "plain_memory/{len}{}",
            if nulls { "_null10" } else { "" }
        ));

        group.throughput(Throughput::Elements(rows as u64));
        let page_values = (1 << 20) / (len + 4);

        if !nulls {
            group.bench_function("memcpy", |b| {
                b.iter(|| {
                    into_segments(&array, page_values, None, |o, d, out| {
                        let bytes = &d[o[0] as usize..o[o.len() - 1] as usize];
                        out.extend_from_slice(bytes);
                        out.extend_from_slice(&bytes[..4 * (o.len() - 1)]);
                    });
                });
            });

            let mut warm = Vec::new();
            group.bench_function("memcpy_warm", |b| {
                b.iter(|| {
                    into_segments(&array, page_values, Some(&mut warm), |o, d, out| {
                        let bytes = &d[o[0] as usize..o[o.len() - 1] as usize];
                        out.extend_from_slice(bytes);
                        out.extend_from_slice(&bytes[..4 * (o.len() - 1)]);
                    });
                });
            });

            group.bench_function("encode_no_stats", |b| {
                b.iter(|| {
                    into_segments(&array, page_values, None, |o, d, out| {
                        plain_bytes::encode(o, d, out).unwrap();
                    });
                });
            });

            group.bench_function("encode", |b| {
                b.iter(|| {
                    into_segments(&array, page_values, None, |o, d, out| {
                        black_box(plain_bytes::encode_min_max(o, d, out).unwrap());
                    });
                });
            });

            let mut warm = Vec::new();

            group.bench_function("encode_warm", |b| {
                b.iter(|| {
                    into_segments(&array, page_values, Some(&mut warm), |o, d, out| {
                        black_box(plain_bytes::encode_min_max(o, d, out).unwrap());
                    });
                });
            });
        } else {
            // Per run of valid values, as before gathering, and gathered
            let mut pairs = Vec::new();
            group.bench_function("per_run", |b| {
                b.iter(|| {
                    let mut row = 0;

                    into_segments(&array, page_values, None, |o, d, out| {
                        let n = o.len() - 1;
                        let nb = null_buffer.slice(row, n);

                        for (s, e) in nb.valid_slices() {
                            black_box(plain_bytes::encode_min_max(&o[s..=e], d, out).unwrap());
                        }

                        row += n;
                    });
                });
            });

            group.bench_function("gathered", |b| {
                b.iter(|| {
                    let mut row = 0;

                    into_segments(&array, page_values, None, |o, d, out| {
                        let n = o.len() - 1;

                        // Branch-free, as the column encoder gathers
                        pairs.clear();
                        pairs.resize(n, [0; 2]);
                        let mut k = 0;
                        for i in 0..n {
                            pairs[k] = [o[i] as u32, o[i + 1] as u32];
                            k += usize::from(valid[row + i]);
                        }

                        pairs.truncate(k);
                        black_box(plain_bytes::encode_pairs_min_max(&pairs, d, out).unwrap());
                        row += n;
                    });
                });
            });
        }

        group.finish();
    }
}

/// Structured strings: `(name, values)` of [`rows`] values each.
fn realistic() -> Vec<(&'static str, StringArray)> {
    let rows = rows();
    let mut rng = StdRng::seed_from_u64(0x0071);
    let url = |rng: &mut StdRng| {
        format!(
            "https://www.example.com/catalog/category-{:03}/products/item-{:08}",
            rng.random_range(0..200),
            rng.random_range(0..100_000_000)
        )
    };

    let varlen = |rng: &mut StdRng| {
        let len = rng.random_range(4..=48);
        rng.sample_iter(Alphanumeric)
            .take(len)
            .map(char::from)
            .collect::<String>()
    };

    let drawn = |rng: &mut StdRng, pool: &[String]| -> Vec<String> {
        (0..rows)
            .map(|_| pool[rng.random_range(0..pool.len())].clone())
            .collect()
    };

    let urls: Vec<String> = (0..rows).map(|_| url(&mut rng)).collect();
    let mut sorted = urls.clone();
    sorted.sort_unstable();
    let url_pool: Vec<String> = (0..4096).map(|_| url(&mut rng)).collect();
    let varlen_uniq: Vec<String> = (0..rows).map(|_| varlen(&mut rng)).collect();
    let varlen_pool: Vec<String> = (0..4096).map(|_| varlen(&mut rng)).collect();
    let url_c4k = drawn(&mut rng, &url_pool);
    let varlen_c4k = drawn(&mut rng, &varlen_pool);
    let array = |v: Vec<String>| StringArray::from(v);

    vec![
        ("urls_sorted", array(sorted)),
        ("urls_uniq", array(urls)),
        ("urls_c4k", array(url_c4k)),
        ("varlen_uniq", array(varlen_uniq)),
        ("varlen_c4k", array(varlen_c4k)),
    ]
}

/// PLAIN encoding of structured strings in pages of about 1 MiB, with and without
/// min / max; and interning them as the column encoder does.
fn bench_realistic(c: &mut Criterion) {
    let rows = rows();
    let data = OnceCell::new();
    let get = || data.get_or_init(realistic);
    let names = [
        "urls_sorted",
        "urls_uniq",
        "urls_c4k",
        "varlen_uniq",
        "varlen_c4k",
    ];

    for (k, name) in names.iter().enumerate() {
        let mut group = c.benchmark_group(format!("plain_stats/{name}"));
        group.throughput(Throughput::Elements(rows as u64));

        for stats in [false, true] {
            group.bench_function(if stats { "min_max" } else { "no_stats" }, |b| {
                let array = &get()[k].1;
                let offsets = array.value_offsets();
                let avg = array.value_data().len() / array.len().max(1);
                let page_values = (1 << 20) / (avg + 4);
                let mut out = Vec::new();

                b.iter(|| {
                    for start in (0..array.len()).step_by(page_values) {
                        out.clear();
                        let end = (start + page_values).min(array.len());
                        let o = &offsets[start..=end];

                        if stats {
                            black_box(
                                plain_bytes::encode_min_max(o, array.value_data(), &mut out)
                                    .unwrap(),
                            );
                        } else {
                            plain_bytes::encode(o, array.value_data(), &mut out).unwrap();
                        }

                        black_box(out.len());
                    }
                });
            });
        }

        group.finish();
        let mut group = c.benchmark_group(format!("intern/{name}"));
        group.throughput(Throughput::Elements(rows as u64));
        group.bench_function("baseline", |b| {
            let array = &get()[k].1;
            let indices: Vec<usize> = (0..array.len()).collect();
            let mut out = Vec::with_capacity(rows);
            b.iter(|| intern_baseline(array, &indices, &mut out));
        });

        group.bench_function("new", |b| {
            let array = &get()[k].1;
            let mut keys = Vec::with_capacity(rows);
            b.iter(|| {
                let mut dict = ByteDictionary::new();
                intern_new(&mut dict, array, &mut keys);
                black_box((dict.page_bytes().len(), keys.len()));
                keys.clear();
            });
        });

        group.finish();
    }
}

criterion_group!(
    benches,
    bench_intern,
    bench_intern_views,
    bench_hybrid_rle,
    bench_plain_bytes,
    bench_plain_memory,
    bench_realistic
);

/// Times baseline and new interning alternately and prints the fastest of `reps` runs of
/// each, which is robust to other load on the machine.
fn compare_intern(filter: &str, reps: usize) {
    for spec in specs() {
        if filter != "all" && !spec.name().contains(filter) {
            continue;
        }

        let rows = spec.rows();
        let array = spec.build();
        let indices: Vec<usize> = (0..array.len()).collect();
        let mut out = Vec::with_capacity(rows);
        let mut keys = Vec::with_capacity(rows);
        let (mut baseline, mut new) = (f64::MAX, f64::MAX);

        for _ in 0..reps {
            let t = std::time::Instant::now();
            intern_baseline(&array, &indices, &mut out);
            baseline = baseline.min(t.elapsed().as_secs_f64());
            let t = std::time::Instant::now();
            let mut dict = ByteDictionary::new();
            intern_new(&mut dict, &array, &mut keys);
            black_box((dict.page_bytes().len(), keys.len()));
            keys.clear();
            new = new.min(t.elapsed().as_secs_f64());
        }

        let ns = |t: f64| t * 1e9 / rows as f64;

        println!(
            "{:<20} baseline {:6.2} ns  new {:6.2} ns  speedup {:5.2}x",
            spec.name(),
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
