//! Generate flat and nested batches from reproducible seeds. Cases vary
//! data types, values, null patterns, slices, batch boundaries, page versions,
//! codecs, encodings, and Bloom filters. Check each file's invariants and
//! compare leaf levels and values with `parquet::arrow::ArrowWriter`.
//!
//! `PAR1_SEED` sets the first seed (default 0). `PAR1_CASES` sets the number
//! of random cases per test. Set `PAR1_VERBOSE` to print types and options.
//!
//! `PAR1_SEED=1000 PAR1_CASES=5000 cargo test --release -p par1-tests --test writer verification::fuzz::`

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::datatypes::*;
use helpers::flba::{F16, decimal_bound, flba_types};
use helpers::nested::{Shape, random_array, random_type};
use helpers::{concat, env, numeric_array, pick, summarize, supported_types};
use invariants::reference::{
    compare_bloom_filters, compare_levels, run_seeds, try_write_new as write_new,
};
use par1_arrow::schema::arrow_to_parquet_schema;
use par1_arrow::writer::{
    BloomFilterOptions, BloomFilterPosition, BrotliLevel, ColumnOptions, ColumnPath, Compression,
    DataPageVersion, DeltaBinaryPackedOptions, Encoding, GzipLevel, KeyValue, ParquetError,
    ParquetWriter, SortingColumn, StatisticsLevel, WriteOptions, ZstdLevel,
};
use par1_format::errors::ParquetErrorKind;
use par1_format::types::PhysicalType;
use par1_tests::reference::arrow_writer_options_to_parquet;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// Cases run by default, a few seconds in a debug build.
const DEFAULT_CASES: u64 = 40;

const CHARS: &[char] = &[
    'a',
    'b',
    'z',
    '0',
    '\0',
    '\u{7f}',
    '\u{80}',
    'é',
    '\u{7ff}',
    '\u{800}',
    '€',
    '\u{d7ff}',
    '\u{e000}',
    '\u{ffff}',
    '\u{10000}',
    '😀',
    '\u{10ffff}',
];

fn rand_string(rng: &mut StdRng, len: usize) -> String {
    let mode = rng.random_range(0..5);

    (0..len)
        .map(|_| match mode {
            0 => pick(rng, CHARS),
            1 => pick(rng, &['\u{10ffff}', '\u{ffff}', '\u{7f}', '\u{7ff}']),
            2 => (b'a' + rng.random_range(0..3u8)) as char,
            3 => '\u{10ffff}',
            _ => (b'a' + rng.random_range(0..26u8)) as char,
        })
        .collect()
}

fn rand_bytes(rng: &mut StdRng, len: usize) -> Vec<u8> {
    let mode = rng.random_range(0..4);
    (0..len)
        .map(|_| match mode {
            0 => rng.random(),
            1 => 0xFF,
            2 => pick(rng, &[0u8, 0xFF, 1, 0xFE]),
            _ => b'a' + rng.random_range(0..3u8),
        })
        .collect()
}

fn rand_len(rng: &mut StdRng) -> usize {
    match rng.random_range(0..20) {
        0..=5 => rng.random_range(0..4),
        6..=10 => rng.random_range(0..20),
        11..=14 => rng.random_range(55..75),
        15..=17 => rng.random_range(0..200),
        18 => rng.random_range(1000..5000),
        _ => {
            if rng.random_bool(0.1) {
                rng.random_range(100_000..300_000)
            } else {
                rng.random_range(0..40)
            }
        }
    }
}

fn distinct_count(rng: &mut StdRng, n: usize) -> usize {
    let choices = [
        1,
        2,
        3,
        4,
        5,
        8,
        9,
        16,
        17,
        255,
        256,
        257,
        1000,
        4096,
        4097,
        n.max(1),
    ];
    pick(rng, &choices).min(n.max(1))
}

fn byte_pool(rng: &mut StdRng, utf8: bool, distinct: usize) -> Vec<Vec<u8>> {
    let random = |rng: &mut StdRng, len: usize| {
        if utf8 {
            rand_string(rng, len).into_bytes()
        } else {
            rand_bytes(rng, len)
        }
    };

    let base = random(rng, 80);

    // Long values sharing their first and last 16 bytes, which collide under the
    // dictionary's partial hash, next to values of 9 to 15 bytes
    let shared_ends = rng.random_bool(0.15);
    let structured = !shared_ends && rng.random_bool(0.2);
    let prefixes: Vec<Vec<u8>> = (0..3)
        .map(|_| {
            let len = pick(rng, &[0, 1, 7, 8, 9, 16, 33, 41, 70]);
            random(rng, len)
        })
        .collect();

    let mut pool: Vec<Vec<u8>> = Vec::with_capacity(distinct);
    let mut huge = 0;
    while pool.len() < distinct {
        let v = match rng.random_range(0..6) {
            // Long shared prefixes, values that are prefixes of one another, and
            // variable-length tails
            _ if structured => {
                let mut v = prefixes[rng.random_range(0..prefixes.len())].clone();

                match rng.random_range(0..3) {
                    0 => v.extend(format!("{:08}", rng.random_range(0..100_000_000)).bytes()),
                    1 => v.extend(rng.random_range(0..100_000).to_string().bytes()),
                    _ => {
                        let l = rng.random_range(0..40);
                        v.extend(random(rng, l));
                    }
                }

                v
            }
            _ if shared_ends && rng.random_bool(0.8) => {
                format!("https://example.com/{:08}/index.html", pool.len()).into_bytes()
            }
            _ if shared_ends => format!("mid-{:07}", rng.random_range(0..10_000_000)).into_bytes(),
            0 => {
                let mut l = rng.random_range(0..=base.len());
                while utf8 && std::str::from_utf8(&base[..l]).is_err() {
                    l -= 1;
                }
                base[..l].to_vec()
            }
            1 => {
                let mut v = base.clone();
                let l = rng.random_range(0..3);
                v.extend(random(rng, l));
                v
            }
            _ => {
                let mut len = rand_len(rng);

                // A few values larger than any page limit are enough
                huge += usize::from(len >= 100_000);

                if huge > 3 && len >= 100_000 {
                    len %= 5000;
                }

                random(rng, len)
            }
        };

        pool.push(v);
    }

    pool.sort();
    pool
}

fn null_mask(rng: &mut StdRng, n: usize) -> Option<Vec<bool>> {
    match rng.random_range(0..7) {
        0 | 1 => None,
        2 => Some(vec![true; n]),
        3 => Some(vec![false; n]),
        4 => {
            let mut v = Vec::with_capacity(n);
            while v.len() < n {
                let b = rng.random_bool(0.5);
                let run = rng.random_range(1..200);
                v.extend(std::iter::repeat_n(b, run));
            }

            v.truncate(n);
            Some(v)
        }
        _ => {
            let d = pick(rng, &[0.01, 0.5, 0.99]);
            Some((0..n).map(|_| !rng.random_bool(d)).collect())
        }
    }
}

/// `n` values drawn from `pool` in a random order.
fn order<T: Clone>(rng: &mut StdRng, n: usize, pool: &[T]) -> Vec<T> {
    let len = pool.len();
    let mut indices: Vec<usize> = match rng.random_range(0..6) {
        0 | 1 => (0..n).map(|_| rng.random_range(0..len)).collect(),
        2 => {
            let mut v = Vec::with_capacity(n);
            while v.len() < n {
                let i = rng.random_range(0..len);
                v.extend(std::iter::repeat_n(i, rng.random_range(1..500)));
            }

            v.truncate(n);
            v
        }
        3 => (0..n).map(|i| i % len).collect(),
        // Later rows reach further into the pool, so the range of values
        // seen so far widens as the column goes on
        4 => (0..n)
            .map(|i| rng.random_range(0..=(i * len / n.max(1)).min(len - 1)))
            .collect(),
        _ => (0..n).map(|_| rng.random_range(0..len)).collect(),
    };

    match rng.random_range(0..5) {
        0 => indices.sort_unstable(),
        1 => indices.sort_by(|a, b| b.cmp(a)),
        _ => {}
    }

    indices.into_iter().map(|i| pool[i].clone()).collect()
}

/// Distinct-ish integers of some shape: sparse, dense ranges of every size
/// around the direct table's limit, ranges widening around a base, strides,
/// and far-apart clusters, near the extremes of the physical types.
fn int_pool(rng: &mut StdRng, distinct: usize) -> Vec<i64> {
    let base = pick(
        rng,
        &[
            0,
            -1,
            1 << 40,
            i64::MIN,
            i64::MAX - (1 << 19),
            i32::MIN as i64,
            i32::MAX as i64 - 1000,
            u32::MAX as i64 - 50,
            -(1 << 17),
        ],
    );

    let specials = [
        i64::MIN,
        i64::MAX,
        0,
        -1,
        1,
        i32::MIN as i64,
        i32::MAX as i64,
        u32::MAX as i64,
        i8::MIN as i64,
        u8::MAX as i64,
    ];
    let d = distinct as i64;
    let mut pool: Vec<i64> = match rng.random_range(0..6) {
        0 => (0..d).map(|_| rng.random()).collect(),
        1 => {
            let span = pick(
                rng,
                &[
                    1i64,
                    2,
                    16,
                    255,
                    256,
                    1000,
                    65_536,
                    1 << 18,
                    (1 << 18) + 1,
                    1 << 20,
                ],
            );

            (0..d)
                .map(|_| base.wrapping_add(rng.random_range(0..span)))
                .collect()
        }
        2 => {
            let stride = pick(rng, &[1i64, 3, 1000, 1 << 14]);
            (0..d)
                .map(|k| {
                    let side = if k % 2 == 0 { k / 2 } else { -(k + 1) / 2 };
                    base.wrapping_add(side.wrapping_mul(stride))
                })
                .collect()
        }
        3 => {
            let stride = pick(rng, &[1i64, 7, 1 << 20, 0x9e37_79b9_7f4a_7c15u64 as i64]);
            (0..d)
                .map(|k| base.wrapping_add(k.wrapping_mul(stride)))
                .collect()
        }
        4 => (0..d)
            .map(|k| {
                let far = if k % 2 == 0 { 0 } else { 1i64 << 40 };
                base.wrapping_add(far)
                    .wrapping_add(rng.random_range(0..1000))
            })
            .collect(),
        _ => (0..d).collect(),
    };

    if rng.random_bool(0.3) {
        for v in &mut pool {
            if rng.random_bool(0.1) {
                *v = pick(rng, &specials);
            }
        }
    }

    pool
}

const F64_SPECIALS: &[u64] = &[
    0x7ff8_0000_0000_0000,
    0x7ff8_0000_0000_0001,
    0x7ff0_0000_0000_0001,
    0xfff8_0000_0000_0000,
    0xffff_ffff_ffff_ffff,
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x7ff0_0000_0000_0000,
    0xfff0_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x8000_0000_0000_0001,
    0x7fef_ffff_ffff_ffff,
    0xffef_ffff_ffff_ffff,
];

const F32_SPECIALS: &[u32] = &[
    0x7fc0_0000,
    0x7fc0_0001,
    0x7f80_0001,
    0xffc0_0000,
    0xffff_ffff,
    0x0000_0000,
    0x8000_0000,
    0x7f80_0000,
    0xff80_0000,
    0x0000_0001,
    0x8000_0001,
    0x7f7f_ffff,
    0xff7f_ffff,
];

/// Float bit patterns: NaNs with payloads and signs, both zeros, infinities,
/// subnormals and extremes, among random, round and integer values.
fn float_pool(rng: &mut StdRng, distinct: usize, double: bool) -> Vec<u64> {
    let ints = int_pool(rng, distinct);
    let mode = rng.random_range(0..4);
    let specials = rng.random_bool(0.5);

    ints.iter()
        .enumerate()
        .map(|(k, &i)| {
            if specials && rng.random_bool(0.2) {
                return if double {
                    pick(rng, F64_SPECIALS)
                } else {
                    u64::from(pick(rng, F32_SPECIALS))
                };
            }

            let v = match mode {
                0 => rng.random::<f64>() * 2.0 - 1.0,
                1 => k as f64 / 100.0 - 5.0,
                2 => (i % 1_000_000) as f64,
                _ if double => f64::from_bits(rng.random::<u64>()),
                _ => return u64::from(rng.random::<u32>()),
            };

            if double {
                v.to_bits()
            } else {
                u64::from((v as f32).to_bits())
            }
        })
        .collect()
}

fn with_nulls(array: ArrayRef, rng: &mut StdRng) -> ArrayRef {
    let n = array.len();
    let data = array.into_data().into_builder();
    let data = match null_mask(rng, n) {
        Some(m) => data.nulls(Some(arrow::buffer::NullBuffer::from(m))),
        None => data.nulls(None),
    };

    make_array(data.build().unwrap())
}

fn numeric_column(rng: &mut StdRng, dt: &DataType, n: usize) -> ArrayRef {
    let distinct = distinct_count(rng, n);
    let array: ArrayRef = match dt {
        DataType::Float32 | DataType::Float64 => {
            let double = *dt == DataType::Float64;
            let pool = float_pool(rng, distinct, double);
            let bits = order(rng, n, &pool);

            if double {
                Arc::new(Float64Array::from_iter_values(
                    bits.into_iter().map(f64::from_bits),
                ))
            } else {
                let values = bits.into_iter().map(|b| f32::from_bits(b as u32));
                Arc::new(Float32Array::from_iter_values(values))
            }
        }
        DataType::Date64 => {
            let pool = int_pool(rng, distinct);
            Arc::new(Date64Array::from(order(rng, n, &pool)))
        }
        _ => {
            let pool = int_pool(rng, distinct);
            let values: Vec<Option<i64>> = order(rng, n, &pool).into_iter().map(Some).collect();
            numeric_array(dt, &values)
        }
    };

    with_nulls(array, rng)
}

fn byte_column(rng: &mut StdRng, dt: &DataType, n: usize) -> ArrayRef {
    let utf8 = helpers::is_utf8(dt);
    let distinct = distinct_count(rng, n);
    let pool = byte_pool(rng, utf8, distinct);
    let values = order(rng, n, &pool);
    let mask = null_mask(rng, n);
    let mut values: Vec<Option<Vec<u8>>> = values
        .into_iter()
        .enumerate()
        .map(|(i, v)| match &mask {
            Some(m) if !m[i] => None,
            _ => Some(v),
        })
        .collect();

    // A leaf of millions of values under long lists can hold more bytes than
    // 32-bit offsets address: shorten its values to fit rather than fail
    let total: usize = values.iter().flatten().map(Vec::len).sum();
    let narrow = matches!(dt, DataType::Utf8 | DataType::Binary);

    if narrow && total > i32::MAX as usize {
        let cap = i32::MAX as usize / n.max(1);

        for v in values.iter_mut().flatten() {
            let mut len = v.len().min(cap);
            while utf8 && std::str::from_utf8(&v[..len]).is_err() {
                len -= 1;
            }
            v.truncate(len);
        }
    }

    helpers::byte_array(dt, &values)
}

fn bool_column(rng: &mut StdRng, n: usize) -> ArrayRef {
    let p = pick(rng, &[0.0, 0.01, 0.5, 0.99, 1.0]);
    let values: Vec<bool> = match rng.random_range(0..4) {
        0 => {
            let mut v = Vec::with_capacity(n);
            while v.len() < n {
                let b = rng.random_bool(0.5);
                let run = pick(rng, &[1, 7, 8, 9, 63, 64, 65, 500]);
                v.extend(std::iter::repeat_n(b, run));
            }

            v.truncate(n);
            v
        }
        1 => (0..n).map(|i| i % 2 == 0).collect(),
        _ => (0..n).map(|_| rng.random_bool(p)).collect(),
    };

    with_nulls(Arc::new(BooleanArray::from(values)), rng)
}

/// Decimals of `precision` digits: small and large magnitudes, the
/// extremes of the precision and values near them.
fn decimal_pool(rng: &mut StdRng, distinct: usize, precision: u8) -> Vec<i256> {
    let bound = decimal_bound(precision);
    let wide = |v: i128| -> i256 {
        if precision <= 38 {
            return i256::from_i128(v);
        }

        // Spreads values over the digits above 38 too
        let scale = i256::from_i128(10).pow_wrapping(precision as u32 - 38);
        let tail = i256::from_i128(v.rem_euclid(1 << 20)).wrapping_rem(scale);
        i256::from_i128(v)
            .wrapping_mul(scale)
            .wrapping_add(if v < 0 { tail.wrapping_neg() } else { tail })
    };

    let ints = int_pool(rng, distinct);
    let mode = rng.random_range(0..4);

    ints.into_iter()
        .map(|i| {
            if rng.random_bool(0.05) {
                return wide(pick(rng, &[bound, -bound, 0, -1, 1, bound - 1, 1 - bound]));
            }

            let v = match mode {
                0 => i as i128 % (bound + 1),
                1 => (i as i128).wrapping_mul(1 << 60) % (bound + 1),
                2 => bound - (i as i128).rem_euclid(1000),
                _ => rng.random_range(-bound..=bound),
            };

            wide(v)
        })
        .collect()
}

/// Values of a fixed-length byte array type, as `numeric_column` and
/// `byte_column` make them for the others.
fn flba_column(rng: &mut StdRng, dt: &DataType, n: usize) -> ArrayRef {
    let distinct = distinct_count(rng, n);
    let array: ArrayRef = match dt {
        DataType::FixedSizeBinary(width) => {
            let width = *width as usize;
            let prefix = rand_bytes(rng, width);
            let shared = rng.random_range(0..=width);
            let pool: Vec<Vec<u8>> = (0..distinct)
                .map(|_| {
                    let mut v = rand_bytes(rng, width);
                    if rng.random_bool(0.5) {
                        v[..shared].copy_from_slice(&prefix[..shared]);
                    }
                    v
                })
                .collect();

            let values = order(rng, n, &pool);
            let bytes: Vec<u8> = values.concat();

            Arc::new(FixedSizeBinaryArray::new(
                width as i32,
                arrow::buffer::Buffer::from(bytes),
                None,
            ))
        }
        DataType::Decimal128(p, s) => {
            let pool = decimal_pool(rng, distinct, *p);
            let values = order(rng, n, &pool).into_iter().map(|v| v.as_i128());
            Arc::new(
                Decimal128Array::from_iter_values(values)
                    .with_precision_and_scale(*p, *s)
                    .unwrap(),
            )
        }
        DataType::Decimal256(p, s) => {
            let pool = decimal_pool(rng, distinct, *p);
            Arc::new(
                Decimal256Array::from_iter_values(order(rng, n, &pool))
                    .with_precision_and_scale(*p, *s)
                    .unwrap(),
            )
        }
        DataType::Float16 => {
            const SPECIALS: &[u16] = &[
                0x7E00, 0x7E01, 0x7C01, 0xFE00, 0xFFFF, 0x0000, 0x8000, 0x7C00, 0xFC00, 0x0001,
                0x8001, 0x7BFF, 0xFBFF,
            ];
            let specials = rng.random_bool(0.5);
            let mode = rng.random_range(0..3);
            let pool: Vec<u16> = int_pool(rng, distinct)
                .into_iter()
                .map(|i| match mode {
                    _ if specials && rng.random_bool(0.2) => pick(rng, SPECIALS),
                    0 => i as u16,
                    1 => F16::from_f32((i % 70_000) as f32 / 8.0).to_bits(),
                    _ => F16::from_f32(rng.random::<f32>() * 2.0 - 1.0).to_bits(),
                })
                .collect();

            let values = order(rng, n, &pool).into_iter().map(F16::from_bits);
            Arc::new(Float16Array::from_iter_values(values))
        }
        DataType::Interval(IntervalUnit::YearMonth) => {
            let pool = int_pool(rng, distinct);
            let values = order(rng, n, &pool).into_iter().map(|v| v as i32);
            Arc::new(IntervalYearMonthArray::from_iter_values(values))
        }
        DataType::Interval(IntervalUnit::DayTime) => {
            let pool: Vec<IntervalDayTime> = int_pool(rng, distinct)
                .into_iter()
                .map(|v| IntervalDayTime::new(v as i32, (v >> 32) as i32))
                .collect();
            Arc::new(IntervalDayTimeArray::from_iter_values(order(rng, n, &pool)))
        }
        d => panic!("not a fixed-length type: {d}"),
    };

    with_nulls(array, rng)
}

/// Every type the writer supports.
fn all_types() -> Vec<DataType> {
    let mut types = supported_types();
    types.push(DataType::Boolean);
    types.extend(flba_types());
    types
}

fn column(rng: &mut StdRng, dt: &DataType, n: usize) -> ArrayRef {
    // Built longer and sliced, so that offsets and bit offsets are not zero
    let pre = if rng.random_bool(0.5) {
        rng.random_range(0..13)
    } else {
        0
    };

    let post = if rng.random_bool(0.5) {
        rng.random_range(0..13)
    } else {
        0
    };

    let len = pre + n + post;
    let full = if helpers::byte_types().contains(dt) {
        byte_column(rng, dt, len)
    } else if *dt == DataType::Boolean {
        bool_column(rng, len)
    } else if flba_types().contains(dt) {
        flba_column(rng, dt, len)
    } else {
        numeric_column(rng, dt, len)
    };

    full.slice(pre, n)
}

/// Random writer options, among those the writer supports, some of them
/// for single columns.
fn props(rng: &mut StdRng, columns: &[String]) -> WriteOptions {
    let mut b = WriteOptions::new();

    if rng.random_bool(0.3) {
        b = b.with_dictionary(false);
    }

    if rng.random_bool(0.5) {
        b = b.with_data_page_bytes(pick(rng, &[1, 7, 64, 1000, 4096, 100_000]));
    }

    if rng.random_bool(0.5) {
        b = b.with_data_page_rows(pick(rng, &[1, 2, 7, 64, 333, 4096, 20_000]));
    }

    if rng.random_bool(0.4) {
        b = b.with_dictionary_page_bytes(pick(rng, &[0, 1, 16, 100, 1000, 20_000, 300_000]));
    }

    let stats = [
        StatisticsLevel::Page,
        StatisticsLevel::Page,
        StatisticsLevel::Chunk,
        StatisticsLevel::None,
    ];
    b = b.with_statistics(pick(rng, &stats));

    if rng.random_bool(0.5) {
        b = b.with_page_header_statistics(true);
    }

    if rng.random_bool(0.5) {
        b = b.with_statistics_truncate_length(pick(
            rng,
            &[None, Some(1), Some(2), Some(3), Some(5), Some(64)],
        ));
    }

    if rng.random_bool(0.5) {
        b = b.with_column_index_truncate_length(pick(
            rng,
            &[None, Some(1), Some(2), Some(3), Some(5)],
        ));
    }

    if rng.random_bool(0.5) {
        b = b.with_max_row_group_rows(pick(
            rng,
            &[None, Some(1), Some(3), Some(100), Some(1000), Some(5000)],
        ));
    }

    if rng.random_bool(0.1) {
        b = b.with_max_row_group_bytes(Some(pick(rng, &[1, 1000, 64 << 10, 1 << 20])));
    }

    if rng.random_bool(0.2) {
        b = b.with_offset_index(false);
    }

    if rng.random_bool(0.2) {
        b = b.with_coerce_types(true);
    }

    // Keep the RNG sequence aligned with historical seeds (such as 31002817)
    // that previously drew `write_batch_size` here.
    if rng.random_bool(0.3) {
        let _ = pick(rng, &[1usize, 7, 64, 1024]);
    }

    if rng.random_bool(0.5) {
        b = b.with_data_page_version(DataPageVersion::V2);
    }

    if rng.random_bool(0.6) {
        b = b.with_compression(codec(rng));
    }

    if rng.random_bool(0.2) {
        let threshold = pick(rng, &[0.01, 0.5, 0.9, 1.0, 1.5, 100.0]);
        b = b.with_page_v2_compression_ratio_threshold(threshold);
    }

    // Settings that must not change the encoding
    if rng.random_bool(0.2) {
        b = b.with_encoding(Encoding::PLAIN);
    }

    if rng.random_bool(0.1) {
        b = b
            .with_created_by("fuzz")
            .with_key_value_metadata([KeyValue::new("k".into(), Some("v".to_string()))])
            .with_write_path_in_schema(false);
    }

    if rng.random_bool(0.1) {
        let column = rng.random_range(0..columns.len()) as i32;
        b = b.with_sorting_columns(vec![SortingColumn::new(column, true, false)]);
    }

    for name in columns {
        if !rng.random_bool(0.15) {
            continue;
        }

        let path = ColumnPath::from(name.as_str());
        let col = match rng.random_range(0..9) {
            7 => ColumnOptions::new().with_compression(codec(rng)),
            8 => ColumnOptions::new()
                .with_page_v2_compression_ratio_threshold(pick(rng, &[0.01, 1.0, 2.0])),
            0 => ColumnOptions::new().with_dictionary(rng.random_bool(0.5)),
            1 => ColumnOptions::new().with_dictionary_page_bytes(pick(rng, &[1, 100, 4096])),
            2 => ColumnOptions::new().with_data_page_bytes(pick(rng, &[1, 100, 4096])),
            3 => ColumnOptions::new().with_data_page_rows(pick(rng, &[1, 5, 1000])),
            4 => ColumnOptions::new().with_statistics(pick(rng, &stats)),
            5 => ColumnOptions::new().with_page_header_statistics(rng.random_bool(0.5)),
            _ => ColumnOptions::new().with_encoding(Encoding::PLAIN),
        };
        b = b.with_column(path, col);
    }

    b
}

/// A codec at a random level, among the cheaper ones for brotli, of those
/// whose cargo feature is enabled.
fn codec(rng: &mut StdRng) -> Compression {
    let mut codecs = vec![Compression::UNCOMPRESSED];

    if cfg!(feature = "snap") {
        codecs.extend([Compression::SNAPPY; 2]);
    }

    if cfg!(feature = "zstd") {
        let level = pick(rng, &[-5, 1, 3, 9]);
        codecs.extend([
            Compression::ZSTD(ZstdLevel::default()),
            Compression::ZSTD(ZstdLevel::try_new(level).unwrap()),
        ]);
    }

    if cfg!(feature = "lz4") {
        codecs.extend([Compression::LZ4, Compression::LZ4_RAW]);
    }

    if cfg!(any(
        feature = "flate2-rust_backend",
        feature = "flate2-zlib-rs"
    )) {
        let level = pick(rng, &[0, 1, 6, 9]);
        codecs.push(Compression::GZIP(GzipLevel::try_new(level).unwrap()));
    }

    if cfg!(feature = "brotli") {
        let level = pick(rng, &[0, 1, 4]);
        codecs.push(Compression::BROTLI(BrotliLevel::try_new(level).unwrap()));
    }

    pick(rng, &codecs)
}

fn split(rng: &mut StdRng, batch: &RecordBatch) -> Vec<RecordBatch> {
    let n = batch.num_rows();
    let mut out = vec![];
    let mut at = 0;
    while at < n {
        let take = match rng.random_range(0..4) {
            0 => 0,
            1 => rng.random_range(1..10),
            2 => rng.random_range(1..3000),
            _ => n - at,
        }
        .min(n - at);

        out.push(batch.slice(at, take));
        at += take;
    }

    out
}

/// The input of one case: the schema, the rows, how they are split into
/// batches, and the writer options.
fn case(seed: u64) -> (SchemaRef, RecordBatch, Vec<RecordBatch>, WriteOptions) {
    let mut rng = StdRng::seed_from_u64(seed);
    let ncols = rng.random_range(1..5);
    let n = match rng.random_range(0..6) {
        0 => rng.random_range(0..10),
        1 => rng.random_range(10..300),
        2 => rng.random_range(300..5000),
        3 => rng.random_range(16_000..40_000),
        _ => rng.random_range(1000..20_000),
    };

    let names: Vec<String> = (0..ncols).map(|i| format!("c{i}")).collect();
    let p = props(&mut rng, &names);

    // Tiny limits make a page or row group of every few rows, which costs
    // more per row to write and check
    let paths = || names.iter().map(|n| ColumnPath::from(n.as_str()));
    let tiny = paths()
        .any(|c| p.column_data_page_rows(&c) < 8 || p.column_data_page_bytes(&c) < 100)
        || p.max_row_group_rows().is_some_and(|m| m < 10)
        || p.max_row_group_bytes().is_some_and(|m| m < 10_000);

    let n = if tiny { n.min(3000) } else { n };
    let types = all_types();
    let mut fields = vec![];
    let mut cols = vec![];
    for name in &names {
        let dt = pick(&mut rng, &types.iter().collect::<Vec<_>>()).clone();
        let c = column(&mut rng, &dt, n);
        let nullable = c.null_count() > 0 || rng.random_bool(0.5);
        fields.push(Field::new(name, dt, nullable));
        cols.push(c);
    }

    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), cols).unwrap();
    let batches = split(&mut rng, &batch);
    (schema, batch, batches, p)
}

/// Mixed into the seeds of nested cases.
const NESTED_SALT: u64 = 0x6e65_7374_6564;

/// `array` without nulls.
fn without_nulls(array: ArrayRef) -> ArrayRef {
    if array.null_count() == 0 {
        return array;
    }
    let data = array.into_data().into_builder().nulls(None);
    make_array(data.build().unwrap())
}

/// The input of one case with nested columns, as [`case`] makes them for
/// flat ones.
fn nested_case(seed: u64) -> (SchemaRef, RecordBatch, Vec<RecordBatch>, WriteOptions) {
    let mut rng = StdRng::seed_from_u64(seed ^ NESTED_SALT);
    let ncols = rng.random_range(1..4);
    let n = match rng.random_range(0..6) {
        0 => rng.random_range(0..10),
        1 => rng.random_range(10..300),
        2 | 3 => rng.random_range(300..3000),
        4 => rng.random_range(3000..8000),
        _ => rng.random_range(16_000..24_000),
    };

    let names: Vec<String> = (0..ncols).map(|i| format!("c{i}")).collect();
    let p = props(&mut rng, &names);
    let paths = || names.iter().map(|n| ColumnPath::from(n.as_str()));
    let tiny = paths()
        .any(|c| p.column_data_page_rows(&c) < 8 || p.column_data_page_bytes(&c) < 100)
        || p.max_row_group_rows().is_some_and(|m| m < 10)
        || p.max_row_group_bytes().is_some_and(|m| m < 10_000);

    let n = if tiny { n.min(1500) } else { n };
    let shape = Shape {
        null_density: pick(&mut rng, &[None, None, Some(0.0), Some(0.1), Some(0.5)]),
        max_len: pick(&mut rng, &[0, 1, 3, 5, 9]),
        long: pick(&mut rng, &[0.0, 0.001, 0.02]),
        long_len: pick(&mut rng, &[50, 1000, 20_000]),
        gaps: pick(&mut rng, &[0.0, 0.3, 0.9]),
        slice: pick(&mut rng, &[0.0, 0.3, 0.9]),
    };

    // The reference takes time quadratic in the rows for lists of lists
    let depth = if n > 8000 {
        1
    } else {
        pick(&mut rng, &[1, 2, 2, 3, 4])
    };

    let n = if depth > 2 { n.min(3000) } else { n };
    let shape = Shape {
        long_len: if depth > 1 {
            shape.long_len.min(1000)
        } else {
            shape.long_len
        },
        ..shape
    };

    let types = all_types();
    let mut leaf = |rng: &mut StdRng, dt: &DataType, len: usize, nullable: bool| {
        let c = column(rng, dt, len);
        if nullable { c } else { without_nulls(c) }
    };

    let mut fields = vec![];
    let mut cols = vec![];
    for name in &names {
        let dt = if rng.random_bool(0.8) {
            random_type(&mut rng, depth, &types)
        } else {
            pick(&mut rng, &types.iter().collect::<Vec<_>>()).clone()
        };

        let field = Field::new(name, dt, rng.random_bool(0.6));
        cols.push(random_array(&mut rng, &field, n, &shape, &mut leaf));
        fields.push(field);
    }

    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), cols).unwrap();
    let batches = split(&mut rng, &batch);
    (schema, batch, batches, p)
}

/// Mixed into the seeds of the encodings of a case.
const ENCODING_SALT: u64 = 0x656e_636f_6469_6e67;

fn value_encodings(physical: PhysicalType) -> &'static [Encoding] {
    match physical {
        PhysicalType::BOOLEAN => &[Encoding::PLAIN, Encoding::RLE],
        PhysicalType::INT32 | PhysicalType::INT64 => &[
            Encoding::PLAIN,
            Encoding::DELTA_BINARY_PACKED,
            Encoding::BYTE_STREAM_SPLIT,
        ],
        PhysicalType::FLOAT | PhysicalType::DOUBLE => {
            &[Encoding::PLAIN, Encoding::BYTE_STREAM_SPLIT]
        }
        PhysicalType::INT96 => &[Encoding::PLAIN],
        PhysicalType::BYTE_ARRAY => &[
            Encoding::PLAIN,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::DELTA_BYTE_ARRAY,
        ],
        PhysicalType::FIXED_LEN_BYTE_ARRAY => &[
            Encoding::PLAIN,
            Encoding::DELTA_BYTE_ARRAY,
            Encoding::BYTE_STREAM_SPLIT,
        ],
    }
}

/// `p` with random encodings for some leaf columns, among those the
/// reference accepts for their physical types, and sometimes a random
/// `DELTA_BINARY_PACKED` layout. Drawn from a seed of their own, so that the
/// rest of the case, and the snapshot corpus of [`case`], stay as they were.
fn with_encodings(seed: u64, schema: &Schema, mut p: WriteOptions) -> WriteOptions {
    let mut rng = StdRng::seed_from_u64(seed ^ ENCODING_SALT);

    if rng.random_bool(0.4) {
        return p;
    }

    let parquet = arrow_to_parquet_schema(schema, p.coerce_types(), None).unwrap();

    for c in parquet.columns() {
        if rng.random_bool(0.4) {
            let choices = value_encodings(c.physical_type());
            let path = c.path();
            let col = p
                .column_override(path)
                .cloned()
                .unwrap_or_default()
                .with_encoding(pick(&mut rng, choices));
            p = p.with_column(path.clone(), col);
        }
    }

    if rng.random_bool(0.3) {
        let layouts = [(128, 1), (128, 4), (256, 8), (512, 4), (1024, 32)];
        let (block, miniblocks) = pick(&mut rng, &layouts);
        p = p.with_delta_binary_packed(DeltaBinaryPackedOptions::new(block, miniblocks));
    }

    p
}

/// Mixed into the seeds of the bloom filters of a case.
const BLOOM_SALT: u64 = 0x0062_6c6f_6f6d;

/// `p` with bloom filters for all or some leaf columns of `schema`, or
/// none, and sometimes with distinct counts, drawn from a seed of their own
/// as [`with_encodings`] draws encodings.
fn with_bloom_filters(seed: u64, schema: &Schema, mut p: WriteOptions) -> WriteOptions {
    let mut rng = StdRng::seed_from_u64(seed ^ BLOOM_SALT);

    // Not of `Date64` days, which `parquet` counts as milliseconds
    if rng.random_bool(0.3) && !format!("{schema:?}").contains("Date64") {
        p = p.with_row_group_distinct_counts(true);
    }

    if rng.random_bool(0.5) {
        return p;
    }

    let parquet = arrow_to_parquet_schema(schema, p.coerce_types(), None).unwrap();

    // Without a row count limit, filters sized for a million values, which
    // tiny row groups make costly
    let small_row_groups = p.max_row_group_bytes().is_some_and(|b| b < 100_000);
    let fpps = [0.001, 0.01, 0.05, 0.3, 0.9];
    let ndvs = [1, 2, 100, 3000, 70_000];
    p = p
        .with_bloom_filter_position(match rng.random_bool(0.5) {
            true => BloomFilterPosition::AfterRowGroup,
            false => BloomFilterPosition::End,
        })
        .with_bloom_filter_for_dictionary(rng.random_bool(0.7));

    if rng.random_bool(0.5) {
        let mut bf = BloomFilterOptions::new();

        if rng.random_bool(0.5) {
            bf = bf.with_fpp(pick(&mut rng, &fpps));
        }

        if small_row_groups || rng.random_bool(0.5) {
            bf = bf.with_ndv(pick(&mut rng, &ndvs));
        }

        p = p.with_bloom_filter(Some(bf));
    }

    for c in parquet.columns() {
        let path = c.path();
        let bloom = match rng.random_range(0..5) {
            0 => Some(rng.random_bool(0.6).then(BloomFilterOptions::new)),
            1 => Some(Some(
                BloomFilterOptions::new().with_fpp(pick(&mut rng, &fpps)),
            )),
            2 => Some(Some(
                BloomFilterOptions::new().with_ndv(pick(&mut rng, &ndvs)),
            )),
            3 => Some(Some(
                BloomFilterOptions::new()
                    .with_fpp(pick(&mut rng, &fpps))
                    .with_ndv(pick(&mut rng, &ndvs)),
            )),
            _ => None,
        };

        if let Some(bloom) = bloom {
            let col = p
                .column_override(path)
                .cloned()
                .unwrap_or_default()
                .with_bloom_filter(bloom);
            p = p.with_column(path.clone(), col);
        }
    }

    p
}

/// Mixed into the seeds of the dictionary columns of a case.
const DICTIONARY_SALT: u64 = 0x6469_6374;

/// Whether `parquet`'s reader reads columns of `dictionary` of values of
/// `data_type` back as dictionary arrays.
fn readable_as_dictionary(data_type: &DataType) -> bool {
    use DataType::*;

    match data_type {
        Decimal128(p, _) | Decimal256(p, _) => *p <= 18,
        Boolean | Float16 | Interval(_) | Decimal32(..) | Decimal64(..) => false,
        _ => true,
    }
}

/// `array` as a dictionary array with keys of `key`, its dictionary padded
/// with entries no row refers to, a null entry and entries that repeat
/// others, or `None` if the keys cannot hold its values.
fn as_dictionary(rng: &mut StdRng, array: &ArrayRef, key: &DataType) -> Option<ArrayRef> {
    let packed = DataType::Dictionary(
        Box::new(DataType::UInt32),
        Box::new(array.data_type().clone()),
    );

    let packed = arrow::compute::cast(array, &packed).ok()?;
    let packed = packed.as_dictionary::<UInt32Type>();
    let mut values = Arc::clone(packed.values());
    let mut keys: Vec<Option<u32>> = packed.keys().iter().collect();

    if rng.random_bool(0.5) && !values.is_empty() {
        // Rows refer to copies of their entries
        let n = values.len() as u32;
        values = arrow::compute::concat(&[values.as_ref(), values.as_ref()]).unwrap();

        for k in keys.iter_mut().flatten() {
            if rng.random_bool(0.5) {
                *k += n;
            }
        }
    }

    if rng.random_bool(0.5) {
        let extra = arrow::compute::concat(&[array.slice(0, array.len().min(5)).as_ref()]).unwrap();
        let null = arrow::array::new_null_array(array.data_type(), 1);
        values = arrow::compute::concat(&[null.as_ref(), values.as_ref(), extra.as_ref()]).unwrap();

        for k in keys.iter_mut().flatten() {
            *k += 1;
        }
    }

    let keys = UInt32Array::from(keys);
    let wide: ArrayRef = Arc::new(DictionaryArray::try_new(keys, values).ok()?);
    let target = DataType::Dictionary(Box::new(key.clone()), Box::new(array.data_type().clone()));
    arrow::compute::cast(&wide, &target).ok()
}

/// The case with some of its flat columns as dictionary arrays, drawn from
/// a seed of their own, as [`with_encodings`] draws its encodings.
fn with_dictionaries(
    seed: u64,
    schema: SchemaRef,
    batch: RecordBatch,
    batches: Vec<RecordBatch>,
) -> (SchemaRef, RecordBatch, Vec<RecordBatch>) {
    let mut rng = StdRng::seed_from_u64(seed ^ DICTIONARY_SALT);

    if rng.random_bool(0.6) {
        return (schema, batch, batches);
    }

    let keys = [
        DataType::Int8,
        DataType::Int16,
        DataType::Int32,
        DataType::UInt16,
        DataType::UInt32,
        DataType::Int64,
        DataType::UInt64,
    ];
    let mut fields = vec![];
    let mut columns = vec![];
    for (field, column) in schema.fields().iter().zip(batch.columns()) {
        let dictionary = (readable_as_dictionary(field.data_type()) && rng.random_bool(0.6))
            .then(|| {
                let key = keys[rng.random_range(0..keys.len())].clone();
                as_dictionary(&mut rng, column, &key)
            })
            .flatten();

        match dictionary {
            Some(d) => {
                fields.push(field.as_ref().clone().with_data_type(d.data_type().clone()));
                columns.push(d);
            }
            None => {
                fields.push(field.as_ref().clone());
                columns.push(Arc::clone(column));
            }
        }
    }

    let schema = Arc::new(Schema::new(fields));
    let wrapped = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let mut at = 0;
    let batches = batches
        .iter()
        .map(|b| {
            let slice = wrapped.slice(at, b.num_rows());
            at += b.num_rows();
            slice
        })
        .collect();

    (schema, wrapped, batches)
}

/// Errors of one case; those containing `INFO` are not failures.
fn run_case(seed: u64) -> Vec<String> {
    let (schema, batch, batches, p) = case(seed);
    let p = with_encodings(seed, &schema, p);
    let p = with_bloom_filters(seed, &schema, p);
    let (schema, batch, batches) = with_dictionaries(seed, schema, batch, batches);
    check_case(seed, schema, batch, batches, p)
}

/// Errors of one nested case.
fn run_nested_case(seed: u64) -> Vec<String> {
    let (schema, batch, batches, p) = nested_case(seed);
    let p = with_encodings(seed ^ NESTED_SALT, &schema, p);
    let p = with_bloom_filters(seed ^ NESTED_SALT, &schema, p);
    let (schema, batch, batches) = with_list_views(seed, schema, batch, batches);
    check_case(seed, schema, batch, batches, p)
}

/// Mixed into the seeds of the list views of a case.
const LIST_VIEW_SALT: u64 = 0x7669_6577;

/// `list` as a list view whose lists hold the same values, laid out in the
/// child in reverse order of the lists, after a slot no list refers to.
fn reversed_view(list: &ListArray) -> ArrayRef {
    let offsets = list.value_offsets();
    let values = list.values();
    let mut parts: Vec<ArrayRef> = vec![values.slice(0, values.len().min(1))];
    let mut starts = vec![0i32; list.len()];
    let mut at = parts[0].len() as i32;
    for i in (0..list.len()).rev() {
        let (s, e) = (offsets[i] as usize, offsets[i + 1] as usize);
        parts.push(values.slice(s, e - s));
        starts[i] = at;
        at += (e - s) as i32;
    }

    let refs: Vec<&dyn Array> = parts.iter().map(|p| p.as_ref()).collect();
    let child = arrow::compute::concat(&refs).unwrap();
    let sizes: Vec<i32> = (0..list.len())
        .map(|i| offsets[i + 1] - offsets[i])
        .collect();

    let field = match list.data_type() {
        DataType::List(f) => Arc::clone(f),
        _ => unreachable!("a list"),
    };

    Arc::new(
        ListViewArray::try_new(
            field,
            starts.into(),
            sizes.into(),
            child,
            list.nulls().cloned(),
        )
        .unwrap(),
    )
}

/// The case with some of its top-level `List` columns as list views, drawn
/// from a seed of their own, as [`with_dictionaries`] draws dictionaries.
fn with_list_views(
    seed: u64,
    schema: SchemaRef,
    batch: RecordBatch,
    batches: Vec<RecordBatch>,
) -> (SchemaRef, RecordBatch, Vec<RecordBatch>) {
    let mut rng = StdRng::seed_from_u64(seed ^ LIST_VIEW_SALT);
    let lists = schema
        .fields()
        .iter()
        .any(|f| matches!(f.data_type(), DataType::List(_)));

    if !lists || rng.random_bool(0.3) {
        return (schema, batch, batches);
    }

    let mut fields = vec![];
    let mut columns = vec![];
    for (field, column) in schema.fields().iter().zip(batch.columns()) {
        match (field.data_type(), rng.random_bool(0.7)) {
            (DataType::List(item), true) => {
                let view = reversed_view(column.as_list::<i32>());
                let data_type = DataType::ListView(Arc::clone(item));
                fields.push(field.as_ref().clone().with_data_type(data_type));
                columns.push(view);
            }
            _ => {
                fields.push(field.as_ref().clone());
                columns.push(Arc::clone(column));
            }
        }
    }

    let schema = Arc::new(Schema::new(fields));
    let viewed = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let mut at = 0;
    let batches = batches
        .iter()
        .map(|b| {
            let slice = viewed.slice(at, b.num_rows());
            at += b.num_rows();
            slice
        })
        .collect();

    (schema, viewed, batches)
}

fn check_case(
    seed: u64,
    schema: SchemaRef,
    batch: RecordBatch,
    batches: Vec<RecordBatch>,
    p: WriteOptions,
) -> Vec<String> {
    let types = || {
        let t: Vec<_> = schema
            .fields()
            .iter()
            .map(|f| f.data_type().to_string())
            .collect();

        format!(
            "types {t:?}, coerce {}, {:?}, {}",
            p.coerce_types(),
            p.data_page_version(),
            p.column_compression(&ColumnPath::from("c0"))
        )
    };

    if helpers::verbose() {
        let nulls: Vec<usize> = batch.columns().iter().map(|c| c.null_count()).collect();
        eprintln!(
            "seed {seed}: {} rows, nulls {nulls:?}, {}\n{p:#?}",
            batch.num_rows(),
            types()
        );
    }

    let mut errs = vec![];
    let new = match write_new(&schema, &batches, p.clone()) {
        Ok(f) => f,
        Err(e) => return vec![format!("new writer error {e}")],
    };

    let new_read = helpers::try_read(&new, None);

    if !helpers::dictionary_too_large(&new_read)
        && let Err(e) = &new_read
    {
        return vec![format!("the file does not read back: {e}")];
    }

    errs.extend(invariants::check_file_with(&new, Some(&p)));

    let pq_opts = match arrow_writer_options_to_parquet(&p, &schema) {
        Ok(opts) => opts,
        Err(e) => {
            errs.push(format!("reference options conversion failed: {e}"));
            return errs;
        }
    };

    // `parquet` panics on distinct counts of dictionaries without entries
    let old = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut out = Vec::new();
        let mut w = parquet::arrow::ArrowWriter::try_new_with_options(
            &mut out,
            Arc::clone(&schema),
            pq_opts,
        )
        .unwrap();
        for batch in &batches {
            w.write(batch).unwrap();
        }
        w.close().unwrap();
        bytes::Bytes::from(out)
    }));

    let Ok(old) = old else {
        errs.push("INFO reference panics".to_string());
        return errs;
    };

    let old_read = helpers::try_read(&old, None);

    // Where `parquet`'s reader cannot read a file into the dictionary types
    // of the input, both files are read, and the input compared, without them
    let (new_too_large, old_too_large) = (
        helpers::dictionary_too_large(&new_read),
        helpers::dictionary_too_large(&old_read),
    );

    if new_too_large && !old_too_large {
        errs.push(format!(
            "a dictionary of the file is too large for the key type of its input, where the reference's is not ({})",
            types()
        ));
    }

    let plain =
        (new_too_large || old_too_large).then(|| helpers::schema_without_dictionaries(&schema));

    if plain.is_some() {
        errs.push("INFO read without dictionary types".to_string());
    }

    let reread = |file: &bytes::Bytes, read: Result<_, String>| match &plain {
        Some(plain) => helpers::try_read(file, Some(Arc::clone(plain))).unwrap(),
        None => read.unwrap(),
    };

    let (data, meta) = reread(&new, new_read);
    let (old_data, old_meta) = reread(&old, old_read);
    let expected = concat(&schema, &batches);
    let expected = match &plain {
        Some(plain) => helpers::cast_batch(&expected, plain),
        None => expected,
    };

    // Key-value metadata of the properties becomes schema metadata
    let fields_eq = |a: &RecordBatch, b: &RecordBatch| a.schema().fields() == b.schema().fields();
    let same = |a: &RecordBatch, b: &RecordBatch| fields_eq(a, b) && a.columns() == b.columns();

    // Coerced types read back as other types, those of the reference
    let expect_input =
        !p.coerce_types() || schema.fields().iter().all(|f| !f.data_type().is_nested());

    if expect_input && !same(&data, &expected) {
        if same(&old_data, &data) {
            errs.push(format!("INFO both writers lossy ({})", types()));
        } else {
            errs.push(format!("DATA MISMATCH ({})", types()));
        }
    } else if !same(&old_data, &data) {
        let info = if expect_input { "INFO " } else { "" };
        errs.push(format!(
            "{info}reference writer reads back differently ({})",
            types()
        ));
    } else {
        errs.extend(compare_levels(&old, &new));
        errs.extend(compare_bloom_filters(&old, &new, &p));
    }

    let (s_old, s_new) = (summarize(&old_meta), summarize(&meta));

    // Row groups cut by their estimated size follow each writer's estimate
    let row_counts_only = p.max_row_group_bytes().is_none();
    let layout =
        |s: &[(i64, Vec<helpers::ChunkSummary>)]| s.iter().map(|r| r.0).collect::<Vec<_>>();
    let same_layout = layout(&s_old) == layout(&s_new);

    if !same_layout {
        let info = if row_counts_only { "" } else { "INFO " };
        let (lo, ln) = (layout(&s_old), layout(&s_new));
        let (lo, ln) = (&lo[..lo.len().min(8)], &ln[..ln.len().min(8)]);
        errs.push(format!(
            "{info}row groups {} vs {} rows: {lo:?} vs {ln:?}",
            s_old.len(),
            s_new.len()
        ));
    } else {
        for (rg, (a, b)) in s_old.iter().zip(&s_new).enumerate() {
            for (c, (x, y)) in a.1.iter().zip(&b.1).enumerate() {
                if x != y {
                    let path = meta.row_group(rg).column(c).column_path().string();
                    errs.push(format!("rg {rg} col {c} ({path}) old {x:?}\n new {y:?}"));
                }
            }
        }
    }

    let (fo, fnew) = (old_meta.file_metadata(), meta.file_metadata());

    if fo.created_by() != fnew.created_by() || fo.key_value_metadata() != fnew.key_value_metadata()
    {
        errs.push("created_by or key-value metadata differ".to_string());
    }

    if fo.schema_descr().root_schema() != fnew.schema_descr().root_schema() {
        errs.push("schemas differ".to_string());
    }

    for rg in 0..meta.num_row_groups().min(old_meta.num_row_groups()) {
        if meta.row_group(rg).sorting_columns() != old_meta.row_group(rg).sorting_columns() {
            errs.push(format!("rg {rg}: sorting columns differ"));
        }

        // Row groups of other rows may differ, such as in whether an
        // interval column has only null pages and so a column index
        if !same_layout {
            continue;
        }

        let (pi_new, pi_old) = (
            meta.page_index_for_row_group(rg),
            old_meta.page_index_for_row_group(rg),
        );

        for c in 0..meta.row_group(rg).num_columns() {
            let ctx = format!("rg {rg} col {c}");
            let (cn, co) = (pi_new.column_index(c), pi_old.column_index(c));

            if cn.is_some() != co.is_some() {
                errs.push(format!(
                    "{ctx} column index presence new {} old {}",
                    cn.is_some(),
                    co.is_some()
                ));
            }

            if let (Some(cn), Some(co)) = (cn, co) {
                let hn = cn.definition_level_histogram(0).is_some();
                let ho = co.definition_level_histogram(0).is_some();

                if hn != ho {
                    errs.push(format!("{ctx} def histogram presence new {hn} old {ho}"));
                }

                let hn = cn.repetition_level_histogram(0).is_some();
                let ho = co.repetition_level_histogram(0).is_some();

                if hn != ho {
                    errs.push(format!("{ctx} rep histogram presence new {hn} old {ho}"));
                }

                if cn.nan_counts().is_some() != co.nan_counts().is_some() {
                    errs.push(format!("{ctx} nan_counts presence differs"));
                }

                if cn.null_counts().is_some() != co.null_counts().is_some() {
                    errs.push(format!("{ctx} null_counts presence differs"));
                }
            }

            let (on, oo) = (pi_new.offset_index(c), pi_old.offset_index(c));

            if on.is_some() != oo.is_some() {
                errs.push(format!(
                    "{ctx} offset index presence new {} old {}",
                    on.is_some(),
                    oo.is_some()
                ));
            }

            if let (Some(on), Some(oo)) = (on, oo) {
                let (un, uo) = (
                    &on.unencoded_byte_array_data_bytes,
                    &oo.unencoded_byte_array_data_bytes,
                );

                if un.is_some() != uo.is_some() {
                    errs.push(format!(
                        "{ctx} unencoded bytes presence new {} old {}",
                        un.is_some(),
                        uo.is_some()
                    ));
                }
            }
        }
    }

    // The file does not depend on how the rows are split into batches, except
    // through row groups cut by their estimated size
    if batches.len() > 1 {
        let one = write_new(&schema, &[expected], p.clone()).unwrap();

        if one != new {
            let info = if row_counts_only { "" } else { "INFO " };
            errs.push(format!(
                "{info}file depends on batch split ({} vs {} bytes)",
                one.len(),
                new.len()
            ));
        }
    }

    errs
}

/// Mixed into the seeds of the writer schemas of [`run_mismatch_case`].
const MISMATCH_SALT: u64 = 0x6d69_736d;

/// A type of a writer field for batch columns of `data_type` that differs
/// from it: in a parameter the physical values do not show, in the layout
/// of strings and binaries, or in its values.
fn mismatched(rng: &mut StdRng, data_type: &DataType) -> DataType {
    use DataType::*;
    let mut tz = |t: &Option<Arc<str>>| match t {
        Some(_) => None,
        None => Some(pick(rng, &["UTC", "+05:00"]).into()),
    };

    match data_type {
        Decimal32(p, s) => Decimal32(*p, s.saturating_sub(1).max(0)),
        Decimal64(p, s) => Decimal64((*p).max(2) - 1, *s.min(&((*p).max(2) as i8 - 1))),
        Decimal128(p, s) => match rng.random_bool(0.5) {
            true => Decimal128(*p, if *s > 0 { s - 1 } else { s + 1 }),
            false => Decimal128((*p).min(37) + 1, *s),
        },
        Decimal256(p, s) => Decimal256((*p).min(75) + 1, *s),
        Timestamp(u, t) => Timestamp(*u, tz(t)),
        Utf8 => [LargeUtf8, Utf8View, Binary][rng.random_range(0..3)].clone(),
        LargeUtf8 => [Utf8, Utf8View][rng.random_range(0..2)].clone(),
        Utf8View => Utf8,
        Binary => [LargeBinary, BinaryView, Utf8][rng.random_range(0..3)].clone(),
        LargeBinary | BinaryView => Binary,
        Int32 => Int64,
        Int64 => Int32,
        FixedSizeBinary(w) => FixedSizeBinary(w + 1),
        Dictionary(_, v) => match rng.random_bool(0.5) {
            true => v.as_ref().clone(),
            false => mismatched(rng, v),
        },
        d => d.clone(),
    }
}

/// Errors of one case whose writer schema has another type than its
/// batches for one column: both writers must reject it alike or accept it
/// and read back the same.
fn run_mismatch_case(seed: u64) -> Vec<String> {
    let (schema, batch, batches, p) = case(seed);
    let (schema, _, batches) = with_dictionaries(seed, schema, batch, batches);
    let mut rng = StdRng::seed_from_u64(seed ^ MISMATCH_SALT);
    let c = rng.random_range(0..schema.fields().len());
    let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
    let t = mismatched(&mut rng, fields[c].data_type());
    fields[c] = fields[c].clone().with_data_type(t);
    let writer = Arc::new(Schema::new(fields));
    let read_back = |out: Vec<u8>| {
        // Without dictionary types if `parquet`'s reader cannot read them,
        // so that a file only one writer's reader refuses still differs
        let file = bytes::Bytes::from(out);
        let read = helpers::try_read(&file, None);
        let read = match helpers::dictionary_too_large(&read) {
            true => helpers::try_read(&file, Some(helpers::schema_without_dictionaries(&writer))),
            false => read,
        };
        read.unwrap().0
    };

    let write_new_mismatch = || -> Result<RecordBatch, ParquetError> {
        let mut out = Vec::new();
        let mut w = ParquetWriter::try_new_with(&mut out, Arc::clone(&writer), p.clone())?;
        for b in &batches {
            w.write(b)?;
        }
        w.finish()?;
        Ok(read_back(out))
    };

    let ctx = format!(
        "{} <- {}",
        writer.field(c).data_type(),
        schema.field(c).data_type()
    );

    let pq_opts = match arrow_writer_options_to_parquet(&p, &writer) {
        Ok(opts) => opts,
        Err(e) => return vec![format!("reference options conversion failed ({ctx}): {e}")],
    };

    // The reference panics on some unsupported writer types
    let old = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut out = Vec::new();
        let mut w = parquet::arrow::ArrowWriter::try_new_with_options(
            &mut out,
            Arc::clone(&writer),
            pq_opts,
        )?;
        for b in &batches {
            w.write(b)?;
        }
        w.close()?;
        Ok::<RecordBatch, parquet::errors::ParquetError>(read_back(out))
    }));
    let Ok(old) = old else {
        return vec![format!("INFO reference panics: {ctx}")];
    };

    match (write_new_mismatch(), old) {
        (Ok(n), Ok(o)) if n.columns() == o.columns() => vec![],
        (Err(n), Err(_))
            if matches!(
                n.kind(),
                ParquetErrorKind::InvalidInput(_) | ParquetErrorKind::General(_)
            ) =>
        {
            vec![]
        }
        (Err(n), Err(o)) if matches!(n.kind(), ParquetErrorKind::NYI(_)) => {
            vec![format!("INFO {ctx}: new {n}, reference {o}")]
        }
        (Err(n), _) if matches!(n.kind(), ParquetErrorKind::NYI(_)) => {
            vec![format!("INFO {ctx}: new {n}")]
        }
        (Err(n), _) if n.to_string().contains("cannot write") => {
            vec![format!("INFO {ctx}: new {n}")]
        }
        (n, o) => vec![format!(
            "{ctx}: new {:?}, reference {:?}",
            n.map(|b| b.num_rows()),
            o.map(|b| b.num_rows())
        )],
    }
}

#[test]
fn mismatched_types_match_the_reference() {
    let start = helpers::seed(0);
    run_seeds(start, helpers::num_cases(DEFAULT_CASES), run_mismatch_case);
}

/// Seeds that found limits of this test. 31002817 has an `Int8` dictionary
/// column of 128 distinct values, whose 128-entry Parquet dictionary
/// `parquet`'s reader reads into `Int8` keys from neither writer's file, so
/// both are read and compared without dictionary types.
#[test]
fn seeds_of_past_failures() {
    let errs = run_case(31002817);
    assert!(
        errs.iter()
            .any(|e| e == "INFO read without dictionary types"),
        "{errs:?}"
    );
    run_seeds(31002817, 1, run_case);
    run_seeds(31002817, 1, run_mismatch_case);
}

/// A nested seed whose `Utf8` leaf under four levels of lists holds 24
/// million values, more bytes than 32-bit offsets address, which the
/// generator now shortens. Slow, so ignored.
#[test]
#[ignore = "takes about 40 seconds"]
fn slow_seeds_of_past_failures() {
    run_seeds(47004103, 1, run_nested_case);
}

#[test]
fn random_files_hold_their_invariants_and_match_the_reference() {
    let start = helpers::seed(0);
    run_seeds(start, helpers::num_cases(DEFAULT_CASES), run_case);
}

#[test]
fn random_nested_files_hold_their_invariants_and_match_the_reference() {
    let start = helpers::seed(0);
    run_seeds(start, helpers::num_cases(DEFAULT_CASES), run_nested_case);
}

/// Lists the files of the first `PAR1_SNAPSHOT_FUZZ_CASES` seeds, see `verification/snapshot.rs`.
#[test]
#[ignore = "writes the snapshot corpus list (PAR1_SNAPSHOT_DIR)"]
fn snapshot_fuzz() {
    let mut corpus = helpers::snapshot::Corpus::new("fuzz.txt");
    for seed in 0..env("PAR1_SNAPSHOT_FUZZ_CASES", 2000) {
        let (schema, _, batches, p) = case(seed);
        let file = write_new(&schema, &batches, helpers::snapshot::plain_if_asked(p));
        corpus.add(
            &format!("fuzz-{seed}"),
            file.as_deref().map_err(String::clone),
        );
    }

    corpus.finish();
}

/// Lists the files of the first `PAR1_SNAPSHOT_FUZZ_CASES` nested seeds.
#[test]
#[ignore = "writes the snapshot corpus list (PAR1_SNAPSHOT_DIR)"]
fn snapshot_fuzz_nested() {
    let mut corpus = helpers::snapshot::Corpus::new("fuzz_nested.txt");
    for seed in 0..env("PAR1_SNAPSHOT_FUZZ_CASES", 2000) {
        let (schema, _, batches, p) = nested_case(seed);
        let file = write_new(&schema, &batches, helpers::snapshot::plain_if_asked(p));
        corpus.add(
            &format!("fuzz-nested-{seed}"),
            file.as_deref().map_err(String::clone),
        );
    }

    corpus.finish();
}
