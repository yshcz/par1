//! Min / max of PLAIN `FIXED_LEN_BYTE_ARRAY` values: decimals as big-endian
//! two's complement integers, `Float16` by IEEE 754 total order skipping NaN
//! (a slice of only NaN yields its extreme NaNs), and everything else as
//! unsigned bytes. Intervals have no order, so no min / max.
//!
//! Values of up to 32 bytes are compared as one or two integers whose order
//! is the value order: the bytes read big-endian, with the sign bit flipped
//! for decimals. The loops over them are monomorphized per value length.

use par1_format::schema::ColumnDescriptor;
use par1_format::types::{ConvertedType, LogicalType, SortOrder};

use super::super::byte::stats::{ByteMinMax, Order, f16_is_nan, f16_key};
use super::input::by_width;
use par1_kernel::stats::Extremes;

/// Merges the min and max of `values`, PLAIN values of `width` bytes, into
/// the accumulator, and returns how many of them are NaN.
pub(crate) type MinMaxFn = fn(values: &[u8], width: usize, acc: &mut ByteMinMax) -> u64;

pub(crate) fn is_decimal(descr: &ColumnDescriptor) -> bool {
    descr.converted_type() == Some(ConvertedType::DECIMAL)
        || matches!(descr.logical_type(), Some(LogicalType::Decimal(_)))
}

impl Order {
    /// The order of the column `descr`, or `None` if its values have no
    /// min / max statistics.
    pub(crate) fn of(descr: &ColumnDescriptor) -> Option<Self> {
        if descr.converted_type() == Some(ConvertedType::INTERVAL) {
            None
        } else if descr.sort_order() == SortOrder::TOTAL_ORDER {
            Some(Self::Float16)
        } else if is_decimal(descr) {
            Some(Self::Signed)
        } else {
            Some(Self::Unsigned)
        }
    }

    /// The min / max kernel for values of `width` bytes.
    pub(crate) fn kernel(self, width: usize) -> MinMaxFn {
        let kernel = match self {
            Self::Float16 => Some(min_max_f16 as MinMaxFn),
            Self::Unsigned => by_width!(
                width,
                min_max_unsigned,
                [
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                    23, 24, 25, 26, 27, 28, 29, 30, 31, 32
                ]
            ),
            Self::Signed => by_width!(
                width,
                min_max_signed,
                [
                    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                    23, 24, 25, 26, 27, 28, 29, 30, 31, 32
                ]
            ),
        };

        kernel.unwrap_or(match self {
            Self::Signed => min_max_bytes::<true>,
            _ => min_max_bytes::<false>,
        })
    }
}

/// The key of the first `W` (at most 16) bytes of `v`, see the module docs.
#[inline(always)]
fn key16<const W: usize>(v: &[u8], flip: u128) -> u128 {
    let mut b = [0u8; 16];
    b[..W].copy_from_slice(&v[..W]);
    u128::from_be_bytes(b) ^ flip
}

#[inline(always)]
fn key8<const W: usize>(v: &[u8; W], flip: u64) -> u64 {
    let mut b = [0u8; 8];
    b[..W].copy_from_slice(v);
    u64::from_be_bytes(b) ^ flip
}

#[inline(always)]
fn min_max_keys<const W: usize, const SIGNED: bool>(values: &[u8], acc: &mut ByteMinMax) -> u64 {
    let (values, _) = values.as_chunks::<W>();

    if values.is_empty() {
        return 0;
    }

    let order = if SIGNED {
        Order::Signed
    } else {
        Order::Unsigned
    };

    // A single accumulator pair, which LLVM vectorizes for 8-byte keys
    if W <= 8 {
        let flip = u64::from(SIGNED) << 63;
        let (min, max) = values.iter().fold((u64::MAX, 0), |(lo, hi), v| {
            let k = key8(v, flip);
            (lo.min(k), hi.max(k))
        });

        let back = |k: u64| (k ^ flip).to_be_bytes();
        acc.merge(&back(min)[..W], &back(max)[..W], order);
    } else if W <= 16 {
        let flip = u128::from(SIGNED) << 127;
        let (mut min, mut max) = (u128::MAX, 0);
        // The high 8 bytes of the keys of `min` and `max`: a value whose
        // high bytes lie strictly between them changes neither, which is the
        // common case, so only the others are compared in full
        let (mut min_head, mut max_head) = (u64::MAX, 0);
        let head_flip = u64::from(SIGNED) << 63;

        for v in values {
            let head = key8::<8>(v[..8].try_into().expect("W > 8"), head_flip);

            if head <= min_head || head >= max_head {
                let k = key16::<W>(v, flip);
                if k < min {
                    min = k;
                    min_head = (k >> 64) as u64;
                }
                if k > max {
                    max = k;
                    max_head = (k >> 64) as u64;
                }
            }
        }

        let back = |k: u128| (k ^ flip).to_be_bytes();
        acc.merge(&back(min)[..W], &back(max)[..W], order);
    } else {
        let flip = u128::from(SIGNED) << 127;
        let key = |v: &[u8; W]| {
            let mut tail = [0u8; 16];
            tail[..W - 16].copy_from_slice(&v[16..]);
            (key16::<16>(v, flip), u128::from_be_bytes(tail))
        };

        let (min, max) = values
            .iter()
            .fold(((u128::MAX, u128::MAX), (0, 0)), |(lo, hi), v| {
                let k = key(v);
                (lo.min(k), hi.max(k))
            });

        let back = |(head, tail): (u128, u128)| {
            let mut out = [0u8; W];
            out[..16].copy_from_slice(&(head ^ flip).to_be_bytes());
            out[16..].copy_from_slice(&tail.to_be_bytes()[..W - 16]);
            out
        };

        acc.merge(&back(min), &back(max), order);
    }

    0
}

fn min_max_unsigned<const W: usize>(values: &[u8], _width: usize, acc: &mut ByteMinMax) -> u64 {
    min_max_keys::<W, false>(values, acc)
}

fn min_max_signed<const W: usize>(values: &[u8], _width: usize, acc: &mut ByteMinMax) -> u64 {
    min_max_keys::<W, true>(values, acc)
}

/// For values longer than 32 bytes, which only fixed-size binary has.
fn min_max_bytes<const SIGNED: bool>(values: &[u8], width: usize, acc: &mut ByteMinMax) -> u64 {
    let mut values = values.chunks_exact(width);
    let Some(first) = values.next() else {
        return 0;
    };

    if SIGNED {
        let (mut min, mut max) = (first, first);
        for v in values {
            if Order::Signed.greater(min, v) {
                min = v;
            }
            if Order::Signed.greater(v, max) {
                max = v;
            }
        }
        acc.merge(min, max, Order::Signed);
    } else {
        let mut e = Extremes::new(first);
        for v in values {
            e.push(v);
        }
        acc.merge(e.min, e.max, Order::Unsigned);
    }

    0
}

fn min_max_f16(values: &[u8], _width: usize, acc: &mut ByteMinMax) -> u64 {
    let (values, _) = values.as_chunks::<2>();

    if values.is_empty() {
        return 0;
    }

    let bits = |v: &[u8; 2]| u16::from_le_bytes(*v);
    let fold = |(min, max): (i16, i16), k: i16| (min.min(k), max.max(k));
    let identity = (i16::MAX, i16::MIN);
    let (mut min, mut max) = values.iter().map(|v| f16_key(bits(v))).fold(identity, fold);

    // A NaN's key is below that of -inf (0xFC00) or above that of +inf
    // (0x7C00), and every other key is between them, so the fold over all
    // values is final without NaN. With only NaN, every value counts too.
    let mut nans = 0;
    if min < f16_key(0xFC00) || max > f16_key(0x7C00) {
        nans = values.iter().filter(|v| f16_is_nan(bits(v))).count();

        if nans < values.len() {
            (min, max) = values
                .iter()
                .map(bits)
                .filter(|b| !f16_is_nan(*b))
                .map(f16_key)
                .fold(identity, fold);
        }
    }

    let back = |k: i16| f16_key(k as u16).to_le_bytes();
    acc.merge(&back(min), &back(max), Order::Float16);
    nans as u64
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    /// `parquet`'s `compare_greater_byte_array_decimals` for equal lengths.
    fn decimal_greater(a: &[u8], b: &[u8]) -> bool {
        if (0x80 & a[0]) != (0x80 & b[0]) || a[0] != b[0] {
            return (a[0] as i8) > (b[0] as i8);
        }
        a > b
    }

    fn reference(values: &[u8], width: usize, order: Order) -> Option<(Vec<u8>, Vec<u8>, u64)> {
        let mut acc = ByteMinMax::default();
        let mut nans = 0;
        for v in values.chunks_exact(width) {
            nans += u64::from(order.is_nan(v));
            acc.merge(v, v, order);
        }

        let (min, max) = acc.get()?;
        Some((min.to_vec(), max.to_vec(), nans))
    }

    #[test]
    fn kernels_match_reference() {
        let mut rng = StdRng::seed_from_u64(5);
        for width in (1..=34).chain([40, 64]) {
            for order in [Order::Unsigned, Order::Signed] {
                let kernel = order.kernel(width);

                for n in [0, 1, 2, 7, 100, 1000] {
                    for gen_ in 0..4 {
                        let values: Vec<u8> = (0..n * width)
                            .map(|i| match gen_ {
                                0 => rng.random(),
                                1 => [0, 0xFF, 0x80, 0x7F][rng.random_range(0..4)],
                                // Values that differ only past the 16th byte
                                2 if i % width < 17 => 0,
                                _ => rng.random_range(0..3),
                            })
                            .collect();

                        let mut acc = ByteMinMax::default();
                        let nans = kernel(&values, width, &mut acc);
                        let actual = acc.get().map(|(a, b)| (a.to_vec(), b.to_vec(), nans));

                        assert_eq!(
                            actual,
                            reference(&values, width, order),
                            "{width} {order:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn signed_order_matches_parquet() {
        let mut rng = StdRng::seed_from_u64(6);
        for width in [1, 2, 9, 16, 17] {
            for _ in 0..2000 {
                let mut gen_value = || -> Vec<u8> {
                    (0..width)
                        .map(|_| [0, 0xFF, 0x80, 0x7F, rng.random()][rng.random_range(0..5)])
                        .collect()
                };

                let (a, b) = (gen_value(), gen_value());
                assert_eq!(Order::Signed.greater(&a, &b), decimal_greater(&a, &b));
            }
        }
    }

    #[test]
    fn float16_rules() {
        // Zeros, ones, infinities, the extreme normals and subnormals
        let non_nan = [
            0x0000u16, 0x8000, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7BFF, 0xFBFF, 0x0001, 0x8001,
            0x03FF, 0x83FF, 0x0400, 0x8400,
        ];
        // Quiet and signaling NaNs of either sign, and the extreme payloads
        let nans = [0x7E00u16, 0xFE00, 0x7C01, 0xFC01, 0x7FFF, 0xFFFF];
        let specials: Vec<u16> = non_nan.iter().chain(&nans).copied().collect();
        let mut rng = StdRng::seed_from_u64(7);
        let kernel = Order::Float16.kernel(2);

        for n in (0..=20).chain([31, 32, 33, 50, 64, 65, 1000]) {
            for gen_ in 0..9 {
                let mut bits: Vec<u16> = (0..n)
                    .map(|_| match gen_ {
                        0 => rng.random(),
                        1 => specials[rng.random_range(0..specials.len())],
                        2 => nans[rng.random_range(0..nans.len())],
                        _ => non_nan[rng.random_range(0..non_nan.len())],
                    })
                    .collect();

                // One NaN first, last or in the middle of NaN-free values
                if n > 0 && gen_ >= 5 {
                    let at = [0, n - 1, n / 2, rng.random_range(0..n)][gen_ - 5];
                    bits[at] = nans[rng.random_range(0..nans.len())];
                }

                let values: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
                let mut acc = ByteMinMax::default();
                let nan_count = kernel(&values, 2, &mut acc);
                let actual = acc.get().map(|(a, b)| (a.to_vec(), b.to_vec(), nan_count));
                assert_eq!(actual, reference(&values, 2, Order::Float16), "{bits:x?}");
            }
        }

        // -0 < +0
        let mut acc = ByteMinMax::default();
        kernel(&[0, 0, 0, 0x80], 2, &mut acc);
        assert_eq!(acc.get(), Some((&[0, 0x80][..], &[0, 0][..])));
    }
}
