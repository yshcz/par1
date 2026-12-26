//! Parquet RLE / bit-packing hybrid encoding ([`encode_hybrid`],
//! [`encode_levels`]) and decoding ([`HybridDecoder`], [`HybridState`],
//! [`BoundHybrid`]), plus RLE boolean encoding and decoding
//! ([`RleBoolEncoder`], [`RleBoolDecoder`], [`RleBoolState`],
//! [`BoundRleBool`]).
//!
//! The input is split into groups of 8 values from the start of each bit-packed
//! run. A group holding a single value starts an RLE run that extends over
//! every following copy of the value; other groups are bit-packed.
//!
//! # Example
//!
//! ```
//! use par1_kernel::rle::{HybridDecoder, encode_hybrid, key_bit_width};
//!
//! let input = [0_u32, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 2, 1];
//! let bw = key_bit_width(4);
//! let mut encoded = Vec::new();
//! encode_hybrid(&input, bw, &mut encoded)?;
//!
//! let mut dec = HybridDecoder::new(&encoded, bw)?;
//! let mut decoded = Vec::new();
//! dec.decode(input.len(), &mut decoded)?;
//! assert_eq!(decoded, input);
//! # Ok::<(), par1_format::errors::ParquetError>(())
//! ```

pub mod boolean;
mod decode;

pub use boolean::{BoundRleBool, RleBoolDecoder, RleBoolEncoder, RleBoolState};
#[cfg(test)]
pub(crate) use decode::tests::{foreign_stream, hostile_bit_stream};
pub(crate) use decode::{
    BitRuns, HybridCheckpointOp, NarrowRun, NarrowSink, split_length_prefixed,
};
pub use decode::{BoundHybrid, Checkpoint, HybridDecoder, HybridState, Run};

use crate::bitpack;
use crate::dispatch::{CpuToken, KernelRunner};
use par1_format::errors::{ParquetError, Result};

/// Groups per bit-packed run, so its header `(groups << 1) | 1` fits in one byte.
const MAX_GROUPS: usize = 60;

/// Largest run length the format allows.
pub(crate) const MAX_RUN: usize = i32::MAX as usize;

/// Bits of the largest of the keys `0..n`.
pub fn key_bit_width(n: usize) -> u8 {
    (usize::BITS - n.saturating_sub(1).leading_zeros()) as u8
}

/// Upper bound of the bytes [`encode_hybrid`] appends for `num_values` values.
pub fn max_encoded_len(num_values: usize, bit_width: u8) -> usize {
    if num_values == 0 {
        return 0;
    }

    // Every run but the last covers at least 8 values and costs at most `bit_width + 1`
    // bytes per 8 values; the last one may add a padded group
    let per_group = bit_width as usize + 1;
    (num_values * per_group).div_ceil(8) + per_group
}

/// Appends `values` encoded with the RLE / bit-packing hybrid encoding of `bit_width`
/// bits per value to `out`, without a length prefix or bit-width byte.
///
/// Values must fit in `bit_width` bits.
pub fn encode_hybrid(values: &[u32], bit_width: u8, out: &mut Vec<u8>) -> Result<()> {
    if bit_width > 32 {
        return Err(ParquetError::general_fmt(format_args!(
            "invalid RLE bit width {bit_width}"
        )));
    }
    debug_assert!(
        bit_width >= 32 || values.iter().all(|&v| v >> bit_width == 0),
        "value exceeds bit width {bit_width}"
    );
    let start = out.len();
    out.resize(start + max_encoded_len(values.len(), bit_width), 0);
    let written = encode(values, usize::from(bit_width), &mut out[start..]);
    out.truncate(start + written);
    Ok(())
}

#[inline(always)]
fn group(values: &[u32], i: usize) -> &[u32; 8] {
    values[i..i + 8].try_into().unwrap()
}

#[inline(always)]
fn all_eq(g: &[u32; 8], v: u32) -> bool {
    g.iter().fold(0, |acc, &x| acc | (x ^ v)) == 0
}

fn encode(values: &[u32], bit_width: usize, out: &mut [u8]) -> usize {
    let n = values.len();
    let mut o = 0;
    let mut i = 0;
    while n - i >= 8 {
        let v = values[i];

        if all_eq(group(values, i), v) {
            let mut j = i + 8;
            while n - j >= 8 && all_eq(group(values, j), v) {
                j += 8;
            }

            while j < n && values[j] == v {
                j += 1;
            }

            o += put_rle(bit_width, &mut out[o..], j - i, v);
            i = j;
            continue;
        }

        let run_start = i;
        let mut groups = 1;
        i += 8;

        while groups < MAX_GROUPS && n - i >= 8 && !all_eq(group(values, i), values[i]) {
            groups += 1;
            i += 8;
        }

        if groups < MAX_GROUPS && n - i < 8 && i < n {
            // The trailing partial group joins this run, padded
            groups += 1;
            i = n;
        }

        o += put_bit_packed(bit_width, &mut out[o..], &values[run_start..i], groups);
    }

    if i < n {
        let v = values[i];

        if values[i..].iter().all(|&x| x == v) {
            o += put_rle(bit_width, &mut out[o..], n - i, v);
        } else {
            o += put_bit_packed(bit_width, &mut out[o..], &values[i..], 1);
        }
    }

    o
}

fn put_bit_packed(bit_width: usize, out: &mut [u8], values: &[u32], groups: usize) -> usize {
    debug_assert_eq!(values.len().div_ceil(8), groups);
    out[0] = ((groups << 1) | 1) as u8;
    let bytes = groups * bit_width;
    bitpack::pack_values(bit_width as u8, values, &mut out[1..1 + bytes]);
    1 + bytes
}

fn put_rle(bit_width: usize, out: &mut [u8], mut count: usize, v: u32) -> usize {
    let value_bytes = bit_width.div_ceil(8);
    let mut o = 0;
    while count > 0 {
        let run = count.min(MAX_RUN);
        count -= run;
        let mut header = run << 1;
        while header >= 0x80 {
            out[o] = (header as u8) | 0x80;
            header >>= 7;
            o += 1;
        }

        out[o] = header as u8;
        o += 1;
        out[o..o + value_bytes].copy_from_slice(&v.to_le_bytes()[..value_bytes]);
        o += value_bytes;
    }

    o
}

/// Appends `levels` encoded with the RLE / bit-packing hybrid encoding of
/// `bit_width` (at most 8) bits per value to `out`, without a length prefix.
///
/// Levels must fit in `bit_width` bits.
pub fn encode_levels(levels: &[u8], bit_width: u8, out: &mut Vec<u8>) -> Result<()> {
    if !(1..=8).contains(&bit_width) {
        return Err(ParquetError::general_fmt(format_args!(
            "invalid level bit width {bit_width}"
        )));
    }
    debug_assert!(
        bit_width >= 8 || levels.iter().all(|&v| v >> bit_width == 0),
        "level exceeds bit width {bit_width}"
    );
    if levels.is_empty() {
        return Ok(());
    }
    let max_len = max_encoded_len(levels.len(), bit_width);
    let use_simd = !cfg!(miri) && levels.len() >= 16;
    crate::buffers::extend_with(out, max_len + 8, |cursor| {
        struct Runner<'a, 'b> {
            levels: &'a [u8],
            bit_width: usize,
            out: &'a mut crate::buffers::InitCursor<'b, u8>,
        }
        impl KernelRunner for Runner<'_, '_> {
            type Output = ();

            #[inline(always)]
            fn run<C: CpuToken>(self, token: C) {
                encode_u8_tier(self.levels, self.bit_width, self.out, token);
            }
        }
        crate::dispatch_tiers!(
            Runner {
                levels,
                bit_width: usize::from(bit_width),
                out: cursor,
            };
            when use_simd => Avx2FastBmi2, Baseline
        );
    });
    Ok(())
}

const BYTES_ONES: u64 = 0x0101_0101_0101_0101;

#[inline(always)]
fn group_u8(values: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(values[i..i + 8].try_into().unwrap())
}

/// The 8 levels of `g`, one per byte, packed to `W` bits each, LSB first.
#[inline(always)]
fn pack8<const W: usize, C: CpuToken>(g: u64, token: C) -> u64 {
    if W == 8 {
        return g;
    }
    if C::HAS_FAST_BMI2 {
        let mask = ((1u64 << W) - 1) * BYTES_ONES;
        return token.pext_u64(g, mask);
    }
    let mut acc = 0;
    for i in 0..8 {
        acc |= ((g >> (8 * i)) & 0xFF) << (W * i);
    }
    acc
}

/// Packs `values` (padded with zeros to the next group of 8) at `bit_width`
/// (`1..=8`) bits per byte into `out` (which must provide at least 8 bytes of
/// slack past the start of the last group).
#[inline(always)]
fn pack_u8_run<C: CpuToken>(
    bit_width: usize,
    values: &[u8],
    out: &mut crate::buffers::InitCursor<'_, u8>,
    token: C,
) {
    let (full, tail) = values.as_chunks::<8>();
    bitpack::with_bit_width!(
        bit_width as u8,
        [1 2 3 4 5 6 7 8],
        W => {
            out.write_packed_groups::<W>(full, |c| pack8::<W, C>(u64::from_le_bytes(c), token));
            if !tail.is_empty() {
                let mut last = [0u8; 8];
                last[..tail.len()].copy_from_slice(tail);
                let packed = pack8::<W, C>(u64::from_le_bytes(last), token);
                out.write_padded(&packed.to_le_bytes(), W);
            }
        },
        _ => unreachable!("level bit width {bit_width}")
    );
}

#[inline(always)]
fn write_rle_u8(
    bit_width: usize,
    out: &mut crate::buffers::InitCursor<'_, u8>,
    count: usize,
    value: u8,
) {
    let mut tmp = [0u8; 16];
    let len = put_rle(bit_width, &mut tmp, count, u32::from(value));
    out.write_slice(&tmp[..len]);
}

/// [`encode`] for `u8` values of at most 8 bits.
#[inline(always)]
fn encode_u8_tier<C: CpuToken>(
    values: &[u8],
    bit_width: usize,
    out: &mut crate::buffers::InitCursor<'_, u8>,
    token: C,
) {
    let n = values.len();
    let mut i = 0;
    while n - i >= 8 {
        let v = values[i];
        let splat = u64::from(v) * BYTES_ONES;

        if group_u8(values, i) == splat {
            let mut j = i + 8;
            while n - j >= 8 && group_u8(values, j) == splat {
                j += 8;
            }

            while j < n && values[j] == v {
                j += 1;
            }

            write_rle_u8(bit_width, out, j - i, v);
            i = j;
            continue;
        }

        let run_start = i;
        let mut groups = 1;
        i += 8;
        while groups < MAX_GROUPS && n - i >= 8 {
            let g = group_u8(values, i);
            if g == u64::from(values[i]) * BYTES_ONES {
                break;
            }
            groups += 1;
            i += 8;
        }

        if groups < MAX_GROUPS && n - i < 8 && i < n {
            // The trailing partial group joins this run, padded
            groups += 1;
            i = n;
        }

        out.push(((groups << 1) | 1) as u8);
        pack_u8_run(bit_width, &values[run_start..i], out, token);
    }

    if i < n {
        let v = values[i];

        if values[i..].iter().all(|&x| x == v) {
            write_rle_u8(bit_width, out, n - i, v);
        } else {
            out.push(0b11);
            pack_u8_run(bit_width, &values[i..], out, token);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, lengths, or_miri};
    use rand::prelude::*;

    #[test]
    fn levels_encode_matches_baseline() {
        let lens: &[usize] = or_miri(
            &[0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 480, 487, 513],
            &[0, 1, 8, 9, 16, 64, 513],
        );
        for bit_width in 1..=8u8 {
            let mask = ((1u16 << bit_width) - 1) as u8;
            for &len in lens {
                let raw: Vec<u8> = (0..len + 1)
                    .map(|i| {
                        if (i / 19) % 5 == 0 {
                            1 & mask
                        } else {
                            (i as u8).wrapping_mul(37).wrapping_add(5) & mask
                        }
                    })
                    .collect();
                let levels = &raw[1..];
                let mut got = vec![0xAA];
                encode_levels(levels, bit_width, &mut got).unwrap();
                let mut base = vec![
                    std::mem::MaybeUninit::uninit();
                    max_encoded_len(levels.len(), bit_width) + 8
                ];
                let mut cursor = crate::buffers::InitCursor::new(&mut base);
                if !levels.is_empty() {
                    encode_u8_tier(
                        levels,
                        usize::from(bit_width),
                        &mut cursor,
                        crate::dispatch::Baseline,
                    );
                }
                let want = cursor.as_slice();
                assert_eq!(&got[1..], want, "bit_width={bit_width} len={len}");
            }
        }
    }

    #[test]
    fn levels_round_trip() {
        let mut rng = StdRng::seed_from_u64(3);
        for bit_width in 1..=8u8 {
            let max = max_value(bit_width);

            // Under Miri runs of a few groups: `long_bit_packed_runs_are_split`
            // has the longest
            let ns: Vec<usize> = if cfg!(miri) {
                vec![0, 1, 7, 8, 9, 16, 17]
            } else {
                lengths(0..=70)
                    .into_iter()
                    .chain([511, 512, 513, 4096, 10_000])
                    .collect()
            };
            for n in ns {
                let gens: [Vec<u32>; 4] = [
                    gen_random(&mut rng, n, bit_width),
                    gen_runs(&mut rng, n, bit_width),
                    gen_mixed(&mut rng, n, bit_width),
                    vec![max; n],
                ];

                for values in gens {
                    let levels: Vec<u8> = values.iter().map(|&v| v as u8).collect();
                    let mut out = vec![0xAB];
                    encode_levels(&levels, bit_width, &mut out).unwrap();
                    assert_eq!(out[0], 0xAB);
                    let encoded = &out[1..];
                    assert!(encoded.len() <= max_encoded_len(n, bit_width));
                    assert_eq!(decode(encoded, bit_width, n), values, "w={bit_width} n={n}");

                    // Same runs as the `u32` encoder
                    let mut keys = vec![];
                    encode_hybrid(&values, bit_width, &mut keys).unwrap();
                    assert_eq!(encoded, keys.as_slice(), "w={bit_width} n={n}");
                }
            }
        }

        assert!(encode_levels(&[1], 9, &mut Vec::new()).is_err());
    }

    /// Reference decoder of the RLE / bit-packing hybrid encoding.
    fn decode(mut data: &[u8], bit_width: u8, num_values: usize) -> Vec<u32> {
        let w = bit_width as usize;
        let mut out = Vec::new();
        while out.len() < num_values {
            let mut header = 0u64;
            let mut shift = 0;
            loop {
                let b = data[0];
                data = &data[1..];
                header |= u64::from(b & 0x7f) << shift;
                shift += 7;

                if b & 0x80 == 0 {
                    break;
                }
            }

            if header & 1 == 1 {
                let count = (header >> 1) as usize * 8;
                assert!(count > 0);
                let bytes = count * w / 8;
                let packed = &data[..bytes];
                data = &data[bytes..];

                for k in 0..count {
                    let mut v = 0u64;
                    for bit in 0..w {
                        let pos = k * w + bit;
                        v |= u64::from((packed[pos / 8] >> (pos % 8)) & 1) << bit;
                    }

                    out.push(v as u32);
                }
            } else {
                let count = (header >> 1) as usize;
                assert!(count > 0);
                let nb = w.div_ceil(8);
                let mut buf = [0u8; 4];
                buf[..nb].copy_from_slice(&data[..nb]);
                data = &data[nb..];
                out.extend(std::iter::repeat_n(u32::from_le_bytes(buf), count));
            }
        }

        assert!(data.is_empty(), "trailing bytes");

        // Bit-packed padding may only cover the final partial group
        assert!(out.len() - num_values < 8);
        out.truncate(num_values);
        out
    }

    fn check(values: &[u32], bit_width: u8) {
        let mut out = vec![0xAB];
        encode_hybrid(values, bit_width, &mut out).unwrap();
        assert_eq!(out[0], 0xAB);
        let encoded = &out[1..];
        assert!(
            encoded.len() <= max_encoded_len(values.len(), bit_width),
            "{} > bound {} (n={}, w={bit_width})",
            encoded.len(),
            max_encoded_len(values.len(), bit_width),
            values.len()
        );
        assert_eq!(decode(encoded, bit_width, values.len()), values);
    }

    fn max_value(bit_width: u8) -> u32 {
        if bit_width == 32 {
            u32::MAX
        } else {
            (1u32 << bit_width) - 1
        }
    }

    fn gen_random(rng: &mut StdRng, n: usize, bit_width: u8) -> Vec<u32> {
        (0..n)
            .map(|_| rng.random_range(0..=max_value(bit_width)))
            .collect()
    }

    fn gen_runs(rng: &mut StdRng, n: usize, bit_width: u8) -> Vec<u32> {
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let x = rng.random_range(0..=max_value(bit_width));
            let len = rng.random_range(1..40).min(n - v.len());
            v.extend(std::iter::repeat_n(x, len));
        }

        v
    }

    fn gen_mixed(rng: &mut StdRng, n: usize, bit_width: u8) -> Vec<u32> {
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            let rem = n - v.len();

            if rng.random_bool(0.5) {
                let len = rng.random_range(1..50).min(rem);
                v.extend(gen_runs(rng, len, bit_width));
            } else {
                let len = rng.random_range(1..50).min(rem);
                v.extend(gen_random(rng, len, bit_width));
            }
        }

        v
    }

    #[test]
    fn round_trip_all_widths() {
        let mut rng = StdRng::seed_from_u64(42);
        let miri_ns = [0usize, 1, 7, 8, 9];
        for bit_width in 0..=32u8 {
            let ns: Vec<usize> = if cfg!(miri) {
                miri_ns.to_vec()
            } else {
                lengths(0..=100)
                    .into_iter()
                    .chain([511, 512, 513, 4096, 10_000])
                    .collect()
            };
            for n in ns {
                check(&gen_random(&mut rng, n, bit_width), bit_width);
                check(&gen_runs(&mut rng, n, bit_width), bit_width);
                check(&gen_mixed(&mut rng, n, bit_width), bit_width);
                if !cfg!(miri) || matches!(bit_width, 0 | 1 | 8 | 16 | 32) {
                    check(&vec![max_value(bit_width); n], bit_width);
                }
            }
        }
    }

    #[test]
    fn worst_case_patterns() {
        for bit_width in 0..=32u8 {
            let m = max_value(bit_width);

            // Alternating uniform and mixed groups
            let mut v = Vec::new();
            for k in 0..or_miri(200u32, 2) {
                v.extend([k & m; 8]);
                v.extend((0..8).map(|j| (k + j) & m));
            }

            let lens = or_miri(
                vec![v.len(), v.len() - 1, v.len() - 7, 9, 15, 17],
                vec![v.len(), v.len() - 1, 9],
            );
            for n in lens {
                check(&v[..n], bit_width);
            }

            // Runs of 8 shifted off the group grid
            let mut v = vec![m];
            for k in 0..or_miri(300u32, 2) {
                v.extend([k & m; 9]);
            }

            check(&v, bit_width);
        }
    }

    #[test]
    fn long_bit_packed_runs_are_split() {
        let mut rng = StdRng::seed_from_u64(7);
        let n = or_miri(100_000, 1000);
        let values: Vec<u32> = (0..n).map(|i| (i as u32) ^ rng.random::<u32>()).collect();

        check(&values, 32);
        let values: Vec<u32> = (0..n).map(|i| (i % 2) as u32).collect();
        check(&values, 1);
    }

    #[test]
    fn invalid_bit_width() {
        assert!(encode_hybrid(&[1], 33, &mut Vec::new()).is_err());
    }
}
