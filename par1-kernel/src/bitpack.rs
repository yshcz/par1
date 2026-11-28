//! LSB-first bit packing and unpacking of `u32` values, as used by Parquet's
//! bit-packed runs.

use std::mem::MaybeUninit;

use par1_format::errors::{ParquetError, Result};

use crate::buffers::{as_uninit, reserve};

/// The low `n` bits set, all 64 if `n >= 64`.
#[inline(always)]
pub fn low_bits(n: u32) -> u64 {
    if n >= 64 { u64::MAX } else { (1 << n) - 1 }
}

/// Expands `$body` once for each `$i` in `0..32`, so that every index is a constant.
macro_rules! unroll32 {
    ($i:ident => $body:block) => {
        unroll32!(@ $i $body; 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31)
    };
    (@ $i:ident $body:block; $($n:literal)*) => {
        $({
            let $i: usize = $n;
            $body
        })*
    };
}

/// Packs 32 values of `W` bits each into the first `4 * W` bytes of `out`, LSB first.
///
/// Bits of a value above `W` corrupt its neighbours, so values must fit in `W` bits.
#[inline(always)]
pub fn pack32<const W: usize>(input: &[u32; 32], out: &mut [u8]) {
    if W == 0 {
        return;
    }

    let out = &mut out[..4 * W];
    let mut words = [0u32; W];
    unroll32!(i => {
        let bit = i * W;
        let (w, s) = (bit / 32, bit % 32);
        words[w] |= input[i] << s;

        if s + W > 32 {
            words[w + 1] |= input[i] >> (32 - s);
        }
    });

    for (c, w) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
        *c = w.to_le_bytes();
    }
}

/// Packs `values` into `values.len().div_ceil(8) * W` bytes at the start of `out`,
/// padding the last group of 8 values with zeros.
#[inline(always)]
pub fn pack<const W: usize>(values: &[u32], out: &mut [u8]) {
    let (chunks, rem) = values.as_chunks::<32>();
    let mut o = 0;
    for c in chunks {
        pack32::<W>(c, &mut out[o..]);
        o += 4 * W;
    }

    if !rem.is_empty() {
        let mut buf = [0u32; 32];
        buf[..rem.len()].copy_from_slice(rem);
        let mut tmp = [0u8; 128];
        pack32::<W>(&buf, &mut tmp);
        let bytes = rem.len().div_ceil(8) * W;
        out[o..o + bytes].copy_from_slice(&tmp[..bytes]);
    }
}

/// Unpacks 32 values of `W` (at most 32) bits each from the first `4 * W` bytes of
/// `input`, LSB first: the inverse of [`pack32`].
///
/// # Panics
///
/// If `input` is shorter than `4 * W` bytes.
#[inline(always)]
pub fn unpack32<const W: usize>(input: &[u8]) -> [u32; 32] {
    let mut out = [0u32; 32];

    if W == 0 {
        return out;
    }

    let input = &input[..4 * W];
    let mut words = [0u32; W];
    for (w, c) in words.iter_mut().zip(input.as_chunks::<4>().0) {
        *w = u32::from_le_bytes(*c);
    }

    let mask = low_bits(W as u32) as u32;
    unroll32!(i => {
        let bit = i * W;
        let (w, s) = (bit / 32, bit % 32);
        let mut v = words[w] >> s;

        if s + W > 32 {
            v |= words[w + 1] << (32 - s);
        }

        out[i] = v & mask;
    });

    out
}

/// Calls `f` with the values `offset..offset + n` of the `W`-bit values packed
/// LSB-first in `data`, in pieces of at most 32 that end at multiples of 32,
/// `n` values in all.
///
/// Values whose bits lie past the end of `data` read as if `data` were padded
/// with zeros.
#[inline(always)]
fn for_each_chunk<const W: usize>(data: &[u8], offset: usize, n: usize, mut f: impl FnMut(&[u32])) {
    let (mut pos, mut left) = (offset, n);
    while left > 0 {
        let skip = pos % 32;
        let take = (32 - skip).min(left);
        let start = (pos / 32).saturating_mul(4 * W);
        let mut buf = [0u8; 128];
        let bytes = match data.get(start..start.saturating_add(4 * W)) {
            Some(bytes) => bytes,
            None => {
                let tail = data.get(start..).unwrap_or_default();
                let k = tail.len().min(buf.len());
                buf[..k].copy_from_slice(&tail[..k]);
                &buf
            }
        };

        let values = unpack32::<W>(bytes);
        f(&values[skip..skip + take]);
        // Past `usize::MAX` the values read as zeros, `start` saturating
        pos = pos.saturating_add(take);
        left -= take;
    }
}

/// Expands `$body` with `const $W: usize` set to the value of `$width` if it is one of
/// the listed literals, else evaluates `$fallback`.
macro_rules! with_bit_width {
    ($width:expr, [$($n:literal)*], $W:ident => $body:expr, _ => $fallback:expr) => {
        match $width {
            $($n => {
                const $W: usize = $n;
                $body
            })*
            _ => $fallback,
        }
    };
}

/// An integer that unpacked values are narrowed to.
pub(crate) trait Lane: Copy {
    /// The widest values it holds, in bits.
    const MAX_WIDTH: u8;

    fn from_u32(v: u32) -> Self;

    /// Writes the values `offset..offset + out.len()` of the `bit_width`-bit values
    /// packed in `data` to `out`, and returns their maximum if `MAX` (else 0).
    ///
    /// Every element of `out` is written, whatever the arguments: values past the
    /// end of `data` read as zeros, and all values are zeros if `bit_width`
    /// exceeds [`Self::MAX_WIDTH`].
    fn unpack_uninit<const MAX: bool>(
        bit_width: u8,
        data: &[u8],
        offset: usize,
        out: &mut [MaybeUninit<Self>],
    ) -> u32;
}

/// [`Lane::unpack_uninit`] into initialized elements.
#[inline]
pub(crate) fn unpack_into<T: Lane, const MAX: bool>(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    out: &mut [T],
) -> u32 {
    // SAFETY: `unpack_uninit` writes only initialized values
    T::unpack_uninit::<MAX>(bit_width, data, offset, unsafe { as_uninit(out) })
}

impl Lane for u32 {
    const MAX_WIDTH: u8 = 32;

    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v
    }

    #[inline]
    fn unpack_uninit<const MAX: bool>(
        bit_width: u8,
        data: &[u8],
        offset: usize,
        out: &mut [MaybeUninit<Self>],
    ) -> u32 {
        with_bit_width!(
            bit_width,
            [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32],
            W => unpack_uninit_w::<W, Self, MAX>(data, offset, out),
            _ => {
                out.fill(MaybeUninit::new(0));
                0
            }
        )
    }
}

impl Lane for u8 {
    const MAX_WIDTH: u8 = 8;

    #[inline(always)]
    fn from_u32(v: u32) -> Self {
        v as u8
    }

    #[inline]
    fn unpack_uninit<const MAX: bool>(
        bit_width: u8,
        data: &[u8],
        offset: usize,
        out: &mut [MaybeUninit<Self>],
    ) -> u32 {
        with_bit_width!(
            bit_width,
            [0 1 2 3 4 5 6 7 8],
            W => unpack_uninit_w::<W, Self, MAX>(data, offset, out),
            _ => {
                out.fill(MaybeUninit::new(0));
                0
            }
        )
    }
}

/// [`Lane::unpack_uninit`] at a bit width known at compile time.
#[inline(always)]
fn unpack_uninit_w<const W: usize, T: Lane, const MAX: bool>(
    data: &[u8],
    offset: usize,
    out: &mut [MaybeUninit<T>],
) -> u32 {
    let mut max = 0;
    let mut rest = &mut *out;
    for_each_chunk::<W>(data, offset, rest.len(), |values| {
        let k = values.len().min(rest.len());
        let (dst, tail) = std::mem::take(&mut rest).split_at_mut(k);
        for (d, &v) in dst.iter_mut().zip(values) {
            d.write(T::from_u32(v));
        }

        if MAX {
            max = values.iter().fold(max, |m, &v| m.max(v));
        }

        rest = tail;
    });

    // Empty, as `for_each_chunk` hands out `out.len()` values; written anyway so
    // that every element of `out` is written whatever it does
    rest.fill(MaybeUninit::new(T::from_u32(0)));
    max
}

/// The bytes that hold the first `num_values` values of `bit_width` bits, or `None`
/// if the count overflows `usize`.
pub fn packed_len(num_values: usize, bit_width: u8) -> Option<usize> {
    usize::try_from((num_values as u128 * u128::from(bit_width)).div_ceil(8)).ok()
}

/// Appends the values `offset..offset + n` of the `bit_width`-bit values packed
/// LSB-first in `data` to `out`: the inverse of [`pack`].
///
/// Fails if `bit_width` exceeds 32 or `data` ends before the last value does,
/// and leaves `out` as it was then. At bit width 0 the values take no bytes:
/// the caller bounds `n`.
pub fn unpack(
    bit_width: u8,
    data: &[u8],
    offset: usize,
    n: usize,
    out: &mut Vec<u32>,
) -> Result<()> {
    if bit_width > 32 {
        return Err(ParquetError::General(format!(
            "invalid bit width {bit_width}"
        )));
    }

    let end = offset
        .checked_add(n)
        .and_then(|end| packed_len(end, bit_width));

    if end.is_none_or(|end| end > data.len()) {
        return Err(ParquetError::EOF(format!(
            "{n} bit-packed values from {offset} of {bit_width} bits overrun {} bytes",
            data.len()
        )));
    }

    reserve(out, n)?;
    let len = out.len();
    u32::unpack_uninit::<false>(bit_width, data, offset, &mut out.spare_capacity_mut()[..n]);
    // SAFETY: `unpack_uninit` writes every element of the `n` after the first
    // `len`, which the reserve made room for
    unsafe { out.set_len(len + n) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    /// One value at a time, bit by bit.
    fn reference(data: &[u8], bit_width: u8, i: usize) -> u32 {
        let w = bit_width as usize;
        (0..w).fold(0, |v, b| {
            let pos = i * w + b;
            v | (u32::from((data[pos / 8] >> (pos % 8)) & 1) << b)
        })
    }

    #[test]
    fn unpack32_inverts_pack32() {
        fn check<const W: usize>(rng: &mut StdRng) {
            let values: [u32; 32] =
                std::array::from_fn(|_| rng.random::<u32>() & low_bits(W as u32) as u32);
            let mut packed = [0u8; 128];
            pack32::<W>(&values, &mut packed);
            assert_eq!(unpack32::<W>(&packed[..4 * W]), values, "W={W}");
            for (i, &v) in values.iter().enumerate() {
                assert_eq!(reference(&packed, W as u8, i), v);
            }
        }

        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..20 {
            seq(&mut rng);
        }

        fn seq(rng: &mut StdRng) {
            macro_rules! all {
                ($($w:literal)*) => { $(check::<$w>(rng);)* };
            }
            all!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);
        }
    }

    #[test]
    fn unpack_any_range() {
        let mut rng = StdRng::seed_from_u64(2);
        for bit_width in 0..=32u8 {
            let n = rng.random_range(0..300);
            let data: Vec<u8> = (0..packed_len(n, bit_width).unwrap())
                .map(|_| rng.random())
                .collect();

            for _ in 0..20 {
                let offset = rng.random_range(0..=n);
                let len = rng.random_range(0..=n - offset);
                let mut out = vec![7];
                unpack(bit_width, &data, offset, len, &mut out).unwrap();
                let expected: Vec<u32> = std::iter::once(7)
                    .chain((offset..offset + len).map(|i| reference(&data, bit_width, i)))
                    .collect();
                assert_eq!(out, expected, "w={bit_width} offset={offset} len={len}");

                if packed_len(offset + len, bit_width).unwrap() > 0 {
                    let short = &data[..packed_len(offset + len, bit_width).unwrap() - 1];
                    assert!(unpack(bit_width, short, offset, len, &mut out).is_err());
                }
            }
        }

        assert!(unpack(33, &[0; 8], 0, 1, &mut Vec::new()).is_err());
        assert!(unpack(1, &[0; 8], usize::MAX, 2, &mut Vec::new()).is_err());
        assert!(unpack(32, &[0; 8], usize::MAX / 8, 1, &mut Vec::new()).is_err());
    }

    #[test]
    fn pack_round_trip_lengths() {
        let mut rng = StdRng::seed_from_u64(3);
        for n in (0..=70usize).chain([95, 96, 97, 511, 512, 513]) {
            let values: Vec<u32> = (0..n).map(|_| rng.random::<u32>() & 0x1FFF).collect();
            let mut packed = vec![0u8; n.div_ceil(8) * 13];
            pack::<13>(&values, &mut packed);
            let mut out = Vec::new();
            unpack(13, &packed, 0, n, &mut out).unwrap();
            assert_eq!(out, values);
        }
    }
}
