//! Typed dictionary keys from the indices of a dictionary-encoded data page,
//! under the [decoding contract](crate#decoding-contract): [`decode_keys`].
//!
//! The indices of a page are the keys of a `par1-ir` dictionary column whose
//! values are the dictionary page, so a reader that keeps the dictionary
//! unpacks them straight into the key buffer instead of gathering values. An
//! RLE run is a fill, a bit-packed run is unpacked with its maximum computed
//! in the same pass, and the maximum of the call is checked once against the
//! length of the dictionary: no branch per key.
//!
//! Keys of 32 bits (and of 8, for indices of at most 8 bits) are unpacked in
//! place; the other widths through a block of `u32` on the stack, narrowed
//! or widened in a pass that vectorizes.

use par1_format::errors::{ParquetError, Result};

use crate::buffers::reserve;
use crate::rle::BoundHybrid;

/// Indices unpacked at a time for keys converted from `u32`.
const BLOCK: usize = 256;

fn check_max(n: usize, len: usize, max: u32) -> Result<()> {
    // The maximum of no index is 0, which an empty dictionary does not hold.
    if n > 0 && max as usize >= len {
        return Err(ParquetError::general_fmt(format_args!(
            "dictionary index {max} out of a dictionary of {len} values"
        )));
    }
    Ok(())
}

mod sealed {
    use par1_format::errors::Result;

    use crate::rle::BoundHybrid;

    pub trait Sealed: Sized {
        fn decode_into(
            indices: &mut BoundHybrid<'_>,
            len: usize,
            n: usize,
            out: &mut Vec<Self>,
        ) -> Result<()>;
    }
}

/// Native integer type of a `par1-ir` dictionary key ([`par1_ir::DictKey`]):
/// `i8`, `i16`, `i32`, `i64`, `u8`, `u16`, `u32`, or `u64`.
pub trait Key: Copy + Default + Send + Sync + 'static + sealed::Sealed {
    /// The most entries a dictionary of these keys indexes: the largest key,
    /// plus one.
    const ENTRIES: u64;

    /// The key of index `i`, which is below [`Self::ENTRIES`].
    fn from_index(i: u32) -> Self;
}

/// Unpacks dictionary indices through a stack block of `u32`.
#[inline]
fn decode_via_u32<K: Key>(
    indices: &mut BoundHybrid<'_>,
    len: usize,
    n: usize,
    out: &mut Vec<K>,
) -> Result<()> {
    reserve(out, n)?;
    let start = out.len();
    let mut block = [0u32; BLOCK];
    let mut max = 0;
    let mut left = n;
    while left > 0 {
        let k = left.min(BLOCK);
        let b = &mut block[..k];
        let m = match indices.decode_u32_slice_max(b) {
            Ok(m) => m,
            Err(err) => {
                out.truncate(start);
                return Err(err);
            }
        };
        max = max.max(m);
        out.extend(b.iter().map(|&i| K::from_index(i)));
        left -= k;
    }
    if let Err(err) = check_max(n, len, max) {
        out.truncate(start);
        return Err(err);
    }
    Ok(())
}

macro_rules! key {
    ($($t:ty => $entries:expr, $from:expr, $decode:expr;)*) => {$(
        impl sealed::Sealed for $t {
            #[inline]
            fn decode_into(
                indices: &mut BoundHybrid<'_>,
                len: usize,
                n: usize,
                out: &mut Vec<Self>,
            ) -> Result<()> {
                $decode(indices, len, n, out)
            }
        }

        impl Key for $t {
            const ENTRIES: u64 = $entries;

            #[inline(always)]
            fn from_index(i: u32) -> Self {
                $from(i)
            }
        }
    )*};
}

/// Unpacks `u8` keys in place when the indices have at most 8 bits.
#[inline]
fn decode_u8(indices: &mut BoundHybrid<'_>, len: usize, n: usize, out: &mut Vec<u8>) -> Result<()> {
    if indices.bit_width() > 8 {
        return decode_via_u32(indices, len, n, out);
    }
    indices
        .decode_vec::<u8, true>(n, out, |max| check_max(n, len, max))
        .map(|_| ())
}

/// Unpacks `u32` keys in place.
#[inline]
fn decode_u32(
    indices: &mut BoundHybrid<'_>,
    len: usize,
    n: usize,
    out: &mut Vec<u32>,
) -> Result<()> {
    indices
        .decode_vec::<u32, true>(n, out, |max| check_max(n, len, max))
        .map(|_| ())
}

key! {
    u8 => 1 << 8, |i: u32| i as u8, decode_u8;
    i8 => 1 << 7, |i: u32| i as i8, decode_via_u32::<i8>;
    u16 => 1 << 16, |i: u32| i as u16, decode_via_u32::<u16>;
    i16 => 1 << 15, |i: u32| i as i16, decode_via_u32::<i16>;
    u32 => 1 << 32, |i: u32| i, decode_u32;
    i32 => 1 << 31, |i: u32| i as i32, decode_via_u32::<i32>;
    u64 => u64::MAX, u64::from, decode_via_u32::<u64>;
    i64 => i64::MAX as u64, i64::from, decode_via_u32::<i64>;
}

/// Appends the next `n` indices of `indices` to `out` as keys of a
/// dictionary of `len` values.
///
/// Returns an error unless every index is below `len`, and if `len` is more
/// than the keys index ([`Key::ENTRIES`]); then `out` is unchanged.
pub fn decode_keys<K: Key>(
    indices: &mut BoundHybrid<'_>,
    len: usize,
    n: usize,
    out: &mut Vec<K>,
) -> Result<()> {
    if len as u64 > K::ENTRIES {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "a dictionary of {len} values for keys of {} bits",
            8 * size_of::<K>()
        )));
    }
    K::decode_into(indices, len, n, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rle::{HybridDecoder, encode_hybrid};
    use crate::test_sizes::{StdRng, or_miri};
    use rand::prelude::*;

    /// The keys of `stream` (indices of `bit_width` bits), `n` at a time,
    /// against the indices one by one.
    fn check<K: Key + PartialEq + std::fmt::Debug>(
        stream: &[u8],
        bit_width: u8,
        values: &[u32],
        len: usize,
        n: usize,
    ) {
        let mut want = HybridDecoder::new(stream, bit_width).unwrap();
        let mut got = HybridDecoder::new(stream, bit_width).unwrap();
        let mut keys: Vec<K> = vec![K::default(); 3];
        let mut at = 0;
        while at < values.len() {
            let k = n.min(values.len() - at);
            let mut indices = Vec::new();
            let ok = want.decode_checked(k, len as u32, &mut indices).is_ok()
                && len as u64 <= K::ENTRIES;
            match decode_keys(&mut got.as_bound(), len, k, &mut keys) {
                Ok(()) => {
                    assert!(ok);
                    let tail = &keys[keys.len() - k..];
                    let expect: Vec<K> = indices.iter().map(|&i| K::from_index(i)).collect();
                    assert_eq!(tail, expect.as_slice());
                }
                Err(_) => {
                    assert!(!ok, "{indices:?} of {len}");
                    assert_eq!(keys.len(), 3 + at);
                    return;
                }
            }
            at += k;
        }
        assert_eq!(keys.len(), 3 + values.len());
    }

    #[test]
    fn keys_match_the_checked_indices() {
        let mut rng = StdRng::seed_from_u64(1);
        // Under Miri one round of each bit width
        for round in 0..or_miri(400, 11) {
            let bit_width = [0, 1, 3, 7, 8, 9, 12, 16, 17, 31, 32][round % 11];
            let max = match bit_width {
                0 => 0,
                32 => u32::MAX,
                w => (1u32 << w) - 1,
            };
            // Under Miri a short and a long stream in turn
            let count = or_miri(rng.random_range(0..700), [32, 140][round % 2]);
            let runs = rng.random_bool(0.5);
            let values: Vec<u32> = (0..count)
                .map(|i| match runs {
                    true => ((i / 50) as u32).min(max),
                    false => rng.random_range(0..=max.min(300)),
                })
                .collect();
            let mut stream = Vec::new();
            encode_hybrid(&values, bit_width, &mut stream).unwrap();
            let largest = values.iter().copied().max().unwrap_or(0) as usize;
            let len = [largest + 1, largest, 0, 127, 128, 300][rng.random_range(0..6)];
            // Under Miri pick small piece size on short streams and larger chunks on long ones.
            let n = if cfg!(miri) {
                if round % 2 == 0 {
                    [1, 7, 64][(round / 2) % 3]
                } else {
                    [64, 256, 1000][(round / 2) % 3]
                }
            } else {
                [1, 7, 64, 256, 1000][rng.random_range(0..5)]
            };
            // Under Miri check half the key widths per round so every key type
            // still runs across both short and wide-block streams.
            if !cfg!(miri) || round % 2 == 0 {
                check::<u8>(&stream, bit_width, &values, len, n);
                check::<i16>(&stream, bit_width, &values, len, n);
                check::<u32>(&stream, bit_width, &values, len, n);
                check::<i64>(&stream, bit_width, &values, len, n);
            }
            if !cfg!(miri) || round % 2 == 1 {
                check::<i8>(&stream, bit_width, &values, len, n);
                check::<u16>(&stream, bit_width, &values, len, n);
                check::<i32>(&stream, bit_width, &values, len, n);
                check::<u64>(&stream, bit_width, &values, len, n);
            }
        }
    }

    #[test]
    fn hostile_streams_do_not_panic() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..or_miri(300, 30) {
            let stream = crate::rle::hostile_bit_stream(&mut rng);
            let bit_width = rng.random_range(0..=40);
            let Ok(mut d) = HybridDecoder::new(&stream, bit_width) else {
                continue;
            };
            let mut keys: Vec<i16> = Vec::new();
            let n = rng.random_range(0..or_miri(5000, 1000));
            let len = rng.random_range(0..40_000);
            if decode_keys(&mut d.as_bound(), len, n, &mut keys).is_err() {
                assert!(keys.is_empty());
            }
        }
        // A dictionary larger than the keys index
        let mut d = HybridDecoder::new(&[2, 0], 1).unwrap();
        let mut keys: Vec<i8> = Vec::new();
        assert!(decode_keys(&mut d.as_bound(), 129, 1, &mut keys).is_err());
        assert!(decode_keys(&mut d.as_bound(), 128, 1, &mut keys).is_ok());
        // An empty dictionary holds no index, but takes no key
        let mut d = HybridDecoder::new(&[2, 0], 1).unwrap();
        assert!(decode_keys(&mut d.as_bound(), 0, 0, &mut keys).is_ok());
        assert!(decode_keys(&mut d.as_bound(), 0, 1, &mut keys).is_err());
    }
}
