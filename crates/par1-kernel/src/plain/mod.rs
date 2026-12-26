//! PLAIN encoding and decoding for fixed-width values, booleans, and byte
//! arrays.
//!
//! Fixed-width [`PlainValue`] types (`u16`, `i32`, `u32`, `i64`, `u64`, `f32`,
//! `f64`) encode to little-endian bytes via [`encode`] and [`encode_with_valid`],
//! compacting out nulls in one pass when given an optional [`BitSlice`]
//! selection. Use [`encode_mapped`] / [`encode_mapped_with_valid`] for values
//! that convert into another [`Pod`] wire representation (such as big-endian
//! decimals or narrowed integers).
//!
//! Variable-length byte-array encoding lives in [`bytes`], fixed-width and
//! boolean decoding in [`decode`], and byte-array decoding in [`decode_bytes`].
//!
//! # Example
//!
//! ```
//! use par1_ir::BitSlice;
//! use par1_kernel::plain::{decode, encode};
//!
//! let values = [10_i32, 20, 30, 40];
//! let mask = BitSlice::try_new(&[0b1011_u8], 0, 4)?;
//! let mut encoded = Vec::new();
//! encode(&values, Some(mask), &mut encoded);
//!
//! let mut decoded = Vec::new();
//! let consumed = decode::decode::<i32>(&encoded, 3, &mut decoded)?;
//! assert_eq!(consumed, encoded.len());
//! assert_eq!(decoded, [10, 20, 40]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod bytes;
pub mod decode;
pub mod decode_bytes;

use par1_ir::bit::BitChunks;
use par1_ir::{BitSlice, Pod};

use crate::buffers::extend_with;
use crate::compact::{compact_append_bytes_width, compact_append_mapped_bytes};

mod sealed {
    pub trait Sealed: Sized {
        fn plain_chunks(bytes: &[u8]) -> &[Self::PlainBytes]
        where
            Self: super::PlainValue;
    }
}

/// A fixed-width value whose PLAIN encoding is its little-endian bytes, which
/// [`encode`] writes and [`decode::decode`] reads.
///
/// Implemented for the integers of 2, 4 and 8 bytes and the floats, whose
/// every bit pattern is a value.
pub trait PlainValue: sealed::Sealed + Pod {
    /// `size_of::<Self>()`.
    const WIDTH: usize;

    /// `[u8; Self::WIDTH]`.
    type PlainBytes: Pod;

    /// Borrows the PLAIN bytes on little-endian targets. Returns `None` on
    /// big-endian targets.
    fn le_slice(values: &[Self]) -> Option<&[u8]> {
        cfg!(target_endian = "little").then(|| Pod::as_pod_bytes(values))
    }

    /// Writes the PLAIN bytes of `self` to `dst`, which is `WIDTH` long.
    fn write_le(self, dst: &mut [u8]);

    /// The PLAIN bytes of `self`.
    fn plain_bytes(self) -> Self::PlainBytes;

    /// The value of its PLAIN bytes.
    fn from_plain_bytes(bytes: Self::PlainBytes) -> Self;
}

macro_rules! plain_value {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {
            #[inline(always)]
            fn plain_chunks(bytes: &[u8]) -> &[<Self as PlainValue>::PlainBytes] {
                bytes.as_chunks::<{ size_of::<Self>() }>().0
            }
        }

        impl PlainValue for $t {
            const WIDTH: usize = std::mem::size_of::<$t>();

            type PlainBytes = [u8; std::mem::size_of::<$t>()];

            #[inline(always)]
            fn write_le(self, dst: &mut [u8]) {
                dst.copy_from_slice(&self.to_le_bytes());
            }

            #[inline(always)]
            fn plain_bytes(self) -> Self::PlainBytes {
                self.to_le_bytes()
            }

            #[inline(always)]
            fn from_plain_bytes(bytes: Self::PlainBytes) -> Self {
                <$t>::from_le_bytes(bytes)
            }
        }
    )*};
}

plain_value!(u16, i32, u32, i64, u64, f32, f64);

#[inline(always)]
fn encode_selected<T: PlainValue>(
    values: &[T],
    selection: BitSlice<'_>,
    valid: usize,
    out: &mut Vec<u8>,
) {
    if let Some(bytes) = T::le_slice(values)
        && matches!(size_of::<T>(), 1 | 2 | 4 | 8 | 16)
    {
        assert_eq!(selection.len(), values.len(), "selection length mismatch");
        let chunks = BitChunks::new(selection.bytes(), selection.offset(), selection.len());
        compact_append_bytes_width(size_of::<T>(), bytes, &chunks, valid, out);
    } else {
        encode_mapped_selected(values, selection, valid, out, T::plain_bytes);
    }
}

#[inline(always)]
fn encode_mapped_selected<T: Copy, O: Pod>(
    values: &[T],
    selection: BitSlice<'_>,
    valid: usize,
    out: &mut Vec<u8>,
    map: impl Fn(T) -> O,
) {
    assert_eq!(selection.len(), values.len(), "selection length mismatch");
    let chunks = BitChunks::new(selection.bytes(), selection.offset(), selection.len());
    compact_append_mapped_bytes(values, &chunks, valid, out, map);
}

/// Appends the PLAIN bytes of each valid value of `values` to `out`, in order.
///
/// When `selection` is `Some`, it selects the values to encode; when `None`,
/// every value of `values` is encoded.
///
/// # Panics
///
/// Panics if `selection.len() != values.len()` or the output does not fit in a
/// buffer.
#[inline(always)]
pub fn encode<T: PlainValue>(values: &[T], selection: Option<BitSlice<'_>>, out: &mut Vec<u8>) {
    match selection {
        Some(selection) => {
            assert_eq!(selection.len(), values.len(), "selection length mismatch");
            encode_selected(values, selection, selection.valid_count(), out);
        }
        None => match T::le_slice(values) {
            Some(bytes) => out.extend_from_slice(bytes),
            None => encode_mapped(values, None, out, T::plain_bytes),
        },
    }
}

/// Like [`encode`], using a caller-provided `valid` count as the capacity hint
/// without recounting `selection` up front and panicking if the actual number
/// of set bits in `selection` differs from `valid`.
///
/// # Panics
///
/// Panics if the selection length differs from `values.len()`, the actual valid
/// count differs from `valid`, or the output does not fit in a buffer.
#[inline(always)]
pub fn encode_with_valid<T: PlainValue>(
    values: &[T],
    selection: Option<BitSlice<'_>>,
    valid: usize,
    out: &mut Vec<u8>,
) {
    match selection {
        Some(selection) => encode_selected(values, selection, valid, out),
        None => {
            assert_eq!(
                valid,
                values.len(),
                "valid count does not match slice length"
            );
            encode(values, None, out);
        }
    }
}

/// Appends the bytes of `map(v)` for each valid value `v` of `values` to `out`,
/// in order.
///
/// When `selection` is `Some`, it selects the values to map; when `None`,
/// every value of `values` is mapped.
///
/// # Panics
///
/// Panics if `selection.len() != values.len()` or the output does not fit in a
/// buffer.
#[inline(always)]
pub fn encode_mapped<T: Copy, O: Pod>(
    values: &[T],
    selection: Option<BitSlice<'_>>,
    out: &mut Vec<u8>,
    map: impl Fn(T) -> O,
) {
    match selection {
        Some(selection) => {
            assert_eq!(selection.len(), values.len(), "selection length mismatch");
            encode_mapped_selected(values, selection, selection.valid_count(), out, map);
        }
        None => {
            let bytes = values
                .len()
                .checked_mul(size_of::<O>())
                .expect("the mapped values fit a buffer");
            extend_with(out, bytes, |dst| dst.write_map_pod(values, map));
        }
    }
}

/// Like [`encode_mapped`], using a caller-provided `valid` count as the
/// capacity hint without recounting `selection` up front and panicking if the
/// actual number of set bits in `selection` differs from `valid`.
///
/// # Panics
///
/// Panics if the selection length differs from `values.len()`, the actual valid
/// count differs from `valid`, or the output does not fit in a buffer.
#[inline(always)]
pub fn encode_mapped_with_valid<T: Copy, O: Pod>(
    values: &[T],
    selection: Option<BitSlice<'_>>,
    valid: usize,
    out: &mut Vec<u8>,
    map: impl Fn(T) -> O,
) {
    match selection {
        Some(selection) => encode_mapped_selected(values, selection, valid, out, map),
        None => {
            assert_eq!(
                valid,
                values.len(),
                "valid count does not match slice length"
            );
            encode_mapped(values, None, out, map);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compact::tests::{bitmap, mixed_validity};
    use crate::test_sizes::{StdRng, or_miri};
    use rand::prelude::*;

    #[test]
    fn native_and_mapped_agree() {
        let values = [1i32, -2, i32::MAX, i32::MIN];
        let mut a = Vec::new();
        let mut b = Vec::new();
        encode(&values, None, &mut a);
        encode_mapped(&values, None, &mut b, PlainValue::plain_bytes);
        assert_eq!(a, b);
        assert_eq!(&a[4..8], &(-2i32).to_le_bytes());
    }

    fn check_mapped_compaction<const N: usize>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..or_miri(400, 2) {
            // Under Miri words enough to reach those compacted whole
            let n = rng.random_range(or_miri(0..400, 130..200));
            let shift = rng.random_range(0..64);
            let valid = mixed_validity(&mut rng, n, shift);
            let values: Vec<[u8; N]> = (0..n).map(|_| rng.random()).collect();
            let bits = bitmap(&valid);
            let nulls = BitSlice::try_new(bits.as_slice(), 0, n).unwrap();
            let offset = match rng.random_bool(0.5) {
                true => shift.min(n),
                false => rng.random_range(0..=n),
            };
            let len = rng.random_range(0..=n - offset);
            let count = valid[offset..offset + len].iter().filter(|&&v| v).count();
            let expected: Vec<[u8; N]> = (offset..offset + len)
                .filter(|&i| valid[i])
                .map(|i| values[i])
                .collect();

            let mut bytes = Vec::with_capacity(1 + expected.len() * N);
            bytes.push(7u8);
            let capacity = bytes.capacity();
            let selection = nulls.window(offset, len).unwrap().verify();
            assert_eq!(selection.known_valid_count(), Some(count));
            encode_mapped(
                &values[offset..offset + len],
                Some(selection),
                &mut bytes,
                |v| v,
            );
            assert_eq!(bytes.capacity(), capacity);
            assert_eq!(bytes[0], 7);
            assert_eq!(&bytes[1..], expected.as_flattened());
        }
    }

    #[test]
    fn mapped_compaction_matches_reference() {
        check_mapped_compaction::<1>(1);
        check_mapped_compaction::<2>(2);
        check_mapped_compaction::<4>(4);
        check_mapped_compaction::<8>(8);
        check_mapped_compaction::<9>(9);
        check_mapped_compaction::<12>(12);
        check_mapped_compaction::<16>(16);
        check_mapped_compaction::<32>(32);
    }

    /// [`encode`] with nulls, whose 4-byte values take a vector kernel on
    /// aarch64, against the portable kernel and the reference.
    fn check_plain<T: PlainValue>(seed: u64, value: impl Fn(&mut StdRng) -> T) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..or_miri(400, 3) {
            let n = rng.random_range(or_miri(0..400, 130..200));
            let shift = rng.random_range(0..64);
            let valid = mixed_validity(&mut rng, n, shift);
            let values: Vec<T> = (0..n).map(|_| value(&mut rng)).collect();
            let bits = bitmap(&valid);
            let nulls = BitSlice::try_new(bits.as_slice(), 0, n).unwrap();
            let offset = rng.random_range(0..=n);
            let len = rng.random_range(0..=n - offset);
            let mut expected = vec![7u8];
            for i in (offset..offset + len).filter(|&i| valid[i]) {
                let at = expected.len();
                expected.resize(at + T::WIDTH, 0);
                values[i].write_le(&mut expected[at..]);
            }

            let mut got = Vec::with_capacity(expected.len());
            got.push(7u8);
            let capacity = got.capacity();
            encode(
                &values[offset..offset + len],
                Some(nulls.window(offset, len).unwrap().verify()),
                &mut got,
            );
            assert_eq!(got.capacity(), capacity);
            assert_eq!(got, expected);

            let mut portable = vec![7u8];
            encode_mapped(
                &values[offset..offset + len],
                Some(nulls.window(offset, len).unwrap().verify()),
                &mut portable,
                PlainValue::plain_bytes,
            );
            assert_eq!(portable, expected);
        }
    }

    #[test]
    fn plain_compaction_matches_reference() {
        check_plain(1, |r| r.random::<u32>());
        check_plain(2, |r| r.random::<i32>());
        check_plain(3, |r| f32::from_bits(r.random()));
        check_plain(4, |r| r.random::<i64>());
        check_plain(5, |r| f64::from_bits(r.random()));
    }

    #[test]
    fn mapped_bytes() {
        let values: Vec<i128> = (0..150).map(|i| i * 0x0102_0304_0506_0708_090a).collect();
        let mut got = vec![7u8];
        encode_mapped(&values, None, &mut got, |v| v.to_be_bytes());
        let mut expected = vec![7u8];
        for v in &values {
            expected.extend_from_slice(&v.to_be_bytes());
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn compaction_bytes_matches_native() {
        let values: Vec<i64> = (0..200).collect();
        let bits = bitmap(&(0..200).map(|i| i % 3 != 0).collect::<Vec<_>>());
        let nulls = BitSlice::try_new(bits.as_slice(), 0, 200).unwrap();
        let expected: Vec<i64> = (1..150).filter(|i| i % 3 != 0).collect();

        let mut bytes = Vec::new();
        encode_mapped(
            &values[1..150],
            Some(nulls.window(1, 149).unwrap().verify()),
            &mut bytes,
            PlainValue::plain_bytes,
        );
        let mut want = Vec::new();
        encode(&expected, None, &mut want);
        assert_eq!(bytes, want);
    }

    /// A sliced bitmap and a selection within the slice both shift the
    /// starting bit, including windows that cross word boundaries.
    #[test]
    fn sliced_selections_use_precomputed_counts() {
        let total = or_miri(300usize, 135usize);
        let bits: Vec<bool> = (0..total).map(|i| i % 5 != 0 && i % 11 != 0).collect();
        let packed = bitmap(&bits);
        let whole = BitSlice::try_new(packed.as_slice(), 0, bits.len()).unwrap();
        let values: Vec<i32> = (0..total as i32).collect();

        let shifts: &[usize] = or_miri(&[0, 1, 7, 63, 64, 65, 129], &[0, 7, 63, 64]);
        let offsets: &[usize] = or_miri(&[0, 1, 63, 64, 127], &[0, 63, 64]);
        for &shift in shifts {
            let nulls = whole.window(shift, total - shift).unwrap();
            let available = total - shift;

            for &offset in offsets {
                let offset = offset.min(available);

                let lens = or_miri(
                    vec![0usize, 1, 64, 65, available - offset],
                    vec![0usize, 1, 65, available - offset],
                );
                for len in lens {
                    let len = len.min(available - offset);
                    let valid = bits[shift + offset..shift + offset + len]
                        .iter()
                        .filter(|&&bit| bit)
                        .count();
                    let expected: Vec<i32> = (offset..offset + len)
                        .filter(|&i| bits[shift + i])
                        .map(|i| values[shift + i])
                        .collect();
                    let selection = nulls.window(offset, len).unwrap().verify();
                    assert_eq!(selection.known_valid_count(), Some(valid));
                    let selection = Some(selection);
                    let slice = &values[shift..shift + available][offset..offset + len];

                    let mut native = Vec::new();
                    encode(slice, selection, &mut native);
                    let expected: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
                    assert_eq!(native, expected, "{shift} {offset} {len}");

                    let mut mapped = Vec::new();
                    encode_mapped(slice, selection, &mut mapped, PlainValue::plain_bytes);
                    assert_eq!(mapped, native, "{shift} {offset} {len}");
                }
            }
        }
    }
}
