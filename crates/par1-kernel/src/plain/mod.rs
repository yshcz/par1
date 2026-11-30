//! PLAIN encoding of fixed-width values and byte arrays into a page buffer,
//! and PLAIN decoding ([`decode`], [`decode_bytes`]).

pub mod bytes;
pub mod decode;
pub mod decode_bytes;

use arrow_buffer::bit_chunk_iterator::BitChunks;
use arrow_buffer::{ArrowNativeType, NullBuffer};

use crate::validity::compact;

mod sealed {
    pub trait Sealed {}
}

/// A fixed-width value whose PLAIN encoding is its little-endian bytes, which
/// [`encode`] writes and [`decode::decode`] reads.
///
/// Implemented for the integers of 2, 4 and 8 bytes and the floats, whose
/// every bit pattern is a value.
pub trait PlainValue: sealed::Sealed + Copy + Send + Sync + 'static {
    /// `size_of::<Self>()`.
    const WIDTH: usize;

    /// `[u8; Self::WIDTH]`.
    type PlainBytes: Bytes;

    /// Writes the PLAIN bytes of `self` to `dst`, which is `WIDTH` long.
    fn write_le(self, dst: &mut [u8]);

    /// The PLAIN bytes of `self`.
    fn plain_bytes(self) -> Self::PlainBytes;

    /// The value of its PLAIN bytes.
    fn from_plain_bytes(bytes: Self::PlainBytes) -> Self;

    /// Groups bytes into complete PLAIN values without requiring alignment.
    #[doc(hidden)]
    fn plain_chunks(bytes: &[u8]) -> &[Self::PlainBytes];
}

macro_rules! plain_value {
    ($($t:ty),*) => {$(
        impl sealed::Sealed for $t {}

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

            #[inline(always)]
            fn plain_chunks(bytes: &[u8]) -> &[Self::PlainBytes] {
                bytes.as_chunks::<{ size_of::<Self>() }>().0
            }
        }
    )*};
}

plain_value!(u16, i32, u32, i64, u64, f32, f64);

/// A type whose values are plain bytes, so that they can be written into a
/// byte buffer as they are.
///
/// # Safety
///
/// Every byte of every value is initialized, as the type has no padding, and
/// any bytes are a value.
pub unsafe trait Bytes: Copy {}

// SAFETY: byte arrays have no padding
unsafe impl<const N: usize> Bytes for [u8; N] {}

/// The valid values of a slice, selected by a validity bitmap.
///
/// Bit `offset + i` of `nulls` selects `values[i]`, and `valid` is the number
/// of set bits of `nulls` in `offset..offset + values.len()`. The kernels
/// reserve and write exactly `valid` values, checking the count during
/// compaction without a separate bitmap scan.
#[derive(Debug, Clone, Copy)]
pub struct Selection<'a> {
    /// The bitmap of the values.
    pub nulls: &'a NullBuffer,
    /// The bit of `nulls` of the first value.
    pub offset: usize,
    /// The number of set bits of `nulls` in `offset..offset + values.len()`.
    pub valid: usize,
}

/// Appends the PLAIN bytes of each valid value of `values` to `out`, in order.
///
/// When `selection` is `Some`, it selects the values to encode; when `None`,
/// every value of `values` is encoded.
///
/// # Panics
///
/// Panics if the selection is outside the bitmap, its valid count is
/// incorrect, or the output does not fit in a buffer.
#[inline(always)]
pub fn encode<T: PlainValue + ArrowNativeType>(
    values: &[T],
    selection: Option<Selection<'_>>,
    out: &mut Vec<u8>,
) {
    match selection {
        Some(selection) => {
            const COPY: bool = cfg!(target_endian = "little");
            encode_compacted::<T, T::PlainBytes, COPY>(values, selection, out, T::plain_bytes);
        }
        None => {
            #[cfg(target_endian = "little")]
            {
                use arrow_buffer::ToByteSlice;
                out.extend_from_slice(values.to_byte_slice());
            }

            #[cfg(not(target_endian = "little"))]
            encode_mapped(values, None, out, T::plain_bytes);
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
/// Panics if the selection is outside the bitmap, its valid count is
/// incorrect, or the output does not fit in a buffer.
#[inline(always)]
pub fn encode_mapped<T: Copy, O: Bytes>(
    values: &[T],
    selection: Option<Selection<'_>>,
    out: &mut Vec<u8>,
    map: impl Fn(T) -> O,
) {
    match selection {
        Some(selection) => encode_compacted::<T, O, false>(values, selection, out, map),
        None => {
            let bytes = values
                .len()
                .checked_mul(size_of::<O>())
                .expect("the mapped values fit a buffer");
            out.reserve(bytes);
            let dst = out.spare_capacity_mut().as_mut_ptr().cast::<O>();
            for (i, &v) in values.iter().enumerate() {
                // SAFETY: the reserve makes `dst` writable for `values.len()`
                // values of `O`
                unsafe { dst.add(i).write_unaligned(map(v)) };
            }
            // SAFETY: the loop initialized the `values.len()` values after the
            // length, all of whose bytes are initialized as `O: Bytes`
            unsafe { out.set_len(out.len() + bytes) };
        }
    }
}

/// Compacts the values `selection` selects into `out` as bytes of `O`. With
/// `COPY`, the bytes of `f(v)` must be those of `v`.
#[inline(always)]
fn encode_compacted<T: Copy, O: Bytes, const COPY: bool>(
    values: &[T],
    selection: Selection<'_>,
    out: &mut Vec<u8>,
    f: impl Fn(T) -> O,
) {
    let Selection {
        nulls,
        offset,
        valid,
    } = selection;
    assert!(
        offset <= nulls.len() && values.len() <= nulls.len() - offset,
        "selection outside the validity bitmap"
    );
    let chunks = BitChunks::new(nulls.validity(), nulls.offset() + offset, values.len());
    assert!(valid <= values.len(), "valid count larger than values");
    let bytes = valid
        .checked_mul(size_of::<O>())
        .expect("the selected values fit a buffer");
    out.reserve(bytes);
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<O>();
    // SAFETY: `chunks` covers `values`, and the reserve makes `dst`
    // writable for `valid` unaligned values of `O`; whatever
    // bytes `COPY` moves are a value of `O: Bytes`. `compact` panics if
    // `valid` is smaller than the number of set bits, before any write out
    // of bounds, and the assert below checks the other direction before
    // `set_len`.
    let written = unsafe { compact::<T, O, COPY>(&chunks, valid, values, dst, f) };
    assert_eq!(written, valid, "valid count larger than set bits");
    // SAFETY: `compact` initialized the `valid` values after the length, all
    // of whose bytes are initialized as `O: Bytes`
    unsafe { out.set_len(out.len() + bytes) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_sizes::{StdRng, or_miri};
    use crate::validity::tests::mixed_validity;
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

    #[test]
    #[should_panic(expected = "valid count smaller than set bits")]
    fn a_selection_with_a_small_count_in_a_full_word_panics() {
        let values = [42i32; 128];
        let nulls = NullBuffer::new_valid(values.len());
        encode(
            &values,
            Some(Selection {
                nulls: &nulls,
                offset: 0,
                valid: 127,
            }),
            &mut Vec::new(),
        );
    }

    /// A count below the number of set bits panics before the kernel writes
    /// past the buffer, in debug and release builds alike.
    #[test]
    #[should_panic(expected = "valid count")]
    fn a_selection_with_a_small_count_panics() {
        let values = [1i32, 2, 3, 4];
        let nulls = NullBuffer::from(vec![true; 4]);
        let mut out = Vec::new();
        encode(
            &values,
            Some(Selection {
                nulls: &nulls,
                offset: 0,
                valid: 3,
            }),
            &mut out,
        );
    }

    /// A count above the number of set bits panics before the length exposes
    /// uninitialized values, in debug and release builds alike.
    #[test]
    #[should_panic(expected = "valid count")]
    fn a_selection_with_a_large_count_panics() {
        let values = [1i32, 2, 3, 4];
        let nulls = NullBuffer::from(vec![true, false, false, false]);
        let mut out = Vec::new();
        encode(
            &values,
            Some(Selection {
                nulls: &nulls,
                offset: 0,
                valid: 3,
            }),
            &mut out,
        );
    }

    fn check_mapped_compaction<const N: usize>(seed: u64) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..or_miri(400, 2) {
            // Under Miri words enough to reach those compacted whole
            let n = rng.random_range(or_miri(0..400, 256..400));
            let shift = rng.random_range(0..64);
            let valid = mixed_validity(&mut rng, n, shift);
            let values: Vec<[u8; N]> = (0..n).map(|_| rng.random()).collect();
            let nulls = NullBuffer::from(valid.clone());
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
            encode_mapped(
                &values[offset..offset + len],
                Some(Selection {
                    nulls: &nulls,
                    offset,
                    valid: count,
                }),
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
    fn check_plain<T: PlainValue + ArrowNativeType>(seed: u64, value: impl Fn(&mut StdRng) -> T) {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..or_miri(400, 3) {
            let n = rng.random_range(or_miri(0..400, 256..400));
            let shift = rng.random_range(0..64);
            let valid = mixed_validity(&mut rng, n, shift);
            let values: Vec<T> = (0..n).map(|_| value(&mut rng)).collect();
            let nulls = NullBuffer::from(valid.clone());
            let offset = rng.random_range(0..=n);
            let len = rng.random_range(0..=n - offset);
            let count = valid[offset..offset + len].iter().filter(|&&v| v).count();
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
                Some(Selection {
                    nulls: &nulls,
                    offset,
                    valid: count,
                }),
                &mut got,
            );
            assert_eq!(got.capacity(), capacity);
            assert_eq!(got, expected);

            let mut portable = vec![7u8];
            encode_mapped(
                &values[offset..offset + len],
                Some(Selection {
                    nulls: &nulls,
                    offset,
                    valid: count,
                }),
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
        let nulls = NullBuffer::from((0..200).map(|i| i % 3 != 0).collect::<Vec<_>>());
        let expected: Vec<i64> = (1..150).filter(|i| i % 3 != 0).collect();

        let mut bytes = Vec::new();
        encode_mapped(
            &values[1..150],
            Some(Selection {
                nulls: &nulls,
                offset: 1,
                valid: expected.len(),
            }),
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
        let bits: Vec<bool> = (0..300).map(|i| i % 5 != 0 && i % 11 != 0).collect();
        let whole = NullBuffer::from(bits.clone());
        let values: Vec<i32> = (0..300).collect();

        for shift in [0usize, 1, 7, 63, 64, 65, 129] {
            let nulls = whole.slice(shift, 300 - shift);
            let available = 300 - shift;

            for offset in [0usize, 1, 63, 64, 127] {
                let offset = offset.min(available);

                for len in [0usize, 1, 64, 65, available - offset] {
                    let len = len.min(available - offset);
                    let valid = bits[shift + offset..shift + offset + len]
                        .iter()
                        .filter(|&&bit| bit)
                        .count();
                    let expected: Vec<i32> = (offset..offset + len)
                        .filter(|&i| bits[shift + i])
                        .map(|i| values[shift + i])
                        .collect();
                    let selection = Some(Selection {
                        nulls: &nulls,
                        offset,
                        valid,
                    });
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
