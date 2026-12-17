//! Plain-old-data marker traits and fixed-width scalar representations shared
//! across buffers, offsets, values, schemas, and columns.

mod int256;

pub use int256::Int256;

mod sealed {
    pub trait Sealed {}
}

/// Plain-old-data representations with no padding bytes and where every bit
/// pattern is a valid value.
///
/// # Safety
///
/// Every byte of every initialized value of `Self` must be initialized (no
/// padding), and any sequence of `size_of::<Self>()` initialized bytes must
/// represent a valid value of `Self`.
#[expect(
    unsafe_code,
    reason = "defines the Pod layout contract and checked byte-reinterpretation helpers"
)]
pub unsafe trait Pod: Copy + Send + Sync + 'static {
    /// Borrows the initialized bytes of `values` in native byte order.
    #[inline]
    #[must_use]
    fn as_pod_bytes(values: &[Self]) -> &[u8] {
        // SAFETY: [invariant] `Pod` guarantees `Self` has no padding bytes.
        // The byte slice covers only initialized bytes and inherits `values`'s
        // lifetime.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
    }

    /// Mutably borrows the initialized bytes of `values` in native byte order.
    #[inline]
    #[must_use]
    fn as_pod_bytes_mut(values: &mut [Self]) -> &mut [u8] {
        // SAFETY: [invariant] `Pod` guarantees `Self` has no padding bytes and
        // accepts every bit pattern written through the returned byte slice.
        unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), size_of_val(values)) }
    }

    /// Reinterprets `bytes` as a slice of `Self` in native byte order when
    /// `Self` is non-zero-sized, `bytes` is empty or aligned for `Self`, and
    /// `bytes.len()` is an exact multiple of `size_of::<Self>()`.
    #[inline]
    #[must_use]
    fn try_from_pod_bytes(bytes: &[u8]) -> Option<&[Self]> {
        let elem = size_of::<Self>();
        if elem == 0 {
            return None;
        }
        if bytes.is_empty() {
            return Some(&[]);
        }
        let ptr = bytes.as_ptr().cast::<Self>();
        if !ptr.is_aligned() || !bytes.len().is_multiple_of(elem) {
            return None;
        }
        // SAFETY: [invariant] `Pod` guarantees every bit pattern is a valid
        // `Self`; `ptr` is non-null, aligned for `Self`, and spans
        // `bytes.len()` initialized immutable bytes divisible by `elem`.
        Some(unsafe { std::slice::from_raw_parts(ptr, bytes.len() / elem) })
    }

    /// Splits `bytes` into an unaligned prefix, an aligned middle slice of
    /// `Self` in native byte order, and an unaligned suffix.
    #[inline]
    #[must_use]
    fn align_pod_bytes(bytes: &[u8]) -> (&[u8], &[Self], &[u8]) {
        // SAFETY: [invariant] `Pod` guarantees `Self` has no padding and
        // accepts every bit pattern; `align_to` isolates unaligned ends.
        unsafe { bytes.align_to::<Self>() }
    }

    /// Reads one `Self` value in native byte order from the leading bytes of
    /// `bytes` without requiring alignment.
    ///
    /// # Panics
    ///
    /// Panics if `bytes.len() < size_of::<Self>()`.
    #[inline]
    #[must_use]
    fn read_pod_unaligned(bytes: &[u8]) -> Self {
        assert!(
            bytes.len() >= size_of::<Self>(),
            "pod read requires {} bytes, got {}",
            size_of::<Self>(),
            bytes.len()
        );
        // SAFETY: [local] Length >= `size_of::<Self>()` was asserted above,
        // and `Pod` guarantees every bit pattern is a valid `Self`.
        unsafe { bytes.as_ptr().cast::<Self>().read_unaligned() }
    }

    /// Reinterprets `values` as a slice of `U` when both types share the same
    /// non-zero size and alignment (enforced at compile time).
    #[inline]
    #[must_use]
    fn cast_pod_slice<U: Pod>(values: &[Self]) -> &[U] {
        const {
            assert!(size_of::<Self>() > 0 && size_of::<Self>() == size_of::<U>());
            assert!(align_of::<Self>() == align_of::<U>());
        }
        U::try_from_pod_bytes(Self::as_pod_bytes(values))
            .expect("matching non-zero Pod size and alignment")
    }
}

// SAFETY: Fixed-size byte arrays have no padding and accept all bit patterns.
#[expect(unsafe_code, reason = "[u8; N] satisfies Pod invariants")]
unsafe impl<const N: usize> Pod for [u8; N] {}
// SAFETY: Fixed-size `u128` arrays have no padding and accept all bit patterns.
#[expect(unsafe_code, reason = "[u128; N] satisfies Pod invariants")]
unsafe impl<const N: usize> Pod for [u128; N] {}

/// Scalar representations with no padding or invalid bit patterns.
///
/// This trait is sealed so shared bytes can be reinterpreted as these values.
pub trait Scalar: sealed::Sealed + Pod {
    /// Borrows the initialized bytes of `values` in native byte order.
    #[inline]
    #[must_use]
    fn as_bytes(values: &[Self]) -> &[u8] {
        <Self as Pod>::as_pod_bytes(values)
    }
}

macro_rules! scalars {
    ($($t:ty),+ $(,)?) => {$(
        // SAFETY: Every listed scalar type is padding-free and valid for all
        // bit patterns.
        #[expect(unsafe_code, reason = "listed scalar type satisfies Pod invariants")]
        unsafe impl Pod for $t {}
        impl sealed::Sealed for $t {}
        impl Scalar for $t {}
    )+};
}

/// A calendar interval of days and milliseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct DayTime {
    /// Days.
    pub days: i32,
    /// Milliseconds.
    pub milliseconds: i32,
}

/// A calendar interval of months, days, and nanoseconds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(C)]
pub struct MonthDayNano {
    /// Months.
    pub months: i32,
    /// Days.
    pub days: i32,
    /// Nanoseconds.
    pub nanoseconds: i64,
}

scalars!(
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    u64,
    i64,
    u128,
    i128,
    f32,
    f64,
    Int256,
    DayTime,
    MonthDayNano
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pod_byte_helpers_check_layout_and_round_trip() {
        let mut vals = [0x0102_0304u32, 0x0506_0708u32];
        let bytes = u32::as_pod_bytes(&vals).to_vec();
        assert_eq!(u32::try_from_pod_bytes(&[]), Some(&[][..]));
        assert_eq!(<[u8; 0]>::try_from_pod_bytes(&[]), None);
        assert_eq!(u32::try_from_pod_bytes(&bytes[..3]), None);
        assert_eq!(u32::try_from_pod_bytes(&bytes[1..5]), None);
        assert_eq!(
            u32::try_from_pod_bytes(u32::as_pod_bytes(&vals)),
            Some(&vals[..])
        );
        assert_eq!(
            u32::read_pod_unaligned(&bytes[1..5]),
            u32::from_ne_bytes(bytes[1..5].try_into().unwrap())
        );
        assert_eq!(u32::cast_pod_slice::<i32>(&vals).len(), 2);
        let mut_bytes = u32::as_pod_bytes_mut(&mut vals);
        mut_bytes[..4].copy_from_slice(&0x1122_3344u32.to_ne_bytes());
        assert_eq!(vals[0], 0x1122_3344u32);
    }

    #[test]
    #[should_panic(expected = "pod read requires 4 bytes, got 3")]
    fn read_pod_unaligned_rejects_short_slice() {
        let _ = u32::read_pod_unaligned(&[1, 2, 3]);
    }
}
