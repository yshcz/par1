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
pub unsafe trait Pod: Copy + Send + Sync + 'static {
    /// Borrows the initialized bytes of `values` in native byte order.
    #[inline]
    #[must_use]
    fn as_pod_bytes(values: &[Self]) -> &[u8] {
        // SAFETY: `Pod` guarantees `Self` has no padding bytes. The byte slice
        // covers only initialized bytes and inherits `values`'s lifetime.
        unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
    }
}

// SAFETY: Fixed-size byte arrays have no padding and accept all bit patterns.
unsafe impl<const N: usize> Pod for [u8; N] {}
// SAFETY: Fixed-size `u128` arrays have no padding and accept all bit patterns.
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
