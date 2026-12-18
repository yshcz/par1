//! Plain-old-data marker traits and fixed-width scalar representations shared
//! across buffers, offsets, values, schemas, and columns.
//!
//! Two sealed traits govern byte-level reinterpretation:
//!
//! - [`Pod`] marks padding-free types where every bit pattern is valid and
//!   provides checked slice casting (`as_pod_bytes`, `try_from_pod_bytes`,
//!   `align_pod_bytes`). It covers all [`Scalar`] types plus fixed-size arrays
//!   `[T; N]` of `Pod` elements.
//! - [`Scalar`] is the subset of [`Pod`] types allowed as element types of
//!   [`crate::IrBuf`] and [`crate::RawBuf::from_vec`]: the primitive integers
//!   (`u8`..`u128`, `i8`..`i128`), floats (`f32`, `f64`), and the composite
//!   Parquet/Arrow scalar types [`Int256`], [`DayTime`], and [`MonthDayNano`].

mod int256;
mod pod;

pub use int256::Int256;
pub use pod::Pod;

mod sealed {
    pub trait Sealed {}
    pub trait PodSealed {}

    impl<T: PodSealed, const N: usize> PodSealed for [T; N] {}
}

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
        impl sealed::Sealed for $t {}
        impl sealed::PodSealed for $t {}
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

// Compile-time structural and padding-free proofs for composite scalar structs
// so any added, changed, or padded field fails to compile alongside their
// definitions and `unsafe impl Pod`.
const _: () = {
    const fn check_pod<T: Pod>() {}
    const fn check_day_time(v: DayTime) {
        let DayTime { days, milliseconds } = v;
        let _: (i32, i32) = (days, milliseconds);
    }
    const fn check_month_day_nano(v: MonthDayNano) {
        let MonthDayNano {
            months,
            days,
            nanoseconds,
        } = v;
        let _: (i32, i32, i64) = (months, days, nanoseconds);
    }
    const fn check_int256(v: Int256) {
        let Int256 { low, high } = v;
        let _: (u128, i128) = (low, high);
    }
    let _ = (check_day_time, check_month_day_nano, check_int256);
    check_pod::<i32>();
    check_pod::<i64>();
    check_pod::<u128>();
    check_pod::<i128>();
    assert!(size_of::<DayTime>() == size_of::<i32>() + size_of::<i32>());
    assert!(size_of::<MonthDayNano>() == size_of::<i32>() + size_of::<i32>() + size_of::<i64>());
    assert!(size_of::<Int256>() == size_of::<u128>() + size_of::<i128>());
};
