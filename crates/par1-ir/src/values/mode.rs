//! Sealed payload validation mode markers for [`super::ByteValues`] and
//! [`super::ByteViews`].

use std::fmt;

mod sealed {
    pub trait Sealed {}
}

/// Marker type for raw, unvalidated byte payloads in [`super::ByteValues`] and
/// [`super::ByteViews`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Binary;

/// Marker type for UTF-8 validated payloads in [`super::ByteValues`] and
/// [`super::ByteViews`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Utf8;

/// Payload validation mode for [`super::ByteValues`] and [`super::ByteViews`],
/// sealed to [`Binary`] and [`Utf8`].
pub trait ByteMode: sealed::Sealed + Copy + fmt::Debug + Send + Sync + 'static {
    /// Whether this mode enforces valid UTF-8 payloads.
    const IS_UTF8: bool;
    /// Borrowed entry slice type (`[u8]` for [`Binary`], `str` for [`Utf8`]).
    type Slice: ?Sized;
}

impl sealed::Sealed for Binary {}

impl ByteMode for Binary {
    const IS_UTF8: bool = false;
    type Slice = [u8];
}

impl sealed::Sealed for Utf8 {}

impl ByteMode for Utf8 {
    const IS_UTF8: bool = true;
    type Slice = str;
}
