//! Shared error type ([`ParquetError`]), error categories
//! ([`ParquetErrorKind`]), and [`Result`] alias used across `par1`.
//!
//! [`ParquetError`] boxes [`ParquetErrorKind`] behind a single pointer so
//! `Result<T>` stays pointer-sized on the happy path. Match on
//! [`ParquetError::kind`] to distinguish truncated prefix reads
//! ([`ParquetErrorKind::EOF`]), malformed data ([`ParquetErrorKind::General`]),
//! unimplemented format features ([`ParquetErrorKind::NYI`]), invalid caller
//! arguments ([`ParquetErrorKind::InvalidInput`]), CRC mismatches
//! ([`ParquetErrorKind::ChecksumMismatch`]), I/O errors
//! ([`ParquetErrorKind::Io`]), and wrapped external errors
//! ([`ParquetErrorKind::External`]).
//!
//! Conversions between `ParquetError` and [`std::io::Error`] preserve the
//! underlying `std::io::Error` when the kind is [`ParquetErrorKind::Io`].

use std::borrow::Cow;
use std::error::Error;
use std::fmt;

/// The category and payload of a [`ParquetError`].
#[derive(Debug)]
#[non_exhaustive]
pub enum ParquetErrorKind {
    /// An invalid argument, input or file.
    General(Cow<'static, str>),
    /// A part of the format, or a setting, that is not implemented yet.
    NYI(Cow<'static, str>),
    /// The input ended before the value did.
    EOF(Cow<'static, str>),
    /// An invalid input value, buffer or schema supplied by the caller.
    InvalidInput(Cow<'static, str>),
    /// An I/O error of a source or a sink, kept as it was so that the caller
    /// can inspect its [`kind`](std::io::Error::kind) or the error it wraps.
    Io(std::io::Error),
    /// The CRC-32 of a page does not match the checksum in its header.
    ChecksumMismatch {
        /// The file offset of the page header.
        offset: u64,
        /// The checksum stored in the page header.
        expected: u32,
        /// The checksum computed over the page.
        actual: u32,
    },
    /// An error of another library, or of a caller-supplied hook.
    External(Box<dyn Error + Send + Sync>),
}

/// An error of reading or writing Parquet.
///
/// The payload is heap-allocated behind a single pointer so that `Result<T>`
/// stays compact (`size_of::<Result<()>>() == size_of::<usize>()`) and error
/// returns stay in registers.
pub struct ParquetError(Box<ParquetErrorKind>);

const _: () = {
    assert!(size_of::<ParquetError>() == size_of::<usize>());
    assert!(size_of::<Result<()>>() == size_of::<usize>());
};

/// A result with a [`ParquetError`].
pub type Result<T, E = ParquetError> = std::result::Result<T, E>;

impl ParquetError {
    /// Boxes `kind` into a [`ParquetError`].
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn from_kind(kind: ParquetErrorKind) -> Self {
        Self(Box::new(kind))
    }

    /// Returns a reference to the underlying [`ParquetErrorKind`].
    #[inline]
    #[must_use]
    pub fn kind(&self) -> &ParquetErrorKind {
        &self.0
    }

    /// Consumes the error and returns its [`ParquetErrorKind`].
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn into_kind(self) -> ParquetErrorKind {
        *self.0
    }

    #[cold]
    #[inline(never)]
    fn general_cow(message: Cow<'static, str>) -> Self {
        Self::from_kind(ParquetErrorKind::General(message))
    }

    #[cold]
    #[inline(never)]
    fn nyi_cow(message: Cow<'static, str>) -> Self {
        Self::from_kind(ParquetErrorKind::NYI(message))
    }

    #[cold]
    #[inline(never)]
    fn eof_cow(message: Cow<'static, str>) -> Self {
        Self::from_kind(ParquetErrorKind::EOF(message))
    }

    #[cold]
    #[inline(never)]
    fn invalid_input_cow(message: Cow<'static, str>) -> Self {
        Self::from_kind(ParquetErrorKind::InvalidInput(message))
    }

    /// Constructs a [`ParquetErrorKind::General`] error.
    #[inline]
    #[must_use]
    pub fn general(message: impl Into<Cow<'static, str>>) -> Self {
        Self::general_cow(message.into())
    }

    /// Constructs a [`ParquetErrorKind::General`] error from formatted arguments.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn general_fmt(args: fmt::Arguments<'_>) -> Self {
        Self::from_kind(ParquetErrorKind::General(Cow::Owned(fmt::format(args))))
    }

    /// Constructs a [`ParquetErrorKind::NYI`] error.
    #[inline]
    #[must_use]
    pub fn nyi(message: impl Into<Cow<'static, str>>) -> Self {
        Self::nyi_cow(message.into())
    }

    /// Constructs a [`ParquetErrorKind::NYI`] error from formatted arguments.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn nyi_fmt(args: fmt::Arguments<'_>) -> Self {
        Self::from_kind(ParquetErrorKind::NYI(Cow::Owned(fmt::format(args))))
    }

    /// Constructs a [`ParquetErrorKind::EOF`] error.
    #[inline]
    #[must_use]
    pub fn eof(message: impl Into<Cow<'static, str>>) -> Self {
        Self::eof_cow(message.into())
    }

    /// Constructs a [`ParquetErrorKind::EOF`] error from formatted arguments.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn eof_fmt(args: fmt::Arguments<'_>) -> Self {
        Self::from_kind(ParquetErrorKind::EOF(Cow::Owned(fmt::format(args))))
    }

    /// Constructs a [`ParquetErrorKind::InvalidInput`] error.
    #[inline]
    #[must_use]
    pub fn invalid_input(message: impl Into<Cow<'static, str>>) -> Self {
        Self::invalid_input_cow(message.into())
    }

    /// Constructs a [`ParquetErrorKind::InvalidInput`] error from formatted arguments.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn invalid_input_fmt(args: fmt::Arguments<'_>) -> Self {
        Self::from_kind(ParquetErrorKind::InvalidInput(Cow::Owned(fmt::format(
            args,
        ))))
    }

    /// Constructs a [`ParquetErrorKind::Io`] error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn io(error: std::io::Error) -> Self {
        Self::from_kind(ParquetErrorKind::Io(error))
    }

    /// Constructs a [`ParquetErrorKind::ChecksumMismatch`] error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn checksum_mismatch(offset: u64, expected: u32, actual: u32) -> Self {
        Self::from_kind(ParquetErrorKind::ChecksumMismatch {
            offset,
            expected,
            actual,
        })
    }

    /// Constructs a [`ParquetErrorKind::External`] error.
    #[cold]
    #[inline(never)]
    #[must_use]
    pub fn external(error: Box<dyn Error + Send + Sync>) -> Self {
        Self::from_kind(ParquetErrorKind::External(error))
    }
}

impl fmt::Debug for ParquetError {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.0, f)
    }
}

impl fmt::Display for ParquetError {
    #[inline(never)]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind() {
            ParquetErrorKind::General(message) => write!(f, "Parquet error: {message}"),
            ParquetErrorKind::NYI(message) => write!(f, "NYI: {message}"),
            ParquetErrorKind::EOF(message) => write!(f, "EOF: {message}"),
            ParquetErrorKind::InvalidInput(message) => write!(f, "Invalid input: {message}"),
            ParquetErrorKind::Io(e) => write!(f, "IO error: {e}"),
            ParquetErrorKind::ChecksumMismatch {
                offset,
                expected,
                actual,
            } => write!(
                f,
                "Page checksum mismatch at offset {offset}: expected {expected:#010x}, computed {actual:#010x}"
            ),
            ParquetErrorKind::External(e) => write!(f, "External: {e}"),
        }
    }
}

impl Error for ParquetError {
    #[inline(never)]
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self.kind() {
            ParquetErrorKind::Io(e) => Some(e),
            ParquetErrorKind::External(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ParquetError {
    #[cold]
    #[inline(never)]
    fn from(e: std::io::Error) -> Self {
        Self::io(e)
    }
}

/// [`ParquetErrorKind::Io`] gives back the I/O error it holds; every other
/// variant becomes an error of kind [`Other`](std::io::ErrorKind::Other)
/// that wraps it.
impl From<ParquetError> for std::io::Error {
    #[cold]
    #[inline(never)]
    fn from(e: ParquetError) -> Self {
        if matches!(e.kind(), ParquetErrorKind::Io(_)) {
            match e.into_kind() {
                ParquetErrorKind::Io(io) => io,
                _ => unreachable!("checked Io variant"),
            }
        } else {
            Self::other(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn io_errors_keep_their_kind_and_source() {
        let e = ParquetError::from(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "short",
        ));
        assert!(
            matches!(e.kind(), ParquetErrorKind::Io(io) if io.kind() == std::io::ErrorKind::UnexpectedEof)
        );
        assert_eq!(e.to_string(), "IO error: short");
        let source = e.source().unwrap();
        assert!(source.downcast_ref::<std::io::Error>().is_some());
        let back = std::io::Error::from(e);
        assert_eq!(back.kind(), std::io::ErrorKind::UnexpectedEof);
        assert!(
            back.get_ref()
                .is_some_and(|inner| inner.to_string() == "short")
        );

        let other = std::io::Error::from(ParquetError::general("g"));
        assert_eq!(other.kind(), std::io::ErrorKind::Other);
        assert_eq!(other.to_string(), "Parquet error: g");
    }

    #[test]
    fn checksum_mismatch_names_the_page() {
        let e = ParquetError::checksum_mismatch(4, 0xdead_beef, 1);
        assert_eq!(
            e.to_string(),
            "Page checksum mismatch at offset 4: expected 0xdeadbeef, computed 0x00000001"
        );
        assert!(e.source().is_none());
    }
}
