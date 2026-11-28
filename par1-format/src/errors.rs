//! The error type of par1.

use std::error::Error;
use std::fmt;

/// An error of reading or writing Parquet.
#[derive(Debug)]
#[non_exhaustive]
pub enum ParquetError {
    /// An invalid argument, input or file.
    General(String),
    /// A part of the format, or a setting, that is not implemented yet.
    NYI(String),
    /// The input ended before the value did.
    EOF(String),
    /// An invalid input value, buffer or schema supplied by the caller.
    InvalidInput(String),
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

/// A result with a [`ParquetError`].
pub type Result<T, E = ParquetError> = std::result::Result<T, E>;

impl fmt::Display for ParquetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::General(message) => write!(f, "Parquet error: {message}"),
            Self::NYI(message) => write!(f, "NYI: {message}"),
            Self::EOF(message) => write!(f, "EOF: {message}"),
            Self::InvalidInput(message) => write!(f, "Invalid input: {message}"),
            Self::Io(e) => write!(f, "IO error: {e}"),
            Self::ChecksumMismatch {
                offset,
                expected,
                actual,
            } => write!(
                f,
                "Page checksum mismatch at offset {offset}: expected {expected:#010x}, computed {actual:#010x}"
            ),
            Self::External(e) => write!(f, "External: {e}"),
        }
    }
}

impl Error for ParquetError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::External(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ParquetError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// [`ParquetError::Io`] gives back the I/O error it holds; every other
/// variant becomes an error of kind [`Other`](std::io::ErrorKind::Other)
/// that wraps it.
impl From<ParquetError> for std::io::Error {
    fn from(e: ParquetError) -> Self {
        match e {
            ParquetError::Io(e) => e,
            e => Self::other(e),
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
            matches!(&e, ParquetError::Io(io) if io.kind() == std::io::ErrorKind::UnexpectedEof)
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

        let other = std::io::Error::from(ParquetError::General("g".to_string()));
        assert_eq!(other.kind(), std::io::ErrorKind::Other);
        assert_eq!(other.to_string(), "Parquet error: g");
    }

    #[test]
    fn checksum_mismatch_names_the_page() {
        let e = ParquetError::ChecksumMismatch {
            offset: 4,
            expected: 0xdead_beef,
            actual: 1,
        };
        assert_eq!(
            e.to_string(),
            "Page checksum mismatch at offset 4: expected 0xdeadbeef, computed 0x00000001"
        );
        assert!(e.source().is_none());
    }
}
