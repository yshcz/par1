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
    /// An error of another library, such as the I/O error of a sink.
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
            Self::External(e) => write!(f, "External: {e}"),
        }
    }
}

impl Error for ParquetError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::External(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ParquetError {
    fn from(e: std::io::Error) -> Self {
        Self::External(Box::new(e))
    }
}

impl From<ParquetError> for std::io::Error {
    fn from(e: ParquetError) -> Self {
        Self::other(e)
    }
}
