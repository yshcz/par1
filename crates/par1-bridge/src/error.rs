//! Stable error codes for callers in the host language.
//!
//! At the point where a Rust call returns to the host, the binding converts
//! a Parquet, columnar data, or I/O error into a [`BridgeError`]. A host
//! exception can carry both the [code](ErrorCode::as_str) for programmatic
//! handling and the [message](BridgeError::message) for diagnostics.
//!
//! For example, an unknown compression name is an invalid argument. A caller
//! can recognize that case even if the diagnostic wording changes.
//!
//! ```
//! use par1_bridge::{BridgeError, options::parse_compression};
//!
//! let error = BridgeError::from(parse_compression("unknown", None).unwrap_err());
//! assert_eq!(error.code().as_str(), "invalid-input");
//! ```

use std::error::Error;
use std::fmt;
use std::io;

use par1_format::errors::{ParquetError, ParquetErrorKind};
use par1_ir::{IrError, IrErrorKind};

/// A stable category that host applications can use to handle a failure.
///
/// [`Self::as_str`] gives the same spelling across bindings. For example,
/// `"unsupported-codec"` lets an application report that a file needs a
/// codec unavailable in the current build. New categories may appear in
/// later versions, so callers need a fallback for unfamiliar codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorCode {
    /// Invalid caller-supplied argument, option, schema, filter, or buffer.
    InvalidInput,
    /// Underlying storage or stream I/O failure.
    Io,
    /// Unexpected end of file or truncated input buffer.
    Eof,
    /// Requested or encountered compression codec is unsupported or disabled.
    UnsupportedCodec,
    /// Page CRC-32 checksum did not match the checksum in the page header.
    ChecksumMismatch,
    /// Valid Parquet feature or setting that is not implemented yet.
    NotImplemented,
    /// Memory reservation failed.
    Allocation,
    /// Corrupt file data, protocol violation, or unclassified error.
    General,
}

impl ErrorCode {
    /// Returns the canonical kebab-case code string used by host bindings.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidInput => "invalid-input",
            Self::Io => "io",
            Self::Eof => "eof",
            Self::UnsupportedCodec => "unsupported-codec",
            Self::ChecksumMismatch => "checksum-mismatch",
            Self::NotImplemented => "not-implemented",
            Self::Allocation => "allocation",
            Self::General => "general",
        }
    }

    /// Classifies a [`ParquetError`] into an [`ErrorCode`].
    #[must_use]
    pub fn from_parquet_error(err: &ParquetError) -> Self {
        match err.kind() {
            ParquetErrorKind::InvalidInput(_) => Self::InvalidInput,
            ParquetErrorKind::Io(io_err) => Self::from_io_error(io_err),
            ParquetErrorKind::EOF(_) => Self::Eof,
            ParquetErrorKind::ChecksumMismatch { .. } => Self::ChecksumMismatch,
            ParquetErrorKind::NYI(msg) => {
                if is_codec_message(msg) {
                    Self::UnsupportedCodec
                } else {
                    Self::NotImplemented
                }
            }
            ParquetErrorKind::General(msg) => {
                if is_codec_message(msg) {
                    Self::UnsupportedCodec
                } else if is_allocation_message(msg) {
                    Self::Allocation
                } else {
                    Self::General
                }
            }
            ParquetErrorKind::External(_) => Self::General,
            _ => Self::General,
        }
    }

    /// Classifies an [`IrError`] into an [`ErrorCode`].
    #[must_use]
    pub fn from_ir_error(err: &IrError) -> Self {
        match err.kind() {
            IrErrorKind::Allocation { .. } => Self::Allocation,
            _ => Self::InvalidInput,
        }
    }

    /// Classifies a [`std::io::Error`] into an [`ErrorCode`].
    #[must_use]
    pub fn from_io_error(err: &io::Error) -> Self {
        match err.kind() {
            io::ErrorKind::OutOfMemory => Self::Allocation,
            io::ErrorKind::UnexpectedEof => Self::Eof,
            _ => Self::Io,
        }
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// An error that a binding can turn into a host exception.
///
/// Converting a [`ParquetError`], [`IrError`], or [`std::io::Error`] retains
/// its message and assigns an [`ErrorCode`]. A binding that needs to pass
/// ownership of the message to the host can take both fields with
/// [`Self::into_parts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeError {
    code: ErrorCode,
    message: String,
}

impl BridgeError {
    /// Creates a [`BridgeError`] with an explicit [`ErrorCode`] and message.
    #[must_use]
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }

    /// Returns the classified [`ErrorCode`].
    #[inline]
    #[must_use]
    pub const fn code(&self) -> ErrorCode {
        self.code
    }

    /// Returns the human-readable error message.
    #[inline]
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Consumes this error and returns `(code, message)` without cloning.
    #[inline]
    #[must_use]
    pub fn into_parts(self) -> (ErrorCode, String) {
        (self.code, self.message)
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl Error for BridgeError {}

impl From<ParquetError> for BridgeError {
    fn from(err: ParquetError) -> Self {
        let code = ErrorCode::from_parquet_error(&err);
        Self {
            code,
            message: err.to_string(),
        }
    }
}

impl From<IrError> for BridgeError {
    fn from(err: IrError) -> Self {
        let code = ErrorCode::from_ir_error(&err);
        Self {
            code,
            message: err.to_string(),
        }
    }
}

impl From<io::Error> for BridgeError {
    fn from(err: io::Error) -> Self {
        let code = ErrorCode::from_io_error(&err);
        Self {
            code,
            message: err.to_string(),
        }
    }
}

fn is_codec_message(msg: &str) -> bool {
    msg.starts_with("Disabled feature at compile time:")
        || msg.starts_with("The codec type ")
        || msg.starts_with("unsupported compression ")
}

fn is_allocation_message(msg: &str) -> bool {
    msg.as_bytes()
        .get(..16)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"cannot allocate "))
        || msg.contains("allocation failed")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_parquet_error_kinds_to_stable_codes() {
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::invalid_input("bad arg")),
            ErrorCode::InvalidInput
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::eof("truncated")),
            ErrorCode::Eof
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::from(io::Error::new(
                io::ErrorKind::NotFound,
                "missing",
            ))),
            ErrorCode::Io
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::from(io::Error::new(
                io::ErrorKind::OutOfMemory,
                "oom",
            ))),
            ErrorCode::Allocation
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::from(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short read",
            ))),
            ErrorCode::Eof
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::from_kind(
                ParquetErrorKind::ChecksumMismatch {
                    offset: 12,
                    expected: 1,
                    actual: 2,
                },
            )),
            ErrorCode::ChecksumMismatch
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::nyi("Variant")),
            ErrorCode::NotImplemented
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::nyi(
                "The codec type LZO is not supported yet"
            )),
            ErrorCode::UnsupportedCodec
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::general(
                "Disabled feature at compile time: zstd"
            )),
            ErrorCode::UnsupportedCodec
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::general(
                "Cannot allocate zstd decompression context"
            )),
            ErrorCode::Allocation
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::general("cannot allocate 16 + 32 bytes")),
            ErrorCode::Allocation
        );
        assert_eq!(
            ErrorCode::from_parquet_error(&ParquetError::general("corrupt thrift")),
            ErrorCode::General
        );
    }

    #[test]
    fn maps_ir_and_io_errors_into_bridge_error() {
        let ir_err = IrError::invalid("bad offsets");
        let bridge_err = BridgeError::from(ir_err);
        assert_eq!(bridge_err.code(), ErrorCode::InvalidInput);
        assert_eq!(bridge_err.code().as_str(), "invalid-input");
        assert!(bridge_err.to_string().starts_with("[invalid-input] "));
        let (code, msg) = bridge_err.into_parts();
        assert_eq!(code, ErrorCode::InvalidInput);
        assert!(!msg.is_empty());

        let mut buf: Vec<u8> = Vec::new();
        let reserve_err = buf.try_reserve(usize::MAX).unwrap_err();
        let ir_alloc = IrError::allocation(usize::MAX, reserve_err);
        assert_eq!(ErrorCode::from_ir_error(&ir_alloc), ErrorCode::Allocation);
        let pq_alloc = ParquetError::from(ir_alloc);
        assert_eq!(
            ErrorCode::from_parquet_error(&pq_alloc),
            ErrorCode::Allocation
        );

        let io_oom = BridgeError::from(io::Error::new(io::ErrorKind::OutOfMemory, "oom"));
        assert_eq!(io_oom.code(), ErrorCode::Allocation);
    }
}
