//! Conversion from [`object_store::Error`] to [`std::io::Error`].

use std::io::{self, ErrorKind};

use object_store::Error;

/// Wraps `err` in an [`io::Error`] with a matching [`ErrorKind`] while
/// preserving the original [`object_store::Error`] as the inner payload so
/// callers can recover it via [`io::Error::get_ref`].
pub(crate) fn to_io_error(err: Error) -> io::Error {
    let kind = match &err {
        Error::NotFound { .. } => ErrorKind::NotFound,
        Error::AlreadyExists { .. } => ErrorKind::AlreadyExists,
        Error::PermissionDenied { .. } | Error::Unauthenticated { .. } => {
            ErrorKind::PermissionDenied
        }
        Error::InvalidPath { .. } | Error::UnknownConfigurationKey { .. } => {
            ErrorKind::InvalidInput
        }
        Error::NotSupported { .. } | Error::NotImplemented { .. } => ErrorKind::Unsupported,
        _ => ErrorKind::Other,
    };
    io::Error::new(kind, err)
}
