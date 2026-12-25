use napi::Status;
use par1_bridge::{BridgeError, ErrorCode};

/// Formats a [`BridgeError`] into a [`napi::Error`] tagged with its stable
/// kebab-case [`ErrorCode`] so the TypeScript layer reconstructs a typed
/// `ParquetError` identically across sync calls and `AsyncTask` rejections.
pub(crate) fn to_napi_error(err: impl Into<BridgeError>) -> napi::Error {
    let (code, message) = err.into().into_parts();
    tagged_error(code.as_str(), &message)
}

pub(crate) fn invalid_input(message: impl AsRef<str>) -> napi::Error {
    tagged_error(ErrorCode::InvalidInput.as_str(), message.as_ref())
}

#[cfg(feature = "reader")]
pub(crate) fn general_error(message: impl AsRef<str>) -> napi::Error {
    tagged_error(ErrorCode::General.as_str(), message.as_ref())
}

/// Ensures an untagged N-API conversion error surfaced while parsing JS
/// options, schemas, or filters carries the `invalid-input` error tag.
pub(crate) fn as_invalid_input(err: napi::Error) -> napi::Error {
    if err.reason.starts_with("[par1:") {
        err
    } else {
        invalid_input(err.reason)
    }
}

fn tagged_error(code: &str, message: &str) -> napi::Error {
    napi::Error::new(Status::GenericFailure, format!("[par1:{code}] {message}"))
}
