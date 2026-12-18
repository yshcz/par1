//! UTF-8 validation helpers, re-exported [`StagedUtf8`] staging buffer, and
//! `Utf8Policy::Replace` `U+FFFD` repair routines.

use par1_format::errors::{ParquetError, Result};
pub(crate) use par1_kernel::byte_sink::{StagedUtf8, invalid_utf8};
use par1_kernel::plain::decode_bytes::view_of;

use crate::value::reserve;

/// Error returned when replacing invalid UTF-8 with `U+FFFD` expands a value
/// past the array offset limit named by `of`.
#[cold]
pub(super) fn utf8_replace_overflow(bytes: usize, of: &str) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "replacing invalid UTF-8 makes a value of {bytes} bytes, past the {of}"
    ))
}

/// Feeds the valid slices of `value` with every maximal invalid UTF-8 subpart
/// substituted by `U+FFFD` in order to `put`, matching `String::from_utf8_lossy`.
fn replaced(value: &[u8], mut put: impl FnMut(&[u8])) {
    let mut repl = [0u8; 4];
    let repl = char::REPLACEMENT_CHARACTER
        .encode_utf8(&mut repl)
        .as_bytes();
    for chunk in value.utf8_chunks() {
        put(chunk.valid().as_bytes());
        if !chunk.invalid().is_empty() {
            put(repl);
        }
    }
}

/// Byte length of `value` after replacing invalid UTF-8 sequences with `U+FFFD`.
#[cold]
pub(super) fn replaced_len(value: &[u8]) -> usize {
    let mut len = 0;
    replaced(value, |piece| len += piece.len());
    len
}

/// Appends the `len` UTF-8-repaired bytes of `value` to `out`.
#[cold]
pub(super) fn write_replaced(value: &[u8], len: usize, out: &mut Vec<u8>) -> Result<()> {
    reserve(out, len)?;
    replaced(value, |piece| out.extend_from_slice(piece));
    Ok(())
}

/// Builds an inline 16-byte view word for `value`, whose repaired UTF-8 length
/// is at most 12 bytes.
#[cold]
pub(super) fn inline_replaced(value: &[u8]) -> u128 {
    let (mut buf, mut len) = ([0u8; 12], 0);
    replaced(value, |piece| {
        buf[len..len + piece.len()].copy_from_slice(piece);
        len += piece.len();
    });
    view_of(&buf[..len], 0, 0)
}
