//! Low-level compatibility helpers supporting the `par1-compat` adapter.
//!
//! Normal callers should configure files through [`WriteOptions`] and drive
//! writes through [`ParquetWriter`]. These helpers expose legacy `FileMetaData`
//! version overrides, legacy `PARQUET_2_0` fallback encoding defaults, opaque
//! inter-row-group writes, direct sink access, and non-consuming finalization
//! semantics needed to match the `arrow-rs` `parquet` writer contract.

use std::io::Write;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::ParquetMetaData;

use crate::{ParquetWriter, WriteOptions};

/// Legacy format version and default-encoding compatibility flags stored on
/// [`WriteOptions`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompatOptions {
    /// Thrift `FileMetaData.version` written in the footer (defaults to `1`).
    pub file_version: i32,
    /// Whether columns without an explicit encoding override use `parquet`'s
    /// legacy `PARQUET_2_0` fallback defaults (`RLE` / `DELTA_BINARY_PACKED` /
    /// `DELTA_BYTE_ARRAY`).
    pub legacy_v2_default_encodings: bool,
}

impl Default for CompatOptions {
    fn default() -> Self {
        Self {
            file_version: 1,
            legacy_v2_default_encodings: false,
        }
    }
}

/// Returns the compatibility flags currently stored on `options`.
#[inline]
#[must_use]
pub fn options(options: &WriteOptions) -> CompatOptions {
    CompatOptions {
        file_version: options.file_version(),
        legacy_v2_default_encodings: options.legacy_v2_default_encodings(),
    }
}

/// Replaces the compatibility flags on `options`.
#[inline]
pub fn set_options(options: &mut WriteOptions, compat: CompatOptions) {
    options.set_compat(compat.file_version, compat.legacy_v2_default_encodings);
}

/// Returns `options` updated with `compat`.
#[inline]
pub fn with_options(mut options: WriteOptions, compat: CompatOptions) -> WriteOptions {
    set_options(&mut options, compat);
    options
}

/// Appends opaque bytes between row groups that Parquet readers skip.
pub fn write_raw<W: Write>(writer: &mut ParquetWriter<W>, buf: &[u8]) -> Result<()> {
    writer.write_raw(buf)
}

/// Mutably borrows the writer's underlying sink.
pub fn inner_mut<W: Write>(writer: &mut ParquetWriter<W>) -> &mut W {
    writer.inner_mut_compat()
}

/// Finalizes `writer`, returning `(metadata, sink, bytes_written)` on success
/// or `(err, writer)` on failure so adapters can keep inspectable state after a
/// failed finish attempt.
#[expect(
    clippy::result_large_err,
    reason = "compat helper returns ParquetWriter by value when finish fails"
)]
pub fn finish_into_inner_or_self<W: Write>(
    writer: ParquetWriter<W>,
) -> std::result::Result<(ParquetMetaData, W, u64), (ParquetError, ParquetWriter<W>)> {
    writer.finish_into_inner_or_self()
}
