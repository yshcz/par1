//! Object-store range fetching and I/O hint configuration for Parquet reads.

use std::io;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use datafusion_common::{DataFusionError, Result};
use object_store::{OBJECT_STORE_COALESCE_DEFAULT, ObjectMeta, ObjectStore};
use par1_arrow::reader::IoHints;
use par1_format::errors::ParquetError;
use par1_io::AsyncReadAt;
use par1_object_store::ObjectStoreReader;

use crate::error::par1_to_df_error;

/// Returns [`IoHints`] tuned for DataFusion `ObjectStore` scans.
///
/// Matches `object_store::OBJECT_STORE_COALESCE_DEFAULT` (1 MiB coalesce gap
/// without a percentage overread cap so small filter columns separated by
/// sub-MiB gaps merge into one request) and disables artificial 8 MiB request
/// splitting so contiguous row-group reads stay single-shot.
#[must_use]
pub(crate) fn object_store_io_hints() -> IoHints {
    IoHints::REMOTE
        .with_coalesce_gap(OBJECT_STORE_COALESCE_DEFAULT)
        .with_max_coalesce_overread_percent(None)
        .with_max_fetch(0)
}

pub(super) fn io_to_df_error(err: io::Error) -> DataFusionError {
    par1_to_df_error(ParquetError::io(err))
}

fn object_store_err_to_io(err: object_store::Error) -> io::Error {
    let kind = match &err {
        object_store::Error::NotFound { .. } => io::ErrorKind::NotFound,
        object_store::Error::AlreadyExists { .. } => io::ErrorKind::AlreadyExists,
        object_store::Error::PermissionDenied { .. }
        | object_store::Error::Unauthenticated { .. } => io::ErrorKind::PermissionDenied,
        object_store::Error::NotSupported { .. } => io::ErrorKind::Unsupported,
        _ => io::ErrorKind::Other,
    };

    io::Error::new(kind, err)
}

/// Fetches one or more exact byte ranges from `store`, batching multi-range
/// requests through [`ObjectStore::get_ranges`] and validating exact lengths.
pub(crate) async fn read_object_ranges_io(
    store: &Arc<dyn ObjectStore>,
    object_meta: &ObjectMeta,
    ranges: &[Range<u64>],
) -> io::Result<Vec<Bytes>> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }

    if ranges.len() == 1 {
        let reader = ObjectStoreReader::from_meta(Arc::clone(store), object_meta);
        return reader.read_at(ranges[0].clone()).await.map(|buf| vec![buf]);
    }

    let file_size = object_meta.size;
    let mut non_empty_indices = Vec::with_capacity(ranges.len());
    let mut non_empty_ranges = Vec::with_capacity(ranges.len());
    for (idx, range) in ranges.iter().enumerate() {
        if range.start > range.end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("reversed range {}..{}", range.start, range.end),
            ));
        }

        if range.end > file_size {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "range {}..{} ends past the end of the {file_size}-byte object",
                    range.start, range.end
                ),
            ));
        }

        if range.start < range.end {
            non_empty_indices.push(idx);
            non_empty_ranges.push(range.clone());
        }
    }

    if non_empty_ranges.is_empty() {
        return Ok(vec![Bytes::new(); ranges.len()]);
    }

    let buffers = store
        .get_ranges(&object_meta.location, &non_empty_ranges)
        .await
        .map_err(object_store_err_to_io)?;

    if buffers.len() != non_empty_ranges.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "object store returned {} buffers for {} requested ranges",
                buffers.len(),
                non_empty_ranges.len()
            ),
        ));
    }

    let mut out = vec![Bytes::new(); ranges.len()];
    for ((idx, range), buf) in non_empty_indices
        .into_iter()
        .zip(&non_empty_ranges)
        .zip(buffers)
    {
        let expected = range.end - range.start;
        if buf.len() as u64 != expected {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!(
                    "object store returned {} bytes for a {expected}-byte request",
                    buf.len()
                ),
            ));
        }

        out[idx] = buf;
    }
    Ok(out)
}

/// Fetches one or more exact byte ranges from `store`, translating I/O and
/// object-store failures into [`DataFusionError`].
pub(crate) async fn read_object_ranges(
    store: &Arc<dyn ObjectStore>,
    object_meta: &ObjectMeta,
    ranges: &[Range<u64>],
) -> Result<Vec<Bytes>> {
    read_object_ranges_io(store, object_meta, ranges)
        .await
        .map_err(io_to_df_error)
}
