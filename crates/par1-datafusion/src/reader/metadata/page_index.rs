//! Tail-slice caching and page-index loading for Parquet metadata.

use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use datafusion_common::Result;
use object_store::{ObjectMeta, ObjectStore};
use par1_arrow::reader::{
    IndexErrorPolicy, IoBudget, IoFetch, IoRequest, IoScheduler, PageIndexKind, PageIndexLoader,
    PageIndexProvider, ParquetFile,
};
use par1_format::metadata::{column_index_range, offset_index_range};

use crate::error::par1_to_df_error;
use crate::options::object_store_io_hints;

use super::io::read_object_ranges;

/// Computes the tightest valid file byte span `[min_start..max_end]` covering
/// every column index and offset index declared in `metadata`'s footer, or
/// `None` if no valid page index ranges are declared.
pub(super) fn page_index_span(metadata: &ParquetFile) -> Option<Range<u64>> {
    let file_size = metadata.file_size();
    let mut min_start = u64::MAX;
    let mut max_end = 0u64;
    for rg in metadata.row_groups() {
        for col in rg.chunks() {
            let Ok(col) = col else {
                continue;
            };
            for range in [
                column_index_range(col.as_borrowed()),
                offset_index_range(col.as_borrowed()),
            ]
            .into_iter()
            .flatten()
            .flatten()
            {
                if range.start < range.end && range.end <= file_size {
                    min_start = min_start.min(range.start);
                    max_end = max_end.max(range.end);
                }
            }
        }
    }
    (min_start < max_end).then_some(min_start..max_end)
}

/// Bytes from one contiguous file range. Index requests use absolute offsets.
#[derive(Debug, Clone)]
pub(super) struct FileSlice {
    start: u64,
    bytes: Bytes,
}

impl FileSlice {
    #[must_use]
    pub(super) fn new(start: u64, bytes: Bytes) -> Self {
        Self { start, bytes }
    }

    #[must_use]
    pub(super) fn start(&self) -> u64 {
        self.start
    }

    #[must_use]
    pub(super) fn bytes(&self) -> &Bytes {
        &self.bytes
    }

    pub(super) fn get(&self, range: &Range<u64>) -> Option<Bytes> {
        let start = usize::try_from(range.start.checked_sub(self.start())?).ok()?;
        let end = usize::try_from(range.end.checked_sub(self.start())?).ok()?;
        (start <= end && end <= self.bytes.len()).then(|| self.bytes.slice(start..end))
    }

    /// Retain just the index bytes in the cache so the full tail can be freed.
    pub(super) fn copy_range(&self, range: &Range<u64>) -> Option<Self> {
        let bytes = self.get(range)?;
        Some(Self::new(range.start, Bytes::copy_from_slice(&bytes)))
    }
}

/// Resolve page index requests from the footer read first. A synchronous
/// cache lookup needs complete coverage. An async scan can fetch the gaps.
pub(super) struct PageIndexRead {
    loader: PageIndexLoader,
    pending: Vec<IoRequest>,
}

impl PageIndexRead {
    fn start(metadata: &ParquetFile, tail: Option<&FileSlice>) -> Result<Option<Self>> {
        let num_row_groups = metadata.num_row_groups();
        let num_columns = metadata.num_columns();
        let mut targets =
            Vec::with_capacity(num_row_groups.saturating_mul(num_columns).saturating_mul(2));
        for rg in 0..num_row_groups {
            for col in 0..num_columns {
                targets.push((rg, col, PageIndexKind::Column));
                targets.push((rg, col, PageIndexKind::Offset));
            }
        }

        if targets.is_empty() {
            return Ok(None);
        }

        let mut loader = metadata
            .page_index_loader(&targets, IndexErrorPolicy::SkipInvalid)
            .map_err(par1_to_df_error)?;
        let mut pending = Vec::new();
        loader.drain_requests(&mut pending);
        if pending.is_empty() {
            return Ok(None);
        }

        if let Some(tail) = tail {
            let mut missing = Vec::new();
            for req in pending {
                if let Some(bytes) = tail.get(&req.range) {
                    loader.complete(req.id, bytes).map_err(par1_to_df_error)?;
                } else {
                    missing.push(req);
                }
            }

            pending = missing;
        }

        Ok(Some(Self { loader, pending }))
    }

    pub(super) fn from_tail(
        metadata: &ParquetFile,
        tail: &FileSlice,
    ) -> Result<Option<Arc<dyn PageIndexProvider>>> {
        let Some(read) = Self::start(metadata, Some(tail))? else {
            return Ok(None);
        };
        if !read.pending.is_empty() {
            return Ok(None);
        }
        read.finish()
    }

    pub(super) async fn load(
        metadata: &ParquetFile,
        tail: Option<&FileSlice>,
        store: &Arc<dyn ObjectStore>,
        object_meta: &ObjectMeta,
    ) -> Result<Option<Arc<dyn PageIndexProvider>>> {
        let Some(mut read) = Self::start(metadata, tail)? else {
            return Ok(None);
        };

        if !read.pending.is_empty() {
            read.fetch_remaining(store, object_meta).await?;
        }

        read.finish()
    }

    async fn fetch_remaining(
        &mut self,
        store: &Arc<dyn ObjectStore>,
        object_meta: &ObjectMeta,
    ) -> Result<()> {
        let mut scheduler = IoScheduler::new(object_store_io_hints(), IoBudget::default());
        scheduler
            .enqueue(std::mem::take(&mut self.pending))
            .map_err(par1_to_df_error)?;

        let mut fetches: Vec<IoFetch> = Vec::new();
        let mut completed = Vec::new();
        loop {
            fetches.clear();

            scheduler.next_fetches(0, &mut fetches);
            if fetches.is_empty() {
                break;
            }

            let ranges: Vec<Range<u64>> = fetches.iter().map(|f| f.range.clone()).collect();
            let buffers = read_object_ranges(store, object_meta, &ranges).await?;

            for (fetch, data) in fetches.iter().zip(buffers) {
                completed.clear();

                scheduler
                    .complete(fetch.id, data, &mut completed)
                    .map_err(par1_to_df_error)?;

                for (req_id, slice) in &completed {
                    self.loader
                        .complete(*req_id, slice.clone())
                        .map_err(par1_to_df_error)?;
                }
            }
        }

        Ok(())
    }

    fn finish(mut self) -> Result<Option<Arc<dyn PageIndexProvider>>> {
        let Some(index) = self.loader.poll_indexes().map_err(par1_to_df_error)? else {
            return Ok(None);
        };
        if !index.has_column_indexes() && !index.has_offset_indexes() {
            return Ok(None);
        }

        Ok(Some(Arc::new(index)))
    }
}
