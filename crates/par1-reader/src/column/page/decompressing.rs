//! Incremental prefix decompression for a single compressed data page
//! ([`DecompressingPage`]).
//!
//! Holds an exclusively owned `StreamBuf` (backed by a recycled [`PagePool`]
//! allocation) and advances a codec [`StreamState`] only as far as the caller's
//! byte demand requires. Sparse `DirectPack` string scans read surviving values
//! from [`DecompressingPage::avail`] and drop the handle once the last selected
//! row in the page is read—skipping decompression of the remaining tail and
//! recycling the buffer immediately—or seal the completed prefix into a shared
//! [`PageBuffer`] via [`DecompressingPage::into_page_buffer`].

use std::sync::Arc;

use bytes::Bytes;
use par1_compress::{Decompressor, StreamBuf, StreamState};
use par1_format::errors::Result;

use super::pool::{PageBuffer, PagePool};
use super::{Body, Pages, SharedPageCache, general, reserve_page};

/// Incremental decompression handle for a single compressed page body backed
/// by an exclusively owned [`PagePool`] buffer until sealed or dropped.
///
/// Forms the middle stage of the `DataHeader -> DecompressingPage -> PageBuffer`
/// lifecycle: the backing `Vec<u8>` is never shared as immutable [`Bytes`]
/// while filling; callers read only the strictly initialized prefix via
/// [`Self::avail`] and may either drop the handle early (recycling the
/// allocation without decompressing the dead tail) or seal the written prefix
/// into a [`PageBuffer`] via [`Self::into_page_buffer`].
pub(in super::super) struct DecompressingPage {
    raw: Bytes,
    file_offset: u64,
    state: StreamState,
    buf: StreamBuf,
    decompressor: Option<Decompressor>,
    pool: Arc<PagePool>,
    shared_pages: Option<(Arc<SharedPageCache>, usize)>,
}

impl DecompressingPage {
    /// Strictly initialized prefix of the decompressed page body available so
    /// far (Data Page v2 levels followed by committed value bytes).
    ///
    /// Remains valid and in-bounds even after a decompression error.
    #[inline]
    pub(in super::super) fn avail(&self) -> &[u8] {
        self.buf.as_slice()
    }

    /// Length of [`Self::avail`].
    #[inline]
    pub(in super::super) fn avail_len(&self) -> usize {
        self.buf.avail_len()
    }

    /// Claimed uncompressed byte length of the full page body.
    #[inline]
    pub(in super::super) fn uncompressed_size(&self) -> usize {
        self.buf.total_len()
    }

    /// Whether the stream must be filled all the way to `uncompressed_size`
    /// before treating the page as verified (e.g. ZSTD content checksum).
    #[inline]
    pub(in super::super) fn must_finish(&self) -> bool {
        self.state.must_finish()
    }

    /// Whether the entire page body has been decompressed and verified.
    #[inline]
    pub(in super::super) fn is_done(&self) -> bool {
        self.state.is_done()
    }

    /// Preferred tile step in uncompressed bytes for cache-resident pipelining.
    #[inline]
    pub(in super::super) fn preferred_tile_bytes(&self) -> usize {
        self.state.preferred_tile_bytes()
    }

    #[cfg(test)]
    pub(super) fn is_failed(&self) -> bool {
        self.buf.is_failed()
    }

    /// Seals the initialized prefix `[0..avail_len()]` into a pooled
    /// immutable [`PageBuffer`], rejecting streams that failed decompression.
    pub(in super::super) fn into_page_buffer(mut self) -> Result<PageBuffer> {
        let done = self.is_done();
        let (vec, len) = self.buf.take_vec()?;
        let buffer = PageBuffer::from_pooled(vec, len, &self.pool);
        if done && let Some((cache, leaf)) = self.shared_pages.take() {
            cache.insert(leaf, self.file_offset, buffer.clone());
        }
        Ok(buffer)
    }
}

impl Drop for DecompressingPage {
    fn drop(&mut self) {
        if let Some(dec) = self.decompressor.take() {
            self.pool.release_decompressor(dec);
        }
        if self.is_done()
            && !self.buf.is_failed()
            && let Some((cache, leaf)) = self.shared_pages.take()
            && let Ok((vec, len)) = self.buf.take_vec()
        {
            cache.insert(
                leaf,
                self.file_offset,
                PageBuffer::from_pooled(vec, len, &self.pool),
            );
            return;
        }
        let vec = self.buf.take_recycle_vec();
        if vec.capacity() == 0 {
            return;
        }
        self.pool.release(vec);
    }
}

impl Pages {
    /// Whether `body` can be incrementally decompressed via
    /// [`Self::begin_decompress`] and [`Self::fill_decompressing_to`]
    /// (`SNAPPY`, `LZ4_RAW`, `ZSTD`).
    ///
    /// Returns `false` when the page is already cached in `shared_pages` so
    /// callers take the O(1) cached `PageBuffer` path instead of decompressing
    /// a second time.
    #[inline]
    pub(in super::super) fn supports_streaming(&self, body: &Body) -> bool {
        if let Some((cache, leaf)) = &self.shared_pages
            && cache.contains(*leaf, body.file_offset)
        {
            return false;
        }
        body.compressed && Decompressor::codec_supports_streaming(self.codec)
    }

    /// Begins incremental decompression for `body`, verifying page CRC-32 and
    /// codec length claims upfront without decompressing any value bytes.
    ///
    /// Returns `Ok(None)` when `body` is uncompressed or uses a single-shot
    /// codec.
    pub(in super::super) fn begin_decompress(
        &mut self,
        body: &Body,
    ) -> Result<Option<DecompressingPage>> {
        if !self.supports_streaming(body) {
            return Ok(None);
        }
        let (level_bytes, values, values_len) = self.validate_body_and_split_levels(body)?;

        let len = body.uncompressed_size;
        let codec = self.codec;
        let verify_checksums = self.verify_checksums;
        let pool = Arc::clone(self.ensure_pool());
        let mut decompressor = pool.checkout_decompressor(codec)?;
        let state = decompressor.begin_stream(values, values_len, verify_checksums)?;

        let vec = match pool.acquire(len) {
            Some(v) => v,
            None => {
                let mut v = Vec::new();
                reserve_page(&mut v, PagePool::alloc_capacity(len))?;
                v
            }
        };
        let buf = StreamBuf::try_from_vec_with_prefix(vec, level_bytes, values_len)?;

        self.pages_decompressed = self.pages_decompressed.saturating_add(1);
        Ok(Some(DecompressingPage {
            raw: body.bytes.clone(),
            file_offset: body.file_offset,
            state,
            buf,
            decompressor: Some(decompressor.into_inner()),
            pool,
            shared_pages: self.shared_pages.clone(),
        }))
    }

    /// Fills `page` until at least `target_total.min(page.uncompressed_size())`
    /// bytes of the page body (including any v2 level prefix) are decoded and
    /// initialized, returning the updated `page.avail_len()`.
    pub(in super::super) fn fill_decompressing_to(
        &self,
        page: &mut DecompressingPage,
        target_total: usize,
    ) -> Result<usize> {
        if page.buf.is_failed() {
            return Err(general(
                "cannot fill a decompressing page after a previous decompression error".to_string(),
            ));
        }
        let total = page.uncompressed_size();
        let target_total = target_total.min(total);
        if page.is_done() {
            return Ok(page.avail_len());
        }
        if page.avail_len() >= target_total && target_total < total {
            return Ok(page.avail_len());
        }

        let decompressor = page
            .decompressor
            .as_mut()
            .expect("DecompressingPage owns its checked-out decompressor");
        let levels_len = page.buf.prefix_len();
        let values_target = target_total.saturating_sub(levels_len);
        let raw_values = &page.raw[levels_len..];

        decompressor.fill_stream_to(&mut page.state, raw_values, &mut page.buf, values_target)?;
        Ok(page.avail_len())
    }

    /// Fills `page` to the end of the page body and verifies full-page
    /// decompression.
    pub(in super::super) fn finish_decompressing(
        &self,
        page: &mut DecompressingPage,
    ) -> Result<usize> {
        self.fill_decompressing_to(page, page.uncompressed_size())
    }
}
