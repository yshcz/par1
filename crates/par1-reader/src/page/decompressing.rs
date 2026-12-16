//! Incremental prefix decompression for a single compressed data page
//! ([`DecompressingPage`]).
//!
//! Wraps [`par1_compress::DecompressStream`] over an owned
//! [`PooledDecompressor`] and pooled [`SegmentBuf`], advancing decompression
//! only as far as the caller's byte demand requires. Sparse `DirectPack`
//! string scans read surviving values from [`DecompressingPage::avail`] and
//! drop the handle once the last selected row in the page is read—skipping
//! decompression of the remaining tail and recycling the buffer immediately—or
//! seal the completed prefix into a shared [`PageBuffer`] via
//! [`DecompressingPage::into_page_buffer`].

use std::sync::Arc;

use bytes::Bytes;
use par1_compress::{DecompressStream, Decompressor, SegmentBuf};
use par1_format::errors::Result;

use super::pool::{PageBuffer, PagePool, PooledDecompressor};
use super::{Body, Pages, SharedPageCache, general, reserve_page};

/// Incremental decompression handle for a single compressed page body backed
/// by an exclusively owned [`PagePool`] buffer until converted into a
/// [`PageBuffer`] or dropped.
///
/// Forms the middle stage of the `DataHeader -> DecompressingPage -> PageBuffer`
/// lifecycle: the backing `Vec<u8>` is never shared as immutable [`Bytes`]
/// while filling; callers read only the strictly initialized prefix via
/// [`Self::avail`] and may either drop the handle early (recycling the
/// allocation without decompressing the dead tail) or seal the written prefix
/// into a [`PageBuffer`] via [`Self::into_page_buffer`].
pub(crate) struct DecompressingPage {
    raw: Bytes,
    file_offset: u64,
    stream: Option<DecompressStream<PooledDecompressor<Arc<PagePool>>>>,
    shared_pages: Option<(Arc<SharedPageCache>, usize)>,
}

impl DecompressingPage {
    #[inline]
    fn stream(&self) -> &DecompressStream<PooledDecompressor<Arc<PagePool>>> {
        self.stream
            .as_ref()
            .expect("DecompressingPage stream is present until consumed")
    }

    /// Strictly initialized prefix of the decompressed page body available so
    /// far (Data Page v2 levels followed by committed value bytes).
    ///
    /// Remains valid and in-bounds even after a decompression error.
    #[inline]
    pub(crate) fn avail(&self) -> &[u8] {
        self.stream().avail()
    }

    /// Length of [`Self::avail`].
    #[inline]
    pub(crate) fn avail_len(&self) -> usize {
        self.stream().avail_len()
    }

    /// Claimed uncompressed byte length of the full page body.
    #[inline]
    pub(crate) fn uncompressed_size(&self) -> usize {
        self.stream().total_len()
    }

    /// Whether the stream must be filled all the way to `uncompressed_size`
    /// before treating the page as verified (e.g. ZSTD content checksum).
    #[inline]
    pub(crate) fn must_finish(&self) -> bool {
        self.stream().must_finish()
    }

    /// Whether the entire page body has been decompressed and verified.
    #[inline]
    pub(crate) fn is_done(&self) -> bool {
        self.stream().is_done()
    }

    /// Preferred tile step in uncompressed bytes for cache-resident pipelining.
    #[inline]
    pub(crate) fn preferred_tile_bytes(&self) -> usize {
        self.stream().preferred_tile_bytes()
    }

    #[cfg(test)]
    pub(super) fn is_failed(&self) -> bool {
        self.stream().is_failed()
    }

    /// Fills this page until at least `target_total.min(self.uncompressed_size())`
    /// bytes of the page body (including any v2 level prefix) are decoded and
    /// initialized, returning the updated [`Self::avail_len`].
    pub(crate) fn fill_to(&mut self, target_total: usize) -> Result<usize> {
        let raw = &self.raw;
        let stream = self
            .stream
            .as_mut()
            .expect("DecompressingPage stream is present until consumed");
        if stream.is_failed() {
            return Err(general(
                "cannot fill a decompressing page after a previous decompression error".to_string(),
            ));
        }
        let total = stream.total_len();
        let target_total = target_total.min(total);
        if stream.is_done() {
            return Ok(stream.avail_len());
        }
        if stream.avail_len() >= target_total && target_total < total {
            return Ok(stream.avail_len());
        }

        let levels_len = stream.prefix_len();
        let values_target = target_total.saturating_sub(levels_len);
        let raw_values = &raw[levels_len..];
        stream.fill_to(raw_values, values_target)?;
        Ok(stream.avail_len())
    }

    /// Fills this page to the end of the page body and verifies full-page
    /// decompression.
    pub(crate) fn finish(&mut self) -> Result<usize> {
        self.fill_to(self.uncompressed_size())
    }

    /// Seals the initialized prefix `[0..avail_len()]` into a pooled
    /// immutable [`PageBuffer`], rejecting streams that failed decompression.
    pub(crate) fn into_page_buffer(mut self) -> Result<PageBuffer> {
        let stream = self
            .stream
            .take()
            .expect("DecompressingPage stream is present until consumed");
        if stream.is_failed() {
            let (decompressor, buf) = stream.into_parts();
            let vec = buf.into_vec();
            if vec.capacity() > 0 {
                decompressor.pool().release(vec);
            }
            return Err(general(
                "cannot seal a stream buffer after a decompression error".to_string(),
            ));
        }
        let done = stream.is_done();
        let (decompressor, buf, len) = stream.finish()?;
        let buffer = PageBuffer::from_pooled(buf.into_vec(), len, decompressor.pool());
        if done && let Some((cache, leaf)) = self.shared_pages.take() {
            cache.insert(leaf, self.file_offset, buffer.clone());
        }
        Ok(buffer)
    }
}

impl Drop for DecompressingPage {
    fn drop(&mut self) {
        let Some(stream) = self.stream.take() else {
            return;
        };
        if stream.is_done() && !stream.is_failed() && self.shared_pages.is_some() {
            let (cache, leaf) = self.shared_pages.take().expect("checked shared_pages");
            let (decompressor, buf, len) = stream.finish().expect("done stream is not failed");
            cache.insert(
                leaf,
                self.file_offset,
                PageBuffer::from_pooled(buf.into_vec(), len, decompressor.pool()),
            );
            return;
        }
        let (decompressor, buf) = stream.into_parts();
        let vec = buf.into_vec();
        if vec.capacity() > 0 {
            decompressor.pool().release(vec);
        }
    }
}

impl Pages {
    /// Whether `body` can be incrementally decompressed via
    /// [`Self::begin_decompress`] and [`DecompressingPage::fill_to`]
    /// (`SNAPPY`, `LZ4_RAW`, `ZSTD`).
    ///
    /// Returns `false` when the page is already cached in `shared_pages` so
    /// callers take the O(1) cached `PageBuffer` path instead of decompressing
    /// a second time.
    #[inline]
    pub(crate) fn supports_streaming(&self, body: &Body) -> bool {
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
    pub(crate) fn begin_decompress(&mut self, body: &Body) -> Result<Option<DecompressingPage>> {
        if !self.supports_streaming(body) {
            return Ok(None);
        }
        let (level_bytes, values, values_len) = self.validate_body_and_split_levels(body)?;

        let len = body.uncompressed_size;
        let codec = self.codec;
        let verify_checksums = self.verify_checksums;
        let decompressor = self.ensure_pool().checkout_decompressor_owned(codec)?;
        decompressor.check_stream_claim(values, values_len)?;

        let vec = match decompressor.pool().acquire(len) {
            Some(v) => v,
            None => {
                let mut v = Vec::new();
                reserve_page(&mut v, PagePool::alloc_capacity(len))?;
                v
            }
        };
        let stream = DecompressStream::try_with_buf_and_prefix(
            decompressor,
            SegmentBuf::from_vec(vec),
            level_bytes,
            values,
            values_len,
            verify_checksums,
        )?;

        self.pages_decompressed = self.pages_decompressed.saturating_add(1);
        Ok(Some(DecompressingPage {
            raw: body.bytes.clone(),
            file_offset: body.file_offset,
            stream: Some(stream),
            shared_pages: self.shared_pages.clone(),
        }))
    }
}
