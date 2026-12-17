//! Safe decompression entry points writing bounded codec payloads directly
//! into uninitialized `Vec<u8>` or pooled [`InitBuf`] storage.

use std::sync::Arc;

use par1_compress::Decompressor;
use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::InitBuf;

use super::pool::{PAGE_ALIGN, PageBuffer, PagePool};

/// Reserves exactly `len` more bytes of `out` for a page buffer.
#[inline]
pub(super) fn reserve_page(out: &mut Vec<u8>, len: usize) -> Result<()> {
    out.try_reserve_exact(len).map_err(|e| {
        ParquetError::general_fmt(format_args!("cannot allocate a page of {len} bytes: {e}"))
    })
}

/// Decompresses `values` (expected uncompressed length `values_len`) directly
/// after `level_bytes` into either a standalone `Vec<u8>` or a 64-byte-aligned
/// buffer leased from `pool`.
///
/// The caller must already have validated `level_bytes.len() + values_len ==
/// len` and `decompressor.check_claim(values, values_len)`.
#[inline]
pub(super) fn decompress_bounded_page(
    decompressor: &mut Decompressor,
    level_bytes: &[u8],
    values: &[u8],
    values_len: usize,
    len: usize,
    pooled: bool,
    pool: &Arc<PagePool>,
) -> Result<PageBuffer> {
    let levels = level_bytes.len();
    debug_assert_eq!(levels + values_len, len);
    if !pooled {
        let mut out = Vec::new();
        reserve_page(&mut out, len)?;
        out.extend_from_slice(level_bytes);
        decompressor.decompress_checked(values, values_len, &mut out)?;
        return Ok(PageBuffer::from_vec(out));
    }

    let max_cap = PagePool::max_fit_capacity(len);
    let mut buf = match pool.acquire_aligned_within(len, max_cap) {
        Some(buf) => buf,
        None => InitBuf::try_with_capacity_aligned(PagePool::alloc_capacity(len), PAGE_ALIGN)?,
    };

    let decompressed = if buf.init_len() >= len {
        let (head, tail) = buf.as_init_slice_mut(len).split_at_mut(levels);
        if !head.is_empty() {
            head.copy_from_slice(level_bytes);
        }
        decompressor.decompress_checked_into(values, tail)
    } else {
        buf.try_init_after_prefix(level_bytes, len, |tail| {
            decompressor.decompress_checked_uninit(values, tail)
        })
    };

    match decompressed {
        Ok(()) => Ok(PageBuffer::from_pooled_aligned(buf, len, pool)),
        Err(err) => {
            // Reset recycled `init_len` to zero so any wild-copy scratch in
            // a partially initialized buffer is never exposed on reuse.
            buf.reset_init();
            if buf.capacity() > 0 {
                pool.release_aligned(buf);
            }
            Err(err)
        }
    }
}
