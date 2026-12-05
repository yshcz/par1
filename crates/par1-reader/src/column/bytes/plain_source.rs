//! Monomorphized PLAIN byte-array tile source ([`PlainSource`]) unifying
//! materialized page slices ([`SliceSource`]) and incremental
//! [`DecompressingPage`] tiles ([`StreamSource`]).

use par1_format::errors::{ParquetError, Result};
use par1_kernel::plain::decode_bytes::skip;

use super::super::page::{DecompressingPage, Pages};
use super::super::value::rest;
use super::utf8_run::Utf8Run;

/// Byte source for PLAIN `BYTE_ARRAY` scans and predicate evaluators.
///
/// Implementations are statically dispatched (`S: PlainSource`) so slice
/// bounds checks stay inline in registers while stream refills stay behind a
/// `#[cold] #[inline(never)]` tile boundary.
pub(crate) trait PlainSource {
    /// Bytes currently available and initialized in the page buffer.
    fn avail(&self) -> &[u8];

    /// Total uncompressed byte length of the page body.
    fn total_len(&self) -> usize;

    /// Ensures at least `need` bytes are available in [`Self::avail`].
    ///
    /// Returns `Ok(true)` if `need <= self.avail().len()`, `Ok(false)` if
    /// `need > self.total_len()` (EOF), or `Err` on decompression failure.
    fn ensure(&mut self, need: usize) -> Result<bool>;

    /// Skips `count` PLAIN byte-array values starting at `*pos`.
    fn skip_values(&mut self, pos: &mut usize, count: usize) -> Result<()>;
}

/// [`PlainSource`] over an already-materialized page byte slice.
pub(crate) struct SliceSource<'a>(&'a [u8]);

impl<'a> SliceSource<'a> {
    #[inline(always)]
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self(data)
    }
}

impl PlainSource for SliceSource<'_> {
    #[inline(always)]
    fn avail(&self) -> &[u8] {
        self.0
    }

    #[inline(always)]
    fn total_len(&self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    fn ensure(&mut self, need: usize) -> Result<bool> {
        Ok(need <= self.0.len())
    }

    #[inline]
    fn skip_values(&mut self, pos: &mut usize, count: usize) -> Result<()> {
        *pos += skip(rest(self.0, *pos), count)?;
        Ok(())
    }
}

/// [`PlainSource`] backed by an incremental [`DecompressingPage`], filling
/// `tile_step`-sized cache-resident tiles on demand.
pub(crate) struct StreamSource<'a> {
    pages: &'a mut Pages,
    page: &'a mut DecompressingPage,
    tile_step: usize,
}

impl<'a> StreamSource<'a> {
    #[inline(always)]
    pub(crate) fn new(
        pages: &'a mut Pages,
        page: &'a mut DecompressingPage,
        tile_step: usize,
    ) -> Self {
        Self {
            pages,
            page,
            tile_step,
        }
    }

    #[cold]
    #[inline(never)]
    fn fill_slow(&mut self, need: usize) -> Result<bool> {
        let total_size = self.page.uncompressed_size();
        if need > total_size {
            return Ok(false);
        }
        let target = need
            .max(self.page.avail_len().saturating_add(self.tile_step))
            .min(total_size);
        self.pages.fill_decompressing_to(self.page, target)?;
        Ok(need <= self.page.avail_len())
    }
}

impl PlainSource for StreamSource<'_> {
    #[inline(always)]
    fn avail(&self) -> &[u8] {
        self.page.avail()
    }

    #[inline(always)]
    fn total_len(&self) -> usize {
        self.page.uncompressed_size()
    }

    #[inline(always)]
    fn ensure(&mut self, need: usize) -> Result<bool> {
        if need <= self.page.avail_len() {
            return Ok(true);
        }
        self.fill_slow(need)
    }

    #[inline]
    fn skip_values(&mut self, pos: &mut usize, count: usize) -> Result<()> {
        skip_plain_bytes_streamed(self.pages, self.page, pos, count, self.tile_step)
    }
}

#[cold]
#[inline(never)]
fn ensure_with_utf8_slow<S: PlainSource>(
    source: &mut S,
    need: usize,
    utf8: bool,
    pending: &mut Utf8Run,
) -> Result<bool> {
    if utf8 {
        pending.flush(source.avail())?;
    }
    source.ensure(need)
}

/// Fast-path check for `need <= source.avail().len()`; on a tile boundary or
/// EOF, flushes any buffered UTF-8 span before calling [`PlainSource::ensure`]
/// so earlier invalid UTF-8 always takes precedence over decompression or EOF
/// errors.
#[inline(always)]
pub(crate) fn ensure_with_utf8<S: PlainSource>(
    source: &mut S,
    need: usize,
    utf8: bool,
    pending: &mut Utf8Run,
) -> Result<bool> {
    if need <= source.avail().len() {
        return Ok(true);
    }
    ensure_with_utf8_slow(source, need, utf8, pending)
}

/// Skips `n` PLAIN byte-array values starting at `*val_pos` in `page`,
/// filling `tile_step`-sized tiles on demand so unselected tails are never
/// decompressed.
pub(in super::super) fn skip_plain_bytes_streamed(
    pages: &mut Pages,
    page: &mut DecompressingPage,
    val_pos: &mut usize,
    mut n: usize,
    tile_step: usize,
) -> Result<()> {
    let total_size = page.uncompressed_size();
    while n > 0 {
        let avail = page.avail();
        let mut p = *val_pos;
        while n > 0 && p + 4 <= avail.len() {
            let len =
                u32::from_le_bytes([avail[p], avail[p + 1], avail[p + 2], avail[p + 3]]) as usize;
            let Some(end) = p.checked_add(4).and_then(|s| s.checked_add(len)) else {
                return Err(ParquetError::EOF(
                    "PLAIN byte array value extends past end of page".to_string(),
                ));
            };
            if end > avail.len() {
                break;
            }
            p = end;
            n -= 1;
        }
        *val_pos = p;
        if n == 0 {
            break;
        }
        let need = if p + 4 <= page.avail_len() {
            let a = page.avail();
            let len = u32::from_le_bytes([a[p], a[p + 1], a[p + 2], a[p + 3]]) as usize;
            p.checked_add(4)
                .and_then(|s| s.checked_add(len))
                .ok_or_else(|| {
                    ParquetError::EOF("PLAIN byte array value extends past end of page".to_string())
                })?
        } else {
            p.checked_add(4).ok_or_else(|| {
                ParquetError::EOF("PLAIN byte array truncated in length prefix".to_string())
            })?
        };
        if need > total_size {
            return Err(ParquetError::EOF(
                "PLAIN byte array value extends past end of page".to_string(),
            ));
        }
        let target = need
            .max(page.avail_len().saturating_add(tile_step))
            .min(total_size);
        pages.fill_decompressing_to(page, target)?;
        if need > page.avail_len() {
            return Err(ParquetError::EOF(
                "PLAIN byte array value extends past end of page".to_string(),
            ));
        }
    }
    Ok(())
}
