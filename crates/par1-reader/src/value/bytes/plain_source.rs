//! `PLAIN` byte-array tile source ([`PlainSource`]) and loop-local framing
//! cursor ([`PlainFrameCursor`]) unifying materialized page slices
//! ([`SliceSource`]) and incremental [`DecompressingPage`] tiles
//! ([`StreamSource`]).

use par1_format::errors::{ParquetError, Result};
use par1_kernel::plain::decode_bytes::skip;
use par1_kernel::utf8::validate_masked_u32;

use super::utf8_run::invalid_utf8;
use crate::page::DecompressingPage;
use crate::value::rest;

/// Byte source for `PLAIN` `BYTE_ARRAY` scans and predicate evaluators.
///
/// Callers may hold either a concrete `S: PlainSource` or an erased
/// `&mut dyn PlainSource`. Hot loops wrap the source in [`PlainFrameCursor`]
/// and hoist a loop-local `let mut avail = cursor.avail();` checked via
/// [`try_read_frame`], keeping 4-byte length decoding in registers with zero
/// virtual dispatch inside contiguous resident bytes while deferring tile
/// refills to `#[cold] #[inline(never)]` helpers.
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

    /// Whether [`Self::avail`] already holds the complete page slice.
    #[inline(always)]
    fn is_complete(&self) -> bool {
        false
    }
}

/// [`PlainSource`] over an already-materialized page byte slice.
pub(crate) struct SliceSource<'a> {
    data: &'a [u8],
}

impl<'a> SliceSource<'a> {
    #[inline(always)]
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data }
    }
}

impl PlainSource for SliceSource<'_> {
    #[inline(always)]
    fn avail(&self) -> &[u8] {
        self.data
    }

    #[inline(always)]
    fn total_len(&self) -> usize {
        self.data.len()
    }

    #[inline(always)]
    fn ensure(&mut self, need: usize) -> Result<bool> {
        Ok(need <= self.data.len())
    }

    #[inline]
    fn skip_values(&mut self, pos: &mut usize, count: usize) -> Result<()> {
        *pos += skip(rest(self.data, *pos), count)?;
        Ok(())
    }

    #[inline(always)]
    fn is_complete(&self) -> bool {
        true
    }
}

fn refill_stream(page: &mut DecompressingPage, need: usize, tile_step: usize) -> Result<bool> {
    let total_size = page.uncompressed_size();
    if need > total_size {
        return Ok(false);
    }
    let target = need
        .max(page.avail_len().saturating_add(tile_step))
        .min(total_size);
    page.fill_to(target)?;
    Ok(need <= page.avail_len())
}

/// Mutable cursor pairing a [`PlainSource`] with its byte offset and deferred
/// trailing value-skip counter so scans update position in place.
pub(crate) struct ByteCursor<'a> {
    pub(crate) source: &'a mut dyn PlainSource,
    pos: &'a mut usize,
    deferred_skips: &'a mut usize,
}

impl<'a> ByteCursor<'a> {
    #[inline(always)]
    pub(crate) fn new(
        source: &'a mut dyn PlainSource,
        pos: &'a mut usize,
        deferred_skips: &'a mut usize,
    ) -> Self {
        Self {
            source,
            pos,
            deferred_skips,
        }
    }

    #[inline(always)]
    pub(crate) fn pos(&self) -> usize {
        *self.pos
    }

    #[inline(always)]
    pub(crate) fn advance(&mut self, end: usize, deferred: usize) {
        *self.pos = end;
        *self.deferred_skips += deferred;
    }
}

/// [`PlainSource`] backed by an incremental [`DecompressingPage`], filling
/// `tile_step`-sized cache-resident tiles on demand.
pub(crate) struct StreamSource<'a> {
    page: &'a mut DecompressingPage,
    tile_step: usize,
}

impl<'a> StreamSource<'a> {
    #[inline(always)]
    pub(crate) fn new(page: &'a mut DecompressingPage, tile_step: usize) -> Self {
        Self { page, tile_step }
    }

    #[cold]
    #[inline(never)]
    fn fill_slow(&mut self, need: usize) -> Result<bool> {
        refill_stream(self.page, need, self.tile_step)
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
        skip_plain_bytes_streamed(self.page, pos, count, self.tile_step)
    }
}

/// Reason a 4-byte length-prefixed `PLAIN` `BYTE_ARRAY` frame is incomplete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrameEof {
    /// Fewer than 4 bytes remain for the length header (or `pos + 4` overflows).
    Prefix,
    /// Fewer than `len` payload bytes remain (or `pos + 4 + len` overflows).
    Value,
}

/// Byte bounds of one framed `PLAIN` `BYTE_ARRAY` value inside the source's
/// resident `avail` slice (`start == pos + 4`, `end == start + len as usize`).
///
/// Private fields ensure every [`PlainFrame`] originates from
/// [`try_read_frame`] or [`PlainFrameCursor`] with `start <= end <= avail.len()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlainFrame {
    len: u32,
    start: usize,
    end: usize,
}

impl PlainFrame {
    #[inline(always)]
    pub(crate) const fn len(self) -> u32 {
        self.len
    }

    #[inline(always)]
    pub(crate) const fn start(self) -> usize {
        self.start
    }

    #[inline(always)]
    pub(crate) const fn end(self) -> usize {
        self.end
    }
}

#[cold]
#[inline(never)]
pub(crate) fn plain_eof_prefix() -> ParquetError {
    ParquetError::eof("PLAIN byte array truncated in length prefix")
}

#[cold]
#[inline(never)]
pub(crate) fn plain_eof_value() -> ParquetError {
    ParquetError::eof("PLAIN byte array value extends past end of page")
}

/// Maps a [`FrameEof`] kind to the standard `PLAIN` `BYTE_ARRAY` EOF diagnostic.
#[inline(always)]
pub(crate) fn plain_eof_error(kind: FrameEof) -> ParquetError {
    match kind {
        FrameEof::Prefix => plain_eof_prefix(),
        FrameEof::Value => plain_eof_value(),
    }
}

/// Reads the 4-byte length-prefixed `PLAIN` frame at `pos` when both header and
/// payload reside completely inside `avail`, without overflow checks beyond the
/// slice length comparison.
#[inline(always)]
pub(crate) fn try_read_frame(avail: &[u8], pos: usize) -> Option<PlainFrame> {
    let tail = avail.get(pos..)?;
    let hdr = tail.first_chunk::<4>()?;
    let len = u32::from_le_bytes(*hdr);
    if (len as usize) > tail.len() - 4 {
        return None;
    }
    let start = pos + 4;
    Some(PlainFrame {
        len,
        start,
        end: start + len as usize,
    })
}

/// Non-self-referential framing cursor over a materialized or streaming
/// [`PlainSource`] (`S` may be concrete or `dyn PlainSource`).
///
/// Store the cursor outside the hot loop and hoist `let mut avail = cursor.avail();`
/// locally; refreshing `avail = cursor.avail();` strictly inside the cold
/// `None` arm of [`try_read_frame`] keeps the shared borrow scoped without
/// `unsafe` aliasing and eliminates vtable calls inside contiguous buffers.
pub(crate) struct PlainFrameCursor<'a, S: PlainSource + ?Sized> {
    pos: usize,
    total_len: usize,
    src: &'a mut S,
}

impl<'a, S: PlainSource + ?Sized> PlainFrameCursor<'a, S> {
    #[inline(always)]
    pub(crate) fn new(src: &'a mut S, pos: usize) -> Self {
        let total_len = src.total_len();
        Self {
            pos,
            total_len,
            src,
        }
    }

    #[inline(always)]
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    #[inline(always)]
    pub(crate) fn set_pos(&mut self, pos: usize) {
        self.pos = pos;
    }

    #[inline(always)]
    pub(crate) fn avail(&self) -> &[u8] {
        self.src.avail()
    }

    #[cold]
    #[inline(never)]
    fn refill_raw(&mut self, pos: usize) -> Result<std::result::Result<PlainFrame, FrameEof>> {
        let Some(start) = pos.checked_add(4) else {
            return Ok(Err(FrameEof::Prefix));
        };
        if start > self.src.avail().len() && !self.src.ensure(start)? {
            return Ok(Err(FrameEof::Prefix));
        }
        let hdr = *self
            .src
            .avail()
            .get(pos..)
            .and_then(<[u8]>::first_chunk::<4>)
            .expect("refill_raw ensured 4-byte length prefix");
        let len = u32::from_le_bytes(hdr);
        let Some(end) = start.checked_add(len as usize) else {
            return Ok(Err(FrameEof::Value));
        };
        if end > self.src.avail().len() && !self.src.ensure(end)? {
            return Ok(Err(FrameEof::Value));
        }
        Ok(Ok(PlainFrame { len, start, end }))
    }

    /// Cold tile-refill path ensuring the full frame at `pos` is resident in
    /// `self.avail()`, mapping truncation or offset overflow through
    /// `on_eof(avail, kind, total_len)`.
    #[cold]
    #[inline(never)]
    pub(crate) fn refill_at(
        &mut self,
        pos: usize,
        on_eof: impl FnOnce(&[u8], FrameEof, usize) -> ParquetError,
    ) -> Result<PlainFrame> {
        match self.refill_raw(pos)? {
            Ok(frame) => Ok(frame),
            Err(kind) => Err(on_eof(self.src.avail(), kind, self.total_len)),
        }
    }

    /// Returns the frame starting at `pos`, taking the inline `avail` fast path
    /// and falling through to [`Self::refill_at`] only across a tile boundary
    /// or at EOF.
    #[inline(always)]
    pub(crate) fn frame_at(
        &mut self,
        pos: usize,
        on_eof: impl FnOnce(&[u8], FrameEof, usize) -> ParquetError,
    ) -> Result<PlainFrame> {
        if let Some(frame) = try_read_frame(self.src.avail(), pos) {
            return Ok(frame);
        }
        self.refill_at(pos, on_eof)
    }
}

/// Skips `n` PLAIN byte-array values starting at `*val_pos` in `page`,
/// filling `tile_step`-sized tiles on demand so unselected tails are never
/// decompressed.
pub(crate) fn skip_plain_bytes_streamed(
    page: &mut DecompressingPage,
    val_pos: &mut usize,
    mut n: usize,
    tile_step: usize,
) -> Result<()> {
    let mut source = StreamSource::new(page, tile_step);
    let mut cursor = PlainFrameCursor::new(&mut source, *val_pos);
    let mut pos = cursor.pos();
    let mut avail = cursor.avail();
    while n > 0 {
        let frame = match try_read_frame(avail, pos) {
            Some(frame) => frame,
            None => match cursor.refill_at(pos, |_, kind, _| plain_eof_error(kind)) {
                Ok(frame) => {
                    avail = cursor.avail();
                    frame
                }
                Err(err) => {
                    *val_pos = pos;
                    return Err(err);
                }
            },
        };
        pos = frame.end;
        n -= 1;
    }
    cursor.set_pos(pos);
    *val_pos = cursor.pos();
    Ok(())
}

#[cold]
pub(crate) fn truncated_plain_page(len: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!(
        "PLAIN byte array value past the end of a page of {len} bytes"
    ))
}

/// Cold tile-refill and UTF-8 error-precedence boundary for `PLAIN` empty-string
/// scans.
///
/// Validates any pending UTF-8 span `[run..pos]` (masking sorted 4-byte length
/// prefixes listed in `masked`, relative to `run`) before refilling or
/// returning EOF, ensures the next 4-byte length prefix and value payload are
/// available, and returns `(new_run, frame)` by value so `run` stays in a
/// register across the hot loop.
#[cold]
#[inline(never)]
pub(crate) fn walk_refill_masked<'d>(
    cursor: &mut PlainFrameCursor<'_, dyn PlainSource + 'd>,
    run: usize,
    pos: usize,
    masked: &[usize],
    utf8: bool,
) -> Result<(usize, PlainFrame)> {
    if utf8 && !validate_masked_u32(&cursor.avail()[run..pos], masked) {
        return Err(invalid_utf8());
    }
    let frame = cursor.refill_at(pos, |_, _, total| truncated_plain_page(total))?;
    Ok((pos, frame))
}
