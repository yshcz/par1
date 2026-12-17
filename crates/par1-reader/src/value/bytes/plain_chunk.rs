//! Framed 256-value `PLAIN` byte-array chunk and its UTF-8-validated witness
//! ([`Utf8PlainChunk`]) so [`ViewBuf`](super::view_buf::ViewBuf) zero-copy and
//! direct-pack pushers enforce UTF-8 validity through Rust's type system
//! without a second validation pass.

use par1_format::errors::{ParquetError, Result};
use par1_kernel::utf8::{validate_masked_u32, validate_masked_u32_and_find_pair};

use super::plain_source::{PlainFrame, PlainFrameCursor, PlainSource, try_read_frame};
use super::utf8_run::invalid_utf8;

/// Maximum rows framed per L1-resident `PLAIN` byte-array chunk.
pub(crate) const PLAIN_CHUNK_CAP: usize = 256;

/// Cold tile-refill and UTF-8 error-precedence boundary for
/// [`PlainChunkFrames::frame_chunk`].
#[cold]
#[inline(never)]
fn refill_chunk_value<'d>(
    cursor: &mut PlainFrameCursor<'_, dyn PlainSource + 'd>,
    chunk_start: usize,
    pos: usize,
    masked_prefixes: &[usize],
    track_masked: bool,
    on_eof: impl FnOnce(usize) -> ParquetError,
) -> Result<PlainFrame> {
    match cursor.refill_at(pos, |_, _, total| on_eof(total)) {
        Ok(frame) => Ok(frame),
        Err(err) => {
            if track_masked
                && !validate_masked_u32(&cursor.avail()[chunk_start..pos], masked_prefixes)
            {
                return Err(invalid_utf8());
            }
            Err(err)
        }
    }
}

/// Reusable stack-allocated frame-boundary table for up to [`PLAIN_CHUNK_CAP`]
/// `PLAIN` length-prefixed values in one contiguous byte window.
pub(crate) struct PlainChunkFrames {
    val_ends: [usize; PLAIN_CHUNK_CAP],
    val_count: usize,
    masked_prefixes: [usize; PLAIN_CHUNK_CAP],
    nm: usize,
    val_to_row: [u8; PLAIN_CHUNK_CAP],
    row_to_val: [u16; PLAIN_CHUNK_CAP],
}

impl PlainChunkFrames {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            val_ends: [0; PLAIN_CHUNK_CAP],
            val_count: 0,
            masked_prefixes: [0; PLAIN_CHUNK_CAP],
            nm: 0,
            val_to_row: [0; PLAIN_CHUNK_CAP],
            row_to_val: [0; PLAIN_CHUNK_CAP],
        }
    }

    /// Frames up to `c_rows` (`<= PLAIN_CHUNK_CAP`) rows starting at `*pos`
    /// from `cursor`, recording chunk-relative value ends and every length
    /// prefix whose high bit is set when `track_masked` is `true`.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "L1-hot PLAIN framing loop reusing caller cursor, validity words, and EOF builder"
    )]
    pub(crate) fn frame_chunk<'c, 'd>(
        &'c mut self,
        cursor: &'c mut PlainFrameCursor<'_, dyn PlainSource + 'd>,
        pos: &mut usize,
        c_rows: usize,
        is_nullable: bool,
        valid_words: &[u64; 4],
        track_masked: bool,
        on_eof: impl Fn(usize) -> ParquetError + Copy,
    ) -> Result<FramedPlainChunk<'c>> {
        assert!(
            c_rows <= PLAIN_CHUNK_CAP,
            "plain chunk row count {c_rows} exceeds {PLAIN_CHUNK_CAP}"
        );
        self.val_count = 0;
        self.nm = 0;
        let mut p = *pos;
        let chunk_start = p;
        let mut avail = cursor.avail();
        for r in 0..c_rows {
            if is_nullable && (valid_words[r / 64] >> (r % 64)) & 1 == 0 {
                continue;
            }
            let frame = match try_read_frame(avail, p) {
                Some(frame) => frame,
                None => {
                    let frame = refill_chunk_value(
                        cursor,
                        chunk_start,
                        p,
                        &self.masked_prefixes[..self.nm],
                        track_masked,
                        on_eof,
                    )?;
                    avail = cursor.avail();
                    frame
                }
            };
            let val_idx = self.val_count;
            self.val_ends[val_idx] = frame.end() - chunk_start;
            if is_nullable {
                self.val_to_row[val_idx] = r as u8;
                self.row_to_val[r] = val_idx as u16;
            }
            if track_masked {
                self.masked_prefixes[self.nm] = p - chunk_start;
                self.nm += usize::from(frame.len() & 0x8080_8080 != 0);
            }
            p = frame.end();
            self.val_count = val_idx + 1;
        }
        *pos = p;
        Ok(FramedPlainChunk {
            data: cursor.avail(),
            chunk_start,
            chunk_end: p,
            val_ends: &self.val_ends[..self.val_count],
            masked_prefixes: &self.masked_prefixes[..self.nm],
            val_to_row: &self.val_to_row[..self.val_count],
            row_to_val: &self.row_to_val[..c_rows],
            tracked_masked: track_masked,
        })
    }
}

/// Framed slice of up to [`PLAIN_CHUNK_CAP`] `PLAIN` values borrowed directly
/// from the source buffer, before UTF-8 validation.
pub(crate) struct FramedPlainChunk<'a> {
    data: &'a [u8],
    chunk_start: usize,
    chunk_end: usize,
    val_ends: &'a [usize],
    masked_prefixes: &'a [usize],
    val_to_row: &'a [u8],
    row_to_val: &'a [u16],
    tracked_masked: bool,
}

impl<'a> FramedPlainChunk<'a> {
    /// Full available page section slice (`chunk()` sits at `chunk_start..`).
    #[inline(always)]
    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Byte offset of this chunk inside [`Self::data`].
    #[inline(always)]
    pub(crate) fn chunk_start(&self) -> usize {
        self.chunk_start
    }

    /// Contiguous framed bytes (`data[chunk_start..chunk_end]`).
    #[inline(always)]
    pub(crate) fn chunk(&self) -> &'a [u8] {
        &self.data[self.chunk_start..self.chunk_end]
    }

    /// Chunk-relative end offsets of every framed value in this chunk.
    #[inline(always)]
    pub(crate) fn val_ends(&self) -> &'a [usize] {
        self.val_ends
    }

    /// Mapping from dense value index to chunk-relative row index (valid when
    /// framed with `is_nullable == true`).
    #[inline(always)]
    pub(crate) fn val_to_row(&self) -> &'a [u8] {
        self.val_to_row
    }

    /// Mapping from chunk-relative row index to dense value index (valid when
    /// framed with `is_nullable == true`).
    #[inline(always)]
    pub(crate) fn row_to_val(&self) -> &'a [u16] {
        self.row_to_val
    }

    /// Chunk-relative `(start, end)` payload byte range for value `val_idx`.
    #[inline(always)]
    pub(crate) fn entry_range(&self, val_idx: usize) -> (usize, usize) {
        let end = self.val_ends[val_idx];
        let start = if val_idx == 0 {
            4
        } else {
            self.val_ends[val_idx - 1] + 4
        };
        (start, end)
    }

    /// Payload bytes of value `val_idx` within this chunk.
    #[inline(always)]
    pub(crate) fn entry_bytes(&self, val_idx: usize) -> &'a [u8] {
        let (start, end) = self.entry_range(val_idx);
        &self.chunk()[start..end]
    }

    /// Validates every framed value in this chunk as strict UTF-8 via masked
    /// SIMD validation and promotes `self` into a [`Utf8PlainChunk`].
    #[inline]
    pub(crate) fn validate_utf8(self) -> Result<Utf8PlainChunk<'a>> {
        assert!(
            self.tracked_masked,
            "FramedPlainChunk::validate_utf8 requires prefix tracking"
        );
        if !validate_masked_u32(self.chunk(), self.masked_prefixes) {
            return Err(invalid_utf8());
        }
        Ok(Utf8PlainChunk(self))
    }

    /// Runs fused masked UTF-8 validation and rare-pair anchor search across
    /// this chunk, promoting `self` into a [`Utf8PlainChunk`] on valid UTF-8.
    #[inline]
    pub(crate) fn validate_utf8_and_find_pair(
        self,
        c0: u8,
        c1: u8,
        delta: usize,
        hits: &mut Vec<usize>,
    ) -> Result<Utf8PlainChunk<'a>> {
        assert!(
            self.tracked_masked,
            "FramedPlainChunk::validate_utf8_and_find_pair requires prefix tracking"
        );
        if !validate_masked_u32_and_find_pair(
            self.chunk(),
            self.masked_prefixes,
            c0,
            c1,
            delta,
            hits,
        ) {
            return Err(invalid_utf8());
        }
        Ok(Utf8PlainChunk(self))
    }
}

/// Type-level witness that every value framed in the wrapped
/// [`FramedPlainChunk`] passed strict UTF-8 validation.
///
/// Only constructible via [`FramedPlainChunk::validate_utf8`] or
/// [`FramedPlainChunk::validate_utf8_and_find_pair`].
pub(crate) struct Utf8PlainChunk<'a>(FramedPlainChunk<'a>);

impl<'a> Utf8PlainChunk<'a> {
    /// Borrows the underlying framed chunk metadata.
    #[inline(always)]
    pub(crate) fn as_framed(&self) -> &FramedPlainChunk<'a> {
        &self.0
    }

    /// Page-section-relative start offset and payload bytes of validated entry
    /// `val_idx`.
    #[inline(always)]
    pub(super) fn validated_entry(&self, val_idx: usize) -> (usize, &'a [u8]) {
        let (val_start, val_end) = self.0.entry_range(val_idx);
        let abs_start = self.0.chunk_start + val_start;
        (abs_start, &self.0.chunk()[val_start..val_end])
    }

    /// Page-section-relative start offset, tail slice starting at payload
    /// (`data[abs_start..]`), and validated payload length of entry `val_idx`.
    #[inline(always)]
    pub(super) fn validated_entry_tail(&self, val_idx: usize) -> (usize, &'a [u8], usize) {
        let (val_start, val_end) = self.0.entry_range(val_idx);
        let abs_start = self.0.chunk_start + val_start;
        let len = val_end - val_start;
        debug_assert_eq!(
            &self.0.data[abs_start..abs_start + len],
            &self.0.chunk()[val_start..val_end]
        );
        (abs_start, &self.0.data[abs_start..], len)
    }
}
