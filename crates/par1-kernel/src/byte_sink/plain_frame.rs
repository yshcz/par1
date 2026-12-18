//! Framed `PLAIN` `BYTE_ARRAY` primitives, 256-value chunk framing, and
//! UTF-8-validated chunk/run witnesses ([`Utf8PlainChunk`], [`PlainSliceRun`])
//! enforcing UTF-8 validity through Rust's type system without a second pass.

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{SliceBatch, StackBuf};
use par1_ir::values::checked_view_offset;

use crate::buffers::InitCursor;
use crate::utf8::{validate_masked_u32, validate_masked_u32_and_find_pair, validate_run};

use super::errors::{
    inline_view_from_plain, invalid_utf8, long_view_from_plain, view_offset_overflow,
};

/// Maximum rows framed per L1-resident `PLAIN` byte-array chunk.
pub const PLAIN_CHUNK_CAP: usize = 256;

/// Reason a 4-byte length-prefixed `PLAIN` `BYTE_ARRAY` frame is incomplete.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameEof {
    /// Fewer than 4 bytes remain for the length header (or `pos + 4` overflows).
    Prefix,
    /// Fewer than `len` payload bytes remain (or `pos + 4 + len` overflows).
    Value,
}

/// Byte bounds of one framed `PLAIN` `BYTE_ARRAY` value inside the source's
/// resident `avail` slice (`start == pos + 4`, `end == start + len as usize`).
///
/// Private fields ensure every [`PlainFrame`] originates from
/// [`try_read_frame`] or [`Self::from_bounds`] with `start <= end <= avail.len()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlainFrame {
    len: u32,
    start: usize,
    end: usize,
}

impl PlainFrame {
    /// Constructs a [`PlainFrame`] after checking `start <= end <= avail_len`
    /// and `end - start == len as usize`.
    #[inline(always)]
    pub fn from_bounds(avail_len: usize, start: usize, len: u32) -> Option<Self> {
        let end = start.checked_add(len as usize)?;
        if end > avail_len {
            return None;
        }
        Some(Self { len, start, end })
    }

    /// Payload length in bytes.
    #[inline(always)]
    pub const fn len(self) -> u32 {
        self.len
    }

    /// Whether the payload has zero bytes.
    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Byte offset where the payload starts inside `avail`.
    #[inline(always)]
    pub const fn start(self) -> usize {
        self.start
    }

    /// Byte offset immediately past the payload inside `avail`.
    #[inline(always)]
    pub const fn end(self) -> usize {
        self.end
    }
}

#[cold]
#[inline(never)]
fn plain_eof_prefix() -> ParquetError {
    ParquetError::eof("PLAIN byte array truncated in length prefix")
}

#[cold]
#[inline(never)]
fn plain_eof_value() -> ParquetError {
    ParquetError::eof("PLAIN byte array value extends past end of page")
}

/// Maps a [`FrameEof`] kind to the standard `PLAIN` `BYTE_ARRAY` EOF diagnostic.
#[inline(always)]
pub fn plain_eof_error(kind: FrameEof) -> ParquetError {
    match kind {
        FrameEof::Prefix => plain_eof_prefix(),
        FrameEof::Value => plain_eof_value(),
    }
}

/// Reads the 4-byte length-prefixed `PLAIN` frame at `pos` when both header and
/// payload reside completely inside `avail`.
#[inline(always)]
pub fn try_read_frame(avail: &[u8], pos: usize) -> Option<PlainFrame> {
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

/// Refillable byte cursor supplying contiguous resident slices to
/// [`PlainChunkFrames::frame_chunk`].
pub trait PlainChunkCursor {
    /// Bytes currently resident and initialized in the underlying buffer.
    fn avail(&self) -> &[u8];

    /// Refills until the complete `PLAIN` frame at `pos` is resident in
    /// [`Self::avail`], mapping EOF or offset overflow through
    /// `on_eof(avail, kind, total_len)`.
    fn refill_at(
        &mut self,
        pos: usize,
        on_eof: impl FnOnce(&[u8], FrameEof, usize) -> ParquetError,
    ) -> Result<PlainFrame>;
}

/// Cold tile-refill and UTF-8 error-precedence boundary for
/// [`PlainChunkFrames::frame_chunk`].
#[cold]
#[inline(never)]
fn refill_chunk_value<C: PlainChunkCursor + ?Sized>(
    cursor: &mut C,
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
pub struct PlainChunkFrames {
    val_ends: [usize; PLAIN_CHUNK_CAP],
    val_count: usize,
    masked_prefixes: [usize; PLAIN_CHUNK_CAP],
    nm: usize,
    val_to_row: [u8; PLAIN_CHUNK_CAP],
    row_to_val: [u16; PLAIN_CHUNK_CAP],
}

impl Default for PlainChunkFrames {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PlainChunkFrames {
    /// Allocates an empty frame table.
    #[inline]
    pub fn new() -> Self {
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
    pub fn frame_chunk<'c, C: PlainChunkCursor + ?Sized>(
        &'c mut self,
        cursor: &'c mut C,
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
pub struct FramedPlainChunk<'a> {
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
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Byte offset of this chunk inside [`Self::data`].
    #[inline(always)]
    pub fn chunk_start(&self) -> usize {
        self.chunk_start
    }

    /// Contiguous framed bytes (`data[chunk_start..chunk_end]`).
    #[inline(always)]
    pub fn chunk(&self) -> &'a [u8] {
        &self.data[self.chunk_start..self.chunk_end]
    }

    /// Chunk-relative end offsets of every framed value in this chunk.
    #[inline(always)]
    pub fn val_ends(&self) -> &'a [usize] {
        self.val_ends
    }

    /// Mapping from dense value index to chunk-relative row index (valid when
    /// framed with `is_nullable == true`).
    #[inline(always)]
    pub fn val_to_row(&self) -> &'a [u8] {
        self.val_to_row
    }

    /// Mapping from chunk-relative row index to dense value index (valid when
    /// framed with `is_nullable == true`).
    #[inline(always)]
    pub fn row_to_val(&self) -> &'a [u16] {
        self.row_to_val
    }

    /// Chunk-relative `(start, end)` payload byte range for value `val_idx`.
    #[inline(always)]
    pub fn entry_range(&self, val_idx: usize) -> (usize, usize) {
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
    pub fn entry_bytes(&self, val_idx: usize) -> &'a [u8] {
        let (start, end) = self.entry_range(val_idx);
        &self.chunk()[start..end]
    }

    /// Validates every framed value in this chunk as strict UTF-8 via masked
    /// SIMD validation and promotes `self` into a [`Utf8PlainChunk`].
    #[inline]
    pub fn validate_utf8(self) -> Result<Utf8PlainChunk<'a>> {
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
    pub fn validate_utf8_and_find_pair(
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
pub struct Utf8PlainChunk<'a>(FramedPlainChunk<'a>);

impl<'a> Utf8PlainChunk<'a> {
    /// Borrows the underlying framed chunk metadata.
    #[inline(always)]
    pub fn as_framed(&self) -> &FramedPlainChunk<'a> {
        &self.0
    }

    /// Page-section-relative start offset and payload bytes of validated entry
    /// `val_idx`.
    #[inline(always)]
    pub fn validated_entry(&self, val_idx: usize) -> (usize, &'a [u8]) {
        let (val_start, val_end) = self.0.entry_range(val_idx);
        let abs_start = self.0.chunk_start + val_start;
        (abs_start, &self.0.chunk()[val_start..val_end])
    }
}

/// Validated chunk of `PLAIN` byte-array payload slices produced by
/// [`frame_plain_slice_run`], witnessing strict masked-SIMD UTF-8 validation
/// whenever [`Self::is_utf8`] is `true`.
pub struct PlainSliceRun<'s, 'a> {
    batch: &'s SliceBatch<'a, 12, PLAIN_CHUNK_CAP>,
    is_utf8: bool,
}

impl<'s, 'a> PlainSliceRun<'s, 'a> {
    /// Framed payload slices in this run.
    #[inline(always)]
    pub fn batch(&self) -> &'s SliceBatch<'a, 12, PLAIN_CHUNK_CAP> {
        self.batch
    }

    /// Whether every payload slice in this run passed strict UTF-8 validation.
    #[inline(always)]
    pub const fn is_utf8(&self) -> bool {
        self.is_utf8
    }
}

/// Frames `k` (`<= PLAIN_CHUNK_CAP`) consecutive `PLAIN` values from `input`
/// into `slices`, validates strict UTF-8 across the framed span when `utf8`
/// is `true` (preserving UTF-8 error precedence before EOF), and returns the
/// [`PlainSliceRun`] together with the input bytes consumed.
#[inline(always)]
pub fn frame_plain_slice_run<'s, 'a>(
    input: &'a [u8],
    k: usize,
    utf8: bool,
    slices: &'s mut SliceBatch<'a, 12, PLAIN_CHUNK_CAP>,
    masked: &mut StackBuf<usize, PLAIN_CHUNK_CAP>,
) -> Result<(PlainSliceRun<'s, 'a>, usize)> {
    assert!(k <= PLAIN_CHUNK_CAP);
    slices.clear();
    masked.clear();
    let mut cur = 0usize;
    for _ in 0..k {
        let p = cur;
        let tail = &input[p..];
        let Some(hdr) = tail.first_chunk::<4>() else {
            if utf8 && !validate_masked_u32(&input[..p], masked.as_slice()) {
                return Err(invalid_utf8());
            }
            return Err(plain_eof_error(FrameEof::Prefix));
        };
        let raw_len = u32::from_le_bytes(*hdr);
        let len = raw_len as usize;
        let Some(slice) = tail[4..].get(..len) else {
            if utf8 && !validate_masked_u32(&input[..p], masked.as_slice()) {
                return Err(invalid_utf8());
            }
            return Err(plain_eof_error(FrameEof::Value));
        };
        slices.push(slice);
        if utf8 {
            masked.push_if(p, raw_len & 0x8080_8080 != 0);
        }
        cur = p + 4 + len;
    }
    if utf8 && !validate_masked_u32(&input[..cur], masked.as_slice()) {
        return Err(invalid_utf8());
    }
    Ok((
        PlainSliceRun {
            batch: slices,
            is_utf8: utf8,
        },
        cur,
    ))
}

const EQUAL_BLOCK: usize = 32;
const HIGH_BITS_U128: u128 = 0x8080_8080_8080_8080_8080_8080_8080_8080;

#[inline]
fn plain_eof(n: usize, len: usize) -> ParquetError {
    ParquetError::eof_fmt(format_args!("{n} PLAIN byte array values in {len} bytes"))
}

/// On a truncated PLAIN `BYTE_ARRAY` page (`n > input.len() / 4`), validates
/// UTF-8 of all complete values before the truncation point so an earlier
/// invalid UTF-8 value takes precedence over `EOF` without reserving `n` slots.
#[cold]
#[inline(never)]
pub(crate) fn check_truncated_plain_utf8(input: &[u8], n: usize) -> Result<()> {
    let mut cur = 0usize;
    for _ in 0..n {
        let Some(frame) = try_read_frame(input, cur) else {
            break;
        };
        if !validate_run(&input[frame.start()..frame.end()]) {
            return Err(invalid_utf8());
        }
        cur = frame.end();
    }
    Ok(())
}

/// Checks `n <= input.len() / 4`, validating complete UTF-8 values before EOF.
#[inline]
pub(crate) fn check_plain_count(input: &[u8], n: usize, utf8: bool) -> Result<()> {
    if n > input.len() / 4 {
        if utf8 {
            check_truncated_plain_utf8(input, n)?;
        }
        return Err(plain_eof(n, input.len()));
    }
    Ok(())
}

#[inline(never)]
fn equal_lengths_in(input: &[u8], pos: usize, k: usize, min: usize, max: usize) -> Option<usize> {
    let tail = input.get(pos..)?;
    let first = *tail.first_chunk::<4>()?;
    let w = u32::from_le_bytes(first) as usize;
    if w < min || w > max {
        return None;
    }
    let stride = w.checked_add(4)?;
    let total = stride.checked_mul(k)?;
    let block = tail.get(..total)?;
    block
        .chunks_exact(stride)
        .skip(1)
        .all(|c| c.first_chunk::<4>() == Some(&first))
        .then_some(w)
}

#[inline(always)]
pub(crate) fn equal_lengths(input: &[u8], pos: usize, k: usize, max: usize) -> Option<usize> {
    let first = *input.get(pos..)?.first_chunk::<4>()?;
    if (u32::from_le_bytes(first) as usize) > max {
        return None;
    }
    equal_lengths_in(input, pos, k, 0, max)
}

#[inline(always)]
fn block_is_ascii(block: &[u8]) -> bool {
    let (chunks, rest) = block.as_chunks::<32>();
    let acc = chunks.iter().fold([0u8; 32], |mut acc, c| {
        for i in 0..32 {
            acc[i] |= c[i];
        }
        acc
    });
    let or = acc
        .into_iter()
        .chain(rest.iter().copied())
        .fold(0u8, |a, b| a | b);
    (or & 0x80) == 0
}

#[cold]
#[inline(never)]
fn view_u32_overflow(base: usize, start: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "byte array value at {base} + {start} past the u32 offsets of views"
    ))
}

#[inline(always)]
fn checked_plain_offset<const I32_BOUND: bool>(
    base: usize,
    start: usize,
    len: usize,
) -> Result<u32> {
    if I32_BOUND {
        base.checked_add(start)
            .and_then(|a| checked_view_offset(a, len))
            .ok_or_else(|| view_offset_overflow(len))
    } else {
        base.checked_add(start)
            .and_then(|a| u32::try_from(a).ok())
            .ok_or_else(|| view_u32_overflow(base, start))
    }
}

#[inline(always)]
pub(crate) fn view_from_plain_u32(
    input: &[u8],
    pos: usize,
    start: usize,
    len: usize,
    buffer: u32,
    base: u32,
) -> u128 {
    if len <= 12 {
        inline_view_from_plain(input, pos, len)
    } else {
        long_view_from_plain(input, pos, buffer, base + start as u32)
    }
}

#[inline(always)]
pub(crate) fn view_from_plain<const I32_BOUND: bool>(
    input: &[u8],
    pos: usize,
    start: usize,
    len: usize,
    buffer: u32,
    base: usize,
) -> Result<u128> {
    if len <= 12 {
        Ok(inline_view_from_plain(input, pos, len))
    } else {
        Ok(long_view_from_plain(
            input,
            pos,
            buffer,
            checked_plain_offset::<I32_BOUND>(base, start, len)?,
        ))
    }
}

#[inline(never)]
pub(crate) fn inline_blocks(
    input: &[u8],
    mut pos: usize,
    dst: &mut InitCursor<'_, u128>,
) -> (usize, bool) {
    let mut ascii_or = 0u128;
    while dst.remaining_len() >= EQUAL_BLOCK
        && let Some(w) = equal_lengths(input, pos, EQUAL_BLOCK, 12)
        && pos + EQUAL_BLOCK * (w + 4) + 12 <= input.len()
    {
        let (stride, mask) = (w + 4, u128::MAX >> (128 - 8 * (4 + w)));
        let block = &input[pos..pos + EQUAL_BLOCK * stride + 12];
        dst.write_with(EQUAL_BLOCK, |j| {
            let at = j * stride;
            let v = block[at..at + 16]
                .first_chunk::<16>()
                .map_or(0, |b| u128::from_le_bytes(*b));
            let view = v & mask;
            ascii_or |= view;
            view
        });
        pos += EQUAL_BLOCK * stride;
    }
    (pos, (ascii_or & HIGH_BITS_U128) == 0)
}

#[inline(never)]
pub(crate) fn long_blocks<const CHECK_ASCII: bool>(
    input: &[u8],
    pos: usize,
    buffer: u32,
    base: u32,
    dst: &mut InitCursor<'_, u128>,
) -> (usize, bool) {
    #[cfg(target_arch = "x86_64")]
    if CHECK_ASCII && crate::dispatch::has_avx2_popcnt() {
        #[expect(unsafe_code, reason = "AVX2 runtime feature dispatch")]
        // SAFETY: [cpu-feature] `has_avx2_popcnt()` confirmed AVX2 support.
        return unsafe { long_blocks_avx2(input, pos, buffer, base, dst) };
    }
    long_blocks_inner::<CHECK_ASCII>(input, pos, buffer, base, dst)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn long_blocks_avx2(
    input: &[u8],
    pos: usize,
    buffer: u32,
    base: u32,
    dst: &mut InitCursor<'_, u128>,
) -> (usize, bool) {
    long_blocks_inner::<true>(input, pos, buffer, base, dst)
}

#[inline(always)]
fn long_blocks_inner<const CHECK_ASCII: bool>(
    input: &[u8],
    mut pos: usize,
    buffer: u32,
    base: u32,
    dst: &mut InitCursor<'_, u128>,
) -> (usize, bool) {
    let mut all_ascii = true;
    let buf_hi = (buffer as u128) << 64;
    while dst.remaining_len() >= EQUAL_BLOCK
        && let Some(w) = equal_lengths_in(input, pos, EQUAL_BLOCK, 13, 64)
    {
        let stride = w + 4;
        let block = &input[pos..pos + EQUAL_BLOCK * stride];
        let mut off = base + (pos as u32) + 4;
        dst.write_with(EQUAL_BLOCK, |j| {
            let at = j * stride;
            let low = block[at..at + 8]
                .first_chunk::<8>()
                .map_or(0, |b| u64::from_le_bytes(*b));
            let view = u128::from(low) | buf_hi | (u128::from(off) << 96);
            off = off.wrapping_add(stride as u32);
            view
        });
        if CHECK_ASCII && all_ascii {
            all_ascii = block_is_ascii(block);
        }
        pos += EQUAL_BLOCK * stride;
    }
    (pos, all_ascii)
}

#[inline(always)]
fn decode_plain_tail<const I32_BOUND: bool, const UTF8: bool, const FAST_U32: bool>(
    input: &[u8],
    n: usize,
    buffer: u32,
    base: usize,
    mut pos: usize,
    cursor: &mut InitCursor<'_, u128>,
) -> Result<(usize, bool)> {
    let mut masked = StackBuf::<usize, PLAIN_CHUNK_CAP>::new();
    let (mut run, mut long) = (pos, false);
    let check = |run: usize, pos: usize, has_long: bool, ascii_or: u128, masked: &[usize]| {
        if UTF8
            && (has_long || (ascii_or & HIGH_BITS_U128) != 0)
            && !validate_masked_u32(&input[run..pos], masked)
        {
            return Err(invalid_utf8());
        }
        Ok(())
    };
    while cursor.remaining_len() > 0 {
        let rem = cursor.remaining_len();
        let chunk_len = if UTF8 { rem.min(PLAIN_CHUNK_CAP) } else { rem };
        let (mut has_long, mut ascii_or) = (false, 0u128);
        masked.clear();
        cursor.try_fill(chunk_len, || {
            let Some(f) = try_read_frame(input, pos) else {
                check(run, pos, has_long, ascii_or, masked.as_slice())?;
                return Err(plain_eof(n, input.len()));
            };
            let len = f.len() as usize;
            let view = if len <= 12 {
                let v = inline_view_from_plain(input, pos, len);
                if UTF8 {
                    ascii_or |= v;
                }
                v
            } else {
                let at = if FAST_U32 {
                    (base as u32) + f.start() as u32
                } else {
                    match checked_plain_offset::<I32_BOUND>(base, f.start(), len) {
                        Ok(at) => at,
                        Err(e) => {
                            check(run, pos, has_long, ascii_or, masked.as_slice())?;
                            if UTF8 && !validate_run(&input[f.start()..f.end()]) {
                                return Err(invalid_utf8());
                            }
                            return Err(e);
                        }
                    }
                };
                long = true;
                if UTF8 {
                    has_long = true;
                    masked.push_if(pos - run, f.len() & 0x8080_8080 != 0);
                }
                long_view_from_plain(input, pos, buffer, at)
            };
            pos = f.end();
            Ok(view)
        })?;
        check(run, pos, has_long, ascii_or, masked.as_slice())?;
        run = pos;
    }
    Ok((pos, long))
}

/// Decodes `n` PLAIN byte-array values into an already-sized [`InitCursor`] of
/// `n` slots, using fixed-stride inline/long blocks and `PLAIN_CHUNK_CAP` masked
/// SIMD validation. When `I32_BOUND` is `true`, enforces Arrow's `i32::MAX`
/// view-offset limit (`offset + len <= i32::MAX`).
#[inline(never)]
pub(crate) fn decode_plain_views_cursor<const I32_BOUND: bool>(
    input: &[u8],
    n: usize,
    utf8: bool,
    buffer: u32,
    base: usize,
    cursor: &mut InitCursor<'_, u128>,
) -> Result<(usize, bool)> {
    let base_u32 = base
        .checked_add(input.len())
        .filter(|&e| {
            if I32_BOUND {
                i32::try_from(e).is_ok()
            } else {
                u32::try_from(e).is_ok()
            }
        })
        .map(|_| base as u32);
    let (mut pos, mut prefix_all_ascii) = inline_blocks(input, 0, cursor);
    let mut long = false;
    if let Some(b32) = base_u32
        && cursor.remaining_len() >= EQUAL_BLOCK
    {
        let before = cursor.len();
        let (pos_long, long_ascii) = if utf8 {
            long_blocks::<true>(input, pos, buffer, b32, cursor)
        } else {
            long_blocks::<false>(input, pos, buffer, b32, cursor)
        };
        if cursor.len() > before {
            pos = pos_long;
            long = true;
            prefix_all_ascii &= long_ascii;
        }
    }
    if utf8 && pos > 0 && !prefix_all_ascii && !validate_run(&input[..pos]) {
        return Err(invalid_utf8());
    }
    macro_rules! tail {
        ($u:literal, $f:literal) => {
            decode_plain_tail::<I32_BOUND, $u, $f>(input, n, buffer, base, pos, cursor)?
        };
    }
    let (end, tail_long) = match (utf8, base_u32.is_some()) {
        (false, true) => tail!(false, true),
        (false, false) => tail!(false, false),
        (true, true) => tail!(true, true),
        (true, false) => tail!(true, false),
    };
    Ok((end, long | tail_long))
}
