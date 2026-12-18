//! Section-cursor and chunk-UTF-8 state backing [`super::ViewBatch`].

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::StackBuf;
use par1_ir::values::{checked_view_buf_index, checked_view_offset};

use crate::buffers::InitCursor;
use crate::utf8::{validate_masked_u32, validate_run};

use super::super::errors::{
    BoundSliceSpec, INLINE_HIGH_MASK, bound_entry_view, check_utf8_run, finish_batch_result,
    inline_view_from_plain, inline_view_slice, invalid_utf8, long_view_from_plain,
    outline_view_slice, starts_char, too_many_view_buffers, utf8_or_err, view_offset_overflow,
};
use super::super::plain_frame::{
    FrameEof, PlainFrame, check_plain_count, decode_plain_views_cursor, plain_eof_error,
    try_read_frame,
};
use super::super::staged_utf8::StagedUtf8;

/// Maximum masked high-bit headers tracked in a single contiguous section run.
const SECTION_MASK_CAP: usize = 128;

const VIEW_UTF8_CHUNK: usize = 256;

/// Non-sink state owned by [`super::ViewBatch`]: optional bound section target,
/// section cursor, failure latch, and cold UTF-8 buffers (`masked` and lazily
/// initialized [`StagedUtf8`]) placed after all hot fields via `#[repr(C)]` so
/// row loops stay in the first cache line without zeroing the 4 KiB staging
/// buffer on entry.
#[repr(C)]
pub(super) struct BatchState<'a> {
    section: &'a [u8],
    pos: usize,
    run: usize,
    base: usize,
    slot_idx: u32,
    validate_utf8: bool,
    bound: bool,
    registered: bool,
    any_long: bool,
    fits_i32: bool,
    failed: bool,
    full_buf: &'a [u8],
    masked: StackBuf<usize, SECTION_MASK_CAP>,
    staged: StagedUtf8,
}

impl<'a> BatchState<'a> {
    #[inline]
    pub(super) fn new(
        bound: Option<BoundSliceSpec<'a>>,
        pos: usize,
        validate_utf8: bool,
        slots_len: usize,
        slot_matches: impl FnOnce(u32, &[u8]) -> bool,
    ) -> Result<Self> {
        let (full_buf, section, base, slot_idx, registered, fits_i32, is_bound) = match bound {
            None => {
                assert_eq!(pos, 0, "unbound batch requires pos == 0");
                (&[][..], &[][..], 0, 0, false, false, false)
            }
            Some(spec) => {
                let sec = spec.section.unwrap_or(&[]);
                assert!(pos <= sec.len(), "batch pos out of bounds");
                let end = spec.base.checked_add(sec.len()).expect("section overflow");
                if !sec.is_empty() {
                    let exp = spec.full_buf.get(spec.base..end).expect("section OOB");
                    assert!(
                        std::ptr::eq(exp.as_ptr(), sec.as_ptr()),
                        "section buffer mismatch"
                    );
                }
                let (slot, reg) = match spec.slot_hint {
                    Some(i) if slot_matches(i, spec.full_buf) => (i, true),
                    _ => (
                        checked_view_buf_index(slots_len).ok_or_else(too_many_view_buffers)?,
                        false,
                    ),
                };
                (
                    spec.full_buf,
                    sec,
                    spec.base,
                    slot,
                    reg,
                    i32::try_from(end).is_ok(),
                    true,
                )
            }
        };
        Ok(Self {
            section,
            pos,
            run: pos,
            base,
            slot_idx,
            validate_utf8,
            bound: is_bound,
            registered,
            any_long: false,
            fits_i32,
            failed: false,
            full_buf,
            masked: StackBuf::new(),
            staged: StagedUtf8::new(),
        })
    }

    #[inline(always)]
    pub(super) fn track<T>(&mut self, r: Result<T>) -> Result<T> {
        if r.is_err() {
            self.failed = true;
        }
        r
    }

    #[cold]
    #[inline(never)]
    pub(super) fn on_error(&mut self, slice: &[u8], err: ParquetError) -> ParquetError {
        self.failed = true;
        utf8_or_err(self.validate_utf8, slice, err)
    }

    #[inline(always)]
    pub(super) fn pos(&self) -> usize {
        self.pos
    }
    #[inline(always)]
    pub(super) fn run_pos(&self) -> usize {
        self.run
    }
    #[inline(always)]
    pub(super) fn section(&self) -> &'a [u8] {
        self.section
    }
    #[inline(always)]
    pub(super) fn is_utf8(&self) -> bool {
        self.validate_utf8
    }
    #[inline(always)]
    pub(super) fn is_bound(&self) -> bool {
        self.bound
    }

    #[inline(always)]
    pub(super) fn stage_rejected(&mut self, slice: &[u8]) -> Result<()> {
        if self.validate_utf8 {
            let r = self.staged.push(slice);
            self.track(r)?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn flush_section_slow(&mut self) -> Result<()> {
        let ok = validate_masked_u32(&self.section[self.run..self.pos], self.masked.as_slice());
        self.run = self.pos;
        self.masked.clear();
        self.track(if ok { Ok(()) } else { Err(invalid_utf8()) })
    }

    #[inline(always)]
    pub(super) fn flush_section(&mut self) -> Result<()> {
        if self.validate_utf8 && self.pos > self.run {
            self.flush_section_slow()
        } else {
            Ok(())
        }
    }

    #[inline]
    pub(super) fn flush_all(&mut self, arena_tail: &[u8]) -> Result<()> {
        if self.validate_utf8 {
            let s = self.staged.flush();
            self.track(s)?;
            if !arena_tail.is_empty() {
                let r = check_utf8_run(arena_tail);
                self.track(r)?;
            }
            self.flush_section()?;
        }
        Ok(())
    }

    #[inline]
    pub(super) fn seek_flushed(&mut self, offset: usize) {
        assert_eq!(self.pos, self.run, "section seek with unflushed bytes");
        assert!(offset <= self.section.len(), "section offset out of bounds");
        self.pos = offset;
        self.run = offset;
    }

    #[inline(always)]
    pub(super) fn entry_view<'b>(
        &mut self,
        data: Option<&'b [u8]>,
        start: usize,
        len: usize,
    ) -> (&'b [u8], u128, bool)
    where
        'a: 'b,
    {
        assert!(self.bound, "bound");
        let (slice, view, long) = bound_entry_view(
            self.full_buf,
            self.section,
            self.base,
            self.slot_idx,
            self.fits_i32,
            data,
            start,
            len,
        );
        self.any_long |= long;
        (slice, view, long)
    }

    #[cold]
    #[inline(never)]
    fn eof_frame(&mut self) -> ParquetError {
        if let Err(e) = self.flush_section() {
            return e;
        }
        self.failed = true;
        let kind = if self.section.len().saturating_sub(self.pos) < 4 {
            FrameEof::Prefix
        } else {
            FrameEof::Value
        };
        plain_eof_error(kind)
    }

    #[cold]
    #[inline(never)]
    fn flush_masked_overflow(&mut self, payload_start: usize) -> Result<()> {
        self.flush_section_slow()?;
        self.run = payload_start;
        Ok(())
    }

    #[inline(always)]
    fn advance_frame(&mut self) -> Result<PlainFrame> {
        let Some(frame) = try_read_frame(self.section, self.pos) else {
            return Err(self.eof_frame());
        };
        if self.validate_utf8 && frame.len() & 0x8080_8080 != 0 {
            if self.masked.len() == SECTION_MASK_CAP {
                self.flush_masked_overflow(frame.start())?;
            } else {
                self.masked.push_if(self.pos - self.run, true);
            }
        }
        self.pos = frame.end();
        Ok(frame)
    }

    #[inline(always)]
    fn frame_view(&mut self, frame: PlainFrame) -> u128 {
        let (start, len) = (frame.start(), frame.len() as usize);
        if len <= 12 {
            inline_view_slice(&self.section[start..], len)
        } else {
            self.any_long = true;
            assert!(self.fits_i32, "section exceeds i32::MAX");
            outline_view_slice(
                &self.section[start..frame.end()],
                self.slot_idx,
                (self.base + start) as u32,
            )
        }
    }

    #[inline(always)]
    pub(super) fn consume_plain_frame(&mut self, len: usize, emit: bool) -> Result<Option<u128>> {
        let frame = self.advance_frame()?;
        assert_eq!(frame.len() as usize, len, "PLAIN frame length mismatch");
        Ok(if emit {
            Some(self.frame_view(frame))
        } else {
            None
        })
    }

    #[inline(always)]
    pub(super) fn step_plain_frame<const WANT_EMPTY: bool>(
        &mut self,
    ) -> Result<(bool, Option<u128>)> {
        let frame = self.advance_frame()?;
        let is_empty = frame.is_empty();
        let view = if is_empty != WANT_EMPTY {
            None
        } else if WANT_EMPTY {
            Some(0u128)
        } else {
            Some(self.frame_view(frame))
        };
        Ok((is_empty, view))
    }

    #[inline(always)]
    pub(super) fn skip_plain_frame(&mut self) -> Result<bool> {
        Ok(self.advance_frame()?.is_empty())
    }

    #[inline(always)]
    pub(super) fn try_four_empty(&mut self) -> bool {
        let Some(c) = self
            .section
            .get(self.pos..)
            .and_then(<[u8]>::first_chunk::<16>)
        else {
            return false;
        };
        if u128::from_ne_bytes(*c) != 0 {
            return false;
        }
        self.pos += 16;
        true
    }

    #[inline(always)]
    pub(super) fn fill_spans<const HDR: usize>(
        &mut self,
        count: usize,
        cur: &mut InitCursor<'_, u128>,
        next_len: impl FnMut(usize) -> Result<usize>,
    ) -> Result<()> {
        assert!(self.bound, "bound");
        let end = ChunkCheck::<HDR>::fill_spans(
            self.section,
            self.pos,
            count,
            self.slot_idx,
            self.base,
            self.fits_i32,
            self.validate_utf8,
            &mut self.any_long,
            cur,
            next_len,
        )?;
        self.pos = end;
        self.run = end;
        Ok(())
    }

    #[inline]
    pub(super) fn check_plain_decode(&mut self, n: usize) -> Result<()> {
        let r = check_plain_count(&self.section[self.pos..], n, self.validate_utf8);
        self.track(r)
    }

    #[inline]
    pub(super) fn decode_plain(
        &mut self,
        n: usize,
        cur: &mut InitCursor<'_, u128>,
    ) -> Result<usize> {
        assert!(self.bound, "bound");
        let start = self.pos;
        let (bytes, long) = decode_plain_views_cursor::<true>(
            &self.section[start..],
            n,
            self.validate_utf8,
            self.slot_idx,
            self.base + start,
            cur,
        )?;
        self.pos = start + bytes;
        self.run = self.pos;
        self.any_long |= long;
        Ok(bytes)
    }

    #[inline]
    pub(super) fn finish<R>(
        self,
        flush: Result<()>,
        inner: Result<R>,
        register: impl FnOnce(u32, &[u8]) -> Result<()>,
    ) -> Result<(R, Option<u32>)> {
        let val = finish_batch_result(flush, inner, self.failed)?;
        let reg = if self.bound && self.any_long {
            if !self.registered {
                register(self.slot_idx, self.full_buf)?;
            }
            Some(self.slot_idx)
        } else {
            None
        };
        Ok((val, reg))
    }
}

struct ChunkCheck<'a, const HDR: usize> {
    sec: &'a [u8],
    run: usize,
    has_long: bool,
    bad_boundary: bool,
    ascii_or: u128,
    masked: StackBuf<usize, VIEW_UTF8_CHUNK>,
}

impl<'a, const HDR: usize> ChunkCheck<'a, HDR> {
    #[inline(always)]
    fn check(&self, utf8: bool, end: usize) -> Result<()> {
        if !utf8 {
            return Ok(());
        }
        let mask = if HDR == 4 {
            0x8080_8080_8080_8080_8080_8080_8080_8080
        } else {
            INLINE_HIGH_MASK
        };
        let need = self.has_long || (self.ascii_or & mask) != 0;
        let slice = &self.sec[self.run..end];
        let valid = !need
            || if HDR == 4 {
                validate_masked_u32(slice, self.masked.as_slice())
            } else {
                validate_run(slice)
            };
        if self.bad_boundary || !valid {
            return Err(invalid_utf8());
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn overflow_err(
        &self,
        utf8: bool,
        pos: usize,
        start: usize,
        end: usize,
        len: usize,
    ) -> ParquetError {
        if utf8 && (self.check(true, pos).is_err() || !validate_run(&self.sec[start..end])) {
            return invalid_utf8();
        }
        view_offset_overflow(len)
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    fn step_view(
        &mut self,
        pos: usize,
        len: usize,
        slot: u32,
        base: usize,
        fits: bool,
        utf8: bool,
        any_long: &mut bool,
    ) -> Result<(u128, usize)> {
        let start = pos + HDR;
        let end = start
            .checked_add(len)
            .filter(|&e| e <= self.sec.len())
            .expect("span OOB");
        if HDR == 4 {
            assert_eq!(
                u32::from_le_bytes(self.sec[pos..start].try_into().unwrap()) as usize,
                len
            );
        } else if utf8 {
            self.bad_boundary |= !starts_char(&self.sec[start..end], 0);
        }
        let view = if len <= 12 {
            let v = if HDR == 4 {
                inline_view_from_plain(self.sec, pos, len)
            } else {
                inline_view_slice(&self.sec[start..], len)
            };
            if utf8 {
                self.ascii_or |= v;
            }
            v
        } else {
            *any_long = true;
            let off = if fits {
                (base + start) as u32
            } else {
                base.checked_add(start)
                    .and_then(|a| checked_view_offset(a, len))
                    .ok_or_else(|| self.overflow_err(utf8, pos, start, end, len))?
            };
            if utf8 {
                self.has_long = true;
                if HDR == 4 {
                    self.masked
                        .push_if(pos - self.run, (len as u32) & 0x8080_8080 != 0);
                }
            }
            if HDR == 4 {
                long_view_from_plain(self.sec, pos, slot, off)
            } else {
                outline_view_slice(&self.sec[start..end], slot, off)
            }
        };
        Ok((view, end))
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    fn fill_spans(
        sec: &'a [u8],
        mut pos: usize,
        count: usize,
        slot: u32,
        base: usize,
        fits: bool,
        utf8: bool,
        any_long: &mut bool,
        cur: &mut InitCursor<'_, u128>,
        mut next_len: impl FnMut(usize) -> Result<usize>,
    ) -> Result<usize> {
        let mut ck = Self {
            sec,
            run: pos,
            has_long: false,
            bad_boundary: false,
            ascii_or: 0,
            masked: StackBuf::new(),
        };
        let mut left = count;
        while left > 0 {
            let step = left.min(VIEW_UTF8_CHUNK);
            (ck.run, ck.has_long, ck.bad_boundary, ck.ascii_or) = (pos, false, false, 0);
            ck.masked.clear();
            cur.try_fill(step, || {
                let len = match next_len(pos) {
                    Ok(l) => l,
                    Err(e) => {
                        ck.check(utf8, pos)?;
                        return Err(e);
                    }
                };
                let (v, end) = ck.step_view(pos, len, slot, base, fits, utf8, any_long)?;
                pos = end;
                Ok(v)
            })?;
            ck.check(utf8, pos)?;
            left -= step;
        }
        Ok(pos)
    }
}
