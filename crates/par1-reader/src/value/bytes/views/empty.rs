//! `= ''` / `<> ''` `PLAIN` byte-array scan kernels driven over safe
//! [`ViewBuf`](super::super::view_buf::ViewBuf) writers
//! ([`PlainSectionWriter`], [`PageViewWriter`], [`DirectPackWriter`]).

use par1_format::errors::Result;
use par1_ir::bitmap::BitBuilder;
use par1_kernel::utf8::{validate_masked_u32, validate_run};

use super::super::plain_source::{
    PlainFrame, PlainFrameCursor, PlainSource, try_read_frame, walk_refill_masked,
};
use super::super::utf8_run::invalid_utf8;
use super::super::view_buf::{
    DirectPackWriter, PageViewWriter, PlainSectionWriter, Utf8PageViewWriter, Utf8StagedSink,
};
use super::Views;
use crate::value::Batch;

/// Stack capacity for masked `>= 128B` length-prefix offsets batched inside
/// [`walk_plain_empty_non_null`].
const EMPTY_MASK_CAP: usize = 64;

/// L1-resident byte threshold at 64-row word flushes before validating pending
/// raw `PLAIN` bytes inside [`walk_plain_empty_non_null`].
const EMPTY_UTF8_FLUSH_BYTES: usize = 12 * 1024;

/// Test helper constructing the 16-byte view of the value of `len` bytes at
/// `start` of `data`: inline up to 12 bytes (deriving length strictly from
/// `len`), else out-of-line at `at` of `buffer`.
#[cfg(test)]
#[inline(always)]
pub(crate) fn plain_view(data: &[u8], start: usize, len: usize, buffer: u32, at: u32) -> u128 {
    use super::super::arena::inline_view_slice;
    use par1_kernel::plain::decode_bytes::long_view;
    if len <= 12 {
        inline_view_slice(&data[start..], len)
    } else {
        long_view(&data[start..start + len], buffer, at)
    }
}

#[inline]
fn validate_masked_span(data: &[u8], masked: &[usize]) -> Result<()> {
    if !validate_masked_u32(data, masked) {
        return Err(invalid_utf8());
    }
    Ok(())
}

/// Monomorphized output sink for [`walk_plain_empty_non_null`].
trait EmptyRowSink {
    fn push(&mut self, data: &[u8], start: usize, len: usize) -> Result<()>;
    fn push_empty(&mut self) -> Result<()>;
    fn push_four_empty(&mut self) -> Result<()>;
    fn finish(self, batch: &mut Batch);
}

struct NoSink;

impl EmptyRowSink for NoSink {
    #[inline(always)]
    fn push(&mut self, _data: &[u8], _start: usize, _len: usize) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn push_four_empty(&mut self) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn finish(self, _batch: &mut Batch) {}
}

struct EmptyOnlyDirectPackSink<'a, 'b> {
    dp: &'a mut DirectPackWriter<'b>,
    written: usize,
}

impl EmptyRowSink for EmptyOnlyDirectPackSink<'_, '_> {
    #[inline(always)]
    fn push(&mut self, _data: &[u8], _start: usize, _len: usize) -> Result<()> {
        unreachable!("EmptyOnlyDirectPackSink only handles WANT_EMPTY = true")
    }

    #[inline(always)]
    fn push_empty(&mut self) -> Result<()> {
        self.dp.push_empty()?;
        self.written += 1;
        Ok(())
    }

    #[inline(always)]
    fn push_four_empty(&mut self) -> Result<()> {
        self.dp.push_nulls(4)?;
        self.written += 4;
        Ok(())
    }

    #[inline(always)]
    fn finish(self, batch: &mut Batch) {
        if self.written > 0 {
            batch.valid(self.written);
        }
    }
}

struct BinaryDirectPackSink<'a, 'b> {
    dp: &'a mut DirectPackWriter<'b>,
    est: usize,
    written: usize,
}

impl EmptyRowSink for BinaryDirectPackSink<'_, '_> {
    #[inline(always)]
    fn push(&mut self, data: &[u8], start: usize, len: usize) -> Result<()> {
        self.dp
            .push_binary(&data[start..start + len], self.est.max(len))?;
        self.written += 1;
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self) -> Result<()> {
        self.dp.push_empty()?;
        self.written += 1;
        Ok(())
    }

    #[inline(always)]
    fn push_four_empty(&mut self) -> Result<()> {
        self.dp.push_nulls(4)?;
        self.written += 4;
        Ok(())
    }

    #[inline(always)]
    fn finish(self, batch: &mut Batch) {
        if self.written > 0 {
            batch.valid(self.written);
        }
    }
}

struct StagedDirectPackSink<'a, 'b> {
    sink: &'a mut Utf8StagedSink<'b>,
    est: usize,
    written: usize,
}

impl EmptyRowSink for StagedDirectPackSink<'_, '_> {
    #[inline(always)]
    fn push(&mut self, data: &[u8], start: usize, len: usize) -> Result<()> {
        self.sink
            .push_direct_pack(&data[start..start + len], self.est.max(len))?;
        self.written += 1;
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self) -> Result<()> {
        self.sink.push_empty()?;
        self.written += 1;
        Ok(())
    }

    #[inline(always)]
    fn push_four_empty(&mut self) -> Result<()> {
        self.sink.push_nulls(4)?;
        self.written += 4;
        Ok(())
    }

    #[inline(always)]
    fn finish(self, batch: &mut Batch) {
        if self.written > 0 {
            batch.valid(self.written);
        }
    }
}

#[inline(never)]
fn walk_plain_empty_non_null<const WANT_EMPTY: bool, const UTF8: bool, S: EmptyRowSink>(
    source: &mut dyn PlainSource,
    mut pos: usize,
    rows: usize,
    mut sink: S,
    batch: &mut Batch,
    out: &mut BitBuilder,
) -> Result<usize> {
    let mut cursor = PlainFrameCursor::new(source, pos);
    let mut avail = cursor.avail();
    let mut run = pos;
    let mut masked = [0usize; EMPTY_MASK_CAP];
    let mut masked_len = 0usize;
    let mut word = 0u64;
    let mut bits = 0usize;
    let mut row = 0usize;
    while row < rows {
        let frame = match try_read_frame(avail, pos) {
            Some(frame) => frame,
            None => {
                let (new_run, frame) =
                    walk_refill_masked(&mut cursor, run, pos, &masked[..masked_len], UTF8)?;
                run = new_run;
                masked_len = 0;
                avail = cursor.avail();
                frame
            }
        };
        if UTF8 && frame.len() & 0x8080_8080 != 0 {
            if masked_len == EMPTY_MASK_CAP {
                validate_masked_span(&avail[run..pos], &masked[..masked_len])?;
                masked_len = 0;
                run = frame.start();
            } else {
                masked[masked_len] = pos - run;
                masked_len += 1;
            }
        }
        pos = frame.end();
        let is_empty = frame.len() == 0;
        if is_empty == WANT_EMPTY {
            let res = if WANT_EMPTY {
                sink.push_empty()
            } else {
                sink.push(avail, frame.start(), frame.len() as usize)
            };
            if let Err(e) = res {
                if UTF8 {
                    validate_masked_span(&avail[run..pos], &masked[..masked_len])?;
                }
                return Err(e);
            }
            word |= 1u64 << bits;
        }
        bits += 1;
        row += 1;
        if bits == 64 {
            out.append_word(word, 64);
            word = 0;
            bits = 0;
            if UTF8 && pos - run >= EMPTY_UTF8_FLUSH_BYTES {
                validate_masked_span(&avail[run..pos], &masked[..masked_len])?;
                run = pos;
                masked_len = 0;
            }
        }
        if is_empty {
            let mut tail = &avail[pos..];
            while bits <= 60
                && rows - row >= 4
                && let Some((chunk, rest)) = tail.split_first_chunk::<16>()
            {
                let z = u128::from_ne_bytes(*chunk);
                if z != 0 {
                    break;
                }
                if WANT_EMPTY {
                    if let Err(e) = sink.push_four_empty() {
                        pos = avail.len() - tail.len();
                        if UTF8 {
                            validate_masked_span(&avail[run..pos], &masked[..masked_len])?;
                        }
                        return Err(e);
                    }
                    word |= 0xFu64 << bits;
                }
                bits += 4;
                tail = rest;
                row += 4;
                if bits == 64 {
                    out.append_word(word, 64);
                    word = 0;
                    bits = 0;
                    pos = avail.len() - tail.len();
                    if UTF8 && pos - run >= EMPTY_UTF8_FLUSH_BYTES {
                        validate_masked_span(&avail[run..pos], &masked[..masked_len])?;
                        run = pos;
                        masked_len = 0;
                    }
                }
            }
            pos = avail.len() - tail.len();
        }
    }
    if bits > 0 {
        out.append_word(word, bits);
    }
    if UTF8 {
        validate_masked_span(&avail[run..pos], &masked[..masked_len])?;
    }
    sink.finish(batch);
    Ok(pos)
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal dispatch specializing non-null walk_plain_empty by predicate polarity and UTF-8"
)]
fn dispatch_empty_non_null<S: EmptyRowSink>(
    source: &mut dyn PlainSource,
    pos: usize,
    rows: usize,
    want_empty: bool,
    utf8: bool,
    sink: S,
    batch: &mut Batch,
    out: &mut BitBuilder,
) -> Result<usize> {
    match (want_empty, utf8) {
        (false, true) => {
            walk_plain_empty_non_null::<false, true, S>(source, pos, rows, sink, batch, out)
        }
        (true, true) => {
            walk_plain_empty_non_null::<true, true, S>(source, pos, rows, sink, batch, out)
        }
        (false, false) => {
            walk_plain_empty_non_null::<false, false, S>(source, pos, rows, sink, batch, out)
        }
        (true, false) => {
            walk_plain_empty_non_null::<true, false, S>(source, pos, rows, sink, batch, out)
        }
    }
}

/// Specialized non-null `= ''` / `<> ''` zero-copy walker backed by
/// [`PlainSectionWriter`], writing directly into reserved `Vec<u128>` spare
/// capacity and committing only after `PlainSectionWriter` validates UTF-8.
#[inline(never)]
fn walk_plain_empty_section<const WANT_EMPTY: bool>(
    sec: &mut PlainSectionWriter<'_>,
    rows: usize,
    out: &mut BitBuilder,
) -> Result<(usize, usize)> {
    let mut word = 0u64;
    let mut bits = 0usize;
    let mut row = 0usize;
    while row < rows {
        let is_empty = sec.next_frame()?;
        if is_empty == WANT_EMPTY {
            if WANT_EMPTY {
                sec.emit_empty();
            } else {
                sec.emit_current();
            }
            word |= 1u64 << bits;
        }
        bits += 1;
        row += 1;
        if bits == 64 {
            out.append_word(word, 64);
            word = 0;
            bits = 0;
            sec.maybe_flush_utf8()?;
        }
        if is_empty {
            while bits <= 60 && rows - row >= 4 && sec.try_four_empty(WANT_EMPTY) {
                if WANT_EMPTY {
                    word |= 0xFu64 << bits;
                }
                bits += 4;
                row += 4;
                if bits == 64 {
                    out.append_word(word, 64);
                    word = 0;
                    bits = 0;
                    sec.maybe_flush_utf8()?;
                }
            }
        }
    }
    if bits > 0 {
        out.append_word(word, bits);
    }
    Ok((sec.pos(), sec.written()))
}

#[cold]
#[inline(never)]
fn walk_refill_general<'d>(
    cursor: &mut PlainFrameCursor<'_, dyn PlainSource + 'd>,
    run: usize,
    pos: usize,
    utf8: bool,
) -> Result<(usize, PlainFrame)> {
    walk_refill_masked(cursor, run, pos, &[], utf8)
}

trait GeneralEmptySink {
    fn push_null(&mut self, batch: &mut Batch) -> Result<()>;
    fn push_empty(&mut self, batch: &mut Batch) -> Result<()>;
    fn push_value(
        &mut self,
        data: &[u8],
        start: usize,
        len: usize,
        batch: &mut Batch,
    ) -> Result<()>;
}

struct NoGeneralSink;

impl GeneralEmptySink for NoGeneralSink {
    #[inline(always)]
    fn push_null(&mut self, _batch: &mut Batch) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self, _batch: &mut Batch) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn push_value(
        &mut self,
        _data: &[u8],
        _start: usize,
        _len: usize,
        _batch: &mut Batch,
    ) -> Result<()> {
        Ok(())
    }
}

struct PageEmptyOnlyGeneralSink<'a, 'p> {
    writer: &'a mut PageViewWriter<'p>,
}

impl GeneralEmptySink for PageEmptyOnlyGeneralSink<'_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        self.writer.push_null()?;
        batch.null(1);
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self, batch: &mut Batch) -> Result<()> {
        self.writer.push_empty()?;
        batch.valid(1);
        Ok(())
    }

    #[inline(always)]
    fn push_value(
        &mut self,
        _data: &[u8],
        _start: usize,
        _len: usize,
        _batch: &mut Batch,
    ) -> Result<()> {
        unreachable!("PageEmptyOnlyGeneralSink only handles want_empty = true")
    }
}

struct BinaryPageGeneralSink<'a, 'p> {
    writer: &'a mut PageViewWriter<'p>,
}

impl GeneralEmptySink for BinaryPageGeneralSink<'_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        self.writer.push_null()?;
        batch.null(1);
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self, batch: &mut Batch) -> Result<()> {
        self.writer.push_empty()?;
        batch.valid(1);
        Ok(())
    }

    #[inline(always)]
    fn push_value(
        &mut self,
        data: &[u8],
        start: usize,
        len: usize,
        batch: &mut Batch,
    ) -> Result<()> {
        self.writer.push_binary_slice(data, start, len)?;
        batch.valid(1);
        Ok(())
    }
}

struct StagedPageGeneralSink<'a, 'w, 'p> {
    staged: &'a mut Utf8PageViewWriter<'w, 'p>,
}

impl GeneralEmptySink for StagedPageGeneralSink<'_, '_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        self.staged.push_null()?;
        batch.null(1);
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self, batch: &mut Batch) -> Result<()> {
        self.staged.push_empty()?;
        batch.valid(1);
        Ok(())
    }

    #[inline(always)]
    fn push_value(
        &mut self,
        data: &[u8],
        start: usize,
        len: usize,
        batch: &mut Batch,
    ) -> Result<()> {
        self.staged.push_page_slice(data, start, len)?;
        batch.valid(1);
        Ok(())
    }
}

struct EmptyOnlyDirectPackGeneralSink<'a, 'b> {
    dp: &'a mut DirectPackWriter<'b>,
}

impl GeneralEmptySink for EmptyOnlyDirectPackGeneralSink<'_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        self.dp.push_null()?;
        batch.null(1);
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self, batch: &mut Batch) -> Result<()> {
        self.dp.push_empty()?;
        batch.valid(1);
        Ok(())
    }

    #[inline(always)]
    fn push_value(
        &mut self,
        _data: &[u8],
        _start: usize,
        _len: usize,
        _batch: &mut Batch,
    ) -> Result<()> {
        unreachable!("EmptyOnlyDirectPackGeneralSink only handles want_empty = true")
    }
}

struct BinaryDirectPackGeneralSink<'a, 'b> {
    dp: &'a mut DirectPackWriter<'b>,
    est: usize,
}

impl GeneralEmptySink for BinaryDirectPackGeneralSink<'_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        self.dp.push_null()?;
        batch.null(1);
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self, batch: &mut Batch) -> Result<()> {
        self.dp.push_empty()?;
        batch.valid(1);
        Ok(())
    }

    #[inline(always)]
    fn push_value(
        &mut self,
        data: &[u8],
        start: usize,
        len: usize,
        batch: &mut Batch,
    ) -> Result<()> {
        self.dp
            .push_binary(&data[start..start + len], self.est.max(len))?;
        batch.valid(1);
        Ok(())
    }
}

struct StagedDirectPackGeneralSink<'a, 'b> {
    sink: &'a mut Utf8StagedSink<'b>,
    est: usize,
}

impl GeneralEmptySink for StagedDirectPackGeneralSink<'_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        self.sink.push_null()?;
        batch.null(1);
        Ok(())
    }

    #[inline(always)]
    fn push_empty(&mut self, batch: &mut Batch) -> Result<()> {
        self.sink.push_empty()?;
        batch.valid(1);
        Ok(())
    }

    #[inline(always)]
    fn push_value(
        &mut self,
        data: &[u8],
        start: usize,
        len: usize,
        batch: &mut Batch,
    ) -> Result<()> {
        self.sink
            .push_direct_pack(&data[start..start + len], self.est.max(len))?;
        batch.valid(1);
        Ok(())
    }
}

/// General nullable/fallback `= ''` / `<> ''` `PLAIN` walker validating raw
/// bytes in bulk via SIMD `validate_run` (zero per-value scalar UTF-8 passes).
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal nullable empty-string walker reusing caller source, validity, and sink"
)]
fn walk_plain_empty_general<S: GeneralEmptySink>(
    source: &mut dyn PlainSource,
    mut pos: usize,
    rows: usize,
    valid: Option<&[u8]>,
    want_empty: bool,
    null_allowed: bool,
    utf8: bool,
    mut sink: S,
    batch: &mut Batch,
    out: &mut BitBuilder,
) -> Result<usize> {
    let mut cursor = PlainFrameCursor::new(source, pos);
    let mut avail = cursor.avail();
    let mut run = pos;
    let mut word = 0u64;
    let mut bits = 0usize;
    let mut row = 0usize;
    while row < rows {
        if valid.is_some_and(|v| (v[row / 8] >> (row % 8)) & 1 == 0) {
            if null_allowed {
                if let Err(e) = sink.push_null(batch) {
                    if utf8 && !validate_run(&avail[run..pos]) {
                        return Err(invalid_utf8());
                    }
                    return Err(e);
                }
                word |= 1u64 << bits;
            }
            bits += 1;
            row += 1;
        } else if valid.is_none()
            && bits <= 60
            && rows - row >= 4
            && let Some(&block) = avail.get(pos..).and_then(<[u8]>::first_chunk::<16>)
            && u128::from_le_bytes(block) == 0
        {
            if want_empty {
                for j in 0..4 {
                    if let Err(e) = sink.push_empty(batch) {
                        if utf8 && !validate_run(&avail[run..pos + 4 * j]) {
                            return Err(invalid_utf8());
                        }
                        return Err(e);
                    }
                }
                word |= 0xFu64 << bits;
            }
            bits += 4;
            pos += 16;
            row += 4;
        } else {
            let frame = match try_read_frame(avail, pos) {
                Some(frame) => frame,
                None => {
                    let (new_run, frame) = walk_refill_general(&mut cursor, run, pos, utf8)?;
                    run = new_run;
                    avail = cursor.avail();
                    frame
                }
            };
            if utf8 && frame.len() & 0x8080_8080 != 0 {
                if !validate_run(&avail[run..pos]) {
                    return Err(invalid_utf8());
                }
                run = frame.start();
            }
            pos = frame.end();
            let ok = (frame.len() == 0) == want_empty;
            if ok {
                let res = if want_empty {
                    sink.push_empty(batch)
                } else {
                    sink.push_value(avail, frame.start(), frame.len() as usize, batch)
                };
                if let Err(e) = res {
                    if utf8 && !validate_run(&avail[run..pos]) {
                        return Err(invalid_utf8());
                    }
                    return Err(e);
                }
                word |= 1u64 << bits;
            }
            bits += 1;
            row += 1;
        }
        if bits == 64 {
            out.append_word(word, 64);
            word = 0;
            bits = 0;
        }
    }
    if bits > 0 {
        out.append_word(word, bits);
    }
    if utf8 && !validate_run(&avail[run..pos]) {
        return Err(invalid_utf8());
    }
    Ok(pos)
}

impl Views {
    /// Runs the `= ''` / `<> ''` walker without emitting views.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal dispatch reusing caller source, validity, batch, and output mask"
    )]
    pub(crate) fn walk_plain_empty_none(
        source: &mut dyn PlainSource,
        pos: usize,
        rows: usize,
        valid: Option<&[u8]>,
        want_empty: bool,
        null_allowed: bool,
        utf8: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize> {
        if valid.is_none() {
            dispatch_empty_non_null(source, pos, rows, want_empty, utf8, NoSink, batch, out)
        } else {
            walk_plain_empty_general(
                source,
                pos,
                rows,
                valid,
                want_empty,
                null_allowed,
                utf8,
                NoGeneralSink,
                batch,
                out,
            )
        }
    }

    /// Runs the `= ''` / `<> ''` walker emitting zero-copy page views through
    /// a scoped [`PageViewWriter`].
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal dispatch reusing caller source, validity, page writer, batch, and output mask"
    )]
    pub(crate) fn walk_plain_empty_zero_copy(
        writer: &mut PageViewWriter<'_>,
        source: &mut dyn PlainSource,
        pos: usize,
        rows: usize,
        valid: Option<&[u8]>,
        want_empty: bool,
        null_allowed: bool,
        utf8: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize> {
        let utf8 = utf8 || writer.is_utf8();
        if valid.is_none()
            && source.is_complete()
            && let Some(res) = writer.with_plain_section(source.avail(), pos, rows, utf8, |sec| {
                if want_empty {
                    walk_plain_empty_section::<true>(sec, rows, out)
                } else {
                    walk_plain_empty_section::<false>(sec, rows, out)
                }
            })
        {
            let (end, written) = res?;
            if written > 0 {
                batch.valid(written);
            }
            return Ok(end);
        }
        let start_len = writer.len();
        let res = if want_empty {
            walk_plain_empty_general(
                source,
                pos,
                rows,
                valid,
                true,
                null_allowed,
                utf8,
                PageEmptyOnlyGeneralSink { writer },
                batch,
                out,
            )
        } else if writer.is_utf8() {
            // Rejected non-null rows are empty (`""`), so `with_staged`
            // validates every non-empty byte in bulk SIMD with UTF-8 error
            // precedence and atomic rollback.
            writer.with_staged(|staged| {
                walk_plain_empty_general(
                    source,
                    pos,
                    rows,
                    valid,
                    false,
                    null_allowed,
                    false,
                    StagedPageGeneralSink { staged },
                    batch,
                    out,
                )
            })
        } else {
            walk_plain_empty_general(
                source,
                pos,
                rows,
                valid,
                false,
                null_allowed,
                utf8,
                BinaryPageGeneralSink { writer },
                batch,
                out,
            )
        };
        if res.is_err() {
            writer.truncate_to(start_len);
        }
        res
    }

    /// Runs the `= ''` / `<> ''` walker packing surviving `> 12B` strings
    /// directly through a [`DirectPackWriter`].
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal dispatch reusing caller source, validity, arena estimate, batch, and output mask"
    )]
    pub(crate) fn walk_plain_empty_direct_pack_writer(
        dp: &mut DirectPackWriter<'_>,
        source: &mut dyn PlainSource,
        pos: usize,
        rows: usize,
        valid: Option<&[u8]>,
        want_empty: bool,
        null_allowed: bool,
        utf8: bool,
        est: usize,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize> {
        let utf8 = utf8 || dp.is_utf8();
        let start_len = dp.len();
        let res = if want_empty {
            if valid.is_none() {
                dispatch_empty_non_null(
                    source,
                    pos,
                    rows,
                    true,
                    utf8,
                    EmptyOnlyDirectPackSink { dp, written: 0 },
                    batch,
                    out,
                )
            } else {
                walk_plain_empty_general(
                    source,
                    pos,
                    rows,
                    valid,
                    true,
                    null_allowed,
                    utf8,
                    EmptyOnlyDirectPackGeneralSink { dp },
                    batch,
                    out,
                )
            }
        } else if dp.is_utf8() {
            // Rejected non-null rows are empty (`""`), so `dp.with_staged`
            // validates every non-empty payload in bulk SIMD (Conditional-NUL
            // in `packed` + `StagedUtf8` for non-ASCII inline) with UTF-8
            // error precedence and atomic rollback.
            dp.with_staged(|sink| {
                if valid.is_none() {
                    dispatch_empty_non_null(
                        source,
                        pos,
                        rows,
                        false,
                        false,
                        StagedDirectPackSink {
                            sink,
                            est,
                            written: 0,
                        },
                        batch,
                        out,
                    )
                } else {
                    walk_plain_empty_general(
                        source,
                        pos,
                        rows,
                        valid,
                        false,
                        null_allowed,
                        false,
                        StagedDirectPackGeneralSink { sink, est },
                        batch,
                        out,
                    )
                }
            })
        } else if valid.is_none() {
            dispatch_empty_non_null(
                source,
                pos,
                rows,
                false,
                utf8,
                BinaryDirectPackSink {
                    dp,
                    est,
                    written: 0,
                },
                batch,
                out,
            )
        } else {
            walk_plain_empty_general(
                source,
                pos,
                rows,
                valid,
                false,
                null_allowed,
                utf8,
                BinaryDirectPackGeneralSink { dp, est },
                batch,
                out,
            )
        };
        if res.is_err() {
            dp.truncate_to(start_len);
        }
        res
    }

    /// Runs the `= ''` / `<> ''` walker packing surviving `> 12B` strings
    /// directly into `self`.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal dispatch reusing caller source, validity, arena estimate, batch, and output mask"
    )]
    pub(crate) fn walk_plain_empty_direct_pack(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        rows: usize,
        valid: Option<&[u8]>,
        want_empty: bool,
        null_allowed: bool,
        utf8: bool,
        est: usize,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize> {
        assert!(!self.utf8.is_replace());
        let mut dp = self.direct_pack_writer();
        Self::walk_plain_empty_direct_pack_writer(
            &mut dp,
            source,
            pos,
            rows,
            valid,
            want_empty,
            null_allowed,
            utf8,
            est,
            batch,
            out,
        )
    }
}
