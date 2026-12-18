//! `Views`-specific selective `PLAIN` byte-array sinks (`DirectPack` and
//! `ZeroCopy`) built on [`super::super::select`].

use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBuilder;
use par1_kernel::levels::BoundLevel;

use super::super::plain_source::{
    FrameEof, PlainFrameCursor, PlainSource, SliceSource, plain_eof_error, try_read_frame,
};
use super::super::select::{
    PlainSelectSink, PlainValueSink, select_plain_values, select_plain_with_sink,
};
use super::writers::{DirectPackWriter, PageViewWriter, Utf8PageSectionWriter, Utf8StagedSink};
use crate::selection::MaskSlice;
use crate::value::{Batch, DictEmit};

struct DirectPackSink<'a, 'b, 'c> {
    writer: &'a mut Utf8StagedSink<'b, 'c>,
    est: usize,
}

impl PlainValueSink for DirectPackSink<'_, '_, '_> {
    #[inline]
    fn emit_valid_run<S: PlainSource>(
        &mut self,
        source: &mut S,
        pos: &mut usize,
        count: usize,
    ) -> Result<Option<usize>> {
        const BULK_RUN_THRESHOLD: usize = 8;
        if count >= BULK_RUN_THRESHOLD && source.is_complete() {
            let input = source.avail().get(*pos..).unwrap_or_default();
            let consumed = self.writer.decode_plain_run(input, count, self.est)?;
            *pos += consumed;
            return Ok(None);
        }
        let mut p = *pos;
        let mut cursor = PlainFrameCursor::new(source, p);
        let mut avail = cursor.avail();
        for _ in 0..count {
            let frame = match try_read_frame(avail, p) {
                Some(frame) => frame,
                None => {
                    let frame = cursor.refill_at(p, |_, kind, _| plain_eof_error(kind))?;
                    avail = cursor.avail();
                    frame
                }
            };
            let slice = &avail[frame.start()..frame.end()];
            self.writer
                .push_direct_pack(slice, self.est.max(slice.len()))?;
            p = frame.end();
        }
        *pos = p;
        Ok(None)
    }

    #[inline]
    fn emit_valid_one<S: PlainSource>(
        &mut self,
        source: &mut S,
        pos: &mut usize,
    ) -> Result<DictEmit> {
        let mut cursor = PlainFrameCursor::new(source, *pos);
        let frame = cursor.frame_at(*pos, |_, kind, _| plain_eof_error(kind))?;
        let slice = &cursor.avail()[frame.start()..frame.end()];
        self.writer
            .push_direct_pack(slice, self.est.max(slice.len()))?;
        *pos = frame.end();
        Ok(DictEmit::Continue)
    }
}

impl PlainSelectSink for DirectPackSink<'_, '_, '_> {
    #[inline]
    fn emit_null_run(&mut self, count: usize) -> Result<Option<usize>> {
        self.writer.push_nulls(count)?;
        Ok(None)
    }

    #[inline]
    fn emit_null(&mut self) -> Result<DictEmit> {
        self.writer.push_null()?;
        Ok(DictEmit::Continue)
    }
}

/// Run-driven `DirectPack` selective decoder over any [`PlainSource`] using
/// Conditional-NUL Boundary Isolation bulk UTF-8 validation owned by
/// [`DirectPackWriter::with_staged`]. Retained for streaming decompression
/// scans.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "run-driven DirectPack PLAIN selective decode reusing caller state"
)]
pub(super) fn select_plain_views_direct_pack_from<S: PlainSource>(
    nullable: bool,
    levels: &mut BoundLevel<'_>,
    source: &mut S,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBuilder,
    batch: &mut Batch,
    dp: &mut DirectPackWriter<'_>,
    est: usize,
) -> Result<usize> {
    dp.with_staged(|writer| {
        let mut sink = DirectPackSink { writer, est };
        select_plain_with_sink::<S, _, false>(
            nullable, levels, source, pos, sel, scratch, batch, &mut sink,
        )
    })
}

/// Value-space `DirectPack` selective decoder over a materialized `PLAIN` page
/// slice, returning the number of decoded selected values.
#[inline]
pub(super) fn select_plain_views_direct_pack_values(
    data: &[u8],
    pos: &mut usize,
    vals: &MaskSlice<'_>,
    dp: &mut DirectPackWriter<'_>,
    est: usize,
) -> Result<usize> {
    let mut source = SliceSource::new(data);
    dp.with_staged(|writer| {
        let mut sink = DirectPackSink { writer, est };
        select_plain_values::<_, _, false>(&mut source, pos, vals, &mut sink)
    })
}

#[cold]
#[inline(never)]
fn slice_frame_eof(avail_len: usize, pos: usize) -> ParquetError {
    plain_eof_error(if avail_len.saturating_sub(pos) < 4 {
        FrameEof::Prefix
    } else {
        FrameEof::Value
    })
}

struct ZeroCopySink<'a, 'b, 'c> {
    writer: &'a mut Utf8PageSectionWriter<'b, 'c>,
}

impl PlainValueSink for ZeroCopySink<'_, '_, '_> {
    #[inline]
    fn emit_valid_run<S: PlainSource>(
        &mut self,
        source: &mut S,
        pos: &mut usize,
        count: usize,
    ) -> Result<Option<usize>> {
        const BULK_RUN_THRESHOLD: usize = 8;
        if count >= BULK_RUN_THRESHOLD {
            self.writer.decode_plain_run(pos, count)?;
        } else {
            let avail = source.avail();
            let mut p = *pos;
            for _ in 0..count {
                let Some(frame) = try_read_frame(avail, p) else {
                    return Err(slice_frame_eof(avail.len(), p));
                };
                self.writer
                    .push_entry(frame.start(), frame.len() as usize)?;
                p = frame.end();
            }
            *pos = p;
        }
        Ok(None)
    }

    #[inline]
    fn emit_valid_one<S: PlainSource>(
        &mut self,
        source: &mut S,
        pos: &mut usize,
    ) -> Result<DictEmit> {
        let avail = source.avail();
        let Some(frame) = try_read_frame(avail, *pos) else {
            return Err(slice_frame_eof(avail.len(), *pos));
        };
        self.writer
            .push_entry(frame.start(), frame.len() as usize)?;
        *pos = frame.end();
        Ok(DictEmit::Continue)
    }
}

/// Value-space zero-copy selective view decoder over a materialized `PLAIN`
/// page slice, using bulk [`Utf8PageSectionWriter::decode_plain_run`] on runs
/// of length `>= 8` and staging scattered non-ASCII values inside
/// [`PageViewWriter::with_staged_section`].
#[inline]
pub(super) fn select_plain_views_zero_copy_values(
    data: &[u8],
    pos: &mut usize,
    vals: &MaskSlice<'_>,
    page_writer: &mut PageViewWriter<'_>,
) -> Result<usize> {
    let mut source = SliceSource::new(data);
    page_writer.with_staged_section(data, |writer| {
        let mut sink = ZeroCopySink { writer };
        select_plain_values::<_, _, false>(&mut source, pos, vals, &mut sink)
    })
}
