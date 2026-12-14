//! Selective byte-array page scanners for `PLAIN` and `DELTA` encodings.
//!
//! Walks only the selected runs of a [`MaskSlice`] over either a materialized
//! `SliceSource` or a streaming `StreamSource`, skipping unselected gaps
//! without decoding or UTF-8-checking rejected strings. All `PLAIN` output
//! modes (`DirectPack`, `ZeroCopy`, and byte-bounded `Offsets`) share one
//! monomorphized `PlainSelectSink` driver (`CAN_STOP` compiles away level
//! snapshotting on non-stopping sinks).
//!
//! For strict UTF-8 columns, contiguous selected runs validate in bulk via
//! Conditional-NUL boundary isolation while scattered short runs stage into an
//! L1-resident [`StagedUtf8`] scratch buffer before calling SIMD validation.

use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::bitpack::{low_bits, read_u64_le};
use par1_kernel::levels::LevelDecoder;
use par1_kernel::plain::decode_bytes::{decode_views_available, view_of};

use super::plain_source::{PlainSource, SliceSource};
use super::utf8_run::StagedUtf8;
use super::views::Views;
use crate::selection::MaskSlice;
use crate::value::{Batch, ByteValues, DictEmit};

#[cold]
#[inline(never)]
fn plain_eof_prefix() -> ParquetError {
    ParquetError::EOF("PLAIN byte array truncated in length prefix".to_string())
}

#[cold]
#[inline(never)]
fn plain_eof_value() -> ParquetError {
    ParquetError::EOF("PLAIN byte array value extends past end of page".to_string())
}

#[cold]
#[inline(never)]
fn ensure_plain_slow(source: &mut dyn PlainSource, need: usize, is_prefix: bool) -> Result<()> {
    if source.ensure(need)? {
        Ok(())
    } else if is_prefix {
        Err(plain_eof_prefix())
    } else {
        Err(plain_eof_value())
    }
}

/// Reads the next PLAIN `(val_start, val_end)` byte range starting at `p`,
/// ensuring bytes exist in `source`.
#[inline]
fn next_plain_range(source: &mut dyn PlainSource, p: usize) -> Result<(usize, usize)> {
    let val_start = p.checked_add(4).ok_or_else(plain_eof_prefix)?;
    let mut avail = source.avail();
    if val_start > avail.len() {
        ensure_plain_slow(source, val_start, true)?;
        avail = source.avail();
    }
    let len = u32::from_le_bytes([avail[p], avail[p + 1], avail[p + 2], avail[p + 3]]) as usize;
    let val_end = val_start.checked_add(len).ok_or_else(plain_eof_value)?;
    if val_end > avail.len() {
        ensure_plain_slow(source, val_end, false)?;
    }
    Ok((val_start, val_end))
}

/// Skips `gap` unselected rows in `levels` and `source`.
#[inline]
fn skip_gap(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut dyn PlainSource,
    pos: &mut usize,
    gap: usize,
) -> Result<()> {
    if gap == 0 {
        return Ok(());
    }
    let skip_vals = if nullable {
        levels.count_max(gap)?
    } else {
        gap
    };
    if skip_vals > 0 {
        source.skip_values(pos, skip_vals)?;
    }
    Ok(())
}

/// Rewinds `levels` to `saved` advanced by `advance` rows after an early stop.
#[inline]
fn rewind_levels<'a>(
    levels: &mut LevelDecoder<'a>,
    saved: Option<LevelDecoder<'a>>,
    advance: usize,
) -> Result<()> {
    if let Some(mut lv) = saved {
        if advance > 0 {
            lv.skip(advance)?;
        }
        *levels = lv;
    }
    Ok(())
}

/// Output sink driven by [`select_plain_with_sink`].
trait PlainSelectSink {
    /// Whether the sink may return early with `Some(stop_at)` or [`DictEmit::Stop`].
    fn can_stop(&self) -> bool;

    /// Emits `count` consecutive valid rows, returning `Some(k)` if stopped at
    /// row `k < count` (only possible when [`Self::can_stop`] is true).
    fn emit_valid_run(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
        count: usize,
        batch: &mut Batch,
    ) -> Result<Option<usize>>;

    /// Emits `count` consecutive null rows, returning `Some(k)` if stopped at
    /// row `k < count` (only possible when [`Self::can_stop`] is true).
    fn emit_null_run(&mut self, count: usize, batch: &mut Batch) -> Result<Option<usize>>;

    /// Emits one null row in a mixed-validity 64-row chunk.
    fn emit_null(&mut self) -> Result<DictEmit>;

    /// Emits one valid row from `source` at `*pos` in a mixed-validity chunk.
    fn emit_valid_one(&mut self, source: &mut dyn PlainSource, pos: &mut usize)
    -> Result<DictEmit>;
}

/// Shared run-driven `PLAIN` `BYTE_ARRAY` selective scan over erased
/// [`PlainSource`] and [`PlainSelectSink`] implementations.
#[inline(never)]
#[expect(clippy::too_many_arguments, reason = "shared selective scan state")]
fn select_plain_with_sink(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut dyn PlainSource,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    sink: &mut dyn PlainSelectSink,
) -> Result<usize> {
    let total = sel.len();
    let can_stop = sink.can_stop();
    let mut row_pos = 0usize;

    for run in sel.runs_in(0, total) {
        if run.start > row_pos {
            skip_gap(nullable, levels, source, pos, run.start - row_pos)?;
        }
        let run_len = run.end - run.start;
        if !nullable {
            if let Some(stop_at) = sink.emit_valid_run(source, pos, run_len, batch)? {
                return Ok(run.start + stop_at);
            }
            row_pos = run.end;
            continue;
        }

        let mut run_row = run.start;
        while run_row < run.end {
            let rem = run.end - run_row;
            let saved_levels = can_stop.then(|| levels.clone());
            let all_valid = levels.skip_max_runs(rem)?;
            if all_valid > 0 {
                if let Some(stop_at) = sink.emit_valid_run(source, pos, all_valid, batch)? {
                    rewind_levels(levels, saved_levels, stop_at)?;
                    return Ok(run_row + stop_at);
                }
                run_row += all_valid;
                continue;
            }

            let chunk_rows = rem.min(64);
            scratch.truncate(0);
            let nulls = levels.decode_validity(chunk_rows, scratch)?;
            if nulls == chunk_rows {
                if let Some(stop_at) = sink.emit_null_run(chunk_rows, batch)? {
                    rewind_levels(levels, saved_levels, stop_at)?;
                    return Ok(run_row + stop_at);
                }
                run_row += chunk_rows;
                continue;
            }
            if nulls == 0 {
                if let Some(stop_at) = sink.emit_valid_run(source, pos, chunk_rows, batch)? {
                    rewind_levels(levels, saved_levels, stop_at)?;
                    return Ok(run_row + stop_at);
                }
                run_row += chunk_rows;
                continue;
            }

            let v_word = read_u64_le(scratch.as_slice(), 0) & low_bits(chunk_rows as u32);
            if can_stop {
                let mut out_valid_word = 0u64;
                let mut out_count = 0usize;
                let mut stopped_at: Option<usize> = None;
                for i in 0..chunk_rows {
                    if ((v_word >> i) & 1) == 0 {
                        if matches!(sink.emit_null()?, DictEmit::Stop) {
                            stopped_at = Some(i);
                            break;
                        }
                        out_count += 1;
                    } else {
                        match sink.emit_valid_one(source, pos)? {
                            DictEmit::Continue => {
                                out_valid_word |= 1u64 << out_count;
                                out_count += 1;
                            }
                            DictEmit::Stop => {
                                stopped_at = Some(i);
                                break;
                            }
                        }
                    }
                }
                if out_count > 0 {
                    batch.append_word(out_valid_word, out_count);
                }
                if let Some(stop_bit) = stopped_at {
                    rewind_levels(levels, saved_levels, stop_bit)?;
                    return Ok(run_row + stop_bit);
                }
            } else {
                for i in 0..chunk_rows {
                    if ((v_word >> i) & 1) == 0 {
                        let _ = sink.emit_null()?;
                    } else {
                        let _ = sink.emit_valid_one(source, pos)?;
                    }
                }
                batch.append_word(v_word, chunk_rows);
            }
            run_row += chunk_rows;
        }
        row_pos = run.end;
    }

    if row_pos < total {
        skip_gap(nullable, levels, source, pos, total - row_pos)?;
    }
    Ok(total)
}

type PlainEmitFn<'a> = &'a mut dyn FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>;
type DeltaEmitFn<'a> = &'a mut dyn FnMut(Option<(Option<usize>, &[u8])>) -> Result<DictEmit>;

struct EmitSink<'a> {
    validate_utf8: bool,
    staged: &'a mut StagedUtf8,
    emit: PlainEmitFn<'a>,
}

impl PlainSelectSink for EmitSink<'_> {
    fn can_stop(&self) -> bool {
        true
    }

    fn emit_valid_run(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
        count: usize,
        batch: &mut Batch,
    ) -> Result<Option<usize>> {
        for i in 0..count {
            if matches!(self.emit_valid_one(source, pos)?, DictEmit::Stop) {
                if i > 0 {
                    batch.valid(i);
                }
                return Ok(Some(i));
            }
        }
        batch.valid(count);
        Ok(None)
    }

    fn emit_null_run(&mut self, count: usize, batch: &mut Batch) -> Result<Option<usize>> {
        for i in 0..count {
            if matches!(self.emit_null()?, DictEmit::Stop) {
                if i > 0 {
                    batch.null(i);
                }
                return Ok(Some(i));
            }
        }
        batch.null(count);
        Ok(None)
    }

    fn emit_null(&mut self) -> Result<DictEmit> {
        (self.emit)(None)
    }

    fn emit_valid_one(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
    ) -> Result<DictEmit> {
        let (val_start, val_end) = next_plain_range(source, *pos)?;
        let avail = source.avail();
        let slice = &avail[val_start..val_end];
        let action = (self.emit)(Some((val_start, slice)))?;
        if matches!(action, DictEmit::Continue) {
            if self.validate_utf8 {
                self.staged.push(slice)?;
            }
            *pos = val_end;
        }
        Ok(action)
    }
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared PLAIN byte-array selective scan reusing chunk scratch"
)]
fn select_plain_bytes_erased(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut dyn PlainSource,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    emit: PlainEmitFn<'_>,
) -> Result<usize> {
    let mut staged = StagedUtf8::new();
    let mut sink = EmitSink {
        validate_utf8,
        staged: &mut staged,
        emit,
    };
    let result = select_plain_with_sink(
        nullable, levels, source, pos, sel, scratch, batch, &mut sink,
    );
    // A later framing, level, decompression, or emit error cannot hide an
    // earlier invalid UTF-8 value.
    if validate_utf8 {
        staged.flush()?;
    }
    result
}

/// `PLAIN` `BYTE_ARRAY` selective scan over any [`PlainSource`]:
/// - Iterates selected runs directly via [`MaskSlice::runs_in`], skipping
///   unselected gaps via [`PlainSource::skip_values`] without touching or
///   validating skipped rows.
/// - Invokes `emit` only for selected rows and rewinds `levels` on
///   [`DictEmit::Stop`].
/// - Stages scattered non-ASCII accepted values in [`StagedUtf8`] with
///   Conditional-NUL Boundary Isolation and flushes before returning any
///   framing, level, decompression, or emit error.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "shared PLAIN byte-array selective scan reusing chunk scratch"
)]
pub(super) fn select_plain_bytes_from<S: PlainSource>(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut S,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    mut emit: impl FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    select_plain_bytes_erased(
        nullable,
        validate_utf8,
        levels,
        source,
        pos,
        sel,
        scratch,
        batch,
        &mut emit,
    )
}

/// `PLAIN` `BYTE_ARRAY` selective scan over a materialized page slice.
#[expect(
    clippy::too_many_arguments,
    reason = "shared PLAIN byte-array selective scan reusing chunk scratch"
)]
pub(super) fn select_plain_bytes(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    data: &[u8],
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    emit: impl FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    let mut source = SliceSource::new(data);
    select_plain_bytes_from(
        nullable,
        validate_utf8,
        levels,
        &mut source,
        pos,
        sel,
        scratch,
        batch,
        emit,
    )
}

struct DirectPackSink<'a> {
    validate_utf8: bool,
    views: &'a mut Views,
    est: usize,
    packed_mark: &'a mut usize,
    staged_inline: &'a mut StagedUtf8,
}

impl PlainSelectSink for DirectPackSink<'_> {
    fn can_stop(&self) -> bool {
        false
    }

    fn emit_valid_run(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
        count: usize,
        batch: &mut Batch,
    ) -> Result<Option<usize>> {
        const BULK_RUN_THRESHOLD: usize = 8;
        if count >= BULK_RUN_THRESHOLD && source.is_complete() {
            if self.validate_utf8 {
                self.staged_inline.flush()?;
                self.views.flush_packed_utf8(self.packed_mark)?;
            }
            let input = source.avail().get(*pos..).unwrap_or_default();
            let consumed = self
                .views
                .decode_plain_direct_pack_slice(input, count, self.est)?;
            *pos += consumed;
            *self.packed_mark = self.views.packed_len();
            batch.valid(count);
            return Ok(None);
        }
        for _ in 0..count {
            let _ = self.emit_valid_one(source, pos)?;
        }
        batch.valid(count);
        Ok(None)
    }

    fn emit_null_run(&mut self, count: usize, batch: &mut Batch) -> Result<Option<usize>> {
        self.views.push_null_views(count)?;
        batch.null(count);
        Ok(None)
    }

    fn emit_null(&mut self) -> Result<DictEmit> {
        self.views.push_null_view()?;
        Ok(DictEmit::Continue)
    }

    fn emit_valid_one(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
    ) -> Result<DictEmit> {
        let (val_start, val_end) = next_plain_range(source, *pos)?;
        let slice = &source.avail()[val_start..val_end];
        self.views.push_direct_pack_isolated(
            slice,
            self.est.max(slice.len()),
            self.validate_utf8,
            self.packed_mark,
            self.staged_inline,
        )?;
        *pos = val_end;
        Ok(DictEmit::Continue)
    }
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "run-driven DirectPack PLAIN selective decode reusing caller state"
)]
fn select_plain_views_direct_pack_erased(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut dyn PlainSource,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    views: &mut Views,
    est: usize,
) -> Result<usize> {
    let validate_utf8 = views.is_utf8();
    let mut packed_mark = views.packed_len();
    let mut staged_inline = StagedUtf8::new();
    let result = {
        let mut sink = DirectPackSink {
            validate_utf8,
            views,
            est,
            packed_mark: &mut packed_mark,
            staged_inline: &mut staged_inline,
        };
        select_plain_with_sink(
            nullable, levels, source, pos, sel, scratch, batch, &mut sink,
        )
    };
    // Flush any pending inline and packed UTF-8 bytes before returning any
    // framing, level, decompression, or arena error so invalid UTF-8 keeps
    // strict precedence.
    if validate_utf8 {
        staged_inline.flush()?;
        views.flush_packed_utf8(&mut packed_mark)?;
    }
    result
}

/// Run-driven `DirectPack` selective decoder over any [`PlainSource`] using
/// Conditional-NUL Boundary Isolation bulk UTF-8 validation directly on
/// `views.packed[packed_mark..]` and [`StagedUtf8`] for non-ASCII inline
/// (`<= 12B`) strings.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "run-driven DirectPack PLAIN selective decode reusing caller state"
)]
pub(crate) fn select_plain_views_direct_pack_from<S: PlainSource>(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut S,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    views: &mut Views,
    est: usize,
) -> Result<usize> {
    select_plain_views_direct_pack_erased(
        nullable, levels, source, pos, sel, scratch, batch, views, est,
    )
}

/// Decodes a dense non-null run of `rem` consecutive views via
/// [`decode_views_available`] directly over `source`.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal bulk zero-copy PLAIN view run decoder"
)]
fn decode_views_run_from(
    source: &mut dyn PlainSource,
    pos: &mut usize,
    mut rem: usize,
    validate_utf8: bool,
    buf_idx: u32,
    offset_of: &dyn Fn(usize) -> usize,
    views_vec: &mut Vec<u128>,
    any_long: &mut bool,
) -> Result<()> {
    while rem > 0 {
        if source.avail().len().saturating_sub(*pos) < 4 {
            let need = pos.checked_add(4).ok_or_else(plain_eof_prefix)?;
            ensure_plain_slow(source, need, true)?;
        }
        let avail = source.avail();
        let decoded = decode_views_available(
            &avail[*pos..],
            rem,
            validate_utf8,
            buf_idx,
            offset_of(*pos),
            views_vec,
        )?;
        *pos += decoded.bytes;
        *any_long |= decoded.any_long;
        rem -= decoded.values;
        if rem == 0 {
            break;
        }
        let abs_need = pos
            .checked_add(decoded.next_needed)
            .ok_or_else(plain_eof_value)?;
        ensure_plain_slow(source, abs_need, decoded.next_needed <= 4)?;
    }
    Ok(())
}

struct ZeroCopySink<'a> {
    validate_utf8: bool,
    buf_idx: u32,
    offset_of: &'a dyn Fn(usize) -> usize,
    views_vec: &'a mut Vec<u128>,
    any_long: &'a mut bool,
    staged: &'a mut StagedUtf8,
}

impl PlainSelectSink for ZeroCopySink<'_> {
    fn can_stop(&self) -> bool {
        false
    }

    fn emit_valid_run(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
        count: usize,
        batch: &mut Batch,
    ) -> Result<Option<usize>> {
        const BULK_RUN_THRESHOLD: usize = 8;
        if count >= BULK_RUN_THRESHOLD {
            if self.validate_utf8 {
                self.staged.flush()?;
            }
            decode_views_run_from(
                source,
                pos,
                count,
                self.validate_utf8,
                self.buf_idx,
                self.offset_of,
                self.views_vec,
                self.any_long,
            )?;
        } else {
            for _ in 0..count {
                let _ = self.emit_valid_one(source, pos)?;
            }
        }
        batch.valid(count);
        Ok(None)
    }

    fn emit_null_run(&mut self, count: usize, batch: &mut Batch) -> Result<Option<usize>> {
        self.views_vec.resize(self.views_vec.len() + count, 0);
        batch.null(count);
        Ok(None)
    }

    fn emit_null(&mut self) -> Result<DictEmit> {
        self.views_vec.push(0);
        Ok(DictEmit::Continue)
    }

    fn emit_valid_one(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
    ) -> Result<DictEmit> {
        let (val_start, val_end) = next_plain_range(source, *pos)?;
        let slice = &source.avail()[val_start..val_end];
        if slice.len() > 12 {
            *self.any_long = true;
            self.views_vec.push(view_of(
                slice,
                self.buf_idx,
                (self.offset_of)(val_start) as u32,
            ));
        } else {
            self.views_vec.push(view_of(slice, 0, 0));
        }
        if self.validate_utf8 {
            self.staged.push(slice)?;
        }
        *pos = val_end;
        Ok(DictEmit::Continue)
    }
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "run-driven ZeroCopy PLAIN selective decode reusing caller state"
)]
fn select_plain_views_zero_copy_erased(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut dyn PlainSource,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    buf_idx: u32,
    offset_of: &dyn Fn(usize) -> usize,
    views_vec: &mut Vec<u128>,
    any_long: &mut bool,
) -> Result<usize> {
    let mut staged = StagedUtf8::new();
    let mut sink = ZeroCopySink {
        validate_utf8,
        buf_idx,
        offset_of,
        views_vec,
        any_long,
        staged: &mut staged,
    };
    let result = select_plain_with_sink(
        nullable, levels, source, pos, sel, scratch, batch, &mut sink,
    );
    if validate_utf8 {
        staged.flush()?;
    }
    result
}

/// Run-driven zero-copy selective view decoder over any [`PlainSource`]:
/// - Invokes bulk [`decode_views_available`] directly on all-valid runs of
///   length `>= 8`.
/// - Stages scattered non-ASCII values across unselected gaps in a 4 KiB
///   L1-resident [`StagedUtf8`] buffer using Conditional-NUL Boundary Isolation.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "run-driven ZeroCopy PLAIN selective decode reusing caller state"
)]
pub(crate) fn select_plain_views_zero_copy_from<S: PlainSource>(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut LevelDecoder<'_>,
    source: &mut S,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    buf_idx: u32,
    offset_of: impl Fn(usize) -> usize,
    views_vec: &mut Vec<u128>,
    any_long: &mut bool,
) -> Result<usize> {
    select_plain_views_zero_copy_erased(
        nullable,
        validate_utf8,
        levels,
        source,
        pos,
        sel,
        scratch,
        batch,
        buf_idx,
        &offset_of,
        views_vec,
        any_long,
    )
}

/// Finds the next set bit in `valid_bits` at or after `from` (`from < len`).
#[inline]
fn next_valid_row(valid_bits: &[u8], nullable: bool, len: usize, from: usize) -> usize {
    if !nullable {
        return from;
    }
    let mut p = from;
    while p < len {
        let byte = valid_bits[p / 8] >> (p % 8);
        if byte != 0 {
            return (p + byte.trailing_zeros() as usize).min(len);
        }
        p = (p / 8 + 1) * 8;
    }
    len
}

/// Selective scan over `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY`:
/// - Skips leading unselected rows via `values.skip`.
/// - Tracks lengths/prefixes up to `last_end` (`len - trailing_zeros`) via a
///   single `each()` pass, skipping UTF-8 validation and output copies on
///   unselected rows.
/// - Skips trailing unselected rows via `values.skip`.
/// - Rewinds `levels` (leaving `values` positioned before the stopped item)
///   if `emit` returns [`DictEmit::Stop`].
#[inline]
pub(super) fn select_delta_bytes(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    values: &mut ByteValues<'_>,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    mut emit: impl FnMut(Option<(Option<usize>, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    select_delta_bytes_erased(nullable, levels, values, sel, scratch, batch, &mut emit)
}

#[inline(never)]
fn select_delta_bytes_erased(
    nullable: bool,
    levels: &mut LevelDecoder<'_>,
    values: &mut ByteValues<'_>,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBufferBuilder,
    batch: &mut Batch,
    emit: DeltaEmitFn<'_>,
) -> Result<usize> {
    let total = sel.len();
    let Some(bounds) = sel.selected_bounds() else {
        let valid = if nullable {
            levels.count_max(total)?
        } else {
            total
        };
        if valid > 0 {
            values.skip(valid)?;
        }
        return Ok(total);
    };
    let lead = bounds.start;
    let last_end = bounds.end;
    let trail = total - last_end;

    if lead > 0 {
        let lv = if nullable {
            levels.count_max(lead)?
        } else {
            lead
        };
        if lv > 0 {
            values.skip(lv)?;
        }
    }

    let active_len = last_end - lead;
    let saved_levels = nullable.then(|| levels.clone());
    let active_valid = if nullable {
        scratch.truncate(0);
        let nulls = levels.decode_validity(active_len, scratch)?;
        active_len - nulls
    } else {
        active_len
    };

    if active_valid == 0 {
        let sel_count = sel.selected();
        for _ in 0..sel_count {
            let _ = emit(None)?;
        }
        batch.null(sel_count);
        if trail > 0 {
            let tv = levels.count_max(trail)?;
            if tv > 0 {
                values.skip(tv)?;
            }
        }
        return Ok(total);
    }

    let valid_bits: &[u8] = if nullable { scratch.as_slice() } else { &[] };
    let mut row_idx = 0usize;
    let mut stop_rel: Option<usize> = None;

    let mut visit = |at_opt: Option<usize>, slice: &[u8]| -> Result<bool> {
        let bit_k = next_valid_row(valid_bits, nullable, active_len, row_idx);
        debug_assert!(bit_k < active_len);
        for r in row_idx..bit_k {
            if sel.bit(lead + r) {
                let _ = emit(None)?;
                batch.push_valid(false);
            }
        }
        if !sel.bit(lead + bit_k) {
            row_idx = bit_k + 1;
            return Ok(true);
        }
        match emit(Some((at_opt, slice)))? {
            DictEmit::Continue => {
                batch.push_valid(true);
                row_idx = bit_k + 1;
                Ok(true)
            }
            DictEmit::Stop => {
                stop_rel = Some(bit_k);
                Ok(false)
            }
        }
    };

    match values {
        ByteValues::Length(d) => {
            d.each(active_valid, |at, v| visit(Some(at), v))?;
        }
        ByteValues::Bytes(d) => {
            d.each(active_valid, |v| visit(None, v))?;
        }
    }

    if let Some(stop_bit) = stop_rel {
        if let Some(mut lv) = saved_levels {
            if stop_bit > 0 {
                lv.skip(stop_bit)?;
            }
            *levels = lv;
        }
        return Ok(lead + stop_bit);
    }

    for r in row_idx..active_len {
        if sel.bit(lead + r) {
            let _ = emit(None)?;
            batch.push_valid(false);
        }
    }
    if trail > 0 {
        let tv = if nullable {
            levels.count_max(trail)?
        } else {
            trail
        };
        if tv > 0 {
            values.skip(tv)?;
        }
    }
    Ok(total)
}
