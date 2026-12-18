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

use par1_format::errors::Result;
use par1_ir::bitmap::BitBuilder;
use par1_kernel::bitpack::{low_bits, read_u64_le};
use par1_kernel::levels::{BoundLevel, Checkpoint};

use super::plain_source::{PlainFrameCursor, PlainSource, SliceSource, plain_eof_error};
use super::utf8_replace::StagedUtf8;
use crate::selection::MaskSlice;
use crate::value::{Batch, ByteValues, DictEmit, nth_set_in_mask};

/// Skips `gap` unselected rows in `levels` and `source`.
#[inline]
fn skip_gap<S: PlainSource>(
    nullable: bool,
    levels: &mut BoundLevel<'_>,
    source: &mut S,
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

/// Checkpoints `levels` only when `CAN_STOP` is enabled, compiling away cursor
/// snapshotting on non-stopping sinks.
#[inline(always)]
fn maybe_checkpoint<const CAN_STOP: bool, T>(
    levels: &mut BoundLevel<'_>,
    f: impl FnOnce(&mut BoundLevel<'_>) -> Result<Checkpoint<T>>,
) -> Result<T> {
    if CAN_STOP {
        levels.checkpoint(f)
    } else {
        match f(levels)? {
            Checkpoint::Keep(v) | Checkpoint::Rewind { value: v, .. } => Ok(v),
        }
    }
}

/// Value-space sink driven by [`select_plain_values`].
pub(super) trait PlainValueSink {
    /// Emits `count` consecutive valid values, returning `Some(k)` if stopped
    /// at value `k < count` (only permitted when driven with `CAN_STOP = true`).
    #[inline]
    fn emit_valid_run<S: PlainSource>(
        &mut self,
        source: &mut S,
        pos: &mut usize,
        count: usize,
    ) -> Result<Option<usize>> {
        for i in 0..count {
            if matches!(self.emit_valid_one(source, pos)?, DictEmit::Stop) {
                return Ok(Some(i));
            }
        }
        Ok(None)
    }

    /// Emits one valid value from `source` at `*pos`.
    fn emit_valid_one<S: PlainSource>(
        &mut self,
        source: &mut S,
        pos: &mut usize,
    ) -> Result<DictEmit>;
}

/// Row-space nullable sink driven by [`select_plain_with_sink`] for streaming
/// page scans (such as `DirectPack` view selection).
pub(super) trait PlainSelectSink: PlainValueSink {
    /// Emits `count` consecutive null rows, returning `Some(k)` if stopped at
    /// row `k < count` (only permitted when driven with `CAN_STOP = true`).
    fn emit_null_run(&mut self, count: usize) -> Result<Option<usize>>;

    /// Emits one null row in a mixed-validity 64-row chunk.
    fn emit_null(&mut self) -> Result<DictEmit>;
}

/// Run-driven value-space `PLAIN` `BYTE_ARRAY` selective scan returning the
/// count of accepted selected values. On early stop (`CAN_STOP = true`), leaves
/// `*pos` immediately before the first unaccepted selected value.
#[inline(never)]
pub(super) fn select_plain_values<S: PlainSource, K: PlainValueSink, const CAN_STOP: bool>(
    source: &mut S,
    pos: &mut usize,
    vals: &MaskSlice<'_>,
    sink: &mut K,
) -> Result<usize> {
    let total = vals.len();
    let mut val_pos = 0usize;
    let mut taken = 0usize;
    for run in vals.runs_in(0, total) {
        if run.start > val_pos {
            source.skip_values(pos, run.start - val_pos)?;
        }
        let run_len = run.end - run.start;
        if let Some(stop_at) = sink.emit_valid_run(source, pos, run_len)? {
            debug_assert!(CAN_STOP, "non-stopping PlainValueSink returned early");
            if CAN_STOP {
                return Ok(taken + stop_at);
            }
        }
        taken += run_len;
        val_pos = run.end;
    }
    if val_pos < total {
        source.skip_values(pos, total - val_pos)?;
    }
    Ok(taken)
}

/// Shared run-driven `PLAIN` `BYTE_ARRAY` selective scan over row-space levels,
/// monomorphized over [`PlainSource`], [`PlainSelectSink`], and `CAN_STOP`.
#[inline(never)]
#[expect(clippy::too_many_arguments, reason = "shared selective scan state")]
pub(super) fn select_plain_with_sink<S: PlainSource, K: PlainSelectSink, const CAN_STOP: bool>(
    nullable: bool,
    levels: &mut BoundLevel<'_>,
    source: &mut S,
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBuilder,
    batch: &mut Batch,
    sink: &mut K,
) -> Result<usize> {
    let total = sel.len();
    if !nullable {
        let taken = select_plain_values::<S, K, CAN_STOP>(source, pos, sel, sink)?;
        if taken > 0 {
            batch.valid(taken);
        }
        if CAN_STOP && taken < sel.selected() {
            return Ok(nth_set_in_mask(sel, taken));
        }
        return Ok(total);
    }

    let mut row_pos = 0usize;
    for run in sel.runs_in(0, total) {
        if run.start > row_pos {
            skip_gap(true, levels, source, pos, run.start - row_pos)?;
        }
        let mut run_row = run.start;
        while run_row < run.end {
            let rem = run.end - run_row;
            let stop_row = maybe_checkpoint::<CAN_STOP, _>(levels, |levels| {
                let all_valid = levels.skip_max_runs(rem)?;
                if all_valid > 0 {
                    if let Some(stop_at) = sink.emit_valid_run(source, pos, all_valid)? {
                        debug_assert!(CAN_STOP, "non-stopping PlainSelectSink returned early");
                        if stop_at > 0 {
                            batch.valid(stop_at);
                        }
                        if CAN_STOP {
                            return Ok(Checkpoint::Rewind {
                                advance: stop_at,
                                value: Some(run_row + stop_at),
                            });
                        }
                    }
                    batch.valid(all_valid);
                    run_row += all_valid;
                    return Ok(Checkpoint::Keep(None));
                }

                let chunk_rows = rem.min(64);
                scratch.truncate(0);
                let nulls = levels.decode_validity(chunk_rows, scratch)?;
                if nulls == chunk_rows {
                    if let Some(stop_at) = sink.emit_null_run(chunk_rows)? {
                        debug_assert!(CAN_STOP, "non-stopping PlainSelectSink returned early");
                        if stop_at > 0 {
                            batch.null(stop_at);
                        }
                        if CAN_STOP {
                            return Ok(Checkpoint::Rewind {
                                advance: stop_at,
                                value: Some(run_row + stop_at),
                            });
                        }
                    }
                    batch.null(chunk_rows);
                    run_row += chunk_rows;
                    return Ok(Checkpoint::Keep(None));
                }
                if nulls == 0 {
                    if let Some(stop_at) = sink.emit_valid_run(source, pos, chunk_rows)? {
                        debug_assert!(CAN_STOP, "non-stopping PlainSelectSink returned early");
                        if stop_at > 0 {
                            batch.valid(stop_at);
                        }
                        if CAN_STOP {
                            return Ok(Checkpoint::Rewind {
                                advance: stop_at,
                                value: Some(run_row + stop_at),
                            });
                        }
                    }
                    batch.valid(chunk_rows);
                    run_row += chunk_rows;
                    return Ok(Checkpoint::Keep(None));
                }

                let v_word = read_u64_le(scratch.as_slice(), 0) & low_bits(chunk_rows as u32);
                if CAN_STOP {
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
                        return Ok(Checkpoint::Rewind {
                            advance: stop_bit,
                            value: Some(run_row + stop_bit),
                        });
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
                Ok(Checkpoint::Keep(None))
            })?;
            if let Some(stopped) = stop_row {
                return Ok(stopped);
            }
        }
        row_pos = run.end;
    }

    if row_pos < total {
        skip_gap(true, levels, source, pos, total - row_pos)?;
    }
    Ok(total)
}

#[inline]
fn emit_plain_value_one<S: PlainSource>(
    validate_utf8: bool,
    staged: &mut StagedUtf8,
    source: &mut S,
    pos: &mut usize,
    mut emit: impl FnMut(usize, &[u8]) -> Result<DictEmit>,
) -> Result<DictEmit> {
    let mut cursor = PlainFrameCursor::new(source, *pos);
    let frame = cursor.frame_at(*pos, |_, kind, _| plain_eof_error(kind))?;
    let slice = &cursor.avail()[frame.start()..frame.end()];
    let action = emit(frame.start(), slice)?;
    if matches!(action, DictEmit::Continue) {
        if validate_utf8 {
            staged.push(slice)?;
        }
        *pos = frame.end();
    }
    Ok(action)
}

struct EmitValueSink<'a, F> {
    validate_utf8: bool,
    staged: &'a mut StagedUtf8,
    emit: F,
}

impl<F: FnMut(usize, &[u8]) -> Result<DictEmit>> PlainValueSink for EmitValueSink<'_, F> {
    #[inline]
    fn emit_valid_one<S: PlainSource>(
        &mut self,
        source: &mut S,
        pos: &mut usize,
    ) -> Result<DictEmit> {
        emit_plain_value_one(self.validate_utf8, self.staged, source, pos, &mut self.emit)
    }
}

/// Value-space `PLAIN` `BYTE_ARRAY` selective scan over a materialized page
/// slice.
///
/// Iterates selected runs in `vals`, skips unselected gaps without validating
/// skipped rows, stages scattered non-ASCII accepted values in [`StagedUtf8`]
/// (flushing before returning any error), and returns the number of accepted
/// selected values with `*pos` left before the stopped value on
/// [`DictEmit::Stop`].
#[inline]
pub(super) fn select_plain_bytes_values(
    validate_utf8: bool,
    data: &[u8],
    pos: &mut usize,
    vals: &MaskSlice<'_>,
    emit: impl FnMut(usize, &[u8]) -> Result<DictEmit>,
) -> Result<usize> {
    let mut source = SliceSource::new(data);
    StagedUtf8::scope(validate_utf8, |staged| {
        let mut sink = EmitValueSink {
            validate_utf8,
            staged,
            emit,
        };
        select_plain_values::<_, _, true>(&mut source, pos, vals, &mut sink)
    })
}

#[cfg(test)]
struct EmitSink<'a, F> {
    validate_utf8: bool,
    staged: &'a mut StagedUtf8,
    emit: F,
}

#[cfg(test)]
impl<F: FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>> PlainValueSink for EmitSink<'_, F> {
    #[inline]
    fn emit_valid_one<S: PlainSource>(
        &mut self,
        source: &mut S,
        pos: &mut usize,
    ) -> Result<DictEmit> {
        emit_plain_value_one(self.validate_utf8, self.staged, source, pos, |at, slice| {
            (self.emit)(Some((at, slice)))
        })
    }
}

#[cfg(test)]
impl<F: FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>> PlainSelectSink for EmitSink<'_, F> {
    #[inline]
    fn emit_null_run(&mut self, count: usize) -> Result<Option<usize>> {
        for i in 0..count {
            if matches!(self.emit_null()?, DictEmit::Stop) {
                return Ok(Some(i));
            }
        }
        Ok(None)
    }

    #[inline]
    fn emit_null(&mut self) -> Result<DictEmit> {
        (self.emit)(None)
    }
}

/// Row-space `PLAIN` `BYTE_ARRAY` selective scan over a materialized page slice
/// for unit tests exercising [`select_plain_with_sink`] directly.
#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared PLAIN byte-array selective scan reusing chunk scratch"
)]
pub(super) fn select_plain_bytes(
    nullable: bool,
    validate_utf8: bool,
    levels: &mut BoundLevel<'_>,
    data: &[u8],
    pos: &mut usize,
    sel: &MaskSlice<'_>,
    scratch: &mut BitBuilder,
    batch: &mut Batch,
    emit: impl FnMut(Option<(usize, &[u8])>) -> Result<DictEmit>,
) -> Result<usize> {
    let mut source = SliceSource::new(data);
    StagedUtf8::scope(validate_utf8, |staged| {
        let mut sink = EmitSink {
            validate_utf8,
            staged,
            emit,
        };
        select_plain_with_sink::<_, _, true>(
            nullable,
            levels,
            &mut source,
            pos,
            sel,
            scratch,
            batch,
            &mut sink,
        )
    })
}

/// Value-space selective scan over `DELTA_LENGTH_BYTE_ARRAY` or
/// `DELTA_BYTE_ARRAY`.
///
/// Skips leading and trailing unselected value spans via `values.skip`,
/// forwards only selected values to `emit`, and returns the count of accepted
/// selected values (leaving `values` positioned before the stopped item on
/// [`DictEmit::Stop`]).
pub(super) fn select_delta_values(
    values: &mut ByteValues<'_>,
    vals: &MaskSlice<'_>,
    mut emit: impl FnMut(Option<usize>, &[u8]) -> Result<DictEmit>,
) -> Result<usize> {
    let total = vals.len();
    let Some(bounds) = vals.selected_bounds() else {
        if total > 0 {
            values.skip(total)?;
        }
        return Ok(0);
    };
    if bounds.start > 0 {
        values.skip(bounds.start)?;
    }
    let active_len = bounds.len();
    let (mask_words, mask_offset) = vals.raw_words();
    let start_bit = mask_offset + bounds.start;
    let mut taken = 0usize;
    let mut stopped = false;

    let mut visit = |at_opt: Option<usize>, slice: &[u8]| -> Result<bool> {
        match emit(at_opt, slice)? {
            DictEmit::Continue => {
                taken += 1;
                Ok(true)
            }
            DictEmit::Stop => {
                stopped = true;
                Ok(false)
            }
        }
    };

    match values {
        ByteValues::Length(d) => {
            d.each_selected(mask_words, start_bit, active_len, |at, v| {
                visit(Some(at), v)
            })?;
        }
        ByteValues::Bytes(d) => {
            d.each_selected(mask_words, start_bit, active_len, |v| visit(None, v))?;
        }
    }

    if !stopped {
        let trail = total - bounds.end;
        if trail > 0 {
            values.skip(trail)?;
        }
    }
    Ok(taken)
}
