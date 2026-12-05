//! Unified slice and streamed PLAIN byte-array evaluation scans built on
//! [`PlainSource`], [`Utf8Run`], and [`ChunkViewSink`].

use par1_format::errors::Result;
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::utf8::validate_run;

use super::super::super::bytes::plain_source::{PlainSource, ensure_with_utf8};
use super::super::super::bytes::utf8_run::{Utf8Run, invalid_utf8};
use super::super::super::value::Batch;
use super::pred::{WordWriter, count_valid_bits, empty_comparison, match_bytes_pred, truncated};
use super::sink::{ChunkViewSink, plain_view};
use crate::filter::compile::BytesPred;
use crate::selection::MaskSlice;

/// Cold tile-refill and error-precedence boundary for [`walk_plain`].
///
/// Validates any pending UTF-8 span `[run..pos]` before refilling or returning
/// EOF, ensures the next 4-byte length prefix and value payload are available,
/// and returns `(new_run, len_u32, start, end)` by value so `run` stays in a
/// register across the hot loop.
#[cold]
#[inline(never)]
fn walk_refill<S: PlainSource>(
    source: &mut S,
    run: usize,
    pos: usize,
    utf8: bool,
) -> Result<(usize, u32, usize, usize)> {
    if utf8 && !validate_run(&source.avail()[run..pos]) {
        return Err(invalid_utf8());
    }
    let Some(start) = pos.checked_add(4) else {
        return Err(truncated(source.total_len()));
    };
    if start > source.avail().len() && !source.ensure(start)? {
        return Err(truncated(source.total_len()));
    }
    let len_u32 = u32::from_le_bytes(
        *source
            .avail()
            .get(pos..)
            .and_then(<[u8]>::first_chunk::<4>)
            .expect("walk_refill ensured 4-byte length prefix"),
    );
    let Some(end) = start.checked_add(len_u32 as usize) else {
        return Err(truncated(source.total_len()));
    };
    if end > source.avail().len() && !source.ensure(end)? {
        return Err(truncated(source.total_len()));
    }
    Ok((pos, len_u32, start, end))
}

/// Walks `rows` rows of `PLAIN` byte-array values from `pos` of `source` with
/// L1-hot `validate_run` (preserving the 128B/iter ASCII fast path), a 16-byte
/// all-zero fast path for empty-string comparisons, and strict UTF-8 error
/// precedence across tile refills, truncation, and sink errors.
#[inline(always)]
pub(super) fn walk_plain<S: PlainSource>(
    source: &mut S,
    mut pos: usize,
    rows: usize,
    valid: Option<&[u8]>,
    utf8: bool,
    out: &mut BitBufferBuilder,
    mut pass: impl FnMut(&[u8], Option<(usize, usize)>) -> Result<bool>,
) -> Result<usize> {
    let mut avail = source.avail();
    let mut run = pos;
    let mut word = 0u64;
    let mut bits = 0usize;
    let mut row = 0usize;
    while row < rows {
        if valid.is_some_and(|v| (v[row / 8] >> (row % 8)) & 1 == 0) {
            let ok = match pass(avail, None) {
                Ok(ok) => ok,
                Err(e) => {
                    if utf8 && !validate_run(&avail[run..pos]) {
                        return Err(invalid_utf8());
                    }
                    return Err(e);
                }
            };
            word |= u64::from(ok) << bits;
            bits += 1;
            row += 1;
        } else {
            // Four empty values in a row: sixteen zero bytes.
            if valid.is_none()
                && bits <= 60
                && rows - row >= 4
                && let Some(&block) = avail.get(pos..).and_then(<[u8]>::first_chunk::<16>)
                && u128::from_le_bytes(block) == 0
            {
                for j in 0..4 {
                    let ok = match pass(avail, Some((pos + 4 * j + 4, 0))) {
                        Ok(ok) => ok,
                        Err(e) => {
                            if utf8 && !validate_run(&avail[run..pos + 4 * j]) {
                                return Err(invalid_utf8());
                            }
                            return Err(e);
                        }
                    };
                    word |= u64::from(ok) << (bits + j);
                }
                bits += 4;
                pos += 16;
                row += 4;
            } else {
                let (len_u32, start, end) = 'frame: {
                    if let Some(&hdr) = avail.get(pos..).and_then(<[u8]>::first_chunk::<4>) {
                        let len_u32 = u32::from_le_bytes(hdr);
                        let start = pos + 4;
                        if let Some(end) = start
                            .checked_add(len_u32 as usize)
                            .filter(|&e| e <= avail.len())
                        {
                            break 'frame (len_u32, start, end);
                        }
                    }
                    let (new_run, len_u32, start, end) = walk_refill(source, run, pos, utf8)?;
                    run = new_run;
                    avail = source.avail();
                    (len_u32, start, end)
                };
                if utf8 && len_u32 & 0x8080_8080 != 0 {
                    if !validate_run(&avail[run..pos]) {
                        return Err(invalid_utf8());
                    }
                    run = start;
                }
                pos = end;
                let ok = match pass(avail, Some((start, len_u32 as usize))) {
                    Ok(ok) => ok,
                    Err(e) => {
                        if utf8 && !validate_run(&avail[run..pos]) {
                            return Err(invalid_utf8());
                        }
                        return Err(e);
                    }
                };
                word |= u64::from(ok) << bits;
                bits += 1;
                row += 1;
            }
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

/// Evaluates `pred` on `rows` consecutive active `PLAIN` byte-array rows from
/// `source`, validating UTF-8 and forwarding passing values to `sink`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal plain evaluator reusing caller source and scratch vectors"
)]
pub(super) fn eval_plain_chunked<S: PlainSource>(
    source: &mut S,
    pos: usize,
    rows: usize,
    valid: Option<&[u8]>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBufferBuilder,
    _hits: &mut Vec<usize>,
) -> Result<usize> {
    walk_plain(
        source,
        pos,
        rows,
        valid,
        utf8,
        out,
        |avail, value| match value {
            None => {
                if null_allowed {
                    sink.push_null(batch)?;
                }
                Ok(null_allowed)
            }
            Some((start, len)) => {
                let ok = match_bytes_pred(&avail[start..start + len], pred);
                if ok {
                    sink.push_value(avail, start, len, batch)?;
                }
                Ok(ok)
            }
        },
    )
}

/// Evaluates `pred` on a narrowed [`MaskSlice`] (`0 < active < rows`) of a
/// `PLAIN` page backed by `source`, skipping unselected gaps without UTF-8 or
/// predicate work, batching UTF-8 across contiguous selected values via
/// [`Utf8Run`], packing output bits into 64-bit words, and returning
/// `(new_pos, deferred_trailing_value_skips)`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal selective plain evaluator reusing source and scratch"
)]
pub(super) fn eval_plain_selected_mask<S: PlainSource>(
    source: &mut S,
    pos: usize,
    rows: usize,
    page_sel: MaskSlice<'_>,
    valid: Option<&[u8]>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBufferBuilder,
    _hits: &mut Vec<usize>,
) -> Result<(usize, usize)> {
    let mut utf8_run = Utf8Run::default();
    let res = eval_plain_selected_mask_inner(
        source,
        pos,
        rows,
        page_sel,
        valid,
        pred,
        null_allowed,
        utf8,
        sink,
        batch,
        out,
        &mut utf8_run,
    );
    // Ensure any earlier invalid UTF-8 value takes precedence over later
    // framing, decompression, or sink errors (and satisfies the Drop guard).
    if utf8 {
        utf8_run.flush(source.avail())?;
    }
    res
}

#[expect(
    clippy::too_many_arguments,
    reason = "inner loop for eval_plain_selected_mask with guaranteed Utf8Run flush"
)]
fn eval_plain_selected_mask_inner<S: PlainSource>(
    source: &mut S,
    mut pos: usize,
    rows: usize,
    page_sel: MaskSlice<'_>,
    valid: Option<&[u8]>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBufferBuilder,
    utf8_run: &mut Utf8Run,
) -> Result<(usize, usize)> {
    let mut writer = WordWriter::new(out);
    let mut row_pos = 0usize;

    for run in page_sel.runs_in(0, rows) {
        if run.start > row_pos {
            let gap = run.start - row_pos;
            writer.push_zeros(gap);
            let skip_vals = match valid {
                Some(v) => count_valid_bits(v, row_pos, gap),
                None => gap,
            };
            if skip_vals > 0 {
                if utf8 {
                    utf8_run.flush(source.avail())?;
                }
                source.skip_values(&mut pos, skip_vals)?;
            }
        }

        let run_end = run.end;
        let run_len = run_end - run.start;
        if run_len >= 16
            && valid.is_none()
            && let Some(want_empty) = empty_comparison(pred)
        {
            if utf8 {
                utf8_run.flush(source.avail())?;
            }
            writer.flush();
            pos = match sink {
                ChunkViewSink::None => {
                    walk_plain(source, pos, run_len, None, utf8, writer.out, |_, value| {
                        Ok(value.map_or(null_allowed, |(_, len)| (len == 0) == want_empty))
                    })?
                }
                ChunkViewSink::ZeroCopy {
                    dst,
                    base,
                    index,
                    long,
                } => {
                    let base = *base;
                    let index = *index;
                    walk_plain(
                        source,
                        pos,
                        run_len,
                        None,
                        utf8,
                        writer.out,
                        |avail, value| {
                            let Some((start, len)) = value else {
                                if null_allowed {
                                    dst.push(0);
                                    batch.null(1);
                                }
                                return Ok(null_allowed);
                            };
                            let ok = (len == 0) == want_empty;
                            if ok {
                                *long |= len > 12;
                                dst.push(plain_view(
                                    avail,
                                    start,
                                    len,
                                    index,
                                    (base + start) as u32,
                                ));
                                batch.valid(1);
                            }
                            Ok(ok)
                        },
                    )?
                }
                ChunkViewSink::DirectPack { views, est } => {
                    let est = *est;
                    walk_plain(
                        source,
                        pos,
                        run_len,
                        None,
                        utf8,
                        writer.out,
                        |avail, value| {
                            let Some((start, len)) = value else {
                                if null_allowed {
                                    views.push_null_view()?;
                                    batch.null(1);
                                }
                                return Ok(null_allowed);
                            };
                            let ok = (len == 0) == want_empty;
                            if ok {
                                views.push_direct_pack_bytes(
                                    &avail[start..start + len],
                                    est.max(len),
                                )?;
                                batch.valid(1);
                            }
                            Ok(ok)
                        },
                    )?
                }
            };
            row_pos = run_end;
            continue;
        }

        for r in run {
            if valid.is_some_and(|v| (v[r / 8] >> (r % 8)) & 1 == 0) {
                writer.push_bit(null_allowed);
                if null_allowed {
                    sink.push_null(batch)?;
                }
                continue;
            }
            let start = pos
                .checked_add(4)
                .ok_or_else(|| truncated(source.total_len()))?;
            if !ensure_with_utf8(source, start, utf8, utf8_run)? {
                return Err(truncated(source.total_len()));
            }
            let avail = source.avail();
            let len_u32 =
                u32::from_le_bytes([avail[pos], avail[pos + 1], avail[pos + 2], avail[pos + 3]]);
            let len = len_u32 as usize;
            let end = start
                .checked_add(len)
                .ok_or_else(|| truncated(source.total_len()))?;
            if !ensure_with_utf8(source, end, utf8, utf8_run)? {
                return Err(truncated(source.total_len()));
            }
            let avail = source.avail();
            if utf8 {
                utf8_run.push(avail, pos, start, end, len_u32 & 0x8080_8080 != 0)?;
            }
            pos = end;
            let ok = match_bytes_pred(&avail[start..end], pred);
            writer.push_bit(ok);
            if ok {
                sink.push_value(avail, start, len, batch)?;
            }
        }
        row_pos = run_end;
    }

    if utf8 {
        utf8_run.flush(source.avail())?;
    }
    let trail = rows - row_pos;
    let deferred_skips = if trail > 0 {
        writer.push_zeros(trail);
        match valid {
            Some(v) => count_valid_bits(v, row_pos, trail),
            None => trail,
        }
    } else {
        0
    };
    writer.flush();
    Ok((pos, deferred_skips))
}
