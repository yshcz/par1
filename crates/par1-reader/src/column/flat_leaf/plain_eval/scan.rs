//! Unified slice and streamed PLAIN byte-array evaluation scans built on
//! [`PlainSource`], [`Utf8Run`], and [`ChunkViewSink`].

use par1_format::errors::Result;
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::utf8::{
    find_pair, validate_masked_u32, validate_masked_u32_and_find_pair, validate_run,
};

use super::super::super::bytes::plain_source::{PlainSource, ensure_with_utf8};
use super::super::super::bytes::utf8_run::{Utf8Run, invalid_utf8};
use super::super::super::value::Batch;
use super::pred::{
    AnchorSpec, WordWriter, anchor_spec, count_valid_bits, empty_comparison, load_valid_word64,
    match_bytes_pred, truncated,
};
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

/// Cold tile-refill and UTF-8 error-precedence boundary for
/// [`eval_plain_chunked`]'s 256-row framing loop.
#[cold]
#[inline(never)]
fn refill_chunk_value<S: PlainSource>(
    source: &mut S,
    chunk_start: usize,
    pos: usize,
    masked_prefixes: &[usize],
    utf8: bool,
) -> Result<(u32, usize)> {
    let fail_utf8_first = |source: &S, err| {
        if utf8 && !validate_masked_u32(&source.avail()[chunk_start..pos], masked_prefixes) {
            return invalid_utf8();
        }
        err
    };
    let Some(start) = pos.checked_add(4) else {
        return Err(fail_utf8_first(source, truncated(source.total_len())));
    };
    if start > source.avail().len() {
        match source.ensure(start) {
            Ok(true) => {}
            Ok(false) => return Err(fail_utf8_first(source, truncated(source.total_len()))),
            Err(err) => return Err(fail_utf8_first(source, err)),
        }
    }
    let len = u32::from_le_bytes(
        *source
            .avail()
            .get(pos..)
            .and_then(<[u8]>::first_chunk::<4>)
            .expect("refill_chunk_value ensured 4-byte length prefix"),
    );
    let Some(end) = start.checked_add(len as usize) else {
        return Err(fail_utf8_first(source, truncated(source.total_len())));
    };
    if end > source.avail().len() {
        match source.ensure(end) {
            Ok(true) => {}
            Ok(false) => return Err(fail_utf8_first(source, truncated(source.total_len()))),
            Err(err) => return Err(fail_utf8_first(source, err)),
        }
    }
    Ok((len, end))
}

/// Evaluates one already-framed 256-row L1-hot chunk (`data[chunk_start..pos]`):
/// fused UTF-8 validation + anchor-pair search, mask emission, and view gather.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-chunk evaluator sharing caller stack arrays"
)]
fn eval_framed_chunk(
    data: &[u8],
    chunk_start: usize,
    pos: usize,
    c_rows: usize,
    num_words: usize,
    is_nullable: bool,
    valid_words: &[u64; 4],
    val_ends: &[usize; 256],
    val_count: usize,
    masked_prefixes: &[usize; 256],
    nm: usize,
    val_to_row: &[u8; 256],
    row_to_val: &[u16; 256],
    anchor: Option<&AnchorSpec<'_>>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBufferBuilder,
    hits: &mut Vec<usize>,
) -> Result<()> {
    let chunk = &data[chunk_start..pos];

    // 2. Validate UTF-8 and compute raw positive/direct match words.
    let mut raw_match = [0u64; 4];
    let neg_xor = if let Some(spec) = anchor {
        hits.clear();
        if utf8 {
            if !validate_masked_u32_and_find_pair(
                chunk,
                &masked_prefixes[..nm],
                spec.pair.c0,
                spec.pair.c1,
                spec.pair.delta,
                hits,
            ) {
                return Err(invalid_utf8());
            }
        } else {
            find_pair(chunk, spec.pair.c0, spec.pair.c1, spec.pair.delta, hits);
        }
        let mut last_val_idx = 0usize;
        let mut last_checked_val: Option<usize> = None;
        for &hit_rel in hits.iter() {
            let Some(cand_start) = hit_rel.checked_sub(spec.pair.offset) else {
                continue;
            };
            let Some(cand_end) = cand_start.checked_add(spec.needle.len()) else {
                continue;
            };
            let rel = val_ends[last_val_idx..val_count].partition_point(|&e| e <= hit_rel);
            let val_idx = last_val_idx + rel;
            if val_idx >= val_count {
                break;
            }
            last_val_idx = val_idx;
            let row = if is_nullable {
                val_to_row[val_idx] as usize
            } else {
                val_idx
            };
            if (raw_match[row / 64] >> (row % 64)) & 1 != 0 {
                continue;
            }
            if spec.full_like.is_some() && last_checked_val == Some(val_idx) {
                continue;
            }
            let val_end = val_ends[val_idx];
            let val_start = if val_idx == 0 {
                4
            } else {
                val_ends[val_idx - 1] + 4
            };
            if cand_start < val_start || cand_end > val_end {
                continue;
            }
            if &chunk[cand_start..cand_end] != spec.needle {
                continue;
            }
            let ok = match spec.full_like {
                Some(like) => {
                    last_checked_val = Some(val_idx);
                    like.matches_raw(&chunk[val_start..val_end])
                }
                None => true,
            };
            if ok {
                raw_match[row / 64] |= 1u64 << (row % 64);
            }
        }
        if spec.negated { u64::MAX } else { 0 }
    } else {
        if utf8 && !validate_masked_u32(chunk, &masked_prefixes[..nm]) {
            return Err(invalid_utf8());
        }
        for val_idx in 0..val_count {
            let val_end = val_ends[val_idx];
            let val_start = if val_idx == 0 {
                4
            } else {
                val_ends[val_idx - 1] + 4
            };
            if match_bytes_pred(&chunk[val_start..val_end], pred) {
                let row = if is_nullable {
                    val_to_row[val_idx] as usize
                } else {
                    val_idx
                };
                raw_match[row / 64] |= 1u64 << (row % 64);
            }
        }
        0
    };

    // 3. Combine with validity + null_allowed and append mask bits.
    let null_fill = if null_allowed { u64::MAX } else { 0 };
    let mut pass_words = [0u64; 4];
    let mut pass_count = 0usize;
    for w in 0..num_words {
        let bits = (c_rows - w * 64).min(64);
        let lane_mask = u64::MAX >> (64 - bits);
        let valid_w = valid_words[w] & lane_mask;
        let matched = (raw_match[w] ^ neg_xor) & valid_w;
        let pass = (matched | (!valid_w & null_fill)) & lane_mask;
        pass_words[w] = pass;
        pass_count += pass.count_ones() as usize;
        out.append_word(pass, bits);
    }

    // 4. Emit views only for passing rows when selecting.
    if pass_count > 0 {
        sink.emit_chunk(
            data,
            chunk,
            chunk_start,
            c_rows,
            &pass_words[..num_words],
            pass_count,
            valid_words,
            is_nullable,
            row_to_val,
            val_ends,
            batch,
        )?;
    }
    Ok(())
}

/// Evaluates `pred` on `rows` consecutive active `PLAIN` byte-array rows from
/// `source` in 256-row L1-hot chunks, validating UTF-8 and running the fused
/// anchor-pair inverted engine when `pred` has an anchor.
#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-chunk evaluator reusing caller source and scratch vectors"
)]
pub(super) fn eval_plain_chunked<S: PlainSource>(
    source: &mut S,
    mut pos: usize,
    rows: usize,
    valid: Option<&[u8]>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBufferBuilder,
    hits: &mut Vec<usize>,
) -> Result<usize> {
    const CHUNK: usize = 256;
    let is_nullable = valid.is_some();
    let anchor = anchor_spec(pred);

    let mut val_ends = [0usize; CHUNK];
    let mut masked_prefixes = [0usize; CHUNK];
    let mut val_to_row = [0u8; CHUNK];
    let mut row_to_val = [0u16; CHUNK];
    let mut avail = source.avail();
    let mut row_base = 0usize;

    while row_base < rows {
        let c_rows = (rows - row_base).min(CHUNK);
        let num_words = c_rows.div_ceil(64);
        let mut valid_words = [0u64; 4];
        if let Some(v) = valid {
            for (w, dst) in valid_words[..num_words].iter_mut().enumerate() {
                let bits = (c_rows - w * 64).min(64);
                *dst = load_valid_word64(v, row_base + w * 64, bits);
            }
        } else {
            for (w, dst) in valid_words[..num_words].iter_mut().enumerate() {
                let bits = (c_rows - w * 64).min(64);
                *dst = u64::MAX >> (64 - bits);
            }
        }

        // 1. Zero-view framing pass over this L1-hot chunk.
        let chunk_start = pos;
        let mut val_count = 0usize;
        let mut nm = 0usize;
        for r in 0..c_rows {
            if is_nullable && (valid_words[r / 64] >> (r % 64)) & 1 == 0 {
                continue;
            }
            let (len, end) = 'frame: {
                if let Some(&hdr) = avail.get(pos..).and_then(<[u8]>::first_chunk::<4>) {
                    let len = u32::from_le_bytes(hdr);
                    let start = pos + 4;
                    if let Some(end) = start
                        .checked_add(len as usize)
                        .filter(|&e| e <= avail.len())
                    {
                        break 'frame (len, end);
                    }
                }
                let (len, end) =
                    refill_chunk_value(source, chunk_start, pos, &masked_prefixes[..nm], utf8)?;
                avail = source.avail();
                (len, end)
            };
            val_ends[val_count] = end - chunk_start;
            if is_nullable {
                val_to_row[val_count] = r as u8;
                row_to_val[r] = val_count as u16;
            }
            if utf8 {
                masked_prefixes[nm] = pos - chunk_start;
                nm += usize::from(len & 0x8080_8080 != 0);
            }
            pos = end;
            val_count += 1;
        }

        eval_framed_chunk(
            avail,
            chunk_start,
            pos,
            c_rows,
            num_words,
            is_nullable,
            &valid_words,
            &val_ends,
            val_count,
            &masked_prefixes,
            nm,
            &val_to_row,
            &row_to_val,
            anchor.as_ref(),
            pred,
            null_allowed,
            utf8,
            sink,
            batch,
            out,
            hits,
        )?;

        row_base += c_rows;
    }

    Ok(pos)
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
    hits: &mut Vec<usize>,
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
        hits,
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
    hits: &mut Vec<usize>,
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
        if run_len >= 16 && valid.is_none() && anchor_spec(pred).is_some() {
            if utf8 {
                utf8_run.flush(source.avail())?;
            }
            writer.flush();
            pos = eval_plain_chunked(
                source,
                pos,
                run_len,
                None,
                pred,
                null_allowed,
                utf8,
                sink,
                batch,
                writer.out,
                hits,
            )?;
            row_pos = run_end;
            continue;
        }
        if run_len >= 16
            && valid.is_none()
            && let Some(want_empty) = empty_comparison(pred)
            && matches!(
                sink,
                ChunkViewSink::None
                    | ChunkViewSink::ZeroCopy { .. }
                    | ChunkViewSink::DirectPack { .. }
            )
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
                ChunkViewSink::Adaptive { .. } => unreachable!(),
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
