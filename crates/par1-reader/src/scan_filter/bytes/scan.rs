//! Unified slice and streamed PLAIN byte-array evaluation scans built on
//! [`PlainSource`], [`StagedUtf8`], and [`ChunkViewSink`].

use par1_format::errors::Result;
use par1_ir::bitmap::BitBuilder;
use par1_kernel::utf8::{
    find_pair, validate_masked_u32, validate_masked_u32_and_find_pair, validate_run,
};

use super::pred::{
    AnchorKind, AnchorSpec, WordWriter, anchor_spec, count_valid_bits, load_valid_word64, truncated,
};
use super::sink::{AdaptiveSink, ChunkViewSink, FramedChunkSink, PassingChunk, plain_view};
use crate::filter::compile::BytesPred;
use crate::selection::MaskSlice;
use crate::value::Batch;
use crate::value::bytes::Views;
use crate::value::bytes::plain_source::{
    PlainFrame, PlainFrameCursor, PlainSource, try_read_frame,
};
use crate::value::bytes::utf8_run::{StagedUtf8, invalid_utf8};

/// Stack capacity for masked `>= 128B` length-prefix offsets batched inside
/// [`walk_plain_empty_non_null`].
const EMPTY_MASK_CAP: usize = 64;

/// L1-resident byte threshold at 64-row word flushes before validating pending
/// raw `PLAIN` bytes inside [`walk_plain_empty_non_null`].
const EMPTY_UTF8_FLUSH_BYTES: usize = 12 * 1024;

#[inline]
fn validate_masked_span(data: &[u8], masked: &[usize]) -> Result<()> {
    if !validate_masked_u32(data, masked) {
        return Err(invalid_utf8());
    }
    Ok(())
}

/// Cold tile-refill and error-precedence boundary for [`walk_plain_empty`].
///
/// Validates any pending UTF-8 span `[run..pos]` (masking sorted 4-byte length
/// prefixes listed in `masked`, relative to `run`) before refilling or
/// returning EOF, ensures the next 4-byte length prefix and value payload are
/// available, and returns `(new_run, frame)` by value so `run` stays in a
/// register across the hot loop.
#[cold]
#[inline(never)]
fn walk_refill_masked<'d>(
    cursor: &mut PlainFrameCursor<'_, dyn PlainSource + 'd>,
    run: usize,
    pos: usize,
    masked: &[usize],
    utf8: bool,
) -> Result<(usize, PlainFrame)> {
    if utf8 {
        validate_masked_span(&cursor.avail()[run..pos], masked)?;
    }
    let frame = cursor.refill_at(pos, |_, _, total| truncated(total))?;
    Ok((pos, frame))
}

#[cold]
#[inline(never)]
fn walk_refill<'d>(
    cursor: &mut PlainFrameCursor<'_, dyn PlainSource + 'd>,
    run: usize,
    pos: usize,
    utf8: bool,
) -> Result<(usize, PlainFrame)> {
    walk_refill_masked(cursor, run, pos, &[], utf8)
}

/// Monomorphized output sink for [`walk_plain_empty_non_null`].
trait EmptyRowSink {
    /// Writes a matching non-null value located at `data[start..start + len]`.
    ///
    /// # Safety
    /// `start >= 4`, `start + len <= data.len()`, and total emitted values
    /// (counting four per [`Self::push_four_empty`]) must not exceed the row
    /// count reserved when constructing the sink.
    unsafe fn push(&mut self, data: &[u8], start: usize, len: usize) -> Result<()>;

    /// Writes a single matching empty value.
    ///
    /// # Safety
    /// Same total emitted-value bound as [`Self::push`].
    unsafe fn push_empty(&mut self) -> Result<()>;

    /// Writes four consecutive matching empty values.
    ///
    /// # Safety
    /// Same total emitted-value bound as [`Self::push`].
    unsafe fn push_four_empty(&mut self) -> Result<()>;

    /// Commits buffered output length and valid count to `batch` on success.
    fn finish(self, batch: &mut Batch);
}

struct NoSink;

impl EmptyRowSink for NoSink {
    #[inline(always)]
    unsafe fn push(&mut self, _data: &[u8], _start: usize, _len: usize) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    unsafe fn push_empty(&mut self) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    unsafe fn push_four_empty(&mut self) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn finish(self, _batch: &mut Batch) {}
}

struct ZeroCopySink<'a> {
    dst: &'a mut Vec<u128>,
    start_len: usize,
    start: *mut u128,
    out: *mut u128,
    base: usize,
    index: u32,
    long: &'a mut bool,
    any_long: bool,
}

impl EmptyRowSink for ZeroCopySink<'_> {
    #[inline(always)]
    unsafe fn push(&mut self, data: &[u8], start: usize, len: usize) -> Result<()> {
        self.any_long |= len > 12;
        let view = plain_view(data, start, len, self.index, (self.base + start) as u32);
        // SAFETY: caller verified `dst` spare capacity covers all scanned rows.
        unsafe {
            self.out.write(view);
            self.out = self.out.add(1);
        }
        Ok(())
    }

    #[inline(always)]
    unsafe fn push_empty(&mut self) -> Result<()> {
        // SAFETY: caller verified `dst` spare capacity covers all scanned rows.
        unsafe {
            self.out.write(0);
            self.out = self.out.add(1);
        }
        Ok(())
    }

    #[inline(always)]
    unsafe fn push_four_empty(&mut self) -> Result<()> {
        // SAFETY: caller verified `dst` spare capacity covers all scanned rows.
        unsafe {
            self.out.write(0);
            self.out.add(1).write(0);
            self.out.add(2).write(0);
            self.out.add(3).write(0);
            self.out = self.out.add(4);
        }
        Ok(())
    }

    #[inline(always)]
    fn finish(self, batch: &mut Batch) {
        *self.long |= self.any_long;
        // SAFETY: `self.start` and `self.out` point into `self.dst`'s buffer
        // with `written` newly initialized `u128` entries past `self.start_len`.
        let written = unsafe { self.out.offset_from_unsigned(self.start) };
        unsafe { self.dst.set_len(self.start_len + written) };
        if written > 0 {
            batch.valid(written);
        }
    }
}

struct DirectPackSink<'a> {
    views: &'a mut Views,
    est: usize,
    written: usize,
}

impl EmptyRowSink for DirectPackSink<'_> {
    #[inline(always)]
    unsafe fn push(&mut self, data: &[u8], start: usize, len: usize) -> Result<()> {
        self.views
            .push_direct_pack_bytes(&data[start..start + len], self.est.max(len))?;
        self.written += 1;
        Ok(())
    }

    #[inline(always)]
    unsafe fn push_empty(&mut self) -> Result<()> {
        self.views.push_direct_pack_bytes(&[], self.est)?;
        self.written += 1;
        Ok(())
    }

    #[inline(always)]
    unsafe fn push_four_empty(&mut self) -> Result<()> {
        for _ in 0..4 {
            // SAFETY: caller bounds total emitted values by `rows`.
            unsafe { self.push_empty()? };
        }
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
        if UTF8 && frame.len & 0x8080_8080 != 0 {
            if masked_len == EMPTY_MASK_CAP {
                validate_masked_span(&avail[run..pos], &masked[..masked_len])?;
                masked_len = 0;
                run = frame.start;
            } else {
                masked[masked_len] = pos - run;
                masked_len += 1;
            }
        }
        pos = frame.end;
        let is_empty = frame.len == 0;
        if is_empty == WANT_EMPTY {
            let res = if WANT_EMPTY {
                // SAFETY: `row < rows`.
                unsafe { sink.push_empty() }
            } else {
                // SAFETY: `try_read_frame` guarantees `frame.start >= 4` and
                // `frame.start + frame.len <= avail.len()`, and `row < rows`.
                unsafe { sink.push(avail, frame.start, frame.len as usize) }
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
            while bits <= 60 && rows - row >= 4 && avail.len().saturating_sub(pos) >= 16 {
                // SAFETY: `pos + 16 <= avail.len()`.
                let z = unsafe { avail.as_ptr().add(pos).cast::<u128>().read_unaligned() };
                if z != 0 {
                    break;
                }
                if WANT_EMPTY {
                    // SAFETY: `row + 4 <= rows`.
                    if let Err(e) = unsafe { sink.push_four_empty() } {
                        if UTF8 {
                            validate_masked_span(&avail[run..pos], &masked[..masked_len])?;
                        }
                        return Err(e);
                    }
                    word |= 0xFu64 << bits;
                }
                bits += 4;
                pos += 16;
                row += 4;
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
            }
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

/// Walks `rows` rows of `PLAIN` byte-array values from `pos` of `source` for
/// `= ''` / `<> ''` predicates with L1-hot `validate_run` (preserving the
/// 128B/iter ASCII fast path), a 16-byte all-zero fast path for four empty
/// strings at once, and strict UTF-8 error precedence across tile refills,
/// truncation, and sink errors.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared empty-string PLAIN walker reusing caller source and sink"
)]
pub(super) fn walk_plain_empty(
    source: &mut dyn PlainSource,
    mut pos: usize,
    rows: usize,
    valid: Option<&[u8]>,
    want_empty: bool,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
) -> Result<usize> {
    if valid.is_none() {
        match sink {
            ChunkViewSink::None => {
                return dispatch_empty_non_null(
                    source, pos, rows, want_empty, utf8, NoSink, batch, out,
                );
            }
            ChunkViewSink::ZeroCopy {
                dst,
                base,
                index,
                long,
            } if dst.capacity() - dst.len() >= rows => {
                let start_len = dst.len();
                // SAFETY: guard guarantees `dst.capacity() - start_len >= rows`.
                let start = unsafe { dst.as_mut_ptr().add(start_len) };
                let zc = ZeroCopySink {
                    dst,
                    start_len,
                    start,
                    out: start,
                    base: *base,
                    index: *index,
                    long,
                    any_long: false,
                };
                return dispatch_empty_non_null(
                    source, pos, rows, want_empty, utf8, zc, batch, out,
                );
            }
            ChunkViewSink::ZeroCopy { .. } => {}
            ChunkViewSink::DirectPack { views, est } => {
                let dp = DirectPackSink {
                    views,
                    est: *est,
                    written: 0,
                };
                return dispatch_empty_non_null(
                    source, pos, rows, want_empty, utf8, dp, batch, out,
                );
            }
        }
    }
    let has_sink = !matches!(sink, ChunkViewSink::None);
    let mut cursor = PlainFrameCursor::new(source, pos);
    let mut avail = cursor.avail();
    let mut run = pos;
    let mut word = 0u64;
    let mut bits = 0usize;
    let mut row = 0usize;
    while row < rows {
        if valid.is_some_and(|v| (v[row / 8] >> (row % 8)) & 1 == 0) {
            if null_allowed {
                if has_sink && let Err(e) = sink.push_null(batch) {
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
                if has_sink {
                    for j in 0..4 {
                        if let Err(e) = sink.push_value(avail, pos + 4 * j + 4, 0, batch) {
                            if utf8 && !validate_run(&avail[run..pos + 4 * j]) {
                                return Err(invalid_utf8());
                            }
                            return Err(e);
                        }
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
                    let (new_run, frame) = walk_refill(&mut cursor, run, pos, utf8)?;
                    run = new_run;
                    avail = cursor.avail();
                    frame
                }
            };
            if utf8 && frame.len & 0x8080_8080 != 0 {
                if !validate_run(&avail[run..pos]) {
                    return Err(invalid_utf8());
                }
                run = frame.start;
            }
            pos = frame.end;
            let ok = (frame.len == 0) == want_empty;
            if ok {
                if has_sink
                    && let Err(e) = sink.push_value(avail, frame.start, frame.len as usize, batch)
                {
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

/// Cold tile-refill and UTF-8 error-precedence boundary for
/// [`filter_plain_chunked`]'s 256-row framing loop.
#[cold]
#[inline(never)]
fn refill_chunk_value<'d>(
    cursor: &mut PlainFrameCursor<'_, dyn PlainSource + 'd>,
    chunk_start: usize,
    pos: usize,
    masked_prefixes: &[usize],
    utf8: bool,
) -> Result<PlainFrame> {
    match cursor.refill_at(pos, |_, _, total| truncated(total)) {
        Ok(frame) => Ok(frame),
        Err(err) => {
            if utf8 && !validate_masked_u32(&cursor.avail()[chunk_start..pos], masked_prefixes) {
                return Err(invalid_utf8());
            }
            Err(err)
        }
    }
}

/// Runs SIMD rare-pair scanning (fused with masked UTF-8 validation when
/// `utf8` is `true`) over a framed chunk of at most 256 `PLAIN` entries and
/// sets positive match bits in `raw_match`.
///
/// Returns `false` if and only if `utf8` is `true` and `chunk` contains
/// invalid UTF-8. When `val_to_row` is `Some(map)`, each dense entry index
/// maps to `map[val_idx] as usize`; otherwise entry indices match row indices.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "shared L1-chunk anchor prefilter and boundary verifier"
)]
pub(in super::super) fn match_anchored_chunk(
    chunk: &[u8],
    masked_prefixes: &[usize],
    val_ends: &[usize],
    val_to_row: Option<&[u8]>,
    spec: &AnchorSpec<'_>,
    utf8: bool,
    hits: &mut Vec<usize>,
    raw_match: &mut [u64; 4],
) -> bool {
    hits.clear();
    if utf8 {
        if !validate_masked_u32_and_find_pair(
            chunk,
            masked_prefixes,
            spec.pair.c0,
            spec.pair.c1,
            spec.pair.delta,
            hits,
        ) {
            return false;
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
        let rel = val_ends[last_val_idx..].partition_point(|&e| e <= hit_rel);
        let val_idx = last_val_idx + rel;
        if val_idx >= val_ends.len() {
            break;
        }
        last_val_idx = val_idx;
        let row = match val_to_row {
            Some(map) => map[val_idx] as usize,
            None => val_idx,
        };
        if (raw_match[row / 64] >> (row % 64)) & 1 != 0 {
            continue;
        }
        let val_end = val_ends[val_idx];
        let val_start = if val_idx == 0 {
            4
        } else {
            val_ends[val_idx - 1] + 4
        };
        let matched = match spec.kind {
            AnchorKind::StartsWith => {
                cand_start == val_start
                    && cand_end <= val_end
                    && &chunk[cand_start..cand_end] == spec.needle
            }
            AnchorKind::EndsWith => {
                cand_start >= val_start
                    && cand_end == val_end
                    && &chunk[cand_start..cand_end] == spec.needle
            }
            AnchorKind::Contains => {
                cand_start >= val_start
                    && cand_end <= val_end
                    && &chunk[cand_start..cand_end] == spec.needle
            }
            AnchorKind::Like(like) => {
                if last_checked_val == Some(val_idx)
                    || cand_start < val_start
                    || cand_end > val_end
                    || &chunk[cand_start..cand_end] != spec.needle
                {
                    false
                } else {
                    last_checked_val = Some(val_idx);
                    like.matches_raw(&chunk[val_start..val_end])
                }
            }
        };
        if matched {
            raw_match[row / 64] |= 1u64 << (row % 64);
        }
    }
    true
}

const CHUNK_ROWS: usize = 256;

/// Stack-allocated framing metadata reused across 256-row L1-hot `PLAIN`
/// byte-array chunks.
struct FramedChunk {
    c_rows: usize,
    num_words: usize,
    is_nullable: bool,
    valid_words: [u64; 4],
    val_ends: [usize; CHUNK_ROWS],
    val_count: usize,
    masked_prefixes: [usize; CHUNK_ROWS],
    nm: usize,
    val_to_row: [u8; CHUNK_ROWS],
    row_to_val: [u16; CHUNK_ROWS],
}

impl FramedChunk {
    #[inline]
    fn new(is_nullable: bool) -> Self {
        Self {
            c_rows: 0,
            num_words: 0,
            is_nullable,
            valid_words: [0; 4],
            val_ends: [0; CHUNK_ROWS],
            val_count: 0,
            masked_prefixes: [0; CHUNK_ROWS],
            nm: 0,
            val_to_row: [0; CHUNK_ROWS],
            row_to_val: [0; CHUNK_ROWS],
        }
    }

    #[inline]
    fn reset_validity(&mut self, valid: Option<&[u8]>, row_base: usize, c_rows: usize) {
        let num_words = c_rows.div_ceil(64);
        self.c_rows = c_rows;
        self.num_words = num_words;
        self.valid_words = [0; 4];
        if let Some(v) = valid {
            for (w, dst) in self.valid_words[..num_words].iter_mut().enumerate() {
                let bits = (c_rows - w * 64).min(64);
                *dst = load_valid_word64(v, row_base + w * 64, bits);
            }
        } else {
            for (w, dst) in self.valid_words[..num_words].iter_mut().enumerate() {
                let bits = (c_rows - w * 64).min(64);
                *dst = u64::MAX >> (64 - bits);
            }
        }
        self.val_count = 0;
        self.nm = 0;
    }
}

/// Evaluates one already-framed 256-row L1-hot chunk (`data[chunk_start..pos]`):
/// fused UTF-8 validation + anchor-pair search, mask emission, and view gather.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-chunk evaluator reusing caller framed stack buffer"
)]
fn filter_framed_chunk(
    data: &[u8],
    chunk_start: usize,
    pos: usize,
    framed: &FramedChunk,
    anchor: Option<&AnchorSpec<'_>>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut FramedChunkSink<'_, '_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<()> {
    let chunk = &data[chunk_start..pos];

    // 2. Validate UTF-8 and compute raw positive/direct match words.
    let mut raw_match = [0u64; 4];
    let neg_xor = if let Some(spec) = anchor {
        if !match_anchored_chunk(
            chunk,
            &framed.masked_prefixes[..framed.nm],
            &framed.val_ends[..framed.val_count],
            framed.is_nullable.then_some(framed.val_to_row.as_slice()),
            spec,
            utf8,
            hits,
            &mut raw_match,
        ) {
            return Err(invalid_utf8());
        }
        if spec.negated { u64::MAX } else { 0 }
    } else {
        if utf8 && !validate_masked_u32(chunk, &framed.masked_prefixes[..framed.nm]) {
            return Err(invalid_utf8());
        }
        for val_idx in 0..framed.val_count {
            let val_end = framed.val_ends[val_idx];
            let val_start = if val_idx == 0 {
                4
            } else {
                framed.val_ends[val_idx - 1] + 4
            };
            if pred.matches_slice(&chunk[val_start..val_end]) {
                let row = if framed.is_nullable {
                    framed.val_to_row[val_idx] as usize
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
    for w in 0..framed.num_words {
        let bits = (framed.c_rows - w * 64).min(64);
        let lane_mask = u64::MAX >> (64 - bits);
        let valid_w = framed.valid_words[w] & lane_mask;
        let matched = (raw_match[w] ^ neg_xor) & valid_w;
        let pass = (matched | (!valid_w & null_fill)) & lane_mask;
        pass_words[w] = pass;
        pass_count += pass.count_ones() as usize;
        out.append_word(pass, bits);
    }

    // 4. Emit views only for passing rows when selecting.
    if pass_count > 0 {
        let passing = PassingChunk {
            data,
            chunk,
            chunk_start,
            c_rows: framed.c_rows,
            pass_words: &pass_words[..framed.num_words],
            pass_count,
            valid_words: &framed.valid_words,
            is_nullable: framed.is_nullable,
            row_to_val: &framed.row_to_val,
            val_ends: &framed.val_ends,
        };
        sink.emit_chunk(&passing, batch)?;
    }
    Ok(())
}

/// Evaluates `pred` on `rows` consecutive active `PLAIN` byte-array rows from
/// `source` in 256-row L1-hot chunks into a fixed [`ChunkViewSink`].
#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-chunk evaluator reusing caller source and scratch vectors"
)]
pub(super) fn filter_plain_chunked(
    source: &mut dyn PlainSource,
    pos: usize,
    rows: usize,
    valid: Option<&[u8]>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<usize> {
    let mut target = FramedChunkSink::Fixed(sink);
    filter_plain_chunked_inner(
        source,
        pos,
        rows,
        valid,
        pred,
        null_allowed,
        utf8,
        &mut target,
        batch,
        out,
        hits,
    )
}

/// Evaluates `pred` on `rows` consecutive active `PLAIN` byte-array rows from
/// `source` in 256-row L1-hot chunks into a chunk-adaptive [`AdaptiveSink`].
#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-chunk evaluator reusing caller source and scratch vectors"
)]
pub(super) fn filter_plain_chunked_adaptive(
    source: &mut dyn PlainSource,
    pos: usize,
    rows: usize,
    valid: Option<&[u8]>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut AdaptiveSink<'_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<usize> {
    let mut target = FramedChunkSink::Adaptive(sink);
    filter_plain_chunked_inner(
        source,
        pos,
        rows,
        valid,
        pred,
        null_allowed,
        utf8,
        &mut target,
        batch,
        out,
        hits,
    )
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-chunk evaluator reusing caller source and scratch vectors"
)]
fn filter_plain_chunked_inner(
    source: &mut dyn PlainSource,
    mut pos: usize,
    rows: usize,
    valid: Option<&[u8]>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut FramedChunkSink<'_, '_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<usize> {
    let is_nullable = valid.is_some();
    let anchor = anchor_spec(pred, false);
    let mut framed = FramedChunk::new(is_nullable);
    let mut cursor = PlainFrameCursor::new(source, pos);
    let mut avail = cursor.avail();
    let mut row_base = 0usize;

    while row_base < rows {
        let c_rows = (rows - row_base).min(CHUNK_ROWS);
        framed.reset_validity(valid, row_base, c_rows);

        // 1. Zero-view framing pass over this L1-hot chunk.
        let chunk_start = pos;
        for r in 0..c_rows {
            if is_nullable && (framed.valid_words[r / 64] >> (r % 64)) & 1 == 0 {
                continue;
            }
            let frame = match try_read_frame(avail, pos) {
                Some(frame) => frame,
                None => {
                    let frame = refill_chunk_value(
                        &mut cursor,
                        chunk_start,
                        pos,
                        &framed.masked_prefixes[..framed.nm],
                        utf8,
                    )?;
                    avail = cursor.avail();
                    frame
                }
            };
            let val_idx = framed.val_count;
            framed.val_ends[val_idx] = frame.end - chunk_start;
            if is_nullable {
                framed.val_to_row[val_idx] = r as u8;
                framed.row_to_val[r] = val_idx as u16;
            }
            if utf8 {
                framed.masked_prefixes[framed.nm] = pos - chunk_start;
                framed.nm += usize::from(frame.len & 0x8080_8080 != 0);
            }
            pos = frame.end;
            framed.val_count = val_idx + 1;
        }

        filter_framed_chunk(
            avail,
            chunk_start,
            pos,
            &framed,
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
/// predicate work, staging scattered non-ASCII UTF-8 checks across gaps in
/// [`StagedUtf8`], packing output bits into 64-bit words, and returning
/// `(new_pos, deferred_trailing_value_skips)`.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal selective plain evaluator reusing source and scratch"
)]
pub(super) fn filter_plain_selected_mask(
    source: &mut dyn PlainSource,
    pos: usize,
    rows: usize,
    page_sel: MaskSlice<'_>,
    valid: Option<&[u8]>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<(usize, usize)> {
    StagedUtf8::scope(utf8, |staged| {
        filter_plain_selected_mask_inner(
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
            staged,
        )
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "inner loop for filter_plain_selected_mask with guaranteed StagedUtf8 flush"
)]
fn filter_plain_selected_mask_inner(
    source: &mut dyn PlainSource,
    mut pos: usize,
    rows: usize,
    page_sel: MaskSlice<'_>,
    valid: Option<&[u8]>,
    pred: &BytesPred,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
    staged: &mut StagedUtf8,
) -> Result<(usize, usize)> {
    let mut writer = WordWriter::new(out);
    let mut row_pos = 0usize;
    let want_empty = pred.empty_comparison();
    let has_anchor = anchor_spec(pred, false).is_some();

    for run in page_sel.runs_in(0, rows) {
        if run.start > row_pos {
            let gap = run.start - row_pos;
            writer.push_zeros(gap);
            let skip_vals = match valid {
                Some(v) => count_valid_bits(v, row_pos, gap),
                None => gap,
            };
            if skip_vals > 0 {
                source.skip_values(&mut pos, skip_vals)?;
            }
        }

        let run_end = run.end;
        let run_len = run_end - run.start;
        if run_len >= 16 && valid.is_none() && has_anchor {
            if utf8 {
                staged.flush()?;
            }
            writer.flush();
            pos = filter_plain_chunked(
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
            && let Some(want_empty) = want_empty
        {
            if utf8 {
                staged.flush()?;
            }
            writer.flush();
            pos = walk_plain_empty(
                source,
                pos,
                run_len,
                None,
                want_empty,
                null_allowed,
                utf8,
                sink,
                batch,
                writer.out,
            )?;
            row_pos = run_end;
            continue;
        }

        let mut cursor = PlainFrameCursor::new(source, pos);
        let mut avail = cursor.avail();
        for r in run {
            if valid.is_some_and(|v| (v[r / 8] >> (r % 8)) & 1 == 0) {
                writer.push_bit(null_allowed);
                if null_allowed {
                    sink.push_null(batch)?;
                }
                continue;
            }
            let frame = match try_read_frame(avail, pos) {
                Some(frame) => frame,
                None => {
                    let frame = cursor.refill_at(pos, |_, _, total| truncated(total))?;
                    avail = cursor.avail();
                    frame
                }
            };
            if utf8 {
                staged.push(&avail[frame.start..frame.end])?;
            }
            pos = frame.end;
            let ok = match want_empty {
                Some(want) => (frame.len == 0) == want,
                None => pred.matches_slice(&avail[frame.start..frame.end]),
            };
            writer.push_bit(ok);
            if ok {
                sink.push_value(avail, frame.start, frame.len as usize, batch)?;
            }
        }
        row_pos = run_end;
    }

    if utf8 {
        staged.flush()?;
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
