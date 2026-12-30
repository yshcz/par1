//! Unified slice and streamed PLAIN byte-array evaluation scans built on
//! [`PlainSource`], [`StagedUtf8`], and [`ChunkViewSink`].

use par1_format::errors::Result;
use par1_ir::bitmap::BitBuilder;
use par1_kernel::utf8::{find_pair, validate_masked_u32_and_find_pair};

use super::empty_scan::{
    walk_plain_empty_direct_pack, walk_plain_empty_direct_pack_writer, walk_plain_empty_none,
    walk_plain_empty_zero_copy,
};
use super::pred::{
    AnchorKind, ByteAnchor, WordWriter, byte_anchor, count_valid_bits, load_valid_word64, truncated,
};
use super::sink::{AdaptiveSink, ChunkPayload, ChunkViewSink, FramedChunkSink, PassingChunk};
use crate::filter::predicate::BytesPredicate;
use crate::selection::MaskSlice;
use crate::value::Batch;
use crate::value::bytes::StagedUtf8;
use crate::value::bytes::plain_source::{PlainFrameCursor, PlainSource, try_read_frame};
use crate::value::bytes::{
    DirectPackWriter, FramedPlainChunk, PLAIN_CHUNK_CAP, PageViewWriter, PlainChunkFrames,
    Utf8PageViewWriter, Utf8PlainChunk, Utf8StagedSink,
};

/// Walks `rows` rows of `PLAIN` byte-array values from `pos` of `source` for
/// `= ''` / `<> ''` predicates with L1-hot SIMD UTF-8 validation (`validate_run`
/// / `validate_masked_u32`), a 16-byte all-zero fast path for four empty
/// strings at once, and strict UTF-8 error precedence across tile refills,
/// truncation, and sink errors.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared empty-string PLAIN walker reusing caller source and sink"
)]
pub(super) fn walk_plain_empty(
    source: &mut dyn PlainSource,
    pos: usize,
    rows: usize,
    valid: Option<&[u8]>,
    want_empty: bool,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
) -> Result<usize> {
    match sink {
        ChunkViewSink::None => walk_plain_empty_none(
            source,
            pos,
            rows,
            valid,
            want_empty,
            null_allowed,
            utf8,
            batch,
            out,
        ),
        ChunkViewSink::ZeroCopy(writer) => walk_plain_empty_zero_copy(
            writer,
            source,
            pos,
            rows,
            valid,
            want_empty,
            null_allowed,
            utf8,
            batch,
            out,
        ),
        ChunkViewSink::DirectPack { views, est } => walk_plain_empty_direct_pack(
            views,
            source,
            pos,
            rows,
            valid,
            want_empty,
            null_allowed,
            utf8,
            *est,
            batch,
            out,
        ),
    }
}

#[inline]
fn verify_anchored_hits(
    chunk: &[u8],
    val_ends: &[usize],
    val_to_row: Option<&[u8]>,
    spec: &ByteAnchor<'_>,
    hits: &[usize],
    raw_match: &mut [u64; 4],
) {
    let mut last_val_idx = 0usize;
    let mut last_checked_val: Option<usize> = None;
    for &hit_rel in hits {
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
    spec: &ByteAnchor<'_>,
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

    verify_anchored_hits(chunk, val_ends, val_to_row, spec, hits, raw_match);
    true
}

/// Validity metadata reused across 256-row L1-hot `PLAIN` byte-array chunks.
struct ChunkValidity {
    c_rows: usize,
    num_words: usize,
    is_nullable: bool,
    valid_words: [u64; 4],
}

impl ChunkValidity {
    #[inline]
    fn new(is_nullable: bool) -> Self {
        Self {
            c_rows: 0,
            num_words: 0,
            is_nullable,
            valid_words: [0; 4],
        }
    }

    #[inline]
    fn reset(&mut self, valid: Option<&[u8]>, row_base: usize, c_rows: usize) {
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
    }
}

/// Evaluates one already-framed 256-row L1-hot chunk: fused UTF-8 validation +
/// anchor-pair search, mask emission, and type-enforced view gather.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "internal L1-chunk evaluator reusing caller framed chunk and scratch"
)]
fn filter_framed_chunk(
    framed: FramedPlainChunk<'_>,
    validity: &ChunkValidity,
    anchor: Option<&ByteAnchor<'_>>,
    pred: &BytesPredicate,
    null_allowed: bool,
    utf8: bool,
    sink: &mut FramedChunkSink<'_, '_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<()> {
    // 2. Validate UTF-8 (producing a typed witness when `utf8` is true) and
    // compute raw positive/direct match words.
    let validated_utf8: Utf8PlainChunk<'_>;
    let payload: ChunkPayload<'_>;
    let mut raw_match = [0u64; 4];
    let neg_xor = if let Some(spec) = anchor {
        hits.clear();
        payload = if utf8 {
            validated_utf8 = framed.validate_utf8_and_find_pair(
                spec.pair.c0,
                spec.pair.c1,
                spec.pair.delta,
                hits,
            )?;
            ChunkPayload::Utf8(&validated_utf8)
        } else {
            find_pair(
                framed.chunk(),
                spec.pair.c0,
                spec.pair.c1,
                spec.pair.delta,
                hits,
            );
            ChunkPayload::Binary(&framed)
        };
        let view = payload.framed();
        verify_anchored_hits(
            view.chunk(),
            view.val_ends(),
            validity.is_nullable.then_some(view.val_to_row()),
            spec,
            hits,
            &mut raw_match,
        );
        if spec.negated { u64::MAX } else { 0 }
    } else {
        payload = if utf8 {
            validated_utf8 = framed.validate_utf8()?;
            ChunkPayload::Utf8(&validated_utf8)
        } else {
            ChunkPayload::Binary(&framed)
        };
        let view = payload.framed();
        let chunk = view.chunk();
        let val_ends = view.val_ends();
        let val_to_row = view.val_to_row();
        let mut start = 4usize;
        if validity.is_nullable {
            for (&end, &row_byte) in val_ends.iter().zip(val_to_row.iter()) {
                let bytes = &chunk[start..end];
                start = end + 4;
                if pred.matches_slice(bytes) {
                    let row = usize::from(row_byte);
                    raw_match[row / 64] |= 1u64 << (row % 64);
                }
            }
        } else {
            debug_assert!(val_ends.len() <= 256);
            let count = val_ends.len().min(256);
            for (val_idx, &end) in val_ends[..count].iter().enumerate() {
                let bytes = &chunk[start..end];
                start = end + 4;
                if pred.matches_slice(bytes) {
                    raw_match[val_idx / 64] |= 1u64 << (val_idx % 64);
                }
            }
        }
        0
    };

    // 3. Combine with validity + null_allowed and append mask bits.
    let null_fill = if null_allowed { u64::MAX } else { 0 };
    let mut pass_words = [0u64; 4];
    let mut pass_count = 0usize;
    for w in 0..validity.num_words {
        let bits = (validity.c_rows - w * 64).min(64);
        let lane_mask = u64::MAX >> (64 - bits);
        let valid_w = validity.valid_words[w] & lane_mask;
        let matched = (raw_match[w] ^ neg_xor) & valid_w;
        let pass = (matched | (!valid_w & null_fill)) & lane_mask;
        pass_words[w] = pass;
        pass_count += pass.count_ones() as usize;
        out.append_word(pass, bits);
    }

    // 4. Emit views only for passing rows when selecting.
    if pass_count > 0 {
        let passing = PassingChunk {
            payload,
            c_rows: validity.c_rows,
            pass_words: &pass_words[..validity.num_words],
            pass_count,
            valid_words: &validity.valid_words,
            is_nullable: validity.is_nullable,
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
    pred: &BytesPredicate,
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
    pred: &BytesPredicate,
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
    pred: &BytesPredicate,
    null_allowed: bool,
    utf8: bool,
    sink: &mut FramedChunkSink<'_, '_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<usize> {
    let is_nullable = valid.is_some();
    let anchor = byte_anchor(pred, false);
    let mut validity = ChunkValidity::new(is_nullable);
    let mut frames = PlainChunkFrames::new();
    let mut cursor = PlainFrameCursor::new(source, pos);
    let mut row_base = 0usize;

    while row_base < rows {
        let c_rows = (rows - row_base).min(PLAIN_CHUNK_CAP);
        validity.reset(valid, row_base, c_rows);

        // 1. Zero-view framing pass over this L1-hot chunk.
        let framed = frames.frame_chunk(
            &mut cursor,
            &mut pos,
            c_rows,
            is_nullable,
            &validity.valid_words,
            utf8,
            truncated,
        )?;

        filter_framed_chunk(
            framed,
            &validity,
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

/// Monomorphized row- and run-level target for [`filter_plain_selected_mask`]
/// avoiding per-row sink enum dispatch and per-value scalar UTF-8 calls.
trait SelectedRowSink {
    fn push_null(&mut self, batch: &mut Batch) -> Result<()>;
    fn on_value(
        &mut self,
        avail: &[u8],
        start: usize,
        len: usize,
        ok: bool,
        batch: &mut Batch,
    ) -> Result<()>;
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards contiguous anchored run into chunked evaluator"
    )]
    fn run_chunked(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        pred: &BytesPredicate,
        null_allowed: bool,
        utf8: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
        hits: &mut Vec<usize>,
    ) -> Result<usize>;
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards contiguous empty-comparison run into specialized walker"
    )]
    fn run_empty(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        want_empty: bool,
        null_allowed: bool,
        utf8: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize>;
}

struct MaskOnlyRowSink<'a> {
    staged: &'a mut StagedUtf8,
    utf8: bool,
}

impl SelectedRowSink for MaskOnlyRowSink<'_> {
    #[inline(always)]
    fn push_null(&mut self, _batch: &mut Batch) -> Result<()> {
        Ok(())
    }

    #[inline(always)]
    fn on_value(
        &mut self,
        avail: &[u8],
        start: usize,
        len: usize,
        _ok: bool,
        _batch: &mut Batch,
    ) -> Result<()> {
        if self.utf8 {
            self.staged.push(&avail[start..start + len])?;
        }
        Ok(())
    }

    #[inline]
    fn run_chunked(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        pred: &BytesPredicate,
        null_allowed: bool,
        utf8: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
        hits: &mut Vec<usize>,
    ) -> Result<usize> {
        if self.utf8 {
            self.staged.flush()?;
        }
        let mut none = ChunkViewSink::None;
        filter_plain_chunked(
            source,
            pos,
            run_len,
            None,
            pred,
            null_allowed,
            utf8,
            &mut none,
            batch,
            out,
            hits,
        )
    }

    #[inline]
    fn run_empty(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        want_empty: bool,
        null_allowed: bool,
        utf8: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize> {
        if self.utf8 {
            self.staged.flush()?;
        }
        walk_plain_empty_none(
            source,
            pos,
            run_len,
            None,
            want_empty,
            null_allowed,
            utf8,
            batch,
            out,
        )
    }
}

struct Utf8DirectPackRowSink<'a, 'b, 'c> {
    views: &'a mut Utf8StagedSink<'b, 'c>,
    est: usize,
}

impl Utf8DirectPackRowSink<'_, '_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        self.views.push_null()?;
        batch.null(1);
        Ok(())
    }

    #[inline(always)]
    fn on_value(
        &mut self,
        avail: &[u8],
        start: usize,
        len: usize,
        ok: bool,
        batch: &mut Batch,
    ) -> Result<()> {
        let slice = &avail[start..start + len];
        if ok {
            if len == 0 {
                self.views.push_empty()?;
            } else {
                self.views.push_direct_pack(slice, self.est.max(len))?;
            }
            batch.valid(1);
        } else {
            self.views.stage_rejected(slice)?;
        }
        Ok(())
    }
}

struct Utf8ZeroCopyRowSink<'a, 'b, 'c> {
    writer: &'a mut Utf8PageViewWriter<'b, 'c>,
}

impl Utf8ZeroCopyRowSink<'_, '_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        self.writer.push_null()?;
        batch.null(1);
        Ok(())
    }

    #[inline(always)]
    fn on_value(
        &mut self,
        avail: &[u8],
        start: usize,
        len: usize,
        ok: bool,
        batch: &mut Batch,
    ) -> Result<()> {
        if ok {
            if len == 0 {
                self.writer.push_empty()?;
            } else {
                self.writer.push_page_slice(avail, start, len)?;
            }
            batch.valid(1);
        } else {
            self.writer.stage_rejected(&avail[start..start + len])?;
        }
        Ok(())
    }
}

/// Row-level sparse-run target used inside a scoped UTF-8 staged batch.
trait SparseRowSink {
    fn push_null(&mut self, batch: &mut Batch) -> Result<()>;
    fn on_value(
        &mut self,
        avail: &[u8],
        start: usize,
        len: usize,
        ok: bool,
        batch: &mut Batch,
    ) -> Result<()>;
}

impl SparseRowSink for Utf8DirectPackRowSink<'_, '_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        Self::push_null(self, batch)
    }

    #[inline(always)]
    fn on_value(
        &mut self,
        avail: &[u8],
        start: usize,
        len: usize,
        ok: bool,
        batch: &mut Batch,
    ) -> Result<()> {
        Self::on_value(self, avail, start, len, ok, batch)
    }
}

impl SparseRowSink for Utf8ZeroCopyRowSink<'_, '_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        Self::push_null(self, batch)
    }

    #[inline(always)]
    fn on_value(
        &mut self,
        avail: &[u8],
        start: usize,
        len: usize,
        ok: bool,
        batch: &mut Batch,
    ) -> Result<()> {
        Self::on_value(self, avail, start, len, ok, batch)
    }
}

#[inline(always)]
fn skip_selected_gap(
    source: &mut dyn PlainSource,
    pos: &mut usize,
    row_pos: usize,
    run_start: usize,
    valid: Option<&[u8]>,
    writer: &mut WordWriter<'_>,
) -> Result<()> {
    if run_start > row_pos {
        let gap = run_start - row_pos;
        writer.push_zeros(gap);
        let skip_vals = match valid {
            Some(v) => count_valid_bits(v, row_pos, gap),
            None => gap,
        };
        if skip_vals > 0 {
            source.skip_values(pos, skip_vals)?;
        }
    }
    Ok(())
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "evaluates one sparse selected PLAIN run into a monomorphized row sink"
)]
fn eval_sparse_run<S: SparseRowSink>(
    source: &mut dyn PlainSource,
    pos: &mut usize,
    run: std::ops::Range<usize>,
    valid: Option<&[u8]>,
    pred: &BytesPredicate,
    want_empty: Option<bool>,
    null_allowed: bool,
    sink: &mut S,
    batch: &mut Batch,
    writer: &mut WordWriter<'_>,
) -> Result<()> {
    let mut cursor = PlainFrameCursor::new(source, *pos);
    let mut avail = cursor.avail();
    let mut p = *pos;
    for r in run {
        if valid.is_some_and(|v| (v[r / 8] >> (r % 8)) & 1 == 0) {
            writer.push_bit(null_allowed);
            if null_allowed {
                sink.push_null(batch)?;
            }
            continue;
        }
        let frame = match try_read_frame(avail, p) {
            Some(frame) => frame,
            None => {
                let frame = cursor.refill_at(p, |_, _, total| truncated(total))?;
                avail = cursor.avail();
                frame
            }
        };
        p = frame.end();
        let ok = match want_empty {
            Some(want) => frame.is_empty() == want,
            None => pred.matches_slice(&avail[frame.start()..frame.end()]),
        };
        sink.on_value(avail, frame.start(), frame.len() as usize, ok, batch)?;
        writer.push_bit(ok);
    }
    *pos = p;
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "drains consecutive sparse selected PLAIN runs inside one staged UTF-8 batch"
)]
fn drain_sparse_runs<S: SparseRowSink, I: Iterator<Item = std::ops::Range<usize>>>(
    source: &mut dyn PlainSource,
    pos: &mut usize,
    row_pos: &mut usize,
    runs: &mut std::iter::Peekable<I>,
    valid: Option<&[u8]>,
    pred: &BytesPredicate,
    want_empty: Option<bool>,
    null_allowed: bool,
    stop_at_fast: bool,
    sink: &mut S,
    batch: &mut Batch,
    writer: &mut WordWriter<'_>,
) -> Result<()> {
    loop {
        let next = if stop_at_fast {
            runs.next_if(|r| r.end - r.start < 16)
        } else {
            runs.next()
        };
        let Some(run) = next else {
            break;
        };
        skip_selected_gap(source, pos, *row_pos, run.start, valid, writer)?;
        let run_end = run.end;
        eval_sparse_run(
            source,
            pos,
            run,
            valid,
            pred,
            want_empty,
            null_allowed,
            sink,
            batch,
            writer,
        )?;
        *row_pos = run_end;
    }
    Ok(())
}

/// Run-level target for UTF-8 selective `PLAIN` scans, isolating fast-path
/// `>= 16`-row runs alongside scoped staged batches for `< 16`-row runs.
trait Utf8SelectedTarget {
    #[expect(
        clippy::too_many_arguments,
        reason = "opens one scoped UTF-8 staged batch for consecutive sparse runs"
    )]
    fn eval_sparse_group<I: Iterator<Item = std::ops::Range<usize>>>(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
        row_pos: &mut usize,
        runs: &mut std::iter::Peekable<I>,
        valid: Option<&[u8]>,
        pred: &BytesPredicate,
        want_empty: Option<bool>,
        null_allowed: bool,
        stop_at_fast: bool,
        batch: &mut Batch,
        writer: &mut WordWriter<'_>,
    ) -> Result<()>;

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards contiguous anchored run into chunked evaluator"
    )]
    fn run_chunked(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        pred: &BytesPredicate,
        null_allowed: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
        hits: &mut Vec<usize>,
    ) -> Result<usize>;

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards contiguous empty-comparison run into specialized walker"
    )]
    fn run_empty(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        want_empty: bool,
        null_allowed: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize>;
}

struct Utf8DirectPackTarget<'a, 'b> {
    dp: &'a mut DirectPackWriter<'b>,
    est: usize,
}

impl Utf8SelectedTarget for Utf8DirectPackTarget<'_, '_> {
    #[inline]
    fn eval_sparse_group<I: Iterator<Item = std::ops::Range<usize>>>(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
        row_pos: &mut usize,
        runs: &mut std::iter::Peekable<I>,
        valid: Option<&[u8]>,
        pred: &BytesPredicate,
        want_empty: Option<bool>,
        null_allowed: bool,
        stop_at_fast: bool,
        batch: &mut Batch,
        writer: &mut WordWriter<'_>,
    ) -> Result<()> {
        let est = self.est;
        self.dp.with_staged(|views| {
            let mut sink = Utf8DirectPackRowSink { views, est };
            drain_sparse_runs(
                source,
                pos,
                row_pos,
                runs,
                valid,
                pred,
                want_empty,
                null_allowed,
                stop_at_fast,
                &mut sink,
                batch,
                writer,
            )
        })
    }

    #[inline]
    fn run_chunked(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        pred: &BytesPredicate,
        null_allowed: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
        hits: &mut Vec<usize>,
    ) -> Result<usize> {
        let mut target = FramedChunkSink::DirectPack {
            dp: self.dp,
            est: self.est,
        };
        filter_plain_chunked_inner(
            source,
            pos,
            run_len,
            None,
            pred,
            null_allowed,
            true,
            &mut target,
            batch,
            out,
            hits,
        )
    }

    #[inline]
    fn run_empty(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        want_empty: bool,
        null_allowed: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize> {
        walk_plain_empty_direct_pack_writer(
            self.dp,
            source,
            pos,
            run_len,
            None,
            want_empty,
            null_allowed,
            true,
            self.est,
            batch,
            out,
        )
    }
}

struct Utf8ZeroCopyTarget<'a, 'b> {
    writer: &'a mut PageViewWriter<'b>,
}

impl Utf8SelectedTarget for Utf8ZeroCopyTarget<'_, '_> {
    #[inline]
    fn eval_sparse_group<I: Iterator<Item = std::ops::Range<usize>>>(
        &mut self,
        source: &mut dyn PlainSource,
        pos: &mut usize,
        row_pos: &mut usize,
        runs: &mut std::iter::Peekable<I>,
        valid: Option<&[u8]>,
        pred: &BytesPredicate,
        want_empty: Option<bool>,
        null_allowed: bool,
        stop_at_fast: bool,
        batch: &mut Batch,
        writer: &mut WordWriter<'_>,
    ) -> Result<()> {
        self.writer.with_staged(|staged| {
            let mut sink = Utf8ZeroCopyRowSink { writer: staged };
            drain_sparse_runs(
                source,
                pos,
                row_pos,
                runs,
                valid,
                pred,
                want_empty,
                null_allowed,
                stop_at_fast,
                &mut sink,
                batch,
                writer,
            )
        })
    }

    #[inline]
    fn run_chunked(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        pred: &BytesPredicate,
        null_allowed: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
        hits: &mut Vec<usize>,
    ) -> Result<usize> {
        let mut target = FramedChunkSink::ZeroCopy(self.writer);
        filter_plain_chunked_inner(
            source,
            pos,
            run_len,
            None,
            pred,
            null_allowed,
            true,
            &mut target,
            batch,
            out,
            hits,
        )
    }

    #[inline]
    fn run_empty(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        want_empty: bool,
        null_allowed: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize> {
        walk_plain_empty_zero_copy(
            self.writer,
            source,
            pos,
            run_len,
            None,
            want_empty,
            null_allowed,
            true,
            batch,
            out,
        )
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "inner loop for UTF-8 selective PLAIN scans reusing caller source, selection, and target"
)]
fn filter_plain_selected_utf8_inner<T: Utf8SelectedTarget>(
    source: &mut dyn PlainSource,
    mut pos: usize,
    rows: usize,
    page_sel: MaskSlice<'_>,
    valid: Option<&[u8]>,
    pred: &BytesPredicate,
    null_allowed: bool,
    target: &mut T,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<(usize, usize)> {
    let mut writer = WordWriter::new(out);
    let mut row_pos = 0usize;
    let want_empty = pred.empty_comparison();
    let has_anchor = byte_anchor(pred, false).is_some();
    let fast_eligible = valid.is_none() && (has_anchor || want_empty.is_some());
    let mut runs = page_sel.runs_in(0, rows).peekable();

    if !fast_eligible {
        target.eval_sparse_group(
            source,
            &mut pos,
            &mut row_pos,
            &mut runs,
            valid,
            pred,
            want_empty,
            null_allowed,
            false,
            batch,
            &mut writer,
        )?;
    } else {
        while let Some(first) = runs.peek() {
            let run_len = first.end - first.start;
            if run_len >= 16 {
                let run = runs.next().expect("peeked run");
                skip_selected_gap(source, &mut pos, row_pos, run.start, None, &mut writer)?;
                writer.flush();
                pos = if has_anchor {
                    target.run_chunked(
                        source,
                        pos,
                        run_len,
                        pred,
                        null_allowed,
                        batch,
                        writer.out,
                        hits,
                    )?
                } else {
                    target.run_empty(
                        source,
                        pos,
                        run_len,
                        want_empty.expect("fast_eligible without anchor requires want_empty"),
                        null_allowed,
                        batch,
                        writer.out,
                    )?
                };
                row_pos = run.end;
            } else {
                target.eval_sparse_group(
                    source,
                    &mut pos,
                    &mut row_pos,
                    &mut runs,
                    None,
                    pred,
                    want_empty,
                    null_allowed,
                    true,
                    batch,
                    &mut writer,
                )?;
            }
        }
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

struct BinaryRowSink<'a, 'b> {
    sink: &'a mut ChunkViewSink<'b>,
}

impl SelectedRowSink for BinaryRowSink<'_, '_> {
    #[inline(always)]
    fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        self.sink.push_null(batch)
    }

    #[inline(always)]
    fn on_value(
        &mut self,
        avail: &[u8],
        start: usize,
        len: usize,
        ok: bool,
        batch: &mut Batch,
    ) -> Result<()> {
        if ok {
            self.sink.push_binary(avail, start, len, batch)?;
        }
        Ok(())
    }

    #[inline]
    fn run_chunked(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        pred: &BytesPredicate,
        null_allowed: bool,
        utf8: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
        hits: &mut Vec<usize>,
    ) -> Result<usize> {
        filter_plain_chunked(
            source,
            pos,
            run_len,
            None,
            pred,
            null_allowed,
            utf8,
            self.sink,
            batch,
            out,
            hits,
        )
    }

    #[inline]
    fn run_empty(
        &mut self,
        source: &mut dyn PlainSource,
        pos: usize,
        run_len: usize,
        want_empty: bool,
        null_allowed: bool,
        utf8: bool,
        batch: &mut Batch,
        out: &mut BitBuilder,
    ) -> Result<usize> {
        walk_plain_empty(
            source,
            pos,
            run_len,
            None,
            want_empty,
            null_allowed,
            utf8,
            self.sink,
            batch,
            out,
        )
    }
}

/// Evaluates `pred` on a narrowed [`MaskSlice`] (`0 < active < rows`) of a
/// `PLAIN` page backed by `source`, skipping unselected gaps without UTF-8 or
/// predicate work, staging scattered UTF-8 checks across gaps in bulk SIMD
/// buffers owned by [`DirectPackWriter::with_staged`],
/// [`PageViewWriter::with_staged`], or [`StagedUtf8`], packing output bits into
/// 64-bit words, and returning `(new_pos, deferred_trailing_value_skips)`.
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
    pred: &BytesPredicate,
    null_allowed: bool,
    utf8: bool,
    sink: &mut ChunkViewSink<'_>,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<(usize, usize)> {
    if !utf8 {
        let mut target = BinaryRowSink { sink };
        return filter_plain_selected_mask_inner(
            source,
            pos,
            rows,
            page_sel,
            valid,
            pred,
            null_allowed,
            false,
            &mut target,
            batch,
            out,
            hits,
        );
    }
    match sink {
        ChunkViewSink::None => StagedUtf8::scope(true, |staged| {
            let mut target = MaskOnlyRowSink { staged, utf8: true };
            filter_plain_selected_mask_inner(
                source,
                pos,
                rows,
                page_sel,
                valid,
                pred,
                null_allowed,
                true,
                &mut target,
                batch,
                out,
                hits,
            )
        }),
        ChunkViewSink::DirectPack { views, est } => {
            let est = *est;
            let mut dp = views.direct_pack_writer();
            dp.try_transaction(|dp| {
                let mut target = Utf8DirectPackTarget { dp, est };
                filter_plain_selected_utf8_inner(
                    source,
                    pos,
                    rows,
                    page_sel,
                    valid,
                    pred,
                    null_allowed,
                    &mut target,
                    batch,
                    out,
                    hits,
                )
            })
        }
        ChunkViewSink::ZeroCopy(writer) => writer.try_transaction(|writer| {
            let mut target = Utf8ZeroCopyTarget { writer };
            filter_plain_selected_utf8_inner(
                source,
                pos,
                rows,
                page_sel,
                valid,
                pred,
                null_allowed,
                &mut target,
                batch,
                out,
                hits,
            )
        }),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "inner loop for filter_plain_selected_mask specialized by row sink"
)]
fn filter_plain_selected_mask_inner<S: SelectedRowSink>(
    source: &mut dyn PlainSource,
    mut pos: usize,
    rows: usize,
    page_sel: MaskSlice<'_>,
    valid: Option<&[u8]>,
    pred: &BytesPredicate,
    null_allowed: bool,
    utf8: bool,
    sink: &mut S,
    batch: &mut Batch,
    out: &mut BitBuilder,
    hits: &mut Vec<usize>,
) -> Result<(usize, usize)> {
    let mut writer = WordWriter::new(out);
    let mut row_pos = 0usize;
    let want_empty = pred.empty_comparison();
    let has_anchor = byte_anchor(pred, false).is_some();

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
            writer.flush();
            pos = sink.run_chunked(
                source,
                pos,
                run_len,
                pred,
                null_allowed,
                utf8,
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
            writer.flush();
            pos = sink.run_empty(
                source,
                pos,
                run_len,
                want_empty,
                null_allowed,
                utf8,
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
            pos = frame.end();
            let ok = match want_empty {
                Some(want) => frame.is_empty() == want,
                None => pred.matches_slice(&avail[frame.start()..frame.end()]),
            };
            sink.on_value(avail, frame.start(), frame.len() as usize, ok, batch)?;
            writer.push_bit(ok);
        }
        row_pos = run_end;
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
