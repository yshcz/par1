//! Run-native dictionary key matching and nullable mask scatter.

use par1_format::errors::Result;
use par1_ir::bit::{BitChunks, BitWordWriter, WordMask, low_bits, read_bits64_at};
use par1_ir::bitmap::BitBuilder;
use par1_kernel::bitops::scatter_bits_by_mask;
use par1_kernel::bitpack::BitPackedSlice;
use par1_kernel::dict::{
    DictKeyPred, match_bitpacked_keys, match_bitpacked_keys_selected, match_dict_runs_all,
    match_dict_runs_selected,
};
use par1_kernel::levels::{BoundLevel, Checkpoint};
use par1_kernel::rle::{BoundHybrid, Run};

use crate::selection::{
    MaskSlice, NullableChunkOp, NullableFilterOp, NullableWord, for_each_nullable_chunk,
    for_each_nullable_filter_chunk,
};
use crate::value::dict_filter::{DICT_KEY_CHUNK, DictMaskCache, dict_stream_eof};
use crate::value::extent::{ExtentMask, PageExtent};

/// Chunk size (4096 rows = 64 output words) for fused dense bit-packed
/// dictionary predicate evaluation.
const DICT_MATCH_CHUNK: usize = 4096;

/// Zero-cost row selection mask governing a dictionary scan span.
trait RowMask: Copy {
    /// Whether every row in the span is unconditionally selected.
    const ALL: bool;

    /// Number of rows covered by this span.
    fn len(self) -> usize;

    /// Returns the underlying selection mask slice when `!Self::ALL`.
    fn mask_slice(&self) -> Option<MaskSlice<'_>>;

    /// Returns whether any row in `offset..offset + len` is selected.
    fn any_in(self, offset: usize, len: usize) -> bool;

    /// Returns up to `max_bits` (`<= 64`) selection bits starting at `offset`,
    /// with bits at positions `>= width` cleared.
    fn word_at(self, offset: usize, max_bits: usize) -> (u64, usize);

    /// Appends `len` selection bits starting at `offset` to `out`.
    fn append_range(self, offset: usize, len: usize, out: &mut BitBuilder);

    /// Evaluates `len` bit-packed dictionary keys starting at `bp_offset` in
    /// `data` under selection slice `sel_offset..sel_offset + len`, appending
    /// `len` match bits (cleared on unselected rows) to `out`.
    #[expect(
        clippy::too_many_arguments,
        reason = "forwards bit-packed run parameters without heap allocation"
    )]
    fn match_bitpacked(
        self,
        sel_offset: usize,
        bit_width: u8,
        data: BitPackedSlice<'_>,
        bp_offset: usize,
        len: usize,
        cache: &DictMaskCache,
        pred: DictKeyPred<'_>,
        words: &mut [u64; DICT_MATCH_CHUNK.div_ceil(64)],
        out: &mut BitBuilder,
    ) -> Result<()>;
}

/// Selection mask representing every row in `0..self.0`.
#[derive(Clone, Copy)]
struct AllRows(usize);

impl RowMask for AllRows {
    const ALL: bool = true;

    #[inline(always)]
    fn len(self) -> usize {
        self.0
    }

    #[inline(always)]
    fn mask_slice(&self) -> Option<MaskSlice<'_>> {
        None
    }

    #[inline(always)]
    fn any_in(self, _offset: usize, len: usize) -> bool {
        len > 0
    }

    #[inline(always)]
    fn word_at(self, offset: usize, max_bits: usize) -> (u64, usize) {
        let width = (self.0 - offset).min(max_bits).min(64);
        (low_bits(width as u32), width)
    }

    #[inline(always)]
    fn append_range(self, _offset: usize, len: usize, out: &mut BitBuilder) {
        out.append_n(len, true);
    }

    #[inline]
    fn match_bitpacked(
        self,
        _sel_offset: usize,
        bit_width: u8,
        data: BitPackedSlice<'_>,
        bp_offset: usize,
        len: usize,
        cache: &DictMaskCache,
        pred: DictKeyPred<'_>,
        words: &mut [u64; DICT_MATCH_CHUNK.div_ceil(64)],
        out: &mut BitBuilder,
    ) -> Result<()> {
        if bit_width == 1 && cache.dict_len() == 2 {
            match (pred.matches(0), pred.matches(1)) {
                (false, false) => out.append_n(len, false),
                (true, true) => out.append_n(len, true),
                (false, true) => {
                    for (w, width) in BitChunks::new(data.data(), bp_offset, len).iter_sized() {
                        out.append_word(w, width);
                    }
                }
                (true, false) => {
                    for (w, width) in BitChunks::new(data.data(), bp_offset, len).iter_sized() {
                        out.append_word((!w) & low_bits(width as u32), width);
                    }
                }
            }
            return Ok(());
        }
        let mut pos = 0usize;
        while pos < len {
            let chunk = (len - pos).min(DICT_MATCH_CHUNK);
            let n_words = chunk.div_ceil(64);
            match_bitpacked_keys(
                bit_width,
                data,
                bp_offset + pos,
                chunk,
                cache.dict_len(),
                pred,
                &mut words[..n_words],
            )?;
            if cache.match_count() == 0 {
                out.append_n(chunk, false);
            } else {
                out.append_words(&words[..n_words], chunk);
            }
            pos += chunk;
        }
        Ok(())
    }
}

impl RowMask for MaskSlice<'_> {
    const ALL: bool = false;

    #[inline(always)]
    fn len(self) -> usize {
        MaskSlice::len(&self)
    }

    #[inline(always)]
    fn mask_slice(&self) -> Option<MaskSlice<'_>> {
        Some(*self)
    }

    #[inline(always)]
    fn any_in(self, offset: usize, len: usize) -> bool {
        MaskSlice::any_in(&self, offset, len)
    }

    #[inline(always)]
    fn word_at(self, offset: usize, max_bits: usize) -> (u64, usize) {
        let (raw_w, raw_len) = MaskSlice::word_at(&self, offset);
        let width = raw_len.min(max_bits);
        (raw_w & low_bits(width as u32), width)
    }

    #[inline]
    fn append_range(self, offset: usize, len: usize, out: &mut BitBuilder) {
        let mut done = 0usize;
        while done < len {
            let (w, width) = RowMask::word_at(self, offset + done, len - done);
            out.append_word(w, width);
            done += width;
        }
    }

    #[inline]
    fn match_bitpacked(
        self,
        sel_offset: usize,
        bit_width: u8,
        data: BitPackedSlice<'_>,
        bp_offset: usize,
        len: usize,
        cache: &DictMaskCache,
        pred: DictKeyPred<'_>,
        _words: &mut [u64; DICT_MATCH_CHUNK.div_ceil(64)],
        out: &mut BitBuilder,
    ) -> Result<()> {
        if !self.any_in(sel_offset, len) {
            out.append_n(len, false);
            return Ok(());
        }
        let sel = WordMask::try_new(self.words(), self.bit_offset() + sel_offset, len)?;
        match_bitpacked_keys_selected(
            bit_width,
            data,
            bp_offset,
            len,
            sel,
            cache.dict_len(),
            pred,
            out,
        )
    }
}

/// Evaluates `count` non-null dictionary indices governed by
/// `sel[sel_off..sel_off + count]`, appending `count` result bits (cleared on
/// unselected rows) to `out`.
fn match_dense_keys<M: RowMask>(
    indices: &mut BoundHybrid<'_>,
    sel: M,
    sel_off: usize,
    count: usize,
    cache: &DictMaskCache,
    out: &mut BitBuilder,
) -> Result<()> {
    let bit_width = indices.bit_width();
    let pred = cache.as_key_pred();
    if (1..=8).contains(&bit_width) {
        if M::ALL {
            match_dict_runs_all(indices, count, cache.dict_len(), pred, false, out)?
                .ok_or_else(|| dict_stream_eof(count))?;
            return Ok(());
        }
        if let Some(ms) = sel.mask_slice() {
            let wm = WordMask::try_new(ms.words(), ms.bit_offset() + sel_off, count)?;
            if !match_dict_runs_selected(indices, wm, cache.dict_len(), pred, out)? {
                return Err(dict_stream_eof(count));
            }
            return Ok(());
        }
    }
    let mut words = [0u64; DICT_MATCH_CHUNK.div_ceil(64)];
    let mut left = count;
    while left > 0 {
        let cur_row = count - left;
        let Some(run) = indices.next_run(left)? else {
            return Err(dict_stream_eof(count));
        };
        match run {
            Run::Rle { value, len } => {
                if !sel.any_in(sel_off + cur_row, len) {
                    out.append_n(len, false);
                } else if cache.check_key(value)? {
                    sel.append_range(sel_off + cur_row, len, out);
                } else {
                    out.append_n(len, false);
                }
                left -= len;
            }
            Run::BitPacked { data, offset, len } => {
                sel.match_bitpacked(
                    sel_off + cur_row,
                    bit_width,
                    data,
                    offset,
                    len,
                    cache,
                    pred,
                    &mut words,
                    out,
                )?;
                left -= len;
            }
        }
    }
    Ok(())
}

struct CompactRowMaskOp<'a> {
    writer: BitWordWriter<&'a mut [u64]>,
    selected: usize,
}

impl NullableChunkOp for CompactRowMaskOp<'_> {
    #[inline(always)]
    fn on_word(&mut self, w: NullableWord) -> Result<()> {
        if w.valid_count != 0 {
            self.selected += w.dense_sel_word.count_ones() as usize;
            self.writer
                .push_bits(w.dense_sel_word, w.valid_count as u32);
        }
        Ok(())
    }
}

/// Compacts row-level `sel[row_off..row_off + chunk_rows]` onto the valid
/// positions of `v_bytes`, writing packed 64-bit words into `dense_sel` and
/// returning the number of selected valid rows.
#[inline]
fn compact_row_mask<M: RowMask>(
    v_bytes: &[u8],
    chunk_rows: usize,
    sel: M,
    row_off: usize,
    dense_sel: &mut [u64],
) -> Result<usize> {
    let mut op = CompactRowMaskOp {
        writer: BitWordWriter::new(dense_sel),
        selected: 0,
    };
    for_each_nullable_chunk::<false, _>(
        v_bytes,
        chunk_rows,
        sel.mask_slice().map(|m| (m, row_off)),
        &mut op,
    )?;
    op.writer.finish();
    Ok(op.selected)
}

struct ScatterRowMaskOp<'a> {
    d_bytes: &'a [u8],
    out: &'a mut BitBuilder,
    dense_total: usize,
}

impl NullableFilterOp for ScatterRowMaskOp<'_> {
    #[inline(always)]
    fn match_dense(&mut self, w: NullableWord) -> Result<u64> {
        Ok(if w.valid_count == 0 {
            0
        } else {
            read_bits64_at(self.d_bytes, w.dense_pos, w.valid_count)
        })
    }

    #[inline(always)]
    fn emit_row(&mut self, w: NullableWord, _dense_match: u64, row_hit: u64) -> Result<()> {
        self.out.append_word(row_hit, w.width);
        self.dense_total = w.dense_pos + w.valid_count;
        Ok(())
    }
}

/// Scatters `valid` dense match bits from `d_bytes` across `chunk_rows`
/// nullable rows governed by `v_bytes` and intersects the result with
/// `sel[row_off..row_off + chunk_rows]`.
#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper borrowing chunk validity, dense matches, and output"
)]
fn scatter_row_mask<M: RowMask>(
    v_bytes: &[u8],
    chunk_rows: usize,
    valid: usize,
    d_bytes: &[u8],
    sel: M,
    row_off: usize,
    null_matches: bool,
    out: &mut BitBuilder,
) -> Result<()> {
    let mut op = ScatterRowMaskOp {
        d_bytes,
        out,
        dense_total: 0,
    };
    for_each_nullable_filter_chunk(
        v_bytes,
        chunk_rows,
        sel.mask_slice().map(|m| (m, row_off)),
        null_matches,
        &mut op,
    )?;
    debug_assert_eq!(op.dense_total, valid);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers to avoid allocations"
)]
fn match_nullable_dict_keys<M: RowMask>(
    levels: &mut BoundLevel<'_>,
    indices: &mut BoundHybrid<'_>,
    sel: M,
    start_row: usize,
    cache: &DictMaskCache,
    scratch_validity: &mut BitBuilder,
    scratch_dense: &mut BitBuilder,
    out: &mut BitBuilder,
) -> Result<usize> {
    let total = sel.len();
    let null_matches = cache.passes_null();
    // When `sel` is dense (> 12.5% selected, i.e., > 8 bits per 64-row word on
    // average, well above `match_bitpacked_keys_selected`'s sparse threshold of
    // 4), nearly every word runs bulk `match_bitpacked_keys` anyway. Decode all
    // remaining validity levels and match the dense key stream in one bulk pass
    // (rewinding via `checkpoint` if an unselected key triggers OOB), avoiding
    // per-256-row `compact_row_mask` and unaligned head/tail loops.
    if !M::ALL
        && let Some(ms) = sel.mask_slice()
        && total - start_row > DICT_KEY_CHUNK
        && ms.selected().saturating_mul(8) > ms.len()
    {
        let rem = total - start_row;
        let bulk = levels.checkpoint(|lvl| {
            scratch_validity.truncate(0);
            let nulls = lvl.decode_validity(rem, scratch_validity)?;
            let valid = rem - nulls;
            if valid == 0 {
                if null_matches {
                    sel.append_range(start_row, rem, out);
                } else {
                    out.append_n(rem, false);
                }
                return Ok(Checkpoint::Keep(Some(0usize)));
            }
            let ok = indices.checkpoint(|idx| {
                scratch_dense.truncate(0);
                match match_dense_keys(idx, AllRows(valid), 0, valid, cache, scratch_dense) {
                    Ok(()) => Ok(Checkpoint::Keep(true)),
                    Err(_) => Ok(Checkpoint::Rewind {
                        value: false,
                        advance: 0,
                    }),
                }
            })?;
            if !ok {
                return Ok(Checkpoint::Rewind {
                    value: None,
                    advance: 0,
                });
            }
            if nulls == 0 {
                let mut sub = 0usize;
                for (dw, width) in BitChunks::new(scratch_dense.as_slice(), 0, rem).iter_sized() {
                    let (sw, _) = sel.word_at(start_row + sub, width);
                    out.append_word(dw & sw, width);
                    sub += width;
                }
            } else {
                scatter_row_mask(
                    scratch_validity.as_slice(),
                    rem,
                    valid,
                    scratch_dense.as_slice(),
                    sel,
                    start_row,
                    null_matches,
                    out,
                )?;
            }
            Ok(Checkpoint::Keep(Some(valid)))
        })?;
        if let Some(consumed) = bulk {
            return Ok(consumed);
        }
    }
    let mut consumed_dense = 0usize;
    let mut row = start_row;
    while row < total {
        let chunk_rows = if M::ALL {
            total - row
        } else {
            (total - row).min(DICT_KEY_CHUNK)
        };
        if !sel.any_in(row, chunk_rows) {
            let skip_dense = levels.count_max(chunk_rows)?;
            if skip_dense > 0 {
                indices.skip(skip_dense)?;
                consumed_dense += skip_dense;
            }
            out.append_n(chunk_rows, false);
            row += chunk_rows;
            continue;
        }
        scratch_validity.truncate(0);
        let nulls = levels.decode_validity(chunk_rows, scratch_validity)?;
        let valid = chunk_rows - nulls;
        if nulls == 0 {
            match_dense_keys(indices, sel, row, chunk_rows, cache, out)?;
            consumed_dense += chunk_rows;
            row += chunk_rows;
            continue;
        }
        if valid == 0 {
            if null_matches {
                sel.append_range(row, chunk_rows, out);
            } else {
                out.append_n(chunk_rows, false);
            }
            row += chunk_rows;
            continue;
        }

        if M::ALL {
            scratch_dense.truncate(0);
            match_dense_keys(indices, AllRows(valid), 0, valid, cache, scratch_dense)?;
            consumed_dense += valid;
            scatter_bits_by_mask(
                scratch_dense.as_slice(),
                0,
                BitChunks::new(scratch_validity.as_slice(), 0, chunk_rows),
                null_matches,
                out,
            )?;
            row += chunk_rows;
            continue;
        }

        let v_bytes = scratch_validity.as_slice();
        let mut dense_sel = [0u64; DICT_KEY_CHUNK.div_ceil(64)];
        let d_selected = compact_row_mask(v_bytes, chunk_rows, sel, row, &mut dense_sel)?;
        if d_selected == 0 {
            indices.skip(valid)?;
            consumed_dense += valid;
            if null_matches {
                let mut sub = 0usize;
                for (v_w, width) in BitChunks::new(v_bytes, 0, chunk_rows).iter_sized() {
                    let (sel_w, _) = sel.word_at(row + sub, width);
                    out.append_word(sel_w & !v_w, width);
                    sub += width;
                }
            } else {
                out.append_n(chunk_rows, false);
            }
            row += chunk_rows;
            continue;
        }

        scratch_dense.truncate(0);
        let dense_mask = MaskSlice::from_words(&dense_sel, valid);
        match_dense_keys(indices, dense_mask, 0, valid, cache, scratch_dense)?;
        consumed_dense += valid;
        scatter_row_mask(
            v_bytes,
            chunk_rows,
            valid,
            scratch_dense.as_slice(),
            sel,
            row,
            null_matches,
            out,
        )?;
        row += chunk_rows;
    }
    Ok(consumed_dense)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers to avoid allocations"
)]
fn match_dict_keys_impl<M: RowMask>(
    nullable: bool,
    levels: &mut BoundLevel<'_>,
    indices: &mut BoundHybrid<'_>,
    sel: M,
    cache: &DictMaskCache,
    scratch_validity: &mut BitBuilder,
    scratch_dense: &mut BitBuilder,
    out: &mut BitBuilder,
) -> Result<usize> {
    let total = sel.len();
    if total == 0 {
        return Ok(0);
    }
    if !nullable {
        match_dense_keys(indices, sel, 0, total, cache, out)?;
        return Ok(total);
    }
    let leading = levels.skip_max_runs(total)?;
    if leading > 0 {
        if sel.any_in(0, leading) {
            match_dense_keys(indices, sel, 0, leading, cache, out)?;
        } else {
            indices.skip(leading)?;
            out.append_n(leading, false);
        }
    }
    if leading == total {
        return Ok(total);
    }
    let rest = match_nullable_dict_keys(
        levels,
        indices,
        sel,
        leading,
        cache,
        scratch_validity,
        scratch_dense,
        out,
    )?;
    Ok(leading + rest)
}

/// Evaluates `n` rows of dictionary indices combined with definition levels,
/// returning the number of non-null indices consumed from `indices`.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers to avoid allocations"
)]
fn match_dict_keys(
    nullable: bool,
    levels: &mut BoundLevel<'_>,
    indices: &mut BoundHybrid<'_>,
    n: usize,
    cache: &DictMaskCache,
    scratch_validity: &mut BitBuilder,
    scratch_dense: &mut BitBuilder,
    out: &mut BitBuilder,
) -> Result<usize> {
    match_dict_keys_impl(
        nullable,
        levels,
        indices,
        AllRows(n),
        cache,
        scratch_validity,
        scratch_dense,
        out,
    )
}

/// Evaluates `sel.len()` rows of dictionary indices under a narrowed selection
/// mask `sel`, returning the number of non-null indices consumed from `indices`.
/// Unselected rows are cleared to `false` in `out` without unpacking their keys.
#[expect(
    clippy::too_many_arguments,
    reason = "internal helper reusing caller scratch buffers to avoid allocations"
)]
pub(crate) fn match_dict_keys_selected(
    nullable: bool,
    levels: &mut BoundLevel<'_>,
    indices: &mut BoundHybrid<'_>,
    sel: MaskSlice<'_>,
    cache: &DictMaskCache,
    scratch_validity: &mut BitBuilder,
    scratch_dense: &mut BitBuilder,
    out: &mut BitBuilder,
) -> Result<usize> {
    match_dict_keys_impl(
        nullable,
        levels,
        indices,
        sel,
        cache,
        scratch_validity,
        scratch_dense,
        out,
    )
}

/// Reusable scratch and filter context for evaluating one [`PageExtent`]
/// against a dictionary-encoded page's levels and index stream.
pub(crate) struct DictMatchCtl<'a> {
    pub(crate) nullable: bool,
    pub(crate) cache: &'a DictMaskCache,
    pub(crate) scratch_validity: &'a mut BitBuilder,
    pub(crate) scratch_dense: &'a mut BitBuilder,
    pub(crate) out: &'a mut BitBuilder,
}

/// Evaluates `demand` against `level_dec` and `indices`, appending
/// `demand.len` match bits to `ctl.out` and returning the count of non-null
/// indices consumed. When `peek` is `true`, non-hole demands clone `level_dec`
/// and `indices` locally so the caller's cursors remain untouched (returning
/// `0`).
#[inline]
pub(crate) fn match_dict_extent(
    level_dec: &mut BoundLevel<'_>,
    indices: &mut BoundHybrid<'_>,
    demand: PageExtent<'_>,
    peek: bool,
    ctl: &mut DictMatchCtl<'_>,
) -> Result<usize> {
    if matches!(demand.mask, ExtentMask::Hole) {
        let skipped = if !peek && !demand.is_page_tail {
            let dense = if demand.len == 0 || !ctl.nullable {
                demand.len
            } else {
                level_dec.count_max(demand.len)?
            };
            if dense > 0 {
                indices.skip(dense)?;
            }
            dense
        } else {
            0
        };
        ctl.out.append_n(demand.len, false);
        return Ok(skipped);
    }

    let mut run =
        |level_dec: &mut BoundLevel<'_>, indices: &mut BoundHybrid<'_>| -> Result<usize> {
            match demand.mask {
                ExtentMask::Full => match_dict_keys(
                    ctl.nullable,
                    level_dec,
                    indices,
                    demand.len,
                    ctl.cache,
                    ctl.scratch_validity,
                    ctl.scratch_dense,
                    ctl.out,
                ),
                ExtentMask::Masked { active, dead_tail } => {
                    let valid = match_dict_keys_selected(
                        ctl.nullable,
                        level_dec,
                        indices,
                        active,
                        ctl.cache,
                        ctl.scratch_validity,
                        ctl.scratch_dense,
                        ctl.out,
                    )?;
                    if dead_tail > 0 {
                        debug_assert!(demand.is_page_tail);
                        ctl.out.append_n(dead_tail, false);
                    }
                    Ok(valid)
                }
                ExtentMask::Hole | ExtentMask::Runs { .. } => unreachable!(),
            }
        };
    if peek {
        let mut forked_levels = level_dec.fork();
        let mut forked_indices = indices.fork();
        let _ = run(
            &mut forked_levels.as_bound(),
            &mut forked_indices.as_bound(),
        )?;
        Ok(0)
    } else {
        run(level_dec, indices)
    }
}
