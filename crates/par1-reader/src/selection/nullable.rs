//! Dispatched nullable 64-bit word trampolines built atop
//! [`par1_kernel::dispatch::dispatch_tiers!`] (`Avx2FastBmi2, Baseline`).
//!
//! Each trampoline runs `token.pext_u64` ahead of the caller closure (and, in
//! [`for_each_nullable_filter_chunk`], `token.pdep_u64` on the dense result
//! word returned by `match_dense`) inside an `#[inline(always)]`
//! [`KernelRunner::run`] body, avoiding per-site `BitOpsRunner` boilerplate and
//! higher-ranked closures while keeping hardware bit-manipulation instructions
//! inside the dispatched target-feature region.

use par1_format::errors::Result;
use par1_ir::bit::{BitChunks, low_bits};
use par1_kernel::dispatch::{CpuToken, KernelRunner};
use par1_kernel::dispatch_tiers;

use super::MaskSlice;

/// One 1..=64-row validity word decoded inside [`for_each_nullable_chunk`] or
/// [`for_each_nullable_filter_chunk`].
#[derive(Clone, Copy)]
pub(crate) struct NullableWord {
    /// Number of logical rows in this word (`1..=64`).
    pub(crate) width: usize,
    /// Validity bitmap word for `sub..sub + width` (bits `>= width` cleared).
    pub(crate) valid_word: u64,
    /// Count of set (non-null) bits in `valid_word`.
    pub(crate) valid_count: usize,
    /// Cumulative non-null count preceding `sub`.
    pub(crate) dense_pos: usize,
    /// Row selection word for `sub..sub + width` (all low `width` bits set when
    /// no selection mask is passed).
    pub(crate) sel_word: u64,
    /// Selection bits compressed onto the non-null positions of `valid_word`
    /// (`pext_u64(sel_word, valid_word)`).
    pub(crate) dense_sel_word: u64,
    /// Validity bits compressed onto the selected positions of `sel_word`
    /// (`pext_u64(valid_word, sel_word)`) when `SLOT_VALID` is enabled; `0`
    /// otherwise.
    pub(crate) slot_valid_word: u64,
}

#[inline(always)]
fn build_nullable_word<const SLOT_VALID: bool, T: CpuToken>(
    token: T,
    sub: usize,
    width: usize,
    valid_word: u64,
    dense_pos: usize,
    sel: Option<(MaskSlice<'_>, usize)>,
) -> NullableWord {
    let width_mask = low_bits(width as u32);
    let valid_count = valid_word.count_ones() as usize;
    let (sel_word, dense_sel_word, slot_valid_word) = match sel {
        None => {
            let dense_sel = low_bits(valid_count as u32);
            let slot_valid = if SLOT_VALID { valid_word } else { 0 };
            (width_mask, dense_sel, slot_valid)
        }
        Some((mask, base)) => {
            let sel_word = mask.word_at(base + sub).0 & width_mask;
            let sel_valid = sel_word & valid_word;
            let dense_sel = if valid_count == width {
                sel_word
            } else if sel_valid == 0 {
                0
            } else {
                token.pext_u64(sel_word, valid_word)
            };
            let slot_valid = if SLOT_VALID {
                if sel_valid == sel_word {
                    low_bits(sel_word.count_ones())
                } else if sel_valid == 0 {
                    0
                } else {
                    token.pext_u64(valid_word, sel_word)
                }
            } else {
                0
            };
            (sel_word, dense_sel, slot_valid)
        }
    };
    NullableWord {
        width,
        valid_word,
        valid_count,
        dense_pos,
        sel_word,
        dense_sel_word,
        slot_valid_word,
    }
}

/// Walks the `len` validity bits in `valid_bytes` in 64-row words inside a
/// dispatched `Avx2FastBmi2, Baseline` trampoline, computing compressed
/// selection bits via `token.pext_u64` (and compressed slot-validity bits when
/// `SLOT_VALID` is `true`) before calling `on_word`.
#[inline]
pub(crate) fn for_each_nullable_chunk<const SLOT_VALID: bool, F>(
    valid_bytes: &[u8],
    len: usize,
    sel: Option<(MaskSlice<'_>, usize)>,
    on_word: F,
) -> Result<()>
where
    F: FnMut(NullableWord) -> Result<()>,
{
    struct Runner<'a, 'm, const SLOT_VALID: bool, F> {
        valid_bytes: &'a [u8],
        len: usize,
        sel: Option<(MaskSlice<'m>, usize)>,
        on_word: F,
    }

    impl<const SLOT_VALID: bool, F> KernelRunner for Runner<'_, '_, SLOT_VALID, F>
    where
        F: FnMut(NullableWord) -> Result<()>,
    {
        type Output = Result<()>;

        #[inline(always)]
        fn run<T: CpuToken>(mut self, token: T) -> Self::Output {
            let mut sub = 0usize;
            let mut dense_pos = 0usize;
            for (valid_word, width) in BitChunks::new(self.valid_bytes, 0, self.len).iter_sized() {
                let word = build_nullable_word::<SLOT_VALID, T>(
                    token, sub, width, valid_word, dense_pos, self.sel,
                );
                (self.on_word)(word)?;
                dense_pos += word.valid_count;
                sub += width;
            }
            Ok(())
        }
    }

    let runner: Runner<'_, '_, SLOT_VALID, F> = Runner {
        valid_bytes,
        len,
        sel,
        on_word,
    };
    dispatch_tiers!(runner; Avx2FastBmi2, Baseline)
}

/// Filter variant of [`for_each_nullable_chunk`]: for each 64-row word of
/// `valid_bytes[0..len]`, compresses row selection onto non-null lanes via
/// `token.pext_u64`, invokes `match_dense` to obtain the dense match word,
/// deposits those bits back into row order via `token.pdep_u64`, merges nulls
/// when `null_allowed` is `true`, masks by `sel_word`, and calls `emit_row`
/// with `(word, dense_match, row_hit)`.
///
/// Mutable caller state is threaded through `state` so `match_dense` and
/// `emit_row` do not contend on overlapping mutable captures.
#[inline]
pub(crate) fn for_each_nullable_filter_chunk<S, FMatch, FEmit>(
    valid_bytes: &[u8],
    len: usize,
    sel: Option<(MaskSlice<'_>, usize)>,
    null_allowed: bool,
    state: &mut S,
    match_dense: FMatch,
    emit_row: FEmit,
) -> Result<()>
where
    FMatch: FnMut(&mut S, NullableWord) -> Result<u64>,
    FEmit: FnMut(&mut S, NullableWord, u64, u64) -> Result<()>,
{
    struct Runner<'a, 'm, 's, S, FMatch, FEmit> {
        valid_bytes: &'a [u8],
        len: usize,
        sel: Option<(MaskSlice<'m>, usize)>,
        null_allowed: bool,
        state: &'s mut S,
        match_dense: FMatch,
        emit_row: FEmit,
    }

    impl<S, FMatch, FEmit> KernelRunner for Runner<'_, '_, '_, S, FMatch, FEmit>
    where
        FMatch: FnMut(&mut S, NullableWord) -> Result<u64>,
        FEmit: FnMut(&mut S, NullableWord, u64, u64) -> Result<()>,
    {
        type Output = Result<()>;

        #[inline(always)]
        fn run<T: CpuToken>(mut self, token: T) -> Self::Output {
            let mut sub = 0usize;
            let mut dense_pos = 0usize;
            for (valid_word, width) in BitChunks::new(self.valid_bytes, 0, self.len).iter_sized() {
                let word = build_nullable_word::<false, T>(
                    token, sub, width, valid_word, dense_pos, self.sel,
                );
                let dense_match = (self.match_dense)(self.state, word)?;
                let width_mask = low_bits(width as u32);
                let mut row_match = if word.valid_count == width {
                    dense_match & width_mask
                } else if word.valid_count == 0 {
                    0
                } else {
                    token.pdep_u64(dense_match, valid_word)
                };
                if self.null_allowed {
                    row_match |= (!valid_word) & width_mask;
                }
                let row_hit = row_match & word.sel_word;
                (self.emit_row)(self.state, word, dense_match, row_hit)?;
                dense_pos += word.valid_count;
                sub += width;
            }
            Ok(())
        }
    }

    dispatch_tiers!(
        Runner {
            valid_bytes,
            len,
            sel,
            null_allowed,
            state,
            match_dense,
            emit_row,
        };
        Avx2FastBmi2,
        Baseline
    )
}
