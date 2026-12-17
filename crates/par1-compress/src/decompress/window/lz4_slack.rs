//! Sealed trailing-slack LZ4 wild-copy output window ([`SlackWindow`]) and
//! linear sequence step handles ([`SlackStep`], [`MatchStep`], [`MatchSrc`]).

use std::mem::MaybeUninit;

use super::super::isa::IsaToken;
use super::super::pattern::{PATTERN_PERIOD_32, pattern32};
use super::match_window::MatchWindow;

impl MatchWindow<'_> {
    /// Runs `f` over a trailing-slack [`SlackWindow`] guaranteeing at least 64
    /// unwritten destination bytes on every step before `target`, committing
    /// the final cursor on return.
    #[inline(always)]
    pub(in crate::decompress) fn with_slack_window<R>(
        &mut self,
        target: usize,
        f: impl FnOnce(&mut SlackWindow<'_>) -> R,
    ) -> Option<R> {
        let op_limit = self.buf.len().checked_sub(64)?.min(target);
        if self.written >= op_limit {
            return None;
        }
        let mut window = SlackWindow {
            buf: self.buf,
            written: self.written,
            op_limit,
        };
        let out = f(&mut window);
        let written = window.written;
        debug_assert!(written >= self.written && written <= self.buf.len());
        self.written = written;
        Some(out)
    }
}

/// Sealed LZ4 wild-copy output window hoisting the 64-byte trailing-slack
/// invariant (`written < op_limit <= buf.len() - 64`) out of sequence bodies.
pub(in crate::decompress) struct SlackWindow<'a> {
    buf: &'a mut [MaybeUninit<u8>],
    written: usize,
    op_limit: usize,
}

/// Linear sequence handle guaranteeing at least 64 unwritten trailing bytes.
pub(in crate::decompress) struct SlackStep<'z, 'a> {
    window: &'z mut SlackWindow<'a>,
}

/// Linear post-literal handle guaranteeing `buf[..op]` is initialized and at
/// least 50 unwritten trailing bytes remain.
pub(in crate::decompress) struct MatchStep<'z, 'a> {
    window: &'z mut SlackWindow<'a>,
    op: usize,
}

/// Linear match-source handle sealing `1 <= offset <= op` and `src_off = op - offset`.
pub(in crate::decompress) struct MatchSrc<'z, 'a> {
    window: &'z mut SlackWindow<'a>,
    op: usize,
    src_off: usize,
    offset: usize,
}

impl<'a> SlackWindow<'a> {
    #[inline(always)]
    pub(in crate::decompress) fn begin_step(&mut self) -> Option<SlackStep<'_, 'a>> {
        (self.written < self.op_limit).then_some(SlackStep { window: self })
    }
}

impl<'z, 'a> SlackStep<'z, 'a> {
    /// Wild-copies 16 bytes from `src16` and advances the pending cursor by
    /// `lit_len` (`< 15`), transitioning to [`MatchStep`] with `>= 50` slack.
    #[inline(always)]
    pub(in crate::decompress) fn write_lit16(
        self,
        src16: &[u8; 16],
        lit_len: usize,
    ) -> MatchStep<'z, 'a> {
        assert!(lit_len < 15);
        let op = self.window.written;
        // SAFETY: [invariant] `SlackStep` guarantees `buf.len() - op >= 64 >= 16`;
        // `src16` and `buf` are disjoint.
        #[expect(
            unsafe_code,
            reason = "wild 16-byte literal copy in trailing-slack SlackWindow"
        )]
        unsafe {
            std::ptr::copy_nonoverlapping(
                src16.as_ptr().cast::<MaybeUninit<u8>>(),
                self.window.buf.as_mut_ptr().add(op),
                16,
            );
        }
        MatchStep {
            window: self.window,
            op: op + lit_len,
        }
    }

    /// Wild-copies `lit_len` bytes in 32-byte chunks when `src` retains at
    /// least 32 trailing bytes and `buf` retains at least 64 trailing bytes,
    /// returning the post-literal [`MatchStep`], trailing 16-bit offset, and
    /// remaining input slice after the offset.
    #[inline(always)]
    pub(in crate::decompress) fn write_lit_long<'s>(
        self,
        src: &'s [u8],
        lit_len: usize,
    ) -> Option<(MatchStep<'z, 'a>, usize, &'s [u8])> {
        let op = self.window.written;
        let dst_rem = self.window.buf.len() - op;
        let src_lim = src.len().checked_sub(32)?;
        if lit_len > src_lim || lit_len > dst_rem.saturating_sub(64) {
            return None;
        }
        // SAFETY: [local] `lit_len + 32 <= src.len()` and `lit_len + 64 <= dst_rem`
        // keep every 32-byte wild copy and the trailing 2-byte offset read in bounds.
        #[expect(
            unsafe_code,
            reason = "wild 32-byte literal loop in trailing-slack SlackWindow"
        )]
        let offset = unsafe {
            let src_ptr = src.as_ptr().cast::<MaybeUninit<u8>>();
            let dst_ptr = self.window.buf.as_mut_ptr().add(op);
            let mut copied = 0usize;
            while copied < lit_len {
                std::ptr::copy(src_ptr.add(copied), dst_ptr.add(copied), 32);
                copied += 32;
            }
            usize::from(u16::from_le(
                src.as_ptr().add(lit_len).cast::<u16>().read_unaligned(),
            ))
        };
        Some((
            MatchStep {
                window: self.window,
                op: op + lit_len,
            },
            offset,
            &src[lit_len + 2..],
        ))
    }
}

impl<'z, 'a> MatchStep<'z, 'a> {
    /// Checks `1 <= offset <= op` once and captures `src_off = op - offset`.
    #[inline(always)]
    pub(in crate::decompress) fn bind_offset(self, offset: usize) -> Option<MatchSrc<'z, 'a>> {
        if offset == 0 {
            return None;
        }
        let src_off = self.op.checked_sub(offset)?;
        Some(MatchSrc {
            window: self.window,
            op: self.op,
            src_off,
            offset,
        })
    }
}

#[inline(always)]
#[expect(
    unsafe_code,
    reason = "wild fixed-stride match copy loop in SlackWindow"
)]
unsafe fn wild_copy_match<const STEP: usize>(
    dst: *mut MaybeUninit<u8>,
    src_off: usize,
    op: usize,
    match_len: usize,
) {
    // SAFETY: [caller] `src_off == op - offset`, `STEP <= offset <= op`, and
    // `match_len + 32 <= dst_rem`.
    unsafe {
        let mut m_src = dst.cast_const().add(src_off);
        let mut m_dst = dst.add(op);
        let mut rem = match_len;
        while rem > 0 {
            std::ptr::copy(m_src, m_dst, STEP);
            m_src = m_src.add(STEP);
            m_dst = m_dst.add(STEP);
            rem = rem.saturating_sub(STEP);
        }
    }
}

impl MatchSrc<'_, '_> {
    /// Copies a short (`SHORT == true`, `4..=18` bytes, using `MatchStep`'s
    /// `>= 50` slack) or extended (`SHORT == false`, requiring `match_len + 32
    /// <= dst_rem`) match and commits `op + match_len` on success.
    #[inline(always)]
    pub(in crate::decompress) fn finish_match<const AVX2: bool, const SHORT: bool>(
        self,
        match_len: usize,
        _isa: IsaToken<AVX2>,
    ) -> bool {
        let Self {
            window,
            op,
            src_off,
            offset,
        } = self;
        if SHORT {
            assert!((4..=18).contains(&match_len));
        } else {
            let dst_rem = window.buf.len() - op;
            if match_len > dst_rem.saturating_sub(32) {
                return false;
            }
        }
        let dst = window.buf.as_mut_ptr();
        // SAFETY: [invariant] `MatchSrc` seals `1 <= offset <= op` and
        // `src_off == op - offset`, `buf[..op]` is initialized, `MatchStep`
        // guarantees `dst_rem >= 50 >= 32` when `SHORT`, the guard above
        // guarantees `match_len + 32 <= dst_rem` when `!SHORT`, and `_isa`
        // witnesses runtime AVX2 support when `AVX2 == true`.
        #[expect(unsafe_code, reason = "wild match copy in trailing-slack SlackWindow")]
        unsafe {
            if !SHORT && offset >= 32 {
                wild_copy_match::<32>(dst, src_off, op, match_len);
            } else if offset >= 16 {
                if SHORT {
                    std::ptr::copy(dst.cast_const().add(src_off), dst.add(op), 16);
                    if match_len > 16 {
                        std::ptr::copy(dst.cast_const().add(src_off + 16), dst.add(op + 16), 16);
                    }
                } else {
                    wild_copy_match::<16>(dst, src_off, op, match_len);
                }
            } else {
                if op < 16 {
                    return false;
                }
                pattern32::<AVX2>(dst.add(op), offset);
                if !SHORT {
                    let period = usize::from(PATTERN_PERIOD_32[offset]);
                    let mut written = period;
                    while written < match_len {
                        std::ptr::copy(
                            dst.cast_const().add(op + written - period),
                            dst.add(op + written),
                            16,
                        );
                        written += 16;
                    }
                }
            }
        }
        window.written = op + match_len;
        true
    }
}

#[cfg(test)]
mod tests {
    use std::marker::PhantomData;

    use super::*;

    #[test]
    fn slack_window_commits_and_rewinds_on_failure() {
        let isa = super::super::super::isa::SimdToken::detect().portable();
        let mut raw = vec![MaybeUninit::<u8>::uninit(); 128];
        let mut win = MatchWindow {
            buf: &mut raw,
            written: 0,
            _brand: PhantomData,
        };
        assert!(win.write_literal(b"0123456789abcdef"));
        let ran = win.with_slack_window(128, |window| {
            // Committed short literal + short match advances cursor.
            let step = window.begin_step().unwrap();
            let mstep = step.write_lit16(b"ABCD____________", 4);
            assert!(
                mstep
                    .bind_offset(4)
                    .unwrap()
                    .finish_match::<false, true>(6, isa)
            );
            // Long literal rejects < 32B source slack without advancing cursor.
            let step_short_src = window.begin_step().unwrap();
            assert!(step_short_src.write_lit_long(&[b'x'; 31], 0).is_none());
            // Zero or out-of-bounds offset fails and leaves cursor untouched at 26.
            let step2 = window.begin_step().unwrap();
            let mstep2 = step2.write_lit16(b"ZZZZ____________", 4);
            assert!(mstep2.bind_offset(0).is_none());
            // Uncommitted dropped step also leaves cursor at 26.
            let step3 = window.begin_step().unwrap();
            let _dropped = step3.write_lit16(b"YYYY____________", 4);
        });
        assert!(ran.is_some());
        assert_eq!(win.written(), 26);
        // SAFETY: `win.written()` guarantees `raw[..26]` is initialized.
        #[expect(unsafe_code, reason = "reads initialized SlackWindow output prefix")]
        let out: Vec<u8> = raw[..26]
            .iter()
            .map(|b| unsafe { b.assume_init() })
            .collect();
        assert_eq!(&out, b"0123456789abcdefABCDABCDAB");
    }
}
