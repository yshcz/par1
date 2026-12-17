//! Wild-copy inner loop for raw `LZ4_RAW` block decompression built on
//! trailing-slack [`SlackWindow`] handles and fixed-width slice windows.

use super::super::isa::{IsaToken, SimdToken};
use super::super::window::{MatchWindow, SlackWindow};

/// Minimum remaining compressed input bytes required to enter an LZ4 fast step
/// (1 token + up to 14 short literals + 2 offset + 15 wild-read slop).
const FAST_SRC_MARGIN: usize = 32;

/// Minimum remaining destination bytes required to enter an LZ4 fast step
/// (up to 14 short literals + 18 short match + 32 wild-write slop).
const FAST_DST_MARGIN: usize = 64;

#[inline(always)]
pub(super) fn fast_room(src_rem: usize, dst_rem: usize) -> bool {
    src_rem >= FAST_SRC_MARGIN && dst_rem >= FAST_DST_MARGIN
}

#[inline(always)]
fn read_ext_fast(rem: &mut &[u8], mut base: usize) -> Option<usize> {
    loop {
        let (&b, rest) = rem.split_first()?;
        *rem = rest;
        base = base.checked_add(usize::from(b))?;
        if b != 0xFF {
            return Some(base);
        }
    }
}

/// Runs the trailing-slack LZ4 wild-copy fast loop into `win` when sufficient
/// input and output slack remain, returning the updated input offset `r` or
/// `None` when [`fast_room`] does not hold.
#[inline(always)]
pub(super) fn run_fast_loop(
    simd: SimdToken,
    src: &[u8],
    r: usize,
    win: &mut MatchWindow<'_>,
    target: usize,
) -> Option<usize> {
    let rem = src.get(r..)?;
    if !fast_room(rem.len(), win.remaining()) {
        return None;
    }
    let target = target.min(win.len());
    #[cfg(target_arch = "x86_64")]
    let rem_left = if let Some(avx2) = simd.avx2() {
        run_avx2(avx2, rem, win, target)
    } else {
        fast_loop_portable(simd.portable(), rem, win, target)
    };
    #[cfg(not(target_arch = "x86_64"))]
    let rem_left = fast_loop_portable(simd.portable(), rem, win, target);
    Some(src.len() - rem_left)
}

/// Wild-copy inner loop for raw LZ4 blocks, parameterized by `AVX2` and
/// guarded by [`IsaToken`].
///
/// Rewinds to the start of the current sequence on tight bounds or errors so
/// [`super::slow_sequence`] handles tail sequences and reports exact errors.
/// Returns the number of unread trailing input bytes remaining in `rem`.
#[inline(always)]
fn fast_loop_body<const AVX2: bool>(
    isa: IsaToken<AVX2>,
    mut rem: &[u8],
    window: &mut SlackWindow<'_>,
) -> usize {
    while let Some(in_win) = rem.first_chunk::<FAST_SRC_MARGIN>() {
        let Some(step) = window.begin_step() else {
            break;
        };
        let token = in_win[0];
        let lit_code = usize::from(token >> 4);
        let (mstep, offset, mut next_rem) = if lit_code < 15 {
            let lit16: &[u8; 16] = in_win[1..17].try_into().expect("32-byte input window");
            let mstep = step.write_lit16(lit16, lit_code);
            let off = usize::from(u16::from_le_bytes([
                in_win[1 + lit_code],
                in_win[2 + lit_code],
            ]));
            (mstep, off, &rem[3 + lit_code..])
        } else {
            let mut cur = &rem[1..];
            let Some(lit_len) = read_ext_fast(&mut cur, lit_code) else {
                break;
            };
            let Some((mstep, off, rest)) = step.write_lit_long(cur, lit_len) else {
                break;
            };
            (mstep, off, rest)
        };

        let Some(msrc) = mstep.bind_offset(offset) else {
            break;
        };

        let ml_code = usize::from(token & 0x0F);
        let match_len = ml_code + 4;
        let ok = if ml_code < 15 {
            msrc.finish_match::<AVX2, true>(match_len, isa)
        } else {
            let Some(full_len) = read_ext_fast(&mut next_rem, match_len) else {
                break;
            };
            if next_rem.is_empty() {
                break;
            }
            msrc.finish_match::<AVX2, false>(full_len, isa)
        };
        if !ok {
            break;
        }
        rem = next_rem;
    }
    rem.len()
}

#[inline(never)]
pub(super) fn fast_loop_portable(
    isa: IsaToken<false>,
    rem: &[u8],
    win: &mut MatchWindow<'_>,
    target: usize,
) -> usize {
    win.with_slack_window(target, |window| fast_loop_body(isa, rem, window))
        .unwrap_or(rem.len())
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn fast_loop_avx2(
    isa: IsaToken<true>,
    rem: &[u8],
    win: &mut MatchWindow<'_>,
    target: usize,
) -> usize {
    win.with_slack_window(target, |window| fast_loop_body(isa, rem, window))
        .unwrap_or(rem.len())
}

/// Invokes the AVX2-specialized LZ4 fast loop after [`IsaToken`] witnesses
/// runtime AVX2 support.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(super) fn run_avx2(
    isa: IsaToken<true>,
    rem: &[u8],
    win: &mut MatchWindow<'_>,
    target: usize,
) -> usize {
    // SAFETY: [invariant] `IsaToken<true>` guarantees CPU AVX2 support.
    #[expect(
        unsafe_code,
        reason = "calls safe AVX2 target_feature LZ4 fast loop after IsaToken check"
    )]
    unsafe {
        fast_loop_avx2(isa, rem, win, target)
    }
}
