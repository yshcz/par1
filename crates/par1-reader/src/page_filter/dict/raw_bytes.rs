//! Framing-safe raw-buffer `PLAIN` dictionary evaluation for [`BytesPredicate`].
//!
//! Evaluates byte-array predicates directly over a decompressed `PLAIN`
//! dictionary page in L1-hot 256-entry chunks without building a
//! `ViewDictionary`, `Vec<u128>`, or `IrColumn`. Anchored predicates fuse
//! UTF-8 validation with SIMD rare-pair scanning via
//! [`par1_kernel::utf8::validate_masked_u32_and_find_pair`].

use par1_format::errors::{ParquetError, Result};
use par1_kernel::utf8::validate_masked_u32;

use super::super::bytes::pred::{byte_anchor, truncated};
use super::super::bytes::scan::match_anchored_chunk;
use crate::filter::predicate::{BytesPredicate, Comparison};
use crate::value::bytes::Utf8Policy;
use crate::value::bytes::invalid_utf8;
use crate::value::bytes::plain_source::{PlainFrame, try_read_frame};
use crate::value::dict_filter::DictMaskCache;

/// Number of dictionary entries framed and validated per L1-hot chunk.
/// Must be a multiple of 64 so chunk masks align directly with `u64` words.
const CHUNK: usize = 256;

#[cold]
#[inline(never)]
fn frame_trunc_err(
    body: &[u8],
    chunk_start: usize,
    pos: usize,
    masked_prefixes: &[usize],
    utf8_mode: Utf8Policy,
) -> ParquetError {
    if utf8_mode == Utf8Policy::Strict
        && !validate_masked_u32(&body[chunk_start..pos], masked_prefixes)
    {
        return invalid_utf8();
    }
    truncated(body.len())
}

#[inline(always)]
fn read_plain_entry(
    body: &[u8],
    chunk_start: usize,
    pos: usize,
    masked_prefixes: &[usize],
    utf8_mode: Utf8Policy,
) -> Result<PlainFrame> {
    try_read_frame(body, pos)
        .ok_or_else(|| frame_trunc_err(body, chunk_start, pos, masked_prefixes, utf8_mode))
}

#[cold]
fn invalid_dict_utf8(utf8_mode: Utf8Policy) -> Result<Option<DictMaskCache>> {
    match utf8_mode {
        Utf8Policy::Strict => Err(invalid_utf8()),
        Utf8Policy::Replace => Ok(None),
        Utf8Policy::Binary => unreachable!(),
    }
}

#[inline(always)]
fn write_chunk_words(
    mask: &mut [u64],
    chunk_base: usize,
    count: usize,
    raw_match: &[u64; CHUNK / 64],
    neg_xor: u64,
) {
    let word_base = chunk_base / 64;
    let words = count.div_ceil(64);
    for w in 0..words {
        let bits_in_word = (count - w * 64).min(64);
        let word_mask = if bits_in_word == 64 {
            u64::MAX
        } else {
            (1u64 << bits_in_word) - 1
        };
        mask[word_base + w] = (raw_match[w] ^ neg_xor) & word_mask;
    }
}

/// Evaluates `pred` directly on the raw `PLAIN` `BYTE_ARRAY` dictionary buffer
/// `body` of `dict_len` entries without materializing an `IrColumn`.
///
/// Returns:
/// - `Ok(Some(cache))` when evaluation succeeded directly on `body`.
/// - `Ok(None)` only when `utf8_mode == Utf8Policy::Replace` and an
///   entry contains invalid UTF-8, instructing the caller to fall back to
///   lossy `dictionary_column` materialization.
/// - `Err(_)` on truncated/corrupt framing or invalid UTF-8 under
///   `Utf8Policy::Strict`.
pub(super) fn match_raw_plain_dict_bytes(
    body: &[u8],
    dict_len: usize,
    pred: &BytesPredicate,
    utf8_mode: Utf8Policy,
    null_matches: bool,
) -> Result<Option<DictMaskCache>> {
    if dict_len == 0 {
        return Ok(Some(DictMaskCache::from_words(Vec::new(), 0, null_matches)));
    }
    if dict_len > body.len() / 4 {
        if utf8_mode == Utf8Policy::Strict {
            par1_kernel::plain::decode_bytes::check_truncated_plain_utf8(body, dict_len)?;
        }
        return Err(truncated(body.len()));
    }

    let direct_eq: Option<(&[u8], bool)> = match pred {
        BytesPredicate::Cmp(Comparison::Eq(rhs)) => Some((rhs.as_ref(), false)),
        BytesPredicate::Cmp(Comparison::NotEq(rhs)) => Some((rhs.as_ref(), true)),
        _ => None,
    };
    let anchor = if direct_eq.is_some() {
        None
    } else {
        byte_anchor(pred, true)
    };
    let mut mask = vec![0u64; dict_len.div_ceil(64)];
    let mut val_ends = [0usize; CHUNK];
    let mut masked_prefixes = [0usize; CHUNK];
    let mut hits = Vec::new();
    let mut pos = 0usize;
    let mut chunk_base = 0usize;

    while chunk_base < dict_len {
        let count = (dict_len - chunk_base).min(CHUNK);
        let chunk_start = pos;
        let mut nm = 0usize;

        if let Some((rhs, negated)) = direct_eq {
            let mut raw_match = [0u64; CHUNK / 64];
            let rhs_len = rhs.len();
            for i in 0..count {
                let frame =
                    read_plain_entry(body, chunk_start, pos, &masked_prefixes[..nm], utf8_mode)?;
                if frame.len() as usize == rhs_len && &body[frame.start()..frame.end()] == rhs {
                    raw_match[i / 64] |= 1u64 << (i % 64);
                }
                masked_prefixes[nm] = pos - chunk_start;
                nm += usize::from(frame.len() & 0x8080_8080 != 0);
                pos = frame.end();
            }
            let chunk = &body[chunk_start..pos];
            if utf8_mode.is_utf8() && !validate_masked_u32(chunk, &masked_prefixes[..nm]) {
                return invalid_dict_utf8(utf8_mode);
            }
            let neg_xor = if negated { u64::MAX } else { 0 };
            write_chunk_words(&mut mask, chunk_base, count, &raw_match, neg_xor);
            chunk_base += count;
            continue;
        }

        for slot in &mut val_ends[..count] {
            let frame =
                read_plain_entry(body, chunk_start, pos, &masked_prefixes[..nm], utf8_mode)?;
            *slot = frame.end() - chunk_start;
            masked_prefixes[nm] = pos - chunk_start;
            nm += usize::from(frame.len() & 0x8080_8080 != 0);
            pos = frame.end();
        }

        let chunk = &body[chunk_start..pos];
        let mut raw_match = [0u64; CHUNK / 64];
        let neg_xor = if let Some(spec) = &anchor {
            if !match_anchored_chunk(
                chunk,
                &masked_prefixes[..nm],
                &val_ends[..count],
                None,
                spec,
                utf8_mode.is_utf8(),
                &mut hits,
                &mut raw_match,
            ) {
                return invalid_dict_utf8(utf8_mode);
            }
            if spec.negated { u64::MAX } else { 0 }
        } else {
            if utf8_mode.is_utf8() && !validate_masked_u32(chunk, &masked_prefixes[..nm]) {
                return invalid_dict_utf8(utf8_mode);
            }
            let mut val_start = 4usize;
            for (i, &val_end) in val_ends[..count].iter().enumerate() {
                if pred.matches_slice(&chunk[val_start..val_end]) {
                    raw_match[i / 64] |= 1u64 << (i % 64);
                }
                val_start = val_end + 4;
            }
            0
        };

        write_chunk_words(&mut mask, chunk_base, count, &raw_match, neg_xor);
        chunk_base += count;
    }

    Ok(Some(DictMaskCache::from_words(
        mask,
        dict_len,
        null_matches,
    )))
}
