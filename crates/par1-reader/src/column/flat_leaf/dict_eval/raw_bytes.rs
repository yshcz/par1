//! Framing-safe raw-buffer `PLAIN` dictionary evaluation for [`BytesPred`].
//!
//! Evaluates byte-array predicates directly over a decompressed `PLAIN`
//! dictionary page in L1-hot 256-entry chunks without building a
//! `ViewDictionary`, `Vec<u128>`, or `IrColumn`. Anchored predicates fuse
//! UTF-8 validation with SIMD rare-pair scanning via
//! [`validate_masked_u32_and_find_pair`].

use par1_format::errors::Result;
use par1_kernel::utf8::{find_pair, validate_masked_u32, validate_masked_u32_and_find_pair};

use super::super::super::bytes::utf8_run::invalid_utf8;
use super::super::plain_eval::pred::{anchor_spec, match_bytes_pred, truncated};
use super::cache::DictFilterCache;
use crate::filter::compile::BytesPred;
use crate::filter::pattern::{CompiledLike, RarePair};

/// Number of dictionary entries framed and validated per L1-hot chunk.
/// Must be a multiple of 64 so chunk masks align directly with `u64` words.
const CHUNK: usize = 256;

/// UTF-8 validation policy for raw `PLAIN` byte-array dictionary evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RawDictBytesMode {
    /// Binary column: no UTF-8 validation required.
    Binary,
    /// Strict UTF-8 column: invalid UTF-8 returns an error.
    Utf8Strict,
    /// Lossy UTF-8 replacement column: valid UTF-8 stays on the raw fast
    /// path; any invalid UTF-8 falls back to `dictionary_column` so `U+FFFD`
    /// replacement semantics stay exact.
    Utf8Replace,
}

enum DictAnchorKind<'a> {
    StartsWith,
    EndsWith,
    Contains,
    Like(&'a CompiledLike),
}

struct DictAnchor<'a> {
    needle: &'a [u8],
    pair: RarePair,
    negated: bool,
    kind: DictAnchorKind<'a>,
}

fn dict_anchor(pred: &BytesPred) -> Option<DictAnchor<'_>> {
    match pred {
        BytesPred::StartsWith(prefix) if !prefix.is_empty() => Some(DictAnchor {
            needle: prefix.as_ref(),
            pair: RarePair::from_needle(prefix.as_ref()),
            negated: false,
            kind: DictAnchorKind::StartsWith,
        }),
        BytesPred::EndsWith(suffix) if !suffix.is_empty() => Some(DictAnchor {
            needle: suffix.as_ref(),
            pair: RarePair::from_needle(suffix.as_ref()),
            negated: false,
            kind: DictAnchorKind::EndsWith,
        }),
        _ => anchor_spec(pred)
            .filter(|spec| !spec.needle.is_empty())
            .map(|spec| DictAnchor {
                needle: spec.needle,
                pair: spec.pair,
                negated: spec.negated,
                kind: match spec.full_like {
                    Some(like) => DictAnchorKind::Like(like),
                    None => DictAnchorKind::Contains,
                },
            }),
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
/// - `Ok(None)` only when `utf8_mode == RawDictBytesMode::Utf8Replace` and an
///   entry contains invalid UTF-8, instructing the caller to fall back to
///   lossy `dictionary_column` materialization.
/// - `Err(_)` on truncated/corrupt framing or invalid UTF-8 under
///   `RawDictBytesMode::Utf8Strict`.
pub(super) fn eval_raw_plain_dict_bytes(
    body: &[u8],
    dict_len: usize,
    pred: &BytesPred,
    utf8_mode: RawDictBytesMode,
    null_matches: bool,
) -> Result<Option<DictFilterCache>> {
    if dict_len == 0 {
        return Ok(Some(DictFilterCache::from_words(
            Vec::new(),
            0,
            null_matches,
        )));
    }
    if dict_len > body.len() / 4 {
        if utf8_mode == RawDictBytesMode::Utf8Strict {
            par1_kernel::plain::decode_bytes::check_truncated_plain_utf8(body, dict_len)?;
        }
        return Err(truncated(body.len()));
    }

    let direct_eq: Option<(&[u8], bool)> = match pred {
        BytesPred::Eq(rhs) => Some((rhs.as_ref(), false)),
        BytesPred::NotEq(rhs) => Some((rhs.as_ref(), true)),
        _ => None,
    };
    let anchor = if direct_eq.is_some() {
        None
    } else {
        dict_anchor(pred)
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
                let Some(hdr) = body.get(pos..).and_then(<[u8]>::first_chunk::<4>) else {
                    if utf8_mode == RawDictBytesMode::Utf8Strict
                        && !validate_masked_u32(&body[chunk_start..pos], &masked_prefixes[..nm])
                    {
                        return Err(invalid_utf8());
                    }
                    return Err(truncated(body.len()));
                };
                let len_u32 = u32::from_le_bytes(*hdr);
                let len = len_u32 as usize;
                let start = pos + 4;
                let Some(end) = start.checked_add(len).filter(|&e| e <= body.len()) else {
                    if utf8_mode == RawDictBytesMode::Utf8Strict
                        && !validate_masked_u32(&body[chunk_start..pos], &masked_prefixes[..nm])
                    {
                        return Err(invalid_utf8());
                    }
                    return Err(truncated(body.len()));
                };
                if len == rhs_len && &body[start..end] == rhs {
                    raw_match[i / 64] |= 1u64 << (i % 64);
                }
                masked_prefixes[nm] = pos - chunk_start;
                nm += usize::from(len_u32 & 0x8080_8080 != 0);
                pos = end;
            }
            let chunk = &body[chunk_start..pos];
            if utf8_mode != RawDictBytesMode::Binary
                && !validate_masked_u32(chunk, &masked_prefixes[..nm])
            {
                return match utf8_mode {
                    RawDictBytesMode::Utf8Strict => Err(invalid_utf8()),
                    RawDictBytesMode::Utf8Replace => Ok(None),
                    RawDictBytesMode::Binary => unreachable!(),
                };
            }
            let neg_xor = if negated { u64::MAX } else { 0 };
            write_chunk_words(&mut mask, chunk_base, count, &raw_match, neg_xor);
            chunk_base += count;
            continue;
        }

        for slot in &mut val_ends[..count] {
            let Some(hdr) = body.get(pos..).and_then(<[u8]>::first_chunk::<4>) else {
                if utf8_mode == RawDictBytesMode::Utf8Strict
                    && !validate_masked_u32(&body[chunk_start..pos], &masked_prefixes[..nm])
                {
                    return Err(invalid_utf8());
                }
                return Err(truncated(body.len()));
            };
            let len_u32 = u32::from_le_bytes(*hdr);
            let len = len_u32 as usize;
            let start = pos + 4;
            let Some(end) = start.checked_add(len).filter(|&e| e <= body.len()) else {
                if utf8_mode == RawDictBytesMode::Utf8Strict
                    && !validate_masked_u32(&body[chunk_start..pos], &masked_prefixes[..nm])
                {
                    return Err(invalid_utf8());
                }
                return Err(truncated(body.len()));
            };
            *slot = end - chunk_start;
            masked_prefixes[nm] = pos - chunk_start;
            nm += usize::from(len_u32 & 0x8080_8080 != 0);
            pos = end;
        }

        let chunk = &body[chunk_start..pos];
        let mut raw_match = [0u64; CHUNK / 64];
        let neg_xor = if let Some(spec) = &anchor {
            hits.clear();
            if utf8_mode != RawDictBytesMode::Binary {
                if !validate_masked_u32_and_find_pair(
                    chunk,
                    &masked_prefixes[..nm],
                    spec.pair.c0,
                    spec.pair.c1,
                    spec.pair.delta,
                    &mut hits,
                ) {
                    return match utf8_mode {
                        RawDictBytesMode::Utf8Strict => Err(invalid_utf8()),
                        RawDictBytesMode::Utf8Replace => Ok(None),
                        RawDictBytesMode::Binary => unreachable!(),
                    };
                }
            } else {
                find_pair(
                    chunk,
                    spec.pair.c0,
                    spec.pair.c1,
                    spec.pair.delta,
                    &mut hits,
                );
            }

            let mut last_val_idx = 0usize;
            let mut last_checked_val: Option<usize> = None;
            for &hit_rel in &hits {
                let Some(cand_start) = hit_rel.checked_sub(spec.pair.offset) else {
                    continue;
                };
                let Some(cand_end) = cand_start.checked_add(spec.needle.len()) else {
                    continue;
                };
                let rel = val_ends[last_val_idx..count].partition_point(|&e| e <= hit_rel);
                let val_idx = last_val_idx + rel;
                if val_idx >= count {
                    break;
                }
                last_val_idx = val_idx;
                if (raw_match[val_idx / 64] >> (val_idx % 64)) & 1 != 0 {
                    continue;
                }
                let val_end = val_ends[val_idx];
                let val_start = if val_idx == 0 {
                    4
                } else {
                    val_ends[val_idx - 1] + 4
                };
                let matched = match spec.kind {
                    DictAnchorKind::StartsWith => {
                        cand_start == val_start
                            && cand_end <= val_end
                            && &chunk[cand_start..cand_end] == spec.needle
                    }
                    DictAnchorKind::EndsWith => {
                        cand_start >= val_start
                            && cand_end == val_end
                            && &chunk[cand_start..cand_end] == spec.needle
                    }
                    DictAnchorKind::Contains => {
                        cand_start >= val_start
                            && cand_end <= val_end
                            && &chunk[cand_start..cand_end] == spec.needle
                    }
                    DictAnchorKind::Like(like) => {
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
                    raw_match[val_idx / 64] |= 1u64 << (val_idx % 64);
                }
            }
            if spec.negated { u64::MAX } else { 0 }
        } else {
            if utf8_mode != RawDictBytesMode::Binary
                && !validate_masked_u32(chunk, &masked_prefixes[..nm])
            {
                return match utf8_mode {
                    RawDictBytesMode::Utf8Strict => Err(invalid_utf8()),
                    RawDictBytesMode::Utf8Replace => Ok(None),
                    RawDictBytesMode::Binary => unreachable!(),
                };
            }
            let mut val_start = 4usize;
            for (i, &val_end) in val_ends[..count].iter().enumerate() {
                if match_bytes_pred(&chunk[val_start..val_end], pred) {
                    raw_match[i / 64] |= 1u64 << (i % 64);
                }
                val_start = val_end + 4;
            }
            0
        };

        write_chunk_words(&mut mask, chunk_base, count, &raw_match, neg_xor);
        chunk_base += count;
    }

    Ok(Some(DictFilterCache::from_words(
        mask,
        dict_len,
        null_matches,
    )))
}
