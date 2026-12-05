//! Substring (`Contains`/`NotContains`) and SQL `LIKE` pattern compilation and
//! matching helpers.

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};

/// A two-byte prefilter anchor chosen from a non-empty literal needle.
///
/// For every match of `needle` at index `start` in a haystack,
/// `haystack[start + offset] == c0` and
/// `haystack[start + offset + delta] == c1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RarePair {
    /// First anchor byte (`needle[offset]`).
    pub(crate) c0: u8,
    /// Second anchor byte (`needle[offset + delta]`).
    pub(crate) c1: u8,
    /// Offset of `c0` within the literal (`0 <= offset < needle.len()`).
    pub(crate) offset: usize,
    /// Distance from `c0` to `c1` (`0 <= delta`, `offset + delta < needle.len()`).
    pub(crate) delta: usize,
}

impl RarePair {
    /// Maximum distance between `c0` and `c1` so SIMD scans keep both loads
    /// within the same cache-line neighborhood.
    const MAX_DELTA: usize = 32;

    /// Chooses the rarest byte pair in a non-empty `needle`.
    pub(crate) fn from_needle(needle: &[u8]) -> Self {
        assert!(!needle.is_empty(), "RarePair requires a non-empty needle");
        if needle.len() == 1 {
            let c = needle[0];
            return Self {
                c0: c,
                c1: c,
                offset: 0,
                delta: 0,
            };
        }
        let mut best_i = 0usize;
        let mut best_j = 1usize;
        let mut best_score = u32::MAX;
        for i in 0..needle.len() - 1 {
            let r0 = u32::from(byte_freq_rank(needle[i]));
            let j_end = needle.len().min(i + 1 + Self::MAX_DELTA);
            for (offset_j, &b1) in needle[i + 1..j_end].iter().enumerate() {
                let j = i + 1 + offset_j;
                let score = r0 + u32::from(byte_freq_rank(b1));
                if score < best_score {
                    best_score = score;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        Self {
            c0: needle[best_i],
            c1: needle[best_j],
            offset: best_i,
            delta: best_j - best_i,
        }
    }

    #[inline]
    fn score(self) -> u32 {
        u32::from(byte_freq_rank(self.c0)) + u32::from(byte_freq_rank(self.c1))
    }
}

/// Relative frequency rank (0 = rarest, 255 = most common) across English text,
/// URLs, Cyrillic UTF-8, and binary payloads.
#[inline]
const fn byte_freq_rank(b: u8) -> u8 {
    match b {
        b' ' => 252,
        b'e' => 250,
        b't' => 245,
        b'a' => 242,
        b'o' | 0x00 | 0xD0 | 0xD1 => 240,
        b'i' => 238,
        b'n' => 236,
        b's' => 234,
        b'r' => 232,
        b'/' => 230,
        b'.' => 228,
        b'-' => 220,
        b'h' => 215,
        b'p' => 212,
        b'c' | b'_' => 210,
        b'd' => 205,
        b'l' => 200,
        b'm' => 195,
        b'u' | 0x80..=0xBF => 190,
        b'w' => 185,
        b'0'..=b'9' => 180,
        b'?' | b'&' | b'=' | b':' | b'%' => 170,
        b'f' | b'y' | b'b' | b'v' | b'k' => 110,
        b'g' => 60,
        b'j' | b'q' | b'x' | b'z' => 30,
        b'A'..=b'Z' => 25,
        _ => 45,
    }
}

/// Compiled non-empty substring matcher with precomputed [`RarePair`] and
/// hoisted SIMD dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledContains {
    pub(crate) needle: Bytes,
    pub(crate) pair: RarePair,
    matcher: par1_kernel::utf8::SubsliceMatcher,
}

impl CompiledContains {
    pub(crate) fn new(needle: Bytes) -> Self {
        let pair = RarePair::from_needle(&needle);
        let matcher = par1_kernel::utf8::SubsliceMatcher::new(pair.offset, pair.delta);
        Self {
            needle,
            pair,
            matcher,
        }
    }

    #[inline]
    pub(crate) fn find_pos(&self, haystack: &[u8]) -> Option<usize> {
        self.matcher.find(haystack, &self.needle)
    }

    #[inline]
    pub(crate) fn matches(&self, haystack: &[u8]) -> bool {
        self.find_pos(haystack).is_some()
    }
}

/// One element inside a `%`-delimited `LIKE` segment.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SegmentPart {
    Literal(CompiledContains),
    AnyOne(usize),
}

/// Simplified result of parsing a SQL `LIKE` pattern before column binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LoweredLike {
    /// Matches every non-null value (or none when `negated`).
    MatchAll,
    /// Exact byte equality (`Eq` or `NotEq`).
    Exact(Bytes),
    /// Non-empty prefix (`StartsWith`, only when `!negated`).
    Prefix(Bytes),
    /// Non-empty suffix (`EndsWith`, only when `!negated`).
    Suffix(Bytes),
    /// Non-empty substring (`Contains` or `NotContains`).
    Substring(CompiledContains),
    /// General `LIKE` pattern requiring segment evaluation.
    General(CompiledLike),
}

/// Compiled general SQL `LIKE` pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CompiledLike {
    has_star: bool,
    prefix: Vec<SegmentPart>,
    middle: Vec<Vec<SegmentPart>>,
    suffix: Vec<SegmentPart>,
    /// `true` for UTF-8 columns (`_` matches one Unicode scalar value);
    /// `false` for binary columns (`_` matches one byte).
    pub(crate) utf8: bool,
    /// Whether the final match result is inverted (`NOT LIKE`).
    pub(crate) negated: bool,
    /// Minimum byte length of any positively matching value.
    pub(crate) min_bytes: usize,
    /// Best required literal anchor for prefiltering, if any literal exists.
    anchor: Option<CompiledContains>,
}

impl CompiledLike {
    /// Required literal substring anchor for fast prefiltering, if present.
    #[inline]
    pub(crate) fn anchor(&self) -> Option<&CompiledContains> {
        self.anchor.as_ref()
    }

    /// Whether a fixed-width value of `width` bytes can ever match the
    /// positive pattern (before `negated` is applied).
    #[inline]
    pub(crate) fn can_match_fixed_width(&self, width: usize) -> bool {
        if width < self.min_bytes {
            return false;
        }
        if !self.has_star && !self.utf8 && width != self.min_bytes {
            return false;
        }
        true
    }

    /// Evaluates the full `LIKE` / `NOT LIKE` predicate on `haystack`.
    #[inline]
    pub(crate) fn matches(&self, haystack: &[u8]) -> bool {
        self.matches_raw(haystack) != self.negated
    }

    /// Evaluates the un-negated `LIKE` pattern on `haystack`.
    pub(crate) fn matches_raw(&self, haystack: &[u8]) -> bool {
        if haystack.len() < self.min_bytes {
            return false;
        }
        if !self.has_star {
            return match_segment_at(haystack, 0, &self.prefix, self.utf8) == Some(haystack.len());
        }
        if self.prefix.is_empty()
            && self.suffix.is_empty()
            && (self.middle.len() > 1
                || self
                    .middle
                    .first()
                    .and_then(|s| s.first())
                    .is_some_and(|p| matches!(p, SegmentPart::AnyOne(_))))
            && let Some(anchor) = self.anchor()
            && !anchor.matches(haystack)
        {
            return false;
        }
        let Some(mut pos) = match_segment_at(haystack, 0, &self.prefix, self.utf8) else {
            return false;
        };
        let Some(end_limit) = match_segment_suffix_end(haystack, pos, &self.suffix, self.utf8)
        else {
            return false;
        };
        for seg in &self.middle {
            let Some(next_pos) = find_segment(&haystack[..end_limit], pos, seg, self.utf8) else {
                return false;
            };
            pos = next_pos;
        }
        true
    }
}

/// Parses and lowers a SQL `LIKE` pattern into its simplest equivalent form.
pub(crate) fn compile_like(
    pattern: &[u8],
    escape: Option<u8>,
    negated: bool,
    utf8: bool,
) -> Result<LoweredLike> {
    if utf8 {
        if escape.is_some_and(|e| e >= 0x80) {
            return Err(ParquetError::InvalidInput(
                "LIKE escape byte must be ASCII for UTF-8 columns".into(),
            ));
        }
        if std::str::from_utf8(pattern).is_err() {
            return Err(ParquetError::InvalidInput(
                "LIKE pattern must be valid UTF-8 for UTF-8 columns".into(),
            ));
        }
    }

    let mut segments: Vec<Vec<SegmentPart>> = vec![Vec::new()];
    let mut cur_lit: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < pattern.len() {
        let b = pattern[i];
        if escape == Some(b) {
            i += 1;
            if i < pattern.len() {
                cur_lit.push(pattern[i]);
                i += 1;
            } else {
                // Trailing escape byte matches itself literally.
                cur_lit.push(b);
            }
        } else if b == b'%' {
            flush_lit(&mut cur_lit, segments.last_mut().expect("non-empty"));
            if !segments.last().expect("non-empty").is_empty() || segments.len() == 1 {
                segments.push(Vec::new());
            }
            i += 1;
        } else if b == b'_' {
            flush_lit(&mut cur_lit, segments.last_mut().expect("non-empty"));
            let seg = segments.last_mut().expect("non-empty");
            if let Some(SegmentPart::AnyOne(count)) = seg.last_mut() {
                *count += 1;
            } else {
                seg.push(SegmentPart::AnyOne(1));
            }
            i += 1;
        } else {
            cur_lit.push(b);
            i += 1;
        }
    }
    flush_lit(&mut cur_lit, segments.last_mut().expect("non-empty"));

    let has_star = segments.len() > 1;
    let (prefix, middle, suffix) = if !has_star {
        (segments.pop().expect("one segment"), Vec::new(), Vec::new())
    } else {
        let suffix = segments.pop().expect("suffix");
        let mut iter = segments.into_iter();
        let prefix = iter.next().expect("prefix");
        let middle: Vec<Vec<SegmentPart>> = iter.collect();
        (prefix, middle, suffix)
    };

    if !has_star {
        if prefix.is_empty() {
            return Ok(LoweredLike::Exact(Bytes::new()));
        }
        if let [SegmentPart::Literal(lit)] = prefix.as_slice() {
            return Ok(LoweredLike::Exact(lit.needle.clone()));
        }
    } else {
        if prefix.is_empty() && middle.is_empty() && suffix.is_empty() {
            return Ok(LoweredLike::MatchAll);
        }
        if !negated
            && middle.is_empty()
            && suffix.is_empty()
            && let [SegmentPart::Literal(lit)] = prefix.as_slice()
        {
            return Ok(LoweredLike::Prefix(lit.needle.clone()));
        }
        if !negated
            && prefix.is_empty()
            && middle.is_empty()
            && let [SegmentPart::Literal(lit)] = suffix.as_slice()
        {
            return Ok(LoweredLike::Suffix(lit.needle.clone()));
        }
        if prefix.is_empty()
            && suffix.is_empty()
            && middle.len() == 1
            && let [SegmentPart::Literal(lit)] = middle[0].as_slice()
        {
            return Ok(LoweredLike::Substring(lit.clone()));
        }
    }

    let min_bytes = segment_min_bytes(&prefix)
        .saturating_add(segment_min_bytes(&suffix))
        .saturating_add(
            middle
                .iter()
                .map(|s| segment_min_bytes(s))
                .fold(0usize, usize::saturating_add),
        );

    let anchor = select_best_anchor(&prefix, &middle, &suffix);
    Ok(LoweredLike::General(CompiledLike {
        has_star,
        prefix,
        middle,
        suffix,
        utf8,
        negated,
        min_bytes,
        anchor,
    }))
}

fn flush_lit(cur: &mut Vec<u8>, seg: &mut Vec<SegmentPart>) {
    if !cur.is_empty() {
        let bytes = Bytes::from(std::mem::take(cur));
        seg.push(SegmentPart::Literal(CompiledContains::new(bytes)));
    }
}

fn segment_min_bytes(seg: &[SegmentPart]) -> usize {
    seg.iter()
        .map(|p| match p {
            SegmentPart::Literal(lit) => lit.needle.len(),
            SegmentPart::AnyOne(n) => *n,
        })
        .fold(0usize, usize::saturating_add)
}

fn select_best_anchor(
    prefix: &[SegmentPart],
    middle: &[Vec<SegmentPart>],
    suffix: &[SegmentPart],
) -> Option<CompiledContains> {
    let mut best: Option<&CompiledContains> = None;
    let all_parts = prefix
        .iter()
        .chain(middle.iter().flat_map(|s| s.iter()))
        .chain(suffix.iter());
    for part in all_parts {
        let SegmentPart::Literal(lit) = part else {
            continue;
        };
        best = match best {
            None => Some(lit),
            Some(cur) => {
                // Prefer multi-byte anchors over 1-byte anchors, then lowest
                // RarePair frequency score, then longest literal.
                let cur_multi = cur.needle.len() >= 2;
                let lit_multi = lit.needle.len() >= 2;
                let better = match (lit_multi, cur_multi) {
                    (true, false) => true,
                    (false, true) => false,
                    _ => {
                        (lit.pair.score(), std::cmp::Reverse(lit.needle.len()))
                            < (cur.pair.score(), std::cmp::Reverse(cur.needle.len()))
                    }
                };
                if better { Some(lit) } else { Some(cur) }
            }
        };
    }
    best.cloned()
}

/// Advances `count` UTF-8 scalar values from `pos`, returning `None` if fewer
/// than `count` scalar values remain.
#[inline]
fn advance_utf8_chars(bytes: &[u8], mut pos: usize, count: usize) -> Option<usize> {
    for _ in 0..count {
        let &b = bytes.get(pos)?;
        let step = if b < 0xC0 {
            1
        } else if b < 0xE0 {
            2
        } else if b < 0xF0 {
            3
        } else {
            4
        };
        pos = pos.checked_add(step)?;
        if pos > bytes.len() {
            return None;
        }
    }
    Some(pos)
}

/// Steps backwards `count` UTF-8 scalar values from `end`, stopping and
/// returning `None` if doing so would pass before `min_pos`.
#[inline]
fn retreat_utf8_chars(bytes: &[u8], mut end: usize, min_pos: usize, count: usize) -> Option<usize> {
    for _ in 0..count {
        if end <= min_pos {
            return None;
        }
        end -= 1;
        while end > min_pos && (bytes[end] & 0xC0) == 0x80 {
            end -= 1;
        }
    }
    Some(end)
}

fn match_segment_at(
    haystack: &[u8],
    mut pos: usize,
    parts: &[SegmentPart],
    utf8: bool,
) -> Option<usize> {
    for part in parts {
        match part {
            SegmentPart::Literal(lit) => {
                if !haystack.get(pos..)?.starts_with(&lit.needle) {
                    return None;
                }
                pos += lit.needle.len();
            }
            SegmentPart::AnyOne(count) => {
                if utf8 {
                    pos = advance_utf8_chars(haystack, pos, *count)?;
                } else {
                    pos = pos.checked_add(*count)?;
                    if pos > haystack.len() {
                        return None;
                    }
                }
            }
        }
    }
    Some(pos)
}

fn match_segment_suffix_end(
    haystack: &[u8],
    min_pos: usize,
    parts: &[SegmentPart],
    utf8: bool,
) -> Option<usize> {
    let mut end = haystack.len();
    for part in parts.iter().rev() {
        match part {
            SegmentPart::Literal(lit) => {
                let len = lit.needle.len();
                if end < min_pos.saturating_add(len) {
                    return None;
                }
                if !haystack[..end].ends_with(&lit.needle) {
                    return None;
                }
                end -= len;
            }
            SegmentPart::AnyOne(count) => {
                if utf8 {
                    end = retreat_utf8_chars(haystack, end, min_pos, *count)?;
                } else {
                    if end < min_pos.saturating_add(*count) {
                        return None;
                    }
                    end -= *count;
                }
            }
        }
    }
    Some(end)
}

fn find_segment(haystack: &[u8], mut pos: usize, seg: &[SegmentPart], utf8: bool) -> Option<usize> {
    if let [SegmentPart::Literal(lit)] = seg {
        let rel = lit.find_pos(&haystack[pos..])?;
        return Some(pos + rel + lit.needle.len());
    }
    if let Some(SegmentPart::Literal(first_lit)) = seg.first() {
        while pos <= haystack.len() {
            let rel = first_lit.find_pos(&haystack[pos..])?;
            let start = pos + rel;
            if let Some(end) = match_segment_at(haystack, start, seg, utf8) {
                return Some(end);
            }
            pos = if utf8 {
                advance_utf8_chars(haystack, start, 1)?
            } else {
                start + 1
            };
        }
        return None;
    }
    loop {
        if let Some(end) = match_segment_at(haystack, pos, seg, utf8) {
            return Some(end);
        }
        if pos >= haystack.len() {
            return None;
        }
        pos = if utf8 {
            advance_utf8_chars(haystack, pos, 1)?
        } else {
            pos + 1
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rare_pair_picks_rarest_bytes() {
        let p = RarePair::from_needle(b"google");
        assert_eq!((p.c0, p.c1, p.offset, p.delta), (b'g', b'g', 0, 3));

        let p2 = RarePair::from_needle(b"Google");
        assert_eq!((p2.c0, p2.c1, p2.offset, p2.delta), (b'G', b'g', 0, 3));

        let p1 = RarePair::from_needle(b"x");
        assert_eq!((p1.c0, p1.c1, p1.offset, p1.delta), (b'x', b'x', 0, 0));
    }

    #[test]
    fn compile_like_lowers_simple_patterns() {
        assert_eq!(
            compile_like(b"", Some(b'\\'), false, true).unwrap(),
            LoweredLike::Exact(Bytes::new())
        );
        assert_eq!(
            compile_like(b"abc", Some(b'\\'), false, true).unwrap(),
            LoweredLike::Exact(Bytes::from_static(b"abc"))
        );
        assert_eq!(
            compile_like(b"%%", Some(b'\\'), false, true).unwrap(),
            LoweredLike::MatchAll
        );
        assert_eq!(
            compile_like(b"abc%", Some(b'\\'), false, true).unwrap(),
            LoweredLike::Prefix(Bytes::from_static(b"abc"))
        );
        assert_eq!(
            compile_like(b"%abc", Some(b'\\'), false, true).unwrap(),
            LoweredLike::Suffix(Bytes::from_static(b"abc"))
        );
        assert_eq!(
            compile_like(b"%google%", Some(b'\\'), false, true).unwrap(),
            LoweredLike::Substring(CompiledContains::new(Bytes::from_static(b"google")))
        );
        assert_eq!(
            compile_like(b"%%google%%", Some(b'\\'), true, true).unwrap(),
            LoweredLike::Substring(CompiledContains::new(Bytes::from_static(b"google")))
        );
        assert_eq!(
            compile_like(b"a\\%b%", Some(b'\\'), false, true).unwrap(),
            LoweredLike::Prefix(Bytes::from_static(b"a%b"))
        );
        assert_eq!(
            compile_like(b"a\\", Some(b'\\'), false, true).unwrap(),
            LoweredLike::Exact(Bytes::from_static(b"a\\"))
        );
        // Negated prefix/suffix stay General so NOT LIKE 'abc%' works accurately.
        assert!(matches!(
            compile_like(b"abc%", Some(b'\\'), true, true).unwrap(),
            LoweredLike::General(_)
        ));
    }

    #[test]
    fn compiled_like_handles_utf8_and_binary_wildcards_and_escapes() {
        let LoweredLike::General(p_utf8) =
            compile_like(b"a_b%c_", Some(b'\\'), false, true).unwrap()
        else {
            panic!("expected General");
        };
        assert!(p_utf8.matches("aébc漢".as_bytes()));
        assert!(p_utf8.matches("a😀b\nxxc\n".as_bytes()));
        assert!(!p_utf8.matches("abc漢".as_bytes()));
        assert!(!p_utf8.matches("aébc".as_bytes()));
        assert!(!p_utf8.matches("aébc12".as_bytes()));

        let LoweredLike::General(p_bin) = compile_like(b"a_b", None, false, false).unwrap() else {
            panic!("expected General");
        };
        assert!(p_bin.matches(b"a\xffb"));
        assert!(!p_bin.matches("aéb".as_bytes())); // 2 bytes for 'é'

        let LoweredLike::General(p_neg) =
            compile_like(b"foo%bar", Some(b'\\'), true, true).unwrap()
        else {
            panic!("expected General");
        };
        assert!(!p_neg.matches(b"foo123bar"));
        assert!(p_neg.matches(b"foo123baz"));

        // Invalid UTF-8 pattern or non-ASCII escape on UTF-8 column errors.
        assert!(compile_like(b"\xff%", Some(b'\\'), false, true).is_err());
        assert!(compile_like(b"a%b", Some(0x80), false, true).is_err());
    }

    #[test]
    fn compiled_like_edge_case_matrix() {
        let eval_like = |pat: &[u8], esc: Option<u8>, neg: bool, utf8: bool, hay: &[u8]| -> bool {
            match compile_like(pat, esc, neg, utf8).unwrap() {
                LoweredLike::MatchAll => !neg,
                LoweredLike::Exact(b) => (hay == b.as_ref()) != neg,
                LoweredLike::Prefix(b) => hay.starts_with(&b) != neg,
                LoweredLike::Suffix(b) => hay.ends_with(&b) != neg,
                LoweredLike::Substring(c) => c.matches(hay) != neg,
                LoweredLike::General(g) => g.matches(hay),
            }
        };

        // 1. Middle segment starting with `_`: `%_google%`.
        assert!(eval_like(
            b"%_google%",
            Some(b'\\'),
            false,
            true,
            b"xgoogle"
        ));
        assert!(eval_like(
            b"%_google%",
            Some(b'\\'),
            false,
            true,
            "😀google/path".as_bytes()
        ));
        assert!(!eval_like(
            b"%_google%",
            Some(b'\\'),
            false,
            true,
            b"google"
        ));
        assert!(!eval_like(
            b"%_google%",
            Some(b'\\'),
            false,
            true,
            b"google_only_prefix"
        ));
        assert!(eval_like(b"%_google%", Some(b'\\'), true, true, b"google"));

        // 2. Repeated-literal backtracking: `%ab_d%`.
        assert!(eval_like(b"%ab_d%", Some(b'\\'), false, true, b"abXabZd"));
        assert!(eval_like(b"%ab_d%", Some(b'\\'), false, true, b"ababZd"));
        assert!(eval_like(
            b"%ab_d%",
            Some(b'\\'),
            false,
            true,
            "ab123ab😀d".as_bytes()
        ));
        assert!(!eval_like(b"%ab_d%", Some(b'\\'), false, true, b"abXab"));
        assert!(!eval_like(b"%ab_d%", Some(b'\\'), false, true, b"abXXd"));

        // 3. Overlapping prefix/suffix segments: `a%a` on `"a"` must NOT match!
        assert!(!eval_like(b"a%a", Some(b'\\'), false, true, b"a"));
        assert!(eval_like(b"a%a", Some(b'\\'), false, true, b"aa"));
        assert!(eval_like(b"a%a", Some(b'\\'), false, true, b"aba"));
        assert!(eval_like(b"a%a", Some(b'\\'), true, true, b"a"));
        assert!(!eval_like(b"a%a", Some(b'\\'), true, true, b"aa"));

        // 4. Wildcard-only `_` and `%_%` across empty, ASCII, multi-byte UTF-8, and binary.
        assert!(!eval_like(b"_", Some(b'\\'), false, true, b""));
        assert!(eval_like(b"_", Some(b'\\'), false, true, b"a"));
        assert!(eval_like(b"_", Some(b'\\'), false, true, "é".as_bytes()));
        assert!(eval_like(b"_", Some(b'\\'), false, true, "😀".as_bytes()));
        assert!(!eval_like(b"_", Some(b'\\'), false, true, b"ab"));
        assert!(!eval_like(b"_", None, false, false, "é".as_bytes())); // 2 bytes
        assert!(eval_like(b"_", None, false, false, b"\xff"));

        assert!(!eval_like(b"%_%", Some(b'\\'), false, true, b""));
        assert!(eval_like(b"%_%", Some(b'\\'), false, true, b"a"));
        assert!(eval_like(b"%_%", Some(b'\\'), false, true, "😀".as_bytes()));
        assert!(eval_like(b"%_%", Some(b'\\'), false, true, b"abc"));
        assert!(!eval_like(b"%_%", None, false, false, b""));
        assert!(eval_like(b"%_%", None, false, false, b"\xff"));
        assert!(eval_like(b"%_%", Some(b'\\'), true, true, b""));
        assert!(!eval_like(b"%_%", Some(b'\\'), true, true, b"x"));

        // 5. `escape: None` treats `\` as an ordinary literal, NOT an escape!
        assert!(eval_like(b"a\\%b", None, false, true, b"a\\XYZb"));
        assert!(eval_like(b"a\\%b", None, false, true, b"a\\b"));
        assert!(!eval_like(b"a\\%b", None, false, true, b"a%b"));
        assert!(eval_like(b"a\\_b", None, false, true, b"a\\Xb"));
        assert!(!eval_like(b"a\\_b", None, false, true, b"a_b"));
    }
}
