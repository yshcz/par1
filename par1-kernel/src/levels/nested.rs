//! Kernels of the levels of nested columns, under the
//! [decoding contract](crate#decoding-contract): where rows start, whether
//! the levels of a leaf fit the lists above it, which levels are slots of a
//! node of the Arrow array being assembled and whether those are valid, and
//! the offsets of lists.
//!
//! Levels arrive decoded to bytes ([`LevelDecoder::decode`](super::LevelDecoder::decode)),
//! one definition level and (with repetition) one repetition level each. A
//! node has a slot at a level whose definition level is at least the node's
//! *slot level* (the element level of the innermost list above it, 0 at the
//! top: a lower level is a null or empty list above, with no slot here) and
//! whose repetition level is at most the node's *slot repetition level* (the
//! repetition level of that list, 0 at the top: a higher one continues a list
//! inside the node).
//!
//! A definition level of `None` stands for levels all at the maximum, at or
//! above every level a kernel compares them with.

use arrow_buffer::BooleanBufferBuilder;
use par1_format::errors::{ParquetError, Result};

use crate::buffers::{reserve, reserve_bits};
use crate::levels::count_eq;

/// The number of `levels` at or above `v`.
#[inline]
pub fn count_ge(levels: &[u8], v: u8) -> usize {
    // Byte counters per chunk, so that the comparisons vectorize
    let (chunks, rest) = levels.as_chunks::<64>();
    let mut n = 0;
    for c in chunks {
        n += c.iter().map(|&x| u8::from(x >= v)).sum::<u8>() as usize;
    }
    n + rest.iter().map(|&x| usize::from(x >= v)).sum::<usize>()
}

/// The number of `levels` below `v`.
#[inline]
fn count_lt(levels: &[u8], v: u8) -> usize {
    levels.len() - count_ge(levels, v)
}

/// The position in `rep` of its `k`th repetition level 0 (from 0): the start
/// of row `k` of levels that start a row. `Err` with the number of 0s when
/// `rep` has `k` or fewer.
pub fn find_row_start(rep: &[u8], k: usize) -> core::result::Result<usize, usize> {
    const BLOCK: usize = 256;
    let mut left = k;
    for (b, block) in rep.chunks(BLOCK).enumerate() {
        let zeros = count_eq(block, 0);
        if zeros > left {
            let found = block
                .iter()
                .enumerate()
                .filter(|(_, r)| **r == 0)
                .nth(left)
                .map(|(i, _)| i);
            if let Some(i) = found {
                return Ok(b * BLOCK + i);
            }
        }
        left -= zeros.min(left);
    }
    Err(k - left)
}

#[cold]
fn length_error(def: usize, rep: usize) -> ParquetError {
    ParquetError::General(format!(
        "{def} definition levels for {rep} repetition levels"
    ))
}

/// Checks that the levels of a leaf fit the lists above it: a level of
/// repetition level `r > 0` is a new element of the list of repetition level
/// `r`, so the list has elements, and that level and the one before it are
/// at least at the element level of that list. `list_defs[r - 1]` is the
/// element level of the list of repetition level `r`; `prev_def` is the
/// definition level of the level before the first (any, if the first has
/// repetition level 0).
///
/// A repetition level past the lists of `list_defs` is an error too.
pub fn check_nesting(def: &[u8], rep: &[u8], list_defs: &[u8], prev_def: u8) -> Result<()> {
    if def.len() != rep.len() {
        return Err(length_error(def.len(), rep.len()));
    }
    // The definition level the level and the one before need, by repetition
    // level; one past the lists cannot be met
    let mut need = [u16::MAX; 256];
    need[0] = 0;
    for (slot, &d) in need.iter_mut().skip(1).zip(list_defs) {
        *slot = u16::from(d);
    }

    let mut prev = prev_def;
    let mut bad = false;
    for (&d, &r) in def.iter().zip(rep) {
        bad |= u16::from(d.min(prev)) < need[usize::from(r)];
        prev = d;
    }
    if !bad {
        return Ok(());
    }

    let mut prev = prev_def;
    for (i, (&d, &r)) in def.iter().zip(rep).enumerate() {
        let n = need[usize::from(r)];
        if u16::from(d.min(prev)) < n {
            return Err(ParquetError::General(format!(
                "level {i} (definition {d}, repetition {r}, after definition {prev}) does not fit \
                 the lists above the column"
            )));
        }
        prev = d;
    }
    Ok(())
}

/// The slots of a node among some levels: those whose definition level is at
/// least `slot_def` and, if `rep` holds the repetition levels, whose
/// repetition level is at most `slot_rep`.
#[derive(Debug, Clone, Copy)]
pub struct SlotLevels<'a> {
    /// The number of levels.
    pub len: usize,
    /// The definition levels, `len` of them; `None` if they are all at the
    /// maximum.
    pub def: Option<&'a [u8]>,
    /// The repetition levels, `len` of them; `None` if the column has none
    /// or no level can be above `slot_rep`.
    pub rep: Option<&'a [u8]>,
    pub slot_def: u8,
    pub slot_rep: u8,
}

impl SlotLevels<'_> {
    /// The number of levels, after checking that the definition and
    /// repetition levels have that many.
    fn len(&self) -> Result<usize> {
        for levels in [self.def, self.rep].into_iter().flatten() {
            if levels.len() != self.len {
                return Err(ParquetError::General(format!(
                    "{} levels where {} are expected",
                    levels.len(),
                    self.len
                )));
            }
        }
        Ok(self.len)
    }
}

/// Appends a word of `k` bits (at most 64; none above them set) to `out`.
#[inline(always)]
fn push_word(out: &mut BooleanBufferBuilder, word: u64, k: usize) {
    out.append_packed_range(0..k, &word.to_le_bytes());
}

/// Appends to `out` one bit per slot of `levels` (see [`SlotLevels`]), set
/// when its definition level is at least `level`, and returns the number of
/// slots and of bits set.
///
/// With `level` the maximum definition level of a leaf these are the
/// validity of its values; with the definition level at which a struct is
/// present, the struct's.
///
/// `levels` must give definition levels, or repetition levels, or both of
/// one length.
pub fn slot_bits(
    levels: &SlotLevels<'_>,
    level: u8,
    out: &mut BooleanBufferBuilder,
) -> Result<(usize, usize)> {
    let n = levels.len()?;
    let Some(def) = levels.def else {
        let slots = count_slots(levels)?;
        reserve_bits(out, slots)?;
        out.append_n(slots, true);
        return Ok((slots, slots));
    };
    reserve_bits(out, n)?;

    let slot_def = levels.slot_def;
    if slot_def == 0 && levels.rep.is_none() {
        // Every level is a slot: whole words of comparisons
        let (chunks, rest) = def.as_chunks::<64>();
        let mut set = 0;
        for c in chunks {
            let word = c
                .iter()
                .enumerate()
                .fold(0u64, |w, (i, &d)| w | (u64::from(d >= level) << i));
            set += word.count_ones() as usize;
            push_word(out, word, 64);
        }
        let word = rest
            .iter()
            .enumerate()
            .fold(0u64, |w, (i, &d)| w | (u64::from(d >= level) << i));
        set += word.count_ones() as usize;
        push_word(out, word, rest.len());
        return Ok((n, set));
    }

    // Compaction: a slot's bit goes at the next free position, which only a
    // slot advances
    let (mut acc, mut bits, mut slots, mut set) = (0u64, 0usize, 0usize, 0usize);
    let mut emit = |slot: bool, d: u8| {
        let bit = slot & (d >= level);
        acc |= u64::from(bit) << bits;
        bits += usize::from(slot);
        set += usize::from(bit);
        if bits == 64 {
            push_word(out, acc, 64);
            (acc, bits) = (0, 0);
            slots += 64;
        }
    };
    match levels.rep {
        None => def.iter().for_each(|&d| emit(d >= slot_def, d)),
        Some(rep) => {
            let slot_rep = levels.slot_rep;
            for (&d, &r) in def.iter().zip(rep) {
                emit((d >= slot_def) & (r <= slot_rep), d);
            }
        }
    }
    push_word(out, acc, bits);
    Ok((slots + bits, set))
}

/// The number of slots of `levels` (see [`SlotLevels`]).
pub fn count_slots(levels: &SlotLevels<'_>) -> Result<usize> {
    let n = levels.len()?;
    Ok(match (levels.def, levels.rep) {
        (None, None) => n,
        (Some(def), None) => count_ge(def, levels.slot_def),
        (None, Some(rep)) => match levels.slot_rep.checked_add(1) {
            Some(above) => count_lt(rep, above),
            None => n,
        },
        (Some(def), Some(rep)) => def
            .iter()
            .zip(rep)
            .map(|(&d, &r)| usize::from((d >= levels.slot_def) & (r <= levels.slot_rep)))
            .sum(),
    })
}

/// The levels of a list node: its slots (see [`SlotLevels`]: here the list
/// slots start at a repetition level below `rep`), and its elements.
#[derive(Debug, Clone, Copy)]
pub struct ListLevels {
    /// The slot level of the list.
    pub slot_def: u8,
    /// The definition level at which an element exists; one below, the list
    /// is empty; two below, null.
    pub elem_def: u8,
    /// The repetition level of the elements.
    pub rep: u8,
}

/// Appends the offsets of the lists of the levels `def` and `rep` of a leaf
/// below a list node to `offsets`, and their validity (set when a list is
/// not null, empty or not) to `validity` if given, and returns the number of
/// lists.
///
/// `offsets` must hold at least one offset, the start of the first list; one
/// end offset is appended per list. A list starts at a level that is a slot
/// with a repetition level below the elements'; an element is a level at or
/// above the element level whose repetition level is at most the
/// elements'. Elements before the first list start belong to the first
/// list (they cannot occur in levels that [`check_nesting`] accepts and
/// that start with a repetition level of 0).
///
/// Fails if `def` and `rep` differ in length, if the last offset is
/// negative, or if the offsets could pass `i32::MAX`.
pub fn list_offsets(
    def: Option<&[u8]>,
    rep: &[u8],
    list: ListLevels,
    mut validity: Option<&mut BooleanBufferBuilder>,
    offsets: &mut Vec<i32>,
) -> Result<usize> {
    if let Some(def) = def
        && def.len() != rep.len()
    {
        return Err(length_error(def.len(), rep.len()));
    }
    let base = offsets
        .last()
        .and_then(|&o| usize::try_from(o).ok())
        .ok_or_else(|| ParquetError::General("list offsets without a start".to_string()))?;
    if base
        .checked_add(rep.len())
        .is_none_or(|end| end > i32::MAX as usize)
    {
        return Err(ParquetError::General(format!(
            "{} levels after offset {base} overflow 32-bit list offsets",
            rep.len()
        )));
    }

    let ListLevels {
        slot_def,
        elem_def,
        rep: list_rep,
    } = list;
    let starts = match def {
        // Every level at the maximum is a slot
        None => count_lt(rep, list_rep),
        Some(def) => def
            .iter()
            .zip(rep)
            .map(|(&d, &r)| usize::from((d >= slot_def) & (r < list_rep)))
            .sum(),
    };
    reserve(offsets, starts)?;
    if let Some(v) = validity.as_deref_mut() {
        reserve_bits(v, starts)?;
    }

    let present = elem_def.saturating_sub(1);
    let mut elems = base;
    let mut open = false;
    let (mut acc, mut bits) = (0u64, 0usize);
    let mut level = |d: u8, r: u8| {
        if (d >= slot_def) & (r < list_rep) {
            if open {
                // At most `base + rep.len()`, checked above to fit `i32`
                offsets.push(elems as i32);
            }
            open = true;
            acc |= u64::from(d >= present) << bits;
            bits += 1;
            if bits == 64 {
                if let Some(v) = validity.as_deref_mut() {
                    push_word(v, acc, 64);
                }
                (acc, bits) = (0, 0);
            }
        }
        elems += usize::from((d >= elem_def) & (r <= list_rep));
    };
    match def {
        None => rep.iter().for_each(|&r| level(u8::MAX, r)),
        Some(def) => def.iter().zip(rep).for_each(|(&d, &r)| level(d, r)),
    }
    if open {
        offsets.push(elems as i32);
    }
    if let Some(v) = validity {
        push_word(v, acc, bits);
    }
    Ok(starts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    /// Random well-formed levels of a leaf under lists whose element levels
    /// are `list_defs` (and up to `max_def`), `rows` rows.
    fn nested_levels(
        rng: &mut StdRng,
        rows: usize,
        list_defs: &[u8],
        max_def: u8,
    ) -> (Vec<u8>, Vec<u8>) {
        fn value(
            rng: &mut StdRng,
            depth: usize,
            list_defs: &[u8],
            max_def: u8,
            first_rep: u8,
            out: &mut (Vec<u8>, Vec<u8>),
        ) {
            // Below the list of `depth` (0: the leaf's top), or the leaf
            let floor = match depth {
                0 => 0,
                d => list_defs[d - 1],
            };
            match list_defs.get(depth) {
                None => {
                    let d = rng.random_range(floor..=max_def);
                    out.0.push(d);
                    out.1.push(first_rep);
                }
                Some(&elem) => {
                    // Null or empty list (or a null above it), or elements
                    let d = rng.random_range(floor..=elem);
                    if d < elem {
                        out.0.push(d);
                        out.1.push(first_rep);
                        return;
                    }
                    let n = rng.random_range(1..4);
                    for e in 0..n {
                        let r = if e == 0 { first_rep } else { depth as u8 + 1 };
                        value(rng, depth + 1, list_defs, max_def, r, out);
                    }
                }
            }
        }
        let mut out = (Vec::new(), Vec::new());
        for _ in 0..rows {
            value(rng, 0, list_defs, max_def, 0, &mut out);
        }
        out
    }

    fn bits(b: &BooleanBufferBuilder) -> Vec<bool> {
        (0..b.len()).map(|i| b.get_bit(i)).collect()
    }

    #[test]
    fn counts_and_row_starts() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..500 {
            let n = rng.random_range(0..700);
            let levels: Vec<u8> = (0..n).map(|_| rng.random_range(0..4)).collect();
            let v = rng.random_range(0..5);
            assert_eq!(
                count_ge(&levels, v),
                levels.iter().filter(|&&l| l >= v).count()
            );
            let zeros: Vec<usize> = (0..n).filter(|&i| levels[i] == 0).collect();
            for k in [0, 1, 2, zeros.len().saturating_sub(1), zeros.len(), 1000] {
                let want = zeros.get(k).copied().ok_or(zeros.len());
                assert_eq!(find_row_start(&levels, k), want);
            }
        }
    }

    #[test]
    fn nesting_accepts_well_formed_levels_and_rejects_others() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..300 {
            let depth = rng.random_range(1..4);
            let mut list_defs = Vec::new();
            let mut d = 0u8;
            for _ in 0..depth {
                d += rng.random_range(1..3);
                list_defs.push(d);
            }
            let max_def = d + rng.random_range(0..3);
            let rows = rng.random_range(0..50);
            let (def, rep) = nested_levels(&mut rng, rows, &list_defs, max_def);
            check_nesting(&def, &rep, &list_defs, 0).unwrap();
            // Split anywhere, with the definition level before the split
            if !def.is_empty() {
                let at = rng.random_range(0..def.len());
                let prev = if at == 0 { 0 } else { def[at - 1] };
                check_nesting(&def[at..], &rep[at..], &list_defs, prev).unwrap();
            }
            // A repetition level past the lists, or continuing an empty list
            let mut bad = rep.clone();
            if let Some(r) = bad.last_mut() {
                *r = depth as u8 + 1;
                assert!(check_nesting(&def, &bad, &list_defs, 0).is_err());
            }
            let empty = list_defs[0] - 1;
            let def2 = vec![empty, list_defs[0]];
            assert!(check_nesting(&def2, &[0, 1], &list_defs, 0).is_err());
        }
        assert!(check_nesting(&[1], &[], &[1], 0).is_err());
    }

    /// Reference [`slot_bits`].
    fn slot_bits_reference(levels: &SlotLevels<'_>, level: u8, n: usize) -> Vec<bool> {
        (0..n)
            .filter_map(|i| {
                let d = levels.def.map_or(u8::MAX, |d| d[i]);
                let r = levels.rep.map_or(0, |r| r[i]);
                ((d >= levels.slot_def) && (r <= levels.slot_rep)).then_some(d >= level)
            })
            .collect()
    }

    #[test]
    fn slot_bits_match_the_reference() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..2000 {
            let n = rng.random_range(0..300);
            let def: Vec<u8> = (0..n).map(|_| rng.random_range(0..5)).collect();
            let rep: Vec<u8> = (0..n).map(|_| rng.random_range(0..3)).collect();
            let levels = SlotLevels {
                len: n,
                def: rng.random_bool(0.8).then_some(def.as_slice()),
                rep: rng.random_bool(0.5).then_some(rep.as_slice()),
                slot_def: rng.random_range(0..3),
                slot_rep: rng.random_range(0..3),
            };
            let level = rng.random_range(0..6);
            let want = slot_bits_reference(&levels, level, n);
            let mut out = BooleanBufferBuilder::new(0);
            let lead = rng.random_range(0..70);
            out.append_n(lead, true);
            let (slots, set) = slot_bits(&levels, level, &mut out).unwrap();
            assert_eq!(slots, want.len());
            assert_eq!(set, want.iter().filter(|&&b| b).count());
            assert_eq!(bits(&out)[lead..], want);
            assert_eq!(count_slots(&levels).unwrap(), want.len());
        }
        let levels = SlotLevels {
            len: 2,
            def: Some(&[1, 2]),
            rep: Some(&[0]),
            slot_def: 0,
            slot_rep: 0,
        };
        let mut out = BooleanBufferBuilder::new(0);
        assert!(slot_bits(&levels, 1, &mut out).is_err());
        assert!(count_slots(&levels).is_err());
        assert_eq!(out.len(), 0);
    }

    /// Reference [`list_offsets`], after arrow-rs's list reader.
    fn list_reference(
        def: Option<&[u8]>,
        rep: &[u8],
        list: ListLevels,
        base: i32,
    ) -> (Vec<i32>, Vec<bool>) {
        let mut offsets = vec![base];
        let mut validity = Vec::new();
        let mut elems = base;
        let mut open = false;
        for (i, &r) in rep.iter().enumerate() {
            let d = def.map_or(u8::MAX, |d| d[i]);
            if d >= list.slot_def && r < list.rep {
                if open {
                    offsets.push(elems);
                }
                open = true;
                validity.push(d + 1 >= list.elem_def);
            }
            if d >= list.elem_def && r <= list.rep {
                elems += 1;
            }
        }
        if open {
            offsets.push(elems);
        }
        (offsets, validity)
    }

    #[test]
    fn list_offsets_match_the_reference() {
        let mut rng = StdRng::seed_from_u64(4);
        for _ in 0..2000 {
            let depth = rng.random_range(1..4);
            let mut list_defs = Vec::new();
            let mut d = 0u8;
            for _ in 0..depth {
                d += rng.random_range(1..3);
                list_defs.push(d);
            }
            let max_def = d + rng.random_range(0..2);
            let rows = rng.random_range(0..80);
            let (def, rep) = nested_levels(&mut rng, rows, &list_defs, max_def);
            let k = rng.random_range(0..depth);
            let list = ListLevels {
                slot_def: if k == 0 { 0 } else { list_defs[k - 1] },
                elem_def: list_defs[k],
                rep: k as u8 + 1,
            };
            let all_max = rng.random_bool(0.2);
            let max = vec![max_def; def.len()];
            let def = if all_max { None } else { Some(def.as_slice()) };
            let base = rng.random_range(0..5);
            let (want_offsets, want_validity) =
                list_reference(def.or_else(|| all_max.then_some(&max)), &rep, list, base);
            let mut offsets = vec![base];
            let mut validity = BooleanBufferBuilder::new(0);
            let lists = list_offsets(def, &rep, list, Some(&mut validity), &mut offsets).unwrap();
            assert_eq!(offsets, want_offsets);
            assert_eq!(bits(&validity), want_validity);
            assert_eq!(lists, want_validity.len());
            // The element count of the list is the slot count of its element
            let child = SlotLevels {
                len: rep.len(),
                def,
                rep: Some(&rep),
                slot_def: list.elem_def,
                slot_rep: list.rep,
            };
            let last = *offsets.last().unwrap();
            assert_eq!(count_slots(&child).unwrap(), (last - base) as usize);
        }
    }

    #[test]
    fn list_offsets_reject_bad_input() {
        let list = ListLevels {
            slot_def: 0,
            elem_def: 1,
            rep: 1,
        };
        let mut offsets = Vec::new();
        assert!(list_offsets(None, &[0], list, None, &mut offsets).is_err());
        let mut offsets = vec![-1];
        assert!(list_offsets(None, &[0], list, None, &mut offsets).is_err());
        let mut offsets = vec![i32::MAX];
        assert!(list_offsets(None, &[0], list, None, &mut offsets).is_err());
        let mut offsets = vec![0];
        assert!(list_offsets(Some(&[1, 1]), &[0], list, None, &mut offsets).is_err());
        assert_eq!(offsets, [0]);
        // Repetition levels of any value never index out of bounds
        let rep: Vec<u8> = (0..=255).collect();
        let def: Vec<u8> = (0..=255).rev().collect();
        let mut offsets = vec![0];
        let mut validity = BooleanBufferBuilder::new(0);
        list_offsets(Some(&def), &rep, list, Some(&mut validity), &mut offsets).unwrap();
        assert!(check_nesting(&def, &rep, &[1, 2, 3], 0).is_err());
    }
}
