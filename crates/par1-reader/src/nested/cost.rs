//! Precomputed level-cost lookup tables, row-end block indexing, and block/scalar
//! budget scanning for repeated nested leaves.

use par1_format::errors::{ParquetError, Result};
use par1_kernel::levels::mask;
use par1_kernel::levels::nested::{RowEndBlock, SeparableCostSpec};

/// Levels scanned at a time without a per-level branch.
pub(super) const SCAN_CHUNK: usize = 64;

/// Maximum estimated bits charged to a single level (128 TiB), exceeding any
/// practical read budget.
pub(super) const MAX_LEVEL_BITS: u64 = 1 << 50;

/// Estimated bits of a completed row held ahead besides its levels: where it
/// ends, at most one row-end block of its own.
pub(crate) const ROW_END_BITS: u64 = 8 * size_of::<EndBlock>() as u64;

/// Estimated bits of the levels of a leaf in what the assembly of its field
/// produces (see `crate::nested`): a level of repetition level `r` and
/// definition level `d` costs `base + by_def[d] - by_rep[r]` (at least `base`),
/// plus `value` when `d` is the maximum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LevelCost {
    /// What every level costs: its two levels, and a validity bit of each
    /// node above that may have one.
    pub(crate) base: u64,
    /// By definition level (`max_def + 1` of them): the slots of the nodes
    /// from the top down to the last one with a slot at that level, and the
    /// padding of that node if it is a fixed-size list left null or empty.
    pub(crate) by_def: Vec<u64>,
    /// By repetition level (`max_rep + 1` of them): the part of `by_def` of
    /// the nodes that a level of that repetition level continues, rather
    /// than opens a slot of.
    pub(crate) by_rep: Vec<u64>,
    /// Bytes of a value, in bits, estimated from chunk metadata for a byte
    /// array (0 otherwise). Shortens batches without counting against the
    /// single-row limit.
    pub(crate) value: u64,
    /// Bits `value` counts per byte of value: 8, or 16 below a fixed-size list.
    pub(crate) value_scale: u64,
    /// Estimated bytes of a row of one slot of the leaf, for the soft target
    /// of a batch: 2, plus the width of a slot.
    pub(crate) weight: u64,
}

/// Precomputed level-cost lookup tables shared across row groups via
/// `Arc<NestedField>`, allocated once per repeated leaf at schema compile time.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct CostTables {
    base: u64,
    by_def: Box<[u64; 256]>,
    by_rep: Box<[u64; 256]>,
    /// Precomputed `base + by_def[d].saturating_sub(by_rep[r])` indexed by
    /// `(r << 4) | d` when both `max_def < 16` and `max_rep < 16`.
    pair: Option<Box<[u64; 256]>>,
    /// `by_def[0]`, starting point for the separable telescoping sum.
    def_base: u64,
    /// Non-zero step deltas `(d, by_def[d] - by_def[d - 1])` strictly below
    /// `max_def`. Signed deltas preserve exactness when `FixedSizeList` null
    /// padding makes `by_def` non-monotonic at element boundaries.
    def_steps: Vec<(u8, i64)>,
    /// Step delta at `max_def` (`0` when `max_def == 0` or unchanged).
    def_max_delta: i64,
    /// `by_rep[0]` and non-zero step deltas `(r, by_rep[r] - by_rep[r - 1])`
    /// for `1..=max_rep`.
    rep_base: u64,
    rep_steps: Vec<(u8, i64)>,
    /// True iff `by_def[d] >= by_rep[r]` for every valid `(r, d)` permitted by
    /// `list_defs`, so `base + by_def[d] - by_rep[r]` is linearly separable and
    /// bit-exact without `saturating_sub`.
    separable: bool,
    max_def: u8,
    max_rep: u8,
}

impl CostTables {
    pub(crate) fn new(max_def: u8, list_defs: &[u8], cost: &LevelCost) -> Self {
        let table = |from: &[u64]| {
            let mut to = Box::new([0u64; 256]);
            for (to, &from) in to.iter_mut().zip(from) {
                *to = from.min(MAX_LEVEL_BITS);
            }
            to
        };
        let by_def = table(&cost.by_def);
        let by_rep = table(&cost.by_rep);
        let base = cost.base.min(MAX_LEVEL_BITS);
        let max_rep = list_defs.len() as u8;
        let pair = (max_def < 16 && max_rep < 16).then(|| {
            let mut pair = Box::new([0u64; 256]);
            for r in 0..=usize::from(max_rep) {
                for d in 0..=usize::from(max_def) {
                    pair[(r << 4) | d] = base + by_def[d].saturating_sub(by_rep[r]);
                }
            }
            pair
        });
        let def_base = by_def[0];
        let mut def_steps = Vec::new();
        let mut def_max_delta = 0i64;
        for d in 1..=usize::from(max_def) {
            let delta = by_def[d] as i64 - by_def[d - 1] as i64;
            if d == usize::from(max_def) {
                def_max_delta = delta;
            } else if delta != 0 {
                def_steps.push((d as u8, delta));
            }
        }
        let rep_base = by_rep[0];
        let mut rep_steps = Vec::new();
        for r in 1..=usize::from(max_rep) {
            let delta = by_rep[r] as i64 - by_rep[r - 1] as i64;
            if delta != 0 {
                rep_steps.push((r as u8, delta));
            }
        }
        let total_def_steps = def_steps.len() + usize::from(def_max_delta != 0);
        let mut separable = total_def_steps <= 16 && rep_steps.len() <= 16;
        if separable {
            'check: for r in 0..=usize::from(max_rep) {
                let min_d = if r == 0 {
                    0usize
                } else {
                    usize::from(list_defs[r - 1])
                };
                for d in min_d..=usize::from(max_def) {
                    if by_def[d] < by_rep[r] {
                        separable = false;
                        break 'check;
                    }
                }
            }
        }
        Self {
            base,
            by_def,
            by_rep,
            pair,
            def_base,
            def_steps,
            def_max_delta,
            rep_base,
            rep_steps,
            separable,
            max_def,
            max_rep,
        }
    }

    /// Maximum hard bits (excluding value bytes) any single level can add.
    pub(super) fn max_level_hard_bits(&self) -> u64 {
        let max_def = self.by_def.iter().copied().max().unwrap_or(0);
        self.base.saturating_add(max_def)
    }
}

/// Where a row whole in the buffer ends: the chunk position of the level after
/// it, and the running estimates there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RowEnd {
    pub(super) at: u64,
    pub(super) bits: u64,
    pub(super) soft: u64,
}

/// Ends of rows that start in a run of at most 64 levels from position `at`.
pub(super) type EndBlock = RowEndBlock;

/// Compact block index of completed row ends buffered ahead (up to 64 levels
/// per [`EndBlock`]).
#[derive(Debug, Default)]
pub(super) struct Ends {
    blocks: Vec<EndBlock>,
    len: usize,
}

impl Ends {
    /// Number of row ends stored.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Appends the block for a run starting at `at`, with non-zero row-start
    /// mask `starts` and running estimates `bits` and `soft` immediately before
    /// `at`.
    pub(super) fn push(&mut self, at: u64, starts: u64, bits: u64, soft: u64) {
        debug_assert!(starts != 0);
        let first = self.len;
        self.blocks.push(EndBlock {
            at,
            starts,
            bits,
            soft,
            first,
        });
        self.len += starts.count_ones() as usize;
    }

    /// Exposes the backing block slice vector and running end count for the
    /// batched separable level scanner.
    #[inline(always)]
    pub(super) fn parts_mut(&mut self) -> (&mut Vec<EndBlock>, &mut usize) {
        (&mut self.blocks, &mut self.len)
    }

    /// Drops row ends starting at block boundary `len`.
    pub(super) fn truncate(&mut self, len: usize) {
        while self.blocks.last().is_some_and(|b| b.first >= len) {
            self.blocks.pop();
        }
        debug_assert!(self.blocks.last().is_none_or(|b| b.first + b.ends() == len));
        self.len = self.len.min(len);
    }

    pub(super) fn clear(&mut self) {
        self.blocks.clear();
        self.len = 0;
    }

    /// Returns the block containing row end `i` and its rank inside that block.
    pub(super) fn find(&self, i: usize) -> Option<(&EndBlock, usize)> {
        if i >= self.len {
            return None;
        }
        let b = self
            .blocks
            .partition_point(|b| b.first <= i)
            .checked_sub(1)?;
        let block = self.blocks.get(b)?;
        Some((block, i - block.first))
    }

    /// Drops blocks whose row ends are all strictly before `i`, returning how
    /// many row ends were removed.
    pub(super) fn drain_before(&mut self, i: usize) -> usize {
        let n = self.blocks.partition_point(|b| b.first + b.ends() <= i);
        let removed = match self.blocks.get(n) {
            Some(b) => b.first,
            None => self.len,
        };
        self.blocks.drain(..n);
        for b in &mut self.blocks {
            b.first -= removed;
        }
        self.len -= removed;
        removed
    }
}

/// Why a scan of decoded levels stopped.
pub(super) enum Scanned {
    /// Requested number of rows are now complete.
    Rows,
    /// Running estimate exceeded the active budget stop.
    Limit,
    /// All currently decoded levels were scanned.
    More,
}

/// Chunk-bound view over [`CostTables`] combining structural level bits with
/// per-chunk estimated byte-array value bits.
pub(super) struct Costs<'a> {
    pub(super) tables: &'a CostTables,
    /// Estimated value bits for a level at `max_def` (0 otherwise).
    pub(super) value: u64,
}

impl<'a> Costs<'a> {
    /// Borrows this cost model as a kernel [`SeparableCostSpec`] when it is
    /// linearly separable.
    #[inline(always)]
    pub(super) fn separable_spec(&self) -> Option<SeparableCostSpec<'a>> {
        let t = self.tables;
        t.separable.then_some(SeparableCostSpec {
            base: t.base,
            by_def: &t.by_def,
            by_rep: &t.by_rep,
            def_base: t.def_base,
            def_steps: &t.def_steps,
            def_max_delta: t.def_max_delta,
            rep_base: t.rep_base,
            rep_steps: &t.rep_steps,
            value: self.value,
            row_end_bits: ROW_END_BITS,
            max_def: t.max_def,
            max_rep: t.max_rep,
        })
    }

    /// Estimate of a level `(r, d)` excluding value bytes.
    #[inline(always)]
    pub(super) fn level(&self, r: u8, d: u8) -> u64 {
        let t = self.tables;
        match &t.pair {
            Some(pair) => pair[usize::from((r << 4) | (d & 15))],
            None => t.base + t.by_def[usize::from(d)].saturating_sub(t.by_rep[usize::from(r)]),
        }
    }

    #[inline(always)]
    fn chunk_sum_scalar(&self, rep: &[u8; SCAN_CHUNK], def: &[u8; SCAN_CHUNK]) -> u64 {
        let mut sums = [0u64; 4];
        for (r, d) in rep.as_chunks::<4>().0.iter().zip(def.as_chunks::<4>().0) {
            for (s, (&r, &d)) in sums.iter_mut().zip(r.iter().zip(d)) {
                *s += self.level(r, d);
            }
        }
        sums.iter().sum()
    }

    #[inline(always)]
    fn chunk_sum_separable(
        &self,
        rep: &[u8; SCAN_CHUNK],
        def: &[u8; SCAN_CHUNK],
        row_starts_all: u64,
        c_max_def: u64,
    ) -> u64 {
        let t = self.tables;
        let sum_def = if c_max_def == SCAN_CHUNK as u64 {
            (SCAN_CHUNK as u64) * t.by_def[usize::from(t.max_def)]
        } else if mask::eq(def, def[0]) == u64::MAX {
            (SCAN_CHUNK as u64) * t.by_def[usize::from(def[0])]
        } else {
            let mut acc =
                (SCAN_CHUNK as i64) * (t.def_base as i64) + t.def_max_delta * (c_max_def as i64);
            for &(threshold, delta) in &t.def_steps {
                acc += delta * (mask::ge(def, threshold).count_ones() as i64);
            }
            acc as u64
        };

        let c0 = row_starts_all.count_ones() as u64;
        let sum_rep = match t.max_rep {
            0 => (SCAN_CHUNK as u64) * t.by_rep[0],
            1 => c0 * t.by_rep[0] + (SCAN_CHUNK as u64 - c0) * t.by_rep[1],
            2 => {
                let c2 = mask::eq(rep, 2).count_ones() as u64;
                let c1 = SCAN_CHUNK as u64 - c0 - c2;
                c0 * t.by_rep[0] + c1 * t.by_rep[1] + c2 * t.by_rep[2]
            }
            _ => {
                let mut acc = (SCAN_CHUNK as i64) * (t.rep_base as i64);
                for &(threshold, delta) in &t.rep_steps {
                    acc += delta * (mask::ge(rep, threshold).count_ones() as i64);
                }
                acc as u64
            }
        };

        let sum = (SCAN_CHUNK as u64) * t.base + sum_def - sum_rep;
        debug_assert_eq!(sum, self.chunk_sum_scalar(rep, def));
        sum
    }

    /// Counts estimates for one [`SCAN_CHUNK`] starting at chunk position `at`
    /// from running estimates `start` (without and with value bytes), appending
    /// completed row ends to `ends`. `row_starts_all` must equal `mask::eq(rep, 0)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "chunk levels, precomputed row starts, running offsets, and ends sink"
    )]
    #[inline]
    pub(super) fn chunk(
        &self,
        rep: &[u8; SCAN_CHUNK],
        def: &[u8; SCAN_CHUNK],
        row_starts_all: u64,
        start: (u64, u64),
        open: bool,
        at: u64,
        ends: &mut Ends,
    ) -> (u64, u64) {
        let c_max_def = mask::eq(def, self.tables.max_def).count_ones() as u64;
        let sum = if self.tables.separable {
            self.chunk_sum_separable(rep, def, row_starts_all, c_max_def)
        } else {
            self.chunk_sum_scalar(rep, def)
        };
        let mut row_ends = row_starts_all;
        if !open {
            row_ends &= !1;
        }
        let (bits, soft) = start;
        if row_ends != 0 {
            ends.push(at, row_ends, bits, soft);
        }
        let own = sum + u64::from(row_ends.count_ones()) * ROW_END_BITS;
        let values = self.value * c_max_def;
        (bits + own, soft + own + values)
    }

    /// Recomputes row end `rank` (0-based) within `block`, given the buffered
    /// `rep` and `def` slices beginning at `block.at`.
    pub(super) fn row_end(&self, block: &EndBlock, rank: usize, rep: &[u8], def: &[u8]) -> RowEnd {
        let mut starts = block.starts;
        for _ in 0..rank {
            starts &= starts.wrapping_sub(1);
        }
        let j = starts.trailing_zeros() as usize;
        let (mut sum, mut values) = (0u64, 0u64);
        let max_def = self.tables.max_def;
        for (&r, &d) in rep.iter().zip(def).take(j) {
            sum += self.level(r, d);
            values += u64::from(d == max_def);
        }
        let own = sum + (rank as u64 + 1) * ROW_END_BITS;
        RowEnd {
            at: block.at + j as u64,
            bits: block.bits + own,
            soft: block.soft + own + self.value * values,
        }
    }

    /// Scans `rep` and `def` starting at chunk position `at` one level at a
    /// time until `want` rows are whole after `ends_head`, an estimate exceeds
    /// `(stop_hard, stop_soft)`, or input ends.
    #[expect(clippy::too_many_arguments, reason = "the state of a scan")]
    pub(super) fn levels(
        &self,
        rep: &[u8],
        def: &[u8],
        start: (u64, u64),
        open: &mut bool,
        at: u64,
        ends: &mut Ends,
        (ends_head, want): (usize, usize),
        (stop_hard, stop_soft): (u64, u64),
        rows: (&mut u64, u64),
    ) -> Result<(usize, (u64, u64), Scanned)> {
        let (mut bits, mut soft) = start;
        let max_def = self.tables.max_def;
        let mut i = 0;
        for (&r, &d) in rep.iter().zip(def) {
            if r == 0 {
                if *rows.0 >= rows.1 {
                    return Err(too_many_rows(rows.1));
                }
                if *open {
                    ends.push(at + i as u64, 1, bits, soft);
                    bits += ROW_END_BITS;
                    soft += ROW_END_BITS;
                    *open = false;
                    if ends.len() - ends_head >= want {
                        return Ok((i, (bits, soft), Scanned::Rows));
                    }
                }
                *rows.0 += 1;
            }
            let cost = self.level(r, d);
            bits += cost;
            soft += cost + self.value * u64::from(d == max_def);
            *open = true;
            i += 1;
            if bits > stop_hard || soft > stop_soft {
                return Ok((i, (bits, soft), Scanned::Limit));
            }
        }
        Ok((i, (bits, soft), Scanned::More))
    }
}

#[cold]
pub(super) fn too_many_rows(rows: u64) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "a column chunk holds more rows than the {rows} of its row group"
    ))
}

#[cfg(test)]
mod tests {
    use par1_kernel::levels::count_eq;
    use rand::prelude::*;

    use super::*;

    /// [`Costs::chunk`], with and without the paired lookup table, matches the
    /// scalar [`Costs::levels`] loop.
    #[test]
    fn chunks_count_as_the_level_loop() {
        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..2000 {
            let max_def = rng.random_range(0..20u8);
            let max_rep = rng.random_range(0..20u8);
            let base = rng.random_range(0..100);
            let mut by_def = Box::new([0u64; 256]);
            let mut by_rep = Box::new([0u64; 256]);
            for d in by_def.iter_mut().take(usize::from(max_def) + 1) {
                *d = rng.random_range(0..1000);
            }
            for r in by_rep.iter_mut().take(usize::from(max_rep) + 1) {
                *r = rng.random_range(0..1000);
            }
            let value = match rng.random_bool(0.5) {
                true => rng.random_range(1..500),
                false => 0,
            };
            let starts = rng.random_range(0.0..1.0);
            let rep: [u8; SCAN_CHUNK] = std::array::from_fn(|_| match rng.random_bool(starts) {
                true => 0,
                false => rng.random_range(0..=max_rep),
            });
            let def: [u8; SCAN_CHUNK] = std::array::from_fn(|_| rng.random_range(0..=max_def));
            let open = rng.random_bool(0.5);
            let bits = rng.random_range(0..1u64 << 40);
            let start = (bits, bits + rng.random_range(0..1u64 << 30));
            let at = rng.random_range(0..1u64 << 40);

            let level_cost = LevelCost {
                base,
                by_def: by_def[..=usize::from(max_def)].to_vec(),
                by_rep: by_rep[..=usize::from(max_rep)].to_vec(),
                value,
                value_scale: 8,
                weight: 1,
            };
            let dummy_list_defs = vec![0u8; usize::from(max_rep)];
            let base_tables = CostTables::new(max_def, &dummy_list_defs, &level_cost);
            let mut no_pair_tables = CostTables::new(max_def, &dummy_list_defs, &level_cost);
            no_pair_tables.pair = None;
            let row_starts_all = mask::eq(&rep, 0);
            for tables in [&base_tables, &no_pair_tables] {
                let costs = Costs { tables, value };
                let (mut want, mut o, mut begun) = (Ends::default(), open, 0);
                let (n, (b, s), _) = costs
                    .levels(
                        &rep,
                        &def,
                        start,
                        &mut o,
                        at,
                        &mut want,
                        (0, usize::MAX),
                        (u64::MAX, u64::MAX),
                        (&mut begun, u64::MAX),
                    )
                    .unwrap();
                assert_eq!(n, SCAN_CHUNK);
                let mut ends = Ends::default();
                let got = costs.chunk(&rep, &def, row_starts_all, start, open, at, &mut ends);
                assert_eq!(got, (b, s));
                let all = |ends: &Ends| -> Vec<RowEnd> {
                    (0..ends.len())
                        .map(|i| {
                            let (block, rank) = ends.find(i).unwrap();
                            let from = usize::try_from(block.at - at).unwrap();
                            costs.row_end(block, rank, &rep[from..], &def[from..])
                        })
                        .collect()
                };
                assert_eq!(all(&ends), all(&want));
                assert_eq!(
                    ends.len(),
                    usize::from(open) * usize::from(rep[0] == 0) + count_eq(&rep[1..], 0)
                );
            }
        }
    }

    /// Separable SIMD `Costs::chunk` matches scalar `Costs::levels` bit-for-bit
    /// across schemas with non-monotonic `FixedSizeList` null-padding spikes in
    /// `by_def`, `max_rep` from 1 to 5, all-max runs, all-null runs, and mixed
    /// valid nesting levels.
    #[test]
    fn separable_chunk_matches_scalar_including_fixed_size_list_padding() {
        let mut rng = StdRng::seed_from_u64(0x5E9A_BAB1);
        for _ in 0..1000 {
            let max_rep = rng.random_range(1..=5u8);
            let mut list_defs = Vec::with_capacity(usize::from(max_rep));
            let mut cur_d = 0u8;
            for _ in 0..max_rep {
                cur_d += rng.random_range(1..=3u8);
                list_defs.push(cur_d);
            }
            let max_def = cur_d + rng.random_range(0..=3u8);
            let base = rng.random_range(16..64u64);

            let mut by_rep = vec![0u64; usize::from(max_rep) + 1];
            for r in 1..=usize::from(max_rep) {
                by_rep[r] = by_rep[r - 1] + rng.random_range(32..=128u64);
            }
            let mut by_def = vec![0u64; usize::from(max_def) + 1];
            let mut prefix = rng.random_range(32..=128u64);
            for (d, slot) in by_def.iter_mut().enumerate() {
                let d_u8 = d as u8;
                for (idx, &ld) in list_defs.iter().enumerate() {
                    if d_u8 >= ld {
                        prefix = prefix.max(by_rep[idx + 1] + 32);
                    }
                }
                let is_padding_level = list_defs.iter().any(|&ld| d_u8 + 1 == ld || d_u8 + 2 == ld);
                let pad = if is_padding_level && rng.random_bool(0.6) {
                    rng.random_range(512..=4096u64)
                } else {
                    0
                };
                *slot = prefix + pad;
                if rng.random_bool(0.5) {
                    prefix += rng.random_range(0..=64u64);
                }
            }

            let value = if rng.random_bool(0.5) {
                rng.random_range(8..=512u64)
            } else {
                0
            };
            let level_cost = LevelCost {
                base,
                by_def,
                by_rep,
                value,
                value_scale: 8,
                weight: 8,
            };
            let tables = CostTables::new(max_def, &list_defs, &level_cost);
            assert!(
                tables.separable,
                "schema with list_defs={list_defs:?} max_def={max_def} should be separable"
            );
            let costs = Costs {
                tables: &tables,
                value,
            };

            for mode in 0..3 {
                let mut rep = [0u8; SCAN_CHUNK];
                let mut def = [0u8; SCAN_CHUNK];
                match mode {
                    0 => {
                        def.fill(max_def);
                        for r in &mut rep {
                            *r = rng.random_range(0..=max_rep);
                        }
                    }
                    1 => {
                        let d_const = rng.random_range(0..=max_def);
                        def.fill(d_const);
                        let valid_max_r =
                            list_defs.iter().take_while(|&&ld| ld <= d_const).count() as u8;
                        for r in &mut rep {
                            *r = rng.random_range(0..=valid_max_r);
                        }
                    }
                    _ => {
                        for i in 0..SCAN_CHUNK {
                            let r = rng.random_range(0..=max_rep);
                            let min_d = if r == 0 {
                                0
                            } else {
                                list_defs[usize::from(r - 1)]
                            };
                            rep[i] = r;
                            def[i] = rng.random_range(min_d..=max_def);
                        }
                    }
                }
                let row_starts_all = mask::eq(&rep, 0);
                let open = rng.random_bool(0.5);
                let start = (1000, 2000);
                let mut want_ends = Ends::default();
                let (mut o, mut begun) = (open, 0u64);
                let (n, want, _) = costs
                    .levels(
                        &rep,
                        &def,
                        start,
                        &mut o,
                        4096,
                        &mut want_ends,
                        (0, usize::MAX),
                        (u64::MAX, u64::MAX),
                        (&mut begun, u64::MAX),
                    )
                    .unwrap();
                assert_eq!(n, SCAN_CHUNK);
                let mut got_ends = Ends::default();
                let got = costs.chunk(&rep, &def, row_starts_all, start, open, 4096, &mut got_ends);
                assert_eq!(got, want, "mode={mode} max_rep={max_rep} max_def={max_def}");
            }
        }
    }

    #[test]
    fn scan_separable_costs_matches_scalar_levels() {
        use par1_kernel::levels::nested::{
            SeparableScanLimits, SeparableScanState, SeparableScanStop, scan_separable_costs,
        };

        let mut rng = StdRng::seed_from_u64(0x5CA9_C057);
        for case in 0..800 {
            let max_rep = rng.random_range(0..=4u8);
            let mut list_defs = Vec::with_capacity(usize::from(max_rep));
            let mut cur_d = 0u8;
            for _ in 0..max_rep {
                cur_d += rng.random_range(1..=2u8);
                list_defs.push(cur_d);
            }
            let max_def = cur_d + rng.random_range(0..=2u8);
            let base = rng.random_range(8..=64u64);
            let mut by_def = vec![0u64; usize::from(max_def) + 1];
            let mut by_rep = vec![0u64; usize::from(max_rep) + 1];
            let mut acc = rng.random_range(0..=32u64);
            for (d, slot) in by_def.iter_mut().enumerate().take(usize::from(max_def) + 1) {
                if case % 5 == 0 && d > 0 && d == usize::from(max_def) {
                    let floor = list_defs
                        .iter()
                        .enumerate()
                        .filter(|&(_, &ld)| usize::from(ld) <= d)
                        .map(|(idx, _)| by_rep[idx + 1])
                        .max()
                        .unwrap_or(0);
                    acc = floor + rng.random_range(0..=16u64);
                } else {
                    acc += rng.random_range(0..=64u64);
                }
                *slot = acc;
                if let Some(pos) = list_defs.iter().position(|&ld| usize::from(ld) == d) {
                    by_rep[pos + 1] = (*slot).saturating_sub(rng.random_range(0..=16u64));
                }
            }
            let value = if rng.random_bool(0.5) {
                rng.random_range(0..=256u64)
            } else {
                0
            };
            let level_cost = LevelCost {
                base,
                by_def,
                by_rep,
                value,
                value_scale: 8,
                weight: 8,
            };
            let tables = CostTables::new(max_def, &list_defs, &level_cost);
            let costs = Costs {
                tables: &tables,
                value,
            };
            let Some(spec) = costs.separable_spec() else {
                continue;
            };
            let len = match case % 7 {
                0 => 0,
                1 => 1,
                2 => 63,
                3 => 64,
                4 => 65,
                _ => rng.random_range(2..=260),
            };
            let mut rep = Vec::with_capacity(len);
            let mut def = Vec::with_capacity(len);
            let mode = case % 4;
            let d_const = rng.random_range(0..=max_def);
            for _ in 0..len {
                let d = match mode {
                    0 => max_def,
                    1 => d_const,
                    _ => rng.random_range(0..=max_def),
                };
                let valid_max_r = list_defs.iter().take_while(|&&ld| ld <= d).count() as u8;
                let r = if mode == 2 {
                    0
                } else {
                    rng.random_range(0..=valid_max_r)
                };
                rep.push(r);
                def.push(d);
            }
            let open0 = rng.random_bool(0.5);
            let start = (rng.random_range(0..500u64), rng.random_range(0..500u64));
            let base_at = 1024u64;
            let want = match case % 6 {
                0 => 0,
                1 => 1,
                2 => rng.random_range(1..=4),
                3 => 64,
                4 => usize::MAX,
                _ => rng.random_range(1..=len.max(1) + 2),
            };
            let stop_hard = if case % 9 == 0 {
                start.0 + rng.random_range(0..4000u64)
            } else {
                u64::MAX
            };
            let stop_soft = if case % 11 == 0 {
                start.1 + rng.random_range(0..6000u64)
            } else {
                u64::MAX
            };
            let num_rows = if case % 13 == 0 {
                rng.random_range(0..=len.min(80) as u64)
            } else {
                u64::MAX
            };

            let mut want_ends = Ends::default();
            want_ends.push(0, 0b101, 0, 0);
            let ends_head = 2usize;
            let (mut want_open, mut want_begun) = (open0, 0u64);
            let want_res = costs.levels(
                &rep,
                &def,
                start,
                &mut want_open,
                base_at,
                &mut want_ends,
                (ends_head, want),
                (stop_hard, stop_soft),
                (&mut want_begun, num_rows),
            );

            let mut got_ends = Ends::default();
            got_ends.push(0, 0b101, 0, 0);
            let mut state = SeparableScanState {
                base_at,
                bits: start.0,
                soft: start.1,
                open: open0,
                rows_begun: 0,
                ends_len: got_ends.len(),
            };
            let limits = SeparableScanLimits {
                target_ends: ends_head.saturating_add(want),
                stop_hard,
                stop_soft,
                num_rows,
            };
            let (blocks, ends_len) = got_ends.parts_mut();
            let (done, stop) = scan_separable_costs(&rep, &def, &spec, limits, &mut state, blocks);
            *ends_len = state.ends_len;
            let (mut got_open, mut got_begun) = (state.open, state.rows_begun);
            let got_res = match stop {
                SeparableScanStop::Rows => Ok((done, (state.bits, state.soft), Scanned::Rows)),
                SeparableScanStop::More => Ok((done, (state.bits, state.soft), Scanned::More)),
                SeparableScanStop::Fallback => costs
                    .levels(
                        &rep[done..],
                        &def[done..],
                        (state.bits, state.soft),
                        &mut got_open,
                        base_at + done as u64,
                        &mut got_ends,
                        (ends_head, want),
                        (stop_hard, stop_soft),
                        (&mut got_begun, num_rows),
                    )
                    .map(|(n, totals, sc)| (done + n, totals, sc)),
            };

            match (want_res, got_res) {
                (Err(_), Err(_)) => {}
                (Ok((wn, wt, ws)), Ok((gn, gt, gs))) => {
                    assert_eq!(
                        (gn, gt, got_open, got_begun),
                        (wn, wt, want_open, want_begun)
                    );
                    assert_eq!(std::mem::discriminant(&gs), std::mem::discriminant(&ws));
                    assert_eq!(got_ends.len(), want_ends.len());
                    for idx in ends_head..want_ends.len() {
                        let (wb, wr) = want_ends.find(idx).unwrap();
                        let (gb, gr) = got_ends.find(idx).unwrap();
                        let wo = (wb.at - base_at) as usize;
                        let go = (gb.at - base_at) as usize;
                        assert_eq!(
                            costs.row_end(gb, gr, &rep[go..], &def[go..]),
                            costs.row_end(wb, wr, &rep[wo..], &def[wo..]),
                            "case={case} idx={idx}"
                        );
                    }
                }
                (w, g) => panic!("case={case}: want {:?}, got {:?}", w.is_ok(), g.is_ok()),
            }
        }
    }
}
