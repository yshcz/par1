//! Definition and repetition levels of the leaves of nested columns.
//!
//! The levels are computed top-down, one node of the Arrow type at a time,
//! for a sequence of *entries*: the levels of the leaf in the making. An
//! entry either ended above the node, at a null or an empty list, with its
//! final definition level, or reaches the node at one of its slots. The
//! entries that reach a node map in order to the node's reached slots,
//! which are a range of the node's array with a bitmap of the reached ones
//! when not all of them are. A struct node only ANDs its validity into
//! that bitmap; a list node expands each reached entry into its elements;
//! the leaf fills in the final definition level of the entries that reach
//! it. Levels are `u8`, built in bulk wherever whole runs share them.
//!
//! The values written are the leaf slots reached and valid: the leaf array
//! is handed to the value encoders with that write mask as its validity,
//! so that they select values as they do for flat columns.

use std::sync::{Arc, OnceLock};

use arrow_array::cast::AsArray;
use arrow_array::types::ByteArrayType;
use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericByteArray, GenericListArray, GenericListViewArray,
    MapArray, OffsetSizeTrait, StructArray, downcast_run_array, make_array,
};
use arrow_buffer::bit_chunk_iterator::BitChunks;
use arrow_buffer::bit_iterator::BitIndexIterator;
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder, NullBuffer, OffsetBuffer};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{DataType, Field, FieldRef};
use par1_format::errors::{ParquetError, Result};

use crate::dict_input::{check_nulls, runs_as_dictionary};
use par1_ir::levels::skip_rows;

/// The definition level of an entry that reaches the node being visited.
const REACHED: u8 = u8::MAX;

/// The largest supported definition or repetition level.
pub const MAX_LEVEL: u8 = REACHED - 1;

/// Rows between the entries of [`Levels::row_index`].
const ROW_INDEX_STEP: usize = 256;

/// How the slots of a node map to the slots of its child.
#[derive(Debug, Clone)]
enum Layer {
    List(OffsetBuffer<i32>),
    LargeList(OffsetBuffer<i64>),
    Fixed(usize),
}

impl Layer {
    #[inline]
    fn map(&self, i: usize) -> usize {
        match self {
            Self::List(o) => o[i] as usize,
            Self::LargeList(o) => o[i] as usize,
            Self::Fixed(size) => i * size,
        }
    }
}

/// The levels of one leaf of a nested column, and where its rows are in the
/// leaf array.
#[derive(Debug)]
pub struct Levels {
    /// Definition level per value slot.
    pub def: Vec<u8>,
    /// `None` without repetition levels; shared by the leaves of a list.
    rep: Option<Arc<Vec<u8>>>,
    /// Maximum definition level of this leaf.
    pub max_def: u8,
    /// Maximum repetition level of this leaf.
    pub max_rep: u8,
    /// Top-level rows.
    pub rows: usize,
    layers: Vec<Layer>,
    /// The slot of the leaf's Arrow array where the leaf column's array starts.
    base: usize,
    /// The level of every [`ROW_INDEX_STEP`]th row, built when first needed.
    row_index: OnceLock<Vec<usize>>,
}

impl Levels {
    /// Converts these levels to a mapping over only the present leaf values,
    /// returning their indices in the source leaf of `slots` physical rows.
    ///
    /// # Errors
    ///
    /// Returns an error if the levels or validity do not match the slot ranges.
    #[cfg(feature = "writer")]
    pub fn to_compact_ir(
        &self,
        slots: usize,
        nulls: Option<&NullBuffer>,
    ) -> Result<(par1_ir::levels::Levels, Vec<usize>)> {
        use par1_ir::column::{Offsets, Values};
        use par1_ir::levels::{Layer as IrLayer, Levels as IrLevels};
        let mut starts = Vec::with_capacity(self.rows + 1);
        let mut present = 0_i64;
        let rep = self.rep();
        for (i, &def) in self.def.iter().enumerate() {
            if rep.is_none_or(|rep| rep.get(i) == Some(&0)) {
                starts.push(present);
            }
            present += i64::from(def == self.max_def);
        }
        starts.push(present);
        let invalid = || {
            ParquetError::InvalidInput("Nested levels do not match the Arrow leaf's slots".into())
        };
        if starts.len() != self.rows + 1
            || self.slot(self.rows) != slots
            || nulls.is_some_and(|nulls| nulls.len() != slots)
        {
            return Err(invalid());
        }
        let mut selected = Vec::new();
        for (row, bounds) in starts.windows(2).enumerate() {
            let from = selected.len();
            selected.extend(
                (self.slot(row)..self.slot(row + 1))
                    .filter(|&slot| nulls.is_none_or(|nulls| nulls.is_valid(slot))),
            );
            if i64::try_from(selected.len() - from) != Ok(bounds[1] - bounds[0]) {
                return Err(invalid());
            }
        }
        let slots = IrLayer::List(Arc::new(Offsets::I64(Values::Owned(starts))));
        let levels = IrLevels::new(
            self.def.clone(),
            self.rep.clone(),
            self.max_def,
            self.max_rep,
            self.rows,
            vec![slots],
            0,
        )?;
        Ok((levels, selected))
    }

    /// Repetition level per value slot, or `None` when `max_rep == 0`.
    pub fn rep(&self) -> Option<&[u8]> {
        self.rep.as_deref().map(Vec::as_slice)
    }

    /// The slot of the leaf column's array where row `row` (`0..=rows`)
    /// starts.
    #[inline]
    pub fn slot(&self, row: usize) -> usize {
        let mut i = row;
        for layer in &self.layers {
            i = layer.map(i);
        }
        i - self.base
    }

    /// The largest row in `from..=to` that starts at or before `slot`.
    pub fn last_row_at(&self, from: usize, to: usize, slot: usize) -> usize {
        let (mut lo, mut hi) = (from, to);

        // slot(lo) <= slot, find the last such row
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);

            if self.slot(mid) <= slot {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }

        lo
    }

    /// The level where row `row` (`0..=rows`) starts.
    pub fn level(&self, row: usize) -> usize {
        let Some(rep) = self.rep() else {
            return row;
        };

        if row == 0 || row == self.rows {
            return if row == 0 { 0 } else { rep.len() };
        }

        let index = self.row_index.get_or_init(|| {
            let mut index = Vec::with_capacity(self.rows / ROW_INDEX_STEP + 1);
            let mut level = 0;
            for _ in 0..self.rows.div_ceil(ROW_INDEX_STEP) {
                index.push(level);
                level = skip_rows(rep, level, ROW_INDEX_STEP);
            }

            index
        });

        let base = index[row / ROW_INDEX_STEP];
        skip_rows(rep, base, row % ROW_INDEX_STEP)
    }
}

/// A leaf of a nested column: its Arrow array, with the write mask as its
/// validity, and its levels.
#[derive(Debug)]
pub struct NestedLeaf {
    /// Leaf values array with the write mask applied as its validity.
    pub array: ArrayRef,
    /// `None` for a leaf without repetition levels and with definition
    /// levels of at most 1, which is written like a flat column: its array's
    /// validity is its definition levels.
    pub levels: Option<Arc<Levels>>,
    /// Why the leaf cannot be written: a null in a required field.
    pub error: Option<String>,
    /// The type of the leaf array as given.
    pub data_type: DataType,
}

/// The entries reaching a node, see the module documentation.
#[derive(Debug, Clone)]
struct Frontier {
    /// One per entry: the final definition level of entries that ended above
    /// the node, [`REACHED`] for the others. `None`: every entry reaches it.
    def: Option<Arc<Vec<u8>>>,
    /// `None` above the first list, where every repetition level is 0.
    rep: Option<Arc<Vec<u8>>>,
    entries: usize,
    /// The definition level of the entries reaching the node.
    level: u8,
    rep_level: u8,
    /// The node's slots of the entries: `start..end`, of which `mask` tells
    /// the reached ones (`None`: all).
    start: usize,
    end: usize,
    mask: Option<BooleanBuffer>,
    /// Whether entry `e` is at slot `start + e`, reached or not. Otherwise
    /// the reaching entries map in order to the reached slots.
    aligned: bool,
    layers: Vec<Layer>,
    rows: usize,
    error: Option<String>,
}

impl Frontier {
    fn top(rows: usize) -> Self {
        Self {
            def: None,
            rep: None,
            entries: rows,
            level: 0,
            rep_level: 0,
            start: 0,
            end: rows,
            mask: None,
            aligned: true,
            layers: vec![],
            rows,
            error: None,
        }
    }

    fn len(&self) -> usize {
        self.end - self.start
    }

    fn reached_slots(&self) -> SlotIter<'_> {
        match &self.mask {
            None => SlotIter::Range(self.start..self.end),
            Some(m) => SlotIter::Bits(
                BitIndexIterator::new(m.values(), m.offset(), m.len()),
                self.start,
            ),
        }
    }

    /// `validity` of the node's slots, sliced to `start..end`, if any is null.
    fn slice_validity(&self, validity: Option<&NullBuffer>) -> Option<BooleanBuffer> {
        validity
            .filter(|v| v.null_count() > 0)
            .map(|v| v.inner().slice(self.start, self.len()))
            .filter(|v| v.count_set_bits() < v.len())
    }

    /// Whether `validity` (sliced) is null at a reached slot.
    fn null_at_reached(&self, validity: &BooleanBuffer) -> bool {
        match &self.mask {
            None => validity.count_set_bits() < validity.len(),
            Some(m) => (m & validity).count_set_bits() < m.count_set_bits(),
        }
    }

    fn require(&mut self, validity: Option<&NullBuffer>, name: &str) {
        let v = self.slice_validity(validity);
        self.require_sliced(v.as_ref(), name);
    }

    /// [`Self::require`] given the validity sliced to `start..end`.
    fn require_sliced(&mut self, validity: Option<&BooleanBuffer>, name: &str) {
        if self.error.is_none()
            && let Some(v) = validity
            && self.null_at_reached(v)
        {
            self.error = Some(format!("Found null for required field '{name}'"));
        }
    }

    fn deeper(&self, by: u8) -> Result<u8> {
        self.level
            .checked_add(by)
            .filter(|l| *l <= MAX_LEVEL)
            .ok_or_else(|| ParquetError::NYI(format!("definition levels above {MAX_LEVEL}")))
    }

    /// Visits a nullable struct with `validity`.
    fn nullable_struct(&mut self, validity: Option<&NullBuffer>) -> Result<()> {
        let parent = self.level;
        self.level = self.deeper(1)?;
        let Some(v) = self.slice_validity(validity) else {
            return Ok(());
        };

        let entries = self.entries;

        if self.aligned {
            // Entry e is at slot start + e
            let ended = match &self.mask {
                None => !&v,
                Some(m) => m & &!&v,
            };

            let def = Arc::make_mut(
                self.def
                    .get_or_insert_with(|| Arc::new(vec![REACHED; entries])),
            );

            for i in ended.set_indices() {
                def[i] = parent;
            }
        } else {
            let valid = reached_validity(self.reached_slots(), &v, self.start);
            let def = Arc::make_mut(
                self.def
                    .get_or_insert_with(|| Arc::new(vec![REACHED; entries])),
            );

            let mut k = 0;
            for d in def.iter_mut() {
                let reached = *d == REACHED;
                if reached && valid[k] == 0 {
                    *d = parent;
                }
                k += usize::from(reached);
            }
        }

        self.mask = Some(match &self.mask {
            None => v,
            Some(m) => m & &v,
        });

        Ok(())
    }

    /// The frontier of the child of a list node of `self`'s slots.
    fn list<O: Offsets + ?Sized>(
        &self,
        offsets: &O,
        validity: Option<&NullBuffer>,
        nullable: bool,
        layer: Layer,
    ) -> Result<Self> {
        let null_def = self.level;
        let empty_def = if nullable {
            self.deeper(1)?
        } else {
            self.level
        };

        let level = self.deeper(1 + u8::from(nullable))?;
        let rep_level = self
            .rep_level
            .checked_add(1)
            .ok_or_else(|| ParquetError::NYI("repetition levels above 255".to_string()))?;
        let validity = self.slice_validity(validity);
        let (start, end) = (offsets.at(self.start), offsets.at(self.end));
        let child_len = end - start;

        // Every entry reaches the node at its own slot
        let dense = self.aligned && self.def.is_none();
        let mut out_len = 0;
        let mut elements = 0;

        if dense {
            for_each_slot(validity.as_ref(), self.start, self.end, |s, valid| {
                // Branch-free: null and empty lists are irregular
                let len = (offsets.at(s + 1) - offsets.at(s)) & usize::from(valid).wrapping_neg();
                out_len += len + usize::from(len == 0);
                elements += len;
            });
        } else {
            self.for_each(validity.as_ref(), offsets, |kind| match kind {
                Kind::Other => out_len += 1,
                Kind::List(len) => {
                    out_len += len.max(1);
                    elements += len;
                }
                Kind::NullList => out_len += 1,
            });
        }

        let all_elements = elements == out_len;
        let mut def = if all_elements {
            None
        } else {
            Some(vec![REACHED; out_len])
        };

        let mut rep = vec![rep_level; out_len];
        let rep_in = self.rep.as_deref().map(Vec::as_slice);
        let mut pos = 0;
        let mut e = 0;

        if dense {
            match &mut def {
                None => {
                    // No empty or null lists
                    for s in self.start..self.end {
                        rep[pos] = rep_in.map_or(0, |r| r[e]);
                        pos += offsets.at(s + 1) - offsets.at(s);
                        e += 1;
                    }
                }
                Some(def) => {
                    let ends_def = [REACHED, null_def, empty_def];

                    // A plain loop: `for_each_slot` would call this body
                    // as a closure that LLVM leaves out of line
                    for s in self.start..self.end {
                        let valid = validity.as_ref().is_none_or(|v| v.value(e));
                        let len =
                            (offsets.at(s + 1) - offsets.at(s)) & usize::from(valid).wrapping_neg();
                        let ends = usize::from(len == 0);
                        rep[pos] = rep_in.map_or(0, |r| r[e]);
                        def[pos] = ends_def[ends << usize::from(valid)];
                        pos += len + ends;
                        e += 1;
                    }
                }
            }
        } else {
            let def_in = self.def.as_deref().map(Vec::as_slice);

            self.for_each(validity.as_ref(), offsets, |kind| {
                rep[pos] = rep_in.map_or(0, |r| r[e]);

                match kind {
                    Kind::Other => {
                        if let Some(def) = &mut def {
                            def[pos] = def_in.map_or(REACHED, |d| d[e]);
                        }
                        pos += 1;
                    }
                    Kind::NullList => {
                        if let Some(def) = &mut def {
                            def[pos] = null_def;
                        }
                        pos += 1;
                    }
                    Kind::List(0) => {
                        if let Some(def) = &mut def {
                            def[pos] = empty_def;
                        }
                        pos += 1;
                    }
                    Kind::List(len) => pos += len,
                }

                e += 1;
            });
        }

        debug_assert_eq!(pos, out_len);

        // Child slots under lists that do not reach the child
        let mask = (elements < child_len).then(|| {
            let mut b = BooleanBufferBuilder::new(child_len);
            for s in self.start..self.end {
                let i = s - self.start;
                let reached = self.mask.as_ref().is_none_or(|m| m.value(i));
                let valid = validity.as_ref().is_none_or(|v| v.value(i));
                b.append_n(offsets.at(s + 1) - offsets.at(s), reached && valid);
            }

            b.finish()
        });

        let mut layers = self.layers.clone();
        layers.push(layer);

        Ok(Self {
            def: def.map(Arc::new),
            rep: Some(Arc::new(rep)),
            entries: out_len,
            level,
            rep_level,
            start,
            end,
            mask,
            aligned: all_elements && elements == child_len,
            layers,
            rows: self.rows,
            error: self.error.clone(),
        })
    }

    /// Calls `f` with the kind of each entry, in order, given the list
    /// `offsets` and the sliced list `validity`.
    #[inline]
    fn for_each<O: Offsets + ?Sized>(
        &self,
        validity: Option<&BooleanBuffer>,
        offsets: &O,
        mut f: impl FnMut(Kind),
    ) {
        let kind = |s: usize| {
            let len = offsets.at(s + 1) - offsets.at(s);
            match validity {
                Some(v) if !v.value(s - self.start) => Kind::NullList,
                _ => Kind::List(len),
            }
        };

        match self.def.as_deref() {
            None => {
                for s in self.reached_slots() {
                    f(kind(s));
                }
            }
            Some(def) if self.aligned => {
                for (e, &d) in def.iter().enumerate() {
                    f(if d == REACHED {
                        kind(self.start + e)
                    } else {
                        Kind::Other
                    });
                }
            }
            Some(def) => {
                let mut slots = self.reached_slots();
                for &d in def {
                    f(if d == REACHED {
                        // As many reached slots as reaching entries
                        slots.next().map_or(Kind::Other, kind)
                    } else {
                        Kind::Other
                    });
                }
            }
        }
    }

    /// The leaf of this frontier, for the leaf `array`.
    /// `data_type` is the type of the leaf array as given.
    /// The leaf of the node's slots, given `window`: the normalized slots
    /// `start..end` of its array.
    fn leaf(
        self,
        window: ArrayRef,
        data_type: DataType,
        nullable: bool,
        name: &str,
    ) -> Result<NestedLeaf> {
        let mut this = self;
        debug_assert_eq!(window.len(), this.len());
        let validity = window
            .nulls()
            .filter(|v| v.null_count() > 0)
            .map(|v| v.inner().clone());

        if !nullable {
            this.require_sliced(validity.as_ref(), name);
        }

        let max_def = if nullable {
            this.deeper(1)?
        } else {
            this.level
        };

        let leaf_array = window;
        let write_mask = match (&this.mask, &validity) {
            (None, _) => None,
            (Some(m), None) => Some(m.clone()),
            (Some(m), Some(v)) => Some(m & v),
        };

        let leaf_array = match write_mask {
            Some(mask) => with_validity(leaf_array, mask)?,
            None => leaf_array,
        };

        if this.rep.is_none() && max_def <= 1 {
            return Ok(NestedLeaf {
                array: leaf_array,
                levels: None,
                error: this.error,
                data_type,
            });
        }

        let level = this.level;
        let valid = validity.as_ref().filter(|_| nullable);
        let def = match this.def.take() {
            None => {
                // Every entry reaches the leaf, so the frontier is aligned
                let mut def = vec![level; this.entries];

                if let Some(v) = valid {
                    spread_bits(v, level, &mut def);
                } else if nullable {
                    def.fill(level + 1);
                }

                def
            }
            Some(def) => {
                let mut def = Arc::unwrap_or_clone(def);

                match valid {
                    None => {
                        let to = if nullable { level + 1 } else { level };

                        // A select rather than a store under a branch, which
                        // vectorizes
                        for d in &mut def {
                            *d = if *d == REACHED { to } else { *d };
                        }
                    }
                    Some(v) if this.aligned => fill_aligned(&mut def, v, level),
                    Some(v) => {
                        match this.reached_slots() {
                            // Each slot is reached, by the entries in order
                            SlotIter::Range(r) if r.start == this.start && r.len() == v.len() => {
                                fill_reached(&mut def, v, level);
                            }
                            slots => {
                                let bits = reached_validity(slots, v, this.start);
                                fill_reached_bytes(&mut def, &bits, level);
                            }
                        }
                    }
                }

                def
            }
        };

        debug_assert!(def.iter().all(|&d| d <= max_def));

        Ok(NestedLeaf {
            data_type,
            array: leaf_array,
            levels: Some(Arc::new(Levels {
                def,
                rep: this.rep,
                max_def,
                max_rep: this.rep_level,
                rows: this.rows,
                layers: this.layers,
                base: this.start,
                row_index: OnceLock::new(),
            })),
            error: this.error,
        })
    }
}

/// Calls `f(slot, valid)` for the slots `start..end`, given their
/// `validity` sliced at `start`.
#[inline(always)]
fn for_each_slot(
    validity: Option<&BooleanBuffer>,
    start: usize,
    end: usize,
    mut f: impl FnMut(usize, bool),
) {
    let Some(v) = validity else {
        for s in start..end {
            f(s, true);
        }
        return;
    };

    let chunks = BitChunks::new(v.values(), v.offset(), v.len());
    let mut s = start;
    for word in &chunks {
        for j in 0..64 {
            f(s + j, (word >> j) & 1 == 1);
        }
        s += 64;
    }

    let rem = chunks.remainder_bits();

    for j in 0..chunks.remainder_len() {
        f(s + j, (rem >> j) & 1 == 1);
    }
}

/// The bytes of `levels` that are [`REACHED`] (0xFF) as 0xFF, the others as 0.
#[inline(always)]
fn reached_bytes(levels: u64) -> u64 {
    const LOW: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    // The high bit of each byte of `!levels` that is zero, exactly
    let x = !levels;
    let high = !(((x & LOW) + LOW) | x | LOW);
    (high >> 7) * 0xFF
}

/// Sets each [`REACHED`] level `def[i]` to `level` plus bit `i` of `bits`,
/// eight levels at a time.
fn fill_aligned(def: &mut [u8], bits: &BooleanBuffer, level: u8) {
    debug_assert_eq!(def.len(), bits.len());
    let base = u64::from(level) * 0x0101_0101_0101_0101;
    let chunks = BitChunks::new(bits.values(), bits.offset(), bits.len());
    let (words, tail) = def.as_chunks_mut::<64>();

    for (dst, word) in words.iter_mut().zip(chunks.iter()) {
        for (k, d) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let levels = u64::from_le_bytes(*d);
            let reached = reached_bytes(levels);
            let to = SPREAD[(word >> (8 * k)) as u8 as usize] + base;
            *d = ((levels & !reached) | (to & reached)).to_le_bytes();
        }
    }

    let rem = chunks.remainder_bits();

    for (i, d) in tail.iter_mut().enumerate() {
        let to = level + ((rem >> i) & 1) as u8;
        *d = if *d == REACHED { to } else { *d };
    }
}

/// Sets each [`REACHED`] level of `def` to `level` plus the next bit of
/// `bits`, which has a bit per reaching entry, in order.
fn fill_reached(def: &mut [u8], bits: &BooleanBuffer, level: u8) {
    let (bytes, offset) = (bits.values(), bits.offset());
    // The 8 bits from bit `k`, past the end as zeros
    let next8 = |k: usize| {
        let p = offset + k;
        let at = |i: usize| bytes.get(i).copied().unwrap_or(0);
        let pair = u16::from_le_bytes([at(p / 8), at(p / 8 + 1)]);
        u64::from((pair >> (p % 8)) as u8)
    };

    let base = u64::from(level) * 0x0101_0101_0101_0101;
    let (chunks, tail) = def.as_chunks_mut::<8>();
    let mut k = 0;

    // Most runs of 8 entries all reach the leaf, or none does
    for d in chunks {
        let reached = reached_bytes(u64::from_le_bytes(*d));

        if reached == 0 {
            continue;
        }

        let v = next8(k);

        if reached == u64::MAX {
            *d = (SPREAD[v as usize] + base).to_le_bytes();
            k += 8;
        } else {
            let mut r = 0;
            for x in d.iter_mut() {
                let hit = *x == REACHED;
                let to = level + ((v >> r) & 1) as u8;
                *x = if hit { to } else { *x };
                r += u32::from(hit);
            }
            k += r as usize;
        }
    }

    for x in tail {
        if *x == REACHED {
            *x = level + (next8(k) & 1) as u8;
            k += 1;
        }
    }

    debug_assert!(k <= bits.len());
}

/// Sets each [`REACHED`] level of `def` to `level` plus the next of `bits`,
/// a byte of 0 or 1 per reaching entry, in order, with a trailing 0.
fn fill_reached_bytes(def: &mut [u8], bits: &[u8], level: u8) {
    // `bits` has a trailing 0, so that `k` stays in bounds
    let mut k = 0;
    let fill = |d: &mut u8, k: &mut usize| {
        let reached = *d == REACHED;
        let to = level + bits[*k];
        *d = if reached { to } else { *d };
        *k += usize::from(reached);
    };

    let base = u64::from(level) * 0x0101_0101_0101_0101;
    let (chunks, tail) = def.as_chunks_mut::<8>();

    // Most runs of 8 entries all reach the leaf, or none does
    for d in chunks {
        match reached_bytes(u64::from_le_bytes(*d)) {
            0 => {}
            u64::MAX => {
                // The 8 entries reach, so `bits` has 8 bytes from `k`
                let b = bits[k..k + 8].first_chunk().expect("8 bytes");
                *d = (u64::from_le_bytes(*b) + base).to_le_bytes();
                k += 8;
            }
            _ => d.iter_mut().for_each(|d| fill(d, &mut k)),
        }
    }

    tail.iter_mut().for_each(|d| fill(d, &mut k));
}

/// What the entry of a list node is.
#[derive(Debug, Clone, Copy)]
enum Kind {
    /// An entry that ended above the list.
    Other,
    /// A valid list of this many elements.
    List(usize),
    /// A null list spanning this many child slots.
    NullList,
}

/// The offsets of a list node's slots in its child.
trait Offsets {
    fn at(&self, i: usize) -> usize;
}

impl Offsets for [i32] {
    #[inline]
    fn at(&self, i: usize) -> usize {
        self[i] as usize
    }
}

impl Offsets for [i64] {
    #[inline]
    fn at(&self, i: usize) -> usize {
        self[i] as usize
    }
}

struct FixedOffsets(usize);

impl Offsets for FixedOffsets {
    #[inline]
    fn at(&self, i: usize) -> usize {
        i * self.0
    }
}

/// The reached slots of a frontier, in order.
enum SlotIter<'a> {
    Range(std::ops::Range<usize>),
    Bits(BitIndexIterator<'a>, usize),
}

impl Iterator for SlotIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        match self {
            Self::Range(r) => r.next(),
            Self::Bits(b, start) => b.next().map(|i| i + *start),
        }
    }
}

/// The validity (0 or 1) of each slot of `slots`, from `validity` sliced at
/// `start`, with a trailing 0.
fn reached_validity(slots: SlotIter<'_>, validity: &BooleanBuffer, start: usize) -> Vec<u8> {
    match slots {
        SlotIter::Range(r) if r.start == start && r.end == start + validity.len() => {
            let mut out = vec![0; validity.len() + 1];
            spread_bits(validity, 0, &mut out[..validity.len()]);
            out
        }
        slots => {
            let mut out: Vec<u8> = slots.map(|s| u8::from(validity.value(s - start))).collect();
            out.push(0);
            out
        }
    }
}

/// Sets `out[i]` to `base + bits[i]`.
fn spread_bits(bits: &BooleanBuffer, base: u8, out: &mut [u8]) {
    debug_assert_eq!(bits.len(), out.len());
    let base = u64::from(base) * 0x0101_0101_0101_0101;
    let chunks = BitChunks::new(bits.values(), bits.offset(), bits.len());
    let (words, tail) = out.as_chunks_mut::<64>();

    for (dst, word) in words.iter_mut().zip(chunks.iter()) {
        for (k, d) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let byte = (word >> (8 * k)) as u8;
            *d = (SPREAD[byte as usize] + base).to_le_bytes();
        }
    }

    let rem = chunks.remainder_bits();

    for (i, d) in tail.iter_mut().enumerate() {
        *d = (base as u8) + ((rem >> i) & 1) as u8;
    }
}

/// Each bit of the index as a byte of 0 or 1.
static SPREAD: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut i = 0;
    while i < 256 {
        let mut v = 0u64;
        let mut b = 0;
        while b < 8 {
            v |= (((i >> b) & 1) as u64) << (8 * b);
            b += 1;
        }

        t[i] = v;
        i += 1;
    }

    t
};

/// `array` with validity `mask`, which only nulls valid slots of `array`.
fn with_validity(array: ArrayRef, mask: BooleanBuffer) -> Result<ArrayRef> {
    if mask.len() != array.len() {
        return Err(ParquetError::General(
            "leaf validity of another length than the leaf".to_string(),
        ));
    }

    debug_assert!(!array.data_type().is_nested());
    let builder = array
        .into_data()
        .into_builder()
        .nulls(Some(NullBuffer::new(mask)));

    // SAFETY: the data was that of a valid array of the type, and a validity of its
    // length is valid for every non-nested type, which leaves are (dictionary keys at
    // null slots need not be in bounds). Validating again would check every value,
    // such as the UTF-8 of every string view, for each batch.
    let data = unsafe { builder.build_unchecked() };

    Ok(make_array(data))
}

/// The values of the valid lists of `view` in order, which the levels take
/// as contiguous, and their offsets. Null lists have none.
///
/// The slots of a list view may come in any order and overlap, so they are
/// copied; list arrays are not.
fn gather_views<O: OffsetSizeTrait>(
    view: &GenericListViewArray<O>,
) -> Result<(OffsetBuffer<O>, ArrayRef)> {
    let values = view.values();
    let (offsets, sizes) = (view.value_offsets(), view.value_sizes());
    let invalid = || ParquetError::General("list view outside of its values".to_string());
    let mut lengths = Vec::with_capacity(view.len());
    let mut total = 0usize;
    let (mut lo, mut hi) = (usize::MAX, 0);

    for i in 0..view.len() {
        let len = match view.is_valid(i) {
            true => sizes[i].as_usize(),
            false => 0,
        };

        let start = offsets[i].as_usize();

        if len > 0 {
            let end = start
                .checked_add(len)
                .filter(|&end| end <= values.len())
                .ok_or_else(invalid)?;
            lo = lo.min(start);
            hi = hi.max(end);
        }

        total = total.checked_add(len).ok_or_else(invalid)?;
        lengths.push(len);
    }

    if O::from_usize(total).is_none() {
        return Err(ParquetError::General(
            "list view values overflow the offsets of a list".to_string(),
        ));
    }

    let lo = lo.min(hi);
    check_node(values.as_ref())?;
    let child = values.slice(lo, hi - lo);
    let child = gatherable(&child)?.unwrap_or(child);
    let data = child.to_data();
    let mut gathered = MutableArrayData::new(vec![&data], false, total);
    for i in (0..view.len()).filter(|&i| lengths[i] > 0) {
        let start = offsets[i].as_usize() - lo;
        gathered
            .try_extend(0, start, start + lengths[i])
            .map_err(|e| ParquetError::General(e.to_string()))?;
    }

    Ok((
        OffsetBuffer::from_lengths(lengths),
        make_array(gathered.freeze()),
    ))
}

/// The offsets of the slots of `frontier` and of the slot after them.
fn slots<'a, O>(offsets: &'a [O], frontier: &Frontier) -> Result<&'a [O]> {
    offsets
        .get(frontier.start..=frontier.end)
        .ok_or_else(|| ParquetError::General("list offsets shorter than the list".to_string()))
}

/// Returns an error unless `array` can be sliced: its validity has its
/// length, and the children of a struct or fixed-size list, which a slice
/// slices, hold its slots and can be sliced.
fn check_node(array: &dyn Array) -> Result<()> {
    check_nulls(array)?;

    match array.data_type() {
        DataType::Struct(_) => {
            let s = array.as_struct();
            if s.columns().iter().any(|c| c.len() != s.len()) {
                return Err(invalid_layout(s));
            }
            s.columns().iter().try_for_each(|c| check_node(c.as_ref()))
        }
        DataType::FixedSizeList(_, size) => {
            let list = array.as_fixed_size_list();
            let fits = list
                .len()
                .checked_mul(*size as usize)
                .is_some_and(|n| n <= list.values().len());

            if !fits {
                return Err(invalid_layout(list));
            }

            check_node(list.values().as_ref())
        }
        _ => Ok(()),
    }
}

fn invalid_layout(array: &dyn Array) -> ParquetError {
    ParquetError::General(format!("invalid layout of a {} array", array.data_type()))
}

/// Returns an error unless `offsets` start at 0 or above, do not decrease,
/// and end within a child of `child_len` slots.
fn check_offsets<O: OffsetSizeTrait>(offsets: &[O], child_len: usize) -> Result<()> {
    let first = offsets.first().is_some_and(|f| *f >= O::usize_as(0));
    let last = offsets
        .last()
        .and_then(|l| l.to_usize())
        .is_some_and(|l| l <= child_len);

    let ordered = offsets
        .iter()
        .zip(offsets.iter().skip(1))
        .fold(true, |ok, (a, b)| ok & (a <= b));

    match first && last && ordered {
        true => Ok(()),
        false => Err(ParquetError::General(
            "list offsets out of order or outside of the list values".to_string(),
        )),
    }
}

/// `array`, the slots of the child of a list view that its views refer to,
/// changed if needed so that `MutableArrayData` copies parts of it in time
/// linear in the slots copied: run-end encoded arrays at any depth become
/// dictionary arrays, as copying a part of a run-end encoded array searches
/// its run ends from the first. `None` if no change is needed.
///
/// Returns an error for a layout the copy would trust and that is not
/// checked later: offsets out of order or outside their values, children
/// shorter than their parent, validity of another length than its array.
fn gatherable(array: &ArrayRef) -> Result<Option<ArrayRef>> {
    check_node(array.as_ref())?;
    let field_of = |f: &FieldRef, child: &ArrayRef| {
        Arc::new(f.as_ref().clone().with_data_type(child.data_type().clone()))
    };

    let err = |e: arrow_schema::ArrowError| ParquetError::General(e.to_string());

    Ok(match array.data_type() {
        DataType::RunEndEncoded(..) => Some(downcast_run_array!(
            array => runs_as_dictionary(array)?,
            _ => unreachable!("a run array"),
        )),
        DataType::Struct(fields) => {
            let s = array.as_struct();
            let mut changed = false;
            let columns = s
                .columns()
                .iter()
                .map(|c| {
                    let g = gatherable(c)?;
                    changed |= g.is_some();
                    Ok(g.unwrap_or_else(|| Arc::clone(c)))
                })
                .collect::<Result<Vec<_>>>()?;

            match changed {
                false => None,
                true => {
                    let fields = fields.iter().zip(&columns).map(|(f, c)| field_of(f, c));
                    let s = StructArray::try_new(fields.collect(), columns, s.nulls().cloned());
                    Some(Arc::new(s.map_err(err)?))
                }
            }
        }
        DataType::List(f) => gatherable_list(array.as_list::<i32>(), f)?,
        DataType::LargeList(f) => gatherable_list(array.as_list::<i64>(), f)?,
        DataType::ListView(f) => gatherable_view(array.as_list_view::<i32>(), f)?,
        DataType::LargeListView(f) => gatherable_view(array.as_list_view::<i64>(), f)?,
        DataType::Map(f, ordered) => {
            let map = array.as_map();
            let offsets = map.value_offsets();
            check_offsets(offsets, map.entries().len())?;
            let first = offsets[0] as usize;
            check_node(map.entries())?;
            let entries = map
                .entries()
                .slice(first, offsets[map.len()] as usize - first);

            let entries: ArrayRef = Arc::new(entries);

            match gatherable(&entries)? {
                None => None,
                Some(entries) => {
                    let offsets = offsets.iter().map(|o| o - offsets[0]).collect();
                    let map = MapArray::try_new(
                        field_of(f, &entries),
                        OffsetBuffer::new(offsets),
                        entries.as_struct().clone(),
                        map.nulls().cloned(),
                        *ordered,
                    );

                    Some(Arc::new(map.map_err(err)?))
                }
            }
        }
        DataType::FixedSizeList(f, size) => {
            let list = array.as_fixed_size_list();
            let len = list.len() * *size as usize;
            check_node(list.values().as_ref())?;

            match gatherable(&list.values().slice(0, len))? {
                None => None,
                Some(child) => {
                    let nulls = list.nulls().cloned();
                    let list =
                        FixedSizeListArray::try_new(field_of(f, &child), *size, child, nulls);
                    Some(Arc::new(list.map_err(err)?))
                }
            }
        }
        DataType::Utf8 => check_byte_offsets(array.as_string::<i32>())?,
        DataType::LargeUtf8 => check_byte_offsets(array.as_string::<i64>())?,
        DataType::Binary => check_byte_offsets(array.as_binary::<i32>())?,
        DataType::LargeBinary => check_byte_offsets(array.as_binary::<i64>())?,
        _ => None,
    })
}

/// [`gatherable`] for a list array of `field`.
fn gatherable_list<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    field: &FieldRef,
) -> Result<Option<ArrayRef>> {
    let offsets = list.value_offsets();
    check_offsets(offsets, list.values().len())?;
    let first = offsets[0].as_usize();
    check_node(list.values().as_ref())?;
    let child = list
        .values()
        .slice(first, offsets[list.len()].as_usize() - first);

    let Some(child) = gatherable(&child)? else {
        return Ok(None);
    };

    let offsets = OffsetBuffer::new(offsets.iter().map(|&o| o - offsets[0]).collect());
    let field = Arc::new(
        field
            .as_ref()
            .clone()
            .with_data_type(child.data_type().clone()),
    );

    let list = GenericListArray::<O>::try_new(field, offsets, child, list.nulls().cloned())
        .map_err(|e| ParquetError::General(e.to_string()))?;

    Ok(Some(Arc::new(list)))
}

/// [`gatherable`] for a list view array of `field`, all of whose views,
/// null or not, `MutableArrayData` copies.
fn gatherable_view<O: OffsetSizeTrait>(
    view: &GenericListViewArray<O>,
    field: &FieldRef,
) -> Result<Option<ArrayRef>> {
    let (offsets, sizes) = (view.value_offsets(), view.value_sizes());
    let (mut lo, mut hi) = (usize::MAX, 0);

    for (&offset, &size) in offsets.iter().zip(sizes) {
        let (start, len) = (offset.as_usize(), size.as_usize());

        if len > 0 {
            let end = start
                .checked_add(len)
                .filter(|&end| end <= view.values().len())
                .ok_or_else(|| invalid_layout(view))?;
            lo = lo.min(start);
            hi = hi.max(end);
        }
    }

    let lo = lo.min(hi);
    check_node(view.values().as_ref())?;
    let Some(child) = gatherable(&view.values().slice(lo, hi - lo))? else {
        return Ok(None);
    };

    let offsets = offsets
        .iter()
        .zip(sizes)
        .map(|(&o, &s)| match s.as_usize() {
            0 => O::usize_as(0),
            _ => O::usize_as(o.as_usize() - lo),
        })
        .collect();

    let field = Arc::new(
        field
            .as_ref()
            .clone()
            .with_data_type(child.data_type().clone()),
    );

    let nulls = view.nulls().cloned();
    let sizes = view.sizes().clone();
    let view = GenericListViewArray::<O>::try_new(field, offsets, sizes, child, nulls)
        .map_err(|e| ParquetError::General(e.to_string()))?;

    Ok(Some(Arc::new(view)))
}

/// Returns an error unless the offsets of `array` are in order and within
/// its values, as copying its values trusts.
fn check_byte_offsets<T: ByteArrayType>(array: &GenericByteArray<T>) -> Result<Option<ArrayRef>> {
    check_offsets(array.value_offsets(), array.values().len())?;
    Ok(None)
}

fn incompatible(field: &Field, array: &dyn Array) -> ParquetError {
    ParquetError::InvalidInput(format!(
        "Incompatible type. Field '{}' has type {}, array has type {}",
        field.name(),
        field.data_type(),
        array.data_type()
    ))
}

/// Computes the leaves of `array`, a column of the nested `field`, in
/// schema order.
pub fn compute(field: &Field, array: &ArrayRef) -> Result<Vec<NestedLeaf>> {
    let mut out = vec![];
    visit(field, array, Frontier::top(array.len()), &mut out)?;
    Ok(out)
}

fn visit(
    field: &Field,
    array: &ArrayRef,
    mut frontier: Frontier,
    out: &mut Vec<NestedLeaf>,
) -> Result<()> {
    let nullable = field.is_nullable();
    check_node(array.as_ref())?;
    let validity = array.nulls();

    match field.data_type() {
        DataType::Struct(fields) => {
            let s = array
                .as_struct_opt()
                .filter(|s| s.num_columns() == fields.len())
                .ok_or_else(|| incompatible(field, array.as_ref()))?;

            if nullable {
                frontier.nullable_struct(validity)?;
            } else {
                frontier.require(validity, field.name());
            }

            for (f, child) in fields.iter().zip(s.columns()) {
                visit(f, child, frontier.clone(), out)?;
            }

            Ok(())
        }
        DataType::List(child) => {
            let list = array
                .as_list_opt::<i32>()
                .ok_or_else(|| incompatible(field, array.as_ref()))?;
            let offsets = list.offsets();
            check_offsets(slots(offsets, &frontier)?, list.values().len())?;
            let layer = Layer::List(offsets.clone());

            list_node(
                field,
                child,
                list.values(),
                &offsets[..],
                validity,
                &mut frontier,
                out,
                layer,
            )
        }
        DataType::LargeList(child) => {
            let list = array
                .as_list_opt::<i64>()
                .ok_or_else(|| incompatible(field, array.as_ref()))?;
            let offsets = list.offsets();
            check_offsets(slots(offsets, &frontier)?, list.values().len())?;
            let layer = Layer::LargeList(offsets.clone());

            list_node(
                field,
                child,
                list.values(),
                &offsets[..],
                validity,
                &mut frontier,
                out,
                layer,
            )
        }
        DataType::ListView(child) => {
            let view = array
                .as_list_view_opt::<i32>()
                .ok_or_else(|| incompatible(field, array.as_ref()))?;
            let (offsets, values) = gather_views(view)?;
            let layer = Layer::List(offsets.clone());

            list_node(
                field,
                child,
                &values,
                &offsets[..],
                validity,
                &mut frontier,
                out,
                layer,
            )
        }
        DataType::LargeListView(child) => {
            let view = array
                .as_list_view_opt::<i64>()
                .ok_or_else(|| incompatible(field, array.as_ref()))?;
            let (offsets, values) = gather_views(view)?;
            let layer = Layer::LargeList(offsets.clone());

            list_node(
                field,
                child,
                &values,
                &offsets[..],
                validity,
                &mut frontier,
                out,
                layer,
            )
        }
        DataType::Map(entries, _) => {
            let map = array
                .as_map_opt()
                .ok_or_else(|| incompatible(field, array.as_ref()))?;
            let offsets = map.offsets();
            check_offsets(slots(offsets, &frontier)?, map.entries().len())?;
            let values: ArrayRef = Arc::new(map.entries().clone());
            let layer = Layer::List(offsets.clone());

            list_node(
                field,
                entries,
                &values,
                &offsets[..],
                validity,
                &mut frontier,
                out,
                layer,
            )
        }
        DataType::FixedSizeList(child, size) => {
            let list = array
                .as_fixed_size_list_opt()
                .filter(|l| l.value_length() == *size)
                .ok_or_else(|| incompatible(field, array.as_ref()))?;
            let size = *size as usize;
            let layer = Layer::Fixed(size);
            let offsets = FixedOffsets(size);

            list_node(
                field,
                child,
                list.values(),
                &offsets,
                validity,
                &mut frontier,
                out,
                layer,
            )
        }
        d if d.is_nested() => Err(ParquetError::NYI(format!(
            "par1 cannot write {d} columns yet"
        ))),
        d => {
            crate::dict_input::check_flat(d)?;

            // Only the slots the entries reach: slices of a list keep its whole child
            let window = array.slice(frontier.start, frontier.len());
            let normalized = crate::dict_input::normalize(&window)?;
            let data_type = array.data_type().clone();
            let nullable = nullable || crate::dict_input::encoded_values_nullable(d);
            out.push(frontier.leaf(normalized, data_type, nullable, field.name())?);
            Ok(())
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "the parts of a list node")]
fn list_node<O: Offsets + ?Sized>(
    field: &Field,
    child: &Field,
    values: &ArrayRef,
    offsets: &O,
    validity: Option<&NullBuffer>,
    frontier: &mut Frontier,
    out: &mut Vec<NestedLeaf>,
    layer: Layer,
) -> Result<()> {
    let nullable = field.is_nullable();

    if !nullable {
        frontier.require(validity, field.name());
    }

    let validity = validity.filter(|_| nullable);
    let child_frontier = frontier.list(offsets, validity, nullable, layer)?;
    visit(child, values, child_frontier, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "writer")]
    #[test]
    fn compaction_keeps_present_slots_across_null_and_empty_lists() {
        use arrow_array::types::Int32Type;
        let array: ArrayRef =
            Arc::new(
                arrow_array::ListArray::from_iter_primitive::<Int32Type, _, _>([
                    Some(vec![Some(7), None]),
                    None,
                    Some(vec![]),
                    Some(vec![Some(9)]),
                ]),
            );
        let field = Field::new("items", array.data_type().clone(), true);
        let leaves = compute(&field, &array).unwrap();
        let leaf = &leaves[0];
        let (levels, source) = leaf
            .levels
            .as_ref()
            .unwrap()
            .to_compact_ir(leaf.array.len(), leaf.array.nulls())
            .unwrap();
        assert_eq!(levels.rows(), 4);
        assert_eq!(source, [0, 2]);
    }

    #[test]
    fn fills_match_a_scan() {
        // A small xorshift, as this crate has no `rand`
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for len in (0..=70).chain([127, 128, 129, 1000]) {
            for (offset, ended) in [(0, 4), (3, 4), (64, 4), (0, 32), (5, 32)] {
                let bits: Vec<bool> = (0..offset + len).map(|_| next() & 1 == 1).collect();
                let bits = BooleanBuffer::from(bits).slice(offset, len);
                let def: Vec<u8> = (0..len)
                    .map(|_| match next() % ended {
                        0 => [0, 1, 0x7F, 0x80, MAX_LEVEL][(next() % 5) as usize],
                        _ => REACHED,
                    })
                    .collect();
                let expected: Vec<u8> = (def.iter().enumerate())
                    .map(|(i, &d)| {
                        if d == REACHED {
                            5 + u8::from(bits.value(i))
                        } else {
                            d
                        }
                    })
                    .collect();
                let mut got = def.clone();
                fill_aligned(&mut got, &bits, 5);
                assert_eq!(got, expected, "{len} levels from bit {offset}");

                // The bits of the reaching entries only, in order
                let reaching = def.iter().map(|&d| usize::from(d == REACHED)).sum();
                let dense: Vec<u8> = (0..reaching).map(|_| (next() & 1) as u8).collect();
                let mut k = 0;
                let expected: Vec<u8> = (def.iter())
                    .map(|&d| match d {
                        REACHED => {
                            k += 1;
                            5 + dense[k - 1]
                        }
                        d => d,
                    })
                    .collect();
                let mut got = def.clone();
                let mut bytes = dense.clone();
                bytes.push(0);
                fill_reached_bytes(&mut got, &bytes, 5);
                assert_eq!(got, expected, "{len} levels, compacted bytes");

                let dense = BooleanBuffer::from_iter(dense.iter().map(|&b| b == 1));
                let mut got = def.clone();
                fill_reached(&mut got, &dense, 5);
                assert_eq!(got, expected, "{len} levels, compacted");
            }
        }
    }
}
