//! Plan nested writes top-down, retaining physical leaf windows.

#[cfg(test)]
mod differential;
#[cfg(test)]
mod tests;

use super::{IrLeaf, encoded_nullable, invalid, normalize, null_in_required};
use par1_format::errors::Result;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{IrData as C, Offsets, Scalar, Values};
use par1_ir::levels::{Layer, Levels, MAX_LEVEL};
use par1_ir::schema::{IrField, IrType as D};
use par1_ir::{IrColumn, IrNulls, Mask, Offset};
use par1_kernel::bitpack::low_bits;
use std::sync::Arc;

/// Entries at this node, in wire order. `REACHED` entries consume one set
/// bit (or one physical slot if there is no mask); other entries ended at
/// an ancestor. The repetition stream and physical row mapping are shared
/// by all leaves that pass through the same lists.
const REACHED: u8 = u8::MAX;

#[derive(Clone)]
struct Frontier {
    def: Option<Arc<Vec<u8>>>,
    rep: Option<Arc<Vec<u8>>>,
    reach: Option<Arc<IrNulls>>,
    /// Each entry, including one stopped above, is at its own physical slot.
    aligned: bool,
    level: u8,
    rep_level: u8,
    rows: usize,
    start: usize,
    end: usize,
    /// Each layer maps coordinates relative to its input and output window.
    layers: Vec<Layer>,
}

impl Frontier {
    fn root(rows: usize) -> Self {
        Self {
            def: None,
            rep: None,
            reach: None,
            aligned: true,
            level: 0,
            rep_level: 0,
            rows,
            start: 0,
            end: rows,
            layers: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.end - self.start
    }

    /// Entries in the level streams: one per row until a list repeats them.
    fn entries(&self) -> usize {
        self.rep.as_ref().map_or(self.rows, |rep| rep.len())
    }

    fn deeper(&self, by: u8) -> Result<u8> {
        self.level
            .checked_add(by)
            .filter(|&v| v <= MAX_LEVEL)
            .ok_or_else(|| invalid("supported nesting depth"))
    }

    fn reach(&self) -> Option<Mask<'_>> {
        self.reach.as_deref().map(IrNulls::mask)
    }

    fn validity<'a>(&self, column: &'a IrColumn) -> Result<Option<Mask<'a>>> {
        if self.end > column.len() {
            return Err(invalid("child window covering all reached slots"));
        }
        Ok(column
            .nulls()
            .map(|n| n.mask().window(self.start, self.len()))
            .transpose()?
            .filter(|m| m.null_count() != 0))
    }

    fn apply_struct(&mut self, column: &IrColumn, field: &IrField, nullable: bool) -> Result<()> {
        let validity = self.validity(column)?;
        if let Some(validity) = validity {
            if nullable {
                let (combined, lost) = intersect(self.reach(), validity)?;
                if lost != 0 {
                    self.fill_reached([self.level, REACHED], validity);
                    self.reach = combined.map(|n| Arc::new(n.into_shared()));
                }
            } else if bitmap_loss(self.reach(), validity) != 0 {
                return Err(null_in_required(field));
            }
        }
        self.level = self.deeper(u8::from(nullable))?;
        let offset = column.offset();
        self.start = self
            .start
            .checked_add(offset)
            .ok_or_else(|| invalid("struct child start"))?;
        self.end = self
            .end
            .checked_add(offset)
            .ok_or_else(|| invalid("struct child end"))?;
        Ok(())
    }

    /// Updates reached entries only. The `slot` coordinate is relative to
    /// the physical window, not the number of entries in the level stream.
    fn fill_reached(&mut self, levels: [u8; 2], valid: Mask<'_>) {
        let reach = self.reach.as_deref().map(IrNulls::mask);
        let Some(def) = &mut self.def else {
            debug_assert!(self.aligned && reach.is_none());
            self.def = Some(Arc::new(spread_bits(valid, levels)));
            return;
        };
        let def = Arc::make_mut(def);
        if self.aligned {
            fill_aligned(def, valid, levels);
        } else if let Some(reach) = reach {
            let mut slots = (0..valid.len()).filter(|&slot| reach.is_valid(slot));
            for d in def.iter_mut().filter(|d| **d == REACHED) {
                let slot = slots.next().expect("each reached entry has a slot");
                *d = levels[usize::from(valid.is_valid(slot))];
            }
            #[cfg(debug_assertions)]
            assert_eq!(slots.next(), None);
        } else {
            fill_dense_reached(def, valid, levels);
        }
    }

    fn list<O: Offset + Scalar>(
        &self,
        column: &IrColumn,
        field: &IrField,
        child: &IrColumn,
        offsets: &Values<O>,
        wrap: impl FnOnce(Values<O>) -> Offsets,
    ) -> Result<Self> {
        let start = column.offset() + self.start;
        let end = column.offset() + self.end;
        let offsets_window = offsets
            .as_slice()?
            .get(start..=end)
            .ok_or_else(|| invalid("list offset window"))?;
        let first = offsets_window[0];
        let last = offsets_window[self.len()];
        if first < O::ZERO
            || O::from_usize(last.as_usize()) != Some(last)
            || last.as_usize() > child.len()
            || !offsets_window
                .windows(2)
                .fold(true, |ok, w| ok & (w[0] <= w[1]))
        {
            return Err(invalid(
                "nonnegative monotone list offsets within child storage",
            ));
        }
        let layer = if first == O::ZERO {
            match offsets {
                Values::Shared(buffer) => {
                    Values::Shared(buffer.try_slice(start * O::BYTES..(end + 1) * O::BYTES)?)
                }
                Values::Owned(_) => Values::Owned(offsets_window.to_vec()),
            }
        } else {
            // Only rebase the mapped span; including earlier offsets here
            // makes repeatedly writing slices scan an ever-growing prefix.
            let first = first.as_usize();
            Values::Owned(
                offsets_window
                    .iter()
                    .map(|o| O::usize_as(o.as_usize() - first))
                    .collect(),
            )
        };
        self.expand(
            column,
            field,
            |i| offsets_window[i].as_usize(),
            Layer::List(Arc::new(wrap(layer))),
        )
    }

    fn fixed_list(
        &self,
        column: &IrColumn,
        field: &IrField,
        child: &IrColumn,
        size: usize,
    ) -> Result<Self> {
        let start = column.offset() + self.start;
        let end = column.offset() + self.end;
        if end.checked_mul(size).is_none_or(|end| end > child.len()) {
            return Err(invalid("fixed-size list child within its storage"));
        }
        self.expand(column, field, |i| (start + i) * size, Layer::Fixed(size))
    }

    /// Two streaming passes over parent entries: size the streams, then
    /// fill them with one boundary store per list, not per child value.
    fn expand(
        &self,
        column: &IrColumn,
        field: &IrField,
        at: impl Fn(usize) -> usize,
        layer: Layer,
    ) -> Result<Self> {
        let nullable = field.is_nullable();
        let level = self.deeper(1 + u8::from(nullable))?;
        let rep_level = self.rep_level + 1; // bounded by level
        let valid = self.validity(column)?;
        let reach = self.reach();
        if !nullable
            && let Some(valid) = valid
            && bitmap_loss(reach, valid) != 0
        {
            return Err(null_in_required(field));
        }
        let (start, end) = (at(0), at(self.len()));
        let mut out_len = 0usize;
        let mut reached = 0usize;
        let mut count = |size: usize| {
            out_len = out_len.saturating_add(size.max(1));
            reached += size;
        };
        if self.def.is_none() {
            let mut first = start;
            if let Some(valid) = valid {
                for slot in 0..self.len() {
                    let last = at(slot + 1);
                    count((last - first) & usize::from(valid.is_valid(slot)).wrapping_neg());
                    first = last;
                }
            } else {
                for slot in 0..self.len() {
                    let last = at(slot + 1);
                    count(last - first);
                    first = last;
                }
            }
        } else {
            self.for_entries(|_, slot| {
                count(
                    slot.filter(|&i| valid.is_none_or(|m| m.is_valid(i)))
                        .map_or(0, |i| at(i + 1) - at(i)),
                );
            });
        }
        let mut rep = Vec::new();
        rep.try_reserve_exact(out_len)
            .map_err(|_| invalid("repetition level allocation"))?;
        rep.resize(out_len, rep_level);
        let mut def = if reached == out_len {
            None
        } else {
            let mut def = Vec::new();
            def.try_reserve_exact(out_len)
                .map_err(|_| invalid("definition level allocation"))?;
            def.resize(out_len, REACHED);
            Some(def)
        };
        let rep_in = self.rep.as_deref();
        let mut pos = 0;
        let empty_def = self.level + u8::from(nullable);
        match (self.def.as_deref(), def.as_deref_mut()) {
            (None, None) => {
                let mut first = start;
                for i in 0..self.len() {
                    let last = at(i + 1);
                    rep[pos] = rep_in.map_or(0, |r| r[i]);
                    pos += last - first;
                    first = last;
                }
            }
            (None, Some(def)) => {
                let ends_def = [REACHED, self.level, empty_def];
                let mut first = start;
                for i in 0..self.len() {
                    let last = at(i + 1);
                    let valid = valid.is_none_or(|m| m.is_valid(i));
                    let size = (last - first) & usize::from(valid).wrapping_neg();
                    let ends = usize::from(size == 0);
                    rep[pos] = rep_in.map_or(0, |r| r[i]);
                    def[pos] = ends_def[ends << usize::from(valid)];
                    pos += size.max(1);
                    first = last;
                }
            }
            (Some(parent_def), Some(def)) => self.for_entries(|entry, slot| {
                let (size, stop) = match slot {
                    None => (0, parent_def[entry]),
                    Some(i) if valid.is_some_and(|m| !m.is_valid(i)) => (0, self.level),
                    Some(i) => (at(i + 1) - at(i), empty_def),
                };
                rep[pos] = rep_in.map_or(0, |r| r[entry]);
                def[pos] = if size == 0 { stop } else { REACHED };
                pos += size.max(1);
            }),
            (Some(_), None) => unreachable!("stopped ancestors leave definition entries"),
        }
        debug_assert_eq!(pos, out_len);
        let reach = if reached == end - start {
            None
        } else {
            let mut bits = BitBufferBuilder::try_with_capacity(end - start)?;
            for i in 0..self.len() {
                let reached =
                    reach.is_none_or(|m| m.is_valid(i)) && valid.is_none_or(|m| m.is_valid(i));
                bits.append_n(at(i + 1) - at(i), reached);
            }
            Some(Arc::new(IrNulls::new(
                Values::Owned(bits.into_vec()).into_shared(),
                0,
                end - start,
                Some(end - start - reached),
            )?))
        };
        let mut layers = self.layers.clone();
        layers.push(layer);
        Ok(Self {
            def: def.map(Arc::new),
            rep: Some(Arc::new(rep)),
            reach,
            aligned: reached == out_len && reached == end - start,
            level,
            rep_level,
            rows: self.rows,
            start,
            end,
            layers,
        })
    }

    #[inline(always)]
    fn for_entries(&self, mut f: impl FnMut(usize, Option<usize>)) {
        let def = self.def.as_deref().expect("filtered entries");
        if self.aligned {
            for (i, &d) in def.iter().enumerate() {
                f(i, (d == REACHED).then_some(i));
            }
        } else {
            let reach = self.reach();
            let mut slots = (0..self.len()).filter(|&i| reach.is_none_or(|m| m.is_valid(i)));
            for (i, &d) in def.iter().enumerate() {
                f(
                    i,
                    (d == REACHED).then(|| slots.next().expect("reached slot")),
                );
            }
            #[cfg(debug_assertions)]
            assert_eq!(slots.next(), None);
        }
    }

    fn leaf(mut self, column: &IrColumn, actual: &D, expected: &IrField) -> Result<IrLeaf> {
        let nullable = expected.is_nullable() || encoded_nullable(expected.data_type());
        let max_def = self.deeper(u8::from(nullable))?;
        let retained = column
            .clone_shared()
            .unwrap_or_else(|_| column.clone())
            .slice(self.start, self.len())?;
        let retained = if let Some(reach) = &self.reach {
            let effective = match retained
                .nulls()
                .map(IrNulls::mask)
                .filter(|m| m.null_count() != 0)
            {
                Some(valid) => intersect(Some(reach.mask()), valid)?.0,
                None => Some(reach.clone_shared()?),
            };
            let (data, offset, len, _) = retained.into_parts();
            IrColumn::new(data, offset, len, effective)?
        } else {
            retained
        };
        let column = normalize(retained)?;
        // Normalization also removes null dictionary values and null runs.
        // The effective mask is a subset of reach, even after normalization.
        let valid = column.nulls().map(IrNulls::mask);
        let reached = self.reach().map_or(self.len(), |m| m.valid_count());
        let present = valid.map_or(self.len(), |m| m.valid_count());
        if !nullable && present != reached {
            return Err(null_in_required(expected));
        }
        let levels = if self.rep.is_none() && max_def <= 1 {
            None
        } else {
            let level = self.level;
            if present == reached {
                if let Some(def) = &mut self.def {
                    for d in Arc::make_mut(def) {
                        *d = if *d == REACHED { max_def } else { *d };
                    }
                } else {
                    self.def = Some(Arc::new(vec![max_def; self.entries()]));
                }
            } else {
                self.fill_reached([level, max_def], valid.expect("nulls in reached slots"));
            }
            // SAFETY: the planner checked level bounds (`<= MAX_LEVEL`),
            // emitted one `rep == 0` entry per root row with `def.len() == rep.len()`,
            // validated non-negative monotone list layers over their window,
            // and rebased every list layer so mapping row `0` yields `base == 0`.
            let levels = unsafe {
                Levels::new_unchecked(
                    Arc::unwrap_or_clone(self.def.expect("filled definition levels")),
                    self.rep,
                    max_def,
                    self.rep_level,
                    self.rows,
                    self.layers,
                    0,
                )
            };
            debug_assert_spaced(&levels, valid, column.len());
            Some(Arc::new(levels))
        };
        Ok(IrLeaf {
            array: Arc::new(column),
            data_type: actual.clone(),
            levels,
        })
    }
}

/// Each bit of the index as a byte of 0 or 1 (least significant first).
static SPREAD: [u64; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < table.len() {
        let mut bit = 0;
        while bit < 8 {
            table[i] |= (((i >> bit) & 1) as u64) << (bit * 8);
            bit += 1;
        }
        i += 1;
    }
    table
};

const ONE_PER_BYTE: u64 = 0x0101_0101_0101_0101;

const _: () = assert!(REACHED == u8::MAX);

/// A byte of all ones for each `REACHED` lane, without cross-byte carries.
#[inline]
fn reached_bytes(levels: u64) -> u64 {
    const LOW: u64 = ONE_PER_BYTE * 0x7f;
    let x = !levels;
    let high = !(((x & LOW) + LOW) | x | LOW);
    (high >> 7) * 0xff
}

/// Byte lanes start at `levels[0]`; add the difference at each set bit.
/// The result stays within each byte even when the reached marker is used.
#[inline]
fn spread(byte: u8, base: u64, delta: u64) -> u64 {
    base + SPREAD[usize::from(byte)] * delta
}

fn spread_bits(bits: Mask<'_>, levels: [u8; 2]) -> Vec<u8> {
    debug_assert!(levels[0] <= levels[1]);
    let base = u64::from(levels[0]) * ONE_PER_BYTE;
    let delta = u64::from(levels[1] - levels[0]);
    let chunks = BitChunks::new(bits.bytes(), bits.offset(), bits.len());
    let mut out = Vec::with_capacity(bits.len());
    for word in &chunks {
        for byte in word.to_le_bytes() {
            out.extend_from_slice(&spread(byte, base, delta).to_le_bytes());
        }
    }
    let rem = chunks.remainder_bits();
    for i in 0..chunks.remainder_len() {
        out.push(levels[((rem >> i) & 1) as usize]);
    }
    out
}

fn fill_aligned(def: &mut [u8], bits: Mask<'_>, levels: [u8; 2]) {
    debug_assert!(levels[0] <= levels[1]);
    debug_assert_eq!(def.len(), bits.len());
    let base = u64::from(levels[0]) * ONE_PER_BYTE;
    let delta = u64::from(levels[1] - levels[0]);
    let chunks = BitChunks::new(bits.bytes(), bits.offset(), bits.len());
    let (words, tail) = def.as_chunks_mut::<64>();
    for (dst, word) in words.iter_mut().zip(chunks.iter()) {
        for (d, byte) in dst
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(word.to_le_bytes())
        {
            let before = u64::from_le_bytes(*d);
            let reached = reached_bytes(before);
            let after = spread(byte, base, delta);
            *d = ((before & !reached) | (after & reached)).to_le_bytes();
        }
    }
    let rem = chunks.remainder_bits();
    for (i, d) in tail.iter_mut().enumerate() {
        *d = if *d == REACHED {
            levels[((rem >> i) & 1) as usize]
        } else {
            *d
        };
    }
}

/// Like `fill_aligned`, but stopped entries do not consume a physical bit.
fn fill_dense_reached(def: &mut [u8], bits: Mask<'_>, levels: [u8; 2]) {
    debug_assert!(levels[0] <= levels[1]);
    let next8 = |index| {
        let at = |i| bits.bytes().get(i).copied().unwrap_or(0);
        let bit = bits.offset() + index;
        (u16::from_le_bytes([at(bit / 8), at(bit / 8 + 1)]) >> (bit % 8)) as u8
    };
    let base = u64::from(levels[0]) * ONE_PER_BYTE;
    let delta = u64::from(levels[1] - levels[0]);
    let (chunks, tail) = def.as_chunks_mut::<8>();
    let mut index = 0;
    for chunk in chunks {
        match reached_bytes(u64::from_le_bytes(*chunk)) {
            0 => (),
            u64::MAX => {
                *chunk = spread(next8(index), base, delta).to_le_bytes();
                index += 8;
            }
            _ => {
                let byte = next8(index);
                let mut used = 0;
                for d in chunk {
                    let reached = *d == REACHED;
                    *d = if reached {
                        levels[usize::from((byte >> used) & 1)]
                    } else {
                        *d
                    };
                    used += usize::from(reached);
                }
                index += used;
            }
        }
    }
    for d in tail.iter_mut().filter(|d| **d == REACHED) {
        *d = levels[usize::from(bits.is_valid(index))];
        index += 1;
    }
    debug_assert_eq!(index, bits.len());
}

/// The loss of reached bits and, when necessary, their AND with validity.
fn intersect(reach: Option<Mask<'_>>, valid: Mask<'_>) -> Result<(Option<IrNulls>, usize)> {
    let len = valid.len();
    let mut bits = BitBufferBuilder::try_with_capacity(len)?;
    let mut count = 0;
    let valid_words = BitChunks::new(valid.bytes(), valid.offset(), len);
    let reach_chunks = reach.map(|m| BitChunks::new(m.bytes(), m.offset(), m.len()));
    let reach_words = reach_chunks
        .iter()
        .flat_map(BitChunks::iter_padded)
        .chain(std::iter::repeat(u64::MAX));
    for (at, (valid, reach)) in (0..len)
        .step_by(64)
        .zip(valid_words.iter_padded().zip(reach_words))
    {
        let width = (len - at).min(64);
        let kept = valid & reach & low_bits(width as u32);
        count += kept.count_ones() as usize;
        bits.append_word(kept, width);
    }
    let lost = reach.map_or(len, |m| m.valid_count()) - count;
    let mask = (count != len)
        .then(|| IrNulls::new(Values::Owned(bits.into_vec()), 0, len, Some(len - count)))
        .transpose()?;
    Ok((mask, lost))
}

fn bitmap_loss(reach: Option<Mask<'_>>, valid: Mask<'_>) -> usize {
    let Some(reach) = reach else {
        return valid.null_count();
    };
    let a = BitChunks::new(reach.bytes(), reach.offset(), reach.len());
    let b = BitChunks::new(valid.bytes(), valid.offset(), valid.len());
    a.iter_padded()
        .zip(b.iter_padded())
        .map(|(a, b)| (a & !b).count_ones() as usize)
        .sum()
}

// Checked during construction: a reached definition entry corresponds to
// one physical slot in its row interval, and reaches max_def iff that slot
// is written. The independent debug check catches misplaced nulls even when
// the aggregate value count happens to match.
fn debug_assert_spaced(levels: &Levels, mask: Option<Mask<'_>>, slots: usize) {
    if cfg!(debug_assertions) {
        debug_assert_eq!(levels.slot(levels.rows()), slots);
        let mut from = 0;
        let mut level = 0;
        for row in 0..levels.rows() {
            let to = levels.slot(row + 1);
            let end = levels.rep().map_or(level + 1, |rep| {
                rep[level + 1..]
                    .iter()
                    .position(|&r| r == 0)
                    .map_or(rep.len(), |i| level + 1 + i)
            });
            let actual = par1_kernel::levels::count_eq(&levels.def[level..end], levels.max_def);
            let expected = mask.map_or(to - from, |m| {
                m.window(from, to - from).unwrap().valid_count()
            });
            debug_assert_eq!(actual, expected, "row {row}");
            from = to;
            level = end;
        }
    }
}

pub(super) fn visit_root(
    column: &IrColumn,
    expected: &IrField,
    actual: &IrField,
    rows: usize,
    leaves: &mut Vec<IrLeaf>,
) -> Result<()> {
    visit(
        column,
        expected,
        actual,
        false,
        Frontier::root(rows),
        leaves,
    )
}

fn visit(
    column: &IrColumn,
    expected: &IrField,
    actual: &IrField,
    entries: bool,
    mut frontier: Frontier,
    leaves: &mut Vec<IrLeaf>,
) -> Result<()> {
    match (expected.data_type(), actual.data_type(), column.data()) {
        (D::Struct(e), D::Struct(a), C::Struct(children)) => {
            frontier.apply_struct(column, expected, !entries && expected.is_nullable())?;
            // The last child takes the frontier, so a sole or final leaf can
            // rewrite its definition levels in place instead of copying them.
            let mut fields = e.iter().zip(a).zip(children);
            let last = fields.next_back();
            for ((e, a), child) in fields {
                visit(child, e, a, false, frontier.clone(), leaves)?;
            }
            if let Some(((e, a), child)) = last {
                visit(child, e, a, false, frontier, leaves)?;
            }
        }
        (
            e,
            a,
            C::List {
                offsets,
                sizes: None,
                child,
            },
        ) => {
            let (e_child, a_child, entries) = match (e, a) {
                (D::Map(e, _), D::Map(a, _)) => (e.as_ref(), a.as_ref(), true),
                _ => (
                    e.list_element().ok_or_else(|| invalid("list element"))?,
                    a.list_element().ok_or_else(|| invalid("list element"))?,
                    false,
                ),
            };
            let child_frontier = match offsets {
                Offsets::I32(offsets) => {
                    frontier.list(column, expected, child, offsets, Offsets::I32)?
                }
                Offsets::I64(offsets) => {
                    frontier.list(column, expected, child, offsets, Offsets::I64)?
                }
            };
            visit(child, e_child, a_child, entries, child_frontier, leaves)?;
        }
        (D::FixedSizeList(e, _), D::FixedSizeList(a, _), C::FixedSizeList { size, child }) => {
            let child_frontier = frontier.fixed_list(column, expected, child, *size)?;
            visit(child, e, a, false, child_frontier, leaves)?;
        }
        (_, ty, _) => leaves.push(frontier.leaf(column, ty, expected)?),
    }
    Ok(())
}
