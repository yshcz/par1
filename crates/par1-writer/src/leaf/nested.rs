//! Plan nested writes top-down, retaining physical leaf windows.

#[cfg(test)]
mod differential;
#[cfg(test)]
mod tests;

use super::{IrLeaf, encoded_nullable, invalid, normalize, null_in_required};
use par1_format::errors::Result;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, Offsets, Scalar, Values};
use par1_ir::levels::{Layer, Levels, MAX_LEVEL};
use par1_ir::schema::{DataType as D, Field};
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
    entries: usize,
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
            entries: rows,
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

    fn apply_struct(&mut self, column: &IrColumn, field: &Field, nullable: bool) -> Result<()> {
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
        let reach = self.reach.clone();
        let reach = reach.as_deref().map(IrNulls::mask);
        let len = self.len();
        let def = Arc::make_mut(
            self.def
                .get_or_insert_with(|| Arc::new(vec![REACHED; self.entries])),
        );
        if self.aligned {
            let chunks = BitChunks::new(valid.bytes(), valid.offset(), valid.len());
            for (def, word) in def.chunks_mut(64).zip(chunks.iter_padded()) {
                for (i, d) in def.iter_mut().enumerate() {
                    *d = if *d == REACHED {
                        levels[((word >> i) & 1) as usize]
                    } else {
                        *d
                    };
                }
            }
        } else {
            let mut slots = (0..len).filter(|&slot| reach.is_none_or(|m| m.is_valid(slot)));
            for d in def.iter_mut().filter(|d| **d == REACHED) {
                let slot = slots.next().expect("each reached entry has a slot");
                *d = levels[usize::from(valid.is_valid(slot))];
            }
            #[cfg(debug_assertions)]
            assert_eq!(slots.next(), None);
        }
    }

    fn list<O: Offset + Scalar>(
        &self,
        column: &IrColumn,
        field: &Field,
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
        field: &Field,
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
        field: &Field,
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
            for slot in 0..self.len() {
                let size = at(slot + 1) - at(slot);
                count(size & usize::from(valid.is_none_or(|m| m.is_valid(slot))).wrapping_neg());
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
        let mut emit = |entry: usize, slot: Option<usize>| {
            let (size, stop) = match slot {
                None => (
                    0,
                    self.def.as_ref().expect("entry ended at an ancestor")[entry],
                ),
                Some(i) if valid.is_some_and(|m| !m.is_valid(i)) => (0, self.level),
                Some(i) => (at(i + 1) - at(i), self.level + u8::from(nullable)),
            };
            rep[pos] = rep_in.map_or(0, |r| r[entry]);
            if size == 0
                && let Some(def) = &mut def
            {
                def[pos] = stop;
            }
            pos += size.max(1);
        };
        if self.def.is_none() {
            for i in 0..self.len() {
                emit(i, Some(i));
            }
        } else {
            self.for_entries(&mut emit);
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
            entries: out_len,
            aligned: reached == out_len && reached == end - start,
            level,
            rep_level,
            rows: self.rows,
            start,
            end,
            layers,
        })
    }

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

    fn leaf(mut self, column: &IrColumn, actual: &D, expected: &Field) -> Result<IrLeaf> {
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
                    self.def = Some(Arc::new(vec![max_def; self.entries]));
                }
            } else {
                self.fill_reached([level, max_def], valid.expect("nulls in reached slots"));
            }
            let levels = Levels::new(
                Arc::unwrap_or_clone(self.def.expect("filled definition levels")),
                self.rep,
                max_def,
                self.rep_level,
                self.rows,
                self.layers,
                0,
            )?;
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

/// The loss of reached bits and, when necessary, their AND with validity.
fn intersect(reach: Option<Mask<'_>>, valid: Mask<'_>) -> Result<(Option<IrNulls>, usize)> {
    let mut bits = BitBufferBuilder::try_with_capacity(valid.len())?;
    let mut count = 0;
    let valid_words = BitChunks::new(valid.bytes(), valid.offset(), valid.len());
    let reach_chunks = reach.map(|m| BitChunks::new(m.bytes(), m.offset(), m.len()));
    let reach_words = reach_chunks
        .iter()
        .flat_map(BitChunks::iter_padded)
        .chain(std::iter::repeat(u64::MAX));
    for (at, (valid, reach)) in (0..valid.len())
        .step_by(64)
        .zip(valid_words.iter_padded().zip(reach_words))
    {
        let width = (valid_words.chunk_len() * 64 + valid_words.remainder_len() - at).min(64);
        let kept = valid & reach & low_bits(width as u32);
        count += kept.count_ones() as usize;
        bits.append_word(kept, width);
    }
    let len = valid.len();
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
    expected: &Field,
    actual: &Field,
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
    expected: &Field,
    actual: &Field,
    entries: bool,
    mut frontier: Frontier,
    leaves: &mut Vec<IrLeaf>,
) -> Result<()> {
    match (expected.data_type(), actual.data_type(), column.data()) {
        (D::Struct(e), D::Struct(a), C::Struct(children)) => {
            frontier.apply_struct(column, expected, !entries && expected.is_nullable())?;
            for ((e, a), child) in e.iter().zip(a).zip(children) {
                visit(child, e, a, false, frontier.clone(), leaves)?;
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
