//! Top-down streaming nested leaf planner over [`ColumnInput`].
//!
//! Parent struct validity bitmaps and shifted list offsets are inspected
//! strictly through [`ColumnInput::bytes`] without pinning. Only unshifted
//! (`first == 0`) parent list offset slices (retained in [`Layer::List`]) and
//! terminal leaf payload buffers are passed to [`ColumnInput::pin`].

#[cfg(test)]
mod differential;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use par1_format::errors::Result;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::{Offsets, Scalar};
use par1_ir::levels::{Layer, Levels, MAX_LEVEL};
use par1_ir::schema::{IrField, IrType as D};
use par1_ir::{Mask, Offset, Validity};
use par1_kernel::bitpack::low_bits;

use super::{
    ShredError, WriteLeaf, check_flat, encoded_nullable, normalize_window, push_deferred_errors,
    required_null_message, typed_slice,
};
use crate::column::input::invalid;
use crate::input::{ColumnInput, InputKind};

/// Entries at this node in wire order; `REACHED` consumes the next physical slot.
const REACHED: u8 = u8::MAX;

#[derive(Clone)]
struct Frontier {
    def: Option<Arc<Vec<u8>>>,
    rep: Option<Arc<Vec<u8>>>,
    reach: Option<Arc<Validity>>,
    aligned: bool,
    level: u8,
    rep_level: u8,
    rows: usize,
    start: usize,
    end: usize,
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

    fn entries(&self) -> usize {
        self.rep.as_deref().map_or(self.rows, Vec::len)
    }

    fn deeper(&self, by: u8) -> Result<u8> {
        self.level
            .checked_add(by)
            .filter(|&v| v <= MAX_LEVEL)
            .ok_or_else(|| invalid("supported nesting depth"))
    }

    fn reach(&self) -> Option<Mask<'_>> {
        self.reach.as_deref().map(Validity::mask)
    }

    fn window_validity<'a>(
        &self,
        col_len: usize,
        raw: Option<Mask<'a>>,
    ) -> Result<Option<Mask<'a>>> {
        if self.end > col_len {
            return Err(invalid("child window covering all reached slots"));
        }
        Ok(raw
            .map(|m| m.window(self.start, self.len()))
            .transpose()?
            .filter(|m| m.null_count() != 0))
    }

    fn apply_struct_non_generic(
        &mut self,
        col_offset: usize,
        col_len: usize,
        raw_validity: Option<Mask<'_>>,
        field: &IrField,
        nullable: bool,
    ) -> std::result::Result<(), ShredError> {
        let validity = self.window_validity(col_len, raw_validity)?;
        if let Some(validity) = validity {
            if nullable {
                let (combined, lost) = intersect(self.reach(), validity)?;
                if lost != 0 {
                    self.fill_reached([self.level, REACHED], validity);
                    self.reach = combined.map(Arc::new);
                }
            } else if bitmap_loss(self.reach(), validity) != 0 {
                return Err(ShredError::RequiredNull(required_null_message(field)));
            }
        }
        self.level = self.deeper(u8::from(nullable))?;
        self.start = self
            .start
            .checked_add(col_offset)
            .ok_or_else(|| invalid("struct child start"))?;
        self.end = self
            .end
            .checked_add(col_offset)
            .ok_or_else(|| invalid("struct child end"))?;
        Ok(())
    }

    fn fill_reached(&mut self, levels: [u8; 2], valid: Mask<'_>) {
        let reach = self.reach.as_deref().map(Validity::mask);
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

    fn list<C: ColumnInput, O: Offset + Scalar>(
        &self,
        input: C,
        field: &IrField,
        child_len: usize,
        offsets_buf: C::Buf,
        ctx: &mut C::Ctx,
        wrap: impl FnOnce(IrBuf<O>) -> Offsets,
    ) -> std::result::Result<Self, ShredError> {
        let start = input
            .offset()
            .checked_add(self.start)
            .ok_or_else(|| invalid("list offset window"))?;
        let count = self
            .len()
            .checked_add(1)
            .ok_or_else(|| invalid("list offset window"))?;
        let end = start
            .checked_add(self.len())
            .ok_or_else(|| invalid("list offset window"))?;
        let borrowed_offsets = input.bytes(offsets_buf);
        let offsets_window = typed_slice::<O>(borrowed_offsets, start, count)?;
        let first = offsets_window[0];
        let last = offsets_window[self.len()];
        let Some(first_usize) = first.try_as_usize() else {
            return Err(invalid("nonnegative monotone list offsets within child storage").into());
        };
        let Some(last_usize) = last.try_as_usize() else {
            return Err(invalid("nonnegative monotone list offsets within child storage").into());
        };
        if last_usize > child_len
            || !offsets_window
                .windows(2)
                .fold(true, |ok, w| ok & (w[0] <= w[1]))
        {
            return Err(invalid("nonnegative monotone list offsets within child storage").into());
        }
        let layer = if first == O::ZERO {
            // Retain the unshifted slice directly without copying, verifying
            // that `pin` exposes the exact backing bytes validated above.
            let pinned = input.pin(offsets_buf, ctx)?;
            if !std::ptr::eq(pinned.as_bytes(), borrowed_offsets) {
                return Err(invalid("consistent list offset buffer between bytes and pin").into());
            }
            pinned
                .try_slice(start * O::BYTES..(end + 1) * O::BYTES)?
                .try_into_typed()?
        } else {
            IrBuf::from_vec(
                offsets_window
                    .iter()
                    .map(|o| O::usize_as(o.as_usize() - first_usize))
                    .collect(),
            )
        };
        self.expand(
            input.len(),
            input.validity(),
            field,
            |i| offsets_window[i].as_usize(),
            Layer::List(Arc::new(wrap(layer))),
        )
    }

    fn fixed_list(
        &self,
        col_offset: usize,
        col_len: usize,
        raw_validity: Option<Mask<'_>>,
        field: &IrField,
        child_len: usize,
        size: usize,
    ) -> std::result::Result<Self, ShredError> {
        let start = col_offset
            .checked_add(self.start)
            .ok_or_else(|| invalid("fixed-size list start"))?;
        let end = col_offset
            .checked_add(self.end)
            .ok_or_else(|| invalid("fixed-size list end"))?;
        if end.checked_mul(size).is_none_or(|end| end > child_len) {
            return Err(invalid("fixed-size list child within its storage").into());
        }
        self.expand(
            col_len,
            raw_validity,
            field,
            |i| (start + i) * size,
            Layer::Fixed(size),
        )
    }

    fn expand(
        &self,
        col_len: usize,
        raw_validity: Option<Mask<'_>>,
        field: &IrField,
        at: impl Fn(usize) -> usize,
        layer: Layer,
    ) -> std::result::Result<Self, ShredError> {
        let nullable = field.is_nullable();
        let level = self.deeper(1 + u8::from(nullable))?;
        let rep_level = self.rep_level + 1;
        let valid = self.window_validity(col_len, raw_validity)?;
        let reach = self.reach();
        if !nullable
            && let Some(valid) = valid
            && bitmap_loss(reach, valid) != 0
        {
            return Err(ShredError::RequiredNull(required_null_message(field)));
        }
        let (start, end) = (at(0), at(self.len()));
        let mut out_len = 0_usize;
        let mut reached = 0_usize;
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
                let is_reached =
                    reach.is_none_or(|m| m.is_valid(i)) && valid.is_none_or(|m| m.is_valid(i));
                bits.append_n(at(i + 1) - at(i), is_reached);
            }
            let nulls = (end - start) - reached;
            // SAFETY: `reached` counted the exact number of `true` bits appended above.
            let v = unsafe {
                Validity::new_with_trusted_null_count(
                    RawBuf::from_vec(bits.into_vec()),
                    0,
                    end - start,
                    nulls,
                )?
            };
            v.map(Arc::new)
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

    fn finalize_levels(
        mut self,
        expected: &IrField,
        valid: Option<Mask<'_>>,
        slot_count: usize,
    ) -> std::result::Result<Option<Arc<Levels>>, ShredError> {
        let nullable = expected.is_nullable() || encoded_nullable(expected.data_type());
        let max_def = self.deeper(u8::from(nullable))?;
        let reached = self.reach().map_or(self.len(), |m| m.valid_count());
        let present = valid.map_or(self.len(), |m| m.valid_count());
        if !nullable && present != reached {
            return Err(ShredError::RequiredNull(required_null_message(expected)));
        }
        if self.rep.is_none() && max_def <= 1 {
            return Ok(None);
        }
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
        // SAFETY: level bounds (`<= MAX_LEVEL`), one `rep == 0` entry per root
        // row with `def.len() == rep.len()`, non-negative monotone list layers,
        // and `base == 0` rebasing were all enforced by `Frontier`.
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
        debug_assert_spaced(&levels, valid, slot_count);
        Ok(Some(Arc::new(levels)))
    }

    fn leaf<C: ColumnInput>(
        self,
        input: C,
        expected: &IrField,
        ctx: &mut C::Ctx,
    ) -> std::result::Result<WriteLeaf, ShredError> {
        let leaf_type = input.leaf_type()?;
        check_flat(&leaf_type)?;
        let raw_val = self.window_validity(input.len(), input.validity())?;
        let override_validity = if let Some(reach) = &self.reach {
            match raw_val {
                Some(valid) => intersect(Some(reach.mask()), valid)?.0,
                None => Some((**reach).clone()),
            }
        } else {
            None
        };
        let data = normalize_window(input, self.start, self.len(), override_validity, ctx)?;
        let levels = self.finalize_levels(expected, data.validity(), data.len())?;
        Ok(WriteLeaf::new(data, leaf_type, levels))
    }
}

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

#[inline]
fn reached_bytes(levels: u64) -> u64 {
    const LOW: u64 = ONE_PER_BYTE * 0x7f;
    let x = !levels;
    let high = !(((x & LOW) + LOW) | x | LOW);
    (high >> 7) * 0xff
}

#[inline]
fn spread(byte: u8, base: u64, delta: u64) -> u64 {
    base + SPREAD[usize::from(byte)] * delta
}

fn spread_bits(bits: Mask<'_>, levels: [u8; 2]) -> Vec<u8> {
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

fn fill_dense_reached(def: &mut [u8], bits: Mask<'_>, levels: [u8; 2]) {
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

fn intersect(reach: Option<Mask<'_>>, valid: Mask<'_>) -> Result<(Option<Validity>, usize)> {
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
    // SAFETY: `count` counted the exact number of set bits written to `bits`.
    let mask = unsafe {
        Validity::new_with_trusted_null_count(
            RawBuf::from_vec(bits.into_vec()),
            0,
            len,
            len - count,
        )?
    };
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

pub(super) fn visit_root<C: ColumnInput>(
    input: C,
    expected: &IrField,
    rows: usize,
    defer_null_errors: bool,
    ctx: &mut C::Ctx,
    leaves: &mut Vec<WriteLeaf>,
) -> Result<()> {
    visit(
        input,
        expected,
        false,
        defer_null_errors,
        Frontier::root(rows),
        ctx,
        leaves,
    )
}

fn visit<C: ColumnInput>(
    input: C,
    expected: &IrField,
    entries: bool,
    defer_null_errors: bool,
    mut frontier: Frontier,
    ctx: &mut C::Ctx,
    leaves: &mut Vec<WriteLeaf>,
) -> Result<()> {
    let rows = frontier.rows;
    macro_rules! or_defer {
        ($expr:expr) => {
            match $expr {
                Ok(v) => v,
                Err(ShredError::RequiredNull(msg)) if defer_null_errors => {
                    push_deferred_errors(expected, rows, &msg, leaves);
                    return Ok(());
                }
                Err(err) => return Err(err.into_parquet()),
            }
        };
    }
    match (expected.data_type(), input.kind()?) {
        (D::Struct(fields), InputKind::Struct { child_count }) if fields.len() == child_count => {
            or_defer!(frontier.apply_struct_non_generic(
                input.offset(),
                input.len(),
                input.validity(),
                expected,
                !entries && expected.is_nullable(),
            ));
            if let Some((last_field, init_fields)) = fields.split_last() {
                for (i, field) in init_fields.iter().enumerate() {
                    visit(
                        input.child(i),
                        field,
                        false,
                        defer_null_errors,
                        frontier.clone(),
                        ctx,
                        leaves,
                    )?;
                }
                visit(
                    input.child(init_fields.len()),
                    last_field,
                    false,
                    defer_null_errors,
                    frontier,
                    ctx,
                    leaves,
                )?;
            }
        }
        (D::List(e_child), InputKind::List32 { offsets, child }) => {
            let child_frontier = or_defer!(frontier.list::<C, i32>(
                input,
                expected,
                child.len(),
                offsets,
                ctx,
                Offsets::I32,
            ));
            visit(
                child,
                e_child,
                false,
                defer_null_errors,
                child_frontier,
                ctx,
                leaves,
            )?;
        }
        (D::Map(e_child, _), InputKind::List32 { offsets, child }) => {
            let child_frontier = or_defer!(frontier.list::<C, i32>(
                input,
                expected,
                child.len(),
                offsets,
                ctx,
                Offsets::I32,
            ));
            visit(
                child,
                e_child,
                true,
                defer_null_errors,
                child_frontier,
                ctx,
                leaves,
            )?;
        }
        (D::LargeList(e_child), InputKind::List64 { offsets, child }) => {
            let child_frontier = or_defer!(frontier.list::<C, i64>(
                input,
                expected,
                child.len(),
                offsets,
                ctx,
                Offsets::I64,
            ));
            visit(
                child,
                e_child,
                false,
                defer_null_errors,
                child_frontier,
                ctx,
                leaves,
            )?;
        }
        (D::FixedSizeList(e_child, expected_size), InputKind::FixedList { size, child })
            if usize::try_from(*expected_size).ok() == Some(size as usize) =>
        {
            let child_frontier = or_defer!(frontier.fixed_list(
                input.offset(),
                input.len(),
                input.validity(),
                expected,
                child.len(),
                size as usize,
            ));
            visit(
                child,
                e_child,
                false,
                defer_null_errors,
                child_frontier,
                ctx,
                leaves,
            )?;
        }
        _ => match frontier.leaf(input, expected, ctx) {
            Ok(leaf) => leaves.push(leaf),
            Err(ShredError::RequiredNull(msg)) if defer_null_errors => {
                leaves.push(WriteLeaf::deferred_error(
                    input
                        .leaf_type()
                        .unwrap_or_else(|_| expected.data_type().clone()),
                    rows,
                    msg,
                ));
            }
            Err(err) => return Err(err.into_parquet()),
        },
    }
    Ok(())
}
