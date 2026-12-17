//! Top-down streaming nested leaf planner over [`ColumnInput`].
//!
//! Parent struct validity bitmaps and shifted list offsets are inspected
//! strictly through [`ColumnInput::bytes`] without wrapping them as [`RawBuf`].
//! Only unshifted (`first == 0`) parent list offset slices (retained in
//! [`Layer::List`]) and terminal leaf payload buffers are converted with
//! [`ColumnInput::to_raw_buf`].

#[cfg(test)]
mod differential;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::levels::{Layer, Levels, ListOffsets, MAX_LEVEL};
use par1_format::errors::Result;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBuilder;
use par1_ir::buffer::IrBuf;
use par1_ir::column::Scalar;
use par1_ir::schema::{IrField, IrType as D};
use par1_ir::{BitSlice, Offset, Validity};

use super::{
    LeafSink, ShredError, WriteLeaf, build_validity, check_flat, normalize_window, projected,
    required_null_message, typed_slice, value_row,
};
use crate::input::{ColumnInput, InputKind};
use crate::invalid;

/// Entries at this node in wire order; `REACHED` consumes the next physical slot.
const REACHED: u8 = u8::MAX;

enum SlotValidity<'a> {
    Borrowed(BitSlice<'a>),
    Owned(Validity),
}

impl SlotValidity<'_> {
    fn mask(&self) -> BitSlice<'_> {
        match self {
            Self::Borrowed(m) => *m,
            Self::Owned(v) => v.mask(),
        }
    }
}

#[derive(Clone)]
struct Frontier {
    def: Option<Arc<Vec<u8>>>,
    rep: Option<Arc<Vec<u8>>>,
    reach: Option<Arc<Validity>>,
    /// Present only beneath a `ListView` or `LargeListView` ancestor; maps each
    /// reached frontier slot `i` in `0..self.len()` to its logical index inside
    /// the current column node (with `start == 0` and `end == order.len()`).
    child_order: Option<Arc<[u32]>>,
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
            child_order: None,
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

    fn reach(&self) -> Option<BitSlice<'_>> {
        self.reach.as_deref().map(Validity::mask)
    }

    fn window_validity<'a>(
        &self,
        col_len: usize,
        raw: Option<BitSlice<'a>>,
    ) -> Result<Option<SlotValidity<'a>>> {
        let Some(order) = self.child_order.as_deref() else {
            if self.end > col_len {
                return Err(invalid("child window covering all reached slots"));
            }
            return Ok(raw
                .map(|m| m.window(self.start, self.len()))
                .transpose()?
                .filter(|m| m.null_count() != 0)
                .map(SlotValidity::Borrowed));
        };
        let reach = self.reach();
        for (i, &slot) in order.iter().enumerate() {
            if reach.is_none_or(|m| m.is_valid(i)) && (slot as usize) >= col_len {
                return Err(invalid("child window covering all reached slots"));
            }
        }
        let Some(raw) = raw else {
            return Ok(None);
        };
        if raw.len() != col_len {
            return Err(invalid("validity mask matching column length"));
        }
        Ok(build_validity(order.len(), |i| {
            reach.is_none_or(|m| m.is_valid(i)) && raw.is_valid(order[i] as usize)
        })?
        .map(SlotValidity::Owned))
    }

    fn apply_struct_non_generic(
        &mut self,
        col_offset: usize,
        col_len: usize,
        raw_validity: Option<BitSlice<'_>>,
        field: &IrField,
        nullable: bool,
    ) -> std::result::Result<(), ShredError> {
        let validity = self.window_validity(col_len, raw_validity)?;
        if let Some(validity) = validity.as_ref().map(SlotValidity::mask) {
            if nullable {
                let (prev_nulls, combined) = match &self.reach {
                    Some(reach) => (reach.null_count(), reach.intersect_mask(validity)?),
                    None => (0, Validity::from_mask(validity)?),
                };
                if combined.as_ref().map_or(0, Validity::null_count) != prev_nulls {
                    self.fill_reached([self.level, REACHED], validity);
                    self.reach = combined.map(Arc::new);
                }
            } else if bitmap_loss(self.reach(), validity) != 0 {
                return Err(ShredError::RequiredNull(required_null_message(field)));
            }
        }
        self.level = self.deeper(u8::from(nullable))?;
        if let Some(order) = &mut self.child_order {
            if col_offset != 0 {
                let reach = self.reach.as_deref().map(Validity::mask);
                let shifted = order
                    .iter()
                    .enumerate()
                    .map(|(i, &slot)| {
                        if reach.is_some_and(|m| !m.is_valid(i)) {
                            Ok(0)
                        } else {
                            (slot as usize)
                                .checked_add(col_offset)
                                .and_then(|v| u32::try_from(v).ok())
                                .ok_or_else(|| invalid("struct child offset overflow"))
                        }
                    })
                    .collect::<Result<Vec<u32>>>()?;
                *order = shifted.into();
            }
        } else {
            self.start = self
                .start
                .checked_add(col_offset)
                .ok_or_else(|| invalid("struct child start"))?;
            self.end = self
                .end
                .checked_add(col_offset)
                .ok_or_else(|| invalid("struct child end"))?;
        }
        Ok(())
    }

    fn fill_reached(&mut self, levels: [u8; 2], valid: BitSlice<'_>) {
        let reach = self.reach.as_deref().map(Validity::mask);
        let Some(def) = &mut self.def else {
            debug_assert!(self.aligned && reach.is_none());
            self.def = Some(Arc::new(spread_bits(valid, levels)));
            return;
        };
        let def = Arc::make_mut(def);
        if self.aligned {
            fill_aligned(def, valid, levels);
        } else {
            par1_kernel::levels::fill_reached_levels(def, REACHED, reach, valid, levels);
        }
    }

    fn list<C: ColumnInput, O: Offset + Scalar>(
        &self,
        input: C,
        field: &IrField,
        child_len: usize,
        offsets_buf: C::Buf,
        wrap: impl FnOnce(IrBuf<O>) -> ListOffsets,
    ) -> std::result::Result<Self, ShredError> {
        if self.child_order.is_some() {
            let borrowed_offsets = input.bytes(offsets_buf);
            let col_offset = input.offset();
            return self.expand_gathered(input.len(), input.validity(), field, |row| {
                read_list_range::<O>(borrowed_offsets, col_offset, row, child_len)
            });
        }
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
            // Share the unshifted slice directly without copying, verifying
            // that `to_raw_buf` exposes the exact backing bytes checked above.
            let raw = input.to_raw_buf(offsets_buf);
            if !std::ptr::eq(raw.as_bytes(), borrowed_offsets) {
                return Err(
                    invalid("consistent list offset buffer between bytes and to_raw_buf").into(),
                );
            }
            raw.try_slice(start * O::BYTES..(end + 1) * O::BYTES)?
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
        raw_validity: Option<BitSlice<'_>>,
        field: &IrField,
        child_len: usize,
        size: usize,
    ) -> std::result::Result<Self, ShredError> {
        if self.child_order.is_some() {
            return self.expand_gathered(col_len, raw_validity, field, |row| {
                read_fixed_range(col_offset, row, size, child_len)
            });
        }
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

    fn list_view<C: ColumnInput, O: Offset + Scalar>(
        &self,
        input: C,
        field: &IrField,
        child_len: usize,
        offsets_buf: C::Buf,
        sizes_buf: C::Buf,
    ) -> std::result::Result<Self, ShredError> {
        let offsets = input.bytes(offsets_buf);
        let sizes = input.bytes(sizes_buf);
        let col_offset = input.offset();
        self.expand_gathered(input.len(), input.validity(), field, |row| {
            read_list_view_range::<O>(offsets, sizes, col_offset, row, child_len)
        })
    }

    fn expand_gathered(
        &self,
        col_len: usize,
        raw_validity: Option<BitSlice<'_>>,
        field: &IrField,
        range_at: impl Fn(usize) -> Result<std::ops::Range<usize>>,
    ) -> std::result::Result<Self, ShredError> {
        let nullable = field.is_nullable();
        let level = self.deeper(1 + u8::from(nullable))?;
        let rep_level = self.rep_level + 1;
        let valid_storage = self.window_validity(col_len, raw_validity)?;
        let valid = valid_storage.as_ref().map(SlotValidity::mask);
        if !nullable
            && let Some(valid) = valid
            && bitmap_loss(self.reach(), valid) != 0
        {
            return Err(ShredError::RequiredNull(required_null_message(field)));
        }
        let parent_order = self.child_order.as_deref();
        let parent_start = self.start;
        let phys_row = |slot: usize| parent_order.map_or(parent_start + slot, |o| o[slot] as usize);
        let parent_def = self.def.as_deref();
        let rep_in = self.rep.as_deref();
        let empty_def = self.level + u8::from(nullable);
        let mut row_starts = Vec::with_capacity(self.rows + 1);
        let mut order = Vec::new();
        let mut rep = Vec::new();
        let mut def = Vec::new();
        let mut step = |entry: usize, slot: Option<usize>| -> std::result::Result<(), ShredError> {
            let in_rep = rep_in.map_or(0, |r| r[entry]);
            if in_rep == 0 {
                let start_slot =
                    i64::try_from(order.len()).map_err(|_| invalid("supported leaf length"))?;
                row_starts.push(start_slot);
            }
            let range = match slot {
                None => Err(parent_def.expect("stopped entry has parent def")[entry]),
                Some(i) if valid.is_some_and(|m| !m.is_valid(i)) => Err(self.level),
                Some(i) => {
                    let r = range_at(phys_row(i))?;
                    if r.is_empty() { Err(empty_def) } else { Ok(r) }
                }
            };
            match range {
                Ok(r) => {
                    for (k, child_slot) in r.enumerate() {
                        let idx = u32::try_from(child_slot)
                            .map_err(|_| invalid("list-view child indices fitting in u32"))?;
                        order.push(idx);
                        rep.push(if k == 0 { in_rep } else { rep_level });
                        def.push(REACHED);
                    }
                }
                Err(stop) => {
                    rep.push(in_rep);
                    def.push(stop);
                }
            }
            Ok(())
        };
        if parent_def.is_none() {
            for entry in 0..self.len() {
                step(entry, Some(entry))?;
            }
        } else {
            self.try_for_entries(step)?;
        }
        let end = order.len();
        row_starts.push(i64::try_from(end).map_err(|_| invalid("supported leaf length"))?);
        debug_assert_eq!(row_starts.len(), self.rows + 1);
        let all_reached = end == def.len();
        let layer = Layer::List(Arc::new(ListOffsets::I64(IrBuf::from_vec(row_starts))));
        Ok(Self {
            def: (!all_reached).then(|| Arc::new(def)),
            rep: Some(Arc::new(rep)),
            reach: None,
            child_order: Some(order.into()),
            aligned: all_reached,
            level,
            rep_level,
            rows: self.rows,
            start: 0,
            end,
            layers: vec![layer],
        })
    }

    fn expand(
        &self,
        col_len: usize,
        raw_validity: Option<BitSlice<'_>>,
        field: &IrField,
        at: impl Fn(usize) -> usize,
        layer: Layer,
    ) -> std::result::Result<Self, ShredError> {
        debug_assert!(self.child_order.is_none());
        let nullable = field.is_nullable();
        let level = self.deeper(1 + u8::from(nullable))?;
        let rep_level = self.rep_level + 1;
        let valid_storage = self.window_validity(col_len, raw_validity)?;
        let valid = valid_storage.as_ref().map(SlotValidity::mask);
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
                for_word_bits(valid, |base, mut word, count_bits| {
                    if word == 0 {
                        out_len = out_len.saturating_add(count_bits);
                        first = at(base + count_bits);
                    } else if count_bits == 64 && word == u64::MAX {
                        for k in 0..64 {
                            let last = at(base + k + 1);
                            let size = last - first;
                            out_len = out_len.saturating_add(size.max(1));
                            reached += size;
                            first = last;
                        }
                    } else {
                        for k in 0..count_bits {
                            let last = at(base + k + 1);
                            let size = (last - first) & ((word & 1) as usize).wrapping_neg();
                            out_len = out_len.saturating_add(size.max(1));
                            reached += size;
                            first = last;
                            word >>= 1;
                        }
                    }
                });
            } else {
                for slot in 0..self.len() {
                    let last = at(slot + 1);
                    count(last - first);
                    first = last;
                }
            }
        } else if let Some(valid) = valid {
            assert_eq!(valid.len(), self.len());
            let vbytes = valid.bytes();
            let voff = valid.offset();
            assert!(
                voff.checked_add(valid.len())
                    .is_some_and(|e| e.div_ceil(8) <= vbytes.len())
            );
            self.for_entries(|_, slot| {
                let size = match slot {
                    Some(i) if (vbytes[(voff + i) >> 3] >> ((voff + i) & 7)) & 1 != 0 => {
                        at(i + 1) - at(i)
                    }
                    _ => 0,
                };
                count(size);
            });
        } else {
            self.for_entries(|_, slot| {
                count(slot.map_or(0, |i| at(i + 1) - at(i)));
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
        let rep_slice = &mut rep[..out_len];
        let rep_in = self.rep.as_deref();
        let mut pos = 0;
        let empty_def = self.level + u8::from(nullable);
        match (self.def.as_deref(), def.as_deref_mut()) {
            (None, None) => {
                let mut first = start;
                for i in 0..self.len() {
                    let last = at(i + 1);
                    rep_slice[pos] = rep_in.map_or(0, |r| r[i]);
                    pos += last - first;
                    first = last;
                }
            }
            (None, Some(def)) => {
                let def_slice = &mut def[..out_len];
                let rep_in = rep_in.map(|r| &r[..self.len()]);
                let ends_def = [REACHED, self.level, empty_def, empty_def];
                let mut first = start;
                if let Some(valid) = valid {
                    assert_eq!(valid.len(), self.len());
                    #[inline(always)]
                    #[expect(clippy::too_many_arguments)]
                    fn fill_word(
                        base: usize,
                        mut word: u64,
                        count_bits: usize,
                        first: &mut usize,
                        pos: &mut usize,
                        rep_slice: &mut [u8],
                        def_slice: &mut [u8],
                        rep_in: Option<&[u8]>,
                        ends_def: [u8; 4],
                        at: &impl Fn(usize) -> usize,
                    ) {
                        for k in 0..count_bits {
                            let i = base + k;
                            let last = at(i + 1);
                            let is_valid = (word & 1) as usize;
                            let size = (last - *first) & is_valid.wrapping_neg();
                            let ends = usize::from(size == 0);
                            let p = *pos;
                            rep_slice[p] = rep_in.map_or(0, |r| r[i]);
                            def_slice[p] = ends_def[(ends << is_valid) & 3];
                            *pos = p + size.max(1);
                            *first = last;
                            word >>= 1;
                        }
                    }
                    let chunks = BitChunks::new(valid.bytes(), valid.offset(), valid.len());
                    let mut base = 0usize;
                    for word in chunks {
                        fill_word(
                            base, word, 64, &mut first, &mut pos, rep_slice, def_slice, rep_in,
                            ends_def, &at,
                        );
                        base += 64;
                    }
                    let rem = chunks.remainder_len();
                    if rem > 0 {
                        let mask = (1u64 << rem) - 1;
                        fill_word(
                            base,
                            chunks.remainder_bits() & mask,
                            rem,
                            &mut first,
                            &mut pos,
                            rep_slice,
                            def_slice,
                            rep_in,
                            ends_def,
                            &at,
                        );
                    }
                } else {
                    for i in 0..self.len() {
                        let last = at(i + 1);
                        let size = last - first;
                        rep_slice[pos] = rep_in.map_or(0, |r| r[i]);
                        def_slice[pos] = if size == 0 { empty_def } else { REACHED };
                        pos += size.max(1);
                        first = last;
                    }
                }
            }
            (Some(parent_def), Some(def)) => {
                struct FillNested<'a, F> {
                    parent_def: &'a [u8],
                    rep_in: Option<&'a [u8]>,
                    rep_slice: &'a mut [u8],
                    def_slice: &'a mut [u8],
                    pos: &'a mut usize,
                    level: u8,
                    empty_def: u8,
                    at: F,
                }
                struct FillNestedValid<'a, F> {
                    inner: FillNested<'a, F>,
                    vbytes: &'a [u8],
                    voff: usize,
                }
                impl<F: Fn(usize) -> usize> EntrySink for FillNestedValid<'_, F> {
                    #[inline(always)]
                    fn visit(&mut self, entry: usize, slot: Option<usize>) {
                        let (size, stop) = match slot {
                            None => (0, self.inner.parent_def[entry]),
                            Some(i)
                                if (self.vbytes[(self.voff + i) >> 3] >> ((self.voff + i) & 7))
                                    & 1
                                    == 0 =>
                            {
                                (0, self.inner.level)
                            }
                            Some(i) => (
                                (self.inner.at)(i + 1) - (self.inner.at)(i),
                                self.inner.empty_def,
                            ),
                        };
                        let p = *self.inner.pos;
                        self.inner.rep_slice[p] = self.inner.rep_in.map_or(0, |r| r[entry]);
                        self.inner.def_slice[p] = if size == 0 { stop } else { REACHED };
                        *self.inner.pos = p + size.max(1);
                    }
                }
                impl<F: Fn(usize) -> usize> EntrySink for FillNested<'_, F> {
                    #[inline(always)]
                    fn visit(&mut self, entry: usize, slot: Option<usize>) {
                        let (size, stop) = match slot {
                            None => (0, self.parent_def[entry]),
                            Some(i) => ((self.at)(i + 1) - (self.at)(i), self.empty_def),
                        };
                        let p = *self.pos;
                        self.rep_slice[p] = self.rep_in.map_or(0, |r| r[entry]);
                        self.def_slice[p] = if size == 0 { stop } else { REACHED };
                        *self.pos = p + size.max(1);
                    }
                }
                let inner = FillNested {
                    parent_def,
                    rep_in: rep_in.map(|r| &r[..parent_def.len()]),
                    rep_slice,
                    def_slice: &mut def[..out_len],
                    pos: &mut pos,
                    level: self.level,
                    empty_def,
                    at: &at,
                };
                if let Some(valid) = valid {
                    let vbytes = valid.bytes();
                    let voff = valid.offset();
                    assert!(
                        voff.checked_add(valid.len())
                            .is_some_and(|e| e.div_ceil(8) <= vbytes.len())
                    );
                    self.for_entries_with(FillNestedValid {
                        inner,
                        vbytes,
                        voff,
                    });
                } else {
                    self.for_entries_with(inner);
                }
            }
            (Some(_), None) => unreachable!("stopped ancestors leave definition entries"),
        }
        debug_assert_eq!(pos, out_len);
        let reach = if reached == end - start {
            None
        } else {
            let mut bits = BitBuilder::try_with_capacity(end - start)?;
            let mut push_word = |base: usize, word: u64, count_bits: usize| {
                if word == 0 {
                    bits.append_n(at(base + count_bits) - at(base), false);
                } else if count_bits == 64 && word == u64::MAX {
                    bits.append_n(at(base + 64) - at(base), true);
                } else {
                    let mut k = 0;
                    while k < count_bits {
                        let bit = (word >> k) & 1 != 0;
                        let shifted = word >> k;
                        let run = if bit {
                            (!shifted).trailing_zeros() as usize
                        } else {
                            shifted.trailing_zeros() as usize
                        }
                        .min(count_bits - k);
                        bits.append_n(at(base + k + run) - at(base + k), bit);
                        k += run;
                    }
                }
            };
            match (reach, valid) {
                (Some(r), Some(v)) => {
                    let rc = BitChunks::new(r.bytes(), r.offset(), r.len());
                    let vc = BitChunks::new(v.bytes(), v.offset(), v.len());
                    let mut base = 0;
                    for (rw, vw) in rc.iter().zip(vc.iter()) {
                        push_word(base, rw & vw, 64);
                        base += 64;
                    }
                    let rem = rc.remainder_len();
                    if rem > 0 {
                        let mask = (1u64 << rem) - 1;
                        push_word(base, rc.remainder_bits() & vc.remainder_bits() & mask, rem);
                    }
                }
                (Some(m), None) | (None, Some(m)) => for_word_bits(m, push_word),
                (None, None) => unreachable!("unfiltered lists reach all child elements"),
            }
            bits.finish_validity().map(Arc::new)
        };
        let mut layers = self.layers.clone();
        layers.push(layer);
        Ok(Self {
            def: def.map(Arc::new),
            rep: Some(Arc::new(rep)),
            reach,
            child_order: None,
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
    fn for_entries_with(&self, mut sink: impl EntrySink) {
        let def = self.def.as_deref().expect("filtered entries");
        if self.aligned {
            for (i, &d) in def.iter().enumerate() {
                sink.visit(i, (d == REACHED).then_some(i));
            }
        } else if let Some(reach) = self.reach() {
            let chunks = BitChunks::new(reach.bytes(), reach.offset(), reach.len());
            let mut iter = chunks.iter();
            let rem_len = chunks.remainder_len();
            let rem = if rem_len == 0 {
                0
            } else {
                chunks.remainder_bits() & ((1u64 << rem_len) - 1)
            };
            let mut done_rem = false;
            let mut word = 0u64;
            let mut base = 0usize.wrapping_sub(64);
            for (i, &d) in def.iter().enumerate() {
                let slot = (d == REACHED).then(|| {
                    next_set_bit(&mut iter, rem, &mut done_rem, &mut word, &mut base)
                        .expect("reached slot")
                });
                sink.visit(i, slot);
            }
        } else {
            let mut slot = 0usize;
            for (i, &d) in def.iter().enumerate() {
                let cur = if d == REACHED {
                    let s = slot;
                    slot += 1;
                    Some(s)
                } else {
                    None
                };
                sink.visit(i, cur);
            }
        }
    }

    #[inline(always)]
    fn for_entries(&self, mut f: impl FnMut(usize, Option<usize>)) {
        let Ok(()) = self.try_for_entries::<std::convert::Infallible>(|i, slot| {
            f(i, slot);
            Ok(())
        });
    }

    #[inline(always)]
    fn try_for_entries<E>(
        &self,
        mut f: impl FnMut(usize, Option<usize>) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let def = self.def.as_deref().expect("filtered entries");
        if self.aligned {
            for (i, &d) in def.iter().enumerate() {
                f(i, (d == REACHED).then_some(i))?;
            }
        } else if let Some(reach) = self.reach() {
            let chunks = BitChunks::new(reach.bytes(), reach.offset(), reach.len());
            let mut iter = chunks.iter();
            let rem_len = chunks.remainder_len();
            let rem = if rem_len == 0 {
                0
            } else {
                chunks.remainder_bits() & ((1u64 << rem_len) - 1)
            };
            let mut done_rem = false;
            let mut word = 0u64;
            let mut base = 0usize.wrapping_sub(64);
            for (i, &d) in def.iter().enumerate() {
                if d == REACHED {
                    let slot = next_set_bit(&mut iter, rem, &mut done_rem, &mut word, &mut base)
                        .expect("reached slot");
                    f(i, Some(slot))?;
                } else {
                    f(i, None)?;
                }
            }
            #[cfg(debug_assertions)]
            assert_eq!(
                next_set_bit(&mut iter, rem, &mut done_rem, &mut word, &mut base),
                None
            );
        } else {
            let mut slot = 0usize;
            for (i, &d) in def.iter().enumerate() {
                if d == REACHED {
                    f(i, Some(slot))?;
                    slot += 1;
                } else {
                    f(i, None)?;
                }
            }
            debug_assert_eq!(slot, self.len());
        }
        Ok(())
    }

    fn finalize_levels(
        mut self,
        expected: &IrField,
        valid: Option<BitSlice<'_>>,
        slot_count: usize,
    ) -> std::result::Result<Option<Arc<Levels>>, ShredError> {
        let nullable = expected.is_nullable();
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
        let levels = Levels::from_verified(
            Arc::unwrap_or_clone(self.def.expect("filled definition levels")),
            self.rep,
            max_def,
            self.rep_level,
            self.rows,
            self.layers,
            0,
        );
        debug_assert_spaced(&levels, valid, slot_count);
        Ok(Some(Arc::new(levels)))
    }

    fn leaf<C: ColumnInput>(
        self,
        input: C,
        expected: &IrField,
    ) -> std::result::Result<WriteLeaf, ShredError> {
        let leaf_type = input.leaf_type()?;
        check_flat(&leaf_type)?;
        let data = if let Some(order) = self.child_order.as_deref() {
            let _ = self.window_validity(input.len(), None)?;
            let reach = self.reach();
            let selected = order
                .iter()
                .enumerate()
                .map(|(i, &slot)| {
                    if reach.is_some_and(|m| !m.is_valid(i)) {
                        Ok(None)
                    } else {
                        value_row(input, slot as usize)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            projected(input, &selected)?
        } else {
            let raw_val = self.window_validity(input.len(), input.validity())?;
            let override_validity = if let Some(reach) = &self.reach {
                match raw_val.as_ref().map(SlotValidity::mask) {
                    Some(valid) => reach.intersect_mask(valid)?,
                    None => Some((**reach).clone()),
                }
            } else {
                None
            };
            normalize_window(input, self.start, self.len(), override_validity)?
        };
        let levels = self.finalize_levels(expected, data.validity(), data.len())?;
        Ok(WriteLeaf::new(data, leaf_type, levels))
    }
}

fn read_list_range<O: Offset + Scalar>(
    offsets: &[u8],
    col_offset: usize,
    row: usize,
    child_len: usize,
) -> Result<std::ops::Range<usize>> {
    let at = col_offset
        .checked_add(row)
        .ok_or_else(|| invalid("list offset overflow"))?;
    let pair = typed_slice::<O>(offsets, at, 2)?;
    let start = pair[0]
        .try_as_usize()
        .ok_or_else(|| invalid("valid list offset"))?;
    let end = pair[1]
        .try_as_usize()
        .filter(|&end| start <= end && end <= child_len)
        .ok_or_else(|| invalid("child range within the list values"))?;
    Ok(start..end)
}

fn read_list_view_range<O: Offset + Scalar>(
    offsets: &[u8],
    sizes: &[u8],
    col_offset: usize,
    row: usize,
    child_len: usize,
) -> Result<std::ops::Range<usize>> {
    let at = col_offset
        .checked_add(row)
        .ok_or_else(|| invalid("list offset overflow"))?;
    let raw_o = typed_slice::<O>(offsets, at, 1)?[0];
    let raw_s = typed_slice::<O>(sizes, at, 1)?[0];
    let start = raw_o
        .try_as_usize()
        .ok_or_else(|| invalid("valid list offset"))?;
    let end = raw_o
        .checked_add(raw_s)
        .and_then(Offset::try_as_usize)
        .filter(|&end| start <= end && end <= child_len)
        .ok_or_else(|| invalid("child range within the list values"))?;
    Ok(start..end)
}

fn read_fixed_range(
    col_offset: usize,
    row: usize,
    size: usize,
    child_len: usize,
) -> Result<std::ops::Range<usize>> {
    let at = col_offset
        .checked_add(row)
        .ok_or_else(|| invalid("fixed list offset overflow"))?;
    let start = at
        .checked_mul(size)
        .ok_or_else(|| invalid("fixed list offset overflow"))?;
    let end = at
        .checked_add(1)
        .and_then(|next| next.checked_mul(size))
        .filter(|&end| end <= child_len)
        .ok_or_else(|| invalid("child range within the list values"))?;
    Ok(start..end)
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

fn spread_bits(bits: BitSlice<'_>, levels: [u8; 2]) -> Vec<u8> {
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

fn fill_aligned(def: &mut [u8], bits: BitSlice<'_>, levels: [u8; 2]) {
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

#[cfg(test)]
fn fill_dense_reached(def: &mut [u8], bits: BitSlice<'_>, levels: [u8; 2]) {
    par1_kernel::levels::fill_reached_levels(def, REACHED, None, bits, levels);
}

trait EntrySink {
    fn visit(&mut self, entry: usize, slot: Option<usize>);
}

#[inline(always)]
fn for_word_bits(bits: BitSlice<'_>, mut f: impl FnMut(usize, u64, usize)) {
    let chunks = BitChunks::new(bits.bytes(), bits.offset(), bits.len());
    let mut base = 0usize;
    for word in chunks {
        f(base, word, 64);
        base += 64;
    }
    let rem = chunks.remainder_len();
    if rem > 0 {
        let mask = (1u64 << rem) - 1;
        f(base, chunks.remainder_bits() & mask, rem);
    }
}

#[inline(always)]
fn next_set_bit(
    iter: &mut impl Iterator<Item = u64>,
    rem: u64,
    done_rem: &mut bool,
    word: &mut u64,
    base: &mut usize,
) -> Option<usize> {
    while *word == 0 {
        if let Some(w) = iter.next() {
            *word = w;
            *base = base.wrapping_add(64);
        } else if !*done_rem {
            *done_rem = true;
            *word = rem;
            *base = base.wrapping_add(64);
        } else {
            return None;
        }
    }
    let tz = word.trailing_zeros() as usize;
    *word &= *word - 1;
    Some(*base + tz)
}

fn bitmap_loss(reach: Option<BitSlice<'_>>, valid: BitSlice<'_>) -> usize {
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

fn debug_assert_spaced(levels: &Levels, mask: Option<BitSlice<'_>>, slots: usize) {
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
    sink: &mut LeafSink<'_>,
) -> Result<()> {
    visit(input, expected, false, Frontier::root(rows), sink)
}

fn visit<C: ColumnInput>(
    input: C,
    expected: &IrField,
    entries: bool,
    mut frontier: Frontier,
    sink: &mut LeafSink<'_>,
) -> Result<()> {
    macro_rules! or_defer {
        ($expr:expr) => {
            match $expr {
                Ok(v) => v,
                Err(err) => return sink.handle_error(expected, err),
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
                    visit(input.child(i), field, false, frontier.clone(), sink)?;
                }
                visit(
                    input.child(init_fields.len()),
                    last_field,
                    false,
                    frontier,
                    sink,
                )?;
            }
        }
        (D::List(e_child), InputKind::List32 { offsets, child }) => {
            let child_frontier = or_defer!(frontier.list::<C, i32>(
                input,
                expected,
                child.len(),
                offsets,
                ListOffsets::I32,
            ));
            visit(child, e_child, false, child_frontier, sink)?;
        }
        (D::Map(map), InputKind::List32 { offsets, child }) => {
            let child_frontier = or_defer!(frontier.list::<C, i32>(
                input,
                expected,
                child.len(),
                offsets,
                ListOffsets::I32,
            ));
            let entries = map.entries_field();
            visit(child, &entries, true, child_frontier, sink)?;
        }
        (D::LargeList(e_child), InputKind::List64 { offsets, child }) => {
            let child_frontier = or_defer!(frontier.list::<C, i64>(
                input,
                expected,
                child.len(),
                offsets,
                ListOffsets::I64,
            ));
            visit(child, e_child, false, child_frontier, sink)?;
        }
        (
            D::ListView(e_child),
            InputKind::ListView32 {
                offsets,
                sizes,
                child,
            },
        ) => {
            let child_frontier = or_defer!(frontier.list_view::<C, i32>(
                input,
                expected,
                child.len(),
                offsets,
                sizes
            ));
            visit(child, e_child, false, child_frontier, sink)?;
        }
        (
            D::LargeListView(e_child),
            InputKind::ListView64 {
                offsets,
                sizes,
                child,
            },
        ) => {
            let child_frontier = or_defer!(frontier.list_view::<C, i64>(
                input,
                expected,
                child.len(),
                offsets,
                sizes
            ));
            visit(child, e_child, false, child_frontier, sink)?;
        }
        (D::FixedSizeList(e_child, expected_size), InputKind::FixedList { size, child })
            if *expected_size == size =>
        {
            let child_frontier = or_defer!(frontier.fixed_list(
                input.offset(),
                input.len(),
                input.validity(),
                expected,
                child.len(),
                size as usize,
            ));
            visit(child, e_child, false, child_frontier, sink)?;
        }
        _ => match frontier.leaf(input, expected) {
            Ok(leaf) => sink.push_leaf(leaf),
            Err(err) => return sink.handle_error(expected, err),
        },
    }
    Ok(())
}
