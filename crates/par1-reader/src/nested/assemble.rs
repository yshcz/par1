//! The assembly of a nested field's array from the levels and values of its
//! leaves: each node reads its slots, validity and offsets from the levels
//! of the first leaf below it, checks that every other leaf below it gives
//! the same, and builds its array over its children's.
//!
//! Only a nullable node (an optional Parquet field) has a validity, from its
//! own definition level. A node that is not nullable has none: its slots
//! under a null struct above hold the default value (zero, empty) or an
//! empty list, and those a null fixed-size list above is padded with too.
//! The arrays are valid for the checked constructors.

use par1_ir::bit::BitChunks;
use par1_ir::column::{IrBuf, IrColumn};
use par1_ir::schema::{IrField, IrType};
use par1_ir::{ListViewRanges, Offsets, Validity};

use crate::transform::gather::{Span, gather};
use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBuilder;
use par1_kernel::levels::nested::{ListLevels, SlotLevels, count_slots, list_offsets, slot_bits};

use super::leaf::{LeafBatch, LeafLevels};
use super::{ListLayout, NestedLeafPlan, Node, NodeKind};

/// The buffers of the checks of the leaves after the first, reused from
/// batch to batch, and the limit on the padding of fixed-size lists.
#[derive(Debug)]
pub(super) struct Scratch {
    bits: BitBuilder,
    offsets: Vec<i32>,
    large_offsets: Vec<i64>,
    /// The most estimated bytes the null elements that pad the null lists of a
    /// fixed-size list may take: the limit on one row, which bounds a planned
    /// batch.
    max_padding: u64,
}

impl Scratch {
    pub(super) fn new(max_padding: u64) -> Self {
        Self {
            bits: BitBuilder::new(0),
            offsets: Vec::new(),
            large_offsets: Vec::new(),
            max_padding,
        }
    }

    fn bits(&mut self) -> &mut BitBuilder {
        self.bits.truncate(0);
        &mut self.bits
    }

    /// Frees the buffers that hold room for more than `max_bytes`.
    pub(super) fn release(&mut self, max_bytes: usize) {
        if self.bits.capacity() / 8 > max_bytes {
            self.bits = BitBuilder::new(0);
        }
        if self.offsets.capacity() * 4 > max_bytes {
            self.offsets = Vec::new();
        }
        if self.large_offsets.capacity() * 8 > max_bytes {
            self.large_offsets = Vec::new();
        }
    }
}

/// The offsets of a list array: `i32` or `i64`.
trait Offset: par1_ir::Offset {
    /// The offsets and validity of the checks of `scratch`.
    fn scratch(scratch: &mut Scratch) -> (&mut Vec<Self>, &mut BitBuilder);
}

impl Offset for i32 {
    fn scratch(scratch: &mut Scratch) -> (&mut Vec<Self>, &mut BitBuilder) {
        scratch.bits.truncate(0);
        (&mut scratch.offsets, &mut scratch.bits)
    }
}

impl Offset for i64 {
    fn scratch(scratch: &mut Scratch) -> (&mut Vec<Self>, &mut BitBuilder) {
        scratch.bits.truncate(0);
        (&mut scratch.large_offsets, &mut scratch.bits)
    }
}

/// The levels of `levels` that make the slots of `node` (see
/// [`SlotLevels`]).
fn slot_levels<'a>(node: &Node, leaf: &NestedLeafPlan, levels: &LeafLevels<'a>) -> SlotLevels<'a> {
    SlotLevels {
        len: levels.len,
        def: levels.def(),
        // Every level of a leaf without lists below the node is at most its
        // slot repetition level
        rep: levels
            .rep()
            .filter(|_| leaf.shape.max_rep() > node.slot_rep),
        slot_def: node.slot_def,
        slot_rep: node.slot_rep,
    }
}

fn disagree(node: &Node, what: &str) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "The leaves of field {:?} disagree on its {what}",
        node.field.name()
    ))
}

/// Whether the first `len` bits of `a` and `b` are equal.
fn same_bits(a: &[u8], b: &[u8], len: usize) -> bool {
    let (x, y) = (BitChunks::new(a, 0, len), BitChunks::new(b, 0, len));
    x.iter().eq(y.iter()) && x.remainder_bits() == y.remainder_bits()
}

/// Whether the first `len` bits of `bits` are all set.
fn all_bits_set(bits: &[u8], len: usize) -> bool {
    let chunks = BitChunks::new(bits, 0, len);
    chunks.iter().all(|w| w == u64::MAX)
        && chunks.remainder_bits() == ((1u64 << chunks.remainder_len()) - 1)
}

/// Whether the levels `a` and `b` are the same once capped: of one length,
/// the definition levels equal up to `def_cap` (a level of `None` stands
/// for the maximum, above it), and the repetition levels up to `rep_cap`,
/// or both without. A kernel whose result depends on the levels only
/// through their capped values gives the same for both.
fn same_capped(a: &SlotLevels<'_>, b: &SlotLevels<'_>, def_cap: u8, rep_cap: u8) -> bool {
    let len = a.len;
    let fits = |l: Option<&[u8]>| l.is_none_or(|l| l.len() == len);
    if b.len != len || ![a.def, b.def, a.rep, b.rep].into_iter().all(fits) {
        return false;
    }
    let defs = match (a.def, b.def) {
        (None, None) => true,
        (Some(x), Some(y)) => capped_eq(x, y, def_cap),
        (Some(x), None) | (None, Some(x)) => at_least(x, def_cap),
    };
    defs && match (a.rep, b.rep) {
        (None, None) => true,
        (Some(x), Some(y)) => capped_eq(x, y, rep_cap),
        _ => false,
    }
}

/// Whether `x` and `y`, of one length, are equal once capped at `cap`.
fn capped_eq(x: &[u8], y: &[u8], cap: u8) -> bool {
    let (xc, xr) = x.as_chunks::<64>();
    let (yc, yr) = y.as_chunks::<64>();
    let differ = |x: &[u8], y: &[u8]| {
        x.iter()
            .zip(y)
            .fold(0u8, |acc, (&a, &b)| acc | (a.min(cap) ^ b.min(cap)))
            != 0
    };
    !xc.iter().zip(yc).any(|(x, y)| differ(x, y)) && !differ(xr, yr)
}

/// Whether every level of `x` is at least `cap`.
fn at_least(x: &[u8], cap: u8) -> bool {
    let (chunks, rest) = x.as_chunks::<64>();
    let below = |x: &[u8]| x.iter().fold(false, |acc, &a| acc | (a < cap));
    !chunks.iter().any(|c| below(c)) && !below(rest)
}

/// The validity of `bits` (of `len` slots), `None` without a null.
fn nulls(bits: BitBuilder) -> Option<Validity> {
    Validity::from_bit_buf(bits.finish_bit_buf())
}

/// The leaves of `node` and their levels: the first, and the others.
#[expect(
    clippy::type_complexity,
    reason = "a pair and an iterator of the same pairs"
)]
fn leaves_of<'a, 'b>(
    node: &Node,
    leaves: &'a [NestedLeafPlan],
    levels: &'a [LeafLevels<'b>],
) -> Result<(
    (&'a NestedLeafPlan, &'a LeafLevels<'b>),
    impl Iterator<Item = (&'a NestedLeafPlan, &'a LeafLevels<'b>)>,
)> {
    let range = node.leaves.clone();
    match (leaves.get(range.clone()), levels.get(range)) {
        (Some([leaf, rest @ ..]), Some([batch, others @ ..])) => {
            Ok(((leaf, batch), rest.iter().zip(others)))
        }
        _ => Err(ParquetError::general_fmt(format_args!(
            "The field {:?} has no leaf",
            node.field.name()
        ))),
    }
}

/// The array of `node`, for the slots of `levels` (one per entry of
/// `leaves`), taking the leaves' arrays from `batches`.
pub(super) fn assemble(
    node: &Node,
    leaves: &[NestedLeafPlan],
    levels: &[LeafLevels<'_>],
    batches: &mut [LeafBatch],
    scratch: &mut Scratch,
) -> Result<IrColumn> {
    match &node.kind {
        NodeKind::Leaf(index) => batches
            .get_mut(*index)
            .and_then(|b| b.values.take())
            .ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "The leaf {:?} has no array",
                    node.field.name()
                ))
            }),
        NodeKind::Struct { children } => {
            let IrType::Struct(fields) = node.field.data_type() else {
                return Err(disagree(node, "type"));
            };
            let nulls = match node.nullable {
                true => struct_validity(node, leaves, levels, scratch)?,
                false => None,
            };
            let children = children
                .iter()
                .map(|c| assemble(c, leaves, levels, batches, scratch))
                .collect::<Result<Vec<_>>>()?;
            let len = children.first().map_or(0, IrColumn::len);
            if children.iter().any(|child| child.len() != len) || children.len() != fields.len() {
                return Err(disagree(node, "struct child lengths"));
            }
            Ok(IrColumn::from_struct(children, 0, len, nulls)?)
        }
        NodeKind::List {
            layout,
            element,
            pad,
        } => list_array(
            node, layout, element, *pad, leaves, levels, batches, scratch,
        ),
        NodeKind::Map { key, value } => {
            let (offsets, validity) = lists::<i32>(node, leaves, levels, scratch)?;
            let keys = assemble(key, leaves, levels, batches, scratch)?;
            let values = assemble(value, leaves, levels, batches, scratch)?;
            if keys.null_count() > 0 {
                return Err(ParquetError::general_fmt(format_args!(
                    "The map {:?} has a null key",
                    node.field.name()
                )));
            }
            let IrType::Map(_) = node.field.data_type() else {
                return Err(disagree(node, "type"));
            };
            if keys.len() != values.len() {
                return Err(disagree(node, "map entry lengths"));
            }
            let entries_len = keys.len();
            let entries = IrColumn::from_struct(vec![keys, values], 0, entries_len, None)?;
            check_elements(node, &offsets, &entries)?;
            let len = offsets.len() - 1;
            let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, len)?;
            Ok(IrColumn::from_list(offsets, entries, validity)?)
        }
    }
}

/// The validity of the struct `node` from its first leaf, after checking
/// that the others give the same.
fn struct_validity(
    node: &Node,
    leaves: &[NestedLeafPlan],
    levels: &[LeafLevels<'_>],
    scratch: &mut Scratch,
) -> Result<Option<Validity>> {
    let ((leaf, batch), others) = leaves_of(node, leaves, levels)?;
    let first = slot_levels(node, leaf, batch);
    if first.def.is_none() {
        let mut first_slots: Option<usize> = None;
        for (leaf, batch) in others {
            let levels = slot_levels(node, leaf, batch);
            if same_capped(&first, &levels, node.def, node.slot_rep.saturating_add(1)) {
                continue;
            }
            let slots = match first_slots {
                Some(n) => n,
                None => *first_slots.insert(count_slots(&first)?),
            };
            let (n, s) = if levels.def.is_none() {
                let n = count_slots(&levels)?;
                (n, n)
            } else {
                let other = scratch.bits();
                slot_bits(&levels, node.def, other)?
            };
            if n != slots || s != slots {
                return Err(disagree(node, "validity"));
            }
        }
        return Ok(None);
    }
    let mut bits = BitBuilder::new(0);
    let (slots, set) = slot_bits(&first, node.def, &mut bits)?;
    for (leaf, batch) in others {
        let levels = slot_levels(node, leaf, batch);
        // The validity is a function of the levels capped at the struct's
        // definition level and one past its slot repetition level
        if same_capped(&first, &levels, node.def, node.slot_rep.saturating_add(1)) {
            continue;
        }
        let other = scratch.bits();
        let (n, s) = slot_bits(&levels, node.def, other)?;
        if n != slots || s != set || !same_bits(bits.as_slice(), other.as_slice(), slots) {
            return Err(disagree(node, "validity"));
        }
    }
    Ok(match set == slots {
        true => None,
        false => nulls(bits),
    })
}

/// The offsets (from 0) and, if it is nullable, the validity of the lists
/// (or maps) of `node` from its first leaf, after checking that the others
/// give the same.
fn lists<O: Offset>(
    node: &Node,
    leaves: &[NestedLeafPlan],
    levels: &[LeafLevels<'_>],
    scratch: &mut Scratch,
) -> Result<(Vec<O>, Option<Validity>)> {
    let list = ListLevels {
        slot_def: node.slot_def,
        elem_def: node.def,
        rep: node.rep,
    };
    let ((_, batch), others) = leaves_of(node, leaves, levels)?;
    let initial_cap = if batch.len <= 16_384 {
        batch.len + 1
    } else {
        1
    };
    let mut offsets = Vec::with_capacity(initial_cap);
    offsets.push(O::ZERO);
    let mut validity = BitBuilder::new(0);
    let nullable = node.nullable;
    let first_all_valid = batch.def().is_none();
    let lists = list_offsets(
        batch.def(),
        batch.rep,
        list,
        (nullable && !first_all_valid).then_some(&mut validity),
        &mut offsets,
    )?;
    let first = SlotLevels {
        len: batch.len,
        def: batch.def(),
        rep: Some(batch.rep),
        slot_def: 0,
        slot_rep: 0,
    };
    for (_, batch) in others {
        // The offsets and validity are a function of the levels capped at
        // the element level and one past the elements' repetition level
        let levels = SlotLevels {
            len: batch.len,
            def: batch.def(),
            rep: Some(batch.rep),
            ..first
        };
        if same_capped(&first, &levels, node.def, node.rep.saturating_add(1)) {
            continue;
        }
        let other_all_valid = batch.def().is_none();
        let (other, bits) = O::scratch(scratch);
        other.clear();
        other.push(O::ZERO);
        list_offsets(
            batch.def(),
            batch.rep,
            list,
            (nullable && !other_all_valid).then_some(&mut *bits),
            other,
        )?;
        if *other != offsets {
            return Err(disagree(node, "list lengths"));
        }
        if nullable {
            let agree = match (first_all_valid, other_all_valid) {
                (true, true) => true,
                (true, false) => all_bits_set(bits.as_slice(), lists),
                (false, true) => all_bits_set(validity.as_slice(), lists),
                (false, false) => same_bits(validity.as_slice(), bits.as_slice(), lists),
            };
            if !agree {
                return Err(disagree(node, "validity"));
            }
        }
    }
    Ok((
        offsets,
        if first_all_valid {
            None
        } else {
            nulls(validity)
        },
    ))
}

/// Checks that the lists of `offsets` hold exactly the elements of `values`.
fn check_elements<O: Offset>(node: &Node, offsets: &[O], values: &IrColumn) -> Result<()> {
    let elements = offsets.last().copied().map_or(0, par1_ir::Offset::as_usize);
    if elements != values.len() {
        return Err(ParquetError::general_fmt(format_args!(
            "The lists of field {:?} hold {elements} elements, their leaves {}",
            node.field.name(),
            values.len()
        )));
    }
    Ok(())
}

/// The list array of `layout` of the list node `node` of `element`, whose
/// null lists `pad` estimated bytes each if it is a fixed-size list; the
/// offsets come out of the levels in the width of the array.
#[expect(
    clippy::too_many_arguments,
    reason = "the node, its levels and batches, and the scratch"
)]
fn list_array(
    node: &Node,
    layout: &ListLayout,
    element: &Node,
    pad: u64,
    leaves: &[NestedLeafPlan],
    levels: &[LeafLevels<'_>],
    batches: &mut [LeafBatch],
    scratch: &mut Scratch,
) -> Result<IrColumn> {
    if node.field.data_type().list_element().is_none() {
        return Err(disagree(node, "type"));
    }
    macro_rules! build {
        ($o:ty, $view:expr, $from_list:ident, $from_view:ident) => {{
            let (offsets, nulls) = lists::<$o>(node, leaves, levels, scratch)?;
            let values = assemble(element, leaves, levels, batches, scratch)?;
            check_elements(node, &offsets, &values)?;
            let len = offsets.len() - 1;
            if $view {
                let mut sizes = Vec::new();
                sizes
                    .try_reserve_exact(len)
                    .map_err(|e| ParquetError::general(e.to_string()))?;
                sizes.extend(offsets.windows(2).map(|w| w[1] - w[0]));
                let mut trimmed = offsets;
                trimmed.pop();
                let ranges = ListViewRanges::try_new(
                    IrBuf::from_vec(trimmed),
                    IrBuf::from_vec(sizes),
                    0,
                    len,
                    values.len(),
                )?;
                Ok(IrColumn::$from_view(ranges, values, nulls)?)
            } else {
                let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, len)?;
                Ok(IrColumn::$from_list(offsets, values, nulls)?)
            }
        }};
    }
    match layout {
        ListLayout::List => build!(i32, false, from_list, from_list_view),
        ListLayout::LargeList => build!(i64, false, from_large_list, from_large_list_view),
        ListLayout::ListView => build!(i32, true, from_list, from_list_view),
        ListLayout::LargeListView => build!(i64, true, from_large_list, from_large_list_view),
        ListLayout::FixedSizeList(size) => {
            let (offsets, nulls) = lists::<i32>(node, leaves, levels, scratch)?;
            let values = assemble(element, leaves, levels, batches, scratch)?;
            check_elements(node, &offsets, &values)?;
            let fixed = Fixed {
                size: *size,
                pad,
                max_padding: scratch.max_padding,
            };
            fixed_size_list(
                node, element, fixed, &offsets, nulls, values, leaves, levels,
            )
        }
    }
}

/// The size of a fixed-size list, the estimated bytes each null list of it is
/// padded with, and the most all of those may take.
struct Fixed {
    size: u32,
    pad: u64,
    max_padding: u64,
}

/// The fixed-size lists of `fixed.size` of the lists `offsets` of `values`
/// (of the node `element`): every non-null list must have `size` elements
/// (including non-null empty lists when `size > 0`, which fail as misaligned),
/// while null lists (and slots masked by a null ancestor struct) get `size`
/// null elements, or elements of the default value if the element is not
/// nullable.
///
/// The padding is bounded before anything is allocated for it: its
/// estimate must be within the limit on one row, which a planned batch,
/// whose estimate counts it, never passes.
#[expect(
    clippy::too_many_arguments,
    reason = "node, element, padding config, offsets/nulls/values, and leaf levels"
)]
fn fixed_size_list(
    node: &Node,
    element: &Node,
    fixed: Fixed,
    offsets: &[i32],
    nulls: Option<Validity>,
    values: IrColumn,
    leaves: &[NestedLeafPlan],
    levels: &[LeafLevels<'_>],
) -> Result<IrColumn> {
    if node.field.data_type().list_element().is_none() {
        return Err(disagree(node, "type"));
    }
    let size = fixed.size;
    let size_i32 = i32::try_from(size).map_err(|_| {
        ParquetError::general_fmt(format_args!(
            "Fixed-size list {:?} size {size} exceeds i32::MAX",
            node.field.name()
        ))
    })?;
    let misaligned = |len: i32| {
        ParquetError::general_fmt(format_args!(
            "A list of field {:?} has {len} elements, not {size}",
            node.field.name()
        ))
    };
    let mut padded = 0usize;
    for (i, w) in offsets.windows(2).enumerate() {
        // Ascending offsets: no overflow
        match w[1] - w[0] {
            l if l == size_i32 => {}
            0 => {
                // `size > 0` here because `size == 0` matched `l == size_i32`.
                if let Some(nulls) = nulls.as_ref() {
                    if nulls.is_valid(i) {
                        return Err(misaligned(0));
                    }
                } else if node.nullable || node.def <= node.slot_def + 1 {
                    return Err(misaligned(0));
                }
                padded += 1;
            }
            l => return Err(misaligned(l)),
        }
    }
    let lists = offsets.len() - 1;
    let size_len = size as usize;
    if padded == 0 {
        return Ok(IrColumn::from_fixed_list(size, values, 0, lists, nulls)?);
    }

    // A required FixedSizeList under an optional struct has `nulls == None`
    // even for slots masked by a null ancestor struct (`d < node.def - 1`);
    // distinguish those from present empty lists (`d == node.def - 1`).
    if !node.nullable && node.def > node.slot_def + 1 {
        let ((_, batch), _) = leaves_of(node, leaves, levels)?;
        let present_def = node.def - 1;
        let has_empty = match batch.def() {
            None => true,
            Some(def) => def
                .iter()
                .zip(batch.rep)
                .any(|(&d, &r)| d == present_def && r < node.rep),
        };
        if has_empty {
            return Err(misaligned(0));
        }
    }

    let bytes = (padded as u64).checked_mul(fixed.pad);
    if bytes.is_none_or(|b| b > fixed.max_padding) {
        return Err(ParquetError::general_fmt(format_args!(
            "The {padded} null lists of the fixed-size list {:?} of size {size} are \
             padded with an estimated {} bytes or more of null elements, past the limit of {} \
             bytes on one row",
            node.field.name(),
            bytes.unwrap_or(u64::MAX),
            fixed.max_padding
        )));
    }
    lists.checked_mul(size_len).ok_or_else(|| misaligned(0))?;
    let values_ref = &values;
    let mut spans: Vec<Span<'_>> = Vec::new();
    for w in offsets.windows(2) {
        let (start, end) = (w[0] as usize, w[1] as usize);
        let source = (start != end).then_some((values_ref, start));
        if let Some(last) = spans.last_mut()
            && match (last.source, source) {
                (None, None) => true,
                (Some((_, previous)), Some((_, start))) => previous + last.len == start,
                _ => false,
            }
        {
            last.len += size_len;
        } else {
            spans
                .try_reserve(1)
                .map_err(|e| ParquetError::general(e.to_string()))?;
            spans.push(Span {
                source,
                len: size_len,
            });
        }
    }
    let field = padding_field(element);
    let child = gather(field.data_type(), field.is_nullable(), &spans)?;
    Ok(IrColumn::from_fixed_list(size, child, 0, lists, nulls)?)
}

/// Required storage nodes get valid defaults, even if the requested schema
/// relaxes their nullability. Padding does not create elements of a variable list.
fn padding_field(node: &Node) -> IrField {
    let data_type = match &node.kind {
        NodeKind::Struct { children } => {
            IrType::Struct(children.iter().map(padding_field).collect())
        }
        NodeKind::List {
            layout: ListLayout::FixedSizeList(size),
            element,
            ..
        } => IrType::FixedSizeList(Box::new(padding_field(element)), *size),
        _ => node.field.data_type().clone(),
    };
    IrField::new(node.field.name(), data_type, node.nullable)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;

    /// Levels the shortcut of the checks between leaves calls the same
    /// give the same slot validity and list offsets, and it calls levels
    /// that differ once capped different.
    #[test]
    fn capped_levels_that_match_give_the_same_slots_and_lists() {
        let mut rng = StdRng::seed_from_u64(11);
        let mut same = 0;
        for _ in 0..3000 {
            let n = rng.random_range(0..200);
            let def: Vec<u8> = (0..n).map(|_| rng.random_range(0..5)).collect();
            let rep: Vec<u8> = (0..n).map(|_| rng.random_range(0..3)).collect();
            // The other leaf: the same levels, some changed, some raised
            // above the caps
            let mut def2 = def.clone();
            let mut rep2 = rep.clone();
            for _ in 0..rng.random_range(0..3) {
                if n > 0 {
                    let i = rng.random_range(0..n);
                    match rng.random_range(0..4) {
                        0 => def2[i] = rng.random_range(0..5),
                        1 => rep2[i] = rng.random_range(0..3),
                        2 => def2[i] = def2[i].max(rng.random_range(0..8)),
                        _ => rep2[i] = rep2[i].max(rng.random_range(0..5)),
                    }
                }
            }
            let (slot_def, def_cap) = (rng.random_range(0..3), rng.random_range(2..5));
            let (slot_rep, list_rep) = (rng.random_range(0..2), rng.random_range(1..3));
            fn pick(l: &[u8], none: bool) -> Option<&[u8]> {
                (!none).then_some(l)
            }
            let (none_a, none_b) = (rng.random_bool(0.1), rng.random_bool(0.1));
            let a = SlotLevels {
                len: n,
                def: pick(&def, none_a),
                rep: Some(&rep),
                slot_def,
                slot_rep,
            };
            let b = SlotLevels {
                def: pick(&def2, none_b),
                rep: Some(&rep2),
                ..a
            };

            // Struct validity, capped at its level and one past its slot
            // repetition level
            if same_capped(&a, &b, def_cap, slot_rep + 1) {
                same += 1;
                let (mut x, mut y) = (BitBuilder::new(0), BitBuilder::new(0));
                let rx = slot_bits(&a, def_cap, &mut x).unwrap();
                let ry = slot_bits(&b, def_cap, &mut y).unwrap();
                assert_eq!(rx, ry);
                assert_eq!(x.finish(), y.finish());
            }
            // List offsets, capped at the element level and one past the
            // elements' repetition level
            let list = ListLevels {
                slot_def,
                elem_def: def_cap,
                rep: list_rep,
            };
            if same_capped(&a, &b, def_cap, list_rep + 1) {
                let (mut ox, mut oy) = (vec![0i32], vec![0i32]);
                let (mut x, mut y) = (BitBuilder::new(0), BitBuilder::new(0));
                list_offsets(a.def, &rep, list, Some(&mut x), &mut ox).unwrap();
                list_offsets(b.def, &rep2, list, Some(&mut y), &mut oy).unwrap();
                assert_eq!(ox, oy);
                assert_eq!(x.finish(), y.finish());
            }
            // Levels that differ below the caps are never the same
            let differ = (0..n).any(|i| {
                let d = |l: Option<&[u8]>| l.map_or(def_cap, |l| l[i].min(def_cap));
                d(a.def) != d(b.def) || rep[i].min(list_rep + 1) != rep2[i].min(list_rep + 1)
            });
            if differ {
                assert!(!same_capped(&a, &b, def_cap, list_rep + 1));
            }
        }
        assert!(same > 100, "{same}");
    }

    #[test]
    fn all_valid_short_circuits_detect_sibling_disagreements() {
        use super::super::leaf::{LeafShape, LevelCost};

        let make_leaf = |max_def: u8, list_defs: Vec<u8>| NestedLeafPlan {
            column: 0,
            data_type: IrType::Int32,
            shape: LeafShape {
                max_def,
                list_defs: list_defs.clone(),
                nullable: true,
                cost: LevelCost {
                    base: 0,
                    by_def: vec![0; usize::from(max_def) + 1],
                    by_rep: vec![0; list_defs.len() + 1],
                    value: 0,
                    value_scale: 8,
                    weight: 4,
                },
                tables: None,
            },
        };

        // Struct node at def=1, slot_def=0, slot_rep=0 with two leaves (flat + repeated).
        let struct_node = Node {
            field: IrField::new("s", IrType::Struct(Box::new([])), true),
            def: 1,
            rep: 0,
            slot_def: 0,
            slot_rep: 0,
            nullable: true,
            leaves: 0..2,
            kind: NodeKind::Struct { children: vec![] },
        };
        let leaves = vec![make_leaf(2, vec![]), make_leaf(4, vec![3])];
        let mut scratch = Scratch::new(u64::MAX);

        // First leaf all-valid (def empty, at_max == len); second leaf has nulls at leaf level
        // only (def >= 1) and same 2 struct slots -> agrees, returns None.
        let rep1 = [0u8, 1, 0];
        let def_ok = [1u8, 4, 2];
        let levels_ok = vec![
            LeafLevels {
                def: &[],
                rep: &[],
                len: 2,
                at_max: 2,
            },
            LeafLevels {
                def: &def_ok,
                rep: &rep1,
                len: 3,
                at_max: 1,
            },
        ];
        assert!(
            struct_validity(&struct_node, &leaves, &levels_ok, &mut scratch)
                .unwrap()
                .is_none()
        );

        // Second leaf disagrees on struct validity (row 1 has def=0 < node.def=1) -> must error.
        let def_bad = [4u8, 4, 0];
        let levels_bad = vec![
            LeafLevels {
                def: &[],
                rep: &[],
                len: 2,
                at_max: 2,
            },
            LeafLevels {
                def: &def_bad,
                rep: &rep1,
                len: 3,
                at_max: 2,
            },
        ];
        assert!(struct_validity(&struct_node, &leaves, &levels_bad, &mut scratch).is_err());

        // List node at elem_def=2, slot_def=0, rep=1 with two repeated leaves.
        let list_node = Node {
            field: IrField::new(
                "l",
                IrType::List(Box::new(IrField::new("item", IrType::Int32, true))),
                true,
            ),
            def: 2,
            rep: 1,
            slot_def: 0,
            slot_rep: 0,
            nullable: true,
            leaves: 0..2,
            kind: NodeKind::List {
                layout: ListLayout::List,
                element: Box::new(Node {
                    field: IrField::new("item", IrType::Int32, true),
                    def: 3,
                    rep: 1,
                    slot_def: 2,
                    slot_rep: 1,
                    nullable: true,
                    leaves: 0..1,
                    kind: NodeKind::Leaf(0),
                }),
                pad: 0,
            },
        };
        let list_leaves = vec![make_leaf(3, vec![2]), make_leaf(3, vec![2])];
        let rep_l = [0u8, 1, 0];
        // First leaf all-valid; second has leaf-level null (def=2 == elem_def) -> agrees.
        let def_l_ok = [3u8, 2, 3];
        let list_ok = vec![
            LeafLevels {
                def: &[],
                rep: &rep_l,
                len: 3,
                at_max: 3,
            },
            LeafLevels {
                def: &def_l_ok,
                rep: &rep_l,
                len: 3,
                at_max: 2,
            },
        ];
        let (offs, validity) =
            lists::<i32>(&list_node, &list_leaves, &list_ok, &mut scratch).unwrap();
        assert_eq!(offs, vec![0, 2, 3]);
        assert!(validity.is_none());

        // First leaf all-valid; second marks row 1 as null list (def=0 < present=1) -> must error.
        let def_l_bad = [3u8, 3, 0];
        let list_bad = vec![
            LeafLevels {
                def: &[],
                rep: &rep_l,
                len: 3,
                at_max: 3,
            },
            LeafLevels {
                def: &def_l_bad,
                rep: &rep_l,
                len: 3,
                at_max: 2,
            },
        ];
        assert!(lists::<i32>(&list_node, &list_leaves, &list_bad, &mut scratch).is_err());

        // Symmetric: first has def_l_ok (leaf-null only), second is all-valid -> agrees.
        let list_sym = vec![
            LeafLevels {
                def: &def_l_ok,
                rep: &rep_l,
                len: 3,
                at_max: 2,
            },
            LeafLevels {
                def: &[],
                rep: &rep_l,
                len: 3,
                at_max: 3,
            },
        ];
        let (offs, validity) =
            lists::<i32>(&list_node, &list_leaves, &list_sym, &mut scratch).unwrap();
        assert_eq!(offs, vec![0, 2, 3]);
        assert!(validity.is_none());
    }
}
