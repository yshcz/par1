//! The assembly of a nested field's array from the levels and values of its
//! leaves: each node reads its slots, validity and offsets from the levels
//! of the first leaf below it, checks that every other leaf below it gives
//! the same, and builds its array over its children's.
//!
//! Only a nullable node (an optional Parquet field) has a validity, from its
//! own definition level. A node that is not nullable has none: its slots
//! under a null struct above hold the default value (zero, empty) or an
//! empty list, and those a null or empty fixed-size list above is padded
//! with too. The arrays are valid for the checked constructors.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericListArray, GenericListViewArray, MapArray,
    OffsetSizeTrait, StructArray, make_array,
};
use arrow_buffer::bit_chunk_iterator::BitChunks;
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_data::transform::MutableArrayData;
use arrow_schema::{ArrowError, DataType, FieldRef};
use par1_format::errors::{ParquetError, Result};
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::levels::nested::{ListLevels, SlotLevels, list_offsets, slot_bits};

use super::{ListLayout, NestedLeaf, Node, NodeKind};
use crate::column::{LeafBatch, LeafLevels};

/// The buffers of the checks of the leaves after the first, reused from
/// batch to batch, and the limit on the padding of fixed-size lists.
#[derive(Debug)]
pub(super) struct Scratch {
    bits: BitBufferBuilder,
    offsets: Vec<i32>,
    large_offsets: Vec<i64>,
    /// The most estimated bytes the null elements that pad the null and
    /// empty lists of a fixed-size list may take: the limit on one row,
    /// which bounds a planned batch.
    max_padding: u64,
}

impl Scratch {
    pub(super) fn new(max_padding: u64) -> Self {
        Self {
            bits: BitBufferBuilder::new(0),
            offsets: Vec::new(),
            large_offsets: Vec::new(),
            max_padding,
        }
    }

    fn bits(&mut self) -> &mut BitBufferBuilder {
        self.bits.truncate(0);
        &mut self.bits
    }

    /// Frees the buffers that hold room for more than `max_bytes`.
    pub(super) fn release(&mut self, max_bytes: usize) {
        if self.bits.capacity() / 8 > max_bytes {
            self.bits = BitBufferBuilder::new(0);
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
trait Offset: OffsetSizeTrait + par1_ir::Offset {
    /// The offsets and validity of the checks of `scratch`.
    fn scratch(scratch: &mut Scratch) -> (&mut Vec<Self>, &mut BitBufferBuilder);
}

impl Offset for i32 {
    fn scratch(scratch: &mut Scratch) -> (&mut Vec<Self>, &mut BitBufferBuilder) {
        scratch.bits.truncate(0);
        (&mut scratch.offsets, &mut scratch.bits)
    }
}

impl Offset for i64 {
    fn scratch(scratch: &mut Scratch) -> (&mut Vec<Self>, &mut BitBufferBuilder) {
        scratch.bits.truncate(0);
        (&mut scratch.large_offsets, &mut scratch.bits)
    }
}

/// The levels of `levels` that make the slots of `node` (see
/// [`SlotLevels`]).
fn slot_levels<'a>(node: &Node, leaf: &NestedLeaf, levels: &LeafLevels<'a>) -> SlotLevels<'a> {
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

fn arrow_error(node: &Node) -> impl Fn(ArrowError) -> ParquetError + '_ {
    move |e| {
        ParquetError::General(format!(
            "Cannot assemble the field {:?}: {e}",
            node.field.name()
        ))
    }
}

/// The error of leaves below `node` that disagree on its `what`.
fn disagree(node: &Node, what: &str) -> ParquetError {
    ParquetError::General(format!(
        "The leaves of field {:?} disagree on its {what}",
        node.field.name()
    ))
}

/// Whether the first `len` bits of `a` and `b` are equal.
fn same_bits(a: &[u8], b: &[u8], len: usize) -> bool {
    let (x, y) = (BitChunks::new(a, 0, len), BitChunks::new(b, 0, len));
    x.iter().eq(y.iter()) && x.remainder_bits() == y.remainder_bits()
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
fn nulls(bits: BitBufferBuilder) -> Option<NullBuffer> {
    let (bytes, len) = bits.finish();
    let bits = BooleanBuffer::new(Buffer::from_vec(bytes), 0, len);
    Some(NullBuffer::new(bits)).filter(|n| n.null_count() > 0)
}

/// The leaves of `node` and their levels: the first, and the others.
#[expect(
    clippy::type_complexity,
    reason = "a pair and an iterator of the same pairs"
)]
fn leaves_of<'a, 'b>(
    node: &Node,
    leaves: &'a [NestedLeaf],
    levels: &'a [LeafLevels<'b>],
) -> Result<(
    (&'a NestedLeaf, &'a LeafLevels<'b>),
    impl Iterator<Item = (&'a NestedLeaf, &'a LeafLevels<'b>)>,
)> {
    let range = node.leaves.clone();
    match (leaves.get(range.clone()), levels.get(range)) {
        (Some([leaf, rest @ ..]), Some([batch, others @ ..])) => {
            Ok(((leaf, batch), rest.iter().zip(others)))
        }
        _ => Err(ParquetError::General(format!(
            "The field {:?} has no leaf",
            node.field.name()
        ))),
    }
}

/// The array of `node`, for the slots of `levels` (one per entry of
/// `leaves`), taking the leaves' arrays from `batches`.
pub(super) fn assemble(
    node: &Node,
    leaves: &[NestedLeaf],
    levels: &[LeafLevels<'_>],
    batches: &mut [LeafBatch],
    scratch: &mut Scratch,
) -> Result<ArrayRef> {
    match &node.kind {
        NodeKind::Leaf(i) => batches
            .get_mut(*i)
            .and_then(|b| b.values.take())
            .ok_or_else(|| {
                ParquetError::General(format!("The leaf {:?} has no array", node.field.name()))
            }),
        NodeKind::Struct { fields, children } => {
            let nulls = match node.nullable {
                true => struct_validity(node, leaves, levels, scratch)?,
                false => None,
            };
            let children = children
                .iter()
                .map(|c| assemble(c, leaves, levels, batches, scratch))
                .collect::<Result<Vec<_>>>()?;
            let array =
                StructArray::try_new(fields.clone(), children, nulls).map_err(arrow_error(node))?;
            Ok(Arc::new(array))
        }
        NodeKind::List {
            layout,
            element,
            pad,
        } => list_array(
            node, layout, element, *pad, leaves, levels, batches, scratch,
        ),
        NodeKind::Map {
            entries,
            sorted,
            key,
            value,
        } => {
            let (offsets, validity) = lists::<i32>(node, leaves, levels, scratch)?;
            let keys = assemble(key, leaves, levels, batches, scratch)?;
            let values = assemble(value, leaves, levels, batches, scratch)?;
            if keys.null_count() > 0 {
                return Err(ParquetError::General(format!(
                    "The map {:?} has a null key",
                    node.field.name()
                )));
            }
            let DataType::Struct(fields) = entries.data_type() else {
                return Err(disagree(node, "type"));
            };
            let entries_array = StructArray::try_new(fields.clone(), vec![keys, values], None)
                .map_err(arrow_error(node))?;
            check_elements(node, &offsets, &entries_array)?;
            let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
            let array =
                MapArray::try_new(entries.clone(), offsets, entries_array, validity, *sorted)
                    .map_err(arrow_error(node))?;
            Ok(Arc::new(array))
        }
    }
}

/// The validity of the struct `node` from its first leaf, after checking
/// that the others give the same.
fn struct_validity(
    node: &Node,
    leaves: &[NestedLeaf],
    levels: &[LeafLevels<'_>],
    scratch: &mut Scratch,
) -> Result<Option<NullBuffer>> {
    let ((leaf, batch), others) = leaves_of(node, leaves, levels)?;
    let mut bits = BitBufferBuilder::new(0);
    let first = slot_levels(node, leaf, batch);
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
    leaves: &[NestedLeaf],
    levels: &[LeafLevels<'_>],
    scratch: &mut Scratch,
) -> Result<(Vec<O>, Option<NullBuffer>)> {
    let list = ListLevels {
        slot_def: node.slot_def,
        elem_def: node.def,
        rep: node.rep,
    };
    let ((_, batch), others) = leaves_of(node, leaves, levels)?;
    let mut offsets = vec![O::ZERO];
    let mut validity = BitBufferBuilder::new(0);
    let nullable = node.nullable;
    let lists = list_offsets(
        batch.def(),
        batch.rep,
        list,
        nullable.then_some(&mut validity),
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
        let (other, bits) = O::scratch(scratch);
        other.clear();
        other.push(O::ZERO);
        list_offsets(
            batch.def(),
            batch.rep,
            list,
            nullable.then_some(&mut *bits),
            other,
        )?;
        if *other != offsets {
            return Err(disagree(node, "list lengths"));
        }
        if nullable && !same_bits(validity.as_slice(), bits.as_slice(), lists) {
            return Err(disagree(node, "validity"));
        }
    }
    Ok((offsets, nulls(validity)))
}

/// Checks that the lists of `offsets` hold exactly the elements of `values`.
fn check_elements<O: OffsetSizeTrait>(
    node: &Node,
    offsets: &[O],
    values: &dyn Array,
) -> Result<()> {
    let elements = offsets.last().and_then(|o| o.to_usize()).unwrap_or(0);
    if elements != values.len() {
        return Err(ParquetError::General(format!(
            "The lists of field {:?} hold {elements} elements, their leaves {}",
            node.field.name(),
            values.len()
        )));
    }
    Ok(())
}

/// The list array of `layout` of the list node `node` of `element`, whose
/// null or empty lists `pad` estimated bytes each if it is a fixed-size
/// list; the offsets come out of the levels in the width of the array.
#[expect(
    clippy::too_many_arguments,
    reason = "the node, its levels and batches, and the scratch"
)]
fn list_array(
    node: &Node,
    layout: &ListLayout,
    element: &Node,
    pad: u64,
    leaves: &[NestedLeaf],
    levels: &[LeafLevels<'_>],
    batches: &mut [LeafBatch],
    scratch: &mut Scratch,
) -> Result<ArrayRef> {
    macro_rules! build {
        ($o:ty, $make:ident, $field:expr) => {{
            let (offsets, nulls) = lists::<$o>(node, leaves, levels, scratch)?;
            let values = assemble(element, leaves, levels, batches, scratch)?;
            check_elements(node, &offsets, &values)?;
            Arc::new($make::<$o>(node, $field, offsets, nulls, values)?) as ArrayRef
        }};
    }
    Ok(match layout {
        ListLayout::List(f) => build!(i32, list, f),
        ListLayout::LargeList(f) => build!(i64, list, f),
        ListLayout::ListView(f) => build!(i32, list_view, f),
        ListLayout::LargeListView(f) => build!(i64, list_view, f),
        ListLayout::FixedSizeList(f, size) => {
            let (offsets, nulls) = lists::<i32>(node, leaves, levels, scratch)?;
            let values = assemble(element, leaves, levels, batches, scratch)?;
            check_elements(node, &offsets, &values)?;
            let fixed = Fixed {
                size: *size,
                pad,
                max_padding: scratch.max_padding,
            };
            Arc::new(fixed_size_list(
                node, element, f, fixed, &offsets, nulls, values,
            )?)
        }
    })
}

fn list<O: OffsetSizeTrait>(
    node: &Node,
    field: &FieldRef,
    offsets: Vec<O>,
    nulls: Option<NullBuffer>,
    values: ArrayRef,
) -> Result<GenericListArray<O>> {
    // The offsets start at 0 and ascend: `OffsetBuffer::new` does not panic
    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    GenericListArray::try_new(field.clone(), offsets, values, nulls).map_err(arrow_error(node))
}

/// The list views of the lists `offsets` (from 0, ascending, as
/// [`list_offsets`] makes them) of `values`: their offsets are all of
/// `offsets` but the last, without a copy.
fn list_view<O: OffsetSizeTrait>(
    node: &Node,
    field: &FieldRef,
    offsets: Vec<O>,
    nulls: Option<NullBuffer>,
    values: ArrayRef,
) -> Result<GenericListViewArray<O>> {
    let lists = offsets.len().saturating_sub(1);
    let mut sizes: Vec<O> = Vec::new();
    sizes.try_reserve_exact(lists).map_err(|e| {
        ParquetError::General(format!(
            "cannot allocate the sizes of {lists} list views: {e}"
        ))
    })?;
    sizes.extend(offsets.windows(2).map(|w| w[1] - w[0]));
    let offsets = ScalarBuffer::from(offsets).slice(0, lists);
    GenericListViewArray::try_new(field.clone(), offsets, sizes.into(), values, nulls)
        .map_err(arrow_error(node))
}

/// The size of a fixed-size list, the estimated bytes each null or empty
/// list of it is padded with, and the most all of those may take.
struct Fixed {
    size: i32,
    pad: u64,
    max_padding: u64,
}

/// The fixed-size lists of `fixed.size` of the lists `offsets` of `values`
/// (of the node `element`), as arrow-rs reads them: a list with elements
/// must have `size`, and a list without (null, or empty) gets `size` null
/// elements, or elements of the default value if the element is not
/// nullable.
///
/// The padding is bounded before anything is allocated for it: its
/// estimate must be within the limit on one row, which a planned batch,
/// whose estimate counts it, never passes.
fn fixed_size_list(
    node: &Node,
    element: &Node,
    field: &FieldRef,
    fixed: Fixed,
    offsets: &[i32],
    nulls: Option<NullBuffer>,
    values: ArrayRef,
) -> Result<FixedSizeListArray> {
    let size = fixed.size;
    let misaligned = |len: i32| {
        ParquetError::General(format!(
            "A list of field {:?} has {len} elements, not {size}",
            node.field.name()
        ))
    };
    let mut padded = 0usize;
    for w in offsets.windows(2) {
        // Ascending offsets: no overflow
        match w[1] - w[0] {
            0 => padded += usize::from(size > 0),
            l if l == size => {}
            l => return Err(misaligned(l)),
        }
    }
    if padded == 0 {
        return FixedSizeListArray::try_new(field.clone(), size, values, nulls)
            .map_err(arrow_error(node));
    }

    let size_len = usize::try_from(size).map_err(|_| misaligned(0))?;
    let bytes = (padded as u64).checked_mul(fixed.pad);
    if bytes.is_none_or(|b| b > fixed.max_padding) {
        return Err(ParquetError::General(format!(
            "The {padded} null or empty lists of the fixed-size list {:?} of size {size} are \
             padded with an estimated {} bytes or more of null elements, past the limit of {} \
             bytes on one row",
            node.field.name(),
            bytes.unwrap_or(u64::MAX),
            fixed.max_padding
        )));
    }
    let lists = offsets.len() - 1;
    let capacity = lists.checked_mul(size_len).ok_or_else(|| misaligned(0))?;
    let data = values.to_data();
    let mut out =
        MutableArrayData::try_new(vec![&data], true, capacity).map_err(arrow_error(node))?;
    for w in offsets.windows(2) {
        // Ascending offsets within `values` (checked by the caller)
        let (start, end) = (w[0] as usize, w[1] as usize);
        match start == end {
            true => out.try_extend_nulls(size_len),
            false => out.try_extend(0, start, end),
        }
        .map_err(arrow_error(node))?;
    }
    let (padded, _) = strip_nulls(element, out.freeze())?;
    FixedSizeListArray::try_new(field.clone(), size, make_array(padded), nulls)
        .map_err(arrow_error(node))
}

/// `data`, the array of `node` padded with nulls, without the validity of
/// the nodes in it that are not nullable (and whether it changed): their
/// padded slots hold zeros, empty values or empty lists, as
/// [`MutableArrayData`] pads them.
///
/// Padding gives slots to the fields of a struct and the elements of a
/// fixed-size list; a list of offsets or a map gets empty lists, and no
/// element.
fn strip_nulls(node: &Node, data: ArrayData) -> Result<(ArrayData, bool)> {
    let children: &[Node] = match &node.kind {
        NodeKind::Struct { children, .. } => children,
        NodeKind::List {
            layout: ListLayout::FixedSizeList(..),
            element,
            ..
        } => std::slice::from_ref(element.as_ref()),
        _ => &[],
    };
    let drop = !node.nullable && data.nulls().is_some();
    let mut changed = drop;
    let mut child_data = Vec::with_capacity(children.len());
    for (child, child_node) in data.child_data().iter().zip(children) {
        let (stripped, child_changed) = strip_nulls(child_node, child.clone())?;
        changed |= child_changed;
        child_data.push(stripped);
    }
    if !changed {
        return Ok((data, false));
    }
    let mut builder = data.into_builder();
    if !children.is_empty() {
        builder = builder.child_data(child_data);
    }
    if drop {
        builder = builder.nulls(None);
    }
    Ok((builder.build().map_err(arrow_error(node))?, true))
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
                let (mut x, mut y) = (BitBufferBuilder::new(0), BitBufferBuilder::new(0));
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
                let (mut x, mut y) = (BitBufferBuilder::new(0), BitBufferBuilder::new(0));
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
}
