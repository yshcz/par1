//! The assembly of a nested field's array from the levels and values of its
//! leaves: each node reads its slots, validity and offsets from the levels
//! of the first leaf below it, checks that every other leaf below it gives
//! the same, and builds its array over its children's.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, FixedSizeListArray, GenericListArray, GenericListViewArray, MapArray,
    OffsetSizeTrait, StructArray, make_array,
};
use arrow_buffer::bit_chunk_iterator::BitChunks;
use arrow_buffer::{BooleanBufferBuilder, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{ArrowError, DataType, FieldRef};
use par1_format::errors::{ParquetError, Result};
use par1_kernel::levels::nested::{ListLevels, SlotLevels, list_offsets, slot_bits};

use super::{ListLayout, NestedLeaf, Node, NodeKind};
use crate::column::LeafBatch;

/// The buffers of the checks of the leaves after the first, reused from
/// batch to batch.
#[derive(Debug, Default)]
pub(super) struct Scratch {
    bits: Option<BooleanBufferBuilder>,
    offsets: Vec<i32>,
}

impl Scratch {
    fn bits(&mut self) -> &mut BooleanBufferBuilder {
        let bits = self
            .bits
            .get_or_insert_with(|| BooleanBufferBuilder::new(0));
        bits.truncate(0);
        bits
    }
}

/// The levels of `batch` that make the slots of `node` (see [`SlotLevels`]).
fn slot_levels<'a>(node: &Node, leaf: &NestedLeaf, batch: &'a LeafBatch) -> SlotLevels<'a> {
    SlotLevels {
        len: batch.levels,
        def: batch.def(),
        // Every level of a leaf without lists below the node is at most its
        // slot repetition level
        rep: batch.rep().filter(|_| leaf.shape.max_rep() > node.slot_rep),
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

/// The validity of `bits` (of `len` slots), `None` without a null.
fn nulls(bits: BooleanBufferBuilder) -> Option<NullBuffer> {
    let mut bits = bits;
    Some(NullBuffer::new(bits.finish())).filter(|n| n.null_count() > 0)
}

/// The leaves of `node` and their batches.
fn leaves_of<'a>(
    node: &Node,
    leaves: &'a [NestedLeaf],
    batches: &'a [LeafBatch],
) -> Result<impl Iterator<Item = (&'a NestedLeaf, &'a LeafBatch)>> {
    match (
        leaves.get(node.leaves.clone()),
        batches.get(node.leaves.clone()),
    ) {
        (Some(l), Some(b)) if !l.is_empty() => Ok(l.iter().zip(b)),
        _ => Err(ParquetError::General(format!(
            "The field {:?} has no leaf",
            node.field.name()
        ))),
    }
}

/// The array of `node`, for the slots of the levels of `batches` (one per
/// entry of `leaves`), taking the leaves' arrays.
pub(super) fn assemble(
    node: &Node,
    leaves: &[NestedLeaf],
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
                true => struct_validity(node, leaves, batches, scratch)?,
                false => None,
            };
            let children = children
                .iter()
                .map(|c| assemble(c, leaves, batches, scratch))
                .collect::<Result<Vec<_>>>()?;
            let array =
                StructArray::try_new(fields.clone(), children, nulls).map_err(arrow_error(node))?;
            Ok(Arc::new(array))
        }
        NodeKind::List { layout, element } => {
            let (offsets, validity) = lists(node, leaves, batches, scratch)?;
            let values = assemble(element, leaves, batches, scratch)?;
            check_elements(node, &offsets, &values)?;
            list_array(node, layout, offsets, validity, values)
        }
        NodeKind::Map {
            entries,
            sorted,
            key,
            value,
        } => {
            let (offsets, validity) = lists(node, leaves, batches, scratch)?;
            let keys = assemble(key, leaves, batches, scratch)?;
            let values = assemble(value, leaves, batches, scratch)?;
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
            let array = MapArray::try_new(
                entries.clone(),
                offsets,
                entries_array,
                nulls(validity),
                *sorted,
            )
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
    batches: &[LeafBatch],
    scratch: &mut Scratch,
) -> Result<Option<NullBuffer>> {
    let mut iter = leaves_of(node, leaves, batches)?;
    let Some((leaf, batch)) = iter.next() else {
        return Ok(None);
    };
    let mut bits = BooleanBufferBuilder::new(0);
    let (slots, set) = slot_bits(&slot_levels(node, leaf, batch), node.def, &mut bits)?;
    for (leaf, batch) in iter {
        let other = scratch.bits();
        let (n, s) = slot_bits(&slot_levels(node, leaf, batch), node.def, other)?;
        if n != slots || s != set || !same_bits(bits.as_slice(), other.as_slice(), slots) {
            return Err(disagree(node, "validity"));
        }
    }
    Ok(match set == slots {
        true => None,
        false => nulls(bits),
    })
}

/// The offsets (from 0) and validity of the lists (or maps) of `node` from
/// its first leaf, after checking that the others give the same.
fn lists(
    node: &Node,
    leaves: &[NestedLeaf],
    batches: &[LeafBatch],
    scratch: &mut Scratch,
) -> Result<(Vec<i32>, BooleanBufferBuilder)> {
    let list = ListLevels {
        slot_def: node.slot_def,
        elem_def: node.def,
        rep: node.rep,
    };
    let mut iter = leaves_of(node, leaves, batches)?;
    let mut offsets = vec![0];
    let mut validity = BooleanBufferBuilder::new(0);
    let Some((_, batch)) = iter.next() else {
        return Ok((offsets, validity));
    };
    let lists = list_offsets(
        batch.def(),
        &batch.rep,
        list,
        node.nullable.then_some(&mut validity),
        &mut offsets,
    )?;
    if !node.nullable {
        validity.append_n(lists, true);
    }
    for (_, batch) in iter {
        let other = &mut scratch.offsets;
        other.clear();
        other.push(0);
        let bits = scratch
            .bits
            .get_or_insert_with(|| BooleanBufferBuilder::new(0));
        bits.truncate(0);
        list_offsets(
            batch.def(),
            &batch.rep,
            list,
            node.nullable.then_some(&mut *bits),
            other,
        )?;
        if *other != offsets {
            return Err(disagree(node, "list lengths"));
        }
        if node.nullable && !same_bits(validity.as_slice(), bits.as_slice(), lists) {
            return Err(disagree(node, "validity"));
        }
    }
    Ok((offsets, validity))
}

/// Checks that the lists of `offsets` hold exactly the elements of `values`.
fn check_elements(node: &Node, offsets: &[i32], values: &dyn Array) -> Result<()> {
    let elements = offsets.last().copied().unwrap_or(0);
    if usize::try_from(elements).ok() != Some(values.len()) {
        return Err(ParquetError::General(format!(
            "The lists of field {:?} hold {elements} elements, their leaves {}",
            node.field.name(),
            values.len()
        )));
    }
    Ok(())
}

/// The list array of `layout` of the lists `offsets` (from 0, ascending, as
/// [`list_offsets`] makes them) of `values`.
fn list_array(
    node: &Node,
    layout: &ListLayout,
    offsets: Vec<i32>,
    validity: BooleanBufferBuilder,
    values: ArrayRef,
) -> Result<ArrayRef> {
    let nulls = nulls(validity);
    let widen = |offsets: Vec<i32>| offsets.into_iter().map(i64::from).collect::<Vec<_>>();
    Ok(match layout {
        ListLayout::List(f) => Arc::new(list::<i32>(node, f, offsets, nulls, values)?),
        ListLayout::LargeList(f) => Arc::new(list::<i64>(node, f, widen(offsets), nulls, values)?),
        ListLayout::ListView(f) => Arc::new(GenericListViewArray::from(list::<i32>(
            node, f, offsets, nulls, values,
        )?)),
        ListLayout::LargeListView(f) => Arc::new(GenericListViewArray::from(list::<i64>(
            node,
            f,
            widen(offsets),
            nulls,
            values,
        )?)),
        ListLayout::FixedSizeList(f, size) => {
            Arc::new(fixed_size_list(node, f, *size, &offsets, nulls, values)?)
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

/// The fixed-size lists of `size` of the lists `offsets` of `values`, as
/// arrow-rs reads them: a list with elements must have `size`, and a list
/// without (null, or empty) gets `size` null elements.
fn fixed_size_list(
    node: &Node,
    field: &FieldRef,
    size: i32,
    offsets: &[i32],
    nulls: Option<NullBuffer>,
    values: ArrayRef,
) -> Result<FixedSizeListArray> {
    let misaligned = |len: i32| {
        ParquetError::General(format!(
            "A list of field {:?} has {len} elements, not {size}",
            node.field.name()
        ))
    };
    let mut padded = false;
    for w in offsets.windows(2) {
        let len = w[1] - w[0];
        match len {
            0 => padded |= size > 0,
            l if l == size => {}
            l => return Err(misaligned(l)),
        }
    }
    let values = match padded {
        false => values,
        true => {
            let size = usize::try_from(size).map_err(|_| misaligned(0))?;
            let lists = offsets.len() - 1;
            let data = values.to_data();
            let capacity = lists.checked_mul(size).ok_or_else(|| misaligned(0))?;
            let mut out = MutableArrayData::try_new(vec![&data], true, capacity)
                .map_err(arrow_error(node))?;
            for w in offsets.windows(2) {
                // Ascending offsets within `values` (checked by the caller)
                let (start, end) = (w[0] as usize, w[1] as usize);
                match start == end {
                    true => out.try_extend_nulls(size),
                    false => out.try_extend(0, start, end),
                }
                .map_err(arrow_error(node))?;
            }
            make_array(out.freeze())
        }
    };
    FixedSizeListArray::try_new(field.clone(), size, values, nulls).map_err(arrow_error(node))
}
