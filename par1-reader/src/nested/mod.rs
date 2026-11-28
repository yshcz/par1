//! Nested fields: the tree a projected field is assembled along
//! ([`NestedField`], compiled from `par1_arrow`'s
//! [`ParquetField`]), and the reader of a field ([`NestedReader`]), which
//! reads the same rows from each of its leaves ([`LeafReader`]) and
//! assembles the field's array from their levels and values ([`assemble`]).
//!
//! # The batch budget
//!
//! A row of a nested column holds any number of values, and a few bytes of
//! a page can claim billions of them: the batch size alone does not bound
//! the memory of a batch. Its rows are fixed before any value is decoded:
//! every leaf of the nested columns of the batch scans the levels of the
//! rows to come ([`LeafReader::plan`]) and says how many fit in its share of
//! a budget of estimated bytes; the batch takes the fewest (at least one),
//! and every column, nested or flat, reads that many rows.
//!
//! - A level is estimated at 2 bytes (its definition and repetition
//!   levels), plus, when it is a slot of the leaf, the width of the slot in
//!   the leaf's array: the value for a fixed-width type (1 byte for a
//!   boolean or a null), 4, 8 or 16 bytes of offset or view for a byte
//!   array (whose value bytes have limits of their own), the width of a
//!   fixed-size binary; when it is a null or empty fixed-size list, the
//!   null elements it is padded with, for this leaf (its size times their
//!   own estimate, a slot of the leaf or of the list below). A page a scan
//!   loads beyond the one after the page being read adds the bytes it
//!   holds. See [`LeafShape::level_bytes`].
//! - The soft target of a batch is [`TARGET_ROWS`] (8192) times the
//!   estimate of a row of one slot of every leaf of the batch's nested
//!   columns, what as many rows of flat columns of their types would hold,
//!   but at least [`TARGET_FLOOR`] (16 MiB), so that rows of a few values
//!   are not cut needlessly; and at most the limit of one row. Each leaf
//!   gets a share of it in proportion to its one-slot row. Flat columns are
//!   not counted: the batch size bounds them.
//! - One row always fits, up to the limit on one row,
//!   `ChunkOptions::max_row_bytes` (1 GiB by default), summed over all the
//!   leaves of the batch: past it the read is an error naming the limit and
//!   the row.
//!
//! The level buffers of a leaf that grew past its share of the target, for
//! a row larger than the batches that usually follow, are freed after the
//! batch. Skips are not budgeted: they allocate nothing that grows with the
//! rows they pass.

mod assemble;

#[cfg(test)]
mod tests;

use std::ops::Range;

use arrow_array::ArrayRef;
use arrow_schema::{DataType, FieldRef, Fields};
use par1_arrow::read_schema::{ParquetField, ParquetFieldKind};
use par1_format::errors::{ParquetError, Result};

use crate::column::{LeafBatch, LeafReader, LeafShape, RowPlan};
use assemble::Scratch;

/// The rows of a batch of flat columns that the soft target of a batch
/// holds (see the [module documentation](self)).
pub(crate) const TARGET_ROWS: u64 = 8192;

/// The least soft target of a batch, in estimated bytes: 16 MiB.
pub(crate) const TARGET_FLOOR: u64 = 16 << 20;

/// The level buffers of a leaf that hold room for more bytes than its share
/// of the target, and than this, are freed after a batch.
const KEEP_BYTES: u64 = 1 << 20;

/// The layout of the Arrow array of a list node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ListLayout {
    List(FieldRef),
    LargeList(FieldRef),
    ListView(FieldRef),
    LargeListView(FieldRef),
    FixedSizeList(FieldRef, i32),
}

/// The shape of a [`Node`] and its children.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum NodeKind {
    /// Leaf `index` of the field's leaves.
    Leaf(usize),
    Struct {
        fields: Fields,
        children: Vec<Node>,
    },
    List {
        layout: ListLayout,
        element: Box<Node>,
        /// For a fixed-size list, the estimated bytes of the null elements
        /// a null or empty list is padded with (see [`padded_bytes`]); 0
        /// for other lists.
        pad: u64,
    },
    Map {
        /// The field of the entries, a struct of the key and the value.
        entries: FieldRef,
        sorted: bool,
        key: Box<Node>,
        value: Box<Node>,
    },
}

/// A node of a nested field: an Arrow field, and the levels of the leaves
/// below it that make its slots, validity and offsets.
///
/// The node has a slot at a level of a leaf below it whose definition level
/// is at least `slot_def` and whose repetition level is at most `slot_rep`
/// (see `par1_kernel::levels::nested`); `def` and `rep` are those of
/// [`ParquetField`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Node {
    pub(crate) field: FieldRef,
    pub(crate) nullable: bool,
    pub(crate) def: u8,
    pub(crate) rep: u8,
    pub(crate) slot_def: u8,
    pub(crate) slot_rep: u8,
    /// The leaves below the node, indices of [`NestedField::leaves`].
    pub(crate) leaves: Range<usize>,
    pub(crate) kind: NodeKind,
}

/// A leaf of a nested field.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NestedLeaf {
    /// The index of the leaf column in the Parquet schema.
    pub(crate) column: usize,
    /// The type of the leaf's array.
    pub(crate) data_type: DataType,
    pub(crate) shape: LeafShape,
}

/// A top-level field read from several leaves or with levels a flat column
/// does not have: its tree and its leaves, in schema order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NestedField {
    pub(crate) root: Node,
    pub(crate) leaves: Vec<NestedLeaf>,
}

/// The estimated bytes of a batch of the nested columns of a read (see the
/// [module documentation](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BatchBudget {
    /// The soft target of a batch.
    target: u64,
    /// The estimated bytes of a row of one slot of every leaf.
    weight: u64,
    /// The limit on one row.
    max_row: u64,
}

impl BatchBudget {
    /// The budget of batches of leaves whose rows of one slot are estimated
    /// at `weight` bytes together, with rows of at most `max_row_bytes`.
    pub(crate) fn new(weight: u64, max_row_bytes: usize) -> Self {
        let max_row = u64::try_from(max_row_bytes).unwrap_or(u64::MAX);
        let target = weight
            .saturating_mul(TARGET_ROWS)
            .max(TARGET_FLOOR)
            .min(max_row);
        Self {
            target,
            weight: weight.max(1),
            max_row,
        }
    }

    /// The share of the target of a leaf whose row of one slot is estimated
    /// at `weight` bytes.
    fn share(&self, weight: u64) -> u64 {
        let share = u128::from(self.target) * u128::from(weight) / u128::from(self.weight);
        u64::try_from(share).unwrap_or(u64::MAX)
    }

    /// The limit on one row.
    pub(crate) fn max_row(&self) -> u64 {
        self.max_row
    }

    /// The budget with a soft target of `target` bytes, for tests.
    #[cfg(test)]
    pub(crate) fn with_target(self, target: u64) -> Self {
        Self { target, ..self }
    }
}

/// The error of a row whose estimated bytes are past the limit on one row.
pub(crate) fn row_too_large(bytes: u64, max_row: u64, row: &dyn std::fmt::Display) -> ParquetError {
    ParquetError::General(format!(
        "{row} holds an estimated {bytes} bytes or more of nested levels and values, past the \
         limit of {max_row} bytes on one row"
    ))
}

/// The levels `def` and `rep` of a node as `u8`, or an error for nesting
/// deeper than a `u8` holds.
fn levels(field: &ParquetField) -> Result<(u8, u8)> {
    match (
        u8::try_from(field.def_level()),
        u8::try_from(field.rep_level()),
    ) {
        (Ok(d), Ok(r)) => Ok((d, r)),
        _ => crate::nyi(format_args!(
            "Reading the field {:?} at definition level {} and repetition level {}",
            field.field().name(),
            field.def_level(),
            field.rep_level()
        )),
    }
}

fn bad_tree(field: &ParquetField) -> ParquetError {
    ParquetError::General(format!(
        "The levels of field {:?} do not fit the fields above it",
        field.field().name()
    ))
}

impl NestedField {
    /// The tree of the top-level field `field`.
    ///
    /// Fails on levels deeper than 255 ([`ParquetError::NYI`]) and on a tree
    /// whose levels do not nest: a list one repetition level below its slot,
    /// a child's slots at its parent's levels.
    pub(crate) fn new(field: &ParquetField) -> Result<Self> {
        let mut leaves = Vec::new();
        let mut above = Vec::new();
        let root = compile(field, 0, 0, &mut above, &mut leaves)?;
        Ok(Self { root, leaves })
    }

    /// The estimated bytes of a row of one slot of every leaf.
    pub(crate) fn weight(&self) -> u64 {
        self.leaves
            .iter()
            .map(|l| l.shape.slot_bytes())
            .fold(0, u64::saturating_add)
    }
}

/// A list above the node being compiled.
#[derive(Debug, Clone, Copy)]
struct ListAbove {
    /// The element level of the list.
    def: u8,
    /// The size of a fixed-size list.
    fixed: Option<u64>,
    /// The bytes of a slot of the list in its array (its offset, or offset
    /// and size).
    slot_bytes: u64,
}

/// The estimated width of a slot of an array of `data_type`, a leaf type:
/// the value of a fixed-width type, the offset or view of a byte array; at
/// least 1.
fn slot_bytes(data_type: &DataType) -> u64 {
    use DataType as D;
    let width = match data_type {
        D::Utf8 | D::Binary => 4,
        D::LargeUtf8 | D::LargeBinary => 8,
        D::Utf8View | D::BinaryView => 16,
        D::FixedSizeBinary(w) => usize::try_from(*w).unwrap_or(0),
        t => t.primitive_width().unwrap_or(1),
    };
    (width as u64).max(1)
}

/// The bytes of a slot of a list of `layout` (or a map, as a `List`).
fn list_slot_bytes(layout: &ListLayout) -> u64 {
    match layout {
        ListLayout::List(_) | ListLayout::FixedSizeList(..) => 4,
        ListLayout::LargeList(_) | ListLayout::ListView(_) => 8,
        ListLayout::LargeListView(_) => 16,
    }
}

/// The estimated bytes of a null slot of `node` that a fixed-size list
/// above pads with: a slot of every leaf below it, and the null elements of
/// the fixed-size lists between; a list of offsets or a map, its slot.
fn padded_bytes(node: &Node) -> u64 {
    match &node.kind {
        NodeKind::Leaf(_) => slot_bytes(node.field.data_type()),
        NodeKind::Struct { children, .. } => children
            .iter()
            .map(padded_bytes)
            .fold(0, u64::saturating_add),
        NodeKind::List { layout, pad, .. } => match layout {
            ListLayout::FixedSizeList(..) => *pad,
            other => list_slot_bytes(other),
        },
        NodeKind::Map { .. } => 4,
    }
}

/// [`LeafShape::level_bytes`] of a leaf of maximum definition level
/// `max_def`, slots of `width` bytes, below the lists `above`.
///
/// A level at or above the slot level is a slot. A lower one is a null or
/// empty list: the outermost list whose element level it is below, which
/// pads, if it is a fixed-size list, with `size` null elements, each a slot
/// of the leaf or of the list below it (and that list's padding, if it is a
/// fixed-size list too).
fn level_bytes(above: &[ListAbove], max_def: u8, width: u64) -> Vec<u64> {
    let mut pad = vec![0u64; above.len()];
    let mut element = width;
    for (list, pad) in above.iter().zip(pad.iter_mut()).rev() {
        *pad = list.fixed.map_or(0, |size| size.saturating_mul(element));
        element = match list.fixed {
            Some(_) => *pad,
            None => list.slot_bytes,
        };
    }
    let slot_def = above.last().map_or(0, |l| l.def);
    (0..=max_def)
        .map(|d| {
            let value = match d >= slot_def {
                true => width,
                false => {
                    let empty = above.iter().take_while(|l| l.def <= d).count();
                    pad.get(empty).copied().unwrap_or(0)
                }
            };
            value.saturating_add(2)
        })
        .collect()
}

/// The node of `field`, whose slots are at `slot_def` and `slot_rep`, below
/// the lists `above`; appends its leaves to `leaves`.
fn compile(
    field: &ParquetField,
    slot_def: u8,
    slot_rep: u8,
    above: &mut Vec<ListAbove>,
    leaves: &mut Vec<NestedLeaf>,
) -> Result<Node> {
    let (def, rep) = levels(field)?;
    if def < slot_def || usize::from(slot_rep) != above.len() {
        return Err(bad_tree(field));
    }
    let first = leaves.len();
    let kind = match field.kind() {
        ParquetFieldKind::Primitive { leaf } => {
            if rep != slot_rep {
                return Err(bad_tree(field));
            }
            let width = slot_bytes(field.data_type());
            leaves.push(NestedLeaf {
                column: *leaf,
                data_type: field.data_type().clone(),
                shape: LeafShape {
                    max_def: def,
                    list_defs: above.iter().map(|l| l.def).collect(),
                    nullable: field.nullable(),
                    level_bytes: level_bytes(above, def, width),
                },
            });
            NodeKind::Leaf(first)
        }
        ParquetFieldKind::Struct { children } => {
            let DataType::Struct(fields) = field.data_type() else {
                return Err(bad_tree(field));
            };
            if rep != slot_rep || children.is_empty() || children.len() != fields.len() {
                return Err(bad_tree(field));
            }
            let children = children
                .iter()
                .map(|c| compile(c, slot_def, slot_rep, above, leaves))
                .collect::<Result<Vec<_>>>()?;
            NodeKind::Struct {
                fields: fields.clone(),
                children,
            }
        }
        ParquetFieldKind::List { element } => {
            let layout = match field.data_type() {
                DataType::List(f) => ListLayout::List(f.clone()),
                DataType::LargeList(f) => ListLayout::LargeList(f.clone()),
                DataType::ListView(f) => ListLayout::ListView(f.clone()),
                DataType::LargeListView(f) => ListLayout::LargeListView(f.clone()),
                DataType::FixedSizeList(f, size) => ListLayout::FixedSizeList(f.clone(), *size),
                _ => return Err(bad_tree(field)),
            };
            let list = ListAbove {
                def,
                fixed: match layout {
                    ListLayout::FixedSizeList(_, size) => Some(u64::try_from(size).unwrap_or(0)),
                    _ => None,
                },
                slot_bytes: list_slot_bytes(&layout),
            };
            let element = list_child(field, list, rep, slot_rep, element, above, leaves)?;
            let pad = list
                .fixed
                .map_or(0, |size| size.saturating_mul(padded_bytes(&element)));
            NodeKind::List {
                layout,
                element: Box::new(element),
                pad,
            }
        }
        ParquetFieldKind::Map { key, value } => {
            let DataType::Map(entries, sorted) = field.data_type() else {
                return Err(bad_tree(field));
            };
            let list = ListAbove {
                def,
                fixed: None,
                slot_bytes: 4,
            };
            let key = list_child(field, list, rep, slot_rep, key, above, leaves)?;
            let value = list_child(field, list, rep, slot_rep, value, above, leaves)?;
            NodeKind::Map {
                entries: entries.clone(),
                sorted: *sorted,
                key: Box::new(key),
                value: Box::new(value),
            }
        }
    };
    Ok(Node {
        field: field.field().clone(),
        nullable: field.nullable(),
        def,
        rep,
        slot_def,
        slot_rep,
        leaves: first..leaves.len(),
        kind,
    })
}

/// The node of `child`, an element (or a map's key or value) of the list
/// `field`, `list` of repetition level `rep`, whose slots repeat at
/// `slot_rep`.
fn list_child(
    field: &ParquetField,
    list: ListAbove,
    rep: u8,
    slot_rep: u8,
    child: &ParquetField,
    above: &mut Vec<ListAbove>,
    leaves: &mut Vec<NestedLeaf>,
) -> Result<Node> {
    // An element exists at `def`; an empty list is one below
    if list.def == 0 || slot_rep.checked_add(1) != Some(rep) {
        return Err(bad_tree(field));
    }
    above.push(list);
    let node = compile(child, list.def, rep, above, leaves);
    above.pop();
    node
}

/// The reader of a nested field: a reader per leaf, the same rows read from
/// each, and the field's array assembled from their levels and values.
///
/// # Untrusted input
///
/// The leaves of a field must agree on its shape: their numbers of rows,
/// and the slots, validity and list offsets of every node they share are
/// compared, and a disagreement is an error, as is a null map key or a
/// fixed-size list of another size. The rows of a read are planned first
/// (see the [module documentation](self)). Arrays are built with the
/// checked constructors.
#[derive(Debug)]
pub(crate) struct NestedReader {
    field: std::sync::Arc<NestedField>,
    leaves: Vec<LeafReader>,
    batches: Vec<LeafBatch>,
    scratch: Scratch,
    /// The share of the soft target of each leaf.
    shares: Vec<u64>,
    max_row: u64,
    /// The rows the last plan found to fit, until a read or skip.
    planned: Option<usize>,
}

impl NestedReader {
    /// The reader of `field` from `leaves`, one per leaf of `field`, in
    /// order, at the same row, with batches of `budget`.
    pub(crate) fn new(
        field: std::sync::Arc<NestedField>,
        leaves: Vec<LeafReader>,
        budget: &BatchBudget,
    ) -> Self {
        let batches = leaves.iter().map(|_| LeafBatch::default()).collect();
        let shares = field
            .leaves
            .iter()
            .map(|l| budget.share(l.shape.slot_bytes()))
            .collect();
        Self {
            field,
            leaves,
            batches,
            scratch: Scratch::new(budget.max_row()),
            shares,
            max_row: budget.max_row(),
            planned: None,
        }
    }

    fn name(&self) -> &str {
        self.field.root.field.name()
    }

    /// The error of leaves that disagree on their rows.
    fn rows_differ(&self, rows: &[usize]) -> ParquetError {
        ParquetError::General(format!(
            "The leaves of field {:?} hold different numbers of rows: {rows:?}",
            self.name()
        ))
    }

    /// How many of the next rows, at most `n`, fit in the shares of the
    /// leaves of the batch budget, at least one (none at the end of the
    /// chunks), and the estimated bytes of the first of them, summed over
    /// the leaves; the scans stop once those are past the limit on one row.
    /// A read of at most that many rows follows.
    pub(crate) fn plan(&mut self, n: usize) -> Result<RowPlan> {
        let mut plan = RowPlan {
            rows: n,
            first_row_bytes: 0,
        };
        for (leaf, &share) in self.leaves.iter_mut().zip(&self.shares) {
            let left = self.max_row.saturating_sub(plan.first_row_bytes);
            let p = leaf.plan(plan.rows, share, left)?;
            plan.rows = plan.rows.min(p.rows);
            plan.first_row_bytes = plan.first_row_bytes.saturating_add(p.first_row_bytes);
            if plan.first_row_bytes > self.max_row {
                break;
            }
        }
        self.planned = Some(plan.rows);
        Ok(plan)
    }

    /// Reads the next rows, at most `n`, as an array of the field: fewer at
    /// the end of the chunks, or than the last plan found to fit. Without a
    /// plan of at least `n` rows since the last read or skip, plans first,
    /// and fails on a first row past the limit on one row.
    pub(crate) fn read(&mut self, n: usize) -> Result<ArrayRef> {
        let rows = match self.planned.take() {
            Some(planned) if planned >= n => n,
            _ => {
                let plan = self.plan(n)?;
                self.planned = None;
                if plan.first_row_bytes > self.max_row {
                    let row = format!("A row of field {:?}", self.name());
                    return Err(row_too_large(plan.first_row_bytes, self.max_row, &row));
                }
                plan.rows
            }
        };
        for (leaf, batch) in self.leaves.iter_mut().zip(&mut self.batches) {
            leaf.read(rows, batch)?;
        }
        let rows = self.batches.first().map_or(0, |b| b.rows);
        if self.batches.iter().any(|b| b.rows != rows) {
            let rows: Vec<usize> = self.batches.iter().map(|b| b.rows).collect();
            return Err(self.rows_differ(&rows));
        }
        let array = assemble::assemble(
            &self.field.root,
            &self.field.leaves,
            &mut self.batches,
            &mut self.scratch,
        )?;
        if array.len() != rows {
            return Err(ParquetError::General(format!(
                "The levels of field {:?} make {} values of {rows} rows",
                self.name(),
                array.len()
            )));
        }
        let mut keep = KEEP_BYTES;
        for (batch, &share) in self.batches.iter_mut().zip(&self.shares) {
            let max = share.max(KEEP_BYTES);
            keep = keep.max(max);
            batch.release(usize::try_from(max).unwrap_or(usize::MAX));
        }
        self.scratch
            .release(usize::try_from(keep).unwrap_or(usize::MAX));
        Ok(array)
    }

    /// Skips the next rows, at most `n`, and returns how many it skipped:
    /// fewer only at the end of the chunks.
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        self.planned = None;
        let mut rows = Vec::with_capacity(self.leaves.len());
        for leaf in &mut self.leaves {
            rows.push(leaf.skip(n)?);
        }
        let first = rows.first().copied().unwrap_or(0);
        if rows.iter().any(|&r| r != first) {
            return Err(self.rows_differ(&rows));
        }
        Ok(first)
    }

    /// The limit on one row.
    pub(crate) fn max_row(&self) -> u64 {
        self.max_row
    }

    /// The rows of the row group not read or skipped yet.
    pub(crate) fn rows_left(&self) -> u64 {
        self.leaves
            .iter()
            .map(LeafReader::rows_left)
            .min()
            .unwrap_or(0)
    }
}
