//! Nested fields: the tree a projected field is assembled along
//! ([`NestedField`], compiled from the native
//! [`ParquetField`]), and the reader of a field ([`NestedDecoder`]), which
//! reads the same rows from each of its leaves ([`NestedLeafDecoder`]) and
//! assembles the field's array from their levels and values ([`assemble`]).
//!
//! # The batch budget
//!
//! A row of a nested column holds any number of values, and a few bytes of
//! a page can claim billions of them: the batch size alone does not bound
//! the memory of a batch. Its rows are fixed before any value is decoded
//! ([`plan_rows`]): every leaf of the nested columns of the batch decodes the
//! levels of the rows to come into a buffer it keeps (see
//! `NestedLeafDecoder::extend_uncompacted`), the batch takes the most rows
//! whose estimate, summed over the leaves, is within a soft target, and
//! every column, nested or flat, reads that many rows. Levels decoded past
//! the batch stay buffered for the next ones: each level is decoded once.
//!
//! ## The estimate
//!
//! A level is estimated, in bits, at what the assembly of the field makes of
//! it (see [`LevelCost`]), from a table by definition level
//! and one by repetition level built here for each leaf:
//! - 16 bits of levels (its definition and repetition levels);
//! - a validity bit for each node above that may have a validity (a
//!   nullable one, or one below a fixed-size list, which pads with nulls);
//! - each node from the top down whose slot the level is, and that it does
//!   not continue (a node of slot repetition level below the level's): a
//!   list or map opened costs its offset (and size, for a list view), the
//!   leaf its slot (a bit for a boolean, the offset or view of a byte
//!   array, the value otherwise; for a dictionary, all that a slot holds
//!   while the batch's dictionary is built, its key and a few integers and,
//!   of a page that is not dictionary-encoded, its value and its distinct
//!   value's share: see `dictionary_slot_bytes`);
//! - a null or empty fixed-size list, the elements it is padded with, each
//!   a slot of every node below it on the way to the leaf;
//! - everything below a fixed-size list twice: padding copies its elements;
//! - a value of a byte array, the average bytes of a value of its chunk
//!   (the footer's uncompressed size over its values), counted against the
//!   soft target only, as it is a guess;
//! - a data page loaded, its decompressed body and
//!   [`PAGE_BYTES`](leaf::PAGE_BYTES), charged to the row being
//!   scanned when it is loaded, as soon as it is;
//! - a row, where it ends in the buffer of levels ahead (40 bytes, a block
//!   of row ends of its own at most).
//!
//! The arrays of a batch, the levels it reads and the pages it holds are
//! within its estimate, but for the value bytes of byte arrays, the slack
//! of growing buffers, the dictionary page of a leaf, and the one offset
//! that starts every list array.
//!
//! ## The limits
//!
//! - The soft target of a batch is [`TARGET_ROWS`] (8192) times the
//!   estimate of a row of one slot of every leaf of the batch's nested
//!   columns (2 bytes and the width of a slot), what as many rows of flat
//!   columns of their types would hold, but at least [`TARGET_FLOOR`] (16
//!   MiB), so that rows of a few values are not cut needlessly; and at most
//!   the limit on one row. The leaves decode ahead rows 1, 2, 4, ... at a
//!   time, all of them each round, every leaf up to what the others leave
//!   of the target: no leaf looks ahead much further than the rows the
//!   batch takes, and none is starved by one that looked first.
//! - One row always fits, up to the limit on one row,
//!   `ChunkOptions::max_row_bytes` (1 GiB by default), for what the row
//!   costs in all the leaves of the batch (its levels, slots and the pages
//!   charged to it), the same at any batch size: they decode the first row
//!   one after another against what the others' first rows left of it, and
//!   past it the read is an error naming the limit and the row. What a row
//!   holds never passes it by more than a level or a page; the rows after
//!   it that leaves hold are bounded by the soft target.
//!
//! Skips are not budgeted: they pass buffered levels, then allocate nothing
//! that grows with the rows they pass.

mod assemble;
pub(crate) mod leaf;

#[cfg(test)]
mod tests;

use std::ops::Range;
use std::sync::Arc;

#[cfg(test)]
use arrow_array::ArrayRef;
#[cfg(test)]
use par1_arrow::convert::ArrowColumnConverter;
use par1_format::errors::{ParquetError, Result};
use par1_ir::IrColumn;
use par1_ir::schema::{DataType, Field, IntervalUnit, ParquetField, ParquetFieldKind};

use crate::page::{PageMetrics, SparsePage};
use crate::selection::WindowSelection;
use assemble::Scratch;
use leaf::{LeafBatch, LeafLevels, LeafShape, LevelCost, Limit, NestedLeafDecoder};

/// The rows of a batch of flat columns that the soft target of a batch
/// holds (see the [module documentation](self)).
pub(crate) const TARGET_ROWS: u64 = 8192;

/// The least soft target of a batch, in estimated bytes: 16 MiB.
pub(crate) const TARGET_FLOOR: u64 = 16 << 20;

/// The scratch buffers of the assembly that hold room for more than this
/// and for four times the levels of the last batch are freed after it.
const KEEP_BYTES: usize = 1 << 20;

/// The physical layout of a list node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ListLayout {
    List,
    LargeList,
    ListView,
    LargeListView,
    FixedSizeList(i32),
}

/// The shape of a [`Node`] and its children.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum NodeKind {
    /// Leaf `index` of the field's leaves.
    Leaf(usize),
    Struct {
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
        key: Box<Node>,
        value: Box<Node>,
    },
}

/// A node of a nested field and the levels of the leaves
/// below it that make its slots, validity and offsets.
///
/// The node has a slot at a level of a leaf below it whose definition level
/// is at least `slot_def` and whose repetition level is at most `slot_rep`
/// (see `par1_kernel::levels::nested`); `def` and `rep` are those of
/// [`ParquetField`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Node {
    pub(crate) field: Field,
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

impl NestedLeaf {
    /// The shape of the leaf read from a chunk of `values` values whose
    /// footer claims `uncompressed` bytes: a byte array leaf estimates the
    /// bytes of a value at their average, at most `max_page` (a value is
    /// within a page).
    pub(crate) fn shape_for_chunk(
        &self,
        uncompressed: u64,
        values: u64,
        max_page: usize,
    ) -> LeafShape {
        let mut shape = self.shape.clone();
        if byte_values(&self.data_type) && values > 0 {
            let per_value = (uncompressed / values).min(max_page as u64);
            shape.cost.value = shape.cost.value_scale.saturating_mul(per_value);
        }
        shape
    }
}

/// A top-level field read from several leaves or with levels a flat column
/// does not have: its tree and its leaves, in schema order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NestedField {
    pub(crate) root: Node,
    pub(crate) leaves: Vec<NestedLeaf>,
}

/// The soft target and the limit on one row of the batches of the nested
/// columns of a read (see the [module documentation](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BatchBudget {
    target: u64,
    max_row: u64,
}

impl BatchBudget {
    /// The budget of batches of leaves whose rows of one slot are estimated
    /// at `weight` bytes together, with rows of at most `max_row_bytes`.
    #[cfg(test)]
    pub(crate) fn new(weight: u64, max_row_bytes: usize) -> Self {
        let max_row = u64::try_from(max_row_bytes).unwrap_or(u64::MAX);
        let target = weight
            .saturating_mul(TARGET_ROWS)
            .max(TARGET_FLOOR)
            .min(max_row);
        Self { target, max_row }
    }

    /// The budget of batches capped by `batch_bytes` (capping both the floor
    /// and the `weight * TARGET_ROWS` soft target) while still allowing one
    /// row up to `max_row_bytes`.
    pub(crate) fn with_batch_bytes(weight: u64, batch_bytes: usize, max_row_bytes: usize) -> Self {
        let max_row = u64::try_from(max_row_bytes).unwrap_or(u64::MAX);
        let soft_cap = u64::try_from(batch_bytes).unwrap_or(u64::MAX).max(1);
        let floor = TARGET_FLOOR.min(soft_cap);
        let target = weight
            .saturating_mul(TARGET_ROWS)
            .max(floor)
            .min(soft_cap)
            .min(max_row);
        Self { target, max_row }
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
fn row_too_large(bytes: u64, max_row: u64, row: &dyn std::fmt::Display) -> ParquetError {
    ParquetError::general_fmt(format_args!(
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
    ParquetError::general_fmt(format_args!(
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
        let mut path = Vec::new();
        let root = compile(field, 0, 0, &mut path, &mut leaves)?;
        Ok(Self { root, leaves })
    }

    /// The estimated bytes of a row of one slot of every leaf.
    pub(crate) fn weight(&self) -> u64 {
        self.leaves
            .iter()
            .map(|l| l.shape.cost.weight)
            .fold(0, u64::saturating_add)
    }
}

/// A node on the way from the top of a field to the leaf being compiled,
/// for the estimate of its levels.
#[derive(Debug, Clone, Copy)]
struct PathNode {
    slot_def: u8,
    slot_rep: u8,
    /// The definition level of the node: for a list, its element level.
    def: u8,
    nullable: bool,
    kind: PathKind,
}

#[derive(Debug, Clone, Copy)]
enum PathKind {
    Struct,
    /// A list of offsets or a map, of `bits` a slot (an offset, or an offset
    /// and a size).
    Offsets {
        bits: u64,
    },
    /// A fixed-size list of `size` elements.
    Fixed {
        size: u64,
    },
    /// The leaf, of `bits` a slot.
    Leaf {
        bits: u64,
    },
}

impl PathNode {
    fn is_list(&self) -> bool {
        matches!(self.kind, PathKind::Offsets { .. } | PathKind::Fixed { .. })
    }
}

/// The most bytes besides its value that a distinct value of the
/// dictionary of a batch of a dictionary leaf costs while the batch is
/// built (see `crate::value::dict`): its share of the interner's hash
/// table, at most a quarter full once it grows, of lanes of at most 64/3
/// bytes (86), its copy in the interner's page beyond the value (16), and
/// the positions and ids that renumbering keeps of it (16).
const DISTINCT_BYTES: u64 = 120;

/// The estimated width of a slot of an array of `data_type`, a leaf type,
/// in bytes: the value of a fixed-width type, the offset or view of a byte
/// array, and for a dictionary all that a slot can hold at once while its
/// batch is built; at least 1.
fn slot_bytes(data_type: &DataType) -> u64 {
    use DataType as D;
    let width = match data_type {
        D::Utf8 | D::Binary => 4,
        D::LargeUtf8 | D::LargeBinary => 8,
        D::Utf8View | D::BinaryView => 16,
        D::FixedSizeBinary(w) => usize::try_from(*w).unwrap_or(0),
        D::Dictionary(key, value) => return dictionary_slot_bytes(key, value),
        t => primitive_width(t).unwrap_or(1),
    };
    (width as u64).max(1)
}

fn primitive_width(data_type: &DataType) -> Option<usize> {
    use DataType as D;
    Some(match data_type {
        D::Int8 | D::UInt8 => 1,
        D::Int16 | D::UInt16 | D::Float16 => 2,
        D::Int32
        | D::UInt32
        | D::Float32
        | D::Date32
        | D::Time32(_)
        | D::Decimal32(..)
        | D::Interval(IntervalUnit::YearMonth) => 4,
        D::Int64
        | D::UInt64
        | D::Float64
        | D::Date64
        | D::Time64(_)
        | D::Timestamp(..)
        | D::Duration(_)
        | D::Decimal64(..)
        | D::Interval(IntervalUnit::DayTime) => 8,
        D::Decimal128(..) | D::Interval(IntervalUnit::MonthDayNano) => 16,
        D::Decimal256(..) => 32,
        _ => return None,
    })
}

/// The most bytes a slot of a leaf of `Dictionary(key, value)` holds at
/// once while its batch is built: its key, the index of a dictionary page
/// (or a key read as one), the id of its segment and that of the batch's
/// dictionary (4 bytes each); for a slot of pages that are not
/// dictionary-encoded, its value twice (the slots' values, and their
/// distinct values kept or gathered) and, a distinct value at most a slot,
/// [`DISTINCT_BYTES`]. A slot of keys alone holds its key: this bounds
/// every mix of pages a batch can have.
fn dictionary_slot_bytes(key: &DataType, value: &DataType) -> u64 {
    let key = primitive_width(key).unwrap_or(8) as u64;
    key.saturating_add(12)
        .saturating_add(slot_bytes(value).saturating_mul(2))
        .saturating_add(DISTINCT_BYTES)
}

/// The bits of a slot of an array of `data_type`, a leaf type, in its
/// buffers but its validity: as [`slot_bytes`], but a bit for a boolean and
/// none for a null.
fn slot_bits(data_type: &DataType) -> u64 {
    match data_type {
        DataType::Null => 0,
        DataType::Boolean => 1,
        t => slot_bytes(t).saturating_mul(8),
    }
}

/// Whether the leaf type `data_type` holds value bytes besides its slots: a
/// byte array, or a dictionary of them.
fn byte_values(data_type: &DataType) -> bool {
    use DataType as D;
    match data_type {
        D::Utf8 | D::Binary | D::LargeUtf8 | D::LargeBinary | D::Utf8View | D::BinaryView => true,
        D::Dictionary(_, value) => byte_values(value),
        _ => false,
    }
}

/// The bytes of a slot of a list of `layout` (or a map, as a `List`).
fn list_slot_bytes(layout: &ListLayout) -> u64 {
    match layout {
        ListLayout::List | ListLayout::FixedSizeList(_) => 4,
        ListLayout::LargeList | ListLayout::ListView => 8,
        ListLayout::LargeListView => 16,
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

/// The [`LevelCost`] of the leaf at the end of `path` (the nodes from the
/// top of the field down to it), of maximum levels `max_def` and
/// `max_rep`, whose value bytes are not known yet (`value` is the factor
/// they will be counted with). See the [module documentation](self).
///
/// The nodes with a slot at a level `(r, d)` are a run of the path: those
/// of slot repetition level `r` or more (all but a prefix, as the slot
/// repetition levels ascend down the path) whose slot level is at most `d`
/// (a prefix, as the slot levels ascend too). Their cost is the difference
/// of two prefix sums, one picked by `d` and one by `r`.
fn level_cost(path: &[PathNode], max_def: u8, max_rep: u8, weight: u64) -> LevelCost {
    let n = path.len();
    // Twice what is below a fixed-size list: its padding copies it
    let mut factor = vec![1u64; n];
    let mut below = false;
    for (f, node) in factor.iter_mut().zip(path) {
        if below {
            *f = 2;
        }
        below |= matches!(node.kind, PathKind::Fixed { .. });
    }
    let base = path
        .iter()
        .zip(&factor)
        .filter(|(node, f)| node.nullable || **f > 1)
        .map(|(_, f)| *f)
        .fold(16, u64::saturating_add);

    // The bits of an element of each node padded with nulls, along the
    // path: a validity bit, and its slots below
    let mut unit = vec![0u64; n + 1];
    for i in (0..n).rev() {
        let below = unit[i + 1];
        let own = match path[i].kind {
            PathKind::Leaf { bits } | PathKind::Offsets { bits } => bits,
            PathKind::Struct => below,
            PathKind::Fixed { size } => size.saturating_mul(below),
        };
        unit[i] = own.saturating_add(1);
    }

    let mut prefix = vec![0u64; n + 1];
    let mut pad = vec![0u64; n];
    for i in 0..n {
        let own = match path[i].kind {
            PathKind::Struct => 0,
            PathKind::Offsets { bits } | PathKind::Leaf { bits } => bits,
            PathKind::Fixed { size } => {
                pad[i] = factor[i].saturating_mul(size.saturating_mul(unit[i + 1]));
                32
            }
        };
        prefix[i + 1] = prefix[i].saturating_add(factor[i].saturating_mul(own));
    }

    let by_rep = (0..=max_rep)
        .map(|r| prefix[path.iter().take_while(|p| p.slot_rep < r).count()])
        .collect();
    let by_def = (0..=max_def)
        .map(|d| {
            let b = path.iter().take_while(|p| p.slot_def <= d).count();
            let padding = match b.checked_sub(1).map(|i| (path[i], pad[i])) {
                Some((node, pad)) if node.is_list() && d < node.def => pad,
                _ => 0,
            };
            prefix[b].saturating_add(padding)
        })
        .collect();
    LevelCost {
        base,
        by_def,
        by_rep,
        value: 0,
        value_scale: factor.last().copied().unwrap_or(1) * 8,
        weight,
    }
}

/// The node of `field`, whose slots are at `slot_def` and `slot_rep`, below
/// the nodes `path`; appends its leaves to `leaves`.
fn compile(
    field: &ParquetField,
    slot_def: u8,
    slot_rep: u8,
    path: &mut Vec<PathNode>,
    leaves: &mut Vec<NestedLeaf>,
) -> Result<Node> {
    let (def, rep) = levels(field)?;
    let lists = path.iter().filter(|p| p.is_list()).count();
    if def < slot_def || usize::from(slot_rep) != lists {
        return Err(bad_tree(field));
    }
    let first = leaves.len();
    let mut node = PathNode {
        slot_def,
        slot_rep,
        def,
        nullable: field.nullable(),
        kind: PathKind::Struct,
    };
    let kind = match field.kind() {
        ParquetFieldKind::Primitive { leaf } => {
            if rep != slot_rep {
                return Err(bad_tree(field));
            }
            let data_type = field.data_type();
            node.kind = PathKind::Leaf {
                bits: slot_bits(data_type),
            };
            path.push(node);
            let weight = slot_bytes(data_type).saturating_add(2);
            let cost = level_cost(path, def, rep, weight);
            path.pop();
            leaves.push(NestedLeaf {
                column: *leaf,
                data_type: data_type.clone(),
                shape: LeafShape {
                    max_def: def,
                    list_defs: path.iter().filter(|p| p.is_list()).map(|p| p.def).collect(),
                    nullable: field.nullable(),
                    cost,
                    tables: None,
                }
                .with_tables(),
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
            path.push(node);
            let children = children
                .iter()
                .map(|c| compile(c, slot_def, slot_rep, path, leaves))
                .collect::<Result<Vec<_>>>();
            path.pop();
            NodeKind::Struct {
                children: children?,
            }
        }
        ParquetFieldKind::List { element } => {
            let layout = match field.data_type() {
                DataType::List(_) => ListLayout::List,
                DataType::LargeList(_) => ListLayout::LargeList,
                DataType::ListView(_) => ListLayout::ListView,
                DataType::LargeListView(_) => ListLayout::LargeListView,
                DataType::FixedSizeList(_, size) => ListLayout::FixedSizeList(*size),
                _ => return Err(bad_tree(field)),
            };
            node.kind = match layout {
                ListLayout::FixedSizeList(size) => PathKind::Fixed {
                    size: u64::try_from(size).unwrap_or(0),
                },
                ref other => PathKind::Offsets {
                    bits: list_slot_bytes(other) * 8,
                },
            };
            let element = list_child(field, node, rep, element, path, leaves)?;
            let pad = match layout {
                ListLayout::FixedSizeList(size) => u64::try_from(size)
                    .unwrap_or(0)
                    .saturating_mul(padded_bytes(&element)),
                _ => 0,
            };
            NodeKind::List {
                layout,
                element: Box::new(element),
                pad,
            }
        }
        ParquetFieldKind::Map { key, value } => {
            let DataType::Map(_, _) = field.data_type() else {
                return Err(bad_tree(field));
            };
            node.kind = PathKind::Offsets { bits: 32 };
            let key = list_child(field, node, rep, key, path, leaves)?;
            let value = list_child(field, node, rep, value, path, leaves)?;
            NodeKind::Map {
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
/// `field`, the path node `list` of repetition level `rep`.
fn list_child(
    field: &ParquetField,
    list: PathNode,
    rep: u8,
    child: &ParquetField,
    path: &mut Vec<PathNode>,
    leaves: &mut Vec<NestedLeaf>,
) -> Result<Node> {
    // An element exists at `def`; an empty list is one below
    if list.def == 0 || list.slot_rep.checked_add(1) != Some(rep) {
        return Err(bad_tree(field));
    }
    path.push(list);
    let node = compile(child, list.def, rep, path, leaves);
    path.pop();
    node
}

/// Fixes the rows of the next batch of the nested columns `columns` (see
/// the [module documentation](self)): at most `want`, and at least one
/// unless a column has no row left. Every leaf then holds the levels of the
/// rows whole, and the next read of each column reads that many without
/// planning again. Decodes levels only.
///
/// Fails, naming the row as `row` gives it, if the first row is past the
/// limit on one row; the columns are then spent.
pub(crate) fn plan_rows(
    columns: &mut [&mut NestedDecoder],
    want: usize,
    row: &dyn Fn() -> String,
) -> Result<usize> {
    let Some(budget) = columns.first().map(|c| c.budget) else {
        return Ok(want);
    };
    for column in columns.iter_mut() {
        if !column.pending_skip.is_empty() {
            column.flush_pending_skip(0)?;
        }
    }
    let n = columns
        .iter()
        .map(|c| usize::try_from(c.rows_left()).unwrap_or(usize::MAX))
        .fold(want, usize::min);
    let mut leaves: Vec<&mut NestedLeafDecoder> = columns
        .iter_mut()
        .flat_map(|c| c.leaves.iter_mut())
        .collect();
    let rows = match n {
        0 => 0,
        n => plan_leaves(&mut leaves, n, &budget, row)?,
    };
    for column in columns.iter_mut() {
        column.planned = Some(rows);
    }
    Ok(rows)
}

/// [`plan_rows`] over `leaves`, for `n` rows, at least 1.
fn plan_leaves(
    leaves: &mut [&mut NestedLeafDecoder],
    n: usize,
    budget: &BatchBudget,
    row: &dyn Fn() -> String,
) -> Result<usize> {
    for leaf in leaves.iter_mut() {
        leaf.compact_ahead();
    }

    // The first row is judged by what it costs in every leaf, not by the
    // rows after it a leaf holds: the leaves decode it one after another
    // against what the others left of the limit
    let max_row = budget.max_row;
    let all_ready_one = leaves.iter().all(|l| l.ready() >= 1);
    let mut cost = leaves
        .iter()
        .map(|l| l.first_row())
        .fold(0, u64::saturating_add);
    if !all_ready_one || cost > max_row {
        for leaf in leaves.iter_mut() {
            let others = cost.saturating_sub(leaf.first_row());
            let limit = Limit {
                bytes: max_row.saturating_sub(others),
                values: false,
            };
            // A leaf whose first row is not whole holds that row only
            let whole = leaf.extend_uncompacted(1, limit)?;
            cost = others.saturating_add(leaf.first_row());
            if !whole || cost > max_row {
                return Err(row_too_large(cost, max_row, &row()));
            }
        }
    }

    let target = budget.target;
    let bytes = |leaves: &[&mut NestedLeafDecoder], rows: usize| {
        leaves
            .iter()
            .map(|l| l.bytes(rows))
            .fold(0, u64::saturating_add)
    };
    let flat_bytes = |leaves: &[&mut NestedLeafDecoder], rows: usize| {
        leaves
            .iter()
            .filter(|l| !l.is_repeated())
            .map(|l| l.bytes(rows))
            .fold(0, u64::saturating_add)
    };
    let mut held = leaves
        .iter()
        .map(|l| l.held(true))
        .fold(0, u64::saturating_add);

    let repeated_count = leaves.iter().filter(|l| l.is_repeated()).count();
    if repeated_count == 1 {
        // One repeated leaf cannot starve any sibling leaf: extend straight to
        // `n` under `target` in a single pass.
        if let Some(leaf) = leaves.iter_mut().find(|l| l.is_repeated())
            && leaf.ready() < n
            && held <= target
        {
            let limit = Limit {
                bytes: target,
                values: true,
            };
            leaf.extend_uncompacted(n, limit)?;
            held = leaf.held(true);
        }
    } else if repeated_count > 1 {
        // Choose an initial probe step proportional to how many row-1 copies
        // fit in a quarter of `target` (capped to prevent one cheap leaf from
        // starving lopsided siblings), then double up to `n`.
        let mut ready_min = leaves.iter().map(|l| l.ready()).fold(n, usize::min).max(1);
        let mut step = if ready_min < n && held <= target {
            let row1 = bytes(leaves, 1).max(1);
            let est = usize::try_from(target / row1).unwrap_or(usize::MAX);
            (est / 4).clamp(2, 2048).max(ready_min.saturating_mul(2))
        } else {
            ready_min
        };
        while ready_min < n && held <= target {
            let rows = step.min(n);
            let mut short = false;
            for leaf in leaves.iter_mut() {
                if !leaf.is_repeated() {
                    continue;
                }
                let others = held.saturating_sub(leaf.held(true));
                let limit = Limit {
                    bytes: target.saturating_sub(others),
                    values: true,
                };
                leaf.extend_uncompacted(rows, limit)?;
                held = others.saturating_add(leaf.held(true));
                short |= leaf.ready() < rows;
            }
            ready_min = rows;
            step = rows.saturating_mul(2);
            // Every repeated leaf's `bytes(rows) <= held(true)`, so avoid
            // per-leaf `row_end` lookups whenever `held + flat_bytes <= target`.
            if short
                || (held.saturating_add(flat_bytes(leaves, rows)) > target
                    && bytes(leaves, rows) > target)
            {
                break;
            }
        }
    }

    // The most rows whole in every leaf within the target, at least 1
    let ready = leaves.iter().map(|l| l.ready()).fold(n, usize::min).max(1);
    if held.saturating_add(flat_bytes(leaves, ready)) <= target || bytes(leaves, ready) <= target {
        return Ok(ready);
    }
    let (mut lo, mut hi) = (1, ready - 1);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        match bytes(leaves, mid) <= target {
            true => lo = mid,
            false => hi = mid - 1,
        }
    }
    Ok(lo)
}

/// Outcome of planning a single surviving run during [`NestedDecoder::read_selected_ir`].
enum SelectedRunPlan {
    /// Commit `rows` surviving rows.
    Take(usize),
    /// The remaining batch budget cannot hold the next surviving row; stop at
    /// the current synchronized row boundary without losing lookahead state.
    BudgetFull,
    /// Every leaf reached the end of its chunk cleanly.
    Ended,
}

/// Plans how many rows (`0..=run_len`) of the next surviving run fit within
/// `budget` across all `leaves` in lockstep without desynchronizing them.
fn plan_selected_run(
    leaves: &mut [NestedLeafDecoder],
    run_len: usize,
    emitted_rows: usize,
    used_bytes: u64,
    budget: &BatchBudget,
    sparse: bool,
    field_name: &str,
) -> Result<SelectedRunPlan> {
    let row = || format!("A row of field {field_name:?}");
    let rows_differ = |counts: &[usize]| {
        ParquetError::general_fmt(format_args!(
            "The leaves of field {field_name:?} hold different numbers of rows: {counts:?}"
        ))
    };
    let target = budget.target;
    let remaining = target.saturating_sub(used_bytes);
    let bytes = |leaves: &[NestedLeafDecoder], rows: usize| {
        leaves
            .iter()
            .map(|l| l.bytes(rows))
            .fold(0, u64::saturating_add)
    };
    let flat_bytes = |leaves: &[NestedLeafDecoder], rows: usize| {
        leaves
            .iter()
            .filter(|l| !l.is_repeated())
            .map(|l| l.bytes(rows))
            .fold(0, u64::saturating_add)
    };

    let mut held = if emitted_rows == 0 {
        let max_row = budget.max_row;
        let all_ready_one = leaves.iter().all(|l| l.ready() >= 1);
        let mut cost = leaves
            .iter()
            .map(NestedLeafDecoder::first_row)
            .fold(0, u64::saturating_add);
        if !all_ready_one || cost > max_row {
            for leaf in leaves.iter_mut() {
                let others = cost.saturating_sub(leaf.first_row());
                let limit = Limit {
                    bytes: max_row.saturating_sub(others),
                    values: false,
                };
                let whole = leaf.extend_selected(1, limit, sparse)?;
                cost = others.saturating_add(leaf.first_row());
                if !whole || cost > max_row {
                    return Err(row_too_large(cost, max_row, &row()));
                }
            }
        }
        if leaves.iter().any(|l| l.ready() == 0) {
            let avail: Vec<usize> = leaves.iter().map(|l| l.ready().min(1)).collect();
            if avail.iter().any(|&a| a != avail[0]) {
                return Err(rows_differ(&avail));
            }
            return Ok(SelectedRunPlan::Ended);
        }
        leaves
            .iter()
            .map(|l| l.held(true))
            .fold(0, u64::saturating_add)
    } else {
        if remaining == 0 {
            return Ok(SelectedRunPlan::BudgetFull);
        }
        let mut held = leaves
            .iter()
            .map(|l| l.held(true))
            .fold(0, u64::saturating_add);
        let all_ready_one = leaves.iter().all(|l| l.ready() >= 1);
        if !all_ready_one {
            if held > remaining {
                return Ok(SelectedRunPlan::BudgetFull);
            }
            for leaf in leaves.iter_mut() {
                if !leaf.is_repeated() || leaf.ready() >= 1 {
                    continue;
                }
                let others = held.saturating_sub(leaf.held(true));
                let limit = Limit {
                    bytes: remaining.saturating_sub(others),
                    values: true,
                };
                if !leaf.extend_selected(1, limit, sparse)? {
                    return Ok(SelectedRunPlan::BudgetFull);
                }
                held = others.saturating_add(leaf.held(true));
            }
        }
        if leaves.iter().any(|l| l.ready() == 0) {
            let avail: Vec<usize> = leaves.iter().map(|l| l.ready().min(1)).collect();
            if avail.iter().any(|&a| a != avail[0]) {
                return Err(rows_differ(&avail));
            }
            return Ok(SelectedRunPlan::Ended);
        }
        // `bytes(leaves, 1) <= held + flat_bytes(leaves, 1)` unconditionally,
        // so skip per-leaf `row_end()` lookups whenever the bound fits.
        if held.saturating_add(flat_bytes(leaves, 1)) > remaining && bytes(leaves, 1) > remaining {
            return Ok(SelectedRunPlan::BudgetFull);
        }
        held
    };

    let repeated_count = leaves.iter().filter(|l| l.is_repeated()).count();
    if run_len > 1 && held <= remaining {
        if repeated_count == 1 {
            if let Some(leaf) = leaves.iter_mut().find(|l| l.is_repeated())
                && leaf.ready() < run_len
            {
                let limit = Limit {
                    bytes: remaining,
                    values: true,
                };
                leaf.extend_selected(run_len, limit, sparse)?;
                held = leaf.held(true);
            }
        } else if repeated_count > 1 {
            let mut ready_min = leaves
                .iter()
                .map(NestedLeafDecoder::ready)
                .fold(run_len, usize::min)
                .max(1);
            let mut step = if ready_min < run_len {
                let row1 = bytes(leaves, 1).max(1);
                let est = usize::try_from(remaining / row1).unwrap_or(usize::MAX);
                (est / 4).clamp(2, 512).max(ready_min.saturating_mul(2))
            } else {
                ready_min
            };
            while ready_min < run_len && held <= remaining {
                let rows = step.min(run_len);
                let mut short = false;
                for leaf in leaves.iter_mut() {
                    if !leaf.is_repeated() {
                        continue;
                    }
                    let others = held.saturating_sub(leaf.held(true));
                    let limit = Limit {
                        bytes: remaining.saturating_sub(others),
                        values: true,
                    };
                    leaf.extend_selected(rows, limit, sparse)?;
                    held = others.saturating_add(leaf.held(true));
                    short |= leaf.ready() < rows;
                }
                ready_min = rows;
                step = rows.saturating_mul(2);
                if short
                    || (held.saturating_add(flat_bytes(leaves, rows)) > remaining
                        && bytes(leaves, rows) > remaining)
                {
                    break;
                }
            }
        }
    }

    let ready = leaves
        .iter()
        .map(NestedLeafDecoder::ready)
        .fold(run_len, usize::min)
        .max(1);
    if held.saturating_add(flat_bytes(leaves, ready)) <= remaining
        || bytes(leaves, ready) <= remaining
    {
        return Ok(SelectedRunPlan::Take(ready));
    }
    let (mut lo, mut hi) = (1, ready - 1);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        match bytes(leaves, mid) <= remaining {
            true => lo = mid,
            false => hi = mid - 1,
        }
    }
    Ok(SelectedRunPlan::Take(lo))
}

/// Trailing unselected rows deferred across selective window boundaries so
/// consecutive skips coalesce into one `leaf.skip` (enabling whole-page
/// `OffsetIndex` skipping across windows).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct PendingSkip(usize);

impl PendingSkip {
    #[inline]
    fn rows(self) -> usize {
        self.0
    }

    #[inline]
    fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    fn defer(&mut self, rows: usize) {
        self.0 = self.0.saturating_add(rows);
    }

    #[inline]
    fn take(&mut self) -> usize {
        std::mem::take(&mut self.0)
    }
}

/// Execution mode chosen for one selective window of a [`NestedDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReadMode {
    /// Zero rows selected in the window; skip or defer the whole span.
    Empty,
    /// Every row in the window is selected; read densely without masking.
    Full,
    /// Scattered selection dense enough that a dense read over the tight
    /// active span followed by column compaction beats selective decoding.
    FullCompact,
    /// Leaf-local batched mask pass (`take_selected_mask`) with page-level
    /// extent classification and masked value decoding.
    WalkMasked,
    /// Ultra-sparse repeated window (`< 5%` selectivity with large gaps):
    /// jump across gaps per run on repeated leaves and batch non-repeated
    /// siblings in one mask pass.
    SparseJump,
}

/// Selects the [`ReadMode`] for `n` window rows of `sel` given whether any
/// leaf is repeated (`max_rep > 0`) or backed by sparse `OffsetIndex` pages.
fn choose_read_mode(
    sel: &WindowSelection,
    n: usize,
    any_repeated: bool,
    any_sparse: bool,
) -> ReadMode {
    let m = match sel {
        WindowSelection::All(_) => return ReadMode::Full,
        WindowSelection::None(_) => return ReadMode::Empty,
        WindowSelection::Mask { .. } => sel
            .as_mask_slice()
            .expect("Mask variant has a MaskSlice")
            .subslice(0, n),
    };
    let selected = m.selected();
    if selected == 0 {
        return ReadMode::Empty;
    }
    if selected == n {
        return ReadMode::Full;
    }
    // Cost-aware dense+compact crossover: when scattered selection is dense
    // enough that skipping unselected values costs more than single-pass
    // SIMD/zero-copy dense decode + compaction, read the tight active span
    // densely and compact.
    // - Non-repeated Struct (F = 1): >= 20% with short runs (< 4) or >= 50%
    //   with non-giant runs (< 256).
    // - Repeated List / Map / FixedSizeList: >= 50% scattered (avg_run < 64)
    //   where skipping <= 50% of values cannot amortize level-mask projection
    //   and selective gather/compaction.
    let avg_run = sel.avg_run_len();
    let use_full_compact = !any_sparse
        && n >= 64
        && if any_repeated {
            selected.saturating_mul(2) >= n && avg_run < 64.0
        } else {
            (selected.saturating_mul(5) >= n && avg_run < 4.0)
                || (selected.saturating_mul(2) >= n && avg_run < 256.0)
        };
    if use_full_compact {
        return ReadMode::FullCompact;
    }
    let unselected = n.saturating_sub(selected);
    let small_gaps = (unselected as f64) * avg_run <= 32.0 * (selected.max(1) as f64);
    if !any_repeated || selected.saturating_mul(20) >= n || small_gaps {
        ReadMode::WalkMasked
    } else {
        ReadMode::SparseJump
    }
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
pub(crate) struct NestedDecoder {
    field: Arc<NestedField>,
    leaves: Vec<NestedLeafDecoder>,
    batches: Vec<LeafBatch>,
    scratch: Scratch,
    #[cfg(test)]
    converter: ArrowColumnConverter,
    budget: BatchBudget,
    /// The rows the last plan fixed, until a read or skip.
    planned: Option<usize>,
    /// Deferred trailing unselected rows awaiting coalescing with the next
    /// skip or read.
    pending_skip: PendingSkip,
}

impl NestedDecoder {
    /// The reader of `field` from `leaves`, one per leaf of `field`, in
    /// order, at the same row, with batches of `budget`.
    pub(crate) fn new(
        field: Arc<NestedField>,
        leaves: Vec<NestedLeafDecoder>,
        budget: &BatchBudget,
    ) -> Self {
        let batches = leaves.iter().map(|_| LeafBatch::default()).collect();
        #[cfg(test)]
        let converter = ArrowColumnConverter::new(
            par1_arrow::convert::type_to_arrow(field.root.field.data_type())
                .expect("decoder target has an Arrow representation"),
        );
        Self {
            field,
            #[cfg(test)]
            converter,
            leaves,
            batches,
            scratch: Scratch::new(budget.max_row()),
            budget: *budget,
            planned: None,
            pending_skip: PendingSkip::default(),
        }
    }

    /// Flushes `self.pending_skip + extra` across all leaves in lockstep,
    /// returning how many of the `extra` rows were actually skipped.
    fn flush_pending_skip(&mut self, extra: usize) -> Result<usize> {
        let pending = self.pending_skip.take();
        let total = pending.saturating_add(extra);
        if total == 0 {
            return Ok(0);
        }
        let mut skipped_first = None;
        for leaf in &mut self.leaves {
            let s = leaf.skip(total)?;
            if let Some(prev) = skipped_first {
                if s != prev {
                    return Err(self.rows_differ(&[prev, s]));
                }
            } else {
                skipped_first = Some(s);
            }
        }
        Ok(skipped_first.unwrap_or(0).saturating_sub(pending))
    }

    /// Defers `tail` trailing unselected rows when strictly more rows remain
    /// in every leaf after `tail`, or skips immediately at row-group end so
    /// leaf row-count mismatches are still caught.
    fn defer_or_skip_tail(&mut self, tail: usize) -> Result<usize> {
        if tail == 0 {
            return Ok(0);
        }
        let need = (self.pending_skip.rows().saturating_add(tail)) as u64;
        if self.leaves.iter().all(|l| l.rows_left() > need) {
            self.pending_skip.defer(tail);
            return Ok(tail);
        }
        self.flush_pending_skip(tail)
    }

    fn name(&self) -> &str {
        self.field.root.field.name()
    }

    /// The error of leaves that disagree on their rows.
    fn rows_differ(&self, rows: &[usize]) -> ParquetError {
        ParquetError::general_fmt(format_args!(
            "The leaves of field {:?} hold different numbers of rows: {rows:?}",
            self.name()
        ))
    }

    /// Fixes the next rows to read, at most `n` ([`plan_rows`] of this
    /// field alone).
    pub(crate) fn plan(&mut self, n: usize) -> Result<usize> {
        let field = Arc::clone(&self.field);
        let row = || format!("A row of field {:?}", field.root.field.name());
        plan_rows(&mut [self], n, &row)
    }

    /// Reads the next rows, at most `n`, as an array of the field: fewer at
    /// the end of the chunks, or than the last plan fixed. Without a plan of
    /// at least `n` rows since the last read or skip, plans first, and
    /// fails on a first row past the limit on one row.
    #[cfg(test)]
    pub(crate) fn read(&mut self, n: usize) -> Result<ArrayRef> {
        let column = self.read_ir(n)?;
        // SAFETY: the leaves validated offsets, views, UTF-8, and keys.
        // Assembly checks the level streams agree, builds bounded offsets,
        // validates child lengths and map keys, and fills absent slots.
        unsafe { self.converter.convert_trusted(column) }
    }

    pub(crate) fn read_ir(&mut self, n: usize) -> Result<IrColumn> {
        if !self.pending_skip.is_empty() && n > 0 {
            self.flush_pending_skip(0)?;
        }
        let rows = match self.planned {
            Some(planned) if planned >= n => n,
            _ => self.plan(n)?,
        };
        self.planned = None;
        for (leaf, batch) in self.leaves.iter_mut().zip(&mut self.batches) {
            leaf.read(rows, batch)?;
        }
        let rows = self.batches.first().map_or(0, |b| b.rows);
        if self.batches.iter().any(|b| b.rows != rows) {
            let rows: Vec<usize> = self.batches.iter().map(|b| b.rows).collect();
            return Err(self.rows_differ(&rows));
        }
        let levels: Vec<LeafLevels<'_>> =
            self.leaves.iter().map(NestedLeafDecoder::levels).collect();
        let array = assemble::assemble(
            &self.field.root,
            &self.field.leaves,
            &levels,
            &mut self.batches,
            &mut self.scratch,
        )?;
        let most = levels.iter().map(|l| l.len).max().unwrap_or(0);
        if array.len() != rows {
            return Err(ParquetError::general_fmt(format_args!(
                "The levels of field {:?} make {} values of {rows} rows",
                self.name(),
                array.len()
            )));
        }
        self.scratch
            .release(KEEP_BYTES.max(most.saturating_mul(4 * 8)));
        Ok(array)
    }

    /// Selectively reads `sel`, returning the assembled array of selected rows
    /// and the number of input rows consumed (`<= sel.len()`).
    #[cfg(test)]
    pub(crate) fn read_selected(
        &mut self,
        sel: &WindowSelection,
        compact_views: bool,
    ) -> Result<(ArrayRef, usize)> {
        let (column, consumed) = self.read_selected_ir(sel, compact_views)?;
        // SAFETY: the leaves validated offsets, views, UTF-8, and keys.
        // Assembly checks the level streams agree, builds bounded offsets,
        // validates child lengths and map keys, and fills absent slots.
        let array = unsafe { self.converter.convert_trusted(column) }?;
        Ok((array, consumed))
    }

    /// Selectively reads `sel` without decoding unselected gaps, enforcing
    /// [`BatchBudget`] in lockstep across all leaves and assembling only
    /// surviving rows.
    pub(crate) fn read_selected_ir(
        &mut self,
        sel: &WindowSelection,
        compact_views: bool,
    ) -> Result<(IrColumn, usize)> {
        self.planned = None;
        let n = sel
            .len()
            .min(usize::try_from(self.rows_left()).unwrap_or(usize::MAX));
        if n == 0 {
            let empty = self.read_ir(0)?;
            return Ok((empty, 0));
        }

        let any_repeated = self.leaves.iter().any(NestedLeafDecoder::is_repeated);
        let any_sparse = self.leaves.iter().any(NestedLeafDecoder::is_sparse);
        let mode = choose_read_mode(sel, n, any_repeated, any_sparse);

        match mode {
            ReadMode::Full => {
                let col = self.read_ir(n)?;
                let consumed = col.len();
                return Ok((col, consumed));
            }
            ReadMode::Empty => {
                let skipped = self.defer_or_skip_tail(n)?;
                let empty = self.read_ir(0)?;
                return Ok((empty, skipped));
            }
            ReadMode::FullCompact => {
                let m = sel
                    .as_mask_slice()
                    .expect("FullCompact requires a Mask window")
                    .subslice(0, n);
                let (first, last) = m.selected_bounds().map_or((0, n), |b| (b.start, b.end));
                let skipped = self.flush_pending_skip(first)?;
                if skipped < first {
                    let empty = self.read_ir(0)?;
                    return Ok((empty, skipped));
                }
                let dense = self.read_ir(last - skipped)?;
                let taken = dense.len();
                let sub_sel = sel.slice(skipped, taken);
                let compacted = crate::compact::compact_column(
                    dense,
                    self.field.root.field.data_type(),
                    &sub_sel,
                )?;
                let mut total_consumed = skipped + taken;
                if total_consumed == last && last < n {
                    total_consumed += self.defer_or_skip_tail(n - last)?;
                }
                return Ok((compacted, total_consumed));
            }
            ReadMode::WalkMasked | ReadMode::SparseJump => {}
        }

        let mask = sel
            .as_mask_slice()
            .expect("WalkMasked/SparseJump requires a Mask window")
            .subslice(0, n);
        let selected_count = mask.selected();
        let sparse_hint = selected_count.saturating_mul(8) <= n;
        for leaf in &mut self.leaves {
            leaf.begin_selected(compact_views, selected_count, n);
        }

        let field = Arc::clone(&self.field);
        let field_name = field.root.field.name();
        let rows_differ = |counts: &[usize]| {
            ParquetError::general_fmt(format_args!(
                "The leaves of field {field_name:?} hold different numbers of rows: {counts:?}"
            ))
        };

        let any_flat = self.leaves.iter().any(|l| !l.is_repeated());

        let mut pos = 0usize;
        let mut emitted_rows = 0usize;
        let mut used_bytes = 0u64;
        let mut stopped_early = false;

        if mode == ReadMode::WalkMasked {
            // Skip any leading unselected gap (coalesced with prior window's
            // pending tail skip) so row 0 of the batch sits on a surviving
            // row for exact `max_row_bytes` enforcement.
            let first = mask.selected_bounds().map_or(n, |b| b.start);
            if first > 0 || !self.pending_skip.is_empty() {
                let skipped = self.flush_pending_skip(first)?;
                pos += skipped;
                if skipped < first {
                    stopped_early = true;
                }
            }

            // Enforce exact `max_row_bytes` on the first surviving row before
            // entering the batched chunk loop.
            if !stopped_early && pos < n && any_repeated {
                match plan_selected_run(&mut self.leaves, 1, 0, 0, &self.budget, false, field_name)?
                {
                    SelectedRunPlan::Take(take) => {
                        let mut taken_first = None;
                        for leaf in &mut self.leaves {
                            let t = leaf.take_selected(take)?;
                            if let Some(prev) = taken_first {
                                if t != prev {
                                    return Err(rows_differ(&[prev, t]));
                                }
                            } else {
                                taken_first = Some(t);
                            }
                        }
                        let taken = taken_first.unwrap_or(0);
                        pos += taken;
                        emitted_rows += taken;
                        used_bytes = self
                            .leaves
                            .iter()
                            .map(NestedLeafDecoder::selected_bytes)
                            .fold(0, u64::saturating_add);
                        if taken == 0 {
                            stopped_early = true;
                        }
                    }
                    SelectedRunPlan::BudgetFull | SelectedRunPlan::Ended => {
                        stopped_early = true;
                    }
                }
            }

            let min_row_weight = field.weight().max(1);
            while !stopped_early && pos < n {
                let rem_mask = mask.subslice(pos, n - pos);
                if rem_mask.is_empty() {
                    break;
                }
                let max_sel = if emitted_rows == 0 {
                    let est = min_row_weight;
                    usize::try_from(self.budget.target / est)
                        .unwrap_or(usize::MAX)
                        .clamp(1, 8192)
                } else {
                    if used_bytes >= self.budget.target {
                        stopped_early = true;
                        break;
                    }
                    let remaining = self.budget.target - used_bytes;
                    let est_per_row = (used_bytes / emitted_rows as u64).max(min_row_weight);
                    if remaining < est_per_row {
                        stopped_early = true;
                        break;
                    }
                    usize::try_from(remaining / est_per_row)
                        .unwrap_or(usize::MAX)
                        .clamp(1, 8192)
                };
                let chunk_rows = rem_mask.prefix_for_selected(max_sel);
                let chunk_mask = rem_mask.subslice(0, chunk_rows);
                let mut consumed_first = None;
                for leaf in &mut self.leaves {
                    let c = leaf.take_selected_mask(chunk_mask, self.budget.max_row)?;
                    if let Some(prev) = consumed_first {
                        if c != prev {
                            return Err(rows_differ(&[prev, c]));
                        }
                    } else {
                        consumed_first = Some(c);
                    }
                }
                let consumed = consumed_first.unwrap_or(0);
                emitted_rows += chunk_mask.subslice(0, consumed).selected();
                pos += consumed;
                used_bytes = self
                    .leaves
                    .iter()
                    .map(NestedLeafDecoder::selected_bytes)
                    .fold(0, u64::saturating_add);
                if consumed < chunk_rows {
                    stopped_early = true;
                    break;
                }
            }

            if !stopped_early && pos < n {
                pos += self.defer_or_skip_tail(n - pos)?;
            }
        } else {
            if !self.pending_skip.is_empty() {
                self.flush_pending_skip(0)?;
            }
            // Ultra-sparse path (`< 5%` selectivity with large gaps): advance
            // repeated leaves per run and process non-repeated sibling leaves
            // in one single-pass `take_selected_mask` over `0..pos`.
            let mut stopped_at_eof = false;
            let flat_row_bytes: u64 = self
                .leaves
                .iter()
                .filter(|l| !l.is_repeated())
                .map(|l| l.bytes(1))
                .fold(0, u64::saturating_add);

            for run in mask.iter_runs() {
                let gap = run.start - pos;
                if gap > 0 {
                    let mut skipped_first = None;
                    for leaf in &mut self.leaves {
                        if !leaf.is_repeated() {
                            continue;
                        }
                        let s = leaf.skip(gap)?;
                        if let Some(first) = skipped_first {
                            if s != first {
                                return Err(rows_differ(&[first, s]));
                            }
                        } else {
                            skipped_first = Some(s);
                        }
                    }
                    let skipped = skipped_first.unwrap_or(0);
                    pos += skipped;
                    if skipped < gap {
                        stopped_early = true;
                        stopped_at_eof = true;
                        break;
                    }
                }

                let run_len = run.end - run.start;
                let take = match plan_selected_run(
                    &mut self.leaves,
                    run_len,
                    emitted_rows,
                    used_bytes,
                    &self.budget,
                    sparse_hint,
                    field_name,
                )? {
                    SelectedRunPlan::Take(rows) => rows,
                    SelectedRunPlan::BudgetFull => {
                        stopped_early = true;
                        break;
                    }
                    SelectedRunPlan::Ended => {
                        stopped_early = true;
                        stopped_at_eof = true;
                        break;
                    }
                };

                let mut taken_first = None;
                for leaf in &mut self.leaves {
                    if !leaf.is_repeated() {
                        continue;
                    }
                    let t = leaf.take_selected(take)?;
                    if let Some(first) = taken_first {
                        if t != first {
                            return Err(rows_differ(&[first, t]));
                        }
                    } else {
                        taken_first = Some(t);
                    }
                }
                let taken = taken_first.unwrap_or(0);
                pos += taken;
                emitted_rows += taken;
                let rep_bytes: u64 = self
                    .leaves
                    .iter()
                    .filter(|l| l.is_repeated())
                    .map(NestedLeafDecoder::selected_bytes)
                    .fold(0, u64::saturating_add);
                used_bytes =
                    rep_bytes.saturating_add((emitted_rows as u64).saturating_mul(flat_row_bytes));
                if taken < run_len {
                    stopped_early = true;
                    break;
                }
            }

            if !stopped_early && pos < n {
                let tail = n - pos;
                let mut skipped_first = None;
                for leaf in &mut self.leaves {
                    if !leaf.is_repeated() {
                        continue;
                    }
                    let s = leaf.skip(tail)?;
                    if let Some(first) = skipped_first {
                        if s != first {
                            return Err(rows_differ(&[first, s]));
                        }
                    } else {
                        skipped_first = Some(s);
                    }
                }
                let skipped = skipped_first.unwrap_or(0);
                pos += skipped;
                if skipped < tail {
                    stopped_at_eof = true;
                }
            }

            if any_flat {
                let flat_mask = mask.subslice(0, pos);
                for leaf in &mut self.leaves {
                    if leaf.is_repeated() {
                        continue;
                    }
                    let c = leaf.take_selected_mask(flat_mask, self.budget.max_row)?;
                    if c != pos {
                        return Err(rows_differ(&[pos, c]));
                    }
                    if stopped_at_eof && leaf.rows_left() > 0 {
                        // Repeated leaves reached EOF early while this flat
                        // sibling still has rows remaining.
                        let extra = leaf.skip(1)?;
                        if extra > 0 {
                            return Err(rows_differ(&[pos, pos + extra]));
                        }
                    }
                }
            }
        }

        for (leaf, batch) in self.leaves.iter_mut().zip(&mut self.batches) {
            leaf.finish_selected(batch)?;
        }
        if self.batches.iter().any(|b| b.rows != emitted_rows) {
            let counts: Vec<usize> = self.batches.iter().map(|b| b.rows).collect();
            return Err(self.rows_differ(&counts));
        }
        let levels: Vec<LeafLevels<'_>> =
            self.leaves.iter().map(NestedLeafDecoder::levels).collect();
        let array = assemble::assemble(
            &self.field.root,
            &self.field.leaves,
            &levels,
            &mut self.batches,
            &mut self.scratch,
        )?;
        let most = levels.iter().map(|l| l.len).max().unwrap_or(0);
        if array.len() != emitted_rows {
            return Err(ParquetError::general_fmt(format_args!(
                "The levels of field {:?} make {} values of {emitted_rows} rows",
                self.name(),
                array.len()
            )));
        }
        self.scratch
            .release(KEEP_BYTES.max(most.saturating_mul(4 * 8)));
        Ok((array, pos))
    }

    /// Skips the next rows, at most `n`, and returns how many it skipped:
    /// fewer only at the end of the chunks.
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
        self.planned = None;
        self.flush_pending_skip(n)
    }

    /// The rows of the row group not read or skipped yet.
    pub(crate) fn rows_left(&self) -> u64 {
        self.leaves
            .iter()
            .map(NestedLeafDecoder::rows_left)
            .min()
            .unwrap_or(0)
            .saturating_sub(self.pending_skip.rows() as u64)
    }

    /// Returns and resets page-level counters across all leaves since the last call.
    pub(crate) fn take_page_metrics(&mut self) -> PageMetrics {
        let mut metrics = PageMetrics::default();
        for leaf in &mut self.leaves {
            metrics.add(leaf.take_page_metrics());
        }
        metrics
    }

    /// Appends additional sparse data pages to the leaf whose Parquet column
    /// index is `leaf_col`.
    pub(crate) fn push_sparse_pages(&mut self, leaf_col: usize, pages: Vec<SparsePage>) {
        for (nested_leaf, decoder) in self.field.leaves.iter().zip(&mut self.leaves) {
            if nested_leaf.column == leaf_col {
                decoder.push_sparse_pages(pages);
                return;
            }
        }
    }

    /// The estimated bytes the leaves hold ahead, with the value bytes if
    /// `values`, for tests.
    #[cfg(test)]
    pub(crate) fn held(&self, values: bool) -> u64 {
        self.leaves.iter().map(|l| l.held(values)).sum()
    }

    /// The estimated bytes of the next `rows` rows, for tests.
    #[cfg(test)]
    pub(crate) fn bytes(&self, rows: usize) -> u64 {
        self.leaves.iter().map(|l| l.bytes(rows)).sum()
    }

    /// The levels in the buffer of levels ahead of each leaf, and the room
    /// it holds, for tests.
    #[cfg(test)]
    pub(crate) fn ahead_buffers(&self) -> Vec<(usize, usize)> {
        self.leaves
            .iter()
            .map(NestedLeafDecoder::ahead_buffer)
            .collect()
    }

    /// The levels the leaves decoded so far, for tests.
    #[cfg(test)]
    pub(crate) fn decoded(&self) -> Vec<u64> {
        self.leaves.iter().map(NestedLeafDecoder::decoded).collect()
    }
}
