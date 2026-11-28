//! Nested fields: the tree a projected field is assembled along
//! ([`NestedField`], compiled from `par1_arrow`'s
//! [`ParquetField`]), and the reader of a field ([`NestedReader`]), which
//! reads the same rows from each of its leaves ([`LeafReader`]) and
//! assembles the field's array from their levels and values ([`assemble`]).

mod assemble;

#[cfg(test)]
mod tests;

use std::ops::Range;

use arrow_array::ArrayRef;
use arrow_schema::{DataType, FieldRef, Fields};
use par1_arrow::read_schema::{ParquetField, ParquetFieldKind};
use par1_format::errors::{ParquetError, Result};

use crate::column::{BATCH_LEVEL_BUDGET, LeafBatch, LeafReader, LeafShape};
use assemble::Scratch;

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
    /// The leaf read first, which ends a read early when its rows hold many
    /// levels: the first of those with the most repetition levels.
    pub(crate) pace: usize,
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
        let mut list_defs = Vec::new();
        let root = compile(field, 0, 0, &mut list_defs, &mut leaves)?;
        let pace = leaves
            .iter()
            .enumerate()
            .max_by_key(|(i, l)| (l.shape.max_rep(), std::cmp::Reverse(*i)))
            .map_or(0, |(i, _)| i);
        Ok(Self { root, leaves, pace })
    }
}

/// The node of `field`, whose slots are at `slot_def` and `slot_rep`, below
/// the lists of element levels `list_defs`; appends its leaves to `leaves`.
fn compile(
    field: &ParquetField,
    slot_def: u8,
    slot_rep: u8,
    list_defs: &mut Vec<u8>,
    leaves: &mut Vec<NestedLeaf>,
) -> Result<Node> {
    let (def, rep) = levels(field)?;
    if def < slot_def || usize::from(slot_rep) != list_defs.len() {
        return Err(bad_tree(field));
    }
    let first = leaves.len();
    let kind = match field.kind() {
        ParquetFieldKind::Primitive { leaf } => {
            if rep != slot_rep {
                return Err(bad_tree(field));
            }
            leaves.push(NestedLeaf {
                column: *leaf,
                data_type: field.data_type().clone(),
                shape: LeafShape {
                    max_def: def,
                    list_defs: list_defs.clone(),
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
                .map(|c| compile(c, slot_def, slot_rep, list_defs, leaves))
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
            let element = list_child(field, def, rep, slot_rep, element, list_defs, leaves)?;
            NodeKind::List {
                layout,
                element: Box::new(element),
            }
        }
        ParquetFieldKind::Map { key, value } => {
            let DataType::Map(entries, sorted) = field.data_type() else {
                return Err(bad_tree(field));
            };
            let key = list_child(field, def, rep, slot_rep, key, list_defs, leaves)?;
            let value = list_child(field, def, rep, slot_rep, value, list_defs, leaves)?;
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
/// `list` of levels `def` and `rep` whose slots repeat at `slot_rep`.
fn list_child(
    list: &ParquetField,
    def: u8,
    rep: u8,
    slot_rep: u8,
    child: &ParquetField,
    list_defs: &mut Vec<u8>,
    leaves: &mut Vec<NestedLeaf>,
) -> Result<Node> {
    // An element exists at `def`; an empty list is one below
    if def == 0 || slot_rep.checked_add(1) != Some(rep) {
        return Err(bad_tree(list));
    }
    list_defs.push(def);
    let node = compile(child, def, rep, list_defs, leaves);
    list_defs.pop();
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
/// fixed-size list of another size. Arrays are built with the checked
/// constructors.
#[derive(Debug)]
pub(crate) struct NestedReader {
    field: std::sync::Arc<NestedField>,
    leaves: Vec<LeafReader>,
    batches: Vec<LeafBatch>,
    scratch: Scratch,
    /// The levels of the pace leaf past which a read ends.
    budget: usize,
}

impl NestedReader {
    /// The reader of `field` from `leaves`, one per leaf of `field`, in
    /// order, at the same row.
    pub(crate) fn new(field: std::sync::Arc<NestedField>, leaves: Vec<LeafReader>) -> Self {
        let batches = leaves.iter().map(|_| LeafBatch::default()).collect();
        Self {
            field,
            leaves,
            batches,
            scratch: Scratch::default(),
            budget: BATCH_LEVEL_BUDGET,
        }
    }

    /// The reader with a level budget of `budget` for its pace leaf.
    #[cfg(test)]
    pub(crate) fn with_budget(self, budget: usize) -> Self {
        Self { budget, ..self }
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

    /// Reads the next rows, at most `n`, as an array of the field: fewer at
    /// the end of the chunks, or when they hold more than
    /// [`BATCH_LEVEL_BUDGET`] levels of the leaf with the most repetition
    /// levels (at least one row then).
    pub(crate) fn read(&mut self, n: usize) -> Result<ArrayRef> {
        // The pace leaf may end the read early, at a row start, when its
        // rows hold many levels; the others read as many rows
        let pace = self.field.pace;
        let rows = match (self.leaves.get_mut(pace), self.batches.get_mut(pace)) {
            (Some(leaf), Some(batch)) => {
                leaf.read(n, self.budget, batch)?;
                batch.rows
            }
            _ => n,
        };
        for (i, (leaf, batch)) in self.leaves.iter_mut().zip(&mut self.batches).enumerate() {
            if i != pace {
                leaf.read(rows, usize::MAX, batch)?;
            }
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
        Ok(array)
    }

    /// Skips the next rows, at most `n`, and returns how many it skipped:
    /// fewer only at the end of the chunks.
    pub(crate) fn skip(&mut self, n: usize) -> Result<usize> {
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

    /// The rows of the row group not read or skipped yet.
    pub(crate) fn rows_left(&self) -> u64 {
        self.leaves
            .iter()
            .map(LeafReader::rows_left)
            .min()
            .unwrap_or(0)
    }
}
