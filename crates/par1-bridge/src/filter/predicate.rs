//! Testing a filter against the columns in a projected batch.
//!
//! A scan can return just a user ID while filtering on country and score.
//! The reader supplies the filter with its own batch, where those columns
//! can occupy different positions from the ones in the file's output schema.
//!
//! [`BatchProjection`] collects the required columns before assigning batch
//! positions. Once the selection is complete, each [`FieldPath`] maps to a
//! [`BatchColumn`], including any changes to the positions of struct children.
//!
//! [`BatchPredicate`] combines the results for each row. A nested field
//! inherits nulls from its enclosing structs, so a comparison can be unknown
//! even when the field's own buffer contains a value.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::schema::{IrType, ParquetField, ParquetFieldKind};
use par1_ir::{BitBuf, BitSlice, IrBatch, IrColumn, IrData};
use par1_reader::{
    BatchFilter, ColumnPredicate, ColumnSelector, Columns, CompiledCondition, ScanFilter,
    ValuePredicate,
};

use super::FilterExpr;
use super::binding::{BoundTarget, ColumnUse, FieldPath, FilterSchema, VirtualKey};
use super::mask::{TruthMask, bit_and};

/// A condition that needs a batch of decoded columns.
///
/// A compound expression still needs its columns bound. A standalone group
/// null check carries the target and condition already prepared during
/// lowering.
pub(super) enum ResidualExpr<'a> {
    Expr(&'a FilterExpr),
    /// Standalone non-pushdown condition (group nullability check) already
    /// bound and compiled during lowering, avoiding a second schema bind.
    BoundCondition {
        target: BoundTarget,
        condition: CompiledCondition,
    },
}

/// Compiles `residual` into a [`ScanFilter::Batch`] backed by a [`BatchPredicate`].
pub(super) fn compile_residual(
    residual: ResidualExpr<'_>,
    schema: FilterSchema<'_>,
) -> Result<ScanFilter> {
    let mut projection = BatchProjection::new(schema);
    let root = match residual {
        ResidualExpr::Expr(expr) => compile_expr(expr, &mut projection)?,
        ResidualExpr::BoundCondition { target, condition } => {
            let (slot, _, _) = projection.register_target(target);
            // Group nullability checks (`IsNull` / `IsNotNull`) are always two-valued.
            BoundNode::Column(Box::new(BoundLeaf {
                slot,
                condition,
                is_not_null: None,
            }))
        }
    };
    Ok(projection.finish(root))
}

/// The position of a field in the batch supplied to a filter.
///
/// Both the top-level index and the path through nested structs refer to
/// the projected batch. They can differ from the original [`FieldPath`].
#[derive(Debug)]
struct BatchColumn {
    index: usize,
    path: Vec<usize>,
}

/// A comparison or null check on one projected column.
///
/// For comparisons that can yield an unknown result, a second condition
/// determines which rows have a value. Both conditions account for nulls
/// in enclosing structs.
#[derive(Debug)]
struct BoundColumnPredicate {
    column: BatchColumn,
    condition: CompiledCondition,
    /// Present when SQL three-valued evaluation needs the column's effective
    /// validity mask (`None` for virtual columns and two-valued
    /// `IsNull`/`IsNotNull`/`.or_null()`).
    is_not_null: Option<CompiledCondition>,
}

impl BoundColumnPredicate {
    fn mask(&self, batch: &IrBatch) -> Result<TruthMask> {
        let root_col = batch
            .column(self.column.index)
            .ok_or_else(|| ParquetError::general("Filter batch column index out of bounds"))?;
        let (leaf_col, ancestor) = if self.column.path.is_empty() {
            (BorrowedOrOwned::Borrowed(root_col), Ancestor::None)
        } else {
            extract_struct_leaf(root_col, &self.column.path)?
        };
        let ancestor_slice = ancestor.as_slice();
        let val = self.condition.evaluate(leaf_col.as_ref(), ancestor_slice)?;
        let known = match &self.is_not_null {
            Some(non_null) => Some(non_null.evaluate(leaf_col.as_ref(), ancestor_slice)?),
            None => None,
        };
        Ok(TruthMask::new(val, known))
    }
}

/// A boolean expression ready to run on a projected batch.
///
/// Each branch produces a [`TruthMask`] so that negation and combinations
/// of conditions retain unknown results. Only the outer [`BatchFilter`]
/// converts the result into a bitmap of rows to keep.
#[derive(Debug)]
enum BatchPredicate {
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
    Column(Box<BoundColumnPredicate>),
}

impl BatchPredicate {
    fn mask(&self, batch: &IrBatch) -> Result<TruthMask> {
        let len = batch.num_rows();
        match self {
            Self::And(children) => {
                let Some((first, rest)) = children.split_first() else {
                    return Ok(TruthMask::constant(len, true));
                };
                let mut acc = first.mask(batch)?;
                for child in rest {
                    let rhs = child.mask(batch)?;
                    acc = acc.and(&rhs);
                }
                Ok(acc)
            }
            Self::Or(children) => {
                let Some((first, rest)) = children.split_first() else {
                    return Ok(TruthMask::constant(len, false));
                };
                let mut acc = first.mask(batch)?;
                for child in rest {
                    let rhs = child.mask(batch)?;
                    acc = acc.or(&rhs);
                }
                Ok(acc)
            }
            Self::Not(inner) => Ok(inner.mask(batch)?.not()),
            Self::Column(col_pred) => col_pred.mask(batch),
        }
    }
}

impl BatchFilter for BatchPredicate {
    fn filter(&self, batch: &IrBatch) -> Result<BitBuf> {
        Ok(self.mask(batch)?.into_selection())
    }
}

/// A column reference waiting for the final filter batch layout.
///
/// Physical fields retain their schema paths. Virtual columns have a stable
/// relative order, but their absolute positions depend on how many physical
/// columns the batch contains.
enum ProjectedSlot {
    Physical(FieldPath),
    Virtual(usize),
}

/// A compiled condition paired with its provisional column position.
struct BoundLeaf {
    slot: ProjectedSlot,
    condition: CompiledCondition,
    is_not_null: Option<CompiledCondition>,
}

/// A predicate tree whose columns are bound but whose batch layout is
/// still being assembled.
enum BoundNode {
    And(Vec<Self>),
    Or(Vec<Self>),
    Not(Box<Self>),
    Column(Box<BoundLeaf>),
}

/// The set of columns needed by one batch predicate.
///
/// Each condition registers its physical leaves or virtual columns. Once
/// all conditions have registered, [`Self::finish`] places physical fields
/// in schema order and appends distinct virtual columns in order of first
/// use. It then translates each field path into the resulting batch layout.
struct BatchProjection<'a> {
    schema: FilterSchema<'a>,
    selected_leaves: Vec<bool>,
    virtual_order: Vec<VirtualKey>,
    virtual_selectors: Vec<ColumnSelector>,
}

impl<'a> BatchProjection<'a> {
    fn new(schema: FilterSchema<'a>) -> Self {
        Self {
            schema,
            selected_leaves: vec![false; schema.file().parquet_schema().num_columns()],
            virtual_order: Vec::new(),
            virtual_selectors: Vec::new(),
        }
    }

    fn bind_slot(
        &mut self,
        selector: &ColumnSelector,
        usage: ColumnUse,
    ) -> Result<(ProjectedSlot, IrType, bool)> {
        let target = self.schema.bind(selector, usage)?.into_target();
        Ok(self.register_target(target))
    }

    fn register_target(&mut self, target: BoundTarget) -> (ProjectedSlot, IrType, bool) {
        match target {
            BoundTarget::Virtual { key, selector } => {
                let slot_index =
                    if let Some(pos) = self.virtual_order.iter().position(|k| k == &key) {
                        pos
                    } else {
                        let pos = self.virtual_order.len();
                        self.virtual_order.push(key);
                        self.virtual_selectors.push(selector);
                        pos
                    };
                (ProjectedSlot::Virtual(slot_index), IrType::Int64, true)
            }
            BoundTarget::Primitive {
                path,
                data_type,
                leaf,
            } => {
                self.selected_leaves[leaf] = true;
                let compile_type = self.schema.compile_type_for_leaf(leaf, &data_type);
                (ProjectedSlot::Physical(path), compile_type, false)
            }
            BoundTarget::Group {
                path,
                data_type,
                anchor_leaf,
            } => {
                self.selected_leaves[anchor_leaf] = true;
                (ProjectedSlot::Physical(path), data_type, false)
            }
        }
    }

    fn finish(self, root: BoundNode) -> ScanFilter {
        let roots = self.schema.file().leaf_mapping().fields();
        let mut root_batch_indices = vec![None; roots.len()];
        let mut num_physical_cols = 0usize;
        for (idx, field) in roots.iter().enumerate() {
            if any_selected(field, &self.selected_leaves) {
                root_batch_indices[idx] = Some(num_physical_cols);
                num_physical_cols += 1;
            }
        }

        let mut selectors = Vec::new();
        for (leaf, &is_sel) in self.selected_leaves.iter().enumerate() {
            if is_sel {
                selectors.push(ColumnSelector::Leaf(leaf));
            }
        }
        selectors.extend(self.virtual_selectors);

        let columns = if selectors.is_empty() {
            Columns::None
        } else {
            Columns::Selectors(selectors)
        };

        let predicate = project_node(
            root,
            roots,
            &self.selected_leaves,
            &root_batch_indices,
            num_physical_cols,
        );
        ScanFilter::Batch {
            columns,
            filter: Arc::new(predicate),
        }
    }
}

fn compile_condition(
    cond: &ColumnPredicate,
    projection: &mut BatchProjection<'_>,
) -> Result<BoundNode> {
    let usage = ColumnUse::for_predicate(&cond.predicate);
    let (slot, data_type, is_virtual) = projection.bind_slot(&cond.column, usage)?;
    let condition = CompiledCondition::compile_with_semantics(
        &data_type,
        &cond.predicate,
        cond.null_allowed,
        cond.semantics,
    )?;
    let is_not_null = if is_virtual || usage == ColumnUse::NullCheck || cond.null_allowed {
        None
    } else {
        Some(CompiledCondition::compile(
            &data_type,
            &ValuePredicate::IsNotNull,
            false,
        )?)
    };
    Ok(BoundNode::Column(Box::new(BoundLeaf {
        slot,
        condition,
        is_not_null,
    })))
}

fn compile_expr(expr: &FilterExpr, projection: &mut BatchProjection<'_>) -> Result<BoundNode> {
    match expr {
        FilterExpr::And(children) => {
            let mut out = Vec::with_capacity(children.len());
            for child in children {
                out.push(compile_expr(child, projection)?);
            }
            Ok(BoundNode::And(out))
        }
        FilterExpr::Or(children) => {
            let mut out = Vec::with_capacity(children.len());
            for child in children {
                out.push(compile_expr(child, projection)?);
            }
            Ok(BoundNode::Or(out))
        }
        FilterExpr::Not(inner) => Ok(BoundNode::Not(Box::new(compile_expr(inner, projection)?))),
        FilterExpr::Condition(cond) => compile_condition(cond, projection),
    }
}

fn project_node(
    node: BoundNode,
    roots: &[ParquetField],
    selected_leaves: &[bool],
    root_batch_indices: &[Option<usize>],
    num_physical_cols: usize,
) -> BatchPredicate {
    match node {
        BoundNode::And(children) => BatchPredicate::And(
            children
                .into_iter()
                .map(|c| {
                    project_node(
                        c,
                        roots,
                        selected_leaves,
                        root_batch_indices,
                        num_physical_cols,
                    )
                })
                .collect(),
        ),
        BoundNode::Or(children) => BatchPredicate::Or(
            children
                .into_iter()
                .map(|c| {
                    project_node(
                        c,
                        roots,
                        selected_leaves,
                        root_batch_indices,
                        num_physical_cols,
                    )
                })
                .collect(),
        ),
        BoundNode::Not(inner) => BatchPredicate::Not(Box::new(project_node(
            *inner,
            roots,
            selected_leaves,
            root_batch_indices,
            num_physical_cols,
        ))),
        BoundNode::Column(leaf) => {
            let BoundLeaf {
                slot,
                condition,
                is_not_null,
            } = *leaf;
            let column = match slot {
                ProjectedSlot::Physical(field_path) => BatchColumn {
                    index: root_batch_indices[field_path.root]
                        .expect("selected physical target root must be projected"),
                    path: project_struct_path(
                        &roots[field_path.root],
                        &field_path.children,
                        selected_leaves,
                    ),
                },
                ProjectedSlot::Virtual(slot_index) => BatchColumn {
                    index: num_physical_cols + slot_index,
                    path: Vec::new(),
                },
            };
            BatchPredicate::Column(Box::new(BoundColumnPredicate {
                column,
                condition,
                is_not_null,
            }))
        }
    }
}

fn any_selected(node: &ParquetField, selected: &[bool]) -> bool {
    let mut stack = vec![node];
    while let Some(cur) = stack.pop() {
        match cur.kind() {
            ParquetFieldKind::Primitive { leaf } => {
                if selected.get(*leaf).copied().unwrap_or(false) {
                    return true;
                }
            }
            ParquetFieldKind::Struct { children } => stack.extend(children.iter()),
            ParquetFieldKind::List { element } => stack.push(element),
            ParquetFieldKind::Map { key, value } => {
                stack.push(key);
                stack.push(value);
            }
        }
    }
    false
}

/// Maps original struct child-index coordinates to projected child indices
/// matching `par1-ir`'s schema projection order.
fn project_struct_path(root: &ParquetField, orig_path: &[usize], selected: &[bool]) -> Vec<usize> {
    let mut projected = Vec::with_capacity(orig_path.len());
    let mut cur = root;
    for &orig_idx in orig_path {
        let ParquetFieldKind::Struct { children } = cur.kind() else {
            unreachable!("FieldPath::children only traverses Struct nodes");
        };
        let proj_idx = children[..orig_idx]
            .iter()
            .filter(|child| any_selected(child, selected))
            .count();
        projected.push(proj_idx);
        cur = &children[orig_idx];
    }
    projected
}

/// A nested column aligned with the rows of its enclosing struct.
///
/// An aligned column can be borrowed directly. A narrower window needs an
/// owned slice that still shares the underlying buffers.
enum BorrowedOrOwned<'a> {
    Borrowed(&'a IrColumn),
    Owned(Box<IrColumn>),
}

impl BorrowedOrOwned<'_> {
    fn as_ref(&self) -> &IrColumn {
        match self {
            Self::Borrowed(c) => c,
            Self::Owned(c) => c,
        }
    }
}

/// The combined validity of the structs enclosing a nested field.
///
/// The first bitmap with nulls can be borrowed. Intersecting it with another
/// bitmap produces an owned result. With no ancestor nulls, the field's
/// own validity is sufficient.
enum Ancestor<'a> {
    None,
    Borrowed(BitSlice<'a>),
    Owned(BitBuf),
}

impl<'a> Ancestor<'a> {
    fn intersect(&mut self, own: BitSlice<'a>) {
        match self {
            Self::None => *self = Self::Borrowed(own),
            Self::Borrowed(prev) => *self = Self::Owned(bit_and(*prev, own)),
            Self::Owned(prev) => *self = Self::Owned(bit_and(prev.mask(), own)),
        }
    }

    fn as_slice(&self) -> Option<BitSlice<'_>> {
        match self {
            Self::None => None,
            Self::Borrowed(s) => Some(*s),
            Self::Owned(b) => Some(b.mask()),
        }
    }
}

fn extract_struct_leaf<'a>(
    root_col: &'a IrColumn,
    path: &[usize],
) -> Result<(BorrowedOrOwned<'a>, Ancestor<'a>)> {
    let mut cur_col = root_col;
    let mut base = 0usize;
    let len = root_col.len();
    let mut ancestor = Ancestor::None;

    for &child_idx in path {
        let IrData::Struct { fields: cols, .. } = cur_col.data() else {
            return Err(ParquetError::general(
                "Projected batch column does not match struct filter path",
            ));
        };
        if let Some(own) = cur_col.mask() {
            let own = own
                .window(base, len)
                .map_err(|_| ParquetError::general("Invalid struct validity window"))?;
            if own.null_count() != 0 {
                ancestor.intersect(own);
            }
        }
        base = base
            .checked_add(cur_col.offset())
            .ok_or_else(|| ParquetError::general("Struct offset overflow"))?;
        cur_col = cols.get(child_idx).ok_or_else(|| {
            ParquetError::general("Projected struct column child index out of bounds")
        })?;
    }

    let leaf = if base == 0 && cur_col.len() == len {
        BorrowedOrOwned::Borrowed(cur_col)
    } else {
        let sliced = cur_col
            .slice(base, len)
            .map_err(|_| ParquetError::general("Invalid nested leaf slice"))?;
        BorrowedOrOwned::Owned(Box::new(sliced))
    };
    Ok((leaf, ancestor))
}
