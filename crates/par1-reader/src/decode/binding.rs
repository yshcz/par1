//! Bound output/filter columns, filter program bindings, column usage flags,
//! and global row-budget tracking.

use std::sync::Arc;

use par1_format::schema::ColumnDescriptor;
use par1_ir::schema::{IrSchema, IrType};

use crate::nested::NestedField;

/// How a bound column or leaf chunk is used by this read (2-bit
/// `FILTER | OUTPUT` flags).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ColumnUsage(u8);

impl ColumnUsage {
    const FILTER_BIT: u8 = 1 << 0;
    const OUTPUT_BIT: u8 = 1 << 1;

    /// Decoded only for filter evaluation; omitted from output batches.
    pub(crate) const FILTER: Self = Self(Self::FILTER_BIT);
    /// Decoded only after filters leave surviving rows in a window; skipped in
    /// O(1) via `pending_skips` across eliminated windows.
    pub(crate) const OUTPUT: Self = Self(Self::OUTPUT_BIT);
    /// Matches both filter and output leaves.
    pub(crate) const ALL: Self = Self(Self::FILTER_BIT | Self::OUTPUT_BIT);

    #[inline]
    pub(crate) const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub(crate) const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub(crate) const fn has_filter(self) -> bool {
        (self.0 & Self::FILTER_BIT) != 0
    }

    #[inline]
    pub(crate) const fn has_output(self) -> bool {
        (self.0 & Self::OUTPUT_BIT) != 0
    }

    #[inline]
    pub(crate) const fn is_filter_only(self) -> bool {
        self.0 == Self::FILTER_BIT
    }

    #[inline]
    pub(crate) const fn is_output_only(self) -> bool {
        self.0 == Self::OUTPUT_BIT
    }
}

impl std::fmt::Debug for ColumnUsage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Self::FILTER_BIT => f.write_str("ColumnUsage::FILTER"),
            Self::OUTPUT_BIT => f.write_str("ColumnUsage::OUTPUT"),
            x if x == (Self::FILTER_BIT | Self::OUTPUT_BIT) => {
                f.write_str("ColumnUsage::FILTER_AND_OUTPUT")
            }
            other => f.debug_tuple("ColumnUsage").field(&other).finish(),
        }
    }
}

/// A physical Parquet leaf column bound to a projected or filter column.
#[derive(Debug)]
pub(crate) struct BoundLeaf {
    /// The leaf column index in the Parquet schema.
    pub(crate) leaf: usize,
    pub(crate) descriptor: Arc<ColumnDescriptor>,
}

/// A logical column of a read (output or filter-only): the leaves it decodes,
/// the native column type, and for a nested field how its leaves are assembled.
#[derive(Debug)]
pub(crate) struct BoundColumn {
    /// The leaves, in schema order: one for a flat column, those of `nested`
    /// for a nested field.
    pub(crate) leaves: Vec<BoundLeaf>,
    /// The type of the field in the projected/filter schema.
    pub(crate) ir_type: IrType,
    /// The tree of a nested field; `None` for a flat column.
    pub(crate) nested: Option<Arc<NestedField>>,
    /// Whether this column is used for filtering, output, or both.
    pub(crate) usage: ColumnUsage,
}

impl BoundColumn {
    /// The flat column of the leaf `leaf`, of the schema's column `descriptor`,
    /// read as `ir_type`, with usage [`ColumnUsage::OUTPUT`].
    pub(crate) fn flat(leaf: usize, descriptor: Arc<ColumnDescriptor>, ir_type: IrType) -> Self {
        Self {
            leaves: vec![BoundLeaf { leaf, descriptor }],
            ir_type,
            nested: None,
            usage: ColumnUsage::OUTPUT,
        }
    }

    /// The name of the column, for errors: its path in the Parquet schema for
    /// a flat column, the field's name for a nested one.
    pub(super) fn name(&self) -> String {
        match (&self.nested, self.leaves.first()) {
            (Some(field), _) => field.root.field.name().to_owned(),
            (None, Some(leaf)) => leaf.descriptor.path().parts().join("."),
            (None, None) => String::new(),
        }
    }
}

/// Pre-resolved column index binding for one compiled filter program.
#[derive(Debug, Clone)]
pub(crate) enum FilterBinding {
    /// Single-column physical filter (`Predicate`, `Column`, `Dynamic`): reads
    /// `BoundColumn[col_idx]` and walks `struct_path` (empty for flat leaves).
    Single {
        col_idx: usize,
        struct_path: Vec<usize>,
    },
    /// Single-column virtual filter (`VirtualPredicate`, `VirtualDynamic`,
    /// `VirtualColumn`): references no physical [`BoundColumn`].
    Virtual,
    /// Declarative `CompiledFilter::Expr`: evaluates lazily over physical
    /// `col_indices` and virtual columns (or dispatches via per-RG
    /// specialization / implied prefilters using `leaf_bindings`).
    Expr {
        col_indices: Vec<usize>,
        /// Sorted by Parquet leaf index: `(leaf, col_idx, struct_path)` for
        /// every non-repeated primitive leaf inside `col_indices`.
        leaf_bindings: Vec<(usize, usize, Vec<usize>)>,
    },
    /// Multi-column opaque `ScanFilter::Batch`: assembles a native batch with
    /// physical `col_indices` followed by any virtual columns stored on
    /// `CompiledFilter::Batch`.
    Batch {
        schema: Arc<IrSchema>,
        col_indices: Vec<usize>,
    },
}

/// Remaining global offset and row limit threaded explicitly through row-group
/// decoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RowBudget {
    pub(crate) offset: usize,
    pub(crate) limit: Option<usize>,
}
