//! Assembles selected rows into output batches.
//!
//! [`OutputPlan`] describes the projected file columns and any virtual
//! columns that follow them. [`OutputBuffer`] holds rows ready to return
//! so a batch can span several decode windows.

use std::collections::VecDeque;
use std::sync::Arc;

use par1_format::errors::Result;
use par1_ir::IrBatch;
use par1_ir::schema::IrSchema;

use super::virtual_columns::VirtualColumnPlan;

/// Immutable output-column shape shared by a row-group decode: final output
/// schema, physical output column count, and optional virtual-column plan.
#[derive(Debug, Clone)]
pub(crate) struct OutputPlan {
    schema: Arc<IrSchema>,
    physical_columns: usize,
    virtual_columns: Option<Arc<VirtualColumnPlan>>,
}

impl OutputPlan {
    #[inline]
    pub(crate) fn new(
        schema: Arc<IrSchema>,
        physical_columns: usize,
        virtual_columns: Option<Arc<VirtualColumnPlan>>,
    ) -> Self {
        Self {
            schema,
            physical_columns,
            virtual_columns,
        }
    }

    #[inline]
    pub(crate) fn schema(&self) -> &Arc<IrSchema> {
        &self.schema
    }

    #[inline]
    pub(crate) fn physical_columns(&self) -> usize {
        self.physical_columns
    }

    #[inline]
    pub(crate) fn virtual_columns(&self) -> Option<&VirtualColumnPlan> {
        self.virtual_columns.as_deref()
    }

    /// Total output columns emitted per batch (`physical + virtual`).
    #[inline]
    pub(crate) fn total_columns(&self) -> usize {
        self.physical_columns
            + self
                .virtual_columns
                .as_deref()
                .map_or(0, VirtualColumnPlan::len)
    }

    /// Whether emitted batches carry zero columns (`Columns::None` without
    /// virtual columns), enabling the single-batch-per-row-group row-count
    /// shortcut.
    #[inline]
    pub(crate) fn is_zero_column(&self) -> bool {
        self.physical_columns == 0 && self.virtual_columns.is_none()
    }
}

/// Buffered ready output for one [`RowGroupDecoder`](super::RowGroupDecoder):
/// queued batches (with O(1) cached row count) when columns are projected, or
/// a single coalesced row count for zero-column (`Columns::None`) reads.
#[derive(Debug)]
pub(super) enum OutputBuffer {
    Batches {
        batches: VecDeque<IrBatch>,
        rows: usize,
    },
    ProjectionNone {
        rows: usize,
    },
}

impl OutputBuffer {
    pub(super) fn new(is_zero_column: bool) -> Self {
        if is_zero_column {
            Self::ProjectionNone { rows: 0 }
        } else {
            Self::Batches {
                batches: VecDeque::new(),
                rows: 0,
            }
        }
    }

    /// Pops the next queued batch when columns are projected. Always returns
    /// `None` for zero-column output so incremental filtering never emits a
    /// partial 0-column count mid-row-group.
    pub(super) fn pop_batch(&mut self) -> Option<IrBatch> {
        match self {
            Self::Batches { batches, rows } => {
                let batch = batches.pop_front()?;
                *rows -= batch.num_rows();
                Some(batch)
            }
            Self::ProjectionNone { .. } => None,
        }
    }

    pub(super) fn push_batch(&mut self, batch: IrBatch) {
        let num_rows = batch.num_rows();
        match self {
            Self::Batches { batches, rows } => {
                *rows += num_rows;
                batches.push_back(batch);
            }
            Self::ProjectionNone { rows } => {
                *rows += num_rows;
            }
        }
    }

    #[inline]
    pub(super) fn ready_rows(&self) -> usize {
        match self {
            Self::Batches { rows, .. } | Self::ProjectionNone { rows } => *rows,
        }
    }

    pub(super) fn trim(&mut self, max_rows: usize) {
        match self {
            Self::Batches { batches, rows } => {
                if max_rows >= *rows {
                    return;
                }
                *rows = trim_batch_queue(batches, max_rows);
            }
            Self::ProjectionNone { rows } => {
                *rows = (*rows).min(max_rows);
            }
        }
    }

    pub(super) fn carry_projection_none(&mut self, add_rows: usize) {
        match self {
            Self::ProjectionNone { rows } => {
                *rows += add_rows;
            }
            Self::Batches { .. } => {
                debug_assert_eq!(
                    add_rows, 0,
                    "carry_projection_none called with output columns"
                );
            }
        }
    }

    pub(super) fn take_projection_none_raw(&mut self) -> usize {
        match self {
            Self::ProjectionNone { rows } => std::mem::take(rows),
            Self::Batches { .. } => 0,
        }
    }

    pub(super) fn take_projection_none(
        &mut self,
        schema: &Arc<IrSchema>,
    ) -> Result<Option<IrBatch>> {
        let rows = self.take_projection_none_raw();
        if rows == 0 {
            return Ok(None);
        }
        Ok(Some(IrBatch::try_new(
            Arc::clone(schema),
            Vec::new(),
            rows,
        )?))
    }
}

fn trim_batch_queue(batches: &mut VecDeque<IrBatch>, max_rows: usize) -> usize {
    let mut keep = max_rows;
    let mut kept_rows = 0usize;
    let mut trimmed = VecDeque::new();
    while let Some(batch) = batches.pop_front() {
        if keep == 0 {
            break;
        }
        let n = batch.num_rows();
        if n <= keep {
            keep -= n;
            kept_rows += n;
            trimmed.push_back(batch);
        } else {
            trimmed.push_back(batch.into_slice(0, keep).expect("trim fits batch"));
            kept_rows += keep;
            keep = 0;
        }
    }
    *batches = trimmed;
    kept_rows
}
