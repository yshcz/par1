//! A batch: a schema and the columns of a run of rows.
//!
//! [`IrBatch`] is the unit the reader produces and the writer consumes. The
//! schema is shared ([`Arc<Schema>`]) so that batches of one file do not copy
//! it, and every column has the row count of the batch.

use std::sync::Arc;

use crate::column::IrColumn;
use crate::error::{IrError, Result};
use crate::schema::Schema;

/// A schema, its columns, and the number of rows.
#[derive(Debug)]
pub struct IrBatch {
    schema: Arc<Schema>,
    columns: Vec<IrColumn>,
    row_count: usize,
}

impl IrBatch {
    /// A batch of `columns` with a shared `schema` and `row_count` rows.
    ///
    /// This is a shape-only check: the schema must have one field per
    /// column, aligned by position, and every column must have
    /// `row_count` rows.
    pub fn new(schema: Arc<Schema>, columns: Vec<IrColumn>, row_count: usize) -> Result<Self> {
        let batch = Self {
            schema,
            columns,
            row_count,
        };
        batch.validate_shape()?;
        Ok(batch)
    }

    /// A batch of `columns` with `schema` and `row_count` rows.
    pub fn with_schema(schema: Schema, columns: Vec<IrColumn>, row_count: usize) -> Result<Self> {
        Self::new(Arc::new(schema), columns, row_count)
    }

    fn validate_shape(&self) -> Result<()> {
        if self.columns.len() != self.schema.len() {
            return Err(IrError::length_mismatch(
                "batch columns",
                self.schema.len(),
                self.columns.len(),
            ));
        }
        for column in &self.columns {
            if column.len() != self.row_count {
                return Err(IrError::length_mismatch(
                    "batch rows",
                    self.row_count,
                    column.len(),
                ));
            }
        }
        Ok(())
    }

    /// The schema.
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// The schema, shared.
    #[inline]
    #[must_use]
    pub fn schema_arc(&self) -> &Arc<Schema> {
        &self.schema
    }

    /// The columns, in schema order.
    #[inline]
    #[must_use]
    pub fn columns(&self) -> &[IrColumn] {
        &self.columns
    }

    /// Column `index`, or `None` past the end.
    #[inline]
    #[must_use]
    pub fn column(&self, index: usize) -> Option<&IrColumn> {
        self.columns.get(index)
    }

    /// The number of columns.
    #[inline]
    #[must_use]
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// The number of rows.
    #[inline]
    #[must_use]
    pub const fn row_count(&self) -> usize {
        self.row_count
    }

    /// Whether the batch has no rows.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.row_count == 0
    }

    /// The `len` rows from row `offset` on, with every column sliced.
    pub fn slice(self, offset: usize, len: usize) -> Result<Self> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| IrError::count("batch slice", len, usize::MAX - offset))?;
        if end > self.row_count {
            return Err(IrError::row_range(
                "batch slice",
                offset,
                len,
                self.row_count,
            ));
        }
        let columns = self
            .columns
            .into_iter()
            .map(|column| column.slice(offset, len))
            .collect::<Result<Vec<_>>>()?;
        Self::new(self.schema, columns, len)
    }

    /// The schema, the columns, and the row count, by value.
    #[must_use]
    pub fn into_parts(self) -> (Arc<Schema>, Vec<IrColumn>, usize) {
        (self.schema, self.columns, self.row_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::{ColumnData, Values};
    use crate::schema::{DataType, Field};

    #[test]
    fn batch_slices_owned_columns() {
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));
        let column =
            IrColumn::new(ColumnData::Int32(Values::Owned(vec![1, 2, 3])), 0, 3, None).unwrap();
        assert!(IrBatch::new(Arc::clone(&schema), vec![], 0).is_err());
        let batch = IrBatch::new(Arc::clone(&schema), vec![column], 3)
            .unwrap()
            .slice(2, 1)
            .unwrap();
        assert_eq!(batch.row_count(), 1);
        assert_eq!(batch.column(0).unwrap().offset(), 2);
        assert!(Arc::ptr_eq(batch.schema_arc(), &schema));
    }

    #[test]
    fn zero_columns_can_hold_rows() {
        let batch = IrBatch::with_schema(Schema::default(), vec![], 5).unwrap();
        assert_eq!(batch.slice(1, 2).unwrap().row_count(), 2);
    }
}
