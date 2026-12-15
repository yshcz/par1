//! A batch: a schema and the columns of a run of rows.
//!
//! [`IrBatch`] is the unit the reader produces and the writer consumes. The
//! schema is shared ([`Arc<IrSchema>`]) so that batches of one file do not copy
//! it, and every column has the row count of the batch.

use std::sync::Arc;

use crate::column::IrColumn;
use crate::error::{IrError, Result};
use crate::schema::IrSchema;

/// A schema, its columns, and the number of rows.
#[derive(Debug)]
pub struct IrBatch {
    schema: Arc<IrSchema>,
    columns: Vec<IrColumn>,
    row_count: usize,
}

impl IrBatch {
    /// A batch of `columns` with a shared `schema` and `row_count` rows.
    ///
    /// This is a shape-only check: the schema must have one field per
    /// column, aligned by position, and every column must have
    /// `row_count` rows. Trusted readers do not pay for a second pass
    /// over nested layouts. Use [`Self::validate_layout`] to check
    /// storage against the field types.
    pub fn new(schema: Arc<IrSchema>, columns: Vec<IrColumn>, row_count: usize) -> Result<Self> {
        let batch = Self {
            schema,
            columns,
            row_count,
        };
        batch.validate_shape()?;
        Ok(batch)
    }

    /// A batch of `columns` with `schema` and `row_count` rows.
    pub fn with_schema(schema: IrSchema, columns: Vec<IrColumn>, row_count: usize) -> Result<Self> {
        Self::new(Arc::new(schema), columns, row_count)
    }

    /// Checks storage against each field's type, including widths and
    /// the layouts of nested children.
    ///
    /// This does not inspect element contents. Checking nullability,
    /// offset monotonicity, dictionary key bounds, view bounds, and
    /// UTF-8 is separate.
    ///
    /// # Errors
    ///
    /// Errors if a column or nested child has an incompatible layout.
    pub fn validate_layout(&self) -> Result<()> {
        for (column, field) in self.columns.iter().zip(self.schema.fields()) {
            column.validate_layout(field.data_type())?;
        }
        Ok(())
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
    pub fn schema(&self) -> &IrSchema {
        &self.schema
    }

    /// The schema, shared.
    #[inline]
    #[must_use]
    pub fn schema_arc(&self) -> &Arc<IrSchema> {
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
    pub fn into_parts(self) -> (Arc<IrSchema>, Vec<IrColumn>, usize) {
        (self.schema, self.columns, self.row_count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::{IrData, Offsets, Values};
    use crate::schema::{IrField, IrType};

    #[test]
    fn batch_slices_owned_columns() {
        let schema = Arc::new(IrSchema::new(vec![IrField::new("x", IrType::Int32, false)]));
        let column =
            IrColumn::new(IrData::Int32(Values::Owned(vec![1, 2, 3])), 0, 3, None).unwrap();
        assert!(IrBatch::new(Arc::clone(&schema), vec![], 0).is_err());
        let batch = IrBatch::new(Arc::clone(&schema), vec![column], 3)
            .unwrap()
            .slice(2, 1)
            .unwrap();
        assert_eq!(batch.row_count(), 1);
        assert_eq!(batch.column(0).unwrap().offset(), 2);
        assert!(Arc::ptr_eq(batch.schema_arc(), &schema));
    }

    fn one_row(data: IrData) -> IrColumn {
        IrColumn::new(data, 0, 1, None).unwrap()
    }

    fn batch_with_column(data_type: IrType, column: IrColumn) -> IrBatch {
        let schema = IrSchema::new(vec![IrField::new("x", data_type, false)]);
        IrBatch::with_schema(schema, vec![column], 1).unwrap()
    }

    fn field(data_type: IrType) -> IrField {
        IrField::new("child", data_type, false)
    }

    fn int32() -> IrData {
        IrData::Int32(Values::Owned(vec![0]))
    }

    #[test]
    fn layout_matches_primitive_storage_and_not_just_row_count() {
        for data_type in [IrType::Int32, IrType::Date32, IrType::Decimal32(8, 2)] {
            assert!(
                batch_with_column(data_type, one_row(int32()))
                    .validate_layout()
                    .is_ok()
            );
        }
        for data_type in [IrType::Null, IrType::UInt32, IrType::Float32, IrType::Int64] {
            let batch = batch_with_column(data_type, one_row(int32()));
            assert_eq!(batch.row_count(), 1);
            assert!(batch.validate_layout().is_err());
        }
    }

    #[test]
    fn layout_checks_fixed_binary_width_and_fixed_list_size_and_child() {
        let binary = || {
            one_row(IrData::FixedSizeBinary {
                width: 2,
                values: Values::Owned(vec![0, 0]),
            })
        };
        for (width, expected) in [(2, true), (1, false), (-2, false)] {
            let batch = batch_with_column(IrType::FixedSizeBinary(width), binary());
            assert_eq!(batch.validate_layout().is_ok(), expected);
        }

        let list = || {
            one_row(IrData::FixedSizeList {
                size: 1,
                child: Box::new(one_row(int32())),
            })
        };
        for (element, size, expected) in [
            (IrType::Int32, 1, true),
            (IrType::Int32, 2, false),
            (IrType::Int32, -1, false),
            (IrType::Int64, 1, false),
        ] {
            let batch = batch_with_column(
                IrType::FixedSizeList(Box::new(field(element)), size),
                list(),
            );
            assert_eq!(batch.validate_layout().is_ok(), expected);
        }
    }

    #[test]
    fn layout_checks_struct_child_count_and_order() {
        let column = || {
            one_row(IrData::Struct(vec![
                one_row(int32()),
                one_row(IrData::Float32(Values::Owned(vec![0.0]))),
            ]))
        };
        for (children, expected) in [
            (vec![IrType::Int32, IrType::Float32], true),
            (vec![IrType::Int32], false),
            (vec![IrType::Float32, IrType::Int32], false),
        ] {
            let fields = children.into_iter().map(field).collect();
            let batch = batch_with_column(IrType::Struct(fields), column());
            assert_eq!(batch.validate_layout().is_ok(), expected);
        }
    }

    fn offsets(large: bool) -> Offsets {
        if large {
            Offsets::I64(Values::Owned(vec![0, 1]))
        } else {
            Offsets::I32(Values::Owned(vec![0, 1]))
        }
    }

    #[test]
    fn layout_checks_list_offset_and_size_widths() {
        let list = |large, sizes: Option<bool>, data_type| {
            let data = IrData::List {
                offsets: offsets(large),
                sizes: sizes.map(offsets),
                child: Box::new(one_row(int32())),
            };
            batch_with_column(data_type, one_row(data))
                .validate_layout()
                .is_ok()
        };
        let element = || Box::new(field(IrType::Int32));
        for (data_type, large, sizes) in [
            (IrType::List(element()), false, None),
            (IrType::LargeList(element()), true, None),
            (IrType::ListView(element()), false, Some(false)),
            (IrType::LargeListView(element()), true, Some(true)),
        ] {
            assert!(list(large, sizes, data_type.clone()));
            assert!(!list(!large, sizes, data_type.clone()));
            let wrong_sizes = if sizes.is_none() { Some(large) } else { None };
            assert!(!list(large, wrong_sizes, data_type.clone()));
            if sizes.is_some() {
                assert!(!list(large, Some(!large), data_type));
            }
        }
        assert!(!list(
            false,
            None,
            IrType::List(Box::new(field(IrType::Int64)))
        ));
    }

    #[test]
    fn layout_checks_map_entries_and_run_end_children() {
        let map = |large, entries| {
            let data = IrData::List {
                offsets: offsets(large),
                sizes: None,
                child: Box::new(one_row(IrData::Struct(vec![
                    one_row(int32()),
                    one_row(int32()),
                ]))),
            };
            batch_with_column(IrType::Map(Box::new(field(entries)), false), one_row(data))
                .validate_layout()
                .is_ok()
        };
        let entries = |value_type| {
            IrType::Struct(vec![
                IrField::new("key", IrType::Int32, false),
                IrField::new("value", value_type, true),
            ])
        };
        assert!(map(false, entries(IrType::Int32)));
        assert!(!map(true, entries(IrType::Int32)));
        assert!(!map(false, entries(IrType::Int64)));
        assert!(!map(false, IrType::Int32));

        for (end_type, value_type, expected) in [
            (IrType::Int16, IrType::Int32, true),
            (IrType::Int32, IrType::Int32, false),
            (IrType::Int16, IrType::Int64, false),
        ] {
            let data = IrData::RunEndEncoded {
                run_ends: Box::new(one_row(IrData::Int16(Values::Owned(vec![1])))),
                values: Box::new(one_row(int32())),
            };
            let data_type =
                IrType::RunEndEncoded(Box::new(field(end_type)), Box::new(field(value_type)));
            let batch = batch_with_column(data_type, one_row(data));
            assert_eq!(batch.validate_layout().is_ok(), expected);
        }
    }

    #[test]
    fn layout_checks_dictionary_types_without_inspecting_elements() {
        for (key, value, expected) in [
            (IrType::UInt8, IrType::Utf8, true),
            (IrType::Int8, IrType::Utf8, false),
            (IrType::UInt8, IrType::LargeUtf8, false),
            (IrType::UInt8, IrType::Utf8View, false),
        ] {
            // Neither the out-of-bounds key nor malformed UTF-8 affects
            // whether the buffers have the required physical layout.
            let data = IrData::Dictionary {
                keys: Box::new(one_row(IrData::UInt8(Values::Owned(vec![255])))),
                values: Arc::new(one_row(IrData::Binary {
                    offsets: offsets(false),
                    values: Values::Owned(vec![255]),
                })),
            };
            let data_type = IrType::Dictionary(Box::new(key), Box::new(value));
            let batch = batch_with_column(data_type, one_row(data));
            assert_eq!(batch.validate_layout().is_ok(), expected);
        }
    }

    #[test]
    fn zero_columns_can_hold_rows() {
        let batch = IrBatch::with_schema(IrSchema::default(), vec![], 5).unwrap();
        assert_eq!(batch.slice(1, 2).unwrap().row_count(), 2);
    }
}
