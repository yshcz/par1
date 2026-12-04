//! Arrow allocations and array layouts as columnar input.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use arrow_array::{Array, RecordBatch};
use arrow_buffer::Buffer;
use arrow_data::ArrayData;
use arrow_schema as arrow;
use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{AllocId, BufferOwner, SharedBuffer};
use par1_ir::column::{ColumnData as C, Offsets, Values};
use par1_ir::schema::Schema;

use crate::arrow_to_ir::schema_from_arrow;
use par1_ir::{IrBatch, IrColumn, IrNulls};

struct ArrowBufferOwner(Buffer, Arc<AllocId>);

impl BufferOwner for ArrowBufferOwner {
    fn bytes(&self) -> &[u8] {
        self.0.as_slice()
    }

    fn allocation_offset(&self) -> usize {
        self.0.ptr_offset()
    }

    fn allocation_size(&self) -> usize {
        self.0
            .capacity()
            .max(self.0.ptr_offset().saturating_add(self.0.len()))
    }
}

/// Adapts Arrow batches and arrays without copying their data buffers.
///
/// Reuse an adapter across calls if dictionary values are shared by later
/// batches. Allocation identities are local to this adapter.
#[derive(Debug, Default)]
pub struct InputAdapter {
    ids: HashMap<usize, Weak<AllocId>>,
    insertions: usize,
    schema: Option<(arrow::SchemaRef, Arc<Schema>)>,
}

impl InputAdapter {
    /// Views `batch` as columnar writer input, pinning its Arrow buffers.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported types or inconsistent buffer layout.
    pub fn batch(&mut self, batch: &RecordBatch) -> Result<IrBatch> {
        let arrow = batch.schema_ref();
        let schema = match &self.schema {
            Some((previous, schema)) if Arc::ptr_eq(previous, arrow) => Arc::clone(schema),
            _ => {
                let schema = Arc::new(schema_from_arrow(arrow)?);
                self.schema = Some((Arc::clone(arrow), Arc::clone(&schema)));
                schema
            }
        };
        let columns = batch
            .columns()
            .iter()
            .map(|array| self.column(array.as_ref()))
            .collect::<Result<_>>()?;
        Ok(IrBatch::new(schema, columns, batch.num_rows())?)
    }

    /// Views `array` as columnar writer input, pinning its Arrow buffers.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported type or inconsistent buffer layout.
    pub fn column(&mut self, array: &dyn Array) -> Result<IrColumn> {
        self.convert(&array.to_data())
    }

    fn buffer(&mut self, buffer: &Buffer) -> Result<SharedBuffer> {
        let id = if buffer.is_empty() {
            Arc::new(AllocId::fresh())
        } else {
            let base = buffer.data_ptr().as_ptr().addr();
            if let Some(id) = self.ids.get(&base).and_then(Weak::upgrade) {
                id
            } else {
                if self.insertions >= 256 {
                    self.ids.retain(|_, id| id.strong_count() != 0);
                    self.insertions = 0;
                }
                let id = Arc::new(AllocId::fresh());
                self.ids.insert(base, Arc::downgrade(&id));
                self.insertions += 1;
                id
            }
        };
        let owner = ArrowBufferOwner(buffer.clone(), id);
        Ok(SharedBuffer::from_owner(
            buffer.as_ptr(),
            buffer.len(),
            *owner.1,
            Arc::new(owner),
        )?)
    }

    fn values<T>(&mut self, data: &ArrayData, index: usize) -> Result<Values<T>> {
        data.buffers()
            .get(index)
            .ok_or_else(layout_error)
            .and_then(|b| self.buffer(b))
            .map(Values::Shared)
    }

    fn nulls(&mut self, data: &ArrayData) -> Result<Option<IrNulls>> {
        data.nulls()
            .filter(|n| n.null_count() != 0)
            .map(|n| {
                let bits = Values::Shared(self.buffer(n.buffer())?);
                Ok(IrNulls::new(
                    bits,
                    n.offset(),
                    n.len(),
                    Some(n.null_count()),
                )?)
            })
            .transpose()
    }

    fn child(&mut self, data: &ArrayData, index: usize) -> Result<Box<IrColumn>> {
        Ok(Box::new(self.convert(
            data.child_data().get(index).ok_or_else(layout_error)?,
        )?))
    }

    fn list(&mut self, data: &ArrayData, large: bool, view: bool) -> Result<C> {
        let mut offsets = |index| -> Result<Offsets> {
            if large {
                Ok(Offsets::I64(self.values(data, index)?))
            } else {
                Ok(Offsets::I32(self.values(data, index)?))
            }
        };
        Ok(C::List {
            offsets: offsets(0)?,
            sizes: view.then(|| offsets(1)).transpose()?,
            child: self.child(data, 0)?,
        })
    }

    fn convert(&mut self, data: &ArrayData) -> Result<IrColumn> {
        use arrow::DataType as A;
        let offset = data.offset();
        let len = data.len();
        let nulls = self.nulls(data)?;
        let values = match data.data_type() {
            A::Null => C::Null,
            A::Boolean => C::Boolean(self.values(data, 0)?),
            A::Int8 => C::Int8(self.values(data, 0)?),
            A::Int16 => C::Int16(self.values(data, 0)?),
            A::Int32 | A::Date32 | A::Time32(_) | A::Decimal32(..) => {
                C::Int32(self.values(data, 0)?)
            }
            A::Int64
            | A::Date64
            | A::Time64(_)
            | A::Timestamp(..)
            | A::Duration(_)
            | A::Decimal64(..) => C::Int64(self.values(data, 0)?),
            A::UInt8 => C::UInt8(self.values(data, 0)?),
            A::UInt16 => C::UInt16(self.values(data, 0)?),
            A::UInt32 => C::UInt32(self.values(data, 0)?),
            A::UInt64 => C::UInt64(self.values(data, 0)?),
            A::Float16 => C::Float16(self.values(data, 0)?),
            A::Float32 => C::Float32(self.values(data, 0)?),
            A::Float64 => C::Float64(self.values(data, 0)?),
            A::Decimal128(..) => C::Decimal128(self.values(data, 0)?),
            A::Decimal256(..) => C::Decimal256(self.values(data, 0)?),
            A::Interval(arrow::IntervalUnit::YearMonth) => C::YearMonth(self.values(data, 0)?),
            A::Interval(arrow::IntervalUnit::DayTime) => C::DayTime(self.values(data, 0)?),
            A::Interval(arrow::IntervalUnit::MonthDayNano) => {
                C::MonthDayNano(self.values(data, 0)?)
            }
            A::Binary | A::Utf8 => C::Binary {
                offsets: Offsets::I32(self.values(data, 0)?),
                values: self.values(data, 1)?,
            },
            A::LargeBinary | A::LargeUtf8 => C::Binary {
                offsets: Offsets::I64(self.values(data, 0)?),
                values: self.values(data, 1)?,
            },
            A::BinaryView | A::Utf8View => C::View {
                views: self.values(data, 0)?,
                buffers: data
                    .buffers()
                    .iter()
                    .skip(1)
                    .map(|b| self.buffer(b).map(Values::Shared))
                    .collect::<Result<_>>()?,
            },
            A::FixedSizeBinary(width) => C::FixedSizeBinary {
                width: usize::try_from(*width).map_err(|_| layout_error())?,
                values: self.values(data, 0)?,
            },
            A::FixedSizeList(_, size) => C::FixedSizeList {
                size: usize::try_from(*size).map_err(|_| layout_error())?,
                child: self.child(data, 0)?,
            },
            A::List(_) | A::Map(..) => self.list(data, false, false)?,
            A::LargeList(_) => self.list(data, true, false)?,
            A::ListView(_) => self.list(data, false, true)?,
            A::LargeListView(_) => self.list(data, true, true)?,
            A::Struct(_) => C::Struct(
                data.child_data()
                    .iter()
                    .map(|child| self.convert(child))
                    .collect::<Result<_>>()?,
            ),
            A::Dictionary(key, _) => {
                let raw = match key.as_ref() {
                    A::Int8 => C::Int8(self.values(data, 0)?),
                    A::Int16 => C::Int16(self.values(data, 0)?),
                    A::Int32 => C::Int32(self.values(data, 0)?),
                    A::Int64 => C::Int64(self.values(data, 0)?),
                    A::UInt8 => C::UInt8(self.values(data, 0)?),
                    A::UInt16 => C::UInt16(self.values(data, 0)?),
                    A::UInt32 => C::UInt32(self.values(data, 0)?),
                    A::UInt64 => C::UInt64(self.values(data, 0)?),
                    _ => return Err(layout_error()),
                };
                let keys = Box::new(IrColumn::new(raw, offset, len, None)?);
                let values = self.child(data, 0)?;
                return Ok(IrColumn::new(
                    C::Dictionary { keys, values },
                    0,
                    len,
                    nulls,
                )?);
            }
            A::RunEndEncoded(..) => C::RunEndEncoded {
                run_ends: self.child(data, 0)?,
                values: self.child(data, 1)?,
            },
            ty => return Err(unsupported(ty)),
        };
        Ok(IrColumn::new(values, offset, len, nulls)?)
    }
}

fn layout_error() -> ParquetError {
    ParquetError::InvalidInput("Inconsistent Arrow buffer layout".into())
}

fn unsupported(ty: &arrow::DataType) -> ParquetError {
    ParquetError::NYI(format!("par1 cannot write {ty} columns yet"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_the_translated_schema_for_batches_with_the_same_arrow_schema() {
        use arrow_array::Int32Array;
        let values: Arc<dyn Array> = Arc::new(Int32Array::from(vec![Some(7), None]));
        let batch = RecordBatch::try_from_iter([("id", values)]).unwrap();
        let mut adapter = InputAdapter::default();
        let first = adapter.batch(&batch).unwrap();
        let second = adapter.batch(&batch).unwrap();
        assert_eq!(first.row_count(), 2);
        assert!(Arc::ptr_eq(first.schema_arc(), second.schema_arc()));
    }

    #[test]
    fn sliced_views_and_payload_buffers_are_pinned() {
        use arrow_array::StringViewArray;
        let array = StringViewArray::from(vec![
            "ignored",
            "a long string stored outside the view",
            "short",
        ]);
        let sliced = array.slice(1, 2);
        let view_ptr = sliced.views().as_ptr();
        let data_ptr = sliced.data_buffers()[0].as_ptr();
        let column = InputAdapter::default().column(&sliced).unwrap();
        drop((array, sliced));
        let C::View { views, buffers } = column.data() else {
            panic!("expected byte views")
        };
        assert_eq!(views.as_slice().unwrap().as_ptr(), view_ptr);
        assert_eq!(buffers[0].bytes().as_ptr(), data_ptr);
        assert_eq!(buffers[0].bytes(), b"a long string stored outside the view");
    }

    #[test]
    fn sibling_slices_share_identity_but_not_coordinates() {
        let original = Buffer::from(vec![1u8, 2, 3, 4]);
        let mut adapter = InputAdapter::default();
        let left = adapter.buffer(&original.slice_with_length(0, 2)).unwrap();
        let right = adapter.buffer(&original.slice_with_length(1, 2)).unwrap();
        assert_eq!(left.alloc_id(), right.alloc_id());
        assert_eq!(left.allocation_range(), Some(0..2));
        assert_eq!(right.allocation_range(), Some(1..3));
        let previous = left.alloc_id();
        drop((left, right));
        assert_ne!(adapter.buffer(&original).unwrap().alloc_id(), previous);
    }
}
