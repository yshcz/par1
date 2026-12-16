//! Zero-copy borrowed [`ColumnInput`] adapter over Arrow [`ArrayData`].

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use arrow_buffer::Buffer;
use arrow_data::ArrayData;
use arrow_schema::{self as arrow, DataType, Field};
use par1_format::errors::{ParquetError, Result};
use par1_ir::Mask;
use par1_ir::buffer::{AllocId, BufOwner, RawBuf};
use par1_ir::schema::DictKey;
use par1_ir::schema::IrType;
use par1_writer::{ColumnInput, InputKind, RunEndWidth};

use crate::arrow_to_ir::type_from_arrow_checked;

// Field order matters: drop `Arc<AllocId>` before `Buffer` so the weak entry in
// `AllocIdTable` expires before the heap address `base` can be freed and reused.
struct ArrowBufferOwner(
    #[expect(dead_code, reason = "keeps weak AllocId table entry alive")] Arc<AllocId>,
    Buffer,
);

// SAFETY: `arrow_buffer::Buffer` stores a reference-counted immutable heap
// allocation whose pointer and length stay unchanged across moves and calls.
unsafe impl BufOwner for ArrowBufferOwner {
    fn bytes(&self) -> &[u8] {
        self.1.as_slice()
    }

    fn allocation_offset(&self) -> usize {
        self.1.ptr_offset()
    }

    fn allocation_size(&self) -> usize {
        self.1
            .capacity()
            .max(self.1.ptr_offset().saturating_add(self.1.len()))
    }
}

/// Assigns stable per-allocation [`AllocId`]s to pinned Arrow [`Buffer`]s so
/// downstream dictionary encoders reuse cached validation and remap tables.
#[derive(Debug, Default)]
pub struct AllocIdTable {
    ids: HashMap<usize, Weak<AllocId>>,
    insertions: usize,
}

impl AllocIdTable {
    /// Pins `buffer` inside a single-allocation immutable [`RawBuf`], reusing
    /// the active [`AllocId`] while any prior handle to the same allocation
    /// remains alive.
    ///
    /// # Errors
    ///
    /// Returns an error if the buffer pointer lies outside its backing slice.
    pub fn pin_buffer(&mut self, buffer: &Buffer) -> Result<RawBuf> {
        if buffer.is_empty() {
            return Ok(RawBuf::empty());
        }
        let base = buffer.data_ptr().as_ptr().addr();
        let id = if let Some(id) = self.ids.get(&base).and_then(Weak::upgrade) {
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
        };
        let alloc_id = *id;
        let ptr = buffer.as_ptr();
        let len = buffer.len();
        let owner = ArrowBufferOwner(id, buffer.clone());
        Ok(RawBuf::from_typed_owner_range(ptr, len, alloc_id, owner)?)
    }
}

/// Borrowed zero-allocation [`ColumnInput`] viewing an Arrow [`ArrayData`].
///
/// Transient buffers (parent struct validity bitmaps, shifted list offsets, and
/// list-view buffers) are borrowed directly via [`ColumnInput::bytes`] without
/// touching [`AllocIdTable`] or cloning `arrow_buffer::Buffer` reference counts.
#[derive(Debug, Clone, Copy)]
pub struct ArrayInput<'a>(&'a ArrayData);

impl<'a> ArrayInput<'a> {
    /// Wraps `data` as a borrowed writer input.
    #[inline]
    #[must_use]
    pub const fn new(data: &'a ArrayData) -> Self {
        Self(data)
    }

    #[inline]
    fn buf(self, index: usize) -> Result<&'a Buffer> {
        self.0.buffers().get(index).ok_or_else(layout_error)
    }

    #[inline]
    fn child_data(self, index: usize) -> Result<&'a ArrayData> {
        self.0.child_data().get(index).ok_or_else(layout_error)
    }
}

impl<'a> ColumnInput for ArrayInput<'a> {
    type Ctx = AllocIdTable;
    type Buf = &'a Buffer;

    #[inline]
    fn offset(&self) -> usize {
        self.0.offset()
    }

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn validity(&self) -> Option<Mask<'_>> {
        crate::mask(self.0.nulls())
    }

    #[inline]
    fn validity_buf(&self) -> Option<(Self::Buf, usize)> {
        self.0
            .nulls()
            .filter(|n| n.null_count() != 0)
            .map(|n| (n.buffer(), n.offset()))
    }

    #[inline]
    fn ends_validity(&self) -> Option<Mask<'_>> {
        match self.0.data_type() {
            DataType::RunEndEncoded(..) => self
                .0
                .child_data()
                .first()
                .and_then(|child| crate::mask(child.nulls())),
            _ => None,
        }
    }

    fn has_list_view(&self) -> bool {
        arrow_has_list_view(self.0.data_type())
    }

    fn leaf_type(&self) -> Result<IrType> {
        type_from_arrow_checked(self.0.data_type())
    }

    fn kind(&self) -> Result<InputKind<Self>> {
        use DataType as A;
        Ok(match self.0.data_type() {
            A::Null => InputKind::Null,
            A::Boolean => InputKind::Bool(self.buf(0)?),
            A::Int8 | A::UInt8 => InputKind::Fixed {
                width: 1,
                align_log2: 0,
                data: self.buf(0)?,
            },
            A::Int16 | A::UInt16 | A::Float16 => InputKind::Fixed {
                width: 2,
                align_log2: 1,
                data: self.buf(0)?,
            },
            A::Int32
            | A::UInt32
            | A::Float32
            | A::Date32
            | A::Time32(_)
            | A::Decimal32(..)
            | A::Interval(arrow::IntervalUnit::YearMonth) => InputKind::Fixed {
                width: 4,
                align_log2: 2,
                data: self.buf(0)?,
            },
            A::Int64
            | A::UInt64
            | A::Float64
            | A::Date64
            | A::Time64(_)
            | A::Timestamp(..)
            | A::Duration(_)
            | A::Decimal64(..) => InputKind::Fixed {
                width: 8,
                align_log2: 3,
                data: self.buf(0)?,
            },
            A::Interval(arrow::IntervalUnit::DayTime) => InputKind::Fixed {
                width: 8,
                align_log2: 2,
                data: self.buf(0)?,
            },
            A::Interval(arrow::IntervalUnit::MonthDayNano) => InputKind::Fixed {
                width: 16,
                align_log2: align_of::<par1_ir::column::MonthDayNano>().trailing_zeros() as u8,
                data: self.buf(0)?,
            },
            A::Decimal128(..) => InputKind::Fixed {
                width: 16,
                align_log2: align_of::<i128>().trailing_zeros() as u8,
                data: self.buf(0)?,
            },
            A::Decimal256(..) => InputKind::Fixed {
                width: 32,
                align_log2: align_of::<par1_ir::column::Int256>().trailing_zeros() as u8,
                data: self.buf(0)?,
            },
            A::FixedSizeBinary(width) => InputKind::Fixed {
                width: u32::try_from(*width).map_err(|_| layout_error())?,
                align_log2: 0,
                data: self.buf(0)?,
            },
            A::Binary | A::Utf8 => InputKind::Bytes32 {
                offsets: self.buf(0)?,
                values: self.buf(1)?,
            },
            A::LargeBinary | A::LargeUtf8 => InputKind::Bytes64 {
                offsets: self.buf(0)?,
                values: self.buf(1)?,
            },
            A::BinaryView | A::Utf8View => InputKind::ByteView {
                views: self.buf(0)?,
            },
            A::FixedSizeList(_, size) => InputKind::FixedList {
                size: u32::try_from(*size).map_err(|_| layout_error())?,
                child: Self(self.child_data(0)?),
            },
            A::List(_) | A::Map(..) => InputKind::List32 {
                offsets: self.buf(0)?,
                child: Self(self.child_data(0)?),
            },
            A::LargeList(_) => InputKind::List64 {
                offsets: self.buf(0)?,
                child: Self(self.child_data(0)?),
            },
            A::ListView(_) => InputKind::ListView32 {
                offsets: self.buf(0)?,
                sizes: self.buf(1)?,
                child: Self(self.child_data(0)?),
            },
            A::LargeListView(_) => InputKind::ListView64 {
                offsets: self.buf(0)?,
                sizes: self.buf(1)?,
                child: Self(self.child_data(0)?),
            },
            A::Struct(_) => InputKind::Struct {
                child_count: self.0.child_data().len(),
            },
            A::Dictionary(key, _) => {
                let key = match key.as_ref() {
                    A::Int8 => DictKey::I8,
                    A::Int16 => DictKey::I16,
                    A::Int32 => DictKey::I32,
                    A::Int64 => DictKey::I64,
                    A::UInt8 => DictKey::U8,
                    A::UInt16 => DictKey::U16,
                    A::UInt32 => DictKey::U32,
                    A::UInt64 => DictKey::U64,
                    _ => return Err(layout_error()),
                };
                let keys_len = self
                    .0
                    .offset()
                    .checked_add(self.0.len())
                    .ok_or_else(layout_error)?;
                InputKind::Dict {
                    key,
                    keys: self.buf(0)?,
                    keys_offset: 0,
                    keys_len,
                    values: Self(self.child_data(0)?),
                    dict_id: None,
                }
            }
            A::RunEndEncoded(run_ends, _) => {
                let width = match run_ends.data_type() {
                    A::Int16 => RunEndWidth::I16,
                    A::Int32 => RunEndWidth::I32,
                    A::Int64 => RunEndWidth::I64,
                    _ => return Err(layout_error()),
                };
                let ends_data = self.child_data(0)?;
                let vals_data = self.child_data(1)?;
                let ends = ends_data.buffers().first().ok_or_else(layout_error)?;
                InputKind::RunEnd {
                    width,
                    ends,
                    ends_offset: ends_data.offset(),
                    ends_len: ends_data.len(),
                    values: Self(vals_data),
                }
            }
            ty => return Err(unsupported(ty)),
        })
    }

    #[inline]
    fn child(&self, index: usize) -> Self {
        Self(&self.0.child_data()[index])
    }

    #[inline]
    fn variadic_len(&self) -> usize {
        match self.0.data_type() {
            DataType::BinaryView | DataType::Utf8View => self.0.buffers().len().saturating_sub(1),
            _ => 0,
        }
    }

    #[inline]
    fn variadic_buf(&self, index: usize) -> Self::Buf {
        &self.0.buffers()[1 + index]
    }

    #[inline]
    fn bytes(&self, buf: Self::Buf) -> &[u8] {
        buf.as_slice()
    }

    #[inline]
    fn pin(&self, buf: Self::Buf, ctx: &mut Self::Ctx) -> Result<RawBuf> {
        ctx.pin_buffer(buf)
    }
}

pub(crate) fn logical_type(mut data_type: &DataType) -> &DataType {
    loop {
        match data_type {
            DataType::Dictionary(_, values) => data_type = values,
            DataType::RunEndEncoded(_, values) => data_type = values.data_type(),
            d => return d,
        }
    }
}

pub(crate) fn incompatible(field: &Field, array: &DataType) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Incompatible type. Field '{}' has type {}, array has type {array}",
        field.name(),
        logical_type(field.data_type()),
    ))
}

pub(crate) fn types_compatible(field: &DataType, array: &DataType) -> bool {
    use DataType::{
        Binary, BinaryView, FixedSizeList, LargeBinary, LargeList, LargeListView, LargeUtf8, List,
        ListView, Map, Struct, Utf8, Utf8View,
    };

    match (logical_type(field), logical_type(array)) {
        (Struct(f), Struct(a)) => {
            f.len() == a.len()
                && f.iter()
                    .zip(a)
                    .all(|(f, a)| types_compatible(f.data_type(), a.data_type()))
        }
        (List(f), List(a))
        | (LargeList(f), LargeList(a))
        | (ListView(f), ListView(a))
        | (LargeListView(f), LargeListView(a)) => types_compatible(f.data_type(), a.data_type()),
        (FixedSizeList(f, fl), FixedSizeList(a, al)) if fl == al => {
            types_compatible(f.data_type(), a.data_type())
        }
        (Map(f, fs), Map(a, as_)) if fs == as_ => types_compatible(f.data_type(), a.data_type()),
        (Utf8 | Utf8View | LargeUtf8, Utf8 | Utf8View | LargeUtf8)
        | (Binary | BinaryView | LargeBinary, Binary | BinaryView | LargeBinary) => true,
        (f, a) => f.equals_datatype(a),
    }
}

pub(crate) fn check_no_encoded_nested(root: &DataType) -> Result<()> {
    let mut stack = vec![root];
    while let Some(ty) = stack.pop() {
        match ty {
            DataType::Dictionary(..) | DataType::RunEndEncoded(..) => {
                if logical_type(ty).is_nested() {
                    return Err(unsupported(ty));
                }
            }
            DataType::Struct(fields) => stack.extend(fields.iter().map(|f| f.data_type())),
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::ListView(f)
            | DataType::LargeListView(f)
            | DataType::FixedSizeList(f, _)
            | DataType::Map(f, _) => stack.push(f.data_type()),
            _ => {}
        }
    }
    Ok(())
}

fn arrow_has_list_view(root: &DataType) -> bool {
    let mut stack = vec![root];
    while let Some(ty) = stack.pop() {
        match ty {
            DataType::ListView(_) | DataType::LargeListView(_) => return true,
            DataType::Struct(fields) => stack.extend(fields.iter().map(|f| f.data_type())),
            DataType::List(f)
            | DataType::LargeList(f)
            | DataType::FixedSizeList(f, _)
            | DataType::Map(f, _) => stack.push(f.data_type()),
            _ => {}
        }
    }
    false
}

fn layout_error() -> ParquetError {
    ParquetError::invalid_input("Inconsistent Arrow buffer layout")
}

fn unsupported(ty: &DataType) -> ParquetError {
    ParquetError::nyi_fmt(format_args!("par1 cannot write {ty} columns yet"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, StringViewArray};
    use arrow_schema::Field;
    use par1_writer::{FlatLeafValues, LeafPayload, shred_column};

    #[test]
    fn sliced_views_and_payload_buffers_are_pinned() {
        let array = StringViewArray::from(vec![
            "ignored",
            "a long string stored outside the view",
            "short",
        ]);
        let sliced = array.slice(1, 2);
        let view_ptr = sliced.views().as_ptr();
        let data_ptr = sliced.data_buffers()[0].as_ptr();
        let data = sliced.to_data();
        let field =
            crate::arrow_to_ir::field_from_arrow(&Field::new("s", DataType::Utf8View, false))
                .unwrap();
        let leaves = shred_column(
            &field,
            ArrayInput::new(&data),
            &mut AllocIdTable::default(),
            false,
        )
        .unwrap();
        drop((data, array, sliced));
        let LeafPayload::Flat(FlatLeafValues::ByteView { views, buffers }) = leaves[0].payload()
        else {
            panic!("expected byte views")
        };
        assert_eq!(views.as_slice().as_ptr(), view_ptr);
        assert_eq!(buffers[0].as_bytes().as_ptr(), data_ptr);
        assert_eq!(
            buffers[0].as_bytes(),
            b"a long string stored outside the view"
        );
    }

    #[test]
    fn sibling_slices_share_identity_but_not_coordinates() {
        let original = Buffer::from(vec![1u8, 2, 3, 4]);
        let mut table = AllocIdTable::default();
        let left = table.pin_buffer(&original.slice_with_length(0, 2)).unwrap();
        let right = table.pin_buffer(&original.slice_with_length(1, 2)).unwrap();
        assert_eq!(left.alloc_id(), right.alloc_id());
        assert_eq!(left.allocation_range(), Some(0..2));
        assert_eq!(right.allocation_range(), Some(1..3));
        let previous = left.alloc_id();
        drop((left, right));
        assert_ne!(table.pin_buffer(&original).unwrap().alloc_id(), previous);
    }
}
