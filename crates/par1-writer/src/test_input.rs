//! Arrow fixtures for tests of writer internals.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_buffer::Buffer;
use arrow_data::ArrayData;
use arrow_schema::{DataType, Field, Schema as ArrowSchema};
use par1_arrow::writer::{ir_data_type, ir_field, ir_schema};
use par1_format::errors::Result;
use par1_ir::Mask;
use par1_ir::buffer::{AllocId, BufOwner, RawBuf};
use par1_ir::schema::{IrSchema, IrType};

use crate::{ColumnInput, InputKind, WriteLeaf, shred_column};

struct TestBufOwner(Buffer);

// SAFETY: `arrow_buffer::Buffer` is a reference-counted immutable heap buffer.
unsafe impl BufOwner for TestBufOwner {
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

#[derive(Clone, Copy)]
struct TestArrowInput<'a>(&'a ArrayData);

impl<'a> ColumnInput for TestArrowInput<'a> {
    type Ctx = ();
    type Buf = &'a Buffer;

    fn offset(&self) -> usize {
        self.0.offset()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn validity(&self) -> Option<Mask<'_>> {
        self.0.nulls().filter(|n| n.null_count() != 0).map(|n| {
            Mask::with_valid(n.validity(), n.offset(), n.len(), n.len() - n.null_count()).unwrap()
        })
    }

    fn validity_buf(&self) -> Option<(Self::Buf, usize)> {
        self.0
            .nulls()
            .filter(|n| n.null_count() != 0)
            .map(|n| (n.buffer(), n.offset()))
    }

    fn has_list_view(&self) -> bool {
        false
    }

    fn leaf_type(&self) -> Result<IrType> {
        ir_data_type(self.0.data_type())
    }

    fn kind(&self) -> Result<InputKind<Self>> {
        let bufs = self.0.buffers();
        Ok(match self.0.data_type() {
            DataType::Boolean => InputKind::Bool(&bufs[0]),
            DataType::Int8 | DataType::UInt8 => InputKind::Fixed {
                width: 1,
                align_log2: 0,
                data: &bufs[0],
            },
            DataType::Int16 | DataType::UInt16 | DataType::Float16 => InputKind::Fixed {
                width: 2,
                align_log2: 1,
                data: &bufs[0],
            },
            DataType::Int32
            | DataType::UInt32
            | DataType::Float32
            | DataType::Date32
            | DataType::Time32(_)
            | DataType::Decimal32(..) => InputKind::Fixed {
                width: 4,
                align_log2: 2,
                data: &bufs[0],
            },
            DataType::Int64
            | DataType::UInt64
            | DataType::Float64
            | DataType::Date64
            | DataType::Time64(_)
            | DataType::Timestamp(..)
            | DataType::Duration(_)
            | DataType::Decimal64(..) => InputKind::Fixed {
                width: 8,
                align_log2: 3,
                data: &bufs[0],
            },
            DataType::Decimal128(..) => InputKind::Fixed {
                width: 16,
                align_log2: align_of::<i128>().trailing_zeros() as u8,
                data: &bufs[0],
            },
            DataType::FixedSizeBinary(w) => InputKind::Fixed {
                width: *w as u32,
                align_log2: 0,
                data: &bufs[0],
            },
            DataType::Binary | DataType::Utf8 => InputKind::Bytes32 {
                offsets: &bufs[0],
                values: &bufs[1],
            },
            DataType::LargeBinary | DataType::LargeUtf8 => InputKind::Bytes64 {
                offsets: &bufs[0],
                values: &bufs[1],
            },
            DataType::BinaryView | DataType::Utf8View => InputKind::ByteView { views: &bufs[0] },
            DataType::List(_) => InputKind::List32 {
                offsets: &bufs[0],
                child: Self(&self.0.child_data()[0]),
            },
            DataType::Struct(_) => InputKind::Struct {
                child_count: self.0.child_data().len(),
            },
            other => panic!("unsupported test fixture Arrow type: {other}"),
        })
    }

    fn child(&self, index: usize) -> Self {
        Self(&self.0.child_data()[index])
    }

    fn variadic_len(&self) -> usize {
        self.0.buffers().len().saturating_sub(1)
    }

    fn variadic_buf(&self, index: usize) -> Self::Buf {
        &self.0.buffers()[1 + index]
    }

    fn bytes(&self, buf: Self::Buf) -> &[u8] {
        buf.as_slice()
    }

    fn pin(&self, buf: Self::Buf, _ctx: &mut ()) -> Result<RawBuf> {
        if buf.is_empty() {
            return Ok(RawBuf::empty());
        }
        Ok(RawBuf::from_typed_owner_range(
            buf.as_ptr(),
            buf.len(),
            AllocId::fresh(),
            TestBufOwner(buf.clone()),
        )?)
    }
}

pub(crate) fn batch_leaves(batch: &RecordBatch) -> Vec<WriteLeaf> {
    let schema = batch.schema();
    schema
        .fields()
        .iter()
        .zip(batch.columns())
        .flat_map(|(field, array)| leaves(field, array))
        .collect()
}

pub(crate) fn schema(schema: &ArrowSchema) -> Arc<IrSchema> {
    Arc::new(ir_schema(schema).unwrap())
}

pub(crate) fn leaves(field: &Field, array: &ArrayRef) -> Vec<WriteLeaf> {
    let expected = ir_field(field).unwrap();
    let data = array.to_data();
    shred_column(&expected, TestArrowInput(&data), &mut (), true).unwrap()
}
