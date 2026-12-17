//! Arrow fixtures for tests of writer internals.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_buffer::Buffer;
use arrow_data::ArrayData;
use arrow_schema::{
    DataType, Field, IntervalUnit as ArrowInterval, Schema as ArrowSchema, TimeUnit as ArrowTime,
};
use par1_format::errors::Result;
use par1_ir::BitSlice;
use par1_ir::buffer::{BufOwner, RawBuf};
use par1_ir::schema::{IntervalUnit, IrField, IrSchema, IrType, TimeUnit};

use crate::{ColumnInput, InputKind, WriteLeaf, shred_column};

fn ir_time(unit: ArrowTime) -> TimeUnit {
    match unit {
        ArrowTime::Second => TimeUnit::Second,
        ArrowTime::Millisecond => TimeUnit::Millisecond,
        ArrowTime::Microsecond => TimeUnit::Microsecond,
        ArrowTime::Nanosecond => TimeUnit::Nanosecond,
    }
}

fn ir_data_type(data_type: &DataType) -> Result<IrType> {
    Ok(match data_type {
        DataType::Null => IrType::Null,
        DataType::Boolean => IrType::Boolean,
        DataType::Int8 => IrType::Int8,
        DataType::Int16 => IrType::Int16,
        DataType::Int32 => IrType::Int32,
        DataType::Int64 => IrType::Int64,
        DataType::UInt8 => IrType::UInt8,
        DataType::UInt16 => IrType::UInt16,
        DataType::UInt32 => IrType::UInt32,
        DataType::UInt64 => IrType::UInt64,
        DataType::Float16 => IrType::Float16,
        DataType::Float32 => IrType::Float32,
        DataType::Float64 => IrType::Float64,
        DataType::Date32 => IrType::Date32,
        DataType::Date64 => IrType::Date64,
        DataType::Time32(u) => IrType::Time32(ir_time(*u)),
        DataType::Time64(u) => IrType::Time64(ir_time(*u)),
        DataType::Timestamp(u, tz) => IrType::Timestamp(ir_time(*u), tz.clone()),
        DataType::Duration(u) => IrType::Duration(ir_time(*u)),
        DataType::Interval(ArrowInterval::YearMonth) => IrType::Interval(IntervalUnit::YearMonth),
        DataType::Interval(ArrowInterval::DayTime) => IrType::Interval(IntervalUnit::DayTime),
        DataType::Interval(ArrowInterval::MonthDayNano) => {
            IrType::Interval(IntervalUnit::MonthDayNano)
        }
        DataType::Decimal32(p, s) => IrType::Decimal32(*p, *s),
        DataType::Decimal64(p, s) => IrType::Decimal64(*p, *s),
        DataType::Decimal128(p, s) => IrType::Decimal128(*p, *s),
        DataType::Decimal256(p, s) => IrType::Decimal256(*p, *s),
        DataType::FixedSizeBinary(w) => IrType::FixedSizeBinary(u32::try_from(*w).unwrap()),
        DataType::Binary => IrType::Binary,
        DataType::LargeBinary => IrType::LargeBinary,
        DataType::BinaryView => IrType::BinaryView,
        DataType::Utf8 => IrType::Utf8,
        DataType::LargeUtf8 => IrType::LargeUtf8,
        DataType::Utf8View => IrType::Utf8View,
        DataType::List(c) => IrType::List(Box::new(ir_field(c)?)),
        DataType::Struct(fields) => IrType::Struct(
            fields
                .iter()
                .map(|f| ir_field(f))
                .collect::<Result<Vec<_>>>()?
                .into_boxed_slice(),
        ),
        other => panic!("unsupported test fixture Arrow type: {other}"),
    })
}

fn ir_field(field: &Field) -> Result<IrField> {
    Ok(IrField::new(
        field.name(),
        ir_data_type(field.data_type())?,
        field.is_nullable(),
    )
    .with_metadata(field.metadata().clone()))
}

fn ir_schema(schema: &ArrowSchema) -> Result<IrSchema> {
    let fields = schema
        .fields()
        .iter()
        .map(|f| ir_field(f))
        .collect::<Result<Vec<_>>>()?;
    Ok(IrSchema::new_with_metadata(
        fields,
        schema.metadata().clone(),
    ))
}

struct TestBufOwner(Buffer);

// SAFETY: [invariant] `arrow_buffer::Buffer` is a reference-counted immutable heap buffer.
#[expect(
    unsafe_code,
    reason = "test BufOwner adapter over arrow_buffer::Buffer"
)]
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
    type Buf = &'a Buffer;

    fn offset(&self) -> usize {
        self.0.offset()
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    fn validity(&self) -> Option<BitSlice<'_>> {
        self.0.nulls().filter(|n| n.null_count() != 0).map(|n| {
            BitSlice::try_new(n.validity(), n.offset(), n.len())
                .unwrap()
                .verify()
        })
    }

    fn validity_buf(&self) -> Option<(Self::Buf, usize)> {
        self.0
            .nulls()
            .filter(|n| n.null_count() != 0)
            .map(|n| (n.buffer(), n.offset()))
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

    fn to_raw_buf(&self, buf: Self::Buf) -> RawBuf {
        if buf.is_empty() {
            return RawBuf::empty();
        }
        RawBuf::from_typed_owner(TestBufOwner(buf.clone()))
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
    shred_column(&expected, TestArrowInput(&data)).unwrap()
}
