//! Column builder, reader, trait, and typed-predicate support for `uuid::Uuid`.

use bytes::Bytes;
use par1_format::errors::Result;
use par1_ir::IrColumn;
use par1_ir::schema::{IrField, IrType};
use uuid::Uuid;

use super::{FixedBytesBuilder, FixedBytesReader};
use crate::cols::leaf_col;
use crate::pred::ScalarValue;
use crate::{
    Col, ColumnBuilder, ColumnReader, IntoColScalar, ParquetFieldCol, ParquetListElement,
    ParquetType, ParquetValueRead, ParquetValueWrite, UuidRead, UuidTarget,
};

/// Column write accumulator for `uuid::Uuid` (`IrType::Uuid`).
#[derive(Debug, Default)]
pub struct UuidBuilder {
    inner: FixedBytesBuilder<16>,
}

impl ColumnBuilder<Uuid> for UuidBuilder {
    fn reserve(&mut self, additional: usize) {
        self.inner.reserve(additional);
    }

    #[inline]
    fn push(&mut self, value: &Uuid) -> Result<()> {
        self.inner.push(value.as_bytes())
    }

    #[inline]
    fn push_null_slot(&mut self) {
        self.inner.push_null_slot();
    }

    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        self.inner.truncate(len);
    }

    fn finish(&mut self) -> Result<IrColumn> {
        self.inner.finish()
    }
}

/// Per-batch bound reader for `uuid::Uuid` (`IrType::Uuid`).
#[derive(Debug)]
pub struct UuidReader<'a> {
    inner: FixedBytesReader<'a, 16>,
}

impl<'a> ColumnReader<'a, Uuid> for UuidReader<'a> {
    #[inline]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[inline]
    fn is_null(&self, index: usize) -> bool {
        self.inner.is_null(index)
    }

    #[inline]
    fn read(&self, index: usize) -> Result<Uuid> {
        self.inner.read(index).map(Uuid::from_bytes)
    }
}

impl ParquetType for Uuid {
    fn data_type() -> IrType {
        IrType::Uuid
    }
}

impl ParquetListElement for Uuid {}

impl ParquetValueWrite for Uuid {
    type Builder = UuidBuilder;
}

impl<'a> ParquetValueRead<'a> for Uuid {
    type Reader = UuidReader<'a>;

    fn bind(field: &'a IrField, column: &'a IrColumn) -> Result<Self::Reader> {
        Ok(UuidReader {
            inner: FixedBytesReader::<16>::bind_uuid(field, column, "uuid::Uuid")?,
        })
    }
}

impl UuidTarget for Uuid {}

impl<'a> UuidRead<'a> for Uuid {
    type UuidReader = UuidReader<'a>;

    fn bind_uuid(field: &'a IrField, column: &'a IrColumn) -> Result<Self::UuidReader> {
        <Self as ParquetValueRead<'a>>::bind(field, column)
    }
}

impl ParquetFieldCol for Uuid {
    type Handle = Col<Self>;

    fn make_handle(path: Vec<String>, field_id: Option<i32>) -> Self::Handle {
        leaf_col(path, field_id)
    }
}

impl IntoColScalar<Uuid> for Uuid {
    fn into_scalar(self) -> ScalarValue {
        ScalarValue::Bytes(Bytes::copy_from_slice(self.as_bytes()))
    }
}

impl IntoColScalar<Uuid> for &Uuid {
    fn into_scalar(self) -> ScalarValue {
        ScalarValue::Bytes(Bytes::copy_from_slice(self.as_bytes()))
    }
}
