//! Arrow filter hook adapters bridging [`ArrayFilter`] and [`BatchFilter`]
//! onto `par1-reader`'s native [`ColumnFilter`] and [`BatchFilter`] traits.

use std::sync::{Arc, OnceLock};

use crate::convert::{
    ArrowBatchConverter, ArrowColumnConverter, boolean_array_to_bitmap, schema_to_arrow,
    type_to_arrow,
};
use arrow_schema::{DataType as ArrowType, SchemaRef};
use par1_format::errors::Result;
use par1_ir::schema::{IrSchema, IrType};
use par1_ir::{Bitmap, IrBatch, IrColumn};

use super::{ArrayFilter, BatchFilter};
use par1_reader::filter::{BatchFilter as NativeBatchFilter, ColumnFilter as NativeColumnFilter};

pub(super) fn column_filter(filter: Arc<dyn ArrayFilter>) -> Arc<dyn NativeColumnFilter> {
    Arc::new(ColumnAdapter {
        filter,
        data_type: OnceLock::new(),
    })
}

pub(super) fn batch_filter(filter: Arc<dyn BatchFilter>) -> Arc<dyn NativeBatchFilter> {
    Arc::new(BatchAdapter {
        filter,
        schemas: OnceLock::new(),
    })
}

struct ColumnAdapter {
    filter: Arc<dyn ArrayFilter>,
    data_type: OnceLock<ArrowType>,
}

impl NativeColumnFilter for ColumnAdapter {
    fn filter(&self, values: &IrColumn, data_type: &IrType) -> Result<Bitmap> {
        let arrow_type = match self.data_type.get() {
            Some(arrow_type) => arrow_type,
            None => {
                let arrow_type = type_to_arrow(data_type)?;
                self.data_type.get_or_init(|| arrow_type)
            }
        };
        // The native dictionary filter already caches the opaque result when
        // it runs on dictionary values. Do not serialize column hooks from
        // independent row groups on a second cache.
        let mut converter = ArrowColumnConverter::new(arrow_type.clone());
        let array = converter.convert(values.clone())?;
        boolean_array_to_bitmap(&self.filter.filter(array.as_ref())?)
    }

    fn passes_null(&self) -> bool {
        self.filter.passes_null()
    }
}

struct BatchAdapter {
    filter: Arc<dyn BatchFilter>,
    schemas: OnceLock<(Arc<IrSchema>, SchemaRef)>,
}

impl NativeBatchFilter for BatchAdapter {
    fn filter(&self, batch: &IrBatch) -> Result<Bitmap> {
        let (native, arrow) = match self.schemas.get() {
            Some(schemas) => schemas,
            None => {
                let arrow = schema_to_arrow(batch.schema())?;
                let native = Arc::clone(batch.schema_arc());
                self.schemas.get_or_init(|| (native, arrow))
            }
        };
        let mut converter =
            ArrowBatchConverter::with_schemas(Arc::clone(native), Arc::clone(arrow));
        let record_batch = converter.convert(batch.clone())?;
        boolean_array_to_bitmap(&self.filter.filter(&record_batch)?)
    }
}
