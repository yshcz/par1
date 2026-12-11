//! Arrow filter hook adapters bridging [`ArrayFilter`] and [`BatchFilter`]
//! onto `par1-reader`'s native [`ColumnFilter`] and [`BatchFilter`] traits.

use std::sync::{Arc, OnceLock};

use crate::convert::{
    ArrowBatchConverter, ArrowColumnConverter, boolean_array_to_bitmap, schema_to_arrow,
    type_to_arrow,
};
use arrow_schema::{DataType as ArrowType, SchemaRef};
use par1_format::errors::Result;
use par1_ir::schema::DataType;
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
        schema: OnceLock::new(),
    })
}

struct ColumnAdapter {
    filter: Arc<dyn ArrayFilter>,
    data_type: OnceLock<ArrowType>,
}

impl NativeColumnFilter for ColumnAdapter {
    fn filter(&self, values: &IrColumn, data_type: &DataType) -> Result<Bitmap> {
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
        let values = values.clone_shared()?;
        // SAFETY: only the Arrow builder can install this private adapter,
        // and its native filter is never exposed to callers. The decoder
        // supplies validated, possibly compacted columns of the resolved
        // logical type, which is fixed for this registered filter.
        let array = unsafe { converter.convert_trusted(values)? };
        boolean_array_to_bitmap(&self.filter.filter(array.as_ref())?)
    }

    fn passes_null(&self) -> bool {
        self.filter.passes_null()
    }
}

struct BatchAdapter {
    filter: Arc<dyn BatchFilter>,
    schema: OnceLock<SchemaRef>,
}

impl NativeBatchFilter for BatchAdapter {
    fn filter(&self, batch: &IrBatch) -> Result<Bitmap> {
        let schema = match self.schema.get() {
            Some(schema) => schema,
            None => {
                let schema = schema_to_arrow(batch.schema())?;
                self.schema.get_or_init(|| schema)
            }
        };
        let mut converter =
            ArrowBatchConverter::with_schemas(Arc::clone(batch.schema_arc()), Arc::clone(schema));
        let columns = batch
            .columns()
            .iter()
            .map(IrColumn::clone_shared)
            .collect::<par1_ir::Result<Vec<_>>>()?;
        let batch = IrBatch::new(Arc::clone(batch.schema_arc()), columns, batch.row_count())?;
        // SAFETY: only the Arrow builder installs this private adapter,
        // which callers cannot invoke directly through a native filter.
        // The decoder sends validated, possibly compacted batches of the
        // fixed filter projection in schema order.
        let arrow = unsafe { converter.convert_trusted(batch)? };
        boolean_array_to_bitmap(&self.filter.filter(&arrow)?)
    }
}
