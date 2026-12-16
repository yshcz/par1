//! Map Parquet fields to decoder targets and resolve projections via `par1-ir`.

#[cfg(test)]
mod tests;

use std::sync::Arc;

use par1_format::errors::Result;
use par1_format::metadata::KeyValue;
use par1_format::schema::SchemaDescriptor;
#[cfg(test)]
use par1_ir::schema::MAX_NESTING_DEPTH;
pub(crate) use par1_ir::schema::read::{
    HintSchema, Int96Timestamp, ReadSchemaOptions, SchemaMapping, parquet_to_requested,
};
use par1_ir::schema::{IrSchema, TimeUnit};

/// Native options that affect the mapped output schema.
pub(crate) struct SchemaOptions {
    pub(crate) force_view_types: bool,
    pub(crate) binary_as_string: bool,
    pub(crate) int96_time_unit: TimeUnit,
    pub(crate) int96_timezone: Option<Arc<str>>,
}

impl Default for SchemaOptions {
    fn default() -> Self {
        Self {
            force_view_types: false,
            binary_as_string: false,
            int96_time_unit: TimeUnit::Nanosecond,
            int96_timezone: None,
        }
    }
}

impl SchemaOptions {
    fn to_read_options(&self) -> ReadSchemaOptions {
        let int96 = (self.int96_time_unit != TimeUnit::Nanosecond || self.int96_timezone.is_some())
            .then(|| Int96Timestamp {
                unit: self.int96_time_unit,
                timezone: self.int96_timezone.clone(),
            });
        ReadSchemaOptions {
            force_view_types: self.force_view_types,
            binary_as_string: self.binary_as_string,
            int96,
        }
    }
}

pub(crate) fn parquet_to_schema(
    schema: &SchemaDescriptor,
    key_value_metadata: Option<&[KeyValue]>,
    options: &SchemaOptions,
    hint: Option<&IrSchema>,
) -> Result<SchemaMapping> {
    let hint = hint.map(HintSchema::from);
    par1_ir::schema::read::parquet_to_schema(
        schema,
        key_value_metadata,
        &options.to_read_options(),
        hint.as_ref(),
    )
}

pub(crate) fn parquet_to_schema_with_hint(
    schema: &SchemaDescriptor,
    key_value_metadata: Option<&[KeyValue]>,
    options: &SchemaOptions,
    hint: Option<&HintSchema>,
) -> Result<SchemaMapping> {
    par1_ir::schema::read::parquet_to_schema(
        schema,
        key_value_metadata,
        &options.to_read_options(),
        hint,
    )
}
