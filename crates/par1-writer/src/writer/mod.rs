//! Unified Parquet file writers: synchronous [`ParquetWriter`] (over
//! [`std::io::Write`]) and asynchronous [`AsyncParquetWriter`] (over
//! [`AsyncWriteSink`](crate::AsyncWriteSink)).
//!
//! Each writer supports both sequential [`IrBatch`] writing (with lazy encoder
//! allocation and automatic row-group splitting) and pre-encoded
//! [`EncodedChunk`] assembly (via `column_encoders`, `write_row_group`, or
//! scoped [`RowGroupWriter`] / [`AsyncRowGroupWriter`] guards).

mod async_framer;
mod async_writer;
mod sync;
#[cfg(test)]
mod tests;

pub use async_writer::{AsyncParquetWriter, AsyncRowGroupWriter};
pub use sync::{ParquetWriter, RowGroupWriter};

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::RowGroupMetadata;
use par1_format::schema::SchemaDescriptor;
use par1_ir::IrBatch;
use par1_ir::geospatial::ResolvedGeospatialType;
use par1_ir::schema::{IrSchema, ir_to_parquet_schema};

use crate::column::{ColumnEncoder, EncodedChunk};
use crate::file::{ColumnCloseResult, FramerOptions};
use crate::geospatial::GeospatialSchema;
use crate::leaf::{WriteLeaf, compute_leaves, incompatible, types_compatible};
use crate::options::WriteOptions;

/// Snapshot of progress and memory usage for a [`ParquetWriter`] or
/// [`AsyncParquetWriter`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WriteMetrics {
    /// Total Parquet file bytes framed so far (including bytes still in the
    /// internal gather buffer).
    pub bytes_written: u64,
    /// Number of completed row groups written so far.
    pub row_groups_written: usize,
    /// Total rows committed across completed row groups.
    pub rows_written: u64,
    /// Rows currently buffered in the in-progress row group.
    pub buffered_rows: usize,
    /// Estimated encoded byte size of the in-progress row group (`0` when no
    /// rows are buffered).
    pub estimated_row_group_bytes: usize,
    /// Estimated memory in bytes held by active internal column encoders
    /// (buffered pages, dictionaries, and Bloom filters; `0` when only
    /// assembling pre-encoded chunks).
    pub memory_bytes: usize,
}

/// Pre-validated file framing inputs produced by [`resolve_file`].
pub(super) struct ResolvedFile {
    pub(super) parquet: Arc<SchemaDescriptor>,
    pub(super) framer_options: FramerOptions,
    pub(super) geospatial: Option<Arc<GeospatialSchema>>,
}

/// Validates `options` and `schema`, resolves the Parquet [`SchemaDescriptor`]
/// and frozen [`GeospatialSchema`] (if any), verifies column encoder support
/// eagerly, and builds [`FramerOptions`].
pub(super) fn resolve_file(schema: &IrSchema, options: &WriteOptions) -> Result<ResolvedFile> {
    options.validate()?;
    let parquet = match options.parquet_schema() {
        Some(parquet) => parquet.clone(),
        None => ir_to_parquet_schema(schema, options.coerce_types(), options.schema_root())?,
    };
    let geospatial = ColumnEncoder::validate_for_schema(schema, &parquet, options)?;

    let kvs = options.key_value_metadata();
    let sorting = options.sorting_columns();
    let framer_options = FramerOptions {
        writer_version: 1,
        created_by: options.created_by().to_string(),
        key_value_metadata: (!kvs.is_empty()).then(|| kvs.to_vec()),
        sorting_columns: (!sorting.is_empty()).then(|| sorting.to_vec()),
        bloom_filter_position: options.bloom_filter_position(),
        offset_index_disabled: !options.offset_index(),
        write_path_in_schema: options.write_path_in_schema(),
    };
    Ok(ResolvedFile {
        parquet: Arc::new(parquet),
        framer_options,
        geospatial,
    })
}

/// Validates that `chunk` has not been appended yet and returns its total byte
/// length and close metadata.
pub(super) fn chunk_close_and_len(chunk: &EncodedChunk) -> Result<(u64, &ColumnCloseResult)> {
    let close = chunk
        .close_result()
        .ok_or_else(|| ParquetError::general("column chunk already appended"))?;
    let write_length = chunk.slices().map(|s| s.len() as u64).sum();
    Ok((write_length, close))
}

/// Validates that `chunk` has not been appended yet and returns its total byte
/// length.
pub(super) fn chunk_byte_len(chunk: &EncodedChunk) -> Result<u64> {
    chunk_close_and_len(chunk).map(|(len, _)| len)
}

/// Decision for the next slice in a sequential `write_leaves` loop.
pub(super) enum SplitDecision {
    /// Flush the current in-progress row group before encoding more rows.
    FlushFirst,
    /// Encode `take` rows starting at the current cursor.
    Take(usize),
}

/// Shared sequential encoding state used by both [`ParquetWriter`] and
/// [`AsyncParquetWriter`].
pub(super) struct EncoderState {
    pub(super) schema: Arc<IrSchema>,
    pub(super) options: WriteOptions,
    /// Lazily allocated on the first sequential `write` / `write_leaves` call
    /// so pure parallel chunk assembly keeps zero encoder memory.
    pub(super) encoders: Option<Vec<ColumnEncoder>>,
    pub(super) buffered_rows: usize,
    max_row_group_rows: Option<usize>,
    max_row_group_bytes: Option<usize>,
    /// Shared frozen geospatial schema computed once at writer creation when
    /// the Parquet or IR schema contains any geospatial column (`None`
    /// otherwise so non-geospatial writers skip spatial allocation).
    pub(super) geospatial: Option<Arc<GeospatialSchema>>,
}

/// Looks up a pre-resolved geospatial type for leaf `col_idx` from the sparse
/// sorted slice produced by [`EncoderState::prepare_leaves`].
#[inline]
pub(super) fn pre_resolved_for(
    observed: &[(usize, ResolvedGeospatialType)],
    col_idx: usize,
) -> Option<&ResolvedGeospatialType> {
    if observed.is_empty() {
        return None;
    }
    observed
        .binary_search_by_key(&col_idx, |(idx, _)| *idx)
        .ok()
        .map(|pos| &observed[pos].1)
}

impl EncoderState {
    pub(super) fn new(
        schema: Arc<IrSchema>,
        options: WriteOptions,
        geospatial: Option<Arc<GeospatialSchema>>,
    ) -> Self {
        let max_row_group_rows = options.max_row_group_rows();
        let max_row_group_bytes = options.max_row_group_bytes();
        Self {
            schema,
            options,
            encoders: None,
            buffered_rows: 0,
            max_row_group_rows,
            max_row_group_bytes,
            geospatial,
        }
    }

    pub(super) fn column_encoders(&self, parquet: &SchemaDescriptor) -> Result<Vec<ColumnEncoder>> {
        ColumnEncoder::try_new_for_schema_with_geospatial(
            &self.schema,
            parquet,
            &self.options,
            self.geospatial.as_deref(),
        )
    }

    pub(super) fn check_no_buffered_rows(&self) -> Result<()> {
        if self.buffered_rows > 0 {
            return Err(ParquetError::invalid_input(
                "flush buffered rows with flush_row_group() before appending pre-encoded row groups"
                    .to_string(),
            ));
        }
        Ok(())
    }

    pub(super) fn validate_batch(&self, batch: &IrBatch) -> Result<Vec<WriteLeaf>> {
        self.check_schema(batch.schema())?;
        compute_leaves(&self.schema, batch)
    }

    pub(super) fn prepare_leaves(
        &mut self,
        parquet: &SchemaDescriptor,
        num_rows: usize,
        leaves: &[WriteLeaf],
    ) -> Result<Vec<(usize, ResolvedGeospatialType)>> {
        if leaves.len() != parquet.num_columns() || leaves.iter().any(|leaf| leaf.len() != num_rows)
        {
            return Err(ParquetError::invalid_input(
                "Leaf count or row count does not match the writer",
            ));
        }
        let mut freshly_created = None;
        let encoders = match &mut self.encoders {
            Some(encoders) => encoders,
            None => freshly_created.insert(ColumnEncoder::try_new_for_schema_with_geospatial(
                &self.schema,
                parquet,
                &self.options,
                self.geospatial.as_deref(),
            )?),
        };
        let mut observed = Vec::new();
        for (idx, (encoder, leaf)) in encoders.iter_mut().zip(leaves).enumerate() {
            if let Some(resolved) = encoder.check(leaf)? {
                observed.push((idx, resolved));
            }
        }
        if let Some(created) = freshly_created {
            self.encoders = Some(created);
        }
        Ok(observed)
    }

    pub(super) fn decide_split(&self, remaining: usize) -> SplitDecision {
        let mut take = remaining;

        if let Some(max) = self.max_row_group_rows {
            take = take.min(max.saturating_sub(self.buffered_rows).max(1));
        }

        if let Some(max) = self.max_row_group_bytes {
            let bytes = self.estimated_row_group_size();
            match bytes.checked_div(self.buffered_rows) {
                // No row size to extrapolate from yet: start with one row.
                None => take = take.min(1),
                Some(_) if bytes >= max => return SplitDecision::FlushFirst,
                // Average size rounds down to zero bytes per row: cap growth to the
                // buffered row count and the remaining byte budget.
                Some(0) => take = take.min(self.buffered_rows.max(1).min(max - bytes)),
                Some(avg) => {
                    let fit = (max - bytes) / avg;
                    if fit == 0 {
                        return SplitDecision::FlushFirst;
                    }
                    take = take.min(fit);
                }
            }
        }

        SplitDecision::Take(take)
    }

    pub(super) fn write_rows(
        &mut self,
        leaves: &[WriteLeaf],
        start: usize,
        end: usize,
        observed: &[(usize, ResolvedGeospatialType)],
    ) -> Result<()> {
        let encoders = self
            .encoders
            .as_mut()
            .expect("prepare_leaves initializes encoders");
        for (idx, (encoder, leaf)) in encoders.iter_mut().zip(leaves).enumerate() {
            encoder.write_range(leaf, start, end, pre_resolved_for(observed, idx))?;
        }
        self.buffered_rows += end - start;
        Ok(())
    }

    pub(super) fn can_stream_full_row_group(&self, take: usize) -> bool {
        self.buffered_rows == 0
            && self.max_row_group_bytes.is_none()
            && self.max_row_group_rows.is_some_and(|max| take == max)
    }

    pub(super) fn is_row_group_full(&self) -> bool {
        let full_rows = self
            .max_row_group_rows
            .is_some_and(|max| self.buffered_rows >= max);
        let full_bytes = self
            .max_row_group_bytes
            .is_some_and(|max| self.estimated_row_group_size() >= max);
        full_rows || full_bytes
    }

    pub(super) fn estimated_row_group_size(&self) -> usize {
        self.encoders.as_ref().map_or(0, |encoders| {
            encoders
                .iter()
                .map(ColumnEncoder::estimated_chunk_size)
                .sum()
        })
    }

    pub(super) fn memory_bytes(&self) -> usize {
        self.encoders.as_ref().map_or(0, |encoders| {
            encoders.iter().map(ColumnEncoder::memory_size).sum()
        })
    }

    pub(super) fn metrics(
        &self,
        bytes_written: u64,
        row_groups: &[RowGroupMetadata],
    ) -> WriteMetrics {
        let rows_written = row_groups.iter().fold(0u64, |sum, rg| {
            sum.wrapping_add(u64::try_from(rg.num_rows()).unwrap_or(0))
        });
        WriteMetrics {
            bytes_written,
            row_groups_written: row_groups.len(),
            rows_written,
            buffered_rows: self.buffered_rows,
            estimated_row_group_bytes: match self.buffered_rows {
                0 => 0,
                _ => self.estimated_row_group_size(),
            },
            memory_bytes: self.memory_bytes(),
        }
    }

    fn check_schema(&self, schema: &IrSchema) -> Result<()> {
        if std::ptr::eq(self.schema.as_ref(), schema) {
            return Ok(());
        }
        if schema.len() != self.schema.len() {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Incompatible schema: writer has {} top-level fields but batch has {} columns",
                self.schema.len(),
                schema.len()
            )));
        }
        for (expected, actual) in self.schema.fields().iter().zip(schema.fields()) {
            if !types_compatible(expected.data_type(), actual.data_type()) {
                return Err(incompatible(expected, actual.data_type()));
            }
        }
        Ok(())
    }
}
