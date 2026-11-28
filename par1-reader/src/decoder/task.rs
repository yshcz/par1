//! [`DecodeTask`]: the decoding of the rows of one row group from bytes it
//! owns.

use std::ops::Range;
use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, SchemaRef};
use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;

use super::{DecodeMetrics, TaskReport};
use crate::column::{ChunkMeta, ChunkOptions, ColumnChunkReader};

/// A projected column of a read: the leaf it decodes and the type of its
/// arrays. Shared by the decoder and its tasks.
#[derive(Debug)]
pub(crate) struct DecodeColumn {
    /// The leaf column in the Parquet schema.
    pub(crate) leaf: usize,
    pub(crate) descriptor: Arc<ColumnDescriptor>,
    /// The type of the field in the projected schema.
    pub(crate) data_type: DataType,
}

/// The bytes of one column chunk and what the footer says about it.
#[derive(Debug)]
pub(crate) struct TaskChunk {
    pub(crate) data: Bytes,
    pub(crate) meta: ChunkMeta,
    /// The footer's `total_uncompressed_size` of the chunk, for estimates.
    pub(crate) uncompressed_size: u64,
}

/// What a task holds of its columns.
#[derive(Debug)]
enum Columns {
    /// The chunks, before the first batch: the readers are made on the
    /// thread that runs the task.
    Chunks(Vec<TaskChunk>),
    /// One reader per column, and the rows a reader returned beyond the
    /// last batch (when another column of it returned fewer).
    Open {
        readers: Vec<ColumnChunkReader>,
        pending: Vec<Option<ArrayRef>>,
    },
    /// The task failed.
    Failed,
}

/// A decode job that owns every byte it needs: CPU work only, no I/O.
///
/// It is `Send + 'static`, so it can run on any thread. It yields the
/// batches of a row-group-local row range, of the read's batch size (the
/// last one shorter), fixed when the decoder handed it out: tasks of one
/// read can run in any order, or at the same time, and together return the
/// rows of the read once each. Once done (or dropped early),
/// [`Self::into_report`] gives the report for
/// [`FileDecoder::report_task`](crate::FileDecoder::report_task).
///
/// A batch is shorter than the batch size also when a column cannot hold
/// more of the rows in one array (a `Utf8` or `Binary` column past the
/// 2 GiB of its 32-bit offsets, a `FixedSizeBinary` column past 2 GiB of
/// values): the batch is cut to the rows every column holds, and the next
/// one starts after them.
#[derive(Debug)]
pub struct DecodeTask {
    row_group: usize,
    row_range: Range<usize>,
    schema: SchemaRef,
    estimated_memory_bytes: usize,
    rows_emitted: usize,
    metrics: DecodeMetrics,
    batch_size: usize,
    columns: Arc<[DecodeColumn]>,
    options: ChunkOptions,
    state: Columns,
    /// The bytes of the chunks, for the memory accounting of the decoder.
    chunk_bytes: u64,
}

impl DecodeTask {
    /// A task that decodes `row_range` of `row_group` from `chunks`, one per
    /// column of `columns`, in batches of `batch_size` rows.
    pub(crate) fn new(
        row_group: usize,
        row_range: Range<usize>,
        schema: SchemaRef,
        columns: Arc<[DecodeColumn]>,
        chunks: Vec<TaskChunk>,
        batch_size: usize,
        options: ChunkOptions,
    ) -> Self {
        let chunk_bytes: u64 = chunks.iter().map(|c| c.data.len() as u64).sum();
        // The chunks, and one batch of each column at the chunk's average
        // decoded row size.
        let rows = row_range.len().min(batch_size);
        let batches: usize = chunks
            .iter()
            .map(|c| {
                let per_row = c.uncompressed_size / c.meta.num_values.max(1);
                usize::try_from(per_row)
                    .unwrap_or(usize::MAX)
                    .saturating_mul(rows)
            })
            .fold(0, usize::saturating_add);
        Self {
            row_group,
            row_range,
            schema,
            estimated_memory_bytes: usize::try_from(chunk_bytes)
                .unwrap_or(usize::MAX)
                .saturating_add(batches),
            rows_emitted: 0,
            metrics: DecodeMetrics::default(),
            batch_size,
            columns,
            options,
            state: Columns::Chunks(chunks),
            chunk_bytes,
        }
    }

    /// A task over readers made already, at the start of `row_range`.
    #[cfg(test)]
    pub(crate) fn with_readers(
        row_range: Range<usize>,
        schema: SchemaRef,
        columns: Arc<[DecodeColumn]>,
        readers: Vec<ColumnChunkReader>,
        batch_size: usize,
    ) -> Self {
        let mut task = Self::new(
            0,
            row_range,
            schema,
            columns,
            Vec::new(),
            batch_size,
            ChunkOptions::default(),
        );
        task.state = Columns::Open {
            pending: vec![None; readers.len()],
            readers,
        };
        task
    }

    /// The row group the task decodes.
    pub fn row_group(&self) -> usize {
        self.row_group
    }

    /// The rows of the row group the task yields, in row-group-local
    /// coordinates, from when it was handed out: for a task of the rest of
    /// a row group ([`FileDecoder::poll_task`](crate::FileDecoder::poll_task)
    /// after [`poll_batch`](crate::FileDecoder::poll_batch)), the rest only.
    pub fn row_range(&self) -> Range<usize> {
        self.row_range.clone()
    }

    /// The schema of the batches the task yields.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// An estimate of the task's peak working memory in bytes: its chunks,
    /// and a batch of every column at the chunk's average decoded row size.
    pub fn estimated_memory_bytes(&self) -> usize {
        self.estimated_memory_bytes
    }

    /// Consumes the task, finished or not, and returns its report: the rows
    /// and counters of the batches it yielded since it was handed out.
    pub fn into_report(self) -> TaskReport {
        TaskReport {
            row_group: self.row_group,
            rows_emitted: self.rows_emitted,
            metrics: self.metrics,
        }
    }

    /// The rows still to be returned.
    pub(crate) fn rows_left(&self) -> usize {
        match self.state {
            Columns::Failed => 0,
            _ => self.row_range.len() - self.rows_emitted,
        }
    }

    /// Whether the task returns nothing more.
    pub(crate) fn is_done(&self) -> bool {
        self.rows_left() == 0
    }

    /// Makes the rows returned so far the decoder's, for a task handed out
    /// mid row group: the range starts after them, and their counters are
    /// returned and no longer the task's.
    pub(crate) fn hand_off(&mut self) -> DecodeMetrics {
        // `rows_emitted` never exceeds the range's length.
        self.row_range.start += self.rows_emitted;
        self.rows_emitted = 0;
        std::mem::take(&mut self.metrics)
    }

    /// Returns at most `rows` more rows.
    pub(crate) fn tighten(&mut self, rows: usize) {
        let end = self.row_range.start + self.rows_emitted + rows.min(self.rows_left());
        self.row_range.end = end;
    }

    /// The counters so far.
    pub(crate) fn metrics(&self) -> DecodeMetrics {
        self.metrics
    }

    /// The compressed bytes the task holds, until it is done.
    pub(crate) fn buffered_bytes(&self) -> u64 {
        match (&self.state, self.is_done()) {
            (Columns::Failed, _) | (_, true) => 0,
            _ => self.chunk_bytes,
        }
    }

    /// Makes the column readers and skips the rows before the range.
    fn open(&mut self, chunks: Vec<TaskChunk>) -> Result<()> {
        let mut readers = Vec::with_capacity(chunks.len());
        for (column, chunk) in self.columns.iter().zip(chunks) {
            let mut reader = ColumnChunkReader::try_new(
                chunk.data,
                &column.descriptor,
                &chunk.meta,
                &column.data_type,
                &self.options,
            )?;
            debug_assert_eq!(reader.data_type(), &column.data_type);
            let skip = self.row_range.start;
            if skip > 0 {
                let skipped = reader.skip(skip)?;
                if skipped != skip {
                    return Err(chunk_ended(&column.descriptor, self.row_group));
                }
            }
            if reader.rows_left() < self.row_range.len() as u64 {
                return Err(chunk_ended(&column.descriptor, self.row_group));
            }
            readers.push(reader);
        }
        self.metrics.row_groups_read = 1;
        self.metrics.compressed_bytes_consumed = self.chunk_bytes;
        self.state = Columns::Open {
            pending: vec![None; readers.len()],
            readers,
        };
        Ok(())
    }

    /// The next batch of at most `want` rows.
    fn batch(&mut self, want: usize) -> Result<RecordBatch> {
        let Columns::Open { readers, pending } = &mut self.state else {
            return Err(ParquetError::General(
                "The decode task has no open columns".to_string(),
            ));
        };
        if readers.is_empty() {
            let options = RecordBatchOptions::new().with_row_count(Some(want));
            return RecordBatch::try_new_with_options(
                Arc::clone(&self.schema),
                Vec::new(),
                &options,
            )
            .map_err(arrow_error);
        }

        // Rows a column holds already from the last read bound the batch,
        // so that each column contributes one array, without a copy.
        let want = pending
            .iter()
            .flatten()
            .map(|a| a.len())
            .fold(want, usize::min);
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(readers.len());
        let mut rows = want;
        for ((reader, held), column) in readers
            .iter_mut()
            .zip(pending.iter_mut())
            .zip(&*self.columns)
        {
            let array = match held.take() {
                Some(array) => array,
                None => reader.read(want)?,
            };
            if array.is_empty() {
                return Err(chunk_ended(&column.descriptor, self.row_group));
            }
            rows = rows.min(array.len());
            arrays.push(array);
        }
        if arrays.iter().any(|a| a.len() > rows) {
            for (array, held) in arrays.iter_mut().zip(pending.iter_mut()) {
                if array.len() > rows {
                    *held = Some(array.slice(rows, array.len() - rows));
                    *array = array.slice(0, rows);
                }
            }
        }
        RecordBatch::try_new(Arc::clone(&self.schema), arrays).map_err(arrow_error)
    }
}

/// An Arrow error assembling a batch: arrays that do not fit the schema
/// (nulls in a column whose field is not nullable).
fn arrow_error(e: arrow_schema::ArrowError) -> ParquetError {
    ParquetError::General(format!("Cannot assemble a record batch: {e}"))
}

/// The error of a column chunk that ends before the rows its footer gives.
fn chunk_ended(column: &ColumnDescriptor, row_group: usize) -> ParquetError {
    ParquetError::General(format!(
        "The column chunk of {} in row group {row_group} ends before its rows",
        column.path().parts().join(".")
    ))
}

/// Yields the task's batches, in row order. After an error it yields
/// nothing more.
impl Iterator for DecodeTask {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let left = self.rows_left();
        if left == 0 {
            return None;
        }
        let state = std::mem::replace(&mut self.state, Columns::Failed);
        let result = match state {
            Columns::Chunks(chunks) => self.open(chunks),
            Columns::Failed => return None,
            open @ Columns::Open { .. } => {
                self.state = open;
                Ok(())
            }
        }
        .and_then(|()| self.batch(left.min(self.batch_size)));
        match result {
            Ok(batch) => {
                let rows = batch.num_rows();
                self.rows_emitted += rows;
                self.metrics.rows_decoded += rows as u64;
                self.metrics.rows_emitted += rows as u64;
                Some(Ok(batch))
            }
            Err(e) => {
                self.state = Columns::Failed;
                Some(Err(e))
            }
        }
    }
}
