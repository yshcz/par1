//! Parallel single-file row-group encoding pipeline for [`crate::Par1Sink`].
//!
//! [`RowGroupProducer`] shreds incoming [`RecordBatch`]es into [`LeafColumn`]s
//! and encodes each Parquet leaf column concurrently on independent
//! [`ColumnEncoder`] tasks, including page compression and Bloom filter
//! folding. Bounded channels cap queued batches per column and in-flight row
//! groups, while finalized [`EncodedChunk`]s stream into
//! [`AsyncParquetWriter::begin_row_group`] in schema order.

use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use datafusion_common::{DataFusionError, Result, internal_err};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion_physical_plan::metrics::{ElapsedComputeFutureExt, Time};
use par1_arrow::writer::{
    AsyncParquetWriter, ColumnEncoder, EncodedChunk, LeafColumn, SchemaDescriptor, WriteOptions,
};
use par1_io::AsyncWriteSink;
use tokio::sync::mpsc::{self, Receiver, Sender};

use super::options::{ParallelWriteConfig, parquet_error_to_datafusion};

type ColumnEncoderTask = SpawnedTask<Result<(EncodedChunk, MemoryReservation)>>;
type RowGroupFinalizeTask = SpawnedTask<Result<Vec<(EncodedChunk, MemoryReservation)>>>;

/// Per-file settings shared by all row groups. The producer hands off
/// finalization tasks in input order while column encoders run concurrently.
pub(crate) struct RowGroupProducer {
    pub(crate) schema: SchemaRef,
    pub(crate) parquet_schema: Arc<SchemaDescriptor>,
    pub(crate) write_options: WriteOptions,
    pub(crate) parallel: ParallelWriteConfig,
    pub(crate) pool: Arc<dyn MemoryPool>,
    pub(crate) elapsed_compute: Time,
}

impl RowGroupProducer {
    async fn run(
        self,
        mut data: Receiver<RecordBatch>,
        rg_tx: Sender<RowGroupFinalizeTask>,
    ) -> Result<()> {
        let max_rg_rows = self.parallel.max_row_group_rows;
        let mut active_rg: Option<ActiveRowGroup> = None;

        while let Some(mut batch) = data.recv().await {
            if batch.num_columns() != self.schema.fields().len() {
                return Err(DataFusionError::Execution(format!(
                    "Incompatible batch schema: writer expects {} columns, got {}",
                    self.schema.fields().len(),
                    batch.num_columns()
                )));
            }

            if batch.num_rows() == 0 {
                continue;
            }

            while batch.num_rows() > 0 {
                let rg = match active_rg.as_mut() {
                    Some(rg) => rg,
                    None => active_rg.insert(self.start_row_group()?),
                };

                let rows_left = max_rg_rows.saturating_sub(rg.rows);
                let take = batch.num_rows().min(rows_left);
                let slice = if take == batch.num_rows() {
                    batch.clone()
                } else {
                    batch.slice(0, take)
                };

                match rg.send_batch(&slice, &self.schema).await? {
                    SendOutcome::Sent => {
                        batch = batch.slice(take, batch.num_rows() - take);
                    }
                    SendOutcome::ChannelClosed => {
                        if let Some(failed_rg) = active_rg.take() {
                            let _ = rg_tx.send(failed_rg.finish()).await;
                        }

                        return Ok(());
                    }
                }

                if rg.rows >= max_rg_rows {
                    let full_rg = active_rg
                        .take()
                        .expect("active row group was initialized above");

                    if rg_tx.send(full_rg.finish()).await.is_err() {
                        return Ok(());
                    }
                }
            }

            tokio::task::consume_budget().await;
        }

        if let Some(final_rg) = active_rg {
            let _ = rg_tx.send(final_rg.finish()).await;
        }

        Ok(())
    }

    fn start_row_group(&self) -> Result<ActiveRowGroup> {
        let encoders = ColumnEncoder::try_new_for_schema(
            &self.schema,
            &self.parquet_schema,
            &self.write_options,
        )
        .map_err(parquet_error_to_datafusion)?;

        let num_columns = encoders.len();
        let mut tasks = Vec::with_capacity(num_columns);
        let mut channels = Vec::with_capacity(num_columns);

        for encoder in encoders {
            let (tx, rx) =
                mpsc::channel::<LeafColumn>(self.parallel.max_buffered_batches_per_stream);
            let reservation = MemoryConsumer::new("Par1Sink(ColumnEncoder)").register(&self.pool);
            let task = SpawnedTask::spawn(
                column_encoder_task(rx, encoder, reservation)
                    .with_elapsed_compute(self.elapsed_compute.clone()),
            );

            channels.push(tx);
            tasks.push(task);
        }

        Ok(ActiveRowGroup {
            tasks,
            channels,
            rows: 0,
        })
    }
}

/// The row count advances only once all leaf encoders accept a batch.
/// Finishing consumes the group and closes all senders before joining tasks.
struct ActiveRowGroup {
    tasks: Vec<ColumnEncoderTask>,
    channels: Vec<Sender<LeafColumn>>,
    rows: usize,
}

enum SendOutcome {
    Sent,
    ChannelClosed,
}

impl ActiveRowGroup {
    async fn send_batch(&mut self, batch: &RecordBatch, schema: &SchemaRef) -> Result<SendOutcome> {
        let mut next_channel = 0;
        for (field, array) in schema.fields().iter().zip(batch.columns()) {
            let leaves = LeafColumn::compute(field, array).map_err(parquet_error_to_datafusion)?;
            for leaf in leaves {
                let Some(tx) = self.channels.get(next_channel) else {
                    return internal_err!(
                        "Parquet leaf column count mismatch: produced leaf index {next_channel}, expected {}",
                        self.channels.len()
                    );
                };

                if tx.send(leaf).await.is_err() {
                    return Ok(SendOutcome::ChannelClosed);
                }

                next_channel += 1;
            }
        }

        if next_channel != self.channels.len() {
            return internal_err!(
                "Parquet leaf column count mismatch: produced {next_channel} leaves, expected {}",
                self.channels.len()
            );
        }

        self.rows += batch.num_rows();
        Ok(SendOutcome::Sent)
    }

    fn finish(self) -> RowGroupFinalizeTask {
        let Self {
            tasks, channels, ..
        } = self;

        // Closing every column sender signals each column encoder to finish its
        // chunk concurrently.
        drop(channels);

        SpawnedTask::spawn(async move {
            let mut chunks = Vec::with_capacity(tasks.len());
            for task in tasks {
                let chunk_and_reservation = task
                    .join_unwind()
                    .await
                    .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??;

                chunks.push(chunk_and_reservation);
            }
            Ok(chunks)
        })
    }
}

async fn column_encoder_task(
    mut rx: Receiver<LeafColumn>,
    mut encoder: ColumnEncoder,
    reservation: MemoryReservation,
) -> Result<(EncodedChunk, MemoryReservation)> {
    while let Some(leaf) = rx.recv().await {
        encoder.write(&leaf).map_err(parquet_error_to_datafusion)?;
        reservation.try_resize(encoder.estimated_chunk_size())?;
        tokio::task::consume_budget().await;
    }
    let chunk = encoder
        .finish_chunk()
        .map_err(parquet_error_to_datafusion)?;

    let chunk_bytes: usize = chunk.slices().map(<[u8]>::len).sum();
    reservation.try_resize(chunk_bytes)?;
    Ok((chunk, reservation))
}

/// Writes row groups in input order. The caller owns file completion and abort.
pub(super) async fn write_file_parallel<W: AsyncWriteSink>(
    writer: &mut AsyncParquetWriter<W>,
    data: Receiver<RecordBatch>,
    producer: RowGroupProducer,
    sink_reservation: &MemoryReservation,
    buffered_bytes: impl Fn(&W) -> usize,
) -> Result<()> {
    let (rg_tx, mut rg_rx) =
        mpsc::channel::<RowGroupFinalizeTask>(producer.parallel.max_parallel_row_groups);
    let producer_task = SpawnedTask::spawn(producer.run(data, rg_tx));

    while let Some(rg_task) = rg_rx.recv().await {
        let chunks = rg_task
            .join_unwind()
            .await
            .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))??;

        let mut rg_writer = writer
            .begin_row_group()
            .map_err(parquet_error_to_datafusion)?;

        let mut col_reservations = Vec::with_capacity(chunks.len());
        for (mut chunk, col_reservation) in chunks {
            rg_writer
                .append(&mut chunk)
                .await
                .map_err(parquet_error_to_datafusion)?;
            drop(chunk);
            col_reservations.push(col_reservation);
        }
        rg_writer
            .finish()
            .await
            .map_err(parquet_error_to_datafusion)?;

        // Release per-column encoder reservations immediately before
        // resizing the sink reservation so ownership transfers without
        // double-counting peak memory.
        drop(col_reservations);
        sink_reservation.try_resize(buffered_bytes(writer.inner()))?;

        tokio::task::consume_budget().await;
    }

    // A closed channel can also mean that shredding failed.
    producer_task
        .join_unwind()
        .await
        .map_err(|e| DataFusionError::ExecutionJoin(Box::new(e)))?
}
