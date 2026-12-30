//! DataFusion [`DataSink`] and [`FileSink`] backed by `par1`'s asynchronous
//! Parquet writer.
//!
//! [`Par1Sink`] writes one or more Parquet files to any [`ObjectStore`] via
//! [`ObjectStoreWriter`] and [`AsyncParquetWriter`], supporting single-file
//! writes, multi-file parallel output, Hive-style partitioning through
//! DataFusion's demuxer, and optional single-file parallel column/row-group
//! encoding.
//!
//! # Execution paths and trade-offs
//!
//! - **Parallel single-file encoding** (active when
//!   `allow_single_file_parallelism` is `true`, `max_row_group_bytes` is unset,
//!   and the output schema has at least one field): shreds incoming batches into
//!   leaf columns and encodes each Parquet leaf column concurrently on
//!   independent tasks, including final page compression and Bloom filter
//!   folding. Bounded channels cap queued batches per column
//!   (`maximum_buffered_record_batches_per_stream`) and in-flight row groups
//!   (`maximum_parallel_row_group_writers`), while finalized chunks stream into
//!   [`AsyncParquetWriter::begin_row_group`] in schema order.
//! - **Sequential streaming** (active when `allow_single_file_parallelism` is
//!   `false`, `max_row_group_bytes` is configured, or the output schema is
//!   empty): feeds batches directly to [`AsyncParquetWriter::write`]. This
//!   avoids per-column task overhead on small or already-partitioned writes and
//!   supports byte-bounded row-group splitting.
//!
//! Rotated files finish independently. Single-file and Hive channels stay
//! open until input ends, so those writers check the demux result before
//! publishing. A later failure never rolls back completed files.

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use async_trait::async_trait;
use bytes::Bytes;
use datafusion_common::config::TableParquetOptions;
use datafusion_common::{
    DataFusionError, Result, internal_datafusion_err, internal_err, not_impl_err,
};
use datafusion_common_runtime::{JoinSet, SpawnedTask};
use datafusion_datasource::display::FileGroupDisplay;
use datafusion_datasource::file_sink_config::{FileSink, FileSinkConfig};
use datafusion_datasource::sink::{DataSink, DataSinkExec};
use datafusion_datasource::write::demux::{
    DemuxedStreamReceiver, FileMetadata as DemuxFileMetadata,
};
use datafusion_datasource::write::get_writer_schema;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryReservation};
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_expr::dml::InsertOp;
use datafusion_physical_expr_common::sort_expr::LexRequirement;
use datafusion_physical_plan::metrics::{
    Count, ElapsedComputeFutureExt, ExecutionPlanMetricsSet, MetricBuilder, MetricCategory,
    MetricsSet,
};
use datafusion_physical_plan::{DisplayAs, DisplayFormatType, ExecutionPlan};
use futures::FutureExt;
use object_store::ObjectStore;
use object_store::path::Path;
use par1_arrow::writer::{AsyncParquetWriter, FileMetadata, SortingColumn, WriteOptions};
use par1_io::{AsyncWriteSink, WriteFuture};
use par1_object_store::{DEFAULT_PART_SIZE, ObjectStoreWriter};
use tokio::sync::mpsc::Receiver;
use tokio::sync::watch;
use tokio::task::JoinError;

use crate::writer::options::{
    lex_requirement_to_sorting_columns, parallel_write_config, parquet_error_to_datafusion,
    table_parquet_options_to_write_options,
};
use crate::writer::parallel::{RowGroupProducer, write_file_parallel};

type CompletedFile = (Path, FileMetadata, u64);

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputState {
    Running,
    Succeeded,
    Failed,
}

/// Writes a stream of Arrow record batches to one or more Parquet files.
///
/// [`Par1Format`](crate::Par1Format) builds a [`DataSinkExec`] containing
/// this sink for `COPY TO` and append writes. For custom execution plans,
/// [`create_writer_physical_plan`] checks the write mode and encoding
/// settings before execution.
///
/// # From batches to files
///
/// DataFusion's [`FileSink`] routes batches to files according to the
/// output path and partition columns in [`FileSinkConfig`]. For example,
/// partitioning by `region` sends each value to its own directory.
/// [`TableParquetOptions`] controls the encoding of each file.
///
/// Files can be written concurrently. Within one file, the sink can also
/// encode columns concurrently and assemble row groups in input order.
/// This uses bounded queues when `allow_single_file_parallelism` is on,
/// the schema has columns, and `max_row_group_bytes` is unset. Otherwise
/// the writer consumes batches sequentially.
///
/// [`DataSink::write_all`] reports the total row count on success.
/// Single-file and Hive writers check that the input succeeded before
/// publishing. Rotated directory files are published as they finish.
/// Multi-file writes are not atomic. On error, [`Self::written`] still lists
/// successful files, including uploads that finished during cleanup.
///
/// # Writing to an in-memory object store
///
/// This example uses the low-level [`DataSink`] interface directly.
///
/// ```
/// # use std::sync::Arc;
/// # use arrow_array::{Int64Array, RecordBatch};
/// # use arrow_schema::{DataType, Field, Schema};
/// # use datafusion_common::config::TableParquetOptions;
/// # use datafusion_common::parquet_config::DFParquetCompression;
/// # use datafusion_datasource::ListingTableUrl;
/// # use datafusion_datasource::file_groups::FileGroup;
/// # use datafusion_datasource::file_sink_config::{FileOutputMode, FileSinkConfig};
/// use datafusion_datasource::sink::DataSink;
/// # use datafusion_execution::TaskContext;
/// # use datafusion_execution::object_store::ObjectStoreUrl;
/// # use datafusion_expr::dml::InsertOp;
/// # use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
/// # use futures_util::stream;
/// # use object_store::memory::InMemory;
/// use par1_datafusion::Par1Sink;
///
/// # fn main() -> datafusion_common::Result<()> {
/// # let rt = tokio::runtime::Builder::new_current_thread()
/// #     .enable_all()
/// #     .build()
/// #     .unwrap();
/// # rt.block_on(async {
/// let store = Arc::new(InMemory::new());
/// let ctx = Arc::new(TaskContext::default());
/// ctx.runtime_env()
///     .register_object_store(ObjectStoreUrl::parse("memory://")?.as_ref(), store);
///
/// let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
/// let batch = RecordBatch::try_new(
///     Arc::clone(&schema),
///     vec![Arc::new(Int64Array::from(vec![1, 2, 3]))],
/// )?;
///
/// let config = FileSinkConfig {
///     original_url: "memory:///out.parquet".to_string(),
///     object_store_url: ObjectStoreUrl::parse("memory://")?,
///     file_group: FileGroup::default(),
///     table_paths: vec![ListingTableUrl::parse("memory:///out.parquet")?],
///     output_schema: Arc::clone(&schema),
///     table_partition_cols: vec![],
///     insert_op: InsertOp::Append,
///     keep_partition_by_columns: false,
///     file_extension: "parquet".to_string(),
///     file_output_mode: FileOutputMode::SingleFile,
/// };
///
/// let mut opts = TableParquetOptions::default();
/// opts.global.compression = Some(DFParquetCompression::Uncompressed);
/// let sink = Par1Sink::new(config, opts);
/// let input = Box::pin(RecordBatchStreamAdapter::new(
///     schema,
///     stream::iter(vec![Ok(batch)]),
/// ));
/// let rows = sink.write_all(input, &ctx).await?;
/// assert_eq!(rows, 3);
/// assert_eq!(sink.written().len(), 1);
/// # Ok(())
/// # })
/// # }
/// ```
pub struct Par1Sink {
    config: FileSinkConfig,
    parquet_options: TableParquetOptions,
    sorting_columns: Option<Vec<SortingColumn>>,
    written: Arc<Mutex<HashMap<Path, FileMetadata>>>,
    metrics: ExecutionPlanMetricsSet,
}

impl fmt::Debug for Par1Sink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Par1Sink")
            .field("original_url", &self.config.original_url)
            .field("sorting_columns", &self.sorting_columns)
            .finish_non_exhaustive()
    }
}

impl DisplayAs for Par1Sink {
    fn fmt_as(&self, t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match t {
            DisplayFormatType::Default | DisplayFormatType::Verbose => {
                write!(f, "Par1Sink(file_groups=")?;
                FileGroupDisplay(&self.config.file_group).fmt_as(t, f)?;
                write!(f, ")")
            }
            DisplayFormatType::TreeRender => write!(f, ""),
        }
    }
}

impl Par1Sink {
    /// Creates a new [`Par1Sink`] from DataFusion sink and Parquet table
    /// options.
    pub fn new(config: FileSinkConfig, parquet_options: TableParquetOptions) -> Self {
        Self {
            config,
            parquet_options,
            sorting_columns: None,
            written: Arc::new(Mutex::new(HashMap::new())),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }

    /// Sets optional Parquet [`SortingColumn`] metadata recorded on every
    /// written row group.
    pub fn with_sorting_columns(mut self, sorting_columns: Option<Vec<SortingColumn>>) -> Self {
        self.sorting_columns = sorting_columns;
        self
    }

    /// Returns the underlying DataFusion [`TableParquetOptions`].
    pub fn parquet_options(&self) -> &TableParquetOptions {
        &self.parquet_options
    }

    /// Returns the configured Parquet sorting columns, if any.
    pub fn sorting_columns(&self) -> Option<&[SortingColumn]> {
        self.sorting_columns.as_deref()
    }

    /// Returns a snapshot of the [`FileMetadata`] for every completed file,
    /// keyed by its object-store [`Path`].
    pub fn written(&self) -> HashMap<Path, FileMetadata> {
        self.written
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn build_write_options(&self) -> Result<WriteOptions> {
        table_parquet_options_to_write_options(
            &self.parquet_options,
            self.sorting_columns.as_deref(),
        )
    }

    fn record_completed_file(
        &self,
        rows_written_counter: &Count,
        bytes_written_counter: &Count,
        total_rows: &mut u64,
        (path, parquet_meta_data, file_bytes): CompletedFile,
    ) -> Result<()> {
        let file_rows = u64::try_from(parquet_meta_data.num_rows()).unwrap_or(0);

        *total_rows = total_rows.saturating_add(file_rows);
        rows_written_counter.add(usize::try_from(file_rows).unwrap_or(usize::MAX));
        bytes_written_counter.add(usize::try_from(file_bytes).unwrap_or(usize::MAX));

        let mut written_files = self
            .written
            .lock()
            .map_err(|_| internal_datafusion_err!("Par1Sink written metadata lock poisoned"))?;

        if written_files.contains_key(&path) {
            return internal_err!("duplicate entry detected for partitioned file {path}");
        }

        written_files.insert(path, parquet_meta_data);
        Ok(())
    }
}

/// Builds a DataFusion [`DataSinkExec`] physical plan writing to [`Par1Sink`].
///
/// Designed to be called directly from `FileFormat::create_writer_physical_plan`.
/// Validates `conf.insert_op` (only [`InsertOp::Append`] is supported) and
/// `parquet_options` eagerly so unsupported options fail during planning.
///
/// When `order_requirements` can be mapped to simple leaf columns in the
/// Parquet writer schema, the resulting [`SortingColumn`] list is attached to
/// the sink; non-column order expressions (such as `ORDER BY random()`) are
/// skipped without failing the write plan.
///
/// # Errors
///
/// Returns [`DataFusionError::NotImplemented`] for non-append insert
/// operations, modular encryption, content-defined chunking, or unsupported
/// fallback encodings, and [`DataFusionError::Configuration`] for invalid
/// writer option values.
pub fn create_writer_physical_plan(
    input: Arc<dyn ExecutionPlan>,
    conf: FileSinkConfig,
    parquet_options: TableParquetOptions,
    order_requirements: Option<LexRequirement>,
) -> Result<Arc<dyn ExecutionPlan>> {
    if conf.insert_op != InsertOp::Append {
        return not_impl_err!(
            "Only append writes are implemented for Par1Sink; {:?} is not supported",
            conf.insert_op
        );
    }

    // Validate options eagerly at planning time.
    let _ = table_parquet_options_to_write_options(&parquet_options, None)?;

    let sorting_columns = order_requirements.as_ref().and_then(|requirements| {
        let writer_schema = get_writer_schema(&conf);
        lex_requirement_to_sorting_columns(requirements, conf.output_schema(), &writer_schema)
            .ok()
            .filter(|columns| !columns.is_empty())
    });

    let sink = Arc::new(Par1Sink::new(conf, parquet_options).with_sorting_columns(sorting_columns));
    Ok(Arc::new(DataSinkExec::new(input, sink, order_requirements)))
}

#[async_trait]
impl FileSink for Par1Sink {
    fn config(&self) -> &FileSinkConfig {
        &self.config
    }

    async fn spawn_writer_tasks_and_join(
        &self,
        context: &Arc<TaskContext>,
        mut demux_task: SpawnedTask<Result<()>>,
        mut file_stream_rx: DemuxedStreamReceiver,
        object_store: Arc<dyn ObjectStore>,
    ) -> Result<u64> {
        let rows_written_counter = MetricBuilder::new(&self.metrics)
            .with_category(MetricCategory::Rows)
            .global_counter("rows_written");

        let bytes_written_counter =
            MetricBuilder::new(&self.metrics).global_bytes_counter("bytes_written");

        let elapsed_compute = MetricBuilder::new(&self.metrics).elapsed_compute(0);

        let write_options = self.build_write_options()?;
        let parallel = parallel_write_config(&self.parquet_options);
        let writer_schema = get_writer_schema(&self.config);
        let part_size = match context
            .session_config()
            .options()
            .execution
            .objectstore_writer_buffer_size
        {
            0 => DEFAULT_PART_SIZE,
            configured => configured,
        };

        let use_parallel = parallel.allow_single_file_parallelism
            && !parallel.has_max_row_group_bytes
            && !writer_schema.fields().is_empty();

        // DataFusion rotates unpartitioned directory files as it reads.
        // Single-file and Hive senders are held for the entire input stream.
        let wait_for_input = !self.config.table_partition_cols.is_empty()
            || self
                .config
                .file_output_mode
                .single_file_output(&self.config.table_paths[0]);
        let (input_tx, input_rx) = watch::channel(InputState::Running);
        let mut tasks = JoinSet::new();
        let mut state = WriterJoinState {
            sink: self,
            rows_written: &rows_written_counter,
            bytes_written: &bytes_written_counter,
            total_rows: 0,
            writer_err: None,
            panic: None,
        };
        let mut demux_result: Result<()> = Ok(());

        loop {
            // Observe writer failures even while the input stream is idle.
            let next_file = if tasks.is_empty() {
                file_stream_rx.recv().await
            } else {
                futures::select_biased! {
                    joined = tasks.join_next().fuse() => {
                        if let Some(joined) = joined
                            && !state.record_join(joined)
                        {
                            break;
                        }
                        continue;
                    }
                    next = file_stream_rx.recv().fuse() => next,
                }
            };
            let Some((DemuxFileMetadata { path, size }, rx)) = next_file else {
                demux_result = state.record_demux((&mut demux_task).await);
                break;
            };

            let sink = CountingSink {
                inner: ObjectStoreWriter::new(Arc::clone(&object_store), path.clone())
                    .with_part_size(part_size),
                bytes_written: Arc::clone(&size),
            };
            let writer = match AsyncParquetWriter::try_new_with(
                sink,
                Arc::clone(&writer_schema),
                write_options.clone(),
            )
            .map_err(parquet_error_to_datafusion)
            {
                Ok(writer) => writer,
                Err(err) => {
                    drop(rx);
                    state.writer_err.get_or_insert(err);
                    break;
                }
            };
            let producer = use_parallel.then(|| RowGroupProducer {
                schema: Arc::clone(&writer_schema),
                parquet_schema: Arc::clone(writer.parquet_schema()),
                write_options: write_options.clone(),
                parallel,
                pool: Arc::clone(context.memory_pool()),
                elapsed_compute: elapsed_compute.clone(),
            });
            let reservation =
                MemoryConsumer::new(format!("Par1Sink[{path}]")).register(context.memory_pool());
            let input = input_rx.clone();
            let elapsed = elapsed_compute.clone();
            tasks.spawn(async move {
                let write = write_file(writer, rx, producer, reservation, input, wait_for_input);
                // Parallel encoders already report their own compute time.
                let metadata = if use_parallel {
                    write.await?
                } else {
                    write.with_elapsed_compute(elapsed).await?
                };
                Ok(metadata.map(|meta| (path, meta, size.load(Ordering::Relaxed))))
            });
        }

        input_tx.send_replace(if demux_result.is_ok() && !state.has_failure() {
            InputState::Succeeded
        } else {
            InputState::Failed
        });
        // Dropping an unfinished demux task closes the per-file senders.
        drop(demux_task);
        drop(file_stream_rx);

        // Do not lose a successful upload just because another one failed first.
        while let Some(joined) = tasks.join_next().await {
            if !state.record_join(joined) {
                input_tx.send_replace(InputState::Failed);
            }
        }

        if let Some(payload) = state.panic {
            std::panic::resume_unwind(payload);
        }
        if let Some(err) = state.writer_err {
            return Err(err);
        }
        demux_result?;
        Ok(state.total_rows)
    }
}

struct WriterJoinState<'a> {
    sink: &'a Par1Sink,
    rows_written: &'a Count,
    bytes_written: &'a Count,
    total_rows: u64,
    writer_err: Option<DataFusionError>,
    panic: Option<Box<dyn Any + Send>>,
}

impl WriterJoinState<'_> {
    fn has_failure(&self) -> bool {
        self.writer_err.is_some() || self.panic.is_some()
    }

    fn record_join(
        &mut self,
        joined: std::result::Result<Result<Option<CompletedFile>>, JoinError>,
    ) -> bool {
        match joined {
            Ok(Ok(Some(file))) => {
                if let Err(err) = self.sink.record_completed_file(
                    self.rows_written,
                    self.bytes_written,
                    &mut self.total_rows,
                    file,
                ) {
                    self.writer_err.get_or_insert(err);
                    return false;
                }
                true
            }
            Ok(Ok(None)) => true,
            Ok(Err(err)) => {
                self.writer_err.get_or_insert(err);
                false
            }
            Err(err) if err.is_panic() => {
                self.panic.get_or_insert_with(|| err.into_panic());
                false
            }
            Err(err) => {
                self.writer_err.get_or_insert_with(|| join_error(err));
                false
            }
        }
    }

    fn record_demux(&mut self, joined: std::result::Result<Result<()>, JoinError>) -> Result<()> {
        match joined {
            Ok(res) => res,
            Err(err) if err.is_panic() => {
                self.panic.get_or_insert_with(|| err.into_panic());
                Ok(())
            }
            Err(err) => Err(join_error(err)),
        }
    }
}

fn join_error(err: JoinError) -> DataFusionError {
    DataFusionError::ExecutionJoin(Box::new(err))
}

#[async_trait]
impl DataSink for Par1Sink {
    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn schema(&self) -> &SchemaRef {
        self.config.output_schema()
    }

    async fn write_all(
        &self,
        data: SendableRecordBatchStream,
        context: &Arc<TaskContext>,
    ) -> Result<u64> {
        FileSink::write_all(self, data, context).await
    }
}

/// Thin [`AsyncWriteSink`] adapter around [`ObjectStoreWriter`] that updates
/// DataFusion's demuxer byte counter as framed bytes are accepted.
struct CountingSink {
    inner: ObjectStoreWriter,
    bytes_written: Arc<AtomicU64>,
}

impl CountingSink {
    fn buffered_bytes(&self) -> usize {
        self.inner.buffered_bytes()
    }
}

impl AsyncWriteSink for CountingSink {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        let len = buf.len() as u64;
        Box::pin(async move {
            self.inner.write(buf).await?;
            self.bytes_written.fetch_add(len, Ordering::Relaxed);
            Ok(())
        })
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        self.inner.complete()
    }

    fn flush(&mut self) -> WriteFuture<'_, ()> {
        self.inner.flush()
    }

    fn abort(&mut self) -> WriteFuture<'_, ()> {
        self.inner.abort()
    }
}

async fn write_file(
    mut writer: AsyncParquetWriter<CountingSink>,
    rx: Receiver<RecordBatch>,
    producer: Option<RowGroupProducer>,
    reservation: MemoryReservation,
    mut input: watch::Receiver<InputState>,
    wait_for_input: bool,
) -> Result<Option<FileMetadata>> {
    let result = match producer {
        Some(producer) => {
            write_file_parallel(
                &mut writer,
                rx,
                producer,
                &reservation,
                CountingSink::buffered_bytes,
            )
            .await
        }
        None => write_file_sequential(&mut writer, rx, &reservation).await,
    };
    if let Err(err) = result {
        let _ = writer.abort().await;
        return Err(err);
    }

    // Only non-rotating channels need to distinguish EOF from demux failure.
    let publish = if wait_for_input {
        input
            .wait_for(|state| *state != InputState::Running)
            .await
            .is_ok_and(|state| *state == InputState::Succeeded)
    } else {
        *input.borrow() != InputState::Failed
    };
    if !publish {
        let _ = writer.abort().await;
        return Ok(None);
    }
    writer
        .finish()
        .await
        .map(Some)
        .map_err(parquet_error_to_datafusion)
}

async fn write_file_sequential(
    writer: &mut AsyncParquetWriter<CountingSink>,
    mut rx: Receiver<RecordBatch>,
    reservation: &MemoryReservation,
) -> Result<()> {
    while let Some(batch) = rx.recv().await {
        writer
            .write(&batch)
            .await
            .map_err(parquet_error_to_datafusion)?;
        let tracked = writer
            .metrics()
            .memory_bytes
            .saturating_add(writer.inner().buffered_bytes());
        reservation.try_resize(tracked)?;
        tokio::task::consume_budget().await;
    }
    Ok(())
}

const _: () = {
    const fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<Par1Sink>();
};
