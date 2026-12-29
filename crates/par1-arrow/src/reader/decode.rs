//! Arrow output from native pull-driven scans and synchronous/asynchronous readers.

use std::ops::Range;
use std::{io, sync::Arc};

use crate::convert::ArrowBatchConverter;
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;

use super::{
    AdaptiveFeedback, AsyncReadAt, Columns, FetchPolicy, Filter, FilterOrder, FloatCompareMode,
    IoHints, IoRequest, MemoryUsage, OpenOptions, ParquetFile, PredicateSemantics, PruningOptions,
    ReadAt, RequestId, Result, Rows, ScanMetrics, ScanPoll, StringCompareMode, VirtualColumn,
};

impl ParquetFile {
    /// Creates an independent [`ParquetScan`] without reading from storage.
    /// The scan shares this file's footer, schema mapping, and page indexes.
    ///
    /// Attach a source with [`ParquetScan::into_reader`] or
    /// [`ParquetScan::into_async_reader`]. To handle I/O yourself, call
    /// [`ParquetScan::poll_batch`].
    ///
    /// # Errors
    ///
    /// The scan returns [`InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// for invalid options, including
    ///
    /// - An unknown column, row group, or row index, or a mask of the wrong length.
    /// - A virtual column with the wrong type or an invalid virtual extension.
    /// - An invalid filter target or comparison value.
    /// - A zero batch size, batch byte limit, or window byte limit.
    ///
    /// Unsupported features, such as definition or repetition levels above
    /// 255 in a selected or filtered column, return
    /// [`NYI`](par1_format::errors::ParquetErrorKind::NYI).
    pub fn scan(&self, options: ScanOptions) -> Result<ParquetScan> {
        ParquetScan::try_new(self.clone(), options)
    }
}

/// Pull-driven Arrow Parquet scan that performs no storage I/O directly.
///
/// Construct one from [`ParquetFile`] and [`ScanOptions`] with
/// [`ParquetFile::scan`], then either attach a storage source via
/// [`Self::into_reader`] / [`Self::into_async_reader`] or drive it directly:
///
/// - In-place decoding: call [`Self::poll_batch`] to receive Arrow
///   [`RecordBatch`]es directly, including late-materialization fetch policies.
/// - Parallel reads: clone [`ParquetFile`] (sharing its footer, Arrow schema,
///   and attached page indexes) and create independent [`ParquetScan`]s with
///   disjoint [`ScanOptions::with_rows`] plans across worker threads or async
///   tasks.
///
/// Whenever polling returns [`ScanPoll::NeedIo`], call
/// [`Self::drain_requests`] to fetch pending [`IoRequest`] byte ranges
/// (typically scheduled via [`IoScheduler`](super::IoScheduler)) and reply by
/// [`RequestId`] with [`Self::complete`], [`Self::decline`], or
/// [`Self::fail`]. Use [`Self::planned_row_range`] to inspect the file rows
/// covered by the plan without reading from storage.
/// The read plan can be adjusted mid-stream with
/// [`Self::skip_row_group`], [`Self::set_row_group_filter_enabled`], and
/// [`Self::tighten_limit`].
///
/// # Example
///
/// ```
/// # #[cfg(all(feature = "reader", feature = "writer"))]
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use std::sync::Arc;
///
/// use arrow_array::{Int64Array, RecordBatch};
/// use arrow_schema::{DataType, Field, Schema};
/// use bytes::Bytes;
/// use par1_arrow::reader::{OpenOptions, ParquetFile, ScanOptions, ScanPoll};
/// use par1_arrow::writer::ParquetWriter;
///
/// let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
/// let batch = RecordBatch::try_new(
///     Arc::clone(&schema),
///     vec![Arc::new(Int64Array::from(vec![10, 20, 30]))],
/// )?;
/// let mut buf = Vec::new();
/// let mut writer = ParquetWriter::try_new(&mut buf, schema)?;
/// writer.write(&batch)?;
/// writer.finish()?;
/// let bytes = Bytes::from(buf);
///
/// let file = ParquetFile::open(&bytes, OpenOptions::default())?;
/// let mut scan = file.scan(ScanOptions::default())?;
/// let mut requests = Vec::new();
/// let mut rows = 0;
/// loop {
///     match scan.poll_batch()? {
///         ScanPoll::Ready(batch) => rows += batch.num_rows(),
///         ScanPoll::NeedIo => {
///             scan.drain_requests(&mut requests);
///             for req in requests.drain(..) {
///                 let start = usize::try_from(req.range.start)?;
///                 let end = usize::try_from(req.range.end)?;
///                 scan.complete(req.id, bytes.slice(start..end))?;
///             }
///         }
///         ScanPoll::RowGroupSkipped { .. } => {}
///         ScanPoll::Finished => break,
///     }
/// }
/// assert_eq!(rows, 3);
/// # Ok(())
/// # }
/// # #[cfg(not(all(feature = "reader", feature = "writer")))]
/// # fn main() {}
/// ```
#[derive(Debug)]
pub struct ParquetScan {
    native: par1_reader::ParquetScan,
    file: ParquetFile,
    converter: ArrowBatchConverter,
    failed: bool,
}

impl ParquetScan {
    fn try_new(file: ParquetFile, options: ScanOptions) -> Result<Self> {
        let kv = file.footer().properties().key_value_metadata();
        let native = file.native.scan(options.try_into_native(kv)?)?;

        // An unprojected read without virtual columns retains the native file's
        // schema, whose Arrow counterpart was already assembled when opening
        // that file. When projected or extended with virtual columns, rebuild
        // the converter from `native.schema()`, which already incorporates
        // embedded Arrow schema hints and preserves physical field and schema
        // metadata alongside the appended virtual fields.
        let converter = if Arc::ptr_eq(native.schema(), file.native.schema()) {
            ArrowBatchConverter::with_schemas_with_kv(
                Arc::clone(native.schema()),
                Arc::clone(file.arrow_schema()),
                kv,
            )
        } else {
            ArrowBatchConverter::try_new_with_kv(Arc::clone(native.schema()), kv)?
        };

        Ok(Self {
            native,
            file,
            converter,
            failed: false,
        })
    }

    /// Attaches a synchronous [`ReadAt`] storage source to this scan,
    /// keeping the compiled Arrow batch converter without rebuilding it.
    ///
    /// If requests were already drained externally via [`Self::drain_requests`]
    /// and remain unanswered, the returned [`ParquetReader`] fails on
    /// its first read step.
    pub fn into_reader<R: ReadAt>(self, source: R) -> ParquetReader<R> {
        ParquetReader {
            file: self.file,
            converter: self.converter,
            done: self.failed,
            native: self.native.into_reader(source),
        }
    }

    /// Attaches an asynchronous [`AsyncReadAt`] storage source to this scan,
    /// keeping the compiled Arrow batch converter without rebuilding it.
    ///
    /// Synchronous and zero-I/O. If requests were already drained externally
    /// via [`Self::drain_requests`] and remain unanswered, the returned
    /// [`AsyncParquetReader`] fails on its first read step.
    pub fn into_async_reader<R: AsyncReadAt>(self, source: R) -> AsyncParquetReader<R> {
        AsyncParquetReader {
            file: self.file,
            converter: self.converter,
            done: self.failed,
            native: self.native.into_async_reader(source),
        }
    }

    /// The projected Arrow schema.
    pub fn schema(&self) -> &SchemaRef {
        self.converter.schema()
    }

    /// The opened Parquet file from which this scan was configured.
    pub fn file(&self) -> &ParquetFile {
        &self.file
    }

    /// Runtime adaptive feedback gathered so far across completed row groups.
    ///
    /// Pass a clone to [`ScanOptions::with_adaptive_feedback`] when opening
    /// subsequent files of the same query, or combine snapshots from
    /// concurrent file scans with [`AdaptiveFeedback::merge`].
    pub fn adaptive_feedback(&self) -> &AdaptiveFeedback {
        self.native.adaptive_feedback()
    }

    /// Advances the scan until another Arrow batch is available.
    pub fn poll_batch(&mut self) -> Result<ScanPoll<RecordBatch>> {
        self.check_failed()?;
        Ok(match self.native.poll_batch()? {
            ScanPoll::Ready(batch) => {
                let result = self.converter.convert(batch);
                self.failed = result.is_err();
                ScanPoll::Ready(result?)
            }
            ScanPoll::NeedIo => ScanPoll::NeedIo,
            ScanPoll::RowGroupSkipped { row_group, reason } => {
                ScanPoll::RowGroupSkipped { row_group, reason }
            }
            ScanPoll::Finished => ScanPoll::Finished,
        })
    }

    fn check_failed(&self) -> Result<()> {
        if self.failed {
            Err(super::ParquetError::general("The read failed already"))
        } else {
            Ok(())
        }
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        self.native.drain_requests(out);
    }

    /// Answers request `id` with its bytes.
    ///
    /// Fails if `data` is not as long as the request's range, or if `id` is
    /// not a request awaiting an answer. Bytes for a request the reader no
    /// longer needs (its row group was skipped or cut by the limit, or the
    /// read failed) are dropped.
    ///
    /// Such an abandoned request needs no answer: a driver may answer it
    /// (with [`Self::complete`], [`Self::decline`] or [`Self::fail`], each
    /// accepted and dropped), cancel its read, or forget it. Until it is
    /// answered, [`MemoryUsage::in_flight_request_bytes`] counts it; once a
    /// poll returns [`ScanPoll::Finished`], the scan forgets every abandoned
    /// request, and an answer to one is then an unknown id.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        self.native.complete(id, data)
    }

    /// Declines an [`IoIntent::Prefetch`](super::IoIntent::Prefetch) request
    /// `id`.
    ///
    /// The reader does not immediately re-issue `id` as a prefetch, and
    /// instead asks for its range once as
    /// [`IoIntent::Required`](super::IoIntent::Required) if execution comes to
    /// need it. Fails if `id` is required (which also fails the read so the
    /// next poll returns the error) or is not a request awaiting an answer.
    pub fn decline(&mut self, id: RequestId) -> Result<()> {
        self.native.decline(id)
    }

    /// Reports that request `id` failed with `error`.
    ///
    /// A failed prefetch counts as declined; a failed optional pruning request
    /// (Bloom filter or page index) is omitted leniently so the read proceeds
    /// without that pruning aid; a failed required data request fails the read,
    /// and the next poll returns the error as
    /// [`ParquetErrorKind::Io`](par1_format::errors::ParquetErrorKind::Io).
    ///
    /// Unlike [`Self::complete`] and [`Self::decline`], an `id` not awaiting
    /// an answer is ignored rather than returning an error, because a single
    /// failed physical read may cover requests that were already abandoned or
    /// belonged to a finished read.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        self.native.fail(id, error);
    }

    /// Returns the index of the first row group still in the plan.
    /// It may already be waiting for I/O and may still be skipped.
    pub fn peek_row_group_index(&self) -> Option<usize> {
        self.native.peek_row_group_index()
    }

    /// Returns the range of file row numbers still covered by the scan plan,
    /// or `None` if the plan has no candidate rows.
    ///
    /// Call this before polling to bound the rows the scan might return.
    /// For example, selecting rows `2` and `9` gives `2..10`, including the gap.
    /// The bounds use the same zero-based positions as [`Rows::range`],
    /// even if a virtual row number has an offset. Filters, the scan offset,
    /// and the limit can further reduce the result.
    ///
    /// During a scan, a row group waiting for I/O may still be in the plan.
    /// Once a group leaves the plan, its buffered rows no longer contribute
    /// to the range. Use [`Self::poll_batch`] to tell when the scan is done.
    ///
    /// This method performs no storage I/O. It uses row selections and
    /// virtual predicates even when physical statistics are disabled.
    /// With [`PruningOptions::row_group_stats`] enabled,
    /// a lazy footer may also decode metadata for physical filter columns.
    /// If that fails, the group stays in the range. Polling reports the
    /// error if the scan reaches that group.
    ///
    /// # Errors
    ///
    /// Returns an error if the scan has failed, a required row count is
    /// invalid, or a row position or virtual value cannot be represented.
    pub fn planned_row_range(&self) -> Result<Option<Range<u64>>> {
        self.check_failed()?;
        self.native.planned_row_range()
    }

    /// Returns `false` while a group that has left the plan still has
    /// batches to produce. Pending I/O alone can leave the scan at a
    /// boundary, where [`Self::skip_row_group`] can still affect that group.
    pub fn is_at_row_group_boundary(&self) -> bool {
        self.native.is_at_row_group_boundary()
    }

    /// Skips every remaining occurrence of `row_group` in the plan.
    ///
    /// The scan cancels pending work for that group and carries its unused
    /// offset and limit forward. Skipped occurrences report
    /// [`SkipReason::CallerSkipped`](super::SkipReason::CallerSkipped). If a group has
    /// already returned a batch, the rest of that occurrence is unaffected.
    ///
    /// Returns `true` if this call marked the group for skipping.
    pub fn skip_row_group(&mut self, row_group: usize) -> bool {
        self.native.skip_row_group(row_group)
    }

    /// Enables or disables all filters for each remaining occurrence of
    /// `row_group` in the plan. The row selection, offset, and limit still
    /// apply when filters are disabled.
    ///
    /// If the group is waiting for I/O and still in the plan, the scan can
    /// cancel pending work and restart it with the new setting. Once the
    /// scan returns a batch, the rest of that occurrence is unaffected.
    ///
    /// Returns `true` if at least one occurrence changed.
    pub fn set_row_group_filter_enabled(&mut self, row_group: usize, enabled: bool) -> bool {
        self.native.set_row_group_filter_enabled(row_group, enabled)
    }

    /// Limits the rows still to be returned to `remaining_rows`; a limit
    /// never grows.
    ///
    /// The rows count from the next one [`Self::poll_batch`] returns, the
    /// rest of a row group it decodes included. Row groups the new limit does
    /// not reach are reported as
    /// [`SkipReason::LimitReached`](super::SkipReason::LimitReached).
    pub fn tighten_limit(&mut self, remaining_rows: usize) {
        self.native.tighten_limit(remaining_rows);
    }

    /// The memory the reader holds now: the decode state is an estimate,
    /// of a batch of the row group [`Self::poll_batch`] decodes.
    pub fn memory_usage(&self) -> MemoryUsage {
        self.native.memory_usage()
    }

    /// Cumulative [`ScanMetrics`] for the scan so far, including the active
    /// row group, skipped row groups, and page counters
    /// ([`ScanMetrics::pages_decompressed`] and
    /// [`ScanMetrics::pages_skipped`]).
    pub fn metrics(&self) -> ScanMetrics {
        self.native.metrics()
    }
}

/// Declarative options for an Arrow Parquet scan, passed to
/// [`ParquetFile::scan`], [`ParquetReader::open_with`], or
/// [`AsyncParquetReader::open_with`].
///
/// A scan selects rows in three steps, regardless of the order of the
/// builder calls.
///
/// 1. [`Self::with_rows`] selects original rows or schedules row groups.
/// 2. Each row must pass every [`filter`](Self::with_filter) enabled for
///    its group. Filters can use columns omitted from the output.
/// 3. [`Self::with_offset`] skips matching rows, then [`Self::with_limit`]
///    caps the number returned.
///
/// [`Self::with_columns`] selects file columns. Each call to
/// [`Self::with_virtual_column`] appends a computed column to the output.
/// Filters also accumulate. For settings such as the limit or batch size,
/// the last call wins.
///
/// # Example
///
/// ```
/// use par1_arrow::reader::{Columns, Rows, ScanOptions};
///
/// let _options = ScanOptions::new()
///     .with_columns(Columns::names(["id", "name"]))
///     .with_rows(Rows::range(800..1200))
///     .with_offset(10)
///     .with_limit(50);
/// ```
#[derive(Debug, Clone, Default)]
pub struct ScanOptions {
    native: par1_reader::ScanOptions,
    rows: Rows,
    virtual_columns: Vec<VirtualColumn>,
    filters: Vec<Filter>,
}

impl ScanOptions {
    /// Default options reading every column and row.
    pub fn new() -> Self {
        Self::default()
    }

    /// Explicit [`IoHints`] override, if set.
    pub fn io_hints(&self) -> Option<IoHints> {
        self.native.io_hints()
    }

    /// Default comparison rules for static predicates and dynamic snapshots.
    pub fn predicate_semantics(&self) -> PredicateSemantics {
        self.native.predicate_semantics()
    }

    /// Default floating-point comparison mode.
    pub fn float_compare_mode(&self) -> FloatCompareMode {
        self.predicate_semantics().float_compare_mode()
    }

    /// Default UTF-8 comparison mode.
    pub fn string_compare_mode(&self) -> StringCompareMode {
        self.predicate_semantics().string_compare_mode()
    }

    /// Selects the physical file columns included in output batches (default:
    /// [`Columns::All`]); columns referenced only by [`Filter`]s are fetched
    /// automatically when needed. Virtual output columns are registered
    /// separately with [`Self::with_virtual_column`] or
    /// [`Self::with_virtual_columns`].
    pub fn with_columns(mut self, columns: Columns) -> Self {
        self.native = self.native.with_columns(columns);
        self
    }

    /// Appends a [`VirtualColumn`] after the selected file columns and
    /// any virtual columns already added.
    ///
    /// [`ParquetFile::scan`] returns `InvalidInput` if the field type is
    /// anything other than `Int64` or if a `parquet.virtual.*` extension
    /// is invalid or describes a different kind of column.
    pub fn with_virtual_column(mut self, column: VirtualColumn) -> Self {
        self.virtual_columns.push(column);
        self
    }

    /// Appends virtual columns in the order given. This is equivalent
    /// to calling [`Self::with_virtual_column`] once per column.
    ///
    /// ```
    /// use par1_arrow::reader::{ScanOptions, VirtualColumn};
    ///
    /// let options = ScanOptions::new().with_virtual_columns([
    ///     VirtualColumn::row_number("source_row"),
    ///     VirtualColumn::row_group_index("source_group"),
    /// ]);
    /// ```
    pub fn with_virtual_columns(
        mut self,
        columns: impl IntoIterator<Item = VirtualColumn>,
    ) -> Self {
        self.virtual_columns.extend(columns);
        self
    }

    /// Selects which rows or row groups to read (via inclusion or exclusion
    /// [`Rows`] constructors) before filters, `offset`, and `limit` are
    /// applied (default: [`Rows::all()`]).
    pub fn with_rows(mut self, rows: Rows) -> Self {
        self.rows = rows;
        self
    }

    /// Returns at most `limit` rows, counted after selection and filters.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.native = self.native.with_limit(limit);
        self
    }

    /// Skips the first `offset` rows, counted after selection and filters.
    pub fn with_offset(mut self, offset: usize) -> Self {
        self.native = self.native.with_offset(offset);
        self
    }

    /// Adds a filter on a physical or virtual column (for example
    /// [`col`](super::col), [`row_number`](super::row_number), or
    /// [`row_group_index`](super::row_group_index)); a row is returned if it
    /// passes every filter.
    pub fn with_filter(mut self, filter: impl Into<Filter>) -> Self {
        self.filters.push(filter.into());
        self
    }

    /// Adds filters on physical or virtual columns; a row is returned if it
    /// passes every filter.
    pub fn with_filters<I, F>(mut self, filters: I) -> Self
    where
        I: IntoIterator<Item = F>,
        F: Into<Filter>,
    {
        self.filters.extend(filters.into_iter().map(Into::into));
        self
    }

    /// The order the filters run in (default: [`FilterOrder::Adaptive`]).
    pub fn with_filter_order(mut self, order: FilterOrder) -> Self {
        self.native = self.native.with_filter_order(order);
        self
    }

    /// Replaces the scan's comparison defaults. An explicit rule on a predicate
    /// takes precedence, independent of registration order.
    pub fn with_predicate_semantics(mut self, semantics: PredicateSemantics) -> Self {
        self.native = self.native.with_predicate_semantics(semantics);
        self
    }

    /// Sets the default floating-point comparison mode for structured
    /// predicates.
    pub fn with_float_compare_mode(self, mode: FloatCompareMode) -> Self {
        let semantics = self.predicate_semantics().with_float_compare_mode(mode);
        self.with_predicate_semantics(semantics)
    }

    /// Sets the default mode for UTF-8 equality, membership, and ranges.
    pub fn with_string_compare_mode(self, mode: StringCompareMode) -> Self {
        let semantics = self.predicate_semantics().with_string_compare_mode(mode);
        self.with_predicate_semantics(semantics)
    }

    /// The pruning steps the reader runs (default: [`PruningOptions::ALL`]).
    pub fn with_pruning(mut self, pruning: PruningOptions) -> Self {
        self.native = self.native.with_pruning(pruning);
        self
    }

    /// The most rows per batch (default: 8192). Passing `0` fails
    /// [`ParquetFile::scan`] with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    /// Does not apply to a read of no columns ([`Columns::None`] without
    /// virtual columns), which yields one batch per surviving row group.
    pub fn with_batch_size(mut self, rows: usize) -> Self {
        self.native = self.native.with_batch_size(rows);
        self
    }

    /// Soft limit on the decoded bytes of a batch (default: `16 MiB`): wide
    /// rows and nested columns get fewer rows per batch while still allowing
    /// at least one row. Must be at least `1`.
    pub fn with_batch_bytes(mut self, max_bytes: usize) -> Self {
        self.native = self.native.with_batch_bytes(max_bytes);
        self
    }

    /// Target byte budget of each filter evaluation row window (default:
    /// `16 MiB`). Must be at least `1`.
    pub fn with_window_bytes(mut self, max_bytes: usize) -> Self {
        self.native = self.native.with_window_bytes(max_bytes);
        self
    }

    /// When row group bytes are fetched (default: [`FetchPolicy::Adaptive`]).
    pub fn with_fetch_policy(mut self, policy: FetchPolicy) -> Self {
        self.native = self.native.with_fetch_policy(policy);
        self
    }

    /// Maximum bytes the reader may hold ahead of decoding, buffered or in
    /// flight, before declining prefetches (default: `192 MiB`).
    pub fn with_prefetch_bytes(mut self, max_bytes: u64) -> Self {
        self.native = self.native.with_prefetch_bytes(max_bytes);
        self
    }

    /// Overrides the source's [`ReadAt::hints`] or [`AsyncReadAt::hints`] for
    /// this read.
    pub fn with_io_hints(mut self, hints: IoHints) -> Self {
        self.native = self.native.with_io_hints(hints);
        self
    }

    /// Verifies the CRC-32 of the pages that have one (default: `false`); a
    /// mismatch is [`ParquetErrorKind::ChecksumMismatch`](par1_format::errors::ParquetErrorKind::ChecksumMismatch).
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.native = self.native.with_verify_checksums(verify);
        self
    }

    /// Seeds adaptive filter ordering and fetch scheduling with runtime
    /// feedback captured from an earlier read of the same filter chain.
    ///
    /// Reusing feedback across files with different filter counts discards
    /// only per-filter ordering stats and falls back to cold-start order;
    /// advancing a [`DynamicFilter`](super::DynamicFilter)'s generation resets
    /// only that filter's entry.
    pub fn with_adaptive_feedback(mut self, feedback: AdaptiveFeedback) -> Self {
        self.native = self.native.with_adaptive_feedback(feedback);
        self
    }

    fn try_into_native(
        self,
        key_value_metadata: Option<&[par1_format::metadata::KeyValue]>,
    ) -> Result<par1_reader::ScanOptions> {
        let mut native = self.native.with_rows(self.rows.try_into_native()?);
        if !self.virtual_columns.is_empty() {
            let virtual_columns = self
                .virtual_columns
                .into_iter()
                .map(TryInto::try_into)
                .collect::<Result<Vec<_>>>()?;
            native = native.with_virtual_columns(virtual_columns);
        }
        if !self.filters.is_empty() {
            let batch_kv: Option<Arc<[par1_format::metadata::KeyValue]>> = if self
                .filters
                .iter()
                .any(|f| matches!(f, Filter::Batch { .. }))
            {
                key_value_metadata.map(Arc::from)
            } else {
                None
            };
            native = native.with_filters(
                self.filters
                    .into_iter()
                    .map(|f| f.into_native(batch_kv.clone())),
            );
        }
        Ok(native)
    }
}

/// Synchronous Parquet reader yielding `arrow-rs` [`RecordBatch`] values from
/// any [`ReadAt`] source (`std::fs::File`, [`Bytes`], `&R`, `Arc<R>`, or
/// `Box<R>`).
///
/// Decoded native buffers are wrapped in Arrow arrays without copying payload
/// bytes, and [`ArrowBatchConverter`] reuses shared buffers and dictionary
/// arrays across consecutive batches. When the `ipc` feature is enabled,
/// embedded `ARROW:schema` metadata is decoded automatically.
///
/// [`Self::open`] and [`Self::open_with`] open the footer with default
/// [`OpenOptions`] for a single scan. To customize [`OpenOptions`] (such as
/// [`FooterMode::Lazy`](super::FooterMode::Lazy)), reuse a parsed footer
/// across scans, or read row groups in parallel across threads, open a
/// [`ParquetFile`] once and call `file.scan(options)?.into_reader(&source)`.
///
/// Implements [`Iterator`]`<Item = Result<RecordBatch>>`. After a required
/// read or conversion error, the reader ends and subsequent calls yield
/// `None`.
///
/// # Example
///
/// ```no_run
/// # #[cfg(feature = "reader")]
/// # fn main() -> par1_arrow::reader::Result<()> {
/// use std::fs::File;
///
/// use par1_arrow::reader::{Columns, ParquetReader, ScanOptions, col};
///
/// let options = ScanOptions::new()
///     .with_columns(Columns::names(["id"]))
///     .with_filter(col("score").ge(90i64));
/// for batch in ParquetReader::open_with(File::open("scores.parquet")?, options)? {
///     let batch = batch?;
///     let _rows = batch.num_rows();
/// }
/// # Ok(())
/// # }
/// # #[cfg(not(feature = "reader"))]
/// # fn main() {}
/// ```
#[derive(Debug)]
pub struct ParquetReader<R: ?Sized> {
    file: ParquetFile,
    converter: ArrowBatchConverter,
    done: bool,
    native: par1_reader::ParquetReader<R>,
}

impl<R: ReadAt + ?Sized> ParquetReader<R> {
    /// The projected Arrow schema.
    pub fn schema(&self) -> &SchemaRef {
        self.converter.schema()
    }

    /// The opened Parquet file from which this reader was configured.
    pub fn file(&self) -> &ParquetFile {
        &self.file
    }

    /// Current scan metrics.
    pub fn metrics(&self) -> ScanMetrics {
        self.native.metrics()
    }

    /// Runtime adaptive feedback gathered so far across completed row groups.
    pub fn adaptive_feedback(&self) -> &AdaptiveFeedback {
        self.native.adaptive_feedback()
    }
}

impl<R: ReadAt> ParquetReader<R> {
    /// Opens a file and reads every row and column with default options.
    pub fn open(source: R) -> Result<Self> {
        Self::open_with(source, ScanOptions::default())
    }

    /// Opens a file with default [`OpenOptions`] and configures the scan with
    /// `options`.
    ///
    /// If `options` sets [`ScanOptions::with_io_hints`], those hints also
    /// govern opening the footer. For custom [`OpenOptions`] (or to reuse
    /// opened metadata across reads), call [`ParquetFile::open`] followed by
    /// [`ParquetFile::scan`] and [`ParquetScan::into_reader`].
    pub fn open_with(source: R, options: ScanOptions) -> Result<Self> {
        let mut open_options = OpenOptions::default();
        if let Some(hints) = options.io_hints() {
            open_options = open_options.with_io_hints(hints);
        }
        let file = ParquetFile::open(&source, open_options)?;
        Ok(ParquetScan::try_new(file, options)?.into_reader(source))
    }

    /// Returns the source this reader owns.
    pub fn into_inner(self) -> R {
        self.native.into_inner()
    }
}

impl<R: ReadAt> Iterator for ParquetReader<R> {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let result = self
            .native
            .next()?
            .and_then(|batch| self.converter.convert(batch));
        self.done = result.is_err();
        Some(result)
    }
}

/// Asynchronous Parquet reader yielding `arrow-rs` [`RecordBatch`] values from
/// any [`AsyncReadAt`] source (such as `par1-object-store`, `Arc<R>`, or
/// `Box<R>`).
///
/// Runtime-agnostic counterpart to [`ParquetReader`]. Pipelines coalesced
/// range reads and wraps decoded native buffers in Arrow arrays without
/// copying payload bytes. [`Self::open`] and [`Self::open_with`] open the
/// footer with default [`OpenOptions`] for a single scan; open a
/// [`ParquetFile`] via [`ParquetFile::open_async`] to customize
/// [`OpenOptions`], reuse metadata across scans, or read row groups
/// concurrently across tasks.
///
/// [`Self::next_batch`] is cancellation-safe: active fetch futures live inside
/// the reader, so dropping a pending call (for example inside a `select!`)
/// keeps in-flight reads intact. After a required read or conversion error,
/// subsequent calls return `Ok(None)`.
///
/// # Example
///
/// ```no_run
/// # #[cfg(feature = "reader")]
/// # {
/// use par1_arrow::reader::{AsyncParquetReader, AsyncReadAt, Columns, Result, ScanOptions, col};
///
/// async fn read_scores(source: impl AsyncReadAt) -> Result<usize> {
///     let options = ScanOptions::new()
///         .with_columns(Columns::names(["id"]))
///         .with_filter(col("score").ge(90i64));
///     let mut reader = AsyncParquetReader::open_with(source, options).await?;
///     let mut rows = 0;
///     while let Some(batch) = reader.next_batch().await? {
///         rows += batch.num_rows();
///     }
///     Ok(rows)
/// }
/// # }
/// ```
#[derive(Debug)]
pub struct AsyncParquetReader<R: ?Sized> {
    file: ParquetFile,
    converter: ArrowBatchConverter,
    done: bool,
    native: par1_reader::AsyncParquetReader<R>,
}

impl<R: AsyncReadAt + ?Sized> AsyncParquetReader<R> {
    /// The projected Arrow schema.
    pub fn schema(&self) -> &SchemaRef {
        self.converter.schema()
    }

    /// The opened Parquet file from which this reader was configured.
    pub fn file(&self) -> &ParquetFile {
        &self.file
    }

    /// Current scan metrics.
    pub fn metrics(&self) -> ScanMetrics {
        self.native.metrics()
    }

    /// Runtime adaptive feedback gathered so far across completed row groups.
    pub fn adaptive_feedback(&self) -> &AdaptiveFeedback {
        self.native.adaptive_feedback()
    }
}

impl<R: AsyncReadAt> AsyncParquetReader<R> {
    /// Opens a file asynchronously and reads every row and column with default
    /// options.
    pub async fn open(source: R) -> Result<Self> {
        Self::open_with(source, ScanOptions::default()).await
    }

    /// Opens a file asynchronously with default [`OpenOptions`] and configures
    /// the scan with `options`.
    ///
    /// If `options` sets [`ScanOptions::with_io_hints`], those hints also
    /// govern opening the footer. For custom [`OpenOptions`] (or to reuse
    /// opened metadata across reads), call [`ParquetFile::open_async`]
    /// followed by [`ParquetFile::scan`] and
    /// [`ParquetScan::into_async_reader`].
    pub async fn open_with(source: R, options: ScanOptions) -> Result<Self> {
        let mut open_options = OpenOptions::default();
        if let Some(hints) = options.io_hints() {
            open_options = open_options.with_io_hints(hints);
        }
        let file = ParquetFile::open_async(&source, open_options).await?;
        Ok(ParquetScan::try_new(file, options)?.into_async_reader(source))
    }

    /// Returns the source this reader owns.
    pub fn into_inner(self) -> R {
        self.native.into_inner()
    }

    /// Reads and returns the next Arrow batch, or `Ok(None)` once the read has
    /// finished (or after a prior error).
    ///
    /// Cancellation-safe: dropping the returned future while pending preserves
    /// all in-flight fetches inside this reader.
    pub async fn next_batch(&mut self) -> Result<Option<RecordBatch>> {
        if self.done {
            return Ok(None);
        }
        let Some(batch) = (match self.native.next_batch().await {
            Ok(batch) => batch,
            Err(error) => {
                self.done = true;
                return Err(error);
            }
        }) else {
            self.done = true;
            return Ok(None);
        };
        let result = self.converter.convert(batch);
        if result.is_err() {
            self.done = true;
        }
        result.map(Some)
    }
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use super::*;
    use crate::reader::IoFuture;
    use arrow_array::{Int32Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;

    #[test]
    fn unprojected_reader_shares_the_schema_of_its_metadata() {
        let file_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("s", DataType::Utf8, true),
        ]));
        let mut file = Vec::new();
        let batch = RecordBatch::try_new(
            Arc::clone(&file_schema),
            vec![
                Arc::new(Int32Array::from(vec![42])),
                Arc::new(StringArray::from(vec!["text"])),
            ],
        )
        .unwrap();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut file, file_schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let file = Bytes::from(file);
        let original = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let requested = original
            .with_requested_schema(Arc::new(Schema::new(vec![Field::new(
                "s",
                DataType::Utf8View,
                true,
            )])))
            .unwrap();
        assert!(!Arc::ptr_eq(
            original.arrow_schema(),
            requested.arrow_schema()
        ));
        for metadata in [original, requested] {
            let expected = Arc::clone(metadata.arrow_schema());
            let reader = metadata
                .scan(ScanOptions::default())
                .unwrap()
                .into_reader(file.clone());
            assert!(Arc::ptr_eq(&expected, reader.schema()));
            let mut pull_scan = metadata.scan(ScanOptions::default()).unwrap();
            assert!(Arc::ptr_eq(&expected, pull_scan.schema()));
            let batch = loop {
                match pull_scan.poll_batch().unwrap() {
                    ScanPoll::Ready(batch) => break batch,
                    ScanPoll::NeedIo => {
                        let mut requests = Vec::new();
                        pull_scan.drain_requests(&mut requests);
                        assert!(!requests.is_empty());
                        for request in requests {
                            let start = usize::try_from(request.range.start).unwrap();
                            let end = usize::try_from(request.range.end).unwrap();
                            pull_scan
                                .complete(request.id, file.slice(start..end))
                                .unwrap();
                        }
                    }
                    other => panic!("expected a batch, got {other:?}"),
                }
            };
            assert!(Arc::ptr_eq(&expected, batch.schema_ref()));
            let projected = metadata
                .scan(ScanOptions::new().with_columns(Columns::None))
                .unwrap();
            assert!(projected.schema().fields().is_empty());
            assert!(!Arc::ptr_eq(&expected, projected.schema()));
        }
    }

    #[test]
    fn open_with_forwards_full_io_hints_to_footer_reads() {
        use std::future::{Future, ready};
        use std::pin::pin;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
        use std::task::{Context, Poll, Waker};

        struct RecordingSource {
            bytes: Bytes,
            max_read: Arc<AtomicU64>,
            reads: Arc<AtomicUsize>,
        }

        impl RecordingSource {
            fn record(&self, range: &Range<u64>) -> io::Result<Bytes> {
                let len = range.end.saturating_sub(range.start);
                self.max_read.fetch_max(len, Ordering::Relaxed);
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.bytes.read_at(range.clone())
            }
        }

        impl ReadAt for RecordingSource {
            fn size(&self) -> io::Result<u64> {
                Ok(self.bytes.len() as u64)
            }

            fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
                self.record(&range)
            }

            fn hints(&self) -> IoHints {
                IoHints::REMOTE
            }
        }

        impl AsyncReadAt for RecordingSource {
            fn size(&self) -> IoFuture<u64> {
                Box::pin(ready(Ok(self.bytes.len() as u64)))
            }

            fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
                Box::pin(ready(self.record(&range)))
            }

            fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
                let size = self.bytes.len() as u64;
                let start = size.saturating_sub(len);
                Some(Box::pin(ready(
                    self.bytes.read_at(start..size).map(|tail| (size, tail)),
                )))
            }

            fn hints(&self) -> IoHints {
                IoHints::REMOTE
            }
        }

        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3]))],
        )
        .unwrap();
        let mut buf = Vec::new();
        let props = parquet::file::properties::WriterProperties::builder()
            .set_key_value_metadata(Some(vec![parquet::file::metadata::KeyValue::new(
                "pad".to_string(),
                Some("x".repeat(4096)),
            )]))
            .build();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut buf, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let bytes = Bytes::from(buf);

        let cap = 512u64;
        let hints = IoHints::REMOTE
            .with_footer_prefetch(16)
            .with_max_fetch(cap)
            .with_concurrency(4);

        // Sync open_with respects max_fetch during footer reads.
        let sync_max = Arc::new(AtomicU64::new(0));
        let sync_reads = Arc::new(AtomicUsize::new(0));
        let sync_src = RecordingSource {
            bytes: bytes.clone(),
            max_read: Arc::clone(&sync_max),
            reads: Arc::clone(&sync_reads),
        };
        let sync_reader =
            ParquetReader::open_with(sync_src, ScanOptions::new().with_io_hints(hints)).unwrap();
        assert!(sync_max.load(Ordering::Relaxed) <= cap);
        assert!(sync_reads.load(Ordering::Relaxed) >= 8);
        assert_eq!(
            sync_reader.collect::<Result<Vec<_>>>().unwrap()[0].num_rows(),
            3
        );

        // Async open_with respects max_fetch during footer reads.
        let async_max = Arc::new(AtomicU64::new(0));
        let async_reads = Arc::new(AtomicUsize::new(0));
        let async_src = RecordingSource {
            bytes,
            max_read: Arc::clone(&async_max),
            reads: Arc::clone(&async_reads),
        };
        let mut cx = Context::from_waker(Waker::noop());
        let Poll::Ready(res) = pin!(AsyncParquetReader::open_with(
            async_src,
            ScanOptions::new().with_io_hints(hints)
        ))
        .poll(&mut cx) else {
            panic!("ready source must complete immediately");
        };
        let mut async_reader = res.unwrap();
        assert!(async_max.load(Ordering::Relaxed) <= cap);
        assert!(async_reads.load(Ordering::Relaxed) >= 8);
        let Poll::Ready(next) = pin!(async_reader.next_batch()).poll(&mut cx) else {
            panic!("ready source must complete immediately");
        };
        assert_eq!(next.unwrap().unwrap().num_rows(), 3);
    }

    #[test]
    fn cloned_read_options_adapts_arrow_filters_per_file_schema() {
        use std::future::ready;
        use std::pin::pin;
        use std::task::{Context, Poll, Waker};

        use arrow_array::{Array, BooleanArray, Float32Array};

        use super::super::{ArrayFilter, ColumnSelector};

        struct ReadyAsync(Bytes);

        impl AsyncReadAt for ReadyAsync {
            fn size(&self) -> IoFuture<u64> {
                Box::pin(ready(Ok(self.0.len() as u64)))
            }

            fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
                Box::pin(ready(self.0.read_at(range)))
            }

            fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
                let size = self.0.len() as u64;
                let start = size.saturating_sub(len);
                Some(Box::pin(ready(
                    self.0.read_at(start..size).map(|tail| (size, tail)),
                )))
            }
        }

        fn eval_values(
            values: &dyn Array,
            int_pred: fn(i32) -> bool,
            float_pred: fn(f32) -> bool,
        ) -> BooleanArray {
            let mask = if let Some(ints) = values.as_any().downcast_ref::<Int32Array>() {
                ints.values()
                    .iter()
                    .copied()
                    .map(int_pred)
                    .collect::<Vec<_>>()
            } else if let Some(floats) = values.as_any().downcast_ref::<Float32Array>() {
                floats
                    .values()
                    .iter()
                    .copied()
                    .map(float_pred)
                    .collect::<Vec<_>>()
            } else {
                panic!("unexpected array type: {:?}", values.data_type());
            };
            BooleanArray::from(mask)
        }

        struct PositiveFilter;

        impl ArrayFilter for PositiveFilter {
            fn filter(&self, values: &dyn Array) -> Result<BooleanArray> {
                Ok(eval_values(values, |v| v > 0, |v| v > 0.0))
            }
        }

        fn write_batch(batch: &RecordBatch) -> Bytes {
            let mut buf = Vec::new();
            let mut writer =
                parquet::arrow::ArrowWriter::try_new(&mut buf, batch.schema(), None).unwrap();
            writer.write(batch).unwrap();
            writer.close().unwrap();
            Bytes::from(buf)
        }

        fn read_async(bytes: Bytes, options: ScanOptions) -> Vec<RecordBatch> {
            let mut cx = Context::from_waker(Waker::noop());
            let Poll::Ready(reader) =
                pin!(AsyncParquetReader::open_with(ReadyAsync(bytes), options)).poll(&mut cx)
            else {
                panic!("ready source must complete immediately");
            };
            let mut reader = reader.unwrap();
            let mut out = Vec::new();
            loop {
                let Poll::Ready(next) = pin!(reader.next_batch()).poll(&mut cx) else {
                    panic!("ready source must complete immediately");
                };
                match next.unwrap() {
                    Some(batch) => out.push(batch),
                    None => return out,
                }
            }
        }

        let int_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("v", DataType::Int32, false)])),
            vec![Arc::new(Int32Array::from(vec![-5_i32, 3, 12]))],
        )
        .unwrap();
        let float_batch = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new("v", DataType::Float32, false)])),
            vec![Arc::new(Float32Array::from(vec![-1.5_f32, 4.5, 20.0]))],
        )
        .unwrap();
        let int_file = write_batch(&int_batch);
        let float_file = write_batch(&float_batch);

        let options = ScanOptions::new()
            .with_filter(Filter::Column {
                column: ColumnSelector::Name("v".to_owned()),
                filter: Arc::new(PositiveFilter),
            })
            .with_filter(Filter::Batch {
                columns: Columns::Leaves(vec![0]),
                filter: Arc::new(|batch: &RecordBatch| {
                    Ok(eval_values(
                        batch.column(0).as_ref(),
                        |v| v < 10,
                        |v| v < 10.0,
                    ))
                }),
            });

        let sync_int: Vec<i32> = ParquetReader::open_with(int_file.clone(), options.clone())
            .unwrap()
            .flat_map(|b| {
                b.unwrap()
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        let sync_float: Vec<f32> = ParquetReader::open_with(float_file.clone(), options.clone())
            .unwrap()
            .flat_map(|b| {
                b.unwrap()
                    .column(0)
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .unwrap()
                    .values()
                    .to_vec()
            })
            .collect();
        assert_eq!(sync_int, vec![3]);
        assert_eq!(sync_float, vec![4.5]);

        let async_int: Vec<i32> = read_async(int_file, options.clone())
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        let async_float: Vec<f32> = read_async(float_file, options)
            .iter()
            .flat_map(|b| {
                b.column(0)
                    .as_any()
                    .downcast_ref::<Float32Array>()
                    .unwrap()
                    .values()
                    .iter()
                    .copied()
            })
            .collect();
        assert_eq!(async_int, vec![3]);
        assert_eq!(async_float, vec![4.5]);
    }

    #[test]
    fn arrow_pull_reader_drivers_preserve_schema_and_enforce_attach_guard() {
        use std::future::ready;
        use std::pin::pin;
        use std::task::{Context, Poll, Waker};

        use par1_format::errors::ParquetErrorKind;

        struct ReadyAsync(Bytes);

        impl AsyncReadAt for ReadyAsync {
            fn size(&self) -> IoFuture<u64> {
                Box::pin(ready(Ok(self.0.len() as u64)))
            }
            fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
                Box::pin(ready(self.0.read_at(range)))
            }
            fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
                let size = self.0.len() as u64;
                let start = size.saturating_sub(len);
                Some(Box::pin(ready(
                    self.0.read_at(start..size).map(|tail| (size, tail)),
                )))
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("tag", DataType::Utf8, false),
        ]));
        let input = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![10, 20, 30, 40, 50])),
                Arc::new(arrow_array::StringArray::from(vec![
                    "a", "b", "c", "d", "e",
                ])),
            ],
        )
        .unwrap();
        let mut buf = Vec::new();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut buf, Arc::clone(&schema), None).unwrap();
        writer.write(&input).unwrap();
        writer.close().unwrap();
        let bytes = Bytes::from(buf);

        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        let opts = ScanOptions::new()
            .with_columns(Columns::names(["id"]))
            .with_batch_size(2);

        // 1. Direct `ParquetScan` vs `into_reader` vs `into_async_reader` parity + shared SchemaRef.
        let mut direct = file.scan(opts.clone()).unwrap();
        let mut direct_batches = Vec::new();
        let mut reqs = Vec::new();
        loop {
            match direct.poll_batch().unwrap() {
                ScanPoll::Ready(b) => direct_batches.push(b),
                ScanPoll::NeedIo => {
                    direct.drain_requests(&mut reqs);
                    for req in std::mem::take(&mut reqs) {
                        let data = bytes.slice(req.range.start as usize..req.range.end as usize);
                        direct.complete(req.id, data).unwrap();
                    }
                }
                ScanPoll::RowGroupSkipped { .. } => {}
                ScanPoll::Finished => break,
            }
        }
        let direct_metrics = direct.metrics();

        let b_scan = file.scan(opts.clone()).unwrap();
        let b_schema = Arc::clone(b_scan.schema());
        let mut blocking = b_scan.into_reader(bytes.clone());
        assert!(Arc::ptr_eq(&b_schema, blocking.schema()));
        let blocking_batches: Vec<RecordBatch> = blocking.by_ref().collect::<Result<_>>().unwrap();
        assert_eq!(blocking_batches, direct_batches);
        assert_eq!(blocking.metrics().rows_emitted, direct_metrics.rows_emitted);

        let a_scan = file.scan(opts.clone()).unwrap();
        let a_schema = Arc::clone(a_scan.schema());
        let mut async_reader = a_scan.into_async_reader(ReadyAsync(bytes.clone()));
        assert!(Arc::ptr_eq(&a_schema, async_reader.schema()));
        let mut cx = Context::from_waker(Waker::noop());
        let mut async_batches = Vec::new();
        loop {
            let Poll::Ready(res) = pin!(async_reader.next_batch()).poll(&mut cx) else {
                panic!("ready async source must not return Pending");
            };
            match res.unwrap() {
                Some(b) => async_batches.push(b),
                None => break,
            }
        }
        assert_eq!(async_batches, direct_batches);
        assert_eq!(
            async_reader.metrics().rows_emitted,
            direct_metrics.rows_emitted
        );

        // 2. Attach guard on Arrow `into_reader` and `into_async_reader`.
        let mut drained_b = file.scan(opts.clone()).unwrap();
        assert!(matches!(drained_b.poll_batch().unwrap(), ScanPoll::NeedIo));
        reqs.clear();
        drained_b.drain_requests(&mut reqs);
        assert!(!reqs.is_empty());
        let mut attached_b = drained_b.into_reader(bytes.clone());
        let err = attached_b
            .next()
            .expect("expected attach error")
            .unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{err}"
        );
        assert!(attached_b.next().is_none());

        let mut drained_a = file.scan(opts).unwrap();
        assert!(matches!(drained_a.poll_batch().unwrap(), ScanPoll::NeedIo));
        reqs.clear();
        drained_a.drain_requests(&mut reqs);
        let mut attached_a = drained_a.into_async_reader(ReadyAsync(bytes));
        let Poll::Ready(res) = pin!(attached_a.next_batch()).poll(&mut cx) else {
            panic!("attach error must fail immediately");
        };
        let err = res.unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{err}"
        );
        let Poll::Ready(after) = pin!(attached_a.next_batch()).poll(&mut cx) else {
            panic!("post-error poll must finish immediately");
        };
        assert!(after.unwrap().is_none());
    }
}
