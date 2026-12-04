//! Arrow output from native decoder drivers.

use std::{io, ops::Range, sync::Arc};

use crate::convert::ArrowBatchConverter;
use arrow_array::RecordBatch;
use arrow_schema::SchemaRef;
use bytes::Bytes;

use super::{
    DecodeMetrics, FetchPolicy, Filter, FilterOrder, IoHints, IoRequest, MemoryUsage, OpenConfig,
    PollDecode, Projection, PruningOptions, ReadAt, ReaderMetadata, RequestId, Result,
    RowGroupReport, RowGroupSpec, VirtualColumn,
};

/// A caller-driven decoder yielding Arrow batches or independent row groups.
#[derive(Debug)]
pub struct FileDecoder {
    native: par1_reader::FileDecoder,
    metadata: ReaderMetadata,
    converter: ArrowBatchConverter,
    failed: bool,
}

impl FileDecoder {
    /// Configures a file read using already opened metadata.
    pub fn builder(metadata: ReaderMetadata) -> FileDecoderBuilder {
        FileDecoderBuilder::new(metadata)
    }

    /// The projected Arrow schema.
    pub fn schema(&self) -> &SchemaRef {
        self.converter.schema()
    }

    /// The metadata from which this decoder was configured.
    pub fn metadata(&self) -> &ReaderMetadata {
        &self.metadata
    }

    /// Advances the decoder until an independent row group is available.
    pub fn poll_row_group(&mut self) -> Result<PollDecode<RowGroupDecoder>> {
        self.check_failed()?;
        Ok(match self.native.poll_row_group()? {
            PollDecode::Ready(native) => PollDecode::Ready(RowGroupDecoder {
                converter: ArrowBatchConverter::with_schemas(
                    Arc::clone(native.schema()),
                    Arc::clone(self.converter.schema()),
                ),
                native,
                done: false,
            }),
            PollDecode::NeedIo => PollDecode::NeedIo,
            PollDecode::RowGroupSkipped { row_group, reason } => {
                PollDecode::RowGroupSkipped { row_group, reason }
            }
            PollDecode::Finished => PollDecode::Finished,
        })
    }

    /// Advances the decoder until another Arrow batch is available.
    pub fn poll_batch(&mut self) -> Result<PollDecode<RecordBatch>> {
        self.check_failed()?;
        Ok(match self.native.poll_batch()? {
            PollDecode::Ready(batch) => {
                // SAFETY: the native decoder validates layout, required
                // fields, UTF-8, offsets and keys before returning a batch.
                let result = unsafe { self.converter.convert_trusted(batch) };
                self.failed = result.is_err();
                PollDecode::Ready(result?)
            }
            PollDecode::NeedIo => PollDecode::NeedIo,
            PollDecode::RowGroupSkipped { row_group, reason } => {
                PollDecode::RowGroupSkipped { row_group, reason }
            }
            PollDecode::Finished => PollDecode::Finished,
        })
    }

    fn check_failed(&self) -> Result<()> {
        if self.failed {
            Err(super::ParquetError::General(
                "The read failed already".into(),
            ))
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
    /// not a request awaiting an answer. Bytes for a request the decoder no
    /// longer needs (its row group was skipped or cut by the limit, or the
    /// read failed) are dropped.
    ///
    /// Such an abandoned request needs no answer: a driver may answer it
    /// (with [`Self::complete`], [`Self::decline`] or [`Self::fail`], each
    /// accepted and dropped), cancel its read, or forget it. Until it is
    /// answered, [`MemoryUsage::in_flight_request_bytes`] counts it; once a
    /// poll returns [`PollDecode::Finished`], the decoder forgets every
    /// abandoned request, and an answer to one is then an unknown id.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        self.native.complete(id, data)
    }

    /// Declines prefetch `id`; the decoder asks for its range again, as
    /// required, if it comes to need it. Fails if `id` is required (which
    /// also fails the read: the next poll returns the error) or not a
    /// request awaiting an answer.
    ///
    /// The decoder makes no prefetches yet: every request it makes is
    /// required.
    pub fn decline(&mut self, id: RequestId) -> Result<()> {
        self.native.decline(id)
    }

    /// Reports that request `id` failed. A failed prefetch counts as
    /// declined; a failed required request fails the read, and the next poll
    /// returns the error as [`ParquetError::Io`](super::ParquetError::Io).
    ///
    /// Unlike [`Self::complete`] and [`Self::decline`], an `id` not awaiting
    /// an answer is ignored, not an error: a failure carries no bytes that
    /// could go to the wrong request, and a driver whose physical read
    /// failed reports the failure to every request that read covered, some
    /// of which this decoder may no longer know (abandoned ones, after the
    /// read finished). Answering an unknown id with bytes, or declining
    /// one, is a driver's bug, and is reported as one.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        self.native.fail(id, error);
    }

    /// Takes the report of a [`RowGroupDecoder`] from [`Self::poll_row_group`]:
    /// its counters join the decoder's [`Self::metrics`]. The rows of a
    /// [`RowGroupDecoder`] are fixed when it is handed out, so the report does
    /// not change the plan.
    pub fn report_row_group(&mut self, report: RowGroupReport) {
        self.native.report_row_group(report);
    }

    /// The next row group of the plan not yet handed out or reported, if
    /// any; it may still turn out to be skipped (by the offset or the
    /// limit).
    pub fn next_row_group(&self) -> Option<usize> {
        self.native.next_row_group()
    }

    /// Whether no row group is partly handed out, so that a plan change
    /// applies from the next row group on: [`Self::poll_batch`] has not
    /// returned some, but not all, of the batches of a row group.
    pub fn is_at_row_group_boundary(&self) -> bool {
        self.native.is_at_row_group_boundary()
    }

    /// Skips `row_group` if it is still to come (every time the plan has
    /// it, without another reason to skip it already): its requests are
    /// dropped, its buffered bytes released, and it is reported as
    /// [`SkipReason::CallerSkipped`](super::SkipReason::CallerSkipped). Its rows no longer count for the
    /// offset and the limit, which go on to the next row groups. Returns
    /// whether it was skipped. Constant time.
    ///
    /// Row group decoders handed out already, and the rest of the row group
    /// [`Self::poll_batch`] decodes, are not affected.
    pub fn skip_row_group(&mut self, row_group: usize) -> bool {
        self.native.skip_row_group(row_group)
    }

    /// Turns the row filters on or off for `row_group` if it is still to
    /// come. Returns whether the change applies: never yet, as the reads
    /// built so far have no filters.
    pub fn set_row_group_filter_enabled(&mut self, row_group: usize, enabled: bool) -> bool {
        self.native.set_row_group_filter_enabled(row_group, enabled)
    }

    /// Limits the rows still to be returned to `remaining_rows`; a limit
    /// never grows.
    ///
    /// The rows count from the next one [`Self::poll_batch`] returns, the
    /// rest of a row group it decodes included; the rows of row group decoders
    /// [`Self::poll_row_group`] handed out already are not counted (each such
    /// decoder returns the rows it was handed out with). Row groups the new
    /// limit does not reach are reported as [`SkipReason::LimitReached`](super::SkipReason::LimitReached).
    pub fn tighten_limit(&mut self, remaining_rows: usize) {
        self.native.tighten_limit(remaining_rows);
    }

    /// The memory the decoder holds now: the decode state is an estimate,
    /// of a batch of the row group [`Self::poll_batch`] decodes.
    pub fn memory_usage(&self) -> MemoryUsage {
        self.native.memory_usage()
    }

    /// The counters of the read so far: those of the row groups decoded in
    /// place and of the reported row group decoders, and the skips. Pages are
    /// not counted yet.
    pub fn metrics(&self) -> DecodeMetrics {
        self.native.metrics()
    }
}

/// A row group of owned Parquet column chunks, decoded to Arrow batches.
#[derive(Debug)]
pub struct RowGroupDecoder {
    native: par1_reader::RowGroupDecoder,
    converter: ArrowBatchConverter,
    done: bool,
}

impl RowGroupDecoder {
    /// The projected Arrow schema.
    pub fn schema(&self) -> &SchemaRef {
        self.converter.schema()
    }

    /// The row group this decoder decodes.
    pub fn row_group(&self) -> usize {
        self.native.row_group()
    }

    /// The rows of the row group this decoder yields, in row-group-local
    /// coordinates, from when it was handed out: for a decoder of the rest of
    /// a row group ([`FileDecoder::poll_row_group`](FileDecoder::poll_row_group)
    /// after [`poll_batch`](FileDecoder::poll_batch)), the rest only.
    pub fn row_range(&self) -> Range<usize> {
        self.native.row_range()
    }

    /// An estimate of this decoder's peak working memory in bytes: its chunks,
    /// and a batch of every column at the chunk's average decoded row size.
    pub fn estimated_memory_bytes(&self) -> usize {
        self.native.estimated_memory_bytes()
    }

    /// Consumes this decoder, finished or not, and returns its report: the rows
    /// and counters of the batches it yielded since it was handed out.
    pub fn into_report(self) -> RowGroupReport {
        self.native.into_report()
    }
}

impl Iterator for RowGroupDecoder {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let result = self.native.next_batch()?.and_then(|batch| {
            // SAFETY: this is a validated row-group batch in the cached schema.
            unsafe { self.converter.convert_trusted(batch) }
        });
        self.done = result.is_err();
        Some(result)
    }
}

/// Configures a decoder with Arrow output using already opened metadata.
#[derive(Debug, Clone)]
pub struct FileDecoderBuilder {
    native: par1_reader::FileDecoderBuilder,
    metadata: ReaderMetadata,
}

impl FileDecoderBuilder {
    /// Configures a read with all columns and rows by default.
    pub fn new(metadata: ReaderMetadata) -> Self {
        Self {
            native: par1_reader::FileDecoderBuilder::new(metadata.native.clone()),
            metadata,
        }
    }

    /// Builds a pull-driven file decoder.
    pub fn build(self) -> Result<FileDecoder> {
        let native = self.native.build()?;
        // An unprojected read retains the native metadata's schema. Its
        // Arrow counterpart was already assembled when opening that metadata.
        let converter = if Arc::ptr_eq(native.schema(), self.metadata.native.schema()) {
            ArrowBatchConverter::with_schemas(
                Arc::clone(native.schema()),
                Arc::clone(self.metadata.arrow_schema()),
            )
        } else {
            ArrowBatchConverter::try_new(Arc::clone(native.schema()))?
        };
        Ok(FileDecoder {
            native,
            metadata: self.metadata,
            converter,
            failed: false,
        })
    }

    /// Builds a synchronous reader over `source`.
    pub fn build_reader<R: ReadAt>(self, source: R) -> Result<ParquetReader<R>> {
        Ok(ParquetReader::from_decoder(source, self.build()?))
    }

    /// Decodes the columns of `projection` (default: all).
    pub fn with_projection(mut self, projection: Projection) -> Self {
        self.native = self.native.with_projection(projection);
        self
    }

    /// Appends virtual `columns` after the file's columns.
    pub fn with_virtual_columns(mut self, columns: Vec<VirtualColumn>) -> Self {
        self.native = self
            .native
            .with_virtual_columns(columns.into_iter().map(Into::into).collect());
        self
    }

    /// Reads these row groups, every row, in this order.
    pub fn with_row_groups(mut self, row_groups: impl IntoIterator<Item = usize>) -> Self {
        self.native = self.native.with_row_groups(row_groups);
        self
    }

    /// Reads the plan `specs`: row groups in this order, each with its own
    /// selection and filter switch.
    pub fn with_row_group_specs(mut self, specs: Vec<RowGroupSpec>) -> Self {
        self.native = self
            .native
            .with_row_group_specs(specs.into_iter().map(Into::into).collect());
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

    /// Adds a filter; a row is returned if it passes every filter.
    pub fn with_filter(mut self, filter: Filter) -> Self {
        self.native = self.native.with_filter(filter.into_native());
        self
    }

    /// Adds filters; a row is returned if it passes every filter.
    pub fn with_filters(mut self, filters: impl IntoIterator<Item = Filter>) -> Self {
        self.native = self
            .native
            .with_filters(filters.into_iter().map(Filter::into_native));
        self
    }

    /// The order the filters are evaluated in (default:
    /// [`FilterOrder::Adaptive`]).
    pub fn with_filter_order(mut self, order: FilterOrder) -> Self {
        self.native = self.native.with_filter_order(order);
        self
    }

    /// The pruning steps the reader runs (default: [`PruningOptions::ALL`]).
    pub fn with_pruning(mut self, pruning: PruningOptions) -> Self {
        self.native = self.native.with_pruning(pruning);
        self
    }

    /// The most rows per batch (default: 8192). It does not apply to a
    /// read of no columns ([`Projection::None`]), which yields one batch
    /// per row group.
    pub fn with_batch_size(mut self, rows: usize) -> Self {
        self.native = self.native.with_batch_size(rows);
        self
    }

    /// A soft limit on the bytes of a batch: wide rows get fewer rows per
    /// batch.
    pub fn with_batch_bytes(mut self, max_bytes: usize) -> Self {
        self.native = self.native.with_batch_bytes(max_bytes);
        self
    }

    /// The bytes of the row windows the filters run on.
    pub fn with_window_bytes(mut self, max_bytes: usize) -> Self {
        self.native = self.native.with_window_bytes(max_bytes);
        self
    }

    /// When row group bytes are fetched (default: [`FetchPolicy::Adaptive`]).
    pub fn with_fetch_policy(mut self, policy: FetchPolicy) -> Self {
        self.native = self.native.with_fetch_policy(policy);
        self
    }

    /// The bytes the reader may hold ahead of the decoding, buffered or in
    /// flight, before it declines prefetches.
    pub fn with_prefetch_bytes(mut self, max_bytes: u64) -> Self {
        self.native = self.native.with_prefetch_bytes(max_bytes);
        self
    }

    /// Overrides the source's [`ReadAt::hints`] for this read.
    pub fn with_io_hints(mut self, hints: IoHints) -> Self {
        self.native = self.native.with_io_hints(hints);
        self
    }

    /// Verifies the CRC-32 of the pages that have one (default: `false`); a
    /// mismatch is [`ParquetError::ChecksumMismatch`](super::ParquetError::ChecksumMismatch).
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.native = self.native.with_verify_checksums(verify);
        self
    }
}

/// A synchronous Arrow reader over a [`ReadAt`] source.
#[derive(Debug)]
pub struct ParquetReader<R> {
    native: par1_reader::ParquetReader<R>,
    metadata: ReaderMetadata,
    converter: ArrowBatchConverter,
    done: bool,
}

impl<R: ReadAt> ParquetReader<R> {
    /// Opens a file and reads every row and column with default options.
    pub fn open(source: R) -> Result<Self> {
        let metadata = ReaderMetadata::open(&source, OpenConfig::default())?;
        FileDecoderBuilder::new(metadata).build_reader(source)
    }

    /// Drives an already configured decoder synchronously over `source`.
    pub fn from_decoder(source: R, decoder: FileDecoder) -> Self {
        Self {
            native: par1_reader::ParquetReader::from_decoder(source, decoder.native),
            metadata: decoder.metadata,
            converter: decoder.converter,
            done: decoder.failed,
        }
    }

    /// The projected Arrow schema.
    pub fn schema(&self) -> &SchemaRef {
        self.converter.schema()
    }

    /// The metadata from which this reader was configured.
    pub fn metadata(&self) -> &ReaderMetadata {
        &self.metadata
    }

    /// Current decoding metrics.
    pub fn metrics(&self) -> DecodeMetrics {
        self.native.metrics()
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
        let result = self.native.next()?.and_then(|batch| {
            // SAFETY: the native reader yields validated decoder batches.
            unsafe { self.converter.convert_trusted(batch) }
        });
        self.done = result.is_err();
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let original = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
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
            let builder = FileDecoderBuilder::new(metadata.clone());
            let reader = builder.clone().build_reader(file.clone()).unwrap();
            assert!(Arc::ptr_eq(&expected, reader.schema()));
            let mut decoder = builder.build().unwrap();
            let row_group = loop {
                match decoder.poll_row_group().unwrap() {
                    PollDecode::Ready(row_group) => break row_group,
                    PollDecode::NeedIo => {
                        let mut requests = Vec::new();
                        decoder.drain_requests(&mut requests);
                        assert!(!requests.is_empty());
                        for request in requests {
                            let start = usize::try_from(request.range.start).unwrap();
                            let end = usize::try_from(request.range.end).unwrap();
                            decoder
                                .complete(request.id, file.slice(start..end))
                                .unwrap();
                        }
                    }
                    other => panic!("expected a row group, got {other:?}"),
                }
            };
            assert!(Arc::ptr_eq(&expected, row_group.schema()));
            let projected = FileDecoderBuilder::new(metadata)
                .with_projection(Projection::None)
                .build()
                .unwrap();
            assert!(projected.schema().fields().is_empty());
            assert!(!Arc::ptr_eq(&expected, projected.schema()));
        }
    }
}
