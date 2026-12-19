//! Pull-driven [`BloomFilterLoader`] for loading Split Block Bloom Filters for
//! selected `(row_group, leaf)` targets.

use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::bloom_filter::{BITSET_MAX_LENGTH, BloomFilterHeader, Sbbf};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::FooterView;

use super::page_index::{check_answer_len, new_request};
use crate::file::ParquetFile;
use crate::file::footer::RowGroupChunkCache;
use crate::io::{IoRequest, RangeKind, RequestId, Requester};

/// Initial header probe size when a column chunk omits `bloom_filter_length`.
const BLOOM_HEADER_PROBE_BYTES: u64 = 256;

/// Upper bound on an advertised `bloom_filter_length`.
const MAX_BLOOM_FILTER_LEN: u64 = BITSET_MAX_LENGTH as u64 + 4096;

/// Checks that each `(row group, leaf column)` target exists in `footer`.
fn check_targets(footer: FooterView<'_>, targets: &[(usize, usize)]) -> Result<()> {
    let num_row_groups = footer.num_row_groups();
    let num_columns = footer.schema().columns().len();
    match targets
        .iter()
        .find(|&&(rg, col)| rg >= num_row_groups || col >= num_columns)
    {
        Some((rg, col)) => Err(ParquetError::invalid_input_fmt(format_args!(
            "Row group {rg}, column {col} is not in a file of {num_row_groups} row groups and {num_columns} columns"
        ))),
        None => Ok(()),
    }
}

#[derive(Debug)]
enum BloomState {
    WaitingWhole {
        range: Range<u64>,
    },
    WaitingHeader {
        offset: u64,
        upper: u64,
        range: Range<u64>,
    },
    WaitingBitset {
        header: BloomFilterHeader,
        range: Range<u64>,
    },
    Ready(Sbbf),
    Omitted,
}

#[derive(Debug)]
struct BloomEntry {
    row_group: usize,
    column: usize,
    state: BloomState,
}

fn decode_bloom_prefix(data: &[u8]) -> Option<Sbbf> {
    let (header, header_len) = BloomFilterHeader::decode(data).ok()?;
    let bitset_len = header.bitset_length().ok()?;
    let end = header_len.checked_add(bitset_len)?;
    let bitset = data.get(header_len..end)?;
    Sbbf::from_header_and_bitset(&header, bitset).ok()
}

impl ParquetFile {
    /// Creates a pull-driven [`BloomFilterLoader`] for the requested
    /// `(row_group, leaf)` targets.
    ///
    /// Fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if any target references a non-existent row group or leaf column.
    /// Duplicate targets are requested once, and targets without a recorded
    /// bloom filter in the footer are skipped.
    pub fn bloom_filter_loader(&self, targets: &[(usize, usize)]) -> Result<BloomFilterLoader> {
        BloomFilterLoader::new(self, targets)
    }
}

/// Pull-driven state machine that loads Split Block Bloom Filters for selected
/// `(row_group, leaf)` targets using the crate's [`IoRequest`] protocol.
///
/// Construct via [`ParquetFile::bloom_filter_loader`]. When a chunk records
/// `bloom_filter_length`, the filter is read in a single round; otherwise the
/// header is probed first (clamped to the file size and the next structure
/// offset) and a follow-up bitset request is emitted only if the bitset did not
/// already fit in the probe and fits within the same boundary. Corrupt or
/// unreadable filters are omitted gracefully so pruning stays sound.
///
/// One-shot: [`Self::poll_filters`] returns `Ok(Some(filters))` once all
/// requests settle, and any subsequent call returns an error.
#[derive(Debug)]
pub struct BloomFilterLoader {
    file_size: u64,
    entries: Vec<BloomEntry>,
    requests: Vec<IoRequest>,
    awaiting: HashMap<RequestId, usize>,
    consumed: bool,
}

impl BloomFilterLoader {
    fn new(file: &ParquetFile, targets: &[(usize, usize)]) -> Result<Self> {
        Self::new_with_cache(file, targets, None)
    }

    /// Like [`Self::new`], reusing any chunks already decoded in `cached` for
    /// the active row group.
    pub(crate) fn new_with_cache(
        file: &ParquetFile,
        targets: &[(usize, usize)],
        cached: Option<&RowGroupChunkCache>,
    ) -> Result<Self> {
        let footer = file.footer_view();
        check_targets(footer, targets)?;
        let mut targets = targets.to_vec();
        par1_ir::sort::sort(&mut targets);
        targets.dedup();

        let file_size = file.file_size();
        let mut sorted_offsets: Option<Option<Arc<[u64]>>> = None;
        let mut entries = Vec::new();
        let mut requests = Vec::new();
        let mut awaiting = HashMap::new();

        for (row_group, column) in targets {
            let chunk = match cached.and_then(|c| c.get_cached(row_group, column)) {
                Some(chunk) => chunk,
                None => footer.try_column(row_group, column)?,
            };
            let Some(raw_offset) = chunk.bloom_filter_offset() else {
                continue;
            };
            let Ok(offset) = u64::try_from(raw_offset) else {
                continue;
            };
            if offset >= file_size {
                continue;
            }

            let (request, state) = match chunk.bloom_filter_length() {
                Some(raw_len) => {
                    let Ok(len) = u64::try_from(raw_len) else {
                        continue;
                    };
                    if len == 0 || len > MAX_BLOOM_FILTER_LEN {
                        continue;
                    }
                    let Some(end) = offset.checked_add(len).filter(|&end| end <= file_size) else {
                        continue;
                    };
                    let range = offset..end;
                    let request = new_request(
                        range.clone(),
                        RangeKind::BloomFilterBitset,
                        Some((row_group, column)),
                    );
                    (request, BloomState::WaitingWhole { range })
                }
                None => {
                    let offsets = sorted_offsets
                        .get_or_insert_with(|| file.bloom_structure_offsets().ok())
                        .as_deref();
                    let Some(offsets) = offsets else {
                        continue;
                    };
                    let upper = offsets
                        .get(offsets.partition_point(|&o| o <= offset))
                        .copied()
                        .unwrap_or(file_size)
                        .min(file_size);
                    let end = offset.saturating_add(BLOOM_HEADER_PROBE_BYTES).min(upper);
                    if end <= offset {
                        continue;
                    }
                    let range = offset..end;
                    let request = new_request(
                        range.clone(),
                        RangeKind::BloomFilterHeader,
                        Some((row_group, column)),
                    );
                    (
                        request,
                        BloomState::WaitingHeader {
                            offset,
                            upper,
                            range,
                        },
                    )
                }
            };

            let idx = entries.len();
            awaiting.insert(request.id, idx);
            requests.push(request);
            entries.push(BloomEntry {
                row_group,
                column,
                state,
            });
        }

        Ok(Self {
            file_size,
            entries,
            requests,
            awaiting,
            consumed: false,
        })
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        out.append(&mut self.requests);
    }

    /// Answers request `id` with its bytes, decoding the filter (or queueing
    /// its follow-up bitset request) immediately and dropping `data`.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        let Some(&idx) = self.awaiting.get(&id) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "I/O request {id:?} does not await an answer from the bloom filter loader"
            )));
        };
        let range = match &self.entries[idx].state {
            BloomState::WaitingWhole { range }
            | BloomState::WaitingHeader { range, .. }
            | BloomState::WaitingBitset { range, .. } => range,
            BloomState::Ready(_) | BloomState::Omitted => {
                unreachable!("awaiting bloom filter entry must be waiting")
            }
        };
        check_answer_len(id, range, &data)?;
        self.awaiting.remove(&id);

        let state = std::mem::replace(&mut self.entries[idx].state, BloomState::Omitted);
        match state {
            BloomState::WaitingWhole { .. } => {
                if let Some(sbbf) = decode_bloom_prefix(&data) {
                    self.entries[idx].state = BloomState::Ready(sbbf);
                }
            }
            BloomState::WaitingHeader { offset, upper, .. } => {
                let Ok((header, header_len)) = BloomFilterHeader::decode(&data) else {
                    return Ok(());
                };
                let Ok(bitset_len) = header.bitset_length() else {
                    return Ok(());
                };
                if let Some(bitset) = header_len
                    .checked_add(bitset_len)
                    .and_then(|end| data.get(header_len..end))
                {
                    if let Ok(sbbf) = Sbbf::from_header_and_bitset(&header, bitset) {
                        self.entries[idx].state = BloomState::Ready(sbbf);
                    }
                    return Ok(());
                }
                let Some(start) = offset.checked_add(header_len as u64) else {
                    return Ok(());
                };
                let bound = upper.min(self.file_size);
                let Some(end) = start
                    .checked_add(bitset_len as u64)
                    .filter(|&end| end <= bound)
                else {
                    return Ok(());
                };
                let range = start..end;
                let target = (self.entries[idx].row_group, self.entries[idx].column);
                let request =
                    new_request(range.clone(), RangeKind::BloomFilterBitset, Some(target));
                self.awaiting.insert(request.id, idx);
                self.requests.push(request);
                self.entries[idx].state = BloomState::WaitingBitset { header, range };
            }
            BloomState::WaitingBitset { header, .. } => {
                if let Ok(sbbf) = Sbbf::from_header_and_bitset(&header, &data) {
                    self.entries[idx].state = BloomState::Ready(sbbf);
                }
            }
            BloomState::Ready(_) | BloomState::Omitted => {
                unreachable!("awaiting bloom filter entry must be waiting")
            }
        }
        Ok(())
    }

    /// Reports that request `id` failed, omitting that filter gracefully.
    pub fn fail(&mut self, id: RequestId, _error: io::Error) {
        if let Some(idx) = self.awaiting.remove(&id) {
            self.entries[idx].state = BloomState::Omitted;
        }
    }

    /// Polls for the decoded bloom filters.
    ///
    /// Returns `Ok(None)` while any request awaits an answer. Once all targets
    /// settle, returns `Ok(Some(filters))` once; any subsequent call returns an
    /// error.
    #[expect(clippy::type_complexity, reason = "returns keyed bloom filters")]
    pub fn poll_filters(&mut self) -> Result<Option<Vec<((usize, usize), Sbbf)>>> {
        if self.consumed {
            return Err(ParquetError::general(
                "The bloom filter loader already completed",
            ));
        }
        if !self.awaiting.is_empty() {
            return Ok(None);
        }
        self.consumed = true;
        let mut out = Vec::new();
        for entry in &mut self.entries {
            if let BloomState::Ready(sbbf) =
                std::mem::replace(&mut entry.state, BloomState::Omitted)
            {
                out.push(((entry.row_group, entry.column), sbbf));
            }
        }
        Ok(Some(out))
    }
}

impl Requester for BloomFilterLoader {
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        BloomFilterLoader::drain_requests(self, out);
    }

    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        BloomFilterLoader::complete(self, id, data)
    }

    fn decline(&mut self, id: RequestId) -> Result<()> {
        Err(ParquetError::invalid_input_fmt(format_args!(
            "I/O request {id:?} of the bloom filter loader is required and cannot be declined"
        )))
    }

    fn fail(&mut self, id: RequestId, error: io::Error) {
        BloomFilterLoader::fail(self, id, error);
    }

    fn buffered_bytes(&self) -> u64 {
        0
    }
}

#[cfg(test)]
mod tests {
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileMetadata, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};

    use super::*;
    use crate::file::{PageIndexKind, PageIndexProvider};
    use crate::settings::{IndexErrorPolicy, OpenOptions, SchemaOptions};

    #[test]
    fn bloom_filter_loader_rejects_truncated_row_group_column_chunk() {
        let c0 = PrimitiveType::builder("a", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap()
            .into();
        let c1 = PrimitiveType::builder("b", PhysicalType::INT32)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap()
            .into();
        let root = GroupType::builder("root")
            .with_fields(vec![c0, c1])
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(root));
        let props = FileProperties::new(2, 1, None, None, None);
        let rg = RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]);
        let footer = Arc::new(DecodedFooter::new(props, schema, Arc::from(vec![rg])));
        let file =
            ParquetFile::from_metadata(FileMetadata::from(footer), 100, SchemaOptions::default())
                .unwrap();

        let err = file.bloom_filter_loader(&[(0, 1)]).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::General(_)));
    }

    #[test]
    fn page_index_and_bloom_loaders_drop_raw_bytes_immediately_and_report_zero_buffered() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use arrow_array::{Int64Array, RecordBatch};
        use arrow_schema::{DataType, Field, Schema};
        use par1_arrow::writer::{
            BloomFilterOptions, ParquetWriter, StatisticsLevel, WriteOptions,
        };

        struct TrackedBytes {
            data: Vec<u8>,
            live: Arc<AtomicUsize>,
        }
        impl AsRef<[u8]> for TrackedBytes {
            fn as_ref(&self) -> &[u8] {
                &self.data
            }
        }
        impl Drop for TrackedBytes {
            fn drop(&mut self) {
                self.live.fetch_sub(self.data.len(), Ordering::SeqCst);
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..128)),
                Arc::new(Int64Array::from_iter_values(1000..1128)),
            ],
        )
        .unwrap();
        let opts = WriteOptions::new()
            .with_dictionary(false)
            .with_data_page_rows(32)
            .with_statistics(StatisticsLevel::Page)
            .with_bloom_filter(Some(BloomFilterOptions::new()));
        let mut out = Vec::new();
        let mut writer = ParquetWriter::try_new_with(&mut out, schema, opts).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
        let file_bytes = Bytes::from(out);
        let file = ParquetFile::open(&file_bytes, OpenOptions::default()).unwrap();

        // PageIndexLoader drops each response's raw Bytes inside `complete`
        // before remaining requests settle.
        let targets = [
            (0, 0, PageIndexKind::Column),
            (0, 0, PageIndexKind::Offset),
            (0, 1, PageIndexKind::Column),
            (0, 1, PageIndexKind::Offset),
        ];
        let mut pi_loader = file
            .page_index_loader(&targets, IndexErrorPolicy::Fail)
            .unwrap();
        assert_eq!(Requester::buffered_bytes(&pi_loader), 0);
        let mut reqs = Vec::new();
        pi_loader.drain_requests(&mut reqs);
        assert_eq!(reqs.len(), 4);
        assert!(Requester::decline(&mut pi_loader, reqs[0].id).is_err());

        let live = Arc::new(AtomicUsize::new(0));
        for req in &reqs {
            let slice = file_bytes[req.range.start as usize..req.range.end as usize].to_vec();
            live.fetch_add(slice.len(), Ordering::SeqCst);
            let tracked = Bytes::from_owner(TrackedBytes {
                data: slice,
                live: Arc::clone(&live),
            });
            pi_loader.complete(req.id, tracked).unwrap();
            // Raw response buffer must already be dropped after decoding.
            assert_eq!(live.load(Ordering::SeqCst), 0);
            assert_eq!(Requester::buffered_bytes(&pi_loader), 0);
        }
        let decoded = pi_loader.poll_indexes().unwrap().unwrap();
        assert!(decoded.column_index(0, 0).is_some());
        assert!(decoded.offset_index(0, 1).is_some());
        assert!(pi_loader.poll_indexes().is_err());

        // BloomFilterLoader also drops raw Bytes immediately inside `complete`.
        let mut bf_loader = file.bloom_filter_loader(&[(0, 0), (0, 1)]).unwrap();
        assert_eq!(Requester::buffered_bytes(&bf_loader), 0);
        let mut bf_reqs = Vec::new();
        bf_loader.drain_requests(&mut bf_reqs);
        assert_eq!(bf_reqs.len(), 2);
        assert!(Requester::decline(&mut bf_loader, bf_reqs[0].id).is_err());
        for req in &bf_reqs {
            let slice = file_bytes[req.range.start as usize..req.range.end as usize].to_vec();
            live.fetch_add(slice.len(), Ordering::SeqCst);
            let tracked = Bytes::from_owner(TrackedBytes {
                data: slice,
                live: Arc::clone(&live),
            });
            bf_loader.complete(req.id, tracked).unwrap();
            assert_eq!(live.load(Ordering::SeqCst), 0);
            assert_eq!(Requester::buffered_bytes(&bf_loader), 0);
        }
        let filters = bf_loader.poll_filters().unwrap().unwrap();
        assert_eq!(filters.len(), 2);
        assert!(bf_loader.poll_filters().is_err());
    }
}
