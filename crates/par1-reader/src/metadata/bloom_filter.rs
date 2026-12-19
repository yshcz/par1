//! Pull-driven [`BloomFilterLoader`] for loading Split Block Bloom Filters.

use std::collections::HashMap;
use std::io;
use std::ops::Range;

use bytes::Bytes;
use par1_format::bloom_filter::{BITSET_MAX_LENGTH, BloomFilterHeader, Sbbf};
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::FooterView;

use super::page_index::{check_answer_len, check_targets, new_request};
use crate::file::ParquetFile;
use crate::io::{IoRequest, RangeKind, RequestId};

/// Initial header probe size when a column chunk omits `bloom_filter_length`
/// (Parquet < 2.10). Standard `BloomFilterHeader` structs are 15–19 bytes, so
/// 256 bytes also covers small bitsets (up to 7 blocks) in one round trip.
const BLOOM_HEADER_PROBE_BYTES: u64 = 256;

/// Upper bound on an advertised `bloom_filter_length`: the maximum valid
/// bitset ([`BITSET_MAX_LENGTH`]) plus room for unknown Thrift header fields.
const MAX_BLOOM_FILTER_LEN: u64 = BITSET_MAX_LENGTH as u64 + 4096;

/// Where one bloom filter of a [`BloomFilterLoader`] is.
#[derive(Debug)]
enum BloomState {
    /// Waiting for the whole filter (`bloom_filter_length` was present).
    WaitingWhole { range: Range<u64> },
    /// Waiting for the initial header probe (`bloom_filter_length` was absent).
    WaitingHeader { offset: u64, range: Range<u64> },
    /// Waiting for the bitset after parsing the header in round 1.
    WaitingBitset {
        header: BloomFilterHeader,
        range: Range<u64>,
    },
    /// Decoded and ready to return from [`BloomFilterLoader::poll_filters`].
    Ready(Sbbf),
    /// Omitted (absent, invalid/corrupt, or failed I/O) or already returned.
    Omitted,
}

/// One target of a [`BloomFilterLoader`].
#[derive(Debug)]
struct BloomEntry {
    row_group: usize,
    column: usize,
    state: BloomState,
}

/// Sorted, deduplicated positive structure offsets in `footer` within
/// `file_size`, used to bound header probes when `bloom_filter_length` is
/// omitted without reading into the next chunk, bloom filter, or index.
fn collect_sorted_offsets(footer: FooterView<'_>, file_size: u64) -> Result<Vec<u64>> {
    footer.collect_structure_offsets(file_size)
}

/// Parses a `BloomFilterHeader` and its bitset from the start of `data`.
fn decode_bloom_prefix(data: &[u8]) -> Option<Sbbf> {
    let (header, header_len) = BloomFilterHeader::decode(data).ok()?;
    let bitset_len = header.bitset_length().ok()?;
    let end = header_len.checked_add(bitset_len)?;
    let bitset = data.get(header_len..end)?;
    Sbbf::from_header_and_bitset(&header, bitset).ok()
}

/// Reads the bloom filters of some `(row group, leaf column)` pairs, with
/// the request protocol of [`ParquetScan`](crate::ParquetScan): one round
/// trip when a column chunk records `bloom_filter_length`, or up to two
/// round trips when it is omitted (Parquet < 2.10).
///
/// Every requested range is bounded by [`ParquetFile::file_size`]. Targets
/// without a bloom filter, with out-of-bounds or corrupt metadata/headers, or
/// whose I/O fails are omitted from [`Self::poll_filters`] without failing
/// other valid targets, because a missing bloom filter only prunes less.
#[derive(Debug)]
pub struct BloomFilterLoader {
    file_size: u64,
    entries: Vec<BloomEntry>,
    /// The requests made and not drained yet.
    requests: Vec<IoRequest>,
    /// The entry index of each request awaiting an answer.
    awaiting: HashMap<RequestId, usize>,
}

impl BloomFilterLoader {
    /// A loader of the bloom filters of `targets`, pairs of
    /// `(row group, leaf column)` of `file`, whose ranges are checked against
    /// [`ParquetFile::file_size`]. Fails if a target does not exist. A target
    /// named twice is loaded once.
    pub fn new<F: AsRef<ParquetFile> + ?Sized>(
        file: &F,
        targets: &[(usize, usize)],
    ) -> Result<Self> {
        let file = file.as_ref();
        let footer = file.footer_view();
        check_targets(footer, targets)?;
        let mut targets = targets.to_vec();
        par1_ir::sort::sort(&mut targets);
        targets.dedup();

        let file_size = file.file_size();
        let mut sorted_offsets: Option<Vec<u64>> = None;
        let mut entries = Vec::new();
        let mut requests = Vec::new();
        let mut awaiting = HashMap::new();

        for (row_group, column) in targets {
            let rg = footer.row_group(row_group);
            if column >= rg.num_columns() {
                return Err(ParquetError::general_fmt(format_args!(
                    "Row group {row_group} has {} column chunks, the schema {} leaves",
                    rg.num_columns(),
                    file.parquet_schema().num_columns()
                )));
            }
            let chunk = rg.try_column(column)?;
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
                    if sorted_offsets.is_none() {
                        sorted_offsets = Some(collect_sorted_offsets(footer, file_size)?);
                    }
                    let offsets = sorted_offsets.as_deref().unwrap_or(&[]);
                    let upper = offsets
                        .get(offsets.partition_point(|&o| o <= offset))
                        .copied()
                        .unwrap_or(file_size);
                    let end = offset
                        .saturating_add(BLOOM_HEADER_PROBE_BYTES)
                        .min(upper)
                        .min(file_size);
                    if end <= offset {
                        continue;
                    }
                    let range = offset..end;
                    let request = new_request(
                        range.clone(),
                        RangeKind::BloomFilterHeader,
                        Some((row_group, column)),
                    );
                    (request, BloomState::WaitingHeader { offset, range })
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
        })
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        out.append(&mut self.requests);
    }

    /// Answers request `id` with its bytes. Fails if `data` is not as long
    /// as the request's range, or `id` is not a request awaiting an answer.
    ///
    /// Corrupt bloom filter headers or invalid bitset lengths omit only that
    /// target rather than returning an error.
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
            BloomState::WaitingHeader { offset, .. } => {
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
                let Some(end) = start
                    .checked_add(bitset_len as u64)
                    .filter(|&end| end <= self.file_size)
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

    /// Reports that request `id` failed: the target the request held is
    /// left out of [`Self::poll_filters`] (a missing bloom filter only
    /// prunes less). An `id` not awaiting an answer is ignored.
    pub fn fail(&mut self, id: RequestId, _error: io::Error) {
        if let Some(idx) = self.awaiting.remove(&id) {
            self.entries[idx].state = BloomState::Omitted;
        }
    }

    /// The bloom filters of the targets that have a valid one, keyed by
    /// `(row group, leaf column)`, once all requests finish; `None` while
    /// requests still await answers (including after round 1 when headers had
    /// to be probed first).
    ///
    /// Calling this again after it has returned `Some` returns an empty list.
    #[expect(clippy::type_complexity, reason = "the signature of the design")]
    pub fn poll_filters(&mut self) -> Result<Option<Vec<((usize, usize), Sbbf)>>> {
        if !self.awaiting.is_empty() {
            return Ok(None);
        }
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};

    use super::*;
    use crate::file::ParquetFooter;
    use crate::settings::SchemaOptions;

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
        let parquet = Arc::new(DecodedFooter::new(props, schema, Arc::from(vec![rg])));
        let file = ParquetFile::from_footer(
            ParquetFooter::from_decoded(parquet, 100),
            SchemaOptions::default(),
        )
        .unwrap();

        let err = BloomFilterLoader::new(&file, &[(0, 1)]).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::General(_)));
    }
}
