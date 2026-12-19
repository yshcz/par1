//! Pull-driven [`PageIndexLoader`] for loading selected
//! `(row_group, leaf, PageIndexKind)` column and offset indexes.

use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    ChunkIndexLocations, FooterView, decode_leaf_column_index, decode_offset_index,
};
use par1_format::schema::ColumnDescriptor;

use crate::file::footer::RowGroupChunkCache;
use crate::file::{PageIndexKind, PageIndexProvider, ParquetFile, SparsePageIndex};
use crate::io::{IoIntent, IoRequest, RangeKind, RequestId, Requester};
use crate::settings::IndexErrorPolicy;

/// Fails if `data` is not the length of `range`.
pub(super) fn check_answer_len(id: RequestId, range: &Range<u64>, data: &Bytes) -> Result<()> {
    let want = range.end - range.start;
    if data.len() as u64 == want {
        Ok(())
    } else {
        Err(ParquetError::invalid_input_fmt(format_args!(
            "I/O request {id:?} for {range:?} answered with {} bytes instead of {want}",
            data.len()
        )))
    }
}

/// Builds a fresh required [`IoRequest`] for `range`.
pub(super) fn new_request(
    range: Range<u64>,
    kind: RangeKind,
    target: Option<(usize, usize)>,
) -> IoRequest {
    IoRequest {
        id: RequestId::fresh(),
        range,
        intent: IoIntent::Required,
        priority: 0,
        kind,
        row_group: target.and_then(|(rg, _)| u32::try_from(rg).ok()),
        column: target.and_then(|(_, col)| u32::try_from(col).ok()),
        page: None,
    }
}

/// Checks that each `(row group, leaf column, kind)` target exists in `footer`.
fn check_index_targets(
    footer: FooterView<'_>,
    targets: &[(usize, usize, PageIndexKind)],
) -> Result<()> {
    let num_row_groups = footer.num_row_groups();
    let num_columns = footer.schema().columns().len();
    match targets
        .iter()
        .find(|&&(rg, col, _)| rg >= num_row_groups || col >= num_columns)
    {
        Some((rg, col, _)) => Err(ParquetError::invalid_input_fmt(format_args!(
            "Row group {rg}, column {col} is not in a file of {num_row_groups} row groups and {num_columns} columns"
        ))),
        None => Ok(()),
    }
}

/// Which index of a column chunk.
#[derive(Debug, Clone)]
enum IndexTargetKind {
    /// A column index, of this leaf.
    Column(Arc<ColumnDescriptor>),
    Offset,
}

/// State of one recorded index entry inside [`PageIndexLoader`].
#[derive(Debug)]
enum IndexState {
    /// Waiting for its I/O response.
    Waiting,
    /// Decoded into `PageIndexLoader::decoded` (or discarded after a `Fail`
    /// error on another target); raw bytes were already dropped.
    Decoded,
    /// Failed validation, I/O, or Thrift decoding.
    Failed(ParquetError),
}

/// One recorded index a [`PageIndexLoader`] loads.
#[derive(Debug)]
struct IndexEntry {
    row_group: usize,
    column: usize,
    kind: IndexTargetKind,
    range: Range<u64>,
    state: IndexState,
}

impl IndexEntry {
    fn describe(&self) -> String {
        let what = match self.kind {
            IndexTargetKind::Column(_) => "column index",
            IndexTargetKind::Offset => "offset index",
        };
        format!(
            "The {what} of row group {}, column {} at {:?}",
            self.row_group, self.column, self.range
        )
    }

    /// Decodes the index bytes directly into `out` (or validates and discards
    /// the decoded index when `out` is `None`).
    fn decode_into(&self, bytes: &[u8], out: Option<&mut SparsePageIndex>) -> Result<()> {
        let context =
            |e: ParquetError| ParquetError::general_fmt(format_args!("{}: {e}", self.describe()));
        match &self.kind {
            IndexTargetKind::Column(leaf) => {
                let index = decode_leaf_column_index(bytes, leaf).map_err(context)?;
                if let Some(out) = out {
                    out.insert_column_index(self.row_group, self.column, index);
                }
            }
            IndexTargetKind::Offset => {
                let index = decode_offset_index(bytes).map_err(context)?;
                if let Some(out) = out {
                    out.insert_offset_index(self.row_group, self.column, index);
                }
            }
        }
        Ok(())
    }
}

impl ParquetFile {
    /// Creates a pull-driven [`PageIndexLoader`] for the requested
    /// `(row_group, leaf, kind)` targets under `policy`.
    ///
    /// Fails with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput)
    /// if any target references a non-existent row group or leaf column.
    /// Duplicate targets are requested once, and targets without a recorded
    /// location in the footer are skipped.
    pub fn page_index_loader(
        &self,
        targets: &[(usize, usize, PageIndexKind)],
        policy: IndexErrorPolicy,
    ) -> Result<PageIndexLoader> {
        PageIndexLoader::new(self, targets, policy)
    }
}

/// Pull-driven state machine that loads and decodes selected
/// `(row_group, leaf, PageIndexKind)` page indexes into a
/// [`SparsePageIndex`].
///
/// Construct via [`ParquetFile::page_index_loader`]. Each completed response is
/// decoded immediately inside [`Self::complete`] and its raw [`Bytes`] are
/// dropped before returning, so peak raw-byte retention is a single response.
/// Once all requests settle, [`Self::poll_indexes`] returns `Ok(Some(index))`
/// (or `Err` under [`IndexErrorPolicy::Fail`] without exposing a partial index)
/// once; polling again after completion returns an error.
#[derive(Debug)]
pub struct PageIndexLoader {
    policy: IndexErrorPolicy,
    entries: Vec<IndexEntry>,
    decoded: SparsePageIndex,
    /// Lowest entry index that has recorded an error under
    /// [`IndexErrorPolicy::Fail`], so later entries can skip decoding while
    /// earlier entries still preserve arrival-order-independent error location.
    first_failure_idx: Option<usize>,
    /// Requests made and not drained yet.
    requests: Vec<IoRequest>,
    /// Entry index of each request awaiting an answer.
    awaiting: HashMap<RequestId, usize>,
    /// True once `poll_indexes` has delivered its terminal `Some` or `Err`.
    consumed: bool,
    /// Number of footer `scan_page_index_locations` calls performed at build time.
    #[cfg(test)]
    location_scans: usize,
}

impl PageIndexLoader {
    fn new(
        file: &ParquetFile,
        targets: &[(usize, usize, PageIndexKind)],
        policy: IndexErrorPolicy,
    ) -> Result<Self> {
        Self::new_with_cache(file, targets, policy, None, false)
    }

    /// Creates a loader for `targets`, reusing decoded chunk metadata from
    /// `cached` when present to avoid re-scanning raw footer bytes. When
    /// `fail_on_footer_error` is true, footer `ColumnChunk` Thrift parse errors
    /// propagate immediately while optional index range/overlap/payload errors
    /// remain governed by `policy`.
    pub(crate) fn new_with_cache(
        file: &ParquetFile,
        targets: &[(usize, usize, PageIndexKind)],
        policy: IndexErrorPolicy,
        cached: Option<&RowGroupChunkCache>,
        fail_on_footer_error: bool,
    ) -> Result<Self> {
        check_index_targets(file.footer_view(), targets)?;
        let mut sorted = targets.to_vec();
        par1_ir::sort::sort(&mut sorted);
        sorted.dedup();
        Self::for_targets(
            file,
            sorted.into_iter(),
            policy,
            cached,
            fail_on_footer_error,
        )
    }

    /// Creates a loader for every recorded column and offset index of `file`.
    pub(super) fn for_all(file: &ParquetFile, policy: IndexErrorPolicy) -> Self {
        let num_columns = file.parquet_schema().num_columns();
        let targets = (0..file.num_row_groups()).flat_map(move |rg| {
            (0..num_columns).flat_map(move |col| {
                [
                    (rg, col, PageIndexKind::Column),
                    (rg, col, PageIndexKind::Offset),
                ]
            })
        });
        Self::for_targets(file, targets, policy, None, false)
            .expect("for_targets only fails when fail_on_footer_error is true")
    }

    /// Creates a loader for distinct `(row_group, column, kind)` targets.
    fn for_targets(
        file: &ParquetFile,
        targets: impl Iterator<Item = (usize, usize, PageIndexKind)>,
        policy: IndexErrorPolicy,
        cached_chunks: Option<&RowGroupChunkCache>,
        fail_on_footer_error: bool,
    ) -> Result<Self> {
        let footer = file.footer_view();
        let file_size = file.file_size();
        let leaves = footer.schema().columns();
        let mut entries = Vec::new();
        let mut last_loc: Option<((usize, usize), ChunkIndexLocations)> = None;
        #[cfg(test)]
        let mut location_scans = 0usize;
        for (row_group, column, kind) in targets {
            let Some(leaf) = leaves.get(column) else {
                continue;
            };
            if row_group >= footer.num_row_groups() {
                continue;
            }
            let target_kind = match kind {
                PageIndexKind::Column => IndexTargetKind::Column(Arc::clone(leaf)),
                PageIndexKind::Offset => IndexTargetKind::Offset,
            };
            let loc = if let Some((key, cached)) = last_loc
                && key == (row_group, column)
            {
                Ok(cached)
            } else if let Some(chunk) = cached_chunks.and_then(|c| c.get_cached(row_group, column))
            {
                let loc = ChunkIndexLocations {
                    column_index_offset: chunk.column_index_offset(),
                    column_index_length: chunk.column_index_length(),
                    offset_index_offset: chunk.offset_index_offset(),
                    offset_index_length: chunk.offset_index_length(),
                };
                last_loc = Some(((row_group, column), loc));
                Ok(loc)
            } else {
                #[cfg(test)]
                {
                    location_scans += 1;
                }
                let res = footer.scan_page_index_locations(row_group, column);
                if let Ok(loc) = res {
                    last_loc = Some(((row_group, column), loc));
                }
                res
            };
            let loc = match loc {
                Ok(loc) => loc,
                Err(e) => {
                    if fail_on_footer_error {
                        return Err(e);
                    }
                    entries.push(IndexEntry {
                        row_group,
                        column,
                        kind: target_kind,
                        range: 0..0,
                        state: IndexState::Failed(e),
                    });
                    continue;
                }
            };
            let range = match kind {
                PageIndexKind::Column => loc.column_index_range(),
                PageIndexKind::Offset => loc.offset_index_range(),
            };
            let (range, problem) = match range {
                Ok(None) => continue,
                Ok(Some(range)) if range.is_empty() => (range, Some("is empty".to_string())),
                Ok(Some(range)) if range.end > file_size => (
                    range,
                    Some(format!("ends past the end of the {file_size}-byte file")),
                ),
                Ok(Some(range)) => (range, None),
                Err(e) => {
                    entries.push(IndexEntry {
                        row_group,
                        column,
                        kind: target_kind,
                        range: 0..0,
                        state: IndexState::Failed(e),
                    });
                    continue;
                }
            };
            let mut entry = IndexEntry {
                row_group,
                column,
                kind: target_kind,
                range,
                state: IndexState::Waiting,
            };
            if let Some(problem) = problem {
                entry.state = IndexState::Failed(ParquetError::general_fmt(format_args!(
                    "{} {problem}",
                    entry.describe()
                )));
            }
            entries.push(entry);
        }
        fail_overlapping(&mut entries);

        let first_failure_idx = entries
            .iter()
            .position(|e| matches!(e.state, IndexState::Failed(_)));

        let mut requests = Vec::new();
        let mut awaiting = HashMap::new();
        // Under `Fail`, if any target already failed location/overlap checks at
        // construction, avoid issuing needless storage reads for the remaining
        // targets; `poll_indexes` will surface the error immediately.
        if !(policy == IndexErrorPolicy::Fail && first_failure_idx.is_some()) {
            for (i, entry) in entries.iter().enumerate() {
                if matches!(entry.state, IndexState::Waiting) {
                    let kind = match entry.kind {
                        IndexTargetKind::Column(_) => RangeKind::ColumnIndex,
                        IndexTargetKind::Offset => RangeKind::OffsetIndex,
                    };
                    let request = new_request(
                        entry.range.clone(),
                        kind,
                        Some((entry.row_group, entry.column)),
                    );
                    awaiting.insert(request.id, i);
                    requests.push(request);
                }
            }
        }
        Ok(Self {
            policy,
            entries,
            decoded: SparsePageIndex::default(),
            first_failure_idx,
            requests,
            awaiting,
            consumed: false,
            #[cfg(test)]
            location_scans,
        })
    }

    /// Approximate heap bytes already decoded into this loader's accumulator.
    #[inline]
    pub(crate) fn decoded_memory_size(&self) -> usize {
        self.decoded.memory_size()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn location_scans(&self) -> usize {
        self.location_scans
    }

    /// Whether at least one target had a recorded page-index location in the
    /// footer (used by [`MetadataLoader`](super::MetadataLoader) to enforce
    /// [`PageIndexPolicy::Required`](crate::PageIndexPolicy::Required)).
    pub(super) fn has_recorded_entries(&self) -> bool {
        !self.entries.is_empty()
    }

    /// Whether any page-index requests are pending drain or awaiting completion.
    pub(crate) fn has_pending(&self) -> bool {
        !self.requests.is_empty() || !self.awaiting.is_empty()
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        out.append(&mut self.requests);
    }

    /// Answers request `id` with its bytes, immediately decoding the page index
    /// and dropping `data`.
    ///
    /// Fails if `data` is not as long as the request's range, or if `id` is
    /// not awaiting an answer. Content decoding errors are recorded per target
    /// and surfaced by [`Self::poll_indexes`] according to [`IndexErrorPolicy`].
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        let Some(&idx) = self.awaiting.get(&id) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "I/O request {id:?} does not await an answer from the page index loader"
            )));
        };
        check_answer_len(id, &self.entries[idx].range, &data)?;
        self.awaiting.remove(&id);

        if self.policy == IndexErrorPolicy::Fail
            && self.first_failure_idx.is_some_and(|first| idx > first)
        {
            self.entries[idx].state = IndexState::Decoded;
            return Ok(());
        }

        let target_out =
            if self.policy == IndexErrorPolicy::Fail && self.first_failure_idx.is_some() {
                None
            } else {
                Some(&mut self.decoded)
            };
        match self.entries[idx].decode_into(&data, target_out) {
            Ok(()) => {
                self.entries[idx].state = IndexState::Decoded;
            }
            Err(err) => {
                self.entries[idx].state = IndexState::Failed(err);
                if self.policy == IndexErrorPolicy::Fail {
                    self.first_failure_idx =
                        Some(self.first_failure_idx.map_or(idx, |f| f.min(idx)));
                    self.decoded = SparsePageIndex::default();
                }
            }
        }
        Ok(())
    }

    /// Reports that request `id` failed.
    ///
    /// Under [`IndexErrorPolicy::Fail`], [`Self::poll_indexes`] returns the I/O
    /// error once all targets settle; under [`IndexErrorPolicy::SkipInvalid`],
    /// the target is omitted. An `id` not awaiting an answer is ignored.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        if let Some(idx) = self.awaiting.remove(&id) {
            let err = ParquetError::io(io::Error::new(
                error.kind(),
                format!("{}: {error}", self.entries[idx].describe()),
            ));
            self.entries[idx].state = IndexState::Failed(err);
            if self.policy == IndexErrorPolicy::Fail {
                self.first_failure_idx = Some(self.first_failure_idx.map_or(idx, |f| f.min(idx)));
                self.decoded = SparsePageIndex::default();
            }
        }
    }

    /// Polls for the completed [`SparsePageIndex`].
    ///
    /// Returns `Ok(None)` while any target awaits an answer. Once all targets
    /// have settled, returns `Ok(Some(index))` (or `Err` under
    /// [`IndexErrorPolicy::Fail`] if any recorded target failed, never exposing
    /// a partial result) exactly once. Polling again after completion returns
    /// an error.
    pub fn poll_indexes(&mut self) -> Result<Option<SparsePageIndex>> {
        if self.consumed {
            return Err(ParquetError::general(
                "The page index loader already completed",
            ));
        }
        if !self.awaiting.is_empty() {
            return Ok(None);
        }
        self.consumed = true;
        if self.policy == IndexErrorPolicy::Fail {
            for entry in &mut self.entries {
                if let IndexState::Failed(err) =
                    std::mem::replace(&mut entry.state, IndexState::Decoded)
                {
                    self.decoded = SparsePageIndex::default();
                    return Err(err);
                }
            }
        }
        Ok(Some(std::mem::take(&mut self.decoded)))
    }
}

impl Requester for PageIndexLoader {
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        PageIndexLoader::drain_requests(self, out);
    }

    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        PageIndexLoader::complete(self, id, data)
    }

    fn decline(&mut self, id: RequestId) -> Result<()> {
        Err(ParquetError::invalid_input_fmt(format_args!(
            "I/O request {id:?} of the page index loader is required and cannot be declined"
        )))
    }

    fn fail(&mut self, id: RequestId, error: io::Error) {
        PageIndexLoader::fail(self, id, error);
    }

    fn buffered_bytes(&self) -> u64 {
        0
    }
}

/// Fails each waiting entry whose range overlaps that of another.
fn fail_overlapping(entries: &mut [IndexEntry]) {
    let mut order: Vec<usize> = (0..entries.len())
        .filter(|&i| matches!(entries[i].state, IndexState::Waiting))
        .collect();
    par1_ir::sort::sort_by(&mut order, |&a, &b| {
        (entries[a].range.start, entries[a].range.end)
            < (entries[b].range.start, entries[b].range.end)
    });
    let mut furthest: Option<usize> = None;
    let mut overlapping = Vec::new();
    for &i in &order {
        if let Some(f) = furthest {
            if entries[i].range.start < entries[f].range.end {
                overlapping.push((i, f));
            }
            if entries[i].range.end <= entries[f].range.end {
                continue;
            }
        }
        furthest = Some(i);
    }
    for (i, other) in overlapping {
        let message = format!(
            "{} overlaps another page index at {:?}",
            entries[i].describe(),
            entries[other].range
        );
        let other_message = format!(
            "{} overlaps another page index at {:?}",
            entries[other].describe(),
            entries[i].range
        );
        entries[i].state = IndexState::Failed(ParquetError::general(message));
        entries[other].state = IndexState::Failed(ParquetError::general(other_message));
    }
}
