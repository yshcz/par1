//! Pull-driven [`PageIndexLoader`] for loading column and offset page indexes
//! into a [`SparsePageIndex`].

use std::collections::HashMap;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    FooterView, column_index_range, decode_leaf_column_index, decode_offset_index,
    offset_index_range,
};
use par1_format::schema::ColumnDescriptor;

use crate::file::{PageIndexKind, ParquetFile, SparsePageIndex};
use crate::io::{IoIntent, IoRequest, RangeKind, RequestId};

/// Creates a required metadata [`IoRequest`].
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

/// Checks that an answer `data` matches the exact byte length of `range`.
pub(super) fn check_answer_len(id: RequestId, range: &Range<u64>, data: &Bytes) -> Result<()> {
    let want = range.end.saturating_sub(range.start);
    let got = data.len() as u64;
    if got != want {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "I/O request {id:?} asked for {want} bytes ({range:?}), got {got}"
        )));
    }
    Ok(())
}

/// Checks that each `(row group, leaf column)` target exists in `footer`.
pub(super) fn check_targets(footer: FooterView<'_>, targets: &[(usize, usize)]) -> Result<()> {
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

/// Which index of a column chunk.
#[derive(Debug, Clone)]
enum IndexKind {
    /// A column index, of this leaf.
    Column(Arc<ColumnDescriptor>),
    Offset,
}

/// Where one index of a [`PageIndexLoader`] is.
#[derive(Debug)]
enum IndexState {
    /// Requested.
    Waiting,
    Read(Bytes),
    Failed(ParquetError),
}

/// One index a [`PageIndexLoader`] loads.
#[derive(Debug)]
struct IndexEntry {
    row_group: usize,
    column: usize,
    kind: IndexKind,
    range: Range<u64>,
    state: IndexState,
}

impl IndexEntry {
    fn describe(&self) -> String {
        let what = match self.kind {
            IndexKind::Column(_) => "column index",
            IndexKind::Offset => "offset index",
        };
        format!(
            "The {what} of row group {}, column {} at {:?}",
            self.row_group, self.column, self.range
        )
    }

    /// Decodes the index into `out`.
    fn decode_into(&self, bytes: &[u8], out: &mut SparsePageIndex) -> Result<()> {
        let context =
            |e: ParquetError| ParquetError::general_fmt(format_args!("{}: {e}", self.describe()));
        match &self.kind {
            IndexKind::Column(leaf) => {
                let index = decode_leaf_column_index(bytes, leaf).map_err(context)?;
                out.insert_column_index(self.row_group, self.column, index);
            }
            IndexKind::Offset => {
                let index = decode_offset_index(bytes).map_err(context)?;
                out.insert_offset_index(self.row_group, self.column, index);
            }
        }
        Ok(())
    }
}

/// Reads the page index of selected `(row group, leaf column)` pairs using the
/// request protocol of [`ParquetScan`](crate::ParquetScan), producing a
/// [`SparsePageIndex`] to attach via [`ParquetFile::with_page_index`].
///
/// # Lifecycle
///
/// All index byte ranges are known from the footer at construction time, so
/// `PageIndexLoader` issues a single round of requests and has no polling
/// method:
///
/// 1. Construct with [`Self::new`].
/// 2. Call [`Self::drain_requests`] once to take every pending [`IoRequest`]
///    (coalescing them is up to the caller or an
///    [`IoScheduler`](crate::IoScheduler)).
/// 3. Track completion on the caller side, passing each answer to
///    [`Self::complete`] or [`Self::fail`].
/// 4. Once every drained request has been answered, consume the loader with
///    [`Self::finish`] (strict) or [`Self::finish_lenient`] (drops failed or
///    invalid indexes) and pass the result to
///    [`ParquetFile::with_page_index`].
///
/// A target whose column chunk records no index of a requested kind emits no
/// request. An index whose recorded range is negative, empty, ends past
/// [`ParquetFile::file_size`], or overlaps another requested index is marked
/// invalid and not requested (keeping decoded bytes bounded by the file size).
/// Invalid indexes fail [`Self::finish`] and are omitted by
/// [`Self::finish_lenient`].
#[derive(Debug)]
pub struct PageIndexLoader {
    entries: Vec<IndexEntry>,
    /// The requests made and not drained yet.
    requests: Vec<IoRequest>,
    /// The entry of each request awaiting an answer.
    awaiting: HashMap<RequestId, usize>,
}

impl PageIndexLoader {
    /// A loader of the column indexes and/or offset indexes of `targets`,
    /// pairs of `(row group, leaf column)` of `file`, whose ranges are checked
    /// against its [`ParquetFile::file_size`]. Fails if a target does not
    /// exist. A target named twice is loaded once.
    pub fn new<F: AsRef<ParquetFile> + ?Sized>(
        file: &F,
        targets: &[(usize, usize)],
        load_column_index: bool,
        load_offset_index: bool,
    ) -> Result<Self> {
        let file = file.as_ref();
        check_targets(file.footer_view(), targets)?;
        let mut targets = targets.to_vec();
        par1_ir::sort::sort(&mut targets);
        targets.dedup();
        Ok(Self::for_targets(
            file,
            targets
                .into_iter()
                .map(|(rg, col)| (rg, col, load_column_index, load_offset_index)),
        ))
    }

    /// A loader for selected `(row_group, leaf, PageIndexKind)` targets,
    /// skipping entries that have no recorded range.
    pub(crate) fn for_kind_targets(
        file: &ParquetFile,
        targets: &[(usize, usize, PageIndexKind)],
    ) -> Self {
        let mut grouped: Vec<(usize, usize, bool, bool)> = Vec::new();
        for &(row_group, column, kind) in targets {
            let (ci, oi) = match kind {
                PageIndexKind::Column => (true, false),
                PageIndexKind::Offset => (false, true),
            };
            if let Some(last) = grouped
                .iter_mut()
                .find(|(rg, col, _, _)| *rg == row_group && *col == column)
            {
                last.2 |= ci;
                last.3 |= oi;
            } else {
                grouped.push((row_group, column, ci, oi));
            }
        }
        Self::for_targets(file, grouped.into_iter())
    }

    /// Whether any page index requests are pending or waiting.
    pub(crate) fn has_pending(&self) -> bool {
        !self.requests.is_empty() || !self.awaiting.is_empty()
    }

    /// Whether any index entry was recorded on the target chunks.
    pub(super) fn has_entries(&self) -> bool {
        !self.entries.is_empty()
    }

    /// A loader of every index of `file`.
    pub(super) fn for_all(file: &ParquetFile) -> Self {
        let num_columns = file.parquet_schema().num_columns();
        let targets = (0..file.num_row_groups())
            .flat_map(|rg| (0..num_columns).map(move |col| (rg, col, true, true)));
        Self::for_targets(file, targets)
    }

    /// A loader of the indexes requested by `targets`, given as distinct
    /// `(row_group, column, load_column_index, load_offset_index)` tuples.
    fn for_targets(
        file: &ParquetFile,
        targets: impl Iterator<Item = (usize, usize, bool, bool)>,
    ) -> Self {
        let footer = file.footer_view();
        let file_size = file.file_size();
        let leaves = footer.schema().columns();
        let mut entries = Vec::new();
        for (row_group, column, load_column_index, load_offset_index) in targets {
            let chunk = (row_group < footer.num_row_groups())
                .then(|| footer.row_group(row_group))
                .filter(|rg| column < rg.num_columns())
                .and_then(|rg| rg.try_column(column).ok());
            let (Some(chunk), Some(leaf)) = (chunk, leaves.get(column)) else {
                continue;
            };
            let mut push = |kind, range: Result<Option<Range<u64>>>| {
                let (range, problem) = match range {
                    Ok(None) => return,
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
                            kind,
                            range: 0..0,
                            state: IndexState::Failed(e),
                        });
                        return;
                    }
                };
                let mut entry = IndexEntry {
                    row_group,
                    column,
                    kind,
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
            };
            if load_column_index {
                push(
                    IndexKind::Column(Arc::clone(leaf)),
                    column_index_range(chunk.as_borrowed()),
                );
            }
            if load_offset_index {
                push(IndexKind::Offset, offset_index_range(chunk.as_borrowed()));
            }
        }
        fail_overlapping(&mut entries);

        let mut requests = Vec::new();
        let mut awaiting = HashMap::new();
        for (i, entry) in entries.iter().enumerate() {
            if matches!(entry.state, IndexState::Waiting) {
                let kind = match entry.kind {
                    IndexKind::Column(_) => RangeKind::ColumnIndex,
                    IndexKind::Offset => RangeKind::OffsetIndex,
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
        Self {
            entries,
            requests,
            awaiting,
        }
    }

    /// Appends to `out` the requests made since the last call.
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        out.append(&mut self.requests);
    }

    /// Answers request `id` with its bytes. Fails if `data` is not as long
    /// as the request's range, or `id` is not a request awaiting an answer.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        let entry = self
            .awaiting
            .get(&id)
            .and_then(|&i| self.entries.get_mut(i))
            .ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!(
                    "I/O request {id:?} does not await an answer from the page index loader"
                ))
            })?;
        check_answer_len(id, &entry.range, &data)?;
        entry.state = IndexState::Read(data);
        self.awaiting.remove(&id);
        Ok(())
    }

    /// Reports that request `id` failed: [`Self::finish`] then fails with
    /// the error, and [`Self::finish_lenient`] leaves out the indexes the
    /// request held. An `id` not awaiting an answer is ignored.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        if let Some(entry) = self
            .awaiting
            .remove(&id)
            .and_then(|i| self.entries.get_mut(i))
        {
            entry.state = IndexState::Failed(ParquetError::io(error));
        }
    }

    /// Whether a request awaits an answer.
    pub(super) fn is_waiting(&self) -> bool {
        !self.awaiting.is_empty()
    }

    /// Buffered raw page-index bytes held by this loader while waiting for
    /// remaining requests.
    pub(crate) fn decoded_memory_size(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| match &entry.state {
                IndexState::Read(bytes) => bytes.len(),
                IndexState::Waiting | IndexState::Failed(_) => 0,
            })
            .sum()
    }

    /// The page indexes, once every request is answered. Fails if one is
    /// still waiting, or an index is invalid or its read failed.
    pub fn finish(self) -> Result<SparsePageIndex> {
        if self.is_waiting() {
            return Err(ParquetError::general_fmt(format_args!(
                "{} page index requests await an answer",
                self.awaiting.len()
            )));
        }
        let mut out = SparsePageIndex::default();
        for mut entry in self.entries {
            match std::mem::replace(&mut entry.state, IndexState::Waiting) {
                IndexState::Read(bytes) => entry.decode_into(&bytes, &mut out)?,
                IndexState::Failed(err) => {
                    if let par1_format::errors::ParquetErrorKind::Io(e) = err.kind() {
                        return Err(ParquetError::io(io::Error::new(
                            e.kind(),
                            format!("{}: {e}", entry.describe()),
                        )));
                    }
                    return Err(err);
                }
                IndexState::Waiting => {
                    return Err(ParquetError::general_fmt(format_args!(
                        "{} was not read",
                        entry.describe()
                    )));
                }
            }
        }
        Ok(out)
    }

    /// The page indexes that are answered and valid; the others are left out.
    pub fn finish_lenient(self) -> SparsePageIndex {
        let mut out = SparsePageIndex::default();
        for entry in &self.entries {
            if let IndexState::Read(bytes) = &entry.state {
                // An invalid index is left out.
                let _ = entry.decode_into(bytes, &mut out);
            }
        }
        out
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
    // The entry with the furthest end so far.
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
