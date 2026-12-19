//! Pull-driven [`MetadataLoader`] for opening a Parquet file into a
//! [`ParquetFile`] or a [`ParquetFooter`].

use std::fmt;
use std::io;
use std::ops::Range;
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{
    FOOTER_TAIL_LEN, FooterLocation, decode_footer_body, decode_lazy_footer_body, locate_footer,
};

use super::page_index::{PageIndexLoader, check_answer_len, new_request};
use crate::file::validate::check_file_size;
use crate::file::{ParquetFile, ParquetFooter, SparsePageIndex};
use crate::io::{IoHints, IoRequest, RangeKind, RequestId, Requester};
use crate::settings::{FooterMode, FooterOptions, IndexErrorPolicy, OpenOptions, PageIndexPolicy};

/// Borrowed or owned Thrift `FileMetaData` body bytes passed into
/// [`MetadataLoader::parse`].
enum FooterBytes<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl FooterBytes<'_> {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Owned(bytes) => bytes.as_slice(),
        }
    }

    fn into_boxed_slice(self) -> Box<[u8]> {
        match self {
            Self::Borrowed(bytes) => bytes.to_vec().into_boxed_slice(),
            Self::Owned(bytes) => bytes.into_boxed_slice(),
        }
    }
}

/// Target-specific opening options inside [`MetadataLoader`].
#[derive(Debug)]
enum TargetOptions {
    File(OpenOptions),
    Footer(FooterOptions),
}

impl TargetOptions {
    #[inline]
    fn footer(&self) -> &FooterOptions {
        match self {
            Self::File(options) => options.footer(),
            Self::Footer(options) => options,
        }
    }
}

/// Where a [`MetadataLoader`] is.
#[derive(Debug)]
enum Step<T> {
    /// The tail (from `from_suffix` / `for_footer_from_suffix`) is to be looked at.
    Tail,
    /// Waits for the tail.
    WaitTail { id: RequestId, range: Range<u64> },
    /// Waits for the start of the footer, which the tail does not hold.
    WaitFooter {
        id: RequestId,
        range: Range<u64>,
        location: FooterLocation,
    },
    /// The start of the footer is read; the tail holds the rest.
    FooterRead {
        location: FooterLocation,
        head: Bytes,
    },
    /// The footer is parsed; waits for the page index (only when `T = ParquetFile`).
    PageIndex {
        file: T,
        loader: Box<PageIndexLoader>,
    },
    /// The opened metadata value is ready to return once.
    Done(T),
    /// The opened metadata value was already returned; further polls fail.
    Consumed,
    /// The open failed: the error, until a poll returns it.
    Failed(Option<ParquetError>),
}

type FinishFn<T> = fn(ParquetFooter, &TargetOptions) -> Result<Step<T>>;
type AttachIndexFn<T> = fn(T, SparsePageIndex) -> T;

fn finish_file(footer: ParquetFooter, options: &TargetOptions) -> Result<Step<ParquetFile>> {
    let TargetOptions::File(options) = options else {
        unreachable!("MetadataLoader<ParquetFile> always carries OpenOptions");
    };
    let file = ParquetFile::from_footer(footer, options.schema().clone())?;
    let policy = match options.page_index() {
        PageIndexPolicy::Skip => return Ok(Step::Done(file)),
        PageIndexPolicy::Optional => IndexErrorPolicy::SkipInvalid,
        PageIndexPolicy::Required => IndexErrorPolicy::Fail,
    };
    let loader = PageIndexLoader::for_all(&file, policy);
    if !loader.has_recorded_entries() {
        if options.page_index() == PageIndexPolicy::Required {
            return Err(ParquetError::general(
                "The page index is required, and no column chunk of the file has one".to_string(),
            ));
        }
        return Ok(Step::Done(file));
    }
    Ok(Step::PageIndex {
        file,
        loader: Box::new(loader),
    })
}

fn attach_file_page_index(file: ParquetFile, index: SparsePageIndex) -> ParquetFile {
    if index.is_empty() {
        file
    } else {
        file.with_page_index(Arc::new(index))
    }
}

fn finish_footer(footer: ParquetFooter, _options: &TargetOptions) -> Result<Step<ParquetFooter>> {
    Ok(Step::Done(footer))
}

fn attach_footer_page_index(footer: ParquetFooter, _index: SparsePageIndex) -> ParquetFooter {
    footer
}

/// Pull-driven state machine that opens a Parquet file into a [`ParquetFile`]
/// (default) or a [`ParquetFooter`] using the crate's [`IoRequest`] protocol.
///
/// It requests the tail of the file first, and the start of the footer once
/// the tail gives its length if the tail did not hold all of it. When opening
/// a [`ParquetFile`], it also maps the native schema and preloads page indexes
/// through [`PageIndexLoader`] if [`OpenOptions::page_index`] requests them
/// (serving any index ranges already inside the tail without extra I/O). When
/// opening a [`ParquetFooter`] via [`Self::for_footer`] or
/// [`Self::for_footer_from_suffix`], neither schema mapping nor page-index
/// loading runs. Every length in the file is checked against `file_size`
/// before requesting any range.
///
/// [`ParquetFile::open`], [`ParquetFile::open_async`], [`ParquetFooter::open`],
/// and [`ParquetFooter::open_async`] drive one over a
/// [`ReadAt`](crate::ReadAt) or [`AsyncReadAt`](crate::AsyncReadAt) source.
pub struct MetadataLoader<T = ParquetFile> {
    file_size: u64,
    options: TargetOptions,
    /// The tail read so far, and its file offset.
    tail: Option<(u64, Bytes)>,
    step: Step<T>,
    /// The requests made and not drained yet.
    requests: Vec<IoRequest>,
    finish: FinishFn<T>,
    attach_index: AttachIndexFn<T>,
}

impl<T: fmt::Debug> fmt::Debug for MetadataLoader<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetadataLoader")
            .field("file_size", &self.file_size)
            .field("options", &self.options)
            .field("tail", &self.tail)
            .field("step", &self.step)
            .field("requests", &self.requests)
            .finish()
    }
}

impl MetadataLoader<ParquetFile> {
    /// Creates a metadata loader for a file of `file_size` bytes;
    /// [`OpenOptions::file_size`] is ignored. The first tail read is
    /// [`OpenOptions::footer_size_hint`] bytes, or else
    /// [`OpenOptions::io_hints`] (defaulting to [`IoHints::LOCAL`])'s
    /// [`IoHints::footer_prefetch`], clamped to at least 8 bytes and at most
    /// `file_size`.
    ///
    /// A file shorter than the minimum Parquet file length fails the first
    /// [`Self::poll_metadata`] call without emitting a request.
    pub fn new(file_size: u64, options: OpenOptions) -> Self {
        Self::new_inner(
            file_size,
            TargetOptions::File(options),
            finish_file,
            attach_file_page_index,
        )
    }

    /// Creates a metadata loader starting from a suffix of the file already in
    /// memory (for example from [`AsyncReadAt::read_suffix`](crate::AsyncReadAt::read_suffix)):
    /// the last `tail.len()` bytes of a file of `file_size` bytes. Fails if
    /// `tail` is longer than `file_size` or `file_size` is shorter than a
    /// Parquet file can be. A tail shorter than 8 bytes is requested again.
    pub fn from_suffix(file_size: u64, tail: Bytes, options: OpenOptions) -> Result<Self> {
        Self::from_suffix_inner(
            file_size,
            tail,
            TargetOptions::File(options),
            finish_file,
            attach_file_page_index,
        )
    }
}

impl MetadataLoader<ParquetFooter> {
    /// Creates a footer-only metadata loader for a file of `file_size` bytes;
    /// [`FooterOptions::file_size`] is ignored. The first tail read is
    /// [`FooterOptions::footer_size_hint`] bytes, or else
    /// [`FooterOptions::io_hints`] (defaulting to [`IoHints::LOCAL`])'s
    /// [`IoHints::footer_prefetch`], clamped to at least 8 bytes and at most
    /// `file_size`.
    ///
    /// Parses only the Parquet footer without mapping a native schema or
    /// loading page indexes. A file shorter than the minimum Parquet file
    /// length fails the first [`Self::poll_metadata`] call without emitting a
    /// request.
    pub fn for_footer(file_size: u64, options: FooterOptions) -> Self {
        Self::new_inner(
            file_size,
            TargetOptions::Footer(options),
            finish_footer,
            attach_footer_page_index,
        )
    }

    /// Creates a footer-only metadata loader starting from a suffix of the
    /// file already in memory (for example from
    /// [`AsyncReadAt::read_suffix`](crate::AsyncReadAt::read_suffix)): the last
    /// `tail.len()` bytes of a file of `file_size` bytes. Fails if `tail` is
    /// longer than `file_size` or `file_size` is shorter than a Parquet file
    /// can be. A tail shorter than 8 bytes is requested again.
    pub fn for_footer_from_suffix(
        file_size: u64,
        tail: Bytes,
        options: FooterOptions,
    ) -> Result<Self> {
        Self::from_suffix_inner(
            file_size,
            tail,
            TargetOptions::Footer(options),
            finish_footer,
            attach_footer_page_index,
        )
    }
}

impl ParquetFile {
    /// Creates a pull-driven [`MetadataLoader`] that opens a [`ParquetFile`]
    /// from a file of `file_size` bytes.
    ///
    /// Equivalent to [`MetadataLoader::new`].
    #[inline]
    pub fn metadata_loader(file_size: u64, options: OpenOptions) -> MetadataLoader<Self> {
        MetadataLoader::new(file_size, options)
    }

    /// Creates a pull-driven [`MetadataLoader`] that opens a [`ParquetFile`]
    /// starting from an in-memory file suffix `tail`.
    ///
    /// Equivalent to [`MetadataLoader::from_suffix`].
    #[inline]
    pub fn metadata_loader_from_suffix(
        file_size: u64,
        tail: Bytes,
        options: OpenOptions,
    ) -> Result<MetadataLoader<Self>> {
        MetadataLoader::from_suffix(file_size, tail, options)
    }
}

impl ParquetFooter {
    /// Creates a pull-driven [`MetadataLoader`] that opens a [`ParquetFooter`]
    /// from a file of `file_size` bytes without mapping a native schema or
    /// loading page indexes.
    ///
    /// Equivalent to [`MetadataLoader::for_footer`].
    #[inline]
    pub fn metadata_loader(file_size: u64, options: FooterOptions) -> MetadataLoader<Self> {
        MetadataLoader::for_footer(file_size, options)
    }

    /// Creates a pull-driven [`MetadataLoader`] that opens a [`ParquetFooter`]
    /// starting from an in-memory file suffix `tail`.
    ///
    /// Equivalent to [`MetadataLoader::for_footer_from_suffix`].
    #[inline]
    pub fn metadata_loader_from_suffix(
        file_size: u64,
        tail: Bytes,
        options: FooterOptions,
    ) -> Result<MetadataLoader<Self>> {
        MetadataLoader::for_footer_from_suffix(file_size, tail, options)
    }
}

impl<T> MetadataLoader<T> {
    fn new_inner(
        file_size: u64,
        options: TargetOptions,
        finish: FinishFn<T>,
        attach_index: AttachIndexFn<T>,
    ) -> Self {
        let mut reader = Self {
            file_size,
            options,
            tail: None,
            step: Step::Tail,
            requests: Vec::new(),
            finish,
            attach_index,
        };
        reader.step = match check_file_size(file_size) {
            Ok(()) => reader.request_tail(),
            Err(e) => Step::Failed(Some(e)),
        };
        reader
    }

    fn from_suffix_inner(
        file_size: u64,
        tail: Bytes,
        options: TargetOptions,
        finish: FinishFn<T>,
        attach_index: AttachIndexFn<T>,
    ) -> Result<Self> {
        let Some(offset) = file_size.checked_sub(tail.len() as u64) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "A {}-byte tail of a {file_size}-byte file",
                tail.len()
            )));
        };
        check_file_size(file_size)?;
        Ok(Self {
            file_size,
            options,
            tail: Some((offset, tail)),
            step: Step::Tail,
            requests: Vec::new(),
            finish,
            attach_index,
        })
    }

    /// Appends to `out` the requests made since the last call. They are all
    /// [`Required`](crate::IoIntent::Required).
    pub fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        out.append(&mut self.requests);
    }

    /// Answers request `id` with its bytes. Fails if `data` is not as long
    /// as the request's range, or `id` is not a request awaiting an answer.
    pub fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        match &mut self.step {
            Step::WaitTail { id: want, range } if *want == id => {
                check_answer_len(id, range, &data)?;
                self.tail = Some((range.start, data));
                self.step = Step::Tail;
                Ok(())
            }
            Step::WaitFooter {
                id: want,
                range,
                location,
            } if *want == id => {
                check_answer_len(id, range, &data)?;
                self.step = Step::FooterRead {
                    location: *location,
                    head: data,
                };
                Ok(())
            }
            Step::PageIndex { loader, .. } => loader.complete(id, data),
            _ => Err(ParquetError::invalid_input_fmt(format_args!(
                "I/O request {id:?} does not await an answer from the metadata loader"
            ))),
        }
    }

    /// Reports that request `id` failed. A failed footer request fails the
    /// open: the next poll returns the error as
    /// [`ParquetErrorKind::Io`](par1_format::errors::ParquetErrorKind::Io). A failed page index
    /// request does so under [`PageIndexPolicy::Required`]; under
    /// [`PageIndexPolicy::Optional`] the page index is left out. An `id`
    /// not awaiting an answer is ignored.
    pub fn fail(&mut self, id: RequestId, error: io::Error) {
        match &mut self.step {
            Step::WaitTail { id: want, .. } | Step::WaitFooter { id: want, .. } if *want == id => {
                self.step = Step::Failed(Some(ParquetError::io(error)));
            }
            Step::PageIndex { loader, .. } => loader.fail(id, error),
            _ => {}
        }
    }

    /// Polls for the opened metadata value (`T`), returning `Ok(None)` while
    /// waiting for [`Self::drain_requests`] answers or `Ok(Some(value))` once
    /// the footer (and any requested page index) is ready.
    ///
    /// One-shot: calling this again after it has returned `Ok(Some(_))` or an
    /// error returns an error.
    pub fn poll_metadata(&mut self) -> Result<Option<T>> {
        if let Err(e) = self.advance() {
            self.requests.clear();
            self.step = Step::Failed(Some(e));
        }
        match std::mem::replace(&mut self.step, Step::Consumed) {
            Step::Done(value) => Ok(Some(value)),
            Step::Consumed => Err(ParquetError::general(
                "The metadata loader already completed",
            )),
            Step::Failed(mut error) => {
                let err = error
                    .take()
                    .unwrap_or_else(|| ParquetError::general("The metadata loader failed already"));
                self.step = Step::Failed(None);
                Err(err)
            }
            step => {
                self.step = step;
                Ok(None)
            }
        }
    }

    /// Requests the tail.
    fn request_tail(&mut self) -> Step<T> {
        let footer = self.options.footer();
        let hint = footer.footer_size_hint().unwrap_or_else(|| {
            footer
                .io_hints()
                .unwrap_or(IoHints::LOCAL)
                .footer_prefetch()
        });
        let len = hint.max(FOOTER_TAIL_LEN as u64).min(self.file_size);
        let range = self.file_size - len..self.file_size;
        let request = new_request(range.clone(), RangeKind::FooterTail, None);
        let id = request.id;
        self.requests.push(request);
        Step::WaitTail { id, range }
    }

    /// Does the CPU work that the answers so far allow.
    fn advance(&mut self) -> Result<()> {
        loop {
            let step = std::mem::replace(&mut self.step, Step::Failed(None));
            self.step = match step {
                Step::Tail => self.read_tail()?,
                Step::FooterRead { location, head } => self.read_footer(location, &head)?,
                Step::PageIndex { file, mut loader } => {
                    self.forward_page_index_requests(&mut loader)?;
                    match loader.poll_indexes()? {
                        Some(index) => Step::Done((self.attach_index)(file, index)),
                        None => {
                            self.step = Step::PageIndex { file, loader };
                            return Ok(());
                        }
                    }
                }
                step => {
                    self.step = step;
                    return Ok(());
                }
            };
        }
    }

    /// Finds the footer in the tail: parses it if the tail holds it, or
    /// requests the rest of it.
    fn read_tail(&mut self) -> Result<Step<T>> {
        let Some((offset, tail)) = &self.tail else {
            return Ok(self.request_tail());
        };
        if tail.len() < FOOTER_TAIL_LEN {
            self.tail = None;
            return Ok(self.request_tail());
        }
        let location = locate_footer(tail, self.file_size)?;
        if let Some(footer) = location.metadata_in(tail) {
            return self.parse(FooterBytes::Borrowed(footer));
        }
        let range = location.metadata_offset()..*offset;
        let request = new_request(range.clone(), RangeKind::Footer, None);
        let id = request.id;
        self.requests.push(request);
        Ok(Step::WaitFooter {
            id,
            range,
            location,
        })
    }

    /// Parses the footer from `head`, its start, and the tail.
    fn read_footer(&self, location: FooterLocation, head: &[u8]) -> Result<Step<T>> {
        let Some((offset, tail)) = &self.tail else {
            return Err(ParquetError::general("The metadata loader lost its tail"));
        };
        let in_tail = location
            .metadata_range()
            .end
            .checked_sub(*offset)
            .and_then(|end| usize::try_from(end).ok())
            .and_then(|end| tail.get(..end));
        let Some(in_tail) = in_tail else {
            return Err(ParquetError::general_fmt(format_args!(
                "The tail at {offset} does not hold the end of the footer at {:?}",
                location.metadata_range()
            )));
        };
        if in_tail.is_empty() {
            return self.parse(FooterBytes::Borrowed(head));
        }
        let mut footer = Vec::with_capacity(location.metadata_len());
        footer.extend_from_slice(head);
        footer.extend_from_slice(in_tail);
        self.parse(FooterBytes::Owned(footer))
    }

    /// Parses `footer` into a [`ParquetFooter`] and finishes building `T`.
    fn parse(&self, footer: FooterBytes<'_>) -> Result<Step<T>> {
        let footer_options = self.options.footer();
        let parsed = match footer_options.footer_mode() {
            FooterMode::Eager => {
                let decoded = decode_footer_body(footer.as_slice(), footer_options.metadata())?;
                ParquetFooter::from_decoded(Arc::new(decoded), self.file_size)
            }
            FooterMode::Lazy => {
                let lazy =
                    decode_lazy_footer_body(footer.into_boxed_slice(), *footer_options.metadata())?;
                ParquetFooter::from_thrift(Arc::new(lazy), self.file_size)
            }
        };
        (self.finish)(parsed, &self.options)
    }

    /// Answers page-index requests already covered by the tail and forwards
    /// the remainder.
    fn forward_page_index_requests(&mut self, loader: &mut PageIndexLoader) -> Result<()> {
        let mut requests = Vec::new();
        loader.drain_requests(&mut requests);
        for request in requests {
            if let Some(bytes) = self.tail_slice(&request.range) {
                loader.complete(request.id, bytes)?;
            } else {
                self.requests.push(request);
            }
        }
        Ok(())
    }

    /// The bytes of `range` if the tail holds them.
    fn tail_slice(&self, range: &Range<u64>) -> Option<Bytes> {
        let (offset, tail) = self.tail.as_ref()?;
        let start = usize::try_from(range.start.checked_sub(*offset)?).ok()?;
        let end = usize::try_from(range.end.checked_sub(*offset)?).ok()?;
        (start <= end && end <= tail.len()).then(|| tail.slice(start..end))
    }
}

impl<T> Requester for MetadataLoader<T> {
    fn drain_requests(&mut self, out: &mut Vec<IoRequest>) {
        MetadataLoader::<T>::drain_requests(self, out);
    }

    fn complete(&mut self, id: RequestId, data: Bytes) -> Result<()> {
        MetadataLoader::<T>::complete(self, id, data)
    }

    fn decline(&mut self, id: RequestId) -> Result<()> {
        Err(ParquetError::general_fmt(format_args!(
            "I/O request {id:?} of the metadata loader is required and cannot be declined"
        )))
    }

    fn fail(&mut self, id: RequestId, error: io::Error) {
        MetadataLoader::<T>::fail(self, id, error);
    }

    fn buffered_bytes(&self) -> u64 {
        0
    }
}
