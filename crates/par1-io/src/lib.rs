//! Runtime-agnostic storage I/O traits shared across `par1`'s reader, writer,
//! and storage adapter crates.
//!
//! - [`ReadAt`] and [`AsyncReadAt`] provide positioned range reads over `&self`
//!   described by [`IoHints`], returning [`IoFuture`] for asynchronous calls.
//! - [`AsyncWriteSink`] provides sequential owned-buffer writes returning
//!   [`WriteFuture`].
//!
//! This crate depends only on `std` and [`bytes`], keeping storage adapters
//! decoupled from the Parquet reader and writer engines.

#![forbid(unsafe_code)]

use std::fs::File;
use std::future::{Future, ready};
use std::io;
use std::ops::Range;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;

/// The future of an [`AsyncReadAt`] request: boxed, `Send` and `'static`, so
/// that the trait stays dyn-compatible and a caller can spawn the future on
/// a runtime of its own.
pub type IoFuture<T> = Pin<Box<dyn Future<Output = io::Result<T>> + Send + 'static>>;

/// The future of an [`AsyncWriteSink`] operation: boxed, `Send`, and borrowing
/// the sink for `'a` so `&mut self` sinks remain dyn-compatible without runtime
/// coupling.
pub type WriteFuture<'a, T = ()> = Pin<Box<dyn Future<Output = io::Result<T>> + Send + 'a>>;

/// Storage latency and batching characteristics advertised by a source to
/// `par1`'s read scheduler.
///
/// The scheduler uses these hints to coalesce nearby byte ranges, bound
/// overread, split oversized fetches, cap in-flight concurrency, size the
/// initial footer tail read, and bypass scheduling for in-memory buffers.
/// Start from [`Self::LOCAL`], [`Self::REMOTE`], or [`Self::IN_MEMORY`] and
/// override individual fields when a storage backend has different costs:
///
/// ```
/// # use par1_io::IoHints;
/// let hints = IoHints::REMOTE.with_coalesce_gap(0); // the client coalesces already
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoHints {
    coalesce_gap: u64,
    max_coalesce_overread_percent: Option<u8>,
    max_fetch: u64,
    concurrency: usize,
    footer_prefetch: u64,
    in_memory: bool,
}

impl IoHints {
    /// A local file: coalesce within 16 KiB, no request limit, 8 in flight,
    /// a 64 KiB footer guess.
    pub const LOCAL: Self = Self {
        coalesce_gap: 16 * 1024,
        max_coalesce_overread_percent: None,
        max_fetch: 0,
        concurrency: 8,
        footer_prefetch: 64 * 1024,
        in_memory: false,
    };

    /// An object store: coalesce within 1 MiB and with up to 25% overread,
    /// requests up to 8 MiB, 16 in flight, a 512 KiB footer guess.
    pub const REMOTE: Self = Self {
        coalesce_gap: 1024 * 1024,
        max_coalesce_overread_percent: Some(25),
        max_fetch: 8 * 1024 * 1024,
        concurrency: 16,
        footer_prefetch: 512 * 1024,
        in_memory: false,
    };

    /// Bytes in memory: no coalescing, no splitting, no budget, a 64 KiB
    /// footer guess.
    pub const IN_MEMORY: Self = Self {
        coalesce_gap: 0,
        max_coalesce_overread_percent: None,
        max_fetch: 0,
        concurrency: 1,
        footer_prefetch: 64 * 1024,
        in_memory: true,
    };

    /// Sets the largest gap eligible for coalescing, subject to the other
    /// limits. A value of 0 still allows touching or overlapping ranges to
    /// merge.
    pub const fn with_coalesce_gap(self, coalesce_gap: u64) -> Self {
        Self {
            coalesce_gap,
            ..self
        }
    }

    /// Sets the maximum gap bytes as an integer percentage of the unique
    /// explicitly requested bytes in a coalesced group. `Some(25)` allows one
    /// gap byte per four requested bytes; `Some(0)` disallows positive gaps.
    /// `None` applies only the absolute gap, size, and budget limits.
    ///
    /// The scheduler counts gaps added at the ends of the group and does not
    /// subtract them when later requests cover those bytes, so it may stop
    /// short of the configured maximum. The limit does not account for reads
    /// of the same bytes by different groups.
    pub const fn with_max_coalesce_overread_percent(
        self,
        max_coalesce_overread_percent: Option<u8>,
    ) -> Self {
        Self {
            max_coalesce_overread_percent,
            ..self
        }
    }

    /// Sets the largest fetch size in bytes before a read is split into
    /// several; 0 means no limit.
    ///
    /// Splitting is for stores where several range requests in parallel are
    /// faster than one large one (object stores). It costs one copy: a
    /// logical request read in splits is copied into one buffer. A local
    /// file, read sequentially, gains nothing from it.
    pub const fn with_max_fetch(self, max_fetch: u64) -> Self {
        Self { max_fetch, ..self }
    }

    /// Sets the number of requests worth having in flight on one file at once;
    /// 0 counts as 1.
    pub const fn with_concurrency(self, concurrency: usize) -> Self {
        Self {
            concurrency,
            ..self
        }
    }

    /// Sets the size of the first read of the file's tail when the footer's
    /// length is not known. A value below 8 (the footer's length and magic)
    /// reads those 8 bytes first.
    pub const fn with_footer_prefetch(self, footer_prefetch: u64) -> Self {
        Self {
            footer_prefetch,
            ..self
        }
    }

    /// Sets whether the bytes are in memory already (a buffer or mmap): every
    /// request is answered at once, without coalescing and without a byte
    /// budget.
    pub const fn with_in_memory(self, in_memory: bool) -> Self {
        Self { in_memory, ..self }
    }

    /// Largest gap eligible for coalescing, in bytes.
    pub const fn coalesce_gap(&self) -> u64 {
        self.coalesce_gap
    }

    /// Maximum gap bytes as an integer percentage of unique requested bytes in
    /// a coalesced group, or `None` when uncapped.
    pub const fn max_coalesce_overread_percent(&self) -> Option<u8> {
        self.max_coalesce_overread_percent
    }

    /// Largest fetch size in bytes before splitting; 0 means no limit.
    pub const fn max_fetch(&self) -> u64 {
        self.max_fetch
    }

    /// Number of requests worth having in flight on one file at once; 0 counts
    /// as 1.
    pub const fn concurrency(&self) -> usize {
        self.concurrency
    }

    /// Size of the first tail read when the footer's length is not known.
    pub const fn footer_prefetch(&self) -> u64 {
        self.footer_prefetch
    }

    /// Whether the bytes are in memory already (answered immediately without
    /// coalescing or a byte budget).
    pub const fn in_memory(&self) -> bool {
        self.in_memory
    }
}

/// A source of positioned, synchronous reads (`pread`): no cursor, shared
/// by reference across threads.
///
/// Dyn-compatible. Implemented for [`Bytes`] (memory, or an mmap through
/// [`Bytes::from_owner`]), [`std::fs::File`], and for `&R`, [`Arc<R>`] and
/// [`Box<R>`] of a source `R`.
///
/// # Example
///
/// ```
/// use std::io;
/// use std::ops::Range;
/// use bytes::Bytes;
/// use par1_io::ReadAt;
///
/// struct MemSource(Bytes);
///
/// impl ReadAt for MemSource {
///     fn size(&self) -> io::Result<u64> {
///         Ok(self.0.len() as u64)
///     }
///
///     fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
///         if range.start > range.end {
///             return Err(io::Error::from(io::ErrorKind::InvalidInput));
///         }
///         if range.end > self.0.len() as u64 {
///             return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
///         }
///         Ok(self.0.slice(range.start as usize..range.end as usize))
///     }
/// }
///
/// let source = MemSource(Bytes::from_static(b"PAR1dataPAR1"));
/// assert_eq!(source.size().unwrap(), 12);
/// assert_eq!(&source.read_at(4..8).unwrap()[..], b"data");
/// ```
pub trait ReadAt: Send + Sync {
    /// The length of the source in bytes.
    fn size(&self) -> io::Result<u64>;

    /// Reads exactly the bytes of `range`.
    ///
    /// A range that ends past the end of the source, or a short read, returns
    /// [`UnexpectedEof`](io::ErrorKind::UnexpectedEof); a range whose start is
    /// after its end returns [`InvalidInput`](io::ErrorKind::InvalidInput). An
    /// empty range (`range.start == range.end`) returns an empty [`Bytes`]
    /// buffer when `range.end <= size` and
    /// [`UnexpectedEof`](io::ErrorKind::UnexpectedEof) when `range.end > size`.
    /// Neither error case panics.
    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes>;

    /// Reads several ranges, returning one buffer per range in the same
    /// order, or the first error. The default calls [`Self::read_at`] for
    /// each range in turn.
    fn read_ranges(&self, ranges: &[Range<u64>]) -> io::Result<Vec<Bytes>> {
        ranges.iter().map(|r| self.read_at(r.clone())).collect()
    }

    /// The storage hints of this source; the default is [`IoHints::LOCAL`].
    fn hints(&self) -> IoHints {
        IoHints::LOCAL
    }
}

/// A source of positioned, asynchronous reads.
///
/// Requests borrow `&self` only to create a `'static` [`IoFuture`]. You can
/// run several requests concurrently and spawn each one on an I/O runtime.
/// [`Arc<R>`] and [`Box<R>`] forward requests to the underlying source.
///
/// # Example
///
/// ```
/// use std::io;
/// use std::ops::Range;
/// use std::sync::Arc;
/// use bytes::Bytes;
/// use par1_io::{AsyncReadAt, IoFuture, ReadAt};
///
/// struct SharedMem(Arc<Bytes>);
///
/// impl AsyncReadAt for SharedMem {
///     fn size(&self) -> IoFuture<u64> {
///         let data = Arc::clone(&self.0);
///         Box::pin(async move { Ok(data.len() as u64) })
///     }
///
///     fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
///         let data = Arc::clone(&self.0);
///         Box::pin(async move { data.read_at(range) })
///     }
/// }
///
/// async fn example() -> io::Result<()> {
///     let source = SharedMem(Arc::new(Bytes::from_static(b"PAR1dataPAR1")));
///     assert_eq!(source.size().await?, 12);
///     assert_eq!(&source.read_at(4..8).await?[..], b"data");
///     Ok(())
/// }
/// # let mut future = std::pin::pin!(example());
/// # let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
/// # match future.as_mut().poll(&mut cx) {
/// #     std::task::Poll::Ready(result) => result.unwrap(),
/// #     std::task::Poll::Pending => panic!("in-memory I/O should be ready"),
/// # }
/// ```
pub trait AsyncReadAt: Send + Sync + 'static {
    /// The length of the source in bytes.
    fn size(&self) -> IoFuture<u64>;

    /// Reads exactly the bytes of `range`, with the errors of
    /// [`ReadAt::read_at`].
    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes>;

    /// Reads the last `len` bytes and the length of the source in one round
    /// trip, for a store with suffix requests. The future resolves to
    /// `(size, tail)` with `tail.len() == min(len, size)`.
    ///
    /// `None` (the default) means the store has none; the reader then calls
    /// [`Self::size`] and [`Self::read_at`]. A default that did so itself
    /// cannot exist: the `'static` future cannot borrow `self`.
    fn read_suffix(&self, _len: u64) -> Option<IoFuture<(u64, Bytes)>> {
        None
    }

    /// Reads several ranges, one future per range, in the same order; the
    /// futures may resolve in any order. The default calls
    /// [`Self::read_at`] for each range.
    fn read_ranges(&self, ranges: &[Range<u64>]) -> Vec<IoFuture<Bytes>> {
        ranges.iter().map(|r| self.read_at(r.clone())).collect()
    }

    /// The storage hints of this source; the default is [`IoHints::REMOTE`].
    fn hints(&self) -> IoHints {
        IoHints::REMOTE
    }
}

/// A sequential, asynchronous byte sink accepting owned [`Bytes`] chunks.
///
/// Append buffers in order with [`Self::write`]. An empty buffer is a
/// no-op on an open sink. Call [`Self::flush`] to drain buffered work,
/// [`Self::complete`] to publish the output, or [`Self::abort`] to discard
/// incomplete state after an error or cancellation.
///
/// Implement [`Self::write`] and [`Self::complete`] for your storage backend.
/// The default [`Self::flush`] and [`Self::abort`] implementations do nothing.
/// After completion or abort, stop writing to the sink. Multipart uploaders
/// can reject further calls even though [`Vec<u8>`] accepts them.
///
/// The trait is dyn-compatible. `&mut W` and [`Box<W>`] forward operations
/// to the underlying sink.
///
/// # Example
///
/// ```
/// use bytes::Bytes;
/// use par1_io::{AsyncWriteSink, WriteFuture};
///
/// struct MemSink {
///     buf: Vec<u8>,
///     committed: bool,
/// }
///
/// impl AsyncWriteSink for MemSink {
///     fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
///         Box::pin(async move {
///             self.buf.extend_from_slice(&buf);
///             Ok(())
///         })
///     }
///
///     fn complete(&mut self) -> WriteFuture<'_, ()> {
///         Box::pin(async move {
///             self.committed = true;
///             Ok(())
///         })
///     }
/// }
///
/// async fn example() -> std::io::Result<()> {
///     let mut sink = MemSink { buf: Vec::new(), committed: false };
///     sink.write(Bytes::from_static(b"PAR1")).await?;
///     sink.complete().await?;
///     assert!(sink.committed);
///     assert_eq!(sink.buf, b"PAR1");
///     Ok(())
/// }
/// # let mut future = std::pin::pin!(example());
/// # let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
/// # match future.as_mut().poll(&mut cx) {
/// #     std::task::Poll::Ready(result) => result.unwrap(),
/// #     std::task::Poll::Pending => panic!("in-memory I/O should be ready"),
/// # }
/// ```
pub trait AsyncWriteSink: Send {
    /// Appends `buf` to the sink in order.
    ///
    /// An empty `buf` is a valid no-op on an open sink (stateful sinks may
    /// still return an error if the sink has already failed, completed, or
    /// aborted). Implementations may buffer bytes, dispatch background uploads
    /// (such as multipart upload parts), and apply backpressure before
    /// resolving.
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()>;

    /// Flushes any remaining buffered bytes and commits or publishes the output
    /// (for example, completing a multipart upload).
    ///
    /// Takes `&mut self` rather than `self` so callers can inspect sink state
    /// afterwards via `AsyncParquetWriter::finish_into_inner` (such as an
    /// object store `PutResult` ETag). Stateful sinks reject further
    /// [`Self::write`], [`Self::flush`], [`Self::complete`], or [`Self::abort`]
    /// calls once completion succeeds.
    fn complete(&mut self) -> WriteFuture<'_, ()>;

    /// Flushes buffered bytes or awaits in-flight uploads without committing or
    /// publishing the output. Defaults to a no-op.
    fn flush(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(ready(Ok(())))
    }

    /// Aborts an incomplete write and discards staged remote state (for
    /// example, aborting an in-progress multipart upload). Defaults to a no-op.
    ///
    /// Must remain safe to call after a prior [`Self::write`], [`Self::flush`],
    /// or [`Self::complete`] error. After an abort succeeds, stateful sinks
    /// reject subsequent [`Self::write`], [`Self::flush`], and
    /// [`Self::complete`] calls and treat repeated [`Self::abort`] calls as
    /// no-ops.
    fn abort(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(ready(Ok(())))
    }
}

/// The length of `range`, or an error if it is reversed or ends past `size`.
fn checked_len(range: &Range<u64>, size: u64) -> io::Result<u64> {
    if range.start > range.end {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("reversed range {}..{}", range.start, range.end),
        ));
    }
    if range.end > size {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "range {}..{} ends past the end of the {size}-byte source",
                range.start, range.end
            ),
        ));
    }
    Ok(range.end - range.start)
}

/// Memory, or an mmap wrapped with [`Bytes::from_owner`]: reads are
/// zero-copy slices.
impl ReadAt for Bytes {
    fn size(&self) -> io::Result<u64> {
        Ok(self.len() as u64)
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        checked_len(&range, self.len() as u64)?;
        // Both ends are at most `self.len()`, a `usize`.
        Ok(self.slice(range.start as usize..range.end as usize))
    }

    fn hints(&self) -> IoHints {
        IoHints::IN_MEMORY
    }
}

/// Positioned reads (`pread` on Unix, `seek_read` on Windows) into a new
/// buffer per range. The range is checked against the file's current length
/// before allocating so reads past the end fail with
/// [`UnexpectedEof`](io::ErrorKind::UnexpectedEof) without reserving memory;
/// concurrent truncation also reports
/// [`UnexpectedEof`](io::ErrorKind::UnexpectedEof) on the short read. On
/// Windows a read moves the file cursor.
impl ReadAt for File {
    fn size(&self) -> io::Result<u64> {
        Ok(self.metadata()?.len())
    }

    fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
        let len = checked_len(&range, self.size()?)?;
        if len == 0 {
            return Ok(Bytes::new());
        }
        let mut buf = zeroed(len)?;
        read_exact_at(self, &mut buf, range.start)?;
        Ok(Bytes::from(buf))
    }
}

/// A zeroed buffer of `len` (> 0) bytes, or an error if it cannot be
/// allocated.
fn zeroed(len: u64) -> io::Result<Vec<u8>> {
    let out_of_memory = || {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!("a {len}-byte read does not fit in memory"),
        )
    };
    let len = usize::try_from(len).map_err(|_| out_of_memory())?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| out_of_memory())?;
    buf.resize(len, 0);
    Ok(buf)
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "the file ended before the range did",
                ));
            }
            Ok(n) => {
                buf = std::mem::take(&mut buf).get_mut(n..).ok_or_else(|| {
                    io::Error::other("seek_read reported more bytes than asked for")
                })?;
                offset = offset.saturating_add(n as u64);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(_file: &File, _buf: &mut [u8], _offset: u64) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "positioned file reads are not supported on this platform",
    ))
}

macro_rules! forward_read_at {
    ($($ty:ty),*) => {$(
        impl<R: ReadAt + ?Sized> ReadAt for $ty {
            fn size(&self) -> io::Result<u64> {
                (**self).size()
            }

            fn read_at(&self, range: Range<u64>) -> io::Result<Bytes> {
                (**self).read_at(range)
            }

            fn read_ranges(&self, ranges: &[Range<u64>]) -> io::Result<Vec<Bytes>> {
                (**self).read_ranges(ranges)
            }

            fn hints(&self) -> IoHints {
                (**self).hints()
            }
        }
    )*};
}

forward_read_at!(&R, Arc<R>, Box<R>);

macro_rules! forward_async_read_at {
    ($($ty:ty),*) => {$(
        impl<R: AsyncReadAt + ?Sized> AsyncReadAt for $ty {
            fn size(&self) -> IoFuture<u64> {
                (**self).size()
            }

            fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
                (**self).read_at(range)
            }

            fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
                (**self).read_suffix(len)
            }

            fn read_ranges(&self, ranges: &[Range<u64>]) -> Vec<IoFuture<Bytes>> {
                (**self).read_ranges(ranges)
            }

            fn hints(&self) -> IoHints {
                (**self).hints()
            }
        }
    )*};
}

forward_async_read_at!(Arc<R>, Box<R>);

impl AsyncWriteSink for Vec<u8> {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        self.extend_from_slice(&buf);
        Box::pin(ready(Ok(())))
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        Box::pin(ready(Ok(())))
    }
}

impl<W: AsyncWriteSink + ?Sized> AsyncWriteSink for &mut W {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        (**self).write(buf)
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        (**self).complete()
    }

    fn flush(&mut self) -> WriteFuture<'_, ()> {
        (**self).flush()
    }

    fn abort(&mut self) -> WriteFuture<'_, ()> {
        (**self).abort()
    }
}

impl<W: AsyncWriteSink + ?Sized> AsyncWriteSink for Box<W> {
    fn write(&mut self, buf: Bytes) -> WriteFuture<'_, ()> {
        (**self).write(buf)
    }

    fn complete(&mut self) -> WriteFuture<'_, ()> {
        (**self).complete()
    }

    fn flush(&mut self) -> WriteFuture<'_, ()> {
        (**self).flush()
    }

    fn abort(&mut self) -> WriteFuture<'_, ()> {
        (**self).abort()
    }
}

const _: () = {
    const fn send<T: Send + ?Sized>() {}
    const fn send_static<T: Send + 'static>() {}
    const fn send_sync_static<T: Send + Sync + 'static + ?Sized>() {}

    send_sync_static::<dyn ReadAt>();
    send_sync_static::<dyn AsyncReadAt>();
    send_static::<IoFuture<Bytes>>();
    send::<dyn AsyncWriteSink>();
    send::<Box<dyn AsyncWriteSink>>();
};

#[cfg(test)]
mod tests;
