use std::fs::File;
use std::io::{ErrorKind, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;

use super::*;

fn content(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 7 + i / 251) as u8).collect()
}

/// A file in the temporary directory, removed on drop.
struct TempFile(PathBuf);

impl TempFile {
    fn new(data: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let name = format!(
            "par1-reader-io-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(name);
        File::create(&path).unwrap().write_all(data).unwrap();
        Self(path)
    }

    fn open(&self) -> File {
        File::open(&self.0).unwrap()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The contract of `read_at` on a source holding `data`.
fn check_source(source: &dyn ReadAt, data: &[u8]) {
    let len = data.len() as u64;
    assert_eq!(source.size().unwrap(), len);
    for range in [0..0, 0..1, 0..len, 3..17, len - 5..len, len..len, 100..4000] {
        let got = source.read_at(range.clone()).unwrap();
        assert_eq!(&got[..], &data[range.start as usize..range.end as usize]);
    }
    let ranges = [10..20, 0..3, 4000..len, 5..5];
    let got = source.read_ranges(&ranges).unwrap();
    assert_eq!(got.len(), ranges.len());
    for (bytes, range) in got.iter().zip(&ranges) {
        assert_eq!(&bytes[..], &data[range.start as usize..range.end as usize]);
    }

    for range in [
        len - 1..len + 1,
        len + 1..len + 1,
        0..u64::MAX,
        u64::MAX..u64::MAX,
    ] {
        let e = source.read_at(range.clone()).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::UnexpectedEof, "{range:?}");
    }
    let (start, end) = (9, 3);
    assert_eq!(
        source.read_at(start..end).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert!(source.read_ranges(&[0..1, len..len + 1]).is_err());
}

#[test]
fn bytes_are_sliced() {
    let data = content(5000);
    let bytes = Bytes::from(data.clone());
    check_source(&bytes, &data);
    let got = bytes.read_at(10..20).unwrap();
    // A slice of the same buffer, not a copy.
    assert_eq!(got.as_ptr(), bytes[10..].as_ptr());
    assert_eq!(bytes.hints(), IoHints::IN_MEMORY);
}

#[test]
fn files_are_read_at_positions() {
    let data = content(5000);
    let tmp = TempFile::new(&data);
    let file = tmp.open();
    check_source(&file, &data);
    assert_eq!(file.hints(), IoHints::LOCAL);
    // Reads by reference, shared, and boxed.
    check_source(&&file, &data);
    let shared = Arc::new(tmp.open());
    check_source(&shared, &data);
    let boxed: Box<dyn ReadAt> = Box::new(tmp.open());
    check_source(&boxed, &data);
    assert_eq!(boxed.hints(), IoHints::LOCAL);
    // Positioned reads from many threads at once.
    std::thread::scope(|s| {
        for t in 0..4u64 {
            let file = &file;
            let data = &data;
            s.spawn(move || {
                for i in 0..50 {
                    let start = (t * 997 + i * 31) % 4000;
                    let got = file.read_at(start..start + 100).unwrap();
                    assert_eq!(&got[..], &data[start as usize..start as usize + 100]);
                }
            });
        }
    });
}

#[test]
fn a_shrunk_file_is_an_error() {
    let data = content(100);
    let tmp = TempFile::new(&data);
    let file = tmp.open();
    File::create(&tmp.0)
        .unwrap()
        .write_all(&data[..50])
        .unwrap();
    assert_eq!(file.size().unwrap(), 50);
    assert_eq!(
        file.read_at(40..60).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    assert_eq!(&file.read_at(40..50).unwrap()[..], &data[40..50]);
}

#[test]
fn hints_can_be_changed() {
    let hints = IoHints::REMOTE.with_coalesce_gap(0);
    assert_eq!(hints.coalesce_gap(), 0);
    assert_eq!(hints.max_fetch(), 8 * 1024 * 1024);
    assert_eq!(IoHints::LOCAL.coalesce_gap(), 16 * 1024);
    const { assert!(IoHints::IN_MEMORY.in_memory() && !IoHints::LOCAL.in_memory()) };
}

/// An async source over bytes, to check that the trait's shape works.
struct Ready(Bytes);

impl AsyncReadAt for Ready {
    fn size(&self) -> IoFuture<u64> {
        Box::pin(std::future::ready(ReadAt::size(&self.0)))
    }

    fn read_at(&self, range: Range<u64>) -> IoFuture<Bytes> {
        Box::pin(std::future::ready(ReadAt::read_at(&self.0, range)))
    }

    fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
        let size = self.0.len() as u64;
        let tail = ReadAt::read_at(&self.0, size.saturating_sub(len)..size);
        Some(Box::pin(std::future::ready(tail.map(|t| (size, t)))))
    }
}

/// Polls a future that is ready at once.
fn now<T>(f: IoFuture<T>) -> io::Result<T> {
    let mut f = f;
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    match f.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(v) => v,
        std::task::Poll::Pending => panic!("not ready"),
    }
}

#[test]
fn async_sources_are_dyn_and_shared() {
    let data = content(300);
    let source: Arc<dyn AsyncReadAt> = Arc::new(Ready(Bytes::from(data.clone())));
    assert_eq!(now(source.size()).unwrap(), 300);
    assert_eq!(&now(source.read_at(5..9)).unwrap()[..], &data[5..9]);
    let (size, tail) = now(source.read_suffix(400).unwrap()).unwrap();
    assert_eq!((size, &tail[..]), (300, &data[..]));
    let futures = source.read_ranges(&[0..1, 299..300]);
    let got: Vec<_> = futures.into_iter().map(|f| now(f).unwrap()).collect();
    assert_eq!(got, [&data[0..1], &data[299..300]]);
    assert_eq!(source.hints(), IoHints::REMOTE);
    // A `'static` future outlives its source.
    let future = source.read_at(0..2);
    drop(source);
    assert_eq!(&now(future).unwrap()[..], &data[..2]);

    let boxed: Box<dyn AsyncReadAt> = Box::new(Ready(Bytes::new()));
    assert!(boxed.read_suffix(1).is_some());
    assert_eq!(
        now(boxed.read_at(0..1)).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
}
