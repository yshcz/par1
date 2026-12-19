//! The decoders against the serializers, against `parquet` 60.2.0, against
//! the quirks of other writers, and against malformed input.
//!
//! A counting allocator (per thread, so that tests running in parallel do
//! not see each other) measures the peak allocation of every decode of
//! malformed input.

mod diff;
mod malformed;
mod parquet_files;
mod quirks;
mod round_trip;
mod thrift_tree;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use crate::metadata::*;
use crate::schema::ColumnDescriptor;

thread_local! {
    /// The live bytes of this thread, and their peak.
    static LIVE: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

/// The system allocator, counting the live bytes of each thread.
struct Counting;

fn track(delta: isize) {
    // Not counted while the thread is torn down.
    let _ = LIVE.try_with(|live| {
        let (current, peak) = live.get();
        let now = current.wrapping_add(delta);
        live.set((now, peak.max(now)));
    });
}

// SAFETY: [local] every method forwards to `System` with the same arguments.
#[expect(unsafe_code, reason = "test global counting allocator")]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's contract.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            track(layout.size() as isize);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract.
        unsafe { System.dealloc(ptr, layout) };
        track(-(layout.size() as isize));
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: the caller's contract.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            track(new_size as isize - layout.size() as isize);
        }
        p
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Returns the current net allocated bytes on this thread.
pub(in crate::metadata) fn live_bytes() -> isize {
    LIVE.with(|live| live.get().0)
}

/// Runs `f` and returns its result and the most bytes it had allocated at
/// once on this thread, its result included.
fn peak_allocation<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let base = LIVE.with(|live| {
        let (current, _) = live.get();
        live.set((current, current));
        current
    });
    let out = f();
    let (_, peak) = LIVE.with(Cell::get);
    (out, (peak - base).max(0) as usize)
}

fn region(bytes: &[u8], range: Option<std::ops::Range<u64>>) -> &[u8] {
    let range = range.unwrap();
    &bytes[range.start as usize..range.end as usize]
}

fn decode(bytes: &[u8]) -> FileMetadata {
    let footer = decode_footer(bytes, &MetadataOptions::new()).unwrap();
    let page_indexes = decode_page_indexes(&footer, bytes, 0).unwrap();
    FileMetadata::new(std::sync::Arc::new(footer), page_indexes)
}

/// The number of levels of a histogram of levels up to `max_level`.
fn levels(max_level: i16) -> usize {
    usize::try_from(max_level).unwrap() + 1
}

/// `chunk` as the decoder returns it: without a level histogram whose
/// length is not that of the levels of `leaf`.
fn fit_histograms(chunk: &mut ColumnChunkMut<'_>, leaf: &ColumnDescriptor) {
    if chunk
        .as_ref()
        .repetition_level_histogram()
        .is_some_and(|h| h.len() != levels(leaf.max_rep_level()))
    {
        chunk.set_repetition_level_histogram(None);
    }
    if chunk
        .as_ref()
        .definition_level_histogram()
        .is_some_and(|h| h.len() != levels(leaf.max_def_level()))
    {
        chunk.set_definition_level_histogram(None);
    }
}

/// `index` as [`decode_page_indexes`] returns it for `leaf`: without level
/// histograms other than one of the levels of `leaf` per page.
fn fitted_column_index(index: &ColumnIndex, leaf: &ColumnDescriptor) -> ColumnIndex {
    let mut index = index.clone();
    let pages = index.num_pages();
    for (h, max) in [
        (&mut index.repetition_level_histograms, leaf.max_rep_level()),
        (&mut index.definition_level_histograms, leaf.max_def_level()),
    ] {
        if h.as_ref().is_some_and(|h| h.len() != pages * levels(max)) {
            *h = None;
        }
    }
    index
}

fn assert_same_footer(a: &DecodedFooter, b: &DecodedFooter, what: &str) {
    assert_eq!(a.properties(), b.properties(), "{what}");
    assert_eq!(a.schema(), b.schema(), "{what}");
    assert_eq!(a.row_groups(), b.row_groups(), "{what}");
}
