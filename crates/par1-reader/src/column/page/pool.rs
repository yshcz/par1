//! Reader-scoped page buffer pool, [`PageBuffer`], and [`PinnedSlice`] for
//! self-referential page/level decoders.

use std::ops::Deref;
use std::sync::{Arc, Mutex, Weak};

use bytes::Bytes;

/// Bounded, reader-scoped pool of decompressed page buffers recycled on drop.
///
/// Shared across columns and row groups of a reader. Returned `Vec<u8>`s retain
/// their initialized high-water length so subsequent pages of a similar size
/// avoid both OS first-touch faults and codec zero-fill.
#[derive(Debug)]
pub(crate) struct PagePool {
    inner: Mutex<PagePoolInner>,
    max_buffers: usize,
    max_bytes: usize,
}

#[derive(Debug, Default)]
struct PagePoolInner {
    buffers: Vec<Vec<u8>>,
    total_bytes: usize,
}

impl PagePool {
    /// Creates a pool sized for a reader with `open_columns` active columns.
    pub(crate) fn for_columns(open_columns: usize) -> Arc<Self> {
        let max_buffers = open_columns
            .saturating_mul(2)
            .saturating_add(8)
            .clamp(16, 256);
        let max_bytes = open_columns
            .saturating_mul(2 << 20)
            .clamp(16 << 20, 64 << 20);
        Self::with_limits(max_buffers, max_bytes)
    }

    /// Creates a small single-chunk pool used when no reader-wide pool is provided.
    pub(super) fn local() -> Arc<Self> {
        Self::with_limits(4, 16 << 20)
    }

    pub(super) fn with_limits(max_buffers: usize, max_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(PagePoolInner::default()),
            max_buffers,
            max_bytes,
        })
    }

    /// Maximum pooled capacity acceptable for a page of `len` bytes.
    ///
    /// Keeps `PageBuffer::capacity()` honest and prevents a small page from
    /// pinning a much larger buffer inside an output array.
    #[inline]
    fn max_fit_capacity(len: usize) -> usize {
        len.saturating_add((len / 4).max(64 << 10))
    }

    /// Takes the tightest-fitting pooled buffer for a page of `len` bytes,
    /// preferring the most recently released buffer on ties for cache locality.
    pub(super) fn acquire(&self, len: usize) -> Option<Vec<u8>> {
        self.acquire_within(len, Self::max_fit_capacity(len))
    }

    /// Takes the tightest-fitting pooled buffer whose capacity is at least
    /// `len` and at most `max_cap`, for a caller with its own bound on the
    /// room a buffer may keep.
    pub(in super::super) fn acquire_within(&self, len: usize, max_cap: usize) -> Option<Vec<u8>> {
        if len == 0 || max_cap < len {
            return None;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut best: Option<(usize, usize)> = None;
        for (idx, buf) in inner.buffers.iter().enumerate().rev() {
            let cap = buf.capacity();
            if cap >= len && cap <= max_cap && best.is_none_or(|(_, best_cap)| cap < best_cap) {
                best = Some((idx, cap));
                if cap == len {
                    break;
                }
            }
        }
        let (idx, cap) = best?;
        let buf = inner.buffers.remove(idx);
        inner.total_bytes = inner.total_bytes.saturating_sub(cap);
        Some(buf)
    }

    /// Returns a buffer to the pool, evicting least-recently-used buffers outside
    /// the lock if the count or byte bound is exceeded.
    pub(in super::super) fn release(&self, vec: Vec<u8>) {
        let cap = vec.capacity();
        if cap == 0 || cap > self.max_bytes || self.max_buffers == 0 {
            drop(vec);
            return;
        }
        let mut evicted = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.buffers.push(vec);
            inner.total_bytes = inner.total_bytes.saturating_add(cap);
            while inner.buffers.len() > self.max_buffers || inner.total_bytes > self.max_bytes {
                let old = inner.buffers.remove(0);
                inner.total_bytes = inner.total_bytes.saturating_sub(old.capacity());
                evicted.push(old);
            }
        }
        drop(evicted);
    }

    #[cfg(test)]
    pub(in super::super) fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_bytes
    }

    #[cfg(test)]
    pub(in super::super) fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .buffers
            .len()
    }
}

/// Owner backing a pooled [`Bytes`] page buffer; returns its `Vec<u8>` to the
/// [`PagePool`] once the last slice referencing the page drops.
struct PooledPage {
    vec: Vec<u8>,
    len: usize,
    pool: Weak<PagePool>,
}

impl AsRef<[u8]> for PooledPage {
    fn as_ref(&self) -> &[u8] {
        &self.vec[..self.len]
    }
}

impl Drop for PooledPage {
    fn drop(&mut self) {
        let vec = std::mem::take(&mut self.vec);
        if vec.capacity() == 0 {
            return;
        }
        if let Some(pool) = self.pool.upgrade() {
            pool.release(vec);
        }
    }
}

/// `vec`, all of it, as bytes that return the allocation to `pool` once the
/// last slice of them drops.
pub(in super::super) fn pooled_bytes(vec: Vec<u8>, pool: &Arc<PagePool>) -> Bytes {
    let len = vec.len();
    Bytes::from_owner(PooledPage {
        vec,
        len,
        pool: Arc::downgrade(pool),
    })
}

/// Page bytes and the capacity of their decompression allocation, if any.
#[derive(Debug, Clone)]
pub(in super::super) struct PageBuffer {
    pub(super) bytes: Bytes,
    pub(super) capacity: usize,
    /// True when `bytes` is backed by [`PooledPage`], which returns its
    /// allocation to [`PagePool`] automatically on last drop.
    pub(super) pooled: bool,
}

impl PageBuffer {
    pub(super) fn borrowed(bytes: Bytes) -> Self {
        Self {
            bytes,
            capacity: 0,
            pooled: false,
        }
    }

    pub(in super::super) fn from_vec(bytes: Vec<u8>) -> Self {
        Self {
            capacity: bytes.capacity(),
            bytes: Bytes::from(bytes),
            pooled: false,
        }
    }

    pub(super) fn from_pooled(vec: Vec<u8>, len: usize, pool: &Arc<PagePool>) -> Self {
        debug_assert!(len <= vec.len());
        let capacity = vec.capacity();
        let bytes = Bytes::from_owner(PooledPage {
            vec,
            len,
            pool: Arc::downgrade(pool),
        });
        Self {
            bytes,
            capacity,
            pooled: true,
        }
    }

    pub(in super::super) fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    pub(in super::super) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(in super::super) fn bytes(&self) -> Bytes {
        self.bytes.clone()
    }
}

impl Deref for PageBuffer {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Backing byte storage whose slice stays immutable at a stable heap address
/// across moves of the owning handle until dropped.
///
/// # Safety
/// Moving `Self` must not relocate or invalidate the byte slice returned by
/// [`Self::as_stable_slice`], and that slice must remain valid and immutable
/// until `Self` is dropped.
pub(in super::super) unsafe trait StableSlice {
    fn as_stable_slice(&self) -> &[u8];
}

// SAFETY: `Bytes` owns immutable heap (or static) storage at a fixed address
// that does not relocate when the `Bytes` handle moves.
unsafe impl StableSlice for Bytes {
    #[inline]
    fn as_stable_slice(&self) -> &[u8] {
        self.as_ref()
    }
}

// SAFETY: `PageBuffer` stores its backing bytes in an owned `Bytes` handle.
unsafe impl StableSlice for PageBuffer {
    #[inline]
    fn as_stable_slice(&self) -> &[u8] {
        self.as_slice()
    }
}

/// Pairs a dependent value `T` (decoders borrowing `'static` slices from
/// `owner`) with its owning [`StableSlice`] `B`.
///
/// Field privacy and declaration order (`value` before `owner`) guarantee that
/// `value` always drops before `owner` and neither field can be separated while
/// `value` is alive.
pub(in super::super) struct PinnedSlice<T, B = PageBuffer> {
    // Field order is load-bearing: `value` borrows from `owner` and MUST drop
    // before `owner`.
    value: T,
    owner: B,
}

/// Dependent decoders pinned to an owning [`PageBuffer`].
pub(in super::super) type PinnedPage<T> = PinnedSlice<T, PageBuffer>;

impl<T, B: StableSlice> PinnedSlice<T, B> {
    /// Builds `T` from a `'static` view of `owner` and stores both together so
    /// `T` always drops before `owner`.
    ///
    /// # Safety
    /// `build` must not allow the `&'static [u8]` slice (or any borrow derived
    /// from it) to escape outside the returned `T`.
    pub(in super::super) unsafe fn try_new<E>(
        owner: B,
        build: impl FnOnce(&'static [u8]) -> std::result::Result<T, E>,
    ) -> std::result::Result<Self, E> {
        // SAFETY: `owner` implements `StableSlice` and stays alive until after
        // `value` (or any temporary in `build` on `Err`) drops; caller
        // guarantees `build` does not leak the slice outside `T`.
        let slice: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(owner.as_stable_slice()) };
        let value = build(slice)?;
        Ok(Self { value, owner })
    }

    /// Transforms `T` into `U` while keeping the same backing `owner`, ensuring
    /// `T` (and any intermediate `U`) always drops before `owner` even on error
    /// or unwind.
    ///
    /// # Safety
    /// `map` must not allow the `&'static [u8]` slice (or any borrow derived
    /// from it or from `T`) to escape outside the returned `U`.
    pub(in super::super) unsafe fn try_map<U, E>(
        self,
        map: impl FnOnce(T, &'static [u8]) -> std::result::Result<U, E>,
    ) -> std::result::Result<PinnedSlice<U, B>, E> {
        // Bind `owner` before `value` so reverse local drop order drops `value`
        // (and anything inside `map`) before `owner`.
        let owner = self.owner;
        let value = self.value;
        // SAFETY: `owner` implements `StableSlice` and outlives `value`, `map`,
        // and the returned `PinnedSlice<U, B>`; caller guarantees no borrow
        // escapes outside `U`.
        let slice: &'static [u8] = unsafe { &*std::ptr::from_ref::<[u8]>(owner.as_stable_slice()) };
        let mapped = map(value, slice)?;
        Ok(PinnedSlice {
            value: mapped,
            owner,
        })
    }
}

impl<T, B> PinnedSlice<T, B> {
    #[inline]
    pub(in super::super) fn get_mut(&mut self) -> &mut T {
        &mut self.value
    }

    #[cfg(test)]
    #[inline]
    pub(in super::super) fn get(&self) -> &T {
        &self.value
    }

    #[cfg(test)]
    #[inline]
    pub(in super::super) fn owner(&self) -> &B {
        &self.owner
    }

    #[inline]
    pub(in super::super) fn split_mut(&mut self) -> (&mut T, &B) {
        (&mut self.value, &self.owner)
    }
}
