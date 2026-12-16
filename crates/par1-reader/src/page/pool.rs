//! Reader-scoped page buffer pooling and pinned self-referential handles.
//!
//! Decompressing every page into a fresh `Vec<u8>` triggers repeated allocator
//! churn and page-fault zero-filling. This module layers three small primitives
//! to keep hot page memory aligned and warm:
//!
//! - [`InitBuf`]: 64-byte-aligned heap allocation (required for zero-copy
//!   fixed-width `PLAIN` slices and aligned SIMD loads) that tracks an
//!   initialized high-water mark so recycled buffers skip re-zeroing.
//! - [`PagePool`]: a reader-scoped, 22-bucket size-classed sharded LIFO pool
//!   (with headroom rounded and capped below `128 KiB` for small pages to stay
//!   under glibc's `mmap` threshold).
//! - [`PageBuffer`], [`PinnedPage`], and [`PinnedSlice`]: ref-counted shared
//!   handles that return buffers to [`PagePool`] on last drop while letting
//!   page/level decoders borrow slices from their own backing buffer safely.

use std::borrow::Borrow;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use bytes::Bytes;
use par1_compress::Decompressor;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;
use par1_ir::buffer::{InitBuf, MAX_BUF_ALIGN};

/// Cache-line alignment for decompressed page buffers (`64` bytes).
///
/// Guarantees alignment for zero-copy fixed-width `PLAIN` slices (`i16`..`u128`,
/// `Int256`) and aligned SIMD loads.
pub(crate) const PAGE_ALIGN: usize = MAX_BUF_ALIGN;

/// Quarter/half-step size-class upper bounds (`4 KiB` .. `16 MiB` + overflow).
const NUM_BUCKETS: usize = 22;

const BUCKET_BOUNDS: [usize; NUM_BUCKETS] = [
    4 << 10,
    8 << 10,
    16 << 10,
    32 << 10,
    64 << 10,
    96 << 10,
    128 << 10,
    192 << 10,
    256 << 10,
    384 << 10,
    512 << 10,
    768 << 10,
    1 << 20,
    1536 << 10,
    2 << 20,
    3 << 20,
    4 << 20,
    6 << 20,
    8 << 20,
    12 << 20,
    16 << 20,
    usize::MAX,
];

/// Maps a non-zero capacity to its size-class bucket index in `0..NUM_BUCKETS`.
#[inline]
const fn bucket_for(cap: usize) -> usize {
    if cap <= (64 << 10) {
        if cap <= (4 << 10) {
            0
        } else if cap <= (8 << 10) {
            1
        } else if cap <= (16 << 10) {
            2
        } else if cap <= (32 << 10) {
            3
        } else {
            4
        }
    } else if cap > (16 << 20) {
        NUM_BUCKETS - 1
    } else {
        // Above 64 KiB, each power-of-two octave `(2^k, 2^(k+1)]` splits into
        // two buckets: `<= 1.5 * 2^k` and `<= 2^(k+1)`.
        let prev = cap - 1;
        let bit = (usize::BITS - 1 - prev.leading_zeros()) as usize; // >= 16, <= 23
        let octave = bit - 16; // 0 for (64K, 128K], ..., 7 for (8M, 16M]
        let mid = 3usize << (bit - 1);
        5 + octave * 2 + if cap > mid { 1 } else { 0 }
    }
}

/// Bitmask with bits `lo..=hi` set (`lo <= hi < NUM_BUCKETS`).
#[inline]
const fn bucket_range_mask(lo: usize, hi: usize) -> u32 {
    let count = hi - lo + 1;
    ((1u32 << count) - 1) << lo
}

// Compile-time verification that `bucket_for` matches `BUCKET_BOUNDS` at every
// boundary (`bound`, `bound - 1`, and `bound + 1`).
const _: () = {
    let mut b = 0;
    while b < NUM_BUCKETS - 1 {
        let bound = BUCKET_BOUNDS[b];
        assert!(bucket_for(bound) == b);
        assert!(bucket_for(bound + 1) == b + 1);
        b += 1;
    }
    assert!(bucket_for(1) == 0);
    assert!(bucket_for(usize::MAX) == NUM_BUCKETS - 1);
};

trait PoolItem: Default {
    fn cap(&self) -> usize;
    fn as_init_bytes(&self, len: usize) -> &[u8];
    fn release_to(self, pool: &PagePool);
}

impl PoolItem for InitBuf {
    #[inline]
    fn cap(&self) -> usize {
        self.capacity()
    }

    #[inline]
    fn as_init_bytes(&self, len: usize) -> &[u8] {
        self.as_init_slice(len)
    }

    #[inline]
    fn release_to(self, pool: &PagePool) {
        pool.release_aligned(self);
    }
}

impl PoolItem for Vec<u8> {
    #[inline]
    fn cap(&self) -> usize {
        self.capacity()
    }

    #[inline]
    fn as_init_bytes(&self, len: usize) -> &[u8] {
        &self[..len]
    }

    #[inline]
    fn release_to(self, pool: &PagePool) {
        pool.release(self);
    }
}

/// Per-size-class sharded LIFO stacks with a lock-free occupancy bitmask.
#[derive(Debug)]
struct ShardedBuckets<T> {
    buckets: [Mutex<Vec<T>>; NUM_BUCKETS],
    /// Bit `b` is set iff `buckets[b]` is non-empty; always mutated while
    /// holding `buckets[b]`'s lock so bit `b` is strictly serialized.
    non_empty_mask: AtomicU32,
}

impl<T> Default for ShardedBuckets<T> {
    fn default() -> Self {
        Self {
            buckets: std::array::from_fn(|_| Mutex::new(Vec::new())),
            non_empty_mask: AtomicU32::new(0),
        }
    }
}

impl<T: PoolItem> ShardedBuckets<T> {
    /// Pops a tight-fitting buffer with `len <= cap <= max_cap` in O(1) for
    /// intermediate buckets and LIFO order for cache locality.
    fn acquire_within(
        &self,
        len: usize,
        max_cap: usize,
        total_buffers: &AtomicUsize,
        total_bytes: &AtomicUsize,
    ) -> Option<T> {
        if len == 0 || max_cap < len {
            return None;
        }
        let lo = bucket_for(len);
        let hi = bucket_for(max_cap);
        let mut mask = self.non_empty_mask.load(Ordering::Acquire) & bucket_range_mask(lo, hi);
        while mask != 0 {
            let b = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let mut slot = self.buckets[b].lock().unwrap_or_else(|e| e.into_inner());
            let taken = if b > lo && b < hi {
                // Every entry in strictly intermediate bucket `b` satisfies
                // `len < BUCKET_BOUNDS[b - 1] < cap <= BUCKET_BOUNDS[b] <= max_cap`.
                slot.pop()
            } else {
                // Edge bucket `lo` or `hi`: scan LIFO for the tightest fit.
                let mut best: Option<(usize, usize)> = None;
                for (idx, item) in slot.iter().enumerate().rev() {
                    let cap = item.cap();
                    if cap >= len
                        && cap <= max_cap
                        && best.is_none_or(|(_, best_cap)| cap < best_cap)
                    {
                        best = Some((idx, cap));
                        if cap == len {
                            break;
                        }
                    }
                }
                best.map(|(idx, _)| {
                    if idx + 1 == slot.len() {
                        slot.pop().expect("non-empty bucket")
                    } else {
                        slot.swap_remove(idx)
                    }
                })
            };
            if let Some(item) = taken {
                let cap = item.cap();
                if slot.is_empty() {
                    self.non_empty_mask
                        .fetch_and(!(1u32 << b), Ordering::Release);
                }
                total_buffers.fetch_sub(1, Ordering::Relaxed);
                total_bytes.fetch_sub(cap, Ordering::Relaxed);
                drop(slot);
                return Some(item);
            }
        }
        None
    }

    /// Pushes `item` into its size-class bucket (O(1) LIFO).
    fn push(&self, item: T, total_buffers: &AtomicUsize, total_bytes: &AtomicUsize) {
        let cap = item.cap();
        let b = bucket_for(cap);
        let mut slot = self.buckets[b].lock().unwrap_or_else(|e| e.into_inner());
        let was_empty = slot.is_empty();
        slot.push(item);
        total_buffers.fetch_add(1, Ordering::Relaxed);
        total_bytes.fetch_add(cap, Ordering::Relaxed);
        if was_empty {
            self.non_empty_mask.fetch_or(1u32 << b, Ordering::Release);
        }
        drop(slot);
    }

    /// Evicts one oldest entry starting at bucket `start_bucket`, returning the
    /// evicted item (to be dropped outside all locks) if any bucket was non-empty.
    fn evict_one(
        &self,
        start_bucket: usize,
        total_buffers: &AtomicUsize,
        total_bytes: &AtomicUsize,
    ) -> Option<T> {
        let mask = self.non_empty_mask.load(Ordering::Acquire);
        if mask == 0 {
            return None;
        }
        for step in 0..NUM_BUCKETS {
            let b = (start_bucket + step) % NUM_BUCKETS;
            if (mask & (1u32 << b)) == 0 {
                continue;
            }
            let mut slot = self.buckets[b].lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_empty() {
                continue;
            }
            let evicted = slot.remove(0);
            let cap = evicted.cap();
            if slot.is_empty() {
                self.non_empty_mask
                    .fetch_and(!(1u32 << b), Ordering::Release);
            }
            total_buffers.fetch_sub(1, Ordering::Relaxed);
            total_bytes.fetch_sub(cap, Ordering::Relaxed);
            drop(slot);
            return Some(evicted);
        }
        None
    }
}

/// Maximum number of stateful decompressors cached per codec inside [`PagePool`].
const MAX_POOLED_DECOMPRESSORS: usize = 16;

/// Bounded, reader-scoped size-classed pool of decompressed page buffers and
/// stateful codec decompressors recycled on drop.
///
/// Uses per-size-class sharded LIFO buckets guarded by an atomic occupancy
/// bitmask so empty lookups take zero locks and multi-row-group workers avoid
/// contending on a single mutex. Returned [`InitBuf`]s preserve both
/// 64-byte alignment and their initialized high-water length (`init_len`) so
/// subsequent pages avoid OS first-touch faults and codec zero-fill.
#[derive(Debug)]
pub(crate) struct PagePool {
    aligned: ShardedBuckets<InitBuf>,
    vecs: ShardedBuckets<Vec<u8>>,
    zstd_dctxs: Mutex<Vec<Decompressor>>,
    gzip_decompressors: Mutex<Vec<Decompressor>>,
    total_buffers: AtomicUsize,
    total_bytes: AtomicUsize,
    evict_cursor: AtomicUsize,
    max_buffers: usize,
    max_bytes: usize,
}

impl PagePool {
    /// Creates a pool sized for a reader with `open_leaves` active leaf
    /// columns, accounting for active page buffers plus one prior-page buffer
    /// per leaf retained across page transitions by Arrow converter buffer
    /// caches.
    pub(crate) fn for_columns(open_leaves: usize) -> Arc<Self> {
        let max_buffers = open_leaves
            .saturating_mul(3)
            .saturating_add(8)
            .clamp(16, 512);
        let max_bytes = open_leaves
            .saturating_mul(3 << 20)
            .clamp(16 << 20, 128 << 20);
        Self::with_limits(max_buffers, max_bytes)
    }

    /// Creates a small single-chunk pool used when no reader-wide pool is provided.
    pub(super) fn local() -> Arc<Self> {
        Self::with_limits(4, 16 << 20)
    }

    pub(super) fn with_limits(max_buffers: usize, max_bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            aligned: ShardedBuckets::default(),
            vecs: ShardedBuckets::default(),
            zstd_dctxs: Mutex::new(Vec::new()),
            gzip_decompressors: Mutex::new(Vec::new()),
            total_buffers: AtomicUsize::new(0),
            total_bytes: AtomicUsize::new(0),
            evict_cursor: AtomicUsize::new(0),
            max_buffers,
            max_bytes,
        })
    }

    /// Acquires a [`Decompressor`] for `codec`, reusing a pooled stateful
    /// context (`ZSTD` or `GZIP`) when available.
    fn acquire_decompressor(&self, codec: CompressionCodec) -> Result<Option<Decompressor>> {
        match codec {
            CompressionCodec::UNCOMPRESSED => return Ok(None),
            CompressionCodec::ZSTD => {
                if let Some(dec) = self
                    .zstd_dctxs
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pop()
                {
                    return Ok(Some(dec));
                }
            }
            CompressionCodec::GZIP => {
                if let Some(dec) = self
                    .gzip_decompressors
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .pop()
                {
                    return Ok(Some(dec));
                }
            }
            _ => {}
        }
        Decompressor::try_new(codec)
    }

    /// Returns a stateful [`Decompressor`] to the pool, dropping it if the
    /// per-codec cache is already at capacity.
    fn release_decompressor(&self, dec: Decompressor) {
        let slot = match dec.codec() {
            CompressionCodec::ZSTD => &self.zstd_dctxs,
            CompressionCodec::GZIP => &self.gzip_decompressors,
            _ => return,
        };
        let mut cache = slot.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() < MAX_POOLED_DECOMPRESSORS {
            cache.push(dec);
        }
    }

    fn acquire_compressed_decompressor(&self, codec: CompressionCodec) -> Result<Decompressor> {
        self.acquire_decompressor(codec)?
            .ok_or_else(|| ParquetError::general("expected a compressed codec for decompression"))
    }

    /// Checks out a [`Decompressor`] for a compressed `codec` wrapped in an
    /// RAII guard that returns stateful codecs to this pool on drop.
    pub(super) fn checkout_decompressor(
        &self,
        codec: CompressionCodec,
    ) -> Result<PooledDecompressor<&Self>> {
        Ok(PooledDecompressor {
            pool: self,
            decompressor: Some(self.acquire_compressed_decompressor(codec)?),
        })
    }

    /// Checks out a [`Decompressor`] paired with an owned [`Arc`]`<`[`PagePool`]`>`
    /// so streaming page handles return stateful codecs to this pool on drop.
    pub(super) fn checkout_decompressor_owned(
        self: &Arc<Self>,
        codec: CompressionCodec,
    ) -> Result<PooledDecompressor<Arc<Self>>> {
        Ok(PooledDecompressor {
            pool: Arc::clone(self),
            decompressor: Some(self.acquire_compressed_decompressor(codec)?),
        })
    }

    #[cfg(test)]
    pub(super) fn pooled_decompressors(&self, codec: CompressionCodec) -> usize {
        match codec {
            CompressionCodec::ZSTD => self
                .zstd_dctxs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            CompressionCodec::GZIP => self
                .gzip_decompressors
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .len(),
            _ => 0,
        }
    }

    /// Maximum pooled capacity acceptable for a page of `len` bytes.
    ///
    /// Keeps `PageBuffer::capacity()` honest and prevents a small page from
    /// pinning a much larger buffer inside an output array.
    #[inline]
    pub(crate) fn max_fit_capacity(len: usize) -> usize {
        len.saturating_add((len / 4).max(64 << 10))
    }

    /// Allocation capacity for a fresh pooled [`InitBuf`] serving a page of
    /// `len` bytes.
    ///
    /// Pages of at least 4 KiB reserve centered `+12.5%` headroom rounded up
    /// to [`PAGE_ALIGN`] (clamped to [`Self::max_fit_capacity`]), giving a
    /// symmetric `[-10%, +12.5%]` reuse window so both creeping (`1.00 ->
    /// 1.12 MiB`) and downward-fluctuating (`1.14 -> 1.03 MiB`) pages reuse
    /// warm pooled allocations without repeated OS `mmap`/`munmap` faults.
    ///
    /// Allocations up to `127 KiB` are additionally capped at `127 KiB` so
    /// `+12.5%` headroom plus 64-byte `posix_memalign` alignment/header slack
    /// never pushes a heap-eligible page over glibc's default `128 KiB`
    /// `M_MMAP_THRESHOLD`.
    #[inline]
    pub(super) fn alloc_capacity(len: usize) -> usize {
        const HEAP_MMAP_CAP: usize = (128 << 10) - 1024;
        if len < (4 << 10) {
            return len;
        }
        let max_cap = Self::max_fit_capacity(len) & !(PAGE_ALIGN - 1);
        let mut target = len
            .saturating_add(len / 8)
            .checked_next_multiple_of(PAGE_ALIGN)
            .unwrap_or(max_cap);
        if len <= HEAP_MMAP_CAP {
            target = target.min(HEAP_MMAP_CAP);
        }
        target.min(max_cap).max(len)
    }

    /// Takes a tight-fitting pooled 64-byte-aligned buffer for a page of `len`
    /// bytes.
    #[cfg(test)]
    pub(super) fn acquire_aligned(&self, len: usize) -> Option<InitBuf> {
        self.acquire_aligned_within(len, Self::max_fit_capacity(len))
    }

    /// Takes a tight-fitting pooled 64-byte-aligned buffer whose capacity is in
    /// `[len, max_cap]`.
    pub(super) fn acquire_aligned_within(&self, len: usize, max_cap: usize) -> Option<InitBuf> {
        self.aligned
            .acquire_within(len, max_cap, &self.total_buffers, &self.total_bytes)
    }

    /// Returns a 64-byte-aligned buffer to the pool, evicting older entries
    /// outside bucket locks if the count or byte bound is exceeded.
    pub(super) fn release_aligned(&self, buf: InitBuf) {
        let cap = buf.capacity();
        if cap == 0
            || buf.alignment() != PAGE_ALIGN
            || cap > self.max_bytes
            || self.max_buffers == 0
        {
            drop(buf);
            return;
        }
        self.aligned
            .push(buf, &self.total_buffers, &self.total_bytes);
        self.evict_to_budget();
    }

    /// Takes a tight-fitting pooled `Vec<u8>` for a page of `len` bytes.
    pub(super) fn acquire(&self, len: usize) -> Option<Vec<u8>> {
        self.acquire_within(len, Self::max_fit_capacity(len))
    }

    /// Takes a tight-fitting pooled `Vec<u8>` whose capacity is in `[len, max_cap]`,
    /// for callers with their own retention bound (such as compaction arenas).
    pub(crate) fn acquire_within(&self, len: usize, max_cap: usize) -> Option<Vec<u8>> {
        self.vecs
            .acquire_within(len, max_cap, &self.total_buffers, &self.total_bytes)
    }

    /// Returns a `Vec<u8>` buffer to the pool, evicting older entries outside
    /// bucket locks if the count or byte bound is exceeded.
    pub(crate) fn release(&self, vec: Vec<u8>) {
        let cap = vec.capacity();
        if cap == 0 || cap > self.max_bytes || self.max_buffers == 0 {
            drop(vec);
            return;
        }
        self.vecs.push(vec, &self.total_buffers, &self.total_bytes);
        self.evict_to_budget();
    }

    /// Evicts oldest buffers one bucket at a time until both `max_buffers` and
    /// `max_bytes` hold, dropping evicted allocations outside locks.
    #[cold]
    fn evict_to_budget(&self) {
        while self.total_buffers.load(Ordering::Relaxed) > self.max_buffers
            || self.total_bytes.load(Ordering::Relaxed) > self.max_bytes
        {
            let cursor = self.evict_cursor.fetch_add(1, Ordering::Relaxed);
            let start = cursor % NUM_BUCKETS;
            let evicted_any = if cursor & 1 == 0 {
                self.aligned
                    .evict_one(start, &self.total_buffers, &self.total_bytes)
                    .map(drop)
                    .or_else(|| {
                        self.vecs
                            .evict_one(start, &self.total_buffers, &self.total_bytes)
                            .map(drop)
                    })
                    .is_some()
            } else {
                self.vecs
                    .evict_one(start, &self.total_buffers, &self.total_bytes)
                    .map(drop)
                    .or_else(|| {
                        self.aligned
                            .evict_one(start, &self.total_buffers, &self.total_bytes)
                            .map(drop)
                    })
                    .is_some()
            };
            if !evicted_any {
                break;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.total_buffers.load(Ordering::Relaxed)
    }
}

/// RAII handle returning a checked-out stateful [`Decompressor`] to its
/// [`PagePool`] on drop (including early error returns).
pub(super) struct PooledDecompressor<P: Borrow<PagePool>> {
    pool: P,
    decompressor: Option<Decompressor>,
}

impl<P: Borrow<PagePool>> PooledDecompressor<P> {
    /// Returns the pool handle that this decompressor checks back into on drop.
    #[inline]
    pub(super) fn pool(&self) -> &P {
        &self.pool
    }
}

impl<P: Borrow<PagePool>> Deref for PooledDecompressor<P> {
    type Target = Decompressor;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.decompressor
            .as_ref()
            .expect("PooledDecompressor always holds a Decompressor")
    }
}

impl<P: Borrow<PagePool>> DerefMut for PooledDecompressor<P> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.decompressor
            .as_mut()
            .expect("PooledDecompressor always holds a Decompressor")
    }
}

impl<P: Borrow<PagePool>> Drop for PooledDecompressor<P> {
    fn drop(&mut self) {
        if let Some(dec) = self.decompressor.take()
            && matches!(dec.codec(), CompressionCodec::ZSTD | CompressionCodec::GZIP)
        {
            self.pool.borrow().release_decompressor(dec);
        }
    }
}

/// Owner backing a pooled [`Bytes`] page buffer; returns its allocation to
/// [`PagePool`] once the last slice referencing the page drops.
struct PooledOwner<T: PoolItem> {
    buf: T,
    len: usize,
    pool: Weak<PagePool>,
}

impl<T: PoolItem> AsRef<[u8]> for PooledOwner<T> {
    fn as_ref(&self) -> &[u8] {
        self.buf.as_init_bytes(self.len)
    }
}

impl<T: PoolItem> Drop for PooledOwner<T> {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        if buf.cap() == 0 {
            return;
        }
        if let Some(pool) = self.pool.upgrade() {
            buf.release_to(&pool);
        }
    }
}

/// `vec`, all of it, as bytes that return the allocation to `pool` once the
/// last slice of them drops.
pub(crate) fn pooled_bytes(vec: Vec<u8>, pool: &Arc<PagePool>) -> Bytes {
    let len = vec.len();
    Bytes::from_owner(PooledOwner {
        buf: vec,
        len,
        pool: Arc::downgrade(pool),
    })
}

/// Page bytes and the capacity of their decompression allocation, if any.
#[derive(Debug, Clone)]
pub(crate) struct PageBuffer {
    pub(super) bytes: Bytes,
    pub(super) capacity: usize,
    /// True when `bytes` is backed by a [`PooledOwner`], which returns its
    /// allocation to [`PagePool`] automatically on last drop.
    pub(super) pooled: bool,
}

impl PageBuffer {
    pub(crate) fn borrowed(bytes: Bytes) -> Self {
        Self {
            bytes,
            capacity: 0,
            pooled: false,
        }
    }

    pub(crate) fn from_vec(bytes: Vec<u8>) -> Self {
        Self {
            capacity: bytes.capacity(),
            bytes: Bytes::from(bytes),
            pooled: false,
        }
    }

    fn from_pooled_item<T: PoolItem + Send + 'static>(
        buf: T,
        len: usize,
        pool: &Arc<PagePool>,
    ) -> Self {
        let capacity = buf.cap();
        let bytes = Bytes::from_owner(PooledOwner {
            buf,
            len,
            pool: Arc::downgrade(pool),
        });
        Self {
            bytes,
            capacity,
            pooled: true,
        }
    }

    pub(super) fn from_pooled(vec: Vec<u8>, len: usize, pool: &Arc<PagePool>) -> Self {
        debug_assert!(len <= vec.len());
        Self::from_pooled_item(vec, len, pool)
    }

    pub(crate) fn from_pooled_aligned(buf: InitBuf, len: usize, pool: &Arc<PagePool>) -> Self {
        debug_assert!(len <= buf.init_len());
        Self::from_pooled_item(buf, len, pool)
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn bytes(&self) -> Bytes {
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
pub(crate) unsafe trait StableSlice {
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
pub(crate) struct PinnedSlice<T, B = PageBuffer> {
    // Field order is load-bearing: `value` borrows from `owner` and MUST drop
    // before `owner`.
    value: T,
    owner: B,
}

/// Dependent decoders pinned to an owning [`PageBuffer`].
pub(crate) type PinnedPage<T> = PinnedSlice<T, PageBuffer>;

impl<T, B: StableSlice> PinnedSlice<T, B> {
    /// Builds `T` from a `'static` view of `owner` and stores both together so
    /// `T` always drops before `owner`.
    ///
    /// # Safety
    /// `build` must not allow the `&'static [u8]` slice (or any borrow derived
    /// from it) to escape outside the returned `T`.
    pub(crate) unsafe fn try_new<E>(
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
    pub(crate) unsafe fn try_map<U, E>(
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
    pub(crate) fn get_mut(&mut self) -> &mut T {
        &mut self.value
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn get(&self) -> &T {
        &self.value
    }

    #[inline]
    pub(crate) fn owner(&self) -> &B {
        &self.owner
    }

    #[inline]
    pub(crate) fn split_mut(&mut self) -> (&mut T, &B) {
        (&mut self.value, &self.owner)
    }
}
