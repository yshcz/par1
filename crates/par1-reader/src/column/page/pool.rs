//! Reader-scoped page buffer pooling and pinned self-referential handles.
//!
//! Decompressing every page into a fresh `Vec<u8>` triggers repeated allocator
//! churn and page-fault zero-filling. This module layers three small primitives
//! to keep hot page memory aligned and warm:
//!
//! - [`AlignedBuf`]: 64-byte-aligned heap allocation (required for zero-copy
//!   fixed-width `PLAIN` slices and aligned SIMD loads) that tracks an
//!   initialized high-water mark so recycled buffers skip re-zeroing.
//! - [`PagePool`] & [`LocalPageCache`]: a reader-scoped, 22-bucket size-classed
//!   sharded LIFO pool (with headroom rounded and capped below `128 KiB` for
//!   small pages to stay under glibc's `mmap` threshold), fronted by a 2-slot
//!   lock-free per-chunk cache.
//! - [`PageBuffer`], [`PinnedPage`], and [`PinnedSlice`]: ref-counted shared
//!   handles that return buffers to [`PagePool`] on last drop while letting
//!   page/level decoders borrow slices from their own backing buffer safely.

use std::alloc::{Layout, alloc, dealloc};
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use bytes::Bytes;
use par1_compress::Decompressor;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

/// Cache-line alignment for decompressed page buffers (`64` bytes).
///
/// Guarantees alignment for zero-copy fixed-width `PLAIN` slices (`i16`..`u128`,
/// `Int256`) and aligned SIMD loads.
pub(super) const PAGE_ALIGN: usize = 64;

/// Maximum allocation size valid for [`Layout::from_size_align`] with
/// [`PAGE_ALIGN`].
const MAX_ALIGNED_CAP: usize = (isize::MAX as usize) - (PAGE_ALIGN - 1);

/// 64-byte-aligned heap buffer that tracks its initialized high-water length
/// (`0..=cap`) across pool recycling without re-zeroing warm physical pages.
///
/// Zero-capacity buffers use [`NonNull::dangling`] and never call the global
/// allocator or deallocator.
#[derive(Debug)]
pub(in super::super) struct AlignedBuf {
    ptr: NonNull<MaybeUninit<u8>>,
    cap: usize,
    init_len: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its heap allocation with no interior
// mutability; moving or sharing `&AlignedBuf` across threads is identical to
// `Box<[MaybeUninit<u8>]>`.
unsafe impl Send for AlignedBuf {}
// SAFETY: `&AlignedBuf` exposes only immutable metadata and initialized bytes.
unsafe impl Sync for AlignedBuf {}

impl Default for AlignedBuf {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl AlignedBuf {
    /// Creates a zero-capacity buffer without calling the global allocator.
    #[inline]
    pub(in super::super) const fn empty() -> Self {
        Self {
            ptr: NonNull::dangling(),
            cap: 0,
            init_len: 0,
        }
    }

    /// Allocates a 64-byte-aligned buffer with capacity at least `min_cap`
    /// bytes (rounded up to a multiple of `64`). Returns an empty buffer when
    /// `min_cap == 0`.
    pub(in super::super) fn try_with_capacity(min_cap: usize) -> Result<Self> {
        if min_cap == 0 {
            return Ok(Self::empty());
        }
        let cap = min_cap
            .checked_next_multiple_of(PAGE_ALIGN)
            .filter(|&c| c <= MAX_ALIGNED_CAP)
            .ok_or_else(|| {
                ParquetError::General(format!(
                    "cannot allocate an aligned page of {min_cap} bytes: size overflow"
                ))
            })?;
        let layout = Layout::from_size_align(cap, PAGE_ALIGN).map_err(|e| {
            ParquetError::General(format!("invalid layout for {cap}-byte page: {e}"))
        })?;
        // SAFETY: `cap > 0`, `cap` is a multiple of `PAGE_ALIGN`, and
        // `cap <= MAX_ALIGNED_CAP`, so `layout` has non-zero size.
        let raw = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(raw.cast::<MaybeUninit<u8>>()) else {
            return Err(ParquetError::General(format!(
                "cannot allocate an aligned page of {cap} bytes: out of memory"
            )));
        };
        Ok(Self {
            ptr,
            cap,
            init_len: 0,
        })
    }

    /// Total allocated capacity in bytes (always a multiple of `64` or `0`).
    #[inline]
    pub(in super::super) const fn capacity(&self) -> usize {
        self.cap
    }

    /// High-water length of the prefix `[0..init_len)` proven initialized.
    #[inline]
    pub(in super::super) const fn init_len(&self) -> usize {
        self.init_len
    }

    /// Raw pointer to the 64-byte-aligned base of the buffer.
    #[cfg(test)]
    #[inline]
    pub(in super::super) const fn as_ptr(&self) -> *const MaybeUninit<u8> {
        self.ptr.as_ptr()
    }

    /// Immutable slice over initialized prefix `[0..len)`.
    ///
    /// # Panics
    /// Panics if `len > self.init_len()`.
    #[inline]
    pub(in super::super) fn as_init_slice(&self, len: usize) -> &[u8] {
        assert!(
            len <= self.init_len,
            "requested initialized slice {len} exceeds init_len {}",
            self.init_len
        );
        if len == 0 {
            return &[];
        }
        // SAFETY: `len <= self.init_len <= self.cap`, so `[0..len)` is within
        // the allocation and strictly initialized.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast::<u8>(), len) }
    }

    /// Mutable uninitialized view over `[0..len)`.
    ///
    /// # Panics
    /// Panics if `len > self.capacity()`.
    #[inline]
    pub(in super::super) fn spare_uninit_mut(&mut self, len: usize) -> &mut [MaybeUninit<u8>] {
        assert!(
            len <= self.cap,
            "requested uninit slice {len} exceeds capacity {}",
            self.cap
        );
        if len == 0 {
            return &mut [];
        }
        // SAFETY: `len <= self.cap` and `&mut self` grants unique access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len) }
    }

    /// Records that the first `n` bytes are initialized (`n <= self.capacity()`).
    ///
    /// # Safety
    /// Every byte in `[0..n)` must be initialized.
    #[inline]
    pub(in super::super) unsafe fn set_init_len(&mut self, n: usize) {
        debug_assert!(n <= self.cap);
        self.init_len = n;
    }

    /// Copies `prefix` into `[0..prefix.len())`, advancing `init_len` if needed.
    ///
    /// # Panics
    /// Panics if `prefix.len() > self.capacity()`.
    #[inline]
    pub(in super::super) fn write_prefix(&mut self, prefix: &[u8]) {
        assert!(
            prefix.len() <= self.cap,
            "prefix of {} bytes exceeds capacity {}",
            prefix.len(),
            self.cap
        );
        if !prefix.is_empty() {
            // SAFETY: `prefix.len() <= self.cap`, `&mut self` guarantees
            // non-overlapping access with `prefix`.
            unsafe {
                ptr::copy_nonoverlapping(
                    prefix.as_ptr(),
                    self.ptr.as_ptr().cast::<u8>(),
                    prefix.len(),
                );
            }
            self.init_len = self.init_len.max(prefix.len());
        }
    }

    /// Zero-fills `[self.init_len .. len)` when `self.init_len < len`.
    #[cfg(test)]
    #[inline]
    pub(in super::super) fn zero_fill_to(&mut self, len: usize) {
        assert!(
            len <= self.cap,
            "zero_fill_to({len}) exceeds capacity {}",
            self.cap
        );
        if self.init_len < len {
            let start = self.init_len;
            // SAFETY: `start < len <= self.cap` and `&mut self` grants unique access.
            unsafe {
                ptr::write_bytes(self.ptr.as_ptr().add(start).cast::<u8>(), 0, len - start);
            }
            self.init_len = len;
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if self.cap == 0 {
            return;
        }
        let layout =
            Layout::from_size_align(self.cap, PAGE_ALIGN).expect("AlignedBuf layout invariant");
        // SAFETY: `self.ptr` was allocated with `layout` (`self.cap > 0`) and
        // is uniquely owned by `self`.
        unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), layout) };
    }
}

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

trait PoolItem {
    fn cap(&self) -> usize;
}

impl PoolItem for AlignedBuf {
    #[inline]
    fn cap(&self) -> usize {
        self.capacity()
    }
}

impl PoolItem for Vec<u8> {
    #[inline]
    fn cap(&self) -> usize {
        self.capacity()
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
                drop(slot);
                total_buffers.fetch_sub(1, Ordering::Relaxed);
                total_bytes.fetch_sub(cap, Ordering::Relaxed);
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
        if was_empty {
            self.non_empty_mask.fetch_or(1u32 << b, Ordering::Release);
        }
        drop(slot);
        total_buffers.fetch_add(1, Ordering::Relaxed);
        total_bytes.fetch_add(cap, Ordering::Relaxed);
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
            drop(slot);
            total_buffers.fetch_sub(1, Ordering::Relaxed);
            total_bytes.fetch_sub(cap, Ordering::Relaxed);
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
/// contending on a single mutex. Returned [`AlignedBuf`]s preserve both
/// 64-byte alignment and their initialized high-water length (`init_len`) so
/// subsequent pages avoid OS first-touch faults and codec zero-fill.
#[derive(Debug)]
pub(crate) struct PagePool {
    aligned: ShardedBuckets<AlignedBuf>,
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
    pub(super) fn acquire_decompressor(
        &self,
        codec: CompressionCodec,
    ) -> Result<Option<Decompressor>> {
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
    pub(super) fn release_decompressor(&self, dec: Decompressor) {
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

    /// Checks out a [`Decompressor`] for a compressed `codec` wrapped in an
    /// RAII guard that returns stateful codecs to this pool on drop.
    pub(super) fn checkout_decompressor(
        &self,
        codec: CompressionCodec,
    ) -> Result<PooledDecompressor<'_>> {
        let dec = self.acquire_decompressor(codec)?.ok_or_else(|| {
            ParquetError::General("expected a compressed codec for decompression".to_string())
        })?;
        let pool = matches!(codec, CompressionCodec::ZSTD | CompressionCodec::GZIP).then_some(self);
        Ok(PooledDecompressor {
            pool,
            decompressor: Some(dec),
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

    /// Allocation capacity for a fresh pooled [`AlignedBuf`] serving a page of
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
    pub(super) fn acquire_aligned(&self, len: usize) -> Option<AlignedBuf> {
        self.acquire_aligned_within(len, Self::max_fit_capacity(len))
    }

    /// Takes a tight-fitting pooled 64-byte-aligned buffer whose capacity is in
    /// `[len, max_cap]`.
    pub(super) fn acquire_aligned_within(&self, len: usize, max_cap: usize) -> Option<AlignedBuf> {
        self.aligned
            .acquire_within(len, max_cap, &self.total_buffers, &self.total_bytes)
    }

    /// Returns a 64-byte-aligned buffer to the pool, evicting older entries
    /// outside bucket locks if the count or byte bound is exceeded.
    pub(super) fn release_aligned(&self, buf: AlignedBuf) {
        let cap = buf.capacity();
        if cap == 0 || cap > self.max_bytes || self.max_buffers == 0 {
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
    pub(in super::super) fn acquire_within(&self, len: usize, max_cap: usize) -> Option<Vec<u8>> {
        self.vecs
            .acquire_within(len, max_cap, &self.total_buffers, &self.total_bytes)
    }

    /// Returns a `Vec<u8>` buffer to the pool, evicting older entries outside
    /// bucket locks if the count or byte bound is exceeded.
    pub(in super::super) fn release(&self, vec: Vec<u8>) {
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
    pub(in super::super) fn total_bytes(&self) -> usize {
        self.total_bytes.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(in super::super) fn len(&self) -> usize {
        self.total_buffers.load(Ordering::Relaxed)
    }
}

/// RAII handle returning a checked-out stateful [`Decompressor`] to its
/// [`PagePool`] on drop (including early error returns).
pub(super) struct PooledDecompressor<'a> {
    pool: Option<&'a PagePool>,
    decompressor: Option<Decompressor>,
}

impl PooledDecompressor<'_> {
    /// Consumes the guard and transfers ownership of the [`Decompressor`] to
    /// the caller, which becomes responsible for returning it via
    /// [`PagePool::release_decompressor`].
    #[inline]
    pub(super) fn into_inner(mut self) -> Decompressor {
        self.pool = None;
        self.decompressor
            .take()
            .expect("PooledDecompressor always holds a Decompressor")
    }
}

impl Deref for PooledDecompressor<'_> {
    type Target = Decompressor;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.decompressor
            .as_ref()
            .expect("PooledDecompressor always holds a Decompressor")
    }
}

impl DerefMut for PooledDecompressor<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.decompressor
            .as_mut()
            .expect("PooledDecompressor always holds a Decompressor")
    }
}

impl Drop for PooledDecompressor<'_> {
    fn drop(&mut self) {
        if let (Some(pool), Some(dec)) = (self.pool, self.decompressor.take()) {
            pool.release_decompressor(dec);
        }
    }
}

/// Small unsynchronized LIFO cache of 64-byte-aligned buffers owned by one
/// [`super::Pages`] cursor and backed by the shared [`PagePool`].
///
/// Avoids all mutex and atomic operations when a single column recycles its
/// own unshared buffers in place, flushing any retained buffers back to the
/// shared pool on drop.
#[derive(Debug, Default)]
pub(super) struct LocalPageCache {
    slots: [Option<AlignedBuf>; 2],
}

impl LocalPageCache {
    /// Takes the tightest-fitting cached aligned buffer with `len <= cap <= max_cap`.
    #[inline]
    pub(super) fn acquire_within(&mut self, len: usize, max_cap: usize) -> Option<AlignedBuf> {
        if len == 0 || max_cap < len {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(buf) = slot {
                let cap = buf.capacity();
                if cap >= len && cap <= max_cap && best.is_none_or(|(_, best_cap)| cap < best_cap) {
                    best = Some((idx, cap));
                }
            }
        }
        let (idx, _) = best?;
        self.slots[idx].take()
    }

    /// Parks `buf` in a local slot (pushing the oldest evicted local buffer to
    /// `pool` if both slots are occupied).
    #[inline]
    pub(super) fn release(&mut self, buf: AlignedBuf, pool: &PagePool) {
        if buf.capacity() == 0 {
            return;
        }
        if self.slots[0].is_none() {
            self.slots[0] = Some(buf);
        } else if self.slots[1].is_none() {
            self.slots[1] = Some(buf);
        } else {
            let newest_prev = self.slots[1].replace(buf).expect("occupied");
            let older = self.slots[0].replace(newest_prev);
            if let Some(evicted) = older {
                pool.release_aligned(evicted);
            }
        }
    }

    /// Flushes any locally cached buffers back into `pool`.
    pub(super) fn drain_into(&mut self, pool: &PagePool) {
        for slot in &mut self.slots {
            if let Some(buf) = slot.take() {
                pool.release_aligned(buf);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn total_bytes(&self) -> usize {
        self.slots
            .iter()
            .filter_map(|s| s.as_ref().map(AlignedBuf::capacity))
            .sum()
    }
}

/// Owner backing a pooled [`Bytes`] page buffer backed by a `Vec<u8>`; returns
/// its `Vec<u8>` to [`PagePool`] once the last slice referencing the page drops.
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

/// Owner backing a pooled 64-byte-aligned [`Bytes`] page buffer; returns its
/// [`AlignedBuf`] to [`PagePool`] once the last slice referencing the page drops.
struct PooledAlignedPage {
    buf: AlignedBuf,
    len: usize,
    pool: Weak<PagePool>,
}

impl AsRef<[u8]> for PooledAlignedPage {
    fn as_ref(&self) -> &[u8] {
        self.buf.as_init_slice(self.len)
    }
}

impl Drop for PooledAlignedPage {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        if buf.capacity() == 0 {
            return;
        }
        if let Some(pool) = self.pool.upgrade() {
            pool.release_aligned(buf);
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
    /// True when `bytes` is backed by a pooled owner (`PooledPage` /
    /// `PooledAlignedPage`), which returns its allocation to [`PagePool`]
    /// automatically on last drop.
    pub(super) pooled: bool,
}

impl PageBuffer {
    pub(in super::super) fn borrowed(bytes: Bytes) -> Self {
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

    pub(in super::super) fn from_pooled_aligned(
        buf: AlignedBuf,
        len: usize,
        pool: &Arc<PagePool>,
    ) -> Self {
        debug_assert!(len <= buf.init_len());
        let capacity = buf.capacity();
        let bytes = Bytes::from_owner(PooledAlignedPage {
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

    #[inline]
    pub(in super::super) fn owner(&self) -> &B {
        &self.owner
    }

    #[inline]
    pub(in super::super) fn split_mut(&mut self) -> (&mut T, &B) {
        (&mut self.value, &self.owner)
    }
}
