//! Immutable contiguous buffers that defer reference counting until shared.
//!
//! A [`RawBuf`] created from a `Vec<T>` initially owns that memory directly,
//! without allocating a reference count. It only moves ownership into a shared
//! [`Arc`](std::sync::Arc) (via [`OnceLock`](std::sync::OnceLock)) if the buffer is cloned, sliced, or asked for an
//! [`AllocId`]. Converting between [`RawBuf`] and typed [`IrBuf<T>`] neither
//! copies bytes nor triggers sharing.
//!
//! To wrap memory owned elsewhere (such as `arrow_buffer::Buffer`) without
//! copying, implement the unsafe [`BufOwner`] trait. `bytes::Bytes` is stored
//! directly without an extra `Arc` wrapper while retaining a stable [`AllocId`].
//! If a `Vec`-backed buffer has a single owner, you can reclaim its memory
//! either as a `Vec<T>` with [`RawBuf::try_into_vec`] or as a reusable
//! [`InitBuf`] with [`RawBuf::try_into_init_buf`] for pooling in a [`BufPool`].
//!
//! For decoders and compaction kernels, this module also provides checked
//! spare-capacity and stack scratch writers ([`with_spare`], [`SpareSlice`],
//! [`StackBuf`], [`SliceBatch`]) alongside fixed-width bitmask compaction
//! helpers ([`compact_bytes_in_place`], [`compact_bytes_into`]).
//!
//! # Example
//!
//! ```
//! use par1_ir::buffer::{BufPool, IrBuf, RawBuf};
//!
//! let bytes = RawBuf::from_vec(b"parquet".to_vec());
//! let part = bytes.try_slice(0..3)?;
//! assert_eq!(part.as_bytes(), b"par");
//! assert_eq!(part.alloc_id(), bytes.alloc_id());
//!
//! let typed: IrBuf<i32> = RawBuf::from_vec(vec![10_i32, 20, 30]).try_into_typed()?;
//! assert_eq!(typed.as_slice(), &[10, 20, 30]);
//!
//! let mut pool = BufPool::new();
//! assert!(pool.try_recycle(0, typed.into_raw()));
//! let spare: Vec<i32> = pool.take_vec(0);
//! assert!(spare.is_empty() && spare.capacity() >= 3);
//! # Ok::<(), par1_ir::IrError>(())
//! ```

use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;

use crate::error::{IrError, Result};
use crate::scalar::Scalar;

mod compact;
mod layout;
mod raw;
mod spare;

pub(crate) use compact::extend_compacted;
pub use compact::{compact_bytes_in_place, compact_bytes_into};
pub use layout::MAX_BUF_ALIGN;
pub(crate) use layout::MAX_BUF_ALIGN_LOG2;
use layout::max_cap_for_align;
pub use raw::{BufOwner, InitBuf, IrBuf, RawBuf};
pub use spare::{SliceBatch, SpareSlice, StackBuf, with_spare};

impl<T: Copy, const N: usize> Default for StackBuf<T, N> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy, const N: usize> StackBuf<T, N> {
    /// Whether no entries are currently stored.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<const MIN_INLINE: usize, const N: usize> Default for SliceBatch<'_, MIN_INLINE, N> {
    #[inline(always)]
    fn default() -> Self {
        Self::new()
    }
}

impl<const MIN_INLINE: usize, const N: usize> SliceBatch<'_, MIN_INLINE, N> {
    /// Whether no slices have been pushed.
    #[inline(always)]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T: Copy> SpareSlice<'_, T> {
    /// Writes one element per entry in `items` directly into spare capacity,
    /// checking capacity once up front and advancing the cursor only after all
    /// `items.len()` slots are initialized.
    ///
    /// # Panics
    ///
    /// Panics if `items.len()` exceeds the remaining reserved spare capacity.
    #[inline(always)]
    pub fn write_mapped<U>(&mut self, items: &[U], mut f: impl FnMut(&U) -> T) {
        let Ok(()) =
            self.try_write_mapped(items, |item| Ok::<T, std::convert::Infallible>(f(item)));
    }
}

/// Default maximum byte capacity retained per slot inside [`BufPool`].
pub const DEFAULT_POOL_SLOT_CAP_BYTES: usize = 8 * 1024 * 1024;

fn next_id(counter: &AtomicU64, label: &str) -> u64 {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current
            .checked_add(1)
            .unwrap_or_else(|| panic!("{label} identity space exhausted"));
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(prev) => return prev,
            Err(observed) => current = observed,
        }
    }
}

/// A stable identity of one allocation.
///
/// Identities are generated lazily when an inline buffer is promoted, or when
/// an external buffer is wrapped. An adapter can issue one with [`Self::fresh`]
/// and reuse it for windows of the same allocation. Identity alone is not proof
/// of pointer provenance, ownership, or bounds: adapters must check those
/// independently before unchecked access.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AllocId(u64);

static NEXT_ALLOC_ID: AtomicU64 = AtomicU64::new(1);

impl AllocId {
    /// Issues a fresh allocation identity, for native buffers or adapters.
    ///
    /// Panics if the identity space is exhausted; identities are not recycled.
    #[must_use]
    pub fn fresh() -> Self {
        Self(next_id(&NEXT_ALLOC_ID, "allocation"))
    }
}

impl fmt::Display for AllocId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl RawBuf {
    /// Whether this buffer contains zero bytes.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the subrange `range` in O(1), sharing the backing allocation.
    ///
    /// # Panics
    ///
    /// Panics if `range` is out of bounds; use [`Self::try_slice`] to receive
    /// an error instead.
    #[must_use]
    pub fn slice(&self, range: Range<usize>) -> Self {
        self.try_slice(range).expect("buffer slice is past the end")
    }
}

impl Default for RawBuf {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl AsRef<[u8]> for RawBuf {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl From<Vec<u8>> for RawBuf {
    #[inline]
    fn from(vec: Vec<u8>) -> Self {
        Self::from_vec(vec)
    }
}

impl fmt::Debug for RawBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawBuf")
            .field("byte_len", &self.len())
            .field("shared", &self.is_shared())
            .finish_non_exhaustive()
    }
}

impl Default for InitBuf {
    #[inline]
    fn default() -> Self {
        Self::empty()
    }
}

impl InitBuf {
    /// Creates a zero-capacity, byte-aligned buffer without allocating.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self::empty_aligned(1)
    }

    /// Allocates a byte-aligned buffer with capacity at least `min_cap`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] if the size overflows or
    /// allocation fails.
    #[inline]
    pub fn try_with_capacity(min_cap: usize) -> Result<Self> {
        Self::try_with_capacity_aligned(min_cap, 1)
    }

    /// Ensures capacity for at least `additional` more bytes past
    /// [`Self::len`], growing geometrically while preserving `[0..init_len())`
    /// and the buffer's alignment (suitable for unbounded codecs).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] on overflow or allocation failure.
    pub fn try_reserve(&mut self, additional: usize) -> Result<()> {
        let max_cap = max_cap_for_align(self.alignment());
        let need = self
            .len()
            .checked_add(additional)
            .ok_or_else(|| IrError::count("init buffer bytes", additional, max_cap))?;
        self.grow_to(need, false)
    }

    /// Ensures capacity for at least `additional` more bytes past
    /// [`Self::len`] without extra exponential doubling (still rounded up to
    /// [`Self::alignment`]).
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] on overflow or allocation failure.
    pub fn try_reserve_exact(&mut self, additional: usize) -> Result<()> {
        let max_cap = max_cap_for_align(self.alignment());
        let need = self
            .len()
            .checked_add(additional)
            .ok_or_else(|| IrError::count("init buffer bytes", additional, max_cap))?;
        self.grow_to(need, true)
    }

    /// Whether the logical byte length is zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Immutable slice over the logical prefix `[0..self.len())`.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.as_init_slice(self.len())
    }
}

impl fmt::Debug for InitBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InitBuf")
            .field("len", &self.len())
            .field("init_len", &self.init_len())
            .field("cap", &self.capacity())
            .field("align", &self.alignment())
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum PoolSlot {
    Primary = 0,
    Data = 1,
    Validity = 2,
    ViewSlab = 3,
}

impl PoolSlot {
    const COUNT: usize = 4;

    #[inline]
    const fn index(self, column: usize) -> Option<usize> {
        match column.checked_mul(Self::COUNT) {
            Some(base) => base.checked_add(self as usize),
            None => None,
        }
    }
}

/// Per-slot pool of [`InitBuf`] allocations reused across batches.
///
/// Each slot holds at most one spare allocation whose byte capacity is within
/// `max_slot_bytes`. Returning a lower-aligned allocation never evicts a
/// higher-aligned cached buffer in the same slot.
#[derive(Debug)]
pub struct BufPool {
    slots: Vec<Option<InitBuf>>,
    max_slot_bytes: usize,
}

impl BufPool {
    /// Creates an empty pool with [`DEFAULT_POOL_SLOT_CAP_BYTES`] per slot.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self::with_max_slot_bytes(DEFAULT_POOL_SLOT_CAP_BYTES)
    }

    /// Creates an empty pool retaining at most `max_slot_bytes` per slot.
    #[inline]
    #[must_use]
    pub const fn with_max_slot_bytes(max_slot_bytes: usize) -> Self {
        Self {
            slots: Vec::new(),
            max_slot_bytes,
        }
    }

    /// Maximum byte capacity retained in a single slot.
    #[inline]
    #[must_use]
    pub const fn max_slot_bytes(&self) -> usize {
        self.max_slot_bytes
    }

    /// Stores `buf` in `slot` if its capacity is non-zero, fits within the slot
    /// cap, and has alignment at least as strict as any buffer already cached
    /// in `slot`. Returns `true` if `buf` was retained.
    ///
    /// # Panics
    ///
    /// Panics if `slot == usize::MAX`.
    pub fn put(&mut self, slot: usize, mut buf: InitBuf) -> bool {
        if buf.capacity() == 0 || buf.capacity() > self.max_slot_bytes {
            return false;
        }
        buf.clear();
        if slot >= self.slots.len() {
            let new_len = slot.checked_add(1).expect("buffer pool slot overflow");
            self.slots.resize_with(new_len, || None);
        }
        if let Some(existing) = &self.slots[slot]
            && buf.alignment() < existing.alignment()
        {
            return false;
        }
        self.slots[slot] = Some(buf);
        true
    }

    /// Attempts to reclaim `raw` via [`RawBuf::try_into_init_buf`] and place it
    /// in `slot`. Returns `true` if the buffer was retained.
    pub fn try_recycle(&mut self, slot: usize, raw: RawBuf) -> bool {
        let Ok(spare) = raw.try_into_init_buf() else {
            return false;
        };
        self.put(slot, spare)
    }

    #[inline]
    pub(crate) fn try_recycle_slot(&mut self, column: usize, slot: PoolSlot, raw: RawBuf) -> bool {
        slot.index(column)
            .is_some_and(|idx| self.try_recycle(idx, raw))
    }

    /// Returns a typed slot handle scoped to top-level `column`.
    #[inline]
    #[must_use]
    pub fn column_mut(&mut self, column: usize) -> ColumnPool<'_> {
        ColumnPool { pool: self, column }
    }

    /// Removes and returns the spare allocation in `slot`, if present.
    #[inline]
    pub fn take(&mut self, slot: usize) -> Option<InitBuf> {
        self.slots.get_mut(slot)?.take()
    }

    /// Leases a cleared `Vec<T>` from `slot`, returning an empty `Vec::new()`
    /// if the slot is empty or holds an allocation with a different layout.
    pub fn take_vec<T: Scalar>(&mut self, slot: usize) -> Vec<T> {
        let Some(spare) = self.take(slot) else {
            return Vec::new();
        };
        match spare.into_cleared_vec::<T>() {
            Ok(vec) => vec,
            Err(spare) => {
                self.slots[slot] = Some(spare);
                Vec::new()
            }
        }
    }

    /// Drops every cached spare allocation.
    pub fn clear(&mut self) {
        self.slots.clear();
    }
}

impl Default for BufPool {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Typed buffer-pool view scoped to a single top-level column inside a
/// [`BufPool`].
///
/// Obtained from [`BufPool::column_mut`], each `ColumnPool` manages four
/// dedicated reuse slots for that column: primary values/offsets/views
/// (`take_primary` / `put_primary`), variable-width byte payloads (`take_data`
/// / `put_data`), validity bitmaps (`take_validity` / `put_validity`), and
/// variadic view slabs (`take_view_slab` / `put_view_slab`). Pair with
/// [`BufPool::recycle_batch`] to return uniquely owned allocations from
/// completed batches back to these slots.
#[derive(Debug)]
pub struct ColumnPool<'a> {
    pool: &'a mut BufPool,
    column: usize,
}

impl ColumnPool<'_> {
    #[inline]
    fn take_slot_vec<T: Scalar>(&mut self, slot: PoolSlot) -> Vec<T> {
        let Some(idx) = slot.index(self.column) else {
            return Vec::new();
        };
        self.pool.take_vec(idx)
    }

    #[inline]
    fn put_slot_vec<T: Scalar>(&mut self, slot: PoolSlot, vec: Vec<T>) -> bool {
        let Some(idx) = slot.index(self.column) else {
            return false;
        };
        let Some(buf) = InitBuf::from_vec(vec) else {
            return false;
        };
        self.pool.put(idx, buf)
    }

    /// Leases a cleared primary buffer (values, offsets, or byte views).
    #[inline]
    #[must_use]
    pub fn take_primary<T: Scalar>(&mut self) -> Vec<T> {
        self.take_slot_vec(PoolSlot::Primary)
    }

    /// Leases a cleared variable-width byte payload buffer.
    #[inline]
    #[must_use]
    pub fn take_data(&mut self) -> Vec<u8> {
        self.take_slot_vec(PoolSlot::Data)
    }

    /// Leases a cleared validity bitmap buffer.
    #[inline]
    #[must_use]
    pub fn take_validity(&mut self) -> Vec<u8> {
        self.take_slot_vec(PoolSlot::Validity)
    }

    /// Leases a cleared variadic byte-view slab buffer.
    #[inline]
    #[must_use]
    pub fn take_view_slab(&mut self) -> Vec<u8> {
        self.take_slot_vec(PoolSlot::ViewSlab)
    }

    /// Returns a primary buffer (values, offsets, or byte views) to this
    /// column's pool slot.
    #[inline]
    pub fn put_primary<T: Scalar>(&mut self, vec: Vec<T>) -> bool {
        self.put_slot_vec(PoolSlot::Primary, vec)
    }

    /// Returns a variable-width byte payload buffer to this column's pool slot.
    #[inline]
    pub fn put_data(&mut self, vec: Vec<u8>) -> bool {
        self.put_slot_vec(PoolSlot::Data, vec)
    }

    /// Returns a validity bitmap buffer to this column's pool slot.
    #[inline]
    pub fn put_validity(&mut self, vec: Vec<u8>) -> bool {
        self.put_slot_vec(PoolSlot::Validity, vec)
    }

    /// Returns a variadic byte-view slab buffer to this column's pool slot.
    #[inline]
    pub fn put_view_slab(&mut self, vec: Vec<u8>) -> bool {
        self.put_slot_vec(PoolSlot::ViewSlab, vec)
    }
}

impl<T: Scalar> IrBuf<T> {
    /// Validates `raw`'s alignment and byte stride for `T` without copying.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] when `raw` is non-empty and not
    /// properly aligned or sized for `T`.
    #[inline]
    pub fn from_raw(raw: RawBuf) -> Result<Self> {
        raw.try_into_typed()
    }

    /// Number of elements in this buffer.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.as_raw().len() / size_of::<T>()
    }

    /// Whether this buffer has no elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.as_raw().len() == 0
    }

    /// The identity of the backing allocation, shared across all clones and
    /// slices. Promotes an inline buffer on first call.
    #[inline]
    #[must_use]
    pub fn alloc_id(&self) -> AllocId {
        self.as_raw().alloc_id()
    }

    /// Coordinates of this byte window relative to the backing allocation, or
    /// `None` if the owner's reported coordinates would overflow.
    #[inline]
    #[must_use]
    pub fn allocation_range(&self) -> Option<Range<usize>> {
        self.as_raw().allocation_range()
    }

    /// Estimated bytes retained by the backing allocation, without promoting an
    /// unshared buffer.
    #[inline]
    #[must_use]
    pub fn allocation_size(&self) -> usize {
        self.as_raw().allocation_size()
    }

    /// The byte window as a `bytes::Bytes` when backed by `bytes::Bytes`.
    #[inline]
    #[must_use]
    pub fn as_bytes_if_bytes(&self) -> Option<Bytes> {
        self.as_raw().as_bytes_if_bytes()
    }

    /// The full underlying `bytes::Bytes` view of this buffer's owner without
    /// slicing to this window, when backed by `bytes::Bytes`.
    #[inline]
    #[must_use]
    pub fn owner_bytes_if_bytes(&self) -> Option<Bytes> {
        self.as_raw().owner_bytes_if_bytes()
    }

    /// Consumes this buffer as an `IrBuf<u8>` without copying or promoting.
    #[inline]
    #[must_use]
    pub fn into_byte_buf(self) -> IrBuf<u8> {
        self.into_raw()
            .try_into_typed()
            .expect("u8 bytes are always aligned")
    }
}

struct DropVecOwner<F: FnOnce(Vec<u8>) + Send + 'static> {
    vec: Vec<u8>,
    on_drop: Option<F>,
}

impl<F: FnOnce(Vec<u8>) + Send + 'static> AsRef<[u8]> for DropVecOwner<F> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        &self.vec
    }
}

impl<F: FnOnce(Vec<u8>) + Send + 'static> Drop for DropVecOwner<F> {
    #[inline]
    fn drop(&mut self) {
        if let Some(f) = self.on_drop.take() {
            f(std::mem::take(&mut self.vec));
        }
    }
}

impl IrBuf<u8> {
    /// A byte buffer over `owner` stored in a single shared control block.
    #[must_use]
    pub fn from_owner<O: BufOwner>(owner: O) -> Self {
        RawBuf::from_owner(owner)
            .try_into_typed()
            .expect("u8 bytes are always aligned")
    }

    /// Wraps `vec` as an immutable byte buffer backed by [`Bytes`] whose
    /// underlying `Vec<u8>` is passed to `on_drop` once the last clone drops.
    #[must_use]
    pub fn from_vec_with_drop<F>(vec: Vec<u8>, on_drop: F) -> Self
    where
        F: FnOnce(Vec<u8>) + Send + 'static,
    {
        Self::from(Bytes::from_owner(DropVecOwner {
            vec,
            on_drop: Some(on_drop),
        }))
    }

    /// Borrows the raw bytes.
    #[inline]
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.as_raw().as_bytes()
    }

    /// The byte offset in the owner's view where this window begins.
    #[inline]
    #[must_use]
    pub fn offset(&self) -> usize {
        self.as_raw().offset()
    }

    /// The byte subrange `range` of this buffer, in O(1).
    ///
    /// # Panics
    ///
    /// Panics if the range is past the end; [`Self::try_slice`] returns an
    /// error instead.
    #[must_use]
    pub fn slice(&self, range: Range<usize>) -> Self {
        self.as_raw()
            .slice(range)
            .try_into_typed()
            .expect("u8 bytes are always aligned")
    }

    /// [`Self::slice`] that reports an invalid or out-of-bounds range.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if `range` is inverted, or
    /// [`crate::IrErrorKind::RowRange`] if it extends past `self.len()`.
    pub fn try_slice(&self, range: Range<usize>) -> Result<Self> {
        self.as_raw()
            .try_slice(range)
            .map(|raw| raw.try_into_typed().expect("u8 bytes are always aligned"))
    }

    /// Reinterprets these bytes as typed scalars without copying or promoting.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if a non-empty buffer is
    /// misaligned for `T` or its byte length is not a multiple of
    /// `size_of::<T>()`.
    #[inline]
    pub fn try_cast<T: Scalar>(self) -> Result<IrBuf<T>> {
        self.into_raw().try_into_typed()
    }
}

impl<T: Scalar> From<Vec<T>> for IrBuf<T> {
    #[inline]
    fn from(vec: Vec<T>) -> Self {
        Self::from_vec(vec)
    }
}

impl From<RawBuf> for IrBuf<u8> {
    #[inline]
    fn from(raw: RawBuf) -> Self {
        raw.try_into_typed().expect("u8 bytes are always aligned")
    }
}

impl From<IrBuf<u8>> for RawBuf {
    #[inline]
    fn from(buf: IrBuf<u8>) -> Self {
        buf.into_raw()
    }
}

impl From<Bytes> for IrBuf<u8> {
    #[inline]
    fn from(bytes: Bytes) -> Self {
        RawBuf::from(bytes)
            .try_into_typed()
            .expect("u8 bytes are always aligned")
    }
}

impl From<&'static [u8]> for IrBuf<u8> {
    #[inline]
    fn from(bytes: &'static [u8]) -> Self {
        RawBuf::from(bytes)
            .try_into_typed()
            .expect("u8 bytes are always aligned")
    }
}

impl AsRef<[u8]> for IrBuf<u8> {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

impl<T: Scalar + fmt::Debug> fmt::Debug for IrBuf<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrBuf")
            .field("len", &self.len())
            .field("shared", &self.as_raw().is_shared())
            .finish_non_exhaustive()
    }
}

/// Monotonic unique identity assigned to each shared dictionary table.
///
/// Identities are never recycled, so dictionary caches and fast-path joins can
/// compare `DictId` values without pointer-reuse hazards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DictId(u64);

static NEXT_DICT_ID: AtomicU64 = AtomicU64::new(1);

impl DictId {
    /// Issues a fresh monotonic dictionary identity.
    ///
    /// Panics if the 64-bit identity space is exhausted.
    #[must_use]
    pub fn fresh() -> Self {
        Self(next_id(&NEXT_DICT_ID, "dictionary"))
    }
}

impl fmt::Display for DictId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
#[expect(unsafe_code, reason = "implements test BufOwner fixtures")]
mod tests {
    use std::ptr;
    use std::sync::Arc;
    use std::sync::Barrier;
    use std::thread;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn buffers_are_transparent_and_send_sync() {
        assert_eq!(size_of::<IrBuf<u8>>(), size_of::<RawBuf>());
        assert_eq!(size_of::<IrBuf<i64>>(), size_of::<RawBuf>());
        assert_send_sync::<RawBuf>();
        assert_send_sync::<InitBuf>();
        assert_send_sync::<BufPool>();
        assert_send_sync::<IrBuf<u8>>();
        assert_send_sync::<IrBuf<i64>>();
        assert_send_sync::<AllocId>();
        assert_send_sync::<DictId>();
    }

    #[test]
    fn vec_buffers_slice_without_copying() {
        assert_eq!(IrBuf::from_vec(vec![0, 1]).slice(1..2).as_ref(), &[1]);
        let buffer = IrBuf::from(vec![1u8, 2, 3, 4, 5]);
        assert_eq!(buffer.bytes(), [1, 2, 3, 4, 5]);
        assert_eq!(buffer.len(), 5);
        assert_eq!(buffer.offset(), 0);
        let slice = buffer.slice(1..4);
        assert_eq!(slice.bytes(), [2, 3, 4]);
        assert_eq!(slice.len(), 3);
        assert_eq!(slice.offset(), 1);
        assert_eq!(slice.alloc_id(), buffer.alloc_id());
        assert_eq!(slice.clone().alloc_id(), buffer.alloc_id());
        assert_eq!(buffer.as_bytes_if_bytes(), None);
        assert!(buffer.try_slice(4..6).is_err());
        assert!(buffer.try_slice(Range { start: 3, end: 2 }).is_err());
        assert!(buffer.slice(5..5).is_empty());
        assert!(IrBuf::<u8>::empty().is_empty());
    }

    #[test]
    fn bytes_buffers_become_bytes_without_copying() {
        let bytes = Bytes::from_static(b"abcdefgh");
        let buffer = IrBuf::from(bytes);
        let slice = buffer.slice(2..5);
        let got = slice.as_bytes_if_bytes().unwrap();
        assert_eq!(got, Bytes::from_static(b"cde"));
        assert_eq!(IrBuf::from_vec(vec![1]).as_bytes_if_bytes(), None);

        let returned = Arc::new(std::sync::Mutex::new(None::<Vec<u8>>));
        let slot = Arc::clone(&returned);
        let mut backing = Vec::with_capacity(64);
        backing.extend_from_slice(b"pooled-bytes");
        let ptr = backing.as_ptr();
        let buf = IrBuf::from_vec_with_drop(backing, move |vec| {
            *slot.lock().unwrap() = Some(vec);
        });
        assert_eq!(buf.bytes(), b"pooled-bytes");
        assert!(std::ptr::eq(buf.bytes().as_ptr(), ptr));
        let b = buf.as_bytes_if_bytes().unwrap();
        assert_eq!(&b[..], b"pooled-bytes");
        drop(buf);
        assert!(returned.lock().unwrap().is_none());
        drop(b);
        let reclaimed = returned.lock().unwrap().take().unwrap();
        assert!(std::ptr::eq(reclaimed.as_ptr(), ptr));
        assert_eq!(reclaimed.capacity(), 64);
    }

    #[test]
    fn raw_buf_from_bytes_avoids_extra_arc_and_keeps_alloc_id() {
        struct Owner(Arc<Vec<u8>>);
        impl AsRef<[u8]> for Owner {
            fn as_ref(&self) -> &[u8] {
                &self.0
            }
        }

        let backing = Arc::new(b"0123456789abcdef".to_vec());
        let bytes = Bytes::from_owner(Owner(Arc::clone(&backing)));
        assert_eq!(Arc::strong_count(&backing), 2);

        let raw = RawBuf::from(bytes);
        assert!(raw.is_bytes_shared());
        assert_eq!(Arc::strong_count(&backing), 2);
        assert_eq!(raw.len(), 16);
        assert_eq!(raw.offset(), 0);
        assert_eq!(raw.allocation_range(), Some(0..16));
        assert_eq!(raw.allocation_size(), 16);

        let cloned = raw.clone();
        let sliced = raw.slice(4..10);
        assert_eq!(raw.alloc_id(), cloned.alloc_id());
        assert_eq!(raw.alloc_id(), sliced.alloc_id());
        assert_eq!(sliced.offset(), 4);
        assert_eq!(sliced.len(), 6);
        assert_eq!(sliced.allocation_range(), Some(4..10));
        assert_eq!(sliced.allocation_size(), 16);
        assert_eq!(sliced.as_bytes(), b"456789");
        assert_eq!(sliced.as_bytes_if_bytes().as_deref(), Some(&b"456789"[..]));
        assert_eq!(
            sliced.owner_bytes_if_bytes().as_deref(),
            Some(&b"0123456789abcdef"[..])
        );
        assert_eq!(Arc::strong_count(&backing), 2);

        drop(raw);
        drop(cloned);
        assert_eq!(Arc::strong_count(&backing), 2);
        drop(sliced);
        assert_eq!(Arc::strong_count(&backing), 1);
    }

    #[test]
    fn init_buf_alignment_growth_and_reset_init() {
        assert!(InitBuf::try_with_capacity_aligned(16, 0).is_err());
        assert!(InitBuf::try_with_capacity_aligned(16, 3).is_err());
        assert!(InitBuf::try_with_capacity_aligned(16, 128).is_err());

        let mut buf = InitBuf::try_with_capacity_aligned(10, 64).unwrap();
        assert_eq!(buf.alignment(), 64);
        assert_eq!(buf.capacity(), 64);
        assert_eq!(buf.as_ptr().addr() % 64, 0);
        assert_eq!(buf.init_len(), 0);

        buf.extend_from_slice(b"hello").unwrap();
        assert_eq!(buf.as_slice(), b"hello");
        assert_eq!(buf.init_len(), 5);

        buf.zero_fill_to(16);
        assert_eq!(buf.init_len(), 16);
        assert_eq!(&buf.as_init_slice(16)[5..], &[0u8; 11]);

        let more = vec![0x5Au8; 100];
        buf.extend_from_slice(&more).unwrap();
        assert!(buf.capacity() >= 128);
        assert_eq!(buf.as_ptr().addr() % 64, 0);
        assert_eq!(&buf.as_slice()[..5], b"hello");
        assert_eq!(&buf.as_slice()[5..], more.as_slice());

        buf.reset_init();
        assert_eq!(buf.len(), 0);
        assert_eq!(buf.init_len(), 0);
        assert!(buf.capacity() >= 128);
    }

    #[test]
    fn init_buf_as_init_slice_mut_and_try_init_after_prefix() {
        use std::mem::MaybeUninit;
        use std::panic::{AssertUnwindSafe, catch_unwind};

        // Zero-capacity empty tail still invokes `fill` and validates zero-length result.
        let mut empty = InitBuf::empty_aligned(64);
        assert_eq!(empty.as_init_slice_mut(0), &mut []);
        let mut called = false;
        empty
            .try_init_after_prefix::<&str>(&[], 0, |tail| {
                called = true;
                assert!(tail.is_empty());
                Ok(&mut [])
            })
            .unwrap();
        assert!(called);
        assert_eq!(empty.init_len(), 0);

        // Normal prefix + uninit tail fill advances `init_len` and preserves alignment.
        let mut buf = InitBuf::try_with_capacity_aligned(32, 64).unwrap();
        buf.try_init_after_prefix::<&str>(b"hdr:", 10, |tail| {
            for (i, slot) in tail.iter_mut().enumerate() {
                slot.write(b'a' + i as u8);
            }
            // SAFETY: every slot in `tail` was just written above.
            Ok(unsafe {
                std::slice::from_raw_parts_mut(tail.as_mut_ptr().cast::<u8>(), tail.len())
            })
        })
        .unwrap();
        assert_eq!(buf.init_len(), 10);
        assert_eq!(buf.as_init_slice(10), b"hdr:abcdef");

        // Mutable slice over initialized prefix updates bytes without lowering `init_len`.
        buf.as_init_slice_mut(10)[4..].copy_from_slice(b"ABCDEF");
        assert_eq!(buf.init_len(), 10);
        assert_eq!(buf.as_init_slice(10), b"hdr:ABCDEF");

        // Succeeding on a shorter range preserves previously initialized tail bytes.
        buf.zero_fill_to(20);
        assert_eq!(buf.init_len(), 20);
        buf.try_init_after_prefix::<&str>(b"xy", 5, |tail| {
            for slot in tail.iter_mut() {
                slot.write(b'!');
            }
            // SAFETY: every slot in `tail` was just written above.
            Ok(unsafe {
                std::slice::from_raw_parts_mut(tail.as_mut_ptr().cast::<u8>(), tail.len())
            })
        })
        .unwrap();
        assert_eq!(buf.init_len(), 20);
        assert_eq!(&buf.as_init_slice(20)[..5], b"xy!!!");
        assert_eq!(&buf.as_init_slice(20)[10..20], &[0u8; 10]);

        // Returning `Err` after writing uninit bytes leaves `init_len` and `len` at `prefix.len()`.
        buf.extend_from_slice(b"12345678").unwrap();
        assert_eq!(buf.len(), 8);
        let err = buf.try_init_after_prefix(b"ok", 12, |tail| {
            tail[0] = MaybeUninit::uninit();
            Err("decode failed")
        });
        assert_eq!(err, Err("decode failed"));
        assert_eq!(buf.init_len(), 2);
        assert_eq!(buf.len(), 2);
        assert_eq!(buf.as_slice(), b"ok");

        // Unwinding inside `fill` leaves `init_len` lowered to `prefix.len()`.
        buf.zero_fill_to(16);
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.try_init_after_prefix::<()>(b"pre", 12, |tail| {
                tail[0] = MaybeUninit::uninit();
                panic!("boom");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(buf.init_len(), 3);
        assert_eq!(buf.as_init_slice(3), b"pre");

        // Returning a slice with the wrong length panics without advancing `init_len`.
        let short_panic = catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.try_init_after_prefix::<()>(b"p", 6, |tail| {
                tail[0].write(1);
                // SAFETY: `tail[0]` was just written.
                Ok(unsafe { std::slice::from_raw_parts_mut(tail.as_mut_ptr().cast::<u8>(), 1) })
            });
        }));
        assert!(short_panic.is_err());
        assert_eq!(buf.init_len(), 1);

        // Returning an unrelated allocation with matching length panics without advancing `init_len`.
        let mut external = [0u8; 5];
        let ext_ptr = external.as_mut_ptr();
        let wrong_addr_panic = catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.try_init_after_prefix::<()>(b"q", 6, |_tail| {
                // SAFETY: `external` outlives the closure call and is uniquely borrowed here.
                Ok(unsafe { std::slice::from_raw_parts_mut(ext_ptr, 5) })
            });
        }));
        assert!(wrong_addr_panic.is_err());
        assert_eq!(buf.init_len(), 1);
        assert_eq!(buf.as_init_slice(1), b"q");

        // `as_init_slice_mut` rejects requests beyond `init_len`.
        let oob_panic = catch_unwind(AssertUnwindSafe(|| {
            let _ = buf.as_init_slice_mut(2);
        }));
        assert!(oob_panic.is_err());
    }

    #[test]
    fn buf_pool_put_preserves_higher_alignment() {
        let mut pool = BufPool::with_max_slot_bytes(1024);
        let wide = Vec::<i64>::with_capacity(8);
        let wide_ptr = wide.as_ptr();
        assert!(pool.put(0, InitBuf::from_vec(wide).unwrap()));

        // Lower-aligned allocation must not evict the stricter-aligned cached buffer.
        let narrow = Vec::<crate::scalar::DayTime>::with_capacity(8);
        if align_of::<crate::scalar::DayTime>() < align_of::<i64>() {
            assert!(!pool.put(0, InitBuf::from_vec(narrow).unwrap()));
        }
        let bytes = Vec::<u8>::with_capacity(64);
        assert!(!pool.put(0, InitBuf::from_vec(bytes).unwrap()));

        let reused: Vec<i64> = pool.take_vec(0);
        assert_eq!(reused.as_ptr(), wide_ptr);
        assert_eq!(reused.capacity(), 8);

        // Stricter alignment upgrades an existing lower-aligned slot.
        assert!(pool.put(1, InitBuf::from_vec(Vec::<u32>::with_capacity(8)).unwrap()));
        assert!(pool.put(1, InitBuf::from_vec(Vec::<i128>::with_capacity(4)).unwrap()));
        assert_eq!(pool.take_vec::<i128>(1).capacity(), 4);
    }

    #[test]
    fn overaligned_and_zst_typed_owners_work() {
        #[repr(align(64))]
        struct OverAligned(Vec<u8>);

        // SAFETY: delegates to heap-backed `Vec<u8>`, stable across moves.
        unsafe impl BufOwner for OverAligned {
            fn bytes(&self) -> &[u8] {
                &self.0
            }
        }

        struct EmptyZstOwner;

        // SAFETY: always returns the same empty static slice.
        unsafe impl BufOwner for EmptyZstOwner {
            fn bytes(&self) -> &[u8] {
                &[]
            }
        }

        let over = RawBuf::from_owner(OverAligned(vec![10, 20, 30]));
        assert_eq!(over.as_bytes(), &[10, 20, 30]);
        let over_clone = over.clone();
        drop(over);
        assert_eq!(over_clone.as_bytes(), &[10, 20, 30]);

        let zst = RawBuf::from_owner(EmptyZstOwner);
        assert!(zst.is_empty());
        assert_eq!(zst.as_bytes(), &[]);
        assert_eq!(zst.clone().alloc_id(), zst.alloc_id());
    }

    #[test]
    fn identities_are_unique_in_practice() {
        let a = IrBuf::from_vec(vec![0u8]);
        let b = IrBuf::from_vec(vec![0u8]);
        assert_ne!(a.alloc_id(), b.alloc_id());
        let adapter_id = AllocId::fresh();
        assert_ne!(adapter_id, a.alloc_id());
        assert_ne!(adapter_id, b.alloc_id());
        assert_ne!(DictId::fresh(), DictId::fresh());
    }

    #[test]
    fn unshared_vec_roundtrips_without_promotion() {
        let mut raw = Vec::with_capacity(32);
        raw.extend([10_i32, 20, 30]);
        let ptr = raw.as_ptr();
        let cap = raw.capacity();
        let values = IrBuf::from_vec(raw);
        assert!(!values.as_raw().is_shared());
        assert_eq!(values.as_slice(), &[10, 20, 30]);
        assert_eq!(values.allocation_size(), cap * size_of::<i32>());
        assert_eq!(values.as_bytes_if_bytes(), None);
        assert!(!values.as_raw().is_shared());
        let as_u32 = values.into_raw().try_into_typed::<u32>().unwrap();
        assert!(!as_u32.as_raw().is_shared());
        let recovered = as_u32
            .into_raw()
            .try_into_vec::<i32>()
            .expect("unique unshared vec");
        assert_eq!(recovered.as_ptr(), ptr);
        assert_eq!(recovered.capacity(), cap);
        assert_eq!(recovered, [10, 20, 30]);
    }

    #[test]
    fn cloned_vec_shares_allocation_and_recovers_once_unique() {
        let mut raw = Vec::with_capacity(16);
        raw.extend([1_i64, 2, 3, 4]);
        let ptr = raw.as_ptr();
        let cap = raw.capacity();
        let first = IrBuf::from_vec(raw);
        let second = first.clone();
        assert_eq!(first.as_slice().as_ptr(), ptr);
        assert_eq!(second.as_slice().as_ptr(), ptr);
        assert_eq!(first.alloc_id(), second.alloc_id());
        assert_eq!(second.allocation_size(), cap * size_of::<i64>());

        let first = first.try_into_vec().expect_err("still shared with second");
        drop(first);
        let recovered = second
            .try_into_vec()
            .expect("unique again after dropping peer");
        assert_eq!(recovered.as_ptr(), ptr);
        assert_eq!(recovered.capacity(), cap);
        assert_eq!(recovered, [1, 2, 3, 4]);
    }

    #[test]
    fn try_into_vec_rejects_external_offset_and_retyped_views() {
        let external = IrBuf::from_owner(vec![1u8, 2, 3, 4]);
        assert!(external.try_into_vec().is_err());

        let base = IrBuf::from_vec(vec![1_u32, 2, 3, 4]).into_byte_buf();
        let offset_view = base.slice(4..12).try_cast::<u32>().unwrap();
        drop(base);
        assert!(offset_view.try_into_vec().is_err());

        let retyped = IrBuf::from_vec(vec![1_u32, 2]).into_byte_buf();
        assert!(retyped.try_into_vec().is_err());
    }

    #[test]
    fn try_into_init_buf_reclaims_sliced_allocation_and_pools_by_layout() {
        let mut raw = Vec::with_capacity(16);
        raw.extend(0_i32..8);
        let base_ptr = raw.as_ptr();
        let buf = RawBuf::from_vec(raw);
        let tail = buf.slice(8..24);
        assert!(buf.try_into_init_buf().is_err());
        let mut pool = BufPool::with_max_slot_bytes(256);
        assert!(pool.try_recycle(2, tail));

        let wrong: Vec<i64> = pool.take_vec(2);
        assert_eq!(wrong.capacity(), 0);

        let reused: Vec<i32> = pool.take_vec(2);
        assert_eq!(reused.as_ptr(), base_ptr);
        assert_eq!(reused.capacity(), 16);
        assert!(reused.is_empty());

        let oversized = RawBuf::from_vec(vec![0_u8; 512]);
        assert!(!pool.try_recycle(0, oversized));

        assert!(RawBuf::empty().try_into_init_buf().is_err());
        assert!(
            RawBuf::from(Bytes::from_static(b"abcd"))
                .try_into_init_buf()
                .is_err()
        );
    }

    #[test]
    fn try_cast_validates_alignment_and_preserves_byte_deallocation() {
        let aligned = IrBuf::from_vec(vec![1_i32; 3]).into_byte_buf();
        assert!(aligned.slice(0..3).try_cast::<i32>().is_err());
        assert!(aligned.slice(1..5).try_cast::<i32>().is_err());
        let empty = aligned.slice(1..1).try_cast::<i32>().unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.as_slice(), &[]);
        assert_eq!(empty.alloc_id(), aligned.alloc_id());

        let empty_bytes = IrBuf::from_vec(Vec::<u8>::with_capacity(7));
        let empty_wide = empty_bytes.try_cast::<i128>().unwrap();
        assert!(!empty_wide.as_raw().is_shared());
        assert_eq!(empty_wide.as_slice(), &[]);
        drop(empty_wide);

        let raw = IrBuf::from_vec(vec![0u8; 8]);
        if raw
            .bytes()
            .as_ptr()
            .addr()
            .is_multiple_of(align_of::<i32>())
        {
            let cast = raw.try_cast::<i32>().unwrap();
            assert_eq!(cast.as_slice(), &[0, 0]);
            assert!(cast.try_into_vec().is_err());
        } else {
            assert!(raw.try_cast::<i32>().is_err());
        }
    }

    #[test]
    fn slice_borrow_survives_first_clone_and_empty_capacity_drops() {
        let values = IrBuf::from_vec(vec![7_i32, 8, 9]);
        let borrowed = values.as_slice();
        let peer = values.clone();
        assert_eq!(borrowed, &[7, 8, 9]);
        assert_eq!(peer.as_slice(), &[7, 8, 9]);
        assert!(ptr::eq(borrowed.as_ptr(), peer.as_slice().as_ptr()));
        drop(peer);
        drop(values);

        let empty_unshared = IrBuf::<i64>::from_vec(Vec::with_capacity(16));
        assert_eq!(empty_unshared.allocation_size(), 16 * size_of::<i64>());
        drop(empty_unshared);

        let empty_promoted = IrBuf::<i64>::from_vec(Vec::with_capacity(16));
        let empty_peer = empty_promoted.clone();
        assert_eq!(empty_peer.allocation_size(), 16 * size_of::<i64>());
        drop(empty_promoted);
        let recovered = empty_peer.try_into_vec().expect("unique empty vec");
        assert_eq!(recovered.capacity(), 16);

        assert_eq!(RawBuf::empty().try_into_vec::<i64>().unwrap().len(), 0);
    }

    #[test]
    fn concurrent_first_clone_promotes_once() {
        let values = Arc::new(IrBuf::from_vec((0_i32..64).collect()));
        let ptr = values.as_slice().as_ptr().addr();
        let barrier = Arc::new(Barrier::new(4));
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let values = Arc::clone(&values);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    let cloned = (*values).clone();
                    assert_eq!(cloned.as_slice().as_ptr().addr(), ptr);
                    assert_eq!(cloned.as_slice().len(), 64);
                    cloned.alloc_id()
                })
            })
            .collect();
        let expected = values.alloc_id();
        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected);
        }
    }
}
