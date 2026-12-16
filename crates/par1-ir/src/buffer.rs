//! Immutable contiguous buffers that defer reference counting until shared.
//!
//! A [`RawBuf`] created from a `Vec<T>` initially owns that memory directly,
//! without allocating a reference count. It only moves ownership into a shared
//! [`Arc`] (via [`OnceLock`]) if the buffer is cloned, sliced, or asked for an
//! [`AllocId`]. Converting between [`RawBuf`] and typed [`IrBuf<T>`] neither
//! copies bytes nor triggers sharing.
//!
//! To wrap memory owned elsewhere (such as `arrow_buffer::Buffer`) without
//! copying, implement the unsafe [`BufOwner`] trait. `bytes::Bytes` is stored
//! directly without an extra `Arc` wrapper while retaining a stable [`AllocId`].
//! If a `Vec`-backed buffer has a single owner, you can reclaim its memory
//! either as a `Vec<T>` with [`RawBuf::try_into_vec`] or as a reusable
//! [`InitBuf`] with [`RawBuf::try_into_spare`] for pooling in a [`BufPool`].

use std::alloc::{self, Layout};
use std::fmt;
use std::marker::PhantomData;
use std::mem::{self, ManuallyDrop, MaybeUninit};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use bytes::Bytes;

use crate::column::Scalar;
use crate::error::{IrError, Result};

/// Maximum power-of-two byte alignment supported by [`InitBuf`] and inline
/// [`RawBuf`] allocations (64 bytes, cache-line aligned).
pub const MAX_BUF_ALIGN: usize = 64;
const MAX_BUF_ALIGN_LOG2: u8 = 6;

/// Default maximum byte capacity retained per slot inside [`BufPool`].
pub const DEFAULT_POOL_SLOT_CAP_BYTES: usize = 8 * 1024 * 1024;

#[inline]
const fn align_from_log2(align_log2: u8) -> usize {
    1usize << align_log2
}

#[inline]
const fn dangling_aligned(align_log2: u8) -> NonNull<u8> {
    let align = NonZeroUsize::new(align_from_log2(align_log2)).expect("power of two is non-zero");
    NonNull::without_provenance(align)
}

#[inline]
const fn max_cap_for_align(align: usize) -> usize {
    (isize::MAX as usize) - (align - 1)
}

#[inline]
fn align_to_log2(align: usize) -> Result<u8> {
    if !align.is_power_of_two() || align > MAX_BUF_ALIGN {
        return Err(IrError::invalid(
            "buffer alignment must be a power of two up to 64 bytes",
        ));
    }
    Ok(align.trailing_zeros() as u8)
}

fn aligned_layout(min_cap: usize, align_log2: u8) -> Result<Layout> {
    debug_assert!(align_log2 <= MAX_BUF_ALIGN_LOG2 && min_cap > 0);
    let align = align_from_log2(align_log2);
    let max_cap = max_cap_for_align(align);
    let cap = min_cap
        .checked_next_multiple_of(align)
        .filter(|&c| c <= max_cap)
        .ok_or_else(|| IrError::count("init buffer bytes", min_cap, max_cap))?;
    Layout::from_size_align(cap, align).map_err(|_| IrError::invalid("invalid buffer layout"))
}

#[inline]
const fn assert_inline_scalar<T: Scalar>() {
    const {
        assert!(size_of::<T>() > 0 && align_of::<T>() <= MAX_BUF_ALIGN);
    }
}

fn next_id(counter: &AtomicU64, label: &str) -> u64 {
    counter
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .unwrap_or_else(|_| panic!("{label} identity space exhausted"))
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

/// An external immutable allocation backing a [`RawBuf`] or [`IrBuf`].
///
/// A buffer wrapping another library's allocation, such as
/// `arrow_buffer::Buffer`, implements this trait instead of copying bytes.
/// This follows the same immutability trust boundary as `bytes::Bytes::from_owner`.
///
/// # Safety
///
/// Implementors must guarantee all of the following once shared via `&self`
/// (including across moves of `self` and concurrent calls) for the remaining
/// lifetime of the value:
///
/// - [`Self::bytes`] is move-stable (equivalent to `StableDeref`): moving `self`
///   must not relocate or invalidate the address returned by [`Self::bytes`].
/// - Every call to [`Self::bytes`] must return the exact same start address,
///   length, and byte contents; the referenced bytes must never be mutated or
///   aliased by a `&mut` reference while the owner (or any `Bytes` returned by
///   [`Self::as_bytes`]) is alive.
/// - When [`Self::as_bytes`] returns `Some(bytes)`, `bytes` must span the exact
///   same start address, length, and immutable byte contents as [`Self::bytes`]
///   and retain ownership of that memory independently of `self`.
pub unsafe trait BufOwner: Send + Sync + 'static {
    /// The owner's stable, immutable byte view.
    fn bytes(&self) -> &[u8];

    /// The starting coordinate of the byte view in its backing allocation.
    /// This is metadata only and does not expose bytes before the view.
    fn allocation_offset(&self) -> usize {
        0
    }

    /// The number of bytes kept alive by this owner, for retention estimates.
    /// This does not guarantee those bytes are initialized or accessible.
    fn allocation_size(&self) -> usize {
        self.bytes().len()
    }

    /// The same byte view as [`Self::bytes`], without a copy, if available.
    fn as_bytes(&self) -> Option<Bytes> {
        None
    }
}

// SAFETY: `Vec<u8>` stores its bytes on the heap (or at a constant dangling
// address when capacity is zero), so moves keep the slice address and length
// stable, and shared access while boxed never mutates the elements.
unsafe impl BufOwner for Vec<u8> {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }
}

// SAFETY: `bytes::Bytes` is reference-counted, immutable, and address-stable
// across moves; `clone()` shares independent ownership of the exact same slice.
unsafe impl BufOwner for Bytes {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }

    #[inline]
    fn as_bytes(&self) -> Option<Bytes> {
        Some(self.clone())
    }
}

// SAFETY: Static byte slices live for `'static`, are immutable, and copying or
// moving the fat pointer leaves the target address and length unchanged.
unsafe impl BufOwner for &'static [u8] {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }
}

/// # Safety
///
/// When `byte_cap != 0`, `(ptr, byte_cap, 1 << align_log2)` must describe a
/// live allocation from the global allocator whose sole ownership transfers to
/// this call.
#[inline]
unsafe fn dealloc_raw(ptr: NonNull<u8>, byte_cap: usize, align_log2: u8) {
    if byte_cap != 0 {
        // SAFETY: caller transfers sole ownership of the global allocation and
        // `align_log2` was derived from a valid `Scalar` power-of-two alignment.
        unsafe {
            let layout = Layout::from_size_align_unchecked(byte_cap, align_from_log2(align_log2));
            alloc::dealloc(ptr.as_ptr(), layout);
        }
    }
}

struct OwnedBytes {
    ptr: NonNull<u8>,
    byte_len: usize,
    byte_cap: usize,
    align_log2: u8,
}

// SAFETY: `OwnedBytes` originates from `Vec<T>` where `T: Scalar` is
// `Copy + Send + Sync + 'static`, exposes only immutable initialized prefix
// bytes while shared, and releases the allocation once exclusively owned.
unsafe impl Send for OwnedBytes {}
unsafe impl Sync for OwnedBytes {}

impl OwnedBytes {
    #[inline]
    fn bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for reads of `self.byte_len` initialized
        // immutable bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.byte_len) }
    }
}

impl Drop for OwnedBytes {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `(ptr, byte_cap, 1 << align_log2)` came from a live `Vec<T>`
        // and `OwnedBytes` holds sole deallocation responsibility.
        unsafe { dealloc_raw(self.ptr, self.byte_cap, self.align_log2) };
    }
}

struct SharedAlloc<O: ?Sized> {
    alloc_id: AllocId,
    owner: O,
}

#[derive(Clone)]
enum SharedBuf {
    Owned(Arc<SharedAlloc<OwnedBytes>>),
    Bytes { id: AllocId, bytes: Bytes },
    Static { id: AllocId, bytes: &'static [u8] },
    External(Arc<SharedAlloc<dyn BufOwner>>),
}

impl SharedBuf {
    #[inline]
    fn from_external<O: BufOwner>(owner: O, alloc_id: AllocId) -> Self {
        let alloc: Arc<SharedAlloc<O>> = Arc::new(SharedAlloc { alloc_id, owner });
        Self::External(alloc)
    }

    #[inline]
    fn alloc_id(&self) -> AllocId {
        match self {
            Self::Owned(alloc) => alloc.alloc_id,
            Self::Bytes { id, .. } | Self::Static { id, .. } => *id,
            Self::External(alloc) => alloc.alloc_id,
        }
    }

    #[inline]
    fn owner_bytes(&self) -> &[u8] {
        match self {
            Self::Owned(alloc) => alloc.owner.bytes(),
            Self::Bytes { bytes, .. } => bytes,
            Self::Static { bytes, .. } => bytes,
            Self::External(alloc) => alloc.owner.bytes(),
        }
    }

    #[inline]
    fn allocation_offset(&self) -> usize {
        match self {
            Self::Owned(_) | Self::Bytes { .. } | Self::Static { .. } => 0,
            Self::External(alloc) => alloc.owner.allocation_offset(),
        }
    }

    #[inline]
    fn allocation_size(&self) -> usize {
        match self {
            Self::Owned(alloc) => alloc.owner.byte_cap,
            Self::Bytes { bytes, .. } => bytes.len(),
            Self::Static { bytes, .. } => bytes.len(),
            Self::External(alloc) => alloc.owner.allocation_size(),
        }
    }

    #[inline]
    fn as_bytes(&self) -> Option<Bytes> {
        match self {
            Self::Owned(_) | Self::Static { .. } => None,
            Self::Bytes { bytes, .. } => Some(bytes.clone()),
            Self::External(alloc) => alloc.owner.as_bytes(),
        }
    }
}

fn byte_offset_in(shared: &SharedBuf, ptr: NonNull<u8>) -> usize {
    let base = shared.owner_bytes().as_ptr().addr();
    ptr.as_ptr().addr() - base
}

/// An immutable, contiguous byte buffer with lazy reference counting.
///
/// Unshared buffers built from `Vec<T>` keep the raw allocation inline until
/// cloned, sliced, or queried for an [`AllocId`], at which point a [`OnceLock`]
/// publishes a shared `Arc` backed by a single non-generic `OwnedBytes` owner.
pub struct RawBuf {
    ptr: NonNull<u8>,
    byte_len: usize,
    byte_cap: usize,
    align_log2: u8,
    shared: OnceLock<SharedBuf>,
}

// SAFETY: Bytes exposed by `RawBuf` are immutable while live. Inline buffers
// originate from `T: Scalar` (`Send + Sync + 'static`), external owners are
// `BufOwner: Send + Sync + 'static`, and lazy promotion synchronizes through
// `OnceLock`.
unsafe impl Send for RawBuf {}
unsafe impl Sync for RawBuf {}

impl RawBuf {
    /// An empty buffer with no heap allocation.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            ptr: NonNull::dangling(),
            byte_len: 0,
            byte_cap: 0,
            align_log2: 0,
            shared: OnceLock::new(),
        }
    }

    /// Wraps `vec` inline without allocating a control block or touching atomics.
    #[inline]
    #[must_use]
    pub fn from_vec<T: Scalar>(vec: Vec<T>) -> Self {
        assert_inline_scalar::<T>();
        let (ptr, len, cap) = vec.into_raw_parts();
        let ptr = NonNull::new(ptr)
            .expect("Vec pointer is non-null")
            .cast::<u8>();
        let align_log2 = align_of::<T>().trailing_zeros() as u8;
        Self {
            ptr,
            byte_len: len * size_of::<T>(),
            byte_cap: cap * size_of::<T>(),
            align_log2,
            shared: OnceLock::new(),
        }
    }

    /// Wraps `owner` in a single shared control block with a fresh [`AllocId`].
    #[must_use]
    pub fn from_typed_owner<O: BufOwner>(owner: O) -> Self {
        let shared = SharedBuf::from_external(owner, AllocId::fresh());
        let bytes = shared.owner_bytes();
        let ptr = NonNull::from(bytes).cast::<u8>();
        let byte_len = bytes.len();
        Self {
            ptr,
            byte_len,
            byte_cap: 0,
            align_log2: 0,
            shared: OnceLock::from(shared),
        }
    }

    /// Borrows the raw bytes covered by this buffer.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is non-null, byte-aligned, and points to
        // `self.byte_len` initialized immutable bytes kept alive either inline
        // (while `self.shared` is empty) or by the `Arc` pinned in `self.shared`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.byte_len) }
    }

    /// Length of this buffer in bytes.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.byte_len
    }

    /// Whether this buffer contains zero bytes.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    #[inline]
    fn ensure_shared(&self) -> &SharedBuf {
        match self.shared.get() {
            Some(shared) => shared,
            None => self.promote(),
        }
    }

    #[cold]
    #[inline(never)]
    fn promote(&self) -> &SharedBuf {
        self.shared.get_or_init(|| {
            let alloc_id = AllocId::fresh();
            // Allocate the `Arc` before transferring deallocation responsibility
            // into `OwnedBytes`, so unwinding on allocation failure leaves `self`
            // as the sole owner.
            let mut slot = Arc::new_uninit();
            Arc::get_mut(&mut slot)
                .expect("fresh Arc is uniquely owned")
                .write(SharedAlloc {
                    alloc_id,
                    owner: OwnedBytes {
                        ptr: self.ptr,
                        byte_len: self.byte_len,
                        byte_cap: self.byte_cap,
                        align_log2: self.align_log2,
                    },
                });
            // SAFETY: `slot` was just fully initialized above.
            SharedBuf::Owned(unsafe { slot.assume_init() })
        })
    }

    /// The identity of the backing allocation, promoting an inline buffer on
    /// first call.
    #[inline]
    #[must_use]
    pub fn alloc_id(&self) -> AllocId {
        self.ensure_shared().alloc_id()
    }

    /// Byte offset of this window within its backing owner's view.
    #[inline]
    #[must_use]
    pub fn offset(&self) -> usize {
        match self.shared.get() {
            Some(shared) => byte_offset_in(shared, self.ptr),
            None => 0,
        }
    }

    /// Byte coordinates of this window relative to the backing allocation, or
    /// `None` if the owner's metadata overflows. Does not promote an inline buffer.
    #[must_use]
    pub fn allocation_range(&self) -> Option<Range<usize>> {
        let Some(shared) = self.shared.get() else {
            return Some(0..self.byte_len);
        };
        let offset = byte_offset_in(shared, self.ptr);
        let start = shared.allocation_offset().checked_add(offset)?;
        Some(start..start.checked_add(self.byte_len)?)
    }

    /// Estimated bytes retained by the backing allocation, without promoting an
    /// unshared buffer.
    #[inline]
    #[must_use]
    pub fn allocation_size(&self) -> usize {
        match self.shared.get() {
            Some(shared) => shared.allocation_size(),
            None => self.byte_cap,
        }
    }

    /// Zero-copy `Bytes` subrange when backed by a `bytes::Bytes` owner.
    #[must_use]
    pub fn as_bytes_if_bytes(&self) -> Option<Bytes> {
        let shared = self.shared.get()?;
        let bytes = shared.as_bytes()?;
        let offset = byte_offset_in(shared, self.ptr);
        Some(bytes.slice(offset..offset + self.byte_len))
    }

    /// The owner's full backing `Bytes` view without window slicing, when
    /// backed by a `bytes::Bytes` owner.
    #[inline]
    #[must_use]
    pub fn owner_bytes_if_bytes(&self) -> Option<Bytes> {
        self.shared.get()?.as_bytes()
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

    /// Fallible version of [`Self::slice`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if `range` is inverted, or
    /// [`crate::IrErrorKind::RowRange`] if it extends past `self.len()`.
    pub fn try_slice(&self, range: Range<usize>) -> Result<Self> {
        if range.start > range.end {
            return Err(IrError::invalid("inverted buffer slice range"));
        }
        if range.end > self.byte_len {
            return Err(IrError::row_range(
                "buffer slice",
                range.start,
                range.len(),
                self.byte_len,
            ));
        }
        let shared = self.ensure_shared().clone();
        // SAFETY: `range.start <= self.byte_len`, so `add` remains within or
        // one byte past the allocation kept alive by `shared`.
        let ptr = unsafe { self.ptr.add(range.start) };
        Ok(Self {
            ptr,
            byte_len: range.len(),
            byte_cap: 0,
            align_log2: 0,
            shared: OnceLock::from(shared),
        })
    }

    /// Views these bytes as typed scalars [`IrBuf<T>`] without copying or
    /// promoting an unshared allocation.
    ///
    /// Empty buffers always succeed without modifying their backing allocation
    /// pointer or alignment metadata.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if a non-empty buffer is
    /// misaligned for `T` or its byte length is not divisible by
    /// `size_of::<T>()`.
    #[inline]
    pub fn try_into_typed<T: Scalar>(self) -> Result<IrBuf<T>> {
        assert_inline_scalar::<T>();
        if self.byte_len != 0
            && (!self.ptr.cast::<T>().is_aligned() || !self.byte_len.is_multiple_of(size_of::<T>()))
        {
            return Err(IrError::invalid("misaligned or partial shared scalars"));
        }
        Ok(IrBuf(self, PhantomData))
    }

    fn try_take_owned_bytes(
        mut self,
        accept: impl FnOnce(NonNull<u8>, usize, &OwnedBytes) -> bool,
    ) -> std::result::Result<(OwnedBytes, usize), Self> {
        let Some(shared) = self.shared.get_mut() else {
            // Keep wrapped in `ManuallyDrop` so a panic in `accept` leaves
            // `self` as the sole owner rather than double-freeing.
            let owner = ManuallyDrop::new(OwnedBytes {
                ptr: self.ptr,
                byte_len: self.byte_len,
                byte_cap: self.byte_cap,
                align_log2: self.align_log2,
            });
            if !accept(self.ptr, self.byte_len, &owner) {
                return Err(self);
            }
            let byte_len = self.byte_len;
            mem::forget(self);
            return Ok((ManuallyDrop::into_inner(owner), byte_len));
        };
        let SharedBuf::Owned(arc) = shared else {
            return Err(self);
        };
        if Arc::strong_count(arc) != 1 || !accept(self.ptr, self.byte_len, &arc.owner) {
            return Err(self);
        }
        let Some(SharedBuf::Owned(arc)) = self.shared.take() else {
            unreachable!("checked initialized SharedBuf::Owned");
        };
        match Arc::try_unwrap(arc) {
            Ok(alloc) => {
                let byte_len = self.byte_len;
                mem::forget(self);
                Ok((alloc.owner, byte_len))
            }
            Err(arc) => {
                self.shared = OnceLock::from(SharedBuf::Owned(arc));
                Err(self)
            }
        }
    }

    /// Recovers a `Vec<T>` without copying if this buffer uniquely owns the
    /// backing `Vec`-origin allocation starting at its base pointer with
    /// matching alignment and element stride.
    ///
    /// Empty buffers first attempt unique recovery so existing capacity is
    /// preserved; if recovery is not possible, the handle is dropped and an
    /// empty `Vec::new()` is returned.
    ///
    /// # Errors
    ///
    /// Returns `self` unchanged for non-empty buffers that are shared,
    /// externally owned, offset past the base allocation pointer, or allocated
    /// with an incompatible alignment or capacity stride.
    pub fn try_into_vec<T: Scalar>(self) -> std::result::Result<Vec<T>, Self> {
        assert_inline_scalar::<T>();
        let byte_len = self.byte_len;
        match self.try_take_owned_bytes(|view_ptr, view_len, owner| {
            ptr::eq(view_ptr.as_ptr(), owner.ptr.as_ptr())
                && align_from_log2(owner.align_log2) == align_of::<T>()
                && view_len.is_multiple_of(size_of::<T>())
                && owner.byte_cap.is_multiple_of(size_of::<T>())
        }) {
            Ok((owner, view_len)) => {
                let owner = ManuallyDrop::new(owner);
                if owner.byte_cap == 0 {
                    return Ok(Vec::new());
                }
                let len = view_len / size_of::<T>();
                let cap = owner.byte_cap / size_of::<T>();
                // SAFETY: `owner` had sole ownership of a global allocation at
                // `owner.ptr` with alignment `align_of::<T>()` and size
                // `cap * size_of::<T>()`. The prefix of `len` elements is
                // initialized and `T: Scalar` has no padding or invalid bits.
                Ok(unsafe { Vec::from_raw_parts(owner.ptr.as_ptr().cast::<T>(), len, cap) })
            }
            Err(this) if byte_len == 0 => {
                drop(this);
                Ok(Vec::new())
            }
            Err(this) => Err(this),
        }
    }

    /// Reclaims the entire uniquely owned non-empty backing allocation as a
    /// logically empty [`InitBuf`] preserving its initialized prefix high-water
    /// mark, even when this handle references a sliced subrange.
    ///
    /// # Errors
    ///
    /// Returns `self` unchanged if the buffer is shared, backed by `Bytes`, a
    /// static slice, or an external [`BufOwner`], or has zero heap capacity.
    pub fn try_into_spare(self) -> std::result::Result<InitBuf, Self> {
        let (owner, _) = self.try_take_owned_bytes(|_, _, owner| owner.byte_cap != 0)?;
        let owner = ManuallyDrop::new(owner);
        Ok(InitBuf {
            ptr: owner.ptr,
            cap: owner.byte_cap,
            len: 0,
            init_len: owner.byte_len,
            align_log2: owner.align_log2,
        })
    }
}

impl Clone for RawBuf {
    #[inline]
    fn clone(&self) -> Self {
        let shared = self.ensure_shared().clone();
        Self {
            ptr: self.ptr,
            byte_len: self.byte_len,
            byte_cap: 0,
            align_log2: 0,
            shared: OnceLock::from(shared),
        }
    }
}

impl Drop for RawBuf {
    #[inline]
    fn drop(&mut self) {
        if self.shared.get_mut().is_none() {
            // SAFETY: `self.shared` is uninitialized and exclusive `&mut self`
            // guarantees sole ownership of `(ptr, byte_cap, 1 << align_log2)`.
            unsafe { dealloc_raw(self.ptr, self.byte_cap, self.align_log2) };
        }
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

impl From<Bytes> for RawBuf {
    #[inline]
    fn from(bytes: Bytes) -> Self {
        let ptr = NonNull::from(bytes.as_ref()).cast::<u8>();
        let byte_len = bytes.len();
        let shared = SharedBuf::Bytes {
            id: AllocId::fresh(),
            bytes,
        };
        Self {
            ptr,
            byte_len,
            byte_cap: 0,
            align_log2: 0,
            shared: OnceLock::from(shared),
        }
    }
}

impl From<&'static [u8]> for RawBuf {
    #[inline]
    fn from(bytes: &'static [u8]) -> Self {
        let ptr = NonNull::from(bytes).cast::<u8>();
        let byte_len = bytes.len();
        let shared = SharedBuf::Static {
            id: AllocId::fresh(),
            bytes,
        };
        Self {
            ptr,
            byte_len,
            byte_cap: 0,
            align_log2: 0,
            shared: OnceLock::from(shared),
        }
    }
}

impl fmt::Debug for RawBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RawBuf")
            .field("byte_len", &self.byte_len)
            .field("shared", &self.shared.get().is_some())
            .finish_non_exhaustive()
    }
}

/// A uniquely owned aligned byte allocation (`align` is a power of two in
/// `1..=MAX_BUF_ALIGN`) that tracks both logical length `len` and initialized
/// prefix high-water mark `init_len` (`len <= init_len <= capacity`).
///
/// Reusing warm allocations avoids re-zeroing bytes already below `init_len`.
/// Call [`Self::reset_init`] on decode failure paths where uninitialized tail
/// bytes may have been copied back into the prefix.
/// Zero-capacity buffers use a properly aligned dangling pointer and never call
/// the global allocator.
pub struct InitBuf {
    ptr: NonNull<u8>,
    cap: usize,
    len: usize,
    init_len: usize,
    align_log2: u8,
}

// SAFETY: `InitBuf` holds exclusive ownership of a raw byte allocation with no
// unsynchronized interior mutability or thread affinity.
unsafe impl Send for InitBuf {}
// SAFETY: `&InitBuf` exposes only immutable metadata and initialized bytes.
unsafe impl Sync for InitBuf {}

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

    /// Creates a zero-capacity buffer aligned to `align` bytes without
    /// allocating.
    ///
    /// # Panics
    ///
    /// Panics if `align` is not a power of two in `1..=MAX_BUF_ALIGN`.
    #[inline]
    #[must_use]
    pub const fn empty_aligned(align: usize) -> Self {
        assert!(
            align.is_power_of_two() && align <= MAX_BUF_ALIGN,
            "buffer alignment must be a power of two up to 64 bytes"
        );
        let align_log2 = align.trailing_zeros() as u8;
        Self {
            ptr: dangling_aligned(align_log2),
            cap: 0,
            len: 0,
            init_len: 0,
            align_log2,
        }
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

    /// Allocates a buffer aligned to `align` bytes with capacity at least
    /// `min_cap` (rounded up to a multiple of `align`). Returns an empty buffer
    /// when `min_cap == 0`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if `align` is not a power of two
    /// in `1..=MAX_BUF_ALIGN`, or [`crate::IrErrorKind::Count`] if size rounds
    /// past the maximum allocatable layout or allocation fails.
    pub fn try_with_capacity_aligned(min_cap: usize, align: usize) -> Result<Self> {
        let align_log2 = align_to_log2(align)?;
        if min_cap == 0 {
            return Ok(Self {
                ptr: dangling_aligned(align_log2),
                cap: 0,
                len: 0,
                init_len: 0,
                align_log2,
            });
        }
        let layout = aligned_layout(min_cap, align_log2)?;
        // SAFETY: `layout.size() > 0` as guaranteed by `aligned_layout`.
        let raw = unsafe { alloc::alloc(layout) };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(IrError::count(
                "init buffer bytes",
                layout.size(),
                max_cap_for_align(align),
            ));
        };
        Ok(Self {
            ptr,
            cap: layout.size(),
            len: 0,
            init_len: 0,
            align_log2,
        })
    }

    /// Captures the backing capacity of `vec` as a logically empty reusable
    /// allocation preserving its initialized byte length as `init_len`,
    /// returning `None` if `vec.capacity() == 0`.
    #[inline]
    #[must_use]
    pub fn from_vec<T: Scalar>(vec: Vec<T>) -> Option<Self> {
        assert_inline_scalar::<T>();
        let (ptr, len, cap) = vec.into_raw_parts();
        let byte_cap = cap * size_of::<T>();
        if byte_cap == 0 {
            return None;
        }
        let ptr = NonNull::new(ptr)
            .expect("Vec pointer is non-null")
            .cast::<u8>();
        Some(Self {
            ptr,
            cap: byte_cap,
            len: 0,
            init_len: len * size_of::<T>(),
            align_log2: align_of::<T>().trailing_zeros() as u8,
        })
    }

    fn grow_to(&mut self, min_cap: usize, exact: bool) -> Result<()> {
        if min_cap <= self.cap {
            return Ok(());
        }
        let align = self.alignment();
        let max_cap = max_cap_for_align(align);
        let target = if exact {
            min_cap
        } else {
            let doubled = self.cap.saturating_mul(2);
            if doubled >= min_cap && doubled <= max_cap {
                doubled
            } else {
                min_cap
            }
        };
        let new_layout = aligned_layout(target, self.align_log2)?;
        let raw = if self.cap == 0 {
            // SAFETY: `new_layout.size() > 0`.
            unsafe { alloc::alloc(new_layout) }
        } else {
            // SAFETY: `self.ptr` owns a live global allocation of
            // `(self.cap, align)`, and `new_layout` is a valid non-zero layout
            // with the same alignment whose size fits within `isize::MAX`.
            unsafe {
                let old_layout = Layout::from_size_align_unchecked(self.cap, align);
                alloc::realloc(self.ptr.as_ptr(), old_layout, new_layout.size())
            }
        };
        let Some(ptr) = NonNull::new(raw) else {
            return Err(IrError::count(
                "init buffer bytes",
                new_layout.size(),
                max_cap,
            ));
        };
        self.ptr = ptr;
        self.cap = new_layout.size();
        Ok(())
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
            .len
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
            .len
            .checked_add(additional)
            .ok_or_else(|| IrError::count("init buffer bytes", additional, max_cap))?;
        self.grow_to(need, true)
    }

    /// Allocation alignment in bytes (always a power of two in `1..=64`).
    #[inline]
    #[must_use]
    pub const fn alignment(&self) -> usize {
        align_from_log2(self.align_log2)
    }

    /// Total allocated capacity in bytes.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.cap
    }

    /// Logical byte length (`0..=self.init_len()`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the logical byte length is zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// High-water length of the prefix `[0..init_len)` guaranteed initialized.
    #[inline]
    #[must_use]
    pub const fn init_len(&self) -> usize {
        self.init_len
    }

    /// Raw aligned pointer to the base of the buffer.
    #[inline]
    #[must_use]
    pub const fn as_ptr(&self) -> *const MaybeUninit<u8> {
        self.ptr.as_ptr().cast::<MaybeUninit<u8>>()
    }

    /// Immutable slice over the logical prefix `[0..self.len())`.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.as_init_slice(self.len)
    }

    /// Immutable slice over initialized prefix `[0..len)`.
    ///
    /// # Panics
    ///
    /// Panics if `len > self.init_len()`.
    #[inline]
    #[must_use]
    pub fn as_init_slice(&self, len: usize) -> &[u8] {
        assert!(
            len <= self.init_len,
            "requested initialized slice {len} exceeds init_len {}",
            self.init_len
        );
        if len == 0 {
            return &[];
        }
        // SAFETY: `len <= self.init_len <= self.cap`, so `[0..len)` is inside
        // the live allocation and initialized.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), len) }
    }

    /// Mutable uninitialized view over `[0..len)`.
    ///
    /// # Safety
    ///
    /// Callers must not write uninitialized bytes into `[0..self.init_len())`
    /// unless [`Self::reset_init`] or [`Self::set_init_len`] lowers `init_len`
    /// below the overwritten region before any subsequent read via
    /// [`Self::as_slice`], [`Self::as_init_slice`], or [`Self::into_raw_buf`].
    ///
    /// # Panics
    ///
    /// Panics if `len > self.capacity()`.
    #[inline]
    pub unsafe fn spare_uninit_mut(&mut self, len: usize) -> &mut [MaybeUninit<u8>] {
        assert!(
            len <= self.cap,
            "requested uninit slice {len} exceeds capacity {}",
            self.cap
        );
        if len == 0 {
            return &mut [];
        }
        // SAFETY: `len <= self.cap` and `&mut self` grants exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<MaybeUninit<u8>>(), len) }
    }

    /// Mutable uninitialized view over `[self.len()..self.len() + len)`.
    ///
    /// # Safety
    ///
    /// When `self.len() < self.init_len()` (for example after [`Self::clear`]),
    /// callers must not write uninitialized bytes into
    /// `[self.len()..self.init_len())` unless [`Self::reset_init`] or
    /// [`Self::set_init_len`] lowers `init_len` below the overwritten region
    /// before reading those bytes.
    ///
    /// # Panics
    ///
    /// Panics if `self.len() + len` overflows or exceeds `self.capacity()`.
    #[inline]
    pub unsafe fn tail_uninit_mut(&mut self, len: usize) -> &mut [MaybeUninit<u8>] {
        let end = self
            .len
            .checked_add(len)
            .expect("tail uninit slice length overflow");
        assert!(
            end <= self.cap,
            "requested tail uninit slice ending at {end} exceeds capacity {}",
            self.cap
        );
        if len == 0 {
            return &mut [];
        }
        // SAFETY: `self.len + len <= self.cap` and `&mut self` grants unique access.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.ptr.as_ptr().add(self.len).cast::<MaybeUninit<u8>>(),
                len,
            )
        }
    }

    /// Records that the first `n` bytes are initialized (`n <= self.capacity()`),
    /// clamping [`Self::len`] to `n` if `n < self.len()`.
    ///
    /// # Safety
    ///
    /// `n <= self.capacity()` and every byte in `[0..n)` must be initialized.
    #[inline]
    pub unsafe fn set_init_len(&mut self, n: usize) {
        debug_assert!(n <= self.cap);
        self.init_len = n;
        if self.len > n {
            self.len = n;
        }
    }

    /// Sets the logical length to `n`, raising [`Self::init_len`] if `n`
    /// exceeds it.
    ///
    /// # Safety
    ///
    /// `n <= self.capacity()` and every byte in `[0..n)` must be initialized.
    #[inline]
    pub unsafe fn set_len(&mut self, n: usize) {
        debug_assert!(n <= self.cap);
        self.len = n;
        if n > self.init_len {
            self.init_len = n;
        }
    }

    /// Resets [`Self::len`] to zero while preserving [`Self::init_len`].
    #[inline]
    pub const fn clear(&mut self) {
        self.len = 0;
    }

    /// Resets both [`Self::len`] and [`Self::init_len`] to zero while retaining
    /// capacity and alignment (for error paths where initialization guarantees
    /// for the tail no longer hold).
    #[inline]
    pub const fn reset_init(&mut self) {
        self.len = 0;
        self.init_len = 0;
    }

    /// Copies `prefix` into `[0..prefix.len())`, advancing [`Self::init_len`] if
    /// needed without altering [`Self::len`].
    ///
    /// # Panics
    ///
    /// Panics if `prefix.len() > self.capacity()`.
    #[inline]
    pub fn write_prefix(&mut self, prefix: &[u8]) {
        assert!(
            prefix.len() <= self.cap,
            "prefix of {} bytes exceeds capacity {}",
            prefix.len(),
            self.cap
        );
        if !prefix.is_empty() {
            // SAFETY: `prefix.len() <= self.cap` and `&mut self` forbids aliasing.
            unsafe {
                ptr::copy_nonoverlapping(prefix.as_ptr(), self.ptr.as_ptr(), prefix.len());
            }
            if prefix.len() > self.init_len {
                self.init_len = prefix.len();
            }
        }
    }

    /// Appends `src` starting at [`Self::len`], growing geometrically if
    /// needed.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Count`] on overflow or allocation failure.
    pub fn extend_from_slice(&mut self, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.try_reserve(src.len())?;
        // SAFETY: `try_reserve` guarantees `self.len + src.len() <= self.cap`
        // and `&mut self` forbids aliasing with `src`.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.as_ptr().add(self.len), src.len());
        }
        self.len += src.len();
        if self.len > self.init_len {
            self.init_len = self.len;
        }
        Ok(())
    }

    /// Zero-fills `[self.init_len()..len)` when `self.init_len() < len`.
    ///
    /// # Panics
    ///
    /// Panics if `len > self.capacity()`.
    #[inline]
    pub fn zero_fill_to(&mut self, len: usize) {
        assert!(
            len <= self.cap,
            "zero_fill_to({len}) exceeds capacity {}",
            self.cap
        );
        if self.init_len < len {
            let start = self.init_len;
            // SAFETY: `start < len <= self.cap` and `&mut self` grants exclusive access.
            unsafe {
                ptr::write_bytes(self.ptr.as_ptr().add(start), 0, len - start);
            }
            self.init_len = len;
        }
    }

    /// Freezes `[0..self.len())` into an inline unshared [`RawBuf`] without
    /// copying or allocating a control block.
    #[inline]
    #[must_use]
    pub fn into_raw_buf(self) -> RawBuf {
        let raw = RawBuf {
            ptr: self.ptr,
            byte_len: self.len,
            byte_cap: self.cap,
            align_log2: self.align_log2,
            shared: OnceLock::new(),
        };
        mem::forget(self);
        raw
    }

    /// Converts this allocation into an empty `Vec<T>` retaining full capacity.
    ///
    /// # Errors
    ///
    /// Returns `self` unchanged if its alignment does not equal
    /// `align_of::<T>()` or its byte capacity is not divisible by
    /// `size_of::<T>()`.
    #[inline]
    pub fn into_cleared_vec<T: Scalar>(self) -> std::result::Result<Vec<T>, Self> {
        assert_inline_scalar::<T>();
        if align_from_log2(self.align_log2) != align_of::<T>()
            || !self.cap.is_multiple_of(size_of::<T>())
        {
            return Err(self);
        }
        if self.cap == 0 {
            return Ok(Vec::new());
        }
        let ptr = self.ptr.as_ptr().cast::<T>();
        let cap = self.cap / size_of::<T>();
        mem::forget(self);
        // SAFETY: `ptr` is uniquely owned and allocated with alignment
        // `align_of::<T>()` and non-zero size `cap * size_of::<T>()`; length is 0.
        Ok(unsafe { Vec::from_raw_parts(ptr, 0, cap) })
    }
}

impl Drop for InitBuf {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `self` uniquely owns the global allocation described by
        // `(ptr, cap, 1 << align_log2)` when `cap != 0`.
        unsafe { dealloc_raw(self.ptr, self.cap, self.align_log2) };
    }
}

impl fmt::Debug for InitBuf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InitBuf")
            .field("len", &self.len)
            .field("init_len", &self.init_len)
            .field("cap", &self.cap)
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
        if buf.cap == 0 || buf.cap > self.max_slot_bytes {
            return false;
        }
        buf.clear();
        if slot >= self.slots.len() {
            let new_len = slot.checked_add(1).expect("buffer pool slot overflow");
            self.slots.resize_with(new_len, || None);
        }
        if let Some(existing) = &self.slots[slot]
            && buf.align_log2 < existing.align_log2
        {
            return false;
        }
        self.slots[slot] = Some(buf);
        true
    }

    /// Attempts to reclaim `raw` via [`RawBuf::try_into_spare`] and place it in
    /// `slot`. Returns `true` if the buffer was retained.
    pub fn try_recycle(&mut self, slot: usize, raw: RawBuf) -> bool {
        let Ok(spare) = raw.try_into_spare() else {
            return false;
        };
        self.put(slot, spare)
    }

    #[inline]
    pub(crate) fn try_recycle_slot(&mut self, column: usize, slot: PoolSlot, raw: RawBuf) -> bool {
        slot.index(column)
            .is_some_and(|idx| self.try_recycle(idx, raw))
    }

    /// Consumes `batch` and reclaims uniquely owned leaf buffers into each
    /// top-level column's typed pool slots.
    pub fn recycle_batch(&mut self, batch: crate::IrBatch) {
        batch.recycle_into(self);
    }

    /// Consumes `col` and reclaims its uniquely owned leaf buffers into
    /// `column`'s typed pool slots.
    pub fn recycle_column(&mut self, column: usize, col: crate::IrColumn) {
        col.drain_slots(&mut |slot, raw| self.try_recycle_slot(column, slot, raw));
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

/// Immutable contiguous scalar values in native byte order.
///
/// This is a transparent typed wrapper over [`RawBuf`]. Alignment and element
/// stride are checked on construction, so [`Self::as_slice`] is infallible,
/// while cloning, dropping, and promotion share [`RawBuf`]'s non-generic
/// implementation.
#[repr(transparent)]
pub struct IrBuf<T: Scalar>(RawBuf, PhantomData<[T]>);

impl<T: Scalar> IrBuf<T> {
    /// Wraps `vec` without allocating a control block or touching atomics.
    #[inline]
    #[must_use]
    pub fn from_vec(vec: Vec<T>) -> Self {
        Self(RawBuf::from_vec(vec), PhantomData)
    }

    /// An empty buffer with no heap allocation.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self(RawBuf::empty(), PhantomData)
    }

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

    /// Borrows the underlying untyped [`RawBuf`].
    #[inline]
    #[must_use]
    pub const fn as_raw(&self) -> &RawBuf {
        &self.0
    }

    /// Unwraps the underlying [`RawBuf`] without copying or promoting.
    #[inline]
    #[must_use]
    pub fn into_raw(self) -> RawBuf {
        self.0
    }

    /// Borrows the contiguous slice of elements.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        if self.0.byte_len == 0 {
            return &[];
        }
        // SAFETY: `from_vec` and `RawBuf::try_into_typed` guarantee that a
        // non-empty buffer is aligned for `T`, has a byte length divisible by
        // `size_of::<T>()`, and points to initialized immutable bytes.
        unsafe {
            std::slice::from_raw_parts(
                self.0.ptr.as_ptr().cast::<T>(),
                self.0.byte_len / size_of::<T>(),
            )
        }
    }

    /// Number of elements in this buffer.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.byte_len / size_of::<T>()
    }

    /// Whether this buffer has no elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.byte_len == 0
    }

    /// The identity of the backing allocation, shared across all clones and
    /// slices. Promotes an inline buffer on first call.
    #[inline]
    #[must_use]
    pub fn alloc_id(&self) -> AllocId {
        self.0.alloc_id()
    }

    /// Coordinates of this byte window relative to the backing allocation, or
    /// `None` if the owner's reported coordinates would overflow.
    #[inline]
    #[must_use]
    pub fn allocation_range(&self) -> Option<Range<usize>> {
        self.0.allocation_range()
    }

    /// Estimated bytes retained by the backing allocation, without promoting an
    /// unshared buffer.
    #[inline]
    #[must_use]
    pub fn allocation_size(&self) -> usize {
        self.0.allocation_size()
    }

    /// Consumes this buffer as an `IrBuf<u8>` without copying or promoting.
    #[inline]
    #[must_use]
    pub fn into_byte_buf(self) -> IrBuf<u8> {
        IrBuf(self.0, PhantomData)
    }

    /// The byte window as a `bytes::Bytes` when backed by `bytes::Bytes`.
    #[inline]
    #[must_use]
    pub fn as_bytes_if_bytes(&self) -> Option<Bytes> {
        self.0.as_bytes_if_bytes()
    }

    /// The full underlying `bytes::Bytes` view of this buffer's owner without
    /// slicing to this window, when backed by `bytes::Bytes`.
    #[inline]
    #[must_use]
    pub fn owner_bytes_if_bytes(&self) -> Option<Bytes> {
        self.0.owner_bytes_if_bytes()
    }

    /// [`Self::as_bytes_if_bytes`] by value.
    #[inline]
    #[must_use]
    pub fn into_bytes(self) -> Option<Bytes> {
        self.0.as_bytes_if_bytes()
    }

    /// Recovers the underlying `Vec<T>` without copying if this buffer owns the
    /// whole allocation exclusively with matching alignment and stride.
    ///
    /// # Errors
    ///
    /// Returns `self` unchanged for non-empty buffers that cannot be reclaimed.
    #[inline]
    pub fn try_into_vec(self) -> std::result::Result<Vec<T>, Self> {
        self.0.try_into_vec().map_err(|raw| Self(raw, PhantomData))
    }
}

impl IrBuf<u8> {
    /// A byte buffer over `owner` stored in a single shared control block.
    #[must_use]
    pub fn from_typed_owner<O: BufOwner>(owner: O) -> Self {
        Self(RawBuf::from_typed_owner(owner), PhantomData)
    }

    /// Borrows the raw bytes.
    #[inline]
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.0.as_bytes()
    }

    /// The byte offset in the owner's view where this window begins.
    #[inline]
    #[must_use]
    pub fn offset(&self) -> usize {
        self.0.offset()
    }

    /// The byte subrange `range` of this buffer, in O(1).
    ///
    /// # Panics
    ///
    /// Panics if the range is past the end; [`Self::try_slice`] returns an
    /// error instead.
    #[must_use]
    pub fn slice(&self, range: Range<usize>) -> Self {
        Self(self.0.slice(range), PhantomData)
    }

    /// [`Self::slice`] that reports a range past the end.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `range` is out of bounds.
    pub fn try_slice(&self, range: Range<usize>) -> Result<Self> {
        self.0.try_slice(range).map(|raw| Self(raw, PhantomData))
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
        self.0.try_into_typed()
    }
}

impl<T: Scalar> Clone for IrBuf<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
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
        Self(raw, PhantomData)
    }
}

impl From<IrBuf<u8>> for RawBuf {
    #[inline]
    fn from(buf: IrBuf<u8>) -> Self {
        buf.0
    }
}

impl From<Bytes> for IrBuf<u8> {
    #[inline]
    fn from(bytes: Bytes) -> Self {
        Self(RawBuf::from(bytes), PhantomData)
    }
}

impl From<&'static [u8]> for IrBuf<u8> {
    #[inline]
    fn from(bytes: &'static [u8]) -> Self {
        Self(RawBuf::from(bytes), PhantomData)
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
            .field("shared", &self.0.shared.get().is_some())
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
mod tests {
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
        assert_eq!(slice.clone().into_bytes().unwrap(), got);
        assert_eq!(IrBuf::from_vec(vec![1]).into_bytes(), None);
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
        assert!(matches!(raw.shared.get(), Some(SharedBuf::Bytes { .. })));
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
    fn buf_pool_put_preserves_higher_alignment() {
        let mut pool = BufPool::with_max_slot_bytes(1024);
        let wide = Vec::<i64>::with_capacity(8);
        let wide_ptr = wide.as_ptr();
        assert!(pool.put(0, InitBuf::from_vec(wide).unwrap()));

        // Lower-aligned allocation must not evict the stricter-aligned cached buffer.
        let narrow = Vec::<crate::column::DayTime>::with_capacity(8);
        if align_of::<crate::column::DayTime>() < align_of::<i64>() {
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

        let over = RawBuf::from_typed_owner(OverAligned(vec![10, 20, 30]));
        assert_eq!(over.as_bytes(), &[10, 20, 30]);
        let over_clone = over.clone();
        drop(over);
        assert_eq!(over_clone.as_bytes(), &[10, 20, 30]);

        let zst = RawBuf::from_typed_owner(EmptyZstOwner);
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
        assert!(values.0.shared.get().is_none());
        assert_eq!(values.as_slice(), &[10, 20, 30]);
        assert_eq!(values.allocation_size(), cap * size_of::<i32>());
        assert_eq!(values.as_bytes_if_bytes(), None);
        assert!(values.0.shared.get().is_none());
        let as_u32 = values.into_raw().try_into_typed::<u32>().unwrap();
        assert!(as_u32.0.shared.get().is_none());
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
        let external = IrBuf::from_typed_owner(vec![1u8, 2, 3, 4]);
        assert!(external.try_into_vec().is_err());

        let base = IrBuf::from_vec(vec![1_u32, 2, 3, 4]).into_byte_buf();
        let offset_view = base.slice(4..12).try_cast::<u32>().unwrap();
        drop(base);
        assert!(offset_view.try_into_vec().is_err());

        let retyped = IrBuf::from_vec(vec![1_u32, 2]).into_byte_buf();
        assert!(retyped.try_into_vec().is_err());
    }

    #[test]
    fn try_into_spare_reclaims_sliced_allocation_and_pools_by_layout() {
        let mut raw = Vec::with_capacity(16);
        raw.extend(0_i32..8);
        let base_ptr = raw.as_ptr();
        let buf = RawBuf::from_vec(raw);
        let tail = buf.slice(8..24);
        assert!(buf.try_into_spare().is_err());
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

        assert!(RawBuf::empty().try_into_spare().is_err());
        assert!(
            RawBuf::from(Bytes::from_static(b"abcd"))
                .try_into_spare()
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
        assert!(empty_wide.0.shared.get().is_none());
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
