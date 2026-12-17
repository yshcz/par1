//! Private-field allocation and lazy-sharing core for [`RawBuf`], [`InitBuf`], and [`IrBuf`].

use std::alloc::{self, Layout};
use std::marker::PhantomData;
use std::mem::{self, ManuallyDrop, MaybeUninit};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::ptr::{self, NonNull};
use std::sync::{Arc, OnceLock};

use bytes::Bytes;

use super::{AllocId, MAX_BUF_ALIGN};
use crate::error::{IrError, Result};
use crate::scalar::Scalar;

const MAX_BUF_ALIGN_LOG2: u8 = 6;

#[inline]
const fn align_from_log2(align_log2: u8) -> usize {
    1usize << align_log2
}

#[inline]
const fn dangling_aligned(align_log2: u8) -> NonNull<u8> {
    let align = NonZeroUsize::new(align_from_log2(align_log2)).expect("power of two is non-zero");
    NonNull::new(ptr::without_provenance_mut(align.get())).expect("non-zero address is non-null")
}

#[inline]
fn vec_into_raw_parts<T>(vec: Vec<T>) -> (*mut T, usize, usize) {
    let mut vec = ManuallyDrop::new(vec);
    (vec.as_mut_ptr(), vec.len(), vec.capacity())
}

#[inline]
pub(super) const fn max_cap_for_align(align: usize) -> usize {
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
#[expect(
    unsafe_code,
    reason = "defines the stable immutable external allocation ownership contract"
)]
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
#[expect(unsafe_code, reason = "Vec<u8> satisfies BufOwner invariants")]
unsafe impl BufOwner for Vec<u8> {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }
}

// SAFETY: `bytes::Bytes` is reference-counted, immutable, and address-stable
// across moves; `clone()` shares independent ownership of the exact same slice.
#[expect(unsafe_code, reason = "bytes::Bytes satisfies BufOwner invariants")]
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
#[expect(
    unsafe_code,
    reason = "static byte slice satisfies BufOwner invariants"
)]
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
#[expect(
    unsafe_code,
    reason = "releases a uniquely owned global allocation for RawBuf/InitBuf"
)]
unsafe fn dealloc_raw(ptr: NonNull<u8>, byte_cap: usize, align_log2: u8) {
    if byte_cap != 0 {
        // SAFETY: [caller] caller transfers sole ownership of the global
        // allocation and `align_log2` was derived from a valid power-of-two alignment.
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
#[expect(unsafe_code, reason = "OwnedBytes owns an immutable Send allocation")]
unsafe impl Send for OwnedBytes {}
#[expect(
    unsafe_code,
    reason = "OwnedBytes exposes only immutable bytes while shared"
)]
unsafe impl Sync for OwnedBytes {}

impl OwnedBytes {
    #[inline]
    #[expect(
        unsafe_code,
        reason = "borrows initialized prefix of OwnedBytes allocation"
    )]
    fn bytes(&self) -> &[u8] {
        // SAFETY: [invariant] `self.ptr` is valid for reads of `self.byte_len`
        // initialized immutable bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.byte_len) }
    }
}

impl Drop for OwnedBytes {
    #[inline]
    #[expect(unsafe_code, reason = "drops sole backing allocation of OwnedBytes")]
    fn drop(&mut self) {
        // SAFETY: [invariant] `(ptr, byte_cap, 1 << align_log2)` came from a
        // live global allocation and `OwnedBytes` holds sole deallocation responsibility.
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
#[expect(
    unsafe_code,
    reason = "RawBuf bytes are immutable and promotion uses OnceLock"
)]
unsafe impl Send for RawBuf {}
#[expect(
    unsafe_code,
    reason = "RawBuf bytes are immutable and promotion uses OnceLock"
)]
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
        let (ptr, len, cap) = vec_into_raw_parts(vec);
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
    #[expect(unsafe_code, reason = "borrows initialized immutable window of RawBuf")]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: [invariant] `self.ptr` is non-null, byte-aligned, and points to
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

    #[inline]
    pub(super) fn is_shared(&self) -> bool {
        self.shared.get().is_some()
    }

    #[cfg(test)]
    pub(super) fn is_bytes_shared(&self) -> bool {
        matches!(self.shared.get(), Some(SharedBuf::Bytes { .. }))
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
            // SAFETY: [local] `slot` was just fully initialized above.
            #[expect(
                unsafe_code,
                reason = "finalizes Arc::new_uninit initialized right above"
            )]
            let initialized = unsafe { slot.assume_init() };
            SharedBuf::Owned(initialized)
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
        // SAFETY: [local] `range.start <= self.byte_len`, so `add` remains within or
        // one byte past the allocation kept alive by `shared`.
        #[expect(unsafe_code, reason = "offsets RawBuf window pointer within bounds")]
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

    fn matches_reclaim(
        owner: &OwnedBytes,
        view_ptr: NonNull<u8>,
        view_len: usize,
        vec_layout: Option<(usize, usize)>,
    ) -> bool {
        match vec_layout {
            None => owner.byte_cap != 0,
            Some((align, elem_size)) => {
                ptr::eq(view_ptr.as_ptr(), owner.ptr.as_ptr())
                    && align_from_log2(owner.align_log2) == align
                    && view_len.is_multiple_of(elem_size)
                    && owner.byte_cap.is_multiple_of(elem_size)
            }
        }
    }

    fn try_take_owned_bytes(
        mut self,
        vec_layout: Option<(usize, usize)>,
    ) -> std::result::Result<(OwnedBytes, usize), Self> {
        let Some(shared) = self.shared.get_mut() else {
            let owner = ManuallyDrop::new(OwnedBytes {
                ptr: self.ptr,
                byte_len: self.byte_len,
                byte_cap: self.byte_cap,
                align_log2: self.align_log2,
            });
            if !Self::matches_reclaim(&owner, self.ptr, self.byte_len, vec_layout) {
                return Err(self);
            }
            let byte_len = self.byte_len;
            mem::forget(self);
            return Ok((ManuallyDrop::into_inner(owner), byte_len));
        };
        let SharedBuf::Owned(arc) = shared else {
            return Err(self);
        };
        if Arc::strong_count(arc) != 1
            || !Self::matches_reclaim(&arc.owner, self.ptr, self.byte_len, vec_layout)
        {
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
        match self.try_take_owned_bytes(Some((align_of::<T>(), size_of::<T>()))) {
            Ok((owner, view_len)) => {
                let owner = ManuallyDrop::new(owner);
                if owner.byte_cap == 0 {
                    return Ok(Vec::new());
                }
                let len = view_len / size_of::<T>();
                let cap = owner.byte_cap / size_of::<T>();
                // SAFETY: [invariant] `owner` had sole ownership of a global allocation at
                // `owner.ptr` with alignment `align_of::<T>()` and size
                // `cap * size_of::<T>()`. The prefix of `len` elements is
                // initialized and `T: Scalar` has no padding or invalid bits.
                #[expect(
                    unsafe_code,
                    reason = "reconstructs Vec from uniquely owned global allocation"
                )]
                let vec = unsafe { Vec::from_raw_parts(owner.ptr.as_ptr().cast::<T>(), len, cap) };
                Ok(vec)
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
        let (owner, _) = self.try_take_owned_bytes(None)?;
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
    #[expect(unsafe_code, reason = "drops unpromoted inline RawBuf allocation")]
    fn drop(&mut self) {
        if self.shared.get_mut().is_none() {
            // SAFETY: [invariant] `self.shared` is uninitialized and exclusive `&mut self`
            // guarantees sole ownership of `(ptr, byte_cap, 1 << align_log2)`.
            unsafe { dealloc_raw(self.ptr, self.byte_cap, self.align_log2) };
        }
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
#[expect(unsafe_code, reason = "InitBuf uniquely owns its raw byte allocation")]
unsafe impl Send for InitBuf {}
// SAFETY: `&InitBuf` exposes only immutable metadata and initialized bytes.
#[expect(
    unsafe_code,
    reason = "&InitBuf exposes only immutable metadata and initialized bytes"
)]
unsafe impl Sync for InitBuf {}

impl InitBuf {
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
        // SAFETY: [local] `layout.size() > 0` as guaranteed by `aligned_layout`.
        #[expect(unsafe_code, reason = "allocates aligned backing memory for InitBuf")]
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
        let (ptr, len, cap) = vec_into_raw_parts(vec);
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

    pub(super) fn grow_to(&mut self, min_cap: usize, exact: bool) -> Result<()> {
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
            // SAFETY: [local] `new_layout.size() > 0`.
            #[expect(unsafe_code, reason = "allocates initial aligned buffer storage")]
            unsafe {
                alloc::alloc(new_layout)
            }
        } else {
            // SAFETY: [invariant] `self.ptr` owns a live global allocation of
            // `(self.cap, align)`, and `new_layout` is a valid non-zero layout
            // with the same alignment whose size fits within `isize::MAX`.
            #[expect(
                unsafe_code,
                reason = "grows aligned InitBuf global allocation in place"
            )]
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
        // SAFETY: [invariant] `len <= self.init_len <= self.cap`, so `[0..len)` is inside
        // the live allocation and initialized.
        #[expect(unsafe_code, reason = "borrows initialized prefix of InitBuf")]
        unsafe {
            std::slice::from_raw_parts(self.ptr.as_ptr(), len)
        }
    }

    /// Mutable slice over initialized prefix `[0..len)`.
    ///
    /// # Panics
    ///
    /// Panics if `len > self.init_len()`.
    #[inline]
    #[must_use]
    pub fn as_init_slice_mut(&mut self, len: usize) -> &mut [u8] {
        assert!(
            len <= self.init_len,
            "requested initialized slice {len} exceeds init_len {}",
            self.init_len
        );
        if len == 0 {
            return &mut [];
        }
        // SAFETY: [invariant] `len <= self.init_len <= self.cap`, so `[0..len)`
        // is inside the live allocation, initialized, and exclusively borrowed
        // by `&mut self`.
        #[expect(unsafe_code, reason = "borrows initialized prefix of InitBuf mutably")]
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr(), len)
        }
    }

    /// Copies `prefix` into `[0..prefix.len())` and invokes `fill` to
    /// initialize `[prefix.len()..len)` in place.
    ///
    /// Before calling `fill`, [`Self::init_len`] is lowered to `prefix.len()`
    /// (and [`Self::len`] is clamped to it) so an error or panic in `fill`
    /// never leaves stale initialization claims over `[prefix.len()..len)`.
    /// `fill` is always invoked even when `prefix.len() == len` so compressed
    /// zero-byte payloads are still validated.
    ///
    /// On `Ok`, `fill` must return the entire initialized slice covering the
    /// exact tail slice handed to it; [`Self::init_len`] then advances to at
    /// least `len` (preserving any previously initialized bytes past `len`).
    ///
    /// # Errors
    ///
    /// Propagates any error returned by `fill` with [`Self::init_len`] left at
    /// `prefix.len()`.
    ///
    /// # Panics
    ///
    /// Panics if `prefix.len() > len`, `len > self.capacity()`, or `fill`
    /// returns a slice that does not cover the provided tail.
    #[inline]
    pub fn try_init_after_prefix<E>(
        &mut self,
        prefix: &[u8],
        len: usize,
        fill: impl for<'a> FnOnce(&'a mut [MaybeUninit<u8>]) -> std::result::Result<&'a mut [u8], E>,
    ) -> std::result::Result<(), E> {
        let prefix_len = prefix.len();
        assert!(
            prefix_len <= len,
            "prefix of {prefix_len} bytes exceeds target length {len}"
        );
        assert!(
            len <= self.cap,
            "target length {len} exceeds capacity {}",
            self.cap
        );
        self.write_prefix(prefix);
        let prev_init = self.init_len;
        // Lower the high-water mark before handing out `&mut [MaybeUninit<u8>]`
        // so returning `Err` or unwinding cannot leave stale `init_len` over
        // bytes `fill` may have overwritten with uninitialized data.
        self.init_len = prefix_len;
        if self.len > prefix_len {
            self.len = prefix_len;
        }
        let tail_len = len - prefix_len;
        if tail_len == 0 {
            let initialized = fill(&mut [])?;
            assert!(
                initialized.is_empty(),
                "initializer returned {} bytes for empty tail",
                initialized.len()
            );
            self.init_len = prev_init.max(len);
            return Ok(());
        }
        // SAFETY: [local] `prefix_len < len <= self.cap`, so `[0..len)` lies
        // inside the live allocation and `&mut self` grants exclusive access.
        // Only the `[prefix_len..len)` subslice is exposed to `fill`.
        #[expect(
            unsafe_code,
            reason = "borrows uninitialized tail of InitBuf after lowering init_len"
        )]
        let full = unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<MaybeUninit<u8>>(), len)
        };
        let tail = &mut full[prefix_len..];
        let base_addr = tail.as_ptr().addr();
        let initialized = fill(tail)?;
        assert!(
            initialized.len() == tail_len && initialized.as_ptr().addr() == base_addr,
            "initializer returned a slice that does not cover the provided tail"
        );
        self.init_len = prev_init.max(len);
        Ok(())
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
    #[expect(
        unsafe_code,
        reason = "exposes mutable MaybeUninit view over InitBuf storage"
    )]
    pub unsafe fn spare_uninit_mut(&mut self, len: usize) -> &mut [MaybeUninit<u8>] {
        assert!(
            len <= self.cap,
            "requested uninit slice {len} exceeds capacity {}",
            self.cap
        );
        if len == 0 {
            return &mut [];
        }
        // SAFETY: [local] `len <= self.cap` and `&mut self` grants exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast::<MaybeUninit<u8>>(), len) }
    }

    /// Records that the first `n` bytes are initialized (`n <= self.capacity()`),
    /// clamping [`Self::len`] to `n` if `n < self.len()`.
    ///
    /// # Safety
    ///
    /// `n <= self.capacity()` and every byte in `[0..n)` must be initialized.
    #[inline]
    #[expect(
        unsafe_code,
        reason = "advances InitBuf initialized prefix after external writes"
    )]
    pub unsafe fn set_init_len(&mut self, n: usize) {
        debug_assert!(n <= self.cap);
        self.init_len = n;
        if self.len > n {
            self.len = n;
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
            // SAFETY: [local] `prefix.len() <= self.cap` and `&mut self` forbids aliasing.
            #[expect(unsafe_code, reason = "copies initialized prefix into InitBuf storage")]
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
        // SAFETY: [local] `try_reserve` guarantees `self.len + src.len() <= self.cap`
        // and `&mut self` forbids aliasing with `src`.
        #[expect(
            unsafe_code,
            reason = "appends slice bytes into reserved InitBuf capacity"
        )]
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
            // SAFETY: [local] `start < len <= self.cap` and `&mut self` grants exclusive access.
            #[expect(
                unsafe_code,
                reason = "zero-initializes uninitialized InitBuf tail bytes"
            )]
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
        // SAFETY: [invariant] `ptr` is uniquely owned and allocated with alignment
        // `align_of::<T>()` and non-zero size `cap * size_of::<T>()`; length is 0.
        #[expect(
            unsafe_code,
            reason = "converts uniquely owned InitBuf capacity into empty Vec"
        )]
        let vec = unsafe { Vec::from_raw_parts(ptr, 0, cap) };
        Ok(vec)
    }
}

impl Drop for InitBuf {
    #[inline]
    #[expect(unsafe_code, reason = "drops uniquely owned InitBuf allocation")]
    fn drop(&mut self) {
        // SAFETY: [invariant] `self` uniquely owns the global allocation described by
        // `(ptr, cap, 1 << align_log2)` when `cap != 0`.
        unsafe { dealloc_raw(self.ptr, self.cap, self.align_log2) };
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
        // SAFETY: [invariant] `from_vec` and `RawBuf::try_into_typed` guarantee that a
        // non-empty buffer is aligned for `T`, has a byte length divisible by
        // `size_of::<T>()`, and points to initialized immutable bytes.
        #[expect(
            unsafe_code,
            reason = "borrows validated aligned Scalar slice of IrBuf"
        )]
        unsafe {
            std::slice::from_raw_parts(
                self.0.ptr.as_ptr().cast::<T>(),
                self.0.byte_len / size_of::<T>(),
            )
        }
    }

    /// Consumes this buffer as an `IrBuf<u8>` without copying or promoting.
    #[inline]
    #[must_use]
    pub fn into_byte_buf(self) -> IrBuf<u8> {
        IrBuf(self.0, PhantomData)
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

impl<T: Scalar> Clone for IrBuf<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}
