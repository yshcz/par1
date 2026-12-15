//! Immutable contiguous buffers that defer reference counting until shared.
//!
//! A buffer created from a `Vec<T>` stays uniquely owned until it is cloned,
//! sliced, cast to another element type, or asked for an [`AllocId`], when it
//! moves behind a reference count without copying. External allocations such
//! as `arrow_buffer::Buffer` or `bytes::Bytes` plug in through [`BufOwner`].

use std::any::TypeId;
use std::fmt;
use std::mem::{self, ManuallyDrop};
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use bytes::Bytes;

use crate::column::Scalar;
use crate::error::{IrError, Result};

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
    pub fn fresh() -> Self {
        Self(
            NEXT_ALLOC_ID
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .expect("allocation identity space exhausted"),
        )
    }
}

impl fmt::Display for AllocId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The external allocation behind an [`IrBuf`].
///
/// A buffer that wraps another library's allocation, such as
/// `arrow_buffer::Buffer`, implements this trait instead of copying its bytes.
pub trait BufOwner: Send + Sync + 'static {
    /// The owner's stable, immutable byte view.
    ///
    /// Every call must return the same start address, length, and contents
    /// for the lifetime of the owner, including through concurrent calls.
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
    ///
    /// A returned `Bytes` must have the same start address, length, and
    /// backing allocation as that view, and keep it alive independently.
    /// [`IrBuf::as_bytes_if_bytes`] applies the buffer's window to it.
    fn as_bytes(&self) -> Option<Bytes> {
        None
    }
}

impl BufOwner for Vec<u8> {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }
}

impl BufOwner for Bytes {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }

    #[inline]
    fn as_bytes(&self) -> Option<Bytes> {
        Some(self.clone())
    }
}

impl BufOwner for &'static [u8] {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }
}

struct DynOwner(Arc<dyn BufOwner>);

impl BufOwner for DynOwner {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self.0.bytes()
    }

    #[inline]
    fn allocation_offset(&self) -> usize {
        self.0.allocation_offset()
    }

    #[inline]
    fn allocation_size(&self) -> usize {
        self.0.allocation_size()
    }

    #[inline]
    fn as_bytes(&self) -> Option<Bytes> {
        self.0.as_bytes()
    }
}

struct RawVecOwner<T: Scalar> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
}

// SAFETY: `T: Scalar` is `Copy + Send + Sync + 'static`. The owner holds sole
// deallocation responsibility for `(ptr, len, cap)` and exposes only immutable
// byte slices covering `0..len`.
unsafe impl<T: Scalar> Send for RawVecOwner<T> {}
unsafe impl<T: Scalar> Sync for RawVecOwner<T> {}

impl<T: Scalar> RawVecOwner<T> {
    fn take(&mut self) -> Vec<T> {
        let ptr = self.ptr.as_ptr();
        let len = self.len;
        let cap = self.cap;
        self.ptr = NonNull::dangling();
        self.len = 0;
        self.cap = 0;
        // SAFETY: `(ptr, len, cap)` originated from a live `Vec<T>` wrapped in
        // `ManuallyDrop`, and zeroing `len` and `cap` makes `Drop` a no-op.
        unsafe { Vec::from_raw_parts(ptr, len, cap) }
    }
}

impl<T: Scalar> Drop for RawVecOwner<T> {
    fn drop(&mut self) {
        if self.cap != 0 {
            drop(self.take());
        }
    }
}

impl<T: Scalar> BufOwner for RawVecOwner<T> {
    #[inline]
    fn bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is aligned and points to `self.len` initialized
        // elements for the lifetime of `self`.
        let slice = unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) };
        T::as_bytes(slice)
    }

    #[inline]
    fn allocation_size(&self) -> usize {
        self.cap * size_of::<T>()
    }
}

struct SharedAlloc<O: ?Sized = dyn BufOwner> {
    alloc_id: AllocId,
    owner_type: TypeId,
    owner: O,
}

impl SharedAlloc<dyn BufOwner> {
    #[inline]
    fn new<O: BufOwner + 'static>(owner: O, alloc_id: AllocId) -> Arc<Self> {
        let alloc: Arc<SharedAlloc<O>> = Arc::new(SharedAlloc {
            alloc_id,
            owner_type: TypeId::of::<O>(),
            owner,
        });
        alloc
    }

    #[inline]
    fn from_arc(owner: Arc<dyn BufOwner>, alloc_id: AllocId) -> Arc<Self> {
        Self::new(DynOwner(owner), alloc_id)
    }

    #[inline]
    const fn alloc_id(&self) -> AllocId {
        self.alloc_id
    }

    #[inline]
    fn owner(&self) -> &dyn BufOwner {
        &self.owner
    }

    #[inline]
    fn owner_is<O: BufOwner + 'static>(&self) -> bool {
        self.owner_type == TypeId::of::<O>()
    }

    fn try_unwrap_owner<O: BufOwner + 'static>(
        this: Arc<Self>,
    ) -> std::result::Result<O, Arc<Self>> {
        if this.owner_type != TypeId::of::<O>() {
            return Err(this);
        }
        // SAFETY: `SharedAlloc::new` is the only constructor and records the
        // exact concrete tail type `O` used to allocate the `Arc`.
        let typed: Arc<SharedAlloc<O>> =
            unsafe { Arc::from_raw(Arc::into_raw(this).cast::<SharedAlloc<O>>()) };
        match Arc::try_unwrap(typed) {
            Ok(alloc) => Ok(alloc.owner),
            Err(typed) => Err(typed),
        }
    }
}

fn byte_offset_in<T: Scalar>(alloc: &SharedAlloc, ptr: NonNull<T>, len: usize) -> usize {
    let owner_bytes = alloc.owner().bytes();
    let base = owner_bytes.as_ptr() as usize;
    if len == 0 {
        (ptr.as_ptr() as usize)
            .checked_sub(base)
            .filter(|&off| off <= owner_bytes.len())
            .unwrap_or(0)
    } else {
        (ptr.as_ptr() as usize) - base
    }
}

/// Immutable contiguous values in native byte order.
///
/// Alignment and element completeness are validated on construction, so
/// [`Self::as_slice`] is infallible. Cloning never copies elements: a buffer
/// built with [`Self::from_vec`] stays unshared (no control block or atomic
/// operations) until it is cloned, sliced, retyped, or queried for an
/// [`AllocId`]. External byte allocations enter through [`IrBuf::from_owner`]
/// and [`IrBuf::from_owner_range`].
pub struct IrBuf<T: Scalar> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    shared: OnceLock<Arc<SharedAlloc>>,
}

// SAFETY: `T: Scalar` is `Copy + Send + Sync + 'static`. `ptr`, `len`, and
// `cap` never change after construction, elements are only exposed through
// shared references while live, and lazy promotion is synchronized by
// `OnceLock`.
unsafe impl<T: Scalar> Send for IrBuf<T> {}
unsafe impl<T: Scalar> Sync for IrBuf<T> {}

impl<T: Scalar> IrBuf<T> {
    /// Wraps `vec` without allocating a control block or touching atomics.
    #[inline]
    #[must_use]
    pub fn from_vec(vec: Vec<T>) -> Self {
        let mut vec = ManuallyDrop::new(vec);
        let len = vec.len();
        let cap = vec.capacity();
        // Acquire `as_mut_ptr` after reading `len` and `capacity` to preserve
        // its raw mutable provenance until `try_into_vec` or `Drop`.
        let ptr = NonNull::new(vec.as_mut_ptr()).expect("Vec pointer is non-null");
        Self {
            ptr,
            len,
            cap,
            shared: OnceLock::new(),
        }
    }

    /// An empty buffer with no heap allocation.
    #[inline]
    #[must_use]
    pub fn empty() -> Self {
        Self::from_vec(Vec::new())
    }

    /// Borrows the contiguous slice of validated elements.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `self.ptr` is aligned and points to `self.len` initialized
        // elements kept alive either inline (when `self.shared` is empty) or by
        // the `Arc` stored inside `self.shared`.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Number of elements in this buffer.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether this buffer has no elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    const fn raw_vec_owner(&self) -> RawVecOwner<T> {
        RawVecOwner {
            ptr: self.ptr,
            len: self.len,
            cap: self.cap,
        }
    }

    #[inline]
    fn ensure_shared(&self) -> &Arc<SharedAlloc> {
        self.shared
            .get_or_init(|| SharedAlloc::new(self.raw_vec_owner(), AllocId::fresh()))
    }

    /// The identity of the backing allocation, shared across all clones and
    /// slices. Promotes an inline buffer on first call.
    #[inline]
    #[must_use]
    pub fn alloc_id(&self) -> AllocId {
        self.ensure_shared().alloc_id()
    }

    /// Coordinates of this byte window relative to the backing allocation, or
    /// `None` if the owner's reported coordinates would overflow.
    #[must_use]
    pub fn allocation_range(&self) -> Option<Range<usize>> {
        let alloc = self.ensure_shared();
        let offset = byte_offset_in(alloc, self.ptr, self.len);
        let byte_len = self.len.checked_mul(size_of::<T>())?;
        let start = alloc.owner().allocation_offset().checked_add(offset)?;
        Some(start..start.checked_add(byte_len)?)
    }

    /// Estimated bytes retained by the backing allocation, without promoting an
    /// unshared buffer.
    #[inline]
    #[must_use]
    pub fn allocation_size(&self) -> usize {
        match self.shared.get() {
            Some(alloc) => alloc.owner().allocation_size(),
            None => self.cap.saturating_mul(size_of::<T>()),
        }
    }

    /// Shares the raw bytes of this buffer as an `IrBuf<u8>` without copying.
    #[must_use]
    pub fn as_byte_buf(&self) -> IrBuf<u8> {
        let alloc = Arc::clone(self.ensure_shared());
        IrBuf {
            ptr: self.ptr.cast::<u8>(),
            len: self.len * size_of::<T>(),
            cap: 0,
            shared: OnceLock::from(alloc),
        }
    }

    /// Consumes this buffer as an `IrBuf<u8>` without copying or bumping the
    /// reference count when already promoted.
    #[must_use]
    pub fn into_byte_buf(mut self) -> IrBuf<u8> {
        let alloc = match self.shared.take() {
            Some(alloc) => alloc,
            None => SharedAlloc::new(self.raw_vec_owner(), AllocId::fresh()),
        };
        let ptr = self.ptr.cast::<u8>();
        let len = self.len * size_of::<T>();
        mem::forget(self);
        IrBuf {
            ptr,
            len,
            cap: 0,
            shared: OnceLock::from(alloc),
        }
    }

    /// The byte window as a `bytes::Bytes` when backed by `bytes::Bytes`, with
    /// no copy, for `arrow_buffer::Buffer::from(Bytes)`.
    #[must_use]
    pub fn as_bytes_if_bytes(&self) -> Option<Bytes> {
        let alloc = self.shared.get()?;
        let bytes = alloc.owner().as_bytes()?;
        let offset = byte_offset_in(alloc, self.ptr, self.len);
        let byte_len = self.len * size_of::<T>();
        Some(bytes.slice(offset..offset + byte_len))
    }

    /// The full underlying `bytes::Bytes` view of this buffer's owner without
    /// slicing to this window, when backed by `bytes::Bytes`.
    ///
    /// Adapters may build one wrapper over the returned owner and reuse it
    /// across consecutive slices of the same backing page after checking
    /// pointer and length containment.
    #[inline]
    #[must_use]
    pub fn owner_bytes_if_bytes(&self) -> Option<Bytes> {
        self.shared.get()?.owner().as_bytes()
    }

    /// [`Self::as_bytes_if_bytes`] by value.
    #[must_use]
    pub fn into_bytes(self) -> Option<Bytes> {
        self.as_bytes_if_bytes()
    }

    /// Recovers the underlying `Vec<T>` without copying if this buffer owns the
    /// whole `Vec<T>` allocation exclusively.
    ///
    /// When the buffer was never promoted, this performs no atomic operations
    /// or heap allocations.
    ///
    /// # Errors
    ///
    /// Returns `self` unchanged if another handle shares the allocation, the
    /// buffer came from an external owner or a different element type, or this
    /// view starts past the start of the backing `Vec<T>`.
    pub fn try_into_vec(mut self) -> std::result::Result<Vec<T>, Self> {
        let Some(alloc) = self.shared.get_mut() else {
            let ptr = self.ptr.as_ptr();
            let len = self.len;
            let cap = self.cap;
            mem::forget(self);
            // SAFETY: `self.shared` is uninitialized and we hold `self` by
            // value, so `(ptr, len, cap)` is our exclusive `Vec<T>` allocation.
            return Ok(unsafe { Vec::from_raw_parts(ptr, len, cap) });
        };
        if Arc::strong_count(alloc) != 1
            || !alloc.owner_is::<RawVecOwner<T>>()
            || !std::ptr::eq(
                self.ptr.as_ptr().cast::<u8>(),
                alloc.owner().bytes().as_ptr(),
            )
        {
            return Err(self);
        }
        let alloc = self.shared.take().expect("checked initialized");
        match SharedAlloc::try_unwrap_owner::<RawVecOwner<T>>(alloc) {
            Ok(mut owner) => {
                let mut vec = owner.take();
                vec.truncate(self.len);
                mem::forget(self);
                Ok(vec)
            }
            Err(alloc) => {
                let _ = self.shared.set(alloc);
                Err(self)
            }
        }
    }
}

impl IrBuf<u8> {
    fn from_owned_alloc<O: BufOwner + 'static>(owner: O) -> Self {
        let alloc = SharedAlloc::new(owner, AllocId::fresh());
        let bytes = alloc.owner().bytes();
        let ptr = NonNull::from(bytes).cast::<u8>();
        let len = bytes.len();
        Self {
            ptr,
            len,
            cap: 0,
            shared: OnceLock::from(alloc),
        }
    }

    /// A byte buffer over `owner`, assigned a fresh allocation identity.
    #[must_use]
    pub fn from_owner(owner: Arc<dyn BufOwner>) -> Self {
        let alloc = SharedAlloc::from_arc(owner, AllocId::fresh());
        let bytes = alloc.owner().bytes();
        let ptr = NonNull::from(bytes).cast::<u8>();
        let len = bytes.len();
        Self {
            ptr,
            len,
            cap: 0,
            shared: OnceLock::from(alloc),
        }
    }

    /// The `len` bytes at `ptr` within `owner`, stamped with `alloc_id`.
    ///
    /// Reuse an `alloc_id` only for the same backing allocation and coordinate
    /// origin reported by [`BufOwner::allocation_offset`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::RowRange`] if `[ptr, ptr + len)` lies outside
    /// `owner.bytes()`.
    pub fn from_owner_range(
        ptr: *const u8,
        len: usize,
        alloc_id: AllocId,
        owner: Arc<dyn BufOwner>,
    ) -> Result<Self> {
        let bytes = owner.bytes();
        let base = bytes.as_ptr() as usize;
        let offset = (ptr as usize)
            .checked_sub(base)
            .filter(|&offset| offset <= bytes.len())
            .ok_or_else(|| IrError::row_range("buffer owner", 0, len, bytes.len()))?;
        if offset.checked_add(len).is_none_or(|end| end > bytes.len()) {
            return Err(IrError::row_range("buffer owner", offset, len, bytes.len()));
        }
        let alloc = SharedAlloc::from_arc(owner, alloc_id);
        let slice = &alloc.owner().bytes()[offset..offset + len];
        let ptr = NonNull::from(slice).cast::<u8>();
        Ok(Self {
            ptr,
            len,
            cap: 0,
            shared: OnceLock::from(alloc),
        })
    }

    /// Borrows the raw bytes.
    #[inline]
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.as_slice()
    }

    /// The byte offset in the owner's view where this window begins.
    #[inline]
    #[must_use]
    pub fn offset(&self) -> usize {
        match self.shared.get() {
            Some(alloc) => byte_offset_in(alloc, self.ptr, self.len),
            None => 0,
        }
    }

    /// The byte subrange `range` of this buffer, in O(1).
    ///
    /// # Panics
    ///
    /// Panics if the range is past the end; [`Self::try_slice`] returns an
    /// error instead.
    #[must_use]
    pub fn slice(&self, range: Range<usize>) -> Self {
        self.try_slice(range).expect("buffer slice is past the end")
    }

    /// [`Self::slice`] that reports a range past the end.
    pub fn try_slice(&self, range: Range<usize>) -> Result<Self> {
        if range.start > range.end || range.end > self.len {
            return Err(IrError::row_range(
                "buffer slice",
                range.start,
                range.len(),
                self.len,
            ));
        }
        let alloc = Arc::clone(self.ensure_shared());
        // SAFETY: `range.start <= self.len`, so the offset stays within (or one
        // byte past) the allocation pinned by `alloc`.
        let ptr = unsafe { self.ptr.add(range.start) };
        Ok(Self {
            ptr,
            len: range.len(),
            cap: 0,
            shared: OnceLock::from(alloc),
        })
    }

    /// Reinterprets these bytes as typed scalars without copying.
    ///
    /// # Errors
    ///
    /// Returns [`crate::IrErrorKind::Invalid`] if a non-empty buffer is misaligned for `T`
    /// or its byte length is not a multiple of `size_of::<T>()`.
    pub fn try_cast<T: Scalar>(mut self) -> Result<IrBuf<T>> {
        const { assert!(size_of::<T>() > 0) };
        let bytes = self.bytes();
        let byte_len = bytes.len();
        let ptr = if bytes.is_empty() {
            if (bytes.as_ptr() as usize).is_multiple_of(align_of::<T>()) {
                NonNull::from(bytes).cast::<T>()
            } else {
                NonNull::dangling()
            }
        } else {
            // SAFETY: `Scalar` is sealed to padding-free types with no invalid
            // bit patterns.
            let (head, slice, tail) = unsafe { bytes.align_to::<T>() };
            if !head.is_empty() || !tail.is_empty() {
                return Err(IrError::invalid("misaligned or partial shared scalars"));
            }
            NonNull::from(slice).cast::<T>()
        };
        // Promote an inline `Vec<u8>` before switching element type so
        // `RawVecOwner<u8>` drops the allocation with byte alignment.
        let alloc = match self.shared.take() {
            Some(alloc) => alloc,
            None => SharedAlloc::new(self.raw_vec_owner(), AllocId::fresh()),
        };
        mem::forget(self);
        Ok(IrBuf {
            ptr,
            len: byte_len / size_of::<T>(),
            cap: 0,
            shared: OnceLock::from(alloc),
        })
    }
}

impl<T: Scalar> Clone for IrBuf<T> {
    #[inline]
    fn clone(&self) -> Self {
        let alloc = Arc::clone(self.ensure_shared());
        Self {
            ptr: self.ptr,
            len: self.len,
            cap: 0,
            shared: OnceLock::from(alloc),
        }
    }
}

impl<T: Scalar> Drop for IrBuf<T> {
    #[inline]
    fn drop(&mut self) {
        if self.shared.get_mut().is_none() && self.cap != 0 {
            // SAFETY: `self.shared` is uninitialized and `Drop` has exclusive
            // access, so `(self.ptr, self.len, self.cap)` is still owned inline.
            unsafe {
                drop(Vec::from_raw_parts(self.ptr.as_ptr(), self.len, self.cap));
            }
        }
    }
}

impl<T: Scalar> From<Vec<T>> for IrBuf<T> {
    #[inline]
    fn from(vec: Vec<T>) -> Self {
        Self::from_vec(vec)
    }
}

impl From<Bytes> for IrBuf<u8> {
    #[inline]
    fn from(bytes: Bytes) -> Self {
        Self::from_owned_alloc(bytes)
    }
}

impl From<&'static [u8]> for IrBuf<u8> {
    #[inline]
    fn from(bytes: &'static [u8]) -> Self {
        Self::from_owned_alloc(bytes)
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
            .field("len", &self.len)
            .field("shared", &self.shared.get().is_some())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::thread;

    use super::*;
    use crate::column::{IrColumn, IrData, IrNulls};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn buffers_are_send_and_sync() {
        assert_send_sync::<IrBuf<u8>>();
        assert_send_sync::<IrBuf<i64>>();
        assert_send_sync::<AllocId>();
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
    fn owners_keep_their_identity() {
        let owner: Arc<dyn BufOwner> = Arc::new(vec![0u8, 1, 2, 3]);
        let bytes = owner.bytes();
        let id = AllocId::fresh();
        let buffer =
            IrBuf::from_owner_range(bytes[1..].as_ptr(), 3, id, Arc::clone(&owner)).unwrap();
        let sibling =
            IrBuf::from_owner_range(bytes[2..].as_ptr(), 2, id, Arc::clone(&owner)).unwrap();
        assert_eq!(buffer.bytes(), [1, 2, 3]);
        assert_eq!(buffer.alloc_id(), id);
        assert_eq!(sibling.alloc_id(), id);
        assert_eq!(sibling.offset(), buffer.slice(1..3).offset());
        assert_eq!(
            sibling.bytes().as_ptr(),
            buffer.slice(1..3).bytes().as_ptr()
        );
        assert!(
            IrBuf::from_owner_range(bytes.as_ptr().wrapping_add(5), 1, id, Arc::clone(&owner))
                .is_err()
        );
        assert!(IrBuf::from_owner_range(bytes.as_ptr(), 5, id, owner).is_err());
    }

    #[test]
    fn identities_are_unique_in_practice() {
        let a = IrBuf::from_vec(vec![0u8]);
        let b = IrBuf::from_vec(vec![0u8]);
        assert_ne!(a.alloc_id(), b.alloc_id());
        let adapter_id = AllocId::fresh();
        assert_ne!(adapter_id, a.alloc_id());
        assert_ne!(adapter_id, b.alloc_id());
    }

    #[test]
    fn unshared_vec_roundtrips_without_promotion() {
        let mut raw = Vec::with_capacity(32);
        raw.extend([10_i32, 20, 30]);
        let ptr = raw.as_ptr();
        let cap = raw.capacity();
        let values = IrBuf::from_vec(raw);
        assert!(values.shared.get().is_none());
        assert_eq!(values.as_slice(), &[10, 20, 30]);
        assert_eq!(values.allocation_size(), cap * size_of::<i32>());
        assert_eq!(values.as_bytes_if_bytes(), None);
        assert!(values.shared.get().is_none());
        let recovered = values.try_into_vec().expect("unique unshared vec");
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
        let external = IrBuf::from_owner(Arc::new(vec![1u8, 2, 3, 4]));
        assert!(external.try_into_vec().is_err());

        let base = IrBuf::from_vec(vec![1_u32, 2, 3, 4]).into_byte_buf();
        let offset_view = base.slice(4..12).try_cast::<u32>().unwrap();
        drop(base);
        assert!(offset_view.try_into_vec().is_err());

        let retyped = IrBuf::from_vec(vec![1_u32, 2]).into_byte_buf();
        assert!(retyped.try_into_vec().is_err());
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

        let raw = IrBuf::from_vec(vec![0u8; 8]);
        if (raw.bytes().as_ptr() as usize).is_multiple_of(align_of::<i32>()) {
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
        assert!(std::ptr::eq(borrowed.as_ptr(), peer.as_slice().as_ptr()));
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
    }

    #[test]
    fn concurrent_first_clone_promotes_once() {
        let values = Arc::new(IrBuf::from_vec((0_i32..64).collect()));
        let ptr = values.as_slice().as_ptr() as usize;
        let barrier = Arc::new(Barrier::new(8));
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let values = Arc::clone(&values);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    let cloned = (*values).clone();
                    assert_eq!(cloned.as_slice().as_ptr() as usize, ptr);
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

    #[test]
    fn cloning_column_shares_value_and_bitmap_allocations() {
        let mut values = Vec::with_capacity(32);
        values.extend([9_i32, 10, 20, 30, 40, 50]);
        let values_ptr = values.as_ptr();
        let values_cap = values.capacity();
        let mut bits = Vec::with_capacity(16);
        bits.push(0b0010_1010);
        let bits_ptr = bits.as_ptr();
        let bits_cap = bits.capacity();
        let nulls = IrNulls::new(IrBuf::from_vec(bits), 1, 5, Some(2)).unwrap();
        let column =
            IrColumn::new(IrData::Int32(IrBuf::from_vec(values)), 1, 5, Some(nulls)).unwrap();
        let front = column.clone().slice(0, 2).unwrap();
        let tail = column.slice(2, 3).unwrap();
        let mut identities = Vec::new();
        for (column, start, expected) in [
            (front, 1, vec![Some(10), None]),
            (tail, 3, vec![Some(30), None, Some(50)]),
        ] {
            let IrData::Int32(values) = column.data() else {
                panic!("expected integer storage");
            };
            let nulls = column.nulls().unwrap();
            let shared_values = values.as_byte_buf();
            let shared_bits = nulls.bits();
            identities.push((shared_values.alloc_id(), shared_bits.alloc_id()));
            assert_eq!(
                shared_values.allocation_size(),
                values_cap * size_of::<i32>()
            );
            assert_eq!(shared_bits.allocation_size(), bits_cap);
            assert_eq!(shared_values.bytes().as_ptr(), values_ptr.cast());
            assert_eq!(shared_bits.bytes().as_ptr(), bits_ptr);
            assert_eq!(column.offset(), start);
            assert_eq!(nulls.mask().offset(), start);
            let actual: Vec<_> = values.as_slice()[start..start + column.len()]
                .iter()
                .enumerate()
                .map(|(i, &v)| nulls.mask().is_valid(i).then_some(v))
                .collect();
            assert_eq!(actual, expected);
        }
        assert_eq!(identities[0], identities[1]);
    }

    #[test]
    fn shared_dictionary_keeps_its_value_column_identity() {
        let values =
            Arc::new(IrColumn::new(IrData::Int32(IrBuf::from_vec(vec![42])), 0, 1, None).unwrap());
        let keys = IrColumn::new(IrData::UInt8(IrBuf::from_vec(vec![0, 0])), 0, 2, None).unwrap();
        let dict = IrColumn::new(
            IrData::Dictionary {
                keys: Box::new(keys),
                values: Arc::clone(&values),
            },
            0,
            2,
            None,
        )
        .unwrap();
        let sliced = dict.clone().slice(1, 1).unwrap();
        let IrData::Dictionary {
            values: selected, ..
        } = sliced.data()
        else {
            panic!("expected dictionary storage");
        };
        assert!(Arc::ptr_eq(&values, selected));
    }

    #[test]
    fn cloning_arc_column_keeps_descendants_alive_without_copying() {
        let data = vec![42_i32, 0];
        let bits = vec![0b01];
        let data_ptr = data.as_ptr();
        let bits_ptr = bits.as_ptr();
        let nulls = IrNulls::new(IrBuf::from_vec(bits), 0, 2, Some(1)).unwrap();
        let child = IrColumn::new(IrData::Int32(IrBuf::from_vec(data)), 0, 2, Some(nulls)).unwrap();
        let column = Arc::new(IrColumn::new(IrData::Struct(vec![child]), 0, 2, None).unwrap());
        let cloned = (*column).clone();
        drop(column);
        let IrData::Struct(children) = cloned.data() else {
            panic!("expected struct storage");
        };
        let IrData::Int32(data) = children[0].data() else {
            panic!("expected integer storage");
        };
        assert_eq!(data.as_slice().as_ptr(), data_ptr);
        assert_eq!(data.as_slice(), &[42, 0]);
        assert_eq!(
            children[0].nulls().unwrap().mask().bytes().as_ptr(),
            bits_ptr
        );
        assert_eq!(children[0].nulls().unwrap().null_count(), 1);
    }
}
