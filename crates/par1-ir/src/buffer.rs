//! Refcounted byte buffers with a stable allocation identity.
//!
//! [`SharedBuffer`] holds an allocation behind an [`Arc`] and a byte range of
//! it. Cloning one is a refcount bump, and [`SharedBuffer::slice`] is O(1) and
//! keeps [`SharedBuffer::alloc_id`], so a caller can tell that two buffers,
//! and two slices of one buffer, come from the same allocation. That lets the
//! Arrow layer copy a buffer only when it must: a `bytes::Bytes` backing
//! becomes an Arrow `Buffer` without a copy, and a writer can compare the
//! identity of an input buffer with the one it already keeps.
//!
//! Read-path columns own `Vec<T>` and `Vec<u8>` instead (see
//! [`crate::column`]): moving one into `arrow_buffer::Buffer::from_vec` copies
//! nothing, while wrapping it in an `Arc` first would.

use std::fmt;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;

use crate::error::{IrError, Result};

/// A stable identity of one allocation.
///
/// Identities are generated for native buffers. An adapter can issue one
/// with [`Self::fresh`] and reuse it for windows of the same allocation.
/// Identity alone is not proof of pointer provenance, ownership, or bounds:
/// adapters must check those independently before unchecked access.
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

/// The allocation behind a [`SharedBuffer`].
///
/// A buffer that wraps another library's buffer, such as
/// `arrow_buffer::Buffer`, implements this trait over it instead of copying
/// its bytes.
pub trait BufferOwner: Send + Sync + 'static {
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
    /// backing storage as that view, and keep the storage alive independently.
    /// [`SharedBuffer::as_bytes_if_bytes`] applies the buffer's window to it.
    fn as_bytes(&self) -> Option<Bytes> {
        None
    }
}

impl BufferOwner for Vec<u8> {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }
}

impl BufferOwner for Bytes {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }

    #[inline]
    fn as_bytes(&self) -> Option<Bytes> {
        Some(self.clone())
    }
}

/// A refcounted byte buffer and a byte range of it.
///
/// The owner keeps the allocation alive; the range is validated when the
/// buffer is built. Cloning, slicing, and reading the identity are O(1).
pub struct SharedBuffer {
    owner: ManuallyDrop<Arc<dyn BufferOwner>>,
    offset: usize,
    len: usize,
    alloc_id: AllocId,
}

impl Clone for SharedBuffer {
    #[inline(never)]
    fn clone(&self) -> Self {
        Self {
            owner: ManuallyDrop::new(Arc::clone(&self.owner)),
            offset: self.offset,
            len: self.len,
            alloc_id: self.alloc_id,
        }
    }
}

impl Drop for SharedBuffer {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: `owner` is initialized for the lifetime of `SharedBuffer` and dropped once here.
        unsafe { ManuallyDrop::drop(&mut self.owner) };
    }
}

impl fmt::Debug for SharedBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedBuffer")
            .field("len", &self.len)
            .field("offset", &self.offset)
            .field("alloc_id", &self.alloc_id)
            .finish_non_exhaustive()
    }
}

impl SharedBuffer {
    /// A new identity for an allocation of `owner`.
    #[must_use]
    pub fn new(owner: Arc<dyn BufferOwner>) -> Self {
        let len = owner.bytes().len();
        Self {
            owner: ManuallyDrop::new(owner),
            offset: 0,
            len,
            alloc_id: AllocId::fresh(),
        }
    }

    /// The `len` bytes at `ptr` of `owner`, with the identity `alloc_id`.
    ///
    /// The pointer must point into the bytes of `owner`; a pointer outside
    /// them returns [`IrErrorKind::RowRange`](crate::IrErrorKind::RowRange) rather than reading another
    /// allocation. The owner keeps the bytes alive.
    ///
    /// Reuse an `alloc_id` only for the same backing allocation and the
    /// same coordinate origin, which owners describe with
    /// [`BufferOwner::allocation_offset`]. Passing an identity does not
    /// validate that relationship or grant access beyond this buffer's
    /// validated window.
    pub fn from_owner(
        ptr: *const u8,
        len: usize,
        alloc_id: AllocId,
        owner: Arc<dyn BufferOwner>,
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
        Ok(Self {
            owner: ManuallyDrop::new(owner),
            offset,
            len,
            alloc_id,
        })
    }

    /// A buffer over `bytes`, with a new identity.
    #[must_use]
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        Self::new(Arc::new(bytes))
    }

    /// An empty buffer.
    #[must_use]
    pub fn empty() -> Self {
        Self::from_vec(Vec::new())
    }

    /// The bytes of the range.
    #[inline]
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.owner.bytes()[self.offset..self.offset + self.len]
    }

    /// The number of bytes of the range.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the range is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The identity of the allocation, the same for every slice of it.
    #[inline]
    #[must_use]
    pub const fn alloc_id(&self) -> AllocId {
        self.alloc_id
    }

    /// The byte of the owner's view that this range starts at.
    #[inline]
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Coordinates of this window relative to the backing allocation, or
    /// `None` if the owner's reported coordinates would overflow.
    #[must_use]
    pub fn allocation_range(&self) -> Option<Range<usize>> {
        let start = self.owner.allocation_offset().checked_add(self.offset)?;
        Some(start..start.checked_add(self.len)?)
    }

    /// Estimated bytes retained by the owner of this window.
    #[must_use]
    pub fn allocation_size(&self) -> usize {
        self.owner.allocation_size()
    }

    /// The bytes `range` of this buffer, in O(1).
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
        Ok(Self {
            owner: ManuallyDrop::new(Arc::clone(&self.owner)),
            offset: self.offset + range.start,
            len: range.len(),
            alloc_id: self.alloc_id,
        })
    }

    /// The range as a `bytes::Bytes` when the allocation is one, with no
    /// copy, for `arrow_buffer::Buffer::from(Bytes)`.
    #[must_use]
    pub fn as_bytes_if_bytes(&self) -> Option<Bytes> {
        self.owner
            .as_bytes()
            .map(|bytes| bytes.slice(self.offset..self.offset + self.len))
    }

    /// The full underlying `bytes::Bytes` view of this buffer's owner without
    /// slicing to `self.offset..self.offset + self.len`, when the allocation
    /// is backed by `bytes::Bytes`.
    ///
    /// Adapters may build one wrapper over the returned owner and reuse it
    /// across consecutive slices of the same backing page after checking
    /// pointer and length containment.
    #[inline]
    #[must_use]
    pub fn owner_bytes_if_bytes(&self) -> Option<Bytes> {
        self.owner.as_bytes()
    }

    /// [`Self::as_bytes_if_bytes`] by value.
    #[must_use]
    pub fn into_bytes(self) -> Option<Bytes> {
        self.as_bytes_if_bytes()
    }
}

impl AsRef<[u8]> for SharedBuffer {
    fn as_ref(&self) -> &[u8] {
        self.bytes()
    }
}

impl From<Vec<u8>> for SharedBuffer {
    fn from(bytes: Vec<u8>) -> Self {
        Self::from_vec(bytes)
    }
}

impl From<Bytes> for SharedBuffer {
    fn from(bytes: Bytes) -> Self {
        Self::new(Arc::new(bytes))
    }
}

impl From<&'static [u8]> for SharedBuffer {
    fn from(bytes: &'static [u8]) -> Self {
        Self::new(Arc::new(bytes))
    }
}

impl BufferOwner for &'static [u8] {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn buffers_are_send_and_sync() {
        assert_send_sync::<SharedBuffer>();
        assert_send_sync::<AllocId>();
    }

    #[test]
    fn vec_buffers_slice_without_copying() {
        assert_eq!(
            SharedBuffer::from_vec(vec![0, 1]).slice(1..2).as_ref(),
            &[1]
        );
        let buffer = SharedBuffer::from(vec![1u8, 2, 3, 4, 5]);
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
        assert!(SharedBuffer::empty().is_empty());
    }

    #[test]
    fn bytes_buffers_become_bytes_without_copying() {
        let bytes = Bytes::from_static(b"abcdefgh");
        let buffer = SharedBuffer::from(bytes.clone());
        let slice = buffer.slice(2..5);
        let got = slice.as_bytes_if_bytes().unwrap();
        assert_eq!(got, Bytes::from_static(b"cde"));
        assert_eq!(slice.clone().into_bytes().unwrap(), got);
        assert_eq!(SharedBuffer::from_vec(vec![1]).into_bytes(), None);
    }

    #[test]
    fn owners_keep_their_identity() {
        let owner: Arc<dyn BufferOwner> = Arc::new(vec![0u8, 1, 2, 3]);
        let bytes = owner.bytes();
        let id = AllocId::fresh();
        let buffer =
            SharedBuffer::from_owner(bytes[1..].as_ptr(), 3, id, Arc::clone(&owner)).unwrap();
        let sibling =
            SharedBuffer::from_owner(bytes[2..].as_ptr(), 2, id, Arc::clone(&owner)).unwrap();
        assert_eq!(buffer.bytes(), [1, 2, 3]);
        assert_eq!(buffer.alloc_id(), id);
        assert_eq!(sibling.alloc_id(), id);
        assert_eq!(sibling.offset(), buffer.slice(1..3).offset());
        assert_eq!(
            sibling.bytes().as_ptr(),
            buffer.slice(1..3).bytes().as_ptr()
        );
        assert!(
            SharedBuffer::from_owner(bytes.as_ptr().wrapping_add(5), 1, id, Arc::clone(&owner))
                .is_err()
        );
        assert!(SharedBuffer::from_owner(bytes.as_ptr(), 5, id, owner).is_err());
    }

    #[test]
    fn identities_are_unique_in_practice() {
        let a = SharedBuffer::from_vec(vec![0]);
        let b = SharedBuffer::from_vec(vec![0]);
        assert_ne!(a.alloc_id(), b.alloc_id());
        let adapter_id = AllocId::fresh();
        assert_ne!(adapter_id, a.alloc_id());
        assert_ne!(adapter_id, b.alloc_id());
    }
}
