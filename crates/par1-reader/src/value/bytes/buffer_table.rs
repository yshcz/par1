//! Typed backing-buffer slot table ([`ViewBufferTable`]) and pooled direct-pack
//! byte arena ([`PooledArena`]) shared by byte-view decoders and batch
//! compaction.

use par1_format::errors::{ParquetError, Result};
use par1_ir::RawBuf;
use par1_ir::buffer::IrBuf;

use crate::value::extent::{checked_view_buf_index, checked_view_offset};

#[cold]
pub(super) fn too_many_view_buffers() -> ParquetError {
    ParquetError::general("too many view buffers")
}

#[cold]
pub(super) fn packed_overflow(len: usize) -> ParquetError {
    ParquetError::general_fmt(format_args!(
        "packed view value of {len} bytes overflows i32 offset"
    ))
}

/// Storage lifecycle of one slot registered in [`ViewBufferTable`].
enum SlotStorage {
    Sealed(IrBuf<u8>),
    OpenBuilt,
    OpenPacked,
}

/// Provenance of a backing buffer registered for the current view batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BufferOrigin {
    Page,
    Dict,
    Built,
    Packed,
}

/// Compaction retention mark for a backing buffer slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Retention {
    Inspect,
    Keep,
}

impl Retention {
    #[inline]
    pub(super) const fn from_keep(keep: bool) -> Self {
        if keep { Self::Keep } else { Self::Inspect }
    }
}

struct BufferSlot {
    storage: SlotStorage,
    origin: BufferOrigin,
    retention: Retention,
}

impl BufferSlot {
    #[inline]
    fn sealed_bytes(&self) -> &[u8] {
        match &self.storage {
            SlotStorage::Sealed(buf) => buf.bytes(),
            SlotStorage::OpenBuilt | SlotStorage::OpenPacked => {
                unreachable!("open view buffer slot must be sealed before inspection")
            }
        }
    }

    #[inline]
    fn into_sealed(self) -> IrBuf<u8> {
        match self.storage {
            SlotStorage::Sealed(buf) => buf,
            SlotStorage::OpenBuilt | SlotStorage::OpenPacked => {
                unreachable!("open view buffer slot must be sealed before consumption")
            }
        }
    }
}

/// Snapshot allowing a lossy masked decode attempt to unwind slots pushed or
/// active-page retention upgraded before falling back to `U+FFFD` replacement.
#[derive(Clone, Copy)]
pub(super) struct TableCheckpoint {
    slots_len: usize,
    active_page: Option<(u64, u32)>,
    active_page_retention: Option<Retention>,
    dict_range: Option<(u32, usize)>,
    built_index: Option<u32>,
    packed_index: Option<u32>,
}

/// Per-batch registry of byte-view backing buffers enforcing
/// [`MAX_VIEW_BUF_INDEX`](crate::value::extent::MAX_VIEW_BUF_INDEX) and
/// [`MAX_VIEW_OFFSET`] while keeping open `built`/`packed` placeholders typed
/// and retention flags inline with each slot.
#[derive(Default)]
pub(super) struct ViewBufferTable {
    slots: Vec<BufferSlot>,
    active_page: Option<(u64, u32)>,
    dict_range: Option<(u32, usize)>,
    built_index: Option<u32>,
    packed_index: Option<u32>,
}

impl ViewBufferTable {
    #[inline]
    pub(super) fn checkpoint(&self) -> TableCheckpoint {
        let active_page_retention = self
            .active_page
            .and_then(|(_, idx)| self.slots.get(idx as usize).map(|slot| slot.retention));
        TableCheckpoint {
            slots_len: self.slots.len(),
            active_page: self.active_page,
            active_page_retention,
            dict_range: self.dict_range,
            built_index: self.built_index,
            packed_index: self.packed_index,
        }
    }

    #[cold]
    pub(super) fn rollback(&mut self, cp: TableCheckpoint) {
        assert!(
            cp.slots_len <= self.slots.len(),
            "cannot roll back ViewBufferTable from {} slots to {}",
            self.slots.len(),
            cp.slots_len
        );
        self.slots.truncate(cp.slots_len);
        self.active_page = cp.active_page;
        if let (Some((_, idx)), Some(ret)) = (cp.active_page, cp.active_page_retention)
            && let Some(slot) = self.slots.get_mut(idx as usize)
        {
            slot.retention = ret;
        }
        self.dict_range = cp.dict_range;
        self.built_index = cp.built_index;
        debug_assert!(cp.packed_index.is_none_or(|idx| {
            matches!(
                self.slots.get(idx as usize).map(|slot| &slot.storage),
                Some(SlotStorage::OpenPacked)
            )
        }));
        self.packed_index = cp.packed_index;
    }

    #[inline]
    pub(super) fn checked_index(index: usize) -> Result<u32> {
        checked_view_buf_index(index).ok_or_else(too_many_view_buffers)
    }

    #[inline]
    pub(super) const fn checked_range(offset: usize, len: usize) -> Option<u32> {
        checked_view_offset(offset, len)
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(super) fn next_index(&self) -> Result<u32> {
        Self::checked_index(self.slots.len())
    }

    #[inline]
    fn push_slot(
        &mut self,
        storage: SlotStorage,
        origin: BufferOrigin,
        retention: Retention,
    ) -> Result<u32> {
        let idx = self.next_index()?;
        self.slots.push(BufferSlot {
            storage,
            origin,
            retention,
        });
        Ok(idx)
    }

    #[inline]
    pub(super) fn mark_kept(&mut self, index: u32) {
        if let Some(slot) = self.slots.get_mut(index as usize) {
            slot.retention = Retention::Keep;
        }
    }

    #[inline]
    pub(super) fn all_kept(&self) -> bool {
        self.slots.iter().all(|s| s.retention == Retention::Keep)
    }

    #[inline]
    pub(super) fn clear_retention(&mut self) {
        for slot in &mut self.slots {
            slot.retention = Retention::Inspect;
        }
    }

    /// Returns `(index, already_registered)` for `page_id` without inserting a
    /// slot yet so decode callers register the page buffer only if a long view
    /// is emitted.
    #[inline]
    pub(super) fn page_slot(&self, page_id: u64) -> Result<(u32, bool)> {
        match self.active_page {
            Some((id, index)) if id == page_id => Ok((index, true)),
            _ => Ok((self.next_index()?, false)),
        }
    }

    /// Registers `buf` as the active slot for `page_id`.
    #[inline]
    pub(super) fn register_page(
        &mut self,
        page_id: u64,
        buf: IrBuf<u8>,
        retention: Retention,
    ) -> Result<u32> {
        let idx = self.push_slot(SlotStorage::Sealed(buf), BufferOrigin::Page, retention)?;
        self.active_page = Some((page_id, idx));
        Ok(idx)
    }

    /// Returns the registered slot index for `page_id`, inserting `make_buf()`
    /// if absent and upgrading retention to [`Retention::Keep`] when requested.
    #[inline]
    pub(super) fn ensure_page(
        &mut self,
        page_id: u64,
        make_buf: impl FnOnce() -> IrBuf<u8>,
        retention: Retention,
    ) -> Result<u32> {
        if let Some((id, idx)) = self.active_page
            && id == page_id
        {
            if retention == Retention::Keep {
                self.mark_kept(idx);
            }
            return Ok(idx);
        }
        self.register_page(page_id, make_buf(), retention)
    }

    /// Marks the currently active page slot for `page_id` as kept.
    #[inline]
    pub(super) fn mark_page_kept(&mut self, page_id: u64) -> bool {
        if let Some((id, index)) = self.active_page
            && id == page_id
        {
            self.mark_kept(index);
            true
        } else {
            false
        }
    }

    /// Returns the base slot index for the column's dictionary buffers,
    /// appending them atomically on first use and upgrading all of their slots
    /// to [`Retention::Keep`] when requested.
    pub(super) fn ensure_dict(
        &mut self,
        dict_bufs: &[IrBuf<u8>],
        retention: Retention,
    ) -> Result<u32> {
        if let Some((shift, count)) = self.dict_range {
            if retention == Retention::Keep {
                for i in 0..count {
                    self.mark_kept(shift + i as u32);
                }
            }
            return Ok(shift);
        }
        let shift = self.next_index()?;
        if let Some(last_offset) = dict_bufs.len().checked_sub(1) {
            let last_idx = self
                .slots
                .len()
                .checked_add(last_offset)
                .ok_or_else(too_many_view_buffers)?;
            Self::checked_index(last_idx)?;
        }
        for buf in dict_bufs {
            self.slots.push(BufferSlot {
                storage: SlotStorage::Sealed(buf.clone()),
                origin: BufferOrigin::Dict,
                retention,
            });
        }
        self.dict_range = Some((shift, dict_bufs.len()));
        Ok(shift)
    }

    /// Returns the open built slot index if already registered.
    #[inline]
    pub(super) fn built_index(&self) -> Option<u32> {
        self.built_index
    }

    /// Returns the open built slot index if registered, otherwise the index
    /// that the next slot push will occupy.
    #[inline]
    pub(super) fn built_or_next_index(&self) -> Result<u32> {
        match self.built_index {
            Some(idx) => Ok(idx),
            None => self.next_index(),
        }
    }

    /// Returns the batch's open built slot index, reserving a typed
    /// [`SlotStorage::OpenBuilt`] slot on first call.
    #[inline]
    pub(super) fn open_built(&mut self) -> Result<u32> {
        if let Some(idx) = self.built_index {
            return Ok(idx);
        }
        let idx = self.push_slot(
            SlotStorage::OpenBuilt,
            BufferOrigin::Built,
            Retention::Inspect,
        )?;
        self.built_index = Some(idx);
        Ok(idx)
    }

    /// Transitions the open built slot (if any) into [`SlotStorage::Sealed`].
    #[inline]
    pub(super) fn seal_built(&mut self, make_buf: impl FnOnce() -> IrBuf<u8>) {
        let Some(idx) = self.built_index.take() else {
            return;
        };
        let slot = &mut self.slots[idx as usize];
        debug_assert!(matches!(slot.storage, SlotStorage::OpenBuilt));
        slot.storage = SlotStorage::Sealed(make_buf());
    }

    /// Index of the currently open direct-pack arena slot, if any.
    #[inline]
    pub(super) fn packed_index(&self) -> Option<u32> {
        self.packed_index
    }

    /// Reserves a kept [`SlotStorage::OpenPacked`] slot for the active
    /// direct-pack arena.
    #[inline]
    pub(super) fn open_packed(&mut self) -> Result<u32> {
        debug_assert!(self.packed_index.is_none());
        let idx = self.push_slot(
            SlotStorage::OpenPacked,
            BufferOrigin::Packed,
            Retention::Keep,
        )?;
        self.packed_index = Some(idx);
        Ok(idx)
    }

    /// Transitions the open packed slot (if any) into [`SlotStorage::Sealed`].
    #[inline]
    pub(super) fn seal_packed(&mut self, make_buf: impl FnOnce() -> IrBuf<u8>) {
        let Some(idx) = self.packed_index.take() else {
            return;
        };
        let slot = &mut self.slots[idx as usize];
        debug_assert!(matches!(slot.storage, SlotStorage::OpenPacked));
        slot.storage = SlotStorage::Sealed(make_buf());
    }

    /// Iterates sealed slots as `(bytes, origin, retention)`.
    ///
    /// Callers must seal any open `built` and `packed` slots beforehand.
    pub(super) fn iter_sealed(&self) -> impl Iterator<Item = (&[u8], BufferOrigin, Retention)> {
        self.slots
            .iter()
            .map(|slot| (slot.sealed_bytes(), slot.origin, slot.retention))
    }

    /// Moves all sealed slots out for compaction and clears cached registrations.
    pub(super) fn take_sealed_for_compaction(
        &mut self,
    ) -> Vec<(IrBuf<u8>, BufferOrigin, Retention)> {
        debug_assert!(self.built_index.is_none() && self.packed_index.is_none());
        self.active_page = None;
        self.dict_range = None;
        std::mem::take(&mut self.slots)
            .into_iter()
            .map(|slot| {
                let (origin, retention) = (slot.origin, slot.retention);
                (slot.into_sealed(), origin, retention)
            })
            .collect()
    }

    /// Replaces the table contents with freshly compacted sealed buffers.
    pub(super) fn replace_sealed(
        &mut self,
        sealed: impl IntoIterator<Item = (IrBuf<u8>, BufferOrigin)>,
    ) {
        self.slots = sealed
            .into_iter()
            .map(|(buf, origin)| BufferSlot {
                storage: SlotStorage::Sealed(buf),
                origin,
                retention: Retention::Inspect,
            })
            .collect();
        self.active_page = None;
        self.dict_range = None;
        self.built_index = None;
        self.packed_index = None;
    }

    /// Consumes all sealed slots into raw IR buffers and resets the table.
    pub(super) fn take_raw_buffers(&mut self) -> Box<[RawBuf]> {
        debug_assert!(self.built_index.is_none() && self.packed_index.is_none());
        self.active_page = None;
        self.dict_range = None;
        std::mem::take(&mut self.slots)
            .into_iter()
            .map(|slot| slot.into_sealed().into_raw())
            .collect()
    }

    #[cfg(test)]
    pub(super) fn slot_retention(&self, index: usize) -> Option<Retention> {
        self.slots.get(index).map(|slot| slot.retention)
    }

    #[cfg(test)]
    pub(super) fn slot_bytes(&self, index: usize) -> Option<&[u8]> {
        self.slots.get(index).map(BufferSlot::sealed_bytes)
    }
}
