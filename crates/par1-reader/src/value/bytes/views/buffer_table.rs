//! Parquet page/dictionary cache hints and compaction retention metadata
//! ([`ViewBufferTable`]) layered above [`ViewSink`].
//!
//! All backing [`IrBuf<u8>`](par1_ir::buffer::IrBuf) ownership, slice-identity
//! verification, and `i32::MAX` bounds checks live inside [`ViewSink`]; this
//! module tracks slot provenance, cache hints, and retention policy state only.

use par1_format::errors::Result;
use par1_ir::values::checked_view_buf_index;
use par1_kernel::byte_sink::{ViewSink, too_many_view_buffers};

/// Provenance of a backing buffer slot tracked for batch compaction policy.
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

#[derive(Clone, Copy)]
pub(super) struct SlotMeta {
    pub(super) origin: BufferOrigin,
    pub(super) retention: Retention,
}

/// Snapshot allowing a failed masked decode attempt to roll back retention
/// upgrades and cache hints alongside [`ViewSink::try_transaction`].
#[derive(Clone, Copy)]
pub(super) struct TableCheckpoint {
    slots_len: usize,
    active_page: Option<(u64, u32)>,
    active_page_retention: Option<Retention>,
    dict_range: Option<(u32, usize)>,
}

/// Per-batch metadata table recording [`BufferOrigin`], [`Retention`], and
/// active page / dictionary slot hints parallel to [`ViewSink`]'s slots.
#[derive(Default)]
pub(super) struct ViewBufferTable {
    slots: Vec<SlotMeta>,
    active_page: Option<(u64, u32)>,
    dict_range: Option<(u32, usize)>,
}

impl ViewBufferTable {
    #[inline]
    pub(super) fn checkpoint(&self) -> TableCheckpoint {
        let active_page_retention = self
            .active_page
            .and_then(|(_, idx)| self.slots.get(idx as usize).map(|m| m.retention));
        TableCheckpoint {
            slots_len: self.slots.len(),
            active_page: self.active_page,
            active_page_retention,
            dict_range: self.dict_range,
        }
    }

    #[cold]
    pub(super) fn rollback(&mut self, cp: TableCheckpoint) {
        if cp.slots_len <= self.slots.len() {
            self.slots.truncate(cp.slots_len);
            self.active_page = cp.active_page;
            if let (Some((_, idx)), Some(ret)) = (cp.active_page, cp.active_page_retention)
                && let Some(slot) = self.slots.get_mut(idx as usize)
            {
                slot.retention = ret;
            }
            self.dict_range = cp.dict_range;
        } else {
            self.clear();
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.slots.clear();
        self.active_page = None;
        self.dict_range = None;
    }

    #[inline]
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(super) fn slots(&self) -> &[SlotMeta] {
        &self.slots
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

    /// Returns the raw cached slot index hint for `page_id` without checking
    /// slice identity (`ViewSink` verifies `(ptr, len)` before reuse).
    #[inline]
    pub(super) fn page_hint_raw(&self, page_id: u64) -> Option<u32> {
        let (id, idx) = self.active_page?;
        (id == page_id).then_some(idx)
    }

    /// Returns the cached slot hint for `page_id` when it matches `page_bytes`
    /// in `sink`.
    #[inline]
    pub(super) fn page_hint(
        &self,
        sink: &ViewSink,
        page_id: u64,
        page_bytes: &[u8],
    ) -> Option<u32> {
        match self.active_page {
            Some((id, idx)) if id == page_id && sink.slot_matches_slice(idx, page_bytes) => {
                Some(idx)
            }
            _ => None,
        }
    }

    /// Returns `(index, already_registered)` for `(page_id, page_bytes)`
    /// against `sink`.
    #[inline]
    pub(super) fn page_slot(
        &self,
        sink: &ViewSink,
        page_id: u64,
        page_bytes: &[u8],
    ) -> Result<(u32, bool)> {
        if let Some(idx) = self.page_hint(sink, page_id, page_bytes) {
            Ok((idx, true))
        } else {
            let next =
                checked_view_buf_index(sink.slots_len()).ok_or_else(too_many_view_buffers)?;
            Ok((next, false))
        }
    }

    /// Records a page slot used or newly registered in `sink` and upgrades
    /// its retention when `retention == Retention::Keep`.
    #[inline]
    pub(super) fn record_page(&mut self, page_id: u64, index: u32, retention: Retention) {
        let idx = index as usize;
        if idx < self.slots.len() {
            if retention == Retention::Keep {
                self.slots[idx].retention = Retention::Keep;
            }
            self.active_page = Some((page_id, index));
            return;
        }
        debug_assert_eq!(idx, self.slots.len());
        self.slots.push(SlotMeta {
            origin: BufferOrigin::Page,
            retention,
        });
        self.active_page = Some((page_id, index));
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

    /// Returns the cached base slot hint for a dictionary of `buf_count` buffers.
    #[inline]
    pub(super) fn dict_hint(&self, buf_count: usize) -> Option<u32> {
        let (base, len) = self.dict_range?;
        (len == buf_count).then_some(base)
    }

    /// Records dictionary slots `[base..base + count)` in metadata and upgrades
    /// their retention when `retention == Retention::Keep`.
    #[inline]
    pub(super) fn record_dict(&mut self, base: u32, count: usize, retention: Retention) {
        if count == 0 {
            return;
        }
        let start = base as usize;
        let end = start + count;
        if end <= self.slots.len() {
            if retention == Retention::Keep {
                for slot in &mut self.slots[start..end] {
                    slot.retention = Retention::Keep;
                }
            }
        } else {
            debug_assert_eq!(start, self.slots.len());
            self.slots.resize(
                end,
                SlotMeta {
                    origin: BufferOrigin::Dict,
                    retention,
                },
            );
        }
        self.dict_range = Some((base, count));
    }

    /// Appends metadata for any newly opened `Built` slots in `sink`.
    #[inline]
    pub(super) fn sync_built(&mut self, sink_slots: usize) {
        while self.slots.len() < sink_slots {
            self.slots.push(SlotMeta {
                origin: BufferOrigin::Built,
                retention: Retention::Inspect,
            });
        }
    }

    /// Appends metadata for any newly opened or rolled-over `Packed` slots in `sink`.
    #[inline]
    pub(super) fn sync_packed(&mut self, sink_slots: usize) {
        while self.slots.len() < sink_slots {
            self.slots.push(SlotMeta {
                origin: BufferOrigin::Packed,
                retention: Retention::Keep,
            });
        }
    }

    /// Rebuilds metadata from the `sources` mapping returned by
    /// [`par1_kernel::byte_sink::compact_views`].
    pub(super) fn apply_compaction(&mut self, sources: &[Option<usize>]) {
        let old = std::mem::take(&mut self.slots);
        self.slots = sources
            .iter()
            .map(|&src| match src {
                Some(old_idx) => old[old_idx],
                None => SlotMeta {
                    origin: BufferOrigin::Packed,
                    retention: Retention::Keep,
                },
            })
            .collect();
        self.active_page = None;
        self.dict_range = None;
    }

    #[cfg(test)]
    pub(super) fn slot_retention(&self, index: usize) -> Option<Retention> {
        self.slots.get(index).map(|slot| slot.retention)
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use par1_kernel::byte_sink::{SliceRef, ViewSink, view_offset_overflow};

    use super::{Retention, ViewBufferTable};

    #[test]
    fn page_hint_verifies_slice_identity_against_view_sink() {
        let mut sink = ViewSink::new(false);
        let mut table = ViewBufferTable::default();
        let bytes_a = Bytes::from_owner(b"short-page-a-bytes-over12".to_vec());
        let bytes_b = Bytes::from_owner(b"different-longer-page-b-payload-0123456789".to_vec());

        assert_eq!(table.page_slot(&sink, 7, &bytes_a).unwrap(), (0, false));
        let loc_a = SliceRef {
            buf: &bytes_a,
            slot_hint: table.page_hint(&sink, 7, &bytes_a),
            abs_off: 0,
        };
        let idx_a = sink
            .push_slice_bytes(
                loc_a,
                &bytes_a,
                || bytes_a.clone().into(),
                view_offset_overflow,
            )
            .unwrap()
            .unwrap();
        table.record_page(7, idx_a, Retention::Inspect);
        assert_eq!(idx_a, 0);

        // Fresh slice with identical `(ptr, len)` hits the cache and upgrades retention.
        assert_eq!(table.page_slot(&sink, 7, &bytes_a).unwrap(), (0, true));
        let loc_a_hit = SliceRef {
            buf: &bytes_a,
            slot_hint: table.page_hint(&sink, 7, &bytes_a),
            abs_off: 0,
        };
        let idx_a_hit = sink
            .push_slice_bytes(
                loc_a_hit,
                &bytes_a,
                || unreachable!("matching slice must hit cache"),
                view_offset_overflow,
            )
            .unwrap()
            .unwrap();
        table.record_page(7, idx_a_hit, Retention::Keep);
        assert_eq!(idx_a_hit, 0);
        assert_eq!(table.len(), 1);
        assert_eq!(table.slot_retention(0), Some(Retention::Keep));

        // Same `page_id` with a different backing buffer misses and allocates slot 1.
        assert_eq!(table.page_slot(&sink, 7, &bytes_b).unwrap(), (1, false));
        let loc_b = SliceRef {
            buf: &bytes_b,
            slot_hint: table.page_hint(&sink, 7, &bytes_b),
            abs_off: 0,
        };
        let idx_b = sink
            .push_slice_bytes(
                loc_b,
                &bytes_b,
                || bytes_b.clone().into(),
                view_offset_overflow,
            )
            .unwrap()
            .unwrap();
        table.record_page(7, idx_b, Retention::Inspect);
        assert_eq!(idx_b, 1);
        assert_eq!(table.len(), 2);
        assert_eq!(sink.slot_bytes(0), Some(bytes_a.as_ref()));
        assert_eq!(sink.slot_bytes(1), Some(bytes_b.as_ref()));

        // A subslice of the active buffer has the same pointer but shorter len -> miss.
        let sub_b = bytes_b.slice(0..15);
        assert_eq!(table.page_slot(&sink, 7, &sub_b).unwrap(), (2, false));
        let loc_sub = SliceRef {
            buf: &sub_b,
            slot_hint: table.page_hint(&sink, 7, &sub_b),
            abs_off: 0,
        };
        let idx_sub = sink
            .push_slice_bytes(
                loc_sub,
                &sub_b,
                || sub_b.clone().into(),
                view_offset_overflow,
            )
            .unwrap()
            .unwrap();
        table.record_page(7, idx_sub, Retention::Inspect);
        assert_eq!(idx_sub, 2);
        assert_eq!(table.len(), 3);
    }

    #[test]
    fn view_buffer_table_retention_transitions_and_i32_bounds() {
        use par1_ir::buffer::IrBuf;
        use par1_ir::values::{checked_view_buf_index, checked_view_offset};

        use crate::value::extent::{MAX_VIEW_BUF_INDEX, MAX_VIEW_OFFSET};

        let mut sink = ViewSink::new(false);
        let mut table = ViewBufferTable::default();
        assert_eq!(table.len(), 0);

        let page_ten = IrBuf::from_vec(b"page-ten-over-12-bytes".to_vec());
        let loc = SliceRef {
            buf: page_ten.bytes(),
            slot_hint: table.page_hint(&sink, 10, page_ten.bytes()),
            abs_off: 0,
        };
        let page_idx = sink
            .push_slice_bytes(
                loc,
                page_ten.bytes(),
                || page_ten.clone(),
                view_offset_overflow,
            )
            .unwrap()
            .unwrap();
        table.record_page(10, page_idx, Retention::Inspect);
        assert_eq!(page_idx, 0);
        assert_eq!(table.slot_retention(0), Some(Retention::Inspect));
        assert!(!table.all_kept());
        assert!(!table.mark_page_kept(99));
        assert!(table.mark_page_kept(10));
        assert_eq!(table.slot_retention(0), Some(Retention::Keep));
        // Re-registering an already-kept page with `Inspect` never downgrades it.
        let loc_again = SliceRef {
            buf: page_ten.bytes(),
            slot_hint: table.page_hint(&sink, 10, page_ten.bytes()),
            abs_off: 0,
        };
        let page_idx_again = sink
            .push_slice_bytes(
                loc_again,
                page_ten.bytes(),
                || unreachable!("page already registered"),
                view_offset_overflow,
            )
            .unwrap()
            .unwrap();
        table.record_page(10, page_idx_again, Retention::Inspect);
        assert_eq!(page_idx_again, 0);
        assert_eq!(table.slot_retention(0), Some(Retention::Keep));
        assert!(table.all_kept());

        table.record_dict(1, 2, Retention::Inspect);
        assert_eq!(table.slot_retention(1), Some(Retention::Inspect));
        assert_eq!(table.slot_retention(2), Some(Retention::Inspect));
        assert!(!table.all_kept());
        table.record_dict(1, 2, Retention::Keep);
        assert_eq!(table.slot_retention(1), Some(Retention::Keep));
        assert_eq!(table.slot_retention(2), Some(Retention::Keep));
        assert!(table.all_kept());

        table.sync_built(4);
        table.sync_packed(5);
        assert_eq!(table.slot_retention(3), Some(Retention::Inspect));
        assert_eq!(table.slot_retention(4), Some(Retention::Keep));

        table.mark_kept(3);
        assert!(table.all_kept());
        table.clear_retention();
        assert_eq!(table.len(), 5);
        for i in 0..table.len() {
            assert_eq!(table.slot_retention(i), Some(Retention::Inspect));
        }

        table.clear();
        assert_eq!(table.len(), 0);

        assert_eq!(
            checked_view_buf_index(MAX_VIEW_BUF_INDEX),
            Some(i32::MAX as u32)
        );
        assert_eq!(checked_view_buf_index(MAX_VIEW_BUF_INDEX + 1), None);
        assert_eq!(
            checked_view_offset(MAX_VIEW_OFFSET - 16, 16),
            Some((MAX_VIEW_OFFSET - 16) as u32)
        );
        assert_eq!(
            checked_view_offset(MAX_VIEW_OFFSET, 0),
            Some(i32::MAX as u32)
        );
        assert_eq!(checked_view_offset(MAX_VIEW_OFFSET - 15, 16), None);
        assert_eq!(checked_view_offset(MAX_VIEW_OFFSET, 1), None);
        assert_eq!(checked_view_offset(usize::MAX, 1), None);
    }
}
