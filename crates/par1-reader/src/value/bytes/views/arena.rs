//! `PagePool` and `ColumnPool` sizing and recycling adapters implementing
//! [`ArenaPool`] for [`ViewSink`](par1_kernel::byte_sink::ViewSink).

use std::sync::{Arc, Weak};

use par1_format::errors::Result;
use par1_kernel::byte_sink::{ArenaPool, ArenaRelease};
#[cfg(test)]
pub(super) use par1_kernel::byte_sink::{inline_view_slice, outline_view_slice};

use super::super::KEPT_ROOM;
use crate::page::PagePool;
use crate::value::extent::{MAX_VIEW_OFFSET, ViewRetentionPolicy};
use crate::value::reserve;

/// Returns a sealed arena `Vec<u8>` to its originating [`PagePool`] once the
/// last [`IrBuf<u8>`](par1_ir::buffer::IrBuf) clone drops.
pub(super) struct PagePoolReleaser(Weak<PagePool>);

impl ArenaRelease for PagePoolReleaser {
    #[inline]
    fn release(self, vec: Vec<u8>) {
        if vec.capacity() == 0 {
            return;
        }
        if let Some(pool) = self.0.upgrade() {
            pool.release(vec);
        }
    }
}

/// [`ArenaPool`] adapter for direct-pack arenas backed by optional [`PagePool`]
/// recycling and `ColumnPool` small-slab retention.
#[derive(Clone, Copy)]
pub(super) struct PackedPool<'a> {
    pool: Option<&'a Arc<PagePool>>,
    max_slot_bytes: Option<usize>,
}

impl<'a> PackedPool<'a> {
    #[inline(always)]
    pub(super) const fn new(
        pool: Option<&'a Arc<PagePool>>,
        max_slot_bytes: Option<usize>,
    ) -> Self {
        Self {
            pool,
            max_slot_bytes,
        }
    }
}

impl ArenaPool for PackedPool<'_> {
    type Releaser = PagePoolReleaser;

    fn acquire(&self, need: usize, est: usize) -> Result<Vec<u8>> {
        let target = need.max(est).min(MAX_VIEW_OFFSET);
        let max_cap = ViewRetentionPolicy::BATCH_COMPACT.max_arena_cap(target);
        if target >= 4096
            && let Some(pool) = self.pool
            && let Some(mut vec) = pool.acquire_within(target, max_cap)
        {
            vec.clear();
            return Ok(vec);
        }
        let room = if target >= 4096 && self.pool.is_some() {
            target.saturating_add(target / 8).min(MAX_VIEW_OFFSET)
        } else {
            target
        };
        let mut vec = Vec::new();
        reserve(&mut vec, room)?;
        Ok(vec)
    }

    fn acquire_trimmed(&self, len: usize, cap: usize) -> Option<Vec<u8>> {
        if self.max_slot_bytes.is_some_and(|max| cap <= max) {
            return None;
        }
        if cap.saturating_sub(len) > len.saturating_add(KEPT_ROOM) {
            let max_cap = len.saturating_add(KEPT_ROOM);
            let mut exact = self
                .pool
                .and_then(|pool| pool.acquire_within(len, max_cap))
                .unwrap_or_else(|| Vec::with_capacity(len));
            exact.clear();
            Some(exact)
        } else {
            None
        }
    }

    fn release_unused(&self, vec: Vec<u8>) {
        if let Some(pool) = self.pool
            && vec.capacity() >= 4096
        {
            pool.release(vec);
        }
    }

    fn release_hook(&self, _len: usize, cap: usize) -> Option<Self::Releaser> {
        if self.max_slot_bytes.is_some_and(|max| cap <= max) {
            return None;
        }
        self.pool
            .filter(|_| cap >= 4096)
            .map(|p| PagePoolReleaser(Arc::downgrade(p)))
    }
}

/// [`ArenaPool`] adapter for post-selection compacted span/pack slabs: never
/// trims caller-sized slabs and always attaches a [`PagePool`] release hook
/// when `pool` is present.
#[derive(Clone, Copy)]
pub(super) struct CompactPool<'a>(pub(super) Option<&'a Arc<PagePool>>);

impl ArenaPool for CompactPool<'_> {
    type Releaser = PagePoolReleaser;

    fn acquire(&self, need: usize, _est: usize) -> Result<Vec<u8>> {
        let mut vec = Vec::new();
        reserve(&mut vec, need)?;
        Ok(vec)
    }

    fn release_hook(&self, _len: usize, _cap: usize) -> Option<Self::Releaser> {
        self.0.map(|p| PagePoolReleaser(Arc::downgrade(p)))
    }
}
