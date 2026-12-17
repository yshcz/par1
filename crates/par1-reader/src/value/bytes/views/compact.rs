//! Post-selection compaction policy for sparse [`Views`] backing buffers into
//! pooled arenas.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::column::IrBuf;

use super::super::buffer_table::{BufferOrigin, Retention};
use super::super::view_buf::CompactMode;
use super::Views;
use crate::col_ops::retention::ViewRetentionPolicy;
use crate::page::{PagePool, pooled_bytes};

/// An empty buffer with room for `need` bytes, to copy surviving values
/// into: from `pool` if a buffer there keeps at most `max_cap` bytes, so a
/// batch keeps no more than its bound, else a new allocation with some of
/// that room to spare, which can serve a later batch.
fn arena(pool: Option<&Arc<PagePool>>, need: usize, max_cap: usize) -> Result<Vec<u8>> {
    if let Some(mut vec) = pool.and_then(|pool| pool.acquire_within(need, max_cap)) {
        vec.clear();
        return Ok(vec);
    }
    let room = match pool {
        Some(_) => need.saturating_add(need / 8).min(max_cap).max(need),
        None => need,
    };
    let mut vec = Vec::new();
    vec.try_reserve_exact(room).map_err(|e| {
        ParquetError::general_fmt(format_args!("cannot allocate {room} bytes of values: {e}"))
    })?;
    Ok(vec)
}

/// `vec` as an array buffer, returned to `pool` on its last drop.
fn seal(pool: Option<&Arc<PagePool>>, vec: Vec<u8>) -> IrBuf<u8> {
    match pool {
        Some(pool) => pooled_bytes(vec, pool).into(),
        None => IrBuf::from_vec(vec),
    }
}

impl Views {
    /// Compacts any backing buffer whose surviving long (`> 12B`) view bytes
    /// are strictly less than 75% (`retained * 4 < buf.len() * 3`) of the
    /// buffer's size, copying surviving long strings into a compact buffer so
    /// low-selectivity views do not pin large page buffers.
    pub(crate) fn compact_sparse_buffers(&mut self) -> Result<()> {
        let policy = ViewRetentionPolicy::BATCH_COMPACT;
        let pool = self.pool.as_ref();
        // Shared chunk-wide dictionary buffers (<= 1 MiB) are reused across all
        // batches by refcount; keep them zero-copy whenever this batch retains
        // at least 20% of the buffer's bytes instead of duplicating strings per
        // batch.
        let keep_shared_dict = |origin: BufferOrigin, r: usize, b_len: usize| -> bool {
            origin == BufferOrigin::Dict
                && b_len <= policy.max_shared_dict_bytes
                && policy.shared_dict_min_live.meets(r, b_len)
        };
        self.buf.compact_buffers(
            pool,
            |span, retained| arena(pool, span, policy.max_arena_cap(retained)),
            |need| arena(pool, need, policy.max_arena_cap(need)),
            |vec| seal(pool, vec),
            |origin, retention, b_len, r, lo, hi| {
                let keep = retention == Retention::Keep || keep_shared_dict(origin, r, b_len);
                if keep || policy.min_live.meets(r, b_len) {
                    return CompactMode::Keep;
                }
                let allow_span = !matches!(origin, BufferOrigin::Dict | BufferOrigin::Built);
                let span = hi.saturating_sub(lo);
                if allow_span
                    && span > 0
                    && hi <= b_len
                    && policy.span_min_live.meets(r, b_len)
                    && policy.span_min_density.meets(r, span)
                {
                    CompactMode::Span
                } else {
                    CompactMode::Pack
                }
            },
        )
    }
}
