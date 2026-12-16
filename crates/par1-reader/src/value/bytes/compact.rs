//! Post-selection compaction of sparse [`Views`] backing buffers into pooled
//! arenas.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::column::IrBuf;

use super::buffer_table::{BufferOrigin, Retention, ViewBufferTable, too_many_view_buffers};
use super::views::Views;
use crate::col_ops::retention::ViewRetentionPolicy;
use crate::col_ops::views::{AllValidSlots, ViewBufPlan, rewrite_view_buffers};
use crate::page::{PagePool, pooled_bytes};
use crate::value::extent::{MAX_VIEW_BUF_INDEX, MAX_VIEW_OFFSET, checked_view_offset};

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
    /// Compacts any backing buffer in `self.buffers` whose surviving long
    /// (`> 12B`) view bytes are strictly less than 75% (`retained * 4 < buf.len() * 3`)
    /// of the buffer's size, copying surviving long strings into a compact
    /// buffer so low-selectivity views do not pin large page buffers.
    ///
    /// For a PLAIN page buffer whose surviving bytes cover at least half of
    /// the page (`retained >= buf.len() - retained`) and are physically dense
    /// within their bounding span (`span * 3 <= retained * 4`), copies that
    /// contiguous span once into a new owned buffer and rebases the upper 64
    /// bits of each view rather than copying each string individually.
    pub(crate) fn compact_sparse_buffers(&mut self) -> Result<()> {
        self.seal_packed();
        if self.buffers.is_empty() {
            return Ok(());
        }
        if self.buffers.all_kept() {
            self.buffers.clear_retention();
            return Ok(());
        }
        self.seal_built();
        let policy = ViewRetentionPolicy::BATCH_COMPACT;
        let pool = self.pool.clone();
        let n_bufs = self.buffers.len();
        let mut retained = vec![0usize; n_bufs];
        let mut min_off = vec![usize::MAX; n_bufs];
        let mut max_end = vec![0usize; n_bufs];
        for &v in &self.views {
            let len = v as u32 as usize;
            if len > 12 {
                let buf_idx = (v >> 64) as u32 as usize;
                let off = (v >> 96) as u32 as usize;
                retained[buf_idx] = retained[buf_idx].saturating_add(len);
                min_off[buf_idx] = min_off[buf_idx].min(off);
                max_end[buf_idx] = max_end[buf_idx].max(off.saturating_add(len));
            }
        }
        // Shared chunk-wide dictionary buffers (<= 1 MiB) are reused across all
        // batches by refcount; keep them zero-copy whenever this batch retains
        // at least 20% of the buffer's bytes instead of duplicating strings per
        // batch.
        let keep_shared_dict = |origin: BufferOrigin, r: usize, b_len: usize| -> bool {
            origin == BufferOrigin::Dict
                && b_len <= policy.max_shared_dict_bytes
                && policy.shared_dict_min_live.meets(r, b_len)
        };
        let any_sparse =
            self.buffers
                .iter_sealed()
                .enumerate()
                .any(|(i, (buf, origin, retention))| {
                    let r = retained[i];
                    let b_len = buf.len();
                    r == 0
                        || (retention != Retention::Keep
                            && !keep_shared_dict(origin, r, b_len)
                            && !policy.min_live.meets(r, b_len))
                });
        if !any_sparse {
            self.buffers.clear_retention();
            return Ok(());
        }

        let old_slots = self.buffers.take_sealed_for_compaction();
        let mut old_bufs: Vec<Option<(IrBuf<u8>, BufferOrigin)>> = Vec::with_capacity(n_bufs);
        let mut plans = vec![ViewBufPlan::Drop; n_bufs];
        let mut new_buffers: Vec<Option<(IrBuf<u8>, BufferOrigin)>> = Vec::new();
        let mut sparse_total = 0usize;
        for (i, (buf, origin, retention)) in old_slots.into_iter().enumerate() {
            let r = retained[i];
            if r == 0 {
                old_bufs.push(None);
                continue;
            }
            let b_len = buf.bytes().len();
            let keep = retention == Retention::Keep || keep_shared_dict(origin, r, b_len);
            if keep || policy.min_live.meets(r, b_len) {
                let new_idx = ViewBufferTable::checked_index(new_buffers.len())?;
                plans[i] = ViewBufPlan::Keep(new_idx);
                new_buffers.push(Some((buf, origin)));
                old_bufs.push(None);
                continue;
            }
            let allow_span = !matches!(origin, BufferOrigin::Dict | BufferOrigin::Built);
            let lo = min_off[i];
            let hi = max_end[i];
            let span = hi.saturating_sub(lo);
            if allow_span
                && span > 0
                && hi <= b_len
                && policy.span_min_live.meets(r, b_len)
                && policy.span_min_density.meets(r, span)
                && let (Ok(new_idx), Some(base)) = (
                    ViewBufferTable::checked_index(new_buffers.len()),
                    checked_view_offset(lo, 0),
                )
            {
                // No more room than the 4/3 bound of the live bytes allows
                let mut owned = arena(pool.as_ref(), span, policy.max_arena_cap(r))?;
                owned.extend_from_slice(&buf.bytes()[lo..hi]);
                new_buffers.push(Some((seal(pool.as_ref(), owned), BufferOrigin::Packed)));
                plans[i] = ViewBufPlan::Span { new_idx, base };
                old_bufs.push(None);
            } else {
                plans[i] = ViewBufPlan::Pack;
                sparse_total = sparse_total.saturating_add(r);
                old_bufs.push(Some((buf, origin)));
            }
        }

        let mut first_pack = true;
        rewrite_view_buffers(
            &mut self.views,
            AllValidSlots,
            &old_bufs,
            &plans,
            &mut new_buffers,
            MAX_VIEW_OFFSET,
            MAX_VIEW_BUF_INDEX,
            |slot| slot.as_ref().expect("packed slot retained").0.bytes(),
            || {
                if std::mem::take(&mut first_pack) && sparse_total > 0 {
                    let need = sparse_total.min(MAX_VIEW_OFFSET);
                    arena(pool.as_ref(), need, policy.max_arena_cap(need))
                } else {
                    Ok(Vec::new())
                }
            },
            |vec| Some((seal(pool.as_ref(), vec), BufferOrigin::Packed)),
            too_many_view_buffers,
        )?;
        self.buffers.replace_sealed(
            new_buffers
                .into_iter()
                .map(|slot| slot.expect("compacted slot initialized")),
        );
        Ok(())
    }
}
