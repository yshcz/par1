//! Post-selection compaction of sparse [`Views`] backing buffers into pooled
//! arenas.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::column::Values as Storage;

use super::super::page::{PagePool, pooled_bytes};
use super::fit;
use super::views::Views;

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
        ParquetError::General(format!("cannot allocate {room} bytes of values: {e}"))
    })?;
    Ok(vec)
}

/// `vec` as an array buffer, returned to `pool` on its last drop.
fn seal(pool: Option<&Arc<PagePool>>, vec: Vec<u8>) -> Storage<u8> {
    match pool {
        Some(pool) => Storage::Shared(pooled_bytes(vec, pool).into()),
        None => Storage::Owned(vec),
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
    pub(in super::super) fn compact_sparse_buffers(&mut self) -> Result<()> {
        self.seal_packed();
        if self.buffers.is_empty() {
            self.keep_buffers.clear();
            return Ok(());
        }
        if self.keep_buffers.len() == self.buffers.len()
            && self.keep_buffers.iter().all(|&keep| keep)
        {
            self.keep_buffers.clear();
            return Ok(());
        }
        let built_idx = self.built_index.take().map(|i| i as usize);
        if let Some(index) = built_idx {
            let built = Storage::Owned(fit(std::mem::take(&mut self.built)));
            if let Some(slot) = self.buffers.get_mut(index) {
                *slot = built;
            }
        }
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
        let dict_start = self.dict_shift.map(|s| s as usize);
        let dict_end = dict_start.map(|s| s + self.dict_buf_count);
        // Shared chunk-wide dictionary buffers (<= 1 MiB) are reused across all
        // batches by refcount; keep them zero-copy whenever this batch retains
        // at least 20% of the buffer's bytes instead of duplicating strings per
        // batch.
        let keep_shared_dict = |i: usize, r: usize, b_len: usize| -> bool {
            dict_start
                .zip(dict_end)
                .is_some_and(|(s, e)| i >= s && i < e)
                && b_len <= (1 << 20)
                && r.saturating_mul(5) >= b_len
        };
        let any_sparse = self.buffers.iter().enumerate().any(|(i, buf)| {
            let r = retained[i];
            let b_len = buf.bytes().len();
            r == 0
                || (!self.is_kept(i)
                    && !keep_shared_dict(i, r, b_len)
                    && r.saturating_mul(4) < b_len.saturating_mul(3))
        });
        if !any_sparse {
            self.keep_buffers.clear();
            return Ok(());
        }

        #[derive(Clone, Copy)]
        enum Plan {
            Drop,
            Keep(u32),
            Span { new_idx: u32, base: u32 },
            Pack,
        }

        let mut plans = vec![Plan::Drop; n_bufs];
        let mut new_buffers = Vec::new();
        let mut sparse_total = 0usize;
        for (i, buf) in self.buffers.iter_mut().enumerate() {
            let r = retained[i];
            if r == 0 {
                continue;
            }
            let b_len = buf.bytes().len();
            let keep =
                self.keep_buffers.get(i).copied().unwrap_or(false) || keep_shared_dict(i, r, b_len);
            if keep || r.saturating_mul(4) >= b_len.saturating_mul(3) {
                let new_idx = u32::try_from(new_buffers.len())
                    .map_err(|_| ParquetError::General("too many view buffers".to_string()))?;
                plans[i] = Plan::Keep(new_idx);
                new_buffers.push(std::mem::replace(buf, Storage::Owned(Vec::new())));
                continue;
            }
            let is_dict = dict_start
                .zip(dict_end)
                .is_some_and(|(s, e)| i >= s && i < e);
            let is_built = built_idx == Some(i);
            let lo = min_off[i];
            let hi = max_end[i];
            let span = hi.saturating_sub(lo);
            if !is_dict
                && !is_built
                && span > 0
                && hi <= b_len
                && r >= b_len - r
                && span.saturating_mul(3) <= r.saturating_mul(4)
                && let (Ok(new_idx), Ok(base)) =
                    (u32::try_from(new_buffers.len()), u32::try_from(lo))
            {
                // No more room than the 4/3 bound of the live bytes allows
                let mut owned = arena(pool.as_ref(), span, r.saturating_mul(4) / 3)?;
                owned.extend_from_slice(&buf.bytes()[lo..hi]);
                new_buffers.push(seal(pool.as_ref(), owned));
                plans[i] = Plan::Span { new_idx, base };
            } else {
                plans[i] = Plan::Pack;
                sparse_total = sparse_total.saturating_add(r);
            }
        }

        let mut compact_data: Vec<u8> = if sparse_total > 0 {
            let need = sparse_total.min(u32::MAX as usize);
            arena(pool.as_ref(), need, need.saturating_mul(4) / 3)?
        } else {
            Vec::new()
        };
        let mut compact_buf_idx = u32::try_from(new_buffers.len())
            .map_err(|_| ParquetError::General("too many view buffers".to_string()))?;

        for v in &mut self.views {
            let len = *v as u32 as usize;
            if len <= 12 {
                continue;
            }
            let old_idx = (*v >> 64) as u32 as usize;
            match plans[old_idx] {
                Plan::Keep(new_idx) => {
                    *v = (*v & !(0xFFFF_FFFFu128 << 64)) | (u128::from(new_idx) << 64);
                }
                Plan::Span { new_idx, base } => {
                    let old_off = (*v >> 96) as u32;
                    let new_off = old_off - base;
                    let low64 = *v as u64;
                    *v = u128::from(low64)
                        | (u128::from(new_idx) << 64)
                        | (u128::from(new_off) << 96);
                }
                Plan::Pack => {
                    let old_off = (*v >> 96) as u32 as usize;
                    let slice = &self.buffers[old_idx].bytes()[old_off..old_off + len];
                    if compact_data.len().saturating_add(len) > u32::MAX as usize {
                        new_buffers.push(seal(pool.as_ref(), std::mem::take(&mut compact_data)));
                        compact_buf_idx = u32::try_from(new_buffers.len()).map_err(|_| {
                            ParquetError::General("too many view buffers".to_string())
                        })?;
                    }
                    let new_off = compact_data.len() as u32;
                    compact_data.extend_from_slice(slice);
                    let low64 = *v as u64;
                    *v = u128::from(low64)
                        | (u128::from(compact_buf_idx) << 64)
                        | (u128::from(new_off) << 96);
                }
                Plan::Drop => unreachable!("long view referenced dropped buffer"),
            }
        }

        if !compact_data.is_empty() {
            new_buffers.push(seal(pool.as_ref(), compact_data));
        }
        self.buffers = new_buffers;
        self.keep_buffers.clear();
        self.page = None;
        self.dict_shift = None;
        self.dict_buf_count = 0;
        Ok(())
    }
}
