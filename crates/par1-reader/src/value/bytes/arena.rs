//! Pooled direct-pack byte arena ([`PooledArena`]) and chunked `PLAIN`
//! direct-pack decoder shared by byte-view decoders.

use std::mem::MaybeUninit;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::{ColumnPool, DEFAULT_POOL_SLOT_CAP_BYTES, IrBuf};
use par1_kernel::plain::decode_bytes::{check_truncated_plain_utf8, view_of};
use par1_kernel::utf8::validate_masked_u32;

use super::KEPT_ROOM;
use super::buffer_table::{ViewBufferTable, packed_overflow};
use super::plain_source::{FrameEof, plain_eof_error, try_read_frame};
use super::utf8_run::invalid_utf8;
use crate::page::{PagePool, pooled_bytes};
use crate::value::extent::{MAX_VIEW_OFFSET, ViewRetentionPolicy};
use crate::value::reserve;

/// Builds an inline Arrow byte view (`len <= 12`) directly from `avail` without
/// a cross-crate call, using a single masked 16-byte load when `avail.len() >= 16`
/// and exact-span overlapping loads near the buffer end.
#[inline(always)]
pub(super) fn inline_view_slice(avail: &[u8], len: usize) -> u128 {
    assert!(len <= 12 && len <= avail.len());
    #[cfg(target_endian = "little")]
    {
        if len == 0 {
            return 0;
        }
        if let Some(chunk) = avail.first_chunk::<16>() {
            let raw = u128::from_le_bytes(*chunk);
            let mask = u128::MAX >> (128 - (len as u32) * 8);
            return ((raw & mask) << 32) | (len as u128);
        }
        let slice = &avail[..len];
        let payload: u128 = if len <= 3 {
            let b0 = u128::from(slice[0]);
            let b1 = if len >= 2 {
                u128::from(slice[1]) << 8
            } else {
                0
            };
            let b2 = if len == 3 {
                u128::from(slice[2]) << 16
            } else {
                0
            };
            b0 | b1 | b2
        } else if len <= 8 {
            let lo = u64::from(u32::from_le_bytes(slice[..4].try_into().expect("len >= 4")));
            let hi = u64::from(u32::from_le_bytes(
                slice[len - 4..].try_into().expect("len >= 4"),
            ));
            u128::from(lo | (hi << ((len - 4) * 8)))
        } else {
            let lo = u128::from(u64::from_le_bytes(slice[..8].try_into().expect("len >= 9")));
            let hi = u128::from(u64::from_le_bytes(
                slice[len - 8..].try_into().expect("len >= 9"),
            ));
            lo | (hi << ((len - 8) * 8))
        };
        (payload << 32) | (len as u128)
    }
    #[cfg(not(target_endian = "little"))]
    {
        view_of(&avail[..len], 0, 0)
    }
}

/// Builds an outline Arrow byte view (`len > 12`) directly from its leading
/// 4-byte prefix.
#[inline(always)]
pub(super) fn outline_view_slice(slice: &[u8], buf_idx: u32, offset: u32) -> u128 {
    let len = slice.len();
    debug_assert!(len > 12 && u32::try_from(len).is_ok());
    #[cfg(target_endian = "little")]
    {
        let prefix = u32::from_le_bytes(*slice.first_chunk::<4>().expect("len > 12"));
        (len as u32 as u128)
            | (u128::from(prefix) << 32)
            | (u128::from(buf_idx) << 64)
            | (u128::from(offset) << 96)
    }
    #[cfg(not(target_endian = "little"))]
    {
        view_of(slice, buf_idx, offset)
    }
}

/// # Safety
/// `src` must be readable and `dst` writable for `N` non-overlapping bytes.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "emits fixed-width unaligned copy without short memcpy library calls"
)]
unsafe fn copy_fixed_ptr<const N: usize>(src: *const u8, dst: *mut u8) {
    // SAFETY: [caller] bounds and disjointness guaranteed by `copy_long_ptr`.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, N);
    }
}

/// # Safety
/// `len > 12`, `sp` is readable for `len` bytes, `dp` is writable for `len`
/// bytes, and the source and destination ranges do not overlap.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "copies variable-length direct-pack payloads via overlapping fixed-width copies through 64B"
)]
unsafe fn copy_long_ptr(sp: *const u8, dp: *mut u8, len: usize) {
    debug_assert!(len > 12);
    // SAFETY: [caller] every overlapping read/write pair lies strictly within `0..len`.
    unsafe {
        if len <= 16 {
            copy_fixed_ptr::<8>(sp, dp);
            copy_fixed_ptr::<8>(sp.add(len - 8), dp.add(len - 8));
        } else if len <= 32 {
            copy_fixed_ptr::<16>(sp, dp);
            copy_fixed_ptr::<16>(sp.add(len - 16), dp.add(len - 16));
        } else if len <= 64 {
            copy_fixed_ptr::<16>(sp, dp);
            copy_fixed_ptr::<16>(sp.add(16), dp.add(16));
            copy_fixed_ptr::<16>(sp.add(len - 32), dp.add(len - 32));
            copy_fixed_ptr::<16>(sp.add(len - 16), dp.add(len - 16));
        } else {
            std::ptr::copy_nonoverlapping(sp, dp, len);
        }
    }
}

/// # Safety
/// `12 < len <= u32::MAX as usize` and `sp` must be readable for `len` bytes.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "reads the 4-byte prefix of an already framed outline byte-view payload"
)]
unsafe fn outline_view_ptr(sp: *const u8, len: usize, buf_idx: u32, offset: u32) -> u128 {
    debug_assert!(len > 12 && u32::try_from(len).is_ok());
    #[cfg(target_endian = "little")]
    {
        // SAFETY: [caller] `len > 12` guarantees at least 4 readable bytes at `sp`.
        let prefix = unsafe { sp.cast::<u32>().read_unaligned() };
        (len as u32 as u128)
            | (u128::from(prefix) << 32)
            | (u128::from(buf_idx) << 64)
            | (u128::from(offset) << 96)
    }
    #[cfg(not(target_endian = "little"))]
    {
        // SAFETY: [caller] `sp` is readable for `len` bytes.
        view_of(
            unsafe { std::slice::from_raw_parts(sp, len) },
            buf_idx,
            offset,
        )
    }
}

/// Pooled direct-pack byte arena for copying surviving `> 12B` byte-view
/// payloads with rollover at [`MAX_VIEW_OFFSET`].
#[derive(Default)]
pub(super) struct PooledArena {
    buf: Vec<u8>,
    pool_max_slot_bytes: Option<usize>,
}

impl PooledArena {
    #[inline]
    pub(super) fn len(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub(super) fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    /// Decodes `n` consecutive `PLAIN` byte-array values from the front of
    /// `input` in uninitialized 256-value stack chunks directly into `views`
    /// and `self`, returning the input bytes consumed.
    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "internal direct-pack chunk decoder reusing caller table, pool, and views buffer"
    )]
    pub(super) fn decode_plain_direct_pack_slice(
        &mut self,
        table: &mut ViewBufferTable,
        pool: Option<&Arc<PagePool>>,
        views: &mut Vec<u128>,
        utf8: bool,
        input: &[u8],
        n: usize,
        est: usize,
    ) -> Result<usize> {
        const CHUNK: usize = 256;
        if n > input.len() / 4 {
            if utf8 {
                check_truncated_plain_utf8(input, n).map_err(|_| invalid_utf8())?;
            }
            return Err(ParquetError::eof_fmt(format_args!(
                "PLAIN byte array page ended before {n} values in {} bytes",
                input.len()
            )));
        }
        reserve(views, n)?;
        let mut cur = 0usize;
        let mut left = n;
        let mut spans = [MaybeUninit::<(usize, usize)>::uninit(); CHUNK];
        let mut masked_prefixes = [MaybeUninit::<usize>::uninit(); CHUNK];
        let in_ptr = input.as_ptr();
        let in_len = input.len();

        while left > 0 {
            let k = left.min(CHUNK);
            let run = cur;
            let mut nm = 0usize;
            let mut chunk_long_bytes = 0usize;
            let mut all_long = true;
            for span in &mut spans[..k] {
                let p = cur;
                let Some(frame) = try_read_frame(input, p) else {
                    // SAFETY: [local] `masked_prefixes[..nm]` was written on earlier loop steps.
                    #[expect(
                        unsafe_code,
                        reason = "borrows initialized prefix offsets without zero-initializing stack scratch"
                    )]
                    let prefixes = unsafe {
                        std::slice::from_raw_parts(masked_prefixes.as_ptr().cast::<usize>(), nm)
                    };
                    if utf8 && !validate_masked_u32(&input[run..p], prefixes) {
                        return Err(invalid_utf8());
                    }
                    let kind = if p.checked_add(4).is_none_or(|s| s > in_len) {
                        FrameEof::Prefix
                    } else {
                        FrameEof::Value
                    };
                    return Err(plain_eof_error(kind));
                };
                let len = frame.len() as usize;
                span.write((frame.start(), len));
                if len > 12 {
                    chunk_long_bytes = chunk_long_bytes.saturating_add(len);
                } else {
                    all_long = false;
                }
                if utf8 {
                    masked_prefixes[nm].write(p - run);
                    nm += usize::from(frame.len() & 0x8080_8080 != 0);
                }
                cur = frame.end();
            }
            // SAFETY: [local] all `k` entries of `spans[..k]` and `nm` entries
            // of `masked_prefixes[..nm]` were initialized in the loop above.
            #[expect(
                unsafe_code,
                reason = "borrows initialized stack frame spans and masked prefix offsets"
            )]
            let (spans_init, prefixes) = unsafe {
                (
                    std::slice::from_raw_parts(spans.as_ptr().cast::<(usize, usize)>(), k),
                    std::slice::from_raw_parts(masked_prefixes.as_ptr().cast::<usize>(), nm),
                )
            };
            if utf8 && !validate_masked_u32(&input[run..cur], prefixes) {
                return Err(invalid_utf8());
            }
            if chunk_long_bytes == 0 {
                let old_vlen = views.len();
                let vspare = &mut views.spare_capacity_mut()[..k];
                for (slot, &(start, len)) in vspare.iter_mut().zip(spans_init) {
                    slot.write(inline_view_slice(&input[start..], len));
                }
                // SAFETY: [local] the zipped loop wrote all `k` elements of `vspare`.
                #[expect(
                    unsafe_code,
                    reason = "commits framed inline views written into reserved spare capacity once per chunk"
                )]
                unsafe {
                    views.set_len(old_vlen + k);
                }
            } else if self.buf.len().saturating_add(chunk_long_bytes) <= MAX_VIEW_OFFSET {
                let buf_idx = self.ensure_room(table, pool, chunk_long_bytes, est)?;
                let mut dst_len = self.buf.len();
                let old_vlen = views.len();
                debug_assert!(self.buf.capacity() - dst_len >= chunk_long_bytes);
                let pbase = self.buf.as_mut_ptr();
                let vspare = &mut views.spare_capacity_mut()[..k];
                // SAFETY: [local] `ensure_room` reserved `chunk_long_bytes` in
                // `self.buf`, every `(start, len)` came from `try_read_frame`
                // inside `input` (disjoint from `self.buf`), and
                // `dst_len + chunk_long_bytes <= MAX_VIEW_OFFSET`.
                #[expect(
                    unsafe_code,
                    reason = "packs framed direct-pack chunk bytes and views without per-value bounds or Vec length churn"
                )]
                unsafe {
                    if all_long {
                        for (slot, &(start, len)) in vspare.iter_mut().zip(spans_init) {
                            let sp = in_ptr.add(start);
                            copy_long_ptr(sp, pbase.add(dst_len), len);
                            slot.write(outline_view_ptr(sp, len, buf_idx, dst_len as u32));
                            dst_len += len;
                        }
                    } else {
                        for (slot, &(start, len)) in vspare.iter_mut().zip(spans_init) {
                            let sp = in_ptr.add(start);
                            let view = if len <= 12 {
                                let avail = std::slice::from_raw_parts(sp, in_len - start);
                                inline_view_slice(avail, len)
                            } else {
                                copy_long_ptr(sp, pbase.add(dst_len), len);
                                let v = outline_view_ptr(sp, len, buf_idx, dst_len as u32);
                                dst_len += len;
                                v
                            };
                            slot.write(view);
                        }
                    }
                    self.buf.set_len(dst_len);
                    views.set_len(old_vlen + k);
                }
            } else {
                for &(start, len) in spans_init {
                    let slice = &input[start..start + len];
                    let view = if len <= 12 {
                        view_of(slice, 0, 0)
                    } else {
                        let (buf_idx, offset) = self.append(table, pool, slice, est)?;
                        view_of(slice, buf_idx, offset)
                    };
                    views.push(view);
                }
            }
            left -= k;
        }
        Ok(cur)
    }

    /// Appends `slice` (and an optional trailing `0x00` separator) directly
    /// into spare capacity without expanding fixed-width overlapping branches
    /// at compact per-value call sites.
    #[inline(always)]
    pub(super) fn extend_within_cap(&mut self, slice: &[u8], trailing_nul: bool) {
        let len = slice.len();
        let alloc_len = len + usize::from(trailing_nul);
        let old = self.buf.len();
        if self.buf.capacity() - old < alloc_len {
            self.extend_slow(slice, trailing_nul);
            return;
        }
        // SAFETY: [local] the guard ensured `old + alloc_len <= self.buf.capacity()`,
        // `slice` cannot alias `self.buf`'s spare capacity, and copying `len` bytes
        // plus any trailing NUL initializes `old..old + alloc_len`.
        #[expect(
            unsafe_code,
            reason = "copies payload directly into pre-checked spare capacity without inline Vec growth paths"
        )]
        unsafe {
            let out = self.buf.spare_capacity_mut().as_mut_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(slice.as_ptr(), out, len);
            if trailing_nul {
                *out.add(len) = 0;
            }
            self.buf.set_len(old + alloc_len);
        }
    }

    #[cold]
    #[inline(never)]
    fn extend_slow(&mut self, slice: &[u8], trailing_nul: bool) {
        self.buf.extend_from_slice(slice);
        if trailing_nul {
            self.buf.push(0);
        }
    }

    #[inline]
    pub(super) fn would_overflow(&self, table: &ViewBufferTable, need: usize) -> bool {
        table.packed_index().is_some() && self.buf.len().saturating_add(need) > MAX_VIEW_OFFSET
    }

    /// Ensures the active arena has a kept slot in `table` and spare capacity
    /// for `need` additional bytes without exceeding [`MAX_VIEW_OFFSET`],
    /// rolling over to a new slot when required.
    pub(super) fn ensure_room(
        &mut self,
        table: &mut ViewBufferTable,
        pool: Option<&Arc<PagePool>>,
        need: usize,
        est: usize,
    ) -> Result<u32> {
        if need > MAX_VIEW_OFFSET {
            return Err(packed_overflow(need));
        }
        if self.would_overflow(table, need) {
            self.seal(table, pool);
        }
        if let Some(idx) = table.packed_index() {
            reserve(&mut self.buf, need)?;
            return Ok(idx);
        }
        let target = need.max(est).min(MAX_VIEW_OFFSET);
        let max_cap = ViewRetentionPolicy::BATCH_COMPACT.max_arena_cap(target);
        if self.buf.capacity() == 0
            && target >= 4096
            && let Some(pool) = pool
            && let Some(mut vec) = pool.acquire_within(target, max_cap)
        {
            vec.clear();
            self.buf = vec;
        } else {
            let room = if target >= 4096 && pool.is_some() {
                target.saturating_add(target / 8).min(MAX_VIEW_OFFSET)
            } else {
                target
            };
            reserve(&mut self.buf, room)?;
        }
        table.open_packed()
    }

    /// Appends `slice` into the active arena (rolling over if needed) and
    /// returns `(buf_index, offset)`.
    #[inline]
    pub(super) fn append(
        &mut self,
        table: &mut ViewBufferTable,
        pool: Option<&Arc<PagePool>>,
        slice: &[u8],
        est: usize,
    ) -> Result<(u32, u32)> {
        let len = slice.len();
        if len > MAX_VIEW_OFFSET {
            return Err(packed_overflow(len));
        }
        let buf_idx = self.ensure_room(table, pool, len, est)?;
        let start = self.buf.len();
        let offset =
            ViewBufferTable::checked_range(start, len).ok_or_else(|| packed_overflow(len))?;
        self.buf.extend_from_slice(slice);
        Ok((buf_idx, offset))
    }

    /// Seals the active arena into its open slot in `table`, shrinking
    /// allocations that retain more than `len + KEPT_ROOM` spare bytes and
    /// returning oversized buffers to `pool`.
    pub(super) fn seal(&mut self, table: &mut ViewBufferTable, pool: Option<&Arc<PagePool>>) {
        if table.packed_index().is_none() {
            return;
        }
        let mut packed = std::mem::take(&mut self.buf);
        let storage = if self
            .pool_max_slot_bytes
            .is_some_and(|max| packed.capacity() <= max)
        {
            IrBuf::from_vec(packed)
        } else {
            let len = packed.len();
            let cap = packed.capacity();
            if cap.saturating_sub(len) > len.saturating_add(KEPT_ROOM) {
                let max_cap = len.saturating_add(KEPT_ROOM);
                let mut exact = pool
                    .and_then(|pool| pool.acquire_within(len, max_cap))
                    .unwrap_or_else(|| Vec::with_capacity(len));
                exact.clear();
                exact.extend_from_slice(&packed);
                if let Some(pool) = pool
                    && cap >= 4096
                {
                    pool.release(packed);
                }
                packed = exact;
            }
            if let Some(pool) = pool
                && packed.capacity() >= 4096
            {
                pooled_bytes(packed, pool).into()
            } else {
                IrBuf::from_vec(packed)
            }
        };
        table.seal_packed(|| storage);
    }

    #[inline]
    pub(super) fn prepare_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.pool_max_slot_bytes = Some(DEFAULT_POOL_SLOT_CAP_BYTES);
        if self.buf.is_empty() && self.buf.capacity() == 0 {
            let packed = pool.take_view_slab();
            if packed.capacity() > 0 {
                self.buf = packed;
            }
        }
    }

    #[inline]
    pub(super) fn release_pool(&mut self, pool: &mut ColumnPool<'_>) {
        self.pool_max_slot_bytes = None;
        if self.buf.is_empty() {
            let _ = pool.put_view_slab(std::mem::take(&mut self.buf));
        }
    }

    #[inline]
    pub(super) fn clear_pool_mode(&mut self) {
        self.pool_max_slot_bytes = None;
    }
}
