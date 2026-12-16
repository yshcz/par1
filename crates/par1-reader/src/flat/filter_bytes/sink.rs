//! Row- and chunk-level view sinks and passing-row gather helpers for `PLAIN`
//! byte-array predicate evaluation.

use par1_format::errors::Result;
use par1_kernel::plain::decode_bytes::{inline_view, long_view};

use crate::value::bytes::Views;
use crate::value::extent::{MAX_VIEW_OFFSET, ViewRetentionPolicy};
use crate::value::{Batch, PageCtl, reserve};

/// The 16-byte view of the value of `len` bytes at `start` of `data`, after
/// its 4-byte length prefix: inline up to 12 bytes, else at `at` of `buffer`.
#[inline(always)]
pub(super) fn plain_view(data: &[u8], start: usize, len: usize, buffer: u32, at: u32) -> u128 {
    if len <= 12 {
        inline_view(data, start - 4, len)
    } else {
        long_view(&data[start..start + len], buffer, at)
    }
}

/// Borrowed slice metadata describing passing rows within an already-framed
/// 256-row chunk (`data[chunk_start..]`).
pub(super) struct PassingChunk<'a> {
    pub(super) data: &'a [u8],
    pub(super) chunk: &'a [u8],
    pub(super) chunk_start: usize,
    pub(super) c_rows: usize,
    pub(super) pass_words: &'a [u64],
    pub(super) pass_count: usize,
    pub(super) valid_words: &'a [u64; 4],
    pub(super) is_nullable: bool,
    pub(super) row_to_val: &'a [u16; 256],
    pub(super) val_ends: &'a [usize; 256],
}

/// Visits every passing row in `passing.pass_words`, invoking `emit(None)` for
/// passing nulls and `emit(Some((val_start, val_end)))` (chunk-relative
/// offsets) for passing non-null values.
#[inline(always)]
fn for_each_passing_row(
    passing: &PassingChunk<'_>,
    mut emit: impl FnMut(Option<(usize, usize)>) -> Result<()>,
) -> Result<()> {
    for (w, &pw) in passing.pass_words.iter().enumerate() {
        let mut bits = pw;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let row = w * 64 + tz;
            if passing.is_nullable && (passing.valid_words[w] >> tz) & 1 == 0 {
                emit(None)?;
                continue;
            }
            let val_idx = if passing.is_nullable {
                passing.row_to_val[row] as usize
            } else {
                row
            };
            let val_end = passing.val_ends[val_idx];
            let val_start = if val_idx == 0 {
                4
            } else {
                passing.val_ends[val_idx - 1] + 4
            };
            emit(Some((val_start, val_end)))?;
        }
    }
    Ok(())
}

/// Emits zero-copy (or inline) views referencing `passing.data` at buffer
/// `index` (starting at `base`) for all passing rows in `passing`.
#[inline]
fn emit_zero_copy_chunk(
    passing: &PassingChunk<'_>,
    dst: &mut Vec<u128>,
    base: usize,
    index: u32,
    long: &mut bool,
    batch: &mut Batch,
) -> Result<()> {
    for_each_passing_row(passing, |val| match val {
        None => {
            dst.push(0);
            batch.null(1);
            Ok(())
        }
        Some((val_start, val_end)) => {
            let len = val_end - val_start;
            let abs_start = passing.chunk_start + val_start;
            *long |= len > 12;
            dst.push(plain_view(
                passing.data,
                abs_start,
                len,
                index,
                (base + abs_start) as u32,
            ));
            batch.valid(1);
            Ok(())
        }
    })
}

/// Direct-packs surviving `> 12B` payloads from `passing.chunk` into `views`.
#[inline]
fn emit_direct_pack_chunk(
    passing: &PassingChunk<'_>,
    views: &mut Views,
    est: usize,
    batch: &mut Batch,
) -> Result<()> {
    for_each_passing_row(passing, |val| match val {
        None => {
            views.push_null_view()?;
            batch.null(1);
            Ok(())
        }
        Some((val_start, val_end)) => {
            let slice = &passing.chunk[val_start..val_end];
            views.push_direct_pack_bytes(slice, est.max(slice.len()))?;
            batch.valid(1);
            Ok(())
        }
    })
}

/// Row- and chunk-level destination for passing views once the zero-copy or
/// direct-pack ownership mode is fixed for the scan.
pub(super) enum ChunkViewSink<'a> {
    None,
    DirectPack {
        views: &'a mut Views,
        est: usize,
    },
    ZeroCopy {
        dst: &'a mut Vec<u128>,
        base: usize,
        index: u32,
        long: bool,
    },
}

impl ChunkViewSink<'_> {
    #[inline]
    pub(super) fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        match self {
            Self::None => {}
            Self::DirectPack { views, .. } => {
                views.push_null_view()?;
                batch.null(1);
            }
            Self::ZeroCopy { dst, .. } => {
                dst.push(0);
                batch.null(1);
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn push_value(
        &mut self,
        data: &[u8],
        start: usize,
        len: usize,
        batch: &mut Batch,
    ) -> Result<()> {
        match self {
            Self::None => {}
            Self::DirectPack { views, est } => {
                views.push_direct_pack_bytes(&data[start..start + len], (*est).max(len))?;
                batch.valid(1);
            }
            Self::ZeroCopy {
                dst,
                base,
                index,
                long,
            } => {
                *long |= len > 12;
                dst.push(plain_view(data, start, len, *index, (*base + start) as u32));
                batch.valid(1);
            }
        }
        Ok(())
    }

    /// Emits views for all passing rows in an already-framed 256-row chunk.
    #[inline(never)]
    pub(super) fn emit_chunk(
        &mut self,
        passing: &PassingChunk<'_>,
        batch: &mut Batch,
    ) -> Result<()> {
        match self {
            Self::None => Ok(()),
            Self::ZeroCopy {
                dst,
                base,
                index,
                long,
            } => emit_zero_copy_chunk(passing, dst, *base, *index, long, batch),
            Self::DirectPack { views, est } => emit_direct_pack_chunk(passing, views, *est, batch),
        }
    }
}

/// Chunk-level destination for full-page `PLAIN` evaluation that chooses
/// zero-copy page references on dense passing chunks and direct-packs sparse
/// chunks. Kept separate from [`ChunkViewSink`] so row-level emission cannot
/// bypass the per-chunk density decision.
pub(super) struct AdaptiveSink<'a> {
    pub(super) views: &'a mut Views,
    pub(super) ctx: &'a PageCtl<'a>,
    pub(super) est: usize,
}

impl AdaptiveSink<'_> {
    /// Emits views for all passing rows in `passing`, sharing the page buffer
    /// zero-copy when chunk survival meets [`ViewRetentionPolicy::FILTER_CHUNK`]
    /// and page offsets stay within [`MAX_VIEW_OFFSET`].
    #[inline(never)]
    pub(super) fn emit_chunk(
        &mut self,
        passing: &PassingChunk<'_>,
        batch: &mut Batch,
    ) -> Result<()> {
        if ViewRetentionPolicy::FILTER_CHUNK
            .min_live
            .meets(passing.pass_count, passing.c_rows)
            && self
                .ctx
                .values_start
                .checked_add(passing.data.len())
                .is_some_and(|end| end <= MAX_VIEW_OFFSET)
        {
            let base = self.ctx.values_start;
            self.views.page_views(self.ctx, |dst, index| {
                reserve(dst, passing.pass_count)?;
                let mut long = false;
                emit_zero_copy_chunk(passing, dst, base, index, &mut long, batch)?;
                Ok(Some(long))
            })
        } else {
            emit_direct_pack_chunk(passing, self.views, self.est, batch)
        }
    }
}

/// Target passed through chunked framing evaluation for either a fixed
/// [`ChunkViewSink`] or a chunk-only [`AdaptiveSink`].
pub(super) enum FramedChunkSink<'s, 'a> {
    Fixed(&'s mut ChunkViewSink<'a>),
    Adaptive(&'s mut AdaptiveSink<'a>),
}

impl FramedChunkSink<'_, '_> {
    #[inline]
    pub(super) fn emit_chunk(
        &mut self,
        passing: &PassingChunk<'_>,
        batch: &mut Batch,
    ) -> Result<()> {
        match self {
            Self::Fixed(sink) => sink.emit_chunk(passing, batch),
            Self::Adaptive(sink) => sink.emit_chunk(passing, batch),
        }
    }
}
