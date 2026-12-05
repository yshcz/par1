//! Chunk-level view sinks and passing-row gather helpers for PLAIN byte-array
//! predicate evaluation.

use par1_format::errors::Result;
use par1_kernel::plain::decode_bytes::{inline_view, long_view};

use super::super::super::bytes::Views;
use super::super::super::value::{Batch, PageCtx, reserve};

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

/// Visits every passing row in `pass_words` of an already-framed 256-row chunk,
/// invoking `emit(None)` for passing nulls and `emit(Some((val_start, val_end)))`
/// (chunk-relative offsets) for passing non-null values.
#[inline(always)]
fn for_each_passing_row(
    pass_words: &[u64],
    valid_words: &[u64; 4],
    is_nullable: bool,
    row_to_val: &[u16; 256],
    val_ends: &[usize; 256],
    mut emit: impl FnMut(Option<(usize, usize)>) -> Result<()>,
) -> Result<()> {
    for (w, &pw) in pass_words.iter().enumerate() {
        let mut bits = pw;
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let row = w * 64 + tz;
            if is_nullable && (valid_words[w] >> tz) & 1 == 0 {
                emit(None)?;
                continue;
            }
            let val_idx = if is_nullable {
                row_to_val[row] as usize
            } else {
                row
            };
            let val_end = val_ends[val_idx];
            let val_start = if val_idx == 0 {
                4
            } else {
                val_ends[val_idx - 1] + 4
            };
            emit(Some((val_start, val_end)))?;
        }
    }
    Ok(())
}

/// Destination for passing row views in chunked and narrowed PLAIN evaluation.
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
    Adaptive {
        views: &'a mut Views,
        ctx: &'a PageCtx<'a>,
        est: usize,
    },
}

impl ChunkViewSink<'_> {
    #[inline]
    pub(super) fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        match self {
            Self::None => {}
            Self::DirectPack { views, .. } | Self::Adaptive { views, .. } => {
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
            Self::DirectPack { views, est } | Self::Adaptive { views, est, .. } => {
                views.push_direct_pack_bytes(&data[start..start + len], *est)?;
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

    /// Emits views for all `pass_count` passing rows in an already-framed
    /// 256-row chunk (`data[chunk_start..]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "chunk-level sink emission sharing caller stack arrays"
    )]
    #[inline(always)]
    pub(super) fn emit_chunk(
        &mut self,
        data: &[u8],
        chunk: &[u8],
        chunk_start: usize,
        c_rows: usize,
        pass_words: &[u64],
        pass_count: usize,
        valid_words: &[u64; 4],
        is_nullable: bool,
        row_to_val: &[u16; 256],
        val_ends: &[usize; 256],
        batch: &mut Batch,
    ) -> Result<()> {
        match self {
            Self::None => Ok(()),
            Self::ZeroCopy {
                dst,
                base,
                index,
                long,
            } => {
                let base = *base;
                let index = *index;
                for_each_passing_row(
                    pass_words,
                    valid_words,
                    is_nullable,
                    row_to_val,
                    val_ends,
                    |val| match val {
                        None => {
                            dst.push(0);
                            batch.null(1);
                            Ok(())
                        }
                        Some((val_start, val_end)) => {
                            let len = val_end - val_start;
                            let abs_start = chunk_start + val_start;
                            *long |= len > 12;
                            dst.push(plain_view(
                                data,
                                abs_start,
                                len,
                                index,
                                (base + abs_start) as u32,
                            ));
                            batch.valid(1);
                            Ok(())
                        }
                    },
                )
            }
            Self::Adaptive { views, ctx, .. }
                if pass_count.saturating_mul(2) >= c_rows
                    && ctx
                        .values_start
                        .checked_add(data.len())
                        .is_some_and(|e| u32::try_from(e).is_ok()) =>
            {
                let base = ctx.values_start;
                views.page_views(ctx, |dst, index| {
                    reserve(dst, pass_count)?;
                    let mut long = false;
                    for_each_passing_row(
                        pass_words,
                        valid_words,
                        is_nullable,
                        row_to_val,
                        val_ends,
                        |val| match val {
                            None => {
                                dst.push(0);
                                batch.null(1);
                                Ok(())
                            }
                            Some((val_start, val_end)) => {
                                let len = val_end - val_start;
                                let abs_start = chunk_start + val_start;
                                long |= len > 12;
                                dst.push(plain_view(
                                    data,
                                    abs_start,
                                    len,
                                    index,
                                    (base + abs_start) as u32,
                                ));
                                batch.valid(1);
                                Ok(())
                            }
                        },
                    )?;
                    Ok(Some(long))
                })
            }
            Self::DirectPack { views, est } | Self::Adaptive { views, est, .. } => {
                let est = *est;
                for_each_passing_row(
                    pass_words,
                    valid_words,
                    is_nullable,
                    row_to_val,
                    val_ends,
                    |val| match val {
                        None => {
                            views.push_null_view()?;
                            batch.null(1);
                            Ok(())
                        }
                        Some((val_start, val_end)) => {
                            let slice = &chunk[val_start..val_end];
                            views.push_direct_pack_bytes(slice, est.max(slice.len()))?;
                            batch.valid(1);
                            Ok(())
                        }
                    },
                )
            }
        }
    }
}
