//! Row- and chunk-level view sinks and passing-row gather helpers for `PLAIN`
//! byte-array predicate evaluation.

use par1_format::errors::Result;

use crate::value::bytes::{
    DirectPackWriter, FramedPlainChunk, PageViewWriter, Utf8PlainChunk, Views,
};
use crate::value::extent::{MAX_VIEW_OFFSET, ViewRetentionPolicy};
use crate::value::{Batch, PageCtl};

/// Framed chunk payload carrying a type-level UTF-8 witness when scanning
/// UTF-8 columns so [`Views`] pushers never rely on caller control flow.
#[derive(Clone, Copy)]
pub(super) enum ChunkPayload<'a> {
    Utf8(&'a Utf8PlainChunk<'a>),
    Binary(&'a FramedPlainChunk<'a>),
}

impl<'a> ChunkPayload<'a> {
    #[inline(always)]
    pub(super) fn framed(self) -> &'a FramedPlainChunk<'a> {
        match self {
            Self::Utf8(chunk) => chunk.as_framed(),
            Self::Binary(chunk) => chunk,
        }
    }
}

/// Borrowed slice metadata describing passing rows within an already-framed
/// 256-row chunk.
pub(super) struct PassingChunk<'a> {
    pub(super) payload: ChunkPayload<'a>,
    pub(super) c_rows: usize,
    pub(super) pass_words: &'a [u64],
    pub(super) pass_count: usize,
    pub(super) valid_words: &'a [u64; 4],
    pub(super) is_nullable: bool,
}

/// Visits every passing row in `passing.pass_words`, invoking `emit(None)` for
/// passing nulls and `emit(Some(val_idx))` for passing non-null values.
#[inline(always)]
fn for_each_passing_row(
    passing: &PassingChunk<'_>,
    mut emit: impl FnMut(Option<usize>) -> Result<()>,
) -> Result<()> {
    let row_to_val = passing.payload.framed().row_to_val();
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
                row_to_val[row] as usize
            } else {
                row
            };
            emit(Some(val_idx))?;
        }
    }
    Ok(())
}

/// Emits zero-copy (or inline) views through `writer` for all passing rows in
/// `passing`.
#[inline]
fn emit_zero_copy_chunk(
    passing: &PassingChunk<'_>,
    writer: &mut PageViewWriter<'_>,
    batch: &mut Batch,
) -> Result<()> {
    match passing.payload {
        ChunkPayload::Utf8(chunk) => for_each_passing_row(passing, |val| match val {
            None => {
                writer.push_null()?;
                batch.null(1);
                Ok(())
            }
            Some(val_idx) => {
                writer.push_utf8_chunk_entry(chunk, val_idx)?;
                batch.valid(1);
                Ok(())
            }
        }),
        ChunkPayload::Binary(chunk) => for_each_passing_row(passing, |val| match val {
            None => {
                writer.push_null()?;
                batch.null(1);
                Ok(())
            }
            Some(val_idx) => {
                let (val_start, val_end) = chunk.entry_range(val_idx);
                let abs_start = chunk.chunk_start() + val_start;
                writer.push_binary_slice(chunk.data(), abs_start, val_end - val_start)?;
                batch.valid(1);
                Ok(())
            }
        }),
    }
}

/// Direct-packs surviving `> 12B` payloads from `passing` through `dp`.
#[inline]
fn emit_direct_pack_chunk_writer(
    passing: &PassingChunk<'_>,
    dp: &mut DirectPackWriter<'_>,
    est: usize,
    batch: &mut Batch,
) -> Result<()> {
    match passing.payload {
        ChunkPayload::Utf8(chunk) => for_each_passing_row(passing, |val| match val {
            None => {
                dp.push_null()?;
                batch.null(1);
                Ok(())
            }
            Some(val_idx) => {
                dp.push_utf8_chunk_entry(chunk, val_idx, est)?;
                batch.valid(1);
                Ok(())
            }
        }),
        ChunkPayload::Binary(chunk) => for_each_passing_row(passing, |val| match val {
            None => {
                dp.push_null()?;
                batch.null(1);
                Ok(())
            }
            Some(val_idx) => {
                let slice = chunk.entry_bytes(val_idx);
                dp.push_binary(slice, est.max(slice.len()))?;
                batch.valid(1);
                Ok(())
            }
        }),
    }
}

/// Direct-packs surviving `> 12B` payloads from `passing` into `views`.
#[inline]
fn emit_direct_pack_chunk(
    passing: &PassingChunk<'_>,
    views: &mut Views,
    est: usize,
    batch: &mut Batch,
) -> Result<()> {
    let mut dp = views.direct_pack_writer();
    emit_direct_pack_chunk_writer(passing, &mut dp, est, batch)
}

/// Row- and chunk-level destination for passing views once the zero-copy or
/// direct-pack ownership mode is fixed for the scan.
pub(super) enum ChunkViewSink<'a> {
    None,
    DirectPack { views: &'a mut Views, est: usize },
    ZeroCopy(PageViewWriter<'a>),
}

impl ChunkViewSink<'_> {
    #[inline(always)]
    pub(super) fn push_null(&mut self, batch: &mut Batch) -> Result<()> {
        match self {
            Self::None => {}
            Self::DirectPack { views, .. } => {
                views.push_null_view()?;
                batch.null(1);
            }
            Self::ZeroCopy(writer) => {
                writer.push_null()?;
                batch.null(1);
            }
        }
        Ok(())
    }

    #[inline(always)]
    pub(super) fn push_binary(
        &mut self,
        data: &[u8],
        start: usize,
        len: usize,
        batch: &mut Batch,
    ) -> Result<()> {
        match self {
            Self::None => {}
            Self::DirectPack { views, est } => {
                views.push_direct_pack_binary(&data[start..start + len], (*est).max(len))?;
                batch.valid(1);
            }
            Self::ZeroCopy(writer) => {
                writer.push_binary_slice(data, start, len)?;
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
            Self::ZeroCopy(writer) => emit_zero_copy_chunk(passing, writer, batch),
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
        let data_len = passing.payload.framed().data().len();
        if ViewRetentionPolicy::FILTER_CHUNK
            .min_live
            .meets(passing.pass_count, passing.c_rows)
            && self
                .ctx
                .values_start()
                .checked_add(data_len)
                .is_some_and(|end| end <= MAX_VIEW_OFFSET)
        {
            self.views.reserve_views(passing.pass_count)?;
            let mut writer = self.views.page_writer(self.ctx)?;
            emit_zero_copy_chunk(passing, &mut writer, batch)
        } else {
            emit_direct_pack_chunk(passing, self.views, self.est, batch)
        }
    }
}

/// Target passed through chunked framing evaluation for either a fixed
/// [`ChunkViewSink`], a flushed writer, or a chunk-only [`AdaptiveSink`].
pub(super) enum FramedChunkSink<'s, 'a> {
    Fixed(&'s mut ChunkViewSink<'a>),
    DirectPack {
        dp: &'s mut DirectPackWriter<'a>,
        est: usize,
    },
    ZeroCopy(&'s mut PageViewWriter<'a>),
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
            Self::DirectPack { dp, est } => emit_direct_pack_chunk_writer(passing, dp, *est, batch),
            Self::ZeroCopy(writer) => emit_zero_copy_chunk(passing, writer, batch),
            Self::Adaptive(sink) => sink.emit_chunk(passing, batch),
        }
    }
}
