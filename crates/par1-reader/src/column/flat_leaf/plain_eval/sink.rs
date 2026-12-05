//! View sinks for PLAIN byte-array predicate evaluation.

use par1_format::errors::Result;
use par1_kernel::plain::decode_bytes::{inline_view, long_view};

use super::super::super::bytes::Views;
use super::super::super::value::Batch;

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

/// Destination for passing row views in PLAIN evaluation.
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
}
