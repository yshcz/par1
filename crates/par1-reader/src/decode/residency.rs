//! Column-decoder handles and staged chunk bytes.

use std::collections::VecDeque;

use par1_format::errors::Result;
use par1_ir::IrColumn;

use crate::leaf::FlatLeafDecoder;
use crate::nested::NestedDecoder;
use crate::page::{PageMetrics, SparsePage};
use crate::value::ChunkDecodeInfo;

/// The reader of a decoded column.
#[derive(Debug)]
pub(crate) enum ColumnDecoder {
    Flat(FlatLeafDecoder),
    Nested(NestedDecoder),
}

impl ColumnDecoder {
    pub(super) fn read(&mut self, n: usize) -> Result<IrColumn> {
        match self {
            Self::Flat(r) => r.read_ir(n),
            Self::Nested(r) => r.read_ir(n),
        }
    }

    pub(super) fn skip(&mut self, n: usize) -> Result<usize> {
        match self {
            Self::Flat(r) => r.skip_deferred(n),
            Self::Nested(r) => r.skip(n),
        }
    }

    pub(super) fn rows_left(&self) -> u64 {
        match self {
            Self::Flat(r) => r.rows_left(),
            Self::Nested(r) => r.rows_left(),
        }
    }

    pub(super) fn take_page_metrics(&mut self) -> PageMetrics {
        match self {
            Self::Flat(r) => r.take_page_metrics(),
            Self::Nested(r) => r.take_page_metrics(),
        }
    }

    pub(super) fn push_sparse_pages(&mut self, leaf: usize, pages: Vec<SparsePage>) {
        match self {
            Self::Flat(r) => r.push_sparse_pages(pages),
            Self::Nested(r) => r.push_sparse_pages(leaf, pages),
        }
    }
}

/// Per-column decoder handle and deferred skip count inside
/// [`OpenDecodeState`](super::state::OpenDecodeState).
#[derive(Debug)]
pub(super) struct ColumnCursor {
    pub(super) decoder: Option<ColumnDecoder>,
    pub(super) pending_skips: usize,
}

impl ColumnCursor {
    #[inline]
    pub(super) fn unopened() -> Self {
        Self {
            decoder: None,
            pending_skips: 0,
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn open(decoder: ColumnDecoder) -> Self {
        Self {
            decoder: Some(decoder),
            pending_skips: 0,
        }
    }
}

/// Owned bytes for one physical leaf column chunk: either a full contiguous
/// column chunk or a sparse dictionary prefix plus selected data pages.
#[derive(Debug, Clone)]
pub(crate) enum ChunkBytes {
    Contiguous(bytes::Bytes),
    Sparse {
        dict_prefix: Option<(bytes::Bytes, u64)>,
        pages: VecDeque<SparsePage>,
    },
}

impl ChunkBytes {
    pub(crate) fn byte_len(&self) -> u64 {
        match self {
            Self::Contiguous(b) => b.len() as u64,
            Self::Sparse {
                dict_prefix, pages, ..
            } => {
                let d = dict_prefix.as_ref().map_or(0u64, |(b, _)| b.len() as u64);
                let p: u64 = pages.iter().map(|sp| sp.bytes.len() as u64).sum();
                d.saturating_add(p)
            }
        }
    }
}

/// The bytes of one physical leaf column chunk and what the footer says about it.
#[derive(Debug, Clone)]
pub(crate) struct ChunkInput {
    pub(crate) bytes: ChunkBytes,
    pub(crate) meta: ChunkDecodeInfo,
    /// The footer's `total_uncompressed_size` of the chunk, for estimates.
    pub(crate) uncompressed_size: u64,
}
