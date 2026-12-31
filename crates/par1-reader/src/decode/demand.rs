//! Residency witness ([`Resident`]) and demand-driven stepping protocol
//! ([`ResidencySource`], [`LeafDemand`], [`DecodeStep`]).

use std::ops::Range;

use par1_ir::IrBatch;

use super::binding::ColumnUsage;
use super::state::DecodeState;

/// Compile-time witness that every remaining required byte range of a
/// [`RowGroupDecoder`](super::RowGroupDecoder) has been flushed into its state,
/// ensuring resident stepping cannot request additional leaves.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Resident(());

impl Resident {
    /// Witnesses residency after all required extents covering the remaining
    /// row group have been flushed into [`DecodeState`].
    #[inline]
    pub(crate) const fn from_flushed_store() -> Self {
        Self(())
    }

    /// Witnesses residency for a row group whose active columns reference zero
    /// physical Parquet leaf chunks.
    #[inline]
    pub(crate) const fn no_leaves() -> Self {
        Self(())
    }

    /// Witnesses residency for unit tests built over already-open leaf decoders.
    #[cfg(test)]
    #[inline]
    pub(crate) const fn for_test() -> Self {
        Self(())
    }
}

/// Missing leaf range emitted internally by on-demand stepping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LeafDemand {
    pub(crate) usage: ColumnUsage,
    pub(crate) rows: Range<usize>,
}

/// Outcome of one demand-driven step of [`RowGroupDecoder`](super::RowGroupDecoder).
#[derive(Debug)]
pub(crate) enum DecodeStep {
    Batch(IrBatch),
    NeedLeaves(LeafDemand),
    Done,
}

/// Residency adapter parameterizing demand-driven decoding between
/// proven-resident decoding (`Missing = Infallible`) and on-demand fetching
/// (`Missing = LeafDemand`).
pub(crate) trait ResidencySource {
    type Missing;

    /// Flushes all leaf bytes matching `usage` covering `rows` into `state`,
    /// returning `Err(Self::Missing)` without flushing partial leaves when any
    /// matching slot is not yet resident.
    fn ensure(
        &mut self,
        state: &mut DecodeState,
        usage: ColumnUsage,
        rows: Range<usize>,
    ) -> std::result::Result<(), Self::Missing>;

    /// Whether leaves are fetched lazily per window (`FilterFirst`): on-demand
    /// stepping skips speculative multi-window joining and cross-window output
    /// coalescing, and trims/splits filtered payload windows across page gaps.
    fn is_on_demand(&self) -> bool;

    /// Whether skipping `gap` omits at least one complete output-only page.
    fn gap_skips_payload_page(&self, gap: Range<usize>) -> bool;
}
