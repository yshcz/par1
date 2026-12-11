//! Dictionary filter evaluation modes and outcomes.

use par1_ir::{Bitmap, IrColumn};

/// How a dictionary-filter evaluation interacts with value decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DictEvalMode {
    /// Only bypass whole 0-match dictionary-encoded pages without decompressing
    /// them; if any entry (or NULL) can match, fall back to row-level decoding.
    SkipOnly,
    /// Evaluate the predicate directly on dictionary keys without materializing
    /// column values (for exclusive filter-only columns).
    FilterOnly,
    /// Skip whole 0-match dictionary pages without decompressing them; on a
    /// matching dictionary page, evaluate the predicate on cloned level/index
    /// cursors and return [`DictFilterOutcome::Peeked`] without advancing the
    /// column cursor so only final surviving rows are gathered later.
    PeekMask,
    /// Skip whole 0-match dictionary pages without decompressing them; on a
    /// matching dictionary page, evaluate the predicate and gather only the
    /// surviving values in a single pass, returning [`DictFilterOutcome::Selected`].
    /// Downgrades to [`Self::PeekMask`] if the column decoder does not support
    /// fused dictionary selection.
    Select,
}

/// Outcome of attempting dictionary-level filter evaluation on the next rows.
pub(crate) enum DictFilterOutcome {
    /// Evaluated the predicate on the next `mask.len()` rows (advancing the
    /// reader cursor by `mask.len()`), without materializing a column array.
    Evaluated(Bitmap),
    /// Evaluated the predicate on the next `mask.len()` rows without advancing
    /// the reader cursor or materializing values; the caller leaves the column
    /// undecoded so only surviving rows are selectively gathered later.
    Peeked(Bitmap),
    /// Evaluated the predicate on the next `mask.len()` rows and gathered only
    /// the surviving values into `array` in a single pass (advancing the
    /// reader cursor by `mask.len()`).
    Selected { array: IrColumn, mask: Bitmap },
    /// Dictionary evaluation did not apply; zero rows were consumed and the
    /// caller should fall back to standard row-level evaluation.
    Fallback,
}
