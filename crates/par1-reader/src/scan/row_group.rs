//! Active per-row-group execution stages (`Bloom` -> `PageIndex` ->
//! [`RowGroupExecution`]) owned by [`ParquetScan`](super::ParquetScan).

use par1_format::errors::ParquetError;

use super::input::RowGroupInput;
use crate::decode::{FilterRuntime, Resident, RowBudget, RowGroupDecoder};
use crate::file::PageIndexKind;
use crate::metadata::{BloomFilterLoader, PageIndexLoader};
use crate::selection::RowSelection;

/// Active bloom filter loading stage for the front row group.
#[derive(Debug)]
pub(super) struct BloomStage {
    pub(super) plan_idx: usize,
    pub(super) row_group: usize,
    pub(super) base_selection: RowSelection,
    pub(super) filters: FilterRuntime,
    pub(super) loader: BloomFilterLoader,
}

/// Active lazy [`PageIndexLoader`] stage for the front row group.
#[derive(Debug)]
pub(super) struct PageIndexStage {
    pub(super) plan_idx: usize,
    pub(super) row_group: usize,
    pub(super) base_selection: RowSelection,
    pub(super) filters: Option<FilterRuntime>,
    pub(super) loader: PageIndexLoader,
    pub(super) targets: Vec<(usize, usize, PageIndexKind)>,
    pub(super) run_ci_pruning: bool,
}

/// Mutually exclusive fetch and decode phase for a [`RowGroupExecution`].
#[derive(Debug)]
pub(super) enum FetchPhase {
    /// Awaiting initial bulk fetch for an unfiltered (or statically matched)
    /// row group whose `offset` and `limit` were reserved upfront.
    LoadingStatic {
        offset_taken: usize,
        limit_taken: usize,
        /// Unstarted static selection kept so `tighten_limit` trims the
        /// remaining selection before decoding begins.
        pending_selection: RowSelection,
    },
    /// Awaiting initial bulk fetch for a row group with residual filters.
    LoadingFiltered,
    /// Demand-driven per-window fetching (`FetchStrategy::FilterFirst`) for a
    /// filtered row group governed by `ParquetScan`'s global `RowBudget`.
    OnDemand,
    /// Every remaining required byte range has been flushed into `decoder`.
    Resident {
        resident: Resident,
        /// Isolated budget owned by a static row group; `None` for filtered
        /// row groups, which are governed by `ParquetScan`'s global budget.
        static_budget: Option<RowBudget>,
    },
}

/// Active data-fetch and decode state unified across
/// [`FetchStrategy::RowGroup`](super::plan::FetchStrategy::RowGroup) and
/// [`FetchStrategy::FilterFirst`](super::plan::FetchStrategy::FilterFirst).
#[derive(Debug)]
pub(super) struct RowGroupExecution {
    pub(super) plan_idx: usize,
    pub(super) row_group: usize,
    pub(super) rg_rows: usize,
    /// Whether the matching entry at the front of `ScanPlan` has already been
    /// popped.
    pub(super) plan_popped: bool,
    pub(super) phase: FetchPhase,
    pub(super) decoder: RowGroupDecoder,
    pub(super) input: RowGroupInput,
}

impl RowGroupExecution {
    pub(super) fn from_resident(
        plan_idx: usize,
        row_group: usize,
        rg_rows: usize,
        decoder: RowGroupDecoder,
        resident: Resident,
    ) -> Self {
        let static_budget = (!decoder.has_residual_filters()).then(RowBudget::default);
        Self {
            plan_idx,
            row_group,
            rg_rows,
            plan_popped: true,
            phase: FetchPhase::Resident {
                resident,
                static_budget,
            },
            decoder,
            input: RowGroupInput::empty(),
        }
    }

    #[inline]
    pub(super) fn is_resident(&self) -> bool {
        matches!(self.phase, FetchPhase::Resident { .. })
    }

    #[inline]
    pub(super) fn has_live_decoder(&self) -> bool {
        matches!(
            self.phase,
            FetchPhase::Resident { .. } | FetchPhase::OnDemand
        )
    }

    /// Returns the active [`RowBudget`] governing this row group: its isolated
    /// static budget when resident and static (unbounded before stepping begins
    /// because static offset/limit are already applied to the selection), or
    /// `file_budget` when residual filters are active.
    #[inline]
    pub(super) fn effective_budget(&self, file_budget: RowBudget) -> RowBudget {
        match &self.phase {
            FetchPhase::LoadingStatic { .. } => RowBudget::default(),
            FetchPhase::LoadingFiltered | FetchPhase::OnDemand => file_budget,
            FetchPhase::Resident { static_budget, .. } => static_budget.unwrap_or(file_budget),
        }
    }

    /// Flushes all remaining required leaf bytes covering `0..rg_rows`,
    /// transitioning `self.phase` from a bulk loading phase to
    /// [`FetchPhase::Resident`] and recording omitted sparse pages once.
    ///
    /// Returns the existing witness untouched when already resident.
    pub(super) fn try_promote_resident(&mut self) -> Option<Resident> {
        if let FetchPhase::Resident { resident, .. } = &self.phase {
            return Some(*resident);
        }
        let resident = self
            .input
            .flush_all_resident(self.rg_rows, &mut self.decoder)?;
        self.decoder
            .record_sparse_skipped_pages(self.input.total_omitted_pages());
        let static_budget = match &self.phase {
            FetchPhase::LoadingStatic { .. } => Some(RowBudget::default()),
            FetchPhase::LoadingFiltered => None,
            FetchPhase::OnDemand => {
                unreachable!("on-demand row groups do not promote to resident")
            }
            FetchPhase::Resident { .. } => unreachable!(),
        };
        debug_assert_eq!(static_budget.is_none(), self.decoder.has_residual_filters());
        self.phase = FetchPhase::Resident {
            resident,
            static_budget,
        };
        Some(resident)
    }
}

/// Single active row-group lifecycle owned by [`ParquetScan`](super::ParquetScan).
#[derive(Debug)]
pub(super) enum ScanPhase {
    Idle,
    Bloom(BloomStage),
    PageIndex(PageIndexStage),
    Reading(Box<RowGroupExecution>),
    Failed(Option<ParquetError>),
}

impl ScanPhase {
    pub(super) fn plan_idx(&self) -> Option<usize> {
        match self {
            Self::Bloom(s) => Some(s.plan_idx),
            Self::PageIndex(s) => Some(s.plan_idx),
            Self::Reading(s) if !s.is_resident() => Some(s.plan_idx),
            Self::Idle | Self::Reading(_) | Self::Failed(_) => None,
        }
    }

    pub(super) fn active_decoder(&self) -> Option<&RowGroupDecoder> {
        match self {
            Self::Reading(s) if s.has_live_decoder() => Some(&s.decoder),
            Self::Idle
            | Self::Bloom(_)
            | Self::PageIndex(_)
            | Self::Reading(_)
            | Self::Failed(_) => None,
        }
    }

    /// Whether this stage still sits unemitted at the front of the read plan
    /// with `plan_idx` and may be cancelled by a plan change.
    pub(super) fn is_unemitted_plan_entry(&self, plan_idx: usize) -> bool {
        match self {
            Self::Bloom(s) => s.plan_idx == plan_idx,
            Self::PageIndex(s) => s.plan_idx == plan_idx,
            Self::Reading(s) => {
                s.plan_idx == plan_idx && !s.plan_popped && s.decoder.total_emitted_ever() == 0
            }
            Self::Idle | Self::Failed(_) => false,
        }
    }
}
