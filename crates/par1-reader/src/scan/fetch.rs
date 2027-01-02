//! Row-group fetch planning, [`RowGroupDecoder`] initialization, active
//! batch stepping, and row-group finalization for [`ParquetScan`].

use std::sync::Arc;

use par1_format::errors::Result;
use par1_ir::IrBatch;

use super::input::{RowGroupInput, step_on_demand};
use super::metrics::SkipReason;
use super::plan::{
    FetchStrategy, compute_footer_batch_rows, compute_window_rows, payload_page_indexes_of,
    prepare_leaf_plans, rows_for_byte_budget,
};
use super::prefetch::{prefetch_next_filter_window, prefetch_payload_tail};
use super::row_group::{FetchPhase, RowGroupExecution, ScanPhase};
use super::state::committed_bytes;
use super::strategy::resolve_fetch_strategy;
use super::{ParquetScan, ScanPoll};
use crate::decode::{
    ColumnUsage, DecodeStep, FilterRuntime, Resident, RowGroupDecoder, RowGroupDecoderConfig,
};
use crate::file::PageIndexProvider;
use crate::file::page_index::MergedPageIndex;
use crate::file::validate::ValidatedOffsetIndex;
use crate::io::IoIntent;
use crate::selection::RowSelection;

/// Upper bound (16 MiB) on retained dictionary filter state per column.
/// Charge the evaluation array, any separate decompressed body it keeps for
/// ordinary decoding, and every logical cache entry and packed mask. Input
/// slices, ordinary decoder state, and spare hash table capacity are excluded.
const MAX_DICT_FILTER_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Outcome of [`ParquetScan::start_row_group_fetch`].
pub(super) enum FetchStartOutcome {
    EnteredRowGroup,
    NeedIo,
    /// Static `OFFSET`/`LIMIT` excluded every remaining row in this row group.
    Skipped(SkipReason),
}

impl ParquetScan {
    /// Assembles a [`RowGroupDecoderConfig`] for [`RowGroupDecoder::new`].
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper assembling resolved row-group initialization inputs"
    )]
    fn build_row_group_init(
        &self,
        row_group: usize,
        selection: RowSelection,
        filters: Option<FilterRuntime>,
        effective_batch_rows: usize,
        window_rows: usize,
        leaf_page_indexes: Vec<ValidatedOffsetIndex>,
        payload_page_indexes: Vec<(usize, ValidatedOffsetIndex)>,
        interval_boundaries: Vec<usize>,
    ) -> RowGroupDecoderConfig {
        let batch_size = if self.output_plan.is_zero_column() {
            usize::MAX
        } else {
            effective_batch_rows
        };
        let dict_filter_budget = usize::try_from(self.exec.prefetch_bytes / 4)
            .unwrap_or(MAX_DICT_FILTER_BUDGET_BYTES)
            .min(MAX_DICT_FILTER_BUDGET_BYTES);
        RowGroupDecoderConfig {
            row_group,
            selection,
            output_plan: self.output_plan.clone(),
            columns: Arc::clone(&self.columns),
            batch_size,
            batch_bytes: self.exec.batch_bytes,
            window_rows,
            options: self.chunk_options.clone(),
            filters,
            leaf_page_indexes,
            payload_page_indexes,
            interval_boundaries,
            dictionary_pruning: self.exec.pruning.dictionary_pages,
            dict_filter_budget,
        }
    }

    /// Reserves static `OFFSET`/`LIMIT` when applicable, resolves
    /// [`FetchStrategy::RowGroup`] vs [`FetchStrategy::FilterFirst`], issues
    /// initial bulk requests if needed, and transitions `self.active` into
    /// [`ScanPhase::Reading`].
    pub(super) fn start_row_group_fetch(
        &mut self,
        (plan_idx, row_group): (usize, usize),
        selection: RowSelection,
        filters: Option<FilterRuntime>,
        prevalidated_offset_indexes: Vec<(usize, ValidatedOffsetIndex)>,
        partial_selection: Option<RowSelection>,
    ) -> Result<FetchStartOutcome> {
        let has_residual_filters = filters.is_some();
        let (selection, offset_taken, limit_taken) = if has_residual_filters {
            (selection, 0, 0)
        } else {
            // Static path: reserve global offset & limit in O(1) before
            // decoding output-only column chunks.
            match self.plan.reserve_static(selection) {
                Ok(reserved) => reserved,
                Err(reason) => return Ok(FetchStartOutcome::Skipped(reason)),
            }
        };

        let output_columns = self.output_plan.physical_columns();
        let active_cols = if has_residual_filters {
            &self.columns[..]
        } else {
            &self.columns[..output_columns]
        };
        let active_filter_mask = filters
            .as_ref()
            .map(|rt| rt.plan.active_filter_column_mask(self.columns.len()));
        let active_mask = active_filter_mask.as_deref().and_then(|fm| {
            crate::decode::RowGroupFilterPlan::active_column_mask_from_filter_mask(
                fm,
                output_columns,
            )
        });
        let no_leaves = if has_residual_filters {
            !active_cols
                .iter()
                .enumerate()
                .any(|(c, col)| active_mask.as_ref().is_none_or(|m| m[c]) && !col.leaves.is_empty())
        } else {
            output_columns == 0
        };
        let rg_rows = self.row_count(row_group)?;
        if no_leaves {
            self.rg_chunks.clear();
            let (eff_batch, win_rows) = if self.output_plan.is_zero_column() {
                (usize::MAX, usize::MAX)
            } else {
                let row_bytes = self
                    .output_plan
                    .virtual_columns()
                    .map_or(0, |v| v.row_bytes() as u64);
                let eff_batch =
                    rows_for_byte_budget(self.exec.batch_bytes, row_bytes, self.exec.batch_size);
                let win_rows = rows_for_byte_budget(self.exec.window_bytes, row_bytes, eff_batch);
                (eff_batch, win_rows)
            };
            let interval_boundaries = filters
                .as_ref()
                .map_or_else(Vec::new, |rt| rt.interval_boundaries(rg_rows));
            self.plan.pop_front();
            let decoder = RowGroupDecoder::new(self.build_row_group_init(
                row_group,
                selection,
                filters,
                eff_batch,
                win_rows,
                Vec::new(),
                Vec::new(),
                interval_boundaries,
            ));
            self.active = ScanPhase::Reading(Box::new(RowGroupExecution::from_resident(
                plan_idx,
                row_group,
                rg_rows,
                decoder,
                Resident::no_leaves(),
            )));
            return Ok(FetchStartOutcome::EnteredRowGroup);
        }

        let eff_batch = compute_footer_batch_rows(
            self.file.footer_view(),
            row_group,
            &mut self.rg_chunks,
            &self.columns[..output_columns],
            self.output_plan.virtual_columns(),
            self.exec.batch_size,
            self.exec.batch_bytes,
        )?;
        let leaf_filter_selections = filters.as_ref().map_or_else(Vec::new, |rt| {
            rt.leaf_filter_selections(&self.columns, output_columns, &selection)
        });
        let interval_boundaries = filters
            .as_ref()
            .map_or_else(Vec::new, |rt| rt.interval_boundaries(rg_rows));
        let leaves = {
            let merged = MergedPageIndex::new(
                self.file.page_index().map(Arc::as_ref),
                self.lazy_page_index
                    .has_any_index()
                    .then_some(&self.lazy_page_index as &dyn PageIndexProvider),
            );
            prepare_leaf_plans(
                &self.file,
                row_group,
                &mut self.rg_chunks,
                active_cols,
                output_columns,
                active_mask.as_deref(),
                active_filter_mask.as_deref(),
                self.pad_chunks,
                (!merged.is_empty()).then_some(&merged as &dyn PageIndexProvider),
                prevalidated_offset_indexes,
                &leaf_filter_selections,
            )?
        };
        let strategy = resolve_fetch_strategy(
            self.exec.fetch_policy,
            has_residual_filters,
            self.effective_io_hints(),
            &leaves,
            &selection,
            partial_selection.as_ref(),
            &self.adaptive,
        );
        let win_rows = compute_window_rows(
            self.file.footer_view(),
            row_group,
            &mut self.rg_chunks,
            active_cols,
            active_mask.as_deref(),
            active_filter_mask.as_deref(),
            output_columns,
            self.output_plan.virtual_columns(),
            strategy == FetchStrategy::FilterFirst,
            self.exec.window_bytes,
            eff_batch,
        )?;
        // All required column-chunk metadata has been copied into LeafFetchPlan
        // and RowGroupDecoderConfig; release decoded chunks immediately.
        self.rg_chunks.clear();
        let leaf_page_indexes: Vec<_> = leaves
            .iter()
            .filter_map(|l| l.validated_oi.clone())
            .collect();
        let payload_page_indexes = payload_page_indexes_of(leaves.iter());
        let mut input = RowGroupInput::for_strategy(strategy, leaves, &selection);
        let phase = match strategy {
            FetchStrategy::RowGroup if !has_residual_filters => FetchPhase::LoadingStatic {
                offset_taken,
                limit_taken,
                pending_selection: selection.clone(),
            },
            FetchStrategy::RowGroup => FetchPhase::LoadingFiltered,
            FetchStrategy::FilterFirst => FetchPhase::OnDemand,
        };
        let decoder = RowGroupDecoder::new(self.build_row_group_init(
            row_group,
            selection,
            filters,
            eff_batch,
            win_rows,
            leaf_page_indexes,
            payload_page_indexes,
            interval_boundaries,
        ));
        let missing = if matches!(
            phase,
            FetchPhase::LoadingStatic { .. } | FetchPhase::LoadingFiltered
        ) {
            let mut projected = self.tracker.total_committed_bytes();
            input.request_range(
                &mut self.tracker,
                plan_idx,
                row_group,
                ColumnUsage::ALL,
                0..rg_rows,
                IoIntent::Required,
                u64::MAX,
                &mut projected,
            )
        } else {
            false
        };
        self.active = ScanPhase::Reading(Box::new(RowGroupExecution {
            plan_idx,
            row_group,
            rg_rows,
            plan_popped: false,
            phase,
            decoder,
            input,
        }));
        Ok(if missing {
            FetchStartOutcome::NeedIo
        } else {
            FetchStartOutcome::EnteredRowGroup
        })
    }

    /// Advances an active [`RowGroupExecution`] to emit the next [`IrBatch`],
    /// request missing filter or payload leaves with lookahead prefetching, or
    /// finalize the row group once exhausted.
    pub(super) fn step_active_batch(
        &mut self,
        mut active: Box<RowGroupExecution>,
        pooled: bool,
    ) -> Result<Option<ScanPoll<IrBatch>>> {
        let prefetch_budget = self.exec.prefetch_bytes;
        let in_memory = self.effective_io_hints().in_memory();
        match &active.phase {
            FetchPhase::LoadingStatic { .. } | FetchPhase::LoadingFiltered => {
                if active.try_promote_resident().is_none() {
                    self.active = ScanPhase::Reading(active);
                    return Ok(Some(ScanPoll::NeedIo));
                }
                if !active.plan_popped {
                    active.plan_popped = true;
                    self.plan.pop_front();
                }
            }
            FetchPhase::OnDemand | FetchPhase::Resident { .. } => {}
        }

        let pool = pooled.then_some(&mut self.pool);
        match &mut active.phase {
            FetchPhase::Resident {
                resident,
                static_budget,
            } => {
                let resident = *resident;
                let budget = static_budget.as_mut().unwrap_or(&mut self.plan.budget);
                match active.decoder.step_resident(resident, budget, pool) {
                    Some(Ok(batch)) => {
                        if !active.plan_popped && batch.num_rows() > 0 {
                            active.plan_popped = true;
                            self.plan.pop_front();
                        }
                        self.active = ScanPhase::Reading(active);
                        Ok(Some(ScanPoll::Ready(batch)))
                    }
                    Some(Err(err)) => {
                        self.metrics.add(&active.decoder.metrics());
                        Err(err)
                    }
                    None => Ok(self
                        .finish_active_row_group(*active)
                        .map(|(row_group, reason)| ScanPoll::RowGroupSkipped {
                            row_group,
                            reason,
                        })),
                }
            }
            FetchPhase::OnDemand => {
                match step_on_demand(
                    &mut active.decoder,
                    &mut active.input,
                    &mut self.plan.budget,
                    pool,
                ) {
                    Ok(DecodeStep::Batch(batch)) => {
                        if !active.plan_popped && batch.num_rows() > 0 {
                            active.plan_popped = true;
                            self.plan.pop_front();
                        }
                        self.active = ScanPhase::Reading(active);
                        Ok(Some(ScanPoll::Ready(batch)))
                    }
                    Ok(DecodeStep::NeedLeaves(demand)) => {
                        let mut projected =
                            committed_bytes(&active, &self.tracker, self.plan.budget);
                        let missing = active.input.request_range(
                            &mut self.tracker,
                            active.plan_idx,
                            active.row_group,
                            demand.usage,
                            demand.rows,
                            IoIntent::Required,
                            prefetch_budget,
                            &mut projected,
                        );
                        if demand.usage == ColumnUsage::FILTER {
                            prefetch_next_filter_window(
                                &mut active.input,
                                &active.decoder,
                                &mut self.tracker,
                                active.plan_idx,
                                active.row_group,
                                self.plan.budget,
                                prefetch_budget,
                                &mut projected,
                                in_memory,
                            );
                        } else if demand.usage == ColumnUsage::OUTPUT && missing {
                            prefetch_payload_tail(
                                &mut active.input,
                                &active.decoder,
                                &mut self.tracker,
                                active.plan_idx,
                                active.row_group,
                                self.plan.budget,
                                prefetch_budget,
                                &mut projected,
                                in_memory,
                            );
                        }
                        self.active = ScanPhase::Reading(active);
                        Ok(Some(ScanPoll::NeedIo))
                    }
                    Ok(DecodeStep::Done) => {
                        Ok(self
                            .finish_active_row_group(*active)
                            .map(|(row_group, reason)| ScanPoll::RowGroupSkipped {
                                row_group,
                                reason,
                            }))
                    }
                    Err(err) => {
                        self.metrics.add(&active.decoder.metrics());
                        Err(err)
                    }
                }
            }
            FetchPhase::LoadingStatic { .. } | FetchPhase::LoadingFiltered => {
                unreachable!("loading phases either promote to Resident or return NeedIo above")
            }
        }
    }

    /// Merges a finished [`RowGroupDecoder`]'s survival ratio and per-filter
    /// measurements into `self.adaptive`.
    fn record_rg_feedback(&mut self, decoder: &RowGroupDecoder) {
        if !decoder.has_residual_filters() {
            return;
        }
        if let Some(ratio) = decoder
            .payload_bytes_survival_ratio()
            .or_else(|| decoder.pages_survival_ratio())
        {
            self.adaptive.record_survival_ratio(ratio);
        }
        if let Some(hit) = decoder.complete_predicate_hit_with(self.plan.budget) {
            self.adaptive.record_row_group_hit(hit);
        }
        self.adaptive
            .record_filter_metrics(decoder.filter_metrics(), decoder.filter_input_rows());
    }

    /// Records adaptive feedback and cumulative metrics for an exhausted
    /// row-group decoder, yielding its terminal skip reason when a filtered
    /// row group produced zero rows across its lifetime.
    fn finalize_exhausted_decoder(
        &mut self,
        decoder: &RowGroupDecoder,
    ) -> Option<(usize, SkipReason)> {
        let has_residual_filters = decoder.has_residual_filters();
        self.record_rg_feedback(decoder);
        self.metrics.add(&decoder.metrics());
        if has_residual_filters && decoder.rows_emitted() == 0 {
            let reason = if decoder.surviving_rows() > 0 {
                SkipReason::OffsetSkipped
            } else {
                SkipReason::FilteredOut
            };
            return Some((decoder.row_group_index(), reason));
        }
        None
    }

    /// Finalizes a finished [`RowGroupExecution`], flushing omitted sparse page
    /// metrics, abandoning leftover prefetches, popping an unemitted plan
    /// entry, and returning any filtered zero-row skip notification.
    fn finish_active_row_group(
        &mut self,
        mut active: RowGroupExecution,
    ) -> Option<(usize, SkipReason)> {
        if !active.is_resident() {
            active
                .decoder
                .record_sparse_skipped_pages(active.input.total_omitted_pages());
            self.abandon_plan_requests(active.plan_idx);
        }
        if !active.plan_popped {
            self.plan.pop_front();
            active.plan_popped = true;
        }
        self.release_finished_row_group_caches(active.row_group);
        self.finalize_exhausted_decoder(&active.decoder)
    }
}
