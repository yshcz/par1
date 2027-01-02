//! Plans what to read for each occurrence of a row group.
//!
//! Repeated visits to the same group can select different rows or bypass
//! filters independently. Only stored columns need byte ranges. Both
//! stored and virtual output columns count toward the batch byte budget.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::FooterView;

use super::metrics::SkipReason;
use super::ranges::{chunk_range, dict_prefix_range, pad_range};
use crate::decode::{
    BoundColumn, ColumnUsage, FilterRuntime, PROJECTION_NONE_FILTER_WINDOW, VirtualColumnPlan,
};
use crate::file::footer::RowGroupChunkCache;
use crate::file::validate::{ValidatedOffsetIndex, validate_offset_index};
use crate::file::{PageIndexProvider, ParquetFile};
use crate::filter::compile::CompiledFilter;
use crate::filter::optimize::{ResidualExpr, collect_page_index_leaves};
use crate::selection::RowSelection;
use crate::value::ChunkDecodeInfo;

/// One row group occurrence scheduled in a read plan, not handed out or
/// reported yet. Each occurrence gets a stable [`plan_idx`](Self::plan_idx) so
/// duplicate or reordered plans (such as `[1, 1, 2, 1, 0]`) identify ownership
/// unambiguously.
#[derive(Debug, Clone)]
pub(super) struct PlannedRowGroup {
    /// Stable occurrence index in the original plan.
    pub(super) plan_idx: usize,
    /// File row group index.
    pub(super) row_group: usize,
    /// RG-local row selection for this occurrence (`All(rg_rows)` when unfiltered).
    pub(super) selection: RowSelection,
    /// Whether the read's row filters apply to this occurrence.
    pub(super) apply_filters: bool,
    /// Why it produces nothing, if that is known already.
    pub(super) skip: Option<SkipReason>,
}

/// Resolved fetch schedule for an active row group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum FetchStrategy {
    /// Pre-issue every required byte range covering `0..rg_rows` in 1 RTT.
    RowGroup,
    /// Demand-drive filter and output leaf fetches per window with optional
    /// next-window and payload-tail lookahead prefetching.
    FilterFirst,
}

/// Validated per-leaf fetch plan (usage, chunk metadata, byte ranges, and
/// optional `OffsetIndex`) for one row group.
#[derive(Debug, Clone)]
pub(super) struct LeafFetchPlan {
    pub(super) leaf: usize,
    pub(super) usage: ColumnUsage,
    pub(super) meta: ChunkDecodeInfo,
    pub(super) uncompressed_size: u64,
    pub(super) chunk_range: Range<u64>,
    pub(super) padded_range: Range<u64>,
    pub(super) validated_oi: Option<ValidatedOffsetIndex>,
    pub(super) dict_prefix_range: Option<Range<u64>>,
    /// Narrowed per-leaf row selection for filter-only leaves that are dead on
    /// one or more surviving intervals of this row group (`None` uses the row
    /// group's surviving selection).
    pub(super) filter_selection: Option<RowSelection>,
}

/// Validates chunk ranges and optional `OffsetIndex` for every unique leaf
/// needed by `active_cols` in `row_group`, reusing any entries in
/// `prevalidated_offset_indexes` (sorted strictly ascending by leaf index) that
/// were already checked during page-index pruning.
#[expect(
    clippy::too_many_arguments,
    reason = "internal per-RG leaf fetch planner reusing chunk cache and active column masks"
)]
pub(super) fn prepare_leaf_plans(
    file: &ParquetFile,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    active_cols: &[BoundColumn],
    output_columns: usize,
    active_mask: Option<&[bool]>,
    active_filter_mask: Option<&[bool]>,
    pad_chunks: bool,
    page_index: Option<&dyn PageIndexProvider>,
    mut prevalidated_offset_indexes: Vec<(usize, ValidatedOffsetIndex)>,
    leaf_filter_selections: &[(usize, RowSelection)],
) -> Result<Vec<LeafFetchPlan>> {
    debug_assert!(
        prevalidated_offset_indexes
            .windows(2)
            .all(|w| w[0].0 < w[1].0),
        "prevalidated_offset_indexes must be sorted and unique by leaf index"
    );
    let parquet = file.footer_view();
    let Some(rg) = parquet.get_row_group(row_group) else {
        return Err(ParquetError::general_fmt(format_args!(
            "The file has no row group {row_group}"
        )));
    };
    let rg_num_rows = rg.num_rows();
    let file_size = file.file_size();

    // Combine per-leaf usage flags across all active columns referencing each leaf.
    let mut leaf_usages: HashMap<usize, ColumnUsage> = HashMap::new();
    for (c, col) in active_cols.iter().enumerate() {
        if active_mask.is_some_and(|m| !m[c]) {
            continue;
        }
        let col_usage = match active_filter_mask {
            Some(fm) => {
                let mut u = if c < output_columns {
                    ColumnUsage::OUTPUT
                } else {
                    ColumnUsage::FILTER
                };
                if fm[c] {
                    u = u.union(ColumnUsage::FILTER);
                }
                u
            }
            None => ColumnUsage::OUTPUT,
        };
        for l in &col.leaves {
            leaf_usages
                .entry(l.leaf)
                .and_modify(|u| *u = u.union(col_usage))
                .or_insert(col_usage);
        }
    }

    let mut seen = HashSet::new();
    let mut total: u64 = 0;
    let mut prepared = Vec::with_capacity(leaf_usages.len());

    for column in active_cols
        .iter()
        .enumerate()
        .filter(|(c, _)| active_mask.is_none_or(|m| m[*c]))
        .flat_map(|(_, c)| &c.leaves)
    {
        if !seen.insert(column.leaf) {
            continue;
        }
        let chunk = rg_chunks.get_or_decode(parquet, row_group, column.leaf)?;
        let name = || column.descriptor.path().parts().join(".");
        let repeated = column.descriptor.max_rep_level() > 0;
        if chunk.num_values() != rg_num_rows && !(repeated && chunk.num_values() > rg_num_rows) {
            return Err(ParquetError::general_fmt(format_args!(
                "The column chunk of {} in row group {row_group} has {} values, its row group \
                 {rg_num_rows} rows",
                name(),
                chunk.num_values(),
            )));
        }
        let range = chunk_range(chunk.as_borrowed(), file_size).map_err(|e| {
            if let par1_format::errors::ParquetErrorKind::General(m) = e.kind() {
                ParquetError::general_fmt(format_args!(
                    "The column chunk of {} in row group {row_group}: {m}",
                    name()
                ))
            } else {
                e
            }
        })?;
        total = total
            .checked_add(range.end - range.start)
            .filter(|&total| total <= file_size)
            .ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "The projected column chunks of row group {row_group} claim more bytes \
                     than the {file_size}-byte file holds"
                ))
            })?;
        let uncompressed_size = u64::try_from(chunk.total_uncompressed_size()).unwrap_or(0);
        let meta = ChunkDecodeInfo::from_metadata(chunk, range.start)?.with_rows(rg_num_rows)?;
        let padded_range = if pad_chunks {
            pad_range(range.clone(), file_size)
        } else {
            range.clone()
        };

        let validated_oi = match prevalidated_offset_indexes
            .binary_search_by_key(&column.leaf, |(leaf, _)| *leaf)
        {
            Ok(idx) => Some(std::mem::replace(
                &mut prevalidated_offset_indexes[idx].1,
                ValidatedOffsetIndex {
                    pages: Vec::new(),
                    rg_num_rows: 0,
                },
            )),
            Err(_) => page_index
                .and_then(|pi| pi.offset_index(row_group, column.leaf))
                .and_then(|oi| validate_offset_index(&oi, padded_range.clone(), rg_num_rows)),
        };
        let dict_prefix_range = validated_oi
            .as_ref()
            .and_then(|oi| dict_prefix_range(range.start, oi));

        let usage = leaf_usages
            .get(&column.leaf)
            .copied()
            .unwrap_or(ColumnUsage::OUTPUT);
        let filter_selection = if usage.is_filter_only() && !leaf_filter_selections.is_empty() {
            leaf_filter_selections
                .binary_search_by_key(&column.leaf, |(leaf, _)| *leaf)
                .ok()
                .map(|idx| leaf_filter_selections[idx].1.clone())
        } else {
            None
        };
        prepared.push(LeafFetchPlan {
            leaf: column.leaf,
            usage,
            meta,
            uncompressed_size,
            chunk_range: range,
            padded_range,
            validated_oi,
            dict_prefix_range,
            filter_selection,
        });
    }

    Ok(prepared)
}

/// Estimates uncompressed bytes per row across unique Parquet leaves of
/// `columns` selected by `include`, returning `0` when `row_group` is empty or
/// has no selected column chunks.
fn estimate_footer_row_bytes(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    columns: &[BoundColumn],
    include: impl Fn(usize, &BoundColumn) -> bool,
) -> Result<u64> {
    let rg = footer.row_group(row_group);
    let rg_rows = u64::try_from(rg.num_rows()).unwrap_or(0);
    if rg_rows == 0 {
        return Ok(0);
    }
    let num_cols = rg.num_columns();
    let mut est_row_bytes: u64 = 0;
    let mut seen = HashSet::new();
    for (idx, col) in columns.iter().enumerate() {
        if !include(idx, col) {
            continue;
        }
        for l in &col.leaves {
            if !seen.insert(l.leaf) || l.leaf >= num_cols {
                continue;
            }
            let chunk = rg_chunks.get_or_decode(footer, row_group, l.leaf)?;
            let bytes = chunk
                .unencoded_byte_array_data_bytes()
                .and_then(|b| u64::try_from(b).ok())
                .filter(|&b| b > 0)
                .unwrap_or_else(|| u64::try_from(chunk.total_uncompressed_size()).unwrap_or(0));
            let per_row = bytes.div_ceil(rg_rows).max(1);
            est_row_bytes = est_row_bytes.saturating_add(per_row);
        }
    }
    Ok(est_row_bytes)
}

/// Computes the row cap for `byte_budget` given an estimated `est_row_bytes`
/// per row, clamped to `1..=upper.max(1)` (returning `upper.max(1)` when
/// `est_row_bytes == 0`).
#[inline]
pub(super) fn rows_for_byte_budget(byte_budget: usize, est_row_bytes: u64, upper: usize) -> usize {
    let upper = upper.max(1);
    if est_row_bytes == 0 {
        return upper;
    }
    let by_bytes = usize::try_from((byte_budget as u64) / est_row_bytes).unwrap_or(usize::MAX);
    by_bytes.clamp(1, upper)
}

/// Computes `RowWindow` row span from `window_bytes` and `batch_size`, using
/// footer byte estimates across `active_cols` (clamped to `[1, batch_size]`).
#[expect(
    clippy::too_many_arguments,
    reason = "internal window-sizing helper reusing per-RG chunk cache"
)]
pub(super) fn compute_window_rows(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    active_cols: &[BoundColumn],
    active_mask: Option<&[bool]>,
    active_filter_mask: Option<&[bool]>,
    output_columns: usize,
    virtual_columns: Option<&VirtualColumnPlan>,
    filter_only_estimate: bool,
    window_bytes: usize,
    batch_size: usize,
) -> Result<usize> {
    if footer.row_group(row_group).num_rows() <= 0 {
        return Ok(batch_size.max(1));
    }
    let virtual_bytes = if filter_only_estimate {
        0
    } else {
        virtual_columns.map_or(0, |v| v.row_bytes() as u64)
    };
    let est_row_bytes =
        estimate_footer_row_bytes(footer, row_group, rg_chunks, active_cols, |idx, col| {
            if active_mask.is_some_and(|m| !m[idx]) {
                return false;
            }
            if !filter_only_estimate {
                return true;
            }
            match active_filter_mask {
                Some(fm) => fm[idx],
                None => !col.usage.is_output_only(),
            }
        })?
        .saturating_add(virtual_bytes);
    let upper = if output_columns == 0 && virtual_columns.is_none() {
        PROJECTION_NONE_FILTER_WINDOW
    } else {
        batch_size
    };
    Ok(rows_for_byte_budget(window_bytes, est_row_bytes, upper))
}

/// Computes effective output batch row cap from `batch_size` and `batch_bytes`
/// using footer byte estimates across `output_cols` and any configured virtual
/// columns.
pub(super) fn compute_footer_batch_rows(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    output_cols: &[BoundColumn],
    virtual_columns: Option<&VirtualColumnPlan>,
    batch_size: usize,
    batch_bytes: usize,
) -> Result<usize> {
    if output_cols.is_empty() && virtual_columns.is_none() {
        return Ok(usize::MAX);
    }
    let virtual_bytes = virtual_columns.map_or(0, |v| v.row_bytes() as u64);
    let est_row_bytes =
        estimate_footer_row_bytes(footer, row_group, rg_chunks, output_cols, |_, _| true)?
            .saturating_add(virtual_bytes);
    Ok(rows_for_byte_budget(batch_bytes, est_row_bytes, batch_size))
}

/// Collects Parquet leaf indices targeted by active single-column filters and
/// compound `FilterExpr` implied constraints (for lazy `ColumnIndex` loading).
pub(super) fn active_column_index_leaves(filters: &FilterRuntime) -> Vec<usize> {
    let plan = &filters.plan;
    let mut leaves = Vec::new();
    for prog in plan.scan_plan.filters() {
        if plan.skip_filter.get(prog.id()).copied().unwrap_or(false) {
            continue;
        }
        match prog {
            CompiledFilter::Predicate { pred, .. } => leaves.push(pred.target.leaf),
            CompiledFilter::Dynamic { target, .. } => leaves.push(target.leaf),
            CompiledFilter::Expr {
                id,
                expr: compiled_expr,
                ..
            } => {
                let active_root = plan
                    .residual_expr(*id)
                    .map_or_else(|| compiled_expr.root(), ResidualExpr::simplified);
                collect_page_index_leaves(active_root, &mut leaves);
            }
            CompiledFilter::Column { .. }
            | CompiledFilter::Batch { .. }
            | CompiledFilter::VirtualPredicate { .. }
            | CompiledFilter::VirtualDynamic { .. }
            | CompiledFilter::VirtualColumn { .. } => {}
        }
    }
    par1_ir::sort::sort_usize(&mut leaves);
    leaves.dedup();
    leaves
}

/// Collects unique Parquet leaf indices needed by `columns` (`0..output_columns`
/// for static RGs, or output plus active filter columns for filtered RGs).
pub(super) fn active_rg_leaves(
    columns: &[BoundColumn],
    output_columns: usize,
    filters: Option<&FilterRuntime>,
) -> Vec<usize> {
    let mut leaves: Vec<usize> = match filters {
        Some(rt) => {
            let active_mask = rt.plan.active_column_mask(columns.len(), output_columns);
            columns
                .iter()
                .enumerate()
                .filter(|(c, _)| active_mask.as_ref().is_none_or(|m| m[*c]))
                .flat_map(|(_, col)| col.leaves.iter().map(|l| l.leaf))
                .collect()
        }
        None => columns[..output_columns]
            .iter()
            .flat_map(|c| c.leaves.iter().map(|l| l.leaf))
            .collect(),
    };
    par1_ir::sort::sort_usize(&mut leaves);
    leaves.dedup();
    leaves
}

/// Selects validated `OffsetIndex`es of output-only payload leaves (falling
/// back to any output leaf when all outputs are also filter columns) for
/// tracking adaptive payload page survival ratios.
pub(super) fn payload_page_indexes_of<'a>(
    leaves: impl Iterator<Item = &'a LeafFetchPlan> + Clone,
) -> Vec<(usize, ValidatedOffsetIndex)> {
    let output_only: Vec<_> = leaves
        .clone()
        .filter(|l| l.usage.is_output_only())
        .filter_map(|l| l.validated_oi.clone().map(|oi| (l.leaf, oi)))
        .collect();
    if !output_only.is_empty() {
        return output_only;
    }
    leaves
        .filter(|l| l.usage.has_output())
        .filter_map(|l| l.validated_oi.clone().map(|oi| (l.leaf, oi)))
        .collect()
}
