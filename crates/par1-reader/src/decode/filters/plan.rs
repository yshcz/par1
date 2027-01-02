//! Per-row-group filter chain, cold-start cost keys, expression
//! specialization overrides, and interval plans.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{ColumnChunk, FooterView};
use par1_format::types::{Encoding, PageType, PhysicalType};

use super::super::binding::{BoundColumn, FilterBinding};
use crate::adaptive::{ColdStartKey, FilterFeedback};
use crate::file::footer::RowGroupChunkCache;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::optimize::ResidualExpr;
use crate::filter::plan::{PredicateTerm, ResidualPlan, WindowExprPlan, build_residual_plan};
use crate::filter::predicate::{
    BytesPredicate, Comparison, FloatPredicate, OrdPredicate, PhysicalPredicateKind, TypedPredicate,
};
use crate::pruning::page_index::{IntervalAction, IntervalSpan};

/// Returns whether a column chunk's data pages are dictionary-encoded.
fn is_chunk_dictionary_encoded(chunk: &ColumnChunk<'_>) -> bool {
    if let Some(stats) = chunk.encoding_stats()
        && !stats.is_empty()
    {
        let mut has_dict_data = false;
        let mut has_non_dict_data = false;
        for stat in stats {
            if stat.count() <= 0 {
                continue;
            }
            if matches!(
                stat.page_type(),
                PageType::DATA_PAGE | PageType::DATA_PAGE_V2
            ) {
                if matches!(
                    stat.encoding(),
                    Encoding::RLE_DICTIONARY | Encoding::PLAIN_DICTIONARY
                ) {
                    has_dict_data = true;
                } else {
                    has_non_dict_data = true;
                }
            }
        }
        if has_dict_data || has_non_dict_data {
            return has_dict_data && !has_non_dict_data;
        }
    }
    let encodings = chunk.encodings_mask();
    chunk.dictionary_page_offset().is_some()
        || encodings.is_set(Encoding::RLE_DICTIONARY)
        || encodings.is_set(Encoding::PLAIN_DICTIONARY)
}

/// Computes cold-start static sort keys for every filter in `plan` against
/// `footer`'s `row_group`, indexed by registration order (`0..n`).
#[cfg(test)]
pub(crate) fn cold_filter_keys(
    plan: &ScanFilterPlan,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
) -> Result<Vec<ColdStartKey>> {
    cold_filter_keys_with_residuals(plan, &[], footer, row_group, rg_chunks, None)
}

/// Looks up `(compressed_bytes, cold_tier)` for physical Parquet `leaf` in
/// `row_group` (`3` for dictionary-encoded, `4` for fixed-width, `5` for
/// `BYTE_ARRAY`).
pub(super) fn leaf_cold_info(
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    leaf: usize,
) -> Result<(u64, u8)> {
    let schema_descr = footer.schema();
    let num_cols = footer.row_group(row_group).num_columns();
    if leaf >= num_cols {
        let tier = if schema_descr
            .columns()
            .get(leaf)
            .is_some_and(|col| col.physical_type() == PhysicalType::BYTE_ARRAY)
        {
            5
        } else {
            4
        };
        return Ok((u64::MAX, tier));
    }
    let chunk = rg_chunks.get_or_decode(footer, row_group, leaf)?;
    let bytes = u64::try_from(chunk.total_compressed_size()).unwrap_or(u64::MAX);
    let tier = if is_chunk_dictionary_encoded(&chunk) {
        3
    } else if schema_descr
        .columns()
        .get(leaf)
        .is_some_and(|col| col.physical_type() == PhysicalType::BYTE_ARRAY)
    {
        5
    } else {
        4
    };
    Ok((bytes, tier))
}

pub(super) fn prefilter_selectivity_class(kind: &PhysicalPredicateKind) -> u8 {
    match kind {
        PhysicalPredicateKind::AlwaysFalse | PhysicalPredicateKind::IsNull => 0,
        PhysicalPredicateKind::Value { pred, .. } => match pred {
            TypedPredicate::Bool(_)
            | TypedPredicate::Int8(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::Int16(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::Int32(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::Int64(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::Date64FromDays(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::Decimal128(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::Decimal256(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::UInt8(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::UInt16(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::UInt32(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::UInt64(OrdPredicate::Eq(_) | OrdPredicate::In(_))
            | TypedPredicate::Float16(FloatPredicate::Eq(_) | FloatPredicate::In(_), _)
            | TypedPredicate::Float32(FloatPredicate::Eq(_) | FloatPredicate::In(_), _)
            | TypedPredicate::Float64(FloatPredicate::Eq(_) | FloatPredicate::In(_), _)
            | TypedPredicate::Bytes(
                BytesPredicate::Cmp(Comparison::Eq(_) | Comparison::In(_))
                | BytesPredicate::AsciiCaseInsensitive(Comparison::Eq(_) | Comparison::In(_)),
            ) => 0,
            TypedPredicate::Int8(OrdPredicate::Range { .. })
            | TypedPredicate::Int16(OrdPredicate::Range { .. })
            | TypedPredicate::Int32(OrdPredicate::Range { .. })
            | TypedPredicate::Int64(OrdPredicate::Range { .. })
            | TypedPredicate::Date64FromDays(OrdPredicate::Range { .. })
            | TypedPredicate::Decimal128(OrdPredicate::Range { .. })
            | TypedPredicate::Decimal256(OrdPredicate::Range { .. })
            | TypedPredicate::UInt8(OrdPredicate::Range { .. })
            | TypedPredicate::UInt16(OrdPredicate::Range { .. })
            | TypedPredicate::UInt32(OrdPredicate::Range { .. })
            | TypedPredicate::UInt64(OrdPredicate::Range { .. })
            | TypedPredicate::Float16(FloatPredicate::Range { .. }, _)
            | TypedPredicate::Float32(FloatPredicate::Range { .. }, _)
            | TypedPredicate::Float64(FloatPredicate::Range { .. }, _)
            | TypedPredicate::Bytes(
                BytesPredicate::Cmp(Comparison::Range { .. })
                | BytesPredicate::AsciiCaseInsensitive(Comparison::Range { .. })
                | BytesPredicate::StartsWith(_)
                | BytesPredicate::BboxIntersects { .. },
            ) => 1,
            _ => 2,
        },
        PhysicalPredicateKind::IsNotNull | PhysicalPredicateKind::AlwaysTrue => 2,
    }
}

pub(super) fn cold_filter_keys_with_residuals(
    plan: &ScanFilterPlan,
    skip_filter: &[bool],
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
    overrides: Option<(&[BoundColumn], &[Option<ResidualPlan>])>,
) -> Result<Vec<ColdStartKey>> {
    let mut keys = Vec::with_capacity(plan.filters().len());
    for prog in plan.filters() {
        let id = prog.id();
        if skip_filter.get(id).copied().unwrap_or(false) {
            keys.push(ColdStartKey {
                tier: u8::MAX,
                compressed_bytes: u64::MAX,
                id,
            });
            continue;
        }
        let key = match prog {
            CompiledFilter::VirtualPredicate { id, .. }
            | CompiledFilter::VirtualDynamic { id, .. } => ColdStartKey {
                tier: 0,
                compressed_bytes: 0,
                id: *id,
            },
            CompiledFilter::VirtualColumn { id, .. } => ColdStartKey {
                tier: 1,
                compressed_bytes: 0,
                id: *id,
            },
            CompiledFilter::Predicate { id, pred: compiled } => {
                let (compressed_bytes, single_tier) =
                    leaf_cold_info(footer, row_group, rg_chunks, compiled.target.leaf)?;
                let tier = if compiled.is_terminal() {
                    2
                } else {
                    single_tier
                };
                ColdStartKey {
                    tier,
                    compressed_bytes,
                    id: *id,
                }
            }
            CompiledFilter::Dynamic { id, target, .. } => {
                let (compressed_bytes, tier) =
                    leaf_cold_info(footer, row_group, rg_chunks, target.leaf)?;
                ColdStartKey {
                    tier,
                    compressed_bytes,
                    id: *id,
                }
            }
            CompiledFilter::Column { id, target, .. } => {
                let (compressed_bytes, _) =
                    leaf_cold_info(footer, row_group, rg_chunks, target.leaf)?;
                ColdStartKey {
                    tier: 6,
                    compressed_bytes,
                    id: *id,
                }
            }
            CompiledFilter::Expr { id, columns, .. } => {
                if let Some((bound_cols, residual_plans)) = overrides
                    && let Some(ov) = residual_plans.get(*id).and_then(Option::as_ref)
                {
                    match &ov {
                        ResidualPlan::VirtualPredicate(_) => ColdStartKey {
                            tier: 0,
                            compressed_bytes: 0,
                            id: *id,
                        },
                        ResidualPlan::Predicate { pred, .. } => {
                            let (compressed_bytes, single_tier) =
                                leaf_cold_info(footer, row_group, rg_chunks, pred.target.leaf)?;
                            let tier = if pred.is_terminal() { 2 } else { single_tier };
                            ColdStartKey {
                                tier,
                                compressed_bytes,
                                id: *id,
                            }
                        }
                        ResidualPlan::Conjunction { terms, col_indices } => {
                            if col_indices.is_empty() {
                                ColdStartKey {
                                    tier: 0,
                                    compressed_bytes: 0,
                                    id: *id,
                                }
                            } else {
                                let mut best_tier = 5u8;
                                let mut leaves = Vec::new();
                                for term in terms {
                                    if let PredicateTerm::Physical { pred, .. } = term {
                                        let leaf = pred.target.leaf;
                                        let (_, single_tier) =
                                            leaf_cold_info(footer, row_group, rg_chunks, leaf)?;
                                        let t = if pred.is_terminal() { 2 } else { single_tier };
                                        best_tier = best_tier.min(t);
                                        leaves.push(leaf);
                                    }
                                }
                                par1_ir::sort::sort_usize(&mut leaves);
                                leaves.dedup();
                                let mut bytes = 0u64;
                                for leaf in leaves {
                                    let (leaf_bytes, _) =
                                        leaf_cold_info(footer, row_group, rg_chunks, leaf)?;
                                    bytes = bytes.saturating_add(leaf_bytes);
                                }
                                ColdStartKey {
                                    tier: best_tier,
                                    compressed_bytes: bytes,
                                    id: *id,
                                }
                            }
                        }
                        ResidualPlan::Compound(c) => {
                            if c.col_indices.is_empty() && !c.virtual_cols.is_empty() {
                                ColdStartKey {
                                    tier: 1,
                                    compressed_bytes: 0,
                                    id: *id,
                                }
                            } else {
                                let mut leaves = Vec::new();
                                for &ci in &c.col_indices {
                                    if let Some(col) = bound_cols.get(ci) {
                                        leaves.extend(col.leaves.iter().map(|l| l.leaf));
                                    }
                                }
                                par1_ir::sort::sort_usize(&mut leaves);
                                leaves.dedup();
                                let mut bytes = 0u64;
                                for leaf in leaves {
                                    let (leaf_bytes, _) =
                                        leaf_cold_info(footer, row_group, rg_chunks, leaf)?;
                                    bytes = bytes.saturating_add(leaf_bytes);
                                }
                                ColdStartKey {
                                    tier: 7,
                                    compressed_bytes: bytes,
                                    id: *id,
                                }
                            }
                        }
                    }
                } else {
                    let leaves = columns.leaves();
                    if leaves.is_empty() && !columns.virtual_cols.is_empty() {
                        ColdStartKey {
                            tier: 1,
                            compressed_bytes: 0,
                            id: *id,
                        }
                    } else {
                        let mut bytes = 0u64;
                        for &leaf in leaves {
                            let (leaf_bytes, _) =
                                leaf_cold_info(footer, row_group, rg_chunks, leaf)?;
                            bytes = bytes.saturating_add(leaf_bytes);
                        }
                        ColdStartKey {
                            tier: 7,
                            compressed_bytes: bytes,
                            id: *id,
                        }
                    }
                }
            }
            CompiledFilter::Batch { id, columns, .. } => {
                let leaves = columns.leaves();
                if leaves.is_empty() && !columns.virtual_cols.is_empty() {
                    ColdStartKey {
                        tier: 1,
                        compressed_bytes: 0,
                        id: *id,
                    }
                } else {
                    let mut bytes = 0u64;
                    for &leaf in leaves {
                        let (leaf_bytes, _) = leaf_cold_info(footer, row_group, rg_chunks, leaf)?;
                        bytes = bytes.saturating_add(leaf_bytes);
                    }
                    ColdStartKey {
                        tier: 7,
                        compressed_bytes: bytes,
                        id: *id,
                    }
                }
            }
        };
        keys.push(key);
    }
    Ok(keys)
}

/// Compiled per-interval residual execution plans for one [`CompiledFilter::Expr`].
#[derive(Debug, Clone)]
pub(crate) struct IntervalPlan {
    /// Deduplicated residual overrides indexed by [`IntervalAction::EvaluateResidual`].
    pub(super) variants: Vec<ResidualPlan>,
    /// Strictly ascending non-overlapping spans covering every surviving row.
    pub(super) spans: Vec<IntervalSpan>,
    /// Sorted unique physical `BoundColumn` indices referenced by at least one
    /// surviving span.
    pub(super) active_col_indices: Vec<usize>,
}

impl IntervalPlan {
    #[inline]
    pub(super) fn variant_at(&self, rg_row: usize) -> IntervalAction {
        let idx = self.spans.partition_point(|s| s.range.end <= rg_row);
        match self.spans.get(idx) {
            Some(span) if span.range.start <= rg_row => span.variant,
            _ => {
                debug_assert!(
                    false,
                    "selected row {rg_row} fell outside compiled expr interval spans"
                );
                IntervalAction::EvaluateFull
            }
        }
    }
}

/// Ordered chain of filters active on one
/// [`RowGroupDecoder`](super::super::RowGroupDecoder).
#[derive(Debug, Clone)]
pub(crate) struct RowGroupFilterPlan {
    pub(crate) scan_plan: Arc<ScanFilterPlan>,
    /// Indexed by [`CompiledFilter::id`]: `true` when row-group statistics already
    /// proved this static filter `AllMatched` on this row group.
    pub(crate) skip_filter: Vec<bool>,
    /// Indexed by [`CompiledFilter::id`]: `BoundColumn` binding for each filter.
    pub(crate) bindings: Arc<[FilterBinding]>,
    /// Indexed by [`CompiledFilter::id`]: per-row-group specialized expression
    /// state for [`CompiledFilter::Expr`] filters (empty when no expression
    /// specialized on this row group).
    pub(crate) residual_exprs: Vec<Option<ResidualExpr>>,
    /// Indexed by [`CompiledFilter::id`]: compacted per-row-group execution
    /// override built from `residual_exprs` (empty when no override applies).
    pub(super) residual_plans: Vec<Option<ResidualPlan>>,
    /// Indexed by [`CompiledFilter::id`]: cost-ordered window evaluation plans for
    /// active unspecialized [`CompiledFilter::Expr`] filters on this row group.
    pub(super) window_plans: Vec<Option<Arc<WindowExprPlan>>>,
    /// Indexed by [`CompiledFilter::id`]: per-interval simplified residual plans
    /// built from page-index pruning (empty when no expression uses per-interval
    /// residual dispatch on this row group).
    pub(super) interval_plans: Vec<Option<IntervalPlan>>,
    /// Cold-start static ordering keys indexed by registration order (`0..n`);
    /// populated only under [`FilterOrder::Adaptive`](crate::FilterOrder::Adaptive).
    pub(super) cold_keys: Vec<ColdStartKey>,
    /// Cross-row-group feedback prior indexed by registration order (`0..n`);
    /// populated only under [`FilterOrder::Adaptive`](crate::FilterOrder::Adaptive).
    pub(super) prior_feedback: Vec<FilterFeedback>,
    /// Filter indices (`0..plan.filters().len()`) in execution order
    /// (strictly `0..n` for [`FilterOrder::Fixed`](crate::FilterOrder::Fixed)).
    pub(crate) run_order: Vec<usize>,
}

impl RowGroupFilterPlan {
    /// The column and struct path filter `id` reads, which must be a
    /// single-column filter.
    pub(super) fn single_binding(&self, id: usize) -> Result<(usize, &[usize])> {
        match &self.bindings[id] {
            FilterBinding::Single {
                col_idx,
                struct_path,
            } => Ok((*col_idx, struct_path)),
            FilterBinding::Virtual | FilterBinding::Expr { .. } | FilterBinding::Batch { .. } => {
                Err(ParquetError::general_fmt(format_args!(
                    "Filter {id} reads one physical column but has a non-single binding"
                )))
            }
        }
    }

    /// Optional per-row-group specialized [`ResidualExpr`] for filter `id`.
    #[inline]
    pub(crate) fn residual_expr(&self, id: usize) -> Option<&ResidualExpr> {
        self.residual_exprs.get(id).and_then(Option::as_ref)
    }

    /// Optional per-row-group compacted override for [`CompiledFilter::Expr`] `id`.
    #[inline]
    pub(super) fn residual_plan(&self, id: usize) -> Option<&ResidualPlan> {
        self.residual_plans.get(id).and_then(Option::as_ref)
    }

    /// Optional unspecialized [`WindowExprPlan`] for [`CompiledFilter::Expr`] `id`.
    #[inline]
    pub(super) fn window_plan(&self, id: usize) -> Option<&WindowExprPlan> {
        self.window_plans.get(id).and_then(Option::as_deref)
    }

    /// Optional compiled per-interval residual plan for [`CompiledFilter::Expr`] `id`.
    #[inline]
    pub(super) fn interval_plan(&self, id: usize) -> Option<&IntervalPlan> {
        self.interval_plans.get(id).and_then(Option::as_ref)
    }

    /// Active physical `BoundColumn` indices read by multi-column filter `id`
    /// (`Expr` or `Batch`) on this row group (honoring any per-RG or
    /// per-interval override).
    #[inline]
    pub(super) fn active_multi_col_indices(&self, id: usize) -> Option<&[usize]> {
        if let Some(iv) = self.interval_plan(id) {
            return Some(&iv.active_col_indices);
        }
        self.rg_multi_col_indices(id)
    }

    /// Row-group-level physical `BoundColumn` indices read by multi-column
    /// filter `id` before per-interval narrowing.
    #[inline]
    pub(super) fn rg_multi_col_indices(&self, id: usize) -> Option<&[usize]> {
        if let Some(ov) = self.residual_plan(id) {
            return Some(ov.column_indices());
        }
        match &self.bindings[id] {
            FilterBinding::Expr { col_indices, .. } | FilterBinding::Batch { col_indices, .. } => {
                Some(col_indices)
            }
            _ => None,
        }
    }

    /// Returns a boolean mask indexed by `0..num_columns` indicating which
    /// `BoundColumn`s are actually needed by active (unskipped) filters on this
    /// row group.
    pub(crate) fn active_filter_column_mask(&self, num_columns: usize) -> Vec<bool> {
        let mut mask = vec![false; num_columns];
        for prog in self.scan_plan.filters() {
            let id = prog.id();
            if self.skip_filter.get(id).copied().unwrap_or(false) {
                continue;
            }
            match &self.bindings[id] {
                FilterBinding::Single { col_idx, .. } => {
                    if *col_idx < num_columns {
                        mask[*col_idx] = true;
                    }
                }
                FilterBinding::Expr { .. } | FilterBinding::Batch { .. } => {
                    for &c in self.active_multi_col_indices(id).unwrap_or(&[]) {
                        if c < num_columns {
                            mask[c] = true;
                        }
                    }
                }
                FilterBinding::Virtual => {}
            }
        }
        mask
    }

    /// Returns `Some(mask)` when at least one filter-only `BoundColumn` in
    /// `output_columns..num_columns` is unused by every active filter on this
    /// row group, or `None` when all `0..num_columns` are active.
    pub(crate) fn active_column_mask(
        &self,
        num_columns: usize,
        output_columns: usize,
    ) -> Option<Vec<bool>> {
        if output_columns >= num_columns {
            return None;
        }
        let filter_mask = self.active_filter_column_mask(num_columns);
        Self::active_column_mask_from_filter_mask(&filter_mask, output_columns)
    }

    /// Derives `active_column_mask` from an already-computed
    /// `active_filter_column_mask` without re-scanning active filters.
    pub(crate) fn active_column_mask_from_filter_mask(
        filter_mask: &[bool],
        output_columns: usize,
    ) -> Option<Vec<bool>> {
        let num_columns = filter_mask.len();
        if output_columns >= num_columns
            || filter_mask[output_columns..].iter().all(|&active| active)
        {
            return None;
        }
        let mut mask = filter_mask.to_vec();
        for slot in mask.iter_mut().take(output_columns) {
            *slot = true;
        }
        Some(mask)
    }
}

pub(super) fn build_residual_plan_for(
    plan: &ScanFilterPlan,
    bindings: &[FilterBinding],
    id: usize,
    state: &ResidualExpr,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
) -> Result<Option<ResidualPlan>> {
    let Some(CompiledFilter::Expr { columns, .. }) = plan.filters().get(id) else {
        return Ok(None);
    };
    let Some(FilterBinding::Expr { col_indices, .. }) = bindings.get(id) else {
        return Ok(None);
    };
    let mut tier_err: Option<ParquetError> = None;
    let mut ov = build_residual_plan(state, col_indices, &columns.virtual_cols, &mut |leaf| {
        if tier_err.is_some() {
            return 4;
        }
        match leaf_cold_info(footer, row_group, rg_chunks, leaf) {
            Ok((_, tier)) => tier,
            Err(e) => {
                tier_err = Some(e);
                4
            }
        }
    });
    if let Some(err) = tier_err {
        return Err(err);
    }
    // Order physical conjunction terms cheapest-first (terminal -> dict ->
    // fixed -> bytes, then smaller compressed chunk) while keeping zero-I/O
    // virtual terms at the front.
    if let ResidualPlan::Conjunction { terms, .. } = &mut ov {
        let first_phys = terms
            .iter()
            .position(|t| matches!(t, PredicateTerm::Physical { .. }))
            .unwrap_or(terms.len());
        if terms.len().saturating_sub(first_phys) > 1 {
            let mut ranked: Vec<((u8, u8, u64, usize), PredicateTerm)> =
                Vec::with_capacity(terms.len() - first_phys);
            for (idx, term) in terms.drain(first_phys..).enumerate() {
                let PredicateTerm::Physical {
                    ref pred,
                    ref struct_path,
                    ..
                } = term
                else {
                    unreachable!("physical slice contains only physical terms");
                };
                let (bytes, leaf_tier) =
                    leaf_cold_info(footer, row_group, rg_chunks, pred.target.leaf)?;
                let tier = if !struct_path.is_empty() {
                    6
                } else if pred.is_terminal() {
                    2
                } else {
                    leaf_tier
                };
                let sel_class = prefilter_selectivity_class(&pred.kind);
                ranked.push(((tier, sel_class, bytes, idx), term));
            }
            ranked.sort_by_key(|(key, _)| *key);
            terms.extend(ranked.into_iter().map(|(_, term)| term));
        }
    }
    Ok(Some(ov))
}

pub(super) fn build_residual_plans(
    plan: &ScanFilterPlan,
    bindings: &[FilterBinding],
    residual_exprs: &[Option<ResidualExpr>],
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
) -> Result<Vec<Option<ResidualPlan>>> {
    if !residual_exprs.iter().any(Option::is_some) {
        return Ok(Vec::new());
    }
    let mut overrides = vec![None; plan.filters().len()];
    for (id, slot) in residual_exprs.iter().enumerate() {
        if let Some(state) = slot {
            overrides[id] =
                build_residual_plan_for(plan, bindings, id, state, footer, row_group, rg_chunks)?;
        }
    }
    Ok(overrides)
}

pub(super) fn build_window_plans(
    plan: &ScanFilterPlan,
    skip_filter: &[bool],
    bindings: &[FilterBinding],
    residual_plans: &[Option<ResidualPlan>],
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
) -> Result<Vec<Option<Arc<WindowExprPlan>>>> {
    if !plan.has_compiled_exprs() {
        return Ok(Vec::new());
    }
    let mut plans = vec![None; plan.filters().len()];
    for prog in plan.filters() {
        let id = prog.id();
        if skip_filter.get(id).copied().unwrap_or(false)
            || residual_plans.get(id).and_then(Option::as_ref).is_some()
        {
            continue;
        }
        let CompiledFilter::Expr { expr, .. } = prog else {
            continue;
        };
        let FilterBinding::Expr { col_indices, .. } = &bindings[id] else {
            continue;
        };
        let mut tier_err: Option<ParquetError> = None;
        let window_plan = WindowExprPlan::compile(expr.root(), col_indices, &mut |leaf| {
            if tier_err.is_some() {
                return 4;
            }
            match leaf_cold_info(footer, row_group, rg_chunks, leaf) {
                Ok((_, tier)) => tier,
                Err(e) => {
                    tier_err = Some(e);
                    4
                }
            }
        });
        if let Some(err) = tier_err {
            return Err(err);
        }
        plans[id] = Some(Arc::new(window_plan));
    }
    Ok(plans)
}
