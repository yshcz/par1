//! Necessary-condition prefilters derived from compound [`CompiledFilter::Expr`]
//! plans, with adaptive selectivity shutoff.

use par1_format::errors::Result;
use par1_format::metadata::FooterView;

use super::super::binding::{BoundColumn, FilterBinding};
use super::plan::{leaf_cold_info, prefilter_selectivity_class};
use crate::file::footer::RowGroupChunkCache;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::optimize::ResidualExpr;
use crate::filter::plan::ResidualPlan;
use crate::filter::predicate::{PhysicalPredicate, PhysicalPredicateKind};

/// Minimum input rows an implied expression prefilter must observe before
/// adaptive selectivity shutoff can disable it for the rest of the row group.
const PREFILTER_MIN_ROWS: u64 = 4_096;

/// One active necessary-condition prefilter attached to a compound
/// [`CompiledFilter::Expr`] on the current row group.
#[derive(Debug, Clone)]
pub(super) struct ImpliedPrefilter {
    pub(super) pred: PhysicalPredicate,
    pub(super) col_idx: usize,
    /// Distinct `DictCacheKey::sub_id` (1-based) so prefilters never collide
    /// with each other or with compound expression leaves in `FlatLeafDecoder`'s
    /// dict cache.
    pub(super) dict_sub_id: usize,
    rows_in: u64,
    rows_out: u64,
    pub(super) disabled: bool,
}

impl ImpliedPrefilter {
    pub(super) fn record_sample(&mut self, step_in: u64, step_out: u64) {
        self.rows_in = self.rows_in.saturating_add(step_in);
        self.rows_out = self.rows_out.saturating_add(step_out);
        if self.rows_in >= PREFILTER_MIN_ROWS
            && self.rows_out.saturating_mul(10) > self.rows_in.saturating_mul(9)
        {
            self.disabled = true;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-RG prefilter builder reusing footer and chunk cache"
)]
pub(super) fn build_expr_prefilters_for_id(
    plan: &ScanFilterPlan,
    skip_filter: &[bool],
    bindings: &[FilterBinding],
    residual_exprs: &[Option<ResidualExpr>],
    residual_plans: &[Option<ResidualPlan>],
    bound_columns: &[BoundColumn],
    id: usize,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
) -> Result<Vec<ImpliedPrefilter>> {
    if skip_filter.get(id).copied().unwrap_or(false) {
        return Ok(Vec::new());
    }
    let Some(CompiledFilter::Expr { expr, .. }) = plan.filters().get(id) else {
        return Ok(Vec::new());
    };
    let ov = residual_plans.get(id).and_then(Option::as_ref);
    if ov.is_some_and(|o| !matches!(o, ResidualPlan::Compound(_))) {
        return Ok(Vec::new());
    }
    let Some(FilterBinding::Expr {
        col_indices: base_cols,
        leaf_bindings,
        ..
    }) = bindings.get(id)
    else {
        return Ok(Vec::new());
    };
    let active_cols = ov.map_or(base_cols.as_slice(), ResidualPlan::column_indices);
    if active_cols.len() <= 1 {
        return Ok(Vec::new());
    }
    let implied = residual_exprs
        .get(id)
        .and_then(Option::as_ref)
        .map_or_else(|| expr.implied_preds(), ResidualExpr::implied_preds);
    if implied.is_empty() {
        return Ok(Vec::new());
    }

    type PrefilterKey = (u8, u8, u64, usize);
    let schema_cols = footer.schema().columns();
    let mut candidates: Vec<(PrefilterKey, PhysicalPredicate, usize)> = Vec::new();
    for pred in implied {
        if matches!(pred.kind, PhysicalPredicateKind::AlwaysTrue) {
            continue;
        }
        let leaf = pred.target.leaf;
        let Ok(bind_pos) = leaf_bindings.binary_search_by_key(&leaf, |&(l, _, _)| l) else {
            continue;
        };
        let (_, col_idx, ref struct_path) = leaf_bindings[bind_pos];
        if !struct_path.is_empty()
            || !active_cols.contains(&col_idx)
            || bound_columns
                .get(col_idx)
                .is_none_or(|c| c.nested.is_some())
        {
            continue;
        }
        let (compressed_bytes, tier) = leaf_cold_info(footer, row_group, rg_chunks, leaf)?;
        let is_null_only = matches!(
            pred.kind,
            PhysicalPredicateKind::IsNull | PhysicalPredicateKind::IsNotNull
        );
        if is_null_only
            && matches!(pred.kind, PhysicalPredicateKind::IsNotNull)
            && schema_cols
                .get(leaf)
                .is_some_and(|d| d.max_def_level() == 0)
        {
            continue;
        }
        let sel_class = prefilter_selectivity_class(&pred.kind);
        candidates.push((
            (tier, sel_class, compressed_bytes, col_idx),
            pred.clone(),
            col_idx,
        ));
    }

    candidates.sort_by_key(|(key, _, _)| *key);
    Ok(candidates
        .into_iter()
        .enumerate()
        .map(|(idx, (_, pred, col_idx))| ImpliedPrefilter {
            pred,
            col_idx,
            dict_sub_id: 1 + idx,
            rows_in: 0,
            rows_out: 0,
            disabled: false,
        })
        .collect())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal per-RG prefilter builder reusing footer and chunk cache"
)]
pub(super) fn build_expr_prefilters(
    plan: &ScanFilterPlan,
    skip_filter: &[bool],
    bindings: &[FilterBinding],
    residual_exprs: &[Option<ResidualExpr>],
    residual_plans: &[Option<ResidualPlan>],
    bound_columns: &[BoundColumn],
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
) -> Result<Vec<Vec<ImpliedPrefilter>>> {
    if !plan.has_compiled_exprs() {
        return Ok(Vec::new());
    }
    let mut all = Vec::with_capacity(plan.filters().len());
    for prog in plan.filters() {
        all.push(build_expr_prefilters_for_id(
            plan,
            skip_filter,
            bindings,
            residual_exprs,
            residual_plans,
            bound_columns,
            prog.id(),
            footer,
            row_group,
            rg_chunks,
        )?);
    }
    Ok(all)
}
