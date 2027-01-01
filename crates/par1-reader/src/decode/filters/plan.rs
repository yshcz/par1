//! Per-row-group filter plan and cold-start cost keys.

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::{ColumnChunk, FooterView};
use par1_format::types::{Encoding, PageType, PhysicalType};

use super::super::binding::FilterBinding;
use crate::adaptive::{ColdStartKey, FilterFeedback};
use crate::file::footer::RowGroupChunkCache;
use crate::filter::compile::{CompiledFilter, ScanFilterPlan};
use crate::filter::optimize::ResidualExpr;
use crate::filter::plan::WindowExprPlan;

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

/// Computes cold-start static sort keys for every filter in `plan` against
/// `footer`'s `row_group`, indexed by registration order (`0..n`).
pub(crate) fn cold_filter_keys(
    plan: &ScanFilterPlan,
    footer: FooterView<'_>,
    row_group: usize,
    rg_chunks: &mut RowGroupChunkCache,
) -> Result<Vec<ColdStartKey>> {
    let mut keys = Vec::with_capacity(plan.filters().len());
    for prog in plan.filters() {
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
            CompiledFilter::Expr { id, columns, .. }
            | CompiledFilter::Batch { id, columns, .. } => {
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

/// Ordered chain of filters active on one [`RowGroupDecoder`](super::super::RowGroupDecoder).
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
    /// Indexed by [`CompiledFilter::id`]: cost-ordered window evaluation plans for
    /// active [`CompiledFilter::Expr`] filters on this row group.
    pub(super) window_plans: Vec<Option<Arc<WindowExprPlan>>>,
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
}
