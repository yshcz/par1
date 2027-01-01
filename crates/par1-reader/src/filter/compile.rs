//! Compiles filters for a particular file and scan.
//!
//! The compiler resolves each selector to a stored or virtual column,
//! checks predicate values against the column type, and combines compatible
//! conditions on the same target. The resulting [`ScanFilterPlan`] tells the
//! scan which checks it can perform before decoding values.

use std::fmt;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;

use crate::filter::bind::BoundTarget;
use crate::filter::bind::target::{
    compile_pred_with_semantics, compile_virtual_pred, resolve_batch_columns, resolve_value_target,
};
use crate::filter::optimize::intersect::has_cross_offset_row_number_contradiction;
use crate::filter::optimize::{CompiledExpr, LoweredTerm, lower_expr};
use crate::filter::predicate::{
    CompileContext, PhysicalPredicate, PhysicalPredicateKind, PhysicalTarget, ResolvedBatchColumns,
    VirtualPredicate, VirtualPredicateKind,
};
use crate::filter::{
    BatchFilter, ColumnFilter, DynamicPredicateSource, FilterOrder, PredicateSnapshot, ScanFilter,
};
use crate::settings::{PredicateSemantics, VirtualColumnKind};

/// One compiled filter program, preserving its caller registration `id`.
#[derive(Clone)]
pub(crate) enum CompiledFilter {
    /// Compiled structured single-column predicate.
    Predicate {
        /// Registration order index (`0..filters.len()`).
        id: usize,
        /// Compiled predicate.
        pred: PhysicalPredicate,
    },
    /// Dynamically tightening single-column predicate sampled per boundary.
    Dynamic {
        /// Registration order index.
        id: usize,
        /// Resolved single-column target.
        target: PhysicalTarget,
        /// Dynamic predicate source.
        source: Arc<dyn DynamicPredicateSource>,
        /// Parquet column descriptor retained for on-demand snapshot binding.
        descriptor: Arc<ColumnDescriptor>,
        /// `Utf8Mode::Replace` flag retained for on-demand snapshot binding.
        utf8_replace: bool,
        /// Comparison rules fixed for all snapshots of this filter.
        semantics: PredicateSemantics,
    },
    /// Opaque single-column filter hook.
    Column {
        /// Registration order index.
        id: usize,
        /// Resolved single-column target.
        target: PhysicalTarget,
        /// Caller filter hook.
        filter: Arc<dyn ColumnFilter>,
    },
    /// Compiled structured single-column predicate on a virtual column.
    VirtualPredicate {
        /// Registration order index.
        id: usize,
        /// Compiled virtual predicate.
        pred: VirtualPredicate,
    },
    /// Dynamically tightening single-column predicate on a virtual column.
    VirtualDynamic {
        /// Registration order index.
        id: usize,
        /// Target virtual column kind.
        target: VirtualColumnKind,
        /// Dynamic predicate source.
        source: Arc<dyn DynamicPredicateSource>,
    },
    /// Opaque single-column filter hook on a virtual column.
    VirtualColumn {
        /// Registration order index.
        id: usize,
        /// Target virtual column kind.
        target: VirtualColumnKind,
        /// Caller filter hook.
        filter: Arc<dyn ColumnFilter>,
    },
    /// Declarative compound boolean expression compiled for three-valued
    /// row-group/Bloom/page-index pruning, specialization, and evaluation.
    Expr {
        /// Registration order index.
        id: usize,
        /// Resolved physical and virtual columns referenced by the full expression.
        columns: ResolvedBatchColumns,
        /// Compiled expression plan and three-valued evaluator.
        expr: Arc<CompiledExpr>,
    },
    /// Opaque multi-column caller batch filter hook.
    Batch {
        /// Registration order index.
        id: usize,
        /// Resolved physical and virtual columns supplied to the hook.
        columns: ResolvedBatchColumns,
        /// Caller filter hook.
        filter: Arc<dyn BatchFilter>,
    },
}

impl CompiledFilter {
    /// Registration order index (`0..filters.len()`).
    #[inline]
    pub(crate) fn id(&self) -> usize {
        match self {
            Self::Predicate { id, .. }
            | Self::Dynamic { id, .. }
            | Self::Column { id, .. }
            | Self::VirtualPredicate { id, .. }
            | Self::VirtualDynamic { id, .. }
            | Self::VirtualColumn { id, .. }
            | Self::Expr { id, .. }
            | Self::Batch { id, .. } => *id,
        }
    }

    /// Current generation of a [`Self::Dynamic`] or [`Self::VirtualDynamic`]
    /// filter, or `None` for any other filter.
    #[inline]
    pub(crate) fn dynamic_generation(&self) -> Option<u64> {
        match self {
            Self::Dynamic { source, .. } | Self::VirtualDynamic { source, .. } => {
                Some(source.generation())
            }
            _ => None,
        }
    }

    /// Compiles `snapshot` of a [`Self::Dynamic`] filter, keeping its
    /// `null_allowed`.
    ///
    /// Returns `Ok(None)` when the snapshot has no predicate (every row passes
    /// for this snapshot, without folding the filter away for good).
    pub(crate) fn compile_dynamic_snapshot(
        &self,
        snapshot: &PredicateSnapshot,
    ) -> Result<Option<PhysicalPredicate>> {
        let Self::Dynamic {
            target,
            descriptor,
            utf8_replace,
            semantics,
            ..
        } = self
        else {
            return Err(ParquetError::general(
                "compile_dynamic_snapshot called on non-Dynamic filter",
            ));
        };
        let Some(pred) = &snapshot.predicate else {
            return Ok(None);
        };
        compile_pred_with_semantics(
            target,
            descriptor,
            *utf8_replace,
            *semantics,
            pred,
            snapshot.null_allowed,
        )
        .map(Some)
    }

    /// Compiles the current snapshot of a [`Self::Dynamic`] filter for
    /// metadata pruning. Returns `None` for any other filter, for an empty
    /// snapshot, or if binding fails (keeping the unit so row-level execution
    /// surfaces the error).
    pub(crate) fn dynamic_snapshot(&self) -> Option<PhysicalPredicate> {
        let Self::Dynamic { source, .. } = self else {
            return None;
        };
        self.compile_dynamic_snapshot(&source.snapshot())
            .ok()
            .flatten()
    }

    /// Compiles `snapshot` of a [`Self::VirtualDynamic`] filter. Virtual
    /// columns are always non-null `Int64`, so `snapshot.null_allowed` has no
    /// effect.
    ///
    /// Returns `Ok(None)` when the snapshot has no predicate (every row passes
    /// for this snapshot, without folding the filter away for good).
    pub(crate) fn compile_virtual_dynamic_snapshot(
        &self,
        snapshot: &PredicateSnapshot,
    ) -> Result<Option<VirtualPredicate>> {
        let Self::VirtualDynamic { target, .. } = self else {
            return Err(ParquetError::general(
                "compile_virtual_dynamic_snapshot called on non-VirtualDynamic filter",
            ));
        };
        let Some(pred) = &snapshot.predicate else {
            return Ok(None);
        };
        compile_virtual_pred(*target, pred).map(Some)
    }

    /// Compiles the current snapshot of a [`Self::VirtualDynamic`] filter for
    /// zero-I/O row-group pruning. Returns `None` for any other filter, for an
    /// empty snapshot, or if binding fails (keeping the unit so row-level
    /// execution surfaces the error).
    pub(crate) fn virtual_dynamic_snapshot(&self) -> Option<VirtualPredicate> {
        let Self::VirtualDynamic { source, .. } = self else {
            return None;
        };
        self.compile_virtual_dynamic_snapshot(&source.snapshot())
            .ok()
            .flatten()
    }

    /// Whether `skip`, indexed by [`Self::id`], marks this filter as already
    /// proven to match every row.
    pub(crate) fn is_skipped(&self, skip: &[bool]) -> bool {
        skip.get(self.id()).copied().unwrap_or(false)
    }
}

impl fmt::Debug for CompiledFilter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Predicate { id, pred } => f
                .debug_struct("Predicate")
                .field("id", id)
                .field("pred", pred)
                .finish(),
            Self::Dynamic {
                id, target, source, ..
            } => f
                .debug_struct("Dynamic")
                .field("id", id)
                .field("target", target)
                .field("generation", &source.generation())
                .finish_non_exhaustive(),
            Self::Column { id, target, .. } => f
                .debug_struct("Column")
                .field("id", id)
                .field("target", target)
                .finish_non_exhaustive(),
            Self::VirtualPredicate { id, pred } => f
                .debug_struct("VirtualPredicate")
                .field("id", id)
                .field("pred", pred)
                .finish(),
            Self::VirtualDynamic {
                id, target, source, ..
            } => f
                .debug_struct("VirtualDynamic")
                .field("id", id)
                .field("target", target)
                .field("generation", &source.generation())
                .finish_non_exhaustive(),
            Self::VirtualColumn { id, target, .. } => f
                .debug_struct("VirtualColumn")
                .field("id", id)
                .field("target", target)
                .finish_non_exhaustive(),
            Self::Expr { id, columns, .. } => f
                .debug_struct("Expr")
                .field("leaves", &columns.leaves())
                .field("virtual_cols", &columns.virtual_cols)
                .field("id", id)
                .finish_non_exhaustive(),
            Self::Batch { id, columns, .. } => f
                .debug_struct("Batch")
                .field("leaves", &columns.leaves())
                .field("virtual_cols", &columns.virtual_cols)
                .field("id", id)
                .finish_non_exhaustive(),
        }
    }
}

/// All compiled filters of a read, preserving caller registration order.
#[derive(Debug, Clone)]
pub(crate) struct ScanFilterPlan {
    filters: Vec<CompiledFilter>,
    order: FilterOrder,
    /// Static physical predicates with same-leaf predicates merged for metadata pruning.
    merged_static: Vec<PhysicalPredicate>,
    /// Static virtual predicates with same-target predicates merged for zero-I/O pruning.
    merged_virtual_static: Vec<VirtualPredicate>,
    /// `true` iff static predicates prove no row can pass (ignoring row groups
    /// with `apply_filters = false`).
    statically_false: bool,
    /// Whether any compiled filter references `VirtualColumnKind::RowGroupIndex`.
    has_row_group_index_filters: bool,
    /// Whether any compiled filter is a physical `Pred`, `Dynamic`, or `Expr`
    /// with physical leaves.
    has_physical_stats_filters: bool,
    /// Maximum `RowNumber` starting offset across all virtual filter targets.
    max_virtual_row_number_offset: Option<i64>,
}

impl ScanFilterPlan {
    /// Compiles `filters` against `ctl`, preserving caller registration order
    /// (so `FilterOrder::Fixed` never reorders `ScanFilter::Batch` behind
    /// single-column filters).
    pub(crate) fn compile(
        ctl: &CompileContext<'_>,
        filters: &[ScanFilter],
        order: FilterOrder,
    ) -> Result<Self> {
        struct Builder<'a> {
            ctl: &'a CompileContext<'a>,
            compiled: Vec<CompiledFilter>,
            statically_false: bool,
            has_row_group_index_filters: bool,
            has_physical_stats_filters: bool,
            max_virtual_row_number_offset: Option<i64>,
        }

        impl Builder<'_> {
            fn record_virtual(&mut self, kind: VirtualColumnKind) {
                match kind {
                    VirtualColumnKind::RowNumber { offset } => {
                        self.max_virtual_row_number_offset = Some(
                            self.max_virtual_row_number_offset
                                .map_or(offset, |cur| cur.max(offset)),
                        );
                    }
                    VirtualColumnKind::RowGroupIndex => {
                        self.has_row_group_index_filters = true;
                    }
                }
            }

            fn push_lowered_term(&mut self, term: LoweredTerm) -> Result<()> {
                match term {
                    LoweredTerm::AlwaysTrue => Ok(()),
                    LoweredTerm::AlwaysFalse => {
                        self.statically_false = true;
                        Ok(())
                    }
                    LoweredTerm::Predicate(pred) => {
                        let id = self.compiled.len();
                        self.has_physical_stats_filters = true;
                        if matches!(pred.kind, PhysicalPredicateKind::AlwaysFalse) {
                            self.statically_false = true;
                        }
                        self.compiled.push(CompiledFilter::Predicate { id, pred });
                        Ok(())
                    }
                    LoweredTerm::VirtualPredicate(pred) => {
                        let id = self.compiled.len();
                        self.record_virtual(pred.target);
                        if matches!(pred.kind, VirtualPredicateKind::AlwaysFalse) {
                            self.statically_false = true;
                        }
                        self.compiled
                            .push(CompiledFilter::VirtualPredicate { id, pred });
                        Ok(())
                    }
                    LoweredTerm::Expr { columns, expr } => {
                        if expr.has_physical_leaves() {
                            self.has_physical_stats_filters = true;
                        }
                        let id = self.compiled.len();
                        let columns = resolve_batch_columns(self.ctl, &columns)?;
                        for &kind in &columns.virtual_cols {
                            self.record_virtual(kind);
                        }
                        self.compiled
                            .push(CompiledFilter::Expr { id, columns, expr });
                        Ok(())
                    }
                }
            }

            fn push_batch(
                &mut self,
                columns: &crate::settings::Columns,
                filter: Arc<dyn BatchFilter>,
            ) -> Result<()> {
                let id = self.compiled.len();
                let columns = resolve_batch_columns(self.ctl, columns)?;
                for &kind in &columns.virtual_cols {
                    self.record_virtual(kind);
                }
                self.compiled.push(CompiledFilter::Batch {
                    id,
                    columns,
                    filter,
                });
                Ok(())
            }
        }

        let mut b = Builder {
            ctl,
            compiled: Vec::with_capacity(filters.len()),
            statically_false: false,
            has_row_group_index_filters: false,
            has_physical_stats_filters: false,
            max_virtual_row_number_offset: None,
        };

        for filter in filters {
            match filter {
                ScanFilter::Expr(expr) => {
                    lower_expr(expr, ctl, |term| b.push_lowered_term(term))?;
                }
                ScanFilter::Dynamic(cond) => {
                    let id = b.compiled.len();
                    match resolve_value_target(ctl, &cond.column)? {
                        BoundTarget::Primitive { target, .. } => {
                            b.has_physical_stats_filters = true;
                            let descriptor = Arc::clone(&ctl.parquet_schema.columns()[target.leaf]);
                            b.compiled.push(CompiledFilter::Dynamic {
                                id,
                                target,
                                source: Arc::clone(&cond.source),
                                descriptor,
                                utf8_replace: ctl.utf8_replace,
                                semantics: cond.semantics.with_defaults(ctl.semantics),
                            });
                        }
                        BoundTarget::Virtual { kind, .. } => {
                            b.record_virtual(kind);
                            b.compiled.push(CompiledFilter::VirtualDynamic {
                                id,
                                target: kind,
                                source: Arc::clone(&cond.source),
                            });
                        }
                        BoundTarget::Group { .. } => {
                            unreachable!("resolve_value_target never binds a group")
                        }
                    }
                }
                ScanFilter::Column { column, filter } => {
                    let id = b.compiled.len();
                    match resolve_value_target(ctl, column)? {
                        BoundTarget::Primitive { target, .. } => {
                            b.compiled.push(CompiledFilter::Column {
                                id,
                                target,
                                filter: Arc::clone(filter),
                            });
                        }
                        BoundTarget::Virtual { kind, .. } => {
                            b.record_virtual(kind);
                            b.compiled.push(CompiledFilter::VirtualColumn {
                                id,
                                target: kind,
                                filter: Arc::clone(filter),
                            });
                        }
                        BoundTarget::Group { .. } => {
                            unreachable!("resolve_value_target never binds a group")
                        }
                    }
                }
                ScanFilter::Batch { columns, filter } => {
                    b.push_batch(columns, Arc::clone(filter))?;
                }
            }
        }

        // Merging same-leaf / same-target static predicates also exposes
        // contradictions; `compiled` preserves caller registration order.
        let merged_static = merge_static(&b.compiled, &[]);
        let merged_virtual_static = merge_virtual_static(&b.compiled);
        let statically_false = b.statically_false
            || merged_static
                .iter()
                .any(|p| matches!(p.kind, PhysicalPredicateKind::AlwaysFalse))
            || merged_virtual_static
                .iter()
                .any(|p| matches!(p.kind, VirtualPredicateKind::AlwaysFalse))
            || has_cross_offset_row_number_contradiction(&merged_virtual_static);

        Ok(Self {
            filters: b.compiled,
            order,
            merged_static,
            merged_virtual_static,
            statically_false,
            has_row_group_index_filters: b.has_row_group_index_filters,
            has_physical_stats_filters: b.has_physical_stats_filters,
            max_virtual_row_number_offset: b.max_virtual_row_number_offset,
        })
    }

    /// Compiled filter programs in exact caller registration order.
    #[inline]
    pub(crate) fn filters(&self) -> &[CompiledFilter] {
        &self.filters
    }

    /// Filter execution order requested by the caller.
    #[inline]
    pub(crate) fn order(&self) -> FilterOrder {
        self.order
    }

    /// Whether static column predicates already prove no row can pass.
    #[inline]
    pub(crate) fn is_statically_false(&self) -> bool {
        self.statically_false
    }

    /// Whether any filter targets a virtual column (including virtual columns
    /// in `ScanFilter::Batch` and `ScanFilter::Expr`).
    #[inline]
    pub(crate) fn has_virtual_filters(&self) -> bool {
        self.has_row_group_index_filters || self.has_row_number_filters()
    }

    /// Whether any filter references `VirtualColumnKind::RowNumber`.
    #[inline]
    pub(crate) fn has_row_number_filters(&self) -> bool {
        self.max_virtual_row_number_offset.is_some()
    }

    /// Whether any filter references `VirtualColumnKind::RowGroupIndex`.
    #[inline]
    pub(crate) fn has_row_group_index_filters(&self) -> bool {
        self.has_row_group_index_filters
    }

    /// Whether any filter is a physical `Pred`, `Dynamic`, or compound
    /// `FilterExpr` with physical leaves eligible for column-chunk statistics
    /// pruning.
    #[inline]
    pub(crate) fn has_physical_stats_filters(&self) -> bool {
        self.has_physical_stats_filters
    }

    /// Whether any compiled filter is a [`CompiledFilter::Expr`] eligible for
    /// per-row-group three-valued pruning and specialization.
    #[inline]
    pub(crate) fn has_compiled_exprs(&self) -> bool {
        self.filters
            .iter()
            .any(|f| matches!(f, CompiledFilter::Expr { .. }))
    }

    /// Maximum starting offset across all `RowNumber` virtual filter targets.
    #[inline]
    pub(crate) fn max_virtual_row_number_offset(&self) -> Option<i64> {
        self.max_virtual_row_number_offset
    }

    /// Static physical single-column predicates with same-leaf predicates
    /// merged for metadata pruning (e.g. `IsNull AND Eq(7, true)` -> `IsNull`,
    /// `x >= 10 AND x <= 20` -> `Range [10, 20]`).
    #[inline]
    pub(crate) fn pruning_preds(&self) -> &[PhysicalPredicate] {
        &self.merged_static
    }

    /// Static virtual single-column predicates with same-target predicates
    /// merged for zero-I/O row-group and row-selection pruning.
    #[inline]
    pub(crate) fn merged_virtual_static(&self) -> &[VirtualPredicate] {
        &self.merged_virtual_static
    }

    /// Merged static physical predicates excluding filters already proven
    /// `AllMatched` in `skip` (indexed by [`CompiledFilter::id`]).
    pub(crate) fn merged_static(&self, skip: &[bool]) -> Vec<PhysicalPredicate> {
        merge_static(&self.filters, skip)
    }

    /// Current compiled snapshots of physical dynamic filters not marked in
    /// `skip`.
    pub(crate) fn dynamic_snapshots(
        &self,
        skip: &[bool],
    ) -> impl Iterator<Item = PhysicalPredicate> {
        self.filters
            .iter()
            .filter(move |cf| !cf.is_skipped(skip))
            .filter_map(CompiledFilter::dynamic_snapshot)
    }
}

/// Merges static physical predicates of `filters` not marked in `skip` into
/// earlier predicates on the same leaf whenever [`PhysicalPredicate::intersect_exact`]
/// simplifies their conjunction.
fn merge_static(filters: &[CompiledFilter], skip: &[bool]) -> Vec<PhysicalPredicate> {
    let mut out: Vec<PhysicalPredicate> = Vec::new();
    for cf in filters {
        let CompiledFilter::Predicate { pred, .. } = cf else {
            continue;
        };
        if cf.is_skipped(skip) {
            continue;
        }
        let merged = out.iter_mut().any(|existing| {
            existing.target.leaf == pred.target.leaf
                && existing
                    .intersect_exact(pred)
                    .map(|combined| *existing = combined)
                    .is_some()
        });
        if !merged {
            out.push(pred.clone());
        }
    }
    out
}

/// Merges static virtual predicates of `filters` into earlier predicates on
/// the same [`VirtualColumnKind`] whenever
/// [`VirtualPredicate::intersect_exact`] simplifies their conjunction.
fn merge_virtual_static(filters: &[CompiledFilter]) -> Vec<VirtualPredicate> {
    let mut out: Vec<VirtualPredicate> = Vec::new();
    for cf in filters {
        let CompiledFilter::VirtualPredicate { pred, .. } = cf else {
            continue;
        };
        let merged = out.iter_mut().any(|existing| {
            existing.target == pred.target
                && existing
                    .intersect_exact(pred)
                    .map(|combined| *existing = combined)
                    .is_some()
        });
        if !merged {
            out.push(pred.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use par1_format::errors::ParquetErrorKind;
    use par1_format::schema::{SchemaDescriptor, SchemaType};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::schema::read::{ReadSchemaOptions, SchemaMapping, parquet_to_schema};

    use super::{CompileContext, ScanFilterPlan};
    use crate::filter::{FilterOrder, col, row_number};
    use crate::settings::VirtualColumn;

    fn test_schema() -> (SchemaDescriptor, SchemaMapping) {
        let id = SchemaType::primitive_builder("id", PhysicalType::INT64)
            .with_repetition(Repetition::REQUIRED)
            .build()
            .unwrap();
        let root = SchemaType::group_builder("schema")
            .with_fields(vec![SchemaType::Primitive(Arc::new(id))])
            .build()
            .unwrap();
        let descr = SchemaDescriptor::new(root);
        let mapping = parquet_to_schema(&descr, None, &ReadSchemaOptions::default(), None).unwrap();
        (descr, mapping)
    }

    #[test]
    fn cross_offset_row_number_static_contradictions_fold_statically_false() {
        let (descr, mapping) = test_schema();
        let vcols = vec![
            VirtualColumn::row_number_with_offset("rn_100", 100),
            VirtualColumn::row_number_with_offset("rn_200", 200),
            VirtualColumn::row_number_with_offset("rn_min", i64::MIN),
            VirtualColumn::row_number_with_offset("rn_max", i64::MAX),
        ];
        let ctl = CompileContext {
            parquet_schema: &descr,
            mapping: &mapping,
            virtual_columns: &vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };

        // Contradiction: file_row >= 10 AND file_row <= 5.
        let contra = ScanFilterPlan::compile(
            &ctl,
            &[
                row_number().ge(10_i64).into(),
                col("rn_100").le(105_i64).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(contra.is_statically_false());

        // Satisfiable at boundary file_row == 10 (rn_100 == 110).
        let sat = ScanFilterPlan::compile(
            &ctl,
            &[
                row_number().ge(10_i64).into(),
                col("rn_100").le(110_i64).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(!sat.is_statically_false());

        // Three-way contradiction: each pair is satisfiable, all three empty.
        let three_way = ScanFilterPlan::compile(
            &ctl,
            &[
                row_number().is_in([1_i64, 10_i64]).into(),
                col("rn_100").ge(102_i64).into(),
                col("rn_200").le(209_i64).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(three_way.is_statically_false());

        // Extreme offsets (i64::MIN, i64::MAX) do not overflow or panic.
        let extreme_contra = ScanFilterPlan::compile(
            &ctl,
            &[
                col("rn_min").ge(i64::MAX).into(),
                col("rn_max").le(i64::MIN).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(extreme_contra.is_statically_false());

        let extreme_sat = ScanFilterPlan::compile(
            &ctl,
            &[
                col("rn_max").eq(i64::MAX).into(),
                col("rn_min").eq(i64::MIN).into(),
            ],
            FilterOrder::Adaptive,
        )
        .unwrap();
        assert!(!extreme_sat.is_statically_false());
    }

    #[test]
    fn ambiguous_virtual_name_error_respects_nonzero_row_number_offset() {
        let (descr, mapping) = test_schema();

        let shifted_vcols = vec![VirtualColumn::row_number_with_offset("id", 100)];
        let shifted_ctl = CompileContext {
            parquet_schema: &descr,
            mapping: &mapping,
            virtual_columns: &shifted_vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };
        let err = ScanFilterPlan::compile(
            &shifted_ctl,
            &[col("id").eq(100_i64).into()],
            FilterOrder::Fixed,
        )
        .unwrap_err();
        let ParquetErrorKind::InvalidInput(msg) = err.kind() else {
            panic!("expected InvalidInput, got {err:?}");
        };
        assert!(msg.contains("offset 100"), "unexpected error: {msg}");
        assert!(msg.contains("distinct name"), "unexpected error: {msg}");
        assert!(msg.contains("0-based"), "unexpected error: {msg}");
        assert!(
            !msg.contains("or ColumnSelector::RowNumber"),
            "must not suggest ColumnSelector::RowNumber as a drop-in for offset != 0: {msg}"
        );

        let zero_vcols = vec![VirtualColumn::row_number("id")];
        let zero_ctl = CompileContext {
            parquet_schema: &descr,
            mapping: &mapping,
            virtual_columns: &zero_vcols,
            utf8_replace: false,
            semantics: crate::settings::PredicateSemantics::new(),
        };
        let err_zero =
            ScanFilterPlan::compile(&zero_ctl, &[col("id").eq(0_i64).into()], FilterOrder::Fixed)
                .unwrap_err();
        let ParquetErrorKind::InvalidInput(msg_zero) = err_zero.kind() else {
            panic!("expected InvalidInput, got {err_zero:?}");
        };
        assert!(
            msg_zero.contains("ColumnSelector::RowNumber/RowGroupIndex"),
            "unexpected error: {msg_zero}"
        );
    }
}
