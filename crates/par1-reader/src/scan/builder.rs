//! Scan configuration ([`ScanOptions`]) and scan construction: resolves
//! projections, validates column decoders, compiles filters, and builds
//! row-group plans for [`ParquetScan::try_new`](super::ParquetScan::try_new).

use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;
use par1_ir::schema::read::SchemaMapping;
use par1_ir::schema::{ParquetField, ParquetFieldKind};

use super::metrics::SkipReason;
use super::plan::PlannedRowGroup;
use super::state::{ExecSettings, ScanPlan, ScanSettings};
use crate::decode::{BoundColumn, BoundLeaf, ColumnUsage, FilterBinding, OutputPlan, RowBudget};
use crate::filter::compile::{CompileCtl, FilterPlan, FilterProg};
use crate::filter::{Filter, FilterOrder};
use crate::io::IoHints;
use crate::leaf::FlatLeafDecoder;
use crate::metadata::PreparedMetadata;
use crate::nested::NestedField;
use crate::nested::leaf::NestedLeafDecoder;
use crate::nyi;
use crate::selection::RowSelection;
use crate::settings::{
    FetchPolicy, Projection, PruningOptions, ResolvedProjection, RowGroupSpec, Utf8Mode,
    VirtualColumn, resolve_projection,
};
use crate::value::{ChunkDecodeInfo, ChunkOptions};

/// Declarative options for a Parquet scan, passed to
/// [`ParquetReader::open_with`](crate::ParquetReader::open_with),
/// [`ParquetReader::from_metadata`](crate::ParquetReader::from_metadata),
/// [`AsyncParquetReader::open_with`](crate::AsyncParquetReader::open_with),
/// [`AsyncParquetReader::from_metadata`](crate::AsyncParquetReader::from_metadata),
/// or [`ParquetScan::try_new`](super::ParquetScan::try_new).
///
/// Options fall into five groups:
/// - Columns: [`Self::with_projection`], [`Self::with_virtual_columns`].
/// - Row selection and slicing: [`Self::with_row_groups`],
///   [`Self::with_row_group_specs`], [`Self::with_offset`],
///   [`Self::with_limit`].
/// - Pushdown filtering and pruning: [`Self::with_filter`],
///   [`Self::with_filters`], [`Self::with_filter_order`],
///   [`Self::with_pruning`].
/// - Batch and window sizing: [`Self::with_batch_size`],
///   [`Self::with_batch_bytes`], [`Self::with_window_bytes`].
/// - I/O and integrity: [`Self::with_fetch_policy`],
///   [`Self::with_prefetch_bytes`], [`Self::with_io_hints`],
///   [`Self::with_verify_checksums`].
///
/// Setting a scalar field twice keeps the last value; filters added with
/// [`Self::with_filter`] or [`Self::with_filters`] accumulate conjunctively
/// (a row must pass every filter). Clone and reuse across files or row groups.
#[derive(Debug, Clone, Default)]
pub struct ScanOptions {
    settings: ScanSettings,
}

impl ScanOptions {
    /// Default options reading every column and row.
    pub fn new() -> Self {
        Self::default()
    }

    /// Explicit [`IoHints`] override, if set.
    pub fn io_hints(&self) -> Option<IoHints> {
        self.settings.io_hints
    }

    /// Decodes the columns of `projection` (default: all).
    pub fn with_projection(mut self, projection: Projection) -> Self {
        self.settings.projection = projection;
        self
    }

    /// Appends `columns`, synthesized by the reader, after the file's columns.
    ///
    /// Not implemented yet: passing any column causes [`ParquetScan::try_new`](super::ParquetScan::try_new)
    /// to return
    /// [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI).
    pub fn with_virtual_columns(mut self, columns: Vec<VirtualColumn>) -> Self {
        self.settings.virtual_columns = columns;
        self
    }

    /// Reads these row groups, every row, in this order.
    pub fn with_row_groups(mut self, row_groups: impl IntoIterator<Item = usize>) -> Self {
        self.settings.row_groups = Some(row_groups.into_iter().map(RowGroupSpec::all).collect());
        self
    }

    /// Reads the plan `specs`: row groups in this order, each with its own
    /// row selection and filter switch. A selection of no rows reports the row
    /// group as [`SkipReason::Empty`].
    pub fn with_row_group_specs(mut self, specs: Vec<RowGroupSpec>) -> Self {
        self.settings.row_groups = Some(specs);
        self
    }

    /// Returns at most `limit` rows, counted after selection and filters.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.settings.limit = Some(limit);
        self
    }

    /// Skips the first `offset` rows, counted after selection and filters.
    pub fn with_offset(mut self, offset: usize) -> Self {
        self.settings.offset = offset;
        self
    }

    /// Adds a filter; a row is returned if it passes every filter.
    pub fn with_filter(mut self, filter: impl Into<Filter>) -> Self {
        self.settings.filters.push(filter.into());
        self
    }

    /// Adds filters; a row is returned if it passes every filter.
    pub fn with_filters<I, F>(mut self, filters: I) -> Self
    where
        I: IntoIterator<Item = F>,
        F: Into<Filter>,
    {
        self.settings
            .filters
            .extend(filters.into_iter().map(Into::into));
        self
    }

    /// The order the filters run in (default: [`FilterOrder::Adaptive`]).
    pub fn with_filter_order(mut self, order: FilterOrder) -> Self {
        self.settings.filter_order = order;
        self
    }

    /// The pruning steps the reader runs (default: [`PruningOptions::ALL`]).
    pub fn with_pruning(mut self, pruning: PruningOptions) -> Self {
        self.settings.pruning = pruning;
        self
    }

    /// The most rows per batch (default: 8192). Passing `0` fails
    /// [`ParquetScan::try_new`](super::ParquetScan::try_new) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    /// Does not apply to a read of no columns ([`Projection::None`]), which
    /// yields one batch per row group.
    pub fn with_batch_size(mut self, rows: usize) -> Self {
        self.settings.batch_size = rows;
        self
    }

    /// A soft limit on the decoded bytes of a batch (default: 16 MiB): wide
    /// rows and nested columns yield fewer rows per batch while still allowing
    /// at least one row (up to the 1 GiB per-row nested column limit). Passing
    /// `0` fails [`ParquetScan::try_new`](super::ParquetScan::try_new) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn with_batch_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.batch_bytes = max_bytes;
        self
    }

    /// The target byte budget of each filter row window (default: 16 MiB).
    ///
    /// When row filters are active, each row group is processed in row windows
    /// capped by batch size and sized from footer byte estimates against this
    /// budget. Filter columns run on one window at a time so non-matching rows
    /// are eliminated before payload columns are decoded or fetched for that
    /// window. Passing `0` fails [`ParquetScan::try_new`](super::ParquetScan::try_new) with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn with_window_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.window_bytes = max_bytes;
        self
    }

    /// When row group bytes are fetched (default: [`FetchPolicy::Adaptive`]).
    pub fn with_fetch_policy(mut self, policy: FetchPolicy) -> Self {
        self.settings.fetch_policy = policy;
        self
    }

    /// The bytes the reader may hold ahead of decoding, buffered or in flight,
    /// before declining prefetches (default: 192 MiB).
    pub fn with_prefetch_bytes(mut self, max_bytes: u64) -> Self {
        self.settings.prefetch_bytes = max_bytes;
        self
    }

    /// Overrides the source's [`ReadAt::hints`](crate::ReadAt::hints) or
    /// [`AsyncReadAt::hints`](crate::AsyncReadAt::hints) for this read.
    pub fn with_io_hints(mut self, hints: IoHints) -> Self {
        self.settings.io_hints = Some(hints);
        self
    }

    /// Verifies the CRC-32 of the pages that have one (default: `false`); a
    /// mismatch is [`ParquetErrorKind::ChecksumMismatch`](par1_format::errors::ParquetErrorKind::ChecksumMismatch).
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.settings.verify_checksums = verify;
        self
    }

    /// The limit on the estimated bytes of one row of the nested columns
    /// ([`ChunkOptions::max_row_bytes`]), for tests until `ScanOptions`
    /// exposes it.
    #[cfg(test)]
    pub(crate) fn with_max_row_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.max_row_bytes = max_bytes;
        self
    }
}

struct ScanBuilder {
    metadata: PreparedMetadata,
    settings: ScanSettings,
}

impl ScanBuilder {
    fn build(self) -> Result<BuiltScan> {
        let resolved;
        let projection = if matches!(self.settings.projection, Projection::All) {
            self.metadata.leaf_mapping().mapping()
        } else {
            resolved = self.resolve_projection()?;
            &resolved.mapping
        };
        let ir_schema = Arc::clone(projection.schema());
        self.check_supported()?;
        if self.settings.batch_size == 0 {
            return Err(ParquetError::invalid_input(
                "The batch size must be at least 1 row",
            ));
        }
        if self.settings.batch_bytes == 0 {
            return Err(ParquetError::invalid_input(
                "The batch byte limit must be at least 1 byte",
            ));
        }
        if self.settings.window_bytes == 0 {
            return Err(ParquetError::invalid_input(
                "The window byte limit must be at least 1 byte",
            ));
        }

        let filter_plan = if self.settings.filters.is_empty() {
            None
        } else {
            let ctl = CompileCtl {
                parquet_schema: self.metadata.parquet_schema(),
                mapping: self.metadata.leaf_mapping().mapping(),
                utf8_replace: self.metadata.schema_options().utf8_mode() == Utf8Mode::Replace,
            };
            Some(Arc::new(FilterPlan::compile(
                &ctl,
                &self.settings.filters,
                self.settings.filter_order,
            )?))
        };

        let (columns, output_columns, filter_bindings) =
            self.build_columns_and_bindings(projection, filter_plan.as_deref())?;
        let plan = self.plan()?;
        let num_row_groups = self.metadata.parquet_metadata().row_groups().len();
        let budget = RowBudget {
            offset: self.settings.offset,
            limit: self.settings.limit,
        };
        let exec = ExecSettings::from_scan_settings(&self.settings);
        Ok(BuiltScan {
            metadata: self.metadata,
            output_plan: OutputPlan::new(ir_schema, output_columns),
            exec,
            columns: columns.into(),
            filter_plan,
            filter_bindings: filter_bindings.into(),
            plan: ScanPlan::new(num_row_groups, plan, budget),
        })
    }

    /// Fails with [`ParquetErrorKind::NYI`](par1_format::errors::ParquetErrorKind::NYI) on a setting not built yet.
    fn check_supported(&self) -> Result<()> {
        if !self.settings.virtual_columns.is_empty() {
            return nyi("Virtual columns (ScanOptions::with_virtual_columns)");
        }
        Ok(())
    }

    /// Builds the unified column list (`0..output_columns` output,
    /// `output_columns..` filter-only), assigns [`ColumnUsage`] flags, and
    /// creates one [`FilterBinding`] per compiled [`FilterProg`].
    fn build_columns_and_bindings(
        &self,
        projection: &SchemaMapping,
        filter_plan: Option<&FilterPlan>,
    ) -> Result<(Vec<BoundColumn>, usize, Vec<FilterBinding>)> {
        let mut columns = Vec::with_capacity(projection.fields().len());
        let mut col_fields: Vec<ParquetField> = Vec::with_capacity(projection.fields().len());
        for field in projection.fields() {
            columns.push(self.bind_column(field, ColumnUsage::OUTPUT)?);
            col_fields.push(field.clone());
        }
        let output_columns = columns.len();

        let Some(plan) = filter_plan else {
            return Ok((columns, output_columns, Vec::new()));
        };

        let mapping = self.metadata.leaf_mapping().mapping();
        let mut bindings = Vec::with_capacity(plan.filters().len());

        for prog in plan.filters() {
            match prog {
                FilterProg::Pred { pred, .. } => {
                    let binding = self.bind_single_leaf(
                        pred.target.leaf,
                        mapping,
                        &mut columns,
                        &mut col_fields,
                    )?;
                    bindings.push(binding);
                }
                FilterProg::Column { target, .. } | FilterProg::Dynamic { target, .. } => {
                    let binding =
                        self.bind_single_leaf(target.leaf, mapping, &mut columns, &mut col_fields)?;
                    bindings.push(binding);
                }
                FilterProg::Batch {
                    projection: batch_proj,
                    ..
                } => {
                    let schema = Arc::clone(batch_proj.schema());
                    let batch_proj = &batch_proj.mapping;
                    let mut col_indices = Vec::with_capacity(batch_proj.fields().len());
                    for bf in batch_proj.fields() {
                        let bf_leaves = field_leaves(bf);
                        let existing = col_fields.iter().position(|ef| {
                            ef.field() == bf.field() && field_leaves(ef) == bf_leaves
                        });
                        let col_idx = match existing {
                            Some(idx) => {
                                columns[idx].usage = columns[idx].usage.union(ColumnUsage::FILTER);
                                idx
                            }
                            None => {
                                let idx = columns.len();
                                columns.push(self.bind_column(bf, ColumnUsage::FILTER)?);
                                col_fields.push(bf.clone());
                                idx
                            }
                        };
                        col_indices.push(col_idx);
                    }
                    bindings.push(FilterBinding::Batch {
                        schema,
                        col_indices,
                    });
                }
            }
        }

        Ok((columns, output_columns, bindings))
    }

    /// Finds an existing flat [`BoundColumn`] for `target_leaf`, or appends a
    /// decoupled flat filter-only [`BoundColumn`] when `target_leaf` is a
    /// `max_rep == 0` leaf inside a `Struct` hierarchy (falling back to the
    /// enclosing `Struct` only if `def_level > u8::MAX`).
    fn bind_single_leaf(
        &self,
        target_leaf: usize,
        mapping: &SchemaMapping,
        columns: &mut Vec<BoundColumn>,
        col_fields: &mut Vec<ParquetField>,
    ) -> Result<FilterBinding> {
        for (idx, col) in columns.iter_mut().enumerate() {
            if col.nested.is_none() && col.leaves.len() == 1 && col.leaves[0].leaf == target_leaf {
                col.usage = col.usage.union(ColumnUsage::FILTER);
                return Ok(FilterBinding::Single {
                    col_idx: idx,
                    struct_path: Vec::new(),
                });
            }
        }

        for (idx, field) in col_fields.iter().enumerate() {
            let mut path = Vec::new();
            if let Some(leaf_field) = find_struct_leaf_field(field, target_leaf, &mut path) {
                if leaf_field.rep_level() == 0 && u8::try_from(leaf_field.def_level()).is_ok() {
                    let leaf_field = leaf_field.clone();
                    let col_idx = columns.len();
                    columns.push(self.bind_column(&leaf_field, ColumnUsage::FILTER)?);
                    col_fields.push(leaf_field);
                    return Ok(FilterBinding::Single {
                        col_idx,
                        struct_path: Vec::new(),
                    });
                }
                columns[idx].usage = columns[idx].usage.union(ColumnUsage::FILTER);
                return Ok(FilterBinding::Single {
                    col_idx: idx,
                    struct_path: path,
                });
            }
        }

        let min_proj = mapping.project_leaves(&[target_leaf])?;
        let min_field = min_proj.fields().first().ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
                "Leaf column {target_leaf} has no readable field"
            ))
        })?;
        let mut path = Vec::new();
        let Some(leaf_field) = find_struct_leaf_field(min_field, target_leaf, &mut path) else {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "Leaf column {target_leaf} is not a flat or struct-nested primitive column"
            )));
        };
        if leaf_field.rep_level() == 0 && u8::try_from(leaf_field.def_level()).is_ok() {
            let leaf_field = leaf_field.clone();
            let col_idx = columns.len();
            columns.push(self.bind_column(&leaf_field, ColumnUsage::FILTER)?);
            col_fields.push(leaf_field);
            return Ok(FilterBinding::Single {
                col_idx,
                struct_path: Vec::new(),
            });
        }
        let col_idx = columns.len();
        columns.push(self.bind_column(min_field, ColumnUsage::FILTER)?);
        col_fields.push(min_field.clone());
        Ok(FilterBinding::Single {
            col_idx,
            struct_path: path,
        })
    }

    /// Builds and probes a [`BoundColumn`] for `field` (checking that the
    /// reader can decode every leaf into its target type).
    fn bind_column(&self, field: &ParquetField, usage: ColumnUsage) -> Result<BoundColumn> {
        let leaves = self.metadata.parquet_schema().columns();
        let options = ChunkOptions {
            verify_checksums: self.settings.verify_checksums,
            utf8: self.metadata.schema_options().utf8_mode(),
            ..ChunkOptions::default()
        };
        // A decoder of no bytes: making it checks the column and its type.
        let probe = ChunkDecodeInfo {
            codec: CompressionCodec::UNCOMPRESSED,
            num_values: 0,
            num_rows: 0,
            file_offset: 0,
        };
        let descriptor = |leaf: usize, name: &str| {
            leaves.get(leaf).cloned().ok_or_else(|| {
                ParquetError::general_fmt(format_args!(
                    "The field {name:?} maps to leaf {leaf}, which the schema does not have"
                ))
            })
        };
        let name = field.field().name();
        let named = |e: ParquetError| {
            if let par1_format::errors::ParquetErrorKind::NYI(m) = e.kind() {
                ParquetError::nyi_fmt(format_args!("{m} (column {name:?})"))
            } else {
                e
            }
        };
        if let ParquetFieldKind::Primitive { leaf } = field.kind()
            && field.rep_level() == 0
            && u8::try_from(field.def_level()).is_ok()
        {
            let descriptor = descriptor(*leaf, name)?;
            FlatLeafDecoder::try_new(
                Bytes::new(),
                &descriptor,
                &probe,
                field.data_type(),
                &options,
            )
            .map_err(named)?;
            let mut col = BoundColumn::flat(*leaf, descriptor, field.data_type().clone());
            col.usage = usage;
            return Ok(col);
        }

        let nested = NestedField::new(field).map_err(named)?;
        let mut bound_leaves = Vec::with_capacity(nested.leaves.len());
        for leaf in &nested.leaves {
            let descriptor = descriptor(leaf.column, name)?;
            NestedLeafDecoder::try_new(
                Bytes::new(),
                &descriptor,
                &probe,
                &leaf.data_type,
                &options,
                leaf.shape.clone(),
            )
            .map_err(named)?;
            bound_leaves.push(BoundLeaf {
                leaf: leaf.column,
                descriptor,
            });
        }
        Ok(BoundColumn {
            leaves: bound_leaves,
            ir_type: field.data_type().clone(),
            nested: Some(Arc::new(nested)),
            usage,
        })
    }

    /// The row groups to read, in order, with those known to produce
    /// nothing already marked.
    fn plan(&self) -> Result<Vec<PlannedRowGroup>> {
        let row_groups = self.metadata.parquet_metadata().row_groups();
        let Some(specs) = &self.settings.row_groups else {
            return Ok((0..row_groups.len())
                .enumerate()
                .map(|(plan_idx, row_group)| {
                    // Defer corrupt negative row counts to per-RG execution in
                    // `advance` so earlier valid row groups can still read.
                    let rows = usize::try_from(row_groups[row_group].num_rows()).unwrap_or(0);
                    PlannedRowGroup {
                        plan_idx,
                        row_group,
                        selection: RowSelection::all(rows),
                        apply_filters: true,
                        skip: None,
                    }
                })
                .collect());
        };
        let mut plan = Vec::with_capacity(specs.len());
        for (plan_idx, spec) in specs.iter().enumerate() {
            let row_group = spec.row_group;
            let Some(rg) = row_groups.get(row_group) else {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "The file has {} row groups, no row group {row_group}",
                    row_groups.len()
                )));
            };
            let (selection, skip) = match &spec.selection {
                Some(sel) => {
                    let rows = usize::try_from(rg.num_rows()).map_err(|_| {
                        ParquetError::general_fmt(format_args!(
                            "Row group {row_group} has {} rows",
                            rg.num_rows()
                        ))
                    })?;
                    if sel.total_rows() != rows {
                        return Err(ParquetError::invalid_input_fmt(format_args!(
                            "The selection of row group {row_group} is of {} rows, the row group \
                             has {rows}",
                            sel.total_rows()
                        )));
                    }
                    let skip = (sel.selects_none() && rows > 0).then_some(SkipReason::Empty);
                    (sel.clone(), skip)
                }
                None => {
                    let rows = usize::try_from(rg.num_rows()).unwrap_or(0);
                    (RowSelection::all(rows), None)
                }
            };
            plan.push(PlannedRowGroup {
                plan_idx,
                row_group,
                selection,
                apply_filters: spec.apply_filters,
                skip,
            });
        }
        Ok(plan)
    }

    /// The projection resolved against the metadata's mapped schema (see
    /// [`resolve_projection`]).
    fn resolve_projection(&self) -> Result<ResolvedProjection> {
        resolve_projection(
            self.metadata.leaf_mapping().mapping(),
            &self.settings.projection,
        )
    }
}

/// Finds the primitive leaf `ParquetField` for `target` under `field` through
/// `Struct` ancestors, recording the child indices in `path`.
fn find_struct_leaf_field<'a>(
    field: &'a ParquetField,
    target: usize,
    path: &mut Vec<usize>,
) -> Option<&'a ParquetField> {
    match field.kind() {
        ParquetFieldKind::Primitive { leaf } => (*leaf == target).then_some(field),
        ParquetFieldKind::Struct { children } => {
            for (index, child) in children.iter().enumerate() {
                path.push(index);
                if let Some(found) = find_struct_leaf_field(child, target, path) {
                    return Some(found);
                }
                path.pop();
            }
            None
        }
        _ => None,
    }
}

fn field_leaves(field: &ParquetField) -> Vec<usize> {
    let mut leaves = Vec::new();
    field.leaves(&mut leaves);
    leaves
}

/// Validated, compiled components returned by [`build_scan`] to construct a
/// [`ParquetScan`](super::ParquetScan).
pub(super) struct BuiltScan {
    pub(super) metadata: PreparedMetadata,
    pub(super) output_plan: OutputPlan,
    pub(super) exec: ExecSettings,
    pub(super) columns: Arc<[BoundColumn]>,
    pub(super) filter_plan: Option<Arc<FilterPlan>>,
    pub(super) filter_bindings: Arc<[FilterBinding]>,
    pub(super) plan: ScanPlan,
}

pub(super) fn build_scan(metadata: PreparedMetadata, options: ScanOptions) -> Result<BuiltScan> {
    ScanBuilder {
        metadata,
        settings: options.settings,
    }
    .build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::ParquetReader;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::metadata::OpenOptions;
    use arrow_array::{Float32Array, Int32Array, RecordBatch, StructArray};
    use arrow_schema::{DataType as ArrowType, Field as ArrowField, Fields as ArrowFields, Schema};
    use parquet::arrow::ArrowWriter;

    #[test]
    fn bind_single_leaf_decouples_and_deduplicates_struct_leaf_predicates() {
        let bbox_fields = ArrowFields::from(vec![
            ArrowField::new("xmin", ArrowType::Float32, true),
            ArrowField::new("ymin", ArrowType::Float32, true),
        ]);
        let schema = Arc::new(Schema::new(vec![
            ArrowField::new("id", ArrowType::Int32, false),
            ArrowField::new("bbox", ArrowType::Struct(bbox_fields.clone()), true),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StructArray::new(
                    bbox_fields,
                    vec![
                        Arc::new(Float32Array::from(vec![Some(-5.0), Some(10.0)])),
                        Arc::new(Float32Array::from(vec![Some(1.0), Some(2.0)])),
                    ],
                    None,
                )),
            ],
        )
        .unwrap();
        let mut buf = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buf, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let file = Bytes::from(buf);
        let meta = ParquetReader::open_metadata(&file, OpenOptions::default()).unwrap();

        let options = ScanOptions::new()
            .with_filter(Filter::Pred {
                column: ColumnSelector::Path(vec!["bbox".into(), "xmin".into()]),
                pred: Predicate::Range {
                    lower: Some((ScalarValue::Float32(-10.0), true)),
                    upper: None,
                },
                null_allowed: false,
            })
            .with_filter(Filter::Pred {
                column: ColumnSelector::Path(vec!["bbox".into(), "xmin".into()]),
                pred: Predicate::Range {
                    lower: None,
                    upper: Some((ScalarValue::Float32(30.0), true)),
                },
                null_allowed: false,
            })
            .with_filter(Filter::Pred {
                column: ColumnSelector::Path(vec!["bbox".into(), "ymin".into()]),
                pred: Predicate::Range {
                    lower: Some((ScalarValue::Float32(0.0), true)),
                    upper: None,
                },
                null_allowed: false,
            });
        let builder = ScanBuilder {
            metadata: meta,
            settings: options.settings,
        };

        let proj = builder.resolve_projection().unwrap();
        let ctl = CompileCtl {
            parquet_schema: builder.metadata.parquet_schema(),
            mapping: builder.metadata.leaf_mapping().mapping(),
            utf8_replace: builder.metadata.schema_options().utf8_mode() == Utf8Mode::Replace,
        };
        let plan = FilterPlan::compile(
            &ctl,
            &builder.settings.filters,
            builder.settings.filter_order,
        )
        .unwrap();
        let (columns, output_columns, bindings) = builder
            .build_columns_and_bindings(&proj.mapping, Some(&plan))
            .unwrap();

        // Projected outputs: 0=id (flat), 1=bbox (Struct, stays OUTPUT-only!).
        // Decoupled filter columns: 2=bbox.xmin (deduped for 2 preds), 3=bbox.ymin.
        assert_eq!(output_columns, 2);
        assert_eq!(columns.len(), 4);
        assert!(columns[1].nested.is_some());
        assert!(columns[1].usage.is_output_only());
        assert!(columns[2].nested.is_none());
        assert!(columns[2].usage.is_filter_only());
        assert_eq!(columns[2].leaves.len(), 1);
        assert!(columns[3].nested.is_none());
        assert!(columns[3].usage.is_filter_only());
        assert_eq!(columns[3].leaves.len(), 1);
        assert_eq!(bindings.len(), 3);
        match (&bindings[0], &bindings[1], &bindings[2]) {
            (
                FilterBinding::Single {
                    col_idx: c0,
                    struct_path: p0,
                },
                FilterBinding::Single {
                    col_idx: c1,
                    struct_path: p1,
                },
                FilterBinding::Single {
                    col_idx: c2,
                    struct_path: p2,
                },
            ) => {
                assert_eq!(*c0, 2);
                assert_eq!(*c1, 2);
                assert_eq!(*c2, 3);
                assert!(p0.is_empty() && p1.is_empty() && p2.is_empty());
            }
            other => panic!("expected 3 decoupled Single bindings, got {other:?}"),
        }
    }
}
