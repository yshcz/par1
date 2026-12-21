//! Read configuration ([`ScanOptions`]) and reader construction: resolves
//! column selections, validates column decoders, compiles filters, and binds
//! [`Rows`](crate::Rows) requests into [`ScanPlan`] for [`ParquetFile::scan`].

use std::ops::{Bound, Range};
use std::sync::Arc;

use bytes::Bytes;
use par1_format::errors::{ParquetError, Result};
use par1_format::metadata::FooterView;
use par1_format::types::CompressionCodec;
use par1_ir::schema::read::SchemaMapping;
use par1_ir::schema::{IrSchema, ParquetField, ParquetFieldKind};

use super::metrics::SkipReason;
use super::plan::PlannedRowGroup;
use super::state::{ExecSettings, ScanPlan, ScanSettings};
use crate::decode::{
    BoundColumn, BoundLeaf, ColumnUsage, FilterBinding, OutputPlan, RowBudget, VirtualColumnPlan,
};
use crate::file::ParquetFile;
use crate::filter::compile::{CompileCtl, FilterPlan, FilterProg};
use crate::filter::{Filter, FilterOrder};
use crate::io::IoHints;
use crate::leaf::FlatLeafDecoder;
use crate::nested::NestedField;
use crate::nested::leaf::NestedLeafDecoder;
use crate::selection::{RowSelection, complement_ranges};
use crate::settings::{
    Columns, FetchPolicy, GroupRowsRepr, PruningOptions, ResolvedColumns, Rows, RowsRepr, Utf8Mode,
    VirtualColumn, resolve_columns,
};
use crate::value::{ChunkDecodeInfo, ChunkOptions};

/// Declarative options for a Parquet read, passed to
/// [`ParquetFile::scan`],
/// [`ParquetReader::open_with`](crate::ParquetReader::open_with),
/// or [`AsyncParquetReader::open_with`](crate::AsyncParquetReader::open_with).
///
/// Options fall into five groups:
/// - Columns: [`Self::with_columns`], [`Self::with_virtual_columns`].
/// - Row selection and slicing: [`Self::with_rows`],
///   [`Self::with_offset`], [`Self::with_limit`].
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
///
/// # Example
///
/// ```
/// use par1_reader::{Columns, ScanOptions, Rows};
///
/// let _options = ScanOptions::new()
///     .with_columns(Columns::names(["id", "name"]))
///     .with_rows(Rows::range(800..1200))
///     .with_offset(10)
///     .with_limit(50);
/// ```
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

    /// Selects the file columns included in output batches (default: [`Columns::All`]);
    /// columns referenced only by [`Filter`]s are fetched automatically when needed.
    pub fn with_columns(mut self, columns: Columns) -> Self {
        self.settings.columns = columns;
        self
    }

    /// Appends `columns`, synthesized by the reader, in registration order
    /// after the projected file columns.
    ///
    /// Underlying coordinates are file-global and 0-based regardless of
    /// pruning, [`Rows`] subsetting or reordering, or row selections
    /// ([`VirtualColumn::RowNumber`] adds its configured `offset` to each
    /// 0-based file-global row number). Each column's
    /// [`IrField`](par1_ir::schema::IrField) must match the variant's fixed
    /// [`IrType`](par1_ir::schema::IrType) (`Int64` for both
    /// [`VirtualColumn::RowNumber`] and [`VirtualColumn::RowGroupIndex`]);
    /// otherwise [`ParquetFile::scan`] returns
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    pub fn with_virtual_columns(mut self, columns: Vec<VirtualColumn>) -> Self {
        self.settings.virtual_columns = columns;
        self
    }

    /// Selects which rows or row groups to read before filters, `offset`, and
    /// `limit` are applied (default: [`Rows::all()`]).
    pub fn with_rows(mut self, rows: Rows) -> Self {
        self.settings.rows = rows;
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
    /// [`ParquetFile::scan`] with
    /// [`ParquetErrorKind::InvalidInput`](par1_format::errors::ParquetErrorKind::InvalidInput).
    /// Does not apply to a read of no columns ([`Columns::None`] without
    /// virtual columns), which yields one batch per surviving row group.
    pub fn with_batch_size(mut self, rows: usize) -> Self {
        self.settings.batch_size = rows;
        self
    }

    /// A soft limit on the decoded bytes of a batch (default: 16 MiB): wide
    /// rows and nested columns yield fewer rows per batch while still allowing
    /// at least one row (up to the 1 GiB per-row nested column limit). Passing
    /// `0` fails [`ParquetFile::scan`] with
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
    /// window. Passing `0` fails [`ParquetFile::scan`] with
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

/// Validated, file-bound reader components assembled by [`build_scan`].
pub(super) struct BuiltScan {
    pub(super) file: ParquetFile,
    pub(super) output_plan: OutputPlan,
    pub(super) exec: ExecSettings,
    pub(super) columns: Arc<[BoundColumn]>,
    pub(super) filter_plan: Option<Arc<FilterPlan>>,
    pub(super) filter_bindings: Arc<[FilterBinding]>,
    pub(super) filter_row_offsets: Box<[i64]>,
    pub(super) plan: ScanPlan,
}

/// Binds `options` to `file`, moving row-group selections into [`ScanPlan`] and
/// discarding the declarative option collections once compiled.
pub(super) fn build_scan(file: ParquetFile, options: ScanOptions) -> Result<BuiltScan> {
    ScanBuilder {
        file,
        settings: options.settings,
    }
    .build()
}

struct ScanBuilder {
    file: ParquetFile,
    settings: ScanSettings,
}

impl ScanBuilder {
    fn build(mut self) -> Result<BuiltScan> {
        let resolved;
        let projection = if matches!(self.settings.columns, Columns::All) {
            self.file.leaf_mapping().mapping()
        } else {
            resolved = self.resolve_columns()?;
            &resolved.mapping
        };
        let ir_schema: Arc<IrSchema> = VirtualColumnPlan::validate_and_extend_schema(
            projection.schema(),
            &self.settings.virtual_columns,
        )?;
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
                parquet_schema: self.file.parquet_schema(),
                mapping: self.file.leaf_mapping().mapping(),
                virtual_columns: &self.settings.virtual_columns,
                utf8_replace: self.file.schema_options().utf8_mode() == Utf8Mode::Replace,
            };
            Some(Arc::new(FilterPlan::compile(
                &ctl,
                &self.settings.filters,
                self.settings.filter_order,
            )?))
        };

        let (columns, output_columns, filter_bindings) =
            self.build_columns_and_bindings(projection, filter_plan.as_deref())?;
        let planned = self.plan()?;
        let virtual_columns = VirtualColumnPlan::build(
            &self.settings.virtual_columns,
            self.file.footer_view(),
            planned.iter().map(|p| p.row_group),
        )?;
        let filter_row_offsets =
            validate_and_build_filter_row_offsets(&self.file, filter_plan.as_deref(), &planned)?;
        let exec = ExecSettings::from_scan_settings(&self.settings);
        let budget = RowBudget {
            offset: self.settings.offset,
            limit: self.settings.limit,
        };
        let plan = ScanPlan::new(self.file.num_row_groups(), planned, budget);
        Ok(BuiltScan {
            file: self.file,
            output_plan: OutputPlan::new(ir_schema, output_columns, virtual_columns),
            exec,
            columns: columns.into(),
            filter_plan,
            filter_bindings: filter_bindings.into(),
            filter_row_offsets,
            plan,
        })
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

        let mapping = self.file.leaf_mapping().mapping();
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
                FilterProg::VirtualPred { .. }
                | FilterProg::VirtualDynamic { .. }
                | FilterProg::VirtualColumn { .. } => {
                    bindings.push(FilterBinding::Virtual);
                }
                FilterProg::Batch {
                    columns: batch_cols,
                    ..
                } => {
                    let schema = Arc::clone(batch_cols.schema());
                    let batch_proj = &batch_cols.physical.mapping;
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
        let leaves = self.file.parquet_schema().columns();
        let options = ChunkOptions {
            verify_checksums: self.settings.verify_checksums,
            utf8: self.file.schema_options().utf8_mode(),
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

    /// Consumes `self.settings.rows` into the ordered row-group plan, reading
    /// only row-group row counts from the footer (never decoding lazy column
    /// chunks).
    fn plan(&mut self) -> Result<Vec<PlannedRowGroup>> {
        let footer = self.file.footer_view();
        let num_row_groups = footer.num_row_groups();
        let rows_req = std::mem::take(&mut self.settings.rows);
        match rows_req.into_repr() {
            RowsRepr::All => Ok((0..num_row_groups)
                .enumerate()
                .map(|(plan_idx, row_group)| {
                    // Defer corrupt negative row counts to per-RG execution in
                    // `advance` so earlier valid row groups can still read.
                    let rows = usize::try_from(footer.row_group(row_group).num_rows()).unwrap_or(0);
                    PlannedRowGroup {
                        plan_idx,
                        row_group,
                        selection: RowSelection::all(rows),
                        apply_filters: true,
                        skip: None,
                    }
                })
                .collect()),
            RowsRepr::None => Ok(Vec::new()),
            RowsRepr::Range(start, end) => {
                let (spans, file_rows) = collect_rg_spans(footer)?;
                let Some(clamped) = resolve_u64_bounds(start, end, file_rows) else {
                    return Ok(Vec::new());
                };
                let mut plan = Vec::new();
                for span in spans {
                    if span.rows == 0 {
                        continue;
                    }
                    let rg_end = span.start + span.rows as u64;
                    let s = clamped.start.max(span.start);
                    let e = clamped.end.min(rg_end);
                    if s < e {
                        let local = (s - span.start) as usize..(e - span.start) as usize;
                        plan.push(PlannedRowGroup {
                            plan_idx: plan.len(),
                            row_group: span.row_group,
                            selection: RowSelection::from_range(span.rows, local),
                            apply_filters: true,
                            skip: None,
                        });
                    }
                }
                Ok(plan)
            }
            RowsRepr::Ranges(ranges) => {
                let (spans, file_rows) = collect_rg_spans(footer)?;
                let merged = merge_file_ranges(ranges, file_rows);
                if merged.is_empty() {
                    return Ok(Vec::new());
                }
                Ok(split_file_ranges_into_plan(&spans, &merged))
            }
            RowsRepr::Indices(mut indices) => {
                let (spans, file_rows) = collect_rg_spans(footer)?;
                for &idx in &indices {
                    if idx >= file_rows {
                        return Err(ParquetError::invalid_input_fmt(format_args!(
                            "Row index {idx} is out of bounds for file with {file_rows} rows"
                        )));
                    }
                }
                if indices.is_empty() {
                    return Ok(Vec::new());
                }
                indices.sort_unstable();
                indices.dedup();
                let mut plan = Vec::new();
                let mut cursor = 0usize;
                for span in spans {
                    if cursor >= indices.len() {
                        break;
                    }
                    if span.rows == 0 {
                        continue;
                    }
                    let rg_end = span.start + span.rows as u64;
                    let start_idx = cursor;
                    while cursor < indices.len() && indices[cursor] < rg_end {
                        cursor += 1;
                    }
                    if start_idx == cursor {
                        continue;
                    }
                    let sel = selection_from_sorted_local_indices(
                        span.rows,
                        indices[start_idx..cursor]
                            .iter()
                            .map(|&i| (i - span.start) as usize),
                    );
                    plan.push(PlannedRowGroup {
                        plan_idx: plan.len(),
                        row_group: span.row_group,
                        selection: sel,
                        apply_filters: true,
                        skip: None,
                    });
                }
                Ok(plan)
            }
            RowsRepr::Mask(mask) => {
                let (spans, file_rows) = collect_rg_spans(footer)?;
                if mask.len() as u64 != file_rows {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "File row mask has {} rows, expected {file_rows}",
                        mask.len()
                    )));
                }
                let mut plan = Vec::new();
                for span in spans {
                    if span.rows == 0 {
                        continue;
                    }
                    let start_usize = usize::try_from(span.start).map_err(|_| {
                        ParquetError::general_fmt(format_args!(
                            "Row group {} starts at row {}, exceeding usize",
                            span.row_group, span.start
                        ))
                    })?;
                    let rg_mask = mask.slice(start_usize, span.rows)?;
                    let sel = RowSelection::from_bit_buf(rg_mask);
                    if sel.any_selected_in(0..span.rows) {
                        plan.push(PlannedRowGroup {
                            plan_idx: plan.len(),
                            row_group: span.row_group,
                            selection: sel,
                            apply_filters: true,
                            skip: None,
                        });
                    }
                }
                Ok(plan)
            }
            RowsRepr::ExcludeRanges(ranges) => {
                let (spans, file_rows) = collect_rg_spans(footer)?;
                if file_rows == 0 {
                    return Ok(Vec::new());
                }
                let surviving = complement_ranges(ranges, 0u64, file_rows);
                if surviving.is_empty() {
                    return Ok(Vec::new());
                }
                if surviving.len() == 1 && surviving[0] == (0..file_rows) {
                    return Ok(plan_all_non_empty_spans(&spans));
                }
                Ok(split_file_ranges_into_plan(&spans, &surviving))
            }
            RowsRepr::ExcludeIndices(mut indices) => {
                let (spans, file_rows) = collect_rg_spans(footer)?;
                for &idx in &indices {
                    if idx >= file_rows {
                        return Err(ParquetError::invalid_input_fmt(format_args!(
                            "Row index {idx} is out of bounds for file with {file_rows} rows"
                        )));
                    }
                }
                if indices.is_empty() {
                    return Ok(plan_all_non_empty_spans(&spans));
                }
                indices.sort_unstable();
                indices.dedup();
                let mut plan = Vec::new();
                let mut cursor = 0usize;
                for span in spans {
                    if span.rows == 0 {
                        continue;
                    }
                    let rg_end = span.start + span.rows as u64;
                    let start_idx = cursor;
                    while cursor < indices.len() && indices[cursor] < rg_end {
                        cursor += 1;
                    }
                    let excluded_count = cursor - start_idx;
                    if excluded_count == 0 {
                        plan.push(PlannedRowGroup {
                            plan_idx: plan.len(),
                            row_group: span.row_group,
                            selection: RowSelection::all(span.rows),
                            apply_filters: true,
                            skip: None,
                        });
                        continue;
                    }
                    if excluded_count == span.rows {
                        continue;
                    }
                    let sel = RowSelection::from_excluded_sorted_indices(
                        span.rows,
                        indices[start_idx..cursor]
                            .iter()
                            .map(|&i| (i - span.start) as usize),
                    );
                    plan.push(PlannedRowGroup {
                        plan_idx: plan.len(),
                        row_group: span.row_group,
                        selection: sel,
                        apply_filters: true,
                        skip: None,
                    });
                }
                Ok(plan)
            }
            RowsRepr::ExcludeMask(mask) => {
                let (spans, file_rows) = collect_rg_spans(footer)?;
                if mask.len() as u64 != file_rows {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "File row exclusion mask has {} rows, expected {file_rows}",
                        mask.len()
                    )));
                }
                if let Some(excluded) = mask.known_set_count() {
                    if excluded == 0 {
                        return Ok(plan_all_non_empty_spans(&spans));
                    }
                    if excluded == mask.len() {
                        return Ok(Vec::new());
                    }
                }
                let mut plan = Vec::new();
                for span in spans {
                    if span.rows == 0 {
                        continue;
                    }
                    let start_usize = usize::try_from(span.start).map_err(|_| {
                        ParquetError::general_fmt(format_args!(
                            "Row group {} starts at row {}, exceeding usize",
                            span.row_group, span.start
                        ))
                    })?;
                    let rg_mask = mask.slice(start_usize, span.rows)?;
                    let sel = RowSelection::from_excluded_bit_buf(&rg_mask);
                    if !sel.selects_none() {
                        plan.push(PlannedRowGroup {
                            plan_idx: plan.len(),
                            row_group: span.row_group,
                            selection: sel,
                            apply_filters: true,
                            skip: None,
                        });
                    }
                }
                Ok(plan)
            }
            RowsRepr::RowGroups(row_groups) => {
                let mut plan = Vec::with_capacity(row_groups.len());
                for (plan_idx, row_group) in row_groups.into_iter().enumerate() {
                    let Some(rg) = footer.get_row_group(row_group) else {
                        return Err(ParquetError::invalid_input_fmt(format_args!(
                            "The file has {num_row_groups} row groups, no row group {row_group}"
                        )));
                    };
                    let rows = usize::try_from(rg.num_rows()).unwrap_or(0);
                    plan.push(PlannedRowGroup {
                        plan_idx,
                        row_group,
                        selection: RowSelection::all(rows),
                        apply_filters: true,
                        skip: None,
                    });
                }
                Ok(plan)
            }
            RowsRepr::Entries(entries) => {
                let mut plan = Vec::with_capacity(entries.len());
                for (plan_idx, entry) in entries.into_iter().enumerate() {
                    let row_group = entry.row_group;
                    let Some(rg) = footer.get_row_group(row_group) else {
                        return Err(ParquetError::invalid_input_fmt(format_args!(
                            "The file has {num_row_groups} row groups, no row group {row_group}"
                        )));
                    };
                    let (selection, skip) = match entry.rows.into_repr() {
                        GroupRowsRepr::All => {
                            let rows = usize::try_from(rg.num_rows()).unwrap_or(0);
                            (RowSelection::all(rows), None)
                        }
                        other => {
                            let rows = rg_row_count(row_group, rg.num_rows())?;
                            let sel = bind_group_rows(row_group, rows, other)?;
                            let skip =
                                (sel.selects_none() && rows > 0).then_some(SkipReason::Empty);
                            (sel, skip)
                        }
                    };
                    plan.push(PlannedRowGroup {
                        plan_idx,
                        row_group,
                        selection,
                        apply_filters: entry.apply_filters,
                        skip,
                    });
                }
                Ok(plan)
            }
        }
    }

    /// The column selection resolved against the metadata's mapped schema (see
    /// [`resolve_columns`]).
    fn resolve_columns(&self) -> Result<ResolvedColumns> {
        resolve_columns(self.file.leaf_mapping().mapping(), &self.settings.columns)
    }
}

fn rg_row_count(row_group: usize, raw: i64) -> Result<usize> {
    usize::try_from(raw).map_err(|_| {
        ParquetError::general_fmt(format_args!("Row group {row_group} has {raw} rows"))
    })
}

/// Validates upfront file-global coordinate bounds for virtual-column filters
/// across `planned`, reusing `ParquetFooter::row_index_offsets()` whenever the
/// whole file fits in `i64` and falling back to a prefix table `0..=max_rg`
/// only when an unplanned trailing row group causes whole-file caching to fail.
fn validate_and_build_filter_row_offsets(
    file: &ParquetFile,
    filter_plan: Option<&FilterPlan>,
    planned: &[PlannedRowGroup],
) -> Result<Box<[i64]>> {
    let Some(plan) = filter_plan else {
        return Ok(Box::new([]));
    };
    if !plan.has_row_group_index_filters() && !plan.has_row_number_filters() {
        return Ok(Box::new([]));
    }

    let footer = file.footer_view();
    let mut max_rg: Option<usize> = None;
    let mut max_nonempty_planned_rg: Option<usize> = None;
    for entry in planned {
        let rg_idx = entry.row_group;
        if plan.has_row_group_index_filters() && i64::try_from(rg_idx).is_err() {
            return Err(ParquetError::general_fmt(format_args!(
                "Row group index {rg_idx} exceeds i64::MAX for virtual RowGroupIndex filter"
            )));
        }
        if plan.has_row_number_filters() {
            max_rg = Some(max_rg.map_or(rg_idx, |cur| cur.max(rg_idx)));
            if footer
                .get_row_group(rg_idx)
                .is_some_and(|rg| rg.num_rows() > 0)
            {
                max_nonempty_planned_rg =
                    Some(max_nonempty_planned_rg.map_or(rg_idx, |cur| cur.max(rg_idx)));
            }
        }
    }

    let Some(max_offset) = plan.max_virtual_row_number_offset() else {
        return Ok(Box::new([]));
    };
    let Some(max_rg) = max_rg else {
        return Ok(Box::new([]));
    };

    let check_bounds = |check_rg: usize, file_row_offset: i64| -> Result<()> {
        let rg_rows = footer.row_group(check_rg).num_rows();
        let ok = rg_rows > 0
            && max_offset
                .checked_add(file_row_offset)
                .and_then(|start| start.checked_add(rg_rows - 1))
                .is_some();
        if !ok {
            return Err(ParquetError::general_fmt(format_args!(
                "Row group {check_rg} row numbers exceed i64::MAX for virtual RowNumber filter"
            )));
        }
        Ok(())
    };

    if let Ok(cached) = file.footer().row_index_offsets() {
        if let Some(check_rg) = max_nonempty_planned_rg {
            check_bounds(check_rg, cached[check_rg])?;
        }
        return Ok(Box::new([]));
    }

    let mut offsets = Vec::with_capacity(max_rg + 1);
    let mut acc: u64 = 0;
    for rg_idx in 0..=max_rg {
        let Some(rg) = footer.get_row_group(rg_idx) else {
            return Err(ParquetError::general_fmt(format_args!(
                "The file has {} row groups, no row group {rg_idx}",
                footer.num_row_groups()
            )));
        };
        let rg_rows = rg.num_rows();
        let rows_u64 = u64::try_from(rg_rows).map_err(|_| {
            ParquetError::general_fmt(format_args!("Row group {rg_idx} has {rg_rows} rows"))
        })?;
        let file_offset = i64::try_from(acc).map_err(|_| {
            ParquetError::general_fmt(format_args!(
                "Row group {rg_idx} starting row offset {acc} exceeds i64::MAX for virtual \
                 RowNumber filter"
            ))
        })?;
        offsets.push(file_offset);
        acc = acc.saturating_add(rows_u64);
    }

    if let Some(check_rg) = max_nonempty_planned_rg {
        check_bounds(check_rg, offsets[check_rg])?;
    }
    Ok(offsets.into_boxed_slice())
}

#[derive(Clone, Copy)]
struct RgSpan {
    row_group: usize,
    start: u64,
    rows: usize,
}

/// Collects per-row-group file spans and total `file_rows` from footer metadata
/// alone without touching lazy column chunks.
fn collect_rg_spans(footer: FooterView<'_>) -> Result<(Vec<RgSpan>, u64)> {
    let num_rgs = footer.num_row_groups();
    let mut spans = Vec::with_capacity(num_rgs);
    let mut file_rows = 0u64;
    for row_group in 0..num_rgs {
        let rows = rg_row_count(row_group, footer.row_group(row_group).num_rows())?;
        let rows_u64 = u64::try_from(rows).map_err(|_| {
            ParquetError::general_fmt(format_args!(
                "Row group {row_group} row count {rows} overflows u64"
            ))
        })?;
        let end = file_rows
            .checked_add(rows_u64)
            .ok_or_else(|| ParquetError::general("Total file row count overflows u64"))?;
        spans.push(RgSpan {
            row_group,
            start: file_rows,
            rows,
        });
        file_rows = end;
    }
    Ok((spans, file_rows))
}

fn resolve_u64_bounds(start: Bound<u64>, end: Bound<u64>, total: u64) -> Option<Range<u64>> {
    let s = match start {
        Bound::Included(v) => v,
        Bound::Excluded(v) => v.checked_add(1)?,
        Bound::Unbounded => 0,
    };
    let e = match end {
        Bound::Included(v) => {
            if v >= total {
                total
            } else {
                v + 1
            }
        }
        Bound::Excluded(v) => v.min(total),
        Bound::Unbounded => total,
    };
    (s < e).then_some(s..e)
}

fn resolve_usize_bounds(
    start: Bound<usize>,
    end: Bound<usize>,
    total: usize,
) -> Option<Range<usize>> {
    let s = match start {
        Bound::Included(v) => v,
        Bound::Excluded(v) => v.checked_add(1)?,
        Bound::Unbounded => 0,
    };
    let e = match end {
        Bound::Included(v) => {
            if v >= total {
                total
            } else {
                v + 1
            }
        }
        Bound::Excluded(v) => v.min(total),
        Bound::Unbounded => total,
    };
    (s < e).then_some(s..e)
}

fn merge_file_ranges(ranges: Vec<Range<u64>>, file_rows: u64) -> Vec<Range<u64>> {
    let mut clamped: Vec<Range<u64>> = ranges
        .into_iter()
        .map(|r| r.start..r.end.min(file_rows))
        .filter(|r| r.start < r.end)
        .collect();
    if clamped.len() <= 1 {
        return clamped;
    }
    clamped.sort_unstable_by_key(|r| r.start);
    let mut merged: Vec<Range<u64>> = Vec::with_capacity(clamped.len());
    for r in clamped {
        if let Some(last) = merged.last_mut()
            && r.start <= last.end
        {
            last.end = last.end.max(r.end);
        } else {
            merged.push(r);
        }
    }
    merged
}

fn plan_all_non_empty_spans(spans: &[RgSpan]) -> Vec<PlannedRowGroup> {
    let mut plan = Vec::with_capacity(spans.len());
    for &span in spans {
        if span.rows == 0 {
            continue;
        }
        plan.push(PlannedRowGroup {
            plan_idx: plan.len(),
            row_group: span.row_group,
            selection: RowSelection::all(span.rows),
            apply_filters: true,
            skip: None,
        });
    }
    plan
}

fn split_file_ranges_into_plan(spans: &[RgSpan], merged: &[Range<u64>]) -> Vec<PlannedRowGroup> {
    let mut plan = Vec::new();
    let mut ri = 0usize;
    for &span in spans {
        if ri >= merged.len() {
            break;
        }
        if span.rows == 0 {
            continue;
        }
        let rg_end = span.start + span.rows as u64;
        while ri < merged.len() && merged[ri].end <= span.start {
            ri += 1;
        }
        if ri >= merged.len() {
            break;
        }
        if merged[ri].start <= span.start && merged[ri].end >= rg_end {
            plan.push(PlannedRowGroup {
                plan_idx: plan.len(),
                row_group: span.row_group,
                selection: RowSelection::all(span.rows),
                apply_filters: true,
                skip: None,
            });
            if merged[ri].end == rg_end {
                ri += 1;
            }
            continue;
        }
        let mut local = Vec::new();
        let mut cur = ri;
        while cur < merged.len() && merged[cur].start < rg_end {
            let s = (merged[cur].start.max(span.start) - span.start) as usize;
            let e = (merged[cur].end.min(rg_end) - span.start) as usize;
            if s < e {
                local.push(s..e);
            }
            if merged[cur].end <= rg_end {
                cur += 1;
            } else {
                break;
            }
        }
        ri = cur;
        if !local.is_empty() {
            plan.push(PlannedRowGroup {
                plan_idx: plan.len(),
                row_group: span.row_group,
                selection: RowSelection::from_normalized_ranges(span.rows, local),
                apply_filters: true,
                skip: None,
            });
        }
    }
    plan
}

/// Coalesces strictly ascending RG-local indices into a `RowSelection`.
fn selection_from_sorted_local_indices(
    rg_rows: usize,
    indices: impl Iterator<Item = usize>,
) -> RowSelection {
    RowSelection::from_sorted_indices(rg_rows, indices)
}

/// Streaming implementation of [`selection_from_sorted_local_indices`] that
/// also returns the peak temporary `Vec<Range<usize>>` capacity for tests.
#[cfg(test)]
pub(super) fn selection_from_sorted_local_indices_with_cap(
    rg_rows: usize,
    indices: impl Iterator<Item = usize>,
) -> (RowSelection, usize) {
    RowSelection::from_sorted_indices_with_cap(rg_rows, indices)
}

/// Streaming implementation of excluded-index complement that also returns the
/// peak temporary `Vec<Range<usize>>` capacity for tests.
#[cfg(test)]
pub(super) fn selection_from_excluded_sorted_local_indices_with_cap(
    rg_rows: usize,
    excluded: impl Iterator<Item = usize>,
) -> (RowSelection, usize) {
    RowSelection::from_excluded_sorted_indices_with_cap(rg_rows, excluded)
}

fn bind_group_rows(row_group: usize, rg_rows: usize, repr: GroupRowsRepr) -> Result<RowSelection> {
    match repr {
        GroupRowsRepr::All => Ok(RowSelection::all(rg_rows)),
        GroupRowsRepr::None => Ok(RowSelection::none(rg_rows)),
        GroupRowsRepr::Range(s, e) => Ok(resolve_usize_bounds(s, e, rg_rows).map_or_else(
            || RowSelection::none(rg_rows),
            |r| RowSelection::from_range(rg_rows, r),
        )),
        GroupRowsRepr::Ranges(ranges) => Ok(RowSelection::from_ranges(rg_rows, ranges)),
        GroupRowsRepr::Indices(mut indices) => {
            for &idx in &indices {
                if idx >= rg_rows {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Row index {idx} is out of bounds for row group {row_group} with \
                         {rg_rows} rows"
                    )));
                }
            }
            if indices.is_empty() {
                return Ok(RowSelection::none(rg_rows));
            }
            indices.sort_unstable();
            indices.dedup();
            Ok(selection_from_sorted_local_indices(
                rg_rows,
                indices.into_iter(),
            ))
        }
        GroupRowsRepr::Mask(mask) => {
            if mask.len() != rg_rows {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Row mask for row group {row_group} has {} rows, expected {rg_rows}",
                    mask.len()
                )));
            }
            Ok(RowSelection::from_bit_buf(mask))
        }
        GroupRowsRepr::ExcludeRanges(ranges) => {
            Ok(RowSelection::from_excluded_ranges(rg_rows, ranges))
        }
        GroupRowsRepr::ExcludeIndices(mut indices) => {
            for &idx in &indices {
                if idx >= rg_rows {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "Row index {idx} is out of bounds for row group {row_group} with \
                         {rg_rows} rows"
                    )));
                }
            }
            if indices.is_empty() {
                return Ok(RowSelection::all(rg_rows));
            }
            indices.sort_unstable();
            indices.dedup();
            if indices.len() == rg_rows {
                return Ok(RowSelection::none(rg_rows));
            }
            Ok(RowSelection::from_excluded_sorted_indices(
                rg_rows,
                indices.into_iter(),
            ))
        }
        GroupRowsRepr::ExcludeMask(mask) => {
            if mask.len() != rg_rows {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "Row exclusion mask for row group {row_group} has {} rows, expected {rg_rows}",
                    mask.len()
                )));
            }
            Ok(RowSelection::from_excluded_bit_buf(&mask))
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file::ParquetFile;
    use crate::filter::{ColumnSelector, Filter, Predicate, ScalarValue};
    use crate::settings::OpenOptions;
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
        let meta = ParquetFile::open(&file, OpenOptions::default()).unwrap();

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
            file: meta,
            settings: options.settings,
        };

        let proj = builder.resolve_columns().unwrap();
        let ctl = CompileCtl {
            parquet_schema: builder.file.parquet_schema(),
            mapping: builder.file.leaf_mapping().mapping(),
            virtual_columns: &builder.settings.virtual_columns,
            utf8_replace: builder.file.schema_options().utf8_mode() == Utf8Mode::Replace,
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
