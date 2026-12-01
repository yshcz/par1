//! Read configuration and construction: [`FileDecoderBuilder`] resolves projections,
//! validates column decoders, compiles filters, builds row-group plans, and
//! produces either a [`FileDecoder`] (for custom or async drivers) or a
//! synchronous [`ParquetReader`].

use std::sync::Arc;

use bytes::Bytes;
use par1_arrow::schema::{ParquetField, ParquetFieldKind};
use par1_format::errors::{ParquetError, Result};
use par1_format::types::CompressionCodec;

use super::ParquetReader;
use crate::column::{ChunkMeta, ChunkOptions, ColumnChunkDecoder, LeafDecoder};
use crate::decoder::{
    ColumnRole, DecodeColumn, DecodeLeaf, FileDecoder, FilterBinding, PlanEntry, ReadSettings,
    SkipReason,
};
use crate::filter::compile::{CompileContext, CompiledFilter, CompiledFilters};
use crate::filter::{Filter, FilterOrder};
use crate::io::{IoHints, ReadAt};
use crate::metadata::{ReaderMetadata, Utf8Mode};
use crate::nested::NestedField;
use crate::nyi;
use crate::settings::{
    FetchPolicy, Projection, PruningOptions, ResolvedProjection, RowGroupSpec, VirtualColumn,
    resolve_projection,
};

/// The settings of one read over a [`ReaderMetadata`], and the builder of
/// its [`FileDecoder`] or [`ParquetReader`].
///
/// A setting given twice keeps the last value, except filters, which add up
/// (all of them must pass).
#[derive(Debug, Clone)]
pub struct FileDecoderBuilder {
    metadata: ReaderMetadata,
    settings: ReadSettings,
}

impl FileDecoderBuilder {
    /// A read of every column and row of the file of `metadata`.
    pub fn new(metadata: ReaderMetadata) -> Self {
        Self {
            metadata,
            settings: ReadSettings::default(),
        }
    }

    /// Decodes the columns of `projection` (default: all).
    pub fn with_projection(mut self, projection: Projection) -> Self {
        self.settings.projection = projection;
        self
    }

    /// Appends `columns`, made up by the reader, after the file's columns.
    ///
    /// Not built yet: any column makes the build return
    /// [`ParquetError::NYI`].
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
    pub fn with_filter(mut self, filter: Filter) -> Self {
        self.settings.filters.push(filter);
        self
    }

    /// Adds filters; a row is returned if it passes every filter.
    pub fn with_filters(mut self, filters: impl IntoIterator<Item = Filter>) -> Self {
        self.settings.filters.extend(filters);
        self
    }

    /// The order the filters are evaluated in (default:
    /// [`FilterOrder::Adaptive`]).
    pub fn with_filter_order(mut self, order: FilterOrder) -> Self {
        self.settings.filter_order = order;
        self
    }

    /// The pruning steps the reader runs (default: [`PruningOptions::ALL`]).
    pub fn with_pruning(mut self, pruning: PruningOptions) -> Self {
        self.settings.pruning = pruning;
        self
    }

    /// The most rows per batch (default: 8192). It does not apply to a
    /// read of no columns ([`Projection::None`]), which yields one batch
    /// per row group.
    pub fn with_batch_size(mut self, rows: usize) -> Self {
        self.settings.batch_size = rows;
        self
    }

    /// A soft limit on the bytes of a batch: wide rows get fewer rows per
    /// batch.
    ///
    /// Not built yet: a value other than 16 MiB makes the build return
    /// [`ParquetError::NYI`], and no byte limit is applied (batches are cut
    /// by [`Self::with_batch_size`] only).
    pub fn with_batch_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.batch_bytes = max_bytes;
        self
    }

    /// The bytes of the row windows the filters run on.
    ///
    /// Not built yet: a value other than 16 MiB makes the build return
    /// [`ParquetError::NYI`].
    pub fn with_window_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.window_bytes = max_bytes;
        self
    }

    /// When row group bytes are fetched (default: [`FetchPolicy::Adaptive`]).
    ///
    /// Every row group is fetched whole for now:
    /// [`FetchPolicy::FilterFirst`] is not built yet and makes the build
    /// return [`ParquetError::NYI`].
    pub fn with_fetch_policy(mut self, policy: FetchPolicy) -> Self {
        self.settings.fetch_policy = policy;
        self
    }

    /// The bytes the reader may hold ahead of the decoding, buffered or in
    /// flight, before it declines prefetches.
    ///
    /// Not built yet (the decoder makes no prefetches): a value other than
    /// 64 MiB makes the build return [`ParquetError::NYI`].
    pub fn with_prefetch_bytes(mut self, max_bytes: u64) -> Self {
        self.settings.prefetch_bytes = max_bytes;
        self
    }

    /// Overrides the source's [`ReadAt::hints`] for this read.
    pub fn with_io_hints(mut self, hints: IoHints) -> Self {
        self.settings.io_hints = Some(hints);
        self
    }

    /// Verifies the CRC-32 of the pages that have one (default: `false`); a
    /// mismatch is [`ParquetError::ChecksumMismatch`].
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.settings.verify_checksums = verify;
        self
    }

    /// The limit on the estimated bytes of one row of the nested columns
    /// ([`ChunkOptions::max_row_bytes`]), for tests until the builder has
    /// it.
    #[cfg(test)]
    pub(crate) fn with_max_row_bytes(mut self, max_bytes: usize) -> Self {
        self.settings.max_row_bytes = max_bytes;
        self
    }

    /// Builds the decoder of the read.
    ///
    /// Fails on a setting that does not fit the file: a column that does
    /// not exist, a row group that does not exist, a selection whose length
    /// is not its row group's, an invalid filter target or scalar, or a batch
    /// size of 0 ([`ParquetError::InvalidInput`]).
    ///
    /// Returns [`ParquetError::NYI`], naming it, for what is not built yet:
    /// a projected or filter column that the reader cannot decode into its
    /// Arrow type yet (levels deeper than 255), and any of these settings when
    /// it is not the default: virtual columns, a batch byte limit, row
    /// windows, [`FetchPolicy::FilterFirst`], the prefetch byte limit.
    pub fn build(self) -> Result<FileDecoder> {
        let projection = self.resolve_projection()?;
        self.check_supported()?;
        if self.settings.batch_size == 0 {
            return Err(ParquetError::InvalidInput(
                "The batch size must be at least 1 row".to_string(),
            ));
        }

        let compiled_filters = if self.settings.filters.is_empty() {
            None
        } else {
            let ctx = CompileContext {
                parquet_schema: self.metadata.parquet_schema(),
                arrow_mapping: self.metadata.leaf_mapping().arrow_mapping(),
                utf8_replace: self.metadata.schema_options().utf8_mode == Utf8Mode::Replace,
            };
            Some(Arc::new(CompiledFilters::compile(
                &ctx,
                &self.settings.filters,
                self.settings.filter_order,
            )?))
        };

        let (columns, output_columns, filter_bindings) =
            self.build_columns_and_bindings(&projection, compiled_filters.as_deref())?;
        let plan = self.plan()?;
        Ok(FileDecoder::new(
            self.metadata,
            Arc::clone(projection.schema()),
            self.settings,
            columns.into(),
            output_columns,
            compiled_filters,
            filter_bindings.into(),
            plan,
        ))
    }

    /// Fails with [`ParquetError::NYI`] on a setting not built yet.
    fn check_supported(&self) -> Result<()> {
        let s = &self.settings;
        let default = ReadSettings::default();
        if !s.virtual_columns.is_empty() {
            return nyi("Virtual columns (FileDecoderBuilder::with_virtual_columns)");
        }
        if s.batch_bytes != default.batch_bytes {
            return nyi("A batch byte limit (FileDecoderBuilder::with_batch_bytes)");
        }
        if s.window_bytes != default.window_bytes {
            return nyi("Row windows (FileDecoderBuilder::with_window_bytes)");
        }
        if s.fetch_policy == FetchPolicy::FilterFirst {
            return nyi("FetchPolicy::FilterFirst (FileDecoderBuilder::with_fetch_policy)");
        }
        if s.prefetch_bytes != default.prefetch_bytes {
            return nyi("Prefetching (FileDecoderBuilder::with_prefetch_bytes)");
        }
        Ok(())
    }

    /// Builds the unified column list (`0..output_columns` output,
    /// `output_columns..` filter-only), assigns [`ColumnRole`]s, and creates
    /// one [`FilterBinding`] per compiled filter.
    fn build_columns_and_bindings(
        &self,
        projection: &ResolvedProjection,
        compiled_filters: Option<&CompiledFilters>,
    ) -> Result<(Vec<DecodeColumn>, usize, Vec<FilterBinding>)> {
        let mut columns = Vec::with_capacity(projection.fields().len());
        let mut col_fields: Vec<ParquetField> = Vec::with_capacity(projection.fields().len());
        for field in projection.fields() {
            columns.push(self.decode_column(field, ColumnRole::OutputOnly)?);
            col_fields.push(field.clone());
        }
        let output_columns = columns.len();

        let Some(compiled) = compiled_filters else {
            return Ok((columns, output_columns, Vec::new()));
        };

        let arrow_mapping = self.metadata.leaf_mapping().arrow_mapping();
        let mut bindings = Vec::with_capacity(compiled.filters().len());

        for cf in compiled.filters() {
            match cf {
                CompiledFilter::Column { compiled: pred, .. } => {
                    let binding = self.bind_single_leaf(
                        pred.target.leaf,
                        arrow_mapping,
                        &mut columns,
                        &mut col_fields,
                    )?;
                    bindings.push(binding);
                }
                CompiledFilter::ColumnEval { target, .. }
                | CompiledFilter::DynamicColumn { target, .. } => {
                    let binding = self.bind_single_leaf(
                        target.leaf,
                        arrow_mapping,
                        &mut columns,
                        &mut col_fields,
                    )?;
                    bindings.push(binding);
                }
                CompiledFilter::Batch {
                    projection: batch_proj,
                    ..
                } => {
                    let mut col_indices = Vec::with_capacity(batch_proj.fields().len());
                    for bf in batch_proj.fields() {
                        let bf_leaves = collect_field_leaves(bf);
                        let existing = col_fields.iter().position(|ef| {
                            ef.field() == bf.field() && collect_field_leaves(ef) == bf_leaves
                        });
                        let col_idx = match existing {
                            Some(idx) => {
                                if columns[idx].role == ColumnRole::OutputOnly {
                                    columns[idx].role = ColumnRole::FilterAndOutput;
                                }
                                idx
                            }
                            None => {
                                let idx = columns.len();
                                columns.push(self.decode_column(bf, ColumnRole::FilterOnly)?);
                                col_fields.push(bf.clone());
                                idx
                            }
                        };
                        col_indices.push(col_idx);
                    }
                    bindings.push(FilterBinding::Batch {
                        schema: Arc::clone(batch_proj.schema()),
                        col_indices,
                    });
                }
            }
        }

        Ok((columns, output_columns, bindings))
    }

    /// Finds an existing [`DecodeColumn`] that already contains `target_leaf`
    /// (flat or nested inside `Struct` ancestors), or appends a minimal
    /// `FilterOnly` [`DecodeColumn`] for `target_leaf`.
    fn bind_single_leaf(
        &self,
        target_leaf: usize,
        arrow_mapping: &par1_arrow::schema::ArrowSchemaMapping,
        columns: &mut Vec<DecodeColumn>,
        col_fields: &mut Vec<ParquetField>,
    ) -> Result<FilterBinding> {
        for (idx, field) in col_fields.iter().enumerate() {
            let mut path = Vec::new();
            if find_struct_leaf_path(field, target_leaf, &mut path) {
                if columns[idx].role == ColumnRole::OutputOnly {
                    columns[idx].role = ColumnRole::FilterAndOutput;
                }
                return Ok(FilterBinding::Single {
                    col_idx: idx,
                    struct_path: path,
                });
            }
        }

        let min_proj = resolve_projection(arrow_mapping, &Projection::Leaves(vec![target_leaf]))?;
        let min_field = min_proj.fields().first().ok_or_else(|| {
            ParquetError::InvalidInput(format!(
                "Leaf column {target_leaf} has no readable Arrow field"
            ))
        })?;
        let mut path = Vec::new();
        if !find_struct_leaf_path(min_field, target_leaf, &mut path) {
            return Err(ParquetError::InvalidInput(format!(
                "Leaf column {target_leaf} is not a flat or struct-nested primitive column"
            )));
        }
        let col_idx = columns.len();
        columns.push(self.decode_column(min_field, ColumnRole::FilterOnly)?);
        col_fields.push(min_field.clone());
        Ok(FilterBinding::Single {
            col_idx,
            struct_path: path,
        })
    }

    /// Builds and probes a [`DecodeColumn`] for `field` (checking that the
    /// reader can decode every leaf into its target Arrow type).
    fn decode_column(&self, field: &ParquetField, role: ColumnRole) -> Result<DecodeColumn> {
        let leaves = self.metadata.parquet_schema().columns();
        let options = ChunkOptions {
            verify_checksums: self.settings.verify_checksums,
            utf8: self.metadata.schema_options().utf8_mode,
            ..ChunkOptions::default()
        };
        // A reader of no bytes: making it checks the column and its type.
        let probe = ChunkMeta {
            codec: CompressionCodec::UNCOMPRESSED,
            num_values: 0,
            num_rows: 0,
            file_offset: 0,
        };
        let descriptor = |leaf: usize, name: &str| {
            leaves.get(leaf).cloned().ok_or_else(|| {
                ParquetError::General(format!(
                    "The field {name:?} maps to leaf {leaf}, which the schema does not have"
                ))
            })
        };
        let name = field.field().name();
        let named = |e| match e {
            ParquetError::NYI(m) => ParquetError::NYI(format!("{m} (column {name:?})")),
            e => e,
        };
        if let ParquetFieldKind::Primitive { leaf } = field.kind()
            && field.rep_level() == 0
            && field.def_level() <= 1
        {
            let descriptor = descriptor(*leaf, name)?;
            ColumnChunkDecoder::try_new(
                Bytes::new(),
                &descriptor,
                &probe,
                field.data_type(),
                &options,
            )
            .map_err(named)?;
            let mut col = DecodeColumn::flat(*leaf, descriptor, field.data_type().clone());
            col.role = role;
            return Ok(col);
        }

        let nested = NestedField::new(field).map_err(named)?;
        let mut decode_leaves = Vec::with_capacity(nested.leaves.len());
        for leaf in &nested.leaves {
            let descriptor = descriptor(leaf.column, name)?;
            LeafDecoder::try_new(
                Bytes::new(),
                &descriptor,
                &probe,
                &leaf.data_type,
                &options,
                leaf.shape.clone(),
            )
            .map_err(named)?;
            decode_leaves.push(DecodeLeaf {
                leaf: leaf.column,
                descriptor,
            });
        }
        Ok(DecodeColumn {
            leaves: decode_leaves,
            data_type: field.data_type().clone(),
            nested: Some(Arc::new(nested)),
            role,
        })
    }

    /// The row groups to read, in order, with those known to produce
    /// nothing already marked.
    fn plan(&self) -> Result<Vec<PlanEntry>> {
        let row_groups = &self.metadata.parquet_metadata().row_groups;
        let Some(specs) = &self.settings.row_groups else {
            return Ok((0..row_groups.len())
                .enumerate()
                .map(|(plan_idx, row_group)| PlanEntry {
                    plan_idx,
                    row_group,
                    selection: None,
                    apply_filters: true,
                    skip: None,
                })
                .collect());
        };
        let mut plan = Vec::with_capacity(specs.len());
        for (plan_idx, spec) in specs.iter().enumerate() {
            let row_group = spec.row_group;
            let Some(rg) = row_groups.get(row_group) else {
                return Err(ParquetError::InvalidInput(format!(
                    "The file has {} row groups, no row group {row_group}",
                    row_groups.len()
                )));
            };
            let mut skip = None;
            let mut selection = None;
            if let Some(sel) = &spec.selection {
                let rows = usize::try_from(rg.num_rows).map_err(|_| {
                    ParquetError::General(format!("Row group {row_group} has {} rows", rg.num_rows))
                })?;
                if sel.total_rows() != rows {
                    return Err(ParquetError::InvalidInput(format!(
                        "The selection of row group {row_group} is of {} rows, the row group has \
                         {rows}",
                        sel.total_rows()
                    )));
                }
                if sel.selects_none() && rows > 0 {
                    skip = Some(SkipReason::Empty);
                } else if !sel.selects_all() {
                    selection = Some(sel.clone());
                }
            }
            plan.push(PlanEntry {
                plan_idx,
                row_group,
                selection,
                apply_filters: spec.apply_filters,
                skip,
            });
        }
        Ok(plan)
    }

    /// The projection resolved against the metadata's Arrow schema (see
    /// [`resolve_projection`]).
    pub(crate) fn resolve_projection(&self) -> Result<ResolvedProjection> {
        resolve_projection(
            self.metadata.leaf_mapping().arrow_mapping(),
            &self.settings.projection,
        )
    }

    /// Builds a reader of the read over `source`, with the errors of
    /// [`Self::build`].
    pub fn build_reader<R: ReadAt>(self, source: R) -> Result<ParquetReader<R>> {
        Ok(ParquetReader::from_decoder(source, self.build()?))
    }
}

/// Walks `field` through `Struct` ancestors only, recording the child index
/// path to `target_leaf` if found.
fn find_struct_leaf_path(field: &ParquetField, target_leaf: usize, path: &mut Vec<usize>) -> bool {
    match field.kind() {
        ParquetFieldKind::Primitive { leaf } => *leaf == target_leaf,
        ParquetFieldKind::Struct { children } => {
            for (idx, child) in children.iter().enumerate() {
                path.push(idx);
                if find_struct_leaf_path(child, target_leaf, path) {
                    return true;
                }
                path.pop();
            }
            false
        }
        _ => false,
    }
}

/// Collects all Parquet leaf indices under `field` in schema order.
fn collect_field_leaves(field: &ParquetField) -> Vec<usize> {
    let mut leaves = Vec::new();
    collect_leaves_rec(field, &mut leaves);
    leaves
}

fn collect_leaves_rec(field: &ParquetField, out: &mut Vec<usize>) {
    match field.kind() {
        ParquetFieldKind::Primitive { leaf } => out.push(*leaf),
        ParquetFieldKind::Struct { children } => {
            for child in children {
                collect_leaves_rec(child, out);
            }
        }
        ParquetFieldKind::List { element } => {
            collect_leaves_rec(element, out);
        }
        ParquetFieldKind::Map { key, value } => {
            collect_leaves_rec(key, out);
            collect_leaves_rec(value, out);
        }
    }
}

impl FileDecoder {
    /// A builder of a read over `metadata`; the same as [`FileDecoderBuilder::new`].
    pub fn builder(metadata: ReaderMetadata) -> FileDecoderBuilder {
        FileDecoderBuilder::new(metadata)
    }
}
