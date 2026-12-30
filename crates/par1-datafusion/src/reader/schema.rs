//! Per-file schema adaptation for predicates and projected output batches.
//!
//! Bridges DataFusion's [`PhysicalExprAdapterFactory`] to `par1` reads so that
//! partition columns are substituted with per-file literals first, expressions
//! are rewritten against each file's physical Arrow schema, `par1` projects
//! only the physical columns present in that file, and missing columns, type
//! casts, or partition columns are synthesized in the output batch.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use arrow_array::{RecordBatch, RecordBatchOptions};
use arrow_schema::{DataType, FieldRef, Fields, Schema, SchemaRef};
use datafusion_common::tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion};
use datafusion_common::{DataFusionError, Result, ScalarValue};
use datafusion_datasource::TableSchema;
use datafusion_physical_expr::expressions::{Column, DynamicFilterPhysicalExpr};
use datafusion_physical_expr::projection::{ProjectionExpr, ProjectionExprs, Projector};
use datafusion_physical_expr::simplifier::PhysicalExprSimplifier;
use datafusion_physical_expr::{conjunction, split_conjunction};
use datafusion_physical_expr_adapter::{
    PhysicalExprAdapter, PhysicalExprAdapterFactory, replace_columns_with_literals_keeping_metadata,
};
use datafusion_physical_expr_common::physical_expr::PhysicalExpr;
use par1_arrow::reader::{Columns, FieldMatching, ParquetFile, SchemaOptions};

use crate::error::par1_to_df_error;
use crate::options::reject_table_virtual_columns;

pub(crate) fn contains_dynamic_filter(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.exists(|node| Ok(node.is::<DynamicFilterPhysicalExpr>()))
        .unwrap_or(false)
}

/// Unwraps nested `Dictionary(_, V)` types to the underlying value type `V`.
pub(super) fn unwrap_dictionary_type(mut data_type: &DataType) -> &DataType {
    while let DataType::Dictionary(_, value_type) = data_type {
        data_type = value_type.as_ref();
    }
    data_type
}

/// Transforms top-level binary fields to string fields, matching DataFusion's
/// `binary_as_string` schema coercion rules.
///
/// Converts top-level `Binary` to `Utf8`, `LargeBinary` to `LargeUtf8`,
/// `BinaryView` to `Utf8View`, and `Dictionary(K, Binary|LargeBinary|BinaryView)`
/// to `Dictionary(K, Utf8|LargeUtf8|Utf8View)`. Nested `Struct`, `List`, and
/// `Map` child fields are left unchanged.
#[cfg(test)]
#[must_use]
pub(crate) fn transform_binary_to_string(schema: &Schema) -> Schema {
    coerce_top_level_fields(schema, coerce_top_level_binary_to_string)
        .unwrap_or_else(|| schema.clone())
}

/// Transforms top-level string and binary fields to view types, matching
/// DataFusion's `schema_force_view_types` schema coercion rules.
///
/// Converts top-level `Utf8` and `LargeUtf8` to `Utf8View`, and top-level
/// `Binary` and `LargeBinary` to `BinaryView`. Dictionaries and nested
/// `Struct`, `List`, and `Map` child fields are left unchanged.
#[cfg(test)]
#[must_use]
pub(crate) fn transform_schema_to_view(schema: &Schema) -> Schema {
    coerce_top_level_fields(schema, coerce_top_level_to_view).unwrap_or_else(|| schema.clone())
}

/// Applies `coerce` to every top-level field type, returning `None` when no
/// field changes.
fn coerce_top_level_fields(
    schema: &Schema,
    coerce: impl Fn(&DataType) -> Option<DataType>,
) -> Option<Schema> {
    let mut changed = false;
    let fields: Vec<FieldRef> = schema
        .fields()
        .iter()
        .map(|field| match coerce(field.data_type()) {
            Some(dt) => {
                changed = true;
                Arc::new(field.as_ref().clone().with_data_type(dt))
            }
            None => Arc::clone(field),
        })
        .collect();

    changed.then(|| Schema::new_with_metadata(fields, schema.metadata().clone()))
}

fn coerce_top_level_binary_to_string(dt: &DataType) -> Option<DataType> {
    let binary_to_string = |dt: &DataType| match dt {
        DataType::Binary => Some(DataType::Utf8),
        DataType::LargeBinary => Some(DataType::LargeUtf8),
        DataType::BinaryView => Some(DataType::Utf8View),
        _ => None,
    };

    match dt {
        DataType::Dictionary(key_type, value_type) => binary_to_string(value_type)
            .map(|value_type| DataType::Dictionary(key_type.clone(), Box::new(value_type))),
        other => binary_to_string(other),
    }
}

fn coerce_top_level_to_view(dt: &DataType) -> Option<DataType> {
    match dt {
        DataType::Utf8 | DataType::LargeUtf8 => Some(DataType::Utf8View),
        DataType::Binary | DataType::LargeBinary => Some(DataType::BinaryView),
        _ => None,
    }
}

/// Strips `force_view_types` and `binary_as_string` from `requested` and uses
/// positional field matching so `par1` opens the file's base Arrow schema
/// (including embedded `ARROW:schema` hints and `INT96` coercion) without
/// recursively rewriting nested `Struct`/`List`/`Map` children.
pub(crate) fn base_schema_options(requested: &SchemaOptions) -> SchemaOptions {
    requested
        .clone()
        .with_force_view_types(false)
        .with_binary_as_string(false)
        .with_field_matching(FieldMatching::Position)
}

/// Applies DataFusion's top-level-only `binary_as_string` and
/// `schema_force_view_types` coercions to `prepared` via
/// [`ParquetFile::with_requested_schema`].
///
/// Top-level `Utf8`/`Binary` columns still decode directly into native
/// zero-copy `Utf8View`/`BinaryView` buffers inside `par1`, while nested
/// `Struct`, `List`, and `Map` children remain `Utf8`/`Binary`.
pub(crate) fn apply_top_level_coercions(
    prepared: ParquetFile,
    requested: &SchemaOptions,
) -> Result<ParquetFile> {
    let binary_as_string = requested.binary_as_string();
    let force_view_types = requested.force_view_types();
    if !binary_as_string && !force_view_types {
        return Ok(prepared);
    }

    // `binary_as_string` runs first so `Binary` becomes `Utf8` and then
    // `Utf8View` when both flags are set.
    let coerced = coerce_top_level_fields(prepared.arrow_schema(), |dt| {
        let string = binary_as_string
            .then(|| coerce_top_level_binary_to_string(dt))
            .flatten();

        let view = force_view_types
            .then(|| coerce_top_level_to_view(string.as_ref().unwrap_or(dt)))
            .flatten();

        view.or(string)
    });

    match coerced {
        Some(schema) => prepared
            .with_requested_schema(Arc::new(schema))
            .map_err(par1_to_df_error),
        None => Ok(prepared),
    }
}

/// Builds a map from partition column name to its per-file literal value.
fn partition_replacements<'a>(
    table_schema: &'a TableSchema,
    partition_values: &'a [ScalarValue],
) -> Result<HashMap<&'a str, &'a ScalarValue>> {
    let partition_cols = table_schema.table_partition_cols();
    if partition_cols.len() != partition_values.len() {
        return Err(DataFusionError::Execution(format!(
            "Partition value count ({}) does not match table partition column count ({})",
            partition_values.len(),
            partition_cols.len()
        )));
    }

    let mut map = HashMap::with_capacity(partition_cols.len());
    for (field, value) in partition_cols.iter().zip(partition_values) {
        map.insert(field.name().as_str(), value);
    }
    Ok(map)
}

/// Rewrites all expressions for a single file using the same partition
/// values and schema mapping. Only the projection remaps column indices
/// to the compact batch returned by the reader.
pub(super) struct FileSchemaAdapter<'a> {
    table: &'a Schema,
    physical: &'a Schema,
    partitions: HashMap<&'a str, &'a ScalarValue>,
    adapter: Arc<dyn PhysicalExprAdapter>,
}

impl<'a> FileSchemaAdapter<'a> {
    pub(super) fn try_new(
        table: &'a TableSchema,
        partition_values: &'a [ScalarValue],
        physical: &'a SchemaRef,
        factory: &dyn PhysicalExprAdapterFactory,
    ) -> Result<Self> {
        reject_table_virtual_columns(table)?;
        let partitions = partition_replacements(table, partition_values)?;
        let adapter = factory.create(Arc::clone(table.file_schema()), Arc::clone(physical))?;

        Ok(Self {
            table: table.table_schema(),
            physical,
            partitions,
            adapter,
        })
    }

    fn rewrite(&self, expr: &Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        let mut expr = Arc::clone(expr);
        if !self.partitions.is_empty() {
            expr =
                replace_columns_with_literals_keeping_metadata(expr, &self.partitions, self.table)?;
        }

        self.adapter.rewrite(expr)
    }

    /// Preserve dynamic conjuncts even if their initial expression is a constant.
    pub(super) fn predicate(&self, expr: &Arc<dyn PhysicalExpr>) -> Result<Arc<dyn PhysicalExpr>> {
        let rewritten = self.rewrite(expr)?;
        let simplifier = PhysicalExprSimplifier::new(self.physical);
        // Simplifying a dynamic expression could freeze it at its initial value.
        let conjuncts = split_conjunction(&rewritten);
        if conjuncts.len() == 1 && !contains_dynamic_filter(conjuncts[0]) {
            return simplifier.simplify(rewritten);
        }

        let out = conjuncts
            .into_iter()
            .map(|conjunct| {
                if contains_dynamic_filter(conjunct) {
                    Ok(Arc::clone(conjunct))
                } else {
                    simplifier.simplify(Arc::clone(conjunct))
                }
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(conjunction(out))
    }

    /// Plan the minimal set of physical columns needed for this output.
    pub(super) fn projection(&self, projection: &ProjectionExprs) -> Result<ProjectedBatchAdapter> {
        let output_schema = Arc::new(projection.project_schema(self.table)?);

        // Rewrite every projection expression against partition literals and
        // the physical file schema, collecting referenced physical columns.
        let mut rewritten_exprs = Vec::with_capacity(projection.as_ref().len());
        let mut referenced_physical_cols = BTreeSet::new();
        for proj in projection.iter() {
            let adapted = self.rewrite(&proj.expr)?;
            collect_column_indices(&adapted, &mut referenced_physical_cols)?;
            rewritten_exprs.push(ProjectionExpr::new(adapted, proj.alias.clone()));
        }

        let physical_indices: Vec<usize> = referenced_physical_cols.into_iter().collect();
        let reader_projection = if physical_indices.is_empty() {
            Columns::None
        } else {
            Columns::Roots(physical_indices.clone())
        };

        let physical_read_schema = Arc::new(self.physical.project(&physical_indices)?);

        // Map original physical column indices -> compact indices in the batch
        // produced by `par1` (which always emits projected columns in physical
        // schema order).
        let phys_to_compact: HashMap<usize, usize> = physical_indices
            .iter()
            .enumerate()
            .map(|(compact, &orig)| (orig, compact))
            .collect();

        let remapped: Vec<ProjectionExpr> = rewritten_exprs
            .into_iter()
            .map(|proj| {
                let expr = remap_column_indices(proj.expr, &phys_to_compact)?;
                Ok(ProjectionExpr::new(expr, proj.alias))
            })
            .collect::<Result<Vec<_>>>()?;

        let mode = if is_identity_projection(&remapped, &physical_read_schema, &output_schema) {
            BatchProjection::Identity
        } else if output_schema.fields().is_empty() {
            BatchProjection::Empty
        } else {
            let projector =
                ProjectionExprs::from(remapped).make_projector(&physical_read_schema)?;
            BatchProjection::Project(projector)
        };

        Ok(ProjectedBatchAdapter {
            reader_projection,
            output_schema,
            mode,
        })
    }
}

/// Adapts batches decoded from one physical Parquet file into DataFusion's
/// projected output schema.
///
/// Computes the minimal [`Columns`] of file-present physical columns to
/// decode in `par1`, and uses a DataFusion [`Projector`] to synthesize missing
/// `NULL` columns, apply schema-evolution casts, reorder columns, and broadcast
/// partition literals. When the physical file already matches the requested
/// output schema in order, [`Self::adapt_batch`] returns the input batch
/// untouched with zero copies.
#[derive(Debug)]
pub(crate) struct ProjectedBatchAdapter {
    reader_projection: Columns,
    output_schema: SchemaRef,
    mode: BatchProjection,
}

#[derive(Debug)]
enum BatchProjection {
    Identity,
    Empty,
    Project(Projector),
}

impl ProjectedBatchAdapter {
    /// Returns the minimal [`Columns`] to pass into `par1` `ScanOptions`.
    #[must_use]
    pub fn reader_projection(&self) -> Columns {
        self.reader_projection.clone()
    }

    /// Whether [`Self::adapt_batch`] is a zero-copy identity pass-through.
    #[cfg(test)]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        matches!(self.mode, BatchProjection::Identity)
    }

    /// Adapts a decoded physical `batch` into the target output schema.
    pub fn adapt_batch(&self, batch: RecordBatch) -> Result<RecordBatch> {
        let projected = match &self.mode {
            BatchProjection::Identity => return Ok(batch),
            BatchProjection::Empty => {
                let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
                return Ok(RecordBatch::try_new_with_options(
                    Arc::clone(&self.output_schema),
                    vec![],
                    &options,
                )?);
            }
            BatchProjection::Project(projector) => projector.project_batch(&batch)?,
        };

        if projected.schema() == self.output_schema {
            Ok(projected)
        } else {
            // Re-tag with exact target output schema (preserving logical field
            // metadata/nullability when types already match).
            let options = RecordBatchOptions::new().with_row_count(Some(projected.num_rows()));
            Ok(RecordBatch::try_new_with_options(
                Arc::clone(&self.output_schema),
                projected.columns().to_vec(),
                &options,
            )?)
        }
    }
}

fn collect_column_indices(expr: &Arc<dyn PhysicalExpr>, out: &mut BTreeSet<usize>) -> Result<()> {
    expr.apply(|node| {
        if let Some(col) = node.downcast_ref::<Column>() {
            out.insert(col.index());
        }

        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

fn remap_column_indices(
    expr: Arc<dyn PhysicalExpr>,
    mapping: &HashMap<usize, usize>,
) -> Result<Arc<dyn PhysicalExpr>> {
    expr.transform_down(|node| {
        if let Some(col) = node.downcast_ref::<Column>() {
            let new_idx = *mapping.get(&col.index()).ok_or_else(|| {
                DataFusionError::Internal(format!(
                    "Column {:?} at physical index {} missing from projection map",
                    col.name(),
                    col.index()
                ))
            })?;

            return Ok(Transformed::yes(Arc::new(Column::new(col.name(), new_idx))));
        }

        Ok(Transformed::no(node))
    })
    .data()
}

fn is_identity_projection(
    remapped: &[ProjectionExpr],
    physical_read_schema: &SchemaRef,
    output_schema: &SchemaRef,
) -> bool {
    if physical_read_schema != output_schema || remapped.len() != output_schema.fields().len() {
        return false;
    }

    remapped.iter().enumerate().all(|(idx, proj)| {
        proj.expr
            .downcast_ref::<Column>()
            .is_some_and(|col| col.index() == idx && col.name() == proj.alias)
    })
}

/// Marks fields that are missing from some constituent schemas as nullable,
/// recursively through nested structs, matching DataFusion's multi-file schema
/// inference semantics.
#[must_use]
pub(crate) fn mark_partially_present_fields_nullable(schema: Schema, sources: &[Schema]) -> Schema {
    if sources.len() <= 1
        || sources[1..]
            .iter()
            .all(|source| source.fields() == sources[0].fields())
    {
        return schema;
    }

    let source_fields: Vec<&Fields> = sources.iter().map(Schema::fields).collect();
    let fields = widen_fields(schema.fields(), &source_fields);
    Schema::new_with_metadata(fields, schema.metadata().clone())
}

fn widen_fields(fields: &Fields, sources: &[&Fields]) -> Fields {
    if !sources.is_empty()
        && fields == sources[0]
        && sources[1..].iter().all(|source| *source == sources[0])
    {
        return fields.clone();
    }

    let mut present: HashMap<&str, Vec<&FieldRef>> = HashMap::new();
    for source in sources {
        for field in *source {
            present.entry(field.name()).or_default().push(field);
        }
    }
    fields
        .iter()
        .map(|field| {
            let occurrences = present
                .get(field.name().as_str())
                .map(Vec::as_slice)
                .unwrap_or_default();

            let missing = occurrences.is_empty() || occurrences.len() < sources.len();
            widen_field(field, occurrences, missing)
        })
        .collect()
}

fn widen_field(field: &FieldRef, sources: &[&FieldRef], missing: bool) -> FieldRef {
    let nullable = field.is_nullable() || missing;
    let new_type = match field.data_type() {
        DataType::Struct(children) => {
            let child_sources: Vec<&Fields> = sources
                .iter()
                .filter_map(|f| match f.data_type() {
                    DataType::Struct(c) => Some(c),
                    _ => None,
                })
                .collect();

            if child_sources.is_empty() {
                field.data_type().clone()
            } else {
                DataType::Struct(widen_fields(children, &child_sources))
            }
        }
        other => other.clone(),
    };

    if nullable == field.is_nullable() && new_type == *field.data_type() {
        Arc::clone(field)
    } else {
        Arc::new(
            field
                .as_ref()
                .clone()
                .with_data_type(new_type)
                .with_nullable(nullable),
        )
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::{Array, Int32Array, Int64Array, StringArray};
    use arrow_schema::Field;
    use datafusion_expr::Operator;
    use datafusion_physical_expr::expressions::{BinaryExpr, DynamicFilterPhysicalExpr, Literal};
    use datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory;

    use super::*;

    #[test]
    fn identity_projection_is_zero_copy() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Utf8, true),
        ]));

        let table_schema = TableSchema::from(Arc::clone(&schema));
        let proj = ProjectionExprs::from_indices(&[0, 1], schema.as_ref());
        let factory: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(DefaultPhysicalExprAdapterFactory);

        let adapter = FileSchemaAdapter::try_new(&table_schema, &[], &schema, factory.as_ref())
            .unwrap()
            .projection(&proj)
            .unwrap();

        assert!(adapter.is_identity());
        assert_eq!(adapter.reader_projection(), Columns::Roots(vec![0, 1]));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2])),
                Arc::new(StringArray::from(vec![Some("x"), None])),
            ],
        )
        .unwrap();

        let out = adapter.adapt_batch(batch.clone()).unwrap();
        assert_eq!(out, batch);
    }

    #[test]
    fn adapts_missing_columns_casts_reordering_and_partition_literals() {
        let logical_file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("missing", DataType::Utf8, true),
            Field::new("name", DataType::Utf8, true),
        ]));

        let table_schema = TableSchema::builder(Arc::clone(&logical_file_schema))
            .with_table_partition_cols(vec![Arc::new(Field::new("region", DataType::Utf8, false))])
            .build();

        // Physical file has `name` first, `id` as narrower Int32, and lacks `missing`.
        let physical_file_schema = Arc::new(Schema::new(vec![
            Field::new("name", DataType::Utf8, true),
            Field::new("id", DataType::Int32, false),
        ]));

        // Project `[region, missing, id, name]`.
        let proj = ProjectionExprs::from_indices(&[3, 1, 0, 2], table_schema.table_schema());
        let factory: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(DefaultPhysicalExprAdapterFactory);

        let partition_vals = vec![ScalarValue::Utf8(Some("us-east".to_string()))];

        let adapter = FileSchemaAdapter::try_new(
            &table_schema,
            &partition_vals,
            &physical_file_schema,
            factory.as_ref(),
        )
        .unwrap()
        .projection(&proj)
        .unwrap();

        assert!(!adapter.is_identity());
        assert_eq!(adapter.reader_projection(), Columns::Roots(vec![0, 1]));

        let phys_batch = RecordBatch::try_new(
            Arc::clone(&physical_file_schema),
            vec![
                Arc::new(StringArray::from(vec![Some("alice"), Some("bob")])),
                Arc::new(Int32Array::from(vec![10, 20])),
            ],
        )
        .unwrap();

        let out = adapter.adapt_batch(phys_batch).unwrap();
        assert_eq!(out.num_rows(), 2);
        assert_eq!(out.num_columns(), 4);

        let region = out
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        assert_eq!(region.value(0), "us-east");
        assert_eq!(region.value(1), "us-east");

        assert!(out.column(1).is_null(0));
        assert!(out.column(1).is_null(1));

        let id = out.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(id.values(), &[10_i64, 20_i64]);

        let name = out
            .column(3)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();

        assert_eq!(name.value(0), "alice");
        assert_eq!(name.value(1), "bob");
    }

    #[test]
    fn empty_projection_uses_projection_none_and_preserves_row_count() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let table_schema = TableSchema::from(Arc::clone(&schema));
        let proj = ProjectionExprs::from_indices(&[], schema.as_ref());
        let factory: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(DefaultPhysicalExprAdapterFactory);

        let adapter = FileSchemaAdapter::try_new(&table_schema, &[], &schema, factory.as_ref())
            .unwrap()
            .projection(&proj)
            .unwrap();

        assert_eq!(adapter.reader_projection(), Columns::None);

        let empty_schema = Arc::new(Schema::empty());
        let batch = RecordBatch::try_new_with_options(
            empty_schema,
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(42)),
        )
        .unwrap();

        let out = adapter.adapt_batch(batch).unwrap();
        assert_eq!(out.num_columns(), 0);
        assert_eq!(out.num_rows(), 42);
    }

    #[test]
    fn adapt_predicate_substitutes_partition_literals_and_rewrites_missing_cols() {
        let logical_file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("missing", DataType::Int32, true),
        ]));

        let table_schema = TableSchema::builder(Arc::clone(&logical_file_schema))
            .with_table_partition_cols(vec![Arc::new(Field::new("p", DataType::Int32, false))])
            .build();

        let physical_file_schema =
            Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));

        let factory: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(DefaultPhysicalExprAdapterFactory);

        // `p = 7 AND id = 5` with `p = 7` simplifies `p = 7` away.
        let pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("p", 2)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Int32(Some(7)))),
            )),
            Operator::And,
            Arc::new(BinaryExpr::new(
                Arc::new(Column::new("id", 0)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Int64(Some(5)))),
            )),
        ));

        let adapted = FileSchemaAdapter::try_new(
            &table_schema,
            &[ScalarValue::Int32(Some(7))],
            &physical_file_schema,
            factory.as_ref(),
        )
        .unwrap()
        .predicate(&pred)
        .unwrap();

        // Evaluate adapted predicate on physical batch `[5, 9]`.
        let batch = RecordBatch::try_new(
            Arc::clone(&physical_file_schema),
            vec![Arc::new(Int32Array::from(vec![5, 9]))],
        )
        .unwrap();

        let arr = adapted.evaluate(&batch).unwrap().into_array(2).unwrap();
        let mask = arr
            .as_any()
            .downcast_ref::<arrow_array::BooleanArray>()
            .unwrap();

        assert!(mask.value(0));
        assert!(!mask.value(1));

        // `p = 99` with `p = 7` simplifies to literal `false`.
        let false_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("p", 2)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(99)))),
        ));

        let adapted_false = FileSchemaAdapter::try_new(
            &table_schema,
            &[ScalarValue::Int32(Some(7))],
            &physical_file_schema,
            factory.as_ref(),
        )
        .unwrap()
        .predicate(&false_pred)
        .unwrap();

        let lit = adapted_false.downcast_ref::<Literal>().unwrap();
        assert_eq!(lit.value(), &ScalarValue::Boolean(Some(false)));
    }

    #[test]
    fn adapt_predicate_preserves_dynamic_filter_on_partition_and_missing_columns() {
        let logical_file_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("missing_col", DataType::Int64, true),
        ]));

        let partition_cols = vec![Arc::new(Field::new("region", DataType::Utf8, false))];
        let table_schema = TableSchema::builder(Arc::clone(&logical_file_schema))
            .with_table_partition_cols(partition_cols)
            .build();

        let physical_schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int64, false)]));
        let factory: Arc<dyn PhysicalExprAdapterFactory> =
            Arc::new(DefaultPhysicalExprAdapterFactory);

        // DynamicPredicateSource referencing a partition column + static partition predicate.
        let part_dyn_inner = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("region", 2))],
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
        ));

        let static_part = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("region", 2)),
            Operator::Eq,
            Arc::new(Literal::new(ScalarValue::Utf8(Some("us".to_string())))),
        ));

        let pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            static_part,
            Operator::And,
            Arc::clone(&part_dyn_inner) as Arc<dyn PhysicalExpr>,
        ));

        let adapted = FileSchemaAdapter::try_new(
            &table_schema,
            &[ScalarValue::Utf8(Some("us".to_string()))],
            &physical_schema,
            factory.as_ref(),
        )
        .unwrap()
        .predicate(&pred)
        .unwrap();

        assert!(contains_dynamic_filter(&adapted));

        // Updating the dynamic filter AFTER adaptation to reject `'us'` must take
        // effect (proving it was not constant-folded to `Literal(true)`).
        part_dyn_inner
            .update(Arc::new(BinaryExpr::new(
                Arc::new(Column::new("region", 2)),
                Operator::Eq,
                Arc::new(Literal::new(ScalarValue::Utf8(Some("eu".to_string())))),
            )))
            .unwrap();
        let batch = RecordBatch::try_new(
            Arc::clone(&physical_schema),
            vec![Arc::new(Int64Array::from(vec![1, 2]))],
        )
        .unwrap();

        let eval = adapted.evaluate(&batch).unwrap();
        assert_eq!(
            eval.into_array(2)
                .unwrap()
                .as_any()
                .downcast_ref::<arrow_array::BooleanArray>()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![Some(false), Some(false)]
        );

        // DynamicPredicateSource referencing a missing column also survives adaptation intact.
        let missing_dyn: Arc<dyn PhysicalExpr> = Arc::new(DynamicFilterPhysicalExpr::new(
            vec![Arc::new(Column::new("missing_col", 1))],
            Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
        ));

        let adapted_missing = FileSchemaAdapter::try_new(
            &table_schema,
            &[ScalarValue::Utf8(Some("us".to_string()))],
            &physical_schema,
            factory.as_ref(),
        )
        .unwrap()
        .predicate(&missing_dyn)
        .unwrap();

        assert!(
            adapted_missing
                .downcast_ref::<DynamicFilterPhysicalExpr>()
                .is_some()
        );
    }

    #[test]
    fn top_level_schema_coercions_leave_nested_children_unchanged() {
        let nested_struct = DataType::Struct(Fields::from(vec![
            Field::new("s", DataType::Utf8, true),
            Field::new("b", DataType::Binary, true),
        ]));

        let nested_list = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
        let nested_bin_list = DataType::List(Arc::new(Field::new("item", DataType::Binary, true)));
        let nested_map = DataType::Map(
            Arc::new(Field::new(
                "entries",
                DataType::Struct(Fields::from(vec![
                    Field::new("key", DataType::Utf8, false),
                    Field::new("value", DataType::Binary, true),
                ])),
                false,
            )),
            false,
        );

        let dict_bin = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Binary));
        let schema = Schema::new(vec![
            Field::new("top_s", DataType::Utf8, true),
            Field::new("top_ls", DataType::LargeUtf8, true),
            Field::new("top_b", DataType::Binary, true),
            Field::new("top_lb", DataType::LargeBinary, true),
            Field::new("top_fsb", DataType::FixedSizeBinary(16), true),
            Field::new("top_dict_b", dict_bin, true),
            Field::new("st", nested_struct.clone(), true),
            Field::new("lst", nested_list.clone(), true),
            Field::new("blst", nested_bin_list.clone(), true),
            Field::new("mp", nested_map.clone(), true),
        ]);

        let view_only = transform_schema_to_view(&schema);
        assert_eq!(view_only.field(0).data_type(), &DataType::Utf8View);
        assert_eq!(view_only.field(1).data_type(), &DataType::Utf8View);
        assert_eq!(view_only.field(2).data_type(), &DataType::BinaryView);
        assert_eq!(view_only.field(3).data_type(), &DataType::BinaryView);
        assert_eq!(
            view_only.field(4).data_type(),
            &DataType::FixedSizeBinary(16)
        );
        assert_eq!(
            view_only.field(5).data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Binary))
        );
        assert_eq!(view_only.field(6).data_type(), &nested_struct);
        assert_eq!(view_only.field(7).data_type(), &nested_list);
        assert_eq!(view_only.field(8).data_type(), &nested_bin_list);
        assert_eq!(view_only.field(9).data_type(), &nested_map);

        let bin_then_view = transform_schema_to_view(&transform_binary_to_string(&schema));
        assert_eq!(bin_then_view.field(0).data_type(), &DataType::Utf8View);
        assert_eq!(bin_then_view.field(1).data_type(), &DataType::Utf8View);
        assert_eq!(bin_then_view.field(2).data_type(), &DataType::Utf8View);
        assert_eq!(bin_then_view.field(3).data_type(), &DataType::Utf8View);
        assert_eq!(
            bin_then_view.field(4).data_type(),
            &DataType::FixedSizeBinary(16)
        );
        assert_eq!(
            bin_then_view.field(5).data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
        );
        assert_eq!(bin_then_view.field(6).data_type(), &nested_struct);
        assert_eq!(bin_then_view.field(7).data_type(), &nested_list);
        assert_eq!(bin_then_view.field(8).data_type(), &nested_bin_list);
        assert_eq!(bin_then_view.field(9).data_type(), &nested_map);
    }
}
