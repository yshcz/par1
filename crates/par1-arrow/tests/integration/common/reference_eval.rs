//! Self-contained `par1` SQL-semantics reference evaluator for differential
//! testing of row selection, row-group plans, row filters, offset/limit, and
//! projections.
//!
//! **Float semantics**: intentionally does **not** use `arrow_ord::cmp` (Arrow's
//! total order treats `-0.0 < +0.0` and `NaN == NaN`). Instead this reference
//! evaluator implements `par1`'s documented SQL float rules:
//! - `-0.0 == +0.0` in comparisons, while preserving original `-0.0` sign bits
//!   in output batches.
//! - `NaN` fails `Eq`, `Range`, `In`, and `IsNull`, and passes `NotEq`,
//!   `NotIn`, and `IsNotNull`.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use arrow_array::types::*;
use arrow_array::*;
use arrow_buffer::{
    ArrowNativeType, BooleanBuffer, BooleanBufferBuilder, NullBuffer, NullBufferBuilder, i256,
};
use arrow_data::transform::MutableArrayData;
use arrow_schema::{DataType, Field, Fields, IntervalUnit, Schema, SchemaRef};
use par1_arrow::reader::*;
use par1_format::errors::{ParquetError, Result};

type F16 = <Float16Type as ArrowPrimitiveType>::Native;

/// Row-group-local row selection for [`ReferenceQuery`].
#[derive(Debug, Clone)]
pub enum RefGroupRows {
    All,
    None,
    Ranges(Vec<Range<usize>>),
    Mask(BooleanBuffer),
}

impl RefGroupRows {
    pub fn to_group_rows(&self) -> GroupRows {
        match self {
            Self::All => GroupRows::all(),
            Self::None => GroupRows::none(),
            Self::Ranges(rs) => GroupRows::ranges(rs.clone()),
            Self::Mask(buf) => GroupRows::mask(buf.clone()),
        }
    }
}

/// One row-group entry inside [`ReferenceQuery`].
#[derive(Debug, Clone)]
pub struct RefGroupEntry {
    pub row_group: usize,
    pub rows: RefGroupRows,
    pub apply_filters: bool,
}

impl RefGroupEntry {
    pub fn all(row_group: usize) -> Self {
        Self {
            row_group,
            rows: RefGroupRows::All,
            apply_filters: true,
        }
    }

    pub fn with_ranges(mut self, ranges: impl IntoIterator<Item = Range<usize>>) -> Self {
        self.rows = RefGroupRows::Ranges(ranges.into_iter().collect());
        self
    }

    pub fn with_none(mut self) -> Self {
        self.rows = RefGroupRows::None;
        self
    }

    pub fn with_mask(mut self, mask: BooleanBuffer) -> Self {
        self.rows = RefGroupRows::Mask(mask);
        self
    }

    pub fn with_apply_filters(mut self, apply_filters: bool) -> Self {
        self.apply_filters = apply_filters;
        self
    }
}

/// A declarative read specification evaluated by the reference evaluator.
#[derive(Debug, Clone, Default)]
pub struct ReferenceQuery {
    /// Output columns (including [`Columns::None`]).
    pub columns: Columns,
    /// Optional row-group plan (may repeat or reorder row groups, each with
    /// its own row-group-local selection and `apply_filters` flag). `None`
    /// reads every row group `0..num_row_groups` in file order with filters enabled.
    pub row_groups: Option<Vec<RefGroupEntry>>,
    /// Conjunctive row filters applied when `entry.apply_filters` is `true`.
    pub filters: Vec<Filter>,
    /// Global number of surviving rows to skip.
    pub offset: usize,
    /// Global maximum number of surviving rows to return.
    pub limit: Option<usize>,
}

impl ReferenceQuery {
    /// Default query: `Columns::All`, all row groups, no filters, offset 0,
    /// no limit.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_columns(mut self, columns: Columns) -> Self {
        self.columns = columns;
        self
    }

    pub fn with_row_groups(mut self, row_groups: impl IntoIterator<Item = usize>) -> Self {
        self.row_groups = Some(row_groups.into_iter().map(RefGroupEntry::all).collect());
        self
    }

    pub fn with_entries(mut self, entries: Vec<RefGroupEntry>) -> Self {
        self.row_groups = Some(entries);
        self
    }

    pub fn to_rows(&self) -> Rows {
        match &self.row_groups {
            None => Rows::all(),
            Some(entries) => {
                let mut builder = Rows::builder();
                for entry in entries {
                    let group = entry.rows.to_group_rows();
                    if entry.apply_filters {
                        builder.push_row_group(entry.row_group, group);
                    } else {
                        builder.push_row_group_unfiltered(entry.row_group, group);
                    }
                }
                builder.build()
            }
        }
    }

    pub fn with_filter(mut self, filter: Filter) -> Self {
        self.filters.push(filter);
        self
    }

    pub fn with_filters(mut self, filters: impl IntoIterator<Item = Filter>) -> Self {
        self.filters.extend(filters);
        self
    }

    pub fn with_offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }

    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }
}

/// Output of a reference evaluation.
#[derive(Debug, Clone)]
pub struct ReferenceResult {
    /// Projected output schema.
    pub schema: SchemaRef,
    /// Non-empty output batches in plan order.
    pub batches: Vec<RecordBatch>,
}

impl ReferenceResult {
    /// Total number of surviving rows across all output batches.
    pub fn total_rows(&self) -> usize {
        self.batches.iter().map(RecordBatch::num_rows).sum()
    }
}

/// Evaluates `query` against a Parquet file `source` using unfiltered
/// full-projection reads of each referenced row group as the baseline.
pub fn evaluate_file<R: ReadAt>(
    source: &R,
    metadata: &ParquetFile,
    query: &ReferenceQuery,
) -> Result<ReferenceResult> {
    let plan = effective_plan(metadata, query)?;
    let mut rg_cache: HashMap<usize, RecordBatch> = HashMap::new();
    for spec in &plan {
        if rg_cache.contains_key(&spec.row_group) {
            continue;
        }
        let rg_rows = metadata.row_group(spec.row_group)?.num_rows() as usize;
        let reader = metadata
            .scan(
                ScanOptions::new()
                    .with_rows(Rows::row_group(spec.row_group))
                    .with_batch_size(rg_rows.max(1)),
            )?
            .into_reader(source);
        let mut parts = Vec::new();
        for batch in reader {
            parts.push(batch?);
        }
        let full = if parts.is_empty() {
            RecordBatch::new_empty(Arc::clone(metadata.arrow_schema()))
        } else {
            concat_batches(metadata.arrow_schema(), &parts)
        };
        rg_cache.insert(spec.row_group, full);
    }
    evaluate_rg_map(metadata, &plan, &rg_cache, query)
}

/// Evaluates `query` against pre-read unfiltered full-projection per-row-group
/// `RecordBatch`es (indexed by row-group number).
pub fn evaluate_batches(
    metadata: &ParquetFile,
    row_group_batches: &[RecordBatch],
    query: &ReferenceQuery,
) -> Result<ReferenceResult> {
    let plan = effective_plan(metadata, query)?;
    let mut rg_cache: HashMap<usize, RecordBatch> = HashMap::new();
    for spec in &plan {
        let batch = row_group_batches.get(spec.row_group).ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
                "missing baseline batch for row group {}",
                spec.row_group
            ))
        })?;
        rg_cache.insert(spec.row_group, batch.clone());
    }
    evaluate_rg_map(metadata, &plan, &rg_cache, query)
}

fn effective_plan(metadata: &ParquetFile, query: &ReferenceQuery) -> Result<Vec<RefGroupEntry>> {
    let num_rgs = metadata.num_row_groups();
    let plan = match &query.row_groups {
        Some(specs) => specs.clone(),
        None => (0..num_rgs).map(RefGroupEntry::all).collect(),
    };
    for spec in &plan {
        if spec.row_group >= num_rgs {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "row group {} out of range (file has {num_rgs})",
                spec.row_group
            )));
        }
    }
    Ok(plan)
}

fn evaluate_rg_map(
    metadata: &ParquetFile,
    plan: &[RefGroupEntry],
    rg_cache: &HashMap<usize, RecordBatch>,
    query: &ReferenceQuery,
) -> Result<ReferenceResult> {
    let output_schema = resolve_projected_schema(metadata, &query.columns)?;
    let mut offset_rem = query.offset;
    let mut limit_rem = query.limit;
    let mut out_batches = Vec::new();

    for spec in plan {
        if limit_rem == Some(0) {
            break;
        }
        let full = &rg_cache[&spec.row_group];
        let num_rows = full.num_rows();

        // 1. Initial row selection (RG-local coordinates).
        let mut keep = match &spec.rows {
            RefGroupRows::All => vec![true; num_rows],
            RefGroupRows::None => vec![false; num_rows],
            RefGroupRows::Ranges(ranges) => {
                let mut v = vec![false; num_rows];
                for r in ranges {
                    let s = r.start;
                    let e = r.end.min(num_rows);
                    if s < e {
                        v[s..e].fill(true);
                    }
                }
                v
            }
            RefGroupRows::Mask(buf) => {
                if buf.len() != num_rows {
                    return Err(ParquetError::invalid_input_fmt(format_args!(
                        "row group {} selection length {} != row count {num_rows}",
                        spec.row_group,
                        buf.len()
                    )));
                }
                buf.iter().collect::<Vec<bool>>()
            }
        };

        // 2. Apply conjunctive filters when enabled for this row group.
        if spec.apply_filters {
            for filter in &query.filters {
                let passed = eval_filter(metadata, full, filter)?;
                debug_assert_eq!(passed.len(), num_rows);
                for (k, p) in keep.iter_mut().zip(passed) {
                    *k &= p;
                }
            }
        }

        // 3. Apply global offset and limit in plan order.
        let mut surviving = Vec::new();
        for (row_idx, &alive) in keep.iter().enumerate() {
            if !alive {
                continue;
            }
            if offset_rem > 0 {
                offset_rem -= 1;
                continue;
            }
            if let Some(rem) = &mut limit_rem {
                if *rem == 0 {
                    break;
                }
                *rem -= 1;
            }
            surviving.push(row_idx);
        }

        if surviving.is_empty() {
            continue;
        }

        // 4. Project and gather surviving rows, preserving float sign bits and
        //    original Struct parent/child buffers.
        let projected = project_batch(full, &output_schema)?;
        let gathered = take_batch(&projected, &surviving)?;
        out_batches.push(gathered);
    }

    Ok(ReferenceResult {
        schema: output_schema,
        batches: out_batches,
    })
}

fn eval_filter(
    metadata: &ParquetFile,
    full_batch: &RecordBatch,
    filter: &Filter,
) -> Result<Vec<bool>> {
    match filter {
        Filter::Pred {
            column: target,
            pred: predicate,
            null_allowed,
        } => {
            let (array, ancestor_nulls) = resolve_target_array(metadata, full_batch, target)?;
            eval_predicate_on_array(
                array.as_ref(),
                ancestor_nulls.as_ref(),
                predicate,
                *null_allowed,
            )
        }
        Filter::Column {
            column: target,
            filter: evaluator,
        } => {
            let (array, ancestor_nulls) = resolve_target_array(metadata, full_batch, target)?;
            let effective = apply_ancestor_nulls(&array, ancestor_nulls.as_ref());
            let mask = evaluator.filter(effective.as_ref())?;
            if mask.len() != array.len() {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "ArrayFilter returned {} rows, expected {}",
                    mask.len(),
                    array.len()
                )));
            }
            let null_matches = evaluator.passes_null();
            let mut out = Vec::with_capacity(array.len());
            for i in 0..array.len() {
                if is_logically_null(array.as_ref(), ancestor_nulls.as_ref(), i) {
                    out.push(null_matches);
                } else {
                    out.push(mask.is_valid(i) && mask.value(i));
                }
            }
            Ok(out)
        }
        Filter::Dynamic {
            column: target,
            source,
        } => match source.current() {
            None => Ok(vec![true; full_batch.num_rows()]),
            Some(predicate) => {
                let (array, ancestor_nulls) = resolve_target_array(metadata, full_batch, target)?;
                eval_predicate_on_array(array.as_ref(), ancestor_nulls.as_ref(), &predicate, false)
            }
        },
        Filter::Batch {
            columns,
            filter: evaluator,
        } => {
            let proj_schema = resolve_projected_schema(metadata, columns)?;
            let proj_batch = project_batch(full_batch, &proj_schema)?;
            let mask = evaluator.filter(&proj_batch)?;
            if mask.len() != full_batch.num_rows() {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "BatchFilter returned {} rows, expected {}",
                    mask.len(),
                    full_batch.num_rows()
                )));
            }
            Ok((0..mask.len())
                .map(|i| mask.is_valid(i) && mask.value(i))
                .collect())
        }
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "unsupported Filter variant in reference evaluator: {other:?}"
        ))),
    }
}

/// Resolves `target` to its Arrow leaf array inside `full_batch`, together with
/// the combined validity of all enclosing `Struct` ancestors (so a required
/// child under a NULL optional struct is treated as logically NULL).
fn resolve_target_array(
    metadata: &ParquetFile,
    full_batch: &RecordBatch,
    target: &ColumnSelector,
) -> Result<(ArrayRef, Option<NullBuffer>)> {
    let mapping = metadata.leaf_mapping();
    let leaf = match target {
        ColumnSelector::Leaf(idx) => {
            if mapping.arrow_field_for_leaf(*idx).is_none() {
                return Err(ParquetError::invalid_input_fmt(format_args!(
                    "leaf {idx} is not in the Arrow schema"
                )));
            }
            *idx
        }
        ColumnSelector::Name(name) => mapping.leaf_for_name(name).ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!("no flat column named {name:?}"))
        })?,
        ColumnSelector::Path(path) => {
            let parts: Vec<&str> = path.iter().map(String::as_str).collect();
            mapping.leaf_for_path(&parts).ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!("no leaf column at path {path:?}"))
            })?
        }
        ColumnSelector::FieldId(id) => mapping.leaf_for_field_id(*id).ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!("no leaf column with field id {id}"))
        })?,
        other => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "unsupported ColumnSelector variant: {other:?}"
            )));
        }
    };

    let descriptor = metadata.parquet_schema().column(leaf);
    if descriptor.max_rep_level() > 0 {
        return Err(ParquetError::invalid_input_fmt(format_args!(
            "leaf {leaf} ({}) is repeated (max_rep_level = {}); single-column row filter requires max_rep_level == 0",
            descriptor.path().parts().join("."),
            descriptor.max_rep_level()
        )));
    }

    // Find which top-level root owns `leaf`.
    let root_count = metadata.arrow_schema().fields().len();
    let mut owning_root = None;
    for r in 0..root_count {
        if let Ok(leaves) = mapping.resolve_columns(&Columns::Roots(vec![r]))
            && leaves.binary_search(&leaf).is_ok()
        {
            owning_root = Some(r);
            break;
        }
    }
    let root_idx = owning_root.ok_or_else(|| {
        ParquetError::invalid_input_fmt(format_args!(
            "leaf {leaf} has no owning root in Arrow schema"
        ))
    })?;

    let parts = descriptor.path().parts();
    let mut current = Arc::clone(full_batch.column(root_idx));
    let mut ancestor_nulls: Option<NullBuffer> = None;
    let mut depth = 1usize;

    while let DataType::Struct(fields) = current.data_type() {
        let struct_arr = current
            .as_any()
            .downcast_ref::<StructArray>()
            .expect("DataType::Struct must downcast to StructArray");
        ancestor_nulls = NullBuffer::union(ancestor_nulls.as_ref(), struct_arr.nulls());

        let child_name = parts.get(depth).ok_or_else(|| {
            ParquetError::invalid_input_fmt(format_args!(
                "Parquet path {parts:?} ended inside Struct at depth {depth}"
            ))
        })?;
        let child_idx = fields
            .iter()
            .position(|f| f.name() == child_name)
            .ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!(
                    "Struct child {child_name:?} not found while resolving leaf {leaf}"
                ))
            })?;
        current = Arc::clone(struct_arr.column(child_idx));
        depth += 1;
    }

    Ok((current, ancestor_nulls))
}

/// Returns whether slot `i` of `array` is logically NULL, accounting for
/// `ancestor_nulls` (enclosing `Struct` validity), `NullArray`, and
/// `DictionaryArray` (null key OR null dictionary value).
fn is_logically_null(array: &dyn Array, ancestor_nulls: Option<&NullBuffer>, i: usize) -> bool {
    if matches!(array.data_type(), DataType::Null)
        || ancestor_nulls.is_some_and(|n| n.is_null(i))
        || array.is_null(i)
    {
        return true;
    }
    if let DataType::Dictionary(key_type, _) = array.data_type() {
        let (values, key_idx) = match key_type.as_ref() {
            DataType::Int8 => dict_value_index::<Int8Type>(array, i),
            DataType::Int16 => dict_value_index::<Int16Type>(array, i),
            DataType::Int32 => dict_value_index::<Int32Type>(array, i),
            DataType::Int64 => dict_value_index::<Int64Type>(array, i),
            DataType::UInt8 => dict_value_index::<UInt8Type>(array, i),
            DataType::UInt16 => dict_value_index::<UInt16Type>(array, i),
            DataType::UInt32 => dict_value_index::<UInt32Type>(array, i),
            DataType::UInt64 => dict_value_index::<UInt64Type>(array, i),
            _ => return false,
        };
        return is_logically_null(values.as_ref(), None, key_idx);
    }
    false
}

fn dict_value_index<K: ArrowDictionaryKeyType>(array: &dyn Array, i: usize) -> (&ArrayRef, usize) {
    let dict = array
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .expect("dictionary downcast");
    let key = dict.keys().value(i).as_usize();
    (dict.values(), key)
}

/// Produces a view of `array` whose null buffer incorporates `ancestor_nulls`,
/// without modifying the original `StructArray` or its child arrays.
fn apply_ancestor_nulls(array: &ArrayRef, ancestor_nulls: Option<&NullBuffer>) -> ArrayRef {
    let Some(ancestor) = ancestor_nulls else {
        return Arc::clone(array);
    };
    if matches!(array.data_type(), DataType::Null) {
        return Arc::clone(array);
    }
    let combined = NullBuffer::union(array.nulls(), Some(ancestor));
    let data = array
        .to_data()
        .into_builder()
        .nulls(combined)
        .build()
        .expect("applying ancestor nulls produces valid ArrayData");
    make_array(data)
}

/// Evaluates `predicate` (with `null_allowed`) on `array` with optional
/// enclosing Struct `ancestor_nulls`.
pub fn eval_predicate_on_array(
    array: &dyn Array,
    ancestor_nulls: Option<&NullBuffer>,
    predicate: &Predicate,
    null_allowed: bool,
) -> Result<Vec<bool>> {
    let len = array.len();

    // Fast path for IsNull / IsNotNull (works uniformly for every DataType).
    match predicate {
        Predicate::IsNull => {
            return Ok((0..len)
                .map(|i| is_logically_null(array, ancestor_nulls, i))
                .collect());
        }
        Predicate::IsNotNull => {
            return Ok((0..len)
                .map(|i| {
                    if is_logically_null(array, ancestor_nulls, i) {
                        null_allowed
                    } else {
                        true
                    }
                })
                .collect());
        }
        _ => {}
    }

    // Dictionary arrays: evaluate once on values, map through keys + ancestor nulls.
    if let DataType::Dictionary(key_type, _) = array.data_type() {
        return match key_type.as_ref() {
            DataType::Int8 => eval_dict::<Int8Type>(array, ancestor_nulls, predicate, null_allowed),
            DataType::Int16 => {
                eval_dict::<Int16Type>(array, ancestor_nulls, predicate, null_allowed)
            }
            DataType::Int32 => {
                eval_dict::<Int32Type>(array, ancestor_nulls, predicate, null_allowed)
            }
            DataType::Int64 => {
                eval_dict::<Int64Type>(array, ancestor_nulls, predicate, null_allowed)
            }
            DataType::UInt8 => {
                eval_dict::<UInt8Type>(array, ancestor_nulls, predicate, null_allowed)
            }
            DataType::UInt16 => {
                eval_dict::<UInt16Type>(array, ancestor_nulls, predicate, null_allowed)
            }
            DataType::UInt32 => {
                eval_dict::<UInt32Type>(array, ancestor_nulls, predicate, null_allowed)
            }
            DataType::UInt64 => {
                eval_dict::<UInt64Type>(array, ancestor_nulls, predicate, null_allowed)
            }
            other => Err(ParquetError::invalid_input_fmt(format_args!(
                "unsupported Dictionary key type: {other:?}"
            ))),
        };
    }

    match array.data_type() {
        DataType::Null => Ok(vec![null_allowed; len]),
        DataType::Boolean => {
            let a = array.as_any().downcast_ref::<BooleanArray>().unwrap();
            eval_ord_col(
                len,
                ancestor_nulls,
                a,
                predicate,
                null_allowed,
                |i| a.value(i),
                scalar_as_bool,
            )
        }
        // Signed & unsigned integers and temporal types backed by i32/i64:
        // widen losslessly to i128 so out-of-domain comparisons (e.g. UInt8 Eq(-1))
        // are mathematically exact without wrapping.
        DataType::Int8 => {
            eval_int_prim::<Int8Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::Int16 => {
            eval_int_prim::<Int16Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::Int32 => {
            eval_int_prim::<Int32Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::Int64 => {
            eval_int_prim::<Int64Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::UInt8 => {
            eval_int_prim::<UInt8Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::UInt16 => {
            eval_int_prim::<UInt16Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::UInt32 => {
            eval_int_prim::<UInt32Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::UInt64 => {
            eval_int_prim::<UInt64Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::Date32 => {
            eval_int_prim::<Date32Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::Date64 => {
            eval_int_prim::<Date64Type>(array, ancestor_nulls, predicate, null_allowed, i128::from)
        }
        DataType::Time32(arrow_schema::TimeUnit::Second) => eval_int_prim::<Time32SecondType>(
            array,
            ancestor_nulls,
            predicate,
            null_allowed,
            i128::from,
        ),
        DataType::Time32(arrow_schema::TimeUnit::Millisecond) => {
            eval_int_prim::<Time32MillisecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        DataType::Time64(arrow_schema::TimeUnit::Microsecond) => {
            eval_int_prim::<Time64MicrosecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        DataType::Time64(arrow_schema::TimeUnit::Nanosecond) => {
            eval_int_prim::<Time64NanosecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Second, _) => {
            eval_int_prim::<TimestampSecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Millisecond, _) => {
            eval_int_prim::<TimestampMillisecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Microsecond, _) => {
            eval_int_prim::<TimestampMicrosecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        DataType::Timestamp(arrow_schema::TimeUnit::Nanosecond, _) => {
            eval_int_prim::<TimestampNanosecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        DataType::Duration(arrow_schema::TimeUnit::Second) => eval_int_prim::<DurationSecondType>(
            array,
            ancestor_nulls,
            predicate,
            null_allowed,
            i128::from,
        ),
        DataType::Duration(arrow_schema::TimeUnit::Millisecond) => {
            eval_int_prim::<DurationMillisecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        DataType::Duration(arrow_schema::TimeUnit::Microsecond) => {
            eval_int_prim::<DurationMicrosecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        DataType::Duration(arrow_schema::TimeUnit::Nanosecond) => {
            eval_int_prim::<DurationNanosecondType>(
                array,
                ancestor_nulls,
                predicate,
                null_allowed,
                i128::from,
            )
        }
        // Floats: lossless widening to f64 + IEEE SQL comparison (NO arrow_ord::cmp!).
        DataType::Float16 => {
            let a = array.as_any().downcast_ref::<Float16Array>().unwrap();
            eval_float_col(len, ancestor_nulls, a, predicate, null_allowed, |i| {
                a.value(i).to_f64()
            })
        }
        DataType::Float32 => {
            let a = array.as_any().downcast_ref::<Float32Array>().unwrap();
            eval_float_col(len, ancestor_nulls, a, predicate, null_allowed, |i| {
                f64::from(a.value(i))
            })
        }
        DataType::Float64 => {
            let a = array.as_any().downcast_ref::<Float64Array>().unwrap();
            eval_float_col(len, ancestor_nulls, a, predicate, null_allowed, |i| {
                a.value(i)
            })
        }
        // Decimals: exact unscaled signed comparison supporting Int32/Int64/Int128
        // and big-endian signed Bytes (including empty bytes == 0).
        DataType::Decimal32(_, _) => {
            let a = array.as_any().downcast_ref::<Decimal32Array>().unwrap();
            eval_decimal_col(len, ancestor_nulls, a, predicate, null_allowed, |i| {
                i256::from_i128(i128::from(a.value(i)))
            })
        }
        DataType::Decimal64(_, _) => {
            let a = array.as_any().downcast_ref::<Decimal64Array>().unwrap();
            eval_decimal_col(len, ancestor_nulls, a, predicate, null_allowed, |i| {
                i256::from_i128(i128::from(a.value(i)))
            })
        }
        DataType::Decimal128(_, _) => {
            let a = array.as_any().downcast_ref::<Decimal128Array>().unwrap();
            eval_decimal_col(len, ancestor_nulls, a, predicate, null_allowed, |i| {
                i256::from_i128(a.value(i))
            })
        }
        DataType::Decimal256(_, _) => {
            let a = array.as_any().downcast_ref::<Decimal256Array>().unwrap();
            eval_decimal_col(len, ancestor_nulls, a, predicate, null_allowed, |i| {
                a.value(i)
            })
        }
        // Strings & binaries (including views and FixedSizeBinary): unsigned byte order.
        DataType::Utf8 => {
            let a = array.as_any().downcast_ref::<StringArray>().unwrap();
            eval_bytes_col(len, ancestor_nulls, a, predicate, null_allowed, true, |i| {
                a.value(i).as_bytes()
            })
        }
        DataType::LargeUtf8 => {
            let a = array.as_any().downcast_ref::<LargeStringArray>().unwrap();
            eval_bytes_col(len, ancestor_nulls, a, predicate, null_allowed, true, |i| {
                a.value(i).as_bytes()
            })
        }
        DataType::Utf8View => {
            let a = array.as_any().downcast_ref::<StringViewArray>().unwrap();
            eval_bytes_col(len, ancestor_nulls, a, predicate, null_allowed, true, |i| {
                a.value(i).as_bytes()
            })
        }
        DataType::Binary => {
            let a = array.as_any().downcast_ref::<BinaryArray>().unwrap();
            eval_bytes_col(
                len,
                ancestor_nulls,
                a,
                predicate,
                null_allowed,
                false,
                |i| a.value(i),
            )
        }
        DataType::LargeBinary => {
            let a = array.as_any().downcast_ref::<LargeBinaryArray>().unwrap();
            eval_bytes_col(
                len,
                ancestor_nulls,
                a,
                predicate,
                null_allowed,
                false,
                |i| a.value(i),
            )
        }
        DataType::BinaryView => {
            let a = array.as_any().downcast_ref::<BinaryViewArray>().unwrap();
            eval_bytes_col(
                len,
                ancestor_nulls,
                a,
                predicate,
                null_allowed,
                false,
                |i| a.value(i),
            )
        }
        DataType::FixedSizeBinary(_) => {
            let a = array
                .as_any()
                .downcast_ref::<FixedSizeBinaryArray>()
                .unwrap();
            eval_bytes_col(
                len,
                ancestor_nulls,
                a,
                predicate,
                null_allowed,
                false,
                |i| a.value(i),
            )
        }
        DataType::Interval(IntervalUnit::YearMonth) => eval_int_prim::<IntervalYearMonthType>(
            array,
            ancestor_nulls,
            predicate,
            null_allowed,
            i128::from,
        ),
        DataType::Interval(IntervalUnit::DayTime) => {
            validate_bytes_pred(predicate, false)?;
            let a = array
                .as_any()
                .downcast_ref::<IntervalDayTimeArray>()
                .unwrap();
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                if a.is_null(i) || ancestor_nulls.is_some_and(|n| n.is_null(i)) {
                    out.push(null_allowed);
                } else {
                    let v = a.value(i);
                    let mut b = [0u8; 8];
                    b[..4].copy_from_slice(&v.days.to_le_bytes());
                    b[4..].copy_from_slice(&v.milliseconds.to_le_bytes());
                    out.push(eval_bytes_pred(&b, predicate, false)?);
                }
            }
            Ok(out)
        }
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "reference evaluator does not support Predicate on DataType::{other:?}"
        ))),
    }
}

fn eval_dict<K: ArrowDictionaryKeyType>(
    array: &dyn Array,
    ancestor_nulls: Option<&NullBuffer>,
    predicate: &Predicate,
    null_allowed: bool,
) -> Result<Vec<bool>> {
    let dict = array
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .expect("dictionary downcast");
    let val_mask = eval_predicate_on_array(dict.values().as_ref(), None, predicate, null_allowed)?;
    let len = dict.len();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if ancestor_nulls.is_some_and(|n| n.is_null(i)) || dict.is_null(i) {
            out.push(null_allowed);
        } else {
            let key = dict.keys().value(i).as_usize();
            out.push(val_mask[key]);
        }
    }
    Ok(out)
}

fn eval_int_prim<T: ArrowPrimitiveType>(
    array: &dyn Array,
    ancestor_nulls: Option<&NullBuffer>,
    predicate: &Predicate,
    null_allowed: bool,
    to_i128: fn(T::Native) -> i128,
) -> Result<Vec<bool>> {
    let a = array
        .as_any()
        .downcast_ref::<PrimitiveArray<T>>()
        .expect("primitive downcast");
    eval_ord_col(
        a.len(),
        ancestor_nulls,
        a,
        predicate,
        null_allowed,
        |i| to_i128(a.value(i)),
        scalar_as_i128,
    )
}

fn eval_ord_col<V: Ord>(
    len: usize,
    ancestor_nulls: Option<&NullBuffer>,
    array: &dyn Array,
    predicate: &Predicate,
    null_allowed: bool,
    get: impl Fn(usize) -> V,
    parse_scalar: fn(&ScalarValue) -> Result<V>,
) -> Result<Vec<bool>> {
    // Parse scalar(s) up front so type mismatches fail even on all-null/empty arrays.
    enum Parsed<V> {
        Eq(V),
        NotEq(V),
        Range(Option<(V, bool)>, Option<(V, bool)>),
        In(Vec<V>),
        NotIn(Vec<V>),
    }
    let parsed = match predicate {
        Predicate::Eq(s) => Parsed::Eq(parse_scalar(s)?),
        Predicate::NotEq(s) => Parsed::NotEq(parse_scalar(s)?),
        Predicate::Range { lower, upper } => Parsed::Range(
            lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((parse_scalar(s)?, *inc)))
                .transpose()?,
            upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((parse_scalar(s)?, *inc)))
                .transpose()?,
        ),
        Predicate::In(vs) => Parsed::In(vs.iter().map(parse_scalar).collect::<Result<Vec<_>>>()?),
        Predicate::NotIn(vs) => {
            Parsed::NotIn(vs.iter().map(parse_scalar).collect::<Result<Vec<_>>>()?)
        }
        Predicate::StartsWith(_)
        | Predicate::EndsWith(_)
        | Predicate::Contains(_)
        | Predicate::NotContains(_)
        | Predicate::Like { .. } => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "string/binary predicate not valid for {:?}",
                array.data_type()
            )));
        }
        Predicate::IsNull | Predicate::IsNotNull => unreachable!(),
        other => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "unsupported Predicate: {other:?}"
            )));
        }
    };

    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if array.is_null(i) || ancestor_nulls.is_some_and(|n| n.is_null(i)) {
            out.push(null_allowed);
            continue;
        }
        let v = get(i);
        let pass = match &parsed {
            Parsed::Eq(rhs) => v == *rhs,
            Parsed::NotEq(rhs) => v != *rhs,
            Parsed::Range(lower, upper) => {
                let lo_ok = match lower {
                    None => true,
                    Some((lo, true)) => v >= *lo,
                    Some((lo, false)) => v > *lo,
                };
                let hi_ok = match upper {
                    None => true,
                    Some((hi, true)) => v <= *hi,
                    Some((hi, false)) => v < *hi,
                };
                lo_ok && hi_ok
            }
            Parsed::In(set) => set.contains(&v),
            Parsed::NotIn(set) => set.iter().all(|rhs| v != *rhs),
        };
        out.push(pass);
    }
    Ok(out)
}

/// Evaluates a predicate on a floating-point column widened losslessly to `f64`
/// using `par1`'s SQL float semantics (NEVER `arrow_ord::cmp`).
fn eval_float_col(
    len: usize,
    ancestor_nulls: Option<&NullBuffer>,
    array: &dyn Array,
    predicate: &Predicate,
    null_allowed: bool,
    get: impl Fn(usize) -> f64,
) -> Result<Vec<bool>> {
    enum ParsedFloat {
        Eq(f64),
        NotEq(f64),
        Range(Option<(f64, bool)>, Option<(f64, bool)>),
        In(Vec<f64>),
        NotIn(Vec<f64>),
    }
    let parsed = match predicate {
        Predicate::Eq(s) => ParsedFloat::Eq(scalar_as_f64(s)?),
        Predicate::NotEq(s) => ParsedFloat::NotEq(scalar_as_f64(s)?),
        Predicate::Range { lower, upper } => ParsedFloat::Range(
            lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_f64(s)?, *inc)))
                .transpose()?,
            upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_f64(s)?, *inc)))
                .transpose()?,
        ),
        Predicate::In(vs) => {
            ParsedFloat::In(vs.iter().map(scalar_as_f64).collect::<Result<Vec<_>>>()?)
        }
        Predicate::NotIn(vs) => {
            ParsedFloat::NotIn(vs.iter().map(scalar_as_f64).collect::<Result<Vec<_>>>()?)
        }
        Predicate::StartsWith(_)
        | Predicate::EndsWith(_)
        | Predicate::Contains(_)
        | Predicate::NotContains(_)
        | Predicate::Like { .. } => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "string/binary predicate not valid for {:?}",
                array.data_type()
            )));
        }
        Predicate::IsNull | Predicate::IsNotNull => unreachable!(),
        other => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "unsupported Predicate: {other:?}"
            )));
        }
    };

    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if array.is_null(i) || ancestor_nulls.is_some_and(|n| n.is_null(i)) {
            out.push(null_allowed);
            continue;
        }
        let v = get(i);
        // IEEE 754 operators implement par1 SQL semantics directly:
        // -0.0 == +0.0 is true; NaN fails Eq/Range/In and passes NotEq/NotIn.
        let pass = match &parsed {
            ParsedFloat::Eq(rhs) => v == *rhs,
            ParsedFloat::NotEq(rhs) => v != *rhs,
            ParsedFloat::Range(lower, upper) => {
                if v.is_nan() {
                    false
                } else {
                    let lo_ok = match lower {
                        None => true,
                        Some((lo, true)) => v >= *lo,
                        Some((lo, false)) => v > *lo,
                    };
                    let hi_ok = match upper {
                        None => true,
                        Some((hi, true)) => v <= *hi,
                        Some((hi, false)) => v < *hi,
                    };
                    lo_ok && hi_ok
                }
            }
            ParsedFloat::In(set) => set.contains(&v),
            ParsedFloat::NotIn(set) => set.iter().all(|&rhs| v != rhs),
        };
        out.push(pass);
    }
    Ok(out)
}

/// Arbitrary-precision signed unscaled decimal scalar compared against `i256`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecimalScalar {
    /// Strictly less than `i256::MIN`.
    BelowMin,
    /// Exact `i256` value.
    InRange(i256),
    /// Strictly greater than `i256::MAX`.
    AboveMax,
}

impl DecimalScalar {
    fn cmp_value(self, lhs: i256) -> Ordering {
        match self {
            Self::BelowMin => Ordering::Greater,
            Self::InRange(rhs) => lhs.cmp(&rhs),
            Self::AboveMax => Ordering::Less,
        }
    }
}

/// Decodes a signed two's-complement big-endian byte slice into a
/// `DecimalScalar`. An empty slice represents `0`.
fn parse_be_signed_decimal(bytes: &[u8]) -> DecimalScalar {
    if bytes.is_empty() {
        return DecimalScalar::InRange(i256::ZERO);
    }
    let negative = (bytes[0] & 0x80) != 0;
    let pad = if negative { 0xFF } else { 0x00 };
    // Strip redundant leading sign-extension bytes while preserving the sign bit.
    let mut start = 0;
    while start + 1 < bytes.len()
        && bytes[start] == pad
        && ((bytes[start + 1] & 0x80) != 0) == negative
    {
        start += 1;
    }
    let trimmed = &bytes[start..];
    if trimmed.len() > 32 {
        return if negative {
            DecimalScalar::BelowMin
        } else {
            DecimalScalar::AboveMax
        };
    }
    let mut buf = [pad; 32];
    buf[32 - trimmed.len()..].copy_from_slice(trimmed);
    DecimalScalar::InRange(i256::from_be_bytes(buf))
}

fn scalar_as_decimal(s: &ScalarValue) -> Result<DecimalScalar> {
    match s {
        ScalarValue::Int32(v) => Ok(DecimalScalar::InRange(i256::from_i128(i128::from(*v)))),
        ScalarValue::Int64(v) => Ok(DecimalScalar::InRange(i256::from_i128(i128::from(*v)))),
        ScalarValue::Int128(v) => Ok(DecimalScalar::InRange(i256::from_i128(*v))),
        ScalarValue::Bytes(b) => Ok(parse_be_signed_decimal(b)),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "cannot compare Decimal column against {other:?}"
        ))),
    }
}

fn eval_decimal_col(
    len: usize,
    ancestor_nulls: Option<&NullBuffer>,
    array: &dyn Array,
    predicate: &Predicate,
    null_allowed: bool,
    get: impl Fn(usize) -> i256,
) -> Result<Vec<bool>> {
    enum ParsedDec {
        Eq(DecimalScalar),
        NotEq(DecimalScalar),
        Range(Option<(DecimalScalar, bool)>, Option<(DecimalScalar, bool)>),
        In(Vec<DecimalScalar>),
        NotIn(Vec<DecimalScalar>),
    }
    let parsed = match predicate {
        Predicate::Eq(s) => ParsedDec::Eq(scalar_as_decimal(s)?),
        Predicate::NotEq(s) => ParsedDec::NotEq(scalar_as_decimal(s)?),
        Predicate::Range { lower, upper } => ParsedDec::Range(
            lower
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_decimal(s)?, *inc)))
                .transpose()?,
            upper
                .as_ref()
                .map(|(s, inc)| Ok::<_, ParquetError>((scalar_as_decimal(s)?, *inc)))
                .transpose()?,
        ),
        Predicate::In(vs) => ParsedDec::In(
            vs.iter()
                .map(scalar_as_decimal)
                .collect::<Result<Vec<_>>>()?,
        ),
        Predicate::NotIn(vs) => ParsedDec::NotIn(
            vs.iter()
                .map(scalar_as_decimal)
                .collect::<Result<Vec<_>>>()?,
        ),
        Predicate::StartsWith(_)
        | Predicate::EndsWith(_)
        | Predicate::Contains(_)
        | Predicate::NotContains(_)
        | Predicate::Like { .. } => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "string/binary predicate not valid for {:?}",
                array.data_type()
            )));
        }
        Predicate::IsNull | Predicate::IsNotNull => unreachable!(),
        other => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "unsupported Predicate: {other:?}"
            )));
        }
    };

    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if array.is_null(i) || ancestor_nulls.is_some_and(|n| n.is_null(i)) {
            out.push(null_allowed);
            continue;
        }
        let v = get(i);
        let pass = match &parsed {
            ParsedDec::Eq(rhs) => rhs.cmp_value(v) == Ordering::Equal,
            ParsedDec::NotEq(rhs) => rhs.cmp_value(v) != Ordering::Equal,
            ParsedDec::Range(lower, upper) => {
                let lo_ok = match lower {
                    None => true,
                    Some((lo, true)) => lo.cmp_value(v) != Ordering::Less,
                    Some((lo, false)) => lo.cmp_value(v) == Ordering::Greater,
                };
                let hi_ok = match upper {
                    None => true,
                    Some((hi, true)) => hi.cmp_value(v) != Ordering::Greater,
                    Some((hi, false)) => hi.cmp_value(v) == Ordering::Less,
                };
                lo_ok && hi_ok
            }
            ParsedDec::In(set) => set.iter().any(|rhs| rhs.cmp_value(v) == Ordering::Equal),
            ParsedDec::NotIn(set) => set.iter().all(|rhs| rhs.cmp_value(v) != Ordering::Equal),
        };
        out.push(pass);
    }
    Ok(out)
}

fn eval_bytes_col<'a>(
    len: usize,
    ancestor_nulls: Option<&NullBuffer>,
    array: &'a dyn Array,
    predicate: &Predicate,
    null_allowed: bool,
    utf8: bool,
    get: impl Fn(usize) -> &'a [u8],
) -> Result<Vec<bool>> {
    // Validate predicate scalar types eagerly even if `len == 0` or all nulls.
    validate_bytes_pred(predicate, utf8)?;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        if array.is_null(i) || ancestor_nulls.is_some_and(|n| n.is_null(i)) {
            out.push(null_allowed);
            continue;
        }
        out.push(eval_bytes_pred(get(i), predicate, utf8)?);
    }
    Ok(out)
}

fn validate_bytes_pred(predicate: &Predicate, utf8: bool) -> Result<()> {
    match predicate {
        Predicate::Eq(s) | Predicate::NotEq(s) => {
            scalar_as_bytes(s)?;
        }
        Predicate::Range { lower, upper } => {
            if let Some((s, _)) = lower {
                scalar_as_bytes(s)?;
            }
            if let Some((s, _)) = upper {
                scalar_as_bytes(s)?;
            }
        }
        Predicate::In(vs) | Predicate::NotIn(vs) => {
            for s in vs.iter() {
                scalar_as_bytes(s)?;
            }
        }
        Predicate::StartsWith(_)
        | Predicate::EndsWith(_)
        | Predicate::Contains(_)
        | Predicate::NotContains(_) => {}
        Predicate::Like {
            pattern, escape, ..
        } => {
            if utf8 {
                if escape.is_some_and(|e| e >= 0x80) {
                    return Err(ParquetError::invalid_input(
                        "LIKE escape byte must be ASCII for UTF-8 columns",
                    ));
                }
                if std::str::from_utf8(pattern).is_err() {
                    return Err(ParquetError::invalid_input(
                        "LIKE pattern must be valid UTF-8 for UTF-8 columns",
                    ));
                }
            }
        }
        Predicate::IsNull | Predicate::IsNotNull => unreachable!(),
        other => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "unsupported Predicate: {other:?}"
            )));
        }
    }
    Ok(())
}

fn eval_bytes_pred(val: &[u8], predicate: &Predicate, utf8: bool) -> Result<bool> {
    Ok(match predicate {
        Predicate::Eq(s) => val == scalar_as_bytes(s)?,
        Predicate::NotEq(s) => val != scalar_as_bytes(s)?,
        Predicate::Range { lower, upper } => {
            let lo_ok = match lower {
                None => true,
                Some((s, true)) => val >= scalar_as_bytes(s)?,
                Some((s, false)) => val > scalar_as_bytes(s)?,
            };
            let hi_ok = match upper {
                None => true,
                Some((s, true)) => val <= scalar_as_bytes(s)?,
                Some((s, false)) => val < scalar_as_bytes(s)?,
            };
            lo_ok && hi_ok
        }
        Predicate::In(vs) => {
            for s in vs.iter() {
                if val == scalar_as_bytes(s)? {
                    return Ok(true);
                }
            }
            false
        }
        Predicate::NotIn(vs) => {
            for s in vs.iter() {
                if val == scalar_as_bytes(s)? {
                    return Ok(false);
                }
            }
            true
        }
        Predicate::StartsWith(prefix) => val.starts_with(prefix.as_ref()),
        Predicate::EndsWith(suffix) => val.ends_with(suffix.as_ref()),
        Predicate::Contains(needle) => ref_contains(val, needle.as_ref()),
        Predicate::NotContains(needle) => !ref_contains(val, needle.as_ref()),
        Predicate::Like {
            pattern,
            escape,
            negated,
        } => ref_like_matches(val, pattern.as_ref(), *escape, utf8) != *negated,
        Predicate::IsNull | Predicate::IsNotNull => unreachable!(),
        other => {
            return Err(ParquetError::invalid_input_fmt(format_args!(
                "unsupported Predicate: {other:?}"
            )));
        }
    })
}

fn ref_contains(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

fn ref_like_matches(haystack: &[u8], pattern: &[u8], escape: Option<u8>, utf8: bool) -> bool {
    #[derive(Clone, Copy)]
    enum Tok<T> {
        Lit(T),
        AnyZeroOrMore,
        AnyOne,
    }
    fn dp_match<T: Eq + Copy>(s: &[T], toks: &[Tok<T>]) -> bool {
        let mut prev = vec![false; s.len() + 1];
        prev[0] = true;
        for &tok in toks {
            let mut next = vec![false; s.len() + 1];
            match tok {
                Tok::AnyZeroOrMore => {
                    let mut seen = false;
                    for j in 0..=s.len() {
                        seen |= prev[j];
                        next[j] = seen;
                    }
                }
                Tok::AnyOne => {
                    next[1..=s.len()].copy_from_slice(&prev[..s.len()]);
                }
                Tok::Lit(c) => {
                    for j in 0..s.len() {
                        if prev[j] && s[j] == c {
                            next[j + 1] = true;
                        }
                    }
                }
            }
            prev = next;
        }
        prev[s.len()]
    }

    if utf8 {
        let s: Vec<char> = std::str::from_utf8(haystack)
            .expect("UTF-8 column value")
            .chars()
            .collect();
        let p_chars: Vec<char> = std::str::from_utf8(pattern)
            .expect("validated UTF-8 pattern")
            .chars()
            .collect();
        let esc = escape.map(char::from);
        let mut toks = Vec::with_capacity(p_chars.len());
        let mut i = 0;
        while i < p_chars.len() {
            let c = p_chars[i];
            if esc == Some(c) {
                i += 1;
                if i < p_chars.len() {
                    toks.push(Tok::Lit(p_chars[i]));
                    i += 1;
                } else {
                    toks.push(Tok::Lit(c));
                }
            } else if c == '%' {
                toks.push(Tok::AnyZeroOrMore);
                i += 1;
            } else if c == '_' {
                toks.push(Tok::AnyOne);
                i += 1;
            } else {
                toks.push(Tok::Lit(c));
                i += 1;
            }
        }
        dp_match(&s, &toks)
    } else {
        let mut toks = Vec::with_capacity(pattern.len());
        let mut i = 0;
        while i < pattern.len() {
            let b = pattern[i];
            if escape == Some(b) {
                i += 1;
                if i < pattern.len() {
                    toks.push(Tok::Lit(pattern[i]));
                    i += 1;
                } else {
                    toks.push(Tok::Lit(b));
                }
            } else if b == b'%' {
                toks.push(Tok::AnyZeroOrMore);
                i += 1;
            } else if b == b'_' {
                toks.push(Tok::AnyOne);
                i += 1;
            } else {
                toks.push(Tok::Lit(b));
                i += 1;
            }
        }
        dp_match(haystack, &toks)
    }
}

fn scalar_as_bool(s: &ScalarValue) -> Result<bool> {
    match s {
        ScalarValue::Bool(b) => Ok(*b),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "cannot compare Boolean column against {other:?}"
        ))),
    }
}

fn scalar_as_i128(s: &ScalarValue) -> Result<i128> {
    match s {
        ScalarValue::Int32(v) => Ok(i128::from(*v)),
        ScalarValue::Int64(v) => Ok(i128::from(*v)),
        ScalarValue::Int128(v) => Ok(*v),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "cannot compare integer/temporal column against {other:?}"
        ))),
    }
}

fn scalar_as_f64(s: &ScalarValue) -> Result<f64> {
    match s {
        ScalarValue::Float32(v) => Ok(f64::from(*v)),
        ScalarValue::Float64(v) => Ok(*v),
        ScalarValue::Bytes(b) if b.len() == 2 => Ok(F16::from_le_bytes([b[0], b[1]]).to_f64()),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "cannot compare float column against {other:?}"
        ))),
    }
}

fn scalar_as_bytes(s: &ScalarValue) -> Result<&[u8]> {
    match s {
        ScalarValue::Bytes(b) => Ok(b.as_ref()),
        other => Err(ParquetError::invalid_input_fmt(format_args!(
            "cannot compare string/binary column against {other:?}"
        ))),
    }
}

fn resolve_projected_schema(metadata: &ParquetFile, columns: &Columns) -> Result<SchemaRef> {
    let scan = metadata.scan(ScanOptions::new().with_columns(columns.clone()))?;
    Ok(Arc::clone(scan.schema()))
}

fn project_batch(full: &RecordBatch, target_schema: &SchemaRef) -> Result<RecordBatch> {
    if target_schema.fields().is_empty() {
        return RecordBatch::try_new_with_options(
            Arc::clone(target_schema),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(full.num_rows())),
        )
        .map_err(|e| ParquetError::general(e.to_string()));
    }

    let full_schema = full.schema();
    let mut columns = Vec::with_capacity(target_schema.fields().len());
    let mut cursor = 0usize;
    for target_field in target_schema.fields() {
        let pos = full_schema.fields()[cursor..]
            .iter()
            .position(|f| f.name() == target_field.name())
            .map(|rel| cursor + rel)
            .ok_or_else(|| {
                ParquetError::invalid_input_fmt(format_args!(
                    "projected field {:?} not found in full batch schema",
                    target_field.name()
                ))
            })?;
        cursor = pos + 1;
        columns.push(project_array(full.column(pos), target_field.data_type())?);
    }

    RecordBatch::try_new(Arc::clone(target_schema), columns)
        .map_err(|e| ParquetError::general(e.to_string()))
}

fn project_array(array: &ArrayRef, target_dt: &DataType) -> Result<ArrayRef> {
    if array.data_type() == target_dt {
        return Ok(Arc::clone(array));
    }
    match (array.data_type(), target_dt) {
        (DataType::Struct(src_fields), DataType::Struct(dst_fields)) => {
            let s = array.as_any().downcast_ref::<StructArray>().unwrap();
            let mut children = Vec::with_capacity(dst_fields.len());
            let mut cursor = 0usize;
            for dst_f in dst_fields {
                let pos = src_fields[cursor..]
                    .iter()
                    .position(|f| f.name() == dst_f.name())
                    .map(|rel| cursor + rel)
                    .ok_or_else(|| {
                        ParquetError::invalid_input_fmt(format_args!(
                            "projected struct child {:?} not found",
                            dst_f.name()
                        ))
                    })?;
                cursor = pos + 1;
                children.push(project_array(s.column(pos), dst_f.data_type())?);
            }
            let out = StructArray::try_new(dst_fields.clone(), children, s.nulls().cloned())
                .map_err(|e| ParquetError::general(e.to_string()))?;
            Ok(Arc::new(out))
        }
        (DataType::List(_), DataType::List(dst_item)) => {
            let list = array.as_any().downcast_ref::<ListArray>().unwrap();
            let values = project_array(list.values(), dst_item.data_type())?;
            let out = ListArray::try_new(
                Arc::clone(dst_item),
                list.offsets().clone(),
                values,
                list.nulls().cloned(),
            )
            .map_err(|e| ParquetError::general(e.to_string()))?;
            Ok(Arc::new(out))
        }
        (DataType::LargeList(_), DataType::LargeList(dst_item)) => {
            let list = array.as_any().downcast_ref::<LargeListArray>().unwrap();
            let values = project_array(list.values(), dst_item.data_type())?;
            let out = LargeListArray::try_new(
                Arc::clone(dst_item),
                list.offsets().clone(),
                values,
                list.nulls().cloned(),
            )
            .map_err(|e| ParquetError::general(e.to_string()))?;
            Ok(Arc::new(out))
        }
        (DataType::FixedSizeList(_, src_n), DataType::FixedSizeList(dst_item, dst_n))
            if src_n == dst_n =>
        {
            let list = array.as_any().downcast_ref::<FixedSizeListArray>().unwrap();
            let values = project_array(list.values(), dst_item.data_type())?;
            let out = FixedSizeListArray::try_new(
                Arc::clone(dst_item),
                *dst_n,
                values,
                list.nulls().cloned(),
            )
            .map_err(|e| ParquetError::general(e.to_string()))?;
            Ok(Arc::new(out))
        }
        (DataType::Map(_, _), DataType::Map(dst_entries, dst_sorted)) => {
            let map = array.as_any().downcast_ref::<MapArray>().unwrap();
            let entries_arr: ArrayRef = Arc::new(map.entries().clone());
            let proj_entries = project_array(&entries_arr, dst_entries.data_type())?;
            let struct_entries = proj_entries
                .as_any()
                .downcast_ref::<StructArray>()
                .unwrap()
                .clone();
            let out = MapArray::try_new(
                Arc::clone(dst_entries),
                map.offsets().clone(),
                struct_entries,
                map.nulls().cloned(),
                *dst_sorted,
            )
            .map_err(|e| ParquetError::general(e.to_string()))?;
            Ok(Arc::new(out))
        }
        (src, dst) => Err(ParquetError::invalid_input_fmt(format_args!(
            "cannot project array from {src:?} to {dst:?}"
        ))),
    }
}

fn take_batch(batch: &RecordBatch, indices: &[usize]) -> Result<RecordBatch> {
    if batch.num_columns() == 0 {
        return RecordBatch::try_new_with_options(
            batch.schema(),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(indices.len())),
        )
        .map_err(|e| ParquetError::general(e.to_string()));
    }
    let cols: Vec<ArrayRef> = batch
        .columns()
        .iter()
        .map(|col| take_array(col, indices))
        .collect();
    RecordBatch::try_new(batch.schema(), cols).map_err(|e| ParquetError::general(e.to_string()))
}

/// Gathers rows at `indices` from `array`, preserving float bit patterns
/// (`-0.0`) and `StructArray` parent validity + child slots verbatim.
pub fn take_array(array: &ArrayRef, indices: &[usize]) -> ArrayRef {
    match array.data_type() {
        DataType::Null => Arc::new(NullArray::new(indices.len())),
        DataType::Struct(fields) => {
            let s = array.as_any().downcast_ref::<StructArray>().unwrap();
            let nulls = s.nulls().and_then(|n| {
                let mut b = NullBufferBuilder::new(indices.len());
                for &idx in indices {
                    b.append(n.is_valid(idx));
                }
                b.finish()
            });
            let children: Vec<ArrayRef> =
                s.columns().iter().map(|c| take_array(c, indices)).collect();
            Arc::new(
                StructArray::try_new(fields.clone(), children, nulls)
                    .expect("take_array StructArray"),
            )
        }
        _ => {
            let data = array.to_data();
            let mut mutable = MutableArrayData::new(vec![&data], false, indices.len());
            // Coalesce contiguous runs for efficiency.
            let mut i = 0;
            while i < indices.len() {
                let start = indices[i];
                let mut end = start + 1;
                i += 1;
                while i < indices.len() && indices[i] == end {
                    end += 1;
                    i += 1;
                }
                mutable
                    .try_extend(0, start, end)
                    .expect("take_array extend");
            }
            make_array(mutable.freeze())
        }
    }
}

fn concat_batches(schema: &SchemaRef, batches: &[RecordBatch]) -> RecordBatch {
    if batches.len() == 1 {
        return batches[0].clone();
    }
    if schema.fields().is_empty() {
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        return RecordBatch::try_new_with_options(
            Arc::clone(schema),
            Vec::new(),
            &RecordBatchOptions::new().with_row_count(Some(rows)),
        )
        .expect("concat empty-schema batches");
    }
    let cols: Vec<ArrayRef> = (0..schema.fields().len())
        .map(|c| {
            let parts: Vec<ArrayRef> = batches.iter().map(|b| Arc::clone(b.column(c))).collect();
            concat_arrays(&parts)
        })
        .collect();
    RecordBatch::try_new(Arc::clone(schema), cols).expect("concat RecordBatches")
}

fn concat_arrays(arrays: &[ArrayRef]) -> ArrayRef {
    assert!(!arrays.is_empty());
    if arrays.len() == 1 {
        return Arc::clone(&arrays[0]);
    }
    match arrays[0].data_type() {
        DataType::Null => {
            let total: usize = arrays.iter().map(|a| a.len()).sum();
            Arc::new(NullArray::new(total))
        }
        DataType::Struct(fields) => {
            let total: usize = arrays.iter().map(|a| a.len()).sum();
            let any_nulls = arrays.iter().any(|a| a.nulls().is_some());
            let nulls = any_nulls.then(|| {
                let mut b = BooleanBufferBuilder::new(total);
                for a in arrays {
                    match a.nulls() {
                        Some(n) => b.append_buffer(n.inner()),
                        None => b.append_n(a.len(), true),
                    }
                }
                NullBuffer::new(b.finish())
            });
            let children: Vec<ArrayRef> = (0..fields.len())
                .map(|c| {
                    let parts: Vec<ArrayRef> = arrays
                        .iter()
                        .map(|a| {
                            Arc::clone(a.as_any().downcast_ref::<StructArray>().unwrap().column(c))
                        })
                        .collect();
                    concat_arrays(&parts)
                })
                .collect();
            Arc::new(
                StructArray::try_new(fields.clone(), children, nulls).expect("concat StructArray"),
            )
        }
        DataType::Dictionary(key_type, _) => match key_type.as_ref() {
            DataType::Int8 => concat_dict::<Int8Type>(arrays),
            DataType::Int16 => concat_dict::<Int16Type>(arrays),
            DataType::Int32 => concat_dict::<Int32Type>(arrays),
            DataType::Int64 => concat_dict::<Int64Type>(arrays),
            DataType::UInt8 => concat_dict::<UInt8Type>(arrays),
            DataType::UInt16 => concat_dict::<UInt16Type>(arrays),
            DataType::UInt32 => concat_dict::<UInt32Type>(arrays),
            DataType::UInt64 => concat_dict::<UInt64Type>(arrays),
            other => panic!("unsupported dictionary key type {other:?}"),
        },
        _ => {
            let array_data: Vec<_> = arrays.iter().map(|a| a.to_data()).collect();
            let refs: Vec<&_> = array_data.iter().collect();
            let total: usize = arrays.iter().map(|a| a.len()).sum();
            let mut mutable = MutableArrayData::new(refs, false, total);
            for (idx, a) in arrays.iter().enumerate() {
                mutable
                    .try_extend(idx, 0, a.len())
                    .expect("concat_arrays extend");
            }
            make_array(mutable.freeze())
        }
    }
}

fn concat_dict<K: ArrowDictionaryKeyType>(arrays: &[ArrayRef]) -> ArrayRef {
    let dicts: Vec<&DictionaryArray<K>> = arrays
        .iter()
        .map(|a| a.as_any().downcast_ref::<DictionaryArray<K>>().unwrap())
        .collect();
    let total_rows: usize = dicts.iter().map(|d| d.len()).sum();
    let val_parts: Vec<ArrayRef> = dicts.iter().map(|d| Arc::clone(d.values())).collect();
    let combined_values = concat_arrays(&val_parts);

    let mut keys: Vec<Option<K::Native>> = Vec::with_capacity(total_rows);
    let mut val_offset = 0usize;
    for d in &dicts {
        for i in 0..d.len() {
            if d.is_null(i) {
                keys.push(None);
            } else {
                let k = d.keys().value(i).as_usize() + val_offset;
                keys.push(Some(
                    K::Native::from_usize(k).expect("dictionary key fits in key type"),
                ));
            }
        }
        val_offset += d.values().len();
    }
    let key_array = PrimitiveArray::<K>::from_iter(keys);
    Arc::new(
        DictionaryArray::<K>::try_new(key_array, combined_values).expect("concat DictionaryArray"),
    )
}

/// Asserts that `actual` and `expected` yield identical rows across arbitrary
/// batch boundaries, including bit-exact float sign bits (`-0.0` vs `+0.0`).
pub fn assert_batches_eq_exact(actual: &[RecordBatch], expected: &[RecordBatch], context: &str) {
    let count = |bs: &[RecordBatch]| bs.iter().map(RecordBatch::num_rows).sum::<usize>();
    assert_eq!(
        count(actual),
        count(expected),
        "total row count mismatch: {context}"
    );
    let (mut i, mut at_i, mut j, mut at_j) = (0, 0, 0, 0);
    while i < actual.len() && j < expected.len() {
        let (a, b) = (&actual[i], &expected[j]);
        assert_eq!(a.num_columns(), b.num_columns(), "column count: {context}");
        let n = (a.num_rows() - at_i).min(b.num_rows() - at_j);
        for c in 0..a.num_columns() {
            let x = a.column(c).slice(at_i, n);
            let y = b.column(c).slice(at_j, n);
            assert_arrays_eq_exact(&x, &y, &format!("{context} (col {c})"));
        }
        at_i += n;
        at_j += n;
        if at_i == a.num_rows() {
            (i, at_i) = (i + 1, 0);
        }
        if at_j == b.num_rows() {
            (j, at_j) = (j + 1, 0);
        }
    }
}

/// Asserts array equality including bit-exact float comparison on valid slots.
pub fn assert_arrays_eq_exact(actual: &ArrayRef, expected: &ArrayRef, context: &str) {
    assert_eq!(actual.data_type(), expected.data_type(), "{context}");
    assert_eq!(actual.len(), expected.len(), "{context}");
    assert_eq!(actual.as_ref(), expected.as_ref(), "{context}");
    assert_float_bits_eq(actual, expected, None, context);
}

fn assert_float_bits_eq(
    actual: &ArrayRef,
    expected: &ArrayRef,
    ancestor_nulls: Option<&NullBuffer>,
    context: &str,
) {
    let valid = |a: &dyn Array, row: usize| {
        a.is_valid(row) && ancestor_nulls.is_none_or(|n| n.is_valid(row))
    };
    match actual.data_type() {
        DataType::Float16 => {
            let a = actual.as_any().downcast_ref::<Float16Array>().unwrap();
            let b = expected.as_any().downcast_ref::<Float16Array>().unwrap();
            for row in 0..a.len() {
                if valid(a, row) {
                    assert_eq!(
                        a.value(row).to_bits(),
                        b.value(row).to_bits(),
                        "Float16 bit mismatch at row {row}: {context}"
                    );
                }
            }
        }
        DataType::Float32 => {
            let a = actual.as_any().downcast_ref::<Float32Array>().unwrap();
            let b = expected.as_any().downcast_ref::<Float32Array>().unwrap();
            for row in 0..a.len() {
                if valid(a, row) {
                    assert_eq!(
                        a.value(row).to_bits(),
                        b.value(row).to_bits(),
                        "Float32 bit mismatch at row {row}: {context}"
                    );
                }
            }
        }
        DataType::Float64 => {
            let a = actual.as_any().downcast_ref::<Float64Array>().unwrap();
            let b = expected.as_any().downcast_ref::<Float64Array>().unwrap();
            for row in 0..a.len() {
                if valid(a, row) {
                    assert_eq!(
                        a.value(row).to_bits(),
                        b.value(row).to_bits(),
                        "Float64 bit mismatch at row {row}: {context}"
                    );
                }
            }
        }
        DataType::Struct(_) => {
            let a = actual.as_any().downcast_ref::<StructArray>().unwrap();
            let b = expected.as_any().downcast_ref::<StructArray>().unwrap();
            let combined = NullBuffer::union(ancestor_nulls, a.nulls());
            for c in 0..a.num_columns() {
                assert_float_bits_eq(
                    a.column(c),
                    b.column(c),
                    combined.as_ref(),
                    &format!("{context}.child[{c}]"),
                );
            }
        }
        DataType::List(_) => {
            let a = actual.as_any().downcast_ref::<ListArray>().unwrap();
            let b = expected.as_any().downcast_ref::<ListArray>().unwrap();
            for row in 0..a.len() {
                if valid(a, row) {
                    let av = a.value(row);
                    let bv = b.value(row);
                    assert_float_bits_eq(&av, &bv, None, &format!("{context}[{row}]"));
                }
            }
        }
        DataType::LargeList(_) => {
            let a = actual.as_any().downcast_ref::<LargeListArray>().unwrap();
            let b = expected.as_any().downcast_ref::<LargeListArray>().unwrap();
            for row in 0..a.len() {
                if valid(a, row) {
                    let av = a.value(row);
                    let bv = b.value(row);
                    assert_float_bits_eq(&av, &bv, None, &format!("{context}[{row}]"));
                }
            }
        }
        DataType::FixedSizeList(_, _) => {
            let a = actual
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .unwrap();
            let b = expected
                .as_any()
                .downcast_ref::<FixedSizeListArray>()
                .unwrap();
            for row in 0..a.len() {
                if valid(a, row) {
                    let av = a.value(row);
                    let bv = b.value(row);
                    assert_float_bits_eq(&av, &bv, None, &format!("{context}[{row}]"));
                }
            }
        }
        DataType::Map(_, _) => {
            let a = actual.as_any().downcast_ref::<MapArray>().unwrap();
            let b = expected.as_any().downcast_ref::<MapArray>().unwrap();
            for row in 0..a.len() {
                if valid(a, row) {
                    let av: ArrayRef = Arc::new(a.value(row));
                    let bv: ArrayRef = Arc::new(b.value(row));
                    assert_float_bits_eq(&av, &bv, None, &format!("{context}[{row}]"));
                }
            }
        }
        DataType::Dictionary(key_type, _) => match key_type.as_ref() {
            DataType::Int8 => {
                assert_dict_float_bits_eq::<Int8Type>(actual, expected, ancestor_nulls, context)
            }
            DataType::Int16 => {
                assert_dict_float_bits_eq::<Int16Type>(actual, expected, ancestor_nulls, context)
            }
            DataType::Int32 => {
                assert_dict_float_bits_eq::<Int32Type>(actual, expected, ancestor_nulls, context)
            }
            DataType::Int64 => {
                assert_dict_float_bits_eq::<Int64Type>(actual, expected, ancestor_nulls, context)
            }
            DataType::UInt8 => {
                assert_dict_float_bits_eq::<UInt8Type>(actual, expected, ancestor_nulls, context)
            }
            DataType::UInt16 => {
                assert_dict_float_bits_eq::<UInt16Type>(actual, expected, ancestor_nulls, context)
            }
            DataType::UInt32 => {
                assert_dict_float_bits_eq::<UInt32Type>(actual, expected, ancestor_nulls, context)
            }
            DataType::UInt64 => {
                assert_dict_float_bits_eq::<UInt64Type>(actual, expected, ancestor_nulls, context)
            }
            _ => {}
        },
        _ => {}
    }
}

fn assert_dict_float_bits_eq<K: ArrowDictionaryKeyType>(
    actual: &ArrayRef,
    expected: &ArrayRef,
    ancestor_nulls: Option<&NullBuffer>,
    context: &str,
) {
    let a = actual
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .unwrap();
    let b = expected
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .unwrap();
    for row in 0..a.len() {
        if a.is_valid(row) && ancestor_nulls.is_none_or(|n| n.is_valid(row)) {
            let ak = a.keys().value(row).as_usize();
            let bk = b.keys().value(row).as_usize();
            let av = a.values().slice(ak, 1);
            let bv = b.values().slice(bk, 1);
            assert_float_bits_eq(&av, &bv, None, &format!("{context}[{row}]"));
        }
    }
}

/// Convenience helper for building a `SchemaRef` from fields in tests.
pub fn schema_of(fields: Vec<Field>) -> SchemaRef {
    Arc::new(Schema::new(Fields::from(fields)))
}
