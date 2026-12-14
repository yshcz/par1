//! Leaf preparation and definition and repetition levels for columnar input.

mod nested;

use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::{count_set_bits, get_bit, set_bit};
use par1_ir::column::{ColumnData, Offsets, Values};
use par1_ir::levels::{Layer, Levels, MAX_LEVEL};
use par1_ir::mask::valid_runs;
use par1_ir::schema::{DataType, Field, Schema};
use par1_ir::{IrBatch, IrColumn, IrNulls};

use crate::column::input::{invalid, window};

/// A columnar leaf and its top-level row mapping when nested.
#[derive(Debug)]
pub struct IrLeaf {
    array: Arc<IrColumn>,
    data_type: DataType,
    levels: Option<Arc<Levels>>,
}

impl IrLeaf {
    /// Prepares a primitive, byte, dictionary or run-end encoded leaf.
    ///
    /// If `levels` is provided, `column` must contain only the present
    /// values, in definition-stream order. Each row's slot range corresponds
    /// to its entries at the maximum definition level; absent entries have
    /// no slots. Use [`Self::try_project`] for an explicitly indexed source.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible storage, invalid encoded values,
    /// or levels inconsistent with the column's slots and validity.
    pub fn try_new(
        data_type: DataType,
        column: IrColumn,
        levels: Option<Arc<Levels>>,
    ) -> Result<Self> {
        column.validate_layout(&data_type)?;
        check_flat(&data_type)?;
        verify_null_counts(&column)?;
        let array = normalize(column)?;
        if let Some(levels) = &levels {
            check_levels(levels, &array)?;
        }
        Ok(Self {
            array: Arc::new(array),
            data_type,
            levels,
        })
    }

    /// Prepares a nested leaf using an explicit source row for each present
    /// entry in `levels`, in definition-stream order.
    ///
    /// The row-to-slot mapping in `levels` is compact, as in [`Self::try_new`].
    /// Projection keeps value buffers shared where the encoding allows it.
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible storage, invalid or null selected
    /// rows, or levels inconsistent with the compact projection.
    pub fn try_project(
        data_type: DataType,
        column: &IrColumn,
        levels: Arc<Levels>,
        rows: impl IntoIterator<Item = usize>,
    ) -> Result<Self> {
        column.validate_layout(&data_type)?;
        check_flat(&data_type)?;
        verify_null_counts(column)?;
        let selected = rows
            .into_iter()
            .map(|row| {
                let value = value_row(column, row)?;
                value
                    .ok_or_else(|| invalid("a present value at every selected row"))
                    .map(Some)
            })
            .collect::<Result<Vec<_>>>()?;
        let array = projected(column, &selected)?;
        check_levels(&levels, &array)?;
        Ok(Self {
            array: Arc::new(array),
            data_type,
            levels: Some(levels),
        })
    }

    /// Top-level row count.
    pub fn len(&self) -> usize {
        self.levels
            .as_ref()
            .map_or(self.array.len(), |levels| levels.rows())
    }

    /// Whether the leaf has no top-level rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub(crate) fn array(&self) -> &Arc<IrColumn> {
        &self.array
    }

    pub(crate) fn data_type(&self) -> &DataType {
        &self.data_type
    }

    pub(crate) fn levels(&self) -> Option<&Arc<Levels>> {
        self.levels.as_ref()
    }
}

fn check_levels(levels: &Levels, array: &IrColumn) -> Result<()> {
    let mut from = levels.slot(0);
    let rep = levels.rep();
    if from != 0
        || levels.slot(levels.rows()) != array.len()
        || levels.def.len() != rep.map_or_else(|| levels.rows(), <[u8]>::len)
        || rep.is_some_and(|rep| rep.iter().any(|&value| value > levels.max_rep))
        || levels.def.iter().any(|&def| def > levels.max_def)
    {
        return Err(invalid("levels matching the leaf window"));
    }
    if let Some(mask) = array.nulls().map(IrNulls::mask)
        && mask.null_count() != 0
    {
        return Err(invalid("only present values in a compact nested leaf"));
    }
    let mut level = 0;
    for row in 0..levels.rows() {
        let to = levels.slot(row + 1);
        let end = match rep {
            None => level + 1,
            Some(rep) => rep[level + 1..]
                .iter()
                .position(|&r| r == 0)
                .map_or(rep.len(), |at| level + 1 + at),
        };
        let values = levels
            .def
            .get(level..end)
            .ok_or_else(|| invalid("complete definition levels"))?;
        if to - from != par1_kernel::levels::count_eq(values, levels.max_def) {
            return Err(invalid("one leaf slot for each present level entry"));
        }
        from = to;
        level = end;
    }
    Ok(())
}

pub(crate) fn logical_type(mut ty: &DataType) -> &DataType {
    loop {
        match ty {
            DataType::Dictionary(_, v) => ty = v,
            DataType::RunEndEncoded(_, v) => ty = v.data_type(),
            _ => return ty,
        }
    }
}

fn encoded_nullable(mut ty: &DataType) -> bool {
    loop {
        match ty {
            DataType::Dictionary(_, values) => ty = values,
            DataType::RunEndEncoded(_, values) => {
                if values.is_nullable() {
                    return true;
                }
                ty = values.data_type();
            }
            _ => return false,
        }
    }
}

pub(crate) fn incompatible(field: &Field, actual: &DataType) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Incompatible type. Field '{}' has type {}, array has type {actual}",
        field.name(),
        logical_type(field.data_type()),
    ))
}

pub(crate) fn types_compatible(expected: &DataType, actual: &DataType) -> bool {
    use DataType::*;
    match (logical_type(expected), logical_type(actual)) {
        (Struct(f), Struct(a)) => {
            f.len() == a.len()
                && f.iter()
                    .zip(a)
                    .all(|(f, a)| types_compatible(f.data_type(), a.data_type()))
        }
        (List(f), List(a))
        | (LargeList(f), LargeList(a))
        | (ListView(f), ListView(a))
        | (LargeListView(f), LargeListView(a)) => types_compatible(f.data_type(), a.data_type()),
        (FixedSizeList(f, fs), FixedSizeList(a, as_)) if fs == as_ => {
            types_compatible(f.data_type(), a.data_type())
        }
        (Map(f, fs), Map(a, as_)) if fs == as_ => types_compatible(f.data_type(), a.data_type()),
        (Utf8 | Utf8View | LargeUtf8, Utf8 | Utf8View | LargeUtf8)
        | (Binary | BinaryView | LargeBinary, Binary | BinaryView | LargeBinary) => true,
        (f, a) => f == a,
    }
}

pub(crate) fn check_flat(ty: &DataType) -> Result<()> {
    if logical_type(ty).is_nested() {
        return Err(ParquetError::nyi_fmt(format_args!(
            "par1 cannot write {ty} columns yet"
        )));
    }
    Ok(())
}

pub(crate) fn check_type(ty: &DataType) -> Result<()> {
    match ty {
        DataType::Struct(fields) => fields
            .iter()
            .try_for_each(|field| check_type(field.data_type())),
        DataType::Map(field, _) => check_type(field.data_type()),
        _ => match ty.list_element() {
            Some(field) => check_type(field.data_type()),
            None => check_flat(ty),
        },
    }
}

pub(crate) fn leaf_fields(field: &Field) -> Vec<&Field> {
    fn visit<'a>(field: &'a Field, leaves: &mut Vec<&'a Field>) {
        match field.data_type() {
            DataType::Struct(fields) => fields.iter().for_each(|field| visit(field, leaves)),
            DataType::Map(entries, _) => visit(entries, leaves),
            ty => match ty.list_element() {
                Some(element) => visit(element, leaves),
                None => leaves.push(field),
            },
        }
    }
    let mut leaves = Vec::new();
    visit(field, &mut leaves);
    leaves
}

fn valid(column: &IrColumn, row: usize) -> bool {
    column.nulls().is_none_or(|n| n.mask().is_valid(row))
}

fn integer(column: &IrColumn, row: usize) -> Result<usize> {
    macro_rules! get {
        ($v:expr) => {
            window($v, column)?
                .get(row)
                .and_then(|&v| usize::try_from(v).ok())
        };
    }
    let value = match column.data() {
        ColumnData::Int8(v) => get!(v),
        ColumnData::Int16(v) => get!(v),
        ColumnData::Int32(v) => get!(v),
        ColumnData::Int64(v) => get!(v),
        ColumnData::UInt8(v) => get!(v),
        ColumnData::UInt16(v) => get!(v),
        ColumnData::UInt32(v) => get!(v),
        ColumnData::UInt64(v) => get!(v),
        _ => None,
    };
    value.ok_or_else(|| invalid("a nonnegative integer index"))
}

fn terminal(mut column: &IrColumn) -> (&IrColumn, Option<&Arc<IrColumn>>) {
    let mut shared = None;
    loop {
        match column.data() {
            ColumnData::Dictionary { values, .. } => {
                column = values;
                shared = Some(values);
            }
            ColumnData::RunEndEncoded { values, .. } => {
                column = values;
                shared = None;
            }
            _ => return (column, shared),
        }
    }
}

fn clone_terminal(column: &IrColumn, shared: Option<&Arc<IrColumn>>) -> IrColumn {
    shared.map_or_else(|| column.clone(), IrColumn::clone_pinned)
}

fn run_at(ends: &IrColumn, row: usize) -> Result<usize> {
    macro_rules! search {
        ($v:expr) => {
            window($v, ends)?.partition_point(|&v| usize::try_from(v).is_ok_and(|v| v <= row))
        };
    }
    let run = match ends.data() {
        ColumnData::Int16(v) => search!(v),
        ColumnData::Int32(v) => search!(v),
        ColumnData::Int64(v) => search!(v),
        _ => return Err(invalid("signed run ends")),
    };
    if !valid(ends, run) || integer(ends, run)? <= row {
        return Err(invalid("run end covering the requested row"));
    }
    if run > 0 {
        let start = integer(ends, run - 1)?;
        if start == 0 || start > row || !valid(ends, run - 1) {
            return Err(invalid("positive and increasing run ends"));
        }
    }
    Ok(run)
}

fn validate_runs(column: &IrColumn) -> Result<()> {
    if let ColumnData::RunEndEncoded { run_ends, .. } = column.data()
        && !column.is_empty()
    {
        // A slice only traverses the runs that overlap it. Run ends in a
        // dictionary child are instead checked at each referenced row.
        let mut covered = column.offset();
        let target = covered + column.len();
        let mut run = run_at(run_ends, covered)?;
        while covered < target {
            let end = integer(run_ends, run)?;
            if !valid(run_ends, run) || end <= covered {
                return Err(invalid("positive and increasing run ends"));
            }
            covered = end;
            run += 1;
        }
    }
    Ok(())
}

fn value_row(column: &IrColumn, row: usize) -> Result<Option<usize>> {
    if row >= column.len() {
        return Err(invalid(
            "dictionary key within its values or run end covering its row",
        ));
    }
    if !valid(column, row) {
        return Ok(None);
    }
    let at = column.offset() + row;
    match column.data() {
        ColumnData::Null => Ok(None),
        ColumnData::Dictionary { keys, values } => {
            if !valid(keys, at) {
                return Ok(None);
            }
            value_row(values, integer(keys, at)?)
        }
        ColumnData::RunEndEncoded { run_ends, values } => value_row(values, run_at(run_ends, at)?),
        _ => Ok(Some(row)),
    }
}

fn bitmap(len: usize, mut is_valid: impl FnMut(usize) -> bool) -> Result<Option<IrNulls>> {
    let mut bits = vec![0; len.div_ceil(8)];
    let mut nulls = 0;
    for row in 0..len {
        let valid = is_valid(row);
        set_bit(&mut bits, row, valid);
        nulls += usize::from(!valid);
    }
    Ok((nulls != 0)
        .then(|| IrNulls::new(Values::Owned(bits), 0, len, Some(nulls)))
        .transpose()?)
}

fn null_int32(len: usize) -> Result<IrColumn> {
    Ok(IrColumn::new(
        ColumnData::Int32(Values::Owned(vec![0; len])),
        0,
        len,
        bitmap(len, |_| false)?,
    )?)
}

fn projected(column: &IrColumn, selected: &[Option<usize>]) -> Result<IrColumn> {
    let len = selected.len();
    let (values, shared) = terminal(column);
    if matches!(values.data(), ColumnData::Null) {
        return null_int32(len);
    }
    let first = selected.first().and_then(|at| *at).unwrap_or(0);
    if selected
        .iter()
        .enumerate()
        .all(|(i, &at)| at == Some(first + i))
    {
        let (layout, offset, _, _) = clone_terminal(values, shared).into_parts();
        return Ok(IrColumn::new(layout, offset + first, len, None)?);
    }
    let nulls = bitmap(len, |row| selected[row].is_some())?;
    if let ColumnData::Boolean(bits) = values.data() {
        let mut packed = vec![0; len.div_ceil(8)];
        for (row, at) in selected.iter().enumerate() {
            if let Some(at) = *at {
                set_bit(
                    &mut packed,
                    row,
                    get_bit(bits.bytes(), values.offset() + at),
                );
            }
        }
        return Ok(IrColumn::new(
            ColumnData::Boolean(Values::Owned(packed)),
            0,
            len,
            nulls,
        )?);
    }
    let keys = selected
        .iter()
        .map(|at| u32::try_from(at.unwrap_or(0)))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| invalid("dictionary indices fitting in u32"))?;
    let keys = IrColumn::new(ColumnData::UInt32(Values::Owned(keys)), 0, len, None)?;
    let data = ColumnData::Dictionary {
        keys: Box::new(keys),
        values: shared.map_or_else(|| Arc::new(values.clone()), Arc::clone),
    };
    Ok(IrColumn::new(data, 0, len, nulls)?)
}

pub(crate) fn verify_null_counts(column: &IrColumn) -> Result<()> {
    if let Some(mask) = column.nulls().map(IrNulls::mask)
        && let Some(expected) = mask.known_valid_count()
        && count_set_bits(mask.bytes(), mask.offset(), mask.len()) != expected
    {
        return Err(invalid(
            "the supplied null count to match the validity bitmap",
        ));
    }
    match column.data() {
        ColumnData::Struct(children) => children.iter().try_for_each(verify_null_counts),
        ColumnData::List { child, .. } | ColumnData::FixedSizeList { child, .. } => {
            verify_null_counts(child)
        }
        ColumnData::Dictionary { keys, values } => {
            verify_null_counts(keys)?;
            verify_null_counts(values)
        }
        ColumnData::RunEndEncoded { run_ends, values } => {
            verify_null_counts(run_ends)?;
            verify_null_counts(values)
        }
        _ => Ok(()),
    }
}

fn normalize(column: IrColumn) -> Result<IrColumn> {
    match column.data() {
        ColumnData::Null => null_int32(column.len()),
        ColumnData::Dictionary { keys, values }
            if (matches!(keys.data(), ColumnData::UInt32(_))
                || matches!(keys.data(), ColumnData::Int32(Values::Shared(_)))
                    && i32::try_from(values.len()).is_ok())
                && keys.nulls().is_none()
                && values.nulls().is_none()
                && !matches!(
                    values.data(),
                    ColumnData::Null
                        | ColumnData::Boolean(_)
                        | ColumnData::Dictionary { .. }
                        | ColumnData::RunEndEncoded { .. }
                ) =>
        {
            let as_unsigned = |keys: &IrColumn| match keys.data() {
                ColumnData::Int32(Values::Shared(buffer)) => Some(buffer.clone()),
                _ => None,
            };
            let converted;
            let raw = match keys.data() {
                ColumnData::UInt32(raw) => raw,
                _ => {
                    converted = Values::Shared(as_unsigned(keys).expect("key storage was checked"));
                    &converted
                }
            };
            let raw = window(raw, keys)?;
            let raw = &raw[column.offset()..column.offset() + column.len()];
            let in_bounds = |(start, end)| {
                raw[start..end]
                    .iter()
                    .fold(true, |ok, &k| ok & ((k as usize) < values.len()))
            };
            if !valid_runs(crate::column::input::validity(&column), column.len()).all(in_bounds) {
                return Err(invalid("dictionary key within its values"));
            }
            if as_unsigned(keys).is_some() {
                let (data, offset, len, nulls) = column.into_parts();
                let ColumnData::Dictionary { keys, values } = data else {
                    unreachable!()
                };
                let raw = Values::Shared(as_unsigned(&keys).expect("key storage was checked"));
                let keys = IrColumn::new(ColumnData::UInt32(raw), keys.offset(), keys.len(), None)?;
                return Ok(IrColumn::new(
                    ColumnData::Dictionary {
                        keys: Box::new(keys),
                        values,
                    },
                    offset,
                    len,
                    nulls,
                )?);
            }
            Ok(column)
        }
        ColumnData::Dictionary { .. } | ColumnData::RunEndEncoded { .. } => {
            validate_runs(&column)?;
            let selected = (0..column.len())
                .map(|row| value_row(&column, row))
                .collect::<Result<Vec<_>>>()?;
            projected(&column, &selected)
        }
        _ => Ok(column),
    }
}

#[derive(Clone, Copy)]
struct Ancestor<'a> {
    column: &'a IrColumn,
    field: &'a Field,
    repeated: bool,
    nullable: bool,
}

pub(crate) fn compute_leaves(schema: &Schema, batch: &IrBatch) -> Result<Vec<IrLeaf>> {
    let mut leaves = Vec::new();
    for ((expected, actual), column) in schema
        .fields()
        .iter()
        .zip(batch.schema().fields())
        .zip(batch.columns())
    {
        if has_list_view(actual.data_type()) {
            // List views may reorder or duplicate their backing slots.
            // Such a subtree needs the checked indexed planner.
            collect(
                column,
                expected,
                actual,
                batch.row_count(),
                false,
                &mut Vec::new(),
                &mut leaves,
            )?;
        } else if matches!(
            column.data(),
            ColumnData::Struct(_) | ColumnData::List { .. } | ColumnData::FixedSizeList { .. }
        ) {
            nested::visit_root(column, expected, actual, batch.row_count(), &mut leaves)?;
        } else {
            let column = column.clone_shared().unwrap_or_else(|_| column.clone());
            leaves.push(IrLeaf {
                array: Arc::new(normalize(column)?),
                data_type: actual.data_type().clone(),
                levels: None,
            });
        }
    }
    Ok(leaves)
}

fn has_list_view(ty: &DataType) -> bool {
    match ty {
        DataType::ListView(_) | DataType::LargeListView(_) => true,
        DataType::Struct(fields) => fields.iter().any(|f| has_list_view(f.data_type())),
        DataType::Map(field, _) => has_list_view(field.data_type()),
        ty => ty
            .list_element()
            .is_some_and(|f| has_list_view(f.data_type())),
    }
}

fn collect<'a>(
    column: &'a IrColumn,
    expected: &'a Field,
    actual: &'a Field,
    rows: usize,
    map_entries: bool,
    path: &mut Vec<Ancestor<'a>>,
    leaves: &mut Vec<IrLeaf>,
) -> Result<()> {
    let expected_type = expected.data_type();
    let actual_type = actual.data_type();
    let nullable = !map_entries && expected.is_nullable();
    match (expected_type, actual_type, column.data()) {
        (DataType::Struct(e), DataType::Struct(a), ColumnData::Struct(children)) => {
            path.push(Ancestor {
                column,
                field: expected,
                repeated: false,
                nullable,
            });
            for ((e, a), child) in e.iter().zip(a).zip(children) {
                collect(child, e, a, rows, false, path, leaves)?;
            }
            path.pop();
        }
        (DataType::Map(e, _), DataType::Map(a, _), ColumnData::List { child, .. }) => {
            path.push(Ancestor {
                column,
                field: expected,
                repeated: true,
                nullable,
            });
            collect(child, e, a, rows, true, path, leaves)?;
            path.pop();
        }
        (_, _, ColumnData::List { child, .. } | ColumnData::FixedSizeList { child, .. }) => {
            let e = expected_type
                .list_element()
                .ok_or_else(|| invalid("list field"))?;
            let a = actual_type
                .list_element()
                .ok_or_else(|| invalid("list field"))?;
            path.push(Ancestor {
                column,
                field: expected,
                repeated: true,
                nullable,
            });
            collect(child, e, a, rows, false, path, leaves)?;
            path.pop();
        }
        _ => {
            let nullable = nullable || encoded_nullable(expected_type);
            if path.is_empty() {
                let leaf = IrLeaf {
                    array: Arc::new(normalize(column.clone())?),
                    data_type: actual_type.clone(),
                    levels: None,
                };
                leaves.push(leaf);
            } else {
                leaves.push(nested_leaf(
                    column,
                    actual_type,
                    expected,
                    nullable,
                    path,
                    rows,
                )?);
            }
        }
    }
    Ok(())
}

fn child_range(node: Ancestor<'_>, row: usize) -> Result<std::ops::Range<usize>> {
    let at = node.column.offset() + row;
    let (start, end, len) = match node.column.data() {
        ColumnData::List {
            offsets,
            sizes,
            child,
        } => {
            let start = offsets
                .get(at)?
                .ok_or_else(|| invalid("valid list offset"))?;
            let end = if let Some(sizes) = sizes {
                let size = sizes.get(at)?.ok_or_else(|| invalid("valid list size"))?;
                start.checked_add(size)
            } else {
                offsets.get(at + 1)?
            };
            (start, end, child.len())
        }
        ColumnData::FixedSizeList { size, child } => {
            (at * size, (at + 1).checked_mul(*size), child.len())
        }
        _ => return Err(invalid("list storage")),
    };
    let end = end
        .filter(|&end| start <= end && end <= len)
        .ok_or_else(|| invalid("child range within the list values"))?;
    Ok(start..end)
}

struct Gathered<'a> {
    leaf: &'a IrColumn,
    field: &'a Field,
    nullable: bool,
    def: Vec<u8>,
    rep: Vec<u8>,
    slots: Vec<Option<usize>>,
    flat: bool,
}

impl Gathered<'_> {
    fn push(&mut self, def: u8, rep: u8, slot: Option<usize>) -> Result<()> {
        self.def.push(def);
        self.rep.push(rep);
        if self.flat {
            self.slots.push(slot);
        } else if let Some(slot) = slot {
            self.slots.push(Some(slot));
        }
        Ok(())
    }

    fn row(
        &mut self,
        path: &[Ancestor<'_>],
        row: usize,
        def: u8,
        rep: u8,
        depth: u8,
    ) -> Result<()> {
        if let Some((&node, rest)) = path.split_first() {
            if !valid(node.column, row) {
                if !node.nullable {
                    return Err(null_in_required(node.field));
                }
                return self.push(def, rep, None);
            }
            let def = def + u8::from(node.nullable);
            if node.repeated {
                let range = child_range(node, row)?;
                if range.is_empty() {
                    return self.push(def, rep, None);
                }
                for (i, slot) in range.enumerate() {
                    self.row(
                        rest,
                        slot,
                        def + 1,
                        if i == 0 { rep } else { depth + 1 },
                        depth + 1,
                    )?;
                }
                Ok(())
            } else {
                self.row(rest, node.column.offset() + row, def, rep, depth)
            }
        } else {
            if row >= self.leaf.len() {
                return Err(invalid("leaf window covering all reached slots"));
            }
            let slot = value_row(self.leaf, row)?;
            if !self.nullable && slot.is_none() {
                return Err(null_in_required(self.field));
            }
            self.push(def + u8::from(slot.is_some() && self.nullable), rep, slot)
        }
    }
}

fn null_in_required(field: &Field) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Column '{}' is declared as non-nullable but contains null values",
        field.name()
    ))
}

fn nested_leaf(
    column: &IrColumn,
    actual: &DataType,
    expected: &Field,
    nullable: bool,
    path: &[Ancestor<'_>],
    rows: usize,
) -> Result<IrLeaf> {
    let max_rep = path.iter().filter(|node| node.repeated).count();
    let max_def =
        max_rep + path.iter().filter(|node| node.nullable).count() + usize::from(nullable);
    if max_def > usize::from(MAX_LEVEL) {
        return Err(invalid("supported nesting depth"));
    }
    let flat = max_rep == 0 && max_def <= 1;
    let (values, shared) = terminal(column);
    let mut gathered = Gathered {
        leaf: column,
        field: expected,
        nullable,
        def: Vec::new(),
        rep: Vec::new(),
        slots: Vec::new(),
        flat,
    };
    let mut starts = Vec::with_capacity(rows + 1);
    for row in 0..rows {
        starts.push(
            i64::try_from(gathered.slots.len()).map_err(|_| invalid("supported leaf length"))?,
        );
        gathered.row(path, row, 0, 0, 0)?;
    }
    let len = gathered.slots.len();
    starts.push(i64::try_from(len).map_err(|_| invalid("supported leaf length"))?);
    let first = gathered.slots.first().and_then(|at| *at).unwrap_or(0);
    let values = if matches!(values.data(), ColumnData::Null) {
        null_int32(len)?
    } else if flat
        && !matches!(
            column.data(),
            ColumnData::Dictionary { .. } | ColumnData::RunEndEncoded { .. }
        )
    {
        // Struct-only paths preserve row order, even when a parent null
        // hides a child value. Replace validity without gathering values.
        let first = path.iter().map(|node| node.column.offset()).sum::<usize>();
        let (layout, offset, _, _) = values.clone().into_parts();
        let nulls = bitmap(len, |row| gathered.slots[row].is_some())?;
        IrColumn::new(layout, offset + first, len, nulls)?
    } else if gathered
        .slots
        .iter()
        .enumerate()
        .all(|(i, &at)| at == Some(first + i))
    {
        let (layout, offset, _, _) = clone_terminal(values, shared).into_parts();
        IrColumn::new(layout, offset + first, len, None)?
    } else {
        projected(column, &gathered.slots)?
    };
    let levels = if flat {
        None
    } else {
        let offsets = Arc::new(Offsets::I64(Values::Owned(starts)));
        let rep = (max_rep != 0).then(|| Arc::new(gathered.rep));
        Some(Arc::new(Levels::new(
            gathered.def,
            rep,
            max_def as u8,
            max_rep as u8,
            rows,
            vec![Layer::List(offsets)],
            0,
        )?))
    };
    Ok(IrLeaf {
        array: Arc::new(values),
        data_type: actual.clone(),
        levels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use par1_ir::buffer::SharedBuffer;

    #[test]
    fn compact_projection_of_a_contiguous_range_keeps_the_pin() {
        let buffer = SharedBuffer::from(vec![0b100u8]);
        let id = buffer.alloc_id();
        let validity = IrNulls::new(Values::Owned(vec![0b110]), 0, 3, Some(1)).unwrap();
        let column = IrColumn::new(
            ColumnData::Boolean(Values::Shared(buffer)),
            0,
            3,
            Some(validity),
        )
        .unwrap();
        let levels = Levels::new(
            vec![1, 2, 2],
            Some(Arc::new(vec![0, 1, 1])),
            2,
            1,
            1,
            vec![Layer::Fixed(2)],
            0,
        )
        .unwrap();
        let leaf =
            IrLeaf::try_project(DataType::Boolean, &column, Arc::new(levels), [1, 2]).unwrap();
        drop(column);
        let array = leaf.array();
        let ColumnData::Boolean(Values::Shared(pin)) = array.data() else {
            panic!("expected a shared bitmap")
        };
        assert_eq!(pin.alloc_id(), id);
        assert_eq!(pin.bytes(), &[0b100]);
        assert_eq!(array.offset(), 1);
        assert_eq!(array.len(), 2);
    }
}
