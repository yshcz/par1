//! Unified leaf shredding, normalization, and level computation over [`ColumnInput`].

mod nested;
pub(crate) mod payload;

use std::sync::Arc;

use crate::levels::{Layer, Levels, ListOffsets, MAX_LEVEL};
use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::{get_bit, set_bit};
use par1_ir::buffer::{IrBuf, RawBuf};
use par1_ir::column::Scalar;
use par1_ir::mask::valid_runs;
use par1_ir::schema::DictKey;
use par1_ir::schema::{IrField, IrSchema, IrType};
use par1_ir::{IrBatch, Mask, Offset, Validity};

use crate::column::input::invalid;
use crate::input::{ColumnInput, InputKind, RunEndWidth};
pub use payload::{FlatLeafValues, LeafPayload, WriteLeaf};
pub(crate) use payload::{FlatValuesView, KeyedLeafView, LeafColumnData};

/// Internal error marker allowing nested shredding to either abort immediately
/// or attach required-field null messages to each descendant leaf (used by
/// `par1_arrow::LeafColumn::compute`).
pub(super) enum ShredError {
    RequiredNull(String),
    Fatal(ParquetError),
}

impl From<ParquetError> for ShredError {
    fn from(err: ParquetError) -> Self {
        Self::Fatal(err)
    }
}

impl From<par1_ir::IrError> for ShredError {
    fn from(err: par1_ir::IrError) -> Self {
        Self::Fatal(err.into())
    }
}

impl ShredError {
    fn into_parquet(self) -> ParquetError {
        match self {
            Self::RequiredNull(msg) => ParquetError::invalid_input(msg),
            Self::Fatal(err) => err,
        }
    }
}

pub(super) fn required_null_message_name(name: &str) -> String {
    format!("Found null for required field '{name}'")
}

pub(super) fn required_null_message(field: &IrField) -> String {
    required_null_message_name(field.name())
}

pub(super) fn push_deferred_errors(
    expected: &IrField,
    rows: usize,
    message: &str,
    leaves: &mut Vec<WriteLeaf>,
) {
    for leaf_field in leaf_fields(expected) {
        leaves.push(WriteLeaf::deferred_error(
            leaf_field.data_type().clone(),
            rows,
            message.to_owned(),
        ));
    }
}

/// Shreds a single top-level column matching `expected` into normalized
/// [`WriteLeaf`] outputs in Parquet schema order.
///
/// When `defer_required_null_errors` is `true`, nulls encountered in reached
/// positions of non-nullable fields are recorded on the affected descendant
/// [`WriteLeaf`] entries (reported later when passed to [`crate::ColumnEncoder::write`])
/// rather than aborting shredding immediately.
///
/// # Errors
///
/// Returns an error for unsupported or incompatible storage layouts, malformed
/// dictionary keys or run ends, out-of-range list coordinates, or (when
/// `defer_required_null_errors` is `false`) nulls in reached required fields.
pub fn shred_column<C: ColumnInput>(
    expected: &IrField,
    input: C,
    defer_required_null_errors: bool,
) -> Result<Vec<WriteLeaf>> {
    let mut leaves = Vec::new();
    shred_column_into(
        expected,
        input,
        input.len(),
        defer_required_null_errors,
        &mut leaves,
    )?;
    Ok(leaves)
}

/// Appends the shredded [`WriteLeaf`] outputs of `input` into `leaves` in
/// Parquet schema order without allocating a temporary `Vec` per column.
pub fn shred_column_into<C: ColumnInput>(
    expected: &IrField,
    input: C,
    rows: usize,
    defer_required_null_errors: bool,
    leaves: &mut Vec<WriteLeaf>,
) -> Result<()> {
    if input.len() != rows {
        return Err(invalid("column length matching batch row count"));
    }
    let kind = input.kind()?;
    if input.has_list_view() {
        collect(
            input,
            expected,
            rows,
            false,
            defer_required_null_errors,
            &mut Vec::new(),
            leaves,
        )
    } else if matches!(
        kind,
        InputKind::Struct { .. }
            | InputKind::List32 { .. }
            | InputKind::List64 { .. }
            | InputKind::FixedList { .. }
    ) {
        nested::visit_root(input, expected, rows, defer_required_null_errors, leaves)
    } else {
        push_flat_leaf(expected, input, rows, defer_required_null_errors, leaves)
    }
}

fn push_flat_leaf<C: ColumnInput>(
    expected: &IrField,
    input: C,
    rows: usize,
    defer_required_null_errors: bool,
    leaves: &mut Vec<WriteLeaf>,
) -> Result<()> {
    let leaf_type = input.leaf_type()?;
    check_flat(&leaf_type)?;
    if !types_compatible(expected.data_type(), &leaf_type) {
        return Err(invalid("leaf storage compatible with field type"));
    }
    let data = normalize_window(input, 0, rows, None)?;
    if !expected.is_nullable() && data.validity().is_some_and(|m| m.valid_count() < m.len()) {
        let msg = required_null_message(expected);
        if defer_required_null_errors {
            leaves.push(WriteLeaf::deferred_error(leaf_type, rows, msg));
            return Ok(());
        }
        return Err(ParquetError::invalid_input(msg));
    }
    leaves.push(WriteLeaf::new(data, leaf_type, None));
    Ok(())
}

impl WriteLeaf {
    /// Prepares a flat or compact nested leaf directly from a [`ColumnInput`].
    ///
    /// # Errors
    ///
    /// Returns an error for incompatible storage, invalid dictionary keys or
    /// run ends, or levels inconsistent with the leaf's slots and validity.
    pub fn try_from_input<C: ColumnInput>(
        data_type: IrType,
        input: C,
        levels: Option<Arc<Levels>>,
    ) -> Result<Self> {
        check_flat(&data_type)?;
        if !types_compatible(&data_type, &input.leaf_type()?) {
            return Err(invalid("leaf storage compatible with field type"));
        }
        let data = normalize_window(input, 0, input.len(), None)?;
        if let Some(levels) = &levels {
            check_levels(levels, &data)?;
        }
        Ok(Self::new(data, data_type, levels))
    }
}

/// Checks `levels` against a compact normalized [`LeafColumnData`].
fn check_levels(levels: &Levels, data: &LeafColumnData) -> Result<()> {
    let mut from = levels.slot(0);
    let rep = levels.rep();
    if from != 0
        || levels.slot(levels.rows()) != data.len()
        || levels.def.len() != rep.map_or_else(|| levels.rows(), <[u8]>::len)
        || rep.is_some_and(|rep| rep.iter().any(|&value| value > levels.max_rep))
        || levels.def.iter().any(|&def| def > levels.max_def)
    {
        return Err(invalid("levels matching the leaf window"));
    }
    if let Some(mask) = data.validity()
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

pub(crate) fn logical_type(mut ty: &IrType) -> &IrType {
    while let IrType::Dict { value, .. } = ty {
        ty = value;
    }
    ty
}

pub(crate) fn incompatible(field: &IrField, actual: &IrType) -> ParquetError {
    ParquetError::invalid_input_fmt(format_args!(
        "Incompatible type. Field '{}' has type {}, array has type {actual}",
        field.name(),
        logical_type(field.data_type()),
    ))
}

pub(crate) fn types_compatible(expected: &IrType, actual: &IrType) -> bool {
    use IrType::*;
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
        (Map(f), Map(a)) if f.sorted == a.sorted => {
            types_compatible(f.key.data_type(), a.key.data_type())
                && types_compatible(f.value.data_type(), a.value.data_type())
        }
        (Utf8 | Utf8View | LargeUtf8, Utf8 | Utf8View | LargeUtf8)
        | (Binary | BinaryView | LargeBinary, Binary | BinaryView | LargeBinary) => true,
        (f, a) => f == a,
    }
}

pub(crate) fn check_flat(ty: &IrType) -> Result<()> {
    if logical_type(ty).is_nested() {
        return Err(ParquetError::nyi_fmt(format_args!(
            "par1 cannot write {ty} columns yet"
        )));
    }
    Ok(())
}

pub(crate) fn check_type(ty: &IrType) -> Result<()> {
    match ty {
        IrType::Struct(fields) => fields
            .iter()
            .try_for_each(|field| check_type(field.data_type())),
        IrType::Map(map) => {
            check_type(map.key.data_type())?;
            check_type(map.value.data_type())
        }
        _ => match ty.list_element() {
            Some(field) => check_type(field.data_type()),
            None => check_flat(ty),
        },
    }
}

pub(crate) fn leaf_fields(field: &IrField) -> Vec<&IrField> {
    fn visit<'a>(field: &'a IrField, leaves: &mut Vec<&'a IrField>) {
        match field.data_type() {
            IrType::Struct(fields) => fields.iter().for_each(|field| visit(field, leaves)),
            IrType::Map(map) => {
                visit(&map.key, leaves);
                visit(&map.value, leaves);
            }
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

pub(crate) fn has_list_view(ty: &IrType) -> bool {
    match ty {
        IrType::ListView(_) | IrType::LargeListView(_) => true,
        IrType::Struct(fields) => fields.iter().any(|f| has_list_view(f.data_type())),
        IrType::Map(map) => {
            has_list_view(map.key.data_type()) || has_list_view(map.value.data_type())
        }
        ty => ty
            .list_element()
            .is_some_and(|f| has_list_view(f.data_type())),
    }
}

/// Views a raw little/native-endian scalar slice from `bytes` checking alignment
/// and range `[offset..offset + len]`.
pub(super) fn typed_slice<T: Scalar>(bytes: &[u8], offset: usize, len: usize) -> Result<&[T]> {
    if len == 0 {
        return Ok(&[]);
    }
    let end = offset
        .checked_add(len)
        .and_then(|e| e.checked_mul(size_of::<T>()))
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| invalid("typed scalar buffer window"))?;
    let start = offset * size_of::<T>();
    // SAFETY: `T: Scalar` is sealed to padding-free native types.
    let (head, slice, tail) = unsafe { bytes[start..end].align_to::<T>() };
    if !head.is_empty() || !tail.is_empty() {
        return Err(invalid("aligned scalar buffer"));
    }
    Ok(slice)
}

fn read_dict_key(
    key: DictKey,
    bytes: &[u8],
    offset: usize,
    len: usize,
    row: usize,
) -> Result<usize> {
    macro_rules! get {
        ($t:ty) => {
            typed_slice::<$t>(bytes, offset, len)?
                .get(row)
                .and_then(|&v| usize::try_from(v).ok())
        };
    }
    let value = match key {
        DictKey::I8 => get!(i8),
        DictKey::I16 => get!(i16),
        DictKey::I32 => get!(i32),
        DictKey::I64 => get!(i64),
        DictKey::U8 => get!(u8),
        DictKey::U16 => get!(u16),
        DictKey::U32 => get!(u32),
        DictKey::U64 => get!(u64),
    };
    value.ok_or_else(|| invalid("a nonnegative integer index"))
}

fn run_end_at(
    width: RunEndWidth,
    bytes: &[u8],
    offset: usize,
    len: usize,
    idx: usize,
) -> Result<usize> {
    macro_rules! get {
        ($t:ty) => {
            typed_slice::<$t>(bytes, offset, len)?
                .get(idx)
                .and_then(|&v| usize::try_from(v).ok())
        };
    }
    let value = match width {
        RunEndWidth::I16 => get!(i16),
        RunEndWidth::I32 => get!(i32),
        RunEndWidth::I64 => get!(i64),
    };
    value.ok_or_else(|| invalid("a nonnegative integer run end"))
}

fn run_at(
    width: RunEndWidth,
    bytes: &[u8],
    offset: usize,
    len: usize,
    validity: Option<Mask<'_>>,
    row: usize,
) -> Result<usize> {
    macro_rules! search {
        ($t:ty) => {
            typed_slice::<$t>(bytes, offset, len)?
                .partition_point(|&v| usize::try_from(v).is_ok_and(|v| v <= row))
        };
    }
    let run = match width {
        RunEndWidth::I16 => search!(i16),
        RunEndWidth::I32 => search!(i32),
        RunEndWidth::I64 => search!(i64),
    };
    if run >= len
        || validity.is_some_and(|m| !m.is_valid(run))
        || run_end_at(width, bytes, offset, len, run)? <= row
    {
        return Err(invalid("run end covering the requested row"));
    }
    if run > 0 {
        let start = run_end_at(width, bytes, offset, len, run - 1)?;
        if start == 0 || start > row || validity.is_some_and(|m| !m.is_valid(run - 1)) {
            return Err(invalid("positive and increasing run ends"));
        }
    }
    Ok(run)
}

fn validate_runs_window<C: ColumnInput>(input: C, start: usize, len: usize) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if let InputKind::RunEnd {
        width,
        ends,
        ends_offset,
        ends_len,
        ..
    } = input.kind()?
    {
        let bytes = input.bytes(ends);
        let validity = input.ends_validity();
        let mut covered = input
            .offset()
            .checked_add(start)
            .ok_or_else(|| invalid("run-end slice offset"))?;
        let target = covered
            .checked_add(len)
            .ok_or_else(|| invalid("run-end slice end"))?;
        let mut run = run_at(width, bytes, ends_offset, ends_len, validity, covered)?;
        while covered < target {
            if validity.is_some_and(|m| !m.is_valid(run)) {
                return Err(invalid("positive and increasing run ends"));
            }
            let end = run_end_at(width, bytes, ends_offset, ends_len, run)?;
            if end <= covered {
                return Err(invalid("positive and increasing run ends"));
            }
            covered = end;
            run += 1;
        }
    }
    Ok(())
}

fn terminal<C: ColumnInput>(mut input: C) -> Result<C> {
    loop {
        match input.kind()? {
            InputKind::Dict { values, .. } | InputKind::RunEnd { values, .. } => {
                input = values;
            }
            _ => return Ok(input),
        }
    }
}

fn value_row<C: ColumnInput>(input: C, row: usize) -> Result<Option<usize>> {
    if row >= input.len() {
        return Err(invalid(
            "dictionary key within its values or run end covering its row",
        ));
    }
    if let Some(m) = input.validity() {
        if m.len() != input.len() {
            return Err(invalid("validity mask matching column length"));
        }
        if !m.is_valid(row) {
            return Ok(None);
        }
    }
    let at = input.offset() + row;
    match input.kind()? {
        InputKind::Null => Ok(None),
        InputKind::Dict {
            key,
            keys,
            keys_offset,
            keys_len,
            values,
            ..
        } => {
            let idx = read_dict_key(key, input.bytes(keys), keys_offset, keys_len, at)?;
            value_row(values, idx)
        }
        InputKind::RunEnd {
            width,
            ends,
            ends_offset,
            ends_len,
            values,
        } => {
            let run = run_at(
                width,
                input.bytes(ends),
                ends_offset,
                ends_len,
                input.ends_validity(),
                at,
            )?;
            value_row(values, run)
        }
        _ => Ok(Some(row)),
    }
}

fn build_validity(len: usize, mut is_valid: impl FnMut(usize) -> bool) -> Result<Option<Validity>> {
    if len == 0 {
        return Ok(None);
    }
    let mut bits = vec![0_u8; len.div_ceil(8)];
    let mut nulls = 0_usize;
    for row in 0..len {
        let valid = is_valid(row);
        set_bit(&mut bits, row, valid);
        nulls += usize::from(!valid);
    }
    // SAFETY: `nulls` was just tallied over every row in `0..len`.
    Ok(unsafe { Validity::with_null_count_unchecked(RawBuf::from_vec(bits), 0, len, nulls)? })
}

fn validity_window<C: ColumnInput>(input: C, start: usize, len: usize) -> Result<Option<Validity>> {
    if len == 0 {
        return Ok(None);
    }
    let Some((buf, bit_offset)) = input.validity_buf() else {
        return Ok(None);
    };
    let mask = input
        .validity()
        .expect("validity_buf implies validity mask");
    let windowed = mask.window(start, len)?;
    if windowed.null_count() == 0 {
        return Ok(None);
    }
    let raw = input.to_raw_buf(buf);
    let shifted = bit_offset
        .checked_add(start)
        .ok_or_else(|| invalid("validity bit offset overflow"))?;
    Ok(Validity::try_new(raw, shifted, len)?)
}

fn flat_values<C: ColumnInput>(input: C, offset: usize, len: usize) -> Result<FlatLeafValues> {
    let end = offset
        .checked_add(len)
        .ok_or_else(|| invalid("flat leaf row window"))?;
    match input.kind()? {
        InputKind::Bool(buf) => {
            let raw = input.to_raw_buf(buf);
            if end.div_ceil(8) > raw.len() {
                return Err(invalid("boolean buffer covering row window"));
            }
            Ok(FlatLeafValues::Bool(raw))
        }
        InputKind::Fixed {
            width,
            align_log2,
            data,
        } => {
            let raw = input.to_raw_buf(data);
            let needed = end
                .checked_mul(width as usize)
                .ok_or_else(|| invalid("fixed leaf byte window"))?;
            if needed > raw.len() {
                return Err(invalid("fixed buffer covering row window"));
            }
            let align = 1_usize
                .checked_shl(u32::from(align_log2))
                .ok_or_else(|| invalid("aligned fixed leaf buffer"))?;
            if len != 0 && width != 0 && raw.as_bytes().as_ptr().align_offset(align) != 0 {
                return Err(invalid("aligned fixed leaf buffer"));
            }
            Ok(FlatLeafValues::Fixed { width, data: raw })
        }
        InputKind::Bytes32 { offsets, values } => {
            let off_raw = input.to_raw_buf(offsets);
            let off_buf = off_raw.try_into_typed::<i32>()?;
            let val_raw = input.to_raw_buf(values);
            let count = end
                .checked_add(1)
                .ok_or_else(|| invalid("byte offsets window"))?;
            if count > off_buf.len() {
                return Err(invalid("i32 offset buffer covering row window"));
            }
            Ok(FlatLeafValues::Bytes32 {
                offsets: off_buf,
                values: val_raw,
            })
        }
        InputKind::Bytes64 { offsets, values } => {
            let off_raw = input.to_raw_buf(offsets);
            let off_buf = off_raw.try_into_typed::<i64>()?;
            let val_raw = input.to_raw_buf(values);
            let count = end
                .checked_add(1)
                .ok_or_else(|| invalid("byte offsets window"))?;
            if count > off_buf.len() {
                return Err(invalid("i64 offset buffer covering row window"));
            }
            Ok(FlatLeafValues::Bytes64 {
                offsets: off_buf,
                values: val_raw,
            })
        }
        InputKind::ByteView { views } => {
            let view_raw = input.to_raw_buf(views);
            let view_buf = view_raw.try_into_typed::<u128>()?;
            if end > view_buf.len() {
                return Err(invalid("byte view buffer covering row window"));
            }
            let count = input.variadic_len();
            let mut buffers = Vec::with_capacity(count);
            for i in 0..count {
                buffers.push(input.to_raw_buf(input.variadic_buf(i)));
            }
            Ok(FlatLeafValues::ByteView {
                views: view_buf,
                buffers: buffers.into_boxed_slice(),
            })
        }
        _ => Err(invalid("flat leaf payload")),
    }
}

fn projected<C: ColumnInput>(input: C, selected: &[Option<usize>]) -> Result<LeafColumnData> {
    let len = selected.len();
    let values = terminal(input)?;
    if matches!(values.kind()?, InputKind::Null) {
        return LeafColumnData::null(len);
    }
    let first = selected.first().and_then(|at| *at).unwrap_or(0);
    if selected
        .iter()
        .enumerate()
        .all(|(i, &at)| at == Some(first + i))
    {
        let flat = flat_values(values, values.offset() + first, len)?;
        return Ok(LeafColumnData::new(
            LeafPayload::Flat(flat),
            values.offset() + first,
            len,
            None,
        ));
    }
    let validity = build_validity(len, |row| selected[row].is_some())?;
    if let InputKind::Bool(bits_buf) = values.kind()? {
        let bits = values.bytes(bits_buf);
        let val_off = values.offset();
        let val_end = val_off
            .checked_add(values.len())
            .ok_or_else(|| invalid("boolean dictionary values window"))?;
        if val_end.div_ceil(8) > bits.len() {
            return Err(invalid("boolean buffer covering row window"));
        }
        let mut packed = vec![0_u8; len.div_ceil(8)];
        for (row, at) in selected.iter().enumerate() {
            if let Some(at) = *at {
                if at >= values.len() {
                    return Err(invalid("boolean value index within bounds"));
                }
                set_bit(&mut packed, row, get_bit(bits, val_off + at));
            }
        }
        return Ok(LeafColumnData::new(
            LeafPayload::Flat(FlatLeafValues::Bool(RawBuf::from_vec(packed))),
            0,
            len,
            validity,
        ));
    }
    let keys = selected
        .iter()
        .map(|at| u32::try_from(at.unwrap_or(0)))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| invalid("dictionary indices fitting in u32"))?;
    let flat = flat_values(values, values.offset(), values.len())?;
    let values_validity = validity_window(values, 0, values.len())?;
    Ok(LeafColumnData::new(
        LeafPayload::Dict {
            keys: IrBuf::from_vec(keys),
            values: flat,
            values_offset: values.offset(),
            values_len: values.len(),
            values_validity,
        },
        0,
        len,
        validity,
    ))
}

/// Normalizes logical subwindow `[start, start + len)` of leaf `input`, applying
/// an optional pre-computed `override_validity` mask (which already intersects
/// reachability with `input`'s outer validity when called from nested shredding).
pub(super) fn normalize_window<C: ColumnInput>(
    input: C,
    start: usize,
    len: usize,
    override_validity: Option<Validity>,
) -> Result<LeafColumnData> {
    if start.checked_add(len).is_none_or(|end| end > input.len()) {
        return Err(invalid("leaf row window"));
    }
    let kind = input.kind()?;
    match kind {
        InputKind::Null => LeafColumnData::null(len),
        InputKind::Dict {
            key,
            keys,
            keys_offset,
            keys_len,
            values,
        } => {
            let val_kind = values.kind()?;
            let flat_dict_values = !matches!(
                val_kind,
                InputKind::Null
                    | InputKind::Bool(_)
                    | InputKind::Dict { .. }
                    | InputKind::RunEnd { .. }
            );
            let no_inner_nulls = values.validity().is_none_or(|m| m.null_count() == 0);
            let fast_key_width =
                key == DictKey::U32 || (key == DictKey::I32 && i32::try_from(values.len()).is_ok());
            if flat_dict_values && no_inner_nulls && fast_key_width {
                let key_start = keys_offset
                    .checked_add(input.offset())
                    .and_then(|v| v.checked_add(start))
                    .ok_or_else(|| invalid("dictionary key offset overflow"))?;
                let rel_end = input
                    .offset()
                    .checked_add(start)
                    .and_then(|v| v.checked_add(len))
                    .ok_or_else(|| invalid("dictionary key end overflow"))?;
                if rel_end > keys_len {
                    return Err(invalid("dictionary key buffer covering row window"));
                }
                let validity = match override_validity {
                    Some(v) => v.into_normalized(),
                    None => validity_window(input, start, len)?,
                };
                let (owned_keys, out_offset) = if len == 0 {
                    (IrBuf::empty(), 0)
                } else {
                    let borrowed_keys = input.bytes(keys);
                    let raw = typed_slice::<u32>(borrowed_keys, key_start, len)?;
                    let val_len = values.len();
                    let in_bounds = |(s, e): (usize, usize)| {
                        raw[s..e]
                            .iter()
                            .fold(true, |ok, &k| ok & ((k as usize) < val_len))
                    };
                    if !valid_runs(validity.as_ref().map(Validity::mask), len).all(in_bounds) {
                        return Err(invalid("dictionary key within its values"));
                    }
                    // Zero-copy and zero-promotion for both `UInt32` and non-negative `Int32` keys.
                    let raw_keys = input.to_raw_buf(keys);
                    if !std::ptr::eq(raw_keys.as_bytes(), borrowed_keys) {
                        return Err(invalid(
                            "consistent dictionary key buffer between bytes and to_raw_buf",
                        ));
                    }
                    let rem = raw_keys.len() % size_of::<u32>();
                    let trimmed = if rem == 0 {
                        raw_keys
                    } else {
                        raw_keys.try_slice(0..raw_keys.len() - rem)?
                    };
                    (trimmed.try_into_typed::<u32>()?, key_start)
                };
                let flat = flat_values(values, values.offset(), values.len())?;
                return Ok(LeafColumnData::new(
                    LeafPayload::Dict {
                        keys: owned_keys,
                        values: flat,
                        values_offset: values.offset(),
                        values_len: values.len(),
                        values_validity: None,
                    },
                    out_offset,
                    len,
                    validity,
                ));
            }
            let selected = (0..len)
                .map(|i| {
                    if override_validity.as_ref().is_some_and(|v| !v.is_valid(i)) {
                        Ok(None)
                    } else {
                        value_row(input, start + i)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            projected(input, &selected)
        }
        InputKind::RunEnd { .. } => {
            validate_runs_window(input, start, len)?;
            let selected = (0..len)
                .map(|i| {
                    if override_validity.as_ref().is_some_and(|v| !v.is_valid(i)) {
                        Ok(None)
                    } else {
                        value_row(input, start + i)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            projected(input, &selected)
        }
        _ => {
            let eff_offset = input
                .offset()
                .checked_add(start)
                .ok_or_else(|| invalid("leaf offset overflow"))?;
            let flat = flat_values(input, eff_offset, len)?;
            let validity = match override_validity {
                Some(v) => v.into_normalized(),
                None => validity_window(input, start, len)?,
            };
            Ok(LeafColumnData::new(
                LeafPayload::Flat(flat),
                eff_offset,
                len,
                validity,
            ))
        }
    }
}

pub(crate) fn compute_leaves(schema: &IrSchema, batch: &IrBatch) -> Result<Vec<WriteLeaf>> {
    let mut leaves = Vec::with_capacity(schema.len());
    let rows = batch.num_rows();
    let batch_fields = batch.schema().fields();
    for (idx, expected) in schema.fields().iter().enumerate() {
        shred_column_into(
            expected,
            crate::input::IrColumnInput::new(&batch.columns()[idx], batch_fields[idx].data_type()),
            rows,
            false,
            &mut leaves,
        )?;
    }
    Ok(leaves)
}

#[derive(Clone, Copy)]
struct Ancestor<'a, C: ColumnInput> {
    input: C,
    field_name: &'a str,
    repeated: bool,
    nullable: bool,
}

fn collect<'a, C: ColumnInput>(
    input: C,
    expected: &'a IrField,
    rows: usize,
    map_entries: bool,
    defer_null_errors: bool,
    path: &mut Vec<Ancestor<'a, C>>,
    leaves: &mut Vec<WriteLeaf>,
) -> Result<()> {
    let expected_type = expected.data_type();
    let nullable = !map_entries && expected.is_nullable();
    match (expected_type, input.kind()?) {
        (IrType::Struct(fields), InputKind::Struct { child_count })
            if fields.len() == child_count =>
        {
            path.push(Ancestor {
                input,
                field_name: expected.name(),
                repeated: false,
                nullable,
            });
            for (i, child_field) in fields.iter().enumerate() {
                collect(
                    input.child(i),
                    child_field,
                    rows,
                    false,
                    defer_null_errors,
                    path,
                    leaves,
                )?;
            }
            path.pop();
        }
        (IrType::Map(map), InputKind::List32 { child, .. }) => {
            let InputKind::Struct { child_count: 2 } = child.kind()? else {
                return Err(invalid("map entries struct with two fields"));
            };
            path.push(Ancestor {
                input,
                field_name: expected.name(),
                repeated: true,
                nullable,
            });
            path.push(Ancestor {
                input: child,
                field_name: map.entries_name.as_ref(),
                repeated: false,
                nullable: false,
            });
            collect(
                child.child(0),
                &map.key,
                rows,
                false,
                defer_null_errors,
                path,
                leaves,
            )?;
            collect(
                child.child(1),
                &map.value,
                rows,
                false,
                defer_null_errors,
                path,
                leaves,
            )?;
            path.pop();
            path.pop();
        }
        (IrType::List(elem), InputKind::List32 { child, .. })
        | (IrType::LargeList(elem), InputKind::List64 { child, .. })
        | (IrType::ListView(elem), InputKind::ListView32 { child, .. })
        | (IrType::LargeListView(elem), InputKind::ListView64 { child, .. }) => {
            path.push(Ancestor {
                input,
                field_name: expected.name(),
                repeated: true,
                nullable,
            });
            collect(child, elem, rows, false, defer_null_errors, path, leaves)?;
            path.pop();
        }
        (IrType::FixedSizeList(elem, expected_size), InputKind::FixedList { size, child })
            if *expected_size == size =>
        {
            path.push(Ancestor {
                input,
                field_name: expected.name(),
                repeated: true,
                nullable,
            });
            collect(child, elem, rows, false, defer_null_errors, path, leaves)?;
            path.pop();
        }
        _ => {
            if path.is_empty() {
                push_flat_leaf(expected, input, rows, defer_null_errors, leaves)?;
            } else {
                let leaf_type = input.leaf_type()?;
                check_flat(&leaf_type)?;
                match nested_leaf(input, &leaf_type, expected, nullable, path, rows) {
                    Ok(leaf) => leaves.push(leaf),
                    Err(ShredError::RequiredNull(msg)) if defer_null_errors => {
                        leaves.push(WriteLeaf::deferred_error(leaf_type, rows, msg));
                    }
                    Err(err) => return Err(err.into_parquet()),
                }
            }
        }
    }
    Ok(())
}

fn read_offset<O: par1_ir::Offset + Scalar>(bytes: &[u8], index: usize) -> Result<usize> {
    typed_slice::<O>(bytes, index, 1)?[0]
        .try_as_usize()
        .ok_or_else(|| invalid("valid list offset"))
}

fn read_list_view_range<O: par1_ir::Offset + Scalar>(
    offsets: &[u8],
    sizes: &[u8],
    index: usize,
) -> Result<(usize, Option<usize>)> {
    let raw_o = typed_slice::<O>(offsets, index, 1)?[0];
    let raw_s = typed_slice::<O>(sizes, index, 1)?[0];
    let start = raw_o
        .try_as_usize()
        .ok_or_else(|| invalid("valid list offset"))?;
    let end = raw_o.checked_add(raw_s).and_then(Offset::try_as_usize);
    Ok((start, end))
}

fn child_range<C: ColumnInput>(
    node: Ancestor<'_, C>,
    row: usize,
) -> Result<std::ops::Range<usize>> {
    let at = node
        .input
        .offset()
        .checked_add(row)
        .ok_or_else(|| invalid("list offset overflow"))?;
    let next = at
        .checked_add(1)
        .ok_or_else(|| invalid("list offset overflow"))?;
    let (start, end, len) = match node.input.kind()? {
        InputKind::List32 { offsets, child } => {
            let b = node.input.bytes(offsets);
            (
                read_offset::<i32>(b, at)?,
                Some(read_offset::<i32>(b, next)?),
                child.len(),
            )
        }
        InputKind::List64 { offsets, child } => {
            let b = node.input.bytes(offsets);
            (
                read_offset::<i64>(b, at)?,
                Some(read_offset::<i64>(b, next)?),
                child.len(),
            )
        }
        InputKind::ListView32 {
            offsets,
            sizes,
            child,
        } => {
            let (s, e) = read_list_view_range::<i32>(
                node.input.bytes(offsets),
                node.input.bytes(sizes),
                at,
            )?;
            (s, e, child.len())
        }
        InputKind::ListView64 {
            offsets,
            sizes,
            child,
        } => {
            let (s, e) = read_list_view_range::<i64>(
                node.input.bytes(offsets),
                node.input.bytes(sizes),
                at,
            )?;
            (s, e, child.len())
        }
        InputKind::FixedList { size, child } => {
            let s = size as usize;
            let start = at
                .checked_mul(s)
                .ok_or_else(|| invalid("fixed list offset overflow"))?;
            (
                start,
                at.checked_add(1).and_then(|e| e.checked_mul(s)),
                child.len(),
            )
        }
        _ => return Err(invalid("list storage")),
    };
    let end = end
        .filter(|&end| start <= end && end <= len)
        .ok_or_else(|| invalid("child range within the list values"))?;
    Ok(start..end)
}

struct Gathered<'a, C: ColumnInput> {
    leaf: C,
    field: &'a IrField,
    nullable: bool,
    def: Vec<u8>,
    rep: Vec<u8>,
    slots: Vec<Option<usize>>,
    flat: bool,
}

impl<C: ColumnInput> Gathered<'_, C> {
    fn push(&mut self, def: u8, rep: u8, slot: Option<usize>) {
        self.def.push(def);
        self.rep.push(rep);
        if self.flat {
            self.slots.push(slot);
        } else if let Some(slot) = slot {
            self.slots.push(Some(slot));
        }
    }

    fn row(
        &mut self,
        path: &[Ancestor<'_, C>],
        row: usize,
        def: u8,
        rep: u8,
        depth: u8,
    ) -> std::result::Result<(), ShredError> {
        if let Some((&node, rest)) = path.split_first() {
            if row >= node.input.len() {
                return Err(invalid("ancestor column covering all reached slots").into());
            }
            if node.input.validity().is_some_and(|m| !m.is_valid(row)) {
                if !node.nullable {
                    return Err(ShredError::RequiredNull(required_null_message_name(
                        node.field_name,
                    )));
                }
                self.push(def, rep, None);
                return Ok(());
            }
            let def = def + u8::from(node.nullable);
            if node.repeated {
                let range = child_range(node, row)?;
                if range.is_empty() {
                    self.push(def, rep, None);
                    return Ok(());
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
                let child_row = node
                    .input
                    .offset()
                    .checked_add(row)
                    .ok_or_else(|| invalid("struct child offset overflow"))?;
                self.row(rest, child_row, def, rep, depth)
            }
        } else {
            if row >= self.leaf.len() {
                return Err(invalid("leaf window covering all reached slots").into());
            }
            let slot = value_row(self.leaf, row)?;
            if !self.nullable && slot.is_none() {
                return Err(ShredError::RequiredNull(required_null_message(self.field)));
            }
            self.push(def + u8::from(slot.is_some() && self.nullable), rep, slot);
            Ok(())
        }
    }
}

fn nested_leaf<C: ColumnInput>(
    input: C,
    actual: &IrType,
    expected: &IrField,
    nullable: bool,
    path: &[Ancestor<'_, C>],
    rows: usize,
) -> std::result::Result<WriteLeaf, ShredError> {
    let max_rep = path.iter().filter(|node| node.repeated).count();
    let max_def =
        max_rep + path.iter().filter(|node| node.nullable).count() + usize::from(nullable);
    if max_def > usize::from(MAX_LEVEL) {
        return Err(invalid("supported nesting depth").into());
    }
    let flat = max_rep == 0 && max_def <= 1;
    let values = terminal(input)?;
    let mut gathered = Gathered {
        leaf: input,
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
    let data = if matches!(values.kind()?, InputKind::Null) {
        LeafColumnData::null(len)?
    } else if flat
        && !matches!(
            input.kind()?,
            InputKind::Dict { .. } | InputKind::RunEnd { .. }
        )
    {
        let shift = path
            .iter()
            .try_fold(0_usize, |acc, node| acc.checked_add(node.input.offset()))
            .and_then(|s| values.offset().checked_add(s))
            .ok_or_else(|| invalid("nested leaf offset overflow"))?;
        let flat = flat_values(values, shift, len)?;
        let validity = build_validity(len, |row| gathered.slots[row].is_some())?;
        LeafColumnData::new(LeafPayload::Flat(flat), shift, len, validity)
    } else if gathered
        .slots
        .iter()
        .enumerate()
        .all(|(i, &at)| at == Some(first + i))
    {
        let flat = flat_values(values, values.offset() + first, len)?;
        LeafColumnData::new(LeafPayload::Flat(flat), values.offset() + first, len, None)
    } else {
        projected(input, &gathered.slots)?
    };
    let levels = if flat {
        None
    } else {
        let offsets = Arc::new(ListOffsets::I64(IrBuf::from_vec(starts)));
        let rep = (max_rep != 0).then(|| Arc::new(gathered.rep));
        Some(Arc::new(Levels::try_new(
            gathered.def,
            rep,
            max_def as u8,
            max_rep as u8,
            rows,
            vec![Layer::List(offsets)],
            0,
        )?))
    };
    Ok(WriteLeaf::new(data, actual.clone(), levels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use par1_ir::buffer::IrBuf;

    #[test]
    fn compact_projection_of_a_contiguous_range_keeps_the_pin() {
        let buffer = IrBuf::from(vec![0b100u8]);
        let id = buffer.alloc_id();
        let validity = Validity::try_new(RawBuf::from_vec(vec![0b110]), 0, 3).unwrap();
        let column = par1_ir::IrColumn::from_bool(buffer.into_raw(), 0, 3, validity).unwrap();
        let ty = IrType::Boolean;
        let input = crate::input::IrColumnInput::new(&column, &ty);
        let data = projected(input, &[Some(1), Some(2)]).unwrap();
        drop(column);
        let leaf = WriteLeaf::new(data, IrType::Boolean, None);
        let LeafPayload::Flat(FlatLeafValues::Bool(pin)) = leaf.payload() else {
            panic!("expected a shared bitmap");
        };
        assert_eq!(pin.alloc_id(), id);
        assert_eq!(pin.as_bytes(), &[0b100]);
        assert_eq!(leaf.offset(), 1);
        assert_eq!(leaf.value_len(), 2);
    }
}
