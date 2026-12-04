//! Preparation and normalization of columnar leaf storage.

use crate::column::input::{invalid, window};
use par1_format::errors::Result;
use par1_ir::bit::{count_set_bits, get_bit, set_bit};
use par1_ir::column::{ColumnData, Values};
use par1_ir::mask::valid_runs;
use par1_ir::{IrColumn, IrNulls};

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

fn terminal(mut column: &IrColumn) -> &IrColumn {
    while let ColumnData::Dictionary { values, .. } | ColumnData::RunEndEncoded { values, .. } =
        column.data()
    {
        column = values;
    }
    column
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
    let values = terminal(column);
    if matches!(values.data(), ColumnData::Null) {
        return null_int32(len);
    }
    let first = selected.first().and_then(|at| *at).unwrap_or(0);
    if selected
        .iter()
        .enumerate()
        .all(|(i, &at)| at == Some(first + i))
    {
        let (layout, offset, _, _) = values.clone().into_parts();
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
        values: Box::new(values.clone()),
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

#[cfg(test)]
mod normalization_tests {
    use super::*;
    use par1_ir::buffer::SharedBuffer;

    #[test]
    fn normalization_retains_pinned_dictionary_values() {
        let buffer = SharedBuffer::from_vec(vec![7, 11]);
        let id = buffer.alloc_id();
        let keys =
            IrColumn::new(ColumnData::UInt32(Values::Owned(vec![1, 0, 1])), 0, 3, None).unwrap();
        let values = IrColumn::new(ColumnData::UInt8(Values::Shared(buffer)), 0, 2, None).unwrap();
        let dictionary = IrColumn::new(
            ColumnData::Dictionary {
                keys: Box::new(keys),
                values: Box::new(values),
            },
            0,
            3,
            None,
        )
        .unwrap();
        verify_null_counts(&dictionary).unwrap();
        let normalized = normalize(dictionary).unwrap();
        let ColumnData::Dictionary { values, .. } = normalized.data() else {
            panic!("expected a retained dictionary")
        };
        let ColumnData::UInt8(Values::Shared(buffer)) = values.data() else {
            panic!("expected pinned values")
        };
        assert_eq!(buffer.alloc_id(), id);
        assert_eq!(buffer.bytes(), &[7, 11]);
    }
}
