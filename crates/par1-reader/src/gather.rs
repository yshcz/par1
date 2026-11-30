//! Gather decoded values and insert padding without constructing arrays in an adapter.

use std::collections::HashMap;

use par1_format::errors::{ParquetError, Result};
use par1_ir::Offset;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, IrColumn, IrNulls, Offsets, Scalar, Values};
use par1_ir::schema::{DataType as D, IntervalUnit};

/// A contiguous run of decoded rows, or of default padding rows.
#[derive(Clone, Copy)]
pub(crate) struct Span<'a> {
    pub(crate) source: Option<(&'a IrColumn, usize)>,
    pub(crate) len: usize,
}

fn invalid() -> ParquetError {
    ParquetError::General("column layout or range does not match the gather".to_owned())
}

fn reserve<T>(values: &mut Vec<T>, additional: usize) -> Result<()> {
    values.try_reserve_exact(additional).map_err(|e| {
        ParquetError::General(format!("cannot allocate {additional} gathered values: {e}"))
    })
}

fn rows<'a>(spans: &'a [Span<'a>]) -> impl Iterator<Item = Option<(&'a IrColumn, usize)>> + 'a {
    spans.iter().flat_map(|span| {
        (0..span.len).map(move |i| span.source.map(|(col, start)| (col, start + i)))
    })
}

pub(crate) fn null_count(column: &IrColumn) -> usize {
    match column.data() {
        C::Dictionary { keys, .. } => column.nulls().map_or_else(
            || {
                keys.nulls().map_or(0, |n| {
                    n.mask()
                        .window(column.offset(), column.len())
                        .expect("dictionary window fits its keys")
                        .null_count()
                })
            },
            IrNulls::null_count,
        ),
        _ => column.nulls().map_or(0, IrNulls::null_count),
    }
}

fn validity(spans: &[Span<'_>], len: usize, nullable: bool) -> Result<Option<IrNulls>> {
    let count: usize = spans
        .iter()
        .map(|s| match s.source {
            Some((column, start)) => column.nulls().map_or(0, |n| {
                n.mask()
                    .window(start, s.len)
                    .expect("source window was checked")
                    .null_count()
            }),
            None if nullable => s.len,
            None => 0,
        })
        .sum();
    if count == 0 {
        return Ok(None);
    }
    let mut bits = BitBufferBuilder::try_with_capacity(len)?;
    for span in spans {
        match span
            .source
            .and_then(|(column, start)| column.nulls().map(|n| (n.mask(), start)))
        {
            Some((mask, start)) => {
                bits.try_append_bitmap(mask.bytes(), mask.offset() + start, span.len)?
            }
            None => bits.try_append_n(span.len, span.source.is_some() || !nullable)?,
        }
    }
    let (bits, len) = bits.finish();
    Ok(Some(IrNulls::new(
        Values::Owned(bits),
        0,
        len,
        Some(count),
    )?))
}

fn scalars<T: Scalar + Default>(
    spans: &[Span<'_>],
    len: usize,
    buffer: impl Fn(&C) -> Option<&Values<T>>,
) -> Result<Values<T>> {
    let mut out = Vec::new();
    reserve(&mut out, len)?;
    for span in spans {
        if let Some((column, start)) = span.source {
            let start = column.offset() + start;
            let values = buffer(column.data()).ok_or_else(invalid)?.as_slice()?;
            out.extend_from_slice(values.get(start..start + span.len).ok_or_else(invalid)?);
        } else {
            out.resize(out.len() + span.len, T::default());
        }
    }
    Ok(Values::Owned(out))
}

fn binary_value(column: &IrColumn, row: usize) -> Result<&[u8]> {
    let C::Binary { offsets, values } = column.data() else {
        return Err(invalid());
    };
    let row = column.offset() + row;
    let start = offsets.get(row)?.ok_or_else(invalid)?;
    let end = offsets.get(row + 1)?.ok_or_else(invalid)?;
    values.bytes().get(start..end).ok_or_else(invalid)
}

fn binary<O: Offset>(spans: &[Span<'_>], len: usize) -> Result<(Vec<O>, Values<u8>)> {
    let mut total = 0usize;
    for (column, row) in rows(spans).flatten() {
        total = total
            .checked_add(binary_value(column, row)?.len())
            .ok_or_else(invalid)?;
    }
    O::try_from_usize(total)?;
    let mut values = Vec::new();
    reserve(&mut values, total)?;
    let mut offsets = Vec::new();
    reserve(&mut offsets, len.checked_add(1).ok_or_else(invalid)?)?;
    offsets.push(O::ZERO);
    for pick in rows(spans) {
        if let Some((column, row)) = pick {
            values.extend_from_slice(binary_value(column, row)?);
        }
        offsets.push(O::try_from_usize(values.len())?);
    }
    Ok((offsets, Values::Owned(values)))
}

fn views(spans: &[Span<'_>], len: usize) -> Result<C> {
    let mut views = Vec::new();
    reserve(&mut views, len)?;
    let mut buffers = Vec::new();
    let mut mapped = HashMap::new();
    for pick in rows(spans) {
        let mut view = 0;
        if let Some((column, row)) = pick {
            let C::View {
                views,
                buffers: source,
            } = column.data()
            else {
                return Err(invalid());
            };
            view = views.as_slice()?[column.offset() + row];
            if view as u32 > 12 {
                let old = (view >> 64) as u32;
                let buffer = source.get(old as usize).ok_or_else(invalid)?;
                let id = (std::ptr::from_ref(column), old);
                let new = if let Some(&new) = mapped.get(&id) {
                    new
                } else {
                    let new = u32::try_from(buffers.len()).map_err(|_| invalid())?;
                    let Values::Shared(buffer) = buffer else {
                        return Err(invalid());
                    };
                    buffers.push(Values::Shared(buffer.clone()));
                    mapped.insert(id, new);
                    new
                };
                view = (view & !(u128::from(u32::MAX) << 64)) | (u128::from(new) << 64);
            }
        }
        views.push(view);
    }
    Ok(C::View {
        views: Values::Owned(views),
        buffers,
    })
}

fn fixed_binary(spans: &[Span<'_>], len: usize, width: usize) -> Result<C> {
    let total = len.checked_mul(width).ok_or_else(invalid)?;
    let mut out = Vec::new();
    reserve(&mut out, total)?;
    for span in spans {
        let bytes = span.len * width;
        if let Some((column, start)) = span.source {
            let C::FixedSizeBinary {
                values,
                width: actual,
            } = column.data()
            else {
                return Err(invalid());
            };
            if *actual != width {
                return Err(invalid());
            }
            let start = (column.offset() + start) * width;
            out.extend_from_slice(
                values
                    .bytes()
                    .get(start..start + bytes)
                    .ok_or_else(invalid)?,
            );
        } else {
            out.resize(out.len() + bytes, 0);
        }
    }
    Ok(C::FixedSizeBinary {
        width,
        values: Values::Owned(out),
    })
}

/// Gathers rows in span order, filling absent spans with defaults.
pub(crate) fn gather(ty: &D, nullable: bool, spans: &[Span<'_>]) -> Result<IrColumn> {
    let mut len = 0usize;
    for span in spans {
        len = len.checked_add(span.len).ok_or_else(invalid)?;
        if let Some((column, start)) = span.source
            && start
                .checked_add(span.len)
                .is_none_or(|end| end > column.len())
        {
            return Err(invalid());
        }
    }
    macro_rules! scalar {
        ($kind:ident) => {
            C::$kind(scalars(spans, len, |data| match data {
                C::$kind(values) => Some(values),
                _ => None,
            })?)
        };
    }
    let data = match ty {
        D::Null => C::Null,
        D::Boolean => {
            let mut out = BitBufferBuilder::try_with_capacity(len)?;
            for span in spans {
                if let Some((column, start)) = span.source {
                    let C::Boolean(bits) = column.data() else {
                        return Err(invalid());
                    };
                    out.try_append_bitmap(bits.bytes(), column.offset() + start, span.len)?;
                } else {
                    out.try_append_n(span.len, false)?;
                }
            }
            C::Boolean(Values::Owned(out.into_vec()))
        }
        D::Int8 => scalar!(Int8),
        D::Int16 => scalar!(Int16),
        D::Int32 | D::Date32 | D::Time32(_) | D::Decimal32(..) => scalar!(Int32),
        D::Int64
        | D::Date64
        | D::Time64(_)
        | D::Timestamp(..)
        | D::Duration(_)
        | D::Decimal64(..) => scalar!(Int64),
        D::UInt8 => scalar!(UInt8),
        D::UInt16 => scalar!(UInt16),
        D::UInt32 => scalar!(UInt32),
        D::UInt64 => scalar!(UInt64),
        D::Float16 => scalar!(Float16),
        D::Float32 => scalar!(Float32),
        D::Float64 => scalar!(Float64),
        D::Decimal128(..) => scalar!(Decimal128),
        D::Decimal256(..) => scalar!(Decimal256),
        D::Interval(IntervalUnit::YearMonth) => scalar!(YearMonth),
        D::Interval(IntervalUnit::DayTime) => scalar!(DayTime),
        D::Interval(IntervalUnit::MonthDayNano) => scalar!(MonthDayNano),
        D::Binary | D::Utf8 => {
            let (offsets, values) = binary::<i32>(spans, len)?;
            C::Binary {
                offsets: offsets32(offsets),
                values,
            }
        }
        D::LargeBinary | D::LargeUtf8 => {
            let (offsets, values) = binary::<i64>(spans, len)?;
            C::Binary {
                offsets: offsets64(offsets),
                values,
            }
        }
        D::BinaryView | D::Utf8View => views(spans, len)?,
        D::FixedSizeBinary(width) => {
            fixed_binary(spans, len, usize::try_from(*width).map_err(|_| invalid())?)?
        }
        _ => return Err(ParquetError::NYI(format!("gather for {ty}"))),
    };
    let nulls = if matches!(data, C::Null | C::Dictionary { .. }) {
        None
    } else {
        validity(spans, len, nullable)?
    };
    Ok(IrColumn::new(data, 0, len, nulls)?)
}

pub(crate) fn offsets32(values: Vec<i32>) -> Offsets {
    Offsets::I32(Values::Owned(values))
}

pub(crate) fn offsets64(values: Vec<i64>) -> Offsets {
    Offsets::I64(Values::Owned(values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathers_a_sliced_scalar_window_with_nullable_padding() {
        let values = IrColumn::new(C::Int32(Values::Owned(vec![4, 7, 9])), 1, 2, None).unwrap();
        let spans = [
            Span {
                source: None,
                len: 1,
            },
            Span {
                source: Some((&values, 1)),
                len: 1,
            },
        ];
        let result = gather(&D::Int32, true, &spans).unwrap();
        let C::Int32(values) = result.data() else {
            panic!("expected integer storage")
        };
        assert_eq!(values.as_slice().unwrap(), &[0, 9]);
        assert_eq!(null_count(&result), 1);
        assert!(!result.nulls().unwrap().mask().is_valid(0));
    }
}
