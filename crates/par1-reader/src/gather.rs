//! Gather decoded values and insert padding without constructing arrays in an adapter.

use std::collections::HashMap;
use std::sync::Arc;

use par1_format::errors::{ParquetError, Result};
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_ir::column::{ColumnData as C, IrColumn, IrNulls, Offsets, Scalar, Values};
use par1_ir::schema::{DataType as D, Field, IntervalUnit};
use par1_ir::{Mask, Offset};
use par1_kernel::bitpack::low_bits;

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
        C::Null => column.len(),
        C::Dictionary { keys, .. } => {
            let outer = column.nulls().map(IrNulls::mask);
            let keys = keys.nulls().map(|n| {
                n.mask()
                    .window(column.offset(), column.len())
                    .expect("dictionary window fits its keys")
            });
            match (outer, keys) {
                (Some(a), Some(b)) => {
                    column.len()
                        - words(a)
                            .zip(words(b))
                            .take(column.len().div_ceil(64))
                            .map(|(a, b)| (a & b).count_ones() as usize)
                            .sum::<usize>()
                }
                (Some(n), None) | (None, Some(n)) => n.null_count(),
                (None, None) => 0,
            }
        }
        _ => column.nulls().map_or(0, IrNulls::null_count),
    }
}

fn words(mask: Mask<'_>) -> impl Iterator<Item = u64> + '_ {
    let chunks = BitChunks::new(mask.bytes(), mask.offset(), mask.len());
    (0..mask.len().div_ceil(64)).map(move |i| {
        if i < chunks.chunk_len() {
            chunks.chunk(i)
        } else {
            chunks.remainder_bits()
        }
    })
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

fn structure(fields: &[Field], spans: &[Span<'_>]) -> Result<C> {
    let mut children = Vec::with_capacity(fields.len());
    for (index, field) in fields.iter().enumerate() {
        let mut child_spans = Vec::new();
        reserve(&mut child_spans, spans.len())?;
        for &span in spans {
            let source = if let Some((column, start)) = span.source {
                let C::Struct(children) = column.data() else {
                    return Err(invalid());
                };
                Some((
                    children.get(index).ok_or_else(invalid)?,
                    column.offset() + start,
                ))
            } else {
                None
            };
            child_spans.push(Span {
                source,
                len: span.len,
            });
        }
        children.push(gather(
            field.data_type(),
            field.is_nullable(),
            &child_spans,
        )?);
    }
    Ok(C::Struct(children))
}

fn fixed_list(field: &Field, size: usize, spans: &[Span<'_>]) -> Result<C> {
    let mut child_spans = Vec::new();
    reserve(&mut child_spans, spans.len())?;
    for &span in spans {
        let source = if let Some((column, start)) = span.source {
            let C::FixedSizeList {
                child,
                size: actual,
            } = column.data()
            else {
                return Err(invalid());
            };
            if *actual != size {
                return Err(invalid());
            }
            let start = (column.offset() + start)
                .checked_mul(size)
                .ok_or_else(invalid)?;
            Some((child.as_ref(), start))
        } else {
            None
        };
        child_spans.push(Span {
            source,
            len: span.len.checked_mul(size).ok_or_else(invalid)?,
        });
    }
    let child = gather(field.data_type(), field.is_nullable(), &child_spans)?;
    Ok(C::FixedSizeList {
        size,
        child: Box::new(child),
    })
}

fn list<O: Offset>(
    field: &Field,
    view: bool,
    spans: &[Span<'_>],
    len: usize,
    offsets_type: impl Fn(Vec<O>) -> Offsets,
) -> Result<C> {
    let mut child_spans: Vec<Span<'_>> = Vec::new();
    let mut offsets = Vec::new();
    let mut sizes = Vec::new();
    reserve(
        &mut offsets,
        len.checked_add(usize::from(!view)).ok_or_else(invalid)?,
    )?;
    if view {
        reserve(&mut sizes, len)?;
    }
    let mut at = 0usize;
    for row in rows(spans) {
        offsets.push(O::try_from_usize(at)?);
        let size = if let Some((column, row)) = row {
            let C::List {
                offsets,
                sizes,
                child,
            } = column.data()
            else {
                return Err(invalid());
            };
            let row = column.offset() + row;
            let start = offsets.get(row)?.ok_or_else(invalid)?;
            let size = match sizes {
                Some(sizes) => sizes.get(row)?.ok_or_else(invalid)?,
                None => offsets
                    .get(row + 1)?
                    .and_then(|end| end.checked_sub(start))
                    .ok_or_else(invalid)?,
            };
            if size != 0 {
                if let Some(last) = child_spans.last_mut()
                    && let Some((previous, first)) = last.source
                    && std::ptr::eq(previous, child.as_ref())
                    && first.checked_add(last.len) == Some(start)
                {
                    last.len = last.len.checked_add(size).ok_or_else(invalid)?;
                } else {
                    child_spans
                        .try_reserve(1)
                        .map_err(|e| ParquetError::General(e.to_string()))?;
                    child_spans.push(Span {
                        source: Some((child, start)),
                        len: size,
                    });
                }
            }
            size
        } else {
            0
        };
        at = at.checked_add(size).ok_or_else(invalid)?;
        if view {
            sizes.push(O::try_from_usize(size)?);
        }
    }
    if !view {
        offsets.push(O::try_from_usize(at)?);
    }
    let child = gather(field.data_type(), field.is_nullable(), &child_spans)?;
    Ok(C::List {
        offsets: offsets_type(offsets),
        sizes: view.then(|| offsets_type(sizes)),
        child: Box::new(child),
    })
}

fn dictionary(key: &D, value: &D, spans: &[Span<'_>], nullable: bool) -> Result<C> {
    let mut key_spans = Vec::new();
    reserve(&mut key_spans, spans.len())?;
    let mut source_values = None;
    let mut padding = false;
    for &span in spans {
        let source = if let Some((column, start)) = span.source {
            let C::Dictionary { keys, values } = column.data() else {
                return Err(invalid());
            };
            if source_values.is_some_and(|prior| !Arc::ptr_eq(prior, values)) {
                return Err(invalid());
            }
            source_values = Some(values);
            Some((keys.as_ref(), column.offset() + start))
        } else {
            padding |= span.len > 0;
            None
        };
        key_spans.push(Span {
            source,
            len: span.len,
        });
    }
    let keys = gather(key, nullable || *value == D::Null, &key_spans)?;
    let keys = merge_dictionary_validity(keys, spans)?;
    let needs_default = padding && !nullable && *value != D::Null;
    let values = match source_values {
        Some(v) if !v.is_empty() || !needs_default => Arc::clone(v),
        _ => Arc::new(
            if needs_default {
                gather(
                    value,
                    false,
                    &[Span {
                        source: None,
                        len: 1,
                    }],
                )?
            } else {
                IrColumn::new_empty(value)?
            }
            .into_shared(),
        ),
    };
    Ok(C::Dictionary {
        keys: Box::new(keys),
        values,
    })
}

/// Combines any outer dictionary validity with the gathered validity of its keys.
fn merge_dictionary_validity(keys: IrColumn, spans: &[Span<'_>]) -> Result<IrColumn> {
    if !spans
        .iter()
        .any(|s| s.source.is_some_and(|(column, _)| column.nulls().is_some()))
    {
        return Ok(keys);
    }
    let key_mask = keys.nulls().map(IrNulls::mask);
    let mut bits = BitBufferBuilder::try_with_capacity(keys.len())?;
    let mut count = 0;
    for span in spans {
        let outer = span
            .source
            .and_then(|(col, start)| col.nulls().map(|n| (n, start)))
            .map(|(n, start)| n.mask().window(start, span.len))
            .transpose()?;
        let keys = key_mask
            .map(|m| m.window(bits.len(), span.len))
            .transpose()?;
        let outer = outer
            .into_iter()
            .flat_map(words)
            .chain(std::iter::repeat(u64::MAX));
        let keys = keys
            .into_iter()
            .flat_map(words)
            .chain(std::iter::repeat(u64::MAX));
        for (i, (outer, key)) in (0..span.len).step_by(64).zip(outer.zip(keys)) {
            let len = (span.len - i).min(64);
            let word = outer & key & low_bits(len as u32);
            count += len - word.count_ones() as usize;
            bits.append_word(word, len);
        }
    }
    if count == 0 {
        return Ok(keys);
    }
    let (data, offset, len, _) = keys.into_parts();
    let nulls = IrNulls::new(Values::Owned(bits.into_vec()), 0, len, Some(count))?;
    Ok(IrColumn::new(data, offset, len, Some(nulls))?)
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
        D::Struct(fields) => structure(fields, spans)?,
        D::FixedSizeList(field, size) => {
            fixed_list(field, usize::try_from(*size).map_err(|_| invalid())?, spans)?
        }
        D::List(field) | D::ListView(field) | D::Map(field, _) => {
            list(field, matches!(ty, D::ListView(_)), spans, len, offsets32)?
        }
        D::LargeList(field) | D::LargeListView(field) => list(
            field,
            matches!(ty, D::LargeListView(_)),
            spans,
            len,
            offsets64,
        )?,
        D::Dictionary(key, value) => dictionary(key, value, spans, nullable)?,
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

    #[test]
    fn gathers_both_levels_of_dictionary_nulls_onto_keys() {
        let values = Arc::new(
            IrColumn::new(C::Int32(Values::Owned(vec![9])), 0, 1, None)
                .unwrap()
                .into_shared(),
        );
        let key_bits = IrNulls::new(Values::Owned(vec![0b0110_1100]), 2, 5, Some(1)).unwrap();
        let keys = IrColumn::new(C::Int8(Values::Owned(vec![0; 6])), 1, 5, Some(key_bits)).unwrap();
        let outer_bits = IrNulls::new(Values::Owned(vec![0b0011_0000]), 3, 4, Some(2)).unwrap();
        let dict = IrColumn::new(
            C::Dictionary {
                keys: Box::new(keys),
                values: Arc::clone(&values),
            },
            1,
            4,
            Some(outer_bits),
        )
        .unwrap();
        let ty = D::Dictionary(Box::new(D::Int8), Box::new(D::Int32));
        let gathered = gather(
            &ty,
            true,
            &[
                Span {
                    source: None,
                    len: 1,
                },
                Span {
                    source: Some((&dict, 1)),
                    len: 3,
                },
                Span {
                    source: Some((&dict, 0)),
                    len: 1,
                },
            ],
        )
        .unwrap();
        assert_eq!(null_count(&dict), 3);
        assert!(gathered.nulls().is_none());
        let C::Dictionary {
            keys,
            values: gathered_values,
        } = gathered.data()
        else {
            panic!("expected dictionary")
        };
        assert!(Arc::ptr_eq(&values, gathered_values));
        let valid = keys.nulls().unwrap().mask();
        assert_eq!(
            (0..5).map(|i| valid.is_valid(i)).collect::<Vec<_>>(),
            [false, false, true, false, false]
        );
        assert_eq!(null_count(&gathered), 4);
    }

    #[test]
    fn gathers_list_children_in_span_order() {
        let child = IrColumn::new(C::Int32(Values::Owned(vec![1, 2, 3])), 0, 3, None).unwrap();
        let list = IrColumn::new(
            C::List {
                offsets: offsets32(vec![0, 2, 3]),
                sizes: None,
                child: Box::new(child),
            },
            0,
            2,
            None,
        )
        .unwrap();
        let spans = [
            Span {
                source: Some((&list, 1)),
                len: 1,
            },
            Span {
                source: Some((&list, 0)),
                len: 1,
            },
        ];
        let ty = D::List(Box::new(Field::new("element", D::Int32, false)));
        let result = gather(&ty, false, &spans).unwrap();
        let C::List {
            offsets: Offsets::I32(offsets),
            child,
            ..
        } = result.data()
        else {
            panic!("expected list storage")
        };
        let C::Int32(values) = child.data() else {
            panic!("expected integer storage")
        };
        assert_eq!(offsets.as_slice().unwrap(), &[0, 1, 3]);
        assert_eq!(values.as_slice().unwrap(), &[3, 1, 2]);
    }
}
