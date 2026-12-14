//! Remapping normalized dictionary input to the Parquet dictionary.

use super::input::{dictionary_values, invalid, validity, window};
use super::mask_window;
use par1_format::errors::{ParquetError, Result};
use par1_ir::buffer::SharedBuffer;
use par1_ir::column::{ColumnData, Offsets, Values};
use par1_ir::mask::valid_runs;
use par1_ir::schema::DataType;
use par1_ir::{IrColumn, Mask};

const UNMAPPED: u32 = u32::MAX;
const PENDING: u32 = u32::MAX - 1;

pub(crate) fn keyed_values(mut data_type: &DataType) -> (&DataType, bool) {
    static INT32: DataType = DataType::Int32;
    let mut keyed = false;
    loop {
        match data_type {
            DataType::Dictionary(_, values) => data_type = values,
            DataType::RunEndEncoded(_, values) => data_type = values.data_type(),
            DataType::Null => return (&INT32, keyed),
            DataType::Boolean => return (data_type, false),
            _ => return (data_type, keyed),
        }
        keyed = true;
    }
}

pub(crate) fn is_keyed(array: &IrColumn) -> bool {
    dictionary_values(array).is_some()
}

pub(crate) fn keyed_state<'a, T: Default>(
    slot: &'a mut Option<Box<T>>,
    array: &IrColumn,
) -> Option<&'a mut T> {
    is_keyed(array).then(|| &mut **slot.get_or_insert_with(Box::default))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct KeyedInput<'a> {
    pub(crate) keys: &'a [u32],
    pub(crate) values: &'a IrColumn,
    pub(crate) nulls: Option<Mask<'a>>,
}

pub(crate) fn downcast_keyed(array: &IrColumn) -> Result<KeyedInput<'_>> {
    let ColumnData::Dictionary { keys, values } = array.data() else {
        return Err(invalid("a dictionary"));
    };
    let ColumnData::UInt32(raw) = keys.data() else {
        return Err(invalid("u32 dictionary keys"));
    };
    let keys = window(raw, keys)?;
    Ok(KeyedInput {
        keys: &keys[array.offset()..array.offset() + array.len()],
        values,
        nulls: validity(array),
    })
}

fn shared<T>(values: &Values<T>) -> Option<&SharedBuffer> {
    match values {
        Values::Shared(buffer) => Some(buffer),
        Values::Owned(_) => None,
    }
}

#[inline(never)]
fn visit_buffers<'a>(
    column: &'a IrColumn,
    visit: &mut dyn FnMut(&'a SharedBuffer) -> bool,
) -> bool {
    if let Some(nulls) = column.nulls()
        && !shared(nulls.bits()).is_some_and(&mut *visit)
    {
        return false;
    }
    macro_rules! one {
        ($v:expr) => {
            shared($v).is_some_and(&mut *visit)
        };
    }
    match column.data() {
        ColumnData::Null => true,
        ColumnData::Boolean(v) | ColumnData::UInt8(v) => one!(v),
        ColumnData::Int8(v) => one!(v),
        ColumnData::Int16(v) => one!(v),
        ColumnData::Int32(v) | ColumnData::YearMonth(v) => one!(v),
        ColumnData::Int64(v) => one!(v),
        ColumnData::UInt16(v) | ColumnData::Float16(v) => one!(v),
        ColumnData::UInt32(v) => one!(v),
        ColumnData::UInt64(v) => one!(v),
        ColumnData::Float32(v) => one!(v),
        ColumnData::Float64(v) => one!(v),
        ColumnData::Decimal128(v) => one!(v),
        ColumnData::Decimal256(v) => one!(v),
        ColumnData::DayTime(v) => one!(v),
        ColumnData::MonthDayNano(v) => one!(v),
        ColumnData::FixedSizeBinary { values, .. } => one!(values),
        ColumnData::Binary { offsets, values } => {
            let offsets = match offsets {
                Offsets::I32(v) => one!(v),
                Offsets::I64(v) => one!(v),
            };
            offsets && one!(values)
        }
        ColumnData::View { views, buffers } => one!(views) && buffers.iter().all(|v| one!(v)),
        _ => false,
    }
}

/// A dictionary's logical window and the allocations it reads, pinned for
/// the lifetime of the memoized conversion or remapping table.
#[derive(Debug, Default)]
pub(crate) struct Cached {
    window: Option<Window>,
    buffers: Vec<SharedBuffer>,
}

#[derive(Debug, PartialEq, Eq)]
struct Window {
    kind: std::mem::Discriminant<ColumnData>,
    offset: usize,
    rows: usize,
    nulls_offset: Option<usize>,
    width: usize,
}

impl Window {
    fn of(values: &IrColumn) -> Self {
        let width = match values.data() {
            ColumnData::Binary {
                offsets: Offsets::I32(_),
                ..
            } => 4,
            ColumnData::Binary {
                offsets: Offsets::I64(_),
                ..
            } => 8,
            ColumnData::FixedSizeBinary { width, .. } => *width,
            _ => 0,
        };
        Self {
            kind: std::mem::discriminant(values.data()),
            offset: values.offset(),
            rows: values.len(),
            nulls_offset: validity(values).map(|mask| mask.offset()),
            width,
        }
    }
}

impl Cached {
    pub(crate) fn is_of(&mut self, values: &IrColumn) -> bool {
        let window = Window::of(values);
        let same = self.window.as_ref() == Some(&window)
            && {
                let mut old = self.buffers.iter();
                visit_buffers(values, &mut |new| {
                    old.next().is_some_and(|old| {
                    (old.is_empty() && new.is_empty()) || (
                        old.alloc_id() == new.alloc_id()
                        && old.allocation_range().is_some_and(|range| Some(range) == new.allocation_range())
                        // Claimed coordinates do not authorize skipping layout
                        // validation when the adapter supplies different bytes.
                        && std::ptr::eq(old.bytes(), new.bytes())
                    )
                })
                }) && old.next().is_none()
            };
        if !same {
            self.clear();
            if visit_buffers(values, &mut |buffer| {
                self.buffers.push(buffer.clone());
                true
            }) {
                self.window = Some(window);
            } else {
                self.buffers.clear();
            }
        }
        same
    }

    pub(crate) fn clear(&mut self) {
        self.window = None;
        self.buffers.clear();
    }
}

type InternEntriesFn<'a> = &'a mut dyn FnMut(&[u32], &mut Vec<u32>) -> Result<()>;

/// Parquet keys for the input dictionary's entries.
#[derive(Debug, Default)]
pub(crate) struct Remap {
    dictionary: Cached,
    table: Vec<u32>,
    lens: Vec<u32>,
    keys: Vec<u32>,
    pending: Vec<u32>,
    interned: Vec<u32>,
}

impl Remap {
    pub(crate) fn clear(&mut self) {
        self.dictionary.clear();
        self.table.clear();
        self.lens.clear();
    }

    fn load(&mut self, values: &IrColumn) {
        if !self.dictionary.is_of(values) {
            self.table.clear();
            self.lens.clear();
        }
        self.table.resize(values.len(), UNMAPPED);
    }

    #[inline]
    pub(crate) fn map(
        &mut self,
        array: KeyedInput<'_>,
        start: usize,
        len: usize,
        out: &mut Vec<u32>,
        intern: impl FnOnce(&[u32], &mut Vec<u32>) -> Result<()>,
    ) -> Result<()> {
        let mut intern = Some(intern);
        self.map_erased(array, start, len, out, &mut |pending, interned| {
            intern.take().expect("intern called once")(pending, interned)
        })
    }

    #[inline(never)]
    fn map_erased(
        &mut self,
        array: KeyedInput<'_>,
        start: usize,
        len: usize,
        out: &mut Vec<u32>,
        intern: InternEntriesFn<'_>,
    ) -> Result<()> {
        self.load(array.values);
        let validity = mask_window(array.nulls, start, len)?;
        let keys = valid_keys(&array.keys[start..start + len], validity, &mut self.keys);
        let table = self.table.as_slice();
        let at = out.len();

        let mut missing = false;
        out.extend(keys.iter().map(|&k| {
            let p = table[k as usize];
            missing |= p == UNMAPPED;
            p
        }));
        if !missing {
            return Ok(());
        }
        intern_missing(
            &mut self.table,
            &mut self.pending,
            &mut self.interned,
            keys,
            at,
            out,
            intern,
        )
    }

    #[inline]
    #[expect(clippy::too_many_arguments, reason = "same as map, plus sizing")]
    pub(crate) fn map_within(
        &mut self,
        array: KeyedInput<'_>,
        start: usize,
        len: usize,
        budget: usize,
        entry_len: impl Fn(usize) -> u32,
        out: &mut Vec<u32>,
        intern: impl FnOnce(&[u32], &mut Vec<u32>) -> Result<()>,
    ) -> Result<Option<usize>> {
        let mut intern = Some(intern);
        self.map_within_erased(
            array,
            start,
            len,
            budget,
            &entry_len,
            out,
            &mut |pending, interned| intern.take().expect("intern called once")(pending, interned),
        )
    }

    #[inline(never)]
    #[expect(clippy::too_many_arguments, reason = "same as map, plus sizing")]
    fn map_within_erased(
        &mut self,
        array: KeyedInput<'_>,
        start: usize,
        len: usize,
        budget: usize,
        entry_len: &dyn Fn(usize) -> u32,
        out: &mut Vec<u32>,
        intern: InternEntriesFn<'_>,
    ) -> Result<Option<usize>> {
        let values = array.values;
        self.load(values);
        if self.lens.len() != values.len() {
            self.lens.clear();
            self.lens.extend((0..values.len()).map(entry_len));
        }
        let validity = mask_window(array.nulls, start, len)?;
        let keys = valid_keys(&array.keys[start..start + len], validity, &mut self.keys);
        let (table, lens) = (self.table.as_slice(), self.lens.as_slice());
        let at = out.len();
        let (mut missing, mut total) = (false, 0);
        out.resize(at + keys.len(), 0);
        for (o, &k) in out[at..].iter_mut().zip(keys) {
            let p = table[k as usize];
            missing |= p == UNMAPPED;
            total += lens[k as usize] as usize;
            *o = p;
        }
        if total > budget {
            out.truncate(at);
            return Ok(None);
        }
        if missing {
            intern_missing(
                &mut self.table,
                &mut self.pending,
                &mut self.interned,
                keys,
                at,
                out,
                intern,
            )?;
        }
        Ok(Some(total))
    }
}

#[inline(never)]
fn intern_missing(
    table: &mut [u32],
    pending: &mut Vec<u32>,
    interned: &mut Vec<u32>,
    keys: &[u32],
    at: usize,
    out: &mut Vec<u32>,
    intern: InternEntriesFn<'_>,
) -> Result<()> {
    pending.clear();
    for &k in keys {
        let p = &mut table[k as usize];
        if *p == UNMAPPED {
            *p = PENDING;
            pending.push(k);
        }
    }
    interned.clear();
    let result = intern(pending, interned);
    if result.is_err() || interned.len() != pending.len() {
        for &k in pending.iter() {
            table[k as usize] = UNMAPPED;
        }
        out.truncate(at);
        return result.and(Err(ParquetError::General(
            "dictionary entries interned partly".to_string(),
        )));
    }
    for (&k, &p) in pending.iter().zip(interned.iter()) {
        table[k as usize] = p;
    }
    for (o, &k) in out[at..].iter_mut().zip(keys) {
        *o = table[k as usize];
    }
    Ok(())
}

fn valid_keys<'a>(
    keys: &'a [u32],
    validity: Option<Mask<'_>>,
    scratch: &'a mut Vec<u32>,
) -> &'a [u32] {
    match validity {
        None => keys,
        Some(validity) => {
            scratch.clear();
            for (start, end) in valid_runs(Some(validity), keys.len()) {
                scratch.extend_from_slice(&keys[start..end]);
            }
            scratch
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::types::UInt32Type;
    use arrow_array::{ArrayRef, DictionaryArray, Int64Array, StringArray, UInt32Array};
    use par1_arrow::writer::InputAdapter;

    fn dictionary(keys: &[Option<u32>], values: &ArrayRef, input: &mut InputAdapter) -> IrColumn {
        let array = DictionaryArray::<UInt32Type>::try_new(
            UInt32Array::from(keys.to_vec()),
            Arc::clone(values),
        )
        .unwrap();
        input.column(&array).unwrap()
    }

    #[test]
    fn entries_are_interned_once_when_first_referred_to() {
        let values: ArrayRef = Arc::new(Int64Array::from(vec![10, 11, 12, 13]));
        let mut input = InputAdapter::default();
        let mut remap = Remap::default();
        let mut interned = vec![];
        let mut next = 0;
        let mut out = vec![];
        let mut run = |remap: &mut Remap, keys: &[Option<u32>], out: &mut Vec<u32>| {
            let a = dictionary(keys, &values, &mut input);
            let a = downcast_keyed(&a).unwrap();

            remap
                .map(a, 0, keys.len(), out, |entries, keys| {
                    for &e in entries {
                        interned.push(e);
                        keys.push(next);
                        next += 1;
                    }

                    Ok(())
                })
                .unwrap();
        };

        run(&mut remap, &[Some(2), None, Some(2), Some(0)], &mut out);
        run(&mut remap, &[Some(0), Some(3), Some(2)], &mut out);
        assert_eq!(out, [0, 0, 1, 1, 2, 0]);
        drop(run);
        assert_eq!(interned, [2, 0, 3]);
    }

    #[test]
    fn mapping_within_a_budget_is_all_or_nothing() {
        let values: ArrayRef = Arc::new(StringArray::from(vec!["aaa", "b", "cc", "dddd"]));
        let a = dictionary(
            &[Some(3), None, Some(1), Some(3), Some(2)],
            &values,
            &mut InputAdapter::default(),
        );
        let a = downcast_keyed(&a).unwrap();
        let len = |i: usize| [3, 1, 2, 4][i];
        let mut remap = Remap::default();
        let mut out = vec![7];
        let mut calls = 0;
        let mut intern = |entries: &[u32], keys: &mut Vec<u32>| {
            calls += 1;
            keys.extend(entries.iter().map(|&e| 100 + e));
            Ok(())
        };

        let over = remap.map_within(a, 0, 5, 10, len, &mut out, &mut intern);
        assert_eq!(over.unwrap(), None);
        assert_eq!(out, [7]);
        let within = remap.map_within(a, 0, 5, 11, len, &mut out, &mut intern);
        assert_eq!(within.unwrap(), Some(11));
        assert_eq!(out, [7, 103, 101, 103, 102]);
        let sliced = remap.map_within(a, 3, 2, 6, len, &mut out, &mut intern);
        assert_eq!(sliced.unwrap(), Some(6));
        assert_eq!(out[5..], [103, 102]);
        drop(intern);
        assert_eq!(calls, 1);
    }
}
