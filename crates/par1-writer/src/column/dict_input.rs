//! Remapping normalized dictionary input to the Parquet dictionary.

use super::input::{dictionary_values, invalid, validity, window};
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

fn visit_buffers<'a>(
    column: &'a IrColumn,
    mut visit: impl FnMut(&'a SharedBuffer) -> bool,
) -> bool {
    if let Some(nulls) = column.nulls()
        && !shared(nulls.bits()).is_some_and(&mut visit)
    {
        return false;
    }
    macro_rules! one {
        ($v:expr) => {
            shared($v).is_some_and(&mut visit)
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
                visit_buffers(values, |new| {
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
            if visit_buffers(values, |buffer| {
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

    pub(crate) fn map(
        &mut self,
        array: KeyedInput<'_>,
        start: usize,
        len: usize,
        out: &mut Vec<u32>,
        intern: impl FnOnce(&[u32], &mut Vec<u32>) -> Result<()>,
    ) -> Result<()> {
        self.load(array.values);
        let validity = array
            .nulls
            .map(|mask| mask.window(start, len))
            .transpose()?;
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

    #[cfg(test)]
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
        let values = array.values;
        self.load(values);
        if self.lens.len() != values.len() {
            self.lens.clear();
            self.lens.extend((0..values.len()).map(entry_len));
        }
        let validity = array
            .nulls
            .map(|mask| mask.window(start, len))
            .transpose()?;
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

fn intern_missing(
    table: &mut [u32],
    pending: &mut Vec<u32>,
    interned: &mut Vec<u32>,
    keys: &[u32],
    at: usize,
    out: &mut Vec<u32>,
    intern: impl FnOnce(&[u32], &mut Vec<u32>) -> Result<()>,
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
mod cache_tests {
    use super::*;

    #[test]
    fn pins_only_the_same_dictionary_window() {
        let data = SharedBuffer::from_vec(vec![10, 11, 12]);
        let wrap =
            |data| IrColumn::new(ColumnData::UInt8(Values::Shared(data)), 0, 2, None).unwrap();
        let first = wrap(data.slice(0..2));
        let shifted = wrap(data.slice(1..3));
        let mut cache = Cached::default();
        assert!(!cache.is_of(&first));
        assert!(cache.is_of(&first));
        assert!(!cache.is_of(&shifted));
        cache.clear();
        assert!(!cache.is_of(&shifted));
    }

    #[test]
    fn borrows_normalized_dictionary_keys_and_validity() {
        let schema = DataType::Dictionary(Box::new(DataType::UInt32), Box::new(DataType::UInt8));
        assert_eq!(keyed_values(&schema), (&DataType::UInt8, true));
        let values = IrColumn::new(
            ColumnData::UInt8(Values::Shared(SharedBuffer::from_vec(vec![10, 11]))),
            0,
            2,
            None,
        )
        .unwrap();
        let keys =
            IrColumn::new(ColumnData::UInt32(Values::Owned(vec![0, 1, 0])), 0, 3, None).unwrap();
        let array = IrColumn::new(
            ColumnData::Dictionary {
                keys: Box::new(keys),
                values: Box::new(values),
            },
            1,
            2,
            None,
        )
        .unwrap();
        let mut state: Option<Box<u32>> = None;
        assert!(keyed_state(&mut state, &array).is_some());
        let input = downcast_keyed(&array).unwrap();
        assert_eq!(input.keys, &[1, 0]);
        assert_eq!(input.values.len(), 2);
        assert!(input.nulls.is_none());
    }
}

#[cfg(test)]
mod remap_tests {
    use super::*;
    use par1_ir::IrNulls;

    #[test]
    fn budget_rejection_keeps_output_and_reuses_cached_keys() {
        let values = IrColumn::new(
            ColumnData::UInt8(Values::Shared(SharedBuffer::from_vec(vec![10, 11, 12]))),
            0,
            3,
            None,
        )
        .unwrap();
        let keys = IrColumn::new(
            ColumnData::UInt32(Values::Owned(vec![2, 0, 1, 2])),
            0,
            4,
            None,
        )
        .unwrap();
        let nulls = IrNulls::new(Values::Owned(vec![0b1101]), 0, 4, Some(1)).unwrap();
        let column = IrColumn::new(
            ColumnData::Dictionary {
                keys: Box::new(keys),
                values: Box::new(values),
            },
            0,
            4,
            Some(nulls),
        )
        .unwrap();
        let input = downcast_keyed(&column).unwrap();
        let mut remap = Remap::default();
        let mut out = vec![19];
        assert_eq!(
            remap
                .map_within(input, 0, 4, 5, |_| 2, &mut out, |_, _| unreachable!())
                .unwrap(),
            None
        );
        assert_eq!(out, [19]);
        let intern = |entries: &[u32], keys: &mut Vec<u32>| {
            assert_eq!(entries, [2, 1]);
            keys.extend([7, 8]);
            Ok(())
        };
        assert_eq!(
            remap
                .map_within(input, 0, 4, 6, |_| 2, &mut out, intern)
                .unwrap(),
            Some(6)
        );
        remap
            .map(input, 2, 2, &mut out, |_, _| unreachable!())
            .unwrap();
        assert_eq!(out, [19, 7, 8, 7, 8, 7]);
        remap.clear();
    }
}
