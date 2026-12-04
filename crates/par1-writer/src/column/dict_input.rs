//! Remapping normalized dictionary input to the Parquet dictionary.

use super::input::{dictionary_values, invalid, validity, window};
use par1_format::errors::Result;
use par1_ir::buffer::SharedBuffer;
use par1_ir::column::{ColumnData, Offsets, Values};
use par1_ir::schema::DataType;
use par1_ir::{IrColumn, Mask};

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
