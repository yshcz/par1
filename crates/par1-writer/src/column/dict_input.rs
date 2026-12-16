//! Remapping normalized dictionary input to the Parquet dictionary.

use super::mask_window;
use crate::leaf::{FlatLeafValues, FlatValuesView, KeyedLeafView, LeafColumnData};
use par1_format::errors::{ParquetError, Result};
use par1_ir::Mask;
use par1_ir::buffer::DictId;
use par1_ir::buffer::RawBuf;
use par1_ir::mask::valid_runs;
use par1_ir::schema::IrType;

const UNMAPPED: u32 = u32::MAX;
const PENDING: u32 = u32::MAX - 1;

pub(crate) fn keyed_values(mut data_type: &IrType) -> (&IrType, bool) {
    static INT32: IrType = IrType::Int32;
    let mut keyed = false;
    loop {
        match data_type {
            IrType::Dictionary(_, values) => data_type = values,
            IrType::RunEndEncoded(_, values) => data_type = values.data_type(),
            IrType::Null => return (&INT32, keyed),
            IrType::Boolean => return (data_type, false),
            _ => return (data_type, keyed),
        }
        keyed = true;
    }
}

#[inline]
pub(crate) fn keyed_state<'a, T: Default>(
    slot: &'a mut Option<Box<T>>,
    array: &LeafColumnData,
) -> Option<&'a mut T> {
    array
        .is_keyed()
        .then(|| &mut **slot.get_or_insert_with(Box::default))
}

pub(crate) type KeyedInput<'a> = KeyedLeafView<'a>;

#[inline(never)]
fn visit_buffers(values: FlatValuesView<'_>, visit: &mut dyn FnMut(&RawBuf) -> bool) -> bool {
    if let Some(validity) = values.validity_obj()
        && !visit(validity.bits())
    {
        return false;
    }
    match values.values() {
        FlatLeafValues::Bool(raw) | FlatLeafValues::Fixed { data: raw, .. } => visit(raw),
        FlatLeafValues::Bytes32 { offsets, values } => visit(offsets.as_raw()) && visit(values),
        FlatLeafValues::Bytes64 { offsets, values } => visit(offsets.as_raw()) && visit(values),
        FlatLeafValues::ByteView { views, buffers } => {
            visit(views.as_raw()) && buffers.iter().all(visit)
        }
    }
}

/// A dictionary's logical window and the allocations it reads, pinned for
/// the lifetime of the memoized conversion or remapping table.
#[derive(Debug, Default)]
pub(crate) struct Cached {
    dict_id: Option<(DictId, usize, usize)>,
    window: Option<Window>,
    buffers: Vec<RawBuf>,
}

#[derive(Debug, PartialEq, Eq)]
struct Window {
    kind: std::mem::Discriminant<FlatLeafValues>,
    offset: usize,
    rows: usize,
    nulls_offset: Option<usize>,
    width: u32,
}

impl Window {
    fn of(values: FlatValuesView<'_>) -> Self {
        let width = match values.values() {
            FlatLeafValues::Fixed { width, .. } => *width,
            FlatLeafValues::Bytes32 { .. } => 4,
            FlatLeafValues::Bytes64 { .. } => 8,
            FlatLeafValues::Bool(_) | FlatLeafValues::ByteView { .. } => 0,
        };
        Self {
            kind: std::mem::discriminant(values.values()),
            offset: values.offset(),
            rows: values.len(),
            nulls_offset: values.validity().map(|mask| mask.offset()),
            width,
        }
    }
}

impl Cached {
    pub(crate) fn is_of(&mut self, values: FlatValuesView<'_>) -> bool {
        if let Some(id) = values.dict_id() {
            let key = (id, values.offset(), values.len());
            if self.dict_id == Some(key) {
                return true;
            }
            self.clear();
            self.dict_id = Some(key);
            return false;
        }
        let window = Window::of(values);
        let same = self.dict_id.is_none() && self.window.as_ref() == Some(&window) && {
            let mut old = self.buffers.iter();
            visit_buffers(values, &mut |new| {
                old.next().is_some_and(|old| {
                    (old.is_empty() && new.is_empty())
                        || (old.alloc_id() == new.alloc_id()
                                && old
                                    .allocation_range()
                                    .is_some_and(|range| Some(range) == new.allocation_range())
                                // Claimed coordinates do not authorize skipping layout
                                // validation when the adapter supplies different bytes.
                                && std::ptr::eq(old.as_bytes(), new.as_bytes()))
                })
            }) && old.next().is_none()
        };
        if !same {
            self.clear();
            visit_buffers(values, &mut |buffer| {
                self.buffers.push(buffer.clone());
                true
            });
            self.window = Some(window);
        }
        same
    }

    pub(crate) fn clear(&mut self) {
        self.dict_id = None;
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

    fn load(&mut self, values: FlatValuesView<'_>) {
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
        return result.and(Err(ParquetError::general(
            "dictionary entries interned partly",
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
    use crate::leaf::LeafPayload;
    use par1_ir::bitmap::BitBufferBuilder;
    use par1_ir::buffer::IrBuf;

    fn dictionary(
        keys: &[Option<u32>],
        values: FlatLeafValues,
        values_len: usize,
    ) -> LeafColumnData {
        let raw_keys: Vec<u32> = keys.iter().map(|k| k.unwrap_or(0)).collect();
        let mut bits = BitBufferBuilder::new(keys.len());
        for k in keys {
            bits.append(k.is_some());
        }
        let validity = bits.finish_validity();
        LeafColumnData::new(
            LeafPayload::Dict {
                keys: IrBuf::from_vec(raw_keys),
                values,
                values_offset: 0,
                values_len,
                values_validity: None,
                dict_id: None,
            },
            0,
            keys.len(),
            validity,
        )
    }

    #[test]
    fn entries_are_interned_once_when_first_referred_to() {
        let values = FlatLeafValues::Fixed {
            width: 8,
            data: IrBuf::from_vec(vec![10i64, 11, 12, 13]).into_raw(),
        };
        let mut remap = Remap::default();
        let mut interned = vec![];
        let mut next = 0;
        let mut out = vec![];
        let mut run = |remap: &mut Remap, keys: &[Option<u32>], out: &mut Vec<u32>| {
            let a = dictionary(keys, values.clone(), 4);
            let a = a.as_keyed().unwrap();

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
        let values = FlatLeafValues::Bytes32 {
            offsets: IrBuf::from_vec(vec![0i32, 3, 4, 6, 10]),
            values: RawBuf::from_vec(b"aaabccdddd".to_vec()),
        };
        let a = dictionary(&[Some(3), None, Some(1), Some(3), Some(2)], values, 4);
        let a = a.as_keyed().unwrap();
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
