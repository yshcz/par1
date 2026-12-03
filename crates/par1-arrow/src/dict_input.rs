//! Arrow `DictionaryArray` and `RunArray` input.
//!
//! Leaves of dictionary arrays are normalized to `u32` keys whose validity
//! is the logical one: a row is null if its key is null or if the entry it
//! refers to is null (see [`normalize`]). Run-end encoded leaves become
//! dictionary arrays whose entries are the values of the runs, and `Null`
//! leaves arrays of null `Int32` values. Layers of
//! these compose: a dictionary of dictionaries is one dictionary whose keys
//! are the inner keys of the outer keys. Booleans, one bit each, are
//! gathered into a `BooleanArray` instead.
//!
//! A column that uses its Parquet dictionary interns each entry of the
//! Arrow dictionary the first time a row refers to it, never the entries no
//! row refers to, and maps the keys of the rows through a table of the
//! Parquet keys of the entries ([`Remap`]), which lasts as long as the
//! Parquet dictionary does and the input arrays share their Arrow
//! dictionary. Pages in another encoding take the entries of the rows'
//! keys instead.

use std::sync::Arc;

use arrow_array::types::{RunEndIndexType, UInt32Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, Int32Array, RunArray, UInt32Array,
    downcast_dictionary_array, downcast_run_array,
};
use arrow_buffer::{ArrowNativeType, BooleanBuffer, NullBuffer, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_schema::DataType;
use par1_format::errors::{ParquetError, Result};

use par1_ir::Mask;
use par1_ir::mask::valid_runs;

use crate::mask;

/// A table entry of an Arrow dictionary entry not interned yet.
const UNMAPPED: u32 = u32::MAX;

/// A table entry of an Arrow dictionary entry being interned.
const PENDING: u32 = u32::MAX - 1;

/// The type of the values of `data_type`, through dictionaries and run-end
/// encoding.
pub(crate) fn logical_type(mut data_type: &DataType) -> &DataType {
    loop {
        match data_type {
            DataType::Dictionary(_, values) => data_type = values,
            DataType::RunEndEncoded(_, values) => data_type = values.data_type(),
            d => return d,
        }
    }
}

/// Whether the values of `data_type`, through dictionaries and run-end
/// encoding, may be null although its field is not: a run-end encoded field
/// with a nullable values field maps to an optional Parquet column.
pub fn encoded_values_nullable(mut data_type: &DataType) -> bool {
    let mut nullable = false;
    loop {
        match data_type {
            DataType::Dictionary(_, values) => data_type = values,
            DataType::RunEndEncoded(_, values) => {
                nullable |= values.is_nullable();
                data_type = values.data_type();
            }
            _ => return nullable,
        }
    }
}

/// Returns an error unless `data_type` is a non-nested type, or a
/// dictionary or run-end encoded array of one, through any layers of them.
pub fn check_flat(data_type: &DataType) -> Result<()> {
    if logical_type(data_type).is_nested() {
        return Err(ParquetError::NYI(format!(
            "par1 cannot write {data_type} columns yet"
        )));
    }

    Ok(())
}

/// The type of the values of arrays of `data_type`, and whether [`normalize`]
/// makes them dictionary arrays of them.
pub fn keyed_values(data_type: &DataType) -> (&DataType, bool) {
    static INT32: DataType = DataType::Int32;
    let (mut values, mut layers) = (data_type, false);

    loop {
        match values {
            DataType::Dictionary(_, v) => values = v,
            DataType::RunEndEncoded(_, v) => values = v.data_type(),
            DataType::Null => return (&INT32, layers),
            DataType::Boolean => return (values, false),
            d => return (d, layers),
        }

        layers = true;
    }
}

/// Whether the values of a dictionary of `values` are normalized by
/// [`compose`].
fn composed(values: &DataType) -> bool {
    matches!(
        values,
        DataType::Dictionary(..) | DataType::RunEndEncoded(..) | DataType::Null | DataType::Boolean
    )
}

/// `leaf` as the value encoders take it: a dictionary or run-end encoded
/// array as a dictionary array with `u32` keys and its logical validity, a
/// `Null` array as null `Int32` values; other arrays unchanged.
///
/// Returns an error for keys of valid rows outside the dictionary, invalid
/// run ends, and validity of another length than its array.
pub fn normalize(leaf: &ArrayRef) -> Result<ArrayRef> {
    check_nulls(leaf.as_ref())?;

    match leaf.data_type() {
        DataType::Null => return Ok(Arc::new(Int32Array::new_null(leaf.len()))),
        DataType::RunEndEncoded(..) => {
            return downcast_run_array!(
                leaf => normalize(&runs_as_dictionary(leaf)?),
                _ => unreachable!("not a run array"),
            );
        }
        _ => {}
    }

    let original = leaf;

    downcast_dictionary_array!(
        leaf => {
            let array = leaf;
            let values = array.values();
            let keys = array.keys();
            let len = values.len();

            if composed(values.data_type()) {
                let wide = wide_keys(keys.values(), len);
                check_keys(&wide, keys.nulls(), len)?;
                return take_layer(&wide, keys.nulls(), values);
            }

            if keys.data_type() == &DataType::UInt32 && values.null_count() == 0 {
                check_keys(keys.values(), keys.nulls(), len)?;
                return Ok(ArrayRef::clone(original));
            }

            let nulls = array.logical_nulls();
            let wide = wide_keys(keys.values(), len);
            check_keys(&wide, nulls.as_ref(), len)?;
            let keys = UInt32Array::new(wide, nulls);
            // SAFETY: `check_keys` checked that the keys of the valid rows,
            // by the validity they are given, are below the length of
            // `values`, which is all that `DictionaryArray::try_new` checks.
            let dictionary = unsafe {
                DictionaryArray::<UInt32Type>::new_unchecked(keys, ArrayRef::clone(values))
            };

            Ok(Arc::new(dictionary))
        }
        _ => Ok(ArrayRef::clone(original))
    )
}

/// `keys` of a dictionary of `len` entries as `u32`, those that do not fit as
/// `u32::MAX`, except that 32-bit keys keep their bits: the same `u32` for
/// the keys that fit, without a copy, and a key of at least `2^31` for the
/// others, which is out of bounds as long as `len` is at most that.
fn wide_keys<K: ArrowNativeType>(keys: &ScalarBuffer<K>, len: usize) -> ScalarBuffer<u32> {
    if size_of::<K>() == size_of::<u32>() && len <= 1 << 31 {
        return ScalarBuffer::from(keys.inner().clone());
    }

    keys.iter()
        .map(|k| {
            k.to_usize()
                .map_or(u32::MAX, |k| k.min(u32::MAX as usize) as u32)
        })
        .collect()
}

/// [`DictionaryArray::try_new`], wrapping any Arrow error in
/// [`ParquetError::External`].
fn dictionary_array(keys: UInt32Array, values: ArrayRef) -> Result<DictionaryArray<UInt32Type>> {
    DictionaryArray::try_new(keys, values).map_err(|e| ParquetError::External(Box::new(e)))
}

/// The rows of `keys` with validity `nulls` into `inner`, a normalized
/// leaf, whose rows the keys of the valid rows are: a dictionary array
/// whose keys are the keys of `inner` at `keys`, or a `BooleanArray`.
fn compose(keys: &[u32], nulls: Option<&NullBuffer>, inner: &ArrayRef) -> Result<ArrayRef> {
    // The rows that are valid and refer to valid rows of `inner`
    let validity = |inner_nulls: Option<&NullBuffer>| {
        let inner_valid = inner_nulls.filter(|n| n.null_count() > 0).map(|inner| {
            let valid = |i: usize| nulls.is_none_or(|n| n.is_valid(i));
            let refers = |i: usize| inner.is_valid(keys[i] as usize);
            BooleanBuffer::collect_bool(keys.len(), |i| valid(i) && refers(i))
        });

        match inner_valid {
            Some(v) => Some(NullBuffer::new(v)),
            None => nulls.cloned(),
        }
    };

    if let Some(bools) = inner.as_any().downcast_ref::<BooleanArray>() {
        let values = bools.values();
        let at = |i: usize| (keys[i] as usize) < values.len() && values.value(keys[i] as usize);
        let values = BooleanBuffer::collect_bool(keys.len(), at);
        return Ok(Arc::new(BooleanArray::new(values, validity(bools.nulls()))));
    }

    if let Some(inner) = inner.as_any().downcast_ref::<DictionaryArray<UInt32Type>>() {
        let inner_keys = inner.keys();
        let at = |k: u32| inner_keys.values().get(k as usize).copied().unwrap_or(0);
        let composed: ScalarBuffer<u32> = keys.iter().map(|&k| at(k)).collect();
        let keys = UInt32Array::new(composed, validity(inner_keys.nulls()));
        let values = ArrayRef::clone(inner.values());
        return Ok(Arc::new(dictionary_array(keys, values)?));
    }

    let keys = UInt32Array::new(
        keys.to_vec().into(),
        validity(inner.logical_nulls().as_ref()),
    );

    let values = ArrayRef::clone(inner);

    Ok(Arc::new(dictionary_array(keys, values)?))
}

/// The rows at `keys`, valid where `nulls` is, of `inner`, the values of a
/// dictionary that [`compose`] normalizes, as [`normalize`]: what
/// `compose(keys, nulls, &normalize(inner))` returns, at a cost that grows
/// with the keys rather than with `inner`, which every slice of a column
/// shares. The keys of valid rows are below the length of `inner`.
fn take_layer(keys: &[u32], nulls: Option<&NullBuffer>, inner: &ArrayRef) -> Result<ArrayRef> {
    check_nulls(inner.as_ref())?;

    match inner.data_type() {
        DataType::Null => {
            let keys =
                UInt32Array::new(keys.to_vec().into(), Some(NullBuffer::new_null(keys.len())));
            let values = Arc::new(Int32Array::new_null(0));
            Ok(Arc::new(dictionary_array(keys, values)?))
        }
        DataType::Dictionary(..) => downcast_dictionary_array!(
            inner => {
                let inner_keys = inner.keys();
                let at = |k: u32| inner_keys.values().get(k as usize).copied();
                let wide: ScalarBuffer<u32> = keys
                    .iter()
                    .map(|&k| {
                        at(k)
                            .and_then(|k| k.to_usize())
                            .map_or(u32::MAX, |k| k.min(u32::MAX as usize) as u32)
                    })
                    .collect();

                let nulls = match inner_keys.nulls().filter(|n| n.null_count() > 0) {
                    None => nulls.cloned(),
                    Some(inner_nulls) => {
                        let valid = |i: usize| nulls.is_none_or(|n| n.is_valid(i));
                        let refers = |i: usize| inner_nulls.is_valid(keys[i] as usize);
                        let v = BooleanBuffer::collect_bool(keys.len(), |i| valid(i) && refers(i));
                        Some(NullBuffer::new(v))
                    }
                };

                let taken = UInt32Array::new(wide, nulls);
                check_keys(taken.values(), taken.nulls(), inner.values().len())?;
                let taken = dictionary_array(taken, ArrayRef::clone(inner.values()))?;
                normalize(&(Arc::new(taken) as ArrayRef))
            },
            _ => unreachable!("a dictionary array"),
        ),
        DataType::RunEndEncoded(..) if keys.len() < inner.len() / 8 => downcast_run_array!(
            inner => {
                let taken = runs_at(inner, keys, nulls)?;
                normalize(&taken)
            },
            _ => unreachable!("a run array"),
        ),
        _ => compose(keys, nulls, &normalize(inner)?),
    }
}

/// [`take_layer`] of `runs` by a binary search of the run ends of each
/// valid row, for fewer keys than `runs` has rows. Returns an error unless
/// the run ends around each of these rows are in order.
fn runs_at<R: RunEndIndexType>(
    runs: &RunArray<R>,
    keys: &[u32],
    nulls: Option<&NullBuffer>,
) -> Result<ArrayRef> {
    let ends = runs.run_ends();
    let (offset, raw) = (ends.offset(), ends.values());
    let mut ok = true;
    let mut physical = |row: usize| {
        let at = offset + row;
        let p = raw.partition_point(|e| e.to_usize().is_some_and(|e| e <= at));
        ok &= raw.get(p).and_then(|e| e.to_usize()).is_some();
        p.min(u32::MAX as usize) as u32
    };

    let taken: ScalarBuffer<u32> = match nulls.filter(|n| n.null_count() > 0) {
        None => keys.iter().map(|&k| physical(k as usize)).collect(),
        Some(n) => keys
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                if n.is_valid(i) {
                    physical(k as usize)
                } else {
                    0
                }
            })
            .collect(),
    };

    if !ok {
        return Err(ParquetError::General(
            "run ends not positive and increasing up to the length of the run array".to_string(),
        ));
    }

    let taken = UInt32Array::new(taken, nulls.cloned());

    Ok(Arc::new(dictionary_array(
        taken,
        ArrayRef::clone(runs.values()),
    )?))
}

/// `runs` as a dictionary array whose entries are the values of the runs.
///
/// Returns an error unless the run ends that cover the rows of `runs` are
/// positive, increasing and reach its end, and its values hold their runs.
/// Only those run ends are read, so that a slice costs its own runs.
pub fn runs_as_dictionary<R: RunEndIndexType>(runs: &RunArray<R>) -> Result<ArrayRef> {
    let invalid = || {
        ParquetError::General(
            "run ends not positive and increasing up to the length of the run array".to_string(),
        )
    };

    let ends = runs.run_ends();
    let (offset, len) = (ends.offset(), ends.len());
    let raw = ends.values();
    let target = offset.checked_add(len).ok_or_else(invalid)?;
    let mut keys: Vec<u32> = Vec::with_capacity(len);

    // The first run that ends after `offset`, if the run ends increase
    let first = raw.partition_point(|e| e.to_usize().is_some_and(|e| e <= offset));

    if first > 0 && raw[first - 1].to_usize() == Some(0) {
        return Err(invalid());
    }

    let (mut covered, mut p) = (offset, first);

    while covered < target {
        let end = raw
            .get(p)
            .and_then(|e| e.to_usize())
            .filter(|&e| e > covered)
            .ok_or_else(invalid)?
            .min(target);

        let key = u32::try_from(p).map_err(|_| invalid())?;
        keys.resize(end - offset, key);
        covered = end;
        p += 1;
    }

    let values = ArrayRef::clone(runs.values());
    let keys = UInt32Array::from(keys);

    Ok(Arc::new(dictionary_array(keys, values)?))
}

/// Returns an error unless the validity of `array`, if any, has its length.
pub fn check_nulls(array: &dyn Array) -> Result<()> {
    if array.nulls().is_some_and(|n| n.len() != array.len()) {
        return Err(ParquetError::General(format!(
            "validity of another length than its {} array",
            array.data_type()
        )));
    }

    Ok(())
}

/// Returns an error unless the keys of the valid rows are below `len`.
fn check_keys<K: ArrowNativeType>(
    keys: &[K],
    nulls: Option<&NullBuffer>,
    len: usize,
) -> Result<()> {
    let mut ok = true;
    for (s, e) in valid_runs(mask(nulls), keys.len()) {
        ok &= keys[s..e]
            .iter()
            .fold(true, |ok, k| ok & k.to_usize().is_some_and(|k| k < len));
    }

    if !ok {
        return Err(ParquetError::General(
            "dictionary key out of bounds of its dictionary".to_string(),
        ));
    }

    Ok(())
}

/// Whether the normalized leaf `array` is a dictionary array.
pub fn is_keyed(array: &dyn Array) -> bool {
    array.as_any().is::<DictionaryArray<UInt32Type>>()
}

/// The state `slot` keeps for dictionary input, made on first use, if
/// `array` is a dictionary array.
pub fn keyed_state<'a, T: Default>(
    slot: &'a mut Option<Box<T>>,
    array: &dyn Array,
) -> Option<&'a mut T> {
    is_keyed(array).then(|| &mut **slot.get_or_insert_with(Box::default))
}

/// Downcasts the normalized leaf `array` to its dictionary array.
pub fn downcast_keyed(array: &dyn Array) -> Result<&DictionaryArray<UInt32Type>> {
    array
        .as_any()
        .downcast_ref::<DictionaryArray<UInt32Type>>()
        .ok_or_else(|| {
            ParquetError::InvalidInput(format!(
                "Incompatible type: column expects dictionary values, got {}",
                array.data_type()
            ))
        })
}

/// Whether `a` and `b` are the same Arrow dictionary: the same buffers.
fn same_dictionary(a: &ArrayData, b: &dyn Array) -> bool {
    let b = b.to_data();
    a.len() == b.len() && a.offset() == b.offset() && a.ptr_eq(&b) && same_lengths(a, &b)
}

/// Whether the buffers of `a` and `b`, of their nulls and of their children
/// have the same lengths: [`ArrayData::ptr_eq`] compares only where they
/// start, and a shorter slice of a checked buffer is not checked.
fn same_lengths(a: &ArrayData, b: &ArrayData) -> bool {
    let nulls = |d: &ArrayData| d.nulls().map(|n| (n.offset(), n.len(), n.buffer().len()));

    a.buffers().len() == b.buffers().len()
        && a.buffers()
            .iter()
            .zip(b.buffers())
            .all(|(x, y)| x.len() == y.len())
        && nulls(a) == nulls(b)
        && a.child_data().len() == b.child_data().len()
        && a.child_data()
            .iter()
            .zip(b.child_data())
            .all(|(x, y)| x.len() == y.len() && x.offset() == y.offset() && same_lengths(x, y))
}

/// A cache of something computed from an Arrow dictionary, kept while the
/// input arrays share their dictionary.
#[derive(Debug, Default)]
pub struct Cached {
    /// Keeps the buffers alive, so that their addresses identify them.
    of: Option<ArrayData>,
}

impl Cached {
    /// Whether the cache is of `values`; if not, it is of `values` from now
    /// on and the caller computes it again.
    pub fn is_of(&mut self, values: &dyn Array) -> bool {
        if self.of.as_ref().is_some_and(|d| same_dictionary(d, values)) {
            return true;
        }
        self.of = Some(values.to_data());
        false
    }

    /// Drops the cached dictionary reference.
    pub fn clear(&mut self) {
        self.of = None;
    }
}

/// The Parquet dictionary keys of the entries of an Arrow dictionary.
#[derive(Debug, Default)]
pub struct Remap {
    dictionary: Cached,
    table: Vec<u32>,
    /// The lengths of the entries for [`Self::map_within`], once computed
    /// for the dictionary.
    lens: Vec<u32>,
    /// The keys of the valid rows of a step, if it has nulls.
    keys: Vec<u32>,
    /// Entries to intern, and their Parquet keys.
    pending: Vec<u32>,
    interned: Vec<u32>,
}

impl Remap {
    /// Forgets the Parquet keys, as the Parquet dictionary was cleared.
    pub fn clear(&mut self) {
        self.dictionary.clear();
        self.table.clear();
        self.lens.clear();
    }

    /// Makes the table that of the entries `values`.
    fn load(&mut self, values: &dyn Array) {
        if !self.dictionary.is_of(values) {
            self.table.clear();
            self.lens.clear();
        }

        self.table.resize(values.len(), UNMAPPED);
    }

    /// Appends to `out` the Parquet keys of the valid rows `start..start +
    /// len` of `array`, interning the entries not interned yet with
    /// `intern`, which appends the Parquet keys of the entries it is given
    /// to its `Vec`.
    pub fn map(
        &mut self,
        array: &DictionaryArray<UInt32Type>,
        start: usize,
        len: usize,
        out: &mut Vec<u32>,
        intern: impl FnOnce(&[u32], &mut Vec<u32>) -> Result<()>,
    ) -> Result<()> {
        self.load(array.values().as_ref());
        let validity = mask(array.nulls())
            .map(|m| m.window(start, len))
            .transpose()?;
        let keys = valid_keys(
            &array.keys().values()[start..start + len],
            validity,
            &mut self.keys,
        );
        let table = self.table.as_slice();
        let at = out.len();

        // Keys were checked against the dictionary when the leaf was made
        let mut missing = false;
        out.extend(keys.iter().map(|&k| {
            let p = table[k as usize];
            missing |= p == UNMAPPED;
            p
        }));

        if !missing {
            return Ok(());
        }

        let (pending, interned) = (&mut self.pending, &mut self.interned);
        intern_missing(&mut self.table, pending, interned, keys, at, out, intern)
    }

    /// [`Self::map`] if the lengths of the entries of these rows add up to
    /// at most `budget`, returning their total; else `None`, leaving `out`
    /// and the table as they were. `entry_len(i)` is the length of the entry
    /// `i`, taken once per Arrow dictionary.
    #[expect(clippy::too_many_arguments, reason = "map's, and the lengths")]
    pub fn map_within(
        &mut self,
        array: &DictionaryArray<UInt32Type>,
        start: usize,
        len: usize,
        budget: usize,
        entry_len: impl Fn(usize) -> u32,
        out: &mut Vec<u32>,
        intern: impl FnOnce(&[u32], &mut Vec<u32>) -> Result<()>,
    ) -> Result<Option<usize>> {
        let values = array.values();
        self.load(values.as_ref());

        if self.lens.len() != values.len() {
            self.lens.clear();
            self.lens.extend((0..values.len()).map(entry_len));
        }

        let validity = mask(array.nulls())
            .map(|m| m.window(start, len))
            .transpose()?;
        let keys = valid_keys(
            &array.keys().values()[start..start + len],
            validity,
            &mut self.keys,
        );
        let (table, lens) = (self.table.as_slice(), self.lens.as_slice());
        let at = out.len();

        // Keys were checked against the dictionary when the leaf was made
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
            let (pending, interned) = (&mut self.pending, &mut self.interned);
            intern_missing(&mut self.table, pending, interned, keys, at, out, intern)?;
        }

        Ok(Some(total))
    }
}

/// Interns the entries of `keys` that `table` does not map yet with
/// `intern` (see [`Remap::map`]), and writes the Parquet keys of `keys` to
/// `out[at..]`. On an error, `out` is truncated to `at` and the table left
/// as it was.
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

/// The valid keys: the input slice without nulls, else gathered in `scratch`.
pub(crate) fn valid_keys<'a>(
    keys: &'a [u32],
    validity: Option<Mask<'_>>,
    scratch: &'a mut Vec<u32>,
) -> &'a [u32] {
    match validity {
        None => keys,
        Some(validity) => {
            scratch.clear();
            for (s, e) in valid_runs(Some(validity), keys.len()) {
                scratch.extend_from_slice(&keys[s..e]);
            }
            scratch
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::{Int8Array, Int64Array, StringArray};

    fn dictionary(keys: &[Option<u32>], values: &ArrayRef) -> DictionaryArray<UInt32Type> {
        DictionaryArray::try_new(UInt32Array::from(keys.to_vec()), ArrayRef::clone(values)).unwrap()
    }

    #[test]
    fn normalized_keys_and_logical_nulls() {
        let values: ArrayRef = Arc::new(StringArray::from(vec![Some("a"), None, Some("c")]));
        let keys = Int8Array::from(vec![Some(2), None, Some(1), Some(0), Some(2)]);
        let array: ArrayRef = Arc::new(DictionaryArray::try_new(keys, values).unwrap());
        let n = normalize(&array).unwrap();
        let d = downcast_keyed(n.as_ref()).unwrap();
        assert_eq!(d.keys().values().as_ref()[2..], [1, 0, 2]);
        let valid: Vec<bool> = (0..5).map(|i| d.is_valid(i)).collect();
        assert_eq!(valid, [true, false, false, true, true]);
    }

    #[test]
    fn runs_and_nulls_are_normalized() {
        use arrow_array::types::Int16Type;
        let values: ArrayRef = Arc::new(Int64Array::from(vec![Some(5), None, Some(7)]));
        let ends = arrow_array::Int16Array::from(vec![2, 3, 6]);
        let runs: ArrayRef = Arc::new(RunArray::<Int16Type>::try_new(&ends, &values).unwrap());

        for (offset, len) in [(0, 6), (1, 4), (3, 3), (2, 0)] {
            let sliced = runs.slice(offset, len);
            let n = normalize(&sliced).unwrap();
            let d = downcast_keyed(n.as_ref()).unwrap();
            let all = [Some(5), Some(5), None, Some(7), Some(7), Some(7)];
            let got: Vec<Option<i64>> = (0..len)
                .map(|i| {
                    let k = d.keys().values()[i] as usize;
                    d.is_valid(i).then(|| {
                        d.values()
                            .as_primitive::<arrow_array::types::Int64Type>()
                            .value(k)
                    })
                })
                .collect();

            assert_eq!(got, &all[offset..offset + len], "{offset} {len}");
        }

        let nulls: ArrayRef = Arc::new(arrow_array::NullArray::new(3));
        assert_eq!(normalize(&nulls).unwrap().null_count(), 3);
    }

    #[test]
    fn entries_are_interned_once_when_first_referred_to() {
        let values: ArrayRef = Arc::new(Int64Array::from(vec![10, 11, 12, 13]));
        let mut remap = Remap::default();
        let mut interned = vec![];
        let mut next = 0;
        let mut out = vec![];
        let mut run = |remap: &mut Remap, keys: &[Option<u32>], out: &mut Vec<u32>| {
            let a = dictionary(keys, &values);

            remap
                .map(&a, 0, keys.len(), out, |entries, keys| {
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
    fn keys_of_every_width_are_checked_at_valid_rows_only() {
        use arrow_array::{Int16Array, Int32Array, UInt8Array, UInt64Array};
        let values: ArrayRef = Arc::new(Int64Array::from(vec![10, 11, 12]));
        let nulls = || Some(NullBuffer::from(vec![true, false, true]));
        let arrays = |bad: [i64; 3], nulls: Option<NullBuffer>| -> Vec<ArrayRef> {
            let v = &values;
            let d = |keys: ArrayRef| -> ArrayRef {
                let data_type = DataType::Dictionary(
                    Box::new(keys.data_type().clone()),
                    Box::new(v.data_type().clone()),
                );
                let data = keys.to_data().into_builder().data_type(data_type);
                let data = data.nulls(nulls.clone()).child_data(vec![v.to_data()]);
                // SAFETY: keys out of range of the dictionary, for the writer to reject
                arrow_array::make_array(unsafe { data.build_unchecked() })
            };

            vec![
                d(Arc::new(Int8Array::from(bad.map(|k| k as i8).to_vec()))),
                d(Arc::new(Int16Array::from(bad.map(|k| k as i16).to_vec()))),
                d(Arc::new(Int32Array::from(bad.map(|k| k as i32).to_vec()))),
                d(Arc::new(Int64Array::from(bad.to_vec()))),
                d(Arc::new(UInt8Array::from(bad.map(|k| k as u8).to_vec()))),
                d(Arc::new(UInt32Array::from(bad.map(|k| k as u32).to_vec()))),
                d(Arc::new(UInt64Array::from(bad.map(|k| k as u64).to_vec()))),
            ]
        };

        for bad in [-1, -100, 3, 100] {
            for array in arrays([2, bad, 0], None) {
                assert!(normalize(&array).is_err(), "{} {bad}", array.data_type());
            }

            for array in arrays([2, bad, 0], nulls()) {
                let n = normalize(&array).unwrap();
                let d = downcast_keyed(n.as_ref()).unwrap();
                let keys = d.keys();
                assert_eq!((keys.value(0), keys.value(2)), (2, 0));
                assert_eq!(d.logical_null_count(), 1, "{} {bad}", array.data_type());
            }
        }
    }

    #[test]
    fn mapping_within_a_budget_is_all_or_nothing() {
        let values: ArrayRef = Arc::new(StringArray::from(vec!["aaa", "b", "cc", "dddd"]));
        let a = dictionary(&[Some(3), None, Some(1), Some(3), Some(2)], &values);
        let len = |i: usize| [3, 1, 2, 4][i];
        let mut remap = Remap::default();
        let mut out = vec![7];
        let mut calls = 0;
        let mut intern = |entries: &[u32], keys: &mut Vec<u32>| {
            calls += 1;
            keys.extend(entries.iter().map(|&e| 100 + e));
            Ok(())
        };

        let over = remap.map_within(&a, 0, 5, 10, len, &mut out, &mut intern);
        assert_eq!(over.unwrap(), None);
        assert_eq!(out, [7]);
        let within = remap.map_within(&a, 0, 5, 11, len, &mut out, &mut intern);
        assert_eq!(within.unwrap(), Some(11));
        assert_eq!(out, [7, 103, 101, 103, 102]);
        let sliced = remap.map_within(&a, 3, 2, 6, len, &mut out, &mut intern);
        assert_eq!(sliced.unwrap(), Some(6));
        assert_eq!(out[5..], [103, 102]);
        drop(intern);
        assert_eq!(calls, 1);
    }
}
