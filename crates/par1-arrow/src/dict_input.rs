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
use std::sync::Arc;

use arrow_array::types::{RunEndIndexType, UInt32Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, DictionaryArray, Int32Array, RunArray, UInt32Array,
    downcast_dictionary_array, downcast_run_array,
};
use arrow_buffer::{ArrowNativeType, BooleanBuffer, NullBuffer, ScalarBuffer};
use arrow_schema::DataType;
use par1_format::errors::{ParquetError, Result};

use par1_ir::mask::valid_runs;

use crate::mask;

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

/// Downcasts the normalized leaf `array` to its dictionary array.
#[cfg(test)]
fn downcast_keyed(array: &dyn Array) -> Result<&DictionaryArray<UInt32Type>> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::cast::AsArray;
    use arrow_array::{Int8Array, Int64Array, StringArray};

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
}
