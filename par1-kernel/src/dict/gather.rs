//! Dictionary gather: the values of a decoded dictionary page selected by
//! the `u32` indices of a data page, appended to the buffers of an Arrow
//! array.
//!
//! The indices are checked against the dictionary in one pass that the
//! compiler vectorizes (a maximum), then gathered without a bounds check per
//! value; a caller that already knows the indices are in range, such as from
//! the maximum an RLE decoder reports while unpacking them, calls
//! [`gather_unchecked`]. An index out of range is an error, and nothing is
//! appended then.
//!
//! Byte arrays gather from a dictionary of offsets and values, or of views,
//! to offsets and values (copying the bytes) or to views (copying 16 bytes a
//! value: [`views_from_offsets`] turns a dictionary of offsets into views
//! once, and [`gather_views`] gathers them).

use arrow_array::OffsetSizeTrait;
use par1_format::errors::{ParquetError, Result};

use crate::spread::{Validity, scatter};

/// The largest of `indices`, or `None` if there are none.
#[inline]
pub fn max_index(indices: &[u32]) -> Option<u32> {
    // A fold without a branch, which vectorizes, unlike `Iterator::max`
    (!indices.is_empty()).then(|| indices.iter().fold(0, |m, &i| m.max(i)))
}

/// Returns an error unless every index is below `len`.
#[inline]
pub fn check_indices(indices: &[u32], len: usize) -> Result<()> {
    match max_index(indices) {
        Some(max) if max as usize >= len => Err(ParquetError::General(format!(
            "dictionary index {max} out of a dictionary of {len} values"
        ))),
        _ => Ok(()),
    }
}

/// Appends `dict[i]` for each index `i` of `indices` to `out`.
pub fn gather<T: Copy>(dict: &[T], indices: &[u32], out: &mut Vec<T>) -> Result<()> {
    check_indices(indices, dict.len())?;
    // SAFETY: every index is below `dict.len()`
    unsafe { gather_unchecked(dict, indices, out) };
    Ok(())
}

/// [`gather`] without checking the indices.
///
/// # Safety
///
/// Every index of `indices` is below `dict.len()`.
#[inline]
pub unsafe fn gather_unchecked<T: Copy>(dict: &[T], indices: &[u32], out: &mut Vec<T>) {
    let n = indices.len();
    out.reserve(n);
    for (d, &i) in out.spare_capacity_mut()[..n].iter_mut().zip(indices) {
        // SAFETY: as the caller guarantees
        d.write(*unsafe { dict.get_unchecked(i as usize) });
    }
    // SAFETY: the loop initialized `n` values after the length
    unsafe { out.set_len(out.len() + n) };
}

/// Appends one value per slot of `validity` to `out`: `dict[i]` for the next
/// index `i` of `indices` at a valid slot, and `T::default()` at a null slot.
///
/// Returns an error unless `indices` has one index per valid slot, each
/// below `dict.len()`.
pub fn gather_spaced<T: Copy + Default>(
    dict: &[T],
    indices: &[u32],
    validity: &Validity<'_>,
    out: &mut Vec<T>,
) -> Result<()> {
    if indices.len() != validity.valid() {
        return Err(ParquetError::InvalidInput(format!(
            "{} dictionary indices for {} valid slots",
            indices.len(),
            validity.valid()
        )));
    }
    check_indices(indices, dict.len())?;
    let len = validity.len();
    out.reserve(len);
    let dst = out.spare_capacity_mut().as_mut_ptr().cast::<T>();
    // SAFETY: the reserve makes `dst` writable for `len` values; `scatter`
    // reads indices below `valid == indices.len()`, each below `dict.len()`
    unsafe {
        scatter(validity, dst, |k| {
            *dict.get_unchecked(*indices.get_unchecked(k) as usize)
        });
        out.set_len(out.len() + len);
    }
    Ok(())
}

/// Appends `n` copies of `value` to `out`, for an RLE run.
#[inline]
pub fn fill<T: Copy>(value: T, n: usize, out: &mut Vec<T>) {
    out.extend(std::iter::repeat_n(value, n));
}

/// Appends `n` copies of `dict[index]` to `out`, for an RLE run of `index`.
pub fn fill_index<T: Copy>(dict: &[T], index: u32, n: usize, out: &mut Vec<T>) -> Result<()> {
    let &v = dict.get(index as usize).ok_or_else(|| {
        ParquetError::General(format!(
            "dictionary index {index} out of a dictionary of {} values",
            dict.len()
        ))
    })?;
    fill(v, n, out);
    Ok(())
}

/// The length of a view.
#[inline(always)]
fn view_len(v: u128) -> u32 {
    v as u32
}

/// `v` with `shift` added to its buffer index if it is not inline, and
/// whether that overflowed.
#[inline(always)]
fn shift_view(v: u128, shift: u32) -> (u128, bool) {
    let long = view_len(v) > 12;
    let (index, overflow) = ((v >> 64) as u32).overflowing_add(shift);
    let shifted = (v & !(u128::from(u32::MAX) << 64)) | (u128::from(index) << 64);
    if long {
        (shifted, overflow)
    } else {
        (v, false)
    }
}

fn shift_overflow(shift: u32) -> ParquetError {
    ParquetError::InvalidInput(format!(
        "buffer index of a dictionary view plus {shift} overflows u32"
    ))
}

/// Appends the dictionary views `dict[i]` for each index `i` of `indices` to
/// `out`, adding `shift` to the buffer index of each view that is not
/// inline: the position of the first dictionary buffer among the buffers of
/// the output array.
pub fn gather_views(dict: &[u128], indices: &[u32], shift: u32, out: &mut Vec<u128>) -> Result<()> {
    if shift == 0 {
        return gather(dict, indices, out);
    }
    check_indices(indices, dict.len())?;
    let n = indices.len();
    out.reserve(n);
    let mut overflow = false;
    for (d, &i) in out.spare_capacity_mut()[..n].iter_mut().zip(indices) {
        // SAFETY: every index is below `dict.len()`
        let (v, o) = shift_view(*unsafe { dict.get_unchecked(i as usize) }, shift);
        overflow |= o;
        d.write(v);
    }
    if overflow {
        return Err(shift_overflow(shift));
    }
    // SAFETY: the loop initialized `n` views after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(())
}

/// Appends `n` copies of the dictionary view `dict[index]` to `out`, its
/// buffer index shifted as in [`gather_views`], for an RLE run of `index`.
pub fn fill_view(
    dict: &[u128],
    index: u32,
    shift: u32,
    n: usize,
    out: &mut Vec<u128>,
) -> Result<()> {
    let &v = dict.get(index as usize).ok_or_else(|| {
        ParquetError::General(format!(
            "dictionary index {index} out of a dictionary of {} values",
            dict.len()
        ))
    })?;
    let (v, overflow) = shift_view(v, shift);
    if overflow {
        return Err(shift_overflow(shift));
    }
    fill(v, n, out);
    Ok(())
}

fn invalid_dictionary() -> ParquetError {
    ParquetError::InvalidInput("dictionary offsets out of its values".to_string())
}

/// Appends the views of the values `values[offsets[i]..offsets[i + 1]]` of a
/// dictionary to `out`, those of more than 12 bytes pointing into `values`
/// as the data buffer `buffer`.
///
/// Returns an error if the offsets are not ascending within `values`, or a
/// value of more than 12 bytes starts past `u32::MAX`.
pub fn views_from_offsets<O: OffsetSizeTrait>(
    offsets: &[O],
    values: &[u8],
    buffer: u32,
    out: &mut Vec<u128>,
) -> Result<()> {
    let n = offsets.len().saturating_sub(1);
    out.reserve(n);
    let dst = &mut out.spare_capacity_mut()[..n];
    for (d, w) in dst.iter_mut().zip(offsets.windows(2)) {
        let (s, e) = (w[0].as_usize(), w[1].as_usize());
        let v = values.get(s..e).ok_or_else(invalid_dictionary)?;
        let len = v.len() as u128;
        let view = if v.len() <= 12 {
            let mut b = [0u8; 16];
            b[4..4 + v.len()].copy_from_slice(v);
            len | u128::from_le_bytes(b)
        } else {
            let at = u32::try_from(s).map_err(|_| {
                ParquetError::General(format!(
                    "dictionary value at {s} past the u32 offsets of views"
                ))
            })?;
            let head = u32::from_le_bytes(v[..4].try_into().unwrap());
            len | (u128::from(head) << 32) | (u128::from(buffer) << 64) | (u128::from(at) << 96)
        };
        d.write(view);
    }
    // SAFETY: the loop initialized `n` views after the length
    unsafe { out.set_len(out.len() + n) };
    Ok(())
}

/// Bytes past the values that the byte gathers may reserve and write, to
/// copy short values in one 16-byte move.
const SLACK: usize = 16;

/// Copies `len` bytes from `src` to `dst`, as one 16-byte move when `len`
/// is at most 16 and `src` has 16 bytes.
///
/// # Safety
///
/// `src` is readable for `len` bytes, or 16 if `src_room` is at least 16,
/// and `dst` writable for `max(len, 16)` bytes.
#[inline(always)]
unsafe fn copy_value(src: *const u8, src_room: usize, dst: *mut u8, len: usize) {
    // SAFETY: as the caller guarantees
    unsafe {
        if len <= 16 && src_room >= 16 {
            dst.cast::<[u8; 16]>()
                .write_unaligned(src.cast::<[u8; 16]>().read_unaligned());
        } else {
            std::ptr::copy_nonoverlapping(src, dst, len);
        }
    }
}

/// The offset after `data` more bytes than `base`, or an error if it does
/// not fit `O`.
fn end_offset<O: OffsetSizeTrait>(base: usize, data: usize) -> Result<usize> {
    base.checked_add(data)
        .filter(|&e| O::from_usize(e).is_some())
        .ok_or_else(|| {
            ParquetError::General(format!(
                "{data} bytes of gathered values after {base} overflow {}-bit offsets",
                8 * size_of::<O>()
            ))
        })
}

/// Reserves for `n` offsets and `data` bytes appended to `offsets` and
/// `values`, pushing a first offset if `offsets` is empty, and returns the
/// offset after the bytes.
fn prepare<O: OffsetSizeTrait>(
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
    n: usize,
    data: usize,
) -> Result<usize> {
    let base = values.len();
    if offsets.last().is_some_and(|o| o.as_usize() != base) {
        return Err(ParquetError::InvalidInput(format!(
            "offsets end at {:?}, not at the {base} bytes of values",
            offsets.last()
        )));
    }
    let end = end_offset::<O>(base, data)?;
    if offsets.is_empty() {
        offsets.push(O::usize_as(base));
    }
    offsets.reserve(n);
    values.reserve(data + SLACK);
    Ok(end)
}

/// Appends the dictionary values `dict_values[dict_offsets[i]..dict_offsets[i + 1]]`
/// for each index `i` of `indices` to an offsets buffer and a values buffer,
/// copying their bytes.
///
/// `offsets` ends with `values.len()`, or is empty, and then gets that offset
/// first. Returns an error if an index is out of the dictionary, the offsets
/// of a value it selects are not within `dict_values`, or an output offset
/// would not fit `O`.
pub fn gather_bytes<D: OffsetSizeTrait, O: OffsetSizeTrait>(
    dict_offsets: &[D],
    dict_values: &[u8],
    indices: &[u32],
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<()> {
    check_indices(indices, dict_offsets.len().saturating_sub(1))?;
    let room = dict_values.len();
    // SAFETY, for the reads of `dict_offsets`: every index is below its
    // length minus one
    let span = |i: u32| unsafe {
        let i = i as usize;
        (
            dict_offsets.get_unchecked(i).as_usize(),
            dict_offsets.get_unchecked(i + 1).as_usize(),
        )
    };
    let (mut ok, mut data) = (true, 0usize);
    for &i in indices {
        let (s, e) = span(i);
        ok &= (s <= e) & (e <= room);
        data = data.saturating_add(e.wrapping_sub(s));
    }
    if !ok {
        return Err(invalid_dictionary());
    }
    let end = prepare(offsets, values, indices.len(), data)?;
    let n = indices.len();
    let src = dict_values.as_ptr();
    let dst = values.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    let base = values.len();
    let mut o = 0;
    for (d, &i) in offsets.spare_capacity_mut()[..n].iter_mut().zip(indices) {
        let (s, e) = span(i);
        // SAFETY: the pass above checked `s <= e <= room`, and the values
        // take `data` bytes of the `data + SLACK` reserved
        unsafe { copy_value(src.add(s), room - s, dst.add(o), e - s) };
        o += e - s;
        d.write(O::usize_as(base + o));
    }
    debug_assert_eq!(base + o, end);
    // SAFETY: the loop initialized `n` offsets and `data` bytes
    unsafe {
        offsets.set_len(offsets.len() + n);
        values.set_len(end);
    }
    Ok(())
}

/// Appends the values of the dictionary views `dict[i]` for each index `i`
/// of `indices` to an offsets buffer and a values buffer, copying their
/// bytes: inline values from the view, others from `buffers`, the data
/// buffers the views point into.
///
/// `offsets` ends with `values.len()`, or is empty, and then gets that offset
/// first. Returns an error if an index is out of the dictionary, a view it
/// selects points outside `buffers`, or an output offset would not fit `O`.
pub fn gather_bytes_from_views<O: OffsetSizeTrait>(
    dict: &[u128],
    buffers: &[&[u8]],
    indices: &[u32],
    offsets: &mut Vec<O>,
    values: &mut Vec<u8>,
) -> Result<()> {
    check_indices(indices, dict.len())?;
    // SAFETY, for the reads of `dict`: every index is below its length
    let view = |i: u32| unsafe { *dict.get_unchecked(i as usize) };
    let (mut ok, mut data) = (true, 0usize);
    for &i in indices {
        let v = view(i);
        let len = view_len(v) as usize;
        if len > 12 {
            let (b, at) = ((v >> 64) as u32 as usize, (v >> 96) as u32 as usize);
            ok &= buffers
                .get(b)
                .is_some_and(|buf| at <= buf.len() && len <= buf.len() - at);
        }
        data = data.saturating_add(len);
    }
    if !ok {
        return Err(ParquetError::InvalidInput(
            "dictionary view out of its buffers".to_string(),
        ));
    }
    let end = prepare(offsets, values, indices.len(), data)?;
    let n = indices.len();
    let dst = values.spare_capacity_mut().as_mut_ptr().cast::<u8>();
    let base = values.len();
    let mut o = 0;
    for (d, &i) in offsets.spare_capacity_mut()[..n].iter_mut().zip(indices) {
        let v = view(i);
        let len = view_len(v) as usize;
        // SAFETY: the pass above checked that a long view lies within its
        // buffer, and the values take `data` bytes of the `data + SLACK`
        // reserved; an inline value is the bytes `4..16` of the view
        unsafe {
            if len <= 12 {
                let bytes = (v >> 32).to_le_bytes();
                dst.add(o).cast::<[u8; 16]>().write_unaligned(bytes);
            } else {
                let (b, at) = ((v >> 64) as u32 as usize, (v >> 96) as u32 as usize);
                let buf = buffers.get_unchecked(b);
                copy_value(buf.as_ptr().add(at), buf.len() - at, dst.add(o), len);
            }
        }
        o += len;
        d.write(O::usize_as(base + o));
    }
    debug_assert_eq!(base + o, end);
    // SAFETY: the loop initialized `n` offsets and `data` bytes
    unsafe {
        offsets.set_len(offsets.len() + n);
        values.set_len(end);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plain::decode_bytes::decode_views;
    use crate::spread::tests::random_validity;
    use rand::prelude::*;

    fn random_indices(rng: &mut StdRng, n: usize, dict: usize) -> Vec<u32> {
        (0..n)
            .map(|_| match rng.random_range(0..10) {
                0 => (dict as u32).saturating_sub(1),
                _ => rng.random_range(0..dict.max(1) as u32),
            })
            .collect()
    }

    #[test]
    fn fixed_matches_model() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..400 {
            let dict_len = rng.random_range(1..300);
            let dict: Vec<i64> = (0..dict_len).map(|_| rng.random()).collect();
            let n = rng.random_range(0..500);
            let indices = random_indices(&mut rng, n, dict_len);
            let want: Vec<i64> = indices.iter().map(|&i| dict[i as usize]).collect();

            let mut out = vec![1i64];
            gather(&dict, &indices, &mut out).unwrap();
            assert_eq!(&out[1..], want);

            let mut out = Vec::new();
            // SAFETY: the indices are below the dictionary length
            unsafe { gather_unchecked(&dict, &indices, &mut out) };
            assert_eq!(out, want);

            if n > 0 {
                let mut bad = indices.clone();
                let at = rng.random_range(0..n);
                bad[at] = rng.random_range(dict_len as u32..=u32::MAX);
                let mut out = vec![1i64];
                assert!(gather(&dict, &bad, &mut out).is_err());
                assert_eq!(out, [1]);
                assert!(gather(&dict[..0], &indices, &mut out).is_err());
            }
        }
        assert!(gather::<u8>(&[], &[], &mut Vec::new()).is_ok());
        assert_eq!(max_index(&[]), None);
        assert_eq!(max_index(&[3, u32::MAX, 0]), Some(u32::MAX));
    }

    #[test]
    fn spaced_matches_model() {
        let mut rng = StdRng::seed_from_u64(2);
        for _ in 0..400 {
            let n = rng.random_range(0..400);
            let (bits, shift, valid) = random_validity(&mut rng, n);
            let validity = Validity::new(&bits, shift, n).unwrap();
            let dict: Vec<u128> = (0..rng.random_range(1..50)).map(|_| rng.random()).collect();
            let indices = random_indices(&mut rng, validity.valid(), dict.len());
            let mut it = indices.iter();
            let want: Vec<u128> = valid
                .iter()
                .map(|&v| {
                    if v {
                        dict[*it.next().unwrap() as usize]
                    } else {
                        0
                    }
                })
                .collect();
            let mut out = vec![9];
            gather_spaced(&dict, &indices, &validity, &mut out).unwrap();
            assert_eq!(out[0], 9);
            assert_eq!(&out[1..], want);

            if !indices.is_empty() {
                assert!(gather_spaced(&dict, &indices[1..], &validity, &mut out).is_err());
                let mut bad = indices.clone();
                bad[0] = dict.len() as u32;
                assert!(gather_spaced(&dict, &bad, &validity, &mut out).is_err());
            }
        }
    }

    #[test]
    fn fills() {
        let mut out = vec![1u32];
        fill(7, 5, &mut out);
        assert_eq!(out, [1, 7, 7, 7, 7, 7]);
        fill_index(&[4u32, 5], 1, 3, &mut out).unwrap();
        assert_eq!(&out[6..], [5, 5, 5]);
        assert!(fill_index(&[4u32, 5], 2, 3, &mut out).is_err());
        assert!(fill_index::<u32>(&[], 0, 0, &mut out).is_err());
        assert_eq!(out.len(), 9);
    }

    fn random_dict(rng: &mut StdRng) -> Vec<Vec<u8>> {
        (0..rng.random_range(1..40))
            .map(|_| {
                let len = [0, 1, 4, 11, 12, 13, 16, 17, 30][rng.random_range(0..9)];
                (0..len).map(|_| rng.random()).collect()
            })
            .collect()
    }

    /// The values of a view array.
    fn view_values(views: &[u128], buffers: &[&[u8]]) -> Vec<Vec<u8>> {
        views
            .iter()
            .map(|&v| {
                let len = v as u32 as usize;
                if len <= 12 {
                    v.to_le_bytes()[4..4 + len].to_vec()
                } else {
                    let (b, at) = ((v >> 64) as u32 as usize, (v >> 96) as u32 as usize);
                    buffers[b][at..at + len].to_vec()
                }
            })
            .collect()
    }

    #[test]
    fn bytes_match_model() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..300 {
            let dict = random_dict(&mut rng);
            let lead = rng.random_range(0..3);
            let mut dict_values = vec![0xaa; lead];
            let mut dict_offsets = vec![lead as i64];
            for v in &dict {
                dict_values.extend_from_slice(v);
                dict_offsets.push(dict_values.len() as i64);
            }
            let n = rng.random_range(0..200);
            let indices = random_indices(&mut rng, n, dict.len());
            let want: Vec<Vec<u8>> = indices.iter().map(|&i| dict[i as usize].clone()).collect();

            // Offsets to offsets, appending to some values already there
            let mut offsets = vec![0i32, 2];
            let mut values = vec![5u8, 6];
            gather_bytes(
                &dict_offsets,
                &dict_values,
                &indices,
                &mut offsets,
                &mut values,
            )
            .unwrap();
            let got: Vec<Vec<u8>> = offsets[1..]
                .windows(2)
                .map(|w| values[w[0] as usize..w[1] as usize].to_vec())
                .collect();
            assert_eq!(got, want);

            // Offsets to views, then views to views and to offsets
            let mut dict_views = Vec::new();
            views_from_offsets(&dict_offsets, &dict_values, 0, &mut dict_views).unwrap();
            assert_eq!(view_values(&dict_views, &[&dict_values]), dict);
            let mut views = Vec::new();
            gather_views(&dict_views, &indices, 0, &mut views).unwrap();
            assert_eq!(view_values(&views, &[&dict_values]), want);
            let mut shifted = Vec::new();
            gather_views(&dict_views, &indices, 2, &mut shifted).unwrap();
            assert_eq!(view_values(&shifted, &[&[], &[], &dict_values]), want);

            let mut offsets: Vec<i64> = Vec::new();
            let mut values = Vec::new();
            gather_bytes_from_views(
                &dict_views,
                &[&dict_values],
                &indices,
                &mut offsets,
                &mut values,
            )
            .unwrap();
            assert_eq!(offsets.len(), n + 1);
            let got: Vec<Vec<u8>> = offsets
                .windows(2)
                .map(|w| values[w[0] as usize..w[1] as usize].to_vec())
                .collect();
            assert_eq!(got, want);

            if let Some(&i) = indices.first() {
                let mut fills = Vec::new();
                fill_view(&dict_views, i, 1, 3, &mut fills).unwrap();
                assert_eq!(
                    view_values(&fills, &[&[], &dict_values]),
                    vec![dict[i as usize].clone(); 3]
                );
            }

            // Out of range indices
            let bad = [dict.len() as u32];
            let mut offsets: Vec<i32> = Vec::new();
            let mut values = Vec::new();
            assert!(
                gather_bytes(&dict_offsets, &dict_values, &bad, &mut offsets, &mut values).is_err()
            );
            assert!(gather_views(&dict_views, &bad, 1, &mut Vec::new()).is_err());
            assert!(
                gather_bytes_from_views(
                    &dict_views,
                    &[&dict_values],
                    &bad,
                    &mut offsets,
                    &mut values
                )
                .is_err()
            );
            assert!(fill_view(&dict_views, bad[0], 0, 1, &mut Vec::new()).is_err());
            assert!(offsets.is_empty() && values.is_empty());
        }
    }

    #[test]
    fn hostile_dictionaries() {
        let values = b"abcdefghijklmnopqrstuvwxyz";
        // Descending, past the end, and negative offsets
        for offsets in [
            vec![0i32, 5, 3],
            vec![0, 30],
            vec![-1, 2],
            vec![0, i32::MAX],
        ] {
            let indices: Vec<u32> = (0..offsets.len() as u32 - 1).collect();
            let mut o: Vec<i32> = Vec::new();
            let mut v = Vec::new();
            assert!(gather_bytes(&offsets, values, &indices, &mut o, &mut v).is_err());
            assert!(views_from_offsets(&offsets, values, 0, &mut Vec::new()).is_err());
            assert!(o.is_empty() && v.is_empty());
        }
        assert!(
            gather_bytes::<i32, i32>(&[], values, &[0], &mut Vec::new(), &mut Vec::new()).is_err()
        );
        assert!(
            gather_bytes::<i32, i32>(&[0], values, &[0], &mut Vec::new(), &mut Vec::new()).is_err()
        );
        gather_bytes::<i32, i32>(&[0], values, &[], &mut Vec::new(), &mut Vec::new()).unwrap();

        // Views out of their buffers, and buffer indices that overflow
        let long = |len: u128, b: u128, at: u128| len | (b << 64) | (at << 96);
        for view in [
            long(13, 1, 0),
            long(13, 0, 20),
            long(30, 0, 0),
            long(13, 0, u32::MAX as u128),
        ] {
            let mut o: Vec<i32> = Vec::new();
            assert!(
                gather_bytes_from_views(&[view], &[values], &[0], &mut o, &mut Vec::new()).is_err()
            );
        }
        let top = long(13, u32::MAX as u128, 0);
        assert!(gather_views(&[top], &[0], 1, &mut Vec::new()).is_err());
        assert!(fill_view(&[top], 0, 1, 2, &mut Vec::new()).is_err());
        let mut out = Vec::new();
        gather_views(&[5u128], &[0], u32::MAX, &mut out).unwrap();
        assert_eq!(out, [5]);
    }

    #[test]
    fn page_dictionary_to_views() {
        let dict = [b"short".to_vec(), b"a much longer value".to_vec(), vec![]];
        let mut page = Vec::new();
        for v in &dict {
            page.extend((v.len() as u32).to_le_bytes());
            page.extend_from_slice(v);
        }
        let mut dict_views = Vec::new();
        decode_views(&page, 3, true, 0, 0, &mut dict_views).unwrap();
        let mut views = Vec::new();
        gather_views(&dict_views, &[1, 0, 2, 1], 4, &mut views).unwrap();
        let empty: &[u8] = &[];
        let got = view_values(&views, &[empty, empty, empty, empty, &page]);
        assert_eq!(
            got,
            [
                dict[1].clone(),
                dict[0].clone(),
                dict[2].clone(),
                dict[1].clone()
            ]
        );
    }
}
