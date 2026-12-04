//! The families of byte arrays: offsets and values ([`Offsets`], for
//! `Utf8`, `Binary` and their `Large` forms) and views ([`Views`], for
//! `Utf8View` and `BinaryView`), and their forms that replace invalid
//! UTF-8 ([`lossy`]).

mod lossy;
mod offsets;
mod select;
#[cfg(test)]
mod tests;
mod utf8_run;
mod views;

pub(super) use lossy::{LossyOffsets, LossyViews};
pub(super) use offsets::Offsets;
pub(super) use select::{select_delta_bytes, select_plain_bytes};
pub(super) use views::Views;

use par1_compress::MAX_PAGE_LEN;
use par1_format::errors::{ParquetError, Result};
use par1_ir::column::{Offsets as IrOffsets, Values as Storage};
use par1_kernel::plain::decode_bytes::skip;

use super::value::{ByteValues, Indices, Slots, Values, rest};

/// Skips `n` byte array values.
pub(super) fn skip_values<D>(
    values: &mut Values<'_, Indices<'_, D>, ByteValues<'_>>,
    n: usize,
) -> Result<()> {
    match values {
        Values::Plain { data, pos } => *pos += skip(rest(data, *pos), n)?,
        Values::Encoded(Indices { indices, .. }) => indices.skip(n)?,
        Values::Other(d) => d.skip(n)?,
    }
    Ok(())
}

/// The most bytes of `DELTA_BYTE_ARRAY` and dictionary values a batch of
/// byte arrays holds, whatever its offsets (and views): a value of a few
/// bytes of the page can repeat a value before it of up to all the bytes of
/// the page, and an index of a few bits a dictionary value of up to all the
/// bytes of the dictionary page, so the values of a batch are bounded by a
/// size, not by the bytes of its pages. A batch holds at least one value,
/// which is no longer than its page.
///
/// For 32-bit offsets this is no bound beyond theirs; views of dictionary
/// values point into the dictionary page and copy nothing.
pub(super) const MAX_BUILT_BYTES: usize = MAX_PAGE_LEN;

/// Whether a call that took none of the `n` values it was asked for takes
/// the next one whatever its size: when the batch, of `slots` slots, has
/// none yet, so that a batch holds at least one value and every read makes
/// progress. A batch with slots ends instead.
pub(super) fn takes_one(taken: usize, n: usize, slots: usize) -> bool {
    taken == 0 && n > 0 && slots == 0
}

/// The slots of `slots` that a call of [`ValueDecoder::spaced`] took, for the
/// `taken` of their valid values its values call took: all of them, or
/// those before the first value not taken.
pub(super) fn rows_taken(slots: &Slots<'_>, taken: usize) -> usize {
    match taken == slots.valid {
        true => slots.len,
        false => slots.rows_for(taken),
    }
}

/// The bytes of values that the next `n` PLAIN byte arrays of a page take
/// at most, of the `rows` the page has left (at least its values) in
/// `rest` bytes: all the bytes after their lengths if they are all its
/// values, else their share of them.
pub(super) fn page_supply(rest: usize, n: usize, rows: usize) -> usize {
    let bytes = rest.saturating_sub(n.saturating_mul(4));
    if n >= rows {
        return bytes;
    }
    // At most `bytes`, as `n < rows`
    (bytes as u128 * n as u128 / rows as u128) as usize
}

/// The most bytes a read of dictionary-encoded byte arrays reserves for
/// their values, from the mean length of the dictionary's: beyond, the
/// buffer grows with the values decoded.
pub(super) const MAX_GUESS_BYTES: usize = 1 << 24;

/// The bytes past the values that the kernels may write to when they copy
/// a short value (16 or 64 bytes at a time), and keep room for.
pub(super) const COPY_SLACK: usize = 64;

/// The room past its length that a buffer handed out in an array may keep:
/// more, beyond its length again, and it is shrunk to its length.
const KEPT_ROOM: usize = 64 << 10;

/// `v`, shrunk to its length if its room passes its length and
/// [`KEPT_ROOM`] bytes, for an array: a batch reserves from guesses (the
/// mean length of a dictionary's values, a share of a page, the rows asked
/// for), which an array must not keep, while growth by doubling stays
/// within it and is not copied again.
pub(super) fn fit<T>(mut v: Vec<T>) -> Vec<T> {
    let room = (v.capacity() - v.len()).saturating_mul(size_of::<T>());
    if room > (v.len() * size_of::<T>()).saturating_add(KEPT_ROOM) {
        v.shrink_to_fit();
    }
    v
}

/// Whether a view of `views` is of a value of more than 12 bytes, which
/// points into a buffer.
pub(super) fn any_long(views: &[u128]) -> bool {
    views
        .iter()
        .fold(false, |long, &v| long | ((v as u32) > 12))
}

pub(super) trait ByteOffset: par1_ir::Offset {
    fn storage(offsets: Vec<Self>) -> IrOffsets;
}

impl ByteOffset for i32 {
    fn storage(offsets: Vec<Self>) -> IrOffsets {
        IrOffsets::I32(Storage::Owned(offsets))
    }
}

impl ByteOffset for i64 {
    fn storage(offsets: Vec<Self>) -> IrOffsets {
        IrOffsets::I64(Storage::Owned(offsets))
    }
}

/// Largest offset `O` can represent.
#[inline]
pub(super) fn max_offset<O: par1_ir::Offset>() -> usize {
    O::MAX_OFFSET
}

pub(super) fn invalid_utf8() -> ParquetError {
    ParquetError::General("invalid UTF-8 in string column".to_string())
}
