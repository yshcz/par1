//! Byte-array `ValueDecoder` families for variable-length binary and UTF-8
//! columns.
//!
//! Supports both Arrow layouts under [`Utf8Policy`] (`Binary`, `Strict`, and
//! `Replace`, which runs the strict SIMD path first and substitutes `U+FFFD`
//! only when strict validation rejects bytes):
//! - [`Offsets`] (`Utf8`, `Binary`, `LargeUtf8`, `LargeBinary`): contiguous
//!   offset and payload buffers.
//! - [`Views`] (`Utf8View`, `BinaryView`): 16-byte inline/out-of-line views
//!   that share page/dictionary buffers zero-copy when dense and pack into a
//!   compact arena when sparse.
//!
//! Submodules separate buffer construction (`offsets`, `views`), selective
//! scanning (`select`), raw page streaming (`plain_source`), UTF-8 staging
//! (`utf8_run`), and post-batch buffer compaction (`compact`). Batch sizes are
//! capped by `MAX_BUILT_BYTES` so dictionary or `DELTA_BYTE_ARRAY` expansion
//! cannot blow up memory from a tiny compressed page.

mod arena;
mod buffer_table;
mod offsets;
mod plain_chunk;
pub(crate) mod plain_source;
mod select;
mod sparse_dict;
#[cfg(test)]
mod tests;
pub(crate) mod utf8_run;
mod view_buf;
mod views;

#[cfg(test)]
pub(crate) use crate::value::extent::MAX_BATCH_PINNED_WASTE_BYTES;
pub(crate) use offsets::{ByteOffset, Offsets};
pub(crate) use plain_chunk::{FramedPlainChunk, PLAIN_CHUNK_CAP, PlainChunkFrames, Utf8PlainChunk};
#[cfg(test)]
use select::select_plain_bytes;
pub(crate) use view_buf::{DirectPackWriter, PageViewWriter, Utf8PageViewWriter, Utf8StagedSink};
#[cfg(test)]
pub(crate) use views::plain_view;
pub(crate) use views::{ViewRetentionBudget, Views};

use par1_compress::MAX_PAGE_LEN;
use par1_format::errors::Result;
use par1_kernel::plain::decode_bytes::{each, skip};

use super::{ByteValues, Indices, Slots, Utf8Mode, Values, rest};

/// UTF-8 validation and replacement policy shared by [`Offsets`], [`Views`],
/// sparse dictionary resolution, and raw `PLAIN` dictionary predicate scanning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Utf8Policy {
    /// Raw binary bytes with no UTF-8 validation.
    Binary,
    /// Strict UTF-8 validation; invalid byte sequences return an error.
    Strict,
    /// Valid bytes stay on the strict SIMD fast path; when validation rejects
    /// bytes, each maximal invalid subpart is replaced with `U+FFFD`.
    Replace,
}

impl Utf8Policy {
    /// Combines whether the target Arrow type is UTF-8 with the reader's
    /// [`Utf8Mode`].
    #[inline]
    pub(crate) const fn from_mode(utf8: bool, mode: Utf8Mode) -> Self {
        if !utf8 {
            Self::Binary
        } else {
            match mode {
                Utf8Mode::Strict => Self::Strict,
                Utf8Mode::Replace => Self::Replace,
            }
        }
    }

    /// Whether output slots carry UTF-8 guarantees (`Strict` or `Replace`).
    #[inline]
    pub(crate) const fn is_utf8(self) -> bool {
        !matches!(self, Self::Binary)
    }

    /// Whether invalid UTF-8 sequences are replaced with `U+FFFD`.
    #[inline]
    pub(crate) const fn is_replace(self) -> bool {
        matches!(self, Self::Replace)
    }
}

/// Runs `f` against a non-dictionary byte stream, rewinding the stream cursor
/// if `f` returns `Err` (used for [`Utf8Policy::Replace`] fallback after a
/// strict SIMD attempt fails).
#[inline]
pub(super) fn try_with_checkpoint<D, R>(
    values: &mut Values<'_, Indices<'_, D>, ByteValues<'_>>,
    f: impl FnOnce(&mut Values<'_, Indices<'_, D>, ByteValues<'_>>) -> Result<R>,
) -> Result<R> {
    match values {
        Values::Plain { data, pos } => {
            let saved = *pos;
            let mut v = Values::Plain { data, pos: saved };
            let res = f(&mut v);
            if res.is_ok()
                && let Values::Plain { pos: new_pos, .. } = v
            {
                *pos = new_pos;
            }
            res
        }
        Values::Other(ByteValues::Length(d)) => d.checkpoint(|scoped| {
            let mut v = Values::Other(ByteValues::Length(scoped));
            f(&mut v)
        }),
        Values::Other(ByteValues::Bytes(d)) => d.checkpoint(|scoped| {
            let mut v = Values::Other(ByteValues::Bytes(scoped));
            f(&mut v)
        }),
        Values::Encoded(_) => unreachable!("dictionary entries are repaired on load"),
    }
}

/// Calls `f` with up to `n` decoded byte slices from `values` (plus the byte
/// offset inside the page section for `PLAIN` and `DELTA_LENGTH_BYTE_ARRAY`)
/// until `f` returns `false`, returning the count accepted. Returns `None` for
/// dictionary-encoded values, whose dictionary entries are repaired on load.
#[cold]
fn each_value<D>(
    values: &mut Values<'_, Indices<'_, D>, ByteValues<'_>>,
    n: usize,
    mut f: impl FnMut(Option<usize>, &[u8]) -> Result<bool>,
) -> Option<Result<usize>> {
    Some(match values {
        Values::Plain { data, pos } => {
            let at = *pos;
            each(rest(data, at), n, |start, v| f(Some(at + start), v)).map(|t| {
                *pos += t.bytes;
                t.values
            })
        }
        Values::Other(ByteValues::Length(d)) => d.each(n, |at, v| f(Some(at), v)),
        Values::Other(ByteValues::Bytes(d)) => d.each(n, |v| f(None, v)),
        Values::Encoded(_) => return None,
    })
}

/// Skips `n` byte array values.
fn skip_values<D>(values: &mut Values<'_, Indices<'_, D>, ByteValues<'_>>, n: usize) -> Result<()> {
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
const MAX_BUILT_BYTES: usize = MAX_PAGE_LEN;

/// Whether a call that took none of the `n` values it was asked for takes
/// the next one whatever its size: when the batch, of `slots` slots, has
/// none yet, so that a batch holds at least one value and every read makes
/// progress. A batch with slots ends instead.
fn takes_one(taken: usize, n: usize, slots: usize) -> bool {
    taken == 0 && n > 0 && slots == 0
}

/// The slots of `slots` that a call of [`ValueDecoder::spaced`] took, for the
/// `taken` of their valid values its values call took: all of them, or
/// those before the first value not taken.
fn rows_taken(slots: &Slots<'_>, taken: usize) -> usize {
    match taken == slots.valid() {
        true => slots.len(),
        false => slots.rows_for(taken),
    }
}

/// The bytes of values that the next `n` PLAIN byte arrays of a page take
/// at most, of the `rows` the page has left (at least its values) in
/// `rest` bytes: all the bytes after their lengths if they are all its
/// values, else their share of them.
pub(crate) fn page_supply(rest: usize, n: usize, rows: usize) -> usize {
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
const MAX_GUESS_BYTES: usize = 1 << 24;

/// The bytes past the values that the kernels may write to when they copy
/// a short value (16 or 64 bytes at a time), and keep room for.
const COPY_SLACK: usize = 64;

/// The room past its length that a buffer handed out in an array may keep:
/// more, beyond its length again, and it is shrunk to its length.
const KEPT_ROOM: usize = 64 << 10;

/// `v`, shrunk to its length if its room passes its length and
/// [`KEPT_ROOM`] bytes, for an array: a batch reserves from guesses (the
/// mean length of a dictionary's values, a share of a page, the rows asked
/// for), which an array must not keep, while growth by doubling stays
/// within it and is not copied again.
fn fit<T>(mut v: Vec<T>) -> Vec<T> {
    let room = (v.capacity() - v.len()).saturating_mul(size_of::<T>());
    if room > (v.len() * size_of::<T>()).saturating_add(KEPT_ROOM) {
        v.shrink_to_fit();
    }
    v
}

/// Whether a view of `views` is of a value of more than 12 bytes, which
/// points into a buffer.
fn any_long(views: &[u128]) -> bool {
    views
        .iter()
        .fold(false, |long, &v| long | ((v as u32) > 12))
}

#[derive(Clone, Copy)]
enum Utf8Check {
    None,
    Immediate,
    Run,
}

impl Utf8Check {
    fn immediate(utf8: bool) -> Self {
        if utf8 { Self::Immediate } else { Self::None }
    }

    fn run(utf8: bool) -> Self {
        if utf8 { Self::Run } else { Self::None }
    }
}
