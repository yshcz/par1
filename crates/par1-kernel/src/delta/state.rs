//! Lifetime-free cursor state for `DELTA_BINARY_PACKED` streams.

use par1_format::errors::Result;

use super::decode::{DeltaBitPackDecoder, DeltaCursor, DeltaValue};

/// Lifetime-free cursor state for [`DeltaBitPackDecoder`], storing byte offsets
/// into an external page buffer rather than borrowing `&'a [u8]`.
#[derive(Debug, Clone)]
pub struct DeltaBitPackState<T: DeltaValue> {
    end: usize,
    miniblocks: usize,
    miniblock_len: usize,
    left: usize,
    first: bool,
    last: T::Lane,
    min: T::Lane,
    widths: usize,
    miniblock: usize,
    width: u8,
    at: usize,
    index: usize,
}

impl<T: DeltaValue> DeltaBitPackState<T> {
    /// Creates a state for the `DELTA_BINARY_PACKED` stream at the front of
    /// `data` (trailing stream of a values section).
    pub fn try_new(data: &[u8]) -> Result<Self> {
        Ok(Self::from_cursor(
            DeltaBitPackDecoder::<T>::try_new(data)?.into_cursor(),
        ))
    }

    /// Creates a state for a `DELTA_BINARY_PACKED` stream followed by other
    /// bytes in `data` (lengths of `DELTA_LENGTH_BYTE_ARRAY` or
    /// `DELTA_BYTE_ARRAY`).
    pub fn try_new_followed(data: &[u8]) -> Result<Self> {
        Ok(Self::from_cursor(
            DeltaBitPackDecoder::<T>::try_new_followed(data)?.into_cursor(),
        ))
    }

    #[inline(always)]
    fn from_cursor(c: DeltaCursor<T::Lane>) -> Self {
        Self {
            end: c.end,
            miniblocks: c.miniblocks,
            miniblock_len: c.miniblock_len,
            left: c.left,
            first: c.first,
            last: c.last,
            min: c.min,
            widths: c.widths,
            miniblock: c.miniblock,
            width: c.width,
            at: c.at,
            index: c.index,
        }
    }

    /// Number of values left in the stream.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.left
    }

    /// Whether no values remain in the stream.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.left == 0
    }

    /// Byte length of the stream within its backing slice.
    #[inline(always)]
    pub fn end(&self) -> usize {
        self.end
    }

    /// Binds this state to its backing `data`, returning a live
    /// [`DeltaBitPackDecoder`].
    #[inline(always)]
    pub fn bind<'a>(&self, data: &'a [u8]) -> DeltaBitPackDecoder<'a, T> {
        DeltaBitPackDecoder::from_cursor(
            data,
            DeltaCursor {
                end: self.end,
                miniblocks: self.miniblocks,
                miniblock_len: self.miniblock_len,
                left: self.left,
                first: self.first,
                last: self.last,
                min: self.min,
                widths: self.widths,
                miniblock: self.miniblock,
                width: self.width,
                at: self.at,
                index: self.index,
            },
        )
    }

    /// Commits `dec`'s updated cursor position back into `self`.
    #[inline(always)]
    pub fn commit(&mut self, dec: DeltaBitPackDecoder<'_, T>) {
        let c = dec.into_cursor();
        self.left = c.left;
        self.first = c.first;
        self.last = c.last;
        self.min = c.min;
        self.widths = c.widths;
        self.miniblock = c.miniblock;
        self.width = c.width;
        self.at = c.at;
        self.index = c.index;
    }

    /// Binds a live [`DeltaBitPackDecoder`] over `data`, runs `f`, and commits
    /// the updated cursor back into `self`.
    #[inline(always)]
    pub fn with_decoder<'a, R>(
        &mut self,
        data: &'a [u8],
        f: impl FnOnce(&mut DeltaBitPackDecoder<'a, T>) -> R,
    ) -> R {
        let mut dec = self.bind(data);
        let res = f(&mut dec);
        self.commit(dec);
        res
    }
}
