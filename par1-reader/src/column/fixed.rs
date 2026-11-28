//! The families of fixed-width values: primitive arrays ([`Fixed`], with
//! the PLAIN decoding of each physical type in a [`Plain`]), booleans
//! ([`Bool`]) and fixed-size binaries ([`FixedBinary`]).

use std::marker::PhantomData;
use std::sync::Arc;

use arrow_array::types::ArrowPrimitiveType;
use arrow_array::{ArrayRef, BooleanArray, FixedSizeBinaryArray, PrimitiveArray};
use arrow_buffer::bit_chunk_iterator::BitChunks;
use arrow_buffer::{ArrowNativeType, BooleanBufferBuilder, Buffer, NullBuffer, ScalarBuffer};
use arrow_schema::DataType;
use par1_format::errors::{ParquetError, Result};
use par1_kernel::dict::gather::{decode_dict, decode_dict_spaced};
use par1_kernel::plain::PlainValue;
use par1_kernel::plain::decode::{self as plain, DecimalNative, Int96Unit};
use par1_kernel::plain::decode_bytes;
use par1_kernel::spread::{Validity, spread_in_place};

use super::chunk::{Family, PageCtx, Slots, Values, no_dictionary, wrong_encoding};

fn eof(n: usize, width: usize, len: usize) -> ParquetError {
    ParquetError::EOF(format!(
        "{n} values of {width} bytes in {len} bytes of a page"
    ))
}

/// The bytes of `n` PLAIN values of `width` bytes, if `input` has them.
fn fixed_len(input: &[u8], n: usize, width: usize) -> Result<usize> {
    n.checked_mul(width)
        .filter(|&b| b <= input.len())
        .ok_or_else(|| eof(n, width, input.len()))
}

fn arrow_error(e: arrow_schema::ArrowError) -> ParquetError {
    ParquetError::General(e.to_string())
}

/// Reserves room for `n` more values, or an error.
fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<()> {
    v.try_reserve(n)
        .map_err(|e| ParquetError::General(format!("cannot allocate {n} values: {e}")))
}

/// The PLAIN decoding of one physical type to the values of an Arrow array.
pub(super) trait Plain: Send + Sync + 'static {
    /// The value in the array.
    type T: ArrowNativeType;

    /// Appends the `n` values at the front of `input` to `out`, and returns
    /// the bytes they took.
    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<Self::T>) -> Result<usize>;

    /// Appends one value per slot of `validity` to `out`: the next value of
    /// `input` at a valid slot, the default at a null slot. Returns the bytes
    /// taken.
    fn decode_spaced(
        &self,
        input: &[u8],
        validity: &Validity<'_>,
        out: &mut Vec<Self::T>,
    ) -> Result<usize> {
        let start = out.len();
        let bytes = self.decode(input, validity.valid(), out)?;
        spread_in_place(out, start, validity)?;
        Ok(bytes)
    }

    /// The bytes of the `n` values at the front of `input`.
    fn skip(&self, input: &[u8], n: usize) -> Result<usize>;
}

/// A physical type whose values are those of the array, as they are.
pub(super) struct Native<P>(PhantomData<fn() -> P>);

impl<P> Native<P> {
    pub(super) fn new() -> Self {
        Self(PhantomData)
    }
}

impl<P: PlainValue + ArrowNativeType> Plain for Native<P> {
    type T = P;

    #[inline]
    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<P>) -> Result<usize> {
        plain::decode(input, n, out)
    }

    #[inline]
    fn decode_spaced(
        &self,
        input: &[u8],
        validity: &Validity<'_>,
        out: &mut Vec<P>,
    ) -> Result<usize> {
        plain::decode_spaced(input, validity, out)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, P::WIDTH)
    }
}

/// A physical type whose values convert to those of the array with `f`.
pub(super) struct Cast<P, F> {
    f: F,
    _p: PhantomData<fn(P)>,
}

impl<P, F> Cast<P, F> {
    pub(super) fn new(f: F) -> Self {
        Self { f, _p: PhantomData }
    }
}

impl<P, T, F> Plain for Cast<P, F>
where
    P: PlainValue,
    T: ArrowNativeType,
    F: Fn(P) -> T + Copy + Send + Sync + 'static,
{
    type T = T;

    #[inline]
    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
        plain::decode_map(input, n, out, self.f)
    }

    #[inline]
    fn decode_spaced(
        &self,
        input: &[u8],
        validity: &Validity<'_>,
        out: &mut Vec<T>,
    ) -> Result<usize> {
        plain::decode_map_spaced(input, validity, out, self.f)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, P::WIDTH)
    }
}

/// INT96 timestamps, in a unit; a value the unit cannot hold in an `i64` is
/// an error.
pub(super) struct Int96(pub(super) Int96Unit);

impl Plain for Int96 {
    type T = i64;

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<i64>) -> Result<usize> {
        plain::decode_int96_checked(input, n, self.0, out)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, 12)
    }
}

/// `FIXED_LEN_BYTE_ARRAY` decimals of `width` bytes.
pub(super) struct FlbaDecimal<T> {
    width: usize,
    _t: PhantomData<fn() -> T>,
}

impl<T> FlbaDecimal<T> {
    pub(super) fn new(width: usize) -> Self {
        Self {
            width,
            _t: PhantomData,
        }
    }
}

impl<T: DecimalNative + ArrowNativeType> Plain for FlbaDecimal<T> {
    type T = T;

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
        plain::decode_decimal(input, n, self.width, out)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, self.width)
    }
}

/// `FIXED_LEN_BYTE_ARRAY` values of `W` bytes, converted with `f`.
pub(super) struct FixedMap<const W: usize, F>(pub(super) F);

impl<const W: usize, T, F> Plain for FixedMap<W, F>
where
    T: ArrowNativeType,
    F: Fn([u8; W]) -> T + Copy + Send + Sync + 'static,
{
    type T = T;

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
        plain::decode_fixed_map::<W, T>(input, n, out, self.0)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        fixed_len(input, n, W)
    }
}

/// `BYTE_ARRAY` decimals.
pub(super) struct ByteDecimal<T>(PhantomData<fn() -> T>);

impl<T> ByteDecimal<T> {
    pub(super) fn new() -> Self {
        Self(PhantomData)
    }
}

impl<T: DecimalNative + ArrowNativeType> Plain for ByteDecimal<T> {
    type T = T;

    fn decode(&self, input: &[u8], n: usize, out: &mut Vec<T>) -> Result<usize> {
        decode_bytes::decode_decimals(input, n, out)
    }

    fn skip(&self, input: &[u8], n: usize) -> Result<usize> {
        decode_bytes::skip(input, n)
    }
}

/// A primitive array of `A`, whose values `K` decodes: its `T` has the
/// layout of `A::Native` (it is the same type, but for `Float16`, decoded
/// as its `u16` bits).
pub(super) struct Fixed<K: Plain, A> {
    kind: K,
    values: Vec<K::T>,
    data_type: DataType,
    _a: PhantomData<fn() -> A>,
}

impl<K: Plain, A: ArrowPrimitiveType> Fixed<K, A> {
    /// The family of `data_type`, which must be one of `A`.
    pub(super) fn try_new(kind: K, data_type: &DataType) -> Result<Self> {
        const {
            assert!(size_of::<K::T>() == size_of::<A::Native>());
            assert!(align_of::<K::T>() == align_of::<A::Native>());
        };
        if !PrimitiveArray::<A>::is_compatible(data_type) {
            return Err(ParquetError::General(format!(
                "{data_type} is not an array of {}",
                A::DATA_TYPE
            )));
        }
        Ok(Self {
            kind,
            values: Vec::new(),
            data_type: data_type.clone(),
            _a: PhantomData,
        })
    }
}

impl<K: Plain, A: ArrowPrimitiveType> Family for Fixed<K, A> {
    type Dict = Vec<K::T>;

    fn dictionary(&self, page: &Buffer, n: usize) -> Result<Vec<K::T>> {
        let mut dict = Vec::new();
        self.kind.decode(page.as_slice(), n, &mut dict)?;
        Ok(dict)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        reserve(&mut self.values, rows)
    }

    #[inline]
    fn dense(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&Vec<K::T>>,
        _page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        match values {
            Values::Plain { data, pos } => {
                *pos += self
                    .kind
                    .decode(Values::rest(data, *pos), n, &mut self.values)?;
            }
            Values::Dictionary(indices) => {
                decode_dict(
                    indices,
                    dict.ok_or_else(no_dictionary)?,
                    n,
                    &mut self.values,
                )?;
            }
            Values::Rle(_) => return Err(wrong_encoding("RLE")),
        }
        Ok(n)
    }

    #[inline]
    fn spaced(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&Vec<K::T>>,
        _page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let validity = slots.validity(slots.len)?;
        match values {
            Values::Plain { data, pos } => {
                *pos += self.kind.decode_spaced(
                    Values::rest(data, *pos),
                    &validity,
                    &mut self.values,
                )?;
            }
            Values::Dictionary(indices) => {
                let dict = dict.ok_or_else(no_dictionary)?;
                decode_dict_spaced(indices, dict, &validity, &mut self.values)?;
            }
            Values::Rle(_) => return Err(wrong_encoding("RLE")),
        }
        Ok(slots.len)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        reserve(&mut self.values, n)?;
        self.values.resize(self.values.len() + n, K::T::default());
        Ok(())
    }

    fn skip(&mut self, values: &mut Values<'_>, n: usize) -> Result<()> {
        match values {
            Values::Plain { data, pos } => *pos += self.kind.skip(Values::rest(data, *pos), n)?,
            Values::Dictionary(indices) => indices.skip(n)?,
            Values::Rle(_) => return Err(wrong_encoding("RLE")),
        }
        Ok(())
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let values = std::mem::take(&mut self.values);
        debug_assert_eq!(values.len(), len);
        // `try_new` checked that `K::T` has the layout of `A::Native`, whose
        // every bit pattern is a value
        let values = ScalarBuffer::<A::Native>::new(Buffer::from_vec(values), 0, len);
        let array = PrimitiveArray::<A>::try_new(values, nulls).map_err(arrow_error)?;
        // `try_new` checked that the type is one of `A`
        Ok(Arc::new(array.with_data_type(self.data_type.clone())))
    }
}

/// Booleans, PLAIN (bit-packed) or `RLE`.
pub(super) struct Bool {
    values: BooleanBufferBuilder,
    /// The valid values of a page with nulls, before they are spread.
    dense: BooleanBufferBuilder,
}

impl Bool {
    pub(super) fn new() -> Self {
        Self {
            values: BooleanBufferBuilder::new(0),
            dense: BooleanBufferBuilder::new(0),
        }
    }
}

/// Appends `n` booleans of `values` to `out`.
fn decode_bools(values: &mut Values<'_>, n: usize, out: &mut BooleanBufferBuilder) -> Result<()> {
    match values {
        Values::Plain { data, pos } => *pos = plain::decode_bool(data, *pos, n, out)?,
        Values::Rle(decoder) => {
            decoder.decode(n, out)?;
        }
        Values::Dictionary(_) => return Err(wrong_encoding("dictionary-encoded boolean")),
    }
    Ok(())
}

impl Family for Bool {
    type Dict = ();

    const DICTIONARY: bool = false;
    const RLE: bool = true;

    fn dictionary(&self, _page: &Buffer, _n: usize) -> Result<()> {
        Err(wrong_encoding("dictionary-encoded boolean"))
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.values.reserve(rows);
        Ok(())
    }

    fn dense(
        &mut self,
        values: &mut Values<'_>,
        _dict: Option<&()>,
        _page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        decode_bools(values, n, &mut self.values)?;
        Ok(n)
    }

    fn spaced(
        &mut self,
        values: &mut Values<'_>,
        _dict: Option<&()>,
        _page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        self.dense.truncate(0);
        decode_bools(values, slots.valid, &mut self.dense)?;
        deposit_bits(self.dense.as_slice(), slots, &mut self.values);
        Ok(slots.len)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        self.values.append_n(n, false);
        Ok(())
    }

    fn skip(&mut self, values: &mut Values<'_>, n: usize) -> Result<()> {
        match values {
            Values::Plain { data, pos } => {
                *pos = pos
                    .checked_add(n)
                    .filter(|&end| end.div_ceil(8) <= data.len())
                    .ok_or_else(|| eof(n, 1, data.len()))?;
            }
            Values::Rle(decoder) => decoder.skip(n)?,
            Values::Dictionary(_) => return Err(wrong_encoding("dictionary-encoded boolean")),
        }
        Ok(())
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let values = self.values.finish();
        debug_assert_eq!(values.len(), len);
        Ok(Arc::new(BooleanArray::new(values, nulls)))
    }
}

/// Appends one bit per slot of `slots` to `out`: the next bit of `dense`
/// (from bit 0) at a valid slot, unset at a null one.
fn deposit_bits(dense: &[u8], slots: &Slots<'_>, out: &mut BooleanBufferBuilder) {
    let chunks = BitChunks::new(slots.bits, 0, slots.len);
    let words = chunks.iter().map(|w| (w, 64)).chain(std::iter::once((
        chunks.remainder_bits(),
        chunks.remainder_len(),
    )));
    let mut k = 0;
    for (word, width) in words {
        let ones = word.count_ones() as usize;
        if ones == width {
            out.append_packed_range(k..k + width, dense);
        } else if ones == 0 {
            out.append_n(width, false);
        } else {
            let mut bits = 0u64;
            let mut m = word;
            while m != 0 {
                let j = m.trailing_zeros();
                let b = dense
                    .get(k / 8)
                    .is_some_and(|&byte| (byte >> (k % 8)) & 1 != 0);
                bits |= u64::from(b) << j;
                k += 1;
                m &= m - 1;
            }
            out.append_word(bits, width);
            continue;
        }
        k += ones;
    }
}

/// `FIXED_LEN_BYTE_ARRAY` values as a `FixedSizeBinary` array.
pub(super) struct FixedBinary {
    width: usize,
    values: Vec<u8>,
    /// The dictionary indices of a page, before they are gathered.
    indices: Vec<u32>,
}

impl FixedBinary {
    /// The family of values of `width` bytes, at least 1.
    pub(super) fn new(width: usize) -> Self {
        Self {
            width,
            values: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn bytes(&self, n: usize) -> Result<usize> {
        n.checked_mul(self.width)
            .ok_or_else(|| ParquetError::General(format!("{n} values of {} bytes", self.width)))
    }

    /// Appends the `n` values of the dictionary `dict` that the next `n`
    /// indices select.
    fn gather(&mut self, values: &mut Values<'_>, dict: &[u8], n: usize) -> Result<()> {
        let Values::Dictionary(indices) = values else {
            return Err(wrong_encoding("PLAIN"));
        };
        let w = self.width;
        let entries = u32::try_from(dict.len() / w).unwrap_or(u32::MAX);
        self.indices.clear();
        indices.decode_checked(n, entries, &mut self.indices)?;
        let bytes = self.bytes(n)?;
        reserve(&mut self.values, bytes)?;
        for &i in &self.indices {
            // Every index is below `entries`, checked by `decode_checked`
            let at = i as usize * w;
            let value = dict.get(at..at + w).ok_or_else(|| {
                ParquetError::General(format!("dictionary index {i} out of range"))
            })?;
            self.values.extend_from_slice(value);
        }
        Ok(())
    }
}

impl Family for FixedBinary {
    type Dict = Vec<u8>;

    fn dictionary(&self, page: &Buffer, n: usize) -> Result<Vec<u8>> {
        let mut dict = Vec::new();
        plain::decode_fixed_binary(page.as_slice(), n, self.width, &mut dict)?;
        Ok(dict)
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        let bytes = self.bytes(rows)?;
        reserve(&mut self.values, bytes)
    }

    fn dense(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&Vec<u8>>,
        _page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        match values {
            Values::Plain { data, pos } => {
                *pos += plain::decode_fixed_binary(
                    Values::rest(data, *pos),
                    n,
                    self.width,
                    &mut self.values,
                )?;
            }
            Values::Dictionary(_) => self.gather(values, dict.ok_or_else(no_dictionary)?, n)?,
            Values::Rle(_) => return Err(wrong_encoding("RLE")),
        }
        Ok(n)
    }

    fn spaced(
        &mut self,
        values: &mut Values<'_>,
        dict: Option<&Vec<u8>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let start = self.values.len();
        self.dense(values, dict, page, slots.valid)?;
        let null_bytes = self.bytes(slots.len - slots.valid)?;
        reserve(&mut self.values, null_bytes)?;
        spread_fixed(&mut self.values, start, self.width, slots);
        Ok(slots.len)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        let bytes = self.bytes(n)?;
        reserve(&mut self.values, bytes)?;
        self.values.resize(self.values.len() + bytes, 0);
        Ok(())
    }

    fn skip(&mut self, values: &mut Values<'_>, n: usize) -> Result<()> {
        match values {
            Values::Plain { data, pos } => {
                *pos += fixed_len(Values::rest(data, *pos), n, self.width)?;
            }
            Values::Dictionary(indices) => indices.skip(n)?,
            Values::Rle(_) => return Err(wrong_encoding("RLE")),
        }
        Ok(())
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        let values = Buffer::from_vec(std::mem::take(&mut self.values));
        let width = i32::try_from(self.width)
            .map_err(|_| ParquetError::General(format!("values of {} bytes", self.width)))?;
        let array = FixedSizeBinaryArray::try_new_with_len(width, values, nulls, len)
            .map_err(arrow_error)?;
        Ok(Arc::new(array))
    }
}

/// Spreads the dense values of `width` bytes at `values[start..]`, one per
/// valid slot of `slots`, to all the slots, zeros at the null ones, in
/// place from the back. The values must have room for all the slots.
fn spread_fixed(values: &mut Vec<u8>, start: usize, width: usize, slots: &Slots<'_>) {
    debug_assert_eq!(values.len() - start, slots.valid * width);
    values.resize(start + slots.len * width, 0);
    let out = &mut values[start..];
    let bit = |i: usize| {
        slots
            .bits
            .get(i / 8)
            .is_some_and(|&b| (b >> (i % 8)) & 1 != 0)
    };
    let mut src = slots.valid;
    // Dense value `k` is at or before slot `k`, so going from the last
    // slot, every dense value is read before its place is written
    for slot in (0..slots.len).rev() {
        let at = slot * width;
        if bit(slot) && src > 0 {
            src -= 1;
            if src != slot {
                out.copy_within(src * width..src * width + width, at);
            }
        } else {
            out[at..at + width].fill(0);
        }
    }
}
