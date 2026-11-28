//! Columns read as Arrow dictionaries: the family [`DictFamily`], which
//! wraps the family of the dictionary's value type.
//!
//! # Dictionary-encoded pages
//!
//! The indices of a dictionary-encoded page are the keys of the batch,
//! unpacked straight into the key buffer in the key's width and checked
//! against the length of the dictionary with one maximum per call
//! (`par1_kernel::dict::keys`); no value is gathered. The values of the
//! dictionary are decoded from the dictionary page once per chunk, by the
//! inner family as a page of PLAIN values (with its conversions and checks),
//! the first time a page selects from it, and every batch of the chunk
//! shares that array.
//!
//! A dictionary of more values than the key type indexes (300 values for
//! `Int8` keys) is read through its indices instead: a batch's dictionary is
//! then the values its indices select, so that it fails only if they are
//! more than the keys index (arrow-rs fails on such a dictionary page for
//! byte arrays, and builds the batch's dictionary from its values for the
//! other types). So is a dictionary with entries that a read must not
//! return (`super::chunk::Lossy`), whose indices are checked against them:
//! the batch fails only if a row selects one.
//!
//! # Other pages
//!
//! PLAIN, DELTA and BYTE_STREAM_SPLIT pages (a chunk falls back to them
//! when its dictionary grows too large) are decoded by the inner family as
//! for a column without a dictionary, and the batch's dictionary is built
//! from those values with the interners of `par1_kernel::dict`: its values
//! are the distinct values of the valid slots, in the order they first
//! occur. More distinct values than the keys index is an error, never a
//! key that wraps.
//!
//! # Batches
//!
//! A batch holds the slots of one kind of page: keys of one dictionary, or
//! values. A flat column ends the batch where the kind changes (a read may
//! return fewer rows than asked for); a leaf of a nested field, whose reads
//! hold the rows they are asked for, keeps the slots before the change as
//! values and builds the batch's dictionary from all of them. The slots of
//! a required leaf under a null struct, valid in its array but without a
//! value, take key 0 and add no value to that dictionary, but the default
//! of the value type when it would be empty.

use std::sync::{Arc, OnceLock};

use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, PrimitiveArray, make_array, new_empty_array, new_null_array,
};
use arrow_buffer::bit_chunk_iterator::UnalignedBitChunk;
use arrow_buffer::{BooleanBuffer, BooleanBufferBuilder, Buffer, NullBuffer, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_data::transform::MutableArrayData;
use arrow_schema::DataType;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_kernel::dict::keys::{Key, decode_keys};
use par1_kernel::dict::{ByteDictionary, FixedDictionary};
use par1_kernel::spread::{Validity, spread_in_place};

use super::chunk::{
    Dictionary, DictionaryCtx, Family, Indices, Lossy, PageCtx, Slots, Values, indices,
};

fn arrow_error(e: arrow_schema::ArrowError) -> ParquetError {
    ParquetError::General(e.to_string())
}

/// The dictionary page of a chunk: its PLAIN body and number of values,
/// and its values once a page selects from them.
pub(super) struct DictPage {
    body: Buffer,
    len: usize,
    values: OnceLock<DictValues>,
}

/// The values of a dictionary page as an array, and the entries a read must
/// not return.
struct DictValues {
    array: ArrayRef,
    lossy: Option<Lossy>,
}

impl DictPage {
    /// Checks that no index of `indices` selects an entry that a read must
    /// not return.
    fn check(&self, indices: &[u32]) -> Result<()> {
        match self.values.get().and_then(|v| v.lossy.as_ref()) {
            Some(lossy) => lossy.check(indices),
            None => Ok(()),
        }
    }
}

/// The values section of a page of a column read as a dictionary: the
/// indices of a dictionary-encoded page, or the inner family's other
/// encoding (boolean `RLE`).
pub(super) enum DictEncoded<'a, E> {
    Keys(Indices<'a, DictPage>),
    Inner(E),
}

/// The key buffer of a batch, in the type of the keys.
pub(super) enum KeyBuf {
    I8(Vec<i8>),
    I16(Vec<i16>),
    I32(Vec<i32>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    U64(Vec<u64>),
}

/// `$body` with `$v` the vector of `$keys`, of any key type, and `$k` its
/// element type.
macro_rules! with_keys {
    ($keys:expr, $v:ident: $k:ident => $body:expr) => {
        match $keys {
            KeyBuf::I8($v) => {
                type $k = i8;
                $body
            }
            KeyBuf::I16($v) => {
                type $k = i16;
                $body
            }
            KeyBuf::I32($v) => {
                type $k = i32;
                $body
            }
            KeyBuf::I64($v) => {
                type $k = i64;
                $body
            }
            KeyBuf::U8($v) => {
                type $k = u8;
                $body
            }
            KeyBuf::U16($v) => {
                type $k = u16;
                $body
            }
            KeyBuf::U32($v) => {
                type $k = u32;
                $body
            }
            KeyBuf::U64($v) => {
                type $k = u64;
                $body
            }
        }
    };
}

impl KeyBuf {
    /// The buffer of keys of `key`; `None` if it is not an Arrow
    /// dictionary key type.
    pub(super) fn new(key: &DataType) -> Option<Self> {
        use DataType as D;
        Some(match key {
            D::Int8 => Self::I8(Vec::new()),
            D::Int16 => Self::I16(Vec::new()),
            D::Int32 => Self::I32(Vec::new()),
            D::Int64 => Self::I64(Vec::new()),
            D::UInt8 => Self::U8(Vec::new()),
            D::UInt16 => Self::U16(Vec::new()),
            D::UInt32 => Self::U32(Vec::new()),
            D::UInt64 => Self::U64(Vec::new()),
            _ => return None,
        })
    }

    /// The most values a dictionary of these keys holds.
    fn entries(&self) -> u64 {
        with_keys!(self, _v: K => <K as Key>::ENTRIES)
    }

    fn clear(&mut self) {
        with_keys!(self, v: _K => v.clear());
    }

    fn reserve(&mut self, n: usize) -> Result<()> {
        with_keys!(self, v: _K => super::chunk::reserve(v, n))
    }

    /// Appends the next `n` indices of `indices` as keys of a dictionary of
    /// `len` values.
    fn decode(&mut self, ix: &mut Indices<'_, DictPage>, n: usize) -> Result<()> {
        let len = ix.dict.len;
        with_keys!(self, v: _K => decode_keys(&mut ix.indices, len, n, v))
    }

    /// Appends one key per slot of `validity`: the next index of `indices`
    /// at a valid slot, 0 at a null one.
    fn decode_spaced(
        &mut self,
        ix: &mut Indices<'_, DictPage>,
        validity: &Validity<'_>,
    ) -> Result<()> {
        let len = ix.dict.len;
        with_keys!(self, v: _K => {
            let start = v.len();
            decode_keys(&mut ix.indices, len, validity.valid(), v)?;
            spread_in_place(v, start, validity)
        })
    }

    /// Appends `n` keys 0, of null slots.
    fn nulls(&mut self, n: usize) -> Result<()> {
        with_keys!(self, v: K => {
            super::chunk::reserve(v, n)?;
            v.resize(v.len() + n, K::default());
            Ok(())
        })
    }

    /// The keys, as positions in the dictionary, and clears them.
    fn take_positions(&mut self) -> Vec<usize> {
        with_keys!(self, v: _K => std::mem::take(v).into_iter().map(|k| k as usize).collect())
    }

    /// Replaces the keys with `ids`, of at most [`Self::entries`] values.
    fn set(&mut self, ids: &[u32]) {
        with_keys!(self, v: K => {
            v.clear();
            v.extend(ids.iter().map(|&i| <K as Key>::from_index(i)));
        });
    }

    /// The dictionary array of the keys and `values`, with the validity
    /// `nulls`, and clears the keys.
    ///
    /// # Safety
    ///
    /// Every key of a valid slot is below `values.len()`.
    unsafe fn finish(&mut self, nulls: Option<NullBuffer>, values: ArrayRef) -> ArrayRef {
        macro_rules! array {
            ($v:expr, $t:ty) => {{
                let keys = PrimitiveArray::<$t>::new(ScalarBuffer::from(std::mem::take($v)), nulls);
                // SAFETY: as the caller guarantees
                Arc::new(unsafe { DictionaryArray::<$t>::new_unchecked(keys, values) })
            }};
        }
        match self {
            Self::I8(v) => array!(v, Int8Type),
            Self::I16(v) => array!(v, Int16Type),
            Self::I32(v) => array!(v, Int32Type),
            Self::I64(v) => array!(v, Int64Type),
            Self::U8(v) => array!(v, UInt8Type),
            Self::U16(v) => array!(v, UInt16Type),
            Self::U32(v) => array!(v, UInt32Type),
            Self::U64(v) => array!(v, UInt64Type),
        }
    }
}

/// What the slots of the batch since its last change of kind are, once
/// they are of a kind (before, they are nulls only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Keys of the dictionary of the batch.
    Keys,
    /// Indices of the dictionary of the batch, which holds more values than
    /// the keys index, or values that a read must not return: the batch's
    /// dictionary is the values its indices select.
    Indices,
    /// Values of the inner family.
    Values,
}

/// A column read as an Arrow dictionary whose values `F` decodes: see the
/// [module documentation](self).
pub(super) struct DictFamily<F: Family> {
    inner: F,
    keys: KeyBuf,
    indices: Vec<u32>,
    /// The kind of the slots since the last change, `None` while they are
    /// nulls only.
    kind: Option<Kind>,
    /// The dictionary page of the keys or indices of the batch, and its
    /// values.
    dict: Option<(Arc<DictPage>, ArrayRef)>,
    /// The slots of the batch, and those before its current kind.
    len: usize,
    start: usize,
    /// The null slots while the batch has no kind.
    nulls: usize,
    /// The values of the slots before the current kind, for a leaf.
    segments: Vec<ArrayRef>,
    /// Whether a batch ends where the kind of page changes: a flat column.
    short_reads: bool,
    /// For a leaf, once a slot of the batch is null, which slots are: the
    /// slots of a required leaf under a null struct are valid in its array,
    /// which has no validity, but hold no value.
    slots: Option<BooleanBufferBuilder>,
    /// The slots to reserve room for once the kind of the batch is known.
    reserve: usize,
    value_type: DataType,
    /// The column and the target, for errors.
    what: Arc<str>,
    interner: Interner,
}

/// The values of a page for the inner family, or the indices of a
/// dictionary-encoded page.
fn split<'a, E, X>(
    values: Values<'a, DictEncoded<'a, E>, X>,
) -> std::result::Result<Values<'a, E, X>, Indices<'a, DictPage>> {
    match values {
        Values::Plain { data, pos } => Ok(Values::Plain { data, pos }),
        Values::Encoded(DictEncoded::Inner(e)) => Ok(Values::Encoded(e)),
        Values::Encoded(DictEncoded::Keys(ix)) => Err(ix),
        Values::Other(x) => Ok(Values::Other(x)),
    }
}

/// The values of the inner family, as those of a page of a dictionary.
fn join<E, X>(values: Values<'_, E, X>) -> Values<'_, DictEncoded<'_, E>, X> {
    match values {
        Values::Plain { data, pos } => Values::Plain { data, pos },
        Values::Encoded(e) => Values::Encoded(DictEncoded::Inner(e)),
        Values::Other(x) => Values::Other(x),
    }
}

impl<F: Family> DictFamily<F> {
    /// The family of a column read as a dictionary of the keys of `keys`
    /// whose values `inner` decodes into arrays of `value_type`; with
    /// `short_reads`, a batch ends where the kind of page changes.
    pub(super) fn new(
        inner: F,
        keys: KeyBuf,
        value_type: &DataType,
        short_reads: bool,
        what: Arc<str>,
    ) -> Self {
        Self {
            inner,
            keys,
            indices: Vec::new(),
            kind: None,
            dict: None,
            len: 0,
            start: 0,
            nulls: 0,
            segments: Vec::new(),
            short_reads,
            slots: None,
            reserve: 0,
            value_type: value_type.clone(),
            what,
            interner: Interner::default(),
        }
    }

    /// The values of `dict`, decoded the first time by the inner family,
    /// which holds no slot then (see [`Self::enter_dict`]).
    fn dict_values<'d>(&mut self, dict: &'d DictPage) -> Result<&'d DictValues> {
        if let Some(values) = dict.values.get() {
            return Ok(values);
        }
        let Some((array, lossy)) = self.inner.dictionary_array(&dict.body, dict.len)? else {
            return Err(ParquetError::General(format!(
                "{}: the {} values of the dictionary page do not fit one array",
                self.what, dict.len
            )));
        };
        Ok(dict.values.get_or_init(|| DictValues { array, lossy }))
    }

    /// Runs `keys` on the indices of a dictionary-encoded page, and `inner`
    /// on the values of any other page, as those of the inner family.
    fn run<'a, R>(
        &mut self,
        values: &mut Values<'a, DictEncoded<'a, F::Encoded<'a>>, F::Other<'a>>,
        keys: impl FnOnce(&mut Self, &mut Indices<'a, DictPage>) -> Result<R>,
        inner: impl FnOnce(&mut Self, &mut Values<'a, F::Encoded<'a>, F::Other<'a>>) -> Result<R>,
    ) -> Result<R> {
        let r;
        *values = match split(std::mem::replace(
            values,
            Values::Plain { data: &[], pos: 0 },
        )) {
            Err(mut ix) => {
                r = keys(self, &mut ix);
                Values::Encoded(DictEncoded::Keys(ix))
            }
            Ok(mut own) => {
                r = inner(self, &mut own);
                join(own)
            }
        };
        r
    }

    /// Ends the slots of the current kind: `false` if the batch must end
    /// there (a flat column), else they become a segment of values.
    fn leave(&mut self) -> Result<bool> {
        if self.kind.is_none() {
            return Ok(true);
        }
        if self.short_reads {
            return Ok(false);
        }
        self.close_segment()?;
        Ok(true)
    }

    /// Makes the next slots keys (or indices) of the dictionary page `dict`,
    /// and returns which; `None` if the batch must end first.
    fn enter_dict(&mut self, dict: &Arc<DictPage>) -> Result<Option<Kind>> {
        if let (Some(kind @ (Kind::Keys | Kind::Indices)), Some((d, _))) = (self.kind, &self.dict)
            && Arc::ptr_eq(d, dict)
        {
            return Ok(Some(kind));
        }
        if !self.leave()? {
            return Ok(None);
        }
        // The inner family holds no slot: the batch had none of its values,
        // or `leave` took them
        let values = self.dict_values(dict)?;
        let kind = match values.lossy.is_none() && dict.len as u64 <= self.keys.entries() {
            true => Kind::Keys,
            false => Kind::Indices,
        };
        self.dict = Some((Arc::clone(dict), Arc::clone(&values.array)));
        self.begin(kind)?;
        Ok(Some(kind))
    }

    /// Makes the next slots values of the inner family; `false` if the batch
    /// must end first.
    fn enter_values(&mut self) -> Result<bool> {
        if self.kind == Some(Kind::Values) {
            return Ok(true);
        }
        if !self.leave()? {
            return Ok(false);
        }
        self.dict = None;
        self.begin(Kind::Values)?;
        Ok(true)
    }

    /// Makes `kind` that of the next slots, after the null slots of none.
    fn begin(&mut self, kind: Kind) -> Result<()> {
        self.kind = Some(kind);
        let nulls = std::mem::take(&mut self.nulls);
        let room = self.reserve.max(nulls);
        match kind {
            Kind::Keys => {
                self.keys.reserve(room)?;
                self.keys.nulls(nulls)
            }
            Kind::Indices => {
                super::chunk::reserve(&mut self.indices, room)?;
                self.indices.resize(self.indices.len() + nulls, 0);
                Ok(())
            }
            Kind::Values => {
                self.inner.reserve(room)?;
                match nulls {
                    0 => Ok(()),
                    n => self.inner.nulls(n),
                }
            }
        }
    }

    /// Takes the slots of the current kind as values, into `segments`.
    fn close_segment(&mut self) -> Result<()> {
        let n = self.len - self.start;
        let values = match self.kind {
            None => return Ok(()),
            Some(Kind::Values) => self.inner.finish(n, None)?,
            Some(Kind::Keys) => {
                let positions = self.keys.take_positions();
                self.select(&positions)?
            }
            Some(Kind::Indices) => {
                let positions: Vec<usize> = std::mem::take(&mut self.indices)
                    .into_iter()
                    .map(|i| i as usize)
                    .collect();
                self.select(&positions)?
            }
        };
        self.segments.push(values);
        self.kind = None;
        self.start = self.len;
        self.dict = None;
        Ok(())
    }

    /// The values of the dictionary of the batch at `positions`, valid
    /// unless the dictionary is empty: then they are of null slots only.
    fn select(&self, positions: &[usize]) -> Result<ArrayRef> {
        match &self.dict {
            Some((_, values)) if !values.is_empty() => take(values, positions),
            _ => Ok(new_null_array(&self.value_type, positions.len())),
        }
    }

    /// Appends `n` slots with a value to the record of [`Self::slots`].
    fn valid_slots(&mut self, n: usize) {
        if let Some(b) = &mut self.slots {
            b.append_n(n, true);
        }
    }

    /// The record of [`Self::slots`], made at the first null slot of a leaf.
    fn null_record(&mut self) -> Option<&mut BooleanBufferBuilder> {
        if self.short_reads {
            return None;
        }
        let len = self.len;
        Some(self.slots.get_or_insert_with(|| {
            let mut b = BooleanBufferBuilder::new(len.max(64));
            b.append_n(len, true);
            b
        }))
    }

    /// Appends the first `len` slots of `bits`, of which `valid` are set, to
    /// the record of [`Self::slots`].
    fn slot_bits(&mut self, bits: &[u8], len: usize, valid: usize) {
        if valid == len {
            return self.valid_slots(len);
        }
        if let Some(b) = self.null_record() {
            b.append_packed_range(0..len, bits);
        }
    }

    /// The keys of the batch from `ids` (see [`renumber`]) and the values
    /// at the slots where they first occur in `source`.
    fn keys_of(
        &mut self,
        ids: &[u32],
        distinct: usize,
        held: Option<&NullBuffer>,
        source: &ArrayRef,
        at: impl Fn(usize) -> usize,
    ) -> Result<ArrayRef> {
        let (ids, firsts) = renumber(ids, distinct, held);
        if firsts.len() as u64 > self.keys.entries() {
            return Err(ParquetError::General(format!(
                "{}: {} distinct values in a batch overflow the keys; read with a wider key \
                 type or a smaller batch size",
                self.what,
                firsts.len()
            )));
        }
        self.keys.set(&ids);
        let positions: Vec<usize> = firsts.into_iter().map(at).collect();
        take(source, &positions)
    }

    /// The dictionary array of the batch of `len` slots: see
    /// [`Family::finish`].
    fn finish_batch(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        debug_assert_eq!(len, self.len);
        // The slots that hold a value: the valid ones, and of a required
        // leaf those not under a null struct
        let record = self.slots.take();
        let held = nulls
            .clone()
            .or_else(|| record.map(|mut b| NullBuffer::new(b.finish())));
        let values = if self.segments.is_empty() {
            match self.kind {
                None => {
                    self.keys.nulls(len)?;
                    new_empty_array(&self.value_type)
                }
                Some(Kind::Keys) => match &self.dict {
                    Some((_, values)) => Arc::clone(values),
                    None => new_empty_array(&self.value_type),
                },
                Some(Kind::Indices) => {
                    let indices = std::mem::take(&mut self.indices);
                    let (ids, distinct) = self.interner.indices(&indices, self.dict_len())?;
                    let source = match &self.dict {
                        Some((_, values)) => Arc::clone(values),
                        None => new_empty_array(&self.value_type),
                    };
                    self.keys_of(&ids, distinct, held.as_ref(), &source, |slot| {
                        indices[slot] as usize
                    })?
                }
                Some(Kind::Values) => {
                    let values = self.inner.finish(len, None)?;
                    self.pack(&values, held.as_ref())?
                }
            }
        } else {
            self.close_segment()?;
            let values = concat(&std::mem::take(&mut self.segments))?;
            self.pack(&values, held.as_ref())?
        };
        self.kind = None;
        self.dict = None;
        self.len = 0;
        self.start = 0;
        self.nulls = 0;

        if self.value_type == DataType::Null {
            // Every slot of a dictionary of nulls is null
            self.keys.clear();
            self.keys.nulls(len)?;
            let none = Some(NullBuffer::new_null(len));
            // SAFETY: no slot is valid
            return Ok(unsafe { self.keys.finish(none, new_empty_array(&DataType::Null)) });
        }
        // The slots without a validity that hold no value (a required leaf
        // under a null struct, and the padding the assembly of a field adds
        // to a batch of none) hold key 0, which must select a value: the
        // inner family's default when the batch has no value of its own
        let values = match nulls.is_none() && values.is_empty() {
            true => {
                self.inner.nulls(1)?;
                self.inner.finish(1, None)?
            }
            false => values,
        };
        // SAFETY: the keys of valid slots are below the length of the
        // values: `decode_keys` checked those of the dictionary pages
        // against the length of the dictionary, whose values are `values`;
        // `keys_of` gives the batch's own keys, below the number of values
        // it takes, and 0 to the slots that hold no value; the other slots
        // hold 0, and are null or (above) select a value
        Ok(unsafe { self.keys.finish(nulls, values) })
    }

    /// The values of the dictionary of the batch.
    fn dict_len(&self) -> usize {
        self.dict.as_ref().map_or(0, |(d, _)| d.len)
    }

    /// The keys of `values`, one per slot, and the dictionary of the
    /// distinct values of the slots `held` says hold one.
    fn pack(&mut self, values: &ArrayRef, held: Option<&NullBuffer>) -> Result<ArrayRef> {
        let (ids, distinct) = self.interner.values(&values.to_data())?;
        self.keys_of(&ids, distinct, held, values, |slot| slot)
    }
}

/// The batch's keys of `ids`, the ids of the values of its slots in the
/// order they first occur (of `distinct` ids): those of the valid slots of
/// `nulls`, renumbered in the order they first occur at a valid slot (0 at
/// a null slot), and the slot where each first occurs.
fn renumber(ids: &[u32], distinct: usize, nulls: Option<&NullBuffer>) -> (Vec<u32>, Vec<usize>) {
    let mut firsts = Vec::new();
    match nulls.filter(|n| n.null_count() > 0) {
        None => {
            for (slot, &id) in ids.iter().enumerate() {
                if id as usize == firsts.len() {
                    firsts.push(slot);
                }
            }
            (ids.to_vec(), firsts)
        }
        Some(nulls) => {
            let mut new = vec![u32::MAX; distinct];
            let mut keys = vec![0u32; ids.len()];
            for slot in nulls.valid_indices() {
                let (Some(&id), Some(key)) = (ids.get(slot), keys.get_mut(slot)) else {
                    continue;
                };
                let Some(n) = new.get_mut(id as usize) else {
                    continue;
                };
                if *n == u32::MAX {
                    *n = firsts.len() as u32;
                    firsts.push(slot);
                }
                *key = *n;
            }
            (keys, firsts)
        }
    }
}

/// The values of `array` at `positions`, in that order.
fn take(array: &ArrayRef, positions: &[usize]) -> Result<ArrayRef> {
    let data = array.to_data();
    let mut out =
        MutableArrayData::try_new(vec![&data], false, positions.len()).map_err(arrow_error)?;
    let mut run: Option<(usize, usize)> = None;
    for &p in positions {
        run = match run {
            Some((s, e)) if e == p => Some((s, e + 1)),
            Some((s, e)) => {
                out.try_extend(0, s, e).map_err(arrow_error)?;
                Some((p, p + 1))
            }
            None => Some((p, p + 1)),
        };
    }
    if let Some((s, e)) = run {
        out.try_extend(0, s, e).map_err(arrow_error)?;
    }
    Ok(make_array(out.freeze()))
}

/// The arrays one after the other.
fn concat(arrays: &[ArrayRef]) -> Result<ArrayRef> {
    let data: Vec<ArrayData> = arrays.iter().map(|a| a.to_data()).collect();
    let len = arrays.iter().map(|a| a.len()).sum();
    let mut out =
        MutableArrayData::try_new(data.iter().collect(), false, len).map_err(arrow_error)?;
    for (i, a) in arrays.iter().enumerate() {
        out.try_extend(i, 0, a.len()).map_err(arrow_error)?;
    }
    Ok(make_array(out.freeze()))
}

/// The interners of the dictionaries that batches of values build, kept
/// from batch to batch.
#[derive(Default)]
struct Interner {
    w4: Option<FixedDictionary<u32>>,
    w8: Option<FixedDictionary<u64>>,
    w16: Option<FixedDictionary<u128>>,
    bytes: Option<ByteDictionary>,
}

/// The values of `width` bytes of `data`, a buffer of an array of `len`
/// values from value `offset`.
fn fixed_bytes(data: &[u8], offset: usize, len: usize, width: usize) -> Result<&[u8]> {
    offset
        .checked_mul(width)
        .zip(offset.checked_add(len).and_then(|e| e.checked_mul(width)))
        .and_then(|(s, e)| data.get(s..e))
        .ok_or_else(|| ParquetError::General("an array shorter than its length".to_string()))
}

impl Interner {
    /// An id per index of `indices`, of a dictionary of `len` values, in the
    /// order they first occur, and the number of ids.
    fn indices(&mut self, indices: &[u32], len: usize) -> Result<(Vec<u32>, usize)> {
        let d = self.w4.get_or_insert_with(FixedDictionary::new);
        d.clear();
        let mut ids = Vec::new();
        let range = (len > 0).then(|| (0u32, (len - 1) as u32));
        d.intern(indices, range, &mut ids)?;
        Ok((ids, d.len()))
    }

    /// An id per slot of the array `data`, valid or not, equal for equal
    /// values, in the order they first occur; and the number of ids.
    fn values(&mut self, data: &ArrayData) -> Result<(Vec<u32>, usize)> {
        use DataType as D;
        let (len, offset) = (data.len(), data.offset());
        let buffer = |i: usize| {
            data.buffers()
                .get(i)
                .ok_or_else(|| ParquetError::General("an array without its buffers".to_string()))
        };
        let mut ids = Vec::with_capacity(len);
        let distinct = match data.data_type() {
            D::Null => {
                ids.resize(len, 0);
                usize::from(len > 0)
            }
            D::Boolean => {
                let bits = BooleanBuffer::new(buffer(0)?.clone(), offset, len);
                let first = bits.iter().next().unwrap_or(false);
                ids.extend(bits.iter().map(|b| u32::from(b != first)));
                1 + usize::from(bits.iter().any(|b| b != first))
            }
            D::Utf8 | D::Binary => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.clear_sparse();
                d.intern_offsets(data.buffer::<i32>(0), buffer(1)?, &mut ids)?;
                d.len()
            }
            D::LargeUtf8 | D::LargeBinary => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.clear_sparse();
                d.intern_offsets(data.buffer::<i64>(0), buffer(1)?, &mut ids)?;
                d.len()
            }
            D::Utf8View | D::BinaryView => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.clear_sparse();
                let buffers = data.buffers().get(1..).unwrap_or_default();
                d.intern_views(data.buffer::<u128>(0), buffers, &mut ids)?;
                d.len()
            }
            t => {
                let width = match t {
                    D::FixedSizeBinary(w) => usize::try_from(*w).unwrap_or(0),
                    t => t.primitive_width().unwrap_or(0),
                };
                if width == 0 {
                    return Err(ParquetError::General(format!(
                        "no dictionary of {t} values is built"
                    )));
                }
                let bytes = fixed_bytes(buffer(0)?, offset, len, width)?;
                self.fixed(bytes, width, &mut ids)?
            }
        };
        Ok((ids, distinct))
    }

    /// Interns the values of `width` bytes of `bytes` to `ids`; the number
    /// of distinct values.
    fn fixed(&mut self, bytes: &[u8], width: usize, ids: &mut Vec<u32>) -> Result<usize> {
        match width {
            1 | 2 | 4 => {
                let values: Vec<u32> = bytes
                    .chunks_exact(width)
                    .map(|b| {
                        let mut w = [0u8; 4];
                        w[..b.len()].copy_from_slice(b);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                let d = self.w4.get_or_insert_with(FixedDictionary::new);
                d.clear();
                d.intern(&values, None, ids)?;
                Ok(d.len())
            }
            8 => {
                let values: Vec<u64> = bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&b| u64::from_le_bytes(b))
                    .collect();
                let d = self.w8.get_or_insert_with(FixedDictionary::new);
                d.clear();
                d.intern(&values, None, ids)?;
                Ok(d.len())
            }
            16 => {
                let values: Vec<u128> = bytes
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .map(|&b| u128::from_le_bytes(b))
                    .collect();
                let d = self.w16.get_or_insert_with(FixedDictionary::new);
                d.clear();
                d.intern(&values, None, ids)?;
                Ok(d.len())
            }
            w => {
                let n = bytes.len() / w;
                let offsets: Vec<i64> = (0..=n).map(|i| (i * w) as i64).collect();
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.clear_sparse();
                d.intern_offsets(&offsets, bytes, ids)?;
                Ok(d.len())
            }
        }
    }
}

impl<F: Family> Family for DictFamily<F> {
    type Dict = DictPage;
    type Encoded<'a> = DictEncoded<'a, F::Encoded<'a>>;
    type Other<'a> = F::Other<'a>;

    fn encoded<'a>(
        &self,
        encoding: Encoding,
        section: &'a [u8],
        dictionary: DictionaryCtx<'_, DictPage>,
    ) -> Option<Result<Self::Encoded<'a>>> {
        match encoding {
            Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY => {
                let page = indices(encoding, section, dictionary, |body, len| {
                    Ok(DictPage {
                        body: body.clone(),
                        len,
                        values: OnceLock::new(),
                    })
                });
                page.map(|r| r.map(DictEncoded::Keys))
            }
            e => {
                let mut none = Dictionary::new();
                let inner = self.inner.encoded(e, section, dictionary.with(&mut none));
                inner.map(|r| r.map(DictEncoded::Inner))
            }
        }
    }

    fn other<'a>(&self, encoding: Encoding, section: &'a [u8]) -> Option<Result<F::Other<'a>>> {
        self.inner.other(encoding, section)
    }

    fn max_rows(&self) -> usize {
        self.inner.max_rows()
    }

    fn reserve(&mut self, rows: usize) -> Result<()> {
        self.reserve = rows;
        match self.kind {
            None => Ok(()),
            Some(Kind::Keys) => self.keys.reserve(rows),
            Some(Kind::Indices) => super::chunk::reserve(&mut self.indices, rows),
            Some(Kind::Values) => self.inner.reserve(rows),
        }
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        let taken = self.run(
            values,
            |s, ix| {
                let dict = Arc::clone(&ix.dict);
                match s.enter_dict(&dict)? {
                    None => return Ok(0),
                    Some(Kind::Keys) => s.keys.decode(ix, n)?,
                    Some(_) => {
                        let start = s.indices.len();
                        ix.indices
                            .decode_checked(n, dict.len as u32, &mut s.indices)?;
                        dict.check(&s.indices[start..])?;
                    }
                }
                Ok(n)
            },
            |s, v| match s.enter_values()? {
                true => s.inner.dense(v, page, n),
                false => Ok(0),
            },
        )?;
        self.valid_slots(taken);
        self.len += taken;
        Ok(taken)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        let taken = self.run(
            values,
            |s, ix| {
                let dict = Arc::clone(&ix.dict);
                let validity = slots.validity(slots.len)?;
                match s.enter_dict(&dict)? {
                    None => return Ok(0),
                    Some(Kind::Keys) => s.keys.decode_spaced(ix, &validity)?,
                    Some(_) => {
                        let start = s.indices.len();
                        let bound = dict.len as u32;
                        ix.indices
                            .decode_checked(validity.valid(), bound, &mut s.indices)?;
                        dict.check(&s.indices[start..])?;
                        spread_in_place(&mut s.indices, start, &validity)?;
                    }
                }
                Ok(slots.len)
            },
            |s, v| match s.enter_values()? {
                true => s.inner.spaced(v, page, slots),
                false => Ok(0),
            },
        )?;
        let valid = match taken == slots.len {
            true => slots.valid,
            false => UnalignedBitChunk::new(slots.bits, 0, taken).count_ones(),
        };
        self.slot_bits(slots.bits, taken, valid);
        self.len += taken;
        Ok(taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        match self.kind {
            None => self.nulls += n,
            Some(Kind::Keys) => self.keys.nulls(n)?,
            Some(Kind::Indices) => {
                super::chunk::reserve(&mut self.indices, n)?;
                self.indices.resize(self.indices.len() + n, 0);
            }
            Some(Kind::Values) => self.inner.nulls(n)?,
        }
        if let Some(b) = self.null_record() {
            b.append_n(n, false);
        }
        self.len += n;
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        self.run(
            values,
            |_, ix| ix.indices.skip(n),
            |s, v| s.inner.skip(v, n),
        )
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        self.finish_batch(len, nulls)
    }
}
