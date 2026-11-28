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
//! other types).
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
//! values and builds the batch's dictionary from all of them.

use std::sync::{Arc, OnceLock};

use arrow_array::types::*;
use arrow_array::{
    Array, ArrayRef, DictionaryArray, PrimitiveArray, make_array, new_empty_array, new_null_array,
};
use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use arrow_data::ArrayData;
use arrow_data::transform::MutableArrayData;
use arrow_schema::DataType;
use par1_format::errors::{ParquetError, Result};
use par1_format::types::Encoding;
use par1_kernel::dict::keys::{Key, decode_keys};
use par1_kernel::dict::{ByteDictionary, FixedDictionary};
use par1_kernel::spread::{Validity, spread_in_place};

use super::chunk::{Dictionary, DictionaryCtx, Family, Indices, PageCtx, Slots, Values, indices};

fn arrow_error(e: arrow_schema::ArrowError) -> ParquetError {
    ParquetError::General(e.to_string())
}

/// The dictionary page of a chunk: its PLAIN body and number of values,
/// and the array of its values once a page selects from them.
pub(super) struct DictPage {
    body: Buffer,
    len: usize,
    values: OnceLock<ArrayRef>,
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

/// What the slots of the batch since its last change of kind are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Nulls only, of no kind yet.
    Empty,
    /// Keys of the dictionary of the batch.
    Keys,
    /// Indices of the dictionary of the batch, which holds more values than
    /// the keys index.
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
    mode: Mode,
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
    /// Whether a batch ends where the kind of page changes.
    short_reads: bool,
    /// The slots to reserve room for once the kind of the batch is known.
    reserve: usize,
    value_type: DataType,
    /// The column and the target, for errors.
    what: Arc<str>,
    interner: Interner,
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
            mode: Mode::Empty,
            dict: None,
            len: 0,
            start: 0,
            nulls: 0,
            segments: Vec::new(),
            short_reads,
            reserve: 0,
            value_type: value_type.clone(),
            what,
            interner: Interner::default(),
        }
    }

    /// The values of `dict`, decoded the first time by the inner family,
    /// which holds no slot then (see [`Self::enter`]).
    fn dict_values(&mut self, dict: &DictPage) -> Result<ArrayRef> {
        if let Some(values) = dict.values.get() {
            return Ok(Arc::clone(values));
        }
        let mut values = Values::Plain {
            data: dict.body.as_slice(),
            pos: 0,
        };
        let page = PageCtx {
            buffer: &dict.body,
            values_start: 0,
            id: u64::MAX,
            rows_left: dict.len,
        };
        let taken = self.inner.dense(&mut values, &page, dict.len)?;
        if taken < dict.len {
            // The bytes are not kept: they do not fit one array
            let _ = self.inner.finish(taken, None);
            return Err(ParquetError::General(format!(
                "{}: the {} values of the dictionary page do not fit one array",
                self.what, dict.len
            )));
        }
        let array = self.inner.finish(dict.len, None)?;
        let _ = dict.values.set(Arc::clone(&array));
        Ok(array)
    }

    /// The kind of the slots of a page of keys of `dict`.
    fn keys_mode(&self, dict: &DictPage) -> Mode {
        match dict.len as u64 <= self.keys.entries() {
            true => Mode::Keys,
            false => Mode::Indices,
        }
    }

    /// Makes `mode` (with the dictionary page `dict` for keys and indices)
    /// the kind of the next slots; `false` if the batch must end first.
    fn enter(&mut self, mode: Mode, dict: Option<&Arc<DictPage>>) -> Result<bool> {
        let same = match (&self.dict, dict) {
            (Some((d, _)), Some(new)) => Arc::ptr_eq(d, new),
            (None, None) => true,
            _ => false,
        };
        if self.mode == mode && same {
            return Ok(true);
        }
        if self.mode != Mode::Empty {
            if self.short_reads {
                return Ok(false);
            }
            self.close_segment()?;
        }

        // The inner family holds no slot: the batch had none of its values,
        // or `close_segment` took them
        self.dict = match dict {
            Some(dict) => Some((Arc::clone(dict), self.dict_values(dict)?)),
            None => None,
        };
        self.mode = mode;
        let nulls = std::mem::take(&mut self.nulls);
        let room = self.reserve.max(nulls);
        match mode {
            Mode::Empty => {}
            Mode::Keys => {
                self.keys.reserve(room)?;
                self.keys.nulls(nulls)?;
            }
            Mode::Indices => {
                super::chunk::reserve(&mut self.indices, room)?;
                self.indices.resize(self.indices.len() + nulls, 0);
            }
            Mode::Values => {
                self.inner.reserve(room)?;
                if nulls > 0 {
                    self.inner.nulls(nulls)?;
                }
            }
        }
        Ok(true)
    }

    /// Takes the slots of the current kind as values, into `segments`.
    fn close_segment(&mut self) -> Result<()> {
        let n = self.len - self.start;
        let values = match self.mode {
            Mode::Empty => return Ok(()),
            Mode::Values => self.inner.finish(n, None)?,
            Mode::Keys => {
                let positions = self.keys.take_positions();
                self.select(&positions)?
            }
            Mode::Indices => {
                let positions: Vec<usize> = std::mem::take(&mut self.indices)
                    .into_iter()
                    .map(|i| i as usize)
                    .collect();
                self.select(&positions)?
            }
        };
        self.segments.push(values);
        self.mode = Mode::Empty;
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

    /// Runs `f` on the inner family and `values`, which are not keys, as the
    /// values of the inner family.
    fn with_inner<'a, R>(
        &mut self,
        values: &mut Values<'a, DictEncoded<'a, F::Encoded<'a>>, F::Other<'a>>,
        f: impl FnOnce(&mut F, &mut Values<'a, F::Encoded<'a>, F::Other<'a>>) -> Result<R>,
    ) -> Result<R> {
        let mut own = match std::mem::replace(values, Values::Plain { data: &[], pos: 0 }) {
            Values::Plain { data, pos } => Values::Plain { data, pos },
            Values::Encoded(DictEncoded::Inner(e)) => Values::Encoded(e),
            Values::Other(x) => Values::Other(x),
            keys @ Values::Encoded(DictEncoded::Keys(_)) => {
                *values = keys;
                return Err(ParquetError::General(
                    "dictionary keys decoded as values".to_string(),
                ));
            }
        };
        let r = f(&mut self.inner, &mut own);
        *values = match own {
            Values::Plain { data, pos } => Values::Plain { data, pos },
            Values::Encoded(e) => Values::Encoded(DictEncoded::Inner(e)),
            Values::Other(x) => Values::Other(x),
        };
        r
    }

    /// The keys of the batch from `ids` (see [`renumber`]) and the values
    /// at the slots where they first occur in `source`.
    fn keys_of(
        &mut self,
        ids: &[u32],
        distinct: usize,
        nulls: Option<&NullBuffer>,
        source: &ArrayRef,
        at: impl Fn(usize) -> usize,
    ) -> Result<ArrayRef> {
        let (ids, firsts) = renumber(ids, distinct, nulls);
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
        let values = if self.segments.is_empty() {
            match self.mode {
                Mode::Empty => {
                    self.keys.nulls(len)?;
                    new_empty_array(&self.value_type)
                }
                Mode::Keys => match &self.dict {
                    Some((_, values)) => Arc::clone(values),
                    None => new_empty_array(&self.value_type),
                },
                Mode::Indices => {
                    let indices = std::mem::take(&mut self.indices);
                    let (ids, distinct) = self.interner.indices(&indices, self.dict_len())?;
                    let source = match &self.dict {
                        Some((_, values)) => Arc::clone(values),
                        None => new_empty_array(&self.value_type),
                    };
                    self.keys_of(&ids, distinct, nulls.as_ref(), &source, |slot| {
                        indices[slot] as usize
                    })?
                }
                Mode::Values => {
                    let values = self.inner.finish(len, None)?;
                    self.pack(&values, nulls.as_ref())?
                }
            }
        } else {
            self.close_segment()?;
            let values = concat(&std::mem::take(&mut self.segments))?;
            self.pack(&values, nulls.as_ref())?
        };
        self.mode = Mode::Empty;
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
        // The slots without a validity (a required leaf under a null
        // struct) hold key 0, which must select a value: the inner family's
        // default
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
        // it takes; the other slots hold 0, and are null or (above) select
        // a value
        Ok(unsafe { self.keys.finish(nulls, values) })
    }

    /// The values of the dictionary of the batch.
    fn dict_len(&self) -> usize {
        self.dict.as_ref().map_or(0, |(d, _)| d.len)
    }

    /// The keys of `values`, one per slot, and the dictionary of the
    /// distinct values of the valid slots of `nulls`.
    fn pack(&mut self, values: &ArrayRef, nulls: Option<&NullBuffer>) -> Result<ArrayRef> {
        let (ids, distinct) = self.interner.values(&values.to_data())?;
        self.keys_of(&ids, distinct, nulls, values, |slot| slot)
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
                d.clear();
                d.intern_offsets(data.buffer::<i32>(0), buffer(1)?, &mut ids)?;
                d.len()
            }
            D::LargeUtf8 | D::LargeBinary => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.clear();
                d.intern_offsets(data.buffer::<i64>(0), buffer(1)?, &mut ids)?;
                d.len()
            }
            D::Utf8View | D::BinaryView => {
                let d = self.bytes.get_or_insert_with(ByteDictionary::new);
                d.clear();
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
                d.clear();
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
        match self.mode {
            Mode::Empty => Ok(()),
            Mode::Keys => self.keys.reserve(rows),
            Mode::Indices => super::chunk::reserve(&mut self.indices, rows),
            Mode::Values => self.inner.reserve(rows),
        }
    }

    fn dense<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        n: usize,
    ) -> Result<usize> {
        if let Values::Encoded(DictEncoded::Keys(ix)) = values {
            let dict = Arc::clone(&ix.dict);
            let mode = self.keys_mode(&dict);
            if !self.enter(mode, Some(&dict))? {
                return Ok(0);
            }
            match mode {
                Mode::Keys => self.keys.decode(ix, n)?,
                _ => ix
                    .indices
                    .decode_checked(n, dict.len as u32, &mut self.indices)?,
            }
            self.len += n;
            return Ok(n);
        }
        if !self.enter(Mode::Values, None)? {
            return Ok(0);
        }
        let taken = self.with_inner(values, |inner, v| inner.dense(v, page, n))?;
        self.len += taken;
        Ok(taken)
    }

    fn spaced<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        page: &PageCtx<'_>,
        slots: &Slots<'_>,
    ) -> Result<usize> {
        if let Values::Encoded(DictEncoded::Keys(ix)) = values {
            let dict = Arc::clone(&ix.dict);
            let mode = self.keys_mode(&dict);
            if !self.enter(mode, Some(&dict))? {
                return Ok(0);
            }
            let validity = slots.validity(slots.len)?;
            match mode {
                Mode::Keys => self.keys.decode_spaced(ix, &validity)?,
                _ => {
                    let start = self.indices.len();
                    let bound = dict.len as u32;
                    ix.indices
                        .decode_checked(validity.valid(), bound, &mut self.indices)?;
                    spread_in_place(&mut self.indices, start, &validity)?;
                }
            }
            self.len += slots.len;
            return Ok(slots.len);
        }
        if !self.enter(Mode::Values, None)? {
            return Ok(0);
        }
        let taken = self.with_inner(values, |inner, v| inner.spaced(v, page, slots))?;
        self.len += taken;
        Ok(taken)
    }

    fn nulls(&mut self, n: usize) -> Result<()> {
        match self.mode {
            Mode::Empty => self.nulls += n,
            Mode::Keys => self.keys.nulls(n)?,
            Mode::Indices => {
                super::chunk::reserve(&mut self.indices, n)?;
                self.indices.resize(self.indices.len() + n, 0);
            }
            Mode::Values => self.inner.nulls(n)?,
        }
        self.len += n;
        Ok(())
    }

    fn skip<'a>(
        &mut self,
        values: &mut Values<'a, Self::Encoded<'a>, Self::Other<'a>>,
        n: usize,
    ) -> Result<()> {
        if let Values::Encoded(DictEncoded::Keys(ix)) = values {
            return ix.indices.skip(n);
        }
        self.with_inner(values, |inner, v| inner.skip(v, n))
    }

    fn finish(&mut self, len: usize, nulls: Option<NullBuffer>) -> Result<ArrayRef> {
        self.finish_batch(len, nulls)
    }
}
