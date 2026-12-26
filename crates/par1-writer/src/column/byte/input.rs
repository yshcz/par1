//! Borrowed access to the values of byte arrays, and the loops over runs
//! of valid values that plan, intern, PLAIN-encode and find the min / max of
//! them. Every loop takes a whole run, so there is no per-value dispatch.

use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::bit::BitChunks;
use par1_ir::column::Scalar;
use par1_ir::schema::{BinaryLayout, IrType};

use super::super::bloom::ChunkHashes;
use super::super::dict_input::{KeyedLeafView, Remap};
pub(crate) use super::super::dictionary::Limits;
use crate::column::input::mask_window;
use par1_kernel::dict::ByteDictionary;
use par1_kernel::plain::bytes::{
    self, check_array_offsets, encode_min_max, encode_pairs, encode_pairs_min_max, encode_views,
};
use par1_kernel::stats::{Extremes, MinMax};
use par1_kernel::validity::{prefix_with_values, valid_runs};

/// Bytes of the PLAIN length prefix of each value.
pub(crate) const LEN_PREFIX: usize = 4;

/// Types read by the byte array encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ByteKind {
    Utf8,
    LargeUtf8,
    Binary,
    LargeBinary,
    Utf8View,
    BinaryView,
}

impl ByteKind {
    pub(crate) fn of(data_type: &IrType) -> Option<Self> {
        Some(match data_type {
            IrType::Utf8 => Self::Utf8,
            IrType::LargeUtf8 => Self::LargeUtf8,
            IrType::Utf8View => Self::Utf8View,
            IrType::Binary
            | IrType::Geometry(BinaryLayout::Binary, _)
            | IrType::Geography(BinaryLayout::Binary, _) => Self::Binary,
            IrType::LargeBinary
            | IrType::Geometry(BinaryLayout::LargeBinary, _)
            | IrType::Geography(BinaryLayout::LargeBinary, _) => Self::LargeBinary,
            IrType::BinaryView
            | IrType::Geometry(BinaryLayout::BinaryView, _)
            | IrType::Geography(BinaryLayout::BinaryView, _) => Self::BinaryView,
            _ => return None,
        })
    }
}

/// The values of a byte array. Indices are rows of the array.
pub(crate) trait ByteSource<'a> {
    /// Checks that every value of an array of `len` rows with validity
    /// `nulls` lies within the array's buffers, and that every valid value
    /// fits a PLAIN length.
    fn validate(&self, len: usize, nulls: Option<BitSlice<'_>>) -> Result<()>;

    /// Total length of the values `start..end`.
    fn data_len(&self, start: usize, end: usize) -> usize;

    /// The largest `n <= end - start` for which the values `start..start + n`
    /// take at most `budget` bytes PLAIN-encoded.
    fn fit(&self, start: usize, end: usize, budget: usize) -> usize;

    fn value(&self, i: usize) -> &'a [u8];

    /// Interns the valid values of the rows `start..start + len`, appending their keys
    /// to `keys`. `nulls` is the array's validity if these rows have nulls.
    fn intern_valid(
        &self,
        dict: &mut ByteDictionary,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<()>;

    /// [`plan`]s the rows from `offset` within `limits`, and interns the
    /// valid values of the planned rows like [`Self::intern_valid`].
    fn plan_intern(
        &self,
        dict: &mut ByteDictionary,
        nulls: Option<BitSlice<'_>>,
        offset: usize,
        limits: Limits,
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<Planned>;

    /// Interns the values `entries`, rows of this source, appending their
    /// keys to `keys`.
    fn intern_entries(
        &self,
        dict: &mut ByteDictionary,
        entries: &[u32],
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<()>;

    /// Appends the PLAIN encoding of the valid values of the rows `start..start + len`
    /// to `out`, adding them to `acc` if given. `nulls` is the array's validity if these
    /// rows have nulls.
    fn encode_valid(
        &self,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        out: &mut Vec<u8>,
        acc: Option<&mut Option<Extremes<'a>>>,
        gather: &mut Gather,
    ) -> Result<()>;

    /// Inserts the valid values of the rows `start..start + len` into
    /// `hashes`. `nulls` is the array's validity if these rows have nulls.
    fn insert_valid(
        &self,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        hashes: &mut ChunkHashes,
    ) -> Result<()>;
}

#[inline(never)]
fn default_plan_intern(
    src: &dyn ByteSource<'_>,
    dict: &mut ByteDictionary,
    nulls: Option<BitSlice<'_>>,
    offset: usize,
    limits: Limits,
    keys: &mut Vec<u32>,
    gather: &mut Gather,
) -> Result<Planned> {
    let p = plan(src, nulls, offset, limits)?;
    if p.rows > 0 {
        let nulls = nulls.filter(|_| p.values < p.rows);
        src.intern_valid(dict, nulls, offset, p.rows, keys, gather)?;
    }
    Ok(p)
}

#[inline(never)]
fn default_insert_valid(
    src: &dyn ByteSource<'_>,
    nulls: Option<BitSlice<'_>>,
    start: usize,
    len: usize,
    hashes: &mut ChunkHashes,
) -> Result<()> {
    let rows =
        valid_runs(mask_window(nulls, start, len)?, len).flat_map(|(s, e)| start + s..start + e);
    hashes.insert_bytes(rows.map(|i| src.value(i)))
}

/// Buffers for the valid values of rows with nulls, so that kernels take them in one
/// call rather than one call per run of valid rows.
#[derive(Debug, Default)]
pub(crate) struct Gather {
    pub(super) pairs: Vec<[u32; 2]>,
    views: Vec<u128>,
    /// For dictionary arrays.
    pub(super) remap: Remap,
    entries: Vec<u32>,
}

/// Replaces the contents of `out` with `item(i)` for every valid row `start + i` of
/// the `len` rows at `start`.
///
/// Every row is written and the position advances by its validity bit, so the cost
/// does not depend on how the nulls are spread.
fn compact<T: Copy + Default>(
    nulls: BitSlice<'_>,
    start: usize,
    len: usize,
    out: &mut Vec<T>,
    item: impl Fn(usize) -> T,
) {
    out.clear();
    out.resize(len, T::default());
    let chunks = BitChunks::new(nulls.bytes(), nulls.offset() + start, len);
    let words = chunks.iter().map(|w| (w, 64));
    let last = (chunks.remainder_bits(), chunks.remainder_len());
    let (mut k, mut row) = (0, 0);

    for (w, n) in words.chain(std::iter::once(last)) {
        if w != 0 {
            for j in 0..n {
                // `k` counts the valid rows before `row + j`, so `k < len`
                out[k] = item(row + j);
                k += ((w >> j) & 1) as usize;
            }
        }

        row += n;
    }

    out.truncate(k);
}

/// Adds `value` to `acc`.
fn add<'a>(acc: &mut Option<Extremes<'a>>, value: &'a [u8]) {
    match acc {
        None => *acc = Some(Extremes::new(value)),
        Some(e) => e.push(value),
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Offsets<'a, O> {
    pub(super) offsets: &'a [O],
    pub(super) data: &'a [u8],
}

impl<'a, O: par1_ir::Offset> Offsets<'a, O> {
    pub(crate) fn new(offsets: &'a [O], data: &'a [u8]) -> Self {
        Self { offsets, data }
    }

    #[inline(always)]
    fn at(&self, i: usize) -> usize {
        self.offsets[i].as_usize()
    }
}

impl<'a, O: par1_ir::Offset> ByteSource<'a> for Offsets<'a, O> {
    fn validate(&self, len: usize, nulls: Option<BitSlice<'_>>) -> Result<()> {
        let offsets = self
            .offsets
            .get(..len + 1)
            .ok_or_else(|| ParquetError::general("byte array offsets shorter than the array"))?;
        check_array_offsets(offsets, self.data, mask_window(nulls, 0, len)?)
    }

    #[inline]
    fn data_len(&self, start: usize, end: usize) -> usize {
        self.at(end) - self.at(start)
    }

    fn fit(&self, start: usize, end: usize, budget: usize) -> usize {
        let base = self.at(start);
        let cost = |n: usize| self.at(start + n) - base + LEN_PREFIX * n;
        let (mut lo, mut hi) = (0, end - start);

        if cost(hi) <= budget {
            return hi;
        }

        // cost(lo) <= budget < cost(hi)
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;

            if cost(mid) <= budget {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        lo
    }

    #[inline]
    fn value(&self, i: usize) -> &'a [u8] {
        &self.data[self.at(i)..self.at(i + 1)]
    }

    fn intern_valid(
        &self,
        dict: &mut ByteDictionary,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<()> {
        let Some(nulls) = nulls else {
            return dict.intern_offsets(&self.offsets[start..=start + len], self.data, keys);
        };

        match self.gather_pairs(nulls, start, len, &mut gather.pairs) {
            Some(base) => dict.intern_pairs(&gather.pairs, &self.data[base..], keys),
            None => {
                for (s, e) in valid_runs(mask_window(Some(nulls), start, len)?, len) {
                    let window = &self.offsets[start + s..=start + e];
                    dict.intern_offsets(window, self.data, keys)?;
                }
                Ok(())
            }
        }
    }

    fn intern_entries(
        &self,
        dict: &mut ByteDictionary,
        entries: &[u32],
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<()> {
        if self.data.len() > u32::MAX as usize {
            return entries.iter().try_for_each(|&k| {
                let k = k as usize;
                dict.intern_offsets(&self.offsets[k..=k + 1], self.data, keys)
            });
        }

        gather.pairs.clear();
        gather.pairs.extend(entries.iter().map(|&k| {
            let k = k as usize;
            [self.at(k) as u32, self.at(k + 1) as u32]
        }));
        dict.intern_pairs(&gather.pairs, self.data, keys)
    }

    fn encode_valid(
        &self,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        out: &mut Vec<u8>,
        mut acc: Option<&mut Option<Extremes<'a>>>,
        gather: &mut Gather,
    ) -> Result<()> {
        let stats = acc.is_some();
        let mut add_min_max = |data: &'a [u8], m: Option<MinMax>| {
            if let (Some(acc), Some(m)) = (acc.as_deref_mut(), m) {
                add(acc, &data[m.min.0..m.min.1]);
                add(acc, &data[m.max.0..m.max.1]);
            }
        };

        let window = |s: usize, e: usize| &self.offsets[start + s..=start + e];
        let (data, pairs) = match nulls {
            None => (self.data, None),
            Some(nulls) => match self.gather_pairs(nulls, start, len, &mut gather.pairs) {
                Some(base) => (&self.data[base..], Some(gather.pairs.as_slice())),
                None => {
                    for (s, e) in valid_runs(mask_window(Some(nulls), start, len)?, len) {
                        if stats {
                            add_min_max(self.data, encode_min_max(window(s, e), self.data, out)?);
                        } else {
                            bytes::encode(window(s, e), self.data, out)?;
                        }
                    }

                    return Ok(());
                }
            },
        };

        let m = match (pairs, stats) {
            (None, false) => bytes::encode(window(0, len), data, out).map(|()| None)?,
            (None, true) => encode_min_max(window(0, len), data, out)?,
            (Some(p), false) => encode_pairs(p, data, out).map(|()| None)?,
            (Some(p), true) => encode_pairs_min_max(p, data, out)?,
        };

        add_min_max(data, m);

        Ok(())
    }

    fn plan_intern(
        &self,
        dict: &mut ByteDictionary,
        nulls: Option<BitSlice<'_>>,
        offset: usize,
        limits: Limits,
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<Planned> {
        default_plan_intern(self, dict, nulls, offset, limits, keys, gather)
    }

    fn insert_valid(
        &self,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        hashes: &mut ChunkHashes,
    ) -> Result<()> {
        default_insert_valid(self, nulls, start, len, hashes)
    }
}

impl<O: par1_ir::Offset> Offsets<'_, O> {
    /// Collects the ranges of the valid values of the rows `start..start + len`
    /// relative to the start of the first row, returning that start, or `None` if
    /// they do not fit `u32`.
    pub(super) fn gather_pairs(
        &self,
        nulls: BitSlice<'_>,
        start: usize,
        len: usize,
        pairs: &mut Vec<[u32; 2]>,
    ) -> Option<usize> {
        let base = self.at(start);
        if self.at(start + len).checked_sub(base)? > u32::MAX as usize {
            return None;
        }
        let offsets = &self.offsets[start..=start + len];
        let at = |i: usize| offsets[i].as_usize().wrapping_sub(base) as u32;
        compact(nulls, start, len, pairs, |i| [at(i), at(i + 1)]);
        Some(base)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Views<'data, 'table> {
    pub(super) views: &'data [u128],
    /// `views` as bytes, where inline values live.
    view_bytes: &'data [u8],
    buffers: &'table [&'data [u8]],
}

/// Values up to this many bytes are stored in the view.
const MAX_INLINE: usize = 12;

impl<'data, 'table> Views<'data, 'table> {
    pub(crate) fn new(views: &'data [u128], buffers: &'table [&'data [u8]]) -> Self {
        Self {
            views,
            view_bytes: Scalar::as_bytes(views),
            buffers,
        }
    }

    #[inline(always)]
    fn len_of(view: u128) -> usize {
        view as u32 as usize
    }

    #[inline(always)]
    fn is_valid_view(&self, view: u128) -> bool {
        let len = Self::len_of(view);
        len <= MAX_INLINE || {
            let buffer = (view >> 64) as u32 as usize;
            let offset = (view >> 96) as u32 as usize;
            self.buffers
                .get(buffer)
                .is_some_and(|b| offset.checked_add(len).is_some_and(|end| end <= b.len()))
        }
    }

    /// Validates only the view entries referenced by non-null rows of `keyed`.
    #[cold]
    #[inline(never)]
    pub(super) fn validate_referenced(&self, keyed: KeyedLeafView<'_>) -> Result<()> {
        let keys = keyed.keys;
        let len = keys.len();
        if keyed.nulls.is_some_and(|mask| mask.len() != len) {
            return Err(ParquetError::invalid_input(
                "validity length does not match dictionary keys",
            ));
        }
        let check_key = |&k: &u32| {
            self.views
                .get(k as usize)
                .is_some_and(|&v| self.is_valid_view(v))
        };
        let valid = match mask_window(keyed.nulls, 0, len)? {
            None => keys.iter().all(check_key),
            Some(mask) => {
                valid_runs(Some(mask), len).all(|(s, e)| keys[s..e].iter().all(check_key))
            }
        };
        if !valid {
            return Err(ParquetError::general("invalid byte view"));
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn validate_nullable(&self, views: &[u128], len: usize, nulls: BitSlice<'_>) -> Result<()> {
        let valid = match mask_window(Some(nulls), 0, len)? {
            None => false,
            Some(mask) => valid_runs(Some(mask), len)
                .all(|(s, e)| views[s..e].iter().all(|&v| self.is_valid_view(v))),
        };
        if !valid {
            return Err(ParquetError::general("invalid byte view"));
        }
        Ok(())
    }
}

impl<'a> ByteSource<'a> for Views<'a, '_> {
    fn validate(&self, len: usize, nulls: Option<BitSlice<'_>>) -> Result<()> {
        let views = self
            .views
            .get(..len)
            .ok_or_else(|| ParquetError::general("byte views shorter than the array"))?;
        if nulls.is_some_and(|mask| mask.len() != len) {
            return Err(ParquetError::invalid_input(
                "validity length does not match byte views",
            ));
        }
        // Standard Arrow/Parquet byte-view arrays zero NULL slots (`len == 0`),
        // so one linear scan validates both non-null and normal nullable inputs
        // without splitting on null runs. Only fall back to valid-run filtering
        // if an entry fails and a validity bitmap is present.
        if views.iter().all(|&v| self.is_valid_view(v)) {
            return Ok(());
        }
        if let Some(mask) = nulls {
            return self.validate_nullable(views, len, mask);
        }
        Err(ParquetError::general("invalid byte view"))
    }

    #[inline]
    fn data_len(&self, start: usize, end: usize) -> usize {
        let slice = &self.views[start..end];
        if cfg!(target_pointer_width = "64") && u32::try_from(slice.len()).is_ok() {
            // Each view length fits in `u32`, so summing up to `u32::MAX`
            // entries in a 64-bit `usize` cannot overflow and stays
            // auto-vectorizable on SSE2.
            slice.iter().map(|&v| Self::len_of(v)).sum()
        } else {
            slice
                .iter()
                .fold(0usize, |acc, &v| acc.saturating_add(Self::len_of(v)))
        }
    }

    fn fit(&self, start: usize, end: usize, budget: usize) -> usize {
        let slice = &self.views[start..end];
        let max_step = (u32::MAX as usize).saturating_add(LEN_PREFIX);
        let mut total = 0usize;
        if cfg!(target_pointer_width = "64") && budget <= usize::MAX - max_step {
            for (n, &v) in slice.iter().enumerate() {
                total += Self::len_of(v) + LEN_PREFIX;
                if total > budget {
                    return n;
                }
            }
        } else {
            for (n, &v) in slice.iter().enumerate() {
                total = total.saturating_add(Self::len_of(v).saturating_add(LEN_PREFIX));
                if total > budget {
                    return n;
                }
            }
        }

        end - start
    }

    #[inline]
    fn value(&self, i: usize) -> &'a [u8] {
        let view = self.views[i];
        let len = Self::len_of(view);

        if len <= MAX_INLINE {
            &self.view_bytes[16 * i + 4..16 * i + 4 + len]
        } else {
            let buffer = (view >> 64) as u32 as usize;
            let offset = (view >> 96) as u32 as usize;
            &self.buffers[buffer][offset..offset + len]
        }
    }

    fn intern_valid(
        &self,
        dict: &mut ByteDictionary,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<()> {
        let views = match nulls {
            None => &self.views[start..start + len],
            Some(nulls) => {
                let views = &self.views[start..start + len];
                compact(nulls, start, len, &mut gather.views, |i| views[i]);
                &gather.views
            }
        };

        dict.intern_view_slices(views, self.buffers, keys)
    }

    fn intern_entries(
        &self,
        dict: &mut ByteDictionary,
        entries: &[u32],
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<()> {
        gather.views.clear();
        gather
            .views
            .extend(entries.iter().map(|&k| self.views[k as usize]));
        dict.intern_view_slices(&gather.views, self.buffers, keys)
    }

    fn encode_valid(
        &self,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        out: &mut Vec<u8>,
        mut acc: Option<&mut Option<Extremes<'a>>>,
        _gather: &mut Gather,
    ) -> Result<()> {
        for (s, e) in valid_runs(mask_window(nulls, start, len)?, len) {
            let (s, e) = (start + s, start + e);
            encode_views(
                &self.views[s..e],
                &self.view_bytes[16 * s..16 * e],
                self.buffers,
                out,
                acc.as_deref_mut(),
            );
        }

        Ok(())
    }

    fn plan_intern(
        &self,
        dict: &mut ByteDictionary,
        nulls: Option<BitSlice<'_>>,
        offset: usize,
        limits: Limits,
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<Planned> {
        default_plan_intern(self, dict, nulls, offset, limits, keys, gather)
    }

    fn insert_valid(
        &self,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        hashes: &mut ChunkHashes,
    ) -> Result<()> {
        default_insert_valid(self, nulls, start, len, hashes)
    }
}

/// [`ByteSource::encode_valid`] one value at a time, for values that are not
/// in one buffer.
#[inline(never)]
fn encode_each<'a>(
    src: &dyn ByteSource<'a>,
    nulls: Option<BitSlice<'_>>,
    start: usize,
    len: usize,
    out: &mut Vec<u8>,
    mut acc: Option<&mut Option<Extremes<'a>>>,
) -> Result<()> {
    for (s, e) in valid_runs(mask_window(nulls, start, len)?, len) {
        let (s, e) = (start + s, start + e);
        out.reserve(src.data_len(s, e) + LEN_PREFIX * (e - s));

        for i in s..e {
            let v = src.value(i);
            out.extend_from_slice(&(v.len() as u32).to_le_bytes());
            out.extend_from_slice(v);
        }

        if let Some(acc) = acc.as_deref_mut() {
            let first = acc.get_or_insert_with(|| Extremes::new(src.value(s)));
            let mut ext = *first;
            for i in s..e {
                ext.push(src.value(i));
            }

            *first = ext;
        }
    }
    Ok(())
}

/// Borrowed non-dictionary byte source carried by [`Keyed`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum PlainByteSource<'data, 'table> {
    I32(Offsets<'data, i32>),
    I64(Offsets<'data, i64>),
    Views(Views<'data, 'table>),
}

impl<'a> PlainByteSource<'a, '_> {
    #[inline]
    fn as_source(&self) -> &dyn ByteSource<'a> {
        match self {
            Self::I32(s) => s,
            Self::I64(s) => s,
            Self::Views(s) => s,
        }
    }
}

/// The values of a dictionary array (see dictionary input):
/// the entries of `values` that its keys refer to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Keyed<'data, 'table> {
    array: KeyedLeafView<'data>,
    keys: &'data [u32],
    values: PlainByteSource<'data, 'table>,
}

impl<'data, 'table> Keyed<'data, 'table> {
    pub(crate) fn new(array: KeyedLeafView<'data>, values: PlainByteSource<'data, 'table>) -> Self {
        Self {
            array,
            keys: array.keys,
            values,
        }
    }
}

impl<'a> ByteSource<'a> for Keyed<'a, '_> {
    /// The keys were checked when the leaf was made; the entries are.
    fn validate(&self, _len: usize, _nulls: Option<BitSlice<'_>>) -> Result<()> {
        let entries = self.array.values;
        let result = self
            .values
            .as_source()
            .validate(entries.len(), entries.validity());
        if result.is_err()
            && let PlainByteSource::Views(views) = self.values
        {
            return views.validate_referenced(self.array);
        }
        result
    }

    fn data_len(&self, start: usize, end: usize) -> usize {
        let keys = &self.keys[start..end];
        match &self.values {
            PlainByteSource::I32(s)
                if cfg!(target_pointer_width = "64") && u32::try_from(keys.len()).is_ok() =>
            {
                keys.iter()
                    .map(|&k| s.data_len(k as usize, k as usize + 1))
                    .sum()
            }
            PlainByteSource::Views(s)
                if cfg!(target_pointer_width = "64") && u32::try_from(keys.len()).is_ok() =>
            {
                keys.iter()
                    .map(|&k| Views::len_of(s.views[k as usize]))
                    .sum()
            }
            other => {
                let values = other.as_source();
                keys.iter().fold(0usize, |acc, &k| {
                    acc.saturating_add(values.data_len(k as usize, k as usize + 1))
                })
            }
        }
    }

    fn fit(&self, start: usize, end: usize, budget: usize) -> usize {
        let keys = &self.keys[start..end];
        let max_step = (u32::MAX as usize).saturating_add(LEN_PREFIX);
        if cfg!(target_pointer_width = "64") && budget <= usize::MAX - max_step {
            match &self.values {
                PlainByteSource::I32(s) => {
                    let mut total = 0usize;
                    for (n, &k) in keys.iter().enumerate() {
                        total += s.data_len(k as usize, k as usize + 1) + LEN_PREFIX;
                        if total > budget {
                            return n;
                        }
                    }
                    return end - start;
                }
                PlainByteSource::Views(s) => {
                    let mut total = 0usize;
                    for (n, &k) in keys.iter().enumerate() {
                        total += Views::len_of(s.views[k as usize]) + LEN_PREFIX;
                        if total > budget {
                            return n;
                        }
                    }
                    return end - start;
                }
                PlainByteSource::I64(_) => {}
            }
        }
        let values = self.values.as_source();
        let mut total = 0usize;
        for (n, &k) in keys.iter().enumerate() {
            total = total.saturating_add(
                values
                    .data_len(k as usize, k as usize + 1)
                    .saturating_add(LEN_PREFIX),
            );
            if total > budget {
                return n;
            }
        }

        end - start
    }

    #[inline]
    fn value(&self, i: usize) -> &'a [u8] {
        let k = self.keys[i] as usize;
        match &self.values {
            PlainByteSource::I32(s) => s.value(k),
            PlainByteSource::I64(s) => s.value(k),
            PlainByteSource::Views(s) => s.value(k),
        }
    }

    /// Interns each entry once, when a row first refers to it, and maps the
    /// keys through [`Remap`].
    fn intern_valid(
        &self,
        dict: &mut ByteDictionary,
        _nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<()> {
        let mut remap = std::mem::take(&mut gather.remap);
        let values = self.values;
        let result = remap.map(self.array, start, len, keys, |entries, out| {
            values
                .as_source()
                .intern_entries(dict, entries, out, gather)
        });

        gather.remap = remap;
        result
    }

    /// Counts the bytes of the rows in the pass that maps their keys, unless
    /// they do not fit `limits.bytes`.
    fn plan_intern(
        &self,
        dict: &mut ByteDictionary,
        nulls: Option<BitSlice<'_>>,
        offset: usize,
        limits: Limits,
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<Planned> {
        let (rows, values) = prefix_with_values(
            mask_window(nulls, offset, limits.rows)?,
            limits.rows,
            limits.values,
        );
        let budget = limits.bytes.checked_sub(LEN_PREFIX * values);

        if rows > 0
            && let Some(budget) = budget
        {
            let mut remap = std::mem::take(&mut gather.remap);
            let entries = self.values;
            let entry_len = |i: usize| {
                entries
                    .as_source()
                    .data_len(i, i + 1)
                    .min(u32::MAX as usize) as u32
            };
            let result = remap.map_within(
                self.array,
                offset,
                rows,
                budget,
                entry_len,
                keys,
                |e, out| entries.as_source().intern_entries(dict, e, out, gather),
            );

            gather.remap = remap;

            if let Some(data) = result? {
                let bytes = data + LEN_PREFIX * values;
                return Ok(Planned {
                    rows,
                    values,
                    bytes,
                });
            }
        }

        let p = plan(self, nulls, offset, limits)?;

        if p.rows > 0 {
            self.intern_valid(dict, None, offset, p.rows, keys, gather)?;
        }

        Ok(p)
    }

    fn intern_entries(
        &self,
        dict: &mut ByteDictionary,
        entries: &[u32],
        keys: &mut Vec<u32>,
        gather: &mut Gather,
    ) -> Result<()> {
        let mut mapped = std::mem::take(&mut gather.entries);
        mapped.clear();
        mapped.extend(entries.iter().map(|&k| self.keys[k as usize]));
        let result = self
            .values
            .as_source()
            .intern_entries(dict, &mapped, keys, gather);
        gather.entries = mapped;
        result
    }

    fn encode_valid(
        &self,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        out: &mut Vec<u8>,
        acc: Option<&mut Option<Extremes<'a>>>,
        _gather: &mut Gather,
    ) -> Result<()> {
        encode_each(self, nulls, start, len, out, acc)
    }

    fn insert_valid(
        &self,
        nulls: Option<BitSlice<'_>>,
        start: usize,
        len: usize,
        hashes: &mut ChunkHashes,
    ) -> Result<()> {
        default_insert_valid(self, nulls, start, len, hashes)
    }
}

/// The longest prefix of some rows within [`Limits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Planned {
    pub(crate) rows: usize,
    pub(crate) values: usize,
    pub(crate) bytes: usize,
}

/// Plans the longest prefix of the rows `offset..offset + limits.rows` of
/// `src` that fits `limits`. Null rows cost nothing, so a prefix that ends
/// before a value that does not fit includes the nulls in front of it.
#[inline(never)]
pub(crate) fn plan(
    src: &dyn ByteSource<'_>,
    nulls: Option<BitSlice<'_>>,
    offset: usize,
    limits: Limits,
) -> Result<Planned> {
    let mut p = Planned {
        rows: limits.rows,
        values: 0,
        bytes: 0,
    };

    for (s, e) in valid_runs(mask_window(nulls, offset, limits.rows)?, limits.rows) {
        let allowed = limits.values - p.values;

        if allowed == 0 {
            p.rows = s;
            return Ok(p);
        }

        let end = e.min(s.saturating_add(allowed));
        let budget = limits.bytes.saturating_sub(p.bytes);
        let mut n = end - s;
        let mut run_bytes = src
            .data_len(offset + s, offset + end)
            .saturating_add(LEN_PREFIX.saturating_mul(n));

        if run_bytes > budget {
            n = src.fit(offset + s, offset + end, budget);
            if n == 0 && limits.force_first && p.values == 0 {
                n = 1;
            }
            run_bytes = src
                .data_len(offset + s, offset + s + n)
                .saturating_add(LEN_PREFIX.saturating_mul(n));
        }

        p.values += n;
        p.bytes += run_bytes;

        if s + n < e {
            p.rows = s + n;
            return Ok(p);
        }
    }

    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{Array, BinaryArray, StringArray, StringViewArray};
    use rand::prelude::*;

    fn mask(array: &dyn Array) -> Option<BitSlice<'_>> {
        array.nulls().filter(|n| n.null_count() != 0).map(|n| {
            BitSlice::try_new(n.validity(), n.offset(), n.len())
                .unwrap()
                .verify()
        })
    }

    fn view_buffers(views: &StringViewArray) -> Vec<&[u8]> {
        views.data_buffers().iter().map(|b| b.as_slice()).collect()
    }

    /// Reference planner: one value at a time.
    fn reference(lens: &[Option<usize>], limits: Limits) -> Planned {
        let mut p = Planned {
            rows: 0,
            values: 0,
            bytes: 0,
        };

        for len in &lens[..limits.rows] {
            if let Some(len) = len {
                let cost = len + LEN_PREFIX;
                let fits = p.bytes + cost <= limits.bytes || (limits.force_first && p.values == 0);

                if p.values == limits.values || !fits {
                    return p;
                }

                p.values += 1;
                p.bytes += cost;
            }

            p.rows += 1;
        }

        p
    }

    #[test]
    fn valid_values_are_gathered_in_order() {
        let mut rng = StdRng::seed_from_u64(8);
        let mut gather = Gather::default();
        for _ in 0..500 {
            let n = rng.random_range(0..300);
            let density = [0.0, 0.1, 0.5, 0.97, 1.0][rng.random_range(0..5)];
            let values: Vec<Option<String>> = (0..n)
                .map(|i| (!rng.random_bool(density)).then(|| format!("v{}", i * 7 % 23)))
                .collect();

            let array = StringArray::from(values.clone());
            let views = StringViewArray::from(values.clone());
            let start = rng.random_range(0..=n);
            let len = rng.random_range(0..=n - start);

            // Sliced, so that the validity starts mid-byte
            let (array, views) = (array.slice(start, len), views.slice(start, len));
            let expected: Vec<&str> = values[start..start + len]
                .iter()
                .flatten()
                .map(String::as_str)
                .collect();

            let nulls = mask(&array);

            let src = Offsets::new(array.value_offsets(), array.value_data());
            let mut dict = ByteDictionary::new();
            let mut keys = Vec::new();
            src.intern_valid(&mut dict, nulls, 0, len, &mut keys, &mut gather)
                .unwrap();
            let interned: Vec<&[u8]> = keys.iter().map(|&k| dict.value(k)).collect();
            assert_eq!(
                interned,
                expected.iter().map(|v| v.as_bytes()).collect::<Vec<_>>()
            );

            let mut view_dict = ByteDictionary::new();
            let mut view_keys = Vec::new();
            let buffers = view_buffers(&views);
            let vsrc = Views::new(views.views(), &buffers);
            vsrc.intern_valid(
                &mut view_dict,
                mask(&views),
                0,
                len,
                &mut view_keys,
                &mut gather,
            )
            .unwrap();
            assert_eq!(view_keys, keys);

            for stats in [false, true] {
                let mut out = Vec::new();
                let mut acc = None;
                src.encode_valid(
                    nulls,
                    0,
                    len,
                    &mut out,
                    stats.then_some(&mut acc),
                    &mut gather,
                )
                .unwrap();
                let mut plain = Vec::new();
                for v in &expected {
                    plain.extend_from_slice(&(v.len() as u32).to_le_bytes());
                    plain.extend_from_slice(v.as_bytes());
                }

                assert_eq!(out, plain);
                let min_max = acc.map(|e| (e.min(), e.max()));
                let want = expected.iter().min().zip(expected.iter().max());

                if stats {
                    assert_eq!(min_max, want.map(|(a, b)| (a.as_bytes(), b.as_bytes())));
                }
            }
        }
    }

    #[test]
    fn plan_matches_reference() {
        let mut rng = StdRng::seed_from_u64(3);
        for _ in 0..3000 {
            let n = rng.random_range(0..60);
            let null_density = [0.0, 0.3, 0.9][rng.random_range(0..3)];
            let lens: Vec<Option<usize>> = (0..n)
                .map(|_| (!rng.random_bool(null_density)).then(|| rng.random_range(0..30)))
                .collect();

            let values: Vec<Option<Vec<u8>>> =
                lens.iter().map(|l| l.map(|l| vec![b'x'; l])).collect();
            let array = BinaryArray::from_iter(values.iter().map(|v| v.as_deref()));
            let views = StringViewArray::from_iter(
                values
                    .iter()
                    .map(|v| v.as_ref().map(|v| String::from_utf8(v.clone()).unwrap())),
            );

            let offset = rng.random_range(0..=n);
            let limits = Limits {
                rows: rng.random_range(0..=n - offset),
                values: rng.random_range(0..40),
                bytes: rng.random_range(0..300),
                force_first: rng.random_bool(0.5),
            };

            let expected = reference(&lens[offset..], limits);
            let src = Offsets::new(array.value_offsets(), array.value_data());
            assert_eq!(plan(&src, mask(&array), offset, limits).unwrap(), expected);
            let buffers = view_buffers(&views);
            let src = Views::new(views.views(), &buffers);
            assert_eq!(plan(&src, mask(&views), offset, limits).unwrap(), expected);
        }
    }

    #[test]
    fn views_validate_and_size_skip_null_slots_and_reject_invalid_valid_slots() {
        let pack_view = |len: u32, prefix: [u8; 4], buf: u32, off: u32| -> u128 {
            let mut raw = [0u8; 16];
            raw[0..4].copy_from_slice(&len.to_le_bytes());
            raw[4..8].copy_from_slice(&prefix);
            raw[8..12].copy_from_slice(&buf.to_le_bytes());
            raw[12..16].copy_from_slice(&off.to_le_bytes());
            u128::from_le_bytes(raw)
        };
        let ok_inline = pack_view(2, [b'o', b'k', 0, 0], 0, 0);
        let oob_buf = pack_view(20, [0; 4], 99, 0);
        let all_ff = u128::MAX;
        let long_buf = b"0123456789abcdef_long";
        let valid_long = pack_view(long_buf.len() as u32, *b"0123", 0, 0);
        let oob_offset = pack_view(20, [0; 4], 0, 10);

        let views = [ok_inline, oob_buf, valid_long, all_ff, oob_offset];
        let bufs = [long_buf.as_slice()];
        let src = Views::new(&views, &bufs);

        // Null mask marks slots 1, 3, 4 as NULL (bits 0 and 2 valid -> 0b00101).
        let valid_bits = [0b0000_0101u8];
        let nulls = BitSlice::try_new(&valid_bits, 0, 5).unwrap();
        assert!(src.validate(5, Some(nulls)).is_ok());

        // Non-null (None or all-valid mask) rejects the garbage slots.
        assert!(src.validate(5, None).is_err());
        let all_valid_bits = [0b0001_1111u8];
        let all_valid = BitSlice::try_new(&all_valid_bits, 0, 5).unwrap();
        assert!(src.validate(5, Some(all_valid)).is_err());

        // Making any single garbage slot valid fails validation.
        for bad_bit in [1usize, 3, 4] {
            let bits = [0b0000_0101u8 | (1u8 << bad_bit)];
            let mask = BitSlice::try_new(&bits, 0, 5).unwrap();
            assert!(
                src.validate(5, Some(mask)).is_err(),
                "slot {bad_bit} should fail when non-null"
            );
        }

        // Mismatched validity length returns an error.
        let short_mask = BitSlice::try_new(&valid_bits, 0, 4).unwrap();
        assert!(src.validate(5, Some(short_mask)).is_err());

        // Planning across NULL slots with u32::MAX garbage lengths ignores NULL slots
        // and sizes only the valid values ("ok" = 2B, long_buf = 21B).
        let planned = plan(
            &src,
            Some(nulls),
            0,
            Limits {
                rows: 5,
                values: 5,
                bytes: 100,
                force_first: true,
            },
        )
        .unwrap();
        assert_eq!(
            planned,
            Planned {
                rows: 5,
                values: 2,
                bytes: (2 + LEN_PREFIX) + (long_buf.len() + LEN_PREFIX),
            }
        );

        // Tight budget splits cleanly before the second valid value.
        let split = plan(
            &src,
            Some(nulls),
            0,
            Limits {
                rows: 5,
                values: 5,
                bytes: 2 + LEN_PREFIX,
                force_first: true,
            },
        )
        .unwrap();
        assert_eq!(
            split,
            Planned {
                rows: 2,
                values: 1,
                bytes: 2 + LEN_PREFIX,
            }
        );

        // Direct data_len / fit saturate instead of overflowing on u32::MAX lengths.
        assert_eq!(src.data_len(3, 4), u32::MAX as usize);
        assert_eq!(src.fit(3, 4, 16), 0);
    }
}
