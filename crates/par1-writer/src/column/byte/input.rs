//! Borrowed access to the values of byte arrays, and the loops over runs
//! of valid values that plan, intern, PLAIN-encode and find the min / max of
//! them. Every loop takes a whole run, so there is no per-value dispatch.

use par1_format::errors::{ParquetError, Result};
use par1_ir::BitSlice;
use par1_ir::bit::BitChunks;
use par1_ir::column::Scalar;
use par1_ir::schema::IrType;

use super::super::bloom::ChunkHashes;
use super::super::dict_input::{KeyedLeafView, Remap};
pub(crate) use super::super::dictionary::Limits;
use crate::column::mask_window;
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
            IrType::Binary => Self::Binary,
            IrType::LargeBinary => Self::LargeBinary,
            IrType::Utf8View => Self::Utf8View,
            IrType::BinaryView => Self::BinaryView,
            _ => return None,
        })
    }
}

/// Calls `$body` with `$src` bound to `&dyn DeltaSource<'_>` for flat `$values`.
macro_rules! with_flat_source {
    ($values:expr, $src:ident => $body:expr) => {{
        use $crate::column::byte::delta::DeltaSource;
        use $crate::column::byte::input::{Offsets, Views};
        use $crate::column::input::invalid;
        use $crate::leaf::FlatLeafValues;
        let view = $values;
        let start = view.offset();
        let end = start + view.len();
        match view.values() {
            FlatLeafValues::Bytes32 { offsets, values } => {
                let s = Offsets::new(&offsets.as_slice()[start..=end], values.as_bytes());
                let $src: &dyn DeltaSource<'_> = &s;
                $body
            }
            FlatLeafValues::Bytes64 { offsets, values } => {
                let s = Offsets::new(&offsets.as_slice()[start..=end], values.as_bytes());
                let $src: &dyn DeltaSource<'_> = &s;
                $body
            }
            FlatLeafValues::ByteView { views, buffers } => {
                let buffers = par1_kernel::plain::bytes::ViewSlices::new(buffers);
                let s = Views::new(&views.as_slice()[start..end], &buffers);
                let $src: &dyn DeltaSource<'_> = &s;
                $body
            }
            _ => return Err(invalid("byte array")),
        }
    }};
}
pub(crate) use with_flat_source;

/// Calls `$body` with `$src` bound to `&dyn DeltaSource<'_>` for `$array`.
macro_rules! with_source {
    ($array:expr, $src:ident => $body:expr) => {{
        use $crate::column::byte::delta::DeltaSource;
        use $crate::column::byte::input::{Keyed, Offsets, PlainByteSource, Views, with_flat_source};
        use $crate::column::input::invalid;
        use $crate::leaf::FlatLeafValues;
        let array = $array;
        if let Some(keyed) = array.as_keyed() {
            let values = keyed.values;
            let start = values.offset();
            let end = start + values.len();
            match values.values() {
                FlatLeafValues::Bytes32 { offsets, values } => {
                    let s = Keyed::new(
                        keyed,
                        PlainByteSource::I32(Offsets::new(
                            &offsets.as_slice()[start..=end],
                            values.as_bytes(),
                        )),
                    );
                    let $src: &dyn DeltaSource<'_> = &s;
                    $body
                }
                FlatLeafValues::Bytes64 { offsets, values } => {
                    let s = Keyed::new(
                        keyed,
                        PlainByteSource::I64(Offsets::new(
                            &offsets.as_slice()[start..=end],
                            values.as_bytes(),
                        )),
                    );
                    let $src: &dyn DeltaSource<'_> = &s;
                    $body
                }
                FlatLeafValues::ByteView { views, buffers } => {
                    let buffers = par1_kernel::plain::bytes::ViewSlices::new(buffers);
                    let s = Keyed::new(
                        keyed,
                        PlainByteSource::Views(Views::new(&views.as_slice()[start..end], &buffers)),
                    );
                    let $src: &dyn DeltaSource<'_> = &s;
                    $body
                }
                _ => return Err(invalid("byte array")),
            }
        } else {
            let view = array.as_flat()?;
            with_flat_source!(view, $src => $body)
        }
    }};
}
pub(crate) use with_source;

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
}

impl<'a> ByteSource<'a> for Views<'a, '_> {
    fn validate(&self, len: usize, _nulls: Option<BitSlice<'_>>) -> Result<()> {
        let views = self
            .views
            .get(..len)
            .ok_or_else(|| ParquetError::general("byte views shorter than the array"))?;
        let valid = views.iter().all(|&v| {
            let len = Self::len_of(v);
            len <= MAX_INLINE || {
                let buffer = (v >> 64) as u32 as usize;
                let offset = (v >> 96) as u32 as usize;
                self.buffers
                    .get(buffer)
                    .is_some_and(|b| offset.checked_add(len).is_some_and(|end| end <= b.len()))
            }
        });

        if !valid {
            return Err(ParquetError::general("invalid byte view"));
        }

        Ok(())
    }

    #[inline]
    fn data_len(&self, start: usize, end: usize) -> usize {
        self.views[start..end]
            .iter()
            .map(|&v| Self::len_of(v))
            .sum()
    }

    fn fit(&self, start: usize, end: usize, budget: usize) -> usize {
        let mut total = 0;
        for (n, &v) in self.views[start..end].iter().enumerate() {
            total += Self::len_of(v) + LEN_PREFIX;
            if total > budget {
                return n;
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
        self.values
            .as_source()
            .validate(entries.len(), entries.validity())
    }

    fn data_len(&self, start: usize, end: usize) -> usize {
        let values = self.values.as_source();
        self.keys[start..end]
            .iter()
            .map(|&k| values.data_len(k as usize, k as usize + 1))
            .sum()
    }

    fn fit(&self, start: usize, end: usize, budget: usize) -> usize {
        let values = self.values.as_source();
        let mut total = 0;
        for (n, &k) in self.keys[start..end].iter().enumerate() {
            total += values.data_len(k as usize, k as usize + 1) + LEN_PREFIX;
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
        let mut run_bytes = src.data_len(offset + s, offset + end) + LEN_PREFIX * n;

        if run_bytes > budget {
            n = src.fit(offset + s, offset + end, budget);
            if n == 0 && limits.force_first && p.values == 0 {
                n = 1;
            }
            run_bytes = src.data_len(offset + s, offset + s + n) + LEN_PREFIX * n;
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
                let min_max = acc.map(|e| (e.min, e.max));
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
}
