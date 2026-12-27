//! Byte array columns: dictionary encoding, falling back to PLAIN,
//! `DELTA_LENGTH_BYTE_ARRAY` or `DELTA_BYTE_ARRAY` (see [`Fallback`]) when
//! the dictionary grows past its page limit or does not pay off, as
//! [`Dictionary`] decides.

mod delta;
pub(crate) mod input;
pub(crate) mod stats;

use std::fmt;
use std::ops::Range;

use par1_format::errors::Result;
use par1_format::geospatial::GeospatialStatistics;
use par1_format::schema::ColumnDescriptor;
use par1_format::statistics::Statistics;
use par1_format::types::{ConvertedType, LogicalType, SortOrder};
use par1_ir::BitSlice;

use super::Segment;
use super::bloom::{ChunkHashes, ChunkSummary};
use super::dict_input::Cached;
use super::dictionary::{AbandonPolicy, Dictionary};
use super::input::{mask_window, validity};
use super::lifecycle::{DictFallbackBackend, DictFallbackEncoder, DictTaken};
use super::values::{PageStats, Step, ValuesPage, mark_seen_keys};
use crate::geospatial::GeoStats;
use crate::leaf::LeafColumnData;
use crate::options::{StatisticsLevel, WriteOptions};
use crate::stats::{IndexOrder, bytes_greater};
use delta::{DeltaSource, Fallback, with_flat_source, with_source};
use input::{Gather, LEN_PREFIX, Limits, plan};
use par1_kernel::dict::ByteDictionary;
use par1_kernel::plain::bytes::PLAIN_SLACK;
use par1_kernel::stats::{Extremes, prefix_key};
use par1_kernel::validity::valid_runs;
use stats::{ByteMinMax, Order, Truncation, truncate_max, truncate_min, truncated_statistics};

/// Probe length that signals colliding input, abandoning the dictionary.
const MAX_PROBE_LEN: usize = 16;

/// Length of untruncated page statistics values that page header space is
/// reserved for; longer ones take a slower path.
const UNTRUNCATED_STATISTICS_GUESS: usize = 64;

/// The most page header space reserved for a statistics value, however long
/// the truncation length.
const MAX_RESERVED_STATISTICS_LEN: usize = 1 << 16;

#[derive(Debug, Clone, Copy)]
struct Config {
    page_bytes: usize,
    statistics: StatisticsLevel,
    /// Whether min/max statistics are permitted (`statistics != None` and
    /// `descr.sort_order() != SortOrder::UNDEFINED`).
    min_max: bool,
    header_statistics: bool,
    truncation: Truncation,
}

/// Byte-array backend plugged into [`DictFallbackEncoder`].
pub(crate) struct ByteArrayBackend {
    config: Config,
    page_values: usize,
    /// PLAIN-encoded bytes of the page's values.
    page_bytes: usize,
    /// What page statistics of dictionary-encoded pages keep between pages.
    extrema: KeyExtrema,
    chunk_min_max: ByteMinMax,
    /// Optional chunk-level geospatial statistics accumulator.
    geo_stats: Option<GeoStats>,
    /// Number of dictionary entries already observed by `geo_stats`.
    dict_geo_seen: usize,
    gather: Gather,
    /// The input dictionary whose entries [`DictFallbackBackend::check_array`] checked last.
    checked_entries: Cached,
}

/// Encoder of the values of a `BYTE_ARRAY` column.
pub(crate) type ByteArrayEncoder = DictFallbackEncoder<ByteArrayBackend>;

impl DictFallbackEncoder<ByteArrayBackend> {
    pub(crate) fn try_new(descr: &ColumnDescriptor, props: &WriteOptions) -> Result<Self> {
        let path = descr.path();
        let statistics = props.column_statistics(path);
        let min_max =
            statistics != StatisticsLevel::None && descr.sort_order() != SortOrder::UNDEFINED;
        let utf8 = descr.logical_type() == Some(&LogicalType::String)
            || descr.converted_type() == Some(ConvertedType::UTF8);
        let config = Config {
            page_bytes: props.column_data_page_bytes(path),
            statistics,
            min_max,
            header_statistics: min_max
                && statistics == StatisticsLevel::Page
                && props.column_page_header_statistics(path),
            truncation: Truncation {
                utf8,
                statistics: props.statistics_truncate_length(),
                column_index: props.column_index_truncate_length(),
            },
        };
        let geo_stats = if statistics != StatisticsLevel::None
            && matches!(
                descr.logical_type(),
                Some(LogicalType::Geometry(_) | LogicalType::Geography(_))
            ) {
            props.create_geo_stats(descr)
        } else {
            None
        };

        let policy = AbandonPolicy::of(descr, props);
        let backend = ByteArrayBackend {
            config,
            page_values: 0,
            page_bytes: 0,
            extrema: KeyExtrema::default(),
            chunk_min_max: ByteMinMax::default(),
            geo_stats,
            dict_geo_seen: 0,
            gather: Gather::default(),
            checked_entries: Cached::default(),
        };
        let dict = Dictionary::new(ByteDictionary::new(), props, path, MAX_PROBE_LEN, policy);
        let fallback = Fallback::try_new(descr, props)?;
        Ok(Self::from_parts(backend, dict, fallback))
    }
}

impl ByteArrayBackend {
    #[inline(never)]
    fn step_dict_with(
        &mut self,
        dict: &mut Dictionary<ByteDictionary>,
        limits: Limits,
        src: &dyn DeltaSource<'_>,
        nulls: Option<BitSlice<'_>>,
        offset: usize,
    ) -> Result<Option<DictTaken>> {
        let p = src.plan_intern(
            &mut dict.values,
            nulls,
            offset,
            limits,
            &mut dict.keys,
            &mut self.gather,
        )?;

        if p.rows == 0 {
            return Ok(None);
        }

        self.page_values += p.values;
        self.page_bytes += p.bytes;
        debug_assert_eq!(dict.keys.len(), self.page_values);

        Ok(Some(DictTaken {
            rows: p.rows,
            values: p.values,
            bytes: p.bytes,
        }))
    }

    #[inline(never)]
    fn step_fallback_with(
        &mut self,
        fallback: &mut Fallback,
        hashes: Option<&mut ChunkHashes>,
        src: &dyn DeltaSource<'_>,
        nulls: Option<BitSlice<'_>>,
        range: Range<usize>,
        force: bool,
    ) -> Result<Step> {
        if let Fallback::Delta { .. } = fallback {
            return self.delta_step(fallback, hashes, src, nulls, range, force);
        }

        let (offset, rows) = (range.start, range.len());
        let limits = match force {
            true => Limits::none(rows),
            false => Limits {
                rows,
                values: usize::MAX,
                bytes: self.config.page_bytes.saturating_sub(self.page_bytes),
                force_first: self.page_values == 0,
            },
        };

        let p = plan(src, nulls, offset, limits)?;

        if p.rows == 0 {
            return Ok(Step::FlushPage);
        }

        self.page_values += p.values;
        self.page_bytes += p.bytes;

        Ok(Step::Took {
            rows: p.rows,
            values: p.values,
        })
    }

    /// A step of a `DELTA_BYTE_ARRAY` page: encodes the valid values of the
    /// longest prefix of the rows that fits the next cut.
    #[inline(never)]
    fn delta_step(
        &mut self,
        fallback: &mut Fallback,
        hashes: Option<&mut ChunkHashes>,
        src: &dyn DeltaSource<'_>,
        nulls: Option<BitSlice<'_>>,
        range: Range<usize>,
        force: bool,
    ) -> Result<Step> {
        let Fallback::Delta { open, page } = fallback else {
            unreachable!("not DELTA_BYTE_ARRAY");
        };

        let (offset, rows) = (range.start, range.len());
        let limits = Limits {
            rows,
            values: open.step_values(force),
            bytes: usize::MAX,
            force_first: true,
        };

        let p = plan(src, nulls, offset, limits)?;

        if p.rows == 0 {
            return Ok(Step::FlushPage);
        }

        let nulls = nulls.filter(|_| p.values < p.rows);
        src.put_delta(
            &mut open.encoder,
            &mut open.staged,
            nulls,
            offset,
            p.rows,
            &mut self.gather,
        )?;

        if let Some(hashes) = hashes {
            src.insert_valid(nulls, offset, p.rows, hashes)?;
        }

        if self.config.min_max {
            let mut acc = None;
            src.extremes(nulls, offset, p.rows, &mut acc)?;
            if let Some(e) = acc {
                page.merge(e.min(), e.max(), Order::Unsigned);
            }
        }

        if let Some(geo) = &mut self.geo_stats
            && p.values > 0
        {
            feed_geospatial_source(src, nulls, offset, p.rows, geo)?;
        }

        self.page_values += p.values;
        self.page_bytes += p.bytes;
        open.took(p.values);

        Ok(Step::Took {
            rows: p.rows,
            values: p.values,
        })
    }

    #[inline(never)]
    #[expect(clippy::too_many_arguments, reason = "shared segment helper")]
    fn encode_plain_segment<'a>(
        gather: &mut Gather,
        hashes: Option<&mut ChunkHashes>,
        src: &dyn DeltaSource<'a>,
        nulls: Option<BitSlice<'_>>,
        offset: usize,
        len: usize,
        out: &mut Vec<u8>,
        acc: Option<&mut Option<Extremes<'a>>>,
    ) -> Result<()> {
        src.encode_valid(nulls, offset, len, out, acc, gather)?;
        if let Some(hashes) = hashes {
            src.insert_valid(nulls, offset, len, hashes)?;
        }
        Ok(())
    }

    #[inline(never)]
    #[expect(clippy::too_many_arguments, reason = "shared segment helper")]
    fn encode_length_segment<'a>(
        encoder: &mut par1_kernel::delta::DeltaLengthEncoder,
        gather: &mut Gather,
        hashes: Option<&mut ChunkHashes>,
        src: &dyn DeltaSource<'a>,
        bytes: bool,
        want_stats: bool,
        nulls: Option<BitSlice<'_>>,
        offset: usize,
        len: usize,
        out: &mut Vec<u8>,
        acc: &mut Option<Extremes<'a>>,
    ) -> Result<()> {
        src.put_length(encoder, out, bytes, nulls, offset, len, gather)?;
        if bytes && want_stats {
            src.extremes(nulls, offset, len, acc)?;
        }
        if let Some(hashes) = hashes.filter(|_| bytes) {
            src.insert_valid(nulls, offset, len, hashes)?;
        }
        Ok(())
    }

    /// Encodes the open page's values in the fallback encoding to `out`,
    /// and returns its statistics.
    fn encode_fallback(
        &mut self,
        fallback: &mut Fallback,
        mut hashes: Option<&mut ChunkHashes>,
        segments: &[Segment],
        null_count: usize,
        out: &mut Vec<u8>,
    ) -> Result<Option<PageStats>> {
        let want_stats = self.config.min_max && self.page_values > 0;
        let mut acc: Option<Extremes<'_>> = None;

        match fallback {
            Fallback::Plain => {
                out.reserve(self.page_bytes + PLAIN_SLACK);

                for seg in segments {
                    let nulls = validity(&seg.array).filter(|_| seg.nulls > 0);
                    with_source!(seg.array.as_ref(), src => {
                        Self::encode_plain_segment(
                            &mut self.gather,
                            hashes.as_deref_mut(),
                            src,
                            nulls,
                            seg.offset,
                            seg.len,
                            out,
                            want_stats.then_some(&mut acc),
                        )?;
                        if let Some(geo) = &mut self.geo_stats
                            && seg.len > seg.nulls
                        {
                            feed_geospatial_source(src, nulls, seg.offset, seg.len, geo)?;
                        }
                    });
                }
            }
            Fallback::Length(encoder) => {
                encoder.begin(self.page_values);

                for bytes in [false, true] {
                    for seg in segments {
                        let nulls = validity(&seg.array).filter(|_| seg.nulls > 0);

                        with_source!(seg.array.as_ref(), src => {
                            Self::encode_length_segment(
                                encoder,
                                &mut self.gather,
                                hashes.as_deref_mut(),
                                src,
                                bytes,
                                want_stats,
                                nulls,
                                seg.offset,
                                seg.len,
                                out,
                                &mut acc,
                            )?;
                            if bytes
                                && let Some(geo) = &mut self.geo_stats
                                && seg.len > seg.nulls
                            {
                                feed_geospatial_source(src, nulls, seg.offset, seg.len, geo)?;
                            }
                        });
                    }
                }

                encoder.finish(out)?;
            }
            Fallback::Delta { open, page } => {
                open.finish(out);
                let stats = page_stats(
                    &mut self.chunk_min_max,
                    &self.config,
                    page.get(),
                    null_count,
                );

                page.clear();

                return Ok(stats);
            }
        }

        Ok(page_stats(
            &mut self.chunk_min_max,
            &self.config,
            acc.map(|e| (e.min(), e.max())),
            null_count,
        ))
    }
}

impl DictFallbackBackend for ByteArrayBackend {
    type Interner = ByteDictionary;
    type Fallback = Fallback;

    fn fmt_debug(
        &self,
        f: &mut fmt::Formatter<'_>,
        dict: &Dictionary<ByteDictionary>,
        fallback: &Fallback,
    ) -> fmt::Result {
        f.debug_struct("ByteArrayEncoder")
            .field("config", &self.config)
            .field("dict", dict)
            .field("fallback", fallback)
            .field("page_values", &self.page_values)
            .field("page_bytes", &self.page_bytes)
            .field("extrema", &self.extrema)
            .field("chunk_min_max", &self.chunk_min_max)
            .field("geo_stats", &self.geo_stats)
            .field("dict_geo_seen", &self.dict_geo_seen)
            .field("gather", &self.gather)
            .field("checked_entries", &self.checked_entries)
            .finish_non_exhaustive()
    }

    /// The entries of a dictionary are checked once while the input shares it.
    fn check_array(&mut self, array: &LeafColumnData) -> Result<()> {
        let Some(keyed) = array.as_keyed() else {
            let flat = array.as_flat()?;
            return with_flat_source!(flat, src => src.validate(flat.len(), flat.validity()));
        };
        let entries = keyed.values;

        if self.checked_entries.is_of(entries) {
            return Ok(());
        }

        let result =
            with_flat_source!(entries, src => src.validate(entries.len(), entries.validity()));

        if result.is_err() {
            self.checked_entries.clear();
            // Unreachable entries (under a NULL List parent, unreferenced
            // Dictionary slots, or sliced RunEndEncoded values) may hold
            // undefined byte views; validate only keys referenced by valid rows
            // without caching the dictionary as globally valid.
            if let crate::leaf::FlatLeafValues::ByteView { views, buffers } = entries.values() {
                let start = entries.offset();
                let end = start + entries.len();
                let buffers = par1_kernel::plain::bytes::ViewSlices::new(buffers);
                let src = input::Views::new(&views.as_slice()[start..end], &buffers);
                return src.validate_referenced(keyed);
            }
        }

        result
    }

    fn step_dict(
        &mut self,
        dict: &mut Dictionary<ByteDictionary>,
        limits: Limits,
        array: &LeafColumnData,
        offset: usize,
    ) -> Result<Option<DictTaken>> {
        let nulls = validity(array);
        with_source!(array, src => self.step_dict_with(dict, limits, src, nulls, offset))
    }

    fn step_fallback(
        &mut self,
        fallback: &mut Fallback,
        hashes: Option<&mut ChunkHashes>,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        force: bool,
    ) -> Result<Step> {
        let nulls = validity(array);
        let range = offset..offset + rows;
        with_source!(array, src => self.step_fallback_with(fallback, hashes, src, nulls, range, force))
    }

    fn on_switch_to_fallback(&self) {
        debug_assert_eq!(self.page_values, 0);
    }

    fn on_discard_dictionary(&mut self) {
        self.gather.remap.clear();
        self.extrema.clear();
        self.page_values = 0;
        self.page_bytes = 0;
        self.dict_geo_seen = 0;
        if let Some(geo) = &mut self.geo_stats {
            geo.reset();
        }
    }

    fn estimated_fallback_page_bytes(&self, fallback: &Fallback, values: usize) -> usize {
        match fallback {
            Fallback::Plain => self.page_bytes,
            Fallback::Length(encoder) => {
                encoder.max_encoded_len(values, self.page_bytes - LEN_PREFIX * values)
            }
            Fallback::Delta { open, .. } => open.estimated_len(),
        }
    }

    /// Short values are copied in 16-byte words, which may write up to
    /// [`PLAIN_SLACK`] bytes past the last one.
    fn fallback_page_slack(&self, fallback: &Fallback, _values: usize) -> usize {
        match fallback {
            Fallback::Plain | Fallback::Length(_) => PLAIN_SLACK,
            Fallback::Delta { .. } => 0,
        }
    }

    /// Untruncated statistics are assumed to fit
    /// [`UNTRUNCATED_STATISTICS_GUESS`] bytes.
    fn header_value_len(&self) -> Option<usize> {
        self.config.header_statistics.then(|| {
            // Truncated maxima may grow by a few bytes when incremented.
            let t = self.config.truncation.statistics;
            t.map_or(UNTRUNCATED_STATISTICS_GUESS, |l| {
                l.saturating_add(4).min(MAX_RESERVED_STATISTICS_LEN)
            })
        })
    }

    fn finish_dict_page(
        &mut self,
        dict: &Dictionary<ByteDictionary>,
        null_count: usize,
    ) -> (Option<PageStats>, Option<i64>) {
        let values = std::mem::take(&mut self.page_values);
        let page_bytes = std::mem::take(&mut self.page_bytes);
        let unencoded_bytes = (page_bytes - LEN_PREFIX * values) as i64;
        debug_assert_eq!(dict.keys.len(), values);

        if let Some(geo) = &mut self.geo_stats {
            let distinct = dict.values.len();
            for k in self.dict_geo_seen..distinct {
                geo.update_wkb(dict.values.value(k as u32));
            }
            self.dict_geo_seen = distinct;
        }

        // Chunk-only statistics come from the dictionary in `take_chunk_statistics`
        let min_max =
            if self.config.min_max && self.config.statistics == StatisticsLevel::Page && values > 0
            {
                key_min_max(&dict.values, &dict.keys, &mut self.extrema)
            } else {
                None
            };
        let stats = page_stats(&mut self.chunk_min_max, &self.config, min_max, null_count);
        (stats, Some(unencoded_bytes))
    }

    fn encode_fallback_page(
        &mut self,
        fallback: &mut Fallback,
        hashes: Option<&mut ChunkHashes>,
        segments: &[Segment],
        null_count: usize,
        out: &mut Vec<u8>,
    ) -> Result<ValuesPage> {
        let unencoded_bytes = (self.page_bytes - LEN_PREFIX * self.page_values) as i64;
        let encoding = fallback.encoding();
        let stats = self.encode_fallback(fallback, hashes, segments, null_count, out)?;
        self.page_values = 0;
        self.page_bytes = 0;
        Ok(ValuesPage {
            encoding,
            stats,
            unencoded_bytes: Some(unencoded_bytes),
        })
    }

    fn index_order(&self) -> IndexOrder {
        bytes_greater
    }

    /// Byte arrays of the supported types are never signed.
    fn take_chunk_statistics(
        &mut self,
        dict: &Dictionary<ByteDictionary>,
        null_count: u64,
        _signed: bool,
        distinct: Option<u64>,
    ) -> Statistics {
        if !self.config.min_max {
            return Statistics::new(None, None)
                .with_raw_min_is_exact(None)
                .with_raw_max_is_exact(None)
                .with_null_count(Some(null_count))
                .with_distinct_count(distinct);
        }

        if dict.has_dictionary_pages() && self.config.statistics == StatisticsLevel::Chunk {
            let mut acc: Option<Extremes<'_>> = None;
            let mut page = dict.values.page_bytes();
            while let Some((len, rest)) = page.split_first_chunk::<4>() {
                let (v, rest) = rest.split_at(u32::from_le_bytes(*len) as usize);
                match &mut acc {
                    None => acc = Some(Extremes::new(v)),
                    Some(a) => a.push(v),
                }
                page = rest;
            }
            if let Some(e) = acc {
                self.chunk_min_max.merge(e.min(), e.max(), Order::Unsigned);
            }
        }

        let t = self.config.truncation;
        bytes_statistics(self.chunk_min_max.get(), null_count, t, distinct)
    }

    fn take_geospatial_statistics(&mut self) -> Option<GeospatialStatistics> {
        self.dict_geo_seen = 0;
        let geo = self.geo_stats.as_mut()?;
        geo.finish()
    }

    fn finish_hashes(
        &self,
        hashes: &mut ChunkHashes,
        dict: &Dictionary<ByteDictionary>,
        bloom: bool,
    ) -> Result<ChunkSummary> {
        let values = &dict.values;
        let dictionary = dict.has_dictionary_pages().then(|| values.len());
        hashes.finish(bloom, dictionary, |h| {
            h.insert_bytes((0..values.len() as u32).map(|k| values.value(k)))
        })
    }

    fn on_reset(&mut self, fallback: &mut Fallback) {
        self.gather.remap.clear();
        fallback.clear();
        self.page_values = 0;
        self.page_bytes = 0;
        self.extrema.clear();
        self.chunk_min_max.clear();
        self.dict_geo_seen = 0;
        if let Some(geo) = &mut self.geo_stats {
            geo.reset();
        }
    }
}

/// Feeds every valid WKB byte slice in `start..start + len` of `src` into `geo`.
#[inline(never)]
fn feed_geospatial_source(
    src: &dyn DeltaSource<'_>,
    nulls: Option<BitSlice<'_>>,
    start: usize,
    len: usize,
    geo: &mut GeoStats,
) -> Result<()> {
    for (s, e) in valid_runs(mask_window(nulls, start, len)?, len) {
        for i in start + s..start + e {
            geo.update_wkb(src.value(i));
        }
    }
    Ok(())
}

/// Pages without new values that lack the dictionary's smallest or largest value,
/// beyond the pages that have both, after which they are no longer looked for.
const MAX_EXTREMA_MISSES: usize = 4;

/// What [`key_min_max`] keeps between the pages of a dictionary.
#[derive(Debug, Default)]
struct KeyExtrema {
    /// [`prefix_key`] of each dictionary value.
    prefixes: Vec<u64>,
    /// Whether each key is in the page, and the keys that are.
    seen: Vec<bool>,
    page_keys: Vec<u32>,
    /// Keys of the smallest and largest dictionary value, which every page so far
    /// held between them.
    ids: Option<(u32, u32)>,
    hits: usize,
    misses: usize,
}

impl KeyExtrema {
    fn clear(&mut self) {
        self.prefixes.clear();
        self.ids = None;
        self.hits = 0;
        self.misses = 0;
    }
}

/// Whether `keys` has both `a` and `b`, looked for in chunks that vectorize.
fn has_both(keys: &[u32], a: u32, b: u32) -> bool {
    let (mut has_a, mut has_b) = (false, false);
    for chunk in keys.chunks(256) {
        let (x, y) = chunk.iter().fold((0u32, 0u32), |(x, y), &k| {
            (x | u32::from(k == a), y | u32::from(k == b))
        });
        (has_a, has_b) = (has_a | (x != 0), has_b | (y != 0));
        if has_a && has_b {
            return true;
        }
    }

    false
}

/// The smallest and largest of the values of `keys` in `dict`.
///
/// A page without new values that has the dictionary's smallest and largest value has
/// them as its own, found by a search for their keys. Otherwise the page's keys are
/// marked in `seen` and collected in `page_keys` when that is cheaper than comparing
/// every key; [`KeyExtrema::prefixes`] decides most comparisons without reading the
/// value.
fn key_min_max<'d>(
    dict: &'d ByteDictionary,
    keys: &[u32],
    ex: &mut KeyExtrema,
) -> Option<(&'d [u8], &'d [u8])> {
    let distinct = dict.len();
    let (first_page, fresh) = (ex.prefixes.is_empty(), ex.prefixes.len() < distinct);

    if !fresh
        && let Some((lo, hi)) = ex.ids
        && ex.misses <= ex.hits + MAX_EXTREMA_MISSES
    {
        if has_both(keys, lo, hi) {
            ex.hits += 1;
            return Some((dict.value(lo), dict.value(hi)));
        }

        ex.misses += 1;
    }

    for k in ex.prefixes.len()..distinct {
        ex.prefixes.push(prefix_key(dict.value(k as u32)));
    }

    let candidates = if 2 * distinct < keys.len() {
        // Marking the page's keys takes one store per value, after which each
        // distinct key is compared once
        let seen = mark_seen_keys(&mut ex.seen, distinct, keys);
        ex.page_keys.clear();
        ex.page_keys
            .extend((0..distinct as u32).filter(|&k| seen[k as usize]));
        ex.page_keys.as_slice()
    } else {
        keys
    };

    let (&first, rest) = candidates.split_first()?;
    let mut acc = Extremes::new(dict.value(first));
    let (mut lo, mut hi) = acc.heads();
    let (mut min_id, mut max_id) = (first, first);
    let mut prev = first;
    for &k in rest {
        // Runs of a key, as in sorted columns, are compared once
        if k == prev {
            continue;
        }

        prev = k;
        let p = ex.prefixes[k as usize];

        if p <= lo || p >= hi {
            let v = dict.value(k);
            acc.push_with_head(v, p);
            (lo, hi) = acc.heads();
            // Dictionary values are distinct slices of its page
            if std::ptr::eq(acc.min(), v) {
                min_id = k;
            }
            if std::ptr::eq(acc.max(), v) {
                max_id = k;
            }
        }
    }

    // The page has every new value, so its extrema and those of the earlier pages are
    // the dictionary's
    ex.ids = match ex.ids {
        None if first_page => Some((min_id, max_id)),
        None => None,
        Some((l, h)) => Some((
            if dict.value(l) <= acc.min() {
                l
            } else {
                min_id
            },
            if dict.value(h) >= acc.max() {
                h
            } else {
                max_id
            },
        )),
    };

    Some((acc.min(), acc.max()))
}

/// Merges a page's min and max into the chunk's, and returns the page
/// statistics if the column has page statistics.
fn page_stats(
    chunk: &mut ByteMinMax,
    config: &Config,
    min_max: Option<(&[u8], &[u8])>,
    null_count: usize,
) -> Option<PageStats> {
    let (min, max) = min_max?;
    chunk.merge(min, max, Order::Unsigned);

    if config.statistics != StatisticsLevel::Page {
        return None;
    }

    let t = config.truncation;
    let index_min = truncate_min(min, t.column_index, t.utf8).0;
    let index_max = truncate_max(max, t.column_index, t.utf8).0;
    let header = config
        .header_statistics
        .then(|| bytes_statistics(Some((min, max)), null_count as u64, t, None));

    Some(PageStats {
        min: index_min,
        max: index_max,
        nan_count: None,
        header,
    })
}

/// The statistics of a chunk or page header.
fn bytes_statistics(
    min_max: Option<(&[u8], &[u8])>,
    null_count: u64,
    t: Truncation,
    distinct: Option<u64>,
) -> Statistics {
    truncated_statistics(min_max, null_count, t.statistics, t.utf8, distinct)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, RecordBatch, StringArray};
    use arrow_schema::{Field, Schema};
    use bytes::Bytes;
    use parquet::arrow::arrow_reader::{ArrowReaderOptions, ParquetRecordBatchReaderBuilder};
    use parquet::basic::BoundaryOrder;
    use parquet::file::metadata::PageIndexPolicy;
    use parquet::file::page_index::column_index::ColumnIndexMetaData;
    use rand::prelude::*;

    use crate::options::WriteOptions;

    #[test]
    fn sliced_views_roundtrip_with_heap_slice_table_and_statistics() {
        use arrow_array::builder::StringViewBuilder;
        use arrow_schema::DataType;

        for nullable in [false, true] {
            let mut builder = StringViewBuilder::new().with_fixed_block_size(35);
            let values: Vec<_> = (0..100)
                .map(|i| {
                    let len = [8, 12, 13, 32, 33][i % 5];
                    (!nullable || i % 4 != 0)
                        .then(|| char::from(b'a' + (i % 26) as u8).to_string().repeat(len))
                })
                .collect();
            for value in &values {
                builder.append_option(value.as_deref());
            }
            let expected = &values[1..99];
            let view = builder.finish().slice(1, expected.len());
            assert!(view.data_buffers().len() > 32);
            let arrow_schema = Arc::new(Schema::new(vec![Field::new(
                "v",
                DataType::Utf8View,
                nullable,
            )]));
            let batch =
                RecordBatch::try_new(Arc::clone(&arrow_schema), vec![Arc::new(view)]).unwrap();
            let native_schema = crate::test_input::schema(&arrow_schema);
            let native_leaves = crate::test_input::batch_leaves(&batch);
            for dictionary in [false, true] {
                let props = WriteOptions::new()
                    .with_dictionary(dictionary)
                    .with_data_page_rows(11);
                let mut file = Vec::new();
                let mut writer = crate::ParquetWriter::try_new_with(
                    &mut file,
                    Arc::clone(&native_schema),
                    props,
                )
                .unwrap();
                writer
                    .write_leaves(batch.num_rows(), &native_leaves)
                    .unwrap();
                writer.finish().unwrap();
                let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(file)).unwrap();
                let stats = builder
                    .metadata()
                    .row_group(0)
                    .column(0)
                    .statistics()
                    .unwrap();
                let values = expected.iter().flatten().map(|s| s.as_bytes());
                assert_eq!(stats.min_bytes_opt(), values.clone().min());
                assert_eq!(stats.max_bytes_opt(), values.max());
                let read = builder.build().unwrap().next().unwrap().unwrap();
                let actual = read
                    .column(0)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap();
                assert!(actual.iter().eq(expected.iter().map(Option::as_deref)));
            }
        }
    }

    #[test]
    fn invalid_view_ranges_are_rejected_before_writing() {
        use par1_ir::buffer::{IrBuf, RawBuf};
        use par1_ir::values::BinaryViews;

        let len = 13u128;
        for view in [
            len | (1 << 64),
            len | (2 << 96),
            15,
            len | (u128::from(u32::MAX) << 96),
        ] {
            let result = BinaryViews::try_new(
                IrBuf::from_vec(vec![view]),
                vec![RawBuf::from_vec(b"abcdefghijklmn".to_vec())].into_boxed_slice(),
                0,
                1,
            );
            assert!(result.is_err(), "expected invalid view {view:#x} to fail");
        }
        let valid = len | (u128::from(u32::from_le_bytes(*b"abcd")) << 32);
        let leaf = BinaryViews::try_new(
            IrBuf::from_vec(vec![valid]),
            vec![RawBuf::from_vec(b"abcdefghijklmn".to_vec())].into_boxed_slice(),
            0,
            1,
        )
        .unwrap();
        let schema = Arc::new(par1_ir::schema::IrSchema::new(vec![
            par1_ir::schema::IrField::new("v", par1_ir::schema::IrType::BinaryView, false),
        ]));
        let batch = par1_ir::IrBatch::try_new(
            Arc::clone(&schema),
            vec![par1_ir::IrColumn::from_binary_view(leaf, None).unwrap()],
            1,
        )
        .unwrap();
        let mut file = Vec::new();
        let mut writer = crate::ParquetWriter::try_new(&mut file, schema).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    /// The boundary order of pages with these min and max values.
    fn order_of(pages: &[(Vec<u8>, Vec<u8>)]) -> BoundaryOrder {
        let ascending = pages
            .windows(2)
            .all(|w| w[0].0 <= w[1].0 && w[0].1 <= w[1].1);

        let descending = pages
            .windows(2)
            .all(|w| w[0].0 >= w[1].0 && w[0].1 >= w[1].1);

        match (ascending, descending) {
            (true, _) => BoundaryOrder::ASCENDING,
            (false, true) => BoundaryOrder::DESCENDING,
            (false, false) => BoundaryOrder::UNORDERED,
        }
    }

    #[test]
    fn boundary_order_matches_stored_column_index_values() {
        const CHARS: &[char] = &['a', 'b', '\u{7f}', '\u{80}', 'é', '\u{ffff}', '\u{10ffff}'];
        let mut rng = StdRng::seed_from_u64(31);
        let mut checked = 0;
        for _ in 0..300 {
            let n = rng.random_range(2..40);
            let mut values: Vec<String> = (0..n)
                .map(|_| {
                    let len = rng.random_range(0..6);
                    (0..len)
                        .map(|_| CHARS[rng.random_range(0..CHARS.len())])
                        .collect()
                })
                .collect();

            match rng.random_range(0..3) {
                0 => values.sort(),
                1 => values.sort_by(|a, b| b.cmp(a)),
                _ => {}
            }

            let nulls = rng.random_bool(0.3);
            let array: StringArray = values
                .iter()
                .map(|v| (!nulls || rng.random_bool(0.8)).then_some(v.as_str()))
                .collect();

            let field = Field::new("s", arrow_schema::DataType::Utf8, true);
            let schema = Arc::new(Schema::new(vec![field]));
            let column: ArrayRef = Arc::new(array);
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();
            let props = WriteOptions::new()
                .with_data_page_rows(rng.random_range(1..4))
                .with_column_index_truncate_length(Some(rng.random_range(1..8)))
                .with_dictionary(rng.random_bool(0.5));

            let mut file = Vec::new();
            let mut writer = crate::ParquetWriter::try_new_with(
                &mut file,
                crate::test_input::schema(&schema),
                props,
            )
            .unwrap();
            writer
                .write_leaves(batch.num_rows(), &crate::test_input::batch_leaves(&batch))
                .unwrap();
            writer.finish().unwrap();

            let options =
                ArrowReaderOptions::new().with_page_index_policy(PageIndexPolicy::Optional);
            let builder =
                ParquetRecordBatchReaderBuilder::try_new_with_options(Bytes::from(file), options)
                    .unwrap();

            let metadata = builder.metadata();

            for rg in 0..metadata.num_row_groups() {
                let page_index = metadata.page_index_for_row_group(rg);
                let Some(column_index) = page_index.column_index(0) else {
                    continue;
                };

                let ColumnIndexMetaData::BYTE_ARRAY(index) = column_index else {
                    continue;
                };

                let pages: Vec<(Vec<u8>, Vec<u8>)> = (0..index.num_pages() as usize)
                    .filter_map(|p| {
                        let min = index.min_value(p)?;
                        let max = index.max_value(p)?;
                        Some((min.to_vec(), max.to_vec()))
                    })
                    .collect();

                let order = column_index.get_boundary_order();
                assert_eq!(order, Some(order_of(&pages)), "{values:?}");
                checked += 1;
            }
        }

        assert!(checked > 100);
    }

    /// Page extrema from the dictionary's extrema, or from the page's keys, against
    /// those of the page's values, over pages with and without new values.
    #[test]
    fn key_min_max_matches_page_values() {
        use par1_kernel::dict::ByteDictionary;

        let mut rng = StdRng::seed_from_u64(7);
        let (mut hits, mut misses) = (0, 0);
        for round in 0..200 {
            let distinct = rng.random_range(1..40);
            let pool: Vec<Vec<u8>> = (0..distinct)
                .map(|_| {
                    let len = rng.random_range(0..12);
                    (0..len).map(|_| rng.random_range(b'a'..b'e')).collect()
                })
                .collect();

            let mut dict = ByteDictionary::new();
            let mut ex = super::KeyExtrema::default();
            let mut known = 1 + rng.random_range(0..distinct);
            for _ in 0..rng.random_range(1..12) {
                // Later pages may draw from more of the pool, adding new values
                if rng.random_bool(0.3) {
                    known = (known + rng.random_range(1..4)).min(distinct);
                }
                let n = rng.random_range(1..60);
                let page: Vec<&[u8]> = match round % 3 {
                    0 => (0..n)
                        .map(|_| pool[rng.random_range(0..known)].as_slice())
                        .collect(),
                    _ => {
                        let s = rng.random_range(0..known);
                        let e = rng.random_range(s..known) + 1;
                        (0..n).map(|i| pool[s + i % (e - s)].as_slice()).collect()
                    }
                };

                let mut data = Vec::new();
                let mut offsets = vec![0i32];
                for v in &page {
                    data.extend_from_slice(v);
                    offsets.push(data.len() as i32);
                }

                let mut keys = Vec::new();
                dict.intern_offsets(&offsets, &data, &mut keys).unwrap();
                let got = super::key_min_max(&dict, &keys, &mut ex).unwrap();
                let want = (*page.iter().min().unwrap(), *page.iter().max().unwrap());
                assert_eq!(got, want, "round {round}");
            }

            (hits, misses) = (hits + ex.hits, misses + ex.misses);
        }

        assert!(hits > 100 && misses > 10, "{hits} {misses}");
    }

    /// The bound reserved for a page holds every write of its encoding,
    /// including the words short values are copied in.
    #[test]
    fn pages_fit_their_bound() {
        use super::super::Segment;
        use super::super::values::{Step, ValueEncoder};
        use par1_format::schema::{ColumnDescriptor, ColumnPath, PrimitiveType};
        use par1_format::types::{Encoding, PhysicalType};

        let leaf = PrimitiveType::builder("s", PhysicalType::BYTE_ARRAY)
            .build()
            .unwrap();

        let descr = ColumnDescriptor::new(Arc::new(leaf), 1, 0, ColumnPath::from("s"));
        let values: Vec<Option<String>> = (0..40)
            .map(|i| (i % 3 != 0).then(|| format!("v{i:02}-{}", "x".repeat(i % 13))))
            .collect();

        let mut offsets = vec![0i32];
        let mut bytes = Vec::new();
        let mut bits = par1_ir::bitmap::BitBuilder::new(values.len());
        for value in &values {
            match value {
                Some(s) => {
                    bits.append(true);
                    bytes.extend_from_slice(s.as_bytes());
                }
                None => bits.append(false),
            }
            offsets.push(bytes.len() as i32);
        }
        let array = Arc::new(crate::leaf::LeafColumnData::new(
            crate::leaf::LeafPayload::Flat(crate::leaf::FlatLeafValues::Bytes32 {
                offsets: par1_ir::buffer::IrBuf::from_vec(offsets),
                values: par1_ir::buffer::RawBuf::from_vec(bytes),
            }),
            0,
            values.len(),
            bits.finish_validity(),
        ));

        for encoding in [
            Encoding::PLAIN,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            Encoding::DELTA_BYTE_ARRAY,
        ] {
            let props = WriteOptions::new()
                .with_dictionary(false)
                .with_encoding(encoding);

            for (offset, len) in [(0, 2), (1, 3), (5, 30), (0, 39)] {
                let mut e = super::ByteArrayEncoder::try_new(&descr, &props).unwrap();
                let Step::Took { rows, values } = e.step(&array, offset, len, false).unwrap()
                else {
                    panic!("{encoding}: no rows taken");
                };

                assert_eq!(rows, len);
                assert_eq!(
                    values,
                    (offset..offset + len)
                        .filter(|&i| super::validity(&array).is_none_or(|mask| mask.is_valid(i)))
                        .count()
                );
                let nulls = len - values;

                let segment = Segment {
                    array: Arc::clone(&array),
                    offset,
                    len,
                    nulls,
                };

                let mut out = Vec::with_capacity(e.encoded_page_bound(len - nulls));
                let capacity = out.capacity();
                e.encode_page(&[segment], nulls, &mut out).unwrap();
                assert_eq!(out.capacity(), capacity, "{encoding} {offset} {len}");
            }
        }
    }
}
