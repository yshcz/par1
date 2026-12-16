//! Shared dictionary, fallback, and page-lifecycle driver for fixed-width
//! column encoders (`INT32`, `INT64`, `FLOAT`, `DOUBLE`, and
//! `FIXED_LEN_BYTE_ARRAY`).
//!
//! Type-specific gathering, interning, and plain conversion live behind
//! [`FixedCodec`]; per-page and chunk statistics accumulation live behind
//! [`PageObserver`].

use std::fmt;

use par1_format::errors::Result;
use par1_format::statistics::Statistics;
use par1_format::types::Encoding;
use par1_kernel::byte_stream_split::ByteStreamSplitEncoder;
use par1_kernel::validity::prefix_with_values;

use super::Segment;
use super::bloom::{ChunkHashes, ChunkSummary};
use super::dictionary::{Dictionary, Interner};
use super::encoding::{OpenDelta, OpenDeltaEncoder};
use super::input::{Borrowed, validity};
use super::mask_window;
use super::values::{Decision, PageStats, Step, ValueEncoder, ValuesPage, valid_values};
use crate::leaf::{FlatValuesView, LeafColumnData};
use crate::stats::IndexOrder;

/// Non-dictionary fallback encoding state for a fixed-width column.
#[derive(Debug)]
pub(crate) enum FallbackEncoding<E> {
    Plain,
    Split(ByteStreamSplitEncoder),
    Delta(OpenDelta<E>),
}

impl<E: OpenDeltaEncoder> FallbackEncoding<E> {
    pub(crate) fn new_delta(encoder: E, page_bytes: usize) -> Self {
        Self::Delta(OpenDelta::new(encoder, page_bytes))
    }

    pub(crate) fn encoding(&self) -> Encoding {
        match self {
            Self::Plain => Encoding::PLAIN,
            Self::Split(_) => Encoding::BYTE_STREAM_SPLIT,
            Self::Delta(_) => E::ENCODING,
        }
    }

    pub(crate) fn clear(&mut self) {
        if let Self::Delta(open) = self {
            open.clear();
        }
    }
}

/// Active encoding phase of a fixed-width column chunk.
pub(crate) enum EncodeMode<D, F> {
    Dict(D),
    Fallback(F),
}

/// Owns the chunk's dictionary and fallback encoding buffers together so
/// transitions preserve any emitted dictionary page and reuse allocations
/// across row groups.
struct ModeState<D, E> {
    dict: Dictionary<D>,
    fallback: FallbackEncoding<E>,
}

impl<D: Interner, E> ModeState<D, E> {
    fn as_ref(&self) -> EncodeMode<&Dictionary<D>, &FallbackEncoding<E>> {
        if self.dict.is_fallback() {
            EncodeMode::Fallback(&self.fallback)
        } else {
            EncodeMode::Dict(&self.dict)
        }
    }

    fn as_mut(
        &mut self,
    ) -> EncodeMode<&mut Dictionary<D>, (&mut Dictionary<D>, &mut FallbackEncoding<E>)> {
        if self.dict.is_fallback() {
            EncodeMode::Fallback((&mut self.dict, &mut self.fallback))
        } else {
            EncodeMode::Dict(&mut self.dict)
        }
    }
}

/// Accumulates page- and chunk-level statistics for a [`FixedColumnEncoder`].
pub(crate) trait PageObserver: Send {
    type Values: ?Sized;
    type Interner: Interner;

    fn header_value_len(&self) -> Option<usize>;
    fn index_order(&self) -> IndexOrder;
    fn is_float(&self) -> bool;
    /// Records raw PLAIN-encoded fixed-width bytes from a `PLAIN` or borrowed page.
    fn observe_plain_bytes(&mut self, bytes: &[u8]);
    /// Records gathered typed values from a `BYTE_STREAM_SPLIT` or delta step.
    fn observe_values(&mut self, values: &Self::Values);
    /// Merges any deferred key-based statistics before open dictionary keys are cleared.
    fn finish_dict_page(&mut self, dict: &Dictionary<Self::Interner>);
    /// Folds the open page into chunk statistics, resets open-page state, and
    /// formats [`PageStats`] when enabled and non-empty.
    fn take_page_stats(&mut self, null_count: u64) -> Option<PageStats>;
    /// Discards accumulated open-page statistics without touching chunk totals.
    fn clear_page(&mut self);
    fn take_chunk_statistics(
        &mut self,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics;
    fn reset(&mut self);
}

/// Physical value operations plugged into [`FixedColumnEncoder`].
pub(crate) trait FixedCodec: Send {
    type Values: ?Sized;
    type Interner: Interner + Send + fmt::Debug;
    type Delta: OpenDeltaEncoder + Send;
    type Observer: PageObserver<Values = Self::Values, Interner = Self::Interner>;

    fn debug_name(&self) -> &'static str;
    fn width(&self) -> usize;
    fn plain_slack(&self) -> usize {
        0
    }
    fn check_array(&mut self, array: &LeafColumnData) -> Result<()>;
    fn dict_step(
        &mut self,
        dict: &mut Dictionary<Self::Interner>,
        observer: &mut Self::Observer,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        values: usize,
    ) -> Result<()>;
    fn with_gathered_values<R>(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        values: usize,
        f: impl FnOnce(&Self::Values) -> Result<R>,
    ) -> Result<R>;
    fn append_plain_segment(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        values: usize,
        out: &mut Vec<u8>,
    ) -> Result<()>;
    fn borrow_plain<'a>(
        &self,
        array: FlatValuesView<'a>,
        offset: usize,
        len: usize,
    ) -> Result<Option<Borrowed<'a>>>;
    fn put_split(
        split: &mut ByteStreamSplitEncoder,
        out: &mut Vec<u8>,
        values: &Self::Values,
    ) -> Result<()>;
    fn put_delta(
        width: usize,
        encoder: &mut Self::Delta,
        staged: &mut Vec<u8>,
        values: &Self::Values,
    ) -> Result<()>;
    fn hash_values(width: usize, hashes: &mut ChunkHashes, values: &Self::Values) -> Result<()>;
    fn clear_remap(&mut self);
}

/// Shared [`ValueEncoder`] for fixed-width physical column types.
pub(crate) struct FixedColumnEncoder<C: FixedCodec> {
    codec: C,
    fallback_rows: usize,
    mode: ModeState<C::Interner, C::Delta>,
    observer: C::Observer,
    hashes: Option<Box<ChunkHashes>>,
}

impl<C: FixedCodec> fmt::Debug for FixedColumnEncoder<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(self.codec.debug_name())
            .field("width", &self.codec.width())
            .field("fallback_rows", &self.fallback_rows)
            .field("dict", &self.mode.dict)
            .field("fallback", &self.mode.fallback.encoding())
            .finish_non_exhaustive()
    }
}

impl<C: FixedCodec> FixedColumnEncoder<C> {
    pub(crate) fn new(
        codec: C,
        fallback_rows: usize,
        dict: Dictionary<C::Interner>,
        fallback: FallbackEncoding<C::Delta>,
        observer: C::Observer,
    ) -> Self {
        Self {
            codec,
            fallback_rows,
            mode: ModeState { dict, fallback },
            observer,
            hashes: None,
        }
    }

    #[cfg(test)]
    pub(super) fn dict_mut(&mut self) -> &mut Dictionary<C::Interner> {
        &mut self.mode.dict
    }

    #[cfg(test)]
    pub(super) fn observer_mut(&mut self) -> &mut C::Observer {
        &mut self.observer
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "borrows FixedColumnEncoder fields disjointly from EncodeMode"
    )]
    fn delta_step(
        codec: &mut C,
        open: &mut OpenDelta<C::Delta>,
        observer: &mut C::Observer,
        hashes: Option<&mut ChunkHashes>,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        force: bool,
    ) -> Result<Step> {
        let cap = open.step_values(force);
        let (rows, values) =
            prefix_with_values(mask_window(validity(array), offset, rows)?, rows, cap);
        if rows == 0 {
            return Ok(Step::FlushPage);
        }

        let width = codec.width();
        codec.with_gathered_values(array, offset, rows, values, |gathered| {
            observer.observe_values(gathered);
            if let Some(hashes) = hashes {
                C::hash_values(width, hashes, gathered)?;
            }
            C::put_delta(width, &mut open.encoder, &mut open.staged, gathered)
        })?;
        open.took(values);
        Ok(Step::Took { rows, values })
    }

    fn encode_fallback(
        codec: &mut C,
        fallback: &mut FallbackEncoding<C::Delta>,
        observer: &mut C::Observer,
        mut hashes: Option<&mut ChunkHashes>,
        segments: &[Segment],
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let width = codec.width();
        match fallback {
            FallbackEncoding::Plain => {
                let start = out.len();
                for s in segments {
                    let values = s.len - s.nulls;
                    codec.append_plain_segment(s.array.as_ref(), s.offset, s.len, values, out)?;
                }
                let encoded = &out[start..];
                if let Some(hashes) = hashes {
                    hashes.insert_fixed(encoded, width)?;
                }
                observer.observe_plain_bytes(encoded);
            }
            FallbackEncoding::Split(split) => {
                let total = segments.iter().map(|s| s.len - s.nulls).sum::<usize>();
                split.begin(out, total);
                for s in segments {
                    let values = s.len - s.nulls;
                    codec.with_gathered_values(
                        s.array.as_ref(),
                        s.offset,
                        s.len,
                        values,
                        |gathered| {
                            observer.observe_values(gathered);
                            if let Some(hashes) = hashes.as_deref_mut() {
                                C::hash_values(width, hashes, gathered)?;
                            }
                            C::put_split(split, out, gathered)
                        },
                    )?;
                }
                split.finish()?;
            }
            FallbackEncoding::Delta(open) => {
                open.finish(out);
            }
        }
        Ok(())
    }
}

fn plan_dict_step<D: Interner>(
    dict: &mut Dictionary<D>,
    array: &LeafColumnData,
    offset: usize,
    rows: usize,
    width: usize,
    force: bool,
) -> Result<std::result::Result<(usize, usize), Step>> {
    let limits = dict.limits(rows, force);
    let mut by_bytes = limits.bytes / width;
    if by_bytes == 0 && limits.force_first {
        by_bytes = 1;
    }
    let (rows, values) = prefix_with_values(
        mask_window(validity(array), offset, limits.rows)?,
        limits.rows,
        limits.values.min(by_bytes),
    );
    if rows == 0 {
        return Ok(Err(dict.blocked()));
    }
    Ok(Ok((rows, values)))
}

impl<C: FixedCodec> ValueEncoder for FixedColumnEncoder<C> {
    fn check_array(&mut self, array: &LeafColumnData) -> Result<()> {
        self.codec.check_array(array)
    }

    fn page_rows(&self) -> usize {
        match self.mode.as_ref() {
            EncodeMode::Fallback(_) => self.fallback_rows,
            EncodeMode::Dict(dict) => dict.page_rows(),
        }
    }

    fn step(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        force: bool,
    ) -> Result<Step> {
        match self.mode.as_mut() {
            EncodeMode::Fallback((_, FallbackEncoding::Delta(open))) => Self::delta_step(
                &mut self.codec,
                open,
                &mut self.observer,
                self.hashes.as_deref_mut(),
                array,
                offset,
                rows,
                force,
            ),
            EncodeMode::Fallback((_, FallbackEncoding::Plain | FallbackEncoding::Split(_))) => {
                Ok(Step::Took {
                    rows,
                    values: valid_values(validity(array), offset, rows),
                })
            }
            EncodeMode::Dict(dict) => {
                let width = self.codec.width();
                let (rows, values) = match plan_dict_step(dict, array, offset, rows, width, force)?
                {
                    Ok(planned) => planned,
                    Err(step) => return Ok(step),
                };
                self.codec
                    .dict_step(dict, &mut self.observer, array, offset, rows, values)?;
                dict.took(rows, values, values * width);
                Ok(Step::Took { rows, values })
            }
        }
    }

    fn plain_value_bits(&self) -> u64 {
        match self.mode.as_ref() {
            EncodeMode::Fallback(FallbackEncoding::Plain | FallbackEncoding::Split(_)) => {
                8 * self.codec.width() as u64
            }
            _ => 0,
        }
    }

    fn check_due(&self) -> bool {
        self.mode.dict.check_due()
    }

    fn check(&mut self) -> Decision {
        self.mode.dict.check()
    }

    fn switch_to_fallback(&mut self) {
        self.mode.dict.switch_to_fallback();
    }

    fn discard_dictionary(&mut self) {
        self.mode.dict.discard();
        self.codec.clear_remap();
        self.observer.clear_page();
    }

    fn estimated_page_bytes(&self, values: usize) -> usize {
        match self.mode.as_ref() {
            EncodeMode::Dict(dict) => dict.keys_bound(),
            EncodeMode::Fallback(FallbackEncoding::Delta(open)) => open.estimated_len(),
            EncodeMode::Fallback(FallbackEncoding::Plain | FallbackEncoding::Split(_)) => {
                values * self.codec.width()
            }
        }
    }

    fn encoded_page_bound(&self, values: usize) -> usize {
        match self.mode.as_ref() {
            EncodeMode::Fallback(FallbackEncoding::Plain) if values > 0 => {
                self.estimated_page_bytes(values) + self.codec.plain_slack()
            }
            _ => self.estimated_page_bytes(values),
        }
    }

    fn estimated_dictionary_bytes(&self) -> usize {
        self.mode.dict.page_len()
    }

    fn header_value_len(&self) -> Option<usize> {
        self.observer.header_value_len()
    }

    fn encode_page(
        &mut self,
        segments: &[Segment],
        null_count: usize,
        out: &mut Vec<u8>,
    ) -> Result<ValuesPage> {
        let encoding = match self.mode.as_mut() {
            EncodeMode::Fallback((dict, fallback)) => {
                dict.fallback_page_written();
                Self::encode_fallback(
                    &mut self.codec,
                    fallback,
                    &mut self.observer,
                    self.hashes.as_deref_mut(),
                    segments,
                    out,
                )?;
                fallback.encoding()
            }
            EncodeMode::Dict(dict) => {
                self.observer.finish_dict_page(dict);
                dict.encode_keys(out)?;
                Encoding::RLE_DICTIONARY
            }
        };

        Ok(ValuesPage {
            encoding,
            stats: self.observer.take_page_stats(null_count as u64),
            unencoded_bytes: None,
        })
    }

    fn borrow_page<'a>(
        &mut self,
        segments: &'a [Segment],
        null_count: usize,
    ) -> Result<Option<(Borrowed<'a>, ValuesPage)>> {
        let EncodeMode::Fallback((dict, FallbackEncoding::Plain)) = self.mode.as_mut() else {
            return Ok(None);
        };
        let [segment] = segments else {
            return Ok(None);
        };
        if segment.nulls > 0 || segment.array.is_keyed() {
            return Ok(None);
        }
        let Some(bytes) =
            self.codec
                .borrow_plain(segment.array.as_flat()?, segment.offset, segment.len)?
        else {
            return Ok(None);
        };
        dict.fallback_page_written();
        if let Some(hashes) = &mut self.hashes {
            hashes.insert_fixed(bytes.bytes(), self.codec.width())?;
        }
        self.observer.observe_plain_bytes(bytes.bytes());
        Ok(Some((
            bytes,
            ValuesPage {
                encoding: Encoding::PLAIN,
                stats: self.observer.take_page_stats(null_count as u64),
                unencoded_bytes: None,
            },
        )))
    }

    fn dictionary_page(&self) -> Option<(&[u8], usize)> {
        self.mode.dict.dictionary_page()
    }

    fn index_order(&self) -> IndexOrder {
        self.observer.index_order()
    }

    fn is_float(&self) -> bool {
        self.observer.is_float()
    }

    fn take_chunk_statistics(
        &mut self,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics {
        self.observer
            .take_chunk_statistics(null_count, signed, distinct)
    }

    fn set_hashes(&mut self, hashes: Box<ChunkHashes>) {
        self.hashes = Some(hashes);
    }

    fn hashes(&self) -> Option<&ChunkHashes> {
        self.hashes.as_deref()
    }

    fn take_summary(&mut self, bloom: bool) -> Result<ChunkSummary> {
        match &mut self.hashes {
            Some(hashes) => {
                hashes.finish_fixed(bloom, self.mode.dict.dictionary_page(), self.codec.width())
            }
            None => Ok(ChunkSummary::default()),
        }
    }

    fn reset(&mut self) {
        if let Some(hashes) = &mut self.hashes {
            hashes.clear();
        }
        self.mode.dict.reset();
        self.mode.fallback.clear();
        self.codec.clear_remap();
        self.observer.reset();
    }
}
