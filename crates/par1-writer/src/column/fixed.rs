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
use super::dictionary::{Dictionary, Interner, Limits};
use super::encoding::{OpenDelta, OpenDeltaEncoder};
use super::input::{Borrowed, validity};
use super::lifecycle::{DictFallbackBackend, DictFallbackEncoder, DictTaken};
use super::mask_window;
use super::values::{PageStats, Step, ValuesPage, valid_values};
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

/// Fixed-width backend plugged into [`DictFallbackEncoder`].
pub(crate) struct FixedBackend<C: FixedCodec> {
    codec: C,
    fallback_rows: usize,
    observer: C::Observer,
}

/// Shared [`ValueEncoder`](super::values::ValueEncoder) for fixed-width physical column types.
pub(crate) type FixedColumnEncoder<C> = DictFallbackEncoder<FixedBackend<C>>;

impl<C: FixedCodec> DictFallbackEncoder<FixedBackend<C>> {
    pub(crate) fn new(
        codec: C,
        fallback_rows: usize,
        dict: Dictionary<C::Interner>,
        fallback: FallbackEncoding<C::Delta>,
        observer: C::Observer,
    ) -> Self {
        Self::from_parts(
            FixedBackend {
                codec,
                fallback_rows,
                observer,
            },
            dict,
            fallback,
        )
    }

    #[cfg(test)]
    pub(super) fn observer_mut(&mut self) -> &mut C::Observer {
        &mut self.backend_mut().observer
    }
}

impl<C: FixedCodec> FixedBackend<C> {
    fn delta_step(
        &mut self,
        open: &mut OpenDelta<C::Delta>,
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

        let width = self.codec.width();
        let observer = &mut self.observer;
        self.codec
            .with_gathered_values(array, offset, rows, values, |gathered| {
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
        &mut self,
        fallback: &mut FallbackEncoding<C::Delta>,
        mut hashes: Option<&mut ChunkHashes>,
        segments: &[Segment],
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let width = self.codec.width();
        let observer = &mut self.observer;
        match fallback {
            FallbackEncoding::Plain => {
                let start = out.len();
                for s in segments {
                    let values = s.len - s.nulls;
                    self.codec.append_plain_segment(
                        s.array.as_ref(),
                        s.offset,
                        s.len,
                        values,
                        out,
                    )?;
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
                    self.codec.with_gathered_values(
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

impl<C: FixedCodec> DictFallbackBackend for FixedBackend<C> {
    type Interner = C::Interner;
    type Fallback = FallbackEncoding<C::Delta>;

    fn fmt_debug(
        &self,
        f: &mut fmt::Formatter<'_>,
        dict: &Dictionary<Self::Interner>,
        fallback: &Self::Fallback,
    ) -> fmt::Result {
        f.debug_struct(self.codec.debug_name())
            .field("width", &self.codec.width())
            .field("fallback_rows", &self.fallback_rows)
            .field("dict", dict)
            .field("fallback", &fallback.encoding())
            .finish_non_exhaustive()
    }

    fn check_array(&mut self, array: &LeafColumnData) -> Result<()> {
        self.codec.check_array(array)
    }

    fn fallback_page_rows(&self, _dict: &Dictionary<Self::Interner>) -> usize {
        self.fallback_rows
    }

    fn step_dict(
        &mut self,
        dict: &mut Dictionary<Self::Interner>,
        limits: Limits,
        array: &LeafColumnData,
        offset: usize,
    ) -> Result<Option<DictTaken>> {
        let width = self.codec.width();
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
            return Ok(None);
        }
        self.codec
            .dict_step(dict, &mut self.observer, array, offset, rows, values)?;
        Ok(Some(DictTaken {
            rows,
            values,
            bytes: values * width,
        }))
    }

    fn step_fallback(
        &mut self,
        fallback: &mut Self::Fallback,
        hashes: Option<&mut ChunkHashes>,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        force: bool,
    ) -> Result<Step> {
        match fallback {
            FallbackEncoding::Delta(open) => {
                self.delta_step(open, hashes, array, offset, rows, force)
            }
            FallbackEncoding::Plain | FallbackEncoding::Split(_) => Ok(Step::Took {
                rows,
                values: valid_values(validity(array), offset, rows),
            }),
        }
    }

    fn fallback_plain_value_bits(&self, fallback: &Self::Fallback) -> u64 {
        match fallback {
            FallbackEncoding::Plain | FallbackEncoding::Split(_) => 8 * self.codec.width() as u64,
            FallbackEncoding::Delta(_) => 0,
        }
    }

    fn on_discard_dictionary(&mut self) {
        self.codec.clear_remap();
        self.observer.clear_page();
    }

    fn estimated_fallback_page_bytes(&self, fallback: &Self::Fallback, values: usize) -> usize {
        match fallback {
            FallbackEncoding::Delta(open) => open.estimated_len(),
            FallbackEncoding::Plain | FallbackEncoding::Split(_) => values * self.codec.width(),
        }
    }

    fn fallback_page_slack(&self, fallback: &Self::Fallback, values: usize) -> usize {
        match fallback {
            FallbackEncoding::Plain if values > 0 => self.codec.plain_slack(),
            _ => 0,
        }
    }

    fn header_value_len(&self) -> Option<usize> {
        self.observer.header_value_len()
    }

    fn finish_dict_page(
        &mut self,
        dict: &Dictionary<Self::Interner>,
        null_count: usize,
    ) -> (Option<PageStats>, Option<i64>) {
        self.observer.finish_dict_page(dict);
        (self.observer.take_page_stats(null_count as u64), None)
    }

    fn encode_fallback_page(
        &mut self,
        fallback: &mut Self::Fallback,
        hashes: Option<&mut ChunkHashes>,
        segments: &[Segment],
        null_count: usize,
        out: &mut Vec<u8>,
    ) -> Result<ValuesPage> {
        self.encode_fallback(fallback, hashes, segments, out)?;
        Ok(ValuesPage {
            encoding: fallback.encoding(),
            stats: self.observer.take_page_stats(null_count as u64),
            unencoded_bytes: None,
        })
    }

    fn borrow_fallback_page<'a>(
        &mut self,
        fallback: &Self::Fallback,
        hashes: Option<&mut ChunkHashes>,
        segments: &'a [Segment],
        null_count: usize,
    ) -> Result<Option<(Borrowed<'a>, ValuesPage)>> {
        let FallbackEncoding::Plain = fallback else {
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
        if let Some(hashes) = hashes {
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

    fn index_order(&self) -> IndexOrder {
        self.observer.index_order()
    }

    fn is_float(&self) -> bool {
        self.observer.is_float()
    }

    fn take_chunk_statistics(
        &mut self,
        _dict: &Dictionary<Self::Interner>,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics {
        self.observer
            .take_chunk_statistics(null_count, signed, distinct)
    }

    fn finish_hashes(
        &self,
        hashes: &mut ChunkHashes,
        dict: &Dictionary<Self::Interner>,
        bloom: bool,
    ) -> Result<ChunkSummary> {
        hashes.finish_fixed(bloom, dict.dictionary_page(), self.codec.width())
    }

    fn on_reset(&mut self, fallback: &mut Self::Fallback) {
        fallback.clear();
        self.codec.clear_remap();
        self.observer.reset();
    }
}
