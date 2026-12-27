//! Shared dictionary/fallback lifecycle driver implementing [`ValueEncoder`]
//! for column encoders backed by [`Dictionary`] (fixed-width and `BYTE_ARRAY`).
//!
//! Codec-specific planning, interning, fallback encoding, statistics, and bloom
//! hashing live behind [`DictFallbackBackend`], monomorphized per column kind
//! without introducing additional dynamic dispatch.

use std::fmt;

use par1_format::errors::Result;
use par1_format::geospatial::GeospatialStatistics;
use par1_format::statistics::Statistics;
use par1_format::types::Encoding;

use super::Segment;
use super::bloom::{ChunkHashes, ChunkSummary};
use super::dictionary::{Dictionary, Interner, Limits};
use super::input::Borrowed;
use super::values::{Decision, PageStats, Step, ValueEncoder, ValuesPage};
use crate::leaf::LeafColumnData;
use crate::stats::IndexOrder;

/// Row, value, and PLAIN byte counts consumed by one dictionary step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DictTaken {
    pub(crate) rows: usize,
    pub(crate) values: usize,
    /// PLAIN-encoded bytes of the interned values.
    pub(crate) bytes: usize,
}

/// Codec-specific hooks driven by [`DictFallbackEncoder`].
pub(crate) trait DictFallbackBackend: Send {
    type Interner: Interner + Send + fmt::Debug;
    type Fallback: Send;

    fn fmt_debug(
        &self,
        f: &mut fmt::Formatter<'_>,
        dict: &Dictionary<Self::Interner>,
        fallback: &Self::Fallback,
    ) -> fmt::Result;

    fn check_array(&mut self, array: &LeafColumnData) -> Result<()>;

    fn fallback_page_rows(&self, dict: &Dictionary<Self::Interner>) -> usize {
        dict.page_rows()
    }

    fn step_dict(
        &mut self,
        dict: &mut Dictionary<Self::Interner>,
        limits: Limits,
        array: &LeafColumnData,
        offset: usize,
    ) -> Result<Option<DictTaken>>;

    fn step_fallback(
        &mut self,
        fallback: &mut Self::Fallback,
        hashes: Option<&mut ChunkHashes>,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        force: bool,
    ) -> Result<Step>;

    fn fallback_plain_value_bits(&self, _fallback: &Self::Fallback) -> u64 {
        0
    }

    fn on_switch_to_fallback(&self) {}

    fn on_discard_dictionary(&mut self);

    fn estimated_fallback_page_bytes(&self, fallback: &Self::Fallback, values: usize) -> usize;

    fn fallback_page_slack(&self, fallback: &Self::Fallback, values: usize) -> usize;

    fn header_value_len(&self) -> Option<usize>;

    /// Finalizes open-page metadata while the dictionary page's keys are still
    /// populated, returning `(stats, unencoded_bytes)` immediately before the
    /// keys are RLE-encoded and cleared.
    fn finish_dict_page(
        &mut self,
        dict: &Dictionary<Self::Interner>,
        null_count: usize,
    ) -> (Option<PageStats>, Option<i64>);

    fn encode_fallback_page(
        &mut self,
        fallback: &mut Self::Fallback,
        hashes: Option<&mut ChunkHashes>,
        segments: &[Segment],
        null_count: usize,
        out: &mut Vec<u8>,
    ) -> Result<ValuesPage>;

    fn borrow_fallback_page<'a>(
        &mut self,
        _fallback: &Self::Fallback,
        _hashes: Option<&mut ChunkHashes>,
        _segments: &'a [Segment],
        _null_count: usize,
    ) -> Result<Option<(Borrowed<'a>, ValuesPage)>> {
        Ok(None)
    }

    fn index_order(&self) -> IndexOrder;

    fn is_float(&self) -> bool {
        false
    }

    fn take_chunk_statistics(
        &mut self,
        dict: &Dictionary<Self::Interner>,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics;

    fn take_geospatial_statistics(&mut self) -> Option<GeospatialStatistics> {
        None
    }

    fn finish_hashes(
        &self,
        hashes: &mut ChunkHashes,
        dict: &Dictionary<Self::Interner>,
        bloom: bool,
    ) -> Result<ChunkSummary>;

    fn on_reset(&mut self, fallback: &mut Self::Fallback);
}

/// Generic [`ValueEncoder`] owning a chunk's [`Dictionary`], fallback encoding
/// state, and optional bloom/distinct hashes around a [`DictFallbackBackend`].
pub(crate) struct DictFallbackEncoder<B: DictFallbackBackend> {
    backend: B,
    dict: Dictionary<B::Interner>,
    fallback: B::Fallback,
    hashes: Option<Box<ChunkHashes>>,
}

impl<B: DictFallbackBackend> fmt::Debug for DictFallbackEncoder<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.backend.fmt_debug(f, &self.dict, &self.fallback)
    }
}

impl<B: DictFallbackBackend> DictFallbackEncoder<B> {
    pub(crate) fn from_parts(
        backend: B,
        dict: Dictionary<B::Interner>,
        fallback: B::Fallback,
    ) -> Self {
        Self {
            backend,
            dict,
            fallback,
            hashes: None,
        }
    }

    #[cfg(test)]
    pub(super) fn dict_mut(&mut self) -> &mut Dictionary<B::Interner> {
        &mut self.dict
    }

    #[cfg(test)]
    pub(super) fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }
}

impl<B: DictFallbackBackend> ValueEncoder for DictFallbackEncoder<B> {
    fn check_array(&mut self, array: &LeafColumnData) -> Result<()> {
        self.backend.check_array(array)
    }

    fn page_rows(&self) -> usize {
        if self.dict.is_fallback() {
            self.backend.fallback_page_rows(&self.dict)
        } else {
            self.dict.page_rows()
        }
    }

    fn step(
        &mut self,
        array: &LeafColumnData,
        offset: usize,
        rows: usize,
        force: bool,
    ) -> Result<Step> {
        if self.dict.is_fallback() {
            return self.backend.step_fallback(
                &mut self.fallback,
                self.hashes.as_deref_mut(),
                array,
                offset,
                rows,
                force,
            );
        }

        let limits = self.dict.limits(rows, force);
        let Some(taken) = self
            .backend
            .step_dict(&mut self.dict, limits, array, offset)?
        else {
            return Ok(self.dict.blocked());
        };
        self.dict.took(taken.rows, taken.values, taken.bytes);
        Ok(Step::Took {
            rows: taken.rows,
            values: taken.values,
        })
    }

    fn plain_value_bits(&self) -> u64 {
        if self.dict.is_fallback() {
            self.backend.fallback_plain_value_bits(&self.fallback)
        } else {
            0
        }
    }

    fn check_due(&self) -> bool {
        self.dict.check_due()
    }

    fn check(&mut self) -> Decision {
        self.dict.check()
    }

    fn switch_to_fallback(&mut self) {
        self.backend.on_switch_to_fallback();
        self.dict.switch_to_fallback();
    }

    fn discard_dictionary(&mut self) {
        self.dict.discard();
        self.backend.on_discard_dictionary();
    }

    fn estimated_page_bytes(&self, values: usize) -> usize {
        if self.dict.is_fallback() {
            self.backend
                .estimated_fallback_page_bytes(&self.fallback, values)
        } else {
            self.dict.keys_bound()
        }
    }

    fn encoded_page_bound(&self, values: usize) -> usize {
        let base = self.estimated_page_bytes(values);
        if self.dict.is_fallback() {
            base + self.backend.fallback_page_slack(&self.fallback, values)
        } else {
            base
        }
    }

    fn estimated_dictionary_bytes(&self) -> usize {
        self.dict.page_len()
    }

    fn header_value_len(&self) -> Option<usize> {
        self.backend.header_value_len()
    }

    fn encode_page(
        &mut self,
        segments: &[Segment],
        null_count: usize,
        out: &mut Vec<u8>,
    ) -> Result<ValuesPage> {
        if self.dict.is_fallback() {
            self.dict.fallback_page_written();
            self.backend.encode_fallback_page(
                &mut self.fallback,
                self.hashes.as_deref_mut(),
                segments,
                null_count,
                out,
            )
        } else {
            let (stats, unencoded_bytes) = self.backend.finish_dict_page(&self.dict, null_count);
            self.dict.encode_keys(out)?;
            Ok(ValuesPage {
                encoding: Encoding::RLE_DICTIONARY,
                stats,
                unencoded_bytes,
            })
        }
    }

    fn borrow_page<'a>(
        &mut self,
        segments: &'a [Segment],
        null_count: usize,
    ) -> Result<Option<(Borrowed<'a>, ValuesPage)>> {
        if !self.dict.is_fallback() {
            return Ok(None);
        }
        let borrowed = self.backend.borrow_fallback_page(
            &self.fallback,
            self.hashes.as_deref_mut(),
            segments,
            null_count,
        )?;
        if borrowed.is_some() {
            self.dict.fallback_page_written();
        }
        Ok(borrowed)
    }

    fn dictionary_page(&self) -> Option<(&[u8], usize)> {
        self.dict.dictionary_page()
    }

    fn dictionary_finalized(&self) -> bool {
        self.dict.is_fallback()
    }

    fn index_order(&self) -> IndexOrder {
        self.backend.index_order()
    }

    fn is_float(&self) -> bool {
        self.backend.is_float()
    }

    fn take_chunk_statistics(
        &mut self,
        null_count: u64,
        signed: bool,
        distinct: Option<u64>,
    ) -> Statistics {
        self.backend
            .take_chunk_statistics(&self.dict, null_count, signed, distinct)
    }

    fn take_geospatial_statistics(&mut self) -> Option<GeospatialStatistics> {
        self.backend.take_geospatial_statistics()
    }

    fn set_hashes(&mut self, hashes: Box<ChunkHashes>) {
        self.hashes = Some(hashes);
    }

    fn hashes(&self) -> Option<&ChunkHashes> {
        self.hashes.as_deref()
    }

    fn take_summary(&mut self, bloom: bool) -> Result<ChunkSummary> {
        match &mut self.hashes {
            Some(hashes) => self.backend.finish_hashes(hashes, &self.dict, bloom),
            None => Ok(ChunkSummary::default()),
        }
    }

    fn reset(&mut self) {
        if let Some(hashes) = &mut self.hashes {
            hashes.clear();
        }
        self.dict.reset();
        self.backend.on_reset(&mut self.fallback);
    }
}
