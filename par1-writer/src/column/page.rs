//! Page assembly: the levels and values of a data page, or the values of
//! the dictionary page, compressed if the column is, behind their thrift
//! header.
//!
//! Statistics are only known once the values are encoded, so a data page
//! body is encoded behind a gap that fits any header the page can have, and
//! the header is then written to end where the body starts. Uncompressed
//! bodies are encoded in place in the chunk store, except values that the
//! input array holds as they are written, which the store refers to;
//! compressed ones are encoded to a scratch buffer and compressed into the
//! store.
//!
//! With page checksums, the header holds the CRC-32 of the body as stored:
//! of a Data Page v2, its uncompressed levels and its values, compressed or
//! not. The gap bounds of the headers include the CRC field.

use arrow_array::Array;
use arrow_buffer::Buffer;
use par1_format::errors::{ParquetError, Result};
use par1_format::schema::ColumnDescriptor;
use par1_format::types::{Compression, Encoding};

use super::store::ChunkStore;
use super::values::{ValueEncoder, ValuesPage};
use super::{OpenPage, Segment};
use crate::properties::{WriterProperties, WriterVersion};
use par1_compress::{Compressor, SegmentBuf};
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, DictionaryPageHeader, PageStatistics,
    write_data_page_v1_header, write_data_page_v2_header, write_dictionary_page_header,
};
use par1_kernel::levels::{DefLevelEncoder, NestedLevelEncoder, level_bit_width};

/// Pages with fewer body bytes are moved up against their header after
/// encoding, so that runs of small pages are contiguous and reach the file
/// in one write.
const COMPACT_BELOW: usize = 32 << 10;

/// Uncompressed values of at least this many bytes are referred to in the
/// input array rather than copied, when they are held there as written.
/// The file framer writes buffers this long to the sink directly; shorter
/// ones it copies anyway, so referring to them would save no copy.
const REFER_MIN: usize = par1_format::file::DIRECT_WRITE_MIN;

#[cfg(test)]
thread_local! {
    /// Whether pages may refer to input values; tests compare with copying.
    pub(super) static REFER_VALUES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// Pages written with referred values.
    pub(super) static REFERRED_PAGES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether pages may refer to input values.
#[cfg(not(test))]
fn refer_values() -> bool {
    true
}

#[cfg(test)]
fn refer_values() -> bool {
    REFER_VALUES.get()
}

/// The sizes of a written page.
#[derive(Debug, Clone, Copy)]
pub(super) struct PageSizes {
    pub(super) header: usize,
    /// The body as stored, compressed or not.
    pub(super) stored: usize,
    pub(super) uncompressed: usize,
}

impl PageSizes {
    /// The bytes of the page in the file.
    pub(super) fn page_len(&self) -> usize {
        self.header + self.stored
    }
}

/// A data page written to the chunk store.
pub(super) struct DataPage {
    /// Chunk offset of the page.
    pub(super) offset: usize,
    pub(super) sizes: PageSizes,
    pub(super) values: ValuesPage,
}

/// Where a data page body was encoded in the current segment of the store.
struct PageBody {
    /// Chunk offset of the page.
    offset: usize,
    /// Segment offsets of the header gap and of the body, which ends at the
    /// end of the segment.
    start: usize,
    body_start: usize,
    /// Body bytes before compression.
    uncompressed_len: usize,
    /// For a Data Page v2, the lengths of its definition and repetition
    /// levels.
    levels_v2: Option<(usize, usize)>,
    is_compressed: bool,
    values: ValuesPage,
    /// The values of the body, if they are not in the segment but in the
    /// input array: the body is the segment's bytes, then these.
    referred: Option<Buffer>,
}

/// The levels of a column's data pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LevelsKind {
    None,
    /// 1-bit definition levels.
    Flat,
    /// Repetition levels if `rep_bits > 0`, and definition levels.
    Nested {
        def_bits: u8,
        rep_bits: u8,
    },
}

/// Writes the pages of one column, with buffers reused for every page.
pub(super) struct PageWriter {
    kind: LevelsKind,
    /// Data Page v2 rather than v1.
    v2: bool,
    /// `data_page_v2_compression_ratio_threshold` of the column.
    v2_threshold: f64,
    /// Bytes left in front of each data page body for its header.
    header_gap: usize,
    /// Whether page headers hold the CRC-32 of their body.
    checksum: bool,
    compressor: Option<Compressor>,
    levels: DefLevelEncoder,
    nested: NestedLevelEncoder,
    header: Vec<u8>,
    /// The uncompressed body of a page to compress.
    scratch: Vec<u8>,
    /// A compressed body that exceeded the compressor's bound.
    overflow: Vec<u8>,
}

impl PageWriter {
    /// The page writer of the column `descr`, whose page header statistics
    /// have values of at most `header_value_len` bytes.
    pub(super) fn try_new(
        descr: &ColumnDescriptor,
        props: &WriterProperties,
        header_value_len: Option<usize>,
    ) -> Result<Self> {
        let path = descr.path();
        let v2 = props.writer_version() == WriterVersion::PARQUET_2_0;
        let header_gap = match v2 {
            false => DataPageV1Header::max_len_for(header_value_len),
            true => DataPageV2Header::max_len_for(header_value_len),
        };

        let (max_def, max_rep) = (descr.max_def_level(), descr.max_rep_level());
        let kind = match (max_def, max_rep) {
            (0, 0) => LevelsKind::None,
            (1, 0) => LevelsKind::Flat,
            // `check_supported` bounds the levels
            _ => LevelsKind::Nested {
                def_bits: level_bit_width(max_def as u8),
                rep_bits: level_bit_width(max_rep as u8),
            },
        };

        Ok(Self {
            kind,
            v2,
            v2_threshold: props.column_data_page_v2_compression_ratio_threshold(path),
            header_gap,
            checksum: props.page_checksum_enabled(),
            compressor: Compressor::try_new(props.compression(path))?,
            levels: DefLevelEncoder::default(),
            nested: NestedLevelEncoder::default(),
            header: Vec::new(),
            scratch: Vec::new(),
            overflow: Vec::new(),
        })
    }

    /// The codec, as recorded in the column chunk metadata.
    pub(super) fn codec(&self) -> Compression {
        self.compressor
            .as_ref()
            .map_or(Compression::UNCOMPRESSED, Compressor::codec)
    }

    #[cfg(test)]
    pub(super) fn compressor_mut(&mut self) -> Option<&mut Compressor> {
        self.compressor.as_mut()
    }

    /// Writes `page` as the next data page of the chunk in `store`: its
    /// levels and the values `values` encodes, then its header.
    pub(super) fn write_data_page(
        &mut self,
        store: &mut ChunkStore,
        page: &OpenPage,
        values: &mut dyn ValueEncoder,
    ) -> Result<DataPage> {
        let levels_len = self.encode_levels(page)?;
        let body = self.encode_body(store, page, levels_len, values);
        self.levels.clear();
        let body = body?;
        let buf = store.current();
        let referred = body.referred.as_ref().map_or(&[][..], |b| b.as_slice());
        let stored = buf.len() - body.body_start + referred.len();
        // Every body path ends here with the stored body at the end of the
        // segment, just written, followed by the referred values if any.
        let crc = self.checksum.then(|| {
            let mut crc = crc32fast::Hasher::new();
            crc.update(&buf.as_slice()[body.body_start..]);
            crc.update(referred);
            crc.finalize()
        });

        if let Err(e) = self.write_data_page_header(&body, stored, crc, page) {
            buf.truncate(body.start);
            return Err(e);
        }

        place_page(store, body.start, body.body_start, &self.header);

        if let Some(values) = body.referred {
            #[cfg(test)]
            REFERRED_PAGES.set(REFERRED_PAGES.get() + 1);
            store.push_referred(values);
        }

        Ok(DataPage {
            offset: body.offset,
            sizes: PageSizes {
                header: self.header.len(),
                stored,
                uncompressed: body.uncompressed_len,
            },
            values: body.values,
        })
    }

    /// Encodes the levels of `page`, and returns the length of their level
    /// blocks.
    fn encode_levels(&mut self, page: &OpenPage) -> Result<usize> {
        match self.kind {
            LevelsKind::None => Ok(0),
            LevelsKind::Flat => {
                self.push_flat_levels(&page.segments);
                Ok(match self.v2 {
                    false => self.levels.finished_len(),
                    true => self.levels.v2_block().len(),
                })
            }
            LevelsKind::Nested { def_bits, rep_bits } => {
                let runs = page.spans.iter().map(|s| {
                    let r = s.level_range.clone();
                    let rep = s.levels.rep().map_or(&[][..], |l| &l[r.clone()]);
                    (&s.levels.def[r], rep)
                });

                self.nested.encode(runs, def_bits, rep_bits)?;
                let (rep, def) = self.nested.blocks();

                Ok(match self.v2 {
                    false => self.nested.v1_len(rep_bits > 0),
                    true => rep.len() + def.len(),
                })
            }
        }
    }

    fn push_flat_levels(&mut self, segments: &[Segment]) {
        for s in segments {
            match s.array.nulls() {
                Some(n) if s.nulls > 0 => {
                    self.levels
                        .push_bitmap(n.validity(), n.offset() + s.offset, s.len);
                }
                _ => self.levels.push_constant(true, s.len),
            }
        }
    }

    /// Encodes an uncompressed body in place, after a gap for the header.
    ///
    /// Values of at least [`REFER_MIN`] bytes that the encoder can borrow
    /// from the input array are referred to there instead, if the array
    /// covers at least half of the buffer that this keeps alive; otherwise
    /// the borrowed bytes are copied.
    fn encode_uncompressed_body(
        &mut self,
        store: &mut ChunkStore,
        page: &OpenPage,
        levels_len: usize,
        values: &mut dyn ValueEncoder,
    ) -> Result<PageBody> {
        let values_bound = values.encoded_page_bound(page.values());
        let borrowed = match values_bound >= REFER_MIN && refer_values() {
            true => values.borrow_page(&page.segments, page.nulls)?,
            false => None,
        };

        let borrowed = borrowed.map(|(bytes, values)| {
            let referred = referable(&page.segments[0], bytes);
            let copied = if referred.is_some() { &[][..] } else { bytes };
            (copied, referred, values)
        });

        let values_bound = borrowed.as_ref().map_or(values_bound, |b| b.0.len());
        let offset = store.len();
        let seg = store.reserve(self.header_gap + levels_len + values_bound);
        let capacity = seg.capacity();
        let start = seg.len();
        let body_start = start + self.header_gap;
        seg.skip_gap(self.header_gap);
        let levels_v2 = if self.v2 {
            let (rep, def) = v2_levels(self.kind, &mut self.levels, &self.nested);
            seg.extend_from_slice(rep);
            seg.extend_from_slice(def);
            Some((def.len(), rep.len()))
        } else {
            let buf = seg.as_vec_mut();
            write_v1_levels(self.kind, &mut self.levels, &self.nested, buf);
            seg.sync_len();
            None
        };

        let (values, referred) = match borrowed {
            Some((copied, referred, values)) => {
                seg.extend_from_slice(copied);
                (values, referred)
            }
            None => {
                let encoded = {
                    let buf = seg.as_vec_mut();
                    let res = values.encode_page(&page.segments, page.nulls, buf);
                    debug_assert_eq!(buf.capacity(), capacity, "page bound too small");
                    res
                };

                seg.sync_len();
                match encoded {
                    Ok(values) => (values, None),
                    Err(e) => {
                        seg.truncate(start);
                        return Err(e);
                    }
                }
            }
        };

        Ok(PageBody {
            offset,
            start,
            body_start,
            uncompressed_len: seg.len() - body_start + referred.as_ref().map_or(0, Buffer::len),
            levels_v2,
            is_compressed: false,
            values,
            referred,
        })
    }

    /// Encodes the body of `page` into the store, after a gap for the
    /// header.
    ///
    /// With a compressor, single-segment non-null PLAIN pages with no
    /// compressed levels are compressed straight from the input array; other
    /// bodies are encoded to the scratch buffer and compressed into the store.
    /// Data Page v2 levels are not compressed, so they go straight to the
    /// store; v1 levels are compressed with the values.
    fn encode_body(
        &mut self,
        store: &mut ChunkStore,
        page: &OpenPage,
        levels_len: usize,
        values: &mut dyn ValueEncoder,
    ) -> Result<PageBody> {
        let Some(compressor) = &mut self.compressor else {
            return self.encode_uncompressed_body(store, page, levels_len, values);
        };

        let (v2, gap) = (self.v2, self.header_gap);
        let compressed_levels = if v2 { 0 } else { levels_len };
        let borrowed = if compressed_levels == 0 {
            values.borrow_page(&page.segments, page.nulls)?
        } else {
            None
        };

        let (input, values): (&[u8], ValuesPage) = match borrowed {
            Some((bytes, values)) => (bytes, values),
            None => {
                let values_bound = values.encoded_page_bound(page.values());
                let scratch = &mut self.scratch;
                scratch.clear();
                scratch.reserve(compressed_levels + values_bound);
                let capacity = scratch.capacity();

                if !v2 {
                    write_v1_levels(self.kind, &mut self.levels, &self.nested, scratch);
                }

                let values = values.encode_page(&page.segments, page.nulls, scratch)?;
                debug_assert_eq!(scratch.capacity(), capacity, "page bound too small");
                (scratch.as_slice(), values)
            }
        };

        let stored_levels = levels_len - compressed_levels;
        let input_len = input.len();
        let uncompressed_len = stored_levels + input_len;
        let (rep_levels, def_levels) = match v2 {
            false => (&[][..], &[][..]),
            true => v2_levels(self.kind, &mut self.levels, &self.nested),
        };

        let levels_v2 = v2.then_some((def_levels.len(), rep_levels.len()));
        let offset = store.len();
        let reserve = |store: &mut ChunkStore, compressed_bound: usize| {
            let buf = store.reserve(gap + stored_levels + compressed_bound.max(input_len));
            let start = buf.len();
            buf.skip_gap(gap);
            buf.extend_from_slice(rep_levels);
            buf.extend_from_slice(def_levels);
            (start, buf.capacity())
        };

        let (mut start, mut capacity) = reserve(store, compressor.max_compressed_len(input_len));
        let buf = store.current();
        let fits = compressor.compress_within_buf(input, buf);

        if !matches!(fits, Ok(true)) {
            buf.truncate(start);
        }

        if !fits? {
            // Compressed in a buffer of its own, so that the segment is not
            // reallocated, and copied to a segment with room for it.
            let overflow = &mut self.overflow;
            overflow.clear();
            compressor.compress(input, overflow)?;
            (start, capacity) = reserve(store, overflow.len());
            store.current().extend_from_slice(overflow);
        }

        let buf = store.current();
        debug_assert_eq!(buf.capacity(), capacity, "segment reallocated");
        let body_start = start + gap;
        let values_start = body_start + stored_levels;
        let mut is_compressed = true;

        if v2 {
            // `parquet`'s rule, which counts the levels as uncompressed bytes
            let compressed = buf.len() - values_start;
            let threshold = uncompressed_len as f64 * self.v2_threshold;

            if compressed as f64 >= threshold {
                buf.truncate(values_start);
                buf.extend_from_slice(input);
                is_compressed = false;
            }
        }

        Ok(PageBody {
            offset,
            start,
            body_start,
            uncompressed_len,
            levels_v2,
            is_compressed,
            values,
            referred: None,
        })
    }

    /// Writes the header of the data page `body`, of `stored` body bytes
    /// whose checksum is `crc`, to [`Self::header`].
    fn write_data_page_header(
        &mut self,
        body: &PageBody,
        stored: usize,
        crc: Option<u32>,
        page: &OpenPage,
    ) -> Result<()> {
        let values = &body.values;
        let statistics = values
            .stats
            .as_ref()
            .and_then(|s| s.header.as_ref())
            .map(PageStatistics::from_statistics);

        self.header.clear();
        let count = |n: usize, what: &str| {
            i32::try_from(n)
                .map(|n| n as u32)
                .ok()
                .ok_or_else(|| ParquetError::General(format!("too many {what} in a page: {n}")))
        };

        let rows = count(page.rows, "rows")?;
        let num_values = count(page.levels, "levels")?;
        let header_len = match body.levels_v2 {
            None => write_data_page_v1_header(
                &mut self.header,
                &DataPageV1Header {
                    uncompressed_size: body.uncompressed_len,
                    compressed_size: stored,
                    crc,
                    num_values,
                    encoding: values.encoding,
                    def_level_encoding: Encoding::RLE,
                    rep_level_encoding: Encoding::RLE,
                    statistics,
                },
            ),
            Some((def_len, rep_len)) => write_data_page_v2_header(
                &mut self.header,
                &DataPageV2Header {
                    uncompressed_size: body.uncompressed_len,
                    compressed_size: stored,
                    crc,
                    num_values,
                    num_nulls: page.nulls as u32,
                    num_rows: rows,
                    encoding: values.encoding,
                    def_levels_byte_len: u32::try_from(def_len).unwrap_or(u32::MAX),
                    rep_levels_byte_len: u32::try_from(rep_len).unwrap_or(u32::MAX),
                    is_compressed: body.is_compressed,
                    statistics,
                },
            ),
        }?;
        let page_len = header_len + stored;

        if i32::try_from(page_len).is_err() {
            return Err(ParquetError::General(format!(
                "Page size overflow: {page_len}"
            )));
        }

        Ok(())
    }

    /// Writes the dictionary page of `num_values` PLAIN `values` to `buf`,
    /// which is empty, and returns the byte range of the page in it.
    pub(super) fn write_dictionary_page(
        &mut self,
        buf: &mut SegmentBuf,
        values: &[u8],
        num_values: usize,
    ) -> Result<(std::ops::Range<usize>, PageSizes)> {
        debug_assert!(buf.is_empty());
        let mut header = DictionaryPageHeader {
            uncompressed_size: values.len(),
            compressed_size: values.len(),
            crc: None,
            num_values: u32::try_from(num_values).unwrap_or(u32::MAX),
            encoding: Encoding::PLAIN,
            is_sorted: false,
        };

        let (start, header_len) = match &mut self.compressor {
            None => {
                buf.reserve(DictionaryPageHeader::MAX_LEN + values.len());
                header.crc = self.checksum.then(|| page_crc(values));
                self.header.clear();
                let header_len = write_dictionary_page_header(&mut self.header, &header)?;
                buf.extend_from_slice(&self.header);
                buf.extend_from_slice(values);
                (0, header_len)
            }
            Some(c) => {
                // The header's length depends on the compressed size, so it
                // is written after the body, to end where the body starts.
                let gap = DictionaryPageHeader::MAX_LEN;
                buf.reserve(gap + c.max_compressed_len(values.len()));
                buf.skip_gap(gap);
                c.compress_buf(values, buf)?;
                header.compressed_size = buf.len() - gap;
                header.crc = self.checksum.then(|| page_crc(&buf.as_slice()[gap..]));
                self.header.clear();
                let header_len = write_dictionary_page_header(&mut self.header, &header)?;
                let start = gap - header_len;
                buf.slice_mut(start..gap).copy_from_slice(&self.header);
                (start, header_len)
            }
        };

        Ok((
            start..buf.len(),
            PageSizes {
                header: header_len,
                stored: header.compressed_size,
                uncompressed: header.uncompressed_size,
            },
        ))
    }
}

/// The page checksum of the stored body `body`: the standard CRC-32 (of
/// GZIP), as the format requires, not CRC-32C.
fn page_crc(body: &[u8]) -> u32 {
    crc32fast::hash(body)
}

/// The buffer of the array of `segment` that holds `bytes`, the segment's
/// values, sliced to them, unless the array covers less than half of the
/// allocation that the buffer keeps alive: a small slice of a large array
/// is copied rather than keeping the whole array until the row group is
/// written.
fn referable(segment: &Segment, bytes: &[u8]) -> Option<Buffer> {
    let array = segment.array.as_ref();
    let data = array.to_data();
    let start = bytes.as_ptr() as usize;
    let (buffer, offset) = data.buffers().iter().find_map(|b| {
        let offset = start.checked_sub(b.as_ptr() as usize)?;
        (offset + bytes.len() <= b.len()).then_some((b, offset))
    })?;

    // The bytes of the array's values, at the segment's bytes per value
    let covered = array.len() as u128 * bytes.len() as u128 / segment.len.max(1) as u128;

    if covered * 2 < buffer.capacity() as u128 {
        return None;
    }

    Some(buffer.slice_with_length(offset, bytes.len()))
}

/// Writes the encoded levels as Data Page v1 level blocks.
fn write_v1_levels(
    kind: LevelsKind,
    levels: &mut DefLevelEncoder,
    nested: &NestedLevelEncoder,
    dst: &mut Vec<u8>,
) {
    match kind {
        LevelsKind::None => {}
        LevelsKind::Flat => levels.finish_into(dst),
        LevelsKind::Nested { rep_bits, .. } => nested.write_v1(rep_bits > 0, dst),
    }
}

/// The encoded levels of a Data Page v2: the repetition and the
/// definition levels.
fn v2_levels<'a>(
    kind: LevelsKind,
    levels: &'a mut DefLevelEncoder,
    nested: &'a NestedLevelEncoder,
) -> (&'a [u8], &'a [u8]) {
    match kind {
        LevelsKind::None => (&[], &[]),
        LevelsKind::Flat => (&[], levels.v2_block()),
        LevelsKind::Nested { .. } => nested.blocks(),
    }
}

/// Places `header` in front of the body that starts at `body_start` in the
/// current segment of `store` and ends with it, after a gap from `start`,
/// and records the page.
///
/// The header ends where the body starts, unless the body is small: then
/// the body is moved up to right after a header at `start`, so that the
/// page directly follows the previous one. If the header does not fit the
/// gap, because the page statistics are longer than the gap allows for,
/// the page is moved to where it fits.
fn place_page(store: &mut ChunkStore, start: usize, body_start: usize, header: &[u8]) {
    let buf = store.current();
    let body_len = buf.len() - body_start;
    let page_start = match body_start.checked_sub(header.len()) {
        Some(header_start) if header_start >= start => {
            if body_len < COMPACT_BELOW {
                let body_dst = start + header.len();
                buf.copy_within(body_start, body_dst);
                buf.slice_mut(start..body_dst).copy_from_slice(header);
                start
            } else {
                buf.slice_mut(header_start..body_start)
                    .copy_from_slice(header);
                header_start
            }
        }
        _ => {
            let moved = buf.as_slice()[body_start..].to_vec();
            buf.truncate(start);
            let buf = store.reserve(header.len() + moved.len());
            let page_start = buf.len();
            buf.extend_from_slice(header);
            buf.extend_from_slice(&moved);
            page_start
        }
    };

    let end = store.current().len();
    store.push_page(page_start, end);
}
