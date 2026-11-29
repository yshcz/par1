//! The pages of a column chunk: their headers, in order, and their bodies,
//! checksummed and decompressed on demand.

use std::ops::Range;

use arrow_buffer::Buffer;
use bytes::Bytes;
use par1_compress::Decompressor;
use par1_format::errors::{ParquetError, Result};
use par1_format::page_header::{EncodingCode, PageHeaderOptions, PageKind, read_page_header};

/// Where the body of a page is in the chunk and how it is stored: what
/// [`Pages::body`] needs.
#[derive(Debug, Clone)]
pub(super) struct Body {
    /// The position of the header in the chunk.
    header_at: usize,
    /// The body in the chunk, within its bytes.
    range: Range<usize>,
    /// The claimed size of the body after decompression.
    uncompressed_size: usize,
    crc: Option<u32>,
    /// Whether the chunk's codec applies (not to a Data Page v2 stored
    /// uncompressed).
    compressed: bool,
    /// The bytes in front of the values that are never compressed: the
    /// levels of a Data Page v2.
    levels: usize,
}

/// A dictionary page.
#[derive(Debug, Clone)]
pub(super) struct DictionaryHeader {
    pub(super) body: Body,
    /// The entries of the dictionary.
    pub(super) num_values: u32,
    pub(super) encoding: EncodingCode,
}

/// The kind of a data page and the fields of its header that only it has.
#[derive(Debug, Clone, Copy)]
pub(super) enum DataKind {
    /// A Data Page v1: the levels are inside the (compressed) body.
    V1 {
        /// The levels of the page, as its header gives them.
        num_values: u32,
        def_level_encoding: EncodingCode,
        rep_level_encoding: EncodingCode,
    },
    /// A Data Page v2: the levels come first, never compressed.
    V2 {
        rep_levels_len: usize,
        def_levels_len: usize,
        /// The rows of the page, as its header gives them: a page of a
        /// column with repetition starts at a row and ends at its end.
        num_rows: u32,
    },
}

/// A data page.
#[derive(Debug, Clone)]
pub(super) struct DataHeader {
    pub(super) body: Body,
    /// The levels of the page that the chunk reads (its rows, for a flat
    /// column): those of its header, but no more than the footer gives the
    /// chunk once the pages before it are counted.
    pub(super) rows: usize,
    /// The encoding of the values.
    pub(super) encoding: EncodingCode,
    pub(super) kind: DataKind,
}

/// A page that the reader decodes.
#[derive(Debug, Clone)]
pub(super) enum Page {
    Dictionary(DictionaryHeader),
    Data(DataHeader),
}

/// The pages of one column chunk, read from the bytes of the whole chunk.
///
/// Every header is a claim, checked here before anything acts on it:
/// - a body must lie within the chunk;
/// - the data pages are read up to the values the footer gives the chunk,
///   and [`Self::next`] ends once they hold that many: values past them, in
///   the last page read or in pages after it, are ignored (as parquet-cpp
///   does); a chunk whose bytes end first is an error;
/// - at most one dictionary page, before every data page;
/// - a page is decompressed only up to the bound of [`Self::new`].
///
/// Each call to [`Self::next`] consumes at least one byte of the chunk, so a
/// chunk cannot make the reader loop in place. Index pages and page types
/// this crate does not know are skipped by their size, as the format asks,
/// whatever page-specific struct their header carries.
pub(super) struct Pages {
    chunk: Bytes,
    /// The position of the next header.
    pos: usize,
    /// The file offset of the chunk, for errors.
    file_offset: u64,
    decompressor: Option<Decompressor>,
    verify_checksums: bool,
    max_page_size: usize,
    /// The values the footer gives the chunk that no data page has claimed.
    values_left: u64,
    data_seen: bool,
    dictionary_seen: bool,
    /// Whether the codec applies to every Data Page v2, whatever its
    /// `is_compressed` says (see [`Self::with_v2_always_compressed`]).
    v2_always_compressed: bool,
    /// The body last decompressed, taken back as the next buffer once no
    /// array or page holds it any more.
    last: Option<Buffer>,
}

impl std::fmt::Debug for Pages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pages")
            .field("len", &self.chunk.len())
            .field("pos", &self.pos)
            .field("values_left", &self.values_left)
            .finish_non_exhaustive()
    }
}

fn general(message: String) -> ParquetError {
    ParquetError::General(message)
}

impl Pages {
    /// The pages of `chunk`, the bytes of a column chunk from its first page
    /// on, at `file_offset` in the file, holding `num_values` values.
    /// Bodies are decompressed by `decompressor` to at most `max_page_size`
    /// bytes.
    pub(super) fn new(
        chunk: Bytes,
        file_offset: u64,
        num_values: u64,
        decompressor: Option<Decompressor>,
        max_page_size: usize,
        verify_checksums: bool,
    ) -> Self {
        Self {
            chunk,
            pos: 0,
            file_offset,
            decompressor,
            verify_checksums,
            max_page_size,
            values_left: num_values,
            data_seen: false,
            dictionary_seen: false,
            v2_always_compressed: false,
            last: None,
        }
    }

    /// Sets whether every Data Page v2 is decompressed with the chunk's
    /// codec, even one whose header says it is stored uncompressed: for the
    /// files of a writer that marks the pages it compresses as not
    /// compressed, parquet-cpp before Arrow 3.0 (ARROW-10353), which
    /// `WriterVersion::marks_compressed_v2_pages_uncompressed` recognizes
    /// from `created_by`. Both choices are safe on any input: a body that is
    /// not a stream of the codec fails to decompress.
    pub(super) fn with_v2_always_compressed(mut self, always: bool) -> Self {
        self.v2_always_compressed = always;
        self
    }

    /// The header of the next dictionary or data page, or `None` once the
    /// data pages hold every value of the chunk.
    pub(super) fn next(&mut self) -> Result<Option<Page>> {
        loop {
            if self.values_left == 0 {
                return Ok(None);
            }

            let chunk = self.chunk.clone();
            let rest = chunk.get(self.pos..).unwrap_or_default();
            if rest.is_empty() {
                return Err(ParquetError::EOF(format!(
                    "column chunk of {} bytes ends with {} of its values in no page",
                    self.chunk.len(),
                    self.values_left
                )));
            }

            let (header, header_len) = read_page_header(rest, &PageHeaderOptions::new())?;
            let header_at = self.pos;
            // `read_page_header` consumed `header_len <= rest.len()` bytes
            let start = self.pos + header_len;
            let end = start
                .checked_add(header.compressed_size)
                .filter(|&end| end <= self.chunk.len())
                .ok_or_else(|| {
                    ParquetError::EOF(format!(
                        "page at {} of {} bytes overruns the column chunk of {} bytes",
                        self.offset(header_at),
                        header.compressed_size,
                        self.chunk.len()
                    ))
                })?;
            self.pos = end;

            let body = |compressed, levels| Body {
                header_at,
                range: start..end,
                uncompressed_size: header.uncompressed_size,
                crc: header.crc,
                compressed,
                levels,
            };
            let page = match header.kind {
                PageKind::IndexPage | PageKind::Unknown(_) => continue,
                PageKind::DictionaryPage(d) => {
                    if self.data_seen || self.dictionary_seen {
                        return Err(general(format!(
                            "dictionary page at {} after the first page of the column chunk",
                            self.offset(header_at)
                        )));
                    }
                    self.dictionary_seen = true;
                    Page::Dictionary(DictionaryHeader {
                        body: body(true, 0),
                        num_values: d.num_values,
                        encoding: d.encoding,
                    })
                }
                PageKind::DataPage(d) => Page::Data(DataHeader {
                    body: body(true, 0),
                    rows: self.claim(d.num_values),
                    encoding: d.encoding,
                    kind: DataKind::V1 {
                        num_values: d.num_values,
                        def_level_encoding: d.def_level_encoding,
                        rep_level_encoding: d.rep_level_encoding,
                    },
                }),
                PageKind::DataPageV2(d) => {
                    let rep_levels_len = d.rep_levels_byte_len as usize;
                    let def_levels_len = d.def_levels_byte_len as usize;
                    Page::Data(DataHeader {
                        body: body(
                            d.is_compressed || self.v2_always_compressed,
                            rep_levels_len.saturating_add(def_levels_len),
                        ),
                        rows: self.claim(d.num_values),
                        encoding: d.encoding,
                        kind: DataKind::V2 {
                            rep_levels_len,
                            def_levels_len,
                            num_rows: d.num_rows,
                        },
                    })
                }
            };
            return Ok(Some(page));
        }
    }

    /// Counts the `num_values` of a data page against the chunk's, and
    /// returns those the chunk reads: no more than it has left.
    fn claim(&mut self, num_values: u32) -> usize {
        self.data_seen = true;
        let rows = u64::from(num_values).min(self.values_left);
        self.values_left -= rows;
        // At most `num_values`, a `u32`
        rows as usize
    }

    fn offset(&self, at: usize) -> u64 {
        self.file_offset.saturating_add(at as u64)
    }

    /// Whether [`Self::body`] decompresses `body` into a buffer of its own,
    /// rather than slicing the chunk.
    pub(super) fn decompresses(&self, body: &Body) -> bool {
        self.decompressor.is_some() && body.compressed
    }

    /// The body of the page `body` (read by [`Self::next`]), its checksum
    /// verified if that is asked for and the page has one, decompressed.
    ///
    /// The body of a Data Page v2 keeps its levels in front of its values,
    /// as in the file. An uncompressed body is a slice of the chunk, not a
    /// copy.
    pub(super) fn body(&mut self, body: &Body) -> Result<Buffer> {
        let raw = self
            .chunk
            .get(body.range.clone())
            .ok_or_else(|| general("page body out of the column chunk".to_string()))?;

        if self.verify_checksums
            && let Some(expected) = body.crc
        {
            let actual = crc32fast::hash(raw);
            if actual != expected {
                return Err(ParquetError::ChecksumMismatch {
                    offset: self.offset(body.header_at),
                    expected,
                    actual,
                });
            }
        }

        let Some(decompressor) = self.decompressor.as_mut().filter(|_| body.compressed) else {
            return Ok(Buffer::from(self.chunk.slice(body.range.clone())));
        };

        if body.uncompressed_size > self.max_page_size {
            return Err(general(format!(
                "page at {} claims {} bytes uncompressed, more than the limit of {} bytes a page may take",
                self.file_offset.saturating_add(body.header_at as u64),
                body.uncompressed_size,
                self.max_page_size
            )));
        }

        let levels = body.levels;
        let (Some((level_bytes, values)), Some(values_len)) = (
            raw.split_at_checked(levels),
            body.uncompressed_size.checked_sub(levels),
        ) else {
            return Err(general(format!(
                "levels of {levels} bytes exceed a page of {} bytes",
                raw.len()
            )));
        };

        // Before anything is allocated or filled for it, a claim the codec
        // cannot make of the values is an error
        decompressor.check_claim(values, values_len)?;

        let len = body.uncompressed_size;
        let mut out = match self.last.take().map(Buffer::into_vec::<u8>) {
            Some(Ok(out)) => out,
            _ => Vec::new(),
        };
        let decompressed = if !decompressor.bounds_claims() {
            // A claim the codec does not bound is not allocated: the page
            // grows as the stream fills it
            out.clear();
            reserve_page(&mut out, levels).and_then(|()| {
                out.extend_from_slice(level_bytes);
                decompressor.decompress_checked(values, values_len, &mut out)
            })
        } else if len <= out.capacity() {
            // The bytes of the last page are initialized: the codec writes
            // over them, and only those past them are zero-filled
            out.resize(len, 0);
            let (front, rest) = out.split_at_mut(levels);
            front.copy_from_slice(level_bytes);
            decompressor.decompress_checked_into(values, rest)
        } else {
            out.clear();
            reserve_page(&mut out, len).and_then(|()| {
                out.extend_from_slice(level_bytes);
                decompressor.decompress_checked(values, values_len, &mut out)
            })
        };

        // Kept for the next page even on an error, which may not end the
        // read
        let buffer = Buffer::from_vec(out);
        self.last = Some(buffer.clone());
        decompressed.map(|()| buffer)
    }

    /// The capacity of the buffer the next page decompresses into, for
    /// tests.
    #[cfg(test)]
    fn kept_capacity(&self) -> usize {
        self.last.as_ref().map_or(0, Buffer::capacity)
    }
}

/// Reserves exactly `len` more bytes of `out`, for a page.
fn reserve_page(out: &mut Vec<u8>, len: usize) -> Result<()> {
    out.try_reserve_exact(len)
        .map_err(|e| general(format!("cannot allocate a page of {len} bytes: {e}")))
}

#[cfg(test)]
mod tests {
    use par1_compress::{Compressor, Decompressor};
    use par1_format::page_header::{
        DataPageV1Header, DataPageV2Header, write_data_page_v1_header, write_data_page_v2_header,
    };
    use par1_format::types::{Compression, CompressionCodec, Encoding};

    use super::*;

    /// A Data Page v2 of `values` PLAIN `INT32`s of a required column,
    /// compressed with `codec`, whose header says `is_compressed`.
    fn v2_page(values: &[i32], codec: Compression, is_compressed: bool) -> Vec<u8> {
        let plain: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut body = Vec::new();
        match Compressor::try_new(codec).unwrap() {
            Some(mut c) => c.compress(&plain, &mut body).unwrap(),
            None => body.clone_from(&plain),
        }
        let n = u32::try_from(values.len()).unwrap();
        let mut out = Vec::new();
        write_data_page_v2_header(
            &mut out,
            &DataPageV2Header {
                uncompressed_size: plain.len(),
                compressed_size: body.len(),
                crc: None,
                num_values: n,
                num_nulls: 0,
                num_rows: n,
                encoding: Encoding::PLAIN,
                def_levels_byte_len: 0,
                rep_levels_byte_len: 0,
                is_compressed,
                statistics: None,
            },
        )
        .unwrap();
        out.extend_from_slice(&body);
        out
    }

    /// The pages of `chunk`, of `num_values` values in `codec`, of at most
    /// `max_page_size` bytes.
    fn pages(chunk: Vec<u8>, num_values: u64, codec: CompressionCodec, max: usize) -> Pages {
        let decompressor = Decompressor::try_new(codec).unwrap();
        Pages::new(Bytes::from(chunk), 4, num_values, decompressor, max, false)
    }

    /// The bodies of the data pages of `chunk`, of `num_values` values in
    /// `codec`.
    fn bodies(
        chunk: Vec<u8>,
        num_values: u64,
        codec: CompressionCodec,
        always: bool,
    ) -> Result<Vec<Vec<u8>>> {
        let mut pages = pages(chunk, num_values, codec, 1 << 20).with_v2_always_compressed(always);
        let mut out = Vec::new();
        while let Some(page) = pages.next()? {
            if let Page::Data(header) = page {
                out.push(pages.body(&header.body)?.to_vec());
            }
        }
        Ok(out)
    }

    /// The codecs the crate is built with, as the writer takes them.
    fn codecs() -> Vec<Compression> {
        [
            Compression::SNAPPY,
            Compression::GZIP(Default::default()),
            Compression::BROTLI(Default::default()),
            Compression::LZ4,
            Compression::ZSTD(Default::default()),
            Compression::LZ4_RAW,
        ]
        .into_iter()
        .filter(|&c| Decompressor::try_new(c).is_ok())
        .collect()
    }

    /// `plain` compressed with `codec`.
    fn compressed(codec: Compression, plain: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        Compressor::try_new(codec)
            .unwrap()
            .unwrap()
            .compress(plain, &mut out)
            .unwrap();
        out
    }

    /// A Data Page v1 of `num_values` values, of the body `body` that claims
    /// `uncompressed` bytes.
    fn v1_page(num_values: u32, body: &[u8], uncompressed: usize) -> Vec<u8> {
        let mut out = Vec::new();
        write_data_page_v1_header(
            &mut out,
            &DataPageV1Header {
                uncompressed_size: uncompressed,
                compressed_size: body.len(),
                crc: None,
                num_values,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        out.extend_from_slice(body);
        out
    }

    /// Finding: a page whose 6 bytes claimed 64 MiB uncompressed was
    /// allocated at 64 MiB before the codec's check of the claim rejected
    /// it; and a page claiming less than the buffer of the pages before it
    /// was zero-filled first. The claim is now checked first, for every
    /// codec, and the codec without a bound on its expansion (Brotli) grows
    /// the page as its stream fills it.
    #[test]
    fn claims_are_checked_before_pages_are_allocated_or_filled() {
        let claim = 64 << 20;
        let hostile = [0x1b, 0xff, 0xff, 0x7f, 0x40, 0x02];
        for codec in codecs() {
            let id = CompressionCodec::from(codec);
            // The page alone: no buffer to reuse
            let mut p = pages(v1_page(1, &hostile, claim), 1, id, 1 << 30);
            let Some(Page::Data(header)) = p.next().unwrap() else {
                panic!("{codec:?}: not a data page");
            };
            assert!(p.body(&header.body).is_err(), "{codec:?}");
            assert!(
                p.kept_capacity() <= 64 << 10,
                "{codec:?}: {}",
                p.kept_capacity()
            );

            // After a page of 1 MiB and one of 4 bytes, whose buffer is
            // reused: a claim within it is not zero-filled
            let big = vec![7u8; 1 << 20];
            let chunk = [
                v1_page(1, &compressed(codec, &big), big.len()),
                v1_page(1, &compressed(codec, &[1, 2, 3, 4]), 4),
                v1_page(1, &hostile, 1 << 20),
            ]
            .concat();
            let mut p = pages(chunk, 3, id, 1 << 30);
            for want in [big.len(), 4] {
                let Some(Page::Data(header)) = p.next().unwrap() else {
                    panic!("{codec:?}: not a data page");
                };
                assert_eq!(p.body(&header.body).unwrap().len(), want, "{codec:?}");
            }
            let Some(Page::Data(header)) = p.next().unwrap() else {
                panic!("{codec:?}: not a data page");
            };
            assert!(p.body(&header.body).is_err(), "{codec:?}");
            let kept = p.last.as_ref().map_or(0, Buffer::len);
            assert!(kept <= 64 << 10, "{codec:?}: {kept} bytes filled");
        }
    }

    fn plain(values: &[i32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// parquet-cpp before Arrow 3.0 marked the Data Page v2 it compressed
    /// as not compressed (ARROW-10353): with the flag its pages decompress,
    /// and a page honestly stored uncompressed then fails.
    #[cfg(feature = "snap")]
    #[test]
    fn v2_pages_marked_uncompressed_by_old_parquet_cpp() {
        let values: Vec<i32> = (0..100).map(|i| i % 7).collect();
        let snappy = CompressionCodec::SNAPPY;
        let lying = v2_page(&values, Compression::SNAPPY, false);
        let n = values.len() as u64;
        assert_eq!(
            bodies(lying.clone(), n, snappy, true).unwrap(),
            [plain(&values)]
        );
        // Read as the header says, the body is the Snappy stream.
        let raw = bodies(lying, n, snappy, false).unwrap();
        assert_ne!(raw, [plain(&values)]);

        let honest = v2_page(&values, Compression::UNCOMPRESSED, false);
        assert_eq!(
            bodies(honest.clone(), n, snappy, false).unwrap(),
            [plain(&values)]
        );
        assert!(bodies(honest.clone(), n, snappy, true).is_err());
        // Without a codec the flag changes nothing.
        let none = CompressionCodec::UNCOMPRESSED;
        assert_eq!(bodies(honest, n, none, true).unwrap(), [plain(&values)]);
    }

    /// The bodies of pages of every size in turn, each decompressed into the
    /// buffer of the page before it once that is free (larger, smaller, or
    /// with levels in front), are those written, in every codec; and so on
    /// every prefix of the chunk, until it errs.
    #[test]
    fn reused_page_buffers_hold_each_page_exactly() {
        for codec in codecs() {
            reused_page_buffers_of(codec);
        }
    }

    fn reused_page_buffers_of(codec: Compression) {
        let page = |n: u32, levels: &[u8]| {
            let values: Vec<i32> = (0..n).map(|i| i32::try_from(i * 31 + n).unwrap()).collect();
            let plain = plain(&values);
            let mut body = levels.to_vec();
            body.extend_from_slice(&compressed(codec, &plain));
            let mut out = Vec::new();
            write_data_page_v2_header(
                &mut out,
                &DataPageV2Header {
                    uncompressed_size: levels.len() + plain.len(),
                    compressed_size: body.len(),
                    crc: None,
                    num_values: n,
                    num_nulls: 0,
                    num_rows: n,
                    encoding: Encoding::PLAIN,
                    def_levels_byte_len: u32::try_from(levels.len()).unwrap(),
                    rep_levels_byte_len: 0,
                    is_compressed: true,
                    statistics: None,
                },
            )
            .unwrap();
            out.extend_from_slice(&body);
            let mut want = levels.to_vec();
            want.extend_from_slice(&plain);
            (out, want)
        };
        let shapes: [(u32, &[u8]); 6] = [
            (300, &[]),
            (10, &[7, 7, 7]),
            (2000, &[1]),
            (1, &[]),
            (0, &[9, 8]),
            (700, &[5; 40]),
        ];
        let (pages, want): (Vec<_>, Vec<_>) = shapes.iter().map(|&(n, l)| page(n, l)).unzip();
        let rows: u64 = shapes.iter().map(|&(n, _)| u64::from(n)).sum();
        let chunk = pages.concat();
        let id = CompressionCodec::from(codec);
        assert_eq!(
            bodies(chunk.clone(), rows, id, false).unwrap(),
            want,
            "{codec:?}"
        );
        for len in 0..chunk.len() {
            assert!(
                bodies(chunk[..len].to_vec(), rows, id, false).is_err(),
                "{codec:?} {len}"
            );
        }
    }

    /// A page header of type `page_type` of a body of `len` bytes, holding
    /// the struct of a Data Page v1 as well: a future page type may carry
    /// the struct of a known one.
    fn unknown_page(page_type: i32, len: usize) -> Vec<u8> {
        let mut v1 = Vec::new();
        write_data_page_v1_header(
            &mut v1,
            &DataPageV1Header {
                uncompressed_size: len,
                compressed_size: len,
                crc: None,
                num_values: 1000,
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
        )
        .unwrap();
        // The header starts with the page type, field 1 (an i32, a zigzag
        // varint of one byte for the small types here).
        assert_eq!(v1.first(), Some(&0x15));
        let zigzag = u8::try_from((page_type << 1) ^ (page_type >> 31)).unwrap();
        v1[1] = zigzag;
        v1.extend(std::iter::repeat_n(0xee, len));
        v1
    }

    #[test]
    fn pages_of_unknown_types_and_index_pages_are_skipped() {
        let none = CompressionCodec::UNCOMPRESSED;
        let page = |values: &[i32]| v2_page(values, Compression::UNCOMPRESSED, true);
        let chunk = [
            unknown_page(1, 5),
            page(&[1, 2]),
            unknown_page(9, 0),
            unknown_page(42, 17),
            page(&[3]),
            unknown_page(50, 3),
        ]
        .concat();
        let got = bodies(chunk.clone(), 3, none, false).unwrap();
        assert_eq!(got, [plain(&[1, 2]), plain(&[3])]);
        // A chunk of only skipped pages holds none of its values.
        let only = [unknown_page(42, 3), unknown_page(1, 3)].concat();
        let e = bodies(only, 1, none, false).unwrap_err();
        assert!(matches!(e, ParquetError::EOF(_)), "{e}");
        // Every prefix of the chunk: an error or the pages, no panic.
        for len in 0..chunk.len() {
            let _ = bodies(chunk[..len].to_vec(), 3, none, false);
        }
    }
}
