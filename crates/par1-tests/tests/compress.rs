//! Tests of `par1_compress::Compressor`: round trips through the
//! codec crates, files read back by `parquet`, and byte identity with the
//! pages `parquet::arrow::ArrowWriter` writes.
//!
//! The pages and files are built with the native types; `par1_tests::reference`
//! converts the schema and the codec where `parquet` needs them.

mod common {
    use par1_format::types::{BrotliLevel, Compression, GzipLevel, ZstdLevel};

    pub fn full() -> bool {
        std::env::var_os("PAR1_FULL_TESTS").is_some()
    }

    pub fn zstd(level: i32) -> Compression {
        Compression::ZSTD(ZstdLevel::try_new(level).unwrap())
    }

    pub fn gzip(level: u32) -> Compression {
        Compression::GZIP(GzipLevel::try_new(level).unwrap())
    }

    pub fn brotli(level: u32) -> Compression {
        Compression::BROTLI(BrotliLevel::try_new(level).unwrap())
    }
}

use std::io::Read;
use std::sync::{Arc, OnceLock};

use arrow::array::{Array, ArrayRef, FixedSizeBinaryArray, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use bytes::Bytes;
use common::{brotli, gzip, zstd};
use par1_compress::Compressor;
use par1_format::metadata::ColumnChunkMetaData;
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, DictionaryPageHeader, encode_data_page_v1_header,
    encode_data_page_v2_header, encode_dictionary_page_header,
};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor as NativeSchemaDescriptor};
use par1_format::types::{Compression, Encoding, EncodingMask};
use par1_tests::reference::{
    compression_to_parquet, key_value_from_parquet, schema_descriptor_from_parquet,
    sorting_column_from_parquet,
};
use par1_writer::file::{self, ColumnCloseResult, FileFramer, FramerOptions};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::metadata::ParquetMetaDataReader;
use parquet::file::properties::{BloomFilterPosition, EnabledStatistics, WriterProperties};
use parquet::schema::parser::parse_message_type;
use parquet::schema::types::SchemaDescriptor;

const KIB: usize = 1 << 10;
const MIB: usize = 1 << 20;
const SIZES: [usize; 6] = [0, 1, 100, 64 * KIB, MIB, 8 * MIB];
const CONTENTS: [&str; 4] = ["random", "zeros", "text", "compressed"];

/// xorshift64*: fast enough in unoptimised test builds.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn random(len: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed | 1);
    let mut out = Vec::with_capacity(len + 8);
    while out.len() < len {
        out.extend_from_slice(&rng.next().to_le_bytes());
    }

    out.truncate(len);
    out
}

fn text(len: usize, seed: u64) -> Vec<u8> {
    const WORDS: [&str; 16] = [
        "parquet",
        "arrow",
        "column",
        "page",
        "the",
        "of",
        "compression",
        "value",
        "row",
        "group",
        "a",
        "dictionary",
        "encoding",
        "null",
        "and",
        "statistics",
    ];
    let mut rng = Rng(seed | 1);
    let mut out = Vec::with_capacity(len + 32);
    while out.len() < len {
        match rng.below(20) {
            0 => out.extend_from_slice(format!("{} ", rng.next() % 100_000).as_bytes()),
            1 => out.extend_from_slice(b".\n"),
            _ => {
                out.extend_from_slice(WORDS[rng.below(WORDS.len())].as_bytes());
                out.push(b' ');
            }
        }
    }

    out.truncate(len);
    out
}

/// zstd output of text, tiled with a period longer than the windows of the
/// fast levels.
fn compressed(len: usize) -> Vec<u8> {
    static BLOCK: OnceLock<Vec<u8>> = OnceLock::new();
    let block = BLOCK.get_or_init(|| zstd::bulk::compress(&text(4 * MIB, 7), 3).unwrap());
    block.iter().copied().cycle().take(len).collect()
}

/// `[content][size]` inputs, shared by all tests.
fn inputs() -> &'static [Vec<Vec<u8>>] {
    static INPUTS: OnceLock<Vec<Vec<Vec<u8>>>> = OnceLock::new();

    INPUTS.get_or_init(|| {
        CONTENTS
            .iter()
            .map(|content| {
                SIZES
                    .iter()
                    .map(|&len| match *content {
                        "random" => random(len, len as u64),
                        "zeros" => vec![0; len],
                        "text" => text(len, len as u64),
                        _ => compressed(len),
                    })
                    .collect()
            })
            .collect()
    })
}

/// Decompresses with the codec crate, independently of `parquet`.
fn decompress(codec: Compression, data: &[u8], len: usize) -> Vec<u8> {
    match codec {
        Compression::SNAPPY => snap::raw::Decoder::new().decompress_vec(data).unwrap(),
        Compression::LZ4_RAW => lz4_flex::block::decompress(data, len).unwrap(),
        Compression::LZ4 => {
            let size = |b: &[u8]| u32::from_be_bytes(b.try_into().unwrap()) as usize;
            assert_eq!(size(&data[..4]), len, "Hadoop frame uncompressed size");
            assert_eq!(size(&data[4..8]), data.len() - 8, "Hadoop frame size");
            lz4_flex::block::decompress(&data[8..], len).unwrap()
        }
        Compression::ZSTD(_) => zstd::bulk::Decompressor::new()
            .unwrap()
            .decompress(data, len)
            .unwrap(),
        Compression::GZIP(_) => {
            let mut decoder = flate2::read::GzDecoder::new(data);
            let mut out = Vec::new();
            decoder.read_to_end(&mut out).unwrap();
            let mut rest = Vec::new();
            decoder.into_inner().read_to_end(&mut rest).unwrap();
            assert!(rest.is_empty(), "one gzip member");
            out
        }
        Compression::BROTLI(_) => {
            let mut out = Vec::new();
            brotli::Decompressor::new(data, 4096)
                .read_to_end(&mut out)
                .unwrap();
            out
        }
        _ => unreachable!("{codec}"),
    }
}

/// Compresses `input` after a prefix into a buffer with exactly
/// `max_compressed_len` spare capacity, checks the buffer was not
/// reallocated and the prefix kept, and returns the compressed bytes.
fn compress_in_place(compressor: &mut Compressor, input: &[u8]) -> Vec<u8> {
    let prefix = b"existing segment bytes";
    let bound = compressor.max_compressed_len(input.len());
    let mut out = Vec::with_capacity(prefix.len() + bound);
    out.extend_from_slice(prefix);
    let (ptr, capacity) = (out.as_ptr(), out.capacity());
    compressor.compress(input, &mut out).unwrap();
    assert_eq!(
        (out.as_ptr(), out.capacity()),
        (ptr, capacity),
        "{}: {} bytes reallocated the output",
        compressor.codec(),
        input.len()
    );
    assert!(out.len() - prefix.len() <= bound);
    assert_eq!(&out[..prefix.len()], prefix);
    out.split_off(prefix.len())
}

fn schema(message: &str) -> Arc<NativeSchemaDescriptor> {
    let descr = SchemaDescriptor::new(Arc::new(parse_message_type(message).unwrap()));
    Arc::new(schema_descriptor_from_parquet(&descr).unwrap())
}

/// The framer options of `parquet`'s default writer properties.
fn default_options() -> FramerOptions {
    let props = WriterProperties::default();
    FramerOptions {
        writer_version: props.writer_version().as_num(),
        created_by: props.created_by().to_string(),
        key_value_metadata: props
            .key_value_metadata()
            .map(|kv| kv.iter().map(key_value_from_parquet).collect()),
        sorting_columns: props
            .sorting_columns()
            .map(|c| c.iter().map(sorting_column_from_parquet).collect()),
        bloom_filter_position: match props.bloom_filter_position() {
            BloomFilterPosition::AfterRowGroup => file::BloomFilterPosition::AfterRowGroup,
            BloomFilterPosition::End => file::BloomFilterPosition::End,
        },
        offset_index_disabled: props.offset_index_disabled(),
        write_path_in_schema: props.write_path_in_schema(),
    }
}

/// A column chunk assembled from pages compressed by this crate.
struct HandChunk {
    bytes: Vec<u8>,
    uncompressed: usize,
    num_values: i64,
    data_page_offset: usize,
    dictionary: bool,
}

impl HandChunk {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            uncompressed: 0,
            num_values: 0,
            data_page_offset: 0,
            dictionary: false,
        }
    }

    /// Appends a page header of `header_len` bytes (already in `bytes`) and
    /// its body, as the column writer counts them.
    fn page(&mut self, header_len: usize, uncompressed_body: usize, body: &[u8]) {
        self.bytes.extend_from_slice(body);
        self.uncompressed += header_len + uncompressed_body;
    }

    /// Closes the chunk of leaf column `column`.
    fn close(
        self,
        column: Arc<ColumnDescriptor>,
        codec: Compression,
        encodings: &[Encoding],
    ) -> Chunk {
        let metadata = ColumnChunkMetaData::new()
            .with_compression(codec.codec())
            .with_encodings(EncodingMask::new_from_encodings(encodings.iter()))
            .with_total_compressed_size(self.bytes.len() as i64)
            .with_total_uncompressed_size(self.uncompressed as i64)
            .with_num_values(self.num_values)
            .with_data_page_offset(self.data_page_offset as i64)
            .with_dictionary_page_offset(self.dictionary.then_some(0));

        let bytes_written = self.bytes.len() as u64;
        let rows_written = self.num_values as u64;
        Chunk {
            close: ColumnCloseResult::new(column, bytes_written, rows_written, metadata),
            bytes: self.bytes,
        }
    }
}

struct Chunk {
    bytes: Vec<u8>,
    close: ColumnCloseResult,
}

fn write_file(descr: &Arc<NativeSchemaDescriptor>, chunks: Vec<Chunk>) -> Bytes {
    let mut out = Vec::new();
    let mut writer = FileFramer::try_new(&mut out, Arc::clone(descr), default_options()).unwrap();

    writer.start_row_group().unwrap();

    for chunk in chunks {
        writer.append_chunk(&[&chunk.bytes], chunk.close).unwrap();
    }

    writer.close_row_group().unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

fn read_all(file: Bytes) -> RecordBatch {
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
    let rows = builder.metadata().file_metadata().num_rows() as usize;
    let batches: Vec<RecordBatch> = builder
        .with_batch_size(rows.max(1))
        .build()
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();

    assert!(batches.len() <= 1);
    batches.into_iter().next().unwrap()
}

/// One data page v1 per `(input, compressed)` of a required
/// `FIXED_LEN_BYTE_ARRAY(1)` leaf `column`, so the page body is exactly the
/// input.
fn flba_chunk(
    column: Arc<ColumnDescriptor>,
    codec: Compression,
    pages: &[(&[u8], Vec<u8>)],
) -> Chunk {
    let mut chunk = HandChunk::new();
    for (input, compressed) in pages {
        let header = DataPageV1Header {
            uncompressed_size: input.len(),
            compressed_size: compressed.len(),
            crc: None,
            num_values: input.len() as u32,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        };

        let header_len = encode_data_page_v1_header(&mut chunk.bytes, &header).unwrap();
        chunk.page(header_len, input.len(), compressed);
        chunk.num_values += input.len() as i64;
    }

    chunk.close(column, codec, &[Encoding::PLAIN])
}

/// For every content and size up to `max_len`: round trip through the codec
/// crate with the compressor reused, then a file of all pages read back by
/// `parquet`.
fn check_codec(codec: Compression, max_len: usize) {
    let mut compressor = Compressor::try_new(codec).unwrap().unwrap();
    assert_eq!(compressor.codec(), codec);
    let descr = schema(
        "message schema {
            required fixed_len_byte_array(1) random;
            required fixed_len_byte_array(1) zeros;
            required fixed_len_byte_array(1) text;
            required fixed_len_byte_array(1) compressed;
        }",
    );

    let mut chunks = Vec::new();
    let mut expected = Vec::new();
    for (column, inputs) in inputs().iter().enumerate() {
        let mut pages = Vec::new();
        for input in inputs.iter().filter(|i| i.len() <= max_len) {
            let compressed = compress_in_place(&mut compressor, input);
            let roundtrip = decompress(codec, &compressed, input.len());
            assert!(
                roundtrip == *input,
                "{codec} {} {}: round trip differs",
                CONTENTS[column],
                input.len()
            );
            pages.push((input.as_slice(), compressed));
        }

        expected.push(
            pages
                .iter()
                .flat_map(|(i, _)| i.iter().copied())
                .collect::<Vec<u8>>(),
        );
        chunks.push(flba_chunk(Arc::clone(descr.column(column)), codec, &pages));
    }

    let batch = read_all(write_file(&descr, chunks));

    for (column, expected) in batch.columns().iter().zip(&expected) {
        let column = column
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();

        assert_eq!(column.null_count(), 0);
        assert!(
            column.value_data() == expected.as_slice(),
            "{codec}: read back differs"
        );
    }
}

macro_rules! codec_tests {
    ($($name:ident: $codec:expr, $max_len:expr;)*) => {
        $(
            #[test]
            fn $name() {
                check_codec($codec, if common::full() { $max_len } else { $max_len.min(MIB) });
            }
        )*
    };
}

// Higher levels are limited to smaller inputs because test builds are not
// optimised, and every codec to 1 MiB without `PAR1_FULL_TESTS`.
codec_tests! {
    snappy: Compression::SNAPPY, 8 * MIB;
    lz4_raw: Compression::LZ4_RAW, 8 * MIB;
    lz4_hadoop: Compression::LZ4, 8 * MIB;
    zstd_default: Compression::ZSTD(Default::default()), 8 * MIB;
    zstd_negative: zstd(-5), 8 * MIB;
    zstd_3: zstd(3), MIB;
    zstd_9: zstd(9), MIB;
    zstd_19: zstd(19), 64 * KIB;
    gzip_default: Compression::GZIP(Default::default()), 8 * MIB;
    gzip_0: gzip(0), MIB;
    gzip_1: gzip(1), MIB;
    gzip_9: gzip(9), MIB;
    brotli_default: Compression::BROTLI(Default::default()), 8 * MIB;
    brotli_0: brotli(0), MIB;
    brotli_5: brotli(5), 64 * KIB;
    brotli_11: brotli(11), 64 * KIB;
}

/// The chunk `ArrowWriter` writes for one required `INT64` column holding
/// `input` as one PLAIN page.
fn reference_chunk(codec: Compression, input: &[u8]) -> Vec<u8> {
    let values = Int64Array::from_iter_values(
        input
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c)),
    );

    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(values)]).unwrap();
    let props = WriterProperties::builder()
        .set_compression(compression_to_parquet(codec).unwrap())
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_data_page_size_limit(usize::MAX)
        .set_data_page_row_count_limit(usize::MAX)
        .set_write_batch_size(usize::MAX)
        .set_max_row_group_row_count(None)
        .build();

    let mut file = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut file, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(file);
    let metadata = ParquetMetaDataReader::new()
        .parse_and_finish(&file)
        .unwrap();

    assert_eq!(metadata.num_row_groups(), 1);
    let column = metadata.row_group(0).column(0);
    let start = column.data_page_offset() as usize;
    file[start..start + column.compressed_size() as usize].to_vec()
}

/// Our page body equals what `ArrowWriter` writes for the same page, header
/// included.
#[test]
fn byte_identical_to_arrow_writer() {
    let codecs = [
        Compression::SNAPPY,
        Compression::LZ4_RAW,
        Compression::LZ4,
        Compression::ZSTD(Default::default()),
        zstd(-5),
        zstd(9),
        Compression::GZIP(Default::default()),
        gzip(0),
        gzip(1),
        gzip(4),
        gzip(9),
        Compression::BROTLI(Default::default()),
        brotli(0),
        brotli(5),
    ];
    let mut differences = Vec::new();
    for codec in codecs {
        let mut compressor = Compressor::try_new(codec).unwrap().unwrap();
        for (content, inputs) in CONTENTS.iter().zip(inputs()) {
            // Sizes around deflate's 32 KiB output windows and the 64 KiB
            // limits of lz4's small table and stored blocks.
            let lens = [
                8,
                96,
                4 * KIB,
                32 * KIB,
                40_000,
                64 * KIB,
                200_000,
                300_008,
                MIB,
            ];

            for len in lens {
                if len == MIB && !common::full() {
                    continue;
                }

                let input = &inputs[4][..len];
                let ours = compress_in_place(&mut compressor, input);
                let mut expected = Vec::new();
                let header = DataPageV1Header {
                    uncompressed_size: input.len(),
                    compressed_size: ours.len(),
                    crc: None,
                    num_values: (input.len() / 8) as u32,
                    encoding: Encoding::PLAIN,
                    def_level_encoding: Encoding::RLE,
                    rep_level_encoding: Encoding::RLE,
                    statistics: None,
                };

                encode_data_page_v1_header(&mut expected, &header).unwrap();
                expected.extend_from_slice(&ours);

                if reference_chunk(codec, input) != expected {
                    differences.push(format!("{codec} {content} {}", input.len()));
                }
            }
        }
    }

    assert!(
        differences.is_empty(),
        "differ from ArrowWriter: {differences:?}"
    );
}

/// The bounds hold for incompressible input at every gzip and brotli level.
#[test]
fn bounds_hold_for_random_input() {
    let sizes = [0, 1, 17, 1000, 64 * KIB + 17, 300 * KIB];
    let mut codecs: Vec<(Compression, usize)> = (0..=9).map(|l| (gzip(l), 300 * KIB)).collect();
    codecs.extend((0..=11).map(|l| (brotli(l), if l < 5 { 300 * KIB } else { 64 * KIB + 17 })));

    for (codec, max_len) in codecs {
        let mut compressor = Compressor::try_new(codec).unwrap().unwrap();
        for &len in sizes.iter().filter(|&&len| len <= max_len) {
            let input = random(len, 99);
            let compressed = compress_in_place(&mut compressor, &input);
            assert!(
                decompress(codec, &compressed, len) == input,
                "{codec} {len}"
            );
        }
    }
}

/// Without spare capacity `out` grows, keeping what it held.
#[test]
fn grows_output_without_spare_capacity() {
    for codec in all_codecs() {
        let mut compressor = Compressor::try_new(codec).unwrap().unwrap();
        for input in [&inputs()[0][3], &inputs()[2][3]] {
            let mut out = b"abc".to_vec();
            out.shrink_to_fit();
            compressor.compress(input, &mut out).unwrap();
            assert_eq!(&out[..3], b"abc");
            assert!(
                decompress(codec, &out[3..], input.len()) == *input,
                "{codec}"
            );
        }
    }
}

fn all_codecs() -> [Compression; 6] {
    [
        Compression::SNAPPY,
        Compression::LZ4_RAW,
        Compression::LZ4,
        Compression::ZSTD(Default::default()),
        Compression::GZIP(Default::default()),
        Compression::BROTLI(Default::default()),
    ]
}

/// One compressor writes 1,000 pages of varying sizes and contents, one
/// after another, into one segment.
#[test]
fn reused_for_1000_pages() {
    for codec in all_codecs() {
        let mut compressor = Compressor::try_new(codec).unwrap().unwrap();
        let mut rng = Rng(42);
        let mut segment = Vec::new();
        let mut pages = Vec::new();
        for page in 0..1000 {
            let len = match page % 100 {
                0 => 200 * KIB + rng.below(KIB),
                1 => 0,
                _ => rng.below(16 * KIB),
            };

            let source = &inputs()[rng.below(CONTENTS.len())][4];
            let offset = rng.below(source.len() - len);
            let input = &source[offset..offset + len];
            let start = segment.len();

            if page % 2 == 0 {
                segment.reserve(compressor.max_compressed_len(len));
            }

            let capacity = segment.capacity();
            compressor.compress(input, &mut segment).unwrap();

            if page % 2 == 0 {
                assert_eq!(segment.capacity(), capacity, "{codec} page {page}");
            }

            pages.push((input, start..segment.len()));
        }

        for (page, (input, range)) in pages.into_iter().enumerate() {
            let roundtrip = decompress(codec, &segment[range], input.len());
            assert!(roundtrip == input, "{codec} page {page} differs");
        }
    }
}

/// Appends the bit-packed hybrid RLE encoding of `values`, padded to a
/// multiple of 8, of bit width 1 or 8.
fn bit_packed(out: &mut Vec<u8>, values: &[u8], bit_width: u8) {
    let groups = values.len().div_ceil(8);
    let mut header = (groups << 1) | 1;
    while header >= 0x80 {
        out.push((header as u8) | 0x80);
        header >>= 7;
    }

    out.push(header as u8);

    for group in values.chunks(8) {
        if bit_width == 1 {
            out.push(group.iter().rev().fold(0, |byte, &v| (byte << 1) | v));
        } else {
            out.extend_from_slice(group);
            out.resize(out.len() + 8 - group.len(), 0);
        }
    }
}

/// A dictionary page, a Data Page v1 (levels and keys compressed together)
/// and a Data Page v2 (only keys compressed) in one chunk, read back by
/// `parquet`.
#[test]
fn page_kinds_read_back() {
    const ROWS: usize = 1000;
    const DISTINCT: usize = 200;
    let descr = schema("message schema { optional int64 v; }");
    let valid = |i: usize| i % 7 != 3;
    let key = |i: usize| ((i * 31 + i / 13) % DISTINCT) as u8;
    let value = |k: u8| i64::from(k) * 1000 - 77;

    let mut codecs = all_codecs().to_vec();
    codecs.extend([zstd(9), gzip(1), brotli(5)]);

    for codec in codecs {
        let mut compressor = Compressor::try_new(codec).unwrap().unwrap();
        let mut chunk = HandChunk::new();
        let mut segment_page = Vec::new();

        let dictionary: Vec<u8> = (0..DISTINCT as u8)
            .flat_map(|k| value(k).to_le_bytes())
            .collect();

        compressor.compress(&dictionary, &mut segment_page).unwrap();
        let header = DictionaryPageHeader {
            uncompressed_size: dictionary.len(),
            compressed_size: segment_page.len(),
            crc: None,
            num_values: DISTINCT as u32,
            encoding: Encoding::PLAIN,
            is_sorted: false,
        };

        let header_len = encode_dictionary_page_header(&mut chunk.bytes, &header).unwrap();
        chunk.page(header_len, dictionary.len(), &segment_page);
        chunk.dictionary = true;
        chunk.data_page_offset = chunk.bytes.len();

        let mut expected = Vec::new();
        for (version, rows) in [(1, 0..ROWS), (2, ROWS..2 * ROWS)] {
            let levels: Vec<u8> = rows.clone().map(|i| u8::from(valid(i))).collect();
            let keys: Vec<u8> = rows.clone().filter(|&i| valid(i)).map(key).collect();
            expected.extend(rows.clone().map(|i| valid(i).then(|| value(key(i)))));
            let mut level_bytes = Vec::new();
            bit_packed(&mut level_bytes, &levels, 1);
            let mut values = vec![8];
            bit_packed(&mut values, &keys, 8);
            let nulls = (levels.len() - keys.len()) as u32;

            segment_page.clear();

            if version == 1 {
                let mut body = (level_bytes.len() as u32).to_le_bytes().to_vec();
                body.extend_from_slice(&level_bytes);
                body.extend_from_slice(&values);
                compressor.compress(&body, &mut segment_page).unwrap();
                let header = DataPageV1Header {
                    uncompressed_size: body.len(),
                    compressed_size: segment_page.len(),
                    crc: None,
                    num_values: ROWS as u32,
                    encoding: Encoding::RLE_DICTIONARY,
                    def_level_encoding: Encoding::RLE,
                    rep_level_encoding: Encoding::RLE,
                    statistics: None,
                };

                let header_len = encode_data_page_v1_header(&mut chunk.bytes, &header).unwrap();
                chunk.page(header_len, body.len(), &segment_page);
            } else {
                segment_page.extend_from_slice(&level_bytes);
                compressor.compress(&values, &mut segment_page).unwrap();
                let uncompressed = level_bytes.len() + values.len();
                let header = DataPageV2Header {
                    uncompressed_size: uncompressed,
                    compressed_size: segment_page.len(),
                    crc: None,
                    num_values: ROWS as u32,
                    num_nulls: nulls,
                    num_rows: ROWS as u32,
                    encoding: Encoding::RLE_DICTIONARY,
                    def_levels_byte_len: level_bytes.len() as u32,
                    rep_levels_byte_len: 0,
                    is_compressed: true,
                    statistics: None,
                };

                let header_len = encode_data_page_v2_header(&mut chunk.bytes, &header).unwrap();
                chunk.page(header_len, uncompressed, &segment_page);
            }

            chunk.num_values += ROWS as i64;
        }

        let chunk = chunk.close(
            Arc::clone(descr.column(0)),
            codec,
            &[Encoding::PLAIN, Encoding::RLE, Encoding::RLE_DICTIONARY],
        );

        let batch = read_all(write_file(&descr, vec![chunk]));
        let expected: ArrayRef = Arc::new(Int64Array::from(expected));
        let column = arrow::compute::cast(batch.column(0), &DataType::Int64).unwrap();
        assert_eq!(column.as_ref(), expected.as_ref(), "{codec}");
    }
}

#[test]
fn uncompressed_and_unsupported() {
    assert!(
        Compressor::try_new(Compression::UNCOMPRESSED)
            .unwrap()
            .is_none()
    );

    assert_eq!(
        Compressor::try_new(Compression::LZO)
            .unwrap_err()
            .to_string(),
        "NYI: The codec type LZO is not supported yet"
    );
}
