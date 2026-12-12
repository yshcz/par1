//! Tests of `par1_compress::Decompressor`: round trips with `Compressor`,
//! pages compressed by `parquet::arrow::ArrowWriter` and by the codec crates,
//! pages read back by `parquet`, the variants of each codec's format, and
//! malformed input.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Write;
use std::mem::MaybeUninit;
use std::sync::Arc;

use arrow::array::{Array, FixedSizeBinaryArray, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use bytes::Bytes;
use par1_compat::{
    compression_to_parquet, key_value_from_parquet, schema_descriptor_from_parquet,
    sorting_column_from_parquet,
};
use par1_compress::{Compressor, Decompressor, MAX_PAGE_LEN, SegmentBuf};
use par1_format::metadata::ColumnChunkMetaData;
use par1_format::page_header::{DataPageV1Header, encode_data_page_v1_header};
use par1_format::schema::{ColumnDescriptor, SchemaDescriptor as NativeSchemaDescriptor};
use par1_format::types::{
    BrotliLevel, Compression, CompressionCodec, Encoding, EncodingMask, GzipLevel, ZstdLevel,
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

/// Counts the allocations of each thread.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
}

fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

// SAFETY: forwards to `System`.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: the caller's guarantees are those of `System`.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: as above.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// xorshift64*.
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
    const WORDS: [&str; 12] = [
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
        "dictionary",
        "null",
    ];
    let mut rng = Rng(seed | 1);
    let mut out = Vec::with_capacity(len + 32);
    while out.len() < len {
        match rng.below(16) {
            0 => out.extend_from_slice(format!("{} ", rng.next() % 100_000).as_bytes()),
            _ => {
                out.extend_from_slice(WORDS[rng.below(WORDS.len())].as_bytes());
                out.push(b' ');
            }
        }
    }

    out.truncate(len);
    out
}

/// Incompressible, highly compressible and text inputs of `len` bytes.
fn contents(len: usize) -> [(&'static str, Vec<u8>); 3] {
    [
        ("random", random(len, len as u64)),
        ("zeros", vec![0; len]),
        ("text", text(len, len as u64)),
    ]
}

fn zstd_level(level: i32) -> Compression {
    Compression::ZSTD(ZstdLevel::try_new(level).unwrap())
}

fn gzip_level(level: u32) -> Compression {
    Compression::GZIP(GzipLevel::try_new(level).unwrap())
}

fn brotli_level(level: u32) -> Compression {
    Compression::BROTLI(BrotliLevel::try_new(level).unwrap())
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

fn compress(codec: Compression, input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    Compressor::try_new(codec)
        .unwrap()
        .unwrap()
        .compress(input, &mut out)
        .unwrap();
    out
}

fn decompressor(codec: impl Into<CompressionCodec>) -> Decompressor {
    Decompressor::try_new(codec).unwrap().unwrap()
}

const PREFIX: &[u8] = b"earlier pages";

/// Decompresses `input` claiming `len` bytes through all four entry points,
/// checks they agree and that a failure leaves the buffers' lengths as they
/// were, and returns the page.
fn outcome(
    d: &mut Decompressor,
    seg: &mut SegmentBuf,
    input: &[u8],
    len: usize,
) -> Option<Vec<u8>> {
    let codec = d.codec();

    let mut vec = PREFIX.to_vec();
    let vec_result = d.decompress(input, len, &mut vec);
    assert_eq!(&vec[..PREFIX.len()], PREFIX, "{codec}");

    seg.clear();
    seg.extend_from_slice(PREFIX);
    let seg_result = d.decompress_buf(input, len, seg);
    assert_eq!(&seg.as_slice()[..PREFIX.len()], PREFIX, "{codec}");

    let mut init = vec![0xA5; len];
    let init_result = d.decompress_into(input, &mut init);

    let mut uninit = Vec::<u8>::with_capacity(len);
    let uninit_result = d
        .decompress_uninit(input, &mut uninit.spare_capacity_mut()[..len])
        .map(|page| page.to_vec());

    match (vec_result, seg_result, init_result, uninit_result) {
        (Ok(()), Ok(()), Ok(()), Ok(page)) => {
            assert_eq!(page.len(), len, "{codec}");
            assert!(vec[PREFIX.len()..] == page, "{codec}: Vec differs");
            assert!(
                seg.as_slice()[PREFIX.len()..] == page,
                "{codec}: SegmentBuf differs"
            );
            assert!(init == page, "{codec}: &mut [u8] differs");
            Some(page)
        }
        (Err(_), Err(_), Err(_), Err(_)) => {
            assert_eq!(vec.len(), PREFIX.len(), "{codec}");
            assert_eq!(seg.len(), PREFIX.len(), "{codec}");
            None
        }
        results => panic!("{codec}: entry points disagree: {results:?}"),
    }
}

/// `input` decompresses to exactly `expected`, and claiming one byte more or
/// less is an error.
fn check(d: &mut Decompressor, seg: &mut SegmentBuf, input: &[u8], expected: &[u8], what: &str) {
    let codec = d.codec();
    let page =
        outcome(d, seg, input, expected.len()).unwrap_or_else(|| panic!("{codec} {what}: failed"));
    assert!(page == expected, "{codec} {what}: differs");

    assert!(
        outcome(d, seg, input, expected.len() + 1).is_none(),
        "{codec} {what}: one byte more"
    );

    if !expected.is_empty() {
        assert!(
            outcome(d, seg, input, expected.len() - 1).is_none(),
            "{codec} {what}: one byte less"
        );
    }
}

#[test]
fn round_trips_with_compressor() {
    let mut codecs = all_codecs().to_vec();
    codecs.extend([zstd_level(-5), zstd_level(9), gzip_level(1), gzip_level(9)]);
    codecs.push(brotli_level(5));
    let mut seg = SegmentBuf::default();

    for codec in codecs {
        let mut compressor = Compressor::try_new(codec).unwrap().unwrap();
        let mut d = decompressor(codec);
        assert_eq!(d.codec(), codec.codec());

        for len in [0, 1, 100, 64 * KIB + 3, MIB] {
            for (content, input) in contents(len) {
                if len == MIB && content == "random" && codec == brotli_level(5) {
                    continue;
                }

                let mut compressed = Vec::new();
                compressor.compress(&input, &mut compressed).unwrap();
                check(
                    &mut d,
                    &mut seg,
                    &compressed,
                    &input,
                    &format!("{content} {len}"),
                );
            }
        }

        // An empty values section of a Data Page v2.
        assert_eq!(outcome(&mut d, &mut seg, &[], 0), Some(Vec::new()));
        assert!(outcome(&mut d, &mut seg, &[], 1).is_none());
    }
}

/// `decompress` writes into spare capacity it does not reallocate, and a
/// `SegmentBuf` reused for 500 pages keeps its allocation.
#[test]
fn reused_for_many_pages() {
    for codec in all_codecs() {
        let mut compressor = Compressor::try_new(codec).unwrap().unwrap();
        let mut d = decompressor(codec);
        let mut rng = Rng(7);
        let source = text(64 * KIB, 3);
        let mut seg = SegmentBuf::with_capacity(64 * KIB);
        let mut vec = Vec::with_capacity(64 * KIB);
        let (seg_ptr, vec_ptr) = (seg.as_ptr(), vec.as_ptr());

        for page in 0..500 {
            let len = if page % 50 == 0 {
                0
            } else {
                rng.below(16 * KIB)
            };
            let offset = rng.below(source.len() - len);
            let input = &source[offset..offset + len];
            let mut compressed = Vec::new();
            compressor.compress(input, &mut compressed).unwrap();

            seg.clear();
            d.decompress_buf(&compressed, len, &mut seg).unwrap();
            assert!(seg.as_slice() == input, "{codec} page {page}");

            vec.clear();
            d.decompress(&compressed, len, &mut vec).unwrap();
            assert!(vec == input, "{codec} page {page}");
        }

        assert_eq!((seg.as_ptr(), vec.as_ptr()), (seg_ptr, vec_ptr), "{codec}");
    }
}

/// After the first page, decompressing a page allocates nothing on the Rust
/// heap, except for `BROTLI`. (zstd allocates with `malloc`; its context is
/// reused.)
#[test]
fn no_allocation_after_warm_up() {
    for codec in all_codecs() {
        let input = text(200 * KIB, 5);
        let compressed = compress(codec, &input);
        let mut d = decompressor(codec);
        let mut seg = SegmentBuf::default();
        let mut vec = Vec::new();
        d.decompress_buf(&compressed, input.len(), &mut seg)
            .unwrap();
        d.decompress(&compressed, input.len(), &mut vec).unwrap();

        let before = allocations();
        for _ in 0..3 {
            seg.clear();
            d.decompress_buf(&compressed, input.len(), &mut seg)
                .unwrap();
            vec.clear();
            d.decompress(&compressed, input.len(), &mut vec).unwrap();
        }

        let allocated = allocations() - before;
        if codec.codec() == CompressionCodec::BROTLI {
            assert!(allocated > 0);
        } else {
            assert_eq!(allocated, 0, "{codec}");
        }

        assert!(seg.as_slice() == input && vec == input, "{codec}");
    }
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

/// The page header `ArrowWriter` writes for one PLAIN page of `len` bytes
/// of a required `INT64` column, without statistics or CRC.
fn int64_header(len: usize, compressed_len: usize) -> Vec<u8> {
    let header = DataPageV1Header {
        uncompressed_size: len,
        compressed_size: compressed_len,
        crc: None,
        num_values: (len / 8) as u32,
        encoding: Encoding::PLAIN,
        def_level_encoding: Encoding::RLE,
        rep_level_encoding: Encoding::RLE,
        statistics: None,
    };

    let mut out = Vec::new();
    encode_data_page_v1_header(&mut out, &header).unwrap();
    out
}

/// The page body `ArrowWriter` compresses for `input` as one PLAIN page of
/// a required `INT64` column.
fn arrow_page(codec: Compression, input: &[u8]) -> Vec<u8> {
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
    let column = metadata.row_group(0).column(0);
    let start = column.data_page_offset() as usize;
    let chunk = &file[start..start + column.compressed_size() as usize];

    // The header is the one whose length leaves the rest as the body.
    for header_len in 1..64 {
        let header = int64_header(input.len(), chunk.len() - header_len);
        if header.len() == header_len && chunk.starts_with(&header) {
            return chunk[header_len..].to_vec();
        }
    }

    panic!("{codec}: no page header found");
}

/// Pages compressed by `ArrowWriter` decompress to the input.
#[test]
fn decompresses_arrow_writer_pages() {
    let mut seg = SegmentBuf::default();
    let mut codecs = all_codecs().to_vec();
    codecs.extend([zstd_level(9), gzip_level(9), brotli_level(9)]);

    for codec in codecs {
        let mut d = decompressor(codec);
        for len in [8, 4 * KIB, 100 * KIB, MIB] {
            for (content, input) in contents(len) {
                if len == MIB && codec == brotli_level(9) {
                    continue;
                }

                let page = arrow_page(codec, &input);
                check(&mut d, &mut seg, &page, &input, &format!("{content} {len}"));
            }
        }
    }
}

fn schema(message: &str) -> Arc<NativeSchemaDescriptor> {
    let descr = SchemaDescriptor::new(Arc::new(parse_message_type(message).unwrap()));
    Arc::new(schema_descriptor_from_parquet(&descr).unwrap())
}

/// Reads with `parquet` a file of one required `FIXED_LEN_BYTE_ARRAY(1)`
/// column of `codec`, with one data page v1 per `(body, uncompressed)`, and
/// returns the values of each page, or `None` if `parquet` fails.
fn read_with_parquet(codec: CompressionCodec, pages: &[(Vec<u8>, usize)]) -> Option<Vec<u8>> {
    let descr = schema("message schema { required fixed_len_byte_array(1) v; }");
    let mut bytes = Vec::new();
    let mut uncompressed = 0;
    let mut num_values = 0;
    for (body, len) in pages {
        let header = DataPageV1Header {
            uncompressed_size: *len,
            compressed_size: body.len(),
            crc: None,
            num_values: *len as u32,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        };

        uncompressed += encode_data_page_v1_header(&mut bytes, &header).unwrap() + len;
        bytes.extend_from_slice(body);
        num_values += *len as i64;
    }

    let mut metadata = ColumnChunkMetaData::default();
    metadata.compression = codec;
    metadata.encodings = EncodingMask::new_from_encodings([Encoding::PLAIN].iter());
    metadata.total_compressed_size = bytes.len() as i64;
    metadata.total_uncompressed_size = uncompressed as i64;
    metadata.num_values = num_values;
    metadata.data_page_offset = 0;
    let column: Arc<ColumnDescriptor> = Arc::clone(descr.column(0));
    let close = ColumnCloseResult::new(column, bytes.len() as u64, num_values as u64, metadata);

    let mut file = Vec::new();
    let mut writer = FileFramer::try_new(&mut file, Arc::clone(&descr), default_options()).unwrap();
    writer.start_row_group().unwrap();
    writer.append_chunk(&[&bytes], close).unwrap();
    writer.close_row_group().unwrap();
    writer.close().unwrap();

    let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(file)).ok()?;
    let reader = builder
        .with_batch_size(num_values.max(1) as usize)
        .build()
        .ok()?;
    let mut values = Vec::new();
    for batch in reader {
        let batch = batch.ok()?;
        let column = batch
            .column(0)
            .as_any()
            .downcast_ref::<FixedSizeBinaryArray>()
            .unwrap();
        values.extend_from_slice(column.value_data());
    }

    Some(values)
}

/// A page in one of its codec's variants.
struct Variant {
    what: &'static str,
    body: Vec<u8>,
    page: Vec<u8>,
    /// Whether `parquet` reads it.
    parquet: bool,
}

fn variant(what: &'static str, body: Vec<u8>, page: &[u8]) -> Variant {
    Variant {
        what,
        body,
        page: page.to_vec(),
        parquet: true,
    }
}

fn gzip_member(part: &[u8], level: u32) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(level));
    encoder.write_all(part).unwrap();
    encoder.finish().unwrap()
}

fn zstd_unsized(part: &[u8]) -> Vec<u8> {
    let mut encoder = zstd::stream::Encoder::new(Vec::new(), 3).unwrap();
    encoder.include_contentsize(false).unwrap();
    encoder.include_checksum(true).unwrap();
    encoder.write_all(part).unwrap();
    encoder.finish().unwrap()
}

fn zstd_skippable() -> Vec<u8> {
    let mut frame = 0x184D_2A53u32.to_le_bytes().to_vec();
    frame.extend_from_slice(&5u32.to_le_bytes());
    frame.extend_from_slice(b"hello");
    frame
}

fn lz4_frame(part: &[u8], info: lz4_flex::frame::FrameInfo) -> Vec<u8> {
    let mut encoder = lz4_flex::frame::FrameEncoder::with_frame_info(info, Vec::new());
    encoder.write_all(part).unwrap();
    encoder.finish().unwrap()
}

/// Hadoop framing of one block per part.
fn hadoop_blocks(parts: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for part in parts {
        let block = lz4_flex::block::compress(part);
        out.extend_from_slice(&(part.len() as u32).to_be_bytes());
        out.extend_from_slice(&(block.len() as u32).to_be_bytes());
        out.extend_from_slice(&block);
    }

    out
}

/// Hadoop framing as `BlockCompressorStream` writes one write larger than
/// its buffer: one block per part, each the uncompressed length of the
/// part and then a chunk per `chunk` bytes of it.
fn hadoop_chunks(parts: &[&[u8]], chunk: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for part in parts {
        out.extend_from_slice(&(part.len() as u32).to_be_bytes());
        for piece in part.chunks(chunk) {
            let block = lz4_flex::block::compress(piece);
            out.extend_from_slice(&(block.len() as u32).to_be_bytes());
            out.extend_from_slice(&block);
        }
    }

    out
}

fn brotli_stream(input: &[u8], quality: u32, lgwin: u32) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut writer = brotli::CompressorWriter::new(&mut out, 4096, quality, lgwin);
        writer.write_all(input).unwrap();
    }

    out
}

/// Pages of `codec` as other writers and codec libraries write them, all
/// of which `parquet` reads too.
fn variants(codec: CompressionCodec) -> Vec<Variant> {
    use lz4_flex::frame::{BlockMode, BlockSize, FrameInfo};

    let input = text(300 * KIB, 11);
    let noise = random(100 * KIB, 12);
    let parts: [&[u8]; 4] = [&input[..1000], &[], &input[1000..80_000], &input[80_000..]];

    match codec {
        CompressionCodec::SNAPPY => {
            let mut encoder = snap::raw::Encoder::new();
            vec![
                variant("snap", encoder.compress_vec(&input).unwrap(), &input),
                variant("random", encoder.compress_vec(&noise).unwrap(), &noise),
            ]
        }
        CompressionCodec::GZIP => {
            let mut encoder = flate2::GzBuilder::new()
                .filename("page.bin")
                .comment("a comment")
                .extra(vec![1, 2, 3, 4])
                .mtime(12345)
                .write(Vec::new(), flate2::Compression::default());
            encoder.write_all(&input).unwrap();

            // FHCRC, which `flate2` does not write.
            let mut with_crc = gzip_member(&input[..5000], 6);
            with_crc[3] |= 0x02;
            let mut crc = flate2::Crc::new();
            crc.update(&with_crc[..10]);
            let crc16 = (crc.sum() as u16).to_le_bytes();
            with_crc.splice(10..10, crc16);

            vec![
                variant("one member", gzip_member(&input, 6), &input),
                variant(
                    "members",
                    parts.iter().flat_map(|p| gzip_member(p, 1)).collect(),
                    &input,
                ),
                variant(
                    "stored",
                    parts.iter().flat_map(|p| gzip_member(p, 0)).collect(),
                    &input,
                ),
                variant("header fields", encoder.finish().unwrap(), &input),
                variant("header CRC", with_crc, &input[..5000]),
            ]
        }
        CompressionCodec::ZSTD => {
            let frame = |part: &[u8]| zstd::bulk::compress(part, 3).unwrap();
            let mut mixed = zstd_unsized(parts[0]);
            mixed.extend(zstd_skippable());
            mixed.extend(frame(parts[2]));
            mixed.extend(zstd_unsized(parts[3]));
            mixed.extend(zstd_skippable());

            vec![
                variant(
                    "frames",
                    parts.iter().flat_map(|p| frame(p)).collect(),
                    &input,
                ),
                variant("no content size", zstd_unsized(&input), &input),
                variant("mixed frames", mixed, &input),
                variant("random", frame(&noise), &noise),
            ]
        }
        CompressionCodec::LZ4_RAW => vec![
            variant("lz4_flex", lz4_flex::block::compress(&input), &input),
            variant("random", lz4_flex::block::compress(&noise), &noise),
        ],
        CompressionCodec::LZ4 => {
            let linked = FrameInfo::new()
                .block_mode(BlockMode::Linked)
                .block_size(BlockSize::Max256KB)
                .block_checksums(true)
                .content_checksum(true)
                .content_size(Some(input.len() as u64));
            let mut frames = lz4_frame(&input[..100_000], FrameInfo::new());
            let mut skippable = frames.clone();
            skippable.extend(zstd_skippable());
            skippable.extend(lz4_frame(&input[100_000..], FrameInfo::new()));
            skippable.extend(zstd_skippable());
            frames.extend(lz4_frame(
                &input[100_000..],
                linked
                    .clone()
                    .content_size(Some(input.len() as u64 - 100_000)),
            ));

            vec![
                variant("Hadoop block", compress(Compression::LZ4, &input), &input),
                variant(
                    "Hadoop blocks",
                    hadoop_blocks(&[parts[0], parts[2], parts[3]]),
                    &input,
                ),
                // `parquet` reads one chunk per block only.
                Variant {
                    parquet: false,
                    ..variant(
                        "Hadoop chunks",
                        hadoop_chunks(&[parts[0], parts[2], parts[3]], 64 * KIB),
                        &input,
                    )
                },
                Variant {
                    parquet: false,
                    ..variant(
                        "Hadoop 256 KiB chunks",
                        hadoop_chunks(&[&input], 256 * KIB),
                        &input,
                    )
                },
                variant("frame", lz4_frame(&input, FrameInfo::new()), &input),
                variant("linked frame", lz4_frame(&input, linked), &input),
                // `parquet` reads only the first frame, and its
                // `lz4_flex::frame` rejects skippable frames.
                Variant {
                    parquet: false,
                    ..variant("frames", frames, &input)
                },
                Variant {
                    parquet: false,
                    ..variant("skippable frames", skippable, &input)
                },
                variant("random frame", lz4_frame(&noise, FrameInfo::new()), &noise),
                variant("raw block", lz4_flex::block::compress(&input), &input),
            ]
        }
        CompressionCodec::BROTLI => vec![
            variant("small window", brotli_stream(&input, 1, 10), &input),
            variant("large window", brotli_stream(&input, 5, 24), &input),
            variant("random", brotli_stream(&noise, 0, 16), &noise),
        ],
        _ => Vec::new(),
    }
}

const CODECS: [CompressionCodec; 6] = [
    CompressionCodec::SNAPPY,
    CompressionCodec::GZIP,
    CompressionCodec::ZSTD,
    CompressionCodec::LZ4_RAW,
    CompressionCodec::LZ4,
    CompressionCodec::BROTLI,
];

/// Each variant decompresses to its page, and `parquet` reads the same
/// values from it, and from pages `Compressor` wrote.
#[test]
fn variants_match_parquet() {
    let mut seg = SegmentBuf::default();
    let mut differences = Vec::new();
    for codec in CODECS {
        let mut d = decompressor(codec);
        let mut pages = variants(codec);
        for (_, input) in contents(70 * KIB) {
            pages.push(variant(
                "Compressor",
                compress(Compression::from(codec), &input),
                &input,
            ));
        }

        for v in pages {
            check(&mut d, &mut seg, &v.body, &v.page, v.what);
            if v.parquet
                && read_with_parquet(codec, &[(v.body, v.page.len())]).as_ref() != Some(&v.page)
            {
                differences.push(format!("{codec} {}", v.what));
            }
        }
    }

    assert!(
        differences.is_empty(),
        "parquet reads otherwise: {differences:?}"
    );
}

/// Small pages in each variant, for the malformed input tests.
fn small_pages(codec: CompressionCodec) -> Vec<Variant> {
    let input = text(700, 21);
    let parts: [&[u8]; 3] = [&input[..100], &input[100..300], &input[300..]];
    let mut pages: Vec<Variant> = contents(600)
        .into_iter()
        .map(|(_, page)| {
            variant(
                "Compressor",
                compress(Compression::from(codec), &page),
                &page,
            )
        })
        .collect();

    match codec {
        CompressionCodec::GZIP => pages.push(variant(
            "members",
            parts.iter().flat_map(|p| gzip_member(p, 6)).collect(),
            &input,
        )),
        CompressionCodec::ZSTD => {
            let mut frames = zstd_unsized(parts[0]);
            frames.extend(zstd_skippable());
            frames.extend(zstd::bulk::compress(parts[1], 1).unwrap());
            frames.extend(zstd_unsized(parts[2]));
            pages.push(variant("frames", frames, &input));
        }
        CompressionCodec::LZ4 => {
            let info = lz4_flex::frame::FrameInfo::new()
                .block_mode(lz4_flex::frame::BlockMode::Linked)
                .content_size(Some(input.len() as u64))
                .block_checksums(true)
                .content_checksum(true);
            pages.push(variant("Hadoop blocks", hadoop_blocks(&parts), &input));
            pages.push(variant("Hadoop chunks", hadoop_chunks(&parts, 70), &input));
            pages.push(variant("frame", lz4_frame(&input, info), &input));
            pages.push(variant(
                "raw block",
                lz4_flex::block::compress(&input),
                &input,
            ));
        }
        _ => {}
    }

    pages
}

#[test]
fn truncated_at_every_prefix() {
    let mut seg = SegmentBuf::default();
    for codec in CODECS {
        let mut d = decompressor(codec);
        for v in small_pages(codec) {
            assert_eq!(
                outcome(&mut d, &mut seg, &v.body, v.page.len()),
                Some(v.page.clone())
            );
            for len in 0..v.body.len() {
                assert!(
                    outcome(&mut d, &mut seg, &v.body[..len], v.page.len()).is_none(),
                    "{codec} {}: {len} of {} bytes",
                    v.what,
                    v.body.len()
                );
            }
        }
    }
}

/// Corrupted pages return either an error or a page of the claimed length,
/// the same through every entry point.
#[test]
fn bit_flips_and_corruption() {
    let mut seg = SegmentBuf::default();
    let mut rng = Rng(99);
    for codec in CODECS {
        let mut d = decompressor(codec);
        for v in small_pages(codec) {
            for _ in 0..200 {
                let mut body = v.body.clone();
                let bit = rng.below(body.len() * 8);
                body[bit / 8] ^= 1 << (bit % 8);
                let _ = outcome(&mut d, &mut seg, &body, v.page.len());

                let mut body = v.body.clone();
                for _ in 0..1 + rng.below(4) {
                    let at = rng.below(body.len());
                    body[at] = rng.next() as u8;
                }

                let _ = outcome(&mut d, &mut seg, &body, v.page.len());
            }

            // Random bytes, at the claimed length and at a large one.
            for _ in 0..50 {
                let body = random(1 + rng.below(64), rng.next());
                let _ = outcome(&mut d, &mut seg, &body, v.page.len());
                let _ = outcome(&mut d, &mut seg, &body, 64 * KIB);
            }
        }
    }
}

/// A huge claimed length with a tiny input fails before allocating, except
/// for `BROTLI`, which has no bound to check.
#[test]
fn huge_claimed_length() {
    for codec in CODECS {
        let mut d = decompressor(codec);
        let body = compress(Compression::from(codec), b"abc");
        for len in [100 * KIB, MAX_PAGE_LEN, MAX_PAGE_LEN + 1, usize::MAX] {
            let mut vec = Vec::new();
            assert!(d.decompress(&body, len, &mut vec).is_err(), "{codec} {len}");
            let mut seg = SegmentBuf::default();
            assert!(
                d.decompress_buf(&body, len, &mut seg).is_err(),
                "{codec} {len}"
            );

            if codec != CompressionCodec::BROTLI || len > MAX_PAGE_LEN {
                assert_eq!((vec.capacity(), seg.capacity()), (0, 0), "{codec} {len}");
            }
        }

        let mut out = [MaybeUninit::uninit(); 4];
        assert!(d.decompress_uninit(&body, &mut out).is_err(), "{codec}");
        assert!(d.decompress_into(&body, &mut [0; 2]).is_err(), "{codec}");
    }
}

fn assert_rejects(codec: CompressionCodec, cases: &[(&str, Vec<u8>, usize)]) {
    let mut d = decompressor(codec);
    let mut seg = SegmentBuf::default();
    for (what, body, len) in cases {
        assert!(
            outcome(&mut d, &mut seg, body, *len).is_none(),
            "{codec} {what}"
        );
    }
}

#[test]
fn hostile_snappy() {
    let valid = compress(Compression::SNAPPY, &text(1000, 1));
    let mut extra = valid.clone();
    extra.push(0);

    assert_rejects(
        CompressionCodec::SNAPPY,
        &[
            ("huge preamble", vec![0xA0, 0x8D, 0x06, 0], 100_000),
            ("bad preamble", vec![0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], 10),
            ("short literal", vec![60, 59 << 2, b'a', b'b'], 60),
            ("copy before start", vec![8, (4 << 2) | 1, 5], 8),
            ("trailing byte", extra, 1000),
        ],
    );
}

#[test]
fn hostile_lz4() {
    let page = text(5000, 2);
    let mut hadoop = compress(Compression::LZ4, &page);
    let mut prefix = |d: u32, c: u32| {
        hadoop[..4].copy_from_slice(&d.to_be_bytes());
        hadoop[4..8].copy_from_slice(&c.to_be_bytes());
        hadoop.clone()
    };

    let len = page.len() as u32;
    let block_len = prefix(len, 0).len() as u32 - 8;
    let frame = |bytes: &[u8]| {
        let mut out = 0x184D_2204u32.to_le_bytes().to_vec();
        out.extend_from_slice(bytes);
        out
    };

    let mut content_size = vec![0x68, 0x40];
    content_size.extend_from_slice(&1001u64.to_le_bytes());
    content_size.extend_from_slice(&[0, 0, 0, 0, 0]);

    let cases = [
        (
            "compressed size past the end",
            prefix(len, block_len + 1),
            5000,
        ),
        (
            "uncompressed size too large",
            prefix(len + 1, block_len),
            5000,
        ),
        ("uncompressed size huge", prefix(u32::MAX, block_len), 5000),
        ("uncompressed size short", prefix(len - 1, block_len), 5000),
        ("frame version", frame(&[0x00, 0x40, 0, 0, 0, 0, 0]), 10),
        (
            "frame dictionary",
            frame(&[0x61, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
            10,
        ),
        (
            "frame block size code",
            frame(&[0x60, 0x30, 0, 0, 0, 0, 0]),
            10,
        ),
        (
            "frame block too large",
            frame(&[0x60, 0x40, 0, 0x01, 0, 0x01, 0]),
            1000,
        ),
        ("frame content size", frame(&content_size), 1000),
        (
            "frame without end mark",
            frame(&[0x60, 0x40, 0, 3, 0, 0, 0x80, b'a', b'b', b'c']),
            3,
        ),
        ("frame truncated", frame(&[]), 10),
        (
            "skippable frame past the end",
            vec![0x50, 0x2A, 0x4D, 0x18, 0xFF, 0xFF, 0xFF, 0xFF],
            10,
        ),
        ("raw block past the end", vec![0xF0, 0xFF, 0xFF], 300),
    ];

    assert_rejects(CompressionCodec::LZ4, &cases);

    // Empty Hadoop blocks hold an empty page however many there are.
    let mut d = decompressor(CompressionCodec::LZ4);
    let mut seg = SegmentBuf::default();
    assert_eq!(
        outcome(&mut d, &mut seg, &vec![0; 8000], 0),
        Some(Vec::new())
    );
}

/// Hadoop chunks that do not add up to their block, or the page.
#[test]
fn hostile_lz4_hadoop_chunks() {
    let page = text(3000, 6);
    let valid = hadoop_chunks(&[&page], 1000);
    let with_len = |block_len: u32| {
        let mut body = valid.clone();
        body[..4].copy_from_slice(&block_len.to_be_bytes());
        body
    };

    let mut empty_chunk = 3000u32.to_be_bytes().to_vec();
    empty_chunk.extend_from_slice(&[0; 4]);
    empty_chunk.extend_from_slice(&valid[4..]);

    assert_rejects(
        CompressionCodec::LZ4,
        &[
            ("block longer than its chunks", with_len(3001), 3001),
            ("block shorter than its chunks", with_len(2999), 2999),
            ("chunks past the block", with_len(2000), 2000),
            ("chunks past the block, page claimed", with_len(2000), 3000),
            ("empty chunk", empty_chunk, 3000),
            ("truncated", valid[..valid.len() - 1].to_vec(), 3000),
            ("claim too long", valid.clone(), 3001),
            ("claim too short", valid.clone(), 2999),
        ],
    );
}

/// A frame whose header, block or content checksum does not match is
/// rejected.
#[test]
fn lz4_frame_checksums() {
    use lz4_flex::frame::FrameInfo;

    let page = text(3000, 7);
    let frame = lz4_frame(
        &page,
        FrameInfo::new()
            .block_checksums(true)
            .content_checksum(true),
    );

    // Magic, FLG, BD, the header checksum, one block (its length, data and
    // checksum), the end mark and the content checksum.
    assert_eq!(frame[4] & 0x08, 0, "a content size");
    let block_len = u32::from_le_bytes(frame[7..11].try_into().unwrap()) & 0x7FFF_FFFF;
    let block_end = 11 + block_len as usize;
    assert_eq!(frame.len(), block_end + 12);

    // Incompressible: the block is stored, so any byte of it is content.
    let noise = random(3000, 8);
    let stored = lz4_frame(&noise, FrameInfo::new().content_checksum(true));
    assert_ne!(stored[10] & 0x80, 0, "a compressed block");

    let mut d = decompressor(CompressionCodec::LZ4);
    let mut seg = SegmentBuf::default();
    check(
        &mut d,
        &mut seg,
        &frame,
        &page,
        "block and content checksums",
    );
    check(&mut d, &mut seg, &stored, &noise, "content checksum");

    let flip = |frame: &[u8], at: usize| {
        let mut body = frame.to_vec();
        body[at] ^= 1;
        body
    };

    assert_rejects(
        CompressionCodec::LZ4,
        &[
            ("header checksum", flip(&frame, 6), 3000),
            ("block checksum", flip(&frame, block_end), 3000),
            ("block data", flip(&frame, 20), 3000),
            ("content checksum", flip(&frame, frame.len() - 1), 3000),
            ("stored content", flip(&stored, 1000), 3000),
            (
                "stored content checksum",
                flip(&stored, stored.len() - 2),
                3000,
            ),
        ],
    );
}

#[test]
fn hostile_zstd() {
    let frame = zstd::bulk::compress(&text(1000, 3), 3).unwrap();
    let with = |tail: &[u8]| [frame.as_slice(), tail].concat();

    assert_rejects(
        CompressionCodec::ZSTD,
        &[
            ("garbage after the frame", with(&[1, 2, 3]), 1000),
            ("zeros after the frame", with(&[0; 8]), 1000),
            ("frame twice", with(&frame), 1000),
            ("not a frame", b"hello, world".to_vec(), 12),
            ("unsized frame short", zstd_unsized(&text(1000, 3)), 999),
            ("unsized frame long", zstd_unsized(&text(1000, 3)), 1001),
        ],
    );
}

#[test]
fn hostile_gzip() {
    let page = text(2000, 4);
    let member = gzip_member(&page, 6);
    let edit = |at: usize, xor: u8| {
        let mut body = member.clone();
        body[at] ^= xor;
        body
    };

    let n = member.len();
    let mut extra_len = member[..10].to_vec();
    extra_len[3] = 0x04;
    extra_len.extend_from_slice(&[0xFF, 0xFF, 1, 2, 3]);
    let mut unterminated = member[..10].to_vec();
    unterminated[3] = 0x08;
    unterminated.extend_from_slice(b"name");
    let mut header_crc = member.clone();
    header_crc[3] |= 0x02;
    header_crc.splice(10..10, [0, 0]);

    assert_rejects(
        CompressionCodec::GZIP,
        &[
            ("reserved flag", edit(3, 0x20), 2000),
            ("not deflate", edit(2, 1), 2000),
            ("bad magic", edit(0, 1), 2000),
            ("extra field past the end", extra_len, 2000),
            ("unterminated file name", unterminated, 2000),
            ("header CRC", header_crc, 2000),
            ("CRC-32", edit(n - 8, 1), 2000),
            ("length", edit(n - 4, 1), 2000),
            (
                "trailing magic",
                [member.as_slice(), &[0x1f, 0x8b]].concat(),
                2000,
            ),
            (
                "trailing zeros",
                [member.as_slice(), &[0; 10]].concat(),
                2000,
            ),
            (
                "two members, one claimed",
                [member.as_slice(), &member].concat(),
                2000,
            ),
        ],
    );
}

/// A page of 5,000 empty members claiming the most their 100,000 bytes
/// could hold fails (the unit tests check that it is zero-filled at most
/// once), and holds an empty page.
#[test]
fn many_empty_gzip_members() {
    let members = gzip_member(&[], 6).repeat(5000);
    assert_eq!(members.len(), 100_000);
    let mut d = decompressor(CompressionCodec::GZIP);
    let len = members.len() * 1032;
    assert!(d.decompress(&members, len, &mut Vec::new()).is_err());
    assert!(
        d.decompress_buf(&members, len, &mut SegmentBuf::default())
            .is_err()
    );

    let mut seg = SegmentBuf::default();
    assert_eq!(outcome(&mut d, &mut seg, &members, 0), Some(Vec::new()));
}

/// Pages near the largest expansion of each codec decompress: a bound
/// tightened by mistake fails here. They expand 21.3 (Snappy), 254.9 (LZ4),
/// 1027.5 (deflate) and 32202 (ZSTD) times.
#[test]
fn pages_near_the_expansion_bounds() {
    let mut pages: Vec<(CompressionCodec, Vec<u8>, Vec<u8>, usize)> = Vec::new();

    // Snappy (22): one literal, then copies of 64 bytes, 3 bytes each.
    let copies = 10_000;
    let len = 1 + 64 * copies;
    let mut snappy = Vec::new();
    let mut n = len;
    while n >= 0x80 {
        snappy.push(n as u8 | 0x80);
        n >>= 7;
    }
    snappy.push(n as u8);
    snappy.extend_from_slice(&[0x00, b'a']);
    for _ in 0..copies {
        snappy.extend_from_slice(&[(63 << 2) | 2, 1, 0]);
    }
    pages.push((CompressionCodec::SNAPPY, snappy, vec![b'a'; len], 21));

    // LZ4 (255): one literal and one match as long as its length bytes make
    // it, then an empty last sequence.
    let len = 4 * MIB;
    let mut lz4 = vec![0x1F, b'a', 1, 0];
    let mut extension = len - 1 - 19;
    while extension >= 255 {
        lz4.push(255);
        extension -= 255;
    }
    lz4.extend_from_slice(&[extension as u8, 0x00]);
    let mut hadoop = (len as u32).to_be_bytes().to_vec();
    hadoop.extend_from_slice(&(lz4.len() as u32).to_be_bytes());
    hadoop.extend_from_slice(&lz4);
    let page = vec![b'a'; len];
    pages.push((CompressionCodec::LZ4_RAW, lz4.clone(), page.clone(), 254));
    pages.push((CompressionCodec::LZ4, lz4, page.clone(), 254));
    pages.push((CompressionCodec::LZ4, hadoop, page, 254));

    // Deflate (1032): zeros, as zlib-rs compresses them.
    let zeros = vec![0; 16 * MIB];
    pages.push((CompressionCodec::GZIP, gzip_member(&zeros, 9), zeros, 1027));

    // ZSTD (32768): a frame of 128 RLE blocks of 128 KiB, 4 bytes each.
    let blocks = 128;
    let len = blocks * 128 * KIB;
    let mut zstd = vec![0x28, 0xB5, 0x2F, 0xFD, 0xA0];
    zstd.extend_from_slice(&(len as u32).to_le_bytes());
    for block in 0..blocks {
        let header = ((128 * KIB as u32) << 3) | (1 << 1) | u32::from(block == blocks - 1);
        zstd.extend_from_slice(&header.to_le_bytes()[..3]);
        zstd.push(b'a');
    }
    pages.push((CompressionCodec::ZSTD, zstd, vec![b'a'; len], 32200));

    let mut seg = SegmentBuf::default();
    for (codec, body, page, floor) in pages {
        assert!(
            page.len() > body.len() * floor,
            "{codec}: {} times",
            page.len() / body.len()
        );
        let mut d = decompressor(codec);
        check(&mut d, &mut seg, &body, &page, "near the bound");
    }
}

/// An empty `Vec` or `SegmentBuf` grows to exactly the page, and one that
/// holds pages grows amortized.
#[test]
fn appending_pages_grows_amortized() {
    let page = text(1000, 9);
    for codec in all_codecs() {
        let body = compress(codec, &page);
        let mut d = decompressor(codec);
        let mut vec = Vec::new();
        let mut seg = SegmentBuf::default();
        d.decompress(&body, page.len(), &mut vec).unwrap();
        d.decompress_buf(&body, page.len(), &mut seg).unwrap();
        assert_eq!((vec.capacity(), seg.capacity()), (1000, 1000), "{codec}");

        let before = allocations();
        for _ in 1..256 {
            d.decompress(&body, page.len(), &mut vec).unwrap();
            d.decompress_buf(&body, page.len(), &mut seg).unwrap();
        }

        let allocated = allocations() - before;
        if codec.codec() != CompressionCodec::BROTLI {
            assert!(allocated <= 2 * 9, "{codec}: {allocated}");
        }

        let pages = page.repeat(256);
        assert!(vec == pages && seg.as_slice() == pages, "{codec}");
    }
}

#[test]
fn hostile_brotli() {
    let page = text(2000, 5);
    let stream = brotli_stream(&page, 5, 22);

    assert_rejects(
        CompressionCodec::BROTLI,
        &[
            ("trailing byte", [stream.as_slice(), &[0]].concat(), 2000),
            ("stream twice", [stream.as_slice(), &stream].concat(), 4000),
            ("empty", Vec::new(), 2000),
            ("garbage", random(100, 1), 2000),
        ],
    );
}

#[test]
fn uncompressed_and_unsupported() {
    assert!(
        Decompressor::try_new(CompressionCodec::UNCOMPRESSED)
            .unwrap()
            .is_none()
    );

    assert_eq!(
        Decompressor::try_new(CompressionCodec::LZO)
            .unwrap_err()
            .to_string(),
        "NYI: The codec type LZO is not supported yet"
    );

    assert!(
        CompressionCodec::try_from(8)
            .unwrap_err()
            .to_string()
            .contains('8')
    );

    let d = decompressor(Compression::GZIP(Default::default()));
    assert_eq!(d.codec(), CompressionCodec::GZIP);
    assert!(format!("{d:?}").contains("GZIP"));
}

/// The reader's per-page pattern: one `SegmentBuf` cleared per page, so the
/// zero-fill of the codecs that need it happens only on the first page.
#[test]
fn segment_buf_keeps_its_high_water_mark() {
    let input = text(100 * KIB, 8);
    for codec in CODECS {
        let body = compress(Compression::from(codec), &input);
        let mut d = decompressor(codec);
        let mut seg = SegmentBuf::default();
        for _ in 0..3 {
            seg.clear();
            d.decompress_buf(&body, input.len(), &mut seg).unwrap();
            assert!(seg.as_slice() == input, "{codec}");
        }

        // A shorter page after a longer one, then the longer one again.
        seg.clear();
        d.decompress_buf(
            &compress(Compression::from(codec), &input[..10]),
            10,
            &mut seg,
        )
        .unwrap();
        assert_eq!(seg.as_slice(), &input[..10]);
        seg.clear();
        d.decompress_buf(&body, input.len(), &mut seg).unwrap();
        assert!(seg.as_slice() == input, "{codec}");
    }
}
