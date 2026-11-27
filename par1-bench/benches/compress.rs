//! Compresses one page per iteration, as `parquet` does
//! (`compress/<codec>/<input>/reference_style`) and with
//! `par1_compress::Compressor` (`compress/<codec>/<input>/new`).
//!
//! `reference_style` repeats what `parquet`'s column writer does for a Data
//! Page v1: the codec of `parquet/src/compression.rs`, created once per
//! column chunk (so zstd's and snappy's contexts are reused, lz4's hash table
//! and the gzip and brotli encoders are not), writing into a fresh
//! `Vec::with_capacity(uncompressed_size)` that is shrunk to fit. `new` reuses
//! one compressor and writes into a buffer that already has
//! `max_compressed_len` spare capacity, as a chunk segment will.
//!
//! Inputs: `plain_i64` (1 MiB of PLAIN random `i64`), `plain_strings`
//! (1 MiB of PLAIN 32-byte ASCII strings, 4,096 distinct), `dict_keys`
//! (RLE_DICTIONARY data of 20,000 bit-packed 12-bit keys, about 30 KB) and
//! `i64_20k` (20,000 PLAIN `i64` timestamps with random gaps, 160 KB).
//! `PAR1_BENCH_PAGE_BYTES` overrides the 1 MiB and `PAR1_BENCH_ROWS` the 20,000,
//! e.g. for a smoke test.

use std::hint::black_box;
use std::io::{Cursor, Write};

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use par1_compress::Compressor;
use par1_format::types::Compression;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn inputs() -> Vec<(&'static str, Vec<u8>)> {
    let page_bytes = env("PAR1_BENCH_PAGE_BYTES", 1 << 20);
    let rows = env("PAR1_BENCH_ROWS", 20_000);
    let mut rng = StdRng::seed_from_u64(42);

    let plain_i64: Vec<u8> = (0..page_bytes / 8)
        .flat_map(|_| rng.random::<i64>().to_le_bytes())
        .collect();

    const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let distinct: Vec<Vec<u8>> = (0..4096)
        .map(|_| {
            (0..32)
                .map(|_| CHARS[rng.random_range(0..CHARS.len())])
                .collect()
        })
        .collect();

    let mut plain_strings = Vec::with_capacity(page_bytes);
    while plain_strings.len() + 36 <= page_bytes {
        let value = &distinct[rng.random_range(0..distinct.len())];
        plain_strings.extend_from_slice(&(value.len() as u32).to_le_bytes());
        plain_strings.extend_from_slice(value);
    }

    // Bit width, then one bit-packed run of groups of 8 keys.
    let mut dict_keys = vec![12];
    let mut header = ((rows.div_ceil(8)) << 1) | 1;
    while header >= 0x80 {
        dict_keys.push(header as u8 | 0x80);
        header >>= 7;
    }

    dict_keys.push(header as u8);
    let mut bits = 0u64;
    let mut filled = 0;
    for _ in 0..rows.div_ceil(8) * 8 {
        bits |= rng.random_range(0..4096u64) << filled;
        filled += 12;

        while filled >= 8 {
            dict_keys.push(bits as u8);
            bits >>= 8;
            filled -= 8;
        }
    }

    let mut timestamp = 1_700_000_000_000_000i64;
    let i64_20k: Vec<u8> = (0..rows)
        .flat_map(|_| {
            timestamp += rng.random_range(0..1000);
            timestamp.to_le_bytes()
        })
        .collect();

    vec![
        ("plain_i64", plain_i64),
        ("plain_strings", plain_strings),
        ("dict_keys", dict_keys),
        ("i64_20k", i64_20k),
    ]
}

/// The codec of `parquet/src/compression.rs`, as its column writer uses it.
enum Reference {
    Snappy(Box<snap::raw::Encoder>),
    Zstd(zstd::bulk::Compressor<'static>),
    Lz4Raw,
    Lz4Hadoop,
    Gzip(u32),
    Brotli(u32),
}

impl Reference {
    fn new(codec: Compression) -> Self {
        match codec {
            Compression::SNAPPY => Self::Snappy(Box::new(snap::raw::Encoder::new())),
            Compression::ZSTD(level) => {
                Self::Zstd(zstd::bulk::Compressor::new(level.compression_level()).unwrap())
            }
            Compression::LZ4_RAW => Self::Lz4Raw,
            Compression::LZ4 => Self::Lz4Hadoop,
            Compression::GZIP(level) => Self::Gzip(level.compression_level()),
            Compression::BROTLI(level) => Self::Brotli(level.compression_level()),
            _ => unreachable!(),
        }
    }

    fn lz4_raw(input: &[u8], out: &mut Vec<u8>) {
        let offset = out.len();
        out.resize(
            offset + lz4_flex::block::get_maximum_output_size(input.len()),
            0,
        );
        let n = lz4_flex::block::compress_into(input, &mut out[offset..]).unwrap();
        out.truncate(offset + n);
    }

    fn compress(&mut self, input: &[u8], out: &mut Vec<u8>) {
        match self {
            Self::Snappy(encoder) => {
                let len = out.len();
                out.resize(len + snap::raw::max_compress_len(input.len()), 0);
                let n = encoder.compress(input, &mut out[len..]).unwrap();
                out.truncate(len + n);
            }
            Self::Zstd(compressor) => {
                let offset = out.len();
                out.reserve(zstd::zstd_safe::compress_bound(input.len()));
                let mut cursor = Cursor::new(out);
                cursor.set_position(offset as u64);
                compressor.compress_to_buffer(input, &mut cursor).unwrap();
            }
            Self::Lz4Raw => Self::lz4_raw(input, out),
            Self::Lz4Hadoop => {
                let offset = out.len();
                out.resize(offset + 8, 0);
                Self::lz4_raw(input, out);
                let compressed = (out.len() - offset - 8) as u32;
                out[offset..offset + 4].copy_from_slice(&(input.len() as u32).to_be_bytes());
                out[offset + 4..offset + 8].copy_from_slice(&compressed.to_be_bytes());
            }
            Self::Gzip(level) => {
                let mut encoder =
                    flate2::write::GzEncoder::new(out, flate2::Compression::new(*level));
                encoder.write_all(input).unwrap();
                encoder.try_finish().unwrap();
            }
            Self::Brotli(quality) => {
                let mut encoder = brotli::CompressorWriter::new(out, 4096, *quality, 22);
                encoder.write_all(input).unwrap();
                encoder.flush().unwrap();
            }
        }
    }

    /// One Data Page v1 as `GenericColumnWriter::add_data_page` compresses it.
    fn page(&mut self, input: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(input.len());
        self.compress(input, &mut out);
        out.shrink_to_fit();
        out
    }
}

fn bench(c: &mut Criterion) {
    let codecs = [
        ("snappy", Compression::SNAPPY),
        ("lz4_raw", Compression::LZ4_RAW),
        ("lz4", Compression::LZ4),
        ("zstd", Compression::ZSTD(Default::default())),
        ("gzip", Compression::GZIP(Default::default())),
        ("brotli", Compression::BROTLI(Default::default())),
    ];
    let inputs = inputs();

    for (codec_name, codec) in codecs {
        for (input_name, input) in &inputs {
            let mut reference = Reference::new(codec);
            let mut compressor = Compressor::try_new(codec).unwrap().unwrap();
            let mut out = Vec::with_capacity(compressor.max_compressed_len(input.len()));
            compressor.compress(input, &mut out).unwrap();
            let expected = reference.page(input);
            assert_eq!(out, expected, "{codec_name} {input_name}");
            println!(
                "size compress/{codec_name}/{input_name} uncompressed={} compressed={}",
                input.len(),
                out.len()
            );

            let mut group = c.benchmark_group(format!("compress/{codec_name}/{input_name}"));
            group.throughput(Throughput::Bytes(input.len() as u64));
            group.bench_function("reference_style", |b| {
                b.iter(|| black_box(reference.page(black_box(input))));
            });

            group.bench_function("new", |b| {
                b.iter(|| {
                    out.clear();
                    compressor.compress(black_box(input), &mut out).unwrap();
                    black_box(out.len())
                });
            });

            group.finish();
        }
    }
}

criterion_group!(benches, bench);
criterion_main!(benches);
