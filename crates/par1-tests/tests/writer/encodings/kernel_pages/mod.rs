//! Tests of the kernels of `par1_kernel`: byte identity with
//! the pages `parquet::arrow::ArrowWriter` writes, files of hand-built pages
//! read back by `parquet`, independence of how values are split into runs,
//! reuse across pages, and size bounds and estimates.
//!
//! `cross_read_with_duckdb` is ignored by default: it needs the DuckDB
//! command line (`DUCKDB`, default `duckdb`) and writes its files to
//! `PAR1_DUCKDB_DIR` (default a directory under the system temporary one).

use crate::helpers::invariants::raw;

use std::ops::Range;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use bytes::Bytes;
use par1_arrow::writer::{DataPageVersion, Encoding, ParquetWriter, StatisticsLevel, WriteOptions};
use par1_tests::reference::write_reference_file;
use parquet::basic::Encoding as PqEncoding;
use parquet::file::metadata::ParquetMetaDataReader;

/// Named datasets of `$n` integers of type `$t` (random, sorted, extremes,
/// wrapping, bursty, ...). Defined before the submodules, which use it.
macro_rules! int_patterns {
    ($t:ty, $n:expr, $rng:expr) => {{
        let n: usize = $n;
        let rng: &mut Rng = $rng;
        let (min, max) = (<$t>::MIN, <$t>::MAX);
        let mut sorted = Vec::with_capacity(n);
        let mut v: $t = -(n as $t).wrapping_mul(3);
        for _ in 0..n {
            v = v.wrapping_add(rng.below(1000) as $t);
            sorted.push(v);
        }
        let wrap = [max, min, max - 1, min + 1, 0, -1, min, min, max, max];
        vec![
            (
                "random",
                (0..n).map(|_| rng.next() as $t).collect::<Vec<$t>>(),
            ),
            ("sorted", sorted),
            (
                "small_range",
                (0..n).map(|_| rng.below(1000) as $t - 500).collect(),
            ),
            ("constant", vec![42; n]),
            ("zeros", vec![0; n]),
            (
                "descending",
                (0..n).map(|i| (n - i) as $t * 3 - 7).collect(),
            ),
            (
                "extremes",
                (0..n).map(|i| if i % 2 == 0 { min } else { max }).collect(),
            ),
            ("wrapping", (0..n).map(|i| wrap[i % wrap.len()]).collect()),
            (
                "outlier",
                (0..n)
                    .map(|i| match i % 97 {
                        13 => max,
                        50 => min,
                        _ => rng.below(64) as $t,
                    })
                    .collect(),
            ),
            (
                "bursty",
                (0..n)
                    .map(|i| {
                        if (i / 40) % 3 == 0 {
                            rng.next() as $t
                        } else {
                            i as $t
                        }
                    })
                    .collect(),
            ),
        ]
    }};
}

mod byte_array;
mod byte_stream_split;
mod delta;
mod errors;
mod hand_built;
mod nullable;
mod reuse;
mod rle_boolean;

/// xorshift64*: fast enough in unoptimised test builds.
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    fn bool(&mut self, p_true: f64) -> bool {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64 <= p_true
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn base_options(version: DataPageVersion) -> WriteOptions {
    WriteOptions::new()
        .with_data_page_version(version)
        .with_dictionary(false)
        .with_statistics(StatisticsLevel::None)
        .with_data_page_bytes(usize::MAX)
        .with_data_page_rows(usize::MAX)
        .with_max_row_group_rows(None)
}

fn options(encoding: Encoding, version: DataPageVersion) -> WriteOptions {
    base_options(version).with_encoding(encoding)
}

fn write_reference(array: &ArrayRef, nullable: bool, options: &WriteOptions) -> Bytes {
    let field = Field::new("v", array.data_type().clone(), nullable);
    let schema = Arc::new(Schema::new(vec![field]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(array)]).unwrap();
    write_reference_file(&schema, &[batch], Some(options)).unwrap()
}

fn write_par1(array: &ArrayRef, nullable: bool, options: &WriteOptions) -> Bytes {
    let field = Field::new("v", array.data_type().clone(), nullable);
    let schema = Arc::new(Schema::new(vec![field]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(array)]).unwrap();
    let mut file = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut file, schema, options.clone()).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    Bytes::from(file)
}

/// The encoding and values of the single data page in `file`, without its levels.
fn page_values(file: &Bytes, data_type: &DataType, nullable: bool) -> (Encoding, Vec<u8>) {
    let metadata = ParquetMetaDataReader::new().parse_and_finish(file).unwrap();

    assert_eq!(metadata.num_row_groups(), 1);
    let column = metadata.row_group(0).column(0);
    let pages = raw::chunk_pages(file, column).unwrap();
    let data: Vec<_> = pages
        .iter()
        .filter(|p| p.page_type == raw::DATA_PAGE || p.page_type == raw::DATA_PAGE_V2)
        .collect();

    assert_eq!(data.len(), 1, "one data page");
    let page = data[0];
    let body = &page.body[..];
    let values = match page.v2 {
        Some(v2) => &body[(v2.def_len + v2.rep_len) as usize..],
        None if nullable => {
            let len = u32::from_le_bytes(body[..4].try_into().unwrap()) as usize;
            &body[4 + len..]
        }
        None => body,
    };

    let encodings: Vec<PqEncoding> = column.encodings().collect();
    let encoding = *encodings
        .iter()
        .find(|e| **e != PqEncoding::RLE || data_type == &DataType::Boolean)
        .unwrap();

    (
        Encoding::try_from(encoding as i32).unwrap(),
        values.to_vec(),
    )
}

/// The encoding and the values of the one data page `par1`'s writer writes for
/// `array` with `options`, without its levels.
fn par1_values(array: &ArrayRef, nullable: bool, options: &WriteOptions) -> (Encoding, Vec<u8>) {
    let file = write_par1(array, nullable, options);
    page_values(&file, array.data_type(), nullable)
}

/// The encoding and the values of the one data page `ArrowWriter` writes for
/// `array` with `options`, without its levels.
fn reference_values(
    array: &ArrayRef,
    nullable: bool,
    options: &WriteOptions,
) -> (Encoding, Vec<u8>) {
    let file = write_reference(array, nullable, options);
    page_values(&file, array.data_type(), nullable)
}

#[derive(Debug, Clone, Copy)]
enum Chunking {
    Whole,
    Ones,
    Random(u64),
}

const CHUNKINGS: [Chunking; 3] = [Chunking::Whole, Chunking::Ones, Chunking::Random(7)];

fn chunks(n: usize, chunking: Chunking) -> Vec<Range<usize>> {
    let mut out = vec![];
    let mut at = 0;
    let mut rng = Rng::new(match chunking {
        Chunking::Random(seed) => seed ^ n as u64,
        _ => 0,
    });

    while at < n {
        let len = match chunking {
            Chunking::Whole => n,
            Chunking::Ones => 1,
            Chunking::Random(_) => match rng.below(4) {
                0 => 0,
                1 => 1 + rng.below(3),
                2 => 1 + rng.below(70),
                _ => 1 + rng.below(700),
            },
        };

        let end = (at + len).min(n);
        out.push(at..end);
        at = end;
    }

    if out.is_empty() {
        out.push(0..0);
    }

    out
}
