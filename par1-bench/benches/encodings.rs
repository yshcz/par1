//! Benchmarks of the kernels of `par1_kernel`.
//!
//! Groups are `<encoding>/<dataset>/{reference,new}`. `reference` writes the
//! dataset as one required column with `parquet::arrow::ArrowWriter`, with
//! the encoding forced, no dictionary and no statistics, into memory: its
//! encoders are not public, so this includes the column writer, page headers
//! and the file footer. `new` encodes the same values with the kernel, in
//! pages of at most 20,000 values and 1 MiB of value bytes (the defaults of
//! `WriterProperties`), into one buffer reserved beforehand.
//!
//! `PAR1_BENCH_ROWS` overrides the number of values per dataset (default 1,048,576).

use std::hint::black_box;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array,
    RecordBatch,
};
use arrow::datatypes::{Field, Schema};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use par1_kernel::byte_stream_split::ByteStreamSplitEncoder;
use par1_kernel::delta::{
    DeltaBitPackEncoder, DeltaByteArrayEncoder, DeltaInt, DeltaLayout, DeltaLengthEncoder,
};
use par1_kernel::rle::RleBoolEncoder;
use parquet::arrow::ArrowWriter;
use parquet::basic::Encoding;
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const PAGE_VALUES: usize = 20_000;
const PAGE_BYTES: usize = 1 << 20;

fn rows() -> usize {
    std::env::var("PAR1_BENCH_ROWS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1 << 20)
}

fn reference(array: &ArrayRef, encoding: Encoding) -> usize {
    let props = WriterProperties::builder()
        .set_writer_version(WriterVersion::PARQUET_2_0)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::None)
        .set_encoding(encoding)
        .build();

    let field = Field::new("v", array.data_type().clone(), false);
    let schema = Arc::new(Schema::new(vec![field]));
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(array)]).unwrap();
    let mut out = Vec::with_capacity(1 << 24);
    let mut writer = ArrowWriter::try_new(&mut out, schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    out.len()
}

fn bench_pair(
    c: &mut Criterion,
    name: &str,
    array: &ArrayRef,
    encoding: Encoding,
    mut new: impl FnMut(&mut Vec<u8>),
) {
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements(array.len() as u64));
    let reference_len = reference(array, encoding);
    let mut out = Vec::new();
    new(&mut out);

    // Encoded sizes for parity checks, printed once per dataset
    eprintln!(
        "{name}: reference file {reference_len} bytes, new pages {} bytes",
        out.len()
    );
    group.bench_function("reference", |b| {
        b.iter(|| reference(black_box(array), encoding))
    });

    group.bench_function("new", |b| {
        b.iter(|| {
            out.clear();
            new(&mut out);
            black_box(out.len())
        })
    });

    group.finish();
}

/// Pages of fixed-width values: `(start, end)` of each.
fn fixed_pages(n: usize, width: usize) -> Vec<(usize, usize)> {
    let per_page = PAGE_VALUES.min(PAGE_BYTES / width).max(1);
    (0..n)
        .step_by(per_page)
        .map(|s| (s, (s + per_page).min(n)))
        .collect()
}

fn int_datasets<T: Copy>(
    n: usize,
    rng: &mut StdRng,
    from: impl Fn(i64) -> T,
) -> Vec<(&'static str, Vec<T>)> {
    let mut v = 0i64;
    let sorted = (0..n)
        .map(|_| {
            v += rng.random_range(0..1000);
            from(v)
        })
        .collect();

    vec![
        ("sorted", sorted),
        ("random", (0..n).map(|_| from(rng.random())).collect()),
        (
            "random_40bit",
            (0..n).map(|_| from(rng.random::<i64>() >> 24)).collect(),
        ),
        (
            "small_range",
            (0..n).map(|_| from(rng.random_range(0..1000))).collect(),
        ),
        ("constant", vec![from(42); n]),
    ]
}

fn bench_dbp<T: DeltaInt>(c: &mut Criterion, prefix: &str, values: &[T], array: ArrayRef) {
    let pages = fixed_pages(values.len(), T::BITS / 8);
    let mut encoder = DeltaBitPackEncoder::<T>::new(DeltaLayout::default_for::<T>());
    let bound: usize = pages
        .iter()
        .map(|(s, e)| encoder.max_encoded_len(e - s))
        .sum();

    bench_pair(c, prefix, &array, Encoding::DELTA_BINARY_PACKED, |out| {
        out.reserve(bound);

        for &(s, e) in &pages {
            encoder.begin(e - s);
            encoder.put(out, &values[s..e]);
            encoder.finish(out).unwrap();
        }
    });
}

fn delta_binary_packed(c: &mut Criterion) {
    let n = rows();
    let mut rng = StdRng::seed_from_u64(1);
    for (name, values) in int_datasets(n, &mut rng, |v| v) {
        let array: ArrayRef = Arc::new(Int64Array::from(values.clone()));
        bench_dbp(
            c,
            &format!("delta_binary_packed/i64_{name}"),
            &values,
            array,
        );
    }

    // 40-bit deltas exercise the wide packers of `i64` only
    let i32_datasets = int_datasets(n, &mut rng, |v| v as i32);

    for (name, values) in i32_datasets
        .into_iter()
        .filter(|(name, _)| *name != "random_40bit")
    {
        let array: ArrayRef = Arc::new(Int32Array::from(values.clone()));
        bench_dbp(
            c,
            &format!("delta_binary_packed/i32_{name}"),
            &values,
            array,
        );
    }
}

fn string_datasets(n: usize, rng: &mut StdRng) -> Vec<(&'static str, BinaryArray)> {
    let unique = |rng: &mut StdRng, len: usize| {
        BinaryArray::from_iter_values(
            (0..n).map(|_| (0..len).map(|_| rng.random::<u8>()).collect::<Vec<u8>>()),
        )
    };

    let mut urls: Vec<String> = (0..n)
        .map(|_| {
            format!(
                "https://www.example.com/catalog/products/category-{:02}/item-{:010}.html",
                rng.random_range(0..20),
                rng.random_range(0..10_000_000_000u64)
            )
        })
        .collect();

    urls.sort();
    let dictionary: Vec<Vec<u8>> = (0..4096)
        .map(|_| (0..32).map(|_| rng.random::<u8>()).collect())
        .collect();

    vec![
        ("unique_8", unique(rng, 8)),
        ("unique_32", unique(rng, 32)),
        ("unique_128", unique(rng, 128)),
        ("sorted_urls", BinaryArray::from_iter_values(urls)),
        (
            "c4096_32",
            BinaryArray::from_iter_values(
                (0..n).map(|_| dictionary[rng.random_range(0..4096)].clone()),
            ),
        ),
    ]
}

/// Pages of at most `PAGE_VALUES` values and `PAGE_BYTES` value bytes.
fn byte_pages(offsets: &[i32]) -> Vec<(usize, usize)> {
    let n = offsets.len() - 1;
    let mut pages = vec![];
    let mut s = 0;
    while s < n {
        let mut e = (s + PAGE_VALUES).min(n);
        while e > s + 1 && (offsets[e] - offsets[s]) as usize > PAGE_BYTES {
            e = s + (e - s) / 2;
        }

        pages.push((s, e));
        s = e;
    }

    pages
}

fn byte_arrays(c: &mut Criterion) {
    let n = rows();
    let mut rng = StdRng::seed_from_u64(2);
    for (name, array) in string_datasets(n, &mut rng) {
        let offsets = array.value_offsets();
        let data = array.value_data();
        let pages = byte_pages(offsets);
        let arrow: ArrayRef = Arc::new(array.clone());
        let layout = DeltaLayout::default_for::<i32>();

        let mut dlba = DeltaLengthEncoder::new(layout);
        let bound: usize = pages
            .iter()
            .map(|&(s, e)| dlba.max_encoded_len(e - s, (offsets[e] - offsets[s]) as usize))
            .sum();

        bench_pair(
            c,
            &format!("delta_length_byte_array/{name}"),
            &arrow,
            Encoding::DELTA_LENGTH_BYTE_ARRAY,
            |out| {
                out.reserve(bound);
                for &(s, e) in &pages {
                    dlba.encode(out, &offsets[s..=e], data).unwrap();
                }
            },
        );

        let mut dba = DeltaByteArrayEncoder::new(layout);
        let bound: usize = pages
            .iter()
            .map(|&(s, e)| dba.max_encoded_len(e - s, (offsets[e] - offsets[s]) as usize))
            .sum();

        bench_pair(
            c,
            &format!("delta_byte_array/{name}"),
            &arrow,
            Encoding::DELTA_BYTE_ARRAY,
            |out| {
                out.reserve(bound);
                for &(s, e) in &pages {
                    dba.encode(out, &offsets[s..=e], data).unwrap();
                }
            },
        );
    }
}

fn booleans(c: &mut Criterion) {
    let n = rows();
    let mut rng = StdRng::seed_from_u64(3);
    let mut runs = Vec::with_capacity(n);
    let mut b = false;
    while runs.len() < n {
        let len = rng.random_range(1..2000).min(n - runs.len());
        runs.extend(std::iter::repeat_n(b, len));
        b = !b;
    }

    let datasets = [
        (
            "random",
            (0..n).map(|_| rng.random::<bool>()).collect::<Vec<bool>>(),
        ),
        ("long_runs", runs),
        ("all_true", vec![true; n]),
    ];

    for (name, bits) in datasets {
        let array = BooleanArray::from(bits);
        let values = array.values().clone();
        let pages = fixed_pages(n, 1);
        let mut encoder = RleBoolEncoder::new();
        let bound: usize = pages
            .iter()
            .map(|(s, e)| RleBoolEncoder::max_encoded_len(e - s))
            .sum();

        let arrow: ArrayRef = Arc::new(array);

        bench_pair(
            c,
            &format!("rle_boolean/{name}"),
            &arrow,
            Encoding::RLE,
            |out| {
                out.reserve(bound);

                for &(s, e) in &pages {
                    encoder.begin(out);
                    encoder.push_bitmap(out, values.values(), values.offset() + s, e - s);
                    encoder.finish(out);
                }
            },
        );
    }
}

fn byte_stream_split(c: &mut Criterion) {
    let n = rows();
    let mut rng = StdRng::seed_from_u64(4);
    let mut level = 20.0f64;
    let sensor: Vec<f64> = (0..n)
        .map(|_| {
            level += rng.random_range(-0.05..0.05);
            (level * 100.0).round() / 100.0
        })
        .collect();

    let datasets: Vec<(&str, ArrayRef)> = vec![
        (
            "f64_random",
            Arc::new(Float64Array::from_iter_values(
                (0..n).map(|_| rng.random::<f64>() * 1e6),
            )),
        ),
        ("f64_sensor", Arc::new(Float64Array::from(sensor))),
        (
            "f32_random",
            Arc::new(Float32Array::from_iter_values(
                (0..n).map(|_| rng.random::<f32>()),
            )),
        ),
    ];

    for (name, array) in datasets {
        let data = array.to_data();
        let width = data.data_type().primitive_width().unwrap();
        let bytes = data.buffers()[0].as_slice()[..n * width].to_vec();
        let pages = fixed_pages(n, width);
        let mut encoder = ByteStreamSplitEncoder::try_new(width).unwrap();

        bench_pair(
            c,
            &format!("byte_stream_split/{name}"),
            &array,
            Encoding::BYTE_STREAM_SPLIT,
            |out| {
                out.reserve(n * width);

                for &(s, e) in &pages {
                    encoder.begin(out, e - s);
                    encoder.put(out, &bytes[s * width..e * width]).unwrap();
                    encoder.finish().unwrap();
                }
            },
        );
    }
}

criterion_group!(
    benches,
    delta_binary_packed,
    byte_arrays,
    booleans,
    byte_stream_split
);
criterion_main!(benches);
