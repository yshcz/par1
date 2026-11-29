//! Byte array kernels with inputs the other generators do not build: null
//! slots that hold bytes, exact-capacity buffers, view arrays over many
//! buffers with shared and buffer-final values, lengths at every size-class
//! boundary mixed in one block, and sliced arrays, against
//! `parquet::arrow::ArrowWriter`. `PAR1_SEED` (default 0) and
//! `PAR1_CASES` (default 8, or 60 with `PAR1_FULL_TESTS`) set the seeds.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{BooleanBuffer, NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use helpers::{exact, full, pick};
use invariants::reference::{compare_with_reference, not_info, run_seeds};
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

const LENS: &[usize] = &[
    0, 1, 2, 7, 8, 9, 12, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 300,
];

/// A value of `len` bytes from a small alphabet that makes prefix ties,
/// embedded zeros and 0xFF likely.
fn value(rng: &mut StdRng, len: usize, utf8: bool, base: &[u8]) -> Vec<u8> {
    let mode = rng.random_range(0..5);
    let mut v: Vec<u8> = (0..len)
        .map(|i| match mode {
            0 => base.get(i).copied().unwrap_or(b'a'),
            1 if !utf8 => pick(rng, &[0u8, 0xFF, 1, 0xFE]),
            2 => pick(rng, &[0u8, b'a', b'b']),
            _ if utf8 => b'a' + rng.random_range(0..3u8),
            _ => rng.random(),
        })
        .collect();

    // A shared prefix, then one changed byte
    if mode == 0 && len > 0 && rng.random_bool(0.5) {
        let at = rng.random_range(0..len);
        v[at] = if utf8 {
            b'a' + rng.random_range(0..26u8)
        } else {
            rng.random()
        };
    }

    v
}

fn len(rng: &mut StdRng) -> usize {
    if rng.random_bool(0.8) {
        pick(rng, LENS)
    } else {
        rng.random_range(0..80)
    }
}

/// Values: drawn from a pool so dictionaries pay off, or all distinct.
fn values(rng: &mut StdRng, n: usize, utf8: bool) -> Vec<Vec<u8>> {
    let base: Vec<u8> = (0..400)
        .map(|_| {
            if utf8 {
                b'a' + rng.random_range(0..2u8)
            } else {
                rng.random()
            }
        })
        .collect();

    let distinct = pick(rng, &[1usize, 2, 5, 100, 3000, usize::MAX]);

    // One length for the whole column sometimes, to drive every value of a
    // block through one size class
    let fixed = rng.random_bool(0.3).then(|| len(rng));
    let make = |rng: &mut StdRng| {
        let l = fixed.unwrap_or_else(|| len(rng));
        value(rng, l, utf8, &base)
    };

    if distinct == usize::MAX {
        (0..n).map(|_| make(rng)).collect()
    } else {
        let pool: Vec<Vec<u8>> = (0..distinct).map(|_| make(rng)).collect();
        let mut out: Vec<Vec<u8>> = (0..n)
            .map(|_| pool[rng.random_range(0..distinct)].clone())
            .collect();

        match rng.random_range(0..4) {
            0 => out.sort(),
            1 => out.sort_by(|a, b| b.cmp(a)),
            _ => {}
        }

        out
    }
}

fn validity(rng: &mut StdRng, n: usize) -> Option<NullBuffer> {
    let bits: Vec<bool> = match rng.random_range(0..6) {
        0 => return None,
        1 => (0..n).map(|_| rng.random_bool(0.5)).collect(),
        2 => (0..n).map(|_| !rng.random_bool(0.03)).collect(),
        3 => (0..n).map(|_| rng.random_bool(0.03)).collect(),
        4 => (0..n).map(|i| (i / 7) % 2 == 0).collect(),
        _ => {
            let mut v = vec![];
            while v.len() < n {
                let b = rng.random_bool(0.5);
                v.extend(std::iter::repeat_n(b, rng.random_range(1..300)));
            }

            v.truncate(n);
            v
        }
    };

    let mut bytes = vec![0u8; n.div_ceil(8)];
    for (i, b) in bits.iter().enumerate() {
        if *b {
            bytes[i / 8] |= 1 << (i % 8);
        }
    }

    Some(NullBuffer::new(BooleanBuffer::new(exact(bytes), 0, n)))
}

/// An offsets array whose null slots keep their bytes, with exact-capacity
/// buffers.
fn offsets_array(
    rng: &mut StdRng,
    dt: &DataType,
    vals: &[Vec<u8>],
    nulls: Option<NullBuffer>,
) -> ArrayRef {
    let skip = if rng.random_bool(0.3) {
        rng.random_range(1..20)
    } else {
        0
    };

    let mut data = vec![b'#'; skip];
    let mut offs = vec![skip];
    for v in vals {
        data.extend_from_slice(v);
        offs.push(data.len());
    }

    let data = exact(data);
    macro_rules! build {
        ($o:ty, $arr:ty) => {{
            let o: Vec<u8> = offs.iter().flat_map(|&x| (x as $o).to_le_bytes()).collect();
            let o = OffsetBuffer::new(ScalarBuffer::<$o>::from(exact(o)));
            Arc::new(<$arr>::try_new(o, data, nulls).unwrap()) as ArrayRef
        }};
    }

    match dt {
        DataType::Utf8 => build!(i32, StringArray),
        DataType::LargeUtf8 => build!(i64, LargeStringArray),
        DataType::Binary => build!(i32, BinaryArray),
        DataType::LargeBinary => build!(i64, LargeBinaryArray),
        _ => unreachable!(),
    }
}

/// A view array whose long values live in several exact-capacity buffers,
/// some at their very end, some sharing bytes; null views keep real values.
fn views_array(
    rng: &mut StdRng,
    utf8: bool,
    vals: &[Vec<u8>],
    nulls: Option<NullBuffer>,
) -> ArrayRef {
    let nbuf = rng.random_range(1..6);
    let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); nbuf];
    let mut places = vec![];
    for v in vals {
        if v.len() <= 12 {
            places.push(None);
            continue;
        }

        let b = rng.random_range(0..nbuf);

        // Sometimes reuse an earlier copy of the same bytes
        let off = match bufs[b].windows(v.len()).position(|w| w == v.as_slice()) {
            Some(p) if rng.random_bool(0.5) => p,
            _ => {
                let p = bufs[b].len();
                bufs[b].extend_from_slice(v);
                p
            }
        };

        places.push(Some((b, off)));
    }

    let buffers: Vec<_> = bufs.into_iter().map(exact).collect();
    let mut views = Vec::with_capacity(vals.len());
    for (v, p) in vals.iter().zip(&places) {
        let view = match p {
            None => {
                let mut bytes = [0u8; 16];
                bytes[..4].copy_from_slice(&(v.len() as u32).to_le_bytes());
                bytes[4..4 + v.len()].copy_from_slice(v);
                u128::from_le_bytes(bytes)
            }
            Some((b, off)) => {
                let mut bytes = [0u8; 16];
                bytes[..4].copy_from_slice(&(v.len() as u32).to_le_bytes());
                bytes[4..8].copy_from_slice(&v[..4]);
                bytes[8..12].copy_from_slice(&(*b as u32).to_le_bytes());
                bytes[12..].copy_from_slice(&(*off as u32).to_le_bytes());
                u128::from_le_bytes(bytes)
            }
        };

        views.push(view);
    }

    let views = ScalarBuffer::<u128>::from(views);

    if utf8 {
        Arc::new(StringViewArray::try_new(views, buffers, nulls).unwrap())
    } else {
        Arc::new(BinaryViewArray::try_new(views, buffers, nulls).unwrap())
    }
}

fn props(rng: &mut StdRng) -> WriterProperties {
    let mut b = WriterProperties::builder();
    b = b.set_dictionary_enabled(rng.random_bool(0.6));

    if rng.random_bool(0.6) {
        b = b.set_data_page_size_limit(pick(rng, &[1, 7, 64, 300, 1000, 4096]));
    }

    if rng.random_bool(0.4) {
        b = b.set_data_page_row_count_limit(pick(rng, &[1, 3, 64, 255, 1000]));
    }

    if rng.random_bool(0.5) {
        b = b.set_dictionary_page_size_limit(pick(rng, &[1, 16, 100, 1000, 20_000]));
    }

    b = b.set_statistics_enabled(pick(
        rng,
        &[
            EnabledStatistics::Page,
            EnabledStatistics::Page,
            EnabledStatistics::Chunk,
        ],
    ));

    if rng.random_bool(0.5) {
        b = b.set_write_page_header_statistics(true);
    }

    if rng.random_bool(0.5) {
        b = b.set_statistics_truncate_length(pick(
            rng,
            &[None, Some(1), Some(7), Some(8), Some(9), Some(16)],
        ));
    }

    if rng.random_bool(0.5) {
        b = b.set_column_index_truncate_length(pick(
            rng,
            &[None, Some(1), Some(2), Some(8), Some(9)],
        ));
    }

    if rng.random_bool(0.4) {
        b = b.set_writer_version(WriterVersion::PARQUET_2_0);
    }

    if rng.random_bool(0.4) {
        b = b.set_compression(pick(
            rng,
            &[
                Compression::SNAPPY,
                Compression::ZSTD(ZstdLevel::default()),
                Compression::LZ4_RAW,
            ],
        ));
    }

    if rng.random_bool(0.3) {
        b = b.set_max_row_group_row_count(Some(pick(rng, &[1, 7, 100, 1000])));
    }

    b.build()
}

fn run_case(seed: u64) -> Vec<String> {
    let mut rng = StdRng::seed_from_u64(seed);
    let types = [
        DataType::Utf8,
        DataType::LargeUtf8,
        DataType::Binary,
        DataType::LargeBinary,
        DataType::Utf8View,
        DataType::BinaryView,
    ];
    let ncols = rng.random_range(1..4);
    let n = pick(
        &mut rng,
        &[1usize, 2, 15, 16, 17, 255, 256, 257, 1000, 5000, 20_000],
    );

    let p = props(&mut rng);
    let tiny = p.data_page_size_limit() < 100 || p.data_page_row_count_limit() < 10;
    let n = if tiny { n.min(3000) } else { n };
    let mut fields = vec![];
    let mut cols = vec![];
    for c in 0..ncols {
        let dt = types[rng.random_range(0..types.len())].clone();
        let utf8 = matches!(
            dt,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
        );

        let pre = if rng.random_bool(0.5) {
            rng.random_range(0..10)
        } else {
            0
        };

        let post = if rng.random_bool(0.5) {
            rng.random_range(0..10)
        } else {
            0
        };

        let total = pre + n + post;
        let vals = values(&mut rng, total, utf8);
        let nulls = validity(&mut rng, total);
        let full = match dt {
            DataType::Utf8View | DataType::BinaryView => views_array(&mut rng, utf8, &vals, nulls),
            _ => offsets_array(&mut rng, &dt, &vals, nulls),
        };

        let col = full.slice(pre, n);
        fields.push(Field::new(format!("c{c}"), dt, true));
        cols.push(col);
    }

    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), cols).unwrap();

    // Several batches, cut at random rows
    let mut batches = vec![];
    let mut at = 0;
    while at < n {
        let take = pick(&mut rng, &[1usize, 7, 300, n]).min(n - at);
        batches.push(batch.slice(at, take));
        at += take;
    }

    let errs = compare_with_reference(&schema, &batches, &p);

    if !not_info(&errs).is_empty() {
        let t: Vec<_> = schema
            .fields()
            .iter()
            .map(|f| f.data_type().to_string())
            .collect();

        let mut e = vec![format!("types {t:?} rows {n} props {p:?}")];
        e.extend(errs);
        return e;
    }

    errs
}

/// The file before its footer.
fn body(file: &bytes::Bytes) -> &[u8] {
    let n = file.len();
    let meta_len = u32::from_le_bytes(file[n - 8..n - 4].try_into().unwrap()) as usize;
    &file[..n - 8 - meta_len]
}

/// One column of values mostly of 16 to 32 bytes, in whole blocks or mixed
/// with lengths at the class boundaries, written from views over several
/// buffers and from offsets: the pages, indexes and statistics are the same.
fn views_against_offsets(seed: u64) -> Vec<String> {
    const MID: &[usize] = &[16, 17, 20, 31, 32];
    const EDGES: &[usize] = &[0, 12, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65];
    let mut rng = StdRng::seed_from_u64(seed);
    let utf8 = rng.random_bool(0.5);
    let base: Vec<u8> = (0..100).map(|_| b'a' + rng.random_range(0..2u8)).collect();
    let n = pick(&mut rng, &[256usize, 257, 1000, 5000, 20_000]);
    let (pre, post) = (rng.random_range(0..300), rng.random_range(0..10));
    let total = pre + n + post;

    let make = |rng: &mut StdRng| {
        let lens = if rng.random_bool(0.8) { MID } else { EDGES };
        let l = pick(rng, lens);
        value(rng, l, utf8, &base)
    };

    let distinct = pick(&mut rng, &[3usize, 100, 3000, usize::MAX]);
    let pool: Vec<Vec<u8>> = (0..distinct.min(total)).map(|_| make(&mut rng)).collect();
    let pool_has_mid = distinct == usize::MAX || pool.iter().any(|p| MID.contains(&p.len()));
    let mut vals = vec![];
    while vals.len() < total {
        // Runs of one kind of length, so that whole blocks have values of 16 to 32 bytes
        let run = pick(&mut rng, &[1usize, 100, 256, 600]);
        let mid = rng.random_bool(0.7);
        for _ in 0..run.min(total - vals.len()) {
            let v = loop {
                let v = match distinct {
                    usize::MAX => make(&mut rng),
                    _ => pool[rng.random_range(0..pool.len())].clone(),
                };
                if !mid || !pool_has_mid || MID.contains(&v.len()) {
                    break v;
                }
            };
            vals.push(v);
        }
    }

    let nulls = match rng.random_bool(0.5) {
        true => validity(&mut rng, total),
        false => None,
    };
    let views = views_array(&mut rng, utf8, &vals, nulls.clone()).slice(pre, n);
    let offsets_type = if utf8 {
        DataType::Utf8
    } else {
        DataType::Binary
    };
    let offsets = offsets_array(&mut rng, &offsets_type, &vals, nulls).slice(pre, n);
    let p = props(&mut rng);

    let write = |a: &ArrayRef| {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "c",
            a.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::clone(a)]).unwrap();
        helpers::write_new(&schema, &[batch], Some(p.clone()))
    };

    let (from_views, from_offsets) = (write(&views), write(&offsets));
    let stats = |file: &bytes::Bytes| {
        let m = helpers::read_full_metadata(file);
        let chunks = m.row_groups().iter().flat_map(|rg| rg.columns());
        chunks
            .map(|c| format!("{:?}", c.statistics()))
            .collect::<Vec<_>>()
    };

    let mut errs = vec![];
    if body(&from_views) != body(&from_offsets) {
        errs.push(format!("seed {seed}: pages differ, rows {n} props {p:?}"));
    }

    if stats(&from_views) != stats(&from_offsets) {
        errs.push(format!(
            "seed {seed}: statistics differ, rows {n} props {p:?}"
        ));
    }

    errs
}

#[test]
fn views_write_what_offsets_write() {
    let start = helpers::seed(0);
    let cases = helpers::num_cases(if full() { 200 } else { 40 });
    run_seeds(start, cases, views_against_offsets);
}

#[test]
fn byte_arrays_with_adversarial_buffers_match_the_reference() {
    let start = helpers::seed(0);
    let cases = helpers::num_cases(if full() { 60 } else { 8 });
    run_seeds(start, cases, run_case);
}
