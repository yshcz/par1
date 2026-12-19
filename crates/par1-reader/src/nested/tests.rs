//! Tests of the leaf reader and of the assembly: hand-made chunks whose rows
//! span pages, planned and read in pieces at small limits and skipped in
//! pieces, with the estimates checked exactly; hostile levels and claims;
//! pages without levels and large pages; a field read at small budgets
//! against the arrow-rs reader; and the limits of the batch budget on files
//! whose rows are large, deep, lopsided or of long strings, or whose
//! fixed-size lists pad much.

use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, FixedSizeBinaryArray, Int32Array, LargeListArray, ListArray,
    RecordBatch, StringArray, StructArray,
};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_data::ArrayData;
use arrow_schema::{DataType, Field, Fields, Schema};
use bytes::Bytes;
use par1_compress::Compressor;
use par1_format::errors::Result;
use par1_format::metadata::{MetadataOptions, decode_footer};
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, encode_data_page_v1_header, encode_data_page_v2_header,
};
use par1_format::schema::{ColumnDescriptor, ColumnPath, PrimitiveType};
use par1_format::types::{
    Compression, CompressionCodec, Encoding, PhysicalType, Repetition, ZstdLevel,
};
use par1_kernel::levels::count_eq;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::prelude::*;

use super::leaf::{
    LeafBatch, LeafLevels, LeafShape, LevelCost, Limit, NestedLeafDecoder, PAGE_BYTES, ROW_END_BITS,
};
use super::{BatchBudget, NestedDecoder, NestedField, plan_rows};
use crate::file::ParquetFile;
use crate::scan::ScanOptions;
use crate::settings::OpenOptions;
use crate::value::{ChunkDecodeInfo, ChunkOptions};

/// The leaf of `optional group l (LIST) { repeated group list { optional
/// int32 element; } }`: definition level 3, repetition level 1, elements
/// at 2.
fn column() -> ColumnDescriptor {
    let t = PrimitiveType::builder("element", PhysicalType::INT32)
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap();
    ColumnDescriptor::new(Arc::new(t), 3, 1, ColumnPath::from("l"))
}

/// The estimate of the levels of [`column`] read as a nullable list of
/// nullable `Int32`: 16 bits of levels and 2 validity bits a level, the
/// offset of the list opened at repetition level 0, the 4 bytes of a slot.
fn cost() -> LevelCost {
    LevelCost {
        base: 18,
        by_def: vec![32, 32, 64, 64],
        by_rep: vec![0, 32],
        value: 0,
        value_scale: 8,
        weight: 6,
    }
}

fn shape() -> LeafShape {
    LeafShape {
        max_def: 3,
        list_defs: vec![2],
        nullable: true,
        cost: cost(),
        tables: None,
    }
    .with_tables()
}

/// The estimated bits of a level of [`column`].
fn level_bits(rep: u8, def: u8) -> u64 {
    let c = cost();
    c.base + c.by_def[usize::from(def)] - c.by_rep[usize::from(rep)]
}

/// The levels and values of random rows of the leaf of [`column`].
struct Rows {
    rep: Vec<u8>,
    def: Vec<u8>,
    values: Vec<i32>,
    /// The first level of each row, and the number of levels.
    starts: Vec<usize>,
}

fn rows(rng: &mut StdRng, n: usize, long: usize) -> Rows {
    let mut r = Rows {
        rep: Vec::new(),
        def: Vec::new(),
        values: Vec::new(),
        starts: Vec::new(),
    };
    for _ in 0..n {
        r.starts.push(r.rep.len());
        match rng.random_range(0..5) {
            0 => {
                r.rep.push(0);
                r.def.push(rng.random_range(0..2));
            }
            _ => {
                for e in 0..rng.random_range(1..=long) {
                    r.rep.push(u8::from(e > 0));
                    let d = rng.random_range(2..4);
                    r.def.push(d);
                    if d == 3 {
                        r.values.push(r.values.len() as i32);
                    }
                }
            }
        }
    }
    r.starts.push(r.rep.len());
    r
}

/// Levels behind their 4-byte length (`prefix`) or not.
fn levels(levels: &[u8], max: u8, prefix: bool) -> Vec<u8> {
    let mut runs = Vec::new();
    let bits = 8 - max.leading_zeros() as u8;
    par1_kernel::rle::encode_levels(levels, bits, &mut runs).unwrap();
    let mut out = Vec::new();
    if prefix {
        out.extend_from_slice(&(runs.len() as u32).to_le_bytes());
    }
    out.extend_from_slice(&runs);
    out
}

/// The levels `range` of `r` as one page, a Data Page v1 or v2.
fn page(r: &Rows, range: std::ops::Range<usize>, v2: bool, out: &mut Vec<u8>) {
    let (rep, def) = (&r.rep[range.clone()], &r.def[range.clone()]);
    let first = count_eq(&r.def[..range.start], 3);
    let count = count_eq(def, 3);
    let values: Vec<u8> = r.values[first..first + count]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let num_values = rep.len() as u32;
    if !v2 {
        let mut body = levels(rep, 1, true);
        body.extend(levels(def, 3, true));
        body.extend(&values);
        let header = DataPageV1Header {
            uncompressed_size: body.len(),
            compressed_size: body.len(),
            crc: None,
            num_values,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        };
        encode_data_page_v1_header(out, &header).unwrap();
        out.extend(body);
        return;
    }
    let (rep, def) = (levels(rep, 1, false), levels(def, 3, false));
    let mut body = rep.clone();
    body.extend(&def);
    body.extend(&values);
    let header = DataPageV2Header {
        uncompressed_size: body.len(),
        compressed_size: body.len(),
        crc: None,
        num_values,
        num_nulls: 0,
        num_rows: count_eq(&r.rep[range], 0) as u32,
        encoding: Encoding::PLAIN,
        def_levels_byte_len: def.len() as u32,
        rep_levels_byte_len: rep.len() as u32,
        is_compressed: false,
        statistics: None,
    };
    encode_data_page_v2_header(out, &header).unwrap();
    out.extend(body);
}

/// The chunk of `r` in pages that end at random levels (v1), or at row
/// boundaries for v2 pages, with `v2` the chance of a page being v2; and
/// `(first_level, is_v2)` for each page.
fn chunk(rng: &mut StdRng, r: &Rows, v2: f64) -> (Vec<u8>, Vec<(usize, bool)>) {
    let mut out = Vec::new();
    let mut firsts = Vec::new();
    let mut at = 0;
    let n = r.rep.len();
    while at < n {
        let is_v2 = rng.random_bool(v2) && r.rep[at] == 0;
        let end = match is_v2 {
            false => (at + rng.random_range(1..12)).min(n),
            true => {
                let first = r.starts.partition_point(|&s| s <= at);
                let k = rng.random_range(1..4);
                r.starts[(first + k - 1).min(r.starts.len() - 1)]
            }
        };
        firsts.push((at, is_v2));
        page(r, at..end, is_v2, &mut out);
        at = end;
    }
    (out, firsts)
}

fn reader(
    data: Vec<u8>,
    num_values: u64,
    num_rows: u64,
    target: &DataType,
) -> Result<NestedLeafDecoder> {
    reader_of(
        data,
        num_values,
        num_rows,
        target,
        CompressionCodec::UNCOMPRESSED,
    )
}

fn reader_of(
    data: Vec<u8>,
    num_values: u64,
    num_rows: u64,
    target: &DataType,
    codec: CompressionCodec,
) -> Result<NestedLeafDecoder> {
    let meta = ChunkDecodeInfo {
        codec,
        num_values,
        num_rows,
        file_offset: 0,
    };
    NestedLeafDecoder::try_new(
        Bytes::from(data),
        &column(),
        &meta,
        &par1_arrow::type_from_arrow_checked(target)?,
        &ChunkOptions::default(),
        shape(),
    )
}

/// Checks a read of the rows `row..row + batch.rows` of `r`.
fn check_read(r: &Rows, row: usize, batch: &LeafBatch, levels: LeafLevels<'_>) {
    let (s, e) = (r.starts[row], r.starts[row + batch.rows]);
    assert_eq!(levels.rep, &r.rep[s..e]);
    assert_eq!(levels.def, &r.def[s..e]);
    assert_eq!(levels.len, e - s);
    assert_eq!(levels.at_max, count_eq(&r.def[s..e], 3));
    let mut value = count_eq(&r.def[..s], 3);
    let mut want = Vec::new();
    for &d in &r.def[s..e] {
        if d >= 2 {
            want.push((d == 3).then(|| r.values[value]));
        }
        value += usize::from(d == 3);
    }
    let got = batch.values.as_ref().unwrap();
    let values = got
        .as_scalar_slice::<i32>()
        .expect("expected Int32 leaf storage");
    let mask = got.mask();
    assert!(
        values
            .iter()
            .enumerate()
            .map(|(i, &v)| mask.is_none_or(|m| m.is_valid(i)).then_some(v))
            .eq(want)
    );
}

/// The estimated bytes of the `k` rows of `r` from `row`, read after the
/// rows before it, of the uncompressed pages starting at the levels
/// `firsts`: their levels, each page charged to the row being scanned when
/// it is loaded (the row of the previous level after a v1 page, or the
/// page's own first row after a row-bounded v2 page), the page `row` starts
/// in if it was charged to a row before, and where each row ends.
fn expected(r: &Rows, firsts: &[(usize, bool)], row: usize, k: usize) -> u64 {
    let (s, e) = (r.starts[row], r.starts[row + k]);
    let levels: u64 = (s..e).map(|i| level_bits(r.rep[i], r.def[i])).sum();
    let levels = levels + k as u64 * ROW_END_BITS;
    let row_of = |level: usize| r.starts.partition_point(|&st| st <= level) - 1;
    let charged_to = |idx: usize| {
        let first = firsts[idx].0;
        if idx > 0 && firsts[idx - 1].1 {
            row_of(first)
        } else {
            row_of(first.saturating_sub(1))
        }
    };
    let pages = (0..firsts.len())
        .filter(|&i| (row..row + k).contains(&charged_to(i)))
        .count() as u64;
    let front_idx = firsts.partition_point(|&(f, _)| f <= s) - 1;
    let carry = u64::from(charged_to(front_idx) < row);
    (levels + 8 * PAGE_BYTES * (pages + carry)).div_ceil(8)
}

/// The most estimated bytes of one level of [`column`], and the end of a
/// row.
const LEVEL_MAX: u64 = 11 + ROW_END_BITS / 8;

#[test]
fn plans_and_reads_end_at_row_starts_across_pages() {
    let mut rng = StdRng::seed_from_u64(21);
    for case in 0..300 {
        let n = rng.random_range(0..60);
        let long = *[1, 3, 30].choose(&mut rng).unwrap();
        let r = rows(&mut rng, n, long);
        let v2 = *[0.0, 0.5].choose(&mut rng).unwrap();
        let (data, firsts) = match rng.random_bool(0.3) {
            true => {
                let mut out = Vec::new();
                page(&r, 0..r.rep.len(), false, &mut out);
                (out, vec![(0, false)])
            }
            false => chunk(&mut rng, &r, v2),
        };
        let mut leaf = reader(data, r.rep.len() as u64, n as u64, &DataType::Int32).unwrap();
        let mut batch = LeafBatch::default();
        let mut row = 0;
        let mut skipped = false;
        while row < n {
            let want = rng.random_range(1..8);
            let left = want.min(n - row);
            if rng.random_bool(0.3) {
                let got = leaf.skip(want).unwrap();
                assert_eq!(got, left, "{case}");
                row += got;
                skipped = true;
                continue;
            }
            let share = *[1, 7, 30, 200, 2000, u64::MAX].choose(&mut rng).unwrap();
            let limit = Limit {
                bytes: share,
                values: false,
            };
            let before = leaf.held(false);
            let whole = leaf.extend(want, limit).unwrap();
            let ready = leaf.ready();
            assert!(ready <= n - row, "{case}");
            match whole {
                true => assert!(ready >= left, "{case}: {ready} of {left}"),
                // Past the limit by a level or a page at most, if within
                // it before
                false => {
                    let held = leaf.held(false);
                    assert!(ready < left, "{case}");
                    assert!(held > share, "{case}: {held} of {share}");
                    let most = before.max(share) + PAGE_BYTES.max(LEVEL_MAX);
                    assert!(held <= most, "{case}: {held} of {share}");
                }
            }
            for k in 1..=ready {
                let bytes = leaf.bytes(k);
                assert!(bytes <= leaf.held(false), "{case}");
                // Every level and every page counted, the pages once
                if !skipped {
                    assert_eq!(bytes, expected(&r, &firsts, row, k), "{case}: {k} at {row}");
                }
            }
            // A plan of what is buffered is free, and never undone
            assert!(leaf.extend(ready, Limit::NONE).unwrap());
            assert_eq!(leaf.ready(), ready);
            let k = rng.random_range(1..=ready.clamp(1, left));
            leaf.read(k, &mut batch).unwrap();
            assert_eq!(batch.rows, k, "{case}");
            check_read(&r, row, &batch, leaf.levels());
            row += k;
        }
        assert_eq!(leaf.rows_left(), 0);
        assert!(leaf.extend(5, Limit::NONE).unwrap());
        assert_eq!(leaf.ready(), 0);
        leaf.read(5, &mut batch).unwrap();
        assert_eq!(batch.rows, 0);
        // Every level is decoded once, whatever the plans and reads
        let decoded = leaf.decoded();
        match skipped {
            true => assert!(decoded <= r.rep.len() as u64, "{case}"),
            false => assert_eq!(decoded, r.rep.len() as u64, "{case}"),
        }
    }
}

/// A plan stops in the first row once it is past the limit, and goes on
/// from there; the read that follows reads that row.
#[test]
fn plans_stop_at_the_limit_on_one_row() {
    let mut rng = StdRng::seed_from_u64(25);
    let mut r = rows(&mut rng, 40, 30);
    while r.starts[1] < 3 {
        r = rows(&mut rng, 40, 30);
    }
    let mut data = Vec::new();
    page(&r, 0..r.rep.len(), false, &mut data);
    let mut leaf = reader(data, r.rep.len() as u64, 40, &DataType::Int32).unwrap();
    let first = expected(&r, &[(0, false)], 0, 1);
    let limit = |bytes| Limit {
        bytes,
        values: false,
    };
    // Its levels and page, before its end
    let scanned = first - ROW_END_BITS / 8;
    assert!(!leaf.extend(10, limit(scanned - 1)).unwrap());
    assert_eq!(leaf.ready(), 0);
    let held = leaf.held(false);
    assert!(held > scanned - 1 && held <= scanned, "{held} {scanned}");
    assert!(leaf.extend(1, limit(first)).unwrap());
    assert_eq!((leaf.ready(), leaf.bytes(1)), (1, first));
    assert!(!leaf.extend(10, limit(first)).unwrap());
    let mut batch = LeafBatch::default();
    leaf.read(1, &mut batch).unwrap();
    check_read(&r, 0, &batch, leaf.levels());
    leaf.read(39, &mut batch).unwrap();
    check_read(&r, 1, &batch, leaf.levels());
    assert_eq!(leaf.decoded(), r.rep.len() as u64);
}

#[test]
fn hostile_levels_are_errors() {
    let level_cases: [(&[u8], &[u8]); 4] = [
        // The first level starts no row
        (&[1, 1], &[3, 3]),
        // An element of an empty list, of a null list
        (&[0, 1], &[1, 3]),
        (&[0, 1], &[0, 2]),
        // The element level, then a repetition of the null list before
        (&[0, 0, 1], &[3, 0, 3]),
    ];
    for (rep, def) in level_cases {
        let r = Rows {
            rep: rep.to_vec(),
            def: def.to_vec(),
            values: (0..count_eq(def, 3) as i32).collect(),
            starts: Vec::new(),
        };
        let mut data = Vec::new();
        page(&r, 0..rep.len(), false, &mut data);
        let rows = count_eq(rep, 0).max(1) as u64;
        let mut leaf = reader(data.clone(), rep.len() as u64, rows, &DataType::Int32).unwrap();
        let mut batch = LeafBatch::default();
        assert!(leaf.read(10, &mut batch).is_err(), "{rep:?} {def:?}");
        assert!(leaf.read(10, &mut batch).is_err(), "spent");
        assert!(leaf.extend(10, Limit::NONE).is_err(), "spent");
        // A plan finds them as a read does
        let mut leaf = reader(data.clone(), rep.len() as u64, rows, &DataType::Int32).unwrap();
        assert!(leaf.extend(10, Limit::NONE).is_err(), "{rep:?} {def:?}");
        // Skips do not check the nesting, but the first level
        let mut leaf = reader(data, rep.len() as u64, rows, &DataType::Int32).unwrap();
        let _ = leaf.skip(10);
    }

    // Levels above the maximum (2 bits for repetition levels of at most 1):
    // read in 1 bit, a second row the row group does not have
    let mut body = Vec::new();
    for (levels, bits) in [(&[0u8, 2][..], 2), (&[3, 3][..], 2)] {
        let mut runs = Vec::new();
        par1_kernel::rle::encode_levels(levels, bits, &mut runs).unwrap();
        body.extend((runs.len() as u32).to_le_bytes());
        body.extend(runs);
    }
    body.extend([0; 8]);
    let mut data = Vec::new();
    let header = DataPageV1Header {
        uncompressed_size: body.len(),
        compressed_size: body.len(),
        crc: None,
        num_values: 2,
        encoding: Encoding::PLAIN,
        def_level_encoding: Encoding::RLE,
        rep_level_encoding: Encoding::RLE,
        statistics: None,
    };
    encode_data_page_v1_header(&mut data, &header).unwrap();
    data.extend(body);
    let mut leaf = reader(data.clone(), 2, 1, &DataType::Int32).unwrap();
    assert!(leaf.read(10, &mut LeafBatch::default()).is_err());
    let mut leaf = reader(data.clone(), 2, 1, &DataType::Int32).unwrap();
    assert!(leaf.extend(10, Limit::NONE).is_err());
    let mut leaf = reader(data, 2, 1, &DataType::Int32).unwrap();
    assert!(leaf.skip(1).is_err());
}

#[test]
fn row_counts_must_match_the_row_group() {
    let mut rng = StdRng::seed_from_u64(22);
    let r = rows(&mut rng, 30, 4);
    let (data, _) = chunk(&mut rng, &r, 0.0);
    let levels = r.rep.len() as u64;
    let mut batch = LeafBatch::default();
    // More rows than the row group: found at the start of row 29
    let mut leaf = reader(data.clone(), levels, 29, &DataType::Int32).unwrap();
    assert!(leaf.read(100, &mut batch).is_err());
    let mut leaf = reader(data.clone(), levels, 29, &DataType::Int32).unwrap();
    assert!(leaf.skip(100).is_err());
    let mut leaf = reader(data.clone(), levels, 29, &DataType::Int32).unwrap();
    assert!(leaf.extend(100, Limit::NONE).is_err());
    // A skip from the buffer into the pages finds it too
    let mut leaf = reader(data.clone(), levels, 29, &DataType::Int32).unwrap();
    assert!(leaf.extend(3, Limit::NONE).unwrap());
    assert!(leaf.skip(100).is_err());
    // Fewer: the read ends with the chunk
    let mut leaf = reader(data, levels, 31, &DataType::Int32).unwrap();
    leaf.read(100, &mut batch).unwrap();
    assert_eq!((batch.rows, leaf.rows_left()), (30, 1));
}

#[test]
fn corrupted_chunks_fail_without_panics() {
    let mut rng = StdRng::seed_from_u64(23);
    for _ in 0..20 {
        let n = rng.random_range(1..30);
        let r = rows(&mut rng, n, 5);
        let (data, _) = chunk(&mut rng, &r, 0.5);
        let read_all = |data: Vec<u8>, rng: &mut StdRng| {
            let Ok(mut leaf) = reader(data, r.rep.len() as u64, n as u64, &DataType::Int32) else {
                return;
            };
            let mut batch = LeafBatch::default();
            for _ in 0..100 {
                let step = rng.random_range(1..6);
                let limit = Limit {
                    bytes: 9,
                    values: false,
                };
                let done = match rng.random_range(0..3) {
                    0 => leaf.skip(step),
                    1 => leaf.extend(step, limit).map(|_| 1),
                    _ => leaf.read(step, &mut batch).map(|()| batch.rows),
                };
                if !matches!(done, Ok(1..)) {
                    return;
                }
            }
        };
        for len in 0..data.len() {
            read_all(data[..len].to_vec(), &mut rng);
        }
        for _ in 0..300 {
            let mut bytes = data.clone();
            let at = rng.random_range(0..bytes.len());
            bytes[at] ^= 1 << rng.random_range(0..8);
            read_all(bytes, &mut rng);
        }
    }
}

/// A RLE run of `n` levels of `value`, as a varint header and the value.
fn run(n: u32, value: u8) -> Vec<u8> {
    let mut out = Vec::new();
    let mut v = u64::from(n) << 1;
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
    out.push(value);
    out
}

/// A page that claims a row of `2^30` null elements in a few bytes: a plan
/// stops once the row is past the limit, and a skip passes it without
/// allocating for it, in a few operations.
#[test]
fn giant_rows_are_bounded() {
    let n = 1u32 << 30;
    let mut rep = run(1, 0);
    rep.extend(run(n - 1, 1));
    let def = run(n, 2);
    let mut body = (rep.len() as u32).to_le_bytes().to_vec();
    body.extend(&rep);
    body.extend((def.len() as u32).to_le_bytes());
    body.extend(&def);
    let mut data = Vec::new();
    let header = DataPageV1Header {
        uncompressed_size: body.len(),
        compressed_size: body.len(),
        crc: None,
        num_values: n,
        encoding: Encoding::PLAIN,
        def_level_encoding: Encoding::RLE,
        rep_level_encoding: Encoding::RLE,
        statistics: None,
    };
    encode_data_page_v1_header(&mut data, &header).unwrap();
    data.extend(body);

    let start = std::time::Instant::now();
    let mut leaf = reader(data.clone(), u64::from(n), 1, &DataType::Null).unwrap();
    let limit = Limit {
        bytes: 1 << 20,
        values: false,
    };
    assert!(!leaf.extend(1, limit).unwrap());
    let held = leaf.held(false);
    assert!(held > 1 << 20 && held <= (1 << 20) + LEVEL_MAX, "{held}");
    let mut leaf = reader(data, u64::from(n), 1, &DataType::Null).unwrap();
    assert_eq!(leaf.skip(1).unwrap(), 1);
    assert_eq!(leaf.rows_left(), 0);
    assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
}

/// A ZSTD Data Page v1 of `rep` and `def` levels (RLE runs, behind their
/// lengths) and `zeros` zero bytes after them, which compress to a few.
fn zstd_page(rep: &[u8], def: &[u8], num_values: u32, zeros: usize) -> Vec<u8> {
    let mut body = (rep.len() as u32).to_le_bytes().to_vec();
    body.extend(rep);
    body.extend((def.len() as u32).to_le_bytes());
    body.extend(def);
    body.resize(body.len() + zeros, 0);
    let mut compressed = Vec::new();
    Compressor::try_new(Compression::ZSTD(ZstdLevel::default()))
        .unwrap()
        .unwrap()
        .compress(&body, &mut compressed)
        .unwrap();
    let header = DataPageV1Header {
        uncompressed_size: body.len(),
        compressed_size: compressed.len(),
        crc: None,
        num_values,
        encoding: Encoding::PLAIN,
        def_level_encoding: Encoding::RLE,
        rep_level_encoding: Encoding::RLE,
        statistics: None,
    };
    let mut out = Vec::new();
    encode_data_page_v1_header(&mut out, &header).unwrap();
    out.extend(compressed);
    out
}

/// A row that starts a page, continues `pages` pages later in a page of
/// one level, with `between` pages of `levels` levels each in between, of
/// `size` bytes decompressed each, in a few KB of ZSTD.
fn padded_chunk(between: usize, levels: u32, size: usize) -> (Vec<u8>, u64) {
    let mut data = zstd_page(&run(1, 0), &run(1, 2), 1, 0);
    for _ in 0..between {
        data.extend(zstd_page(&run(levels, 1), &run(levels, 2), levels, size));
    }
    data.extend(zstd_page(&run(1, 1), &run(1, 2), 1, 0));
    (data, 2 + between as u64 * u64::from(levels))
}

/// Finding: a data page without levels was loaded and kept by a plan, and
/// no limit was checked until a level came, so that a few KB of ZSTD held
/// any number of pages of 1 MiB. Such pages are not loaded at all now, and
/// every page that is loaded is charged when it is, the first ones too.
#[test]
fn pages_are_charged_when_loaded_and_pages_without_levels_never_are() {
    let zstd = CompressionCodec::ZSTD;
    let limit = |bytes| Limit {
        bytes,
        values: false,
    };
    // 100 pages without levels of 1 MiB each: a row of two levels
    let (data, values) = padded_chunk(100, 0, 1 << 20);
    assert!(data.len() < 16 << 10, "{}", data.len());
    let mut leaf = reader_of(data, values, 1, &DataType::Int32, zstd).unwrap();
    assert!(leaf.extend(1, limit(64 << 10)).unwrap());
    assert_eq!(leaf.ready(), 1);
    assert!(leaf.held(false) < 4 * PAGE_BYTES, "{}", leaf.held(false));
    let mut batch = LeafBatch::default();
    leaf.read(1, &mut batch).unwrap();
    assert_eq!(leaf.levels().rep, [0, 1]);

    // 20 pages of one level and 1 MiB each: the plan stops at the first
    // (whose pooled buffer capacity is bounded by `PagePool::max_fit_capacity`).
    let (data, values) = padded_chunk(20, 1, 1 << 20);
    let mut leaf = reader_of(data.clone(), values, 1, &DataType::Int32, zstd).unwrap();
    assert!(!leaf.extend(1, limit(64 << 10)).unwrap());
    let held = leaf.held(false);
    let max_first_page = crate::page::PagePool::max_fit_capacity(1 << 20) as u64;
    assert!(
        held > 1 << 20 && held < max_first_page + (64 << 10) + 2 * PAGE_BYTES,
        "{held}"
    );
    // Within no limit, every page counts, those the read starts in too
    let mut leaf = reader_of(data, values, 1, &DataType::Int32, zstd).unwrap();
    assert!(leaf.extend(1, Limit::NONE).unwrap());
    assert!(leaf.bytes(1) > 20 << 20, "{}", leaf.bytes(1));
    leaf.read(1, &mut batch).unwrap();
    assert_eq!(batch.rows, 1);
}

/// A field of two leaves of different repetition, read at small level
/// budgets with skips, against the arrow-rs reader.
#[test]
fn budgets_cut_reads_of_a_field_at_rows() {
    let mut rng = StdRng::seed_from_u64(24);
    let inner_type = DataType::List(Arc::new(Field::new("item", DataType::Int32, true)));
    let element = DataType::Struct(Fields::from(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", inner_type.clone(), true),
    ]));
    let list_type = DataType::List(Arc::new(Field::new("item", element.clone(), true)));
    let rows = 300;
    let (mut outer, mut outer_valid) = (vec![0i32], Vec::new());
    let (mut a, mut inner, mut inner_valid, mut b) =
        (Vec::new(), vec![0i32], Vec::new(), Vec::new());
    for _ in 0..rows {
        let valid = rng.random_bool(0.9);
        let k = if valid { rng.random_range(0..5) } else { 0 };
        for _ in 0..k {
            a.push(rng.random_bool(0.8).then(|| rng.random_range(0..100)));
            let valid = rng.random_bool(0.9);
            let m = if valid { rng.random_range(0..4) } else { 0 };
            b.extend((0..m).map(|_| rng.random_range(0..9)));
            inner.push(inner.last().unwrap() + m);
            inner_valid.push(valid);
        }
        outer.push(outer.last().unwrap() + k);
        outer_valid.push(valid);
    }
    let DataType::List(inner_field) = &inner_type else {
        unreachable!()
    };
    let DataType::Struct(fields) = &element else {
        unreachable!()
    };
    let b = ListArray::new(
        inner_field.clone(),
        OffsetBuffer::new(inner.into()),
        Arc::new(Int32Array::from(b)),
        Some(NullBuffer::from(inner_valid)),
    );
    let structs = StructArray::new(
        fields.clone(),
        vec![Arc::new(Int32Array::from(a)), Arc::new(b)],
        None,
    );
    let DataType::List(item) = &list_type else {
        unreachable!()
    };
    let column: ArrayRef = Arc::new(ListArray::new(
        item.clone(),
        OffsetBuffer::new(outer.into()),
        Arc::new(structs),
        Some(NullBuffer::from(outer_valid)),
    ));
    assert_eq!(column.data_type(), &list_type);
    let batch = RecordBatch::try_from_iter([("l", Arc::clone(&column))]).unwrap();
    let mut out = Vec::new();
    let props = parquet::file::properties::WriterProperties::builder()
        .set_data_page_row_count_limit(7)
        .set_write_batch_size(3)
        .build();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let expected = ParquetRecordBatchReaderBuilder::try_new(file.clone())
        .unwrap()
        .with_batch_size(rows)
        .build()
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .column(0)
        .clone();

    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    for target in [1, 20, 90, 1000] {
        let budget = BatchBudget::new(1, usize::MAX).with_target(target);
        let mut reader = nested_reader(&metadata, &file, 0, &budget);
        let mut row = 0;
        let mut short = 0;
        while row < rows {
            let want = rng.random_range(1..20);
            if rng.random_bool(0.2) {
                row += reader.skip(want).unwrap();
                continue;
            }
            let got = reader.read(want).unwrap();
            assert!(!got.is_empty());
            short += usize::from(got.len() < want.min(rows - row));
            assert_eq!(
                got.as_ref(),
                expected.slice(row, got.len()).as_ref(),
                "{target}"
            );
            row += got.len();
        }
        assert_eq!(row, rows);
        if target < 100 {
            assert!(short > 0, "no read was cut at target {target}");
        }
    }
}

/// `batch` written by the arrow-rs writer with its defaults.
fn arrow_rs_file(batch: &RecordBatch) -> Bytes {
    let mut out = Vec::new();
    let mut writer = parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

/// The tree of field `index` of a read of `metadata`.
fn nested_field(metadata: &ParquetFile, index: usize) -> NestedField {
    NestedField::new(&metadata.leaf_mapping().mapping().fields()[index]).unwrap()
}

/// The reader of field `index` of `file`, row group 0, as the decoder
/// makes it, with batches of `budget`.
fn nested_reader(
    metadata: &ParquetFile,
    file: &Bytes,
    index: usize,
    budget: &BatchBudget,
) -> NestedDecoder {
    let field = nested_field(metadata, index);
    let footer = decode_footer(file, &MetadataOptions::new()).unwrap();
    let schema = footer.schema_ptr().clone();
    let rg = &footer.row_groups()[0];
    let options = ChunkOptions::default();
    let leaves = field
        .leaves
        .iter()
        .map(|leaf| {
            let c = rg.column(leaf.column);
            let start = c
                .dictionary_page_offset()
                .unwrap_or_else(|| c.data_page_offset()) as usize;
            let data = file.slice(start..start + c.total_compressed_size() as usize);
            let meta = ChunkDecodeInfo::from_metadata(c, start as u64)
                .unwrap()
                .with_rows(rg.num_rows())
                .unwrap();
            let shape = leaf.shape_for_chunk(
                c.total_uncompressed_size() as u64,
                meta.num_values,
                options.max_page_size,
            );
            let column = schema.column(leaf.column);
            NestedLeafDecoder::try_new(data, column, &meta, &leaf.data_type, &options, shape)
                .unwrap()
        })
        .collect();
    NestedDecoder::new(Arc::new(field), leaves, budget)
}

/// The batches of a read of `file` by par1, as `metadata` reads it.
fn read_par1(
    metadata: ParquetFile,
    file: &Bytes,
    batch_size: usize,
    offset: usize,
    max_row_bytes: usize,
) -> Result<Vec<RecordBatch>> {
    metadata
        .scan(
            ScanOptions::new()
                .with_batch_size(batch_size)
                .with_offset(offset)
                .with_max_row_bytes(max_row_bytes),
        )?
        .into_reader(file.clone())
        .map(|batch| batch.and_then(par1_arrow::convert::batch_to_arrow))
        .collect()
}

/// Asserts that the first columns of `batches` hold `expected`, in order.
fn assert_column(batches: &[RecordBatch], expected: &dyn Array) {
    let mut at = 0;
    for batch in batches {
        let n = batch.num_rows();
        assert_eq!(
            batch.column(0).as_ref(),
            expected.slice(at, n).as_ref(),
            "{at}"
        );
        at += n;
    }
    assert_eq!(at, expected.len());
}

/// The bytes of the buffers of `data` and of its children.
fn array_bytes(data: &ArrayData) -> usize {
    let own: usize = data.buffers().iter().map(|b| b.len()).sum();
    let nulls = data.nulls().map_or(0, |n| n.buffer().len());
    own + nulls + data.child_data().iter().map(array_bytes).sum::<usize>()
}

/// A row of `2^20` null `FixedSizeBinary(16)` elements, estimated at 18
/// bytes each, before small rows: past a limit on one row of 8 MiB it is an
/// error naming the limit and the row, whatever the batch size; within one
/// of 32 MiB it reads; and a skip passes it whatever the limit.
#[test]
fn a_row_past_the_limit_is_an_error_and_a_skip_passes_it() {
    let big = 1usize << 20;
    let item = Arc::new(Field::new("item", DataType::FixedSizeBinary(16), true));
    let values = arrow_array::FixedSizeBinaryArray::new_null(16, big + 6);
    let offsets: Vec<i32> = [0, big, big + 1, big + 3, big + 6]
        .iter()
        .map(|&o| o as i32)
        .collect();
    let list = ListArray::new(
        item,
        OffsetBuffer::new(offsets.into()),
        Arc::new(values),
        None,
    );
    let batch = RecordBatch::try_from_iter([("l", Arc::new(list) as ArrayRef)]).unwrap();
    let file = arrow_rs_file(&batch);
    assert!(file.len() < 4096, "{} bytes", file.len());
    let metadata = || ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let expected = batch.column(0).clone();

    for batch_size in [1, 8192] {
        let e = read_par1(metadata(), &file, batch_size, 0, 8 << 20).unwrap_err();
        let message = e.to_string();
        assert!(
            message.contains("limit of 8388608 bytes on one row"),
            "{message}"
        );
        assert!(message.contains("Row 0 of row group 0"), "{message}");
    }
    let ours = read_par1(metadata(), &file, 8192, 0, 32 << 20).unwrap();
    assert_column(&ours, expected.as_ref());
    // Skipped: the limit does not apply, but to the page the rows after
    // are in
    let ours = read_par1(metadata(), &file, 2, 1, 2 << 10).unwrap();
    assert_column(&ours, expected.slice(1, 3).as_ref());
}

/// 16 null lists read as `FixedSizeList(_, size)` are padded with `size`
/// null elements each: the padding counts in the budget, which cuts the
/// batches or, past the limit on one row, makes it an error before anything
/// is allocated, for any size the schema gives.
#[test]
fn fixed_size_list_padding_is_budgeted() {
    let item = Arc::new(Field::new("item", DataType::Int32, true));
    let list = ListArray::new_null(item.clone(), 16);
    let batch = RecordBatch::try_from_iter([("l", Arc::new(list) as ArrayRef)]).unwrap();
    let file = arrow_rs_file(&batch);
    let as_fixed = |size: i32| {
        let schema = Arc::new(arrow_schema::Schema::new(vec![Field::new(
            "l",
            DataType::FixedSizeList(item.clone(), size),
            true,
        )]));
        ParquetFile::open(&file, OpenOptions::default())
            .unwrap()
            .with_requested_schema(&par1_arrow::schema_from_arrow(&schema).unwrap())
            .unwrap()
    };

    // As arrow-rs pads them
    let theirs = ParquetRecordBatchReaderBuilder::try_new_with_options(
        file.clone(),
        parquet::arrow::arrow_reader::ArrowReaderOptions::new()
            .with_schema(par1_arrow::convert::schema_to_arrow(as_fixed(1 << 10).schema()).unwrap()),
    )
    .unwrap()
    .build()
    .unwrap()
    .collect::<std::result::Result<Vec<_>, _>>()
    .unwrap();
    let ours = read_par1(as_fixed(1 << 10), &file, 8192, 0, 1 << 30).unwrap();
    assert_eq!(theirs.len(), 1);
    assert_column(&ours, theirs[0].column(0).as_ref());

    // 4 MiB of padding a row: batches of 3 rows within a 16 MiB target,
    // an error past a limit of 1 MiB on one row
    let ours = read_par1(as_fixed(1 << 20), &file, 8192, 0, 16 << 20).unwrap();
    assert_eq!(ours.iter().map(RecordBatch::num_rows).sum::<usize>(), 16);
    assert!(ours.iter().all(|b| b.num_rows() <= 3), "{}", ours.len());
    let e = read_par1(as_fixed(1 << 20), &file, 8192, 0, 1 << 20).unwrap_err();
    assert!(e.to_string().contains("limit of 1048576 bytes"), "{e}");
    // 8 GiB a row: past the default limit
    let e = read_par1(as_fixed(i32::MAX), &file, 8192, 0, 1 << 30).unwrap_err();
    assert!(e.to_string().contains("limit of 1073741824 bytes"), "{e}");
}

/// Plans and reads all of `reader` (of a field of `rows` rows) in batches
/// of at most 8192 rows, checking each against `expected`: the batches, and
/// the estimates of each of them.
fn read_all(reader: &mut NestedDecoder, expected: &dyn Array) -> Vec<(usize, u64)> {
    let mut at = 0;
    let mut batches = Vec::new();
    loop {
        let rows = reader.plan(8192).unwrap();
        if rows == 0 {
            break;
        }
        batches.push((rows, reader.bytes(rows)));
        let got = reader.read(rows).unwrap();
        assert_eq!(got.as_ref(), expected.slice(at, got.len()).as_ref(), "{at}");
        at += got.len();
    }
    assert_eq!(at, expected.len());
    batches
}

/// `struct { a: list<bool>, b: list<bool> }` with `a` empty and `b` of
/// 1000 elements a row: every leaf plans, not the first with the most
/// repetition, and the batches of a 64 KiB target come within it, at half
/// of what it holds at least.
#[test]
fn every_leaf_plans() {
    let rows = 200;
    let item = Arc::new(Field::new("item", DataType::Boolean, true));
    let empty = ListArray::new(
        item.clone(),
        OffsetBuffer::new(vec![0i32; rows + 1].into()),
        Arc::new(BooleanArray::from(Vec::<bool>::new())),
        None,
    );
    let offsets: Vec<i32> = (0..=rows).map(|r| (r * 1000) as i32).collect();
    let full = ListArray::new(
        item.clone(),
        OffsetBuffer::new(offsets.into()),
        Arc::new(BooleanArray::from(vec![true; rows * 1000])),
        None,
    );
    let list = DataType::List(item);
    let fields = Fields::from(vec![
        Field::new("a", list.clone(), true),
        Field::new("b", list, true),
    ]);
    let s = StructArray::new(fields, vec![Arc::new(empty), Arc::new(full)], None);
    let batch = RecordBatch::try_from_iter([("s", Arc::new(s) as ArrayRef)]).unwrap();
    let file = arrow_rs_file(&batch);
    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let target = 64 << 10;
    let budget = BatchBudget::new(1, 1 << 30).with_target(target);
    let mut reader = nested_reader(&metadata, &file, 0, &budget);
    assert_eq!(reader.plan(1).unwrap(), 1);
    let row = reader.bytes(1);
    let batches = read_all(&mut reader, batch.column(0).as_ref());
    let (most, _) = batches[0];
    for &(rows, bytes) in &batches {
        assert!(bytes <= target, "{rows} rows of {bytes} bytes");
    }
    assert!(most as u64 * 2 * row >= target, "{most} rows");
    assert_eq!(reader.decoded(), [rows as u64, rows as u64 * 1000]);
}

/// A list of lists, `depth` deep, of booleans, `large` lists or not: one row
/// whose outer list holds `k` elements, each a list of one list of ... one
/// null boolean. Each level opens `depth - 1` lists.
fn deep_lists(depth: usize, k: usize, large: bool) -> ArrayRef {
    let mut array: ArrayRef = Arc::new(BooleanArray::from(vec![None::<bool>; k]));
    for level in 0..depth {
        let field = Arc::new(Field::new("item", array.data_type().clone(), true));
        let ends: Vec<usize> = match level + 1 == depth {
            true => vec![0, k],
            false => (0..=k).collect(),
        };
        array = match large {
            false => {
                let offsets: Vec<i32> = ends.iter().map(|&e| e as i32).collect();
                Arc::new(ListArray::new(
                    field,
                    OffsetBuffer::new(offsets.into()),
                    array,
                    None,
                ))
            }
            true => {
                let offsets: Vec<i64> = ends.iter().map(|&e| e as i64).collect();
                Arc::new(LargeListArray::new(
                    field,
                    OffsetBuffer::new(offsets.into()),
                    array,
                    None,
                ))
            }
        };
    }
    array
}

/// Finding: the estimate counted 2 bytes and the slot a level, not the list
/// offsets a level opens at every depth: at depth 40 an array was 52 times
/// its estimate, at depth 120 of large lists 317 times. The estimate now
/// bounds the arrays, within a few percent at any depth.
#[test]
fn estimates_bound_the_arrays_at_any_depth() {
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(estimates_bound_the_arrays_at_any_depth_inner)
        .unwrap()
        .join()
        .unwrap();
}

fn estimates_bound_the_arrays_at_any_depth_inner() {
    for (depth, large) in [(1, false), (40, false), (120, true)] {
        let k = 2000;
        let column = deep_lists(depth, k, large);
        let batch = RecordBatch::try_from_iter([("l", Arc::clone(&column))]).unwrap();
        let file = arrow_rs_file(&batch);
        assert!(file.len() < 64 << 10, "{}", file.len());
        let metadata = ParquetFile::open(&file, OpenOptions::default())
            .unwrap()
            .with_schema_hint(&par1_arrow::schema_from_arrow(batch.schema_ref()).unwrap())
            .unwrap();
        let budget = BatchBudget::new(1, 1 << 30);
        let mut reader = nested_reader(&metadata, &file, 0, &budget);
        assert_eq!(reader.plan(1).unwrap(), 1);
        let estimate = reader.bytes(1);
        let array = reader.read(1).unwrap();
        assert_eq!(array.as_ref(), column.as_ref());
        // The arrays and the levels, but the pages
        let actual = array_bytes(&array.to_data()) + 2 * k;
        assert!(
            actual as u64 <= estimate,
            "depth {depth}: {actual} of {estimate}"
        );
        assert!(
            estimate - PAGE_BYTES <= actual as u64 * 21 / 20,
            "depth {depth}: {actual} of {estimate}"
        );
    }
}

/// Finding: shares of the target in proportion to the width of a slot gave
/// `a` nearly all of it and `b` nearly none, so that every batch was cut to
/// one row by `b`, after `a` scanned ahead to its share again. The leaves
/// now take the target together, and decode each level once.
#[test]
fn lopsided_leaves_share_the_target() {
    let rows = 400;
    let fsb = Arc::new(Field::new("item", DataType::FixedSizeBinary(1024), true));
    let inner_type = DataType::List(fsb.clone());
    let inner = ListArray::new(
        fsb,
        OffsetBuffer::new(vec![0i32; rows * 50 + 1].into()),
        Arc::new(FixedSizeBinaryArray::new_null(1024, 0)),
        Some(NullBuffer::new_null(rows * 50)),
    );
    let offsets: Vec<i32> = (0..=rows).map(|r| (r * 50) as i32).collect();
    let inner_field = Arc::new(Field::new("item", inner_type, true));
    let a = ListArray::new(
        inner_field,
        OffsetBuffer::new(offsets.into()),
        Arc::new(inner),
        None,
    );
    let item = Arc::new(Field::new("item", DataType::Boolean, true));
    let offsets: Vec<i32> = (0..=rows).map(|r| (r * 200) as i32).collect();
    let values: Vec<bool> = (0..rows * 200).map(|i| i % 3 == 0).collect();
    let b = ListArray::new(
        item,
        OffsetBuffer::new(offsets.into()),
        Arc::new(BooleanArray::from(values)),
        None,
    );
    let fields = Fields::from(vec![
        Field::new("a", a.data_type().clone(), true),
        Field::new("b", b.data_type().clone(), true),
    ]);
    let s = StructArray::new(fields, vec![Arc::new(a), Arc::new(b)], None);
    let batch = RecordBatch::try_from_iter([("s", Arc::new(s) as ArrayRef)]).unwrap();
    let file = arrow_rs_file(&batch);
    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let field = nested_field(&metadata, 0);
    let target = 32 << 10;
    let budget = BatchBudget::new(field.weight(), 1 << 30).with_target(target);
    let mut reader = nested_reader(&metadata, &file, 0, &budget);
    let start = std::time::Instant::now();
    let batches = read_all(&mut reader, batch.column(0).as_ref());
    let total: u64 = batches.iter().map(|&(_, b)| b).sum();
    for &(rows, bytes) in &batches {
        assert!(rows == 1 || bytes <= target, "{rows} rows of {bytes} bytes");
    }
    // Within twice the fewest batches the target allows
    let fewest = total.div_ceil(target) as usize;
    assert!(
        batches.len() <= 2 * fewest + 1,
        "{} batches, {fewest}",
        batches.len()
    );
    assert_eq!(reader.decoded(), [rows as u64 * 50, rows as u64 * 200]);
    assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
}

/// `list<bool>` columns `l0`, `l1`, ... of `columns` columns, each of a row
/// of `big` null elements and a row of one.
fn big_rows(columns: usize, big: usize) -> RecordBatch {
    let item = Arc::new(Field::new("item", DataType::Boolean, true));
    let list = || -> ArrayRef {
        Arc::new(ListArray::new(
            item.clone(),
            OffsetBuffer::new(vec![0i32, big as i32, big as i32 + 1].into()),
            Arc::new(BooleanArray::from(vec![None::<bool>; big + 1])),
            None,
        ))
    };
    RecordBatch::try_from_iter((0..columns).map(|i| (format!("l{i}"), list()))).unwrap()
}

/// Finding: every nested column of a batch planned its first row against
/// the whole limit on one row, so that K columns could hold K times it
/// before the batch failed. The columns now plan against what the others
/// left of it.
#[test]
fn the_limit_on_one_row_is_shared_by_the_columns() {
    // A first row of about 0.7 MiB a column: 300K levels of 19 bits
    let batch = big_rows(2, 300_000);
    let file = arrow_rs_file(&batch);
    assert!(file.len() < 64 << 10, "{}", file.len());
    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let max_row = 1 << 20;
    let budget = BatchBudget::new(6, max_row);
    let name = || "the row".to_string();
    // Either column alone fits
    let mut one = nested_reader(&metadata, &file, 1, &budget);
    assert_eq!(plan_rows(&mut [&mut one], 8192, &name).unwrap(), 2);
    let alone = one.bytes(1);
    assert!(alone > 600 << 10 && alone < max_row as u64, "{alone}");
    // Both do not, and hold no more than the limit when they fail
    let mut first = nested_reader(&metadata, &file, 0, &budget);
    let mut second = nested_reader(&metadata, &file, 1, &budget);
    let e = plan_rows(&mut [&mut first, &mut second], 8192, &name).unwrap_err();
    assert!(
        e.to_string().contains("limit of 1048576 bytes on one row"),
        "{e}"
    );
    let held = first.held(false) + second.held(false);
    assert!(
        held > max_row as u64 && held <= max_row as u64 + 16,
        "{held}"
    );
    // As the decoder reads them
    let e = read_par1(metadata.clone(), &file, 8192, 0, max_row).unwrap_err();
    assert!(e.to_string().contains("Row 0 of row group 0"), "{e}");
    let ours = read_par1(metadata, &file, 8192, 0, 2 * max_row).unwrap();
    assert_column(&ours, batch.column(0).as_ref());
}

/// Finding: the value bytes of a byte array leaf were not estimated, only
/// its offsets: lists of long strings made batches of many times the
/// target. They are estimated from the chunk's metadata now.
#[test]
fn value_bytes_of_byte_arrays_shorten_batches() {
    let rows = 200;
    let item = Arc::new(Field::new("item", DataType::Utf8, true));
    let long = "x".repeat(1000);
    let values = StringArray::from(vec![long.as_str(); rows * 10]);
    let offsets: Vec<i32> = (0..=rows).map(|r| (r * 10) as i32).collect();
    let list = ListArray::new(
        item,
        OffsetBuffer::new(offsets.into()),
        Arc::new(values),
        None,
    );
    let batch = RecordBatch::try_from_iter([("l", Arc::new(list) as ArrayRef)]).unwrap();
    // Without a dictionary, whose indices do not tell the bytes they select
    let props = parquet::file::properties::WriterProperties::builder()
        .set_dictionary_enabled(false)
        .build();
    let mut out = Vec::new();
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(out);
    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let target = 64 << 10;
    let budget = BatchBudget::new(1, 1 << 30).with_target(target);
    let mut reader = nested_reader(&metadata, &file, 0, &budget);
    let mut at = 0;
    while at < rows {
        let n = reader.plan(8192).unwrap();
        let got = reader.read(n).unwrap();
        let list = got.as_any().downcast_ref::<ListArray>().unwrap();
        let strings = list
            .values()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let bytes = strings.values().len();
        assert!(bytes <= target as usize, "{n} rows of {bytes} bytes");
        assert!(bytes * 4 >= target as usize, "{n} rows of {bytes} bytes");
        at += n;
    }
    // Not against the limit on one row: a lying footer only shortens batches
    let shape = nested_field(&metadata, 0).leaves[0].shape_for_chunk(u64::MAX, 1, 1 << 20);
    assert_eq!(shape.cost.value, 8 << 20);
}

/// The estimates of a dictionary leaf (its key, the integers of building a
/// batch's dictionary, its value twice and a distinct value's share) and of
/// a fixed-size list (padding, and twice what is below it, which padding
/// copies).
#[test]
fn estimates_of_dictionaries_and_fixed_size_lists() {
    let item = Arc::new(Field::new("item", DataType::Utf8, true));
    let values = StringArray::from(vec![Some("a"), None, Some("b"), Some("c")]);
    let list = ListArray::new(
        item,
        OffsetBuffer::new(vec![0i32, 4, 4].into()),
        Arc::new(values),
        Some(NullBuffer::from(vec![true, false])),
    );
    let batch = RecordBatch::try_from_iter([("l", Arc::new(list) as ArrayRef)]).unwrap();
    let file = arrow_rs_file(&batch);
    let open = |data_type: DataType| {
        let schema = Arc::new(Schema::new(vec![Field::new("l", data_type, true)]));
        let metadata = ParquetFile::open(&file, OpenOptions::default())
            .unwrap()
            .with_requested_schema(&par1_arrow::schema_from_arrow(&schema).unwrap())
            .unwrap();
        nested_field(&metadata, 0).leaves[0].shape.clone()
    };
    // A nullable list (definition 1, elements at 2) of nullable values (3)
    let key = DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8));
    let item = Arc::new(Field::new("item", key, true));
    let shape = open(DataType::List(item));
    let slot = 2 + 12 + 2 * 4 + super::DISTINCT_BYTES;
    assert_eq!(shape.cost.weight, slot + 2);
    let c = &shape.cost;
    let leaf = 32 + slot * 8;
    assert_eq!(
        (c.base, &c.by_def[..], &c.by_rep[..]),
        (18, &[32, 32, leaf, leaf][..], &[0, 32][..])
    );

    let item = Arc::new(Field::new("item", DataType::Utf8, true));
    let shape = open(DataType::FixedSizeList(item, 3));
    let c = &shape.cost;
    // The leaf's validity, slot and value bytes twice; a null or empty list
    // padded with 3 slots of 32 bits and a validity bit
    assert_eq!(c.base, 16 + 1 + 2);
    assert_eq!(c.by_def, [32 + 3 * 33, 32 + 3 * 33, 32 + 64, 32 + 64]);
    assert_eq!(c.by_rep, [0, 32]);
    assert_eq!(c.value_scale, 16);
}

/// `struct { a: list<bool>, b: list<bool> }` of `rows` rows, of `a_len`
/// elements in `a` a row and `b_lens[r % b_lens.len()]` in `b` at row `r`.
fn two_lists(rows: usize, a_len: usize, b_lens: &[usize]) -> RecordBatch {
    let item = Arc::new(Field::new("item", DataType::Boolean, true));
    let list = |lens: &dyn Fn(usize) -> usize| -> ArrayRef {
        let mut offsets = vec![0i32];
        for r in 0..rows {
            offsets.push(offsets[r] + lens(r) as i32);
        }
        let n = offsets[rows] as usize;
        Arc::new(ListArray::new(
            item.clone(),
            OffsetBuffer::new(offsets.into()),
            Arc::new(BooleanArray::from(vec![true; n])),
            None,
        ))
    };
    let a = list(&|_| a_len);
    let b = list(&|r| b_lens[r % b_lens.len()]);
    let fields = Fields::from(vec![
        Field::new("a", a.data_type().clone(), true),
        Field::new("b", b.data_type().clone(), true),
    ]);
    let s = StructArray::new(fields, vec![a, b], None);
    RecordBatch::try_from_iter([("s", Arc::new(s) as ArrayRef)]).unwrap()
}

/// The elements of a row of a `list<bool>` leaf of `shape` estimated at
/// about `bytes` bytes.
fn elements_for(shape: &LeafShape, bytes: u64) -> usize {
    let c = &shape.cost;
    let max = usize::from(shape.max_def);
    let level = c.base + c.by_def[max] - c.by_rep[1];
    (bytes * 8 / level) as usize
}

/// Finding: the first row of a batch was judged against the limit on one
/// row less what the other leaves held, rows they had decoded ahead for
/// later batches included: a file read at batch size 1 failed at batch
/// size 7. A row is now judged by what it costs, at any batch size.
#[test]
fn the_limit_on_one_row_does_not_depend_on_the_batch_size() {
    let cap: u64 = 1 << 20;
    let probe = arrow_rs_file(&two_lists(1, 1, &[1]));
    let metadata = ParquetFile::open(&probe, OpenOptions::default()).unwrap();
    let field = nested_field(&metadata, 0);
    let elements = |leaf: usize, share: f64| {
        elements_for(&field.leaves[leaf].shape, (cap as f64 * share) as u64)
    };
    let rows = 12;
    // Rows of 0.2 of the limit in `a`, of 0.1, 0.1 and 0.75 in `b`: each
    // row fits
    let fits = two_lists(
        rows,
        elements(0, 0.2),
        &[elements(1, 0.1), elements(1, 0.1), elements(1, 0.75)],
    );
    let file = arrow_rs_file(&fits);
    let open = || ParquetFile::open(&file, OpenOptions::default()).unwrap();
    for batch_size in 1..=rows {
        let ours = read_par1(open(), &file, batch_size, 0, cap as usize)
            .unwrap_or_else(|e| panic!("batch size {batch_size}: {e}"));
        assert_column(&ours, fits.column(0).as_ref());
    }
    // A row of 0.2 and 0.85: past it, at any batch size
    let past = two_lists(
        rows,
        elements(0, 0.2),
        &[elements(1, 0.1), elements(1, 0.1), elements(1, 0.85)],
    );
    let file = arrow_rs_file(&past);
    let open = || ParquetFile::open(&file, OpenOptions::default()).unwrap();
    for batch_size in 1..=rows {
        let e = read_par1(open(), &file, batch_size, 0, cap as usize).unwrap_err();
        let message = e.to_string();
        assert!(
            message.contains("Row 2 of row group 0"),
            "{batch_size}: {message}"
        );
    }
}

/// The buffer of levels ahead drops the levels read once they are as many
/// as those left, and shrinks once a row much larger than those after it
/// is read: across many small batches after a row of 2M levels, it holds a
/// few batches of levels and room for a few times them.
#[test]
fn the_buffer_of_levels_ahead_is_drained_and_shrunk() {
    let big = 2 << 20;
    let rows = 2000;
    let item = Arc::new(Field::new("item", DataType::Boolean, true));
    let mut offsets = vec![0i32, big];
    for r in 1..rows {
        offsets.push(offsets[r] + 3);
    }
    let n = offsets[rows] as usize;
    let list = ListArray::new(
        item,
        OffsetBuffer::new(offsets.into()),
        Arc::new(BooleanArray::from(vec![None::<bool>; n])),
        None,
    );
    let batch = RecordBatch::try_from_iter([("l", Arc::new(list) as ArrayRef)]).unwrap();
    let file = arrow_rs_file(&batch);
    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let budget = BatchBudget::new(1, 1 << 30);
    let mut reader = nested_reader(&metadata, &file, 0, &budget);
    let expected = batch.column(0);
    let mut at = 0;
    let mut most = 0;
    while at < rows {
        let want = if at == 0 { 1 } else { 10 };
        let n = reader.plan(want).unwrap();
        let got = reader.read(n).unwrap();
        assert_eq!(got.as_ref(), expected.slice(at, n).as_ref(), "{at}");
        at += n;
        let [(len, room)] = reader.ahead_buffers()[..] else {
            panic!("one leaf");
        };
        if at > 100 {
            most = most.max(len);
            assert!(
                room <= (1 << 20).max(4 * len),
                "{at}: room for {room} of {len}"
            );
        }
    }
    // A few batches of 30 levels, and the block decoded ahead
    assert!(most <= 4 * 4096, "{most}");
}

#[test]
fn flat_struct_reads_across_all_valid_and_nullable_pages() {
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;

    let write_multi_page = |batch: &RecordBatch| -> Bytes {
        let mut buf = Vec::new();
        let props = WriterProperties::builder()
            .set_data_page_row_count_limit(128)
            .set_dictionary_enabled(false)
            .build();
        let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
        Bytes::from(buf)
    };

    let rows = 512usize;
    let fields = Fields::from(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
    ]);

    // Case 1: completely non-null multi-page nullable struct (hits skip_max_runs across all pages).
    let a1: ArrayRef = Arc::new(Int32Array::from_iter_values(0..rows as i32));
    let b1: ArrayRef = Arc::new(Int32Array::from_iter_values(
        (0..rows as i32).map(|v| v * 3),
    ));
    let s1 = StructArray::new(fields.clone(), vec![a1, b1], None);
    let batch1 = RecordBatch::try_from_iter([("s", Arc::new(s1) as ArrayRef)]).unwrap();
    let file1 = write_multi_page(&batch1);
    let meta1 = ParquetFile::open(&file1, OpenOptions::default()).unwrap();
    let budget = BatchBudget::new(1, 1 << 30);
    let mut reader1 = nested_reader(&meta1, &file1, 0, &budget);
    let got1 = reader1.read(rows).unwrap();
    assert_eq!(got1.as_ref(), batch1.column(0).as_ref());
    assert!(got1.nulls().is_none());

    // Case 2: first 300 rows all-valid (spanning multiple pages), then mid-page struct nulls
    // and leaf nulls (exercises all-max -> mixed-null mid-batch transition).
    let struct_nulls = NullBuffer::from_iter((0..rows).map(|i| !(i >= 300 && i % 11 == 0)));
    let a2: ArrayRef = Arc::new(Int32Array::from_iter((0..rows).map(|i| {
        if i >= 300 && i % 7 == 0 {
            None
        } else {
            Some(i as i32)
        }
    })));
    let b2: ArrayRef = Arc::new(Int32Array::from_iter((0..rows).map(|i| {
        if i >= 350 && i % 5 == 0 {
            None
        } else {
            Some((i as i32) * 2)
        }
    })));
    let s2 = StructArray::new(fields, vec![a2, b2], Some(struct_nulls));
    let batch2 = RecordBatch::try_from_iter([("s", Arc::new(s2) as ArrayRef)]).unwrap();
    let file2 = write_multi_page(&batch2);
    let meta2 = ParquetFile::open(&file2, OpenOptions::default()).unwrap();
    let mut reader2 = nested_reader(&meta2, &file2, 0, &budget);
    let got2 = reader2.read(rows).unwrap();
    assert_eq!(got2.as_ref(), batch2.column(0).as_ref());
}

#[test]
fn read_selected_matches_reference_across_masks_schemas_and_tight_budgets() {
    use arrow_buffer::BooleanBuffer;
    use parquet::arrow::arrow_reader::RowSelection as ArrowRowSelection;

    use crate::selection::WindowSelection;

    let mut rng = StdRng::seed_from_u64(0x5E1E_C7ED);
    let rows = 140usize;

    // 1. Multi-leaf non-repeated Struct<i32, Utf8> transitioning from all-valid
    //    rows (across multiple pages) into struct-null and leaf-null rows.
    let struct_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("s", DataType::Utf8, true),
    ]);
    let struct_nulls = NullBuffer::from_iter((0..rows).map(|i| !(i >= 60 && i % 9 == 0)));
    let sa: ArrayRef = Arc::new(Int32Array::from_iter((0..rows).map(|i| {
        if i >= 60 && i % 7 == 0 {
            None
        } else {
            Some(i as i32)
        }
    })));
    let ss: ArrayRef = Arc::new(StringArray::from_iter((0..rows).map(|i| {
        if i >= 70 && i % 5 == 0 {
            None
        } else if i % 3 == 0 {
            Some(format!("long_struct_value_{i:04}_padding_beyond_12b"))
        } else {
            Some(format!("v{i}"))
        }
    })));
    let struct_col: ArrayRef = Arc::new(StructArray::new(
        struct_fields,
        vec![sa, ss],
        Some(struct_nulls),
    ));

    // 2. Deeply nested multi-leaf List<Struct<i32, List<Utf8>>> (max_rep = 2).
    let inner_type = DataType::List(Arc::new(Field::new("item", DataType::Utf8, true)));
    let nested_fields = Fields::from(vec![
        Field::new("a", DataType::Int32, true),
        Field::new("b", inner_type.clone(), true),
    ]);
    let list_type = DataType::List(Arc::new(Field::new(
        "item",
        DataType::Struct(nested_fields.clone()),
        false,
    )));
    let (mut outer, mut outer_valid) = (vec![0i32], Vec::new());
    let (mut a, mut inner, mut inner_valid, mut b_vals) =
        (Vec::new(), vec![0i32], Vec::new(), Vec::new());
    for row in 0..rows {
        let valid = rng.random_bool(0.8);
        outer_valid.push(valid);
        let n = if valid { rng.random_range(0..5) } else { 0 };
        for _ in 0..n {
            a.push(rng.random_bool(0.75).then(|| rng.random_range(-500..500)));
            let iv = rng.random_bool(0.75);
            inner_valid.push(iv);
            let m = if iv { rng.random_range(0..4) } else { 0 };
            for j in 0..m {
                b_vals.push(rng.random_bool(0.75).then(|| {
                    if (row + j) % 2 == 0 {
                        format!("nested_long_payload_{row:03}_{j}_beyond_inline")
                    } else {
                        format!("s{row}_{j}")
                    }
                }));
            }
            inner.push(b_vals.len() as i32);
        }
        outer.push(a.len() as i32);
    }
    let DataType::List(inner_item) = &inner_type else {
        unreachable!()
    };
    let b_arr = ListArray::new(
        inner_item.clone(),
        OffsetBuffer::new(inner.into()),
        Arc::new(StringArray::from(b_vals)),
        Some(NullBuffer::from(inner_valid)),
    );
    let inner_structs = StructArray::new(
        nested_fields,
        vec![Arc::new(Int32Array::from(a)), Arc::new(b_arr)],
        None,
    );
    let DataType::List(outer_item) = &list_type else {
        unreachable!()
    };
    let list_col: ArrayRef = Arc::new(ListArray::new(
        outer_item.clone(),
        OffsetBuffer::new(outer.into()),
        Arc::new(inner_structs),
        Some(NullBuffer::from(outer_valid)),
    ));

    let batch = RecordBatch::try_from_iter([("s", struct_col), ("l", list_col)]).unwrap();
    let mut files = Vec::new();
    for version in [
        parquet::file::properties::WriterVersion::PARQUET_1_0,
        parquet::file::properties::WriterVersion::PARQUET_2_0,
    ] {
        let mut out = Vec::new();
        let props = parquet::file::properties::WriterProperties::builder()
            .set_writer_version(version)
            .set_data_page_row_count_limit(7)
            .set_write_batch_size(3)
            .build();
        let mut writer =
            parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        files.push(Bytes::from(out));
    }

    let masks: Vec<(&str, Vec<bool>)> = vec![
        ("all_false", vec![false; rows]),
        ("all_true", vec![true; rows]),
        (
            "ultra_sparse",
            (0..rows).map(|i| i == 3 || i == 117).collect(),
        ),
        ("alternating_50", (0..rows).map(|i| i % 2 == 0).collect()),
        (
            "dense_fragmented_80",
            (0..rows).map(|i| i % 5 != 0).collect(),
        ),
        (
            "dense_clustered_80",
            (0..rows).map(|i| !(20..48).contains(&i)).collect(),
        ),
        (
            "mixed_runs",
            (0..rows)
                .map(|i| (10..28).contains(&i) || i == 55 || (80..95).contains(&i) || i == 139)
                .collect(),
        ),
    ];

    for file in &files {
        let metadata = ParquetFile::open(file, OpenOptions::default()).unwrap();

        for col_idx in [0usize, 1] {
            for (name, bits) in &masks {
                let bool_arr = BooleanArray::from(bits.clone());
                let arrow_sel = ArrowRowSelection::from_filters(&[bool_arr]);
                let expected_batches: Vec<RecordBatch> =
                    ParquetRecordBatchReaderBuilder::try_new(file.clone())
                        .unwrap()
                        .with_batch_size(rows.max(1))
                        .with_row_selection(arrow_sel)
                        .build()
                        .unwrap()
                        .collect::<std::result::Result<_, _>>()
                        .unwrap();
                let expected: Option<ArrayRef> =
                    expected_batches.first().map(|b| b.column(col_idx).clone());
                assert!(
                    expected_batches.len() <= 1,
                    "single batch expected for {name}"
                );
                let expected_len = expected.as_ref().map_or(0, |a| a.len());
                let full_sel =
                    WindowSelection::from_boolean_buffer(&BooleanBuffer::from(bits.clone()));

                for compact_views in [false, true] {
                    // Tight targets force mid-mask synchronized BatchBudget splits
                    // across all leaves of the nested column.
                    for target in [40u64, 240, 1 << 20] {
                        let budget = BatchBudget::new(1, usize::MAX).with_target(target);
                        let mut reader = nested_reader(&metadata, file, col_idx, &budget);
                        let mut out_offset = 0usize;
                        let mut row = 0usize;
                        let mut short_splits = 0usize;
                        while row < rows {
                            let win_len = (rows - row).min(45);
                            let win_sel = full_sel.slice(row, win_len);
                            let (part, consumed) =
                                reader.read_selected(&win_sel, compact_views).unwrap();
                            assert!(consumed > 0, "must make progress for {name}");
                            let sub_sel = win_sel.slice(0, consumed);
                            assert_eq!(
                                part.len(),
                                sub_sel.selected_count(),
                                "selected count mismatch for col={col_idx} {name} target={target}"
                            );
                            if consumed < win_len {
                                short_splits += 1;
                            }
                            if !part.is_empty() {
                                let exp_slice = expected
                                    .as_ref()
                                    .expect("non-empty expected array")
                                    .slice(out_offset, part.len());
                                assert_eq!(
                                    part.as_ref(),
                                    exp_slice.as_ref(),
                                    "mismatch for col={col_idx} mask={name} compact={compact_views} target={target}"
                                );
                                out_offset += part.len();
                            }
                            row += consumed;
                        }
                        assert_eq!(row, rows);
                        assert_eq!(out_offset, expected_len);
                        if col_idx == 1 && target == 40 && *name == "mixed_runs" {
                            assert!(
                                short_splits > 0,
                                "tight target must trigger mid-mask lockstep budget splits"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn read_selected_enforces_max_row_bytes_only_on_surviving_rows() {
    use arrow_buffer::BooleanBuffer;

    use crate::selection::WindowSelection;

    // Row 0 has 1 element, row 1 has 4000 elements (large), row 2 has 1 element.
    let item = Arc::new(Field::new("item", DataType::Int32, false));
    let mut vals = Vec::new();
    let mut offsets = vec![0i32];
    vals.push(10);
    offsets.push(vals.len() as i32);
    vals.extend(0..4000);
    offsets.push(vals.len() as i32);
    vals.push(20);
    offsets.push(vals.len() as i32);
    let col: ArrayRef = Arc::new(ListArray::new(
        item,
        OffsetBuffer::new(offsets.into()),
        Arc::new(Int32Array::from(vals)),
        None,
    ));
    let batch = RecordBatch::try_from_iter([("l", col)]).unwrap();
    let file = arrow_rs_file(&batch);
    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    // Limit smaller than row 1 (~4000 * 6B = 24 KB + page), large enough for rows 0 and 2.
    let tight_budget = BatchBudget::new(1, 8_192);

    // Selecting row 0 and row 2 skips row 1 without triggering max_row_bytes.
    let skip_big =
        WindowSelection::from_boolean_buffer(&BooleanBuffer::from(vec![true, false, true]));
    let mut r_ok = nested_reader(&metadata, &file, 0, &tight_budget);
    let (got, consumed) = r_ok.read_selected(&skip_big, true).unwrap();
    assert_eq!(consumed, 3);
    assert_eq!(got.len(), 2);

    // Selecting row 1 must fail with max_row_bytes error.
    let keep_big =
        WindowSelection::from_boolean_buffer(&BooleanBuffer::from(vec![false, true, false]));
    let mut r_err = nested_reader(&metadata, &file, 0, &tight_budget);
    let err = r_err.read_selected(&keep_big, true).unwrap_err();
    assert!(
        err.to_string().contains("limit of"),
        "expected row_too_large error, got {err}"
    );
}

#[test]
fn read_selected_batched_enforces_max_row_bytes_and_skips_huge_unselected_rows() {
    use arrow_buffer::BooleanBuffer;

    use crate::selection::WindowSelection;

    // Test both a single-block huge row (4,000 elems < SCAN_BLOCK) and a
    // multi-block huge row (20,000 elems > 4 * SCAN_BLOCK) on row 1 after a
    // tiny surviving row 0, so row 1 is processed inside `take_selected_mask_repeated`.
    for huge_elems in [4_000usize, 20_000usize] {
        let item = Arc::new(Field::new("item", DataType::Int32, false));
        let mut vals = Vec::with_capacity(huge_elems + 2);
        let mut offsets = vec![0i32];
        vals.push(10);
        offsets.push(vals.len() as i32);
        vals.extend(0..huge_elems as i32);
        offsets.push(vals.len() as i32);
        vals.push(20);
        offsets.push(vals.len() as i32);
        let col: ArrayRef = Arc::new(ListArray::new(
            item,
            OffsetBuffer::new(offsets.into()),
            Arc::new(Int32Array::from(vals)),
            None,
        ));
        let batch = RecordBatch::try_from_iter([("l", col)]).unwrap();
        let file = arrow_rs_file(&batch);
        let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();
        let tight_budget = BatchBudget::new(1, 8_192);

        // 1. `[true, false, true]`: tiny row 0 taken first, then huge unselected
        //    row 1 skipped in O(1) memory via `skip_stream(0)`, then row 2 taken.
        let skip_huge =
            WindowSelection::from_boolean_buffer(&BooleanBuffer::from(vec![true, false, true]));
        let mut r_ok = nested_reader(&metadata, &file, 0, &tight_budget);
        let (got, consumed) = r_ok.read_selected(&skip_huge, true).unwrap();
        assert_eq!(consumed, 3, "huge_elems={huge_elems}");
        assert_eq!(got.len(), 2, "huge_elems={huge_elems}");
        let got_list = got.as_any().downcast_ref::<ListArray>().unwrap();
        let got_vals = got_list
            .values()
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap();
        assert_eq!(got_vals.values(), &[10, 20]);
        for &(len, room) in &r_ok.ahead_buffers() {
            assert!(
                len <= 4096 && room <= 2 * 4096,
                "unselected huge row must not buffer unbounded levels: len={len}, room={room}"
            );
        }

        // 2. `[true, true, false]`: tiny row 0 succeeds, then huge selected row 1
        //    must fail with `max_row_bytes` (`limit of`) inside `take_selected_mask_repeated`.
        let keep_huge =
            WindowSelection::from_boolean_buffer(&BooleanBuffer::from(vec![true, true, false]));
        let mut r_err = nested_reader(&metadata, &file, 0, &tight_budget);
        let err = r_err.read_selected(&keep_huge, true).unwrap_err();
        assert!(
            err.to_string().contains("limit of"),
            "huge_elems={huge_elems}: expected row_too_large error, got {err}"
        );
    }
}

#[test]
fn read_selected_splits_large_string_lists_under_tight_budget() {
    use arrow_array::StringArray;
    use arrow_buffer::BooleanBuffer;

    use crate::selection::WindowSelection;

    // 40 rows of `List<Utf8>`, each holding 2 strings of 4 KiB (~8 KiB/row).
    let n = 40usize;
    let item = Arc::new(Field::new("item", DataType::Utf8, false));
    let mut strings = Vec::with_capacity(n * 2);
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0i32);
    for row in 0..n {
        for elem in 0..2 {
            let prefix = format!("row-{row:03}-elem-{elem}-");
            let mut s = String::with_capacity(4096);
            s.push_str(&prefix);
            while s.len() < 4096 {
                s.push('x');
            }
            strings.push(s);
        }
        offsets.push(strings.len() as i32);
    }
    let col: ArrayRef = Arc::new(ListArray::new(
        item,
        OffsetBuffer::new(offsets.into()),
        Arc::new(StringArray::from(strings)),
        None,
    ));
    let batch = RecordBatch::try_from_iter([("big_strs", Arc::clone(&col))]).unwrap();
    let file = arrow_rs_file(&batch);
    let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();

    // Select 10 scattered rows (~80 KiB total string bytes) under a 16 KiB
    // soft target so `retained_bytes` must account for `value_bits` and split
    // across multiple batches even with `compact_views = true`.
    let mask_vec: Vec<bool> = (0..n).map(|i| i % 4 == 0).collect();
    let mut exp_strings = Vec::new();
    let mut exp_offsets = vec![0i32];
    for (row, &keep) in mask_vec.iter().enumerate() {
        if keep {
            for elem in 0..2 {
                let prefix = format!("row-{row:03}-elem-{elem}-");
                let mut s = String::with_capacity(4096);
                s.push_str(&prefix);
                while s.len() < 4096 {
                    s.push('x');
                }
                exp_strings.push(s);
            }
            exp_offsets.push(exp_strings.len() as i32);
        }
    }
    let expected: ArrayRef = Arc::new(ListArray::new(
        Arc::new(Field::new("item", DataType::Utf8, false)),
        OffsetBuffer::new(exp_offsets.into()),
        Arc::new(StringArray::from(exp_strings)),
        None,
    ));
    let sel = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(mask_vec));
    let budget = BatchBudget::new(1, 256 << 10).with_target(16 << 10);

    let mut reader = nested_reader(&metadata, &file, 0, &budget);
    let mut out_offset = 0usize;
    let mut batches = 0usize;
    let mut pos = 0usize;
    while pos < n {
        let sub = sel.slice(pos, n - pos);
        let (arr, consumed) = reader.read_selected(&sub, true).unwrap();
        assert!(consumed > 0, "must make forward progress");
        if !arr.is_empty() {
            let exp_slice = expected.slice(out_offset, arr.len());
            assert_eq!(arr.as_ref(), exp_slice.as_ref());
            out_offset += arr.len();
            batches += 1;
        }
        pos += consumed;
    }
    assert_eq!(out_offset, expected.len());
    assert!(
        batches >= 3,
        "expected tight 16 KiB target to split ~80 KiB of List<Utf8> strings into >= 3 batches, got {batches}"
    );
}

#[test]
fn read_selected_batched_mask_matches_reference_across_selectivities_and_budgets() {
    use arrow_array::{StringArray, StructArray};
    use arrow_buffer::{BooleanBuffer, NullBuffer};
    use arrow_schema::Fields;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::RowSelection as ArrowRowSelection;
    use parquet::file::properties::{WriterProperties, WriterVersion};

    use crate::selection::WindowSelection;

    let n = 400usize;
    let mut rng = StdRng::seed_from_u64(0xB47C_ED41);

    // Mixed flat+repeated Struct<primary: Utf8, items: List<Struct<k: i32, tags: List<Utf8>>>>
    // plus a struct-only column Struct<a: i32, b: Utf8>.
    let primary: ArrayRef =
        Arc::new(StringArray::from_iter((0..n).map(|i| {
            (i % 11 != 0).then(|| format!("primary-name-row-{i:04}-payload"))
        })));
    let inner_tag_field = Arc::new(Field::new("item", DataType::Utf8, true));
    let mut tag_vals: Vec<Option<String>> = Vec::new();
    let mut tag_offsets = vec![0i32];
    let mut k_vals: Vec<Option<i32>> = Vec::new();
    let mut outer_offsets = vec![0i32];
    let mut outer_valid = Vec::with_capacity(n);
    for row in 0..n {
        if row % 13 == 0 {
            outer_valid.push(false);
            outer_offsets.push(*outer_offsets.last().unwrap());
        } else {
            outer_valid.push(true);
            let outer_len = rng.random_range(0..=3usize);
            for j in 0..outer_len {
                k_vals.push((j % 2 == 0).then_some((row * 10 + j) as i32));
                let inner_len = rng.random_range(0..=2usize);
                for t in 0..inner_len {
                    tag_vals.push(Some(format!("tag-{row}-{j}-{t}-long-string-val")));
                }
                tag_offsets.push(tag_vals.len() as i32);
            }
            outer_offsets.push(k_vals.len() as i32);
        }
    }
    let tags_arr: ArrayRef = Arc::new(ListArray::new(
        inner_tag_field,
        OffsetBuffer::new(tag_offsets.into()),
        Arc::new(StringArray::from(tag_vals)),
        None,
    ));
    let elem_fields = Fields::from(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("tags", tags_arr.data_type().clone(), false),
    ]);
    let elem_struct: ArrayRef = Arc::new(StructArray::new(
        elem_fields,
        vec![Arc::new(Int32Array::from(k_vals)), tags_arr],
        None,
    ));
    let items_list: ArrayRef = Arc::new(ListArray::new(
        Arc::new(Field::new("item", elem_struct.data_type().clone(), false)),
        OffsetBuffer::new(outer_offsets.into()),
        elem_struct,
        Some(NullBuffer::from(outer_valid)),
    ));
    let mixed_struct: ArrayRef = Arc::new(StructArray::new(
        Fields::from(vec![
            Field::new("primary", DataType::Utf8, true),
            Field::new("items", items_list.data_type().clone(), true),
        ]),
        vec![primary, items_list],
        None,
    ));

    let flat_struct: ArrayRef = Arc::new(StructArray::new(
        Fields::from(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Utf8, true),
        ]),
        vec![
            Arc::new(Int32Array::from_iter(
                (0..n).map(|i| (i % 5 != 0).then_some(i as i32)),
            )),
            Arc::new(StringArray::from_iter((0..n).map(|i| {
                (i % 7 != 0).then(|| format!("flat-struct-string-{i:04}"))
            }))),
        ],
        Some(NullBuffer::from_iter((0..n).map(|i| i % 17 != 0))),
    ));

    let batch =
        RecordBatch::try_from_iter([("mixed", mixed_struct), ("flat_s", flat_struct)]).unwrap();

    // Test both Data Page V1 and V2 with small pages so spans cross pages.
    let masks: Vec<(&str, Vec<bool>)> = vec![
        (
            "sparse_0.5pct",
            (0..n).map(|i| i == 17 || i == 241).collect(),
        ),
        ("scattered_7pct", (0..n).map(|i| i % 14 == 3).collect()),
        (
            "medium_15pct",
            (0..n).map(|_| rng.random_bool(0.15)).collect(),
        ),
        (
            "clustered_20pct",
            (0..n).map(|i| (i / 16) % 5 == 1).collect(),
        ),
        (
            "medium_28pct",
            (0..n).map(|i| (i / 10) % 4 == 0 || i % 19 == 0).collect(),
        ),
        ("dense_75pct", (0..n).map(|i| i % 4 != 0).collect()),
        ("nearly_dense_95pct", (0..n).map(|i| i % 20 != 0).collect()),
    ];

    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
        let mut buf = Vec::new();
        let props = WriterProperties::builder()
            .set_writer_version(version)
            .set_data_page_size_limit(1024)
            .set_data_page_row_count_limit(48)
            .build();
        let mut writer = ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let file = Bytes::from(buf);
        let metadata = ParquetFile::open(&file, OpenOptions::default()).unwrap();

        for col_idx in 0..2 {
            for (name, bits) in &masks {
                let bool_arr = BooleanArray::from(bits.clone());
                let arrow_sel = ArrowRowSelection::from_filters(&[bool_arr]);
                let expected_batches: Vec<RecordBatch> =
                    ParquetRecordBatchReaderBuilder::try_new(file.clone())
                        .unwrap()
                        .with_batch_size(n)
                        .with_row_selection(arrow_sel)
                        .build()
                        .unwrap()
                        .collect::<std::result::Result<_, _>>()
                        .unwrap();
                let expected: Option<ArrayRef> =
                    expected_batches.first().map(|b| b.column(col_idx).clone());
                let full_sel =
                    WindowSelection::from_boolean_buffer(&BooleanBuffer::from(bits.clone()));

                for compact_views in [false, true] {
                    for target in [1200u64, 1 << 20] {
                        let budget = BatchBudget::new(1, usize::MAX).with_target(target);
                        let mut reader = nested_reader(&metadata, &file, col_idx, &budget);
                        let mut row = 0usize;
                        let mut out_offset = 0usize;
                        while row < n {
                            let sub = full_sel.slice(row, n - row);
                            let (part, consumed) =
                                reader.read_selected(&sub, compact_views).unwrap();
                            assert!(
                                consumed > 0,
                                "no progress for {version:?} col={col_idx} {name}"
                            );
                            let sub_consumed = sub.slice(0, consumed);
                            assert_eq!(part.len(), sub_consumed.selected_count());
                            if !part.is_empty() {
                                let exp_slice =
                                    expected.as_ref().unwrap().slice(out_offset, part.len());
                                assert_eq!(
                                    part.as_ref(),
                                    exp_slice.as_ref(),
                                    "mismatch {version:?} col={col_idx} {name} compact={compact_views} target={target}"
                                );
                                out_offset += part.len();
                            }
                            row += consumed;
                        }
                        assert_eq!(out_offset, full_sel.selected_count());
                    }
                }
            }
        }
    }
}

#[test]
fn choose_read_mode_and_pending_skip_cover_all_regimes() {
    use super::{PendingSkip, ReadMode, choose_read_mode};
    use crate::selection::WindowSelection;
    use arrow_buffer::BooleanBuffer;

    let mut pending = PendingSkip::default();
    assert!(pending.is_empty());
    pending.defer(12);
    pending.defer(30);
    assert!(!pending.is_empty());
    assert_eq!(pending.rows(), 42);
    assert_eq!(pending.take(), 42);
    assert!(pending.is_empty());

    assert_eq!(
        choose_read_mode(&WindowSelection::All(1024), 1024, true, false, false),
        ReadMode::Full
    );
    assert_eq!(
        choose_read_mode(&WindowSelection::None(1024), 1024, true, false, false),
        ReadMode::Empty
    );

    // 50% alternating scattered: FullCompact for both repeated and non-repeated
    // when not backed by sparse OffsetIndex pages or dictionary leaves;
    // WalkMasked when sparse or containing a dictionary leaf.
    let alt: Vec<bool> = (0..1024).map(|i| i % 2 == 0).collect();
    let alt_sel = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(alt));
    assert_eq!(
        choose_read_mode(&alt_sel, 1024, true, false, false),
        ReadMode::FullCompact
    );
    assert_eq!(
        choose_read_mode(&alt_sel, 1024, false, false, false),
        ReadMode::FullCompact
    );
    assert_eq!(
        choose_read_mode(&alt_sel, 1024, true, true, false),
        ReadMode::WalkMasked
    );
    assert_eq!(
        choose_read_mode(&alt_sel, 1024, false, false, true),
        ReadMode::WalkMasked
    );
    assert_eq!(
        choose_read_mode(&alt_sel, 1024, true, false, true),
        ReadMode::WalkMasked
    );

    // 25% short-run scattered (1 on, 3 off): FullCompact for non-repeated, WalkMasked for repeated.
    let qtr: Vec<bool> = (0..1024).map(|i| i % 4 == 0).collect();
    let qtr_sel = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(qtr));
    assert_eq!(
        choose_read_mode(&qtr_sel, 1024, false, false, false),
        ReadMode::FullCompact
    );
    assert_eq!(
        choose_read_mode(&qtr_sel, 1024, true, false, false),
        ReadMode::WalkMasked
    );

    // 10% scattered: WalkMasked for both repeated and non-repeated.
    let ten: Vec<bool> = (0..1024).map(|i| i % 10 == 0).collect();
    let ten_sel = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(ten));
    assert_eq!(
        choose_read_mode(&ten_sel, 1024, true, false, false),
        ReadMode::WalkMasked
    );
    assert_eq!(
        choose_read_mode(&ten_sel, 1024, false, false, false),
        ReadMode::WalkMasked
    );

    // 1% with large gaps (every 100 rows): SparseJump for repeated, WalkMasked for non-repeated.
    let ultra: Vec<bool> = (0..2000).map(|i| i % 100 == 0).collect();
    let ultra_sel = WindowSelection::from_boolean_buffer(&BooleanBuffer::from(ultra));
    assert_eq!(
        choose_read_mode(&ultra_sel, 2000, true, false, false),
        ReadMode::SparseJump
    );
    assert_eq!(
        choose_read_mode(&ultra_sel, 2000, false, false, false),
        ReadMode::WalkMasked
    );
}

/// Non-null empty lists fail as misaligned when read into `FixedSizeList(T, N)`
/// with `N > 0`, across top-level optional/required lists, nullable/required
/// elements, nested `List<FixedSizeList>`, nested `FixedSizeList<FixedSizeList>`,
/// and `Optional<Struct { f: FixedSizeList }>` (including required `f` under a
/// null struct), while null lists and `FixedSizeList(T, 0)` continue to succeed.
#[test]
fn fixed_size_list_rejects_non_null_empty_lists_and_pads_nulls() {
    use arrow_array::FixedSizeListArray;

    let open_as = |file: &Bytes, field: Field| {
        let schema = Arc::new(Schema::new(vec![field]));
        ParquetFile::open(file, OpenOptions::default())
            .unwrap()
            .with_requested_schema(&par1_arrow::schema_from_arrow(&schema).unwrap())
            .unwrap()
    };
    let make_int_list = |elem_nullable: bool, rows: &[Option<&[i32]>]| -> ListArray {
        let item = Arc::new(Field::new("item", DataType::Int32, elem_nullable));
        let mut offsets = vec![0i32];
        let mut vals = Vec::new();
        let mut valid = Vec::with_capacity(rows.len());
        for row in rows {
            match row {
                Some(elems) => {
                    vals.extend_from_slice(elems);
                    valid.push(true);
                }
                None => valid.push(false),
            }
            offsets.push(vals.len() as i32);
        }
        let nulls = valid.iter().any(|&v| !v).then(|| NullBuffer::from(valid));
        ListArray::new(
            item,
            OffsetBuffer::new(offsets.into()),
            Arc::new(Int32Array::from(vals)),
            nulls,
        )
    };

    // 1. Top-level OPTIONAL LIST `[[1, 2, 3], [], NULL]` and `[[1, 2, 3], []]`
    //    (nullable and non-nullable element) read as FixedSizeList(Int32, 3).
    for elem_nullable in [true, false] {
        let item = Arc::new(Field::new("item", DataType::Int32, elem_nullable));
        for (tag, rows) in [
            ("with_null", vec![Some(&[1, 2, 3][..]), Some(&[][..]), None]),
            ("no_nulls", vec![Some(&[1, 2, 3][..]), Some(&[][..])]),
        ] {
            let list = make_int_list(elem_nullable, &rows);
            let schema = Arc::new(Schema::new(vec![Field::new(
                "l",
                list.data_type().clone(),
                true,
            )]));
            let batch = RecordBatch::try_new(schema, vec![Arc::new(list) as ArrayRef]).unwrap();
            let file = arrow_rs_file(&batch);
            let target = Field::new("l", DataType::FixedSizeList(item.clone(), 3), true);
            let err = read_par1(open_as(&file, target), &file, 8192, 0, 1 << 20)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("has 0 elements, not 3"),
                "elem_nullable={elem_nullable} {tag}: {err}"
            );
        }

        // Control: OPTIONAL LIST `[[1, 2, 3], NULL]` succeeds with NULL padded.
        let ok_list = make_int_list(elem_nullable, &[Some(&[1, 2, 3][..]), None]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "l",
            ok_list.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ok_list) as ArrayRef]).unwrap();
        let file = arrow_rs_file(&batch);
        let target = Field::new("l", DataType::FixedSizeList(item.clone(), 3), true);
        let batches = read_par1(open_as(&file, target), &file, 8192, 0, 1 << 20).unwrap();
        assert_eq!(batches.len(), 1);
        let fsl = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert_eq!(fsl.len(), 2);
        assert!(fsl.is_valid(0));
        assert!(fsl.is_null(1));
        assert_eq!(
            fsl.value(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values(),
            &[1, 2, 3]
        );
    }

    // 2. Top-level REQUIRED LIST `[[1, 2, 3], []]` read as FixedSizeList(Int32, 3).
    {
        let req_list = make_int_list(true, &[Some(&[1, 2, 3][..]), Some(&[][..])]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "l",
            req_list.data_type().clone(),
            false,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(req_list) as ArrayRef]).unwrap();
        let file = arrow_rs_file(&batch);
        let item = Arc::new(Field::new("item", DataType::Int32, true));
        let target = Field::new("l", DataType::FixedSizeList(item, 3), false);
        let err = read_par1(open_as(&file, target), &file, 8192, 0, 1 << 20)
            .unwrap_err()
            .to_string();
        assert!(err.contains("has 0 elements, not 3"), "{err}");
    }

    // 3. FixedSizeList(Int32, 0): non-null empty lists match size 0 and succeed
    //    for both optional (`[[], NULL, []]`) and required (`[[], []]`).
    {
        let item = Arc::new(Field::new("item", DataType::Int32, true));
        let opt = make_int_list(true, &[Some(&[][..]), None, Some(&[][..])]);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "l",
            opt.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(opt) as ArrayRef]).unwrap();
        let file = arrow_rs_file(&batch);
        let target = Field::new("l", DataType::FixedSizeList(item.clone(), 0), true);
        let batches = read_par1(open_as(&file, target), &file, 8192, 0, 1 << 20).unwrap();
        let fsl = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert_eq!(fsl.len(), 3);
        assert!(fsl.is_valid(0) && fsl.is_null(1) && fsl.is_valid(2));

        let req = make_int_list(true, &[Some(&[][..]), Some(&[][..])]);
        let req_schema = Arc::new(Schema::new(vec![Field::new(
            "l",
            req.data_type().clone(),
            false,
        )]));
        let req_batch = RecordBatch::try_new(req_schema, vec![Arc::new(req) as ArrayRef]).unwrap();
        let req_file = arrow_rs_file(&req_batch);
        let req_target = Field::new("l", DataType::FixedSizeList(item, 0), false);
        let req_batches =
            read_par1(open_as(&req_file, req_target), &req_file, 8192, 0, 1 << 20).unwrap();
        assert_eq!(req_batches[0].num_rows(), 2);
    }

    // 4. Nested List<FixedSizeList(Int32, 3)>: variable outer empty list and
    //    null inner list succeed, while non-null empty inner list fails.
    {
        let item = Arc::new(Field::new("item", DataType::Int32, true));
        let inner_ok = make_int_list(true, &[Some(&[1, 2, 3][..]), None]);
        let outer_field = Arc::new(Field::new("item", inner_ok.data_type().clone(), true));
        let outer_ok = ListArray::new(
            outer_field.clone(),
            OffsetBuffer::new(vec![0i32, 2, 2, 2].into()),
            Arc::new(inner_ok),
            Some(NullBuffer::from(vec![true, false, true])),
        );
        let batch_ok = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "outer",
                outer_ok.data_type().clone(),
                true,
            )])),
            vec![Arc::new(outer_ok) as ArrayRef],
        )
        .unwrap();
        let file_ok = arrow_rs_file(&batch_ok);
        let target_outer = Field::new(
            "outer",
            DataType::List(Arc::new(Field::new(
                "item",
                DataType::FixedSizeList(item.clone(), 3),
                true,
            ))),
            true,
        );
        let batches = read_par1(
            open_as(&file_ok, target_outer.clone()),
            &file_ok,
            8192,
            0,
            1 << 20,
        )
        .unwrap();
        assert_eq!(batches[0].num_rows(), 3);

        let inner_bad = make_int_list(true, &[Some(&[1, 2, 3][..]), Some(&[][..])]);
        let outer_bad = ListArray::new(
            outer_field,
            OffsetBuffer::new(vec![0i32, 2].into()),
            Arc::new(inner_bad),
            None,
        );
        let batch_bad = RecordBatch::try_new(
            Arc::new(Schema::new(vec![Field::new(
                "outer",
                outer_bad.data_type().clone(),
                true,
            )])),
            vec![Arc::new(outer_bad) as ArrayRef],
        )
        .unwrap();
        let file_bad = arrow_rs_file(&batch_bad);
        let err = read_par1(
            open_as(&file_bad, target_outer),
            &file_bad,
            8192,
            0,
            1 << 20,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("has 0 elements, not 3"), "{err}");
    }

    // 5. Nested FixedSizeList(FixedSizeList(Int32, 2), 3): null outer and null
    //    inner pad cleanly, while empty outer or empty inner fail.
    {
        let item = Arc::new(Field::new("item", DataType::Int32, true));
        let inner_fsl_target = Field::new("item", DataType::FixedSizeList(item.clone(), 2), true);
        let outer_fsl_target = Field::new(
            "outer",
            DataType::FixedSizeList(Arc::new(inner_fsl_target), 3),
            true,
        );

        let inner_ok = make_int_list(true, &[None, Some(&[1, 2][..]), None]);
        let outer_ok = ListArray::new(
            Arc::new(Field::new("item", inner_ok.data_type().clone(), true)),
            OffsetBuffer::new(vec![0i32, 0, 3].into()),
            Arc::new(inner_ok),
            Some(NullBuffer::from(vec![false, true])),
        );
        let file_ok = arrow_rs_file(
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "outer",
                    outer_ok.data_type().clone(),
                    true,
                )])),
                vec![Arc::new(outer_ok) as ArrayRef],
            )
            .unwrap(),
        );
        let batches = read_par1(
            open_as(&file_ok, outer_fsl_target.clone()),
            &file_ok,
            8192,
            0,
            1 << 20,
        )
        .unwrap();
        assert_eq!(batches[0].num_rows(), 2);

        // Non-null empty outer list `[]` fails with `0 elements, not 3`.
        let inner_for_empty_outer = make_int_list(true, &[None, Some(&[1, 2][..]), None]);
        let outer_empty = ListArray::new(
            Arc::new(Field::new(
                "item",
                inner_for_empty_outer.data_type().clone(),
                true,
            )),
            OffsetBuffer::new(vec![0i32, 0, 3].into()),
            Arc::new(inner_for_empty_outer),
            Some(NullBuffer::from(vec![true, true])),
        );
        let file_empty_outer = arrow_rs_file(
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "outer",
                    outer_empty.data_type().clone(),
                    true,
                )])),
                vec![Arc::new(outer_empty) as ArrayRef],
            )
            .unwrap(),
        );
        let err = read_par1(
            open_as(&file_empty_outer, outer_fsl_target.clone()),
            &file_empty_outer,
            8192,
            0,
            1 << 20,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("has 0 elements, not 3"), "{err}");

        // Non-null empty inner list `[]` fails with `0 elements, not 2`.
        let inner_empty =
            make_int_list(true, &[Some(&[][..]), Some(&[1, 2][..]), Some(&[3, 4][..])]);
        let outer_with_empty_inner = ListArray::new(
            Arc::new(Field::new("item", inner_empty.data_type().clone(), true)),
            OffsetBuffer::new(vec![0i32, 3].into()),
            Arc::new(inner_empty),
            None,
        );
        let file_empty_inner = arrow_rs_file(
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "outer",
                    outer_with_empty_inner.data_type().clone(),
                    true,
                )])),
                vec![Arc::new(outer_with_empty_inner) as ArrayRef],
            )
            .unwrap(),
        );
        let err = read_par1(
            open_as(&file_empty_inner, outer_fsl_target),
            &file_empty_inner,
            8192,
            0,
            1 << 20,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("has 0 elements, not 2"), "{err}");
    }

    // 6. Optional<Struct { f: Required<FixedSizeList(Int32, 3)> }> and
    //    Optional<Struct { f: Optional<FixedSizeList(Int32, 3)> }>:
    //    a null enclosing struct still pads required `f` without error, while
    //    a present struct with empty `f = []` fails with `0 elements, not 3`.
    {
        let item = Arc::new(Field::new("item", DataType::Int32, true));
        for f_nullable in [false, true] {
            let make_struct_file = |rows: &[Option<&[i32]>], struct_valid: &[bool]| -> Bytes {
                let list = make_int_list(true, rows);
                let fields =
                    Fields::from(vec![Field::new("f", list.data_type().clone(), f_nullable)]);
                let s = StructArray::new(
                    fields,
                    vec![Arc::new(list) as ArrayRef],
                    Some(NullBuffer::from(struct_valid.to_vec())),
                );
                let batch = RecordBatch::try_new(
                    Arc::new(Schema::new(vec![Field::new(
                        "s",
                        s.data_type().clone(),
                        true,
                    )])),
                    vec![Arc::new(s) as ArrayRef],
                )
                .unwrap();
                arrow_rs_file(&batch)
            };

            let target_s = |size: i32| {
                Field::new(
                    "s",
                    DataType::Struct(Fields::from(vec![Field::new(
                        "f",
                        DataType::FixedSizeList(item.clone(), size),
                        f_nullable,
                    )])),
                    true,
                )
            };

            // Row 0 present `[1, 2, 3]`, Row 1 NULL struct -> succeeds!
            let file_null_struct =
                make_struct_file(&[Some(&[1, 2, 3][..]), Some(&[][..])], &[true, false]);
            let batches = read_par1(
                open_as(&file_null_struct, target_s(3)),
                &file_null_struct,
                8192,
                0,
                1 << 20,
            )
            .unwrap();
            let s = batches[0]
                .column(0)
                .as_any()
                .downcast_ref::<StructArray>()
                .unwrap();
            assert_eq!(s.len(), 2);
            assert!(s.is_valid(0) && s.is_null(1));

            // Row 0 NULL struct, Row 1 present struct with empty `f = []`,
            // Row 2 present `[1, 2, 3]` -> fails!
            let file_empty_in_struct = make_struct_file(
                &[Some(&[][..]), Some(&[][..]), Some(&[1, 2, 3][..])],
                &[false, true, true],
            );
            let err = read_par1(
                open_as(&file_empty_in_struct, target_s(3)),
                &file_empty_in_struct,
                8192,
                0,
                1 << 20,
            )
            .unwrap_err()
            .to_string();
            assert!(
                err.contains("has 0 elements, not 3"),
                "f_nullable={f_nullable}: {err}"
            );

            // Control: `size == 0` with both NULL struct and present `f = []` succeeds.
            let file_zero = make_struct_file(&[Some(&[][..]), Some(&[][..])], &[true, false]);
            let batches = read_par1(
                open_as(&file_zero, target_s(0)),
                &file_zero,
                8192,
                0,
                1 << 20,
            )
            .unwrap();
            assert_eq!(batches[0].num_rows(), 2);
        }

        // Optional `f` inside Optional struct: NULL struct + NULL `f` succeeds.
        let list = make_int_list(true, &[Some(&[][..]), None, Some(&[1, 2, 3][..])]);
        let fields = Fields::from(vec![Field::new("f", list.data_type().clone(), true)]);
        let s = StructArray::new(
            fields,
            vec![Arc::new(list) as ArrayRef],
            Some(NullBuffer::from(vec![false, true, true])),
        );
        let file = arrow_rs_file(
            &RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "s",
                    s.data_type().clone(),
                    true,
                )])),
                vec![Arc::new(s) as ArrayRef],
            )
            .unwrap(),
        );
        let target = Field::new(
            "s",
            DataType::Struct(Fields::from(vec![Field::new(
                "f",
                DataType::FixedSizeList(item, 3),
                true,
            )])),
            true,
        );
        let batches = read_par1(open_as(&file, target), &file, 8192, 0, 1 << 20).unwrap();
        let s = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert!(s.is_null(0) && s.is_valid(1) && s.is_valid(2));
        let f = s
            .column(0)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        assert!(f.is_null(1) && f.is_valid(2));
    }
}
