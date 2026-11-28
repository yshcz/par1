//! Tests of the leaf reader and of the assembly: hand-made chunks whose rows
//! span pages, planned and read in pieces at small budgets and skipped in
//! pieces; hostile levels and claims; a field read at small budgets against
//! the arrow-rs reader; and the limits of the batch budget on files whose
//! rows are large, or whose fixed-size lists pad much.

use std::sync::Arc;

use arrow_array::{Array, ArrayRef, Int32Array, ListArray, RecordBatch, StructArray};
use arrow_buffer::{NullBuffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Fields};
use bytes::Bytes;
use par1_format::errors::Result;
use par1_format::metadata::{MetadataOptions, read_footer};
use par1_format::page_header::{
    DataPageV1Header, DataPageV2Header, write_data_page_v1_header, write_data_page_v2_header,
};
use par1_format::schema::{ColumnDescriptor, ColumnPath, PrimitiveType};
use par1_format::types::{CompressionCodec, Encoding, Repetition, Type as PhysicalType};
use par1_kernel::levels::count_eq;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rand::prelude::*;

use super::{BatchBudget, NestedField, NestedReader};
use crate::column::{ChunkMeta, ChunkOptions, LeafBatch, LeafReader, LeafShape, RowPlan};
use crate::metadata::{OpenConfig, ReaderMetadata};
use crate::{Projection, ReadBuilder};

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

/// The estimated bytes of a level of [`column`] by definition level: a
/// null or empty list, or a slot of 4 bytes.
const LEVEL_BYTES: [u64; 4] = [2, 2, 6, 6];

fn shape() -> LeafShape {
    LeafShape {
        max_def: 3,
        list_defs: vec![2],
        nullable: true,
        level_bytes: LEVEL_BYTES.to_vec(),
    }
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
        write_data_page_v1_header(out, &header).unwrap();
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
    write_data_page_v2_header(out, &header).unwrap();
    out.extend(body);
}

/// The chunk of `r` in pages that end at random levels (v1), or at row
/// boundaries for v2 pages, with `v2` the chance of a page being v2.
fn chunk(rng: &mut StdRng, r: &Rows, v2: f64) -> Vec<u8> {
    let mut out = Vec::new();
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
        page(r, at..end, is_v2, &mut out);
        at = end;
    }
    out
}

fn reader(data: Vec<u8>, num_values: u64, num_rows: u64, target: &DataType) -> Result<LeafReader> {
    let meta = ChunkMeta {
        codec: CompressionCodec::UNCOMPRESSED,
        num_values,
        num_rows,
        file_offset: 0,
    };
    LeafReader::try_new(
        Bytes::from(data),
        &column(),
        &meta,
        target,
        &ChunkOptions::default(),
        shape(),
    )
}

/// Checks a read of the rows `row..row + batch.rows` of `r`.
fn check_read(r: &Rows, row: usize, batch: &LeafBatch) {
    let (s, e) = (r.starts[row], r.starts[row + batch.rows]);
    assert_eq!(batch.rep, r.rep[s..e]);
    assert_eq!(batch.def, r.def[s..e]);
    assert_eq!(batch.levels, e - s);
    let mut value = count_eq(&r.def[..s], 3);
    let mut want = Vec::new();
    for &d in &r.def[s..e] {
        if d >= 2 {
            want.push((d == 3).then(|| r.values[value]));
        }
        value += usize::from(d == 3);
    }
    let got = batch.values.as_ref().unwrap();
    let want: ArrayRef = Arc::new(Int32Array::from(want));
    assert_eq!(got.as_ref(), want.as_ref());
}

/// The estimated bytes of the rows `rows` of `r`.
fn row_bytes(r: &Rows, rows: std::ops::Range<usize>) -> u64 {
    let levels = r.starts[rows.start]..r.starts[rows.end];
    r.def[levels].iter().map(|&d| LEVEL_BYTES[d as usize]).sum()
}

#[test]
fn plans_and_reads_end_at_row_starts_across_pages() {
    let mut rng = StdRng::seed_from_u64(21);
    for case in 0..300 {
        let n = rng.random_range(0..60);
        let long = *[1, 3, 30].choose(&mut rng).unwrap();
        let r = rows(&mut rng, n, long);
        let v2 = *[0.0, 0.5].choose(&mut rng).unwrap();
        let one_page = rng.random_bool(0.3);
        let data = match one_page {
            true => {
                let mut out = Vec::new();
                page(&r, 0..r.rep.len(), false, &mut out);
                out
            }
            false => chunk(&mut rng, &r, v2),
        };
        let mut leaf = reader(data, r.rep.len() as u64, n as u64, &DataType::Int32).unwrap();
        let mut batch = LeafBatch::default();
        let mut row = 0;
        while row < n {
            let want = rng.random_range(1..8);
            if rng.random_bool(0.3) {
                let skipped = leaf.skip(want).unwrap();
                assert_eq!(skipped, want.min(n - row), "{case}");
                row += skipped;
                continue;
            }
            let share = *[1, 7, 30, 200, u64::MAX].choose(&mut rng).unwrap();
            let plan = leaf.plan(want, share, u64::MAX).unwrap();
            let k = plan.rows;
            assert!(k >= 1 && k <= want.min(n - row), "{case}: {k} of {want}");
            // The pages a plan loads count too: the estimates are at least
            // those of the levels, exact in a chunk of one page
            assert!(
                plan.first_row_bytes >= row_bytes(&r, row..row + 1),
                "{case}"
            );
            if k > 1 {
                assert!(row_bytes(&r, row..row + k) <= share, "{case}");
            }
            if k < want.min(n - row) && one_page {
                assert!(row_bytes(&r, row..row + k + 1) > share, "{case}");
            }
            if one_page {
                assert_eq!(plan.first_row_bytes, row_bytes(&r, row..row + 1), "{case}");
            }
            // A plan does not move the reader: reading fewer rows than it
            // planned, or planning again, is the same
            if rng.random_bool(0.3) {
                assert_eq!(leaf.plan(want, share, u64::MAX).unwrap(), plan, "{case}");
            }
            let k = rng.random_range(1..=k);
            leaf.read(k, &mut batch).unwrap();
            assert_eq!(batch.rows, k, "{case}");
            check_read(&r, row, &batch);
            row += k;
        }
        assert_eq!(leaf.rows_left(), 0);
        assert_eq!(leaf.plan(5, 10, 10).unwrap(), RowPlan::default());
        leaf.read(5, &mut batch).unwrap();
        assert_eq!(batch.rows, 0);
    }
}

/// A plan stops scanning the first row once it is past the limit on one
/// row; the read that follows the plan of a row within it reads that row.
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
    let first = row_bytes(&r, 0..1);
    let plan = leaf.plan(10, 0, first - 1).unwrap();
    assert_eq!(plan.rows, 1);
    assert!(plan.first_row_bytes > first - 1 && plan.first_row_bytes <= first);
    let plan = leaf.plan(10, 0, first).unwrap();
    assert_eq!(
        plan,
        RowPlan {
            rows: 1,
            first_row_bytes: first
        }
    );
    let mut batch = LeafBatch::default();
    leaf.read(1, &mut batch).unwrap();
    check_read(&r, 0, &batch);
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
        assert!(leaf.plan(10, 100, 100).is_err(), "spent");
        // Skips do not check the nesting, but the first level
        let mut leaf = reader(data, rep.len() as u64, rows, &DataType::Int32).unwrap();
        let _ = leaf.skip(10);
    }

    // Levels above the maximum (2 bits for repetition levels of at most 1)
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
    write_data_page_v1_header(&mut data, &header).unwrap();
    data.extend(body);
    let mut leaf = reader(data.clone(), 2, 1, &DataType::Int32).unwrap();
    assert!(leaf.read(10, &mut LeafBatch::default()).is_err());
    // A plan finds the start of the second row, and stops there
    let mut leaf = reader(data, 2, 1, &DataType::Int32).unwrap();
    assert_eq!(leaf.plan(10, 100, 100).unwrap().rows, 1);
    assert!(leaf.read(10, &mut LeafBatch::default()).is_err());
}

#[test]
fn row_counts_must_match_the_row_group() {
    let mut rng = StdRng::seed_from_u64(22);
    let r = rows(&mut rng, 30, 4);
    let data = chunk(&mut rng, &r, 0.0);
    let levels = r.rep.len() as u64;
    let mut batch = LeafBatch::default();
    // More rows than the row group: found at the start of row 29
    let mut leaf = reader(data.clone(), levels, 29, &DataType::Int32).unwrap();
    assert!(leaf.read(100, &mut batch).is_err());
    let mut leaf = reader(data.clone(), levels, 29, &DataType::Int32).unwrap();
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
        let data = chunk(&mut rng, &r, 0.5);
        let read_all = |data: Vec<u8>, rng: &mut StdRng| {
            let Ok(mut leaf) = reader(data, r.rep.len() as u64, n as u64, &DataType::Int32) else {
                return;
            };
            let mut batch = LeafBatch::default();
            for _ in 0..100 {
                let step = rng.random_range(1..6);
                let done = match rng.random_range(0..3) {
                    0 => leaf.skip(step),
                    1 => leaf.plan(step, 9, 40).map(|p| p.rows),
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

/// A page that claims a row of `2^30` null elements in a few bytes: a plan
/// stops once the row is past the limit on one row, and a skip passes it
/// without allocating for it, in a few operations.
#[test]
fn giant_rows_are_bounded() {
    let n = 1u32 << 30;
    let mut rep = vec![0b10, 0]; // RLE run of one 0
    let mut run = Vec::new();
    let mut v = u64::from(n - 1) << 1;
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            run.push(byte);
            break;
        }
        run.push(byte | 0x80);
    }
    rep.extend(&run);
    rep.push(1);
    let mut def = Vec::new();
    let mut v = u64::from(n) << 1;
    loop {
        let byte = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            def.push(byte);
            break;
        }
        def.push(byte | 0x80);
    }
    def.push(2);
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
    write_data_page_v1_header(&mut data, &header).unwrap();
    data.extend(body);

    let start = std::time::Instant::now();
    let mut leaf = reader(data.clone(), u64::from(n), 1, &DataType::Null).unwrap();
    let plan = leaf.plan(1, 1 << 20, 1 << 20).unwrap();
    assert!(plan.first_row_bytes > 1 << 20, "{plan:?}");
    let mut leaf = reader(data, u64::from(n), 1, &DataType::Null).unwrap();
    assert_eq!(leaf.skip(1).unwrap(), 1);
    assert_eq!(leaf.rows_left(), 0);
    assert!(start.elapsed().as_secs() < 2, "{:?}", start.elapsed());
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

    let metadata = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
    let field = NestedField::new(&metadata.leaf_mapping().arrow_mapping().fields()[0]).unwrap();
    let footer = read_footer(&file, &MetadataOptions::new()).unwrap();
    let schema = footer.file_metadata.schema_descr.clone();
    let rg = &footer.row_groups[0];
    for target in [1, 20, 90, 1000] {
        let leaves = field
            .leaves
            .iter()
            .map(|leaf| {
                let c = rg.column(leaf.column);
                let start = c.dictionary_page_offset.unwrap_or(c.data_page_offset) as usize;
                let data = file.slice(start..start + c.total_compressed_size as usize);
                let meta = ChunkMeta::from_metadata(c, start as u64)
                    .unwrap()
                    .with_rows(rg.num_rows)
                    .unwrap();
                LeafReader::try_new(
                    data,
                    schema.column(leaf.column),
                    &meta,
                    &leaf.data_type,
                    &ChunkOptions::default(),
                    leaf.shape.clone(),
                )
                .unwrap()
            })
            .collect();
        let budget = BatchBudget::new(field.weight(), usize::MAX).with_target(target);
        let mut reader = NestedReader::new(Arc::new(field.clone()), leaves, &budget);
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

// ---------------------------------------------------------------------------
// The budget on whole files

/// `batch` written by the arrow-rs writer with its defaults.
fn arrow_rs_file(batch: &RecordBatch) -> Bytes {
    let mut out = Vec::new();
    let mut writer = parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), None).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

/// The batches of a read of `file` by par1, as `metadata` reads it.
fn read_par1(
    metadata: ReaderMetadata,
    file: &Bytes,
    batch_size: usize,
    offset: usize,
    max_row_bytes: usize,
) -> Result<Vec<RecordBatch>> {
    ReadBuilder::new(metadata)
        .with_batch_size(batch_size)
        .with_offset(offset)
        .with_max_row_bytes(max_row_bytes)
        .build_reader(file.clone())?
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
    let metadata = || ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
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
    // Skipped: the limit does not apply
    let ours = read_par1(metadata(), &file, 2, 1, 1 << 10).unwrap();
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
        ReaderMetadata::open(&file, OpenConfig::default())
            .unwrap()
            .with_requested_schema(schema)
            .unwrap()
    };

    // As arrow-rs pads them
    let theirs = ParquetRecordBatchReaderBuilder::try_new_with_options(
        file.clone(),
        parquet::arrow::arrow_reader::ArrowReaderOptions::new()
            .with_schema(as_fixed(1 << 10).arrow_schema().clone()),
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

/// `struct { a: list<bool>, b: list<bool> }` with `a` empty and `b` of
/// 1000 elements a row: every leaf plans, not the first with the most
/// repetition, and the batches of a 64 KiB target hold about 21 rows.
#[test]
fn every_leaf_plans_its_share() {
    let rows = 200;
    let item = Arc::new(Field::new("item", DataType::Boolean, true));
    let empty = ListArray::new(
        item.clone(),
        OffsetBuffer::new(vec![0i32; rows + 1].into()),
        Arc::new(arrow_array::BooleanArray::from(Vec::<bool>::new())),
        None,
    );
    let offsets: Vec<i32> = (0..=rows).map(|r| (r * 1000) as i32).collect();
    let full = ListArray::new(
        item.clone(),
        OffsetBuffer::new(offsets.into()),
        Arc::new(arrow_array::BooleanArray::from(vec![true; rows * 1000])),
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
    let metadata = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
    let projected = crate::settings::resolve_projection(
        metadata.leaf_mapping().arrow_mapping(),
        &Projection::All,
    )
    .unwrap();
    let field = NestedField::new(&projected.fields()[0]).unwrap();
    let footer = read_footer(&file, &MetadataOptions::new()).unwrap();
    let schema = footer.file_metadata.schema_descr.clone();
    let rg = &footer.row_groups[0];
    let leaves = field
        .leaves
        .iter()
        .map(|leaf| {
            let c = rg.column(leaf.column);
            let start = c.dictionary_page_offset.unwrap_or(c.data_page_offset) as usize;
            let data = file.slice(start..start + c.total_compressed_size as usize);
            let meta = ChunkMeta::from_metadata(c, start as u64)
                .unwrap()
                .with_rows(rg.num_rows)
                .unwrap();
            let options = ChunkOptions::default();
            let column = schema.column(leaf.column);
            LeafReader::try_new(
                data,
                column,
                &meta,
                &leaf.data_type,
                &options,
                leaf.shape.clone(),
            )
            .unwrap()
        })
        .collect();
    // Shares of 32 KiB each; a row of `b` is estimated at 3000 bytes
    let budget = BatchBudget::new(field.weight(), 1 << 30).with_target(64 << 10);
    let mut reader = NestedReader::new(Arc::new(field), leaves, &budget);
    let mut at = 0;
    loop {
        let plan = reader.plan(8192).unwrap();
        if plan.rows == 0 {
            break;
        }
        let left = rows - at;
        assert_eq!(plan.rows, ((32 << 10) / 3002).min(left));
        let got = reader.read(plan.rows).unwrap();
        assert_eq!(got.as_ref(), batch.column(0).slice(at, got.len()).as_ref());
        at += got.len();
    }
    assert_eq!(at, rows);
}
