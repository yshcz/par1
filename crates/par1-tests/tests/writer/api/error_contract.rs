//! The error contract of `ParquetWriter`, `ColumnEncoder` and `RowGroupWriter`,
//! with nested columns:
//!  - a sink failing at byte N, for every N of a small nested file (with and
//!    without a partial write), the writer used on after the error;
//!  - rejected batches (validation errors) leave the writer usable, and the
//!    file equals one written without the rejected call;
//!  - chunk assembly misuse: chunks appended twice / from another schema /
//!    with other row counts / foreign recycling.

use crate::helpers;

use std::io::Write;
use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::*;
use bytes::Bytes;
use par1_arrow::writer::{Compression, DataPageVersion, LeafColumn, ParquetWriter, WriteOptions};
use par1_tests::reference::write_options_to_parquet;

/// Accepts `limit` bytes in total, then fails. With `partial`, the write
/// that crosses the limit takes the bytes up to it first.
struct FailAt {
    out: Vec<u8>,
    limit: usize,
    partial: bool,
    fail_flush: bool,
}

impl Write for FailAt {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let room = self.limit.saturating_sub(self.out.len());

        if room == 0 {
            return Err(std::io::Error::other("injected"));
        }

        if buf.len() > room {
            if !self.partial {
                return Err(std::io::Error::other("injected"));
            }
            self.out.extend_from_slice(&buf[..room]);
            return Ok(room);
        }

        self.out.extend_from_slice(buf);

        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if self.fail_flush {
            return Err(std::io::Error::other("injected flush"));
        }
        Ok(())
    }
}

pub fn nested_batches(rows: usize, nbatches: usize) -> (SchemaRef, Vec<RecordBatch>) {
    let item = Arc::new(Field::new_list_field(DataType::Utf8, true));
    let sfields = Fields::from(vec![
        Field::new("l", DataType::List(Arc::clone(&item)), true),
        Field::new("x", DataType::Int64, false),
    ]);

    let schema = Arc::new(Schema::new(vec![
        Field::new("s", DataType::Struct(sfields.clone()), true),
        Field::new("i", DataType::Int32, true),
    ]));

    let batches = (0..nbatches)
        .map(|b| {
            let lens: Vec<i32> = (0..rows).map(|k| ((k + b) % 4) as i32).collect();
            let mut o = vec![0i32];
            for l in &lens {
                o.push(o.last().unwrap() + l);
            }

            let total = *o.last().unwrap() as usize;
            let values: StringArray = (0..total)
                .map(|k| (k % 5 != 0).then(|| format!("v{}", (k * 7 + b) % 97)))
                .collect();

            let l = ListArray::new(
                Arc::clone(&item),
                OffsetBuffer::new(ScalarBuffer::from(o)),
                Arc::new(values),
                Some(NullBuffer::from(
                    (0..rows).map(|k| k % 7 != 3).collect::<Vec<_>>(),
                )),
            );

            let x = Int64Array::from_iter_values((0..rows).map(|k| (k * 31 + b) as i64));
            let s = StructArray::new(
                sfields.clone(),
                vec![Arc::new(l), Arc::new(x)],
                Some(NullBuffer::from(
                    (0..rows).map(|k| k % 11 != 5).collect::<Vec<_>>(),
                )),
            );

            let i = Int32Array::from_iter((0..rows).map(|k| (k % 3 != 0).then_some(k as i32)));
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(s), Arc::new(i)]).unwrap()
        })
        .collect();

    (schema, batches)
}

fn options() -> WriteOptions {
    WriteOptions::new()
        .with_max_row_group_rows(Some(150))
        .with_data_page_bytes(300)
        .with_data_page_version(DataPageVersion::V2)
}

fn clean(schema: &SchemaRef, batches: &[RecordBatch], opts: &WriteOptions) -> Vec<u8> {
    let mut out = vec![];
    let mut w = ParquetWriter::try_new_with(&mut out, Arc::clone(schema), opts.clone()).unwrap();
    for b in batches {
        w.write(b).unwrap();
    }

    w.finish().unwrap();
    out
}

/// Every byte N: `finish` reports success only for the complete file.
#[test]
fn sink_failing_at_every_byte() {
    let (schema, batches) = nested_batches(100, 5);
    let opts = options();
    let full = {
        let mut out = vec![];
        let mut w =
            ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), opts.clone()).unwrap();
        for b in &batches {
            w.write(b).unwrap();
            w.flush_row_group().unwrap();
        }

        w.finish().unwrap();
        out
    };

    eprintln!("file is {} bytes", full.len());
    let mut bad = vec![];
    for partial in [false, true] {
        for fail_flush in [false, true] {
            for limit in 0..=full.len() + 1 {
                let mut sink = FailAt {
                    out: vec![],
                    limit,
                    partial,
                    fail_flush,
                };

                let ok = (|| {
                    let mut w =
                        ParquetWriter::try_new_with(&mut sink, Arc::clone(&schema), opts.clone())
                            .ok()?;

                    for b in &batches {
                        let _ = w.write(b);
                        let _ = w.flush_row_group();
                    }

                    let _ = w.flush_row_group();
                    w.finish().ok()
                })()
                .is_some();

                let complete = limit >= full.len() && !fail_flush;

                if ok && (!complete || sink.out != full) {
                    bad.push(format!(
                        "limit {limit} partial {partial} fail_flush {fail_flush}: Ok with {} bytes (full {})",
                        sink.out.len(),
                        full.len()
                    ));
                }

                if !ok && complete {
                    bad.push(format!(
                        "limit {limit}: error although the sink took everything"
                    ));
                }
            }
        }
    }

    assert!(bad.is_empty(), "{:#?}", &bad[..bad.len().min(20)]);
}

/// Batches that fail validation for each reason, between good batches: each
/// is rejected, and the file equals the one without it.
#[test]
fn rejected_batches_leave_the_writer_unchanged() {
    let (schema, good) = nested_batches(60, 3);
    let opts = options();
    let expected = clean(&schema, &good, &opts);

    let mut bad_batches: Vec<(&str, RecordBatch)> = vec![];

    // 1. a required struct child with a null where the struct is valid,
    // under a batch schema that declares it nullable (a lying schema)
    {
        let b = &good[0];
        let s = b.column(0).as_struct();
        let x = Int64Array::from_iter((0..b.num_rows()).map(|k| (k != 0).then_some(k as i64)));
        let mut fields: Vec<Field> = s.fields().iter().map(|f| f.as_ref().clone()).collect();
        fields[1] = fields[1].clone().with_nullable(true);
        let fields = Fields::from(fields);
        let s2 = StructArray::try_new(
            fields.clone(),
            vec![Arc::clone(s.column(0)), Arc::new(x)],
            None,
        )
        .unwrap();

        let sch = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Struct(fields), true),
            schema.field(1).clone(),
        ]));

        bad_batches.push((
            "null in required nested field",
            RecordBatch::try_new(sch, vec![Arc::new(s2), Arc::clone(b.column(1))]).unwrap(),
        ));
    }

    // 2. second column of the wrong type (first column's leaves are fine)
    {
        let b = &good[1];
        let i = Int64Array::from_iter_values(0..b.num_rows() as i64);
        let sch = Arc::new(Schema::new(vec![
            schema.field(0).clone(),
            Field::new("i", DataType::Int64, true),
        ]));

        bad_batches.push((
            "wrong leaf type in second column",
            RecordBatch::try_new(sch, vec![Arc::clone(b.column(0)), Arc::new(i)]).unwrap(),
        ));
    }

    // 3. list item type differs (strings of other offset widths would be
    // accepted, as by the reference)
    {
        let b = &good[1];
        let item = Arc::new(Field::new_list_field(DataType::Binary, true));
        let l = ListArray::new(
            Arc::clone(&item),
            OffsetBuffer::new(ScalarBuffer::from(vec![0i32; b.num_rows() + 1])),
            Arc::new(BinaryArray::from(Vec::<&[u8]>::new())),
            None,
        );

        let fields = Fields::from(vec![
            Field::new("l", DataType::List(item), true),
            Field::new("x", DataType::Int64, false),
        ]);

        let x = Int64Array::from_iter_values(0..b.num_rows() as i64);
        let s = StructArray::new(fields.clone(), vec![Arc::new(l), Arc::new(x)], None);
        let sch = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Struct(fields), true),
            schema.field(1).clone(),
        ]));

        bad_batches.push((
            "wrong list item type",
            RecordBatch::try_new(sch, vec![Arc::new(s), Arc::clone(b.column(1))]).unwrap(),
        ));
    }

    // 4. struct with a missing child
    {
        let b = &good[1];
        let fields = Fields::from(vec![Field::new("x", DataType::Int64, false)]);
        let x = Int64Array::from_iter_values(0..b.num_rows() as i64);
        let s = StructArray::new(fields.clone(), vec![Arc::new(x)], None);
        let sch = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Struct(fields), true),
            schema.field(1).clone(),
        ]));

        bad_batches.push((
            "struct child missing",
            RecordBatch::try_new(sch, vec![Arc::new(s), Arc::clone(b.column(1))]).unwrap(),
        ));
    }

    // 5. one column only
    {
        let b = &good[1];
        let sch = Arc::new(Schema::new(vec![schema.field(0).clone()]));
        bad_batches.push((
            "too few columns",
            RecordBatch::try_new(sch, vec![Arc::clone(b.column(0))]).unwrap(),
        ));
    }

    let mut failures = vec![];
    for (name, bad) in &bad_batches {
        for at in 0..=good.len() {
            let mut out = vec![];
            let mut w =
                ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), opts.clone()).unwrap();
            let mut rejected = false;
            for (k, b) in good.iter().enumerate() {
                if k == at {
                    rejected = w.write(bad).is_err();
                }
                w.write(b).unwrap();
            }

            if at == good.len() {
                rejected = w.write(bad).is_err();
            }

            // and the same through flush_row_group
            w.flush_row_group().unwrap();
            let r = w.finish();

            if !rejected {
                failures.push(format!("{name} at {at}: accepted"));
                continue;
            }

            if r.is_err() || out != expected {
                failures.push(format!(
                    "{name} at {at}: finish {:?}, same file {}",
                    r.err(),
                    out == expected
                ));
            }
        }

        // The reference rejects it too
        let mut out = vec![];
        let ref_props = write_options_to_parquet(&opts, &schema).unwrap();
        let mut w =
            parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(&schema), Some(ref_props))
                .unwrap();

        if w.write(bad).is_ok() && w.flush().is_ok() {
            eprintln!("reference accepts '{name}'");
        }
    }

    assert!(failures.is_empty(), "{failures:#?}");
}

/// ColumnEncoder / RowGroupWriter misuse.
#[test]
fn file_writer_misuse() {
    let (schema, batches) = nested_batches(40, 2);
    let opts = options();
    let mut out = vec![];
    let mut fw = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), opts.clone()).unwrap();
    let mut enc = fw.column_encoders().unwrap();
    let mut enc2 = fw.column_encoders().unwrap();
    assert_eq!(enc.len(), 3);
    let leaves = |b: &RecordBatch| -> Vec<LeafColumn> {
        schema
            .fields()
            .iter()
            .zip(b.columns())
            .flat_map(|(f, c)| LeafColumn::compute(f, c).unwrap())
            .collect()
    };

    let l0 = leaves(&batches[0]);
    let l1 = leaves(&batches[1]);

    // leaf of another column
    assert!(
        enc[0].write(&l0[1]).is_err(),
        "leaf of another column accepted"
    );
    assert!(
        enc[2].write(&l0[0]).is_err(),
        "nested leaf on a flat column accepted"
    );

    for (e, l) in enc.iter_mut().zip(&l0) {
        e.write(l).unwrap();
    }

    for (e, l) in enc2.iter_mut().zip(&l0) {
        e.write(l).unwrap();
    }

    enc2[1].write(&l1[1]).unwrap();
    let mut c0 = enc[0].finish_chunk().unwrap();
    let mut c1 = enc[1].finish_chunk().unwrap();
    let mut c1b = enc2[1].finish_chunk().unwrap();
    let mut c2 = enc[2].finish_chunk().unwrap();

    let mut rg = fw.begin_row_group().unwrap();

    // appended to wrong position
    assert!(rg.append(&mut c1).is_err(), "out of order chunk accepted");
    rg.append(&mut c0).unwrap();
    assert!(rg.append(&mut c0).is_err(), "chunk appended twice");

    // a chunk with more rows
    assert!(
        rg.append(&mut c1b).is_err(),
        "chunk with other row count accepted"
    );
    rg.append(&mut c1).unwrap();
    rg.append(&mut c2).unwrap();

    // recycle chunks into encoders they do not belong to
    enc[0].recycle(c1b);
    enc[2].recycle(c0);
    enc[1].recycle(c2);
    enc[0].recycle(c1);
    rg.finish().unwrap();

    // second row group after foreign recycling
    let mut rg = fw.begin_row_group().unwrap();

    for (e, l) in enc.iter_mut().zip(&l1) {
        e.write(l).unwrap();
        let mut c = e.finish_chunk().unwrap();
        rg.append(&mut c).unwrap();
    }

    rg.finish().unwrap();
    fw.finish().unwrap();

    // equals the reference's rows
    let file = Bytes::from(out);
    let (data, _) = helpers::read(&file);
    let want = helpers::concat(&schema, &batches);
    assert_eq!(data.columns(), want.columns());

    // and the bytes sequential ParquetWriter::write writes for the two batches as row groups
    let opts1 = opts.with_max_row_group_rows(None);

    let mut out2 = vec![];
    let mut w = ParquetWriter::try_new_with(&mut out2, Arc::clone(&schema), opts1).unwrap();
    for b in &batches {
        w.write(b).unwrap();
        w.flush_row_group().unwrap();
    }

    w.finish().unwrap();

    assert!(
        out2 == file.as_ref(),
        "chunk-assembled file differs from sequential ParquetWriter's"
    );
}

/// `flush_row_group` on an empty writer and twice in a row adds no row groups.
#[test]
fn empty_flushes() {
    let (schema, batches) = nested_batches(10, 1);
    let opts = options();
    let mut out = vec![];
    let mut w = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), opts).unwrap();
    w.flush_row_group().unwrap();
    w.write(&batches[0].slice(0, 0)).unwrap();
    w.flush_row_group().unwrap();
    w.write(&batches[0]).unwrap();
    w.flush_row_group().unwrap();
    w.flush_row_group().unwrap();
    let m = w.finish().unwrap();
    assert_eq!(m.num_row_groups(), 1);
}

/// A larger file (compressed, several row groups, dictionary and page
/// index), with the sink failing at sampled byte offsets.
#[test]
fn sink_failing_at_sampled_bytes_of_a_large_file() {
    let (schema, batches) = nested_batches(20_000, 6);
    let opts = WriteOptions::new()
        .with_max_row_group_rows(Some(30_000))
        .with_compression(Compression::SNAPPY);

    let full = clean(&schema, &batches, &opts);
    eprintln!("large file is {} bytes", full.len());
    let mut limits: Vec<usize> = (0..400).map(|k| k * full.len() / 400).collect();
    limits.extend([
        full.len() - 1,
        full.len() - 4,
        full.len() - 8,
        full.len() - 9,
        full.len(),
    ]);
    let mut bad = vec![];
    for partial in [false, true] {
        for &limit in &limits {
            let mut sink = FailAt {
                out: vec![],
                limit,
                partial,
                fail_flush: false,
            };

            let ok = (|| {
                let mut w =
                    ParquetWriter::try_new_with(&mut sink, Arc::clone(&schema), opts.clone())
                        .ok()?;

                for b in &batches {
                    let _ = w.write(b);
                }

                w.finish().ok()
            })()
            .is_some();

            if ok != (limit >= full.len()) || (ok && sink.out != full) {
                bad.push(format!("limit {limit} partial {partial}: ok {ok}"));
            }
        }
    }

    assert!(bad.is_empty(), "{bad:#?}");
}

/// A post-validation error: a row whose one value is 2 GiB, too large for a
/// page. The writer must be poisoned: later writes and `finish` fail.
/// Ignored by default (~5 GB of memory).
#[test]
#[ignore]
fn page_too_large_poisons_the_writer() {
    let big = vec![0u8; (1usize << 31) + 16];
    let values = LargeBinaryArray::from(vec![Some(&big[..]), Some(&b"x"[..])]);
    drop(big);
    let item = Arc::new(Field::new_list_field(DataType::LargeBinary, true));
    let l: ArrayRef = Arc::new(ListArray::new(
        Arc::clone(&item),
        OffsetBuffer::new(ScalarBuffer::from(vec![0i32, 1, 2])),
        Arc::new(values),
        None,
    ));

    let schema = Arc::new(Schema::new(vec![Field::new(
        "l",
        l.data_type().clone(),
        true,
    )]));

    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![l]).unwrap();
    let opts = WriteOptions::new().with_dictionary(false);

    let mut out = vec![];
    let mut w = ParquetWriter::try_new_with(&mut out, Arc::clone(&schema), opts).unwrap();
    let first = w.write(&batch);
    let flushed = w.flush_row_group();
    eprintln!(
        "write: {:?}, flush_row_group: {:?}",
        first.as_ref().err(),
        flushed.as_ref().err()
    );
    assert!(
        first.is_err() || flushed.is_err(),
        "a 2 GiB page was accepted"
    );
    let small = batch.slice(1, 1);
    assert!(
        w.write(&small).is_err(),
        "write after a poisoning error succeeded"
    );

    assert!(
        w.finish().is_err(),
        "finish after a poisoning error succeeded"
    );
}
