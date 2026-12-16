//! A native write and filtered read independently of the Arrow feature.

#![cfg(all(feature = "reader", feature = "writer"))]

use std::sync::Arc;

use bytes::Bytes;
use par1::ir::schema::{IrField, IrSchema, IrType};
use par1::ir::{IrBatch, IrBuf, IrColumn, IrData};
use par1::{
    ColumnPred, ColumnTarget, Filter, ParquetReader, ParquetWriter, Projection, ReadOptions,
    Result, ScalarValue,
};

#[test]
fn native_facade_projects_and_filters() -> Result<()> {
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int32, false),
        IrField::new("payload", IrType::Int64, false),
    ]));
    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            IrColumn::from_typed(
                &IrType::Int32,
                IrBuf::from_vec(vec![1i32, 2, 1]),
                0,
                3,
                None,
            )?,
            IrColumn::from_typed(
                &IrType::Int64,
                IrBuf::from_vec(vec![15i64, 20, 35]),
                0,
                3,
                None,
            )?,
        ],
        3,
    )?;
    let mut file = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut file, schema)?;
    writer.write(&batch)?;
    writer.finish()?;

    let file = Bytes::from(file);
    let options = ReadOptions::new()
        .with_projection(Projection::names(["payload"]))
        .with_filter(Filter::Pred {
            target: ColumnTarget::Name("id".into()),
            pred: ColumnPred::Eq(ScalarValue::Int32(1)),
            null_allowed: false,
        });
    let mut reader = ParquetReader::open_with(file, options)?;
    let output = reader.next().expect("batch with matching rows")?;
    assert_eq!(output.num_rows(), 2);
    assert_eq!(
        output.schema().fields(),
        &[IrField::new("payload", IrType::Int64, false)]
    );
    let col = &output.columns()[0];
    let IrData::Int64(values) = col.data() else {
        panic!("expected an i64 column");
    };
    assert_eq!(
        &values.as_slice()[col.offset()..col.offset() + col.len()],
        &[15, 35]
    );
    assert!(reader.next().is_none());
    Ok(())
}

fn make_utf8_col(values: &[String]) -> IrColumn {
    let mut offsets = Vec::with_capacity(values.len() + 1);
    offsets.push(0i32);
    let mut data = Vec::new();
    for s in values {
        data.extend_from_slice(s.as_bytes());
        offsets.push(i32::try_from(data.len()).unwrap());
    }
    let offs = par1::ir::Offsets::try_new(IrBuf::from_vec(offsets), 0, values.len()).unwrap();
    let leaf = par1::ir::Utf8Values::try_new(offs, par1::ir::RawBuf::from_vec(data)).unwrap();
    IrColumn::from_utf8(leaf, None).unwrap()
}

#[test]
fn next_batch_into_reuses_flat_buffers_across_batches_and_row_groups() -> Result<()> {
    use par1::format::types::Encoding;
    use par1::ir::bitmap::BitBufferBuilder;
    use par1::ir::{IrData, Validity};
    use par1::writer::{ColumnOptions, WriteOptions};

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("id", IrType::Int64, false),
        IrField::new("label", IrType::Utf8, false),
        IrField::new("opt", IrType::Int64, true),
    ]));
    let rows = 4096usize;
    let ids: Vec<i64> = (0..rows as i64).collect();
    let labels: Vec<String> = (0..rows).map(|i| format!("row_payload_{i:06}")).collect();
    let mut vb = BitBufferBuilder::new(rows);
    for i in 0..rows {
        vb.append(i % 5 != 0);
    }
    let validity = Validity::from_bitmap(vb.finish_bitmap());
    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids.clone()), 0, rows, None)?,
            make_utf8_col(&labels),
            IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(ids), 0, rows, validity)?,
        ],
        rows,
    )?;

    let opts = WriteOptions::new()
        .with_dictionary(false)
        .with_column(
            "id",
            ColumnOptions::new().with_encoding(Encoding::DELTA_BINARY_PACKED),
        )
        .with_column(
            "opt",
            ColumnOptions::new().with_encoding(Encoding::DELTA_BINARY_PACKED),
        )
        .with_max_row_group_rows(Some(2048));
    let mut file = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut file, schema, opts)?;
    writer.write(&batch)?;
    let meta = writer.finish()?;
    assert_eq!(meta.num_row_groups(), 2);

    let file = Bytes::from(file);
    let mut reader = ParquetReader::open_with(file, ReadOptions::new().with_batch_size(512))?;
    let mut slot: Option<IrBatch> = None;
    let mut prev_ptrs: Option<(usize, usize, usize, usize)> = None;
    let mut pinned: Option<IrBatch> = None;
    let mut pinned_ptrs: Option<(usize, usize)> = None;
    let mut same_id_within_rg = 0usize;
    let mut same_str_within_rg = 0usize;
    let mut same_val_within_rg = 0usize;
    let mut crossed_rg_reused = false;
    let mut batch_idx = 0usize;
    let mut total_rows = 0usize;

    while reader.next_batch_into(&mut slot)? {
        let cur = slot.as_ref().unwrap();
        assert_eq!(cur.num_rows(), 512);
        let id_col = cur.column(0).unwrap();
        let IrData::Int64(id_buf) = id_col.data() else {
            panic!("expected Int64");
        };
        let cur_ids = &id_buf.as_slice()[id_col.offset()..id_col.offset() + id_col.len()];
        assert_eq!(cur_ids[0], total_rows as i64);
        let id_ptr = cur_ids.as_ptr() as usize;
        let IrData::Utf8(str_leaf) = cur.column(1).unwrap().data() else {
            panic!("expected Utf8");
        };
        let off_ptr = str_leaf.offsets().as_slice().as_ptr() as usize;
        let val_bytes_ptr = str_leaf.values().as_bytes().as_ptr() as usize;
        let null_ptr = cur.column(2).unwrap().mask().unwrap().bytes().as_ptr() as usize;
        let ptrs = (id_ptr, off_ptr, val_bytes_ptr, null_ptr);

        if let Some((p_id, p_off)) = pinned_ptrs.take() {
            assert_ne!(id_ptr, p_id, "shared batch must not recycle id buffer");
            assert_ne!(
                off_ptr, p_off,
                "shared batch must not recycle offset buffer"
            );
            let held = pinned.take().unwrap();
            let held_col = held.column(0).unwrap();
            let IrData::Int64(held_buf) = held_col.data() else {
                panic!("expected Int64");
            };
            let held_ids =
                &held_buf.as_slice()[held_col.offset()..held_col.offset() + held_col.len()];
            assert_eq!(held_ids[0], 512 * 5);
            assert_eq!(held_ids[511], 512 * 6 - 1);
        } else if let Some(prev) = prev_ptrs {
            if batch_idx < 4 {
                same_id_within_rg += usize::from(prev.0 == ptrs.0);
                same_str_within_rg += usize::from(prev.1 == ptrs.1 && prev.2 == ptrs.2);
                same_val_within_rg += usize::from(prev.3 == ptrs.3);
            } else if batch_idx == 4 {
                crossed_rg_reused = prev.0 == ptrs.0 && prev.1 == ptrs.1;
            }
        }

        if batch_idx == 5 {
            pinned = Some(cur.clone());
            pinned_ptrs = Some((id_ptr, off_ptr));
        }
        prev_ptrs = Some(ptrs);
        total_rows += cur.num_rows();
        batch_idx += 1;
    }

    assert!(slot.is_none());
    assert_eq!(total_rows, rows);
    assert!(
        same_id_within_rg >= 2,
        "expected id buffer reuse across batches, got {same_id_within_rg}"
    );
    assert!(
        same_str_within_rg >= 2,
        "expected Utf8 offset/value buffer reuse across batches, got {same_str_within_rg}"
    );
    assert!(
        same_val_within_rg >= 2,
        "expected validity buffer reuse across batches, got {same_val_within_rg}"
    );
    assert!(crossed_rg_reused, "expected buffer reuse across row groups");
    Ok(())
}

#[test]
fn deferred_selection_chained_filters_views_and_large_unfiltered_batch() -> Result<()> {
    use par1::ir::IrData;
    use par1::ir::bitmap::BitBufferBuilder;
    use par1::reader::{FilterOrder, OpenOptions, SchemaOptions};
    use par1::writer::WriteOptions;

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("a", IrType::Int64, false),
        IrField::new("b", IrType::Int64, false),
        IrField::new("s", IrType::Utf8, false),
    ]));
    let rows = 2500usize;
    let a_vals: Vec<i64> = (0..rows as i64).collect();
    let b_vals: Vec<i64> = (0..rows as i64).map(|i| (i * 7) % 97).collect();
    let s_vals: Vec<String> = (0..rows)
        .map(|i| format!("long_string_value_for_row_{i:05}"))
        .collect();
    let batch = IrBatch::try_new(
        Arc::clone(&schema),
        vec![
            IrColumn::from_typed(
                &IrType::Int64,
                IrBuf::from_vec(a_vals.clone()),
                0,
                rows,
                None,
            )?,
            IrColumn::from_typed(
                &IrType::Int64,
                IrBuf::from_vec(b_vals.clone()),
                0,
                rows,
                None,
            )?,
            make_utf8_col(&s_vals),
        ],
        rows,
    )?;
    let mut file = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut file,
        schema,
        WriteOptions::new().with_dictionary(false),
    )?;
    writer.write(&batch)?;
    writer.finish()?;
    let file = Bytes::from(file);

    let col_hook = Arc::new(|col: &IrColumn, _ty: &IrType| {
        let IrData::Int64(buf) = col.data() else {
            panic!("expected Int64");
        };
        let vals = &buf.as_slice()[col.offset()..col.offset() + col.len()];
        let mut out = BitBufferBuilder::new(vals.len());
        for &v in vals {
            out.append(v % 3 == 0);
        }
        Ok(out.finish_bitmap())
    });
    let batch_hook = Arc::new(|batch: &IrBatch| {
        let a_col = batch.column(0).unwrap();
        let IrData::Int64(a_buf) = a_col.data() else {
            panic!("expected Int64");
        };
        let a = &a_buf.as_slice()[a_col.offset()..a_col.offset() + a_col.len()];
        let IrData::Utf8(s) = batch.column(1).unwrap().data() else {
            panic!("expected Utf8");
        };
        let mut out = BitBufferBuilder::new(batch.num_rows());
        for (i, &val) in a.iter().enumerate() {
            out.append(val % 2 == 0 && s.value(i).ends_with('4'));
        }
        Ok(out.finish_bitmap())
    });

    let options = ReadOptions::new()
        .with_filter_order(FilterOrder::Fixed)
        .with_batch_size(64)
        .with_window_bytes(64 * 1024)
        .with_filter(Filter::Pred {
            target: ColumnTarget::Name("a".into()),
            pred: ColumnPred::Range {
                lower: Some((ScalarValue::Int64(100), true)),
                upper: None,
            },
            null_allowed: false,
        })
        .with_filter(Filter::Column {
            target: ColumnTarget::Name("b".into()),
            filter: col_hook,
        })
        .with_filter(Filter::Pred {
            target: ColumnTarget::Name("a".into()),
            pred: ColumnPred::Range {
                lower: None,
                upper: Some((ScalarValue::Int64(2200), false)),
            },
            null_allowed: false,
        })
        .with_filter(Filter::Batch {
            projection: Projection::names(["a", "s"]),
            filter: batch_hook,
        })
        .with_offset(5)
        .with_limit(20);

    let expected: Vec<i64> = (0..rows)
        .filter(|&i| {
            a_vals[i] >= 100
                && b_vals[i] % 3 == 0
                && a_vals[i] < 2200
                && a_vals[i] % 2 == 0
                && s_vals[i].ends_with('4')
        })
        .skip(5)
        .take(20)
        .map(|i| a_vals[i])
        .collect();

    let mut actual = Vec::new();
    for res in ParquetReader::open_with(file.clone(), options)? {
        let b = res?;
        let col = b.column(0).unwrap();
        let IrData::Int64(buf) = col.data() else {
            panic!("expected Int64");
        };
        let vals = &buf.as_slice()[col.offset()..col.offset() + col.len()];
        actual.extend_from_slice(vals);
    }
    assert_eq!(actual, expected);

    // Sparse Utf8View survival (< 25%) after chained predicates.
    let meta = ParquetReader::open_metadata(
        &file,
        OpenOptions::new().with_schema(SchemaOptions::new().with_force_view_types(true)),
    )?;
    let view_opts = ReadOptions::new()
        .with_filter_order(FilterOrder::Fixed)
        .with_filter(Filter::Pred {
            target: ColumnTarget::Name("a".into()),
            pred: ColumnPred::Range {
                lower: Some((ScalarValue::Int64(0), true)),
                upper: None,
            },
            null_allowed: false,
        })
        .with_filter(Filter::Pred {
            target: ColumnTarget::Name("b".into()),
            pred: ColumnPred::Range {
                lower: None,
                upper: Some((ScalarValue::Int64(5), false)),
            },
            null_allowed: false,
        });
    let mut view_rows = Vec::new();
    for res in ParquetReader::from_metadata(file, meta, view_opts)? {
        let b = res?;
        let IrData::Utf8View(views) = b.column(2).unwrap().data() else {
            panic!("expected Utf8View");
        };
        for i in 0..b.num_rows() {
            view_rows.push(views.value(i).to_owned());
        }
    }
    let expected_views: Vec<String> = (0..rows)
        .filter(|&i| b_vals[i] < 5)
        .map(|i| s_vals[i].clone())
        .collect();
    assert_eq!(view_rows, expected_views);

    // Unfiltered scans preserve caller batch_size above u16::MAX + 1.
    let big_rows = 70_000usize;
    let big_schema = Arc::new(IrSchema::new(vec![IrField::new("x", IrType::Int32, false)]));
    let big_batch = IrBatch::try_new(
        Arc::clone(&big_schema),
        vec![IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec((0..big_rows as i32).collect()),
            0,
            big_rows,
            None,
        )?],
        big_rows,
    )?;
    let mut big_file = Vec::new();
    let mut big_writer = ParquetWriter::try_new(&mut big_file, big_schema)?;
    big_writer.write(&big_batch)?;
    big_writer.finish()?;
    let mut big_reader = ParquetReader::open_with(
        Bytes::from(big_file),
        ReadOptions::new().with_batch_size(big_rows),
    )?;
    let out = big_reader.next().expect("single large batch")?;
    assert_eq!(out.num_rows(), big_rows);
    assert!(big_reader.next().is_none());
    Ok(())
}

#[cfg(feature = "derive")]
#[test]
fn for_each_row_streams_borrowed_views_with_recycling() -> Result<()> {
    use par1::reader::OpenOptions;
    use par1::writer::WriteOptions;
    use par1::{ParquetRead, ParquetRow, RowWriter, for_each_row};

    #[derive(ParquetRow)]
    struct OwnedItem {
        id: i64,
        name: String,
    }

    #[derive(ParquetRead)]
    struct BorrowedItem<'a> {
        id: i64,
        name: &'a str,
    }

    let items: Vec<OwnedItem> = (0..1500)
        .map(|i| OwnedItem {
            id: i,
            name: format!("borrowed_entry_{i:04}"),
        })
        .collect();
    let mut buf = Vec::new();
    let mut writer = RowWriter::<OwnedItem, _>::try_new_with(
        &mut buf,
        WriteOptions::new()
            .with_dictionary(false)
            .with_max_row_group_rows(Some(700)),
    )?;
    writer.write_slice(&items)?;
    writer.finish()?;
    let bytes = Bytes::from(buf);

    let mut seen = 0i64;
    for_each_row::<BorrowedItem<'_>, _, _>(
        bytes,
        OpenOptions::default(),
        ReadOptions::new().with_batch_size(256),
        |row| {
            assert_eq!(row.id, seen);
            assert_eq!(row.name, format!("borrowed_entry_{seen:04}"));
            seen += 1;
            Ok(())
        },
    )?;
    assert_eq!(seen, 1500);
    Ok(())
}
