//! Writing with both writers, random properties addressing nested leaf
//! paths, and the comparison of a case, for the tests that declare
//! `mod raw`. `PAR1_RAW_SMALL` makes small cases, `PAR1_VERBOSE` prints each
//! case and `PAR1_DUMP_DIR=<dir>` writes each pair of files there for other
//! readers.

use std::sync::Arc;

use super::generate::{Gen, Params, random_field};
use crate::helpers as common;
use crate::helpers::invariants::{self, reference::compare_levels};
use arrow::array::*;
use arrow::datatypes::*;
use bytes::Bytes;
use common::{concat, pick, read, summarize};
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::metadata::{KeyValue, SortingColumn};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::schema::types::ColumnPath;
use rand::RngExt;
use rand::rngs::StdRng;

pub fn try_new(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    p: &WriterProperties,
) -> Result<Bytes, String> {
    let mut out = Vec::new();
    let mut w = par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(schema), Some(p.clone()))
        .map_err(|e| e.to_string())?;

    for b in batches {
        w.write(b).map_err(|e| e.to_string())?;
    }

    w.close().map_err(|e| e.to_string())?;
    Ok(Bytes::from(out))
}

pub fn try_old(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    p: &WriterProperties,
) -> Result<Bytes, String> {
    let mut out = Vec::new();
    let mut w = parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(schema), Some(p.clone()))
        .map_err(|e| e.to_string())?;

    for b in batches {
        w.write(b).map_err(|e| e.to_string())?;
    }

    w.close().map_err(|e| e.to_string())?;
    Ok(Bytes::from(out))
}

fn codec(rng: &mut StdRng) -> Compression {
    pick(
        rng,
        &[
            Compression::UNCOMPRESSED,
            Compression::SNAPPY,
            Compression::ZSTD(ZstdLevel::default()),
            Compression::LZ4_RAW,
        ],
    )
}

/// Random properties; per-column ones address the real leaf `paths`.
pub fn props(rng: &mut StdRng, paths: &[ColumnPath]) -> WriterProperties {
    let mut b = WriterProperties::builder();

    if rng.random_bool(0.3) {
        b = b.set_dictionary_enabled(false);
    }

    if rng.random_bool(0.5) {
        b = b.set_data_page_size_limit(pick(rng, &[1, 50, 1000, 4096]));
    }

    if rng.random_bool(0.5) {
        b = b.set_data_page_row_count_limit(pick(rng, &[1, 2, 7, 64, 333]));
    }

    if rng.random_bool(0.4) {
        b = b.set_dictionary_page_size_limit(pick(rng, &[0, 1, 16, 100, 1000]));
    }

    let stats = [
        EnabledStatistics::Page,
        EnabledStatistics::Page,
        EnabledStatistics::Chunk,
        EnabledStatistics::None,
    ];
    b = b.set_statistics_enabled(pick(rng, &stats));

    if rng.random_bool(0.5) {
        b = b.set_write_page_header_statistics(true);
    }

    if rng.random_bool(0.4) {
        b = b.set_statistics_truncate_length(pick(rng, &[None, Some(1), Some(2), Some(5)]));
    }

    if rng.random_bool(0.4) {
        b = b.set_column_index_truncate_length(pick(rng, &[None, Some(1), Some(3)]));
    }

    if rng.random_bool(0.5) {
        b = b.set_max_row_group_row_count(pick(rng, &[Some(1), Some(3), Some(17), Some(100)]));
    }

    if rng.random_bool(0.1) {
        b = b.set_max_row_group_bytes(Some(pick(rng, &[1, 1000, 64 << 10])));
    }

    if rng.random_bool(0.2) {
        b = b.set_offset_index_disabled(true);
    }

    if rng.random_bool(0.2) {
        b = b.set_coerce_types(true);
    }

    if rng.random_bool(0.3) {
        b = b.set_write_batch_size(pick(rng, &[1, 7, 64]));
    }

    if rng.random_bool(0.5) {
        b = b.set_writer_version(WriterVersion::PARQUET_2_0);
    }

    if rng.random_bool(0.5) {
        b = b.set_compression(codec(rng));
    }

    if rng.random_bool(0.1) {
        b = b
            .set_created_by("raw".to_string())
            .set_key_value_metadata(Some(vec![KeyValue::new("k".into(), "v".to_string())]))
            .set_write_path_in_schema(false);
    }

    if rng.random_bool(0.1) && !paths.is_empty() {
        let column = rng.random_range(0..paths.len()) as i32;
        b = b.set_sorting_columns(Some(vec![SortingColumn {
            column_idx: column,
            descending: true,
            nulls_first: false,
        }]));
    }

    for path in paths {
        if !rng.random_bool(0.3) {
            continue;
        }

        let path = || path.clone();

        b = match rng.random_range(0..9) {
            7 => b.set_column_compression(path(), codec(rng)),
            8 => b.set_column_data_page_v2_compression_ratio_threshold(
                path(),
                pick(rng, &[0.01, 1.0, 2.0]),
            ),
            0 => b.set_column_dictionary_enabled(path(), rng.random_bool(0.5)),
            1 => b.set_column_dictionary_page_size_limit(path(), pick(rng, &[1, 100, 4096])),
            2 => b.set_column_data_page_size_limit(path(), pick(rng, &[1, 100, 4096])),
            3 => b.set_column_data_page_row_count_limit(path(), pick(rng, &[1, 5, 1000])),
            4 => b.set_column_statistics_enabled(path(), pick(rng, &stats)),
            5 => b.set_column_write_page_header_statistics(path(), rng.random_bool(0.5)),
            _ => b.set_column_encoding(path(), Encoding::PLAIN),
        };
    }

    b.build()
}

fn split(rng: &mut StdRng, batch: &RecordBatch) -> Vec<RecordBatch> {
    let n = batch.num_rows();
    let mut out = vec![];
    let mut at = 0;
    while at < n {
        let take = match rng.random_range(0..4) {
            0 => 0,
            1 => rng.random_range(1..10),
            2 => rng.random_range(1..300),
            _ => n - at,
        }
        .min(n - at);

        out.push(batch.slice(at, take));
        at += take;
    }

    out
}

pub fn leaf_paths(schema: &SchemaRef, coerce: bool) -> Vec<ColumnPath> {
    let descr = parquet::arrow::ArrowSchemaConverter::new()
        .with_coerce_types(coerce)
        .convert(schema)
        .unwrap();
    descr.columns().iter().map(|c| c.path().clone()).collect()
}

pub fn case(seed: u64) -> (SchemaRef, RecordBatch, Vec<RecordBatch>, WriterProperties) {
    let mut p = Params::default();
    let mut rng0: StdRng = rand::SeedableRng::seed_from_u64(seed.wrapping_mul(0x9e37_79b9));
    p.depth = pick(&mut rng0, &[1, 2, 3, 3, 4]);
    p.null_p = pick(&mut rng0, &[0.0, 0.1, 0.3, 0.7]);
    p.slice_p = pick(&mut rng0, &[0.0, 0.5, 0.9]);
    p.gap_p = pick(&mut rng0, &[0.0, 0.5, 0.9]);
    p.max_len = pick(&mut rng0, &[0, 1, 3, 6]);
    p.long_p = pick(&mut rng0, &[0.0, 0.01, 0.05]);
    p.long_len = pick(&mut rng0, &[20, 300, 3000]);
    p.cardinality = pick(&mut rng0, &[1, 5, 60, 100_000]);
    let n = match rng0.random_range(0..5) {
        0 => rng0.random_range(0..5),
        1 | 2 => rng0.random_range(5..200),
        _ => rng0.random_range(200..1500),
    };

    let small = std::env::var_os("PAR1_RAW_SMALL").is_some();
    let n = if small { rng0.random_range(0..6) } else { n };

    if small {
        p.max_len = pick(&mut rng0, &[1, 2]);
        p.null_p = pick(&mut rng0, &[0.3, 0.5, 0.8]);
        p.depth = pick(&mut rng0, &[2, 3, 4, 5]);
        p.long_p = 0.0;
    }

    if p.depth >= 3 {
        p.long_len = p.long_len.min(300);
    }

    let p = Box::leak(Box::new(p));
    let mut g = Gen::new(seed, p);
    let ncols = g.rng.random_range(1..4);
    let mut fields = vec![];
    let mut cols = vec![];
    for i in 0..ncols {
        let f = random_field(&mut g.rng, &format!("c{i}"), p.depth, p);
        let a = g.array(&f, &vec![true; n], &vec![false; n]);
        fields.push(f);
        cols.push(a);
    }

    let schema = Arc::new(Schema::new(fields));
    let batch = RecordBatch::try_new(Arc::clone(&schema), cols).unwrap();
    let coerce = g.rng.random_bool(0.2);
    let paths = leaf_paths(&schema, coerce);
    let mut wp = props(&mut g.rng, &paths);

    if coerce {
        wp = wp.into_builder().set_coerce_types(true).build();
    } else if wp.coerce_types() {
        wp = wp.into_builder().set_coerce_types(false).build();
    }

    let batches = split(&mut g.rng, &batch);
    (schema, batch, batches, wp)
}

pub fn check_case(
    seed: u64,
    schema: SchemaRef,
    batches: Vec<RecordBatch>,
    p: WriterProperties,
) -> Vec<String> {
    let types = || {
        let t: Vec<_> = schema.fields().iter().map(|f| f.to_string()).collect();
        format!("types {t:?}, coerce {}", p.coerce_types())
    };

    if common::verbose() {
        eprintln!("seed {seed}: {}\n{p:?}", types());
    }

    let mut errs = vec![];
    let new = try_new(&schema, &batches, &p);
    let old = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        try_old(&schema, &batches, &p)
    }))
    .unwrap_or_else(|_| Err("reference panicked".into()));

    let (new, old) = match (new, old) {
        (Ok(n), Ok(o)) => (n, o),
        (Err(a), Err(b)) => {
            return vec![format!("INFO both error: new {a} / old {b}")];
        }
        (Err(a), Ok(_)) => return vec![format!("new errors, reference ok: {a} ({})", types())],
        (Ok(_), Err(b)) => return vec![format!("new ok, reference errors: {b} ({})", types())],
    };

    if let Some(dir) = std::env::var_os("PAR1_DUMP_DIR") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::write(dir.join(format!("s{seed}_new.parquet")), &new).unwrap();
        std::fs::write(dir.join(format!("s{seed}_old.parquet")), &old).unwrap();
    }

    let (data, meta) = read(&new);
    let expected = concat(&schema, &batches);
    errs.extend(invariants::check_file_with(&new, Some(&p)));
    let (old_data, old_meta) = read(&old);
    let fields_eq = |a: &RecordBatch, b: &RecordBatch| a.schema().fields() == b.schema().fields();
    let same = |a: &RecordBatch, b: &RecordBatch| fields_eq(a, b) && a.columns() == b.columns();

    if !same(&old_data, &data) {
        if !p.coerce_types() && same(&data, &expected) {
            errs.push(format!(
                "INFO reference reads back differently ({})",
                types()
            ));
        } else {
            errs.push(format!("DATA differs from reference ({})", types()));
        }
    } else {
        if !p.coerce_types() && !same(&data, &expected) {
            errs.push(format!("INFO both lossy ({})", types()));
        }
        errs.extend(compare_levels(&old, &new));
    }

    let (s_old, s_new) = (summarize(&old_meta), summarize(&meta));
    let row_counts_only = p.max_row_group_bytes().is_none();
    let layout = |s: &[(i64, Vec<common::ChunkSummary>)]| s.iter().map(|r| r.0).collect::<Vec<_>>();
    let same_layout = layout(&s_old) == layout(&s_new);

    if !same_layout {
        if row_counts_only {
            errs.push(format!(
                "row groups differ: {:?} vs {:?}",
                layout(&s_old),
                layout(&s_new)
            ));
        }
    } else {
        for (rg, (a, b)) in s_old.iter().zip(&s_new).enumerate() {
            for (c, (x, y)) in a.1.iter().zip(&b.1).enumerate() {
                if x != y {
                    let path = meta.row_group(rg).column(c).column_path().string();
                    errs.push(format!("rg {rg} col {c} ({path}) old {x:?}\n new {y:?}"));
                }
            }
        }
    }

    let (fo, fnew) = (old_meta.file_metadata(), meta.file_metadata());

    if fo.created_by() != fnew.created_by() || fo.key_value_metadata() != fnew.key_value_metadata()
    {
        errs.push("created_by or key-value metadata differ".to_string());
    }

    if fo.schema_descr().root_schema() != fnew.schema_descr().root_schema() {
        errs.push("schemas differ".to_string());
    }

    for rg in 0..meta.num_row_groups().min(old_meta.num_row_groups()) {
        if meta.row_group(rg).sorting_columns() != old_meta.row_group(rg).sorting_columns() {
            errs.push(format!("rg {rg}: sorting columns differ"));
        }

        if !same_layout {
            continue;
        }

        let (pi_new, pi_old) = (
            meta.page_index_for_row_group(rg),
            old_meta.page_index_for_row_group(rg),
        );

        for c in 0..meta.row_group(rg).num_columns() {
            let ctx = format!("rg {rg} col {c}");
            let (cn, co) = (pi_new.column_index(c), pi_old.column_index(c));

            if cn.is_some() != co.is_some() {
                errs.push(format!(
                    "{ctx} column index presence new {} old {}",
                    cn.is_some(),
                    co.is_some()
                ));
            }

            let (on, oo) = (pi_new.offset_index(c), pi_old.offset_index(c));

            if on.is_some() != oo.is_some() {
                errs.push(format!("{ctx} offset index presence differs"));
            }

            if let (Some(on), Some(oo)) = (on, oo)
                && on.unencoded_byte_array_data_bytes.is_some()
                    != oo.unencoded_byte_array_data_bytes.is_some()
            {
                errs.push(format!("{ctx} unencoded bytes presence differs"));
            }
        }
    }

    // Random row selections read through the offset index
    if data.num_rows() > 0 && data.schema().fields() == old_data.schema().fields() {
        use parquet::arrow::arrow_reader::{RowSelection, RowSelector};
        let n = data.num_rows();
        let mut rng: StdRng = rand::SeedableRng::seed_from_u64(seed ^ 0x5e1ec7);
        for _ in 0..2 {
            let mut sel = vec![];
            let mut keep = vec![];
            let mut at = 0;
            while at < n {
                let cap = pick(&mut rng, &[1usize, 3, 50, 1000]);
                let k = rng.random_range(1..=(n - at).min(cap));
                let select = rng.random_bool(0.4);
                sel.push(if select {
                    RowSelector::select(k)
                } else {
                    RowSelector::skip(k)
                });

                if select {
                    keep.extend(at as u32..(at + k) as u32);
                }

                at += k;
            }

            let _ = keep;
            let sel = RowSelection::from(sel);
            let read = |f: &Bytes| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    invariants::reference::read_with_selection(f, &sel)
                }))
                .map_err(|p| p.downcast_ref::<String>().cloned().unwrap_or_default())
            };

            let (got, want) = (read(&new), read(&old));
            let (got, want) = match (got, want) {
                (Ok(g), Ok(w)) => (g, w),
                (Err(_), Err(_)) => {
                    errs.push("INFO selection read fails for both files".to_string());
                    continue;
                }
                (g, w) => {
                    errs.push(format!(
                        "selection read: new {:?} old {:?}",
                        g.err(),
                        w.err()
                    ));
                    continue;
                }
            };

            if got.columns() != want.columns() {
                errs.push(
                    "rows selected through the page index differ from the reference's".to_string(),
                );
            }
        }
    }

    if batches.len() > 1 && row_counts_only {
        let one = try_new(&schema, &[expected], &p).unwrap();

        if one != new {
            errs.push(format!(
                "file depends on batch split ({} vs {} bytes)",
                one.len(),
                new.len()
            ));
        }
    }

    errs
}
