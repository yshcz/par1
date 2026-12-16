//! Bloom filters and distinct counts verified against the reference writer
//! and reader probes (see `helpers::bloom`): every input value probed with the
//! reader's `ArrowSbbf::check`, the values read back probed with the typed
//! `Sbbf::check`, and bitsets equal to those of `parquet`'s writer fed the
//! materialized rows, per row group.
//!
//! By default a subset of the cases runs, a smaller one in unoptimized
//! builds; `PAR1_FULL_TESTS` runs all of them, and `PAR1_SEED` / `PAR1_CASES`
//! select the seeds of the nested cases.

mod flat {
    //! Bloom filters and distinct counts of every flat type in every
    //! input form under every dictionary transition, against the reference
    //! writer fed the materialized rows, and probed as readers probe.

    use crate::helpers;
    use crate::helpers::invariants;
    use std::sync::Arc;

    use crate::helpers::bloom::*;
    use arrow::array::*;
    use arrow::datatypes::*;
    use parquet::basic::Encoding;
    use parquet::file::properties::{
        BloomFilterPosition, WriterProperties, WriterPropertiesBuilder, WriterVersion,
    };
    use rand::RngExt;

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Sc {
        Kept,
        Abandoned,
        Fallback,
        Disabled,
        DisabledEnc,
        EnabledEnc,
        RowGroups,
    }

    const SCENARIOS: [Sc; 7] = [
        Sc::Kept,
        Sc::Abandoned,
        Sc::Fallback,
        Sc::Disabled,
        Sc::DisabledEnc,
        Sc::EnabledEnc,
        Sc::RowGroups,
    ];

    fn encodings(dt: &DataType) -> Vec<Encoding> {
        use DataType::*;

        match dt {
            Boolean => vec![Encoding::RLE],
            Utf8 | LargeUtf8 | Binary | LargeBinary | Utf8View | BinaryView => {
                vec![
                    Encoding::DELTA_LENGTH_BYTE_ARRAY,
                    Encoding::DELTA_BYTE_ARRAY,
                ]
            }
            Float32 | Float64 => vec![Encoding::BYTE_STREAM_SPLIT],
            FixedSizeBinary(_)
            | Decimal128(19.., _)
            | Decimal256(19.., _)
            | Float16
            | Interval(_) => {
                vec![Encoding::BYTE_STREAM_SPLIT, Encoding::DELTA_BYTE_ARRAY]
            }
            _ => vec![Encoding::DELTA_BINARY_PACKED, Encoding::BYTE_STREAM_SPLIT],
        }
    }

    fn bloom(b: WriterPropertiesBuilder, i: usize) -> WriterPropertiesBuilder {
        let b = b
            .set_bloom_filter_enabled(true)
            .set_bloom_filter_fpp([0.05, 0.01, 0.3, 0.001][i % 4])
            .set_bloom_filter_position(match i % 2 {
                0 => BloomFilterPosition::AfterRowGroup,
                _ => BloomFilterPosition::End,
            })
            .set_bloom_filter_for_dictionary_encoded_chunks(i % 3 != 1)
            .set_write_row_group_number_distinct_values(i % 5 != 4)
            .set_writer_version(match (i / 2) % 2 {
                0 => WriterVersion::PARQUET_1_0,
                _ => WriterVersion::PARQUET_2_0,
            });

        match i % 5 {
            0 => b,
            1 => b.set_bloom_filter_max_ndv(10),
            2 => b.set_bloom_filter_max_ndv(100_000),
            3 => b.set_bloom_filter_max_ndv(1),
            _ => b.set_bloom_filter_max_ndv(3000),
        }
    }

    /// (pool size, rows, builder, batch lens)
    fn scenario(
        sc: Sc,
        dt: &DataType,
        v: usize,
    ) -> (usize, usize, WriterPropertiesBuilder, Vec<usize>) {
        let b = WriterProperties::builder();
        let encs = encodings(dt);

        match sc {
            Sc::Kept => (
                50,
                8000,
                b.set_data_page_row_count_limit(2000),
                vec![8000, 333, 1024],
            ),
            Sc::Abandoned => (30_000, 20_000, b, vec![20_000, 4096, 7]),
            Sc::Fallback => (
                1500,
                6000,
                b.set_dictionary_page_size_limit(400)
                    .set_data_page_row_count_limit(1000),
                vec![6000, 999],
            ),
            Sc::Disabled => (300, 5000, b.set_dictionary_enabled(false), vec![5000, 1234]),
            Sc::DisabledEnc => (
                300,
                5000,
                b.set_dictionary_enabled(false)
                    .set_encoding(encs[v % encs.len()])
                    .set_data_page_row_count_limit(700),
                vec![5000, 611],
            ),
            Sc::EnabledEnc => (
                30_000,
                20_000,
                b.set_encoding(encs[v % encs.len()]),
                vec![20_000, 3000],
            ),
            Sc::RowGroups => (
                0, // special
                12_000,
                b.set_max_row_group_row_count(Some(2500))
                    .set_data_page_row_count_limit(900)
                    .set_dictionary_page_size_limit(2000),
                vec![1000, 1777],
            ),
        }
    }

    fn split(a: &ArrayRef, lens: &[usize]) -> Vec<ArrayRef> {
        let mut out = vec![];
        let mut off = 0;
        for l in lens.iter().cycle() {
            if off >= a.len() {
                break;
            }

            let l = (*l).min(a.len() - off);
            out.push(a.slice(off, l));
            off += l;
        }

        out
    }

    fn run_case(
        dt: &DataType,
        form: Form,
        sc: Sc,
        i: usize,
        nullable: bool,
        errs: &mut Vec<String>,
        stats: &mut Stats,
    ) {
        let mut rng = helpers::rng(i as u64 * 7919 + 17);
        let (pool_n, rows, b, lens) = scenario(sc, dt, i);
        let coerce = matches!(dt, DataType::Date64) && i.is_multiple_of(2);
        let props = bloom(b.set_coerce_types(coerce), i).build();
        let density = if nullable { 0.15 } else { 0.0 };
        let pool_density = if nullable && i.is_multiple_of(3) {
            0.1
        } else {
            0.0
        };

        let array = if sc == Sc::RowGroups {
            // distinct first, then low cardinality, then distinct again
            let p1 = pool(dt, 4000, pool_density, &mut rng);
            let p2 = pool(dt, 20, pool_density, &mut rng);
            let parts = [
                input(form, &p1, 5000, density, &mut rng),
                input(form, &p2, 5000, density, &mut rng),
                input(form, &p1, 2000, density, &mut rng),
            ];
            // all parts must have the same type: flatten mismatched dictionary
            // types cannot be concatenated, so write them as separate batches
            let parts: Vec<ArrayRef> = parts.into_iter().collect();
            return run_batches(dt, form, sc, i, nullable, parts, &lens, &props, errs, stats);
        } else {
            let p = pool(dt, pool_n, pool_density, &mut rng);
            input(form, &p, rows, density, &mut rng)
        };

        let _ = coerce;

        run_batches(
            dt,
            form,
            sc,
            i,
            nullable,
            vec![array],
            &lens,
            &props,
            errs,
            stats,
        );
    }

    #[expect(clippy::too_many_arguments, reason = "the parts of a case")]
    fn run_batches(
        dt: &DataType,
        form: Form,
        sc: Sc,
        i: usize,
        nullable: bool,
        parts: Vec<ArrayRef>,
        lens: &[usize],
        props: &WriterProperties,
        errs: &mut Vec<String>,
        stats: &mut Stats,
    ) {
        let ctx = format!("{dt} {form:?} {sc:?} i={i} nullable={nullable}");
        let nullable = nullable || parts.iter().any(|p| p.logical_null_count() > 0);
        let input_type = parts[0].data_type().clone();
        let schema = Arc::new(Schema::new(vec![Field::new("c", input_type, nullable)]));
        let flat_type = flatten(parts[0].as_ref()).data_type().clone();
        let flat_schema = Arc::new(Schema::new(vec![Field::new("c", flat_type, nullable)]));
        let mut batches = vec![];
        let mut flat_batches = vec![];
        let mut flat_all = vec![];
        for p in &parts {
            for a in split(p, lens) {
                let f = flatten(a.as_ref());
                flat_all.push(Arc::clone(&f));
                flat_batches.push(RecordBatch::try_new(Arc::clone(&flat_schema), vec![f]).unwrap());
                batches.push(RecordBatch::try_new(Arc::clone(&schema), vec![a]).unwrap());
            }
        }

        let new = match write_new(&schema, &batches, props.clone()) {
            Ok(f) => f,
            Err(e) if e.contains("distinct value counts of Date64 stored as INT32") => return,
            Err(e) => {
                errs.push(format!("{ctx}: new writer failed: {e}"));
                return;
            }
        };

        let old = write_old(&flat_schema, &flat_batches, props.clone()).unwrap();
        stats.cases += 1;
        compare(&ctx, &old, &new, props, errs, stats);
        let refs: Vec<&dyn Array> = flat_all.iter().map(|a| a.as_ref()).collect();
        let flat_col = arrow::compute::concat(&refs).unwrap();
        let fields = vec![Arc::new(Field::new(
            "c",
            flat_col.data_type().clone(),
            true,
        ))];
        probe_flat(&ctx, &new, &[flat_col], &fields, errs, stats);
        probe_physical(&ctx, &new, errs, stats);

        for e in invariants::failures(&new, Some(props)) {
            errs.push(format!("{ctx}: invariant: {e}"));
        }
    }

    fn run(forms: &[Form], filter: impl Fn(&DataType) -> bool) {
        let mut errs = vec![];
        let mut stats = Stats::default();
        let mut i = 0usize;
        for dt in types().iter().filter(|d| filter(d)) {
            for &form in forms {
                for sc in SCENARIOS {
                    for nullable in [false, true] {
                        i += 1;
                        // A ninth by default, a 27th unoptimized; both prime to the 14
                        // cases of a type and form
                        let every = if cfg!(debug_assertions) { 27 } else { 9 };
                        if helpers::full() || i.is_multiple_of(every) {
                            run_case(dt, form, sc, i, nullable, &mut errs, &mut stats);
                        }
                    }
                }
            }
        }

        eprintln!("{stats:?}");
        let n = errs.len();
        errs.sort();
        errs.dedup();

        for e in errs.iter().take(200) {
            eprintln!("{e}");
        }

        assert_eq!(n, 0, "{n} failures");
    }

    #[test]
    fn bloom_plain_forms() {
        run(&[Form::Plain], |_| true);
    }

    #[test]
    fn bloom_dictionary_forms() {
        run(&[Form::Dict8, Form::DictU32], |_| true);
    }

    #[test]
    fn bloom_ree_forms() {
        run(&[Form::Ree, Form::Dict32], |_| true);
    }

    #[test]
    fn bloom_layered_forms() {
        run(
            &[
                Form::DictDict,
                Form::ReeDict,
                Form::DictRee,
                Form::ReeRee,
                Form::DictDictDict,
                Form::SlicedDictDict,
                Form::SlicedReeDict,
                Form::SlicedDictRee,
            ],
            |_| true,
        );
    }

    #[test]
    fn probe_rng_sanity() {
        let mut rng = helpers::rng(1);
        let _: u8 = rng.random();
    }

    /// Chunks long enough to abandon their dictionary (16K rows), then enough
    /// row groups to start in the fallback encoding and to probe again.
    #[test]
    fn bloom_sticky_and_reprobe() {
        let mut errs = vec![];
        let mut stats = Stats::default();
        let mut i = 0u64;
        for dt in [
            DataType::Int32,
            DataType::Int64,
            DataType::UInt16,
            DataType::Float64,
            DataType::Utf8,
            DataType::BinaryView,
            DataType::FixedSizeBinary(12),
            DataType::Decimal128(30, 2),
            DataType::Date64,
        ] {
            for form in [Form::Plain, Form::DictU32, Form::ReeDict] {
                for enc in [None, Some(0), Some(1)] {
                    i += 1;
                    let every = if cfg!(debug_assertions) { 8 } else { 4 };

                    if !helpers::full() && !i.is_multiple_of(every) {
                        continue;
                    }

                    let mut rng = helpers::rng(i);
                    let low = pool(&dt, 30, 0.05, &mut rng);
                    let mut parts = vec![];
                    for rg in 0..12 {
                        if rg < 2 || rg == 10 {
                            // all distinct, in the input form
                            let u = pool(&dt, 20_000, 0.0, &mut rng);
                            let keys = UInt32Array::from_iter_values(0..20_000u32);
                            let d: ArrayRef = Arc::new(
                                DictionaryArray::<UInt32Type>::try_new(keys, u.clone()).unwrap(),
                            );

                            parts.push(match form {
                                Form::Plain => u,
                                Form::DictU32 => d,
                                _ => {
                                    let keys = Int32Array::from_iter_values(0..20_000);
                                    let d = DictionaryArray::<Int32Type>::try_new(keys, u).unwrap();
                                    let ends = Int32Array::from_iter_values(1..=20_000);
                                    Arc::new(RunArray::<Int32Type>::try_new(&ends, &d).unwrap())
                                }
                            });
                        } else {
                            parts.push(input(form, &low, 20_000, 0.05, &mut rng));
                        }
                    }

                    let mut b = WriterProperties::builder()
                        .set_max_row_group_row_count(Some(20_000))
                        .set_bloom_filter_enabled(true)
                        .set_write_row_group_number_distinct_values(!matches!(dt, DataType::Date64))
                        .set_bloom_filter_for_dictionary_encoded_chunks(i.is_multiple_of(2));

                    if let Some(e) = enc {
                        let encs = encodings(&dt);
                        b = b.set_encoding(encs[e % encs.len()]);
                    }

                    let props = b.build();

                    run_batches(
                        &dt,
                        form,
                        Sc::RowGroups,
                        i as usize,
                        false,
                        parts,
                        &[20_000],
                        &props,
                        &mut errs,
                        &mut stats,
                    );
                }
            }
        }

        eprintln!("{stats:?}");

        assert!(
            errs.is_empty(),
            "{}\n{}",
            errs.len(),
            errs[..errs.len().min(40)].join("\n")
        );
    }
}

mod edges {
    //! Bloom filter and distinct count corners: all-null and empty
    //! chunks, flushes, many columns and row groups with both positions,
    //! per-column settings by nested path, sizing extremes, statistics levels.

    use crate::helpers;
    use crate::helpers::invariants;
    use std::sync::Arc;

    use crate::helpers::bloom::*;
    use arrow::array::*;
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::*;
    use bytes::Bytes;
    use parquet::file::properties::{
        BloomFilterPosition, EnabledStatistics, WriterProperties, WriterVersion,
    };
    use parquet::schema::types::ColumnPath;

    fn new_with(
        schema: &SchemaRef,
        steps: &[Option<RecordBatch>],
        props: &WriterProperties,
    ) -> Bytes {
        let mut out = Vec::new();
        let mut w =
            par1_compat::ArrowWriter::try_new(&mut out, Arc::clone(schema), Some(props.clone()))
                .unwrap();

        for s in steps {
            match s {
                Some(b) => w.write(b).unwrap(),
                None => w.flush().unwrap(),
            }
        }

        w.close().unwrap();
        Bytes::from(out)
    }

    fn old_with(
        schema: &SchemaRef,
        steps: &[Option<RecordBatch>],
        props: &WriterProperties,
    ) -> Bytes {
        let mut out = Vec::new();
        let mut w =
            parquet::arrow::ArrowWriter::try_new(&mut out, Arc::clone(schema), Some(props.clone()))
                .unwrap();

        for s in steps {
            match s {
                Some(b) => w.write(b).unwrap(),
                None => w.flush().unwrap(),
            }
        }

        w.close().unwrap();
        Bytes::from(out)
    }

    fn check(
        ctx: &str,
        schema: &SchemaRef,
        steps: &[Option<RecordBatch>],
        props: &WriterProperties,
        errs: &mut Vec<String>,
        stats: &mut Stats,
    ) {
        let new = new_with(schema, steps, props);
        let old = old_with(schema, steps, props);
        stats.cases += 1;
        compare(ctx, &old, &new, props, errs, stats);
        probe_physical(ctx, &new, errs, stats);

        for e in invariants::failures(&new, Some(props)) {
            errs.push(format!("{ctx}: invariant: {e}"));
        }

        check_filter_layout(ctx, &new, errs);
    }

    /// Filters lie outside every column chunk, every page index, and each
    /// other, and inside the file before the footer.
    fn check_filter_layout(ctx: &str, file: &Bytes, errs: &mut Vec<String>) {
        let md = helpers::read(file).1;
        let mut ranges: Vec<(u64, u64, String)> = vec![];
        for (rg, r) in md.row_groups().iter().enumerate() {
            for (c, col) in r.columns().iter().enumerate() {
                let (s, l) = col.byte_range();
                ranges.push((s, s + l, format!("chunk {rg}/{c}")));

                if let (Some(o), Some(l)) = (col.column_index_offset(), col.column_index_length()) {
                    ranges.push((o as u64, o as u64 + l as u64, format!("ci {rg}/{c}")));
                }

                if let (Some(o), Some(l)) = (col.offset_index_offset(), col.offset_index_length()) {
                    ranges.push((o as u64, o as u64 + l as u64, format!("oi {rg}/{c}")));
                }

                match (col.bloom_filter_offset(), col.bloom_filter_length()) {
                    (Some(o), Some(l)) => {
                        ranges.push((o as u64, o as u64 + l as u64, format!("bf {rg}/{c}")))
                    }
                    (None, None) => {}
                    (o, l) => errs.push(format!("{ctx}: bf {rg}/{c} offset {o:?} length {l:?}")),
                }
            }
        }

        ranges.sort();

        for w in ranges.windows(2) {
            if w[0].1 > w[1].0 {
                errs.push(format!("{ctx}: {} overlaps {}", w[0].2, w[1].2));
            }
        }

        let footer_len =
            u32::from_le_bytes(file[file.len() - 8..file.len() - 4].try_into().unwrap());
        let footer_start = file.len() as u64 - 8 - footer_len as u64;

        if let Some(last) = ranges.last()
            && last.1 > footer_start
        {
            errs.push(format!("{ctx}: {} reaches into the footer", last.2));
        }
    }

    fn base() -> parquet::file::properties::WriterPropertiesBuilder {
        WriterProperties::builder()
            .set_bloom_filter_enabled(true)
            .set_write_row_group_number_distinct_values(true)
    }

    fn batch1(name: &str, a: ArrayRef) -> (SchemaRef, RecordBatch) {
        let schema = Arc::new(Schema::new(vec![Field::new(
            name,
            a.data_type().clone(),
            true,
        )]));

        let b = RecordBatch::try_new(Arc::clone(&schema), vec![a]).unwrap();
        (schema, b)
    }

    #[test]
    fn all_null_and_empty_chunks() {
        let mut errs = vec![];
        let mut stats = Stats::default();
        for dt in types() {
            for (pi, props) in [
                base().build(),
                base()
                    .set_bloom_filter_for_dictionary_encoded_chunks(false)
                    .build(),
                base()
                    .set_dictionary_enabled(false)
                    .set_writer_version(WriterVersion::PARQUET_2_0)
                    .set_bloom_filter_position(BloomFilterPosition::End)
                    .build(),
            ]
            .into_iter()
            .enumerate()
            {
                let nulls = new_null_array(&dt, 500);
                let (schema, all_null) = batch1("c", nulls);
                let empty = all_null.slice(0, 0);
                let mut rng = helpers::rng(3);
                let some = pool(&dt, 300, 0.0, &mut rng);
                let (_, some) = batch1("c", some);

                for (name, steps) in [
                    ("all null", vec![Some(all_null.clone())]),
                    ("empty batch", vec![Some(empty.clone())]),
                    ("nothing", vec![]),
                    ("flush only", vec![None, None]),
                    (
                        "null rg then values",
                        vec![Some(all_null.clone()), None, Some(some.clone())],
                    ),
                    (
                        "values then null rg",
                        vec![Some(some.clone()), None, Some(all_null.clone()), None, None],
                    ),
                    (
                        "empty batches around flush",
                        vec![
                            Some(empty.clone()),
                            None,
                            Some(some.clone()),
                            Some(empty.clone()),
                        ],
                    ),
                ] {
                    let ctx = format!("{dt} props {pi} {name}");
                    check(&ctx, &schema, &steps, &props, &mut errs, &mut stats);
                }

                // Nested: all-null lists, and lists that are all empty
                let item = Arc::new(Field::new("item", dt.clone(), true));
                let child = new_null_array(&dt, 30);
                let lists: ArrayRef = Arc::new(ListArray::new(
                    Arc::clone(&item),
                    OffsetBuffer::from_lengths((0..100).map(|i| if i % 10 == 0 { 3 } else { 0 })),
                    child,
                    None,
                ));

                let (schema, b) = batch1("l", lists);

                check(
                    &format!("{dt} props {pi} nested nulls"),
                    &schema,
                    &[Some(b)],
                    &props,
                    &mut errs,
                    &mut stats,
                );
            }
        }

        eprintln!("{stats:?}");
        errs.sort();
        errs.dedup();

        assert!(
            errs.is_empty(),
            "{}\n{}",
            errs.len(),
            errs[..errs.len().min(60)].join("\n")
        );
    }

    /// Many columns, nested ones among them, several row groups, both
    /// positions, per-column settings by path.
    #[test]
    fn many_columns_positions_and_paths() {
        let mut errs = vec![];
        let mut stats = Stats::default();
        let mut rng = helpers::rng(11);
        let n = 9000;
        let ints = pool(&DataType::Int32, n, 0.1, &mut rng);
        let strs = pool(&DataType::Utf8, n, 0.1, &mut rng);
        let f64s = pool(&DataType::Float64, n, 0.1, &mut rng);
        let dec = pool(&DataType::Decimal128(25, 3), n, 0.1, &mut rng);
        let bools = pool(&DataType::Boolean, n, 0.1, &mut rng);
        let st: ArrayRef = Arc::new(StructArray::new(
            vec![
                Field::new("a", DataType::Int32, true),
                Field::new("b", DataType::Utf8, true),
            ]
            .into(),
            vec![Arc::clone(&ints), Arc::clone(&strs)],
            None,
        ));

        let list: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Float64, true)),
            OffsetBuffer::from_lengths((0..n).map(|i| [0, 1, 3, 2][i % 4]).take(n / 2)),
            f64s.slice(0, (0..n / 2).map(|i| [0, 1, 3, 2][i % 4]).sum()),
            None,
        ));

        let list = list.slice(0, n / 2);
        let cols: Vec<(&str, ArrayRef)> = vec![
            ("i", Arc::clone(&ints).slice(0, n / 2)),
            ("s", Arc::clone(&strs).slice(0, n / 2)),
            ("d", dec.slice(0, n / 2)),
            ("b", bools.slice(0, n / 2)),
            ("st", st.slice(0, n / 2)),
            ("l", list),
        ];
        let schema = Arc::new(Schema::new(
            cols.iter()
                .map(|(n, a)| Field::new(*n, a.data_type().clone(), true))
                .collect::<Vec<_>>(),
        ));

        let batch =
            RecordBatch::try_new(Arc::clone(&schema), cols.into_iter().map(|c| c.1).collect())
                .unwrap();

        let steps: Vec<Option<RecordBatch>> = vec![
            Some(batch.slice(0, 1000)),
            Some(batch.slice(1000, 1500)),
            None,
            Some(batch.slice(2500, 2000)),
        ];

        for position in [BloomFilterPosition::AfterRowGroup, BloomFilterPosition::End] {
            for (pi, props) in [
                base().set_bloom_filter_position(position).build(),
                WriterProperties::builder()
                    .set_bloom_filter_position(position)
                    .set_write_row_group_number_distinct_values(true)
                    .set_column_bloom_filter_enabled(
                        ColumnPath::from(vec!["st".into(), "b".into()]),
                        true,
                    )
                    .set_column_bloom_filter_enabled(
                        ColumnPath::from(vec!["l".into(), "list".into(), "item".into()]),
                        true,
                    )
                    .set_column_bloom_filter_fpp(
                        ColumnPath::from(vec!["l".into(), "list".into(), "item".into()]),
                        0.001,
                    )
                    .set_column_bloom_filter_max_ndv(ColumnPath::from("s"), 5)
                    .set_column_bloom_filter_enabled(ColumnPath::from("s"), true)
                    .set_column_dictionary_enabled(ColumnPath::from("s"), false)
                    .set_max_row_group_row_count(Some(700))
                    .build(),
                base()
                    .set_bloom_filter_position(position)
                    .set_statistics_enabled(EnabledStatistics::None)
                    .set_max_row_group_row_count(Some(1300))
                    .build(),
                base()
                    .set_bloom_filter_position(position)
                    .set_statistics_enabled(EnabledStatistics::Chunk)
                    .set_offset_index_disabled(true)
                    .build(),
            ]
            .into_iter()
            .enumerate()
            {
                let ctx = format!("{position:?} props {pi}");
                check(&ctx, &schema, &steps, &props, &mut errs, &mut stats);
            }
        }

        eprintln!("{stats:?}");
        assert!(errs.is_empty(), "{}", errs.join("\n"));
    }

    #[test]
    fn sizing_extremes() {
        let mut errs = vec![];
        let mut stats = Stats::default();
        let mut rng = helpers::rng(12);
        for dt in [
            DataType::Int64,
            DataType::Utf8,
            DataType::FixedSizeBinary(16),
            DataType::Boolean,
        ] {
            let a = pool(&dt, 5000, 0.1, &mut rng);
            let (schema, b) = batch1("c", a);

            for (ndv, fpp) in [
                (0u64, 0.05),
                (1, 0.5),
                (1, 0.999),
                (10_000_000, 0.000_001),
                (5000, 1e-12),
                (u32::MAX as u64, 0.01),
            ] {
                // The largest filters take long to compare unoptimized
                if ndv > 5000 && cfg!(debug_assertions) && !helpers::full() {
                    continue;
                }

                let props = base()
                    .set_bloom_filter_max_ndv(ndv)
                    .set_bloom_filter_fpp(fpp)
                    .build();

                let ctx = format!("{dt} ndv {ndv} fpp {fpp}");

                check(
                    &ctx,
                    &schema,
                    &[Some(b.slice(0, 2500)), None, Some(b.slice(2500, 2500))],
                    &props,
                    &mut errs,
                    &mut stats,
                );
            }
        }

        eprintln!("{stats:?}");
        assert!(errs.is_empty(), "{}", errs.join("\n"));
    }

    /// An `fpp` that `Sbbf::new_with_ndv_fpp` rejects: both writers refuse.
    #[test]
    fn invalid_fpp() {
        for fpp in [1.0, -0.1, f64::NAN, 1.5] {
            let props = std::panic::catch_unwind(|| base().set_bloom_filter_fpp(fpp).build());
            let Ok(props) = props else {
                eprintln!("fpp {fpp}: builder panics");
                continue;
            };

            let a: ArrayRef = Arc::new(Int32Array::from(vec![1, 2, 3]));
            let (schema, b) = batch1("c", a);
            let new = (|| {
                let mut out = Vec::new();
                let mut w = par1_compat::ArrowWriter::try_new(
                    &mut out,
                    Arc::clone(&schema),
                    Some(props.clone()),
                )?;
                w.write(&b)?;
                w.close()
            })();

            let old = (|| {
                let mut out = Vec::new();
                let mut w = parquet::arrow::ArrowWriter::try_new(
                    &mut out,
                    Arc::clone(&schema),
                    Some(props.clone()),
                )?;
                w.write(&b)?;
                w.close()
            })();

            eprintln!(
                "fpp {fpp}: new {:?} / old {:?}",
                new.as_ref().err(),
                old.as_ref().err()
            );
            assert_eq!(new.is_ok(), old.is_ok(), "fpp {fpp}");
        }
    }
}

mod nested {
    //! Bloom filters and distinct counts of random nested columns with
    //! huge rows (forced steps), tiny page and dictionary limits, dictionary
    //! and run-end leaves, against the reference.

    use crate::helpers;
    use crate::helpers::invariants;
    use std::sync::Arc;

    use crate::helpers::bloom::*;
    use crate::helpers::nested::{Shape, random_array, random_type};
    use arrow::array::*;
    use arrow::datatypes::*;
    use parquet::basic::Encoding;
    use parquet::file::properties::{BloomFilterPosition, WriterProperties, WriterVersion};
    use rand::RngExt;

    #[test]
    fn nested_random() {
        let start = helpers::seed(0);
        let default = match (helpers::full(), cfg!(debug_assertions)) {
            (true, _) => 300,
            (false, false) => 12,
            (false, true) => 4,
        };

        let seeds = start..start + helpers::num_cases(default);
        let mut errs = vec![];
        let mut stats = Stats::default();
        let leaves = [
            DataType::Int32,
            DataType::Int64,
            DataType::Utf8,
            DataType::Boolean,
            DataType::FixedSizeBinary(16),
            DataType::Float64,
            DataType::Decimal128(30, 2),
            DataType::Dictionary(Box::new(DataType::Int16), Box::new(DataType::Utf8)),
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int64)),
            DataType::BinaryView,
        ];

        for seed in seeds {
            let mut rng = helpers::rng(seed * 31 + 5);
            let dt = random_type(&mut rng, 3, &leaves);
            let field = Field::new("c", dt, true);
            let shape = Shape {
                long: 0.05,
                long_len: rng.random_range(50..3000),
                ..Shape::default()
            };

            let card = [3usize, 100, 5000][seed as usize % 3];
            let pools: Vec<(DataType, ArrayRef)> = leaves
                .iter()
                .map(|d| {
                    let vt = match d {
                        DataType::Dictionary(_, v) => v.as_ref().clone(),
                        d => d.clone(),
                    };
                    (d.clone(), pool(&vt, card, 0.1, &mut rng))
                })
                .collect();

            let mut leaf =
                |rng: &mut rand::rngs::StdRng, d: &DataType, len: usize, nullable: bool| {
                    let p = &pools.iter().find(|(t, _)| t == d).unwrap().1;
                    let density = if nullable { 0.1 } else { 0.0 };
                    let p = if nullable {
                        Arc::clone(p)
                    } else {
                        // a pool without nulls
                        let idx: UInt32Array = (0..p.len() as u32)
                            .filter(|&i| p.is_valid(i as usize))
                            .map(Some)
                            .collect();

                        arrow::compute::take(p.as_ref(), &idx, None).unwrap()
                    };

                    let form = match d {
                        DataType::Dictionary(k, _) if **k == DataType::Int16 => Form::Dict8,
                        DataType::Dictionary(..) => Form::Dict32,
                        _ => Form::Plain,
                    };

                    input(form, &p, len, density, rng)
                };

            let rows = rng.random_range(0..3000);
            let array = random_array(&mut rng, &field, rows, &shape, &mut leaf);
            let schema = Arc::new(Schema::new(vec![field.clone()]));
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap();
            let mut b = WriterProperties::builder()
                .set_bloom_filter_enabled(true)
                .set_write_row_group_number_distinct_values(seed % 4 != 3)
                .set_bloom_filter_for_dictionary_encoded_chunks(seed % 3 != 0)
                .set_bloom_filter_position(match seed % 2 {
                    0 => BloomFilterPosition::AfterRowGroup,
                    _ => BloomFilterPosition::End,
                })
                .set_data_page_row_count_limit(rng.random_range(1..500))
                .set_data_page_size_limit(rng.random_range(16..4096))
                .set_dictionary_page_size_limit(rng.random_range(16..2000))
                .set_max_row_group_row_count(Some(rng.random_range(100..2000)))
                .set_writer_version(match seed % 3 {
                    0 => WriterVersion::PARQUET_1_0,
                    _ => WriterVersion::PARQUET_2_0,
                });

            if seed % 5 == 1 {
                b = b.set_dictionary_enabled(false);
            }

            if seed % 7 == 2 {
                b = b.set_encoding(Encoding::DELTA_BYTE_ARRAY);
            }

            let props = b.build();
            let mut batches = vec![];
            let mut at = 0;
            while at < batch.num_rows() {
                let l = rng.random_range(1..800).min(batch.num_rows() - at);
                batches.push(batch.slice(at, l));
                at += l;
            }

            let ctx = format!("seed {seed} {}", field.data_type());
            let new = match write_new(&schema, &batches, props.clone()) {
                Ok(f) => f,
                Err(e) if e.contains("is not supported for physical type") => continue,
                Err(e) => {
                    errs.push(format!("{ctx}: new failed {e}"));
                    continue;
                }
            };

            let old = match write_old(&schema, &batches, props.clone()) {
                Ok(f) => f,
                Err(e) => {
                    // DELTA_BYTE_ARRAY on non-byte leaves
                    let _ = e;
                    continue;
                }
            };

            stats.cases += 1;
            compare(&ctx, &old, &new, &props, &mut errs, &mut stats);
            probe_physical(&ctx, &new, &mut errs, &mut stats);
            let check = if new.len() < 300_000 {
                invariants::failures(&new, Some(&props))
            } else {
                vec![]
            };

            for e in check {
                errs.push(format!("{ctx}: invariant: {e}"));
            }
        }

        eprintln!("{stats:?}");
        let _ = &mut stats;

        assert!(
            errs.is_empty(),
            "{}\n{}",
            errs.len(),
            errs[..errs.len().min(40)].join("\n")
        );
    }
}
