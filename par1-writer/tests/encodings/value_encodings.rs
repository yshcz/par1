//! The value encodings other than PLAIN and the dictionary, selected by the
//! properties or by default under Data Page v2: for every type family and
//! every encoding `parquet`'s writer accepts for it, flat and nested,
//! required and nullable, both writer versions, with and without a codec,
//! and the dictionary disabled, kept, abandoned and falling back. Each file
//! is checked against its invariants and against the reference: data,
//! levels, statistics, encodings and page encoding stats, and the values of
//! its pages byte for byte where both writers write one page per chunk.
//!
//! The full matrix runs with `PAR1_FULL_TESTS=1`; by default, each type family
//! runs a rotating subset of the combinations.

use crate::helpers;
use crate::helpers::invariants;

use std::sync::Arc;

use arrow::array::*;
use arrow::buffer::{NullBuffer, OffsetBuffer};
use arrow::datatypes::*;
use bytes::Bytes;
use helpers::flba::drawn_ids;
use helpers::{Scenario, array_of, full, read_full_metadata, rng, schema_of, write_new, write_old};
use invariants::raw;
use invariants::reference::{compare_with_reference, not_info, try_write_new};
use parquet::basic::{Compression, Encoding, PageType, Type as PhysicalType};
use parquet::errors::ParquetError;
use parquet::file::metadata::ColumnChunkMetaData;
use parquet::file::properties::{
    DeltaBinaryPackedEncoderOptions, WriterProperties, WriterPropertiesBuilder, WriterVersion,
};
use rand::RngExt;
use rand::rngs::StdRng;

/// The Arrow types of each family of physical types, and the explicit
/// encodings `parquet`'s writer accepts for the family.
fn families() -> Vec<(&'static str, Vec<DataType>, Vec<Encoding>)> {
    use DataType::*;
    use Encoding::*;

    vec![
        ("boolean", vec![Boolean], vec![PLAIN, RLE]),
        (
            "int32",
            vec![Int32, Int8, UInt16, UInt32, Date32, Decimal32(9, 2)],
            vec![PLAIN, DELTA_BINARY_PACKED, BYTE_STREAM_SPLIT],
        ),
        (
            "int64",
            vec![
                Int64,
                UInt64,
                Timestamp(TimeUnit::Microsecond, None),
                Decimal64(18, 3),
            ],
            vec![PLAIN, DELTA_BINARY_PACKED, BYTE_STREAM_SPLIT],
        ),
        (
            "float",
            vec![Float32, Float64],
            vec![PLAIN, BYTE_STREAM_SPLIT],
        ),
        (
            "bytes",
            vec![Utf8, LargeBinary, Utf8View, BinaryView],
            vec![PLAIN, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY],
        ),
        (
            "flba",
            vec![
                FixedSizeBinary(16),
                FixedSizeBinary(3),
                Decimal128(30, 0),
                Decimal256(39, 3),
                Float16,
                Interval(IntervalUnit::DayTime),
            ],
            vec![PLAIN, DELTA_BYTE_ARRAY, BYTE_STREAM_SPLIT],
        ),
    ]
}

const SCENARIOS: [Scenario; 5] = [
    Scenario::Kept,
    Scenario::Abandoned,
    Scenario::Fallback,
    Scenario::Disabled,
    Scenario::SinglePage,
];

/// The ids and properties of `scenario`, the single page one with no
/// encoding of its own.
fn scenario_input(
    scenario: Scenario,
    nullable: bool,
    rng: &mut StdRng,
) -> (Vec<Option<u64>>, WriterPropertiesBuilder) {
    let (ids, props) = scenario.input(nullable, rng);
    let mut b = WriterProperties::builder()
        .set_dictionary_enabled(props.dictionary_enabled(&"c".into()))
        .set_dictionary_page_size_limit(props.dictionary_page_size_limit())
        .set_data_page_row_count_limit(props.data_page_row_count_limit());

    if scenario == Scenario::SinglePage {
        b = b.set_data_page_row_count_limit(usize::MAX);
    }

    (ids, b)
}

/// `values` as the items of lists of 0 to 3 items, some of them null.
fn listed(values: ArrayRef, rng: &mut StdRng) -> ArrayRef {
    let mut offsets = vec![0i32];
    let mut valid = vec![];
    let n = values.len() as i32;

    while *offsets.last().unwrap() < n {
        let last = *offsets.last().unwrap();
        let is_null = rng.random_bool(0.1);
        let len = if is_null { 0 } else { rng.random_range(0..4) };
        offsets.push((last + len).min(n));
        valid.push(!is_null);
    }

    let field = Arc::new(Field::new_list_field(
        values.data_type().clone(),
        values.null_count() > 0,
    ));

    Arc::new(ListArray::new(
        field,
        OffsetBuffer::new(offsets.into()),
        values,
        Some(NullBuffer::from(valid)),
    ))
}

/// A one-column schema and batch of `data_type`, nested in a list if
/// `nested`.
fn input(
    data_type: &DataType,
    ids: &[Option<u64>],
    nested: bool,
    nullable: bool,
    rng: &mut StdRng,
) -> (SchemaRef, Vec<RecordBatch>) {
    let mut column = array_of(data_type, ids);

    if nested {
        column = listed(column, rng);
    }

    let schema = schema_of(column.data_type(), nullable || nested);
    let batch = RecordBatch::try_new(Arc::clone(&schema), vec![column]).unwrap();

    // Uneven batches, so that pages and steps span them
    let batches = helpers::split_lens(&batch, &[1, 999, 4096, 3]);
    (schema, batches)
}

/// The encoding of the pages without the dictionary that `props` select.
fn fallback(physical: PhysicalType, props: &WriterProperties) -> Encoding {
    let schema = parquet::schema::types::Type::primitive_type_builder("c", physical)
        .with_length(4)
        .build()
        .unwrap();

    let root = parquet::schema::types::Type::group_type_builder("m")
        .with_fields(vec![Arc::new(schema)])
        .build()
        .unwrap();

    let descr = parquet::schema::types::SchemaDescriptor::new(Arc::new(root));
    invariants::fallback_encoding(&descr.column(0), props)
}

fn sorted_encodings(c: &ColumnChunkMetaData) -> Vec<Encoding> {
    let mut e: Vec<Encoding> = c.encodings().collect();
    e.sort_by_key(|e| *e as i32);
    e.dedup();
    e
}

/// The page types and encodings of a chunk in file order, with counts if
/// `counts`.
fn page_encodings(c: &ColumnChunkMetaData, counts: bool) -> Vec<(PageType, Encoding, i32)> {
    let stats = c.page_encoding_stats().unwrap();
    let mut out: Vec<(PageType, Encoding, i32)> = vec![];
    for s in stats {
        let count = if counts { s.count } else { 0 };
        match out.last_mut() {
            Some(l) if !counts && (l.0, l.1) == (s.page_type, s.encoding) => {}
            _ => out.push((s.page_type, s.encoding, count)),
        }
    }

    out
}

/// The values of each data page of the first chunk of `file`, without the
/// levels, if it has no dictionary page.
fn page_values(file: &Bytes) -> Option<Vec<Vec<u8>>> {
    let metadata = read_full_metadata(file);
    let column = metadata.row_group(0).column(0);

    if column.compression() != Compression::UNCOMPRESSED {
        return None;
    }

    let (max_def, max_rep) = {
        let d = column.column_descr();
        (d.max_def_level(), d.max_rep_level())
    };

    let pages = raw::chunk_pages(file, column).unwrap();
    let mut out = vec![];
    for p in pages {
        if p.page_type == raw::DICTIONARY_PAGE {
            return None;
        }

        let body = &p.body[..];
        let values = match p.v2 {
            Some(v2) => &body[(v2.def_len + v2.rep_len) as usize..],
            None => {
                let mut at = 0;
                for present in [max_rep > 0, max_def > 0] {
                    if present {
                        let len = u32::from_le_bytes(body[at..at + 4].try_into().unwrap());
                        at += 4 + len as usize;
                    }
                }

                &body[at..]
            }
        };

        out.push(values.to_vec());
    }

    Some(out)
}

/// The failures of one case, and how many pages it compared byte for byte.
#[expect(clippy::too_many_arguments, reason = "the dimensions of the matrix")]
fn run(
    data_type: &DataType,
    encoding: Option<Encoding>,
    scenario: Scenario,
    nested: bool,
    nullable: bool,
    version: WriterVersion,
    codec: Compression,
    rng: &mut StdRng,
) -> (Vec<String>, usize) {
    let mut identical = 0;
    let ctx = format!(
        "{data_type} {encoding:?} {scenario:?} nested={nested} nullable={nullable} {version:?} {codec}"
    );

    let (ids, mut b) = scenario_input(scenario, nullable, rng);
    b = b.set_writer_version(version).set_compression(codec);

    if let Some(e) = encoding {
        b = b.set_encoding(e);
    }

    let props = b.build();
    let (schema, batches) = input(data_type, &ids, nested, nullable, rng);
    let mut errs: Vec<String> = not_info(&compare_with_reference(&schema, &batches, &props))
        .into_iter()
        .map(|e| format!("{ctx}: {e}"))
        .collect();

    let new = write_new(&schema, &batches, Some(props.clone()));
    let old = write_old(&schema, &batches, Some(props.clone()));
    let (mn, mo) = (read_full_metadata(&new), read_full_metadata(&old));
    let physical = mn.file_metadata().schema_descr().column(0).physical_type();
    let fallback = fallback(physical, &props);
    let levels = nullable || nested;

    for rg in 0..mn.num_row_groups().min(mo.num_row_groups()) {
        let (cn, co) = (mn.row_group(rg).column(0), mo.row_group(rg).column(0));

        for (who, c) in [("new", cn), ("old", co)] {
            let pages = page_encodings(c, false);
            let mut want: Vec<Encoding> = pages.iter().map(|p| p.1).collect();

            if levels {
                want.push(Encoding::RLE);
            }

            want.sort_by_key(|e| *e as i32);
            want.dedup();

            if sorted_encodings(c) != want {
                errs.push(format!(
                    "{ctx}: rg {rg} {who} encodings {:?}, pages {pages:?}",
                    sorted_encodings(c)
                ));
            }

            let other: Vec<Encoding> = pages
                .iter()
                .filter(|p| p.0 != PageType::DICTIONARY_PAGE && p.1 != Encoding::RLE_DICTIONARY)
                .map(|p| p.1)
                .collect();

            if other.iter().any(|e| *e != fallback) {
                errs.push(format!(
                    "{ctx}: rg {rg} {who} pages {pages:?}, not {fallback}"
                ));
            }
        }

        // Flat chunks of these scenarios have the same pages in both
        // writers; nested ones may end pages at other rows
        let same_pages = matches!(
            scenario,
            Scenario::Kept | Scenario::Disabled | Scenario::SinglePage
        );

        let counts = same_pages && !nested;

        if same_pages && page_encodings(cn, counts) != page_encodings(co, counts) {
            errs.push(format!(
                "{ctx}: rg {rg} page encodings {:?} vs {:?}",
                page_encodings(cn, counts),
                page_encodings(co, counts)
            ));
        }
    }

    if scenario == Scenario::SinglePage {
        match (page_values(&new), page_values(&old)) {
            (Some(n), Some(o)) if n.len() == 1 && o.len() == 1 => {
                identical += 1;
                if n != o {
                    errs.push(format!(
                        "{ctx}: page values differ: {} vs {} bytes",
                        n[0].len(),
                        o[0].len()
                    ));
                }
            }
            (Some(n), Some(o)) if codec == Compression::UNCOMPRESSED => {
                errs.push(format!("{ctx}: {} vs {} pages", n.len(), o.len()));
            }
            _ => {}
        }
    }

    (errs, identical)
}

/// The cases of one family; by default every case of the first type and a
/// rotating subset of those of the others.
fn run_family(index: usize) {
    let (name, types, encodings) = &families()[index];
    let mut rng = rng(index as u64 + 1);
    let mut failures = vec![];
    let mut cases = 0;
    let mut identical = 0;
    let mut i = 0usize;
    let versions = [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0];

    for (t, data_type) in types.iter().enumerate() {
        for encoding in std::iter::once(None).chain(encodings.iter().copied().map(Some)) {
            for scenario in SCENARIOS {
                for nested in [false, true] {
                    for nullable in [false, true] {
                        for version in versions {
                            for codec in [Compression::UNCOMPRESSED, Compression::SNAPPY] {
                                i += 1;
                                let single = scenario == Scenario::SinglePage
                                    && codec == Compression::UNCOMPRESSED;
                                if !full() && t > 0 && !single && i % 5 != t % 5 {
                                    continue;
                                }
                                if !full() && t == 0 && !single && i.is_multiple_of(2) {
                                    continue;
                                }
                                cases += 1;
                                let (errs, pages) = run(
                                    data_type, encoding, scenario, nested, nullable, version,
                                    codec, &mut rng,
                                );
                                failures.extend(errs);
                                identical += pages;
                            }
                        }
                    }
                }
            }
        }
    }

    for f in failures.iter().take(20) {
        eprintln!("{f}");
    }

    assert!(
        failures.is_empty(),
        "{name}: {} failures in {cases} cases",
        failures.len()
    );

    // Every type, encoding, nesting, nullability and version
    let combinations = types.len() * (encodings.len() + 1) * 8;
    assert_eq!(identical, combinations, "{name}: pages compared");
}

#[test]
fn boolean_encodings_match_the_reference() {
    run_family(0);
}

#[test]
fn int32_encodings_match_the_reference() {
    run_family(1);
}

#[test]
fn int64_encodings_match_the_reference() {
    run_family(2);
}

#[test]
fn float_encodings_match_the_reference() {
    run_family(3);
}

#[test]
fn byte_array_encodings_match_the_reference() {
    run_family(4);
}

#[test]
fn fixed_len_encodings_match_the_reference() {
    run_family(5);
}

/// What the reference does with a batch of `schema` under `props`.
fn reference_outcome(schema: &SchemaRef, props: WriterProperties) -> Result<(), String> {
    let column = array_of(schema.field(0).data_type(), &[Some(1), None, Some(2)]);
    let batch = RecordBatch::try_new(Arc::clone(schema), vec![column]).unwrap();
    let schema = Arc::clone(schema);
    let run = std::panic::AssertUnwindSafe(move || {
        let mut w = parquet::arrow::ArrowWriter::try_new(Vec::new(), schema, Some(props))
            .map_err(|e| e.to_string())?;
        w.write(&batch).map_err(|e| e.to_string())?;
        w.close().map(drop).map_err(|e| e.to_string())
    });

    // `parquet`'s column writers unwrap the error of an encoding they reject
    std::panic::catch_unwind(run).unwrap_or_else(|p| {
        Err(p
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(|| "panic".to_string()))
    })
}

/// Every encoding the reference rejects for a type is rejected when the
/// writer is created, with the reference's error, which the reference
/// itself unwraps when it creates a column writer.
#[test]
fn rejected_encodings_match_the_reference() {
    use Encoding::*;
    #[expect(deprecated, reason = "BIT_PACKED is among the rejected")]
    let all = [
        PLAIN,
        RLE,
        BIT_PACKED,
        DELTA_BINARY_PACKED,
        DELTA_LENGTH_BYTE_ARRAY,
        DELTA_BYTE_ARRAY,
        BYTE_STREAM_SPLIT,
        ALP,
    ];
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let mut rejected = 0;
    for (_, types, accepted) in families() {
        for data_type in &types {
            let schema = schema_of(data_type, true);

            for encoding in all {
                for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
                    let props = WriterProperties::builder()
                        .set_encoding(encoding)
                        .set_writer_version(version)
                        .build();

                    let old = reference_outcome(&schema, props.clone());
                    let new = par1_compat::ArrowWriter::try_new(
                        Vec::new(),
                        Arc::clone(&schema),
                        Some(props),
                    )
                    .err();

                    let ctx = format!("{data_type} {encoding}");

                    match (old, new) {
                        (Ok(()), None) => assert!(accepted.contains(&encoding), "{ctx}"),
                        // Not implemented here
                        (Ok(()), Some(ParquetError::NYI(e))) => {
                            assert_eq!(encoding, ALP, "{ctx}: {e}");
                        }
                        (Err(o), Some(n)) => {
                            assert!(!accepted.contains(&encoding), "{ctx}");
                            let debug = format!("{n:?}");
                            assert!(
                                o == n.to_string() || o.contains(&debug),
                                "{ctx}: {o} vs {n}"
                            );
                            rejected += 1;
                        }
                        (o, n) => panic!("{ctx}: reference {o:?}, new {n:?}"),
                    }
                }
            }
        }
    }

    std::panic::set_hook(hook);
    assert!(rejected > 50, "{rejected}");
}

/// The options of `DELTA_BINARY_PACKED` set the layout of integers and of
/// the lengths of fixed-length byte arrays, and not of byte arrays, as in
/// the reference.
#[test]
fn delta_options_apply_as_in_the_reference() {
    let mut rng = rng(9);
    let options = DeltaBinaryPackedEncoderOptions::try_new(256, 8).unwrap();

    for data_type in [
        DataType::Int32,
        DataType::Int64,
        DataType::Utf8,
        DataType::FixedSizeBinary(5),
    ] {
        let encoding = match data_type {
            DataType::Int32 | DataType::Int64 => Encoding::DELTA_BINARY_PACKED,
            _ => Encoding::DELTA_BYTE_ARRAY,
        };

        for nullable in [false, true] {
            let ids = drawn_ids(5000, if nullable { 0.2 } else { 0.0 }, 300, &mut rng);
            let (schema, batches) = input(&data_type, &ids, false, nullable, &mut rng);
            let props = WriterProperties::builder()
                .set_dictionary_enabled(false)
                .set_data_page_row_count_limit(usize::MAX)
                .set_writer_version(WriterVersion::PARQUET_2_0)
                .set_encoding(encoding)
                .set_delta_binary_packed_encoder_options(options)
                .build();

            let errs = compare_with_reference(&schema, &batches, &props);
            assert!(not_info(&errs).is_empty(), "{data_type}: {errs:?}");
            let new = try_write_new(&schema, &batches, props.clone()).unwrap();
            let old = write_old(&schema, &batches, Some(props));
            assert_eq!(page_values(&new), page_values(&old), "{data_type}");
        }
    }
}

/// `DELTA_BYTE_ARRAY` pages, and `DELTA_BINARY_PACKED` ones under a small
/// size limit, end where the running size estimate reaches the limit, so
/// that prefix-compressible values fill pages as in the reference.
#[test]
fn page_counts_follow_the_running_estimate() {
    let urls: Vec<Option<String>> = (0..60_000)
        .map(|i| Some(format!("https://example.com/some/long/shared/path/{i:08}")))
        .collect();

    let ints: Vec<Option<i64>> = (0..60_000)
        .map(|i| Some(1_700_000_000_000 + i * 7))
        .collect();

    let columns: Vec<(ArrayRef, usize)> = vec![
        (Arc::new(StringArray::from(urls)), 1 << 20),
        (Arc::new(Int64Array::from(ints)), 4096),
    ];

    for (array, limit) in columns {
        let schema = schema_of(array.data_type(), false);
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![array]).unwrap();
        let props = WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_writer_version(WriterVersion::PARQUET_2_0)
            .set_data_page_size_limit(limit)
            .set_data_page_row_count_limit(usize::MAX)
            .build();

        let batches = helpers::split_lens(&batch, &[777, 5000, 1]);
        let new = write_new(&schema, &batches, Some(props.clone()));
        let old = write_old(&schema, std::slice::from_ref(&batch), Some(props.clone()));
        let pages = |f: &Bytes| {
            let m = read_full_metadata(f);
            let c = m.row_group(0).column(0);
            page_encodings(c, true).iter().map(|p| p.2).sum::<i32>()
        };

        let (n, o) = (pages(&new), pages(&old));
        assert!(n.abs_diff(o) <= 1 + o as u32 / 10, "{n} vs {o} pages");

        assert_eq!(
            new,
            write_new(&schema, &[batch], Some(props)),
            "batch split"
        );
    }
}

/// Pages of one or a few short values, whose encodings copy values in
/// words past their end: every page fits the space reserved for it (checked
/// by the debug assertions of the page writer).
#[test]
fn tiny_pages_of_every_encoding() {
    let mut rng = rng(10);
    for (_, types, encodings) in families() {
        for data_type in &types {
            for encoding in &encodings {
                for codec in [Compression::UNCOMPRESSED, Compression::SNAPPY] {
                    for version in [WriterVersion::PARQUET_1_0, WriterVersion::PARQUET_2_0] {
                        let ids = drawn_ids(300, 0.3, 50, &mut rng);
                        let (schema, batches) = input(data_type, &ids, false, true, &mut rng);
                        let props = WriterProperties::builder()
                            .set_dictionary_enabled(false)
                            .set_encoding(*encoding)
                            .set_data_page_size_limit(7)
                            .set_compression(codec)
                            .set_writer_version(version)
                            .build();

                        let errs = compare_with_reference(&schema, &batches, &props);

                        assert!(
                            not_info(&errs).is_empty(),
                            "{data_type} {encoding}: {errs:?}"
                        );
                    }
                }
            }
        }
    }
}
