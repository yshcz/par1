//! Seeded differential tests for quirky and token-mutated Parquet Thrift
//! payloads (`FileMetaData`, `ColumnIndex`, `OffsetIndex`, `PageHeader`,
//! `BloomFilterHeader`) against `parquet` 60.2.0 and the thread-local
//! `Counting` allocator.
//!
//! Run locally with a larger budget or random seed, for example:
//! ```text
//! PAR1_SEED=random PAR1_CASES=50000 PAR1_THREADS=auto \
//!   cargo test --release -p par1-format --lib metadata::tests::decode::diff
//! ```

use parquet::basic as pq;
use parquet::file::metadata as pqm;
use parquet::file::page_index::column_index::ColumnIndexMetaData;
use parquet::file::page_index::index_reader::{
    decode_column_index as pq_decode_column_index, decode_offset_index as pq_decode_offset_index,
};

use super::malformed::allocation_bound;
use super::*;
use crate::bloom_filter::BloomFilterHeader;
use crate::metadata::tests::fixtures::{
    Rng as FixtureRng, assert_geo_stats_parity, compare_offset_index, decoded_min_max, footer_of,
    native_bytes, random_file,
};
use crate::page_header::{
    DataPageV1Header, DataPageV2Header, DictionaryPageHeader, PageHeaderOptions, PageKind,
    PageStatistics, decode_page_header, encode_data_page_v1_header, encode_data_page_v2_header,
    encode_dictionary_page_header,
};
use crate::statistics::Statistics;
use crate::thrift::diff::tree::{
    DiffRng, EmitPolicy, TEST_DEPTH, emit_struct_with_tokens, mutate_tokens, parse_struct_for_test,
    run_cases,
};
use crate::thrift::{Decoder, ElementType, FieldType, MAX_SKIP_DEPTH};
use crate::types::{Encoding, PhysicalType};

const PAST_FOOTER_FAILURES: &[u64] = &[
    // `parquet` 60.2.0 decoded `Set` as `List` on `ColumnIndex.null_counts`.
    0x6bff_357f_a132_f4da,
    // `parquet` 60.2.0 read `ColumnMetaData` field 17 (`I32`) as `GeospatialStatistics`.
    0x794e_4f20_654b_31dc,
    // `RowGroup` short-delta field ID overflow (`FieldIdOverflow` vs `skip_struct`).
    0x7c44_0529_0770_02d4,
    // `parquet` 60.2.0 casts negative `Statistics.distinct_count` (`i64`) via `as u64`.
    0x0787_4774_23f9_584c,
];
const PAST_HEADER_FAILURES: &[u64] = &[];

fn decode_pq_footer(footer: &[u8]) -> Option<pqm::ParquetMetaData> {
    let opts = pqm::ParquetMetaDataOptions::new().with_encoding_stats_as_mask(false);
    pqm::ParquetMetaDataReader::decode_metadata_with_options(footer, Some(&opts)).ok()
}

fn pq_physical(t: PhysicalType) -> pq::Type {
    match t {
        PhysicalType::BOOLEAN => pq::Type::BOOLEAN,
        PhysicalType::INT32 => pq::Type::INT32,
        PhysicalType::INT64 => pq::Type::INT64,
        PhysicalType::INT96 => pq::Type::INT96,
        PhysicalType::FLOAT => pq::Type::FLOAT,
        PhysicalType::DOUBLE => pq::Type::DOUBLE,
        PhysicalType::BYTE_ARRAY => pq::Type::BYTE_ARRAY,
        PhysicalType::FIXED_LEN_BYTE_ARRAY => pq::Type::FIXED_LEN_BYTE_ARRAY,
    }
}

#[derive(Clone, Copy)]
enum TestStruct {
    FileMetaData,
    SchemaElement,
    LogicalType,
    DecimalType,
    TimeType,
    TimeUnit,
    IntType,
    VariantType,
    GeometryType,
    GeographyType,
    RowGroup,
    SortingColumn,
    ColumnChunk,
    ColumnMetaData,
    Statistics,
    PageEncodingStats,
    SizeStatistics,
    GeospatialStatistics,
    BoundingBox,
    KeyValue,
    ColumnOrder,
    ColumnIndex,
    OffsetIndex,
    PageLocation,
    Empty,
}

#[derive(Clone, Copy)]
enum TestField {
    Bool,
    Scalar(FieldType),
    Struct(TestStruct),
    StructList(TestStruct),
}

fn expected_field(kind: TestStruct, id: i16) -> Option<TestField> {
    use FieldType as F;
    use TestField::*;
    use TestStruct as S;
    Some(match (kind, id) {
        (S::FileMetaData, 1) => Scalar(F::I32),
        (S::FileMetaData, 2) => StructList(S::SchemaElement),
        (S::FileMetaData, 3) => Scalar(F::I64),
        (S::FileMetaData, 4) => StructList(S::RowGroup),
        (S::FileMetaData, 5) => StructList(S::KeyValue),
        (S::FileMetaData, 6) => Scalar(F::Binary),
        (S::FileMetaData, 7) => StructList(S::ColumnOrder),
        (S::FileMetaData, 8) => Scalar(F::Struct),
        (S::FileMetaData, 9) => Scalar(F::Binary),

        (S::SchemaElement, 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9) => Scalar(F::I32),
        (S::SchemaElement, 4) => Scalar(F::Binary),
        (S::SchemaElement, 10) => Struct(S::LogicalType),

        (S::LogicalType, 1 | 2 | 3 | 4 | 6 | 11 | 12 | 13 | 14 | 15 | 19) => Struct(S::Empty),
        (S::LogicalType, 5) => Struct(S::DecimalType),
        (S::LogicalType, 7 | 8) => Struct(S::TimeType),
        (S::LogicalType, 10) => Struct(S::IntType),
        (S::LogicalType, 16) => Struct(S::VariantType),
        (S::LogicalType, 17) => Struct(S::GeometryType),
        (S::LogicalType, 18) => Struct(S::GeographyType),

        (S::DecimalType, 1 | 2) => Scalar(F::I32),
        (S::TimeType, 1) => Bool,
        (S::TimeType, 2) => Struct(S::TimeUnit),
        (S::TimeUnit, 1..=3) => Struct(S::Empty),
        (S::IntType, 1) => Scalar(F::Byte),
        (S::IntType, 2) => Bool,
        (S::VariantType, 1) => Scalar(F::Byte),
        (S::GeometryType, 1) => Scalar(F::Binary),
        (S::GeographyType, 1) => Scalar(F::Binary),
        (S::GeographyType, 2) => Scalar(F::I32),

        (S::RowGroup, 1) => StructList(S::ColumnChunk),
        (S::RowGroup, 2 | 3 | 5 | 6) => Scalar(F::I64),
        (S::RowGroup, 4) => StructList(S::SortingColumn),
        (S::RowGroup, 7) => Scalar(F::I16),

        (S::SortingColumn, 1) => Scalar(F::I32),
        (S::SortingColumn, 2 | 3) => Bool,

        (S::ColumnChunk, 1 | 9) => Scalar(F::Binary),
        (S::ColumnChunk, 2 | 4 | 6) => Scalar(F::I64),
        (S::ColumnChunk, 3) => Struct(S::ColumnMetaData),
        (S::ColumnChunk, 5 | 7) => Scalar(F::I32),
        (S::ColumnChunk, 8) => Scalar(F::Struct),

        (S::ColumnMetaData, 1 | 4 | 15) => Scalar(F::I32),
        (S::ColumnMetaData, 2 | 3) => Scalar(F::List),
        (S::ColumnMetaData, 5 | 6 | 7 | 9 | 10 | 11 | 14) => Scalar(F::I64),
        (S::ColumnMetaData, 8) => StructList(S::KeyValue),
        (S::ColumnMetaData, 12) => Struct(S::Statistics),
        (S::ColumnMetaData, 13) => StructList(S::PageEncodingStats),
        (S::ColumnMetaData, 16) => Struct(S::SizeStatistics),
        (S::ColumnMetaData, 17) => Struct(S::GeospatialStatistics),

        (S::Statistics, 1 | 2 | 5 | 6) => Scalar(F::Binary),
        (S::Statistics, 3 | 4 | 9) => Scalar(F::I64),
        (S::Statistics, 7 | 8) => Bool,

        (S::PageEncodingStats, 1..=3) => Scalar(F::I32),

        (S::SizeStatistics, 1) => Scalar(F::I64),
        (S::SizeStatistics, 2 | 3) => Scalar(F::List),

        (S::GeospatialStatistics, 1) => Struct(S::BoundingBox),
        (S::GeospatialStatistics, 2) => Scalar(F::List),
        (S::BoundingBox, 1..=8) => Scalar(F::Double),

        (S::KeyValue, 1 | 2) => Scalar(F::Binary),
        (S::ColumnOrder, 1) => Struct(S::Empty),

        (S::ColumnIndex, 1 | 2 | 3 | 5 | 6 | 7 | 8) => Scalar(F::List),
        (S::ColumnIndex, 4) => Scalar(F::I32),

        (S::OffsetIndex, 1) => StructList(S::PageLocation),
        (S::OffsetIndex, 2) => Scalar(F::List),
        (S::PageLocation, 1 | 3) => Scalar(F::I64),
        (S::PageLocation, 2) => Scalar(F::I32),

        _ => return None,
    })
}

/// Returns `true` when every known Parquet field ID in `bytes` carries the
/// wire `FieldType` declared in `parquet.thrift`.
///
/// `parquet` 60.2.0 (`thrift_struct!` and the manual metadata readers)
/// dispatches on `field_ident.id` without checking `field_ident.field_type`,
/// so mutated inputs can decode a `Set` (`0x0a`) as a `List` (`0x09`, e.g.
/// `ColumnIndex.null_counts`, seed `0x6bff357fa132f4da`) or desynchronize
/// struct framing (e.g. `ColumnMetaData` field 17 mutated to `I32`, seed
/// `0x794e4f20654b31dc`). Checking the wire types keeps value parity with
/// `parquet` 60.2.0 strict whenever inputs do not hit that reader gap.
fn wire_types_match(bytes: &[u8], kind: TestStruct) -> bool {
    let mut r = Decoder::new(bytes);
    check_struct_wire_types(&mut r, kind, 16)
}

fn check_struct_wire_types(r: &mut Decoder<'_>, kind: TestStruct, depth: u8) -> bool {
    let Some(depth) = depth.checked_sub(1) else {
        return false;
    };
    let mut last = 0i16;
    loop {
        let Ok(next) = r.next_field(&mut last) else {
            return false;
        };
        let Some(f) = next else {
            return true;
        };
        match expected_field(kind, f.id) {
            None => {
                if r.skip(f.ty).is_err() {
                    return false;
                }
            }
            Some(TestField::Bool) => {
                if !matches!(f.ty, FieldType::BooleanTrue | FieldType::BooleanFalse) {
                    return false;
                }
            }
            Some(TestField::Scalar(want)) => {
                if f.ty != want || r.skip(f.ty).is_err() {
                    return false;
                }
            }
            Some(TestField::Struct(child)) => {
                if f.ty != FieldType::Struct || !check_struct_wire_types(r, child, depth) {
                    return false;
                }
            }
            Some(TestField::StructList(child)) => {
                if f.ty != FieldType::List {
                    return false;
                }
                let Ok(h) = r.list_header() else {
                    return false;
                };
                if h.len > 0 && h.elem != ElementType::Struct {
                    return false;
                }
                for _ in 0..h.len {
                    if !check_struct_wire_types(r, child, depth) {
                        return false;
                    }
                }
            }
        }
    }
}

fn assert_footer_parity_with_parquet(
    ours: &DecodedFooter,
    theirs: &pqm::ParquetMetaData,
    label: &str,
) {
    let (props, tfm) = (ours.properties(), theirs.file_metadata());
    assert_eq!(props.version(), tfm.version(), "{label}: version");
    assert_eq!(props.num_rows(), tfm.num_rows(), "{label}: num_rows");
    assert_eq!(props.created_by(), tfm.created_by(), "{label}: created_by");
    let our_kv = props
        .key_value_metadata()
        .map(|kv| kv.iter().map(|p| (p.key(), p.value())).collect::<Vec<_>>());
    let their_kv = tfm.key_value_metadata().map(|kv| {
        kv.iter()
            .map(|p| (p.key.as_str(), p.value.as_deref()))
            .collect::<Vec<_>>()
    });
    assert_eq!(our_kv, their_kv, "{label}: key_value_metadata");

    let our_cols = ours.schema().columns();
    let their_cols = tfm.schema_descr().columns();
    assert_eq!(our_cols.len(), their_cols.len(), "{label}: num_columns");
    for (c, (oc, tc)) in our_cols.iter().zip(their_cols).enumerate() {
        assert_eq!(
            oc.path().parts(),
            tc.path().parts(),
            "{label}: col {c} path"
        );
        assert_eq!(
            i32::from(oc.physical_type()),
            tc.physical_type() as i32,
            "{label}: col {c} physical_type"
        );
        assert_eq!(
            oc.max_def_level(),
            tc.max_def_level(),
            "{label}: col {c} max_def_level"
        );
        assert_eq!(
            oc.max_rep_level(),
            tc.max_rep_level(),
            "{label}: col {c} max_rep_level"
        );
    }

    assert_eq!(
        ours.num_row_groups(),
        theirs.num_row_groups(),
        "{label}: num_row_groups"
    );
    // `parquet` 60.2.0's `ensure_row_group_ordinals` backfills positional
    // `0..n` ordinals whenever *no* row group carries field 7 on wire;
    // `par1-format` preserves the wire `Option<i16>`.
    let any_our_ordinal = ours.row_groups().iter().any(|rg| rg.ordinal().is_some());
    for (rg, (org, trg)) in ours
        .row_groups()
        .iter()
        .zip(theirs.row_groups())
        .enumerate()
    {
        assert_eq!(org.num_rows(), trg.num_rows(), "{label}: rg {rg} num_rows");
        assert_eq!(
            org.total_byte_size(),
            trg.total_byte_size(),
            "{label}: rg {rg} total_byte_size"
        );
        assert_eq!(
            org.file_offset(),
            trg.file_offset(),
            "{label}: rg {rg} file_offset"
        );
        if any_our_ordinal {
            assert_eq!(
                org.ordinal().map(i32::from),
                trg.ordinal(),
                "{label}: rg {rg} ordinal"
            );
        } else {
            assert_eq!(
                trg.ordinal(),
                Some(rg as i32),
                "{label}: rg {rg} backfilled ordinal"
            );
        }
        let our_sort = org.sorting_columns().map(|s| {
            s.iter()
                .map(|c| (c.column_idx(), c.descending(), c.nulls_first()))
                .collect::<Vec<_>>()
        });
        let their_sort = trg.sorting_columns().map(|s| {
            s.iter()
                .map(|c| (c.column_idx, c.descending, c.nulls_first))
                .collect::<Vec<_>>()
        });
        assert_eq!(our_sort, their_sort, "{label}: rg {rg} sorting_columns");

        assert_eq!(org.num_columns(), trg.num_columns());
        for (col, (oc, tc)) in org.chunks().zip(trg.columns()).enumerate() {
            let tag = format!("{label}: rg {rg} col {col}");
            assert_eq!(oc.file_path(), tc.file_path(), "{tag}: file_path");
            assert_eq!(oc.file_offset(), tc.file_offset(), "{tag}: file_offset");
            assert_eq!(
                i32::from(oc.compression()),
                tc.compression_codec() as i32,
                "{tag}: compression"
            );
            assert_eq!(oc.num_values(), tc.num_values(), "{tag}: num_values");
            assert_eq!(
                oc.total_uncompressed_size(),
                tc.uncompressed_size(),
                "{tag}: total_uncompressed_size"
            );
            assert_eq!(
                oc.total_compressed_size(),
                tc.compressed_size(),
                "{tag}: total_compressed_size"
            );
            assert_eq!(
                oc.data_page_offset(),
                tc.data_page_offset(),
                "{tag}: data_page_offset"
            );
            assert_eq!(
                oc.index_page_offset(),
                tc.index_page_offset(),
                "{tag}: index_page_offset"
            );
            assert_eq!(
                oc.dictionary_page_offset(),
                tc.dictionary_page_offset(),
                "{tag}: dictionary_page_offset"
            );
            assert_eq!(
                oc.bloom_filter_offset(),
                tc.bloom_filter_offset(),
                "{tag}: bloom_filter_offset"
            );
            assert_eq!(
                oc.bloom_filter_length(),
                tc.bloom_filter_length(),
                "{tag}: bloom_filter_length"
            );
            assert_eq!(
                oc.offset_index_offset(),
                tc.offset_index_offset(),
                "{tag}: offset_index_offset"
            );
            assert_eq!(
                oc.offset_index_length(),
                tc.offset_index_length(),
                "{tag}: offset_index_length"
            );
            assert_eq!(
                oc.column_index_offset(),
                tc.column_index_offset(),
                "{tag}: column_index_offset"
            );
            assert_eq!(
                oc.column_index_length(),
                tc.column_index_length(),
                "{tag}: column_index_length"
            );
            assert_eq!(
                oc.unencoded_byte_array_data_bytes(),
                tc.unencoded_byte_array_data_bytes(),
                "{tag}: unencoded_byte_array_data_bytes"
            );
            if let (Some(os), Some(ts)) = (oc.statistics(), tc.statistics()) {
                assert_stats_parity(os, ts, our_cols[col].physical_type(), &tag);
            }
            assert_geo_stats_parity(oc.geospatial_statistics(), tc.geo_statistics(), &tag);
        }
    }
}

fn assert_stats_parity(
    ours: &Statistics,
    theirs: &parquet::file::statistics::Statistics,
    physical: PhysicalType,
    tag: &str,
) {
    assert_eq!(
        ours.null_count(),
        theirs.null_count_opt(),
        "{tag}: null_count"
    );
    // `parquet` 60.2.0 rejects negative `null_count`/`nan_count` but casts
    // `distinct_count` (`i64` on wire) via `value as u64`, whereas `par1` maps
    // negative counts to `None`.
    let their_distinct = theirs
        .distinct_count_opt()
        .filter(|&v| i64::try_from(v).is_ok());
    assert_eq!(
        ours.distinct_count(),
        their_distinct,
        "{tag}: distinct_count"
    );
    // `par1` drops short fixed-width bounds while keeping counts; compare bounds
    // when neither side truncated/dropped a malformed width differently.
    if ours.min_bytes().is_some() && theirs.min_bytes_opt().is_some() {
        assert_eq!(ours.min_bytes(), theirs.min_bytes_opt(), "{tag}: min_bytes");
    }
    if ours.max_bytes().is_some() && theirs.max_bytes_opt().is_some() {
        assert_eq!(ours.max_bytes(), theirs.max_bytes_opt(), "{tag}: max_bytes");
    }
    if matches!(
        physical,
        PhysicalType::FLOAT | PhysicalType::DOUBLE | PhysicalType::FIXED_LEN_BYTE_ARRAY
    ) {
        assert_eq!(ours.nan_count(), theirs.nan_count_opt(), "{tag}: nan_count");
    }
}

fn assert_column_index_parity(ours: &ColumnIndex, theirs: &ColumnIndexMetaData, label: &str) {
    let n = ours.num_pages();
    assert_eq!(n, theirs.num_pages() as usize, "{label}: num_pages");
    assert_eq!(
        i32::from(ours.boundary_order()),
        theirs.get_boundary_order().map_or(0, |b| b as i32),
        "{label}: boundary_order"
    );
    assert_eq!(
        ours.null_counts(),
        theirs.null_counts().map(Vec::as_slice),
        "{label}: null_counts"
    );
    assert_eq!(
        ours.nan_counts(),
        theirs.nan_counts().map(Vec::as_slice),
        "{label}: nan_counts"
    );
    for i in 0..n {
        assert_eq!(
            ours.is_null_page(i),
            theirs.is_null_page(i),
            "{label}: is_null_page({i})"
        );
        if !ours.is_null_page(i) {
            let (tmin, tmax) = decoded_min_max(theirs, i);
            assert_eq!(
                ours.min_value(i),
                tmin.as_deref(),
                "{label}: min_value({i})"
            );
            assert_eq!(
                ours.max_value(i),
                tmax.as_deref(),
                "{label}: max_value({i})"
            );
        }
        assert_eq!(
            ours.repetition_level_histogram(i),
            theirs.repetition_level_histogram(i),
            "{label}: rep hist({i})"
        );
        assert_eq!(
            ours.definition_level_histogram(i),
            theirs.definition_level_histogram(i),
            "{label}: def hist({i})"
        );
    }
}

fn check_row_groups_skip_if_present(footer: &[u8]) {
    let mut r = Decoder::new(footer);
    let mut last = 0;
    while let Ok(Some(f)) = r.next_field(&mut last) {
        if f.id == 4 && f.ty == FieldType::List {
            let slice = r.as_slice();
            let mut d_gen = Decoder::new(slice);
            let want = d_gen
                .list_header()
                .and_then(|h| h.expect(ElementType::Struct))
                .and_then(|n| {
                    // `skip_row_groups` walks each `RowGroup`'s top-level fields with
                    // `next_field` (enforcing `FieldIdOverflow` on short deltas) before
                    // routing field 1 (`columns`) through `ColumnChunkSkipper`.
                    for _ in 0..n {
                        let mut rg_last = 0i16;
                        while let Some(rf) = d_gen.next_field(&mut rg_last)? {
                            d_gen.skip_value_depth(rf.ty, MAX_SKIP_DEPTH - 1)?;
                        }
                    }
                    Ok((n, d_gen.remaining()))
                });
            let (got, peak) = peak_allocation(|| {
                let mut d = Decoder::new(slice);
                ColumnChunkSkipper::new()
                    .skip_row_groups(&mut d)
                    .map(|n| (n, d.remaining()))
            });
            assert!(
                peak <= allocation_bound(slice.len()),
                "skipper allocated {peak} bytes for {} bytes",
                slice.len()
            );
            assert_eq!(got, want, "skipper mismatch on mutated footer");
            return;
        }
        if r.skip(f.ty).is_err() {
            return;
        }
    }
}

#[test]
fn quirky_and_mutated_footers_differential_vs_parquet() {
    let policy = EmitPolicy {
        trailing_max: 0,
        ..EmitPolicy::PARQUET_QUIRKS
    };
    run_cases(
        "metadata::tests::decode::diff::quirky_and_mutated_footers_differential_vs_parquet",
        0xf007_0001_4242_1337,
        120,
        PAST_FOOTER_FAILURES,
        |seed| {
            let mut rng = DiffRng::new(seed);
            let mut frng = FixtureRng(seed ^ 0xa5a5_5a5a_1234_5678);
            let file = random_file(&mut frng);
            let (bytes, _) = native_bytes(&file);
            let footer = footer_of(&bytes);

            let original = decode_footer_body(footer, &MetadataOptions::new()).unwrap();
            let orig_summary = decode_file_summary(footer).unwrap();

            let mut dec = Decoder::new(footer);
            let tree = parse_struct_for_test(&mut dec, TEST_DEPTH).unwrap();
            assert_eq!(dec.remaining(), 0);

            // 1) Valid per-node probabilistic non-canonical re-encoding.
            let emitted = emit_struct_with_tokens(&tree, &mut rng, policy);
            let quirky = emitted.struct_bytes();
            let decoded = decode_footer_body(quirky, &MetadataOptions::new())
                .unwrap_or_else(|e| panic!("par1 rejected valid quirky footer: {e}"));
            assert_same_footer(&decoded, &original, "quirky footer vs original");
            assert_eq!(decode_file_summary(quirky).unwrap(), orig_summary);
            assert!(
                wire_types_match(quirky, TestStruct::FileMetaData),
                "unmutated quirky footer failed wire-type self-check"
            );
            if let Some(theirs) = decode_pq_footer(quirky) {
                assert_footer_parity_with_parquet(&decoded, &theirs, "quirky footer");
            }

            // 2) Token-mutated footers: bounded allocation, no panic, skipper parity,
            //    and strict `parquet` 60.2.0 value parity whenever both succeed and
            //    known field wire types match `parquet.thrift`.
            for m_idx in 0..4 {
                let mutated = mutate_tokens(&emitted, &mut rng);
                let budget = 64 * mutated.len() + allocation_bound(mutated.len());
                let (our_res, peak) =
                    peak_allocation(|| decode_footer_body(&mutated, &MetadataOptions::new()));
                assert!(
                    peak <= budget,
                    "footer mutation {m_idx}: {peak} bytes for {} input bytes",
                    mutated.len()
                );
                let (_, sum_peak) = peak_allocation(|| decode_file_summary(&mutated));
                assert!(
                    sum_peak <= allocation_bound(mutated.len()),
                    "summary mutation {m_idx}: {sum_peak} bytes for {} input bytes",
                    mutated.len()
                );
                check_row_groups_skip_if_present(&mutated);

                if let Ok(ref ours) = our_res
                    && wire_types_match(&mutated, TestStruct::FileMetaData)
                    && let Some(ref theirs) = decode_pq_footer(&mutated)
                {
                    assert_footer_parity_with_parquet(
                        ours,
                        theirs,
                        &format!("mutated footer {m_idx}"),
                    );
                }
            }

            // 3) ColumnIndex & OffsetIndex: quirky + mutated differential vs `parquet`.
            if file.page_index {
                let leaves = original.schema().columns();
                let mut checked = 0usize;
                'outer: for rg in original.row_groups() {
                    for (chunk, leaf) in rg.chunks().zip(leaves) {
                        if checked >= 3 {
                            break 'outer;
                        }
                        if let Ok(Some(range)) = column_index_range(chunk)
                            && let Some(raw) = bytes.get(range.start as usize..range.end as usize)
                        {
                            let pt = leaf.physical_type();
                            let orig_ci = decode_column_index(raw, pt).unwrap();
                            let mut dr = Decoder::new(raw);
                            let ci_tree = parse_struct_for_test(&mut dr, TEST_DEPTH).unwrap();
                            let ci_emitted = emit_struct_with_tokens(&ci_tree, &mut rng, policy);
                            let ci_q = ci_emitted.struct_bytes();
                            let dec_ci = decode_column_index(ci_q, pt).unwrap();
                            assert_eq!(dec_ci, orig_ci, "quirky column index");
                            assert!(wire_types_match(ci_q, TestStruct::ColumnIndex));
                            if let Ok(theirs) = pq_decode_column_index(ci_q, pq_physical(pt)) {
                                assert_column_index_parity(&dec_ci, &theirs, "quirky column index");
                            }
                            for _ in 0..2 {
                                let m = mutate_tokens(&ci_emitted, &mut rng);
                                let (res, peak) = peak_allocation(|| decode_column_index(&m, pt));
                                assert!(peak <= allocation_bound(m.len()));
                                if let Ok(ref ours) = res
                                    && wire_types_match(&m, TestStruct::ColumnIndex)
                                    && let Ok(ref theirs) =
                                        pq_decode_column_index(&m, pq_physical(pt))
                                {
                                    assert_column_index_parity(
                                        ours,
                                        theirs,
                                        "mutated column index",
                                    );
                                }
                            }
                            checked += 1;
                        }
                        if let Ok(Some(range)) = offset_index_range(chunk)
                            && let Some(raw) = bytes.get(range.start as usize..range.end as usize)
                        {
                            let orig_oi = decode_offset_index(raw).unwrap();
                            let mut dr = Decoder::new(raw);
                            let oi_tree = parse_struct_for_test(&mut dr, TEST_DEPTH).unwrap();
                            let oi_emitted = emit_struct_with_tokens(&oi_tree, &mut rng, policy);
                            let oi_q = oi_emitted.struct_bytes();
                            let dec_oi = decode_offset_index(oi_q).unwrap();
                            assert_eq!(dec_oi, orig_oi, "quirky offset index");
                            assert!(wire_types_match(oi_q, TestStruct::OffsetIndex));
                            if let Ok(theirs) = pq_decode_offset_index(oi_q) {
                                compare_offset_index(&dec_oi, &theirs);
                            }
                            for _ in 0..2 {
                                let m = mutate_tokens(&oi_emitted, &mut rng);
                                let (res, peak) = peak_allocation(|| decode_offset_index(&m));
                                assert!(peak <= allocation_bound(m.len()));
                                if let Ok(ref ours) = res
                                    && wire_types_match(&m, TestStruct::OffsetIndex)
                                    && let Ok(ref theirs) = pq_decode_offset_index(&m)
                                {
                                    compare_offset_index(ours, theirs);
                                }
                            }
                        }
                    }
                }
            }
        },
    );
}

#[test]
fn quirky_and_mutated_headers_differential() {
    let with_stats = PageHeaderOptions::new().with_statistics(true);
    let no_stats = PageHeaderOptions::new().with_statistics(false);

    run_cases(
        "metadata::tests::decode::diff::quirky_and_mutated_headers_differential",
        0x4ead_0001_8899_aabb,
        600,
        PAST_HEADER_FAILURES,
        |seed| {
            let mut rng = DiffRng::new(seed);
            let max_old = rng.boundary_bytes(20);
            let min_old = rng.boundary_bytes(20);
            let max_new = rng.boundary_bytes(24);
            let min_new = rng.boundary_bytes(24);
            let stats = rng.chance(70).then(|| {
                PageStatistics::new()
                    .with_max(rng.chance(40).then_some(max_old.as_slice()))
                    .with_min(rng.chance(40).then_some(min_old.as_slice()))
                    .with_null_count(rng.chance(70).then(|| rng.boundary_i64()))
                    .with_distinct_count(rng.chance(50).then(|| rng.boundary_i64()))
                    .with_max_value(rng.chance(75).then_some(max_new.as_slice()))
                    .with_min_value(rng.chance(75).then_some(min_new.as_slice()))
                    .with_is_max_value_exact(rng.chance(50).then(|| rng.chance(50)))
                    .with_is_min_value_exact(rng.chance(50).then(|| rng.chance(50)))
                    .with_nan_count(rng.chance(40).then(|| rng.boundary_i64()))
            });

            let mut raw = Vec::new();
            let uncomp = rng.range_usize(0, 1 << 20);
            let comp = rng.range_usize(0, 1 << 20);
            let crc = rng.chance(50).then(|| rng.next_u64() as u32);
            let enc = *rng.pick(&[
                Encoding::PLAIN,
                Encoding::RLE,
                Encoding::RLE_DICTIONARY,
                Encoding::DELTA_BINARY_PACKED,
                Encoding::BYTE_STREAM_SPLIT,
            ]);
            match rng.below(3) {
                0 => {
                    encode_data_page_v1_header(
                        &mut raw,
                        &DataPageV1Header {
                            uncompressed_size: uncomp,
                            compressed_size: comp,
                            crc,
                            num_values: rng.range_usize(0, 100_000) as u32,
                            encoding: enc,
                            def_level_encoding: Encoding::RLE,
                            rep_level_encoding: Encoding::RLE,
                            statistics: stats,
                        },
                    )
                    .unwrap();
                }
                1 => {
                    let num_values = rng.range_usize(0, 100_000) as u32;
                    let def_len = rng.below(64) as u32;
                    let rep_len = rng.below(64) as u32;
                    let min_size = (def_len + rep_len) as usize;
                    encode_data_page_v2_header(
                        &mut raw,
                        &DataPageV2Header {
                            uncompressed_size: uncomp.max(min_size),
                            compressed_size: comp.max(min_size),
                            crc,
                            num_values,
                            num_nulls: rng.below(num_values as usize + 1) as u32,
                            num_rows: rng.below(num_values as usize + 1) as u32,
                            encoding: enc,
                            def_levels_byte_len: def_len,
                            rep_levels_byte_len: rep_len,
                            is_compressed: rng.chance(60),
                            statistics: stats,
                        },
                    )
                    .unwrap();
                }
                _ => {
                    encode_dictionary_page_header(
                        &mut raw,
                        &DictionaryPageHeader {
                            uncompressed_size: uncomp,
                            compressed_size: comp,
                            crc,
                            num_values: rng.range_usize(0, 65_536) as u32,
                            encoding: Encoding::PLAIN,
                            is_sorted: rng.chance(50),
                        },
                    )
                    .unwrap();
                }
            }

            let (orig, orig_len) = decode_page_header(&raw, &with_stats).unwrap();
            assert_eq!(orig_len, raw.len());

            let mut dr = Decoder::new(&raw);
            let tree = parse_struct_for_test(&mut dr, TEST_DEPTH).unwrap();
            let emitted = emit_struct_with_tokens(
                &tree,
                &mut rng,
                EmitPolicy {
                    trailing_max: 16,
                    ..EmitPolicy::PARQUET_QUIRKS
                },
            );
            let (q_res, q_peak) =
                peak_allocation(|| decode_page_header(&emitted.bytes, &with_stats));
            let (q_hdr, q_len) = q_res.unwrap();
            assert_eq!(q_peak, 0, "decode_page_header allocated on Ok");
            assert_eq!(q_len, emitted.struct_bytes().len());
            assert_eq!(q_hdr, orig, "quirky page header mismatch");

            for _ in 0..4 {
                let m = mutate_tokens(&emitted, &mut rng);
                let (res_with, peak_with) = peak_allocation(|| decode_page_header(&m, &with_stats));
                if res_with.is_ok() {
                    assert_eq!(peak_with, 0, "decode_page_header allocated on mutated Ok");
                } else {
                    assert!(peak_with <= allocation_bound(m.len()));
                }
                let (res_no, peak_no) = peak_allocation(|| decode_page_header(&m, &no_stats));
                if res_no.is_ok() {
                    assert_eq!(peak_no, 0, "decode_page_header(no_stats) allocated on Ok");
                } else {
                    assert!(peak_no <= allocation_bound(m.len()));
                }
                if let Ok((hw, lw)) = res_with {
                    let mut ds = Decoder::new(&m);
                    ds.skip(FieldType::Struct).unwrap();
                    assert_eq!(m.len() - ds.remaining(), lw);

                    let (hn, ln) = res_no
                        .as_ref()
                        .expect("no_stats must accept when with_stats accepts");
                    assert_eq!(*ln, lw);
                    assert_eq!(hn.uncompressed_size, hw.uncompressed_size);
                    assert_eq!(hn.compressed_size, hw.compressed_size);
                    assert_eq!(hn.crc, hw.crc);
                    match (&hn.kind, &hw.kind) {
                        (PageKind::DataPage(a), PageKind::DataPage(b)) => {
                            assert_eq!(a.num_values, b.num_values);
                            assert_eq!(a.encoding, b.encoding);
                            assert!(a.statistics.is_none());
                        }
                        (PageKind::DataPageV2(a), PageKind::DataPageV2(b)) => {
                            assert_eq!(a.num_values, b.num_values);
                            assert_eq!(a.num_rows, b.num_rows);
                            assert!(a.statistics.is_none());
                        }
                        _ => assert_eq!(hn.kind, hw.kind),
                    }
                }
                if let Ok((_, ln)) = res_no {
                    let mut ds = Decoder::new(&m);
                    ds.skip(FieldType::Struct).unwrap();
                    assert_eq!(m.len() - ds.remaining(), ln);
                }
            }

            // BloomFilterHeader: quirky round-trip + zero-alloc mutated check.
            let rand_nb = rng.boundary_i32();
            let num_bytes = *rng.pick(&[0, 32, 64, 4096, i32::MAX, -1, rand_nb]);
            let mut bf_raw = Vec::new();
            BloomFilterHeader::new(num_bytes).encode(&mut bf_raw);
            let mut db = Decoder::new(&bf_raw);
            let bf_tree = parse_struct_for_test(&mut db, TEST_DEPTH).unwrap();
            let bf_emitted = emit_struct_with_tokens(
                &bf_tree,
                &mut rng,
                EmitPolicy {
                    trailing_max: 16,
                    ..EmitPolicy::PARQUET_QUIRKS
                },
            );
            let (bf_res, bf_peak) =
                peak_allocation(|| BloomFilterHeader::decode(&bf_emitted.bytes));
            let (bf_hdr, bf_len) = bf_res.unwrap();
            assert_eq!(bf_peak, 0, "BloomFilterHeader::decode allocated on Ok");
            assert_eq!(bf_len, bf_emitted.struct_bytes().len());
            assert_eq!(bf_hdr.num_bytes, num_bytes);

            for _ in 0..4 {
                let m = mutate_tokens(&bf_emitted, &mut rng);
                let (res, peak) = peak_allocation(|| BloomFilterHeader::decode(&m));
                if let Ok((_, len)) = res {
                    assert_eq!(peak, 0, "BloomFilterHeader::decode allocated on mutated Ok");
                    let mut ds = Decoder::new(&m);
                    ds.skip(FieldType::Struct).unwrap();
                    assert_eq!(m.len() - ds.remaining(), len);
                } else {
                    assert!(peak <= allocation_bound(m.len()));
                }
            }
        },
    );
}
