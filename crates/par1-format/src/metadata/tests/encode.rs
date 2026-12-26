//! The serializers against `parquet` 60.2.0: the same metadata built with
//! `parquet`'s builders and with the native types must give the same bytes
//! for the column indexes, the offset indexes and the footer, and `parquet`
//! must read the fields back.

use std::sync::Arc;

use parquet::basic as pq;
use parquet::file::metadata as pqm;
use parquet::file::page_index::index_reader::decode_column_index as pq_decode_column_index;
use parquet::schema::types as pqt;

use super::fixtures::*;
use crate::metadata::*;
use crate::schema::{GroupType, PrimitiveType, SchemaDescriptor};
use crate::test_util::parquet_logical_types;
use crate::types::{
    ColumnOrder, ConvertedType, EdgeInterpolationAlgorithm, LogicalType, PhysicalType,
};

#[test]
fn random_files_match_parquet() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let (mut indexes, mut chunks) = (0, 0);
    for case in 0..600 {
        let file = random_file(&mut rng);
        let reference = reference_bytes(&file);
        let (native, row_groups) = native_bytes(&file);
        assert_same_bytes(&native, &reference, &format!("case {case}"));
        check_read_back(&file, &native, &row_groups);
        chunks += row_groups
            .iter()
            .map(RowGroupMetadata::num_columns)
            .sum::<usize>();
        indexes += file
            .indexes
            .iter()
            .flatten()
            .filter(|i| i.column.is_some())
            .count();
    }
    assert!(
        chunks > 2000 && indexes > 500,
        "{chunks} chunks, {indexes} column indexes"
    );
}

/// Every logical and converted type `parquet` accepts on a leaf or a group.
fn annotated_schema() -> pqt::Type {
    let mut fields = Vec::new();
    let candidates = [
        (pq::Type::BOOLEAN, -1),
        (pq::Type::INT32, -1),
        (pq::Type::INT64, -1),
        (pq::Type::INT96, -1),
        (pq::Type::FLOAT, -1),
        (pq::Type::DOUBLE, -1),
        (pq::Type::BYTE_ARRAY, -1),
        (pq::Type::FIXED_LEN_BYTE_ARRAY, 2),
        (pq::Type::FIXED_LEN_BYTE_ARRAY, 9),
        (pq::Type::FIXED_LEN_BYTE_ARRAY, 12),
        (pq::Type::FIXED_LEN_BYTE_ARRAY, 16),
    ];
    let child = || {
        Arc::new(
            pqt::Type::primitive_type_builder("x", pq::Type::INT32)
                .build()
                .unwrap(),
        )
    };
    let mut annotations: Vec<(Option<pq::LogicalType>, pq::ConvertedType)> =
        parquet_logical_types()
            .into_iter()
            .filter(|t| !matches!(t, pq::LogicalType::_Unknown { .. }))
            .map(|t| (Some(t), pq::ConvertedType::NONE))
            .collect();
    annotations.extend(
        pq::ConvertedType::VARIANTS
            .iter()
            .filter(|c| **c != pq::ConvertedType::NONE)
            .map(|c| (None, *c)),
    );

    for (logical, converted) in annotations {
        let (precision, scale) = match &logical {
            Some(pq::LogicalType::Decimal(d)) => (d.precision, d.scale),
            _ if converted == pq::ConvertedType::DECIMAL => (9, 2),
            _ => (-1, -1),
        };
        for (physical, length) in candidates {
            let n = fields.len();
            let leaf = pqt::Type::primitive_type_builder(&format!("l{n}"), physical)
                .with_repetition(pq::Repetition::OPTIONAL)
                .with_logical_type(logical.clone())
                .with_converted_type(converted)
                .with_length(length)
                .with_precision(precision)
                .with_scale(scale)
                .with_id(Some(n as i32 - 100))
                .build();
            if let Ok(leaf) = leaf {
                fields.push(Arc::new(leaf));
            }
        }
        let n = fields.len();
        let group = pqt::Type::group_type_builder(&format!("g{n}"))
            .with_repetition(pq::Repetition::REQUIRED)
            .with_logical_type(logical.clone())
            .with_converted_type(converted)
            .with_fields(vec![child()])
            .build();
        if let Ok(group) = group {
            fields.push(Arc::new(group));
        }
    }
    pqt::Type::group_type_builder("annotated")
        .with_fields(fields)
        .build()
        .unwrap()
}

#[test]
fn every_annotation_matches_parquet() {
    let schemas = Schemas::new(annotated_schema());
    assert!(
        schemas.native.num_columns() > 60,
        "{}",
        schemas.native.num_columns()
    );
    let mut rng = Rng(7);
    for write_path_in_schema in [true, false] {
        let chunks: Vec<Chunk> = schemas
            .native
            .columns()
            .iter()
            .map(|leaf| random_chunk(&mut rng, leaf))
            .collect();
        let rg = RowGroupMetadata::from_columns(chunks.iter().map(|c| c.native.clone()))
            .with_num_rows(3);
        let reference_rg = pqm::RowGroupMetaData::builder(Arc::clone(&schemas.reference))
            .set_column_metadata(
                chunks
                    .iter()
                    .zip(schemas.reference.columns())
                    .map(|(c, d)| reference_chunk(c, Arc::clone(d)))
                    .collect(),
            )
            .set_num_rows(3)
            .build()
            .unwrap();
        let properties = FileProperties::new(
            2,
            3,
            None,
            None,
            Some(FileProperties::column_orders_for(&schemas.native)),
        );
        let file = File {
            schemas: Schemas {
                native: Arc::clone(&schemas.native),
                reference: Arc::clone(&schemas.reference),
            },
            properties,
            row_groups: vec![rg],
            chunks: vec![chunks],
            reference_row_groups: vec![reference_rg],
            indexes: Vec::new(),
            page_index: false,
            write_path_in_schema,
        };
        let (native, row_groups) = native_bytes(&file);
        assert_same_bytes(&native, &reference_bytes(&file), "annotated schema");
        check_read_back(&file, &native, &row_groups);
    }
}

#[test]
fn ordinals_are_written_while_the_row_groups_fit_an_i16() {
    let schemas = Schemas::new(
        pqt::Type::group_type_builder("s")
            .with_fields(vec![Arc::new(
                pqt::Type::primitive_type_builder("a", pq::Type::INT64)
                    .build()
                    .unwrap(),
            )])
            .build()
            .unwrap(),
    );
    for count in [32_767, 32_768] {
        let mut rng = Rng(count);
        let mut chunks = Vec::new();
        let mut row_groups = Vec::new();
        let mut reference_row_groups = Vec::new();
        for ordinal in 0..count as i32 {
            let chunk = Chunk {
                native: ColumnChunkMetadata::new().with_data_page_offset(rng.i64()),
                stats: None,
            };
            let ordinal = i16::try_from(ordinal).ok();
            let rg = RowGroupMetadata::from_columns([chunk.native.clone()])
                .with_num_rows(1)
                .with_file_offset(Some(ordinal.map_or(0, i64::from)))
                .with_ordinal(ordinal);
            row_groups.push(rg);
            let mut ref_b = pqm::RowGroupMetaData::builder(Arc::clone(&schemas.reference))
                .set_column_metadata(vec![reference_chunk(&chunk, schemas.reference.column(0))])
                .set_num_rows(1)
                .set_file_offset(ordinal.map_or(0, i64::from));
            if let Some(o) = ordinal {
                ref_b = ref_b.set_ordinal(i32::from(o));
            }
            reference_row_groups.push(ref_b.build().unwrap());
            chunks.push(vec![chunk]);
        }
        let file = File {
            properties: FileProperties::new(
                1,
                count as i64,
                Some("x".to_string()),
                Some(Vec::new()),
                Some(FileProperties::column_orders_for(&schemas.native)),
            ),
            schemas: Schemas {
                native: Arc::clone(&schemas.native),
                reference: Arc::clone(&schemas.reference),
            },
            row_groups,
            chunks,
            reference_row_groups,
            indexes: Vec::new(),
            page_index: false,
            write_path_in_schema: true,
        };
        let (native, row_groups) = native_bytes(&file);
        assert_same_bytes(
            &native,
            &reference_bytes(&file),
            &format!("{count} row groups"),
        );
        check_read_back(&file, &native, &row_groups);
    }
}

#[test]
fn column_index_values_are_cut_to_the_type_width() {
    let cases: [(PhysicalType, &[u8]); 4] = [
        (PhysicalType::BOOLEAN, &[7, 1]),
        (PhysicalType::INT32, &[1, 2, 3, 4, 5]),
        (PhysicalType::INT96, &[9; 13]),
        (PhysicalType::DOUBLE, &[3; 9]),
    ];
    for (t, value) in cases {
        let mut native = ColumnIndexBuilder::new(t);
        let mut reference = pqm::ColumnIndexBuilder::new(pq_type(t));
        native.append(false, value, value, Some(0), None);
        reference.append(false, value.to_vec(), value.to_vec(), 0, None);
        let native = native.build().unwrap();
        let mut bytes = Vec::new();
        encode_column_index(&mut bytes, &native).unwrap();
        check_column_index(&native, &bytes, t);
        let decoded = pq_decode_column_index(&bytes, pq_type(t)).unwrap();
        assert_eq!(decoded, reference.build().unwrap());
    }

    // A value shorter than the type is an error in both.
    let mut native = ColumnIndexBuilder::new(PhysicalType::INT64);
    let mut reference = pqm::ColumnIndexBuilder::new(pq::Type::INT64);
    native.append(false, &[1, 2], &[1; 8], Some(0), None);
    reference.append(false, vec![1, 2], vec![1; 8], 0, None);
    assert!(native.build().is_err());
    assert!(reference.build().is_err());

    // Histograms that are not a multiple of the pages are an error in both.
    let mut native = ColumnIndexBuilder::new(PhysicalType::INT32);
    let mut reference = pqm::ColumnIndexBuilder::new(pq::Type::INT32);
    for page in 0..2 {
        native.append(true, &[], &[], Some(1), None);
        reference.append(true, vec![], vec![], 1, None);
        let h = (page == 0).then(|| vec![1, 2, 3]);
        native.append_histograms(None, h.as_deref());
        reference.append_histograms(&None, &h.map(pqm::LevelHistogram::from));
    }
    assert!(native.build().is_err());
    assert!(reference.build().is_err());

    let mut invalid = ColumnIndexBuilder::new(PhysicalType::INT32);
    invalid.to_invalid();
    invalid.append(false, &[0; 4], &[0; 4], Some(0), None);
    assert_eq!(invalid.num_pages(), 0);
    assert!(invalid.build().is_err());
}

#[test]
fn errors_leave_the_output_unchanged() {
    let leaf = PrimitiveType::builder("a", PhysicalType::INT32)
        .build()
        .unwrap();
    let root = GroupType::builder("s")
        .with_fields(vec![leaf.into()])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));
    let rg = RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]);
    let props = FileProperties::new(1, 0, None, None, None);
    let mut out = vec![1, 2, 3];

    let no_columns = RowGroupMetadata::default();
    assert!(encode_footer(&mut out, &props, &schema, &[rg.clone(), no_columns], true).is_err());
    assert_eq!(out, [1, 2, 3]);

    let unknown_order_props = props
        .clone()
        .with_column_orders(Some(vec![ColumnOrder::_Unknown]));
    assert!(
        encode_footer_body(
            &mut out,
            &unknown_order_props,
            &schema,
            std::slice::from_ref(&rg),
            true,
        )
        .is_err()
    );
    assert_eq!(out, [1, 2, 3]);

    let leaf = PrimitiveType::builder("a", PhysicalType::INT32)
        .with_logical_type(LogicalType::_Unknown { field_id: 40 })
        .build()
        .unwrap();
    let root = GroupType::builder("s")
        .with_fields(vec![leaf.into()])
        .build()
        .unwrap();
    let bad_schema = SchemaDescriptor::new(root);
    assert!(
        encode_footer_body(
            &mut out,
            &props,
            &bad_schema,
            std::slice::from_ref(&rg),
            true,
        )
        .is_err()
    );
    assert_eq!(out, [1, 2, 3]);

    // A schema may hold the unknown codes a decoder read, which no writer
    // emits.
    let unknown_converted = PrimitiveType::builder("a", PhysicalType::INT32)
        .with_converted_type(ConvertedType::_Unknown(5))
        .build()
        .unwrap();
    let unknown_algorithm = PrimitiveType::builder("a", PhysicalType::BYTE_ARRAY)
        .with_logical_type(LogicalType::geography(
            None,
            Some(EdgeInterpolationAlgorithm::_Unknown(9)),
        ))
        .build()
        .unwrap();
    for (leaf, what) in [
        (unknown_converted, "variant 5 of ConvertedType"),
        (unknown_algorithm, "variant 9 of EdgeInterpolationAlgorithm"),
    ] {
        let root = GroupType::builder("s")
            .with_fields(vec![leaf.into()])
            .build()
            .unwrap();
        let bad_schema = SchemaDescriptor::new(root);
        let err = encode_footer(
            &mut out,
            &props,
            &bad_schema,
            std::slice::from_ref(&rg),
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains(what), "{err}");
        assert_eq!(out, [1, 2, 3]);
    }
}

#[test]
fn column_index_without_null_counts() {
    for counts in [[Some(1), None], [None, Some(1)], [Some(1), Some(2)]] {
        let mut builder = ColumnIndexBuilder::new(PhysicalType::INT32);
        for count in counts {
            builder.append(false, &[1, 0, 0, 0], &[2, 0, 0, 0], count, None);
        }
        let index = builder.build().unwrap();
        let expected = counts.iter().copied().collect::<Option<Vec<i64>>>();
        assert_eq!(index.null_counts(), expected.as_deref());
        let mut bytes = Vec::new();
        encode_column_index(&mut bytes, &index).unwrap();
        let decoded = pq_decode_column_index(&bytes, pq::Type::INT32).unwrap();
        assert_eq!(decoded.null_counts(), expected.as_ref());
    }
}

#[test]
fn level_histograms_add_only_of_the_same_length() {
    let mut h = LevelHistogram::from(vec![1, 2]);
    h.add(&LevelHistogram::from(vec![10, 20])).unwrap();
    assert_eq!(h.values(), [11, 22]);
    assert!(h.add(&LevelHistogram::from(vec![1, 2, 3])).is_err());
    assert!(h.add(&LevelHistogram::default()).is_err());
    assert_eq!(h.values(), [11, 22]);
}

#[test]
fn offsets_shift_unless_they_overflow() {
    let mut chunk = ColumnChunkMetadata::new()
        .with_data_page_offset(10)
        .with_dictionary_page_offset(Some(4));
    chunk.shift_page_offsets(100).unwrap();
    assert_eq!(
        (
            chunk.data_page_offset(),
            chunk.dictionary_page_offset(),
            chunk.start_offset()
        ),
        (110, Some(104), 104)
    );
    chunk.set_dictionary_page_offset(Some(i64::MAX));
    assert!(chunk.shift_page_offsets(1).is_err());
    assert_eq!(chunk.data_page_offset(), 110);

    let mut builder = OffsetIndexBuilder::new();
    builder.append(4, 10, 3, None);
    builder.append(14, 10, 5, Some(7));
    let mut index = builder.build();
    index.shift_offsets(-4).unwrap();
    let offsets: Vec<_> = index
        .page_locations()
        .iter()
        .map(|p| (p.offset(), p.first_row_index()))
        .collect();
    assert_eq!(offsets, [(0, 0), (10, 3)]);
    assert_eq!(index.unencoded_byte_array_data_bytes(), Some(&[7][..]));
    assert!(index.shift_offsets(i64::MAX).is_err());
    assert_eq!(index.page_locations()[1].offset(), 10);
}

#[test]
fn geospatial_statistics_match_parquet_bytes() {
    use crate::geospatial::{BoundingBox, GeospatialStatistics};

    let cases: Vec<(Option<i64>, Option<GeospatialStatistics>)> = vec![
        (None, None),
        (None, Some(GeospatialStatistics::default())),
        (Some(128), Some(GeospatialStatistics::default())),
        (
            None,
            Some(GeospatialStatistics::new(
                Some(BoundingBox::new(-180.0, 180.0, -90.0, 90.0)),
                None,
            )),
        ),
        (
            Some(64),
            Some(GeospatialStatistics::new(
                Some(BoundingBox::new(170.0, -170.0, -45.0, 45.0).with_z_range(0.0, 500.0)),
                Some(vec![1, 1001]),
            )),
        ),
        (
            None,
            Some(GeospatialStatistics::new(
                Some(
                    BoundingBox::new(-0.0, 0.0, f64::NEG_INFINITY, f64::INFINITY)
                        .with_m_range(1.0, 2.0),
                ),
                Some((1..=18).collect()),
            )),
        ),
        (
            Some(32),
            Some(GeospatialStatistics::new(
                Some(
                    BoundingBox::new(f64::from_bits(0x7ff8_0000_0000_0042), 1.0, 2.0, 3.0)
                        .with_z_range(-10.0, 10.0)
                        .with_m_range(100.0, 200.0),
                ),
                Some(vec![1, 2, 3, 2004, 3007]),
            )),
        ),
        (
            None,
            Some(GeospatialStatistics::new(None, Some(vec![1, 3, 7]))),
        ),
    ];

    let fields = cases
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let logical = if i % 2 == 0 {
                pq::LogicalType::geometry(Some("OGC:CRS84".to_string()))
            } else {
                pq::LogicalType::geography(
                    Some("OGC:CRS84".to_string()),
                    Some(pq::EdgeInterpolationAlgorithm::SPHERICAL),
                )
            };
            Arc::new(
                pqt::Type::primitive_type_builder(&format!("g{i}"), pq::Type::BYTE_ARRAY)
                    .with_repetition(pq::Repetition::OPTIONAL)
                    .with_logical_type(Some(logical))
                    .build()
                    .unwrap(),
            )
        })
        .collect();
    let schemas = Schemas::new(
        pqt::Type::group_type_builder("geo")
            .with_fields(fields)
            .build()
            .unwrap(),
    );
    let chunks: Vec<Chunk> = cases
        .into_iter()
        .map(|(unencoded, geo)| Chunk {
            native: ColumnChunkMetadata::new()
                .with_unencoded_byte_array_data_bytes(unencoded)
                .with_geospatial_statistics(geo),
            stats: None,
        })
        .collect();
    let rg =
        RowGroupMetadata::from_columns(chunks.iter().map(|c| c.native.clone())).with_num_rows(10);
    let reference_rg = pqm::RowGroupMetaData::builder(Arc::clone(&schemas.reference))
        .set_column_metadata(
            chunks
                .iter()
                .zip(schemas.reference.columns())
                .map(|(c, d)| reference_chunk(c, Arc::clone(d)))
                .collect(),
        )
        .set_num_rows(10)
        .build()
        .unwrap();
    let properties = FileProperties::new(
        2,
        10,
        Some("par1 geo test".to_string()),
        None,
        Some(FileProperties::column_orders_for(&schemas.native)),
    );
    let file = File {
        schemas,
        properties,
        row_groups: vec![rg],
        chunks: vec![chunks],
        reference_row_groups: vec![reference_rg],
        indexes: Vec::new(),
        page_index: false,
        write_path_in_schema: true,
    };
    let (native, row_groups) = native_bytes(&file);
    assert_same_bytes(&native, &reference_bytes(&file), "geospatial statistics");
    check_read_back(&file, &native, &row_groups);
}
