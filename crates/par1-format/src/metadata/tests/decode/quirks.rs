//! Footers as other writers write them, and edited ones.

use std::sync::Arc;

use super::malformed::allocation_bound;
use super::parquet_files::parquet_files;
use super::thrift_tree::*;
use super::*;
use crate::metadata::tests::fixtures::{Rng, footer_of, native_bytes, random_file};
use crate::metadata::*;
use crate::schema::{GroupType, PrimitiveType, SchemaDescriptor};
use crate::statistics::{MinMaxEncoding, StatValue, Statistics};
use crate::thrift::ElementType;
use crate::types::{
    BoundaryOrder, ColumnOrder, ConvertedType, LogicalType, PhysicalType, Repetition, SortOrder,
};

#[test]
fn quirks_of_other_writers_read_the_same() {
    let all = [
        Quirks {
            unknown_fields: true,
            ..Quirks::default()
        },
        Quirks {
            reverse: true,
            ..Quirks::default()
        },
        Quirks {
            zero_empty_lists: true,
            long_headers: true,
            zero_false: true,
            ..Quirks::default()
        },
        Quirks {
            reverse: true,
            zero_empty_lists: true,
            long_headers: true,
            zero_false: true,
            ..Quirks::default()
        },
        Quirks {
            unknown_fields: true,
            zero_empty_lists: true,
            long_headers: true,
            zero_false: true,
            ..Quirks::default()
        },
    ];
    let mut rng = Rng(0x00c0_ffee);
    let mut files: Vec<_> = (0..150)
        .map(|_| {
            let file = random_file(&mut rng);
            (native_bytes(&file).0, file.page_index)
        })
        .collect();
    files.extend(parquet_files().into_iter().map(|f| (f, true)));
    for (case, (bytes, page_index)) in files.iter().enumerate() {
        let metadata = footer_of(bytes);
        let original = decode_footer_body(metadata, &MetadataOptions::new()).unwrap();
        let tree = parse(metadata);
        for q in all {
            let quirky = emit(&tree, q);
            let decoded = decode_footer_body(&quirky, &MetadataOptions::new())
                .unwrap_or_else(|e| panic!("case {case}, {q:?}: {e}"));
            assert_same_footer(&decoded, &original, &format!("case {case}, {q:?}"));
            assert_eq!(
                decode_file_summary(&quirky).unwrap(),
                decode_file_summary(metadata).unwrap()
            );
        }

        if !page_index {
            continue;
        }
        let leaves = original.schema().columns();
        for rg in original.row_groups() {
            for (chunk, leaf) in rg.chunks().zip(leaves) {
                let Ok(Some(range)) = column_index_range(chunk) else {
                    continue;
                };
                let Some(bytes) = bytes.get(range.start as usize..range.end as usize) else {
                    continue;
                };
                let t = leaf.physical_type();
                let Ok(index) = decode_column_index(bytes, t) else {
                    continue;
                };
                let tree = parse(bytes);
                for q in all {
                    assert_eq!(
                        decode_column_index(&emit(&tree, q), t).unwrap(),
                        index,
                        "{q:?}"
                    );
                }
            }
            for chunk in rg.chunks() {
                let Ok(Some(range)) = offset_index_range(chunk) else {
                    continue;
                };
                let Some(bytes) = bytes.get(range.start as usize..range.end as usize) else {
                    continue;
                };
                let Ok(index) = decode_offset_index(bytes) else {
                    continue;
                };
                let tree = parse(bytes);
                for q in all {
                    assert_eq!(
                        decode_offset_index(&emit(&tree, q)).unwrap(),
                        index,
                        "{q:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn unknown_enum_and_union_values_are_kept_open() {
    let (original, mut tree) = small_tree();
    {
        let schema = items_of(get(&mut tree, 2));
        // a: an unknown logical type next to a known converted type.
        let a = fields_of(&mut schema[1]);
        fields_of(get(a, 10))[0].0 = 25;
        // b: a timestamp of an unknown unit, without a converted type.
        let b = fields_of(&mut schema[2]);
        b.retain(|(id, _)| *id != 6);
        let timestamp = fields_of(&mut fields_of(get(b, 10))[0].1);
        fields_of(get(timestamp, 2))[0].0 = 9;
        // c: an unknown logical type and an unknown converted type.
        let c = fields_of(&mut schema[3]);
        fields_of(get(c, 10))[0].0 = 30;
        *get(c, 6) = V::I32(99);
    }
    // An unknown column order.
    fields_of(&mut items_of(get(&mut tree, 7))[0])[0].0 = 7;
    // An unknown encoding, an unknown page type in the encoding stats.
    items_of(get(column_meta_data(&mut tree, 0, 0), 2)).push(V::I32(42));
    let stats = &mut items_of(get(column_meta_data(&mut tree, 0, 1), 13))[0];
    *get(fields_of(stats), 1) = V::I32(17);

    let md = decode_tree(&tree).unwrap();
    let leaves = md.schema().columns();
    assert_eq!(leaves[0].logical_type(), None);
    assert_eq!(leaves[0].converted_type(), Some(ConvertedType::UTF8));
    assert_eq!(
        leaves[1].logical_type(),
        Some(&LogicalType::_Unknown { field_id: 8 })
    );
    assert_eq!(leaves[1].converted_type(), None);
    assert_eq!(
        leaves[2].logical_type(),
        Some(&LogicalType::_Unknown { field_id: 30 })
    );
    assert_eq!(leaves[2].converted_type(), None);
    let orders = md.properties().column_orders().unwrap();
    assert_eq!(orders[0], ColumnOrder::_Unknown);
    assert_eq!(
        orders[1],
        ColumnOrder::TYPE_DEFINED_ORDER(SortOrder::UNDEFINED)
    );

    let (got, want) = (&md.row_groups()[0], &original.row_groups()[0]);
    assert_eq!(
        got.column(0),
        want.column(0),
        "the unknown encoding is left out"
    );
    assert_eq!(got.column(1).encoding_stats(), None);
    assert_eq!(got.column(2), want.column(2));

    // An empty LogicalType union is no logical type; a known logical type
    // drops an unknown converted type.
    let (_, mut tree) = small_tree();
    let schema = items_of(get(&mut tree, 2));
    fields_of(get(fields_of(&mut schema[1]), 10)).clear();
    *get(fields_of(&mut schema[3]), 6) = V::I32(99);
    let md = decode_tree(&tree).unwrap();
    let leaves = md.schema().columns();
    assert_eq!(leaves[0].logical_type(), None);
    assert_eq!(leaves[0].converted_type(), Some(ConvertedType::UTF8));
    assert_eq!(
        leaves[2].logical_type(),
        Some(&LogicalType::integer(8, true))
    );
    assert_eq!(leaves[2].converted_type(), Some(ConvertedType::INT_8));
}

#[test]
fn statistics_as_other_writers_write_them() {
    let edit = |stats: Vec<(i16, V)>| {
        let (_, mut tree) = small_tree();
        let meta = column_meta_data(&mut tree, 0, 2);
        *get(meta, 12) = V::Struct(stats);
        let md = decode_tree(&tree).unwrap();
        md.row_groups()[0].column(2).statistics().cloned().unwrap()
    };
    let bytes = |b: &[u8]| V::Binary(b.to_vec());

    // Too short for an INT32: min and max are dropped, the counts kept.
    let s = edit(vec![
        (3, V::I64(4)),
        (5, bytes(&[1, 2, 3, 4])),
        (6, bytes(&[1, 2])),
    ]);
    assert_eq!((s.min(), s.max(), s.null_count()), (None, None, Some(4)));
    // Too long: cut to the width.
    let s = edit(vec![(5, bytes(&[1, 0, 0, 0, 9, 9])), (6, bytes(&[0; 4]))]);
    assert_eq!(s.max_bytes(), Some(&[1, 0, 0, 0][..]));
    assert!(
        s.max_is_exact() && s.min_is_exact(),
        "numbers are exact by default"
    );
    // Negative counts are unknown.
    let s = edit(vec![(3, V::I64(-1)), (4, V::I64(-2)), (9, V::I64(-3))]);
    let counts = (s.null_count(), s.distinct_count(), s.nan_count());
    assert_eq!(counts, (None, None, None));
    // Only the deprecated fields, as old writers write them.
    let s = edit(vec![
        (1, bytes(&9i32.to_le_bytes())),
        (2, bytes(&[0xff; 4])),
    ]);
    assert_eq!(s.min_max_encoding(), MinMaxEncoding::DeprecatedOnly);
    assert_eq!(s.min_bytes(), Some(&(-1i32).to_le_bytes()[..]));
    assert_eq!(s.max_bytes(), Some(&9i32.to_le_bytes()[..]));
    // The new fields win over the deprecated ones.
    let s = edit(vec![
        (1, bytes(&[0; 4])),
        (5, bytes(&[5, 0, 0, 0])),
        (7, V::Bool(false)),
    ]);
    assert_eq!(s.min_max_encoding(), MinMaxEncoding::CurrentAndDeprecated);
    assert_eq!(
        (s.max_bytes(), s.max_is_exact()),
        (Some(&[5, 0, 0, 0][..]), false)
    );

    // Byte arrays are bounds unless flagged exact.
    let (_, mut tree) = small_tree();
    *get(column_meta_data(&mut tree, 0, 0), 12) = V::Struct(vec![
        (5, bytes(b"zz")),
        (6, bytes(b"aa")),
        (8, V::Bool(true)),
    ]);
    let md = decode_tree(&tree).unwrap();
    let s = md.row_groups()[0].column(0).statistics().unwrap();
    assert!(s.min_is_exact() && !s.max_is_exact());
}

#[test]
fn statistics_exactness_flags_read_and_write_as_they_are() {
    // Columns `a` (BYTE_ARRAY), `b` (INT64) and `c` (INT32).
    let values: [(&[u8], &[u8]); 3] = [
        (b"aa", b"zz"),
        (&(-5i64).to_le_bytes(), &7i64.to_le_bytes()),
        (&(-3i32).to_le_bytes(), &9i32.to_le_bytes()),
    ];
    let flags = [None, Some(false), Some(true)];
    for (col, (min, max)) in values.into_iter().enumerate() {
        let assumed = col != 0;
        for (min_flag, max_flag) in flags.iter().flat_map(|&a| flags.map(|b| (a, b))) {
            let mut fields = vec![(5, V::Binary(max.to_vec())), (6, V::Binary(min.to_vec()))];
            fields.extend(max_flag.map(|b| (7, V::Bool(b))));
            fields.extend(min_flag.map(|b| (8, V::Bool(b))));
            let (_, mut tree) = small_tree();
            *get(column_meta_data(&mut tree, 0, col), 12) = V::Struct(fields.clone());
            let md = decode_tree(&tree).unwrap();
            let s = md.row_groups()[0]
                .column(col)
                .statistics()
                .cloned()
                .unwrap();
            let what = format!("column {col}, flags {min_flag:?} {max_flag:?}");
            assert_eq!(
                (s.raw_min_is_exact(), s.raw_max_is_exact()),
                (min_flag, max_flag),
                "{what}"
            );
            assert_eq!(
                (s.min_is_exact(), s.max_is_exact()),
                (min_flag.unwrap_or(assumed), max_flag.unwrap_or(assumed)),
                "{what}"
            );

            // Written back as read: absent flags stay absent.
            let mut out = Vec::new();
            encode_statistics(&mut crate::thrift::StructEncoder::new(&mut out), &s);
            assert_eq!(
                format!("{:?}", parse(&out)),
                format!("{fields:?}"),
                "{what}"
            );
            let mut bytes = Vec::new();
            encode_footer_body(
                &mut bytes,
                md.properties(),
                md.schema(),
                md.row_groups(),
                true,
            )
            .unwrap();
            let again = decode_footer_body(&bytes, &MetadataOptions::new()).unwrap();
            let t = again.row_groups()[0].column(col).statistics();
            assert_eq!(t, Some(&s), "{what}");
        }
    }
}

#[test]
fn malformed_structure_is_an_error() {
    let message = |tree: &[(i16, V)]| decode_tree(tree).unwrap_err().to_string();

    let (_, mut tree) = small_tree();
    let row_group = fields_of(&mut items_of(get(&mut tree, 4))[0]);
    items_of(get(row_group, 1)).pop();
    assert!(
        message(&tree)
            .contains("Column count mismatch. Schema has 3 columns while Row Group has 2"),
        "{}",
        message(&tree)
    );

    let (_, mut tree) = small_tree();
    tree.retain(|(id, _)| *id != 3);
    assert!(message(&tree).contains("FileMetaData.num_rows"));

    let (_, mut tree) = small_tree();
    *get(column_meta_data(&mut tree, 0, 1), 1) = V::I32(1);
    assert!(
        message(&tree).contains("row group 0, column 1"),
        "{}",
        message(&tree)
    );

    let (_, mut tree) = small_tree();
    column_meta_data(&mut tree, 0, 2).retain(|(id, _)| *id != 4);
    assert!(message(&tree).contains("ColumnMetaData.codec"));

    let (_, mut tree) = small_tree();
    let row_group = fields_of(&mut items_of(get(&mut tree, 4))[0]);
    let chunk = fields_of(&mut items_of(get(row_group, 1))[0]);
    chunk.push((8, V::Struct(Vec::new())));
    assert!(matches!(
        (decode_tree(&tree)).as_ref().map_err(|e| e.kind()),
        Err(crate::errors::ParquetErrorKind::NYI(_))
    ));

    // A root that claims more children than there are elements.
    let (_, mut tree) = small_tree();
    *get(fields_of(&mut items_of(get(&mut tree, 2))[0]), 5) = V::I32(99);
    assert!(message(&tree).contains("children"), "{}", message(&tree));

    // Column orders that do not match the leaves.
    let (_, mut tree) = small_tree();
    items_of(get(&mut tree, 7)).pop();
    assert!(message(&tree).contains("Column order length mismatch"));

    // A missing file offset is 0; a missing `meta_data` is an error.
    let (original, mut tree) = small_tree();
    let row_group = fields_of(&mut items_of(get(&mut tree, 4))[0]);
    let chunk = fields_of(&mut items_of(get(row_group, 1))[0]);
    chunk.retain(|(id, _)| *id != 2);
    assert_eq!(
        decode_tree(&tree).unwrap().row_groups(),
        original.row_groups()
    );
    let row_group = fields_of(&mut items_of(get(&mut tree, 4))[0]);
    fields_of(&mut items_of(get(row_group, 1))[0]).retain(|(id, _)| *id != 3);
    assert!(message(&tree).contains("ColumnChunk.meta_data"));
}

#[test]
fn page_index_quirks_and_errors() {
    // An unknown boundary order is UNORDERED; values are cut to the width.
    let mut builder = ColumnIndexBuilder::new(PhysicalType::INT32);
    builder.append(
        false,
        &1i32.to_le_bytes(),
        &5i32.to_le_bytes(),
        Some(0),
        None,
    );
    builder.append(true, &[], &[], Some(3), None);
    builder.set_boundary_order(BoundaryOrder::ASCENDING);
    let index = builder.build().unwrap();
    let mut bytes = Vec::new();
    encode_column_index(&mut bytes, &index).unwrap();
    let mut tree = parse(&bytes);
    *get(&mut tree, 4) = V::I32(7);
    items_of(get(&mut tree, 2))[0] = V::Binary(vec![1, 0, 0, 0, 0xee]);
    items_of(get(&mut tree, 3))[1] = V::Binary(b"garbage of a null page".to_vec());
    let decoded =
        decode_column_index(&emit(&tree, Quirks::default()), PhysicalType::INT32).unwrap();
    assert_eq!(decoded.boundary_order(), BoundaryOrder::UNORDERED);
    assert_eq!(decoded.min_value(0), index.min_value(0));
    assert_eq!(decoded.max_value(1), None);
    let mut expected = index.clone();
    expected.boundary_order = BoundaryOrder::UNORDERED;
    assert_eq!(decoded, expected);

    // A short value, lists of different lengths, histograms that do not
    // divide into the pages.
    items_of(get(&mut tree, 2))[0] = V::Binary(vec![1, 0]);
    assert!(decode_column_index(&emit(&tree, Quirks::default()), PhysicalType::INT32).is_err());
    let mut tree = parse(&bytes);
    items_of(get(&mut tree, 3)).pop();
    assert!(decode_column_index(&emit(&tree, Quirks::default()), PhysicalType::INT32).is_err());
    let mut tree = parse(&bytes);
    tree.push((6, V::List(ElementType::I64, vec![V::I64(1); 3])));
    assert!(decode_column_index(&emit(&tree, Quirks::default()), PhysicalType::INT32).is_err());

    // Locations that are negative, outside the buffer, column-only, offset-only,
    // partial leaves, or dimension-mismatched.
    let (props, schema, mut row_groups) = small_file();
    let footer = DecodedFooter::new(
        props.clone(),
        Arc::clone(&schema),
        row_groups.clone().into(),
    );
    let empty_set = decode_page_indexes(&footer, &[], 0).unwrap();
    assert!(empty_set.is_empty());
    assert!(empty_set.column_indexes().is_none() && empty_set.offset_indexes().is_none());

    // Mismatched row-group column count is rejected.
    let bad_rg = RowGroupMetadata::default();
    let bad_footer = DecodedFooter::new(props.clone(), Arc::clone(&schema), vec![bad_rg].into());
    assert!(decode_page_indexes(&bad_footer, &bytes, 0).is_err());

    row_groups[0]
        .column_mut(2)
        .set_column_index_offset(Some(-1));
    row_groups[0].column_mut(2).set_column_index_length(Some(4));
    let footer = DecodedFooter::new(
        props.clone(),
        Arc::clone(&schema),
        row_groups.clone().into(),
    );
    assert!(decode_page_indexes(&footer, &bytes, 0).is_err());
    row_groups[0]
        .column_mut(2)
        .set_column_index_offset(Some(100));
    let footer = DecodedFooter::new(
        props.clone(),
        Arc::clone(&schema),
        row_groups.clone().into(),
    );
    let err = decode_page_indexes(&footer, &bytes, 101).unwrap_err();
    assert!(
        matches!(err.kind(), crate::errors::ParquetErrorKind::EOF(_)),
        "{err}"
    );
    row_groups[0]
        .column_mut(2)
        .set_column_index_length(Some(bytes.len() as i32));
    let footer = DecodedFooter::new(
        props.clone(),
        Arc::clone(&schema),
        row_groups.clone().into(),
    );
    let mut file = vec![0; 100];
    file.extend_from_slice(&bytes);
    let col_only = decode_page_indexes(&footer, &file, 0).unwrap();
    assert_eq!(col_only.column_index(0, 2), Some(&index));
    assert!(col_only.column_index(0, 0).is_none() && col_only.offset_indexes().is_none());

    // Offset-only on a single leaf.
    let mut oi_builder = OffsetIndexBuilder::new();
    oi_builder.append(4, 16, 10, None);
    let offset_idx = oi_builder.build();
    let mut oi_bytes = Vec::new();
    encode_offset_index(&mut oi_bytes, &offset_idx).unwrap();
    let (_, _, mut oi_rgs) = small_file();
    oi_rgs[0].column_mut(1).set_offset_index_offset(Some(50));
    oi_rgs[0]
        .column_mut(1)
        .set_offset_index_length(Some(oi_bytes.len() as i32));
    let oi_footer = DecodedFooter::new(props, schema, oi_rgs.into());
    let oi_only = decode_page_indexes(&oi_footer, &oi_bytes, 50).unwrap();
    assert!(oi_only.column_indexes().is_none());
    assert_eq!(oi_only.offset_index(0, 1), Some(&offset_idx));
    assert!(oi_only.offset_index(0, 0).is_none());
    // Truncated input rejects without returning a partial set.
    assert!(decode_page_indexes(&oi_footer, &oi_bytes[..oi_bytes.len() - 1], 50).is_err());
}

#[test]
fn footer_location_checks() {
    let mut file = b"PAR1".to_vec();
    file.extend_from_slice(&[0xaa; 20]);
    file.extend_from_slice(&20u32.to_le_bytes());
    file.extend_from_slice(b"PAR1");
    let len = file.len() as u64;

    let location = locate_footer(&file, len).unwrap();
    assert_eq!(location.metadata_range(), 4..24);
    assert_eq!(location.footer_len(), 28);
    assert_eq!(location.metadata_in(&file[4..]), Some(&[0xaa; 20][..]));
    assert_eq!(location.metadata_in(&file[5..]), None);
    let location = locate_footer(&file[file.len() - 8..], len).unwrap();
    assert_eq!(location.metadata_offset(), 4);

    assert!(matches!(
        (locate_footer(&file[..7], len))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(crate::errors::ParquetErrorKind::EOF(_))
    ));
    assert!(
        locate_footer(&file, len - 1).is_err(),
        "tail longer than the file"
    );
    let mut bad = file.clone();
    bad[len as usize - 1] = b'X';
    assert!(locate_footer(&bad, len).is_err());
    bad[len as usize - 1] = b'E';
    assert!(matches!(
        (locate_footer(&bad, len)).as_ref().map_err(|e| e.kind()),
        Err(crate::errors::ParquetErrorKind::NYI(_))
    ));
    let mut long = file.clone();
    long[24..28].copy_from_slice(&21u32.to_le_bytes());
    assert!(
        locate_footer(&long, len).is_err(),
        "no room for the leading magic"
    );
    long[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(locate_footer(&long, len).is_err());
    assert!(matches!(
        (decode_footer(&long, &MetadataOptions::new()))
            .as_ref()
            .map_err(|e| e.kind()),
        Err(crate::errors::ParquetErrorKind::EOF(_))
    ));
}

/// The largest footer length in a file past 4 GiB: its length and tail do
/// not fit a 32-bit `usize`, which `locate_footer` reports rather than
/// `footer_len` overflowing.
#[test]
fn a_footer_of_u32_max_bytes_is_located_without_overflow() {
    let tail = [u32::MAX.to_le_bytes().as_slice(), PARQUET_MAGIC].concat();
    let file_len = 5u64 << 30;
    let location = locate_footer(&tail, file_len);
    if cfg!(target_pointer_width = "32") {
        assert!(location.is_err());
        return;
    }
    let location = location.unwrap();
    assert_eq!(
        location.footer_len() as u64,
        u64::from(u32::MAX) + FOOTER_TAIL_LEN as u64
    );
    assert_eq!(
        location.metadata_range(),
        file_len - 8 - u64::from(u32::MAX)..file_len - 8
    );
    assert_eq!(location.metadata_in(&tail), None);
}

/// A column index of `pages` null pages, each without a min or max.
fn null_pages_column_index(pages: usize) -> Vec<u8> {
    let mut b = vec![0x19, 0xf1];
    varint(&mut b, pages as u64);
    b.extend(std::iter::repeat_n(1u8, pages));
    for _ in 0..2 {
        b.extend([0x19, 0xf8]);
        varint(&mut b, pages as u64);
        b.extend(std::iter::repeat_n(0u8, pages));
    }
    b.extend([0x15, 0x00, 0x00]);
    b
}

/// The schema of `n` required leaves `c0`, `c1`, ... of type `t`.
fn flat_schema(t: PhysicalType, n: usize) -> Arc<SchemaDescriptor> {
    let fields = (0..n)
        .map(|i| {
            PrimitiveType::builder(&format!("c{i}"), t)
                .with_repetition(Repetition::REQUIRED)
                .build()
                .unwrap()
                .into()
        })
        .collect();
    let root = GroupType::builder("schema")
        .with_fields(fields)
        .build()
        .unwrap();
    Arc::new(SchemaDescriptor::new(root))
}

/// 400 row groups whose one chunk all name the same column index of 100 000
/// null pages: before the ranges were checked, each chunk decoded it again,
/// 645 MB at the peak for 314 kB of input.
#[test]
fn overlapping_page_index_ranges_are_rejected() {
    let index = null_pages_column_index(100_000);
    let chunk = ColumnChunkMetadata::new()
        .with_column_index_offset(Some(0))
        .with_column_index_length(Some(index.len() as i32));
    let row_groups: Vec<_> = (0..400)
        .map(|_| RowGroupMetadata::from_columns([chunk.clone()]))
        .collect();
    let schema = flat_schema(PhysicalType::INT32, 1);
    let props = FileProperties::new(1, 0, None, None, None);
    let mut footer = Vec::new();
    encode_footer_body(&mut footer, &props, &schema, &row_groups, false).unwrap();
    let decoded = decode_footer_body(&footer, &MetadataOptions::new()).unwrap();
    let input = footer.len() + index.len();
    let start = std::time::Instant::now();
    let (result, peak) = peak_allocation(|| decode_page_indexes(&decoded, &index, 0));
    eprintln!(
        "shared column index: {input} bytes in, peak {peak} bytes, {:?}",
        start.elapsed()
    );
    let err = result.unwrap_err().to_string();
    assert!(err.contains("overlap"), "{err}");
    assert!(peak <= allocation_bound(input), "{peak} bytes for {input}");

    // Small indexes of the three columns of a row group, laid out in the
    // order of the chunks or not.
    let (props, schema, row_groups) = small_file();
    let mut builder = ColumnIndexBuilder::new(PhysicalType::INT32);
    builder.append(true, &[], &[], Some(3), None);
    let column_index = builder.build().unwrap();
    let mut column_bytes = Vec::new();
    encode_column_index(&mut column_bytes, &column_index).unwrap();
    let mut builder = OffsetIndexBuilder::new();
    builder.append(4, 10, 10, None);
    let offset_index = builder.build();
    let mut offset_bytes = Vec::new();
    encode_offset_index(&mut offset_bytes, &offset_index).unwrap();
    let (c, o) = (column_bytes.len() as u64, offset_bytes.len() as u64);
    let file = [column_bytes, offset_bytes.repeat(3)].concat();
    // The offset index of each column, and the column index of column 2.
    let decode = |offsets: [u64; 3], column_index: u64| {
        let mut row_groups = row_groups.clone();
        for (col, offset) in offsets.into_iter().enumerate() {
            let mut chunk = row_groups[0].column_mut(col);
            chunk.set_offset_index_offset(Some(offset as i64));
            chunk.set_offset_index_length(Some(o as i32));
        }
        row_groups[0]
            .column_mut(2)
            .set_column_index_offset(Some(column_index as i64));
        row_groups[0]
            .column_mut(2)
            .set_column_index_length(Some(c as i32));
        let footer = DecodedFooter::new(props.clone(), Arc::clone(&schema), row_groups.into());
        decode_page_indexes(&footer, &file, 0)
    };
    let check = |indexes: PageIndexSet| {
        let offsets = indexes.offset_indexes().unwrap();
        assert!(
            offsets
                .row_group(0)
                .iter()
                .all(|i| i.as_ref() == Some(&offset_index))
        );
        assert_eq!(indexes.column_index(0, 2), Some(&column_index));
    };
    check(decode([c, c + o, c + 2 * o], 0).unwrap());
    check(decode([c + 2 * o, c, c + o], 0).unwrap());
    for (offsets, column_index) in [
        // Two chunks share an offset index.
        ([c, c + o, c], 0),
        ([c + o, c, c + o], 0),
        // An offset index overlaps another, or the column index.
        ([c, c + o, c + o + 1], 0),
        ([c, c + o, c + 2 * o], c + o - 1),
        ([c - 1, c + o, c + 2 * o], 0),
    ] {
        let err = decode(offsets, column_index).unwrap_err().to_string();
        assert!(
            err.contains("overlap"),
            "{offsets:?}, {column_index}: {err}"
        );
    }
}

/// A schema that comes again after the row groups were decoded against the
/// first one: an INT64 leaf with 4-byte statistics, or a row group of one
/// chunk under a schema of three leaves.
#[test]
fn a_field_that_occurs_twice_is_an_error() {
    let chunk = ColumnChunkMetadata::new()
        .with_num_values(10)
        .with_statistics(Some(
            Statistics::new(Some(StatValue::from(1i32)), Some(StatValue::from(5i32)))
                .with_null_count(Some(0)),
        ));
    let row_group = RowGroupMetadata::from_columns([chunk]).with_num_rows(10);
    let tree_of = |schema: Arc<SchemaDescriptor>, row_groups: &[RowGroupMetadata]| {
        let mut bytes = Vec::new();
        let props = FileProperties::new(1, 10, None, None, None);
        encode_footer_body(&mut bytes, &props, &schema, row_groups, false).unwrap();
        parse(&bytes)
    };
    let tree = tree_of(flat_schema(PhysicalType::INT32, 1), &[row_group]);
    assert!(decode_tree(&tree).is_ok());
    for leaves in [1, 3] {
        let mut lying = tree.clone();
        let mut other = tree_of(flat_schema(PhysicalType::INT64, leaves), &[]);
        lying.push((2, get(&mut other, 2).clone()));
        let err = decode_tree(&lying).unwrap_err().to_string();
        assert!(err.contains("twice"), "{leaves} leaves: {err}");
    }

    // A `ColumnMetaData` again in a chunk, which used to merge into the
    // first, and a field again in each struct.
    let (original, tree) = small_tree();
    type Edit = fn(&mut Vec<(i16, V)>);
    let edits: [(&str, Edit); 8] = [
        ("FileMetaData.num_rows", |t| t.push((3, V::I64(5)))),
        ("FileMetaData.created_by", |t| {
            t.push((6, V::Binary(b"a".to_vec())));
            t.push((6, V::Binary(b"b".to_vec())));
        }),
        ("SchemaElement.name", |t| {
            fields_of(&mut items_of(get(t, 2))[1]).push((4, V::Binary(b"z".to_vec())));
        }),
        ("RowGroup.num_rows", |t| {
            fields_of(&mut items_of(get(t, 4))[0]).push((3, V::I64(1)));
        }),
        ("ColumnChunk.meta_data", |t| {
            let row_group = fields_of(&mut items_of(get(t, 4))[0]);
            let chunk = fields_of(&mut items_of(get(row_group, 1))[1]);
            let mut meta = get(chunk, 3).clone();
            *get(fields_of(&mut meta), 5) = V::I64(99);
            chunk.push((3, meta));
        }),
        ("ColumnMetaData.codec", |t| {
            column_meta_data(t, 0, 1).push((4, V::I32(1)));
        }),
        ("Statistics.null_count", |t| {
            fields_of(get(column_meta_data(t, 0, 1), 12)).push((3, V::I64(2)));
        }),
        ("a LogicalType member", |t| {
            let timestamp = get(fields_of(&mut items_of(get(t, 2))[2]), 10);
            let member = fields_of(timestamp)[0].clone();
            fields_of(timestamp).push(member);
        }),
    ];
    for (what, edit) in edits {
        let mut lying = tree.clone();
        edit(&mut lying);
        let err = decode_tree(&lying).unwrap_err().to_string();
        assert!(err.contains("twice"), "{what}: {err}");
        if what.starts_with("FileMetaData") {
            let summary = decode_file_summary(&emit(&lying, Quirks::default()));
            assert!(summary.is_err(), "{what}");
        }
    }

    // In the page index.
    let mut builder = ColumnIndexBuilder::new(PhysicalType::INT32);
    builder.append(true, &[], &[], Some(3), None);
    let mut bytes = Vec::new();
    encode_column_index(&mut bytes, &builder.build().unwrap()).unwrap();
    let mut tree = parse(&bytes);
    tree.push((4, V::I32(1)));
    let err = decode_column_index(&emit(&tree, Quirks::default()), PhysicalType::INT32);
    assert!(err.unwrap_err().to_string().contains("twice"));
    let mut builder = OffsetIndexBuilder::new();
    builder.append(4, 10, 10, None);
    let mut bytes = Vec::new();
    encode_offset_index(&mut bytes, &builder.build()).unwrap();
    let mut tree = parse(&bytes);
    let mut location = items_of(get(&mut tree, 1))[0].clone();
    fields_of(&mut location).push((1, V::I64(8)));
    items_of(get(&mut tree, 1))[0] = location;
    let err = decode_offset_index(&emit(&tree, Quirks::default()));
    assert!(err.unwrap_err().to_string().contains("twice"));

    // Fields this crate does not read may repeat: they are skipped.
    let (_, mut tree) = small_tree();
    tree.extend([
        (1000, V::I32(1)),
        (1000, V::I32(2)),
        (-3, V::I32(3)),
        (-3, V::I32(4)),
    ]);
    assert_same_footer(&decode_tree(&tree).unwrap(), &original, "unknown fields");
}

/// Level histograms whose length is not that of the levels of their leaf
/// are dropped, in the column chunk and in the column index; the rest is
/// kept.
#[test]
fn level_histograms_of_another_length_than_the_leaf_are_dropped() {
    let list = |values: &[i64]| {
        V::List(
            ElementType::I64,
            values.iter().map(|&v| V::I64(v)).collect(),
        )
    };
    let (original, mut tree) = small_tree();
    // The leaves are optional fields of the root: levels 0 and 1 of
    // definition, level 0 of repetition.
    let mut set = |col: usize, rep: &[i64], def: &[i64]| {
        let meta = column_meta_data(&mut tree, 0, col);
        meta.retain(|(id, _)| *id != 16);
        meta.push((
            16,
            V::Struct(vec![(1, V::I64(7)), (2, list(rep)), (3, list(def))]),
        ));
    };
    set(0, &[4], &[1, 3]);
    set(1, &[4, 0], &[1, 3, 0]);
    set(2, &[], &[4]);
    let md = decode_tree(&tree).unwrap();
    let histograms = |c: ColumnChunkRef<'_>| {
        (
            c.repetition_level_histogram().map(<[_]>::to_vec),
            c.definition_level_histogram().map(<[_]>::to_vec),
        )
    };
    let rg = &md.row_groups()[0];
    assert_eq!(histograms(rg.column(0)), (Some(vec![4]), Some(vec![1, 3])));
    for col in 1..rg.num_columns() {
        let got = rg.column(col);
        assert_eq!(histograms(got), (None, None));
        let mut want = original.row_groups()[0].column(col).to_owned();
        want.set_unencoded_byte_array_data_bytes(Some(7));
        assert_eq!(got.to_owned(), want);
    }

    // A column index of two pages of the INT32 leaf `c`, with histograms
    // of `rep` and `def` levels per page.
    let (props, schema, mut row_groups) = small_file();
    let index_of = |rep: usize, def: usize| {
        let mut builder = ColumnIndexBuilder::new(PhysicalType::INT32);
        for page in 0..2 {
            builder.append(false, &[0; 4], &[1, 0, 0, 0], Some(page), None);
            builder.append_histograms(Some(vec![5; rep].as_slice()), Some(vec![6; def].as_slice()));
        }
        builder.build().unwrap()
    };
    for (rep, def, fits) in [
        (1, 2, (true, true)),
        (2, 3, (false, false)),
        (1, 1, (true, false)),
    ] {
        let index = index_of(rep, def);
        let mut bytes = Vec::new();
        encode_column_index(&mut bytes, &index).unwrap();
        row_groups[0].column_mut(2).set_column_index_offset(Some(0));
        row_groups[0]
            .column_mut(2)
            .set_column_index_length(Some(bytes.len() as i32));
        let footer = DecodedFooter::new(
            props.clone(),
            Arc::clone(&schema),
            row_groups.clone().into(),
        );
        let decoded_indexes = decode_page_indexes(&footer, &bytes, 0).unwrap();
        let got = decoded_indexes.column_index(0, 2).cloned().unwrap();
        let mut want = index.clone();
        if !fits.0 {
            want.repetition_level_histograms = None;
        }
        if !fits.1 {
            want.definition_level_histograms = None;
        }
        let leaf = &schema.columns()[2];
        assert_eq!(decode_leaf_column_index(&bytes, leaf).unwrap(), want);
        assert_eq!(got, want, "{rep} and {def} levels a page");
        assert_eq!(
            decode_column_index(&bytes, PhysicalType::INT32).unwrap(),
            index
        );
    }
}

/// More row groups than an `i16` holds, so that no ordinals are written.
#[test]
fn many_row_groups() {
    let (props, schema, row_groups) = small_file();
    let row_group = row_groups[0].clone().with_ordinal(None);
    let row_groups = vec![row_group; 33_000];
    let mut bytes = Vec::new();
    encode_footer(&mut bytes, &props, &schema, &row_groups, false).unwrap();
    let footer = decode_footer(&bytes, &MetadataOptions::new()).unwrap();
    assert_eq!(footer.row_groups(), &row_groups[..]);
    assert_eq!(
        decode_file_summary(footer_of(&bytes))
            .unwrap()
            .num_row_groups(),
        33_000
    );
}

#[test]
fn row_group_total_compressed_size_preserved_across_eager_lazy_and_view() {
    let (original, base_tree) = small_tree();
    let chunk_sum = original.row_group(0).compressed_size();
    assert_eq!(chunk_sum, 240);
    assert_eq!(original.row_group(0).total_compressed_size(), Some(240));

    let decode_both = |tree: &[(i16, V)]| -> (DecodedFooter, ThriftFooter) {
        let bytes = emit(tree, Quirks::default());
        let eager = decode_footer_body(&bytes, &MetadataOptions::new()).unwrap();
        let lazy =
            decode_lazy_footer_body(bytes.into_boxed_slice(), MetadataOptions::new()).unwrap();
        (eager, lazy)
    };

    // 1. Custom value distinct from the column-chunk sum is preserved verbatim.
    let mut custom = base_tree.clone();
    let rg_fields = fields_of(&mut items_of(get(&mut custom, 4))[0]);
    *get(rg_fields, 6) = V::I64(12_345);
    let (eager, lazy) = decode_both(&custom);
    assert_eq!(eager.row_group(0).total_compressed_size(), Some(12_345));
    assert_eq!(eager.row_group(0).compressed_size(), chunk_sum);
    assert_eq!(
        lazy.row_group_summary(0).total_compressed_size(),
        Some(12_345)
    );
    assert_eq!(
        FooterView::from_eager(&eager)
            .row_group(0)
            .total_compressed_size(),
        Some(12_345)
    );
    assert_eq!(
        FooterView::from_lazy(&lazy)
            .row_group(0)
            .total_compressed_size(),
        Some(12_345)
    );
    assert_eq!(lazy.decoded_chunk_count(), 0);
    assert_eq!(lazy.materialize().unwrap().row_groups(), eager.row_groups());

    // 2. Omitted field 6 decodes as `None` in eager, lazy, view, and materialize.
    let mut omitted = base_tree.clone();
    let rg_fields = fields_of(&mut items_of(get(&mut omitted, 4))[0]);
    rg_fields.retain(|(id, _)| *id != 6);
    let (eager, lazy) = decode_both(&omitted);
    assert_eq!(eager.row_group(0).total_compressed_size(), None);
    assert_eq!(eager.row_group(0).compressed_size(), chunk_sum);
    assert_eq!(lazy.row_group_summary(0).total_compressed_size(), None);
    assert_eq!(
        FooterView::from_eager(&eager)
            .row_group(0)
            .total_compressed_size(),
        None
    );
    assert_eq!(
        FooterView::from_lazy(&lazy)
            .row_group(0)
            .total_compressed_size(),
        None
    );
    assert_eq!(lazy.decoded_chunk_count(), 0);
    assert_eq!(lazy.materialize().unwrap().row_groups(), eager.row_groups());

    // 3. Negative value is preserved as `Some(-42)`, not conflated with `None`.
    let mut negative = base_tree.clone();
    let rg_fields = fields_of(&mut items_of(get(&mut negative, 4))[0]);
    *get(rg_fields, 6) = V::I64(-42);
    let (eager, lazy) = decode_both(&negative);
    assert_eq!(eager.row_group(0).total_compressed_size(), Some(-42));
    assert_eq!(lazy.row_group_summary(0).total_compressed_size(), Some(-42));
    assert_eq!(lazy.decoded_chunk_count(), 0);
    assert_eq!(lazy.materialize().unwrap().row_groups(), eager.row_groups());

    // 4. Wrong wire type (I32 instead of I64) is skipped and reads as `None`.
    let mut wrong_type = base_tree.clone();
    let rg_fields = fields_of(&mut items_of(get(&mut wrong_type, 4))[0]);
    *get(rg_fields, 6) = V::I32(99);
    let (eager, lazy) = decode_both(&wrong_type);
    assert_eq!(eager.row_group(0).total_compressed_size(), None);
    assert_eq!(lazy.row_group_summary(0).total_compressed_size(), None);
    assert_eq!(lazy.decoded_chunk_count(), 0);

    // 5. Duplicate field 6 is rejected in both eager and lazy decoders.
    let mut dup = base_tree;
    fields_of(&mut items_of(get(&mut dup, 4))[0]).push((6, V::I64(1)));
    let dup_bytes = emit(&dup, Quirks::default());
    let eager_err = decode_footer_body(&dup_bytes, &MetadataOptions::new())
        .unwrap_err()
        .to_string();
    let lazy_err = decode_lazy_footer_body(dup_bytes.into_boxed_slice(), MetadataOptions::new())
        .unwrap_err()
        .to_string();
    assert!(eager_err.contains("twice"), "{eager_err}");
    assert!(lazy_err.contains("twice"), "{lazy_err}");
}

#[test]
fn geospatial_statistics_quirks_skip_and_lazy_parity() {
    use crate::geospatial::{BoundingBox, GeospatialStatistics};

    let with_geo = |gs: V, quirks: Quirks| {
        let (_, mut tree) = small_tree();
        let meta = column_meta_data(&mut tree, 0, 0);
        meta.push((17, gs));
        emit(&tree, quirks)
    };

    // Full XYZM bbox + types across canonical and quirky encodings.
    let full_bbox = vec![
        (1, V::Double(170.0)),
        (2, V::Double(-170.0)),
        (3, V::Double(-45.0)),
        (4, V::Double(45.0)),
        (5, V::Double(-0.0)),
        (6, V::Double(1000.0)),
        (7, V::Double(f64::NEG_INFINITY)),
        (8, V::Double(f64::NAN)),
    ];
    let full_gs = V::Struct(vec![
        (1, V::Struct(full_bbox.clone())),
        (
            2,
            V::List(
                ElementType::I32,
                vec![V::I32(1), V::I32(1001), V::I32(2002)],
            ),
        ),
    ]);
    let want_bbox = BoundingBox::new(170.0, -170.0, -45.0, 45.0)
        .with_z_range(-0.0, 1000.0)
        .with_m_range(f64::NEG_INFINITY, f64::NAN);
    let want_full = GeospatialStatistics::new(Some(want_bbox), Some(vec![1, 1001, 2002]));

    for quirks in [
        Quirks::default(),
        Quirks {
            reverse: true,
            unknown_fields: true,
            long_headers: true,
            ..Quirks::default()
        },
    ] {
        let raw = with_geo(full_gs.clone(), quirks);
        let eager = decode_footer_body(&raw, &MetadataOptions::new()).unwrap();
        assert_eq!(
            eager.row_group(0).column(0).geospatial_statistics(),
            Some(&want_full)
        );

        // Lazy footer parity (single column + full materialization).
        let lazy = decode_lazy_footer_body(raw.clone().into_boxed_slice(), MetadataOptions::new())
            .unwrap();
        assert_eq!(
            lazy.decode_column(0, 0).unwrap().geospatial_statistics(),
            Some(&want_full)
        );
        assert_same_footer(&lazy.materialize().unwrap(), &eager, "lazy geo full");

        // Skip geospatial statistics while keeping statistics and encoding_stats.
        let skip_geo = MetadataOptions::new().with_skip_geospatial_statistics(true);
        let skipped = decode_footer_body(&raw, &skip_geo).unwrap();
        assert_eq!(skipped.row_group(0).column(0).geospatial_statistics(), None);
        assert!(skipped.row_group(0).column(0).statistics().is_some());
        assert!(skipped.row_group(0).column(0).encoding_stats().is_some());

        let lazy_skip = decode_lazy_footer_body(raw.into_boxed_slice(), skip_geo).unwrap();
        assert_eq!(
            lazy_skip
                .decode_column(0, 0)
                .unwrap()
                .geospatial_statistics(),
            None
        );
        assert_same_footer(&lazy_skip.materialize().unwrap(), &skipped, "lazy geo skip");
    }

    // Missing any required BoundingBox coordinate (1..=4) is an error.
    for (drop_id, field_name) in [
        (1, "BoundingBox.xmin"),
        (2, "BoundingBox.xmax"),
        (3, "BoundingBox.ymin"),
        (4, "BoundingBox.ymax"),
    ] {
        let mut bb = full_bbox.clone();
        bb.retain(|(id, _)| *id != drop_id);
        let raw = with_geo(V::Struct(vec![(1, V::Struct(bb))]), Quirks::default());
        let err = decode_footer_body(&raw, &MetadataOptions::new())
            .unwrap_err()
            .to_string();
        assert!(err.contains(field_name), "expected {field_name}: {err}");
    }

    // Partial Z (zmin XOR zmax) and partial M (mmin XOR mmax) are silently dropped.
    let base_xy = BoundingBox::new(1.0, 2.0, 3.0, 4.0);
    for extra in [
        vec![(5, V::Double(10.0))],
        vec![(6, V::Double(20.0))],
        vec![(7, V::Double(30.0))],
        vec![(8, V::Double(40.0))],
        vec![(5, V::Double(10.0)), (8, V::Double(40.0))],
    ] {
        let mut bb = vec![
            (1, V::Double(1.0)),
            (2, V::Double(2.0)),
            (3, V::Double(3.0)),
            (4, V::Double(4.0)),
        ];
        bb.extend(extra);
        for quirks in [
            Quirks::default(),
            Quirks {
                reverse: true,
                ..Quirks::default()
            },
        ] {
            let raw = with_geo(V::Struct(vec![(1, V::Struct(bb.clone()))]), quirks);
            let md = decode_footer_body(&raw, &MetadataOptions::new()).unwrap();
            let got = md.row_group(0).column(0).geospatial_statistics().unwrap();
            assert_eq!(got.bbox(), Some(&base_xy));
        }
    }

    // Empty geospatial_types list (canonical 0x05 and fastparquet 0x00) normalizes to None,
    // while the empty GeospatialStatistics struct itself is preserved.
    for quirks in [
        Quirks::default(),
        Quirks {
            zero_empty_lists: true,
            ..Quirks::default()
        },
    ] {
        let raw = with_geo(
            V::Struct(vec![(2, V::List(ElementType::I32, Vec::new()))]),
            quirks,
        );
        let md = decode_footer_body(&raw, &MetadataOptions::new()).unwrap();
        assert_eq!(
            md.row_group(0).column(0).geospatial_statistics(),
            Some(&GeospatialStatistics::default())
        );
    }

    // Empty GeospatialStatistics {} survives decode and re-encode verbatim.
    let raw_empty = with_geo(V::Struct(Vec::new()), Quirks::default());
    let md_empty = decode_footer_body(&raw_empty, &MetadataOptions::new()).unwrap();
    assert_eq!(
        md_empty.row_group(0).column(0).geospatial_statistics(),
        Some(&GeospatialStatistics::default())
    );
    let mut reencoded = Vec::new();
    encode_footer_body(
        &mut reencoded,
        md_empty.properties(),
        md_empty.schema(),
        md_empty.row_groups(),
        true,
    )
    .unwrap();
    let again = decode_footer_body(&reencoded, &MetadataOptions::new()).unwrap();
    assert_eq!(
        again.row_group(0).column(0).geospatial_statistics(),
        Some(&GeospatialStatistics::default())
    );

    // Wrong wire types on field 17 or its child fields are skipped cleanly.
    let raw_wrong_cm = with_geo(V::I32(123), Quirks::default());
    let md_wrong_cm = decode_footer_body(&raw_wrong_cm, &MetadataOptions::new()).unwrap();
    assert_eq!(
        md_wrong_cm.row_group(0).column(0).geospatial_statistics(),
        None
    );

    let raw_wrong_inner = with_geo(
        V::Struct(vec![(1, V::I32(7)), (2, V::Binary(b"oops".to_vec()))]),
        Quirks::default(),
    );
    let md_wrong_inner = decode_footer_body(&raw_wrong_inner, &MetadataOptions::new()).unwrap();
    assert_eq!(
        md_wrong_inner
            .row_group(0)
            .column(0)
            .geospatial_statistics(),
        Some(&GeospatialStatistics::default())
    );

    // Duplicate fields inside GeospatialStatistics or BoundingBox fail with "twice".
    let dup_gs = with_geo(
        V::Struct(vec![
            (2, V::List(ElementType::I32, vec![V::I32(1)])),
            (2, V::List(ElementType::I32, vec![V::I32(2)])),
        ]),
        Quirks::default(),
    );
    let err = decode_footer_body(&dup_gs, &MetadataOptions::new())
        .unwrap_err()
        .to_string();
    assert!(err.contains("twice"), "{err}");

    let dup_bb = with_geo(
        V::Struct(vec![(
            1,
            V::Struct(vec![
                (1, V::Double(0.0)),
                (1, V::Double(1.0)),
                (2, V::Double(2.0)),
                (3, V::Double(3.0)),
                (4, V::Double(4.0)),
            ]),
        )]),
        Quirks::default(),
    );
    let err = decode_footer_body(&dup_bb, &MetadataOptions::new())
        .unwrap_err()
        .to_string();
    assert!(err.contains("twice"), "{err}");
}
