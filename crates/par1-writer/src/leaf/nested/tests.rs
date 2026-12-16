use super::*;
use crate::input::LegacyColumn;
use crate::leaf::{FlatLeafValues, LeafPayload};
use crate::{BloomFilterOptions, ParquetWriter, WriteOptions};
use bytes::Bytes;
use par1_ir::column::{IrData as C, Offsets};
use par1_ir::schema::IrSchema;
use par1_ir::{IrBatch, IrColumn, IrNulls};
use parquet::bloom_filter::Sbbf;
use parquet::column::page::Page;
use parquet::file::reader::{FileReader, SerializedFileReader};

pub(super) fn visit_legacy(
    column: &IrColumn,
    field: &IrField,
    rows: usize,
    leaves: &mut Vec<WriteLeaf>,
) -> Result<()> {
    let input = LegacyColumn {
        col: column,
        ty: field.data_type(),
    };
    visit_root(input, field, rows, false, &mut (), leaves)
}

pub(super) fn ints(
    values: Vec<i32>,
    offset: usize,
    len: usize,
    nulls: Option<IrNulls>,
) -> IrColumn {
    IrColumn::new(C::Int32(IrBuf::from_vec(values)), offset, len, nulls).unwrap()
}

pub(super) fn bits(byte: u8, offset: usize, len: usize) -> IrNulls {
    IrNulls::new(IrBuf::from_vec(vec![byte]), offset, len, None).unwrap()
}

pub(super) fn fixed(
    child: IrColumn,
    offset: usize,
    len: usize,
    nulls: Option<IrNulls>,
) -> IrColumn {
    IrColumn::new(
        C::FixedSizeList {
            size: 2,
            child: Box::new(child),
        },
        offset,
        len,
        nulls,
    )
    .unwrap()
}

pub(super) fn list(
    child: IrColumn,
    offsets: Vec<i32>,
    offset: usize,
    len: usize,
    nulls: Option<IrNulls>,
) -> IrColumn {
    IrColumn::new(
        C::List {
            offsets: Offsets::I32(IrBuf::from_vec(offsets)),
            sizes: None,
            child: Box::new(child),
        },
        offset,
        len,
        nulls,
    )
    .unwrap()
}

#[test]
fn physical_mapping_composes_sliced_lists_structs_and_fixed_lists() {
    let payload = ints((0..15).collect(), 1, 14, None);
    let C::Int32(original) = payload.data() else {
        panic!("shared input")
    };
    let original = original.as_byte_buf();
    let item = IrField::new("element", D::Int32, false);
    let fixed_ty = D::FixedSizeList(Box::new(item.clone()), 2);
    let list_ty = D::List(Box::new(item));
    let s = IrField::new(
        "s",
        D::Struct(vec![IrField::new("f", fixed_ty.clone(), false)]),
        false,
    );
    let column = IrColumn::new(
        C::Struct(vec![fixed(payload.clone(), 1, 5, None)]),
        1,
        2,
        None,
    )
    .unwrap();
    let l = IrField::new(
        "l",
        D::List(Box::new(IrField::new("element", fixed_ty, false))),
        false,
    );
    let child = fixed(payload.clone(), 1, 4, None);
    let lists = list(child, vec![0, 1, 3, 4], 1, 2, None);
    let f = IrField::new(
        "f",
        D::FixedSizeList(Box::new(IrField::new("element", list_ty, false)), 2),
        false,
    );
    let child = list(payload.clone(), vec![0, 1, 2, 3, 5, 5, 6, 8], 1, 6, None);
    let fixed_lists = fixed(child, 1, 2, None);

    for (column, field, ends, offset) in [
        (column, s, [0, 2, 4], 5),
        (lists, l, [0, 4, 6], 5),
        (fixed_lists, f, [0, 2, 5], 4),
    ] {
        let mut leaves = Vec::new();
        visit_legacy(&column, &field, 2, &mut leaves).unwrap();
        let leaf = &leaves[0];
        let levels = leaf.levels().unwrap();
        assert_eq!([levels.slot(0), levels.slot(1), levels.slot(2)], ends);
        assert_eq!(leaf.offset(), offset);
        let LeafPayload::Flat(FlatLeafValues::Fixed { data: backing, .. }) = leaf.payload() else {
            panic!("shared output")
        };
        assert_eq!(backing.alloc_id(), original.alloc_id());
        assert_eq!(backing.as_bytes().as_ptr(), original.bytes().as_ptr());
    }
}

#[test]
fn sliced_inner_list_only_uses_mapped_offset_window() {
    let item = IrField::new("item", D::Int32, false);
    let inner = IrField::new("inner", D::List(Box::new(item)), false);
    let field = IrField::new("outer", D::List(Box::new(inner)), false);
    let payload = ints((0..10).collect(), 1, 9, None);
    // Only the offset interval [3, 5] is used. Earlier offsets need not
    // participate in the checked row mapping for this outer window.
    let inner = list(payload, vec![0, 7, 1, 3, 4, 6], 1, 4, None);
    let outer = list(inner, vec![0, 2, 3, 4], 1, 2, None);
    let mut leaves = Vec::new();
    visit_legacy(&outer, &field, 2, &mut leaves).unwrap();
    let levels = leaves[0].levels().unwrap();
    assert_eq!([levels.slot(0), levels.slot(1), levels.slot(2)], [0, 1, 3]);
    assert_eq!(leaves[0].offset(), 4);
}

#[test]
fn nulls_on_required_children_must_be_hidden_by_a_parent() {
    let element = IrField::new("i", D::Int32, false);
    let field = IrField::new("s", D::Struct(vec![element]), true);
    let parent = |validity| {
        IrColumn::new(
            C::Struct(vec![ints(vec![10, 20], 0, 2, Some(bits(0b10, 0, 2)))]),
            0,
            2,
            Some(validity),
        )
        .unwrap()
    };
    let mut leaves = Vec::new();
    visit_legacy(&parent(bits(0b100, 1, 2)), &field, 2, &mut leaves).unwrap();
    assert_eq!(leaves[0].validity().unwrap().null_count(), 1);
    assert!(visit_legacy(&parent(bits(0b110, 1, 2)), &field, 2, &mut leaves).is_err());
}

#[test]
fn overlapping_and_empty_list_views_keep_wire_order() {
    let column = IrColumn::new(
        C::List {
            offsets: Offsets::I32(IrBuf::from_vec(vec![1, 0, 1])),
            sizes: Some(Offsets::I32(IrBuf::from_vec(vec![2, 2, 0]))),
            child: Box::new(ints(vec![10, 20, 30], 0, 3, None)),
        },
        0,
        3,
        None,
    )
    .unwrap();
    let field = IrField::new(
        "views",
        D::ListView(Box::new(IrField::new("element", D::Int32, false))),
        false,
    );
    let schema = Arc::new(IrSchema::new(vec![field]));
    let batch = IrBatch::new(Arc::clone(&schema), vec![column], 3).unwrap();
    let leaves = crate::leaf::compute_leaves(&schema, &batch).unwrap();
    let leaf = &leaves[0];
    let levels = leaf.levels().unwrap();
    assert_eq!(levels.def, [1, 1, 1, 1, 0]);
    assert_eq!(levels.rep().unwrap(), [0, 1, 0, 1, 0]);
    assert_eq!(levels.slot(3), 4);
    let LeafPayload::Dict { keys, .. } = leaf.payload() else {
        panic!("indexed view leaf")
    };
    assert_eq!(keys.as_slice(), &[1, 2, 0, 1]);
}

fn nested_file(ty: D, column: IrColumn, dictionary: bool) -> Bytes {
    let schema = Arc::new(IrSchema::new(vec![IrField::new("root", ty, true)]));
    let len = column.len();
    let batch = IrBatch::new(Arc::clone(&schema), vec![column], len).unwrap();
    let props = WriteOptions::new()
        .with_dictionary(dictionary)
        .with_bloom_filter(Some(BloomFilterOptions::new()))
        .with_bloom_filter_for_dictionary(true);
    let mut bytes = Vec::new();
    let mut writer = ParquetWriter::try_new_with(&mut bytes, schema, props).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    Bytes::from(bytes)
}

#[test]
fn nested_non_integer_masks_exclude_hidden_values() {
    fn inline(value: u8) -> u128 {
        1 | (u128::from(value) << 32)
    }
    for (ty, data, expected) in [
        (
            D::Utf8,
            C::Binary {
                offsets: Offsets::I32(IrBuf::from_vec(vec![0, 1, 2, 3])),
                values: IrBuf::from_vec(b"zab".to_vec()),
            },
            b'a',
        ),
        (
            D::Utf8View,
            C::View {
                views: IrBuf::from_vec(vec![inline(b'z'), inline(b'a'), inline(b'b')]),
                buffers: vec![],
            },
            b'a',
        ),
        (D::Boolean, C::Boolean(IrBuf::from_vec(vec![0b101])), 0),
    ] {
        let leaf = IrColumn::new(data, 0, 3, Some(bits(0b011, 0, 3))).unwrap();
        let nested = IrColumn::new(C::Struct(vec![leaf]), 0, 3, Some(bits(0b110, 0, 3))).unwrap();
        let bytes = nested_file(
            D::Struct(vec![IrField::new("value", ty, true)]),
            nested,
            true,
        );
        let reader = SerializedFileReader::new(bytes.clone()).unwrap();
        let group = reader.get_row_group(0).unwrap();
        let metadata = group.metadata().column(0);
        let stats = metadata.statistics().unwrap();
        assert_eq!(stats.min_bytes_opt(), Some([expected].as_slice()));
        assert_eq!(stats.max_bytes_opt(), Some([expected].as_slice()));
        assert_eq!(stats.null_count_opt(), Some(2));
        if expected == b'a' {
            let bloom = Sbbf::read_from_column_chunk(metadata, &bytes)
                .unwrap()
                .unwrap();
            assert!(bloom.check(&"a"));
            assert!(!bloom.check(&"z"));
        }
    }
}

#[test]
fn hidden_out_of_range_dictionary_key_preserves_dictionary_identity() {
    let values = Arc::new(ints(vec![9, i32::MAX], 0, 2, None));
    let keys = IrColumn::new(C::UInt32(IrBuf::from_vec(vec![u32::MAX, 0])), 0, 2, None).unwrap();
    let dict = IrColumn::new(
        C::Dictionary {
            keys: Box::new(keys),
            values: Arc::clone(&values),
        },
        0,
        2,
        None,
    )
    .unwrap();
    let ty = D::Struct(vec![IrField::new(
        "d",
        D::Dictionary(Box::new(D::UInt32), Box::new(D::Int32)),
        false,
    )]);
    let field = IrField::new("s", ty.clone(), true);
    let column = IrColumn::new(C::Struct(vec![dict]), 0, 2, Some(bits(0b10, 0, 2))).unwrap();
    let mut leaves = Vec::new();
    visit_legacy(&column, &field, 2, &mut leaves).unwrap();
    let LeafPayload::Dict {
        values: FlatLeafValues::Fixed { data: shared, .. },
        ..
    } = leaves[0].payload()
    else {
        panic!("dictionary leaf")
    };
    let C::Int32(orig_vals) = values.data() else {
        panic!("int32 values")
    };
    assert_eq!(shared.alloc_id(), orig_vals.alloc_id());
    assert_eq!(
        shared.as_bytes().as_ptr(),
        orig_vals.as_raw().as_bytes().as_ptr()
    );
    let bytes = nested_file(ty, column, false);
    let reader = SerializedFileReader::new(bytes.clone()).unwrap();
    let group = reader.get_row_group(0).unwrap();
    let metadata = group.metadata().column(0);
    let stats = metadata.statistics().unwrap();
    assert_eq!(stats.max_bytes_opt(), Some(9i32.to_le_bytes().as_slice()));
    let bloom = Sbbf::read_from_column_chunk(metadata, &bytes)
        .unwrap()
        .unwrap();
    assert!(bloom.check(&9i32));
    assert!(!bloom.check(&i32::MAX));
}

#[test]
fn hidden_values_do_not_reach_dictionary_statistics_or_bloom() {
    let item = IrField::new("element", D::Int32, false);
    for (ty, make) in [
        (D::Struct(vec![item.clone()]), 0),
        (D::List(Box::new(item.clone())), 1),
        (D::FixedSizeList(Box::new(item.clone()), 2), 2),
        (
            D::List(Box::new(IrField::new(
                "inner",
                D::List(Box::new(item.clone())),
                false,
            ))),
            3,
        ),
        (D::LargeList(Box::new(item)), 4),
        (
            D::Map(
                Box::new(IrField::new(
                    "entries",
                    D::Struct(vec![
                        IrField::new("key", D::Int32, false),
                        IrField::new("value", D::Int32, true),
                    ]),
                    false,
                )),
                false,
            ),
            5,
        ),
    ] {
        let hidden = i32::MAX;
        let mask = || Some(bits(0b100, 1, 2));
        let column = match make {
            0 => IrColumn::new(
                C::Struct(vec![ints(vec![hidden, 9], 0, 2, None)]),
                0,
                2,
                mask(),
            )
            .unwrap(),
            1 => list(
                ints(vec![hidden, hidden, 9, 11], 0, 4, None),
                vec![0, 2, 4],
                0,
                2,
                mask(),
            ),
            2 => fixed(ints(vec![hidden, hidden, 9, 11], 0, 4, None), 0, 2, mask()),
            3 => list(
                list(
                    ints(vec![hidden, hidden, 9, 11], 0, 4, None),
                    vec![0, 2, 4],
                    0,
                    2,
                    None,
                ),
                vec![0, 1, 2],
                0,
                2,
                mask(),
            ),
            4 => IrColumn::new(
                C::List {
                    offsets: Offsets::I64(IrBuf::from_vec(vec![0, 2, 4])),
                    sizes: None,
                    child: Box::new(ints(vec![hidden, hidden, 9, 11], 0, 4, None)),
                },
                0,
                2,
                mask(),
            )
            .unwrap(),
            _ => {
                let keys = ints(vec![hidden, hidden, 9, 11], 0, 4, None);
                let values = ints(vec![hidden, hidden, 9, 11], 0, 4, None);
                let entries = IrColumn::new(C::Struct(vec![keys, values]), 0, 4, None).unwrap();
                list(entries, vec![0, 2, 4], 0, 2, mask())
            }
        };
        let bytes = nested_file(ty, column, true);
        let reader = SerializedFileReader::new(bytes.clone()).unwrap();
        let group = reader.get_row_group(0).unwrap();
        let metadata = group.metadata().column(0);
        let stats = metadata.statistics().unwrap();
        let max = if make == 0 { 9i32 } else { 11i32 };
        assert_eq!(stats.min_bytes_opt(), Some(9i32.to_le_bytes().as_slice()));
        assert_eq!(stats.max_bytes_opt(), Some(max.to_le_bytes().as_slice()));
        assert_eq!(stats.null_count_opt(), Some(1));
        let bloom = Sbbf::read_from_column_chunk(metadata, &bytes)
            .unwrap()
            .unwrap();
        assert!(bloom.check(&9i32));
        assert!(!bloom.check(&hidden));
        let mut pages = group.get_column_page_reader(0).unwrap();
        let Some(Page::DictionaryPage {
            buf, num_values, ..
        }) = pages.get_next_page().unwrap()
        else {
            panic!("dictionary page")
        };
        assert_eq!(num_values, if make == 0 { 1 } else { 2 });
        assert_eq!(
            buf.as_ref(),
            if make == 0 {
                9i32.to_le_bytes().to_vec()
            } else {
                [9i32.to_le_bytes(), 11i32.to_le_bytes()].concat()
            }
        );
    }
}

#[test]
fn packed_fills_match_scalar_levels() {
    use super::{REACHED, fill_aligned, fill_dense_reached, spread_bits};
    use par1_ir::Mask;

    let bytes = [
        0xd9, 0xf8, 0x6b, 0x0d, 0x41, 0xf3, 0xbd, 0x72, 0x09, 0xc8, 0x7e, 0xb6,
    ];
    for offset in 0..8 {
        for len in 0..=88 {
            let bits = Mask::new(&bytes, offset, len).unwrap();
            for levels in [[0, 1], [17, REACHED], [253, 254]] {
                let level = |i| levels[usize::from(bits.is_valid(i))];
                let expected: Vec<_> = (0..len).map(level).collect();
                assert_eq!(spread_bits(bits, levels), expected);

                let mut aligned: Vec<_> = (0..len)
                    .map(|i| if i % 7 < 3 { REACHED } else { 1 })
                    .collect();
                fill_aligned(&mut aligned, bits, levels);
                assert!(
                    aligned
                        .iter()
                        .enumerate()
                        .all(|(i, &a)| a == if i % 7 < 3 { level(i) } else { 1 })
                );

                let mut dense = Vec::new();
                let mut reference = Vec::new();
                for i in 0..len {
                    if i % 17 == 0 {
                        dense.extend_from_slice(&[1; 9]);
                        reference.extend_from_slice(&[1; 9]);
                    }
                    dense.push(REACHED);
                    reference.push(level(i));
                }
                fill_dense_reached(&mut dense, bits, levels);
                assert_eq!(dense, reference);
            }
        }
    }
}
