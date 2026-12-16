use super::*;
use crate::leaf::{FlatLeafValues, LeafPayload};
use crate::{BloomFilterOptions, ParquetWriter, WriteOptions};
use bytes::Bytes;
use par1_ir::buffer::RawBuf;
use par1_ir::offset::{ListViewRanges, Offsets};
use par1_ir::schema::{DictKey, IrMap, IrSchema};
use par1_ir::values::{DictKeys, Dictionary, SharedDict, Utf8Values, Utf8Views};
use par1_ir::{IrBatch, IrColumn, Validity};
use parquet::bloom_filter::Sbbf;
use parquet::column::page::Page;
use parquet::file::reader::{FileReader, SerializedFileReader};

pub(super) fn visit_ir(
    column: &IrColumn,
    field: &IrField,
    rows: usize,
    leaves: &mut Vec<WriteLeaf>,
) -> Result<()> {
    visit_root(
        crate::input::IrColumnInput::new(column, field.data_type()),
        field,
        rows,
        &mut LeafSink::Strict(leaves),
    )
}

pub(super) fn ints(
    values: Vec<i32>,
    offset: usize,
    len: usize,
    nulls: Option<Validity>,
) -> IrColumn {
    IrColumn::from_typed(&D::Int32, IrBuf::from_vec(values), offset, len, nulls).unwrap()
}

pub(super) fn bits(byte: u8, offset: usize, len: usize) -> Option<Validity> {
    Validity::try_new(RawBuf::from_vec(vec![byte]), offset, len).unwrap()
}

pub(super) fn fixed(
    child: IrColumn,
    offset: usize,
    len: usize,
    nulls: Option<Validity>,
) -> IrColumn {
    IrColumn::from_fixed_list(2, child, offset, len, nulls).unwrap()
}

pub(super) fn list(
    child: IrColumn,
    offsets: Vec<i32>,
    offset: usize,
    len: usize,
    nulls: Option<Validity>,
) -> IrColumn {
    let offsets = Offsets::try_new(IrBuf::from_vec(offsets), offset, len).unwrap();
    IrColumn::from_list(offsets, child, nulls).unwrap()
}

#[test]
fn physical_mapping_composes_sliced_lists_structs_and_fixed_lists() {
    let raw_values: Vec<i32> = (0..15).collect();
    let orig_ptr = raw_values.as_ptr().cast::<u8>();
    let payload = ints(raw_values, 1, 14, None);
    let item = IrField::new("element", D::Int32, false);
    let fixed_ty = D::FixedSizeList(Box::new(item.clone()), 2);
    let list_ty = D::List(Box::new(item));
    let s = IrField::new(
        "s",
        D::Struct(vec![IrField::new("f", fixed_ty.clone(), false)].into_boxed_slice()),
        false,
    );
    let f_col = fixed(payload.clone(), 1, 5, None);
    let column = IrColumn::from_struct(vec![f_col], 1, 2, None).unwrap();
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
        visit_ir(&column, &field, 2, &mut leaves).unwrap();
        let leaf = &leaves[0];
        let levels = leaf.levels().unwrap();
        assert_eq!([levels.slot(0), levels.slot(1), levels.slot(2)], ends);
        assert_eq!(leaf.offset(), offset);
        let LeafPayload::Flat(FlatLeafValues::Fixed { data: backing, .. }) = leaf.payload() else {
            panic!("shared output");
        };
        assert_eq!(backing.as_bytes().as_ptr(), orig_ptr);
    }
}

#[test]
fn sliced_inner_list_only_uses_mapped_offset_window() {
    let item = IrField::new("item", D::Int32, false);
    let inner = IrField::new("inner", D::List(Box::new(item)), false);
    let field = IrField::new("outer", D::List(Box::new(inner)), false);
    let payload = ints((0..10).collect(), 1, 9, None);
    // Only the offset interval [3, 5] is referenced by the sliced outer window;
    // the leading entry outside `offset = 1` is ignored.
    let inner = list(payload, vec![9, 1, 1, 3, 4, 6], 1, 4, None);
    let outer = list(inner, vec![0, 2, 3, 4], 1, 2, None);
    let mut leaves = Vec::new();
    visit_ir(&outer, &field, 2, &mut leaves).unwrap();
    let levels = leaves[0].levels().unwrap();
    assert_eq!([levels.slot(0), levels.slot(1), levels.slot(2)], [0, 1, 3]);
    assert_eq!(leaves[0].offset(), 4);
}

#[test]
fn nulls_on_required_children_must_be_hidden_by_a_parent() {
    let element = IrField::new("i", D::Int32, false);
    let field = IrField::new("s", D::Struct(vec![element].into_boxed_slice()), true);
    let parent = |validity| {
        IrColumn::from_struct(
            vec![ints(vec![10, 20], 0, 2, bits(0b10, 0, 2))],
            0,
            2,
            validity,
        )
        .unwrap()
    };
    let mut leaves = Vec::new();
    visit_ir(&parent(bits(0b100, 1, 2)), &field, 2, &mut leaves).unwrap();
    assert_eq!(leaves[0].validity().unwrap().null_count(), 1);
    assert!(visit_ir(&parent(bits(0b110, 1, 2)), &field, 2, &mut leaves).is_err());
}

#[test]
fn overlapping_and_empty_list_views_keep_wire_order() {
    let item = IrField::new("element", D::Int32, false);
    let ranges = ListViewRanges::try_new(
        IrBuf::from_vec(vec![1i32, 0, 1]),
        IrBuf::from_vec(vec![2i32, 2, 0]),
        0,
        3,
        3,
    )
    .unwrap();
    let column =
        IrColumn::from_list_view(ranges, ints(vec![10, 20, 30], 0, 3, None), None).unwrap();
    let field = IrField::new("views", D::ListView(Box::new(item)), false);
    let schema = Arc::new(IrSchema::new(vec![field]));
    let batch = IrBatch::try_new(Arc::clone(&schema), vec![column], 3).unwrap();
    let leaves = crate::leaf::compute_leaves(&schema, &batch).unwrap();
    let leaf = &leaves[0];
    let levels = leaf.levels().unwrap();
    assert_eq!(levels.def, [1, 1, 1, 1, 0]);
    assert_eq!(levels.rep().unwrap(), [0, 1, 0, 1, 0]);
    assert_eq!(levels.slot(3), 4);
    let LeafPayload::Dict { keys, .. } = leaf.payload() else {
        panic!("indexed view leaf");
    };
    assert_eq!(keys.as_slice(), &[1, 2, 0, 1]);
}

fn nested_file(ty: D, column: IrColumn, dictionary: bool) -> Bytes {
    let schema = Arc::new(IrSchema::new(vec![IrField::new("root", ty, true)]));
    let len = column.len();
    let batch = IrBatch::try_new(Arc::clone(&schema), vec![column], len).unwrap();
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
    let utf8_offsets = Offsets::try_new(IrBuf::from_vec(vec![0i32, 1, 2, 3]), 0, 3).unwrap();
    let utf8 = IrColumn::from_utf8(
        Utf8Values::try_new(utf8_offsets, RawBuf::from_vec(b"zab".to_vec())).unwrap(),
        bits(0b011, 0, 3),
    )
    .unwrap();
    let view = IrColumn::from_utf8_view(
        Utf8Views::try_new(
            IrBuf::from_vec(vec![inline(b'z'), inline(b'a'), inline(b'b')]),
            Box::new([]),
            0,
            3,
        )
        .unwrap(),
        bits(0b011, 0, 3),
    )
    .unwrap();
    let boolean =
        IrColumn::from_bool(RawBuf::from_vec(vec![0b101]), 0, 3, bits(0b011, 0, 3)).unwrap();
    for (ty, leaf, expected) in [
        (D::Utf8, utf8, b'a'),
        (D::Utf8View, view, b'a'),
        (D::Boolean, boolean, 0),
    ] {
        let child_field = IrField::new("value", ty, true);
        let nested = IrColumn::from_struct(vec![leaf], 0, 3, bits(0b110, 0, 3)).unwrap();
        let bytes = nested_file(
            D::Struct(vec![child_field].into_boxed_slice()),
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
    let raw_vals = IrBuf::from_vec(vec![9i32, i32::MAX]);
    let orig_ptr = raw_vals.as_raw().as_bytes().as_ptr();
    let values = IrColumn::from_typed(&D::Int32, raw_vals, 0, 2, None).unwrap();
    let shared_dict = SharedDict::new(values);
    let dict_leaf = Dictionary::try_new(
        DictKeys::U32(IrBuf::from_vec(vec![u32::MAX, 0])),
        shared_dict,
        0,
        2,
        bits(0b10, 0, 2),
    )
    .unwrap();
    let dict = IrColumn::from_dict(dict_leaf);
    let dict_field = IrField::new(
        "d",
        D::Dict {
            key: DictKey::U32,
            value: Box::new(D::Int32),
            ordered: false,
        },
        false,
    );
    let col_dict_field = IrField::new("d", dict_field.data_type().clone(), true);
    let col_ty = D::Struct(vec![col_dict_field].into_boxed_slice());
    let ty = D::Struct(vec![dict_field].into_boxed_slice());
    let field = IrField::new("s", ty, true);
    let column = IrColumn::from_struct(vec![dict], 0, 2, bits(0b10, 0, 2)).unwrap();
    let mut leaves = Vec::new();
    visit_ir(&column, &field, 2, &mut leaves).unwrap();
    let LeafPayload::Dict {
        values: FlatLeafValues::Fixed { data: shared, .. },
        ..
    } = leaves[0].payload()
    else {
        panic!("dictionary leaf");
    };
    assert_eq!(shared.as_bytes().as_ptr(), orig_ptr);
    let bytes = nested_file(col_ty, column, false);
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
    let inner_field = IrField::new("inner", D::List(Box::new(item.clone())), false);
    let map = IrMap::new(
        "entries",
        IrField::new("key", D::Int32, false),
        IrField::new("value", D::Int32, true),
        false,
    );
    for (ty, make) in [
        (D::Struct(vec![item.clone()].into_boxed_slice()), 0),
        (D::List(Box::new(item.clone())), 1),
        (D::FixedSizeList(Box::new(item.clone()), 2), 2),
        (D::List(Box::new(inner_field.clone())), 3),
        (D::LargeList(Box::new(item.clone())), 4),
        (D::Map(Box::new(map.clone())), 5),
    ] {
        let hidden = i32::MAX;
        let mask = || bits(0b100, 1, 2);
        let column = match make {
            0 => IrColumn::from_struct(vec![ints(vec![hidden, 9], 0, 2, None)], 0, 2, mask())
                .unwrap(),
            1 => IrColumn::from_list(
                Offsets::try_new(IrBuf::from_vec(vec![0i32, 2, 4]), 0, 2).unwrap(),
                ints(vec![hidden, hidden, 9, 11], 0, 4, None),
                mask(),
            )
            .unwrap(),
            2 => IrColumn::from_fixed_list(
                2,
                ints(vec![hidden, hidden, 9, 11], 0, 4, None),
                0,
                2,
                mask(),
            )
            .unwrap(),
            3 => {
                let inner_col = IrColumn::from_list(
                    Offsets::try_new(IrBuf::from_vec(vec![0i32, 2, 4]), 0, 2).unwrap(),
                    ints(vec![hidden, hidden, 9, 11], 0, 4, None),
                    None,
                )
                .unwrap();
                IrColumn::from_list(
                    Offsets::try_new(IrBuf::from_vec(vec![0i32, 1, 2]), 0, 2).unwrap(),
                    inner_col,
                    mask(),
                )
                .unwrap()
            }
            4 => IrColumn::from_large_list(
                Offsets::try_new(IrBuf::from_vec(vec![0i64, 2, 4]), 0, 2).unwrap(),
                ints(vec![hidden, hidden, 9, 11], 0, 4, None),
                mask(),
            )
            .unwrap(),
            _ => {
                let keys = ints(vec![hidden, hidden, 9, 11], 0, 4, None);
                let values = ints(vec![hidden, hidden, 9, 11], 0, 4, None);
                let entries = IrColumn::from_struct(vec![keys, values], 0, 4, None).unwrap();
                IrColumn::from_list(
                    Offsets::try_new(IrBuf::from_vec(vec![0i32, 2, 4]), 0, 2).unwrap(),
                    entries,
                    mask(),
                )
                .unwrap()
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
            panic!("dictionary page");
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
            let bits = Mask::try_new(&bytes, offset, len).unwrap();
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
