use arrow_array::types::Int8Type;
use arrow_array::{DictionaryArray, Int32Array, ListArray, StructArray};
use arrow_buffer::NullBuffer;
use par1_ir::buffer::RawBuf;
use par1_ir::offset::Offsets;
use par1_ir::schema::{DictKey, IrField, IrMap, IrType as I};
use par1_ir::values::{DictKeys, Dictionary, SharedDict, Utf8Views};

use super::*;

fn dictionary_type() -> I {
    I::Dict {
        key: DictKey::I8,
        value: Box::new(I::Int32),
        ordered: false,
    }
}

fn dictionary(values: SharedDict) -> IrColumn {
    let leaf = Dictionary::try_new(
        DictKeys::I8(IrBuf::from_vec(vec![0, 1])),
        values,
        0,
        2,
        None,
    )
    .unwrap();
    IrColumn::from_dict(leaf)
}

fn values(start: i32) -> SharedDict {
    SharedDict::new(
        IrColumn::from_typed(
            &I::Int32,
            IrBuf::from_vec(vec![start, start + 1]),
            0,
            2,
            None,
        )
        .unwrap(),
    )
}

fn arrow_values(array: &dyn Array) -> &ArrayRef {
    array
        .as_any()
        .downcast_ref::<DictionaryArray<Int8Type>>()
        .unwrap()
        .values()
}

fn nested_values(array: &dyn Array) -> &ArrayRef {
    let list = array.as_any().downcast_ref::<ListArray>().unwrap();
    let child = list
        .values()
        .as_any()
        .downcast_ref::<StructArray>()
        .unwrap();
    arrow_values(child.column(0).as_ref())
}

#[test]
fn flat_and_nested_dictionaries_keep_identity_until_replaced() {
    let dictionary_field = IrField::new("dict", dictionary_type(), false);
    let list_item = IrField::new(
        "item",
        I::Struct(vec![dictionary_field.clone()].into_boxed_slice()),
        false,
    );
    let schema = Arc::new(IrSchema::new(vec![
        dictionary_field,
        IrField::new("list", I::List(Box::new(list_item)), false),
    ]));
    let batch = |flat, nested| {
        let child = IrColumn::from_struct(vec![dictionary(nested)], 0, 2, None).unwrap();
        let list = IrColumn::from_list(
            Offsets::try_new(IrBuf::from_vec(vec![0i32, 1, 2]), 0, 2).unwrap(),
            child,
            None,
        )
        .unwrap();
        IrBatch::try_new(Arc::clone(&schema), vec![dictionary(flat), list], 2).unwrap()
    };
    let mut converter = ArrowBatchConverter::try_new(Arc::clone(&schema)).unwrap();
    let flat = values(10);
    let flat_id = flat.id();
    let nested = values(20);
    let first = converter
        .convert(batch(flat.clone(), nested.clone()))
        .unwrap();
    let second = converter.convert(batch(flat, nested.clone())).unwrap();
    assert!(Arc::ptr_eq(first.schema_ref(), second.schema_ref()));
    assert!(Arc::ptr_eq(first.schema_ref(), converter.schema()));
    assert!(Arc::ptr_eq(
        arrow_values(first.column(0).as_ref()),
        arrow_values(second.column(0).as_ref())
    ));
    assert!(Arc::ptr_eq(
        nested_values(first.column(1).as_ref()),
        nested_values(second.column(1).as_ref())
    ));

    let fresh = values(30);
    assert_ne!(fresh.id(), flat_id);
    let third = converter.convert(batch(fresh, nested)).unwrap();
    let new_flat = arrow_values(third.column(0).as_ref());
    assert!(!Arc::ptr_eq(
        arrow_values(first.column(0).as_ref()),
        new_flat
    ));
    assert_eq!(
        new_flat
            .as_any()
            .downcast_ref::<Int32Array>()
            .unwrap()
            .values()
            .as_ref(),
        &[30, 31]
    );
    assert!(Arc::ptr_eq(
        nested_values(first.column(1).as_ref()),
        nested_values(third.column(1).as_ref())
    ));
}

#[test]
fn an_outer_dictionary_hit_skips_its_descendant_slots() {
    let mut cache = DictionaryCache::default();
    let scalar = values(1);
    let sibling = values(3);
    let outer = SharedDict::new(dictionary(scalar.clone()));
    let ty = crate::convert::type_to_arrow(&dictionary_type()).unwrap();
    let nested_plan = ColumnPlan::for_type(&ty, &mut 0);
    let scalar_plan = ColumnPlan::for_type(&DataType::Int32, &mut 0);
    let mut pass = |outer: &SharedDict| {
        cache.begin();
        let nested = cache.values(outer, &ty, &nested_plan).unwrap();
        let later = cache
            .values(&sibling, &DataType::Int32, &scalar_plan)
            .unwrap();
        (nested, later)
    };
    let (first, later) = pass(&outer);
    let (hit, later_hit) = pass(&outer);
    assert!(Arc::ptr_eq(&first, &hit));
    assert!(Arc::ptr_eq(&later, &later_hit));

    let replacement = SharedDict::new(dictionary(scalar));
    let (changed, later_hit) = pass(&replacement);
    assert!(!Arc::ptr_eq(&first, &changed));
    assert!(Arc::ptr_eq(
        arrow_values(first.as_ref()),
        arrow_values(changed.as_ref())
    ));
    assert!(Arc::ptr_eq(&later, &later_hit));
}

#[test]
fn bitmap_round_trip_shares_storage_and_sliced_bit_offset() {
    let values = vec![0b1011_0101, 0b0101_0110];
    let address = values.as_ptr();
    let bitmap = Bitmap::try_new(IrBuf::from_vec(values), 5, 8).unwrap();
    let array = bitmap_to_boolean_array(bitmap);
    assert_eq!(array.values().inner().as_ptr(), address);
    let sliced = array.slice(2, 4);
    let bitmap = boolean_array_to_bitmap(&sliced).unwrap();
    assert_eq!(bitmap.mask().bytes().as_ptr(), address);
    assert_eq!(bitmap.mask().offset(), 7);
    assert_eq!(bitmap_to_boolean_array(bitmap), sliced);
}

#[test]
fn nullable_mask_intersects_independently_sliced_windows() {
    let values = BooleanBuffer::from(vec![false, true, true, false, true, true]).slice(1, 4);
    let validity = BooleanBuffer::from(vec![false, false, false, true, true, false]).slice(2, 4);
    let array = BooleanArray::new(values, Some(NullBuffer::new(validity))).slice(1, 3);
    assert_ne!(array.values().offset(), array.nulls().unwrap().offset());
    let bitmap = boolean_array_to_bitmap(&array).unwrap();
    assert_eq!(bitmap.len(), 3);
    assert_eq!(bitmap.count_set(), 1);
    assert_eq!(
        bitmap_to_boolean_array(bitmap),
        BooleanArray::from(vec![true, false, false])
    );
}

#[test]
fn empty_projection_keeps_row_count_and_rejects_a_different_schema() {
    let schema = Arc::new(IrSchema::new(vec![]));
    let mut converter = ArrowBatchConverter::try_new(Arc::clone(&schema)).unwrap();
    let batch = IrBatch::try_new(schema, vec![], 7).unwrap();
    let output = converter.convert(batch).unwrap();
    assert_eq!(output.num_columns(), 0);
    assert_eq!(output.num_rows(), 7);
    assert!(Arc::ptr_eq(output.schema_ref(), converter.schema()));

    let other = Arc::new(IrSchema::new_with_metadata(
        vec![],
        [("source".into(), "other".into())],
    ));
    assert!(
        converter
            .convert(IrBatch::try_new(other, vec![], 7).unwrap())
            .is_err()
    );
}

#[test]
fn shared_buf_cache_reuses_page_buffer_across_slices_and_releases_on_transition() {
    use arrow_array::{StringViewArray, UInt8Array};
    use arrow_schema::TimeUnit;
    use bytes::Bytes;
    use par1_ir::schema::TimeUnit as IrTimeUnit;
    use par1_kernel::plain::decode_bytes::view_of;

    let backing = Arc::new(b"0123456789abcdef_ghijklmnopqrstuv_wxyz0123456789".to_vec());
    let backing_weak = Arc::downgrade(&backing);
    struct ArcVec(Arc<Vec<u8>>);
    impl AsRef<[u8]> for ArcVec {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }
    let page1 = Bytes::from_owner(ArcVec(backing));
    let page1_sb = IrBuf::from(page1.clone()).into_raw();

    let ts_utc_ty = I::Timestamp(IrTimeUnit::Microsecond, Some(Arc::from("UTC")));
    let ts_naive_ty = I::Timestamp(IrTimeUnit::Millisecond, None);
    let dec128_ty = I::Decimal128(18, 4);
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("s", I::Utf8View, false),
        IrField::new("b", I::UInt8, false),
        IrField::new("ts_utc", ts_utc_ty.clone(), false),
        IrField::new("ts_naive", ts_naive_ty.clone(), false),
        IrField::new("dec128", dec128_ty.clone(), false),
    ]));
    let mut converter = ArrowBatchConverter::try_new(Arc::clone(&schema)).unwrap();

    let make_batch = |view_sb: RawBuf, u8_sb: RawBuf, s_slice: &[u8], off: u32| {
        let view = view_of(s_slice, 0, off);
        let leaf = Utf8Views::try_new(
            IrBuf::from_vec(vec![view]),
            vec![view_sb].into_boxed_slice(),
            0,
            1,
        )
        .unwrap();
        let col_s = IrColumn::from_utf8_view(leaf, None).unwrap();
        let col_b = IrColumn::from_fixed(&I::UInt8, u8_sb, 0, 1, None).unwrap();
        let col_ts_utc =
            IrColumn::from_typed(&ts_utc_ty, IrBuf::from_vec(vec![1_000i64]), 0, 1, None).unwrap();
        let col_ts_naive =
            IrColumn::from_typed(&ts_naive_ty, IrBuf::from_vec(vec![2_000i64]), 0, 1, None)
                .unwrap();
        let col_dec =
            IrColumn::from_typed(&dec128_ty, IrBuf::from_vec(vec![123_456i128]), 0, 1, None)
                .unwrap();
        IrBatch::try_new(
            Arc::clone(&schema),
            vec![col_s, col_b, col_ts_utc, col_ts_naive, col_dec],
            1,
        )
        .unwrap()
    };

    let b1 = make_batch(
        IrBuf::from(page1.clone()).into_raw(),
        page1_sb.slice(0..16),
        &page1[0..16],
        0,
    );
    let r1 = converter.convert(b1).unwrap();
    let b2 = make_batch(
        IrBuf::from(page1.clone()).into_raw(),
        page1_sb.slice(16..32),
        &page1[17..33],
        17,
    );
    let r2 = converter.convert(b2).unwrap();

    let sv1 = r1
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let sv2 = r2
        .column(0)
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    assert_eq!(sv1.value(0), "0123456789abcdef");
    assert_eq!(sv2.value(0), "ghijklmnopqrstuv");
    assert!(
        sv1.data_buffers()[0].ptr_eq(&sv2.data_buffers()[0]),
        "consecutive batches on the same page must reuse cached arrow Buffer"
    );

    let u1 = r1.column(1).as_any().downcast_ref::<UInt8Array>().unwrap();
    let u2 = r2.column(1).as_any().downcast_ref::<UInt8Array>().unwrap();
    assert_eq!(u1.value(0), b'0');
    assert_eq!(u2.value(0), b'_');
    assert_eq!(
        u2.values().inner().as_ptr() as usize - u1.values().inner().as_ptr() as usize,
        16
    );

    assert_eq!(
        r2.column(2).data_type(),
        &DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC")))
    );
    assert_eq!(
        r2.column(3).data_type(),
        &DataType::Timestamp(TimeUnit::Millisecond, None)
    );
    assert_eq!(r2.column(4).data_type(), &DataType::Decimal128(18, 4));

    drop(page1);
    drop(page1_sb);
    drop(r1);
    drop(r2);
    assert!(backing_weak.upgrade().is_some());

    let page2 = Bytes::from_static(b"NEW_PAGE_PAYLOAD_LONG_ENOUGH_FOR_VIEW");
    let b3 = make_batch(
        IrBuf::from(page2.clone()).into_raw(),
        IrBuf::from(page2.clone()).into_raw(),
        &page2[0..16],
        0,
    );
    let _r3 = converter.convert(b3).unwrap();
    assert!(
        backing_weak.upgrade().is_none(),
        "transitioning to a new page must release previous cached page"
    );

    let mut bad_fsb = ArrowColumnConverter::new(DataType::FixedSizeBinary(-1));
    let fsb_col = IrColumn::from_fixed(
        &I::FixedSizeBinary(4),
        RawBuf::from_vec(vec![0u8; 4]),
        0,
        1,
        None,
    )
    .unwrap();
    assert!(bad_fsb.convert(fsb_col).is_err());

    let mut dec_conv = ArrowColumnConverter::new(DataType::Decimal128(18, 4));
    let wrong_col =
        IrColumn::from_typed(&I::Int32, IrBuf::from_vec(vec![1i32]), 0, 1, None).unwrap();
    assert!(dec_conv.convert(wrong_col).is_err());
}

#[test]
fn nested_column_plan_reuses_per_leaf_shared_buf_cache_across_batches() {
    use arrow_array::{FixedSizeListArray, MapArray, StringViewArray, UInt8Array};
    use bytes::Bytes;
    use par1_kernel::plain::decode_bytes::view_of;

    let make_tracked = |data: Vec<u8>| {
        let backing = Arc::new(data);
        let weak = Arc::downgrade(&backing);
        struct ArcVec(Arc<Vec<u8>>);
        impl AsRef<[u8]> for ArcVec {
            fn as_ref(&self) -> &[u8] {
                &self.0
            }
        }
        (Bytes::from_owner(ArcVec(backing)), weak)
    };

    let (page_k, weak_k) = make_tracked(b"key_long_enough_0_key_long_enough_1".to_vec());
    let (page_v, weak_v) = make_tracked(b"val_long_enough_0_val_long_enough_1".to_vec());
    let (page_p, weak_p) = make_tracked(b"prim_page_payload_0123456789abcdef".to_vec());
    let (page_f, weak_f) = make_tracked(b"fsl_long_enough_0_fsl_long_enough_1".to_vec());

    let map = IrMap::new(
        "entries",
        IrField::new("key", I::Utf8View, false),
        IrField::new("value", I::Utf8View, true),
        false,
    );
    let lst_item = IrField::new("item", I::UInt8, false);
    let fsl_item = IrField::new("item", I::Utf8View, true);
    let struct_fields = vec![
        IrField::new("m", I::Map(Box::new(map.clone())), true),
        IrField::new("lst", I::List(Box::new(lst_item.clone())), true),
    ];
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new(
            "nested_struct",
            I::Struct(struct_fields.into_boxed_slice()),
            true,
        ),
        IrField::new("fsl", I::FixedSizeList(Box::new(fsl_item), 1), true),
    ]));
    let mut converter = ArrowBatchConverter::try_new(Arc::clone(&schema)).unwrap();

    let make_view_col = |bytes: &Bytes, start: usize, len: usize| {
        let view = view_of(&bytes[start..start + len], 0, start as u32);
        let leaf = Utf8Views::try_new(
            IrBuf::from_vec(vec![view]),
            vec![IrBuf::from(bytes.clone()).into_raw()].into_boxed_slice(),
            0,
            1,
        )
        .unwrap();
        IrColumn::from_utf8_view(leaf, None).unwrap()
    };

    let make_batch = |pk: &Bytes, pv: &Bytes, pp: &Bytes, pf: &Bytes, off: usize| {
        let keys = make_view_col(pk, off, 17);
        let vals = make_view_col(pv, off, 17);
        let entries = IrColumn::from_struct(vec![keys, vals], 0, 1, None).unwrap();
        let map_col = IrColumn::from_list(
            Offsets::try_new(IrBuf::from_vec(vec![0i32, 1]), 0, 1).unwrap(),
            entries,
            None,
        )
        .unwrap();
        let prim_child = IrColumn::from_fixed(
            &I::UInt8,
            IrBuf::from(pp.clone()).into_raw().slice(off..off + 2),
            0,
            2,
            None,
        )
        .unwrap();
        let lst = IrColumn::from_list(
            Offsets::try_new(IrBuf::from_vec(vec![0i32, 2]), 0, 1).unwrap(),
            prim_child,
            None,
        )
        .unwrap();
        let st = IrColumn::from_struct(vec![map_col, lst], 0, 1, None).unwrap();
        let fsl_child = make_view_col(pf, off, 17);
        let fsl = IrColumn::from_fixed_list(1, fsl_child, 0, 1, None).unwrap();
        IrBatch::try_new(Arc::clone(&schema), vec![st, fsl], 1).unwrap()
    };

    let b1 = make_batch(&page_k, &page_v, &page_p, &page_f, 0);
    let r1 = converter.convert(b1).unwrap();
    let b2 = make_batch(&page_k, &page_v, &page_p, &page_f, 18);
    let r2 = converter.convert(b2).unwrap();

    let extract = |batch: &RecordBatch| {
        let st = batch
            .column(0)
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        let map = st.column(0).as_any().downcast_ref::<MapArray>().unwrap();
        let keys = map
            .keys()
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        let vals = map
            .values()
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        let lst = st.column(1).as_any().downcast_ref::<ListArray>().unwrap();
        let prims = lst.values().as_any().downcast_ref::<UInt8Array>().unwrap();
        let fsl = batch
            .column(1)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap();
        let fsl_v = fsl
            .values()
            .as_any()
            .downcast_ref::<StringViewArray>()
            .unwrap();
        (
            keys.data_buffers()[0].clone(),
            vals.data_buffers()[0].clone(),
            prims.values().inner().as_ptr() as usize,
            fsl_v.data_buffers()[0].clone(),
            keys.value(0).to_owned(),
            vals.value(0).to_owned(),
            fsl_v.value(0).to_owned(),
        )
    };
    let (k1, v1, p1, f1, ks1, vs1, fs1) = extract(&r1);
    let (k2, v2, p2, f2, ks2, vs2, fs2) = extract(&r2);
    assert_eq!(ks1, "key_long_enough_0");
    assert_eq!(ks2, "key_long_enough_1");
    assert_eq!(vs1, "val_long_enough_0");
    assert_eq!(vs2, "val_long_enough_1");
    assert_eq!(fs1, "fsl_long_enough_0");
    assert_eq!(fs2, "fsl_long_enough_1");
    assert!(k1.ptr_eq(&k2), "nested map key buffer must hit cache");
    assert!(v1.ptr_eq(&v2), "nested map value buffer must hit cache");
    assert_eq!(p2 - p1, 18, "nested list primitive slice must hit cache");
    assert!(
        f1.ptr_eq(&f2),
        "nested fixed-size list buffer must hit cache"
    );

    drop((
        k1, v1, f1, k2, v2, f2, r1, r2, page_k, page_v, page_p, page_f,
    ));
    assert!(weak_k.upgrade().is_some());
    assert!(weak_v.upgrade().is_some());
    assert!(weak_p.upgrade().is_some());
    assert!(weak_f.upgrade().is_some());

    let fresh = Bytes::from_static(b"fresh_page_payload_that_evicts_old_buffers");
    let b3 = make_batch(&fresh, &fresh, &fresh, &fresh, 0);
    let _r3 = converter.convert(b3).unwrap();
    assert!(weak_k.upgrade().is_none());
    assert!(weak_v.upgrade().is_none());
    assert!(weak_p.upgrade().is_none());
    assert!(weak_f.upgrade().is_none());
}
