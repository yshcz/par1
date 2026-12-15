use arrow_array::types::Int8Type;
use arrow_array::{DictionaryArray, Int32Array, ListArray, StructArray};
use arrow_buffer::NullBuffer;
use par1_ir::column::{IrData as C, Offsets};
use par1_ir::schema::{IrField, IrType as I};

use super::*;
use crate::schema::depth::MAX_TYPE_DEPTH;

fn dictionary_type() -> I {
    I::Dictionary(Box::new(I::Int8), Box::new(I::Int32))
}

fn dictionary(values: Arc<IrColumn>) -> IrColumn {
    let keys = IrColumn::new(C::Int8(Values::Owned(vec![0, 1])), 0, 2, None).unwrap();
    IrColumn::new(
        C::Dictionary {
            keys: Box::new(keys),
            values,
        },
        0,
        2,
        None,
    )
    .unwrap()
}

fn values(start: i32) -> Arc<IrColumn> {
    Arc::new(
        IrColumn::new(C::Int32(Values::Owned(vec![start, start + 1])), 0, 2, None)
            .unwrap()
            .into_shared(),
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
    let list_item = IrField::new("item", I::Struct(vec![dictionary_field.clone()]), false);
    let schema = Arc::new(IrSchema::new(vec![
        dictionary_field,
        IrField::new("list", I::List(Box::new(list_item)), false),
    ]));
    let batch = |flat, nested| {
        let child = IrColumn::new(C::Struct(vec![dictionary(nested)]), 0, 2, None).unwrap();
        let list = IrColumn::new(
            C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 1, 2])),
                sizes: None,
                child: Box::new(child),
            },
            0,
            2,
            None,
        )
        .unwrap();
        IrBatch::new(Arc::clone(&schema), vec![dictionary(flat), list], 2).unwrap()
    };
    let mut converter = ArrowBatchConverter::try_new(Arc::clone(&schema)).unwrap();
    let flat = values(10);
    let nested = values(20);
    let old_flat = Arc::downgrade(&flat);
    let first = converter
        .convert(batch(Arc::clone(&flat), Arc::clone(&nested)))
        .unwrap();
    // SAFETY: these batches have matching schemas, non-null values, valid
    // monotonic list offsets, and dictionary keys within their dictionaries.
    let second = unsafe { converter.convert_trusted(batch(flat, Arc::clone(&nested))) }.unwrap();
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

    // Neither output batch retains the native Arc, but the cache must pin it
    // until replacement so a fresh dictionary can't reuse that identity.
    assert!(old_flat.upgrade().is_some());
    let third = converter.convert(batch(values(30), nested)).unwrap();
    assert!(old_flat.upgrade().is_none());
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
    let outer = Arc::new(dictionary(Arc::clone(&scalar)).into_shared());
    let ty = crate::convert::type_to_arrow(&dictionary_type()).unwrap();
    let mut pass = |outer: &Arc<IrColumn>| {
        cache.begin();
        let nested = cache
            .values::<false>(Arc::clone(outer), &ty, MAX_TYPE_DEPTH)
            .unwrap();
        let later = cache
            .values::<false>(Arc::clone(&sibling), &DataType::Int32, MAX_TYPE_DEPTH)
            .unwrap();
        (nested, later)
    };
    let (first, later) = pass(&outer);
    let (hit, later_hit) = pass(&outer);
    assert!(Arc::ptr_eq(&first, &hit));
    assert!(Arc::ptr_eq(&later, &later_hit));

    let replacement = Arc::new(dictionary(scalar).into_shared());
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
    let bitmap = Bitmap::new(Values::Owned(values), 5, 8).unwrap();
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
    let batch = IrBatch::new(schema, vec![], 7).unwrap();
    let output = converter.convert(batch).unwrap();
    assert_eq!(output.num_columns(), 0);
    assert_eq!(output.num_rows(), 7);
    assert!(Arc::ptr_eq(output.schema_ref(), converter.schema()));

    let other = IrSchema::new_with_metadata(vec![], [("source".into(), "other".into())]);
    assert!(
        converter
            .convert(IrBatch::with_schema(other, vec![], 7).unwrap())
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

    // Backing page with a weak ref so we verify cache eviction releases it.
    let backing = Arc::new(b"0123456789abcdef_ghijklmnopqrstuv_wxyz0123456789".to_vec());
    let backing_weak = Arc::downgrade(&backing);
    struct ArcVec(Arc<Vec<u8>>);
    impl AsRef<[u8]> for ArcVec {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }
    let page1 = Bytes::from_owner(ArcVec(backing));
    let page1_sb = SharedBuffer::from(page1.clone());

    let schema = Arc::new(IrSchema::new(vec![
        IrField::new("s", I::Utf8View, false),
        IrField::new("b", I::UInt8, false),
        IrField::new(
            "ts_utc",
            I::Timestamp(IrTimeUnit::Microsecond, Some(Arc::from("UTC"))),
            false,
        ),
        IrField::new(
            "ts_naive",
            I::Timestamp(IrTimeUnit::Millisecond, None),
            false,
        ),
        IrField::new("dec128", I::Decimal128(18, 4), false),
    ]));
    let mut converter = ArrowBatchConverter::try_new(Arc::clone(&schema)).unwrap();

    // Batch 1: view pointing into full `page1` and UInt8 slicing `page1[0..16]`.
    let make_batch = |view_sb: SharedBuffer, u8_sb: SharedBuffer, s_slice: &[u8], off: u32| {
        let view = view_of(s_slice, 0, off);
        let col_s = IrColumn::new(
            C::View {
                views: Values::Owned(vec![view]),
                buffers: vec![Values::Shared(view_sb)],
            },
            0,
            1,
            None,
        )
        .unwrap();
        let col_b = IrColumn::new(C::UInt8(Values::Shared(u8_sb)), 0, 1, None).unwrap();
        let col_ts_utc = IrColumn::new(C::Int64(Values::Owned(vec![1_000])), 0, 1, None).unwrap();
        let col_ts_naive = IrColumn::new(C::Int64(Values::Owned(vec![2_000])), 0, 1, None).unwrap();
        let col_dec =
            IrColumn::new(C::Decimal128(Values::Owned(vec![123_456])), 0, 1, None).unwrap();
        IrBatch::new(
            Arc::clone(&schema),
            vec![col_s, col_b, col_ts_utc, col_ts_naive, col_dec],
            1,
        )
        .unwrap()
    };

    let b1 = make_batch(
        SharedBuffer::from(page1.clone()),
        page1_sb.slice(0..16),
        &page1[0..16],
        0,
    );
    let r1 = converter.convert(b1).unwrap();
    // Batch 2: fresh `SharedBuffer` over the same `page1` AND disjoint slice `page1[16..32]`.
    let b2 = make_batch(
        SharedBuffer::from(page1.clone()),
        page1_sb.slice(16..32),
        &page1[17..33],
        17,
    );
    // SAFETY: valid test batch matching `schema`.
    let r2 = unsafe { converter.convert_trusted(b2) }.unwrap();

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
    // Same underlying `arrow_buffer::Buffer` allocation (ptr_eq on `data_buffers()[0]`).
    assert!(
        sv1.data_buffers()[0].ptr_eq(&sv2.data_buffers()[0]),
        "consecutive batches on the same page must reuse cached arrow Buffer"
    );

    let u1 = r1.column(1).as_any().downcast_ref::<UInt8Array>().unwrap();
    let u2 = r2.column(1).as_any().downcast_ref::<UInt8Array>().unwrap();
    assert_eq!(u1.value(0), b'0');
    assert_eq!(u2.value(0), b'_');
    // Both disjoint slices `[0..16]` and `[16..32]` share the same cached owner allocation.
    assert_eq!(
        u2.values().inner().as_ptr() as usize - u1.values().inner().as_ptr() as usize,
        16
    );

    // Parameterized DataTypes preserved exactly.
    assert_eq!(
        r2.column(2).data_type(),
        &DataType::Timestamp(TimeUnit::Microsecond, Some(Arc::from("UTC")))
    );
    assert_eq!(
        r2.column(3).data_type(),
        &DataType::Timestamp(TimeUnit::Millisecond, None)
    );
    assert_eq!(r2.column(4).data_type(), &DataType::Decimal128(18, 4));

    // Drop local page1 handles + r1/r2; cache still pins page1 until next page arrives.
    drop(page1);
    drop(page1_sb);
    drop(r1);
    drop(r2);
    assert!(backing_weak.upgrade().is_some());

    // Transition to a new page2: cache must drop page1 immediately.
    let page2 = Bytes::from_static(b"NEW_PAGE_PAYLOAD_LONG_ENOUGH_FOR_VIEW");
    let b3 = make_batch(
        SharedBuffer::from(page2.clone()),
        SharedBuffer::from(page2.clone()),
        &page2[0..16],
        0,
    );
    let _r3 = converter.convert(b3).unwrap();
    assert!(
        backing_weak.upgrade().is_none(),
        "transitioning to a new page must release previous cached page"
    );

    // Negative FixedSizeBinary width and mismatched primitive storage must still
    // reject cleanly via ArrowColumnConverter.
    let mut bad_fsb = ArrowColumnConverter::new(DataType::FixedSizeBinary(-1));
    let fsb_col = IrColumn::new(
        C::FixedSizeBinary {
            width: 4,
            values: Values::Owned(vec![0u8; 4]),
        },
        0,
        1,
        None,
    )
    .unwrap();
    assert!(bad_fsb.convert(fsb_col).is_err());

    let mut dec_conv = ArrowColumnConverter::new(DataType::Decimal128(18, 4));
    let wrong_col = IrColumn::new(C::Int32(Values::Owned(vec![1])), 0, 1, None).unwrap();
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

    let map_entries = IrField::new(
        "entries",
        I::Struct(vec![
            IrField::new("key", I::Utf8View, false),
            IrField::new("value", I::Utf8View, true),
        ]),
        false,
    );
    let schema = Arc::new(IrSchema::new(vec![
        IrField::new(
            "nested_struct",
            I::Struct(vec![
                IrField::new("m", I::Map(Box::new(map_entries), false), true),
                IrField::new(
                    "lst",
                    I::List(Box::new(IrField::new("item", I::UInt8, false))),
                    true,
                ),
            ]),
            true,
        ),
        IrField::new(
            "fsl",
            I::FixedSizeList(Box::new(IrField::new("item", I::Utf8View, true)), 1),
            true,
        ),
    ]));
    let mut converter = ArrowBatchConverter::try_new(Arc::clone(&schema)).unwrap();

    let make_view_col = |bytes: &Bytes, start: usize, len: usize| {
        let view = view_of(&bytes[start..start + len], 0, start as u32);
        IrColumn::new(
            C::View {
                views: Values::Owned(vec![view]),
                buffers: vec![Values::Shared(SharedBuffer::from(bytes.clone()))],
            },
            0,
            1,
            None,
        )
        .unwrap()
    };

    let make_batch = |pk: &Bytes, pv: &Bytes, pp: &Bytes, pf: &Bytes, off: usize| {
        let keys = make_view_col(pk, off, 17);
        let vals = make_view_col(pv, off, 17);
        let entries = IrColumn::new(C::Struct(vec![keys, vals]), 0, 1, None).unwrap();
        let map = IrColumn::new(
            C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 1])),
                sizes: None,
                child: Box::new(entries),
            },
            0,
            1,
            None,
        )
        .unwrap();
        let prim_child = IrColumn::new(
            C::UInt8(Values::Shared(
                SharedBuffer::from(pp.clone()).slice(off..off + 2),
            )),
            0,
            2,
            None,
        )
        .unwrap();
        let lst = IrColumn::new(
            C::List {
                offsets: Offsets::I32(Values::Owned(vec![0, 2])),
                sizes: None,
                child: Box::new(prim_child),
            },
            0,
            1,
            None,
        )
        .unwrap();
        let st = IrColumn::new(C::Struct(vec![map, lst]), 0, 1, None).unwrap();
        let fsl_child = make_view_col(pf, off, 17);
        let fsl = IrColumn::new(
            C::FixedSizeList {
                size: 1,
                child: Box::new(fsl_child),
            },
            0,
            1,
            None,
        )
        .unwrap();
        IrBatch::new(Arc::clone(&schema), vec![st, fsl], 1).unwrap()
    };

    let b1 = make_batch(&page_k, &page_v, &page_p, &page_f, 0);
    let r1 = converter.convert(b1).unwrap();
    let b2 = make_batch(&page_k, &page_v, &page_p, &page_f, 18);
    // SAFETY: valid test batch matching `schema`.
    let r2 = unsafe { converter.convert_trusted(b2) }.unwrap();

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
