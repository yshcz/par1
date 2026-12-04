use arrow_array::types::Int8Type;
use arrow_array::{DictionaryArray, Int32Array, ListArray, StructArray};
use arrow_buffer::NullBuffer;
use par1_ir::column::{ColumnData as C, Offsets};
use par1_ir::schema::{DataType as I, Field};

use super::*;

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
    let dictionary_field = Field::new("dict", dictionary_type(), false);
    let list_item = Field::new("item", I::Struct(vec![dictionary_field.clone()]), false);
    let schema = Arc::new(Schema::new(vec![
        dictionary_field,
        Field::new("list", I::List(Box::new(list_item)), false),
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
    let schema = Arc::new(Schema::new(vec![]));
    let mut converter = ArrowBatchConverter::try_new(Arc::clone(&schema)).unwrap();
    let batch = IrBatch::new(schema, vec![], 7).unwrap();
    let output = converter.convert(batch).unwrap();
    assert_eq!(output.num_columns(), 0);
    assert_eq!(output.num_rows(), 7);
    assert!(Arc::ptr_eq(output.schema_ref(), converter.schema()));

    let other = Schema::new_with_metadata(vec![], [("source".into(), "other".into())]);
    assert!(
        converter
            .convert(IrBatch::with_schema(other, vec![], 7).unwrap())
            .is_err()
    );
}
