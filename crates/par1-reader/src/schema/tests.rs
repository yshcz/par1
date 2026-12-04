use par1_format::schema::PrimitiveType;
use par1_format::types::Type as Physical;
use par1_ir::schema::{DataType, LossyTarget, TimeUnit};

use super::primitive;

#[test]
fn primitive_defaults_and_compatible_hints() {
    let binary = PrimitiveType::builder("b", Physical::BYTE_ARRAY)
        .build()
        .unwrap();
    let default = primitive::default_type(&binary);
    assert_eq!(default, DataType::Binary);
    assert!(primitive::is_unannotated_binary(&binary));
    let text = primitive::binary_as_string(default.clone());
    assert_eq!(primitive::view_type(text), DataType::Utf8View);

    let dictionary = DataType::Dictionary(Box::new(DataType::Int8), Box::new(DataType::Utf8));
    assert!(primitive::is_dictionary_value(&DataType::Utf8));
    assert_eq!(
        primitive::hinted_type(&default, Physical::BYTE_ARRAY, &dictionary),
        dictionary
    );
    assert!(!primitive::accepts(
        &default,
        Physical::BYTE_ARRAY,
        &DataType::Int32
    ));

    let timestamp = PrimitiveType::builder("t", Physical::INT96)
        .build()
        .unwrap();
    assert_eq!(
        primitive::lossy(
            &primitive::default_type(&timestamp),
            Physical::INT96,
            &DataType::Timestamp(TimeUnit::Microsecond, None),
        ),
        Some(LossyTarget::Int96BelowUnit)
    );
}

use par1_format::schema::{GroupType, SchemaDescriptor};
use par1_format::types::{ConvertedType, Repetition};

fn nested_schema() -> SchemaDescriptor {
    let item = PrimitiveType::builder("element", Physical::INT32)
        .with_repetition(Repetition::OPTIONAL)
        .with_id(4)
        .build()
        .unwrap();
    let repeated = GroupType::builder("list")
        .with_repetition(Repetition::REPEATED)
        .with_fields(vec![item.into()])
        .build()
        .unwrap();
    let list = GroupType::builder("items")
        .with_repetition(Repetition::OPTIONAL)
        .with_converted_type(ConvertedType::LIST)
        .with_id(3)
        .with_fields(vec![repeated.into()])
        .build()
        .unwrap();
    let binary = PrimitiveType::builder("b", Physical::BYTE_ARRAY)
        .with_repetition(Repetition::REQUIRED)
        .build()
        .unwrap();
    let root = GroupType::builder("s")
        .with_fields(vec![list.into(), binary.into()])
        .build()
        .unwrap();
    SchemaDescriptor::new(root)
}

#[test]
fn optional_list_and_element_have_distinct_levels() {
    let schema = nested_schema();
    let roots = super::visitor::Visitor::visit_schema(&schema).unwrap();
    let list = &roots[0];
    let super::ParquetFieldKind::List { element } = list.kind() else {
        panic!("expected an optional list");
    };
    assert_eq!(list.def_level(), 2);
    assert_eq!((element.rep_level(), element.def_level()), (1, 3));
    assert!(element.field().is_nullable());
}

#[test]
fn hints_change_native_types_but_keep_levels() {
    use super::{
        SchemaOptions,
        retarget::{Context, apply_hints},
        visitor::Visitor,
    };
    use par1_ir::schema::Field;

    let schema = nested_schema();
    let roots = Visitor::visit_schema(&schema).unwrap();
    let hints = [
        roots[0].field().clone(),
        Field::new("b", DataType::LargeUtf8, false),
    ];
    let options = SchemaOptions {
        force_view_types: true,
        ..Default::default()
    };
    let context = Context {
        columns: schema.columns(),
        options: &options,
    };
    let fields = apply_hints(&roots, Some(&hints), &context).unwrap();
    assert_eq!(fields[1].field().data_type(), &DataType::Utf8View);
    assert_eq!(fields[0].def_level(), roots[0].def_level());
}
