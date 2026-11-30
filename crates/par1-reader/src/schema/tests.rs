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
