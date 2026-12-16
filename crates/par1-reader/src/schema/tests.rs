use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
use par1_format::types::{ConvertedType, PhysicalType as Physical, Repetition};
use par1_ir::schema::read::{default_primitive_type, is_dictionary_value, visit_default_schema};
use par1_ir::schema::{IrType, ParquetFieldKind};

#[test]
fn primitive_defaults_and_dictionary_value_predicate() {
    let binary = PrimitiveType::builder("b", Physical::BYTE_ARRAY)
        .build()
        .unwrap();
    assert_eq!(default_primitive_type(&binary), IrType::Binary);
    assert!(is_dictionary_value(&IrType::Utf8));
    assert!(!is_dictionary_value(&IrType::Struct(Box::new([]))));
}

#[test]
fn native_metadata_remaps_keep_the_footer_and_page_provider() {
    use std::sync::Arc;

    use par1_format::metadata::{FileMetaData, ParquetMetaData};

    use crate::metadata::{ParquetPageIndex, PreparedMetadata};

    let file = FileMetaData::new(2, 0, None, None, Arc::new(nested_schema()), None);
    let parquet = Arc::new(ParquetMetaData::new(file, Arc::from([])));
    let metadata = PreparedMetadata::try_new(Arc::clone(&parquet), 100, Default::default())
        .unwrap()
        .with_page_index(Arc::new(ParquetPageIndex::default()));
    let requested = par1_ir::schema::IrSchema::new(vec![metadata.schema().fields()[1].clone()]);
    let remapped = metadata.with_requested_schema(&requested).unwrap();
    assert_eq!(remapped.schema().as_ref(), &requested);
    assert!(remapped.leaf_mapping().field_for_leaf(0).is_none());
    assert!(remapped.leaf_mapping().field_for_leaf(1).is_some());
    assert_eq!(remapped.leaf_mapping().leaf_for_field_id(4), Some(0));
    let hinted = metadata.with_schema_hint(metadata.schema()).unwrap();
    assert_eq!(hinted.schema(), metadata.schema());
    for mapped in [remapped, hinted] {
        assert!(Arc::ptr_eq(mapped.parquet_metadata(), &parquet));
        assert!(Arc::ptr_eq(
            mapped.page_index().unwrap(),
            metadata.page_index().unwrap()
        ));
        assert_eq!(mapped.file_size(), 100);
    }
}

#[test]
fn metadata_accepts_the_deepest_supported_group_schemas() {
    std::thread::Builder::new()
        .stack_size(8 << 20)
        .spawn(metadata_accepts_the_deepest_supported_group_schemas_inner)
        .unwrap()
        .join()
        .unwrap();
}

fn metadata_accepts_the_deepest_supported_group_schemas_inner() {
    use std::sync::Arc;

    use par1_format::metadata::{FileMetaData, ParquetMetaData};

    use crate::metadata::PreparedMetadata;

    fn nested_structs(depth: usize, repetition: Repetition) -> SchemaDescriptor {
        let mut node = PrimitiveType::builder("leaf", Physical::INT32)
            .build()
            .unwrap()
            .into();
        for i in 0..depth {
            node = GroupType::builder(&format!("g{i}"))
                .with_repetition(repetition)
                .with_fields(vec![node])
                .build()
                .unwrap()
                .into();
        }
        let root = GroupType::builder("root")
            .with_fields(vec![node])
            .build()
            .unwrap();
        SchemaDescriptor::new(root)
    }

    for repetition in [Repetition::OPTIONAL, Repetition::REPEATED] {
        let schema = Arc::new(nested_structs(super::MAX_NESTING_DEPTH, repetition));
        let open = |kv| {
            let footer = FileMetaData::new(2, 0, None, kv, Arc::clone(&schema), None);
            let parquet = Arc::new(ParquetMetaData::new(footer, Arc::from([])));
            PreparedMetadata::try_new(parquet, 100, Default::default()).unwrap()
        };
        let metadata = open(None);
        assert_eq!(
            metadata.leaf_mapping().field_for_leaf(0).unwrap().name(),
            "leaf"
        );
        let requested = metadata.schema();
        let remapped = metadata.with_requested_schema(requested).unwrap();
        assert_eq!(remapped.schema(), requested);

        let hint = par1_ir::schema::IrSchema::new_with_metadata(
            requested.fields().to_vec(),
            [("test_hint".into(), "present".into())],
        );
        let hinted = metadata.with_schema_hint(&hint).unwrap();
        assert_eq!(hinted.schema().as_ref(), &hint);
    }
}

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
    let roots = visit_default_schema(&schema).unwrap();
    let list = &roots[0];
    let ParquetFieldKind::List { element } = list.kind() else {
        panic!("expected an optional list");
    };
    assert_eq!(list.def_level(), 2);
    assert_eq!((element.rep_level(), element.def_level()), (1, 3));
    assert!(element.field().is_nullable());
}

#[test]
fn hints_change_native_types_but_keep_levels() {
    use super::{SchemaOptions, parquet_to_schema};
    use par1_ir::schema::{IrField, IrSchema};

    let schema = nested_schema();
    let roots = visit_default_schema(&schema).unwrap();
    let hint = IrSchema::new(vec![
        roots[0].field().clone(),
        IrField::new("b", IrType::LargeUtf8, false),
    ]);
    let options = SchemaOptions {
        force_view_types: true,
        ..Default::default()
    };
    let mapping = parquet_to_schema(&schema, None, &options, Some(&hint)).unwrap();
    let fields = mapping.fields();
    assert_eq!(fields[1].field().data_type(), &IrType::Utf8View);
    assert_eq!(fields[0].def_level(), roots[0].def_level());
}

#[test]
fn requested_fields_match_by_id_or_position_across_names() {
    use super::parquet_to_requested;
    use par1_ir::schema::{FieldMatching, IrField, IrSchema, PARQUET_FIELD_ID_META_KEY};

    let schema = nested_schema();
    let item = IrField::new("renamed_item", IrType::Int32, true);
    let requested = IrSchema::new(vec![
        IrField::new("renamed_list", IrType::List(Box::new(item)), true)
            .with_metadata([(PARQUET_FIELD_ID_META_KEY.to_owned(), "3".to_owned())]),
    ]);
    assert!(parquet_to_requested(&schema, &requested, FieldMatching::Name).is_err());
    for matching in [FieldMatching::Position, FieldMatching::FieldId] {
        let mapping = parquet_to_requested(&schema, &requested, matching).unwrap();
        let fields = mapping.fields();
        assert_eq!(fields[0].field().name(), "renamed_list");
        assert_eq!(
            fields[0].field().data_type(),
            requested.fields()[0].data_type()
        );
    }
}

#[test]
fn projection_retains_physical_lookup_and_remaps_roots() {
    use super::{SchemaOptions, parquet_to_requested, parquet_to_schema};
    use par1_ir::schema::FieldMatching;

    let parquet = nested_schema();
    let mapping = parquet_to_schema(&parquet, None, &SchemaOptions::default(), None).unwrap();
    assert_eq!(mapping.fields().len(), 2);
    assert_eq!(
        mapping.leaf_for_path(&["items", "list", "element"]),
        Some(0)
    );
    assert_eq!(mapping.leaves_for_path(&["items"]), [0]);
    assert_eq!(mapping.leaf_for_field_id(4), Some(0));
    assert_eq!(mapping.leaves_for_field_id(4), [0]);
    assert_eq!(mapping.field_for_leaf(0).unwrap().name(), "element");

    let subset = mapping.project_leaves(&[1]).unwrap();
    assert_eq!(subset.leaves(), [1]);
    assert_eq!(subset.root_for_leaf(1), Some(0));
    assert_eq!(subset.leaf_for_field_id(4), Some(0));
    assert!(subset.field_for_leaf(0).is_none());
    assert!(subset.project_leaves(&[0]).is_err());
    assert_eq!(mapping.project_roots(&[1]).unwrap().leaves(), [1]);

    let requested = parquet_to_requested(&parquet, subset.schema(), FieldMatching::Name).unwrap();
    assert_eq!(requested.leaves(), [1]);
}
