//! Schema trees and descriptors.

use std::sync::Arc;

use par1_compat::*;
use par1_format::schema::{PrimitiveType, SchemaDescriptor};
use par1_format::types::ConvertedType;
use parquet::basic as pq;
use parquet::schema::types as pqt;

use crate::generate::{Rng, build_leaf, leaf_templates, random_schema};

/// Asserts that the native descriptor has the leaves of `parquet`'s.
fn assert_same_leaves(n: &SchemaDescriptor, o: &pqt::SchemaDescriptor) {
    assert_eq!(n.num_columns(), o.num_columns());
    for (n, o) in n.columns().iter().zip(o.columns()) {
        assert_eq!(n.path().parts(), o.path().parts());
        assert_eq!(n.max_def_level(), o.max_def_level());
        assert_eq!(n.max_rep_level(), o.max_rep_level());
        assert_eq!(
            n.repeated_ancestor_def_level(),
            o.repeated_ancestor_def_level()
        );
        assert_eq!(
            physical_type_to_parquet(n.physical_type()),
            o.physical_type()
        );
        assert_eq!(n.type_length().unwrap_or(-1), o.type_length());
        assert_eq!(n.precision().unwrap_or(-1), o.type_precision());
        assert_eq!(n.scale().unwrap_or(-1), o.type_scale());
        assert_eq!(
            converted_type_to_parquet(n.converted_type()).unwrap(),
            o.converted_type()
        );
        assert_eq!(
            n.logical_type().map(logical_type_to_parquet),
            o.logical_type_ref().cloned()
        );
        assert_eq!(sort_order_to_parquet(n.sort_order()), o.sort_order());
        let oi = o.get_basic_info();
        assert_eq!(n.field_id(), oi.has_id().then(|| oi.id()));
    }
}

fn nodes(t: &pqt::Type) -> usize {
    if t.is_group() {
        1 + t.get_fields().iter().map(|f| nodes(f)).sum::<usize>()
    } else {
        1
    }
}

#[test]
fn random_schemas_round_trip() {
    let mut rng = Rng(0x5eed_0001);
    for _ in 0..500 {
        let root = random_schema(&mut rng, 8);
        let o = pqt::SchemaDescriptor::new(Arc::new(root));
        let n = schema_descriptor_from_parquet(&o).unwrap();
        assert_same_leaves(&n, &o);
        assert_eq!(n.num_schema_elements(), nodes(o.root_schema()));

        // A leaf converted on its own equals the leaf of the converted
        // schema, repeated ancestor included.
        for (n, o) in n.columns().iter().zip(o.columns()) {
            assert_eq!(column_descriptor_from_parquet(o).unwrap(), **n);
        }

        let back = schema_descriptor_to_parquet(&n).unwrap();
        assert_eq!(back.root_schema(), o.root_schema());
        assert_eq!(back, o);

        // Native to `parquet` to native is the identity too.
        let again = schema_descriptor_from_parquet(&back).unwrap();
        assert_eq!(again, n);
    }
}

#[test]
fn every_annotation_round_trips() {
    let mut fields = Vec::new();
    for (i, leaf) in leaf_templates().iter().enumerate() {
        for (j, repetition) in [
            pq::Repetition::REQUIRED,
            pq::Repetition::OPTIONAL,
            pq::Repetition::REPEATED,
        ]
        .into_iter()
        .enumerate()
        {
            let id = (j != 1).then_some((i * 3 + j) as i32);
            fields.push(Arc::new(build_leaf(
                &format!("c{i}_{j}"),
                leaf,
                repetition,
                id,
            )));
        }
    }
    // Annotated groups: a list, a map, legacy converted types, a FILE.
    let element = Arc::new(build_leaf(
        "element",
        &leaf_templates()[1],
        pq::Repetition::OPTIONAL,
        None,
    ));
    let list = pqt::Type::group_type_builder("list")
        .with_repetition(pq::Repetition::REPEATED)
        .with_fields(vec![element])
        .build()
        .unwrap();
    fields.push(Arc::new(
        pqt::Type::group_type_builder("a_list")
            .with_repetition(pq::Repetition::OPTIONAL)
            .with_logical_type(Some(pq::LogicalType::List))
            .with_fields(vec![Arc::new(list)])
            .with_id(Some(-4))
            .build()
            .unwrap(),
    ));
    let key = Arc::new(build_leaf(
        "key",
        &leaf_templates()[21],
        pq::Repetition::REQUIRED,
        None,
    ));
    let key_value = pqt::Type::group_type_builder("key_value")
        .with_repetition(pq::Repetition::REPEATED)
        .with_converted_type(pq::ConvertedType::MAP_KEY_VALUE)
        .with_fields(vec![key])
        .build()
        .unwrap();
    fields.push(Arc::new(
        pqt::Type::group_type_builder("a_map")
            .with_repetition(pq::Repetition::REQUIRED)
            .with_converted_type(pq::ConvertedType::MAP)
            .with_fields(vec![Arc::new(key_value)])
            .build()
            .unwrap(),
    ));
    let uri = pqt::Type::primitive_type_builder("uri", pq::Type::BYTE_ARRAY)
        .with_repetition(pq::Repetition::OPTIONAL)
        .with_logical_type(Some(pq::LogicalType::String))
        .build()
        .unwrap();
    fields.push(Arc::new(
        pqt::Type::group_type_builder("a_file")
            .with_repetition(pq::Repetition::OPTIONAL)
            .with_logical_type(Some(pq::LogicalType::File))
            .with_fields(vec![Arc::new(uri)])
            .build()
            .unwrap(),
    ));
    fields.push(Arc::new(
        pqt::Type::group_type_builder("empty")
            .with_repetition(pq::Repetition::OPTIONAL)
            .build()
            .unwrap(),
    ));
    let root = pqt::Type::group_type_builder("annotated")
        .with_fields(fields)
        .build()
        .unwrap();

    let n = schema_type_from_parquet(&root).unwrap();
    assert_eq!(schema_type_to_parquet(&n).unwrap(), root);
    let o = pqt::SchemaDescriptor::new(Arc::new(root));
    let n = schema_descriptor_from_parquet(&o).unwrap();
    assert_same_leaves(&n, &o);
    assert_eq!(schema_descriptor_to_parquet(&n).unwrap(), o);

    // A single node converts on its own.
    let leaf = n.column(3);
    let o_leaf = primitive_type_to_parquet(leaf.primitive()).unwrap();
    assert_eq!(&o_leaf, o.column(3).self_type());
}

#[test]
fn unknown_converted_types_do_not_convert() {
    let leaf = PrimitiveType::builder("x", par1_format::types::PhysicalType::INT32)
        .with_converted_type(ConvertedType::_Unknown(50))
        .build();
    // The native builder may reject an unknown code; if it accepts it,
    // `parquet` cannot hold it.
    if let Ok(leaf) = &leaf {
        assert!(primitive_type_to_parquet(leaf).is_err());
    }
}
