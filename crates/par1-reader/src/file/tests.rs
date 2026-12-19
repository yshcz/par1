use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
use par1_format::types::{ConvertedType, PhysicalType as Physical, Repetition};
use par1_ir::schema::IrType;

#[test]
fn native_metadata_remaps_keep_the_footer_and_page_provider() {
    use std::sync::Arc;

    use par1_format::metadata::{DecodedFooter, FileProperties};

    use crate::file::{ParquetFile, ParquetFooter, SparsePageIndex};

    let props = FileProperties::new(2, 0, None, None, None);
    let parquet = Arc::new(DecodedFooter::new(
        props,
        Arc::new(nested_schema()),
        Arc::from([]),
    ));
    let metadata = ParquetFile::from_footer(
        ParquetFooter::from_decoded(Arc::clone(&parquet), 100),
        Default::default(),
    )
    .unwrap()
    .with_page_index(Arc::new(SparsePageIndex::default()));
    let requested = par1_ir::schema::IrSchema::new(vec![metadata.schema().fields()[1].clone()]);
    let remapped = metadata.with_requested_schema(&requested).unwrap();
    assert_eq!(remapped.schema().as_ref(), &requested);
    assert!(remapped.leaf_mapping().field_for_leaf(0).is_none());
    assert!(remapped.leaf_mapping().field_for_leaf(1).is_some());
    assert_eq!(remapped.leaf_mapping().leaf_for_field_id(4), Some(0));
    let hinted = metadata.with_schema_hint(metadata.schema()).unwrap();
    assert_eq!(hinted.schema(), metadata.schema());
    for mapped in [remapped, hinted] {
        assert!(Arc::ptr_eq(
            &mapped.footer().materialize().unwrap(),
            &parquet
        ));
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

    use par1_format::metadata::{DecodedFooter, FileProperties};

    use crate::file::{ParquetFile, ParquetFooter};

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
        let schema = Arc::new(nested_structs(
            par1_ir::schema::MAX_NESTING_DEPTH,
            repetition,
        ));
        let open = |kv| {
            let props = FileProperties::new(2, 0, None, kv, None);
            let parquet = Arc::new(DecodedFooter::new(
                props,
                Arc::clone(&schema),
                Arc::from([]),
            ));
            ParquetFile::from_footer(
                ParquetFooter::from_decoded(parquet, 100),
                Default::default(),
            )
            .unwrap()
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
fn hints_change_native_types_but_keep_levels() {
    use par1_ir::schema::read::{HintSchema, ReadSchemaOptions, parquet_to_schema};
    use par1_ir::schema::{IrField, IrSchema};

    let schema = nested_schema();
    let default_mapping =
        parquet_to_schema(&schema, None, &ReadSchemaOptions::default(), None).unwrap();
    let roots = default_mapping.fields();
    let hint = HintSchema::from(&IrSchema::new(vec![
        roots[0].field().clone(),
        IrField::new("b", IrType::LargeUtf8, false),
    ]));
    let options = ReadSchemaOptions {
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
    use par1_ir::schema::read::parquet_to_requested;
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
    use par1_ir::schema::FieldMatching;
    use par1_ir::schema::read::{ReadSchemaOptions, parquet_to_requested, parquet_to_schema};

    let parquet = nested_schema();
    let mapping = parquet_to_schema(&parquet, None, &ReadSchemaOptions::default(), None).unwrap();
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

#[test]
fn bloom_offsets_cache_is_single_flight_and_retries_after_error() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    use par1_format::errors::ParquetError;

    use super::BloomOffsetsCache;

    // 1. Concurrent callers run the collector once and share one Arc<[u64]>.
    let cache = Arc::new(BloomOffsetsCache::default());
    let calls = Arc::new(AtomicUsize::new(0));
    let threads = 8usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let cache = Arc::clone(&cache);
        let calls = Arc::clone(&calls);
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            cache
                .get_or_try_init(|| {
                    calls.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    Ok(Arc::from([16u64, 64, 128]))
                })
                .unwrap()
        }));
    }
    let results: Vec<Arc<[u64]>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    for r in &results[1..] {
        assert!(Arc::ptr_eq(&results[0], r));
    }

    // 2. A failing initialization leaves the cache empty so a later caller can retry.
    let retry_cache = Arc::new(BloomOffsetsCache::default());
    let should_fail = Arc::new(AtomicBool::new(true));
    let retry_calls = Arc::new(AtomicUsize::new(0));
    let err = retry_cache
        .get_or_try_init(|| {
            retry_calls.fetch_add(1, Ordering::SeqCst);
            if should_fail.swap(false, Ordering::SeqCst) {
                Err(ParquetError::general("transient failure"))
            } else {
                Ok(Arc::from([42u64]))
            }
        })
        .unwrap_err();
    assert!(err.to_string().contains("transient failure"));
    assert!(retry_cache.get().is_none());

    let ok = retry_cache
        .get_or_try_init(|| {
            retry_calls.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::from([42u64]))
        })
        .unwrap();
    assert_eq!(retry_calls.load(Ordering::SeqCst), 2);
    assert_eq!(&*ok, &[42u64]);
    let second = retry_cache
        .get_or_try_init(|| {
            retry_calls.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::from([99u64]))
        })
        .unwrap();
    assert_eq!(retry_calls.load(Ordering::SeqCst), 2);
    assert!(Arc::ptr_eq(&ok, &second));
}

#[test]
fn parquet_file_bloom_structure_offsets_shared_across_threads_and_skipped_when_sized() {
    use std::sync::{Arc, Barrier};

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{BloomFilterOptions, ParquetWriter, WriteOptions};

    use crate::file::ParquetFile;
    use crate::settings::{FooterMode, OpenOptions};

    let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int64Array::from_iter_values(0..32))],
    )
    .unwrap();
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        schema,
        WriteOptions::new()
            .with_dictionary(false)
            .with_bloom_filter(Some(BloomFilterOptions::new())),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let bytes = Bytes::from(out);

    // Explicit `bloom_filter_length`: building a BloomFilterLoader never builds
    // the structure-offset table.
    let file = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let _bf = file.bloom_filter_loader(&[(0, 0)]).unwrap();
    assert!(
        !file.bloom_structure_offsets_cached(),
        "explicit bloom_filter_length must not initialize bloom_offsets"
    );

    // Concurrent `bloom_structure_offsets()` on cloned handles shares one buffer.
    let threads = 8usize;
    let barrier = Arc::new(Barrier::new(threads));
    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let f = file.clone();
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            b.wait();
            f.bloom_structure_offsets().unwrap()
        }));
    }
    let results: Vec<Arc<[u64]>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(file.bloom_structure_offsets_cached());
    assert!(!results[0].is_empty());
    for r in &results[1..] {
        assert!(Arc::ptr_eq(&results[0], r));
    }
}
