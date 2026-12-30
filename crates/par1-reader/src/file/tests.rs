use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
use par1_format::types::{ConvertedType, PhysicalType as Physical, Repetition};
use par1_ir::schema::IrType;

#[test]
fn native_metadata_remaps_keep_the_footer_and_page_provider() {
    use std::sync::Arc;

    use par1_format::metadata::{DecodedFooter, FileMetadata, FileProperties};

    use crate::file::{ParquetFile, SparsePageIndex};

    let props = FileProperties::new(2, 0, None, None, None);
    let parquet = Arc::new(DecodedFooter::new(
        props,
        Arc::new(nested_schema()),
        Arc::from([]),
    ));
    let metadata = ParquetFile::from_metadata(
        FileMetadata::from(Arc::clone(&parquet)),
        100,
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

    use par1_format::metadata::{DecodedFooter, FileMetadata, FileProperties};

    use crate::file::ParquetFile;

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
            ParquetFile::from_metadata(FileMetadata::from(parquet), 100, Default::default())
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

    // Verify `LeafMapping` forwards `leaves_for_path`, `leaves_for_field_id`,
    // and `root_for_leaf` consistently, including unread leaves.
    let leaf_mapping = super::LeafMapping::new(subset);
    assert_eq!(leaf_mapping.leaves_for_path(&["items"]), [0]);
    assert_eq!(leaf_mapping.leaves_for_path(&[]), [0, 1]);
    assert_eq!(leaf_mapping.leaves_for_field_id(4), [0]);
    assert_eq!(leaf_mapping.root_for_leaf(0), None);
    assert_eq!(leaf_mapping.root_for_leaf(1), Some(0));
    assert_eq!(leaf_mapping.root_for_leaf(99), None);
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

#[test]
fn footer_bidirectional_navigation_matches_across_eager_and_lazy_modes() {
    use std::sync::Arc;

    use bytes::Bytes;
    use par1_format::metadata::{
        ColumnChunkMetadata, FileProperties, PARQUET_MAGIC, RowGroupMetadata, SortingColumn,
        encode_footer,
    };
    use par1_ir::pred::ColumnSelector;

    use crate::file::{ParquetFile, ParquetFooter};
    use crate::settings::{FooterMode, FooterOptions, OpenOptions};

    let id = PrimitiveType::builder("id", Physical::INT64)
        .with_repetition(Repetition::REQUIRED)
        .with_id(1)
        .build()
        .unwrap();
    let score = PrimitiveType::builder("score", Physical::DOUBLE)
        .with_repetition(Repetition::OPTIONAL)
        .with_id(2)
        .build()
        .unwrap();
    let tag = PrimitiveType::builder("tag", Physical::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .with_id(3)
        .build()
        .unwrap();
    let rank = PrimitiveType::builder("rank", Physical::INT32)
        .with_repetition(Repetition::REQUIRED)
        .with_id(4)
        .build()
        .unwrap();
    let meta_group = GroupType::builder("meta")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(10)
        .with_fields(vec![tag.into(), rank.into()])
        .build()
        .unwrap();
    let root = GroupType::builder("schema")
        .with_fields(vec![id.into(), score.into(), meta_group.into()])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));

    let num_rgs = 5usize;
    let num_cols = schema.num_columns();
    assert_eq!(num_cols, 4);

    let mut row_groups = Vec::with_capacity(num_rgs);
    let mut total_rows = 0i64;
    for rg_idx in 0..num_rgs {
        let rows = (rg_idx as i64 + 1) * 10;
        total_rows += rows;
        let mut rg = RowGroupMetadata::new()
            .with_num_rows(rows)
            .with_total_byte_size(rows * 32)
            .with_file_offset(Some((rg_idx as i64 + 1) * 1000))
            .with_ordinal(Some(rg_idx as i16))
            .with_sorting_columns(Some(vec![SortingColumn::new(0, false, false)]));
        for col_idx in 0..num_cols {
            let offset = (rg_idx * 1000 + col_idx * 100 + 4) as i64;
            let comp_size = ((rg_idx + 1) * 16 + col_idx * 8) as i64;
            rg.push_column(
                ColumnChunkMetadata::new()
                    .with_num_values(rows)
                    .with_data_page_offset(offset)
                    .with_total_compressed_size(comp_size)
                    .with_total_uncompressed_size(comp_size * 2),
            );
        }
        row_groups.push(rg);
    }

    let props = FileProperties::new(2, total_rows, Some("par1-test".into()), None, None);
    let mut buf = PARQUET_MAGIC.to_vec();
    encode_footer(&mut buf, &props, &schema, &row_groups, false).unwrap();
    let bytes = Bytes::from(buf);
    let file_size = bytes.len() as u64;

    let eager_footer = ParquetFooter::open(
        &bytes,
        FooterOptions::new().with_footer_mode(FooterMode::Eager),
    )
    .unwrap();
    let lazy_footer = ParquetFooter::open(
        &bytes,
        FooterOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    let eager_file = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Eager),
    )
    .unwrap();
    let lazy_file = ParquetFile::open(
        &bytes,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();

    assert!(!eager_footer.is_lazy());
    assert!(lazy_footer.is_lazy());
    assert_eq!(eager_footer.decoded_chunk_count(), None);
    assert_eq!(lazy_footer.decoded_chunk_count(), Some(0));
    assert!(eager_footer.as_decoded().is_some());
    assert!(lazy_footer.as_decoded().is_none());
    assert!(eager_footer.memory_size() > 0);
    assert!(lazy_footer.memory_size() > 0);
    assert_eq!(eager_footer.file_size(), file_size);
    assert_eq!(lazy_footer.file_size(), file_size);
    assert_eq!(eager_footer.properties().created_by(), Some("par1-test"));
    assert_eq!(lazy_file.properties().created_by(), Some("par1-test"));
    assert_eq!(eager_file.num_columns(), num_cols);
    assert_eq!(lazy_file.num_columns(), num_cols);
    assert_eq!(eager_footer.schema_ptr().num_columns(), num_cols);
    assert_eq!(lazy_footer.schema_ptr().num_columns(), num_cols);

    // Inspecting row-group summaries and column descriptors decodes 0 lazy chunks.
    let col_leaves: Vec<usize> = lazy_footer.columns().map(|c| c.leaf_index()).collect();
    assert_eq!(col_leaves, vec![0, 1, 2, 3]);
    let rev_col_leaves: Vec<usize> = lazy_file.columns().rev().map(|c| c.leaf_index()).collect();
    assert_eq!(rev_col_leaves, vec![3, 2, 1, 0]);
    let rg_indices: Vec<usize> = lazy_footer.row_groups().map(|rg| rg.index()).collect();
    assert_eq!(rg_indices, vec![0, 1, 2, 3, 4]);
    let rev_rg_indices: Vec<usize> = lazy_file.row_groups().rev().map(|rg| rg.index()).collect();
    assert_eq!(rev_rg_indices, vec![4, 3, 2, 1, 0]);
    assert_eq!(lazy_footer.decoded_chunk_count(), Some(0));
    assert_eq!(lazy_file.footer().decoded_chunk_count(), Some(0));

    let mut expected_row_offset = 0i64;
    for rg_idx in 0..num_rgs {
        let e_rg = eager_file.row_group(rg_idx).unwrap();
        let l_rg = lazy_file.row_group(rg_idx).unwrap();
        assert_eq!(e_rg.index(), rg_idx);
        assert_eq!(l_rg.index(), rg_idx);
        assert_eq!(e_rg.num_rows(), (rg_idx as i64 + 1) * 10);
        assert_eq!(l_rg.num_rows(), e_rg.num_rows());
        assert_eq!(e_rg.row_index_offset().unwrap(), expected_row_offset);
        assert_eq!(l_rg.row_index_offset().unwrap(), expected_row_offset);
        expected_row_offset += e_rg.num_rows();
        assert_eq!(e_rg.total_byte_size(), e_rg.num_rows() * 32);
        assert_eq!(l_rg.total_byte_size(), e_rg.total_byte_size());
        let expected_comp: i64 = (0..num_cols)
            .map(|col_idx| ((rg_idx + 1) * 16 + col_idx * 8) as i64)
            .sum();
        assert_eq!(e_rg.total_compressed_size(), Some(expected_comp));
        assert_eq!(l_rg.total_compressed_size(), Some(expected_comp));
        assert_eq!(e_rg.file_offset(), Some((rg_idx as i64 + 1) * 1000));
        assert_eq!(l_rg.file_offset(), e_rg.file_offset());
        assert_eq!(e_rg.ordinal(), Some(rg_idx as i16));
        assert_eq!(l_rg.ordinal(), e_rg.ordinal());
        assert_eq!(
            e_rg.sorting_columns(),
            Some([SortingColumn::new(0, false, false)].as_slice())
        );
        assert_eq!(l_rg.sorting_columns(), e_rg.sorting_columns());
        assert_eq!(e_rg.num_columns(), num_cols);
        assert_eq!(l_rg.num_columns(), num_cols);
        assert!(e_rg.as_decoded().is_some());
        assert!(l_rg.as_decoded().is_none());
    }
    assert_eq!(lazy_file.footer().decoded_chunk_count(), Some(0));

    let selectors = [
        (0usize, ColumnSelector::name("id")),
        (0, ColumnSelector::path(["id"])),
        (0, ColumnSelector::field_id(1)),
        (0, ColumnSelector::leaf(0)),
        (1, ColumnSelector::name("score")),
        (1, ColumnSelector::field_id(2)),
        (1, ColumnSelector::leaf(1)),
        (2, ColumnSelector::path(["meta", "tag"])),
        (2, ColumnSelector::field_id(3)),
        (2, ColumnSelector::leaf(2)),
        (3, ColumnSelector::path(["meta", "rank"])),
        (3, ColumnSelector::field_id(4)),
        (3, ColumnSelector::leaf(3)),
    ];

    for (expected_leaf, sel) in &selectors {
        let e_col = eager_file.column(sel).unwrap();
        let l_col = lazy_file.column(sel).unwrap();
        assert_eq!(e_col.leaf_index(), *expected_leaf);
        assert_eq!(l_col.leaf_index(), *expected_leaf);
        assert_eq!(e_col.num_row_groups(), num_rgs);
        assert_eq!(l_col.num_row_groups(), num_rgs);
        assert_eq!(e_col.descriptor().path(), l_col.descriptor().path());

        for rg_idx in 0..num_rgs {
            let e_by_col = eager_file.column(sel).unwrap().chunk(rg_idx).unwrap();
            let e_by_rg = eager_file.row_group(rg_idx).unwrap().column(sel).unwrap();
            let l_by_col = lazy_file.column(sel).unwrap().chunk(rg_idx).unwrap();
            let l_by_rg = lazy_file.row_group(rg_idx).unwrap().column(sel).unwrap();
            let f_by_col = lazy_footer.column(sel).unwrap().chunk(rg_idx).unwrap();
            let f_by_rg = lazy_footer.row_group(rg_idx).unwrap().column(sel).unwrap();

            assert_eq!(e_by_col, e_by_rg);
            assert_eq!(l_by_col, l_by_rg);
            assert_eq!(e_by_col, l_by_col);
            assert_eq!(f_by_col, f_by_rg);
            assert_eq!(f_by_col, e_by_col);
        }
    }

    // String slice convenience (`&str: Into<ColumnSelector>`).
    assert_eq!(
        eager_file.column("id").unwrap().chunk(2).unwrap(),
        lazy_file.row_group(2).unwrap().column("id").unwrap()
    );
}

#[test]
fn lazy_footer_iterators_decode_only_yielded_chunks() {
    use std::sync::Arc;

    use bytes::Bytes;
    use par1_format::metadata::{
        ColumnChunkMetadata, FileProperties, PARQUET_MAGIC, RowGroupMetadata, encode_footer,
    };

    use crate::file::ParquetFooter;
    use crate::settings::{FooterMode, FooterOptions};

    let fields: Vec<_> = ["c0", "c1", "c2", "c3"]
        .into_iter()
        .map(|name| {
            PrimitiveType::builder(name, Physical::INT64)
                .with_repetition(Repetition::REQUIRED)
                .build()
                .unwrap()
                .into()
        })
        .collect();
    let root = GroupType::builder("root")
        .with_fields(fields)
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));

    let num_rgs = 6usize;
    let num_cols = 4usize;
    let mut rgs = Vec::with_capacity(num_rgs);
    for rg_idx in 0..num_rgs {
        let mut rg = RowGroupMetadata::new()
            .with_num_rows(10)
            .with_total_byte_size(320);
        for col_idx in 0..num_cols {
            rg.push_column(
                ColumnChunkMetadata::new()
                    .with_num_values(10)
                    .with_data_page_offset((rg_idx * 100 + col_idx * 10 + 4) as i64)
                    .with_total_compressed_size(10)
                    .with_total_uncompressed_size(10),
            );
        }
        rgs.push(rg);
    }
    let props = FileProperties::new(2, 60, None, None, None);
    let mut raw = PARQUET_MAGIC.to_vec();
    encode_footer(&mut raw, &props, &schema, &rgs, false).unwrap();
    let bytes = Bytes::from(raw);

    let open_lazy = || {
        ParquetFooter::open(
            &bytes,
            FooterOptions::new().with_footer_mode(FooterMode::Lazy),
        )
        .unwrap()
    };

    // 1. `col.chunks().take(3)` decodes at most 3 chunks.
    let f1 = open_lazy();
    let col = f1.column("c1").unwrap();
    let mut iter = col.chunks();
    assert_eq!(iter.len(), num_rgs);
    let first_three: Vec<_> = iter.by_ref().take(3).map(Result::unwrap).collect();
    assert_eq!(first_three.len(), 3);
    assert_eq!(iter.len(), num_rgs - 3);
    assert_eq!(f1.decoded_chunk_count(), Some(3));
    for (rg_idx, chunk) in first_three.iter().enumerate() {
        assert_eq!(chunk.data_page_offset(), (rg_idx * 100 + 10 + 4) as i64);
    }

    // 2. `row_group.chunks().take(2)` decodes at most 2 chunks.
    let f2 = open_lazy();
    let rg = f2.row_group(4).unwrap();
    let mut rg_iter = rg.chunks();
    assert_eq!(rg_iter.len(), num_cols);
    let first_two: Vec<_> = rg_iter.by_ref().take(2).map(Result::unwrap).collect();
    assert_eq!(first_two.len(), 2);
    assert_eq!(rg_iter.len(), num_cols - 2);
    assert_eq!(f2.decoded_chunk_count(), Some(2));
    assert_eq!(first_two[0].data_page_offset(), 404);
    assert_eq!(first_two[1].data_page_offset(), 414);

    // 3. `nth` and `nth_back` skip without decoding skipped chunks.
    let f3 = open_lazy();
    let mut c_iter = f3.column("c2").unwrap().chunks();
    let rg2 = c_iter.nth(2).unwrap().unwrap();
    assert_eq!(rg2.data_page_offset(), 224);
    assert_eq!(c_iter.len(), 3);
    assert_eq!(f3.decoded_chunk_count(), Some(1));
    let rg4 = c_iter.nth_back(1).unwrap().unwrap();
    assert_eq!(rg4.data_page_offset(), 424);
    assert_eq!(c_iter.len(), 1);
    assert_eq!(f3.decoded_chunk_count(), Some(2));
    let rg3 = c_iter.next_back().unwrap().unwrap();
    assert_eq!(rg3.data_page_offset(), 324);
    assert_eq!(c_iter.len(), 0);
    assert!(c_iter.next().is_none());
    assert!(c_iter.next_back().is_none());
    assert_eq!(f3.decoded_chunk_count(), Some(3));

    let f4 = open_lazy();
    let mut r_iter = f4.row_group(1).unwrap().chunks();
    let c3 = r_iter.nth_back(0).unwrap().unwrap();
    assert_eq!(c3.data_page_offset(), 134);
    assert_eq!(r_iter.len(), 3);
    assert_eq!(f4.decoded_chunk_count(), Some(1));
    let c1 = r_iter.nth(1).unwrap().unwrap();
    assert_eq!(c1.data_page_offset(), 114);
    assert_eq!(r_iter.len(), 1);
    assert_eq!(f4.decoded_chunk_count(), Some(2));
}

#[test]
fn footer_column_resolution_handles_dotted_names_ambiguity_groups_and_bounds() {
    use std::sync::Arc;

    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, RowGroupMetadata,
    };
    use par1_ir::pred::ColumnSelector;

    use crate::file::ParquetFooter;

    let make_footer = |fields: Vec<par1_format::schema::SchemaType>| -> ParquetFooter {
        let root = GroupType::builder("root")
            .with_fields(fields)
            .build()
            .unwrap();
        let schema = Arc::new(SchemaDescriptor::new(root));
        let num_cols = schema.num_columns();
        let mut rg = RowGroupMetadata::new().with_num_rows(1);
        for i in 0..num_cols {
            rg.push_column(
                ColumnChunkMetadata::new()
                    .with_num_values(1)
                    .with_data_page_offset((i as i64 + 1) * 16),
            );
        }
        let props = FileProperties::new(2, 1, None, None, None);
        let decoded = Arc::new(DecodedFooter::new(props, schema, Arc::from([rg])));
        ParquetFooter::from_decoded(decoded, 1024)
    };

    fn assert_invalid<T: std::fmt::Debug>(res: crate::Result<T>, ctx: &str) -> String {
        let err = res.expect_err(ctx);
        assert!(
            matches!(err.kind(), ParquetErrorKind::InvalidInput(_)),
            "{ctx}: expected InvalidInput, got {err:?}"
        );
        err.to_string()
    }

    // 1. Dotted top-level column name `"a.b"` vs nested struct path `["a", "b"]`.
    let dotted_leaf = PrimitiveType::builder("a.b", Physical::INT32)
        .with_repetition(Repetition::REQUIRED)
        .build()
        .unwrap();
    let nested_b = PrimitiveType::builder("b", Physical::INT64)
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap();
    let group_a = GroupType::builder("a")
        .with_repetition(Repetition::OPTIONAL)
        .with_fields(vec![nested_b.into()])
        .build()
        .unwrap();
    let dotted_footer = make_footer(vec![dotted_leaf.into(), group_a.clone().into()]);
    assert_eq!(dotted_footer.column("a.b").unwrap().leaf_index(), 0);
    assert_eq!(
        dotted_footer
            .column(ColumnSelector::path(["a.b"]))
            .unwrap()
            .leaf_index(),
        0
    );
    assert_eq!(
        dotted_footer
            .column(ColumnSelector::path(["a", "b"]))
            .unwrap()
            .leaf_index(),
        1
    );
    assert_eq!(
        dotted_footer.column("a.b").unwrap().chunk(0).unwrap(),
        dotted_footer.row_group(0).unwrap().column("a.b").unwrap()
    );

    // Without top-level `"a.b"`, `Name("a.b")` MUST NOT dot-split into `["a", "b"]`.
    let nested_only = make_footer(vec![group_a.into()]);
    assert_invalid(
        nested_only.column("a.b"),
        "dotted Name must not dot-split into nested path",
    );
    assert_invalid(
        nested_only.row_group(0).unwrap().column("a.b"),
        "row_group dotted Name must not dot-split",
    );
    assert_eq!(
        nested_only
            .column(ColumnSelector::path(["a", "b"]))
            .unwrap()
            .leaf_index(),
        0
    );

    // 2. Ambiguous names (duplicate primitives AND primitive + group), ambiguous paths,
    //    ambiguous field_ids, group-not-leaf (including empty groups), and bounds.
    let dup0 = PrimitiveType::builder("dup", Physical::INT32)
        .with_repetition(Repetition::REQUIRED)
        .with_id(77)
        .build()
        .unwrap();
    let dup1 = PrimitiveType::builder("dup", Physical::INT32)
        .with_repetition(Repetition::REQUIRED)
        .with_id(77)
        .build()
        .unwrap();
    let mix_prim = PrimitiveType::builder("mix", Physical::INT32)
        .with_repetition(Repetition::REQUIRED)
        .with_id(88)
        .build()
        .unwrap();
    let mix_group = GroupType::builder("mix")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(88)
        .build()
        .unwrap();
    let empty_top = GroupType::builder("empty_grp")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(11)
        .build()
        .unwrap();
    let empty_nested = GroupType::builder("empty_child")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(12)
        .build()
        .unwrap();
    let nested_leaf = PrimitiveType::builder("leaf", Physical::INT32)
        .with_repetition(Repetition::OPTIONAL)
        .with_id(20)
        .build()
        .unwrap();
    let nested_mix_prim = PrimitiveType::builder("mix_child", Physical::INT32)
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap();
    let nested_mix_group = GroupType::builder("mix_child")
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap();
    let nested_group = GroupType::builder("nested")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(10)
        .with_fields(vec![
            nested_leaf.into(),
            empty_nested.into(),
            nested_mix_prim.into(),
            nested_mix_group.into(),
        ])
        .build()
        .unwrap();
    let gx0 = GroupType::builder("g")
        .with_repetition(Repetition::OPTIONAL)
        .with_fields(vec![
            PrimitiveType::builder("x", Physical::INT32)
                .with_repetition(Repetition::OPTIONAL)
                .build()
                .unwrap()
                .into(),
        ])
        .build()
        .unwrap();
    let gx1 = GroupType::builder("g")
        .with_repetition(Repetition::OPTIONAL)
        .with_fields(vec![
            PrimitiveType::builder("x", Physical::INT32)
                .with_repetition(Repetition::OPTIONAL)
                .build()
                .unwrap()
                .into(),
        ])
        .build()
        .unwrap();

    let complex = make_footer(vec![
        dup0.into(),
        dup1.into(),
        mix_prim.into(),
        mix_group.into(),
        empty_top.into(),
        nested_group.into(),
        gx0.into(),
        gx1.into(),
    ]);
    let rg0 = complex.row_group(0).unwrap();

    // Ambiguous name / path / field_id.
    assert_invalid(complex.column("dup"), "duplicate top-level primitives");
    assert_invalid(
        complex.column(ColumnSelector::path(["dup"])),
        "duplicate path",
    );
    assert_invalid(complex.column("mix"), "top-level primitive + empty group");
    let mix_path_msg = assert_invalid(
        complex.column(ColumnSelector::path(["mix"])),
        "top-level primitive + empty group by Path",
    );
    assert!(mix_path_msg.contains("ambiguous"), "{mix_path_msg}");
    let mix_id_msg = assert_invalid(
        complex.column(ColumnSelector::field_id(88)),
        "top-level primitive + empty group by FieldId",
    );
    assert!(mix_id_msg.contains("ambiguous"), "{mix_id_msg}");
    assert_invalid(
        rg0.column(ColumnSelector::path(["mix"])),
        "rg primitive + group by Path",
    );
    assert_invalid(
        rg0.column(ColumnSelector::field_id(88)),
        "rg primitive + group by FieldId",
    );
    let nested_mix_msg = assert_invalid(
        complex.column(ColumnSelector::path(["nested", "mix_child"])),
        "nested primitive + empty group by Path",
    );
    assert!(nested_mix_msg.contains("ambiguous"), "{nested_mix_msg}");
    assert_invalid(
        complex.column(ColumnSelector::path(["g", "x"])),
        "duplicate nested path",
    );
    assert_invalid(
        complex.column(ColumnSelector::field_id(77)),
        "duplicate field_id",
    );
    assert_invalid(
        rg0.column(ColumnSelector::field_id(77)),
        "rg duplicate field_id",
    );

    // Group-not-leaf (non-empty and empty, top-level and nested, Name/Path/FieldId).
    let grp_msg = assert_invalid(complex.column("nested"), "group by Name");
    assert!(
        grp_msg.contains("ColumnSelector::path"),
        "expected group error to suggest ColumnSelector::path, got: {grp_msg}"
    );
    assert_invalid(
        complex.column(ColumnSelector::path(["nested"])),
        "group by Path",
    );
    assert_invalid(
        complex.column(ColumnSelector::field_id(10)),
        "group by FieldId",
    );
    assert_invalid(complex.column("empty_grp"), "empty top-level group by Name");
    assert_invalid(
        complex.column(ColumnSelector::path(["empty_grp"])),
        "empty top-level group by Path",
    );
    assert_invalid(
        complex.column(ColumnSelector::field_id(11)),
        "empty top-level group by FieldId",
    );
    assert_invalid(
        complex.column(ColumnSelector::path(["nested", "empty_child"])),
        "empty nested group by Path",
    );
    assert_invalid(
        complex.column(ColumnSelector::field_id(12)),
        "empty nested group by FieldId",
    );
    assert_invalid(rg0.column("empty_grp"), "rg empty top-level group rejected");
    assert_invalid(
        rg0.column(ColumnSelector::field_id(12)),
        "rg empty nested group field_id rejected",
    );

    // Empty path and missing selectors.
    assert_invalid(
        complex.column(ColumnSelector::Path(Vec::new())),
        "empty path",
    );
    assert_invalid(complex.column("missing"), "missing Name");
    assert_invalid(
        complex.column(ColumnSelector::path(["nested", "missing"])),
        "missing Path",
    );
    assert_invalid(
        complex.column(ColumnSelector::field_id(999)),
        "missing FieldId",
    );

    // Out-of-bounds leaf index and row group index.
    let num_cols = complex.num_columns();
    assert_invalid(
        complex.column(ColumnSelector::leaf(num_cols)),
        "oob leaf on footer",
    );
    assert_invalid(
        rg0.column(ColumnSelector::leaf(num_cols)),
        "oob leaf on row_group",
    );
    assert_invalid(complex.row_group(1), "oob row_group on footer");
    assert_invalid(
        complex.column(ColumnSelector::leaf(0)).unwrap().chunk(1),
        "oob row_group on column.chunk",
    );

    // Unambiguous leaf inside `nested` still resolves cleanly.
    let leaf_col = complex.column(ColumnSelector::field_id(20)).unwrap();
    assert_eq!(
        leaf_col.leaf_index(),
        complex
            .column(ColumnSelector::path(["nested", "leaf"]))
            .unwrap()
            .leaf_index()
    );
}

#[test]
fn footer_open_metadata_loader_materialize_and_from_footer_round_trip() {
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};

    use crate::file::{ParquetFile, ParquetFooter};
    use crate::io::ReadAt;
    use crate::scan::ScanOptions;
    use crate::settings::{FooterMode, FooterOptions, OpenOptions, SchemaOptions};

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, true),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&schema),
        WriteOptions::new().with_max_row_group_rows(Some(8)),
    )
    .unwrap();
    for base in [0i64, 100] {
        let ids: Int64Array = (base..base + 8).collect();
        let names: StringArray = (base..base + 8)
            .map(|i| (i % 2 == 0).then(|| format!("v{i}")))
            .collect();
        let batch = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(ids), Arc::new(names)])
            .unwrap();
        writer.write(&batch).unwrap();
    }
    writer.finish().unwrap();
    let bytes = Bytes::from(out);
    let file_size = bytes.len() as u64;

    // 1. `FooterOptions` and `OpenOptions` embedded footer configuration.
    let f_opts = FooterOptions::new()
        .with_file_size(file_size)
        .with_footer_size_hint(64)
        .with_footer_mode(FooterMode::Lazy);
    assert_eq!(f_opts.file_size(), Some(file_size));
    assert_eq!(f_opts.footer_size_hint(), Some(64));
    assert_eq!(f_opts.footer_mode(), FooterMode::Lazy);

    let mut open_opts = OpenOptions::new().with_footer(f_opts);
    assert_eq!(open_opts.file_size(), Some(file_size));
    assert_eq!(open_opts.footer_size_hint(), Some(64));
    assert_eq!(open_opts.footer_mode(), FooterMode::Lazy);
    assert_eq!(open_opts.footer().footer_mode(), FooterMode::Lazy);
    *open_opts.footer_mut() = FooterOptions::new().with_footer_mode(FooterMode::Eager);
    assert_eq!(open_opts.footer_mode(), FooterMode::Eager);

    // 2. Drive `ParquetFooter::metadata_loader` (small hint forcing multi-round) and
    //    `ParquetFooter::metadata_loader_from_suffix`, plus `ParquetFile::metadata_loader*`.
    let drive = |mut loader: crate::MetadataLoader<ParquetFooter>| -> ParquetFooter {
        let mut reqs = Vec::new();
        loop {
            if let Some(footer) = loader.poll_metadata().unwrap() {
                return footer;
            }
            loader.drain_requests(&mut reqs);
            assert!(!reqs.is_empty());
            for req in std::mem::take(&mut reqs) {
                let slice = ReadAt::read_at(&bytes, req.range).unwrap();
                loader.complete(req.id, slice).unwrap();
            }
        }
    };
    let footer_from_loader = drive(ParquetFooter::metadata_loader(
        file_size,
        FooterOptions::new()
            .with_footer_size_hint(16)
            .with_footer_mode(FooterMode::Lazy),
    ));
    let tail = bytes.slice(bytes.len() - 16..);
    let footer_from_suffix = drive(
        ParquetFooter::metadata_loader_from_suffix(
            file_size,
            tail.clone(),
            FooterOptions::new().with_footer_mode(FooterMode::Eager),
        )
        .unwrap(),
    );
    assert!(footer_from_loader.is_lazy());
    assert!(!footer_from_suffix.is_lazy());
    assert_eq!(footer_from_loader.num_row_groups(), 2);
    assert_eq!(footer_from_suffix.num_rows(), 16);

    // Also exercise `ParquetFile::metadata_loader` / `metadata_loader_from_suffix`.
    let drive_file = |mut loader: crate::MetadataLoader<ParquetFile>| -> ParquetFile {
        let mut reqs = Vec::new();
        loop {
            if let Some(f) = loader.poll_metadata().unwrap() {
                return f;
            }
            loader.drain_requests(&mut reqs);
            for req in std::mem::take(&mut reqs) {
                let slice = ReadAt::read_at(&bytes, req.range).unwrap();
                loader.complete(req.id, slice).unwrap();
            }
        }
    };
    let file_from_loader = drive_file(ParquetFile::metadata_loader(
        file_size,
        OpenOptions::new().with_footer_mode(FooterMode::Lazy),
    ));
    let file_from_suffix = drive_file(
        ParquetFile::metadata_loader_from_suffix(
            file_size,
            tail,
            OpenOptions::new().with_footer_mode(FooterMode::Eager),
        )
        .unwrap(),
    );
    assert_eq!(file_from_loader.num_rows(), 16);
    assert_eq!(file_from_suffix.num_rows(), 16);

    // 3. `ParquetFooter::open` -> `materialize()` / `RowGroup::materialize()` ->
    //    `ParquetFile::from_footer` zero-I/O promotion + full read round trip.
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer =
            ParquetFooter::open(&bytes, FooterOptions::new().with_footer_mode(mode)).unwrap();
        assert_eq!(footer.is_lazy(), mode == FooterMode::Lazy);

        let materialized = footer.materialize().unwrap();
        if mode == FooterMode::Eager {
            assert!(std::ptr::eq(
                footer.as_decoded().unwrap(),
                materialized.as_ref()
            ));
        } else {
            assert!(footer.as_decoded().is_none());
        }
        assert_eq!(materialized.num_row_groups(), 2);
        assert_eq!(materialized.num_rows(), 16);

        let rg1_mat = footer.row_group(1).unwrap().materialize().unwrap();
        assert_eq!(rg1_mat.num_rows(), 8);
        assert_eq!(rg1_mat.num_columns(), 2);
        assert_eq!(
            rg1_mat.column(0).data_page_offset(),
            materialized.row_group(1).column(0).data_page_offset()
        );

        let file = ParquetFile::from_footer(footer, SchemaOptions::default()).unwrap();
        assert_eq!(file.file_size(), file_size);
        assert_eq!(file.num_rows(), 16);
        assert_eq!(file.num_row_groups(), 2);
        assert_eq!(file.num_columns(), 2);
        assert_eq!(file.footer().is_lazy(), mode == FooterMode::Lazy);

        let got_ids: Vec<i64> = file
            .scan(ScanOptions::default())
            .unwrap()
            .into_reader(bytes.clone())
            .flat_map(|b| {
                b.unwrap()
                    .column(0)
                    .unwrap()
                    .as_scalar_slice::<i64>()
                    .unwrap()
                    .to_vec()
            })
            .collect();
        let expected_ids: Vec<i64> = (0..8).chain(100..108).collect();
        assert_eq!(got_ids, expected_ids);
    }
}

#[test]
fn explicit_int96_nanosecond_override_is_distinct_from_default() {
    use par1_ir::schema::TimeUnit;
    use par1_ir::schema::read::Int96Timestamp;

    use crate::file::schema::ir_options;
    use crate::settings::SchemaOptions;

    let default_opts = SchemaOptions::default();
    assert_eq!(default_opts.int96_time_unit(), TimeUnit::Nanosecond);
    assert_eq!(default_opts.int96_time_unit_override(), None);
    assert_eq!(default_opts.int96_timezone(), None);
    assert!(ir_options(&default_opts).int96.is_none());

    for unit in [
        TimeUnit::Second,
        TimeUnit::Millisecond,
        TimeUnit::Microsecond,
        TimeUnit::Nanosecond,
    ] {
        let opts = SchemaOptions::new().with_int96_time_unit(unit);
        assert_eq!(opts.int96_time_unit(), unit);
        assert_eq!(opts.int96_time_unit_override(), Some(unit));
        assert_eq!(
            ir_options(&opts).int96,
            Some(Int96Timestamp {
                unit,
                timezone: None,
            })
        );
    }

    let tz_only = SchemaOptions::new().with_int96_timezone("America/New_York");
    assert_eq!(
        ir_options(&tz_only).int96,
        Some(Int96Timestamp {
            unit: TimeUnit::Nanosecond,
            timezone: Some("America/New_York".into()),
        })
    );

    let ns_with_tz = SchemaOptions::new()
        .with_int96_time_unit(TimeUnit::Nanosecond)
        .with_int96_timezone("America/New_York");
    assert_eq!(
        ir_options(&ns_with_tz).int96,
        Some(Int96Timestamp {
            unit: TimeUnit::Nanosecond,
            timezone: Some("America/New_York".into()),
        })
    );
}

/// Rewrites each `RowGroup` struct inside an encoded Thrift `FileMetaData`
/// body, replacing optional field 5 (`file_offset`) and field 6
/// (`total_compressed_size`) with caller-supplied `Option<i64>` overrides so
/// tests can exercise wire footers that omit or negate either field.
fn rewrite_footer_row_group_header_fields(
    framed: &[u8],
    file_offsets: &[Option<i64>],
    compressed_sizes: &[Option<i64>],
) -> bytes::Bytes {
    use par1_format::metadata::PARQUET_MAGIC;
    use par1_format::thrift::{Decoder, ElementType, FieldType, encode_varint, encode_zigzag};

    assert_eq!(&framed[framed.len() - 4..], PARQUET_MAGIC);
    let body_len = u32::from_le_bytes(
        framed[framed.len() - 8..framed.len() - 4]
            .try_into()
            .unwrap(),
    ) as usize;
    let body = &framed[framed.len() - 8 - body_len..framed.len() - 8];

    fn write_long_field_header(out: &mut Vec<u8>, id: i16, ty: FieldType) {
        out.push(ty as u8);
        encode_zigzag(out, i64::from(id));
    }

    let mut out_body = Vec::with_capacity(body.len());
    let mut r = Decoder::new(body);
    let mut last = 0i16;
    while let Some(f) = r.next_field(&mut last).unwrap() {
        if f.id == 4 && f.ty == FieldType::List {
            write_long_field_header(&mut out_body, 4, FieldType::List);
            let h = r.list_header().unwrap();
            let count = h.expect(ElementType::Struct).unwrap();
            assert_eq!(count, file_offsets.len());
            assert_eq!(count, compressed_sizes.len());
            if count < 15 {
                out_body.push(((count as u8) << 4) | (ElementType::Struct as u8));
            } else {
                out_body.push(0xf0 | (ElementType::Struct as u8));
                encode_varint(&mut out_body, count as u64);
            }
            for rg_idx in 0..count {
                let mut rg_last = 0i16;
                while let Some(rf) = r.next_field(&mut rg_last).unwrap() {
                    let val_start = body.len() - r.remaining();
                    r.skip(rf.ty).unwrap();
                    let val_end = body.len() - r.remaining();
                    if rf.id == 5 || rf.id == 6 {
                        continue;
                    }
                    write_long_field_header(&mut out_body, rf.id, rf.ty);
                    out_body.extend_from_slice(&body[val_start..val_end]);
                }
                if let Some(fo) = file_offsets[rg_idx] {
                    write_long_field_header(&mut out_body, 5, FieldType::I64);
                    encode_zigzag(&mut out_body, fo);
                }
                if let Some(cs) = compressed_sizes[rg_idx] {
                    write_long_field_header(&mut out_body, 6, FieldType::I64);
                    encode_zigzag(&mut out_body, cs);
                }
                out_body.push(0); // RowGroup stop
            }
        } else {
            let val_start = body.len() - r.remaining();
            r.skip(f.ty).unwrap();
            let val_end = body.len() - r.remaining();
            write_long_field_header(&mut out_body, f.id, f.ty);
            out_body.extend_from_slice(&body[val_start..val_end]);
        }
    }
    out_body.push(0); // FileMetaData stop

    let mut out = PARQUET_MAGIC.to_vec();
    out.extend_from_slice(&out_body);
    out.extend_from_slice(&(out_body.len() as u32).to_le_bytes());
    out.extend_from_slice(PARQUET_MAGIC);
    bytes::Bytes::from(out)
}

#[test]
fn footer_row_index_offset_caching_zero_row_groups_empty_and_errors() {
    use std::sync::{Arc, Barrier};

    use bytes::Bytes;
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, PARQUET_MAGIC, RowGroupMetadata,
        encode_footer,
    };

    use crate::file::ParquetFooter;
    use crate::settings::{FooterMode, FooterOptions};

    let leaf = PrimitiveType::builder("x", Physical::INT64)
        .with_repetition(Repetition::REQUIRED)
        .build()
        .unwrap();
    let root = GroupType::builder("root")
        .with_fields(vec![leaf.into()])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));

    let make_bytes = |row_counts: &[i64]| -> Bytes {
        let mut rgs = Vec::with_capacity(row_counts.len());
        let mut offset = 4i64;
        for &rows in row_counts {
            let rg = RowGroupMetadata::from_columns([ColumnChunkMetadata::new()
                .with_num_values(rows.max(0))
                .with_data_page_offset(offset)
                .with_total_compressed_size(64)
                .with_total_uncompressed_size(64)])
            .with_num_rows(rows)
            .with_total_byte_size(64)
            .with_file_offset(Some(offset));
            offset += 64;
            rgs.push(rg);
        }
        let total = row_counts.iter().copied().fold(0i64, i64::saturating_add);
        let props = FileProperties::new(2, total, None, None, None);
        let mut buf = PARQUET_MAGIC.to_vec();
        encode_footer(&mut buf, &props, &schema, &rgs, false).unwrap();
        Bytes::from(buf)
    };

    // 1. Empty file (0 row groups): empty offset table and empty byte-range result.
    let empty_bytes = make_bytes(&[]);
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer =
            ParquetFooter::open(&empty_bytes, FooterOptions::new().with_footer_mode(mode)).unwrap();
        assert!(footer.row_index_offsets().unwrap().is_empty());
        assert!(
            footer
                .row_groups_in_byte_range(0..u64::MAX)
                .unwrap()
                .is_empty()
        );
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
        }
    }

    // 2. Multi-RG file with 0-row row groups, memory accounting, and concurrent caching.
    let multi_bytes = make_bytes(&[10, 0, 25, 0, 5]);
    let expected = [0i64, 10, 10, 35, 35];
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer =
            ParquetFooter::open(&multi_bytes, FooterOptions::new().with_footer_mode(mode)).unwrap();
        let mem_before = footer.memory_size();
        for (rg_idx, &want) in expected.iter().enumerate() {
            assert_eq!(
                footer
                    .row_group(rg_idx)
                    .unwrap()
                    .row_index_offset()
                    .unwrap(),
                want
            );
        }
        let mem_after = footer.memory_size();
        assert_eq!(mem_after - mem_before, expected.len() * size_of::<i64>());
        assert_eq!(footer.row_index_offsets().unwrap(), &expected);
        assert_eq!(footer.memory_size(), mem_after);
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
        }

        // Concurrent access across cloned handles shares the cached table.
        let fresh =
            ParquetFooter::open(&multi_bytes, FooterOptions::new().with_footer_mode(mode)).unwrap();
        let threads = 8usize;
        let barrier = Arc::new(Barrier::new(threads));
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let f = fresh.clone();
            let b = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                b.wait();
                (0..expected.len())
                    .map(|i| f.row_group(i).unwrap().row_index_offset().unwrap())
                    .collect::<Vec<_>>()
            }));
        }
        for h in handles {
            assert_eq!(h.join().unwrap(), expected);
        }
        if mode == FooterMode::Lazy {
            assert_eq!(fresh.decoded_chunk_count(), Some(0));
        }
    }

    // 3. Exact `i64::MAX` starting-offset boundary succeeds and caches cleanly.
    //    (`[i64::MAX, 0]` opens in both modes; `[i64::MAX, 1]` opens in eager
    //    mode since lazy footer indexing rejects cumulative rows > `i64::MAX`.)
    let max_zero_bytes = make_bytes(&[i64::MAX, 0]);
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer =
            ParquetFooter::open(&max_zero_bytes, FooterOptions::new().with_footer_mode(mode))
                .unwrap();
        assert_eq!(footer.row_group(0).unwrap().row_index_offset().unwrap(), 0);
        assert_eq!(
            footer.row_group(1).unwrap().row_index_offset().unwrap(),
            i64::MAX
        );
        assert_eq!(footer.row_index_offsets().unwrap(), &[0, i64::MAX]);
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
        }
    }
    let max_one_bytes = make_bytes(&[i64::MAX, 1]);
    let eager_max_one = ParquetFooter::open(
        &max_one_bytes,
        FooterOptions::new().with_footer_mode(FooterMode::Eager),
    )
    .unwrap();
    assert_eq!(
        eager_max_one
            .row_group(0)
            .unwrap()
            .row_index_offset()
            .unwrap(),
        0
    );
    assert_eq!(
        eager_max_one
            .row_group(1)
            .unwrap()
            .row_index_offset()
            .unwrap(),
        i64::MAX
    );
    assert_eq!(eager_max_one.row_index_offsets().unwrap(), &[0, i64::MAX]);

    // 4. `i64` overflow on a later RG still allows valid prefix RGs to succeed
    //    via the prefix fallback, errors on the overflowing RG, and never
    //    poisons the cache.
    for (overflow_counts, expected_rg1) in [
        (&[i64::MAX, 1, 1][..], i64::MAX),
        (
            &[i64::MAX / 2 + 1, i64::MAX / 2 + 1, 1][..],
            i64::MAX / 2 + 1,
        ),
    ] {
        let rgs: Vec<_> = overflow_counts
            .iter()
            .map(|&n| {
                RowGroupMetadata::from_columns([ColumnChunkMetadata::default()]).with_num_rows(n)
            })
            .collect();
        let decoded = Arc::new(DecodedFooter::new(
            FileProperties::new(2, i64::MAX, None, None, None),
            Arc::clone(&schema),
            rgs.into(),
        ));
        let footer = ParquetFooter::from_decoded(decoded, 1024);
        let mem_before = footer.memory_size();
        assert_eq!(footer.row_group(0).unwrap().row_index_offset().unwrap(), 0);
        assert_eq!(
            footer.row_group(1).unwrap().row_index_offset().unwrap(),
            expected_rg1
        );
        let err = footer.row_group(2).unwrap().row_index_offset().unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::General(_))
                && err.to_string().contains("i64::MAX"),
            "unexpected overflow error: {err:?}"
        );
        // Whole-footer cache remains uninitialized (unpoisoned) after error.
        assert!(footer.row_index_offsets().is_err());
        assert_eq!(footer.memory_size(), mem_before);
        assert_eq!(footer.row_group(0).unwrap().row_index_offset().unwrap(), 0);
    }

    // 5. Negative `num_rows`: leading corrupt RG errors; trailing corrupt RG
    //    still lets earlier valid RGs succeed without poisoning the cache.
    let neg_first_bytes = make_bytes(&[-1]);
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer = ParquetFooter::open(
            &neg_first_bytes,
            FooterOptions::new().with_footer_mode(mode),
        )
        .unwrap();
        let err = footer.row_group(0).unwrap().row_index_offset().unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::General(_)) && err.to_string().contains("-1"),
            "{mode:?}: unexpected negative-row error: {err:?}"
        );
        assert!(footer.row_index_offsets().is_err());
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
        }
    }

    let trailing_corrupt_bytes = make_bytes(&[10, 20, -1]);
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer = ParquetFooter::open(
            &trailing_corrupt_bytes,
            FooterOptions::new().with_footer_mode(mode),
        )
        .unwrap();
        let mem_before = footer.memory_size();
        assert_eq!(footer.row_group(0).unwrap().row_index_offset().unwrap(), 0);
        assert_eq!(footer.row_group(1).unwrap().row_index_offset().unwrap(), 10);
        let err = footer.row_group(2).unwrap().row_index_offset().unwrap_err();
        assert!(
            matches!(err.kind(), ParquetErrorKind::General(_)) && err.to_string().contains("-1"),
            "{mode:?}: unexpected negative-row error: {err:?}"
        );
        // Cache was not poisoned; repeated valid prefix queries still succeed.
        assert!(footer.row_index_offsets().is_err());
        assert_eq!(footer.memory_size(), mem_before);
        assert_eq!(footer.row_group(0).unwrap().row_index_offset().unwrap(), 0);
        assert_eq!(footer.row_group(1).unwrap().row_index_offset().unwrap(), 10);
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
        }
    }

    let middle_corrupt_bytes = make_bytes(&[10, -5, 20]);
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer = ParquetFooter::open(
            &middle_corrupt_bytes,
            FooterOptions::new().with_footer_mode(mode),
        )
        .unwrap();
        assert_eq!(footer.row_group(0).unwrap().row_index_offset().unwrap(), 0);
        assert!(footer.row_group(1).unwrap().row_index_offset().is_err());
        assert!(footer.row_group(2).unwrap().row_index_offset().is_err());
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
        }
    }
}

#[test]
fn footer_row_groups_in_byte_range_fast_lazy_and_fallbacks() {
    use std::sync::Arc;

    use arrow_array::{Int64Array, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;
    use par1_arrow::writer::{ParquetWriter, WriteOptions};
    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, PARQUET_MAGIC, RowGroupMetadata,
        encode_footer,
    };

    use crate::file::ParquetFooter;
    use crate::settings::{FooterMode, FooterOptions};

    let fields: Vec<_> = ["c0", "c1", "c2"]
        .into_iter()
        .map(|name| {
            PrimitiveType::builder(name, Physical::INT64)
                .with_repetition(Repetition::REQUIRED)
                .build()
                .unwrap()
                .into()
        })
        .collect();
    let root = GroupType::builder("root")
        .with_fields(fields)
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));

    // Four row groups covering distinct column-0 dict/data patterns and sizes:
    // - RG 0: rows=10, dict=Some(100), data=140 -> start=100; chunks=[40, 80, 80] sum=200 -> midpoint=200
    // - RG 1: rows=10, dict=Some(0) (legacy sentinel), data=400 -> start=400; chunks=[50, 50, 101] sum=201 -> midpoint=500 (floor div)
    // - RG 2: rows=0, dict=Some(950) (dict > data), data=800 -> start=800; chunks=[0, 0, 0] sum=0 -> midpoint=800
    // - RG 3: rows=10, dict=None, data=1200 -> start=1200; chunks=[100, 150, 150] sum=400 -> midpoint=1400
    let rg_specs = [
        (10i64, Some(100i64), 140i64, [40i64, 80, 80], 100i64),
        (10, Some(0), 400, [50, 50, 101], 400),
        (0, Some(950), 800, [0, 0, 0], 800),
        (10, None, 1200, [100, 150, 150], 1200),
    ];
    let expected_midpoints = [200u64, 500, 800, 1400];

    let mut rgs = Vec::with_capacity(rg_specs.len());
    for (rows, dict_off, data_off, chunk_sizes, file_off) in rg_specs {
        let mut rg = RowGroupMetadata::new()
            .with_num_rows(rows)
            .with_total_byte_size(512)
            .with_file_offset(Some(file_off));
        for (col_idx, &sz) in chunk_sizes.iter().enumerate() {
            let mut chunk = ColumnChunkMetadata::new()
                .with_num_values(rows)
                .with_data_page_offset(data_off + (col_idx as i64) * 10)
                .with_total_compressed_size(sz)
                .with_total_uncompressed_size(sz);
            if col_idx == 0 {
                chunk.set_dictionary_page_offset(dict_off);
            }
            rg.push_column(chunk);
        }
        rgs.push(rg);
    }
    let props = FileProperties::new(2, 30, None, None, None);
    let mut base_framed = PARQUET_MAGIC.to_vec();
    encode_footer(&mut base_framed, &props, &schema, &rgs, false).unwrap();

    let assert_splits = |footer: &ParquetFooter| {
        // Exact midpoint half-open boundary checks for every row group.
        for (rg_idx, &mid) in expected_midpoints.iter().enumerate() {
            assert_eq!(
                footer.row_groups_in_byte_range(mid..mid + 1).unwrap(),
                vec![rg_idx]
            );
            assert!(
                !footer
                    .row_groups_in_byte_range(0..mid)
                    .unwrap()
                    .contains(&rg_idx)
            );
        }
        assert_eq!(footer.row_groups_in_byte_range(200..500).unwrap(), vec![0]);
        assert_eq!(
            footer.row_groups_in_byte_range(200..501).unwrap(),
            vec![0, 1]
        );
        assert_eq!(footer.row_groups_in_byte_range(500..800).unwrap(), vec![1]);
        assert_eq!(
            footer.row_groups_in_byte_range(0..2000).unwrap(),
            vec![0, 1, 2, 3]
        );
        // Empty and inverted ranges.
        assert!(footer.row_groups_in_byte_range(0..0).unwrap().is_empty());
        assert!(
            footer
                .row_groups_in_byte_range(500..500)
                .unwrap()
                .is_empty()
        );
        let inverted = std::ops::Range {
            start: 900,
            end: 400,
        };
        assert!(
            footer
                .row_groups_in_byte_range(inverted)
                .unwrap()
                .is_empty()
        );

        // Contiguous disjoint splits partition all row groups without gaps or duplicates.
        let split_bounds = [0u64, 200, 500, 800, 1400, 2000];
        let mut partitioned = Vec::new();
        for win in split_bounds.windows(2) {
            partitioned.extend(footer.row_groups_in_byte_range(win[0]..win[1]).unwrap());
        }
        assert_eq!(partitioned, vec![0, 1, 2, 3]);
    };

    // 1. Fast path: both `file_offset` and `total_compressed_size` present -> 0 lazy chunks decoded.
    let full_bytes = Bytes::from(base_framed.clone());
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer =
            ParquetFooter::open(&full_bytes, FooterOptions::new().with_footer_mode(mode)).unwrap();
        assert_splits(&footer);
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
        }
    }

    // 2. Partial fallback: `file_offset` omitted, `total_compressed_size` present -> decodes only col 0.
    let no_file_offset = rewrite_footer_row_group_header_fields(
        &base_framed,
        &[None, None, None, None],
        &[Some(200), Some(201), Some(0), Some(400)],
    );
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer =
            ParquetFooter::open(&no_file_offset, FooterOptions::new().with_footer_mode(mode))
                .unwrap();
        for rg_idx in 0..4 {
            assert_eq!(footer.row_group(rg_idx).unwrap().file_offset(), None);
            assert!(
                footer
                    .row_group(rg_idx)
                    .unwrap()
                    .total_compressed_size()
                    .is_some()
            );
        }
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
            // Empty range short-circuits before decoding any chunk.
            assert!(
                footer
                    .row_groups_in_byte_range(500..500)
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(footer.decoded_chunk_count(), Some(0));
            // One scan decodes only column 0 of each row group (4 chunks, not 4 * 3 = 12).
            assert_eq!(
                footer.row_groups_in_byte_range(0..2000).unwrap(),
                vec![0, 1, 2, 3]
            );
            assert_eq!(footer.decoded_chunk_count(), Some(4));
        }
        assert_splits(&footer);
    }

    // 3. Partial fallback: `file_offset` present, `total_compressed_size` omitted -> sums chunks.
    let no_comp_size = rewrite_footer_row_group_header_fields(
        &base_framed,
        &[Some(100), Some(400), Some(800), Some(1200)],
        &[None, None, None, None],
    );
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer =
            ParquetFooter::open(&no_comp_size, FooterOptions::new().with_footer_mode(mode))
                .unwrap();
        for rg_idx in 0..4 {
            assert!(footer.row_group(rg_idx).unwrap().file_offset().is_some());
            assert_eq!(
                footer.row_group(rg_idx).unwrap().total_compressed_size(),
                None
            );
        }
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
        }
        assert_splits(&footer);
    }

    // 4. Full fallback: BOTH `file_offset` and `total_compressed_size` omitted (e.g. older parquet-cpp-arrow).
    //    Column 0 must be decoded at most once per RG (4 * 3 = 12, not 16).
    let both_omitted = rewrite_footer_row_group_header_fields(
        &base_framed,
        &[None, None, None, None],
        &[None, None, None, None],
    );
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer =
            ParquetFooter::open(&both_omitted, FooterOptions::new().with_footer_mode(mode))
                .unwrap();
        if mode == FooterMode::Lazy {
            assert_eq!(footer.decoded_chunk_count(), Some(0));
            assert_eq!(
                footer.row_groups_in_byte_range(0..2000).unwrap(),
                vec![0, 1, 2, 3]
            );
            assert_eq!(footer.decoded_chunk_count(), Some(4 * 3));
        }
        assert_splits(&footer);
    }

    // 5. Negative `file_offset` / `total_compressed_size` fall back cleanly to valid column chunks.
    let neg_headers = rewrite_footer_row_group_header_fields(
        &base_framed,
        &[Some(-1), Some(-7), Some(-9), Some(-11)],
        &[Some(-10), Some(-20), Some(-30), Some(-40)],
    );
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer =
            ParquetFooter::open(&neg_headers, FooterOptions::new().with_footer_mode(mode)).unwrap();
        assert_eq!(footer.row_group(0).unwrap().file_offset(), Some(-1));
        assert_eq!(
            footer.row_group(0).unwrap().total_compressed_size(),
            Some(-10)
        );
        assert_splits(&footer);
    }

    // 6. Fallback error cases: negative col-0 offset, negative chunk size, chunk sum overflow,
    //    and 0-column RG without `file_offset`.
    let make_eager_single = |rg: RowGroupMetadata, s: Arc<SchemaDescriptor>| -> ParquetFooter {
        let decoded = Arc::new(DecodedFooter::new(
            FileProperties::new(2, rg.num_rows(), None, None, None),
            s,
            Arc::from([rg]),
        ));
        ParquetFooter::from_decoded(decoded, 10_000)
    };

    let mut neg_page_rg = RowGroupMetadata::new()
        .with_num_rows(1)
        .with_total_compressed_size(Some(100));
    for _ in 0..3 {
        neg_page_rg.push_column(
            ColumnChunkMetadata::new()
                .with_data_page_offset(-5)
                .with_total_compressed_size(10),
        );
    }
    let err = make_eager_single(neg_page_rg, Arc::clone(&schema))
        .row_groups_in_byte_range(0..1000)
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_))
            && err.to_string().contains("negative page offset"),
        "{err:?}"
    );

    let mut neg_chunk_sz_rg = RowGroupMetadata::new()
        .with_num_rows(1)
        .with_file_offset(Some(100));
    neg_chunk_sz_rg.push_column(ColumnChunkMetadata::new().with_total_compressed_size(10));
    neg_chunk_sz_rg.push_column(ColumnChunkMetadata::new().with_total_compressed_size(-3));
    neg_chunk_sz_rg.push_column(ColumnChunkMetadata::new().with_total_compressed_size(10));
    let err = make_eager_single(neg_chunk_sz_rg, Arc::clone(&schema))
        .row_groups_in_byte_range(0..1000)
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_))
            && err.to_string().contains("negative compressed size"),
        "{err:?}"
    );

    let mut overflow_sum_rg = RowGroupMetadata::new()
        .with_num_rows(1)
        .with_file_offset(Some(100));
    for _ in 0..3 {
        overflow_sum_rg
            .push_column(ColumnChunkMetadata::new().with_total_compressed_size(i64::MAX));
    }
    let err = make_eager_single(overflow_sum_rg, Arc::clone(&schema))
        .row_groups_in_byte_range(0..1000)
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)) && err.to_string().contains("overflow"),
        "{err:?}"
    );

    let empty_schema = Arc::new(SchemaDescriptor::new(
        GroupType::builder("empty").build().unwrap(),
    ));
    let no_col_no_off = RowGroupMetadata::new().with_num_rows(5);
    let err = make_eager_single(no_col_no_off, Arc::clone(&empty_schema))
        .row_groups_in_byte_range(0..100)
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "{err:?}"
    );
    let no_col_with_off = RowGroupMetadata::new()
        .with_num_rows(5)
        .with_file_offset(Some(4));
    assert_eq!(
        make_eager_single(no_col_with_off, empty_schema)
            .row_groups_in_byte_range(4..5)
            .unwrap(),
        vec![0]
    );

    // 7. Real multi-RG file written by `ParquetWriter`: fast lazy path with 0 decoded chunks.
    let arrow_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]));
    let mut out = Vec::new();
    let mut writer = ParquetWriter::try_new_with(
        &mut out,
        Arc::clone(&arrow_schema),
        WriteOptions::new().with_max_row_group_rows(Some(16)),
    )
    .unwrap();
    for base in [0i64, 16, 32, 48] {
        let a: Int64Array = (base..base + 16).collect();
        let b: Int64Array = (base..base + 16).map(|v| v * 3).collect();
        let batch = RecordBatch::try_new(Arc::clone(&arrow_schema), vec![Arc::new(a), Arc::new(b)])
            .unwrap();
        writer.write(&batch).unwrap();
    }
    writer.finish().unwrap();
    let real_bytes = Bytes::from(out);
    let file_size = real_bytes.len() as u64;

    let eager = ParquetFooter::open(
        &real_bytes,
        FooterOptions::new().with_footer_mode(FooterMode::Eager),
    )
    .unwrap();
    let lazy = ParquetFooter::open(
        &real_bytes,
        FooterOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert_eq!(eager.num_row_groups(), 4);
    let step = (file_size / 3).max(1);
    let ranges = [0..step, step..2 * step, 2 * step..file_size];
    let mut eager_all = Vec::new();
    let mut lazy_all = Vec::new();
    for range in ranges {
        let e = eager.row_groups_in_byte_range(range.clone()).unwrap();
        let l = lazy.row_groups_in_byte_range(range).unwrap();
        assert_eq!(e, l);
        eager_all.extend(e);
        lazy_all.extend(l);
    }
    assert_eq!(eager_all, vec![0, 1, 2, 3]);
    assert_eq!(lazy_all, vec![0, 1, 2, 3]);
    for rg_idx in 0..4 {
        assert_eq!(
            lazy.row_group(rg_idx).unwrap().row_index_offset().unwrap(),
            (rg_idx as i64) * 16
        );
        assert!(
            lazy.row_group(rg_idx)
                .unwrap()
                .total_compressed_size()
                .unwrap()
                > 0
        );
    }
    assert_eq!(lazy.decoded_chunk_count(), Some(0));
}

#[test]
fn footer_row_groups_in_byte_range_hardening_and_lazy_short_circuit() {
    use std::sync::Arc;

    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileProperties, PARQUET_MAGIC, RowGroupMetadata,
        encode_footer,
    };

    use crate::file::ParquetFooter;
    use crate::settings::{FooterMode, FooterOptions};

    let fields: Vec<_> = ["c0", "c1", "c2"]
        .into_iter()
        .map(|name| {
            PrimitiveType::builder(name, Physical::INT64)
                .with_repetition(Repetition::REQUIRED)
                .build()
                .unwrap()
                .into()
        })
        .collect();
    let root = GroupType::builder("root")
        .with_fields(fields)
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(root));

    // Four non-empty row groups with known column-0 starts and chunk sums:
    // - RG 0: dict=Some(100), data=140 -> start=100; chunks=[40, 80, 80] sum=200 -> midpoint=200, end=300
    // - RG 1: dict=None,      data=400 -> start=400; chunks=[50, 50, 100] sum=200 -> midpoint=500, end=600
    // - RG 2: dict=None,      data=800 -> start=800; chunks=[100, 100, 200] sum=400 -> midpoint=1000, end=1200
    // - RG 3: dict=None,      data=1400 -> start=1400; chunks=[100, 150, 150] sum=400 -> midpoint=1600, end=1800
    let rg_specs: &[(Option<i64>, i64, [i64; 3], i64)] = &[
        (Some(100), 140, [40, 80, 80], 100),
        (None, 400, [50, 50, 100], 400),
        (None, 800, [100, 100, 200], 800),
        (None, 1400, [100, 150, 150], 1400),
    ];
    let expected_midpoints = [200u64, 500, 1000, 1600];

    let mut rgs = Vec::with_capacity(rg_specs.len());
    for &(dict_off, data_off, chunk_sizes, file_off) in rg_specs {
        let mut rg = RowGroupMetadata::new()
            .with_num_rows(10)
            .with_total_byte_size(512)
            .with_file_offset(Some(file_off));
        for (col_idx, &sz) in chunk_sizes.iter().enumerate() {
            let mut chunk = ColumnChunkMetadata::new()
                .with_num_values(10)
                .with_data_page_offset(data_off + (col_idx as i64) * 10)
                .with_total_compressed_size(sz)
                .with_total_uncompressed_size(sz);
            if col_idx == 0 {
                chunk.set_dictionary_page_offset(dict_off);
            }
            rg.push_column(chunk);
        }
        rgs.push(rg);
    }
    let props = FileProperties::new(2, 40, None, None, None);
    let mut base_framed = PARQUET_MAGIC.to_vec();
    encode_footer(&mut base_framed, &props, &schema, &rgs, false).unwrap();

    let assert_exact_midpoints = |footer: &ParquetFooter| {
        for (rg_idx, &mid) in expected_midpoints.iter().enumerate() {
            assert_eq!(
                footer.row_groups_in_byte_range(mid..mid + 1).unwrap(),
                vec![rg_idx]
            );
            assert!(
                !footer
                    .row_groups_in_byte_range(0..mid)
                    .unwrap()
                    .contains(&rg_idx)
            );
        }
        assert_eq!(
            footer.row_groups_in_byte_range(0..2000).unwrap(),
            vec![0, 1, 2, 3]
        );
    };

    // 1. `file_offset == Some(0)` (and any offset < 4 inside the PAR1 magic
    //    header) falls back to column 0 in both Eager and Lazy modes.
    let sub_magic_offsets = rewrite_footer_row_group_header_fields(
        &base_framed,
        &[Some(0), Some(0), Some(3), Some(0)],
        &[Some(200), Some(200), Some(400), Some(400)],
    );
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer = ParquetFooter::open(
            &sub_magic_offsets,
            FooterOptions::new().with_footer_mode(mode),
        )
        .unwrap();
        assert_eq!(footer.row_group(0).unwrap().file_offset(), Some(0));
        if mode == FooterMode::Lazy {
            assert_eq!(
                footer.row_groups_in_byte_range(0..2000).unwrap(),
                vec![0, 1, 2, 3]
            );
            assert_eq!(footer.decoded_chunk_count(), Some(4));
        }
        assert_exact_midpoints(&footer);
    }

    // Zero-column RG with `file_offset == Some(0)` cannot use the header magic
    // offset and has no column 0 to fall back to.
    let empty_schema = Arc::new(SchemaDescriptor::new(
        GroupType::builder("empty").build().unwrap(),
    ));
    let zero_off_no_cols = DecodedFooter::new(
        FileProperties::new(2, 5, None, None, None),
        empty_schema,
        Arc::from([RowGroupMetadata::new()
            .with_num_rows(5)
            .with_file_offset(Some(0))]),
    );
    let err = ParquetFooter::from_decoded(Arc::new(zero_off_no_cols), 1024)
        .row_groups_in_byte_range(0..100)
        .unwrap_err();
    assert!(
        matches!(err.kind(), ParquetErrorKind::General(_)),
        "{err:?}"
    );

    // 2. `total_compressed_size == Some(0)` on non-empty RGs with columns falls
    //    back to summing column chunks in both Eager and Lazy modes.
    let zero_comp_sizes = rewrite_footer_row_group_header_fields(
        &base_framed,
        &[Some(100), Some(400), Some(800), Some(1400)],
        &[Some(0), Some(0), Some(0), Some(0)],
    );
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer = ParquetFooter::open(
            &zero_comp_sizes,
            FooterOptions::new().with_footer_mode(mode),
        )
        .unwrap();
        assert_eq!(
            footer.row_group(0).unwrap().total_compressed_size(),
            Some(0)
        );
        if mode == FooterMode::Lazy {
            assert_eq!(
                footer.row_groups_in_byte_range(0..2000).unwrap(),
                vec![0, 1, 2, 3]
            );
            assert_eq!(footer.decoded_chunk_count(), Some(4 * 3));
        }
        // If `Some(0)` had been trusted, midpoints would be 100/400/800/1400.
        assert!(
            footer
                .row_groups_in_byte_range(100..101)
                .unwrap()
                .is_empty()
        );
        assert_exact_midpoints(&footer);
    }

    // 3. Non-monotonic / stale `RowGroup.file_offset` values (as written by
    //    older Parquet writers that emit corrupt or repeated row-group offsets)
    //    fall back to column 0 in both Eager and Lazy modes.
    let non_monotonic_offsets = rewrite_footer_row_group_header_fields(
        &base_framed,
        // RG 0 valid (100, end 300); RG 1 repeats 100 (< 300); RG 2 stale 500
        // (< RG 1 end 600); RG 3 overlaps RG 2 at 1100 (< RG 2 end 1200).
        &[Some(100), Some(100), Some(500), Some(1100)],
        &[Some(200), Some(200), Some(400), Some(400)],
    );
    for mode in [FooterMode::Eager, FooterMode::Lazy] {
        let footer = ParquetFooter::open(
            &non_monotonic_offsets,
            FooterOptions::new().with_footer_mode(mode),
        )
        .unwrap();
        if mode == FooterMode::Lazy {
            // RG 0 stays on the fast path; RGs 1..3 fall back to col 0 only.
            assert_eq!(
                footer.row_groups_in_byte_range(0..2000).unwrap(),
                vec![0, 1, 2, 3]
            );
            assert_eq!(footer.decoded_chunk_count(), Some(3));
        }
        assert_exact_midpoints(&footer);
    }

    // In Eager mode, column 0 is preferred even on RG 0 when `RowGroup.file_offset`
    // disagrees with column 0 (for example pointing at `data_page_offset` instead
    // of `dictionary_page_offset`).
    let wrong_rg0_offset = rewrite_footer_row_group_header_fields(
        &base_framed,
        &[Some(140), Some(400), Some(800), Some(1400)],
        &[Some(200), Some(200), Some(400), Some(400)],
    );
    let eager_wrong_rg0 = ParquetFooter::open(
        &wrong_rg0_offset,
        FooterOptions::new().with_footer_mode(FooterMode::Eager),
    )
    .unwrap();
    assert!(
        eager_wrong_rg0
            .row_groups_in_byte_range(240..241)
            .unwrap()
            .is_empty()
    );
    assert_exact_midpoints(&eager_wrong_rg0);

    // 4. Lazy short-circuit past `range.end`: when `total_compressed_size` is
    //    absent, out-of-range row groups with `start >= range.end` skip summing
    //    column chunks.
    let no_comp_size = rewrite_footer_row_group_header_fields(
        &base_framed,
        &[Some(100), Some(400), Some(800), Some(1400)],
        &[None, None, None, None],
    );
    // Only RG 0 (start=100) and RG 1 (start=400) start before `range.end=500`;
    // RGs 2 and 3 (starts 800, 1400) decode zero column chunks.
    let lazy_partial = ParquetFooter::open(
        &no_comp_size,
        FooterOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert_eq!(
        lazy_partial.row_groups_in_byte_range(0..500).unwrap(),
        vec![0]
    );
    assert_eq!(lazy_partial.decoded_chunk_count(), Some(2 * 3));

    // Range completely before RG 0's `file_offset` decodes zero chunks.
    let lazy_before_all = ParquetFooter::open(
        &no_comp_size,
        FooterOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert!(
        lazy_before_all
            .row_groups_in_byte_range(0..50)
            .unwrap()
            .is_empty()
    );
    assert_eq!(lazy_before_all.decoded_chunk_count(), Some(0));

    // Even when `file_offset` is also omitted, RGs 2 and 3 decode only column 0
    // to learn `start >= range.end` and skip summing columns 1..3.
    let both_omitted = rewrite_footer_row_group_header_fields(
        &base_framed,
        &[None, None, None, None],
        &[None, None, None, None],
    );
    let lazy_both_omitted = ParquetFooter::open(
        &both_omitted,
        FooterOptions::new().with_footer_mode(FooterMode::Lazy),
    )
    .unwrap();
    assert_eq!(
        lazy_both_omitted.row_groups_in_byte_range(0..500).unwrap(),
        vec![0]
    );
    assert_eq!(lazy_both_omitted.decoded_chunk_count(), Some(2 * 3 + 2));
}

#[test]
fn with_schema_hint_matches_partial_and_reordered_fields_by_name() {
    use std::sync::Arc;

    use par1_format::metadata::{DecodedFooter, FileMetadata, FileProperties, KeyValue};
    use par1_format::types::LogicalType;
    use par1_ir::schema::{IrField, IrSchema, PARQUET_FIELD_ID_META_KEY};

    use crate::file::{ParquetFile, SparsePageIndex};

    let id = PrimitiveType::builder("id", Physical::INT64)
        .with_repetition(Repetition::REQUIRED)
        .with_id(1)
        .build()
        .unwrap();
    let name = PrimitiveType::builder("name", Physical::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(LogicalType::String)
        .with_id(2)
        .build()
        .unwrap();
    let raw = PrimitiveType::builder("raw", Physical::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap();
    let tag = PrimitiveType::builder("tag", Physical::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(LogicalType::String)
        .with_id(11)
        .build()
        .unwrap();
    let note = PrimitiveType::builder("note", Physical::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(LogicalType::String)
        .build()
        .unwrap();
    let meta = GroupType::builder("meta")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(10)
        .with_fields(vec![tag.into(), note.into()])
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(
        GroupType::builder("root")
            .with_fields(vec![id.into(), name.into(), raw.into(), meta.into()])
            .build()
            .unwrap(),
    ));
    let props = FileProperties::new(
        2,
        0,
        None,
        Some(vec![
            KeyValue::new("file.origin".to_owned(), Some("parquet".to_owned())),
            KeyValue::new("shared".to_owned(), Some("from_parquet".to_owned())),
        ]),
        None,
    );
    let footer = Arc::new(DecodedFooter::new(props, schema, Arc::from([])));
    let file = ParquetFile::from_metadata(
        FileMetadata::from(Arc::clone(&footer)),
        256,
        Default::default(),
    )
    .unwrap()
    .with_page_index(Arc::new(SparsePageIndex::default()));

    // Partial, reordered, and superset hint at root and nested struct.
    let hint = IrSchema::new_with_metadata(
        vec![
            IrField::new("unknown", IrType::Int32, true),
            IrField::new(
                "meta",
                IrType::Struct(Box::new([IrField::new("tag", IrType::LargeUtf8, true)
                    .with_metadata([("tag.k".to_owned(), "v".to_owned())])])),
                true,
            )
            .with_metadata([("meta.k".to_owned(), "v".to_owned())]),
            IrField::new("name", IrType::Utf8View, true).with_metadata([
                (PARQUET_FIELD_ID_META_KEY.to_owned(), "999".to_owned()),
                ("name.k".to_owned(), "v".to_owned()),
            ]),
        ],
        [
            ("hint.only".to_owned(), "yes".to_owned()),
            ("shared".to_owned(), "from_hint".to_owned()),
        ],
    );

    let hinted = file.with_schema_hint(&hint).unwrap();
    assert!(Arc::ptr_eq(
        &hinted.footer().materialize().unwrap(),
        &footer
    ));
    assert!(Arc::ptr_eq(
        hinted.page_index().unwrap(),
        file.page_index().unwrap()
    ));

    let fields = hinted.schema().fields();
    assert_eq!(fields.len(), 4);
    assert_eq!(fields[0].field_id(), Some(1));
    assert_eq!(fields[0].data_type(), &IrType::Int64);
    assert_eq!(fields[1].field_id(), Some(2));
    assert_eq!(fields[1].data_type(), &IrType::Utf8View);
    assert_eq!(
        fields[1].metadata().get("name.k").map(String::as_str),
        Some("v")
    );
    assert_eq!(fields[2].data_type(), &IrType::Binary);
    assert_eq!(fields[3].field_id(), Some(10));
    assert_eq!(
        fields[3].metadata().get("meta.k").map(String::as_str),
        Some("v")
    );
    let IrType::Struct(meta_children) = fields[3].data_type() else {
        panic!("expected struct");
    };
    assert_eq!(meta_children[0].field_id(), Some(11));
    assert_eq!(meta_children[0].data_type(), &IrType::LargeUtf8);
    assert_eq!(
        meta_children[0].metadata().get("tag.k").map(String::as_str),
        Some("v")
    );
    assert_eq!(meta_children[1].data_type(), &IrType::Utf8);

    let sm = hinted.schema().metadata();
    assert_eq!(sm.get("file.origin").map(String::as_str), Some("parquet"));
    assert_eq!(sm.get("shared").map(String::as_str), Some("from_parquet"));
    assert_eq!(sm.get("hint.only").map(String::as_str), Some("yes"));
}

#[test]
fn with_layered_hints_overlays_explicit_by_name_over_exact_embedded() {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use par1_format::metadata::{DecodedFooter, FileMetadata, FileProperties, KeyValue};
    use par1_format::types::LogicalType;
    use par1_ir::schema::PARQUET_FIELD_ID_META_KEY;
    use par1_ir::schema::read::{HintField, HintSchema, HintType};

    use crate::file::ParquetFile;
    use crate::settings::SchemaOptions;

    let id = PrimitiveType::builder("id", Physical::INT64)
        .with_repetition(Repetition::REQUIRED)
        .with_id(1)
        .build()
        .unwrap();
    let name = PrimitiveType::builder("name", Physical::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(LogicalType::String)
        .with_id(2)
        .build()
        .unwrap();
    let raw = PrimitiveType::builder("raw", Physical::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .build()
        .unwrap();
    let note = PrimitiveType::builder("note", Physical::BYTE_ARRAY)
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(LogicalType::String)
        .build()
        .unwrap();
    let schema = Arc::new(SchemaDescriptor::new(
        GroupType::builder("root")
            .with_fields(vec![id.into(), name.into(), raw.into(), note.into()])
            .build()
            .unwrap(),
    ));
    let props = FileProperties::new(
        2,
        0,
        None,
        Some(vec![
            KeyValue::new("pq.k".to_owned(), Some("pq".to_owned())),
            KeyValue::new("shared".to_owned(), Some("pq".to_owned())),
        ]),
        None,
    );
    let footer = Arc::new(DecodedFooter::new(props, schema, Arc::from([])));
    let file = ParquetFile::from_metadata(
        FileMetadata::from(footer),
        256,
        SchemaOptions::new().with_binary_as_string(true),
    )
    .unwrap();

    let hf = |name: &str, data_type: HintType, entries: &[(&str, &str)]| HintField {
        name: name.to_owned(),
        data_type,
        dict_is_ordered: None,
        metadata: entries
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
    };

    let embedded = HintSchema {
        fields: vec![
            hf("id", HintType::Ir(IrType::Int64), &[("id.emb", "1")]),
            hf(
                "name",
                HintType::Ir(IrType::LargeUtf8),
                &[("emb", "1"), ("k", "emb")],
            ),
            hf(
                "raw",
                HintType::Ir(IrType::LargeBinary),
                &[("raw.emb", "1")],
            ),
            hf(
                "note",
                HintType::Ir(IrType::LargeUtf8),
                &[("note.emb", "1")],
            ),
        ],
        metadata: BTreeMap::from([
            ("emb.schema".to_owned(), "1".to_owned()),
            ("hint.shared".to_owned(), "emb".to_owned()),
            ("shared".to_owned(), "emb".to_owned()),
        ]),
    };

    let explicit = HintSchema {
        fields: vec![
            hf("note", HintType::Unsupported, &[("leak", "bad")]),
            hf(
                "name",
                HintType::Ir(IrType::Utf8View),
                &[
                    (PARQUET_FIELD_ID_META_KEY, "999"),
                    ("exp", "2"),
                    ("k", "exp"),
                ],
            ),
        ],
        metadata: BTreeMap::from([
            ("exp.schema".to_owned(), "2".to_owned()),
            ("hint.shared".to_owned(), "exp".to_owned()),
            ("shared".to_owned(), "exp".to_owned()),
        ]),
    };

    let layered = file
        .with_layered_hints(Some(&embedded), Some(&explicit))
        .unwrap();
    let fields = layered.schema().fields();
    // `id`: embedded metadata underneath Thrift id.
    assert_eq!(fields[0].field_id(), Some(1));
    assert_eq!(
        fields[0].metadata().get("id.emb").map(String::as_str),
        Some("1")
    );
    // `name`: explicit `Utf8View` + layered metadata underneath Thrift id 2.
    assert_eq!(fields[1].field_id(), Some(2));
    assert_eq!(fields[1].data_type(), &IrType::Utf8View);
    assert_eq!(
        fields[1].metadata().get("emb").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        fields[1].metadata().get("exp").map(String::as_str),
        Some("2")
    );
    assert_eq!(
        fields[1].metadata().get("k").map(String::as_str),
        Some("exp")
    );
    // `raw`: embedded `LargeBinary` converted by `SchemaOptions::binary_as_string`.
    assert_eq!(fields[2].data_type(), &IrType::LargeUtf8);
    assert_eq!(
        fields[2].metadata().get("raw.emb").map(String::as_str),
        Some("1")
    );
    // `note`: unsupported explicit hint ignored -> falls back to embedded without leakage.
    assert_eq!(fields[3].data_type(), &IrType::LargeUtf8);
    assert_eq!(
        fields[3].metadata().get("note.emb").map(String::as_str),
        Some("1")
    );
    assert!(!fields[3].metadata().contains_key("leak"));

    let sm = layered.schema().metadata();
    assert_eq!(sm.get("pq.k").map(String::as_str), Some("pq"));
    assert_eq!(sm.get("shared").map(String::as_str), Some("pq"));
    assert_eq!(sm.get("hint.shared").map(String::as_str), Some("exp"));
    assert_eq!(sm.get("emb.schema").map(String::as_str), Some("1"));
    assert_eq!(sm.get("exp.schema").map(String::as_str), Some("2"));

    // A partial embedded hint does not match (exact matching), while explicit still matches by name.
    let partial_embedded = HintSchema {
        fields: vec![hf(
            "note",
            HintType::Ir(IrType::LargeUtf8),
            &[("note.emb", "ignored")],
        )],
        metadata: BTreeMap::new(),
    };
    let partial_layered = file
        .with_layered_hints(Some(&partial_embedded), Some(&explicit))
        .unwrap();
    let p_fields = partial_layered.schema().fields();
    assert_eq!(p_fields[1].data_type(), &IrType::Utf8View);
    assert_eq!(p_fields[3].data_type(), &IrType::Utf8);
    assert!(p_fields[3].metadata().is_empty());
}

#[test]
fn footer_column_resolves_steps_selector_and_rejects_invalid_steps() {
    use std::sync::Arc;

    use par1_format::errors::ParquetErrorKind;
    use par1_format::metadata::{
        ColumnChunkMetadata, DecodedFooter, FileMetadata, FileProperties, PageIndexSet,
        RowGroupMetadata,
    };
    use par1_format::schema::{GroupType, PrimitiveType, SchemaDescriptor};
    use par1_format::types::{PhysicalType, Repetition};
    use par1_ir::pred::ColumnStep;

    use crate::{ColumnSelector, ParquetFile, SchemaOptions};

    let leaf_a = PrimitiveType::builder("b", PhysicalType::INT32)
        .with_repetition(Repetition::REQUIRED)
        .with_id(1)
        .build()
        .unwrap();
    let g1 = GroupType::builder("old_meta")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(10)
        .with_fields(vec![leaf_a.into()])
        .build()
        .unwrap();
    let leaf_b = PrimitiveType::builder("b", PhysicalType::INT64)
        .with_repetition(Repetition::REQUIRED)
        .with_id(1)
        .build()
        .unwrap();
    let g2 = GroupType::builder("new_meta")
        .with_repetition(Repetition::OPTIONAL)
        .with_id(20)
        .with_fields(vec![leaf_b.into()])
        .build()
        .unwrap();
    let root = GroupType::builder("root")
        .with_fields(vec![g1.into(), g2.into()])
        .build()
        .unwrap();
    let schema = SchemaDescriptor::new(root);
    let mut c0 = ColumnChunkMetadata::default();
    c0.set_data_page_offset(100);
    let mut c1 = ColumnChunkMetadata::default();
    c1.set_data_page_offset(200);
    let rg = RowGroupMetadata::from_columns([c0, c1]).with_num_rows(4);
    let meta = FileMetadata::new(
        Arc::new(DecodedFooter::new(
            FileProperties::new(2, 4, None, None, None),
            Arc::new(schema),
            vec![rg].into(),
        )),
        PageIndexSet::default(),
    );
    let file = ParquetFile::from_metadata(meta, 4096, SchemaOptions::default()).unwrap();
    let footer = file.footer();

    let col0 = footer
        .column(ColumnSelector::steps([
            ColumnStep::field_id("renamed", 10),
            ColumnStep::name("b"),
        ]))
        .unwrap();
    assert_eq!(col0.leaf_index(), 0);
    let col1 = footer
        .column(ColumnSelector::steps([
            ColumnStep::name("new_meta"),
            ColumnStep::field_id("b", 1),
        ]))
        .unwrap();
    assert_eq!(col1.leaf_index(), 1);
    assert_eq!(
        footer
            .row_group(0)
            .unwrap()
            .column(ColumnSelector::steps([
                ColumnStep::field_id("x", 20),
                ColumnStep::field_id("y", 1),
            ]))
            .unwrap()
            .data_page_offset(),
        200
    );

    for bad in [
        ColumnSelector::Steps(Vec::new()),
        ColumnSelector::steps([ColumnStep::field_id("grp", 10)]),
        ColumnSelector::steps([ColumnStep::field_id("missing", 99), ColumnStep::name("b")]),
    ] {
        let err = footer.column(bad).unwrap_err();
        assert!(matches!(err.kind(), ParquetErrorKind::InvalidInput(_)));
    }
}
