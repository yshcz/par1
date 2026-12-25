#[cfg(feature = "writer")]
mod integration {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use bytes::Bytes;
    use par1_ir::buffer::{IrBuf, RawBuf};
    use par1_ir::offset::Offsets;
    use par1_ir::schema::{IrField, IrSchema, IrType, PARQUET_FIELD_ID_META_KEY};
    use par1_ir::values::Utf8Values;
    use par1_ir::{BitBuilder, IrBatch, IrColumn};
    use par1_reader::{
        ColumnSelector, FieldMatching, OpenOptions, ParquetFile, Predicate, SchemaOptions,
        VirtualColumn,
    };
    use par1_writer::ParquetWriter;

    use super::super::{ColumnUse, FilterSchema};

    fn with_id(field: IrField, id: i32) -> IrField {
        let mut meta = BTreeMap::new();
        meta.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), id.to_string());
        field.with_metadata(meta)
    }

    fn make_utf8(items: &[Option<&str>]) -> IrColumn {
        let mut offsets = vec![0i32];
        let mut bytes = Vec::new();
        let mut valid = BitBuilder::new(items.len());
        for item in items {
            valid.append(item.is_some());
            bytes.extend_from_slice(item.unwrap_or_default().as_bytes());
            offsets.push(bytes.len() as i32);
        }
        let offsets = Offsets::try_new(IrBuf::from_vec(offsets), 0, items.len()).unwrap();
        let vals = Utf8Values::try_new(offsets, RawBuf::from_vec(bytes)).unwrap();
        IrColumn::from_utf8(vals, valid.finish_validity()).unwrap()
    }

    fn make_sample_file() -> (Bytes, ParquetFile) {
        let req_ty = IrType::Struct(Box::new([with_id(
            IrField::new("city", IrType::Utf8, true),
            101,
        )]));
        let schema = Arc::new(IrSchema::new(vec![
            with_id(IrField::new("id", IrType::Int64, false), 1),
            with_id(IrField::new("score", IrType::Int32, true), 2),
            with_id(IrField::new("request", req_ty, true), 100),
        ]));

        let ids = IrColumn::from_typed(
            &IrType::Int64,
            IrBuf::from_vec(vec![1i64, 2, 3, 4, 5]),
            0,
            5,
            None,
        )
        .unwrap();
        let mut score_v = BitBuilder::new(5);
        for v in [true, false, true, true, false] {
            score_v.append(v);
        }
        let scores = IrColumn::from_typed(
            &IrType::Int32,
            IrBuf::from_vec(vec![95i32, 0, 50, 80, 0]),
            0,
            5,
            score_v.finish_validity(),
        )
        .unwrap();
        let city = make_utf8(&[
            Some("Seoul"),
            Some("Busan"),
            Some("Seoul"),
            Some("Tokyo"),
            None,
        ]);
        let mut req_v = BitBuilder::new(5);
        for v in [true, true, false, true, true] {
            req_v.append(v);
        }
        let request = IrColumn::from_struct(vec![city], 0, 5, req_v.finish_validity()).unwrap();

        let batch = IrBatch::try_new(Arc::clone(&schema), vec![ids, scores, request], 5).unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
        writer.write(&batch).unwrap();
        let (_meta, bytes) = writer.finish_into_inner().unwrap();
        let bytes = Bytes::from(bytes);
        let file = ParquetFile::open(&bytes, OpenOptions::default()).unwrap();
        (bytes, file)
    }

    #[test]
    fn binds_primitive_group_and_virtual_columns_with_usage_checks() {
        let (_bytes, file) = make_sample_file();
        let line_vc = VirtualColumn::row_number_with_offset("line", 10);
        let schema = FilterSchema::new(&file, std::slice::from_ref(&line_vc));

        let score = schema
            .bind(&ColumnSelector::name("score"), ColumnUse::Value)
            .unwrap();
        assert_eq!(score.data_type(), &IrType::Int32);
        assert_eq!(score.value_type(), &IrType::Int32);
        assert!(!score.is_group());
        assert!(!score.is_virtual());
        let dbg = format!("{score:?}");
        assert!(dbg.contains("BoundColumn"));
        assert!(!dbg.contains("FieldPath"));
        assert_eq!(
            ColumnUse::for_predicate(&Predicate::IsNull),
            ColumnUse::NullCheck
        );
        assert_eq!(
            ColumnUse::for_predicate(&Predicate::Eq(par1_reader::ScalarValue::Int64(1))),
            ColumnUse::Value
        );

        let city = schema
            .bind(&ColumnSelector::FieldId(101), ColumnUse::Value)
            .unwrap();
        assert_eq!(city.data_type(), &IrType::Utf8);

        for sel in [
            ColumnSelector::name("request"),
            ColumnSelector::path(["request"]),
            ColumnSelector::FieldId(100),
        ] {
            assert!(schema.bind(&sel, ColumnUse::Value).is_err());
            let group = schema.bind(&sel, ColumnUse::NullCheck).unwrap();
            assert!(group.is_group());
            assert!(!group.is_virtual());
        }

        for sel in [
            ColumnSelector::RowNumber,
            ColumnSelector::RowGroupIndex,
            ColumnSelector::name("line"),
        ] {
            let virt = schema.bind(&sel, ColumnUse::Value).unwrap();
            assert_eq!(virt.data_type(), &IrType::Int64);
            assert!(virt.is_virtual());
            assert!(!virt.is_group());
        }
    }

    #[test]
    fn binds_selected_column_when_unselected_physical_column_shares_field_id() {
        for dt_first in [false, true] {
            let dt_field = with_id(IrField::new("dt", IrType::Float64, false), 7);
            let unselected_field = with_id(IrField::new("unselected", IrType::Int64, false), 7);
            let fields = if dt_first {
                vec![dt_field.clone(), unselected_field]
            } else {
                vec![unselected_field, dt_field.clone()]
            };
            let full_schema = Arc::new(IrSchema::new(fields));
            let dt_col = IrColumn::from_typed(
                &IrType::Float64,
                IrBuf::from_vec(vec![1.0f64, 1.5]),
                0,
                2,
                None,
            )
            .unwrap();
            let unsel_col =
                IrColumn::from_typed(&IrType::Int64, IrBuf::from_vec(vec![2i64, 3]), 0, 2, None)
                    .unwrap();
            let cols = if dt_first {
                vec![dt_col, unsel_col]
            } else {
                vec![unsel_col, dt_col]
            };
            let batch = IrBatch::try_new(Arc::clone(&full_schema), cols, 2).unwrap();
            let mut writer = ParquetWriter::try_new(Vec::new(), full_schema).unwrap();
            writer.write(&batch).unwrap();
            let (_meta, raw) = writer.finish_into_inner().unwrap();
            let bytes = Bytes::from(raw);

            let requested = IrSchema::new(vec![dt_field]);
            let file = ParquetFile::open(
                &bytes,
                OpenOptions::default()
                    .with_schema(SchemaOptions::new().with_field_matching(FieldMatching::Name)),
            )
            .unwrap()
            .with_requested_schema(&requested)
            .unwrap();

            let filter_schema = FilterSchema::new(&file, &[]);
            let bound = filter_schema
                .bind(&ColumnSelector::FieldId(7), ColumnUse::Value)
                .unwrap();
            assert_eq!(bound.data_type(), &IrType::Float64);

            let bound_null = filter_schema
                .bind(&ColumnSelector::FieldId(7), ColumnUse::NullCheck)
                .unwrap();
            assert_eq!(bound_null.data_type(), &IrType::Float64);
        }
    }

    #[test]
    fn distinguishes_value_vs_null_check_when_group_and_child_share_field_id() {
        let req_ty = IrType::Struct(Box::new([with_id(
            IrField::new("city", IrType::Utf8, true),
            42,
        )]));
        let schema = Arc::new(IrSchema::new(vec![with_id(
            IrField::new("request", req_ty, true),
            42,
        )]));
        let city = make_utf8(&[Some("Seoul"), None]);
        let request = IrColumn::from_struct(vec![city], 0, 2, None).unwrap();
        let batch = IrBatch::try_new(Arc::clone(&schema), vec![request], 2).unwrap();
        let mut writer = ParquetWriter::try_new(Vec::new(), schema).unwrap();
        writer.write(&batch).unwrap();
        let (_meta, bytes) = writer.finish_into_inner().unwrap();
        let file = ParquetFile::open(&Bytes::from(bytes), OpenOptions::default()).unwrap();

        let filter_schema = FilterSchema::new(&file, &[]);
        let bound_val = filter_schema
            .bind(&ColumnSelector::FieldId(42), ColumnUse::Value)
            .unwrap();
        assert_eq!(bound_val.data_type(), &IrType::Utf8);

        assert!(
            filter_schema
                .bind(&ColumnSelector::FieldId(42), ColumnUse::NullCheck)
                .is_err()
        );
    }
}
