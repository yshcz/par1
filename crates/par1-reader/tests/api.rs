//! The public API as a caller sees it: the usage example of the crate's
//! documentation, and the shapes of the filter and evaluator types.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{Array, BooleanArray, RecordBatch};
use arrow_schema::DataType;
use bytes::Bytes;
use par1_reader::*;

/// Every column of every row.
fn read_all(path: &Path) -> Result<usize> {
    let mut rows = 0;
    for batch in ParquetReader::open(std::fs::File::open(path)?)? {
        let batch: RecordBatch = batch?;
        rows += batch.num_rows();
    }
    Ok(rows)
}

/// Two columns, from row 1 on, at most 1000 rows.
fn read_some(path: &Path) -> Result<usize> {
    let file = std::fs::File::open(path)?;
    let meta = ReaderMetadata::open(&file, OpenConfig::default())?; // reads the footer; cacheable
    let reader = FileDecoderBuilder::new(meta)
        .with_projection(Projection::names(["id", "name"]))
        .with_offset(1)
        .with_limit(1000)
        .build_reader(file)?;
    let mut rows = 0;
    for batch in reader {
        rows += batch?.num_rows();
    }
    Ok(rows)
}

/// The rows with `id > 100`: filters are not built yet.
fn read_filtered(path: &Path) -> Result<usize> {
    let file = std::fs::File::open(path)?;
    let meta = ReaderMetadata::open(&file, OpenConfig::default())?;
    let reader = FileDecoderBuilder::new(meta)
        .with_filter(Filter::Column {
            target: ColumnTarget::Name("id".into()),
            predicate: ColumnPredicate::Range {
                lower: Some((ScalarValue::Int64(100), false)),
                upper: None,
            },
            null_allowed: false,
        })
        .build_reader(file)?;
    Ok(reader.count())
}

fn temp_file(data: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("par1-reader-api-{}", std::process::id()));
    std::fs::File::create(&path)
        .unwrap()
        .write_all(data)
        .unwrap();
    path
}

/// A file of an `id` and a `name` column, written by arrow-rs.
fn small_file() -> Vec<u8> {
    let batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(arrow_array::Int64Array::from(vec![1, 200])) as arrow_array::ArrayRef,
        ),
        (
            "name",
            Arc::new(arrow_array::StringArray::from(vec!["a", "b"])) as arrow_array::ArrayRef,
        ),
    ])
    .unwrap();
    let mut out = Vec::new();
    let mut writer = parquet::arrow::ArrowWriter::try_new(&mut out, batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    out
}

#[test]
fn the_usage_example_runs() {
    let path = temp_file(&small_file());
    let all = read_all(&path);
    let some = read_some(&path);
    let filtered = read_filtered(&path);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(all.unwrap(), 2);
    assert_eq!(some.unwrap(), 1);
    assert!(
        matches!(&filtered, Err(ParquetError::NYI(m)) if m.contains("with_filter")),
        "{filtered:?}"
    );

    let missing = read_all(Path::new("/nonexistent/par1-reader"));
    assert!(
        matches!(&missing, Err(ParquetError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound),
        "{missing:?}"
    );
}

#[test]
fn metadata_opens_through_any_source() {
    let bytes = Bytes::from(small_file());
    let shared: Arc<dyn ReadAt> = Arc::new(bytes.clone());
    for source in [&bytes as &dyn ReadAt, &shared] {
        let meta = ReaderMetadata::open(source, OpenConfig::default()).unwrap();
        assert_eq!(meta.arrow_schema().fields().len(), 2);
    }
    let e = MetadataDecoder::from_suffix(3, bytes.slice(..4), OpenConfig::default()).unwrap_err();
    assert!(matches!(e, ParquetError::InvalidInput(_)), "{e}");
}

struct Lowercase;

impl ArrayEvaluator for Lowercase {
    fn evaluate(&self, values: &dyn Array) -> Result<BooleanArray> {
        Ok(BooleanArray::from(vec![true; values.len()]))
    }
}

struct Bound(u64);

impl DynamicColumnFilter for Bound {
    fn generation(&self) -> u64 {
        self.0
    }

    fn current(&self) -> Option<ColumnPredicate> {
        Some(ColumnPredicate::Eq(ScalarValue::Bytes(Bytes::from_static(
            b"x",
        ))))
    }
}

#[test]
fn filters_take_evaluators_and_closures() {
    let filters = vec![
        Filter::ColumnEval {
            target: ColumnTarget::Path(vec!["a".into(), "b.c".into()]),
            evaluator: Arc::new(Lowercase),
        },
        Filter::DynamicColumn {
            target: ColumnTarget::FieldId(3),
            source: Arc::new(Bound(7)),
        },
        Filter::Batch {
            projection: Projection::leaves([0, 2]),
            evaluator: Arc::new(|batch: &RecordBatch| {
                Ok(BooleanArray::from(vec![false; batch.num_rows()]))
            }),
        },
        Filter::Column {
            target: ColumnTarget::Leaf(1),
            predicate: ColumnPredicate::In(Arc::from([
                ScalarValue::Int32(1),
                ScalarValue::Int32(2),
            ])),
            null_allowed: true,
        },
    ];
    // Shared with another thread.
    let moved = filters.clone();
    std::thread::spawn(move || drop(moved)).join().unwrap();
    let text = format!("{filters:?}");
    assert!(
        text.contains("generation: 7") && text.contains("Leaf(1)"),
        "{text}"
    );
    assert!(!Lowercase.null_matches());
}

#[test]
fn settings_values() {
    assert_eq!(
        Projection::paths([["a", "b"]]),
        Projection::Paths(vec![vec!["a".to_string(), "b".to_string()]])
    );
    assert_eq!(Projection::all(), Projection::All);
    assert_eq!(Projection::none(), Projection::None);
    assert_eq!(Projection::field_ids([4]), Projection::FieldIds(vec![4]));
    assert_eq!(Projection::roots([1]), Projection::Roots(vec![1]));
    let VirtualColumn::RowNumber(field) = VirtualColumn::row_number("rn") else {
        panic!()
    };
    assert_eq!(
        (field.name().as_str(), field.data_type()),
        ("rn", &DataType::Int64)
    );
    let VirtualColumn::RowGroupIndex(field) = VirtualColumn::row_group_index("rg") else {
        panic!()
    };
    assert_eq!(field.data_type(), &DataType::Int32);
    let spec = RowGroupSpec::all(3);
    assert!(spec.apply_filters && spec.selection.is_none());
    assert_eq!(PruningOptions::default(), PruningOptions::ALL);
    const {
        assert!(
            PruningOptions::DECODE_ONLY.dictionary_pages && !PruningOptions::DECODE_ONLY.page_index
        )
    };
    assert_eq!(FetchPolicy::default(), FetchPolicy::Adaptive);
    assert_eq!(FilterOrder::default(), FilterOrder::Adaptive);
    let options = SchemaOptions::default();
    assert!(options.use_embedded_arrow_schema && options.utf8_mode == Utf8Mode::Strict);
    assert_eq!(OpenConfig::default().page_index, PageIndexPolicy::Skip);
    assert_eq!(FieldMatching::default(), FieldMatching::Name);
    assert_eq!(
        StatisticsTrustPolicy::default(),
        StatisticsTrustPolicy::SpecCompliant
    );
    let page_index = ParquetPageIndex::default();
    assert!(!page_index.has_column_indexes() && page_index.offset_index(0, 0).is_none());
}
