use std::sync::Arc;

use crate::writer::ParquetWriter;
use arrow_array::types::Int8Type;
use arrow_array::{Array, DictionaryArray, Int8Array, RecordBatch, StringArray};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, Field, Schema, UnionFields, UnionMode};
use bytes::Bytes;

use super::*;

#[test]
fn adapters_retain_dictionary_hints_and_sliced_selections() {
    let values = Arc::new(StringArray::from(vec!["one", "two"]));
    let array =
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![0, 1, 0, 1]), values).unwrap();
    let schema = Arc::new(Schema::new(vec![Field::new(
        "word",
        array.data_type().clone(),
        false,
    )]));
    let input = RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(array)]).unwrap();
    let mut file = Vec::new();
    let mut writer = ParquetWriter::try_new(&mut file, schema).unwrap();
    writer.write(&input).unwrap();
    writer.finish().unwrap();
    let file = Bytes::from(file);

    let via_open = ParquetFile::open(&file, OpenOptions::default()).unwrap();
    let mut loader =
        MetadataLoader::from_suffix(file.len() as u64, file.clone(), OpenOptions::default())
            .unwrap();
    let metadata = loader.poll_metadata().unwrap().unwrap();
    assert_eq!(via_open.arrow_schema(), metadata.arrow_schema());
    assert_eq!(
        metadata.arrow_schema().field(0).data_type(),
        input.column(0).data_type()
    );

    let fields = UnionFields::try_new([0], [Field::new("value", DataType::Utf8, false)]).unwrap();
    let requested = Arc::new(Schema::new(vec![Field::new(
        "word",
        DataType::Union(fields, UnionMode::Dense),
        false,
    )]));
    let error = metadata.with_requested_schema(requested).unwrap_err();
    assert!(
        matches!(error.kind(), par1_format::errors::ParquetErrorKind::InvalidInput(message) if message.contains("cannot be read from Parquet"))
    );

    let stats = StatisticsConverter::for_name(&metadata, "word").unwrap();
    assert_eq!(
        stats.row_group_mins(&[0]).unwrap().data_type(),
        &DataType::Utf8
    );
    let mut empty_bloom = metadata.bloom_filter_loader(&[]).unwrap();
    assert!(empty_bloom.poll_filters().unwrap().unwrap().is_empty());
    assert!(empty_bloom.poll_filters().is_err());

    let mut empty_indexes = metadata
        .page_index_loader(&[], IndexErrorPolicy::Fail)
        .unwrap();
    let idx = empty_indexes.poll_indexes().unwrap().unwrap();
    assert!(!idx.has_column_indexes() && !idx.has_offset_indexes());
    assert!(empty_indexes.poll_indexes().is_err());

    let selected = BooleanBuffer::from(vec![false, false, true, false, true]).slice(1, 4);
    let mut reader = metadata
        .scan(ScanOptions::new().with_row_group_specs(vec![
            RowGroupSpec::all(0).with_selection(RowSelection::from_mask(selected.clone())),
        ]))
        .unwrap()
        .into_reader(file.clone());
    let output = reader.next().unwrap().unwrap();
    assert!(Arc::ptr_eq(output.schema_ref(), reader.schema()));
    let dictionary = output
        .column(0)
        .as_any()
        .downcast_ref::<DictionaryArray<Int8Type>>()
        .unwrap();
    assert_eq!(dictionary.keys().len(), 2);
    let values = dictionary
        .values()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    for key in dictionary.keys().values() {
        assert_eq!(values.value(usize::try_from(*key).unwrap()), "two");
    }
    assert!(reader.next().is_none());

    // Async mirror preserves embedded Arrow dictionary schema hints and yields
    // identical batches.
    #[derive(Clone)]
    struct ReadyAsync(Bytes);
    impl AsyncReadAt for ReadyAsync {
        fn size(&self) -> IoFuture<u64> {
            Box::pin(std::future::ready(ReadAt::size(&self.0)))
        }
        fn read_at(&self, range: std::ops::Range<u64>) -> IoFuture<Bytes> {
            Box::pin(std::future::ready(ReadAt::read_at(&self.0, range)))
        }
        fn read_suffix(&self, len: u64) -> Option<IoFuture<(u64, Bytes)>> {
            let size = self.0.len() as u64;
            let tail = ReadAt::read_at(&self.0, size.saturating_sub(len)..size);
            Some(Box::pin(std::future::ready(tail.map(|t| (size, t)))))
        }
    }
    fn block_ready<F: std::future::Future>(fut: F) -> F::Output {
        let mut fut = std::pin::pin!(fut);
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        match fut.as_mut().poll(&mut cx) {
            std::task::Poll::Ready(out) => out,
            std::task::Poll::Pending => panic!("unexpected Pending"),
        }
    }
    let async_src = ReadyAsync(file);
    let async_dyn: &dyn AsyncReadAt = &async_src;
    let async_meta =
        block_ready(ParquetFile::open_async(async_dyn, OpenOptions::default())).unwrap();
    assert_eq!(async_meta.arrow_schema(), metadata.arrow_schema());
    let mut async_reader = block_ready(AsyncParquetReader::open_with(
        async_src,
        ScanOptions::new().with_row_group_specs(vec![
            RowGroupSpec::all(0).with_selection(RowSelection::from_mask(selected)),
        ]),
    ))
    .unwrap();
    let async_output = block_ready(async_reader.next_batch()).unwrap().unwrap();
    assert_eq!(async_output, output);
    assert!(block_ready(async_reader.next_batch()).unwrap().is_none());
}
