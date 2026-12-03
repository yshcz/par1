use std::sync::Arc;

use arrow_array::types::Int8Type;
use arrow_array::{Array, DictionaryArray, Int8Array, RecordBatch, StringArray};
use arrow_buffer::BooleanBuffer;
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use par1_arrow::writer::ParquetWriter;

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
    let mut writer = ParquetWriter::try_new(&mut file, schema, None).unwrap();
    writer.write(&input).unwrap();
    writer.close().unwrap();
    let file = Bytes::from(file);

    let via_open = ReaderMetadata::open(&file, OpenConfig::default()).unwrap();
    let mut decoder =
        MetadataDecoder::from_suffix(file.len() as u64, file.clone(), OpenConfig::default())
            .unwrap();
    let metadata = decoder.poll_metadata().unwrap().unwrap();
    assert_eq!(via_open.arrow_schema(), metadata.arrow_schema());
    assert_eq!(
        metadata.arrow_schema().field(0).data_type(),
        input.column(0).data_type()
    );

    let stats = StatisticsConverter::for_name(&metadata, "word").unwrap();
    assert_eq!(
        stats.row_group_mins(&[0]).unwrap().data_type(),
        &DataType::Utf8
    );
    assert!(
        BloomFilterLoader::new(&metadata, &[])
            .unwrap()
            .poll_filters()
            .unwrap()
            .unwrap()
            .is_empty()
    );

    let selected = BooleanBuffer::from(vec![false, false, true, false, true]).slice(1, 4);
    let mut reader = FileDecoderBuilder::new(metadata)
        .with_row_group_specs(vec![
            RowGroupSpec::all(0).with_selection(RowSelection::from_mask(selected)),
        ])
        .build_reader(file)
        .unwrap();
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
}
