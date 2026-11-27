//! Column chunks written by `parquet`'s column writer, through the native
//! `ColumnCloseResult` and back.

use std::sync::Arc;

use par1_compat::*;
use parquet::column::writer::{ColumnCloseResult, get_column_writer, get_typed_column_writer};
use parquet::data_type::{
    BoolType, ByteArray, ByteArrayType, DataType, DoubleType, FixedLenByteArray,
    FixedLenByteArrayType, FloatType, Int32Type, Int64Type, Int96, Int96Type,
};
use parquet::file::properties::{EnabledStatistics, WriterProperties, WriterVersion};
use parquet::file::writer::{SerializedPageWriter, TrackedWrite};
use parquet::schema::parser::parse_message_type;
use parquet::schema::types::{ColumnDescPtr, SchemaDescriptor};

use crate::generate::Rng;

const SCHEMA: &str = "
message m {
  optional boolean b;
  required int32 i;
  optional int64 l;
  optional int96 t;
  optional float f;
  repeated double d;
  optional binary s (STRING);
  optional fixed_len_byte_array(4) x;
  optional fixed_len_byte_array(2) h (FLOAT16);
}";

/// Levels of `rows` rows of `descr`: definition and repetition levels and
/// the number of values (non-null leaves).
fn levels(rng: &mut Rng, descr: &ColumnDescPtr, rows: usize) -> (Vec<i16>, Vec<i16>, usize) {
    let (mut def, mut rep) = (Vec::new(), Vec::new());
    for _ in 0..rows {
        let repeats = if descr.max_rep_level() > 0 {
            rng.below(4)
        } else {
            1
        };
        if repeats == 0 {
            def.push(0);
            rep.push(0);
        }
        for r in 0..repeats {
            let null = descr.max_def_level() > 0 && rng.chance(20);
            def.push(if null {
                descr.max_def_level() - 1
            } else {
                descr.max_def_level()
            });
            rep.push(i16::from(r > 0));
        }
    }
    let values = def.iter().filter(|&&d| d == descr.max_def_level()).count();
    (def, rep, values)
}

fn write<T: DataType>(
    descr: &ColumnDescPtr,
    props: &Arc<WriterProperties>,
    values: &[T::T],
    def: &[i16],
    rep: &[i16],
) -> ColumnCloseResult {
    let mut sink = TrackedWrite::new(Vec::new());
    let writer = get_column_writer(
        Arc::clone(descr),
        Arc::clone(props),
        Box::new(SerializedPageWriter::new(&mut sink)),
    );
    let mut typed = get_typed_column_writer::<T>(writer);
    let def = (descr.max_def_level() > 0).then_some(def);
    let rep = (descr.max_rep_level() > 0).then_some(rep);
    typed.write_batch(values, def, rep).unwrap();
    typed.close().unwrap()
}

fn bitset(filter: &parquet::bloom_filter::Sbbf) -> Vec<u8> {
    let mut out = Vec::new();
    filter.write_bitset(&mut out).unwrap();
    out
}

#[test]
fn parquet_column_writer_results_round_trip() {
    let schema = Arc::new(SchemaDescriptor::new(Arc::new(
        parse_message_type(SCHEMA).unwrap(),
    )));
    let native_schema = schema_descriptor_from_parquet(&schema).unwrap();
    let mut rng = Rng(0xc0ffee);
    let (mut indexes, mut filters) = (0, 0);
    for round in 0..24 {
        let props = Arc::new(
            WriterProperties::builder()
                .set_dictionary_enabled(round % 2 == 0)
                .set_statistics_enabled(match round % 3 {
                    0 => EnabledStatistics::Page,
                    1 => EnabledStatistics::Chunk,
                    _ => EnabledStatistics::None,
                })
                .set_bloom_filter_enabled(round % 4 < 2)
                .set_writer_version(if round % 5 < 3 {
                    WriterVersion::PARQUET_1_0
                } else {
                    WriterVersion::PARQUET_2_0
                })
                .set_data_page_row_count_limit(1 + rng.below(50))
                .set_write_batch_size(1 + rng.below(30))
                .set_offset_index_disabled(round % 7 == 6)
                .build(),
        );
        for (col, descr) in schema.columns().iter().enumerate() {
            let rows = 1 + rng.below(300);
            let (def, rep, n) = levels(&mut rng, descr, rows);
            // Few distinct values, so that dictionaries stay small.
            let small = |rng: &mut Rng| rng.below(40);
            let result = match col {
                0 => {
                    let v: Vec<bool> = (0..n).map(|_| rng.chance(50)).collect();
                    write::<BoolType>(descr, &props, &v, &def, &rep)
                }
                1 => {
                    let v: Vec<i32> = (0..n).map(|_| small(&mut rng) as i32 - 20).collect();
                    write::<Int32Type>(descr, &props, &v, &def, &rep)
                }
                2 => {
                    let v: Vec<i64> = (0..n).map(|_| rng.i64()).collect();
                    write::<Int64Type>(descr, &props, &v, &def, &rep)
                }
                3 => {
                    let v: Vec<Int96> = (0..n)
                        .map(|_| {
                            let mut x = Int96::new();
                            x.set_data(small(&mut rng) as u32, 0, 2_440_588);
                            x
                        })
                        .collect();
                    write::<Int96Type>(descr, &props, &v, &def, &rep)
                }
                4 => {
                    let v: Vec<f32> = (0..n)
                        .map(|_| {
                            if rng.chance(10) {
                                f32::NAN
                            } else {
                                small(&mut rng) as f32 / 4.0
                            }
                        })
                        .collect();
                    write::<FloatType>(descr, &props, &v, &def, &rep)
                }
                5 => {
                    let v: Vec<f64> = (0..n).map(|_| small(&mut rng) as f64 - 0.5).collect();
                    write::<DoubleType>(descr, &props, &v, &def, &rep)
                }
                6 => {
                    let v: Vec<ByteArray> = (0..n)
                        .map(|_| ByteArray::from(format!("value {}", small(&mut rng)).as_str()))
                        .collect();
                    write::<ByteArrayType>(descr, &props, &v, &def, &rep)
                }
                7 => {
                    let v: Vec<FixedLenByteArray> = (0..n)
                        .map(|_| FixedLenByteArray::from(vec![small(&mut rng) as u8, 1, 2, 3]))
                        .collect();
                    write::<FixedLenByteArrayType>(descr, &props, &v, &def, &rep)
                }
                _ => {
                    let v: Vec<FixedLenByteArray> = (0..n)
                        .map(|_| FixedLenByteArray::from(vec![small(&mut rng) as u8, 0x3c]))
                        .collect();
                    write::<FixedLenByteArrayType>(descr, &props, &v, &def, &rep)
                }
            };

            let native = column_close_result_from_parquet(&result).unwrap();
            assert_eq!(&native.column_descr, native_schema.column(col));
            assert_eq!(
                native.metadata,
                column_chunk_from_parquet(&result.metadata).unwrap()
            );
            let back = column_close_result_to_parquet(&native, descr).unwrap();
            let what = format!("round {round}, column {col}");
            assert_eq!(back.bytes_written, result.bytes_written, "{what}");
            assert_eq!(back.rows_written, result.rows_written, "{what}");
            assert_eq!(back.metadata, result.metadata, "{what}");
            assert_eq!(back.column_index, result.column_index, "{what}");
            assert_eq!(back.offset_index, result.offset_index, "{what}");
            assert_eq!(
                back.bloom_filter.as_ref().map(bitset),
                result.bloom_filter.as_ref().map(bitset),
                "{what}"
            );
            indexes += usize::from(result.column_index.is_some());
            filters += usize::from(result.bloom_filter.is_some());

            // The descriptor of another column does not fit.
            let other = schema.column((col + 1) % schema.num_columns());
            assert!(column_close_result_to_parquet(&native, &other).is_err());
        }
    }
    assert!(indexes > 40, "{indexes} column indexes");
    assert!(filters > 40, "{filters} bloom filters");
}
