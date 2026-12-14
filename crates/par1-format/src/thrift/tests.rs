use super::*;

use std::sync::Arc;

use arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Builder, ListBuilder, RecordBatch,
    StringArray, TimestampNanosecondArray,
};
use bytes::Bytes;
use parquet::arrow::ArrowWriter;
use parquet::basic::Encoding;
use parquet::column::page::Page;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::file::statistics::Statistics;

use crate::test_util::reference_header;

/// A decoded Thrift value, to compare and re-encode whole structs.
#[derive(Debug, Clone, PartialEq)]
enum Value<'a> {
    Bool(bool),
    Byte(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    /// The bits, so that NaN compares equal.
    Double(u64),
    Binary(&'a [u8]),
    List(ElementType, Vec<Value<'a>>),
    Struct(Vec<(i16, Value<'a>)>),
    /// A set, map or uuid, which the writer has no methods for.
    Skipped,
}

use Value::*;

/// Decodes a struct with the typed readers, tracking field ids.
fn read_struct<'a>(r: &mut Decoder<'a>, depth: u8) -> ThriftResult<Vec<(i16, Value<'a>)>> {
    let depth = depth.checked_sub(1).ok_or(ThriftError::DepthLimit)?;
    let mut last = 0;
    let mut fields = Vec::new();
    while let Some(f) = r.next_field(&mut last)? {
        let value = match f.ty {
            FieldType::BooleanTrue | FieldType::BooleanFalse => Bool(f.bool()?),
            FieldType::Byte => Byte(r.i8()?),
            FieldType::I16 => I16(r.i16()?),
            FieldType::I32 => I32(r.i32()?),
            FieldType::I64 => I64(r.i64()?),
            FieldType::Double => Double(r.double()?.to_bits()),
            FieldType::Binary => Binary(r.binary()?),
            FieldType::List => read_list(r, depth)?,
            FieldType::Struct => Struct(read_struct(r, depth)?),
            FieldType::Set | FieldType::Map | FieldType::Uuid => {
                r.skip(f.ty)?;
                Skipped
            }
            FieldType::Stop => unreachable!("next_field returns None at the stop"),
        };
        fields.push((f.id, value));
    }
    Ok(fields)
}

fn read_list<'a>(r: &mut Decoder<'a>, depth: u8) -> ThriftResult<Value<'a>> {
    let depth = depth.checked_sub(1).ok_or(ThriftError::DepthLimit)?;
    let header = r.list_header()?;
    let mut items = Vec::new();
    for _ in 0..header.len {
        items.push(match header.elem {
            ElementType::Bool => Bool(r.bool()?),
            ElementType::Byte => Byte(r.i8()?),
            ElementType::I16 => I16(r.i16()?),
            ElementType::I32 => I32(r.i32()?),
            ElementType::I64 => I64(r.i64()?),
            ElementType::Double => Double(r.double()?.to_bits()),
            ElementType::Binary => Binary(r.binary()?),
            ElementType::List => read_list(r, depth)?,
            ElementType::Struct => Struct(read_struct(r, depth)?),
            ElementType::Set => {
                r.skip(FieldType::Set)?;
                Skipped
            }
            ElementType::Map => {
                r.skip(FieldType::Map)?;
                Skipped
            }
            ElementType::Uuid => {
                r.skip(FieldType::Uuid)?;
                Skipped
            }
        });
    }
    Ok(List(header.elem, items))
}

fn decode(bytes: &[u8]) -> ThriftResult<Vec<(i16, Value<'_>)>> {
    let mut r = Decoder::new(bytes);
    let fields = read_struct(&mut r, MAX_SKIP_DEPTH)?;
    assert_eq!(r.remaining(), 0, "trailing bytes");
    Ok(fields)
}

fn write_struct(w: &mut StructEncoder<'_>, fields: &[(i16, Value<'_>)]) {
    for (id, value) in fields {
        let id = *id;
        match value {
            Bool(v) => w.bool(id, *v),
            Byte(v) => w.i8(id, *v),
            I16(v) => w.i16(id, *v),
            I32(v) => w.i32(id, *v),
            I64(v) => w.i64(id, *v),
            Double(v) => w.double(id, f64::from_bits(*v)),
            Binary(v) => w.binary(id, v),
            List(elem, items) => write_items(&mut w.begin_list(id, *elem, items.len()), items),
            Struct(fields) => write_struct(&mut w.begin_struct(id), fields),
            Skipped => panic!("cannot re-encode a skipped value"),
        }
    }
    w.end();
}

fn write_items(l: &mut ListEncoder<'_>, items: &[Value<'_>]) {
    for item in items {
        match item {
            Bool(v) => l.bool(*v),
            Byte(v) => l.i8(*v),
            I16(v) => l.i16(*v),
            I32(v) => l.i32(*v),
            I64(v) => l.i64(*v),
            Double(v) => l.double(f64::from_bits(*v)),
            Binary(v) => l.binary(v),
            List(elem, items) => write_items(&mut l.begin_list(*elem, items.len()), items),
            Struct(fields) => write_struct(&mut l.begin_struct(), fields),
            Skipped => panic!("cannot re-encode a skipped value"),
        }
    }
}

fn encode(fields: &[(i16, Value<'_>)]) -> Vec<u8> {
    let mut out = Vec::new();
    write_struct(&mut StructEncoder::new(&mut out), fields);
    out
}

/// Writes one struct with `f`, then the stop byte.
fn written(f: impl FnOnce(&mut StructEncoder<'_>)) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = StructEncoder::new(&mut out);
    f(&mut w);
    w.end();
    out
}

/// Skips one struct and returns the bytes left.
fn skip_struct(bytes: &[u8]) -> ThriftResult<usize> {
    let mut r = Decoder::new(bytes);
    r.skip(FieldType::Struct)?;
    Ok(r.remaining())
}

/// Decodes, skips and re-encodes `bytes`, which hold exactly one struct.
fn check_struct(bytes: &[u8]) -> Vec<(i16, Value<'_>)> {
    assert_eq!(skip_struct(bytes), Ok(0));
    let fields = decode(bytes).unwrap();
    assert_eq!(encode(&fields), bytes);
    fields
}

fn field<'v, 'a>(fields: &'v [(i16, Value<'a>)], id: i16) -> &'v Value<'a> {
    &fields.iter().find(|(i, _)| *i == id).unwrap().1
}

#[test]
fn varint_boundaries() {
    let mut values = vec![0, u64::MAX];
    for bits in 1..64 {
        let p = 1u64 << bits;
        values.extend([p - 1, p, p + 1]);
    }

    for v in values {
        let mut out = Vec::new();
        encode_varint(&mut out, v);
        let groups = (64 - v.leading_zeros() as usize).max(1).div_ceil(7);
        assert_eq!(out.len(), groups, "{v}");
        assert_eq!(varint_len(v), groups, "{v}");
        for pad in [0usize, 1, 4, 8, 10] {
            for fill in [0x00u8, 0x5a, 0xff] {
                let mut buf = out.clone();
                buf.resize(out.len() + pad, fill);
                let mut r = Decoder::new(&buf);
                assert_eq!(r.varint(), Ok(v), "varint v={v} pad={pad} fill={fill:#x}");
                assert_eq!(r.remaining(), pad);

                let mut r = Decoder::new(&buf);
                assert_eq!(
                    r.varint_inline(),
                    Ok(v),
                    "varint_inline v={v} pad={pad} fill={fill:#x}"
                );
                assert_eq!(r.remaining(), pad);

                let mut r = Decoder::new(&buf);
                assert_eq!(
                    r.skip_varint(),
                    Ok(()),
                    "skip_varint v={v} pad={pad} fill={fill:#x}"
                );
                assert_eq!(r.remaining(), pad);
            }
        }

        for n in 0..out.len() {
            assert_eq!(Decoder::new(&out[..n]).varint(), Err(ThriftError::Eof));
            assert_eq!(
                Decoder::new(&out[..n]).varint_inline(),
                Err(ThriftError::Eof)
            );
            assert_eq!(Decoder::new(&out[..n]).skip_varint(), Err(ThriftError::Eof));
        }
    }

    assert_eq!(varint_len(127), 1);
    assert_eq!(varint_len(128), 2);
    assert_eq!(varint_len(u64::MAX), MAX_VARINT_LEN);
}

#[test]
fn varint_is_capped_at_ten_bytes() {
    let mut max = vec![0xff; 9];
    max.push(0x01);
    assert_eq!(Decoder::new(&max).varint(), Ok(u64::MAX));
    assert_eq!(Decoder::new(&max).varint_inline(), Ok(u64::MAX));
    assert_eq!(Decoder::new(&max).skip_varint(), Ok(()));

    // A tenth byte with more than the 64th bit, or an eleventh byte.
    let mut over = vec![0xff; 9];
    over.push(0x02);
    assert_eq!(
        Decoder::new(&over).varint(),
        Err(ThriftError::VarintOverflow)
    );
    assert_eq!(
        Decoder::new(&over).varint_inline(),
        Err(ThriftError::VarintOverflow)
    );
    assert_eq!(
        Decoder::new(&over).skip_varint(),
        Err(ThriftError::VarintOverflow)
    );
    let mut long = vec![0x80; 10];
    long.push(0x00);
    assert_eq!(
        Decoder::new(&long).varint(),
        Err(ThriftError::VarintOverflow)
    );
    assert_eq!(
        Decoder::new(&long).varint_inline(),
        Err(ThriftError::VarintOverflow)
    );
    assert_eq!(
        Decoder::new(&long).skip_varint(),
        Err(ThriftError::VarintOverflow)
    );
    assert_eq!(
        Decoder::new(&[0x80; 64]).varint(),
        Err(ThriftError::VarintOverflow)
    );
    assert_eq!(
        Decoder::new(&[0x80; 64]).varint_inline(),
        Err(ThriftError::VarintOverflow)
    );
    assert_eq!(
        Decoder::new(&[0x80; 64]).skip_varint(),
        Err(ThriftError::VarintOverflow)
    );

    // Padded encodings of small values are accepted.
    let mut padded = vec![0x80; 9];
    padded.push(0x00);
    assert_eq!(Decoder::new(&padded).varint(), Ok(0));
    assert_eq!(Decoder::new(&padded).varint_inline(), Ok(0));
    assert_eq!(Decoder::new(&padded).skip_varint(), Ok(()));
    assert_eq!(Decoder::new(&[0x81, 0x00]).varint(), Ok(1));
    assert_eq!(Decoder::new(&[0x81, 0x00]).varint_inline(), Ok(1));
    assert_eq!(Decoder::new(&[0x81, 0x00]).skip_varint(), Ok(()));
}

#[test]
fn zigzag_boundaries() {
    for (v, bytes) in [
        (0i64, &[0x00][..]),
        (-1, &[0x01]),
        (1, &[0x02]),
        (-64, &[0x7f]),
        (63, &[0x7e]),
        (64, &[0x80, 0x01]),
        (-65, &[0x81, 0x01]),
        (
            i64::MAX,
            &[0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01],
        ),
        (
            i64::MIN,
            &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01],
        ),
    ] {
        let mut out = Vec::new();
        encode_zigzag(&mut out, v);
        assert_eq!(out, bytes, "{v}");
        assert_eq!(Decoder::new(bytes).i64(), Ok(v));
    }

    let zigzag = |v: i64| {
        let mut out = Vec::new();
        encode_zigzag(&mut out, v);
        out
    };

    for v in [i16::MIN, i16::MIN + 1, -1, 0, 1, i16::MAX - 1, i16::MAX] {
        let bytes = zigzag(v.into());
        assert!(bytes.len() <= 3);
        assert_eq!(Decoder::new(&bytes).i16(), Ok(v));
        assert_eq!(Decoder::new(&bytes).i32(), Ok(v.into()));
    }

    for v in [i32::MIN, i32::MIN + 1, -1, 0, 1, i32::MAX - 1, i32::MAX] {
        let bytes = zigzag(v.into());
        assert!(bytes.len() <= MAX_I32_LEN);
        assert_eq!(Decoder::new(&bytes).i32(), Ok(v));
    }

    for v in [i64::from(i16::MAX) + 1, i64::from(i16::MIN) - 1, i64::MAX] {
        assert_eq!(
            Decoder::new(&zigzag(v)).i16(),
            Err(ThriftError::IntOverflow),
            "{v}"
        );
    }

    for v in [i64::from(i32::MAX) + 1, i64::from(i32::MIN) - 1, i64::MIN] {
        assert_eq!(
            Decoder::new(&zigzag(v)).i32(),
            Err(ThriftError::IntOverflow),
            "{v}"
        );
    }
}

#[test]
fn field_ids_short_long_and_negative_deltas() {
    // Deltas 1 and 15 (short), 16, -1 and 0 (long), and ids at the edges.
    let ids = [1, 16, 32, 31, 31, i16::MAX, i16::MIN, -1, 0, 15, 30, 300];
    let out = written(|w| {
        for (i, &id) in ids.iter().enumerate() {
            w.i32(id, i as i32);
        }
    });

    assert_eq!(out[..2], [0x15, 0x00]);
    assert_eq!(out[2..4], [0xf5, 0x02]);
    // Long form: type, then the zigzag id (32 -> 64), then the value.
    assert_eq!(out[4..7], [0x05, 0x40, 0x04]);
    assert_eq!(out[7..10], [0x05, 0x3e, 0x06]);

    let expected: Vec<_> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, I32(i as i32)))
        .collect();
    assert_eq!(check_struct(&out), expected);

    // `i16::MAX` then `i16::MIN` must not wrap into a short delta of 1.
    let out = written(|w| {
        w.bool(i16::MAX, true);
        w.bool(i16::MIN, false);
    });
    assert_eq!(out, [0x01, 0xfe, 0xff, 0x03, 0x02, 0xff, 0xff, 0x03, 0x00]);
    assert_eq!(
        check_struct(&out),
        [(i16::MAX, Bool(true)), (i16::MIN, Bool(false))]
    );
}

#[test]
fn field_header_errors() {
    let mut r = Decoder::new(&[0x15, 0x00]);
    assert_eq!(r.field_header(i16::MAX), Err(ThriftError::FieldIdOverflow));
    assert_eq!(
        Decoder::new(&[0xf5]).field_header(i16::MAX - 14),
        Err(ThriftError::FieldIdOverflow)
    );
    assert_eq!(
        Decoder::new(&[0xf5])
            .field_header(i16::MAX - 15)
            .unwrap()
            .id,
        i16::MAX
    );

    // A long-form id past `i16::MAX`.
    assert_eq!(
        Decoder::new(&[0x05, 0x80, 0x80, 0x04]).field_header(0),
        Err(ThriftError::IntOverflow)
    );
    assert_eq!(Decoder::new(&[0x05]).field_header(0), Err(ThriftError::Eof));
    assert_eq!(Decoder::new(&[]).field_header(0), Err(ThriftError::Eof));

    for t in [14, 15] {
        assert_eq!(
            Decoder::new(&[0x10 | t]).field_header(0),
            Err(ThriftError::InvalidFieldType(t))
        );
    }

    // Any byte with type nibble 0 is a stop, as in Java.
    for b in [0x00, 0x10, 0xf0] {
        assert!(Decoder::new(&[b]).field_header(5).unwrap().is_stop());
        let mut last = 5;
        assert_eq!(Decoder::new(&[b]).next_field(&mut last), Ok(None));
        assert_eq!(last, 5);
    }

    let f = Decoder::new(&[0x15]).field_header(0).unwrap();
    assert_eq!(
        f.bool(),
        Err(ThriftError::UnexpectedFieldType {
            id: 1,
            found: FieldType::I32
        })
    );
}

#[test]
fn primitives_round_trip() {
    let long = vec![7u8; 300];
    let out = written(|w| {
        w.bool(1, true);
        w.bool(2, false);
        w.i8(3, i8::MIN);
        w.i8(4, i8::MAX);
        w.i16(5, i16::MIN);
        w.i32(6, i32::MIN);
        w.i64(7, i64::MAX);
        w.double(8, -0.5);
        w.double(9, f64::NAN);
        w.binary(10, b"");
        w.binary(11, &long);
        w.string(12, "h\u{e9}llo");
        w.opt_bool(13, None);
        w.opt_i16(14, None);
        w.opt_i32(15, None);
        w.opt_i64(16, None);
        w.opt_binary(18, None);
        w.opt_string(19, None);
        w.opt_bool(40, Some(false));
        w.opt_i16(41, Some(-2));
        w.opt_i32(42, Some(3));
        w.opt_i64(43, Some(-4));
        w.double(44, f64::INFINITY);
        w.opt_binary(45, Some(b"\x00\xff"));
        w.opt_string(46, Some(""));
        w.empty_struct(47);
    });

    let expected = vec![
        (1, Bool(true)),
        (2, Bool(false)),
        (3, Byte(i8::MIN)),
        (4, Byte(i8::MAX)),
        (5, I16(i16::MIN)),
        (6, I32(i32::MIN)),
        (7, I64(i64::MAX)),
        (8, Double((-0.5f64).to_bits())),
        (9, Double(f64::NAN.to_bits())),
        (10, Binary(b"")),
        (11, Binary(&long)),
        (12, Binary("h\u{e9}llo".as_bytes())),
        (40, Bool(false)),
        (41, I16(-2)),
        (42, I32(3)),
        (43, I64(-4)),
        (44, Double(f64::INFINITY.to_bits())),
        (45, Binary(b"\x00\xff")),
        (46, Binary(b"")),
        (47, Struct(vec![])),
    ];
    assert_eq!(check_struct(&out), expected);

    // Skipped optional fields leave no trace: field 40 follows the string
    // of field 12 in the long form, since the delta is 28, then field 41.
    assert!(out.windows(5).any(|w| w == [b'l', b'o', 0x02, 0x50, 0x14]));

    let mut r = Decoder::new(&out);
    let mut last = 0;
    let mut strings = Vec::new();
    while let Some(f) = r.next_field(&mut last).unwrap() {
        if f.ty == FieldType::Binary && (f.id == 12 || f.id == 46) {
            strings.push(r.string().unwrap());
        } else {
            r.skip(f.ty).unwrap();
        }
    }
    assert_eq!(strings, ["h\u{e9}llo", ""]);
    assert_eq!(r.remaining(), 0);
}

#[test]
fn binary_string_and_double_errors() {
    assert_eq!(
        Decoder::new(&[0x03, b'a', b'b']).binary(),
        Err(ThriftError::Eof)
    );
    let mut huge = vec![0xff; 9];
    huge.push(0x01);
    assert_eq!(Decoder::new(&huge).binary(), Err(ThriftError::Eof));
    assert_eq!(
        Decoder::new(&[0x02, 0xc3, 0x28]).string(),
        Err(ThriftError::InvalidUtf8)
    );
    assert_eq!(Decoder::new(&[0; 7]).double(), Err(ThriftError::Eof));

    let mut r = Decoder::new(&[0x02, b'a', b'b', 0x09]);
    let s = r.binary().unwrap();
    assert_eq!(s, b"ab");
    assert_eq!(r.as_slice(), [0x09]);

    for (b, v) in [(0, Ok(false)), (1, Ok(true)), (2, Ok(false))] {
        assert_eq!(Decoder::new(&[b]).bool(), v);
    }
    for b in [3, 0x80, 0xff] {
        assert_eq!(Decoder::new(&[b]).bool(), Err(ThriftError::InvalidBool(b)));
    }
}

#[test]
fn lists_round_trip() {
    for len in [0usize, 1, 14, 15, 16, 127, 128, 1000] {
        let out = written(|w| {
            let mut l = w.begin_list(1, ElementType::Bool, len);
            for i in 0..len {
                l.bool(i % 3 == 0);
            }
            let mut l = w.begin_list(2, ElementType::Byte, len);
            for i in 0..len {
                l.i8(i as i8);
            }
            let mut l = w.begin_list(3, ElementType::I16, len);
            for i in 0..len {
                l.i16((i as i16).wrapping_mul(997));
            }
            let mut l = w.begin_list(4, ElementType::I32, len);
            for i in 0..len {
                l.i32((i as i32).wrapping_mul(-1_000_003));
            }
            let mut l = w.begin_list(5, ElementType::I64, len);
            for i in 0..len {
                l.i64((i as i64) << 40);
            }
            let mut l = w.begin_list(6, ElementType::Double, len);
            for i in 0..len {
                l.double(i as f64 / 3.0);
            }
            let mut l = w.begin_list(7, ElementType::Binary, len);
            for i in 0..len {
                l.binary(&vec![b'x'; i % 200]);
            }
            let mut l = w.begin_list(8, ElementType::Binary, len);
            for _ in 0..len {
                l.string("s");
            }
            let mut l = w.begin_list(20, ElementType::Struct, len);
            for i in 0..len {
                let mut s = l.begin_struct();
                s.i32(1, i as i32);
                let mut inner = s.begin_list(2, ElementType::I64, i % 3);
                for j in 0..i % 3 {
                    inner.i64(j as i64);
                }
                s.end();
            }
            let mut l = w.begin_list(21, ElementType::List, len);
            for i in 0..len {
                let mut inner = l.begin_list(ElementType::I32, i % 17);
                for j in 0..i % 17 {
                    inner.i32(-(j as i32));
                }
            }
        });

        // Field 1 is a list of bools; its header is short below 15.
        assert_eq!(out[0], 0x19);
        if len < 15 {
            assert_eq!(out[1], ((len as u8) << 4) | 2);
        } else {
            assert_eq!(out[1], 0xf2);
            let mut r = Decoder::new(&out[2..]);
            assert_eq!(r.varint(), Ok(len as u64));
        }

        let list =
            |elem, f: &dyn Fn(usize) -> Value<'static>| List(elem, (0..len).map(f).collect());
        let binaries: Vec<Vec<u8>> = (0..len).map(|i| vec![b'x'; i % 200]).collect();
        let expected = vec![
            (1, list(ElementType::Bool, &|i| Bool(i % 3 == 0))),
            (2, list(ElementType::Byte, &|i| Byte(i as i8))),
            (
                3,
                list(ElementType::I16, &|i| I16((i as i16).wrapping_mul(997))),
            ),
            (
                4,
                list(ElementType::I32, &|i| {
                    I32((i as i32).wrapping_mul(-1_000_003))
                }),
            ),
            (5, list(ElementType::I64, &|i| I64((i as i64) << 40))),
            (
                6,
                list(ElementType::Double, &|i| Double((i as f64 / 3.0).to_bits())),
            ),
            (
                7,
                List(
                    ElementType::Binary,
                    binaries.iter().map(|b| Binary(b)).collect(),
                ),
            ),
            (8, list(ElementType::Binary, &|_| Binary(b"s"))),
            (
                20,
                list(ElementType::Struct, &|i| {
                    Struct(vec![
                        (1, I32(i as i32)),
                        (
                            2,
                            List(
                                ElementType::I64,
                                (0..i % 3).map(|j| I64(j as i64)).collect(),
                            ),
                        ),
                    ])
                }),
            ),
            (
                21,
                list(ElementType::List, &|i| {
                    List(
                        ElementType::I32,
                        (0..i % 17).map(|j| I32(-(j as i32))).collect(),
                    )
                }),
            ),
        ];
        assert_eq!(check_struct(&out), expected, "{len}");
    }
}

#[test]
fn empty_list_as_single_zero_byte() {
    // fastparquet writes an empty list as 0x00; field 2 (i32 1) follows.
    let data = [0x19, 0x00, 0x15, 0x02, 0x00];
    let mut r = Decoder::new(&data);
    let mut last = 0;
    let f = r.next_field(&mut last).unwrap().unwrap();
    assert_eq!((f.id, f.ty), (1, FieldType::List));
    let header = r.list_header().unwrap();
    assert_eq!(header.len, 0);
    assert_eq!(header.expect(ElementType::Struct), Ok(0));
    let f = r.next_field(&mut last).unwrap().unwrap();
    assert_eq!((f.id, f.ty, r.i32()), (2, FieldType::I32, Ok(1)));
    assert_eq!(r.next_field(&mut last), Ok(None));
    assert_eq!(skip_struct(&data), Ok(0));

    // A typed empty list, as `parquet` writes it, keeps its type.
    let header = Decoder::new(&[0x0c]).list_header().unwrap();
    assert_eq!((header.elem, header.len), (ElementType::Struct, 0));

    assert_eq!(
        Decoder::new(&[0x15, 0x00])
            .list_header()
            .unwrap()
            .expect(ElementType::Struct),
        Err(ThriftError::UnexpectedElementType(ElementType::I32))
    );
    for (bytes, t) in [
        (&[0x10][..], 0),
        (&[0x30], 0),
        (&[0xf0, 0x00], 0),
        (&[0x1e], 14),
        (&[0x0f], 15),
    ] {
        assert_eq!(
            Decoder::new(bytes).list_header(),
            Err(ThriftError::InvalidElementType(t)),
            "{bytes:?}"
        );
    }
}

#[test]
fn list_lengths_bounded_by_input() {
    let too_many = Err(ThriftError::TooManyElements);
    assert_eq!(Decoder::new(&[0xe5]).list_header(), too_many);
    let mut exact = vec![0xe5];
    exact.extend([0; 14]);
    assert_eq!(Decoder::new(&exact).list_header().unwrap().len, 14);
    assert_eq!(
        Decoder::new(&[0xf5, 0xfc, 0xfc, 0xfc, 0x33, 0x00, 0x00]).list_header(),
        too_many
    );
    let mut huge = vec![0xf8];
    encode_varint(&mut huge, u64::MAX);
    assert_eq!(Decoder::new(&huge).list_header(), too_many);

    // Doubles take 8 bytes and uuids 16 each.
    let mut doubles = vec![0x27];
    doubles.extend([0; 15]);
    assert_eq!(Decoder::new(&doubles).list_header(), too_many);
    doubles.push(0);
    assert_eq!(Decoder::new(&doubles).list_header().unwrap().len, 2);
    let mut uuids = vec![0x1d];
    uuids.extend([0; 15]);
    assert_eq!(Decoder::new(&uuids).list_header(), too_many);

    // The long form for a short list is accepted.
    let header = Decoder::new(&[0xf5, 0x02, 0x00, 0x00])
        .list_header()
        .unwrap();
    assert_eq!((header.elem, header.len), (ElementType::I32, 2));

    // Bool lists with the element type 1 that Java writes.
    let data = [0x19, 0x31, 1, 2, 0, 0x00];
    assert_eq!(
        decode(&data).unwrap(),
        [(
            1,
            List(
                ElementType::Bool,
                vec![Bool(true), Bool(false), Bool(false)]
            )
        )]
    );
    assert_eq!(skip_struct(&data), Ok(0));
}

#[test]
fn nested_structs_and_unions_have_their_own_ids() {
    // LogicalType { 8: TIMESTAMP { 1: isAdjustedToUTC, 2: unit TimeUnit { 3: NANOS {} } } }
    let out = written(|lt| {
        let mut ts = lt.begin_struct(8);
        ts.bool(1, true);
        let mut unit = ts.begin_struct(2);
        unit.empty_struct(3);
        unit.end();
        ts.end();
    });
    assert_eq!(out, [0x8c, 0x11, 0x1c, 0x3c, 0x00, 0x00, 0x00, 0x00]);
    assert_eq!(
        check_struct(&out),
        [(
            8,
            Struct(vec![
                (1, Bool(true)),
                (2, Struct(vec![(3, Struct(vec![]))])),
            ])
        )]
    );

    // The parent continues from its own last id after a nested struct.
    let out = written(|w| {
        let mut s = w.begin_struct(20);
        s.i32(100, 1);
        s.i32(101, 2);
        s.end();
        w.i32(21, 3);
    });
    assert_eq!(out[..1], [0x0c]);
    assert_eq!(out[out.len() - 3..], [0x15, 0x06, 0x00]);
    assert_eq!(
        check_struct(&out),
        [
            (20, Struct(vec![(100, I32(1)), (101, I32(2))])),
            (21, I32(3)),
        ]
    );
}

#[test]
fn list_of_100k_structs() {
    const N: usize = 100_000;
    let mut out = Vec::new();
    let mut w = StructEncoder::new(&mut out);
    w.i32(1, 2);
    let mut chunks = w.begin_list(4, ElementType::Struct, N);
    for i in 0..N {
        let mut c = chunks.begin_struct();
        c.opt_string(1, (i % 1000 == 0).then_some("path"));
        c.i64(2, i as i64 * 4096);
        let mut meta = c.begin_struct(3);
        meta.i32(1, 1);
        let mut encodings = meta.begin_list(2, ElementType::I32, 2);
        encodings.i32(0);
        encodings.i32(8);
        meta.end();
        c.end();
    }
    w.end();

    let mut r = Decoder::new(&out);
    let mut last = 0;
    let (mut sum, mut paths, mut count) = (0i64, 0, 0);
    while let Some(f) = r.next_field(&mut last).unwrap() {
        if (f.id, f.ty) != (4, FieldType::List) {
            r.skip(f.ty).unwrap();
            continue;
        }
        let len = r
            .list_header()
            .unwrap()
            .expect(ElementType::Struct)
            .unwrap();
        for _ in 0..len {
            count += 1;
            let mut last = 0;
            while let Some(f) = r.next_field(&mut last).unwrap() {
                match (f.id, f.ty) {
                    (1, FieldType::Binary) => paths += usize::from(r.string().unwrap() == "path"),
                    (2, FieldType::I64) => sum += r.i64().unwrap(),
                    _ => r.skip(f.ty).unwrap(),
                }
            }
        }
    }
    assert_eq!((count, paths), (N, N / 1000));
    assert_eq!(sum, (0..N as i64).sum::<i64>() * 4096);
    assert_eq!(skip_struct(&out), Ok(0));
}

#[test]
fn writer_appends_without_reallocating() {
    let mut out = Vec::with_capacity(256);
    out.push(0xab);
    let ptr = out.as_ptr();
    let mut w = StructEncoder::new(&mut out);
    w.i64(1, i64::MIN);
    w.i32(300, -1);
    w.binary(301, &[1; 40]);
    let mut l = w.begin_list(302, ElementType::Struct, 20);
    for i in 0..20 {
        let mut s = l.begin_struct();
        s.i16(1, i);
        s.end();
    }
    w.end();
    assert_eq!(out.as_ptr(), ptr);
    assert_eq!(out[0], 0xab);
    assert_eq!(skip_struct(&out[1..]), Ok(0));
}

#[test]
fn skip_handles_every_type() {
    let mut data = vec![
        // 1: map<i32, binary> {1: "a", 2: "bc"}
        0x1b, 0x02, 0x58, 0x02, 0x01, b'a', 0x04, 0x02, b'b', b'c',
        // 2: set<i64> {1, -2}
        0x1a, 0x26, 0x02, 0x03, // 3: uuid
        0x1d,
    ];
    data.extend(1..=16);
    data.extend([
        // 4: list<bool> with element type 1
        0x19, 0x31, 1, 2, 0, // 5: map<bool, list<i32>> {true: [1]}
        0x1b, 0x01, 0x29, 0x01, 0x15, 0x02, // 6: empty map
        0x1b, 0x00, // 7: i32 42
        0x15, 84, // 8: map<double, struct> {0.0: {}}
        0x1b, 0x01, 0x7c,
    ]);
    data.extend([0; 8]);
    data.extend([
        0x00, // the struct value's stop
        // 9: list<set<byte>> [[7]]
        0x19, 0x1a, 0x13, 0x07, // 300 (long form): double 1.5
        0x07, 0xd8, 0x04,
    ]);
    data.extend(1.5f64.to_le_bytes());
    data.push(0x00);

    assert_eq!(skip_struct(&data), Ok(0));
    let mut r = Decoder::new(&data);
    let mut last = 0;
    let mut known = Vec::new();
    while let Some(f) = r.next_field(&mut last).unwrap() {
        match (f.id, f.ty) {
            (7, FieldType::I32) => known.push(r.i32().unwrap() as f64),
            (300, FieldType::Double) => known.push(r.double().unwrap()),
            _ => r.skip(f.ty).unwrap(),
        }
    }
    assert_eq!(known, [42.0, 1.5]);
    assert_eq!(r.remaining(), 0);

    assert_eq!(
        Decoder::new(&[0x01, 0xe5]).skip(FieldType::Map),
        Err(ThriftError::InvalidElementType(14))
    );
    let mut map = vec![100, 0x55];
    map.extend([0; 10]);
    assert_eq!(
        Decoder::new(&map).skip(FieldType::Map),
        Err(ThriftError::TooManyElements)
    );
    assert_eq!(
        Decoder::new(&[0]).skip(FieldType::Stop),
        Err(ThriftError::InvalidFieldType(0))
    );
    assert_eq!(
        Decoder::new(&[0; 15]).skip(FieldType::Uuid),
        Err(ThriftError::Eof)
    );
    assert_eq!(Decoder::new(&[]).skip(FieldType::BooleanTrue), Ok(()));
}

#[test]
fn skip_depth_limit() {
    let nested_structs = |n: usize| {
        let mut v = vec![0x1c; n - 1];
        v.extend(vec![0x00; n]);
        v
    };
    assert_eq!(skip_struct(&nested_structs(64)), Ok(0));
    assert_eq!(
        skip_struct(&nested_structs(65)),
        Err(ThriftError::DepthLimit)
    );

    let nested_lists = |n: usize| {
        let mut v = vec![0x19; n - 1];
        v.push(0x00);
        v
    };
    let skip_list = |bytes: &[u8]| Decoder::new(bytes).skip(FieldType::List);
    assert_eq!(skip_list(&nested_lists(64)), Ok(()));
    assert_eq!(skip_list(&nested_lists(65)), Err(ThriftError::DepthLimit));

    // Far too deep for the stack, were the depth not limited.
    assert_eq!(
        skip_struct(&nested_structs(1_000_000)),
        Err(ThriftError::DepthLimit)
    );
    assert_eq!(
        skip_list(&nested_lists(1_000_000)),
        Err(ThriftError::DepthLimit)
    );
}

#[test]
fn error_is_small_copy_and_converts() {
    assert!(std::mem::size_of::<ThriftError>() <= 24);
    let e = ThriftError::Eof;
    let (a, b) = (e, e);
    assert!(matches!(
        ParquetError::from(a).kind(),
        crate::errors::ParquetErrorKind::EOF(_)
    ));
    assert!(matches!(
        ParquetError::from(b).kind(),
        crate::errors::ParquetErrorKind::EOF(_)
    ));
    for e in [
        ThriftError::VarintOverflow,
        ThriftError::IntOverflow,
        ThriftError::FieldIdOverflow,
        ThriftError::InvalidFieldType(14),
        ThriftError::InvalidElementType(0),
        ThriftError::InvalidBool(3),
        ThriftError::InvalidUtf8,
        ThriftError::TooManyElements,
        ThriftError::DepthLimit,
        ThriftError::UnexpectedFieldType {
            id: 3,
            found: FieldType::Binary,
        },
        ThriftError::UnexpectedElementType(ElementType::I32),
        ThriftError::MissingField("num_rows"),
        ThriftError::Invalid("negative length"),
    ] {
        let message = e.to_string();
        match ParquetError::from(e).kind() {
            crate::errors::ParquetErrorKind::General(m) => assert_eq!(m.as_ref(), message),
            other => panic!("{other:?}"),
        }
    }
}

/// The page header `SerializedPageWriter` writes for `page`, whose body
/// is half its uncompressed size.
fn parquet_page_header(page: Page) -> Vec<u8> {
    let uncompressed = page.buffer().len() * 2;
    reference_header(page, uncompressed).unwrap()
}

fn parquet_page_headers() -> Vec<Vec<u8>> {
    let stats = Statistics::int64(Some(-3), Some(1 << 40), None, Some(7), false);
    let long = parquet::data_type::ByteArray::from(vec![b'x'; 300]);
    let binary_stats = Statistics::byte_array(Some(long.clone()), Some(long), None, Some(0), false);
    vec![
        parquet_page_header(Page::DataPage {
            buf: Bytes::from(vec![0; 100]),
            num_values: 1000,
            encoding: Encoding::RLE_DICTIONARY,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: Some(stats.clone()),
        }),
        parquet_page_header(Page::DataPage {
            buf: Bytes::from(vec![0; 10]),
            num_values: 1,
            encoding: Encoding::PLAIN,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: Some(binary_stats),
        }),
        parquet_page_header(Page::DataPageV2 {
            buf: Bytes::from(vec![0; 5000]),
            num_values: 100_000,
            encoding: Encoding::DELTA_BINARY_PACKED,
            num_nulls: 3,
            num_rows: 99_000,
            def_levels_byte_len: 20,
            rep_levels_byte_len: 7,
            is_compressed: true,
            statistics: Some(stats),
        }),
        parquet_page_header(Page::DictionaryPage {
            buf: Bytes::from(vec![0; 64]),
            num_values: 8,
            encoding: Encoding::PLAIN,
            is_sorted: true,
        }),
    ]
}

#[test]
fn reads_page_headers_written_by_parquet() {
    let headers = parquet_page_headers();

    // DataPage v1: type 0, sizes, then 5: DataPageHeader with statistics.
    let fields = check_struct(&headers[0]);
    assert_eq!(fields[..3], [(1, I32(0)), (2, I32(200)), (3, I32(100))]);
    let Struct(data) = field(&fields, 5) else {
        panic!("{fields:?}")
    };
    assert_eq!(
        data[..4],
        [(1, I32(1000)), (2, I32(8)), (3, I32(3)), (4, I32(3))]
    );
    let Struct(stats) = field(data, 5) else {
        panic!("{data:?}")
    };
    assert_eq!(field(stats, 3), &I64(7));
    assert_eq!(field(stats, 5), &Binary(&(1i64 << 40).to_le_bytes()));
    assert_eq!(field(stats, 6), &Binary(&(-3i64).to_le_bytes()));

    // DataPage v2: 8: DataPageHeaderV2.
    let fields = check_struct(&headers[2]);
    assert_eq!(fields[0], (1, I32(3)));
    let Struct(v2) = field(&fields, 8) else {
        panic!("{fields:?}")
    };
    assert_eq!(
        v2[..7],
        [
            (1, I32(100_000)),
            (2, I32(3)),
            (3, I32(99_000)),
            (4, I32(5)),
            (5, I32(20)),
            (6, I32(7)),
            (7, Bool(true)),
        ]
    );

    // Dictionary page: 7: DictionaryPageHeader.
    let fields = check_struct(&headers[3]);
    assert_eq!(fields[0], (1, I32(2)));
    assert_eq!(
        field(&fields, 7),
        &Struct(vec![(1, I32(8)), (2, I32(0)), (3, Bool(true))])
    );

    check_struct(&headers[1]);
}

/// A file with two row groups, several pages per chunk, page statistics,
/// bloom filters, a timestamp logical type and key-value metadata.
fn parquet_file() -> Vec<u8> {
    let n = 1000;
    let mut lists = ListBuilder::new(Int64Builder::new());
    for i in 0..n {
        let valid = i % 7 != 0;
        if valid {
            for j in 0..i % 4 {
                lists.values().append_value(i * 10 + j);
            }
        }
        lists.append(valid);
    }
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "i",
            Arc::new(Int32Array::from_iter(
                (0..n).map(|i| (i % 5 != 0).then_some(i as i32)),
            )),
        ),
        (
            "s",
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("s{}", i % 37)),
            )),
        ),
        (
            "b",
            Arc::new(BooleanArray::from_iter((0..n).map(|i| Some(i % 3 == 0)))),
        ),
        (
            "f",
            Arc::new(Float64Array::from_iter_values(
                (0..n).map(|i| i as f64 * 0.5),
            )),
        ),
        (
            "t",
            Arc::new(TimestampNanosecondArray::from_iter_values(0..n).with_timezone("UTC")),
        ),
        ("l", Arc::new(lists.finish())),
    ];
    let batch = RecordBatch::try_from_iter(columns).unwrap();
    let props = WriterProperties::builder()
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(true)
        .set_data_page_row_count_limit(100)
        .set_write_batch_size(100)
        .set_max_row_group_row_count(Some(500))
        .set_key_value_metadata(Some(vec![KeyValue::new("k".into(), "v".to_string())]))
        .build();
    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    out
}

fn footer(file: &[u8]) -> &[u8] {
    let len = file.len();
    let footer_len = u32::from_le_bytes(file[len - 8..len - 4].try_into().unwrap()) as usize;
    &file[len - 8 - footer_len..len - 8]
}

fn region(file: &[u8], offset: Option<i64>, len: Option<i32>) -> &[u8] {
    let offset = offset.unwrap() as usize;
    &file[offset..offset + len.unwrap() as usize]
}

#[test]
fn reads_files_written_by_parquet() {
    let file = parquet_file();
    let reader = SerializedFileReader::new(Bytes::from(file.clone())).unwrap();
    let meta = reader.metadata();

    // FileMetaData: 1 version, 2 schema, 3 num_rows, 4 row_groups,
    // 5 key_value_metadata, 6 created_by, 7 column_orders.
    let fields = check_struct(footer(&file));
    assert_eq!(field(&fields, 1), &I32(meta.file_metadata().version()));
    assert_eq!(field(&fields, 3), &I64(meta.file_metadata().num_rows()));
    assert_eq!(
        field(&fields, 6),
        &Binary(meta.file_metadata().created_by().unwrap().as_bytes())
    );
    let List(ElementType::Struct, row_groups) = field(&fields, 4) else {
        panic!("{fields:?}")
    };
    assert_eq!(row_groups.len(), 2);
    assert_eq!(meta.num_row_groups(), 2);
    let List(ElementType::Struct, kv) = field(&fields, 5) else {
        panic!("{fields:?}")
    };
    assert_eq!(kv[0], Struct(vec![(1, Binary(b"k")), (2, Binary(b"v"))]));

    let mut pages = 0;
    for rg in meta.row_groups() {
        for chunk in rg.columns() {
            for (offset, len) in [
                (chunk.column_index_offset(), chunk.column_index_length()),
                (chunk.offset_index_offset(), chunk.offset_index_length()),
            ] {
                check_struct(region(&file, offset, len));
            }

            // The bloom filter header, then `numBytes` (field 1) of bitset.
            let bloom = region(
                &file,
                chunk.bloom_filter_offset(),
                chunk.bloom_filter_length(),
            );
            let bitset = skip_struct(bloom).unwrap();
            let header = decode(&bloom[..bloom.len() - bitset]).unwrap();
            assert_eq!(field(&header, 1), &I32(bitset as i32));

            // Every page header of the chunk, with the bodies in between.
            let start = chunk
                .dictionary_page_offset()
                .unwrap_or_else(|| chunk.data_page_offset()) as usize;
            let end = start + chunk.compressed_size() as usize;
            let mut pos = start;
            while pos < end {
                let mut r = Decoder::new(&file[pos..end]);
                let header = read_struct(&mut r, MAX_SKIP_DEPTH).unwrap();
                let header_len = end - pos - r.remaining();
                assert_eq!(encode(&header), file[pos..pos + header_len]);
                let I32(body) = field(&header, 3) else {
                    panic!("{header:?}")
                };
                pos += header_len + *body as usize;
                pages += 1;
            }
            assert_eq!(pos, end);
        }
    }
    assert!(pages > 2 * 6 * 3, "{pages} pages");
}

/// Feeds `bytes` to the typed decoder and to `skip`; neither may panic, and
/// whatever the typed decoder accepts, `skip` accepts the same way.
fn decode_anything(bytes: &[u8]) -> bool {
    let mut typed = Decoder::new(bytes);
    let decoded = read_struct(&mut typed, MAX_SKIP_DEPTH);
    let skipped = skip_struct(bytes);
    assert!(typed.remaining() <= bytes.len());
    if decoded.is_ok() {
        assert_eq!(skipped, Ok(typed.remaining()), "{bytes:?}");
    }
    decoded.is_ok()
}

#[test]
fn malformed_input_never_panics() {
    let file = parquet_file();
    let reader = SerializedFileReader::new(Bytes::from(file.clone())).unwrap();
    let chunk = reader.metadata().row_group(0).column(5);
    let mut inputs: Vec<Vec<u8>> = vec![
        footer(&file).to_vec(),
        region(
            &file,
            chunk.column_index_offset(),
            chunk.column_index_length(),
        )
        .to_vec(),
        region(
            &file,
            chunk.offset_index_offset(),
            chunk.offset_index_length(),
        )
        .to_vec(),
    ];
    inputs.extend(parquet_page_headers());
    inputs.push(written(|w| {
        w.bool(1, true);
        w.i16(300, -7);
        w.double(301, 2.0);
        let mut l = w.begin_list(302, ElementType::Bool, 3);
        l.bool(true);
        l.bool(false);
        l.bool(true);
        let mut l = w.begin_list(303, ElementType::List, 2);
        l.begin_list(ElementType::Double, 1).double(1.0);
        l.begin_list(ElementType::Binary, 1).string("abc");
        let mut s = w.begin_struct(-5);
        s.empty_struct(1);
        s.end();
    }));

    for input in &inputs {
        assert!(decode_anything(input));

        for n in 0..input.len() {
            assert!(!decode_anything(&input[..n]), "prefix {n} of {input:?}");
        }

        let mut corrupt = input.clone();
        for i in 0..input.len() {
            let b = input[i];
            for v in [
                0x00,
                0xff,
                0x80,
                0x7f,
                0x0f,
                b ^ 0x01,
                b ^ 0x10,
                b ^ 0x80,
                b ^ 0xf0,
                b.wrapping_add(1),
            ] {
                corrupt[i] = v;
                decode_anything(&corrupt);
            }
            corrupt[i] = b;
        }
    }

    // Random bytes, with a cheap deterministic generator.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..20_000 {
        let len = (next() % 64) as usize;
        let bytes: Vec<u8> = (0..len).map(|_| next() as u8).collect();
        decode_anything(&bytes);
        for ty in 1..=13 {
            let mut r = Decoder::new(&bytes);
            let _ = r.skip(FieldType::from_nibble(ty).unwrap());
            assert!(r.remaining() <= bytes.len());
        }
    }
}

#[test]
fn require_names_the_first_missing_field() {
    const EIGHT: [&str; 8] = ["a", "b", "c", "d", "e", "f", "g", "h"];
    assert_eq!(require(0, &[]), Ok(()));
    assert_eq!(require(0xff, &EIGHT), Ok(()));
    // Bits past the names are ignored.
    assert_eq!(require(0b1111_0111, &["x", "y", "z"]), Ok(()));
    for (i, name) in (0..8).zip(EIGHT) {
        for seen in [!(1u8 << i), (1u8 << i) - 1] {
            assert_eq!(require(seen, &EIGHT), Err(ThriftError::MissingField(name)));
        }
    }
    assert_eq!(
        require(0b0101, &["x", "y", "z", "w"]),
        Err(ThriftError::MissingField("y"))
    );
}

#[test]
fn fields_reject_a_repeated_id_below_64() {
    let decode = |bytes: &[u8]| {
        let mut r = Decoder::new(bytes);
        let mut fields = Fields::default();
        let mut ids = Vec::new();
        while let Some(f) = fields.next(&mut r)? {
            ids.push(f.id);
            r.skip(f.ty)?;
        }
        Ok::<_, ThriftError>(ids)
    };
    let twice = |id: i16| {
        written(|w| {
            w.i32(id, 1);
            w.i32(id, 2);
        })
    };
    for id in [0, 1, 63] {
        assert_eq!(
            decode(&twice(id)),
            Err(ThriftError::Invalid("a field occurs twice in a struct"))
        );
    }
    for id in [-1, 64, i16::MAX] {
        assert_eq!(decode(&twice(id)), Ok(vec![id, id]));
    }
    assert_eq!(
        decode(&written(|w| {
            w.i32(2, 1);
            w.i32(1, 2);
            w.i32(63, 3);
        })),
        Ok(vec![2, 1, 63])
    );
}

#[test]
fn read_i64s_into_batches_and_boundaries() {
    let cases: &[&[i64]] = &[
        &[],
        &[0],
        &[-64, -1, 0, 1, 63],
        &[-64, -32, -1, 0, 1, 2, 31, 63],
        &[
            -64, -1, 0, 1, 63, -2, 3, -4, 5, 6, -7, 8, -9, 10, 11, -12, 13,
        ],
        &[
            0,
            1,
            -1,
            63,
            -64,
            64,
            -65,
            8191,
            -8192,
            8192,
            (1 << 20) - 1,
            -(1 << 20),
            (1 << 27) - 1,
            -(1 << 27),
            (1 << 34) - 1,
            -(1 << 34),
            1 << 35,
            i64::MAX,
            i64::MIN,
        ],
    ];
    for &expected in cases {
        let mut raw = Vec::new();
        for &v in expected {
            encode_zigzag(&mut raw, v);
        }
        let mut dec = Decoder::new(&raw);
        let mut out = Vec::with_capacity(expected.len());
        dec.read_i64s_into(&mut out.spare_capacity_mut()[..expected.len()])
            .unwrap();
        // SAFETY: `read_i64s_into` initialized all `expected.len()` slots.
        unsafe {
            out.set_len(expected.len());
        }
        assert_eq!(out, expected);
        assert_eq!(dec.remaining(), 0);

        // Same values via `i64_opt` and `skip_varint_opt`.
        let mut dec_opt = Decoder::new(&raw);
        let got_opt: Vec<i64> = (0..expected.len())
            .map(|_| dec_opt.i64_opt().unwrap())
            .collect();
        assert_eq!(got_opt, expected);
        assert_eq!(dec_opt.i64_opt(), None);

        let mut dec_skip = Decoder::new(&raw);
        for _ in expected {
            dec_skip.skip_varint_opt().unwrap();
        }
        assert_eq!(dec_skip.skip_varint_opt(), None);
    }

    // Truncated input returns `Eof`; 10th byte > 1 returns `VarintOverflow`.
    let mut buf = [std::mem::MaybeUninit::uninit(); 2];
    assert_eq!(
        Decoder::new(&[0x00]).read_i64s_into(&mut buf),
        Err(ThriftError::Eof)
    );
    let overflow = [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02];
    assert_eq!(
        Decoder::new(&overflow).read_i64s_into(&mut buf[..1]),
        Err(ThriftError::VarintOverflow)
    );
    assert_eq!(Decoder::new(&overflow).i64_opt(), None);
    assert_eq!(Decoder::new(&overflow).skip_varint_opt(), None);
    // `i32_opt` rejects values past `i32` range.
    let mut big_i32 = Vec::new();
    encode_zigzag(&mut big_i32, i64::from(i32::MAX) + 1);
    assert_eq!(Decoder::new(&big_i32).i32_opt(), None);
}
