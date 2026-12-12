//! Seeded differential tests for the Thrift Compact Protocol codec against
//! the official Apache `thrift` crate (`0.25.0`), plus strict internal
//! differential checks across `Decoder`'s varint variants.
//!
//! Run locally with a larger budget or random seed, for example:
//! ```text
//! PAR1_SEED=random PAR1_CASES=200000 PAR1_THREADS=auto \
//!   cargo test --release -p par1-format --lib thrift::diff
//! ```

pub(crate) mod tree;

use std::io::{Cursor, Seek};
use std::mem::MaybeUninit;

use thrift::TConfiguration;
use thrift::protocol::{
    TCompactInputProtocol, TCompactOutputProtocol, TFieldIdentifier, TInputProtocol,
    TListIdentifier, TMapIdentifier, TOutputProtocol, TSetIdentifier, TStructIdentifier, TType,
};

use super::{
    Decoder, ElementType, FieldType, ListEncoder, MAX_SKIP_DEPTH, StructEncoder, ThriftError,
    encode_varint, encode_zigzag, varint_len,
};
use tree::{
    DiffRng, EmitPolicy, GenOpts, TEST_DEPTH, ThriftVal, emit_struct_with_tokens,
    emit_varint_padded, gen_deep_nested_bytes, gen_struct, mutate_tokens, mutate_utf8,
    parse_struct_for_test, run_cases,
};

const PAST_CANONICAL_FAILURES: &[u64] = &[];
const PAST_NON_CANONICAL_FAILURES: &[u64] = &[];
const PAST_MUTATED_FAILURES: &[u64] = &[];
const PAST_UTF8_FAILURES: &[u64] = &[];
const PAST_VARINT_FAILURES: &[u64] = &[];

fn elem_to_ttype(elem: ElementType) -> TType {
    match elem {
        ElementType::Bool => TType::Bool,
        ElementType::Byte => TType::I08,
        ElementType::I16 => TType::I16,
        ElementType::I32 => TType::I32,
        ElementType::I64 => TType::I64,
        ElementType::Double => TType::Double,
        ElementType::Binary => TType::String,
        ElementType::List => TType::List,
        ElementType::Set => TType::Set,
        ElementType::Map => TType::Map,
        ElementType::Struct => TType::Struct,
        ElementType::Uuid => TType::Uuid,
    }
}

fn ttype_to_elem(t: TType) -> Option<ElementType> {
    Some(match t {
        TType::Bool => ElementType::Bool,
        TType::I08 => ElementType::Byte,
        TType::I16 => ElementType::I16,
        TType::I32 => ElementType::I32,
        TType::I64 => ElementType::I64,
        TType::Double => ElementType::Double,
        TType::String => ElementType::Binary,
        TType::List => ElementType::List,
        TType::Set => ElementType::Set,
        TType::Map => ElementType::Map,
        TType::Struct => ElementType::Struct,
        TType::Uuid => ElementType::Uuid,
        _ => return None,
    })
}

fn encode_par1(fields: &[(i16, ThriftVal)]) -> Vec<u8> {
    let mut out = Vec::new();
    write_par1_struct(&mut StructEncoder::new(&mut out), fields);
    out
}

fn write_par1_struct(w: &mut StructEncoder<'_>, fields: &[(i16, ThriftVal)]) {
    for (id, val) in fields {
        let id = *id;
        match val {
            ThriftVal::Bool(b) => w.bool(id, *b),
            ThriftVal::Byte(b) => w.i8(id, *b),
            ThriftVal::I16(i) => w.i16(id, *i),
            ThriftVal::I32(i) => w.i32(id, *i),
            ThriftVal::I64(i) => w.i64(id, *i),
            ThriftVal::Double(bits) => w.double(id, f64::from_bits(*bits)),
            ThriftVal::Binary(b) => w.binary(id, b),
            ThriftVal::List(elem, items) => {
                write_par1_items(&mut w.begin_list(id, *elem, items.len()), items);
            }
            ThriftVal::Struct(sub) => write_par1_struct(&mut w.begin_struct(id), sub),
            ThriftVal::Set(..)
            | ThriftVal::Map(..)
            | ThriftVal::Uuid(_)
            | ThriftVal::Skipped(_) => {
                panic!("par1 encoder does not emit {val:?}")
            }
        }
    }
    w.end();
}

fn write_par1_items(l: &mut ListEncoder<'_>, items: &[ThriftVal]) {
    for item in items {
        match item {
            ThriftVal::Bool(b) => l.bool(*b),
            ThriftVal::Byte(b) => l.i8(*b),
            ThriftVal::I16(i) => l.i16(*i),
            ThriftVal::I32(i) => l.i32(*i),
            ThriftVal::I64(i) => l.i64(*i),
            ThriftVal::Double(bits) => l.double(f64::from_bits(*bits)),
            ThriftVal::Binary(b) => l.binary(b),
            ThriftVal::List(elem, sub) => {
                write_par1_items(&mut l.begin_list(*elem, sub.len()), sub);
            }
            ThriftVal::Struct(sub) => write_par1_struct(&mut l.begin_struct(), sub),
            ThriftVal::Set(..)
            | ThriftVal::Map(..)
            | ThriftVal::Uuid(_)
            | ThriftVal::Skipped(_) => {
                panic!("par1 list encoder does not emit {item:?}")
            }
        }
    }
}

fn decode_par1(bytes: &[u8]) -> Result<(Vec<(i16, ThriftVal)>, usize), ThriftError> {
    let mut r = Decoder::new(bytes);
    let fields = parse_struct_for_test(&mut r, TEST_DEPTH)?;
    Ok((fields, bytes.len() - r.remaining()))
}

fn bounded_thrift_config(len: usize) -> TConfiguration {
    let cap = len.max(1);
    TConfiguration::builder()
        .max_message_size(Some(cap))
        .max_frame_size(Some(cap))
        .max_string_size(Some(len))
        .max_container_size(Some(len))
        .max_recursion_depth(Some(usize::from(MAX_SKIP_DEPTH)))
        .build()
        .expect("valid TConfiguration")
}

fn encode_thrift(fields: &[(i16, ThriftVal)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut p = TCompactOutputProtocol::with_config(&mut out, TConfiguration::no_limits());
    write_thrift_struct(&mut p, fields).expect("apache thrift encode");
    out
}

fn write_thrift_struct<T: thrift::transport::TWriteTransport>(
    p: &mut TCompactOutputProtocol<T>,
    fields: &[(i16, ThriftVal)],
) -> thrift::Result<()> {
    p.write_struct_begin(&TStructIdentifier::new(""))?;
    for (id, val) in fields {
        let ttype = elem_to_ttype(val.element_type());
        p.write_field_begin(
            &TFieldIdentifier::new::<Option<String>, String, Option<i16>>(None, ttype, Some(*id)),
        )?;
        write_thrift_val(p, val)?;
        p.write_field_end()?;
    }
    p.write_field_stop()?;
    p.write_struct_end()
}

fn write_thrift_val<T: thrift::transport::TWriteTransport>(
    p: &mut TCompactOutputProtocol<T>,
    val: &ThriftVal,
) -> thrift::Result<()> {
    match val {
        ThriftVal::Bool(b) => p.write_bool(*b),
        ThriftVal::Byte(b) => p.write_i8(*b),
        ThriftVal::I16(i) => p.write_i16(*i),
        ThriftVal::I32(i) => p.write_i32(*i),
        ThriftVal::I64(i) => p.write_i64(*i),
        ThriftVal::Double(bits) => p.write_double(f64::from_bits(*bits)),
        ThriftVal::Binary(b) => p.write_bytes(b),
        ThriftVal::List(elem, items) => {
            p.write_list_begin(&TListIdentifier::new(
                elem_to_ttype(*elem),
                items.len() as i32,
            ))?;
            for item in items {
                write_thrift_val(p, item)?;
            }
            p.write_list_end()
        }
        ThriftVal::Set(elem, items) => {
            p.write_set_begin(&TSetIdentifier::new(
                elem_to_ttype(*elem),
                items.len() as i32,
            ))?;
            for item in items {
                write_thrift_val(p, item)?;
            }
            p.write_set_end()
        }
        ThriftVal::Map(k, v, pairs) => {
            let ident = if pairs.is_empty() {
                TMapIdentifier::new(None, None, 0)
            } else {
                TMapIdentifier::new(elem_to_ttype(*k), elem_to_ttype(*v), pairs.len() as i32)
            };
            p.write_map_begin(&ident)?;
            for (kv, vv) in pairs {
                write_thrift_val(p, kv)?;
                write_thrift_val(p, vv)?;
            }
            p.write_map_end()
        }
        ThriftVal::Struct(sub) => write_thrift_struct(p, sub),
        ThriftVal::Uuid(raw) => {
            // Avoid a direct `uuid` dev-dependency by constructing `uuid::Uuid`
            // through `TCompactInputProtocol::read_uuid`.
            let u = TCompactInputProtocol::new(Cursor::new(raw.as_slice()))
                .read_uuid()
                .expect("16 raw bytes form a valid UUID");
            p.write_uuid(&u)
        }
        ThriftVal::Skipped(_) => panic!("cannot encode Skipped"),
    }
}

fn decode_thrift(bytes: &[u8]) -> Option<(Vec<(i16, ThriftVal)>, usize)> {
    let cfg = bounded_thrift_config(bytes.len());
    let mut p = TCompactInputProtocol::with_config(Cursor::new(bytes), cfg);
    let fields = read_thrift_struct(&mut p, bytes, TEST_DEPTH).ok()?;
    let consumed = p.stream_position().ok()? as usize;
    Some((fields, consumed))
}

fn read_thrift_struct(
    p: &mut TCompactInputProtocol<Cursor<&[u8]>>,
    raw: &[u8],
    depth: u8,
) -> thrift::Result<Vec<(i16, ThriftVal)>> {
    let Some(next_depth) = depth.checked_sub(1) else {
        return Err(thrift::Error::Protocol(thrift::ProtocolError::new(
            thrift::ProtocolErrorKind::DepthLimit,
            "depth limit",
        )));
    };
    p.read_struct_begin()?;
    let mut fields = Vec::new();
    loop {
        let f = p.read_field_begin()?;
        if f.field_type == TType::Stop {
            break;
        }
        let id = f.id.ok_or_else(|| {
            thrift::Error::Protocol(thrift::ProtocolError::new(
                thrift::ProtocolErrorKind::InvalidData,
                "missing field id",
            ))
        })?;
        let val = match f.field_type {
            TType::Bool => ThriftVal::Bool(p.read_bool()?),
            TType::I08 => ThriftVal::Byte(p.read_i8()?),
            TType::I16 => ThriftVal::I16(p.read_i16()?),
            TType::I32 => ThriftVal::I32(p.read_i32()?),
            TType::I64 => ThriftVal::I64(p.read_i64()?),
            TType::Double => ThriftVal::Double(p.read_double()?.to_bits()),
            TType::String => ThriftVal::Binary(p.read_bytes()?),
            TType::List => read_thrift_list(p, raw, next_depth)?,
            TType::Struct => ThriftVal::Struct(read_thrift_struct(p, raw, next_depth)?),
            TType::Set | TType::Map | TType::Uuid => {
                let start = p.stream_position()? as usize;
                p.skip_till_depth(f.field_type, next_depth as i8)?;
                let end = p.stream_position()? as usize;
                ThriftVal::Skipped(raw[start..end].to_vec())
            }
            _ => {
                return Err(thrift::Error::Protocol(thrift::ProtocolError::new(
                    thrift::ProtocolErrorKind::InvalidData,
                    "unsupported field type",
                )));
            }
        };
        p.read_field_end()?;
        fields.push((id, val));
    }
    p.read_struct_end()?;
    Ok(fields)
}

fn read_thrift_list(
    p: &mut TCompactInputProtocol<Cursor<&[u8]>>,
    raw: &[u8],
    depth: u8,
) -> thrift::Result<ThriftVal> {
    let Some(next_depth) = depth.checked_sub(1) else {
        return Err(thrift::Error::Protocol(thrift::ProtocolError::new(
            thrift::ProtocolErrorKind::DepthLimit,
            "depth limit",
        )));
    };
    let ident = p.read_list_begin()?;
    let elem = ttype_to_elem(ident.element_type).ok_or_else(|| {
        thrift::Error::Protocol(thrift::ProtocolError::new(
            thrift::ProtocolErrorKind::InvalidData,
            "invalid element type",
        ))
    })?;
    let len = usize::try_from(ident.size).map_err(|_| {
        thrift::Error::Protocol(thrift::ProtocolError::new(
            thrift::ProtocolErrorKind::NegativeSize,
            "negative list length",
        ))
    })?;
    let mut items = Vec::with_capacity(len.min(1024));
    for _ in 0..len {
        let item = match elem {
            ElementType::Bool => ThriftVal::Bool(p.read_bool()?),
            ElementType::Byte => ThriftVal::Byte(p.read_i8()?),
            ElementType::I16 => ThriftVal::I16(p.read_i16()?),
            ElementType::I32 => ThriftVal::I32(p.read_i32()?),
            ElementType::I64 => ThriftVal::I64(p.read_i64()?),
            ElementType::Double => ThriftVal::Double(p.read_double()?.to_bits()),
            ElementType::Binary => ThriftVal::Binary(p.read_bytes()?),
            ElementType::List => read_thrift_list(p, raw, next_depth)?,
            ElementType::Struct => ThriftVal::Struct(read_thrift_struct(p, raw, next_depth)?),
            ElementType::Set | ElementType::Map | ElementType::Uuid => {
                let start = p.stream_position()? as usize;
                p.skip_till_depth(elem_to_ttype(elem), next_depth as i8)?;
                let end = p.stream_position()? as usize;
                ThriftVal::Skipped(raw[start..end].to_vec())
            }
        };
        items.push(item);
    }
    p.read_list_end()?;
    Ok(ThriftVal::List(elem, items))
}

fn skip_thrift_struct(bytes: &[u8]) -> Option<usize> {
    let cfg = bounded_thrift_config(bytes.len());
    let mut p = TCompactInputProtocol::with_config(Cursor::new(bytes), cfg);
    p.skip_till_depth(TType::Struct, MAX_SKIP_DEPTH as i8)
        .ok()?;
    Some(p.stream_position().ok()? as usize)
}

fn skip_par1_struct(bytes: &[u8]) -> Result<usize, ThriftError> {
    let mut r = Decoder::new(bytes);
    r.skip(FieldType::Struct)?;
    Ok(bytes.len() - r.remaining())
}

/// Normalizes empty list element types to `ElementType::Byte` for comparison
/// when fastparquet `0x00` empty-list encoding is enabled.
fn normalize_empty_lists(fields: &[(i16, ThriftVal)]) -> Vec<(i16, ThriftVal)> {
    fn norm(v: &ThriftVal) -> ThriftVal {
        match v {
            ThriftVal::List(_, items) if items.is_empty() => {
                ThriftVal::List(ElementType::Byte, Vec::new())
            }
            ThriftVal::List(e, items) => ThriftVal::List(*e, items.iter().map(norm).collect()),
            ThriftVal::Struct(sub) => ThriftVal::Struct(normalize_empty_lists(sub)),
            other => other.clone(),
        }
    }
    fields.iter().map(|(id, v)| (*id, norm(v))).collect()
}

/// Checks `decode_par1` against an expected tree whose `Set`/`Map`/`Uuid`
/// nodes are un-skipped in `expected` and `Skipped(_)` in `actual`.
fn assert_matches_generated(
    actual: &[(i16, ThriftVal)],
    expected: &[(i16, ThriftVal)],
    label: &str,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: field count mismatch"
    );
    for ((aid, av), (eid, ev)) in actual.iter().zip(expected) {
        assert_eq!(aid, eid, "{label}: field id mismatch");
        assert_val_matches_generated(av, ev, label);
    }
}

fn assert_val_matches_generated(actual: &ThriftVal, expected: &ThriftVal, label: &str) {
    match (actual, expected) {
        (ThriftVal::Skipped(_), ThriftVal::Set(..) | ThriftVal::Map(..) | ThriftVal::Uuid(_)) => {}
        (ThriftVal::Struct(a), ThriftVal::Struct(e)) => assert_matches_generated(a, e, label),
        (ThriftVal::List(ae, ai), ThriftVal::List(ee, ei)) => {
            assert_eq!(ae, ee, "{label}: list elem mismatch");
            assert_eq!(ai.len(), ei.len(), "{label}: list len mismatch");
            for (a, e) in ai.iter().zip(ei) {
                assert_val_matches_generated(a, e, label);
            }
        }
        _ => assert_eq!(actual, expected, "{label}: value mismatch"),
    }
}

/// Dead-simple byte-by-byte unsigned LEB128 decoder capped at 10 bytes with
/// strict bit-63 overflow check, used as the reference for `Decoder`'s fast
/// varint methods.
fn ref_varint(buf: &[u8]) -> Result<(u64, usize), ThriftError> {
    let mut acc = 0u64;
    for (i, &b) in buf.iter().enumerate() {
        let shift = (i as u32) * 7;
        if i == 9 && b > 1 {
            return Err(ThriftError::VarintOverflow);
        }
        acc |= u64::from(b & 0x7f) << shift;
        if b < 0x80 {
            return Ok((acc, i + 1));
        }
    }
    Err(ThriftError::Eof)
}

#[test]
fn canonical_differential_vs_apache_thrift() {
    run_cases(
        "thrift::diff::canonical_differential_vs_apache_thrift",
        0x51a7_0001_2345_6789,
        1_000,
        PAST_CANONICAL_FAILURES,
        |seed| {
            let mut rng = DiffRng::new(seed);
            let opts = GenOpts {
                allow_skip_only_types: rng.chance(60),
                allow_negative_and_dup_ids: rng.chance(70),
                ..GenOpts::default()
            };
            let tree = gen_struct(&mut rng, opts);
            let trailing_len = rng.below(17);
            let trailing: Vec<u8> = (0..trailing_len).map(|_| rng.next_u64() as u8).collect();

            // 1) Official `thrift` encodes -> `par1` decodes & skips.
            let thrift_bytes = if ThriftVal::is_apache_thrift_encodable(&tree) {
                let mut b = encode_thrift(&tree);
                let struct_len = b.len();
                b.extend_from_slice(&trailing);

                let (par1_vals, par1_len) = decode_par1(&b).expect("par1 decode thrift bytes");
                let (ref_vals, ref_len) = decode_thrift(&b).expect("thrift self-decode");
                assert_eq!(par1_len, struct_len, "par1 consumed length");
                assert_eq!(ref_len, struct_len, "thrift consumed length");
                assert_eq!(par1_vals, ref_vals, "decoded value parity (thrift->par1)");
                assert_matches_generated(&par1_vals, &tree, "thrift->par1 vs generated");
                assert_eq!(skip_par1_struct(&b), Ok(struct_len), "par1 skip length");
                assert_eq!(
                    skip_thrift_struct(&b),
                    Some(struct_len),
                    "thrift skip length"
                );
                Some(b[..struct_len].to_vec())
            } else {
                None
            };

            // 2) `par1` encodes -> official `thrift` decodes & skips (+ byte parity when identical).
            if tree.iter().all(|(_, v)| v.is_par1_encodable()) {
                let mut b = encode_par1(&tree);
                let struct_len = b.len();
                if let Some(ref tb) = thrift_bytes
                    && ThriftVal::has_identical_wire_bytes(&tree)
                {
                    assert_eq!(
                        &b[..struct_len],
                        tb.as_slice(),
                        "canonical wire byte parity"
                    );
                }
                b.extend_from_slice(&trailing);

                let (ref_vals, ref_len) = decode_thrift(&b).expect("thrift decode par1 bytes");
                let (par1_vals, par1_len) = decode_par1(&b).expect("par1 self-decode");
                assert_eq!(ref_len, struct_len);
                assert_eq!(par1_len, struct_len);
                assert_eq!(par1_vals, tree);
                assert_eq!(ref_vals, tree);
                assert_eq!(skip_par1_struct(&b), Ok(struct_len));
                assert_eq!(skip_thrift_struct(&b), Some(struct_len));
            }
        },
    );
}

#[test]
fn non_canonical_differential_vs_apache_thrift() {
    run_cases(
        "thrift::diff::non_canonical_differential_vs_apache_thrift",
        0x51a7_0002_9876_5432,
        1_000,
        PAST_NON_CANONICAL_FAILURES,
        |seed| {
            let mut rng = DiffRng::new(seed);
            let tree = gen_struct(&mut rng, GenOpts::default());

            // A) Standard non-canonical wire forms: BOTH `par1` and Apache `thrift` MUST accept
            //    and decode the exact same tree + skipped raw byte slices + consumed length.
            let std_emitted =
                emit_struct_with_tokens(&tree, &mut rng, EmitPolicy::STANDARD_NON_CANONICAL);
            let want_len = std_emitted.struct_bytes().len();
            let (par1_vals, par1_len) =
                decode_par1(&std_emitted.bytes).expect("par1 accepts standard non-canonical");
            let (ref_vals, ref_len) =
                decode_thrift(&std_emitted.bytes).expect("thrift accepts standard non-canonical");
            assert_eq!(par1_len, want_len, "par1 standard non-canonical len");
            assert_eq!(ref_len, want_len, "thrift standard non-canonical len");
            assert_eq!(par1_vals, ref_vals, "standard non-canonical value parity");
            assert_eq!(skip_par1_struct(&std_emitted.bytes), Ok(want_len));
            assert_eq!(skip_thrift_struct(&std_emitted.bytes), Some(want_len));

            // B) Full Parquet quirks (fastparquet `0x00` empty lists, up-to-10B padded i16/i32
            //    varints, bool tag `1`/`2`, `false=0`): `par1` MUST always accept, and whenever
            //    Apache `thrift` also accepts, both MUST match verbatim.
            let pq_emitted = emit_struct_with_tokens(&tree, &mut rng, EmitPolicy::PARQUET_QUIRKS);
            let pq_len = pq_emitted.struct_bytes().len();
            let (par1_pq, par1_pq_len) =
                decode_par1(&pq_emitted.bytes).expect("par1 accepts parquet quirk encoding");
            assert_eq!(par1_pq_len, pq_len);
            assert_eq!(skip_par1_struct(&pq_emitted.bytes), Ok(pq_len));
            if let Some((ref_pq, ref_pq_len)) = decode_thrift(&pq_emitted.bytes) {
                assert_eq!(ref_pq_len, pq_len);
                assert_eq!(
                    normalize_empty_lists(&par1_pq),
                    normalize_empty_lists(&ref_pq),
                    "parquet quirk value parity when both succeed"
                );
            }
            if let Some(ref_skip) = skip_thrift_struct(&pq_emitted.bytes) {
                assert_eq!(ref_skip, pq_len);
            }
        },
    );
}

#[test]
fn mutated_and_random_differential_vs_apache_thrift() {
    run_cases(
        "thrift::diff::mutated_and_random_differential_vs_apache_thrift",
        0x51a7_0003_dead_beef,
        2_000,
        PAST_MUTATED_FAILURES,
        |seed| {
            let mut rng = DiffRng::new(seed);
            let bytes = match rng.below(10) {
                0 => {
                    // Pure raw random bytes (short).
                    let len = rng.below(65);
                    (0..len).map(|_| rng.next_u64() as u8).collect()
                }
                1 => {
                    // Nesting depth right across `MAX_SKIP_DEPTH` (64).
                    let target = rng.range_usize(60, 68);
                    gen_deep_nested_bytes(&mut rng, target)
                }
                _ => {
                    let opts = GenOpts {
                        max_depth: 4,
                        max_fields: 8,
                        max_list_len: 16,
                        max_binary_len: 48,
                        node_budget: 48,
                        ..GenOpts::default()
                    };
                    let tree = gen_struct(&mut rng, opts);
                    let policy = if rng.chance(50) {
                        EmitPolicy::STANDARD_NON_CANONICAL
                    } else {
                        EmitPolicy::PARQUET_QUIRKS
                    };
                    let emitted = emit_struct_with_tokens(&tree, &mut rng, policy);
                    mutate_tokens(&emitted, &mut rng)
                }
            };

            let par1_dec = decode_par1(&bytes);
            let par1_skip = skip_par1_struct(&bytes);
            if let Ok((ref vals, len)) = par1_dec {
                assert!(len <= bytes.len());
                assert_eq!(par1_skip, Ok(len), "skip must agree with typed decode");
                if let Some((ref_vals, ref_len)) = decode_thrift(&bytes) {
                    assert_eq!(len, ref_len, "consumed byte mismatch on {bytes:02x?}");
                    assert_eq!(vals, &ref_vals, "decoded tree mismatch on {bytes:02x?}");
                }
            }
            if let Ok(skip_len) = par1_skip {
                assert!(skip_len <= bytes.len());
                if let Some(ref_skip_len) = skip_thrift_struct(&bytes) {
                    assert_eq!(skip_len, ref_skip_len, "skip byte mismatch on {bytes:02x?}");
                }
            }
        },
    );
}

#[test]
fn string_utf8_differential_vs_apache_thrift() {
    run_cases(
        "thrift::diff::string_utf8_differential_vs_apache_thrift",
        0x51a7_0004_cafe_f00d,
        1_000,
        PAST_UTF8_FAILURES,
        |seed| {
            let mut rng = DiffRng::new(seed);
            let s = rng.boundary_utf8(40);
            let is_valid = rng.chance(50);
            let payload = if is_valid {
                s.as_bytes().to_vec()
            } else {
                mutate_utf8(&s, &mut rng)
            };

            let mut wire = Vec::new();
            let pad = if rng.chance(25) {
                rng.range_usize(1, 5)
            } else {
                1
            };
            emit_varint_padded(&mut wire, payload.len() as u64, pad);
            wire.extend_from_slice(&payload);
            let expected_len = wire.len();
            if rng.chance(40) {
                wire.push(0xaa);
            }

            let mut dec = Decoder::new(&wire);
            let par1_res = dec.string().map(str::to_owned);
            let par1_consumed = wire.len() - dec.remaining();

            let cfg = bounded_thrift_config(wire.len());
            let mut prot = TCompactInputProtocol::with_config(Cursor::new(wire.as_slice()), cfg);
            let ref_res = prot.read_string();
            let ref_consumed = prot.stream_position().unwrap() as usize;

            match (par1_res, ref_res) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a, b);
                    assert_eq!(par1_consumed, expected_len);
                    assert_eq!(ref_consumed, expected_len);
                }
                (Err(ThriftError::InvalidUtf8), Err(_)) => {}
                (a, b) => {
                    panic!("utf8 parity mismatch: par1={a:?}, thrift={b:?}, payload={payload:02x?}")
                }
            }
        },
    );
}

#[test]
fn varint_family_differential() {
    run_cases(
        "thrift::diff::varint_family_differential",
        0x51a7_0005_1122_3344,
        4_000,
        PAST_VARINT_FAILURES,
        |seed| {
            let mut rng = DiffRng::new(seed);

            // 1) Single-varint slice: canonical, overlong padded (1..=10B), overflowing,
            //    truncated, or completely random, with 0..=16 trailing padding bytes.
            let mut buf = Vec::new();
            match rng.below(6) {
                0 => {
                    let v = rng.boundary_u64();
                    encode_varint(&mut buf, v);
                    assert_eq!(buf.len(), varint_len(v));
                }
                1 => {
                    let v = rng.boundary_u64();
                    let target = rng.range_usize(1, 10);
                    emit_varint_padded(&mut buf, v, target);
                }
                2 => {
                    // Overflow on 10th byte (2..=255) or 11+ continuation bytes.
                    let n = rng.range_usize(9, 13);
                    for _ in 0..n {
                        buf.push((rng.next_u64() as u8) | 0x80);
                    }
                    buf.push(*rng.pick(&[0x00, 0x02, 0x03, 0x7f, 0x80, 0xff]));
                }
                3 => {
                    // Truncated (all MSB set, length 0..=9).
                    let n = rng.below(10);
                    for _ in 0..n {
                        buf.push((rng.next_u64() as u8) | 0x80);
                    }
                }
                _ => {
                    let n = rng.below(16);
                    for _ in 0..n {
                        buf.push(rng.next_u64() as u8);
                    }
                }
            }
            if rng.chance(70) && !buf.iter().all(|&b| b >= 0x80) {
                let pad = rng.below(17);
                for _ in 0..pad {
                    buf.push(rng.next_u64() as u8);
                }
            }

            let expected = ref_varint(&buf);

            let mut d1 = Decoder::new(&buf);
            let r1 = d1.varint().map(|v| (v, buf.len() - d1.remaining()));
            assert_eq!(r1, expected, "varint mismatch on {buf:02x?}");

            let mut d2 = Decoder::new(&buf);
            let r2 = d2.varint_inline().map(|v| (v, buf.len() - d2.remaining()));
            assert_eq!(r2, expected, "varint_inline mismatch on {buf:02x?}");

            let mut d3 = Decoder::new(&buf);
            let r3 = d3.skip_varint().map(|()| buf.len() - d3.remaining());
            assert_eq!(
                r3,
                expected.map(|(_, len)| len),
                "skip_varint mismatch on {buf:02x?}"
            );

            let mut d4 = Decoder::new(&buf);
            let r4 = d4.skip_varint_opt().map(|()| buf.len() - d4.remaining());
            assert_eq!(
                r4,
                expected.ok().map(|(_, len)| len),
                "skip_varint_opt mismatch on {buf:02x?}"
            );

            let mut d5 = Decoder::new(&buf);
            let r5 = d5.i64_opt().map(|v| (v, buf.len() - d5.remaining()));
            assert_eq!(
                r5,
                expected.ok().map(|(v, len)| (Decoder::zigzag(v), len)),
                "i64_opt mismatch on {buf:02x?}"
            );

            let mut d6 = Decoder::new(&buf);
            let r6 = d6.i32_opt().map(|v| (v, buf.len() - d6.remaining()));
            let want_i32 = expected
                .ok()
                .and_then(|(v, len)| i32::try_from(Decoder::zigzag(v)).ok().map(|x| (x, len)));
            assert_eq!(r6, want_i32, "i32_opt mismatch on {buf:02x?}");

            // 2) Batch `read_i64s_into` on mixed valid/padded/corrupted streams.
            let count = rng.below(24);
            let mut stream = Vec::new();
            let mut want = Vec::with_capacity(count);
            for _ in 0..count {
                let v = if rng.chance(50) {
                    rng.range_usize(0, 127) as i64 - 64 // 1-byte zigzag fast path
                } else {
                    rng.boundary_i64()
                };
                if rng.chance(15) {
                    let zz = ((v << 1) ^ (v >> 63)) as u64;
                    emit_varint_padded(&mut stream, zz, rng.range_usize(1, 10));
                } else {
                    encode_zigzag(&mut stream, v);
                }
                want.push(v);
            }
            let corrupt = count > 0 && rng.chance(25);
            if corrupt {
                match rng.below(2) {
                    0 => {
                        let cut = rng.below(stream.len());
                        stream.truncate(cut);
                    }
                    _ => {
                        let pos = rng.below(stream.len());
                        stream.truncate(pos);
                        stream.extend([0x80; 9]);
                        stream.push(0x02);
                    }
                }
            }
            let tail_len = rng.below(9);
            for _ in 0..tail_len {
                stream.push(rng.next_u64() as u8);
            }

            let mut ref_pos = 0usize;
            let mut ref_batch: Result<Vec<i64>, ThriftError> = Ok(Vec::with_capacity(count));
            for _ in 0..count {
                match ref_varint(&stream[ref_pos..]) {
                    Ok((u, n)) => {
                        ref_pos += n;
                        ref_batch.as_mut().unwrap().push(Decoder::zigzag(u));
                    }
                    Err(e) => {
                        ref_batch = Err(e);
                        break;
                    }
                }
            }

            let mut d_batch = Decoder::new(&stream);
            let mut slots = vec![MaybeUninit::<i64>::uninit(); count];
            let got_batch = d_batch.read_i64s_into(&mut slots).map(|()| {
                // SAFETY: `read_i64s_into` returns `Ok(())` only after writing every slot.
                slots
                    .into_iter()
                    .map(|s| unsafe { s.assume_init() })
                    .collect::<Vec<_>>()
            });
            match (got_batch, ref_batch) {
                (Ok(got), Ok(exp)) => {
                    assert_eq!(got, exp);
                    assert_eq!(stream.len() - d_batch.remaining(), ref_pos);
                    if !corrupt {
                        assert_eq!(got, want);
                    }
                }
                (Err(g), Err(e)) => assert_eq!(g, e, "read_i64s_into error mismatch"),
                (g, e) => panic!("read_i64s_into outcome mismatch: got={g:?}, ref={e:?}"),
            }
        },
    );
}
