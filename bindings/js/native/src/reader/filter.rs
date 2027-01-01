use bytes::Bytes;
use napi::bindgen_prelude::{Array, BigInt, FromNapiValue, Object, Uint8ArraySlice, Unknown};
use napi::{JsValue, ValueType};
use par1_bridge::format::geospatial::BoundingBox;
use par1_bridge::ir::schema::IrType;
use par1_bridge::reader::{
    ColumnPredicate, ColumnSelector, FilterExpr, ParquetFile, ScalarValue, ValuePredicate,
    VirtualColumn,
};

use crate::error::{as_invalid_input, invalid_input, to_napi_error};
use crate::schema::{MAX_SAFE_INTEGER, parse_i32_number, parse_usize_number};

const MAX_FILTER_DEPTH: usize = 256;
const MAX_FILTER_NODES: usize = 65_536;

const MILLIS_PER_DAY: i64 = 86_400_000;
/// Out-of-domain day count for `Date32` (`i32`) so exact equality against a
/// non-midnight `Date` folds to false while preserving `.orNull()` semantics.
const IMPOSSIBLE_DATE32_DAY: i64 = (i32::MAX as i64) + 1;

/// Resolves a string column reference (`columns` entry or `col(name)`) matching
/// an exact top-level field or virtual column before splitting on `.`.
pub(crate) fn resolve_column_name_or_path(
    name: String,
    file: &ParquetFile,
    virtual_columns: &[VirtualColumn],
) -> ColumnSelector {
    let has_exact_root = file
        .leaf_mapping()
        .fields()
        .iter()
        .any(|f| f.field().name() == name)
        || virtual_columns.iter().any(|vc| vc.field().name() == name);
    if !has_exact_root && name.contains('.') {
        ColumnSelector::path(name.split('.'))
    } else {
        ColumnSelector::name(name)
    }
}

/// Parses a normalized JS filter AST object into a [`FilterExpr`], resolving
/// scalar predicates through [`ParquetFile::filter_value_type`] to disambiguate
/// JS `number`, `BigInt`, and `Date` literals against each target column's
/// effective [`IrType`].
pub(crate) fn parse_filter_expr(
    obj: Object<'_>,
    file: &ParquetFile,
    virtual_columns: &[VirtualColumn],
) -> napi::Result<FilterExpr> {
    enum Frame<'env> {
        Enter { obj: Object<'env>, depth: usize },
        BuildNot,
        BuildAnd(usize),
        BuildOr(usize),
    }

    let mut reserved_nodes = 1usize;
    let mut work = vec![Frame::Enter { obj, depth: 0 }];
    let mut out: Vec<FilterExpr> = Vec::new();

    while let Some(frame) = work.pop() {
        match frame {
            Frame::Enter { obj, depth } => {
                if depth >= MAX_FILTER_DEPTH {
                    return Err(invalid_input(format!(
                        "Filter expression nesting depth exceeds maximum of {MAX_FILTER_DEPTH}"
                    )));
                }

                let op: String = obj
                    .get("op")
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input("Filter node is missing string property 'op'"))?;

                match op.as_str() {
                    "and" | "or" => {
                        let children_arr: Array<'_> = obj
                            .get("children")
                            .map_err(as_invalid_input)?
                            .ok_or_else(|| {
                                invalid_input(format!(
                                    "'{op}' filter node requires 'children' array"
                                ))
                            })?;

                        let child_count = children_arr.len() as usize;
                        reserve_nodes(&mut reserved_nodes, child_count)?;

                        work.push(if op == "and" {
                            Frame::BuildAnd(child_count)
                        } else {
                            Frame::BuildOr(child_count)
                        });
                        let base = work.len();
                        work.reserve(child_count);
                        for i in 0..children_arr.len() {
                            let child: Object<'_> = children_arr
                                .get(i)
                                .map_err(as_invalid_input)?
                                .ok_or_else(|| {
                                    invalid_input(format!("Filter '{op}' child must be an object"))
                                })?;
                            work.push(Frame::Enter {
                                obj: child,
                                depth: depth + 1,
                            });
                        }
                        work[base..].reverse();
                    }

                    "not" => {
                        let inner: Object<'_> =
                            obj.get("child").map_err(as_invalid_input)?.ok_or_else(|| {
                                invalid_input("'not' filter node requires 'child' object")
                            })?;
                        reserve_nodes(&mut reserved_nodes, 1)?;
                        work.push(Frame::BuildNot);
                        work.push(Frame::Enter {
                            obj: inner,
                            depth: depth + 1,
                        });
                    }

                    "cond" => {
                        let col_obj: Object<'_> = obj
                            .get("column")
                            .map_err(as_invalid_input)?
                            .ok_or_else(|| {
                                invalid_input("'cond' filter node requires 'column' object")
                            })?;
                        let pred_obj: Object<'_> =
                            obj.get("pred").map_err(as_invalid_input)?.ok_or_else(|| {
                                invalid_input("'cond' filter node requires 'pred' object")
                            })?;
                        let null_allowed = obj
                            .get::<bool>("nullAllowed")
                            .map_err(as_invalid_input)?
                            .unwrap_or(false);

                        let selector = parse_column_selector(&col_obj, file, virtual_columns)?;
                        let pred = parse_predicate(&pred_obj, &selector, file, virtual_columns)?;
                        let mut cond = ColumnPredicate::new(selector, pred);
                        if null_allowed {
                            cond = cond.or_null();
                        }
                        out.push(FilterExpr::predicate(cond));
                    }

                    other => return Err(invalid_input(format!("Unknown filter op {other:?}"))),
                }
            }
            Frame::BuildNot => {
                let inner = out
                    .pop()
                    .ok_or_else(|| invalid_input("Malformed 'not' filter node"))?;
                out.push(FilterExpr::negate(inner));
            }
            Frame::BuildAnd(n) => {
                let start = out.len() - n;
                let children = out.split_off(start);
                out.push(FilterExpr::all(children));
            }
            Frame::BuildOr(n) => {
                let start = out.len() - n;
                let children = out.split_off(start);
                out.push(FilterExpr::any(children));
            }
        }
    }

    out.pop()
        .ok_or_else(|| invalid_input("Filter expression produced no root node"))
}

fn reserve_nodes(reserved_nodes: &mut usize, count: usize) -> napi::Result<()> {
    if count > MAX_FILTER_NODES.saturating_sub(*reserved_nodes) {
        return Err(invalid_input(format!(
            "Filter expression node count exceeds maximum of {MAX_FILTER_NODES}"
        )));
    }
    *reserved_nodes += count;
    Ok(())
}

pub(crate) fn parse_column_selector(
    obj: &Object<'_>,
    file: &ParquetFile,
    virtual_columns: &[VirtualColumn],
) -> napi::Result<ColumnSelector> {
    let kind: String = obj
        .get("kind")
        .map_err(as_invalid_input)?
        .ok_or_else(|| invalid_input("Column selector is missing 'kind'"))?;

    match kind.as_str() {
        "col" => {
            let name: String = obj
                .get("name")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("Column selector 'col' requires string 'name'"))?;
            Ok(resolve_column_name_or_path(name, file, virtual_columns))
        }

        "name" => {
            let name: String = obj
                .get("name")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("Column selector 'name' requires string 'name'"))?;
            Ok(ColumnSelector::name(name))
        }

        "path" => {
            let path: Vec<String> = obj
                .get("path")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("Column selector 'path' requires string[] 'path'"))?;
            Ok(ColumnSelector::path(path))
        }

        "fieldId" => {
            let id_raw: f64 = obj
                .get("fieldId")
                .map_err(as_invalid_input)?
                .ok_or_else(|| {
                    invalid_input("Column selector 'fieldId' requires integer 'fieldId'")
                })?;
            Ok(ColumnSelector::field_id(parse_i32_number(
                "fieldId", id_raw,
            )?))
        }

        "leaf" => {
            let leaf: f64 = obj
                .get("leaf")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("Column selector 'leaf' requires integer 'leaf'"))?;
            Ok(ColumnSelector::leaf(parse_usize_number("leaf", leaf)?))
        }
        "rowNumber" => Ok(ColumnSelector::RowNumber),
        "rowGroupIndex" => Ok(ColumnSelector::RowGroupIndex),

        other => Err(invalid_input(format!(
            "Unknown column selector kind {other:?}"
        ))),
    }
}

enum ParsedScalar {
    Value(ScalarValue),
    /// Non-midnight JS `Date` bound against a day-granularity `Date32` column.
    /// `floor_day` is `ms.div_euclid(86_400_000)`; the instant lies strictly
    /// between `floor_day` and `floor_day + 1`.
    Date32SubDay {
        floor_day: i64,
    },
    /// Decimal literal with non-zero fractional digits below the column's scale.
    /// The exact value lies strictly between `floor` and `ceil` (big-endian
    /// signed two's-complement bytes, or 33-byte overflow sentinels).
    DecimalSubScale {
        floor: Bytes,
        ceil: Bytes,
    },
}

fn decimal_overflow_sentinel(negative: bool) -> Bytes {
    let mut out = [0u8; 33];
    if negative {
        out[0] = 0xff;
        out[1] = 0x80;
    } else {
        out[0] = 0x00;
        out[1] = 0x7f;
    }
    Bytes::copy_from_slice(&out)
}

fn decimal_type_info(ty: &IrType) -> Option<(usize, i8)> {
    match *ty {
        IrType::Decimal32(_, s) => Some((4, s)),
        IrType::Decimal64(_, s) => Some((8, s)),
        IrType::Decimal128(_, s) => Some((16, s)),
        IrType::Decimal256(_, s) => Some((32, s)),
        _ => None,
    }
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_uuid_str(s: &str) -> napi::Result<[u8; 16]> {
    let raw = s.as_bytes();
    let hex_bytes: [u8; 32] = match raw.len() {
        36 => {
            if raw[8] != b'-' || raw[13] != b'-' || raw[18] != b'-' || raw[23] != b'-' {
                return Err(invalid_input(format!("Invalid UUID filter string {s:?}")));
            }

            let mut buf = [0u8; 32];
            let mut dst = 0usize;
            for (idx, &ch) in raw.iter().enumerate() {
                if idx == 8 || idx == 13 || idx == 18 || idx == 23 {
                    continue;
                }
                buf[dst] = ch;
                dst += 1;
            }
            buf
        }
        32 => {
            let mut buf = [0u8; 32];
            buf.copy_from_slice(raw);
            buf
        }
        _ => return Err(invalid_input(format!("Invalid UUID filter string {s:?}"))),
    };

    let mut out = [0u8; 16];
    for i in 0..16 {
        let hi = hex_nibble(hex_bytes[i * 2])
            .ok_or_else(|| invalid_input(format!("Invalid UUID filter string {s:?}")))?;
        let lo = hex_nibble(hex_bytes[i * 2 + 1])
            .ok_or_else(|| invalid_input(format!("Invalid UUID filter string {s:?}")))?;
        out[i] = (hi << 4) | lo;
    }

    Ok(out)
}

fn add_one_decimal_digits(digits: &str) -> String {
    let mut bytes = digits.as_bytes().to_vec();
    let mut carry = true;

    for b in bytes.iter_mut().rev() {
        if !carry {
            break;
        }
        if *b == b'9' {
            *b = b'0';
        } else {
            *b += 1;
            carry = false;
        }
    }

    if carry {
        bytes.insert(0, b'1');
    }

    // SAFETY: input contains only ASCII digits '0'..='9' and we only write ASCII digits.
    String::from_utf8(bytes).expect("ASCII decimal digits")
}

fn decimal_digits_to_be_signed(digits: &str, trailing_zeros: usize, negative: bool) -> Bytes {
    if digits.is_empty() || digits.bytes().all(|b| b == b'0') {
        return Bytes::copy_from_slice(&[0u8; 32]);
    }
    if digits.len().saturating_add(trailing_zeros) > 78 {
        return decimal_overflow_sentinel(negative);
    }

    let mut limbs = [0u64; 4];
    let mul10_add = |limbs: &mut [u64; 4], add_digit: u64| -> bool {
        let mut carry = u128::from(add_digit);
        for limb in limbs.iter_mut() {
            let prod = u128::from(*limb) * 10u128 + carry;
            *limb = prod as u64;
            carry = prod >> 64;
        }
        carry != 0
    };

    for b in digits.bytes() {
        if mul10_add(&mut limbs, u64::from(b - b'0')) {
            return decimal_overflow_sentinel(negative);
        }
    }

    for _ in 0..trailing_zeros {
        if mul10_add(&mut limbs, 0) {
            return decimal_overflow_sentinel(negative);
        }
    }

    if negative {
        if limbs[3] > 0x8000_0000_0000_0000
            || (limbs[3] == 0x8000_0000_0000_0000 && (limbs[0] | limbs[1] | limbs[2]) != 0)
        {
            return decimal_overflow_sentinel(true);
        }
        let mut carry = 1u128;
        for limb in &mut limbs {
            let sum = u128::from(!*limb) + carry;
            *limb = sum as u64;
            carry = sum >> 64;
        }
    } else if (limbs[3] & 0x8000_0000_0000_0000) != 0 {
        return decimal_overflow_sentinel(false);
    }

    let mut out = [0u8; 32];
    for i in 0..4 {
        let be = limbs[3 - i].to_be_bytes();
        out[i * 8..(i + 1) * 8].copy_from_slice(&be);
    }
    Bytes::copy_from_slice(&out)
}

fn parse_decimal_text_for_filter(raw: &str, scale: i8) -> napi::Result<ParsedScalar> {
    let text = raw.trim();
    if text.is_empty() {
        return Err(invalid_input(format!(
            "Invalid decimal filter value {raw:?}"
        )));
    }

    let bytes = text.as_bytes();
    let mut pos = 0usize;
    let mut negative = false;
    if bytes[pos] == b'+' || bytes[pos] == b'-' {
        negative = bytes[pos] == b'-';
        pos += 1;
    }

    let int_start = pos;
    while pos < bytes.len() && bytes[pos].is_ascii_digit() {
        pos += 1;
    }
    let int_part = &text[int_start..pos];

    let mut frac_part = "";
    if pos < bytes.len() && bytes[pos] == b'.' {
        pos += 1;
        let frac_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        frac_part = &text[frac_start..pos];
    }

    if int_part.is_empty() && frac_part.is_empty() {
        return Err(invalid_input(format!(
            "Invalid decimal filter value {raw:?}"
        )));
    }

    let mut exp: i64 = 0;
    if pos < bytes.len() && (bytes[pos] == b'e' || bytes[pos] == b'E') {
        pos += 1;
        let exp_str = &text[pos..];
        if exp_str.is_empty() {
            return Err(invalid_input(format!(
                "Invalid decimal filter value {raw:?}"
            )));
        }
        exp = exp_str
            .parse::<i64>()
            .map_err(|_| invalid_input(format!("Invalid decimal filter exponent in {raw:?}")))?;
    } else if pos != bytes.len() {
        return Err(invalid_input(format!(
            "Invalid decimal filter value {raw:?}"
        )));
    }

    let mut combined = String::with_capacity(int_part.len() + frac_part.len());
    combined.push_str(int_part);
    combined.push_str(frac_part);

    let Some(first_nz) = combined.bytes().position(|b| b != b'0') else {
        return Ok(ParsedScalar::Value(ScalarValue::Int64(0)));
    };

    let mut end = combined.len();
    while end > first_nz && combined.as_bytes()[end - 1] == b'0' {
        end -= 1;
    }
    let trailing_zeros = combined.len() - end;
    let trimmed = &combined[first_nz..end];

    let shift = exp
        .checked_sub(frac_part.len() as i64)
        .and_then(|v| v.checked_add(trailing_zeros as i64))
        .and_then(|v| v.checked_add(i64::from(scale)))
        .ok_or_else(|| invalid_input(format!("Decimal filter exponent overflow in {raw:?}")))?;

    if shift >= 0 {
        let be = decimal_digits_to_be_signed(trimmed, shift as usize, negative);
        return Ok(ParsedScalar::Value(ScalarValue::Bytes(be)));
    }

    // Strictly non-zero fractional digits remain below the column's scale.
    let drop = shift.unsigned_abs() as usize;
    let q = if drop >= trimmed.len() {
        "0"
    } else {
        &trimmed[..trimmed.len() - drop]
    };
    let q_plus_one = add_one_decimal_digits(q);
    let (floor, ceil) = if negative {
        (
            decimal_digits_to_be_signed(&q_plus_one, 0, true),
            decimal_digits_to_be_signed(q, 0, true),
        )
    } else {
        (
            decimal_digits_to_be_signed(q, 0, false),
            decimal_digits_to_be_signed(&q_plus_one, 0, false),
        )
    };
    Ok(ParsedScalar::DecimalSubScale { floor, ceil })
}

fn parse_predicate(
    obj: &Object<'_>,
    selector: &ColumnSelector,
    file: &ParquetFile,
    virtual_columns: &[VirtualColumn],
) -> napi::Result<ValuePredicate> {
    let kind: String = obj
        .get("kind")
        .map_err(as_invalid_input)?
        .ok_or_else(|| invalid_input("Predicate object is missing 'kind'"))?;

    match kind.as_str() {
        "isNull" => Ok(ValuePredicate::IsNull),
        "isNotNull" => Ok(ValuePredicate::IsNotNull),

        "eq" | "ne" | "range" | "in" | "notIn" => {
            let target_ty = file
                .filter_value_type(selector, virtual_columns)
                .map_err(to_napi_error)?;
            let target_ty = &target_ty;

            match kind.as_str() {
                "eq" | "ne" => {
                    let val = required_unknown(obj, "value")?;
                    let scalar = match parse_scalar(val, target_ty)? {
                        ParsedScalar::Value(v) => v,
                        ParsedScalar::Date32SubDay { .. } => {
                            ScalarValue::Int64(IMPOSSIBLE_DATE32_DAY)
                        }
                        ParsedScalar::DecimalSubScale { .. } => {
                            ScalarValue::Bytes(decimal_overflow_sentinel(false))
                        }
                    };

                    Ok(if kind == "eq" {
                        ValuePredicate::Eq(scalar)
                    } else {
                        ValuePredicate::NotEq(scalar)
                    })
                }

                "range" => Ok(ValuePredicate::Range {
                    lower: parse_range_bound(obj, "lower", target_ty, true)?,
                    upper: parse_range_bound(obj, "upper", target_ty, false)?,
                }),

                "in" | "notIn" => {
                    let arr: Array<'_> =
                        obj.get("values")
                            .map_err(as_invalid_input)?
                            .ok_or_else(|| {
                                invalid_input("Predicate 'in'/'notIn' requires 'values' array")
                            })?;

                    let mut vals = Vec::with_capacity(arr.len() as usize);
                    for i in 0..arr.len() {
                        let item: Unknown<'_> =
                            arr.get(i).map_err(as_invalid_input)?.ok_or_else(|| {
                                invalid_input("Missing element in 'in'/'notIn' values array")
                            })?;
                        match parse_scalar(item, target_ty)? {
                            ParsedScalar::Value(v) => vals.push(v),
                            // A non-midnight Date or sub-scale decimal can never equal any column value.
                            ParsedScalar::Date32SubDay { .. }
                            | ParsedScalar::DecimalSubScale { .. } => {}
                        }
                    }

                    let arc: std::sync::Arc<[ScalarValue]> = vals.into();
                    Ok(if kind == "in" {
                        ValuePredicate::In(arc)
                    } else {
                        ValuePredicate::NotIn(arc)
                    })
                }
                _ => unreachable!(),
            }
        }

        "startsWith" => Ok(ValuePredicate::StartsWith(parse_bytes_arg(obj, "value")?)),
        "endsWith" => Ok(ValuePredicate::EndsWith(parse_bytes_arg(obj, "value")?)),
        "contains" => Ok(ValuePredicate::Contains(parse_bytes_arg(obj, "value")?)),
        "notContains" => Ok(ValuePredicate::NotContains(parse_bytes_arg(obj, "value")?)),

        "like" | "notLike" => {
            let pattern = parse_bytes_arg(obj, "pattern")?;
            let escape = match obj.get::<String>("escape").map_err(as_invalid_input)? {
                Some(s) => {
                    let bytes = s.as_bytes();
                    if bytes.len() != 1 {
                        return Err(invalid_input("LIKE escape must be a single-byte character"));
                    }
                    Some(bytes[0])
                }
                None => None,
            };

            Ok(ValuePredicate::Like {
                pattern,
                escape,
                negated: kind == "notLike",
            })
        }

        "bboxIntersects" => {
            let bbox_obj: Object<'_> =
                obj.get("bbox").map_err(as_invalid_input)?.ok_or_else(|| {
                    invalid_input("Predicate 'bboxIntersects' requires 'bbox' object")
                })?;
            Ok(ValuePredicate::BboxIntersects(parse_bounding_box(
                &bbox_obj,
            )?))
        }
        other => Err(invalid_input(format!("Unknown predicate kind {other:?}"))),
    }
}

fn parse_bounding_box(obj: &Object<'_>) -> napi::Result<BoundingBox> {
    let req = |key: &str| -> napi::Result<f64> {
        obj.get::<f64>(key)
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input(format!("BoundingBox requires numeric '{key}'")))
    };

    let mut bbox = BoundingBox::new(req("xmin")?, req("xmax")?, req("ymin")?, req("ymax")?);

    let zmin = obj.get::<f64>("zmin").map_err(as_invalid_input)?;
    let zmax = obj.get::<f64>("zmax").map_err(as_invalid_input)?;
    match (zmin, zmax) {
        (Some(lo), Some(hi)) => bbox = bbox.with_z_range(lo, hi),
        (None, None) => {}
        _ => {
            return Err(invalid_input(
                "BoundingBox requires both 'zmin' and 'zmax' when specifying a Z range",
            ));
        }
    }

    let mmin = obj.get::<f64>("mmin").map_err(as_invalid_input)?;
    let mmax = obj.get::<f64>("mmax").map_err(as_invalid_input)?;
    match (mmin, mmax) {
        (Some(lo), Some(hi)) => bbox = bbox.with_m_range(lo, hi),
        (None, None) => {}
        _ => {
            return Err(invalid_input(
                "BoundingBox requires both 'mmin' and 'mmax' when specifying an M range",
            ));
        }
    }

    Ok(bbox)
}

fn parse_range_bound(
    obj: &Object<'_>,
    key: &str,
    target_ty: &IrType,
    is_lower: bool,
) -> napi::Result<Option<(ScalarValue, bool)>> {
    let Some(bound_obj) = obj.get::<Object<'_>>(key).map_err(as_invalid_input)? else {
        return Ok(None);
    };

    let val = required_unknown(&bound_obj, "value")?;
    let inc = bound_obj
        .get::<bool>("inclusive")
        .map_err(as_invalid_input)?
        .unwrap_or(true);

    let parsed = match parse_scalar(val, target_ty)? {
        ParsedScalar::Value(v) => (v, inc),
        ParsedScalar::Date32SubDay { floor_day } => {
            // For a lower bound, `d >= floor_day + frac` (or `>`) holds iff `d >= floor_day + 1`.
            // For an upper bound, `d <= floor_day + frac` (or `<`) holds iff `d <= floor_day`.
            let day = if is_lower {
                floor_day.saturating_add(1)
            } else {
                floor_day
            };
            (ScalarValue::Int64(day), true)
        }
        ParsedScalar::DecimalSubScale { floor, ceil } => {
            // Since `floor < v < ceil`, both `x >= v` and `x > v` hold iff `x >= ceil`,
            // and both `x <= v` and `x < v` hold iff `x <= floor`.
            let bound = if is_lower { ceil } else { floor };
            (ScalarValue::Bytes(bound), true)
        }
    };
    Ok(Some(parsed))
}

fn required_unknown<'env>(obj: &Object<'env>, key: &str) -> napi::Result<Unknown<'env>> {
    obj.get::<Unknown<'env>>(key)
        .map_err(as_invalid_input)?
        .ok_or_else(|| invalid_input(format!("Predicate is missing required property {key:?}")))
}

fn parse_bytes_arg(obj: &Object<'_>, key: &str) -> napi::Result<Bytes> {
    let val = required_unknown(obj, key)?;
    match val.get_type().map_err(as_invalid_input)? {
        ValueType::String => {
            let s = val
                .coerce_to_string()
                .map_err(as_invalid_input)?
                .into_utf8()
                .map_err(as_invalid_input)?;
            Ok(Bytes::copy_from_slice(s.as_slice()))
        }
        ValueType::Object => {
            let typed = Uint8ArraySlice::from_unknown(val).map_err(as_invalid_input)?;
            Ok(Bytes::copy_from_slice(typed.as_ref()))
        }
        other => Err(invalid_input(format!(
            "Expected string or Uint8Array for {key:?}, got {other:?}"
        ))),
    }
}

fn bigint_to_be_i256_bytes(bi: &BigInt) -> Option<[u8; 32]> {
    if bi.words.len() > 4 {
        return None;
    }

    let mut limbs = [0u64; 4];
    for (dst, &src) in limbs.iter_mut().zip(bi.words.iter()) {
        *dst = src;
    }

    if bi.sign_bit {
        // Negative magnitude must be <= 2^255 (i.e. top limb <= 0x8000... with lower limbs 0 if equal).
        if limbs[3] > 0x8000_0000_0000_0000
            || (limbs[3] == 0x8000_0000_0000_0000 && (limbs[0] | limbs[1] | limbs[2]) != 0)
        {
            return None;
        }
        // Two's complement negation across 4 little-endian u64 limbs.
        let mut carry = 1u128;
        for limb in &mut limbs {
            let sum = u128::from(!*limb) + carry;
            *limb = sum as u64;
            carry = sum >> 64;
        }
    } else if (limbs[3] & 0x8000_0000_0000_0000) != 0 {
        return None;
    }

    let mut out = [0u8; 32];
    for i in 0..4 {
        let be = limbs[3 - i].to_be_bytes();
        out[i * 8..(i + 1) * 8].copy_from_slice(&be);
    }
    Some(out)
}

fn parse_scalar(val: Unknown<'_>, target_ty: &IrType) -> napi::Result<ParsedScalar> {
    match val.get_type().map_err(as_invalid_input)? {
        ValueType::Boolean => {
            let b = bool::from_unknown(val).map_err(as_invalid_input)?;
            Ok(ParsedScalar::Value(ScalarValue::Bool(b)))
        }
        ValueType::Number => {
            let n = f64::from_unknown(val).map_err(as_invalid_input)?;
            if let Some((_, scale)) = decimal_type_info(target_ty) {
                if !n.is_finite() {
                    return Err(invalid_input(format!(
                        "Decimal filter number must be finite (got {n})"
                    )));
                }

                // Use the JS engine's ECMAScript Number::toString() so decimal
                // number filters pick the exact same shortest decimal text as
                // the JS writer (which also uses val.toString()).
                let js_str = val
                    .coerce_to_string()
                    .map_err(as_invalid_input)?
                    .into_utf8()
                    .map_err(as_invalid_input)?;
                let text = js_str.as_str().map_err(as_invalid_input)?;
                return parse_decimal_text_for_filter(text, scale);
            }

            if let IrType::Timestamp(_, tz) = target_ty {
                if !n.is_finite()
                    || n.fract() != 0.0
                    || !(-MAX_SAFE_INTEGER..=MAX_SAFE_INTEGER).contains(&n)
                {
                    return Err(invalid_input(format!(
                        "Timestamp filter number must be a safe integer of Unix milliseconds (got {n}); pass a bigint for raw unit counts"
                    )));
                }
                return Ok(ParsedScalar::Value(ScalarValue::TimestampNanos {
                    nanos: i128::from(n as i64) * 1_000_000,
                    utc: tz.as_deref().is_some_and(|s| !s.is_empty()),
                }));
            }

            if matches!(
                target_ty,
                IrType::Float16 | IrType::Float32 | IrType::Float64
            ) {
                return Ok(ParsedScalar::Value(ScalarValue::Float64(n)));
            }

            if n.is_finite()
                && n.fract() == 0.0
                && (-MAX_SAFE_INTEGER..=MAX_SAFE_INTEGER).contains(&n)
            {
                Ok(ParsedScalar::Value(ScalarValue::Int64(n as i64)))
            } else {
                Ok(ParsedScalar::Value(ScalarValue::Float64(n)))
            }
        }

        ValueType::BigInt => {
            let bi = BigInt::from_unknown(val).map_err(as_invalid_input)?;
            let (v, lossless) = bi.get_i128();
            if lossless {
                if let Ok(i) = i64::try_from(v) {
                    return Ok(ParsedScalar::Value(ScalarValue::Int64(i)));
                }
                return Ok(ParsedScalar::Value(ScalarValue::Int128(v)));
            }

            if decimal_type_info(target_ty).is_some() {
                if let Some(be) = bigint_to_be_i256_bytes(&bi) {
                    return Ok(ParsedScalar::Value(ScalarValue::Bytes(
                        Bytes::copy_from_slice(&be),
                    )));
                }
                return Ok(ParsedScalar::Value(ScalarValue::Bytes(
                    decimal_overflow_sentinel(bi.sign_bit),
                )));
            }

            Err(invalid_input(
                "Filter BigInt literal exceeds supported signed integer range",
            ))
        }

        ValueType::String => {
            let s = val
                .coerce_to_string()
                .map_err(as_invalid_input)?
                .into_utf8()
                .map_err(as_invalid_input)?;

            if matches!(target_ty, IrType::Uuid) {
                let text = s.as_str().map_err(as_invalid_input)?;
                let uuid_bytes = parse_uuid_str(text)?;
                return Ok(ParsedScalar::Value(ScalarValue::Bytes(
                    Bytes::copy_from_slice(&uuid_bytes),
                )));
            }

            if let Some((_, scale)) = decimal_type_info(target_ty) {
                let text = s.as_str().map_err(as_invalid_input)?;
                return parse_decimal_text_for_filter(text, scale);
            }
            Ok(ParsedScalar::Value(ScalarValue::Bytes(
                Bytes::copy_from_slice(s.as_slice()),
            )))
        }

        ValueType::Object => {
            if let Ok(typed) = Uint8ArraySlice::from_unknown(val) {
                let raw = typed.as_ref();
                if matches!(target_ty, IrType::Uuid) && raw.len() != 16 {
                    return Err(invalid_input(format!(
                        "UUID filter Uint8Array must be 16 bytes (got {})",
                        raw.len()
                    )));
                }

                if let Some((width, _)) = decimal_type_info(target_ty) {
                    if raw.len() != width {
                        return Err(invalid_input(format!(
                            "Decimal filter Uint8Array must be {width} little-endian bytes (got {})",
                            raw.len()
                        )));
                    }

                    let mut be = vec![0u8; width];
                    for (dst, &src) in be.iter_mut().zip(raw.iter().rev()) {
                        *dst = src;
                    }
                    return Ok(ParsedScalar::Value(ScalarValue::Bytes(Bytes::from(be))));
                }

                return Ok(ParsedScalar::Value(ScalarValue::Bytes(
                    Bytes::copy_from_slice(raw),
                )));
            }

            let obj = Object::from_unknown(val).map_err(as_invalid_input)?;
            if let Some(tag) = obj
                .get::<String>("__par1Scalar")
                .map_err(as_invalid_input)?
            {
                return parse_tagged_scalar(&tag, &obj, target_ty);
            }
            Err(invalid_input(
                "Unsupported object scalar in filter predicate (expected boolean, number, bigint, string, Uint8Array, or Date)",
            ))
        }
        other => Err(invalid_input(format!(
            "Unsupported filter scalar value type: {other:?}"
        ))),
    }
}

fn parse_tagged_scalar(
    tag: &str,
    obj: &Object<'_>,
    target_ty: &IrType,
) -> napi::Result<ParsedScalar> {
    match tag {
        "date" => {
            let ms_f64: f64 = obj
                .get("ms")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("Date scalar is missing numeric 'ms'"))?;
            if !ms_f64.is_finite() {
                return Err(invalid_input("Invalid Date (NaN) in filter predicate"));
            }

            let ms = ms_f64.trunc() as i64;
            match target_ty {
                IrType::Date32 => {
                    let day = ms.div_euclid(MILLIS_PER_DAY);
                    if ms.rem_euclid(MILLIS_PER_DAY) == 0 {
                        Ok(ParsedScalar::Value(ScalarValue::Int64(day)))
                    } else {
                        Ok(ParsedScalar::Date32SubDay { floor_day: day })
                    }
                }
                IrType::Date64 => Ok(ParsedScalar::Value(ScalarValue::Int64(ms))),
                IrType::Timestamp(_, tz) => Ok(ParsedScalar::Value(ScalarValue::TimestampNanos {
                    nanos: i128::from(ms) * 1_000_000,
                    utc: tz.as_deref().is_some_and(|s| !s.is_empty()),
                })),
                _ => Ok(ParsedScalar::Value(ScalarValue::TimestampNanos {
                    nanos: i128::from(ms) * 1_000_000,
                    utc: true,
                })),
            }
        }
        other => Err(invalid_input(format!(
            "Unknown tagged scalar kind {other:?}"
        ))),
    }
}
