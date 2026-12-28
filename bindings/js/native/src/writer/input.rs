use std::ffi::c_char;
use std::sync::Arc;

use napi::bindgen_prelude::{Array, Either, Null, Object, Uint8ArraySlice};
use napi::sys::{self, Status as SysStatus, ValueType as SysValueType};
use napi::{Env, JsValue};
use par1_bridge::ir::BitSlice;
use par1_bridge::ir::buffer::{InitBuf, IrBuf, RawBuf};
use par1_bridge::ir::schema::{BinaryLayout, DictKey, IrSchema, IrType, fixed_layout_of};
use par1_bridge::schema::parse_dict_key;
use par1_bridge::writer::{ColumnInput, InputKind, WriteLeaf, shred_column_into};

use crate::error::{as_invalid_input, invalid_input, to_napi_error};
use crate::schema::{parse_ir_type, parse_u32_number, parse_usize_number};

fn check_napi_status(status: sys::napi_status, msg: impl FnOnce() -> String) -> napi::Result<()> {
    if status == SysStatus::napi_ok {
        Ok(())
    } else if status == SysStatus::napi_pending_exception {
        Err(napi::Error::from_status(napi::Status::PendingException))
    } else {
        Err(invalid_input(msg()))
    }
}

enum OffsetBuilder {
    I32(Vec<i32>),
    I64(Vec<i64>),
}

impl OffsetBuilder {
    fn with_capacity(len: usize, is_64: bool) -> napi::Result<Self> {
        let cap = len
            .checked_add(1)
            .ok_or_else(|| invalid_input("String column length overflow"))?;

        if is_64 {
            let mut v = Vec::new();
            v.try_reserve_exact(cap)
                .map_err(|_| invalid_input("Failed to allocate 64-bit string offsets"))?;
            v.push(0_i64);
            Ok(Self::I64(v))
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(cap)
                .map_err(|_| invalid_input("Failed to allocate 32-bit string offsets"))?;
            v.push(0_i32);
            Ok(Self::I32(v))
        }
    }

    #[inline]
    fn push(&mut self, offset: usize) -> napi::Result<()> {
        match self {
            Self::I32(v) => {
                let off = i32::try_from(offset).map_err(|_| {
                    invalid_input("UTF-8 column exceeds 32-bit offset limit (2 GiB); use largeUtf8")
                })?;
                v.push(off);
            }
            Self::I64(v) => {
                let off = i64::try_from(offset)
                    .map_err(|_| invalid_input("UTF-8 column exceeds 64-bit offset limit"))?;
                v.push(off);
            }
        }
        Ok(())
    }

    fn into_raw(self) -> RawBuf {
        match self {
            Self::I32(v) => IrBuf::from_vec(v).into_raw(),
            Self::I64(v) => IrBuf::from_vec(v).into_raw(),
        }
    }
}

enum JsStringElem {
    NullOrUndefined,
    String(sys::napi_value),
    Other,
}

/// Reads element `row` from a JS array or Proxy-wrapped array and classifies
/// its runtime type, propagating any pending JS exception cleanly.
fn read_js_string_elem(
    raw_env: sys::napi_env,
    raw_arr: sys::napi_value,
    row: usize,
) -> napi::Result<JsStringElem> {
    let mut elem: sys::napi_value = std::ptr::null_mut();
    // SAFETY: `raw_env` is a live N-API environment on the JS thread and
    // `raw_arr` is a valid JS object; `napi_get_element` is memory-safe for
    // any `u32` index even if a getter/Proxy mutates the array length.
    let status = unsafe { sys::napi_get_element(raw_env, raw_arr, row as u32, &mut elem) };
    check_napi_status(status, || {
        format!("Failed to read string array element at row {row}")
    })?;

    let mut val_type: sys::napi_valuetype = SysValueType::napi_undefined;
    // SAFETY: `elem` is a valid `napi_value` returned by `napi_get_element`.
    let status = unsafe { sys::napi_typeof(raw_env, elem, &mut val_type) };
    check_napi_status(status, || {
        format!("Failed to inspect type of string array element at row {row}")
    })?;

    Ok(match val_type {
        SysValueType::napi_string => JsStringElem::String(elem),
        SysValueType::napi_null | SysValueType::napi_undefined => JsStringElem::NullOrUndefined,
        _ => JsStringElem::Other,
    })
}

/// Encodes `js_str` directly into `data`'s spare capacity via
/// `napi_get_value_string_utf8`, falling back to an exact-size retry only when
/// the string approaches or exceeds the initial spare window.
fn append_js_string_utf8(
    raw_env: sys::napi_env,
    js_str: sys::napi_value,
    data: &mut Vec<u8>,
    is_64: bool,
    row: usize,
) -> napi::Result<()> {
    const MIN_SPARE: usize = 256;

    fn write_into_spare(
        raw_env: sys::napi_env,
        js_str: sys::napi_value,
        data: &mut Vec<u8>,
        max_buf: usize,
        row: usize,
    ) -> napi::Result<usize> {
        let spare = data.spare_capacity_mut();
        let buf_len = spare.len().min(max_buf).min(i32::MAX as usize);
        let mut written: usize = 0;
        // SAFETY: `js_str` is a verified `napi_string`, and `spare.as_mut_ptr()`
        // points to `buf_len` writable bytes inside `data`'s allocation.
        let status = unsafe {
            sys::napi_get_value_string_utf8(
                raw_env,
                js_str,
                spare.as_mut_ptr().cast::<c_char>(),
                buf_len,
                &mut written,
            )
        };
        check_napi_status(status, || {
            format!("Failed to encode UTF-8 string at row {row}")
        })?;
        Ok(written)
    }

    data.try_reserve(MIN_SPARE)
        .map_err(|_| invalid_input("Failed to reserve UTF-8 string buffer"))?;
    let avail = data.spare_capacity_mut().len().min(i32::MAX as usize);
    let mut written = write_into_spare(raw_env, js_str, data, avail, row)?;

    // A single UTF-8 scalar takes at most 4 bytes plus 1 trailing NUL byte.
    // Query exact byte length if fewer than 5 spare bytes remain after `written`.
    if written.saturating_add(5) >= avail {
        let mut exact_len: usize = 0;
        // SAFETY: passing null buffer with size 0 queries the exact UTF-8 byte length.
        let status = unsafe {
            sys::napi_get_value_string_utf8(
                raw_env,
                js_str,
                std::ptr::null_mut(),
                0,
                &mut exact_len,
            )
        };
        check_napi_status(status, || {
            format!("Failed to measure UTF-8 string length at row {row}")
        })?;

        if !is_64 && data.len().saturating_add(exact_len) > i32::MAX as usize {
            return Err(invalid_input(
                "UTF-8 column exceeds 32-bit offset limit (2 GiB); use largeUtf8",
            ));
        }
        if exact_len > written {
            let needed = exact_len
                .checked_add(1)
                .ok_or_else(|| invalid_input("UTF-8 string byte length overflow"))?;
            data.try_reserve(needed)
                .map_err(|_| invalid_input("Failed to allocate UTF-8 string buffer"))?;
            written = write_into_spare(raw_env, js_str, data, needed, row)?;
        }
    }

    let new_len = data
        .len()
        .checked_add(written)
        .filter(|&n| n <= data.capacity())
        .ok_or_else(|| invalid_input("UTF-8 string buffer length overflow"))?;
    // SAFETY: `napi_get_value_string_utf8` initialized `[data.len()..new_len]`
    // within `data.capacity()`.
    unsafe {
        data.set_len(new_len);
    }
    Ok(())
}

fn read_array_like_length(raw_env: sys::napi_env, obj: &Object<'_>) -> napi::Result<usize> {
    let mut len_u32: u32 = 0;
    // SAFETY: `raw_env` and `obj.raw()` are valid on the JS thread; if `obj` is a
    // Proxy-wrapped array, `napi_get_array_length` returns `napi_array_expected`
    // and we fall back to reading the JS `length` property.
    let status = unsafe { sys::napi_get_array_length(raw_env, obj.raw(), &mut len_u32) };
    if status == SysStatus::napi_ok {
        return Ok(len_u32 as usize);
    }
    if status == SysStatus::napi_pending_exception {
        return Err(napi::Error::from_status(napi::Status::PendingException));
    }

    let len_f64: f64 = obj
        .get("length")
        .map_err(as_invalid_input)?
        .ok_or_else(|| invalid_input("String column array missing integer 'length'"))?;
    parse_usize_number("strings.length", len_f64)
}

enum NodeKind {
    Null,
    Bool {
        values: usize,
    },
    Fixed {
        width: u32,
        align_log2: u8,
        data: usize,
    },
    Bytes32 {
        offsets: usize,
        values: usize,
    },
    Bytes64 {
        offsets: usize,
        values: usize,
    },
    Dict {
        key: DictKey,
        keys: usize,
        keys_len: usize,
        values_node: usize,
    },
    FixedList {
        size: u32,
        child_node: usize,
    },
    List32 {
        offsets: usize,
        child_node: usize,
    },
    List64 {
        offsets: usize,
        child_node: usize,
    },
    ListView32 {
        offsets: usize,
        sizes: usize,
        child_node: usize,
    },
    ListView64 {
        offsets: usize,
        sizes: usize,
        child_node: usize,
    },
    Struct {
        children: Vec<usize>,
    },
}

struct NodeData {
    len: usize,
    validity: Option<usize>,
    leaf_ty: IrType,
    kind: NodeKind,
}

enum ArenaBuf<'env> {
    /// Transient buffer (container validity, list-view offsets/sizes, non-32-bit
    /// dict keys) borrowed directly from JS without copying on the main thread.
    Borrowed(Uint8ArraySlice<'env>),
    /// Owned aligned `RawBuf` that can be retained by `WriteLeaf` across libuv
    /// worker threads with pointer identity between `bytes()` and `to_raw_buf()`.
    Owned(RawBuf),
}

impl ArenaBuf<'_> {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(slice) => slice.as_ref(),
            Self::Owned(raw) => raw.as_bytes(),
        }
    }

    #[inline]
    fn to_raw_buf(&self) -> RawBuf {
        match self {
            Self::Owned(raw) => raw.clone(),
            Self::Borrowed(slice) => {
                let bytes = slice.as_ref();
                if bytes.is_empty() {
                    RawBuf::empty()
                } else {
                    RawBuf::from_vec(bytes.to_vec())
                }
            }
        }
    }
}

fn unwrap_dict_type(mut ty: &IrType) -> &IrType {
    while let IrType::Dict { value, .. } = ty {
        ty = value.as_ref();
    }
    ty
}

fn copy_aligned_raw(bytes: &[u8], align: usize) -> napi::Result<RawBuf> {
    if bytes.is_empty() {
        return Ok(RawBuf::empty());
    }
    if align <= 1 {
        return Ok(RawBuf::from_vec(bytes.to_vec()));
    }

    let mut init = InitBuf::try_with_capacity_aligned(bytes.len(), align).map_err(to_napi_error)?;
    init.extend_from_slice(bytes).map_err(to_napi_error)?;
    Ok(init.into_raw_buf())
}

fn init_valid_prefix(len: usize, valid_prefix: usize) -> Vec<u8> {
    let mut bm = vec![0u8; len.div_ceil(8)];
    let full_bytes = valid_prefix / 8;
    bm[..full_bytes].fill(0xff);
    let rem = valid_prefix % 8;
    if rem != 0 {
        bm[full_bytes] = (1u8 << rem) - 1;
    }
    bm
}

struct JsStringIngest<'a> {
    column_name: &'a str,
    start: usize,
    row_offset: usize,
    len: usize,
    is_64: bool,
    explicit_validity: Option<&'a [u8]>,
    infer_nulls: bool,
}

/// Reads a JS `Array<string | null | undefined>` (including Proxy-wrapped
/// arrays) directly into owned contiguous UTF-8 data and offset buffers via
/// `napi_get_value_string_utf8`, avoiding an intermediate JS `Buffer`
/// allocation and a second full-buffer copy into Rust.
fn ingest_js_strings(
    env: Env,
    strings: &Object<'_>,
    spec: JsStringIngest<'_>,
) -> napi::Result<(RawBuf, RawBuf, Option<RawBuf>)> {
    let JsStringIngest {
        column_name,
        start,
        row_offset,
        len,
        is_64,
        explicit_validity,
        infer_nulls,
    } = spec;
    let raw_env = env.raw();
    let arr_len = read_array_like_length(raw_env, strings)?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| invalid_input("String array slice range overflow"))?;
    if end > arr_len {
        return Err(invalid_input(format!(
            "String array slice {start}..{end} exceeds array length ({arr_len})"
        )));
    }

    let mut offsets = OffsetBuilder::with_capacity(len, is_64)?;
    if len == 0 {
        return Ok((offsets.into_raw(), RawBuf::empty(), None));
    }
    if end > u32::MAX as usize {
        return Err(invalid_input("String array end index exceeds u32::MAX"));
    }

    let raw_arr = strings.raw();
    let mut data = Vec::<u8>::new();
    data.try_reserve(len.saturating_mul(16).min(1 << 20))
        .map_err(|_| invalid_input("Failed to allocate UTF-8 string buffer"))?;
    let mut inferred_validity: Option<Vec<u8>> = None;

    for i in 0..len {
        let elem_idx = start + i;
        let display_row = row_offset + i;
        let is_valid = match explicit_validity {
            Some(bm) => ((bm[i >> 3] >> (i & 7)) & 1) != 0,
            None => true,
        };
        if !is_valid {
            offsets.push(data.len())?;
            continue;
        }

        match read_js_string_elem(raw_env, raw_arr, elem_idx)? {
            JsStringElem::NullOrUndefined if infer_nulls => {
                let _ = inferred_validity.get_or_insert_with(|| init_valid_prefix(len, i));
                offsets.push(data.len())?;
            }
            JsStringElem::String(js_str) => {
                if let Some(bm) = inferred_validity.as_mut() {
                    bm[i >> 3] |= 1u8 << (i & 7);
                }
                append_js_string_utf8(raw_env, js_str, &mut data, is_64, display_row)?;
                offsets.push(data.len())?;
            }
            JsStringElem::NullOrUndefined | JsStringElem::Other => {
                return Err(invalid_input(format!(
                    "Column '{column_name}': Expected string at row {display_row}"
                )));
            }
        }
    }

    let values = RawBuf::from_vec(data);
    let validity = inferred_validity.map(RawBuf::from_vec);
    Ok((offsets.into_raw(), values, validity))
}

struct InputArena<'a, 'env> {
    column_name: &'a str,
    nodes: Vec<NodeData>,
    bufs: Vec<ArenaBuf<'env>>,
}

impl<'a, 'env> InputArena<'a, 'env> {
    fn new(column_name: &'a str) -> Self {
        Self {
            column_name,
            nodes: Vec::new(),
            bufs: Vec::new(),
        }
    }

    fn push_borrowed(&mut self, slice: Uint8ArraySlice<'env>) -> usize {
        let idx = self.bufs.len();
        self.bufs.push(ArenaBuf::Borrowed(slice));
        idx
    }

    fn push_owned(&mut self, raw: RawBuf) -> usize {
        let idx = self.bufs.len();
        self.bufs.push(ArenaBuf::Owned(raw));
        idx
    }

    fn push_node(&mut self, node: NodeData) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(node);
        idx
    }

    fn parse_validity(
        &mut self,
        obj: &Object<'env>,
        len: usize,
        borrowed_only: bool,
    ) -> napi::Result<Option<usize>> {
        match obj
            .get::<Either<Uint8ArraySlice<'env>, Null>>("validity")
            .map_err(as_invalid_input)?
        {
            Some(Either::A(slice)) => {
                let min_bytes = len.div_ceil(8);
                if slice.as_ref().len() < min_bytes {
                    return Err(invalid_input(format!(
                        "Validity bitmap too short: expected at least {min_bytes} bytes for {len} rows, got {}",
                        slice.as_ref().len()
                    )));
                }

                let idx = if borrowed_only {
                    self.push_borrowed(slice)
                } else {
                    let raw = copy_aligned_raw(slice.as_ref(), 1)?;
                    self.push_owned(raw)
                };
                Ok(Some(idx))
            }
            Some(Either::B(_)) | None => Ok(None),
        }
    }

    fn req_slice(&self, obj: &Object<'env>, key: &str) -> napi::Result<Uint8ArraySlice<'env>> {
        obj.get(key)
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input(format!("Column payload missing Uint8Array {key:?}")))
    }

    fn parse_node(
        &mut self,
        env: Env,
        obj: &Object<'env>,
        expected_ty: &IrType,
        depth: usize,
    ) -> napi::Result<usize> {
        if depth >= par1_bridge::ir::schema::MAX_TYPE_DEPTH {
            return Err(invalid_input(format!(
                "Write column nesting depth exceeds maximum of {}",
                par1_bridge::ir::schema::MAX_TYPE_DEPTH
            )));
        }

        let kind: String = obj
            .get("kind")
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input("Write column payload missing string 'kind'"))?;
        let len_f64: f64 = obj
            .get("length")
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input("Write column payload missing integer 'length'"))?;
        let len = parse_usize_number("column.length", len_f64)?;

        let is_container = matches!(
            kind.as_str(),
            "fixedSizeList" | "list32" | "list64" | "listView32" | "listView64" | "struct"
        );
        // Container validity bitmaps are only read transiently during level calculation.
        let mut validity = self.parse_validity(obj, len, is_container)?;

        // Unwrap dictionary layers when JS supplies flat values.
        let target_logical = if kind == "dictionary" {
            expected_ty
        } else {
            unwrap_dict_type(expected_ty)
        };

        let (leaf_ty, node_kind) = match kind.as_str() {
            "null" => (IrType::Null, NodeKind::Null),

            "boolean" => {
                let slice = self.req_slice(obj, "values")?;
                let min_bytes = len.div_ceil(8);
                if slice.as_ref().len() < min_bytes {
                    return Err(invalid_input(format!(
                        "Boolean values bitmap too short: expected at least {min_bytes} bytes for {len} rows, got {}",
                        slice.as_ref().len()
                    )));
                }

                let values = self.push_owned(copy_aligned_raw(slice.as_ref(), 1)?);
                (IrType::Boolean, NodeKind::Bool { values })
            }

            "fixed" => {
                let Some((width, align_log2)) = fixed_layout_of(target_logical) else {
                    return Err(invalid_input(format!(
                        "Fixed column payload is incompatible with schema type {target_logical}"
                    )));
                };

                let slice = self.req_slice(obj, "data")?;
                let expected_bytes = len
                    .checked_mul(width as usize)
                    .ok_or_else(|| invalid_input("Fixed column byte length overflow"))?;
                if slice.as_ref().len() != expected_bytes {
                    return Err(invalid_input(format!(
                        "Fixed column buffer byte length mismatch: expected {expected_bytes} bytes for {len} values of width {width}, got {}",
                        slice.as_ref().len()
                    )));
                }

                let align = 1usize << align_log2;
                let data = self.push_owned(copy_aligned_raw(slice.as_ref(), align)?);
                (
                    target_logical.clone(),
                    NodeKind::Fixed {
                        width,
                        align_log2,
                        data,
                    },
                )
            }

            "jsStrings32" | "jsStrings64" => {
                let is_64 = kind == "jsStrings64";
                let schema_is_utf8 = matches!(
                    target_logical,
                    IrType::Utf8 | IrType::LargeUtf8 | IrType::Utf8View
                );
                if !schema_is_utf8 {
                    return Err(invalid_input(format!(
                        "{kind} payload is incompatible with schema type {target_logical}"
                    )));
                }

                let strings_arr: Object<'env> = obj
                    .get("strings")
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| {
                        invalid_input(format!("{kind} payload missing 'strings' array"))
                    })?;
                let start = match obj.get::<f64>("start").map_err(as_invalid_input)? {
                    Some(v) => parse_usize_number("strings.start", v)?,
                    None => 0,
                };
                let row_offset = match obj.get::<f64>("rowOffset").map_err(as_invalid_input)? {
                    Some(v) => parse_usize_number("strings.rowOffset", v)?,
                    None => start,
                };
                let explicit_slice = validity.map(|idx| self.bufs[idx].as_bytes());
                let infer_nulls = obj
                    .get::<bool>("inferNulls")
                    .map_err(as_invalid_input)?
                    .unwrap_or(explicit_slice.is_none());

                let (off_raw, val_raw, inferred_val) = ingest_js_strings(
                    env,
                    &strings_arr,
                    JsStringIngest {
                        column_name: self.column_name,
                        start,
                        row_offset,
                        len,
                        is_64,
                        explicit_validity: explicit_slice,
                        infer_nulls,
                    },
                )?;
                if let Some(inferred) = inferred_val {
                    validity = Some(self.push_owned(inferred));
                }

                let offsets = self.push_owned(off_raw);
                let values = self.push_owned(val_raw);
                if is_64 {
                    (IrType::LargeUtf8, NodeKind::Bytes64 { offsets, values })
                } else {
                    (IrType::Utf8, NodeKind::Bytes32 { offsets, values })
                }
            }

            "bytes32" | "bytes64" => {
                let is_64 = kind == "bytes64";
                let elem_bytes = if is_64 { 8usize } else { 4usize };
                let schema_is_utf8 = matches!(
                    target_logical,
                    IrType::Utf8 | IrType::LargeUtf8 | IrType::Utf8View
                );
                let schema_is_binary = matches!(
                    target_logical,
                    IrType::Binary
                        | IrType::LargeBinary
                        | IrType::BinaryView
                        | IrType::Geometry(_, _)
                        | IrType::Geography(_, _)
                );
                if !schema_is_utf8 && !schema_is_binary {
                    return Err(invalid_input(format!(
                        "{kind} payload is incompatible with schema type {target_logical}"
                    )));
                }

                if let Some(payload_utf8) = obj.get::<bool>("isUtf8").map_err(as_invalid_input)?
                    && payload_utf8 != schema_is_utf8
                {
                    return Err(invalid_input(format!(
                        "Payload type ({}) does not match schema type {target_logical}",
                        if payload_utf8 { "utf8" } else { "binary" }
                    )));
                }

                let off_slice = self.req_slice(obj, "offsets")?;
                let min_off_bytes = len
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(elem_bytes))
                    .ok_or_else(|| invalid_input("Offsets byte length overflow"))?;
                if off_slice.as_ref().len() < min_off_bytes {
                    return Err(invalid_input(format!(
                        "{kind} offsets buffer too short: expected at least {min_off_bytes} bytes, got {}",
                        off_slice.as_ref().len()
                    )));
                }

                let val_slice = self.req_slice(obj, "data")?;
                let offsets = self.push_owned(copy_aligned_raw(off_slice.as_ref(), elem_bytes)?);
                let values = self.push_owned(copy_aligned_raw(val_slice.as_ref(), 1)?);

                let explicit_source_ty = match obj
                    .get::<Object<'_>>("sourceType")
                    .map_err(as_invalid_input)?
                {
                    Some(src_obj) => {
                        if schema_is_utf8 {
                            return Err(invalid_input(format!(
                                "{kind} UTF-8 payload cannot carry geospatial sourceType"
                            )));
                        }
                        Some(parse_ir_type(&src_obj, 0)?)
                    }
                    None => None,
                };

                let layout = if is_64 {
                    BinaryLayout::LargeBinary
                } else {
                    BinaryLayout::Binary
                };
                let leaf_ty = match explicit_source_ty.as_ref() {
                    Some(IrType::Geometry(_, geom)) => IrType::Geometry(layout, Arc::clone(geom)),
                    Some(IrType::Geography(_, geog)) => IrType::Geography(layout, Arc::clone(geog)),
                    Some(other) => {
                        return Err(invalid_input(format!(
                            "{kind} payload sourceType must be geometry or geography, got {other}"
                        )));
                    }
                    None => match target_logical {
                        IrType::Geometry(_, geom) => IrType::Geometry(layout, Arc::clone(geom)),
                        IrType::Geography(_, geog) => IrType::Geography(layout, Arc::clone(geog)),
                        _ => match (is_64, schema_is_utf8) {
                            (false, true) => IrType::Utf8,
                            (false, false) => IrType::Binary,
                            (true, true) => IrType::LargeUtf8,
                            (true, false) => IrType::LargeBinary,
                        },
                    },
                };
                if is_64 {
                    (leaf_ty, NodeKind::Bytes64 { offsets, values })
                } else {
                    (leaf_ty, NodeKind::Bytes32 { offsets, values })
                }
            }

            "dictionary" => {
                let key_str: String = obj
                    .get("keyType")
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input("Dictionary payload missing 'keyType'"))?;
                let key = parse_dict_key(&key_str).map_err(to_napi_error)?;
                let key_align = 1usize << key.align_log2();
                let key_slice = self.req_slice(obj, "keys")?;
                let expected_key_bytes = len
                    .checked_mul(key_align)
                    .ok_or_else(|| invalid_input("Dictionary keys byte length overflow"))?;
                if key_slice.as_ref().len() < expected_key_bytes {
                    return Err(invalid_input(format!(
                        "Dictionary keys buffer too short: expected at least {expected_key_bytes} bytes, got {}",
                        key_slice.as_ref().len()
                    )));
                }

                // `par1-writer` asserts pointer identity for I32/U32 dict keys;
                // other key widths are converted to u32 transiently via `bytes()`.
                let keys = if matches!(key, DictKey::I32 | DictKey::U32) {
                    self.push_owned(copy_aligned_raw(key_slice.as_ref(), key_align)?)
                } else {
                    self.push_borrowed(key_slice)
                };

                let dict_obj: Object<'env> = obj
                    .get("dictionary")
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input("Dictionary payload missing 'dictionary'"))?;
                let dict_val_ty = unwrap_dict_type(expected_ty);
                let values_node = self.parse_node(env, &dict_obj, dict_val_ty, depth + 1)?;
                let dict_leaf_ty = self.nodes[values_node].leaf_ty.clone();
                let ordered = matches!(expected_ty, IrType::Dict { ordered: true, .. });

                let leaf_ty = IrType::Dict {
                    key,
                    value: Box::new(dict_leaf_ty),
                    ordered,
                };
                (
                    leaf_ty,
                    NodeKind::Dict {
                        key,
                        keys,
                        keys_len: len,
                        values_node,
                    },
                )
            }

            "fixedSizeList" => {
                let IrType::FixedSizeList(item_field, expected_size) = target_logical else {
                    return Err(invalid_input(format!(
                        "fixedSizeList payload is incompatible with schema type {target_logical}"
                    )));
                };

                let size_f64: f64 = obj
                    .get("listSize")
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input("fixedSizeList payload missing 'listSize'"))?;
                let size = parse_u32_number("listSize", size_f64)?;
                if size != *expected_size {
                    return Err(invalid_input(format!(
                        "fixedSizeList size mismatch: schema expects {expected_size}, got {size}"
                    )));
                }

                let child_obj: Object<'env> = obj
                    .get("values")
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input("fixedSizeList payload missing 'values'"))?;
                let child_node =
                    self.parse_node(env, &child_obj, item_field.data_type(), depth + 1)?;
                (
                    target_logical.clone(),
                    NodeKind::FixedList { size, child_node },
                )
            }

            "list32" => {
                let off_slice = self.req_slice(obj, "offsets")?;
                let min_off_bytes = len
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| invalid_input("list32 offsets byte length overflow"))?;
                if off_slice.as_ref().len() < min_off_bytes {
                    return Err(invalid_input(format!(
                        "list32 offsets buffer too short: expected at least {min_off_bytes} bytes, got {}",
                        off_slice.as_ref().len()
                    )));
                }

                let offsets = self.push_owned(copy_aligned_raw(off_slice.as_ref(), 4)?);
                let child_node = match target_logical {
                    IrType::List(item_field) => {
                        let child_obj: Object<'env> = obj
                            .get("values")
                            .map_err(as_invalid_input)?
                            .ok_or_else(|| invalid_input("list32 payload missing 'values'"))?;
                        self.parse_node(env, &child_obj, item_field.data_type(), depth + 1)?
                    }

                    IrType::Map(map_def) => {
                        let keys_obj: Object<'env> = obj
                            .get("keys")
                            .map_err(as_invalid_input)?
                            .ok_or_else(|| invalid_input("map payload missing 'keys'"))?;
                        let vals_obj: Object<'env> =
                            obj.get("values")
                                .map_err(as_invalid_input)?
                                .ok_or_else(|| invalid_input("map payload missing 'values'"))?;

                        let k_node =
                            self.parse_node(env, &keys_obj, map_def.key.data_type(), depth + 2)?;
                        let v_node =
                            self.parse_node(env, &vals_obj, map_def.value.data_type(), depth + 2)?;
                        let entries_len = self.nodes[k_node].len;
                        if self.nodes[v_node].len != entries_len {
                            return Err(invalid_input(format!(
                                "Map keys length ({entries_len}) does not match values length ({})",
                                self.nodes[v_node].len
                            )));
                        }

                        self.push_node(NodeData {
                            len: entries_len,
                            validity: None,
                            leaf_ty: map_def.entries_field().data_type().clone(),
                            kind: NodeKind::Struct {
                                children: vec![k_node, v_node],
                            },
                        })
                    }
                    other => {
                        return Err(invalid_input(format!(
                            "list32 payload is incompatible with schema type {other}"
                        )));
                    }
                };

                (
                    target_logical.clone(),
                    NodeKind::List32 {
                        offsets,
                        child_node,
                    },
                )
            }

            "list64" => {
                let IrType::LargeList(item_field) = target_logical else {
                    return Err(invalid_input(format!(
                        "list64 payload is incompatible with schema type {target_logical}"
                    )));
                };

                let off_slice = self.req_slice(obj, "offsets")?;
                let min_off_bytes = len
                    .checked_add(1)
                    .and_then(|n| n.checked_mul(8))
                    .ok_or_else(|| invalid_input("list64 offsets byte length overflow"))?;
                if off_slice.as_ref().len() < min_off_bytes {
                    return Err(invalid_input(format!(
                        "list64 offsets buffer too short: expected at least {min_off_bytes} bytes, got {}",
                        off_slice.as_ref().len()
                    )));
                }

                let offsets = self.push_owned(copy_aligned_raw(off_slice.as_ref(), 8)?);
                let child_obj: Object<'env> = obj
                    .get("values")
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input("list64 payload missing 'values'"))?;
                let child_node =
                    self.parse_node(env, &child_obj, item_field.data_type(), depth + 1)?;
                (
                    target_logical.clone(),
                    NodeKind::List64 {
                        offsets,
                        child_node,
                    },
                )
            }

            "listView32" | "listView64" => {
                let is_64 = kind == "listView64";
                let elem_bytes = if is_64 { 8usize } else { 4usize };
                let item_field = match (is_64, target_logical) {
                    (false, IrType::ListView(f)) | (true, IrType::LargeListView(f)) => f,
                    _ => {
                        return Err(invalid_input(format!(
                            "{kind} payload is incompatible with schema type {target_logical}"
                        )));
                    }
                };

                let off_slice = self.req_slice(obj, "offsets")?;
                let sz_slice = self.req_slice(obj, "sizes")?;
                let min_bytes = len
                    .checked_mul(elem_bytes)
                    .ok_or_else(|| invalid_input("listView buffer byte length overflow"))?;
                if off_slice.as_ref().len() < min_bytes || sz_slice.as_ref().len() < min_bytes {
                    return Err(invalid_input(format!(
                        "{kind} offsets/sizes buffer too short: expected at least {min_bytes} bytes"
                    )));
                }

                // List-view offsets and sizes are read transiently during level calculation.
                let offsets = self.push_borrowed(off_slice);
                let sizes = self.push_borrowed(sz_slice);
                let child_obj: Object<'env> = obj
                    .get("values")
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input(format!("{kind} payload missing 'values'")))?;
                let child_node =
                    self.parse_node(env, &child_obj, item_field.data_type(), depth + 1)?;

                if is_64 {
                    (
                        target_logical.clone(),
                        NodeKind::ListView64 {
                            offsets,
                            sizes,
                            child_node,
                        },
                    )
                } else {
                    (
                        target_logical.clone(),
                        NodeKind::ListView32 {
                            offsets,
                            sizes,
                            child_node,
                        },
                    )
                }
            }

            "struct" => {
                let IrType::Struct(field_defs) = target_logical else {
                    return Err(invalid_input(format!(
                        "struct payload is incompatible with schema type {target_logical}"
                    )));
                };

                let fields_arr: Array<'env> = obj
                    .get("fields")
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input("struct payload missing 'fields' array"))?;
                if fields_arr.len() as usize != field_defs.len() {
                    return Err(invalid_input(format!(
                        "Struct field count mismatch: schema expects {}, got {}",
                        field_defs.len(),
                        fields_arr.len()
                    )));
                }

                let mut children = Vec::with_capacity(field_defs.len());
                for (i, field_def) in field_defs.iter().enumerate() {
                    let child_obj: Object<'env> = fields_arr
                        .get(i as u32)
                        .map_err(as_invalid_input)?
                        .ok_or_else(|| invalid_input("Struct child entry must be an object"))?;
                    children.push(self.parse_node(
                        env,
                        &child_obj,
                        field_def.data_type(),
                        depth + 1,
                    )?);
                }

                (target_logical.clone(), NodeKind::Struct { children })
            }

            other => {
                return Err(invalid_input(format!(
                    "Unknown write column payload kind {other:?}"
                )));
            }
        };

        Ok(self.push_node(NodeData {
            len,
            validity,
            leaf_ty,
            kind: node_kind,
        }))
    }
}

#[derive(Clone, Copy)]
struct ArenaInput<'a, 'col, 'env> {
    arena: &'a InputArena<'col, 'env>,
    idx: usize,
}

impl<'a, 'col, 'env> ColumnInput for ArenaInput<'a, 'col, 'env> {
    type Buf = usize;

    #[inline]
    fn offset(&self) -> usize {
        0
    }

    #[inline]
    fn len(&self) -> usize {
        self.arena.nodes[self.idx].len
    }

    #[inline]
    fn validity(&self) -> Option<BitSlice<'_>> {
        let buf_idx = self.arena.nodes[self.idx].validity?;
        let bytes = self.arena.bufs[buf_idx].as_bytes();
        BitSlice::try_new(bytes, 0, self.len()).ok()
    }

    #[inline]
    fn validity_buf(&self) -> Option<(Self::Buf, usize)> {
        self.arena.nodes[self.idx].validity.map(|b| (b, 0))
    }

    fn leaf_type(&self) -> par1_bridge::Result<IrType> {
        Ok(self.arena.nodes[self.idx].leaf_ty.clone())
    }

    fn kind(&self) -> par1_bridge::Result<InputKind<Self>> {
        let node = &self.arena.nodes[self.idx];
        Ok(match &node.kind {
            NodeKind::Null => InputKind::Null,
            NodeKind::Bool { values } => InputKind::Bool(*values),
            NodeKind::Fixed {
                width,
                align_log2,
                data,
            } => InputKind::Fixed {
                width: *width,
                align_log2: *align_log2,
                data: *data,
            },

            NodeKind::Bytes32 { offsets, values } => InputKind::Bytes32 {
                offsets: *offsets,
                values: *values,
            },
            NodeKind::Bytes64 { offsets, values } => InputKind::Bytes64 {
                offsets: *offsets,
                values: *values,
            },

            NodeKind::Dict {
                key,
                keys,
                keys_len,
                values_node,
            } => InputKind::Dict {
                key: *key,
                keys: *keys,
                keys_offset: 0,
                keys_len: *keys_len,
                values: ArenaInput {
                    arena: self.arena,
                    idx: *values_node,
                },
            },

            NodeKind::FixedList { size, child_node } => InputKind::FixedList {
                size: *size,
                child: ArenaInput {
                    arena: self.arena,
                    idx: *child_node,
                },
            },
            NodeKind::List32 {
                offsets,
                child_node,
            } => InputKind::List32 {
                offsets: *offsets,
                child: ArenaInput {
                    arena: self.arena,
                    idx: *child_node,
                },
            },
            NodeKind::List64 {
                offsets,
                child_node,
            } => InputKind::List64 {
                offsets: *offsets,
                child: ArenaInput {
                    arena: self.arena,
                    idx: *child_node,
                },
            },
            NodeKind::ListView32 {
                offsets,
                sizes,
                child_node,
            } => InputKind::ListView32 {
                offsets: *offsets,
                sizes: *sizes,
                child: ArenaInput {
                    arena: self.arena,
                    idx: *child_node,
                },
            },
            NodeKind::ListView64 {
                offsets,
                sizes,
                child_node,
            } => InputKind::ListView64 {
                offsets: *offsets,
                sizes: *sizes,
                child: ArenaInput {
                    arena: self.arena,
                    idx: *child_node,
                },
            },

            NodeKind::Struct { children } => InputKind::Struct {
                child_count: children.len(),
            },
        })
    }

    fn child(&self, index: usize) -> Self {
        let NodeKind::Struct { children } = &self.arena.nodes[self.idx].kind else {
            panic!("child() called on non-struct ArenaInput");
        };
        ArenaInput {
            arena: self.arena,
            idx: children[index],
        }
    }

    fn variadic_buf(&self, _index: usize) -> Self::Buf {
        panic!("variadic_buf() called on non-view ArenaInput");
    }

    #[inline]
    fn bytes(&self, buf: Self::Buf) -> &[u8] {
        self.arena.bufs[buf].as_bytes()
    }

    #[inline]
    fn to_raw_buf(&self, buf: Self::Buf) -> RawBuf {
        self.arena.bufs[buf].to_raw_buf()
    }
}

/// Parses a JS array of packed column payloads (in `schema` order) and shreds
/// each column immediately into `Send + 'static` [`WriteLeaf`]s via
/// `par1_writer::shred_column_into` without building an intermediate `IrBatch`.
pub(crate) fn shred_js_columns<'env>(
    env: Env,
    schema: &IrSchema,
    num_rows: usize,
    columns_arr: &Array<'env>,
) -> napi::Result<Vec<WriteLeaf>> {
    let expected_cols = schema.fields().len();
    if columns_arr.len() as usize != expected_cols {
        return Err(invalid_input(format!(
            "Column count mismatch: schema has {expected_cols} fields, got {}",
            columns_arr.len()
        )));
    }

    let mut leaves = Vec::with_capacity(expected_cols);
    for (i, field) in schema.fields().iter().enumerate() {
        let col_obj: Object<'env> = columns_arr
            .get(i as u32)
            .map_err(as_invalid_input)?
            .ok_or_else(|| {
                invalid_input(format!(
                    "Missing column payload for field {:?}",
                    field.name()
                ))
            })?;

        let mut arena = InputArena::new(field.name());
        let root_idx = arena.parse_node(env, &col_obj, field.data_type(), 0)?;
        let input = ArenaInput {
            arena: &arena,
            idx: root_idx,
        };
        shred_column_into(field, input, num_rows, &mut leaves).map_err(to_napi_error)?;
    }

    Ok(leaves)
}
