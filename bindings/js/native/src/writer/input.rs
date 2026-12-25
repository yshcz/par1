use std::ffi::c_char;

use napi::bindgen_prelude::{Array, Either, Null, Object, Uint8ArraySlice};
use napi::sys::{self, Status as SysStatus, ValueType as SysValueType};
use napi::{Env, JsValue};
use par1_bridge::ir::BitSlice;
use par1_bridge::ir::buffer::{InitBuf, IrBuf, RawBuf};
use par1_bridge::ir::schema::{IrSchema, IrType, fixed_layout_of};
use par1_bridge::writer::{ColumnInput, InputKind, WriteLeaf, shred_column_into};

use crate::error::{as_invalid_input, invalid_input, to_napi_error};
use crate::schema::parse_usize_number;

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
                    IrType::Binary | IrType::LargeBinary | IrType::BinaryView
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

                let leaf_ty = match (is_64, schema_is_utf8) {
                    (false, true) => IrType::Utf8,
                    (false, false) => IrType::Binary,
                    (true, true) => IrType::LargeUtf8,
                    (true, false) => IrType::LargeBinary,
                };
                if is_64 {
                    (leaf_ty, NodeKind::Bytes64 { offsets, values })
                } else {
                    (leaf_ty, NodeKind::Bytes32 { offsets, values })
                }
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

        })
    }

    fn child(&self, _index: usize) -> Self {
        panic!("child() called on non-struct ArenaInput");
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
