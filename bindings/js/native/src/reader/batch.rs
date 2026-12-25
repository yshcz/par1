use napi::Env;
use napi::bindgen_prelude::{Array, ArrayBuffer, Null, Object};
use par1_bridge::column::{
    FlatOffsets, aligned_boolean_values, aligned_validity, fixed_values, flatten_bytes,
};
use par1_bridge::ir::buffer::RawBuf;
use par1_bridge::ir::column::{DictKeys, IrColumn, IrData};
use par1_bridge::ir::offset::{ListViewRanges, Offset, Offsets};
use par1_bridge::ir::schema::{IrField, IrType};
use par1_bridge::ir::{IrBatch, IrError};
use par1_bridge::schema::{dict_key_name, interval_unit_name, time_unit_name, type_name};

use crate::error::{general_error, to_napi_error};
use crate::schema::MAX_SAFE_INTEGER;

/// Uniquely owned buffers at or above 16 KiB cross N-API zero-copy via external
/// `ArrayBuffer` (dropping the exclusively reclaimed `InitBuf`); smaller or
/// unaligned buffers pack into a single 8-byte-aligned V8-owned `ArrayBuffer`
/// slab to minimize GC finalizer pressure.
const EXTERNAL_BUF_THRESHOLD: usize = 16 * 1024;
const MAX_SAFE_USIZE: usize = MAX_SAFE_INTEGER as usize;

struct BatchExporter<'env> {
    env: &'env Env,
    slab: Vec<u8>,
    pending_large: Vec<RawBuf>,
}

impl<'env> BatchExporter<'env> {
    fn new(env: &'env Env, num_columns: usize) -> Self {
        Self {
            env,
            slab: Vec::with_capacity(num_columns.saturating_mul(128)),
            pending_large: Vec::new(),
        }
    }

    /// Schedules `raw` aligned to `align` (power of two in `1..=8`), returning
    /// a lightweight descriptor referencing either the shared V8 slab or a slot
    /// in `pending_large` materialized after `IrBatch` is dropped.
    fn export_raw(&mut self, raw: RawBuf, align: usize) -> napi::Result<Object<'env>> {
        debug_assert!(align.is_power_of_two() && align <= 8);
        let len = raw.len();
        if len == 0 {
            let mut desc = Object::new(self.env)?;
            desc.set("ext", -1i32)?;
            desc.set("byteOffset", 0.0f64)?;
            desc.set("byteLength", 0.0f64)?;
            return Ok(desc);
        }

        if len > MAX_SAFE_USIZE {
            return Err(general_error(format!(
                "Buffer byte length {len} exceeds JS safe integer range"
            )));
        }

        let bytes = raw.as_bytes();
        if len >= EXTERNAL_BUF_THRESHOLD && bytes.as_ptr().addr().is_multiple_of(align) {
            let ext_idx = self.pending_large.len() as u32;
            self.pending_large.push(raw);
            let mut desc = Object::new(self.env)?;
            desc.set("ext", ext_idx)?;
            desc.set("byteOffset", 0.0f64)?;
            desc.set("byteLength", len as f64)?;
            return Ok(desc);
        }

        let rem = self.slab.len() & (align - 1);
        if rem != 0 {
            self.slab.resize(self.slab.len() + (align - rem), 0);
        }

        let byte_offset = self.slab.len();
        if byte_offset
            .checked_add(len)
            .is_none_or(|e| e > MAX_SAFE_USIZE)
        {
            return Err(general_error(
                "Batch slab offset exceeds JS safe integer range",
            ));
        }
        self.slab.extend_from_slice(bytes);

        let mut desc = Object::new(self.env)?;
        desc.set("ext", -1i32)?;
        desc.set("byteOffset", byte_offset as f64)?;
        desc.set("byteLength", len as f64)?;
        Ok(desc)
    }

    fn export_validity(&mut self, col: &IrColumn) -> napi::Result<(Option<Object<'env>>, u32)> {
        match aligned_validity(col) {
            Some(bm) => {
                let nc = bm.null_count as u32;
                let desc = self.export_raw(bm.bytes, 1)?;
                Ok((Some(desc), nc))
            }
            None => Ok((None, 0)),
        }
    }

    fn export_column(&mut self, col: &IrColumn, ty: &IrType) -> napi::Result<Object<'env>> {
        let len = col.len() as u32;
        let mut obj = Object::new(self.env)?;
        obj.set("length", len)?;

        match col.data() {
            IrData::Null => {
                obj.set("kind", "null")?;
                obj.set("nullCount", len)?;
                obj.set("validity", Null)?;
                Ok(obj)
            }

            IrData::Boolean { .. } => {
                let (validity, null_count) = self.export_validity(col)?;
                let vals = aligned_boolean_values(col).map_err(to_napi_error)?;
                obj.set("kind", "boolean")?;
                obj.set("values", self.export_raw(vals, 1)?)?;
                set_opt_obj(&mut obj, "validity", validity)?;
                obj.set("nullCount", null_count)?;
                Ok(obj)
            }

            IrData::Fixed { align_log2, .. } => {
                let (validity, null_count) = self.export_validity(col)?;
                let (width, vals) = fixed_values(col).map_err(to_napi_error)?;
                let align = (1usize << (*align_log2).min(3)).min(8);
                obj.set("kind", "fixed")?;
                obj.set("typeTag", type_name(ty))?;
                obj.set("byteWidth", width)?;
                obj.set("values", self.export_raw(vals, align)?)?;
                set_opt_obj(&mut obj, "validity", validity)?;
                obj.set("nullCount", null_count)?;
                attach_fixed_type_meta(&mut obj, ty)?;
                Ok(obj)
            }

            IrData::Utf8(_) | IrData::LargeUtf8(_) | IrData::Utf8View(_) => {
                let (validity, null_count) = self.export_validity(col)?;
                let flat = flatten_bytes(col).map_err(to_napi_error)?;
                let (offsets_desc, offset_width) = self.export_flat_offsets(flat.offsets)?;
                obj.set("kind", "utf8")?;
                obj.set("data", self.export_raw(flat.data, 1)?)?;
                obj.set("offsets", offsets_desc)?;
                obj.set("offsetWidth", u32::from(offset_width))?;
                obj.set("isAscii", flat.is_ascii)?;
                set_opt_obj(&mut obj, "validity", validity)?;
                obj.set("nullCount", null_count)?;
                Ok(obj)
            }

            IrData::Binary(_) | IrData::LargeBinary(_) | IrData::BinaryView(_) => {
                let (validity, null_count) = self.export_validity(col)?;
                let flat = flatten_bytes(col).map_err(to_napi_error)?;
                let (offsets_desc, offset_width) = self.export_flat_offsets(flat.offsets)?;
                obj.set("kind", "binary")?;
                obj.set("data", self.export_raw(flat.data, 1)?)?;
                obj.set("offsets", offsets_desc)?;
                obj.set("offsetWidth", u32::from(offset_width))?;
                set_opt_obj(&mut obj, "validity", validity)?;
                obj.set("nullCount", null_count)?;
                Ok(obj)
            }

            IrData::Dict(dict) => {
                let IrType::Dict {
                    key,
                    value: value_ty,
                    ..
                } = ty
                else {
                    return Err(general_error("Dict column does not match IrType::Dict"));
                };

                let (validity, null_count) = self.export_validity(col)?;
                let (key_raw, key_align) = slice_dict_keys(dict.keys(), dict.offset(), dict.len())?;

                obj.set("kind", "dictionary")?;
                obj.set("keyType", dict_key_name(*key))?;
                obj.set("keys", self.export_raw(key_raw, key_align)?)?;
                obj.set(
                    "dictionary",
                    self.export_column(dict.values().values(), value_ty)?,
                )?;
                set_opt_obj(&mut obj, "validity", validity)?;
                obj.set("nullCount", null_count)?;
                Ok(obj)
            }

            IrData::FixedSizeList {
                size,
                child,
                offset,
                len: list_len,
            } => {
                let IrType::FixedSizeList(item_field, _) = ty else {
                    return Err(general_error(
                        "FixedSizeList column does not match IrType::FixedSizeList",
                    ));
                };

                let (validity, null_count) = self.export_validity(col)?;
                let stride = *size as usize;
                let elem_start = offset
                    .checked_mul(stride)
                    .ok_or_else(|| general_error("FixedSizeList offset overflow"))?;
                let elem_len = list_len
                    .checked_mul(stride)
                    .ok_or_else(|| general_error("FixedSizeList length overflow"))?;

                let child_window = if elem_start == 0 && child.len() == elem_len {
                    self.export_column(child, item_field.data_type())?
                } else {
                    let sliced = child.slice(elem_start, elem_len).map_err(to_napi_error)?;
                    self.export_column(&sliced, item_field.data_type())?
                };

                obj.set("kind", "fixedSizeList")?;
                obj.set("listSize", *size)?;
                obj.set("values", child_window)?;
                set_opt_obj(&mut obj, "validity", validity)?;
                obj.set("nullCount", null_count)?;
                Ok(obj)
            }

            IrData::List { offsets, child } => self.export_list_or_map(col, ty, offsets, child),
            IrData::LargeList { offsets, child } => {
                self.export_list_or_map(col, ty, offsets, child)
            }

            IrData::ListView { ranges, child } => self.export_list_view(col, ty, ranges, child, 4),
            IrData::LargeListView { ranges, child } => {
                self.export_list_view(col, ty, ranges, child, 8)
            }

            IrData::Struct {
                fields: child_cols,
                offset,
                len: struct_len,
            } => {
                let IrType::Struct(field_defs) = ty else {
                    return Err(general_error("Struct column does not match IrType::Struct"));
                };
                let (validity, null_count) = self.export_validity(col)?;
                let (names_arr, children_arr) =
                    self.export_struct_children(child_cols, field_defs, *offset, *struct_len)?;
                obj.set("kind", "struct")?;
                obj.set("fieldNames", names_arr)?;
                obj.set("fields", children_arr)?;
                set_opt_obj(&mut obj, "validity", validity)?;
                obj.set("nullCount", null_count)?;
                Ok(obj)
            }
        }
    }

    fn export_flat_offsets(&mut self, offsets: FlatOffsets) -> napi::Result<(Object<'env>, u8)> {
        let width = offsets.width();
        let raw = offsets.into_raw();
        let desc = self.export_raw(raw, usize::from(width))?;
        Ok((desc, width))
    }

    fn export_list_or_map<O: Offset>(
        &mut self,
        col: &IrColumn,
        ty: &IrType,
        offsets: &Offsets<O>,
        child: &IrColumn,
    ) -> napi::Result<Object<'env>> {
        let len = col.len() as u32;
        let (validity, null_count) = self.export_validity(col)?;
        let first = offsets.first_usize();
        let last = offsets.last_usize();
        let child_len = last - first;

        let offset_width = size_of::<O>() as u8;
        let offset_raw = if first == 0 {
            let elem_bytes = size_of::<O>();
            let start = offsets.offset() * elem_bytes;
            let end = start + (offsets.len() + 1) * elem_bytes;
            offsets
                .buffer()
                .as_raw()
                .try_slice(start..end)
                .map_err(to_napi_error)?
        } else {
            let slice = offsets.as_slice();
            let mut rebased: Vec<O> = Vec::new();
            rebased
                .try_reserve_exact(slice.len())
                .map_err(|e| to_napi_error(IrError::allocation(size_of_val(slice), e)))?;
            for &off in slice {
                rebased.push(O::from_usize(off.as_usize() - first).expect("rebased offset fits"));
            }
            RawBuf::from_vec(rebased)
        };
        let offsets_desc = self.export_raw(offset_raw, usize::from(offset_width))?;

        let mut obj = Object::new(self.env)?;
        obj.set("length", len)?;
        obj.set("offsets", offsets_desc)?;
        obj.set("offsetWidth", u32::from(offset_width))?;
        set_opt_obj(&mut obj, "validity", validity)?;
        obj.set("nullCount", null_count)?;

        if let IrType::Map(map_def) = ty {
            let entries_slice = slice_if_needed(child, first, child_len)?;
            let entries_col = entries_slice.as_ref().unwrap_or(child);
            let IrData::Struct {
                fields: kv_cols,
                offset: kv_off,
                len: kv_len,
            } = entries_col.data()
            else {
                return Err(general_error("Map entries child must be a 2-field Struct"));
            };
            if kv_cols.len() != 2 {
                return Err(general_error("Map entries struct must have 2 fields"));
            }

            let key_col = slice_if_needed(&kv_cols[0], *kv_off, *kv_len)?;
            let val_col = slice_if_needed(&kv_cols[1], *kv_off, *kv_len)?;

            obj.set("kind", "map")?;
            obj.set(
                "keys",
                self.export_column(
                    key_col.as_ref().unwrap_or(&kv_cols[0]),
                    map_def.key.data_type(),
                )?,
            )?;
            obj.set(
                "values",
                self.export_column(
                    val_col.as_ref().unwrap_or(&kv_cols[1]),
                    map_def.value.data_type(),
                )?,
            )?;
            return Ok(obj);
        }

        let item_field = match ty {
            IrType::List(f) | IrType::LargeList(f) => f,
            _ => {
                return Err(general_error(
                    "List column does not match IrType::List or IrType::LargeList",
                ));
            }
        };
        let child_sliced = slice_if_needed(child, first, child_len)?;
        obj.set("kind", "list")?;
        obj.set(
            "values",
            self.export_column(
                child_sliced.as_ref().unwrap_or(child),
                item_field.data_type(),
            )?,
        )?;
        Ok(obj)
    }

    fn export_list_view<O: Offset>(
        &mut self,
        col: &IrColumn,
        ty: &IrType,
        ranges: &ListViewRanges<O>,
        child: &IrColumn,
        offset_width: u8,
    ) -> napi::Result<Object<'env>> {
        let item_field = match ty {
            IrType::ListView(f) | IrType::LargeListView(f) => f,
            _ => {
                return Err(general_error(
                    "ListView column does not match IrType::ListView",
                ));
            }
        };

        let len = col.len() as u32;
        let (validity, null_count) = self.export_validity(col)?;
        let elem_bytes = size_of::<O>();
        let byte_start = ranges.offset() * elem_bytes;
        let byte_end = byte_start + ranges.len() * elem_bytes;
        let offsets_raw = ranges
            .offsets_buffer()
            .as_raw()
            .try_slice(byte_start..byte_end)
            .map_err(to_napi_error)?;

        let sizes_raw = ranges
            .sizes_buffer()
            .as_raw()
            .try_slice(byte_start..byte_end)
            .map_err(to_napi_error)?;
        let align = usize::from(offset_width);

        let mut obj = Object::new(self.env)?;
        obj.set("kind", "listView")?;
        obj.set("length", len)?;
        obj.set("offsets", self.export_raw(offsets_raw, align)?)?;
        obj.set("sizes", self.export_raw(sizes_raw, align)?)?;
        obj.set("offsetWidth", u32::from(offset_width))?;
        obj.set("values", self.export_column(child, item_field.data_type())?)?;
        set_opt_obj(&mut obj, "validity", validity)?;
        obj.set("nullCount", null_count)?;
        Ok(obj)
    }

    fn export_struct_children(
        &mut self,
        child_cols: &[IrColumn],
        field_defs: &[IrField],
        offset: usize,
        len: usize,
    ) -> napi::Result<(Array<'env>, Array<'env>)> {
        let mut names = self.env.create_array(field_defs.len() as u32)?;
        let mut children = self.env.create_array(field_defs.len() as u32)?;

        for (idx, (child_col, field_def)) in child_cols.iter().zip(field_defs).enumerate() {
            names.set(idx as u32, field_def.name())?;
            let sliced = slice_if_needed(child_col, offset, len)?;
            let exported =
                self.export_column(sliced.as_ref().unwrap_or(child_col), field_def.data_type())?;
            children.set(idx as u32, exported)?;
        }

        Ok((names, children))
    }
}

/// Transfers `raw` into a JS `ArrayBuffer` without risking duplicate external
/// backing-store pointers or Rust/JS aliasing.
///
/// Uniquely owned Rust allocations (reclaimed via [`RawBuf::try_into_init_buf`]
/// after dropping the owning [`IrBatch`]) move zero-copy via
/// [`ArrayBuffer::from_external`] with genuine mutable provenance. Shared
/// allocations (such as `SharedDict`, `Bytes` slices, or duplicate references)
/// and heavily over-allocated windows copy into a V8-owned `ArrayBuffer` with
/// no finalizer.
fn materialize_large_buffer<'env>(env: &'env Env, raw: RawBuf) -> napi::Result<ArrayBuffer<'env>> {
    let len = raw.len();
    let offset = raw.offset();
    let alloc_size = raw.allocation_size();

    if alloc_size <= len.saturating_mul(2) {
        match raw.try_into_init_buf() {
            Ok(mut init_buf) => {
                if let Some(end) = offset.checked_add(len)
                    && end <= init_buf.init_len()
                {
                    let ptr = init_buf.as_init_slice_mut(end)[offset..].as_mut_ptr();
                    // SAFETY: `init_buf` holds sole exclusive ownership of the
                    // global heap allocation (reclaimed via
                    // `RawBuf::try_into_init_buf` after `IrBatch` was dropped),
                    // so no other Rust or JS handle can hold or register this
                    // address. `ptr` was obtained from `as_init_slice_mut` with
                    // valid mutable provenance for `len > 0` initialized bytes.
                    // `init_buf` is moved into the finalizer closure and never
                    // accessed again until V8/JSC collects the `ArrayBuffer`
                    // and invokes pure Rust `drop(owned)` (zero JS/N-API calls,
                    // compliant with Bun `!inGC()`). `napi >= 3.12.4` falls
                    // back to a V8-owned copy when external buffers are
                    // disallowed (Electron).
                    return unsafe {
                        ArrayBuffer::from_external(env, ptr, len, init_buf, |_env, owned| {
                            drop(owned);
                        })
                    };
                }
                let bytes = &init_buf.as_init_slice(offset + len)[offset..];
                return ArrayBuffer::copy_from(env, bytes);
            }
            Err(shared) => {
                return ArrayBuffer::copy_from(env, shared.as_bytes());
            }
        }
    }

    ArrayBuffer::copy_from(env, raw.as_bytes())
}

fn slice_if_needed(col: &IrColumn, offset: usize, len: usize) -> napi::Result<Option<IrColumn>> {
    if offset == 0 && col.len() == len {
        Ok(None)
    } else {
        Ok(Some(col.slice(offset, len).map_err(to_napi_error)?))
    }
}

fn slice_dict_keys(keys: &DictKeys, offset: usize, len: usize) -> napi::Result<(RawBuf, usize)> {
    fn slice_typed<T>(raw: &RawBuf, offset: usize, len: usize) -> napi::Result<(RawBuf, usize)> {
        let stride = size_of::<T>();
        if len == 0 {
            return Ok((RawBuf::empty(), stride.min(8)));
        }

        let start = offset * stride;
        let end = start + len * stride;
        let sliced = raw.try_slice(start..end).map_err(to_napi_error)?;
        Ok((sliced, stride.min(8)))
    }
    match keys {
        DictKeys::I8(b) => slice_typed::<i8>(b.as_raw(), offset, len),
        DictKeys::I16(b) => slice_typed::<i16>(b.as_raw(), offset, len),
        DictKeys::I32(b) => slice_typed::<i32>(b.as_raw(), offset, len),
        DictKeys::I64(b) => slice_typed::<i64>(b.as_raw(), offset, len),
        DictKeys::U8(b) => slice_typed::<u8>(b.as_raw(), offset, len),
        DictKeys::U16(b) => slice_typed::<u16>(b.as_raw(), offset, len),
        DictKeys::U32(b) => slice_typed::<u32>(b.as_raw(), offset, len),
        DictKeys::U64(b) => slice_typed::<u64>(b.as_raw(), offset, len),
    }
}

fn set_opt_obj<'env>(
    obj: &mut Object<'env>,
    key: &str,
    val: Option<Object<'env>>,
) -> napi::Result<()> {
    match val {
        Some(v) => obj.set(key, v),
        None => obj.set(key, Null),
    }
}

fn attach_fixed_type_meta(obj: &mut Object<'_>, ty: &IrType) -> napi::Result<()> {
    match ty {
        IrType::Timestamp(unit, tz) => {
            obj.set("unit", time_unit_name(*unit))?;
            match tz {
                Some(t) => obj.set("timezone", t.as_ref())?,
                None => obj.set("timezone", Null)?,
            }
        }
        IrType::Time32(unit) | IrType::Time64(unit) | IrType::Duration(unit) => {
            obj.set("unit", time_unit_name(*unit))?;
        }
        IrType::Interval(unit) => {
            obj.set("unit", interval_unit_name(*unit))?;
        }
        IrType::Decimal32(p, s)
        | IrType::Decimal64(p, s)
        | IrType::Decimal128(p, s)
        | IrType::Decimal256(p, s) => {
            obj.set("precision", u32::from(*p))?;
            obj.set("scale", i32::from(*s))?;
        }
        _ => {}
    }

    Ok(())
}

/// Converts an owned [`IrBatch`] into the raw columnar transfer object consumed
/// by `ts/data/batch.ts`.
pub(crate) fn export_batch<'env>(env: &'env Env, batch: IrBatch) -> napi::Result<Object<'env>> {
    let num_rows = batch.num_rows();
    let num_cols = batch.num_columns();
    let mut exporter = BatchExporter::new(env, num_cols);

    let mut cols_arr = env.create_array(num_cols as u32)?;
    let schema = batch.schema();

    for (idx, field) in schema.fields().iter().enumerate() {
        let col = batch
            .column(idx)
            .ok_or_else(|| general_error("Batch column index out of bounds"))?;
        let exported = exporter.export_column(col, field.data_type())?;
        cols_arr.set(idx as u32, exported)?;
    }

    // Release the batch before materializing large buffers so uniquely owned
    // allocations drop their Arc strong count back to 1 for zero-copy transfer.
    drop(batch);

    let mut ext_arr = env.create_array(exporter.pending_large.len() as u32)?;
    for (idx, raw) in exporter.pending_large.into_iter().enumerate() {
        let ab = materialize_large_buffer(env, raw)?;
        ext_arr.set(idx as u32, ab)?;
    }

    let slab = ArrayBuffer::copy_from(env, &exporter.slab)?;
    let mut out = Object::new(env)?;
    out.set("numRows", num_rows as u32)?;
    out.set("slab", slab)?;
    out.set("externals", ext_arr)?;
    out.set("columns", cols_arr)?;
    Ok(out)
}
