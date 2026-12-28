use std::collections::BTreeMap;
use std::sync::Arc;

#[cfg(feature = "reader")]
use napi::Env;
use napi::bindgen_prelude::{Array, Either, Null, Object};
#[cfg(feature = "reader")]
use par1_bridge::ParquetError;
#[cfg(feature = "reader")]
use par1_bridge::format::geospatial::{BoundingBox, GeospatialStatistics};
#[cfg(feature = "reader")]
use par1_bridge::format::types::CompressionCodec;
#[cfg(feature = "reader")]
use par1_bridge::io::IoHints;
use par1_bridge::ir::schema::{
    BinaryLayout, IrField, IrMap, IrSchema, IrType, PARQUET_FIELD_ID_META_KEY,
};
#[cfg(feature = "reader")]
use par1_bridge::reader::ParquetFile;
#[cfg(feature = "reader")]
use par1_bridge::schema::{
    binary_layout_name, dict_key_name, edge_interpolation_algorithm_name, interval_unit_name,
    time_unit_name, type_name,
};
use par1_bridge::schema::{
    parse_binary_layout, parse_dict_key, parse_edge_interpolation_algorithm, parse_interval_unit,
    parse_primitive_type, parse_time_unit, validate_schema,
};

use crate::error::{as_invalid_input, invalid_input, to_napi_error};

/// Maximum integer exactly representable as an IEEE-754 `f64` (`2^53 - 1`).
pub(crate) const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// Formats a Parquet wire-format [`CompressionCodec`] into its canonical
/// kebab-case `WireCompressionCodec` tag.
#[cfg(feature = "reader")]
pub(crate) const fn compression_codec_name(codec: CompressionCodec) -> &'static str {
    match codec {
        CompressionCodec::UNCOMPRESSED => "uncompressed",
        CompressionCodec::SNAPPY => "snappy",
        CompressionCodec::GZIP => "gzip",
        CompressionCodec::LZO => "lzo",
        CompressionCodec::BROTLI => "brotli",
        CompressionCodec::LZ4 => "lz4-hadoop",
        CompressionCodec::ZSTD => "zstd",
        CompressionCodec::LZ4_RAW => "lz4-raw",
    }
}

/// Converts a `BTreeMap<String, String>` into a plain JS `Record<string, string>`.
#[cfg(feature = "reader")]
fn string_map_to_js<'env>(
    env: &'env Env,
    map: &BTreeMap<String, String>,
) -> napi::Result<Object<'env>> {
    let mut obj = Object::new(env)?;
    for (k, v) in map {
        obj.set(k.as_str(), v.as_str())?;
    }
    Ok(obj)
}

/// Converts an [`IrType`] into its canonical JS `DataType` representation.
#[cfg(feature = "reader")]
pub(crate) fn ir_type_to_js<'env>(env: &'env Env, ty: &IrType) -> napi::Result<Object<'env>> {
    let mut obj = Object::new(env)?;
    obj.set("kind", type_name(ty))?;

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
        IrType::FixedSizeBinary(width) => {
            obj.set("byteWidth", *width)?;
        }

        IrType::Geometry(layout, geom) => {
            match geom.crs.as_deref() {
                Some(c) => obj.set("crs", c)?,
                None => obj.set("crs", Null)?,
            }
            if *layout != BinaryLayout::Binary {
                obj.set("layout", binary_layout_name(*layout))?;
            }
        }

        IrType::Geography(layout, geog) => {
            match geog.crs.as_deref() {
                Some(c) => obj.set("crs", c)?,
                None => obj.set("crs", Null)?,
            }
            match geog.algorithm {
                Some(alg) => {
                    let name = edge_interpolation_algorithm_name(alg).ok_or_else(|| {
                        to_napi_error(ParquetError::nyi_fmt(format_args!(
                            "Unsupported edge interpolation algorithm ({})",
                            i32::from(alg)
                        )))
                    })?;
                    obj.set("algorithm", name)?;
                }
                None => obj.set("algorithm", Null)?,
            }
            if *layout != BinaryLayout::Binary {
                obj.set("layout", binary_layout_name(*layout))?;
            }
        }

        IrType::List(item)
        | IrType::LargeList(item)
        | IrType::ListView(item)
        | IrType::LargeListView(item) => {
            obj.set("item", ir_field_to_js(env, item)?)?;
        }
        IrType::FixedSizeList(item, size) => {
            obj.set("item", ir_field_to_js(env, item)?)?;
            obj.set("size", *size)?;
        }

        IrType::Struct(fields) => {
            let mut arr = env.create_array(fields.len() as u32)?;
            for (idx, field) in fields.iter().enumerate() {
                arr.set(idx as u32, ir_field_to_js(env, field)?)?;
            }
            obj.set("fields", arr)?;
        }

        IrType::Map(map) => {
            obj.set("key", ir_field_to_js(env, &map.key)?)?;
            obj.set("value", ir_field_to_js(env, &map.value)?)?;
            obj.set("keysSorted", map.sorted)?;
            obj.set("entriesName", map.entries_name.as_ref())?;
            if !map.entries_meta.is_empty() {
                obj.set("entriesMetadata", string_map_to_js(env, &map.entries_meta)?)?;
            }
        }

        IrType::Dict {
            key,
            value,
            ordered,
        } => {
            obj.set("key", dict_key_name(*key))?;
            obj.set("value", ir_type_to_js(env, value)?)?;
            obj.set("ordered", *ordered)?;
        }
        _ => {}
    }

    Ok(obj)
}

/// Converts an [`IrField`] into its JS `Field` object.
#[cfg(feature = "reader")]
pub(crate) fn ir_field_to_js<'env>(env: &'env Env, field: &IrField) -> napi::Result<Object<'env>> {
    let mut obj = Object::new(env)?;
    obj.set("name", field.name())?;
    obj.set("type", ir_type_to_js(env, field.data_type())?)?;
    obj.set("nullable", field.is_nullable())?;

    if let Some(fid) = field.field_id() {
        obj.set("fieldId", fid)?;
    }
    if !field.metadata().is_empty() {
        obj.set("metadata", string_map_to_js(env, field.metadata())?)?;
    }

    Ok(obj)
}

/// Converts an [`IrSchema`] into its JS `Schema` object.
#[cfg(feature = "reader")]
pub(crate) fn ir_schema_to_js<'env>(
    env: &'env Env,
    schema: &IrSchema,
) -> napi::Result<Object<'env>> {
    let mut obj = Object::new(env)?;
    let mut fields = env.create_array(schema.fields().len() as u32)?;
    for (idx, field) in schema.fields().iter().enumerate() {
        fields.set(idx as u32, ir_field_to_js(env, field)?)?;
    }
    obj.set("fields", fields)?;
    obj.set("metadata", string_map_to_js(env, schema.metadata())?)?;
    Ok(obj)
}

#[cfg(feature = "reader")]
fn bounding_box_to_js<'env>(env: &'env Env, bbox: &BoundingBox) -> napi::Result<Object<'env>> {
    let mut obj = Object::new(env)?;
    obj.set("xmin", bbox.xmin())?;
    obj.set("xmax", bbox.xmax())?;
    obj.set("ymin", bbox.ymin())?;
    obj.set("ymax", bbox.ymax())?;
    if let Some((zmin, zmax)) = bbox.z_range() {
        obj.set("zmin", zmin)?;
        obj.set("zmax", zmax)?;
    }
    if let Some((mmin, mmax)) = bbox.m_range() {
        obj.set("mmin", mmin)?;
        obj.set("mmax", mmax)?;
    }
    Ok(obj)
}

#[cfg(feature = "reader")]
fn geospatial_statistics_to_js<'env>(
    env: &'env Env,
    stats: &GeospatialStatistics,
) -> napi::Result<Object<'env>> {
    let mut obj = Object::new(env)?;
    match stats.bbox() {
        Some(bbox) => obj.set("bbox", bounding_box_to_js(env, bbox)?)?,
        None => obj.set("bbox", Null)?,
    }
    match stats.geospatial_types() {
        Some(types) => {
            let mut arr = env.create_array(types.len() as u32)?;
            for (idx, &code) in types.iter().enumerate() {
                arr.set(idx as u32, code)?;
            }
            obj.set("geospatialTypes", arr)?;
        }
        None => obj.set("geospatialTypes", Null)?,
    }
    Ok(obj)
}

/// Converts a [`ParquetFile`]'s footer metadata into the JS `FileMetadata` object.
///
/// Respects `FooterMode::Lazy`: when the footer is lazy, `rowGroup.columns` is
/// omitted instead of forcing eager column-chunk Thrift decoding.
#[cfg(feature = "reader")]
pub(crate) fn parquet_file_metadata_to_js<'env>(
    env: &'env Env,
    file: &ParquetFile,
) -> napi::Result<Object<'env>> {
    let footer = file.footer();
    let props = footer.properties();

    let mut obj = Object::new(env)?;
    obj.set("version", props.version())?;
    obj.set("numRows", footer.num_rows() as f64)?;
    obj.set("numColumns", footer.num_columns() as u32)?;
    obj.set("numRowGroups", footer.num_row_groups() as u32)?;
    obj.set("fileSize", footer.file_size() as f64)?;
    match props.created_by() {
        Some(by) => obj.set("createdBy", by)?,
        None => obj.set("createdBy", Null)?,
    }
    obj.set("schema", ir_schema_to_js(env, file.schema())?)?;

    let is_lazy = footer.is_lazy();
    let mut rgs: Array<'env> = env.create_array(footer.num_row_groups() as u32)?;

    for (idx, rg) in footer.row_groups().enumerate() {
        let mut rg_obj = Object::new(env)?;
        rg_obj.set("index", rg.index() as u32)?;
        rg_obj.set("numRows", rg.num_rows() as f64)?;
        rg_obj.set("totalByteSize", rg.total_byte_size() as f64)?;

        match rg.total_compressed_size() {
            Some(sz) => rg_obj.set("compressedSize", sz as f64)?,
            None => rg_obj.set("compressedSize", Null)?,
        }
        match rg.file_offset() {
            Some(off) => rg_obj.set("fileOffset", off as f64)?,
            None => rg_obj.set("fileOffset", Null)?,
        }
        match rg.ordinal() {
            Some(ord) => rg_obj.set("ordinal", i32::from(ord))?,
            None => rg_obj.set("ordinal", Null)?,
        }

        if !is_lazy {
            let mut cols = env.create_array(rg.num_columns() as u32)?;
            for (c_idx, chunk_res) in rg.chunks().enumerate() {
                let chunk = chunk_res.map_err(to_napi_error)?;
                let descriptor = footer.schema().column(c_idx);

                let mut col_obj = Object::new(env)?;
                let mut path_arr = env.create_array(descriptor.path().parts().len() as u32)?;
                for (p_idx, part) in descriptor.path().parts().iter().enumerate() {
                    path_arr.set(p_idx as u32, part.as_str())?;
                }

                col_obj.set("path", path_arr)?;
                col_obj.set("compressedSize", chunk.total_compressed_size() as f64)?;
                col_obj.set("uncompressedSize", chunk.total_uncompressed_size() as f64)?;
                col_obj.set("numValues", chunk.num_values() as f64)?;
                col_obj.set("compression", compression_codec_name(chunk.compression()))?;
                col_obj.set("hasBloomFilter", chunk.bloom_filter_offset().is_some())?;
                col_obj.set("hasOffsetIndex", chunk.offset_index_offset().is_some())?;
                col_obj.set("hasColumnIndex", chunk.column_index_offset().is_some())?;
                if let Some(geo_stats) = chunk.geospatial_statistics() {
                    col_obj.set(
                        "geospatialStatistics",
                        geospatial_statistics_to_js(env, geo_stats)?,
                    )?;
                }
                cols.set(c_idx as u32, col_obj)?;
            }
            rg_obj.set("columns", cols)?;
        }

        rgs.set(idx as u32, rg_obj)?;
    }
    obj.set("rowGroups", rgs)?;

    let mut kv_obj = Object::new(env)?;
    if let Some(kvs) = props.key_value_metadata() {
        for kv in kvs {
            match kv.value() {
                Some(v) => kv_obj.set(kv.key(), v)?,
                None => kv_obj.set(kv.key(), Null)?,
            }
        }
    }
    obj.set("keyValueMetadata", kv_obj)?;
    Ok(obj)
}

/// Parses an `IoHints` preset or options object starting from `default_hints`.
#[cfg(feature = "reader")]
pub(crate) fn parse_io_hints_js(
    val: Option<Either<String, Object<'_>>>,
    default_hints: IoHints,
) -> napi::Result<IoHints> {
    let Some(val) = val else {
        return Ok(default_hints);
    };

    match val {
        Either::A(preset) => par1_bridge::options::parse_io_hints(&preset).map_err(to_napi_error),
        Either::B(obj) => {
            let mut hints = match obj.get::<String>("preset").map_err(as_invalid_input)? {
                Some(preset) => {
                    par1_bridge::options::parse_io_hints(&preset).map_err(to_napi_error)?
                }
                None => default_hints,
            };

            if let Some(gap) = obj.get::<f64>("coalesceGap").map_err(as_invalid_input)? {
                hints = hints.with_coalesce_gap(parse_u64_number("coalesceGap", gap)?);
            }
            if let Some(pct_val) = obj
                .get::<Either<f64, Null>>("maxCoalesceOverreadPercent")
                .map_err(as_invalid_input)?
            {
                match pct_val {
                    Either::A(pct) => {
                        let v = parse_u64_number("maxCoalesceOverreadPercent", pct)?;
                        let byte = u8::try_from(v).map_err(|_| {
                            invalid_input(format!(
                                "maxCoalesceOverreadPercent must be in 0..=255 (got {pct})"
                            ))
                        })?;
                        hints = hints.with_max_coalesce_overread_percent(Some(byte));
                    }
                    Either::B(_) => {
                        hints = hints.with_max_coalesce_overread_percent(None);
                    }
                }
            }

            if let Some(max_fetch) = obj.get::<f64>("maxFetchBytes").map_err(as_invalid_input)? {
                hints = hints.with_max_fetch(parse_u64_number("maxFetchBytes", max_fetch)?);
            }
            if let Some(conc) = obj.get::<f64>("concurrency").map_err(as_invalid_input)? {
                hints = hints.with_concurrency(parse_u32_number("concurrency", conc)? as usize);
            }
            if let Some(prefetch) = obj
                .get::<f64>("footerPrefetchBytes")
                .map_err(as_invalid_input)?
            {
                hints =
                    hints.with_footer_prefetch(parse_u64_number("footerPrefetchBytes", prefetch)?);
            }
            if let Some(in_mem) = obj.get::<bool>("inMemory").map_err(as_invalid_input)? {
                hints = hints.with_in_memory(in_mem);
            }

            Ok(hints)
        }
    }
}

/// Validates and converts a JS `number` (`f64`) to a non-negative `u64` integer.
pub(crate) fn parse_u64_number(name: &str, value: f64) -> napi::Result<u64> {
    if !value.is_finite() || value < 0.0 || value.fract() != 0.0 || value > MAX_SAFE_INTEGER {
        return Err(invalid_input(format!(
            "{name} must be a non-negative safe integer (got {value})"
        )));
    }
    Ok(value as u64)
}

/// Validates and converts a JS `number` (`f64`) to a signed safe `i64` integer.
pub(crate) fn parse_i64_number(name: &str, value: f64) -> napi::Result<i64> {
    if !value.is_finite()
        || value.fract() != 0.0
        || !(-MAX_SAFE_INTEGER..=MAX_SAFE_INTEGER).contains(&value)
    {
        return Err(invalid_input(format!(
            "{name} must be a safe integer (got {value})"
        )));
    }
    Ok(value as i64)
}

/// Validates and converts a JS `number` (`f64`) to a `u32` integer without truncation.
pub(crate) fn parse_u32_number(name: &str, value: f64) -> napi::Result<u32> {
    let v = parse_u64_number(name, value)?;
    u32::try_from(v).map_err(|_| invalid_input(format!("{name} exceeds u32::MAX (got {v})")))
}

/// Validates and converts a JS `number` (`f64`) to an `i32` integer without truncation.
pub(crate) fn parse_i32_number(name: &str, value: f64) -> napi::Result<i32> {
    let v = parse_i64_number(name, value)?;
    i32::try_from(v).map_err(|_| invalid_input(format!("{name} is out of i32 range (got {v})")))
}

/// Validates and converts a JS `number` (`f64`) to a non-negative `usize`.
pub(crate) fn parse_usize_number(name: &str, value: f64) -> napi::Result<usize> {
    let u = parse_u64_number(name, value)?;
    usize::try_from(u)
        .map_err(|_| invalid_input(format!("{name} exceeds platform usize::MAX (got {u})")))
}

/// Parses a JS `Schema` object into a validated [`IrSchema`].
pub(crate) fn parse_ir_schema(obj: &Object<'_>) -> napi::Result<IrSchema> {
    let fields_arr: Array<'_> = obj
        .get("fields")
        .map_err(as_invalid_input)?
        .ok_or_else(|| invalid_input("Schema object requires a 'fields' array"))?;

    let mut fields = Vec::with_capacity(fields_arr.len() as usize);
    for i in 0..fields_arr.len() {
        let f_obj: Object<'_> = fields_arr
            .get(i)
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input("Schema field entry must be an object"))?;
        fields.push(parse_ir_field(&f_obj, 0)?);
    }

    let metadata = match obj
        .get::<Either<Object<'_>, Null>>("metadata")
        .map_err(as_invalid_input)?
    {
        Some(Either::A(m)) => parse_string_map(&m)?,
        Some(Either::B(_)) | None => BTreeMap::new(),
    };

    let schema = IrSchema::new_with_metadata(fields, metadata);
    validate_schema(&schema).map_err(to_napi_error)?;
    Ok(schema)
}

fn parse_string_map(obj: &Object<'_>) -> napi::Result<BTreeMap<String, String>> {
    let mut map = BTreeMap::new();
    for key in Object::keys(obj).map_err(as_invalid_input)? {
        let val: String = obj
            .get(&key)
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input(format!("Metadata entry {key:?} must be a string")))?;
        map.insert(key, val);
    }

    Ok(map)
}

fn parse_ir_field(obj: &Object<'_>, depth: usize) -> napi::Result<IrField> {
    let name: String = obj
        .get("name")
        .map_err(as_invalid_input)?
        .ok_or_else(|| invalid_input("Field requires string 'name'"))?;
    let type_obj: Object<'_> = obj
        .get("type")
        .map_err(as_invalid_input)?
        .ok_or_else(|| invalid_input(format!("Field {name:?} requires 'type' object")))?;
    let nullable = obj
        .get::<bool>("nullable")
        .map_err(as_invalid_input)?
        .unwrap_or(false);
    let data_type = parse_ir_type(&type_obj, depth)?;

    let mut metadata = match obj
        .get::<Either<Object<'_>, Null>>("metadata")
        .map_err(as_invalid_input)?
    {
        Some(Either::A(m)) => parse_string_map(&m)?,
        Some(Either::B(_)) | None => BTreeMap::new(),
    };

    if let Some(fid_num) = obj.get::<f64>("fieldId").map_err(as_invalid_input)? {
        let fid = parse_i32_number("fieldId", fid_num)?;
        metadata.insert(PARQUET_FIELD_ID_META_KEY.to_owned(), fid.to_string());
    }
    Ok(IrField::new(name, data_type, nullable).with_metadata(metadata))
}

pub(crate) fn parse_ir_type(obj: &Object<'_>, depth: usize) -> napi::Result<IrType> {
    if depth >= par1_bridge::ir::schema::MAX_TYPE_DEPTH {
        return Err(invalid_input(format!(
            "Schema type nesting depth exceeds maximum of {}",
            par1_bridge::ir::schema::MAX_TYPE_DEPTH
        )));
    }

    let kind: String = obj
        .get("kind")
        .map_err(as_invalid_input)?
        .ok_or_else(|| invalid_input("DataType requires string 'kind'"))?;
    if let Ok(prim) = parse_primitive_type(&kind) {
        return Ok(prim);
    }

    match kind.as_str() {
        "timestamp" => {
            let unit_str: String = obj
                .get("unit")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("timestamp type requires 'unit'"))?;
            let unit = parse_time_unit(&unit_str).map_err(to_napi_error)?;
            let tz: Option<Arc<str>> = match obj
                .get::<Either<String, Null>>("timezone")
                .map_err(as_invalid_input)?
            {
                Some(Either::A(s)) => Some(Arc::from(s)),
                Some(Either::B(_)) | None => None,
            };
            Ok(IrType::Timestamp(unit, tz))
        }

        "time32" => {
            let unit_str: String = obj
                .get("unit")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("time32 type requires 'unit'"))?;
            Ok(IrType::Time32(
                parse_time_unit(&unit_str).map_err(to_napi_error)?,
            ))
        }

        "time64" => {
            let unit_str: String = obj
                .get("unit")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("time64 type requires 'unit'"))?;
            Ok(IrType::Time64(
                parse_time_unit(&unit_str).map_err(to_napi_error)?,
            ))
        }

        "duration" => {
            let unit_str: String = obj
                .get("unit")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("duration type requires 'unit'"))?;
            Ok(IrType::Duration(
                parse_time_unit(&unit_str).map_err(to_napi_error)?,
            ))
        }

        "interval" => {
            let unit_str: String = obj
                .get("unit")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("interval type requires 'unit'"))?;
            Ok(IrType::Interval(
                parse_interval_unit(&unit_str).map_err(to_napi_error)?,
            ))
        }

        "decimal32" | "decimal64" | "decimal128" | "decimal256" => {
            let p_raw: f64 = obj
                .get("precision")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input(format!("{kind} type requires 'precision'")))?;
            let s_raw: f64 = obj
                .get("scale")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input(format!("{kind} type requires 'scale'")))?;

            let p_num = parse_u32_number("precision", p_raw)?;
            let s_num = parse_i32_number("scale", s_raw)?;
            let p = u8::try_from(p_num)
                .map_err(|_| invalid_input(format!("Decimal precision out of range: {p_num}")))?;
            let s = i8::try_from(s_num)
                .map_err(|_| invalid_input(format!("Decimal scale out of range: {s_num}")))?;

            Ok(match kind.as_str() {
                "decimal32" => IrType::Decimal32(p, s),
                "decimal64" => IrType::Decimal64(p, s),
                "decimal128" => IrType::Decimal128(p, s),
                "decimal256" => IrType::Decimal256(p, s),
                _ => unreachable!(),
            })
        }

        "fixed-size-binary" => {
            let width_raw: f64 = obj
                .get("byteWidth")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("fixed-size-binary type requires 'byteWidth'"))?;
            Ok(IrType::FixedSizeBinary(parse_u32_number(
                "byteWidth",
                width_raw,
            )?))
        }

        "geometry" => {
            let crs: Option<String> = match obj
                .get::<Either<String, Null>>("crs")
                .map_err(as_invalid_input)?
            {
                Some(Either::A(s)) => Some(s),
                Some(Either::B(_)) | None => None,
            };
            let layout = match obj.get::<String>("layout").map_err(as_invalid_input)? {
                Some(s) => parse_binary_layout(&s).map_err(to_napi_error)?,
                None => BinaryLayout::Binary,
            };
            Ok(IrType::geometry_with_layout(layout, crs))
        }

        "geography" => {
            let crs: Option<String> = match obj
                .get::<Either<String, Null>>("crs")
                .map_err(as_invalid_input)?
            {
                Some(Either::A(s)) => Some(s),
                Some(Either::B(_)) | None => None,
            };
            let algorithm = match obj
                .get::<Either<String, Null>>("algorithm")
                .map_err(as_invalid_input)?
            {
                Some(Either::A(s)) => {
                    Some(parse_edge_interpolation_algorithm(&s).map_err(to_napi_error)?)
                }
                Some(Either::B(_)) | None => None,
            };
            let layout = match obj.get::<String>("layout").map_err(as_invalid_input)? {
                Some(s) => parse_binary_layout(&s).map_err(to_napi_error)?,
                None => BinaryLayout::Binary,
            };
            Ok(IrType::geography_with_layout(layout, crs, algorithm))
        }

        "list" | "large-list" | "list-view" | "large-list-view" => {
            let item_obj: Object<'_> = obj
                .get("item")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input(format!("{kind} type requires 'item' field")))?;
            let item = Box::new(parse_ir_field(&item_obj, depth + 1)?);
            Ok(match kind.as_str() {
                "list" => IrType::List(item),
                "large-list" => IrType::LargeList(item),
                "list-view" => IrType::ListView(item),
                "large-list-view" => IrType::LargeListView(item),
                _ => unreachable!(),
            })
        }

        "fixed-size-list" => {
            let item_obj: Object<'_> = obj
                .get("item")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("fixed-size-list type requires 'item' field"))?;
            let size_raw: f64 = obj
                .get("size")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("fixed-size-list type requires 'size'"))?;

            let size = parse_u32_number("size", size_raw)?;
            let item = Box::new(parse_ir_field(&item_obj, depth + 1)?);
            Ok(IrType::FixedSizeList(item, size))
        }

        "struct" => {
            let fields_arr: Array<'_> = obj
                .get("fields")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("struct type requires 'fields' array"))?;

            let mut fields = Vec::with_capacity(fields_arr.len() as usize);
            for i in 0..fields_arr.len() {
                let f_obj: Object<'_> = fields_arr
                    .get(i)
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input("struct field entry must be an object"))?;
                fields.push(parse_ir_field(&f_obj, depth + 1)?);
            }

            Ok(IrType::Struct(fields.into_boxed_slice()))
        }

        "map" => {
            let key_obj: Object<'_> = obj
                .get("key")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("map type requires 'key' field"))?;
            let val_obj: Object<'_> = obj
                .get("value")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("map type requires 'value' field"))?;
            let sorted = obj
                .get::<bool>("keysSorted")
                .map_err(as_invalid_input)?
                .unwrap_or(false);

            let entries_name = obj
                .get::<String>("entriesName")
                .map_err(as_invalid_input)?
                .unwrap_or_else(|| "entries".to_owned());
            let entries_meta = match obj
                .get::<Object<'_>>("entriesMetadata")
                .map_err(as_invalid_input)?
            {
                Some(m) => parse_string_map(&m)?,
                None => BTreeMap::new(),
            };

            let key = parse_ir_field(&key_obj, depth + 2)?;
            let value = parse_ir_field(&val_obj, depth + 2)?;
            let map = IrMap::new(entries_name, key, value, sorted).with_entries_meta(entries_meta);
            Ok(IrType::Map(Box::new(map)))
        }

        "dictionary" => {
            let key_str: String = obj
                .get("key")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("dictionary type requires 'key'"))?;
            let val_obj: Object<'_> = obj
                .get("value")
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input("dictionary type requires 'value' DataType"))?;
            let ordered = obj
                .get::<bool>("ordered")
                .map_err(as_invalid_input)?
                .unwrap_or(false);

            let key = parse_dict_key(&key_str).map_err(to_napi_error)?;
            let value = Box::new(parse_ir_type(&val_obj, depth + 1)?);
            Ok(IrType::Dict {
                key,
                value,
                ordered,
            })
        }

        other => Err(invalid_input(format!("Unknown DataType kind {other:?}"))),
    }
}
