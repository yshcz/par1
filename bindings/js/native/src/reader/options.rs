use std::ops::Range;

use napi::bindgen_prelude::{
    Array, BigInt, BigUint64Array, Either, FromNapiValue, Object, Unknown,
};
use napi::{JsValue, ValueType};
use par1_bridge::FilterSchema;
use par1_bridge::io::IoHints;
use par1_bridge::ir::schema::IrSchema;
use par1_bridge::options::{
    parse_fetch_policy, parse_field_matching, parse_footer_mode, parse_page_index_policy,
    parse_utf8_mode,
};
use par1_bridge::reader::{
    Columns, FooterOptions, GroupRows, OpenOptions, ParquetFile, PruningOptions, Rows, ScanOptions,
    SchemaOptions, VirtualColumn,
};
use par1_bridge::schema::parse_time_unit;

use crate::error::{as_invalid_input, invalid_input, to_napi_error};
use crate::reader::filter::{
    parse_column_selector, parse_filter_expr, resolve_column_name_or_path,
};
use crate::schema::{
    parse_i64_number, parse_io_hints_js, parse_ir_schema, parse_u64_number, parse_usize_number,
};

#[derive(Clone)]
pub(crate) enum SchemaOverride {
    Hint(IrSchema),
    Requested(IrSchema),
}

/// Parsed open configuration combining [`OpenOptions`], effective [`IoHints`],
/// and optional post-open schema hint / requested schema.
pub(crate) struct ParsedOpenOptions {
    pub(crate) open: OpenOptions,
    pub(crate) io_hints: IoHints,
    pub(crate) schema_override: Option<SchemaOverride>,
}

impl ParsedOpenOptions {
    pub(crate) fn apply_schema_override(
        file: ParquetFile,
        override_: Option<&SchemaOverride>,
    ) -> napi::Result<ParquetFile> {
        match override_ {
            None => Ok(file),
            Some(SchemaOverride::Hint(hint)) => file.with_schema_hint(hint).map_err(to_napi_error),
            Some(SchemaOverride::Requested(req)) => {
                file.with_requested_schema(req).map_err(to_napi_error)
            }
        }
    }
}

/// Parses JS `OpenOptions` into [`ParsedOpenOptions`].
pub(crate) fn parse_open_options(
    obj: Option<Object<'_>>,
    default_hints: IoHints,
) -> napi::Result<ParsedOpenOptions> {
    let Some(obj) = obj else {
        return Ok(ParsedOpenOptions {
            open: OpenOptions::default().with_io_hints(default_hints),
            io_hints: default_hints,
            schema_override: None,
        });
    };

    let io_hints = parse_io_hints_js(obj.get("ioHints").map_err(as_invalid_input)?, default_hints)?;
    let mut footer = FooterOptions::default().with_io_hints(io_hints);
    if let Some(mode) = obj.get::<String>("footerMode").map_err(as_invalid_input)? {
        footer = footer.with_footer_mode(parse_footer_mode(&mode).map_err(to_napi_error)?);
    }
    if let Some(size_hint) = obj.get::<f64>("footerSizeHint").map_err(as_invalid_input)? {
        footer = footer.with_footer_size_hint(parse_u64_number("footerSizeHint", size_hint)?);
    }

    let mut schema = SchemaOptions::default();
    if let Some(mode) = obj.get::<String>("utf8Mode").map_err(as_invalid_input)? {
        schema = schema.with_utf8_mode(parse_utf8_mode(&mode).map_err(to_napi_error)?);
    }
    if let Some(b) = obj
        .get::<bool>("binaryAsString")
        .map_err(as_invalid_input)?
    {
        schema = schema.with_binary_as_string(b);
    }
    if let Some(b) = obj
        .get::<bool>("forceViewTypes")
        .map_err(as_invalid_input)?
    {
        schema = schema.with_force_view_types(b);
    }

    if let Some(unit) = obj
        .get::<String>("int96TimeUnit")
        .map_err(as_invalid_input)?
    {
        schema = schema.with_int96_time_unit(parse_time_unit(&unit).map_err(to_napi_error)?);
    }
    if let Some(tz) = obj
        .get::<String>("int96Timezone")
        .map_err(as_invalid_input)?
    {
        schema = schema.with_int96_timezone(tz);
    }
    if let Some(fm) = obj
        .get::<String>("fieldMatching")
        .map_err(as_invalid_input)?
    {
        schema = schema.with_field_matching(parse_field_matching(&fm).map_err(to_napi_error)?);
    }

    let hint_obj = obj
        .get::<Object<'_>>("schemaHint")
        .map_err(as_invalid_input)?;
    let req_obj = obj
        .get::<Object<'_>>("requestedSchema")
        .map_err(as_invalid_input)?;
    if hint_obj.is_some() && req_obj.is_some() {
        return Err(invalid_input(
            "OpenOptions accepts at most one of 'schemaHint' or 'requestedSchema'",
        ));
    }

    let schema_override = if let Some(h) = hint_obj {
        Some(SchemaOverride::Hint(parse_ir_schema(&h)?))
    } else if let Some(r) = req_obj {
        Some(SchemaOverride::Requested(parse_ir_schema(&r)?))
    } else {
        None
    };

    let mut open = OpenOptions::default()
        .with_footer(footer)
        .with_schema(schema);
    if let Some(policy) = obj.get::<String>("pageIndex").map_err(as_invalid_input)? {
        open = open.with_page_index(parse_page_index_policy(&policy).map_err(to_napi_error)?);
    }

    Ok(ParsedOpenOptions {
        open,
        io_hints,
        schema_override,
    })
}

/// Parses JS `ScanOptions` into `(ScanOptions, effective_io_hints, prefetch_budget_bytes)`.
pub(crate) fn parse_scan_options(
    obj: Option<Object<'_>>,
    file: &ParquetFile,
    default_hints: IoHints,
) -> napi::Result<(ScanOptions, IoHints, Option<u64>)> {
    let Some(obj) = obj else {
        return Ok((
            ScanOptions::new().with_io_hints(default_hints),
            default_hints,
            None,
        ));
    };

    let io_hints = parse_io_hints_js(obj.get("ioHints").map_err(as_invalid_input)?, default_hints)?;
    let mut scan = ScanOptions::new().with_io_hints(io_hints);

    let virtual_columns = match obj
        .get::<Object<'_>>("virtualColumns")
        .map_err(as_invalid_input)?
    {
        Some(vc_obj) => parse_virtual_columns(&vc_obj)?,
        None => Vec::new(),
    };
    if !virtual_columns.is_empty() {
        scan = scan.with_virtual_columns(virtual_columns.clone());
    }

    if let Some(cols_arr) = obj.get::<Array<'_>>("columns").map_err(as_invalid_input)? {
        scan = scan.with_columns(parse_columns(&cols_arr, file, &virtual_columns)?);
    }

    if let Some(filter_obj) = obj.get::<Object<'_>>("filter").map_err(as_invalid_input)? {
        let filter_schema = FilterSchema::new(file, &virtual_columns);
        let expr = parse_filter_expr(&filter_obj, &filter_schema)?;
        let lowered = filter_schema.lower(&expr).map_err(to_napi_error)?;
        scan = scan.with_filters(lowered);
    }

    if let Some(rows_obj) = obj.get::<Object<'_>>("rows").map_err(as_invalid_input)? {
        scan = scan.with_rows(parse_rows(&rows_obj, file)?);
    }

    if let Some(limit) = obj.get::<f64>("limit").map_err(as_invalid_input)? {
        scan = scan.with_limit(parse_usize_number("limit", limit)?);
    }
    if let Some(offset) = obj.get::<f64>("offset").map_err(as_invalid_input)? {
        scan = scan.with_offset(parse_usize_number("offset", offset)?);
    }

    if let Some(batch_size) = obj.get::<f64>("batchSize").map_err(as_invalid_input)? {
        scan = scan.with_batch_size(parse_usize_number("batchSize", batch_size)?);
    }
    if let Some(batch_bytes) = obj.get::<f64>("batchBytes").map_err(as_invalid_input)? {
        scan = scan.with_batch_bytes(parse_usize_number("batchBytes", batch_bytes)?);
    }

    if let Some(window_bytes) = obj.get::<f64>("windowBytes").map_err(as_invalid_input)? {
        scan = scan.with_window_bytes(parse_usize_number("windowBytes", window_bytes)?);
    }
    if let Some(policy) = obj.get::<String>("fetchPolicy").map_err(as_invalid_input)? {
        scan = scan.with_fetch_policy(parse_fetch_policy(&policy).map_err(to_napi_error)?);
    }
    let mut prefetch_budget = None;

    if let Some(prefetch_bytes) = obj.get::<f64>("prefetchBytes").map_err(as_invalid_input)? {
        let bytes = parse_u64_number("prefetchBytes", prefetch_bytes)?;
        prefetch_budget = Some(bytes);
        scan = scan.with_prefetch_bytes(bytes);
    }

    if let Some(verify) = obj
        .get::<bool>("verifyChecksums")
        .map_err(as_invalid_input)?
    {
        scan = scan.with_verify_checksums(verify);
    }

    if let Some(pruning_obj) = obj.get::<Object<'_>>("pruning").map_err(as_invalid_input)? {
        let mut pruning = PruningOptions::ALL;
        if let Some(v) = pruning_obj
            .get::<bool>("rowGroupStats")
            .map_err(as_invalid_input)?
        {
            pruning.row_group_stats = v;
        }
        if let Some(v) = pruning_obj
            .get::<bool>("pageIndex")
            .map_err(as_invalid_input)?
        {
            pruning.page_index = v;
        }
        if let Some(v) = pruning_obj
            .get::<bool>("bloomFilters")
            .map_err(as_invalid_input)?
        {
            pruning.bloom_filters = v;
        }
        if let Some(v) = pruning_obj
            .get::<bool>("dictionaryPages")
            .map_err(as_invalid_input)?
        {
            pruning.dictionary_pages = v;
        }

        scan = scan.with_pruning(pruning);
    }

    Ok((scan, io_hints, prefetch_budget))
}

fn parse_columns(
    arr: &Array<'_>,
    file: &ParquetFile,
    virtual_columns: &[VirtualColumn],
) -> napi::Result<Columns> {
    let len = arr.len();
    if len == 0 {
        return Ok(Columns::None);
    }

    let mut selectors = Vec::with_capacity(len as usize);
    for i in 0..len {
        let item: Unknown<'_> = arr
            .get(i)
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input("Columns array element cannot be empty"))?;

        match item.get_type().map_err(as_invalid_input)? {
            ValueType::String => {
                let s = item
                    .coerce_to_string()
                    .map_err(as_invalid_input)?
                    .into_utf8()
                    .map_err(as_invalid_input)?
                    .into_owned()
                    .map_err(as_invalid_input)?;
                selectors.push(resolve_column_name_or_path(s, file, virtual_columns));
            }
            ValueType::Object => {
                let obj = Object::from_unknown(item).map_err(as_invalid_input)?;
                selectors.push(parse_column_selector(&obj, file, virtual_columns)?);
            }
            other => {
                return Err(invalid_input(format!(
                    "Column entry must be a string or selector object, got {other:?}"
                )));
            }
        }
    }

    Ok(Columns::Selectors(selectors))
}

fn parse_virtual_column_spec(
    name: String,
    kind: &str,
    offset: Option<f64>,
) -> napi::Result<VirtualColumn> {
    match kind {
        "rowNumber" | "row-number" => match offset {
            Some(off) => Ok(VirtualColumn::row_number_with_offset(
                name,
                parse_i64_number("Virtual column offset", off)?,
            )),
            None => Ok(VirtualColumn::row_number(name)),
        },
        "rowGroupIndex" | "row-group-index" => Ok(VirtualColumn::row_group_index(name)),
        other => Err(invalid_input(format!(
            "Unknown virtual column kind {other:?} for {name:?}"
        ))),
    }
}

fn parse_virtual_columns(obj: &Object<'_>) -> napi::Result<Vec<VirtualColumn>> {
    let keys = Object::keys(obj).map_err(as_invalid_input)?;
    let mut out = Vec::with_capacity(keys.len());

    for name in keys {
        let spec: Either<String, Object<'_>> = obj
            .get(&name)
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input(format!("Missing virtual column spec for {name:?}")))?;

        let vc = match spec {
            Either::A(kind) => parse_virtual_column_spec(name, &kind, None)?,
            Either::B(spec_obj) => {
                let kind: String =
                    spec_obj
                        .get("kind")
                        .map_err(as_invalid_input)?
                        .ok_or_else(|| {
                            invalid_input(format!("Virtual column {name:?} requires string 'kind'"))
                        })?;
                let offset = spec_obj.get::<f64>("offset").map_err(as_invalid_input)?;
                parse_virtual_column_spec(name, &kind, offset)?
            }
        };
        out.push(vc);
    }

    Ok(out)
}

fn get_opt_u64_list(obj: &Object<'_>, key: &str, name: &str) -> napi::Result<Option<Vec<u64>>> {
    match obj.get::<Unknown<'_>>(key).map_err(as_invalid_input)? {
        Some(val)
            if !matches!(
                val.get_type().map_err(as_invalid_input)?,
                ValueType::Undefined | ValueType::Null
            ) =>
        {
            Ok(Some(parse_u64_list(val, name)?))
        }
        _ => Ok(None),
    }
}

fn parse_u64_list(val: Unknown<'_>, name: &str) -> napi::Result<Vec<u64>> {
    if let Ok(typed) = BigUint64Array::from_unknown(val) {
        return Ok(typed.as_ref().to_vec());
    }

    let arr = Array::from_unknown(val).map_err(|_| {
        invalid_input(format!(
            "{name} must be an array of integers or BigUint64Array"
        ))
    })?;
    let mut out = Vec::with_capacity(arr.len() as usize);

    for i in 0..arr.len() {
        let item: Unknown<'_> = arr
            .get(i)
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input(format!("{name} contains missing entry")))?;

        match item.get_type().map_err(as_invalid_input)? {
            ValueType::Number => {
                out.push(parse_u64_number(
                    name,
                    f64::from_unknown(item).map_err(as_invalid_input)?,
                )?);
            }
            ValueType::BigInt => {
                let (sign_bit, v, lossless) = BigInt::from_unknown(item)
                    .map_err(as_invalid_input)?
                    .get_u64();
                if sign_bit || !lossless {
                    return Err(invalid_input(format!(
                        "{name} entry must be a non-negative 64-bit integer"
                    )));
                }
                out.push(v);
            }
            other => {
                return Err(invalid_input(format!(
                    "{name} entries must be integers or bigints, got {other:?}"
                )));
            }
        }
    }

    Ok(out)
}

fn parse_u64_ranges(arr: &Array<'_>, name: &str) -> napi::Result<Vec<Range<u64>>> {
    let mut out = Vec::with_capacity(arr.len() as usize);
    for i in 0..arr.len() {
        let pair: Array<'_> = arr
            .get(i)
            .map_err(as_invalid_input)?
            .ok_or_else(|| invalid_input(format!("{name} entry must be a [start, end] tuple")))?;
        if pair.len() != 2 {
            return Err(invalid_input(format!(
                "{name} entry must be a 2-element [start, end] tuple"
            )));
        }

        let start = parse_u64_number(
            name,
            pair.get::<f64>(0)
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input(format!("{name} range start must be a number")))?,
        )?;
        let end = parse_u64_number(
            name,
            pair.get::<f64>(1)
                .map_err(as_invalid_input)?
                .ok_or_else(|| invalid_input(format!("{name} range end must be a number")))?,
        )?;
        out.push(start..end);
    }

    Ok(out)
}

fn validate_and_sort_indices(
    mut list: Vec<u64>,
    file_rows: u64,
    name: &str,
) -> napi::Result<Vec<u64>> {
    for &idx in &list {
        if idx >= file_rows {
            return Err(invalid_input(format!(
                "{name} entry {idx} is out of bounds for file with {file_rows} rows"
            )));
        }
    }

    if !list.is_sorted() {
        list.sort_unstable();
    }

    Ok(list)
}

fn slice_sorted_indices(sorted: &[u64], rg_start: u64, rg_end: u64) -> Vec<usize> {
    let lo = sorted.partition_point(|&i| i < rg_start);
    let hi = sorted.partition_point(|&i| i < rg_end);
    sorted[lo..hi]
        .iter()
        .map(|&i| (i - rg_start) as usize)
        .collect()
}

fn intersect_ranges(ranges: &[Range<u64>], rg_start: u64, rg_end: u64) -> Vec<Range<usize>> {
    ranges
        .iter()
        .filter_map(|r| {
            let s = r.start.max(rg_start);
            let e = r.end.min(rg_end);
            (s < e).then_some((s - rg_start) as usize..(e - rg_start) as usize)
        })
        .collect()
}

fn parse_rows(obj: &Object<'_>, file: &ParquetFile) -> napi::Result<Rows> {
    let row_groups = match obj
        .get::<Array<'_>>("rowGroups")
        .map_err(as_invalid_input)?
    {
        Some(arr) => {
            let mut rgs = Vec::with_capacity(arr.len() as usize);
            for i in 0..arr.len() {
                let rg_num = arr
                    .get::<f64>(i)
                    .map_err(as_invalid_input)?
                    .ok_or_else(|| invalid_input("rowGroups entries must be integers"))?;
                rgs.push(parse_usize_number("rowGroups", rg_num)?);
            }
            Some(rgs)
        }
        None => None,
    };

    let indices = get_opt_u64_list(obj, "indices", "rows.indices")?;
    let exclude_indices = get_opt_u64_list(obj, "excludeIndices", "rows.excludeIndices")?;
    let ranges = match obj.get::<Array<'_>>("ranges").map_err(as_invalid_input)? {
        Some(arr) => Some(parse_u64_ranges(&arr, "rows.ranges")?),
        None => None,
    };
    let exclude_ranges = match obj
        .get::<Array<'_>>("excludeRanges")
        .map_err(as_invalid_input)?
    {
        Some(arr) => Some(parse_u64_ranges(&arr, "rows.excludeRanges")?),
        None => None,
    };

    let selector_count = usize::from(indices.is_some())
        + usize::from(exclude_indices.is_some())
        + usize::from(ranges.is_some())
        + usize::from(exclude_ranges.is_some());

    if selector_count > 1 {
        return Err(invalid_input(
            "rows accepts at most one of indices, excludeIndices, ranges, or excludeRanges (optionally combined with rowGroups)",
        ));
    }

    if let Some(rgs) = row_groups {
        if selector_count == 0 {
            return Ok(Rows::row_groups(rgs));
        }

        let footer = file.footer();
        let file_rows = u64::try_from(footer.num_rows()).unwrap_or(0);
        let sorted_inc = match indices {
            Some(list) => Some(validate_and_sort_indices(list, file_rows, "rows.indices")?),
            None => None,
        };
        let sorted_exc = match exclude_indices {
            Some(list) => Some(validate_and_sort_indices(
                list,
                file_rows,
                "rows.excludeIndices",
            )?),
            None => None,
        };

        let mut builder = Rows::builder();
        for rg_idx in rgs {
            let rg = footer.row_group(rg_idx).map_err(to_napi_error)?;
            let rg_start = rg.row_index_offset().map_err(to_napi_error)? as u64;
            let rg_end = rg_start.saturating_add(rg.num_rows() as u64);

            let group_rows = if let Some(ref inc) = sorted_inc {
                GroupRows::indices(slice_sorted_indices(inc, rg_start, rg_end))
            } else if let Some(ref exc) = sorted_exc {
                GroupRows::exclude_indices(slice_sorted_indices(exc, rg_start, rg_end))
            } else if let Some(ref rgs_inc) = ranges {
                GroupRows::ranges(intersect_ranges(rgs_inc, rg_start, rg_end))
            } else if let Some(ref rgs_exc) = exclude_ranges {
                GroupRows::exclude_ranges(intersect_ranges(rgs_exc, rg_start, rg_end))
            } else {
                GroupRows::all()
            };
            builder.push_row_group(rg_idx, group_rows);
        }
        return Ok(builder.build());
    }

    if let Some(inc) = indices {
        return Ok(Rows::indices(inc));
    }
    if let Some(exc) = exclude_indices {
        return Ok(Rows::exclude_indices(exc));
    }
    if let Some(rgs_inc) = ranges {
        return Ok(Rows::ranges(rgs_inc));
    }
    if let Some(rgs_exc) = exclude_ranges {
        return Ok(Rows::exclude_ranges(rgs_exc));
    }

    Ok(Rows::all())
}
