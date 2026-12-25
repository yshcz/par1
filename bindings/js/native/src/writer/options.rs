use std::collections::BTreeMap;

use napi::ValueType;
use napi::bindgen_prelude::{Either, FromNapiValue, Null, Object, Unknown};
use par1_bridge::DEFAULT_CHUNK_SIZE;
use par1_bridge::ir::schema::{IrSchema, ir_to_parquet_schema};
use par1_bridge::options::{
    parse_compression, parse_data_page_version, parse_encoding, parse_statistics_level,
};
use par1_bridge::writer::{BloomFilterOptions, ColumnOptions, WriteOptions};

use crate::error::{as_invalid_input, invalid_input, to_napi_error};
use crate::schema::{parse_i32_number, parse_u64_number, parse_usize_number};

/// Parsed writer configuration combining `par1_writer::WriteOptions` with
/// binding-level execution controls.
pub(crate) struct ParsedWriteOptions {
    pub(crate) write: WriteOptions,
    pub(crate) parallel_columns: bool,
    pub(crate) chunk_bytes: usize,
}

fn get_nullable_usize(obj: &Object<'_>, key: &str) -> napi::Result<Option<Option<usize>>> {
    match obj
        .get::<Either<f64, Null>>(key)
        .map_err(as_invalid_input)?
    {
        Some(Either::A(v)) => Ok(Some(Some(parse_usize_number(key, v)?))),
        Some(Either::B(_)) => Ok(Some(None)),
        None => Ok(None),
    }
}

fn parse_bloom_filter(val: Either<bool, Object<'_>>) -> napi::Result<Option<BloomFilterOptions>> {
    match val {
        Either::A(false) => Ok(None),
        Either::A(true) => Ok(Some(BloomFilterOptions::new())),
        Either::B(obj) => {
            let mut opts = BloomFilterOptions::new();
            if let Some(fpp) = obj.get::<f64>("fpp").map_err(as_invalid_input)? {
                if !fpp.is_finite() {
                    return Err(invalid_input("bloomFilter.fpp must be a finite number"));
                }
                opts = opts.with_fpp(fpp);
            }
            if let Some(ndv) = obj.get::<f64>("ndv").map_err(as_invalid_input)? {
                opts = opts.with_ndv(parse_u64_number("bloomFilter.ndv", ndv)?);
            }
            opts.validate().map_err(to_napi_error)?;
            Ok(Some(opts))
        }
    }
}

fn apply_column_options(mut col: ColumnOptions, obj: &Object<'_>) -> napi::Result<ColumnOptions> {
    if let Some(ver) = obj
        .get::<String>("dataPageVersion")
        .map_err(as_invalid_input)?
    {
        col = col.with_data_page_version(parse_data_page_version(&ver).map_err(to_napi_error)?);
    }

    let level = match obj
        .get::<f64>("compressionLevel")
        .map_err(as_invalid_input)?
    {
        Some(v) => Some(parse_i32_number("compressionLevel", v)?),
        None => None,
    };
    if let Some(codec) = obj.get::<String>("compression").map_err(as_invalid_input)? {
        col = col.with_compression(parse_compression(&codec, level).map_err(to_napi_error)?);
    } else if level.is_some() {
        return Err(invalid_input(
            "compressionLevel requires 'compression' to be specified",
        ));
    }

    if let Some(enc) = obj.get::<String>("encoding").map_err(as_invalid_input)? {
        col = col.with_encoding(parse_encoding(&enc).map_err(to_napi_error)?);
    }
    if let Some(dict) = obj.get::<bool>("dictionary").map_err(as_invalid_input)? {
        col = col.with_dictionary(dict);
    }

    if let Some(bytes) = obj
        .get::<f64>("dictionaryPageBytes")
        .map_err(as_invalid_input)?
    {
        col = col.with_dictionary_page_bytes(parse_usize_number("dictionaryPageBytes", bytes)?);
    }
    if let Some(bytes) = obj.get::<f64>("dataPageBytes").map_err(as_invalid_input)? {
        col = col.with_data_page_bytes(parse_usize_number("dataPageBytes", bytes)?);
    }
    if let Some(rows) = obj.get::<f64>("dataPageRows").map_err(as_invalid_input)? {
        col = col.with_data_page_rows(parse_usize_number("dataPageRows", rows)?);
    }

    if let Some(stats) = obj.get::<String>("statistics").map_err(as_invalid_input)? {
        col = col.with_statistics(parse_statistics_level(&stats).map_err(to_napi_error)?);
    }
    if let Some(phs) = obj
        .get::<bool>("pageHeaderStatistics")
        .map_err(as_invalid_input)?
    {
        col = col.with_page_header_statistics(phs);
    }
    if let Some(bf) = obj
        .get::<Either<bool, Object<'_>>>("bloomFilter")
        .map_err(as_invalid_input)?
    {
        col = col.with_bloom_filter(parse_bloom_filter(bf)?);
    }

    col.validate().map_err(to_napi_error)?;
    Ok(col)
}

/// Resolves a JS `columns` override key (`"embedding"`, `"nested.code"`, or a
/// literal dotted top-level field `"user.id"`) into matching Parquet leaf paths.
///
/// Exact top-level field names take precedence over dotted splitting, and
/// group/container prefixes expand to every descendant leaf path so overrides
/// on `list`, `fixed-size-list`, `struct`, and `map` columns apply instead of
/// being silently ignored.
fn resolve_column_override_paths(
    key: &str,
    schema: &IrSchema,
    leaf_paths: &[Vec<String>],
) -> Vec<(usize, Vec<String>)> {
    let has_exact_root = schema.fields().iter().any(|f| f.name() == key);
    let prefix: Vec<&str> = if has_exact_root {
        vec![key]
    } else {
        key.split('.').collect()
    };

    let mut matched = Vec::new();
    for leaf in leaf_paths {
        if leaf.len() >= prefix.len()
            && leaf
                .iter()
                .zip(prefix.iter())
                .all(|(seg, p)| seg.as_str() == *p)
        {
            matched.push((prefix.len(), leaf.clone()));
        }
    }
    matched
}

/// Parses JS `WriteOptions` into [`ParsedWriteOptions`], resolving per-column
/// overrides against `schema` and propagating `schema.metadata()` into file
/// key-value metadata.
pub(crate) fn parse_write_options(
    obj: Option<Object<'_>>,
    schema: &IrSchema,
) -> napi::Result<ParsedWriteOptions> {
    let mut write = WriteOptions::new().with_validate_decimal_precision(true);

    // Forward schema-level metadata first so explicit `keyValueMetadata` can
    // override or append cleanly.
    for (k, v) in schema.metadata() {
        write = write.with_metadata(k.clone(), Some(v.clone()));
    }

    let Some(obj) = obj else {
        return Ok(ParsedWriteOptions {
            write,
            parallel_columns: false,
            chunk_bytes: DEFAULT_CHUNK_SIZE,
        });
    };

    let defaults = apply_column_options(ColumnOptions::new(), &obj)?;
    write = write.with_column_defaults(defaults);

    if let Some(val) = get_nullable_usize(&obj, "maxRowGroupRows")? {
        write = write.with_max_row_group_rows(val);
    }
    if let Some(val) = get_nullable_usize(&obj, "maxRowGroupBytes")? {
        write = write.with_max_row_group_bytes(val);
    }

    if let Some(enabled) = obj.get::<bool>("pageChecksums").map_err(as_invalid_input)? {
        write = write.with_page_checksums(enabled);
    }
    if let Some(enabled) = obj.get::<bool>("offsetIndex").map_err(as_invalid_input)? {
        write = write.with_offset_index(enabled);
    }
    if let Some(enabled) = obj
        .get::<bool>("bloomFilterForDictionary")
        .map_err(as_invalid_input)?
    {
        write = write.with_bloom_filter_for_dictionary(enabled);
    }

    if let Some(val) = get_nullable_usize(&obj, "statisticsTruncateLength")? {
        write = write.with_statistics_truncate_length(val);
    }
    if let Some(val) = get_nullable_usize(&obj, "columnIndexTruncateLength")? {
        write = write.with_column_index_truncate_length(val);
    }
    if let Some(enabled) = obj
        .get::<bool>("rowGroupDistinctCounts")
        .map_err(as_invalid_input)?
    {
        write = write.with_row_group_distinct_counts(enabled);
    }

    let coerce_types = obj
        .get::<bool>("coerceTypes")
        .map_err(as_invalid_input)?
        .unwrap_or(false);
    write = write.with_coerce_types(coerce_types);

    if let Some(created_by) = obj.get::<String>("createdBy").map_err(as_invalid_input)? {
        write = write.with_created_by(created_by);
    }
    if let Some(kv_obj) = obj
        .get::<Object<'_>>("keyValueMetadata")
        .map_err(as_invalid_input)?
    {
        for key in Object::keys(&kv_obj).map_err(as_invalid_input)? {
            let val: Option<Either<String, Null>> = kv_obj.get(&key).map_err(as_invalid_input)?;
            let mapped = match val {
                Some(Either::A(s)) => Some(s),
                Some(Either::B(_)) | None => None,
            };
            write = write.with_metadata(key, mapped);
        }
    }

    if let Some(cols_obj) = obj.get::<Object<'_>>("columns").map_err(as_invalid_input)? {
        let parquet_schema =
            ir_to_parquet_schema(schema, coerce_types, None).map_err(to_napi_error)?;
        let leaf_paths: Vec<Vec<String>> = parquet_schema
            .columns()
            .iter()
            .map(|c| c.path().parts().to_vec())
            .collect();

        // Collect (specificity, col_obj, matched_paths) and apply shallower
        // group overrides before deeper leaf overrides, merging overlapping
        // settings onto the same ColumnOptions entry per leaf path.
        let mut entries: Vec<(usize, Object<'_>, Vec<Vec<String>>)> = Vec::new();
        for key in Object::keys(&cols_obj).map_err(as_invalid_input)? {
            let raw_val: Option<Unknown<'_>> = cols_obj.get(&key).map_err(as_invalid_input)?;
            let Some(val) = raw_val else {
                continue;
            };
            if matches!(
                val.get_type().map_err(as_invalid_input)?,
                ValueType::Undefined | ValueType::Null
            ) {
                continue;
            }

            let col_obj = Object::from_unknown(val).map_err(|_| {
                invalid_input(format!(
                    "Column write options for {key:?} must be an object"
                ))
            })?;
            // Validate standalone options up front even before merging.
            let _ = apply_column_options(ColumnOptions::new(), &col_obj)?;
            let matches = resolve_column_override_paths(&key, schema, &leaf_paths);
            if matches.is_empty() {
                return Err(invalid_input(format!(
                    "Column write options key {key:?} does not match any column in schema"
                )));
            }
            let depth = matches[0].0;
            let paths = matches.into_iter().map(|(_, p)| p).collect();
            entries.push((depth, col_obj, paths));
        }
        entries.sort_by_key(|(depth, _, _)| *depth);
        let mut merged: BTreeMap<Vec<String>, ColumnOptions> = BTreeMap::new();
        for (_, col_obj, paths) in entries {
            for path in paths {
                let base = merged.remove(&path).unwrap_or_default();
                let updated = apply_column_options(base, &col_obj)?;
                merged.insert(path, updated);
            }
        }

        for (path, col_opts) in merged {
            write = write.with_column(path, col_opts);
        }
    }

    let parallel_columns = obj
        .get::<bool>("parallelColumns")
        .map_err(as_invalid_input)?
        .unwrap_or(false);
    let chunk_bytes = match obj.get::<f64>("chunkBytes").map_err(as_invalid_input)? {
        Some(v) => {
            let n = parse_usize_number("chunkBytes", v)?;
            if n == 0 {
                return Err(invalid_input("chunkBytes must be at least 1"));
            }
            n
        }
        None => DEFAULT_CHUNK_SIZE,
    };

    write.validate().map_err(to_napi_error)?;
    Ok(ParsedWriteOptions {
        write,
        parallel_columns,
        chunk_bytes,
    })
}
