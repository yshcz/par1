use napi::bindgen_prelude::Object;
use par1_bridge::io::IoHints;
use par1_bridge::ir::schema::IrSchema;
use par1_bridge::options::{
    parse_field_matching, parse_footer_mode, parse_page_index_policy, parse_utf8_mode,
};
use par1_bridge::reader::{FooterOptions, OpenOptions, ParquetFile, SchemaOptions};
use par1_bridge::schema::parse_time_unit;

use crate::error::{as_invalid_input, invalid_input, to_napi_error};
use crate::schema::{parse_io_hints_js, parse_ir_schema, parse_u64_number};

#[derive(Clone)]
pub(crate) enum SchemaOverride {
    Hint(IrSchema),
    Requested(IrSchema),
}

/// Parsed open configuration combining [`OpenOptions`] and optional post-open
/// schema hint / requested schema.
pub(crate) struct ParsedOpenOptions {
    pub(crate) open: OpenOptions,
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
        schema_override,
    })
}
