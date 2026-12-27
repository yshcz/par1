//! Parsing and validation for `#[parquet(...)]` attributes.
//!
//! Converts raw `syn::Attribute`s into validated [`ContainerAttrs`],
//! [`VariantAttrs`], and [`FieldAttrs`] before [`crate::expand`] runs.

use proc_macro2::Span;
use syn::parse::{Parse, ParseStream};
use syn::spanned::Spanned;
use syn::{
    Attribute, Error, Expr, Ident, LitFloat, LitInt, LitStr, Path, Result, Token, parenthesized,
};

/// Container-level `rename_all` casing strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenameRule {
    Lower,
    Upper,
    Pascal,
    Camel,
    Snake,
    ScreamingSnake,
    Kebab,
}

impl RenameRule {
    fn parse(lit: &LitStr) -> Result<Self> {
        match lit.value().as_str() {
            "lowercase" => Ok(Self::Lower),
            "UPPERCASE" => Ok(Self::Upper),
            "PascalCase" => Ok(Self::Pascal),
            "camelCase" => Ok(Self::Camel),
            "snake_case" => Ok(Self::Snake),
            "SCREAMING_SNAKE_CASE" => Ok(Self::ScreamingSnake),
            "kebab-case" => Ok(Self::Kebab),
            other => Err(Error::new(
                lit.span(),
                format!(
                    "unknown rename_all rule {other:?}; expected one of: \
                     lowercase, UPPERCASE, PascalCase, camelCase, snake_case, \
                     SCREAMING_SNAKE_CASE, kebab-case"
                ),
            )),
        }
    }

    pub fn apply(self, name: &str) -> String {
        let words = split_words(name);
        match self {
            Self::Lower => words.join(""),
            Self::Upper => words.join("").to_uppercase(),
            Self::Snake => words.join("_"),
            Self::ScreamingSnake => words.join("_").to_uppercase(),
            Self::Kebab => words.join("-"),
            Self::Pascal => words.iter().map(|w| capitalize(w)).collect(),
            Self::Camel => {
                let mut out = String::new();
                for (i, w) in words.iter().enumerate() {
                    if i == 0 {
                        out.push_str(w);
                    } else {
                        out.push_str(&capitalize(w));
                    }
                }
                out
            }
        }
    }
}

fn capitalize(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

fn split_words(input: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut prev_lower_or_digit = false;
    for ch in input.chars() {
        if ch == '_' || ch == '-' {
            if !current.is_empty() {
                words.push(std::mem::take(&mut current));
            }
            prev_lower_or_digit = false;
            continue;
        }
        if ch.is_uppercase() && prev_lower_or_digit && !current.is_empty() {
            words.push(std::mem::take(&mut current));
        }
        for lower in ch.to_lowercase() {
            current.push(lower);
        }
        prev_lower_or_digit = ch.is_lowercase() || ch.is_ascii_digit();
    }
    if !current.is_empty() {
        words.push(current);
    }
    words
}

/// One entry inside `#[parquet(sort_by(...))]`.
pub struct SortItem {
    pub path: Vec<Ident>,
    pub descending: bool,
    pub nulls_first: bool,
    pub span: Span,
}

impl Parse for SortItem {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let first: Ident = input.parse()?;
        let span = first.span();
        let mut path = vec![first];
        while input.peek(Token![.]) {
            let _: Token![.] = input.parse()?;
            path.push(input.parse()?);
        }
        let mut descending = false;
        let mut nulls_first = false;
        let mut seen_dir = false;
        let mut seen_nulls = false;
        while input.peek(Ident) {
            let kw: Ident = input.parse()?;
            match kw.to_string().as_str() {
                "asc" => {
                    if seen_dir {
                        return Err(Error::new(kw.span(), "duplicate sort direction"));
                    }
                    seen_dir = true;
                    descending = false;
                }
                "desc" => {
                    if seen_dir {
                        return Err(Error::new(kw.span(), "duplicate sort direction"));
                    }
                    seen_dir = true;
                    descending = true;
                }
                "nulls_first" => {
                    if seen_nulls {
                        return Err(Error::new(kw.span(), "duplicate nulls order"));
                    }
                    seen_nulls = true;
                    nulls_first = true;
                }
                "nulls_last" => {
                    if seen_nulls {
                        return Err(Error::new(kw.span(), "duplicate nulls order"));
                    }
                    seen_nulls = true;
                    nulls_first = false;
                }
                other => {
                    return Err(Error::new(
                        kw.span(),
                        format!(
                            "unexpected sort modifier {other:?}; expected asc, desc, \
                             nulls_first, or nulls_last"
                        ),
                    ));
                }
            }
        }
        Ok(Self {
            path,
            descending,
            nulls_first,
            span,
        })
    }
}

/// Container-level `#[parquet(...)]` attributes.
pub struct ContainerAttrs {
    pub crate_path: Path,
    pub transparent: bool,
    pub transparent_span: Option<Span>,
    pub rename_all: Option<RenameRule>,
    pub rename_all_span: Option<Span>,
    pub sort_by: Vec<SortItem>,
    pub sort_by_span: Option<Span>,
}

impl Default for ContainerAttrs {
    fn default() -> Self {
        Self {
            crate_path: syn::parse_quote!(::par1::row),
            transparent: false,
            transparent_span: None,
            rename_all: None,
            rename_all_span: None,
            sort_by: Vec::new(),
            sort_by_span: None,
        }
    }
}

impl ContainerAttrs {
    pub fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut out = Self::default();
        let mut crate_path = None;
        let mut sort_by = None;
        for_each_parquet_arg(attrs, |input: ParseStream<'_>| {
            if input.peek(Token![crate]) {
                let kw: Token![crate] = input.parse()?;
                parse_once(
                    &mut crate_path,
                    kw.span(),
                    "duplicate `crate` attribute",
                    || {
                        let _: Token![=] = input.parse()?;
                        if input.peek(LitStr) {
                            input.parse::<LitStr>()?.parse()
                        } else {
                            input.parse()
                        }
                    },
                )
            } else {
                let key: Ident = input.parse()?;
                match key.to_string().as_str() {
                    "transparent" => {
                        if out.transparent {
                            return Err(Error::new(
                                key.span(),
                                "duplicate `transparent` attribute",
                            ));
                        }
                        out.transparent = true;
                        out.transparent_span = Some(key.span());
                        Ok(())
                    }
                    "rename_all" => {
                        parse_once(
                            &mut out.rename_all,
                            key.span(),
                            "duplicate `rename_all` attribute",
                            || {
                                let _: Token![=] = input.parse()?;
                                let lit: LitStr = input.parse()?;
                                RenameRule::parse(&lit)
                            },
                        )?;
                        out.rename_all_span = Some(key.span());
                        Ok(())
                    }
                    "sort_by" => {
                        parse_once(
                            &mut sort_by,
                            key.span(),
                            "duplicate `sort_by` attribute",
                            || {
                                let content;
                                parenthesized!(content in input);
                                let items = content.parse_terminated(SortItem::parse, Token![,])?;
                                if items.is_empty() {
                                    return Err(Error::new(
                                        key.span(),
                                        "`sort_by(...)` requires at least one column",
                                    ));
                                }
                                Ok(items.into_iter().collect())
                            },
                        )?;
                        out.sort_by_span = Some(key.span());
                        Ok(())
                    }
                    other => Err(Error::new(
                        key.span(),
                        format!("unknown container attribute `parquet({other})`"),
                    )),
                }
            }
        })?;
        if let Some(path) = crate_path {
            out.crate_path = path;
        }
        if let Some(items) = sort_by {
            out.sort_by = items;
        }
        Ok(out)
    }
}

/// Variant-level `#[parquet(...)]` attributes on unit enums.
#[derive(Default)]
pub struct VariantAttrs {
    pub rename: Option<String>,
    pub rename_span: Option<Span>,
}

impl VariantAttrs {
    pub fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut out = Self::default();
        for_each_parquet_arg(attrs, |input: ParseStream<'_>| {
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "rename" => {
                    parse_once(
                        &mut out.rename,
                        key.span(),
                        "duplicate `rename` attribute",
                        || {
                            let _: Token![=] = input.parse()?;
                            Ok(input.parse::<LitStr>()?.value())
                        },
                    )?;
                    out.rename_span = Some(key.span());
                    Ok(())
                }
                other => Err(Error::new(
                    key.span(),
                    format!("unknown enum variant attribute `parquet({other})`"),
                )),
            }
        })?;
        Ok(out)
    }
}

/// Default value policy for a missing or skipped field.
pub enum FieldDefault {
    None,
    Trait,
    Expr(Expr),
}

impl FieldDefault {
    pub fn is_some(&self) -> bool {
        !matches!(self, Self::None)
    }
}

/// Geodesic edge interpolation algorithm declared on `#[parquet(geography(...))]`.
#[derive(Clone, Copy)]
pub enum GeoAlgorithmAttr {
    Spherical,
    Vincenty,
    Thomas,
    Andoyer,
    Karney,
}

impl GeoAlgorithmAttr {
    fn parse(lit: &LitStr) -> Result<Self> {
        match lit.value().as_str() {
            "spherical" => Ok(Self::Spherical),
            "vincenty" => Ok(Self::Vincenty),
            "thomas" => Ok(Self::Thomas),
            "andoyer" => Ok(Self::Andoyer),
            "karney" => Ok(Self::Karney),
            other => Err(Error::new(
                lit.span(),
                format!(
                    "unknown geography algorithm {other:?}; expected one of: \
                     \"spherical\", \"vincenty\", \"thomas\", \"andoyer\", or \"karney\""
                ),
            )),
        }
    }
}

/// Logical type annotation declared on a struct field.
#[derive(Clone)]
pub enum LogicalAttr {
    Date,
    TimeMs,
    TimeUs,
    TimeNs,
    TimestampMs,
    TimestampUs,
    TimestampNs,
    Decimal {
        precision: u8,
        scale: i8,
    },
    Float16,
    Uuid,
    Geometry {
        crs: Option<String>,
    },
    Geography {
        crs: Option<String>,
        algorithm: Option<GeoAlgorithmAttr>,
    },
}

impl LogicalAttr {
    fn is_timestamp(&self) -> bool {
        matches!(
            self,
            Self::TimestampMs | Self::TimestampUs | Self::TimestampNs
        )
    }
}

/// Compression override declared on a struct field.
#[derive(Clone, Copy)]
pub enum CompressionAttr {
    Uncompressed,
    Snappy,
    Lz4,
    Lz4Raw,
    Zstd(Option<i32>),
    Gzip(Option<u32>),
    Brotli(Option<u32>),
}

/// Fallback encoding override declared on a struct field.
#[derive(Clone, Copy)]
pub enum EncodingAttr {
    Plain,
    Rle,
    DeltaBinaryPacked,
    DeltaLengthByteArray,
    DeltaByteArray,
    ByteStreamSplit,
}

/// Statistics level override declared on a struct field.
#[derive(Clone, Copy)]
pub enum StatsAttr {
    None,
    Chunk,
    Page,
}

/// Bloom filter override declared on a struct field.
#[derive(Clone, Copy, Default)]
pub struct BloomAttr {
    pub fpp: Option<f64>,
    pub ndv: Option<u64>,
}

/// Field-level `#[parquet(...)]` attributes.
pub struct FieldAttrs {
    pub rename: Option<String>,
    pub rename_span: Option<Span>,
    pub field_id: Option<i32>,
    pub field_id_span: Option<Span>,
    pub default: FieldDefault,
    pub default_span: Option<Span>,
    pub skip: bool,
    pub skip_span: Option<Span>,
    pub logical: Option<LogicalAttr>,
    pub tz: Option<String>,
    pub compression: Option<CompressionAttr>,
    pub encoding: Option<EncodingAttr>,
    pub dictionary: Option<bool>,
    pub bloom: Option<BloomAttr>,
    pub stats: Option<StatsAttr>,
    pub storage_span: Option<Span>,
}

impl Default for FieldAttrs {
    fn default() -> Self {
        Self {
            rename: None,
            rename_span: None,
            field_id: None,
            field_id_span: None,
            default: FieldDefault::None,
            default_span: None,
            skip: false,
            skip_span: None,
            logical: None,
            tz: None,
            compression: None,
            encoding: None,
            dictionary: None,
            bloom: None,
            stats: None,
            storage_span: None,
        }
    }
}

impl FieldAttrs {
    pub fn has_column_settings(&self) -> bool {
        self.compression.is_some()
            || self.encoding.is_some()
            || self.dictionary.is_some()
            || self.bloom.is_some()
            || self.stats.is_some()
    }

    pub fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut out = Self::default();
        let mut tz_span = None;
        for_each_parquet_arg(attrs, |input: ParseStream<'_>| {
            let key: Ident = input.parse()?;
            let span = key.span();
            match key.to_string().as_str() {
                "rename" => {
                    parse_once(
                        &mut out.rename,
                        span,
                        "duplicate `rename` attribute",
                        || {
                            let _: Token![=] = input.parse()?;
                            Ok(input.parse::<LitStr>()?.value())
                        },
                    )?;
                    out.rename_span = Some(span);
                }
                "field_id" => {
                    parse_once(
                        &mut out.field_id,
                        span,
                        "duplicate `field_id` attribute",
                        || {
                            let _: Token![=] = input.parse()?;
                            input.parse::<LitInt>()?.base10_parse()
                        },
                    )?;
                    out.field_id_span = Some(span);
                }
                "default" => {
                    if out.default.is_some() {
                        return Err(Error::new(span, "duplicate `default` attribute"));
                    }
                    if input.peek(Token![=]) {
                        let _: Token![=] = input.parse()?;
                        let expr = match input.parse::<Expr>()? {
                            Expr::Lit(syn::ExprLit {
                                attrs,
                                lit: syn::Lit::Str(lit),
                            }) if attrs.is_empty() => lit.parse::<Expr>()?,
                            Expr::Paren(syn::ExprParen { attrs, expr, .. })
                                if attrs.is_empty()
                                    && matches!(
                                        *expr,
                                        Expr::Lit(syn::ExprLit {
                                            lit: syn::Lit::Str(_),
                                            ..
                                        })
                                    ) =>
                            {
                                *expr
                            }
                            expr => expr,
                        };
                        out.default = FieldDefault::Expr(expr);
                    } else {
                        out.default = FieldDefault::Trait;
                    }
                    out.default_span = Some(span);
                }
                "skip" => {
                    if out.skip {
                        return Err(Error::new(span, "duplicate `skip` attribute"));
                    }
                    out.skip = true;
                    out.skip_span = Some(span);
                }
                "date" => set_once(&mut out.logical, LogicalAttr::Date, span, DUP_LOGICAL)?,
                "time_ms" => set_once(&mut out.logical, LogicalAttr::TimeMs, span, DUP_LOGICAL)?,
                "time_us" => set_once(&mut out.logical, LogicalAttr::TimeUs, span, DUP_LOGICAL)?,
                "time_ns" => set_once(&mut out.logical, LogicalAttr::TimeNs, span, DUP_LOGICAL)?,
                "timestamp_ms" => {
                    set_once(
                        &mut out.logical,
                        LogicalAttr::TimestampMs,
                        span,
                        DUP_LOGICAL,
                    )?;
                }
                "timestamp_us" => {
                    set_once(
                        &mut out.logical,
                        LogicalAttr::TimestampUs,
                        span,
                        DUP_LOGICAL,
                    )?;
                }
                "timestamp_ns" => {
                    set_once(
                        &mut out.logical,
                        LogicalAttr::TimestampNs,
                        span,
                        DUP_LOGICAL,
                    )?;
                }
                "float16" => set_once(&mut out.logical, LogicalAttr::Float16, span, DUP_LOGICAL)?,
                "uuid" => set_once(&mut out.logical, LogicalAttr::Uuid, span, DUP_LOGICAL)?,
                "geometry" => parse_once(&mut out.logical, span, DUP_LOGICAL, || {
                    if input.peek(Token![=]) {
                        return Err(Error::new(
                            span,
                            "use `geometry(crs = \"...\")` instead of `geometry = ...`",
                        ));
                    }
                    let mut crs = None;
                    if input.peek(syn::token::Paren) {
                        let content;
                        parenthesized!(content in input);
                        while !content.is_empty() {
                            let gkey: Ident = content.parse()?;
                            let _: Token![=] = content.parse()?;
                            match gkey.to_string().as_str() {
                                "crs" => parse_once(
                                    &mut crs,
                                    gkey.span(),
                                    "duplicate `crs` in `geometry(...)`",
                                    || {
                                        let lit: LitStr = content.parse()?;
                                        if lit.value().is_empty() {
                                            return Err(Error::new(
                                                lit.span(),
                                                "`crs` must not be empty; omit `crs` for the default OGC:CRS84 CRS",
                                            ));
                                        }
                                        Ok(lit.value())
                                    },
                                )?,
                                "algorithm" => {
                                    return Err(Error::new(
                                        gkey.span(),
                                        "`algorithm` is only valid on `geography(...)`, not `geometry(...)`",
                                    ));
                                }
                                other => {
                                    return Err(Error::new(
                                        gkey.span(),
                                        format!(
                                            "unknown `geometry` option {other:?}; expected `crs`"
                                        ),
                                    ));
                                }
                            }
                            if content.peek(Token![,]) {
                                let _: Token![,] = content.parse()?;
                            } else if !content.is_empty() {
                                return Err(content.error("expected `,` in `geometry(...)`"));
                            }
                        }
                    }
                    Ok(LogicalAttr::Geometry { crs })
                })?,
                "geography" => parse_once(&mut out.logical, span, DUP_LOGICAL, || {
                    if input.peek(Token![=]) {
                        return Err(Error::new(
                            span,
                            "use `geography(crs = \"...\", algorithm = \"...\")` instead of `geography = ...`",
                        ));
                    }
                    let mut crs = None;
                    let mut algorithm = None;
                    if input.peek(syn::token::Paren) {
                        let content;
                        parenthesized!(content in input);
                        while !content.is_empty() {
                            let gkey: Ident = content.parse()?;
                            let _: Token![=] = content.parse()?;
                            match gkey.to_string().as_str() {
                                "crs" => parse_once(
                                    &mut crs,
                                    gkey.span(),
                                    "duplicate `crs` in `geography(...)`",
                                    || {
                                        let lit: LitStr = content.parse()?;
                                        if lit.value().is_empty() {
                                            return Err(Error::new(
                                                lit.span(),
                                                "`crs` must not be empty; omit `crs` for the default OGC:CRS84 CRS",
                                            ));
                                        }
                                        Ok(lit.value())
                                    },
                                )?,
                                "algorithm" => parse_once(
                                    &mut algorithm,
                                    gkey.span(),
                                    "duplicate `algorithm` in `geography(...)`",
                                    || {
                                        let lit: LitStr = content.parse()?;
                                        GeoAlgorithmAttr::parse(&lit)
                                    },
                                )?,
                                other => {
                                    return Err(Error::new(
                                        gkey.span(),
                                        format!(
                                            "unknown `geography` option {other:?}; expected `crs` or `algorithm`"
                                        ),
                                    ));
                                }
                            }
                            if content.peek(Token![,]) {
                                let _: Token![,] = content.parse()?;
                            } else if !content.is_empty() {
                                return Err(content.error("expected `,` in `geography(...)`"));
                            }
                        }
                    }
                    Ok(LogicalAttr::Geography { crs, algorithm })
                })?,
                "decimal" => parse_once(&mut out.logical, span, DUP_LOGICAL, || {
                    let content;
                    parenthesized!(content in input);
                    let p_lit: LitInt = content.parse()?;
                    let _: Token![,] = content.parse()?;
                    let s_lit: LitInt = content.parse()?;
                    if content.peek(Token![,]) {
                        let _: Token![,] = content.parse()?;
                    }
                    if !content.is_empty() {
                        return Err(content.error("expected `decimal(precision, scale)`"));
                    }
                    let precision: u8 = p_lit.base10_parse()?;
                    let scale: i8 = s_lit.base10_parse()?;
                    if precision == 0 || precision > 38 {
                        return Err(Error::new(
                            p_lit.span(),
                            "decimal precision must be in 1..=38",
                        ));
                    }
                    if scale < 0 || (scale as u8) > precision {
                        return Err(Error::new(
                            s_lit.span(),
                            format!("decimal scale must be in 0..={precision}"),
                        ));
                    }
                    Ok(LogicalAttr::Decimal { precision, scale })
                })?,
                "tz" => {
                    parse_once(&mut out.tz, span, "duplicate `tz` attribute", || {
                        let _: Token![=] = input.parse()?;
                        let lit: LitStr = input.parse()?;
                        if lit.value().is_empty() {
                            return Err(Error::new(
                                lit.span(),
                                "`tz` must not be empty; omit `tz` for a timezone-naive timestamp",
                            ));
                        }
                        Ok(lit.value())
                    })?;
                    tz_span = Some(span);
                }
                "uncompressed" => {
                    set_once(
                        &mut out.compression,
                        CompressionAttr::Uncompressed,
                        span,
                        DUP_COMPRESSION,
                    )?;
                    out.storage_span.get_or_insert(span);
                }
                "snappy" => {
                    set_once(
                        &mut out.compression,
                        CompressionAttr::Snappy,
                        span,
                        DUP_COMPRESSION,
                    )?;
                    out.storage_span.get_or_insert(span);
                }
                "lz4" => {
                    set_once(
                        &mut out.compression,
                        CompressionAttr::Lz4,
                        span,
                        DUP_COMPRESSION,
                    )?;
                    out.storage_span.get_or_insert(span);
                }
                "lz4_raw" => {
                    set_once(
                        &mut out.compression,
                        CompressionAttr::Lz4Raw,
                        span,
                        DUP_COMPRESSION,
                    )?;
                    out.storage_span.get_or_insert(span);
                }
                "zstd" => {
                    parse_once(&mut out.compression, span, DUP_COMPRESSION, || {
                        Ok(CompressionAttr::Zstd(parse_opt_level(
                            input,
                            "zstd",
                            -131_072..=22,
                        )?))
                    })?;
                    out.storage_span.get_or_insert(span);
                }
                "gzip" => {
                    parse_once(&mut out.compression, span, DUP_COMPRESSION, || {
                        Ok(CompressionAttr::Gzip(parse_opt_level(
                            input,
                            "gzip",
                            0..=9,
                        )?))
                    })?;
                    out.storage_span.get_or_insert(span);
                }
                "brotli" => {
                    parse_once(&mut out.compression, span, DUP_COMPRESSION, || {
                        Ok(CompressionAttr::Brotli(parse_opt_level(
                            input,
                            "brotli",
                            0..=11,
                        )?))
                    })?;
                    out.storage_span.get_or_insert(span);
                }
                "plain" => {
                    set_once(&mut out.encoding, EncodingAttr::Plain, span, DUP_ENCODING)?;
                    out.storage_span.get_or_insert(span);
                }
                "rle" => {
                    set_once(&mut out.encoding, EncodingAttr::Rle, span, DUP_ENCODING)?;
                    out.storage_span.get_or_insert(span);
                }
                "delta" => {
                    set_once(
                        &mut out.encoding,
                        EncodingAttr::DeltaBinaryPacked,
                        span,
                        DUP_ENCODING,
                    )?;
                    out.storage_span.get_or_insert(span);
                }
                "delta_length" => {
                    set_once(
                        &mut out.encoding,
                        EncodingAttr::DeltaLengthByteArray,
                        span,
                        DUP_ENCODING,
                    )?;
                    out.storage_span.get_or_insert(span);
                }
                "delta_byte_array" => {
                    set_once(
                        &mut out.encoding,
                        EncodingAttr::DeltaByteArray,
                        span,
                        DUP_ENCODING,
                    )?;
                    out.storage_span.get_or_insert(span);
                }
                "byte_stream_split" => {
                    set_once(
                        &mut out.encoding,
                        EncodingAttr::ByteStreamSplit,
                        span,
                        DUP_ENCODING,
                    )?;
                    out.storage_span.get_or_insert(span);
                }
                "dict" => {
                    set_once(&mut out.dictionary, true, span, DUP_DICT)?;
                    out.storage_span.get_or_insert(span);
                }
                "no_dict" => {
                    set_once(&mut out.dictionary, false, span, DUP_DICT)?;
                    out.storage_span.get_or_insert(span);
                }
                "bloom" => {
                    parse_once(&mut out.bloom, span, "duplicate `bloom` attribute", || {
                        let mut bloom = BloomAttr::default();
                        if input.peek(syn::token::Paren) {
                            let content;
                            parenthesized!(content in input);
                            while !content.is_empty() {
                                let bkey: Ident = content.parse()?;
                                let _: Token![=] = content.parse()?;
                                match bkey.to_string().as_str() {
                                    "fpp" => parse_once(
                                        &mut bloom.fpp,
                                        bkey.span(),
                                        "duplicate `fpp` in `bloom(...)`",
                                        || {
                                            let lit: LitFloat = content.parse()?;
                                            let fpp: f64 = lit.base10_parse()?;
                                            if !(fpp > 0.0 && fpp < 1.0 && fpp.is_finite()) {
                                                return Err(Error::new(
                                                    lit.span(),
                                                    "bloom `fpp` must satisfy 0.0 < fpp < 1.0",
                                                ));
                                            }
                                            Ok(fpp)
                                        },
                                    )?,
                                    "ndv" => parse_once(
                                        &mut bloom.ndv,
                                        bkey.span(),
                                        "duplicate `ndv` in `bloom(...)`",
                                        || {
                                            let lit: LitInt = content.parse()?;
                                            let ndv: u64 = lit.base10_parse()?;
                                            if ndv == 0 {
                                                return Err(Error::new(
                                                    lit.span(),
                                                    "bloom `ndv` must be at least 1",
                                                ));
                                            }
                                            Ok(ndv)
                                        },
                                    )?,
                                    other => {
                                        return Err(Error::new(
                                            bkey.span(),
                                            format!(
                                                "unknown `bloom` option {other:?}; expected \
                                                 `fpp` or `ndv`"
                                            ),
                                        ));
                                    }
                                }
                                if content.peek(Token![,]) {
                                    let _: Token![,] = content.parse()?;
                                } else if !content.is_empty() {
                                    return Err(content.error("expected `,` in `bloom(...)`"));
                                }
                            }
                        }
                        Ok(bloom)
                    })?;
                    out.storage_span.get_or_insert(span);
                }
                "stats" => {
                    parse_once(&mut out.stats, span, "duplicate `stats` attribute", || {
                        let _: Token![=] = input.parse()?;
                        let lit: LitStr = input.parse()?;
                        match lit.value().as_str() {
                            "none" => Ok(StatsAttr::None),
                            "chunk" => Ok(StatsAttr::Chunk),
                            "page" => Ok(StatsAttr::Page),
                            other => Err(Error::new(
                                lit.span(),
                                format!(
                                    "unknown stats level {other:?}; expected \"none\", \
                                     \"chunk\", or \"page\""
                                ),
                            )),
                        }
                    })?;
                    out.storage_span.get_or_insert(span);
                }
                other => {
                    return Err(Error::new(
                        span,
                        format!("unknown field attribute `parquet({other})`"),
                    ));
                }
            }
            Ok(())
        })?;

        if let Some(span) = tz_span
            && !out.logical.as_ref().is_some_and(LogicalAttr::is_timestamp)
        {
            return Err(Error::new(
                span,
                "`tz` requires `timestamp_ms`, `timestamp_us`, or `timestamp_ns`",
            ));
        }

        if let Some(span) = out.skip_span
            && (out.rename.is_some()
                || out.field_id.is_some()
                || out.logical.is_some()
                || out.has_column_settings())
        {
            return Err(Error::new(
                span,
                "`skip` cannot be combined with rename, field_id, logical type, or storage options",
            ));
        }

        Ok(out)
    }
}

const DUP_LOGICAL: &str = "conflicting or duplicate logical type attribute";
const DUP_COMPRESSION: &str = "conflicting or duplicate compression attribute";
const DUP_ENCODING: &str = "conflicting or duplicate encoding attribute";
const DUP_DICT: &str = "conflicting or duplicate `dict`/`no_dict` attribute";

fn for_each_parquet_arg(
    attrs: &[Attribute],
    mut parse_one: impl FnMut(ParseStream<'_>) -> Result<()>,
) -> Result<()> {
    for attr in attrs {
        if !attr.path().is_ident("parquet") {
            continue;
        }
        attr.parse_args_with(|input: ParseStream<'_>| {
            while !input.is_empty() {
                parse_one(input)?;
                if input.peek(Token![,]) {
                    let _: Token![,] = input.parse()?;
                } else if !input.is_empty() {
                    return Err(input.error("expected `,` between parquet attributes"));
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn set_once<T>(slot: &mut Option<T>, value: T, span: Span, message: &str) -> Result<()> {
    if slot.is_some() {
        return Err(Error::new(span, message));
    }
    *slot = Some(value);
    Ok(())
}

fn parse_once<T>(
    slot: &mut Option<T>,
    span: Span,
    message: &str,
    parse: impl FnOnce() -> Result<T>,
) -> Result<()> {
    if slot.is_some() {
        return Err(Error::new(span, message));
    }
    *slot = Some(parse()?);
    Ok(())
}

fn parse_opt_level<T>(
    input: ParseStream<'_>,
    codec: &str,
    range: std::ops::RangeInclusive<T>,
) -> Result<Option<T>>
where
    T: std::str::FromStr + PartialOrd + std::fmt::Display,
    T::Err: std::fmt::Display,
{
    if !input.peek(Token![=]) {
        return Ok(None);
    }
    let _: Token![=] = input.parse()?;
    let lit: LitInt = input.parse()?;
    let level: T = lit.base10_parse()?;
    if !range.contains(&level) {
        return Err(Error::new(
            lit.span(),
            format!(
                "{codec} compression level must be in {}..={}",
                range.start(),
                range.end()
            ),
        ));
    }
    Ok(Some(level))
}

/// Checks that `generics` (`&syn::Generics`) declares at most one lifetime
/// parameter, as required by `ParquetRead`, and returns it if present.
pub fn single_lifetime(generics: &syn::Generics) -> Result<Option<syn::Lifetime>> {
    let mut lifetimes = generics.lifetimes();
    let first = lifetimes.next().map(|p| p.lifetime.clone());
    if let Some(second) = lifetimes.next() {
        return Err(Error::new(
            second.span(),
            "ParquetRead supports at most one lifetime parameter",
        ));
    }
    Ok(first)
}
