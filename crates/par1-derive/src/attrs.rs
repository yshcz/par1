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
    pub rename_all: Option<RenameRule>,
    pub sort_by: Vec<SortItem>,
}

impl Default for ContainerAttrs {
    fn default() -> Self {
        Self {
            crate_path: syn::parse_quote!(::par1::row),
            transparent: false,
            rename_all: None,
            sort_by: Vec::new(),
        }
    }
}

impl ContainerAttrs {
    pub fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut out = Self::default();
        let mut seen_crate = false;
        let mut seen_rename_all = false;
        let mut seen_sort_by = false;
        for attr in attrs {
            if !attr.path().is_ident("parquet") {
                continue;
            }
            attr.parse_args_with(|input: ParseStream<'_>| {
                while !input.is_empty() {
                    if input.peek(Token![crate]) {
                        let kw: Token![crate] = input.parse()?;
                        if seen_crate {
                            return Err(Error::new(kw.span(), "duplicate `crate` attribute"));
                        }
                        seen_crate = true;
                        let _: Token![=] = input.parse()?;
                        if input.peek(LitStr) {
                            let lit: LitStr = input.parse()?;
                            out.crate_path = lit.parse()?;
                        } else {
                            out.crate_path = input.parse()?;
                        }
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
                            }
                            "rename_all" => {
                                if seen_rename_all {
                                    return Err(Error::new(
                                        key.span(),
                                        "duplicate `rename_all` attribute",
                                    ));
                                }
                                seen_rename_all = true;
                                let _: Token![=] = input.parse()?;
                                let lit: LitStr = input.parse()?;
                                out.rename_all = Some(RenameRule::parse(&lit)?);
                            }
                            "sort_by" => {
                                if seen_sort_by {
                                    return Err(Error::new(
                                        key.span(),
                                        "duplicate `sort_by` attribute",
                                    ));
                                }
                                seen_sort_by = true;
                                let content;
                                parenthesized!(content in input);
                                let items = content.parse_terminated(SortItem::parse, Token![,])?;
                                if items.is_empty() {
                                    return Err(Error::new(
                                        key.span(),
                                        "`sort_by(...)` requires at least one column",
                                    ));
                                }
                                out.sort_by.extend(items);
                            }
                            other => {
                                return Err(Error::new(
                                    key.span(),
                                    format!("unknown container attribute `parquet({other})`"),
                                ));
                            }
                        }
                    }
                    if input.peek(Token![,]) {
                        let _: Token![,] = input.parse()?;
                    } else if !input.is_empty() {
                        return Err(input.error("expected `,` between parquet attributes"));
                    }
                }
                Ok(())
            })?;
        }
        Ok(out)
    }
}

/// Variant-level `#[parquet(...)]` attributes on unit enums.
#[derive(Default)]
pub struct VariantAttrs {
    pub rename: Option<String>,
}

impl VariantAttrs {
    pub fn parse(attrs: &[Attribute]) -> Result<Self> {
        let mut out = Self::default();
        for attr in attrs {
            if !attr.path().is_ident("parquet") {
                continue;
            }
            attr.parse_args_with(|input: ParseStream<'_>| {
                while !input.is_empty() {
                    let key: Ident = input.parse()?;
                    match key.to_string().as_str() {
                        "rename" => {
                            if out.rename.is_some() {
                                return Err(Error::new(key.span(), "duplicate `rename` attribute"));
                            }
                            let _: Token![=] = input.parse()?;
                            let lit: LitStr = input.parse()?;
                            out.rename = Some(lit.value());
                        }
                        other => {
                            return Err(Error::new(
                                key.span(),
                                format!("unknown enum variant attribute `parquet({other})`"),
                            ));
                        }
                    }

                    if input.peek(Token![,]) {
                        let _: Token![,] = input.parse()?;
                    } else if !input.is_empty() {
                        return Err(input.error("expected `,` between parquet attributes"));
                    }
                }
                Ok(())
            })?;
        }
        Ok(out)
    }
}

/// Default value policy for a missing or skipped field.
pub enum DefaultSpec {
    None,
    Trait,
    Expr(Expr),
}

impl DefaultSpec {
    pub fn is_some(&self) -> bool {
        !matches!(self, Self::None)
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
    Decimal { precision: u8, scale: i8 },
    Float16,
    Uuid,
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
    pub field_id: Option<i32>,
    pub default: DefaultSpec,
    pub skip: bool,
    pub logical: Option<LogicalAttr>,
    pub tz: Option<String>,
    pub compression: Option<CompressionAttr>,
    pub encoding: Option<EncodingAttr>,
    pub dictionary: Option<bool>,
    pub bloom: Option<BloomAttr>,
    pub stats: Option<StatsAttr>,
}

impl Default for FieldAttrs {
    fn default() -> Self {
        Self {
            rename: None,
            field_id: None,
            default: DefaultSpec::None,
            skip: false,
            logical: None,
            tz: None,
            compression: None,
            encoding: None,
            dictionary: None,
            bloom: None,
            stats: None,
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
        let mut skip_span = None;
        for attr in attrs {
            if !attr.path().is_ident("parquet") {
                continue;
            }
            attr.parse_args_with(|input: ParseStream<'_>| {
                while !input.is_empty() {
                    let key: Ident = input.parse()?;
                    let span = key.span();
                    match key.to_string().as_str() {
                        "rename" => {
                            if out.rename.is_some() {
                                return Err(Error::new(span, "duplicate `rename` attribute"));
                            }
                            let _: Token![=] = input.parse()?;
                            let lit: LitStr = input.parse()?;
                            out.rename = Some(lit.value());
                        }
                        "field_id" => {
                            if out.field_id.is_some() {
                                return Err(Error::new(span, "duplicate `field_id` attribute"));
                            }
                            let _: Token![=] = input.parse()?;
                            let lit: LitInt = input.parse()?;
                            out.field_id = Some(lit.base10_parse()?);
                        }
                        "default" => {
                            if out.default.is_some() {
                                return Err(Error::new(span, "duplicate `default` attribute"));
                            }
                            if input.peek(Token![=]) {
                                let _: Token![=] = input.parse()?;
                                let expr = if input.peek(LitStr) {
                                    let lit: LitStr = input.parse()?;
                                    lit.parse::<Expr>()?
                                } else {
                                    input.parse::<Expr>()?
                                };
                                out.default = DefaultSpec::Expr(expr);
                            } else {
                                out.default = DefaultSpec::Trait;
                            }
                        }
                        "skip" => {
                            if out.skip {
                                return Err(Error::new(span, "duplicate `skip` attribute"));
                            }
                            out.skip = true;
                            skip_span = Some(span);
                        }
                        "date" => set_logical(&mut out.logical, LogicalAttr::Date, span)?,
                        "time_ms" => set_logical(&mut out.logical, LogicalAttr::TimeMs, span)?,
                        "time_us" => set_logical(&mut out.logical, LogicalAttr::TimeUs, span)?,
                        "time_ns" => set_logical(&mut out.logical, LogicalAttr::TimeNs, span)?,
                        "timestamp_ms" => {
                            set_logical(&mut out.logical, LogicalAttr::TimestampMs, span)?;
                        }
                        "timestamp_us" => {
                            set_logical(&mut out.logical, LogicalAttr::TimestampUs, span)?;
                        }
                        "timestamp_ns" => {
                            set_logical(&mut out.logical, LogicalAttr::TimestampNs, span)?;
                        }
                        "float16" => set_logical(&mut out.logical, LogicalAttr::Float16, span)?,
                        "uuid" => set_logical(&mut out.logical, LogicalAttr::Uuid, span)?,
                        "decimal" => {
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
                            set_logical(
                                &mut out.logical,
                                LogicalAttr::Decimal { precision, scale },
                                span,
                            )?;
                        }
                        "tz" => {
                            if out.tz.is_some() {
                                return Err(Error::new(span, "duplicate `tz` attribute"));
                            }
                            let _: Token![=] = input.parse()?;
                            let lit: LitStr = input.parse()?;
                            if lit.value().is_empty() {
                                return Err(Error::new(
                                    lit.span(),
                                    "`tz` must not be empty; omit `tz` for a timezone-naive timestamp",
                                ));
                            }
                            out.tz = Some(lit.value());
                            tz_span = Some(span);
                        }
                        "uncompressed" => {
                            set_compression(
                                &mut out.compression,
                                CompressionAttr::Uncompressed,
                                span,
                            )?;
                        }
                        "snappy" => {
                            set_compression(&mut out.compression, CompressionAttr::Snappy, span)?;
                        }
                        "lz4" => {
                            set_compression(&mut out.compression, CompressionAttr::Lz4, span)?;
                        }
                        "lz4_raw" => {
                            set_compression(&mut out.compression, CompressionAttr::Lz4Raw, span)?;
                        }
                        "zstd" => {
                            let level = if input.peek(Token![=]) {
                                let _: Token![=] = input.parse()?;
                                let lit: LitInt = input.parse()?;
                                let level: i32 = lit.base10_parse()?;
                                if !(-131_072..=22).contains(&level) {
                                    return Err(Error::new(
                                        lit.span(),
                                        "zstd compression level must be in -131072..=22",
                                    ));
                                }
                                Some(level)
                            } else {
                                None
                            };
                            set_compression(
                                &mut out.compression,
                                CompressionAttr::Zstd(level),
                                span,
                            )?;
                        }
                        "gzip" => {
                            let level = if input.peek(Token![=]) {
                                let _: Token![=] = input.parse()?;
                                let lit: LitInt = input.parse()?;
                                let level: u32 = lit.base10_parse()?;
                                if level > 9 {
                                    return Err(Error::new(
                                        lit.span(),
                                        "gzip compression level must be in 0..=9",
                                    ));
                                }
                                Some(level)
                            } else {
                                None
                            };
                            set_compression(
                                &mut out.compression,
                                CompressionAttr::Gzip(level),
                                span,
                            )?;
                        }
                        "brotli" => {
                            let level = if input.peek(Token![=]) {
                                let _: Token![=] = input.parse()?;
                                let lit: LitInt = input.parse()?;
                                let level: u32 = lit.base10_parse()?;
                                if level > 11 {
                                    return Err(Error::new(
                                        lit.span(),
                                        "brotli compression level must be in 0..=11",
                                    ));
                                }
                                Some(level)
                            } else {
                                None
                            };
                            set_compression(
                                &mut out.compression,
                                CompressionAttr::Brotli(level),
                                span,
                            )?;
                        }
                        "plain" => set_encoding(&mut out.encoding, EncodingAttr::Plain, span)?,
                        "rle" => set_encoding(&mut out.encoding, EncodingAttr::Rle, span)?,
                        "delta" => {
                            set_encoding(&mut out.encoding, EncodingAttr::DeltaBinaryPacked, span)?;
                        }
                        "delta_length" => {
                            set_encoding(
                                &mut out.encoding,
                                EncodingAttr::DeltaLengthByteArray,
                                span,
                            )?;
                        }
                        "delta_byte_array" => {
                            set_encoding(&mut out.encoding, EncodingAttr::DeltaByteArray, span)?;
                        }
                        "byte_stream_split" => {
                            set_encoding(&mut out.encoding, EncodingAttr::ByteStreamSplit, span)?;
                        }
                        "dict" => {
                            if out.dictionary.is_some() {
                                return Err(Error::new(
                                    span,
                                    "conflicting or duplicate `dict`/`no_dict` attribute",
                                ));
                            }
                            out.dictionary = Some(true);
                        }
                        "no_dict" => {
                            if out.dictionary.is_some() {
                                return Err(Error::new(
                                    span,
                                    "conflicting or duplicate `dict`/`no_dict` attribute",
                                ));
                            }
                            out.dictionary = Some(false);
                        }
                        "bloom" => {
                            if out.bloom.is_some() {
                                return Err(Error::new(span, "duplicate `bloom` attribute"));
                            }
                            let mut bloom = BloomAttr::default();
                            if input.peek(syn::token::Paren) {
                                let content;
                                parenthesized!(content in input);
                                while !content.is_empty() {
                                    let bkey: Ident = content.parse()?;
                                    let _: Token![=] = content.parse()?;
                                    match bkey.to_string().as_str() {
                                        "fpp" => {
                                            if bloom.fpp.is_some() {
                                                return Err(Error::new(
                                                    bkey.span(),
                                                    "duplicate `fpp` in `bloom(...)`",
                                                ));
                                            }
                                            let lit: LitFloat = content.parse()?;
                                            let fpp: f64 = lit.base10_parse()?;
                                            if !(fpp > 0.0 && fpp < 1.0 && fpp.is_finite()) {
                                                return Err(Error::new(
                                                    lit.span(),
                                                    "bloom `fpp` must satisfy 0.0 < fpp < 1.0",
                                                ));
                                            }
                                            bloom.fpp = Some(fpp);
                                        }
                                        "ndv" => {
                                            if bloom.ndv.is_some() {
                                                return Err(Error::new(
                                                    bkey.span(),
                                                    "duplicate `ndv` in `bloom(...)`",
                                                ));
                                            }
                                            let lit: LitInt = content.parse()?;
                                            let ndv: u64 = lit.base10_parse()?;
                                            if ndv == 0 {
                                                return Err(Error::new(
                                                    lit.span(),
                                                    "bloom `ndv` must be at least 1",
                                                ));
                                            }
                                            bloom.ndv = Some(ndv);
                                        }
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
                            out.bloom = Some(bloom);
                        }
                        "stats" => {
                            if out.stats.is_some() {
                                return Err(Error::new(span, "duplicate `stats` attribute"));
                            }
                            let _: Token![=] = input.parse()?;
                            let lit: LitStr = input.parse()?;
                            out.stats = Some(match lit.value().as_str() {
                                "none" => StatsAttr::None,
                                "chunk" => StatsAttr::Chunk,
                                "page" => StatsAttr::Page,
                                other => {
                                    return Err(Error::new(
                                        lit.span(),
                                        format!(
                                            "unknown stats level {other:?}; expected \"none\", \
                                             \"chunk\", or \"page\""
                                        ),
                                    ));
                                }
                            });
                        }
                        other => {
                            return Err(Error::new(
                                span,
                                format!("unknown field attribute `parquet({other})`"),
                            ));
                        }
                    }
                    if input.peek(Token![,]) {
                        let _: Token![,] = input.parse()?;
                    } else if !input.is_empty() {
                        return Err(input.error("expected `,` between parquet attributes"));
                    }
                }
                Ok(())
            })?;
        }

        if let Some(span) = tz_span
            && !out.logical.as_ref().is_some_and(LogicalAttr::is_timestamp)
        {
            return Err(Error::new(
                span,
                "`tz` requires `timestamp_ms`, `timestamp_us`, or `timestamp_ns`",
            ));
        }

        if let Some(span) = skip_span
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

fn set_logical(slot: &mut Option<LogicalAttr>, value: LogicalAttr, span: Span) -> Result<()> {
    if slot.is_some() {
        return Err(Error::new(
            span,
            "conflicting or duplicate logical type attribute",
        ));
    }
    *slot = Some(value);
    Ok(())
}

fn set_compression(
    slot: &mut Option<CompressionAttr>,
    value: CompressionAttr,
    span: Span,
) -> Result<()> {
    if slot.is_some() {
        return Err(Error::new(
            span,
            "conflicting or duplicate compression attribute",
        ));
    }
    *slot = Some(value);
    Ok(())
}

fn set_encoding(slot: &mut Option<EncodingAttr>, value: EncodingAttr, span: Span) -> Result<()> {
    if slot.is_some() {
        return Err(Error::new(
            span,
            "conflicting or duplicate encoding attribute",
        ));
    }
    *slot = Some(value);
    Ok(())
}

/// Checks if a [`syn::GenericParam`] list exceeds the single-lifetime bound
/// required for `ParquetRead`.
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
