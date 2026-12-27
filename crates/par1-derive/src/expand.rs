//! Code generation for `ParquetRow`, `ParquetRead`, `ParquetWrite`, and
//! `ParquetSchema`.
//!
//! Routes generated paths through `crate_path` (default `::par1::row`) and its
//! `__rt` module so expansions work under both `par1` and standalone
//! `par1-row`. Lifetimes in generated builder and `<Name>Cols` fields are
//! rewritten to `'static` to avoid extra lifetime parameters.

use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use syn::spanned::Spanned;
use syn::{
    Data, DataEnum, DataStruct, DeriveInput, Error, Fields, FieldsNamed, FieldsUnnamed, Ident,
    Lifetime, Path, Result, Type,
};

use crate::attrs::{
    BloomAttr, CompressionAttr, ContainerAttrs, EncodingAttr, FieldAttrs, FieldDefault,
    GeoAlgorithmAttr, LogicalAttr, RenameRule, StatsAttr, VariantAttrs, single_lifetime,
};

fn wire_name(ident: &Ident, rename: Option<&str>, rename_all: Option<RenameRule>) -> String {
    let raw = ident.to_string();
    let trimmed = raw.strip_prefix("r#").unwrap_or(&raw);
    if let Some(renamed) = rename {
        renamed.to_owned()
    } else if let Some(rule) = rename_all {
        rule.apply(trimmed)
    } else {
        trimmed.to_owned()
    }
}

fn expand_delegating_builder(
    name: &Ident,
    generics: &syn::Generics,
    krate: &Path,
    builder_ty: TokenStream,
    elem_ty: TokenStream,
    push_body: TokenStream,
) -> TokenStream {
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let static_lifetimes = generics.lifetimes().map(|_| quote! { 'static });
    let static_self_ty = if generics.lifetimes().next().is_some() {
        quote! { #name<#(#static_lifetimes),*> }
    } else {
        quote! { #name }
    };
    quote! {
        impl #impl_generics #krate::__rt::MapWrite<#builder_ty, #name #ty_generics> for #static_self_ty #where_clause {
            type Inner = #elem_ty;

            #[inline]
            fn push(
                inner: &mut #builder_ty,
                value: &#name #ty_generics,
            ) -> #krate::__rt::Result<()> {
                #push_body
            }
        }

        impl #impl_generics #krate::ParquetValueWrite for #name #ty_generics #where_clause {
            type Builder = #krate::__rt::MapBuilder<#builder_ty, #static_self_ty>;
        }
    }
}

fn expand_delegating_reader(
    name: &Ident,
    generics: &syn::Generics,
    lt: &Lifetime,
    krate: &Path,
    elem_ty: TokenStream,
    map_value: TokenStream,
) -> TokenStream {
    let (_, ty_generics, where_clause) = generics.split_for_impl();
    quote! {
        impl<#lt> #krate::__rt::MapRead<#lt> for #name #ty_generics #where_clause {
            type Inner = #elem_ty;

            #[inline]
            fn map_read(__value: #elem_ty) -> #krate::__rt::Result<Self> {
                #map_value
            }
        }

        impl<#lt> #krate::ParquetValueRead<#lt> for #name #ty_generics #where_clause {
            type Reader = #krate::__rt::MapReader<
                <#elem_ty as #krate::ParquetValueRead<#lt>>::Reader,
                Self,
            >;

            fn bind(
                field: &#lt #krate::__rt::ir::schema::IrField,
                column: &#lt #krate::__rt::ir::IrColumn,
            ) -> #krate::__rt::Result<Self::Reader> {
                #krate::__rt::bind_map_reader::<Self>(field, column)
            }

            fn bind_with_metadata(
                field: &#lt #krate::__rt::ir::schema::IrField,
                column: &#lt #krate::__rt::ir::IrColumn,
                metadata: #krate::__rt::BindMetadata<'_>,
            ) -> #krate::__rt::Result<Self::Reader> {
                #krate::__rt::bind_map_reader_with_metadata::<Self>(field, column, metadata)
            }
        }
    }
}

/// Which trait families a derive invocation emits.
#[derive(Clone, Copy)]
pub struct Mode {
    pub read: bool,
    pub write: bool,
}

impl Mode {
    pub const SCHEMA: Self = Self {
        read: false,
        write: false,
    };
    pub const READ: Self = Self {
        read: true,
        write: false,
    };
    pub const WRITE: Self = Self {
        read: false,
        write: true,
    };
    pub const ROW: Self = Self {
        read: true,
        write: true,
    };
}

pub fn expand(input: &DeriveInput, mode: Mode) -> Result<TokenStream> {
    let container = ContainerAttrs::parse(&input.attrs)?;
    if input.generics.type_params().next().is_some()
        || input.generics.const_params().next().is_some()
    {
        return Err(Error::new(
            input.generics.span(),
            "type and const generic parameters are not supported yet on derived Parquet types",
        ));
    }
    match &input.data {
        Data::Struct(DataStruct {
            fields: Fields::Named(fields),
            ..
        }) => {
            if let Some(span) = container.transparent_span {
                return Err(Error::new(
                    span,
                    "`#[parquet(transparent)]` requires a single-field tuple struct",
                ));
            }
            expand_named_struct(input, fields, &container, mode)
        }
        Data::Struct(DataStruct {
            fields: Fields::Unnamed(fields),
            ..
        }) => {
            if !container.transparent {
                return Err(Error::new(
                    input.ident.span(),
                    "tuple structs require `#[parquet(transparent)]` with a single field",
                ));
            }
            expand_transparent_struct(input, fields, &container, mode)
        }
        Data::Struct(DataStruct {
            fields: Fields::Unit,
            ..
        }) => Err(Error::new(
            input.ident.span(),
            "Parquet does not support unit structs with zero fields",
        )),
        Data::Enum(data_enum) => {
            if let Some(span) = container.transparent_span {
                return Err(Error::new(
                    span,
                    "`#[parquet(transparent)]` is only valid on single-field tuple structs",
                ));
            }
            if let Some(span) = container.sort_by_span {
                return Err(Error::new(
                    span,
                    "`#[parquet(sort_by(...))]` is only valid on named structs",
                ));
            }
            expand_unit_enum(input, data_enum, &container, mode)
        }
        Data::Union(u) => Err(Error::new(
            u.union_token.span(),
            "Parquet derive macros do not support Rust unions",
        )),
    }
}

struct ParsedField<'a> {
    ident: &'a Ident,
    ty: &'a Type,
    col_name: String,
    attrs: FieldAttrs,
}

fn expand_named_struct(
    input: &DeriveInput,
    fields: &FieldsNamed,
    container: &ContainerAttrs,
    mode: Mode,
) -> Result<TokenStream> {
    let name = &input.ident;
    let vis = &input.vis;
    let krate = &container.crate_path;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let mut all_fields = Vec::with_capacity(fields.named.len());
    for field in &fields.named {
        let ident = field
            .ident
            .as_ref()
            .ok_or_else(|| Error::new(field.span(), "expected named field"))?;
        let attrs = FieldAttrs::parse(&field.attrs)?;
        let col_name = wire_name(ident, attrs.rename.as_deref(), container.rename_all);
        all_fields.push(ParsedField {
            ident,
            ty: &field.ty,
            col_name,
            attrs,
        });
    }

    let active: Vec<&ParsedField<'_>> = all_fields.iter().filter(|f| !f.attrs.skip).collect();
    if active.is_empty() {
        return Err(Error::new(
            input.ident.span(),
            "Parquet requires at least one non-skipped field",
        ));
    }

    let mut seen_names: std::collections::HashMap<&str, &Ident> =
        std::collections::HashMap::with_capacity(active.len());
    let mut seen_field_ids: std::collections::HashMap<i32, &Ident> =
        std::collections::HashMap::new();
    for field in &active {
        if let Some(prev) = seen_names.insert(field.col_name.as_str(), field.ident) {
            let span = field
                .attrs
                .rename_span
                .unwrap_or_else(|| field.ident.span());
            return Err(Error::new(
                span,
                format!(
                    "duplicate Parquet column name {:?} on field `{}` (already used by `{prev}`)",
                    field.col_name, field.ident
                ),
            ));
        }
        if let Some(id) = field.attrs.field_id
            && let Some(prev) = seen_field_ids.insert(id, field.ident)
        {
            let span = field
                .attrs
                .field_id_span
                .unwrap_or_else(|| field.ident.span());
            return Err(Error::new(
                span,
                format!(
                    "duplicate Parquet field_id {id} on field `{}` (already used by `{prev}`)",
                    field.ident
                ),
            ));
        }
    }

    // Validate `sort_by` top-level field names and map to Parquet column names.
    let mut sort_column_tokens = Vec::with_capacity(container.sort_by.len());
    for item in &container.sort_by {
        let first = &item.path[0];
        let matched = active.iter().find(|f| f.ident == first).ok_or_else(|| {
            Error::new(
                item.span,
                format!("`sort_by` references unknown or skipped field `{first}`"),
            )
        })?;
        let mut segs = vec![matched.col_name.clone()];
        for seg in &item.path[1..] {
            let s = seg.to_string();
            let trimmed = s.strip_prefix("r#").unwrap_or(&s);
            segs.push(trimmed.to_string());
        }
        let desc = item.descending;
        let nulls_first = item.nulls_first;
        sort_column_tokens.push(quote! {
            #krate::SortColumn {
                path: &[#(#segs),*],
                descending: #desc,
                nulls_first: #nulls_first,
            }
        });
    }

    // Schema fields.
    let schema_field_exprs: Vec<TokenStream> =
        active.iter().map(|f| build_field_expr(krate, f)).collect();

    // Projected fields (for automatic projection including nested partial structs,
    // per-level field_ids, and defaults).
    let collect_field_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ty = f.ty;
            let col_name = &f.col_name;
            let fid = opt_tokens(f.attrs.field_id);
            let has_default = f.attrs.default.is_some();
            quote! {
                {
                    let mut child_prefix = ::std::vec::Vec::with_capacity(prefix.len() + 1);
                    child_prefix.extend_from_slice(prefix);
                    child_prefix.push(#krate::RowFieldStep {
                        name: ::std::string::String::from(#col_name),
                        field_id: #fid,
                        has_default: #has_default,
                    });
                    <#ty as #krate::ParquetType>::collect_fields(&child_prefix, out);
                }
            }
        })
        .collect();

    // Column settings (compression, encoding, dict, bloom, stats).
    let collect_setting_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ty = f.ty;
            let col_name = &f.col_name;
            let own_setting = if f.attrs.has_column_settings() {
                let comp = compression_tokens(krate, f.attrs.compression);
                let enc = encoding_tokens(krate, f.attrs.encoding);
                let dict = opt_tokens(f.attrs.dictionary);
                let bloom = bloom_tokens(krate, f.attrs.bloom);
                let stats = stats_tokens(krate, f.attrs.stats);
                quote! {
                    out.push(#krate::ColumnSetting {
                        path: child_prefix.iter().map(|s| (*s).to_string()).collect(),
                        compression: #comp,
                        encoding: #enc,
                        dictionary: #dict,
                        bloom: #bloom,
                        stats: #stats,
                    });
                }
            } else {
                quote! {}
            };
            quote! {
                {
                    let mut child_prefix = ::std::vec::Vec::with_capacity(prefix.len() + 1);
                    child_prefix.extend_from_slice(prefix);
                    child_prefix.push(#col_name);
                    #own_setting
                    <#ty as #krate::ParquetType>::collect_column_settings(
                        &child_prefix,
                        out,
                    );
                }
            }
        })
        .collect();

    // Typed column handles (`<Name>Cols` and `Name::cols()`).
    let cols_ident = format_ident!("{name}Cols");
    let cols_doc = format!("Typed Parquet column handles for [`{name}`].");
    let cols_fields: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let static_ty = replace_lifetimes_with_static(f.ty);
            let doc = format!("Typed handle for column `{}`.", f.col_name);
            let handle_ty = match f.attrs.logical {
                Some(LogicalAttr::Float16) => quote! { #krate::Col<#krate::F16> },
                Some(LogicalAttr::Geometry { .. } | LogicalAttr::Geography { .. }) => {
                    quote! { #krate::GeospatialCol }
                }
                _ => quote! { <#static_ty as #krate::ParquetFieldCol>::Handle },
            };
            quote! {
                #[doc = #doc]
                pub #ident: #handle_ty
            }
        })
        .collect();
    let cols_inits: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let static_ty = replace_lifetimes_with_static(f.ty);
            let col_name = &f.col_name;
            let fid = opt_tokens(f.attrs.field_id);
            let make_handle = match f.attrs.logical {
                Some(LogicalAttr::Float16) => {
                    quote! { #krate::Col::<#krate::F16>::from_steps(steps) }
                }
                Some(LogicalAttr::Geometry { .. } | LogicalAttr::Geography { .. }) => {
                    quote! { #krate::GeospatialCol::from_steps(steps) }
                }
                _ => quote! { <#static_ty as #krate::ParquetFieldCol>::make_handle(steps) },
            };
            quote! {
                #ident: {
                    let mut steps = prefix.clone();
                    steps.push(#krate::ColumnStep {
                        name: ::std::string::String::from(#col_name),
                        field_id: #fid,
                    });
                    #make_handle
                }
            }
        })
        .collect();

    let schema_tokens = quote! {
        #[doc = #cols_doc]
        #[derive(::std::fmt::Debug, ::std::clone::Clone)]
        #vis struct #cols_ident {
            #(#cols_fields,)*
        }

        impl #cols_ident {
            /// Builds column handles rooted at Parquet steps `prefix`.
            #[must_use]
            pub fn from_prefix(prefix: ::std::vec::Vec<#krate::ColumnStep>) -> Self {
                Self {
                    #(#cols_inits,)*
                }
            }
        }

        impl #impl_generics #name #ty_generics #where_clause {
            /// Returns typed Parquet column handles for building compile-time
            /// checked filters.
            #[must_use]
            pub fn cols() -> #cols_ident {
                #cols_ident::from_prefix(::std::vec::Vec::new())
            }
        }

        impl #impl_generics #krate::ParquetFieldCol for #name #ty_generics #where_clause {
            type Handle = #cols_ident;

            fn make_handle(steps: ::std::vec::Vec<#krate::ColumnStep>) -> Self::Handle {
                #cols_ident::from_prefix(steps)
            }
        }

        impl #impl_generics #krate::ParquetType for #name #ty_generics #where_clause {
            fn data_type() -> #krate::__rt::ir::schema::IrType {
                #krate::__rt::ir::schema::IrType::Struct(::std::vec![#(#schema_field_exprs),*].into_boxed_slice())
            }

            fn collect_fields(
                prefix: &[#krate::RowFieldStep],
                out: &mut ::std::vec::Vec<#krate::RowField>,
            ) {
                #(#collect_field_stmts)*
            }

            fn collect_column_settings(
                prefix: &[&str],
                out: &mut ::std::vec::Vec<#krate::ColumnSetting>,
            ) {
                #(#collect_setting_stmts)*
            }
        }

        impl #impl_generics #krate::ParquetListElement for #name #ty_generics #where_clause {}

        impl #impl_generics #krate::ParquetSchema for #name #ty_generics #where_clause {
            fn schema() -> #krate::__rt::ir::schema::IrSchema {
                #krate::__rt::ir::schema::IrSchema::new(::std::vec![#(#schema_field_exprs),*])
            }

            fn fields() -> ::std::vec::Vec<#krate::RowField> {
                let mut out = ::std::vec::Vec::new();
                <Self as #krate::ParquetType>::collect_fields(&[], &mut out);
                out
            }

            fn column_settings() -> ::std::vec::Vec<#krate::ColumnSetting> {
                let mut out = ::std::vec::Vec::new();
                <Self as #krate::ParquetType>::collect_column_settings(&[], &mut out);
                out
            }

            fn sort_columns() -> &'static [#krate::SortColumn] {
                &[#(#sort_column_tokens),*]
            }
        }
    };

    let write_tokens = if mode.write {
        expand_named_struct_write(input, &active, krate)
    } else {
        quote! {}
    };

    let read_tokens = if mode.read {
        expand_named_struct_read(input, &all_fields, &active, krate)?
    } else {
        quote! {}
    };

    Ok(quote! {
        #schema_tokens
        #write_tokens
        #read_tokens
    })
}

fn expand_named_struct_write(
    input: &DeriveInput,
    active: &[&ParsedField<'_>],
    krate: &Path,
) -> TokenStream {
    let name = &input.ident;
    let vis = &input.vis;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let col_builder_ident = format_ident!("__Par1{name}ColumnBuilder");

    let builder_fields: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let static_ty = replace_lifetimes_with_static(f.ty);
            let builder_ty = field_builder_ty(krate, &static_ty, f.attrs.logical.as_ref());
            quote! { #ident: #builder_ty }
        })
        .collect();
    let default_inits: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            quote! { #ident: ::std::default::Default::default() }
        })
        .collect();
    let reserve_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let ty = f.ty;
            let builder_ty = field_builder_ty(krate, ty, f.attrs.logical.as_ref());
            quote! {
                <#builder_ty as #krate::ColumnBuilder<#ty>>::reserve(&mut self.#ident, additional);
            }
        })
        .collect();
    let push_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            quote! {
                if let ::std::result::Result::Err(__err) =
                    #krate::ColumnBuilder::push(&mut self.#ident, &value.#ident)
                {
                    <Self as #krate::ColumnBuilder<#name #ty_generics>>::truncate(self, __prev_len);
                    return ::std::result::Result::Err(__err);
                }
            }
        })
        .collect();
    let push_null_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let ty = f.ty;
            let builder_ty = field_builder_ty(krate, ty, f.attrs.logical.as_ref());
            quote! {
                <#builder_ty as #krate::ColumnBuilder<#ty>>::push_null_slot(&mut self.#ident);
            }
        })
        .collect();
    let truncate_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let ty = f.ty;
            let builder_ty = field_builder_ty(krate, ty, f.attrs.logical.as_ref());
            quote! {
                <#builder_ty as #krate::ColumnBuilder<#ty>>::truncate(&mut self.#ident, __len);
            }
        })
        .collect();
    let push_slice_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let ty = f.ty;
            let builder_ty = field_builder_ty(krate, ty, f.attrs.logical.as_ref());
            quote! {
                <#builder_ty as #krate::ColumnBuilder<#ty>>::reserve(&mut self.#ident, rows.len());
                for row in rows {
                    if let ::std::result::Result::Err(__err) =
                        #krate::ColumnBuilder::push(&mut self.#ident, &row.#ident)
                    {
                        <Self as #krate::ColumnBuilder<#name #ty_generics>>::truncate(
                            self,
                            __prev_len,
                        );
                        return ::std::result::Result::Err(__err);
                    }
                }
            }
        })
        .collect();
    let active_count = active.len();
    let finish_col_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let static_ty = replace_lifetimes_with_static(f.ty);
            let builder_ty = field_builder_ty(krate, &static_ty, f.attrs.logical.as_ref());
            quote! {
                match <#builder_ty as #krate::ColumnBuilder<#static_ty>>::finish(&mut self.#ident) {
                    ::std::result::Result::Ok(__col) => cols.push(__col),
                    ::std::result::Result::Err(__err) => {
                        <Self as #krate::ColumnBuilder<#name #ty_generics>>::truncate(self, 0);
                        return ::std::result::Result::Err(__err);
                    }
                }
            }
        })
        .collect();
    quote! {
        /// Generated columnar struct builder.
        #[doc(hidden)]
        #vis struct #col_builder_ident {
            #(#builder_fields,)*
            __len: usize,
        }

        impl ::std::default::Default for #col_builder_ident {
            fn default() -> Self {
                Self {
                    #(#default_inits,)*
                    __len: 0,
                }
            }
        }

        impl #impl_generics #krate::ColumnBuilder<#name #ty_generics> for #col_builder_ident #where_clause {
            fn reserve(&mut self, additional: usize) {
                #(#reserve_stmts)*
            }

            fn push(&mut self, value: &#name #ty_generics) -> #krate::__rt::Result<()> {
                let __prev_len = self.__len;
                #(#push_stmts)*
                self.__len = __prev_len + 1;
                ::std::result::Result::Ok(())
            }

            fn push_null_slot(&mut self) {
                #(#push_null_stmts)*
                self.__len += 1;
            }

            fn len(&self) -> usize {
                self.__len
            }

            fn truncate(&mut self, __len: usize) {
                if __len < self.__len {
                    self.__len = __len;
                }
                #(#truncate_stmts)*
            }

            fn finish(&mut self) -> #krate::__rt::Result<#krate::__rt::ir::IrColumn> {
                let (cols, len) =
                    <Self as #krate::__rt::StructBuilder<#name #ty_generics>>::finish_columns(self)?;
                ::std::result::Result::Ok(#krate::__rt::ir::IrColumn::from_struct(
                    cols,
                    0,
                    len,
                    ::std::option::Option::None,
                )?)
            }
        }

        impl #impl_generics #krate::__rt::StructBuilder<#name #ty_generics> for #col_builder_ident #where_clause {
            fn push_slice(&mut self, rows: &[#name #ty_generics]) -> #krate::__rt::Result<()> {
                if rows.is_empty() {
                    return ::std::result::Result::Ok(());
                }
                let __prev_len = self.__len;
                #(#push_slice_stmts)*
                self.__len = __prev_len + rows.len();
                ::std::result::Result::Ok(())
            }

            fn finish_columns(
                &mut self,
            ) -> #krate::__rt::Result<(::std::vec::Vec<#krate::__rt::ir::IrColumn>, usize)> {
                let len = ::std::mem::take(&mut self.__len);
                let mut cols = ::std::vec::Vec::with_capacity(#active_count);
                #(#finish_col_stmts)*
                ::std::result::Result::Ok((cols, len))
            }
        }

        impl #impl_generics #krate::ParquetValueWrite for #name #ty_generics #where_clause {
            type Builder = #col_builder_ident;
        }

        impl #impl_generics #krate::ParquetWrite for #name #ty_generics #where_clause {
            type BatchBuilder = #krate::__rt::StructBatchBuilder<#col_builder_ident>;

            fn new_batch_builder(capacity: usize) -> Self::BatchBuilder {
                #krate::__rt::StructBatchBuilder::<#col_builder_ident>::new::<Self>(capacity)
            }
        }
    }
}

fn expand_named_struct_read(
    input: &DeriveInput,
    all_fields: &[ParsedField<'_>],
    active: &[&ParsedField<'_>],
    krate: &Path,
) -> Result<TokenStream> {
    let name = &input.ident;
    let vis = &input.vis;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();
    let struct_lt = single_lifetime(&input.generics)?;
    let lt = match struct_lt.clone() {
        Some(lt) => lt,
        None => Lifetime::new("'__par1", Span::call_site()),
    };
    let view_lt_name = if struct_lt.as_ref().is_some_and(|l| l.ident == "__par1_view") {
        "'__par1_row_view"
    } else {
        "'__par1_view"
    };
    let view_lt = Lifetime::new(view_lt_name, Span::call_site());
    let row_view_impl = if let Some(lt) = &struct_lt
        && where_clause.is_some_and(|wc| tokens_mention_lifetime(quote! { #wc }, &lt.ident))
    {
        TokenStream::new()
    } else {
        let view_ty = if struct_lt.is_some() {
            quote! { #name<#view_lt> }
        } else {
            quote! { #name #ty_generics }
        };
        quote! {
            impl #impl_generics #krate::ParquetRowView for #name #ty_generics #where_clause {
                type View<#view_lt> = #view_ty;
            }
        }
    };

    let batch_reader_ident = format_ident!("__Par1{name}BatchReader");

    let reader_fields: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let ty = f.ty;
            let reader_ty = match f.attrs.logical {
                Some(LogicalAttr::Uuid) => quote! { <#ty as #krate::UuidRead<#lt>>::UuidReader },
                Some(LogicalAttr::Decimal { .. }) => {
                    quote! { <#ty as #krate::DecimalRead<#lt>>::DecimalReader }
                }
                Some(LogicalAttr::Geometry { .. }) => {
                    quote! { <#ty as #krate::GeometryRead<#lt>>::GeometryReader }
                }
                Some(LogicalAttr::Geography { .. }) => {
                    quote! { <#ty as #krate::GeographyRead<#lt>>::GeographyReader }
                }
                _ => quote! { <#ty as #krate::ParquetValueRead<#lt>>::Reader },
            };
            if f.attrs.default.is_some() {
                quote! { #ident: ::std::option::Option<#reader_ty> }
            } else {
                quote! { #ident: #reader_ty }
            }
        })
        .collect();

    let bind_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let ty = f.ty;
            let col_name = &f.col_name;
            let fid = opt_tokens(f.attrs.field_id);
            let bind_expr = match f.attrs.logical {
                Some(LogicalAttr::Uuid) => {
                    quote! { <#ty as #krate::UuidRead<#lt>>::bind_uuid(__field, __col)? }
                }
                Some(LogicalAttr::Decimal { .. }) => {
                    quote! { <#ty as #krate::DecimalRead<#lt>>::bind_decimal(__field, __col)? }
                }
                Some(LogicalAttr::Geometry { .. }) => {
                    quote! { <#ty as #krate::GeometryRead<#lt>>::bind_geometry(__field, __col)? }
                }
                Some(LogicalAttr::Geography { .. }) => {
                    quote! { <#ty as #krate::GeographyRead<#lt>>::bind_geography(__field, __col)? }
                }
                _ => quote! {
                    <#ty as #krate::ParquetValueRead<#lt>>::bind_with_metadata(
                        __field,
                        __col,
                        __metadata,
                    )?
                },
            };
            let logical_check = if f.attrs.logical.is_some() {
                let expected = build_field_expr(krate, f);
                quote! {
                    let __expected = #expected;
                    #krate::check_expected_type_with_metadata(
                        #col_name,
                        __expected.data_type(),
                        __field.data_type(),
                        __metadata,
                    )?;
                }
            } else {
                quote! {}
            };
            if f.attrs.default.is_some() {
                quote! {
                    let #ident = match #krate::column::find_child_field(__fields, #col_name, #fid) {
                        ::std::option::Option::Some(__idx) => {
                            let __field = &__fields[__idx];
                            let __col = &__cols[__idx];
                            #logical_check
                            ::std::option::Option::Some(#bind_expr)
                        }
                        ::std::option::Option::None => ::std::option::Option::None,
                    };
                }
            } else {
                quote! {
                    let __idx = #krate::column::find_child_field(__fields, #col_name, #fid)
                        .ok_or_else(|| #krate::__rt::ParquetError::invalid_input(::std::format!(
                            "missing required column {:?}",
                            #col_name
                        )))?;
                    let __field = &__fields[__idx];
                    let __col = &__cols[__idx];
                    #logical_check
                    let #ident = #bind_expr;
                }
            }
        })
        .collect();

    let active_idents: Vec<&Ident> = active.iter().map(|f| f.ident).collect();

    let read_field_inits: Vec<TokenStream> = all_fields
        .iter()
        .map(|f| {
            let ident = f.ident;
            if f.attrs.skip {
                let expr = default_value_expr(&f.attrs.default);
                quote! { #ident: #expr }
            } else if f.attrs.default.is_some() {
                let expr = default_value_expr(&f.attrs.default);
                quote! {
                    #ident: match &self.#ident {
                        ::std::option::Option::Some(__r) => #krate::ColumnReader::read(__r, __row)?,
                        ::std::option::Option::None => #expr,
                    }
                }
            } else {
                quote! { #ident: #krate::ColumnReader::read(&self.#ident, __row)? }
            }
        })
        .collect();

    Ok(quote! {
        /// Generated per-batch row reader.
        #[doc(hidden)]
        #vis struct #batch_reader_ident<#lt> {
            #(#reader_fields,)*
            __len: usize,
        }

        impl<#lt> #krate::__rt::StructReader<#lt, #name #ty_generics> for #batch_reader_ident<#lt> #where_clause {
            fn bind_parts(
                __fields: &#lt [#krate::__rt::ir::schema::IrField],
                __cols: &#lt [#krate::__rt::ir::IrColumn],
                __len: usize,
            ) -> #krate::__rt::Result<Self> {
                Self::bind_parts_with_metadata(
                    __fields,
                    __cols,
                    __len,
                    #krate::__rt::BindMetadata::None,
                )
            }

            fn bind_parts_with_metadata(
                __fields: &#lt [#krate::__rt::ir::schema::IrField],
                __cols: &#lt [#krate::__rt::ir::IrColumn],
                __len: usize,
                __metadata: #krate::__rt::BindMetadata<'_>,
            ) -> #krate::__rt::Result<Self> {
                let _ = __metadata;
                #(#bind_stmts)*
                ::std::result::Result::Ok(Self {
                    #(#active_idents,)*
                    __len,
                })
            }

            #[inline]
            fn read_at(&self, __row: usize) -> #krate::__rt::Result<#name #ty_generics> {
                ::std::result::Result::Ok(#name {
                    #(#read_field_inits,)*
                })
            }
        }

        impl<#lt> #krate::RowBatchReader<#lt, #name #ty_generics> for #batch_reader_ident<#lt> #where_clause {
            #[inline]
            fn len(&self) -> usize {
                self.__len
            }

            #[inline]
            fn read_row(&self, index: usize) -> #krate::__rt::Result<#name #ty_generics> {
                if index >= self.__len {
                    return ::std::result::Result::Err(#krate::__rt::ParquetError::invalid_input(
                        ::std::format!("row {index} out of bounds for batch length {}", self.__len),
                    ));
                }
                <Self as #krate::__rt::StructReader<#lt, #name #ty_generics>>::read_at(self, index)
            }
        }

        impl<#lt> #krate::ParquetRead<#lt> for #name #ty_generics #where_clause {
            type BatchReader = #batch_reader_ident<#lt>;

            fn bind_batch(batch: &#lt #krate::__rt::ir::IrBatch) -> #krate::__rt::Result<Self::BatchReader> {
                Self::bind_batch_with_metadata(
                    batch,
                    #krate::__rt::BindMetadata::Map(batch.schema().metadata()),
                )
            }

            fn bind_batch_with_metadata(
                batch: &#lt #krate::__rt::ir::IrBatch,
                metadata: #krate::__rt::BindMetadata<'_>,
            ) -> #krate::__rt::Result<Self::BatchReader> {
                <#batch_reader_ident<#lt> as #krate::__rt::StructReader<#lt, Self>>::bind_parts_with_metadata(
                    batch.schema().fields(),
                    batch.columns(),
                    batch.num_rows(),
                    metadata,
                )
            }
        }

        #row_view_impl

        impl<#lt> #krate::ParquetValueRead<#lt> for #name #ty_generics #where_clause {
            type Reader = #krate::__rt::StructColumnReader<#lt, #batch_reader_ident<#lt>>;

            fn bind(
                field: &#lt #krate::__rt::ir::schema::IrField,
                column: &#lt #krate::__rt::ir::IrColumn,
            ) -> #krate::__rt::Result<Self::Reader> {
                #krate::__rt::StructColumnReader::<#lt, #batch_reader_ident<#lt>>::bind::<Self>(
                    field,
                    column,
                )
            }

            fn bind_with_metadata(
                field: &#lt #krate::__rt::ir::schema::IrField,
                column: &#lt #krate::__rt::ir::IrColumn,
                metadata: #krate::__rt::BindMetadata<'_>,
            ) -> #krate::__rt::Result<Self::Reader> {
                #krate::__rt::StructColumnReader::<#lt, #batch_reader_ident<#lt>>::bind_with_metadata::<Self>(
                    field,
                    column,
                    metadata,
                )
            }
        }
    })
}

fn expand_transparent_struct(
    input: &DeriveInput,
    fields: &FieldsUnnamed,
    container: &ContainerAttrs,
    mode: Mode,
) -> Result<TokenStream> {
    if fields.unnamed.len() != 1 {
        return Err(Error::new(
            fields.span(),
            "`#[parquet(transparent)]` requires exactly one field",
        ));
    }
    if let Some(span) = container.sort_by_span {
        return Err(Error::new(
            span,
            "`#[parquet(sort_by(...))]` is only valid on named structs",
        ));
    }
    if let Some(span) = container.rename_all_span {
        return Err(Error::new(
            span,
            "`#[parquet(rename_all = ...)]` is not valid on `#[parquet(transparent)]` structs",
        ));
    }
    let inner_field = &fields.unnamed[0];
    let inner_attrs = FieldAttrs::parse(&inner_field.attrs)?;
    if let Some(span) = inner_attrs.rename_span {
        return Err(Error::new(
            span,
            "`rename` is not valid on `#[parquet(transparent)]` fields; place it on the enclosing struct field",
        ));
    }
    if let Some(span) = inner_attrs.field_id_span {
        return Err(Error::new(
            span,
            "`field_id` is not valid on `#[parquet(transparent)]` fields; place it on the enclosing struct field",
        ));
    }
    if let Some(span) = inner_attrs.default_span {
        return Err(Error::new(
            span,
            "`default` is not valid on `#[parquet(transparent)]` fields; place it on the enclosing struct field",
        ));
    }
    if let Some(span) = inner_attrs.skip_span {
        return Err(Error::new(
            span,
            "`skip` is not valid on `#[parquet(transparent)]` fields",
        ));
    }
    if let Some(span) = inner_attrs.storage_span {
        return Err(Error::new(
            span,
            "writer storage attributes are not valid on `#[parquet(transparent)]` fields; place them on the enclosing struct field",
        ));
    }
    let inner_ty = &inner_field.ty;
    let static_inner_ty = replace_lifetimes_with_static(inner_ty);
    let name = &input.ident;
    let krate = &container.crate_path;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let data_type_body = if inner_attrs.logical.is_some() {
        let field_expr = build_field_expr_with_ty(krate, inner_ty, "", &inner_attrs);
        quote! { (#field_expr).data_type().clone() }
    } else {
        quote! { <#inner_ty as #krate::ParquetType>::data_type() }
    };

    let (handle_ty, make_handle_body) = match inner_attrs.logical {
        Some(LogicalAttr::Float16) => (
            quote! { #krate::Col<#krate::F16> },
            quote! { #krate::Col::<#krate::F16>::from_steps(steps) },
        ),
        Some(LogicalAttr::Geometry { .. } | LogicalAttr::Geography { .. }) => (
            quote! { #krate::GeospatialCol },
            quote! { #krate::GeospatialCol::from_steps(steps) },
        ),
        _ => (
            quote! { <#static_inner_ty as #krate::ParquetFieldCol>::Handle },
            quote! { <#static_inner_ty as #krate::ParquetFieldCol>::make_handle(steps) },
        ),
    };

    let schema_tokens = quote! {
        impl #impl_generics #krate::ParquetType for #name #ty_generics #where_clause {
            const NULLABLE: bool = <#inner_ty as #krate::ParquetType>::NULLABLE;

            fn data_type() -> #krate::__rt::ir::schema::IrType {
                #data_type_body
            }

            fn collect_fields(
                prefix: &[#krate::RowFieldStep],
                out: &mut ::std::vec::Vec<#krate::RowField>,
            ) {
                <#inner_ty as #krate::ParquetType>::collect_fields(prefix, out);
            }

            fn collect_column_settings(
                prefix: &[&str],
                out: &mut ::std::vec::Vec<#krate::ColumnSetting>,
            ) {
                <#inner_ty as #krate::ParquetType>::collect_column_settings(prefix, out);
            }
        }

        impl #impl_generics #krate::ParquetListElement for #name #ty_generics #where_clause {}

        impl #impl_generics #krate::ParquetFieldCol for #name #ty_generics #where_clause {
            type Handle = #handle_ty;

            fn make_handle(steps: ::std::vec::Vec<#krate::ColumnStep>) -> Self::Handle {
                #make_handle_body
            }
        }
    };

    let write_tokens = if mode.write {
        let builder_ty = field_builder_ty(krate, &static_inner_ty, inner_attrs.logical.as_ref());
        expand_delegating_builder(
            name,
            &input.generics,
            krate,
            builder_ty.clone(),
            quote! { #inner_ty },
            quote! { <#builder_ty as #krate::ColumnBuilder<#inner_ty>>::push(inner, &value.0) },
        )
    } else {
        quote! {}
    };

    let read_tokens = if mode.read {
        let lt = single_lifetime(&input.generics)?
            .unwrap_or_else(|| Lifetime::new("'__par1", Span::call_site()));
        if inner_attrs.logical.is_some() {
            let reader_ty = match inner_attrs.logical {
                Some(LogicalAttr::Uuid) => {
                    quote! { <#inner_ty as #krate::UuidRead<#lt>>::UuidReader }
                }
                Some(LogicalAttr::Decimal { .. }) => {
                    quote! { <#inner_ty as #krate::DecimalRead<#lt>>::DecimalReader }
                }
                Some(LogicalAttr::Geometry { .. }) => {
                    quote! { <#inner_ty as #krate::GeometryRead<#lt>>::GeometryReader }
                }
                Some(LogicalAttr::Geography { .. }) => {
                    quote! { <#inner_ty as #krate::GeographyRead<#lt>>::GeographyReader }
                }
                _ => quote! { <#inner_ty as #krate::ParquetValueRead<#lt>>::Reader },
            };
            let bind_inner = match inner_attrs.logical {
                Some(LogicalAttr::Uuid) => {
                    quote! { <#inner_ty as #krate::UuidRead<#lt>>::bind_uuid(field, column)? }
                }
                Some(LogicalAttr::Decimal { .. }) => {
                    quote! { <#inner_ty as #krate::DecimalRead<#lt>>::bind_decimal(field, column)? }
                }
                Some(LogicalAttr::Geometry { .. }) => {
                    quote! { <#inner_ty as #krate::GeometryRead<#lt>>::bind_geometry(field, column)? }
                }
                Some(LogicalAttr::Geography { .. }) => {
                    quote! { <#inner_ty as #krate::GeographyRead<#lt>>::bind_geography(field, column)? }
                }
                _ => quote! {
                    <#inner_ty as #krate::ParquetValueRead<#lt>>::bind_with_metadata(
                        field,
                        column,
                        metadata,
                    )?
                },
            };
            quote! {
                impl<#lt> #krate::__rt::MapRead<#lt> for #name #ty_generics #where_clause {
                    type Inner = #inner_ty;

                    #[inline]
                    fn map_read(__value: #inner_ty) -> #krate::__rt::Result<Self> {
                        ::std::result::Result::Ok(#name(__value))
                    }
                }

                impl<#lt> #krate::ParquetValueRead<#lt> for #name #ty_generics #where_clause {
                    type Reader = #krate::__rt::MapReader<#reader_ty, Self>;

                    fn bind(
                        field: &#lt #krate::__rt::ir::schema::IrField,
                        column: &#lt #krate::__rt::ir::IrColumn,
                    ) -> #krate::__rt::Result<Self::Reader> {
                        Self::bind_with_metadata(field, column, #krate::__rt::BindMetadata::None)
                    }

                    fn bind_with_metadata(
                        field: &#lt #krate::__rt::ir::schema::IrField,
                        column: &#lt #krate::__rt::ir::IrColumn,
                        metadata: #krate::__rt::BindMetadata<'_>,
                    ) -> #krate::__rt::Result<Self::Reader> {
                        #krate::check_expected_type_with_metadata(
                            field.name(),
                            &<Self as #krate::ParquetType>::data_type(),
                            field.data_type(),
                            metadata,
                        )?;
                        ::std::result::Result::Ok(#krate::__rt::MapReader::new(#bind_inner))
                    }
                }
            }
        } else {
            expand_delegating_reader(
                name,
                &input.generics,
                &lt,
                krate,
                quote! { #inner_ty },
                quote! { ::std::result::Result::Ok(#name(__value)) },
            )
        }
    } else {
        quote! {}
    };

    Ok(quote! {
        #schema_tokens
        #write_tokens
        #read_tokens
    })
}

fn expand_unit_enum(
    input: &DeriveInput,
    data_enum: &DataEnum,
    container: &ContainerAttrs,
    mode: Mode,
) -> Result<TokenStream> {
    if data_enum.variants.is_empty() {
        return Err(Error::new(
            input.ident.span(),
            "Parquet enum derive requires at least one unit variant",
        ));
    }
    if input.generics.lifetimes().next().is_some() {
        return Err(Error::new(
            input.generics.span(),
            "unit enums cannot carry lifetime parameters",
        ));
    }
    let mut variants = Vec::with_capacity(data_enum.variants.len());
    let mut seen_wires: std::collections::HashMap<String, &Ident> =
        std::collections::HashMap::with_capacity(data_enum.variants.len());
    for variant in &data_enum.variants {
        if !matches!(variant.fields, Fields::Unit) {
            return Err(Error::new(
                variant.span(),
                "Parquet has no union type; only unit enum variants are supported",
            ));
        }
        let vattrs = VariantAttrs::parse(&variant.attrs)?;
        let wire = wire_name(
            &variant.ident,
            vattrs.rename.as_deref(),
            container.rename_all,
        );
        if let Some(prev) = seen_wires.insert(wire.clone(), &variant.ident) {
            let span = vattrs.rename_span.unwrap_or_else(|| variant.ident.span());
            return Err(Error::new(
                span,
                format!(
                    "duplicate Parquet enum wire name {wire:?} on variant `{}` (already used by `{prev}`)",
                    variant.ident
                ),
            ));
        }
        variants.push((&variant.ident, wire));
    }

    let name = &input.ident;
    let krate = &container.crate_path;

    let to_str_arms: Vec<TokenStream> = variants
        .iter()
        .map(|(ident, wire)| quote! { Self::#ident => #wire })
        .collect();
    let from_str_arms: Vec<TokenStream> = variants
        .iter()
        .map(|(ident, wire)| quote! { #wire => ::std::result::Result::Ok(#name::#ident) })
        .collect();

    let core_tokens = quote! {
        impl #name {
            /// Returns the Parquet string representation of this variant.
            #[inline]
            #[must_use]
            pub const fn as_parquet_str(&self) -> &'static str {
                match self {
                    #(#to_str_arms,)*
                }
            }
        }

        impl #krate::ParquetType for #name {
            fn data_type() -> #krate::__rt::ir::schema::IrType {
                #krate::__rt::ir::schema::IrType::Utf8
            }
        }

        impl #krate::ParquetListElement for #name {}

        impl #krate::ParquetFieldCol for #name {
            type Handle = #krate::Col<Self>;

            fn make_handle(steps: ::std::vec::Vec<#krate::ColumnStep>) -> Self::Handle {
                #krate::Col::from_steps(steps)
            }
        }

        impl #krate::BytesColType for #name {}

        impl #krate::ParquetEnumStr for #name {
            #[inline]
            fn as_str(&self) -> &str {
                self.as_parquet_str()
            }
        }
    };

    let write_tokens = if mode.write {
        expand_delegating_builder(
            name,
            &input.generics,
            krate,
            quote! { #krate::column::StrBuilder },
            quote! { &'static str },
            quote! {
                <#krate::column::StrBuilder as #krate::ColumnBuilder<&str>>::push(
                    inner,
                    &value.as_parquet_str(),
                )
            },
        )
    } else {
        quote! {}
    };

    let read_tokens = if mode.read {
        let lt = Lifetime::new("'__par1", Span::call_site());
        let enum_name = name.to_string();
        expand_delegating_reader(
            name,
            &input.generics,
            &lt,
            krate,
            quote! { &#lt str },
            quote! {
                match __value {
                    #(#from_str_arms,)*
                    other => ::std::result::Result::Err(#krate::__rt::ParquetError::invalid_input(
                        ::std::format!("unknown {} variant {:?}", #enum_name, other),
                    )),
                }
            },
        )
    } else {
        quote! {}
    };

    Ok(quote! {
        #core_tokens
        #write_tokens
        #read_tokens
    })
}

fn field_builder_ty(krate: &Path, ty: &Type, logical: Option<&LogicalAttr>) -> TokenStream {
    match logical {
        Some(LogicalAttr::TimeMs) => quote! { <#ty as #krate::Time32Target>::MillisBuilder },
        Some(LogicalAttr::TimeUs) => quote! { <#ty as #krate::Time64Target>::MicrosBuilder },
        Some(LogicalAttr::TimeNs) => quote! { <#ty as #krate::Time64Target>::NanosBuilder },
        Some(LogicalAttr::TimestampMs) => {
            quote! { <#ty as #krate::TimestampTarget>::MillisBuilder }
        }
        Some(LogicalAttr::TimestampUs) => {
            quote! { <#ty as #krate::TimestampTarget>::MicrosBuilder }
        }
        Some(LogicalAttr::TimestampNs) => {
            quote! { <#ty as #krate::TimestampTarget>::NanosBuilder }
        }
        Some(LogicalAttr::Decimal { precision, scale }) => {
            quote! { <#ty as #krate::DecimalTarget>::Builder<#precision, #scale> }
        }
        _ => quote! { <#ty as #krate::ParquetValueWrite>::Builder },
    }
}

fn timestamp_field_expr(
    krate: &Path,
    ty: &Type,
    col_name: &str,
    unit: TokenStream,
    tz: Option<&str>,
) -> TokenStream {
    match tz {
        Some(tz) => quote! { #krate::timestamp_field_tz::<#ty>(#col_name, #unit, #tz) },
        None => {
            quote! { #krate::timestamp_field::<#ty>(#col_name, #unit, ::std::option::Option::None) }
        }
    }
}

fn build_field_expr(krate: &Path, f: &ParsedField<'_>) -> TokenStream {
    build_field_expr_with_ty(krate, f.ty, &f.col_name, &f.attrs)
}

fn build_field_expr_with_ty(
    krate: &Path,
    ty: &Type,
    col_name: &str,
    attrs: &FieldAttrs,
) -> TokenStream {
    let base = match &attrs.logical {
        None => quote! { <#ty as #krate::ParquetType>::field(#col_name) },
        Some(LogicalAttr::Date) => quote! { #krate::date_field::<#ty>(#col_name) },
        Some(LogicalAttr::TimeMs) => quote! {
            #krate::time32_field::<#ty>(#col_name, #krate::__rt::ir::schema::TimeUnit::Millisecond)
        },
        Some(LogicalAttr::TimeUs) => quote! {
            #krate::time64_field::<#ty>(#col_name, #krate::__rt::ir::schema::TimeUnit::Microsecond)
        },
        Some(LogicalAttr::TimeNs) => quote! {
            #krate::time64_field::<#ty>(#col_name, #krate::__rt::ir::schema::TimeUnit::Nanosecond)
        },
        Some(LogicalAttr::TimestampMs) => timestamp_field_expr(
            krate,
            ty,
            col_name,
            quote! { #krate::__rt::ir::schema::TimeUnit::Millisecond },
            attrs.tz.as_deref(),
        ),
        Some(LogicalAttr::TimestampUs) => timestamp_field_expr(
            krate,
            ty,
            col_name,
            quote! { #krate::__rt::ir::schema::TimeUnit::Microsecond },
            attrs.tz.as_deref(),
        ),
        Some(LogicalAttr::TimestampNs) => timestamp_field_expr(
            krate,
            ty,
            col_name,
            quote! { #krate::__rt::ir::schema::TimeUnit::Nanosecond },
            attrs.tz.as_deref(),
        ),
        Some(LogicalAttr::Decimal { precision, scale }) => quote! {
            #krate::decimal_field::<#ty, #precision, #scale>(#col_name)
        },
        Some(LogicalAttr::Float16) => quote! { #krate::float16_field::<#ty>(#col_name) },
        Some(LogicalAttr::Uuid) => quote! { #krate::uuid_field::<#ty>(#col_name) },
        Some(LogicalAttr::Geometry { crs }) => {
            let crs_tokens = opt_tokens(crs.as_deref());
            quote! { #krate::geometry_field::<#ty>(#col_name, #crs_tokens) }
        }
        Some(LogicalAttr::Geography { crs, algorithm }) => {
            let crs_tokens = opt_tokens(crs.as_deref());
            let alg_tokens = geo_algorithm_tokens(krate, *algorithm);
            quote! { #krate::geography_field::<#ty>(#col_name, #crs_tokens, #alg_tokens) }
        }
    };
    if let Some(id) = attrs.field_id {
        quote! { #krate::field_with_id(#base, #id) }
    } else {
        base
    }
}

fn default_value_expr(default: &FieldDefault) -> TokenStream {
    match default {
        FieldDefault::None | FieldDefault::Trait => quote! { ::std::default::Default::default() },
        FieldDefault::Expr(expr) => quote! { #expr },
    }
}

fn opt_tokens<T: quote::ToTokens>(v: Option<T>) -> TokenStream {
    match v {
        Some(val) => quote! { ::std::option::Option::Some(#val) },
        None => quote! { ::std::option::Option::None },
    }
}

fn geo_algorithm_tokens(krate: &Path, algorithm: Option<GeoAlgorithmAttr>) -> TokenStream {
    match algorithm {
        None => quote! { ::std::option::Option::None },
        Some(GeoAlgorithmAttr::Spherical) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::EdgeInterpolationAlgorithm::SPHERICAL)
        },
        Some(GeoAlgorithmAttr::Vincenty) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::EdgeInterpolationAlgorithm::VINCENTY)
        },
        Some(GeoAlgorithmAttr::Thomas) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::EdgeInterpolationAlgorithm::THOMAS)
        },
        Some(GeoAlgorithmAttr::Andoyer) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::EdgeInterpolationAlgorithm::ANDOYER)
        },
        Some(GeoAlgorithmAttr::Karney) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::EdgeInterpolationAlgorithm::KARNEY)
        },
    }
}

fn compression_tokens(krate: &Path, comp: Option<CompressionAttr>) -> TokenStream {
    match comp {
        None => quote! { ::std::option::Option::None },
        Some(CompressionAttr::Uncompressed) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Compression::UNCOMPRESSED) }
        }
        Some(CompressionAttr::Snappy) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Compression::SNAPPY) }
        }
        Some(CompressionAttr::Lz4) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Compression::LZ4) }
        }
        Some(CompressionAttr::Lz4Raw) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Compression::LZ4_RAW) }
        }
        Some(CompressionAttr::Zstd(None)) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::Compression::ZSTD(
                #krate::__rt::format::types::ZstdLevel::default()
            ))
        },
        Some(CompressionAttr::Zstd(Some(lvl))) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::Compression::ZSTD(
                #krate::__rt::format::types::ZstdLevel::try_new(#lvl)
                    .expect("zstd level validated at macro expansion time")
            ))
        },
        Some(CompressionAttr::Gzip(None)) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::Compression::GZIP(
                #krate::__rt::format::types::GzipLevel::default()
            ))
        },
        Some(CompressionAttr::Gzip(Some(lvl))) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::Compression::GZIP(
                #krate::__rt::format::types::GzipLevel::try_new(#lvl)
                    .expect("gzip level validated at macro expansion time")
            ))
        },
        Some(CompressionAttr::Brotli(None)) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::Compression::BROTLI(
                #krate::__rt::format::types::BrotliLevel::default()
            ))
        },
        Some(CompressionAttr::Brotli(Some(lvl))) => quote! {
            ::std::option::Option::Some(#krate::__rt::format::types::Compression::BROTLI(
                #krate::__rt::format::types::BrotliLevel::try_new(#lvl)
                    .expect("brotli level validated at macro expansion time")
            ))
        },
    }
}

fn encoding_tokens(krate: &Path, enc: Option<EncodingAttr>) -> TokenStream {
    match enc {
        None => quote! { ::std::option::Option::None },
        Some(EncodingAttr::Plain) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Encoding::PLAIN) }
        }
        Some(EncodingAttr::Rle) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Encoding::RLE) }
        }
        Some(EncodingAttr::DeltaBinaryPacked) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Encoding::DELTA_BINARY_PACKED) }
        }
        Some(EncodingAttr::DeltaLengthByteArray) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Encoding::DELTA_LENGTH_BYTE_ARRAY) }
        }
        Some(EncodingAttr::DeltaByteArray) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Encoding::DELTA_BYTE_ARRAY) }
        }
        Some(EncodingAttr::ByteStreamSplit) => {
            quote! { ::std::option::Option::Some(#krate::__rt::format::types::Encoding::BYTE_STREAM_SPLIT) }
        }
    }
}

fn bloom_tokens(krate: &Path, bloom: Option<BloomAttr>) -> TokenStream {
    match bloom {
        None => quote! { ::std::option::Option::None },
        Some(b) => {
            let fpp = opt_tokens(b.fpp);
            let ndv = opt_tokens(b.ndv);
            quote! {
                ::std::option::Option::Some(#krate::BloomSetting { fpp: #fpp, ndv: #ndv })
            }
        }
    }
}

fn stats_tokens(krate: &Path, stats: Option<StatsAttr>) -> TokenStream {
    match stats {
        None => quote! { ::std::option::Option::None },
        Some(StatsAttr::None) => {
            quote! { ::std::option::Option::Some(#krate::StatsMode::None) }
        }
        Some(StatsAttr::Chunk) => {
            quote! { ::std::option::Option::Some(#krate::StatsMode::Chunk) }
        }
        Some(StatsAttr::Page) => {
            quote! { ::std::option::Option::Some(#krate::StatsMode::Page) }
        }
    }
}

/// Rewrites every explicit or elided reference lifetime in `ty` to `'static`
/// so generated builder / `Cols` structs never require phantom lifetimes.
fn replace_lifetimes_with_static(ty: &Type) -> Type {
    let mut ty = ty.clone();
    rewrite_type_lifetimes(&mut ty);
    ty
}

fn rewrite_type_lifetimes(ty: &mut Type) {
    match ty {
        Type::Reference(r) => {
            r.lifetime = Some(Lifetime::new("'static", Span::call_site()));
            rewrite_type_lifetimes(&mut r.elem);
        }
        Type::Path(p) => {
            for seg in &mut p.path.segments {
                if let syn::PathArguments::AngleBracketed(args) = &mut seg.arguments {
                    for arg in &mut args.args {
                        match arg {
                            syn::GenericArgument::Lifetime(lt) => {
                                *lt = Lifetime::new("'static", Span::call_site());
                            }
                            syn::GenericArgument::Type(inner) => rewrite_type_lifetimes(inner),
                            syn::GenericArgument::AssocType(assoc) => {
                                rewrite_type_lifetimes(&mut assoc.ty);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Type::Slice(s) => rewrite_type_lifetimes(&mut s.elem),
        Type::Array(a) => rewrite_type_lifetimes(&mut a.elem),
        Type::Tuple(t) => {
            for elem in &mut t.elems {
                rewrite_type_lifetimes(elem);
            }
        }
        Type::Paren(p) => rewrite_type_lifetimes(&mut p.elem),
        Type::Group(g) => rewrite_type_lifetimes(&mut g.elem),
        _ => {}
    }
}

fn tokens_mention_lifetime(stream: TokenStream, ident: &syn::Ident) -> bool {
    let mut iter = stream.into_iter().peekable();
    while let Some(tt) = iter.next() {
        match tt {
            proc_macro2::TokenTree::Punct(p)
                if p.as_char() == '\'' && p.spacing() == proc_macro2::Spacing::Joint =>
            {
                if let Some(proc_macro2::TokenTree::Ident(id)) = iter.peek()
                    && id == ident
                {
                    return true;
                }
            }
            proc_macro2::TokenTree::Group(g) if tokens_mention_lifetime(g.stream(), ident) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expand_src(src: &str, mode: Mode) -> Result<TokenStream> {
        let input: DeriveInput = syn::parse_str(src)?;
        expand(&input, mode)
    }

    #[test]
    fn transparent_rejects_unknown_unsupported_field_and_container_attrs() {
        let cases = [
            (
                "#[parquet(transparent)] struct Bad(#[parquet(totally_nonexistent_attr_xyz)] i32);",
                "unknown field attribute `parquet(totally_nonexistent_attr_xyz)`",
            ),
            (
                "#[parquet(transparent, rename_all = \"camelCase\")] struct Bad(i32);",
                "`#[parquet(rename_all = ...)]` is not valid on `#[parquet(transparent)]` structs",
            ),
            (
                "#[parquet(transparent, sort_by(x))] struct Bad(i32);",
                "`#[parquet(sort_by(...))]` is only valid on named structs",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(rename = \"x\")] i32);",
                "`rename` is not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(field_id = 1)] i32);",
                "`field_id` is not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(default)] i32);",
                "`default` is not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(default = 5)] i32);",
                "`default` is not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(skip)] i32);",
                "`skip` is not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(zstd = 3)] i32);",
                "writer storage attributes are not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(plain)] i32);",
                "writer storage attributes are not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(dict)] i32);",
                "writer storage attributes are not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(bloom)] i32);",
                "writer storage attributes are not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(stats = \"page\")] i32);",
                "writer storage attributes are not valid on `#[parquet(transparent)]` fields",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(tz = \"UTC\")] i64);",
                "`tz` requires `timestamp_ms`, `timestamp_us`, or `timestamp_ns`",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(decimal(0, 0))] i32);",
                "decimal precision must be in 1..=38",
            ),
            (
                "#[parquet(transparent)] struct Bad(#[parquet(date, uuid)] i32);",
                "conflicting or duplicate logical type attribute",
            ),
        ];

        for (src, expected) in cases {
            for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
                let err = expand_src(src, mode)
                    .expect_err(&format!("expected error for `{src}`"))
                    .to_string();
                assert!(
                    err.contains(expected),
                    "for `{src}`, expected error containing `{expected}`, got `{err}`"
                );
            }
        }
    }

    #[test]
    fn transparent_accepts_logical_attrs_in_all_modes() {
        let valid = [
            "#[parquet(transparent)] struct Plain(i32);",
            "#[parquet(transparent)] struct Price(#[parquet(decimal(9, 2))] i32);",
            "#[parquet(transparent)] struct OptPrice(#[parquet(decimal(9, 2))] Option<i32>);",
            "#[parquet(transparent)] struct Day(#[parquet(date)] i32);",
            "#[parquet(transparent)] struct Tms(#[parquet(time_ms)] i32);",
            "#[parquet(transparent)] struct Tus(#[parquet(time_us)] i64);",
            "#[parquet(transparent)] struct Tns(#[parquet(time_ns)] i64);",
            "#[parquet(transparent)] struct Ts(#[parquet(timestamp_ms, tz = \"UTC\")] i64);",
            "#[parquet(transparent)] struct Half(#[parquet(float16)] u16);",
            "#[parquet(transparent)] struct Id(#[parquet(uuid)] [u8; 16]);",
            "#[parquet(transparent)] struct Geom(#[parquet(geometry)] Vec<u8>);",
            "#[parquet(transparent)] struct GeomCrs(#[parquet(geometry(crs = \"EPSG:3857\"))] Vec<u8>);",
            "#[parquet(transparent)] struct Geog(#[parquet(geography(crs = \"OGC:CRS84\", algorithm = \"karney\"))] Vec<u8>);",
        ];

        for src in valid {
            for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
                expand_src(src, mode)
                    .unwrap_or_else(|err| panic!("unexpected error for `{src}`: {err}"));
            }
        }
    }

    #[test]
    fn geospatial_attrs_parse_valid_options_and_reject_invalid_forms() {
        let valid = [
            "struct G { #[parquet(geometry)] g: Vec<u8> }",
            "struct G { #[parquet(geometry())] g: Vec<u8> }",
            "struct G { #[parquet(geometry(crs = \"EPSG:3857\"))] g: Vec<u8> }",
            "struct G { #[parquet(geometry(crs = \"EPSG:3857\",))] g: Option<Vec<u8>> }",
            "struct G<'a> { #[parquet(geometry(crs = \"projjson:local\"))] g: &'a [u8] }",
            "struct G { #[parquet(geography)] g: Vec<u8> }",
            "struct G { #[parquet(geography())] g: Vec<u8> }",
            "struct G { #[parquet(geography(crs = \"OGC:CRS84\"))] g: Vec<u8> }",
            "struct G { #[parquet(geography(algorithm = \"spherical\"))] g: Vec<u8> }",
            "struct G { #[parquet(geography(algorithm = \"vincenty\"))] g: Vec<u8> }",
            "struct G { #[parquet(geography(algorithm = \"thomas\"))] g: Vec<u8> }",
            "struct G { #[parquet(geography(algorithm = \"andoyer\"))] g: Vec<u8> }",
            "struct G { #[parquet(geography(algorithm = \"karney\"))] g: Vec<u8> }",
            "struct G { #[parquet(geography(crs = \"EPSG:4326\", algorithm = \"karney\",))] g: Option<Vec<u8>> }",
        ];
        for src in valid {
            for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
                expand_src(src, mode)
                    .unwrap_or_else(|err| panic!("unexpected error for `{src}`: {err}"));
            }
        }

        let invalid = [
            (
                "struct Bad { #[parquet(geometry(crs = \"\"))] g: Vec<u8> }",
                "`crs` must not be empty",
            ),
            (
                "struct Bad { #[parquet(geography(crs = \"\"))] g: Vec<u8> }",
                "`crs` must not be empty",
            ),
            (
                "struct Bad { #[parquet(geometry(algorithm = \"spherical\"))] g: Vec<u8> }",
                "`algorithm` is only valid on `geography(...)`",
            ),
            (
                "struct Bad { #[parquet(geometry(crs = \"A\", crs = \"B\"))] g: Vec<u8> }",
                "duplicate `crs` in `geometry(...)`",
            ),
            (
                "struct Bad { #[parquet(geography(crs = \"A\", crs = \"B\"))] g: Vec<u8> }",
                "duplicate `crs` in `geography(...)`",
            ),
            (
                "struct Bad { #[parquet(geography(algorithm = \"spherical\", algorithm = \"karney\"))] g: Vec<u8> }",
                "duplicate `algorithm` in `geography(...)`",
            ),
            (
                "struct Bad { #[parquet(geography(algorithm = \"SPHERICAL\"))] g: Vec<u8> }",
                "unknown geography algorithm \"SPHERICAL\"",
            ),
            (
                "struct Bad { #[parquet(geography(algorithm = \"planar\"))] g: Vec<u8> }",
                "unknown geography algorithm \"planar\"",
            ),
            (
                "struct Bad { #[parquet(geometry(edges = \"planar\"))] g: Vec<u8> }",
                "unknown `geometry` option \"edges\"",
            ),
            (
                "struct Bad { #[parquet(geography(edges = \"spherical\"))] g: Vec<u8> }",
                "unknown `geography` option \"edges\"",
            ),
            (
                "struct Bad { #[parquet(geometry = \"EPSG:3857\")] g: Vec<u8> }",
                "use `geometry(crs = \"...\")`",
            ),
            (
                "struct Bad { #[parquet(geography = \"OGC:CRS84\")] g: Vec<u8> }",
                "use `geography(crs = \"...\", algorithm = \"...\")`",
            ),
            (
                "struct Bad { #[parquet(geometry, geography)] g: Vec<u8> }",
                "conflicting or duplicate logical type attribute",
            ),
            (
                "struct Bad { #[parquet(geometry, uuid)] g: Vec<u8> }",
                "conflicting or duplicate logical type attribute",
            ),
            (
                "struct Bad { #[parquet(geometry, tz = \"UTC\")] g: Vec<u8> }",
                "`tz` requires `timestamp_ms`, `timestamp_us`, or `timestamp_ns`",
            ),
            (
                "struct Bad { #[parquet(skip, geometry)] g: Vec<u8> }",
                "`skip` cannot be combined",
            ),
        ];
        for (src, expected) in invalid {
            for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
                let err = expand_src(src, mode)
                    .expect_err(&format!("expected error for `{src}`"))
                    .to_string();
                assert!(
                    err.contains(expected),
                    "for `{src}`, expected error containing `{expected}`, got `{err}`"
                );
            }
        }
    }

    #[test]
    fn named_struct_rejects_duplicate_wire_names_and_sibling_field_ids() {
        let cases = [
            (
                "#[parquet(rename_all = \"lowercase\")] struct Dup { foo_bar: i32, foobar: i32 }",
                "duplicate Parquet column name \"foobar\"",
            ),
            (
                "#[parquet(rename_all = \"camelCase\")] struct Dup { foo_bar: i32, fooBar: i32 }",
                "duplicate Parquet column name \"fooBar\"",
            ),
            (
                "struct Dup { #[parquet(rename = \"x\")] a: i32, x: i32 }",
                "duplicate Parquet column name \"x\"",
            ),
            (
                "struct Dup { x: i32, #[parquet(rename = \"x\")] a: i32 }",
                "duplicate Parquet column name \"x\"",
            ),
            (
                "struct Dup { #[parquet(rename = \"same\")] a: i32, #[parquet(rename = \"same\")] b: i32 }",
                "duplicate Parquet column name \"same\"",
            ),
            (
                "struct Dup { r#type: i32, #[parquet(rename = \"type\")] kind: i32 }",
                "duplicate Parquet column name \"type\"",
            ),
            (
                "struct Dup { #[parquet(field_id = 7)] a: i32, #[parquet(field_id = 7)] b: i32 }",
                "duplicate Parquet field_id 7",
            ),
            (
                "struct Dup { #[parquet(rename = \"x\", field_id = 1)] a: i32, #[parquet(rename = \"x\", field_id = 2)] b: i32 }",
                "duplicate Parquet column name \"x\"",
            ),
        ];

        for (src, expected) in cases {
            for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
                let err = expand_src(src, mode)
                    .expect_err(&format!("expected error for `{src}`"))
                    .to_string();
                assert!(
                    err.contains(expected),
                    "for `{src}`, expected error containing `{expected}`, got `{err}`"
                );
            }
        }

        // Skipped fields do not participate in wire-name collision checks.
        let allowed = [
            "struct OkSkip { #[parquet(skip)] x: i32, #[parquet(rename = \"x\")] y: i32 }",
            "#[parquet(rename_all = \"lowercase\")] struct OkSkipRenameAll { #[parquet(skip)] foo_bar: i32, foobar: i32 }",
            "struct OkRaw { r#type: i32, kind: i32 }",
        ];
        for src in allowed {
            for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
                expand_src(src, mode)
                    .unwrap_or_else(|err| panic!("unexpected error for `{src}`: {err}"));
            }
        }
    }

    #[test]
    fn unit_enum_rejects_duplicate_wire_names() {
        let cases = [
            (
                "#[parquet(rename_all = \"lowercase\")] enum Dup { FooBar, Foobar }",
                "duplicate Parquet enum wire name \"foobar\"",
            ),
            (
                "#[parquet(rename_all = \"snake_case\")] enum Dup { FooBar, Foo_Bar }",
                "duplicate Parquet enum wire name \"foo_bar\"",
            ),
            (
                "enum Dup { #[parquet(rename = \"B\")] A, B }",
                "duplicate Parquet enum wire name \"B\"",
            ),
            (
                "enum Dup { A, #[parquet(rename = \"A\")] B }",
                "duplicate Parquet enum wire name \"A\"",
            ),
            (
                "enum Dup { #[parquet(rename = \"same\")] A, #[parquet(rename = \"same\")] B }",
                "duplicate Parquet enum wire name \"same\"",
            ),
            (
                "enum Dup { r#type, #[parquet(rename = \"type\")] Kind }",
                "duplicate Parquet enum wire name \"type\"",
            ),
        ];

        for (src, expected) in cases {
            for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
                let err = expand_src(src, mode)
                    .expect_err(&format!("expected error for `{src}`"))
                    .to_string();
                assert!(
                    err.contains(expected),
                    "for `{src}`, expected error containing `{expected}`, got `{err}`"
                );
            }
        }

        // Distinct wire names remain valid.
        let valid = "#[parquet(rename_all = \"lowercase\")] enum OkEnum { Foo, #[parquet(rename = \"bar_custom\")] Bar }";
        for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
            expand_src(valid, mode)
                .unwrap_or_else(|err| panic!("unexpected error for `{valid}`: {err}"));
        }
    }

    #[test]
    fn default_expr_parses_string_prefixed_and_stringified_expressions() {
        let valid = [
            "struct R { id: i32, #[parquet(default = \"unknown\".to_string())] s: String }",
            "struct R { id: i32, #[parquet(default = \"fallback\".into())] s: String }",
            "struct R { id: i32, #[parquet(default = \"a\".to_owned())] s: String }",
            "struct R { id: i32, #[parquet(default = \"a\".to_string() + \"b\")] s: String }",
            "struct R { id: i32, #[parquet(default = \"abc\".len() as i32)] n: i32 }",
            "struct R { id: i32, #[parquet(default = \"hello\" == \"world\")] b: bool }",
            "struct R { id: i32, #[parquet(default = \"unknown\".to_string(), rename = \"lbl\", field_id = 5)] s: String }",
            "struct R<'a> { id: i32, #[parquet(default = (\"hello\"))] s: &'a str }",
            "struct R { id: i32, #[parquet(default = r#\"raw\"#.to_string())] s: String }",
            "struct R { id: i32, #[parquet(default = \"my_fn()\")] n: i32 }",
            "struct R { id: i32, #[parquet(default = \"42\")] n: i32 }",
            "struct R<'a> { id: i32, #[parquet(default = \"\\\"literal\\\"\")] s: &'a str }",
            "struct R { id: i32, #[parquet(default = \"String::from(\\\"x\\\")\")] s: String }",
            "struct R { id: i32, #[parquet(skip, default = \"skipped\".to_owned())] s: String }",
        ];

        for src in valid {
            for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
                expand_src(src, mode)
                    .unwrap_or_else(|err| panic!("unexpected error for `{src}`: {err}"));
            }
        }

        // Invalid standalone stringified expression still fails with a parse error.
        let invalid = "struct R { id: i32, #[parquet(default = \"not valid @@\")] n: i32 }";
        for mode in [Mode::ROW, Mode::READ, Mode::WRITE, Mode::SCHEMA] {
            assert!(
                expand_src(invalid, mode).is_err(),
                "expected parse error for `{invalid}`"
            );
        }
    }
}
