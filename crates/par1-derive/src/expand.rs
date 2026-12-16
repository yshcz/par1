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
    BloomAttr, CompressionAttr, ContainerAttrs, DefaultSpec, EncodingAttr, FieldAttrs, LogicalAttr,
    StatsAttr, VariantAttrs, single_lifetime,
};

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
            if container.transparent {
                return Err(Error::new(
                    input.ident.span(),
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
            if container.transparent {
                return Err(Error::new(
                    input.ident.span(),
                    "`#[parquet(transparent)]` is only valid on single-field tuple structs",
                ));
            }
            if !container.sort_by.is_empty() {
                return Err(Error::new(
                    input.ident.span(),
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
        let raw_name = ident.to_string();
        let trimmed = raw_name.strip_prefix("r#").unwrap_or(&raw_name);
        let col_name = if let Some(ref renamed) = attrs.rename {
            renamed.clone()
        } else if let Some(rule) = container.rename_all {
            rule.apply(trimmed)
        } else {
            trimmed.to_string()
        };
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

    // Validate `sort_by` top-level field names and map to Parquet column names.
    let mut sort_spec_tokens = Vec::with_capacity(container.sort_by.len());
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
        sort_spec_tokens.push(quote! {
            #krate::SortSpec {
                path: &[#(#segs),*],
                descending: #desc,
                nulls_first: #nulls_first,
            }
        });
    }

    // Schema fields.
    let schema_field_exprs: Vec<TokenStream> =
        active.iter().map(|f| build_field_expr(krate, f)).collect();

    // Field specs (for automatic projection including nested partial structs and defaults).
    let any_child_field_id = active.iter().any(|f| f.attrs.field_id.is_some());
    let collect_spec_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ty = f.ty;
            let col_name = &f.col_name;
            let fid = opt_i32_tokens(f.attrs.field_id);
            let has_default = f.attrs.default.is_some();
            quote! {
                {
                    let mut child_prefix = ::std::vec::Vec::with_capacity(prefix.len() + 1);
                    child_prefix.extend_from_slice(prefix);
                    child_prefix.push(#col_name);
                    <#ty as #krate::ParquetType>::collect_field_specs(
                        &child_prefix,
                        #fid,
                        has_default || #has_default,
                        out,
                    );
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
                let dict = opt_bool_tokens(f.attrs.dictionary);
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
            quote! {
                #[doc = #doc]
                pub #ident: <#static_ty as #krate::ParquetFieldCol>::Handle
            }
        })
        .collect();
    let cols_inits: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let static_ty = replace_lifetimes_with_static(f.ty);
            let col_name = &f.col_name;
            let fid = opt_i32_tokens(f.attrs.field_id);
            quote! {
                #ident: {
                    let mut p = prefix.clone();
                    p.push(::std::string::String::from(#col_name));
                    <#static_ty as #krate::ParquetFieldCol>::make_handle(p, #fid)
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
            /// Builds column handles rooted at Parquet path `prefix`.
            #[must_use]
            pub fn from_prefix(prefix: ::std::vec::Vec<::std::string::String>) -> Self {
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

            fn make_handle(
                path: ::std::vec::Vec<::std::string::String>,
                _field_id: ::std::option::Option<i32>,
            ) -> Self::Handle {
                #cols_ident::from_prefix(path)
            }
        }

        impl #impl_generics #krate::ParquetType for #name #ty_generics #where_clause {
            fn data_type() -> #krate::__rt::ir::schema::IrType {
                #krate::__rt::ir::schema::IrType::Struct(::std::vec![#(#schema_field_exprs),*].into_boxed_slice())
            }

            fn collect_field_specs(
                prefix: &[&str],
                field_id: ::std::option::Option<i32>,
                has_default: bool,
                out: &mut ::std::vec::Vec<#krate::FieldSpec>,
            ) {
                if field_id.is_some() && !#any_child_field_id {
                    out.push(#krate::FieldSpec {
                        path: prefix.iter().map(|s| (*s).to_string()).collect(),
                        field_id,
                        has_default,
                    });
                    return;
                }
                #(#collect_spec_stmts)*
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

            fn field_specs() -> ::std::vec::Vec<#krate::FieldSpec> {
                let mut out = ::std::vec::Vec::new();
                <Self as #krate::ParquetType>::collect_field_specs(&[], ::std::option::Option::None, false, &mut out);
                out
            }

            fn column_settings() -> ::std::vec::Vec<#krate::ColumnSetting> {
                let mut out = ::std::vec::Vec::new();
                <Self as #krate::ParquetType>::collect_column_settings(&[], &mut out);
                out
            }

            fn sort_specs() -> &'static [#krate::SortSpec] {
                &[#(#sort_spec_tokens),*]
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
    let batch_builder_ident = format_ident!("__Par1{name}BatchBuilder");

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
                #krate::ColumnBuilder::push(&mut self.#ident, &value.#ident)?;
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
    let push_slice_stmts: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let ty = f.ty;
            let builder_ty = field_builder_ty(krate, ty, f.attrs.logical.as_ref());
            quote! {
                <#builder_ty as #krate::ColumnBuilder<#ty>>::reserve(&mut self.inner.#ident, rows.len());
                for row in rows {
                    #krate::ColumnBuilder::push(&mut self.inner.#ident, &row.#ident)?;
                }
            }
        })
        .collect();
    let finish_cols: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let static_ty = replace_lifetimes_with_static(f.ty);
            let builder_ty = field_builder_ty(krate, &static_ty, f.attrs.logical.as_ref());
            quote! {
                <#builder_ty as #krate::ColumnBuilder<#static_ty>>::finish(&mut self.#ident)?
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

        impl #col_builder_ident {
            fn __finish_columns(&mut self) -> #krate::__rt::Result<(::std::vec::Vec<#krate::__rt::ir::IrColumn>, usize)> {
                let len = ::std::mem::take(&mut self.__len);
                let cols = ::std::vec![#(#finish_cols),*];
                ::std::result::Result::Ok((cols, len))
            }
        }

        impl #impl_generics #krate::ColumnBuilder<#name #ty_generics> for #col_builder_ident #where_clause {
            fn reserve(&mut self, additional: usize) {
                #(#reserve_stmts)*
            }

            fn push(&mut self, value: &#name #ty_generics) -> #krate::__rt::Result<()> {
                #(#push_stmts)*
                self.__len += 1;
                ::std::result::Result::Ok(())
            }

            fn push_null_slot(&mut self) {
                #(#push_null_stmts)*
                self.__len += 1;
            }

            fn len(&self) -> usize {
                self.__len
            }

            fn finish(&mut self) -> #krate::__rt::Result<#krate::__rt::ir::IrColumn> {
                let (cols, len) = self.__finish_columns()?;
                ::std::result::Result::Ok(#krate::__rt::ir::IrColumn::from_struct(
                    cols,
                    0,
                    len,
                    ::std::option::Option::None,
                )?)
            }
        }

        impl #impl_generics #krate::ParquetValueWrite for #name #ty_generics #where_clause {
            type Builder = #col_builder_ident;
        }

        /// Generated columnar batch builder.
        #[doc(hidden)]
        #vis struct #batch_builder_ident {
            schema: ::std::sync::Arc<#krate::__rt::ir::schema::IrSchema>,
            inner: #col_builder_ident,
        }

        impl #impl_generics #krate::RowBatchBuilder<#name #ty_generics> for #batch_builder_ident #where_clause {
            fn push(&mut self, row: &#name #ty_generics) -> #krate::__rt::Result<()> {
                #krate::ColumnBuilder::push(&mut self.inner, row)
            }

            fn push_slice(&mut self, rows: &[#name #ty_generics]) -> #krate::__rt::Result<()> {
                if rows.is_empty() {
                    return ::std::result::Result::Ok(());
                }
                #(#push_slice_stmts)*
                self.inner.__len += rows.len();
                ::std::result::Result::Ok(())
            }

            fn len(&self) -> usize {
                self.inner.__len
            }

            fn finish_columns(
                &mut self,
            ) -> #krate::__rt::Result<(::std::vec::Vec<#krate::__rt::ir::IrColumn>, usize)> {
                self.inner.__finish_columns()
            }

            fn finish(&mut self) -> #krate::__rt::Result<#krate::__rt::ir::IrBatch> {
                let (cols, len) = self.inner.__finish_columns()?;
                ::std::result::Result::Ok(#krate::__rt::ir::IrBatch::try_new(
                    ::std::sync::Arc::clone(&self.schema),
                    cols,
                    len,
                )?)
            }
        }

        impl #impl_generics #krate::ParquetWrite for #name #ty_generics #where_clause {
            type BatchBuilder = #batch_builder_ident;

            fn new_batch_builder(capacity: usize) -> Self::BatchBuilder {
                let mut inner = #col_builder_ident::default();
                #krate::ColumnBuilder::<Self>::reserve(&mut inner, capacity);
                #batch_builder_ident {
                    schema: ::std::sync::Arc::new(<Self as #krate::ParquetSchema>::schema()),
                    inner,
                }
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

    let col_reader_ident = format_ident!("__Par1{name}ColumnReader");
    let batch_reader_ident = format_ident!("__Par1{name}BatchReader");

    let reader_fields: Vec<TokenStream> = active
        .iter()
        .map(|f| {
            let ident = f.ident;
            let ty = f.ty;
            let reader_ty = if matches!(f.attrs.logical, Some(LogicalAttr::Uuid)) {
                quote! { <#ty as #krate::UuidRead<#lt>>::UuidReader }
            } else {
                quote! { <#ty as #krate::ParquetValueRead<#lt>>::Reader }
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
            let fid = opt_i32_tokens(f.attrs.field_id);
            let bind_expr = if matches!(f.attrs.logical, Some(LogicalAttr::Uuid)) {
                quote! { <#ty as #krate::UuidRead<#lt>>::bind_uuid(__field, __col)? }
            } else {
                quote! { <#ty as #krate::ParquetValueRead<#lt>>::bind(__field, __col)? }
            };
            let logical_check = if f.attrs.logical.is_some() {
                let expected = build_field_expr(krate, f);
                quote! {
                    let __expected = #expected;
                    #krate::check_expected_type(#col_name, __expected.data_type(), __field.data_type())?;
                }
            } else {
                quote! {}
            };
            if f.attrs.default.is_some() {
                quote! {
                    let #ident = match #krate::column::find_child_field(__fields, #col_name, #fid) {
                        ::std::option::Option::Some(__idx) => {
                            let __field = &__fields[__idx];
                            let __col = __get_col(__idx);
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
                    let __col = __get_col(__idx);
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

        impl<#lt> #batch_reader_ident<#lt> #where_clause {
            fn __bind_parts(
                __fields: &#lt [#krate::__rt::ir::schema::IrField],
                __get_col: impl ::std::ops::Fn(usize) -> &#lt #krate::__rt::ir::IrColumn,
                __len: usize,
            ) -> #krate::__rt::Result<Self> {
                #(#bind_stmts)*
                ::std::result::Result::Ok(Self {
                    #(#active_idents,)*
                    __len,
                })
            }

            #[inline]
            fn __read_at(&self, __row: usize) -> #krate::__rt::Result<#name #ty_generics> {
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
                self.__read_at(index)
            }
        }

        impl<#lt> #krate::ParquetRead<#lt> for #name #ty_generics #where_clause {
            type BatchReader = #batch_reader_ident<#lt>;

            fn bind_batch(batch: &#lt #krate::__rt::ir::IrBatch) -> #krate::__rt::Result<Self::BatchReader> {
                #batch_reader_ident::__bind_parts(
                    batch.schema().fields(),
                    |__i| &batch.columns()[__i],
                    batch.num_rows(),
                )
            }
        }

        #row_view_impl

        /// Generated per-batch nested struct column reader.
        #[doc(hidden)]
        #vis struct #col_reader_ident<#lt> {
            name: &#lt str,
            offset: usize,
            len: usize,
            nulls: ::std::option::Option<#krate::__rt::ir::Mask<#lt>>,
            inner: #batch_reader_ident<#lt>,
        }

        impl<#lt> #krate::ColumnReader<#lt, #name #ty_generics> for #col_reader_ident<#lt> #where_clause {
            #[inline]
            fn len(&self) -> usize {
                self.len
            }

            #[inline]
            fn is_null(&self, index: usize) -> bool {
                self.nulls
                    .is_some_and(|m| index < m.len() && !m.is_valid(index))
            }

            #[inline]
            fn read(&self, index: usize) -> #krate::__rt::Result<#name #ty_generics> {
                if index >= self.len {
                    return ::std::result::Result::Err(#krate::__rt::ParquetError::invalid_input(
                        ::std::format!(
                            "column {:?}: row {index} out of bounds for length {}",
                            self.name,
                            self.len
                        ),
                    ));
                }
                if self.is_null(index) {
                    return ::std::result::Result::Err(#krate::__rt::ParquetError::invalid_input(
                        ::std::format!("column {:?}: unexpected NULL at row {index}", self.name),
                    ));
                }
                self.inner.__read_at(self.offset + index)
            }
        }

        impl<#lt> #krate::ParquetValueRead<#lt> for #name #ty_generics #where_clause {
            type Reader = #col_reader_ident<#lt>;

            fn bind(
                field: &#lt #krate::__rt::ir::schema::IrField,
                column: &#lt #krate::__rt::ir::IrColumn,
            ) -> #krate::__rt::Result<Self::Reader> {
                let (#krate::__rt::ir::schema::IrType::Struct(child_fields), #krate::__rt::ir::IrData::Struct(child_cols)) =
                    (field.data_type(), column.data())
                else {
                    return ::std::result::Result::Err(#krate::__rt::ParquetError::invalid_input(
                        ::std::format!(
                            "column {:?}: expected Struct column, found {}",
                            field.name(),
                            field.data_type()
                        ),
                    ));
                };
                if child_fields.len() != child_cols.len() {
                    return ::std::result::Result::Err(#krate::__rt::ParquetError::invalid_input(
                        ::std::format!(
                            "column {:?}: struct field count {} does not match child column count {}",
                            field.name(),
                            child_fields.len(),
                            child_cols.len()
                        ),
                    ));
                }
                let inner = #batch_reader_ident::__bind_parts(
                    child_fields,
                    |__i| &child_cols[__i],
                    column.len(),
                )?;
                ::std::result::Result::Ok(#col_reader_ident {
                    name: field.name(),
                    offset: column.offset(),
                    len: column.len(),
                    nulls: column.mask(),
                    inner,
                })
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
    if !container.sort_by.is_empty() {
        return Err(Error::new(
            input.ident.span(),
            "`#[parquet(sort_by(...))]` is only valid on named structs",
        ));
    }
    let inner_field = &fields.unnamed[0];
    let inner_ty = &inner_field.ty;
    let static_inner_ty = replace_lifetimes_with_static(inner_ty);
    let name = &input.ident;
    let vis = &input.vis;
    let krate = &container.crate_path;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let schema_tokens = quote! {
        impl #impl_generics #krate::ParquetType for #name #ty_generics #where_clause {
            const NULLABLE: bool = <#inner_ty as #krate::ParquetType>::NULLABLE;

            fn data_type() -> #krate::__rt::ir::schema::IrType {
                <#inner_ty as #krate::ParquetType>::data_type()
            }

            fn collect_field_specs(
                prefix: &[&str],
                field_id: ::std::option::Option<i32>,
                has_default: bool,
                out: &mut ::std::vec::Vec<#krate::FieldSpec>,
            ) {
                <#inner_ty as #krate::ParquetType>::collect_field_specs(
                    prefix,
                    field_id,
                    has_default,
                    out,
                );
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
            type Handle = <#static_inner_ty as #krate::ParquetFieldCol>::Handle;

            fn make_handle(
                path: ::std::vec::Vec<::std::string::String>,
                field_id: ::std::option::Option<i32>,
            ) -> Self::Handle {
                <#static_inner_ty as #krate::ParquetFieldCol>::make_handle(path, field_id)
            }
        }
    };

    let write_tokens = if mode.write {
        let builder_ident = format_ident!("__Par1{name}Builder");
        quote! {
            /// Generated transparent newtype column builder.
            #[doc(hidden)]
            #vis struct #builder_ident(<#static_inner_ty as #krate::ParquetValueWrite>::Builder);

            impl ::std::default::Default for #builder_ident {
                fn default() -> Self {
                    Self(::std::default::Default::default())
                }
            }

            impl #impl_generics #krate::ColumnBuilder<#name #ty_generics> for #builder_ident #where_clause {
                fn reserve(&mut self, additional: usize) {
                    <<#inner_ty as #krate::ParquetValueWrite>::Builder as #krate::ColumnBuilder<#inner_ty>>::reserve(&mut self.0, additional);
                }

                fn push(&mut self, value: &#name #ty_generics) -> #krate::__rt::Result<()> {
                    #krate::ColumnBuilder::push(&mut self.0, &value.0)
                }

                fn push_null_slot(&mut self) {
                    <<#inner_ty as #krate::ParquetValueWrite>::Builder as #krate::ColumnBuilder<#inner_ty>>::push_null_slot(&mut self.0);
                }

                fn len(&self) -> usize {
                    <<#inner_ty as #krate::ParquetValueWrite>::Builder as #krate::ColumnBuilder<#inner_ty>>::len(&self.0)
                }

                fn finish(&mut self) -> #krate::__rt::Result<#krate::__rt::ir::IrColumn> {
                    <<#inner_ty as #krate::ParquetValueWrite>::Builder as #krate::ColumnBuilder<#inner_ty>>::finish(&mut self.0)
                }
            }

            impl #impl_generics #krate::ParquetValueWrite for #name #ty_generics #where_clause {
                type Builder = #builder_ident;
            }
        }
    } else {
        quote! {}
    };

    let read_tokens = if mode.read {
        let lt = match single_lifetime(&input.generics)? {
            Some(lt) => lt,
            None => Lifetime::new("'__par1", Span::call_site()),
        };
        let reader_ident = format_ident!("__Par1{name}Reader");
        quote! {
            /// Generated transparent newtype column reader.
            #[doc(hidden)]
            #vis struct #reader_ident<#lt>(<#inner_ty as #krate::ParquetValueRead<#lt>>::Reader);

            impl<#lt> #krate::ColumnReader<#lt, #name #ty_generics> for #reader_ident<#lt> #where_clause {
                #[inline]
                fn len(&self) -> usize {
                    #krate::ColumnReader::len(&self.0)
                }

                #[inline]
                fn is_null(&self, index: usize) -> bool {
                    #krate::ColumnReader::is_null(&self.0, index)
                }

                #[inline]
                fn read(&self, index: usize) -> #krate::__rt::Result<#name #ty_generics> {
                    #krate::ColumnReader::read(&self.0, index).map(#name)
                }
            }

            impl<#lt> #krate::ParquetValueRead<#lt> for #name #ty_generics #where_clause {
                type Reader = #reader_ident<#lt>;

                fn bind(
                    field: &#lt #krate::__rt::ir::schema::IrField,
                    column: &#lt #krate::__rt::ir::IrColumn,
                ) -> #krate::__rt::Result<Self::Reader> {
                    <#inner_ty as #krate::ParquetValueRead<#lt>>::bind(field, column)
                        .map(#reader_ident)
                }
            }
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
    for variant in &data_enum.variants {
        if !matches!(variant.fields, Fields::Unit) {
            return Err(Error::new(
                variant.span(),
                "Parquet has no union type; only unit enum variants are supported",
            ));
        }
        let vattrs = VariantAttrs::parse(&variant.attrs)?;
        let raw = variant.ident.to_string();
        let trimmed = raw.strip_prefix("r#").unwrap_or(&raw);
        let wire = if let Some(renamed) = vattrs.rename {
            renamed
        } else if let Some(rule) = container.rename_all {
            rule.apply(trimmed)
        } else {
            trimmed.to_string()
        };
        variants.push((&variant.ident, wire));
    }

    let name = &input.ident;
    let vis = &input.vis;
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

            fn make_handle(
                path: ::std::vec::Vec<::std::string::String>,
                field_id: ::std::option::Option<i32>,
            ) -> Self::Handle {
                match field_id {
                    ::std::option::Option::Some(id) => #krate::Col::from_field_id(id),
                    ::std::option::Option::None => #krate::Col::from_path(path),
                }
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
        let builder_ident = format_ident!("__Par1{name}Builder");
        quote! {
            /// Generated unit enum column builder.
            #[doc(hidden)]
            #[derive(::std::default::Default)]
            #vis struct #builder_ident(#krate::column::StrBuilder);

            impl #krate::ColumnBuilder<#name> for #builder_ident {
                fn reserve(&mut self, additional: usize) {
                    <#krate::column::StrBuilder as #krate::ColumnBuilder<&str>>::reserve(
                        &mut self.0,
                        additional,
                    );
                }

                fn push(&mut self, value: &#name) -> #krate::__rt::Result<()> {
                    let s = value.as_parquet_str();
                    <#krate::column::StrBuilder as #krate::ColumnBuilder<&str>>::push(
                        &mut self.0,
                        &s,
                    )
                }

                fn push_null_slot(&mut self) {
                    <#krate::column::StrBuilder as #krate::ColumnBuilder<&str>>::push_null_slot(
                        &mut self.0,
                    );
                }

                fn len(&self) -> usize {
                    <#krate::column::StrBuilder as #krate::ColumnBuilder<&str>>::len(&self.0)
                }

                fn finish(&mut self) -> #krate::__rt::Result<#krate::__rt::ir::IrColumn> {
                    <#krate::column::StrBuilder as #krate::ColumnBuilder<&str>>::finish(
                        &mut self.0,
                    )
                }
            }

            impl #krate::ParquetValueWrite for #name {
                type Builder = #builder_ident;
            }
        }
    } else {
        quote! {}
    };

    let read_tokens = if mode.read {
        let reader_ident = format_ident!("__Par1{name}Reader");
        let enum_name = name.to_string();
        quote! {
            /// Generated unit enum column reader.
            #[doc(hidden)]
            #vis struct #reader_ident<'__par1>(#krate::column::StrReader<'__par1>);

            impl<'__par1> #krate::ColumnReader<'__par1, #name> for #reader_ident<'__par1> {
                #[inline]
                fn len(&self) -> usize {
                    <#krate::column::StrReader<'__par1> as #krate::ColumnReader<'__par1, &'__par1 str>>::len(&self.0)
                }

                #[inline]
                fn is_null(&self, index: usize) -> bool {
                    <#krate::column::StrReader<'__par1> as #krate::ColumnReader<'__par1, &'__par1 str>>::is_null(&self.0, index)
                }

                #[inline]
                fn read(&self, index: usize) -> #krate::__rt::Result<#name> {
                    let s = <#krate::column::StrReader<'__par1> as #krate::ColumnReader<'__par1, &'__par1 str>>::read(&self.0, index)?;
                    match s {
                        #(#from_str_arms,)*
                        other => ::std::result::Result::Err(#krate::__rt::ParquetError::invalid_input(
                            ::std::format!("unknown {} variant {:?}", #enum_name, other),
                        )),
                    }
                }
            }

            impl<'__par1> #krate::ParquetValueRead<'__par1> for #name {
                type Reader = #reader_ident<'__par1>;

                fn bind(
                    field: &'__par1 #krate::__rt::ir::schema::IrField,
                    column: &'__par1 #krate::__rt::ir::IrColumn,
                ) -> #krate::__rt::Result<Self::Reader> {
                    <&str as #krate::ParquetValueRead<'__par1>>::bind(field, column)
                        .map(#reader_ident)
                }
            }
        }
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
    };
    if let Some(id) = attrs.field_id {
        quote! { #krate::field_with_id(#base, #id) }
    } else {
        base
    }
}

fn default_value_expr(spec: &DefaultSpec) -> TokenStream {
    match spec {
        DefaultSpec::None | DefaultSpec::Trait => quote! { ::std::default::Default::default() },
        DefaultSpec::Expr(expr) => quote! { #expr },
    }
}

fn opt_i32_tokens(v: Option<i32>) -> TokenStream {
    match v {
        Some(n) => quote! { ::std::option::Option::Some(#n) },
        None => quote! { ::std::option::Option::None },
    }
}

fn opt_bool_tokens(v: Option<bool>) -> TokenStream {
    match v {
        Some(b) => quote! { ::std::option::Option::Some(#b) },
        None => quote! { ::std::option::Option::None },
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
            let fpp = match b.fpp {
                Some(v) => quote! { ::std::option::Option::Some(#v) },
                None => quote! { ::std::option::Option::None },
            };
            let ndv = match b.ndv {
                Some(v) => quote! { ::std::option::Option::Some(#v) },
                None => quote! { ::std::option::Option::None },
            };
            quote! {
                ::std::option::Option::Some(#krate::BloomSpec { fpp: #fpp, ndv: #ndv })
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
