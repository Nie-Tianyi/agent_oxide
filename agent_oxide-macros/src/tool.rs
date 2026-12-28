//! The `#[tool]` attribute macro: generates `Tool` trait implementations
//! from a struct definition and attribute parameters.

use proc_macro::TokenStream;
use quote::quote;
use syn::{
    Ident, ItemStruct, LitStr, Path, Type,
    parse::{Parse, ParseStream},
    parse_macro_input,
};

// ── Attribute arguments ────────────────────────────────────────────────────

/// Optional callback for converting private errors to model-visible messages.
enum ErrorFilter {
    /// A free function or associated function accepting the error text.
    Function(Path),
    /// An inherent method on the tool instance, written as `self.method`.
    Method(Ident),
}

impl Parse for ErrorFilter {
    /// Preserve qualified function paths, including module-relative `self::`.
    fn parse(input: ParseStream) -> syn::Result<Self> {
        if input.peek(syn::Token![self]) && input.peek2(syn::Token![.]) {
            input.parse::<syn::Token![self]>()?;
            input.parse::<syn::Token![.]>()?;
            Ok(Self::Method(input.parse()?))
        } else {
            Ok(Self::Function(input.parse()?))
        }
    }
}

/// Required tool metadata and an optional execution error filter.
struct ToolArgs {
    /// Model-visible name used for registry lookup.
    name: LitStr,
    /// Optional scheduling strategy, validated while parsing.
    mode: Option<LitStr>,
    /// Short explanation included in the provider request.
    description: LitStr,
    /// Rust type that supplies the schema and deserializes the payload.
    args: Type,
    /// Omit the generated override to preserve the default error text.
    error_filter: Option<ErrorFilter>,
}

impl Parse for ToolArgs {
    /// Accept each required key once in any order, with an optional trailing comma.
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut name: Option<LitStr> = None;
        let mut description: Option<LitStr> = None;
        let mut args: Option<Type> = None;
        let mut error_filter = None;
        let mut mode = None;

        while !input.is_empty() {
            let key: Ident = input.parse()?;
            input.parse::<syn::Token![=]>()?;

            match key.to_string().as_str() {
                "name" => {
                    let val: LitStr = input.parse()?;
                    set_or_duplicate(&mut name, val, "name")?;
                }
                "description" => {
                    let val: LitStr = input.parse()?;
                    set_or_duplicate(&mut description, val, "description")?;
                }
                "args" => {
                    let val: Type = input.parse()?;
                    set_or_duplicate(&mut args, val, "args")?;
                }
                "mode" => {
                    let value: LitStr = input.parse()?;
                    if !matches!(value.value().as_str(), "async" | "blocking") {
                        return Err(syn::Error::new_spanned(
                            value,
                            "expected mode = \"blocking\" or \"async\"",
                        ));
                    }
                    set_or_duplicate(&mut mode, value, "mode")?;
                }
                "error_filter" => {
                    set_or_duplicate(&mut error_filter, input.parse()?, "error_filter")?;
                }
                other => {
                    return Err(syn::Error::new_spanned(
                        &key,
                        format!(
                            "unknown key `{other}` — expected `name`, `description`, `args`, `mode`, or `error_filter`"
                        ),
                    ));
                }
            }

            if !input.is_empty() {
                input.parse::<syn::Token![,]>()?;
            }
        }

        let name =
            name.ok_or_else(|| syn::Error::new(input.span(), "missing required key `name`"))?;
        let description = description
            .ok_or_else(|| syn::Error::new(input.span(), "missing required key `description`"))?;
        let args =
            args.ok_or_else(|| syn::Error::new(input.span(), "missing required key `args`"))?;

        Ok(ToolArgs {
            name,
            description,
            args,
            mode,
            error_filter,
        })
    }
}

/// Report duplicate attributes without silently overwriting the first value.
fn set_or_duplicate<T>(slot: &mut Option<T>, val: T, label: &str) -> syn::Result<()> {
    if slot.is_some() {
        Err(syn::Error::new(
            proc_macro2::Span::call_site(),
            format!("duplicate key `{label}`"),
        ))
    } else {
        *slot = Some(val);
        Ok(())
    }
}

// ── The macro ──────────────────────────────────────────────────────────────

/// Generate a `::agent_oxide::tools::Tool` trait implementation for a struct.
///
/// # Parameters
///
/// | Key | Value | Required |
/// |---|---|---|
/// | `name` | string literal — tool name sent to the LLM | yes |
/// | `description` | string literal — human-readable description | yes |
/// | `args` | type — the `Deserialize + JsonSchema` arguments struct | yes |
/// | `mode` | `"blocking"` (default) or `"async"` | no |
/// | `error_filter` | function path or `self.method` mapping String to String | no |
///
/// # What it generates
///
/// - `Tool::name()` returns `name`
/// - `Tool::description()` returns `description`
/// - `Tool::parameter_schema()` lazily generates JSON Schema from `args` (cached via `OnceLock`)
/// - `execute()` deserializes JSON into `args` and delegates to an inherent
///   `fn execute(&self, args: ArgsType, ctx: &ToolContext) -> Result<String, ToolError>` method
///
/// # Example
///
/// ```ignore
/// #[derive(JsonSchema, Deserialize)]
/// #[serde(deny_unknown_fields)]
/// struct EchoArgs {
///     #[schemars(description = "The text to echo back.")]
///     pub text: String,
/// }
///
/// #[tool(
///     name = "echo",
///     description = "Echo the input text back unchanged.",
///     args = EchoArgs
/// )]
/// pub struct EchoTool;
///
/// impl EchoTool {
///     fn execute(&self, args: EchoArgs, _ctx: &ToolContext) -> Result<String, ToolError> {
///         Ok(args.text)
///     }
/// }
/// ```
pub(crate) fn expand(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = parse_macro_input!(attr as ToolArgs);
    let input = parse_macro_input!(item as ItemStruct);

    let ToolArgs {
        name,
        description,
        args: args_type,
        mode,
        error_filter,
    } = args;

    let struct_name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    // Generate the receiver in the same hygiene context as the method body.
    let filter_method = error_filter.map(|filter| {
        let callback = match filter {
            ErrorFilter::Function(path) => quote!(#path),
            ErrorFilter::Method(method) => quote!(self.#method),
        };
        quote! {
            fn filter_error(&self, __tool_error: ::std::string::String) -> ::std::string::String {
                #callback(__tool_error)
            }
        }
    });

    // Parse and invoke inside the selected executor, including invalid JSON.
    let (execution_trait, adapter, async_keyword, await_suffix) =
        if mode.is_some_and(|m| m.value() == "async") {
            (
                quote!(AsyncTool),
                quote!(#[::agent_oxide::async_trait]),
                quote!(async),
                quote!(.await),
            )
        } else {
            (quote!(BlockingTool), quote!(), quote!(), quote!())
        };
    let expanded = quote! {
        #input

        impl #impl_generics ::agent_oxide::tools::Tool for #struct_name #ty_generics #where_clause {
            #filter_method

            fn name(&self) -> &str {
                #name
            }

            fn description(&self) -> &str {
                #description
            }

            fn parameter_schema(&self) -> ::agent_oxide::serde_json::Value {
                static SCHEMA: ::std::sync::OnceLock<::agent_oxide::serde_json::Value> =
                    ::std::sync::OnceLock::new();
                SCHEMA
                    .get_or_init(::agent_oxide::tools::generate_schema::<#args_type>)
                    .clone()
            }

        }
        #adapter
        impl #impl_generics ::agent_oxide::tools::#execution_trait for #struct_name #ty_generics #where_clause {
            #async_keyword fn execute(
                &self,
                raw_args: &str,
                ctx: &::agent_oxide::tools::ToolContext,
            ) -> ::std::result::Result<::std::string::String, ::agent_oxide::tools::ToolError> {
                let args: #args_type = ::agent_oxide::serde_json::from_str(raw_args)
                    .map_err(|e| ::agent_oxide::tools::ToolError::InvalidArgs(
                        format!("invalid args: {e}")
                    ))?;
                #struct_name::execute(self, args, ctx)#await_suffix
            }
        }
    };

    TokenStream::from(expanded)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Validate the diagnostic itself alongside the downstream compile-fail example.
    #[test]
    fn malformed_attributes_identify_the_bad_key_or_separator() {
        for (input, expected) in [
            (
                r#"name = "echo", description = "copy""#,
                "missing required key `args`",
            ),
            (r#"name = "a", name = "b""#, "duplicate key `name`"),
            (
                "error_filter = redact, error_filter = self.clean",
                "duplicate key `error_filter`",
            ),
            (r#"mode = "parallel""#, "expected mode"),
            (
                r#"mode = "blocking", mode = "async""#,
                "duplicate key `mode`",
            ),
            (r#"alias = "echo""#, "unknown key `alias`"),
            (r#"name = "echo" args = Args"#, "expected `,`"),
        ] {
            let Err(error) = syn::parse_str::<ToolArgs>(input) else {
                panic!("accepted malformed tool attribute: {input}");
            };
            assert!(error.to_string().contains(expected), "{input}: {error}");
        }
    }

    /// Ensure trailing commas and qualified argument paths work in any key order.
    #[test]
    fn valid_attributes_preserve_the_tool_contract() -> syn::Result<()> {
        let parsed = syn::parse_str::<ToolArgs>(
            r#"args = request::Args, description = "copy", name = "echo","#,
        )?;
        assert_eq!(parsed.name.value(), "echo");
        assert_eq!(parsed.description.value(), "copy");
        assert_eq!(parsed.args, syn::parse_str::<Type>("request::Args")?);
        assert!(parsed.error_filter.is_none());
        assert!(parsed.mode.is_none());
        for mode in ["blocking", "async"] {
            let input = format!(r#"args=Args,name="echo",description="copy",mode="{mode}""#);
            let parsed = syn::parse_str::<ToolArgs>(&input)?;
            assert_eq!(
                parsed.mode.map(|value| value.value()).as_deref(),
                Some(mode)
            );
        }
        Ok(())
    }
}
