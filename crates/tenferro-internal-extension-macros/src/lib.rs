//! Procedural macros for tenferro extension crates.
//!
//! # Examples
//!
//! ```
//! use tenferro_extension_macros::ExtensionFamilyId;
//!
//! #[derive(ExtensionFamilyId)]
//! #[tenferro_extension(namespace = "my-crate", name = "fft", version = 1)]
//! struct FftOp;
//!
//! assert_eq!(FftOp::FAMILY_ID, "my-crate.fft.v1");
//! ```

mod api_ops;

use proc_macro::TokenStream;
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::{parse_macro_input, DeriveInput, Expr, ExprLit, Ident, Lit, Path, Token};

#[derive(Debug, Default)]
struct ExtensionArgs {
    namespace: Option<String>,
    name: Option<String>,
    version: Option<u64>,
}

struct RuntimeArgs {
    runtime: Ident,
    family_id: Path,
    op_type: Path,
    execute_reads: Option<Path>,
    execute_into: Option<Path>,
    destination_modes: Option<Path>,
    execute_on_borrowed_engine: Option<Path>,
    borrowed_engine_supported: Option<Path>,
    backend_bound: Path,
    execute_with_subprograms: Option<Path>,
}

impl Parse for ExtensionArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut args = Self::default();
        while !input.is_empty() {
            let key: syn::Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            let value: Expr = input.parse()?;
            match key.to_string().as_str() {
                "namespace" => args.namespace = Some(expect_string(value, "namespace")?),
                "name" => args.name = Some(expect_string(value, "name")?),
                "version" => args.version = Some(expect_u64(value, "version")?),
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("unsupported tenferro_extension argument {other:?}"),
                    ));
                }
            }
            if input.is_empty() {
                break;
            }
            input.parse::<Token![,]>()?;
        }
        Ok(args)
    }
}

impl Parse for RuntimeArgs {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut runtime = None;
        let mut family_id = None;
        let mut op_type = None;
        let mut execute_reads = None;
        let mut execute_into = None;
        let mut destination_modes = None;
        let mut execute_on_borrowed_engine = None;
        let mut borrowed_engine_supported = None;
        let mut backend_bound = None;
        let mut execute_with_subprograms = None;

        while !input.is_empty() {
            let key: Ident = input.parse()?;
            input.parse::<Token![=]>()?;
            match key.to_string().as_str() {
                "runtime" => runtime = Some(input.parse()?),
                "family_id" => family_id = Some(input.parse()?),
                "op_type" => op_type = Some(input.parse()?),
                "execute_reads" => execute_reads = Some(input.parse()?),
                "execute_into" => execute_into = Some(input.parse()?),
                "destination_modes" => destination_modes = Some(input.parse()?),
                "execute_on_borrowed_engine" => execute_on_borrowed_engine = Some(input.parse()?),
                "borrowed_engine_supported" => borrowed_engine_supported = Some(input.parse()?),
                "backend_bound" => backend_bound = Some(input.parse()?),
                "execute_with_subprograms" => execute_with_subprograms = Some(input.parse()?),
                other => {
                    return Err(syn::Error::new(
                        key.span(),
                        format!("unsupported define_extension_runtime argument {other:?}"),
                    ));
                }
            }
            if input.is_empty() {
                break;
            }
            input.parse::<Token![,]>()?;
        }

        Ok(Self {
            runtime: required(runtime, "runtime")?,
            family_id: required(family_id, "family_id")?,
            op_type: required(op_type, "op_type")?,
            execute_reads,
            execute_into,
            destination_modes,
            execute_on_borrowed_engine,
            borrowed_engine_supported,
            // Running a sub-program needs the whole execution engine.
            backend_bound: backend_bound.unwrap_or_else(|| {
                if execute_with_subprograms.is_some() {
                    syn::parse_quote!(tenferro_runtime::ExecutionEngine)
                } else {
                    syn::parse_quote!(tenferro_tensor::Engine)
                }
            }),
            execute_with_subprograms,
        })
    }
}

/// Derive an inherent `FAMILY_ID` constant for an extension payload type.
///
/// The required attribute is:
/// `#[tenferro_extension(namespace = "...", version = N)]`.
/// `name = "..."` is optional; when omitted, the Rust type name is converted
/// to snake_case.
#[proc_macro_derive(ExtensionFamilyId, attributes(tenferro_extension))]
pub fn derive_extension_family_id(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    match expand_extension_family_id(input) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Generate a standard extension module, preparation engine, and prepared
/// operation.
///
/// Exactly one owned-output execution route must be supplied.
///
/// * `execute_reads` runs the operation inside the runtime-formed context and
///   has this signature:
///   `fn<B: Engine + ?Sized>(&OpType, &[TensorRead<'_>], &mut ExtensionExecutionContext<'_, B>)`.
///   The generated owner entry opens the backend session and the context
///   borrows it (`B` is `dyn Engine`), so the callback never runs on
///   the owner. Prefer the session route below for new extensions.
/// * the session route (`execute_on_borrowed_engine` + `borrowed_engine_supported`) is the
///   preferred one: `borrowed_engine_supported` has signature
///   `fn<B: BackendBound + 'static>(&OpType) -> bool` and `execute_on_borrowed_engine`
///   has signature
///   `fn(&OpType, &mut dyn Engine, &mut ExtensionCacheStore, &[TensorRead<'_>])`.
///   With it, the generated owner entry forms the session itself and hands the
///   extension only a session, so no operation ever runs on the owner.
///
/// To also support caller-owned CPU destinations, supply both `execute_into`
/// and `destination_modes`. The latter has signature
/// `fn(&OpType) -> &'static [DestMode]`. The destination callback has signature
/// `fn<B: Engine + ?Sized>(&OpType, &[TensorRead<'_>], Dest<TensorWrite<'_>>,
/// &mut ExtensionExecutionContext<'_, B>) -> tenferro_tensor::Result<()>`.
/// The runtime currently admits `DestMode::Accumulate` for compact host buffers.
///
/// An operation that carries sub-programs supplies `execute_with_subprograms`
/// instead of the two routes above. Its signature is
/// `fn(&OpType, &[TensorRead<'_>], &mut ExtensionExecutionContext<'_, dyn
/// ExecutionEngine + '_>)`, returning a `Result` over `Vec<Tensor>` whose error
/// converts into `tenferro_runtime::Error`; the context runs the sub-programs
/// with `run_subprogram_into`. `backend_bound` then defaults to
/// `tenferro_runtime::ExecutionEngine`.
///
/// The removed legacy `execute` argument is rejected, not silently ignored.
#[proc_macro]
pub fn define_extension_runtime(input: TokenStream) -> TokenStream {
    let args = parse_macro_input!(input as RuntimeArgs);
    match expand_extension_runtime(args) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Generate public-API traits, forwarding impls, rustdoc, metadata constants
/// and a Markdown renderer from one operation registry per family.
///
/// The registry is the single source of truth: this macro generates method
/// declarations and forwarding impls only; numerical bodies stay hand-written
/// in the module named by each layer's `forward` key. See
/// `tests/api_ops.rs` for a complete working registry and
/// `docs/design/api-grammar/implementation.md` section 4 for the design.
///
/// # Examples
///
/// The grammar (a `text` block, because a proc-macro crate cannot invoke its
/// own macro from a doctest):
///
/// ```text
/// api_ops! {
///     family: linalg;
///     destination_policy;           // optional: require every op to declare a target
///     layer concrete {
///         trait_doc: "...";
///         trait_def: pub trait LinalgOps: AsView;
///         impl_def: impl<X: AsView + ?Sized> LinalgOps for X;
///         method_where: [];
///         receiver: self;            // or `session` + `first_arg: &T;` (`&mut self`),
///                                    // or `context` (`&self`, first operand is an argument)
///         tensor_arg: &impl AsView;
///         exec: &mut dyn Engine;     // optional
///         dest: Dest;                // optional; enables `_into`
///         result: Result;
///         types { V = Tensor, R = Tensor } // `S` maps an operand typed `S`
///         forward: crate::api::concrete;
///         cfg: feature = "autodiff";   // optional; gates the trait and impl
///         extra_decls { /* hand-written trait items (exception entries) */ }
///         extra_impls { /* their impls */ }
///     }
///     layer core_eager { describe_only; }
///     op svd {
///         summary: "...";
///         operands: (a);             // `name: Type` for typed operands
///         options: SvdOptions;       // `options: none;`: no options type, no `_with`
///         // optional: `generics: <Y: Bound>;` (method generics) and
///         // `associated;` (no receiver, `Self: Sized`, e.g. concatenate)
///         output: Svd<V, R>;         // `V`/`R`/... are the layer's `types` keys
///         dtypes: "...";
///         layers: [concrete];
///         into: [];                  // overwrite | accumulate | scaled; with
///                                    // `options: none;` the `_into` form takes no options
///         target_into: [overwrite];  // optional policy metadata; does not generate methods
///         // `into_rationale: "...";` is required for an empty target and optional otherwise
///         destination_class: materializing; // materializing | view_transform | non_concrete | opaque_state
///         // `view_route: metadata_view;` is required only for view_transform:
///         // metadata_view | conditional_view | materializing
///         destructive_aliasing: forbidden; // forbidden | allowed
///         // `destructive_aliasing_rationale: "...";` is required with `allowed`
///         // optional: `dest: Svd<WV, WR>;` replaces the layer `dest` for this op's `_into`
///         // (one destination per output; layer `types` keys and `Output` are substituted)
///         layout: "...";
///         errors: [Validation, NumericalFailure(NonConvergence)];
///         omissions: [];
///         example concrete: r#"..."#;
///         // optional, on a described layer: the canonical compiled signature
///         // as the compiled public-API surface renders it; the registry-conformance check requires it
///         signature core_eager: "pub fn tenferro_ad::EagerSession<'_>::svd(..) -> ..";
///     }
///     exceptions {
///         E08 {
///             symbols: ["crate::svd_with_exec"];
///             scope: "..."; category: "..."; owner_module: "...";
///             reason: "..."; verification: "..."; exit_condition: "...";
///             status: retired;       // or `retained`
///         }
///     }
/// }
/// ```
#[proc_macro]
pub fn api_ops(input: TokenStream) -> TokenStream {
    let result = (|input: TokenStream| -> syn::Result<proc_macro2::TokenStream> {
        let registry = syn::parse::Parser::parse(api_ops::parse_registry, input)?;
        registry.validate()?;
        api_ops::expand(&registry)
    })(input);
    match result {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

fn expand_extension_family_id(input: DeriveInput) -> syn::Result<proc_macro2::TokenStream> {
    let mut parsed = None;
    for attr in &input.attrs {
        if attr.path().is_ident("tenferro_extension") {
            let args = attr.parse_args::<ExtensionArgs>()?;
            parsed = Some(args);
        }
    }
    let args = parsed.ok_or_else(|| {
        syn::Error::new_spanned(
            &input.ident,
            "missing #[tenferro_extension(namespace = \"...\", version = N)]",
        )
    })?;
    let namespace = args.namespace.ok_or_else(|| {
        syn::Error::new_spanned(&input.ident, "missing tenferro_extension namespace")
    })?;
    let version = args.version.ok_or_else(|| {
        syn::Error::new_spanned(&input.ident, "missing tenferro_extension version")
    })?;
    let name = args
        .name
        .unwrap_or_else(|| to_snake_case(&input.ident.to_string()));
    let family_id = format!("{namespace}.{name}.v{version}");
    let ident = input.ident;

    Ok(quote! {
        impl #ident {
            /// Stable extension family identifier generated by `ExtensionFamilyId`.
            pub const FAMILY_ID: &'static str = #family_id;
        }
    })
}

fn expand_extension_runtime(args: RuntimeArgs) -> syn::Result<proc_macro2::TokenStream> {
    let RuntimeArgs {
        runtime,
        family_id,
        op_type,
        execute_reads,
        execute_into,
        destination_modes,
        execute_on_borrowed_engine,
        borrowed_engine_supported,
        backend_bound,
        execute_with_subprograms,
    } = args;
    let module = format_ident!("{}Module", runtime);
    let planning_config = format_ident!("{}PlanningConfig", runtime);
    let prepared_operation = format_ident!("{}PreparedOperation", runtime);
    let owner_execute = match (&execute_reads, &execute_on_borrowed_engine) {
        (None, Some(execute_on_borrowed_engine)) => Ok(quote! {
            fn execute(
                &self,
                context: &mut tenferro_runtime::ErasedExecutionContext<'_>,
                extension_caches: &mut tenferro_runtime::ExtensionCacheStore,
                inputs: &[tenferro_tensor::TensorRead<'_>],
            ) -> tenferro_runtime::Result<Vec<tenferro_tensor::Tensor>> {
                // The context is the engine itself; the extension runs on it.
                let engine = context
                    .downcast_mut::<B>(self.binding.context_identity())
                    .map_err(|source| tenferro_runtime::Error::runtime_state_source(
                        "extension",
                        tenferro_runtime::ErrorPhase::Execution,
                        source,
                    ))?;
                let engine: &mut dyn tenferro_tensor::Engine = engine;
                Ok(#execute_on_borrowed_engine(&self.op, engine, extension_caches, inputs)?)
            }
        }),
        (Some(execute_reads), None) => Ok(quote! {
            fn execute(
                &self,
                context: &mut tenferro_runtime::ErasedExecutionContext<'_>,
                extension_caches: &mut tenferro_runtime::ExtensionCacheStore,
                inputs: &[tenferro_tensor::TensorRead<'_>],
            ) -> tenferro_runtime::Result<Vec<tenferro_tensor::Tensor>> {
                let engine = context
                    .downcast_mut::<B>(self.binding.context_identity())
                    .map_err(|source| tenferro_runtime::Error::runtime_state_source(
                        "extension",
                        tenferro_runtime::ErrorPhase::Execution,
                        source,
                    ))?;
                let engine: &mut dyn tenferro_tensor::Engine = engine;
                let mut ctx = tenferro_runtime::ExtensionExecutionContext::new(
                    engine,
                    extension_caches,
                );
                Ok(#execute_reads(&self.op, inputs, &mut ctx)?)
            }
        }),
        (Some(execute_reads), Some(_)) => {
            return Err(syn::Error::new_spanned(
                execute_reads,
                "supply either execute_reads or execute_on_borrowed_engine, not both",
            ))
        }
        (None, None) => Err(syn::Error::new_spanned(
            &op_type,
            "one of execute_reads, execute_on_borrowed_engine and execute_with_subprograms must be \
             supplied",
        )),
    };
    let owner_execute = match execute_with_subprograms {
        None => owner_execute?,
        Some(path) => {
            if execute_reads.is_some() || execute_on_borrowed_engine.is_some() {
                return Err(syn::Error::new_spanned(
                    path,
                    "execute_with_subprograms replaces execute_reads and execute_on_borrowed_engine",
                ));
            }
            quote! {
                fn supports_subprograms(&self) -> bool {
                    true
                }

                fn execute(
                    &self,
                    context: &mut tenferro_runtime::ErasedExecutionContext<'_>,
                    extension_caches: &mut tenferro_runtime::ExtensionCacheStore,
                    inputs: &[tenferro_tensor::TensorRead<'_>],
                ) -> tenferro_runtime::Result<Vec<tenferro_tensor::Tensor>> {
                    let subprograms = context.prepared_subprograms();
                    let engine = context
                        .downcast_mut::<B>(self.binding.context_identity())
                        .map_err(|source| tenferro_runtime::Error::runtime_state_source(
                            "extension",
                            tenferro_runtime::ErrorPhase::Execution,
                            source,
                        ))?;
                    let engine: &mut dyn tenferro_runtime::ExecutionEngine = engine;
                    let mut ctx = tenferro_runtime::ExtensionExecutionContext::with_subprograms(
                        engine,
                        extension_caches,
                        subprograms,
                    );
                    // Not `Ok(..?)`: the callback may already return this error.
                    let outputs = #path(&self.op, inputs, &mut ctx)?;
                    Ok(outputs)
                }
            }
        }
    };
    let session_methods = match (execute_on_borrowed_engine, borrowed_engine_supported) {
        (Some(execute_on_borrowed_engine), Some(borrowed_engine_supported)) => quote! {
            fn supports_borrowed_engine(&self) -> bool {
                #borrowed_engine_supported::<B>(&self.op)
            }

            fn execute_on_borrowed_engine(
                &self,
                session: &mut dyn tenferro_tensor::Engine,
                extension_caches: &mut tenferro_runtime::ExtensionCacheStore,
                inputs: &[tenferro_tensor::TensorRead<'_>],
            ) -> tenferro_runtime::Result<Vec<tenferro_tensor::Tensor>> {
                Ok(#execute_on_borrowed_engine(&self.op, session, extension_caches, inputs)?)
            }
        },
        (None, None) => quote! {},
        (Some(path), None) | (None, Some(path)) => return Err(syn::Error::new_spanned(
            path,
            "execute_on_borrowed_engine and borrowed_engine_supported must be supplied together",
        )),
    };
    let destination_methods = match (execute_into, destination_modes) {
        (Some(execute_into), Some(destination_modes)) => quote! {
            fn destination_modes(&self) -> &[tenferro_tensor::DestMode] {
                #destination_modes(&self.op)
            }

            fn execute_into(
                &self,
                context: &mut tenferro_runtime::ErasedExecutionContext<'_>,
                extension_caches: &mut tenferro_runtime::ExtensionCacheStore,
                inputs: &[tenferro_tensor::TensorRead<'_>],
                dest: tenferro_tensor::Dest<tenferro_tensor::TensorWrite<'_>>,
            ) -> tenferro_runtime::Result<()> {
                let engine = context
                    .downcast_mut::<B>(self.binding.context_identity())
                    .map_err(|source| tenferro_runtime::Error::runtime_state_source(
                        "extension",
                        tenferro_runtime::ErrorPhase::Execution,
                        source,
                    ))?;
                let engine: &mut dyn tenferro_tensor::Engine = engine;
                let mut ctx = tenferro_runtime::ExtensionExecutionContext::new(
                    engine,
                    extension_caches,
                );
                Ok(#execute_into(&self.op, inputs, dest, &mut ctx)?)
            }
        },
        (None, None) => quote! {},
        (Some(path), None) | (None, Some(path)) => {
            return Err(syn::Error::new_spanned(
                path,
                "execute_into and destination_modes must be supplied together",
            ))
        }
    };
    Ok(quote! {
        pub(crate) struct #runtime<B: #backend_bound + 'static> {
            engine_id: tenferro_runtime::EngineId,
            _backend: std::marker::PhantomData<fn() -> B>,
        }

        pub(crate) struct #module<B: #backend_bound + 'static> {
            module_id: tenferro_runtime::ExtensionModuleId,
            engine_id: tenferro_runtime::EngineId,
            _backend: std::marker::PhantomData<fn() -> B>,
        }

        #[derive(Debug, Default)]
        pub(crate) struct #planning_config;

        pub(crate) struct #prepared_operation<B: #backend_bound + 'static> {
            binding: tenferro_runtime::PreparedOperationBinding,
            op: #op_type,
            _backend: std::marker::PhantomData<fn() -> B>,
        }

        impl<B: #backend_bound + 'static> std::fmt::Debug for #runtime<B> {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter
                    .debug_struct(stringify!(#runtime))
                    .field("family_id", &#family_id)
                    .field("engine_id", &self.engine_id)
                    .field("backend_type", &std::any::type_name::<B>())
                    .finish()
            }
        }

        impl<B: #backend_bound + 'static> std::fmt::Debug for #module<B> {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter
                    .debug_struct(stringify!(#module))
                    .field("module_id", &self.module_id)
                    .field("engine_id", &self.engine_id)
                    .field("backend_type", &std::any::type_name::<B>())
                    .finish()
            }
        }

        impl<B: #backend_bound + 'static> std::fmt::Debug for #prepared_operation<B> {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter
                    .debug_struct(stringify!(#prepared_operation))
                    .field("family_id", &#family_id)
                    .field("binding", &self.binding)
                    .field("backend_type", &std::any::type_name::<B>())
                    .finish_non_exhaustive()
            }
        }

        impl<B: #backend_bound + 'static> tenferro_runtime::ExtensionEngine for #runtime<B>
        where
            #op_type: Clone + Send + Sync + 'static,
        {
            fn family_id(&self) -> &'static str {
                #family_id
            }

            fn engine_id(&self) -> &tenferro_runtime::EngineId {
                &self.engine_id
            }

            fn context_identity(&self) -> tenferro_runtime::ExecutionContextIdentity {
                tenferro_runtime::ExecutionContextIdentity::of::<B>()
            }

            fn prepare(
                &self,
                request: tenferro_runtime::ExtensionPrepareRequest<'_>,
            ) -> std::result::Result<tenferro_runtime::PrepareCapability, tenferro_runtime::PrepareError> {
                let op = request
                    .operation()
                    .as_any()
                    .downcast_ref::<#op_type>()
                    .cloned()
                    .ok_or_else(|| tenferro_runtime::PrepareError::ProviderContract {
                        source: tenferro_runtime::ProviderContractError::WrongOperationFamily {
                            expected: tenferro_runtime::CoreCapabilityKind::Elementwise,
                            operation: #family_id,
                        },
                    })?;
                let prepared = std::sync::Arc::new(#prepared_operation::<B> {
                    binding: request.binding().clone(),
                    op,
                    _backend: std::marker::PhantomData,
                });
                Ok(tenferro_runtime::PrepareCapability::Prepared(
                    tenferro_runtime::PreparedOperationPlan::executable(prepared.clone(), prepared)
                ))
            }
        }

        impl tenferro_runtime::ExtensionPlanningConfig for #planning_config {
            fn family_id(&self) -> &'static str {
                #family_id
            }

            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            fn payload_hash(&self, state: &mut dyn std::hash::Hasher) {
                state.write_u8(0);
            }

            fn payload_eq(&self, other: &dyn tenferro_runtime::ExtensionPlanningConfig) -> bool {
                other.as_any().downcast_ref::<Self>().is_some()
            }

            fn retained_bytes(&self) -> usize {
                0
            }
        }

        impl<B: #backend_bound + 'static> tenferro_runtime::PreparedOperation for #prepared_operation<B>
        where
            #op_type: Clone + Send + Sync + 'static,
        {
            fn binding(&self) -> &tenferro_runtime::PreparedOperationBinding {
                &self.binding
            }

            fn retained_bytes(&self) -> usize {
                0
            }

        }

        impl<B: #backend_bound + 'static> tenferro_runtime::PreparedOperationExecutor for #prepared_operation<B>
        where
            #op_type: Clone + Send + Sync + 'static,
        {
            #owner_execute

            #session_methods

            #destination_methods
        }

        impl<B: #backend_bound + 'static> tenferro_runtime::ExtensionModule for #module<B>
        where
            #op_type: Clone + Send + Sync + 'static,
        {
            fn module_id(&self) -> &tenferro_runtime::ExtensionModuleId {
                &self.module_id
            }

            fn configure(
                &self,
                registrar: &mut tenferro_runtime::ExtensionModuleRegistrar<'_>,
            ) -> std::result::Result<(), tenferro_runtime::ExtensionModuleError> {
                registrar.register_engine(std::sync::Arc::new(#runtime::<B> {
                    engine_id: self.engine_id.clone(),
                    _backend: std::marker::PhantomData,
                }))?;
                registrar.register_planning_config(
                    self.engine_id.clone(),
                    std::sync::Arc::new(#planning_config),
                )?;
                Ok(())
            }
        }

        #[doc = "Build this extension module for one runtime engine."]
        #[doc = "\n# Errors\n\nReturns `RuntimeConfigError::MalformedIdentity` when the generated module identifier is invalid."]
        pub fn extension_module<B: #backend_bound + 'static>(
            engine_id: tenferro_runtime::EngineId,
        ) -> std::result::Result<
            std::sync::Arc<dyn tenferro_runtime::ExtensionModule>,
            tenferro_runtime::RuntimeConfigError,
        >
        where
            #op_type: Clone + Send + Sync + 'static,
        {
            Ok(std::sync::Arc::new(#module::<B> {
                module_id: tenferro_runtime::ExtensionModuleId::new(format!("{}.module", #family_id))?,
                engine_id,
                _backend: std::marker::PhantomData,
            }))
        }

    })
}

fn expect_string(value: Expr, field: &str) -> syn::Result<String> {
    match value {
        Expr::Lit(ExprLit {
            lit: Lit::Str(value),
            ..
        }) => Ok(value.value()),
        other => Err(syn::Error::new_spanned(
            other,
            format!("{field} must be a string literal"),
        )),
    }
}

fn expect_u64(value: Expr, field: &str) -> syn::Result<u64> {
    match value {
        Expr::Lit(ExprLit {
            lit: Lit::Int(value),
            ..
        }) => value.base10_parse(),
        other => Err(syn::Error::new_spanned(
            other,
            format!("{field} must be an integer literal"),
        )),
    }
}

fn required<T>(value: Option<T>, field: &str) -> syn::Result<T> {
    value.ok_or_else(|| syn::Error::new(proc_macro2::Span::call_site(), format!("missing {field}")))
}

fn to_snake_case(input: &str) -> String {
    let mut out = String::new();
    let mut prev_lower_or_digit = false;
    for ch in input.chars() {
        if ch.is_ascii_uppercase() {
            if prev_lower_or_digit {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
            prev_lower_or_digit = false;
        } else {
            prev_lower_or_digit = ch.is_ascii_lowercase() || ch.is_ascii_digit();
            out.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests;
