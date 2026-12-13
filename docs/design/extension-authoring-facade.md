# Extension Authoring Facade

## Status

Accepted design for issue #1708. Implementation requires an independent design-review verdict before code changes.

## Goal

An out-of-tree crate can define, trace, register, and execute an extension without depending directly on any `tenferro-internal-*` crate or naming generated runtime implementation types.

## Public boundary

`tenferro_runtime::extension` is the stable authoring facade. It re-exports only the existing author-facing contracts needed to implement an operation and install its generated runtime:

- `ExtensionOp`, `ExtensionShapeContext`, `ExtensionFamilyId`, and `SymDim`;
- `ExtensionEffect`, `ExtensionEffectAccess`, and `ExtensionEffectDeclaration`;
- `ExtensionAlias` and `ExtensionAliasDeclaration`;
- `ExtensionModule`, `ExtensionModuleId`, and `ExtensionModuleRegistrar`;
- `ExtensionExecutionContext` and the existing cache types;
- `define_extension_runtime`.

The implementation remains in the existing internal crates. Generated engine, planning-config, prepared-operation, and executor types remain private to the invoking crate. Existing root-level runtime exports remain source-compatible.

The runtime crate may depend on the existing workspace proc-macro crate because that crate emits paths but does not depend on the runtime. No new package or third-party dependency is introduced.

## Generated runtime contract

`define_extension_runtime!` remains the sole adapter. Its required execution callback is `execute_reads`, which receives borrowed `TensorRead` inputs. The legacy `execute` argument was parsed but never used by generated code; it is now rejected instead of silently ignored.

Each extension family invokes the macro inside its own ordinary Rust module. This lets multiple families coexist in one crate while retaining the existing `extension_module` constructor name and avoiding new naming syntax or exposed generated implementation types.

Runtime ownership remains explicit: the application builds a `Runtime`, installs the returned `ExtensionModule`, compiles the traced graph, and executes it. There is no registry, discovery, implicit backend, transfer, or fallback.

## Documentation and executable fixture

`docs/guides/custom-operations.md` uses only public direct crates and the current `ExtensionModule` plus `execute_reads` path. It removes the deleted `ExtensionOp::host_reference` recommendation.

A workspace-external fixture crate under `tests/fixtures/extension-authoring` is excluded from workspace membership and compiled/run by a focused repository test script. It depends only on deliberate public crates (`tenferro-runtime`, `tenferro-tensor`, and `tenferro-cpu`, plus `tenferro-ad` and `tenferro-gpu` behind its `autodiff` and `cuda` features, which it forwards the way a downstream extension does, #2694), takes a pooled CPU output through `with_cpu_engine` and `CpuEngine::uninit_output`, exercises the public CUDA window (`with_cuda_engine`, `CudaEngine::with_raw`, `runtime_identity`; compile-only without a device), defines two families in separate modules through the facade macro, traces and executes one family, and exercises typed missing-module, wrong-family, and wrong-context failures where those states are reachable through the public API. The fixture is the executable source of truth for the guide; copied guide snippets must use the repository snippet-sync mechanism or the guide must point directly to the fixture.

## Non-goals

- No global extension registry or backend discovery.
- No host-reference compatibility layer or second execution framework.
- No public generated engine, planning, prepared-operation, or executor types.
- No new extension DSL; the unused legacy `execute` argument is removed.
- No implicit device transfer or CPU fallback.

## Core AD rules emit through `AdEmitter` (#2784)

The core derivative rules in `tenferro-ad` (`vjp_core`, `linearize_core` and their helpers) are generic over
`tenferro_ad::ad_emitter::AdEmitter`: `add_op`, `value_metadata`, `resolved_extents` and
`translate_input_shape_payload`, which is everything those rules call. `SemanticProgramBuilder` is the concrete
implementation; the drivers, `finish_derivative` and the post-passes stay on it. A test-only recording emitter
asserts what a rule emits without building a program.

The public extension rule traits (`SemanticLinearizeRule`, `SemanticLinearTransposeRule`,
`SemanticPrimalVjpRule`) still take `&mut SemanticProgramBuilder`; they need `add_extension`, `validate_value`
and request types built on `ProgramValue`, so they move separately. `AdValue<V = ProgramValue>` keeps existing
extension code source-compatible.

## Verification

- Run the external fixture and its typed failure assertions.
- Run proc-macro tests, including omission of `execute` and paired session callback validation.
- Run `tenferro-runtime` tests and doctests.
- Run documentation snippet/site checks and public error-doc checks through the local PR gate.
- Confirm packaged `tenferro-runtime` resolves the re-exported proc macro and contains no accidental internal API documentation.
- Review modified-file coverage against the repository 90% target.
