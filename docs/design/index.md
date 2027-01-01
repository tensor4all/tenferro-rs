# Implementation Design Notes

Implementation-focused design notes for specific subsystems. For high-level
architecture see [Architecture](../architecture/). For normative specs see
[Specification](../spec/). Historical implementation plans and superseded
migration notes live under [Plans](../plans/), not this active design index.

## Core Design

| Document | Description |
|----------|-------------|
| [api-grammar.md](./api-grammar.md) | **Start here.** The illustrated #2552 proposal: one call grammar (`op` / `op_with` / `op_into`) across concrete, eager and traced layers, the seven rules, the trait matrix and the migration steps |
| [api-consolidation-policy.md](./api-consolidation-policy.md) | Rules R1–R8 for collapsing a duplicated public API surface: one fact one expression, `_into` as the primitive, placement/dtype explicitness and documented input-layout adaptation, erasure at the FFI edge, no foreign types, checked transitions (R8, the per-invocation materialization policy, is withdrawn) |
| [api-2552-convergence/](./api-2552-convergence/README.md) | The two independent designs for the materialization policy, both round-2 cross-reads, and the ruling — a historical record; the policy itself was later withdrawn |
| [api-and-convention-freeze.md](./api-and-convention-freeze.md) | Clean-break release posture for public API, API consistency detection, crate ownership, naming conventions, docs ownership, and audit/remediation workflow |
| [supported-ops.md](./supported-ops.md) | Crate-by-crate inventory of supported primal and AD operations |
| [tensor.md](./tensor.md) | Tensor representation, ownership model |
| [one-route.md](./one-route.md) | One-route redesign contract and implementation status of stages 1 and 2 |
| [one-route-stage2/README.md](./one-route-stage2/README.md) | Stage 2 frozen test, capability and benchmark inventories, counterpart table, speed baseline and CI package coverage |
| [one-route-stage3/README.md](./one-route-stage3/README.md) | Stage 3 frozen old AD test list, oracle/support manifest reference, tracked/AD benchmark rows, deferred ledger and new AD crate CI coverage |
| [tensor-session-redesign-1938.md](./tensor-session-redesign-1938.md) | Accepted #1938 target for compact tensor/storage/views and explicit session execution, with per-decision implemented mappings |
| [large-transfer-staging-1945-u4.md](./large-transfer-staging-1945-u4.md) | Implemented design for bounded chunked staging on the blocking upload route (#1945 U4 item 4): measured 6.9x at 256 MiB, and why the download direction is deliberately not chunked |
| [session-oriented-concrete-apis.md](./session-oriented-concrete-apis.md) | Session-borrowing concrete operation surface and its migration record |
| [storage-ownership-contracts.md](./storage-ownership-contracts.md) | Normative Phase 1 contracts for the storage ownership redesign (#1555): span access and retirement, allocation groups, submission, method distribution, raw handles and reclamation, documentation ownership, and AD value retention |
| [tensor-prims.md](./tensor-prims.md) | Tensor backend protocol and execution surface |
| [backend-capability.md](./backend-capability.md) | Backend capability descriptor: a declared op/dtype support table, not enforced at submission (#2477) |
| [integer-semantics.md](./integer-semantics.md) | CPU/CUDA integer arithmetic semantics, wrapping behavior, and structured domain errors |
| [output-modes.md](./output-modes.md) | Output-update vocabulary: `_into` with `Dest` modes, `_in_place`, and the provider `_read` / `_read_into_accum` hooks |
| [algebra.md](./algebra.md) | Algebra boundary, external numeric extensions, tropical paths |
| [eager-extension-placement-dispatch.md](./eager-extension-placement-dispatch.md) | Runtime-targeted eager einsum/linalg extension registration with no backend fallback or transfer |
| [eager-extension-recording.md](./eager-extension-recording.md) | Recording an eager extension op from caller-computed outputs for data-dependent extents (#3232): choice as an untracked input, caller contract, validation order |
| [contraction-pipeline.md](./contraction-pipeline.md) | Binary contraction pipeline, copy elision |
| [dot-general-overhead.md](./dot-general-overhead.md) | Fixed-cost analysis for many small `dot_general` contractions |
| [dynamic-symbolic-shapes.md](./dynamic-symbolic-shapes.md) | Dynamic and symbolic shape architecture. Covers `DynamicTruncate`, `transpose_scatter`, symbolic `slice_sizes`, the `Exact`/`UpperBound`/`Unknown` extent model, and extension equalities from graph-owned scopes through compiled guards. This is the key design doc for understanding how tenferro differs from XLA-style shape-specialized compilation. |
| [subprograms.md](./subprograms.md) | Sub-programs carried by operations (#2691): closed shape-generic `Subprogram`, `TraceContext::record` with hoisted captures, operation-local call metadata, and the v2 semantic identity. Updated by each PR of the #2691 sequence (execution, AD, `scan`/`cond`/`while_loop`). |
| [eager-concatenate-shape-recording.md](./eager-concatenate-shape-recording.md) | Exact-shape semantic recording for eager concatenate and mixed-activity stack AD (#1692) |
| [eager-semantic-promotion-recording.md](./eager-semantic-promotion-recording.md) | Shared eager execution/semantic input-promotion planning for AD-safe mixed dtypes (#1698) |
| [eager-semantic-metadata-scope-retention.md](./eager-semantic-metadata-scope-retention.md) | Metadata-scope lifetime transfer across eager semantic helper nodes (#1700) |
| [eager-ad-derivative-fragments.md](./eager-ad-derivative-fragments.md) | Accepted (not yet implemented) design from the #2771–#2775 audit: copy only for layout, cache keys computable before the cached work, `prepare` lowers and optimizes once per program and looks up before lowering, eager backward/JVP execute each node's derivative program, derived and optimized once per rule variant (op, dtype, rank, attributes, activity) with lock-free reads, elementwise runs fused inside a rule, hand-written graphs only as measured overrides - gated on measurement against the warm replay path, baseline (#2801 merged) and extraction of the AD traversal to tidu-rs first (#2805, waiting on tidu-rs#54), stride-0 fixes upstream; tracking #2793 |
| [eager-variant-table-hot-path.md](./eager-variant-table-hot-path.md) | Proposed (#2826): the eager variant table publishes an immutable snapshot that each backward borrows from, so no shared write per node, one private probe per node; FIFO eviction with a re-derivation bound; measured which concurrency #2820 was (b) and the per-node floor against the 3 µs goal |
| [node-buffers-on-the-engine-2834.md](./node-buffers-on-the-engine-2834.md) | Step A in #2840 (#2834; allocation target met, D3 MLP t1 criterion not met, see its summary): which of the 17.6 per-node allocations are engine scratch, redundant copies or caller-owned values; step A removes four, with one public type losing `Copy`, step B (engine run scratch) is a signature only; acceptance fixed before implementation |
| [gpu-backend-design.md](./gpu-backend-design.md) | GPU backend architecture |
| [rocm-engine-3013.md](./rocm-engine-3013.md) | Proposed (#3013, not implemented): the ROCm engine in `tenferro-gpu/src/rocm/` — module layout mirroring `src/cuda/`, rocBLAS+device-permute einsum, rocSOLVER linalg and direct rocFFT on device buffers, shared versus per-vendor parts, additive `rocm` feature and GPU-less CI, behaviour when ROCm is absent, open questions |
| [cuda-surface.md](./cuda-surface.md) | Which `tenferro_gpu::cuda` items are public surface, which stay hidden and workspace-internal, and which lose `pub` (#2298); the generated per-item table is [the CUDA surface inventory](../internals/cuda-surface-inventory.md) |
| [1945-release-capability-matrix.md](./1945-release-capability-matrix.md) | What #1945 has released, deferred or left unmeasured at the pinned revisions, the guidance naming each capability, and the downstream adoption gates |
| [cubecl-fork-exit-1945.md](./cubecl-fork-exit-1945.md) | What the pinned cubecl fork carries for #1945, why the checked-launch write-authority hole stays upstream, and the priced own-backend contingency |
| [m2-trace-arm-row-families-3138.md](./m2-trace-arm-row-families-3138.md) | Accepted #3138 M2 design (partly implemented: the CPU `SoftmaxRow` and `NormRow` semantic ops): the open decisions D1–D3 of nn-ops-speed.md settled, the `SoftmaxRow` / `NormRow` op contract for CPU and `t4a-cuda-kernels`, the trace arm and the `-softmax(tanh(x))` chain kernel, the phase schedule and the measurement plan |
| [xla-backend.md](./xla-backend.md) | Experimental StableHLO lowering and PJRT plugin-loading peer executor over static `CompiledGraph` values |
| [mpi-transport.md](./mpi-transport.md) | `tenferro-mpi` point-to-point transport contract: wire format v1, failure protocol, backend features |
| [mpi-native-abi.md](./mpi-native-abi.md) | Design and decision record (#2735, implemented; the contract is in mpi-transport.md): native MPI handles from MPI.jl/mpi4py through a C entry, standard-ABI/MPICH/Open MPI detection, and removal of the MPItrampoline path |
| [hdf5-hyperslab-io.md](./hdf5-hyperslab-io.md) | `tenferro-hdf5` hyperslab (partial) I/O contract and parallel-transfer (MPI-IO) decision (#2654): shipped serial contiguous-box API, dataspace/selection mapping, MPI-free DXPL pass-through recommendation, Phase 2 plan and open questions |
| [inplace-indexing.md](./inplace-indexing.md) | Partial in-place updates design |
| [linalg.md](./linalg.md) | Linalg public/composite layer |
| [linalg-prims.md](./linalg-prims.md) | Backend-facing factorization and solve contracts |
| [incremental-householder-qr.md](./incremental-householder-qr.md) | Opaque compact QR state, column append, provider execution, and semantic AD contract (#1735) |
| [incremental-householder-qr-performance-gate.md](./incremental-householder-qr-performance-gate.md) | Frozen Phase-5 CPU/CUDA benchmark protocol and acceptance thresholds (#1735) |
| [capi.md](./capi.md) | C-API: opaque handles, DLPack, einsum + SVD + AD |
| [capi-error-handling.md](./capi-error-handling.md) | C-API error handling policy |
| [dlpack-cuda-interop.md](./dlpack-cuda-interop.md) | DLPack import of CUDA tensors: foreign buffers, read-only borrows, stream-ordered release; export is design only (#2815) |
| [testing.md](./testing.md) | Testing and performance verification strategy |
| [nested-cargo-debug-profile.md](./nested-cargo-debug-profile.md) | Repository-owned Cargo environment defaults for debug-free guide and trybuild fixture workspaces |
| [execution-engine-provider-architecture.md](./execution-engine-provider-architecture.md) | Authoritative runtime-owned execution-engine, provider registration, preparation, and scheduled execution architecture |
| [execution-engine-ownership.md](./execution-engine-ownership.md) | Caller-held engines, prepare/run ownership, CPU pools and CUDA streams, and the entry surfaces that replaced the session model (#2206); links the cross-repository decision in tensor4all-meta |
| [explicit-session-boundary.md](./explicit-session-boundary.md) | Historical backend/eager explicit-session boundary (#1926/#1929), superseded by [execution-engine-ownership.md](./execution-engine-ownership.md); its session mechanics are not current contracts |
| [review-decision-records.md](./review-decision-records.md) | Relationship between historical plans, reviewer-facing work logs, and durable design records |
| [change-aware-ci.md](./change-aware-ci.md) | Conservative pull-request classification, shared command profiles, stable required checks, and trusted RunPod recovery |
| [ci-cache-trust.md](./ci-cache-trust.md) | CI cache namespace trust model, the single trusted default-branch cache writer, material-input cache keys, and immutable GPU archive artifact reuse across allocation retries |
| [runpod-gpu-provisioning.md](./runpod-gpu-provisioning.md) | Live price-ordered RunPod GPU candidate selection, the pre-registration CUDA smoke proof (NVRTC -> PTX -> launch -> sync), the bounded delete-and-retry provision loop, and paid-cost observability |

## Reference

See [Reference](../reference/) for external system surveys and comparison notes.
