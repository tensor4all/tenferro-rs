# One route, stage 2 continuation: T14 frozen paired-harness rows

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453),
sections 13 and 14; stage 3 child issue
[#3519](https://github.com/tensor4all/tenferro-rs/issues/3519) names T14 as the
frozen benchmark rows of the stage 2 continuation. This is the list of paired
gate-harness rows frozen at the end of stage 2, with the three row families
added by the owner's comment on #3453 of 2027-01-01. Each row is one
`SUMMARY` row of its harness; rows without a limit are reported only.

| Harness | Row | Threads | Bare baseline | Limit |
| --- | --- | --- | --- | --- |
| `tenferro-one-route-fft/examples/cpu_overhead_gate.rs` | `length=4` | 1 | `rustfft` `process_with_scratch`, same-input copy into a fresh `Vec` (constant-fill arm reported separately) | 60 ns |
| `tenferro-one-route-fft/examples/cpu_overhead_gate.rs` | `length=64` | 1 | same as above | — |
| `tenferro-one-route-fft/examples/cpu_overhead_gate.rs` | `length=1024` | 1 | same as above | — |
| `tenferro-one-route-linalg/examples/cpu_overhead_gate.rs` | `svd n=2` | 1 | `tlinalg::svd::svd_into` with fresh output `Vec`s and kept workspace | 200 ns |
| `tenferro-one-route-linalg/examples/cpu_overhead_gate.rs` | `svd n=8`, `svd n=32` | 1 | same as above | — |
| `tenferro-one-route-linalg/examples/cpu_overhead_gate.rs` | `cholesky n=2` | 1 | `tlinalg::cholesky::cholesky_into` with a fresh output `Vec` and kept workspace | 60 ns |
| `tenferro-one-route-linalg/examples/cpu_overhead_gate.rs` | `cholesky n=8`, `cholesky n=32` | 1 | same as above | — |
| `tenferro-one-route-linalg/examples/cpu_overhead_gate.rs` | `eigh n=10`, `n=20`, `n=40`, `n=60` (`f64` and `c64`) | 1, 2, 4 | `tlinalg::eigh::eigh_into` with fresh output `Vec`s and kept workspace; at 2 and 4 threads a reserved `threadteam::Team` through `Exec::from_token`, with the team kept over the timed loop (`baseline=team-kept`) and a new token in every call (`baseline=token-per-call`); `baseline=seq` at 1 thread | — |
| `tenferro-ops/examples/ops_cpu_overhead_gate.rs` | `length=4` (`neg`, `f64`) | 1 | `strided_kernel::map_into` with a fresh output `Vec` | 60 ns |
| `tenferro-ops/examples/ops_cpu_overhead_gate.rs` | `length=64`, `length=1024` (`neg`, `f64`) | 1 | same as above | — |
| `tenferro-ops/examples/structural_cpu_overhead_gate.rs` | `length=4` (`Reshape`, `f64`) | 1 | `strided_kernel::copy_into_uninit` with a fresh output `Vec` | 60 ns |
| `tenferro-ops/examples/structural_cpu_overhead_gate.rs` | `length=64`, `length=1024` | 1 | same as above | — |
| `tenferro-ops/examples/indexing_cpu_overhead_gate.rs` | `length=4` (`Slice` stride 2, `f64`) | 1 | precompiled `ErasedSlicePlan` with a fresh output `Vec` | 60 ns |
| `tenferro-ops/examples/indexing_cpu_overhead_gate.rs` | `length=64`, `length=1024` | 1 | same as above | — |
| `tenferro-ops/examples/reduce_cpu_overhead_gate.rs` | `length=4` (`Reduce` sum, `f64`) | 1 | precompiled `ErasedReducePlan` with a fresh output `Vec` | 60 ns |
| `tenferro-ops/examples/reduce_cpu_overhead_gate.rs` | `length=64`, `length=1024` | 1 | same as above | — |
| `tenferro-ops/examples/softmax_cpu_overhead_gate.rs` | `length=4` (`Softmax` plain, `f64`) | 1 | `strided_nn::row::softmax_row_forward` with warm scratch and a fresh output `Vec` | 60 ns |
| `tenferro-ops/examples/softmax_cpu_overhead_gate.rs` | `length=64`, `length=1024` | 1 | same as above | — |
| `tenferro-ops/examples/norm_cpu_overhead_gate.rs` | `length=4` (`Norm` layer, `f64`) | 1 | `strided_nn::row::norm_row_forward` with a fresh output `Vec` | 60 ns |
| `tenferro-ops/examples/norm_cpu_overhead_gate.rs` | `length=64`, `length=1024` | 1 | same as above | — |
| `tenferro-ops/examples/contraction_cpu_overhead_gate.rs` | `length=2` (`MatMul` 2x2, `f64`) | 1 | precompiled `cpueinsum::BinaryPlan` | 60 ns |
| `tenferro-ops/examples/contraction_cpu_overhead_gate.rs` | `matmul m=400 k=12 n=4`, `f64` and `c64`, `shapes=1`, `8`, `64` | 1, 2, 4 | colmat `matmul_with_conj_uninit` (`Conj::No`): `Par::Seq` at 1 thread (`baseline=seq`); `Par::Team` at 2 and 4 threads with the team kept over the timed loop (`baseline=team-kept`) and a new token in every call (`baseline=token-per-call`) | — |
| `tenferro-ops/examples/contraction_cpu_overhead_gate.rs` | `dot_general A^H B A=400x12 B=400x4`, `c64` | 1, 2, 4 | colmat `matmul_with_conj_uninit` with `Conj::Yes` on `A`: `Par::Seq` at 1 thread (`baseline=seq`); `Par::Team` at 2 and 4 threads with the same two baseline modes | — |
| `tenferro-ops/examples/contraction_cpu_overhead_gate.rs` | `dot_general A^H B A=400x60 B=400x60`, `c64` | 1, 2, 4 | same as above (`baseline=seq` at 1 thread, `baseline=team-kept` and `baseline=token-per-call` at 2 and 4 threads) | — |

At 2 and 4 threads every `Eigh`, `MatMul` and `DotGeneral` row is emitted
twice, once per colmat/tlinalg baseline mode, labelled `baseline=team-kept` and
`baseline=token-per-call`; at 1 thread each row is emitted once with
`baseline=seq`. Each bare token is dropped at the end of its bare block before
the route arm runs. The two arms use dedicated worker pools (`gate-route-*` and
`gate-bare-*`) built once per thread count, and each harness asserts that the
route engine has the labelled number of threads rather than accepting the
serial fallback of `one_route::engine`. Their pools use a short spin budget
(1024 polls) so an idle arm parks before the other arm's block on the same
cores instead of spinning on the active arm's CPUs.

The `MatMul` rows with 8 and 64 shapes in turn cycle through `m = 400..` with
`k = 12`, `n = 4` to exercise the engine's plan cache. The `DotGeneral` rows
use `A` with a conjugated input (`Input::from(&a).conj()`); `A` is stored
column-major as `[400, 12]` or `[400, 60]` and contracted on axis 0 with `B` of
shape `[400, 4]` or `[400, 60]`.
