# One-route stage 2 T4: elementwise, analytic and conversion operations

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453)
(sections 13 and 14). This step ports the elementwise, analytic and scalar
operations of the frozen core inventory to the validated route.

## Decisions

- **Crate.** The new unpublished crate is `tenferro-ops` (lib
  `tenferro_route_ops`; the legacy `tenferro-internal-ops` still owns the
  `tenferro_ops` lib name until stage 7 deletes it), matching the crate table in
  section 12 and `scripts/one-route-ci-packages.py`. It depends on
  `tenferro-core`, `tenferro-cpu`, `strided-kernel`,
  `strided-basic`, `strided-view`, `num-complex`, `num-traits`, `libm` and
  `elem-simd-math`.
- **`Map` without fusion.** All elementwise and analytic operations are one
  `Map` operation with a single primitive node. Stage 2 evaluates one node;
  stage 4 replaces the payload with the shared expression graph and adds
  fusion. Every old core name is registered through `Map::named` (37 names,
  with `select` an alias of `where_select`), and `Convert`/`Cast` are separate
  operations: 39 names in total, all present in the frozen
  `docs/design/one-route-stage2/capabilities.json`.
- **Kernels.** Host kernels call `strided-kernel` traversal with the CPU
  `Exec` token from `CpuExt::with_exec`; analytic and activation unary
  operations try the `elem-simd-math` slice kernels on `f32`/`f64` and fall
  back to the scalar definitions. Integer arithmetic wraps, `maximum`/`minimum`
  propagate NaN, complex division uses the robust strided-basic helper, and
  integer division/remainder check a zero divisor before writing.
- **Conversions.** `Convert` follows the promotion lattice; `Cast` covers every
  built-in dtype pair. Both call `strided_kernel::erased_cast_into_uninit`, so
  the checked semantics are the shared table: float/complex to integer refuses
  non-finite and out-of-range values before writing, `i64 -> i32` wraps,
  complex -> real drops the imaginary part, and `f64 -> f32` may overflow to
  infinity.
- **Dependency pin.** The checked cast table merged in
  tensor4all/strided-rs#655 is not in a crates.io release yet (0.19.6 predates
  it). The root manifest patches the registry strided crates to the merged
  commit `05e1942ea5cf83d552a81499f5bfec75841e7a39` so the whole workspace
  resolves one source; the block is removed when the release containing #655
  is published. No strided-rs repository file was changed here.
- **Support table.** `tenferro_route_ops::support::support_table()` is generated from
  `Op::support` for every registered name. The crate test compares its names
  with the frozen core inventory and checks host compact = `Native`, host
  staged/combine = `WithTemporary`, device = `Unsupported`.
- **Destination modes.** The ops are native only for a host compact overwrite;
  non-compact or combine destinations are staged by the entry and committed by
  the core combine kernel. The ops declare no aliases.

## Tests and gate

`crates/tenferro-ops/tests/` ports the old CPU path coverage for elementwise
arithmetic, integer wrapping, NaN policy, complex abs/conj/sign, broadcasting
and rank-0 real-to-complex promotion, scale/fill, compare/clamp/select,
strided inputs and combine destinations; analytic and activation definitions in
both float and complex dtypes, pow/xlogy, conjugation; the 7x7 cast matrix,
checked cast refusals and view layouts, the promotion lattice, and conversion
destinations; plus the support inventory and symbolic inference.

The paired 60 ns overhead harness is
`crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs` (unary `neg` on f64, fresh
outputs, 30 paired blocks, A/A validity rule, gate at n = 4). It was run on
the development host (evo, Ryzen AI 9 HX 470, pinned to CPU 0, release build,
baseline target features) while other worker builds were running on the same
host; the A/A control was valid and the route allocated nothing warm, but the
host load made the paired difference much larger than the recorded quiet-host
values. The measurement and its condition are reported in the PR body.
