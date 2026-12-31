# One-route stage 2 T8: random operations

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453)
(sections 13 and 14). This step ports the five counter-based random primitives
of the old core path to `tenferro-ops` on the validated route.

## Scope

The five names are the random core names recorded in the frozen
`docs/design/one-route-stage2/capabilities.json` (the CUDA capability table) and
in `docs/spec/primitive-catalog.md`: `rng_split`, `rng_fold_in`,
`rng_uniform`, `rng_normal` and `rng_integer`. `rng_uniform` and `rng_normal`
support `F32`, `F64`, `C32` and `C64`; `rng_integer` supports `I32` and `I64`;
`rng_split` and `rng_fold_in` produce `I32`. There is no `bernoulli` name in
the repository or the frozen inventory.

## Decisions

- **Op and attributes.** One `Random` operation carries a `RandomOp` payload
  with the five old primitives and the attributes the old `TensorRandom` hooks
  took as arguments: `Split { algorithm, shape }`, `FoldIn { algorithm }`,
  `Uniform { algorithm, dtype, shape }`, `Normal { algorithm, dtype, shape }`
  and `Integer { algorithm, dtype, shape }`. `RngAlgorithm` is re-exported from
  `cbrng`, so the algorithm vocabulary has one owner.
- **Kernels.** The host path calls the scalar `cbrng` transforms per logical
  column-major element index through the CPU `Exec` token. The key is read
  through its strides and is never written; `rng_integer` bounds and `hi <= lo`
  are validated before writing the target.
- **Support table.** `support_table()` gains the five random rows, and the
  support test checks their names against the frozen capability inventory's
  random ops while the T4 names keep their core-inventory check. The random ops
  are native for a host compact overwrite, staged for non-compact or combine
  destinations, and unsupported on devices; no aliases are declared.
- **Destination modes.** Non-compact and combine destinations go through the
  entry's staging and the core combine kernel, like T4.

## Tests

`crates/tenferro-ops/tests/random.rs` ports the old CPU path's frozen-bit
tables for both Philox4x32-10 and Threefry2x32-20 across every supported dtype
and transform, exact integers, split and fold-in values, shape independence of
the logical element stream, strided keys, negative fold-in words, read-only
keys, refused keys and bounds, staged/combine destinations, and inference
checks. The support inventory test covers the new names against the frozen
`capabilities.json`.
