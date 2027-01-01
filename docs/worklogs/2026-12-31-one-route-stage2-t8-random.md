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

## Where the old tests went

New tests are in `crates/tenferro-ops/tests/random.rs`. Old tests are in
`crates/tenferro-cpu/src/tests/cpu_tests/random.rs` unless another file is
named.

| Old test in `tenferro-cpu` | Counterpart |
| --- | --- |
| `fixed_key_gives_the_frozen_philox_samples` | `fixed_key_gives_the_frozen_philox_samples` |
| `fixed_key_gives_the_frozen_threefry_samples` | `fixed_key_gives_the_frozen_threefry_samples` |
| `the_sample_stream_does_not_depend_on_chunking` | `the_stream_is_the_logical_element_index_whatever_the_shape`, `zero_size_outputs_are_empty_and_validation_still_runs`, `rank_zero_outputs_match_the_first_element_of_the_one_dimensional_stream` |
| `the_engine_fills_the_chunked_stream` | `the_stream_is_the_logical_element_index_whatever_the_shape`, `pooled_engine_results_are_bit_identical_to_serial` |
| `a_strided_key_gives_the_same_samples` | `a_strided_key_gives_the_same_samples` |
| `a_negative_fold_in_word_mixes_its_bits` | `a_negative_fold_in_word_mixes_its_bits` |
| `keys_are_read_only_and_select_the_stream` | `keys_are_read_only_and_select_the_stream` |
| `invalid_keys_and_bounds_are_refused` | `invalid_keys_and_bounds_are_refused`, `refused_integer_bounds_leave_a_run_into_destination_byte_unchanged` |
| `tests/reduced_dtype_features.rs::compiled_out_random_dtypes_name_the_missing_feature` | Not ported: the old `dtype-*` compiled-out kernel feature gates do not exist in `tenferro-ops`; the test stays with the old crate |

Not ported in stage 2:

- The old `cbrng` crate tests (`crates/cbrng/tests/*.rs`): `cbrng` is the shared
  dependency and its tests stay with it, not in `tenferro-ops`. The value-range
  and moment checks in the new `random.rs` (`uniform_samples_stay_in_the_unit_interval`,
  `normal_samples_are_finite_with_reasonable_moments`,
  `integer_samples_stay_in_their_half_open_range`) are the new-route counterparts
  of the old sample-range checks.
- The old CPU chunked-session and pool tests listed above: the chunked fill was
  an old CPU session path; the one route checks the logical element stream and
  pooled-versus-serial bit equality instead.
- CUDA: stage 5.
