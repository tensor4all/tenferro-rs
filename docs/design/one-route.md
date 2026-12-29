# One route: Stage 1 implementation status

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453); the scope and gates are in [#3454](https://github.com/tensor4all/tenferro-rs/issues/3454). The integration branch starts at `23b468cf9`. This page covers the host part. No CUDA code exists yet, and nothing here is evidence about a real device.

## Where things are

| Module of `tenferro-core` | Content |
| --- | --- |
| `layout` | Extents, strides, offset; the span, element count and contiguity are computed once, when a layout is made |
| `storage` | Host blocks and their pool, the `DeviceMemory` trait, external payloads, read-only imports |
| `tensor` | `Tensor`, claims, host mapping, metadata transforms |
| `target` | Destinations: write guards, submission tokens, `load`, extent publication |
| `op` | The `Op` trait, operands, `Call`, symbolic shapes |
| `engine` | `Engine`, `Execution`, plan cache, leases, recovery |
| `entry` (private) | The one validated invocation behind `apply`, `apply_outputs`, `run_into`, `run_into_with_modes` |

`tenferro_cpu::one_route` constructs CPU engines. `tenferro-one-route-fft` (unpublished) holds the C2C FFT and the overhead harness.

## One invocation

1. The engine must be usable, and every operand must be memory it may use: host or its own device domain, initialised, not quarantined.
2. `infer` writes dtype and extents of every output. A layout is computed once.
3. Caller destinations are checked as a set: arity, dtype, extents, injectivity, bounds, writability, exclusive ownership, coefficients, and overlap of the enclosing byte spans with every operand and every other destination. Nothing has been written when any of these refuses.
4. `support` decides between a direct write and a staged result. The result is also staged when the final extents of any output are still open (O3).
5. A consumed operand that an output may alias moves its storage into that output (S2). Its elements are then reachable only through the target.
6. The kernel runs once, inside `catch_unwind`. Every target must be finished.
7. Staged results are published after all actual shapes have been compared with all destinations.

Outputs are completed where they stay: first the layout, then the storage, then the elements. A warm call allocates nothing.

## Clauses and tests

"Host" means implemented and tested on the CPU. "Test device" means that the core's part is tested with the queue device of `tests/device.rs`, whose work runs only when it is drained; the real device part is open. File names without a directory are in `crates/tenferro-core/tests`; `fft/` is `crates/tenferro-one-route-fft/tests`.

| Clause | State | Tests |
| --- | --- | --- |
| S1 storage variants | Host, test device | `native_storage.rs`, `storage.rs`, `external_payloads_pass_the_entry_and_are_released_once` |
| S2 donation | Host, test device | `donation_*`, `a_kernel_cannot_keep_or_read_a_donated_operand`, `compact_relabel_donates_between_different_shapes`, `a_permuted_operand_with_equal_extents_is_not_taken_over`, `a_device_op_runs_after_submission_and_reuses_a_consumed_operand` |
| S3 device memory | Trait only | `device_destinations_must_be_exclusive_writable_disjoint_and_not_quarantined`; stream-ordered allocation is open |
| S4 domains | Check only | `placement_and_domain_are_checked_for_operands_and_destinations`; transfers are open |
| S5, S5a bounded work | Quarantine check only | as S3; admission, reservations and accounting are open |
| S6 initialisation | Host | `padded_foreign_tensor_requires_span_initialisation_before_mapping`, `unfinished_reacquired_and_forgotten_guards_leave_outputs_unwritten`, `load_initialises_fresh_caller_and_donated_targets_and_conjugates` |
| T1–T4 claims and casts | Host | `tensor_claims.rs`, doctests with `compile_fail` twins |
| T5 dtypes | Host | `external_payloads_pass_the_entry_and_are_released_once` |
| T6 layouts | Host | `layout.rs`, `transforms_share_storage_and_select_the_right_elements` |
| T7 mapping | Host | `a_mutable_map_needs_exclusive_writable_and_distinct_elements`, doctests of `Tensor::map`; `to_host` and `to_device` are open |
| K1 one entry | Host | `entry.rs` |
| K2 finish and tokens | Host, test device | `unfinished_*`, `submission_tokens_bind_target_acquisition_and_call` |
| K3 validation before writes | Host, test device | `k3_*`, `fft/host_spans.rs`, `a_destination_that_cannot_match_is_refused_before_the_kernel_runs` |
| K3a the validated op and engine | Host | `call_open_rejects_another_type_or_instance_but_accepts_zero_sized_ops`, `configuration_changed_after_inference_cannot_change_validated_target`, `nested_calls_use_the_public_entry_and_a_nested_panic_fails_the_outer_call`, `compile_fail` of `Execution` |
| K3b exclusive destinations | Host, test device | `k3_rejects_shared_read_only_and_non_injective_destinations_before_writing` |
| K4 modes | Host, test device | `combine.rs`, `native_combine_*`, `overwrite_and_beta_zero_*`, `invalid_coefficient_*`, `padded_and_combined_device_destinations_are_staged_once` |
| K5 failures | Host | `error_halfway_*`, `two_output_failure_*` |
| E1, E2 engine | Host, test device | `device.rs`, `engine.rs`, `cpu_resources_and_pool_accessors` in `tenferro-cpu` |
| E3 plans and leases | Host, test device | `an_engine_reports_and_clears_all_its_caches`, `plans_are_shared_bounded_and_evicted_least_recently_used_first`, `a_removed_plan_is_not_found_again_even_by_an_engine_that_just_used_it` |
| E3a retirement | Test device | `leased_plans_are_exclusive_and_outlive_eviction_and_the_engine`; callbacks and witnesses of a real runtime are open |
| E4 lanes | Out of scope of stage 1 | |
| E5, E5a broken engines | Host, test device | `panic_halfway_*`, `pool_worker_panic_*`, `unproven_completion_breaks_the_engine_until_the_device_recovers`, `recovery_discards_private_caches_and_keeps_a_shared_one` |
| E6 raw vendor access | Open | needs the CUDA engine |
| O1 op trait | Host | every test op uses public items only |
| O2 shapes | Host | `shapes.rs`, `o2_concrete_alloc.rs`, `symbolic_and_concrete_inference_agree` in `fft/cpu_fft.rs` |
| O3 extents | Host | `outputs.rs` |

FFT correctness is in `fft/cpu_fft_matrix.rs`; that a strided input is gathered once and a donated one is transformed in place is in `fft/allocations.rs`.

## Why the unsafe code is sound

- **One base pointer.** A host block takes its pointer once, before it is shared. Every slice is derived from it and covers only the span of the layout, so two descriptors of one foreign allocation never form references to each other's elements.
- **Uniqueness.** A write needs `Arc::strong_count == 1` and an acquire fence. No `Weak` to these owners is ever made, and a new handle can only be cloned from an existing one, so the holder of `&mut` to the only handle stays alone.
- **Initialisation.** A fresh target is exposed as `MaybeUninit`; its tensor becomes readable only after the kernel declared every element written. A fresh output is compact, so its span has no holes. A donated target is exposed as initialised elements and never as `MaybeUninit`.
- **Pool slot.** The lock-free slot of `HostPool` holds one `Arc` as a raw pointer. An atomic exchange takes it out, so its count is adopted once. After a block is stored, nothing reached through it is touched, because another thread may free it. Closing the pool leaves a marker in the slot, which refuses later blocks.
- **Leases.** A plan is reached only through the one lease that holds its busy flag, set with acquire and cleared with release.

## Caches

| Cache | Owner | Default bound | Controls |
| --- | --- | --- | --- |
| `HostPool` | Engine, or the caller through `with_host_pool` | 64 MiB of idle payload, 32 blocks in its list | `new(bytes)`, `clear`, `stats` (blocks, bytes, allocations) |
| `PlanCache` | Engine, or shared through `with_plan_cache` | 64 plans, least recently used first | `set_limit`, `clear`, `stats` |
| Leases | Engine | 16 plans | `with_lease_limit`, `lease_stats` |
| Scratch | Engine | Largest request per element type | `cache_usage`, `clear_caches` |

`Engine::cache_usage` reports what all of them keep, and `Engine::clear_caches` frees it. A shared plan cache is cleared only through its own handle.

An engine keeps the plan of its last two equal lookups at hand and uses it without the lock. A generation counter ends that as soon as any plan is removed from the cache. Plans are opaque, so the plan cache counts entries and not bytes.

`Engine::usage` reports input elements that kernels rearranged, result elements that were staged, and the largest scratch request.

## CPU overhead gate

The limit is 60 ns above a bare `rustfft` call with its output allocation, at n = 4, measured on evo2. The harness is `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`; an invalid A/A control is reported as `INVALID`. Results and the current state of the gate are in the [work log](../worklogs/2026-12-29-one-route-stage1-cpu.md).

## Open: CUDA

- The engine on the pinned `t4a-cuda-runtime`: `Device`, `DeviceMemory`, stream-ordered retirement, admission, transfers.
- The FFT parity matrix, lifetime and failure tests listed in #3454.
- The measurement that decides between waiting and retiring for cuFFT (E3).

These run on the project's A100 host.
