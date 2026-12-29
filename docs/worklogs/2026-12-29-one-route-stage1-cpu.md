# One-route stage 1: CPU FFT matrix and overhead gate (2026-12-29)

## CPU FFT matrix

Verified on the host CPU route (`tenferro_core::op::apply`/`run_into`/`apply_owned`, `tenferro_cpu::one_route::serial`, `tenferro_one_route_fft::C2c`):

- `c2c_through_validated_cpu_entry`, `c2c_overwrite_padded_combine_and_donation`, `c2c_support_reports_native_and_temporary_destinations`.
- `c2c_matches_direct_dft_for_lengths_one_to_sixty_four`: C64 and C32, both directions, all three normalisations, lengths 1..64 against a direct DFT (tolerances 1e-11 and 1e-5).
- `c2c_matches_rustfft_for_large_lengths`: n = 127, 256, 1024 against `rustfft`.
- `c2c_covers_every_axis_of_ranks_one_to_eight`: every axis of ranks 1..8 with the other extents alternating 1 and 2.
- `c2c_handles_transposed_offset_negative_and_broadcast_inputs`: transposed, offset, negative-stride and broadcast-stride inputs with distinct values per lane.
- `c2c_validates_axes_transform_length_and_empty_batches`: invalid signed axes, rank 9, zero transform length (including with an empty batch), and empty batches.
- Padded destinations preserve padding and `support` reports `Native` for compact overwrite and `WithTemporary` for padded destinations and `Combine`.

Not yet represented in the simplified stage 1 `Op` surface: operand conjugation (the contract `Operand` conjugation flag has no field in the current draft `Op::run` inputs).

## CPU overhead gate (measurement 1 of #3454)

Harness: `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`.

Command run (one process, release, baseline target features, pinned to one CPU):

```
cargo build --release -p tenferro-one-route-fft --example cpu_overhead_gate
taskset -c 2 ./target/release/examples/cpu_overhead_gate
```

Machine and limitations: minisforum-w5, Intel i9-13900HX, 24 threads. The machine has a single L3 domain (`0-23` for every CPU's `cache/index3/shared_cpu_list`), so the observer cannot be placed outside the measured L3 domain; the harness process was pinned to CPU 2 with `taskset -c 2`. Load average before the run: 7.98 / 10.46 / 9.66. No other measurement was run concurrently.

Predeclared rules in the harness: 30 balanced blocks per length with alternating AB/BA order; paired per-call difference is the median of the 30 block means; A/A control is two identical bare arms; a run is valid when the median absolute A/A difference is at most `max(5 ns, 10% of bare median)`; gate at n = 4 is `median(ours - bare) <= 60 ns`.

Result of the retained run (raw samples in `docs/worklogs/2026-12-29-one-route-cpu-fft-gate-raw.txt`):

| n | ours median | bare median | median paired diff | A/A median abs | valid | ours alloc/call | bare alloc/call | gate |
|---:|---:|---:|---:|---:|---|---:|---:|---|
| 4 | 698.04 ns | 25.11 ns | 673.18 ns | 1.11 ns | true | 8 | 1 | FAIL |
| 64 | 809.93 ns | 138.49 ns | 671.00 ns | 0.51 ns | true | 8 | 1 | REPORT |
| 1024 | 3984.85 ns | 2989.60 ns | 993.65 ns | 12.55 ns | true | 8 | 1 | REPORT |

Decision on that run: the CPU gate did not pass at n = 4 (673 ns above the paired bare arm, limit 60 ns). The entry performed 8 heap allocations per call against 1 for the bare arm.

## Entry refactor after the owner's breakdown comment (issuecomment-8177894325)

Applied the five requested changes: O1 `Op::infer(&self, cx: &mut Shapes, x: &[Meta], y: &mut Metas) -> Result<()>` with inline `Dims`/`Metas` and inline entry containers; compute each compact layout once and pass it through `TargetMeta`, `TargetRecord` and the kernel without reconstructing or re-validating it; cheap internal hashing for the plan cache and linear lookup for scratch; `Layout` stored as plain inline arrays up to rank 8 with a single shared allocation above rank 8 (tested at ranks 8, 9 and 32 through construction, clone, equality, transpose and an entry op); and a single validated entry generic over the inline output capacity, used by `apply`, `apply_owned`, `apply_outputs` and `run_into`. Donation is consolidated into that single entry, K3 overlap uses enclosing byte spans, support is checked before donation, and the harness bare arm reads the same input values.

Orientation run on minisforum-w5 after the refactor (not the authoritative gate machine; the gate is measured on evo2 by bench):

| n | ours median | bare median | median paired diff | A/A median abs | valid | ours alloc/call | bare alloc/call |
|---:|---:|---:|---:|---:|---|---:|---:|
| 4 | 621.06 ns | 25.27 ns | 595.76 ns | 0.05 ns | true | 0 | 1 |
| 64 | 737.89 ns | 138.58 ns | 599.00 ns | 0.28 ns | true | 0 | 1 |
| 1024 | 3866.20 ns | 3133.95 ns | 735.90 ns | 20.05 ns | true | 0 | 1 |

Raw samples: `docs/worklogs/2026-12-29-one-route-cpu-fft-gate-raw-after-entry-refactor.txt`. Load average before the run was 9.29 / 10.32 / 8.24; pinned to CPU 2. The minisforum numbers are orientation only and do not decide the 60 ns gate.

## Audit fixes before the evo2 gate

- Donation now goes through the common destination validation (`validate_destination_parts`) and rejects adopted external storage, shared/read-only storage, insufficient extent and overlap with any other input's enclosing byte span. Tests: `donation_does_not_reuse_adopted_external_storage` and `donation_is_skipped_when_another_owned_input_overlaps_its_span` (the first failed at `6cfc1574a`).
- Host overlap validation compares absolute enclosing byte spans across separately described descriptors, not just matching storage identities, and treats empty spans as non-overlapping. Tests: `k3_overlap_uses_enclosing_byte_spans_across_separate_descriptors` and `k3_overlap_rejects_interleaved_views_on_enclosing_spans` (both failed at `6cfc1574a`).
- S2 intrusive native exclusivity: the soundness argument (who can create/upgrade a reference and the Release/Acquire ordering against a last drop on another thread) is recorded in `storage/native.rs`. Miri tests cover a unique owner, a shared owner and a last reference dropped on another thread (`s2_unique_owner_writes`, `s2_shared_owner_is_rejected`, `s2_last_reference_dropped_on_another_thread`).
- O2 concrete inference at rank 8 allocates nothing (`o2_concrete_alloc.rs`); symbolic floor division by concrete zero is rejected.
- Gate harness: the bare arm copies the same prebuilt input into its fresh output; the constant-fill arm is reported next to it for continuity only. The n = 4 limit remains 60 ns. The authoritative evo2 run with this harness is pending bench; no evo2 number is claimed here.


## Arc block pool and two-variant harness

The native host block pool now defaults to `Arc<Block>`: the pool retains the whole `Arc` with its 64-byte aligned block, and the last `Native` handle checks `Arc::get_mut` in `Drop` and returns that `Arc` to the pool. If two threads drop the last handles at the same time, neither observes a unique handle and the block is freed by the final `Arc` drop. The earlier intrusive-count implementation is unchanged in `storage/native/intrusive.rs` and selectable with `HostPool::new_intrusive`; `Engine::with_host_pool` lets the harness build one engine per variant.

`examples/cpu_overhead_gate.rs` now measures both variants in one run at n = 4, 64 and 1024, alternating the intrusive, Arc and bare arms forward/reverse per block, and prints `RAW`/`SUMMARY` rows for each variant plus a `VARIANT` row with the paired arc-minus-intrusive median difference (decision at n = 4: Arc when <= 5 ns, otherwise intrusive). Bare copies the same input and the constant-fill arm is reported next to it.

Authoritative evo2 command (one process, release, baseline target features, pinned by bench through `sbatch --exclusive`):

```
cargo build --release -p tenferro-one-route-fft --example cpu_overhead_gate
taskset -c <cpu> ./target/release/examples/cpu_overhead_gate
```

Local verification on minisforum-w7: `cargo fmt --all --check`, `cargo clippy -p tenferro-core -p tenferro-cpu -p tenferro-one-route-fft --all-targets -- -D warnings`, `cargo test -p tenferro-core`, `cargo +nightly miri test -p tenferro-core --test native_storage`, `cargo +nightly miri test -p tenferro-core --test entry`, and the release example build all pass. A pinned CPU 2 smoke run on minisforum-w7 printed all rows and zero allocations per call for both warm variants; that host is not quiet and its numbers do not decide the pool choice.
