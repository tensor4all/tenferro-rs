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

Decision: the CPU gate does not pass yet at n = 4 (673 ns above the paired bare arm, limit 60 ns). The current entry performs 8 heap allocations per call against 1 for the bare arm (meta vector and dims, input/target meta vectors, records, targets and results vectors), and the FFT still does a plan-cache and scratch-cache lookup per call. Fixing the O(n) `Layout::is_injective` check and the compact-input gather path already removed the ~23 µs n = 1024 regression; the remaining gap is entry allocation and lookup overhead.
