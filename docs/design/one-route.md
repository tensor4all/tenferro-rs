# One route: Stage 1 implementation status

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453); the scope and gates are in [#3454](https://github.com/tensor4all/tenferro-rs/issues/3454). The integration branch starts at `23b468cf9`; the existing delayed FFT fixture was added at `615787391`.

## Evidence and gaps

| Clauses | Status |
| --- | --- |
| S1–S6, including S5a | Host S1/S2 and S6 checks are implemented: 64-byte pooled native blocks, writable adoption, read-only adoption with initialisation proofs, and native-only donation through the single validated entry with the common destination checks. The entry moves a donated block into its target and passes `Operand::InTarget` instead of a readable tensor handle. Donated targets expose initialized elements only, through an exclusive write guard. The native host pool retains whole `Arc<Block>` instances; mutable payload access uses `Arc::get_mut`. The storage tests are in `tests/native_storage.rs`. Device allocation retirement, provider admission, quarantine and transfers (S3–S5a) are pending the CUDA engine. |
| T1–T7 | Partial: native host tensors carry dtype and rank claims, support checked casts and read-only weakening, and map owned, adopted and read-only host storage. Typed fixed-rank host guards support `[usize; N]` indexing. See `tensor_claims.rs` and the tensor doctests. Device and external tensor integration, shape transforms and mutable mappings are not implemented. |
| K1–K5, including K3a and K3b | Partial: one validated entry with fresh and caller targets, K2 write guards, device submission tokens, finish tracking, K3/K3b destination validation and host enclosing-byte-span overlap checks across separately described descriptors (including the donation path), native and staged `Combine`, S2 donation consolidated into the single entry, and E5 panic recovery on the calling thread and from a joined pool worker. See `entry.rs`, `cpu_fft.rs` and the target doctests. |
| E1–E6, including E3a and E5a | CPU `serial()` and pooled `engine(pool)` run the FFT on the calling thread through the validated entry; the full host FFT correctness matrix (lengths 1..64 direct DFT, 127/256/1024 rustfft, ranks 1..8 every axis, transposed/offset/negative/broadcast inputs, empty batches, validation errors) passes in `cpu_fft_matrix.rs`. `delayed_fft_eviction_and_shutdown_retire_outside_runtime_lock` checks that an evicted plan stays owned until its queued FFT completes and then drops outside the simulated runtime lock. The CUDA engine and real E3a/E5a evidence remain. The E4 lane split is out of scope. |
| O1–O3 | Partial: `Op::infer` writes into entry-owned `Metas` with inline `Dims`, `Shapes`/`Dim` implement concrete and symbolic arithmetic with guards (concrete rank-eight inference allocates nothing; `tests/o2_concrete_alloc.rs`), `support` distinguishes `Native` compact overwrites from `WithTemporary` padded destinations and `Combine`, and the FFT op runs on the CPU engine. CPU FFT handles conjugated borrowed and donated operands. O3 deferred outputs and the remaining support inventory are not implemented. |

## Host implementation boundary

Check layout arithmetic before constructing a strided view. For a nonempty view, compute its inclusive minimum and maximum element indices from the offset and each signed `(extent - 1) * stride`; reject unrepresentable arithmetic and any range outside the allocation. Rank zero describes one element; any zero extent describes an empty view. Bounds alone do not prove that the backing span, including padding, contains valid values of the dtype. Check that separately before forming typed references (S6). Mutable views also require injectivity, writable backing and an exclusive borrow (K3/K3b).

Keep one private invocation path for `apply` and `run_into`. Validate the entire caller destination set before allowing writes, and keep the engine borrow scoped so a validated call cannot substitute another engine before publication. For shape-dependent results, stage outputs until all actual shapes and destination support decisions have been validated.

## CPU evidence and overhead gate

Verified on the host CPU route (no A100 involved): the host FFT correctness matrix, overwrite/padded/Combine/donation destinations, support reporting, validation errors, empty batches and Miri runs are listed in `docs/worklogs/2026-12-29-one-route-stage1-cpu.md`.

The CPU overhead gate harness is `crates/tenferro-one-route-fft/examples/cpu_overhead_gate.rs`; its runs and raw samples are in `docs/worklogs/2026-12-29-one-route-stage1-cpu.md`. The gate compares against a bare arm that copies the same prebuilt input; a constant-fill bare arm is reported next to it for continuity only. After the entry refactor the entry performs 0 heap allocations per call against 1 for the bare arm; the minisforum orientation run is 595.76 ns above the paired bare arm at n = 4 (limit 60 ns). Per the owner ruling the gate is measured on evo2 by bench from now on; the minisforum numbers are orientation only and the limit stays 60 ns.

## CUDA evidence

Not yet run. No CUDA or cuFFT claim is made here. What still needs the A100:

- Open the CUDA engine on the pinned `t4a-cuda-runtime`, implement `Device`/`DeviceMemory`, device storage, stream-ordered allocation retirement, transfers (`to_device`, `to_host`, device-to-device) and plan leases.
- Run the CUDA FFT parity matrix (C32/C64, shapes including `[3,5,1]`/`[3,5,2]`/`[3,5,4]`, padded destinations, complex coefficients, beta-zero with NaN), support results and unchanged padding.
- Run the CUDA retirement/lifetime tests: drops after submission under a long kernel, plan-limit eviction/quarantine, two-engine transfers, failure injection and recovery, owner drop on another thread.
- Measure cuFFT wait versus S5 retirement on the A100 and record the decision under E3 in #3453.

Run these checks on primerose A100, not paid CI. The host fixture is not evidence of real CUDA completion, stream-ordered allocation reuse, or a viable cuFFT wait-or-retire policy.
