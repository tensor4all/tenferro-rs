# One route: Stage 1 implementation status

The contract is [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453); the scope and gates are in [#3454](https://github.com/tensor4all/tenferro-rs/issues/3454). The integration branch starts at `23b468cf9`; the existing delayed FFT fixture was added at `615787391`.

## Evidence and gaps

| Clauses | Status |
| --- | --- |
| S1–S6, including S5a | Not verified. The retirement fixture models completion but does not exercise provider admission, quarantine, transfers, or allocation lifetime. |
| T1–T7 | Partial: native host tensors carry dtype and rank claims, support checked casts and read-only weakening, and map owned and read-only host storage. See `tensor_claims.rs` and the tensor doctests. Device and external tensor integration, shape transforms and mutable mappings are not implemented. |
| K1–K5, including K3a and K3b | Partial: one validated entry with fresh and caller overwrite targets, K2 write guards and finish tracking, K3/K3b destination validation and overlap checks, K4 combine fallback, and E5 panic recovery. Donation, direct native `Combine`, device targets and pool-worker panic evidence remain. See `entry.rs` and the target doctests. |
| E1–E6, including E3a and E5a | `delayed_fft_eviction_and_shutdown_retire_outside_runtime_lock` checks that an evicted plan stays owned until its queued FFT completes and then drops outside the simulated runtime lock. No production engine is tested. The E4 lane split is out of scope. |
| O1–O3 | Not implemented. |

## Host implementation boundary

Check layout arithmetic before constructing a strided view. For a nonempty view, compute its inclusive minimum and maximum element indices from the offset and each signed `(extent - 1) * stride`; reject unrepresentable arithmetic and any range outside the allocation. Rank zero describes one element; any zero extent describes an empty view. Bounds alone do not prove that the backing span, including padding, contains valid values of the dtype. Check that separately before forming typed references (S6). Mutable views also require injectivity, writable backing and an exclusive borrow (K3/K3b).

Keep one private invocation path for `apply` and `run_into`. Validate the entire caller destination set before allowing writes, and keep the engine borrow scoped so a validated call cannot substitute another engine before publication. For shape-dependent results, stage outputs until all actual shapes and destination support decisions have been validated.

## CUDA evidence

Pending. The host fixture is not evidence of real CUDA completion, stream-ordered allocation reuse, or a viable cuFFT wait-or-retire policy. Run these checks on primerose A100, not paid CI.
