# tenferro-fft crate rules

Template and policy: [`README.md`](README.md).

### A test that needs a CUDA library but no device is pinned in the GPU partition exceptions

- **Applies to:** every test of this crate compiled into the GPU gate's archive
  (`cargo nextest archive -p tenferro-gpu -p tenferro-ad -p tenferro-linalg -p tenferro-fft -p tenferro-einsum --features cuda,tenferro-einsum/autodiff`,
  abridged). `scripts/ci/cuda_test_partition.tsv` is generated (#3166): do not
  edit it. A new or renamed test runs in the `gpu` lane with
  `WARNING: unclassified GPU test <binary>::<test> -> gpu lane (<source>)`, and
  `scripts/ci/gpu_partition_record.py generate` then classifies it from the GPU
  run's device-open record (`host` unless it created a `CudaRuntime`). The record
  cannot see a test that only loads a CUDA library: such a test, like
  `cuda::tests::ffi::cufft_library_is_loaded_once_per_process` (the hosted
  toolkit has no cuFFT), needs a `cuda<TAB>gpu<TAB>tenferro-fft<TAB><name>` line in
  `scripts/ci/gpu_partition_exceptions.tsv`, as do tests that must not run
  (`compile-only`, `benchmark`). The binary id is `tenferro-fft` for `src/` unit
  tests and `tenferro-fft::<file stem>` for `tests/<file stem>.rs`.
- **Check:** `generate` reports `SURPRISE: gpu test never opened a device -> host`
  for an unpinned library-only test; the hosted host lane then fails it.
  Read the test body and helpers, not its name, before pinning.
- **Incident:**
  [tenferro-rs#2677](https://github.com/tensor4all/tenferro-rs/pull/2677#issuecomment-7130806179)
  -- before #3166 a hand-kept table stopped the gate on a new test it did not name:
  `Unclassified: [('tenferro-fft::cpu_reuse', 'unrecognized_fft_provider_is_an_error')]`.
