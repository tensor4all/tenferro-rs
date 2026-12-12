# Uninitialized raw CUDA session allocation (#3065)

## Decisions

- Repin `t4a-cuda-runtime` to `=0.1.2` from crates.io (dropping the temporary git revision and removing the stale `scripts/git-pin-content-exceptions.toml` entry) in the first commit so the workspace resolves both the `DeviceAllocator` hook / `CachingAllocator` (#3030) and `RawScope::alloc_uninit` / `RawScope::register_uninit` (#3065) from a publish-safe registry source.
- Keep `cuda::raw::Session::alloc_bytes`, `Session::alloc_output<T>`, and `#[doc(hidden)] CudaEngine::alloc_output` unchanged; add `Session::alloc_bytes_uninit` and `Session::alloc_output_uninit<T>` next to their zero-filling counterparts.
- Return a dedicated session-scoped `UninitOutput<'s, T>` from `alloc_output_uninit` rather than handing back `TypedTensor<T>` directly: `UninitOutput` exposes only the raw device pointer, shape, and byte length (no read API) and cannot escape `CudaEngine::with_raw` because of `PhantomData<&'s ()>`. Converting to an owned `TypedTensor<T>` goes exclusively through `unsafe fn UninitOutput::assume_init(self)`, which transfers the underlying `t4a_cuda_runtime::UninitBuffer` into the same `fresh_storage` path as `alloc_output`. Dropping `UninitOutput` unwritten drops `UninitBuffer`, releasing the allocation through the same stream-ordered `Alloc::drop` -> `Domain::release` path.
- Route both `alloc_output` and `alloc_output_uninit` through a shared `checked_output_bytes` helper so element-count, byte-length, and compact column-major layout overflows fail before any device allocation.
- Snapshot `CudaRuntime::stats()` only outside `CudaEngine::with_raw` in the counter device tests: `with_raw_locked` holds `Mutex<t4a_cuda_runtime::Runtime>` for the full closure, and `CudaRuntime::stats()` acquires that same non-reentrant mutex, so reading stats inside `with_raw` would deadlock on a CUDA host.

## Verification conclusions and constraints

- Host-side verification establishes compilation of the workspace and CUDA feature targets, rustfmt, clippy, rustdoc (`-Dwarnings`), host unit tests, doctests (including diagnostic-pinned `compile_fail,E0521` and `compile_fail,E0308` contracts on `UninitOutput`), git-pin content checks, storage ownership contract checks, repository rules review, and exact `scripts/ci/cuda_test_partition.tsv` registration.
- The worker host has no CUDA device, so the three `#[ignore = "requires CUDA"]` device tests in `crates/tenferro-gpu/tests/seam_raw.rs` (write-then-read round-trip, zero-`cuMemsetD8Async` counter + unwritten drop release, and zero-fill counter pinning for `alloc_bytes`/`alloc_output`) are compiled and partitioned only; A100 hardware validation is performed separately on the GPU runner.
