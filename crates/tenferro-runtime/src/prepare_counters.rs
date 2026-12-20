//! Prepare-phase counters, counted at the source that does the work
//! (tenferro-rs#2788).
//!
//! Each counter is a thread-local cell incremented by the function that
//! performs the work, so a test can assert what a repeated `prepare` skips
//! instead of inferring it from wall-clock time:
//!
//! - [`count_lowering`]: a semantic program lowered and optimized into a staged
//!   execution program;
//! - [`count_optimizer_run`]: the execution-IR optimizer pipeline;
//! - [`count_compact_digest`]: a prepared-plan cache key digested for the
//!   fingerprint probe;
//! - [`count_exact_eq`]: a structural equality on a program or a prepared-plan
//!   key, the confirmation a fingerprint probe needs;
//! - [`count_frozen_compile`]: a frozen semantic program compiled into a
//!   [`CompiledGraph`](crate::CompiledGraph) (`GraphCompiler::compile_frozen_program`
//!   and the traced compile entries), the entry the eager AD per-node path must
//!   skip on warm calls (tenferro-rs#3235);
//! - [`count_runtime_prepare`]: a `Runtime::prepare` entry call (cache miss or
//!   cache hit), the entry the eager AD per-node path must skip on warm calls
//!   (tenferro-rs#3235).
//!
//! The public accessors are `#[doc(hidden)]` test instrumentation in the crate
//! root.

use std::cell::Cell;

thread_local! {
    static LOWERINGS: Cell<u64> = const { Cell::new(0) };
    static OPTIMIZER_RUNS: Cell<u64> = const { Cell::new(0) };
    static COMPACT_DIGESTS: Cell<u64> = const { Cell::new(0) };
    static EXACT_EQS: Cell<u64> = const { Cell::new(0) };
    static FROZEN_COMPILES: Cell<u64> = const { Cell::new(0) };
    static RUNTIME_PREPARES: Cell<u64> = const { Cell::new(0) };
    static RUNTIME_RUNS: Cell<u64> = const { Cell::new(0) };
    static CACHED_RUNS: Cell<u64> = const { Cell::new(0) };
    static DIRECT_RUNS: Cell<u64> = const { Cell::new(0) };
    static LIGHT_KERNELS: Cell<u64> = const { Cell::new(0) };
    static LIGHT_FALLBACKS: Cell<u64> = const { Cell::new(0) };
}

fn bump(counter: &'static std::thread::LocalKey<Cell<u64>>) {
    counter.with(|count| count.set(count.get() + 1));
}

fn read(counter: &'static std::thread::LocalKey<Cell<u64>>) -> u64 {
    counter.with(Cell::get)
}

/// Count one semantic-to-execution lowering on this thread.
pub(crate) fn count_lowering() {
    bump(&LOWERINGS);
}

/// Count one execution-IR optimizer pipeline run on this thread.
pub(crate) fn count_optimizer_run() {
    bump(&OPTIMIZER_RUNS);
}

/// Count one prepared-plan key digest on this thread.
pub(crate) fn count_compact_digest() {
    bump(&COMPACT_DIGESTS);
}

/// Count one structural equality check on this thread.
pub(crate) fn count_exact_eq() {
    bump(&EXACT_EQS);
}

/// Count one frozen-program compile on this thread.
pub(crate) fn count_frozen_compile() {
    bump(&FROZEN_COMPILES);
}

/// Frozen-program compiles on this thread.
pub(crate) fn frozen_compile_count() -> u64 {
    read(&FROZEN_COMPILES)
}

/// Count one `Runtime::prepare` entry call on this thread.
pub(crate) fn count_runtime_prepare() {
    bump(&RUNTIME_PREPARES);
}

/// `Runtime::prepare` entry calls on this thread.
pub(crate) fn runtime_prepare_count() -> u64 {
    read(&RUNTIME_PREPARES)
}

/// Lowerings on this thread.
pub(crate) fn lowering_count() -> u64 {
    read(&LOWERINGS)
}

/// Optimizer pipeline runs on this thread.
pub(crate) fn optimizer_run_count() -> u64 {
    read(&OPTIMIZER_RUNS)
}

/// Prepared-plan key digests on this thread.
pub(crate) fn compact_digest_count() -> u64 {
    read(&COMPACT_DIGESTS)
}

/// Structural equality checks on this thread.
pub(crate) fn exact_eq_count() -> u64 {
    read(&EXACT_EQS)
}

/// Count one full `Runtime::run` execution on this thread.
pub(crate) fn count_runtime_run() {
    bump(&RUNTIME_RUNS);
}

/// Full `Runtime::run` executions on this thread.
pub(crate) fn runtime_run_count() -> u64 {
    read(&RUNTIME_RUNS)
}

/// Count one `run_cached` execution taken from `run_direct` (not eligible).
pub(crate) fn count_cached_run() {
    bump(&CACHED_RUNS);
}

/// Count one execution that took the direct entry.
pub(crate) fn count_direct_run() {
    bump(&DIRECT_RUNS);
}

/// Count one instruction executed through a pre-validated light kernel.
pub(crate) fn count_light_kernel() {
    bump(&LIGHT_KERNELS);
}

/// Count one instruction in a light program that fell back to standard dispatch.
pub(crate) fn count_light_fallback() {
    bump(&LIGHT_FALLBACKS);
}

/// `run_direct` calls that fell back to `run_cached` on this thread.
pub(crate) fn cached_run_count() -> u64 {
    read(&CACHED_RUNS)
}

/// `run_direct` calls that ran inline on this thread.
pub(crate) fn direct_run_count() -> u64 {
    read(&DIRECT_RUNS)
}

/// Instructions executed through a pre-validated light kernel on this thread.
pub(crate) fn light_kernel_count() -> u64 {
    read(&LIGHT_KERNELS)
}

/// Instructions in a light program that fell back to standard dispatch on this thread.
pub(crate) fn light_fallback_count() -> u64 {
    read(&LIGHT_FALLBACKS)
}
