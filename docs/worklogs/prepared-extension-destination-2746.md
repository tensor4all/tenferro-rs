# Prepared extension accumulation into caller-owned storage

## Decisions

- Use the existing immediate extension preparation and provider dispatch for
  [#2746](https://github.com/tensor4all/tenferro-rs/issues/2746). Retain buffer
  metadata in the handle and validate each invocation before the callback
  borrows the initialized destination. The input and destination lifetimes
  stay with the invocation. See the [extension design](../design/borrowed-extension-reads.md#prepared-caller-owned-destinations).
- Derive the destination shape and dtype from the same inference used for
  owned results. The stencil fixture uses the issue's seeded owned operation
  and an unseeded contribution with the same arithmetic, allowing both
  dispatch paths to start from the same initialized values.
- Reuse the tensor layer's backing-range overlap check. Two slices obtained
  through a safe split of one allocation can be used together. The test
  exercises intersecting backing ranges without forming aliased mutable
  references.
- Use the issue's serial stencil and four sizes for the
  [benchmark](../../crates/tenferro-runtime/benches/extension_destination.rs).
  Direct borrowing, a checked direct call, a provider-only control, and a
  direct allocation-and-copy control distinguish dispatch, validation, and
  output storage costs. The fixture follows the arithmetic and input
  generation in the original issue reproducer.

## Verification conclusions and constraints

- The allocation test verifies bitwise agreement, destination pointer
  identity, and zero result-sized allocations. The owned-result arm
  calibrates the allocation counter with the expected allocation.
- The new call accepts compact CPU host buffers and accumulation. An
  extension callback can return an error after it starts updating the
  destination.
- Seven focused runtime tests cover 222 of 244 executable lines in the new
  module (91.0%). Rejecting invalid calls leaves the destination unchanged.
  An unwinding callback restores the extension cache store and marks the
  engine broken; later graph and prepared destination calls return
  `RuntimeState` before entering a host-slice callback.
- On a Ryzen 9 6900HX, three serial process repetitions had 0.36% foreign CPU
  usage on the reserved cores after rebasing onto `1467148d2`.
  Relative to the new destination path,
  the seeded owned-output graph path took 2.34×, 2.27×, 6.31×, and 3.66× as
  long at 16, 256, 4,096, and 65,536 elements respectively. Every benchmark
  arm agreed bit for bit at every size. The M3 results in the issue remain
  the absolute reference.
- At 16 elements, the direct checked wrapper added about 226 ns to borrowing
  once. The prepared provider control added about 61 ns to the checked call.
  The runtime entry added about 257 ns to the prevalidated provider control,
  including engine, signature, destination, and overlap checks. At 65,536
  elements the direct allocation-and-copy control took about 49 µs more than
  the checked call. At larger sizes, the provider-only control sometimes
  took less time than the direct checked call, so the difference between
  those controls does not isolate a marginal dispatch cost there.
- The 2,100 timed samples and control comparisons for `da83e0385` are not
  committed. The checked-in `extension_destination` Criterion harness reruns
  every arm.
- A callback that only touches host slices calls no engine method that would
  refuse a broken engine. `run_extension_into` therefore checks the new
  `ExecutionEngine::is_broken` before any other destination validation and
  before graph extension callbacks. The panic test confirms that later calls
  on the broken engine fail without entering either callback or writing.
