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
