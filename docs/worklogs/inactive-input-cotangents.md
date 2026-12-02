# Inactive-input cotangents

## Decisions

- Gate each multi-input VJP contribution before emitting its operations. Dead-op
  pruning is an additional optimization, not the activity contract. Apply the
  same fix to clamp, whose inactive bounds previously emitted masks and selects.
- Share clamp's operand-specific masking between JVP and VJP. Absent tangents
  and inactive cotangents need no mask; active operands keep the existing strict
  comparisons and tie behavior.
- Pow already gates both coefficients and cotangent multiplication. Preserve its
  implementation and cover the emitted real and complex operation sequences.
- The extension fallback already calls linearize with every tangent absent and
  passes the input activity mask to transpose. No additional public mask is
  needed: linearize must emit only required residuals in that call. Document and
  test this contract. FFT, sparse and tropical rules already skip absent
  tangents, and the linalg fallback retains its existing residual contract.

## Verification conclusions and constraints

- Exact operation sequences are checked before dead-op pruning, including
  single-active and all-inactive masks. The regression fails with the original
  rule implementations because an inactive extrema operand emits an extra
  contribution.
- A per-engine dispatch counter observes one backward multiply for either
  single-active mask and two for the both-active control, with correct gradients.
  An explicit vector cotangent keeps this check focused on multiplication.
  This is an end-to-end execution check after pruning; the unpruned structural
  tests, rather than the dispatch count, detect loss of rule-level gating.
- Clamp JVP emission is checked with each tangent alone, all tangents absent,
  and all tangents present. Absent tangents emit no masks, while the all-present
  control retains all three contributions and their two additions.
- The AD unit and integration suites pass, including numerical gradients,
  higher derivatives, broadcast behavior, masked non-finite cotangents, and the
  compile-time eager API contracts. These are operation-count guarantees, not
  wall-clock speedup claims. GPU execution and comprehensive coverage remain
  hosted-CI obligations.
- All 156 AD unit tests, 433 AD integration tests, and 366 linalg integration
  tests pass. The changed crate passes all-target clippy with the CI warning and
  documentation lints, and root/extension formatting checks pass. The 156 AD
  unit tests also pass in release mode.
- The full local workspace gate reaches the dependency-identity check, then
  stops because `block-buffer v0.10.4` is not cached and the package registry is
  unavailable. Workspace-wide and standalone-extension clippy still need a
  network-enabled environment; the focused checks above do not replace them.
