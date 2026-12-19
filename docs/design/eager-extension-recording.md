# Recording an eager extension op from caller-computed outputs

Status: implemented for tenferro-rs#3232.

## Problem

Some extension ops have output extents that depend on input values: a
truncated factorization, a tolerance-based selection, a result whose shape
follows a sparsity pattern. The extents, and the choice a derivative rule
needs (the kept set), are known only after the kernel has run. The executing
eager entries (`apply_eager` and the `apply_eager_with_*` variants) need the op
before the call, so a payload cannot carry a result of that call, and running
the kernel twice is the only workaround.

## Decision

`tenferro_ad::extension::record_eager_in_session(session, op, inputs, outputs)`
records `op` as applied to `inputs` with outputs the caller already computed on
the session's engine. It executes nothing and reuses the recording step of the
executing entries, so the recorded node, residual handling and trace capture
are those of `apply_eager`.

The data-dependent choice travels as an ordinary untracked input (for a
selection, an `I64[k, 1]` index tensor), not as payload. The payload keeps only
static settings, which the op hashes and compares in full. The selected extent
comes from the index tensor's shape in `infer_output_meta`. Consequences:

- Differentiation holds the recorded choice fixed: the index tensor is an
  untracked leaf of the recorded node and gets no tangent or cotangent.
- Derivative rules read the current indices as an operand: linearization and
  replay take them from the primal inputs, and a transpose retains them through
  the existing residual mechanism (`ResidualSpec::input(1)` for the selection
  test).
- AD transforms and prepared derivative programs key on the program, which
  holds the index values only as an input. A new choice with an index shape
  already seen reuses the warmed programs; a new index shape may miss. A
  payload that also carried the index values would miss on every distinct
  choice. The issue's measurement on seven selections over three lengths:
  tensor-plus-payload 14 prepared misses and 20 transform misses,
  tensor-only 6 and 8.

Nothing else changes: no executor closure, no traced or symbolic-shape
support, no change to the executing entries, cache keys or the residual API,
and no new operation family.

## Caller contract

The entry checks metadata. It cannot check values, so the caller guarantees:

- **Numerical equivalence.** `outputs` are what executing `op` on `inputs`
  produces on the session's engine.
- **Freshness.** No output aliases an input or another output; the op also
  declares all-fresh outputs.
- **Deterministic replay of the frozen choice.** Later derivative programs may
  legitimately replay the op through its installed module, from the same
  inputs (including the index tensor). That replay must reproduce the outputs.
- **AD rules.** The family's registered rules are correct with the choice held
  fixed. A missing rule remains a typed `MissingRule` error at differentiation.

## Validation before recording

In order, each failing check returns a typed error and records nothing:

1. nonempty inputs, `input_count`, one runtime, the session's runtime;
2. the session engine accepts every input (engine ingress);
3. effects declared and empty, aliases declared all-fresh;
4. `output_count`, then for every output the dtype and concrete shape from
   `infer_output_meta` evaluated on the concrete input metadata, and every
   shape constraint the callback recorded; an extent that does not resolve to
   a constant is refused;
5. the session engine accepts every output's placement and allocation domain
   (a raw `Tensor` carries no eager runtime identity, so the entry does not
   detect which runtime produced a same-domain output);
6. only when the call will record (a tracked input or active trace capture,
   outside `no_grad`): an installed module registers the family on the
   session's engine. An untracked return needs no module.

Errors from steps 3 to 6 are `Error::Extension` with the op's family and a
`RecordEagerExtensionError` source naming the output slot and the expected and
actual metadata.

A registration proves that replay can be dispatched, not that the kernel
behind it is correct or that AD rules exist; those stay with the caller.

## Tests

`crates/tenferro-ad/tests/integration/record_eager_extension.rs` drives the
public entry from outside the crate with a CPU selection extension
(`y = ±x[indices]`), a module counting kernel calls and gather/scatter AD
rules. It checks one caller execution per recording, variable output length,
grad, grad of the summed grad, JVP and VJP with nonuniform seeds, reordered and
duplicate indices, a derivative that reads the primal, a direct replay through
the module, the warmed-program reuse above with runtime-local cache stats, and
every refusal, including a later-output mismatch and a managed-memory output
from a foreign allocation domain. `src/extension/tests.rs` checks mixed
inputs, untracked inputs, `no_grad` and trace capture against the recorded
trace.
