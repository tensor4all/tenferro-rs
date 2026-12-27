# Public API grammar (#2552)

**[Open the illustrated proposal →](./api-grammar/proposal.html)** (Japanese, one page)

**[Implementation instructions →](./api-grammar/implementation.md)** (Japanese): what to build and delete, in which order, and the definition of done.

The proposal for one call grammar across the whole public API
([#2552](https://github.com/tensor4all/tenferro-rs/issues/2552)), drawn for human readers:
the grammar strip, before/after examples for each layer, the seven rules and the mechanism
that holds each one, the trait matrix (31 → 12), the migration steps, and the decisions.

It reflects the decisions on the issue up to 2026-11-10, including the withdrawal of the
materialization policy and the decision not to require a public copy counter. The normative
rules for layout adaptation are R3 and R8 in
[api-consolidation-policy.md](./api-consolidation-policy.md); where the two differ, the
policy document and the issue thread win.

```text
recv.op(exec)
recv.op_with(operands…, &opts, exec)
recv.op_into(operands…, &opts, exec, dest)

session.op(&x, operands…)          // eager
traced.op_with(operands…, &opts)   // traced, then prepare → run
```

## Eager operations that need an engine take the session as receiver (#2602)

The eager spelling `session.op(&x, operands…)` covers every eager operation that
needs an engine, not only the forward operations of the registries:

- **AD.** `s.grad(&output, &wrt)`, `s.vjp(&output, &wrt, &cotangent)`,
  `s.jvp(&output, &wrt, &tangent)`, their `_optional` forms, `s.backward(&loss)`
  and `s.backward_with(&loss, &seed)`.
- **Value extraction.** `s.duplicate_value(&x)` (the one owned-copy spelling) and
  `s.detach(&x)`. A value moves between runtimes as an owned copy:
  `duplicate_value` in the source session, `constant_from` in the target
  session.
- **Leaf construction.** `s.constant_from(t)`, `s.constant_from_host(t)` and
  `s.variable_from(t)` read the input through the engine, so device-resident and
  strided inputs become leaves without a host round trip.

The engine enters once, through `EagerRuntime::with_eager_session(&mut engine,
|s| ..)`, and the session checks every eager operand and seed against its
runtime (`ContextMismatch`) before anything is materialized or a gradient slot
is written. Apart from that entry, no `EagerTensor`, `EagerRuntime` or eager
extension method takes an engine.

Operations that need no engine stay on the handle or the runtime: `x.grad()`
(slot lookup), `x.clear_grad()`, `x.into_value()` (consuming extraction without a
copy), `shape`/`dtype`, `no_grad`, cache controls, and the engine-free import of
an owned host tensor, `EagerRuntime::{constant_from, variable_from}`, which
rejects device and view inputs and points to the session constructors.

**Engine type.** The public eager boundary uses `&mut dyn ExecutionEngine`:
`with_eager_session` takes it and `EagerSession::engine()` lends it. AD needs
the runtime target and program preparation of `ExecutionEngine`, and
`ExecutionEngine: Engine`, so the lent engine also runs every concrete tensor
operation. There is one accessor; `backend_session()` is removed.

**Exceptions** are rows of the `eager_ad` registry
(`crates/tenferro-ad/src/api/registry.rs`): E11 (`_optional` result
forms and the seeded `backward_with`, whose seed is an operand rather than
options), E12 (engine-free values and the stored-gradient copy
`GradientValue::to_tensor(exec)`, which carries no eager-runtime identity and
follows the concrete grammar) and E13 (the session boundary, the `engine()`
accessor and the extension-authoring `apply_eager`).

**Enforcement.** The rows of the `eager_ad` `api_ops!` registry declare their
compiled signature (`signature eager: "..."`).
`scripts/check-api-registry-conformance.py` checks the compiled surface of the
default and CUDA profiles against them: a declared signature must exist, an
eager AD/value/leaf/accessor name on an eager receiver must be declared, and an
engine type on an eager item (parameter, generic bound, `where` clause or
concrete engine) must be a declared or exact-signature exception. The
exceptions of this scope list exact signatures, so an excepted name cannot come
back with an engine argument. CI runs the check, together with the trybuild
compile contracts, inside a job the required `CI gate (PR workspace tests)`
depends on: `scripts/api-snapshot.sh` compiles the surface from the PR's
merge commit into a temporary directory (#2663) and the check runs on that
generated surface; no snapshot files are committed. Regenerating the surface
does not make an undeclared spelling pass.

**Retired entries.** An exception row with `status: retired` is a tombstone,
not an allowance (#2685): it records a symbol the public surface must no longer
carry, such as the removed `with_exec` linalg functions (E08 in
`crates/tenferro-linalg/src/api/registry.rs`) or the `TraceContextEinsumExt`
methods (E07 in `crates/tenferro-einsum/src/api/registry.rs`). The same check
fails when a retired symbol reappears in any compiled profile, naming the
symbol, the profile and the registry entry. A retired trait or type method is
matched with its owner, so a legitimate same-named method on another trait is
unaffected; a retired free function is matched by crate and name, so moving it
to another module or re-exporting it under a new path does not evade the check.
`scripts/test-check-api-registry-conformance.py` reintroduces both shapes as
negative fixtures.

**Destination API conformance (#3371).** `scripts/check-api-registry-conformance.py`
also closes the loop between `destination_policy;` registries, the generated
reference page (`docs/spec/generated/api-ops.md`), and the compiled concrete,
traced, and eager surfaces across every compiled profile:

- **Classification (rule 6).** Every operation in a `destination_policy;`
  registry must declare `target_into` using only `overwrite`, `accumulate`, or
  `scaled`; every declared `into:` mode must belong to `target_into`; an empty
  `target_into: []` requires a non-blank `into_rationale`; and any unresolved
  target (planned modes not yet in `into:`) requires a non-blank
  `into_rationale` naming a linked issue (`#<issue>`) and the explicit remaining
  scope. Registries that omit `destination_policy;` (including external
  `api_ops!` consumers) remain source-compatible.
- **Compiled concrete destination methods (rule 7).** For every generating
  layer that accepts a destination (`dest:`, i.e. `CoreOps` and `LinalgOps`),
  every op declaring non-empty `into:` must compile a
  `<Trait>::<op>_into(...) -> Result<()>` method taking `Dest<...>` in every
  profile of its crate, and no unadvertised `<Trait>::*_into` method may be
  compiled onto that trait.
- **No accidental eager or traced mutation (rule 8).** Public functions taking
  `&mut TracedTensor` or `&mut EagerTensor`, `&mut self` methods on
  `TracedTensor` or `EagerTensor`, and `*_into`, `*_in_place`, or `Dest<...>`
  methods on traced receivers/traits or eager receivers/traits fail unless
  explicitly declared (an exact signature/exception, or the six explicitly
  documented #2701 untracked `EagerSession::*_into` caller-`TensorWrite`
  entries).
- **Generated reference agreement (rule 9).** When `docs/spec/generated/api-ops.md`
  is present, each `destination_policy;` family's summary `Suffixes` column and
  `### Destination policy` matrix must match the registries.
- **Unresolved target reporting.** `--destination-report` prints implemented
  versus planned `target_into` counts, names each unresolved target's linked
  blocker and remaining scope, and flags unresolved targets so `#3349` stays
  open while agreed implementations remain, keeping target declarations
  explicitly distinct from per-backend execution evidence; `--fail-on-unresolved-targets`
  turns remaining planned modes into a non-zero exit. The `ci-config` lane runs
  the checker and its fixture suite; the `api-surface` lane runs the same
  checker on compiled snapshots and publishes the destination report.

`scripts/test-check-api-registry-conformance.py` carries device-independent
negative fixtures for an advertised mode without a compiled method, wrong
`_into` signatures, unadvertised compiled `_into` methods, accidental eager or
traced mutation, unclassified operations, stale generated docs, and external
`api_ops!` source compatibility.

**New public names (#3017).** The checks above cover the eager scope and the
tombstones; the grammar of every other public name was protected only by
`api_ops!` generating it. On a pull request the `api-surface` job therefore
also compiles the merge-base surface and runs
`scripts/check-api-added-names.py` on the two surfaces, and the step fails the
job. The merge base compiles this revision's profile list against its own
manifests, so a profile for a crate or feature only the pull request adds is
skipped there (`API_SNAPSHOT_TOLERATE_MISSING=1`) instead of failing the job;
a profile the merge base does have is still compiled, and its build errors
still fail. A public function that the head adds to a user-facing crate (the crates
listed in `docs/architecture/tenferro-crates.md`; "added" means its crate,
owner type or trait and name are absent from the base, so a moved module path
or a changed signature of an existing name is not new, and methods of
`impl Trait for Type` are named by the trait) passes only when it is

1. generated by an `api_ops!` registry of the head (`op`, `op_with` when the op
   has options, `op_into` when it has `into` modes, on a layer trait the op
   lists) or a declared `signature` row;
2. a symbol of a retained exception row of the head, named down to the
   function (`crate::Owner::name`, a free `crate::name`, or an exact `pub fn`
   line); a row that names only a type or trait does not admit its new methods;
   or
3. a provider hook: a method of a provider trait whose name is `op` + `_read`
   [`_into` [`_accum`]] (E10).

Every admitted name that is not generated is then compared with the
merge-base vocabulary (the function names of user receivers and free
functions). Its stem maps a short synonym table (`values` -> `vals`,
`subscripts`/`notation` -> `spec`) and drops trailing `_with`, `_into` and the
retired vocabulary (`_read`, `_full`, `_typed`, `_options`, `_exec`, `_accum`,
`_checked`, `_v2`, `_spec`) and a leading `try_`; for a hook the stem is taken
from its `op`. A stem equal to an existing name (underscores ignored) that is
not the added name itself is a second spelling (`svd_full` next to `svd`,
`svd_values` next to `svdvals`); a stem within edit distance 1 (names of 4 or 5
characters) or 2 (6 or more), or with the same tokens in another order, is a
near name. A strip that leaves a stem no base profile spells is neither: the
synonym table and the retired tokens only recognize a second spelling, they do
not make one, so `try_wobble` or a new `zzzeta_values` passes and the suggested
`distinct_from` never names a symbol that does not exist. Both fail unless the
exception row declares `distinct_from: "<op>"`
(justified by the row's `reason`) or `alias_of: "<op>"`, as section 3 of
[api-consolidation-policy.md](./api-consolidation-policy.md) asks: a
duplicate is declared, not silently added. Reusing an existing name exactly
(`shape` on a new type) is not a second spelling.

A `pub use` re-export is a public name of the importing crate, so the check
reads those lines too: a profile of the head that spells `pub use
<path>::<name>` and has no such line in the base has added the name `<name>` to
that crate when the surface does not render `<name>` as an item of its own
(types, traits, aliases, consts and modules are items; a function is not, nor
is a name the user-facing crate no longer publishes through a profile). Such a
name passes only under the same rules: generated, exception symbol, hook, or a
reuse of an existing name. A trait re-exported from another crate into a
`prelude` is caught by the provider rule below even though it renders as
`pub use`, not as `pub trait`.

**Provider hooks (E10, decision (a) on #3017).** Provider traits live in a
`provider` module and leave the crate root and the prelude
(`tenferro_linalg::provider::LinalgBackend`,
`tenferro_fft::provider::FftBackend`); the same check fails when any provider
trait other than `Engine` is rendered under a `prelude`. `Engine` stays in the
preludes because it is the `exec` type of the grammar; its methods are hooks
and follow the hook grammar. tenferro-tensor's provider module is
`tenferro_tensor::backend`; its traits are still re-exported at the crate root,
and exception row E19 tracks that relocation. Existing hooks outside the
grammar (`svd_full`, `*_with_options`) are grandfathered: collapsing them into
`op_read(.., &Options)` is a possible follow-up recorded per row as
`distinct_from`, not a precondition of the gate.

No baseline file or API list is committed (#2663): the vocabulary is the
merge-base surface, compiled on the fly. `--report --surface-dir DIR` runs the
same checks over a whole surface and only prints the inventory (hooks outside
the grammar, undeclared non-registry functions, second spellings and near
names); it is the to-do list for the existing surface, not a gate.
`scripts/test-check-api-registry-conformance.py` holds the negative fixtures:
a generated spelling, an exception symbol and valid hooks pass; a hand-written
non-registry function, a hook outside the grammar, a second spelling and a near
name fail, and a near name passes once its row declares `distinct_from`.
