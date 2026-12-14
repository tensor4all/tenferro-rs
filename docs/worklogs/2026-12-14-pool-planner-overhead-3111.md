# CPU pool and einsum planning overhead (#3111)

## Decisions

- **Need gate, buffer pool: negative.** A one-thread Complex64 MPS sweep
  (`crates/tenferro-linalg/examples/mps_sweep_probe.rs`, 16 sites, d = 2, a
  rank 3 x rank 3 -> rank 4 contraction, thin SVD, truncation and QR per bond)
  makes 210 pool checkouts and 210 recycles per sweep, every checkout a hit.
  Counted with temporary counters around `take_best_fit` and the recycle
  insertion, the `BTreeMap` search and insertion take 1.9 % of the sweep at
  chi = 4, 1.6 % at 8, 0.85 % at 16, 0.25 % at 32 and 0.09 % at 64 (inclusive
  of the timer reads, so an upper bound). Even removing that cost entirely
  would not meet the gate below, so the pool is left unchanged.
- **Need gate, planning: positive, and not where the issue placed it.** The
  sweep's 15 three-operand environment einsums re-plan on every call (the
  concrete one-shot path builds a `ConcreteEinsumPlan` each time;
  `ConcreteEinsumPlan` is the reuse API, so adding a cache there is out of
  this issue's scope). One plan of `"ab,adc,bde->ce"` costs about 11 µs:
  about 3.3 µs greedy pair search, 6.2 µs `compile_step_plans` for the two
  steps, 0.4 µs size dictionary, the rest tree assembly. Planning is 27.6 % of
  the sweep at chi = 4, 21.3 % at 8, 10.9 % at 16, 2.9 % at 32, 1.0 % at 64;
  the greedy search alone is 8.1 / 6.3 / 3.2 / 0.9 / 0.3 %.
- **Candidate (declared before it was measured).** Planning keys every map and
  set by a `u32` label, through `std`'s SipHash. The candidate replaces the
  hasher of those label-keyed maps and sets in `tenferro-einsum`'s planning
  (`planning/{tree,plan,classify,strict_binary}.rs`, `util.rs`) with an
  in-crate multiplicative hasher for `u32` keys. No dependency, no public API
  change; containers, algorithms and tie-breaking rules stay as they are.

## Predeclared protocol

- Baseline: `origin/main` at 094f1b9bf. Candidate: the baseline plus the
  hasher change only; the probe example is identical in both.
- Build: `cargo build --release -p tenferro-linalg --example mps_sweep_probe`
  with `RUSTFLAGS`/`CARGO_ENCODED_RUSTFLAGS` unset, default release profile.
- Host: Apple M1 (4 performance + 4 efficiency cores), macOS 26.1. macOS has
  no core pinning; the engine runs one thread (`Pool::builder().threads(1)`,
  asserted).
- Cases: end to end `mps_sweep_probe <chi> <sweeps>` for chi = 4, 8, 16
  (400 sweeps), 32, 64 (60 sweeps); planning only
  `mps_sweep_probe <chi> 200000 plan` for chi = 8.
- Repetition: 11 rounds; each round runs every case once for the baseline and
  once for the candidate, alternating which goes first. Every case and round
  is kept.
- Statistic: per case, the median over rounds of candidate / baseline time.
- Primary gate: end-to-end chi = 8 median ratio <= 0.97.
- Non-regression: no end-to-end case with a median ratio above 1.02.
- Correctness: `tenferro-einsum` tests pass, including chosen paths and
  deterministic ties, and the probe's `check` value is identical.
- Noise gate: one baseline/baseline (A/A) run under the same protocol before
  the paired run. If its chi = 8 median ratio is outside 0.99–1.01, the
  experiment is `INCONCLUSIVE`. The one-minute load average at the start of
  each run is recorded.

## Result

- **Valid.** The A/A noise run gave a chi = 8 median ratio of 0.997 (inside
  0.99–1.01); its other cases were 0.991–1.007. The one-minute load average
  fell from 21 to 7 during the A/A run and from 6.3 to 4.0 during the paired
  run.
- **Primary gate passed.** End-to-end chi = 8 median candidate/baseline ratio:
  0.930 (11 rounds, range 0.924–0.956), against the predeclared <= 0.97.
- **Non-regression passed.** End-to-end medians: chi = 4 0.919, 16 0.967,
  32 0.993, 64 1.003; none above 1.02. The gain fades with chi because planning
  is a per-call cost while contraction, SVD and QR grow with chi.
- **Planning alone:** 0.714 (about 12.0 µs to 8.6 µs per plan of
  `"ab,adc,bde->ce"`).
- **Correctness:** the probe's `check` value and chosen path are identical in
  every round. `tenferro-einsum` tests pass; new tests pin that a relabelling
  with sparse values (up to `u32::MAX`, a hyperedge, a repeated and a summed
  label) gives the same path and step labels, and that planning twice agrees.
  Every loop over a label map or set only adds or removes counts or inserts,
  so iteration order cannot reach the result.

## Verification conclusions and constraints

- Promoted: the predeclared primary and non-regression gates and the
  correctness checks passed.
- The buffer pool is unchanged: its search and insertion are at most 1.9 % of
  the sweep at chi = 4 and below 1 % from chi = 16, below the gate even if
  removed entirely. No pool tests changed.
- The remaining planning cost is mostly `compile_step_plans` (small `Vec`
  allocations per step) and the fact that the one-shot concrete einsum plans
  on every call. Callers that repeat a contraction can hold a
  `ConcreteEinsumPlan`; a plan cache on the one-shot path would be a cache
  ownership decision outside this issue.
- One host only (Apple M1, macOS, no core pinning, a shared machine whose
  load is recorded above); no x86 or Linux run. The per-round raw numbers are
  in the PR description.
