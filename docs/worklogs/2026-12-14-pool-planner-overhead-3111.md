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

## Verification conclusions and constraints

- Pending the paired run.
