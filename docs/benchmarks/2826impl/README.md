# #2826 implementation measurements

Host: AMD Ryzen AI 9 HX 470 (24 logical CPUs), release build,
`env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS cargo test -p tenferro-ad --release --lib lookup_cost -- --ignored --nocapture`.
Harness: `lookup_cost_report` in `crates/tenferro-ad/src/eager/tests/variants.rs`
(200-node `sin` chain + `reduce_sum`; 3 rounds). Run sequentially on an otherwise idle host.

- `base_origin_main_625e70f5.txt`: the same test function appended to a clean `origin/main` checkout.
- `snapshot_table.txt`: this change.
- `snapshot_table_component_timers.txt` + `component_timers.patch.txt`: a throwaway timer patch
  (NOT part of the change; apply with `git apply --ignore-whitespace`; each timer adds ~20-30 ns) around `run_prepared_on`, the memo lookup,
  and the plan phase (snapshot + key build + probes + publish). Per-thread lines, 8-thread rows average 24 lines.
- "8 threads, one shared runtime (b)" = eight concurrent backwards on ONE runtime, the configuration #2820
  measured. It is not one backward on an 8-thread pool (case (a)), which this change does not touch.
