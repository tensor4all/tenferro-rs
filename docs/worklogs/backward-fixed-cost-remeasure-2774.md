# Eager backward fixed cost: re-measurement at main (#2774)

Refs #2774 (stays open). Complements the backward baseline work log in PR
#2969; this one re-measures the issue's own reproducer at current `main`.

## Decisions

- **Measure only, no code change.** The issue's reproducer (Cargo.toml and
  `src/main.rs` verbatim from the issue body) was built with path dependencies
  on a checkout of `origin/main` = `53ac71c5c165b79820e5fad4c94d1b63c583757f`,
  not the issue's pinned `cca34f7c`. No bug or regression is fixed or claimed
  fixed here.
- **Host.** evo worker slot: AMD Ryzen AI 9 HX 470 (24 threads), Ubuntu,
  performance governor, boost off, load average below 1 at start. rustc 1.99.0,
  default release profile, `RUSTFLAGS` unset. Two runs per configuration.
  The issue was measured on an i9-9900K / macOS / rustc 1.100.0 under load
  (average 5-10), so absolute numbers are **not** comparable across the two
  hosts; compare ratios and the difference column.

## Verification conclusions and constraints

Median µs, run 1 / run 2, at `53ac71c5c165`:

| | `THREADS=1` | `THREADS=8` |
|:--|--:|--:|
| `backward`, `sum(x + c)` on `[2,2]` | 14.9 / 15.3 | 15.9 / 16.1 |
| `backward`, MLP-shaped | 576.4 / 576.6 | 226.5 / 226.2 |
| its 5 GEMMs, concrete API | 518.0 / 517.0 | 166.1 / 166.0 |
| difference (non-GEMM) | 58.3 / 59.6 | 60.5 / 60.2 |

Issue numbers (cca34f7c, other host), for reference: tiny 45.6 / 49.6 and
44.9 / 48.6; MLP 502 / 520 and 369 / 381; GEMMs 304 / 299 and 127 / 133;
difference 199 / 221 and 241 / 248.

What the numbers show:

- The non-GEMM time beyond the five GEMMs is about 60 µs at both thread
  counts, against about 200-250 µs in the issue. The tiny backward is about 15
  µs against about 45-50 µs. At 8 threads the non-GEMM part is now about a
  quarter of the MLP backward, not two thirds. Because the host differs (the GEMMs
  are about 1.7x slower here at one thread and about 1.3x slower at 8 threads),
  this is not a clean A/B. The drop is large enough (3-4x on the difference)
  that the host change alone is unlikely to explain it, but no run at
  `cca34f7c` on this host was done to separate the two.
- **What did not move:** the backward fixed cost is not zero. The tiny
  backward still costs about 15 µs and the MLP backward still sits about 60 µs
  above its GEMMs, so #2774's verification hint ("approaches the time of its
  GEMMs") is not met. The per-recorded-op cost (issue: about 4.6 µs per `exp`
  op) was **not** re-measured here, so nothing is claimed about it.
- **Prepared-derivative cache counters.** The reproducer's last line prints
  `entries 0 hits 0 misses 0` on both thread counts at this commit, whereas
  the issue reported 2 entries and about 2,200 hits. Either backward no longer
  goes through that cache at this commit or the counters no longer measure
  it; this was not investigated. The reproducer's premise ("cache hit on every
  call") therefore cannot be confirmed from its own output at `main`.
- **Forward half.** The forward loop, the matmul input copying covered by
  #2771, and the `reduce_sum` cotangent broadcast of #2773 are not isolated by
  this reproducer (it times only `backward`; `forward` is outside the timer
  and the shapes are small). They could not be measured here; no claim is made
  about them. No `sample` profile was taken, so the issue's hypothesis about
  where the remaining time goes is neither confirmed nor refuted.
- Medians of 1000 repetitions after 100 warm-up; two runs agree within about
  1% on this quiet host. Single host only.

## Verification

- Ran: the issue's reproducer unchanged (path dependencies only) with
  `cargo build --release` and `THREADS=1` / `THREADS=8` binaries, two runs
  each, on the host above, with `RUSTFLAGS` unset.
- Ran: `bash scripts/check-pr-fast.sh` (documentation-only gate), result
  reported in the PR.
- Not run: any Rust test or coverage (docs-only), a build at `cca34f7c` on
  this host, the per-op `exp` chain, a profiler, a second host.
