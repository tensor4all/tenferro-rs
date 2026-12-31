# Kani trial for half-open byte ranges (#3482 part 3)

## Decisions
- Keep the Kani harness in `crates/tenferro-tensor/src/storage/kani_span.rs`
  behind `cfg(kani)`, exercising the shipped `ByteRange::checked_end` and
  `ByteRange::overlaps` directly. No production extraction or runtime change
  was needed.
- Compare against an independent `u128` reference over symbolic `usize`
  offsets and lengths (full target width), including overflow precedence over
  the empty shortcut, symmetry for representable ends, equivalence to a
  positive intersection length, and disjointness for empty and touching
  ranges.
- No recurring Kani CI job is added. The harness is optional and isolated; the
  existing unit tests in `storage/tests/span_validation.rs` remain the
  regression gate.

## Verification conclusions and constraints
- Toolchain: Kani 0.69.0 standalone (`kani-driver`, bundled CBMC 6.11.0) with
  its matching `beta-2026-12-22` toolchain (rustc 1.102.0-beta.1); target
  `x86_64-unknown-linux-gnu`.
- Command: `cargo kani -p tenferro-tensor --harness kani_span` from the
  repository root.
- Result: all three harnesses verified, 0 failures. On a cold Kani target
  directory the command took 14.29 s wall time (0.70 s + 1.98 s + 0.84 s of
  solver verification time for the three harnesses). A warm re-run takes about
  4 s wall time.
- Mutation check: changing `other.byte_offset < self_end` to `<=` in
  `ByteRange::overlaps` makes `overlaps_matches_u128_reference_across_full_width`
  fail (`overlaps == positive_intersection` and symmetry assertions), so the
  harness detects a strict-to-inclusive comparison mutation.
- Setup cost: the standalone Kani 0.69.0 release tarball is about 148 MB plus
  the matching Rust beta toolchain; no system packages or repository build
  configuration changes were required.
- Limitations: only the 64-bit `x86_64-unknown-linux-gnu` target and this
  private `ByteRange` arithmetic are covered. The harness does not establish
  pointer provenance, span/root ownership, alignment, or kernel safety. Kani's
  beta toolchain is separate from the repository's stable/MSRV toolchains.
- Decision rationale: Kani adds exhaustive full-width coverage and caught the
  comparison mutant, but the arithmetic is small and already covered by
  focused unit tests; a recurring CI lane would add another pinned toolchain
  and maintenance burden without enough additional signal over those tests.
