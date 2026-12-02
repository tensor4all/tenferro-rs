# Fusing `Subtract` in CPU elementwise regions (#2757)

## Decisions

- `ElementwiseFusionOp` gained `Subtract`, mapped to
  `strided_fused::FusedOp::Subtract`, so a chain written with `-` plans the same
  single region as the same chain written with `+`. Before, the missing variant
  was the only reason such a chain ran instruction by instruction.
- No `strided-rs` change: `strided-fused 0.17.0` already carries
  `FusedOp::Subtract` with the scalar type's own `-` semantics, so the fused
  route is bit-identical to the unfused binary kernel, including which NaN
  payload propagates and the sign of a zero difference. A `Negate` + `Add`
  rewrite was rejected for exactly that reason.
- The fusion floor and the dtype/op selection are unchanged; the other `#2757`
  items (single dtype per region, `Compare`/`Select`/`Convert` outside regions,
  permuted input views) stay open.

## Verification conclusions and constraints

- The region is selected, not merely executable: the chain reports one planned
  region over its four instructions and one fused execution per run for F64, and
  the region output is bit-identical to the same expression evaluated
  elementwise, zeros and signed zeros included.
- F32/F64 stay the only selected dtypes; a Bool region containing `Subtract` is
  declined like every other unordered Bool region.
- With `-` fused, the `-` chain and the `+` chain measure the same cost per
  element at every recorded size, so the change removes a cost difference
  between two spellings of one expression rather than adding a new selection
  policy. The crossover between the fused replay and the per-instruction path is
  decided by working-set size, not by the op: the replay only wins once the
  operands no longer fit in cache, which is why the recorded rows start at a
  working set several times the last-level cache. Shrinking or widening the
  selection floor from that crossover is left to the existing fused-selection
  policy work, not to this change.
- Evidence: `crates/tenferro-runtime/benches/elementwise_fusion.rs`,
  `runtime_elementwise_chain/f64/subtract_vs_add`, a matched `-`/`+` pair over
  the same five-op chain. The committed rows are the ones `cargo bench` prints;
  local medians are in the PR description.
