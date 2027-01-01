# One-route stage 3 start: frozen inventories and CI

Contract: [#3453](https://github.com/tensor4all/tenferro-rs/issues/3453),
sections 13 and 14; stage 3 child issue
[#3519](https://github.com/tensor4all/tenferro-rs/issues/3519), part O1. The
inventories are in [one-route-stage3/](../design/one-route-stage3/README.md).

## Base commits

- `redesign/one-route` head at start: `0edec2cab3abc6dd0b389f2231221c32a8b64c69`
- `main` head at start: `39797dbbe1e7f9bee944c6672a69f06e577c036b`
- Last `main` commit touching `crates/tenferro-ad`:
  `c86b7f13d505f183db97e896f4cf1eb9f6f41641`
- Last `main` commit touching `crates/tenferro-linalg/src/ad`:
  `ec5bba99d9d6d0fc5ecb98dfe62b1576753c28dd`

## What O1 changed

- Added `docs/design/one-route-stage3/`: `tests.json` (868 old AD tests in 107
  files), `oracle_support.json` (tensor-ad-oracles tree and replay/support
  manifest reference at `39797dbbe`), `benchmarks.json` (1,579 frozen
  tracked/AD rows from the stage-2 baseline) and `stage3.json` (bases, scope,
  deferred ledger and inventory digests).
- Recorded the deferred ledger in `stage3.json`: stage 4 tracing/prepare/run,
  `Map` fusion, sub-programs, callee AD and checkpoint; stage 5 GPU; stage 6
  families and bindings.
- Extended `scripts/check-one-route-inventory.py` to check the stage-3 files
  and digests, regenerate the old AD test list from `main`, verify the oracle
  and support manifest reference, and require `tenferro-route-ad` in the
  one-route host package list.
- Registered unpublished `crates/tenferro-route-ad` (library
  `tenferro_route_ad`) as a workspace member with a placeholder manifest and
  `src/lib.rs`, added it to `scripts/one-route-ci-packages.py`, and updated
  `Cargo.lock`. O2 and O3 fill the crate; O1 adds no behaviour.
- Updated `docs/design/index.md` with the stage-3 inventory entry and
  `docs/architecture/tenferro-crates.md` with the new crate table/diagram entry.
