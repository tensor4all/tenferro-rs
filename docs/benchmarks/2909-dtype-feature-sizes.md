# Binary size of the `dtype-*` / family features (#2909, #2766 item 2 phase 1)

Probe: `scripts/size-probe` (a `cdylib` that runs the #2764 SDP-like mix (cholesky, triangular
solve, eigh, svd, solve, GEMM, plus engine `add`/`exp`/`dot_general`/`reduce_sum`) through
`&mut dyn Engine`, or with `cholesky-only` a single `cholesky`). The vtable pins every kernel the
build contains.

- Host: evo2 worker slot, AMD Ryzen AI MAX+ 395, Linux x86_64 (ELF). The numbers are `.text` from
  `size` (the ELF counterpart of Mach-O `__text`), not the M2 numbers of the design note.
- Toolchain: rustc 1.100.0. `RUSTFLAGS` / `CARGO_ENCODED_RUSTFLAGS` unset, no `-C target-cpu`.
- Library code: `5369a8bebdba` (branch `feat/2909-dtype-features`); *before* = `8f4f0e0044c6`
  (`origin/main`, no features) with the same probe source and a probe manifest without features.
- Profiles: stock `release` (no LTO), and `release` with `lto = "fat"`.
- Reproduce: `cargo build --release --manifest-path scripts/size-probe/Cargo.toml
  --no-default-features --features linalg,dtype-f64,dtype-c64` and `size` on the `.so`.

`.text` in bytes (MB = 10^6):

| Probe | Build | no LTO | fat LTO |
|---|---|---:|---:|
| SDP-like mix | before (`origin/main`) | 47.13 | 37.70 |
| SDP-like mix | after, `full` (default) | 46.64 | 36.77 |
| SDP-like mix | after, `dtype-f64,dtype-c64` | 26.33 | 20.43 |
| SDP-like mix | after, `dtype-f64` | 20.72 | 13.77 |
| cholesky | before (`origin/main`) | 44.66 | 35.05 |
| cholesky | after, `full` (default) | 44.22 | 34.29 |
| cholesky | after, `dtype-f64` | 19.88 | 12.96 |

The default build is unchanged in behaviour and about 1% smaller (the always-compiled dispatch
arms are the same; the difference is the layout of the new gated tables). The f64/c64-only
SDP-like build is 44% smaller without LTO and 46% smaller with fat LTO.

What stays: the buffer pool keeps a slot for every dtype (storage, not a kernel), and
`tenferro-fft` / `tenferro-einsum` forward the features but gate none of their own code in this
phase. The strided crates (`strided-basic`, `strided-kernel`, `strided-fused`) are phase 2 (#2766 F5).
The nightly `scripts/ci/check_dtype_symbols.py --control` asserts that the f64/c64-only probe has
no `<f32>` / `Complex<f32>` tenferro symbol, and that the `full` build has some (2037 here).

`--strided` extends the nightly scan to `strided_(basic|kernel|fused|perm|nn)` and `tcontract_*`
(tenferro-rs#2910). It prints two counts for the f64/c64-only probe: every f32 / `Complex<f32>`
symbol that names an item of those crates (noisy, because it includes std / alloc / threadteam
generics instantiated on those types) and the "owned" subset whose demangled path starts in one of
them. Only the owned count is gated; `--control` also requires the `full` build to have some, so a
symbol-mangling change cannot make the scan vacuous.

Owned count over the stack:

| Build | strided / tcontract-kernel | owned | total | Host |
|---|---|---|---:|---|
| `f3e0c430baee` | 0.18.0 / 0.17.0 | not zero: `strided_basic::block`, `raw_ops`, `map_view`, `tcontract_kernel::select` | 304 | evo2, Linux x86_64 |
| #3069 | 0.18.0 / 0.18.0 | 3 (all `tcontract_kernel::select::registry`) | 33 | Apple M1 |
| with tcontract-rs#255 patched in | 0.18.0 / unreleased | 0 | 5 | Apple M1 |
| `52861eea99e5` + this change | 0.18.0 / 0.18.1 | **0** | 5 | mac-w9, macOS arm64, rustc 1.100.0 |
| `52861eea99e5` + this change | 0.18.0 / 0.18.1 | **0** | 6 | minisforum, Linux x86_64, rustc 1.100.0 |

The remaining symbols are std / alloc generics over tcontract types (for example
`Vec<&KernelFamily<f32>>::from_iter`), not kernels of a dtype this build excludes. On the same run
the tenferro f64/c64-only probe counted 0 of its own f32 symbols (`52861eea9` alone had 14, all
`tenferro_cpu::random` arms that #3205 left ungated), and the `full` control build had 2019
tenferro and 10344 strided/tcontract f32 symbols, 4587 of them owned. Nothing from `strided-*`
remains in either count. `strided-*` 0.19.0 is published with the same per-dtype feature set but is
not adopted here: every current `cpueinsum` 0.20 / `tcontract` 0.22 / `tlinalg` 0.16 release requires
`strided-view ^0.18.0`, so adding 0.19 puts two strided identities in the graph, and the gating this
check tests is already complete at 0.18.0.

### Phase 2 probe sizes on macOS arm64 (#2910)

- Host: mac-w9, macOS arm64 (Darwin 25.6.0, Apple arm64), rustc 1.100.0.
- Profile: stock `release`, no LTO, `RUSTFLAGS` / `CARGO_ENCODED_RUSTFLAGS` unset, `CARGO_BUILD_JOBS=4`.
- Probe: `scripts/size-probe`, config `--no-default-features --features linalg,dtype-f64,dtype-c64`
  (and `linalg,full` for the control). Size is Mach-O `__text` from `size -m`; MB = 10^6 bytes.
- *Before* = `52861eea99e5` (`origin/main`); *after* = `023ddd4d5b48` (the C32-test commit; the
  library code is unchanged by that test). Both resolve the same published stack (`strided-*`
  0.18.0, `tcontract-kernel` 0.18.1).
- The reduced-probe counts are `scripts/ci/check_dtype_symbols.py --control --strided`:
  before had 14 f32 / `Complex<f32>` tenferro symbols (all `tenferro_cpu::random`) and 5
  strided/tcontract symbols, 0 owned; after has 0 tenferro symbols and 5 strided/tcontract symbols,
  0 owned. The after `full` control reports 2019 tenferro and 10344 strided/tcontract f32 symbols
  (4587 owned).

| Probe | Build | `__text` bytes | `__text` MB | tenferro f32 symbols in reduced probe | strided/tcontract f32 (owned) |
|---|---|---:|---:|---:|---:|
| SDP-like mix | before `52861eea99e5` | 9,648,104 | 9.65 | 14 | 5 (0) |
| SDP-like mix | after `023ddd4d5b48` | 9,664,616 | 9.66 | 0 | 5 (0) |
| SDP-like mix, `full` | before `52861eea99e5` | 26,189,864 | 26.19 | - | - |
| SDP-like mix, `full` | after `023ddd4d5b48` | 26,189,544 | 26.19 | - | - |

The 14 tenferro f32 symbols disappear from the reduced probe; the `__text` difference (+16,512 B
reduced, -320 B full) is linker/codegen noise because the strided/tcontract dtype gating was
already in the published crates adopted at `52861eea99e5`, and this branch only adds the scan,
the random-arm gating and this record.

### Phase 2 probe sizes on Linux x86_64 (#2910)

- Host: minisforum worker slot, Intel Core i9-13900HX, Linux x86_64 (ELF), rustc 1.100.0.
- Profile: stock `release`, no LTO, `RUSTFLAGS` / `CARGO_ENCODED_RUSTFLAGS` unset, `CARGO_BUILD_JOBS=4`.
- Probe: `scripts/size-probe`, config `--no-default-features --features linalg,dtype-f64,dtype-c64`
  (and `linalg,full` for the control). Size is the `text` column from `size` on the `.so`
  (`size <library>`); MB = 10^6 bytes.
- *Before* = `52861eea99e5` (`origin/main`); *after* = `023ddd4d5b48`. Both resolve the same
  published stack (`strided-*` 0.18.0, `tcontract-kernel` 0.18.1).

| Probe | Host | rustc | Build | `text` bytes | `text` MB | tenferro f32 symbols in reduced probe | strided/tcontract f32 (owned) |
|---|---|---|---:|---:|---:|---:|---:|
| SDP-like mix | minisforum, Linux x86_64 | 1.100.0 | before `52861eea99e5` | 19,239,120 | 19.24 | 14 | 6 (0) |
| SDP-like mix | minisforum, Linux x86_64 | 1.100.0 | after `023ddd4d5b48` | 19,220,372 | 19.22 | 0 | 6 (0) |
| SDP-like mix, `full` | minisforum, Linux x86_64 | 1.100.0 | before `52861eea99e5` | 48,661,936 | 48.66 | - | - |
| SDP-like mix, `full` | minisforum, Linux x86_64 | 1.100.0 | after `023ddd4d5b48` | 48,661,864 | 48.66 | - | - |

The 14 tenferro f32 symbols disappear from the reduced probe; the small `text` difference
(-18,748 B reduced, -72 B full) is linker/codegen noise for the same reason as on macOS. On this
Linux host the nightly-equivalent gate passes:

```
python3 scripts/ci/check_dtype_symbols.py --control --strided
strided/tcontract: 6 f32 / Complex<f32> symbols naming a strided-* / tcontract-* item in the f64/c64-only probe (reported), 0 owned by those crates (must be 0)
PASS: no f32 / Complex<f32> tenferro symbols in the f64/c64-only probe
control: 2539 f32 tenferro symbols in the `full` build
control: 13331 f32 strided-* / tcontract-* symbols in the `full` build, 4685 owned
```

The reduced set still has no owned strided/tcontract symbols; the 6 reported are std / alloc
generics (`Once::call_once_force`, `Vec<...>::from_iter`, `RawVec<...>::grow_one`).
