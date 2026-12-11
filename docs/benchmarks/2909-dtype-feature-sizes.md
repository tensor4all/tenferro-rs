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

`--strided` also scans `strided_(basic|kernel|fused|perm|nn)` and `tcontract_*` (tenferro-rs#2910).
It prints every f32 symbol that names one of those crates' items (std / alloc generics included,
reported only) and the subset owned by those crates, which must be zero. With `--control` the
`full` build must have some owned ones, so the scan cannot pass vacuously. The nightly lane runs
`--control --strided`.

History of the f64/c64-only probe, stock release, no LTO:

| Stack | Host | Total | Owned |
|---|---|---:|---:|
| tcontract 0.19 / tcontract-kernel 0.17 (`f3e0c430baee`) | minisforum, Linux x86_64 | 304 | 14 |
| tcontract 0.21 / tcontract-kernel 0.18 (`396ff108f`) | Apple M1, macOS | 33 | 3 |
| the same with tcontract-rs#255 patched in | Apple M1, macOS | 5 | 0 |

The three remaining owned symbols on tcontract-kernel 0.18.0 are `Registry::select`'s ungated
not-found path (`list_kernels::<f32>` / `::<Complex<f32>>`, tcontract-rs#254). The five left after
the fix are std / alloc generics over tcontract-kernel's f32 registration statics. The macOS rows are
`nm` counts only; the Linux `.text` rows above have not been re-measured on this stack.
