# Stack dependency versions at release time

Snapshot of `91874a5b4` on 2026-12-17. The table covers the external packages
in `Cargo.lock` tracked by the [release stack checker](../../scripts/check-stack-versions.py).
“Latest” means the latest stable version reported by crates.io. A dash in the
manifest column means the package is transitive, with no root workspace requirement.

| Crate | `Cargo.toml` | `Cargo.lock` | Latest | Release-time lag |
| --- | --- | --- | --- | --- |
| `colmat` (as `faer`) | `0.36.0` | `0.36.0` | `0.36.0` | None |
| `colmat-traits` | — | `0.26.0` | `0.26.0` | None |
| `computegraph` | `0.1.0` | `0.1.0` | `0.1.0` | None |
| `cpueinsum` | `0.20.0` | `0.20.0` | `0.20.0` | None |
| `hostbuf` | `0.1.1` | `0.1.1` | `0.1.1` | None; public re-export as `tenferro_tensor::HostBuffer`, so a breaking 0.2 release needs a tenferro minor bump (#3204) |
| `strided-basic` | `0.18.0` | `0.18.0` | `0.19.0` | CPU stack migration below |
| `strided-fused` | `0.18.0` | `0.18.0` | `0.19.0` | CPU stack migration below |
| `strided-kernel` | `0.18.0` | `0.18.0` | `0.19.0` | CPU stack migration below |
| `strided-nn` | `0.18.0` | `0.18.0` | `0.19.0` | CPU stack migration below |
| `strided-perm` | `0.18.0` | `0.18.0` | `0.19.0` | CPU stack migration below |
| `strided-traits` | `0.18.0` | `0.18.0` | `0.19.0` | CPU stack migration below |
| `strided-view` | `0.18.0` | `0.18.0` | `0.19.0` | CPU stack migration below |
| `t4a-cost` | — | `0.1.0` | `0.1.0` | None |
| `t4a-cuda-kernels` | `=0.5.1` | `0.5.1` | `0.5.1` | None; the old unpublished `0.5.0` pin was tracked separately in #2973 |
| `t4a-cuda-runtime` | `=0.1.2` | `0.1.2` | `0.1.2` | None |
| `t4a-desc` | — | `0.1.0` | `0.1.0` | None |
| `t4a-gemm` | — | `0.20.1` | `0.21.0` | `colmat` requires `^0.20.1` |
| `t4a-gemm-c32` | — | `0.20.1` | `0.21.0` | Stays on the `t4a-gemm` 0.20 series |
| `t4a-gemm-c64` | — | `0.20.1` | `0.21.0` | Stays on the `t4a-gemm` 0.20 series |
| `t4a-gemm-common` | — | `0.20.4` | `0.21.0` | Stays on the `t4a-gemm` 0.20 series |
| `t4a-gemm-f16` | — | `0.20.1` | `0.21.0` | Stays on the `t4a-gemm` 0.20 series |
| `t4a-gemm-f32` | — | `0.20.1` | `0.21.0` | Stays on the `t4a-gemm` 0.20 series |
| `t4a-gemm-f64` | — | `0.20.1` | `0.21.0` | Stays on the `t4a-gemm` 0.20 series |
| `t4a-metal-runtime` | `=0.1.2` | `0.1.2` | `0.1.2` | None |
| `t4a-metal-sys` | — | `0.1.0` | `0.1.0` | None |
| `t4a-private-gemm-x86` | — | `0.1.33` | `0.1.34` | Lockfile patch lag; `colmat` allows `^0.1.30`. No hold documented. |
| `tcontract` | — | `0.22.0` | `0.22.0` | None |
| `tcontract-exec` | `0.17.0` | `0.17.0` | `0.17.0` | None |
| `tcontract-kernel` | — | `0.18.1` | `0.18.1` | None |
| `threadteam` | `0.6.0` | `0.6.1` | `0.7.1` | CPU stack migration below |
| `tidu` | `0.3.0` | `0.3.0` | `0.3.0` | None |
| `tlinalg` | `0.16.0` | `0.16.0` | `0.16.0` | None |
| `tlinalg-gpu` | `=0.1.1` | `0.1.1` | `0.1.1` | None |

The CPU stack holds `threadteam` and `strided-*` back to keep a single
`threadteam::Exec` type across crate boundaries. Published `colmat`, `tcontract`,
`tcontract-exec`, and `tlinalg` still require `threadteam` 0.6; `cpueinsum`
uses that line through `tcontract` and `tcontract-exec`. The `strided-basic`
and `strided-perm` 0.19 releases require `threadteam` 0.7.1 or a compatible
patch. The workspace can move these requirements together once compatible CPU
consumer releases are available. See the
[release exceptions](../../scripts/stack-version-exceptions.toml) for the CPU
and GEMM holds. Unexpected version lag (including patch lag such as
`t4a-private-gemm-x86`) is a hard release failure: the checker exits 1 with
`FAIL stack-version: stack-lag <crate> lock=X latest=Y NOT excepted`
(`scripts/check-stack-versions.py:171-175`). Only lag listed in
`scripts/stack-version-exceptions.toml` is reported as a warning.
