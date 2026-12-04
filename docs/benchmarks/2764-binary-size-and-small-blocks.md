# #2764 — binary size and small-block dispatch: the measurements that exist

This records every measurement taken for **#2764** ("Binary size (~35 MB) and small-matrix dispatch
overhead vs direct `t4a-faer`") so the numbers live in the repository and not only in issue
comments. **The probe crate and the raw `nm` tables from those two sessions were working files in a
session scratchpad and are gone**; the tables below are the record, and §4 is the recipe to
reproduce them.

Nothing here is new code. **#2766** (binary footprint), **#2769** (small `dot_general` `_into`) and
**#2770** (`_into` entries) are the issues that carry the work.

## 1. Binary size — Apple M2 at `61e0a108`

The artifact is the `__text` section of a probe `cdylib` that links the crates and exercises the
consumer's mix (cholesky, triangular solve, eigh, svd, solve, GEMM through `&mut dyn Engine`).

| build | `__text` |
|---|---:|
| stock release profile | **21.0 MB** |
| `lto = "thin"`, `codegen-units = 1` | 22.3 MB (no help) |
| **`lto = "fat"`, `codegen-units = 1`** | **7.4 MB** |

Cholesky alone: **19.5 MB → 2.5 MB** under fat LTO.

The mechanism is devirtualisation: fat LTO lets LLVM see through `&mut dyn Engine` and drop the
unused part of the vtable. The cost is build time — a one-line change in the leaf crate rebuilds in
~98 s instead of ~2 s, so it belongs in the release profile only. The same change also made
small-matrix calls **8–20 % faster**. What survives fat LTO is mostly the f32/c32 code that a
runtime-dtype tensor carries.

## 2. Binary size — Linux x86_64 at `bbe33d754`

A downstream `cdylib` linking `tenferro-cpu`, `tenferro-linalg` and `tenferro-tensor` **by path**,
`cargo build --release --features mix`, stock release profile (opt-level 3, no LTO, 16 cgu).

| profile | `.so` unstripped | `strip` | `.text` + rodata (`size`) |
|---|---:|---:|---:|
| default release | 57.2 MB | **39.0 MB** | 38.7 MB |
| `lto=fat`, `codegen-units=1` | 9.7 MB | **8.3 MB** | 8.2 MB |

The default row reproduces the issue's 39.3 MB (macOS); the fat row agrees with the 7.4 MB in
#2766. **Debug info is not the cause** — none is emitted.

### Where the bytes are (default release, `nm -S -C`, grouped by leading crate; 33.6 MB attributed)

| crate | MB | why |
|---|---:|---|
| `strided_basic` | 11.95 | dtype-erased kernels pinned by the `dyn Engine` vtable, every dtype and op |
| `pulp` | 3.14 | multiversioned SIMD dispatch (via colmat/faer) |
| `threadteam` | 2.84 | generic parallel closures instantiated per kernel |
| `fearless_simd` | 2.10 | elementwise SIMD math |
| `rayon_core` | 1.91 | pulled in under `threadteam`/colmat |
| `colmat` | 1.86 | the linalg the probe actually uses |
| `tenferro_cpu` | 1.50 | Engine impls, cast table |
| `tcontract_kernel` + `tcontract` | 1.35 | kernel selection |
| `tenferro_tensor` / `internal_cpu_kernels` / `strided_fused` / rest | ~3 | |

Under fat LTO the same probe is: **colmat 1.70, tlinalg 0.33, pulp 0.32, threadteam 0.31,
strided_basic 0.19** — almost all of `strided_basic`, `tcontract_*` and the dispatch machinery
disappears.

### Cost by dtype (attributed from symbol names, so entries overlap and are upper bounds)

| dtype | default (MB) | fat LTO (MB) |
|---|---:|---:|
| f64 | 12.6 | 2.1 |
| f32 | 11.8 | 2.1 |
| c32 | 5.8 | 1.0 |
| c64 | 5.8 | 1.0 |
| int types | 6.3 | 0.1 |
| bool | 2.4 | 0.03 |

**f32+c32 carries about as much as f64+c64.** Combined with #2766's gating experiment
(21.0 → 14.8 MB no-LTO, 7.4 → 5.3 MB fat), dtype features are the second lever.

## 3. Small-matrix dispatch — Apple M2 at `61e0a108`

On 4×4 f64:

| call | time |
|---|---:|
| `tenferro` `dot_general_read_into` | **~750 ns** |
| libtorch C++ `at::mm_out` | **182 ns** |
| `tenferro` prepared tcontract plan | **~85 ns** |

Static and `dyn` calls, and `_into` and allocating calls, cost the same — so the overhead is
structural, not dispatch: **688-byte view values built and moved, validation done three times, and
the plan-cache keys and locks**. A prototype that removes those reaches **~250 ns** through the
unchanged public API; the analysis and plan are in **#2769**, and
`tensor4all/tenferro-benchmark#548` adds a libtorch C++ latency reference so the gap stays tracked.

**Cholesky is the exception**: tenferro ~530 ns vs `at::linalg_cholesky` 2169 ns.

## 4. How to reproduce

```bash
# a downstream probe: cdylib linking the three crates by path, one exported symbol
mkdir -p probe/src && cd probe
cat > Cargo.toml <<'TOML'
[package]
name = "probe"
version = "0.0.0"
edition = "2021"
[lib]
crate-type = ["cdylib"]
[dependencies]
tenferro-cpu = { path = "<tenferro-rs>/crates/tenferro-cpu" }
tenferro-linalg = { path = "<tenferro-rs>/crates/tenferro-linalg" }
tenferro-tensor = { path = "<tenferro-rs>/crates/tenferro-tensor" }
TOML
# … src/lib.rs with one #[no_mangle] extern "C" fn that calls the consumer's mix

cargo build --release                      # default profile
size -m target/release/libprobe.dylib      # macOS:  __TEXT
size    target/release/libprobe.so         # Linux:   .text + rodata
nm -S -C target/release/libprobe.* | python3 group.py   # attribute bytes by crate
```

Then add to the **consumer's** `Cargo.toml` and repeat:

```toml
[profile.release]
lto = "fat"
codegen-units = 1
```

## 5. What was not done

- **The trait split** was not started: #2766's call-graph analysis says per-family traits would share
  most of the 102 `Engine` impls, so it is not the first lever.
- **No code change** accompanies these numbers.
- **The probe source and raw `nm` tables no longer exist** (session scratchpad). Re-measuring at
  current `main` is a fair follow-up; the numbers above are attributed to the two commits named in
  §1 and §2.

## 6. Provenance

Two comment threads on **#2764** carried these numbers (2026-11-28 on an M2 at `61e0a108` and
2026-11-29 on Linux x86_64 at `bbe33d754`), and a triage comment maps them onto #2766 / #2769 /
#2770 / #2684. This file is that record moved into the tree. Written by an AI agent (Claude) at
Hiroshi's request.
