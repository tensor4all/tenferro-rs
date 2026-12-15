#!/usr/bin/env python3
"""Nightly binary check for the `dtype-*` features (tenferro-rs#2909).

Builds the f64/c64-only probe cdylib (`scripts/size-probe`) in release and asserts that `nm` finds no
`<f32>` / `Complex<f32>` instantiation coming from a tenferro crate. A forgotten `cfg` arm still
compiles and only leaves code behind, which no `cargo check` lane can see. With `--control` the same
scan runs on a `full` build and must find some, so a mangling change cannot turn the check vacuous.

With `--strided` the scan also covers the strided and tcontract crates. That is an opt-in
diagnostic and never fails the run (tenferro-rs#2910). Two counts are printed: every symbol that
names a strided-*/tcontract-* item and an f32 type (this includes std / rayon / threadteam
generics instantiated on those types, so it is noisy), and the "owned" subset whose demangled
path starts in a strided-*/tcontract-* crate. On strided-* 0.18.0 / tcontract-kernel 0.17.0 the
owned subset is not yet zero (`strided_basic::block`, `raw_ops`, `map_view`,
`tcontract_kernel::select`), so the scan stays diagnostic. It becomes blocking once the owned
count is zero on an adopted release (tcontract 0.20.0 / tcontract-kernel 0.18.0 need a cpueinsum
release that depends on them).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_build_env import require_clean_env, without_rustflags  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "scripts" / "size-probe"
F32 = re.compile(r"(?:<f32>|Complex<f32>|<f32,|,\s*f32>|Complex32)")
TENFERRO = re.compile(r"tenferro_(?:cpu|cpu_basic|cpu_fused|internal_cpu_kernels|linalg|einsum|fft)")
STRIDED = re.compile(r"(?:strided_(?:basic|kernel|fused|perm|nn)|tcontract_\w+|tcontract::)")
OWNED = re.compile(r"^(?:<)*(?:strided_(?:basic|kernel|fused|perm|nn)|tcontract_\w+|tcontract)::"
                   r"|<[^<>]*\bas (?:strided_|tcontract)")


def build(features: str, target_dir: Path) -> Path:
    # Every RUSTFLAGS-family variable is dropped here (the guard in main() has already
    # refused an ISA override), so neither CARGO_BUILD_RUSTFLAGS nor a per-target
    # CARGO_TARGET_*_RUSTFLAGS can reach the artifacts this scan inspects.
    env = without_rustflags(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(PROBE / "Cargo.toml"),
         "--no-default-features", "--features", f"linalg,{features}"],
        check=True, env=env,
    )
    candidates = list((target_dir / "release").glob("libtenferro_size_probe.*"))
    library = [p for p in candidates if p.suffix in (".so", ".dylib")]
    if not library:
        raise SystemExit(f"no probe cdylib under {target_dir / 'release'}")
    return library[0]


def offending_symbols(library: Path, owner: re.Pattern[str] = TENFERRO) -> list[str]:
    out = subprocess.run(["nm", "-C", "--defined-only", str(library)],
                         check=True, capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if owner.search(line) and F32.search(line)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, default=ROOT / "target" / "dtype-symbols")
    parser.add_argument("--control", action="store_true",
                        help="also scan a `full` build and require it to contain f32 symbols")
    parser.add_argument("--strided", action="store_true",
                        help="diagnostic only: also count f32 symbols from strided-* and tcontract-* "
                             "(reported, never fails; see #2910)")
    args = parser.parse_args()

    require_clean_env("check_dtype_symbols.py")

    reduced = build("dtype-f64,dtype-c64", args.target_dir / "reduced")
    found = offending_symbols(reduced)
    for line in found[:50]:
        print(line)
    if args.strided:
        extra = offending_symbols(reduced, STRIDED)
        for line in extra[:20]:
            print(line[:200])
        owned = [line for line in extra if OWNED.search(line.split(" ", 2)[-1])]
        print(f"diagnostic (non-blocking): {len(extra)} f32 / Complex<f32> strided-* / tcontract-* "
              f"symbols in the f64/c64-only probe, {len(owned)} of them owned by those crates")
        for line in owned[:20]:
            print("owned:", line[:200])
    if found:
        print(f"FAIL: {len(found)} f32 / Complex<f32> tenferro symbols in the f64/c64-only probe")
        return 1
    print("PASS: no f32 / Complex<f32> tenferro symbols in the f64/c64-only probe")
    if args.control:
        full = build("full", args.target_dir / "full")
        control = offending_symbols(full)
        if not control:
            print("FAIL: the `full` control build has no f32 tenferro symbols; the scan is vacuous")
            return 1
        print(f"control: {len(control)} f32 tenferro symbols in the `full` build")
        if args.strided:
            print(f"control (diagnostic): {len(offending_symbols(full, STRIDED))} "
                  "f32 strided-* / tcontract-* symbols in the `full` build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
