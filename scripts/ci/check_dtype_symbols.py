#!/usr/bin/env python3
"""Nightly binary check for the `dtype-*` features (tenferro-rs#2909).

Builds the f64/c64-only probe cdylib (`scripts/size-probe`) in release and asserts that `nm` finds no
`<f32>` / `Complex<f32>` instantiation coming from a tenferro crate. A forgotten `cfg` arm still
compiles and only leaves code behind, which no `cargo check` lane can see. With `--control` the same
scan runs on a `full` build and must find some, so a mangling change cannot turn the check vacuous.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / "scripts" / "size-probe"
F32 = re.compile(r"(?:<f32>|Complex<f32>|<f32,|,\s*f32>|Complex32)")
TENFERRO = re.compile(r"tenferro_(?:cpu|cpu_basic|cpu_fused|internal_cpu_kernels|linalg|einsum|fft)")


def build(features: str, target_dir: Path) -> Path:
    env = {k: v for k, v in os.environ.items() if k not in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS")}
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


def offending_symbols(library: Path) -> list[str]:
    out = subprocess.run(["nm", "-C", "--defined-only", str(library)],
                         check=True, capture_output=True, text=True).stdout
    return [line for line in out.splitlines() if TENFERRO.search(line) and F32.search(line)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, default=ROOT / "target" / "dtype-symbols")
    parser.add_argument("--control", action="store_true",
                        help="also scan a `full` build and require it to contain f32 symbols")
    args = parser.parse_args()

    found = offending_symbols(build("dtype-f64,dtype-c64", args.target_dir / "reduced"))
    for line in found[:50]:
        print(line)
    if found:
        print(f"FAIL: {len(found)} f32 / Complex<f32> tenferro symbols in the f64/c64-only probe")
        return 1
    print("PASS: no f32 / Complex<f32> tenferro symbols in the f64/c64-only probe")
    if args.control:
        control = offending_symbols(build("full", args.target_dir / "full"))
        if not control:
            print("FAIL: the `full` control build has no f32 tenferro symbols; the scan is vacuous")
            return 1
        print(f"control: {len(control)} f32 tenferro symbols in the `full` build")
    return 0


if __name__ == "__main__":
    sys.exit(main())
