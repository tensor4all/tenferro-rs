#!/usr/bin/env python3
"""Nightly binary check for the `dtype-*` features (tenferro-rs#2909).

Builds the f64/c64-only probe cdylib (`scripts/size-probe`) in release and asserts that `nm` finds no
`<f32>` / `Complex<f32>` instantiation coming from a tenferro crate. A forgotten `cfg` arm still
compiles and only leaves code behind, which no `cargo check` lane can see. With `--control` the same
scan runs on a `full` build and must find some, so a mangling change cannot turn the check vacuous.

With `--strided` the scan also covers the strided and tcontract crates (tenferro-rs#2910). Two counts
are printed: every symbol that names a strided-*/tcontract-* item and an f32 type (this includes
std / alloc / threadteam generics instantiated on those types, so it is noisy and only reported),
and the "owned" subset whose demangled path starts in a strided-*/tcontract-* crate. The owned count
must be zero: it reached zero with strided-* 0.18.0's per-dtype erased arms and tcontract-kernel
0.18.1's gated `Registry::select` error path (tcontract-rs#254, #255). With `--control` the `full`
build must contain owned symbols too, so a mangling change cannot turn the strided scan vacuous.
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
F32 = re.compile(r"(?:(?:<|,\s*)f32(?:\s*[,>])|<f32\s+as\b|Complex<f32>|Complex32)")
TENFERRO = re.compile(r"tenferro_(?:cpu|cpu_basic|cpu_fused|internal_cpu_kernels|linalg|einsum|fft)")
STRIDED = re.compile(r"(?:strided_(?:basic|kernel|fused|perm|nn)|tcontract_\w+|tcontract::)")
# Ownership is decided from the outermost path only: the leading crate/impl path must be a
# strided-* or tcontract-* item. An external generic that merely mentions one as a type
# argument (e.g. `core::ptr::drop_in_place<<Foo as tcontract_kernel::Trait<f32>>::Assoc>`)
# is not owned by those crates.
OWNED_PATH = re.compile(r"^(?:strided_(?:basic|kernel|fused|perm|nn)|tcontract_\w+|tcontract)::")
OWNED_TRAIT = re.compile(r"^(?:strided_\w+|tcontract_\w+|tcontract)::")


def _split_outermost_angle(symbol: str) -> tuple[str, str | None] | None:
    """Split an outermost `<Self as Trait>` or `<Type>` prefix using balanced angle brackets.

    Returns `(self_ty, trait_path)` where `trait_path` is `None` for an inherent `<Type>` path,
    or `None` when `symbol` does not start with a balanced `<...>`.
    """
    if not symbol.startswith("<"):
        return None
    depth = 0
    as_pos: int | None = None
    i = 0
    n = len(symbol)
    while i < n:
        if symbol[i : i + 2] == "->":
            i += 2
            continue
        ch = symbol[i]
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
            if depth == 0:
                if as_pos is not None:
                    return symbol[1:as_pos], symbol[as_pos + 4 : i].lstrip()
                return symbol[1:i], None
        elif depth == 1 and as_pos is None and symbol.startswith(" as ", i):
            as_pos = i
            i += 4
            continue
        i += 1
    return None


def is_owned(symbol: str) -> bool:
    """Return True if the symbol's outermost path belongs to a strided-* or tcontract-* crate."""
    if OWNED_PATH.match(symbol):
        return True
    parsed = _split_outermost_angle(symbol)
    if parsed is None:
        return False
    self_ty, trait_path = parsed
    if OWNED_PATH.match(self_ty):
        return True
    return trait_path is not None and bool(OWNED_TRAIT.match(trait_path))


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
                        help="also scan strided-* and tcontract-*: fail on f32 symbols owned by those "
                             "crates, report the rest (see #2910)")
    args = parser.parse_args()

    require_clean_env("check_dtype_symbols.py")

    reduced = build("dtype-f64,dtype-c64", args.target_dir / "reduced")
    found = offending_symbols(reduced)
    owned: list[str] = []
    for line in found[:50]:
        print(line)
    if args.strided:
        extra = offending_symbols(reduced, STRIDED)
        for line in extra[:20]:
            print(line[:200])
        owned = [line for line in extra if is_owned(line.split(" ", 2)[-1])]
        print(f"strided/tcontract: {len(extra)} f32 / Complex<f32> symbols naming a strided-* / "
              f"tcontract-* item in the f64/c64-only probe (reported), {len(owned)} owned by those "
              "crates (must be 0)")
        for line in owned[:20]:
            print("owned:", line[:200])
    if found:
        print(f"FAIL: {len(found)} f32 / Complex<f32> tenferro symbols in the f64/c64-only probe")
        return 1
    if owned:
        print(f"FAIL: {len(owned)} f32 / Complex<f32> symbols owned by strided-* / tcontract-* "
              "in the f64/c64-only probe")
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
            extra_full = offending_symbols(full, STRIDED)
            owned_full = [line for line in extra_full if is_owned(line.split(" ", 2)[-1])]
            if not owned_full:
                print("FAIL: the `full` control build has no owned f32 strided-* / tcontract-* "
                      "symbols; the strided scan is vacuous")
                return 1
            print(f"control: {len(extra_full)} f32 strided-* / tcontract-* symbols in the `full` "
                  f"build, {len(owned_full)} owned")
    return 0


if __name__ == "__main__":
    sys.exit(main())
