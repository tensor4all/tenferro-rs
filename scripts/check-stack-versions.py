#!/usr/bin/env python3
"""Reject a tenferro release unless the CPU stack is one version set.

The release workflow must not ship a tree that carries two dense-linalg identities
(t4a-faer/faer alongside colmat), or two strided release trains. This is a publish
preflight, not a code-style check.
"""
from __future__ import annotations
import argparse, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPECTED = {
    "colmat": (0, 34),
    "threadteam": (0, 6),
}
STRIDED = {
    "strided-basic": (0, 18),
    "strided-fused": (0, 18),
    "strided-kernel": (0, 18),
    "strided-nn": (0, 18),
    "strided-perm": (0, 18),
    "strided-traits": (0, 18),
    "strided-view": (0, 18),
}
FORBIDDEN_PREFIXES = ("t4a-faer", "faer")
STACK_PREFIXES = ("colmat", "threadteam", "tcontract", "tlinalg", "strided", "t4a-faer")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", default=str(ROOT / "Cargo.lock"))
    args = parser.parse_args()
    lock = Path(args.lock).read_text()
    versions = {}
    for block in lock.split("[[package]]")[1:]:
        name = re.search(r'^name = "([^"]+)"', block, re.M)
        ver = re.search(r'^version = "([^"]+)"', block, re.M)
        src = re.search(r'^source = "([^"]+)"', block, re.M)
        if name and ver:
            versions.setdefault(name.group(1), []).append((ver.group(1), src.group(1) if src else ""))
    problems = []
    for name in versions:
        if any(name == p or name.startswith(p + "-") for p in FORBIDDEN_PREFIXES):
            problems.append(f"forbidden dependency {name} {[v for v, _ in versions[name]]}")
    wanted = {**EXPECTED, **STRIDED}
    for name, want in wanted.items():
        if name not in versions:
            # colmat/threadteam must be present; optional strided crates may be absent.
            if name in EXPECTED:
                problems.append(f"missing {name}")
            continue
        for v, _src in versions[name]:
            try:
                major, minor = (int(x) for x in v.split(".")[:2])
            except ValueError:
                problems.append(f"{name} has unparsable version {v}")
                continue
            if (major, minor) != want:
                problems.append(f"{name} {v} != {want[0]}.{want[1]}.x")
        if len(versions[name]) > 1:
            problems.append(f"{name} has multiple lock entries {[(v, s) for v, s in versions[name]]}")
    # No stack family may resolve to two versions; two copies are two incompatible
    # types even when their semver ranges could overlap.
    for name, entries in versions.items():
        if name.startswith(STACK_PREFIXES) and len(entries) > 1:
            problems.append(f"{name} has multiple stack versions {[v for v, _ in entries]}")

    # Any other strided-* crate must be on the 0.18 train.
    for name in versions:
        if name.startswith("strided-") and name not in wanted:
            for v, _src in versions[name]:
                try:
                    major, minor = (int(x) for x in v.split(".")[:2])
                except ValueError:
                    problems.append(f"{name} has unparsable version {v}")
                    continue
                if (major, minor) != (0, 18):
                    problems.append(f"unlisted {name} {v} != 0.18.x")
    for p in problems:
        print(f"FAIL stack-version: {p}")
    print(f"check-stack-versions: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
