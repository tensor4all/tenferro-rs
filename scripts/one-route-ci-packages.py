#!/usr/bin/env python3
"""List the packages the one-route host job must test.

The one-route host job covers the one-route crates that exist at each head:
the stage-1 crates, the published CPU crate they extend, the stage-3 AD crate
and every new crate that appears under `crates/` for the redesign (for example
`tenferro-ops`). Old crates stay out until stage 7 deletes them.

Usage:
  python3 scripts/one-route-ci-packages.py             # one package name per line
  python3 scripts/one-route-ci-packages.py --cargo-args  # "-p" then the name, one arg per line
"""

from __future__ import annotations

import argparse
import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_COMMIT = "99666418ed3522d8b4369101ccf3826fdb006a39"
ALWAYS = (
    "tenferro-core",
    "tenferro-one-route-fft",
    "tenferro-route-ad",
    "tenferro-cpu",
)
# Existing unpublished crates that are not part of the one-route work.
EXCLUDE = {"tenferro-mpi-capi"}


def workspace_members() -> list[Path]:
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text())
    return [ROOT / member for member in manifest["workspace"]["members"]]


def exists_at_base(relative: Path) -> bool:
    try:
        subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "-e", f"{BASE_COMMIT}:{relative.as_posix()}"] ,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def one_route_packages() -> list[str]:
    packages = set(ALWAYS)
    for member in workspace_members():
        try:
            relative = member.relative_to(ROOT)
        except ValueError:
            continue
        if not relative.parts or relative.parts[0] != "crates":
            continue
        manifest_path = member / "Cargo.toml"
        if not manifest_path.is_file():
            continue
        manifest = tomllib.loads(manifest_path.read_text())
        package = manifest.get("package")
        if not package:
            continue
        name = package.get("name")
        if not name or name in EXCLUDE:
            continue
        new_crate = not exists_at_base(relative / "Cargo.toml")
        new_one_route_name = name.startswith("tenferro-one-route") or name == "tenferro-ops"
        unpublished = package.get("publish") is False
        if new_crate or new_one_route_name or unpublished:
            packages.add(name)
    return sorted(packages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cargo-args", action="store_true", help="print -p/name pairs for cargo")
    args = parser.parse_args()
    for name in one_route_packages():
        if args.cargo_args:
            print("-p")
        print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
