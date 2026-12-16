#!/usr/bin/env python3
"""The build-time RUSTFLAGS rule (AGENTS.md), implemented once for every entry point.

A kernel must not change with the build machine's ISA, so no build, release or
measurement may carry `target-cpu` / `target-feature` in any RUSTFLAGS-family
variable (`RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS`, `CARGO_BUILD_RUSTFLAGS` and
every `CARGO_TARGET_*_RUSTFLAGS` Cargo reads) or in the Cargo config's
`build.rustflags` / `target.<triple>.rustflags`.

This module is the single implementation. `scripts/check-isa-rules.py` imports
`isa_flag_errors` and every CI lane, release, benchmark, performance-gate and
baseline entry point runs this file, passing the workflow and job it guards so a
failure names the lane. A lane that sets no such variable still calls the guard:
that is a no-op PASS, not a silently skipped check (tenferro-rs#2762, finding 8).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path

# The variables Cargo reads even when the caller never exported RUSTFLAGS itself.
NAMED = ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS")
ISA_FLAG = re.compile(r"target[-_]?(?:cpu|feature)", re.IGNORECASE)


def rustflags_variables(env: Mapping[str, str]) -> list[str]:
    """Every RUSTFLAGS-family variable in `env`, named ones first."""

    return sorted(set(NAMED) | {name for name in env if name.upper().endswith("RUSTFLAGS")})


def _config_rustflags(path: Path) -> list[tuple[str, str]]:
    """Extract the rustflags Cargo would read from one config file."""

    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return []

    def flags(value: object) -> str:
        if isinstance(value, list):
            return " ".join(str(item) for item in value)
        return str(value)

    found = []
    build = data.get("build")
    if isinstance(build, dict) and "rustflags" in build:
        found.append(("build.rustflags", flags(build["rustflags"])))
    targets = data.get("target")
    if isinstance(targets, dict):
        for name, table in targets.items():
            if isinstance(table, dict) and "rustflags" in table:
                found.append(
                    (f"target.{name}.rustflags", flags(table["rustflags"]))
                )
    return found


def _cargo_config_paths(base: Path, env: Mapping[str, str]) -> list[Path]:
    """Cargo config files from Cargo's search path (closest first, then CARGO_HOME)."""

    paths = []
    for directory in (base, *base.parents):
        cargo = directory / ".cargo"
        legacy, toml = cargo / "config", cargo / "config.toml"
        # Cargo uses the extensionless `config` when both files exist.
        candidate = legacy if legacy.is_file() else toml
        if candidate.is_file() and candidate not in paths:
            paths.append(candidate)
    cargo_home = env.get("CARGO_HOME")
    home = Path(cargo_home) if cargo_home else Path.home() / ".cargo"
    for name in ("config", "config.toml"):
        candidate = home / name
        if candidate.is_file():
            if candidate not in paths:
                paths.append(candidate)
            break
    return paths


def _target_env_name(target: str) -> str:
    return "CARGO_TARGET_" + re.sub(r"[^A-Za-z0-9]", "_", target).upper() + "_RUSTFLAGS"


def isa_flag_errors(
    env: Mapping[str, str], lane: str | None = None, *, root: Path | None = None
) -> list[str]:
    """Return one message per effective rustflags source that pins the target ISA."""

    prefix = f"{lane}: " if lane else ""
    errors = []
    for name in rustflags_variables(env):
        value = env.get(name, "")
        if ISA_FLAG.search(value):
            shown = value.replace("\x1f", " ")
            errors.append(
                f"{prefix}{name} contains target-cpu/target-feature ({shown!r}); "
                "unset it, e.g. `env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS ...`"
            )
    # RUSTFLAGS / CARGO_ENCODED_RUSTFLAGS are Cargo's highest-precedence sources.
    if "CARGO_ENCODED_RUSTFLAGS" in env or "RUSTFLAGS" in env:
        return errors
    base = Path.cwd() if root is None else Path(root)
    for path in _cargo_config_paths(base, env):
        for origin, value in _config_rustflags(path):
            if origin == "build.rustflags" and "CARGO_BUILD_RUSTFLAGS" in env:
                continue
            if origin.startswith("target."):
                target = origin[len("target.") : -len(".rustflags")]
                if _target_env_name(target) in env:
                    continue
            if ISA_FLAG.search(value):
                errors.append(
                    f"{prefix}{path}: {origin} contains target-cpu/target-feature "
                    f"({value!r}); remove it from the committed Cargo configuration"
                )
    return errors


def require_clean_env(lane: str) -> None:
    """Exit the calling entry point unless this environment honours the ISA rule."""

    errors = isa_flag_errors(os.environ, lane)
    if errors:
        raise SystemExit("\n".join(f"error: {error}" for error in errors))


def without_rustflags(env: Mapping[str, str]) -> dict[str, str]:
    """Return `env` with every RUSTFLAGS-family variable removed.

    For a caller that must build in isolation (a binary scan): the guard above
    has already rejected an ISA override, and this keeps any other flag out of
    the artifacts it inspects.
    """

    return {key: value for key, value in env.items() if not key.upper().endswith("RUSTFLAGS")}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Refuse a build-time ISA override in effective Cargo rustflags."
    )
    parser.add_argument(
        "--workflow",
        default="local",
        help="workflow file or entry script this guard runs for (default: local)",
    )
    parser.add_argument(
        "--job",
        default="",
        help="job, profile or step inside the workflow (optional)",
    )
    args = parser.parse_args()

    lane = "/".join(part for part in (args.workflow, args.job) if part)
    errors = isa_flag_errors(os.environ, lane)
    for error in errors:
        print(f"error: {error}")
    if errors:
        print(f"check-build-env: FAIL ({len(errors)} errors, lane {lane})")
        return 1
    print(f"check-build-env: PASS (lane {lane}, no RUSTFLAGS-family ISA override)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
