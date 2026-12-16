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
import stat
import sys
import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path

# The variables Cargo reads even when the caller never exported RUSTFLAGS itself.
NAMED = ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS")
ISA_FLAG = re.compile(r"target[-_]?(?:cpu|feature)", re.IGNORECASE)


def rustflags_variables(env: Mapping[str, str]) -> list[str]:
    """Every RUSTFLAGS-family variable in `env`, named ones first."""

    return sorted(set(NAMED) | {name for name in env if name.upper().endswith("RUSTFLAGS")})


def _config_rustflags(
    path: Path, stack: tuple[Path, ...] = (), *, optional: bool = False
) -> Iterator[tuple[Path, str, object]]:
    """Yield rustflags from a config and its includes; reject uninspected files."""

    if len(stack) >= 32:
        raise ValueError(f"{path}: Cargo config include depth exceeds 32 files")
    try:
        identity = path.resolve()
        if identity in stack:
            raise ValueError(f"{path}: Cargo config include cycle")
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if optional:
            return
        raise ValueError(f"{path}: Cargo config file not found") from None
    except (OSError, UnicodeDecodeError, RuntimeError):
        raise ValueError(f"{path}: cannot read Cargo config") from None
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        raise ValueError(f"{path}: malformed Cargo config TOML") from None

    includes = data.get("include", [])
    if not isinstance(includes, list):
        raise ValueError(f"{path}: Cargo config include must be an array")
    for entry in includes:
        include = entry.get("path") if isinstance(entry, dict) else entry
        missing_ok = entry.get("optional", False) if isinstance(entry, dict) else False
        if not isinstance(include, str) or not isinstance(missing_ok, bool):
            raise ValueError(f"{path}: invalid Cargo config include entry")
        yield from _config_rustflags(
            path.parent / include, (*stack, identity), optional=missing_ok
        )

    build = data.get("build")
    if isinstance(build, dict) and "rustflags" in build:
        yield path, "build.rustflags", build["rustflags"]
    targets = data.get("target")
    if isinstance(targets, dict):
        for name, table in targets.items():
            if isinstance(table, dict) and "rustflags" in table:
                yield path, f"target.{name}.rustflags", table["rustflags"]


def _cargo_config_paths(base: Path, env: Mapping[str, str]) -> list[Path]:
    """Cargo config files from Cargo's search path (closest first, then CARGO_HOME)."""

    paths = []
    cargo_home = env.get("CARGO_HOME")
    home = base / cargo_home if cargo_home else Path(env.get("HOME") or Path.home()) / ".cargo"
    for directory in (*(p / ".cargo" for p in (base, *base.parents)), home):
        # Cargo uses the extensionless `config` when both files exist.
        for name in ("config", "config.toml"):
            candidate = directory / name
            try:
                is_file = stat.S_ISREG(candidate.stat().st_mode)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                raise ValueError(f"{candidate}: cannot inspect Cargo config") from None
            if is_file:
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
    global_override = "CARGO_ENCODED_RUSTFLAGS" in env or "RUSTFLAGS" in env
    base = Path.cwd() if root is None else Path(root).absolute()
    try:
        sources = [
            entry
            for config in reversed(_cargo_config_paths(base, env))
            for entry in _config_rustflags(config)
        ]
        seen_strings = set()
        for path, origin, value in reversed(sources):
            if global_override:
                continue
            variable = (
                "CARGO_BUILD_RUSTFLAGS" if origin == "build.rustflags"
                else _target_env_name(origin[len("target.") : -len(".rustflags")])
            )
            # Higher-priority strings replace lower-priority strings; arrays accumulate.
            if isinstance(value, str):
                if origin in seen_strings or variable in env:
                    continue
                seen_strings.add(origin)
            flags = " ".join(map(str, value)) if isinstance(value, list) else str(value)
            if ISA_FLAG.search(flags):
                errors.append(
                    f"{prefix}{path}: {origin} contains target-cpu/target-feature; "
                    "remove the ISA override from the Cargo configuration"
                )
    except ValueError as error:
        errors.append(f"{prefix}{error}")
    return errors


def require_clean_env(lane: str, *, env: Mapping[str, str] | None = None) -> None:
    """Exit the calling entry point unless this environment honours the ISA rule."""

    errors = isa_flag_errors(os.environ if env is None else env, lane)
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
