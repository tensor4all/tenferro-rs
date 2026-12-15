#!/usr/bin/env python3
"""The build-time RUSTFLAGS rule (AGENTS.md), implemented once for every entry point.

A kernel must not change with the build machine's ISA, so no build, release or
measurement may carry `target-cpu` / `target-feature` in any RUSTFLAGS-family
variable: `RUSTFLAGS`, `CARGO_ENCODED_RUSTFLAGS`, `CARGO_BUILD_RUSTFLAGS` and
every `CARGO_TARGET_*_RUSTFLAGS` Cargo reads.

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
from collections.abc import Mapping

# The variables Cargo reads even when the caller never exported RUSTFLAGS itself.
NAMED = ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS")
ISA_FLAG = re.compile(r"target[-_]?(?:cpu|feature)", re.IGNORECASE)


def rustflags_variables(env: Mapping[str, str]) -> list[str]:
    """Every RUSTFLAGS-family variable in `env`, named ones first."""

    return sorted(set(NAMED) | {name for name in env if name.upper().endswith("RUSTFLAGS")})


def isa_flag_errors(
    env: Mapping[str, str], lane: str | None = None
) -> list[str]:
    """Return one message per RUSTFLAGS variable that pins the target ISA."""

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
        description="Refuse a build-time ISA override in the RUSTFLAGS environment."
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
