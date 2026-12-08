#!/usr/bin/env python3
"""Reject a tenferro release unless the tensor4all stack is one version set and current.

Two checks run over the `Cargo.lock` stack crates (the lower-stack crates published
by tensor4all: colmat, strided-*, tcontract*, tlinalg*, cpueinsum, threadteam, tidu,
chainrules, ad-tensors, computegraph and t4a-*):

* Consistency. No dense-linalg identity other than colmat (t4a-faer/faer), no stack
  family locked at two versions, and every `strided-*` crate on the same release
  train. The train is derived from the lock, not hard-coded.
* Lag. Every stack crate in the lock must equal its crates.io latest stable version
  (`crate.max_stable_version`). Git-sourced crates are skipped (covered by
  check-git-pin-content.py). A difference fails, unless `scripts/stack-version-exceptions.toml`
  names the crate with a `reason` and an `issue`. An exception never silences the
  finding: it is printed as a warning on every run. An exception that is no longer
  needed (the lock caught up, or the crate left the lock) is reported as stale.

The lag check needs the network, so it runs at release time and from the weekly
`stack-version-check` workflow only, never per PR. Tests pass `--registry-json`.

Examples:
    $ python3 scripts/check-stack-versions.py
    $ python3 scripts/check-stack-versions.py --registry-json latest.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
EXCEPTIONS_PATH = "scripts/stack-version-exceptions.toml"
REQUIRED = ("colmat", "threadteam")
FORBIDDEN_PREFIXES = ("t4a-faer", "faer")
STACK_PREFIXES = ("colmat", "threadteam", "tcontract", "tlinalg", "strided", "t4a-faer")
# Crates whose lock version is compared with crates.io latest.
LAG_PREFIXES = (
    "colmat", "strided", "tcontract", "tlinalg", "cpueinsum", "threadteam", "tidu",
    "chainrules", "ad-tensors", "computegraph", "t4a-",
)
CRATES_IO_API = "https://crates.io/api/v1/crates/"
USER_AGENT = "tenferro-stack-version-check"


class ExceptionEntry(NamedTuple):
    package: str
    reason: str
    issue: str


def load_exceptions(path: Path) -> dict[str, ExceptionEntry]:
    """Load reviewed, justified exceptions; every entry needs package, reason, issue."""
    if not path.exists():
        return {}
    entries = tomllib.loads(path.read_text(encoding="utf-8")).get("exception", [])
    exceptions: dict[str, ExceptionEntry] = {}
    for raw in entries:
        package = str(raw.get("package", "")).strip()
        reason = str(raw.get("reason", "")).strip()
        issue = str(raw.get("issue", "")).strip()
        if not package or not reason or not issue:
            raise SystemExit(
                f"{EXCEPTIONS_PATH}: every exception needs package, reason, and issue"
            )
        exceptions[package] = ExceptionEntry(package, reason, issue)
    return exceptions


def parse_lock(text: str) -> dict[str, list[tuple[str, str]]]:
    versions: dict[str, list[tuple[str, str]]] = {}
    for block in text.split("[[package]]")[1:]:
        name = re.search(r'^name = "([^"]+)"', block, re.M)
        ver = re.search(r'^version = "([^"]+)"', block, re.M)
        src = re.search(r'^source = "([^"]+)"', block, re.M)
        if name and ver:
            versions.setdefault(name.group(1), []).append((ver.group(1), src.group(1) if src else ""))
    return versions


def minor(version: str) -> tuple[int, int] | None:
    try:
        major, mnr = (int(x) for x in version.split(".")[:2])
    except ValueError:
        return None
    return major, mnr


def fetch_latest_stable(name: str) -> str | None:
    """crates.io `max_stable_version`, or None when the crate is not published."""
    request = urllib.request.Request(CRATES_IO_API + name, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                crate = json.load(response)["crate"]
            return crate.get("max_stable_version") or crate.get("max_version")
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if attempt == 2:
                raise
        except urllib.error.URLError:
            if attempt == 2:
                raise
        time.sleep(2 * (attempt + 1))
    return None


def check_consistency(versions: dict[str, list[tuple[str, str]]]) -> list[str]:
    problems: list[str] = []
    for name in versions:
        if any(name == p or name.startswith(p + "-") for p in FORBIDDEN_PREFIXES):
            problems.append(f"forbidden dependency {name} {[v for v, _ in versions[name]]}")
    for name in REQUIRED:
        if name not in versions:
            problems.append(f"missing {name}")
    for name, entries in versions.items():
        if any(minor(v) is None for v, _ in entries):
            problems.append(f"{name} has unparsable version {[v for v, _ in entries]}")
        # Two copies are two incompatible types even when semver ranges could overlap.
        if name.startswith(STACK_PREFIXES) and len(entries) > 1:
            problems.append(f"{name} has multiple stack versions {[v for v, _ in entries]}")
    # All strided-* crates are one release train; the newest locked minor defines it.
    strided = {n: [minor(v) for v, _ in e] for n, e in versions.items() if n.startswith("strided-")}
    trains = [m for ms in strided.values() for m in ms if m is not None]
    if trains:
        train = max(trains)
        for name, ms in sorted(strided.items()):
            for (v, _), m in zip(versions[name], ms):
                if m is not None and m != train:
                    problems.append(f"unlisted {name} {v} != {train[0]}.{train[1]}.x (strided train)")
    return problems


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", version.split("+")[0].split("-")[0])[:3])


def check_lag(
    versions: dict[str, list[tuple[str, str]]],
    latest: dict[str, str | None],
    exceptions: dict[str, ExceptionEntry],
) -> tuple[list[str], list[str]]:
    """Return (failures, warnings) for stack crates whose lock version is not crates.io latest."""
    problems: list[str] = []
    warnings: list[str] = []
    seen_lagging: set[str] = set()
    for name in sorted(versions):
        if not name.startswith(LAG_PREFIXES):
            continue
        for lock_version, src in versions[name]:
            # Git-sourced crates are pinned deliberately and covered by
            # check-git-pin-content.py (e.g. an unpublished revision).
            if src.startswith("git+"):
                continue
            current = latest.get(name)
            if current is None:
                detail = f"{name} lock={lock_version} latest=<not published on crates.io>"
            elif version_key(lock_version) == version_key(current):
                continue
            else:
                detail = f"{name} lock={lock_version} latest={current}"
            seen_lagging.add(name)
            exception = exceptions.get(name)
            if exception is None:
                problems.append(f"stack-lag {detail} NOT excepted")
            else:
                warnings.append(
                    f"stack-lag {detail} excepted ({exception.issue}): {exception.reason}"
                )
    for name, exception in sorted(exceptions.items()):
        if name not in seen_lagging:
            warnings.append(
                f"stale {EXCEPTIONS_PATH} exception for {name!r}: the lock is at crates.io "
                f"latest or no longer contains it; remove it ({exception.issue})"
            )
    return problems, warnings


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock", default=str(ROOT / "Cargo.lock"))
    parser.add_argument("--exceptions", default=str(ROOT / EXCEPTIONS_PATH))
    parser.add_argument(
        "--registry-json",
        help="JSON object {crate: latest stable version} used instead of querying crates.io "
        "(offline tests). A crate missing from it counts as unpublished.",
    )
    args = parser.parse_args()
    versions = parse_lock(Path(args.lock).read_text())
    exceptions = load_exceptions(Path(args.exceptions))
    problems = check_consistency(versions)

    names = sorted(n for n in versions if n.startswith(LAG_PREFIXES))
    latest: dict[str, str | None] = {}
    unreadable: set[str] = set()
    if args.registry_json:
        fixture = json.loads(Path(args.registry_json).read_text())
        latest = {n: fixture.get(n) for n in names}
    else:
        for name in names:
            try:
                latest[name] = fetch_latest_stable(name)
            except (urllib.error.URLError, OSError, KeyError, ValueError) as error:
                problems.append(f"cannot read crates.io latest for {name}: {error}")
                unreadable.add(name)
            time.sleep(0.2)
    lag_problems, warnings = check_lag(
        {n: versions[n] for n in names if n not in unreadable},
        latest,
        exceptions,
    )
    problems += lag_problems
    for w in warnings:
        print(f"WARN {w}")
    for p in problems:
        print(f"FAIL stack-version: {p}")
    print(f"check-stack-versions: {len(problems)} problem(s), {len(warnings)} warning(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
