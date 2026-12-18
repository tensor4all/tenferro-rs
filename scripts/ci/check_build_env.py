#!/usr/bin/env python3
"""The build-time RUSTFLAGS rule (AGENTS.md), implemented once for every entry point.

A kernel must not change with the build machine's ISA, so no build, release or
measurement may carry `target-cpu` / `target-feature` in Cargo's effective
rustflags. The separate source-tree lint forbids these flags in committed
build configuration even when that configuration is inactive.

This module is the single implementation. `scripts/check-isa-rules.py` imports
`isa_flag_errors` and every CI lane, release, benchmark, performance-gate and
baseline entry point runs this file, passing the workflow and job it guards so a
failure names the lane. A lane that sets no such variable still calls the guard:
that is a no-op PASS, not a silently skipped check (tenferro-rs#2762, finding 8).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

ISA_FLAG = re.compile(r"target[-_](?:cpu|feature)(?:=|$)")


def _expand_response_files(args: Iterable[str], base: Path) -> list[str]:
    """Expand plain rustc argfiles: one literal argument per line, non-recursively."""

    expanded: list[str] = []
    for arg in args:
        if not arg.startswith("@"):
            expanded.append(arg)
            continue
        if arg.startswith("@shell:"):
            raise ValueError("shell-style rustc response files are not supported")
        path = base / arg[1:]
        try:
            text = path.read_bytes().decode("utf-8")
        except (OSError, ValueError):
            raise ValueError(f"{path}: cannot read rustc response file") from None
        # Match Rust str::lines(): only LF and CRLF delimit arguments.
        *lines, last = text.split("\n")
        expanded.extend(line.removesuffix("\r") for line in lines)
        if last:
            expanded.append(last)
    return expanded


def _has_isa_option(args: Iterable[str], base: Path) -> bool:
    args = iter(_expand_response_files(args, base))
    for arg in args:
        if arg == "--":
            break
        if arg in ("-C", "--codegen"):
            value = next(args, "")
        elif arg.startswith("-C"):
            value = arg[2:]
        elif arg.startswith("--codegen="):
            value = arg[len("--codegen="):]
        else:
            continue
        if ISA_FLAG.match(value):
            return True
    return False


def _split_flags(value: str) -> list[str]:
    # Cargo splits plain rustflags on spaces, without shell quoting.
    return [flag for flag in value.split(" ") if flag]


def _flags(path: Path, key: str, value: object) -> list[str]:
    if isinstance(value, str):
        return _split_flags(value)
    if isinstance(value, list) and all(isinstance(flag, str) for flag in value):
        return value
    raise ValueError(f"{path}: {key} must be a string or an array of strings")


def _config_rustflags(
    path: Path, stack: tuple[Path, ...] = (), *, optional: bool = False
) -> Iterator[list[str]]:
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
        yield _flags(path, "build.rustflags", build["rustflags"])
    targets = data.get("target")
    if isinstance(targets, dict):
        for name, table in targets.items():
            if isinstance(table, dict) and "rustflags" in table:
                yield _flags(path, f"target.{name}.rustflags", table["rustflags"])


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


def _cargo_probe(base: Path, env: Mapping[str, str]) -> list[list[str]]:
    """Let Cargo resolve the target, matching cfg tables and merged config."""
    with tempfile.TemporaryDirectory(prefix="tenferro-isa-") as tmp:
        probe = Path(tmp)
        manifest = probe / "Cargo.toml"
        manifest.write_text(
            '[package]\nname = "tenferro_isa_probe"\nversion = "0.0.0"\n'
            'edition = "2021"\n[lib]\npath = "probe.rs"\n[workspace]\n',
            encoding="utf-8",
        )
        (probe / "probe.rs").touch()
        capture = probe / "args.jsonl"
        wrapper = probe / "rustc-wrapper"
        wrapper.write_text(
            "#!/bin/sh\nexec " + shlex.quote(sys.executable) + " -c " + shlex.quote(
                "import json, os, sys\n"
                "args = sys.argv[1:]\n"
                "if '--crate-name' in args and args[args.index('--crate-name') + 1] == 'tenferro_isa_probe':\n"
                f"    with open({str(capture)!r}, 'a', encoding='utf-8') as out:\n"
                "        out.write(json.dumps(args[1:]) + '\\n')\n"
                # The synthetic crate has a different cwd from the guarded build.
                # Capture its argv without asking rustc to open relative argfiles there.
                "    sys.exit(0)\n"
                "os.execvp(args[0], args)\n"
            ) + ' "$@"\n',
            encoding="utf-8",
        )
        wrapper.chmod(0o700)
        # rustc --print cfg needs no target std, even for cross-target builds.
        try:
            subprocess.run(
                ["cargo", "rustc", "--offline", "--manifest-path", str(manifest),
                 "--target-dir", tmp, "--lib", "--", "--print", "cfg"],
                cwd=base,
                env={**env, "RUSTC_WRAPPER": "", "RUSTC_WORKSPACE_WRAPPER": str(wrapper)},
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=30,
            )
            lines = capture.read_text(encoding="utf-8").splitlines()
            if lines:
                return [json.loads(line) for line in lines]
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    raise ValueError("could not inspect effective Cargo rustflags (offline cargo rustc probe failed)")


def isa_flag_errors(
    env: Mapping[str, str], lane: str | None = None, *, root: Path
) -> list[str]:
    """Reject an ISA override in effective Cargo rustflags or an unreadable config."""

    prefix = f"{lane}: " if lane else ""
    # Cargo discovers its configuration from the physical working directory, so
    # resolve symlinks and `..` before walking ancestors and probing there.
    base = Path(root).resolve()
    try:
        # Validate config even when global flags override it.
        candidates = [
            flags
            for path in _cargo_config_paths(base, env)
            for flags in _config_rustflags(path)
        ]
        for name in ("CARGO_ENCODED_RUSTFLAGS", "RUSTFLAGS"):
            if name in env:
                flags = env[name].split("\x1f") if name == "CARGO_ENCODED_RUSTFLAGS" else _split_flags(env[name])
                if _has_isa_option(flags, base):
                    return [f"{prefix}{name} contains target-cpu/target-feature; unset it"]
                return []  # An explicitly empty environment override still wins.
        candidates.extend(
            _split_flags(value) for key, value in env.items()
            if key == "CARGO_BUILD_RUSTFLAGS" or (key.startswith("CARGO_TARGET_") and key.endswith("_RUSTFLAGS"))
        )
        # Resolve active sources before opening response files. Cargo can merge
        # an option from a response file with a value from another source.
        if any(any(arg.startswith("@") for arg in flags)
               or _has_isa_option(flags, base) or flags[-1:] in (["-C"], ["--codegen"])
               for flags in candidates):
            if any(_has_isa_option(args, base) for args in _cargo_probe(base, env)):
                return [f"{prefix}effective Cargo rustflags contain target-cpu/target-feature; "
                        "remove the ISA override from the Cargo environment or configuration"]
    except ValueError as error:
        return [f"{prefix}{error}"]
    return []


def require_clean_env(lane: str, *, root: Path, env: Mapping[str, str] | None = None) -> None:
    """Exit the calling entry point unless this environment honours the ISA rule."""

    errors = isa_flag_errors(os.environ if env is None else env, lane, root=root)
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
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="working directory Cargo will run in")
    args = parser.parse_args()

    lane = "/".join(part for part in (args.workflow, args.job) if part)
    errors = isa_flag_errors(os.environ, lane, root=args.root)
    for error in errors:
        print(f"error: {error}")
    if errors:
        print(f"check-build-env: FAIL ({len(errors)} errors, lane {lane})")
        return 1
    print(f"check-build-env: PASS (lane {lane}, no RUSTFLAGS-family ISA override)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
