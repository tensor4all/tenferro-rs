#!/usr/bin/env python3
"""Run an audited, exhaustive host/device partition of a nextest archive."""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

KINDS = ("cuda", "pjrt")
LANES = {"host", "gpu", "two-gpu", "compile-only", "benchmark", "external-tool"}
EXCEPTION_LANES = LANES - {"host", "two-gpu"}
EXCEPTIONS = Path(__file__).with_name("gpu_partition_exceptions.tsv")
FAILURE_TAIL_LINES = 200
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
FAILED_TEST = re.compile(r"^\s*FAIL\s+\[[^\]]*\]\s+(.+?)\s*$")


def read_exceptions(path: Path, kind: str) -> dict[tuple[str, str], str]:
    result = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        row_kind, lane, binary, name = line.split("\t")
        if row_kind not in KINDS or lane not in EXCEPTION_LANES:
            raise ValueError(f"{path}:{number}: invalid kind or exception lane: {line}")
        if row_kind != kind:
            continue
        if (binary, name) in result:
            raise ValueError(f"{path}:{number}: duplicate exception: {line}")
        result[(binary, name)] = lane
    return result


def read_partition(path: Path) -> dict[tuple[str, str], str]:
    result = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        lane, binary, name = line.split("\t")
        key = (binary, name)
        if lane not in LANES or key in result:
            raise ValueError(f"{path}:{number}: invalid lane or duplicate test: {line}")
        result[key] = lane
    return result


def provenance(args: argparse.Namespace) -> str:
    # A red job must name the archive it validated: otherwise a reused archive
    # from another tree and a stale partition in this tree read identically.
    key = args.archive_key or "unknown"
    revision = args.checkout_revision or "unknown"
    return f"archive key {key}, checkout revision {revision}"


def inventory_tests(inventory: dict) -> set[tuple[str, str]]:
    return {
        (binary, name)
        for binary, suite in inventory["rust-suites"].items()
        for name in suite["testcases"]
    }


def validate_inventory(
    inventory: dict,
    partition: dict[tuple[str, str], str],
    source: str = "archive key unknown, checkout revision unknown",
) -> tuple[dict[tuple[str, str], str], list[str]]:
    """Reconcile the table with the archive's inventory (#3166).

    Drift between the table and the inventory does not fail the run: a test
    the table does not classify runs in the `gpu` lane (it is never silently
    run on the host lane, and never skipped, and the device-open record of that
    run classifies it at the next generation by gpu_partition_record.py), and a
    table entry the inventory does not contain is dropped. Each case yields one
    greppable warning line that names `source`, the archive the drift was found
    in (#2390). Returns the reconciled partition and the warnings: first the
    unclassified tests, sorted, then the stale entries, sorted.
    """
    actual = inventory_tests(inventory)
    if not actual or len(actual) != inventory["test-count"]:
        raise ValueError(f"empty or inconsistent nextest inventory ({source})")
    expected = set(partition)
    warnings = [
        f"WARNING: unclassified GPU test {binary}::{name} -> gpu lane ({source})"
        for binary, name in sorted(actual - expected)
    ] + [
        f"WARNING: stale partition entry {binary}::{name} (not in inventory) -> dropped ({source})"
        for binary, name in sorted(expected - actual)
    ]
    reconciled = {key: partition.get(key, "gpu") for key in actual}
    return dict(sorted(reconciled.items())), warnings


def source_tree(workspace: Path) -> str:
    """The git tree id of `workspace`'s HEAD, or `unknown` outside a git checkout."""
    done = subprocess.run(
        ["git", "-C", str(workspace), "rev-parse", "HEAD^{tree}"],
        capture_output=True, text=True, check=False,
    )
    tree = done.stdout.strip()
    is_id = len(tree) in (40, 64) and all(c in "0123456789abcdef" for c in tree)
    return tree if done.returncode == 0 and is_id else "unknown"


def record_paths(record_dir: Path, kind: str, lane: str) -> tuple[Path, Path]:
    """The inventory and the device-open record one lane's run leaves in `record_dir`."""
    return record_dir / f"{kind}-inventory.json", record_dir / f"{kind}-{lane}-opens.tsv"


def filter_expression(partition: dict[tuple[str, str], str], lane: str) -> str:
    # The partition was reconciled with the inventory first: unknown/new tests
    # were assigned `gpu`, so the host complement never picks them up. Keep
    # host argv bounded.
    selected = collections.defaultdict(list)
    for (binary, name), assigned in sorted(partition.items()):
        include = assigned != "host" if lane == "host" else assigned == lane
        if include:
            selected[binary].append(f"test(={name})")
    terms = []
    for binary, tests in selected.items():
        package, _, target = binary.partition("::")
        target = target or package.replace("-", "_")
        terms.append(
            f"(package(={package}) & binary(={target}) & ({' | '.join(tests)}))"
        )
    expression = " | ".join(terms) or "none()"
    return f"not ({expression})" if lane == "host" else expression


def report(partition: dict[tuple[str, str], str], lane: str) -> str:
    counts = collections.Counter(partition.values())
    lines = [f"GPU archive partition: {dict(sorted(counts.items()))}; executing {lane}."]
    for (binary, name), assigned in sorted(partition.items()):
        if assigned not in {"host", "gpu"}:
            lines.append(f"NOT RUN ({assigned}): {binary} {name}")
    return "\n".join(lines) + "\n"


def failure_names(output: str) -> list[str]:
    """The nextest `FAIL [...]` lines of a run, in order, without duplicates."""
    names = []
    for line in ANSI_ESCAPE.sub("", output).splitlines():
        match = FAILED_TEST.match(line)
        if match:
            name = match.group(1).strip()
            if name not in names:
                names.append(name)
    return names


def failure_report(
    kind: str,
    lane: str,
    source: str,
    failing: list[str],
    tail: str,
) -> str:
    """The names of the failing tests and the tail of the failing test output."""
    names = "\n".join(f"- {name}" for name in failing) or "- (no FAIL line in test output)"
    return (
        f"GPU test failure: {kind} {lane} lane ({source})\n\n"
        f"Failing tests ({len(failing)}):\n{names}\n\n"
        f"Last {FAILURE_TAIL_LINES} lines of the failing test output:\n"
        f"```text\n{tail.rstrip()}\n```\n"
    )


def run_tests(command: list[str], env: dict[str, str]) -> tuple[int, list[str], str]:
    """Run the test command, streaming its output while keeping its failure tail."""
    failing: list[str] = []
    tail: collections.deque[str] = collections.deque(maxlen=FAILURE_TAIL_LINES)
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        env=env,
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            plain = ANSI_ESCAPE.sub("", line)
            match = FAILED_TEST.match(plain)
            if match:
                name = match.group(1).strip()
                if name not in failing:
                    failing.append(name)
            tail.append(plain.rstrip("\n"))
        code = process.wait()
    return code, failing, "\n".join(tail)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=KINDS)
    parser.add_argument("--lane", required=True, choices=("host", "gpu"))
    parser.add_argument("--archive-file", required=True, type=Path)
    parser.add_argument("--workspace-remap", type=Path, default=Path.cwd())
    parser.add_argument(
        "--archive-key",
        default="",
        help="Content key the archive was served under (its artifact name)",
    )
    parser.add_argument(
        "--checkout-revision",
        default="",
        help="Commit the archive binaries were built from",
    )
    parser.add_argument(
        "--record-dir",
        type=Path,
        default=os.environ.get("TENFERRO_DEVICE_RECORD_DIR") or None,
        help="Write the inventory and the per-test device-open record here (#3166)",
    )
    args = parser.parse_args()
    partition = read_partition(Path(__file__).with_name(f"{args.kind}_test_partition.tsv"))
    # Pins take effect immediately, even when the generated table predates them.
    partition |= read_exceptions(EXCEPTIONS, args.kind)
    with tempfile.TemporaryDirectory(prefix="tenferro-tests-") as temporary:
        root = Path(temporary)
        subprocess.run([
            "cargo", "nextest", "list", "--archive-file", str(args.archive_file),
            "--extract-to", temporary, "--workspace-remap", str(args.workspace_remap),
            "--list-type", "binaries-only", "--message-format", "json",
        ], check=True, stdout=subprocess.DEVNULL)
        # Reuse the extraction for listing and execution; never rebuild on RunPod.
        reuse = [
            "--cargo-metadata", str(root / "target/nextest/cargo-metadata.json"),
            "--binaries-metadata", str(root / "target/nextest/binaries-metadata.json"),
            "--target-dir-remap", str(root / "target"),
            "--workspace-remap", str(args.workspace_remap),
        ]
        listed = subprocess.run([
            "cargo", "nextest", "list", *reuse, "--message-format", "json",
        ], check=True, capture_output=True, text=True)
        source = provenance(args)
        partition, warnings = validate_inventory(json.loads(listed.stdout), partition, source)
        for warning in warnings:
            title = warning.removeprefix("WARNING: ")
            print(f"::warning title=GPU test partition::{title}", flush=True)
        summary = report(partition, args.lane)
        if warnings:
            summary = "\n".join(warnings) + "\n" + summary
        print(f"Validated {args.kind} {args.lane}: {source}", flush=True)
        print(summary, flush=True)
        if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(summary_path, "a") as stream:
                stream.write(f"```text\n{summary}```\n")
        env = os.environ.copy()
        if args.record_dir:
            inventory_path, opens_path = record_paths(args.record_dir, args.kind, args.lane)
            args.record_dir.mkdir(parents=True, exist_ok=True)
            inventory_path.write_text(listed.stdout)
            # The tree the archive was tested at: the regeneration on main trusts the inventory
            # to be main's only when this equals main's tree (gpu_partition_regen.py).
            (args.record_dir / "source-tree.txt").write_text(source_tree(args.workspace_remap) + "\n")
            # Present and empty means "ran, nothing opened a device"; absent means "not run".
            opens_path.write_text("")
            env["TENFERRO_DEVICE_OPEN_RECORD"] = str(opens_path.resolve())
        timeout_profile = []
        if args.lane == "gpu":
            env["TENFERRO_REQUIRE_GPU"] = "1"
            timeout_profile = [
                "--config-file", str(Path(__file__).with_name("gpu_nextest.toml")),
                "--profile", "gpu-ci",
            ]
        code, failing, tail = run_tests([
            "cargo", "nextest", "run", *timeout_profile, *reuse, "--run-ignored", "all",
            "--no-fail-fast", "-j", "1", "-E", filter_expression(partition, args.lane),
        ], env)
        if code != 0:
            block = failure_report(args.kind, args.lane, source, failing, tail)
            print(block, flush=True)
            if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
                with open(summary_path, "a") as stream:
                    stream.write(block)
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
