#!/usr/bin/env python3
"""Run an audited, exhaustive host/device partition of a nextest archive."""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import subprocess
import tempfile

LANES = {"host", "gpu", "two-gpu", "compile-only", "benchmark", "external-tool"}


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
    """Reconcile the table with the archive's inventory; return it and the warnings.

    A test the table does not list runs on the device (nothing is skipped, and the
    device-open record of that run classifies it); a listed test the archive lacks is
    dropped. Neither stops the gate (#3166): the table follows the record, regenerated
    by gpu_partition_record.py, not the other way round.
    """
    actual = inventory_tests(inventory)
    if not actual or len(actual) != inventory["test-count"]:
        raise ValueError("empty or inconsistent nextest inventory")
    added = sorted(actual - set(partition))
    removed = sorted(set(partition) - actual)
    reconciled = {key: lane for key, lane in partition.items() if key in actual}
    reconciled.update(dict.fromkeys(added, "gpu"))
    warnings = [
        f"unclassified test runs in the gpu lane: {binary} {name} ({source}); "
        f"regenerate the table with scripts/ci/gpu_partition_record.py"
        for binary, name in added
    ] + [
        f"partition row absent from the archive, dropped: {binary} {name} ({source})"
        for binary, name in removed
    ]
    return reconciled, warnings


def record_paths(record_dir: Path, kind: str, lane: str) -> tuple[Path, Path]:
    """The inventory and the device-open record one lane's run leaves in `record_dir`."""
    return record_dir / f"{kind}-inventory.json", record_dir / f"{kind}-{lane}-opens.tsv"


def filter_expression(partition: dict[tuple[str, str], str], lane: str) -> str:
    # validate_inventory reconciled the table with the inventory first (new tests
    # are `gpu`), so the complement is exhaustive. Keep host argv bounded.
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=("cuda", "pjrt"))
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
            print(f"::warning title=GPU test partition::{warning}", flush=True)
        summary = report(partition, args.lane)
        if warnings:
            summary += "".join(f"WARNING: {warning}\n" for warning in warnings)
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
        subprocess.run([
            "cargo", "nextest", "run", *timeout_profile, *reuse, "--run-ignored", "all",
            "--no-fail-fast", "-j", "1", "-E", filter_expression(partition, args.lane),
        ], check=True, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
