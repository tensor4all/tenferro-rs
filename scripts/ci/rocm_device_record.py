#!/usr/bin/env python3
"""Run the ROCm device tests once and write the run's record (issue #3014).

Usage: rocm_device_record.py --output PATH -- <nextest command ...>

The command runs with the dynamic loader's own trace (`LD_DEBUG=files`), written per process
into a scratch directory, so the record names the ROCm libraries the test processes actually
initialised, including those opened with `dlopen`. That matters because hipTensor develop
(`/opt/hiptensor-0ce76be`) and the ROCm 7.2.x copy share a soname: the soname alone does not
say which one ran. The record is JSON and is also printed to stdout, so the job log carries
it as well as the uploaded artifact.

The run fails (non-zero exit, record still written) when the command fails, when its output
has no nextest summary line, or when the summary reports no test run, a skipped test or fewer
passes than runs. Each guard names one way the lane could otherwise be green while proving
nothing: a filter or feature change that selects no test, or a skip.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

# `Summary [   2.898s] 11 tests run: 11 passed, 0 skipped` (nextest), possibly with
# `, N failed` and other counts in between.
_SUMMARY = re.compile(r"^\s*Summary \[[^\]]*\] (\d+) tests? run: (.*)$")
_COUNT = re.compile(r"(\d+) (passed|failed|skipped|timed out|leaky|flaky)")
# glibc `LD_DEBUG=files` prints `calling init: <path>` once per object it initialises.
_INIT = re.compile(r"calling init: (\S+)")
# The ROCm user-space stack: HIP, HSA, rocBLAS/rocSOLVER/rocFFT, hipTensor, comgr, amdgpu drm.
_ROCM_LIBRARY = re.compile(r"/(rocm[^/]*|hiptensor[^/]*|amdgpu)/|lib(amd|hip|hsa|roc)", re.I)


def parse_summary(output: str) -> dict[str, object] | None:
    """Return the last nextest summary line of `output` and its counts, or None."""

    found = None
    for line in output.splitlines():
        match = _SUMMARY.match(line)
        if match:
            counts = {name.replace(" ", "_"): int(n) for n, name in _COUNT.findall(match.group(2))}
            found = {"line": line.strip(), "run": int(match.group(1)), **counts}
    return found


def summary_problems(summary: dict[str, object] | None) -> list[str]:
    """Reasons the summary does not show every selected test run and passed."""

    if summary is None:
        return ["no nextest summary line in the output"]
    problems = []
    run = summary["run"]
    if run == 0:
        problems.append("no test ran")
    if summary.get("skipped", 0):
        problems.append(f"{summary['skipped']} skipped")
    if summary.get("passed", 0) != run:
        problems.append(f"{summary.get('passed', 0)} of {run} passed")
    return problems


def opened_libraries(trace_dir: Path) -> list[dict[str, object]]:
    """ROCm/HIP/hipTensor objects the loader initialised in any traced process.

    One entry per resolved file, with the paths the loader named it by (a library found
    through another one's `$ORIGIN/../..` RUNPATH is the same file under a second name).
    """

    by_file: dict[str, set[str]] = {}
    for trace in trace_dir.iterdir():
        for match in _INIT.finditer(trace.read_text(errors="replace")):
            path = match.group(1)
            if _ROCM_LIBRARY.search(path):
                by_file.setdefault(os.path.realpath(path), set()).add(path)
    return [{"realpath": real, "loaded_as": sorted(by_file[real])} for real in sorted(by_file)]


def _probe(command: list[str]) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        return f"unavailable: {error}"
    return done.stdout


def device_description() -> dict[str, object]:
    """`rocm-smi --showproductname` lines and the gfx targets `rocminfo` lists."""

    smi = _probe(["rocm-smi", "--showproductname"])
    product = [
        re.sub(r"\s+", " ", line).strip()
        for line in smi.splitlines()
        if line.startswith("GPU[") or line.startswith("unavailable")
    ]
    gfx = sorted(set(re.findall(r"^\s*Name:\s+(gfx\w+)", _probe(["rocminfo"]), re.MULTILINE)))
    return {"rocm_smi_product": product, "gfx_targets": gfx}


def head_sha() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    return _probe(["git", "rev-parse", "HEAD"]).strip()


def worktree_dirty() -> bool:
    return bool(_probe(["git", "status", "--porcelain", "--untracked-files=no"]).strip())


def run(command: list[str], output: Path) -> int:
    with tempfile.TemporaryDirectory(prefix="rocm-ld-trace-") as scratch:
        environment = os.environ.copy()
        environment["LD_DEBUG"] = "files"
        environment["LD_DEBUG_OUTPUT"] = str(Path(scratch) / "ld")
        lines = []
        with subprocess.Popen(
            command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                lines.append(line)
        returncode = process.returncode
        libraries = opened_libraries(Path(scratch))
    summary = parse_summary("".join(lines))
    problems = summary_problems(summary)
    if returncode != 0:
        problems.insert(0, f"command exited with {returncode}")
    record = {
        "issue": "tensor4all/tenferro-rs#3014",
        "head_sha": head_sha(),
        "worktree_dirty": worktree_dirty(),
        "host": socket.gethostname(),
        "device": device_description(),
        "run_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "github_run": {
            key: os.environ[key]
            for key in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_WORKFLOW", "GITHUB_REF")
            if key in os.environ
        },
        "command": command,
        "opened_rocm_libraries": libraries,
        "hiptensor_opened": [lib["realpath"] for lib in libraries if "hiptensor" in lib["realpath"].lower()],
        "nextest_summary": summary,
        "passed": not problems,
        "problems": problems,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2) + "\n"
    output.write_text(text)
    print(f"ROCm device record ({output}):\n{text}", end="", flush=True)
    for problem in problems:
        print(f"rocm-device: {problem}", file=sys.stderr)
    return 0 if not problems else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the test command after --")
    return run(command, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
