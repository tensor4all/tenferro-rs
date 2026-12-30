#!/usr/bin/env python3
"""Check the frozen one-route stage-2 inventories and CI coverage.

Run from the repository root (CI runs it in the host job of ci-one-route.yml):
  python3 scripts/check-one-route-inventory.py
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INV = ROOT / "docs/design/one-route-stage2"
TENF_BASE = "99666418ed3522d8b4369101ccf3826fdb006a39"
SCI_BASE = "87032c786a7ef05f03e3ffacdb7f90518b463217"


def fail(message: str) -> None:
    print(f"one-route inventory check failed: {message}", file=sys.stderr)
    raise SystemExit(1)


def load(name: str) -> dict:
    path = INV / name
    if not path.is_file():
        fail(f"missing {path.relative_to(ROOT)}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        fail(f"{name}: invalid JSON: {exc}")


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def has_commit(commit: str) -> bool:
    try:
        subprocess.run(
            ["git", "-C", str(ROOT), "cat-file", "-e", f"{commit}^{{commit}}"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except subprocess.CalledProcessError:
        return False


def baseline_test_inventory(commit: str, pathspecs: list[str]) -> dict[str, list[str]]:
    hits = git("grep", "-n", "#\\[test\\]", commit, "--", *pathspecs).splitlines()
    by_file: dict[str, list[str]] = {}
    cache: dict[str, list[str]] = {}
    for hit in hits:
        _, path, line_s, _ = hit.split(":", 3)
        line_no = int(line_s)
        if path not in cache:
            cache[path] = git("show", f"{commit}:{path}").splitlines()
        lines = cache[path]
        name = None
        for i in range(line_no, min(len(lines), line_no + 40)):
            match = re.search(r"\bfn\s+([A-Za-z0-9_$]+)", lines[i])
            if match:
                name = match.group(1)
                if name == "$name":
                    name = f"macro:$name@line{line_no}"
                break
        if name is None:
            fail(f"no fn after {path}:{line_no} at {commit}")
        by_file.setdefault(path, []).append(name)
    return dict(sorted(by_file.items()))


def check_tests(stage2: dict) -> None:
    tests = load("tests.json")
    if tests.get("schema_version") != 1:
        fail("tests.json: unsupported schema_version")
    refs = tests.get("references", {})
    tenf = refs.get("tenferro-rs", {})
    sci = refs.get("tenferro-sci-rs", {})
    if tenf.get("commit") != TENF_BASE or sci.get("commit") != SCI_BASE:
        fail("tests.json: base commits differ from stage2.json")
    for label, ref in (("tenferro-rs", tenf), ("tenferro-sci-rs", sci)):
        files = ref.get("files", {})
        count = sum(len(v) for v in files.values())
        if count != ref.get("test_count") or len(files) != ref.get("file_count"):
            fail(f"tests.json: {label} counts do not match its file map")
        if count == 0:
            fail(f"tests.json: {label} is empty")
    if has_commit(TENF_BASE):
        regenerated = baseline_test_inventory(
            TENF_BASE,
            ["crates/**/*.rs", "ext/experiments/**/*.rs", "docs/tutorial-code/**/*.rs"],
        )
        if regenerated != tenf["files"]:
            fail("tests.json: tenferro-rs inventory differs from the base commit")
    else:
        print(f"note: base commit {TENF_BASE[:9]} is unavailable; skipping git regeneration")


def check_capabilities(stage2: dict) -> None:
    caps = load("capabilities.json")
    if caps.get("schema_version") != 1:
        fail("capabilities.json: unsupported schema_version")
    if caps.get("tenferro_rs_commit") != TENF_BASE:
        fail("capabilities.json: base commit differs from stage2.json")
    api_ops = caps.get("api_ops", {})
    expected = stage2["scope"]
    if api_ops.get("core", {}).get("count") != expected["core_ops"]:
        fail(f"capabilities.json: core op count is not {expected['core_ops']}")
    if api_ops.get("linalg", {}).get("count") != expected["linalg_ops"]:
        fail(f"capabilities.json: linalg op count is not {expected['linalg_ops']}")
    for family in ("core", "linalg", "eager_ad"):
        section = api_ops.get(family, {})
        names = [op["name"] for op in section.get("ops", [])]
        if len(names) != section.get("count") or len(set(names)) != len(names):
            fail(f"capabilities.json: {family} op list and count disagree")
    # The old crates stay untouched in stage 2; their generated page must agree.
    current = (ROOT / "docs/spec/generated/api-ops.md").read_text()
    for family in ("core", "linalg", "eager_ad"):
        begin = f"<!-- api-ops:{family}:begin -->"
        end = f"<!-- api-ops:{family}:end -->"
        if begin not in current or end not in current:
            fail(f"docs/spec/generated/api-ops.md: missing {family} section")
        section = current.split(begin)[1].split(end)[0]
        head = section.split("### Destination policy")[0]
        names = []
        for line in head.splitlines():
            if line.startswith("| `"):
                names.append(line.split("`")[1])
        frozen = [op["name"] for op in api_ops[family]["ops"]]
        if names != frozen:
            fail(f"api-ops.md {family} ops differ from the frozen capability inventory")
    if has_commit(TENF_BASE):
        for path, digest in caps.get("backend_capability", {}).get("descriptor", {}).items():
            blob = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{TENF_BASE}:{path}"])
            if hashlib.sha256(blob).hexdigest() != digest:
                fail(f"capabilities.json: digest mismatch for {path} at base commit")
    if caps.get("backend_capability", {}).get("cuda_table_count", 0) == 0:
        fail("capabilities.json: empty CUDA capability table")


def check_benchmarks(stage2: dict) -> None:
    bench = load("benchmarks.json")
    baseline = bench.get("baseline", {})
    if bench.get("schema_version") != 1:
        fail("benchmarks.json: unsupported schema_version")
    if baseline.get("tenferro_rs_commit") != TENF_BASE:
        fail("benchmarks.json: base commit differs from stage2.json")
    suites = baseline.get("suites", {})
    rows_by_suite = baseline.get("rows", {})
    if not suites or set(suites) != set(rows_by_suite):
        fail("benchmarks.json: suite summary and row map disagree")
    total = 0
    for suite_id, summary in suites.items():
        rows = rows_by_suite[suite_id]
        if len(rows) != summary.get("tenferro_row_count"):
            fail(f"benchmarks.json: {suite_id} row count mismatch")
        if not summary.get("threads"):
            fail(f"benchmarks.json: {suite_id} has no thread counts")
        seen = set()
        for row in rows:
            key = (row.get("case"), row.get("group"), row.get("backend"))
            if key in seen:
                fail(f"benchmarks.json: duplicate row {key} in {suite_id}")
            seen.add(key)
            if row.get("status") == "ok" and row.get("median") is None:
                fail(f"benchmarks.json: ok row without median {key} in {suite_id}")
        total += len(rows)
    if total != baseline.get("tenferro_row_count"):
        fail("benchmarks.json: total tenferro row count mismatch")
    if not baseline.get("fused_programs"):
        fail("benchmarks.json: fused programs are not inventoried")
    if baseline.get("total_row_count", 0) < total:
        fail("benchmarks.json: total row count is smaller than the tenferro rows")


def check_stage2() -> dict:
    stage2 = load("stage2.json")
    if stage2.get("schema_version") != 1 or stage2.get("stage") != 2:
        fail("stage2.json: not the stage-2 inventory")
    if stage2.get("base_commits", {}).get("tenferro-rs") != TENF_BASE:
        fail("stage2.json: wrong tenferro-rs base commit")
    if stage2.get("base_commits", {}).get("tenferro-sci-rs") != SCI_BASE:
        fail("stage2.json: wrong tenferro-sci-rs base commit")
    scope = stage2.get("scope", {})
    if scope.get("core_ops") != 86 or scope.get("linalg_ops") != 23 or scope.get("cpu_thread_pool") is not True:
        fail("stage2.json: scope is not 86 core ops, 23 linalg ops, CPU thread pool")
    counterparts = stage2.get("counterparts", [])
    if len(counterparts) != 4:
        fail("stage2.json: counterpart table must have four stage-2 rows")
    expected_owners = [
        ("gauges", "tlinalg"),
        ("Householder QR", "tlinalg"),
        ("conversion between dtypes", "strided-kernel"),
        ("alpha * op + beta * out", "strided-basic"),
    ]
    for row, (needle, owner) in zip(counterparts, expected_owners):
        if row.get("stage") != 2 or needle not in row.get("part", "") or row.get("owner") != owner:
            fail(f"stage2.json: counterpart row does not match {needle} -> {owner}")
    for name, meta in stage2.get("inventory_files", {}).items():
        path = INV / name
        if not path.is_file():
            fail(f"stage2.json: missing inventory file {name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta.get("sha256"):
            fail(f"stage2.json: digest mismatch for {name}")
    return stage2


def check_ci_packages() -> None:
    workflow = (ROOT / ".github/workflows/ci-one-route.yml").read_text()
    if "scripts/one-route-ci-packages.py" not in workflow:
        fail("ci-one-route.yml host job does not use scripts/one-route-ci-packages.py")
    output = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/one-route-ci-packages.py")], text=True
    ).splitlines()
    packages = set(output)
    required = {"tenferro-core", "tenferro-one-route-fft", "tenferro-cpu"}
    missing = required - packages
    if missing:
        fail(f"one-route host packages are missing {sorted(missing)}")
    # Every new unpublished workspace crate under crates/ must be covered.
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text())
    for member in manifest["workspace"]["members"]:
        member_path = ROOT / member
        try:
            rel = member_path.relative_to(ROOT)
        except ValueError:
            continue
        if not rel.parts or rel.parts[0] != "crates":
            continue
        cargo_toml = member_path / "Cargo.toml"
        if not cargo_toml.is_file():
            continue
        package = tomllib.loads(cargo_toml.read_text()).get("package", {})
        name = package.get("name")
        if not name or name in {"tenferro-mpi-capi"}:
            continue
        is_new = True
        if has_commit(TENF_BASE):
            try:
                subprocess.run(
                    ["git", "-C", str(ROOT), "cat-file", "-e", f"{TENF_BASE}:{rel.as_posix()}/Cargo.toml"],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                is_new = False
            except subprocess.CalledProcessError:
                is_new = True
        if (is_new or package.get("publish") is False) and name not in packages:
            fail(f"one-route crate {name} is not covered by the one-route host job")
    print("one-route host packages:", ", ".join(sorted(packages)))


def main() -> int:
    stage2 = check_stage2()
    check_tests(stage2)
    check_capabilities(stage2)
    check_benchmarks(stage2)
    check_ci_packages()
    tests = load("tests.json")["references"]
    print(
        "one-route stage-2 inventory ok: "
        f"core={stage2['scope']['core_ops']} linalg={stage2['scope']['linalg_ops']} "
        f"tests(tenferro-rs)={tests['tenferro-rs']['test_count']} "
        f"tests(tenferro-sci-rs)={tests['tenferro-sci-rs']['test_count']} "
        f"benchmark_rows={load('benchmarks.json')['baseline']['tenferro_row_count']} "
        f"counterparts={len(stage2['counterparts'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
