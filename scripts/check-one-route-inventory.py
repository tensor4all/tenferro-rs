#!/usr/bin/env python3
"""Check the frozen one-route stage-2 and stage-3 inventories and CI coverage.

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
STAGE3_INV = ROOT / "docs/design/one-route-stage3"
TENF_BASE = "99666418ed3522d8b4369101ccf3826fdb006a39"
SCI_BASE = "87032c786a7ef05f03e3ffacdb7f90518b463217"
STAGE3_ROUTE_HEAD = "0edec2cab3abc6dd0b389f2231221c32a8b64c69"
STAGE3_MAIN_HEAD = "39797dbbe1e7f9bee944c6672a69f06e577c036b"
STAGE3_AD_COMMIT = "c86b7f13d505f183db97e896f4cf1eb9f6f41641"
STAGE3_LINALG_AD_COMMIT = "ec5bba99d9d6d0fc5ecb98dfe62b1576753c28dd"


def fail(message: str) -> None:
    print(f"one-route inventory check failed: {message}", file=sys.stderr)
    raise SystemExit(1)


def load(name: str, base: Path = INV) -> dict:
    path = base / name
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


def check_stage3() -> dict:
    stage3 = load("stage3.json", STAGE3_INV)
    if stage3.get("schema_version") != 1 or stage3.get("stage") != 3:
        fail("stage3.json: not the stage-3 inventory")
    if stage3.get("issue") != 3519 or stage3.get("contract") != 3453:
        fail("stage3.json: wrong issue or contract")
    bases = stage3.get("base_commits", {})
    expected_bases = {
        "redesign_one_route": STAGE3_ROUTE_HEAD,
        "main": STAGE3_MAIN_HEAD,
        "tenferro_ad": STAGE3_AD_COMMIT,
        "tenferro_linalg_ad": STAGE3_LINALG_AD_COMMIT,
    }
    if bases != expected_bases:
        fail("stage3.json: base commits differ from the frozen stage-3 bases")
    scope = stage3.get("scope", {})
    if (
        scope.get("new_crate") != "tenferro-route-ad"
        or scope.get("library") != "tenferro_route_ad"
        or scope.get("publish") is not False
    ):
        fail("stage3.json: new AD crate is not tenferro-route-ad (unpublished)")
    ledger = {row.get("closing_stage"): row for row in stage3.get("deferred_ledger", [])}
    if set(ledger) != {4, 5, 6}:
        fail("stage3.json: deferred ledger must list stages 4, 5 and 6")
    required_items = {
        4: ["tracing/prepare/run", "Map fusion", "sub-programs", "callee AD", "checkpoint"],
        5: ["GPU"],
        6: ["families and bindings"],
    }
    for stage, items in required_items.items():
        listed = ledger[stage].get("items", [])
        for item in items:
            if not any(item.lower() in entry.lower() for entry in listed):
                fail(f"stage3.json: deferred ledger stage {stage} is missing {item!r}")
    for name, meta in stage3.get("inventory_files", {}).items():
        path = STAGE3_INV / name
        if not path.is_file():
            fail(f"stage3.json: missing inventory file {name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta.get("sha256"):
            fail(f"stage3.json: digest mismatch for {name}")
    return stage3


def check_stage3_tests() -> dict:
    tests = load("tests.json", STAGE3_INV)
    if tests.get("schema_version") != 1:
        fail("stage3 tests.json: unsupported schema_version")
    ref = tests.get("reference", {})
    if ref.get("commit") != STAGE3_MAIN_HEAD:
        fail("stage3 tests.json: commit differs from stage3.json")
    if ref.get("old_tenferro_ad_commit") != STAGE3_AD_COMMIT:
        fail("stage3 tests.json: old tenferro-ad commit differs from stage3.json")
    if ref.get("old_tenferro_linalg_ad_commit") != STAGE3_LINALG_AD_COMMIT:
        fail("stage3 tests.json: old linalg AD commit differs from stage3.json")
    pathspecs = ["crates/tenferro-ad/**/*.rs", "crates/tenferro-linalg/src/ad/**/*.rs"]
    if ref.get("pathspecs") != pathspecs:
        fail("stage3 tests.json: pathspecs differ from the frozen old AD paths")
    files = ref.get("files", {})
    count = sum(len(v) for v in files.values())
    if count != ref.get("test_count") or len(files) != ref.get("file_count"):
        fail("stage3 tests.json: counts do not match its file map")
    if count == 0:
        fail("stage3 tests.json: empty old AD test inventory")
    areas = {
        "tenferro-ad": {p: v for p, v in files.items() if p.startswith("crates/tenferro-ad/")},
        "tenferro-linalg/src/ad": {
            p: v for p, v in files.items() if p.startswith("crates/tenferro-linalg/src/ad/")
        },
    }
    for label, area_files in areas.items():
        expected = ref.get("by_area", {}).get(label, {})
        if expected.get("test_count") != sum(len(v) for v in area_files.values()):
            fail(f"stage3 tests.json: {label} test_count mismatch")
        if expected.get("file_count") != len(area_files):
            fail(f"stage3 tests.json: {label} file_count mismatch")
    if has_commit(STAGE3_MAIN_HEAD):
        regenerated = baseline_test_inventory(STAGE3_MAIN_HEAD, pathspecs)
        if regenerated != files:
            fail("stage3 tests.json: old AD test inventory differs from main")
    else:
        print(f"note: main commit {STAGE3_MAIN_HEAD[:9]} is unavailable; skipping git regeneration")
    return tests


def check_stage3_benchmarks() -> dict:
    bench = load("benchmarks.json", STAGE3_INV)
    if bench.get("schema_version") != 1:
        fail("stage3 benchmarks.json: unsupported schema_version")
    source = bench.get("source", {})
    if source.get("tenferro_rs_commit") != TENF_BASE:
        fail("stage3 benchmarks.json: source commit differs from the stage-2 baseline")
    stage2_bench = load("benchmarks.json")
    stage2_bytes = (INV / "benchmarks.json").read_bytes()
    if source.get("inventory_sha256") != hashlib.sha256(stage2_bytes).hexdigest():
        fail("stage3 benchmarks.json: stage-2 inventory digest mismatch")
    if source.get("tenferro_benchmark_commit") != stage2_bench["baseline"].get(
        "tenferro_benchmark_commit"
    ) or source.get("target_profile") != stage2_bench["baseline"].get("target_profile"):
        fail("stage3 benchmarks.json: benchmark source metadata differs from stage 2")
    rows = stage2_bench["baseline"]["rows"]
    expected_rows = {
        "cpu/cpu_ops": [row for row in rows["cpu/cpu_ops"] if row["case"].startswith("grad_sum_")],
        "cpu/linalg_jvp_vjp": list(rows["cpu/linalg_jvp_vjp"]),
        "cpu/perf_issues": [
            row
            for row in rows["cpu/perf_issues"]
            if "eager" in row["case"] or "trace" in row["case"]
        ],
    }
    if bench.get("rows") != expected_rows:
        fail("stage3 benchmarks.json: frozen rows differ from the stage-2 baseline selection")
    if bench.get("row_counts_by_suite") != {
        suite: len(selected) for suite, selected in expected_rows.items()
    }:
        fail("stage3 benchmarks.json: suite row counts mismatch")
    if bench.get("row_count") != sum(len(selected) for selected in expected_rows.values()):
        fail("stage3 benchmarks.json: total row count mismatch")
    selection = bench.get("selection", {})
    expected_cases = {
        "grad_sum_*": sorted({row["case"] for row in expected_rows["cpu/cpu_ops"]}),
        "cpu/linalg_jvp_vjp": sorted({row["case"] for row in expected_rows["cpu/linalg_jvp_vjp"]}),
        "eager-tracked cpu/perf_issues": sorted(
            {row["case"] for row in expected_rows["cpu/perf_issues"]}
        ),
    }
    expected_counts = {
        "grad_sum_*": len(expected_rows["cpu/cpu_ops"]) + len(expected_rows["cpu/linalg_jvp_vjp"]),
        "cpu/linalg_jvp_vjp": len(expected_rows["cpu/linalg_jvp_vjp"]),
        "eager-tracked cpu/perf_issues": len(expected_rows["cpu/perf_issues"]),
    }
    for key, cases in expected_cases.items():
        entry = selection.get(key, {})
        if entry.get("cases") != cases or entry.get("row_count") != expected_counts[key]:
            fail(f"stage3 benchmarks.json: selection {key} mismatch")
    if selection["grad_sum_*"].get("suites") != ["cpu/cpu_ops", "cpu/linalg_jvp_vjp"]:
        fail("stage3 benchmarks.json: grad_sum_* suites mismatch")
    return bench


def check_stage3_oracles() -> dict:
    oracle = load("oracle_support.json", STAGE3_INV)
    if oracle.get("schema_version") != 1:
        fail("stage3 oracle_support.json: unsupported schema_version")
    if oracle.get("tenferro_rs_commit") != STAGE3_MAIN_HEAD:
        fail("stage3 oracle_support.json: commit differs from stage3.json")
    repo = oracle.get("oracle_repository", {})
    harness = oracle.get("replay_harness", {})
    expected_harness_paths = [
        "crates/tenferro-linalg/tests/integration/ad_support_manifest.rs",
        "crates/tenferro-linalg/tests/integration/oracle_replay.rs",
        "crates/tenferro-linalg/tests/oracle_replay/db.rs",
        "crates/tenferro-linalg/tests/oracle_replay/replay.rs",
        "crates/tenferro-linalg/tests/oracle_replay/support.rs",
    ]
    if list(harness) != expected_harness_paths:
        fail("stage3 oracle_support.json: replay harness file list mismatch")
    support = oracle.get("support_manifest", {})
    if support.get("path") != "crates/tenferro-linalg/tests/integration/ad_support_manifest.rs":
        fail("stage3 oracle_support.json: support manifest path mismatch")
    op_kinds = support.get("op_kinds", [])
    if len(op_kinds) != support.get("op_kind_count") or len(op_kinds) != 26:
        fail("stage3 oracle_support.json: linalg AD op kind list mismatch")
    if len(set(op_kinds)) != len(op_kinds):
        fail("stage3 oracle_support.json: duplicate linalg AD op kinds")
    replay_kinds = oracle.get("replay_kinds", [])
    if len(replay_kinds) != 20 or len(set(replay_kinds)) != len(replay_kinds):
        fail("stage3 oracle_support.json: replay kind list mismatch")
    exceptions = oracle.get("exceptions", {})
    if exceptions.get("total") != 27:
        fail("stage3 oracle_support.json: exception total is not 27")
    if len(exceptions.get("svd_first_order", [])) != 12:
        fail("stage3 oracle_support.json: SVD exception list mismatch")
    if len(exceptions.get("lstsq_first_order", [])) != 7:
        fail("stage3 oracle_support.json: LSTSQ exception list mismatch")
    if len(exceptions.get("x86_first_order_atol", {})) != 8:
        fail("stage3 oracle_support.json: x86 atol exception list mismatch")
    expected = oracle.get("expected", {})
    if (
        expected.get("total_records") != 9653
        or expected.get("supported_records") != 2158
        or expected.get("unsupported_records") != 7493
        or expected.get("supported_hvp_records") != 1347
        or expected.get("expected_error_case_ids")
        != ["eigh_c128_gauge_ill_defined_001", "svd_c128_gauge_ill_defined_001"]
    ):
        fail("stage3 oracle_support.json: expected replay snapshot mismatch")
    if has_commit(STAGE3_MAIN_HEAD):
        tree_sha = git("rev-parse", f"{STAGE3_MAIN_HEAD}:third_party/tensor-ad-oracles").strip()
        if tree_sha != repo.get("tree_sha"):
            fail("stage3 oracle_support.json: oracle tree sha mismatch")
        cases_tree = git(
            "rev-parse", f"{STAGE3_MAIN_HEAD}:third_party/tensor-ad-oracles/cases"
        ).strip()
        if cases_tree != repo.get("cases_tree_sha"):
            fail("stage3 oracle_support.json: oracle cases tree sha mismatch")
        listing = git(
            "ls-tree", "-r", STAGE3_MAIN_HEAD, "--", "third_party/tensor-ad-oracles/cases"
        )
        listing_l = git(
            "ls-tree", "-r", "-l", STAGE3_MAIN_HEAD, "--", "third_party/tensor-ad-oracles/cases"
        )
        lines = listing.strip().splitlines()
        if len(lines) != repo.get("case_file_count"):
            fail("stage3 oracle_support.json: oracle case file count mismatch")
        if hashlib.sha256(listing.encode()).hexdigest() != repo.get("cases_listing_sha256"):
            fail("stage3 oracle_support.json: oracle cases listing digest mismatch")
        if sum(int(line.split()[3]) for line in listing_l.strip().splitlines()) != repo.get(
            "case_bytes"
        ):
            fail("stage3 oracle_support.json: oracle case bytes mismatch")
        records = 0
        error_ids = []
        for line in lines:
            _, path = line.split("\t", 1)
            blob = git("show", f"{STAGE3_MAIN_HEAD}:{path}")
            for raw in blob.splitlines():
                if not raw.strip():
                    continue
                records += 1
                record = json.loads(raw)
                if record.get("expected_behavior") == "error":
                    error_ids.append(record.get("case_id"))
        if records != repo.get("case_record_count"):
            fail("stage3 oracle_support.json: oracle record count mismatch")
        if sorted(error_ids) != expected.get("expected_error_case_ids"):
            fail("stage3 oracle_support.json: expected-error case ids mismatch")
        for path, meta in harness.items():
            content = git("show", f"{STAGE3_MAIN_HEAD}:{path}")
            if hashlib.sha256(content.encode()).hexdigest() != meta.get("sha256"):
                fail(f"stage3 oracle_support.json: digest mismatch for {path}")
            if len(re.findall(r"#\[test\]", content)) != meta.get("test_count"):
                fail(f"stage3 oracle_support.json: test count mismatch for {path}")
    else:
        print(f"note: main commit {STAGE3_MAIN_HEAD[:9]} is unavailable; skipping oracle verification")
    return oracle


def check_ci_packages() -> None:
    workflow = (ROOT / ".github/workflows/ci-one-route.yml").read_text()
    if "scripts/one-route-ci-packages.py" not in workflow:
        fail("ci-one-route.yml host job does not use scripts/one-route-ci-packages.py")
    output = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/one-route-ci-packages.py")], text=True
    ).splitlines()
    packages = set(output)
    required = {"tenferro-core", "tenferro-one-route-fft", "tenferro-route-ad", "tenferro-cpu"}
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
    stage3 = check_stage3()
    stage3_tests = check_stage3_tests()
    stage3_bench = check_stage3_benchmarks()
    check_stage3_oracles()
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
    print(
        "one-route stage-3 inventory ok: "
        f"old_ad_tests={stage3_tests['reference']['test_count']} "
        f"tracked_ad_rows={stage3_bench['row_count']} "
        f"deferred_stages={len(stage3['deferred_ledger'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
