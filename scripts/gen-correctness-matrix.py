#!/usr/bin/env python3
"""Generate docs/reference/correctness-matrix.md from the existing oracles and tests.

Inputs (nothing here is hand-written data):

* the vendored oracle database ``third_party/tensor-ad-oracles/cases`` (inventory,
  input shapes, seeds, PyTorch version);
* the per-case results written by the oracle replay harness when it runs with
  ``ORACLE_REPLAY_REPORT=<file>`` (status and max error per derivative);
* ``docs/oracle/tensor-ad-oracles-support.md`` (which families have no replay adapter yet,
  and the finite-difference-checked operations);
* a scan of ``crates/**/*.rs`` test names for zero-sized / strided / CUDA tests.

Usage::

    python3 scripts/gen-correctness-matrix.py --run            # replay, then write the page
    python3 scripts/gen-correctness-matrix.py --results r.jsonl  # write the page from a replay report
    python3 scripts/gen-correctness-matrix.py --check          # page still matches the DB inventory
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_CASES = ROOT / "third_party" / "tensor-ad-oracles" / "cases"
SUPPORT_DOC = ROOT / "docs" / "oracle" / "tensor-ad-oracles-support.md"
PAGE = ROOT / "docs" / "reference" / "correctness-matrix.md"

DTYPES = [("float32", "f32"), ("float64", "f64"), ("complex64", "c32"), ("complex128", "c64")]
CLASSES = ["normal", "zero-sized", "strided", "high rank"]
HIGH_RANK = 4  # an input tensor of rank >= 4 (two or more batch dims on a matrix op)
INVENTORY_MARK = "<!-- inventory: "


def tensor_shapes(record: dict) -> list[list[int]]:
    return [t["shape"] for t in record["inputs"].values() if isinstance(t, dict) and "shape" in t]


def case_class(record: dict) -> str:
    """Case class of an oracle record, decided from its input shapes and layout."""
    tensors = [t for t in record["inputs"].values() if isinstance(t, dict) and "shape" in t]
    if any(0 in t["shape"] for t in tensors):
        return "zero-sized"
    if any(t.get("order") not in (None, "row_major") for t in tensors):
        return "strided"
    if any(len(t["shape"]) >= HIGH_RANK for t in tensors):
        return "high rank"
    return "normal"


def load_db() -> list[dict]:
    records = []
    for path in sorted(DB_CASES.glob("*/*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def load_results(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            entry = json.loads(line)
            out[entry["case_id"]] = entry
    return out


def parse_support_doc(text: str) -> tuple[dict[tuple[str, str], str], list[tuple[str, str, str]]]:
    """Return (unsupported reasons by (op, family), finite-difference rows (op, path, test))."""
    unsupported: dict[tuple[str, str], str] = {}
    fd_rows: list[tuple[str, str, str]] = []
    section = None
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            continue
        if not line.startswith("|") or line.startswith("| ---") or line.startswith("| op"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if section == "Unsupported" and len(cells) >= 5:
            unsupported[(cells[0], cells[1])] = cells[4]
        elif section == "Crate-Local AD Coverage Outside Replay" and len(cells) >= 4:
            if cells[0] != "manifest op":
                fd_rows.append((cells[0], cells[2], cells[3]))
    return unsupported, fd_rows


TEST_FN = re.compile(r"#\[(?:tokio::)?test[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*(?:pub\s+)?(?:async\s+)?fn\s+(\w+)")
KEYWORDS = {
    "zero-sized": re.compile(r"zero_?siz|zero_?dim|zero_?len|empty|zero_?extent", re.I),
    "strided": re.compile(r"strided|non_?contig|noncontig|permuted|transposed_view", re.I),
}


def scan_tests() -> dict[str, dict[str, int]]:
    """Count test functions per crate whose name marks a case class or a CUDA test."""
    counts: dict[str, dict[str, int]] = collections.defaultdict(lambda: collections.Counter())
    for path in sorted((ROOT / "crates").rglob("*.rs")):
        rel = path.relative_to(ROOT / "crates")
        parts = rel.parts
        if "target" in parts or ("tests" not in parts and "src" not in parts):
            continue
        crate = parts[0]
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        for name in TEST_FN.findall(text):
            counts[crate]["tests"] += 1
            for klass, pattern in KEYWORDS.items():
                if pattern.search(name):
                    counts[crate][klass] += 1
            if re.search(r"cuda|gpu", name, re.I) or re.search(r"cuda|gpu", str(rel), re.I):
                counts[crate]["cuda"] += 1
            if re.search(r"(cpu_cuda|cuda_cpu|matches_cpu|agree|parity)", name, re.I) and re.search(
                r"cuda|gpu", name + str(rel), re.I
            ):
                counts[crate]["cuda_cpu_agreement"] += 1
    return counts


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def environment() -> dict[str, str]:
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gpu = run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    return {
        "commit": run(["git", "rev-parse", "HEAD"]) or "unknown",
        "dirty": "yes" if run(["git", "status", "--porcelain", "--untracked-files=no"]) else "no",
        "cpu": cpu or platform.processor() or "unknown",
        "threads": str(os.cpu_count()),
        "os": f"{platform.system()} {platform.release()}",
        "rustc": run(["rustc", "--version"]) or "unknown",
        "cargo": run(["cargo", "--version"]) or "unknown",
        "gpu": gpu or "none detected (the replay harness does not use a GPU)",
        "cuda": run(["nvcc", "--version"]).splitlines()[-1] if shutil.which("nvcc") else "not installed",
    }


def fmt_err(value: float | None) -> str:
    return "-" if value is None else f"{value:.2e}"


def max_or_none(values):
    values = [v for v in values if v is not None]
    return max(values) if values else None


def span(values: list[float]) -> str:
    low, high = min(values), max(values)
    return f"{low:g}" if low == high else f"{low:g}..{high:g}"


def render(records: list[dict], results: dict[str, dict], env: dict[str, str]) -> str:
    unsupported, fd_rows = parse_support_doc(SUPPORT_DOC.read_text())
    torch_versions = sorted({r["provenance"].get("torch_version", "?") for r in records})
    seeds = sorted({r["provenance"].get("seed") for r in records if "seed" in r["provenance"]})

    # group: (op, dtype) -> class -> list of records
    grouped: dict[tuple[str, str], dict[str, list[dict]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for record in records:
        grouped[(record["op"], record["dtype"])][case_class(record)].append(record)

    def state(record: dict) -> str:
        if record["expected_behavior"] == "error":
            return "expected-error"
        entry = results.get(record["case_id"])
        if entry is not None:
            return entry["status"]
        reason = unsupported.get((record["op"], record["family"]))
        return "unsupported" if reason is not None else "not-run"

    tally = collections.Counter(state(r) for r in records)
    lines: list[str] = []
    add = lines.append
    add("# Correctness matrix")
    add("")
    add("<!-- GENERATED by scripts/gen-correctness-matrix.py; do not edit by hand. -->")
    add(f"{INVENTORY_MARK}records={len(records)} ops={len({r['op'] for r in records})} -->")
    add("")
    add("This page is generated from the vendored oracle database, the per-case results of the")
    add("oracle replay harness and a scan of the test suite. It is regenerated per release with")
    add("`python3 scripts/gen-correctness-matrix.py --run`. Nothing in the tables is typed by hand.")
    add("")
    add("## What this page covers")
    add("")
    add("- **Operations**: the operation families of the `tensor-ad-oracles` database, replayed")
    add("  where a replay adapter exists (linalg and norms) and listed as unsupported otherwise.")
    add("  `matmul`, `einsum` and `fft` have no oracle records; their AD checks are the")
    add("  finite-difference tests in")
    add("  [Finite-difference checks outside replay](#finite-difference-checks-outside-replay).")
    add("- **Backend**: CPU only. The replay harness builds a CPU runtime; no CUDA cell is run")
    add("  here. CUDA tests exist (they need a GPU and are not run here), listed by count in")
    add("  [Other test coverage](#other-test-coverage); they are not results of this page.")
    add("- **dtype**: f32, f64, c32, c64 as the database provides them. A `unsupported` count")
    add("  means no replay adapter exists for that family/dtype yet; it is not a pass.")
    add("- **Case class**: decided from the oracle input shapes: `zero-sized` (some dimension is 0),")
    add(f"  `high rank` (an input of rank >= {HIGH_RANK}), `strided` (an input whose order is not")
    add("  `row_major`; the database holds only dense row-major inputs, so this column is empty),")
    add("  otherwise `normal`.")
    add("- **AD**: JVP, VJP and HVP are compared against the PyTorch reference stored in the")
    add("  database, using fixed dtype bounds with explicit first-order case exceptions. The")
    add("  first-order defaults (`rtol`, `atol`) are `(1e-5, 1e-6)` for float32/complex64")
    add("  and `(1e-11, 1e-13)` for float64/complex128; HVP always uses the dtype default.")
    add("  The replay does not use the database's cross-oracle tolerances. The database also")
    add("  stores a central-difference")
    add("  reference per probe, but the replay does not compare against it. **Primal values are")
    add("  not compared by the replay**: only derivatives are, so there is no primal column.")
    add("- **Not covered**: CUDA results, primal outputs of ops without oracle records, and any")
    add("  op/dtype/class that the database has no record for.")
    add("")
    add("## Run")
    add("")
    add("| item | value |")
    add("| --- | --- |")
    add(f"| commit | `{env['commit']}` (uncommitted tracked changes: {env['dirty']}) |")
    add(f"| CPU | {env['cpu']} ({env['threads']} threads) |")
    add(f"| OS | {env['os']} |")
    add(f"| GPU / driver | {env['gpu']} |")
    add(f"| CUDA toolkit | {env['cuda']} |")
    add(f"| rustc | {env['rustc']} |")
    add(f"| cargo | {env['cargo']} |")
    add(f"| oracle reference | PyTorch {', '.join(torch_versions)}; record seeds {min(seeds)}..{max(seeds)} |")
    add(f"| generated | {datetime.date.today().isoformat()} |")
    add("")
    add("The hardware row is that of the machine that produced the results, not of the machine")
    add("that rendered the page; regenerate on the target machine.")
    add("")
    add("## Totals")
    add("")
    add("| state | records |")
    add("| --- | ---: |")
    for key in ["pass", "fail", "expected-error", "unsupported", "not-run"]:
        add(f"| {key} | {tally.get(key, 0)} |")
    add(f"| total | {len(records)} |")
    add("")

    def cell(recs: list[dict]) -> str:
        if not recs:
            return "n/a"
        states = collections.Counter(state(r) for r in recs)
        n = len(recs)
        if states["unsupported"] == n:
            return f"unsupported ({n})"
        if states["not-run"] == n:
            return f"not run ({n})"
        parts = []
        if states["pass"] or states["fail"]:
            ok = states["pass"]
            parts.append(f"{'**FAIL** ' if states['fail'] else ''}{ok}/{ok + states['fail']} pass")
        if states["expected-error"]:
            parts.append(f"{states['expected-error']} expected-error")
        if states["unsupported"]:
            parts.append(f"{states['unsupported']} unsupported")
        return ", ".join(parts)

    add("## Matrix (CPU, oracle replay)")
    add("")
    add("Cells are `pass/run` case counts. Errors are the largest absolute element difference to")
    add("the PyTorch reference over all passing and failing cases of the row; `tol` is the")
    add("smallest and largest `atol`; `rtol` of the first-order check used in the row.")
    add("")
    header = ["op", "dtype", *CLASSES, "JVP max err", "VJP max err", "HVP max err", "tol (atol; rtol)", "AD reference"]
    add("| " + " | ".join(header) + " |")
    add("| " + " | ".join(["---"] * 2 + ["---"] * len(CLASSES) + ["---:"] * 3 + ["---", "---"]) + " |")
    dtype_short = dict(DTYPES)
    unsupported_ops: dict[str, dict] = {}
    for (op, dtype), by_class in sorted(grouped.items()):
        all_recs = [r for recs in by_class.values() for r in recs]
        replayed = [results[r["case_id"]] for r in all_recs if r["case_id"] in results]
        if not replayed and all(state(r) in ("unsupported", "expected-error") for r in all_recs):
            info = unsupported_ops.setdefault(op, {"dtypes": set(), "n": 0, "reasons": set()})
            info["dtypes"].add(dtype_short.get(dtype, dtype))
            info["n"] += len(all_recs)
            for r in all_recs:
                reason = unsupported.get((op, r["family"]))
                if reason:
                    info["reasons"].add(reason)
            continue

        def errs(key):
            return max_or_none(
                e["max_abs_diff"][key] for e in replayed if e["max_abs_diff"].get(key) is not None
            )

        atols = [e["tolerance"]["first_order"]["atol"] for e in replayed if e["tolerance"]["first_order"]]
        rtols = [e["tolerance"]["first_order"]["rtol"] for e in replayed if e["tolerance"]["first_order"]]
        tol = "-"
        if atols:
            tol = f"{span(atols)}; {span(rtols)}"
        row = [op, dtype_short.get(dtype, dtype)]
        row += [cell(by_class.get(c, [])) for c in CLASSES]
        row += [fmt_err(errs("jvp")), fmt_err(errs("vjp")), fmt_err(errs("hvp")), tol, "PyTorch (oracle DB)"]
        add("| " + " | ".join(row) + " |")
    add("")

    add("## Unsupported operations")
    add("")
    add("Oracle records exist, but the replay harness has no adapter, so no result is claimed.")
    add("")
    add("| op | dtypes | records | reason |")
    add("| --- | --- | ---: | --- |")
    for op, info in sorted(unsupported_ops.items()):
        order = {s: i for i, (_, s) in enumerate(DTYPES)}
        dts = ", ".join(sorted(info["dtypes"], key=order.get))
        add(f"| {op} | {dts} | {info['n']} | {'; '.join(sorted(info['reasons'])) or '-'} |")
    add("")

    failed = [e for e in results.values() if e["status"] == "fail"]
    by_id = {r["case_id"]: r for r in records}
    add("## Failed cases")
    add("")
    if not failed:
        add("No replayed case failed in this run.")
    else:
        add("| case | op | dtype | input shapes | seed | error | issue |")
        add("| --- | --- | --- | --- | ---: | --- | --- |")
        for entry in sorted(failed, key=lambda e: e["case_id"]):
            record = by_id.get(entry["case_id"], {})
            shapes = "; ".join(str(s) for s in tensor_shapes(record)) if record else "?"
            seed = record.get("provenance", {}).get("seed", "?")
            error = (entry.get("error") or "").replace("|", "\\|")[:200]
            add(f"| `{entry['case_id']}` | {entry['op']} | {entry['dtype']} | {shapes} | {seed} | {error} | none recorded |")
    add("")

    add("## Finite-difference checks outside replay")
    add("")
    add("Crate-local tests that check AD against finite differences on small cases, taken from")
    add("[the oracle support snapshot](../oracle/tensor-ad-oracles-support.md). They are not run")
    add("by this generator; the test is named so it can be run.")
    add("")
    add("| op | path | test |")
    add("| --- | --- | --- |")
    for op, path, test in fd_rows:
        add(f"| {op} | {path} | {test} |")
    add("")

    add("## Other test coverage")
    add("")
    add("Counts of test functions whose name marks a case class, found by scanning")
    add("`crates/**/{src,tests}`. These are counts of tests that exist, not results.")
    add("")
    add("| crate | tests | zero-sized | strided | CUDA/GPU | CUDA-vs-CPU agreement |")
    add("| --- | ---: | ---: | ---: | ---: | ---: |")
    for crate, c in sorted(scan_tests().items()):
        add(f"| {crate} | {c['tests']} | {c['zero-sized']} | {c['strided']} | {c['cuda']} | {c['cuda_cpu_agreement']} |")
    add("")
    return "\n".join(lines)


def check() -> int:
    records = load_db()
    expected = f"records={len(records)} ops={len({r['op'] for r in records})} "
    text = PAGE.read_text() if PAGE.exists() else ""
    if INVENTORY_MARK + expected not in text:
        print(
            f"{PAGE.relative_to(ROOT)} is stale: the oracle database now has {expected.strip()}; "
            "rerun scripts/gen-correctness-matrix.py --run",
            file=sys.stderr,
        )
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="replay report written with ORACLE_REPLAY_REPORT")
    parser.add_argument("--run", action="store_true", help="run the full oracle replay first")
    parser.add_argument("--check", action="store_true", help="verify the page matches the DB inventory")
    parser.add_argument("--out", type=Path, default=PAGE)
    args = parser.parse_args()
    if args.check:
        return check()
    results_path = args.results
    if args.run:
        results_path = results_path or ROOT / "target" / "correctness-matrix-results.jsonl"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, RUN_ORACLE_REPLAY="1", RUST_TEST_THREADS="1", ORACLE_REPLAY_REPORT=str(results_path))
        env.setdefault("ORACLE_REPLAY_JOBS", "8")
        cmd = [
            "cargo", "test", "-p", "tenferro-linalg", "--features", "autodiff", "--test", "integration",
            "oracle_replays_supported_db_cases_when_requested", "--", "--nocapture",
        ]
        # A failing case still leaves a report; the page lists it instead of hiding it.
        subprocess.run(cmd, cwd=ROOT, env=env, check=False)
    if results_path is None:
        parser.error("give --results or --run")
    results = load_results(results_path)
    args.out.write_text(render(load_db(), results, environment()))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
