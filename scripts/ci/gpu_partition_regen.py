#!/usr/bin/env python3
"""Regenerate the GPU test partition on `main` from the merged PR's GPU run (#3166).

Run by `.github/workflows/gpu-partition-regen.yml` after each push to `main`:

1. the pull request merged as `--sha` (`GET commits/{sha}/pulls`), and its head;
2. the newest successful `RunPod tenferro-rs GPU Test` run of that head that uploaded both
   lanes' device-open records (`gpu-device-record-{host,gpu}-<run>-<attempt>`); a run that
   reused an earlier gate has no GPU-lane record and is passed over;
3. `gpu_partition_record.py generate --write` for `cuda` and `pjrt` on this checkout. The
   record's inventory is the tested tree's: when that tree is this checkout's, the table is
   rebuilt exactly; otherwise (another PR merged in between) `--keep-absent` keeps the rows
   the run did not see, and the next exact run drops the stale ones.

It writes `report.md` (the surprises first: a `host` test that opened a device, a `gpu` test
that never did) into `--out`, and `changed=true|false`, `pr=<n>` to `GITHUB_OUTPUT`. A push
that is no merged PR, or a PR without a recorded GPU run (a local A100 gate, or no GPU
change), regenerates nothing and says why.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from scripts.ci import gpu_partition_record  # noqa: E402

WORKFLOW = "runpod-gpu-test.yml"
LANES = ("host", "gpu")
KINDS = gpu_partition_record.KINDS


def gh_json(path: str) -> object:
    done = subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True)
    return json.loads(done.stdout)


def merged_pr(pulls: list[dict], sha: str) -> tuple[int, str] | None:
    """The PR whose merge produced `sha`: its number and tested head."""
    for pull in pulls:
        if pull.get("merged_at") and pull.get("merge_commit_sha") == sha:
            return pull["number"], pull["head"]["sha"]
    return None


def run_titles(number: int, head_sha: str) -> tuple[str, ...]:
    """The run-name prefixes runpod-gpu-test.yml gives a run of this PR head."""
    return (f"RunPod PR run @ {head_sha}", f"Fork PR GPU approval #{number} @ {head_sha}")


def candidate_runs(runs: list[dict], number: int, head_sha: str) -> list[dict]:
    """Successful runs of this head, newest first."""
    titles = run_titles(number, head_sha)
    found = [
        run for run in runs
        if run.get("conclusion") == "success" and str(run.get("display_title", "")).startswith(titles)
    ]
    return sorted(found, key=lambda run: (run.get("created_at", ""), run["id"]), reverse=True)


def record_artifacts(artifacts: list[dict], run_id: int) -> dict[str, str] | None:
    """Lane -> artifact name of this run's newest attempt, or None unless both lanes have one."""
    chosen: dict[str, tuple[int, str]] = {}
    for artifact in artifacts:
        name = artifact.get("name", "")
        if artifact.get("expired"):
            continue
        for lane in LANES:
            prefix = f"gpu-device-record-{lane}-{run_id}-"
            attempt = name.removeprefix(prefix)
            if name.startswith(prefix) and attempt.isdigit():
                if lane not in chosen or int(attempt) > chosen[lane][0]:
                    chosen[lane] = (int(attempt), name)
    if set(chosen) != set(LANES):
        return None
    return {lane: name for lane, (_, name) in chosen.items()}


def merge_record(lane_dirs: dict[str, Path], target: Path) -> str:
    """Combine both lanes' downloads into one record directory; return the tested tree.

    Each lane writes the same `<kind>-inventory.json` and `source-tree.txt` (one archive), and
    its own `<kind>-<lane>-opens.tsv`. The GPU lane's inventory is kept. The tree is `unknown`
    when the lanes disagree or neither knows it.
    """
    target.mkdir(parents=True, exist_ok=True)
    trees = set()
    for lane in ("host", "gpu"):
        for path in sorted(lane_dirs[lane].iterdir()):
            if path.name == "source-tree.txt":
                trees.add(path.read_text().strip())
            elif path.name.endswith("-opens.tsv") and f"-{lane}-" not in path.name:
                continue
            else:
                shutil.copy(path, target / path.name)
    trees.discard("unknown")
    return trees.pop() if len(trees) == 1 else "unknown"


def checkout_tree() -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD^{tree}"], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def generate(kind: str, record: Path, keep_absent: bool) -> tuple[int, str]:
    argv = ["generate", "--kind", kind, "--record-dir", str(record), "--write"]
    if keep_absent:
        argv.append("--keep-absent")
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = gpu_partition_record.main(argv)
    return code, output.getvalue()


def report(number: int, run: dict, exact: bool, outputs: dict[str, str]) -> str:
    lines = [
        f"Regenerated `scripts/ci/{{cuda,pjrt}}_test_partition.tsv` from the device-open record of "
        f"#{number}'s GPU run ({run['html_url']}), by `scripts/ci/gpu_partition_regen.py` (#3166).",
        "",
        "The table is generated: this PR replaces the hand edit. "
        + ("The run tested this tree, so the table is exact." if exact else
           "The run tested another tree than this `main` (another PR merged in between), so rows "
           "its inventory lacks are kept (`--keep-absent`) until a run of the same tree."),
        "",
    ]
    surprises = [
        line.strip() for text in outputs.values() for line in text.splitlines()
        if line.strip().startswith("SURPRISE:")
    ]
    lines += ["## Surprises for a human", ""]
    lines += [f"- {line.removeprefix('SURPRISE: ')}" for line in surprises] or ["None."]
    lines += ["", "A `host` test that opened a device, or a `gpu` test that never did: read the "
              "test body and helpers; pin a library-only test in `scripts/ci/gpu_partition_exceptions.tsv`.", ""]
    for kind, text in outputs.items():
        lines += [f"<details><summary>{kind}</summary>", "", "```text", text.rstrip(), "```", "", "</details>", ""]
    return "\n".join(lines)


def set_output(**values: str) -> None:
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a") as stream:
            for key, value in values.items():
                stream.write(f"{key}={value}\n")


def regenerate(repo: str, sha: str, out: Path) -> int:
    set_output(changed="false")
    pr = merged_pr(gh_json(f"repos/{repo}/commits/{sha}/pulls"), sha)
    if pr is None:
        print(f"{sha} is not the merge of a pull request; nothing to regenerate")
        return 0
    number, head_sha = pr
    runs = gh_json(f"repos/{repo}/actions/workflows/{WORKFLOW}/runs?status=success&per_page=100")
    for run in candidate_runs(runs["workflow_runs"], number, head_sha):
        artifacts = gh_json(f"repos/{repo}/actions/runs/{run['id']}/artifacts?per_page=100")["artifacts"]
        names = record_artifacts(artifacts, run["id"])
        if names:
            break
    else:
        print(f"#{number} @ {head_sha} has no GPU run with both lanes' device-open records; nothing to regenerate")
        return 0
    lane_dirs = {}
    for lane, name in names.items():
        lane_dirs[lane] = out / "download" / lane
        subprocess.run(
            ["gh", "run", "download", str(run["id"]), "-R", repo, "-n", name, "-D", str(lane_dirs[lane])],
            check=True,
        )
    record = out / "record"
    tree = merge_record(lane_dirs, record)
    exact = tree == checkout_tree()
    outputs = {}
    for kind in KINDS:
        code, text = generate(kind, record, keep_absent=not exact)
        print(text, end="")
        if code:
            return code
        outputs[kind] = text
    (out / "report.md").write_text(report(number, run, exact, outputs))
    changed = subprocess.run(
        ["git", "diff", "--quiet", "--", *(f"scripts/ci/{kind}_test_partition.tsv" for kind in KINDS)],
        check=False,
    ).returncode != 0
    set_output(changed=str(changed).lower(), pr=str(number))
    print(f"table {'changed' if changed else 'unchanged'} by #{number}'s run {run['html_url']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--sha", required=True, help="The main commit a pull request merged as")
    parser.add_argument("--out", required=True, type=Path, help="Scratch directory; report.md is written here")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    return regenerate(args.repo, args.sha, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
