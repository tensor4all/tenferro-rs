#!/usr/bin/env python3
"""Mirror the last real validation of a required context on a PR head edit.

A pull request title or body edit is an `edited` event without `changes.base`.
`ci-pr-workspace-tests.yml` starts no lane for it, but its required contexts
(`CI gate (PR workspace tests)`, `macOS workspace tests`) still report, and
branch protection reads the latest check run of each context. Reporting an
unconditional success there would turn a failed or unfinished validation of the
same head green (tenferro-rs#3006 review). This gate therefore succeeds only
when the latest real run of the workflow on the head - one whose entry job
`Select validation matrix` actually ran - already concluded the same context
with `success`, and fails closed otherwise (failed, cancelled, in progress or
absent), naming what is missing. A later real run republishes the context
itself, so a closed edit gate never outlives the validation it waited for.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

ENTRY_JOB = "Select validation matrix"
WORKFLOW = "ci-pr-workspace-tests.yml"

Run = Mapping[str, Any]
Job = Mapping[str, Any]


def _started(run: Run) -> str:
    # A re-run attempt moves `run_started_at`; `created_at` stays at the first attempt.
    return str(run.get("run_started_at") or run.get("created_at") or "")


def decide(
    runs: Iterable[Run],
    jobs_of: Callable[[int], Sequence[Job]],
    *,
    context: str,
    current_run_id: int | None,
    entry_job: str = ENTRY_JOB,
) -> tuple[bool, str]:
    """Return whether the edit may report success, and why."""

    ordered = sorted(
        (run for run in runs if int(run["id"]) != current_run_id),
        key=_started,
        reverse=True,
    )
    for run in ordered:
        jobs = jobs_of(int(run["id"]))
        entry = next((job for job in jobs if job.get("name") == entry_job), None)
        if entry is None or entry.get("conclusion") == "skipped":
            # Another edit run (its entry job was skipped) or a run whose jobs
            # are not created yet; neither validated this head.
            if entry is None and run.get("status") != "completed":
                return False, (
                    f"run {run['id']} on this head has not created its jobs yet; "
                    f"`{context}` is not validated"
                )
            continue
        job = next((job for job in jobs if job.get("name") == context), None)
        where = f"run {run['id']} ({run.get('html_url', 'no url')})"
        if job is None:
            return False, f"{where} has no `{context}` job yet"
        if job.get("status") != "completed":
            return False, f"`{context}` is still {job.get('status')} in {where}"
        if job.get("conclusion") != "success":
            return False, f"`{context}` concluded {job.get('conclusion')} in {where}"
        return True, f"`{context}` concluded success in {where}"
    return False, f"no real (non-edit) run of `{context}` exists on this head"


def _gh_lines(path: str, jq: str) -> list[dict[str, Any]]:
    output = subprocess.run(
        ["gh", "api", "--paginate", path, "--jq", jq],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [json.loads(line) for line in output.splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, help="job name of the required context")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--head-sha", default=os.environ.get("HEAD_SHA"))
    parser.add_argument("--run-id", type=int, default=int(os.environ.get("GITHUB_RUN_ID", "0")))
    parser.add_argument("--workflow", default=WORKFLOW)
    args = parser.parse_args(argv)
    if not args.repo or not args.head_sha:
        print("edit gate: --repo and --head-sha are required", file=sys.stderr)
        return 1

    runs = _gh_lines(
        f"repos/{args.repo}/actions/workflows/{args.workflow}/runs"
        f"?head_sha={args.head_sha}&event=pull_request&per_page=100",
        ".workflow_runs[]",
    )
    ok, reason = decide(
        runs,
        lambda run_id: _gh_lines(
            f"repos/{args.repo}/actions/runs/{run_id}/jobs?per_page=100", ".jobs[]"
        ),
        context=args.context,
        current_run_id=args.run_id,
    )
    if ok:
        print(f"Edit without a base change: {reason}; reporting it on this head.")
        return 0
    print(
        f"Edit without a base change: {reason}. Failing closed; the next real run "
        "on this head republishes the context.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
