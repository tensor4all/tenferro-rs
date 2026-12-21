#!/usr/bin/env python3
"""Publish the required contexts on a pull request edit that changes no content.

A pull request title or body edit is an `edited` event without `changes.base`.
`ci-pr-workspace-tests.yml` starts no lane for it, but its required contexts
(`CI gate (PR workspace tests)`, `macOS workspace tests`) still report, and
branch protection reads the latest check run of each context. Reporting an
unconditional success there would turn a failed validation of the same head
green (tenferro-rs#3006 review), and reporting an unconditional failure turns a
head that is still being validated - or that already passed - red
(tenferro-rs#3016, #3021).

This gate therefore mirrors the conclusion of the same context in the latest
real (non-edit) run on the head: `success` when that run concluded it with
`success`, `failure` when it concluded anything else, and *waiting* when that
run has not concluded it yet. A validation that is still running is not a
verdict, so the gate polls the Actions API until the run publishes one, up to
`--wait-seconds`; jobs with `needs` are created only once their dependencies
finish, so "no such job yet" is the normal state of a run in progress and is
waited on, not failed. A body edit pushed a minute after the head's last push
therefore reports the same verdict as the push run, a few minutes later,
instead of a red context of its own. A lookup failure never concludes the gate
red on its own: the tick is retried, and only a run of consecutive failures
ends the wait early.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

ENTRY_JOB = "Select validation matrix"
WORKFLOW = "ci-pr-workspace-tests.yml"
# Prefix emitted by `ci-pr-workspace-tests.yml`'s `run-name` exclusively for
# pull_request `edited` events without `changes.base` (title/body edits).
# Every real run starts with `CI PR workspace tests | `, so an untrusted PR
# title cannot spoof this marker.
EDIT_NOOP_RUN_PREFIX = "CI PR workspace tests (edit no-op) | "

# The gate job carries `timeout-minutes: 100`, twenty minutes above this budget,
# so the wait always ends with this script's message rather than a cancelled job.
DEFAULT_WAIT_SECONDS = 90 * 60
DEFAULT_POLL_SECONDS = 20.0
# A transient `gh api` failure (a 5xx, an empty body) is not a verdict; five
# consecutive failed ticks are, because then the wait cannot make progress.
MAX_LOOKUP_FAILURES = 5

SUCCESS = "success"
FAILURE = "failure"
PENDING = "pending"

Run = Mapping[str, Any]
Job = Mapping[str, Any]
Verdict = tuple[str, str]


def _started(run: Run) -> str:
    # A re-run attempt moves `run_started_at`; `created_at` stays at the first attempt.
    return str(run.get("run_started_at") or run.get("created_at") or "")


def is_noop_edit_run(run: Run) -> bool:
    """Whether `run` is positively tagged by the workflow `run-name` as a no-op edit."""
    return str(run.get("display_title") or "").startswith(EDIT_NOOP_RUN_PREFIX)


def decide(
    runs: Iterable[Run],
    jobs_of: Callable[[int], Sequence[Job]],
    *,
    context: str,
    current_run_id: int | None,
    entry_job: str = ENTRY_JOB,
) -> Verdict:
    """Return the verdict the edit may publish, and why.

    `success`/`failure` mirror the latest real run on the head; `pending` means
    that run has not published `context` yet and the caller must keep waiting.
    """

    ordered = sorted(
        (run for run in runs if int(run["id"]) != current_run_id),
        key=_started,
        reverse=True,
    )
    for run in ordered:
        jobs = jobs_of(int(run["id"]))
        entry = next((job for job in jobs if job.get("name") == entry_job), None)
        if entry is None or entry.get("conclusion") == "skipped":
            if entry is None and run.get("status") != "completed":
                if not jobs and is_noop_edit_run(run):
                    # A queued no-op edit run (such as another title/body edit
                    # waiting on this run's `-edit` concurrency group) has no
                    # jobs yet and will never validate this head. Skip it so an
                    # older real run on the same head can decide (tenferro-rs#3292).
                    continue
                # A newer run whose entry job has not appeared yet and that is
                # not positively identified as a no-op edit (including a
                # base-retarget edit or fresh push on the same head) is
                # unresolved: wait rather than publishing an older verdict.
                return PENDING, (
                    f"run {run['id']} on this head has not created its jobs yet"
                )
            # A run whose entry job was skipped is another edit (or a run whose
            # lanes were turned away): it validated nothing.
            continue
        where = f"run {run['id']} ({run.get('html_url', 'no url')})"
        job = next((job for job in jobs if job.get("name") == context), None)
        if job is None:
            # `needs` creates a job only after its dependencies finish; the
            # gate has not been published yet in this run.
            return PENDING, f"{where} has no `{context}` job yet"
        if job.get("status") != "completed":
            return PENDING, f"`{context}` is still {job.get('status')} in {where}"
        if job.get("conclusion") != "success":
            return FAILURE, f"`{context}` concluded {job.get('conclusion')} in {where}"
        return SUCCESS, f"`{context}` concluded success in {where}"
    return PENDING, f"no real (non-edit) run of `{context}` exists on this head yet"


def wait_for_verdict(
    evaluate: Callable[[], Verdict],
    *,
    wait_seconds: float,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
    log: Callable[[str], None] = print,
) -> Verdict:
    """Poll `evaluate` until it reports a verdict or the wait budget is spent."""

    deadline = now() + wait_seconds
    failures = 0
    while True:
        try:
            state, reason = evaluate()
            failures = 0
        except RuntimeError as error:
            failures += 1
            if failures >= MAX_LOOKUP_FAILURES:
                return FAILURE, f"the Actions API lookup failed {failures} times: {error}"
            state, reason = PENDING, f"the Actions API lookup failed ({error})"
        if state != PENDING:
            return state, reason
        if now() >= deadline:
            minutes = int(wait_seconds // 60)
            return FAILURE, f"{reason}, and no verdict arrived within {minutes} minutes"
        log(f"Waiting for the real validation of this head: {reason}.")
        sleep(poll_seconds)


def _gh_lines(path: str, jq: str, *, attempts: int = 3, sleep=time.sleep) -> list[dict[str, Any]]:
    """Read a paginated `gh api` list, retrying a transient failure in the tick."""

    for attempt in range(1, attempts + 1):
        completed = subprocess.run(
            ["gh", "api", "--paginate", path, "--jq", jq],
            capture_output=True,
            text=True,
        )
        if completed.returncode == 0:
            return [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
        if attempt == attempts:
            raise RuntimeError(f"`gh api {path}` failed: {completed.stderr.strip()}")
        sleep(float(attempt) * 2)
    raise AssertionError("unreachable")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, help="job name of the required context")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--head-sha", default=os.environ.get("HEAD_SHA"))
    parser.add_argument("--run-id", type=int, default=int(os.environ.get("GITHUB_RUN_ID", "0")))
    parser.add_argument("--workflow", default=WORKFLOW)
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=float(os.environ.get("EDIT_GATE_WAIT_SECONDS", DEFAULT_WAIT_SECONDS)),
        help="how long to wait for the real run on this head to publish the context",
    )
    parser.add_argument("--poll-seconds", type=float, default=DEFAULT_POLL_SECONDS)
    args = parser.parse_args(argv)
    if not args.repo or not args.head_sha:
        print("edit gate: --repo and --head-sha are required", file=sys.stderr)
        return 1

    def evaluate() -> Verdict:
        runs = _gh_lines(
            f"repos/{args.repo}/actions/workflows/{args.workflow}/runs"
            f"?head_sha={args.head_sha}&event=pull_request&per_page=100",
            ".workflow_runs[]",
        )
        return decide(
            runs,
            lambda run_id: _gh_lines(
                f"repos/{args.repo}/actions/runs/{run_id}/jobs?per_page=100", ".jobs[]"
            ),
            context=args.context,
            current_run_id=args.run_id,
        )

    state, reason = wait_for_verdict(
        evaluate, wait_seconds=args.wait_seconds, poll_seconds=args.poll_seconds
    )
    if state == SUCCESS:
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
