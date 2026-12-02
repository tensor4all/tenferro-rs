#!/usr/bin/env python3
"""Reclaim explicitly owned CI pods and deliveries stuck in the paid queue.

Defaults to a read-only dry run. The scheduled trusted-main workflow supplies
--execute. Two independent paths share that switch: the pod path deletes a CI
pod that outlived its owning run, and the queue path cancels a run of the CI
workflow that has been queued far past the point where anything could still
start it (it would otherwise hold the workflow's concurrency group forever).
Foreign/untagged/debug pods, runs that still own a pod, and unknown GitHub
states are left alone; the pod path never cancels before DELETE succeeded.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from scripts.ci.runpod_cost import parse_runpod_timestamp
from scripts.ci.runpod_lifecycle import HostedClient, WORKFLOW_PATH, owner
from scripts.ci.runpod_workflow_cost import report

# Run states that can hold the paid workflow's single concurrency slot.
QUEUED_RUN_STATUSES = ("queued", "waiting", "pending", "requested")
# A queued delivery is a jam, not a wait, once it is older than this. A run
# waits for at most two things: the hosted prerequisite jobs, and the one
# concurrency slot. The watcher bounds pod setup at 15m and an accepted pod's
# life at 60m, and the pod path's independent backstop bounds any holder at 2h
# (plus that setup), so two consecutive holders still fit inside 4h30m. Every
# dependent CI GPU gate waits at most 90m for the paid lifecycle, so a delivery
# still queued after six hours has already missed every gate that could have
# waited for it: it can only be blocking the group, which is the jam in #2865.
QUEUED_RUN_BACKSTOP_SECONDS = 6 * 3600
WORKFLOW_FILE = WORKFLOW_PATH.rsplit("/", 1)[-1]


def reason_to_reap(pod: dict, run: dict, repository: str, now: dt.datetime) -> str | None:
    identity = owner(pod, repository)
    if identity is None:
        return None
    run_id, attempt = identity
    if (run.get("id") != run_id or run.get("path") != WORKFLOW_PATH
            or run.get("repository", {}).get("full_name") != repository):
        raise ValueError("CI pod does not match its owning workflow")
    current_attempt = run["run_attempt"]
    if current_attempt < attempt:
        raise ValueError("Pod belongs to a future workflow attempt")
    if current_attempt > attempt:
        return "superseded workflow attempt"
    if run["status"] == "completed":
        # Give the normal cleanup and provider listing five minutes to settle.
        elapsed = (now - parse_runpod_timestamp(run["updated_at"])).total_seconds()
        return "owning workflow completed at least five minutes ago" if elapsed >= 300 else None
    if run["status"] not in {"queued", "in_progress", "waiting", "pending", "requested"}:
        raise ValueError(f"Unknown workflow status: {run['status']}")
    # The active watcher covers 15m setup and a 60m accepted-pod lifetime.
    # This independent 2h backstop also covers failed/cancelled startup jobs.
    # A v2 Pod may be stuck in PROVISIONING and never have startedAt. Use its
    # creation time only for orphan age, never to invent a paid cost window.
    timestamp = pod.get("startedAt") or pod.get("lastStartedAt") or pod.get("createdAt")
    if not isinstance(timestamp, str):
        raise ValueError("Pod has no readable start or creation time for orphan recovery")
    started = parse_runpod_timestamp(timestamp)
    if (now - started).total_seconds() >= 7200:
        return "CI pod exceeded the two-hour lifetime backstop"
    return None


def run_age(run: dict, now: dt.datetime) -> float:
    created = run.get("created_at")
    if not isinstance(created, str):
        raise ValueError("Queued run has no readable creation time")
    return (now - parse_runpod_timestamp(created)).total_seconds()


def reason_to_cancel_run(run: dict, runs_with_pods: set[int], age_seconds: float) -> str | None:
    """Return why a queued CI run can never start, or None to leave it alone.

    `runs_with_pods` holds every run id that still has a pod (of any attempt):
    a run with a live pod is in progress even when the provider and GitHub
    disagree about its status, so it is never cancelled here.
    """
    if run.get("path") != WORKFLOW_PATH:
        raise ValueError("Queued run does not belong to the CI workflow")
    if run.get("status") not in QUEUED_RUN_STATUSES:
        raise ValueError(f"Unknown workflow status: {run.get('status')}")
    if not isinstance(run.get("id"), int) or not isinstance(run.get("run_attempt"), int):
        raise ValueError("Queued run has no readable id and attempt")
    if run["id"] in runs_with_pods:
        return None
    if age_seconds >= QUEUED_RUN_BACKSTOP_SECONDS:
        return "queued with no pod past the six-hour queue backstop"
    return None


def queued_runs(client: HostedClient) -> list[dict]:
    """List every queued delivery of the CI workflow, one status at a time."""
    rows = []
    for status in QUEUED_RUN_STATUSES:
        page = 1
        while True:
            value = client.github(f"actions/workflows/{WORKFLOW_FILE}/runs"
                                  f"?status={status}&per_page=100&page={page}")
            batch = value["workflow_runs"]
            if not isinstance(batch, list):
                raise ValueError(f"GitHub workflow_runs for {status}: expected a list")
            rows.extend(batch)
            if len(batch) < 100:
                break
            page += 1
    return rows


def reap(client: HostedClient, pods: list[dict], *, execute: bool, now: dt.datetime) -> dict:
    result = {"checked_at": now.isoformat(), "execute": execute, "pods": [], "errors": []}
    for pod in pods:
        identity = owner(pod, client.repository)
        if identity is None:
            continue
        run_id, attempt = identity
        record = {"pod_id": pod["id"], "run_id": run_id, "attempt": attempt}
        try:
            run = client.github(f"actions/runs/{run_id}")
            reason = reason_to_reap(pod, run, client.repository, now)
            if reason and pod["env"]["TENFERRO_CI_KEEP_FAILED"] == "true":
                if client.retained_for_debug(run_id, attempt, pod["id"]):
                    record["debug_retained"] = True
                    reason = None
            record["reason"] = reason
            if reason:
                print(f"{'Reclaiming' if execute else 'Would reclaim'} CI pod {pod['id']}: {reason}", flush=True)
                if execute:
                    record["deleted_at"] = client.delete(pod["id"])
                    try:
                        record["cost"] = report(pod, [], record["deleted_at"])
                    except (ValueError, KeyError, TypeError, AttributeError) as error:
                        record["cost_warning"] = str(error)
                    # Never cancel a newer rerun, or cancel before DELETE succeeds.
                    client.cancel(str(run_id), str(attempt))
            result["pods"].append(record)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            result["pods"].append(record)
            message = f"Pod {pod['id']}: {error}"
            result["errors"].append(message)
            print(f"::warning::{message}", flush=True)
    return result


def reap_queued_runs(client: HostedClient, pods: list[dict], *, execute: bool, now: dt.datetime) -> dict:
    """Cancel CI runs that can never leave the queue; the pod path stays as is."""
    runs_with_pods = set()
    for pod in pods:
        identity = owner(pod, client.repository)
        if identity is not None:
            runs_with_pods.add(identity[0])
    result = {"runs": [], "errors": []}
    try:
        queued = queued_runs(client)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        # Keep the pod decisions this pass already made; the caller exits 1.
        message = f"Queued run listing: {error}"
        result["errors"].append(message)
        print(f"::warning::{message}", flush=True)
        return result
    for run in queued:
        record = {"run_id": run.get("id"), "attempt": run.get("run_attempt"),
                  "status": run.get("status")}
        try:
            age = run_age(run, now)
            record["age_seconds"] = round(age, 3)
            reason = reason_to_cancel_run(run, runs_with_pods, age)
            record["reason"] = reason
            if reason:
                label = f"workflow {record['run_id']} attempt {record['attempt']}"
                print(f"{'Cancelling' if execute else 'Would cancel'} {label} "
                      f"({record['status']} for {age / 3600:.1f}h): {reason}", flush=True)
                if execute:
                    # Re-reads the run, so a rerun that started meanwhile survives.
                    client.cancel(str(record["run_id"]), str(record["attempt"]))
                    record["cancelled"] = True
            result["runs"].append(record)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            result["runs"].append(record)
            message = f"Run {record['run_id']}: {error}"
            result["errors"].append(message)
            print(f"::warning::{message}", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = HostedClient.from_environment()
    pods = client.pods()
    now = dt.datetime.now(dt.timezone.utc)
    # Pods are listed once, before any deletion: a run that still owns a pod is
    # left to the pod path and can only be cancelled in a later pass, after the
    # confirmed deletion has taken effect.
    reclaimed = reap(client, pods, execute=args.execute, now=now)
    orphaned = reap_queued_runs(client, pods, execute=args.execute, now=now)
    result = {"checked_at": reclaimed["checked_at"], "execute": args.execute,
              "pods": reclaimed["pods"], "runs": orphaned["runs"],
              "errors": reclaimed["errors"] + orphaned["errors"]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
