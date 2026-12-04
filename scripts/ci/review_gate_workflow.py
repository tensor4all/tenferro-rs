"""Resolve the review-gate workflow by its content, never by its file path.

The deterministic review gate is an audited artefact: it has to keep publishing
the required ``repository rules review gate`` check from a ``pull_request_target``
run, and its jobs have to keep running the base tree's review script instead of
the PR's. Its file name is *not* part of that contract — tenferro-rs#2877 moved
``.github/workflows/review_bot.yml`` to ``.github/workflows/review-gate.yml``
(and briefly added a second copy) chasing a fresh Actions registration, and a
path-pinned check turned that maintenance step into a red
``CI configuration checks`` / ``docs-site`` on every PR. The real cause turned
out to be GitHub's default ``pull_request_target`` block for public repositories
(enforced 2026-12-02); an org Actions event policy now allows it for this file.

So the checks resolve the file(s) from what they audit:

* :func:`gate_workflows` returns every workflow that publishes the
  ``repository rules review gate`` check run — the context the branch protection
  requires. Zero is an error (the gate is gone); a publishing workflow that is
  not triggered by ``pull_request_target`` is an error too (it would run from
  the PR's revision, or not at all).
* :func:`review_bot_workflow` returns the single workflow that carries the
  audited review-bot job contract (the three review jobs plus the gate job).
  Zero or more than one is an error, never a silent pick: the contract has to
  live in exactly one place for the per-job assertions to mean something.

Callers get ``(path, text)`` so an assertion message can name the file it
actually audited instead of a stale path.
"""

from __future__ import annotations

import re
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW_DIR = REPOSITORY_ROOT / ".github" / "workflows"

# The required status context, i.e. the `name:` of the gate job. Branch
# protection (ai/repo-settings.json) requires this exact string.
GATE_CONTEXT = "repository rules review gate"

# The audited job contract of the deterministic review: the default review job,
# the label-gated no-LLM escape hatch, the same-repository waiver job, and the
# terminal gate that turns their outcomes into the required context. Their
# existence is what `test_fork_prs_get_the_deterministic_review_verdict` and
# `test_review_labels_are_authorized_by_repository_role` audit.
REVIEW_JOB_KEYS = (
    "review-bot",
    "review-bot-no-llm",
    "review-bot-waived",
    "review-bot-gate",
)


class ReviewGateWorkflowError(RuntimeError):
    """The review gate workflow could not be resolved from its content."""


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(REPOSITORY_ROOT))
    except ValueError:
        return str(path)


def _top_level_block(text: str, key: str) -> list[str]:
    """Return the YAML entries of one top-level mapping key, without comments."""

    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line == f"{key}:":
            break
    else:
        return []
    block: list[str] = []
    for line in lines[index + 1 :]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line[0].isspace():
            break
        block.append(stripped)
    return block


def publishes_review_gate(text: str) -> bool:
    """Whether the workflow declares a job that publishes the required context."""

    return re.search(
        rf"^[ \t]+name:[ \t]*{re.escape(GATE_CONTEXT)}[ \t]*$", text, re.MULTILINE
    ) is not None


def triggers_on_pull_request_target(text: str) -> bool:
    """Whether the workflow runs on ``pull_request_target``.

    That trigger is the trust boundary: the workflow runs from the base
    revision, so the PR branch contributes a diff and nothing executable.
    """

    return any(
        entry.startswith("pull_request_target:") for entry in _top_level_block(text, "on")
    )


def declares_review_job_contract(text: str) -> bool:
    """Whether the workflow declares every job of the audited review contract."""

    return all(
        re.search(rf"^[ \t]+{re.escape(job)}:[ \t]*$", text, re.MULTILINE) is not None
        for job in REVIEW_JOB_KEYS
    )


def workflow_files(workflow_dir: Path = WORKFLOW_DIR) -> list[Path]:
    """Every workflow file, in a stable order."""

    return sorted(workflow_dir.glob("*.yml"))


def gate_workflows(workflow_dir: Path = WORKFLOW_DIR) -> list[tuple[Path, str]]:
    """Every workflow that publishes the required gate context.

    Raises :class:`ReviewGateWorkflowError` when none does (the required check
    would never be published, which blocks every PR), or when one publishes it
    from a trigger other than ``pull_request_target``.
    """

    found: list[tuple[Path, str]] = []
    for path in workflow_files(workflow_dir):
        text = path.read_text(encoding="utf-8")
        if not publishes_review_gate(text):
            continue
        if not triggers_on_pull_request_target(text):
            raise ReviewGateWorkflowError(
                f"{_relative(path)} publishes the {GATE_CONTEXT!r} check but does "
                "not run on pull_request_target; the gate must run from the "
                "trusted base revision"
            )
        found.append((path, text))
    if not found:
        raise ReviewGateWorkflowError(
            f"no workflow under {_relative(workflow_dir)} publishes the "
            f"{GATE_CONTEXT!r} check; the required context would never be "
            "published and every PR would stay blocked"
        )
    return found


def review_bot_workflow(workflow_dir: Path = WORKFLOW_DIR) -> tuple[Path, str]:
    """The one workflow that carries the audited review-bot job contract."""

    matches = [
        (path, text)
        for path, text in gate_workflows(workflow_dir)
        if declares_review_job_contract(text)
    ]
    if len(matches) == 1:
        return matches[0]
    names = ", ".join(_relative(path) for path, _text in matches) or "none"
    raise ReviewGateWorkflowError(
        "expected exactly one workflow to declare the audited review-bot jobs "
        f"({', '.join(REVIEW_JOB_KEYS)}); found {len(matches)}: {names}"
    )


def review_bot_workflow_text(workflow_dir: Path = WORKFLOW_DIR) -> str:
    """The text of :func:`review_bot_workflow`'s workflow."""

    return review_bot_workflow(workflow_dir)[1]


def main() -> int:
    """Print what the checks resolve, for triaging a red gate."""

    for path, _text in gate_workflows():
        print(f"review gate: {_relative(path)}")
    path, _text = review_bot_workflow()
    print(f"review-bot contract: {_relative(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
