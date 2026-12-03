"""Find review workflows by what they declare, not by their file name.

The review bot's file name is not stable. `review_bot.yml` became
`review-gate.yml` in tenferro-rs#2877, and the rename was the fix rather than a
tidy-up: a fresh path is what makes the Actions service register runs again
after a `startup_failure` it refuses to clear on the old registration. A check
that pins the path therefore goes red on every rename, so the checks read the
workflow through this module instead of naming one more file.

The selector is the top-level `name:` the workflow publishes, which is what the
run list and the required check are keyed to.
`review-gate-2.yml` is the single-job replacement registration filed for the same
issue and publishes `name: review bot (v2)`, which is why the match below is
exact and why a second exact match is an error rather than a silent pick.
"""

from __future__ import annotations

import pathlib
import re

WORKFLOW_DIR = pathlib.Path(".github") / "workflows"
REVIEW_BOT_WORKFLOW_NAME = "review bot"


def _top_level_name(text: str) -> str:
    """Return the workflow's own `name:` value, not one of its jobs'."""
    match = re.search(r"(?m)^name:[ \t]*(.*?)[ \t]*$", text)
    return match.group(1) if match else ""


def review_bot_workflow(root: pathlib.Path) -> pathlib.Path:
    """Return the workflow file that publishes `name: review bot`."""

    directory = pathlib.Path(root) / WORKFLOW_DIR
    matches = sorted(
        path
        for pattern in ("*.yml", "*.yaml")
        for path in directory.glob(pattern)
        if _top_level_name(path.read_text(encoding="utf-8"))
        == REVIEW_BOT_WORKFLOW_NAME
    )
    if len(matches) != 1:
        found = ", ".join(path.name for path in matches) or "none"
        raise LookupError(
            f"{directory} must hold exactly one workflow named "
            f"{REVIEW_BOT_WORKFLOW_NAME!r}; found {found}"
        )
    return matches[0]
