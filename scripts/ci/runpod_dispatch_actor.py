#!/usr/bin/env python3
"""Second chance for a manual RunPod dispatch actor without admin/maintain (owner, 2026-12-16).

`runpod-gpu-test.yml` (`authorize`, `workflow_dispatch` path) first asks the
repository role of `GITHUB_ACTOR`; `admin` or `maintain` passes as before.
Any other actor reaches this decision, and only for a PR dispatch
(`pr_number` > 0). The workflow gathers the facts with the workflow token and
pipes them here as one JSON object on stdin:

    {
      "actor_login":  GITHUB_ACTOR,
      "sender_login": github.event.sender.login,
      "actor_type":   github.event.sender.type   ("User" or "Bot"),
      "actor_app_id": GET apps/<slug> .id for a `<slug>[bot]` actor, else null,
      "pr_head_repo": GET repos/R/pulls/N .head.repo.full_name,
      "pr_author":    GET repos/R/pulls/N .user.login,
      "pr_author_merged_prs": total_count of
          GET search/issues?q=repo:R type:pr is:merged author:<login>, else null
    }

The actor is allowed when the PR head repository is tensor4all/tenferro-rs and

1. the actor is the swarm GitHub App: login `agent-swarm-shinaoka[bot]`, actor
   type `Bot` and App ID 6107529, all three; or
2. the PR author has at least one merged PR in tensor4all/tenferro-rs.

Everything else is refused, and the workflow then prints its existing
admin/maintain refusal unchanged. Missing, malformed or contradictory fields
(a sender that is not the actor, an unknown actor type, a swarm login with the
wrong type or App ID, a non-integer merge count) refuse: a failed lookup is
never promoted to an allow. The later steps of the dispatch (the full
`approved_head_sha` that must equal the PR head, the re-read of the PR) are
unchanged and still apply.

Usage: runpod_dispatch_actor.py < facts.json
       prints `allow: <reason>` or `refuse: <reason>`;
       exit 0 = allow, 1 = refuse, 2 = unreadable input (also a refusal).
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Mapping
from typing import Any, TextIO

REPOSITORY = "tensor4all/tenferro-rs"
SWARM_APP_LOGIN = "agent-swarm-shinaoka[bot]"
SWARM_APP_ID = 6107529
ACTOR_TYPES = frozenset({"User", "Bot"})
LOGIN_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
BOT_LOGIN_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})\[bot\]")


def _is_login(value: Any) -> bool:
    return isinstance(value, str) and bool(
        LOGIN_RE.fullmatch(value) or BOT_LOGIN_RE.fullmatch(value)
    )


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def decide(facts: Any) -> tuple[bool, str]:
    """Return `(allowed, reason)` for the facts of one dispatch. Pure."""

    if not isinstance(facts, Mapping):
        return False, "facts are not a JSON object"
    actor = facts.get("actor_login")
    if not _is_login(actor):
        return False, f"actor login {actor!r} is not a valid GitHub login"
    if facts.get("sender_login") != actor:
        return False, (
            f"event sender {facts.get('sender_login')!r} is not the workflow actor {actor!r}"
        )
    actor_type = facts.get("actor_type")
    if actor_type not in ACTOR_TYPES:
        return False, f"actor type {actor_type!r} is not User or Bot"
    if (actor_type == "Bot") != bool(BOT_LOGIN_RE.fullmatch(actor)):
        return False, f"actor type {actor_type!r} does not match login {actor!r}"
    head_repo = facts.get("pr_head_repo")
    if head_repo != REPOSITORY:
        return False, f"PR head repository {head_repo!r} is not {REPOSITORY}"

    if actor == SWARM_APP_LOGIN:
        app_id = facts.get("actor_app_id")
        if (
            actor_type == "Bot"
            and isinstance(app_id, int)
            and not isinstance(app_id, bool)
            and app_id == SWARM_APP_ID
        ):
            return True, (
                f"{actor} is the swarm GitHub App (type Bot, App ID {SWARM_APP_ID}) "
                f"and the PR head repository is {REPOSITORY}"
            )
        # A swarm login with any other type or App ID is an impostor or a
        # failed lookup; it never falls through to the merged-PR rule.
        return False, (
            f"{actor} claims the swarm App login but has type {actor_type!r} and "
            f"App ID {app_id!r} (requires Bot and {SWARM_APP_ID})"
        )

    author = facts.get("pr_author")
    if not _is_login(author):
        return False, f"PR author {author!r} is not a valid GitHub login"
    merged = facts.get("pr_author_merged_prs")
    if not _is_count(merged):
        return False, f"merged-PR count of {author} is unknown ({merged!r}); lookup failed"
    if merged >= 1:
        return True, f"PR author {author} has {merged} merged PR(s) in {REPOSITORY}"
    return False, f"PR author {author} has no merged PR in {REPOSITORY}"


def main(stdin: TextIO = sys.stdin) -> int:
    try:
        facts = json.loads(stdin.read())
    except ValueError as error:
        print(f"refuse: facts are not valid JSON ({error})")
        return 2
    allowed, reason = decide(facts)
    print(f"{'allow' if allowed else 'refuse'}: {reason}")
    return 0 if allowed else 1


if __name__ == "__main__":
    sys.exit(main())
