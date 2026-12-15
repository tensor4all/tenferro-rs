#!/usr/bin/env python3
"""Trust-side decision for a PR author or workflow actor of the RunPod lane (#2981).

`runpod-gpu-test.yml` (`authorize`, `workflow_run` path) asks this script
whether a login may launch RunPod CI without a maintainer's manual approval.
The decision uses only server-side facts read with the workflow token, never
anything a PR controls:

* repository role `admin`, `maintain` or `write`, or
* membership of the `tensor4all` organization
  (`GET /orgs/tensor4all/members/{login}`; 204 means member, HTTP 404 means
  not a visible member).

The membership lookup has three outcomes. A 403 (or any other failure) means
"membership not readable with this token": with the repository-scoped
`GITHUB_TOKEN` a private membership may not be readable. That is unknown, not
"not a member", and fails closed to `manual`. The script prints a line naming
the membership API and the 403 so an operator reading the `authorize` log sees
it. Whether `GITHUB_TOKEN` ever gets a 204 for a real org member is NOT proven
by the unit tests; it is checked by the live run that #2981 requires.

A LOGIN that is not a plausible GitHub login (`^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$`)
is `manual` and is never looked up, since it is used inside an API path.

Everything else, and every API failure, is `manual`: the caller then fails
`authorize` and the existing route stays (a maintainer dispatches with
`recover_runpod_pr.py PR --approve-head SHA`). A failed lookup is never
promoted to `authorize`.

`--org-member-only` is the stricter question asked for a FORK PR (#3007): only
the org-membership answer counts, a repository role never authorizes a fork PR
here. `GITHUB_TOKEN` is not an org member, so it sees PUBLIC membership only
(204 member, 404 not a member or a private member); a private member therefore
gets `manual` and the `--approve-head` route. That is the fail-closed side.
A GitHub App token with `members: read` would also see private members; it is
not used here so that no secret reaches the authorize job.
Since #3173 the merged-PR rule below also applies on this path: any login
with at least one merged PR in REPOSITORY is trusted for a fork PR. That is a
wider boundary than org membership, and it overrides an unreadable (403 or
failed) membership answer that would otherwise fail closed to `manual`.

Merged-PR history (#3173, owner decision) is a further OR for both
questions: a LOGIN with at least one merged PR in REPOSITORY is `authorize`,
for a same-repository PR and a fork PR alike. It is read with ONE search
(`GET search/issues?q=repo:R is:pr is:merged author:LOGIN`, `total_count`)
and only when the rules above did not already authorize. A GitHub App bot
login `<slug>[bot]` is searched as `author:app/<slug>`; such a login has no
repository role or org membership, so only its merged history can authorize
it. A failed search, a rate limit or a malformed answer is `manual`.

Usage: runpod_trust.py [--org-member-only] REPOSITORY LOGIN
       (exit 0 = authorize, 1 = manual)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import urllib.parse
from collections.abc import Callable

ORG = "tensor4all"
TRUSTED_ROLES = frozenset({"admin", "maintain", "write"})
AUTHORIZE = "authorize"
MANUAL = "manual"
LOGIN_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")
BOT_LOGIN_RE = re.compile(r"([A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))\[bot\]")


def classify(role: str | None, org_member: bool | None) -> tuple[str, str]:
    """Return `(decision, reason)`.

    `role` is the repository role name, `None` when the lookup failed.
    `org_member` is `True`/`False`, `None` when the lookup failed. The
    same decision applies to a same-repository PR and to a fork PR: the head
    repository does not change who the author is.
    """

    if role in TRUSTED_ROLES:
        return AUTHORIZE, f"has '{role}' repository role"
    if org_member is True:
        return AUTHORIZE, f"is a member of the {ORG} organization"
    if role is None and org_member is None:
        return MANUAL, "role lookup and org-membership lookup both failed; falling back to manual approval"
    if role is None:
        return MANUAL, "role lookup failed (collaborator permission API); falling back to manual approval"
    if org_member is None:
        return MANUAL, (
            f"org-membership lookup failed or is not readable with this token "
            f"(orgs/{ORG}/members); falling back to manual approval"
        )
    return MANUAL, f"has '{role}' repository role and is not a {ORG} member"


Gh = Callable[[list[str]], subprocess.CompletedProcess]


def _gh(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", "api", *args], capture_output=True, text=True, check=False)


def lookup_org_member(login: str, gh: Gh = _gh) -> bool | None:
    """Read the org membership of `login`; `None` marks a failed lookup."""

    # 204 = member (exit 0). "HTTP 404" in stderr with a non-zero exit = not a
    # visible member. Anything else (403 private membership, rate limit, 5xx,
    # network) is unknown, not "not a member".
    member_run = gh([f"orgs/{ORG}/members/{login}", "--silent"])
    if member_run.returncode == 0:
        return True
    if member_run.returncode != 0 and "HTTP 404" in member_run.stderr:
        return False
    if "HTTP 403" in member_run.stderr:
        print(
            f"note: GET orgs/{ORG}/members/{login} returned HTTP 403: "
            "membership not readable with this token; treating as unknown (manual)"
        )
    return None


def lookup(repository: str, login: str, gh: Gh = _gh) -> tuple[str | None, bool | None]:
    """Read the role and org membership of `login`; `None` marks a failed lookup."""

    role_run = gh([f"repos/{repository}/collaborators/{login}/permission", "--jq", ".role_name"])
    role = role_run.stdout.strip() if role_run.returncode == 0 and role_run.stdout.strip() else None
    return role, lookup_org_member(login, gh)


def classify_org_only(org_member: bool | None) -> tuple[str, str]:
    """Return `(decision, reason)` for a fork PR author: membership alone decides."""

    if org_member is True:
        return AUTHORIZE, f"is a member of the {ORG} organization"
    if org_member is None:
        return MANUAL, (
            f"org-membership lookup failed or is not readable with this token "
            f"(orgs/{ORG}/members); fork PR needs manual approval"
        )
    return MANUAL, f"is not a visible {ORG} member; fork PR needs manual approval"


def search_author(login: str) -> str:
    """The search `author:` value: `app/<slug>` for an App bot, else the login."""

    bot = BOT_LOGIN_RE.fullmatch(login)
    return f"app/{bot.group(1)}" if bot else login


def lookup_merged_prs(repository: str, login: str, gh: Gh = _gh) -> int | None:
    """Count merged PRs of `login` in `repository` with one search; `None` = failed."""

    query = f"repo:{repository} is:pr is:merged author:{search_author(login)}"
    run = gh([f"search/issues?q={urllib.parse.quote(query, safe='')}&per_page=1"])
    if run.returncode != 0:
        return None
    try:
        data = json.loads(run.stdout)
    except ValueError:
        return None
    count = data.get("total_count") if isinstance(data, dict) else None
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        return None
    return count


def main(argv: list[str], gh: Gh = _gh) -> int:
    org_only = "--org-member-only" in argv
    argv = [a for a in argv if a != "--org-member-only"]
    if len(argv) != 2:
        print("usage: runpod_trust.py [--org-member-only] REPOSITORY LOGIN", file=sys.stderr)
        return 2
    repository, login = argv
    # `null` is what `jq -r` prints for a missing field; it is never a login.
    is_bot = BOT_LOGIN_RE.fullmatch(login) is not None
    if login == "null" or not (LOGIN_RE.fullmatch(login) or is_bot):
        print(f"{MANUAL}: login is not a valid GitHub login; no lookup made")
        return 1
    if is_bot:
        decision, reason = MANUAL, "is a GitHub App bot (no repository role or org membership)"
    elif org_only:
        decision, reason = classify_org_only(lookup_org_member(login, gh))
    else:
        decision, reason = classify(*lookup(repository, login, gh))
    if decision != AUTHORIZE:
        merged = lookup_merged_prs(repository, login, gh)
        if merged is not None and merged >= 1:
            decision, reason = AUTHORIZE, f"has {merged} merged PR(s) in {repository}"
        elif merged is None:
            reason = f"{reason}; merged-PR search failed; manual"
        elif is_bot:
            reason = f"{reason} and no merged PR in {repository}"
    print(f"{decision}: {login} {reason}")
    return 0 if decision == AUTHORIZE else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
