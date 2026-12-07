#!/usr/bin/env python3
"""Trust-side decision for a PR author or workflow actor of the RunPod lane (#2981).

`runpod-gpu-test.yml` (`authorize`, `workflow_run` path) asks this script
whether a login may launch RunPod CI without a maintainer's manual approval.
The decision uses only server-side facts read with the workflow token, never
anything a PR controls:

* repository role `admin`, `maintain` or `write`, or
* membership of the `tensor4all` organization
  (`GET /orgs/tensor4all/members/{login}`; 204 means member).

Everything else, and every API failure, is `manual`: the caller then fails
`authorize` and the existing route stays (a maintainer dispatches with
`recover_runpod_pr.py PR --approve-head SHA`). A failed lookup is never
promoted to `authorize`.

Usage: runpod_trust.py REPOSITORY LOGIN   (exit 0 = authorize, 1 = manual)
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable

ORG = "tensor4all"
TRUSTED_ROLES = frozenset({"admin", "maintain", "write"})
AUTHORIZE = "authorize"
MANUAL = "manual"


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
    if role is None or org_member is None:
        return MANUAL, "a permission lookup failed; falling back to manual approval"
    return MANUAL, f"has '{role}' repository role and is not a {ORG} member"


Gh = Callable[[list[str]], subprocess.CompletedProcess]


def _gh(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", "api", *args], capture_output=True, text=True, check=False)


def lookup(repository: str, login: str, gh: Gh = _gh) -> tuple[str | None, bool | None]:
    """Read the role and org membership of `login`; `None` marks a failed lookup."""

    role_run = gh([f"repos/{repository}/collaborators/{login}/permission", "--jq", ".role_name"])
    role = role_run.stdout.strip() if role_run.returncode == 0 and role_run.stdout.strip() else None
    # 204 = member (exit 0). 404 = not a visible member. Anything else
    # (rate limit, 5xx, network) is unknown, not "not a member".
    member_run = gh([f"orgs/{ORG}/members/{login}", "--silent"])
    if member_run.returncode == 0:
        org_member: bool | None = True
    elif "404" in member_run.stderr:
        org_member = False
    else:
        org_member = None
    return role, org_member


def main(argv: list[str], gh: Gh = _gh) -> int:
    if len(argv) != 2 or not argv[1]:
        print("usage: runpod_trust.py REPOSITORY LOGIN", file=sys.stderr)
        return 2
    repository, login = argv
    decision, reason = classify(*lookup(repository, login, gh))
    print(f"{decision}: {login} {reason}")
    return 0 if decision == AUTHORIZE else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
