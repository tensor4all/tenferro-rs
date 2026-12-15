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

One exception (#3173, owner decision) trusts the swarm GitHub App's bot,
and only it, on a same-repository PR. It is taken only when ALL of these hold:

* LOGIN is exactly `agent-swarm-shinaoka[bot]`;
* `GET /users/{LOGIN}` answers `type == "Bot"` and the bot user id
  366241980, and `GET /apps/agent-swarm-shinaoka` answers App id 6107529
  (ids read from the API and compared, never derived from the login);
* `--head-repo` names `tensor4all/tenferro-rs` and REPOSITORY is that same
  repository (not a fork).

Any other bot, App or login takes the rules above unchanged; a failed lookup
is `manual`. `--org-member-only` (fork PRs) never takes the exception.

Usage: runpod_trust.py [--org-member-only] [--head-repo HEAD_REPO] REPOSITORY LOGIN
       (exit 0 = authorize, 1 = manual)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable

ORG = "tensor4all"
TRUSTED_ROLES = frozenset({"admin", "maintain", "write"})
AUTHORIZE = "authorize"
MANUAL = "manual"
LOGIN_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})")

# The swarm GitHub App exception (#3173). Ids are compared with API answers.
SWARM_BOT_LOGIN = "agent-swarm-shinaoka[bot]"
SWARM_BOT_USER_PATH = "users/agent-swarm-shinaoka%5Bbot%5D"
SWARM_BOT_USER_ID = 366241980
SWARM_APP_PATH = "apps/agent-swarm-shinaoka"
SWARM_APP_ID = 6107529
SWARM_REPOSITORY = "tensor4all/tenferro-rs"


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


def _api_json(path: str, gh: Gh) -> dict | None:
    run = gh([path])
    if run.returncode != 0:
        return None
    try:
        data = json.loads(run.stdout)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def classify_swarm_app(repository: str, head_repo: str | None, gh: Gh = _gh) -> tuple[str, str]:
    """Return `(decision, reason)` for `SWARM_BOT_LOGIN` (#3173)."""

    if repository != SWARM_REPOSITORY or head_repo != SWARM_REPOSITORY:
        return MANUAL, f"head repository {head_repo} is not {SWARM_REPOSITORY}; swarm App exception not taken"
    user = _api_json(SWARM_BOT_USER_PATH, gh)
    if (
        user is None
        or user.get("login") != SWARM_BOT_LOGIN
        or user.get("type") != "Bot"
        or user.get("id") != SWARM_BOT_USER_ID
    ):
        return MANUAL, "user lookup is not the swarm App bot (login/type/id); swarm App exception not taken"
    app = _api_json(SWARM_APP_PATH, gh)
    if app is None or app.get("id") != SWARM_APP_ID:
        return MANUAL, f"App lookup did not answer App id {SWARM_APP_ID}; swarm App exception not taken"
    return AUTHORIZE, f"is the swarm GitHub App bot (App id {SWARM_APP_ID}) on a same-repository PR"


def main(argv: list[str], gh: Gh = _gh) -> int:
    org_only = "--org-member-only" in argv
    argv = [a for a in argv if a != "--org-member-only"]
    head_repo = None
    if "--head-repo" in argv:
        i = argv.index("--head-repo")
        if i + 1 >= len(argv):
            print("usage: runpod_trust.py [--org-member-only] REPOSITORY LOGIN", file=sys.stderr)
            return 2
        head_repo = argv[i + 1]
        argv = argv[:i] + argv[i + 2 :]
    if len(argv) != 2:
        print("usage: runpod_trust.py [--org-member-only] REPOSITORY LOGIN", file=sys.stderr)
        return 2
    repository, login = argv
    if login == SWARM_BOT_LOGIN and not org_only:
        decision, reason = classify_swarm_app(repository, head_repo, gh)
        print(f"{decision}: {login} {reason}")
        return 0 if decision == AUTHORIZE else 1
    # `null` is what `jq -r` prints for a missing field; it is never a login.
    if login == "null" or not LOGIN_RE.fullmatch(login):
        print(f"{MANUAL}: login is not a valid GitHub login; no lookup made")
        return 1
    if org_only:
        decision, reason = classify_org_only(lookup_org_member(login, gh))
    else:
        decision, reason = classify(*lookup(repository, login, gh))
    print(f"{decision}: {login} {reason}")
    return 0 if decision == AUTHORIZE else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
