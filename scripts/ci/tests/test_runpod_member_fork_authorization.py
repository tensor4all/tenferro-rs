"""Run the RunPod `authorize` step for an automatic fork PR run (#3007).

The real `Check actor and PR source are allowed` script runs on a `workflow_run`
event with a stub `gh` executable on PATH (the script and `runpod_trust.py`
both call `gh api`). The stub serves the PR, the paginated PR listings
(`pulls?state=open&per_page=100` and `pulls?state=all&per_page=100`), and
`orgs/tensor4all/members/{login}` (204 member, HTTP 404 otherwise, HTTP 403
when unreadable). Nothing here reaches the network or a pod.

Policy under test: a fork PR passes when its author and the triggering actor
are `tensor4all` org members; an outsider fork PR is refused and keeps the
`--approve-head` route; a repository role never authorizes a fork PR; a
same-repo PR keeps today's behaviour; a PR that is already merged or closed at
the triggering head authorizes nothing and succeeds with no `pr_number`
(#3076).
"""

import json
import os
import stat
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORKFLOW = ".github/workflows/runpod-gpu-test.yml"
REPO = "tensor4all/tenferro-rs"
HEAD = "c" * 40
BASE = "e" * 40
FORK = "member/tenferro-rs"

GH = r'''#!/usr/bin/env python3
import json, os, subprocess, sys, urllib.parse
args = sys.argv[1:]
assert args[0] == "api", args
state = json.load(open(os.environ["GH_STATE"]))
rest = args[1:]
path = next(a for a in rest if a.startswith(("repos/", "orgs/", "search/")))
jq = rest[rest.index("--jq") + 1] if "--jq" in rest else None
paginate = "--paginate" in rest
with open(os.environ["GH_LOG"], "a") as log:
    log.write(path + "\n")

def emit(payload):
    text = json.dumps(payload)
    if jq:
        out = subprocess.run(["jq", "-r", jq], input=text, capture_output=True, text=True, check=True)
        sys.stdout.write(out.stdout)
    else:
        print(text)

if path.startswith("search/issues?"):
    query = urllib.parse.parse_qs(path.split("?", 1)[1], strict_parsing=True)
    author = query["q"][0].split("author:", 1)[1]
    answer = state.get("merged", {}).get(author, 0)
    if answer == "fail":
        sys.stderr.write("gh: API rate limit exceeded (HTTP 403)\n")
        sys.exit(1)
    emit({"total_count": answer, "incomplete_results": False, "items": []})
    sys.exit(0)
if path.startswith("orgs/"):
    login = path.rsplit("/", 1)[1]
    answer = state["members"].get(login, 404)
    if answer == 204:
        sys.exit(0)
    sys.stderr.write(f"gh: HTTP {answer}\n")
    sys.exit(1)
if "/collaborators/" in path:
    print(state["roles"].get(path.split("/collaborators/")[1].split("/")[0], "none"))
elif path.endswith("/labels"):
    pass
elif "/files" in path:
    # Not a `.rs` path: the script would otherwise `git fetch` the endpoints.
    print("crates/tenferro-gpu/Cargo.toml")
elif "/pulls?" in path:
    query = urllib.parse.parse_qs(path.split("?", 1)[1], strict_parsing=True)
    assert set(query) == {"state", "per_page"}, query
    assert query["per_page"] == ["100"], query
    listings = {
        ("open", "100"): state["open_pr_pages"],
        ("all", "100"): state["all_pr_pages"],
    }
    if query["state"] == ["all"] and state.get("all_fail"):
        sys.stderr.write("gh: HTTP 502\n")
        sys.exit(1)
    pages = listings[(query["state"][0], query["per_page"][0])]
    if not paginate:
        pages = pages[:1]
    for page in pages:
        emit(page)
elif "/commits/" in path and path.endswith("/pulls"):
    sys.exit(f"retired commits/<sha>/pulls endpoint must not be called: {path}")
elif path.endswith("/merge"):
    emit({"object": {"sha": "f" * 40}})
elif "/pulls/" in path:
    emit(state["pr"])
else:
    sys.exit(f"unexpected gh call: {rest}")
'''


def authorize_step(text: str) -> str:
    body = text.split("      - name: Check actor and PR source are allowed\n", 1)[1]
    return body.split("\n  runpod-contract:\n", 1)[0]


def authorize_script(text: str) -> str:
    return textwrap.dedent(authorize_step(text).split("        run: |\n", 1)[1])


def pr(author="alice", repo=FORK, head=HEAD, number=3100, state="open"):
    return {
        "number": number,
        "state": state,
        "user": {"login": author},
        "head": {"sha": head, "repo": {"full_name": repo}},
        "base": {"sha": BASE},
    }


def run_authorize(
    *,
    members,
    roles=None,
    actor="alice",
    pull=None,
    open_prs=None,
    open_pr_pages=None,
    all_pr_pages=None,
    all_fail=False,
    pull_requests=None,
    merged=None,
):
    pull = pull or pr()
    if open_pr_pages is None:
        open_pr_pages = [[pull] if open_prs is None else open_prs]
    # No PR in any state is the default: the lookup including closed PRs only
    # runs when the open-PR lookup comes back empty.
    if all_pr_pages is None:
        all_pr_pages = [[]]
    state = {
        "members": members,
        "roles": roles or {},
        "pr": pull,
        "open_pr_pages": open_pr_pages,
        "all_pr_pages": all_pr_pages,
        "all_fail": all_fail,
        "merged": merged or {},
    }
    script = authorize_script((ROOT / WORKFLOW).read_text())
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        gh = tmp / "bin" / "gh"
        gh.parent.mkdir()
        gh.write_text(GH)
        gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
        (tmp / "state.json").write_text(json.dumps(state))
        out = tmp / "github_output"
        out.write_text("")
        env = dict(os.environ) | {
            "PATH": f"{gh.parent}:{os.environ['PATH']}",
            "GH_TOKEN": "token",
            "GH_STATE": str(tmp / "state.json"),
            "GH_LOG": str(tmp / "gh.log"),
            "GITHUB_OUTPUT": str(out),
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_REF": "refs/heads/main",
            "GITHUB_ACTOR": actor,
            "ORG_NAME": "tensor4all",
            "EVENT_NAME": "workflow_run",
            "MANUAL_PR_NUMBER": "0",
            "MANUAL_TENFERRO_REF": "",
            "MANUAL_GATE_HEAD_SHA": "",
            "MANUAL_APPROVED_HEAD_SHA": "",
            "WORKFLOW_RUN_ACTOR": actor,
            "WORKFLOW_RUN_EVENT": "pull_request",
            # GitHub leaves this empty for a fork PR.
            "WORKFLOW_RUN_PULL_REQUESTS": json.dumps(
                [] if pull_requests is None else pull_requests
            ),
            "WORKFLOW_RUN_HEAD_SHA": HEAD,
        }
        result = subprocess.run(
            ["bash", "-c", script.replace("/tmp/", f"{directory}/")],
            cwd=ROOT, env=env, text=True, capture_output=True, check=False,
        )
        outputs = dict(l.split("=", 1) for l in out.read_text().splitlines() if "=" in l)
        log = (tmp / "gh.log").read_text() if (tmp / "gh.log").exists() else ""
    return result, outputs, log


class MemberForkTests(unittest.TestCase):
    def test_member_fork_pr_reaches_authorize_pass_at_its_exact_head(self) -> None:
        unrelated = pr(author="other", repo="other/tenferro-rs", head="1" * 40, number=3099)
        result, outputs, log = run_authorize(
            members={"alice": 204},
            open_prs=[unrelated, pr()],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["fork_pr"], "true")
        self.assertEqual(outputs["tenferro_ref"], HEAD)
        self.assertEqual(outputs["target_head_sha"], HEAD)
        self.assertNotIn("target_base_sha", outputs)
        self.assertEqual(outputs["pr_number"], "3100")
        self.assertEqual(outputs["run_gpu"], "true")
        self.assertIn("orgs/tensor4all/members/alice", log)
        self.assertIn(f"repos/{REPO}/pulls?state=open&per_page=100", log)
        self.assertNotIn("/commits/", log)

    def test_payload_pull_requests_takes_precedence_for_same_repo_pr(self) -> None:
        payload_pr = {
            "number": 3100,
            "head": {"sha": HEAD},
            "base": {"sha": BASE},
        }
        result, outputs, log = run_authorize(
            members={},
            roles={"alice": "write"},
            pull=pr(repo=REPO),
            open_prs=[],
            pull_requests=[payload_pr],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["fork_pr"], "false")
        self.assertEqual(outputs["tenferro_ref"], "f" * 40)
        self.assertEqual(outputs["target_head_sha"], HEAD)
        self.assertEqual(outputs["target_base_sha"], BASE)
        self.assertEqual(outputs["pr_number"], "3100")
        self.assertNotIn("/pulls?", log)
        self.assertNotIn("/commits/", log)

    def test_multi_page_open_pr_listing_finds_unique_and_rejects_cross_page_duplicate(
        self,
    ) -> None:
        unrelated = pr(author="other", repo="other/tenferro-rs", head="1" * 40, number=3099)
        ok, outputs, _ = run_authorize(
            members={"alice": 204},
            open_pr_pages=[[unrelated], [pr()]],
        )
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertEqual(outputs["pr_number"], "3100")
        self.assertEqual(outputs["fork_pr"], "true")

        dup, dup_outputs, _ = run_authorize(
            members={"alice": 204},
            open_pr_pages=[[pr(number=3100)], [pr(number=3101)]],
            all_pr_pages=[[pr(number=3100), pr(number=3101)]],
        )
        self.assertNotEqual(dup.returncode, 0)
        self.assertIn(
            f"workflow_run did not include an associated pull request, and 2 PRs have head {HEAD}",
            dup.stdout,
        )
        self.assertNotIn("tenferro_ref", dup_outputs)

    def test_outsider_fork_pr_is_still_denied(self) -> None:
        for answer in (404, 403, 502):
            with self.subTest(answer=answer):
                result, outputs, _ = run_authorize(members={"alice": answer})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--approve-head", result.stdout)
                self.assertNotIn("tenferro_ref", outputs)

    def test_a_write_role_never_authorizes_a_fork_pr(self) -> None:
        for role in ("write", "maintain", "admin"):
            result, outputs, _ = run_authorize(members={}, roles={"alice": role})
            self.assertNotEqual(result.returncode, 0, role)
            self.assertNotIn("tenferro_ref", outputs)

    def test_a_non_member_actor_on_a_member_fork_pr_is_denied(self) -> None:
        result, outputs, _ = run_authorize(members={"alice": 204}, actor="mallory")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Source workflow actor mallory", result.stdout)
        self.assertNotIn("tenferro_ref", outputs)

    def test_no_single_open_pr_and_no_closed_pr_for_the_head_is_denied(self) -> None:
        cases = (
            ("head_mismatch", dict(pull=pr(head="d" * 40), open_prs=[pr(head="d" * 40)])),
            ("empty_open_prs", dict(open_prs=[])),
            # A closed PR at a different head must not be mistaken for this one.
            ("closed_pr_at_another_head", dict(open_prs=[], all_pr_pages=[[pr(state="closed", head="d" * 40)]])),
        )
        for name, kw in cases:
            with self.subTest(case=name):
                result, outputs, log = run_authorize(members={"alice": 204}, **kw)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(
                    f"workflow_run did not include an associated pull request, and no PR in any state has head {HEAD}.",
                    result.stdout,
                )
                self.assertNotIn("tenferro_ref", outputs)
                self.assertIn(f"repos/{REPO}/pulls?state=all&per_page=100", log)

    def test_an_all_states_lookup_failure_is_denied(self) -> None:
        result, outputs, log = run_authorize(
            members={"alice": 204}, open_prs=[], all_fail=True
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HTTP 502", result.stderr)
        self.assertEqual(outputs, {})
        self.assertIn(f"repos/{REPO}/pulls?state=all&per_page=100", log)

    def test_a_closed_or_merged_pr_at_the_head_skips_instead_of_failing(self) -> None:
        # #3076: GitHub creates the triggering `pull_request` run (an `edited`
        # no-op) after the PR merged, so `pull_requests` is empty and no open PR
        # has that head. The closed PR at the head must end in a notice and a
        # successful run that authorizes nothing, never a red run and never a
        # paid pod.
        result, outputs, log = run_authorize(
            members={"alice": 204},
            open_prs=[],
            all_pr_pages=[[pr(state="closed", head="d" * 40), pr(state="closed")]],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(
            f"::notice::workflow_run did not include an associated pull request; the only PR with head {HEAD} is #3100, which is already closed",
            result.stdout,
        )
        # Authorizing nothing: no pr_number, no policy, no paid path.
        self.assertEqual(outputs, {})
        self.assertIn(f"repos/{REPO}/pulls?state=all&per_page=100", log)
        # The closed PR is never fetched, so nothing downstream can resolve it
        # into a ref, a policy or a pod.
        self.assertNotIn(f"repos/{REPO}/pulls/3100", log)
        self.assertNotIn("members/", log)
        self.assertNotIn("collaborators/", log)

    def test_an_ambiguous_head_is_denied_even_when_a_closed_pr_matches(self) -> None:
        for name, all_pages in (
            ("closed_and_open", [[pr(number=3100, state="closed"), pr(number=3101)]]),
            ("two_closed_across_pages", [[pr(number=3100, state="closed")], [pr(number=3101, state="closed")]]),
        ):
            with self.subTest(case=name):
                result, outputs, _ = run_authorize(
                    members={"alice": 204}, open_prs=[], all_pr_pages=all_pages
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(
                    f"workflow_run did not include an associated pull request, and 2 PRs have head {HEAD}",
                    result.stdout,
                )
                self.assertNotIn("tenferro_ref", outputs)

    def test_one_open_pr_found_only_by_the_all_lookup_is_denied(self) -> None:
        # A PR opened between the open-PR lookup and the lookup including
        # closed PRs: a single open match there is not what the open lookup
        # returned, so the run stays fail-closed rather than authorizing on the
        # second query.
        result, outputs, _ = run_authorize(
            members={"alice": 204}, open_prs=[], all_pr_pages=[[pr(number=3100)]]
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(
            f"the only PR with head {HEAD} is #3100 in state 'open', which is not what the open-PR lookup returned",
            result.stdout,
        )
        self.assertNotIn("tenferro_ref", outputs)

    def test_same_repo_pr_keeps_the_role_or_membership_route(self) -> None:
        result, outputs, _ = run_authorize(
            members={}, roles={"alice": "write"}, pull=pr(repo=REPO)
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["fork_pr"], "false")
        self.assertEqual(outputs["target_base_sha"], BASE)


class MergedHistoryAuthorizeTests(unittest.TestCase):
    """#3173: a login with a merged PR in the repository is authorized."""

    def test_fork_pr_of_an_author_with_merged_prs_is_authorized(self) -> None:
        result, outputs, log = run_authorize(members={}, merged={"alice": 2})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["fork_pr"], "true")
        self.assertEqual(outputs["tenferro_ref"], HEAD)
        self.assertIn("search/issues?", log)

    def test_first_time_fork_author_still_needs_approval(self) -> None:
        result, outputs, _ = run_authorize(members={}, merged={"alice": 0})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--approve-head", result.stdout)
        self.assertNotIn("tenferro_ref", outputs)

    def test_same_repo_bot_pr_with_merged_prs_is_authorized(self) -> None:
        bot = "agent-swarm-shinaoka[bot]"
        result, outputs, log = run_authorize(
            members={}, actor=bot, pull=pr(author=bot, repo=REPO),
            merged={"app/agent-swarm-shinaoka": 5},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["fork_pr"], "false")
        self.assertNotIn("collaborators/", log)
        self.assertNotIn("members/", log)

    def test_search_failure_is_refused(self) -> None:
        for repo in (FORK, REPO):
            result, outputs, _ = run_authorize(
                members={}, pull=pr(repo=repo), merged={"alice": "fail"}
            )
            self.assertNotEqual(result.returncode, 0, repo)
            self.assertNotIn("tenferro_ref", outputs)


def recheck_step(child: str) -> str:
    step = child.split("      - name: Re-check fork PR authorization before provisioning\n", 1)[1]
    return step.split("\n      - name:", 1)[0]


def parse_step_env(step: str) -> dict[str, str]:
    env_block = step.split("        env:\n", 1)[1].split("\n        run: |\n", 1)[0]
    bindings = {}
    for line in env_block.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, value = stripped.split(":", 1)
        bindings[key.strip()] = value.strip()
    return bindings


def resolve_workflow_call_expr(value: str, *, inputs: dict[str, str]) -> str:
    """Resolve a GitHub Actions expression as seen inside a `workflow_call` job.

    Inside a reusable workflow, `github.event_name` is `workflow_call` and
    `github.event.workflow_run.*` is not available; only explicit `inputs.*`
    carry the caller's trigger context.
    """

    if not (value.startswith("${{") and value.endswith("}}")):
        return value
    expr = value[3:-2].strip()
    if expr == "github.token":
        return "token"
    if expr == "github.event_name":
        return "workflow_call"
    if expr == "github.actor":
        return ""
    if expr.startswith("github.event.workflow_run."):
        return ""
    if expr.startswith("inputs."):
        name = expr.split(".", 1)[1]
        if name in inputs:
            return inputs[name]
    raise AssertionError(f"unexpected expression in re-check step env: {value}")


def run_recheck(*, event, members, roles=None, actor="maintainer", workflow_run_actor="alice"):
    child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
    step = recheck_step(child)
    env_bindings = parse_step_env(step)
    script = textwrap.dedent(step.split("        run: |\n", 1)[1])
    resolved_env = {
        key: resolve_workflow_call_expr(
            expr,
            inputs={
                "pr_number": "3100",
                "caller_event_name": event,
                "workflow_run_actor": workflow_run_actor,
                "dispatch_actor": actor,
            },
        )
        for key, expr in env_bindings.items()
    }
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        gh = tmp / "bin" / "gh"
        gh.parent.mkdir()
        gh.write_text(GH)
        gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
        (tmp / "state.json").write_text(
            json.dumps({"members": members, "roles": roles or {}, "pr": pr(), "by_head": []})
        )
        env = dict(os.environ) | {
            "PATH": f"{gh.parent}:{os.environ['PATH']}",
            "GH_STATE": str(tmp / "state.json"),
            "GH_LOG": str(tmp / "gh.log"),
            "GITHUB_REPOSITORY": REPO,
            "GITHUB_EVENT_NAME": "workflow_call",
            "ORG_NAME": "tensor4all",
        } | resolved_env
        return subprocess.run(
            ["bash", "-c", script], cwd=ROOT, env=env, text=True, capture_output=True, check=False
        )


class PaidLaneRecheckTests(unittest.TestCase):
    """runpod-gpu-execute.yml repeats the decision from the API before spending."""

    def test_recheck_reads_explicit_workflow_call_inputs_from_parent(self) -> None:
        child = (ROOT / ".github/workflows/runpod-gpu-execute.yml").read_text()
        inputs_block = child.split("\n  workflow_call:\n    inputs:\n", 1)[1].split("\n    secrets:\n", 1)[0]
        for input_name in ("caller_event_name:", "workflow_run_actor:", "dispatch_actor:"):
            self.assertIn(f"\n      {input_name}\n", "\n" + inputs_block)

        env_bindings = parse_step_env(recheck_step(child))
        self.assertEqual(env_bindings["EVENT_NAME"], "${{ inputs.caller_event_name }}")
        self.assertEqual(env_bindings["WORKFLOW_RUN_ACTOR"], "${{ inputs.workflow_run_actor }}")
        self.assertEqual(env_bindings["DISPATCH_ACTOR"], "${{ inputs.dispatch_actor }}")
        for expr in env_bindings.values():
            self.assertNotIn("github.event_name", expr)
            self.assertNotIn("github.event.workflow_run", expr)

        callers = [
            path
            for path in sorted((ROOT / ".github/workflows").glob("*.yml"))
            if "uses: ./.github/workflows/runpod-gpu-execute.yml" in path.read_text()
        ]
        self.assertEqual([p.name for p in callers], ["runpod-gpu-test.yml"])
        parent = (ROOT / WORKFLOW).read_text()
        call_block = parent.split("uses: ./.github/workflows/runpod-gpu-execute.yml\n", 1)[1].split(
            "\n    secrets:\n", 1
        )[0]
        self.assertIn("caller_event_name: ${{ github.event_name }}", call_block)
        self.assertIn("workflow_run_actor: ${{ github.event.workflow_run.actor.login || '' }}", call_block)
        self.assertIn("dispatch_actor: ${{ github.actor }}", call_block)

    def test_member_author_and_actor_pass_the_recheck_on_workflow_run(self) -> None:
        result = run_recheck(
            event="workflow_run",
            members={"alice": 204, "bob": 204},
            workflow_run_actor="bob",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_non_member_author_is_refused_on_workflow_run(self) -> None:
        for answer in (404, 403):
            result = run_recheck(
                event="workflow_run",
                members={"alice": answer, "bob": 204},
                workflow_run_actor="bob",
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("refusing provisioning", result.stdout)

    def test_non_member_or_missing_workflow_run_actor_is_refused(self) -> None:
        for workflow_run_actor, members in (
            ("mallory", {"alice": 204, "mallory": 404}),
            ("mallory", {"alice": 204, "mallory": 403}),
            ("", {"alice": 204}),
        ):
            with self.subTest(actor=workflow_run_actor, members=members):
                result = run_recheck(
                    event="workflow_run",
                    members=members,
                    workflow_run_actor=workflow_run_actor,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("refusing provisioning", result.stdout)

    def test_a_maintainer_dispatch_passes_and_a_writer_or_missing_actor_is_refused(self) -> None:
        for role in ("admin", "maintain"):
            with self.subTest(role=role):
                ok = run_recheck(event="workflow_dispatch", members={}, roles={"maintainer": role})
                self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        bad = run_recheck(event="workflow_dispatch", members={}, roles={"maintainer": "write"})
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("refusing provisioning", bad.stdout)
        missing = run_recheck(event="workflow_dispatch", members={}, actor="")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("refusing provisioning", missing.stdout)

    def test_workflow_call_and_any_other_event_are_refused(self) -> None:
        for event in ("workflow_call", "", "push", "pull_request", "schedule"):
            with self.subTest(event=event):
                result = run_recheck(
                    event=event,
                    members={"alice": 204, "bob": 204},
                    roles={"maintainer": "admin"},
                    workflow_run_actor="bob",
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("refusing provisioning", result.stdout)


if __name__ == "__main__":
    unittest.main()
