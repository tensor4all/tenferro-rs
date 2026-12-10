"""Run the RunPod `authorize` step for an automatic fork PR run (#3007).

The real `Check actor and PR source are allowed` script runs on a `workflow_run`
event with a stub `gh` executable on PATH (the script and `runpod_trust.py`
both call `gh api`). The stub serves the PR, the PR lookup by head owner/branch
(`pulls?head=<owner>:<branch>&state=all`), the `commits/<sha>/pulls` fallback,
and `orgs/tensor4all/members/{login}` (204 member, HTTP 404 otherwise, HTTP 403
when unreadable). Nothing here reaches the network or a pod.

Policy under test: a fork PR passes when its author and the triggering actor
are `tensor4all` org members; an outsider fork PR is refused and keeps the
`--approve-head` route; a repository role never authorizes a fork PR; a
same-repo PR keeps today's behaviour.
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
HEAD_OWNER = "member"
HEAD_BRANCH = "ci/p479-4-member-fork-live-check"

GH = r'''#!/usr/bin/env python3
import json, os, subprocess, sys, urllib.parse
args = sys.argv[1:]
assert args[0] == "api", args
state = json.load(open(os.environ["GH_STATE"]))
rest = args[1:]
path = next(a for a in rest if a.startswith(("repos/", "orgs/")))
jq = rest[rest.index("--jq") + 1] if "--jq" in rest else None
with open(os.environ["GH_LOG"], "a") as log:
    log.write(path + "\n")

def emit(payload):
    text = json.dumps(payload)
    if jq:
        out = subprocess.run(["jq", "-r", jq], input=text, capture_output=True, text=True, check=True)
        sys.stdout.write(out.stdout)
    else:
        print(text)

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
    assert set(query.keys()) <= {"head", "state", "per_page"}, query
    assert query.get("state") == ["all"], query
    expected_head = state.get("expected_head")
    if expected_head is not None:
        assert query.get("head") == [expected_head], (query, expected_head)
    if state.get("by_head_branch_fail"):
        sys.stderr.write("gh: HTTP 500\n")
        sys.exit(1)
    emit(state.get("by_head_branch", []))
elif "/commits/" in path and path.endswith("/pulls"):
    emit(state["by_head"])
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
    by_head=None,
    by_head_branch=None,
    by_head_branch_fail=False,
    head_owner=HEAD_OWNER,
    head_branch=HEAD_BRANCH,
    pull_requests=None,
    expected_head=None,
):
    pull = pull or pr()
    # Real GitHub `commits/<sha>/pulls` returns [] for an open fork PR whose head
    # lives only in the fork; default `by_head` to [] and serve the fork PR from
    # `pulls?head=<owner>:<branch>&state=all` (`by_head_branch`).
    state = {
        "members": members,
        "roles": roles or {},
        "pr": pull,
        "by_head": [] if by_head is None else by_head,
        "by_head_branch": [pull] if by_head_branch is None else by_head_branch,
        "by_head_branch_fail": by_head_branch_fail,
        "expected_head": (
            f"{head_owner}:{head_branch}"
            if expected_head is None and head_owner and head_branch
            else expected_head
        ),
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
            "WORKFLOW_RUN_HEAD_OWNER": head_owner,
            "WORKFLOW_RUN_HEAD_BRANCH": head_branch,
        }
        result = subprocess.run(
            ["bash", "-c", script.replace("/tmp/", f"{directory}/")],
            cwd=ROOT, env=env, text=True, capture_output=True, check=False,
        )
        outputs = dict(l.split("=", 1) for l in out.read_text().splitlines() if "=" in l)
        log = (tmp / "gh.log").read_text() if (tmp / "gh.log").exists() else ""
    return result, outputs, log


class MemberForkTests(unittest.TestCase):
    def test_authorize_env_wires_workflow_run_head_owner_and_branch(self) -> None:
        env_bindings = parse_step_env(authorize_step((ROOT / WORKFLOW).read_text()))
        self.assertEqual(
            env_bindings["WORKFLOW_RUN_PULL_REQUESTS"],
            "${{ toJson(github.event.workflow_run.pull_requests) }}",
        )
        self.assertEqual(
            env_bindings["WORKFLOW_RUN_HEAD_SHA"],
            "${{ github.event.workflow_run.head_sha || '' }}",
        )
        self.assertEqual(
            env_bindings["WORKFLOW_RUN_HEAD_OWNER"],
            "${{ github.event.workflow_run.head_repository.owner.login || '' }}",
        )
        self.assertEqual(
            env_bindings["WORKFLOW_RUN_HEAD_BRANCH"],
            "${{ github.event.workflow_run.head_branch || '' }}",
        )

    def test_member_fork_pr_reaches_authorize_pass_at_its_exact_head(self) -> None:
        result, outputs, log = run_authorize(members={"alice": 204})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["fork_pr"], "true")
        self.assertEqual(outputs["tenferro_ref"], HEAD)
        self.assertEqual(outputs["target_head_sha"], HEAD)
        self.assertNotIn("target_base_sha", outputs)
        self.assertEqual(outputs["pr_number"], "3100")
        self.assertEqual(outputs["run_gpu"], "true")
        self.assertIn("orgs/tensor4all/members/alice", log)
        self.assertIn(f"repos/{REPO}/pulls?head=", log)
        self.assertNotIn(f"/commits/{HEAD}/pulls", log)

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
            by_head=[],
            by_head_branch=[],
            head_owner="tensor4all",
            head_branch="feat/same-repo",
            pull_requests=[payload_pr],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["fork_pr"], "false")
        self.assertEqual(outputs["tenferro_ref"], "f" * 40)
        self.assertEqual(outputs["target_head_sha"], HEAD)
        self.assertEqual(outputs["target_base_sha"], BASE)
        self.assertEqual(outputs["pr_number"], "3100")
        self.assertNotIn("/pulls?head=", log)
        self.assertNotIn("/commits/", log)

    def test_head_branch_lookup_ignores_closed_prs_and_picks_unique_open_pr(self) -> None:
        closed_old = pr(head="1" * 40, number=3098, state="closed")
        closed_same = pr(head=HEAD, number=3099, state="closed")
        open_pr = pr(head=HEAD, number=3100, state="open")
        result, outputs, log = run_authorize(
            members={"alice": 204},
            pull=open_pr,
            by_head=[],
            by_head_branch=[closed_old, closed_same, open_pr],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["pr_number"], "3100")
        self.assertEqual(outputs["fork_pr"], "true")
        self.assertNotIn(f"/commits/{HEAD}/pulls", log)

    def test_head_branch_lookup_url_encodes_untrusted_branch_names(self) -> None:
        tricky_branch = "feat/a&state=open#frag?x=1"
        result, outputs, log = run_authorize(
            members={"alice": 204},
            head_branch=tricky_branch,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["pr_number"], "3100")
        self.assertIn("pulls?head=", log)

    def test_ambiguous_head_branch_lookup_fails_without_commits_fallback(self) -> None:
        result, outputs, log = run_authorize(
            members={"alice": 204},
            by_head=[pr()],
            by_head_branch=[pr(number=3100), pr(number=3101)],
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("tenferro_ref", outputs)
        self.assertIn("multiple open PRs", result.stdout)
        self.assertNotIn(f"/commits/{HEAD}/pulls", log)

    def test_falls_back_to_commits_pulls_when_head_branch_lookup_unavailable_or_empty(
        self,
    ) -> None:
        cases = (
            ("missing_head_owner", False, dict(head_owner="", by_head=[pr()], by_head_branch=[])),
            ("invalid_head_owner", False, dict(head_owner="bad/owner", by_head=[pr()], by_head_branch=[])),
            ("missing_head_branch", False, dict(head_branch="", by_head=[pr()], by_head_branch=[])),
            ("empty_head_branch_result", True, dict(by_head=[pr()], by_head_branch=[])),
            ("head_branch_api_error", True, dict(by_head=[pr()], by_head_branch_fail=True)),
        )
        for name, calls_head_lookup, kw in cases:
            with self.subTest(case=name):
                result, outputs, log = run_authorize(members={"alice": 204}, **kw)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(outputs["pr_number"], "3100")
                self.assertEqual(outputs["fork_pr"], "true")
                if calls_head_lookup:
                    self.assertIn(f"repos/{REPO}/pulls?head=", log)
                else:
                    self.assertNotIn("/pulls?head=", log)
                self.assertIn(f"repos/{REPO}/commits/{HEAD}/pulls", log)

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

    def test_no_single_open_pr_for_the_head_is_denied(self) -> None:
        cases = (
            ("head_mismatch", dict(pull=pr(head="d" * 40), by_head_branch=[pr(head="d" * 40)])),
            ("empty_both", dict(by_head=[], by_head_branch=[])),
            ("closed_only", dict(by_head=[], by_head_branch=[pr(state="closed")])),
            ("two_open_prs_commits_fallback", dict(head_owner="", by_head=[pr(), pr(number=3101)])),
        )
        for name, kw in cases:
            with self.subTest(case=name):
                result, outputs, _ = run_authorize(members={"alice": 204}, **kw)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("tenferro_ref", outputs)

    def test_same_repo_pr_keeps_the_role_or_membership_route(self) -> None:
        result, outputs, _ = run_authorize(
            members={}, roles={"alice": "write"}, pull=pr(repo=REPO)
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(outputs["fork_pr"], "false")
        self.assertEqual(outputs["target_base_sha"], BASE)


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
